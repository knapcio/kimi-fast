// test_batch_sam_host.cpp — Host-only checks of the per-sequence SAM indexes (seq_sam.hpp) that batched steps fuse
// into their DSpark trees and that the C=1 path shares.
//
//   1. Two sequences with different histories, interleaved over batched steps: each tree gets its own sequence's
//      copy continuation, never the other's; fusing one tree leaves the other trees of the step untouched.
//   2. The trees and SAM masks do not depend on the order in which a step lists its sequences, including while
//      long histories are still being caught up.
//   3. After C=1 prefill chunks, C=1 commits, batched steps, a return to C=1, a one-row step and a prefix-cache
//      catch-up, the index holds exactly the committed tokens (never the pending root) and answers like a fresh SAM.
//   4. A batched lag longer than the step allowance is ingested in bounded slices; no fusion until caught up.
//   5. Pool: a context reused by another sequence answers like a fresh one, a released long history's storage is
//      freed, released contexts are kept (spare plus free pool) and release/acquire churn allocates nothing; a
//      rejected acquire frees the context it constructed; a disabled table has no indexes.
//   6. Fusion stays within the row cap with a valid topology (root kept, parent before child, depth = parent depth
//      + 1, no duplicate (parent, token)), leaves a tree without a match bit-identical, keeps the DSpark nodes' IRLS
//      metadata and marks exactly the SAM-only nodes.
//   7. The per-sequence fusion equals sam_grace_fuse_tree_skeleton_floor (kSeqSamSkeletonMinWindow) on an
//      engine-style context fed the same tokens one at a time (the canonical ingest; the engine session's bulk ingest
//      is not canonical and is not compared).
//   8. A C=1 step whose commit fails after drafting leaves the index at the committed position and the SAM
//      acceptance unchanged; a successful commit feeds both.
//   9. A C=1 lag is ingested in kSeqSamC1Slice slices; the C=1 query gate stays closed until the index is caught up.
//  10. The index never holds more than its reserved limit.
//  11. After attach, fusion, batched and C=1 ingest (including SAM recent-half rebuilds and skeleton rebases),
//      release and reuse of the spare allocate nothing.
//  12. A C=1 bypass stages the tree's non-root rows as its SAM mask: it passes the engine check, and the SAM
//      acceptance it feeds is bit-identical to the all-ones mask the observer masked before.
//  13. The token bound is the scheduler's page capacity, not the logical context: at (bound, bound + 1) the index
//      catches up exactly to the bound and stops there, the reserved token list holds bound + root, and a step's
//      reserve need never exceeds it.
//  14. A sequence acquired with a 100K-token cached prefix and a 300-token suffix: the prefix is ingested on the
//      helper thread during the prefill pass, and at the first decode step the index holds the committed position
//      and the query gate is open (fusion proposes); without it the gate stays closed for 70+ steps.
//  15. The helper's index equals the synchronous ingest of the same prefix (history, SAM answers, fused trees) for
//      random prompts, several jobs queued at once.
//  16. A helper held inside a job: the first access to the index blocks until the job finishes (join, not poll)
//      and sees it complete.
//  17. The helper's ingest allocates nothing.
//  18. Release while the helper still runs waits for it; slot reuse and table teardown with queued jobs are clean.
//  19. Release of a sequence whose job has not started returns at once (the helper is still held on another job),
//      drops the job and leaves the slot clean; a running job is still waited for.
//  20. The first access to a sequence whose job is queued behind another sequence's runs its own job on the calling
//      thread instead of waiting, with the same result as the helper.
//  21. The C=1 query of a sequence that is not decoding returns at once without waiting for its pending ingest.
//  22. Pure state: for random token lists up to 200K and random ingest schedules (cold prefill chunks of random
//      sizes, a prefix-cache hit at a random block boundary seeded in one piece, batched and C=1 catch-up slices
//      after a lag, decode commits of 1..64 tokens), the index at every sampled caught-up position (history, exact
//      SAM, skeleton, acceptance EMA: sam_grace_session_digest) is identical to a token-by-token ingest of the same
//      tokens, and so are fusion, bypass and wide-copy results there.
//  23. Skeleton floor of batched fusion: with floor 0 the fusion is bit-identical to sam_grace_fuse_tree (the
//      previous batched fusion, kept as the reference); with kSeqSamSkeletonMinWindow it equals the reference when
//      the skeleton match spans the longest window or loses to the exact match, and the reference without any
//      skeleton branch otherwise, over random renamed-repeat histories that reach every window. fuse_seq_draft equals
//      that fusion: a short structural match no longer pads a pruned tree, a short exact match still does (a
//      four-token match with seven continuation tokens fills eight rows from a two-node tree), and a verbatim copy is
//      still proposed in full (grown from a two-node drafted tree to the row cap).
//
// Build: make -C spec_boost_v7 test_batch_sam_host                (CUDA headers from CUDA_HOME)
//        make -C spec_boost_v7 test_batch_sam_host HOST_STUBS=1   (no CUDA toolkit required)
#include "seq_sam.hpp"
#include "skeleton_sam.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <thread>
#include <vector>

// Allocation counter for [11] and [17] (any thread).
static std::atomic<bool> g_count_allocs{false};
static std::atomic<size_t> g_allocs{0u};
static void* counted_alloc(std::size_t n) {
    if (g_count_allocs.load()) g_allocs++;
    if (void* p = std::malloc(n ? n : 1u)) return p;
    throw std::bad_alloc();
}
void* operator new(std::size_t n) { return counted_alloc(n); }
void* operator new[](std::size_t n) { return counted_alloc(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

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

using kimi::spec_boost::SeqSam;
using kimi::spec_boost::SeqSamTable;
using kimi::spec_boost::fuse_seq_draft;

constexpr uint32_t kSlots = 8u;
constexpr uint32_t kLimit = 1u << 20;
using Table = SeqSamTable<kSlots>;

// Acquire: reserve before the fence, attach after.
SeqSam& attach(Table& tab, uint32_t sid, uint32_t limit = kLimit) {
    CHECK(tab.reserve_spare(limit), "reserve_spare");
    tab.attach(sid);
    return *tab.get(sid);
}

SamGraceConfig engine_cfg() {
    SamGraceConfig c = sam_grace_default_config();
    c.history_excludes_root = 1u;
    return c;
}

// A DSpark-like chain from `root` with tokens the histories never contain, low probabilities and set IRLS metadata.
DSparkDraftTree dspark_tree(uint32_t root, uint32_t nodes, uint32_t pos, uint32_t salt) {
    DSparkDraftTree t{};
    t.root_kv_len = pos;
    t.num_nodes = nodes;
    t.tokens[0] = root;
    t.parents[0] = -1;
    t.draft_prob[0] = t.path_prob[0] = 1.0f;
    t.ancestor_mask[0] = 1u;
    for (uint32_t i = 0u; i < DSPARK_MAX_TREE_NODES; i++) {
        t.parent_top1_tok[i] = 90000u + salt * 100u + i;
        t.parent_margin[i] = 0.5f + 0.01f * float(i);
        t.parent_feature[i] = 0.25f * float(i);
        t.parent_cal_prob[i] = 0.30f + 0.01f * float(i);
    }
    for (uint32_t i = 1u; i < nodes; i++) {
        t.tokens[i] = 80000u + salt * 100u + i;
        t.parents[i] = (i == 1u || i == 2u) ? 0 : int32_t(i - 2u);
        t.depths[i] = t.depths[t.parents[i]] + 1u;
        t.ancestor_mask[i] = t.ancestor_mask[t.parents[i]] | (1u << i);
        t.draft_prob[i] = 0.30f - 0.02f * float(i);
        t.path_prob[i] = t.path_prob[t.parents[i]] * t.draft_prob[i];
        t.expected_accepted += t.path_prob[i];
    }
    return t;
}

bool same_tree(const DSparkDraftTree& a, const DSparkDraftTree& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

// A fused tree a verify step can take: within the row cap, the drafted root kept, every parent before its child,
// depth = parent depth + 1, ancestor masks consistent, and no two children of a node with the same token.
bool valid_topology(const DSparkDraftTree& t, uint32_t rows, const DSparkDraftTree& drafted) {
    if (t.num_nodes == 0u || t.num_nodes > rows || t.parents[0] != -1 || t.depths[0] != 0u) return false;
    if (t.tokens[0] != drafted.tokens[0] || t.root_kv_len != drafted.root_kv_len) return false;
    for (uint32_t i = 1u; i < t.num_nodes; i++) {
        const int32_t p = t.parents[i];
        if (p < 0 || uint32_t(p) >= i) return false;
        if (t.depths[i] != t.depths[p] + 1u || t.depths[i] >= rows) return false;
        if (t.ancestor_mask[i] != (t.ancestor_mask[p] | (1u << i))) return false;
        for (uint32_t j = 1u; j < i; j++) {
            if (t.parents[j] == p && t.tokens[j] == t.tokens[i]) return false;
        }
    }
    return true;
}

// Greedy target: accepts the tree path that follows `truth` (the true continuation after the root).
uint32_t accept_path(const DSparkDraftTree& t, const std::vector<uint32_t>& truth, uint32_t* path) {
    uint32_t cur = 0u, n = 0u;
    path[0] = 0u;
    while (n < truth.size()) {
        int32_t next = -1;
        for (uint32_t c = cur + 1u; c < t.num_nodes; c++) {
            if (t.parents[c] == int32_t(cur) && t.tokens[c] == truth[n]) { next = int32_t(c); break; }
        }
        if (next < 0) break;
        cur = uint32_t(next);
        path[++n] = cur;
    }
    return n;
}

// One scheduler sequence: committed tokens followed by the pending root, as BatchSeqMeta::all_tokens.
struct Seq {
    uint32_t sid;
    std::vector<uint32_t> text;  // The full text the target produces, prompt included.
    std::vector<uint32_t> all;   // Committed tokens + pending root.
    uint32_t committed() const { return uint32_t(all.size()) - 1u; }
    std::vector<uint32_t> truth(uint32_t n) const {
        std::vector<uint32_t> out;
        for (uint32_t i = 0u; i < n && all.size() + i < text.size(); i++) out.push_back(text[all.size() + i]);
        return out;
    }
};

std::vector<uint32_t> repeated(uint32_t base, uint32_t period, uint32_t len) {
    std::vector<uint32_t> v(len);
    for (uint32_t i = 0u; i < len; i++) v[i] = base + (i % period);
    return v;
}

Seq make_seq(uint32_t sid, uint32_t base, uint32_t period, uint32_t prompt, uint32_t total) {
    Seq s{sid, repeated(base, period, total), {}};
    s.all.assign(s.text.begin(), s.text.begin() + prompt + 1u);
    return s;
}

// One batched step for `order`: draft (DSpark chain + fusion at `rows`), verify against the text, commit, publish.
struct StepOut {
    DSparkDraftTree tree;
    uint32_t mask;
    uint32_t accepted;
};

std::vector<StepOut> batched_step(Table& tab, std::vector<Seq*> order, uint32_t rows) {
    std::vector<StepOut> out(order.size());
    for (size_t i = 0; i < order.size(); i++) {
        out[i].tree = dspark_tree(order[i]->all.back(), rows, order[i]->committed(), order[i]->sid);
    }
    for (size_t i = 0; i < order.size(); i++) {
        Seq& s = *order[i];
        std::vector<StepOut> before = out;
        const DSparkDraftTree drafted = out[i].tree;
        out[i].mask = fuse_seq_draft(tab.get(s.sid), s.committed(), rows, out[i].tree);
        CHECK(valid_topology(out[i].tree, rows, drafted), "sid %u: fused tree topology", s.sid);
        CHECK(kimi::spec_boost::sam_mask_in_tree(out[i].mask, out[i].tree.num_nodes), "sid %u: mask in tree", s.sid);
        for (size_t j = 0; j < order.size(); j++) {
            if (j != i) CHECK(same_tree(out[j].tree, before[j].tree), "fusing sid %u touched another tree", s.sid);
        }
    }
    for (size_t i = 0; i < order.size(); i++) {
        Seq& s = *order[i];
        uint32_t path[DSPARK_MAX_TREE_NODES + 1] = {};
        const auto truth = s.truth(DSPARK_MAX_TREE_NODES);
        out[i].accepted = accept_path(out[i].tree, truth, path);
        for (uint32_t k = 0u; k <= out[i].accepted && s.all.size() < s.text.size(); k++) {
            s.all.push_back(s.text[s.all.size()]);  // accepted drafts + bonus
        }
    }
    for (size_t i = 0; i < order.size(); i++) {
        if (auto* idx = tab.get(order[i]->sid)) {
            idx->sync_step(order[i]->all, order[i]->committed(), uint32_t(order.size()));
        }
    }
    return out;
}

bool tokens_from(const DSparkDraftTree& t, uint32_t mask, uint32_t base, uint32_t period) {
    for (uint32_t i = 1u; i < t.num_nodes; i++) {
        if ((mask >> i) & 1u) {
            if (t.tokens[i] < base || t.tokens[i] >= base + period) return false;
        }
    }
    return true;
}

void test_two_sequences_interleaved() {
    std::printf("[1] two sequences, interleaved batched steps\n");
    Table tab;
    tab.enable(engine_cfg());
    Seq a = make_seq(1u, 1000u, 37u, 100u, 400u);  // "code" repeated with period 37
    Seq b = make_seq(4u, 5000u, 23u, 60u, 400u);   // "JSON" repeated with period 23
    for (Seq* s : {&a, &b}) CHECK(attach(tab, s->sid).sync(s->all, s->committed()), "prefill sync");
    uint32_t acc_a = 0u, acc_b = 0u, steps = 0u;
    for (uint32_t step = 0u; step < 12u; step++, steps++) {
        const auto out = batched_step(tab, {&a, &b}, 8u);
        CHECK(out[0].mask != 0u && out[1].mask != 0u, "step %u: both trees carry a copy proposal", step);
        CHECK(tokens_from(out[0].tree, out[0].mask, 1000u, 37u), "step %u: A's SAM rows come from A", step);
        CHECK(tokens_from(out[1].tree, out[1].mask, 5000u, 23u), "step %u: B's SAM rows come from B", step);
        acc_a += out[0].accepted;
        acc_b += out[1].accepted;
    }
    std::printf("  accepted drafts over %u steps at 8 rows: A %u, B %u\n", steps, acc_a, acc_b);
    CHECK(acc_a >= 4u * steps && acc_b >= 4u * steps, "copy rows accepted: A %u B %u over %u steps", acc_a, acc_b,
          steps);
}

void test_order_independent() {
    std::printf("[2] proposals independent of the listing order\n");
    Table t1, t2;
    t1.enable(engine_cfg());
    t2.enable(engine_cfg());
    // Three sequences, one with a long prompt that is still being caught up during the steps.
    Seq a1 = make_seq(0u, 1000u, 37u, 100u, 30000u), b1 = make_seq(2u, 5000u, 23u, 20000u, 30000u),
        c1 = make_seq(5u, 7000u, 51u, 300u, 30000u);
    Seq a2 = a1, b2 = b1, c2 = c1;
    for (auto* p : {&a1, &b1, &c1}) attach(t1, p->sid);
    for (auto* p : {&c2, &a2, &b2}) attach(t2, p->sid);
    for (uint32_t step = 0u; step < 12u; step++) {
        const auto o1 = batched_step(t1, {&a1, &b1, &c1}, 6u);
        const auto o2 = batched_step(t2, {&c2, &b2, &a2}, 6u);
        CHECK(same_tree(o1[0].tree, o2[2].tree) && o1[0].mask == o2[2].mask, "step %u: A differs", step);
        CHECK(same_tree(o1[1].tree, o2[1].tree) && o1[1].mask == o2[1].mask, "step %u: B differs", step);
        CHECK(same_tree(o1[2].tree, o2[0].tree) && o1[2].mask == o2[0].mask, "step %u: C differs", step);
    }
    CHECK(t1.get(2u)->size() == b1.committed() && t2.get(2u)->size() == b2.committed(), "B caught up");
}

// The index's exact-SAM answers equal those of a fresh context built from `committed` in one ingest. With
// `with_fusion`, so do the fused trees (they also read the skeleton SAM, whose epochs depend on the ingest slices,
// so that holds only for an index fed in one slice too).
bool answers_like_fresh(const SeqSam& s, const std::vector<uint32_t>& committed, bool with_fusion) {
    SamGraceCtx* fresh = nullptr;
    const SamGraceConfig cfg = engine_cfg();
    sam_grace_init_session(&cfg, &fresh);
    sam_grace_ingest_session(fresh, committed.data(), uint32_t(committed.size()));
    bool same = true;
    for (uint32_t len : {1u, 3u, 8u, 24u, 64u}) {
        if (len > committed.size()) continue;
        const uint32_t* tail = committed.data() + committed.size() - len;
        SamQueryResult q1{}, q2{};
        sam_grace_query(s.sam, tail, len, &q1);
        sam_grace_query(fresh, tail, len, &q2);
        same = same && std::memcmp(&q1, &q2, sizeof(q1)) == 0;
        if (!with_fusion) continue;
        DSparkDraftTree f1 = dspark_tree(committed.back() + 1u, 6u, 0u, 3u), f2 = f1;
        SamFuseStats st1{}, st2{};
        sam_grace_fuse_tree(s.sam, tail, len, 6u, 1u, &f1, nullptr, &st1);
        sam_grace_fuse_tree(fresh, tail, len, 6u, 1u, &f2, nullptr, &st2);
        same = same && same_tree(f1, f2) && st1.sam_node_mask == st2.sam_node_mask;
    }
    sam_grace_free(fresh);
    return same;
}

void test_committed_only_after_mixed_steps() {
    std::printf("[3] committed-only history after mixed C=1 / batched steps\n");
    Table tab;
    tab.enable(engine_cfg());
    using kimi::spec_boost::kSeqSamPrefillTokens;
    Seq a = make_seq(3u, 2000u, 41u, 0u, 3000u);
    const std::vector<uint32_t> prompt(a.text.begin(), a.text.begin() + 300);
    SeqSam& s = attach(tab, a.sid);
    kimi::spec_boost::SeqSamObs obs;
    // C=1 prefill of 300 tokens in two chunks, each ingested when the scheduler finalizes it.
    CHECK(!s.sync(prompt, 200u, kSeqSamPrefillTokens) || s.size() == 200u, "chunk 1");
    CHECK(s.sync(prompt, 300u, kSeqSamPrefillTokens), "chunk 2");
    a.all.assign(a.text.begin(), a.text.begin() + 301u);  // prompt + first emitted token (the root)
    // C=1 spec commits: root + accepted drafts, five steps of 4 tokens, fed at the commit boundary.
    for (int k = 0; k < 5; k++) {
        for (int j = 0; j < 4; j++) a.all.push_back(a.text[a.all.size()]);
        CHECK(kimi::spec_boost::seq_sam_c1_commit(s, obs, a.all, a.committed()), "C=1 commit");
    }
    CHECK(s.size() == a.committed(), "C=1 commits keep history == committed (%u vs %u)", s.size(), a.committed());
    // Batched steps with a peer.
    Seq b = make_seq(6u, 6000u, 29u, 500u, 3000u);
    attach(tab, b.sid);
    for (int k = 0; k < 6; k++) batched_step(tab, {&a, &b}, 5u);
    CHECK(s.size() == a.committed(), "batched commits synced (%u vs %u)", s.size(), a.committed());
    // Back to C=1: the switch does nothing; a one-row step commits its root.
    a.all.push_back(a.text[a.all.size()]);
    CHECK(kimi::spec_boost::seq_sam_c1_commit(s, obs, a.all, a.committed()), "one-row step");
    // Another shared period, with a new peer that arrives with a 12000-token prefix-cache hit.
    Seq c = make_seq(7u, 9000u, 61u, 12000u, 14000u);
    attach(tab, c.sid);
    for (int k = 0; k < 12; k++) batched_step(tab, {&a, &c, &b}, 4u);
    for (Seq* q : {&a, &b, &c}) {
        const SeqSam& idx = *tab.get(q->sid);
        const std::vector<uint32_t> want(q->all.begin(), q->all.end() - 1);
        CHECK(idx.history.tokens() == want, "sid %u: history == committed tokens (%u vs %zu)", q->sid, idx.size(),
              want.size());
        CHECK(answers_like_fresh(idx, want, false), "sid %u: SAM answers like a fresh build", q->sid);
    }
}

void test_catch_up_is_bounded() {
    std::printf("[4] bounded catch-up, no fusion before the index is caught up\n");
    using kimi::spec_boost::seq_sam_step_allowance;
    CHECK(seq_sam_step_allowance(64u, 16u) == 64u, "own commits always");
    CHECK(seq_sam_step_allowance(100000u, 2u) == 4096u, "C=2 share");
    CHECK(seq_sam_step_allowance(100000u, 16u) == 512u, "C=16 share (min)");
    CHECK(seq_sam_step_allowance(300u, 4u) == 300u, "short lag in one slice");
    Table tab;
    tab.enable(engine_cfg());
    Seq a = make_seq(1u, 3000u, 97u, 20000u, 21000u);
    SeqSam& s = attach(tab, a.sid);
    uint32_t steps = 0u;
    bool fused_early = false;
    while (s.size() != a.committed() && steps < 100u) {
        const uint32_t before = s.size();
        DSparkDraftTree t = dspark_tree(a.all.back(), 6u, a.committed(), 1u);
        const DSparkDraftTree t0 = t;
        fused_early |= fuse_seq_draft(&s, a.committed(), 6u, t) != 0u || !same_tree(t, t0);
        s.sync_step(a.all, a.committed(), 2u);
        CHECK(s.size() - before <= 4096u, "slice %u > 4096", s.size() - before);
        steps++;
    }
    CHECK(!fused_early, "no fusion while catching up");
    CHECK(steps == 5u, "20000 tokens at C=2 in five slices (%u)", steps);
    DSparkDraftTree t = dspark_tree(a.all.back(), 6u, a.committed(), 1u);
    CHECK(fuse_seq_draft(&s, a.committed(), 6u, t) != 0u, "fuses once caught up");
    CHECK(s.size() == a.committed() && s.history.tokens().back() == a.all[a.all.size() - 2u],
          "the pending root is not ingested");
}

void test_pool_reuse() {
    std::printf("[5] pool reuse, released storage, disabled table\n");
    Table off;
    CHECK(off.reserve_spare(kLimit) && !off.has_spare(), "disabled table allocates nothing");
    off.attach(1u);
    CHECK(off.get(1u) == nullptr, "disabled table has no index");
    Table tab;
    tab.enable(engine_cfg());
    CHECK(tab.get(2u) == nullptr && tab.get(kSlots) == nullptr, "unattached / out of range");
    Seq x = make_seq(2u, 4000u, 19u, 200000u, 200100u);
    SeqSam& sx = attach(tab, 2u, 300000u);
    CHECK(sx.history.capacity() >= 300000u && sx.limit == 300000u, "history storage reserved at acquire");
    sx.sync(x.all, x.committed());
    SamGraceCtx* used = sx.sam;
    tab.detach(2u);
    CHECK(tab.get(2u) == nullptr && tab.has_spare() && tab.retained_tokens() == 0u,
          "detach keeps the context as the spare and frees the history storage (%zu tokens kept)",
          tab.retained_tokens());
    CHECK(tab.reserve_spare(1000u) && tab.has_spare(), "the spare is reused, not reallocated");
    tab.attach(5u);
    CHECK(tab.get(5u) && tab.get(5u)->sam == used && tab.get(5u)->size() == 0u && tab.get(5u)->limit == 1000u,
          "reused context starts empty with the new limit");
    SamQueryResult q{};
    sam_grace_query(tab.get(5u)->sam, x.all.data() + x.committed() - 8u, 8u, &q);
    CHECK(q.num_branches == 0u, "nothing of the previous sequence survives");
    Seq y = make_seq(5u, 7000u, 13u, 900u, 1000u);
    tab.get(5u)->sync(y.all, y.committed());
    const std::vector<uint32_t> want(y.all.begin(), y.all.end() - 1);
    CHECK(answers_like_fresh(*tab.get(5u), want, true), "reused context answers like a fresh one");
    attach(tab, 6u);
    CHECK(tab.get(6u) && tab.get(6u)->sam != used && !tab.has_spare(), "a second sequence gets a new context");
    SamGraceCtx* second = tab.get(6u)->sam;
    tab.detach(5u);
    tab.detach(6u);
    CHECK(tab.has_spare() && !tab.get(5u) && !tab.get(6u) && tab.pooled() == 1u,
          "released contexts are kept: the spare plus one in the free pool");
    // Churn at the pool's high-water mark allocates nothing (no context, no history storage) and every acquire
    // starts from an empty index.
    attach(tab, 1u, 1000u);
    attach(tab, 2u, 1000u);
    std::vector<Seq> zs;
    for (uint32_t round = 0u; round < 50u; round++) {
        zs.push_back(make_seq(1u + round % 2u, 3000u + round, 11u, 300u, 400u));
    }
    g_allocs = 0u;
    g_count_allocs = true;
    bool empty_on_attach = true;
    for (uint32_t round = 0u; round < 50u; round++) {
        const uint32_t sid = 1u + round % 2u;
        tab.detach(sid);
        CHECK(tab.reserve_spare(1000u), "reserve_spare");
        tab.attach(sid);
        SeqSam* q = tab.get(sid);
        empty_on_attach = empty_on_attach && q && q->size() == 0u;
        q->sync(zs[round].all, zs[round].committed());
    }
    g_count_allocs = false;
    CHECK(g_allocs == 0u && empty_on_attach, "%zu allocation(s) over 50 release/acquire rounds", g_allocs.load());
    CHECK((tab.get(1u)->sam == used || tab.get(1u)->sam == second) &&
              (tab.get(2u)->sam == used || tab.get(2u)->sam == second),
          "the same two contexts are reused");
    Seq w = make_seq(2u, 9000u, 23u, 350u, 400u);
    tab.get(2u)->sync(w.all, w.committed());
    const std::vector<uint32_t> want_w(w.all.begin(), w.all.end() - 1);
    CHECK(answers_like_fresh(*tab.get(2u), want_w, true), "a context reused 50 times answers like a fresh one");

    // A rejected acquire (reserve_spare without attach) frees the context it constructed, so the contexts kept never
    // exceed the most sequences attached at once; a spare taken from the pool stays in it.
    Table rj;
    rj.enable(engine_cfg());
    attach(rj, 1u, 1000u);
    CHECK(rj.reserve_spare(1000u) && rj.contexts() == 2u, "the rejected request's spare is constructed");
    rj.release_spare();
    CHECK(rj.contexts() == 1u && !rj.has_spare(), "rejection frees it (%u contexts)", rj.contexts());
    rj.detach(1u);
    CHECK(rj.contexts() == 1u && rj.has_spare() && rj.pooled() == 0u, "peak of one sequence keeps one context");
    CHECK(rj.reserve_spare(1000u) && rj.contexts() == 1u, "the next acquire takes it");
    rj.release_spare();
    CHECK(rj.contexts() == 1u && rj.has_spare(), "a pooled spare survives a rejection");
    rj.attach(4u);
    CHECK(rj.get(4u) && rj.contexts() == 1u && !rj.has_spare(), "and is attached by the next accepted request");
    rj.release_spare();
    CHECK(rj.get(4u) && rj.contexts() == 1u, "release_spare after attach changes nothing");
}

void test_fusion_properties() {
    std::printf("[6] fusion keeps rows, topology and IRLS metadata\n");
    Table tab;
    tab.enable(engine_cfg());
    SeqSam& s = attach(tab, 0u);
    Seq a = make_seq(0u, 1000u, 37u, 200u, 400u);
    s.sync(a.all, a.committed());
    for (uint32_t rows : {2u, 3u, 4u, 6u, 8u, 16u}) {
        DSparkDraftTree t = dspark_tree(a.all.back(), rows, a.committed(), 2u);
        const DSparkDraftTree pre = t;
        const uint32_t mask = fuse_seq_draft(&s, a.committed(), rows, t);
        CHECK(mask != 0u && (mask & 1u) == 0u, "rows %u: SAM rows proposed, root never", rows);
        CHECK(valid_topology(t, rows, pre), "rows %u: topology / row cap", rows);
        for (uint32_t i = 1u; i < t.num_nodes; i++) {
            const bool sam = (mask >> i) & 1u;
            const bool from_dspark = t.tokens[i] >= 80000u;
            CHECK(sam != from_dspark, "rows %u node %u: mask bit matches origin", rows, i);
            if (sam) CHECK(t.parent_cal_prob[i] == -1.0f, "rows %u node %u: SAM node has no IRLS metadata", rows, i);
            if (!sam) {
                bool found = false;
                for (uint32_t o = 1u; o < pre.num_nodes; o++) {
                    if (pre.tokens[o] == t.tokens[i]) {
                        found = t.parent_cal_prob[i] == pre.parent_cal_prob[o] &&
                                t.parent_top1_tok[i] == pre.parent_top1_tok[o];
                    }
                }
                CHECK(found, "rows %u node %u: DSpark node keeps its IRLS metadata", rows, i);
            }
        }
        CHECK(t.tokens[0] == pre.tokens[0] && t.root_kv_len == pre.root_kv_len, "rows %u: root kept", rows);
    }
    // No match: a root never seen after this history (and a history that never repeats) leaves the tree unchanged.
    Seq n = make_seq(1u, 50000u, 100000u, 300u, 400u);
    attach(tab, 1u).sync(n.all, n.committed());
    DSparkDraftTree t = dspark_tree(n.all.back(), 8u, n.committed(), 4u);
    const DSparkDraftTree pre = t;
    CHECK(fuse_seq_draft(tab.get(1u), n.committed(), 8u, t) == 0u && same_tree(t, pre), "no match: unchanged");
    // Wrong anchor position (index not caught up) and a tree larger than the rows: unchanged.
    t = dspark_tree(a.all.back(), 8u, a.committed(), 2u);
    const DSparkDraftTree pre2 = t;
    CHECK(fuse_seq_draft(&s, a.committed() + 1u, 8u, t) == 0u && same_tree(t, pre2), "lagging index: unchanged");
    CHECK(fuse_seq_draft(&s, a.committed(), 4u, t) == 0u && same_tree(t, pre2), "oversized tree: unchanged");
    CHECK(fuse_seq_draft(nullptr, a.committed(), 8u, t) == 0u && same_tree(t, pre2), "no index: unchanged");
    // The row count is a cap, not a fill: a root-only draft at k = 8 grows to the SAM chain, and a full draft whose
    // SAM chain wins can end below the cap only if the pool runs out of candidates.
    DSparkDraftTree r = dspark_tree(a.all.back(), 1u, a.committed(), 2u);
    const DSparkDraftTree r0 = r;
    CHECK(fuse_seq_draft(&s, a.committed(), 8u, r) != 0u && r.num_nodes > 1u && valid_topology(r, 8u, r0),
          "root-only draft carries the SAM chain within the cap (%u nodes)", r.num_nodes);
}

void test_matches_c1_fusion() {
    std::printf("[7] same fusion as the C=1 engine context\n");
    SamGraceCtx* c1 = nullptr;
    const SamGraceConfig cfg = engine_cfg();
    sam_grace_init(&cfg, &c1);
    sam_grace_set_session_only(c1, 1u);
    Table tab;
    tab.enable(cfg);
    SeqSam& s = attach(tab, 0u);
    // A history with exact repeats and a renamed repeat (skeleton branch).
    std::vector<uint32_t> text;
    for (int rep = 0; rep < 6; rep++) {
        for (uint32_t i = 0u; i < 30u; i++) text.push_back((i % 3u == 0u) ? 300u + uint32_t(rep) * 7u + i : 10u + i);
    }
    for (uint32_t cut : {40u, 95u, 131u, 170u}) {
        std::vector<uint32_t> all(text.begin(), text.begin() + cut + 1u);
        s.sync(all, cut);
        sam_grace_reset_session(c1);
        for (uint32_t i = 0u; i < cut; i++) sam_grace_ingest_session(c1, all.data() + i, 1u);
        for (uint32_t rows : {3u, 8u}) {
            DSparkDraftTree a = dspark_tree(all.back(), rows, cut, 5u), b = a;
            const uint32_t mask = fuse_seq_draft(&s, cut, rows, a);
            SamFuseStats st{};
            const uint32_t tl = std::min(cut, 64u);
            sam_grace_fuse_tree_skeleton_floor(c1, all.data() + cut - tl, tl, rows, 1u, &b, nullptr, &st,
                                               kimi::spec_boost::kSeqSamSkeletonMinWindow);
            kimi::spec_boost::clamp_sam_stats_to_tree(dspark_tree(all.back(), rows, cut, 5u), b, st);
            CHECK(same_tree(a, b) && mask == st.sam_node_mask, "cut %u rows %u: same tree as the C=1 context", cut,
                  rows);
        }
    }
    sam_grace_free(c1);
}

void test_c1_commit_boundary() {
    std::printf("[8] C=1 commit failure leaves the index and SAM acceptance untouched\n");
    Table tab;
    tab.enable(engine_cfg());
    Seq a = make_seq(1u, 1000u, 37u, 300u, 600u);
    SeqSam& s = attach(tab, a.sid);
    s.sync(a.all, a.committed());
    kimi::spec_boost::SeqSamObs obs;
    for (int step = 0; step < 4; step++) {
        DSparkDraftTree t = dspark_tree(a.all.back(), 8u, a.committed(), 1u);
        const uint32_t mask = fuse_seq_draft(&s, a.committed(), 8u, t);
        uint32_t path[DSPARK_MAX_TREE_NODES + 1] = {};
        const uint32_t n = accept_path(t, a.truth(DSPARK_MAX_TREE_NODES), path);
        const float ema0 = sam_grace_ema_acceptance(s.sam);
        obs.stage(mask, t.num_nodes, path, n);  // the verify stages its observation
        if (step % 2 == 0) {
            obs.valid = false;  // the scheduler commit failed: the next verify starts with no observation
            CHECK(s.size() == a.committed() && sam_grace_ema_acceptance(s.sam) == ema0,
                  "step %d: failed commit leaves index (%u vs %u) and EMA", step, s.size(), a.committed());
            continue;
        }
        for (uint32_t k = 0u; k <= n; k++) a.all.push_back(a.text[a.all.size()]);
        CHECK(kimi::spec_boost::seq_sam_c1_commit(s, obs, a.all, a.committed()), "step %d: commit", step);
        CHECK(s.size() == a.committed() && !obs.valid, "step %d: index at committed_pos", step);
        CHECK(n == 0u || sam_grace_ema_acceptance(s.sam) != ema0, "step %d: SAM acceptance fed", step);
    }
}

void test_c1_catch_up() {
    std::printf("[9] bounded C=1 catch-up behind a closed query gate\n");
    using kimi::spec_boost::kSeqSamC1Slice;
    Table tab;
    tab.enable(engine_cfg());
    Seq a = make_seq(1u, 3000u, 97u, 100000u, 110000u);
    SeqSam& s = attach(tab, a.sid);
    s.sync(a.all, 4000u);  // a batched period indexed only part of a prefix-cache hit
    kimi::spec_boost::SeqSamObs obs;
    uint32_t steps = 0u, gated = 0u;
    while (steps < 1000u) {
        const bool open = s.size() + 1u == a.all.size();  // KimiEngine::c1_sam()
        if (open) break;
        gated++;
        DSparkDraftTree t = dspark_tree(a.all.back(), 8u, a.committed(), 1u);
        const DSparkDraftTree t0 = t;
        CHECK(fuse_seq_draft(&s, a.committed(), 8u, t) == 0u && same_tree(t, t0), "no proposals while gated");
        const uint32_t before = s.size();
        a.all.push_back(a.text[a.all.size()]);  // a one-row step commits its root
        kimi::spec_boost::seq_sam_c1_commit(s, obs, a.all, a.committed());
        CHECK(s.size() - before <= kSeqSamC1Slice, "slice %u > %u", s.size() - before, kSeqSamC1Slice);
        steps++;
    }
    CHECK(s.size() == a.committed(), "caught up after %u steps", steps);
    std::printf("  96K-token lag caught up in %u C=1 steps of at most %u tokens\n", gated, kSeqSamC1Slice);
}

void test_limit() {
    std::printf("[10] the index never exceeds its reserved limit\n");
    Table tab;
    tab.enable(engine_cfg());
    Seq a = make_seq(1u, 1000u, 37u, 3000u, 3100u);
    SeqSam& s = attach(tab, a.sid, 2000u);
    CHECK(!s.sync(a.all, a.committed()) && s.size() == 2000u, "stops at the limit (%u)", s.size());
    DSparkDraftTree t = dspark_tree(a.all.back(), 8u, a.committed(), 1u);
    CHECK(fuse_seq_draft(&s, a.committed(), 8u, t) == 0u, "an index stopped at its limit proposes nothing");
}

void test_no_allocation_after_attach() {
    std::printf("[11] no allocation after attach\n");
    Table tab;
    tab.enable(engine_cfg());
    Seq a = make_seq(1u, 1000u, 37u, 2000u, 90000u);
    Seq b = make_seq(2u, 5000u, 23u, 30000u, 90000u);
    a.all.reserve(a.text.size());
    b.all.reserve(b.text.size());
    SeqSam& sa = attach(tab, a.sid, 100000u);
    SeqSam& sb = attach(tab, b.sid, 100000u);
    kimi::spec_boost::SeqSamObs obs;
    tab.detach(7u);
    g_allocs = 0u;
    g_count_allocs = true;
    for (uint32_t step = 0u; a.all.size() + 20u < a.text.size() && b.all.size() + 20u < b.text.size(); step++) {
        for (Seq* q : {&a, &b}) {
            SeqSam& s = (q == &a) ? sa : sb;
            DSparkDraftTree t = dspark_tree(q->all.back(), 8u, q->committed(), 1u);
            fuse_seq_draft(&s, q->committed(), 8u, t);
            const uint32_t n = 1u + step % 16u;  // commits up to a wide copy's worth of tokens
            for (uint32_t k = 0u; k < n; k++) q->all.push_back(q->text[q->all.size()]);
        }
        sa.sync_step(a.all, a.committed(), 2u);
        if (step % 3u == 0u) {
            kimi::spec_boost::seq_sam_c1_commit(sb, obs, b.all, b.committed());
        } else {
            sb.sync_step(b.all, b.committed(), 2u);
        }
    }
    tab.detach(a.sid);  // release frees; the context becomes the spare
    tab.attach(6u);     // reuse of the spare
    g_count_allocs = false;
    CHECK(g_allocs == 0u, "%zu allocation(s) after attach", g_allocs.load());
    CHECK(sb.size() + 1u >= 80000u && tab.get(6u) != nullptr, "the run crossed SAM rebuilds (b at %u)", sb.size());
}

void test_bypass_mask() {
    std::printf("[12] bypass SAM mask\n");
    using kimi::spec_boost::sam_tree_rows_mask;
    const SamGraceConfig cfg = engine_cfg();
    for (uint32_t n = 1u; n <= DSPARK_MAX_TREE_NODES; n++) {
        CHECK(kimi::spec_boost::sam_mask_in_tree(sam_tree_rows_mask(n), n), "n %u: mask passes the engine check", n);
        CHECK(!kimi::spec_boost::sam_mask_in_tree(0xFFFFFFFFu, n), "n %u: the old all-ones mask fails it", n);
        uint32_t path[DSPARK_MAX_TREE_NODES] = {};
        for (uint32_t i = 0u; i < n; i++) path[i] = i;
        for (uint32_t acc = 0u; acc < n; acc++) {
            uint32_t p1 = 0u, a1 = 0u, p2 = 0u, a2 = 0u;
            sam_grace_count_path_hits(0xFFFFFFFFu, n, path, acc, &p1, &a1);
            sam_grace_count_path_hits(sam_tree_rows_mask(n), n, path, acc, &p2, &a2);
            CHECK(p1 == p2 && a1 == a2, "n %u acc %u: same counts", n, acc);
        }
        SamGraceCtx *c1 = nullptr, *c2 = nullptr;
        sam_grace_init_session(&cfg, &c1);
        sam_grace_init_session(&cfg, &c2);
        for (uint32_t step = 0u; step < 20u; step++) {
            const uint32_t acc = (step * 7u) % n;
            sam_grace_observe_path(c1, 0xFFFFFFFFu, n, path, acc);
            sam_grace_observe_path(c2, sam_tree_rows_mask(n), n, path, acc);
        }
        const float e1 = sam_grace_ema_acceptance(c1), e2 = sam_grace_ema_acceptance(c2);
        CHECK(std::memcmp(&e1, &e2, sizeof(e1)) == 0, "n %u: bit-identical SAM acceptance", n);
        sam_grace_free(c1);
        sam_grace_free(c2);
    }
}

void test_token_bound() {
    std::printf("[13] token bound at the scheduler's page capacity\n");
    using kimi::spec_boost::seq_committed_bound;
    using kimi::spec_boost::seq_tokens_need;
    // Replicated, logical context 2000: 8 pages of 256 per sequence; a 1900-token prompt can commit through 2048.
    const uint32_t bound = seq_committed_bound(1900u, 8u, 256u);
    CHECK(bound == 2048u, "bound %u (logical context 2000, 8 pages)", bound);
    CHECK(seq_committed_bound(5000u, 8u, 256u) == 5000u, "a prompt beyond the pages bounds itself");
    Table tab;
    tab.enable(engine_cfg());
    Seq a = make_seq(1u, 1000u, 37u, 1900u, 2100u);
    std::vector<uint32_t> all;
    all.reserve(size_t(bound) + 1u);  // acquire
    const size_t cap0 = all.capacity();
    all.assign(a.text.begin(), a.text.begin() + 1901);
    SeqSam& s = attach(tab, a.sid, bound);
    CHECK(s.sync(all, 1900u), "prompt");
    for (uint32_t c = 1901u; c <= bound; c++) {
        CHECK(seq_tokens_need(all.size(), 65u, bound) <= cap0, "need at %zu within the acquire reserve", all.size());
        all.push_back(a.text[all.size()]);  // commits through position `bound`: committed + root
        CHECK(s.sync(all, c), "committed %u: caught up", c);
    }
    CHECK(all.capacity() == cap0 && all.size() == size_t(bound) + 1u, "token list holds bound + root unreallocated");
    CHECK(s.size() == bound, "index at the bound (%u)", s.size());
    all.push_back(a.text[all.size()]);  // bound + 1: beyond what the scheduler admits
    CHECK(!s.sync(all, bound + 1u) && s.size() == bound, "bound + 1 is not indexed (%u)", s.size());
}

// A prompt with exact repeats (code read twice, JSON shapes): `n` tokens.
std::vector<uint32_t> agent_prompt(uint32_t n, uint32_t seed) {
    std::mt19937 g(seed);
    std::vector<std::vector<uint32_t>> files;
    std::vector<uint32_t> out;
    out.reserve(n);
    while (out.size() < n) {
        if (files.empty() || g() % 10u < 4u) {
            std::vector<uint32_t> f(100u + g() % 400u);
            for (auto& t : f) t = 100u + g() % 5000u;
            files.push_back(f);
            out.insert(out.end(), f.begin(), f.end());
        } else {
            const auto& f = files[g() % files.size()];
            out.insert(out.end(), f.begin(), f.end());
        }
    }
    out.resize(n);
    return out;
}

bool same_index(const SeqSam& a, const SeqSam& b) {
    if (a.history.tokens() != b.history.tokens()) return false;
    const auto& h = a.history.tokens();
    for (uint32_t len : {1u, 4u, 16u, 64u}) {
        for (uint32_t back : {0u, 7u, 300u}) {
            if (h.size() < size_t(len) + back) continue;
            const uint32_t* tail = h.data() + h.size() - back - len;
            SamQueryResult q1{}, q2{};
            sam_grace_query(a.sam, tail, len, &q1);
            sam_grace_query(b.sam, tail, len, &q2);
            if (std::memcmp(&q1, &q2, sizeof(q1)) != 0) return false;
            DSparkDraftTree f1 = dspark_tree(tail[len - 1u], 8u, 0u, 3u), f2 = f1;
            SamFuseStats s1{}, s2{};
            sam_grace_fuse_tree(a.sam, tail, len, 8u, 1u, &f1, nullptr, &s1);
            sam_grace_fuse_tree(b.sam, tail, len, 8u, 1u, &f2, nullptr, &s2);
            if (!same_tree(f1, f2) || s1.sam_node_mask != s2.sam_node_mask) return false;
        }
    }
    return true;
}

const int kNoCores[2] = {-1, -1};

void test_hit_first_decode_step() {
    std::printf("[14] 100K cached prefix + 300-token suffix: gate open at the first decode step\n");
    using kimi::spec_boost::kSeqSamPrefillTokens;
    const uint32_t hit = 100000u, n_prompt = 100300u;
    // The answer re-emits a passage of the cached prefix (a file the agent read), as in a tool-call turn.
    auto text = agent_prompt(n_prompt, 14u);
    const std::vector<uint32_t> passage(text.begin() + 90000, text.begin() + 90200);
    text.insert(text.end(), passage.begin(), passage.end());
    for (bool with_ingest : {true, false}) {
        Table tab;
        tab.enable(engine_cfg());
        CHECK(tab.start_worker(kNoCores), "helper started");
        const std::vector<uint32_t> prompt(text.begin(), text.begin() + n_prompt);
        SeqSam* idx = &attach(tab, 1u, n_prompt + 1000u);
        if (with_ingest) tab.ingest_prefix_async(1u, prompt.data(), hit);  // acquire, after the fence
        // Prefill pass of the 300-token suffix, then its finalize (KimiEngine::prefill_chunk_committed).
        idx = tab.get(1u);
        idx->sync(prompt, n_prompt, kSeqSamPrefillTokens);
        std::vector<uint32_t> all(prompt);
        all.reserve(n_prompt + 200u);
        all.push_back(text[n_prompt]);  // the first token: the pending root
        uint32_t closed = 0u, fused = 0u;
        kimi::spec_boost::SeqSamObs obs;
        for (uint32_t step = 0u; step < 8u; step++) {
            const bool open = idx->size() + 1u == all.size();  // KimiEngine::c1_sam()
            closed += open ? 0u : 1u;
            DSparkDraftTree t = dspark_tree(all.back(), 8u, uint32_t(all.size() - 1u), 1u);
            fused += fuse_seq_draft(idx, uint32_t(all.size() - 1u), 8u, t) != 0u ? 1u : 0u;
            for (int j = 0; j < 3; j++) all.push_back(text[all.size()]);
            kimi::spec_boost::seq_sam_c1_commit(*idx, obs, all, uint32_t(all.size() - 1u));
        }
        if (with_ingest) {
            CHECK(closed == 0u && fused > 0u, "gate open from step 1 (closed %u of 8, fused %u)", closed, fused);
        } else {
            CHECK(closed == 8u, "without the prefix ingest the gate stays closed (%u of 8)", closed);
        }
        std::printf("  %s: gate closed in %u of 8 steps, SAM proposals in %u\n",
                    with_ingest ? "prefix ingested at acquire" : "no prefix ingest", closed, fused);
    }
}

void test_async_matches_sync() {
    std::printf("[15] helper ingest equals the synchronous reference\n");
    Table async_tab, sync_tab;
    async_tab.enable(engine_cfg());
    sync_tab.enable(engine_cfg());
    CHECK(async_tab.start_worker(kNoCores), "helper started");
    std::mt19937 g(15u);
    std::vector<std::vector<uint32_t>> prompts;
    for (uint32_t i = 0u; i < 6u; i++) {
        const uint32_t n = (i == 5u) ? 200000u : 1u + g() % 60000u;
        prompts.push_back(agent_prompt(n, 100u + i));
    }
    for (uint32_t i = 0u; i < prompts.size(); i++) {  // all queued before any is read
        attach(async_tab, i, uint32_t(prompts[i].size()));
        async_tab.ingest_prefix_async(i, prompts[i].data(), uint32_t(prompts[i].size()));
    }
    for (uint32_t i = 0u; i < prompts.size(); i++) {
        attach(sync_tab, i, uint32_t(prompts[i].size()));
        sync_tab.get(i)->ingest_prefix(prompts[i].data(), uint32_t(prompts[i].size()));
        CHECK(same_index(*async_tab.get(i), *sync_tab.get(i)), "prompt %u (%zu tokens): same index", i,
              prompts[i].size());
        CHECK(async_tab.get(i)->size() == prompts[i].size(), "prompt %u: history holds the prefix", i);
    }
}

struct SlowHook {
    std::atomic<uint32_t> entered{0u}, ran{0u};
    uint32_t sleep_ms = 30u;
};
void slow_hook(void* arg) {
    auto* h = static_cast<SlowHook*>(arg);
    h->entered++;
    std::this_thread::sleep_for(std::chrono::milliseconds(h->sleep_ms));
    h->ran++;
}

// Holds the helper inside its next job until open() (the test decides when a job may finish).
struct Latch {
    std::mutex mu;
    std::condition_variable cv;
    bool is_open = false;
    std::atomic<uint32_t> entered{0u};
    void open() {
        {
            std::lock_guard<std::mutex> lk(mu);
            is_open = true;
        }
        cv.notify_all();
    }
    void wait_entered(uint32_t n) {
        while (entered.load() < n) std::this_thread::yield();
    }
};
void latch_hook(void* arg) {
    auto* l = static_cast<Latch*>(arg);
    l->entered++;
    std::unique_lock<std::mutex> lk(l->mu);
    l->cv.wait(lk, [&]() { return l->is_open; });
}

void test_join_before_use() {
    std::printf("[16] the first access blocks until the running job finishes\n");
    Table tab;
    tab.enable(engine_cfg());
    Latch latch;
    tab.set_job_hook(latch_hook, &latch);
    CHECK(tab.start_worker(kNoCores), "helper started");
    const auto prompt = agent_prompt(50000u, 16u);
    attach(tab, 2u, 60000u);
    tab.ingest_prefix_async(2u, prompt.data(), 50000u);
    latch.wait_entered(1u);  // the helper runs this job and is held inside it
    CHECK(tab.ingest_pending(2u) && tab.attached(2u), "job running, index present without waiting");
    std::atomic<bool> returned{false};
    uint32_t seen = 0u;
    std::thread reader([&]() {
        seen = tab.get(2u)->size();
        returned = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!returned.load(), "get() did not return while the job runs");
    latch.open();
    reader.join();
    CHECK(returned.load() && seen == 50000u && !tab.ingest_pending(2u), "get() returned the complete index (%u)",
          seen);
}

void test_ingest_allocates_nothing() {
    std::printf("[17] the helper's ingest allocates nothing\n");
    Table tab;
    tab.enable(engine_cfg());
    CHECK(tab.start_worker(kNoCores), "helper started");
    const auto p1 = agent_prompt(120000u, 171u), p2 = agent_prompt(9000u, 172u);
    attach(tab, 3u, 130000u);
    attach(tab, 4u, 10000u);
    g_allocs = 0u;
    g_count_allocs = true;
    tab.ingest_prefix_async(3u, p1.data(), 120000u);
    tab.ingest_prefix_async(4u, p2.data(), 9000u);
    const bool done = tab.get(3u) && tab.get(4u);
    g_count_allocs = false;
    CHECK(done && g_allocs == 0u, "%zu allocation(s) during the helper's ingest", g_allocs.load());
}

void test_release_while_running() {
    std::printf("[18] release, reuse and teardown while the helper runs\n");
    const auto prompt = agent_prompt(40000u, 18u);
    SlowHook hook;
    uint32_t before_teardown = 0u;
    {
        Table tab;
        tab.enable(engine_cfg());
        tab.set_job_hook(slow_hook, &hook);
        CHECK(tab.start_worker(kNoCores), "helper started");
        attach(tab, 5u, 50000u);
        tab.ingest_prefix_async(5u, prompt.data(), 40000u);
        while (hook.entered.load() < 1u) std::this_thread::yield();  // the job is running
        tab.detach(5u);  // release (or cancel) of a running job: waits for it
        CHECK(hook.ran.load() == 1u && !tab.attached(5u) && tab.has_spare() && tab.spare_capacity() >= 50000u,
              "release waited for the running job and returned the context with its storage");
        SeqSam& reused = attach(tab, 5u, 50000u);  // slot reuse: a fresh, empty index
        CHECK(reused.size() == 0u, "reused slot starts empty");
        tab.ingest_prefix_async(5u, prompt.data(), 1000u);
        CHECK(tab.get(5u)->size() == 1000u, "reused slot gets its own prefix");
        before_teardown = hook.ran.load();
        attach(tab, 6u, 50000u);
        attach(tab, 7u, 50000u);
        tab.ingest_prefix_async(6u, prompt.data(), 40000u);
        tab.ingest_prefix_async(7u, prompt.data(), 30000u);
    }  // teardown with queued jobs: the helper finishes them, then exits
    CHECK(hook.ran.load() == before_teardown + 2u, "teardown ran the two queued jobs (%u -> %u)", before_teardown,
          hook.ran.load());
}

void test_cancel_queued_job() {
    std::printf("[19] release of a not-started job returns at once; a running job is waited for\n");
    const auto pa = agent_prompt(40000u, 191u), pb = agent_prompt(30000u, 192u);
    Latch latch;
    Table tab;
    tab.enable(engine_cfg());
    tab.set_job_hook(latch_hook, &latch);
    CHECK(tab.start_worker(kNoCores), "helper started");
    attach(tab, 1u, 50000u);
    attach(tab, 2u, 50000u);
    tab.ingest_prefix_async(1u, pa.data(), 40000u);
    latch.wait_entered(1u);                          // A runs, held
    tab.ingest_prefix_async(2u, pb.data(), 30000u);  // B queued behind it
    tab.detach(2u);                                  // returns although the helper is still held on A
    CHECK(!tab.attached(2u) && !tab.ingest_pending(2u), "B's job dropped, slot detached");
    SeqSam& b2 = attach(tab, 2u, 50000u);           // slot reuse: clean and empty
    CHECK(b2.size() == 0u && !tab.ingest_pending(2u), "reused slot is empty with no job");
    std::atomic<bool> released{false};
    std::thread releaser([&]() {
        tab.detach(1u);
        released = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!released.load(), "release of the running job A waits for it");
    latch.open();
    releaser.join();
    CHECK(released.load() && !tab.attached(1u) && latch.entered.load() == 1u,
          "A finished, then released; B's job never ran (%u job(s) entered)", latch.entered.load());
}

void test_own_job_runs_inline() {
    std::printf("[20] a job queued behind another sequence's runs on the reader's thread\n");
    const auto pa = agent_prompt(40000u, 201u), pb = agent_prompt(60000u, 202u);
    Latch latch;
    Table tab, ref;
    tab.enable(engine_cfg());
    ref.enable(engine_cfg());
    tab.set_job_hook(latch_hook, &latch);
    CHECK(tab.start_worker(kNoCores), "helper started");
    attach(tab, 1u, 50000u);
    attach(tab, 2u, 70000u);
    tab.ingest_prefix_async(1u, pa.data(), 40000u);
    latch.wait_entered(1u);  // A runs, held for the rest of the test
    tab.ingest_prefix_async(2u, pb.data(), 60000u);
    SeqSam* b = tab.get(2u);  // must not wait for A
    attach(ref, 2u, 70000u).ingest_prefix(pb.data(), 60000u);
    CHECK(b && b->size() == 60000u && same_index(*b, *ref.get(2u)) && tab.ingest_pending(1u),
          "B complete and equal to the synchronous ingest while A still runs");
    latch.open();
    CHECK(tab.get(1u)->size() == 40000u && latch.entered.load() == 1u, "A finished on the helper; B never ran there");
}

void test_c1_query_not_decoding() {
    std::printf("[21] the C=1 query of a sequence that is not decoding does not wait\n");
    const auto p = agent_prompt(40000u, 211u);
    Latch latch;
    Table tab;
    tab.enable(engine_cfg());
    tab.set_job_hook(latch_hook, &latch);
    CHECK(tab.start_worker(kNoCores), "helper started");
    attach(tab, 3u, 50000u);
    tab.ingest_prefix_async(3u, p.data(), 40000u);
    latch.wait_entered(1u);
    CHECK(kimi::spec_boost::seq_sam_c1_query(tab, 3u, false, 40001u) == nullptr && tab.ingest_pending(3u),
          "a prefilling sequence: no context, no wait");
    latch.open();
    CHECK(kimi::spec_boost::seq_sam_c1_query(tab, 3u, true, 40001u) == tab.get(3u)->sam,
          "the decoding sequence gets its index once complete");
}

uint64_t index_digest(const SeqSam& s) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t t : s.history.tokens()) h = (h ^ t) * 1099511628211ull;
    return h ^ sam_grace_session_digest(s.sam);
}

struct Probe {
    uint32_t pos;
    uint64_t digest;
    DSparkDraftTree fused;
    uint32_t fuse_mask, bypassed, copy_n, copy_match;
    DSparkDraftTree bypass;
    uint32_t copy[64];
};

// Digest plus the three query results of an index caught up to `pos` (tokens[pos] is the pending root).
Probe probe(const SeqSam& s, const std::vector<uint32_t>& tokens, uint32_t pos) {
    Probe p{};
    p.pos = pos;
    p.digest = index_digest(s);
    p.fused = dspark_tree(tokens[pos], 8u, pos, 6u);
    p.fuse_mask = fuse_seq_draft(&s, pos, 8u, p.fused);
    uint32_t h_len = 0u;
    const uint32_t* h = s.history.tail(64u, &h_len);
    SamFuseStats st{};
    sam_grace_try_bypass(s.sam, h, h_len, tokens[pos], pos, 8u, 1u, &p.bypass, nullptr, &st, &p.bypassed);
    p.copy_n = sam_grace_wide_copy(s.sam, tokens.data(), pos, p.copy, 63u, 1u, &p.copy_match);
    return p;
}

bool same_probe(const Probe& a, const Probe& b) {
    return a.pos == b.pos && a.digest == b.digest && same_tree(a.fused, b.fused) && a.fuse_mask == b.fuse_mask &&
           a.bypassed == b.bypassed && (!a.bypassed || same_tree(a.bypass, b.bypass)) && a.copy_n == b.copy_n &&
           a.copy_match == b.copy_match &&
           std::memcmp(a.copy, b.copy, sizeof(uint32_t) * a.copy_n) == 0;
}

// One random ingest schedule over `tokens`; probes `out` at caught-up positions (about one in `every` operations).
void run_schedule(const std::vector<uint32_t>& tokens, uint32_t kind, uint32_t seed, std::vector<Probe>& out) {
    using namespace kimi::spec_boost;
    std::mt19937 gen(seed);
    auto g = [&]() { return uint32_t(gen()); };
    const uint32_t n = uint32_t(tokens.size()) - 1u;  // the last token stays the pending root
    Table tab;
    tab.enable(engine_cfg());
    SeqSam& s = attach(tab, 1u, n + 1u);
    SeqSamObs obs;
    uint32_t pos = 0u, ops = 0u;
    auto sample = [&]() {
        if (s.size() == pos && pos > 0u && (ops++ % 5u == 0u || g() % 7u == 0u)) out.push_back(probe(s, tokens, pos));
    };
    if (kind == 1u) {  // prefix-cache hit at a block boundary, seeded in one piece
        pos = std::min(n - 1u, 256u * (1u + g() % (n / 256u)));
        s.ingest_prefix(tokens.data(), pos);
        sample();
    }
    const uint32_t prompt_end = std::min(n, pos + 1u + g() % std::max(2u, n / 2u));
    while (pos < prompt_end) {  // prefill chunks of random sizes, each finalized
        pos = std::min(prompt_end, pos + 1u + g() % 5000u);
        s.sync(tokens, pos, kSeqSamPrefillTokens);
        sample();
    }
    while (pos < n) {
        const uint32_t r = g() % 10u;
        if (kind >= 2u && r == 0u) {  // a lag: tokens committed while this index was not fed, then a catch-up
            pos = std::min(n, pos + 1u + g() % 30000u);
            const uint32_t n_seqs = 1u + g() % 16u;
            while (s.size() != pos) {
                if (kind == 2u) {
                    s.sync_step(tokens, pos, n_seqs);
                } else {
                    if (pos < n) pos++;  // a C=1 step commits its root while catching up
                    seq_sam_c1_commit(s, obs, tokens, pos);
                }
            }
        } else {
            pos = std::min(n, pos + 1u + g() % 64u);  // decode commits, up to a wide copy
            if (r % 2u) {
                seq_sam_c1_commit(s, obs, tokens, pos);
            } else {
                s.sync_step(tokens, pos, 1u + g() % 16u);
            }
        }
        sample();
    }
}

void test_pure_state() {
    std::printf("[22] index state is a pure function of the committed tokens\n");
    std::mt19937 gen(22u);
    auto g = [&]() { return uint32_t(gen()); };
    uint32_t probes = 0u, bad = 0u, schedules = 0u;
    for (uint32_t list = 0u; list < 3u; list++) {
        const uint32_t len = list == 0u ? 200000u : 5000u + g() % 90000u;
        const auto tokens = agent_prompt(len, 2200u + list);
        std::vector<Probe> got;
        for (uint32_t kind = 0u; kind < 4u; kind++) {
            for (uint32_t rep = 0u; rep < 2u; rep++, schedules++) run_schedule(tokens, kind, g(), got);
        }
        std::sort(got.begin(), got.end(), [](const Probe& a, const Probe& b) { return a.pos < b.pos; });
        // Reference: one token per ingest call from the start.
        Table ref_tab;
        ref_tab.enable(engine_cfg());
        SeqSam& ref = attach(ref_tab, 1u, len + 1u);
        uint32_t at = 0u;
        for (const Probe& p : got) {
            while (at < p.pos) ref.sync(tokens, ++at);
            probes++;
            if (!same_probe(p, probe(ref, tokens, p.pos))) {
                if (bad++ < 5u) CHECK(false, "list %u position %u differs from the token-by-token ingest", list, p.pos);
            }
        }
    }
    CHECK(bad == 0u, "%u of %u probes differ", bad, probes);
    std::printf("  %u schedules, %u probed positions, %u differing\n", schedules, probes, bad);
}

// Renamed repeats: a fixed structural template whose parameter slots take fresh identifiers per repeat, with random
// structural edits so that matches end inside the template and span 6, 10 or 16+ skeleton tokens.
std::vector<uint32_t> renamed_repeats(std::mt19937& gen, uint32_t len) {
    std::vector<uint32_t> tmpl(24u + gen() % 24u);
    for (uint32_t i = 0u; i < tmpl.size(); i++) tmpl[i] = (gen() % 3u == 0u) ? 0u : 10u + gen() % 40u;  // 0: parameter
    std::vector<uint32_t> out;
    uint32_t fresh = 5000u;
    while (out.size() < len) {
        const uint32_t edit = gen() % uint32_t(tmpl.size());
        for (uint32_t i = 0u; i < tmpl.size() && out.size() < len; i++) {
            if (i == edit && gen() % 2u == 0u) { out.push_back(60u + gen() % 20u); continue; }
            out.push_back(tmpl[i] ? tmpl[i] : fresh + (i % 4u));
        }
        fresh += 4u;
    }
    return out;
}

void test_skeleton_floor() {
    std::printf("[23] batched fusion: skeleton floor\n");
    using kimi::spec_boost::kSeqSamSkeletonMinWindow;
    const SamGraceConfig cfg = engine_cfg();
    std::mt19937 gen(23u);
    uint32_t cases = 0u, by_window[17] = {}, floor_dropped = 0u, mismatch = 0u, ref_mismatch = 0u;
    uint32_t batched_mismatch = 0u, weak_unpadded = 0u, short_exact_padded = 0u, short_exact_lost = 0u;
    for (uint32_t h = 0u; h < 60u; h++) {
        const auto text = renamed_repeats(gen, 200u + gen() % 400u);
        SamGraceCtx* ctx = nullptr;
        sam_grace_init_session(&cfg, &ctx);
        kimi::spec_boost::SkeletonSam sk(std::min<uint32_t>(cfg.max_tokens, 8192u));
        Table tab;
        tab.enable(cfg);
        SeqSam& seq = attach(tab, 0u, 4096u);
        for (uint32_t cut = 1u; cut < text.size(); cut++) {
            sam_grace_ingest_session(ctx, text.data() + cut - 1u, 1u);
            sk.append(text[cut - 1u]);
            const std::vector<uint32_t> all(text.begin(), text.begin() + cut + 1u);
            seq.sync(all, cut);
            if (cut < 40u || cut % 3u != 0u) continue;
            const uint32_t root = text[cut];
            const uint32_t tl = std::min(cut, 64u);
            const uint32_t* tail = text.data() + cut - tl;
            uint32_t qbuf[65];
            std::memcpy(qbuf, tail, tl * sizeof(uint32_t));
            qbuf[tl] = root;
            kimi::spec_boost::SkeletonHit hit{};
            const bool sk_hit = sk.query(qbuf, tl + 1u, hit);
            for (uint32_t rows : {4u, 8u, 12u}) {
                const DSparkDraftTree d = dspark_tree(root, rows / 2u, cut, 7u);
                DSparkDraftTree ref = d, f0 = d, f16 = d, fnone = d;
                SamFuseStats s_ref{}, s0{}, s16{}, snone{};
                sam_grace_fuse_tree(ctx, tail, tl, rows, 1u, &ref, nullptr, &s_ref);
                sam_grace_fuse_tree_skeleton_floor(ctx, tail, tl, rows, 1u, &f0, nullptr, &s0, 0u);
                sam_grace_fuse_tree_skeleton_floor(ctx, tail, tl, rows, 1u, &f16, nullptr, &s16,
                                                   kSeqSamSkeletonMinWindow);
                sam_grace_fuse_tree_skeleton_floor(ctx, tail, tl, rows, 1u, &fnone, nullptr, &snone, UINT32_MAX);
                if (!same_tree(ref, f0) || std::memcmp(&s_ref.sam_node_mask, &s0.sam_node_mask, 4) != 0) ref_mismatch++;
                const bool keeps = !sk_hit || hit.window >= kSeqSamSkeletonMinWindow;
                const DSparkDraftTree& want = keeps ? ref : fnone;
                const uint32_t want_mask = keeps ? s_ref.sam_node_mask : snone.sam_node_mask;
                if (!same_tree(f16, want) || s16.sam_node_mask != want_mask) mismatch++;
                if (!same_tree(ref, f16)) floor_dropped++;
                if (sk_hit) by_window[std::min(hit.window, 16u)]++;
                cases++;
                // The batched fusion is the floored fusion: short exact matches still pad, short structural
                // matches propose nothing.
                DSparkDraftTree got = d, want_b = f16;
                const uint32_t got_mask = fuse_seq_draft(&seq, cut, rows, got);
                SamFuseStats st_b = s16;
                kimi::spec_boost::clamp_sam_stats_to_tree(d, want_b, st_b);
                if (!same_tree(got, want_b) || got_mask != st_b.sam_node_mask) batched_mismatch++;
                const bool short_skeleton = sk_hit && hit.window < kSeqSamSkeletonMinWindow;
                if (short_skeleton && ref.num_nodes > d.num_nodes && got.num_nodes < ref.num_nodes) weak_unpadded++;
                if (!short_skeleton && s_ref.match_len < 8u && ref.num_nodes > d.num_nodes) {
                    short_exact_padded += (got.num_nodes == ref.num_nodes) ? 1u : 0u;
                    short_exact_lost += (got.num_nodes != ref.num_nodes) ? 1u : 0u;
                }
            }
        }
        sam_grace_free(ctx);
    }
    CHECK(ref_mismatch == 0u, "floor 0 differs from sam_grace_fuse_tree in %u of %u cases", ref_mismatch, cases);
    CHECK(mismatch == 0u, "floor %u: %u of %u cases differ from the expected tree", kSeqSamSkeletonMinWindow, mismatch,
          cases);
    CHECK(by_window[6] > 0u && by_window[10] > 0u && by_window[16] > 0u, "windows reached: 6:%u 10:%u 16:%u",
          by_window[6], by_window[10], by_window[16]);
    // Built with -DKIMI_BATCH_SAM_SKELETON_FLOOR=0 the batched fusion is the reference everywhere.
    const bool floored = kSeqSamSkeletonMinWindow > 0u;
    CHECK(floored ? floor_dropped > 0u : floor_dropped == 0u, "the floor changes %u trees", floor_dropped);
    CHECK(batched_mismatch == 0u, "batched fusion differs from the floored fusion in %u cases", batched_mismatch);
    CHECK(short_exact_lost == 0u && short_exact_padded > 0u, "short exact matches: %u padded as before, %u not",
          short_exact_padded, short_exact_lost);
    CHECK(floored ? weak_unpadded > 0u : weak_unpadded == 0u, "a short structural match no longer pads (%u)",
          weak_unpadded);
    std::printf("  %u cases, skeleton hits by window 6:%u 10:%u 16:%u, trees changed by the floor %u, short structural "
                "padding removed %u, short exact padding kept %u\n",
                cases, by_window[6], by_window[10], by_window[16], floor_dropped, weak_unpadded, short_exact_padded);

    // A four-token exact match with seven continuation tokens fills the allotted rows from a two-node drafted tree,
    // as sam_grace_fuse_tree does.
    {
        Table t4;
        t4.enable(cfg);
        std::vector<uint32_t> txt;
        for (uint32_t i = 0u; i < 30u; i++) txt.push_back(20000u + i);
        for (uint32_t i = 0u; i < 4u; i++) txt.push_back(30000u + i);  // w x y z
        for (uint32_t i = 0u; i < 7u; i++) txt.push_back(31000u + i);  // its continuation
        for (uint32_t i = 0u; i < 20u; i++) txt.push_back(40000u + i);
        for (uint32_t i = 0u; i < 4u; i++) txt.push_back(30000u + i);  // w x y + root z
        SeqSam& q = attach(t4, 3u);
        const uint32_t c = uint32_t(txt.size()) - 1u;
        q.sync(txt, c);
        DSparkDraftTree got = dspark_tree(txt.back(), 2u, c, 4u), want = got;
        const DSparkDraftTree drafted = got;
        const uint32_t mask = fuse_seq_draft(&q, c, 8u, got);
        SamFuseStats st{};
        sam_grace_fuse_tree(q.sam, txt.data() + c - std::min(c, 64u), std::min(c, 64u), 8u, 1u, &want, nullptr, &st);
        kimi::spec_boost::clamp_sam_stats_to_tree(drafted, want, st);
        CHECK(st.match_len == 4u && want.num_nodes == 8u, "reference: match %u, %u rows", st.match_len, want.num_nodes);
        CHECK(same_tree(got, want) && mask == st.sam_node_mask && got.num_nodes == 8u,
              "short exact match fills the allotment (%u rows)", got.num_nodes);
    }

    // A verbatim copy (exact-token branch) is still proposed in full by the batched fusion.
    Table tab;
    tab.enable(cfg);
    std::vector<uint32_t> doc;
    for (uint32_t i = 0u; i < 120u; i++) doc.push_back(1000u + (i * 7919u) % 5003u);
    std::vector<uint32_t> text = doc;
    text.insert(text.end(), doc.begin(), doc.begin() + 40);  // the copy has started: 40 tokens repeated
    SeqSam& s = attach(tab, 0u);
    std::vector<uint32_t> all(text.begin(), text.end());
    const uint32_t committed = uint32_t(all.size()) - 1u;
    s.sync(all, committed);
    for (uint32_t rows : {4u, 8u, 16u}) {
        DSparkDraftTree t = dspark_tree(all.back(), 2u, committed, 9u);
        const uint32_t mask = fuse_seq_draft(&s, committed, rows, t);
        uint32_t chain = 0u;
        for (uint32_t i = 1u, cur = 0u; i < t.num_nodes; i++) {
            if (((mask >> i) & 1u) && t.parents[i] == int32_t(cur) && t.tokens[i] == doc[40u + chain]) {
                cur = i;
                chain++;
            }
        }
        CHECK(chain + 1u >= rows - 1u, "rows %u: copy chain of %u SAM rows", rows, chain);
    }
}

}  // namespace

int main() {
    test_two_sequences_interleaved();
    test_order_independent();
    test_committed_only_after_mixed_steps();
    test_catch_up_is_bounded();
    test_pool_reuse();
    test_fusion_properties();
    test_matches_c1_fusion();
    test_c1_commit_boundary();
    test_c1_catch_up();
    test_limit();
    test_no_allocation_after_attach();
    test_bypass_mask();
    test_token_bound();
    test_hit_first_decode_step();
    test_async_matches_sync();
    test_join_before_use();
    test_ingest_allocates_nothing();
    test_release_while_running();
    test_cancel_queued_job();
    test_own_job_runs_inline();
    test_c1_query_not_decoding();
    test_pure_state();
    test_skeleton_floor();
    if (g_fail) {
        std::printf("test_batch_sam_host: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_batch_sam_host: all checks passed\n");
    return 0;
}
