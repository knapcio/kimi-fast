// test_batch_sam_host.cpp — Host-only checks of the per-sequence SAM indexes (seq_sam.hpp) that batched steps fuse
// into their DSpark trees and that the C=1 path shares.
//
//   1. Two sequences with different histories, interleaved over batched steps: each tree gets its own sequence's
//      copy continuation, never the other's.
//   2. The trees and SAM masks do not depend on the order in which a step lists its sequences, including while
//      long histories are still being caught up.
//   3. After prefill, C=1 commits, batched steps, a return to C=1, a one-row step and a prefix-cache catch-up, the
//      index holds exactly the committed tokens (never the pending root) and answers like a fresh SAM built from them.
//   4. A lag longer than the step allowance is ingested in bounded slices; no fusion until the index is caught up.
//   5. Pool: a context reused by another sequence answers like a fresh one; a disabled table has no indexes.
//   6. Fusion keeps the allotted rows, leaves a tree without a match bit-identical, keeps a valid topology and the
//      DSpark nodes' IRLS metadata, and marks exactly the SAM-only nodes.
//   7. The per-sequence fusion equals sam_grace_fuse_tree on an engine-style context fed the same tokens.
//
// Build: make -C spec_boost_v7 test_batch_sam_host                (CUDA headers from CUDA_HOME)
//        make -C spec_boost_v7 test_batch_sam_host HOST_STUBS=1   (no CUDA toolkit required)
#include "seq_sam.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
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

using kimi::spec_boost::SeqSam;
using kimi::spec_boost::SeqSamTable;
using kimi::spec_boost::fuse_seq_draft;

constexpr uint32_t kSlots = 8u;
using Table = SeqSamTable<kSlots>;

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

bool valid_topology(const DSparkDraftTree& t, uint32_t rows) {
    if (t.num_nodes == 0u || t.num_nodes > rows || t.parents[0] != -1) return false;
    for (uint32_t i = 1u; i < t.num_nodes; i++) {
        if (t.parents[i] < 0 || uint32_t(t.parents[i]) >= i) return false;
        if (t.depths[i] != t.depths[t.parents[i]] + 1u || t.depths[i] >= rows) return false;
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
        Seq& s = *order[i];
        out[i].tree = dspark_tree(s.all.back(), rows, s.committed(), s.sid);
        out[i].mask = fuse_seq_draft(tab.get(s.sid), s.committed(), rows, out[i].tree);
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
    for (Seq* s : {&a, &b}) {
        CHECK(tab.reserve_spare(), "reserve");
        tab.attach(s->sid);
        CHECK(tab.get(s->sid)->sync(s->all, s->committed()), "prefill sync");
    }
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
    for (auto* p : {&a1, &b1, &c1}) { t1.reserve_spare(); t1.attach(p->sid); }
    for (auto* p : {&c2, &a2, &b2}) { t2.reserve_spare(); t2.attach(p->sid); }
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
    Seq a = make_seq(3u, 2000u, 41u, 0u, 3000u);
    a.all.clear();
    tab.reserve_spare();
    tab.attach(a.sid);
    SeqSam& s = *tab.get(a.sid);
    // C=1 prefill of 300 tokens in two chunks (exec_prefill_local: reset at position 0, then append chunks).
    s.history.reset(s.sam);
    s.history.append(s.sam, a.text.data(), 200u);
    s.history.append(s.sam, a.text.data() + 200u, 100u);
    a.all.assign(a.text.begin(), a.text.begin() + 301u);  // prompt + first emitted token (the root)
    // C=1 spec commits: root + accepted drafts (c1_note_spec_commit), five steps of 4 tokens.
    for (int k = 0; k < 5; k++) {
        const uint32_t c = a.committed();
        s.history.append(s.sam, a.text.data() + c, 4u);
        for (int j = 0; j < 4; j++) a.all.push_back(a.text[a.all.size()]);
    }
    CHECK(s.size() == a.committed(), "C=1 commits keep history == committed (%u vs %u)", s.size(), a.committed());
    // Batched steps with a peer.
    Seq b = make_seq(6u, 6000u, 29u, 500u, 3000u);
    tab.reserve_spare();
    tab.attach(b.sid);
    for (int k = 0; k < 6; k++) batched_step(tab, {&a, &b}, 5u);
    CHECK(s.size() == a.committed(), "batched commits synced (%u vs %u)", s.size(), a.committed());
    // Back to C=1: the switch syncs (no rebuild), then a one-row step appends its root.
    CHECK(s.sync(a.all, a.committed()), "switch sync");
    s.history.append(s.sam, &a.all.back(), 1u);
    a.all.push_back(a.text[a.all.size()]);
    CHECK(s.size() == a.committed(), "one-row step");
    // Another shared period, with a new peer that arrives with a 12000-token prefix-cache hit.
    Seq c = make_seq(7u, 9000u, 61u, 12000u, 14000u);
    tab.reserve_spare();
    tab.attach(c.sid);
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
    tab.reserve_spare();
    tab.attach(a.sid);
    SeqSam& s = *tab.get(a.sid);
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
    std::printf("[5] pool reuse and disabled table\n");
    Table off;
    CHECK(off.reserve_spare() && off.idle() == 0u, "disabled table allocates nothing");
    off.attach(1u);
    CHECK(off.get(1u) == nullptr, "disabled table has no index");
    Table tab;
    tab.enable(engine_cfg());
    CHECK(tab.get(2u) == nullptr && tab.get(kSlots) == nullptr, "unattached / out of range");
    tab.reserve_spare();
    tab.attach(2u);
    Seq x = make_seq(2u, 4000u, 19u, 2000u, 2100u);
    tab.get(2u)->sync(x.all, x.committed());
    SamGraceCtx* used = tab.get(2u)->sam;
    tab.detach(2u);
    CHECK(tab.get(2u) == nullptr && tab.idle() == 1u, "detach returns the context");
    CHECK(tab.reserve_spare() && tab.idle() == 1u, "an idle context is reused, not allocated");
    tab.attach(5u);
    CHECK(tab.get(5u) && tab.get(5u)->sam == used && tab.get(5u)->size() == 0u, "reused context starts empty");
    SamQueryResult q{};
    sam_grace_query(tab.get(5u)->sam, x.all.data() + x.committed() - 8u, 8u, &q);
    CHECK(q.num_branches == 0u, "nothing of the previous sequence survives");
    Seq y = make_seq(5u, 7000u, 13u, 900u, 1000u);
    tab.get(5u)->sync(y.all, y.committed());
    const std::vector<uint32_t> want(y.all.begin(), y.all.end() - 1);
    CHECK(answers_like_fresh(*tab.get(5u), want, true), "reused context answers like a fresh one");
    tab.reserve_spare();
    tab.attach(6u);
    CHECK(tab.get(6u) && tab.get(6u)->sam != used && tab.idle() == 0u, "a second sequence gets a new context");
    tab.detach(5u);
    tab.detach(6u);
    CHECK(tab.idle() == 1u && !tab.get(5u) && !tab.get(6u), "at most one spare is kept");
}

void test_fusion_properties() {
    std::printf("[6] fusion keeps rows, topology and IRLS metadata\n");
    Table tab;
    tab.enable(engine_cfg());
    tab.reserve_spare();
    tab.attach(0u);
    SeqSam& s = *tab.get(0u);
    Seq a = make_seq(0u, 1000u, 37u, 200u, 400u);
    s.sync(a.all, a.committed());
    for (uint32_t rows : {2u, 3u, 4u, 6u, 8u, 16u}) {
        DSparkDraftTree t = dspark_tree(a.all.back(), rows, a.committed(), 2u);
        const DSparkDraftTree pre = t;
        const uint32_t mask = fuse_seq_draft(&s, a.committed(), rows, t);
        CHECK(mask != 0u && (mask & 1u) == 0u, "rows %u: SAM rows proposed, root never", rows);
        CHECK(valid_topology(t, rows), "rows %u: topology / row budget", rows);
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
    tab.reserve_spare();
    tab.attach(1u);
    tab.get(1u)->sync(n.all, n.committed());
    DSparkDraftTree t = dspark_tree(n.all.back(), 8u, n.committed(), 4u);
    const DSparkDraftTree pre = t;
    CHECK(fuse_seq_draft(tab.get(1u), n.committed(), 8u, t) == 0u && same_tree(t, pre), "no match: unchanged");
    // Wrong anchor position (index not caught up) and a tree larger than the rows: unchanged.
    t = dspark_tree(a.all.back(), 8u, a.committed(), 2u);
    const DSparkDraftTree pre2 = t;
    CHECK(fuse_seq_draft(&s, a.committed() + 1u, 8u, t) == 0u && same_tree(t, pre2), "lagging index: unchanged");
    CHECK(fuse_seq_draft(&s, a.committed(), 4u, t) == 0u && same_tree(t, pre2), "oversized tree: unchanged");
    CHECK(fuse_seq_draft(nullptr, a.committed(), 8u, t) == 0u && same_tree(t, pre2), "no index: unchanged");
}

void test_matches_c1_fusion() {
    std::printf("[7] same fusion as the C=1 engine context\n");
    SamGraceCtx* c1 = nullptr;
    const SamGraceConfig cfg = engine_cfg();
    sam_grace_init(&cfg, &c1);
    sam_grace_set_session_only(c1, 1u);
    Table tab;
    tab.enable(cfg);
    tab.reserve_spare();
    tab.attach(0u);
    SeqSam& s = *tab.get(0u);
    // A history with exact repeats and a renamed repeat (skeleton branch).
    std::vector<uint32_t> text;
    for (int rep = 0; rep < 6; rep++) {
        for (uint32_t i = 0u; i < 30u; i++) text.push_back((i % 3u == 0u) ? 300u + uint32_t(rep) * 7u + i : 10u + i);
    }
    for (uint32_t cut : {40u, 95u, 131u, 170u}) {
        std::vector<uint32_t> all(text.begin(), text.begin() + cut + 1u);
        s.sync(all, cut);
        sam_grace_reset_session(c1);
        sam_grace_ingest_session(c1, all.data(), cut);
        for (uint32_t rows : {3u, 8u}) {
            DSparkDraftTree a = dspark_tree(all.back(), rows, cut, 5u), b = a;
            const uint32_t mask = fuse_seq_draft(&s, cut, rows, a);
            SamFuseStats st{};
            const uint32_t tl = std::min(cut, 64u);
            sam_grace_fuse_tree(c1, all.data() + cut - tl, tl, rows, 1u, &b, nullptr, &st);
            kimi::spec_boost::clamp_sam_stats_to_tree(dspark_tree(all.back(), rows, cut, 5u), b, st);
            CHECK(same_tree(a, b) && mask == st.sam_node_mask, "cut %u rows %u: same tree as the C=1 context", cut,
                  rows);
        }
    }
    sam_grace_free(c1);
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
    if (g_fail) {
        std::printf("test_batch_sam_host: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_batch_sam_host: all checks passed\n");
    return 0;
}
