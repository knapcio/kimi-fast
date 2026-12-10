#include "tip_window.hpp"
#include "../sched_v7/draft_tip.hpp"

#include <cassert>
#include <cstdio>

static void test_pinned_checkpoint() {
    using namespace kimi::sched;
    SchedEngine sched{};
    sched.seqs.resize(1);
    auto& seq = sched.seqs.front();
    seq.pinned_prefix_nodes = {17, 18};
    auto& nodes = sched.prefix_cache.nodes;
    nodes[17] = std::make_unique<PrefixNode>();
    nodes[18] = std::make_unique<PrefixNode>();
    nodes[17]->kda_ckpt_slot = 3;
    assert(draft_checkpoint(sched, 0, 0) == 0 && draft_checkpoint(sched, 0, 255) == 0);
    assert(draft_checkpoint(sched, 0, 256) == 17 && draft_checkpoint(sched, 0, 512) == 0);
    nodes[17]->kda_ckpt_slot = SCHED_INVALID_SLOT;
    nodes[18]->kda_ckpt_slot = 3;   // same physical slot, different exact prefix
    assert(draft_checkpoint(sched, 0, 256) == 0 && draft_checkpoint(sched, 0, 512) == 18);
    seq.no_prefix_publish = true;
    assert(draft_checkpoint(sched, 0, 512) == 18 && draft_checkpoint(sched, 0, 768) == 0);
    seq.no_prefix_publish = false;
    seq.pinned_prefix_nodes = {19};   // released sequence ID reused
    assert(draft_checkpoint(sched, 0, 256) == 0 && draft_checkpoint(sched, 0, 512) == 0);
}

int main() {
    // The tip switch adds its own decision-policy bit (sched_v7/sched_policy_version.h) to the other switches' version.
    static_assert(SCHED_V7_DECISION_POLICY_VERSION ==
                  SCHED_V7_POLICY_VERSION_WITH_DEEP(KIMI_WIDE_COPY_GATE, KIMI_WIDE_COPY_MIN_MATCH, KIMI_BATCH_SAM_SKELETON_FLOOR,
                                             KIMI_BATCH_DRAFT_TRIM, KIMI_HORIZON_CONF_FLOOR, 0,
                                             KIMI_LONE_DECODER_FAST_PATH, KIMI_TREE_DEEP_CHAIN) + (1u << 11));
    test_pinned_checkpoint();
    using namespace kimi::dspark;
    TipRange r;
    r.wrote(27760, 30000, 2304);
    auto tip = r.at(29952, 2048);
    assert(tip.first == 27904 && tip.end == 29952);
    r.wrote(30000, 31000, 2304);
    r.wrote(29100, 29100, 2304);   // merged pass redo
    assert(r.first == 28696 && r.end == 29100);
    r.wrote(28000, 28000, 2304);   // rewind beyond the surviving rows
    assert(r.first == r.end);
    r.wrote(40000, 40005, 2304);   // suffix after an uncaptured gap
    assert(r.at(40002, 2048).first == 40000);
    assert(r.at(40000, 2048).end == 0 && r.at(40006, 2048).end == 0);

    TipDirectory dir;
    for (unsigned i = 0; i < dir.slots; ++i) {
        const int slot = dir.destination(100 + i, tip, 100);
        assert(slot == int(i));
        dir.entries[slot] = {100 + i, tip};
    }
    assert(dir.find(100, tip.end - 256) < 0 && dir.find(0, tip.end) < 0);
    assert(dir.destination(100, {tip.first + 1, tip.end}) < 0);
    assert(dir.destination(100, {tip.first - 1, tip.end}) == 0);
    auto switching = dir;
    assert(switching.destination(104, tip, 100, 100) == 1);  // incoming sibling needs the ancestor now
    const int slot = dir.destination(104, tip);
    assert(slot == 0);
    dir.entries[slot] = {104, tip};
    assert(dir.find(100, tip.end) < 0 && dir.find(104, tip.end) == 0);
    assert(dir.destination(105, tip, 102) == 2);
    dir.entries[2] = {105, tip};
    assert(dir.find(102, tip.end) < 0 && dir.find(105, tip.end) == 2 && dir.find(101, tip.end) == 1);
    std::puts("tip checkpoint identity, resident ranges and replacement passed");
}
