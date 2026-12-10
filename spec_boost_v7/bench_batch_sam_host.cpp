// bench_batch_sam_host.cpp — Host cost of the per-sequence SAM indexes (seq_sam.hpp) in batched steps.
//
// Replays the engine's call sequence of one batched step per sequence: acquire (reserve_spare before the fence,
// attach after), the prompt ingested by the step that prefills it (sync_step), then per decode step fuse_seq_draft
// on a drafted tree, sam_grace_observe_path and sync_step of the 1-3 committed tokens; release (detach) after 256
// generated tokens. A new sequence replaces each finished one; sequences start in pairs, so two of them usually
// finish in the same step and are released before their replacements are acquired. Reports microseconds per
// call and per sequence per decode step, for a repetitive and a low-repetition token stream at 4, 8 and 16 streams.
//
// Build: make -C spec_boost_v7 bench_batch_sam_host HOST_STUBS=1 && ./spec_boost_v7/bench_batch_sam_host
#include "seq_sam.hpp"

#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using kimi::spec_boost::SeqSam;
using kimi::spec_boost::SeqSamTable;
using clk = std::chrono::steady_clock;

constexpr uint32_t kSlots = 32u;
constexpr uint32_t kLimit = 1u << 20;  // seq_committed_bound of a 1M-token page table
constexpr uint32_t kPrompt = 100u, kGen = 256u;

struct Timer {
    double us = 0.0;
    uint64_t n = 0u;
    double per() const { return n ? us / double(n) : 0.0; }
};

struct Stream {
    uint32_t sid = 0u;
    std::vector<uint32_t> text;  // prompt + answer the target produces
    std::vector<uint32_t> all;   // committed + pending root
    uint32_t gen = 0u;
    bool prefilled = false;
};

// Repetitive: phrases drawn from a small set with occasional fresh tokens (code / structured output). Low-repetition:
// uniform over the vocabulary.
std::vector<uint32_t> make_text(std::mt19937& rng, bool repetitive) {
    std::vector<uint32_t> t;
    std::uniform_int_distribution<uint32_t> vocab(0u, KIMI_VOCAB - 1u);
    if (!repetitive) {
        for (uint32_t i = 0u; i < kPrompt + kGen + 8u; i++) t.push_back(vocab(rng));
        return t;
    }
    std::vector<std::vector<uint32_t>> phrases(24);
    for (auto& p : phrases) {
        const uint32_t len = 4u + rng() % 12u;
        for (uint32_t i = 0u; i < len; i++) p.push_back(rng() % 4000u);
    }
    while (t.size() < kPrompt + kGen + 8u) {
        const auto& p = phrases[rng() % phrases.size()];
        t.insert(t.end(), p.begin(), p.end());
        if (rng() % 3u == 0u) t.push_back(vocab(rng));
    }
    return t;
}

DSparkDraftTree drafted(const Stream& s, uint32_t rows, std::mt19937& rng) {
    DSparkDraftTree t{};
    t.num_nodes = rows;
    t.root_kv_len = uint32_t(s.all.size()) - 1u;
    t.tokens[0] = s.all.back();
    t.parents[0] = -1;
    t.draft_prob[0] = t.path_prob[0] = 1.0f;
    t.ancestor_mask[0] = 1u;
    const size_t at = s.all.size();
    for (uint32_t i = 1u; i < rows; i++) {
        const int32_t p = (i <= 2u) ? 0 : int32_t(i - 2u);
        const uint32_t d = t.depths[p] + 1u;
        t.tokens[i] = (i % 2u == 1u && at + d - 1u < s.text.size()) ? s.text[at + d - 1u] : (rng() % KIMI_VOCAB);
        t.parents[i] = p;
        t.depths[i] = d;
        t.ancestor_mask[i] = t.ancestor_mask[p] | (1u << i);
        t.draft_prob[i] = 0.6f;
        t.path_prob[i] = t.path_prob[p] * 0.6f;
        t.parent_top1_tok[i] = 0xFFFFFFFFu;
        t.parent_cal_prob[i] = -1.0f;
    }
    return t;
}

uint32_t accept(const DSparkDraftTree& t, const Stream& s, uint32_t* path) {
    uint32_t cur = 0u, n = 0u;
    path[0] = 0u;
    for (;;) {
        const size_t at = s.all.size() + n;
        if (at >= s.text.size()) break;
        int32_t nx = -1;
        for (uint32_t c = cur + 1u; c < t.num_nodes; c++)
            if (t.parents[c] == int32_t(cur) && t.tokens[c] == s.text[at]) { nx = int32_t(c); break; }
        if (nx < 0) break;
        cur = uint32_t(nx);
        path[++n] = cur;
    }
    return n;
}

void run(uint32_t streams, bool repetitive, uint32_t steps) {
    SamGraceConfig cfg = sam_grace_default_config();
    cfg.history_excludes_root = 1u;
    auto* tab = new SeqSamTable<kSlots>();
    tab->enable(cfg);
    std::mt19937 rng(1234u + streams);
    Timer t_construct, t_reserve, t_attach, t_prompt, t_fuse, t_observe, t_sync, t_detach;
    uint64_t seq_steps = 0u, sam_rows = 0u, sam_acc = 0u;
    std::vector<Stream> ss(streams);
    uint32_t next_sid = 0u;
    auto timed = [](Timer& tm, auto&& f) {
        const auto t0 = clk::now();
        f();
        tm.us += std::chrono::duration<double, std::micro>(clk::now() - t0).count();
        tm.n++;
    };
    auto admit = [&](Stream& s) {
        s.sid = next_sid;
        next_sid = (next_sid + 1u) % kSlots;
        s.text = make_text(rng, repetitive);
        s.all.assign(s.text.begin(), s.text.begin() + kPrompt);  // prompt; the prefill step commits it
        s.gen = 0u;
        s.prefilled = false;
        const bool fresh = !tab->has_spare() && tab->pooled() == 0u;  // the acquire constructs a context
        timed(fresh ? t_construct : t_reserve, [&] { tab->reserve_spare(kLimit); });
        timed(t_attach, [&] { tab->attach(s.sid); });
    };
    for (uint32_t i = 0u; i < streams; i++) {
        admit(ss[i]);
        ss[i].gen = (kGen / streams) * (i / 2u) * 2u;  // staggered in pairs: two sequences finish in one step
    }
    const auto wall0 = clk::now();
    for (uint32_t step = 0u; step < steps; step++) {
        const uint32_t S = streams;
        for (auto& s : ss) {
            if (!s.prefilled) {
                // The batched step that prefills the prompt commits it and emits the first token.
                s.all.push_back(s.text[s.all.size()]);
                SeqSam* q = tab->get(s.sid);
                timed(t_prompt, [&] { q->sync_step(s.all, kPrompt, S); });
                s.prefilled = true;
                continue;
            }
            const uint32_t rows = 4u + rng() % 9u;
            DSparkDraftTree tree = drafted(s, rows, rng);
            uint32_t mask = 0u;
            const SeqSam* q = tab->get(s.sid);
            timed(t_fuse, [&] { mask = kimi::spec_boost::fuse_seq_draft(q, uint32_t(s.all.size()) - 1u, rows, tree); });
            uint32_t path[DSPARK_MAX_TREE_NODES] = {};
            const uint32_t n = accept(tree, s, path);
            uint32_t prop = 0u, acc = 0u;
            sam_grace_count_path_hits(mask, tree.num_nodes, path, n, &prop, &acc);
            sam_rows += prop;
            sam_acc += acc;
            timed(t_observe, [&] { sam_grace_observe_path(tab->get(s.sid)->sam, mask, tree.num_nodes, path, n); });
            for (uint32_t k = 0u; k <= n && s.all.size() < s.text.size(); k++) s.all.push_back(s.text[s.all.size()]);
            s.gen += n + 1u;
            SeqSam* w = tab->get(s.sid);
            timed(t_sync, [&] { w->sync_step(s.all, uint32_t(s.all.size()) - 1u, S); });
            seq_steps++;
        }
        // Sequences that finished this step are released together, then their replacements are acquired.
        for (auto& s : ss) {
            if (s.prefilled && s.gen >= kGen) timed(t_detach, [&] { tab->detach(s.sid); });
        }
        for (auto& s : ss) {
            if (s.prefilled && s.gen >= kGen) admit(s);
        }
    }
    const double wall = std::chrono::duration<double, std::micro>(clk::now() - wall0).count();
    const double all_us = t_construct.us + t_reserve.us + t_attach.us + t_prompt.us + t_fuse.us + t_observe.us + t_sync.us + t_detach.us;
    std::printf("%2u streams %-10s | per call us: construct %6.1f (%llu) reserve %6.1f attach %8.1f prompt %7.1f fuse %5.2f observe %4.2f "
                "sync %5.2f detach %7.1f | arrivals %llu | per seq per decode step: %.1f us (wall %.1f) | "
                "sam rows/step %.2f acc %.2f\n",
                streams, repetitive ? "repetitive" : "low-rep", t_construct.per(), (unsigned long long)t_construct.n,
                t_reserve.per(), t_attach.per(), t_prompt.per(),
                t_fuse.per(), t_observe.per(), t_sync.per(), t_detach.per(), (unsigned long long)t_attach.n,
                all_us / double(seq_steps), wall / double(seq_steps), double(sam_rows) / double(seq_steps),
                double(sam_acc) / double(seq_steps));
    delete tab;
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t steps = argc > 1 ? uint32_t(std::atoi(argv[1])) : 600u;
    for (bool rep : {true, false})
        for (uint32_t c : {4u, 8u, 16u}) run(c, rep, steps);
    return 0;
}
