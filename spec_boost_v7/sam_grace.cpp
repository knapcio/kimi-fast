// sam_grace.cpp — Grace L3 Suffix-Automaton (SAM), Bypass, Tail-Stitching & Hybrid Copy-Tree Fusion
#include "sam_grace.hpp"
#include "skeleton_sam.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

namespace kimi::spec_boost {

namespace {

static uint32_t next_pow2(uint32_t v) {
    uint32_t p = 1u;
    while (p < v && p < (1u << 26)) p <<= 1u;
    return p;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

}  // namespace

CompactSam::CompactSam(uint32_t max_tokens)
    : max_tokens_(std::max(max_tokens, 256u)),
      edge_mask_(0u),
      last_(0)
{
    // Suffix automaton has at most 2*N states and 3*N edges; 8*N edge table keeps load <= 0.375.
    uint32_t cap_edges = next_pow2(max_tokens_ * 8u);
    edge_mask_ = cap_edges - 1u;
    history_.reserve(max_tokens_);
    states_.reserve(max_tokens_ * 2u + 2u);
    edges_.assign(cap_edges, EdgeSlot{EMPTY_EDGE, -1});
    adj_head_.reserve(max_tokens_ * 2u + 2u);
    adj_pool_.reserve(max_tokens_ * 3u + 16u);
    rebuild_buf_.reserve(max_tokens_ / 2u);
    used_slots_.reserve(max_tokens_ * 3u + 16u);
    reset();
}

void CompactSam::reset() {
    history_.clear();
    states_.clear();
    adj_head_.clear();
    adj_pool_.clear();
    if (!used_slots_overflow_ && used_slots_.size() * 8u < edges_.size()) {
        for (uint32_t i : used_slots_) edges_[i] = EdgeSlot{EMPTY_EDGE, -1};
    } else {
        std::fill(edges_.begin(), edges_.end(), EdgeSlot{EMPTY_EDGE, -1});
    }
    used_slots_.clear();
    used_slots_overflow_ = false;
    State root{};
    root.link = -1;
    root.len = 0u;
    root.freq = 0u;
    root.occ_count = 0u;
    states_.push_back(root);
    adj_head_.push_back(-1);
    last_ = 0;
}

size_t CompactSam::memory_bytes() const {
    return history_.capacity() * sizeof(uint32_t)
         + rebuild_buf_.capacity() * sizeof(uint32_t)
         + used_slots_.capacity() * sizeof(uint32_t)
         + states_.capacity() * sizeof(State)
         + edges_.capacity() * sizeof(EdgeSlot)
         + adj_head_.capacity() * sizeof(int32_t)
         + adj_pool_.capacity() * sizeof(AdjNode);
}

inline int32_t CompactSam::find_edge(uint32_t state, uint32_t tok) const {
    uint64_t key = (uint64_t(state) << 32) | uint64_t(tok);
    uint32_t idx = static_cast<uint32_t>(mix64(key)) & edge_mask_;
    while (true) {
        const EdgeSlot& slot = edges_[idx];
        if (slot.key == key) return slot.next;
        if (slot.key == EMPTY_EDGE) return -1;
        idx = (idx + 1u) & edge_mask_;
    }
}

inline void CompactSam::set_edge(uint32_t state, uint32_t tok, int32_t next_state) {
    uint64_t key = (uint64_t(state) << 32) | uint64_t(tok);
    uint32_t idx = static_cast<uint32_t>(mix64(key)) & edge_mask_;
    while (true) {
        EdgeSlot& slot = edges_[idx];
        if (slot.key == key) {
            slot.next = next_state;
            // Also keep adj_pool consistent for cloning.
            for (int32_t a = adj_head_[state]; a != -1; a = adj_pool_[a].next_adj) {
                if (adj_pool_[a].tok == tok) {
                    adj_pool_[a].next_state = next_state;
                    return;
                }
            }
            return;
        }
        if (slot.key == EMPTY_EDGE) {
            if (used_slots_.size() < used_slots_.capacity()) used_slots_.push_back(idx);
            else used_slots_overflow_ = true;
            slot.key = key;
            slot.next = next_state;
            int32_t node_idx = static_cast<int32_t>(adj_pool_.size());
            adj_pool_.push_back(AdjNode{tok, next_state, adj_head_[state]});
            adj_head_[state] = node_idx;
            return;
        }
        idx = (idx + 1u) & edge_mask_;
    }
}

void CompactSam::clone_edges(uint32_t src_state, uint32_t dst_state) {
    for (int32_t a = adj_head_[src_state]; a != -1; a = adj_pool_[a].next_adj) {
        set_edge(dst_state, adj_pool_[a].tok, adj_pool_[a].next_state);
    }
}

void CompactSam::record_occ(uint32_t state, uint32_t pos) {
    State& st = states_[state];
    st.freq += 1u;
    if (st.occ_count > 0u && st.occ_pos[0] == pos) return;
    uint32_t keep = std::min(st.occ_count, MAX_OCC_REC - 1u);
    for (uint32_t i = keep; i > 0u; --i) {
        st.occ_pos[i] = st.occ_pos[i - 1u];
    }
    st.occ_pos[0] = pos;
    if (st.occ_count < MAX_OCC_REC) st.occ_count += 1u;
}

void CompactSam::rebuild_recent_half() {
    uint32_t keep_n = max_tokens_ / 2u;
    if (history_.size() <= keep_n) return;
    rebuild_buf_.assign(history_.end() - keep_n, history_.end());  // within the reserved capacity
    reset();
    for (uint32_t t : rebuild_buf_) append(t);
}

void CompactSam::append(uint32_t token) {
    if (history_.size() >= max_tokens_ ||
        states_.size() + 2u >= max_tokens_ * 2u ||
        adj_pool_.size() + 64u >= edges_.size() / 2u) {
        rebuild_recent_half();
    }

    uint32_t pos = static_cast<uint32_t>(history_.size());
    history_.push_back(token);

    int32_t cur = static_cast<int32_t>(states_.size());
    State st{};
    st.link = 0;
    st.len = states_[last_].len + 1u;
    st.freq = 1u;
    st.occ_count = 1u;
    st.occ_pos[0] = pos;
    states_.push_back(st);
    adj_head_.push_back(-1);

    int32_t p = last_;
    while (p != -1 && find_edge(static_cast<uint32_t>(p), token) == -1) {
        set_edge(static_cast<uint32_t>(p), token, cur);
        p = states_[p].link;
    }

    if (p == -1) {
        states_[cur].link = 0;
    } else {
        int32_t q = find_edge(static_cast<uint32_t>(p), token);
        if (states_[p].len + 1u == states_[q].len) {
            states_[cur].link = q;
        } else {
            int32_t clone = static_cast<int32_t>(states_.size());
            State cst = states_[q];
            cst.len = states_[p].len + 1u;
            states_.push_back(cst);
            adj_head_.push_back(-1);
            clone_edges(static_cast<uint32_t>(q), static_cast<uint32_t>(clone));
            while (p != -1 && find_edge(static_cast<uint32_t>(p), token) == q) {
                set_edge(static_cast<uint32_t>(p), token, clone);
                p = states_[p].link;
            }
            states_[q].link = clone;
            states_[cur].link = clone;
        }
    }

    // Propagate occurrence position up bounded suffix-link chain for O(1) recent lookup.
    int32_t u = states_[cur].link;
    for (int hop = 0; u > 0 && hop < 16; ++hop, u = states_[u].link) {
        record_occ(static_cast<uint32_t>(u), pos);
    }

    last_ = cur;
}

void CompactSam::seed(const uint32_t* tokens, uint32_t n) {
    reset();
    if (!tokens || n == 0u) return;
    const uint32_t half = max_tokens_ / 2u;
    uint32_t start = 0u;
    if (n > max_tokens_) {
        const uint32_t last_rebuild = max_tokens_ + half * ((n - 1u - max_tokens_) / half);
        start = last_rebuild - half;
    }
    for (uint32_t i = start; i < n; ++i) append(tokens[i]);
}

uint64_t CompactSam::digest() const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(history_.size());
    for (uint32_t t : history_) mix(t);
    mix(states_.size());
    for (const State& st : states_) {
        mix(uint32_t(st.link));
        mix(st.len);
        mix(st.freq);
        mix(st.occ_count);
        for (uint32_t p : st.occ_pos) mix(p);
    }
    for (const EdgeSlot& e : edges_) {
        mix(e.key);
        mix(uint32_t(e.next));
    }
    mix(adj_head_.size());
    for (int32_t a : adj_head_) mix(uint32_t(a));
    mix(adj_pool_.size());
    for (const AdjNode& a : adj_pool_) {
        mix(a.tok);
        mix(uint32_t(a.next_state));
        mix(uint32_t(a.next_adj));
    }
    mix(uint32_t(last_));
    return h;
}

void CompactSam::append_batch(const uint32_t* tokens, uint32_t count) {
    if (!tokens || count == 0u) return;
    for (uint32_t i = 0u; i < count; ++i) {
        append(tokens[i]);
    }
}

void CompactSam::query(const uint32_t* tail, uint32_t tail_len, float prior_scale,
                       SamQueryResult& out, uint32_t* copy, uint32_t capacity, uint32_t* copied) const {
    if (copied) *copied = 0;
    std::memset(&out, 0, sizeof(out));
    if (!tail || tail_len == 0u || history_.size() < 2u) return;

    // Scan at most the last 64 tokens so lookup stays strictly < 5 us on Grace.
    const uint32_t max_scan = 64u;
    uint32_t start = (tail_len > max_scan) ? (tail_len - max_scan) : 0u;

    int32_t cur = 0;
    uint32_t matched = 0u;
    for (uint32_t i = start; i < tail_len; ++i) {
        uint32_t tok = tail[i];
        while (cur != -1 && find_edge(static_cast<uint32_t>(cur), tok) == -1) {
            cur = states_[cur].link;
            matched = (cur == -1) ? 0u : states_[cur].len;
        }
        if (cur == -1) {
            cur = 0;
            matched = 0u;
        } else {
            cur = find_edge(static_cast<uint32_t>(cur), tok);
            matched += 1u;
        }
    }

    if (cur <= 0 || matched == 0u) return;

    // Walk suffix links until we find a state with at least one occurrence having a next token.
    const uint32_t hist_n = static_cast<uint32_t>(history_.size());
    int32_t s = cur;
    uint32_t eff_len = matched;
    struct Cand {
        uint32_t next_tok;
        uint32_t best_pos;
        uint32_t count;
        float    weight;
    };
    Cand cands[MAX_OCC_REC];
    uint32_t num_cands = 0u;

    for (int tries = 0; s > 0 && tries < 8; ++tries) {
        const State& st = states_[s];
        num_cands = 0u;
        for (uint32_t r = 0u; r < st.occ_count; ++r) {
            uint32_t pos = st.occ_pos[r];
            if (pos + 1u >= hist_n) continue;  // Live tail has no continuation yet.
            uint32_t nxt = history_[pos + 1u];
            // Recency weighting: most recent occurrence gets highest weight.
            float w = 1.0f / (1.0f + 0.35f * float(r));
            bool merged = false;
            for (uint32_t c = 0u; c < num_cands; ++c) {
                if (cands[c].next_tok == nxt) {
                    cands[c].count += 1u;
                    cands[c].weight += w;
                    if (pos > cands[c].best_pos) cands[c].best_pos = pos;
                    merged = true;
                    break;
                }
            }
            if (!merged && num_cands < MAX_OCC_REC) {
                cands[num_cands++] = Cand{nxt, pos, 1u, w};
            }
        }
        if (num_cands > 0u) break;
        s = st.link;
        eff_len = (s > 0) ? states_[s].len : 0u;
    }

    if (num_cands == 0u || eff_len == 0u) return;

    // Insertion sort up to 4 candidates descending by weight (recency + frequency).
    for (uint32_t i = 1u; i < num_cands; ++i) {
        Cand key = cands[i];
        uint32_t j = i;
        while (j > 0u &&
               (key.weight > cands[j - 1u].weight ||
                (key.weight == cands[j - 1u].weight && key.best_pos > cands[j - 1u].best_pos))) {
            cands[j] = cands[j - 1u];
            --j;
        }
        cands[j] = key;
    }

    float total_w = 0.0f;
    for (uint32_t c = 0u; c < num_cands; ++c) total_w += cands[c].weight;

    // Calibrated base match confidence grows monotonically with matched suffix length & frequency.
    // L=1 -> ~0.35, L=2 -> ~0.55, L=3 -> ~0.72, L=4 -> ~0.83, L>=6 -> ~0.90+ (capped by prior_scale).
    float len_conf = 1.0f - std::exp(-0.44f * float(eff_len));
    float freq_boost = 1.0f - 0.15f / float(states_[s].freq + 1u);
    float base_conf = std::min(prior_scale, len_conf * freq_boost);

    uint32_t emit = std::min(num_cands, SPEC_BOOST_SAM_MAX_BRANCHES);
    out.num_branches = emit;
    out.best_match_len = eff_len;
    out.from_corpus = 0u;

    for (uint32_t b = 0u; b < emit; ++b) {
        SamBranch& br = out.branches[b];
        br.match_len = eff_len;
        br.freq = cands[b].count;
        float share = (total_w > 0.0f) ? (cands[b].weight / total_w) : 1.0f;
        br.prob = std::min(prior_scale, std::max(0.05f, base_conf * share));
        uint32_t pos = cands[b].best_pos;
        uint32_t avail = hist_n - (pos + 1u);
        uint32_t clen = std::min(avail, SPEC_BOOST_SAM_MAX_CHAIN);
        if (b == 0 && copy && copied && eff_len >= 8 && br.prob >= 0.78f && avail >= 16) {
            *copied = std::min(capacity, avail);
            std::copy_n(history_.data() + pos + 1, *copied, copy);
        }
        br.chain_len = clen;
        for (uint32_t k = 0u; k < clen; ++k) {
            br.tokens[k] = history_[pos + 1u + k];
        }
    }
}

}  // namespace kimi::spec_boost

// ============================================================================
// SamGraceCtx & Public C API Implementation
// ============================================================================
struct SamGraceCtx {
    SamGraceConfig cfg{};
    kimi::spec_boost::CompactSam session;
    kimi::spec_boost::CompactSam corpus;
    kimi::spec_boost::SkeletonSam skeleton;  // Identifier-agnostic session copy index
    bool session_only = false;  // Ignore the corpus for locally replicated decisions
    float ema_sam_acc = 0.75f;  // Online empirical acceptance EMA of SAM proposals
    // Session-only (per-sequence) contexts ingest the skeleton token by token, so their state is a pure function of
    // the committed tokens whatever the ingest slices (bulk skeleton ingest rebuilds at the end of every call).
    bool canonical = false;
    uint64_t total_sam_proposed = 0ull;
    uint64_t total_sam_accepted = 0ull;

    SamGraceCtx(const SamGraceConfig& c, uint32_t corpus_tokens)
        : cfg(c),
          session(c.max_tokens),
          corpus(corpus_tokens),
          skeleton(std::min<uint32_t>(c.max_tokens, 8192u)) {}
};

namespace {

static inline float elapsed_us(std::chrono::steady_clock::time_point t0) {
    auto dt = std::chrono::steady_clock::now() - t0;
    return std::chrono::duration<float, std::micro>(dt).count();
}

// Query suffix ending at the root: up to 64 history tokens, then the root (see history_excludes_root).
static uint32_t root_query(const SamGraceConfig& cfg, const uint32_t* tail, uint32_t tail_len, uint32_t root,
                           uint32_t buf[65]) {
    const uint32_t copy_n = (tail && tail_len) ? std::min(tail_len, 64u) : 0u;
    if (copy_n > 0u) std::memcpy(buf, tail + (tail_len - copy_n), copy_n * sizeof(uint32_t));
    uint32_t qlen = copy_n;
    if (cfg.history_excludes_root || qlen == 0u || buf[qlen - 1u] != root) buf[qlen++] = root;
    return qlen;
}

// Re-normalizes ancestor_mask, depths, and expected_accepted on a topologically sorted tree.
static void finalize_tree_metadata(DSparkDraftTree& tree) {
    tree.parents[0] = -1;
    tree.depths[0] = 0u;
    tree.ancestor_mask[0] = 1u;
    tree.draft_prob[0] = 1.0f;
    tree.path_prob[0] = 1.0f;
    float expected = 0.0f;
    for (uint32_t i = 1u; i < tree.num_nodes; ++i) {
        int32_t p = tree.parents[i];
        uint32_t pu = static_cast<uint32_t>(p);
        tree.depths[i] = tree.depths[pu] + 1u;
        tree.ancestor_mask[i] = tree.ancestor_mask[pu] | (1u << i);
        tree.path_prob[i] = tree.path_prob[pu] * tree.draft_prob[i];
        expected += tree.path_prob[i];
    }
    tree.expected_accepted = expected;
}

// Candidate node pool for exact Best-First E[accepted] PQ fusion (deduped by (parent, token)).
struct PoolNode {
    uint32_t token;
    int32_t  parent;     // Index in pool (-1 for root)
    uint32_t depth;
    float    draft_prob;
    float    path_prob;
    uint8_t  from_sam;   // 0 = DSpark, 1 = SAM branch, 2 = SAM tail stitch
};

// Fixed-capacity candidate pool: fusion and bypass never allocate. The largest pool is a fused tree: the root,
// up to 15 DSpark nodes, two SAM branches and a skeleton branch of at most 15 tokens each, and a tail stitch of at
// most 15 tokens.
struct NodePool {
    static constexpr uint32_t kCap =
        DSPARK_MAX_TREE_NODES + (SPEC_BOOST_SAM_MAX_BRANCHES + 2u) * SPEC_BOOST_SAM_MAX_CHAIN;
    PoolNode node[kCap];
    uint32_t count = 0u;

    size_t size() const { return count; }
    PoolNode& operator[](size_t i) { return node[i]; }
    const PoolNode& operator[](size_t i) const { return node[i]; }
    void push_back(const PoolNode& n) { node[count++] = n; }
};

// Re-derives path_prob for every descendant of pool[root] after root's draft_prob changed.
// Pool order is topological (a node is appended only after its parent), so one forward sweep
// that follows "parent was refreshed" reaches every descendant exactly once.
static void refresh_descendant_path_probs(NodePool& pool, size_t root) {
    uint8_t dirty[NodePool::kCap] = {};
    dirty[root] = 1u;
    for (size_t j = root + 1u; j < pool.size(); ++j) {
        const int32_t p = pool[j].parent;
        if (p >= 0 && dirty[static_cast<size_t>(p)]) {
            pool[j].path_prob = pool[p].path_prob * pool[j].draft_prob;
            dirty[j] = 1u;
        }
    }
}

// -1 when the pool is full (unreachable within NodePool::kCap): the caller stops that chain.
static int32_t find_or_add_pool(NodePool& pool,
                                int32_t parent,
                                uint32_t token,
                                float draft_prob,
                                uint8_t from_sam) {
    for (size_t i = 1; i < pool.size(); ++i) {
        if (pool[i].parent == parent && pool[i].token == token) {
            const float old_prob = pool[i].draft_prob;
            if (from_sam != 0u && pool[i].from_sam == 0u) {
                // Consensus boost when both DSpark and SAM agree on the exact same transition!
                float boosted = 1.0f - (1.0f - pool[i].draft_prob) * (1.0f - 0.5f * draft_prob);
                pool[i].draft_prob = std::min(0.995f, std::max(pool[i].draft_prob, boosted));
            } else if (draft_prob > pool[i].draft_prob) {
                pool[i].draft_prob = draft_prob;
            }
            if (pool[i].draft_prob != old_prob) {
                // The best-first PQ ranks by path_prob, so descendants must see the new prefix.
                pool[i].path_prob = pool[parent].path_prob * pool[i].draft_prob;
                refresh_descendant_path_probs(pool, i);
            }
            return static_cast<int32_t>(i);
        }
    }
    if (parent < 0 || pool.size() >= NodePool::kCap) return -1;
    PoolNode n{};
    n.token = token;
    n.parent = parent;
    n.depth = pool[parent].depth + 1u;
    n.draft_prob = std::min(0.995f, std::max(1e-4f, draft_prob));
    n.path_prob = pool[parent].path_prob * n.draft_prob;
    n.from_sam = from_sam;
    int32_t id = static_cast<int32_t>(pool.size());
    pool.push_back(n);
    return id;
}

// Best-First PQ selection from pool into DSparkDraftTree (budget_B <= 16, strict topological order).
static void select_best_first_tree(const NodePool& pool,
                                   uint32_t budget_B,
                                   DSparkDraftTree& out,
                                   uint32_t& out_sam_added,
                                   uint32_t& out_stitched,
                                   uint32_t& out_sam_mask) {
    uint32_t B = std::min(std::max(budget_B, 1u), DSPARK_MAX_TREE_NODES);
    const size_t N = pool.size();

    // Children of each pool node as linked lists in pool order (the PQ order is a total order, so the order in
    // which children are pushed does not change the selection).
    int32_t first_child[NodePool::kCap], next_sibling[NodePool::kCap];
    for (size_t i = 0; i < N; ++i) first_child[i] = next_sibling[i] = -1;
    for (size_t i = N; i-- > 1;) {
        if (pool[i].parent >= 0 && static_cast<size_t>(pool[i].parent) < N) {
            next_sibling[i] = first_child[pool[i].parent];
            first_child[pool[i].parent] = static_cast<int32_t>(i);
        }
    }

    struct PqItem {
        float    score;
        int32_t  pool_idx;
        bool operator<(const PqItem& o) const {
            if (score != o.score) return score < o.score;
            return pool_idx > o.pool_idx;  // Deterministic tie-break: earlier (DSpark) wins.
        }
    };

    // Max-heap on a fixed array: every node is pushed at most once (after its parent is selected).
    int32_t pool_to_tree[NodePool::kCap];
    for (size_t i = 0; i < N; ++i) pool_to_tree[i] = -1;
    PqItem heap[NodePool::kCap];
    uint32_t heap_n = 0u;
    auto push = [&](int32_t ch) {
        heap[heap_n++] = PqItem{pool[ch].path_prob, ch};
        std::push_heap(heap, heap + heap_n);
    };

    out.num_nodes = 1u;
    out.tokens[0] = pool[0].token;
    out.parents[0] = -1;
    out.depths[0] = 0u;
    out.ancestor_mask[0] = 1u;
    out.draft_prob[0] = 1.0f;
    out.path_prob[0] = 1.0f;
    pool_to_tree[0] = 0;

    for (int32_t ch = first_child[0]; ch >= 0; ch = next_sibling[ch]) push(ch);

    out_sam_added = 0u;
    out_stitched = 0u;
    out_sam_mask = 0u;

    while (out.num_nodes < B && heap_n > 0u) {
        std::pop_heap(heap, heap + heap_n);
        PqItem top = heap[--heap_n];
        int32_t pi = top.pool_idx;
        if (pool_to_tree[pi] != -1) continue;
        int32_t p_tree = pool_to_tree[pool[pi].parent];
        if (p_tree < 0) continue;

        uint32_t idx = out.num_nodes++;
        out.tokens[idx] = pool[pi].token;
        out.parents[idx] = p_tree;
        out.draft_prob[idx] = pool[pi].draft_prob;
        pool_to_tree[pi] = static_cast<int32_t>(idx);
        if (pool[pi].from_sam == 1u) out_sam_added++;
        else if (pool[pi].from_sam == 2u) out_stitched++;
        if (pool[pi].from_sam != 0u) out_sam_mask |= (1u << idx);

        for (int32_t ch = first_child[pi]; ch >= 0; ch = next_sibling[ch]) push(ch);
    }

    finalize_tree_metadata(out);
}

}  // namespace

extern "C" {

SamGraceConfig sam_grace_default_config(void) {
    SamGraceConfig c{};
    c.max_tokens         = SPEC_BOOST_SAM_DEFAULT_CAP;
    c.bypass_min_len     = 5u;
    c.stitch_min_len     = 4u;
    c.fuse_min_len       = 4u;
    c.max_bypass_depth   = 12u;
    c.max_stitch_tokens  = 8u;
    c.bypass_min_conf    = 0.81f;
    c.sam_prior_scale    = 0.92f;
    c.enable_bypass      = 1u;
    c.enable_tail_stitch = 1u;
    c.enable_tree_fusion = 1u;
    return c;
}

static KimiFastStatus sam_grace_create(const SamGraceConfig* cfg, bool session_only, SamGraceCtx** out_ctx) {
    if (!out_ctx) return KIMI_FAST_ERR_INVALID_ARG;
    *out_ctx = nullptr;
    SamGraceConfig c = cfg ? *cfg : sam_grace_default_config();
    if (c.max_tokens < 256u) c.max_tokens = 256u;
    if (c.max_bypass_depth == 0u || c.max_bypass_depth > SPEC_BOOST_SAM_MAX_CHAIN) {
        c.max_bypass_depth = std::min(c.max_bypass_depth ? c.max_bypass_depth : 12u,
                                      SPEC_BOOST_SAM_MAX_CHAIN);
    }
    if (c.sam_prior_scale <= 0.0f || c.sam_prior_scale > 0.99f) {
        c.sam_prior_scale = 0.92f;
    }
    // The corpus SAM of a session-only context is never filled: keep it at the minimum size.
    auto* ctx = new (std::nothrow) SamGraceCtx(c, session_only ? 0u : c.max_tokens);
    if (!ctx) return KIMI_FAST_ERR_OOM;
    ctx->session_only = session_only;
    ctx->canonical = session_only;
    *out_ctx = ctx;
    return KIMI_FAST_OK;
}

KimiFastStatus sam_grace_init(const SamGraceConfig* cfg, SamGraceCtx** out_ctx) {
    return sam_grace_create(cfg, false, out_ctx);
}

KimiFastStatus sam_grace_init_session(const SamGraceConfig* cfg, SamGraceCtx** out_ctx) {
    return sam_grace_create(cfg, true, out_ctx);
}

void sam_grace_reset_session(SamGraceCtx* ctx) {
    if (!ctx) return;
    ctx->session.reset();
    ctx->skeleton.reset();
    ctx->ema_sam_acc = 0.75f;
    ctx->total_sam_proposed = 0ull;
    ctx->total_sam_accepted = 0ull;
}

uint64_t sam_grace_reserved_bytes(const SamGraceCtx* ctx) {
    return ctx ? sizeof(*ctx) + ctx->session.memory_bytes() + ctx->corpus.memory_bytes() +
                 ctx->skeleton.memory_bytes() : 0;
}

void sam_grace_free(SamGraceCtx* ctx) {
    delete ctx;
}

KimiFastStatus sam_grace_ingest_session(SamGraceCtx* ctx, const uint32_t* tokens, uint32_t count) {
    if (!ctx || (!tokens && count > 0u)) return KIMI_FAST_ERR_INVALID_ARG;
    ctx->session.append_batch(tokens, count);
    if (ctx->canonical) {
        for (uint32_t i = 0u; i < count; ++i) ctx->skeleton.append(tokens[i]);
    } else {
        ctx->skeleton.append_batch(tokens, count);
    }
    return KIMI_FAST_OK;
}

KimiFastStatus sam_grace_seed_session(SamGraceCtx* ctx, const uint32_t* tokens, uint32_t n) {
    if (!ctx || (!tokens && n > 0u)) return KIMI_FAST_ERR_INVALID_ARG;
    sam_grace_reset_session(ctx);
    ctx->session.seed(tokens, n);
    ctx->skeleton.seed(tokens, n);
    return KIMI_FAST_OK;
}

uint64_t sam_grace_session_digest(const SamGraceCtx* ctx) {
    if (!ctx) return 0u;
    uint32_t ema_bits = 0u;
    std::memcpy(&ema_bits, &ctx->ema_sam_acc, sizeof(ema_bits));
    return ctx->session.digest() ^ (ctx->skeleton.digest() * 0x9E3779B97F4A7C15ull) ^
           (uint64_t(ema_bits) << 1u) ^ uint64_t(ctx->session_only ? 1u : 0u);
}

KimiFastStatus sam_grace_ingest_corpus(SamGraceCtx* ctx, const uint32_t* tokens, uint32_t count) {
    if (!ctx || (!tokens && count > 0u)) return KIMI_FAST_ERR_INVALID_ARG;
    ctx->corpus.append_batch(tokens, count);
    return KIMI_FAST_OK;
}

void sam_grace_set_session_only(SamGraceCtx* ctx, uint32_t session_only) {
    if (ctx) ctx->session_only = session_only != 0u;
}

uint32_t sam_grace_wide_copy(const SamGraceCtx* ctx, const uint32_t* tail, uint32_t length,
                             uint32_t* tokens, uint32_t capacity, uint32_t use_session, uint32_t* match_len) {
    if (match_len) *match_len = 0u;
    if (!ctx || !ctx->cfg.enable_bypass || !tokens || capacity < 16u) return 0u;
    capacity = std::min(capacity, 63u);
    SamQueryResult matched{};
    uint32_t count = 0;
    auto query = [&](const kimi::spec_boost::CompactSam& sam, float prior) {
        sam.query(tail, length, prior, matched, tokens, capacity, &count);
        if (matched.best_match_len < ctx->cfg.bypass_min_len ||
            matched.branches[0].prob < ctx->cfg.bypass_min_conf) count = 0;
    };
    if (use_session) query(ctx->session, ctx->cfg.sam_prior_scale);
    if (!count) query(ctx->corpus, ctx->cfg.sam_prior_scale * 0.95f);
    if (count && match_len) *match_len = matched.best_match_len;
    return count;
}

KimiFastStatus sam_grace_query(const SamGraceCtx* ctx,
                               const uint32_t* suffix_tail,
                               uint32_t tail_len,
                               SamQueryResult* out_result) {
    if (!ctx || !out_result) return KIMI_FAST_ERR_INVALID_ARG;
    std::memset(out_result, 0, sizeof(*out_result));
    if (!suffix_tail || tail_len == 0u) return KIMI_FAST_OK;

    // Scale prior conservatively with empirical online SAM acceptance EMA.
    float prior = ctx->cfg.sam_prior_scale * std::min(1.0f, std::max(0.45f, ctx->ema_sam_acc + 0.18f));

    SamQueryResult sess_res{};
    ctx->session.query(suffix_tail, tail_len, prior, sess_res);

    if (!ctx->session_only && ctx->corpus.size() >= 2u) {
        SamQueryResult corp_res{};
        ctx->corpus.query(suffix_tail, tail_len, prior * 0.95f, corp_res);
        if (corp_res.num_branches > 0u &&
            (sess_res.num_branches == 0u || corp_res.best_match_len > sess_res.best_match_len + 1u)) {
            corp_res.from_corpus = 1u;
            *out_result = corp_res;
            return KIMI_FAST_OK;
        }
        // If session has 1 branch and corpus offers a strong distinct 2nd branch, combine!
        if (sess_res.num_branches == 1u && corp_res.num_branches >= 1u &&
            corp_res.best_match_len >= ctx->cfg.fuse_min_len &&
            corp_res.branches[0].tokens[0] != sess_res.branches[0].tokens[0]) {
            sess_res.branches[1] = corp_res.branches[0];
            sess_res.branches[1].prob *= 0.85f;
            sess_res.num_branches = 2u;
        }
    }

    *out_result = sess_res;
    return KIMI_FAST_OK;
}

KimiFastStatus spec_boost_sync_step_state(const DSparkDraftTree* tree,
                                          uint32_t greedy_flag,
                                          KimiStepState* out_step_state) {
    if (!tree || !out_step_state) return KIMI_FAST_ERR_INVALID_ARG;
    if (tree->num_nodes == 0u || tree->num_nodes > DSPARK_MAX_TREE_NODES) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    out_step_state->active_rows = tree->num_nodes;
    out_step_state->kv_len      = tree->root_kv_len;
    out_step_state->dspark_branches = tree->beam_passes_used;
    out_step_state->flags |= (1u << 1);  // bit1: tree_mode
    if (greedy_flag) {
        out_step_state->flags |= 1u;
    } else {
        out_step_state->flags &= ~1u;
    }
    for (uint32_t i = 0u; i < DSPARK_MAX_TREE_NODES; ++i) {
        if (i < tree->num_nodes) {
            out_step_state->tokens[i]        = tree->tokens[i];
            out_step_state->positions[i]     = tree->root_kv_len + i;
            out_step_state->tree_parent[i]   = tree->parents[i];
            out_step_state->ancestor_mask[i] = tree->ancestor_mask[i];
        } else {
            out_step_state->tokens[i]        = 0u;
            out_step_state->positions[i]     = tree->root_kv_len;
            out_step_state->tree_parent[i]   = -1;
            out_step_state->ancestor_mask[i] = 1u;
        }
    }
    return KIMI_FAST_OK;
}

KimiFastStatus sam_grace_try_bypass(const SamGraceCtx* ctx,
                                    const uint32_t* history_tail,
                                    uint32_t tail_len,
                                    uint32_t root_token,
                                    uint32_t kv_len,
                                    uint32_t budget_B,
                                    uint32_t greedy_flag,
                                    DSparkDraftTree* out_tree,
                                    KimiStepState* out_step_state,
                                    SamFuseStats* out_stats,
                                    uint32_t* out_bypassed) {
    if (!ctx || !out_tree || !out_bypassed) return KIMI_FAST_ERR_INVALID_ARG;
    *out_bypassed = 0u;
    auto t0 = std::chrono::steady_clock::now();

    if (!ctx->cfg.enable_bypass) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->lookup_us = elapsed_us(t0);
        }
        return KIMI_FAST_OK;
    }

    uint32_t buf[65];
    const uint32_t qlen = root_query(ctx->cfg, history_tail, tail_len, root_token, buf);

    SamQueryResult qr{};
    KimiFastStatus st = sam_grace_query(ctx, buf, qlen, &qr);
    if (st != KIMI_FAST_OK) return st;

    // Adaptive effective bypass threshold: tighten L_min if empirical SAM acceptance drops.
    uint32_t eff_min_len = ctx->cfg.bypass_min_len + ((ctx->ema_sam_acc < 0.45f) ? 2u : 0u);
    bool strong = (qr.num_branches >= 1u)
               && (qr.best_match_len >= eff_min_len)
               && (qr.branches[0].prob >= ctx->cfg.bypass_min_conf)
               && (qr.branches[0].chain_len >= 2u);

    if (!strong) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->match_len = qr.best_match_len;
            out_stats->lookup_us = elapsed_us(t0);
        }
        return KIMI_FAST_OK;
    }

    uint32_t B = std::min(std::max(budget_B, 2u), DSPARK_MAX_TREE_NODES);
    NodePool pool;
    pool.push_back(PoolNode{root_token, -1, 0u, 1.0f, 1.0f, 0u});

    for (uint32_t b = 0u; b < qr.num_branches; ++b) {
        const SamBranch& br = qr.branches[b];
        int32_t parent = 0;
        uint32_t max_d = std::min(br.chain_len, ctx->cfg.max_bypass_depth);
        for (uint32_t k = 0u; k < max_d; ++k) {
            // Continuation tokens along an exact suffix span decay gently per step.
            float step_p = (k == 0u)
                         ? br.prob
                         : std::max(0.35f, br.prob * std::pow(0.95f, float(k)));
            parent = find_or_add_pool(pool, parent, br.tokens[k], step_p, 1u);
            if (parent < 0) break;
        }
    }

    std::memset(out_tree, 0, sizeof(*out_tree));
    out_tree->root_kv_len = kv_len;
    out_tree->beam_passes_used = 0u;  // 0 indicates zero-GPU-cost SAM bypass!
    uint32_t added = 0u, stitched = 0u, sam_mask = 0u;
    select_best_first_tree(pool, B, *out_tree, added, stitched, sam_mask);
    for (uint32_t d = 0u; d < DSPARK_BLOCK_SIZE; ++d) {
        out_tree->step_conf[d] = qr.branches[0].prob;
    }

    if (out_step_state) {
        st = spec_boost_sync_step_state(out_tree, greedy_flag, out_step_state);
        if (st != KIMI_FAST_OK) return st;
    }

    *out_bypassed = 1u;
    if (out_stats) {
        out_stats->sam_nodes_added = added;
        out_stats->stitched_nodes = 0u;
        out_stats->bypassed = 1u;
        out_stats->sam_node_mask = sam_mask;
        out_stats->match_len = qr.best_match_len;
        out_stats->lookup_us = elapsed_us(t0);
    }
    return KIMI_FAST_OK;
}

KimiFastStatus sam_grace_fuse_tree(const SamGraceCtx* ctx,
                                   const uint32_t* history_tail,
                                   uint32_t tail_len,
                                   uint32_t budget_B,
                                   uint32_t greedy_flag,
                                   DSparkDraftTree* in_out_tree,
                                   KimiStepState* out_step_state,
                                   SamFuseStats* out_stats) {
    return sam_grace_fuse_tree_skeleton_floor(ctx, history_tail, tail_len, budget_B, greedy_flag, in_out_tree,
                                              out_step_state, out_stats, 0u);
}

KimiFastStatus sam_grace_fuse_tree_skeleton_floor(const SamGraceCtx* ctx,
                                                  const uint32_t* history_tail,
                                                  uint32_t tail_len,
                                                  uint32_t budget_B,
                                                  uint32_t greedy_flag,
                                                  DSparkDraftTree* in_out_tree,
                                                  KimiStepState* out_step_state,
                                                  SamFuseStats* out_stats,
                                                  uint32_t skeleton_min_window) {
    if (!ctx || !in_out_tree || in_out_tree->num_nodes == 0u ||
        in_out_tree->num_nodes > DSPARK_MAX_TREE_NODES) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    auto t0 = std::chrono::steady_clock::now();

    uint32_t B = std::min(std::max(budget_B, 1u), DSPARK_MAX_TREE_NODES);

    // 1) Seed candidate pool with all existing DSpark tree nodes (deduped).
    NodePool pool;
    pool.push_back(PoolNode{in_out_tree->tokens[0], -1, 0u, 1.0f, 1.0f, 0u});
    int32_t orig_to_pool[DSPARK_MAX_TREE_NODES] = {};
    for (uint32_t i = 1u; i < in_out_tree->num_nodes; ++i) {
        int32_t p = in_out_tree->parents[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) return KIMI_FAST_ERR_INVALID_ARG;
        orig_to_pool[i] = find_or_add_pool(pool, orig_to_pool[p],
                                           in_out_tree->tokens[i],
                                           in_out_tree->draft_prob[i], 0u);
    }

    uint32_t root_buf[65];
    const uint32_t root_qlen = root_query(ctx->cfg, history_tail, tail_len, in_out_tree->tokens[0], root_buf);

    uint32_t best_match_len = 0u;

    // 2) Hybrid DSpark + SAM Tree Fusion: inject top-2 SAM branches at root into PQ!
    if (ctx->cfg.enable_tree_fusion) {
        SamQueryResult qr{};
        sam_grace_query(ctx, root_buf, root_qlen, &qr);
        best_match_len = std::max(best_match_len, qr.best_match_len);
        if (qr.best_match_len >= ctx->cfg.fuse_min_len) {
            for (uint32_t b = 0u; b < qr.num_branches; ++b) {
                const SamBranch& br = qr.branches[b];
                int32_t parent = 0;
                uint32_t max_d = std::min(br.chain_len, B - 1u);
                for (uint32_t k = 0u; k < max_d; ++k) {
                    float step_p = (k == 0u)
                                 ? br.prob
                                 : std::max(0.30f, br.prob * std::pow(0.94f, float(k)));
                    parent = find_or_add_pool(pool, parent, br.tokens[k], step_p, 1u);
                    if (parent < 0) break;
                }
            }
        }
        // 2b) Skeleton branch: structural match under identifier renaming that is longer than the
        //     exact suffix match (e.g. a repeated function/JSON shape with new local names).
        kimi::spec_boost::SkeletonHit sk{};
        if (ctx->skeleton.query(root_buf, root_qlen, sk) && sk.window >= skeleton_min_window &&
            sk.window > qr.best_match_len) {
            best_match_len = std::max(best_match_len, sk.window);
            const float base_p = std::min(ctx->cfg.sam_prior_scale, sk.prob);
            int32_t parent = 0;
            const uint32_t max_d = std::min(sk.chain_len, B - 1u);
            for (uint32_t k = 0u; k < max_d; ++k) {
                const float step_p = (k == 0u) ? base_p : std::max(0.30f, base_p * std::pow(0.94f, float(k)));
                parent = find_or_add_pool(pool, parent, sk.tokens[k], step_p, 1u);
                if (parent < 0) break;
            }
        }
    }

    // 3) Leaf Tail-Stitching: stretch the highest-probability DSpark leaf past depth 7!
    if (ctx->cfg.enable_tail_stitch && in_out_tree->num_nodes >= 2u) {
        // Find leaf with highest path_prob among deepest/strongest nodes in original DSpark tree.
        uint8_t has_child[DSPARK_MAX_TREE_NODES] = {};
        for (uint32_t i = 1u; i < in_out_tree->num_nodes; ++i) {
            has_child[in_out_tree->parents[i]] = 1u;
        }
        uint32_t best_leaf = 0u;
        float best_score = -1.0f;
        for (uint32_t i = 1u; i < in_out_tree->num_nodes; ++i) {
            if (!has_child[i]) {
                // Favor deep, high-probability leaves (the primary speculative backbone).
                float sc = in_out_tree->path_prob[i] * (1.0f + 0.15f * float(in_out_tree->depths[i]));
                if (sc > best_score) {
                    best_score = sc;
                    best_leaf = i;
                }
            }
        }
        if (best_leaf > 0u) {
            // Reconstruct path from root to best_leaf.
            uint32_t path[DSPARK_MAX_TREE_NODES];
            uint32_t plen = 0u;
            for (int32_t cur = static_cast<int32_t>(best_leaf); cur > 0; cur = in_out_tree->parents[cur]) {
                path[plen++] = in_out_tree->tokens[cur];
            }
            std::reverse(path, path + plen);

            uint32_t leaf_buf[80];
            uint32_t keep_root = std::min(root_qlen, 64u - plen);
            std::memcpy(leaf_buf, root_buf + (root_qlen - keep_root), keep_root * sizeof(uint32_t));
            std::memcpy(leaf_buf + keep_root, path, plen * sizeof(uint32_t));
            uint32_t leaf_qlen = keep_root + plen;

            SamQueryResult lqr{};
            sam_grace_query(ctx, leaf_buf, leaf_qlen, &lqr);
            best_match_len = std::max(best_match_len, lqr.best_match_len);
            if (lqr.num_branches >= 1u && lqr.best_match_len >= ctx->cfg.stitch_min_len) {
                const SamBranch& br = lqr.branches[0];
                int32_t parent = orig_to_pool[best_leaf];
                uint32_t max_st = std::min(br.chain_len, ctx->cfg.max_stitch_tokens);
                for (uint32_t k = 0u; k < max_st; ++k) {
                    float step_p = (k == 0u)
                                 ? br.prob
                                 : std::max(0.35f, br.prob * std::pow(0.95f, float(k)));
                    parent = find_or_add_pool(pool, parent, br.tokens[k], step_p, 2u);
                    if (parent < 0) break;
                }
            }
        }
    }

    // 4) Run exact Best-First PQ selection into a temporary staging tree so that
    //    if SAM adds 0 nodes (sam_added == 0 && stitched == 0), Dinkelbach's
    //    existing draft_tree and eff_state remain completely unmodified (critical
    //    for TP6 rank parity when rank 0 broadcasts tree_ov == 0).
    DSparkDraftTree fused_tree = *in_out_tree;
    uint32_t sam_added = 0u, stitched = 0u, sam_mask = 0u;
    select_best_first_tree(pool, B, fused_tree, sam_added, stitched, sam_mask);

    if (sam_added == 0u && stitched == 0u) {
        if (in_out_tree->num_nodes > B) {
            *in_out_tree = fused_tree;
            if (out_step_state) {
                KimiFastStatus st = spec_boost_sync_step_state(in_out_tree, greedy_flag, out_step_state);
                if (st != KIMI_FAST_OK) return st;
            }
        } else if (out_step_state && out_step_state->active_rows != in_out_tree->num_nodes) {
            KimiFastStatus st = spec_boost_sync_step_state(in_out_tree, greedy_flag, out_step_state);
            if (st != KIMI_FAST_OK) return st;
        }
        if (out_stats) {
            out_stats->sam_nodes_added = 0u;
            out_stats->stitched_nodes = 0u;
            out_stats->bypassed = 0u;
            out_stats->sam_node_mask = 0u;
            out_stats->match_len = best_match_len;
            out_stats->lookup_us = elapsed_us(t0);
        }
        return KIMI_FAST_OK;
    }

    *in_out_tree = fused_tree;
    if (out_step_state) {
        KimiFastStatus st = spec_boost_sync_step_state(in_out_tree, greedy_flag, out_step_state);
        if (st != KIMI_FAST_OK) return st;
    }

    if (out_stats) {
        out_stats->sam_nodes_added = sam_added;
        out_stats->stitched_nodes = stitched;
        out_stats->bypassed = 0u;
        out_stats->sam_node_mask = sam_mask;
        out_stats->match_len = best_match_len;
        out_stats->lookup_us = elapsed_us(t0);
    }
    return KIMI_FAST_OK;
}

void sam_grace_observe(SamGraceCtx* ctx, uint32_t sam_proposed, uint32_t sam_accepted) {
    if (!ctx || sam_proposed == 0u) return;
    ctx->total_sam_proposed += sam_proposed;
    ctx->total_sam_accepted += std::min(sam_accepted, sam_proposed);
    float obs = float(std::min(sam_accepted, sam_proposed)) / float(sam_proposed);
    ctx->ema_sam_acc = 0.85f * ctx->ema_sam_acc + 0.15f * obs;
}

void sam_grace_count_path_hits(uint32_t sam_node_mask, uint32_t num_nodes,
                               const uint32_t* acc_path, uint32_t n_committed,
                               uint32_t* out_proposed, uint32_t* out_accepted) {
    const uint32_t n = std::min(num_nodes, DSPARK_MAX_TREE_NODES);
    const uint32_t rows = (n >= 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    const uint32_t mask = sam_node_mask & rows & ~1u;  // The root is committed, never proposed.
    uint32_t proposed = 0u;
    for (uint32_t m = mask; m != 0u; m &= m - 1u) proposed++;
    uint32_t accepted = 0u;
    if (acc_path) {
        for (uint32_t k = 1u; k <= n_committed && k < n; ++k) {
            const uint32_t node = acc_path[k];
            if (node < n && ((mask >> node) & 1u)) accepted++;
        }
    }
    if (out_proposed) *out_proposed = proposed;
    if (out_accepted) *out_accepted = std::min(accepted, proposed);
}

void sam_grace_observe_path(SamGraceCtx* ctx, uint32_t sam_node_mask, uint32_t num_nodes,
                            const uint32_t* acc_path, uint32_t n_committed) {
    uint32_t proposed = 0u, accepted = 0u;
    sam_grace_count_path_hits(sam_node_mask, num_nodes, acc_path, n_committed, &proposed, &accepted);
    sam_grace_observe(ctx, proposed, accepted);
}

float sam_grace_ema_acceptance(const SamGraceCtx* ctx) {
    return ctx ? ctx->ema_sam_acc : 0.0f;
}

}  // extern "C"
