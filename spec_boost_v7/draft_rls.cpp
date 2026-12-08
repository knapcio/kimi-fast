// draft_rls.cpp — Online teacher-label Recursive Least Squares (RLS) draft calibration.
//
// Per sequence, a 65-dim linear model p_hat(node) = w . phi(node) predicts whether the target
// will pick a draft node's token at its parent. Each verified step supplies a label for EVERY
// non-root node whose parent row was verified (accepted AND rejected branches), and w is updated
// by exponentially-weighted RLS:
//
//     u   = P phi                 den = lambda + phi . u
//     w  += u * (y - w . phi) / den
//     P   = (P - u u^T / den) / lambda          (Sherman-Morrison rank-1 downdate + forgetting)
//
// followed by a congruence clamp diag(P) <= P_MAX (P := S P S, S diagonal) that keeps P
// symmetric PSD and bounds wind-up in rarely excited directions. Cost per update is one sparse
// mat-vec (nnz(phi) ~ 20) plus one dense 65 x 65 rank-1 update (~4.2K FMA).
//
// The model changes only which draft nodes are proposed; verification is untouched (KL = 0.0).
#include "kimi_spec_boost_v7.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr uint32_t D           = SPEC_RLS_DIM;
constexpr uint32_t kDense      = 23u;
constexpr uint32_t kBuckets    = D - kDense;  // 42 hashed token buckets
constexpr double   kLambda     = 0.997;       // ~330-sample memory (~50 verified steps)
constexpr double   kP0         = 2.0;         // Prior inverse-covariance scale (delta^-1)
constexpr double   kPMax       = 8.0;         // Anti-wind-up bound on diag(P)
constexpr double   kPHatMin    = 0.002;
constexpr double   kPHatMax    = 0.998;
constexpr double   kTop1Ema    = 0.05;
constexpr uint32_t kSetCap     = 512u;        // <= SPEC_RLS_HIST_SCAN + 1 keys per set, load <= 0.51
constexpr uint64_t kEmpty      = 0ull;

static_assert(kBuckets == 42u, "feature layout");

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

inline uint64_t key1(uint32_t a) { return mix64(0x1000000000000000ull | a) | 1ull; }
inline uint64_t key2(uint32_t a, uint32_t b) {
    return mix64((uint64_t(a) << 32) ^ uint64_t(b) ^ 0x2000000000000000ull) | 1ull;
}
inline uint64_t key3(uint32_t a, uint32_t b, uint32_t c) {
    return mix64(key2(a, b) ^ (uint64_t(c) * 0x9E3779B97F4A7C15ull)) | 1ull;
}

// Fixed-capacity open-addressed multiset of 64-bit keys (deterministic, no allocation).
struct KeyCounter {
    uint64_t key[kSetCap];
    uint16_t cnt[kSetCap];
    void clear() {
        std::memset(key, 0, sizeof(key));
        std::memset(cnt, 0, sizeof(cnt));
    }
    void add(uint64_t k) {
        uint32_t i = static_cast<uint32_t>(k) & (kSetCap - 1u);
        while (key[i] != kEmpty && key[i] != k) i = (i + 1u) & (kSetCap - 1u);
        key[i] = k;
        if (cnt[i] < 0xFFFFu) cnt[i]++;
    }
    uint32_t count(uint64_t k) const {
        uint32_t i = static_cast<uint32_t>(k) & (kSetCap - 1u);
        while (key[i] != kEmpty) {
            if (key[i] == k) return cnt[i];
            i = (i + 1u) & (kSetCap - 1u);
        }
        return 0u;
    }
};

// Committed context (last SPEC_RLS_HIST_SCAN history tokens + root) summarized for features.
struct HistIndex {
    KeyCounter uni, bi, tri;
    uint32_t   recent[16];
    uint32_t   n_recent;
    uint32_t   before_root;      // Token preceding the root (grandparent of depth-1 nodes)
    uint32_t   has_before_root;
};

void build_hist_index(const SpecRlsContext* cx, uint32_t root, HistIndex& h) {
    h.uni.clear();
    h.bi.clear();
    h.tri.clear();
    h.n_recent = 0u;
    h.before_root = 0u;
    h.has_before_root = 0u;
    uint32_t ctx[SPEC_RLS_HIST_SCAN + 1u];
    uint32_t n = 0u;
    if (cx && cx->history && cx->history_len > 0u) {
        uint32_t take = std::min(cx->history_len, SPEC_RLS_HIST_SCAN);
        const uint32_t* src = cx->history + (cx->history_len - take);
        for (uint32_t i = 0u; i < take; i++) ctx[n++] = src[i];
    }
    if (!(cx && cx->history_has_root && n > 0u && ctx[n - 1u] == root)) ctx[n++] = root;
    if (n >= 2u) {
        h.before_root = ctx[n - 2u];
        h.has_before_root = 1u;
    }
    for (uint32_t i = 0u; i < n; i++) {
        h.uni.add(key1(ctx[i]));
        if (i + 1u < n) h.bi.add(key2(ctx[i], ctx[i + 1u]));
        if (i + 2u < n) h.tri.add(key3(ctx[i], ctx[i + 1u], ctx[i + 2u]));
    }
    const uint32_t r0 = (n > 16u) ? (n - 16u) : 0u;
    for (uint32_t i = r0; i < n; i++) h.recent[h.n_recent++] = ctx[i];
}

inline double clamp_q(float q) {
    double v = double(q);
    if (!(v > 0.0)) return 0.0;  // Also maps NaN to 0.
    return std::min(v, 1.0);
}

// Node-local features: depend only on the node and its ancestors, so a node keeps the same
// feature vector in the candidate tree and in any ancestor-closed subtree selected from it.
uint32_t node_features(const DSparkDraftTree& t, uint32_t c, const uint32_t* depth,
                       const HistIndex& h, const SpecRlsContext* cx, double* phi) {
    std::memset(phi, 0, sizeof(double) * D);
    const uint32_t tok = t.tokens[c];
    const uint32_t p   = static_cast<uint32_t>(t.parents[c]);
    const uint32_t pt  = t.tokens[p];
    const uint32_t d   = depth[c];
    const double   q   = clamp_q(t.draft_prob[c]);

    double path = 1.0;
    for (int32_t a = int32_t(c); a > 0; a = t.parents[a]) path *= clamp_q(t.draft_prob[a]);

    phi[0] = 1.0;
    phi[1] = q;
    phi[2] = std::log(std::max(q, 1e-4)) / 9.210340371976184;
    phi[3] = path;
    phi[4u + std::min(std::max(d, 1u), 7u) - 1u] = 1.0;
    const uint32_t pd = depth[p];
    if (pd < DSPARK_BLOCK_SIZE) {
        const float cf = t.step_conf[pd];
        if (std::isfinite(cf) && cf >= 0.0f && cf <= 1.0f) phi[11] = double(cf);
    }
    phi[12] = (p == 0u) ? 1.0 : clamp_q(t.draft_prob[p]);
    phi[13] = (tok == pt) ? 1.0 : 0.0;
    for (uint32_t i = 0u; i < h.n_recent; i++) {
        if (h.recent[i] == tok) { phi[14] = 1.0; break; }
    }
    const uint32_t cnt = h.uni.count(key1(tok));
    phi[15] = (cnt > 0u) ? 1.0 : 0.0;
    phi[16] = std::log1p(double(cnt)) / std::log(double(SPEC_RLS_HIST_SCAN + 2u));
    phi[17] = (h.bi.count(key2(pt, tok)) > 0u) ? 1.0 : 0.0;
    uint32_t gt = 0u;
    bool has_gt = false;
    if (p == 0u) {
        has_gt = h.has_before_root != 0u;
        gt = h.before_root;
    } else {
        has_gt = true;
        gt = t.tokens[t.parents[p]];
    }
    if (has_gt) phi[18] = (h.tri.count(key3(gt, pt, tok)) > 0u) ? 1.0 : 0.0;
    if (cx && cx->temperature > 0.0f && std::isfinite(cx->temperature)) {
        const double g = spec_coupled_gumbel(cx->seed, uint64_t(t.root_kv_len) + uint64_t(pd), tok);
        const double s = std::log(std::max(q, 1e-6)) / double(cx->temperature) + g;
        phi[19] = std::min(std::max(g, -4.0), 12.0) / 8.0;
        phi[20] = std::min(std::max(s, -16.0), 16.0) / 16.0;
    }
    phi[21] = q * q;
    phi[22] = q * double(std::min(d, 7u)) / 7.0;
    phi[kDense + static_cast<uint32_t>(mix64(0xB0C4E7ull ^ uint64_t(tok)) % kBuckets)] = 1.0;
    return 1u;
}

// Returns false on invalid topology. depth[] is recomputed from parents (never trusted).
bool tree_depths(const DSparkDraftTree& t, uint32_t* depth) {
    if (t.num_nodes == 0u || t.num_nodes > DSPARK_MAX_TREE_NODES || t.parents[0] != -1) return false;
    depth[0] = 0u;
    for (uint32_t i = 1u; i < t.num_nodes; i++) {
        const int32_t p = t.parents[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) return false;
        depth[i] = depth[p] + 1u;
    }
    return true;
}

inline double predict_raw(const SpecRlsState* st, const double* phi) {
    if (!st || !st->initialized) return phi[1];  // Prior: p_hat == draft prob.
    double s = 0.0;
    for (uint32_t i = 0u; i < D; i++) s += st->w[i] * phi[i];
    return s;
}

inline double clamp_phat(double v) {
    if (!std::isfinite(v)) return kPHatMin;
    return std::min(std::max(v, kPHatMin), kPHatMax);
}

bool state_finite(const SpecRlsState* st) {
    for (uint32_t i = 0u; i < D; i++) {
        if (!std::isfinite(st->w[i]) || !std::isfinite(st->P[i * D + i])) return false;
    }
    return true;
}

void rls_update(SpecRlsState* st, const double* phi, double y) {
    uint32_t nz[D];
    uint32_t nnz = 0u;
    for (uint32_t j = 0u; j < D; j++) {
        if (phi[j] != 0.0) nz[nnz++] = j;
    }
    double u[D];
    double den = kLambda;
    for (uint32_t i = 0u; i < D; i++) {
        double s = 0.0;
        const double* row = st->P + i * D;
        for (uint32_t k = 0u; k < nnz; k++) s += row[nz[k]] * phi[nz[k]];
        u[i] = s;
    }
    for (uint32_t k = 0u; k < nnz; k++) den += phi[nz[k]] * u[nz[k]];
    if (!(den > 1e-12) || !std::isfinite(den)) return;
    const double inv_den = 1.0 / den;
    const double err = y - predict_raw(st, phi);
    for (uint32_t i = 0u; i < D; i++) st->w[i] += u[i] * inv_den * err;
    constexpr double inv_lambda = 1.0 / kLambda;
    for (uint32_t i = 0u; i < D; i++) {
        double* row = st->P + i * D;
        for (uint32_t j = 0u; j < D; j++) row[j] = (row[j] - (u[i] * u[j]) * inv_den) * inv_lambda;
    }
    double s[D];
    bool clamp = false;
    for (uint32_t i = 0u; i < D; i++) {
        const double pii = st->P[i * D + i];
        s[i] = (pii > kPMax) ? std::sqrt(kPMax / pii) : 1.0;
        clamp = clamp || (s[i] != 1.0);
    }
    if (clamp) {
        for (uint32_t i = 0u; i < D; i++) {
            for (uint32_t j = 0u; j < D; j++) st->P[i * D + j] *= (s[i] * s[j]);
        }
    }
    st->updates++;
}

// Telemetry: does the draft-best / RLS-best child of each verified parent equal the teacher token?
void update_top1_telemetry(SpecRlsState* st, const DSparkDraftTree& t, const double* phat,
                           const uint32_t* target, uint32_t n_rows) {
    for (uint32_t p = 0u; p < n_rows && p < t.num_nodes; p++) {
        int32_t best_d = -1, best_r = -1;
        for (uint32_t c = p + 1u; c < t.num_nodes; c++) {
            if (t.parents[c] != int32_t(p)) continue;
            if (best_d < 0 || t.draft_prob[c] > t.draft_prob[best_d]) best_d = int32_t(c);
            if (best_r < 0 || phat[c] > phat[best_r]) best_r = int32_t(c);
        }
        if (best_d < 0) continue;
        const double hd = (t.tokens[best_d] == target[p]) ? 1.0 : 0.0;
        const double hr = (t.tokens[best_r] == target[p]) ? 1.0 : 0.0;
        st->ema_top1_draft += kTop1Ema * (hd - st->ema_top1_draft);
        st->ema_top1_rls   += kTop1Ema * (hr - st->ema_top1_rls);
    }
}

}  // namespace

extern "C" {

void spec_rls_reset(SpecRlsState* st) {
    if (!st) return;
    std::memset(st, 0, sizeof(*st));
    for (uint32_t i = 0u; i < D; i++) st->P[i * D + i] = kP0;
    st->w[1] = 1.0;
    st->ema_top1_draft = 0.5;
    st->ema_top1_rls   = 0.5;
    st->initialized    = 1u;
}

double spec_rls_predict(const SpecRlsState* st, const SpecRlsContext* cx,
                        const DSparkDraftTree* tree, uint32_t node) {
    uint32_t depth[DSPARK_MAX_TREE_NODES];
    if (!tree || node == 0u || node >= tree->num_nodes || !tree_depths(*tree, depth)) return 0.0;
    HistIndex h;
    build_hist_index(cx, tree->tokens[0], h);
    double phi[D];
    node_features(*tree, node, depth, h, cx, phi);
    return clamp_phat(predict_raw(st, phi));
}

uint32_t spec_rls_select(const SpecRlsState* st, const SpecRlsContext* cx,
                         DSparkDraftTree* tree, uint32_t budget) {
    uint32_t depth[DSPARK_MAX_TREE_NODES];
    if (!tree || tree->num_nodes <= 1u || !tree_depths(*tree, depth)) return 0u;
    const DSparkDraftTree& t = *tree;
    const uint32_t n = t.num_nodes;
    const uint32_t B = std::min(std::max(budget, 1u), DSPARK_MAX_TREE_NODES);

    HistIndex h;
    build_hist_index(cx, t.tokens[0], h);
    double cal[DSPARK_MAX_TREE_NODES];
    cal[0] = 1.0;
    for (uint32_t c = 1u; c < n; c++) {
        double phi[D];
        node_features(t, c, depth, h, cx, phi);
        cal[c] = cal[t.parents[c]] * clamp_phat(predict_raw(st, phi));
    }

    // Best-first, ancestor-closed selection (a node is eligible once its parent is chosen).
    uint32_t order[DSPARK_MAX_TREE_NODES];
    int32_t  old_to_new[DSPARK_MAX_TREE_NODES];
    for (uint32_t i = 0u; i < n; i++) old_to_new[i] = -1;
    order[0] = 0u;
    old_to_new[0] = 0;
    uint32_t m = 1u;
    while (m < B) {
        int32_t best = -1;
        for (uint32_t c = 1u; c < n; c++) {
            if (old_to_new[c] >= 0 || old_to_new[t.parents[c]] < 0) continue;
            if (best < 0 || cal[c] > cal[best]) best = int32_t(c);
        }
        if (best < 0) break;
        old_to_new[best] = int32_t(m);
        order[m++] = uint32_t(best);
    }

    DSparkDraftTree out = t;
    float expected = 0.0f;
    bool changed = (m != n);
    for (uint32_t k = 0u; k < m; k++) {
        const uint32_t o = order[k];
        changed = changed || (o != k);
        out.tokens[k]     = t.tokens[o];
        out.parents[k]    = (k == 0u) ? -1 : old_to_new[t.parents[o]];
        out.depths[k]     = depth[o];
        out.draft_prob[k] = (k == 0u) ? 1.0f : t.draft_prob[o];
        out.path_prob[k]  = static_cast<float>(cal[o]);
        out.ancestor_mask[k] = (k == 0u) ? 1u : (out.ancestor_mask[out.parents[k]] | (1u << k));
        if (k > 0u) expected += out.path_prob[k];
        changed = changed || (std::memcmp(&out.path_prob[k], &t.path_prob[o], sizeof(float)) != 0);
    }
    for (uint32_t k = m; k < DSPARK_MAX_TREE_NODES; k++) {
        out.tokens[k] = 0u;
        out.parents[k] = 0;
        out.depths[k] = 0u;
        out.ancestor_mask[k] = 0u;
        out.draft_prob[k] = 0.0f;
        out.path_prob[k] = 0.0f;
    }
    out.num_nodes = m;
    out.expected_accepted = expected;
    *tree = out;
    return changed ? 1u : 0u;
}

uint32_t spec_rls_observe(SpecRlsState* st, const SpecRlsContext* cx,
                          const DSparkDraftTree* tree, const uint32_t* target_tokens,
                          uint32_t n_rows) {
    uint32_t depth[DSPARK_MAX_TREE_NODES];
    if (!st || !tree || !target_tokens || tree->num_nodes <= 1u || !tree_depths(*tree, depth)) return 0u;
    if (!st->initialized) spec_rls_reset(st);
    const DSparkDraftTree& t = *tree;
    const uint32_t rows = std::min(n_rows, t.num_nodes);

    HistIndex h;
    build_hist_index(cx, t.tokens[0], h);
    double phi_all[DSPARK_MAX_TREE_NODES][D];
    double phat[DSPARK_MAX_TREE_NODES] = {};
    for (uint32_t c = 1u; c < t.num_nodes; c++) {
        node_features(t, c, depth, h, cx, phi_all[c]);
        phat[c] = clamp_phat(predict_raw(st, phi_all[c]));
    }
    update_top1_telemetry(st, t, phat, target_tokens, rows);

    uint32_t applied = 0u;
    for (uint32_t c = 1u; c < t.num_nodes; c++) {
        const uint32_t p = static_cast<uint32_t>(t.parents[c]);
        if (p >= rows) continue;
        rls_update(st, phi_all[c], (target_tokens[p] == t.tokens[c]) ? 1.0 : 0.0);
        applied++;
    }
    st->observed_steps++;
    if (!state_finite(st)) spec_rls_reset(st);  // Deterministic recovery on every rank.
    return applied;
}

}  // extern "C"
