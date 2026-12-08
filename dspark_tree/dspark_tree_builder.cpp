// dspark_tree_builder.cpp — GPU DSpark 5-Layer Orchestrator + Best-First Parent-Conditioned
// SpecTree Builder (1-pass & 2-pass Causal Beam-Tree) + 100% Lossless (KL = 0.0) Verifiers.
#include "kimi_dspark_tree.h"
#include "dspark_kernels.cuh"
#include "../include/kimi_loader.h"
#include "../spec_boost_v7/kimi_spec_boost_v7.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <vector>

namespace kimi::dspark {

void fill_weights_from_loaded(
    const kimi::LoadedDSpark& loaded,
    const __nv_bfloat16* embed_tokens,
    const uint8_t* lm_head_w,
    const uint8_t* lm_head_s,
    uint32_t vocab_offset,
    uint32_t local_vocab,
    DSparkWeightsRef& out)
{
    std::memset(&out, 0, sizeof(out));
    out.local_q_heads  = loaded.local_q_heads  ? loaded.local_q_heads  : DSPARK_Q_HEADS;
    out.local_kv_heads = loaded.local_kv_heads ? loaded.local_kv_heads : DSPARK_KV_HEADS;
    out.local_inter    = loaded.local_inter    ? loaded.local_inter    : DSPARK_INTERMEDIATE;
    out.local_fc_in    = DSPARK_TAP_CONCAT;
    out.vocab_offset   = vocab_offset;
    out.local_vocab    = local_vocab ? local_vocab : DSPARK_VOCAB;
    out.full_vocab     = DSPARK_VOCAB;
    out.block_size     = loaded.block_size ? loaded.block_size : DSPARK_BLOCK_SIZE;
    out.mask_token_id  = loaded.mask_token_id ? loaded.mask_token_id : DSPARK_MASK_TOKEN;
    out.w_fc           = loaded.w_fc;
    out.s_fc           = loaded.s_fc;
    out.hidden_norm    = loaded.hidden_norm;
    out.final_norm     = loaded.final_norm;
    out.conf_w         = loaded.conf_w;
    out.conf_b         = loaded.conf_b;
    out.markov_w1      = loaded.markov_w1;
    out.markov_w2      = loaded.markov_w2;
    out.embed_tokens   = embed_tokens;
    out.lm_head_w      = lm_head_w;
    out.lm_head_s      = lm_head_s;
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
        out.layers[l].input_ln = loaded.layers[l].input_ln;
        out.layers[l].post_ln  = loaded.layers[l].post_ln;
        out.layers[l].q_norm   = loaded.layers[l].q_norm;
        out.layers[l].k_norm   = loaded.layers[l].k_norm;
        out.layers[l].w_q      = loaded.layers[l].w_q;
        out.layers[l].s_q      = loaded.layers[l].s_q;
        out.layers[l].w_k      = loaded.layers[l].w_k;
        out.layers[l].s_k      = loaded.layers[l].s_k;
        out.layers[l].w_v      = loaded.layers[l].w_v;
        out.layers[l].s_v      = loaded.layers[l].s_v;
        out.layers[l].w_o      = loaded.layers[l].w_o;
        out.layers[l].s_o      = loaded.layers[l].s_o;
        out.layers[l].w_gate   = loaded.layers[l].w_gate;
        out.layers[l].s_gate   = loaded.layers[l].s_gate;
        out.layers[l].w_up     = loaded.layers[l].w_up;
        out.layers[l].s_up     = loaded.layers[l].s_up;
        out.layers[l].w_down   = loaded.layers[l].w_down;
        out.layers[l].s_down   = loaded.layers[l].s_down;
    }
}

namespace {

static constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
static constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
static constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;

// Exact 10-round Philox4x32 matching Tessera engine/hooks/src/gumbel/mod.rs bit-for-bit.
static inline void philox4x32_10(uint32_t ctr[4], uint32_t key[2]) {
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = uint64_t(PHILOX_M0) * uint64_t(ctr[0]);
        uint64_t p1 = uint64_t(PHILOX_M1) * uint64_t(ctr[2]);
        uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ ctr[1] ^ key[0];
        uint32_t n1 = static_cast<uint32_t>(p1);
        uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ ctr[3] ^ key[1];
        uint32_t n3 = static_cast<uint32_t>(p0);
        ctr[0] = n0; ctr[1] = n1; ctr[2] = n2; ctr[3] = n3;
        key[0] += PHILOX_W0;
        key[1] += PHILOX_W1;
    }
}

static inline uint32_t get_spec_adaptive_flag() {
    const char* v = std::getenv("KIMI_FAST_SPEC_ADAPTIVE");
    if (!v || !v[0]) return 1u;
    return (std::atoi(v) != 0) ? 1u : 0u;
}

static inline bool read_dspark_active_m_env() {
    const char* v = std::getenv("KIMI_FAST_DSPARK_ACTIVE_M");
    if (!v || !v[0]) return false;
    return std::atoi(v) != 0;
}

static inline bool read_dspark_graph_env() {
    const char* v = std::getenv("KIMI_FAST_DSPARK_GRAPH");
    if (!v || !v[0]) return false;
    return std::atoi(v) != 0;
}

static inline bool read_batch_dspark_graph_env() {
    const char* v = std::getenv("KIMI_FAST_BATCH_DSPARK_GRAPH");
    if (!v || !v[0]) return false;
    return std::atoi(v) != 0;
}

static inline bool read_dspark_gated_2pass_env() {
    const char* v = std::getenv("KIMI_FAST_DSPARK_GATED_2PASS");
    if (!v || !v[0]) return false;
    return std::atoi(v) != 0;
}

static inline float read_dspark_2pass_c0_env() {
    const char* v = std::getenv("KIMI_FAST_DSPARK_2PASS_C0");
    if (!v || !v[0]) return 0.45f;
    char* endp = nullptr;
    float f = std::strtof(v, &endp);
    if (endp == v || !std::isfinite(f)) return 0.45f;
    return std::min(1.0f, std::max(0.0f, f));
}

static inline bool read_dspark_ttt_env() {
    const char* v = std::getenv("KIMI_FAST_DSPARK_TTT");
    if (!v || !v[0]) return false;
    return std::atoi(v) != 0;
}

struct DSparkGraphKey {
    uint32_t active_M;
    uint32_t num_new_taps;
    uint32_t is_preproj;
    uint64_t tap_ptrs[DSPARK_NUM_TAPS];

    bool operator==(const DSparkGraphKey& o) const {
        if (active_M != o.active_M || num_new_taps != o.num_new_taps || is_preproj != o.is_preproj) return false;
        for (uint32_t i = 0u; i < DSPARK_NUM_TAPS; i++) {
            if (tap_ptrs[i] != o.tap_ptrs[i]) return false;
        }
        return true;
    }
};

struct DSparkGraphEntry {
    DSparkGraphKey  key{};
    cudaGraphExec_t exec  = nullptr;
};

struct DSparkBatchGraphKey {
    uint32_t total_blk_rows;
    uint32_t num_reqs;
    uint32_t tap_bucket;       // 0 = no inline taps; 8 or 16 (sharded fc); 16 (replicated fc)
    uint32_t multi_kv_window;  // Multi-slot KV ring stride
    uint32_t fc_sharded;       // 1 when TP6 row-sharded w_fc AllGather is active for tap_bucket

    bool operator==(const DSparkBatchGraphKey& o) const {
        return total_blk_rows == o.total_blk_rows &&
               num_reqs == o.num_reqs &&
               tap_bucket == o.tap_bucket &&
               multi_kv_window == o.multi_kv_window &&
               fc_sharded == o.fc_sharded;
    }
};

struct DSparkBatchGraphEntry {
    DSparkBatchGraphKey key{};
    cudaGraphExec_t     exec      = nullptr;
    uint64_t            last_used = 0ull;
};

// Calibrates shortlist softmax probs q[0..K-1] against confidence_head output c in (0, 1].
// Guarantees P_hat(top1) == c and preserves calibrated non-top1 probabilities without top-8 tail blowup.
static void calibrate_probs(const float* raw_probs, uint32_t k, float conf,
                            bool use_conf, bool adaptive, float* out_cal) {
    if (k == 0u) return;
    if (!use_conf || !(conf > 0.0f && conf <= 1.0f)) {
        float s = 0.0f;
        for (uint32_t i = 0; i < k; i++) {
            out_cal[i] = std::max(0.0f, raw_probs[i]);
            s += out_cal[i];
        }
        if (s > 1.0f) {
            for (uint32_t i = 0; i < k; i++) out_cal[i] /= s;
        }
        return;
    }
    float p0_raw = std::max(raw_probs[0], 1e-6f);
    float c = std::min(std::max(conf, 1e-4f), 0.9999f);
    out_cal[0] = c;
    if (adaptive) {
        float rem_raw = std::max(1.0f - p0_raw, 1e-6f);
        float scale = std::min((1.0f - c) / rem_raw, c / p0_raw);
        for (uint32_t i = 1; i < k; i++) {
            out_cal[i] = std::max(0.0f, raw_probs[i]) * scale;
        }
        return;
    }
    float tail = 0.0f;
    for (uint32_t i = 1; i < k; i++) tail += std::max(0.0f, raw_probs[i]);
    if (tail > 1e-7f) {
        float scale = (1.0f - c) / tail;
        for (uint32_t i = 1; i < k; i++) {
            out_cal[i] = std::max(0.0f, raw_probs[i]) * scale;
        }
    } else {
        for (uint32_t i = 1; i < k; i++) out_cal[i] = 0.0f;
    }
}

// Target probability distribution after temperature / top-k / top-p filtering.
static void build_target_dist(
    const float* logits, uint32_t vocab, float temp, float top_p, uint32_t top_k,
    std::vector<std::pair<uint32_t, double>>& cands)
{
    cands.clear();
    if (vocab == 0u) return;
    double max_v = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < vocab; i++) {
        if (std::isfinite(logits[i]) && double(logits[i]) > max_v) {
            max_v = double(logits[i]);
        }
    }
    if (!std::isfinite(max_v)) return;
    double inv_t = (temp > 0.0f) ? (1.0 / double(temp)) : 1.0;

    cands.reserve(vocab);
    for (uint32_t i = 0; i < vocab; i++) {
        if (!std::isfinite(logits[i])) continue;
        double scaled = (double(logits[i]) - max_v) * inv_t;
        if (scaled < -40.0) continue;  // negligible exp(-40) ~ 4e-18
        cands.emplace_back(i, std::exp(scaled));
    }
    if (cands.empty()) {
        cands.emplace_back(0u, 1.0);
        return;
    }

    // Sort descending by prob, ascending by token id on ties.
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    if (top_k > 0u && top_k < cands.size()) {
        cands.resize(top_k);
    }

    double sum = 0.0;
    for (const auto& kv : cands) sum += kv.second;
    if (sum > 0.0) {
        for (auto& kv : cands) kv.second /= sum;
    }

    if (top_p > 0.0f && top_p < 1.0f && cands.size() > 1u) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < cands.size(); i++) {
            cum += cands[i].second;
            keep = i + 1;
            if (cum >= double(top_p)) break;
        }
        cands.resize(keep);
        double renorm = 0.0;
        for (const auto& kv : cands) renorm += kv.second;
        if (renorm > 0.0) {
            for (auto& kv : cands) kv.second /= renorm;
        }
    }
}

static uint32_t draw_gumbel_from_dist(
    const std::vector<std::pair<uint32_t, double>>& cands, uint64_t seed, uint64_t pos)
{
    if (cands.empty()) return 0u;
    if (cands.size() == 1u) return cands[0].first;
    uint32_t best_id = cands[0].first;
    double best_score = -std::numeric_limits<double>::infinity();
    bool found = false;
    for (const auto& kv : cands) {
        if (kv.second <= 0.0) continue;
        double score = std::log(kv.second) + dspark_philox_gumbel(seed, pos, kv.first);
        if (!found || score > best_score || (score == best_score && kv.first < best_id)) {
            best_score = score;
            best_id = kv.first;
            found = true;
        }
    }
    return best_id;
}

static uint32_t argmax_f32(const float* logits, uint32_t vocab) {
    uint32_t best = 0u;
    float bv = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < vocab; i++) {
        float v = logits[i];
        if (std::isfinite(v) && (v > bv || (v == bv && i < best))) {
            bv = v;
            best = i;
        }
    }
    return best;
}

static constexpr uint32_t MAX_TAP_CHUNK           = 64u;
static constexpr uint32_t MAX_BLK_ROWS            = DSPARK_MAX_TREE_NODES;  // 16 (supports 2*7 = 14)
static constexpr uint32_t MAX_BATCH_DSPARK_ROWS   = MAX_BLK_ROWS;           // 16
static constexpr uint32_t MAX_BATCH_DSPARK_GRAPHS = 8u;
static constexpr uint32_t MAX_MK_QUERIES          = 32u;

}  // namespace

}  // namespace kimi::dspark

// ============================================================================
// Context Struct Holding GPU Scratch, Sliding-Window KV Cache, & Pinned Staging
// ============================================================================
struct DSparkTreeCtx {
    DSparkWeightsRef w{};
    uint32_t max_kv_len = DSPARK_SLIDING_WINDOW;
    uint32_t kv_committed = 0u;
    uint32_t kv_min_pos = 0u;
    uint32_t q_dim = DSPARK_Q_DIM;
    uint32_t kv_dim = DSPARK_KV_DIM;
    uint32_t inter_dim = DSPARK_INTERMEDIATE;
    uint32_t fc_in = DSPARK_TAP_CONCAT;
    uint32_t local_vocab = DSPARK_VOCAB;

    // Sliding-window KV cache: 5 layers x [max_kv_len, local_kv_heads, 64] BF16
    __nv_bfloat16* d_k_cache[DSPARK_NUM_LAYERS] = {};
    __nv_bfloat16* d_v_cache[DSPARK_NUM_LAYERS] = {};

    // Device scratch buffers
    uint8_t*       d_tap_q = nullptr;       // [MAX_TAP_CHUNK, fc_in]
    uint8_t*       d_tap_s = nullptr;       // [MAX_TAP_CHUNK, fc_in/32]
    __nv_bfloat16* d_ctx_bf16 = nullptr;    // [MAX_TAP_CHUNK, 7168]
    uint8_t*       d_ctx_q = nullptr;       // [MAX_TAP_CHUNK, 7168]
    uint8_t*       d_ctx_s = nullptr;       // [MAX_TAP_CHUNK, 224]
    __nv_bfloat16* d_k_ctx_tmp = nullptr;   // [MAX_TAP_CHUNK, kv_dim]
    __nv_bfloat16* d_v_ctx_tmp = nullptr;   // [MAX_TAP_CHUNK, kv_dim]
    uint32_t*      d_ctx_pos = nullptr;     // [MAX_TAP_CHUNK]

    __nv_bfloat16* d_x = nullptr;           // [MAX_BLK_ROWS, 7168]
    __nv_bfloat16* d_x_norm = nullptr;      // [MAX_BLK_ROWS, 7168]
    uint8_t*       d_x_q = nullptr;         // [MAX_BLK_ROWS, 7168]
    uint8_t*       d_x_s = nullptr;         // [MAX_BLK_ROWS, 224]
    __nv_bfloat16* d_q = nullptr;           // [MAX_BLK_ROWS, q_dim]
    __nv_bfloat16* d_k_blk = nullptr;       // [MAX_BLK_ROWS, kv_dim]
    __nv_bfloat16* d_v_blk = nullptr;       // [MAX_BLK_ROWS, kv_dim]
    uint8_t*       d_attn_q = nullptr;      // [MAX_BLK_ROWS, q_dim]
    uint8_t*       d_attn_s = nullptr;      // [MAX_BLK_ROWS, q_dim/32]
    __nv_bfloat16* d_gate = nullptr;        // [MAX_BLK_ROWS, inter_dim]
    __nv_bfloat16* d_up = nullptr;          // [MAX_BLK_ROWS, inter_dim]
    uint8_t*       d_mlp_q = nullptr;       // [MAX_BLK_ROWS, inter_dim]
    uint8_t*       d_mlp_s = nullptr;       // [MAX_BLK_ROWS, inter_dim/32]
    __nv_bfloat16* d_tp_tmp = nullptr;      // [MAX_BLK_ROWS, 7168] (for TP>1 allreduce)
    uint32_t*      d_blk_toks = nullptr;    // [MAX_BLK_ROWS]
    uint32_t*      d_blk_pos = nullptr;     // [MAX_BLK_ROWS]

    __nv_bfloat16* d_logits = nullptr;      // [MAX_BLK_ROWS, local_vocab]
    uint32_t*      d_st1_ids = nullptr;     // [MAX_BLK_ROWS, 64 * 16]
    float*         d_st1_vals = nullptr;    // [MAX_BLK_ROWS, 64 * 16]
    float*         d_st1_max = nullptr;     // [MAX_BLK_ROWS, 64]
    float*         d_st1_sum = nullptr;     // [MAX_BLK_ROWS, 64]
    uint32_t*      d_short_ids = nullptr;   // [MAX_BLK_ROWS, 256]
    float*         d_short_vals = nullptr;  // [MAX_BLK_ROWS, 256]
    float*         d_short_lse = nullptr;   // [MAX_BLK_ROWS]
    float*         d_base_conf = nullptr;   // [MAX_BLK_ROWS]

    kimi::dspark::MarkovQuery* d_mk_q = nullptr;  // [MAX_MK_QUERIES]
    uint32_t*      d_mk_ids = nullptr;            // [MAX_MK_QUERIES, 8]
    float*         d_mk_logits = nullptr;         // [MAX_MK_QUERIES, 8]
    float*         d_mk_probs = nullptr;          // [MAX_MK_QUERIES, 8]
    float*         d_mk_conf = nullptr;           // [MAX_MK_QUERIES]
    DSparkDraftTree* d_out_tree = nullptr;        // [1] GPU Best-First SpecTree output
    kimi::dspark::DSparkGraphState* d_gstate = nullptr;  // [1] dynamic per-step graph params

    // Pinned host staging (zero page-fault overhead!)
    uint32_t*      h_blk_toks = nullptr;
    uint32_t*      h_blk_pos = nullptr;
    uint32_t*      h_ctx_pos = nullptr;
    kimi::dspark::MarkovQuery* h_mk_q = nullptr;
    uint32_t*      h_mk_ids = nullptr;
    float*         h_mk_logits = nullptr;
    float*         h_mk_probs = nullptr;
    float*         h_mk_conf = nullptr;
    DSparkDraftTree* h_out_tree = nullptr;
    kimi::dspark::DSparkGraphState* h_gstate = nullptr;

    // Lazily captured 1-pass DSpark step CUDA Graphs keyed by (active_M, tap_bucket, tap_ptrs)
    std::vector<kimi::dspark::DSparkGraphEntry> step_graphs;
    // Lazily captured batched 1-pass DSpark CUDA Graphs (fixed-capacity 8 LRU entries, zero-throw)
    kimi::dspark::DSparkBatchGraphEntry batch_graphs[kimi::dspark::MAX_BATCH_DSPARK_GRAPHS] = {};
    uint32_t num_batch_graphs            = 0u;
    uint64_t batch_graph_clock           = 0ull;
    uint64_t batch_graph_captures        = 0ull;
    uint64_t batch_graph_replays         = 0ull;
    bool     use_active_m                = false;
    bool     use_step_graph              = false;
    bool     use_batch_graph             = false;
    bool     batch_graph_fallback_logged = false;
    bool     use_gated_2pass             = false;
    float    gated_2pass_c0              = 0.45f;
    bool     use_ttt                     = false;

    // Lazy Online TTT state & race-free pre-TTT stash buffers (0 B allocated when KIMI_FAST_DSPARK_TTT=0)
    DSparkOnlineTttCtx* ttt_ctx                 = nullptr;
    __nv_bfloat16*      d_ttt_stash_h           = nullptr;  // [MAX_BLK_ROWS, DSPARK_HIDDEN]
    uint32_t*           d_ttt_stash_ids         = nullptr;  // [MAX_BLK_ROWS, DSPARK_SHORTLIST_K]
    float*              d_ttt_stash_vals        = nullptr;  // [MAX_BLK_ROWS, DSPARK_SHORTLIST_K]
    __nv_bfloat16*      d_ttt_pack_h            = nullptr;  // [SPEC_BOOST_TTT_MAX_BATCH, DSPARK_HIDDEN]
    uint32_t*           d_ttt_pack_ids          = nullptr;  // [SPEC_BOOST_TTT_MAX_BATCH, DSPARK_SHORTLIST_K]
    float*              d_ttt_pack_vals         = nullptr;  // [SPEC_BOOST_TTT_MAX_BATCH, DSPARK_SHORTLIST_K]
    cudaEvent_t         ttt_draft_done_ev       = nullptr;
    cudaEvent_t         ttt_stash_read_ev       = nullptr;
    cudaStream_t        ttt_last_stream         = nullptr;
    bool                ttt_stash_valid         = false;
    bool                ttt_stash_read_pending  = false;
    uint32_t            ttt_stash_root_tok      = 0u;
    uint32_t            ttt_stash_rows          = 0u;
    uint32_t            ttt_stash_p2_mode       = 0u;       // 0=1pass, 1=beam2(2-fork), 2=gated_2pass(1-fork)
    uint32_t            ttt_stash_p2_stride     = 0u;
    uint32_t            ttt_stash_p2_rows       = 0u;
    uint32_t            ttt_stash_p2_forks[DSPARK_MAX_BEAM_FORKS] = {};

    // Lazy multi-sequence KV pool + batched 1-pass staging (0 B when unused)
    uint32_t       multi_num_slots = 0u;
    uint32_t       multi_kv_window = 0u;
    uint32_t       multi_slot_kv_min[DSPARK_MULTI_MAX_SLOTS]    = {};
    uint32_t       multi_slot_valid_end[DSPARK_MULTI_MAX_SLOTS] = {};
    __nv_bfloat16* d_slot_k_slab   = nullptr;  // [multi_num_slots, 5, multi_kv_window, local_kv_heads, 64]
    __nv_bfloat16* d_slot_v_slab   = nullptr;
    kimi::dspark::DSparkBatchMeta* d_batch_meta      = nullptr;
    kimi::dspark::DSparkBatchMeta* h_batch_meta      = nullptr;
    DSparkDraftTree*               d_batch_out_trees = nullptr;  // [DSPARK_MULTI_MAX_SLOTS]
    DSparkDraftTree*               h_batch_out_trees = nullptr;  // [DSPARK_MULTI_MAX_SLOTS]

    // CUDA events for microsecond per-stage profiling
    cudaEvent_t ev[7] = {};
    bool events_ok = false;

    void release_batch_graphs() {
        for (uint32_t i = 0u; i < num_batch_graphs; i++) {
            if (batch_graphs[i].exec) { cudaGraphExecDestroy(batch_graphs[i].exec); batch_graphs[i].exec = nullptr; }
        }
        num_batch_graphs  = 0u;
        batch_graph_clock = 0ull;
    }

    void release() {
        if (ttt_ctx) {
            dspark_online_ttt_sync(ttt_ctx);
            dspark_online_ttt_free(ttt_ctx);
            ttt_ctx = nullptr;
        }
        if (ttt_draft_done_ev) { cudaEventDestroy(ttt_draft_done_ev); ttt_draft_done_ev = nullptr; }
        if (ttt_stash_read_ev) { cudaEventDestroy(ttt_stash_read_ev); ttt_stash_read_ev = nullptr; }
        ttt_stash_valid        = false;
        ttt_stash_read_pending = false;
        for (auto& ge : step_graphs) {
            if (ge.exec)  { cudaGraphExecDestroy(ge.exec); ge.exec = nullptr; }
        }
        step_graphs.clear();
        release_batch_graphs();
        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
            if (d_k_cache[l]) { cudaFree(d_k_cache[l]); d_k_cache[l] = nullptr; }
            if (d_v_cache[l]) { cudaFree(d_v_cache[l]); d_v_cache[l] = nullptr; }
        }
        auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto hfree = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        dfree(d_ttt_stash_h); dfree(d_ttt_stash_ids); dfree(d_ttt_stash_vals);
        dfree(d_ttt_pack_h);  dfree(d_ttt_pack_ids);  dfree(d_ttt_pack_vals);
        dfree(d_tap_q); dfree(d_tap_s); dfree(d_ctx_bf16); dfree(d_ctx_q); dfree(d_ctx_s);
        dfree(d_k_ctx_tmp); dfree(d_v_ctx_tmp); dfree(d_ctx_pos);
        dfree(d_x); dfree(d_x_norm); dfree(d_x_q); dfree(d_x_s);
        dfree(d_q); dfree(d_k_blk); dfree(d_v_blk); dfree(d_attn_q); dfree(d_attn_s);
        dfree(d_gate); dfree(d_up); dfree(d_mlp_q); dfree(d_mlp_s); dfree(d_tp_tmp);
        dfree(d_blk_toks); dfree(d_blk_pos);
        dfree(d_logits); dfree(d_st1_ids); dfree(d_st1_vals); dfree(d_st1_max); dfree(d_st1_sum);
        dfree(d_short_ids); dfree(d_short_vals); dfree(d_short_lse); dfree(d_base_conf);
        dfree(d_mk_q); dfree(d_mk_ids); dfree(d_mk_logits); dfree(d_mk_probs); dfree(d_mk_conf);
        dfree(d_out_tree); dfree(d_gstate);
        hfree(h_blk_toks); hfree(h_blk_pos); hfree(h_ctx_pos);
        hfree(h_mk_q); hfree(h_mk_ids); hfree(h_mk_logits); hfree(h_mk_probs); hfree(h_mk_conf);
        hfree(h_out_tree); hfree(h_gstate);
        dfree(d_slot_k_slab); dfree(d_slot_v_slab);
        dfree(d_batch_meta);  dfree(d_batch_out_trees);
        hfree(h_batch_meta);  hfree(h_batch_out_trees);
        multi_num_slots = 0u;
        multi_kv_window = 0u;
        if (events_ok) {
            for (int i = 0; i < 7; i++) if (ev[i]) { cudaEventDestroy(ev[i]); ev[i] = nullptr; }
            events_ok = false;
        }
    }
};

// Returns true when vocab is TP-sharded across ranks without a global shortlist merge callback,
// meaning shortlists/draft_prob/top1_d1_tok are rank-local and unsafe for TP-synchronized TTT or Gated 2-Pass.
static inline bool is_sharded_unmerged_vocab(const DSparkTreeCtx* ctx) {
    return ctx != nullptr && (ctx->local_vocab < ctx->w.full_vocab) && (ctx->w.shortlist_merge_fn == nullptr);
}

// Lazily initializes optional Online TTT state & race-free pre-TTT stash buffers on first use.
// Fails closed (returns error, never silently disables TTT on a single rank -> zero TP6 divergence!).
static KimiFastStatus ensure_ttt_initialized(DSparkTreeCtx* ctx) {
    if (!ctx) return KIMI_FAST_ERR_INVALID_ARG;
    if (is_sharded_unmerged_vocab(ctx)) return KIMI_FAST_ERR_INVALID_ARG;
    if (!ctx->w.markov_w2) return KIMI_FAST_ERR_INVALID_ARG;
    if (ctx->ttt_ctx != nullptr) return KIMI_FAST_OK;

    DSparkOnlineTttConfig tcfg = dspark_online_ttt_default_config();
    // Shortlist LoRA (A + B_m) + L2 bigram hash only (no pre-lm_head hidden B_h overhead).
    tcfg.enable_hidden_lora = 0u;

    DSparkOnlineTttCtx* ttt = nullptr;
    KimiFastStatus init_rc = dspark_online_ttt_init(&tcfg, ctx->w.full_vocab, &ttt);
    if (init_rc != KIMI_FAST_OK || !ttt) {
        return (init_rc != KIMI_FAST_OK) ? init_rc : KIMI_FAST_ERR_OOM;
    }

    auto dalloc = [](auto*& ptr, size_t count) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(*ptr)) == cudaSuccess;
    };
    bool ok = true;
    ok = ok && dalloc(ctx->d_ttt_stash_h,    size_t(kimi::dspark::MAX_BLK_ROWS) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_ttt_stash_ids,  size_t(kimi::dspark::MAX_BLK_ROWS) * DSPARK_SHORTLIST_K);
    ok = ok && dalloc(ctx->d_ttt_stash_vals, size_t(kimi::dspark::MAX_BLK_ROWS) * DSPARK_SHORTLIST_K);
    ok = ok && dalloc(ctx->d_ttt_pack_h,     size_t(SPEC_BOOST_TTT_MAX_BATCH) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_ttt_pack_ids,   size_t(SPEC_BOOST_TTT_MAX_BATCH) * DSPARK_SHORTLIST_K);
    ok = ok && dalloc(ctx->d_ttt_pack_vals,  size_t(SPEC_BOOST_TTT_MAX_BATCH) * DSPARK_SHORTLIST_K);
    ok = ok && (cudaEventCreateWithFlags(&ctx->ttt_draft_done_ev, cudaEventDisableTiming) == cudaSuccess);
    ok = ok && (cudaEventCreateWithFlags(&ctx->ttt_stash_read_ev, cudaEventDisableTiming) == cudaSuccess);

    if (!ok) {
        dspark_online_ttt_free(ttt);
        auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        dfree(ctx->d_ttt_stash_h); dfree(ctx->d_ttt_stash_ids); dfree(ctx->d_ttt_stash_vals);
        dfree(ctx->d_ttt_pack_h);  dfree(ctx->d_ttt_pack_ids);  dfree(ctx->d_ttt_pack_vals);
        if (ctx->ttt_draft_done_ev) { cudaEventDestroy(ctx->ttt_draft_done_ev); ctx->ttt_draft_done_ev = nullptr; }
        if (ctx->ttt_stash_read_ev) { cudaEventDestroy(ctx->ttt_stash_read_ev); ctx->ttt_stash_read_ev = nullptr; }
        return KIMI_FAST_ERR_OOM;
    }
    ctx->ttt_ctx = ttt;
    return KIMI_FAST_OK;
}

// Internal helper: runs 5 Qwen3 layers + final norm + lm_head + Top-256 + optional TTT + conf_base
// for `num_branches` x `branch_len` block rows (optionally appending `num_ctx` context rows).
// When out_row_start > 0, skips leading rows in the LM-head/shortlist stage (e.g. Gated Pass-2 skips
// row 0 root_token) and writes outputs into row offset `out_dst_offset` (preserving Pass-1 rows!).
static KimiFastStatus run_dspark_backbone(
    DSparkTreeCtx* ctx,
    uint32_t num_ctx,
    uint32_t ctx_start_pos,
    uint32_t ctx_kv_len_after,
    const uint32_t* blk_toks_host,
    const uint32_t* blk_pos_host,
    uint32_t num_branches,
    uint32_t branch_len,
    bool record_events,
    cudaStream_t stream,
    uint32_t out_row_start = 0u,
    uint32_t out_dst_offset = 0u,
    const uint32_t* ttt_prev_toks = nullptr,
    bool stash_for_ttt = false)
{
    using namespace kimi::dspark;
    uint32_t M_blk = num_branches * branch_len;
    if (M_blk == 0u || M_blk > MAX_BLK_ROWS) return KIMI_FAST_ERR_INVALID_ARG;
    if (out_row_start >= M_blk) return KIMI_FAST_ERR_INVALID_ARG;
    uint32_t out_rows = M_blk - out_row_start;
    if (out_dst_offset + out_rows > MAX_BLK_ROWS) return KIMI_FAST_ERR_INVALID_ARG;

    std::memcpy(ctx->h_blk_toks, blk_toks_host, M_blk * sizeof(uint32_t));
    std::memcpy(ctx->h_blk_pos,  blk_pos_host,  M_blk * sizeof(uint32_t));
    cudaMemcpyAsync(ctx->d_blk_toks, ctx->h_blk_toks, M_blk * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(ctx->d_blk_pos,  ctx->h_blk_pos,  M_blk * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);

    // Embed lookup for block tokens -> d_x [M_blk, 7168] BF16
    launch_dspark_embed_gather(ctx->w.embed_tokens, ctx->d_blk_toks, ctx->d_x, M_blk, stream);

    bool use_tp = (ctx->w.allreduce_fn != nullptr);

    // 5 Qwen3 Transformer Layers
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
        const auto& L = ctx->w.layers[l];

        // 1) Context K, V projection + QK-norm + RoPE + sliding-window KV cache append
        if (num_ctx > 0u) {
            Mxfp8Seg kv_segs[2] = {
                {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
            };
            launch_dspark_mxfp8_gemv(ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, num_ctx, DSPARK_HIDDEN, stream);
            launch_dspark_qk_norm_rope(
                ctx->d_k_ctx_tmp, L.k_norm, nullptr,
                num_ctx, ctx->w.local_kv_heads,
                ctx->d_k_cache[l], ctx->d_v_ctx_tmp, ctx->d_v_cache[l],
                ctx->max_kv_len, stream, ctx_start_pos);
        }

        // 2) Input RMSNorm + MXFP8 act_quant -> fused Q + K_blk + V_blk GEMV
        launch_dspark_rmsnorm_quant(ctx->d_x, L.input_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                    M_blk, DSPARK_HIDDEN, stream);
        Mxfp8Seg qkv_segs[3] = {
            {L.w_q, L.s_q, ctx->d_q,     ctx->q_dim,  0u},
            {L.w_k, L.s_k, ctx->d_k_blk, ctx->kv_dim, 0u},
            {L.w_v, L.s_v, ctx->d_v_blk, ctx->kv_dim, 0u}
        };
        launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, qkv_segs, 3u, M_blk, DSPARK_HIDDEN, stream);

        // 3) Per-head QK-RMSNorm + RoPE on Q and ephemeral K_blk
        launch_dspark_qk_norm_rope(
            ctx->d_q, L.q_norm, ctx->d_blk_pos, M_blk, ctx->w.local_q_heads,
            nullptr, nullptr, nullptr, 0u, stream);
        launch_dspark_qk_norm_rope(
            ctx->d_k_blk, L.k_norm, ctx->d_blk_pos, M_blk, ctx->w.local_kv_heads,
            nullptr, nullptr, nullptr, 0u, stream);

        // 4) Causal Sliding-Window GQA + fused MXFP8 act_quant for o_proj
        launch_dspark_gqa_causal_quant(
            ctx->d_q, ctx->d_k_blk, ctx->d_v_blk,
            ctx->d_k_cache[l], ctx->d_v_cache[l],
            ctx->d_blk_pos, ctx_kv_len_after, ctx->max_kv_len,
            num_branches, branch_len,
            ctx->w.local_q_heads, ctx->w.local_kv_heads,
            ctx->d_attn_q, ctx->d_attn_s, stream, ctx->kv_min_pos);

        // 5) o_proj + residual add (with optional TP AllReduce hook)
        if (!use_tp) {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_x, DSPARK_HIDDEN, 1u};
            launch_dspark_mxfp8_gemv(ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, M_blk, ctx->q_dim, stream);
        } else {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            launch_dspark_mxfp8_gemv(ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, M_blk, ctx->q_dim, stream);
            int rc = ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, M_blk, DSPARK_HIDDEN, stream);
            if (rc != 0) return KIMI_FAST_ERR_RDMA;
            launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, M_blk, DSPARK_HIDDEN, stream);
        }

        // 6) Post-Attention RMSNorm -> fused Gate + Up GEMV -> SwiGLU + quant -> Down + residual
        launch_dspark_rmsnorm_quant(ctx->d_x, L.post_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                    M_blk, DSPARK_HIDDEN, stream);
        Mxfp8Seg mlp1[2] = {
            {L.w_gate, L.s_gate, ctx->d_gate, ctx->inter_dim, 0u},
            {L.w_up,   L.s_up,   ctx->d_up,   ctx->inter_dim, 0u}
        };
        launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, mlp1, 2u, M_blk, DSPARK_HIDDEN, stream);
        launch_dspark_swiglu_quant(ctx->d_gate, ctx->d_up, ctx->d_mlp_q, ctx->d_mlp_s,
                                   M_blk, ctx->inter_dim, stream);
        if (!use_tp) {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_x, DSPARK_HIDDEN, 1u};
            launch_dspark_mxfp8_gemv(ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, M_blk, ctx->inter_dim, stream);
        } else {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            launch_dspark_mxfp8_gemv(ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, M_blk, ctx->inter_dim, stream);
            int rc = ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, M_blk, DSPARK_HIDDEN, stream);
            if (rc != 0) return KIMI_FAST_ERR_RDMA;
            launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, M_blk, DSPARK_HIDDEN, stream);
        }
    }

    const __nv_bfloat16* x_out_in  = ctx->d_x + uint64_t(out_row_start) * DSPARK_HIDDEN;
    __nv_bfloat16* x_norm_dst      = ctx->d_x_norm + uint64_t(out_dst_offset) * DSPARK_HIDDEN;
    uint32_t*      short_ids_dst   = ctx->d_short_ids + uint64_t(out_dst_offset) * DSPARK_SHORTLIST_K;
    float*         short_vals_dst  = ctx->d_short_vals + uint64_t(out_dst_offset) * DSPARK_SHORTLIST_K;
    float*         short_lse_dst   = ctx->d_short_lse + out_dst_offset;
    float*         base_conf_dst   = ctx->d_base_conf + out_dst_offset;

    // Final RMSNorm -> x_norm_dst (for conf_head & TTT) + d_x_q/d_x_s (for lm_head)
    launch_dspark_rmsnorm_quant(x_out_in, ctx->w.final_norm, x_norm_dst,
                                ctx->d_x_q, ctx->d_x_s, out_rows, DSPARK_HIDDEN, stream);
    if (record_events && ctx->events_ok) cudaEventRecord(ctx->ev[2], stream);

    // LM Head MXFP8 GEMV -> [out_rows, local_vocab] BF16
    Mxfp8Seg lm_seg = {ctx->w.lm_head_w, ctx->w.lm_head_s, ctx->d_logits, ctx->local_vocab, 0u};
    launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, &lm_seg, 1u, out_rows, DSPARK_HIDDEN, stream);
    if (record_events && ctx->events_ok) cudaEventRecord(ctx->ev[3], stream);

    // Exact 2-stage Top-256 shortlist + full-vocab LSE + optional TP6 global shortlist merge
    launch_dspark_vocab_top256(
        ctx->d_logits, out_rows, ctx->w.vocab_offset, ctx->local_vocab,
        ctx->d_st1_ids, ctx->d_st1_vals, ctx->d_st1_max, ctx->d_st1_sum,
        short_ids_dst, short_vals_dst, short_lse_dst, stream);
    if (ctx->w.shortlist_merge_fn) {
        int mrc = ctx->w.shortlist_merge_fn(ctx->w.shortlist_merge_user,
                                            short_ids_dst, short_vals_dst,
                                            short_lse_dst, out_rows, stream);
        if (mrc != 0) return KIMI_FAST_ERR_RDMA;
    }

    // Optional Online TTT (KIMI_FAST_DSPARK_TTT=1): stash PRE-TTT hidden & shortlist, then apply LoRA + Bigram!
    if (stash_for_ttt) {
        KimiFastStatus tinit_rc = ensure_ttt_initialized(ctx);
        if (tinit_rc != KIMI_FAST_OK) return tinit_rc;
        if (ctx->ttt_stash_read_pending) {
            cudaStreamWaitEvent(stream, ctx->ttt_stash_read_ev, 0);
            ctx->ttt_stash_read_pending = false;
        }
        cudaMemcpyAsync(ctx->d_ttt_stash_h + uint64_t(out_dst_offset) * DSPARK_HIDDEN,
                        x_norm_dst, size_t(out_rows) * DSPARK_HIDDEN * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(ctx->d_ttt_stash_ids + uint64_t(out_dst_offset) * DSPARK_SHORTLIST_K,
                        short_ids_dst, size_t(out_rows) * DSPARK_SHORTLIST_K * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(ctx->d_ttt_stash_vals + uint64_t(out_dst_offset) * DSPARK_SHORTLIST_K,
                        short_vals_dst, size_t(out_rows) * DSPARK_SHORTLIST_K * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream);
        KimiFastStatus trc = dspark_online_ttt_apply_shortlist(
            ctx->ttt_ctx, x_norm_dst, ctx->w.markov_w2,
            short_ids_dst, short_vals_dst, ttt_prev_toks, out_rows, stream);
        if (trc != KIMI_FAST_OK) return trc;
    }

    if (ctx->w.conf_w) {
        launch_dspark_conf_base(x_norm_dst, ctx->w.conf_w, ctx->w.conf_b,
                                base_conf_dst, out_rows, stream);
    }
    if (record_events && ctx->events_ok) cudaEventRecord(ctx->ev[4], stream);
    return KIMI_FAST_OK;
}

// Evaluates a batch of (step_idx, parent_tok) Markov+Conf queries on GPU and reads back Top-8.
static KimiFastStatus eval_markov_queries(
    DSparkTreeCtx* ctx,
    const kimi::dspark::MarkovQuery* queries,
    uint32_t nq,
    cudaStream_t stream)
{
    using namespace kimi::dspark;
    if (nq == 0u) return KIMI_FAST_OK;
    if (nq > MAX_MK_QUERIES) return KIMI_FAST_ERR_INVALID_ARG;
    std::memcpy(ctx->h_mk_q, queries, nq * sizeof(MarkovQuery));
    cudaMemcpyAsync(ctx->d_mk_q, ctx->h_mk_q, nq * sizeof(MarkovQuery),
                    cudaMemcpyHostToDevice, stream);
    launch_dspark_markov_shortlist_batch(
        ctx->d_mk_q, nq,
        ctx->d_short_ids, ctx->d_short_vals,
        ctx->w.markov_w1, ctx->w.markov_w2,
        ctx->w.conf_w, ctx->w.conf_w ? ctx->d_base_conf : nullptr,
        ctx->d_mk_ids, ctx->d_mk_logits, ctx->d_mk_probs, ctx->d_mk_conf, stream);
    cudaMemcpyAsync(ctx->h_mk_ids,    ctx->d_mk_ids,    nq * DSPARK_TOPK_PER_PARENT * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(ctx->h_mk_logits, ctx->d_mk_logits, nq * DSPARK_TOPK_PER_PARENT * sizeof(float),    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(ctx->h_mk_probs,  ctx->d_mk_probs,  nq * DSPARK_TOPK_PER_PARENT * sizeof(float),    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(ctx->h_mk_conf,   ctx->d_mk_conf,   nq * sizeof(float),                            cudaMemcpyDeviceToHost, stream);
    cudaError_t err = cudaStreamSynchronize(stream);
    return (err == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

static inline bool is_sharded_fc_active(const DSparkTreeCtx* ctx, uint32_t rows) {
    return ctx->w.fc_allgather_fn != nullptr &&
           ctx->w.fc_out_count > 0u && ctx->w.fc_out_count < DSPARK_HIDDEN &&
           (ctx->w.fc_out_offset & 7u) == 0u && (ctx->w.fc_out_count & 7u) == 0u &&
           uint64_t(ctx->w.fc_out_offset) + uint64_t(ctx->w.fc_out_count) <= DSPARK_HIDDEN &&
           uint64_t(rows) * uint64_t(ctx->w.fc_out_count) <= uint64_t(kimi::dspark::MAX_BLK_ROWS) * DSPARK_HIDDEN;
}

// Helper: run w_fc [7168, 35840] either TP6 row-sharded (43.5 MB/rank + 25 us AllGather) or replicated.
static KimiFastStatus run_dspark_fc_project(
    DSparkTreeCtx* ctx, uint32_t rows, cudaStream_t stream,
    const uint32_t* M_dev = nullptr)
{
    using namespace kimi::dspark;
    if (is_sharded_fc_active(ctx, rows)) {
        const uint8_t* w_slice = ctx->w.w_fc + uint64_t(ctx->w.fc_out_offset) * ctx->fc_in;
        const uint8_t* s_slice = ctx->w.s_fc + uint64_t(ctx->w.fc_out_offset) * (ctx->fc_in >> 5u);
        Mxfp8Seg fc_seg = {w_slice, s_slice, ctx->d_tp_tmp, ctx->w.fc_out_count, 0u};
        launch_dspark_mxfp8_gemv(ctx->d_tap_q, ctx->d_tap_s, &fc_seg, 1u, rows, ctx->fc_in, stream, M_dev);
        int rc = ctx->w.fc_allgather_fn(ctx->w.fc_allgather_user, ctx->d_tp_tmp,
                                        ctx->w.fc_out_count, ctx->d_ctx_bf16, rows, stream);
        if (rc != 0) return KIMI_FAST_ERR_RDMA;
        return KIMI_FAST_OK;
    }
    Mxfp8Seg fc_seg = {ctx->w.w_fc, ctx->w.s_fc, ctx->d_ctx_bf16, DSPARK_HIDDEN, 0u};
    launch_dspark_mxfp8_gemv(ctx->d_tap_q, ctx->d_tap_s, &fc_seg, 1u, rows, ctx->fc_in, stream, M_dev);
    return KIMI_FAST_OK;
}

KimiFastStatus dspark_tree_ingest_taps_5ptrs(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* const target_taps[DSPARK_NUM_TAPS],
    uint32_t num_taps,
    uint32_t start_pos,
    cudaStream_t stream)
{
    using namespace kimi::dspark;
    if (!ctx || !target_taps) return KIMI_FAST_ERR_INVALID_ARG;
    if (num_taps == 0u) return KIMI_FAST_OK;
    uint32_t max_chunk = std::max(1u, std::min(MAX_TAP_CHUNK, ctx->max_kv_len));
    uint32_t done = 0u;
    while (done < num_taps) {
        uint32_t chunk = std::min(num_taps - done, max_chunk);
        const __nv_bfloat16* p5[DSPARK_NUM_TAPS];
        for (uint32_t t = 0; t < DSPARK_NUM_TAPS; t++) {
            p5[t] = target_taps[t] ? (target_taps[t] + uint64_t(done) * DSPARK_HIDDEN) : nullptr;
        }
        launch_dspark_taps5_quant(p5[0], p5[1], p5[2], p5[3], p5[4],
                                  ctx->d_tap_q, ctx->d_tap_s, chunk, 0u, ctx->fc_in, stream);
        KimiFastStatus fcrc = run_dspark_fc_project(ctx, chunk, stream);
        if (fcrc != KIMI_FAST_OK) return fcrc;
        launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                    ctx->d_ctx_q, ctx->d_ctx_s, chunk, DSPARK_HIDDEN, stream);
        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
            const auto& L = ctx->w.layers[l];
            Mxfp8Seg kv_segs[2] = {
                {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
            };
            launch_dspark_mxfp8_gemv(ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, chunk, DSPARK_HIDDEN, stream);
            launch_dspark_qk_norm_rope(
                ctx->d_k_ctx_tmp, L.k_norm, nullptr, chunk, ctx->w.local_kv_heads,
                ctx->d_k_cache[l], ctx->d_v_ctx_tmp, ctx->d_v_cache[l],
                ctx->max_kv_len, stream, start_pos + done);
        }
        done += chunk;
    }
    ctx->kv_committed = start_pos + num_taps;
    return KIMI_FAST_OK;
}

// Record full 1-pass DSpark draft step into a CUDA Graph (reads all dynamic params from ctx->d_gstate).
// When dyn_preproj_taps is true, num_new_taps is read dynamically from ctx->d_gstate->num_new_taps
// (collapsing all 0..16 tap counts on dspark_tree_draft_step_ctx_bf16 into ONE captured graph!).
static KimiFastStatus record_dspark_1pass_graph_body(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* const taps5[DSPARK_NUM_TAPS],
    const __nv_bfloat16* preproj_ctx_bf16,
    uint32_t cap_taps,
    bool dyn_preproj_taps,
    uint32_t active_M,
    cudaStream_t stream)
{
    using namespace kimi::dspark;
    if (active_M == 0u || active_M > MAX_BLK_ROWS) return KIMI_FAST_ERR_INVALID_ARG;
    const uint32_t* taps_m_dev = dyn_preproj_taps ? &ctx->d_gstate->num_new_taps : nullptr;

    if (cap_taps > 0u) {
        if (preproj_ctx_bf16 != nullptr) {
            launch_dspark_rmsnorm_quant(preproj_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                        ctx->d_ctx_q, ctx->d_ctx_s, cap_taps, DSPARK_HIDDEN, stream, taps_m_dev);
        } else {
            launch_dspark_taps5_quant(taps5[0], taps5[1], taps5[2], taps5[3], taps5[4],
                                      ctx->d_tap_q, ctx->d_tap_s, cap_taps, 0u, ctx->fc_in, stream);
            KimiFastStatus fcrc = run_dspark_fc_project(ctx, cap_taps, stream);
            if (fcrc != KIMI_FAST_OK) return fcrc;
            launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                        ctx->d_ctx_q, ctx->d_ctx_s, cap_taps, DSPARK_HIDDEN, stream);
        }
    }

    launch_dspark_embed_gather(ctx->w.embed_tokens, ctx->d_gstate->blk_toks, ctx->d_x, active_M, stream);

    const bool use_tp = (ctx->w.allreduce_fn != nullptr);
    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; l++) {
        const auto& L = ctx->w.layers[l];

        if (cap_taps > 0u) {
            Mxfp8Seg kv_segs[2] = {
                {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
            };
            launch_dspark_mxfp8_gemv(ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, cap_taps, DSPARK_HIDDEN, stream, taps_m_dev);
            launch_dspark_qk_norm_rope(
                ctx->d_k_ctx_tmp, L.k_norm, nullptr,
                cap_taps, ctx->w.local_kv_heads,
                ctx->d_k_cache[l], ctx->d_v_ctx_tmp, ctx->d_v_cache[l],
                ctx->max_kv_len, stream, 0u, &ctx->d_gstate->ctx_pos0, taps_m_dev);
        }

        launch_dspark_rmsnorm_quant(ctx->d_x, L.input_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                    active_M, DSPARK_HIDDEN, stream);
        Mxfp8Seg qkv_segs[3] = {
            {L.w_q, L.s_q, ctx->d_q,     ctx->q_dim,  0u},
            {L.w_k, L.s_k, ctx->d_k_blk, ctx->kv_dim, 0u},
            {L.w_v, L.s_v, ctx->d_v_blk, ctx->kv_dim, 0u}
        };
        launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, qkv_segs, 3u, active_M, DSPARK_HIDDEN, stream);

        launch_dspark_qk_norm_rope(
            ctx->d_q, L.q_norm, ctx->d_gstate->blk_pos, active_M, ctx->w.local_q_heads,
            nullptr, nullptr, nullptr, 0u, stream);
        launch_dspark_qk_norm_rope(
            ctx->d_k_blk, L.k_norm, ctx->d_gstate->blk_pos, active_M, ctx->w.local_kv_heads,
            nullptr, nullptr, nullptr, 0u, stream);

        launch_dspark_gqa_causal_quant(
            ctx->d_q, ctx->d_k_blk, ctx->d_v_blk,
            ctx->d_k_cache[l], ctx->d_v_cache[l],
            ctx->d_gstate->blk_pos, 0u, ctx->max_kv_len,
            1u, active_M,
            ctx->w.local_q_heads, ctx->w.local_kv_heads,
            ctx->d_attn_q, ctx->d_attn_s, stream, 0u,
            &ctx->d_gstate->kv_len, &ctx->d_gstate->kv_min_pos);

        if (!use_tp) {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_x, DSPARK_HIDDEN, 1u};
            launch_dspark_mxfp8_gemv(ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, active_M, ctx->q_dim, stream);
        } else {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            launch_dspark_mxfp8_gemv(ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, active_M, ctx->q_dim, stream);
            int rc = ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, active_M, DSPARK_HIDDEN, stream);
            if (rc != 0) return KIMI_FAST_ERR_RDMA;
            launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, active_M, DSPARK_HIDDEN, stream);
        }

        launch_dspark_rmsnorm_quant(ctx->d_x, L.post_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                    active_M, DSPARK_HIDDEN, stream);
        Mxfp8Seg mlp1[2] = {
            {L.w_gate, L.s_gate, ctx->d_gate, ctx->inter_dim, 0u},
            {L.w_up,   L.s_up,   ctx->d_up,   ctx->inter_dim, 0u}
        };
        launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, mlp1, 2u, active_M, DSPARK_HIDDEN, stream);
        launch_dspark_swiglu_quant(ctx->d_gate, ctx->d_up, ctx->d_mlp_q, ctx->d_mlp_s,
                                   active_M, ctx->inter_dim, stream);
        if (!use_tp) {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_x, DSPARK_HIDDEN, 1u};
            launch_dspark_mxfp8_gemv(ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, active_M, ctx->inter_dim, stream);
        } else {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            launch_dspark_mxfp8_gemv(ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, active_M, ctx->inter_dim, stream);
            int rc = ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, active_M, DSPARK_HIDDEN, stream);
            if (rc != 0) return KIMI_FAST_ERR_RDMA;
            launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, active_M, DSPARK_HIDDEN, stream);
        }
    }

    launch_dspark_rmsnorm_quant(ctx->d_x, ctx->w.final_norm, ctx->d_x_norm,
                                ctx->d_x_q, ctx->d_x_s, active_M, DSPARK_HIDDEN, stream);
    Mxfp8Seg lm_seg = {ctx->w.lm_head_w, ctx->w.lm_head_s, ctx->d_logits, ctx->local_vocab, 0u};
    launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, &lm_seg, 1u, active_M, DSPARK_HIDDEN, stream);
    launch_dspark_vocab_top256(
        ctx->d_logits, active_M, ctx->w.vocab_offset, ctx->local_vocab,
        ctx->d_st1_ids, ctx->d_st1_vals, ctx->d_st1_max, ctx->d_st1_sum,
        ctx->d_short_ids, ctx->d_short_vals, ctx->d_short_lse, stream);
    if (ctx->w.shortlist_merge_fn) {
        int mrc = ctx->w.shortlist_merge_fn(ctx->w.shortlist_merge_user,
                                            ctx->d_short_ids, ctx->d_short_vals,
                                            ctx->d_short_lse, active_M, stream);
        if (mrc != 0) return KIMI_FAST_ERR_RDMA;
    }
    if (ctx->w.conf_w) {
        launch_dspark_conf_base(ctx->d_x_norm, ctx->w.conf_w, ctx->w.conf_b,
                                ctx->d_base_conf, active_M, stream);
    }
    launch_dspark_build_spectree_gpu_dev(
        &ctx->d_gstate->tree_params,
        ctx->d_short_ids, ctx->d_short_vals,
        ctx->w.markov_w1, ctx->w.markov_w2,
        ctx->w.conf_w, ctx->w.conf_w ? ctx->d_base_conf : nullptr,
        ctx->d_out_tree, stream);
    cudaMemcpyAsync(ctx->h_out_tree, ctx->d_out_tree, sizeof(DSparkDraftTree),
                    cudaMemcpyDeviceToHost, stream);
    return KIMI_FAST_OK;
}

// Record full batched 1-pass DSpark forward + multi-CTA SpecTree + D2H copy into a CUDA Graph.
// All per-step dynamic metadata (slot_ids, kv_lens, kv_min_pos, root_tokens, blk_offsets,
// tap pointers/positions, total_tap_rows, tree_params) is read from ctx->d_batch_meta,
// which is uploaded once via H2D cudaMemcpyAsync immediately before cudaGraphLaunch.
static KimiFastStatus record_dspark_batch_1pass_graph_body(
    DSparkTreeCtx* ctx,
    uint32_t total_blk_rows,
    uint32_t num_reqs,
    uint32_t tap_bucket,
    cudaStream_t stream)
{
    using namespace kimi::dspark;
    if (total_blk_rows == 0u || total_blk_rows > MAX_BATCH_DSPARK_ROWS ||
        num_reqs == 0u || num_reqs > ctx->multi_num_slots ||
        tap_bucket > MAX_BATCH_DSPARK_ROWS) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    const uint32_t* taps_m_dev = (tap_bucket > 0u) ? &ctx->d_batch_meta->total_tap_rows : nullptr;

    if (tap_bucket > 0u) {
        launch_dspark_taps5_quant_batched(ctx->d_batch_meta->tap_rows,
                                          ctx->d_tap_q, ctx->d_tap_s,
                                          tap_bucket, 0u, ctx->fc_in, stream, taps_m_dev);
        KimiFastStatus fcrc = run_dspark_fc_project(ctx, tap_bucket, stream, taps_m_dev);
        if (fcrc != KIMI_FAST_OK) return fcrc;
        launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                    ctx->d_ctx_q, ctx->d_ctx_s,
                                    tap_bucket, DSPARK_HIDDEN, stream, taps_m_dev);
    }

    launch_dspark_embed_gather(ctx->w.embed_tokens, ctx->d_batch_meta->blk_toks,
                               ctx->d_x, total_blk_rows, stream);
    const bool use_tp = (ctx->w.allreduce_fn != nullptr);

    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; l++) {
        const auto& L = ctx->w.layers[l];

        if (tap_bucket > 0u) {
            Mxfp8Seg kv_segs[2] = {
                {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
            };
            launch_dspark_mxfp8_gemv(ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u,
                                     tap_bucket, DSPARK_HIDDEN, stream, taps_m_dev);
            launch_dspark_qk_norm_rope_scatter(
                ctx->d_k_ctx_tmp, L.k_norm, ctx->d_batch_meta->tap_rows,
                tap_bucket, ctx->w.local_kv_heads, l, ctx->multi_kv_window,
                ctx->d_slot_k_slab, ctx->d_v_ctx_tmp, ctx->d_slot_v_slab, stream, taps_m_dev);
        }

        launch_dspark_rmsnorm_quant(ctx->d_x, L.input_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                    total_blk_rows, DSPARK_HIDDEN, stream);
        Mxfp8Seg qkv_segs[3] = {
            {L.w_q, L.s_q, ctx->d_q,     ctx->q_dim,  0u},
            {L.w_k, L.s_k, ctx->d_k_blk, ctx->kv_dim, 0u},
            {L.w_v, L.s_v, ctx->d_v_blk, ctx->kv_dim, 0u}
        };
        launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, qkv_segs, 3u, total_blk_rows, DSPARK_HIDDEN, stream);

        launch_dspark_qk_norm_rope(
            ctx->d_q, L.q_norm, ctx->d_batch_meta->blk_pos, total_blk_rows, ctx->w.local_q_heads,
            nullptr, nullptr, nullptr, 0u, stream);
        launch_dspark_qk_norm_rope(
            ctx->d_k_blk, L.k_norm, ctx->d_batch_meta->blk_pos, total_blk_rows, ctx->w.local_kv_heads,
            nullptr, nullptr, nullptr, 0u, stream);

        launch_dspark_gqa_causal_quant_batched(
            ctx->d_q, ctx->d_k_blk, ctx->d_v_blk,
            ctx->d_slot_k_slab, ctx->d_slot_v_slab,
            l, ctx->multi_kv_window,
            ctx->d_batch_meta->gqa_descs, ctx->d_batch_meta->row_to_req,
            ctx->d_batch_meta->blk_pos, total_blk_rows,
            ctx->w.local_q_heads, ctx->w.local_kv_heads,
            ctx->d_attn_q, ctx->d_attn_s, stream);

        if (!use_tp) {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_x, DSPARK_HIDDEN, 1u};
            launch_dspark_mxfp8_gemv(ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, total_blk_rows, ctx->q_dim, stream);
        } else {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            launch_dspark_mxfp8_gemv(ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, total_blk_rows, ctx->q_dim, stream);
            if (ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream) != 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream);
        }

        launch_dspark_rmsnorm_quant(ctx->d_x, L.post_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                    total_blk_rows, DSPARK_HIDDEN, stream);
        Mxfp8Seg mlp1[2] = {
            {L.w_gate, L.s_gate, ctx->d_gate, ctx->inter_dim, 0u},
            {L.w_up,   L.s_up,   ctx->d_up,   ctx->inter_dim, 0u}
        };
        launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, mlp1, 2u, total_blk_rows, DSPARK_HIDDEN, stream);
        launch_dspark_swiglu_quant(ctx->d_gate, ctx->d_up, ctx->d_mlp_q, ctx->d_mlp_s,
                                   total_blk_rows, ctx->inter_dim, stream);
        if (!use_tp) {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_x, DSPARK_HIDDEN, 1u};
            launch_dspark_mxfp8_gemv(ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, total_blk_rows, ctx->inter_dim, stream);
        } else {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            launch_dspark_mxfp8_gemv(ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, total_blk_rows, ctx->inter_dim, stream);
            if (ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream) != 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream);
        }
    }

    launch_dspark_rmsnorm_quant(ctx->d_x, ctx->w.final_norm, ctx->d_x_norm,
                                ctx->d_x_q, ctx->d_x_s, total_blk_rows, DSPARK_HIDDEN, stream);
    Mxfp8Seg lm_seg = {ctx->w.lm_head_w, ctx->w.lm_head_s, ctx->d_logits, ctx->local_vocab, 0u};
    launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, &lm_seg, 1u, total_blk_rows, DSPARK_HIDDEN, stream);
    launch_dspark_vocab_top256(
        ctx->d_logits, total_blk_rows, ctx->w.vocab_offset, ctx->local_vocab,
        ctx->d_st1_ids, ctx->d_st1_vals, ctx->d_st1_max, ctx->d_st1_sum,
        ctx->d_short_ids, ctx->d_short_vals, ctx->d_short_lse, stream);
    if (ctx->w.shortlist_merge_fn) {
        if (ctx->w.shortlist_merge_fn(ctx->w.shortlist_merge_user,
                                      ctx->d_short_ids, ctx->d_short_vals,
                                      ctx->d_short_lse, total_blk_rows, stream) != 0) {
            return KIMI_FAST_ERR_RDMA;
        }
    }
    if (ctx->w.conf_w) {
        launch_dspark_conf_base(ctx->d_x_norm, ctx->w.conf_w, ctx->w.conf_b,
                                ctx->d_base_conf, total_blk_rows, stream);
    }

    launch_dspark_build_spectree_gpu_batched(
        ctx->d_batch_meta->tree_params, num_reqs,
        ctx->d_short_ids, ctx->d_short_vals,
        ctx->w.markov_w1, ctx->w.markov_w2,
        ctx->w.conf_w, ctx->w.conf_w ? ctx->d_base_conf : nullptr,
        ctx->d_batch_out_trees, stream);

    if (cudaMemcpyAsync(ctx->h_batch_out_trees, ctx->d_batch_out_trees,
                        size_t(num_reqs) * sizeof(DSparkDraftTree),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }
    return KIMI_FAST_OK;
}

// Shared implementation for concatenated taps, 5-pointer taps, and pre-projected ctx_bf16.
static KimiFastStatus draft_step_impl(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* concat_taps,
    const __nv_bfloat16* const taps5[DSPARK_NUM_TAPS],
    uint32_t num_new_taps,
    uint32_t kv_len,
    uint32_t root_token,
    const DSparkDraftConfig* cfg_in,
    KimiStepState* out_step_state,
    DSparkDraftTree* out_draft_tree,
    DSparkStepTiming* out_timing,
    cudaStream_t stream,
    const __nv_bfloat16* preproj_ctx_bf16 = nullptr)
{
    using namespace kimi::dspark;
    if (!ctx || !out_draft_tree) return KIMI_FAST_ERR_INVALID_ARG;

    DSparkDraftConfig cfg = cfg_in ? *cfg_in : dspark_tree_default_config();
    uint32_t block = ctx->w.block_size;
    if (block < 1u || block > DSPARK_BLOCK_SIZE) return KIMI_FAST_ERR_INVALID_ARG;
    uint32_t B = std::min(std::max(cfg.budget_B, 1u), DSPARK_MAX_TREE_NODES);
    uint32_t W = std::min(std::max(cfg.width_W,  1u), DSPARK_TOPK_PER_PARENT);
    uint32_t D = std::min(std::max(cfg.depth_D,  1u), block);
    // Lever A4: Causal DSpark only queries steps 0..min(block, D, max(1, B-1))-1;
    // trimming unused trailing mask rows is 100% bit-identical (0 target diff)!
    uint32_t active_M = ctx->use_active_m
        ? std::min(block, std::min(D, (B > 1u ? (B - 1u) : 1u)))
        : block;
    bool use_conf = (cfg.use_confidence != 0u) && (ctx->w.conf_w != nullptr);
    bool do_time = (out_timing != nullptr) && ctx->events_ok;
    const bool sharded_unmerged = is_sharded_unmerged_vocab(ctx);
    const bool use_ttt = ctx->use_ttt && (ctx->w.markov_w2 != nullptr) && !sharded_unmerged;

    uint32_t ctx_pos0 = (kv_len >= num_new_taps) ? (kv_len - num_new_taps) : 0u;
    uint32_t max_chunk = std::max(1u, std::min(MAX_TAP_CHUNK, ctx->max_kv_len));

    GpuTreeBuildParams gp{};
    gp.root_token  = root_token;
    gp.root_kv_len = kv_len;
    gp.budget_B    = B;
    gp.width_W     = W;
    gp.depth_D     = D;
    gp.block_size  = active_M;
    gp.full_vocab  = ctx->w.full_vocab;
    gp.use_conf    = use_conf ? 1u : 0u;
    gp.ran_beam2   = 0u;
    gp.num_forks   = 0u;
    gp.adaptive    = cfg.adaptive ? 1u : 0u;

    // Require globally merged shortlists (shortlist_merge_fn != nullptr whenever local_vocab < full_vocab)
    // so both c0 and top1_d1_tok are 100% identical across all TP6 ranks!
    const bool want_gated_2pass = (ctx->use_gated_2pass && !sharded_unmerged && B >= 3u && D >= 2u && active_M >= 2u);
    const bool want_beam2       = (!want_gated_2pass && cfg.beam_passes >= 2u && B >= 6u && D >= 2u && W >= 2u && active_M >= 2u);
    const bool can_graph        = (ctx->use_step_graph && stream != nullptr && !do_time && !want_beam2 && !use_ttt &&
                                   ctx->d_gstate != nullptr && ctx->h_gstate != nullptr &&
                                   num_new_taps <= max_chunk &&
                                   (num_new_taps == 0u || taps5 != nullptr || preproj_ctx_bf16 != nullptr));

    DSparkDraftTree tree{};
    bool ran_graph = false;
    uint32_t p2_len_used = 0u;
    if (can_graph) {
        const bool dyn_preproj_taps = (preproj_ctx_bf16 != nullptr && num_new_taps <= MAX_BLK_ROWS);
        const uint32_t graph_cap_taps = dyn_preproj_taps ? MAX_BLK_ROWS : num_new_taps;

        DSparkGraphKey gkey{};
        gkey.active_M     = active_M;
        gkey.num_new_taps = graph_cap_taps;
        gkey.is_preproj   = (preproj_ctx_bf16 != nullptr) ? 1u : 0u;
        if (graph_cap_taps > 0u) {
            if (preproj_ctx_bf16 != nullptr) {
                gkey.tap_ptrs[0] = reinterpret_cast<uint64_t>(preproj_ctx_bf16);
            } else if (taps5) {
                for (uint32_t ti = 0u; ti < DSPARK_NUM_TAPS; ti++) {
                    gkey.tap_ptrs[ti] = reinterpret_cast<uint64_t>(taps5[ti]);
                }
            }
        }

        cudaGraphExec_t exec = nullptr;
        for (const auto& ge : ctx->step_graphs) {
            if (ge.key == gkey) { exec = ge.exec; break; }
        }
        if (!exec && ctx->step_graphs.size() < 32u) {
            cudaGraph_t g = nullptr;
            // Use Relaxed capture mode matching engine_decode.cu / engine_batch.cu (RDMA/comm_v5 safe!)
            cudaError_t berr = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
            if (berr == cudaSuccess) {
                KimiFastStatus rec_rc = record_dspark_1pass_graph_body(
                    ctx, taps5, preproj_ctx_bf16, graph_cap_taps, dyn_preproj_taps, active_M, stream);
                cudaError_t eerr = cudaStreamEndCapture(stream, &g);
                if (rec_rc == KIMI_FAST_OK && eerr == cudaSuccess && g != nullptr) {
                    cudaGraphExec_t new_exec = nullptr;
                    cudaError_t ierr = cudaGraphInstantiate(&new_exec, g, 0);
                    cudaGraphDestroy(g);
                    if (ierr == cudaSuccess && new_exec != nullptr) {
                        DSparkGraphEntry ent{};
                        ent.key  = gkey;
                        ent.exec = new_exec;
                        ctx->step_graphs.push_back(ent);
                        exec = new_exec;
                    } else {
                        ctx->use_step_graph = false;
                    }
                } else {
                    if (g) cudaGraphDestroy(g);
                    ctx->use_step_graph = false;
                }
            } else {
                // Stream may be non-capturable; fall back to eager path cleanly
                ctx->use_step_graph = false;
            }
        }

        if (exec != nullptr) {
            DSparkGraphState& gs = *ctx->h_gstate;
            std::memset(&gs, 0, sizeof(gs));
            gs.kv_len       = kv_len;
            gs.ctx_pos0     = ctx_pos0;
            gs.kv_min_pos   = ctx->kv_min_pos;
            gs.num_new_taps = num_new_taps;
            gs.blk_toks[0]  = root_token;
            gs.blk_pos[0]   = kv_len;
            for (uint32_t i = 1u; i < active_M; i++) {
                gs.blk_toks[i] = ctx->w.mask_token_id;
                gs.blk_pos[i]  = kv_len + i;
            }
            gs.tree_params = gp;

            cudaMemcpyAsync(ctx->d_gstate, ctx->h_gstate, sizeof(DSparkGraphState),
                            cudaMemcpyHostToDevice, stream);
            if (cudaGraphLaunch(exec, stream) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
            ctx->kv_committed = kv_len;
            tree = *ctx->h_out_tree;
            ran_graph = true;
        }
    }

    if (!ran_graph) {
    if (do_time) cudaEventRecord(ctx->ev[0], stream);

    // 1) Project new target taps -> fc -> hidden_norm -> MXFP8 ctx_q/ctx_s
    //    If num_new_taps > MAX_TAP_CHUNK (long prefill), process in chunks of MAX_TAP_CHUNK.
    if (num_new_taps > max_chunk) {
        // Chunked context KV ingestion (bounded by max_kv_len to avoid ring modulo races)
        uint32_t done = 0u;
        while (done < num_new_taps) {
            uint32_t chunk = std::min(num_new_taps - done, max_chunk);
            if (preproj_ctx_bf16 != nullptr) {
                launch_dspark_rmsnorm_quant(preproj_ctx_bf16 + uint64_t(done) * DSPARK_HIDDEN,
                                            ctx->w.hidden_norm, nullptr,
                                            ctx->d_ctx_q, ctx->d_ctx_s, chunk, DSPARK_HIDDEN, stream);
            } else {
                if (taps5) {
                    const __nv_bfloat16* p5[DSPARK_NUM_TAPS];
                    for (uint32_t t = 0; t < DSPARK_NUM_TAPS; t++) {
                        p5[t] = taps5[t] ? (taps5[t] + uint64_t(done) * DSPARK_HIDDEN) : nullptr;
                    }
                    launch_dspark_taps5_quant(p5[0], p5[1], p5[2], p5[3], p5[4],
                                              ctx->d_tap_q, ctx->d_tap_s, chunk, 0u, ctx->fc_in, stream);
                } else if (concat_taps) {
                    launch_dspark_act_quant(concat_taps + uint64_t(done) * ctx->fc_in,
                                            ctx->d_tap_q, ctx->d_tap_s, chunk, ctx->fc_in, stream);
                }
                KimiFastStatus fcrc = run_dspark_fc_project(ctx, chunk, stream);
                if (fcrc != KIMI_FAST_OK) return fcrc;
                launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                            ctx->d_ctx_q, ctx->d_ctx_s, chunk, DSPARK_HIDDEN, stream);
            }
            for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
                const auto& L = ctx->w.layers[l];
                Mxfp8Seg kv_segs[2] = {
                    {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                    {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
                };
                launch_dspark_mxfp8_gemv(ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, chunk, DSPARK_HIDDEN, stream);
                launch_dspark_qk_norm_rope(
                    ctx->d_k_ctx_tmp, L.k_norm, nullptr, chunk, ctx->w.local_kv_heads,
                    ctx->d_k_cache[l], ctx->d_v_ctx_tmp, ctx->d_v_cache[l],
                    ctx->max_kv_len, stream, ctx_pos0 + done);
            }
            done += chunk;
        }
        num_new_taps = 0u;  // Already ingested into KV cache!
    } else if (num_new_taps > 0u) {
        if (preproj_ctx_bf16 != nullptr) {
            launch_dspark_rmsnorm_quant(preproj_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                        ctx->d_ctx_q, ctx->d_ctx_s, num_new_taps, DSPARK_HIDDEN, stream);
        } else {
            if (taps5) {
                launch_dspark_taps5_quant(taps5[0], taps5[1], taps5[2], taps5[3], taps5[4],
                                          ctx->d_tap_q, ctx->d_tap_s, num_new_taps, 0u, ctx->fc_in, stream);
            } else if (concat_taps) {
                launch_dspark_act_quant(concat_taps, ctx->d_tap_q, ctx->d_tap_s,
                                        num_new_taps, ctx->fc_in, stream);
            }
            KimiFastStatus fcrc = run_dspark_fc_project(ctx, num_new_taps, stream);
            if (fcrc != KIMI_FAST_OK) return fcrc;
            launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                        ctx->d_ctx_q, ctx->d_ctx_s, num_new_taps, DSPARK_HIDDEN, stream);
        }
    }
    if (do_time) cudaEventRecord(ctx->ev[1], stream);

    // 2) Pass 1: 5-layer DSpark forward on [root_token, mask, ..., mask] (active_M rows)
    uint32_t blk_toks[DSPARK_BLOCK_SIZE];
    uint32_t blk_pos[DSPARK_BLOCK_SIZE];
    blk_toks[0] = root_token;
    blk_pos[0]  = kv_len;
    for (uint32_t i = 1; i < active_M; i++) {
        blk_toks[i] = ctx->w.mask_token_id;
        blk_pos[i]  = kv_len + i;
    }

    KimiFastStatus st = run_dspark_backbone(
        ctx, num_new_taps, ctx_pos0, kv_len,
        blk_toks, blk_pos, 1u, active_M, do_time, stream,
        0u, 0u, blk_toks, use_ttt);
    if (st != KIMI_FAST_OK) return st;
    ctx->kv_committed = kv_len;

    // 3) Single-CTA Zero-Sync GPU Best-First Parent-Conditioned SpecTree Builder!
    if (want_beam2) {
        // Evaluate root step-0 Markov query to pick top-2 depth-1 beam forks
        MarkovQuery q0{0u, root_token};
        st = eval_markov_queries(ctx, &q0, 1u, stream);
        if (st != KIMI_FAST_OK) return st;

        float cal0[DSPARK_TOPK_PER_PARENT];
        calibrate_probs(ctx->h_mk_probs, DSPARK_TOPK_PER_PARENT, ctx->h_mk_conf[0], use_conf, gp.adaptive != 0u, cal0);
        gp.root_conf = ctx->h_mk_conf[0];
        for (uint32_t k = 0u; k < DSPARK_TOPK_PER_PARENT; k++) {
            gp.seed_ids[k] = ctx->h_mk_ids[k];
            gp.seed_cal[k] = cal0[k];
        }

        uint32_t want_f = std::min(std::max(cfg.beam_forks, 2u), DSPARK_MAX_BEAM_FORKS);
        for (uint32_t k = 0u; k < want_f && k < DSPARK_TOPK_PER_PARENT; k++) {
            if (ctx->h_mk_ids[k] < ctx->w.full_vocab && cal0[k] >= 0.05f) {
                gp.beam_forks[gp.num_forks++] = ctx->h_mk_ids[k];
            }
        }
        if (gp.num_forks >= 2u) {
            uint32_t p2_toks[DSPARK_MAX_BEAM_FORKS * DSPARK_BLOCK_SIZE];
            uint32_t p2_pos[DSPARK_MAX_BEAM_FORKS * DSPARK_BLOCK_SIZE];
            for (uint32_t f = 0u; f < gp.num_forks; f++) {
                p2_toks[f * active_M + 0u] = root_token;
                p2_toks[f * active_M + 1u] = gp.beam_forks[f];
                p2_pos[f * active_M + 0u]  = kv_len;
                p2_pos[f * active_M + 1u]  = kv_len + 1u;
                for (uint32_t i = 2u; i < active_M; i++) {
                    p2_toks[f * active_M + i] = ctx->w.mask_token_id;
                    p2_pos[f * active_M + i]  = kv_len + i;
                }
            }
            if (do_time) cudaEventRecord(ctx->ev[5], stream);
            // Re-uses cached context KV (num_ctx = 0!) without mutating KV cache!
            st = run_dspark_backbone(
                ctx, 0u, kv_len, kv_len,
                p2_toks, p2_pos, gp.num_forks, active_M, false, stream,
                0u, 0u, p2_toks, use_ttt);
            if (st != KIMI_FAST_OK) return st;
            gp.ran_beam2 = 1u;
        }
    }

    launch_dspark_build_spectree_gpu(
        gp,
        ctx->d_short_ids, ctx->d_short_vals,
        ctx->w.markov_w1, ctx->w.markov_w2,
        ctx->w.conf_w, ctx->w.conf_w ? ctx->d_base_conf : nullptr,
        ctx->d_out_tree, stream);

    cudaMemcpyAsync(ctx->h_out_tree, ctx->d_out_tree, sizeof(DSparkDraftTree),
                    cudaMemcpyDeviceToHost, stream);
    if (do_time) cudaEventRecord(ctx->ev[6], stream);
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) return KIMI_FAST_ERR_CUDA;

    tree = *ctx->h_out_tree;
    }  // end if (!ran_graph)

    // 3b) Confidence-Gated 2-Pass Beam-Tree (KIMI_FAST_DSPARK_GATED_2PASS=1, KIMI_FAST_DSPARK_2PASS_C0=0.45):
    //     Only runs lightweight 1-fork Pass 2 (num_ctx=0, KV cache read-only, 0 KV rollback needed!)
    //     when Pass-1 depth-1 top-1 confidence c0 >= threshold; uncertain steps stop immediately after Pass 1!
    if (want_gated_2pass && tree.num_nodes >= 2u) {
        int top1_d1_idx = -1;
        float best_d1_prob = -1.0f;
        for (uint32_t i = 1u; i < tree.num_nodes; i++) {
            if (tree.parents[i] == 0 && tree.depths[i] == 1u) {
                if (top1_d1_idx < 0 || tree.draft_prob[i] > best_d1_prob ||
                    (tree.draft_prob[i] == best_d1_prob && tree.tokens[i] < tree.tokens[top1_d1_idx])) {
                    top1_d1_idx  = static_cast<int>(i);
                    best_d1_prob = tree.draft_prob[i];
                }
            }
        }
        const float c0 = (use_conf && std::isfinite(tree.step_conf[0]) && tree.step_conf[0] >= 0.0f)
                       ? tree.step_conf[0]
                       : std::max(0.0f, best_d1_prob);
        if (top1_d1_idx > 0 && c0 >= ctx->gated_2pass_c0 && tree.tokens[top1_d1_idx] < ctx->w.full_vocab) {
            const uint32_t top1_d1_tok = tree.tokens[top1_d1_idx];
            const uint32_t p2_len = std::min(active_M, std::min(D, B - 1u));
            if (p2_len >= 2u && active_M + p2_len <= MAX_BLK_ROWS) {
                uint32_t p2_toks[DSPARK_BLOCK_SIZE];
                uint32_t p2_pos[DSPARK_BLOCK_SIZE];
                uint32_t p2_prev_toks[DSPARK_BLOCK_SIZE];
                p2_toks[0] = root_token;
                p2_toks[1] = top1_d1_tok;
                p2_pos[0]  = kv_len;
                p2_pos[1]  = kv_len + 1u;
                p2_prev_toks[0] = top1_d1_tok;
                for (uint32_t i = 2u; i < p2_len; i++) {
                    p2_toks[i] = ctx->w.mask_token_id;
                    p2_pos[i]  = kv_len + i;
                    p2_prev_toks[i - 1u] = ctx->w.mask_token_id;
                }
                if (do_time && !ran_graph) cudaEventRecord(ctx->ev[5], stream);
                // Re-uses Pass-1's updated DSpark KV cache (num_ctx = 0 -> ZERO KV cache mutation!),
                // computes LM-head/Top-256/shortlist ONLY for depths 2..p2_len (p2_len - 1 rows!),
                // and writes them to branch-1 slots [active_M + 1 .. active_M + p2_len - 1] preserving Pass-1!
                KimiFastStatus st2 = run_dspark_backbone(
                    ctx, 0u, kv_len, kv_len,
                    p2_toks, p2_pos, 1u, p2_len, false, stream,
                    1u, active_M + 1u, p2_prev_toks, use_ttt);
                if (st2 != KIMI_FAST_OK) return st2;

                gp.ran_beam2     = 2u;
                gp.num_forks     = 1u;
                gp.beam_forks[0] = top1_d1_tok;
                p2_len_used      = p2_len;

                launch_dspark_build_spectree_gpu(
                    gp,
                    ctx->d_short_ids, ctx->d_short_vals,
                    ctx->w.markov_w1, ctx->w.markov_w2,
                    ctx->w.conf_w, ctx->w.conf_w ? ctx->d_base_conf : nullptr,
                    ctx->d_out_tree, stream);
                cudaMemcpyAsync(ctx->h_out_tree, ctx->d_out_tree, sizeof(DSparkDraftTree),
                                cudaMemcpyDeviceToHost, stream);
                if (do_time && !ran_graph) cudaEventRecord(ctx->ev[6], stream);
                if (cudaStreamSynchronize(stream) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
                tree = *ctx->h_out_tree;
            }
        }
    }

    if (do_time && !ran_graph) {
        float t_fc = 0.f, t_layers = 0.f, t_lm = 0.f, t_short = 0.f, t_rest = 0.f, t_tot = 0.f;
        cudaEventElapsedTime(&t_fc,     ctx->ev[0], ctx->ev[1]);
        cudaEventElapsedTime(&t_layers, ctx->ev[1], ctx->ev[2]);
        cudaEventElapsedTime(&t_lm,     ctx->ev[2], ctx->ev[3]);
        cudaEventElapsedTime(&t_short,  ctx->ev[3], ctx->ev[4]);
        cudaEventElapsedTime(&t_rest,   ctx->ev[4], ctx->ev[6]);
        cudaEventElapsedTime(&t_tot,    ctx->ev[0], ctx->ev[6]);
        out_timing->fc_us          = t_fc * 1000.0f;
        out_timing->layers_us      = t_layers * 1000.0f;
        out_timing->lm_head_us     = t_lm * 1000.0f;
        out_timing->shortlist_us   = t_short * 1000.0f;
        if (tree.beam_passes_used >= 2u) {
            float t_b2 = 0.f;
            cudaEventElapsedTime(&t_b2, ctx->ev[5], ctx->ev[6]);
            out_timing->beam_pass2_us  = t_b2 * 1000.0f;
            out_timing->markov_tree_us = std::max(0.0f, t_rest - t_b2) * 1000.0f;
        } else {
            out_timing->beam_pass2_us  = 0.0f;
            out_timing->markov_tree_us = t_rest * 1000.0f;
        }
        out_timing->total_us = t_tot * 1000.0f;
    }

    // Record deterministic TTT stash metadata & completion event for race-free side-stream update!
    if (use_ttt && ctx->ttt_ctx != nullptr && ctx->ttt_draft_done_ev != nullptr) {
        cudaEventRecord(ctx->ttt_draft_done_ev, stream);
        ctx->ttt_last_stream     = stream;
        ctx->ttt_stash_valid     = true;
        ctx->ttt_stash_root_tok  = root_token;
        ctx->ttt_stash_rows      = active_M;
        ctx->ttt_stash_p2_mode   = gp.ran_beam2;
        ctx->ttt_stash_p2_stride = active_M;
        ctx->ttt_stash_p2_rows   = (gp.ran_beam2 == 2u) ? p2_len_used : gp.num_forks;
        for (uint32_t f = 0u; f < DSPARK_MAX_BEAM_FORKS; f++) {
            ctx->ttt_stash_p2_forks[f] = gp.beam_forks[f];
        }
    }

    *out_draft_tree = tree;

    // 4) Populate KimiStepState directly for Kimi-K3.1-Pro Tree-KDA + Tree-MLA verify!
    if (out_step_state) {
        out_step_state->active_rows = tree.num_nodes;
        out_step_state->kv_len      = kv_len;
        out_step_state->dspark_branches = tree.beam_passes_used;
        out_step_state->flags |= (1u << 1);  // bit1: tree_mode
        if (cfg.verify_mode == DSPARK_VERIFY_GREEDY || cfg.temperature <= 0.0f) {
            out_step_state->flags |= 1u;     // bit0: greedy
        } else {
            out_step_state->flags &= ~1u;
        }
        for (uint32_t i = 0; i < DSPARK_MAX_TREE_NODES; i++) {
            if (i < tree.num_nodes) {
                out_step_state->tokens[i]        = tree.tokens[i];
                // Kimi-K3.1-Pro uses Gated NoPE MLA: positions[i] is physical KV slot index!
                out_step_state->positions[i]     = kv_len + i;
                out_step_state->tree_parent[i]   = tree.parents[i];
                out_step_state->ancestor_mask[i] = tree.ancestor_mask[i];
            } else {
                out_step_state->tokens[i]        = 0u;
                out_step_state->positions[i]     = kv_len;
                out_step_state->tree_parent[i]   = -1;
                out_step_state->ancestor_mask[i] = 1u;
            }
        }
    }

    return KIMI_FAST_OK;
}

// ============================================================================
// Public C API Definitions
// ============================================================================
extern "C" {

DSparkDraftConfig dspark_tree_default_config(void) {
    DSparkDraftConfig c{};
    c.budget_B       = 12u;
    c.width_W        = 4u;
    c.depth_D        = 7u;
    c.beam_passes    = 1u;
    c.beam_forks     = 2u;
    c.use_confidence = 1u;
    c.verify_mode    = DSPARK_VERIFY_GREEDY;
    c.temperature    = 0.0f;
    c.top_p          = 1.0f;
    c.top_k          = 0u;
    c.gumbel_tau     = 0.55f;
    c.seed           = 42ull;
    c.step_pos       = 0ull;
    c.adaptive       = kimi::dspark::get_spec_adaptive_flag();
    return c;
}

KimiFastStatus dspark_tree_init(
    const DSparkWeightsRef* weights, uint32_t max_kv_len, DSparkTreeCtx** out_ctx)
{
    using namespace kimi::dspark;
    if (!weights || !out_ctx) return KIMI_FAST_ERR_INVALID_ARG;
    *out_ctx = nullptr;

    auto* ctx = new (std::nothrow) DSparkTreeCtx();
    if (!ctx) return KIMI_FAST_ERR_OOM;

    ctx->w = *weights;
    if (ctx->w.local_q_heads == 0u)  ctx->w.local_q_heads  = DSPARK_Q_HEADS;
    if (ctx->w.local_kv_heads == 0u) ctx->w.local_kv_heads = DSPARK_KV_HEADS;
    if (ctx->w.local_q_heads < ctx->w.local_kv_heads ||
        (ctx->w.local_q_heads % ctx->w.local_kv_heads) != 0u) {
        delete ctx;
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (ctx->w.local_inter == 0u)    ctx->w.local_inter    = DSPARK_INTERMEDIATE;
    if (ctx->w.local_fc_in == 0u)    ctx->w.local_fc_in    = DSPARK_TAP_CONCAT;
    if (ctx->w.local_vocab == 0u)    ctx->w.local_vocab    = DSPARK_VOCAB;
    if (ctx->w.full_vocab == 0u)     ctx->w.full_vocab     = DSPARK_VOCAB;
    if (ctx->w.block_size == 0u)     ctx->w.block_size     = DSPARK_BLOCK_SIZE;
    if (ctx->w.block_size < 1u || ctx->w.block_size > DSPARK_BLOCK_SIZE) {
        delete ctx;
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (ctx->w.mask_token_id == 0u)  ctx->w.mask_token_id  = DSPARK_MASK_TOKEN;

    ctx->max_kv_len  = max_kv_len ? max_kv_len : DSPARK_SLIDING_WINDOW;
    ctx->q_dim       = ctx->w.local_q_heads * DSPARK_HEAD_DIM;
    ctx->kv_dim      = ctx->w.local_kv_heads * DSPARK_HEAD_DIM;
    ctx->inter_dim   = ctx->w.local_inter;
    ctx->fc_in       = ctx->w.local_fc_in;
    ctx->local_vocab = ctx->w.local_vocab;

    auto dalloc = [](auto*& ptr, size_t count) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(*ptr)) == cudaSuccess;
    };
    auto halloc = [](auto*& ptr, size_t count) -> bool {
        return cudaMallocHost(reinterpret_cast<void**>(&ptr), count * sizeof(*ptr)) == cudaSuccess;
    };

    bool ok = true;
    size_t kv_elems = size_t(ctx->max_kv_len) * ctx->kv_dim;
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
        ok = ok && dalloc(ctx->d_k_cache[l], kv_elems) && dalloc(ctx->d_v_cache[l], kv_elems);
    }
    ok = ok && dalloc(ctx->d_tap_q, size_t(MAX_TAP_CHUNK) * ctx->fc_in);
    ok = ok && dalloc(ctx->d_tap_s, size_t(MAX_TAP_CHUNK) * (ctx->fc_in >> 5u));
    ok = ok && dalloc(ctx->d_ctx_bf16, size_t(MAX_TAP_CHUNK) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_ctx_q, size_t(MAX_TAP_CHUNK) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_ctx_s, size_t(MAX_TAP_CHUNK) * (DSPARK_HIDDEN >> 5u));
    ok = ok && dalloc(ctx->d_k_ctx_tmp, size_t(MAX_TAP_CHUNK) * ctx->kv_dim);
    ok = ok && dalloc(ctx->d_v_ctx_tmp, size_t(MAX_TAP_CHUNK) * ctx->kv_dim);
    ok = ok && dalloc(ctx->d_ctx_pos, MAX_TAP_CHUNK);

    ok = ok && dalloc(ctx->d_x, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_x_norm, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_x_q, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_x_s, size_t(MAX_BLK_ROWS) * (DSPARK_HIDDEN >> 5u));
    ok = ok && dalloc(ctx->d_q, size_t(MAX_BLK_ROWS) * ctx->q_dim);
    ok = ok && dalloc(ctx->d_k_blk, size_t(MAX_BLK_ROWS) * ctx->kv_dim);
    ok = ok && dalloc(ctx->d_v_blk, size_t(MAX_BLK_ROWS) * ctx->kv_dim);
    ok = ok && dalloc(ctx->d_attn_q, size_t(MAX_BLK_ROWS) * ctx->q_dim);
    ok = ok && dalloc(ctx->d_attn_s, size_t(MAX_BLK_ROWS) * (ctx->q_dim >> 5u));
    ok = ok && dalloc(ctx->d_gate, size_t(MAX_BLK_ROWS) * ctx->inter_dim);
    ok = ok && dalloc(ctx->d_up, size_t(MAX_BLK_ROWS) * ctx->inter_dim);
    ok = ok && dalloc(ctx->d_mlp_q, size_t(MAX_BLK_ROWS) * ctx->inter_dim);
    ok = ok && dalloc(ctx->d_mlp_s, size_t(MAX_BLK_ROWS) * (ctx->inter_dim >> 5u));
    ok = ok && dalloc(ctx->d_tp_tmp, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_blk_toks, MAX_BLK_ROWS);
    ok = ok && dalloc(ctx->d_blk_pos, MAX_BLK_ROWS);

    ok = ok && dalloc(ctx->d_logits, size_t(MAX_BLK_ROWS) * ctx->local_vocab);
    ok = ok && dalloc(ctx->d_st1_ids, size_t(MAX_BLK_ROWS) * 64u * 16u);
    ok = ok && dalloc(ctx->d_st1_vals, size_t(MAX_BLK_ROWS) * 64u * 16u);
    ok = ok && dalloc(ctx->d_st1_max, size_t(MAX_BLK_ROWS) * 64u);
    ok = ok && dalloc(ctx->d_st1_sum, size_t(MAX_BLK_ROWS) * 64u);
    ok = ok && dalloc(ctx->d_short_ids, size_t(MAX_BLK_ROWS) * DSPARK_SHORTLIST_K);
    ok = ok && dalloc(ctx->d_short_vals, size_t(MAX_BLK_ROWS) * DSPARK_SHORTLIST_K);
    ok = ok && dalloc(ctx->d_short_lse, MAX_BLK_ROWS);
    ok = ok && dalloc(ctx->d_base_conf, MAX_BLK_ROWS);

    ok = ok && dalloc(ctx->d_mk_q, MAX_MK_QUERIES);
    ok = ok && dalloc(ctx->d_mk_ids, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && dalloc(ctx->d_mk_logits, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && dalloc(ctx->d_mk_probs, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && dalloc(ctx->d_mk_conf, MAX_MK_QUERIES);
    ok = ok && dalloc(ctx->d_out_tree, 1u);
    ok = ok && dalloc(ctx->d_gstate, 1u);

    ok = ok && halloc(ctx->h_blk_toks, MAX_BLK_ROWS);
    ok = ok && halloc(ctx->h_blk_pos, MAX_BLK_ROWS);
    ok = ok && halloc(ctx->h_ctx_pos, MAX_TAP_CHUNK);
    ok = ok && halloc(ctx->h_mk_q, MAX_MK_QUERIES);
    ok = ok && halloc(ctx->h_mk_ids, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && halloc(ctx->h_mk_logits, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && halloc(ctx->h_mk_probs, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && halloc(ctx->h_mk_conf, MAX_MK_QUERIES);
    ok = ok && halloc(ctx->h_out_tree, 1u);
    ok = ok && halloc(ctx->h_gstate, 1u);
    const bool sharded_unmerged = is_sharded_unmerged_vocab(ctx);
    ctx->use_active_m    = read_dspark_active_m_env();
    ctx->use_step_graph  = read_dspark_graph_env();
    ctx->use_batch_graph = read_batch_dspark_graph_env();
    ctx->use_gated_2pass = read_dspark_gated_2pass_env() && !sharded_unmerged;
    ctx->gated_2pass_c0  = read_dspark_2pass_c0_env();
    ctx->use_ttt         = read_dspark_ttt_env() && !sharded_unmerged;

    if (ok) {
        ok = (cudaMemset(ctx->d_tp_tmp, 0, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN * sizeof(__nv_bfloat16)) == cudaSuccess);
    }
    if (ok) {
        ctx->events_ok = true;
        for (int i = 0; i < 7; i++) {
            if (cudaEventCreate(&ctx->ev[i]) != cudaSuccess) {
                ctx->events_ok = false;
                break;
            }
        }
    }
    if (!ok) {
        ctx->release();
        delete ctx;
        return KIMI_FAST_ERR_OOM;
    }
    *out_ctx = ctx;
    return KIMI_FAST_OK;
}

void dspark_tree_reset(DSparkTreeCtx* ctx) {
    if (!ctx) return;
    ctx->kv_committed = 0u;
    ctx->kv_min_pos   = 0u;
    ctx->ttt_stash_valid = false;
    if (ctx->ttt_ctx) {
        if (ctx->ttt_stash_read_pending && ctx->ttt_stash_read_ev) {
            cudaEventSynchronize(ctx->ttt_stash_read_ev);
            ctx->ttt_stash_read_pending = false;
        }
        dspark_online_ttt_reset(ctx->ttt_ctx, nullptr);
        dspark_online_ttt_sync(ctx->ttt_ctx);
    }
}

void dspark_tree_set_kv_min_pos(DSparkTreeCtx* ctx, uint32_t min_pos) {
    if (!ctx) return;
    ctx->kv_min_pos = min_pos;
}

void dspark_tree_free(DSparkTreeCtx* ctx) {
    if (!ctx) return;
    ctx->release();
    delete ctx;
}

KimiFastStatus dspark_tree_draft_step(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* target_taps_concat,
    uint32_t num_new_taps,
    uint32_t kv_len,
    uint32_t root_token,
    const DSparkDraftConfig* cfg,
    KimiStepState* out_step_state,
    DSparkDraftTree* out_draft_tree,
    DSparkStepTiming* out_timing,
    cudaStream_t stream)
{
    return draft_step_impl(ctx, target_taps_concat, nullptr, num_new_taps, kv_len,
                           root_token, cfg, out_step_state, out_draft_tree, out_timing, stream);
}

KimiFastStatus dspark_tree_draft_step_5ptrs(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* const target_taps[DSPARK_NUM_TAPS],
    uint32_t num_new_taps,
    uint32_t kv_len,
    uint32_t root_token,
    const DSparkDraftConfig* cfg,
    KimiStepState* out_step_state,
    DSparkDraftTree* out_draft_tree,
    DSparkStepTiming* out_timing,
    cudaStream_t stream)
{
    return draft_step_impl(ctx, nullptr, target_taps, num_new_taps, kv_len,
                           root_token, cfg, out_step_state, out_draft_tree, out_timing, stream);
}

void dspark_tree_quant_single_tap_state(
    const __nv_bfloat16* tap_bf16,
    uint8_t* out_q,
    uint8_t* out_s,
    const KimiStepState* d_state,
    uint32_t max_m,
    cudaStream_t stream)
{
    if (!tap_bf16 || !out_q || !out_s || max_m == 0u) return;
    kimi::dspark::launch_dspark_act_quant_state(
        tap_bf16, out_q, out_s, d_state, max_m, DSPARK_HIDDEN, stream);
}

void dspark_tree_fc_kslice_state(
    const uint8_t* xq,
    const uint8_t* xs,
    const uint8_t* w_fc_slice,
    const uint8_t* s_fc_slice,
    float* acc_f32,
    __nv_bfloat16* out_bf16,
    const KimiStepState* d_state,
    uint32_t max_m,
    uint32_t N_rows,
    uint32_t tap_idx,
    cudaStream_t stream)
{
    if (!xq || !xs || !w_fc_slice || !s_fc_slice || !acc_f32 ||
        max_m == 0u || N_rows == 0u || tap_idx >= DSPARK_NUM_TAPS) {
        return;
    }
    const uint32_t mode = (tap_idx == 0u) ? 0u : ((tap_idx + 1u == DSPARK_NUM_TAPS) ? 2u : 1u);
    if (mode == 2u && !out_bf16) return;
    kimi::dspark::launch_dspark_mxfp8_gemv_kslice(
        xq, xs, w_fc_slice, s_fc_slice, acc_f32, out_bf16,
        d_state, max_m, N_rows,
        DSPARK_HIDDEN, DSPARK_TAP_CONCAT, tap_idx * DSPARK_HIDDEN, mode, stream);
}

KimiFastStatus dspark_tree_ingest_ctx_bf16(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* ctx_bf16,
    uint32_t num_taps,
    uint32_t start_pos,
    cudaStream_t stream)
{
    using namespace kimi::dspark;
    if (!ctx) return KIMI_FAST_ERR_INVALID_ARG;
    if (num_taps == 0u) return KIMI_FAST_OK;
    if (!ctx_bf16) return KIMI_FAST_ERR_INVALID_ARG;

    uint32_t max_chunk = std::max(1u, std::min(MAX_TAP_CHUNK, ctx->max_kv_len));
    uint32_t done = 0u;
    while (done < num_taps) {
        uint32_t chunk = std::min(num_taps - done, max_chunk);
        launch_dspark_rmsnorm_quant(ctx_bf16 + uint64_t(done) * DSPARK_HIDDEN,
                                    ctx->w.hidden_norm, nullptr,
                                    ctx->d_ctx_q, ctx->d_ctx_s, chunk, DSPARK_HIDDEN, stream);
        for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; l++) {
            const auto& L = ctx->w.layers[l];
            Mxfp8Seg kv_segs[2] = {
                {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
            };
            launch_dspark_mxfp8_gemv(ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, chunk, DSPARK_HIDDEN, stream);
            launch_dspark_qk_norm_rope(
                ctx->d_k_ctx_tmp, L.k_norm, nullptr, chunk, ctx->w.local_kv_heads,
                ctx->d_k_cache[l], ctx->d_v_ctx_tmp, ctx->d_v_cache[l],
                ctx->max_kv_len, stream, start_pos + done);
        }
        done += chunk;
    }
    ctx->kv_committed = start_pos + num_taps;
    return KIMI_FAST_OK;
}

KimiFastStatus dspark_tree_draft_step_ctx_bf16(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* ctx_bf16,
    uint32_t num_new_taps,
    uint32_t kv_len,
    uint32_t root_token,
    const DSparkDraftConfig* cfg,
    KimiStepState* out_step_state,
    DSparkDraftTree* out_draft_tree,
    DSparkStepTiming* out_timing,
    cudaStream_t stream)
{
    return draft_step_impl(ctx, nullptr, nullptr, num_new_taps, kv_len,
                           root_token, cfg, out_step_state, out_draft_tree, out_timing, stream, ctx_bf16);
}

void dspark_tree_ttt_update_async(
    DSparkTreeCtx* ctx,
    const uint32_t* accepted_tokens,
    uint32_t n_accepted,
    cudaStream_t side_stream)
{
    if (!ctx || !ctx->use_ttt || is_sharded_unmerged_vocab(ctx) || !ctx->ttt_ctx || !ctx->ttt_stash_valid ||
        !accepted_tokens || n_accepted == 0u || !ctx->w.markov_w2) {
        return;
    }

    uint32_t N = std::min(n_accepted, std::min(ctx->ttt_stash_rows, uint32_t(SPEC_BOOST_TTT_MAX_BATCH)));
    if (N == 0u) return;

    cudaStream_t upd_stream = side_stream ? side_stream : ctx->ttt_last_stream;
    if (ctx->ttt_draft_done_ev) {
        cudaStreamWaitEvent(upd_stream, ctx->ttt_draft_done_ev, 0);
    }

    const __nv_bfloat16* src_h    = ctx->d_ttt_stash_h;
    const uint32_t*      src_ids  = ctx->d_ttt_stash_ids;
    const float*         src_vals = ctx->d_ttt_stash_vals;

    if (ctx->ttt_stash_p2_mode == 2u) {
        // Confidence-Gated 2-Pass: row 0 is Pass-1 root; if accepted_tokens[0] followed the Pass-2 fork,
        // depths 2..N came from Pass-2 branch-1 slots [p2_stride + 1 .. p2_stride + N - 1].
        if (N >= 2u && accepted_tokens[0] == ctx->ttt_stash_p2_forks[0] && ctx->ttt_stash_p2_rows >= 2u) {
            N = std::min(N, ctx->ttt_stash_p2_rows);
            const uint32_t p2_off = ctx->ttt_stash_p2_stride + 1u;
            const uint32_t n_tail = N - 1u;
            cudaMemcpyAsync(ctx->d_ttt_pack_h, ctx->d_ttt_stash_h,
                            DSPARK_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, upd_stream);
            cudaMemcpyAsync(ctx->d_ttt_pack_h + DSPARK_HIDDEN,
                            ctx->d_ttt_stash_h + uint64_t(p2_off) * DSPARK_HIDDEN,
                            size_t(n_tail) * DSPARK_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, upd_stream);
            cudaMemcpyAsync(ctx->d_ttt_pack_ids, ctx->d_ttt_stash_ids,
                            DSPARK_SHORTLIST_K * sizeof(uint32_t), cudaMemcpyDeviceToDevice, upd_stream);
            cudaMemcpyAsync(ctx->d_ttt_pack_ids + DSPARK_SHORTLIST_K,
                            ctx->d_ttt_stash_ids + uint64_t(p2_off) * DSPARK_SHORTLIST_K,
                            size_t(n_tail) * DSPARK_SHORTLIST_K * sizeof(uint32_t), cudaMemcpyDeviceToDevice, upd_stream);
            cudaMemcpyAsync(ctx->d_ttt_pack_vals, ctx->d_ttt_stash_vals,
                            DSPARK_SHORTLIST_K * sizeof(float), cudaMemcpyDeviceToDevice, upd_stream);
            cudaMemcpyAsync(ctx->d_ttt_pack_vals + DSPARK_SHORTLIST_K,
                            ctx->d_ttt_stash_vals + uint64_t(p2_off) * DSPARK_SHORTLIST_K,
                            size_t(n_tail) * DSPARK_SHORTLIST_K * sizeof(float), cudaMemcpyDeviceToDevice, upd_stream);
            src_h    = ctx->d_ttt_pack_h;
            src_ids  = ctx->d_ttt_pack_ids;
            src_vals = ctx->d_ttt_pack_vals;
        }
    } else if (ctx->ttt_stash_p2_mode == 1u) {
        // Unconditional 2-fork beam2: find matching fork; fallback to depth-1 row 0 if neither matched.
        int matched_f = -1;
        uint32_t nf = std::min(ctx->ttt_stash_p2_rows, uint32_t(DSPARK_MAX_BEAM_FORKS));
        for (uint32_t f = 0u; f < nf; f++) {
            if (accepted_tokens[0] == ctx->ttt_stash_p2_forks[f]) {
                matched_f = static_cast<int>(f);
                break;
            }
        }
        if (matched_f >= 0) {
            uint32_t row_off = uint32_t(matched_f) * ctx->ttt_stash_p2_stride;
            src_h    = ctx->d_ttt_stash_h    + uint64_t(row_off) * DSPARK_HIDDEN;
            src_ids  = ctx->d_ttt_stash_ids  + uint64_t(row_off) * DSPARK_SHORTLIST_K;
            src_vals = ctx->d_ttt_stash_vals + uint64_t(row_off) * DSPARK_SHORTLIST_K;
        } else {
            N = 1u;
        }
    }

    uint32_t prev_toks[SPEC_BOOST_TTT_MAX_BATCH];
    prev_toks[0] = ctx->ttt_stash_root_tok;
    for (uint32_t k = 1u; k < N; k++) {
        prev_toks[k] = accepted_tokens[k - 1u];
    }

    (void)dspark_online_ttt_update_async(
        ctx->ttt_ctx, src_h, ctx->w.markov_w2, src_ids, src_vals,
        prev_toks, accepted_tokens, N, upd_stream);

    if (ctx->ttt_stash_read_ev) {
        cudaEventRecord(ctx->ttt_stash_read_ev, upd_stream);
        ctx->ttt_stash_read_pending = true;
    }
    ctx->ttt_stash_valid = false;
}

KimiFastStatus dspark_tree_init_multi_slots(
    DSparkTreeCtx* ctx, uint32_t num_slots, uint32_t slot_kv_window)
{
    using namespace kimi::dspark;
    if (!ctx || num_slots == 0u || num_slots > DSPARK_MULTI_MAX_SLOTS ||
        slot_kv_window < 64u || slot_kv_window > DSPARK_SLIDING_WINDOW) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (ctx->d_slot_k_slab != nullptr &&
        ctx->multi_num_slots >= num_slots &&
        ctx->multi_kv_window >= slot_kv_window) {
        return KIMI_FAST_OK;
    }
    ctx->release_batch_graphs();
    if (ctx->d_slot_k_slab)     { cudaFree(ctx->d_slot_k_slab);         ctx->d_slot_k_slab     = nullptr; }
    if (ctx->d_slot_v_slab)     { cudaFree(ctx->d_slot_v_slab);         ctx->d_slot_v_slab     = nullptr; }
    if (ctx->d_batch_meta)      { cudaFree(ctx->d_batch_meta);          ctx->d_batch_meta      = nullptr; }
    if (ctx->d_batch_out_trees) { cudaFree(ctx->d_batch_out_trees);     ctx->d_batch_out_trees = nullptr; }
    if (ctx->h_batch_meta)      { cudaFreeHost(ctx->h_batch_meta);      ctx->h_batch_meta      = nullptr; }
    if (ctx->h_batch_out_trees) { cudaFreeHost(ctx->h_batch_out_trees); ctx->h_batch_out_trees = nullptr; }
    ctx->multi_num_slots = 0u;
    ctx->multi_kv_window = 0u;

    const size_t slab_elems = size_t(num_slots) * DSPARK_NUM_LAYERS * size_t(slot_kv_window) * size_t(ctx->kv_dim);
    bool ok =
        (cudaMalloc(reinterpret_cast<void**>(&ctx->d_slot_k_slab), slab_elems * sizeof(__nv_bfloat16)) == cudaSuccess) &&
        (cudaMalloc(reinterpret_cast<void**>(&ctx->d_slot_v_slab), slab_elems * sizeof(__nv_bfloat16)) == cudaSuccess) &&
        (cudaMalloc(reinterpret_cast<void**>(&ctx->d_batch_meta), sizeof(DSparkBatchMeta)) == cudaSuccess) &&
        (cudaMalloc(reinterpret_cast<void**>(&ctx->d_batch_out_trees), size_t(num_slots) * sizeof(DSparkDraftTree)) == cudaSuccess) &&
        (cudaMallocHost(reinterpret_cast<void**>(&ctx->h_batch_meta), sizeof(DSparkBatchMeta)) == cudaSuccess) &&
        (cudaMallocHost(reinterpret_cast<void**>(&ctx->h_batch_out_trees), size_t(num_slots) * sizeof(DSparkDraftTree)) == cudaSuccess);
    if (!ok) {
        if (ctx->d_slot_k_slab)     { cudaFree(ctx->d_slot_k_slab);         ctx->d_slot_k_slab     = nullptr; }
        if (ctx->d_slot_v_slab)     { cudaFree(ctx->d_slot_v_slab);         ctx->d_slot_v_slab     = nullptr; }
        if (ctx->d_batch_meta)      { cudaFree(ctx->d_batch_meta);          ctx->d_batch_meta      = nullptr; }
        if (ctx->d_batch_out_trees) { cudaFree(ctx->d_batch_out_trees);     ctx->d_batch_out_trees = nullptr; }
        if (ctx->h_batch_meta)      { cudaFreeHost(ctx->h_batch_meta);      ctx->h_batch_meta      = nullptr; }
        if (ctx->h_batch_out_trees) { cudaFreeHost(ctx->h_batch_out_trees); ctx->h_batch_out_trees = nullptr; }
        return KIMI_FAST_ERR_OOM;
    }
    ctx->multi_num_slots = num_slots;
    ctx->multi_kv_window = slot_kv_window;
    for (uint32_t s = 0u; s < DSPARK_MULTI_MAX_SLOTS; s++) {
        ctx->multi_slot_kv_min[s]    = 0u;
        ctx->multi_slot_valid_end[s] = 0u;
    }
    return KIMI_FAST_OK;
}

void dspark_tree_reset_slot(DSparkTreeCtx* ctx, uint32_t slot_id, uint32_t kv_min_pos) {
    if (!ctx || slot_id >= DSPARK_MULTI_MAX_SLOTS) return;
    ctx->multi_slot_kv_min[slot_id]    = kv_min_pos;
    ctx->multi_slot_valid_end[slot_id] = kv_min_pos;
}

void dspark_tree_get_batch_graph_stats(
    const DSparkTreeCtx* ctx,
    uint64_t* out_captures,
    uint64_t* out_replays,
    uint32_t* out_cached)
{
    if (out_captures) *out_captures = ctx ? ctx->batch_graph_captures : 0ull;
    if (out_replays)  *out_replays  = ctx ? ctx->batch_graph_replays  : 0ull;
    if (out_cached)   *out_cached   = ctx ? ctx->num_batch_graphs     : 0u;
}

KimiFastStatus dspark_tree_build_batched_1pass(
    DSparkTreeCtx* ctx,
    const DSparkBatchSeqReq* reqs,
    uint32_t num_reqs,
    uint32_t use_confidence,
    uint32_t adaptive,
    DSparkDraftTree* out_trees,
    cudaStream_t stream)
{
    using namespace kimi::dspark;
    if (!ctx || !reqs || !out_trees || num_reqs == 0u || num_reqs > ctx->multi_num_slots ||
        !ctx->d_slot_k_slab || !ctx->d_slot_v_slab || !ctx->d_batch_meta || !ctx->h_batch_meta) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    BatchDSparkGraphState& hm = *ctx->h_batch_meta;
    std::memset(&hm, 0, sizeof(hm));

    uint32_t total_blk_rows = 0u;
    uint32_t total_tap_rows = 0u;
    uint32_t used_slot_mask = 0u;
    uint32_t new_valid_end[DSPARK_MULTI_MAX_SLOTS] = {};
    const bool use_conf = (use_confidence != 0u) && (ctx->w.conf_w != nullptr);

    for (uint32_t q = 0u; q < num_reqs; q++) {
        const auto& r = reqs[q];
        if (r.slot_id >= ctx->multi_num_slots || r.draft_len == 0u ||
            r.draft_len > ctx->w.block_size || total_blk_rows + r.draft_len > MAX_BLK_ROWS ||
            r.n_pending_taps > DSPARK_MULTI_MAX_TAPS_PER_SLOT ||
            total_tap_rows + r.n_pending_taps > DSPARK_BATCH_MAX_TAPS ||
            (used_slot_mask & (1u << r.slot_id)) != 0u) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        used_slot_mask |= (1u << r.slot_id);
        const uint32_t eff_kv_min = std::max(r.kv_min_pos, ctx->multi_slot_kv_min[r.slot_id]);
        const uint32_t cur_valid  = std::max(ctx->multi_slot_valid_end[r.slot_id], eff_kv_min);
        if (r.n_pending_taps > 0u) {
            if (r.tap_start_pos > cur_valid) {
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            new_valid_end[q] = std::max(cur_valid, r.tap_start_pos + r.n_pending_taps);
        } else {
            new_valid_end[q] = cur_valid;
        }
        if (r.anchor_pos > new_valid_end[q]) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        for (uint32_t k = 0u; k < r.n_pending_taps; k++) {
            auto& tr = hm.tap_rows[total_tap_rows++];
            for (uint32_t ti = 0u; ti < DSPARK_NUM_TAPS; ti++) {
                tr.p[ti] = r.d_taps[ti] ? (r.d_taps[ti] + uint64_t(k) * DSPARK_HIDDEN) : nullptr;
            }
            tr.slot_id = r.slot_id;
            tr.abs_pos = r.tap_start_pos + k;
        }

        const uint32_t r0 = total_blk_rows;
        hm.gqa_descs[q].slot_id    = r.slot_id;
        hm.gqa_descs[q].row_start  = r0;
        hm.gqa_descs[q].row_count  = r.draft_len;
        hm.gqa_descs[q].ctx_kv_len = r.anchor_pos;
        hm.gqa_descs[q].ctx_kv_min = eff_kv_min;

        hm.blk_toks[r0]   = r.anchor_token;
        hm.blk_pos[r0]    = r.anchor_pos;
        hm.row_to_req[r0] = q;
        for (uint32_t i = 1u; i < r.draft_len; i++) {
            hm.blk_toks[r0 + i]   = ctx->w.mask_token_id;
            hm.blk_pos[r0 + i]    = r.anchor_pos + i;
            hm.row_to_req[r0 + i] = q;
        }
        total_blk_rows += r.draft_len;

        uint32_t B_q = std::min(std::max(r.tree_budget, 1u), DSPARK_MAX_TREE_NODES);
        uint32_t W_q = std::min(std::max(r.width_W, 1u), DSPARK_TOPK_PER_PARENT);
        uint32_t D_q = std::min(std::max(r.max_depth, 1u), r.draft_len);
        auto& gp = hm.tree_params[q];
        gp.root_token           = r.anchor_token;
        gp.root_kv_len          = r.anchor_pos;
        gp.budget_B             = B_q;
        gp.width_W              = W_q;
        gp.depth_D              = D_q;
        gp.block_size           = r.draft_len;
        gp.full_vocab           = ctx->w.full_vocab;
        gp.use_conf             = use_conf ? 1u : 0u;
        gp.ran_beam2            = 0u;
        gp.num_forks            = 0u;
        gp.adaptive             = adaptive ? 1u : 0u;
        gp.shortlist_row_offset = r0;
    }

    hm.total_tap_rows = total_tap_rows;
    hm.total_blk_rows = total_blk_rows;
    hm.num_reqs       = num_reqs;

    // Optional CUDA Graph path (KIMI_FAST_BATCH_DSPARK_GRAPH=1, default 0: eager).
    // Distributed callbacks must explicitly opt in via callbacks_graph_safe=1, and capture/instantiate
    // failures fail closed when distributed callbacks are active so ranks never diverge on FC wire shapes.
    const bool has_dist_cb =
        (ctx->w.allreduce_fn != nullptr) ||
        (ctx->w.shortlist_merge_fn != nullptr) ||
        (ctx->w.fc_allgather_fn != nullptr);
    const bool can_batch_graph =
        ctx->use_batch_graph &&
        stream != nullptr &&
        !ctx->use_ttt &&
        (!has_dist_cb || ctx->w.callbacks_graph_safe != 0u) &&
        total_blk_rows > 0u &&
        total_blk_rows <= MAX_BATCH_DSPARK_ROWS &&
        total_tap_rows <= MAX_BATCH_DSPARK_ROWS &&
        ctx->d_batch_out_trees != nullptr &&
        ctx->h_batch_out_trees != nullptr;

    if (can_batch_graph) {
        uint32_t tap_bucket = 0u;
        if (total_tap_rows > 0u) {
            if (is_sharded_fc_active(ctx, MAX_BATCH_DSPARK_ROWS)) {
                tap_bucket = (total_tap_rows <= 8u) ? 8u : MAX_BATCH_DSPARK_ROWS;
            } else {
                tap_bucket = MAX_BATCH_DSPARK_ROWS;
            }
        }

        DSparkBatchGraphKey gkey{};
        gkey.total_blk_rows  = total_blk_rows;
        gkey.num_reqs        = num_reqs;
        gkey.tap_bucket      = tap_bucket;
        gkey.multi_kv_window = ctx->multi_kv_window;
        gkey.fc_sharded      = (tap_bucket > 0u && is_sharded_fc_active(ctx, tap_bucket)) ? 1u : 0u;

        cudaGraphExec_t exec = nullptr;
        bool cache_hit = false;
        for (uint32_t i = 0u; i < ctx->num_batch_graphs; i++) {
            auto& ge = ctx->batch_graphs[i];
            if (ge.key == gkey) {
                ge.last_used = ++ctx->batch_graph_clock;
                exec      = ge.exec;
                cache_hit = true;
                break;
            }
        }
        if (!exec) {
            cudaGraph_t g = nullptr;
            cudaError_t berr = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
            if (berr == cudaSuccess) {
                KimiFastStatus rec_rc = record_dspark_batch_1pass_graph_body(
                    ctx, total_blk_rows, num_reqs, tap_bucket, stream);
                cudaError_t eerr = cudaStreamEndCapture(stream, &g);
                if (rec_rc == KIMI_FAST_OK && eerr == cudaSuccess && g != nullptr) {
                    cudaGraphExec_t new_exec = nullptr;
                    cudaError_t ierr = cudaGraphInstantiate(&new_exec, g, 0);
                    cudaGraphDestroy(g);
                    if (ierr == cudaSuccess && new_exec != nullptr) {
                        if (ctx->num_batch_graphs < MAX_BATCH_DSPARK_GRAPHS) {
                            auto& ent     = ctx->batch_graphs[ctx->num_batch_graphs++];
                            ent.key       = gkey;
                            ent.exec      = new_exec;
                            ent.last_used = ++ctx->batch_graph_clock;
                        } else {
                            uint32_t victim = 0u;
                            for (uint32_t i = 1u; i < ctx->num_batch_graphs; i++) {
                                if (ctx->batch_graphs[i].last_used < ctx->batch_graphs[victim].last_used) {
                                    victim = i;
                                }
                            }
                            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                                cudaGraphExecDestroy(new_exec);
                                return KIMI_FAST_ERR_CUDA;
                            }
                            if (ctx->batch_graphs[victim].exec) {
                                cudaGraphExecDestroy(ctx->batch_graphs[victim].exec);
                            }
                            ctx->batch_graphs[victim].key       = gkey;
                            ctx->batch_graphs[victim].exec      = new_exec;
                            ctx->batch_graphs[victim].last_used = ++ctx->batch_graph_clock;
                        }
                        ctx->batch_graph_captures++;
                        exec = new_exec;
                    } else {
                        (void)cudaGetLastError();
                        if (ctx->w.vocab_offset == 0u && !ctx->batch_graph_fallback_logged) {
                            std::fprintf(stderr,
                                "[dspark_tree] WARNING: KIMI_FAST_BATCH_DSPARK_GRAPH instantiate failed "
                                "(reqs=%u blk=%u taps=%u err=%d)%s\n",
                                num_reqs, total_blk_rows, total_tap_rows, int(ierr),
                                has_dist_cb ? "; failing closed (TP active)" : "; falling back to eager");
                            ctx->batch_graph_fallback_logged = true;
                        }
                        if (has_dist_cb) return KIMI_FAST_ERR_CUDA;
                        ctx->use_batch_graph = false;
                    }
                } else {
                    if (g) cudaGraphDestroy(g);
                    (void)cudaGetLastError();
                    if (ctx->w.vocab_offset == 0u && !ctx->batch_graph_fallback_logged) {
                        std::fprintf(stderr,
                            "[dspark_tree] WARNING: KIMI_FAST_BATCH_DSPARK_GRAPH capture failed "
                            "(reqs=%u blk=%u taps=%u rc=%d err=%d)%s\n",
                            num_reqs, total_blk_rows, total_tap_rows, int(rec_rc), int(eerr),
                            has_dist_cb ? "; failing closed (TP active)" : "; falling back to eager");
                        ctx->batch_graph_fallback_logged = true;
                    }
                    if (has_dist_cb) return KIMI_FAST_ERR_CUDA;
                    ctx->use_batch_graph = false;
                }
            } else {
                (void)cudaGetLastError();
                if (ctx->w.vocab_offset == 0u && !ctx->batch_graph_fallback_logged) {
                    std::fprintf(stderr,
                        "[dspark_tree] WARNING: KIMI_FAST_BATCH_DSPARK_GRAPH begin capture failed "
                        "(reqs=%u blk=%u err=%d)%s\n",
                        num_reqs, total_blk_rows, int(berr),
                        has_dist_cb ? "; failing closed (TP active)" : "; falling back to eager");
                    ctx->batch_graph_fallback_logged = true;
                }
                if (has_dist_cb) return KIMI_FAST_ERR_CUDA;
                ctx->use_batch_graph = false;
            }
        }

        if (exec != nullptr) {
            if (cudaMemcpyAsync(ctx->d_batch_meta, ctx->h_batch_meta, sizeof(BatchDSparkGraphState),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return KIMI_FAST_ERR_CUDA;
            }
            cudaError_t launch_err = cudaGraphLaunch(exec, stream);
            cudaError_t sync_err   = cudaStreamSynchronize(stream);
            if (launch_err != cudaSuccess || sync_err != cudaSuccess) {
                return KIMI_FAST_ERR_CUDA;
            }
            if (cache_hit) ctx->batch_graph_replays++;
            for (uint32_t q = 0u; q < num_reqs; q++) {
                ctx->multi_slot_valid_end[reqs[q].slot_id] = new_valid_end[q];
            }
            std::memcpy(out_trees, ctx->h_batch_out_trees, size_t(num_reqs) * sizeof(DSparkDraftTree));
            return KIMI_FAST_OK;
        }
    }

    if (cudaMemcpyAsync(ctx->d_batch_meta, ctx->h_batch_meta, sizeof(DSparkBatchMeta),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }

    // 1) Batched tap ingestion across all streams (<=16 rows fused into layer loop; >16 chunked upfront)
    uint32_t inline_ctx_rows = 0u;
    if (total_tap_rows > MAX_BLK_ROWS) {
        uint32_t done = 0u;
        while (done < total_tap_rows) {
            uint32_t chunk = std::min<uint32_t>(total_tap_rows - done, MAX_BLK_ROWS);
            launch_dspark_taps5_quant_batched(ctx->d_batch_meta->tap_rows + done,
                                              ctx->d_tap_q, ctx->d_tap_s, chunk, 0u, ctx->fc_in, stream);
            KimiFastStatus fcrc = run_dspark_fc_project(ctx, chunk, stream);
            if (fcrc != KIMI_FAST_OK) return fcrc;
            launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                        ctx->d_ctx_q, ctx->d_ctx_s, chunk, DSPARK_HIDDEN, stream);
            for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; l++) {
                const auto& L = ctx->w.layers[l];
                Mxfp8Seg kv_segs[2] = {
                    {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                    {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
                };
                launch_dspark_mxfp8_gemv(ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, chunk, DSPARK_HIDDEN, stream);
                launch_dspark_qk_norm_rope_scatter(
                    ctx->d_k_ctx_tmp, L.k_norm, ctx->d_batch_meta->tap_rows + done,
                    chunk, ctx->w.local_kv_heads, l, ctx->multi_kv_window,
                    ctx->d_slot_k_slab, ctx->d_v_ctx_tmp, ctx->d_slot_v_slab, stream);
            }
            done += chunk;
        }
    } else if (total_tap_rows > 0u) {
        launch_dspark_taps5_quant_batched(ctx->d_batch_meta->tap_rows,
                                          ctx->d_tap_q, ctx->d_tap_s, total_tap_rows, 0u, ctx->fc_in, stream);
        KimiFastStatus fcrc = run_dspark_fc_project(ctx, total_tap_rows, stream);
        if (fcrc != KIMI_FAST_OK) return fcrc;
        launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                    ctx->d_ctx_q, ctx->d_ctx_s, total_tap_rows, DSPARK_HIDDEN, stream);
        inline_ctx_rows = total_tap_rows;
    }

    // 2) Batched 1-pass eager 5-layer DSpark backbone across all total_blk_rows <= 16
    launch_dspark_embed_gather(ctx->w.embed_tokens, ctx->d_batch_meta->blk_toks, ctx->d_x, total_blk_rows, stream);
    const bool use_tp = (ctx->w.allreduce_fn != nullptr);

    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; l++) {
        const auto& L = ctx->w.layers[l];

        if (inline_ctx_rows > 0u) {
            Mxfp8Seg kv_segs[2] = {
                {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
            };
            launch_dspark_mxfp8_gemv(ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, inline_ctx_rows, DSPARK_HIDDEN, stream);
            launch_dspark_qk_norm_rope_scatter(
                ctx->d_k_ctx_tmp, L.k_norm, ctx->d_batch_meta->tap_rows,
                inline_ctx_rows, ctx->w.local_kv_heads, l, ctx->multi_kv_window,
                ctx->d_slot_k_slab, ctx->d_v_ctx_tmp, ctx->d_slot_v_slab, stream);
        }

        launch_dspark_rmsnorm_quant(ctx->d_x, L.input_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                    total_blk_rows, DSPARK_HIDDEN, stream);
        Mxfp8Seg qkv_segs[3] = {
            {L.w_q, L.s_q, ctx->d_q,     ctx->q_dim,  0u},
            {L.w_k, L.s_k, ctx->d_k_blk, ctx->kv_dim, 0u},
            {L.w_v, L.s_v, ctx->d_v_blk, ctx->kv_dim, 0u}
        };
        launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, qkv_segs, 3u, total_blk_rows, DSPARK_HIDDEN, stream);

        launch_dspark_qk_norm_rope(
            ctx->d_q, L.q_norm, ctx->d_batch_meta->blk_pos, total_blk_rows, ctx->w.local_q_heads,
            nullptr, nullptr, nullptr, 0u, stream);
        launch_dspark_qk_norm_rope(
            ctx->d_k_blk, L.k_norm, ctx->d_batch_meta->blk_pos, total_blk_rows, ctx->w.local_kv_heads,
            nullptr, nullptr, nullptr, 0u, stream);

        launch_dspark_gqa_causal_quant_batched(
            ctx->d_q, ctx->d_k_blk, ctx->d_v_blk,
            ctx->d_slot_k_slab, ctx->d_slot_v_slab,
            l, ctx->multi_kv_window,
            ctx->d_batch_meta->gqa_descs, ctx->d_batch_meta->row_to_req,
            ctx->d_batch_meta->blk_pos, total_blk_rows,
            ctx->w.local_q_heads, ctx->w.local_kv_heads,
            ctx->d_attn_q, ctx->d_attn_s, stream);

        if (!use_tp) {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_x, DSPARK_HIDDEN, 1u};
            launch_dspark_mxfp8_gemv(ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, total_blk_rows, ctx->q_dim, stream);
        } else {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            launch_dspark_mxfp8_gemv(ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, total_blk_rows, ctx->q_dim, stream);
            if (ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream) != 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream);
        }

        launch_dspark_rmsnorm_quant(ctx->d_x, L.post_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                    total_blk_rows, DSPARK_HIDDEN, stream);
        Mxfp8Seg mlp1[2] = {
            {L.w_gate, L.s_gate, ctx->d_gate, ctx->inter_dim, 0u},
            {L.w_up,   L.s_up,   ctx->d_up,   ctx->inter_dim, 0u}
        };
        launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, mlp1, 2u, total_blk_rows, DSPARK_HIDDEN, stream);
        launch_dspark_swiglu_quant(ctx->d_gate, ctx->d_up, ctx->d_mlp_q, ctx->d_mlp_s,
                                   total_blk_rows, ctx->inter_dim, stream);
        if (!use_tp) {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_x, DSPARK_HIDDEN, 1u};
            launch_dspark_mxfp8_gemv(ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, total_blk_rows, ctx->inter_dim, stream);
        } else {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            launch_dspark_mxfp8_gemv(ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, total_blk_rows, ctx->inter_dim, stream);
            if (ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream) != 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream);
        }
    }

    // 3) Final Norm + LM Head + Top-256 Shortlist Merge + Base Conf + Multi-CTA SpecTree Build
    launch_dspark_rmsnorm_quant(ctx->d_x, ctx->w.final_norm, ctx->d_x_norm,
                                ctx->d_x_q, ctx->d_x_s, total_blk_rows, DSPARK_HIDDEN, stream);
    Mxfp8Seg lm_seg = {ctx->w.lm_head_w, ctx->w.lm_head_s, ctx->d_logits, ctx->local_vocab, 0u};
    launch_dspark_mxfp8_gemv(ctx->d_x_q, ctx->d_x_s, &lm_seg, 1u, total_blk_rows, DSPARK_HIDDEN, stream);
    launch_dspark_vocab_top256(
        ctx->d_logits, total_blk_rows, ctx->w.vocab_offset, ctx->local_vocab,
        ctx->d_st1_ids, ctx->d_st1_vals, ctx->d_st1_max, ctx->d_st1_sum,
        ctx->d_short_ids, ctx->d_short_vals, ctx->d_short_lse, stream);
    if (ctx->w.shortlist_merge_fn) {
        if (ctx->w.shortlist_merge_fn(ctx->w.shortlist_merge_user,
                                      ctx->d_short_ids, ctx->d_short_vals,
                                      ctx->d_short_lse, total_blk_rows, stream) != 0) {
            return KIMI_FAST_ERR_RDMA;
        }
    }
    if (ctx->w.conf_w) {
        launch_dspark_conf_base(ctx->d_x_norm, ctx->w.conf_w, ctx->w.conf_b,
                                ctx->d_base_conf, total_blk_rows, stream);
    }

    launch_dspark_build_spectree_gpu_batched(
        ctx->d_batch_meta->tree_params, num_reqs,
        ctx->d_short_ids, ctx->d_short_vals,
        ctx->w.markov_w1, ctx->w.markov_w2,
        ctx->w.conf_w, ctx->w.conf_w ? ctx->d_base_conf : nullptr,
        ctx->d_batch_out_trees, stream);

    if (cudaMemcpyAsync(ctx->h_batch_out_trees, ctx->d_batch_out_trees,
                        size_t(num_reqs) * sizeof(DSparkDraftTree),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }
    for (uint32_t q = 0u; q < num_reqs; q++) {
        ctx->multi_slot_valid_end[reqs[q].slot_id] = new_valid_end[q];
    }
    std::memcpy(out_trees, ctx->h_batch_out_trees, size_t(num_reqs) * sizeof(DSparkDraftTree));
    return KIMI_FAST_OK;
}

double dspark_philox_uniform(uint64_t seed, uint64_t pos, uint32_t id) {
    uint32_t ctr[4] = {id, static_cast<uint32_t>(pos), static_cast<uint32_t>(pos >> 32), 0u};
    uint32_t key[2] = {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    kimi::dspark::philox4x32_10(ctr, key);
    uint64_t bits = (uint64_t(ctr[0]) << 20) ^ (uint64_t(ctr[1]) >> 12);
    return (double(bits & ((1ull << 52) - 1ull)) + 0.5) * (1.0 / double(1ull << 52));
}

double dspark_philox_gumbel(uint64_t seed, uint64_t pos, uint32_t id) {
    double u = dspark_philox_uniform(seed, pos, id);
    return -std::log(-std::log(u));
}

KimiFastStatus dspark_tree_verify_lossless(
    const float* target_logits,
    const uint32_t* target_tokens,
    uint32_t vocab_size,
    const DSparkDraftTree* tree,
    uint32_t verify_mode,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t step_pos,
    uint32_t* out_accepted_tokens,
    uint32_t* out_accepted_path,
    uint32_t* out_num_accepted,
    uint32_t* out_bonus_token)
{
    using namespace kimi::dspark;
    if (!tree || tree->num_nodes == 0u || tree->num_nodes > DSPARK_MAX_TREE_NODES ||
        !out_accepted_tokens || !out_accepted_path || !out_num_accepted || !out_bonus_token) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    uint32_t n = tree->num_nodes;
    // Validate topological order: root has parent -1, every other node has 0 <= parent < i.
    if (tree->parents[0] != -1) return KIMI_FAST_ERR_INVALID_ARG;
    for (uint32_t i = 1u; i < n; i++) {
        if (tree->parents[i] < 0 || static_cast<uint32_t>(tree->parents[i]) >= i) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
    }

    // Build adjacency list per node (preserving topological/priority order)
    uint32_t children[DSPARK_MAX_TREE_NODES][DSPARK_MAX_TREE_NODES];
    uint32_t num_children[DSPARK_MAX_TREE_NODES] = {};
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t p = static_cast<uint32_t>(tree->parents[i]);
        children[p][num_children[p]++] = i;
    }

    bool is_greedy = (verify_mode == DSPARK_VERIFY_GREEDY) || (temperature <= 0.0f);
    if (is_greedy && !target_tokens && (!target_logits || vocab_size == 0u)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (!is_greedy && (!target_logits || vocab_size == 0u)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    uint32_t cur = 0u;
    uint32_t acc = 0u;
    out_accepted_path[0] = 0u;
    uint32_t bonus = 0u;

    std::vector<std::pair<uint32_t, double>> dist;
    std::vector<double> r_vec;

    if (is_greedy) {
        while (true) {
            uint32_t tok = target_tokens
                ? target_tokens[cur]
                : argmax_f32(target_logits + uint64_t(cur) * vocab_size, vocab_size);
            bool matched = false;
            for (uint32_t ci = 0; ci < num_children[cur]; ci++) {
                uint32_t child = children[cur][ci];
                if (tree->tokens[child] == tok) {
                    out_accepted_tokens[acc] = tok;
                    acc++;
                    out_accepted_path[acc] = child;
                    cur = child;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                bonus = tok;
                break;
            }
        }
    } else if (verify_mode == DSPARK_VERIFY_GUMBEL_MAX) {
        // Exact Philox4x32 Gumbel-Max coupling: depth d uses (seed, step_pos + d).
        // Provably bit-identical trajectory to sequential target decoding (KL = 0.0)!
        while (true) {
            uint64_t draw_pos = step_pos + uint64_t(tree->depths[cur]);
            build_target_dist(target_logits + uint64_t(cur) * vocab_size,
                              vocab_size, temperature, top_p, top_k, dist);
            uint32_t tok = draw_gumbel_from_dist(dist, seed, draw_pos);
            bool matched = false;
            for (uint32_t ci = 0; ci < num_children[cur]; ci++) {
                uint32_t child = children[cur][ci];
                if (tree->tokens[child] == tok) {
                    out_accepted_tokens[acc] = tok;
                    acc++;
                    out_accepted_path[acc] = child;
                    cur = child;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                bonus = tok;
                break;
            }
        }
    } else if (verify_mode == DSPARK_VERIFY_RESIDUAL_REJECTION) {
        // Exact SpecInfer Residual Rejection Tree Verification (KL = 0.0 for ANY draft q!).
        // At each node cur:
        //   r = target_dist(cur).
        //   For each sibling child c with distinct token v_c and proposal prob q_c > 0:
        //     Accept c with prob min(1, r[v_c] / q_c); on reject, subtract q_c from r[v_c]
        //     (clamping to 0) and renormalize residual r (using exact conditional remaining mass
        //     on single-token draw-without-replacement tree!).
        //   Wait: SpecInfer exact law for distinct sibling tokens {v_1..v_m} with draft probs {q_1..q_m}:
        //     - For j = 1..m: let q_j be draft's marginal probability of proposing v_j at draw j.
        //       Wait: for a general SpecTree where sibling tokens are distinct and sum_j q_j <= 1,
        //       define exact sub-distribution q(v_j) = draft_prob[child_j] (scaled down if sum > 1).
        //       Sequential exact rejection:
        //         - Accept child j with prob a_j = min(1, r[v_j] / q_j), where r starts as p_target.
        //         - Note: P(accept v_j) = min(p_target[v_j], q_j) when each sibling is tested against
        //           the remaining residual r_rem[v] = max(0, p_target[v] - sum_{prev} q_prev(v))!
        //         - Let Z_rem = sum_v max(0, p_target[v] - sum_{prev} q_prev(v)) (exact unaccepted mass).
        //         - Wait: if we test child j sequentially with accept prob min(1, r[v_j] / q_j) and
        //           on reject set r[v_j] = max(0, r[v_j] - q_j) WITHOUT renormalizing until the bonus
        //           draw, let's verify the EXACT marginal probability P(emit v):
        //           Let S_j = 1 - sum_{i < j} min(p[v_i], q_i) be the probability we reach step j!
        //           At step j, we need P(reach j) * P(accept j | reach j) = min(p[v_j], q_j)!
        //           Therefore P(accept j | reach j) = min(p[v_j], q_j) / S_j (which is in [0, 1]
        //           because S_j >= sum_{i >= j} min(p[v_i], q_i) >= min(p[v_j], q_j)!).
        //           And if ALL children reject (prob S_m = 1 - sum_j min(p[v_j], q_j) = sum_v max(0, p[v] - q(v))),
        //           we sample bonus from r_norm[v] = max(0, p[v] - q(v)) / S_m!
        //           PROOF OF EXACTNESS (KL = 0.0):
        //             For any token v = v_j in children:
        //               P(emit v_j) = min(p[v_j], q_j) + S_m * (max(0, p[v_j] - q_j) / S_m)
        //                           = min(p[v_j], q_j) + max(0, p[v_j] - q_j) = p[v_j] EXACTLY!
        //             For any token v NOT in children:
        //               P(emit v) = S_m * (p[v] / S_m) = p[v] EXACTLY!
        //           Q.E.D. — 100.000% EXACT KL = 0.0 FOR ARBITRARY SUB-PROBABILITY DRAFT TREES!
        r_vec.resize(vocab_size);
        uint32_t rng_ctr = 0u;
        while (true) {
            build_target_dist(target_logits + uint64_t(cur) * vocab_size,
                              vocab_size, temperature, top_p, top_k, dist);
            std::fill(r_vec.begin(), r_vec.end(), 0.0);
            for (const auto& kv : dist) r_vec[kv.first] = kv.second;

            // Normalize children's q_j only if sum_j q_j > 1.0
            double q_sum = 0.0;
            double q_child[DSPARK_MAX_TREE_NODES] = {};
            for (uint32_t ci = 0; ci < num_children[cur]; ci++) {
                double qv = std::max(0.0, double(tree->draft_prob[children[cur][ci]]));
                q_child[ci] = qv;
                q_sum += qv;
            }
            if (q_sum > 1.0) {
                for (uint32_t ci = 0; ci < num_children[cur]; ci++) q_child[ci] /= q_sum;
            }

            double s_rem = 1.0;
            bool accepted_any = false;
            for (uint32_t ci = 0; ci < num_children[cur]; ci++) {
                uint32_t child = children[cur][ci];
                uint32_t tok = tree->tokens[child];
                double p_tok = (tok < vocab_size) ? r_vec[tok] : 0.0;
                double q_tok = q_child[ci];
                double m_tok = std::min(p_tok, q_tok);
                double accept_p = (s_rem > 1e-15) ? std::min(1.0, m_tok / s_rem) : 0.0;
                double u = dspark_philox_uniform(seed ^ 0x9E3779B97F4A7C15ull,
                                                 step_pos + uint64_t(tree->depths[cur]),
                                                 rng_ctr++);
                if (u < accept_p) {
                    out_accepted_tokens[acc] = tok;
                    acc++;
                    out_accepted_path[acc] = child;
                    cur = child;
                    accepted_any = true;
                    break;
                }
                // Rejected: update exact remaining probability mass and residual r_vec[tok]
                s_rem = std::max(0.0, s_rem - m_tok);
                if (tok < vocab_size) {
                    r_vec[tok] = std::max(0.0, r_vec[tok] - q_tok);
                }
            }
            if (accepted_any) continue;

            // Sample exact bonus token from normalized residual distribution r_vec
            double u = dspark_philox_uniform(seed ^ 0xBF58476D1CE4E5B9ull,
                                             step_pos + uint64_t(tree->depths[cur]),
                                             rng_ctr++);
            double total_res = 0.0;
            for (const auto& kv : dist) total_res += r_vec[kv.first];
            if (total_res <= 1e-15) {
                bonus = dist.empty() ? 0u : dist[0].first;
            } else {
                double target_u = u * total_res;
                double cum = 0.0;
                bonus = dist.back().first;
                for (const auto& kv : dist) {
                    cum += r_vec[kv.first];
                    if (cum >= target_u) {
                        bonus = kv.first;
                        break;
                    }
                }
            }
            break;
        }
    } else {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    *out_num_accepted = acc;
    *out_bonus_token  = bonus;
    return KIMI_FAST_OK;
}

}  // extern "C"
