#pragma once
#include "../include/kimi_wide_copy_switch.h"
namespace wide_policy_test {

struct Shape {
    uint32_t context, proposal, reject;
};

// Each prefix ends in a unique anchor after a repeated document fragment.
// Seed its SAM continuation with scalar predictions from the same target.
static std::vector<uint32_t> make_prompt(Shape s) {
    std::vector<uint32_t> prompt(s.context);
    for (unsigned i = 0; i < s.context; ++i) prompt[i] = 1000 + i % 96;
    for (unsigned i = 0; i < 64; ++i) prompt[s.context - 64 + i] = 4000 + s.proposal * 64 + s.reject * 512 + i;
    return prompt;
}

static bool prefill(KimiFastHandle* h, const std::vector<uint32_t>& prompt, uint32_t budget,
                    uint32_t& sid, uint32_t& first, bool warm_cache = false, uint32_t* cached = nullptr) {
    uint32_t hit;
    if (kimi_fast_seq_acquire(h, prompt.data(), prompt.size(), 42, 0, 1, budget, &sid, &hit)) return false;
    if (cached) *cached = hit;
    if (!warm_cache && sched_v7_seq_disable_prefix_publish(h->eng->sched, sid) != SCHED_OK) return false;
    KimiBatchSeqResult r{};
    do {
        if (kimi_fast_batch_step(h, &sid, 1, &r) || r.status) return false;
    } while (r.flags & KIMI_BATCH_RES_PREFILLING);
    first = r.tokens[0];
    return r.num_tokens == 1;
}

static bool scalar_tokens(KimiFastHandle* h, const std::vector<uint32_t>& prompt,
                          std::vector<uint32_t>& oracle) {
    uint32_t sid;
    if (!prefill(h, prompt, oracle.size(), sid, oracle[0])) return false;
    for (size_t i = 1; i < oracle.size(); ++i) {
        KimiBatchSeqResult r{};
        if (kimi_fast_batch_step(h, &sid, 1, &r) || r.status || r.num_tokens != 1) return false;
        oracle[i] = r.tokens[0];
    }
    return !kimi_fast_seq_release(h, sid);
}

// Start the narrow verifier with the committed session. The isolated copy lookup
// can also read the known continuation from the corpus, as it does on rank zero.
static bool seed_source(kimi::KimiEngine& e, uint32_t sid, const std::vector<uint32_t>& prompt,
                        const std::vector<uint32_t>& corpus, uint64_t& digest) {
    auto* seq = e.seq_sams.get(sid);
    if (seq && !seq->sync(e.batch_seqs[sid].all_tokens, prompt.size())) return false;
    auto& sam = seq ? seq->sam : e.sam_ctx;
    SamGraceConfig cfg = sam_grace_default_config();
    cfg.history_excludes_root = kimi::kSamCommittedHistory;
    SamGraceCtx* fresh = nullptr;
    if ((seq ? sam_grace_init_session : sam_grace_init)(&cfg, &fresh)) return false;
    sam_grace_free(sam);
    sam = fresh;
    sam_grace_set_session_only(sam, 1);
    if (sam_grace_seed_session(sam, prompt.data(), prompt.size()) ||
        sam_grace_ingest_corpus(sam, corpus.data(), corpus.size())) return false;
    digest = sam_grace_session_digest(sam);
    return true;
}

static bool check_route(const kimi::KimiEngine& e, uint32_t sid, Shape s, const KimiBatchSeqResult& r) {
    uint32_t rows = s.proposal;
#if KIMI_WIDE_COPY_ADAPTIVE
    const auto& m = e.batch_seqs[sid];
    if (m.copy_bet.rows != s.proposal) return false;
    rows = m.copy_bet.cap;
    if (!KIMI_WIDE_COPY_FIXED_CAP && s.proposal == 64 && s.reject) {
        return !rows && m.wide_stats.refused == 1 && r.drafted_tokens > 0 &&
               e.prev_draft_tree.beam_passes_used > 0 && e.prev_draft_tree.num_nodes == r.drafted_tokens + 1;
    }
    if (s.proposal < 24) return !rows && r.drafted_tokens < KIMI_MAX_DECODE_M;
    if (!rows || m.wide_history.rows[0] != rows || m.wide_history.kept[0] != r.accepted_draft_tokens) return false;
    if (!KIMI_WIDE_COPY_FIXED_CAP && s.proposal == 64 && rows >= s.proposal) return false;
#endif
    return r.drafted_tokens + 1 == rows && r.num_tokens == (s.reject ? std::min(rows, s.reject) : rows);
}

// The reference contains one record per repetition, independently of verify step boundaries.
static bool reference_record(FILE* file, uint32_t hit, uint64_t digest, const std::vector<uint32_t>& stream) {
#if KIMI_WIDE_COPY_ADAPTIVE
    uint32_t ref_hit;
    uint64_t ref_digest;
    std::vector<uint32_t> expected(stream.size());
    if (fread(&ref_hit, sizeof(hit), 1, file) != 1 || ref_hit != hit ||
        fread(&ref_digest, sizeof(digest), 1, file) != 1 || ref_digest != digest) {
        std::fputs("wide-copy initial prefix hit or SAM state differs from switch-off reference\n", stderr);
        return false;
    }
    if (fread(expected.data(), sizeof(uint32_t), expected.size(), file) != expected.size()) return false;
    const auto diff = std::mismatch(stream.begin(), stream.end(), expected.begin());
    if (diff.first == stream.end()) return true;
    std::fprintf(stderr, "wide-copy on/off mismatch at output %zu: on=%u off=%u\n",
                 size_t(diff.first - stream.begin()), *diff.first, *diff.second);
    return false;
#else
    return fwrite(&hit, sizeof(hit), 1, file) == 1 && fwrite(&digest, sizeof(digest), 1, file) == 1 &&
           fwrite(stream.data(), sizeof(uint32_t), stream.size(), file) == stream.size();
#endif
}

static bool run_arm(KimiFastHandle* h, Shape s, const std::vector<uint32_t>& prompt,
                    const std::vector<uint32_t>& oracle, const std::vector<uint32_t>& corpus,
                    FILE* trace, double& us, uint32_t& first_rows) {
    auto& e = *h->eng;
    uint32_t sid, first, hit;
    uint64_t digest;
    if (!prefill(h, prompt, oracle.size(), sid, first, false, &hit) ||
        !seed_source(e, sid, prompt, corpus, digest)) return false;
    if (s.proposal == 64) {
        // The two long bets face a weak and a confident current DSpark tree.
        DSparkAcceptanceEstimator estimate{};
        dspark_acceptance_estimator_init(&estimate, 1, 1);
        estimate.slope = 0.01f;
        for (auto& intercept : estimate.intercepts) intercept = s.reject ? 5.f : -5.f;
        if (auto* per_seq = e.seq_irls(sid)) *per_seq = estimate;
        else dspark_tree_set_acceptance_estimator(e.dspark_ctx, &estimate, 1);
    }
#if KIMI_WIDE_COPY_ADAPTIVE
    auto& history = e.batch_seqs[sid].wide_history;
    const uint32_t kept = s.proposal < 64 ? 63 : s.reject ? 0 : 23;
    for (unsigned i = 0; i < 8; ++i) history.observe(64, kept);
#endif
    std::vector<uint32_t> stream{first};
    while (stream.size() < oracle.size()) {
        KimiBatchSeqResult r{};
        uint32_t tail[1][KIMI_BATCH_TAIL_TOKENS]{};
        const auto start = std::chrono::steady_clock::now();
        if (kimi_fast_batch_step_wide(h, &sid, 1, &r, tail) || r.status || !r.num_tokens ||
            r.num_tokens > oracle.size() - stream.size()) return false;
        if (stream.size() == 1) {
            if (cudaDeviceSynchronize() != cudaSuccess) return false;
            us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            first_rows = r.drafted_tokens + 1;
            if (!check_route(e, sid, s, r)) {
                std::fprintf(stderr, "wide-copy unexpected first route: proposal=%u verify=%u out=%u\n",
                             s.proposal, first_rows, r.num_tokens);
                return false;
            }
        }
        const unsigned head = std::min<uint32_t>(r.num_tokens, KIMI_BATCH_MAX_STEP_TOKENS);
        stream.insert(stream.end(), r.tokens, r.tokens + head);
        stream.insert(stream.end(), tail[0], tail[0] + (r.num_tokens - head));
    }
    if (stream != oracle) {
        std::fprintf(stderr, "wide-copy first scalar mismatch at output %zu\n",
                     size_t(std::mismatch(stream.begin(), stream.end(), oracle.begin()).first - stream.begin()));
        return false;
    }
    return reference_record(trace, hit, digest, stream) && !kimi_fast_seq_release(h, sid);
}

static bool compare(KimiFastHandle* h, Shape s, FILE* trace) {
    const auto prompt = make_prompt(s);
    uint32_t sid, first;
    if (!prefill(h, prompt, 1, sid, first, true) || kimi_fast_seq_release(h, sid)) return false;
    std::vector<uint32_t> oracle(s.proposal + 5);
    auto& budget = h->eng->dspark_cfg.budget_B;
    const auto normal = budget;
    budget = 1;
    const bool ok = scalar_tokens(h, prompt, oracle);
    budget = normal;
    if (!ok) return false;
    std::vector<uint32_t> corpus(prompt.end() - 64, prompt.end());
    corpus.insert(corpus.end(), oracle.begin(), oracle.begin() + s.proposal);
    if (s.reject) corpus[64 + s.reject] = (oracle[s.reject] + 1) % KIMI_VOCAB;
    double times[15]{};
    uint32_t rows;
    for (unsigned rep = 0; rep < 18; ++rep) {
        double us;
        if (!run_arm(h, s, prompt, oracle, corpus, trace, us, rows)) return false;
        if (rep >= 3) times[rep - 3] = us;
    }
    std::sort(times, times + 15);
    std::printf("wide-copy adaptive=%d kv=%u proposal=%u verify=%u reject=%u tokens=%zu scalar_diffs=0 us=%.1f\n",
                KIMI_WIDE_COPY_ADAPTIVE, s.context, s.proposal, rows, s.reject, oracle.size(), times[7]);
    return true;
}

static int run(const char* trace_path) {
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = cfg.enable_dspark = 1;
    cfg.max_context = 21504;
    KimiFastHandle* raw{};
    if (setenv("KIMI_FAST_SPEC_BUDGET", "12", 1) || kimi_fast_init(&cfg, &raw)) return 1;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    if (!raw->eng->dspark_ctx || !raw->eng->sam_ctx) return 1;
#if KIMI_WIDE_COPY_ADAPTIVE
    if (!raw->eng->adaptive_wide) return 1;
#endif
    if (raw->eng->num_layers == DSPARK_NUM_TAPS)
        for (unsigned i = 0; i < DSPARK_NUM_TAPS; ++i) raw->eng->dspark.tap_layers[i] = i + 1;
    std::unique_ptr<FILE, decltype(&fclose)> trace(fopen(trace_path, KIMI_WIDE_COPY_ADAPTIVE ? "rb" : "wb"), fclose);
    if (!trace) return 1;
    for (Shape s : {Shape{513, 24, 0}, {513, 32, 13}, {2561, 40, 0}, {2561, 48, 13},
                    {20481, 20, 0}, {20481, 64, 0}, {20481, 64, 13}}) {
        if (!compare(raw, s, trace.get())) return 1;
    }
#if KIMI_WIDE_COPY_ADAPTIVE
    if (fgetc(trace.get()) != EOF || ferror(trace.get())) return 1;
    std::puts("wide-copy on/off token diffs=0");
#endif
    return fclose(trace.release()) != 0;
}
}  // namespace wide_policy_test
