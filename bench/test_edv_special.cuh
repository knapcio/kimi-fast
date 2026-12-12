#pragma once
#if KIMI_TURBO_EDV_SPECIAL_GUARD
namespace edv_special_test {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "EDV GPU test: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

#if KIMI_TURBO_BATCH_EDV
// Three full rows exceed U=40 on their own. The remaining draft fits
// entirely in its own budget. The second segment keeps the legacy selection.
bool segmented() {
    constexpr uint32_t rows = 8, picks = rows * KIMI_TOP_K;
    std::array<uint32_t, picks> original{}, legacy{}, guarded{};
    std::array<float, picks> gates{}, old_gates{}, new_gates{};
    kimi::MoeEdvSegments seg{};
    seg.n_seg = 2;
    seg.row_start[1] = 4;
    seg.row_count[0] = seg.row_count[1] = 4;
    for (uint32_t r = 0; r < rows; ++r) {
        seg.path_prob[r] = 1.0f;
        for (uint32_t k = 0; k < KIMI_TOP_K; ++k) {
            const uint32_t i = r * KIMI_TOP_K + k;
            original[i] = i;
            gates[i] = float(KIMI_TOP_K - k) / 136.0f;
        }
    }
    uint32_t* ids = nullptr;
    float* g = nullptr;
    kimi::MoeEdvSegments* table = nullptr;
    check(cudaMalloc(&ids, sizeof(original)));
    check(cudaMalloc(&g, sizeof(gates)));
    check(cudaMalloc(&table, sizeof(seg)));
    auto run = [&](uint16_t mask, auto& result, auto& weights) {
        seg.exact_rows[0] = mask;
        check(cudaMemcpy(table, &seg, sizeof(seg), cudaMemcpyHostToDevice));
        check(cudaMemcpy(ids, original.data(), sizeof(original), cudaMemcpyHostToDevice));
        check(cudaMemcpy(g, gates.data(), sizeof(gates), cudaMemcpyHostToDevice));
        kimi::launch_moe_edv_filter_segments(ids, g, table, 2, 40, true, false, nullptr);
        check(cudaGetLastError());
        check(cudaMemcpy(result.data(), ids, sizeof(original), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(weights.data(), g, sizeof(gates), cudaMemcpyDeviceToHost));
    };
    run(0u, legacy, old_gates);
    run(0xbu, guarded, new_gates);  // marker at row 1, child at row 3, sibling at row 2
    check(cudaFree(table));
    check(cudaFree(g));
    check(cudaFree(ids));
    for (uint32_t i = 0; i < picks; ++i) {
        const uint32_t r = i / KIMI_TOP_K;
        if (r >= 4) {
            if (guarded[i] != legacy[i] || std::memcmp(&old_gates[i], &new_gates[i], 4)) return false;
        } else if (guarded[i] != original[i] || std::memcmp(&gates[i], &new_gates[i], 4)) {
            return false;
        }
    }
    return true;
}
#endif

enum class Mode { Full, Legacy, Guard };

struct Readback {
    std::vector<uint16_t> logits;
    std::vector<uint32_t> ids, gate_bits;
    float us;
};

Readback replay(kimi::KimiEngine& e, cudaGraphExec_t graph, KimiStepState tree, Mode mode, bool dynk_only) {
    const uint32_t rows = tree.active_rows;
    float prob[KIMI_MAX_DECODE_M]{};
    for (uint32_t r = 0; r < rows; ++r) prob[r] = 1.0f / float(r + 1);
    // The captured graph uses tree attention in all three arms. The device tree flag
    // arms dyn-K independently of EDV, which stays disarmed throughout the dyn-K test.
    if (dynk_only && mode == Mode::Full) tree.flags &= ~2u;
    if (!e.upload_step_state(tree, dynk_only || mode == Mode::Full ? nullptr : prob)) std::exit(2);
    if (mode == Mode::Legacy) {
        // Original dispatch: unguarded tree. Keep the weights and graph identical.
        check(cudaMemcpyAsync(&e.d_state->flags, &tree.flags, sizeof(tree.flags),
                              cudaMemcpyHostToDevice, e.stream_main));
    }

    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    std::array<float, 15> samples{};
    for (int i = -3; i < int(samples.size()); ++i) {
        check(cudaEventRecord(start, e.stream_main));
        check(cudaGraphLaunch(graph, e.stream_main));
        check(cudaEventRecord(end, e.stream_main));
        check(cudaEventSynchronize(end));
        if (i >= 0) check(cudaEventElapsedTime(&samples[i], start, end));
    }
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(start));
    std::sort(samples.begin(), samples.end());
    Readback out{};
    out.us = samples[7] * 1000.f;
    out.logits.resize(size_t(rows) * e.vocab_count);
    out.ids.resize(rows * KIMI_TOP_K);
    out.gate_bits.resize(out.ids.size());
    check(cudaMemcpy(out.logits.data(), e.logits_local, out.logits.size() * 2, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(out.ids.data(), e.topk_ids, out.ids.size() * 4, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(out.gate_bits.data(), e.topk_gates, out.ids.size() * 4, cudaMemcpyDeviceToHost));
    return out;
}

bool same_picks(const Readback& a, const Readback& b, uint32_t r) {
    const size_t off = r * KIMI_TOP_K, bytes = KIMI_TOP_K * sizeof(uint32_t);
    return !std::memcmp(a.ids.data() + off, b.ids.data() + off, bytes) &&
           !std::memcmp(a.gate_bits.data() + off, b.gate_bits.data() + off, bytes);
}

bool shape(kimi::KimiEngine& e, uint32_t rows, uint32_t marker, bool present, bool dynk_only, bool& exercised) {
    KimiStepState tree{};
    tree.active_rows = rows;
    tree.flags = 3;
    for (uint32_t r = 0; r < rows; ++r) {
        tree.tokens[r] = 103u + 271u * r;
        tree.tree_parent[r] = r == 0 ? -1 : r == 3 ? 1 : 0;
        tree.positions[r] = r ? tree.positions[tree.tree_parent[r]] + 1u : 0u;
        tree.ancestor_mask[r] = 1u << r;
        if (r) tree.ancestor_mask[r] |= tree.ancestor_mask[tree.tree_parent[r]];
    }
    if (present) tree.tokens[1] = marker;
    cudaGraphExec_t graph = nullptr;
    if (!e.ensure_static_graph_synced(rows, false, false, &graph)) return false;
    const auto full = replay(e, graph, tree, Mode::Full, dynk_only);
    const auto old = replay(e, graph, tree, Mode::Legacy, dynk_only);
    const auto guard = replay(e, graph, tree, Mode::Guard, dynk_only);
    bool ok = true;
    unsigned protected_diffs = 0, legacy_changed = 0, ordinary_drops = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const bool exact = r == 0 || (present && (r == 1 || r == 3));
        const size_t offset = size_t(r) * e.vocab_count, bytes = e.vocab_count * sizeof(uint16_t);
        const uint16_t* out = guard.logits.data() + offset;
        if (exact) {
            if (!same_picks(full, guard, r) || std::memcmp(out, full.logits.data() + offset, bytes))
                ++protected_diffs;
            if (r == 3 && std::memcmp(old.logits.data() + offset, full.logits.data() + offset, bytes))
                exercised = true;
        } else {
            if (!same_picks(full, guard, r)) ++ordinary_drops;
        }
        // Only the final layer can filter in this fixture. Equal routing must preserve every logit.
        if (same_picks(old, guard, r) || !present) {
            ok &= same_picks(old, guard, r) && !std::memcmp(out, old.logits.data() + offset, bytes);
        } else {
            ++legacy_changed;
        }
    }
    ok &= protected_diffs == 0 && (rows < 8 || ordinary_drops > 0);
    std::printf("%s rows=%u marker=%u protected_mismatch_rows=%u changed_routing_rows=%u "
                "filtered_ordinary_rows=%u full_us=%.1f legacy_us=%.1f guard_us=%.1f %s\n",
                dynk_only ? "dyn-K" : "EDV", rows, unsigned(present), protected_diffs, legacy_changed, ordinary_drops,
                full.us, old.us, guard.us, ok ? "PASS" : "FAIL");
    return ok;
}

#if KIMI_TURBO_CONTROL_VETO
// Probe the two-layer target before committing anything. Designate the
// observed child winner as the tokenizer marker, then replay the same tree.
bool control_veto(KimiFastHandle* h) {
    auto& e = *h->eng;
    KimiStepState tree{};
    tree.active_rows = 2;
    tree.flags = 3;
    tree.tokens[0] = 103;
    tree.tree_parent[0] = -1;
    tree.positions[1] = 1;
    tree.ancestor_mask[0] = 1;
    tree.ancestor_mask[1] = 3;
    uint32_t out[KIMI_MAX_DECODE_M]{}, n = 0;
    e.edv_special_ids.clear();
    auto verify = [&]() { return kimi_fast_step_verify(h, &tree, out, &n) == KIMI_FAST_OK; };
    if (!verify() || !n || out[0] >= KIMI_VOCAB) return false;
    tree.tokens[1] = out[0];
    if (!verify() || n != 2 || out[1] >= KIMI_VOCAB) return false;
    const auto marker = out[1];
    e.edv_special_ids.push_back(marker);
    for (int i = 0; i < 2; ++i) {
        if (!verify() || n != 1 || out[0] != tree.tokens[1] || e.single_veto.staged.pending != marker ||
            e.single_veto.retry(1) || e.veto_stats.attempted) return false;
    }
    const uint32_t path[] = {0, 1};
    if (kimi_fast_commit(h, 0, path, 2) != KIMI_FAST_ERR_INVALID_ARG ||
        e.veto_stats.attempted || kimi_fast_commit(h, 0, path, 1) != KIMI_FAST_OK ||
        !e.single_veto.retry(1)) return false;
    tree.tokens[0] = out[0];
    tree.positions[0] = tree.kv_len = 1;
    tree.positions[1] = 2;
    if (kimi_fast_step_verify(h, &tree, out, &n) != KIMI_FAST_ERR_INVALID_ARG ||
        !e.single_veto.retry(1) || e.veto_stats.resolved) return false;
    tree.active_rows = tree.flags = 1;
    if (!verify() || n != 1 || out[0] >= KIMI_VOCAB || e.single_veto.retry(1)) return false;
    const auto& stats = e.veto_stats;
    return stats.attempted == 1 && stats.resolved == 1 && stats.changed == uint64_t(out[0] != marker);
}

// Keep the real DSpark forward and replace only the proposals at SAM fusion.
// The two siblings give EDV 48 potential picks over a budget of 36.
static uint32_t probe_child = UINT32_MAX;
static unsigned probe_calls = 0;
inline KimiFastStatus propose(DSparkDraftTree& tree, SamFuseStats& stats) {
    ++probe_calls;
    tree.num_nodes = 3;
    for (uint32_t i = 1; i < 3; ++i) {
        tree.tokens[i] = (probe_child + i - 1) % KIMI_VOCAB;
        tree.parents[i] = 0;
        tree.depths[i] = 1;
        tree.ancestor_mask[i] = 1u | (1u << i);
        tree.path_prob[i] = tree.draft_prob[i] = i == 1 ? .75f : .25f;
    }
    stats = {};
    stats.sam_nodes_added = 2;
    stats.sam_node_mask = 6;
    return KIMI_FAST_OK;
}

// First force a mismatch, then execute the next position without a drafter
// for an independent scalar reference. Replay with a matching first child
// to learn the draft winner, then designate that winner as a control token.
bool serving_case(KimiFastHandle* h, float temp) {
    auto& e = *h->eng;
    uint32_t prompt[32];
    for (unsigned i = 0; i < 32; ++i) prompt[i] = 103 + 271 * i;
    uint32_t root = 0, child = 0, marker = 0, reference = 0;
    const auto before = e.veto_stats;
    e.edv_special_ids.clear();
    for (unsigned pass = 0; pass < 3; ++pass) {
        if (pass == 2) e.edv_special_ids.push_back(marker);
        uint32_t sid, hit;
        if (kimi_fast_seq_acquire(h, prompt, 32, 42, temp, 1.f, 16, &sid, &hit)) return false;
        KimiBatchSeqResult r{};
        auto step = [&]() { return !kimi_fast_batch_step(h, &sid, 1, &r) && !r.status; };
        do {
            if (!step()) return false;
        } while (r.flags & KIMI_BATCH_RES_PREFILLING);
        if (r.num_tokens != 1 || (pass && r.tokens[0] != root)) return false;
        root = r.tokens[0];
        probe_child = pass ? child : 1013;
        probe_calls = 0;
        const bool ok = step();
        probe_child = UINT32_MAX;
        if (!ok || probe_calls != 1 || r.drafted_tokens != 2 || !e.edv_armed ||
            e.last_host_state.active_rows != 3 || !e.last_verify_tree_filtered ||
            r.num_tokens != (pass == 1 ? 2u : 1u) || (pass && r.tokens[0] != child)) return false;
        if (pass == 1) {
            marker = r.tokens[1];
            if (marker >= KIMI_VOCAB) return false;
        } else {
            child = r.tokens[0];
            auto& veto = e.batch_seqs[sid].veto;
            if (!e.c1_prime.may_draft(sid, 33) || r.kv_pos != 33 || child >= KIMI_VOCAB) return false;
            if (!pass) e.invalidate_dspark_prime();
            else if (veto.pending != marker || e.veto_stats.attempted != before.attempted + 1) return false;
            if (!step() || r.drafted_tokens || r.num_tokens != 1 || r.kv_pos != 34 ||
                e.last_host_state.active_rows != 1 || e.last_host_state.tokens[0] != child ||
                e.edv_armed || e.last_verify_tree_filtered || veto.retry()) return false;
            if (!pass) reference = r.tokens[0];
            else {
                std::printf("control-veto T=%.2f rows=3 retry_rows=%u draft=%u root=%u reference=%u\n",
                            temp, e.last_host_state.active_rows, marker, r.tokens[0], reference);
                if (r.tokens[0] != reference || e.veto_stats.resolved != before.resolved + 1 ||
                    e.veto_stats.changed != before.changed + (reference != marker)) return false;
            }
        }
        if (kimi_fast_seq_release(h, sid)) return false;
    }
    return true;
}

int serving(const char* model) {
    setenv("KIMI_FAST_LAYERS", "10", 1);
    setenv("KIMI_FAST_SPEC_BUDGET", "6", 1);
    KimiFastConfig cfg{};
    cfg.pack_path = model;
    cfg.world_size = cfg.enable_dspark = 1;
    cfg.max_context = 2048;
    uint32_t marker = 1009;
    KimiFastHandle* h = nullptr;
    if (kimi_fast_init_edv_special(&cfg, 0, &marker, 1, &h) != KIMI_FAST_OK || !h) return 1;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> handle(h, kimi_fast_free);
    auto& e = *h->eng;
    if (!e.has_dspark_ctx() || !e.sam_ctx || !e.edv_max_u || !e.graphs_captured ||
        !e.verify_graphs[1][0].exec || e.num_layers != 10) return 1;
    // At this position DSpark would normally replace the caller's rows.
    // A pending retry must reject the bad position before begin_c1_verify.
    KimiStepState bad{};
    bad.active_rows = bad.ancestor_mask[0] = 1;
    bad.tree_parent[0] = -1;
    bad.positions[0] = e.kv_cap;
    bad.kv_len = e.single_veto.position = 32;
    e.single_veto.committed.pending = marker;
    if (kimi_fast_step_verify(h, &bad, nullptr, nullptr) != KIMI_FAST_ERR_INVALID_ARG ||
        e.single_veto.start != 0 || !e.single_veto.retry(32)) return 1;
    e.single_veto = {};
    e.sam_bypass_enabled = false;
    // Map all five taps into the reduced model and recapture both root graphs.
    for (unsigned i = 0; i < DSPARK_NUM_TAPS; ++i) e.dspark.tap_layers[i] = 2 * (i + 1);
    for (auto& mode : e.verify_graphs) {
        check(cudaGraphExecDestroy(mode[0].exec));
        mode[0].exec = nullptr;
    }
    e.graphs_captured = false;
    if (!e.capture_graphs()) return 1;
    const bool ok = serving_case(h, 0.f) && serving_case(h, .8f);
    std::printf("control-veto DSpark serving %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
#endif

int run(const char* model, bool dynk_only = false) {
#if KIMI_TURBO_BATCH_EDV
    if (!dynk_only && !segmented()) {
        std::fprintf(stderr, "batched EDV cap or segment isolation failed\n");
        return 1;
    }
#endif
    // Layer 9 is the first eligible decode dyn-K layer. For EDV, layer 1 is sufficient.
    setenv("KIMI_FAST_LAYERS", dynk_only ? "10" : "2", 1);
    KimiFastConfig cfg{};
    cfg.pack_path = model;
    cfg.world_size = 1;
    cfg.max_context = 2048;
    const uint32_t marker = 1009;  // synthetic tokenizer entry
    KimiFastHandle* h = nullptr;
    if (kimi_fast_init_edv_special(&cfg, 0, &marker, 1, &h) != KIMI_FAST_OK || !h) return 1;
    auto& e = *h->eng;
    bool ok = e.num_layers == (dynk_only ? 10u : 2u) && (dynk_only || e.edv_max_u) && e.graphs_captured && e.w_lm_head && e.final_norm;
    bool exercised = false;
    if (ok) {
        for (uint32_t rows : {4u, 6u, 8u, 10u, 12u, 16u})
            ok &= shape(e, rows, marker, true, dynk_only, exercised);
        ok &= shape(e, 8, marker, false, dynk_only, exercised);
    }
#if KIMI_TURBO_CONTROL_VETO
    if (ok && !dynk_only) {
        ok = control_veto(h);
        std::printf("control-veto draft cut and root retry %s\n", ok ? "PASS" : "FAIL");
    }
#endif
    kimi_fast_free(h);
    if (!exercised) std::fprintf(stderr, "unguarded routing did not change the protected child's logits\n");
    return ok && exercised ? 0 : 1;
}
}  // namespace edv_special_test
#endif
