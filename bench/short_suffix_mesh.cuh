#pragma once

// The mesh checks run between rank-local batch calls so each rank can inspect its own shard. The draft-step probe
// exists only in KIMI_SHORT_SUFFIX_DECODE_PASS builds, which link with -Xlinker --wrap=dspark_tree_draft_step_5ptrs;
// a KIMI_TREE_D2_SIBLING build defines the one wrapper in test_v8_batch.cu and calls suffix_probe_check from it.
#if KIMI_SHORT_SUFFIX_DECODE_PASS
extern "C" decltype(dspark_tree_draft_step_5ptrs) __real_dspark_tree_draft_step_5ptrs;

struct SuffixDraftProbe {
    uint32_t pos = 0, token = 0;
    bool consumed = false;
    uint16_t final_taps[DSPARK_NUM_TAPS][KIMI_HIDDEN]{};
};
static SuffixDraftProbe suffix_probe;

static void suffix_probe_check(const __nv_bfloat16* const taps[DSPARK_NUM_TAPS], uint32_t count, uint32_t pos,
                               uint32_t token, cudaStream_t st) {
    if (suffix_probe.pos) {
        bool ok = count == 1 && pos == suffix_probe.pos && token == suffix_probe.token;
        uint16_t actual[KIMI_HIDDEN];
        for (unsigned i = 0; i < DSPARK_NUM_TAPS && ok; ++i) {
            ok = cudaMemcpyAsync(actual, taps[i], sizeof(actual), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                 cudaStreamSynchronize(st) == cudaSuccess &&
                 std::memcmp(actual, suffix_probe.final_taps[i], sizeof(actual)) == 0;
        }
        suffix_probe.consumed = ok;
        suffix_probe.pos = 0;
    }
}

#if !KIMI_TREE_D2_SIBLING
extern "C" KimiFastStatus __wrap_dspark_tree_draft_step_5ptrs(
    DSparkTreeCtx* ctx, const __nv_bfloat16* const taps[DSPARK_NUM_TAPS], uint32_t count,
    uint32_t pos, uint32_t token, const DSparkDraftConfig* cfg, KimiStepState* state,
    DSparkDraftTree* tree, DSparkStepTiming* timing, cudaStream_t st) {
    suffix_probe_check(taps, count, pos, token, st);
    return __real_dspark_tree_draft_step_5ptrs(ctx, taps, count, pos, token, cfg, state, tree, timing, st);
}
#endif

namespace {
using kimi::KimiEngine;

bool mesh_agree(KimiEngine& e, bool ok, const char* check) {
    if (!e.has_ctrl || !e.comm) return false;
    if (!ok) std::fprintf(stderr, "[suffix-mesh r%u] %s failed\n", e.cfg.rank, check);
    const uint8_t local = ok;
    uint8_t all = 0;
    return kimi_comm_v5_ctrl_allreduce_and_bytes(e.comm, &local, &all, 1) && all;
}

struct SuffixHead {
    std::vector<uint16_t> logits;
    std::vector<KimiTokenLogprob> probs;
    uint32_t winner{};
};

// Replay the ordinary sharded target verifier on a teacher-forced chain from the cached root.
// Select every head row in order, then retain the last result as the oracle.
bool reference_suffix_head(KimiEngine& e, uint32_t sid, const std::vector<uint32_t>& prompt,
                           uint32_t prefix, float temp, SuffixHead& out) {
    KimiStepState s{};
    s.seq_id = sid;
    s.active_rows = uint32_t(prompt.size()) - prefix;
    s.kv_len = prefix;
    s.flags = temp == 0.0f;
    uint64_t positions[KIMI_MAX_DECODE_M]{};
    uint32_t ks[KIMI_MAX_DECODE_M]{}, winners[KIMI_MAX_DECODE_M]{};
    for (uint32_t j = 0; j < s.active_rows; ++j) {
        s.tokens[j] = prompt[prefix + j];
        positions[j] = s.positions[j] = prefix + j;
        s.tree_parent[j] = int32_t(j) - 1;
        s.ancestor_mask[j] = (1u << (j + 1)) - 1u;
        ks[j] = 3;
    }
    SchedSeqInfo info{};
    e.sampling_seed = 42;
    e.sampling_temp = temp;
    bool ready = sched_v7_seq_info(e.sched, sid, &info) == SCHED_OK && info.committed_pos == prefix &&
                 e.sync_kda_slot_to_engine(info.kda_root_slot, e.stream_main) && e.upload_step_state(s);
    if (!mesh_agree(e, ready, "reference restore")) return false;
    if (!mesh_agree(e, e.run_dynamic_ctx_v6_sharded_pass(sid, s, true) == KIMI_FAST_OK, "reference decode") ||
        !mesh_agree(e, e.apply_gumbel_sampling_if_needed(positions, s.active_rows, e.stream_main) == KIMI_FAST_OK,
                    "reference sampling") ||
        !mesh_agree(e, e.enqueue_extract_logprobs(nullptr, s.active_rows, 3, e.stream_main) == KIMI_FAST_OK,
                    "reference logprobs")) return false;
    const auto last = s.active_rows - 1;
    out.logits.resize(e.vocab_count);
    ready = cudaStreamSynchronize(e.stream_main) == cudaSuccess &&
            cudaMemcpy(winners, e.d_out_tokens, s.active_rows * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(out.logits.data(), e.logits_local + size_t(last) * e.vocab_count, e.vocab_count * 2ull,
                       cudaMemcpyDeviceToHost) == cudaSuccess &&
            e.finalize_logprobs_host(s.active_rows, ks, winners, &out.probs) == KIMI_FAST_OK;
    if (ready && e.cfg.rank == 0 && last > 0) {
        ready = out.probs.size() == s.active_rows &&
                std::memcmp(&out.probs.front(), &out.probs.back(), sizeof(KimiTokenLogprob)) != 0;
    }
    out.winner = winners[last];
    return mesh_agree(e, ready, "reference head");
}

bool compare_suffix_head(KimiEngine& e, const std::vector<uint32_t>& prompt, uint32_t prefix, float temp) {
    uint32_t sid, hit;
    SuffixHead expected;
    if (e.acquire_local(prompt.data(), prompt.size(), temp, 8, sid, hit) || hit != prefix ||
        !reference_suffix_head(e, sid, prompt, prefix, temp, expected) || e.release_local(sid) ||
        e.acquire_local(prompt.data(), prompt.size(), temp, 8, sid, hit) || hit != prefix) return false;
    // A missing head write must not reuse the oracle's scratch.
    if (!mesh_agree(e, cudaMemsetAsync(e.logits_local, 0xff, KIMI_MAX_DECODE_M * e.vocab_count * 2ull,
                                       e.stream_main) == cudaSuccess, "clear head scratch")) return false;
    e.batch_seqs[sid].top_logprobs = 3;
    KimiBatchSeqResult r{};
    if (e.step_local(sid, r) || r.status) return false;
    const size_t last = prompt.size() - prefix - 1;
    std::vector<uint16_t> logits(e.vocab_count);
    bool ok = r.num_tokens == 1 && expected.winner == r.tokens[0] &&
              cudaMemcpy(logits.data(), e.logits_local + last * e.vocab_count, e.vocab_count * 2ull,
                         cudaMemcpyDeviceToHost) == cudaSuccess && logits == expected.logits;
    if (e.cfg.rank == 0) {
        const auto& got = e.batch_seqs[sid].last_logprobs;
        ok &= got.size() == 1 && expected.probs.size() == last + 1 &&
              std::memcmp(&got.front(), &expected.probs.back(), sizeof(KimiTokenLogprob)) == 0;
    }
    for (unsigned i = 0; i < DSPARK_NUM_TAPS; ++i) {
        const auto* row = e.dspark_taps + (size_t(i) * KIMI_MAX_DECODE_M + last) * KIMI_HIDDEN;
        ok &= cudaMemcpy(suffix_probe.final_taps[i], row, KIMI_HIDDEN * 2u, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    if (!mesh_agree(e, ok, "final decode row")) return false;
    suffix_probe.pos = uint32_t(prompt.size());
    suffix_probe.token = r.tokens[0];
    suffix_probe.consumed = false;
    if (e.step_local(sid, r) || r.status) return false;
    ok = suffix_probe.consumed && r.drafted_tokens > 0 && r.num_tokens > 0;
    return mesh_agree(e, ok, "first DSpark draft") && e.release_local(sid) == 0;
}

bool restore_root(KimiEngine& e, uint32_t sid) {
    SchedSeqInfo info{};
    return sched_v7_seq_info(e.sched, sid, &info) == SCHED_OK &&
           e.sync_kda_slot_to_engine(info.kda_root_slot, e.stream_main);
}

// Advance the real scheduler and its working state to an unaligned prefill position.
bool prefill_partial_page(KimiEngine& e, uint32_t sid, const uint32_t* tokens, uint32_t pos) {
    constexpr uint32_t count = SCHED_PAGE_TOKENS - 8;
    uint32_t slot, need;
    bool ok = restore_root(e, sid) &&
              sched_v7_c1_prepare_step(e.sched, sid, pos + count, 1, 1, &slot, &need, e.stream_main) == SCHED_OK;
    if (!mesh_agree(e, ok, "partial page preparation")) return false;
    e.bind_seq_sam(sid);
    e.reset_dspark_ctx();
    dspark_tree_set_kv_min_pos(e.dspark_ctx, pos);
    ok = e.exec_prefill_sharded_v8(sid, tokens, count, pos, false, false, nullptr) == KIMI_FAST_OK &&
         e.sync_engine_to_kda_slot(slot, e.stream_main) &&
         sched_v7_c1_finalize_step(e.sched, sid, nullptr, count, 1, 0, slot, e.stream_main) == SCHED_OK;
    if (!mesh_agree(e, ok, "partial page commit")) return false;
    e.prefill_chunk_committed(e.batch_seqs[sid], count);
    return true;
}

using Bytes = std::vector<uint8_t>;
bool append_device(Bytes& bytes, const void* src, size_t count) {
    const size_t begin = bytes.size();
    bytes.resize(begin + count);
    return cudaMemcpy(bytes.data() + begin, src, count, cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool read_working_root(KimiEngine& e, Bytes& bytes) {
    if (cudaStreamSynchronize(e.stream_main) != cudaSuccess) return false;
    for (size_t l = 0; l < e.kda_states.size(); ++l) {
        if (!append_device(bytes, e.kda_states[l], SCHED_KDA_STATE_FLOATS * sizeof(float)) ||
            !append_device(bytes, e.conv_hist[l], SCHED_KDA_CONV_ELEMS * 2ull)) return false;
    }
    return true;
}

// The owner reads the first 248 rows from the pre-existing page and the final eight from
// independent staging buffers. On reacquisition read both slices from the restored page table.
bool read_page_slice(KimiEngine& e, uint32_t sid, uint32_t lp, bool tail, bool staged, Bytes& bytes) {
    uint32_t gp, local;
    const auto* pt = sched_v7_get_seq_page_table_dev(e.sched, sid);
    if (!pt || cudaStreamSynchronize(e.stream_main) != cudaSuccess ||
        cudaMemcpy(&gp, pt + lp, sizeof(gp), cudaMemcpyDeviceToHost) != cudaSuccess ||
        gp >= 0x80000000u) return false;
    if (!sched_page_decode_local(gp, lp, e.cfg.rank, e.cfg.world_size, true, &local)) return true;
    if (local >= sched_v7_get_gpu_kv_pages_allocated(e.sched)) return false;
    const size_t count = tail ? 8 : SCHED_PAGE_TOKENS - 8;
    for (size_t l = 0; l < e.ctx_pools.size(); ++l) {
        const size_t row = (size_t(local) * e.ctx_pools.size() + l) * SCHED_PAGE_TOKENS +
                           (tail ? SCHED_PAGE_TOKENS - 8 : 0);
        const auto* mla = staged ? e.ctx_pools[l].d_stage_mla : sched_v7_get_mla_kv_slab(e.sched) + row * 576;
        const auto* dsa = staged ? e.ctx_pools[l].d_stage_dsa : sched_v7_get_dsa_kv_slab(e.sched) + row * KIMI_IDX_DIM;
        if (!append_device(bytes, mla, count * 576 * 2) ||
            !append_device(bytes, dsa, count * KIMI_IDX_DIM * 2)) return false;
    }
    return true;
}

bool check_suffix_checkpoint(KimiEngine& e, std::vector<uint32_t> prompt, uint32_t prefix) {
    prompt.resize(prefix + SCHED_PAGE_TOKENS + 8);
    for (size_t i = prefix; i < prompt.size(); ++i) prompt[i] = 4211 + (i - prefix) * 7;
    uint32_t sid, hit;
    const uint32_t end = prefix + SCHED_PAGE_TOKENS, lp = prefix >> SCHED_PAGE_SHIFT;
    if (e.acquire_local(prompt.data(), prompt.size(), 0, 8, sid, hit) || hit != prefix ||
        !prefill_partial_page(e, sid, prompt.data() + prefix, prefix)) return false;
    Bytes page, root, restored_page, restored_root;
    if (!mesh_agree(e, read_page_slice(e, sid, lp, false, false, page), "existing page rows")) return false;
    KimiBatchSeqResult r{};
    if (!mesh_agree(e, !e.step_local(sid, r) && !r.status && r.kv_pos == end &&
                    (r.flags & KIMI_BATCH_RES_PREFILLING), "boundary yield")) return false;
    bool ok = e.last_host_state.kv_len == end - 8 && e.last_host_state.accepted_count == 8 &&
              read_page_slice(e, sid, lp, true, true, page) && read_working_root(e, root);
    if (!mesh_agree(e, ok, "boundary state") ||
        !mesh_agree(e, !e.step_local(sid, r) && !r.status && r.num_tokens == 1, "boundary continuation")) return false;
    const auto next = r.tokens[0];
    if (e.release_local(sid) || e.acquire_local(prompt.data(), prompt.size(), 0, 8, sid, hit) || hit != end) return false;
    ok = restore_root(e, sid) && read_working_root(e, restored_root) && root == restored_root &&
         read_page_slice(e, sid, lp, false, false, restored_page) &&
         read_page_slice(e, sid, lp, true, false, restored_page) && page == restored_page;
    if (!mesh_agree(e, ok, "restored MLA/DSA page and KDA/conv checkpoint")) return false;
    if (!mesh_agree(e, !e.step_local(sid, r) && !r.status && r.num_tokens == 1 && r.tokens[0] == next,
                    "restored continuation")) return false;
    return e.release_local(sid) == 0;
}

bool check_suffix_mesh(KimiEngine& e, uint32_t prefix) {
    std::vector<uint32_t> prompt(prefix + 1);
    for (uint32_t i = 0; i < prefix; ++i) prompt[i] = 1000 + ((i * 73 + 17) % 40000);
    uint32_t sid, hit;
    if (e.acquire_local(prompt.data(), prompt.size(), 0, 1, sid, hit)) return false;
    KimiBatchSeqResult seed{};
    do {
        if (e.step_local(sid, seed) || seed.status) return false;
    } while (!seed.num_tokens);
    if (e.release_local(sid)) return false;
    for (uint32_t m : {1u, 4u, 8u, 16u}) {
        prompt.resize(prefix + m);
        for (unsigned j = 0; j < m; ++j) prompt[prefix + j] = 900 + 13 * j;
        for (float temp : {0.0f, 0.8f}) {
            if (!compare_suffix_head(e, prompt, prefix, temp)) return false;
        }
    }
    return check_suffix_checkpoint(e, prompt, prefix);
}
}  // namespace
#endif
