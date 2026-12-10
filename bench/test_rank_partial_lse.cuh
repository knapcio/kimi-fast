// Single-GPU six-rank comparison of the two C=1 attention paths after global DSA selection.
#pragma once
#include <chrono>

namespace lse_test {
constexpr uint32_t ranks = KIMI_TP_RANKS;
constexpr uint32_t width = KIMI_HEADS_TP6 * KIMI_KV_LATENT;
constexpr uint32_t page = SCHED_PAGE_TOKENS * CTX_V6_MLA_DIM;
static_assert(CTX_V6_MAX_TREE_M * width <= kimi::BatchExecArena::MAX_B * KIMI_HIDDEN);
constexpr uint32_t layers = 2u;
constexpr uint32_t stride = layers * page;

void require(bool ok, const char* operation) {
    if (!ok) {
        std::fprintf(stderr, "partial MLA test failed: %s\n", operation);
        std::exit(1);
    }
}
void checked(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}
template<typename T>
void upload(T* dst, const T* src, size_t count) {
    checked(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice));
}

// Independent, reproducible values for each physical key, feature, query head and row.
__global__ void fill_bf16(__nv_bfloat16* dst, uint32_t count, uint32_t seed) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t x = (i ^ seed) * 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    dst[i] = __float2bfloat16_rn(float(int(x >> 16) - 32768) / 16384.0f);
}

struct Rank {
    kimi::KimiEngine engine{};
    __nv_bfloat16* slab = nullptr;
    cudaGraphExec_t graphs[2]{};
    std::vector<uint32_t> gp;
    uint32_t* page_table = nullptr;
    uint32_t local_pages = 0, peak_tokens = 0, gather_bound = 0;

    __nv_bfloat16* stage(uint32_t layer) {
        // C=1 uses a pointer for each pool. Reverse the backing order to catch a batch-stride assumption.
        return engine.batch_arena.stage_mla + (layers - 1u - layer) * kimi::BatchExecArena::MAX_B * CTX_V6_MLA_DIM;
    }

    void init(CommV5SimMesh* mesh, uint32_t rank, uint32_t tokens, uint32_t rows) {
        auto& e = engine;
        auto& a = e.batch_arena;
        e.cfg.rank = rank;
        e.cfg.world_size = ranks;
        e.sharded_kv = true;
        e.rdma_enabled = true;
        e.comm_mem = kimi_comm_v5_sim_dev_mem(mesh, rank);
        checked(cudaStreamCreateWithFlags(&e.stream_main, cudaStreamNonBlocking));
        const uint32_t reserved = (tokens + rows + SCHED_PAGE_TOKENS - 1u) / SCHED_PAGE_TOKENS;
        local_pages = (reserved + ranks - 1u) / ranks + 2u;
        gp.resize(reserved);
        for (uint32_t lp = 0; lp < reserved; ++lp)
            gp[lp] = lp < 2u ? SCHED_PAGE_REPL_BIT | (local_pages - 1u - lp) : reserved - 1u - lp;
        // Put the last reserved page on rank 2, regardless of its logical index.
        std::swap(gp[reserved - 1u], gp[reserved - 3u]);
        checked(cudaMalloc(&page_table, reserved * sizeof(*page_table)));
        upload(page_table, gp.data(), reserved);
#if KIMI_REMOTE_KV_CACHE
        a.rkv_wanted = true;  // exercise the production cache as the reference
#endif
        require(a.alloc(ranks, layers, reserved), "batch scratch");
        const uint32_t scratch_rows = std::min<uint32_t>(rows, CTX_V6_MAX_TREE_M);
        require(ctx_v6_mla_scratch_init(scratch_rows, &e.mla_scratch) == KIMI_FAST_OK, "split-K scratch");
        checked(cudaMalloc(&slab, size_t(local_pages) * stride * sizeof(*slab)));
        const uint32_t n = local_pages * stride;
        fill_bf16<<<(n + 255u) / 256u, 256>>>(slab, n, rank + 41u);
        fill_bf16<<<rows * width / 256u, 256>>>(a.mla_q_abs, rows * width, 501u + rank);
        const uint32_t pe = rows * KIMI_HEADS_TP6 * KIMI_ROPE_DIM;
        fill_bf16<<<pe / 256u, 256>>>(a.mla_q_pe, pe, 902u + rank);
        checked(cudaMalloc(&e.d_ctx_stage_mla_ptrs, layers * sizeof(__nv_bfloat16*)));
        checked(cudaMalloc(&e.d_ctx_stage_dsa_ptrs, layers * sizeof(__nv_bfloat16*)));
        __nv_bfloat16* stages[layers];
        for (uint32_t l = 0; l < layers; ++l) {
            stages[l] = stage(l);
            fill_bf16<<<(rows * 576u + 255u) / 256u, 256>>>(stages[l], rows * 576u, 3007u + l);
        }
        upload(e.d_ctx_stage_mla_ptrs, stages, layers);
        checked(cudaMemset(e.d_ctx_stage_dsa_ptrs, 0, layers * sizeof(__nv_bfloat16*)));
        const uint32_t* table = page_table;
        upload(a.d_sched_pt_ptrs, &table, 1);
        checked(cudaMemset(a.dsa_loc_slots, 0xff, rows * KIMI_IDX_KEEP * sizeof(uint32_t)));
        checked(cudaMemset(a.dsa_loc_counts, 0, rows * sizeof(uint32_t)));
        checked(cudaMemset(a.d_kda_st, 0, sizeof(uint32_t)));
        checked(cudaGetLastError());
        e.mla_q_nope = a.mla_q_abs;
        e.mla_q_rope = a.mla_q_pe;
        e.mla_out_lat = a.mla_out;
        checked(cudaDeviceSynchronize());
        tables(rank, rows, tokens);
    }

    void tables(uint32_t rank, uint32_t rows, uint32_t tokens) {
        auto& a = engine.batch_arena;
        kimi::BatchStepGpuMeta meta{};
        meta.num_seqs = meta.s_cap = 1u;
        meta.kv_world = ranks;
        meta.kv_rank = rank;
        meta.row_count[0] = meta.b_cap = meta.total_rows = rows;
        meta.n_mla_total = layers;
        meta.max_lpt_pages = a.max_lpt_pages;
        meta.max_b_stride = kimi::BatchExecArena::MAX_B;
        meta.n_lp[0] = (tokens + SCHED_PAGE_TOKENS - 1u) / SCHED_PAGE_TOKENS;
        meta.prev_pos[0] = tokens;
        meta.need_dsa_seq[0] = 1u;
        meta.include_staged = rank == 0u;
        meta.uu_unique_cap = CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP;
#if KIMI_REMOTE_KV_CACHE
        meta.uu_unique_cap = a.rkv.rows_total;
        meta.c1_kv_epoch = 1u;
#endif
        a.h_staging->meta = meta;
        checked(cudaMemcpyAsync(a.d_step_meta, &a.h_staging->meta, sizeof(meta),
                                cudaMemcpyHostToDevice, engine.stream_main));
        engine.build_c1_sharded_descs(nullptr, layers, engine.stream_main);
        checked(cudaStreamSynchronize(engine.stream_main));
        kimi::C1OwnerCounts counts{};
        for (uint32_t lp = 0; lp < meta.n_lp[0]; ++lp) counts.add(gp[lp], lp, tokens, ranks);
        peak_tokens = counts.peak_tokens;
        gather_bound = counts.graph_bound(rows);
        if (rows == 16u && tokens == 65539u) require(gather_bound == 19456u, "32 AUX gather launches");
    }

    void select(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& counts,
                const std::vector<uint32_t>& positions) {
        auto& a = engine.batch_arena;
        upload(a.dsa_glb_slots, slots.data(), slots.size());
        upload(a.dsa_glb_pos, positions.data(), positions.size());
        upload(a.dsa_glb_counts, counts.data(), counts.size());
    }

    void capture(uint32_t rows, bool partial, uint32_t layer) {
        auto& e = engine;
        auto& a = e.batch_arena;
        cudaStream_t st = e.stream_main;
        checked(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        auto* base = slab + layer * page;
        auto* gd = a.d_batch_gath_descs + layer * SCHED_MAX_SEQS;
        if (rows > CTX_V6_MAX_TREE_M) {
            require(!e.uses_rank_partial_lse(rows), "wide gather dispatch");
            require(e.attend_wide_gathered_mla(base, stride, local_pages, gd, 0, 1, 0, rows,
                a.h_staging->meta.prev_pos[0], peak_tokens, true, st, &e.mla_scratch) == KIMI_FAST_OK, "wide gather");
        } else if (partial) {
            require(e.uses_rank_partial_lse(rows), "narrow partial dispatch");
            require(e.attend_c1_selected_mla(base, stride, layer, rows, st) == KIMI_FAST_OK, "owner partials");
        } else {
#if KIMI_REMOTE_KV_CACHE
            checked(e.launch_uu_delta_kv(base, stride, local_pages, rows, a.dsa_glb_slots,
                                         a.dsa_glb_counts, gather_bound, layer, st));
#else
            e.launch_uu_and_compact_kv(base, stride, local_pages, 0, rows, 0, a.dsa_glb_slots,
                                       a.dsa_glb_counts, nullptr, gather_bound, true, a.gathered_kv, st);
#endif
            require(ctx_v6_mla_attend_gathered_batched(gd, a.d_row_seq_map, 1u, rows,
                KIMI_IDX_KEEP, &e.mla_scratch, a.mla_q_abs, a.mla_q_pe, a.norm_bf16, st)
                == KIMI_FAST_OK, "gathered attention");
        }
        cudaGraph_t graph{};
        checked(cudaStreamEndCapture(st, &graph));
        checked(cudaGraphInstantiate(&graphs[partial], graph, 0));
        checked(cudaGraphDestroy(graph));
        checked(cudaGraphUpload(graphs[partial], st));
        checked(cudaStreamSynchronize(st));
    }

    ~Rank() {
        for (auto graph : graphs) if (graph) cudaGraphExecDestroy(graph);
        ctx_v6_mla_scratch_free(&engine.mla_scratch);
        cudaFree(engine.d_ctx_stage_mla_ptrs);
        cudaFree(engine.d_ctx_stage_dsa_ptrs);
        cudaFree(page_table);
        cudaFree(slab);
    }
};

// Consecutive selections share most of their keys. The short case also exercises empty owners,
// a staged-only row, an invalid slot among counted entries, and a completely empty selection.
void selection(uint32_t rows, uint32_t tokens, uint32_t variant, bool edges,
               std::vector<uint32_t>& slots, std::vector<uint32_t>& counts) {
    for (uint32_t row = 0; row < rows; ++row) {
        counts[row] = edges ? (row == 0 ? 0u : (row == 1 ? 1u : 128u)) : KIMI_IDX_KEEP;
        for (uint32_t k = 0; k < counts[row]; ++k) {
            const uint32_t j = (k + 37u * row + variant * 349u) % tokens;
            uint32_t slot = uint32_t(uint64_t(j) * 257u % tokens);
            if (edges) slot = k;
            if (k + 1u == counts[row]) slot = CTX_V6_STAGED_BIT | row;
            if (k == 7u) slot = CTX_V6_INVALID_SLOT;
            slots[row * KIMI_IDX_KEEP + k] = slot;
        }
    }
}

double replay(Rank* group, bool partial, CommV5SimMesh* mesh) {
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < ranks; ++r)
        checked(cudaGraphLaunch(group[r].graphs[partial], group[r].engine.stream_main));
    for (uint32_t r = 0; r < ranks; ++r) checked(cudaStreamSynchronize(group[r].engine.stream_main));
    const auto end = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < ranks; ++r) require(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "transport");
    return std::chrono::duration<double, std::micro>(end - start).count();
}

void shape(CommV5SimMesh* mesh, uint32_t rows, uint32_t tokens, bool edges) {
    std::unique_ptr<Rank[]> group(new Rank[ranks]);
    for (uint32_t r = 0; r < ranks; ++r) group[r].init(mesh, r, tokens, rows);
    checked(cudaDeviceSynchronize());
    for (uint32_t r = 0; r < ranks; ++r) {
        group[r].capture(rows, false, rows % layers);
        group[r].capture(rows, true, rows % layers);
    }
    std::vector<double> timings[2];
    std::vector<uint32_t> slots(rows * KIMI_IDX_KEEP, CTX_V6_INVALID_SLOT), counts(rows);
    std::vector<__nv_bfloat16> actual(rows * width), ref(rows * width);
    std::vector<__nv_bfloat16> previous[2];
    for (auto& v : previous) v.resize(ranks * actual.size());
    float max_err = 0;
    for (uint32_t rep = 0; rep < 18; ++rep) {
        selection(rows, tokens, rep % 2, edges, slots, counts);
        auto positions = slots;
        for (auto& pos : positions)
            if (pos != CTX_V6_INVALID_SLOT && (pos & CTX_V6_STAGED_BIT)) pos = tokens + (pos & ~CTX_V6_STAGED_BIT);
        for (uint32_t r = 0; r < ranks; ++r) {
            auto& a = group[r].engine.batch_arena;
            group[r].select(slots, counts, positions);
            checked(cudaMemset(a.mla_out, 0xff, actual.size() * sizeof(actual[0])));
            checked(cudaMemset(a.norm_bf16, 0xff, ref.size() * sizeof(ref[0])));
        }
        checked(cudaDeviceSynchronize());
        for (uint32_t i = 0; i < 2; ++i) {
            const bool partial = (i ^ rep) & 1u;
            const double us = replay(group.get(), partial, mesh);
            if (rep >= 3) timings[partial].push_back(us);
        }
        for (uint32_t r = 0; r < ranks; ++r) {
            auto& a = group[r].engine.batch_arena;
            checked(cudaMemcpy(actual.data(), a.mla_out, actual.size() * 2u, cudaMemcpyDeviceToHost));
            checked(cudaMemcpy(ref.data(), a.norm_bf16, ref.size() * 2u, cudaMemcpyDeviceToHost));
            auto* prior = previous[rep % 2].data() + r * actual.size();
            if (rep < 2) std::memcpy(prior, actual.data(), actual.size() * sizeof(*prior));
            else require(std::memcmp(prior, actual.data(), actual.size() * sizeof(*prior)) == 0,
                         "non-reproducible partial output");
            for (size_t j = 0; j < ref.size(); ++j) {
                const float target = __bfloat162float(ref[j]);
                const float err = std::fabs(__bfloat162float(actual[j]) - target);
                if (!(err <= 4e-6f + 0.008f * std::fabs(target))) {
                    std::fprintf(stderr, "M=%u pass=%u rank=%u element=%zu gathered=%g partial=%g\n",
                                 rows, rep, r, j, target, __bfloat162float(actual[j]));
                    require(false, "attention error");
                }
                max_err = std::max(max_err, err);
            }
        }
    }
    for (auto& t : timings) std::sort(t.begin(), t.end());
    std::printf("M=%u kv=%u edge=%d gather_kernels=%u gathered_us=%.1f partial_us=%.1f max_abs=%g\n",
                rows, tokens, int(edges), (group[0].gather_bound + 607u) / 608u, timings[0][7], timings[1][7], max_err);
}

// Four equally weighted keys. Summing the ancestor's small value on rank 0 loses it
// against +2^25 before rank 1 contributes -2^25. Its reserved page belongs to rank 2.
void commit_parity(CommV5SimMesh* mesh, uint32_t layer) {
    constexpr uint32_t tokens = 9u * SCHED_PAGE_TOKENS;
    std::unique_ptr<Rank[]> group(new Rank[ranks]);
    std::vector<uint32_t> slots(2u * KIMI_IDX_KEEP, CTX_V6_INVALID_SLOT), positions = slots;
    const uint32_t keys[] = {0u, SCHED_PAGE_TOKENS, CTX_V6_STAGED_BIT, CTX_V6_STAGED_BIT | 1u};
    const uint32_t pos[] = {0u, SCHED_PAGE_TOKENS, tokens, tokens + 1u};
    std::copy_n(keys, 4, slots.begin() + KIMI_IDX_KEEP);
    std::copy_n(pos, 4, positions.begin() + KIMI_IDX_KEEP);
    for (uint32_t r = 0; r < ranks; ++r) {
        Rank& g = group[r];
        g.init(mesh, r, tokens, 2u);
        auto& a = g.engine.batch_arena;
        checked(cudaMemset(a.mla_q_abs, 0, 2u * width * sizeof(__nv_bfloat16)));
        checked(cudaMemset(a.mla_q_pe, 0, 2u * KIMI_HEADS_TP6 * KIMI_ROPE_DIM * sizeof(__nv_bfloat16)));
        for (uint32_t l = 0; l < layers; ++l) {
            std::vector<__nv_bfloat16> ancestor(CTX_V6_MLA_DIM, __float2bfloat16_rn(float(l + 1u)));
            upload(g.stage(l), ancestor.data(), ancestor.size());
            checked(cudaMemset(g.stage(l) + CTX_V6_MLA_DIM, 0, CTX_V6_MLA_DIM * sizeof(__nv_bfloat16)));
            if (r < 2u) {
                std::vector<__nv_bfloat16> big(CTX_V6_MLA_DIM, __float2bfloat16_rn(r ? -33554432.f : 33554432.f));
                const auto phys = sched_page_local_index(g.gp[r], ranks);
                upload(g.slab + phys * stride + l * page, big.data(), big.size());
            }
        }
        g.select(slots, {0u, 4u}, positions);
        g.capture(2u, true, layer);
    }
    checked(cudaDeviceSynchronize());
    replay(group.get(), true, mesh);
    std::vector<__nv_bfloat16> before(ranks * width), after(width);
    for (uint32_t r = 0; r < ranks; ++r) {
        Rank& g = group[r];
        auto& e = g.engine;
        checked(cudaMemcpy(before.data() + r * width, e.mla_out_lat + width, width * sizeof(after[0]),
                           cudaMemcpyDeviceToHost));
        kimi::launch_c1_commit_staged_kv_to_sched(e.d_ctx_stage_mla_ptrs, nullptr, e.batch_arena.d_kda_st,
            g.page_table, tokens, 1u, layers, ranks, r, g.local_pages,
#if KIMI_MLA_LOCAL_MIRROR
            nullptr,  // no local MLA mirror in this replay
#endif
            g.slab, nullptr, e.stream_main);
        checked(cudaStreamSynchronize(e.stream_main));
        checked(cudaMemset(g.stage(layer), 0, CTX_V6_MLA_DIM * sizeof(__nv_bfloat16)));
        g.tables(r, 1u, tokens + 1u);
        const uint32_t committed[] = {0u, SCHED_PAGE_TOKENS, tokens, CTX_V6_STAGED_BIT};
        std::copy_n(committed, 4, slots.begin());
        std::copy_n(pos, 4, positions.begin());
        g.select(slots, {4u}, positions);
        checked(cudaGraphExecDestroy(g.graphs[true]));
        g.capture(1u, true, layer);
    }
    checked(cudaDeviceSynchronize());
    replay(group.get(), true, mesh);
    for (uint32_t r = 0; r < ranks; ++r) {
        checked(cudaMemcpy(after.data(), group[r].engine.mla_out_lat, width * sizeof(after[0]), cudaMemcpyDeviceToHost));
        require(std::memcmp(before.data() + r * width, after.data(), width * sizeof(after[0])) == 0,
                "descendant differs after committing its ancestor");
        for (auto v : after) require(__bfloat162float(v) == float(layer + 1u) * 0.25f, "owner or layer mismatch");
    }
    std::printf("layer=%u staged-to-committed parity passed\n", layer);
}

// Each row selects one KV. Check every head against that row's value, including
// remote committed keys and staged nodes in the second 16-row wave.
void wide_fallback(CommV5SimMesh* mesh) {
    constexpr uint32_t rows = 32u, tokens = 4097u, layer = 1u;
    std::unique_ptr<Rank[]> group(new Rank[ranks]);
    std::vector<uint32_t> slots(rows * KIMI_IDX_KEEP, CTX_V6_INVALID_SLOT), counts(rows, 1u);
    for (uint32_t row = 0; row < rows; ++row)
        slots[row * KIMI_IDX_KEEP] = row % 2u ? CTX_V6_STAGED_BIT | row : (2u + row % ranks) * SCHED_PAGE_TOKENS + row;
    for (uint32_t r = 0; r < ranks; ++r) {
        group[r].init(mesh, r, tokens, rows);
        group[r].select(slots, counts, slots);
        group[r].capture(rows, false, layer);
    }
    checked(cudaDeviceSynchronize());
    replay(group.get(), false, mesh);
    std::vector<__nv_bfloat16> expected(rows * KIMI_KV_LATENT), actual(rows * width);
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t lp = 2u + row % ranks;
        const uint32_t gp = group[0].gp[lp];
        const auto owner = sched_page_owner(gp, lp, ranks);
        const auto phys = sched_page_local_index(gp, ranks);
        const auto* src = row % 2u ? group[0].stage(layer) : group[owner].slab + phys * stride + layer * page;
        checked(cudaMemcpy(expected.data() + row * KIMI_KV_LATENT, src + row * CTX_V6_MLA_DIM,
                           KIMI_KV_LATENT * sizeof(expected[0]), cudaMemcpyDeviceToHost));
    }
    for (uint32_t r = 0; r < ranks; ++r) {
        checked(cudaMemcpy(actual.data(), group[r].engine.mla_out_lat, actual.size() * sizeof(actual[0]),
                           cudaMemcpyDeviceToHost));
        for (uint32_t row = 0; row < rows; ++row)
            for (uint32_t h = 0; h < KIMI_HEADS_TP6; ++h)
                require(std::memcmp(actual.data() + row * width + h * KIMI_KV_LATENT,
                    expected.data() + row * KIMI_KV_LATENT, KIMI_KV_LATENT * sizeof(actual[0])) == 0,
                    "wide gathered value");
    }
    std::puts("M=32 wide gathered fallback passed");
}

int run() {
    CommV5SimMesh* mesh = nullptr;
    require(kimi_comm_v5_sim_create(ranks, 1024u * 1024u, 0u, COMM_V5_DEFAULT_SINGLE_RAIL,
                                    &mesh) == COMM_V5_OK, "six-rank simulation");
    for (uint32_t l = 0; l < layers; ++l) commit_parity(mesh, l);
    wide_fallback(mesh);
    for (uint32_t m = 1; m <= CTX_V6_MAX_TREE_M; ++m)
        shape(mesh, m, (m & 1u) ? 2311u : 65539u, false);
    shape(mesh, 4u, 4097u, true);
    kimi_comm_v5_sim_destroy(mesh);
    return 0;
}
}  // namespace lse_test
