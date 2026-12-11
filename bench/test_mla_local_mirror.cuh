// One physical GPU, six independent streams and the in-process comm_v5 mesh.
#include <thread>

namespace mirror_test {
namespace mirror = kimi::mla_mirror;
constexpr uint32_t ranks = 6, layers = 2, keep = KIMI_IDX_KEEP, max_rows = kimi::BatchExecArena::MAX_B;
constexpr uint32_t page = SCHED_PAGE_TOKENS, width = 576, heads = 16, latent = 512;
constexpr uint32_t long_context = 65536u;
constexpr uint32_t table_pages = std::max(mirror::capacity, long_context) / page + 1u;
constexpr uint64_t stride = uint64_t(layers) * page * width;
constexpr uint32_t tree_path[] = {7, 1, 3};

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "[mla-mirror-test] %s\n", message);
        std::exit(1);
    }
}
void checked(cudaError_t status) { require(status == cudaSuccess, cudaGetErrorString(status)); }
void upload(void* dst, const void* src, size_t bytes) {
    checked(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    checked(cudaStreamSynchronize(nullptr));  // main uses a nonblocking stream
}
void download(void* dst, const void* src, size_t bytes) { checked(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost)); }

uint16_t value(uint32_t rank, uint32_t index, uint32_t seed) {
    uint32_t x = (index ^ (rank * 0x9e3779b9u) ^ seed) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return uint16_t(0x3c00u | ((x >> 16) & 0x81ffu));
}

// Supply repeatable post-DSA inputs to both real C1 layers. The graph still records the
// serving union, transport, descriptor and attention launches for each layer.
struct SelectionFixture {
    kimi::KimiEngine* engine;
    uint32_t layer{};
};
thread_local SelectionFixture* selecting = nullptr;

extern "C" decltype(ctx_v6_dsa_merge_ranks_topk) __real_ctx_v6_dsa_merge_ranks_topk;
extern "C" KimiFastStatus __wrap_ctx_v6_dsa_merge_ranks_topk(
    const float* scores, const uint32_t* positions, const uint32_t* slots, const uint32_t* counts,
    uint32_t m, uint32_t world, uint32_t k, uint32_t* out_slots, uint32_t* out_pos,
    float* out_scores, uint32_t* out_counts, cudaStream_t st) {
    if (!selecting) return __real_ctx_v6_dsa_merge_ranks_topk(scores, positions, slots, counts, m, world, k,
                                                              out_slots, out_pos, out_scores, out_counts, st);
    auto& e = *selecting->engine;
    auto& ba = e.batch_arena;
    const auto l = selecting->layer++;
    require(l < layers && out_slots == ba.dsa_glb_slots && out_counts == ba.dsa_glb_counts, "C1 layer inputs");
    const size_t query_bytes = size_t(m) * heads * latent * 2u;
    if (l) checked(cudaMemcpyAsync(ba.mla_out, e.mla_out_lat, query_bytes, cudaMemcpyDeviceToDevice, st));
    checked(cudaMemsetAsync(e.mla_out_lat, 0xff, query_bytes, st));
    checked(cudaMemcpyAsync(e.mla_q_nope, ba.mla_q_abs, query_bytes, cudaMemcpyDeviceToDevice, st));
    checked(cudaMemcpyAsync(e.mla_q_rope, ba.mla_q_pe, m * heads * 64u * 2u, cudaMemcpyDeviceToDevice, st));
    checked(cudaMemcpyAsync(e.ctx_pools[l].d_stage_mla, ba.stage_mla + l * max_rows * width, m * width * 2u,
                            cudaMemcpyDeviceToDevice, st));
    // A skipped fallback gather cannot inherit counts from the reference, previous layer or previous step.
    checked(cudaMemsetAsync(ba.uu_row_out_cnts, 0, m * sizeof(uint32_t), st));
    return KIMI_FAST_OK;
}

struct Rank {
    kimi::KimiEngine engine{};
    KimiFastHandle handle{&engine};
    uint32_t sid{}, local_pages{}, table[table_pages]{};
    __nv_bfloat16 *slab{}, *ref{};
    cudaEvent_t begin{}, end{};
    cudaGraphExec_t serving[2]{}, attention[2]{};
    bool observed_mirror{};
    uint8_t* weights{};
#if KIMI_MLA_MIRROR_COMPACT
    __nv_bfloat16* idle_prefill{};
#endif

    void init_model() {
        // Both dense MLA blocks share read-only zero projection weights. The largest matrix is the dense FFN.
        constexpr size_t weight_bytes = 5632ull * KIMI_HIDDEN;
        checked(cudaMalloc(&weights, weight_bytes));
        checked(cudaMemset(weights, 0, weight_bytes));
        engine.num_layers = layers;
        engine.layers.resize(layers);
        for (auto& l : engine.layers) {
            l.is_mla = l.is_dense_ffn = true;
            l.w_qa = l.s_qa = l.w_qb = l.s_qb = l.w_kva = l.s_kva = l.w_g = l.s_g = weights;
            l.w_o = l.s_o = l.w_dense_gate = l.s_dense_gate = l.w_dense_up = l.s_dense_up = weights;
            l.w_dense_down = l.s_dense_down = weights;
            l.w_idx_wq = l.s_idx_wq = l.w_idx_wk = l.s_idx_wk = l.w_idx_w = l.s_idx_w = weights;
            l.idx_knorm_w = l.idx_knorm_b = reinterpret_cast<__nv_bfloat16*>(weights);
            l.attn_res_norm = l.attn_res_proj = l.input_ln = l.mlp_res_norm = l.mlp_res_proj =
                l.post_attn_ln = l.kv_b_bf16 = l.q_norm = l.kv_norm = reinterpret_cast<__nv_bfloat16*>(weights);
        }
        require(engine.alloc_activations_and_state(8u * page), "reduced model allocation");
    }

    void init(CommV5SimMesh* mesh, uint32_t rank) {
        SchedConfig cfg{};
        cfg.rank = rank;
        cfg.world_size = ranks;
        cfg.num_kda_layers = cfg.max_seqs = cfg.allocate_gpu_slabs = 1;
        cfg.num_mla_layers = layers;
        cfg.max_seq_pages = table_pages;
        cfg.max_batch_rows = max_rows;
        cfg.kv_precision = SCHED_KV_BF16_EXACT;
        cfg.kda_slab_slots = 4;
        cfg.kv_phys_pages = table_pages + ranks;
        cfg.repl_kv_pages = 8;
        cfg.usable_mem_bytes = 8ull << 30;
        require(sched_v7_init(&cfg, &engine.sched) == SCHED_OK, "scheduler allocation");
        local_pages = sched_v7_get_gpu_kv_pages_allocated(engine.sched);
        slab = sched_v7_get_mla_kv_slab(engine.sched);
        engine.cfg.rank = rank;
        engine.cfg.world_size = ranks;
        engine.sharded_kv = engine.rdma_enabled = true;
        engine.max_context_tokens = cfg.max_seq_pages * page;
        engine.max_seq_pages = cfg.max_seq_pages;
        engine.max_concurrency = 1;
        engine.comm_mem = kimi_comm_v5_sim_dev_mem(mesh, rank);
        checked(cudaStreamCreateWithFlags(&engine.stream_main, cudaStreamNonBlocking));
        init_model();
        engine.reserve_mirror_host_state();
        require(engine.ensure_batch_arena_ready(), "batch arena allocation");
        // Wide verification uses up to 64 staged rows. Share this test's descriptor prologue with C1.
        __nv_bfloat16* stage[layers];
        for (uint32_t l = 0; l < layers; ++l) {
            auto& pool = engine.ctx_pools[l];
            checked(cudaFree(pool.d_stage_mla));
            checked(cudaMalloc(&pool.d_stage_mla, max_rows * width * sizeof(*pool.d_stage_mla)));
            stage[l] = pool.d_stage_mla;
        }
        upload(engine.d_ctx_stage_mla_ptrs, stage, sizeof(stage));
        checked(cudaMalloc(&engine.d_state, sizeof(KimiStepState)));
        checked(cudaMallocHost(&engine.h_pinned_depths, 16u * sizeof(uint32_t)));
        checked(cudaEventCreate(&engine.ev_state_dma));
        checked(cudaMalloc(&ref, max_rows * heads * latent * sizeof(*ref)));
        checked(cudaEventCreate(&begin));
        checked(cudaEventCreate(&end));
    }

    void stage(uint32_t seed, bool wide) {
        auto& ba = engine.batch_arena;
        std::vector<uint16_t> input(max_rows * width);
        for (uint32_t l = 0; l < layers; ++l) {
            for (uint32_t i = 0; i < input.size(); ++i) input[i] = value(l, i, seed);
            upload(ba.mla_kva, input.data(), input.size() * 2u);
            upload(ba.kv_normed, input.data() + width, latent * 2u);
            auto& pool = engine.ctx_pools[l];
            if (wide) {
                kimi::launch_mla_kv_norm_append(ba.mla_kva, ba.kv_normed, nullptr, 0, 0, nullptr, max_rows,
                                                engine.stream_main, pool.d_stage_mla);
            } else {
                require(ctx_v6_mla_stage_kv(&pool, ba.mla_kva, ba.kv_normed, 16, engine.stream_main) == KIMI_FAST_OK,
                        "C1 MLA staging");
            }
            checked(cudaMemcpyAsync(ba.stage_mla + l * max_rows * width, pool.d_stage_mla,
                                    (wide ? max_rows : 16u) * width * 2u, cudaMemcpyDeviceToDevice, engine.stream_main));
            checked(cudaStreamSynchronize(engine.stream_main));
        }
    }

    void read_table(uint32_t n) {
        uint32_t pages;
        require(sched_v7_get_seq_pages_host(engine.sched, sid, table, table_pages, &pages) == SCHED_OK &&
                pages >= (n + page - 1) / page, "committed page table");
    }

    std::vector<uint16_t> input_rows(uint32_t l, uint32_t pos, uint32_t count, uint32_t seed) const {
        std::vector<uint16_t> rows(count * width);
        for (uint32_t j = 0; j < rows.size(); ++j) rows[j] = value(l, pos * width + j, seed);
        return rows;
    }

    void write_head(uint32_t n, uint32_t seed) {
        for (uint32_t l = 0; l < layers; ++l) {
            const auto rows = input_rows(l, 0, n, seed);
            upload(engine.ctx_pools[l].d_mla_pages, rows.data(), rows.size() * 2u);
            checked(cudaMemsetAsync(engine.ctx_pools[l].d_dsa_pages, 0, n * KIMI_IDX_DIM * 2u, engine.stream_main));
        }
        require(engine.sync_ctx_pools_range_to_sched(sid, 0, n, engine.stream_main), "replicated prefill copy");
        checked(cudaStreamSynchronize(engine.stream_main));
        for (uint32_t pos = 0; pos < n; pos += page) {
            require(table[pos / page] & SCHED_PAGE_REPL_BIT, "expected replicated page");
            for (uint32_t l = 0; l < layers; ++l) {
                const auto rows = input_rows(l, pos, std::min(n - pos, page), seed);
                std::vector<uint16_t> actual(rows.size());
                download(actual.data(), physical(l, pos), actual.size() * 2u);
                require(actual == rows, "replicated head differs from prefill input");
            }
        }
    }

    void write_first_tail(uint32_t pos, uint32_t seed) {
        require(!(table[pos / page] & SCHED_PAGE_REPL_BIT), "expected first sharded page");
        for (uint32_t l = 0; l < layers; ++l) {
            const auto row = input_rows(l, pos, 1, seed);
            upload(engine.ctx_pools[l].d_stage_mla + tree_path[0] * width, row.data(), row.size() * 2u);
        }
        auto& ba = engine.batch_arena;
        upload(ba.d_toks, tree_path, sizeof(tree_path[0]));
        kimi::launch_c1_commit_staged_kv_to_sched(engine.d_ctx_stage_mla_ptrs, nullptr, ba.d_toks,
                sched_v7_get_seq_page_table_dev(engine.sched, sid), pos, 1, layers, ranks, engine.cfg.rank,
                local_pages, nullptr, slab, nullptr, engine.stream_main);
    }

    void seed_shards(uint32_t pos, uint32_t n, uint32_t seed) {
        while (pos < n) {
            const uint32_t lp = pos / page, count = std::min(n - pos, page - pos % page);
            require(!(table[lp] & SCHED_PAGE_REPL_BIT), "expected sharded tail");
            if (sched_page_owner(table[lp], lp, ranks) == engine.cfg.rank) {
                for (uint32_t l = 0; l < layers; ++l) {
                    const auto rows = input_rows(l, pos, count, seed);
                    upload(physical(l, pos), rows.data(), rows.size() * 2u);
                }
            }
            pos += count;
        }
    }

    void acquire(uint32_t n, uint32_t seed, bool replicated_head) {
        const uint32_t prompt_len = replicated_head ? std::min(n, 8u * page) : n;
        std::vector<uint32_t> tokens(n, seed);
        uint32_t hit, slot, sync;
        require(kimi_fast_seq_acquire(&handle, tokens.data(), prompt_len, seed, 0.f, 1.f, n - prompt_len + 64u,
                                      &sid, &hit) == 0 && sid == 0u && hit == 0u, "fresh sequence in the same slot");
        auto st = engine.stream_main;
        checked(cudaMemsetAsync(slab, 0xff, local_pages * stride * 2u, st));
        checked(cudaMemsetAsync(sched_v7_get_dsa_kv_slab(engine.sched), 0,
                                size_t(local_pages) * layers * page * KIMI_IDX_DIM * 2u, st));
        require(sched_v7_c1_prepare_step(engine.sched, sid, prompt_len, 1, 0, &slot, &sync, st) == SCHED_OK,
                "reserve prompt");
        checked(cudaStreamSynchronize(st));
        read_table(prompt_len);
        if (replicated_head) write_head(prompt_len, seed);
        else seed_shards(0, prompt_len, seed);
        require(sched_v7_c1_finalize_step(engine.sched, sid, nullptr, prompt_len, 1, 0, slot, st) == SCHED_OK,
                "commit prompt");
        if (prompt_len < n) {
            require(sched_v7_c1_prepare_step(engine.sched, sid, n, 0, 0, &slot, &sync, st) == SCHED_OK, "reserve tail");
            read_table(n);
            write_first_tail(prompt_len, seed);
            seed_shards(prompt_len + 1, n, seed);
            require(sched_v7_c1_finalize_step(engine.sched, sid, tokens.data() + prompt_len, n - prompt_len, 0, 0,
                                              slot, st) == SCHED_OK, "commit tail");
        }
        checked(cudaStreamSynchronize(st));
        std::vector<uint16_t> queries(max_rows * heads * latent);
        for (uint32_t i = 0; i < queries.size(); ++i) queries[i] = value(engine.cfg.rank, i, 19);
        upload(engine.batch_arena.mla_q_abs, queries.data(), queries.size() * 2u);
        upload(engine.batch_arena.mla_q_pe, queries.data(), max_rows * heads * 64u * 2u);
        stage(seed, false);
    }

    void pass(uint32_t n, bool candidate, uint32_t m) {
        const bool direct = candidate && mirror::in_window(n);
#if KIMI_MLA_MIRROR_COMPACT
        // SimMesh has no control sockets. Supply the result of a successful tier-1 borrow.
        if (direct && n > mirror::base_capacity && !idle_prefill) {
            checked(cudaMalloc(&idle_prefill, mirror::full_bytes(layers)));
            engine.batch_arena.mirror_hi = idle_prefill;
        }
#endif
        KimiStepState state{};
        state.kv_len = n;
        state.active_rows = m;
        for (uint32_t r = 0; r < m; ++r) {
            state.positions[r] = n + r;
            state.tree_parent[r] = int(r) - 1;
            state.ancestor_mask[r] = (2u << r) - 1u;
        }
        select(n, m, 0);
        const auto captures = engine.c1_graph_stats.captures;
        SelectionFixture fixture{&engine};
        selecting = &fixture;
        upload(engine.d_state, &state, sizeof(state));
        auto launch = [&] {
            require(engine.run_dynamic_ctx_v6_sharded_pass(sid, state, false) == KIMI_FAST_OK, "C1 sharded pass");
        };
        if (candidate) {
            auto step = engine.begin_mirror_step(sid, nullptr);
            launch();
            step.finish(true);
        } else {
            launch();
        }
        selecting = nullptr;
        require(fixture.layer == (engine.c1_graph_stats.captures != captures ? layers : 0u), "C1 layer count");
        checked(cudaStreamSynchronize(engine.stream_main));
        for (uint32_t l = 0; l < layers; ++l) {
            CtxV6BatchGatheredSeqDesc desc{};
            auto& ba = engine.batch_arena;
            download(&desc, ba.d_batch_gath_descs + l * SCHED_MAX_SEQS, sizeof(desc));
#if KIMI_REMOTE_KV_CACHE
            if (candidate && n > mirror::capacity) {
                constexpr uint32_t cache_rows = layers * 6144u;
                require(ba.rkv.layers == layers && ba.rkv.rows_total == kimi::rkv::kUniqueRows + cache_rows &&
                        desc.committed_kv_len == ba.rkv.rows_total, "fallback lost addressable delta-cache rows");
                if (m == 4u) {
                    // This fixture's four overlapping selections fit in the pool.
                    kimi::rkv::LayerHdr hdr{};
                    download(&hdr, ba.rkv.hdr + l, sizeof(hdr));
                    require(hdr.n > 0u && hdr.epoch == engine.c1_pass_state.epoch, "fallback skipped delta plan");
                }
            }
#endif
            require(desc.d_kv_base == (direct ? ba.mirror + l * ba.mirror_layer_elems() : ba.gathered_kv) &&
                    desc.d_topk_slots == (direct ? ba.dsa_glb_slots : ba.uu_remap_slots) &&
                    desc.d_topk_counts == (direct ? ba.dsa_glb_counts : ba.uu_row_out_cnts) &&
                    desc.d_stage_mla == engine.ctx_pools[l].d_stage_mla, "replayed attention descriptor");
        }
        // last_use identifies the executable that was actually selected on this pass.
        for (const auto& entry : engine.batch_graphs) {
            if (entry.last_use != engine.batch_graph_tick) continue;
            require(bool(entry.key.flags_bits & (1u << 13u)) == direct, "C1 cache selected wrong descriptor graph");
            if (candidate && n > mirror::capacity) {
                require(!(entry.key.flags_bits & (1u << 14u)) &&
                        bool(entry.key.flags_bits & (1u << 12u)) == kimi::rkv::kEnabled,
                        "out-of-window graph selected wrong gather");
#if KIMI_MLA_MIRROR_COMPACT
                require(!engine.batch_arena.needs_mirror_hi_release(), "tier 1 still active after fallback");
#endif
            }
#if !KIMI_MLA_LOCAL_MIRROR_CHECK && !KIMI_REMOTE_KV_CACHE_CHECK
            if (direct) require(entry.key.max_own_bkt == 0u, "mirror graph varies with gather bound");
#endif
            require(engine.batch_arena.mirror_state.len == (direct ? n : 0u), "materialized prefix length");
            serving[candidate] = entry.exec;
            return;
        }
        require(false, "C1 graph missing");
    }

    __nv_bfloat16* physical(uint32_t l, uint32_t pos) const {
        return slab + sched_page_local_index(table[pos / page], ranks) * stride + (l * page + pos % page) * width;
    }

    void check_prefix(uint32_t n, uint32_t seed) {
        std::vector<uint16_t> data(size_t(n) * width);
        for (uint32_t l = 0; l < layers; ++l) {
            download(data.data(), engine.batch_arena.mirror + l * engine.batch_arena.mirror_layer_elems(), data.size() * 2u);
            for (uint32_t pos = 0; pos < n; ++pos) {
                for (uint32_t j = 0; j < width; ++j)
                    require(data[pos * width + j] == value(l, pos * width + j, seed), "stale or misplaced cold row");
            }
        }
    }

    void reserve_append(uint32_t end_pos) {
        uint32_t slot, sync, np;
        require(sched_v7_c1_prepare_step(engine.sched, sid, end_pos, 0, 0, &slot, &sync, engine.stream_main) == SCHED_OK &&
                sched_v7_get_seq_pages_host(engine.sched, sid, table, table_pages, &np) == SCHED_OK &&
                np >= (end_pos + page - 1) / page, "reserve append");
    }

    void commit(uint32_t start, uint32_t count, bool wide) {
        auto& ba = engine.batch_arena;
        auto st = engine.stream_main;
        auto ticket = engine.begin_mirror_step(sid, nullptr);
        if (wide) engine.touch_c1_work();
        require(ba.mirror_state.len == start && engine.prepare_mirror(start) == KIMI_FAST_OK, "continue warm prefix");
        if (wide) {
            uint32_t indices[max_rows], pages[max_rows], offsets[max_rows];
            for (uint32_t i = 0; i < count; ++i) {
                indices[i] = i;
                pages[i] = table[(start + i) / page];
                offsets[i] = (start + i) % page;
            }
            upload(ba.d_dsa_sr, indices, count * 4);
            upload(ba.d_dsa_pg, pages, count * 4);
            upload(ba.d_dsa_off, offsets, count * 4);
            require(sched_v7_launch_batched_all_mla_dsa_kv_write(engine.sched, ba.stage_mla, nullptr, max_rows,
                    ba.d_dsa_sr, ba.d_dsa_pg, ba.d_dsa_off, count, 1u, st) == SCHED_OK, "wide accepted writes");
            checked(engine.append_copy_mirror(sid, start, count, layers, st));
        } else {
            upload(ba.d_toks, tree_path, sizeof(tree_path));
            require(ba.mirror_state.append(engine.c1_pass_state, sid, ba.mirror_cap, start, count), "cold tree append");
            kimi::launch_c1_commit_staged_kv_to_sched(engine.d_ctx_stage_mla_ptrs, nullptr, ba.d_toks,
                sched_v7_get_seq_page_table_dev(engine.sched, sid), start, count, layers, ranks, engine.cfg.rank,
                local_pages, ba.mirror, slab, nullptr, st, ba.mirror_cap);
        }
        uint32_t tokens[max_rows]{};
        require(sched_v7_c1_finalize_step(engine.sched, sid, tokens, count, 0, 0, SCHED_INVALID_SLOT, st) == SCHED_OK, "commit");
        checked(cudaStreamSynchronize(st));
        ticket.finish(true);
        const uint32_t expected = (start + count <= ba.mirror_cap && mirror::in_window(start + count)) ? start + count : 0u;
        require(engine.c1_pass_state.continues(sid, engine.c1_work_gen) && ba.mirror_state.len == expected,
                "accepted prefix length after commit");
    }

    void select(uint32_t n, uint32_t m, uint32_t shift) {
        auto& ba = engine.batch_arena;
        std::vector<uint32_t> slots(m * keep), counts(m);
        for (uint32_t r = 0; r < m; ++r) {
            counts[r] = keep - (r % 3);
            for (uint32_t k = 0; k < keep; ++k)
                slots[r * keep + k] = ((k + 337u * r + shift) * 193u) % n;
            slots[r * keep] = CTX_V6_STAGED_BIT | r;
            slots[r * keep + 1] = CTX_V6_INVALID_SLOT;
            slots[r * keep + 2] = n - 1;
        }
        upload(ba.dsa_glb_slots, slots.data(), slots.size() * 4);
        upload(ba.dsa_glb_counts, counts.data(), counts.size() * 4);
    }

    void metadata(uint32_t n, uint32_t m) {
        auto& ba = engine.batch_arena;
        auto meta = ba.h_staging->meta;
        meta.row_count[0] = meta.b_cap = meta.total_rows = meta.uu_num_rows = m;
        meta.prev_pos[0] = n;
        meta.n_lp[0] = (n + page - 1) / page;
        upload(ba.d_step_meta, &meta, sizeof(meta));
        KimiStepState state{};
        state.kv_len = n;
        upload(engine.d_state, &state, sizeof(state));
        checked(cudaMemset(ba.d_kda_st, 0, sizeof(uint32_t)));
    }

    void full_gather(uint32_t l, uint32_t first, uint32_t m, uint32_t upper, uint32_t wide_rows = 0u) {
        auto& ba = engine.batch_arena;
        const size_t offset = size_t(first) * keep;
        engine.launch_uu_and_compact_kv(slab + l * page * width, stride, local_pages, first, m, first,
            ba.dsa_glb_slots + offset, ba.dsa_glb_counts + first, wide_rows ? ba.d_kda_st : nullptr,
            std::min(m * keep, upper), !wide_rows, ba.gathered_kv, engine.stream_main);
        if (wide_rows) engine.patch_copy_wave(l, first, m, wide_rows, false);
    }

    void descriptors(bool direct) {
        engine.build_c1_sharded_descs(engine.d_state->ancestor_mask, layers, engine.stream_main,
                                      direct ? engine.batch_arena.mirror : nullptr);
    }

    bool mirror_descriptor(uint32_t layer) {
        CtxV6BatchGatheredSeqDesc desc{};
        auto& ba = engine.batch_arena;
        download(&desc, ba.d_batch_gath_descs + layer * SCHED_MAX_SEQS, sizeof(desc));
        if (desc.d_kv_base == ba.mirror + layer * ba.mirror_layer_elems()) return true;
        require(desc.d_kv_base == ba.gathered_kv, "unexpected attention source");
        return false;
    }

    void check_union() {
        uint32_t gathered;
        download(&gathered, engine.batch_arena.uu_row_out_cnts, sizeof(gathered));
#if KIMI_MLA_LOCAL_MIRROR_CHECK || KIMI_REMOTE_KV_CACHE_CHECK || KIMI_UU_OVERLAP_PROBE
        require(gathered != 0, "missing reference union");
#else
        require(bool(gathered) == !observed_mirror, "unexpected union dispatch");
#endif
    }

    void reference_layer(uint32_t l, uint32_t m, uint32_t upper, __nv_bfloat16* out) {
        auto& ba = engine.batch_arena;
        for (uint32_t first = 0; first < m; first += 16) {
            const uint32_t rows = std::min(16u, m - first);
            full_gather(l, first, rows, upper, m > 16u ? m : 0u);
            const size_t h = size_t(first) * heads;
            require(ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
                    ba.d_batch_gath_descs + l * SCHED_MAX_SEQS, ba.d_row_seq_map + first, 1, rows, keep,
                    &engine.mla_scratch, ba.mla_q_abs + h * latent, ba.mla_q_pe + h * 64, out + h * latent,
                    engine.stream_main) == KIMI_FAST_OK, "gathered reference");
        }
    }

    void record(uint32_t n, uint32_t m, uint32_t upper, bool candidate) {
        auto& ba = engine.batch_arena;
        auto st = engine.stream_main;
        checked(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        descriptors(false);
        if (m <= 16) {
            for (uint32_t l = 0; l < layers; ++l)
                reference_layer(l, m, upper, ref + size_t(l) * m * heads * latent);
        } else {
            const uint32_t l = m % layers;
            if (candidate) {
                auto ticket = engine.begin_mirror_step(sid, nullptr);
                require(engine.attend_wide_gathered_mla(slab + l * page * width, stride, local_pages,
                        ba.d_batch_gath_descs + l * SCHED_MAX_SEQS, 0, 1, 0, m, n, upper, true, st,
                        &engine.mla_scratch, sid, l, upper) == KIMI_FAST_OK, "wide copy attention");
                engine.c1_pass_state.pass_launched();
                ticket.finish(true);
            } else {
                reference_layer(l, m, upper, ref);
            }
        }
        cudaGraph_t graph{};
        checked(cudaStreamEndCapture(st, &graph));
        checked(cudaGraphInstantiate(&attention[candidate], graph, 0));
        checked(cudaGraphDestroy(graph));
    }

    void replay(bool candidate, uint32_t m) {
        auto st = engine.stream_main;
        auto& ba = engine.batch_arena;
        // A missing gather cannot reuse the previous pass's transient rows. Persistent cache hits stay valid.
        checked(cudaMemsetAsync(ba.gathered_kv, 0xff, size_t(std::min(m, 16u)) * keep * width * 2u, st));
        checked(cudaEventRecord(begin, st));
        checked(cudaGraphLaunch(m <= 16 ? serving[candidate] : attention[candidate], st));
        checked(cudaEventRecord(end, st));
    }

    uint32_t differences(uint32_t m) {
        const size_t bytes = size_t(m) * heads * latent * 2u;
        uint32_t bad = 0;
        std::vector<uint8_t> expected(bytes), got(bytes);
        for (uint32_t l = 0; l < (m <= 16 ? layers : 1u); ++l) {
            download(expected.data(), ref + l * (bytes / 2u), bytes);
            download(got.data(), l == 0 ? engine.batch_arena.mla_out : engine.mla_out_lat, bytes);
            for (size_t i = 0; i < bytes; ++i) bad += expected[i] != got[i];
        }
        return bad;
    }

    ~Rank() {
#if KIMI_MLA_MIRROR_COMPACT
        if (idle_prefill) cudaFree(idle_prefill);
#endif
        cudaFree(weights);
        cudaFree(ref);
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
    }
};

void pass_all(Rank* gpu, uint32_t n, bool candidate, uint32_t m = 4) {
    // Capture/instantiation and the check report may synchronize. Submit all six ranks concurrently.
    std::thread workers[ranks];
    int device;
    checked(cudaGetDevice(&device));
    for (uint32_t r = 0; r < ranks; ++r) workers[r] = std::thread([&, r] {
        checked(cudaSetDevice(device));
        gpu[r].pass(n, candidate, m);
    });
    for (auto& worker : workers) worker.join();
    checked(cudaDeviceSynchronize());
}

void shape(Rank* gpu, CommV5SimMesh* mesh, uint32_t n, uint32_t m, uint32_t peak) {
    const uint32_t upper = std::min(m * keep, peak);
    const uint32_t layer = m % layers;
    float samples[2][15]{};
    uint64_t bad = 0;
    const bool narrow = m <= 16;
    // Each narrow arm starts a fresh serving epoch, then warms its own cache over the same selections.
    for (uint32_t mode = 0; mode < 2; ++mode) {
        const bool candidate = mode != 0;
        if (narrow) pass_all(gpu, n, candidate, m);
        for (uint32_t r = 0; r < ranks; ++r) {
            if (candidate && narrow && n > mirror::capacity)
                require(gpu[r].serving[1] == gpu[r].serving[0], "fallback did not reuse the gathered C1 graph");
            if (!narrow) gpu[r].metadata(n, m);
            if (!candidate || !narrow) gpu[r].record(n, m, upper, candidate);
        }
        for (uint32_t rep = 0; rep < 18; ++rep) {
            for (uint32_t r = 0; r < ranks; ++r) gpu[r].select(n, m, 233u * rep);
            for (uint32_t r = 0; r < ranks; ++r) gpu[r].replay(candidate, m);
            checked(cudaDeviceSynchronize());
            float peak_ms = 0;
            for (uint32_t r = 0; r < ranks; ++r) {
                auto& g = gpu[r];
                require(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "AUX gather failed");
                float ms;
                checked(cudaEventElapsedTime(&ms, g.begin, g.end));
                peak_ms = std::max(peak_ms, ms);
                if (candidate) {
                    g.observed_mirror = g.mirror_descriptor(layer);
                    require(g.observed_mirror == mirror::in_window(n), "candidate used the wrong KV source");
                    if (narrow) g.check_union();
                }
            }
            if (rep >= 3) samples[mode][rep - 3] = 1000.f * peak_ms;
            // An unconditional full gather uses only transient rows and runs outside the timing events.
            if (narrow || candidate) {
                for (uint32_t r = 0; r < ranks; ++r)
                    checked(cudaGraphLaunch(gpu[r].attention[0], gpu[r].engine.stream_main));
                checked(cudaDeviceSynchronize());
                for (uint32_t r = 0; r < ranks; ++r) bad += gpu[r].differences(m);
            }
        }
    }
    for (auto& sample : samples) std::sort(sample, sample + 15);
    std::printf("[mla-mirror-test] kv=%u M=%u scope=%s path=%s gathered_us=%.2f candidate_us=%.2f byte_diffs=%llu\n",
                n, m, narrow ? "two-layer-C1" : "wide-MLA", gpu[0].observed_mirror ? "mirror" : "gather",
                samples[0][7], samples[1][7], (unsigned long long)bad);
    require(!bad, "attention byte mismatch");
    for (uint32_t r = 0; r < ranks; ++r) {
        checked(cudaGraphExecDestroy(gpu[r].attention[0]));
        if (!narrow) checked(cudaGraphExecDestroy(gpu[r].attention[1]));
    }
}

#if KIMI_MLA_LOCAL_MIRROR_CHECK
void check_selection(Rank* gpu, uint32_t n, bool patch, int corrupt_rank) {
    constexpr uint32_t l = 1u, m = 4;
    for (uint32_t r = 0; r < ranks; ++r) {
        gpu[r].metadata(n, m);
        gpu[r].select(n, m, 0);
    }
    for (uint32_t r = 0; r < ranks; ++r) {
        auto& e = gpu[r].engine;
        gpu[r].descriptors(patch);
        gpu[r].full_gather(l, 0, m, m * keep);
        e.check_mirror_selection(l, 0, m, e.stream_main);
    }
    checked(cudaDeviceSynchronize());
    for (uint32_t r = 0; r < ranks; ++r) {
        auto* counts = gpu[r].engine.batch_arena.mirror_counts;
        unsigned long long result[2];
        download(result, counts, sizeof(result));
        require(result[0] && (result[1] != 0) == (!patch || int(r) == corrupt_rank),
                "selection checker missed a fault or reported a clean rank");
        checked(cudaMemset(counts, 0, sizeof(result)));
    }
}
#endif

void flip(void* ptr) {
    uint16_t bits;
    download(&bits, ptr, sizeof(bits));
    bits ^= 1u;
    upload(ptr, &bits, sizeof(bits));
}

void check_append(Rank* gpu, uint32_t start, uint32_t count, bool wide, int corrupt_rank) {
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    unsigned long long before[ranks][2];
    for (uint32_t r = 0; r < ranks; ++r)
        download(before[r], gpu[r].engine.batch_arena.mirror_counts, sizeof(before[r]));
    for (uint32_t r = 0; r < ranks; ++r) {
        auto& e = gpu[r].engine;
        checked(e.check_mirror_append(sched_v7_get_seq_page_table_dev(e.sched, gpu[r].sid),
                                      start, count, e.stream_main));
    }
    checked(cudaDeviceSynchronize());
    for (uint32_t r = 0; r < ranks; ++r) {
        auto* counts = gpu[r].engine.batch_arena.mirror_counts;
        unsigned long long result[2];
        download(result, counts, sizeof(result));
        require(result[0] - before[r][0] == count * layers && result[1] == uint64_t(int(r) == corrupt_rank),
                "accepted-row checker disagrees with injected fault");
        checked(cudaMemset(counts, 0, sizeof(result)));
    }
#endif
    uint64_t stage_bad = 0, mirror_bad = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t pos = start + i;
        const uint32_t owner = sched_page_owner(gpu[0].table[pos / page], pos / page, ranks);
        for (uint32_t l = 0; l < layers; ++l) {
            uint16_t canonical[width], staged[width], mirrored[width];
            download(canonical, gpu[owner].physical(l, pos), sizeof(canonical));
            for (uint32_t r = 0; r < ranks; ++r) {
                auto& ba = gpu[r].engine.batch_arena;
                const uint32_t src = wide ? i : tree_path[i];
                const auto* stage = wide ? ba.stage_mla + l * max_rows * width : gpu[r].engine.ctx_pools[l].d_stage_mla;
                download(staged, stage + src * width, sizeof(staged));
                download(mirrored, ba.mirror + l * ba.mirror_layer_elems() + pos * width, sizeof(mirrored));
                for (uint32_t j = 0; j < width; ++j) {
                    const bool fault = int(r) == corrupt_rank && l == 1 && i + 1 == count && j == 0;
                    require((canonical[j] != staged[j]) == fault && (canonical[j] != mirrored[j]) == fault,
                            "appended stage or mirror differs from the canonical committed row");
                    stage_bad += canonical[j] != staged[j];
                    mirror_bad += canonical[j] != mirrored[j];
                }
            }
        }
    }
    require(stage_bad == uint64_t(corrupt_rank >= 0) && mirror_bad == stage_bad, "nonowner staging control");
}

void append(Rank* gpu, uint32_t n, uint32_t count, uint32_t seed) {
    const bool wide = count > 16;
    const uint32_t start = n - count;
    // The last accepted row can be on a newly reserved page. Reserve it before choosing the nonowner.
    for (uint32_t r = 0; r < ranks; ++r) gpu[r].reserve_append(n);
    const uint32_t last = (n - 1) / page;
    const int fault = wide ? -1 : int((sched_page_owner(gpu[0].table[last], last, ranks) + 1u) % ranks);
    __nv_bfloat16* altered = nullptr;
    for (uint32_t r = 0; r < ranks; ++r) {
        if (wide) gpu[r].stage(seed, true);
        if (int(r) == fault) {
            altered = gpu[r].engine.ctx_pools[1].d_stage_mla + tree_path[count - 1] * width;
            flip(altered);
        }
        gpu[r].commit(start, count, wide);
    }
    check_append(gpu, start, count, wide, fault);
    if (fault >= 0) {
#if KIMI_MLA_LOCAL_MIRROR_CHECK
        check_selection(gpu, n, true, fault);
#endif
        flip(altered);
        auto& ba = gpu[fault].engine.batch_arena;
        flip(ba.mirror + ba.mirror_layer_elems() + (n - 1) * width);
        check_append(gpu, start, count, wide, -1);
        std::puts("[mla-mirror-test] one-bit nonowner staging fault detected");
    }
}

int test() {
    CommV5SimMesh* mesh = nullptr;
    require(kimi_comm_v5_sim_create(ranks, 256u << 10u, 0, 22528, &mesh) == COMM_V5_OK, "sim_create");
    auto gpu = std::make_unique<Rank[]>(ranks);
    for (uint32_t r = 0; r < ranks; ++r) gpu[r].init(mesh, r);
    const uint32_t first = mirror::first_length, cap = mirror::capacity;
    struct Case { uint32_t n, append_rows; bool replicas, sweep; bool cross_upper = false; };
    std::vector<Case> cases{{first - 1, 0, true, false}, {first, 0, true, false}, {first, 0, true, true}};
    if (long_context > cap) cases.insert(cases.begin(), {long_context, 0, false, false});
    if (first < cap) cases.push_back({first + 1, 0, false, false});
    for (uint32_t n : {2304u, 6500u, 32000u, 32769u, 64000u})
        if (first + 1u < n && n < cap - 1u) cases.push_back({n, 0, false, false});
    if (cap - first >= page + 3u) cases.push_back({cap - page + 1u, 3, true, true});
    cases.push_back({cap - 1, 0, false, false});
    if (cap - first >= 35u) cases.push_back({cap, 35, false, true});
    cases.push_back({cap, 0, false, false, true});
    uint32_t seed = 41, previous_start = 0;
    for (const auto& c : cases) {
        const uint32_t n = c.n, count = c.append_rows, start = n - count;
        ++seed;
        for (uint32_t r = 0; r < ranks; ++r) gpu[r].acquire(start, seed, c.replicas);
        // On the second acquisition use the warm mirror executable immediately. Running a
        // gathered pass here would itself invalidate the prefix, hiding a broken release.
        const bool same_length = start == previous_start;
        previous_start = start;
        if (!same_length) pass_all(gpu.get(), start, false);
        const auto replays = gpu[0].engine.c1_graph_stats.replays;
        pass_all(gpu.get(), start, true);
        if (same_length)
            require(gpu[0].engine.c1_graph_stats.replays == replays + 1, "same-length reacquisition recaptured");
        if (mirror::in_window(start))
            for (uint32_t r = 0; r < ranks; ++r) gpu[r].check_prefix(start, seed);
        if (count) append(gpu.get(), n, count, seed);
#if KIMI_MLA_LOCAL_MIRROR_CHECK
        if (mirror::in_window(n)) {
            check_selection(gpu.get(), n, true, -1);
            check_selection(gpu.get(), n, false, -1);
            std::puts("[mla-mirror-test] skipped mirror patch detected");
        }
#endif
        uint32_t owned[ranks]{};
        for (uint32_t pos = 0; pos < n; ++pos)
            ++owned[sched_page_owner(gpu[0].table[pos / page], pos / page, ranks)];
        const auto peak = *std::max_element(owned, owned + ranks);
        if (c.sweep) {
            for (uint32_t m = 1; m <= 16; ++m) shape(gpu.get(), mesh, n, m, peak);
            for (uint32_t r = 0; r < ranks; ++r) gpu[r].stage(seed, true);
            for (uint32_t m : {17u, 32u, 48u, 63u, 64u}) shape(gpu.get(), mesh, n, m, peak);
        } else {
            shape(gpu.get(), mesh, n, 4, peak);
        }
        if (c.cross_upper) {
            // Commit through the upper bound on the same sequence and replay the fallback.
            for (uint32_t r = 0; r < ranks; ++r) {
                gpu[r].reserve_append(cap + 1);
                gpu[r].commit(cap, 1, false);
            }
            const auto lp = cap / page;
            auto& owner = gpu[sched_page_owner(gpu[0].table[lp], lp, ranks)];
            for (uint32_t l = 0; l < layers; ++l) {
                uint16_t actual[width], accepted[width];
                download(actual, owner.physical(l, cap), sizeof(actual));
                download(accepted, owner.engine.ctx_pools[l].d_stage_mla + tree_path[0] * width, sizeof(accepted));
                require(std::memcmp(actual, accepted, sizeof(actual)) == 0, "missing canonical row beyond capacity");
            }
            pass_all(gpu.get(), cap + 1, true);
            pass_all(gpu.get(), cap + 1, false);
            shape(gpu.get(), mesh, cap + 1, 4, peak + 1);
            for (uint32_t r = 0; r < ranks; ++r) gpu[r].stage(seed, true);
            shape(gpu.get(), mesh, cap + 1, 17, peak + 1);
        }
        for (uint32_t r = 0; r < ranks; ++r) {
            require(kimi_fast_seq_release(&gpu[r].handle, gpu[r].sid) == 0, "sequence release");
            require(!gpu[r].engine.batch_arena.mirror_state.len, "released sequence retained a valid prefix");
        }
    }
#if KIMI_MLA_MIRROR_COMPACT
    if (cap > mirror::base_capacity) {
        // Exercise the real lazy allocator without a prefill loan or control sockets.
        auto& e = gpu[0].engine;
        auto& ba = e.batch_arena;
        e.cfg.world_size = 1;
        ba.mirror_hi = nullptr;  // gpu[0] still owns its simulated prefill storage
        const auto initial = e.lazy_ram_total();
        const auto bytes = mirror::full_bytes(layers);
        e.ram_plan.ceiling = initial + bytes;
        auto a = e.begin_mirror_step(1, nullptr);
        require(e.acquire_mirror_tier(cap) == KIMI_FAST_OK && ba.mirror_state.owned_by == 1 &&
                e.ram_plan.total() == initial + bytes, "lazy Tier 1 acquisition and charge");
        a.finish(true);
        auto b = e.begin_mirror_step(2, nullptr);
        require(!ba.mirror_hi && e.ram_plan.total() == initial, "owner switch without a sharded pass");
        auto* sched = e.sched;
        e.sched = nullptr;  // fail the layer-view lookup after reacquisition
        require(e.prepare_mirror(cap) == KIMI_FAST_ERR_CUDA && !ba.mirror_hi &&
                e.ram_plan.charged(mirror::RamPlan::tier_one) == 0, "failed fill retained owned storage");
        e.sched = sched;
        b.finish(false);
    }
#endif
    gpu.reset();
    kimi_comm_v5_sim_destroy(mesh);
    return 0;
}
}  // namespace mirror_test
