// One physical GPU, six independent streams and the in-process comm_v5 mesh.
#include <thread>

namespace mirror_test {
namespace mirror = kimi::mla_mirror;
constexpr uint32_t ranks = 6, layers = 2, keep = KIMI_IDX_KEEP, max_rows = kimi::BatchExecArena::MAX_B;
constexpr uint32_t page = SCHED_PAGE_TOKENS, width = 576, heads = 16, latent = 512;
constexpr uint64_t stride = uint64_t(layers) * page * width;
constexpr uint32_t tree_path[] = {7, 1, 3};

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "[mla-mirror-test] %s\n", message);
        std::exit(1);
    }
}
void checked(cudaError_t status) { require(status == cudaSuccess, cudaGetErrorString(status)); }
void upload(void* dst, const void* src, size_t bytes) { checked(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice)); }
void download(void* dst, const void* src, size_t bytes) { checked(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost)); }

uint16_t value(uint32_t rank, uint32_t index, uint32_t seed) {
    uint32_t x = (index ^ (rank * 0x9e3779b9u) ^ seed) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return uint16_t(0x3c00u | ((x >> 16) & 0x81ffu));
}

struct Rank {
    kimi::KimiEngine engine{};
    KimiFastHandle handle{&engine};
    uint32_t sid{}, local_pages{}, table[65]{};
    __nv_bfloat16 *slab{}, *ref{};
    cudaEvent_t begin{}, end{};
    cudaGraphExec_t descriptors[2]{}, attention[2]{};

    void init(CommV5SimMesh* mesh, uint32_t rank) {
        SchedConfig cfg{};
        cfg.rank = rank;
        cfg.world_size = ranks;
        cfg.num_kda_layers = cfg.max_seqs = cfg.allocate_gpu_slabs = 1;
        cfg.num_mla_layers = layers;
        cfg.max_seq_pages = 65;
        cfg.max_batch_rows = max_rows;
        cfg.kv_precision = SCHED_KV_BF16_EXACT;
        cfg.kda_slab_slots = 4;
        cfg.kv_phys_pages = 96;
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
        // Keep only the real descriptor prologue in the C1 cache. The timed graphs run one MLA layer.
        engine.num_layers = 0;
        engine.ctx_pools.resize(layers);
        checked(cudaStreamCreateWithFlags(&engine.stream_main, cudaStreamNonBlocking));
        engine.reserve_mirror_host_state();
        require(engine.ensure_batch_arena_ready(), "batch arena allocation");
        auto& ba = engine.batch_arena;
        engine.d_ctx_stage_mla_ptrs = ba.d_sample_src_banks;
        engine.d_ctx_stage_dsa_ptrs = ba.d_sample_dst_banks;
        engine.d_node_depths = ba.d_node_depths;
        __nv_bfloat16 *stage[layers]{}, *dsa[layers]{};
        for (uint32_t l = 0; l < layers; ++l) {
            stage[l] = ba.stage_mla + size_t(l) * max_rows * width;
            dsa[l] = ba.stage_dsa + size_t(l) * max_rows * KIMI_IDX_DIM;
            engine.ctx_pools[l].d_stage_mla = stage[l];
        }
        upload(engine.d_ctx_stage_mla_ptrs, stage, sizeof(stage));
        upload(engine.d_ctx_stage_dsa_ptrs, dsa, sizeof(dsa));
        checked(cudaMalloc(&engine.d_state, sizeof(KimiStepState)));
        checked(cudaMallocHost(&engine.h_pinned_depths, 16u * sizeof(uint32_t)));
        checked(cudaEventCreate(&engine.ev_state_dma));
        checked(cudaMalloc(&ref, max_rows * heads * latent * sizeof(*ref)));
        require(ctx_v6_mla_scratch_init(16, &engine.mla_scratch) == KIMI_FAST_OK, "MLA scratch allocation");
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
            checked(cudaStreamSynchronize(engine.stream_main));
        }
    }

    void acquire(uint32_t n, uint32_t seed, bool replicated_head) {
        const uint32_t prompt_len = replicated_head ? page : n;
        std::vector<uint32_t> tokens(n, seed);
        uint32_t hit, slot, sync, pages;
        require(kimi_fast_seq_acquire(&handle, tokens.data(), prompt_len, seed, 0.f, 1.f, n - prompt_len + 64u,
                                      &sid, &hit) == 0 && sid == 0u && hit == 0u, "fresh sequence in the same slot");
        auto st = engine.stream_main;
        require(sched_v7_c1_prepare_step(engine.sched, sid, prompt_len, 1, 0, &slot, &sync, st) == SCHED_OK &&
                sched_v7_c1_finalize_step(engine.sched, sid, nullptr, prompt_len, 1, 0, slot, st) == SCHED_OK,
                "initialize committed scheduler rows");
        if (prompt_len < n)
            require(sched_v7_c1_prepare_step(engine.sched, sid, n, 0, 0, &slot, &sync, st) == SCHED_OK &&
                    sched_v7_c1_finalize_step(engine.sched, sid, tokens.data() + prompt_len, n - prompt_len, 0, 0,
                                              slot, st) == SCHED_OK, "extend replicated head with sharded pages");
        require(sched_v7_get_seq_pages_host(engine.sched, sid, table, 65, &pages) == SCHED_OK &&
                pages >= (n + page - 1) / page && bool(table[0] & SCHED_PAGE_REPL_BIT) == replicated_head,
                "committed page table");
        std::vector<uint16_t> data(local_pages * stride);
        for (uint32_t i = 0; i < data.size(); ++i) data[i] = value(engine.cfg.rank, i, seed);
        upload(slab, data.data(), data.size() * 2u);
        for (uint32_t i = 0; i < max_rows * heads * latent; ++i) data[i] = value(engine.cfg.rank, i, 19);
        upload(engine.batch_arena.mla_q_abs, data.data(), max_rows * heads * latent * 2u);
        upload(engine.batch_arena.mla_q_pe, data.data(), max_rows * heads * 64u * 2u);
        stage(seed, false);
    }

    void pass(uint32_t n, bool direct) {
        KimiStepState state{};
        state.kv_len = n;
        state.active_rows = 4;
        upload(engine.d_state, &state, sizeof(state));
        auto launch = [&] {
            require(engine.run_dynamic_ctx_v6_sharded_pass(sid, state, false) == KIMI_FAST_OK, "C1 sharded pass");
        };
        if (direct) {
            auto step = engine.begin_mirror_step(sid, nullptr);
            launch();
            step.finish(true);
        } else {
            launch();
        }
        checked(cudaStreamSynchronize(engine.stream_main));
        for (uint32_t l = 0; l < layers; ++l) {
            CtxV6BatchGatheredSeqDesc desc{};
            auto& ba = engine.batch_arena;
            download(&desc, ba.d_batch_gath_descs + l * SCHED_MAX_SEQS, sizeof(desc));
            require(desc.d_kv_base == (direct ? ba.mirror + l * mirror::layer_elems : ba.gathered_kv) &&
                    desc.d_topk_slots == (direct ? ba.dsa_glb_slots : ba.uu_remap_slots) &&
                    desc.d_topk_counts == (direct ? ba.dsa_glb_counts : ba.uu_row_out_cnts) &&
                    desc.d_stage_mla == engine.ctx_pools[l].d_stage_mla, "replayed attention descriptor");
        }
        // last_use identifies the executable that was actually selected on this pass.
        for (const auto& entry : engine.batch_graphs) {
            if (entry.last_use != engine.batch_graph_tick) continue;
            require(bool(entry.key.flags_bits & (1u << 13u)) == direct, "C1 cache selected wrong descriptor graph");
#if !KIMI_MLA_LOCAL_MIRROR_CHECK && !KIMI_REMOTE_KV_CACHE_CHECK
            if (direct) require(entry.key.max_own_bkt == 0u, "mirror graph varies with gather bound");
#endif
            descriptors[direct] = entry.exec;
            return;
        }
        require(false, "C1 graph missing");
    }

    const __nv_bfloat16* physical(uint32_t l, uint32_t pos) const {
        return slab + sched_page_local_index(table[pos / page], ranks) * stride + (l * page + pos % page) * width;
    }

    void check_prefix(uint32_t n, uint32_t seed) {
        std::vector<uint16_t> data(size_t(n) * width);
        for (uint32_t l = 0; l < layers; ++l) {
            download(data.data(), engine.batch_arena.mirror + l * mirror::layer_elems, data.size() * 2u);
            for (uint32_t pos = 0; pos < n; ++pos) {
                const uint32_t owner = sched_page_owner(table[pos / page], pos / page, ranks);
                const uint32_t start = uint32_t(physical(l, pos) - slab);
                for (uint32_t j = 0; j < width; ++j)
                    require(data[pos * width + j] == value(owner, start + j, seed), "stale or misplaced cold row");
            }
        }
    }

    void reserve_append(uint32_t end_pos) {
        uint32_t slot, sync, np;
        require(sched_v7_c1_prepare_step(engine.sched, sid, end_pos, 0, 0, &slot, &sync, engine.stream_main) == SCHED_OK &&
                sched_v7_get_seq_pages_host(engine.sched, sid, table, 65, &np) == SCHED_OK &&
                np >= (end_pos + page - 1) / page, "reserve append");
    }

    void commit(uint32_t start, uint32_t count, bool wide) {
        auto& ba = engine.batch_arena;
        auto st = engine.stream_main;
        auto ticket = engine.begin_mirror_step(sid, nullptr);
        if (wide) engine.touch_c1_work();
        require(ba.mirror_len == start && engine.prepare_mirror(start) == KIMI_FAST_OK, "continue warm prefix");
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
            checked(engine.append_copy_mirror(start, count, layers, st));
        } else {
            upload(ba.d_toks, tree_path, sizeof(tree_path));
            require(mirror::append_slice(ba.mirror_len, start, count), "cold tree append");
            kimi::launch_c1_commit_staged_kv_to_sched(engine.d_ctx_stage_mla_ptrs, nullptr, ba.d_toks,
                sched_v7_get_seq_page_table_dev(engine.sched, sid), start, count, layers, ranks, engine.cfg.rank,
                local_pages, ba.mirror, slab, nullptr, st);
        }
        uint32_t tokens[max_rows]{};
        require(sched_v7_c1_finalize_step(engine.sched, sid, tokens, count, 0, 0, SCHED_INVALID_SLOT, st) == SCHED_OK, "commit");
        checked(cudaStreamSynchronize(st));
        ticket.finish(true);
        require(engine.c1_pass_state.continues(sid, engine.c1_work_gen) && ba.mirror_len == start + count,
                "next C1 step lost the accepted prefix");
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

    void record(uint32_t l, uint32_t m, uint32_t upper, bool direct) {
        auto& ba = engine.batch_arena;
        auto st = engine.stream_main;
        auto* base = slab + l * page * width;
        checked(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        if (direct && m > 16u) {
            require(engine.attend_copy_mirror(l, m, base, stride, local_pages, upper) == KIMI_FAST_OK,
                    "wide mirror attention");
        } else {
            for (uint32_t first = 0; first < m; first += 16) {
                const uint32_t rows = std::min(16u, m - first);
                if (!direct) {
#if KIMI_REMOTE_KV_CACHE
                    if (m <= 16u)
                        checked(engine.launch_uu_delta_kv(base, stride, local_pages, m, ba.dsa_glb_slots,
                                                         ba.dsa_glb_counts, upper, l, st));
                    else
#endif
                        full_gather(l, first, rows, upper, m > 16u ? m : 0u);
                }
                const size_t h = size_t(first) * heads;
                require(ctx_v6_mla_attend_gathered_batched(ba.d_batch_gath_descs + l * SCHED_MAX_SEQS,
                        ba.d_row_seq_map + first, 1, rows, keep, &engine.mla_scratch,
                        ba.mla_q_abs + h * latent, ba.mla_q_pe + h * 64, (direct ? ba.mla_out : ref) + h * latent,
                        st) == KIMI_FAST_OK, "attention launch");
            }
        }
        cudaGraph_t graph{};
        checked(cudaStreamEndCapture(st, &graph));
        checked(cudaGraphInstantiate(&attention[direct], graph, 0));
        checked(cudaGraphDestroy(graph));
    }

    void replay(bool direct, uint32_t m) {
        auto st = engine.stream_main;
        checked(cudaGraphLaunch(descriptors[direct && m <= 16u], st));
        checked(cudaEventRecord(begin, st));
        checked(cudaGraphLaunch(attention[direct], st));
        checked(cudaEventRecord(end, st));
    }

    uint32_t differences(uint32_t m) {
        std::vector<uint8_t> expected(m * heads * latent * 2u), got(expected.size());
        download(expected.data(), ref, got.size());
        download(got.data(), engine.batch_arena.mla_out, got.size());
        uint32_t bad = 0;
        for (size_t i = 0; i < got.size(); ++i) bad += expected[i] != got[i];
        return bad;
    }

    ~Rank() {
        for (auto& pool : engine.ctx_pools) pool.d_stage_mla = nullptr;  // staging belongs to the batch arena
        ctx_v6_mla_scratch_free(&engine.mla_scratch);
        cudaFree(ref);
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
    }
};

void pass_all(Rank* gpu, uint32_t n, bool direct) {
    // Capture/instantiation and the check report may synchronize. Submit all six ranks concurrently.
    std::thread workers[ranks];
    int device;
    checked(cudaGetDevice(&device));
    for (uint32_t r = 0; r < ranks; ++r) workers[r] = std::thread([&, r] {
        checked(cudaSetDevice(device));
        gpu[r].pass(n, direct);
    });
    for (auto& worker : workers) worker.join();
    checked(cudaDeviceSynchronize());
}

void shape(Rank* gpu, CommV5SimMesh* mesh, uint32_t n, uint32_t m, uint32_t peak) {
    const uint32_t upper = std::min(m * keep, peak);
    const uint32_t layer = m % layers;
    float samples[2][15]{};
    uint64_t bad = 0;
    for (uint32_t r = 0; r < ranks; ++r) {
        gpu[r].metadata(n, m);
        for (bool direct : {false, true}) gpu[r].record(layer, m, upper, direct);
    }
    for (uint32_t rep = 0; rep < 18; ++rep) {
        for (uint32_t r = 0; r < ranks; ++r) gpu[r].select(n, m, 233u * rep);
        checked(cudaDeviceSynchronize());
        for (uint32_t mode = 0; mode < 2; ++mode) {
            for (uint32_t r = 0; r < ranks; ++r) gpu[r].replay(mode != 0, m);
            checked(cudaDeviceSynchronize());
            float peak_ms = 0;
            for (uint32_t r = 0; r < ranks; ++r) {
                require(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "AUX gather failed");
                float ms;
                checked(cudaEventElapsedTime(&ms, gpu[r].begin, gpu[r].end));
                peak_ms = std::max(peak_ms, ms);
            }
            if (rep >= 3) samples[mode][rep - 3] = 1000.f * peak_ms;
        }
        for (uint32_t r = 0; r < ranks; ++r) bad += gpu[r].differences(m);
    }
    for (auto& sample : samples) std::sort(sample, sample + 15);
    std::printf("[mla-mirror-test] kv=%u M=%u gathered_us=%.2f mirror_us=%.2f byte_diffs=%llu\n",
                n, m, samples[0][7], samples[1][7], (unsigned long long)bad);
    require(!bad, "attention byte mismatch");
    for (uint32_t r = 0; r < ranks; ++r)
        for (auto exec : gpu[r].attention) checked(cudaGraphExecDestroy(exec));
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
        checked(cudaGraphLaunch(gpu[r].descriptors[patch], e.stream_main));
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
                download(staged, ba.stage_mla + (l * max_rows + src) * width, sizeof(staged));
                download(mirrored, ba.mirror + l * mirror::layer_elems + pos * width, sizeof(mirrored));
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
            altered = gpu[r].engine.batch_arena.stage_mla + (max_rows + tree_path[count - 1]) * width;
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
        flip(gpu[fault].engine.batch_arena.mirror + mirror::layer_elems + (n - 1) * width);
        check_append(gpu, start, count, wide, -1);
        std::puts("[mla-mirror-test] one-bit nonowner staging fault detected");
    }
}

int test() {
    CommV5SimMesh* mesh = nullptr;
    require(kimi_comm_v5_sim_create(ranks, 256u << 10u, 0, 22528, &mesh) == COMM_V5_OK, "sim_create");
    auto gpu = std::make_unique<Rank[]>(ranks);
    for (uint32_t r = 0; r < ranks; ++r) gpu[r].init(mesh, r);
    uint32_t seed = 41, previous_length = 0;
    for (uint32_t n : {8192u, 8192u, 12289u, 16384u}) {
        const uint32_t count = n == 12289 ? 3 : (n == 16384 ? 35 : 0);
        const uint32_t start = n - count;
        ++seed;
        for (uint32_t r = 0; r < ranks; ++r) gpu[r].acquire(start, seed, n == 12289u);
        // On the second acquisition use the warm mirror executable immediately. Running a
        // gathered pass here would itself invalidate the prefix, hiding a broken release.
        const bool same_length = n == previous_length;
        previous_length = n;
        if (!same_length) pass_all(gpu.get(), start, false);
        const auto replays = gpu[0].engine.c1_graph_stats.replays;
        pass_all(gpu.get(), start, true);
        if (same_length)
            require(gpu[0].engine.c1_graph_stats.replays == replays + 1, "same-length reacquisition recaptured");
        for (uint32_t r = 0; r < ranks; ++r) gpu[r].check_prefix(start, seed);
        if (count) append(gpu.get(), n, count, seed);
#if KIMI_MLA_LOCAL_MIRROR_CHECK
        check_selection(gpu.get(), n, true, -1);
        check_selection(gpu.get(), n, false, -1);
        std::puts("[mla-mirror-test] skipped mirror patch detected");
#endif
        uint32_t owned[ranks]{};
        for (uint32_t pos = 0; pos < n; ++pos)
            ++owned[sched_page_owner(gpu[0].table[pos / page], pos / page, ranks)];
        const auto peak = *std::max_element(owned, owned + ranks);
        if (!same_length) {
            for (uint32_t m = 1; m <= 16; ++m) shape(gpu.get(), mesh, n, m, peak);
            for (uint32_t r = 0; r < ranks; ++r) gpu[r].stage(seed, true);
            for (uint32_t m : {17u, 32u, 48u, 63u, 64u}) shape(gpu.get(), mesh, n, m, peak);
        } else {
            shape(gpu.get(), mesh, n, 4, peak);
        }
        for (uint32_t r = 0; r < ranks; ++r)
            require(kimi_fast_seq_release(&gpu[r].handle, gpu[r].sid) == 0, "sequence release");
    }
    gpu.reset();
    kimi_comm_v5_sim_destroy(mesh);
    return 0;
}
}  // namespace mirror_test
