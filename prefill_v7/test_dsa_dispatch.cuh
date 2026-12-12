// Six round-robin owners run one MLA and dense FFN layer on a single GPU.
namespace dispatch_test {
using namespace kimi_prefill_v7;
constexpr unsigned world = 6;
struct Case {
    const char* name = "setup";
    unsigned rows{}, length{}, rank{};
    kimi_v7::DsaDispatch policy{};
    const char* phase = "setup";
    CommV5SimMesh* mesh{};
};
static thread_local Case current;

[[noreturn]] static void fail(const char* step, KimiFastStatus rc, cudaError_t cuda = cudaSuccess, CommV5Status comm = COMM_V5_OK) {
    const auto& c = current;
    if (c.mesh) comm = kimi_comm_v5_sim_get_error(c.mesh, c.rank);
    std::fprintf(stderr, "[26] FAIL case=%s M=%u L=%u rank=%u phase=%s stage/keys/slab=%u/%u/%u "
                 "step=%s kimi_rc=%d comm_rc=%d cuda=%s\n", c.name, c.rows, c.length, c.rank, c.phase,
                 c.policy.two_stage, c.policy.prune_keys, c.policy.prune_slab, step, int(rc), int(comm),
                 cuda == cudaSuccess ? "n/a" : cudaGetErrorString(cuda));
    std::fflush(stderr);
    // Peers may still be inside CUDA or waiting for this rank. Avoid concurrent CUDA exit handlers.
    std::_Exit(EXIT_FAILURE);
}
static void check_cuda(cudaError_t status, const char* step) {
    if (status != cudaSuccess) fail(step, KIMI_FAST_ERR_CUDA, status);
}
#define DSA_TEST_CUDA(expr) check_cuda((expr), #expr)

static void check_allocation(bool ok, const char* step) {
    if (ok) return;
    const auto error = cudaGetLastError();
    size_t available{}, total{};
    if (cudaMemGetInfo(&available, &total) == cudaSuccess)
        std::fprintf(stderr, "[26] %s failed with %zu of %zu device bytes free\n", step, available, total);
    fail(step, error == cudaErrorMemoryAllocation ? KIMI_FAST_ERR_OOM : KIMI_FAST_ERR_CUDA, error);
}

// Complete each producer window on all six simulated ranks before any receiver can occupy the GPU.
static void finish_sends(cudaStream_t stream, const char* operation) {
    check_cuda(cudaStreamSynchronize(stream), operation);
    if (kimi_comm_v5_sim_get_error(current.mesh, current.rank) != COMM_V5_OK)
        fail(operation, KIMI_FAST_ERR_RDMA);
    static std::mutex mutex;
    static std::condition_variable ready;
    static unsigned arrived{}, generation{};
    static const char* waiting{};
    std::unique_lock<std::mutex> lock(mutex);
    const auto round = generation;
    if (arrived && std::strcmp(waiting, operation)) {
        std::fprintf(stderr, "[26] peers reached %s while rank %u reached %s\n", waiting, current.rank, operation);
        fail(operation, KIMI_FAST_ERR_INVALID_ARG);
    }
    waiting = operation;
    if (++arrived == world) {
        arrived = 0;
        ++generation;
        ready.notify_all();
    } else {
        ready.wait(lock, [&] { return generation != round; });
    }
}
__global__ void fill_weights(uint8_t* out, unsigned count, unsigned seed) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        unsigned h = (i ^ seed) * 0x9e3779b9u;
        h = (h ^ (h >> 16)) * 0x85ebca6bu;
        out[i] = (h >> 24 & 0x80) | (0x20 + (h >> 16 & 15u));
    }
}

struct Storage {
    std::vector<void*> allocations;
    template<class T> T* device(size_t count) {
        T* p{};
        DSA_TEST_CUDA(cudaMalloc(&p, count * sizeof(T)));
        allocations.push_back(p);
        return p;
    }
    template<class T> static std::vector<T> download(const T* p, size_t count) {
        std::vector<T> data(count);
        DSA_TEST_CUDA(cudaMemcpy(data.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return data;
    }
    template<class T> T* upload(const std::vector<T>& data) {
        auto* p = device<T>(data.size());
        DSA_TEST_CUDA(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    __nv_bfloat16* random(size_t count, unsigned seed) {
        std::vector<__nv_bfloat16> data(count);
        fill_rand_bf16(data, seed, 0.125f);
        return upload(data);
    }
    void matrix(uint8_t*& weight, uint8_t*& scale, unsigned n, unsigned k, unsigned seed) {
        weight = device<uint8_t>(size_t(n) * k);
        scale = device<uint8_t>(size_t(n) * k / 32u);
        fill_weights<<<256, 256>>>(weight, n * k, seed);
        DSA_TEST_CUDA(cudaGetLastError());
        DSA_TEST_CUDA(cudaMemset(scale, 122, size_t(n) * k / 32u));
    }
    ~Storage() { for (auto* p : allocations) cudaFree(p); }
};

__global__ void store_rows(const __nv_bfloat16* mla, const __nv_bfloat16* dsa,
                           __nv_bfloat16* mla_pages, __nv_bfloat16* dsa_pages,
                           unsigned start, unsigned rank, bool omit_word) {
    unsigned row = blockIdx.x, pos = start + row, lp = pos / 256u;
    if (lp % world != rank) return;
    unsigned local = (lp / world) * 256u + pos % 256u;
    for (unsigned i = threadIdx.x; i < 576; i += blockDim.x)
        mla_pages[size_t(local) * 576 + i] = mla[size_t(row) * 576 + i];
    if (omit_word && row + 1 == gridDim.x && threadIdx.x >= 126) return;
    if (threadIdx.x < 128) dsa_pages[size_t(local) * 128 + threadIdx.x] = dsa[size_t(row) * 128 + threadIdx.x];
}

// Exercise the real certificate, seed, survivor and scorer kernels on a slab
// from the 8192 -> 12288 pass, both contiguous and on a skewed logical shard.
static bool test_overflow_page(unsigned hot, bool sharded) {
    using namespace kimi_v7;
    constexpr unsigned rows = 64, start = 8192, length = 12288, keep = KIMI_IDX_KEEP;
    constexpr float big = 0x1p80f;
    std::vector<unsigned> pages;
    for (unsigned p = 0; p < length / 256; ++p)
        if (!sharded || p % world != 5) pages.push_back(p);
    unsigned n = unsigned(pages.size()) * 256;
    std::vector<__nv_bfloat16> keys(size_t(n) * DSA_V7_DIM, __float2bfloat16(0));
    for (unsigned i = 0; i < n; ++i) {
        bool hot_page = pages[i / 256] == hot;
        keys[size_t(i) * DSA_V7_DIM] = __float2bfloat16(hot_page && i % 256 == 0 ? big : 0);
        keys[size_t(i) * DSA_V7_DIM + 1] = __float2bfloat16(hot_page && i % 256 != 0 ? 2 : 1);
    }
    std::vector<float> weights(rows * DSA_V7_HEADS);
    std::vector<__nv_bfloat16> queries(weights.size() * DSA_V7_DIM, __float2bfloat16(0));
    for (unsigned r = 0; r < rows; ++r) {
        unsigned head = r * DSA_V7_HEADS;
        queries[head * DSA_V7_DIM] = __float2bfloat16(big);
        queries[(head + 1) * DSA_V7_DIM + 1] = __float2bfloat16(1);
        weights[head + 1] = 1;
    }

    current = {sharded ? "sharded 2^80" : "contiguous 2^80", rows, length};
    std::printf("[26] %s page=%u\n", current.name, hot);
    Storage mem;
    auto* k = mem.upload(keys);
    auto* q = mem.upload(queries);
    auto* w = mem.upload(weights);
    auto* lps = sharded ? mem.upload(pages) : nullptr;
    auto* bounds = mem.device<DsaPageBoundsV7>(pages.size());
    auto* pos = mem.device<unsigned>(rows * keep);
    auto* scores = mem.device<float>(rows * keep);
    DsaTcScratch sc{};
    bool ok = sc.alloc(rows, n, 20) && launch_dsa_build_page_bounds_v7(k, n, bounds, nullptr);
    auto run = [&](unsigned prune) {
        return launch_dsa_tc_pruned_topk_v7(q, w, k, bounds, start, rows, n, keep, prune, pos,
                                            scores, sc, nullptr, nullptr, lps);
    };
    ok = ok && run(0);
    if (ok) {
        const auto exact = Storage::download(pos, rows * keep);
        const auto values = Storage::download(scores, rows * keep);
        ok = exact[(rows - 1) * keep] == hot * 256 + 1 && values[(rows - 1) * keep] == 2 &&
             run(1) && Storage::download(pos, rows * keep) == exact && Storage::download(scores, rows * keep) == values;
    }
    sc.free();
    std::printf("[26] 2^80 outlier page=%u sharded=%u %s\n", hot, unsigned(sharded), ok ? "PASS" : "FAIL");
    return ok;
}

struct Rank {
    Storage memory;
    PrefillV7Workspace ws{};
    PrefillV7RunArgs args{};
    kimi::LoadedLayer layer{};
    ShardedBulkKvArgs table{};
    std::vector<unsigned> pages, logical;
    unsigned counts[world]{};
    kimi_v7::DsaPathCounts paths{};
    __nv_bfloat16* residual{};
    size_t hidden_bytes{};
    CommV5DevMem mem{};
    __nv_bfloat16 *mla_pages{}, *dsa_pages{};
    unsigned start{}, rows{}, length{};
#if KIMI_PREFILL_DSA_THRESH_CHECK
    unsigned commit_calls{};
    bool test_missed_commit{};
#endif
    uint8_t* output{};
    size_t key_bytes{}, out_bytes{};
    cudaEvent_t begin{}, end{};
    std::vector<uint8_t> reference;

    // A replay must exercise one of the two bulk paths. The engine normally supplies this fallback.
    static KimiFastStatus unexpected_fallback(void*, uint32_t, const kimi::LoadedLayer&,
            const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
            const __nv_bfloat16*, const __nv_bfloat16*, uint32_t, uint32_t, __nv_bfloat16*,
            uint8_t*, uint8_t*, cudaStream_t) {
        fail("replay_dsa_dispatch unexpected sharded MLA fallback", KIMI_FAST_ERR_INVALID_ARG);
    }
    static KimiFastStatus view(void* user, uint32_t, const __nv_bfloat16** mla, uint64_t* ms,
                               const __nv_bfloat16** dsa, uint64_t* ds, cudaStream_t) {
        auto& self = *static_cast<Rank*>(user);
        *mla = self.mla_pages; *ms = 256ull * 576;
        *dsa = self.dsa_pages; *ds = 256ull * 128;
        return KIMI_FAST_OK;
    }
    static KimiFastStatus commit(void* user, uint32_t, const __nv_bfloat16* mla, const __nv_bfloat16* dsa,
                                 uint32_t n, cudaStream_t st) {
        auto& self = *static_cast<Rank*>(user);
        bool omit_word = false;
#if KIMI_PREFILL_DSA_THRESH_CHECK
        omit_word = self.test_missed_commit && ++self.commit_calls == 2;
#endif
        store_rows<<<n, 256, 0, st>>>(mla, dsa, self.mla_pages, self.dsa_pages, self.start, self.mem.rank, omit_word);
        DSA_TEST_CUDA(cudaGetLastError());
        return KIMI_FAST_OK;
    }
    void init(CommV5SimMesh* mesh, unsigned rank, unsigned n, unsigned len) {
        rows = n; length = len; start = len - n;
        mem = kimi_comm_v5_sim_dev_mem(mesh, rank);
        pages.resize((length + 255u) / 256u);
        for (unsigned i = 0; i < pages.size(); ++i) pages[i] = i;
        table.seq_gpages_dev = memory.upload(pages);
        table.max_local_pages = (pages.size() + world - 1) / world;
        table.user = this;
        table.commit_fn = commit;
        table.layer_view_fn = view;
        ws.d_sh_bulk_rank_lps = memory.device<unsigned>(world * table.max_local_pages);
        ws.d_sh_bulk_rank_cnts = memory.device<unsigned>(world);
        args.sharded_bulk_kv = &table;
        args.sharded_mla_fn = unexpected_fallback;
        DSA_TEST_CUDA(cudaStreamCreateWithFlags(&args.stream_main, cudaStreamNonBlocking));
        DSA_TEST_CUDA(cudaStreamCreateWithFlags(&args.stream_side, cudaStreamNonBlocking));
        for (auto* e : {&args.ev_split, &args.ev_join, &ws.ev_pp_a, &ws.ev_pp_b, &ws.ev_pp_c})
            DSA_TEST_CUDA(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        DSA_TEST_CUDA(cudaEventCreate(&begin)); DSA_TEST_CUDA(cudaEventCreate(&end));
        args.layers = &layer;
        args.num_layers = 1;
        args.weights_v7_repacked = true;
        args.comm_mem = &mem;
        args.opt_dsa_owner_merge = 1;
        DSA_TEST_CUDA(cudaMallocHost(&ws.h_act_cnts_pinned, dsa_host_count_words * sizeof(unsigned)));
        ws.d_fb_amax_val = memory.device<float>(1);
        DSA_TEST_CUDA(cudaMemset(ws.d_fb_amax_val, 0, sizeof(float)));
        size_t local = table.max_local_pages * 256u;
        mla_pages = memory.random(local * 576, 71 + rank);
        std::vector<__nv_bfloat16> keys(local * 128);
        fill_rand_bf16(keys, 83 + rank, 0.125f);
        for (size_t t = 0; t < local; ++t)
            keys[t * 128] = __float2bfloat16((t / 256) % 3 == 0 ? 2.0f : -2.0f);
        dsa_pages = memory.upload(keys);
        ws.sh_tmp_cap = length;
        ws.sh_tmp_dsa_cap = std::min(length, 81920u);
        ws.sh_tmp_mla = memory.device<__nv_bfloat16>(size_t(ws.sh_tmp_cap) * 576);
        ws.sh_tmp_dsa = memory.device<__nv_bfloat16>(size_t(ws.sh_tmp_dsa_cap) * 128);
        ws.cfg.max_kv_len = length;
        check_allocation(ws.su_sc.alloc(length, 1310720ull), "sparse union scratch");
        check_allocation(kimi_v7::alloc_flash_mla_v7_scratch(ws.mla_sc, rows, rows <= 1536 ? 8u : 4u),
                         "flash MLA scratch");
        ws.cfg.dsa_slab_m = std::min(rows, 1024u);
        check_allocation(ws.dsa_sc.alloc(ws.cfg.dsa_slab_m, length, 32), "DSA scorer scratch");
        ws.dsa_bounds_bytes = ((length + 255u) / 256u) * sizeof(kimi_v7::DsaPageBoundsV7);
        ws.d_dsa_bounds = memory.device<kimi_v7::DsaPageBoundsV7>((length + 255u) / 256u);
        // The small tail uses the same lifetime aliases and staging space as a serving workspace.
        const unsigned capacity = std::max(rows, 512u);
        ws.cfg.max_chunk_m = ws.bank_rows_cap = capacity;
#if KIMI_PREFILL_SUPERCHUNK
        ws.arena_rows = capacity;
#endif
        check_allocation(ws.layout_arena(capacity, capacity, true), "layout_arena");
        if (length != 12288 || rank + 1 != world)
            ws.dsa_topk_scores_alt = memory.device<float>(size_t(ws.cfg.dsa_slab_m) * KIMI_IDX_KEEP);
#if KIMI_DSA_GLOBAL_THRESHOLD
        ws.dsa_threshold_vote = kimi_v7::dsa_threshold_bit;
#endif
        init_projections(rank);
    }

    void init_projections(unsigned rank) {
        layer.is_mla = true;
        layer.kv_norm = memory.random(512, 97);
        layer.idx_knorm_w = memory.random(128, 101);
        layer.idx_knorm_b = memory.random(128, 103);
        layer.is_dense_ffn = true;
        layer.kv_b_bf16 = memory.random(16 * 256 * 512, 347 + rank);
        layer.q_norm = memory.random(1536, 105);
        layer.input_ln = memory.random(KIMI_HIDDEN, 107);
        layer.attn_res_norm = memory.random(KIMI_HIDDEN, 109);
        layer.attn_res_proj = memory.random(KIMI_HIDDEN, 111);
        layer.mlp_res_norm = memory.random(KIMI_HIDDEN, 113);
        layer.mlp_res_proj = memory.random(KIMI_HIDDEN, 115);
        layer.post_attn_ln = memory.random(KIMI_HIDDEN, 117);
        memory.matrix(layer.w_qa, layer.s_qa, 1536, KIMI_HIDDEN, 121);
        memory.matrix(layer.w_kva, layer.s_kva, 576, KIMI_HIDDEN, 123);
        memory.matrix(layer.w_idx_wk, layer.s_idx_wk, 128, KIMI_HIDDEN, 125);
        memory.matrix(layer.w_idx_w, layer.s_idx_w, 32, KIMI_HIDDEN, 127);
        memory.matrix(layer.w_idx_wq, layer.s_idx_wq, 4096, 1536, 129);
        memory.matrix(layer.w_g, layer.s_g, 2048, KIMI_HIDDEN, 133 + rank);
        memory.matrix(layer.w_qb, layer.s_qb, 3072, 1536, 143 + rank);
        memory.matrix(layer.w_o, layer.s_o, KIMI_HIDDEN, 2048, 153 + rank);
        memory.matrix(layer.w_dense_gate, layer.s_dense_gate, 5632, KIMI_HIDDEN, 163 + rank);
        memory.matrix(layer.w_dense_up, layer.s_dense_up, 5632, KIMI_HIDDEN, 173 + rank);
        memory.matrix(layer.w_dense_down, layer.s_dense_down, KIMI_HIDDEN, 5632, 183 + rank);
        size_t chans = size_t(rows) * 2048;
        key_bytes = size_t(rows) * KIMI_IDX_KEEP * sizeof(unsigned);
        out_bytes = chans * 3 + chans / 32;
        hidden_bytes = size_t(rows) * KIMI_HIDDEN * sizeof(__nv_bfloat16);
        output = memory.device<uint8_t>(key_bytes + out_bytes + hidden_bytes);
        args.out_final_hidden = reinterpret_cast<__nv_bfloat16*>(output + key_bytes + out_bytes);
        residual = memory.random(size_t(rows) * KIMI_HIDDEN, 167);
        DSA_TEST_CUDA(cudaMemset(residual, 0, KIMI_HIDDEN * sizeof(*residual)));  // row zero ties all causal keys
    }

    float run(kimi_v7::DsaDispatch policy, bool legacy, bool parity) {
        auto rc = prepare_bulk_page_table(ws, table, mem, world, pages.data(), start, rows,
                                          policy, counts, logical, args.stream_main);
        if (rc != KIMI_FAST_OK) fail("prepare_bulk_page_table", rc);
        if (!table.rank_own_cnts_dev) fail("prepare_bulk_page_table missing count table", KIMI_FAST_ERR_INVALID_ARG);
        DSA_TEST_CUDA(cudaMemcpyAsync(ws.bank[0], residual, hidden_bytes, cudaMemcpyDeviceToDevice, args.stream_main));
        paths = {};
        ws.dsa_sc.trace = parity ? &paths : nullptr;
        DSA_TEST_CUDA(cudaEventRecord(begin, args.stream_main));
        rc = replay_dsa_dispatch(ws, args, rows, start, policy, legacy, parity ? output : nullptr, finish_sends);
        if (rc != KIMI_FAST_OK) fail("replay_dsa_dispatch", rc);
        DSA_TEST_CUDA(cudaEventRecord(end, args.stream_main));
        DSA_TEST_CUDA(cudaEventSynchronize(end));
        float ms{};
        DSA_TEST_CUDA(cudaEventElapsedTime(&ms, begin, end));
        return ms;
    }

    ~Rank() {
        cudaFree(ws.dev_arena);
        ws.dsa_sc.free();
        ws.su_sc.free();
        kimi_v7::free_flash_mla_v7_scratch(ws.mla_sc);
        cudaFreeHost(ws.h_act_cnts_pinned);
        for (auto e : {args.ev_split, args.ev_join, ws.ev_pp_a, ws.ev_pp_b, ws.ev_pp_c, begin, end}) cudaEventDestroy(e);
        cudaStreamDestroy(args.stream_side); cudaStreamDestroy(args.stream_main);
    }
};

struct Mesh {
    CommV5SimMesh* mesh{};
    Rank ranks[world];
    int device{};
    const char* name;
    Mesh(const char* subcase, unsigned rows, unsigned length) : name(subcase) {
        current = {name, rows, length};
        std::printf("[26] case=%s M=%u L=%u\n", name, rows, length);
        DSA_TEST_CUDA(cudaGetDevice(&device));
        const auto status = kimi_comm_v5_sim_create(world, 4u << 20, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh);
        if (status != COMM_V5_OK) fail("kimi_comm_v5_sim_create", KIMI_FAST_ERR_RDMA, cudaSuccess, status);
        uint8_t agreed = 3u;
        for (unsigned r = 0; r < world; ++r) {
            current.rank = r;
            current.mesh = mesh;
            ranks[r].init(mesh, r, rows, length);
            agreed &= ranks[r].ws.overlap_capability(true);
        }
        for (auto& r : ranks) r.ws.dsa_overlap = agreed;
        DSA_TEST_CUDA(cudaDeviceSynchronize());
    }
    ~Mesh() {
        current.mesh = nullptr;
        kimi_comm_v5_sim_destroy(mesh);
    }

    float replay(kimi_v7::DsaDispatch policy, bool legacy, bool parity = false) {
        std::thread workers[world];
        float elapsed[world]{};
        for (unsigned r = 0; r < world; ++r) workers[r] = std::thread([&, r] {
            current = {name, ranks[r].rows, ranks[r].length, r, policy,
                       legacy ? (parity ? "legacy snapshot" : "legacy timing")
                              : (parity ? "candidate snapshot" : "candidate timing"), mesh};
            DSA_TEST_CUDA(cudaSetDevice(device));
            elapsed[r] = ranks[r].run(policy, legacy, parity);
            finish_sends(ranks[r].args.stream_main, "end of replay");
        });
        for (auto& worker : workers) worker.join();
        return *std::max_element(elapsed, elapsed + world);
    }
    float measure(kimi_v7::DsaDispatch policy, bool legacy) {
        for (unsigned i = 0; i < 3; ++i) replay(policy, legacy);
        float times[15];
        for (auto& t : times) t = replay(policy, legacy);
        std::sort(times, times + 15);
        return times[7];
    }
    void poison(int byte) {
        for (auto& r : ranks) {
            current.rank = r.mem.rank;
            auto owned_keys = [&](unsigned len) {
                unsigned tail = len % (world * 256), first = r.mem.rank * 256;
                return (len / (world * 256)) * 256 + (tail > first ? std::min(256u, tail - first) : 0u);
            };
            size_t first = owned_keys(r.start), n = owned_keys(r.length) - first;
            if (n) {
                DSA_TEST_CUDA(cudaMemset(r.mla_pages + first * 576, byte, n * 1152));
                DSA_TEST_CUDA(cudaMemset(r.dsa_pages + first * 128, byte, n * 256));
            }
            DSA_TEST_CUDA(cudaMemset(r.ws.sh_tmp_mla, byte, size_t(r.ws.sh_tmp_cap) * 1152));
            DSA_TEST_CUDA(cudaMemset(r.ws.sh_tmp_dsa, byte, size_t(r.ws.sh_tmp_dsa_cap) * 256));
            DSA_TEST_CUDA(cudaMemset(r.output, byte, r.key_bytes + r.out_bytes + r.hidden_bytes));
            DSA_TEST_CUDA(cudaMemset(r.ws.dev_arena, byte, r.ws.arena_bytes));
        }
        DSA_TEST_CUDA(cudaDeviceSynchronize());
    }
    bool compare(unsigned rows, unsigned length) {
        using namespace kimi_v7;
        current.phase = "legacy snapshot";
        current.policy = legacy_dsa_dispatch;
        poison(0xa5);
        replay(legacy_dsa_dispatch, true, true);
        bool ok = true;
        for (auto& r : ranks) {
            current.rank = r.mem.rank;
            r.reference = Storage::download(r.output, r.key_bytes + r.out_bytes + r.hidden_bytes);
            auto first = Storage::download(reinterpret_cast<const unsigned*>(r.output), KIMI_IDX_KEEP);
            for (unsigned i = 0; i < first.size(); ++i) ok &= first[i] == i;
            ok &= !std::memcmp(r.reference.data(), ranks[0].reference.data(), r.key_bytes);
        }
        const size_t hidden_offset = ranks[0].key_bytes + ranks[0].out_bytes;
        const auto& base = ranks[0].reference;
        bool nonzero = false;
        for (size_t i = hidden_offset; i < base.size(); i += sizeof(uint16_t)) {
            uint16_t bits;
            std::memcpy(&bits, base.data() + i, sizeof(bits));
            ok &= (bits & 0x7f80u) != 0x7f80u;
            nonzero |= (bits & 0x7fffu) != 0;
        }
        ok &= nonzero;
        if (!ok) {
            std::fprintf(stderr, "[26] FAIL case=%s M=%u L=%u invalid legacy snapshot\n", name, rows, length);
            return false;
        }
        float original = measure(legacy_dsa_dispatch, true);
        std::vector<DsaDispatch> policies{{8192, 16384, 8192}, {8192, 32768, 8192}, {16384, 32768, 16384}};
        auto same_build = [](const DsaDispatch& p) {
            return p.two_stage == prefill_dsa_dispatch.two_stage && p.prune_keys == prefill_dsa_dispatch.prune_keys &&
                   p.prune_slab == prefill_dsa_dispatch.prune_slab;
        };
        if (std::none_of(policies.begin(), policies.end(), same_build)) policies.push_back(prefill_dsa_dispatch);
        for (auto policy : policies) {
            current.phase = "candidate snapshot";
            current.policy = policy;
            poison(0x5a);
            replay(policy, false, true);
            uint64_t keys = 0, out = 0, hidden = 0;
            for (auto& r : ranks) {
                current.rank = r.mem.rank;
                auto got = Storage::download(r.output, r.key_bytes + r.out_bytes + r.hidden_bytes);
#if KIMI_PREFILL_DSA_THRESH_CHECK
                ok &= r.ws.threshold_entries > 0 && !r.ws.threshold_bad;
#endif
                keys += t10_bytes_diff(r.reference.data(), got.data(), r.key_bytes);
                out += t10_bytes_diff(r.reference.data() + r.key_bytes, got.data() + r.key_bytes, r.out_bytes);
                const size_t h = r.key_bytes + r.out_bytes;
                hidden += t10_bytes_diff(r.reference.data() + h, got.data() + h, r.hidden_bytes);
                ok &= !std::memcmp(r.reference.data() + h, ranks[0].reference.data() + h, r.hidden_bytes);
                if (length == 12288 && rows > r.ws.cfg.dsa_slab_m) ok &= r.paths.overlaps == 0;
                if (length == 16384 && policy.two_stage < length) ok &= r.paths.overlaps == 1;
                if (length == 86272 && r.table.min_own_keys <= policy.prune_keys)
                    ok &= r.paths.exhaustive_waves == 3;
            }
            ok &= !keys && !out && !hidden;
            float candidate = ok ? measure(policy, false) : 0.0f;
            printf("[26] M=%u L=%u stage/keys/slab=%u/%u/%u base_ms=%.3f tuned_ms=%.3f "
                   "key_diff_bytes=%llu mla_diff_bytes=%llu hidden_diff_bytes=%llu %s\n", rows, length, policy.two_stage,
                   policy.prune_keys, policy.prune_slab, original, candidate, (unsigned long long)keys,
                   (unsigned long long)out, (unsigned long long)hidden, ok ? "PASS" : "FAIL");
            if (!ok) return false;
        }
        return ok;
    }
};
#undef DSA_TEST_CUDA
} // namespace dispatch_test

static bool test_dsa_dispatch() {
    for (unsigned hot : {27u, 32u})
        for (bool sharded : {false, true})
            if (!dispatch_test::test_overflow_page(hot, sharded)) return false;
    for (const auto& shape : {std::pair<unsigned, unsigned>{4096, 12288}, {4096, 16384}, {4096, 49152},
                              {4096, 53248}, {1024, 48128}, {1024, 52224}, {65, 86272}, {65, 102401}}) {
        dispatch_test::Mesh mesh("layer parity", shape.first, shape.second);
        if (!mesh.compare(shape.first, shape.second)) return false;
    }
    // The last owner has cutoff+1 live keys after five complete round-robin tail pages.
    for (unsigned cutoff : {8192u, 16384u, 32768u}) {
        for (bool shard : {false, true}) {
            if (!shard && cutoff == 32768u) continue;
            for (unsigned above : {0u, 1u}) {
                unsigned length = shard ? dispatch_test::world * cutoff + above * ((dispatch_test::world - 1) * 256u + 1u) : cutoff + above;
                dispatch_test::Mesh mesh(shard ? "shard cutoff" : "slab cutoff", 65, length);
                kimi_v7::DsaDispatch policy{shard ? 8192u : 65536u, cutoff, cutoff};
                mesh.replay(policy, false, true);
                bool hit = true;
                for (auto& r : mesh.ranks) {
                    hit &= r.paths.bounds == above && r.paths.shard_prunes == (shard ? above : 0u) &&
                           r.paths.slab_prunes == (shard ? 0u : above);
#if KIMI_PREFILL_DSA_THRESH_CHECK
                    hit &= r.ws.threshold_entries && !r.ws.threshold_bad;
#endif
                }
                const auto& c = mesh.ranks[0].paths;
                printf("[26] %s keys=%u bounds=%u shard_prunes=%u slab_prunes=%u %s\n",
                       shard ? "shard" : "slab", cutoff + above, c.bounds, c.shard_prunes,
                       c.slab_prunes, hit ? "PASS" : "FAIL");
                if (!hit) return false;
            }
        }
    }
#if KIMI_PREFILL_DSA_THRESH_CHECK
    dispatch_test::Mesh fault("omitted KV write", 65, 12288);
    fault.poison(0x5a);
    for (auto& r : fault.ranks) r.test_missed_commit = true;
    fault.replay({8192, 16384, 8192}, false, true);
    bool detected = true;
    for (auto& r : fault.ranks) detected &= r.commit_calls == 2 && r.ws.threshold_bad > 0;
    printf("[26] omitted KV write detected %s\n", detected ? "PASS" : "FAIL");
    if (!detected) return false;
#endif
    return true;
}
