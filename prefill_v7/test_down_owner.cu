// Test the private layer boundary with the serving workspace, slot allocator and stream handoffs.
#include <cuda_runtime.h>
namespace {
void finish_sim_sends(cudaStream_t stream);
}
#define KIMI_PREFILL_SIM_SENDS_READY(stream) finish_sim_sends(stream)
#include "../src/kimi_prefill_v7_bridge.cu"
#undef KIMI_PREFILL_SIM_SENDS_READY
#include "../src/kimi_prefill_v7_replica.cu"

#include <array>
#include <memory>
#include <pthread.h>
#include <random>
#include <thread>

namespace {
using namespace kimi_prefill_v7;
constexpr uint32_t ranks = KIMI_TP_RANKS;
constexpr uint32_t hidden = KIMI_HIDDEN;
constexpr uint32_t latent = KIMI_ROUTED_HIDDEN;

void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "[17] failed: %s\n", what);
        std::exit(1);
    }
}

void checked(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}

void check_comm(const CommV5SimMesh* sim, uint32_t rank) {
    const auto rc = kimi_comm_v5_sim_get_error(sim, rank);
    if (rc != COMM_V5_OK) {
        std::fprintf(stderr, "[17] rank %u communication failed (status=%d)\n", rank, int(rc));
        std::exit(1);
    }
}

template<class Fn> void each_rank(Fn fn) {
    std::array<std::thread, ranks> workers;
    for (uint32_t r = 0; r < ranks; ++r) workers[r] = std::thread([&, r] { checked(cudaSetDevice(0)); fn(r); });
    for (auto& worker : workers) worker.join();
}

struct RankBarrier {
    pthread_barrier_t barrier;
    RankBarrier() { require(pthread_barrier_init(&barrier, nullptr, ranks) == 0, "initialize rank barrier"); }
    ~RankBarrier() { pthread_barrier_destroy(&barrier); }
    void wait() { pthread_barrier_wait(&barrier); }
};

// A rank with no local rows can launch a wait before the row owner's normalization
// even launches. Retire every send on its actual stream (main or side) first.
void finish_sim_sends(cudaStream_t stream) {
    static RankBarrier producers;
    checked(cudaStreamSynchronize(stream));
    producers.wait();
}

struct Rank {
    CommV5DevMem mem{};
    PrefillV7Workspace ws{};
    PrefillV7RunArgs args{};
    PrefillReplicaSet replicas{};
    std::array<kimi::LoadedLayer, 2> layers{};
    kimi::LoadedLayer& weights = layers[1];
    kimi_v7::Mxfp8WeightV7 packed{};
    cudaStream_t main{}, side{};
    cudaEvent_t done{};
    std::unique_ptr<PrefillChunk> chunk;

    void init(const std::string& model, const CommV5DownRouterDesc& dr) {
        kimi::Exlr8Loader loader(model, mem.rank, ranks);
        require(loader.load_layer(1u, weights, true), "load layer 1");
        weights.moe_tp6_buf.free();  // This boundary ends before expert dispatch.
        checked(cudaStreamCreateWithFlags(&main, cudaStreamNonBlocking));
        checked(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        checked(cudaEventCreate(&done));
        checked(cudaEventCreateWithFlags(&args.ev_split, cudaEventDisableTiming));
        checked(cudaEventCreateWithFlags(&args.ev_join, cudaEventDisableTiming));
        PrefillV7Config cfg;
        cfg.rdma_enabled = cfg.tp6_sharded_moe_dense = true;
        cfg.world_size = ranks;
        cfg.max_kv_len = cfg.max_chunk_m;
        require(ws.alloc(cfg) && ws.cfg.max_chunk_m == 4096, "4096-row bridge workspace");
        args.comm_mem = &mem;
        args.dr_desc = &dr;
        args.stream_main = main;
        args.stream_side = side;
        ws.replicas = &replicas;
    }

    void stage(bool v7, RankBarrier& boundary, const CommV5SimMesh* sim) {
        if (v7) {
            require(packed.alloc(weights.down_count, hidden) &&
                    kimi_v7::launch_repack_mxfp8_v7(weights.w_down_proj, weights.s_down_proj, packed, main),
                    "prepare pre-repacked model weights");
            weights.w_down_proj = reinterpret_cast<uint8_t*>(packed.d_w);
            weights.s_down_proj = reinterpret_cast<uint8_t*>(packed.d_s);
        }
        args.weights_v7_repacked = v7;
        require(replicas.free(), "release previous replicas");
        PrefillReplicaLayout layout;
        layout.down = true;
        layout.weights_v7 = v7;
        layout.count = 1;
        layout.indices[0] = 1;
        RepGather gather(nullptr, &mem, layers.data(), true, main, replicas, layout);
        require(gather.allocate() == KIMI_FAST_OK, "allocate replica and staging buffers");
        require((gather.rows_per_rank + gather.wave_rows - 1) / gather.wave_rows <= COMM_V5_PREFILL_SLOTS - 1,
                "one layer must fit before the control-plane slot retirement");
        gather.stage_own_blob(0);
        require(gather.local_ok, "stage local shared and router weights");
        require(gather.stage_down(weights), "stage local Down weights");
        // All six ranks share one device. Complete every producer before a polling wait can
        // occupy its CUDA connection. These barriers are outside the timed layer schedule.
        for (uint32_t off = 0; off < gather.rows_per_rank; off += gather.wave_rows) {
            gather.send_wave(off);
            checked(cudaStreamSynchronize(main));
            boundary.wait();
            gather.wait_wave(off);
        }
        checked(cudaStreamSynchronize(main));
        boundary.wait();
        check_comm(sim, mem.rank);
        gather.store_shards(0);
        checked(cudaStreamSynchronize(main));
        require(gather.local_ok, "copy received shards and headers");
        if (!gather.headers_ok()) {
            for (uint32_t peer = 0; peer < ranks; ++peer) {
                const auto& h = gather.hdr_recv[peer];
                std::fprintf(stderr, "[17] receiver=%u peer=%u magic=%08x layer=%u rank=%u off=%u count=%u\n",
                             mem.rank, peer, h.magic, h.layer, h.rank, h.router_off, h.router_cnt);
            }
            require(false, "verify received router headers");
        }
        require(gather.free_stage() == KIMI_FAST_OK, "free replica staging buffers");
        gather.bind_pointers();
        replicas.ranks = ranks;
        replicas.shared = replicas.router = replicas.down = true;
    }

    void prepare(uint32_t M, bool pp) {
        chunk.reset(new PrefillChunk{ws, args, nullptr, M, 0, false, false, nullptr});
        auto& c = *chunk;
        c.rdma = c.seq_sp = c.tp6_sharded = true;
        c.st = main;
        c.st_side = pp ? side : main;
        c.use_side = pp;
        c.bind_sp_buffers();
        require(c.prepare_attention_layout() == KIMI_FAST_OK && c.pingpong_active == pp, "chunk geometry");
        c.prepare_ffn_workspace();
        require(M == 1 || c.rt_rep(weights, 1) != nullptr, "admit router replicas");
        // Start at the residual bank after the attention reduce-scatter. Each physical owner row differs.
        std::mt19937 rng(8011u + 13u * mem.rank + M);
        const uint32_t rows = pp ? c.my_pp_rows : c.my_rows;
        std::vector<__nv_bfloat16> input(size_t(rows) * hidden);
        c.bank_cnt = 1;
        for (uint32_t bank = 0; bank <= c.bank_cnt; ++bank) {
            for (auto& x : input) x = __float2bfloat16((int(rng() % 8191) - 4095) / 2048.0f);
            if (rows) {
                checked(cudaMemcpyAsync(ws.bank[bank], input.data(), input.size() * sizeof(input[0]),
                                        cudaMemcpyHostToDevice, main));
                checked(cudaStreamSynchronize(main));
            }
        }
    }

    void arm(bool owner) {
        replicas.down = owner;
        chunk->owner_down_layer = chunk->use_owner_down({weights, 1});
        require(chunk->owner_down_layer == (owner && chunk->M >= ranks), "unexpected owner dispatch");
        // A missing producer or receiver must not inherit the previous arm's correct bytes.
        const size_t M = chunk->M;
        const int poison = (owner ? 0x40 : 0x20) + mem.rank;
        checked(cudaMemsetAsync(ws.down_lat, poison, M * latent * 2, main));
        checked(cudaMemsetAsync(ws.topk_ids, poison, M * KIMI_TOP_K * 4, main));
        checked(cudaMemsetAsync(ws.topk_gates, poison, M * KIMI_TOP_K * 4, main));
        checked(cudaMemsetAsync(ws.proj_out, poison, M * hidden * 2, main));
        checked(cudaMemsetAsync(ws.norm_bf16, poison, M * hidden * 2, main));
        checked(cudaMemsetAsync(ws.r_cands, poison, M * KIMI_TOP_K * sizeof(kimi::RouterCand), main));
        checked(cudaMemsetAsync(ws.sp_fp8_buf, 0x7f, size_t(ws.bank_rows_cap) * hidden, main));
        checked(cudaMemsetAsync(ws.sp_sc_buf, 0xff, size_t(ws.bank_rows_cap) * hidden / 32, main));
        checked(cudaStreamSynchronize(main));
    }

    void run() {
        auto& c = *chunk;
        PrefillLayer layer{weights, 1};
        if (c.pingpong_active) {
            const bool rt_local = c.rt_rep(weights, layer.l) != nullptr;
            require(c.normalize_pp_mlp_half(layer, 0, rt_local) && c.normalize_pp_mlp_half(layer, 1, rt_local),
                    "normalize owner halves");
            require(c.join_pp_mlp(layer) == KIMI_FAST_OK, "route H0 and join H1");
        }
        require(c.route_moe_and_launch_shared(layer) == KIMI_FAST_OK, "route, project and gather");
        checked(kimi::attn_res_take_launch_error());
        checked(cudaEventRecord(done, main));
        checked(cudaStreamSynchronize(main));
        if (c.use_side) checked(cudaStreamSynchronize(side));
    }

    ~Rank() {
        chunk.reset();
        replicas.free();
        ws.free();
        packed.free();
        weights.shared_k2_buf.free();
        weights.dense_buf.free();
        if (done) cudaEventDestroy(done);
        if (args.ev_split) cudaEventDestroy(args.ev_split);
        if (args.ev_join) cudaEventDestroy(args.ev_join);
        if (side) cudaStreamDestroy(side);
        if (main) cudaStreamDestroy(main);
    }
};

struct Output {
    std::array<std::vector<uint8_t>, 3> bytes;
    void read(const Rank& r) {
        const size_t M = r.chunk->M;
        const size_t sizes[] = {M * latent * 2, M * KIMI_TOP_K * 4, M * KIMI_TOP_K * 4};
        const void* src[] = {r.ws.down_lat, r.ws.topk_ids, r.ws.topk_gates};
        for (int i = 0; i < 3; ++i) {
            bytes[i].resize(sizes[i]);
            checked(cudaMemcpy(bytes[i].data(), src[i], sizes[i], cudaMemcpyDeviceToHost));
        }
    }
    void compare(const Output& ref, size_t (&diffs)[3]) const {
        for (int i = 0; i < 3; ++i) {
            for (size_t j = 0; j < bytes[i].size(); ++j) diffs[i] += bytes[i][j] != ref.bytes[i][j];
        }
    }
};

template<class Fn> float component_us(cudaStream_t st, Fn fn) {
    cudaEvent_t a, b;
    checked(cudaEventCreate(&a));
    checked(cudaEventCreate(&b));
    float ms[15];
    for (int i = -3; i < 15; ++i) {
        checked(cudaEventRecord(a, st));
        require(fn(), "component launch");
        checked(cudaEventRecord(b, st));
        checked(cudaEventSynchronize(b));
        if (i >= 0) checked(cudaEventElapsedTime(&ms[i], a, b));
    }
    checked(cudaEventDestroy(a));
    checked(cudaEventDestroy(b));
    std::sort(ms, ms + 15);
    return ms[7] * 1000;
}

void components(Rank& r, float (&us)[4]) {
    auto& c = *r.chunk;
    auto& ws = r.ws;
    const auto& L = r.weights;
    const uint32_t rows = c.pingpong_active ? c.my_pp_rows : c.my_rows;
    auto local = [&]() {
        if (!c.pingpong_active) return c.run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_down_proj, L.s_down_proj,
            ws.down_loc, c.M, L.down_count, hidden, c.ffn_stage_ptr, c.ffn_stage_cap);
        kimi_v7::Mxfp8WeightV7 w;
        if (c.try_repack_single(L.w_down_proj, L.s_down_proj, L.down_count, hidden, c.ffn_stage_ptr,
                                c.ffn_stage_cap, w, nullptr) != PrefillChunk::StageRepack::kReady) return false;
        const size_t elem = size_t(c.pp_M0) * hidden;
        return kimi_v7::launch_dense_mxfp8_prefill_v7(ws.norm_fp8, ws.norm_sc, w, ws.down_loc, c.pp_M0, r.main) &&
               kimi_v7::launch_dense_mxfp8_prefill_v7(ws.norm_fp8 + elem, ws.norm_sc + elem / 32, w,
                   ws.down_loc + size_t(c.pp_M0) * L.down_count, c.pp_M1, r.main);
    };
    us[0] = std::max(us[0], component_us(r.main, local));
    if (!c.owner_down_layer) return;
    us[1] = std::max(us[1], component_us(r.main, [&] { return c.project_owner_down({L, 1}, rows); }));
    us[2] = std::max(us[2], component_us(r.main, [&] {
        if (!c.pingpong_active) return c.pack_owner_region(0, c.my_r0, rows, 0, rows);
        return c.pack_owner_region(0, c.h0_r0, c.my_h0, 0, rows) &&
               c.pack_owner_region(c.pp_M0, c.h1_r0, c.my_h1, c.my_h0, rows);
    }));
    us[3] = std::max(us[3], component_us(r.main, [&] {
        owner_down::unpack<<<c.M, 256, 0, r.main>>>(ws.proj_out, ws.down_lat, ws.topk_ids, ws.topk_gates, nullptr);
        return cudaGetLastError() == cudaSuccess;
    }));
}

struct Mesh {
    CommV5SimMesh* sim{};
    CommV5DownRouterDesc dr{};
    Rank rank[ranks];
    cudaStream_t clock_stream{};
    cudaEvent_t start{};

    void init(const std::string& model) {
        require(kimi_comm_v5_sim_create(ranks, 4u << 20, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &sim) == COMM_V5_OK,
                "create simulated mesh");
        dr.total_down_cols = latent;
        dr.top_k = KIMI_TOP_K;
        dr.route_scale = 2.5f;
        for (uint32_t r = 0; r < ranks; ++r) {
            dr.down_cols[r] = owner_down::cols(r);
            dr.down_offs[r] = owner_down::offset(r);
            rank[r].mem = kimi_comm_v5_sim_dev_mem(sim, r);
            rank[r].init(model, dr);
        }
        checked(cudaStreamCreateWithFlags(&clock_stream, cudaStreamNonBlocking));
        checked(cudaEventCreate(&start));
    }

    void check_ranks() {
        for (uint32_t r = 0; r < ranks; ++r) check_comm(sim, r);
    }

    // One common start, one end event per receiver. Both arms include the simulated send barriers.
    float schedule_us() {
        float samples[15]{};
        RankBarrier boundary;
        each_rank([&](uint32_t r) {
            for (int i = -3; i < 15; ++i) {
                if (r == 0) checked(cudaEventRecord(start, clock_stream));
                boundary.wait();
                checked(cudaStreamWaitEvent(rank[r].main, start, 0));
                checked(cudaStreamWaitEvent(rank[r].side, start, 0));
                rank[r].run();
                boundary.wait();
                if (r == 0 && i >= 0) {
                    for (auto& peer : rank) {
                        float ms;
                        checked(cudaEventElapsedTime(&ms, start, peer.done));
                        samples[i] = std::max(samples[i], ms);
                    }
                }
                boundary.wait();
            }
        });
        check_ranks();
        std::sort(samples, samples + 15);
        return 1000 * samples[7];
    }

    void compare_receivers(const Output& reference, size_t (&diffs)[3]) {
        Output actual;
        for (auto& r : rank) {
            actual.read(r);
            actual.compare(reference, diffs);
        }
    }

    bool shape(uint32_t M, bool pp) {
        for (auto& r : rank) r.prepare(M, pp);
        Output reference;
        size_t diffs[3]{};
        float total[2]{}, us[4]{};
        for (int owner = 0; owner <= 1; ++owner) {
            for (auto& r : rank) r.arm(owner);
            std::printf("[17] M=%u split=%u weights=%s arm=%s owner=%u\n", M, pp ? rank[0].chunk->pp_M0 : 0u,
                        rank[0].args.weights_v7_repacked ? "v7" : "L1", owner ? "owner" : "reference",
                        unsigned(rank[0].chunk->owner_down_layer));
            std::fflush(stdout);
            each_rank([&](uint32_t r) { rank[r].run(); });
            check_ranks();
            if (!owner) reference.read(rank[0]);
            compare_receivers(reference, diffs);
            total[owner] = schedule_us();
            compare_receivers(reference, diffs);
        }
        for (auto& r : rank) components(r, us);
        std::printf("[17] M=%u split=%u weights=%s owner=%u old_proj_us=%.1f owner_proj_us=%.1f "
                    "pack_us=%.1f unpack_us=%.1f old_schedule_us=%.1f owner_schedule_us=%.1f "
                    "down_diff_bytes=%zu id_diff_bytes=%zu gate_diff_bytes=%zu\n",
                    M, pp ? rank[0].chunk->pp_M0 : 0, rank[0].args.weights_v7_repacked ? "v7" : "L1",
                    unsigned(rank[0].chunk->owner_down_layer), us[0], us[1], us[2], us[3],
                    total[0], total[1], diffs[0], diffs[1], diffs[2]);
        return !diffs[0] && !diffs[1] && !diffs[2];
    }

    ~Mesh() {
        if (start) cudaEventDestroy(start);
        if (clock_stream) cudaStreamDestroy(clock_stream);
        if (sim) kimi_comm_v5_sim_destroy(sim);
    }
};
}  // namespace

bool test_owner_down(const std::string& model_dir) {
    Mesh mesh;
    mesh.init(model_dir);
    std::puts("[17] Single-GPU schedule times include synchronization between simulated ranks.");
    for (bool v7 : {false, true}) {
        RankBarrier stage_barrier;
        each_rank([&](uint32_t r) { mesh.rank[r].stage(v7, stage_barrier, mesh.sim); });
        for (uint32_t M : {1u, 2u, 5u, 6u, 7u, 31u, 128u, 255u, 256u, 257u, 511u, 512u, 1001u,
                           1535u, 1536u, 2048u, 4095u, 4096u}) {
            if (!mesh.shape(M, false) || (M >= 512 && !mesh.shape(M, true))) return false;
        }
    }
    return true;
}
