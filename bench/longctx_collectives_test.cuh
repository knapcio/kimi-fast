#pragma once
#include "../src/longctx_collectives.cuh"
#include "../sched_v7/sched_page.h"

namespace ctrl_test {
constexpr uint32_t ranks = 6, keep = 2048;
using kimi::longctx::KvGather;
using kimi::longctx::DsaOutput;

static void check_cuda(cudaError_t rc, int line) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "longctx test line %d: %s\n", line, cudaGetErrorString(rc));
        std::exit(2);
    }
}
#define CTRL_CUDA(op) check_cuda((op), __LINE__)

struct Shape {
    uint32_t m, send, upper, peak;
    bool pool;
    bool two_owners = false;
};

__host__ __device__ inline uint32_t slab_word(uint32_t i, uint32_t seed) {
    return (i ^ (seed * 0x7f4a7c15u)) * 0x9e3779b9u;
}

__global__ void fill_slab(uint32_t* words, uint32_t count, uint32_t rank) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        words[i] = slab_word(i, rank);
}

struct DeviceRank {
    CommV5DevMem mem{};
    cudaStream_t stream{};
    cudaGraphExec_t exec[2]{};
    cudaEvent_t begin{}, end{};
    std::vector<void*> allocations;
    template<class T> T* alloc(size_t n) {
        T* p = nullptr;
        CTRL_CUDA(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
        allocations.push_back(p);
        return p;
    }
    template<class T> T* upload(const std::vector<T>& data) {
        T* p = alloc<T>(data.size());
        if (!data.empty()) {
            CTRL_CUDA(cudaMemcpyAsync(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
            CTRL_CUDA(cudaStreamSynchronize(stream));
        }
        return p;
    }

    ~DeviceRank() {
        for (auto graph : exec) if (graph) cudaGraphExecDestroy(graph);
        for (void* p : allocations) cudaFree(p);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        if (stream) cudaStreamDestroy(stream);
    }
};

struct Rank : DeviceRank {
    uint32_t* output[2]{};
    uint32_t words{};
    KvGather kv{};
    uint32_t* slab_words{};
    uint32_t slab_size{};
    float* scores{};
    uint32_t *pos{}, *slots{}, *counts{};
    const CtxV6BatchDsaSeqDesc* desc{};

    std::vector<uint32_t> host_pos, host_slots, host_counts, out_rows;
    std::vector<float> host_scores;
    std::vector<uint64_t> host_keys;

    void init_keys(Shape s) {
        scores = alloc<float>(s.m * keep);
        slots = alloc<uint32_t>(s.m * keep);
        pos = alloc<uint32_t>(s.m * keep);
        counts = alloc<uint32_t>(s.m);
        std::vector<uint32_t> depths(s.m);
        for (uint32_t j = 0; j < s.m; ++j) depths[j] = (j + 1u) / 2u;
        CtxV6BatchDsaSeqDesc d{};
        d.staged_count = s.m;
        d.d_node_depths = upload(depths);
        d.committed_kv_len = s.upper > 9728 ? 131072u : 32768u;
        desc = upload(std::vector<CtxV6BatchDsaSeqDesc>{d});
    }

    void prepare_keys(Shape s, uint32_t replay) {
        host_scores.resize(s.m * keep);
        host_slots.resize(s.m * keep);
        host_pos.resize(s.m * keep);
        host_counts.resize(s.m);
        const uint32_t committed = s.upper > 9728 ? 131072u : 32768u;
        for (uint32_t row = 0; row < s.m; ++row) {
            host_counts[row] = row == 0 && mem.rank == 5 - replay ? 0 : s.send - (row + mem.rank + replay) % 17;
            for (uint32_t j = 0; j < host_counts[row]; ++j) {
                const uint32_t i = row * keep + j;
                host_scores[i] = j == 0 ? -0.0f : float(((s.send - j) >> 3u) + replay);
                host_slots[i] = host_pos[i] = (j * ranks + mem.rank + row + replay * 17) % committed;
                if (mem.rank == 0 && j <= row) {
                    host_slots[i] = 0x80000000u | j;
                    host_pos[i] = committed + (j + 1u) / 2u;
                }
            }
        }
        const size_t bytes = size_t(s.m) * keep * sizeof(uint32_t);
        CTRL_CUDA(cudaMemcpyAsync(scores, host_scores.data(), bytes, cudaMemcpyHostToDevice, stream));
        CTRL_CUDA(cudaMemcpyAsync(pos, host_pos.data(), bytes, cudaMemcpyHostToDevice, stream));
        CTRL_CUDA(cudaMemcpyAsync(slots, host_slots.data(), bytes, cudaMemcpyHostToDevice, stream));
        CTRL_CUDA(cudaMemcpyAsync(counts, host_counts.data(), s.m * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    }

    uint32_t init_kv(Shape s) {
        std::vector<uint32_t> off(ranks), cnt(ranks);
        auto& keys = host_keys;
        uint32_t other_rows = s.m * keep - s.peak;
        for (uint32_t r = 0; r < ranks; ++r) {
            off[r] = uint32_t(keys.size());
            // Rank 4 is empty. The paired shape gives ranks 1 and 3 equal tails.
            cnt[r] = r == 3 ? s.peak : (r == 4 ? 0 : s.peak / (6 + r));
            if (s.two_owners && r == 1) cnt[r] = s.peak;
            if (r != 3) {
                cnt[r] = std::min(cnt[r], other_rows);
                other_rows -= cnt[r];
            }
            for (uint32_t j = 0; j < cnt[r]; ++j) {
                const uint32_t page = j / 256u;
                const uint32_t gp = page % 3 == 2 ? SCHED_PAGE_REPL_BIT | page : page * ranks + r;
                keys.push_back((uint64_t(r) << 40) | (uint64_t(gp) << 8) | (j & 255u));
            }
        }
        const uint32_t peak = *std::max_element(cnt.begin(), cnt.end());
        kv.keys = upload(keys);
        kv.counts = upload(cnt);
        kv.offs = upload(off);
        kv.meta = upload(std::vector<uint32_t>{uint32_t(keys.size()), peak});
        kv.pages = std::max(1u, (cnt[mem.rank] + 255u) / 256u);
        kv.page_stride = 2u * 256u * 576u;
        slab_size = kv.pages * uint32_t(kv.page_stride) / 2u;
        slab_words = alloc<uint32_t>(slab_size);
        kv.slab = reinterpret_cast<__nv_bfloat16*>(slab_words) + 256u * 576u;
        const uint32_t n = uint32_t(keys.size());
        if (!s.pool) return n + 1;
        out_rows.resize(n);
        if (n > kimi::rkv::kPoolRows) std::exit(2);
        // 2053 is coprime to 6144, so every miss writes a distinct, non-contiguous pool row.
        for (uint32_t i = 0; i < n; ++i) out_rows[i] = kimi::rkv::kUniqueRows + (i * 2053 + 17) % kimi::rkv::kPoolRows;
        kv.out_rows = upload(out_rows);
        return kimi::rkv::kUniqueRows + kimi::rkv::kPoolRows + 1;
    }

    void init(CommV5SimMesh* mesh, uint32_t rank, Shape s) {
        mem = kimi_comm_v5_sim_dev_mem(mesh, rank);
        CTRL_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CTRL_CUDA(cudaEventCreate(&begin));
        CTRL_CUDA(cudaEventCreate(&end));
        init_keys(s);
        const uint32_t kv_rows = init_kv(s);
        const uint32_t entries = s.m * ranks * keep;
        const uint32_t kv_word = (3u * entries + s.m * ranks + 3u) & ~3u;
        words = kv_word + kv_rows * (1152u / 4u);
        for (uint32_t variant = 0; variant < 2; ++variant) {
            auto* p = output[variant] = alloc<uint32_t>(words);
            DsaOutput out{reinterpret_cast<float*>(p), p + entries, p + 2 * entries, p + 3 * entries};
            kv.out = reinterpret_cast<__nv_bfloat16*>(p + kv_word);
            cudaGraph_t graph{};
            CTRL_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            kimi::longctx::gather_dsa(mem, scores, pos, slots, counts, s.m, keep, s.send, out,
                                      variant ? desc : nullptr, stream);
            kimi::longctx::gather_kv(mem, kv, s.upper, variant != 0, stream);
            CTRL_CUDA(cudaStreamEndCapture(stream, &graph));
            size_t nodes = 0;
            CTRL_CUDA(cudaGraphGetNodes(graph, nullptr, &nodes));
            const uint32_t rounds = (s.upper + 607u) / 608u;
            if (nodes != 1u + (variant ? std::min(rounds, 3u) : rounds)) {
                std::fprintf(stderr, "unexpected graph size %zu for upper=%u variant=%u\n", nodes, s.upper, variant);
                std::exit(2);
            }
            CTRL_CUDA(cudaGraphInstantiate(&exec[variant], graph, nullptr, nullptr, 0));
            CTRL_CUDA(cudaGraphDestroy(graph));
        }
    }
};

// Rebuild the complete destination, including sentinels in the DSA wire padding
// and untouched bytes outside the payload. Every receiving rank has the same oracle.
static std::vector<uint32_t> expected_output(const Rank (&rank)[ranks], Shape s, uint32_t replay, int poison) {
    std::vector<uint32_t> expected(rank[0].words);
    std::memset(expected.data(), poison, expected.size() * sizeof(uint32_t));
    const uint32_t entries = s.m * ranks * keep;
    for (uint32_t row = 0; row < s.m; ++row) {
        for (uint32_t r = 0; r < ranks; ++r) {
            const auto& src = rank[r];
            const uint32_t rr = row * ranks + r, count = src.host_counts[row];
            expected[3 * entries + rr] = count;
            for (uint32_t j = 0; j < s.send; ++j) {
                const uint32_t i = rr * keep + j, k = row * keep + j;
                float score = j < count ? src.host_scores[k] : -1e38f;
                std::memcpy(&expected[i], &score, sizeof(score));
                expected[entries + i] = j < count ? src.host_pos[k] : 0xffffffffu;
                expected[2 * entries + i] = j < count ? src.host_slots[k] : 0xffffffffu;
            }
        }
    }
    const auto& spec = rank[0];
    const uint32_t kv_base = (3 * entries + s.m * ranks + 3u) & ~3u;
    constexpr uint32_t row_words = 1152u / sizeof(uint32_t);
    for (uint32_t i = 0; i < spec.host_keys.size(); ++i) {
        const uint64_t key = spec.host_keys[i];
        const uint32_t owner = uint32_t(key >> 40), gp = uint32_t(key >> 8);
        const uint32_t page = sched_page_local_index(gp, ranks);
        const uint32_t slab_row = (2 * page + 1) * 256u + uint32_t(key & 255u);
        const uint32_t dst = s.pool ? spec.out_rows[i] : i;
        for (uint32_t w = 0; w < row_words; ++w)
            expected[kv_base + dst * row_words + w] = slab_word(slab_row * row_words + w, owner + replay * ranks);
    }
    return expected;
}

static size_t check_replays(CommV5SimMesh* mesh, Rank (&rank)[ranks], Shape s) {
    size_t mismatch = 0;
    for (uint32_t replay = 0; replay < 2; ++replay) {
        const int poison = replay ? 0x5a : 0xa5;
        for (auto& r : rank) r.prepare_keys(s, replay);
        const auto expected = expected_output(rank, s, replay, poison);
        std::vector<uint32_t> actual(expected.size());
        const size_t bytes = actual.size() * sizeof(uint32_t);
        for (auto& r : rank)
            fill_slab<<<64, 256, 0, r.stream>>>(r.slab_words, r.slab_size, r.mem.rank + replay * ranks);
        for (uint32_t v = 0; v < 2; ++v) {
            for (auto& r : rank) CTRL_CUDA(cudaMemsetAsync(r.output[v], poison, bytes, r.stream));
            CTRL_CUDA(cudaDeviceSynchronize());
            for (auto& r : rank) CTRL_CUDA(cudaGraphLaunch(r.exec[v], r.stream));
            CTRL_CUDA(cudaDeviceSynchronize());
            for (auto& r : rank) {
                if (kimi_comm_v5_sim_get_error(mesh, r.mem.rank) != COMM_V5_OK) {
                    std::fprintf(stderr, "transport fault on rank %u replay %u\n", r.mem.rank, replay);
                    std::exit(2);
                }
                CTRL_CUDA(cudaMemcpy(actual.data(), r.output[v], bytes, cudaMemcpyDeviceToHost));
                if (std::memcmp(actual.data(), expected.data(), bytes) == 0) continue;
                auto* got = reinterpret_cast<const unsigned char*>(actual.data());
                auto* want = reinterpret_cast<const unsigned char*>(expected.data());
                for (size_t i = 0; i < bytes; ++i) {
                    if (got[i] == want[i]) continue;
                    if (mismatch++ == 0)
                        std::fprintf(stderr, "rank %u replay %u variant %u byte %zu: got %02x expected %02x\n",
                                     r.mem.rank, replay, v, i, unsigned(got[i]), unsigned(want[i]));
                }
            }
        }
    }
    return mismatch;
}

static bool run_shape(CommV5SimMesh* mesh, Shape s) {
    Rank rank[ranks];
    for (uint32_t r = 0; r < ranks; ++r) rank[r].init(mesh, r, s);
    CTRL_CUDA(cudaDeviceSynchronize());
    const size_t mismatch = check_replays(mesh, rank, s);
    float us[2][15]{};
    for (int iter = -3; iter < 15; ++iter) {
        for (int ab = 0; ab < 2; ++ab) {
            const int v = ab ^ ((iter + 3) & 1);
            for (auto& r : rank) {
                CTRL_CUDA(cudaEventRecord(r.begin, r.stream));
                CTRL_CUDA(cudaGraphLaunch(r.exec[v], r.stream));
                CTRL_CUDA(cudaEventRecord(r.end, r.stream));
            }
            float longest = 0;
            for (auto& r : rank) {
                CTRL_CUDA(cudaEventSynchronize(r.end));
                if (kimi_comm_v5_sim_get_error(mesh, r.mem.rank) != COMM_V5_OK) {
                    std::fprintf(stderr, "longctx transport fault on rank %u, M=%u upper=%u peak=%u\n",
                                 r.mem.rank, s.m, s.upper, s.peak);
                    return false;
                }
                float ms;
                CTRL_CUDA(cudaEventElapsedTime(&ms, r.begin, r.end));
                longest = std::max(longest, ms * 1000.f);
            }
            if (iter >= 0) us[v][iter] = longest;
        }
    }
    for (auto& samples : us) std::sort(samples, samples + 15);
    std::printf("M=%u send=%u upper=%u peak=%u pool=%u legacy_us=%.2f slim_us=%.2f byte_mismatches=%zu\n",
                s.m, s.send, s.upper, s.peak, unsigned(s.pool), us[0][7], us[1][7], mismatch);
    return mismatch == 0;
}

#if KIMI_REMOTE_KV_CACHE
struct CacheRank : DeviceRank {
    static constexpr uint32_t selected = 1500, pages = 7, row_words = kimi::rkv::kRowBytes / 4;
    std::unique_ptr<kimi::KimiEngine> engine = std::make_unique<kimi::KimiEngine>();
    uint32_t* in_slots{};

    void init(CommV5SimMesh* mesh, uint32_t rank, bool slim) {
        auto& e = *engine;
        auto& ba = e.batch_arena;
        e.cfg.rank = rank;
        e.cfg.world_size = ranks;
        e.sharded_kv = true;
        e.comm_mem = kimi_comm_v5_sim_dev_mem(mesh, rank);
        e.longctx_mode = slim ? kimi::longctx::slim_bit : 0;
        CTRL_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        std::vector<uint32_t> table(pages);
        for (uint32_t p = 0; p < pages; ++p) table[p] = p * ranks + (p == 0 ? 1u : 3u);
        ba.uu_seq_gpages_ptrs = upload<const uint32_t*>({upload(table)});
        ba.uu_seq_n_gp = upload<uint32_t>({pages});
        ba.uu_row_seq = upload<uint32_t>({0});
        ba.uu_row_mode = upload<uint32_t>({0});
        ba.uu_row_comm = upload<uint32_t>({pages * 256});
        ba.uu_buf_A = alloc<uint64_t>(keep);
        ba.uu_cnt_A = alloc<uint32_t>(1);
        ba.uu_unique_keys = alloc<uint64_t>(keep);
        ba.uu_owner_offs = alloc<uint32_t>(kimi::rkv::kOwnerSlots);
        ba.uu_owner_cnts = alloc<uint32_t>(kimi::rkv::kOwnerSlots);
        ba.uu_meta = alloc<uint32_t>(kimi::rkv::kMetaWords);
        ba.uu_remap_slots = alloc<uint32_t>(keep);
        ba.uu_row_out_cnts = alloc<uint32_t>(1);
        kimi::BatchStepGpuMeta step{};
        step.c1_kv_epoch = 1;
        ba.d_step_meta = upload<kimi::BatchStepGpuMeta>({step});
        const auto state_bytes = kimi::rkv::ArenaView::state_bytes(1);
        auto* state = alloc<uint8_t>(state_bytes);
        ba.rkv.bind(state, 1);
        ba.gathered_kv = alloc<__nv_bfloat16>(size_t(ba.rkv.rows_total) * 576);
        CTRL_CUDA(cudaMemsetAsync(state, 0, state_bytes, stream));
        CTRL_CUDA(cudaMemsetAsync(ba.gathered_kv, 0xa5, size_t(ba.rkv.rows_total) * kimi::rkv::kRowBytes, stream));
        in_slots = alloc<uint32_t>(keep);
        auto* counts = upload<uint32_t>({selected + 2});
        auto* slab = alloc<uint32_t>(pages * 256 * row_words);
        fill_slab<<<64, 256, 0, stream>>>(slab, pages * 256 * row_words, rank);
        CTRL_CUDA(cudaStreamSynchronize(stream));
        cudaGraph_t graph{};
        CTRL_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        CTRL_CUDA(e.launch_uu_delta_kv(reinterpret_cast<__nv_bfloat16*>(slab), 256 * 576, pages,
                                       1, in_slots, counts, 2432, 0, stream));
        CTRL_CUDA(cudaStreamEndCapture(stream, &graph));
        CTRL_CUDA(cudaGraphInstantiate(&exec[0], graph, nullptr, nullptr, 0));
        CTRL_CUDA(cudaGraphDestroy(graph));
    }

    bool verify(const std::vector<uint32_t>& slots, uint32_t misses) const {
        const auto& ba = engine->batch_arena;
        uint32_t count{}, meta[kimi::rkv::kMetaWords]{};
        CTRL_CUDA(cudaMemcpy(&count, ba.uu_row_out_cnts, sizeof(count), cudaMemcpyDeviceToHost));
        CTRL_CUDA(cudaMemcpy(meta, ba.rkv.miss_meta, sizeof(meta), cudaMemcpyDeviceToHost));
        if (count != slots.size() || meta[kimi::rkv::kMetaRows] != misses ||
            meta[kimi::rkv::kMetaUnion] != selected || meta[kimi::rkv::kMetaIdentity] != 0) return false;
        std::vector<uint32_t> remap(count), pool(kimi::rkv::kPoolRows * row_words);
        CTRL_CUDA(cudaMemcpy(remap.data(), ba.uu_remap_slots, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        const auto* pool_begin = ba.gathered_kv + size_t(kimi::rkv::kUniqueRows) * 576;
        CTRL_CUDA(cudaMemcpy(pool.data(), pool_begin, pool.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < selected; ++i) {
            const uint32_t dst = remap[i] - kimi::rkv::kUniqueRows;
            if (dst >= kimi::rkv::kPoolRows) return false;
            const uint32_t owner = slots[i] < 256 ? 1 : 3;
            for (uint32_t w = 0; w < row_words; ++w)
                if (pool[dst * row_words + w] != slab_word(slots[i] * row_words + w, owner)) return false;
        }
        return remap[selected] == slots[selected] && remap[selected + 1] == slots[selected + 1];
    }
};

static bool check_cache(CommV5SimMesh* mesh, bool slim) {
    CacheRank rank[ranks];
    for (uint32_t r = 0; r < ranks; ++r) rank[r].init(mesh, r, slim);
    constexpr uint32_t n = CacheRank::selected;
    std::vector<uint32_t> slots(n + 2);
    slots[n] = CTX_V6_STAGED_BIT;
    slots[n + 1] = CTX_V6_INVALID_SLOT;
    for (uint32_t pass = 0; pass < 3; ++pass) {
        const uint32_t shift = pass == 0 ? 0 : 101;
        const uint32_t misses = pass == 0 ? n : (pass == 1 ? shift : 0);
        for (uint32_t j = 0; j < n; ++j) slots[j] = n - 1 - j + shift;
        for (auto& r : rank)
            CTRL_CUDA(cudaMemcpyAsync(r.in_slots, slots.data(), slots.size() * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice, r.stream));
        for (auto& r : rank) CTRL_CUDA(cudaGraphLaunch(r.exec[0], r.stream));
        CTRL_CUDA(cudaDeviceSynchronize());
        for (uint32_t r = 0; r < ranks; ++r) {
            if (kimi_comm_v5_sim_get_error(mesh, r) != COMM_V5_OK || !rank[r].verify(slots, misses)) {
                std::fprintf(stderr, "cache parity failure, slim=%u rank=%u pass=%u expected_misses=%u\n",
                             unsigned(slim), r, pass, misses);
                return false;
            }
        }
    }
    std::printf("cache replay slim=%u cold_misses=1500 warm_misses=101 repeat_misses=0 PASS\n", unsigned(slim));
    return true;
}
#endif

static int run() {
    CommV5SimMesh* mesh = nullptr;
    if (kimi_comm_v5_sim_create(ranks, 256u << 10u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) != COMM_V5_OK) return 2;
    const Shape shapes[] = {
        {1,1056,608,19,false}, {4,1568,2432,1500,true,true},
        {1,544,608,0,true}, {2,800,1216,607,true}, {3,1056,1216,608,false},
        {4,1568,2432,609,true}, {5,2048,2432,1215,false}, {6,2048,4864,1216,true},
        {7,2048,9728,1217,true}, {8,2048,9728,1824,false}, {9,2048,19456,1825,true},
        {10,2048,19456,17,true}, {11,2048,32768,2450,true}, {12,2048,32768,5000,false},
        {13,2048,32768,256,false}, {14,2048,19456,3000,true}, {15,2048,32768,608,false},
        {16,2048,32768,0,false}, {16,2048,32768,32768,false}, {16,2048,32768,1,true}
    };
    bool ok = true;
    for (Shape s : shapes) {
        s.pool = s.pool && kimi::rkv::kEnabled;
        if (!run_shape(mesh, s)) { ok = false; break; }
    }
#if KIMI_REMOTE_KV_CACHE
    if (ok) ok = check_cache(mesh, false) && check_cache(mesh, true);
#endif
    kimi_comm_v5_sim_destroy(mesh);
    return ok ? 0 : 1;
}
#undef CTRL_CUDA
}  // namespace ctrl_test
