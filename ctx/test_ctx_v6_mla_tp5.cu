#include "kimi_ctx_v6.h"
#include "../pack/kimi_shard_geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

using Bf16 = __nv_bfloat16;
constexpr uint32_t ranks = 5u, rows = 4u;
constexpr uint32_t tp5_heads = kimi::shards::packed_attention_heads(ranks, 0u);
constexpr uint32_t page_count = 2048u, keep = 2048u;
constexpr uint32_t context = page_count * CTX_V6_PAGE_TOKENS;
constexpr uint32_t kv_width = CTX_V6_MLA_DIM;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void cuda_check(cudaError_t status) {
    check(status == cudaSuccess, cudaGetErrorString(status));
}

template <typename T> struct DeviceBuffer {
    explicit DeviceBuffer(size_t n) : count(n) { cuda_check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const T* data) {
        cuda_check(cudaMemcpy(ptr, data, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> download() const {
        std::vector<T> host(count);
        cuda_check(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }

    size_t count;
    T* ptr{};
};

using Key = std::array<Bf16, kv_width>;

Key make_key(uint32_t position) {
    Key key;
    for (uint32_t c = 0u; c < kv_width; ++c) {
        const uint32_t value = position * 1543u ^ (c * 7919u + (position >> (c % 13u)));
        key[c] = __float2bfloat16_rn(float(int(value % 3571u) - 1785) * 0.0001f);
    }
    return key;
}

struct Pages {
    CtxV6LayerPool info{};

    explicit Pages(uint32_t rank) {
        const CtxV6PoolConfig config{context, rank, ranks, 1u};
        check(ctx_v6_pool_init(&config, &info) == KIMI_FAST_OK, "allocate paged KV and DSA pool");
        check(info.max_logical_pages == page_count && info.max_local_pages == (rank < 3u ? 410u : 409u),
              "unexpected physical page budget");
        info.committed_kv_len = context;
        check(ctx_v6_check_capacity(&info, 1u) == KIMI_FAST_ERR_OOM, "accepted a commit beyond 512k");
    }
    ~Pages() { ctx_v6_pool_free(&info); }

    void write(uint32_t slot, const Key& key) {
        const uint32_t phys = (slot / CTX_V6_PAGE_TOKENS) / ranks;
        const uint32_t off = slot % CTX_V6_PAGE_TOKENS;
        cuda_check(cudaMemcpy(info.d_mla_pages + (size_t(phys) * CTX_V6_PAGE_TOKENS + off) * kv_width,
                             key.data(), sizeof(Key), cudaMemcpyHostToDevice));
    }
};

__host__ __device__ uint32_t score_key(uint32_t position) {
    return position < context ? (position * 37u) % 257u : 512u;
}

__global__ void seed_dsa_keys(Bf16* keys, uint32_t rank, uint32_t count) {
    const uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= count) return;
    const uint32_t logical = (token / CTX_V6_PAGE_TOKENS * ranks + rank) * CTX_V6_PAGE_TOKENS +
                             token % CTX_V6_PAGE_TOKENS;
    keys[size_t(token) * CTX_V6_DSA_DIM] = __float2bfloat16_rn(float(score_key(logical)));
}

std::vector<uint32_t> select_keys(const std::vector<std::unique_ptr<Pages>>& pages) {
    DeviceBuffer<float> local_scores(ranks * keep), global_scores(keep);
    DeviceBuffer<uint32_t> local_pos(ranks * keep), local_slots(ranks * keep), local_counts(ranks);
    DeviceBuffer<uint32_t> global_pos(keep), global_slots(keep), global_count(1u);
    std::array<Bf16, CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM> query{};
    std::array<float, CTX_V6_DSA_HEADS> head_weight{};
    query[0] = __float2bfloat16_rn(1.0f);
    head_weight[0] = 1.0f;
    DeviceBuffer<Bf16> d_query(query.size());
    DeviceBuffer<float> d_weight(head_weight.size());
    d_query.upload(query.data());
    d_weight.upload(head_weight.data());

    std::array<Bf16, CTX_V6_DSA_DIM> staged{};
    staged[0] = __float2bfloat16_rn(float(score_key(context)));
    cuda_check(cudaMemcpy(pages[0]->info.d_stage_dsa, staged.data(), sizeof(staged), cudaMemcpyHostToDevice));
    pages[0]->info.staged_dsa_count = 1u;
    CtxV6DsaScratch work{};
    check(ctx_v6_dsa_scratch_init(410u, 1u, &work) == KIMI_FAST_OK, "allocate DSA rank scratch");
    for (uint32_t r = 0u; r < ranks; ++r) {
        auto& pool = pages[r]->info;
        const uint32_t local = pool.max_local_pages * CTX_V6_PAGE_TOKENS;
        cuda_check(cudaMemset(pool.d_dsa_pages, 0, size_t(local) * CTX_V6_DSA_DIM * sizeof(Bf16)));
        seed_dsa_keys<<<(local + 255u) / 256u, 256>>>(pool.d_dsa_pages, r, local);
        cuda_check(cudaGetLastError());
        check(ctx_v6_dsa_rebuild_bounds(&pool, context, nullptr) == KIMI_FAST_OK, "build 512k DSA bounds");
    }

    std::vector<uint32_t> expected(context + 1u);
    for (uint32_t k = 0u; k <= context; ++k) expected[k] = k;
    std::partial_sort(expected.begin(), expected.begin() + keep, expected.end(), [](uint32_t a, uint32_t b) {
        const uint32_t sa = score_key(a), sb = score_key(b);
        return sa == sb ? a < b : sa > sb;
    });
    std::vector<float> full_scores;
    for (const uint32_t prune : {0u, 1u}) {
        for (uint32_t r = 0u; r < ranks; ++r) {
            const size_t off = size_t(r) * keep;
            check(ctx_v6_dsa_select_topk(&pages[r]->info, &work, d_query.ptr, nullptr, d_weight.ptr,
                nullptr, nullptr, 1u, keep, r == 0u, prune, local_slots.ptr + off,
                local_pos.ptr + off, local_scores.ptr + off, local_counts.ptr + r, nullptr, nullptr) == KIMI_FAST_OK,
                "select exact local DSA keys at 512k");
        }
        check(ctx_v6_dsa_merge_ranks_topk(local_scores.ptr, local_pos.ptr, local_slots.ptr, local_counts.ptr,
            1u, ranks, keep, global_slots.ptr, global_pos.ptr, global_scores.ptr, global_count.ptr, nullptr) ==
            KIMI_FAST_OK, "merge five ranked DSA lists");
        check(global_count.download()[0] == keep, "unexpected size of the global DSA selection");
        const auto actual = global_pos.download();
        check(std::equal(actual.begin(), actual.end(), expected.begin()), "global DSA selection differs from CPU oracle");
        const auto scores = global_scores.download();
        if (prune) check(scores == full_scores, "certified DSA pruning changed scores");
        else full_scores = scores;
        std::printf("DSA top %u at 512k with %s search: exact positions and ties\n",
                    keep, prune ? "certified" : "exhaustive");
    }
    ctx_v6_dsa_scratch_free(&work);
    return global_slots.download();
}

void fill_queries(std::vector<Bf16>& out, uint32_t width, uint32_t heads, uint32_t live) {
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t h = 0u; h < heads; ++h) {
            for (uint32_t c = 0u; c < width; ++c) {
                const float val = float(int((c * 11u + h * 19u + r * 31u) % 221u) - 110) * 0.0025f;
                out[(size_t(r) * heads + h) * width + c] = h < live
                    ? __float2bfloat16_rn(val) : __ushort_as_bfloat16(0x7FC0u);
            }
        }
    }
}

void compare_cpu(const std::vector<Bf16>& output, const std::vector<Bf16>& q, const std::vector<Bf16>& rope,
                 const std::vector<Bf16>& gathered, uint32_t head) {
    // Independent score and normalization in FP64 for the full selected 2,048-key row.
    std::array<double, keep> score{};
    for (uint32_t k = 0u; k < keep; ++k) {
        const Bf16* key = gathered.data() + size_t(k) * kv_width;
        double sum = 0.0;
        for (uint32_t c = 0u; c < KIMI_KV_LATENT; ++c)
            sum += double(float(q[head * KIMI_KV_LATENT + c])) * float(key[c]);
        for (uint32_t c = 0u; c < KIMI_ROPE_DIM; ++c)
            sum += double(float(rope[head * KIMI_ROPE_DIM + c])) * float(key[KIMI_KV_LATENT + c]);
        score[k] = sum / std::sqrt(192.0);
    }
    const double max = *std::max_element(score.begin(), score.end());
    double norm = 0.0;
    for (auto& s : score) { s = std::exp(s - max); norm += s; }
    double err = 0.0;
    for (uint32_t c = 0u; c < KIMI_KV_LATENT; ++c) {
        double expected = 0.0;
        for (uint32_t k = 0u; k < keep; ++k) expected += score[k] * float(gathered[size_t(k) * kv_width + c]);
        const double actual = float(output[head * KIMI_KV_LATENT + c]);
        check(std::isfinite(actual), "non-finite MLA result");
        err = std::max(err, std::abs(actual - expected / norm));
    }
    std::printf("head %u at 512k, maximum absolute error vs FP64 oracle %.8g\n", head, err);
    check(err <= 0.0001, "MLA disagrees with FP64 oracle");
}

void exercise() {
    std::vector<std::unique_ptr<Pages>> pages;
    std::array<const CtxV6LayerPool*, ranks> pools{};
    for (uint32_t r = 0u; r < ranks; ++r) {
        pages.emplace_back(std::make_unique<Pages>(r));
        pools[r] = &pages.back()->info;
    }

    const auto staged = make_key(context);
    DeviceBuffer<Bf16> staged_gpu(staged.size());
    staged_gpu.upload(staged.data());
    pages[0]->info.d_stage_mla = staged_gpu.ptr;
    pages[0]->info.staged_mla_count = 1u;
    const auto selected = select_keys(pages);
    const std::array<uint32_t, 2> counts{keep, keep};
    std::array<uint32_t, keep * 2u> slots{};
    std::vector<Bf16> expected(size_t(keep) * 2u * kv_width, __ushort_as_bfloat16(0xa6a6u));
    for (uint32_t r = 0u; r < 2u; ++r) {
        for (uint32_t k = 0u; k < counts[r]; ++k) {
            const uint32_t page = (k * 101u + 17u * r) % page_count;
            const uint32_t off = page == page_count - 1u ? CTX_V6_PAGE_TOKENS - 1u : k % CTX_V6_PAGE_TOKENS;
            const uint32_t position = page * CTX_V6_PAGE_TOKENS + off;
            const uint32_t slot = r == 0u ? position : selected[k];
            const bool use_staged = (slot & CTX_V6_STAGED_BIT) != 0u;
            const auto key = use_staged ? staged : make_key(slot);
            const size_t idx = size_t(r) * keep + k;
            slots[idx] = slot;
            if (!use_staged) pages[(slot / CTX_V6_PAGE_TOKENS) % ranks]->write(slot, key);
            std::copy(key.begin(), key.end(), expected.begin() + idx * kv_width);
        }
    }
    DeviceBuffer<uint32_t> d_slots(slots.size()), d_counts(counts.size());
    DeviceBuffer<Bf16> gathered(expected.size());
    d_slots.upload(slots.data());
    d_counts.upload(counts.data());
    cuda_check(cudaMemset(gathered.ptr, 0xa6, gathered.count * sizeof(Bf16)));
    check(ctx_v6_mla_gather_selected_kv(pools.data(), ranks, d_slots.ptr, d_counts.ptr, keep, 2u,
                                       gathered.ptr, nullptr) == KIMI_FAST_OK, "gather paged 512k MLA keys");
    const auto got = gathered.download();
    check(std::equal(got.begin(), got.end(), expected.begin(),
        [](Bf16 a, Bf16 b) { return __bfloat16_as_ushort(a) == __bfloat16_as_ushort(b); }),
        "selected physical KV pages differ from the logical sequence");
    std::puts("Gathered keys from all 2,048 logical pages on five ranks, including slot 524287 and a staged key");

    const uint32_t indexed_slots[] = {17u, CTX_V6_INVALID_SLOT, keep - 1u, CTX_V6_STAGED_BIT};
    const uint32_t indexed_counts[] = {4u, 0u};
    DeviceBuffer<uint32_t> d_indices(4u), d_index_counts(2u), d_sequence(rows);
    d_indices.upload(indexed_slots);
    d_index_counts.upload(indexed_counts);
    const uint32_t indices[rows] = {0u, 0u, 1u, 1u};
    d_sequence.upload(indices);
    const CtxV6BatchGatheredSeqDesc descs[2] = {
        {gathered.ptr, nullptr, nullptr, d_counts.ptr, nullptr, 0u, 2u, 0u, 0u, keep, CTX_V6_GATH_PER_ROW},
        {gathered.ptr, staged_gpu.ptr, d_indices.ptr, d_index_counts.ptr, nullptr, 2u, 2u, keep, 1u, 4u,
         CTX_V6_GATH_UNIQUE_INDEXED},
    };
    DeviceBuffer<CtxV6BatchGatheredSeqDesc> d_descs(2u);
    d_descs.upload(descs);

    CtxV6MlaScratch tp6{};
    CtxV6MlaScratchTp5 tp5{};
    check(ctx_v6_mla_scratch_init(rows, &tp6) == KIMI_FAST_OK, "allocate TP6 MLA scratch");
    check(ctx_v6_mla_scratch_init_tp5(rows, &tp5) == KIMI_FAST_OK, "allocate TP5 MLA scratch");
    std::vector<Bf16> q(rows * tp5_heads * KIMI_KV_LATENT), rope(rows * tp5_heads * KIMI_ROPE_DIM);
    DeviceBuffer<Bf16> q5(q.size()), pe5(rope.size()), output(q.size());
    DeviceBuffer<Bf16> q6(rows * KIMI_HEADS_TP6 * KIMI_KV_LATENT),
        pe6(rows * KIMI_HEADS_TP6 * KIMI_ROPE_DIM), out6(q6.count);
    for (const uint32_t rank : {0u, 4u}) {
        const uint32_t live = kimi::shards::attention_heads(ranks, rank).count;
        fill_queries(q, KIMI_KV_LATENT, tp5_heads, live);
        fill_queries(rope, KIMI_ROPE_DIM, tp5_heads, live);
        q5.upload(q.data());
        pe5.upload(rope.data());
        for (const auto layout : {CTX_V6_DESC_KEYS_UNCHECKED, CTX_V6_DESC_KEYS_ALIGNED16}) {
            for (const bool split : {false, true}) {
                check(ctx_v6_mla_attend_gathered_batched_tp5(layout, d_descs.ptr, d_sequence.ptr,
                    2u, rows, rank, split ? &tp5 : nullptr, q5.ptr, pe5.ptr, output.ptr, nullptr) ==
                    KIMI_FAST_OK, "run 24-head gathered MLA");
                const auto actual = output.download();
                for (uint32_t h = 0u; h < tp5_heads; h += KIMI_HEADS_TP6) {
                    std::vector<Bf16> qq(q6.count), pp(pe6.count);
                    const uint32_t count = std::min(live - h, KIMI_HEADS_TP6);
                    for (uint32_t r = 0u; r < rows; ++r) {
                        const size_t off = size_t(r) * tp5_heads + h;
                        std::copy_n(q.data() + off * KIMI_KV_LATENT, count * KIMI_KV_LATENT,
                            qq.data() + size_t(r) * KIMI_HEADS_TP6 * KIMI_KV_LATENT);
                        std::copy_n(rope.data() + off * KIMI_ROPE_DIM, count * KIMI_ROPE_DIM,
                            pp.data() + size_t(r) * KIMI_HEADS_TP6 * KIMI_ROPE_DIM);
                    }
                    q6.upload(qq.data());
                    pe6.upload(pp.data());
                    check(ctx_v6_mla_attend_gathered_batched_with_layout(layout, d_descs.ptr, d_sequence.ptr,
                        2u, rows, keep, split ? &tp6 : nullptr, q6.ptr, pe6.ptr, out6.ptr, nullptr) ==
                        KIMI_FAST_OK, "run 16-head gathered MLA oracle");
                    const auto reference = out6.download();
                    for (uint32_t r = 0u; r < rows; ++r) {
                        for (uint32_t i = 0u; i < count * KIMI_KV_LATENT; ++i) {
                            const auto a = actual[(size_t(r) * tp5_heads + h) * KIMI_KV_LATENT + i];
                            const auto b = reference[size_t(r) * KIMI_HEADS_TP6 * KIMI_KV_LATENT + i];
                            check(__bfloat16_as_ushort(a) == __bfloat16_as_ushort(b),
                                  "active TP5 MLA head disagrees with TP6");
                        }
                    }
                }
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t first_zero = r == rows - 1u ? 0u : live;
                    for (uint32_t i = first_zero * KIMI_KV_LATENT; i < tp5_heads * KIMI_KV_LATENT; ++i) {
                        check(__bfloat16_as_ushort(actual[size_t(r) * tp5_heads * KIMI_KV_LATENT + i]) == 0u,
                              "inactive MLA head or empty selection is not zero");
                    }
                }
                if (split && layout == CTX_V6_DESC_KEYS_ALIGNED16) {
                    compare_cpu(actual, q, rope, got, live - 1u);
                }
                std::printf("rank %u, %u active heads, layout %u, %u split(s), exact BF16 vs TP6\n",
                            rank, live, layout, split ? 8u : 1u);
            }
        }
    }
    check(ctx_v6_mla_attend_gathered_batched_tp5(CTX_V6_DESC_KEYS_ALIGNED16, d_descs.ptr, d_sequence.ptr,
        2u, rows, ranks, &tp5, q5.ptr, pe5.ptr, output.ptr, nullptr) == KIMI_FAST_ERR_INVALID_ARG,
        "accepted a rank outside the five-rank geometry");
    ctx_v6_mla_scratch_free_tp5(&tp5);
    ctx_v6_mla_scratch_free(&tp6);
}

}  // namespace

int main() {
    try {
        exercise();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
