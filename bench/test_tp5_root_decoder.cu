#include "../src/tp5_root_decoder.h"
#include "../ctx/kimi_ctx_v6.h"
#include "kimi_comm_v5_ext.h"
#include "kimi_pack_bridge.h"

#include <array>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t ranks = 5u;
constexpr uint32_t keep = KIMI_IDX_KEEP;
constexpr uint32_t pos_input = 1u;
constexpr uint32_t neg_input = 131072u;
constexpr uint32_t pos_winner = 98311u;
constexpr uint32_t neg_winner = 32771u;

void check(bool ok, const char* operation) {
    if (!ok) throw std::runtime_error(operation);
}

void check_status(KimiFastStatus status, const char* operation, uint32_t rank) {
    if (status != KIMI_FAST_OK) {
        throw std::runtime_error(std::string(operation) + " rank " + std::to_string(rank) + ": " + std::to_string(status));
    }
}

struct Lane {
    kimi::PackV6OwnedHandle* pack = nullptr;
    std::vector<kimi::LoadedLayer> layers;
    kimi::HostNumaBuf embed;
    kimi::LoadedDSpark draft;
    uint8_t *lm_w = nullptr, *lm_s = nullptr;
    __nv_bfloat16 *final_norm = nullptr, *res_norm = nullptr, *res_proj = nullptr;
    cudaStream_t stream = nullptr;
    std::unique_ptr<kimi::Tp5RootDecoder> decoder;

    ~Lane() {
        decoder.reset();
        if (stream) cudaStreamDestroy(stream);
        embed.free();
        for (auto& layer : layers) layer.moe_tp6_buf.free();
        kimi::free_pack_v6_bridge(pack);
    }

    void load(const char* root, uint32_t rank) {
        check(kimi::try_load_pack_v6_bridge(root, rank, ranks, 4u, false, &pack, layers, embed,
            &lm_w, &lm_s, &final_norm, &res_norm, &res_proj, draft), "load complete four-layer rank pack");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "create rank stream");
    }

    void open(const CommV5DevMem& comm, uint32_t capacity) {
        decoder = std::make_unique<kimi::Tp5RootDecoder>();
        check_status(decoder->init({layers, static_cast<const __nv_bfloat16*>(embed.ptr), lm_w, lm_s,
                                   final_norm, res_norm, res_proj}, comm, capacity), "initialize target decoder", comm.rank);
    }
};

class Mesh {
public:
    explicit Mesh(const char* packs) {
        CommV5SimMesh* sim = nullptr;
        check(kimi_comm_v5_sim_create(ranks, 256u * 1024u, 0u, 22528u, &sim) == COMM_V5_OK,
              "create five-rank SimMesh");
        transport.reset(sim);
        for (uint32_t r = 0u; r < ranks; ++r) lanes[r].load(packs, r);
        const auto common = kimi::pack_v6_tp5_common_hash(lanes[0].pack);
        check(common != 0u, "missing TP5 pack agreement fingerprint");
        for (uint32_t r = 1u; r < ranks; ++r) {
            check(kimi::pack_v6_tp5_common_hash(lanes[r].pack) == common, "ranks disagree on pack profile or replicated weights");
        }
        std::printf("All five loaded packs report common fingerprint %016llx\n", static_cast<unsigned long long>(common));
    }

    void open(uint32_t capacity) {
        for (uint32_t r = 0u; r < ranks; ++r) lanes[r].open(kimi_comm_v5_sim_dev_mem(transport.get(), r), capacity);
    }

    void submit(uint32_t token, bool sample = true) {
        for (uint32_t r = 0u; r < ranks; ++r) {
            check_status(lanes[r].decoder->begin(token, lanes[r].stream, sample), "enqueue embedding", r);
        }
        advance_step();
    }

    void submit_prefill(const uint32_t* tokens, uint32_t rows, bool sample) {
        for (uint32_t r = 0u; r < ranks; ++r) {
            check_status(lanes[r].decoder->begin_prefill(tokens, rows, lanes[r].stream, sample),
                         "enqueue prefill embeddings", r);
        }
        advance_step();
    }

    void verify(uint32_t expected, uint32_t length, uint32_t rows = 1u) {
        for (uint32_t r = 0u; r < ranks; ++r) {
            check(lanes[r].decoder->length() + rows == length, "published length before finishing the step");
            uint32_t result = UINT32_MAX;
            check_status(lanes[r].decoder->finish(result), "finish target logit reduction", r);
            if (result != expected || lanes[r].decoder->length() != length) {
                const std::string message = "rank " + std::to_string(r) + " step " + std::to_string(length) +
                    " selected " + std::to_string(result) + ", expected " + std::to_string(expected);
                throw std::runtime_error(message);
            }
        }
    }

    void reset() {
        for (uint32_t r = 0u; r < ranks; ++r) check_status(lanes[r].decoder->reset(), "clear target caches", r);
    }

    void save_prefix() {
        for (uint32_t r = 0u; r < ranks; ++r) {
            check_status(lanes[r].decoder->save_prefix(lanes[r].stream), "save target prefix", r);
        }
    }

    void restore_prefix(uint32_t length) {
        for (uint32_t r = 0u; r < ranks; ++r) {
            check_status(lanes[r].decoder->restore_prefix(length, lanes[r].stream), "restore target prefix", r);
            check(lanes[r].decoder->length() == length, "did not restore the saved cache length");
        }
    }

    void verify_reset_invalidates_prefix(uint32_t length) {
        for (auto& lane : lanes) {
            check(lane.decoder->restore_prefix(length, lane.stream) == KIMI_FAST_ERR_INVALID_ARG,
                  "restored a prefix after requesting a fresh cache");
        }
    }

    void verify_full(uint32_t capacity) {
        for (auto& lane : lanes) {
            check(lane.decoder->begin(pos_input, lane.stream) == KIMI_FAST_ERR_OOM && lane.decoder->length() == capacity,
                  "accepted a token beyond the capacity or changed the published length");
        }
    }

    void verify_failed_transport() {
        // A fault already known at admission must leave every published counter alone.
        for (uint32_t r = 0u; r < ranks; ++r) {
            kimi_comm_v5_sim_inject_error(transport.get(), r, COMM_V5_ERR_STOPPED);
            const auto before = lanes[r].decoder->length();
            check(lanes[r].decoder->begin(pos_input, lanes[r].stream) == KIMI_FAST_ERR_RDMA &&
                  lanes[r].decoder->length() == before, "accepted a token after a transport failure");
        }
    }

private:
    void advance_step() {
        uint32_t phase = 0u;
        join(phase++);
        bool more = true;
        while (more) {
            for (uint32_t r = 0u; r < ranks; ++r) {
                bool pending = false;
                check_status(lanes[r].decoder->advance(pending), "enqueue target layer", r);
                if (r == 0u) more = pending;
                else check(pending == more, "ranks disagree on the collective schedule");
            }
            join(phase++);
        }
    }

    void join(uint32_t phase) {
        for (uint32_t r = 0u; r < ranks; ++r) {
            check(cudaStreamSynchronize(lanes[r].stream) == cudaSuccess, "synchronize rank stream");
            const auto status = kimi_comm_v5_sim_get_error(transport.get(), r);
            if (status != COMM_V5_OK) {
                const auto* ctl = kimi_comm_v5_sim_dev_mem(transport.get(), r).ctl;
                for (uint32_t slot = 0u; slot < COMM_V5_DECODE_SLOTS; ++slot) {
                    std::fprintf(stderr, "slot %u last send %llu\n", slot,
                        static_cast<unsigned long long>(__atomic_load_n(&ctl->decode_last_send_seq[slot], __ATOMIC_ACQUIRE)));
                }
                throw std::runtime_error("collective phase " + std::to_string(phase) + " rank " +
                    std::to_string(r) + ": " + std::to_string(status));
            }
        }
    }

    std::unique_ptr<CommV5SimMesh, decltype(&kimi_comm_v5_sim_destroy)> transport{nullptr, kimi_comm_v5_sim_destroy};
    std::array<Lane, ranks> lanes;
};

// Every index key and query is zero. The first 2,048 positions win the ties.
// The only value projection reads the sign of the token embedding, so the
// winning logit is determined by the sign of the sum of those selected values.
int sign(uint32_t i) {
    constexpr int first[] = {1, 1, -1, -1, -1, 1};
    return i < 6u ? first[i] : (i >= keep || i % 2u == 0u ? 1 : -1);
}

void run_prefill_dsa(Mesh& mesh) {
    uint32_t pos = 0u;
    int total = 0;
    auto until = [&](uint32_t limit) {
        while (pos < limit) {
            std::array<uint32_t, kimi::TP5_PREFILL_ROWS> tokens{};
            const uint32_t rows = std::min(kimi::TP5_PREFILL_ROWS, limit - pos);
            for (uint32_t row = 0u; row < rows; ++row) {
                const int value = sign(pos + row);
                if (pos + row < keep) total += value;
                tokens[row] = value > 0 ? pos_input : neg_input;
            }
            const bool sample = pos + rows == limit;
            const uint32_t winner = total == 0 ? 0u : (total > 0 ? pos_winner : neg_winner);
            mesh.submit_prefill(tokens.data(), rows, sample);
            pos += rows;
            mesh.verify(sample ? winner : UINT32_MAX, pos, rows);
            if (sample || pos % 512u == 0u) {
                std::printf("TP5 grouped prefill at %u: exact oracle%s\n", pos, sample ? " with projection" : "");
                std::fflush(stdout);
            }
        }
    };
    until(keep - 1u);
    mesh.save_prefix();
    const int prefix_sum = total;
    until(keep + 18u);
    mesh.restore_prefix(keep - 1u);
    pos = keep - 1u;
    total = prefix_sum;
    until(keep + 2u);
    mesh.submit(pos_input);
    mesh.verify(total == 0 ? 0u : (total > 0 ? pos_winner : neg_winner), pos + 1u);
    std::puts("TP5 grouped prefill crossed the DSA boundary, restored a partial page, and resumed scalar decode");
}

constexpr uint32_t pages_at_512k = 2048u;
constexpr uint32_t page_tokens = CTX_V6_PAGE_TOKENS;
constexpr uint32_t width = CTX_V6_MLA_DIM;

__host__ __device__ uint16_t key_pattern(uint32_t position, uint32_t column) {
    return uint16_t(0x3900u + ((position * 41u) ^ (column * 13u) ^ (position >> (column % 19u))) % 0x300u);
}

__global__ void seed_owner_pages(uint16_t* storage, uint32_t rank, const uint32_t* page_map) {
    const uint32_t page = blockIdx.x;
    const uint32_t global_physical = page_map[page];
    if (global_physical % ranks != rank) return;
    const uint32_t offset = page + 1u == pages_at_512k ? page_tokens - 1u : (page * 7u) % page_tokens;
    const uint32_t pos = page * page_tokens + offset;
    const size_t physical_row = size_t(global_physical / ranks) * page_tokens + offset;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        storage[physical_row * width + c] = key_pattern(pos, c);
    }
}

template <typename T> struct DeviceDeleter {
    void operator()(T* ptr) const { cudaFree(ptr); }
};

template <typename T> auto device_buffer(size_t count) {
    T* ptr = nullptr;
    check(cudaMalloc(&ptr, count * sizeof(T)) == cudaSuccess, "allocate selected-KV test buffer");
    return std::unique_ptr<T, DeviceDeleter<T>>(ptr);
}

void run_kv_512k() {
    CommV5SimMesh* sim = nullptr;
    check(kimi_comm_v5_sim_create(ranks, 256u * 1024u, 0u, 22528u, &sim) == COMM_V5_OK, "create selected-KV mesh");
    const std::unique_ptr<CommV5SimMesh, decltype(&kimi_comm_v5_sim_destroy)> transport(sim, kimi_comm_v5_sim_destroy);
    std::array<uint32_t, pages_at_512k> page_map{}, slots{};
    for (uint32_t p = 0u; p < pages_at_512k; ++p) {
        page_map[p] = pages_at_512k - 1u - p;
        slots[p] = p * page_tokens + (p + 1u == pages_at_512k ? page_tokens - 1u : (p * 7u) % page_tokens);
    }
    std::array<uint16_t, width> staged;
    for (uint32_t c = 0u; c < width; ++c) staged[c] = key_pattern(pages_at_512k * page_tokens, c);
    auto d_map = device_buffer<uint32_t>(page_map.size());
    auto d_slots = device_buffer<uint32_t>(slots.size());
    auto d_staged = device_buffer<uint16_t>(staged.size());
    auto d_count = device_buffer<uint32_t>(1u);
    check(cudaMemcpy(d_map.get(), page_map.data(), sizeof(page_map), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_staged.get(), staged.data(), sizeof(staged), cudaMemcpyHostToDevice) == cudaSuccess,
          "upload permuted page map and staged key");
    using Owned = std::unique_ptr<uint16_t, DeviceDeleter<uint16_t>>;
    struct KvRank {
        Owned keys, out;
        cudaStream_t stream = nullptr;
        ~KvRank() { if (stream) cudaStreamDestroy(stream); }
    };
    std::array<KvRank, ranks> buffers;
    for (uint32_t rank = 0u; rank < ranks; ++rank) {
        auto& b = buffers[rank];
        const uint32_t local_pages = (pages_at_512k + ranks - 1u - rank) / ranks;
        b.keys = device_buffer<uint16_t>(size_t(local_pages) * page_tokens * width);
        b.out = device_buffer<uint16_t>(keep * width);
        check(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking) == cudaSuccess, "create key exchange stream");
        seed_owner_pages<<<pages_at_512k, 256, 0, b.stream>>>(b.keys.get(), rank, d_map.get());
        check(cudaStreamSynchronize(b.stream) == cudaSuccess, "seed physical pages");
    }
    std::vector<uint16_t> selected(keep * width);
    for (const uint32_t count : {keep, 513u}) {
        if (count < keep) slots[count - 1u] = CTX_V6_STAGED_BIT;
        check(cudaMemcpy(d_count.get(), &count, sizeof(count), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_slots.get(), slots.data(), sizeof(slots), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload selected positions");
        for (auto& b : buffers) {
            check(cudaMemsetAsync(b.out.get(), 0x5a, keep * width * sizeof(uint16_t), b.stream) == cudaSuccess &&
                  cudaStreamSynchronize(b.stream) == cudaSuccess, "initialize key exchange output");
        }
        for (uint32_t rank = 0u; rank < ranks; ++rank) {
            auto& b = buffers[rank];
            const auto comm = kimi_comm_v5_sim_dev_mem(sim, rank);
            const auto local_pages = (pages_at_512k + ranks - 1u - rank) / ranks;
            kimi::launch_comm_v5_kv_select_allgather_row(comm, reinterpret_cast<const __nv_bfloat16*>(b.keys.get()),
                page_tokens * width, local_pages, d_map.get(), pages_at_512k,
                reinterpret_cast<const __nv_bfloat16*>(d_staged.get()), 1u, d_slots.get(), d_count.get(),
                keep, reinterpret_cast<__nv_bfloat16*>(b.out.get()), COMM_V5_SLOT_AUX, b.stream);
        }
        for (uint32_t rank = 0u; rank < ranks; ++rank) {
            const auto& b = buffers[rank];
            check(cudaStreamSynchronize(b.stream) == cudaSuccess && kimi_comm_v5_sim_get_error(sim, rank) == COMM_V5_OK,
                  "finish selected-KV exchange");
            check(cudaMemcpy(selected.data(), b.out.get(), selected.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "read selected-KV exchange");
            for (uint32_t k = 0u; k < keep; ++k) {
                const uint32_t pos = slots[k] == CTX_V6_STAGED_BIT ? pages_at_512k * page_tokens : slots[k];
                for (uint32_t c = 0u; c < width; ++c) {
                    const uint16_t expected = k < count ? key_pattern(pos, c) : uint16_t(0x5a5au);
                    check(selected[k * width + c] == expected, "selected-KV wire output differs from the CPU oracle");
                }
            }
        }
        std::printf("512k key exchange returned %u exact rows on all five ranks with permuted pages\n", count);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s PACK_DIR [STEPS|--prefill-dsa]\n", argv[0]);
        return 2;
    }
    const bool prefill_dsa = argc == 3 && std::strcmp(argv[2], "--prefill-dsa") == 0;
    uint32_t steps = 8u;
    if (argc == 3 && !prefill_dsa) {
        const char* end = argv[2] + std::strlen(argv[2]);
        const auto read = std::from_chars(argv[2], end, steps);
        if (read.ec != std::errc{} || read.ptr != end || steps == 0u || steps > keep + 2u) return 2;
    }
    try {
        if (argc == 2 && std::strcmp(argv[1], "--kv-512k") == 0) {
            run_kv_512k();
            return 0;
        }
        Mesh mesh(argv[1]);
        mesh.open(524288u);
        if (prefill_dsa) {
            run_prefill_dsa(mesh);
            return 0;
        }
        const uint32_t prefix = steps > keep ? keep - 1u : std::min(3u, steps);
        int history = 0;
        int saved_history = 0;
        for (uint32_t i = 0u; i < steps; ++i) {
            if (i < keep) history += sign(i);
            const uint32_t expected = history == 0 ? 0u : (history > 0 ? pos_winner : neg_winner);
            mesh.submit(sign(i) > 0 ? pos_input : neg_input);
            mesh.verify(expected, i + 1u);
            if (i + 1u == prefix) {
                mesh.save_prefix();
                saved_history = history;
            }
            if (i < 6u || i >= keep - 1u || (i + 1u) % 512u == 0u) {
                std::printf("root step %u: greedy id %u on every rank, oracle sum %d\n", i + 1u, expected, history);
                std::fflush(stdout);
            }
        }
        mesh.submit(neg_input, false);
        mesh.verify(UINT32_MAX, steps + 1u);
        mesh.restore_prefix(prefix);
        const int prefix_history = saved_history;
        for (uint32_t i = prefix; i < prefix + 3u; ++i) {
            if (i < keep) saved_history += sign(i);
            const uint32_t expected = saved_history == 0 ? 0u : (saved_history > 0 ? pos_winner : neg_winner);
            mesh.submit(sign(i) > 0 ? pos_input : neg_input);
            mesh.verify(expected, i + 1u);
        }
        std::printf("TP5 restored prefix at %u tokens and matched three oracle steps\n", prefix);
        mesh.restore_prefix(prefix);
        uint32_t prefill_pos = prefix;
        int prefill_history = prefix_history;
        for (const uint32_t rows : {kimi::TP5_PREFILL_ROWS, 3u}) {
            std::array<uint32_t, kimi::TP5_PREFILL_ROWS> tokens{};
            for (uint32_t row = 0u; row < rows; ++row) {
                const int value = sign(prefill_pos + row);
                if (prefill_pos + row < keep) prefill_history += value;
                tokens[row] = value > 0 ? pos_input : neg_input;
            }
            const bool sample = rows == 3u;
            const uint32_t winner = prefill_history == 0 ? 0u : (prefill_history > 0 ? pos_winner : neg_winner);
            mesh.submit_prefill(tokens.data(), rows, sample);
            prefill_pos += rows;
            mesh.verify(sample ? winner : UINT32_MAX, prefill_pos, rows);
        }
        const int next = sign(prefill_pos);
        if (prefill_pos < keep) prefill_history += next;
        mesh.submit(next > 0 ? pos_input : neg_input);
        mesh.verify(prefill_history == 0 ? 0u : (prefill_history > 0 ? pos_winner : neg_winner), prefill_pos + 1u);
        std::printf("TP5 microbatch 16 + 3 from prefix %u, then scalar decode: exact oracle\n", prefix);
        mesh.reset();
        mesh.verify_reset_invalidates_prefix(prefix);
        mesh.submit(neg_input);
        mesh.verify(neg_winner, 1u);
        mesh.reset();
        mesh.submit(neg_input, false);
        mesh.verify(UINT32_MAX, 1u);
        mesh.submit(pos_input, false);
        mesh.verify(UINT32_MAX, 2u);
        mesh.submit(neg_input);
        mesh.verify(neg_winner, 3u);
        mesh.open(1u);
        mesh.submit(pos_input);
        mesh.verify(pos_winner, 1u);
        mesh.verify_full(1u);
        mesh.verify_failed_transport();
        std::printf("TP5 passed %u four-layer target steps, prompt ingestion, 512k capacity, reset and admission\n", steps);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "TP5 target decode failed: %s\n", e.what());
        return 1;
    }
}
