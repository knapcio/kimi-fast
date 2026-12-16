#include "../src/target_root_decode.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#define CUDA_OK(expr) do { \
    const cudaError_t err = (expr); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(err)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

static uint16_t embedding_value(uint32_t token, uint32_t col) {
    return static_cast<uint16_t>((token ^ (token >> 12u)) * 12071u + col * 7919u);
}

int main(int argc, char** argv) {
    constexpr uint32_t ranks = 5u;
    constexpr uint32_t vocab_rows = 32768u;
    constexpr uint32_t rows = 2u * kimi::TP5_EMBED_SLOT_ROWS + 1u;
    constexpr uint16_t canary = 0x7f81u;
    check(argc <= 2, "usage: test_tp5_embeddings [boundary-rows.bf16]");
    std::vector<uint16_t> boundary(size_t(2u * ranks) * KIMI_HIDDEN);
    if (argc == 2) {
        std::ifstream input(argv[1], std::ios::binary);
        const auto bytes = static_cast<std::streamsize>(boundary.size() * sizeof(boundary[0]));
        check(static_cast<bool>(input.read(reinterpret_cast<char*>(boundary.data()), bytes)) &&
              input.peek() == std::ifstream::traits_type::eof(), "incomplete boundary embedding fixture");
    } else {
        for (uint32_t r = 0; r < ranks; ++r) {
            for (uint32_t j = 0; j < 2u; ++j) {
                const uint32_t token = r * vocab_rows + (j ? vocab_rows - 1u : 0u);
                for (uint32_t c = 0; c < KIMI_HIDDEN; ++c) {
                    boundary[size_t(2u * r + j) * KIMI_HIDDEN + c] = embedding_value(token, c);
                }
            }
        }
    }
    CommV5SimMesh* mesh = nullptr;
    check(kimi_comm_v5_sim_create(ranks, 256u * 1024u, 0, 22528, &mesh) == COMM_V5_OK, "sim_create failed");

    std::array<uint32_t, rows> tokens{};
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t boundary_rank = (i / 2u) % ranks;
        tokens[i] = boundary_rank * vocab_rows + (i % 2u ? vocab_rows - 1u : 0u);
    }
    tokens.back() = KIMI_VOCAB;

    uint32_t* device_tokens = nullptr;
    CUDA_OK(cudaMalloc(&device_tokens, sizeof(tokens)));
    CUDA_OK(cudaMemcpy(device_tokens, tokens.data(), sizeof(tokens), cudaMemcpyHostToDevice));
    KimiStepState input{};
    input.active_rows = 11u;
    for (uint32_t i = 0; i < input.active_rows; ++i) input.tokens[i] = tokens[i];
    KimiStepState* state = nullptr;
    CUDA_OK(cudaMalloc(&state, sizeof(input)));
    CUDA_OK(cudaMemcpy(state, &input, sizeof(input), cudaMemcpyHostToDevice));

    struct Rank {
        cudaStream_t stream{};
        __nv_bfloat16 *table{}, *scratch{}, *out{};
        uint32_t* owners{};
    } endpoints[ranks];
    const std::vector<uint16_t> initial(size_t(rows) * KIMI_HIDDEN, canary);
    for (uint32_t r = 0; r < ranks; ++r) {
        auto& e = endpoints[r];
        CUDA_OK(cudaStreamCreateWithFlags(&e.stream, cudaStreamNonBlocking));
        CUDA_OK(cudaMalloc(&e.table, size_t(vocab_rows) * KIMI_HIDDEN * 2u));
        CUDA_OK(cudaMalloc(&e.scratch, size_t(kimi::TP5_EMBED_SLOT_ROWS) * KIMI_HIDDEN * 2u));
        CUDA_OK(cudaMalloc(&e.owners, kimi::TP5_EMBED_SLOT_ROWS * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&e.out, initial.size() * sizeof(uint16_t)));
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint32_t local = j ? vocab_rows - 1u : 0u;
            const auto* source = boundary.data() + size_t(2u * r + j) * KIMI_HIDDEN;
            CUDA_OK(cudaMemcpy(e.table + size_t(local) * KIMI_HIDDEN, source, KIMI_HIDDEN * 2u,
                               cudaMemcpyHostToDevice));
        }
    }

    std::vector<uint16_t> actual(initial.size());
    for (const bool dynamic : {false, true}) {
        const uint32_t requested = dynamic ? KIMI_MAX_DECODE_M : rows;
        const uint32_t active = dynamic ? input.active_rows : rows;
        for (const auto& e : endpoints) {
            CUDA_OK(cudaMemcpy(e.out, initial.data(), initial.size() * 2u, cudaMemcpyHostToDevice));
        }
        CUDA_OK(cudaDeviceSynchronize());
        for (uint32_t r = 0; r < ranks; ++r) {
            const auto& e = endpoints[r];
            CUDA_OK(kimi::launch_tp5_embed_gather(kimi_comm_v5_sim_dev_mem(mesh, r), e.table, e.out,
                dynamic ? state : nullptr, dynamic ? nullptr : device_tokens, requested,
                e.scratch, e.owners, e.stream));
        }
        for (uint32_t r = 0; r < ranks; ++r) {
            const auto& e = endpoints[r];
            CUDA_OK(cudaStreamSynchronize(e.stream));
            check(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "embedding collective reported an error");
            CUDA_OK(cudaMemcpy(actual.data(), e.out, actual.size() * 2u, cudaMemcpyDeviceToHost));
            for (uint32_t row = 0; row < rows; ++row) {
                for (uint32_t c = 0; c < KIMI_HIDDEN; ++c) {
                    const uint32_t token = tokens[row] < KIMI_VOCAB ? tokens[row] : 0u;
                    const uint32_t index = 2u * (token / vocab_rows) + (token % vocab_rows != 0u);
                    const uint16_t expected = row < active
                        ? boundary[size_t(index) * KIMI_HIDDEN + c] : canary;
                    check(actual[size_t(row) * KIMI_HIDDEN + c] == expected, "embedding row differs from source");
                }
            }
        }
        std::printf("TP5: exact BF16 bits for %u active embedding rows out of %u requested\n", active, requested);
    }

    for (const auto& e : endpoints) {
        CUDA_OK(cudaFree(e.out));
        CUDA_OK(cudaFree(e.scratch));
        CUDA_OK(cudaFree(e.owners));
        CUDA_OK(cudaFree(e.table));
        CUDA_OK(cudaStreamDestroy(e.stream));
    }
    CUDA_OK(cudaFree(state));
    CUDA_OK(cudaFree(device_tokens));
    kimi_comm_v5_sim_destroy(mesh);
}
