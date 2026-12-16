#include "../include/kimi_comm_v5_ext.h"

#include <array>
#include <cstdio>
#include <cstdlib>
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

constexpr uint32_t hidden = 7168;
constexpr uint32_t routed = 3584;

struct TestCase {
    uint32_t rows;
    uint32_t active;
    int mode;
    bool dynamic;
    uint32_t output_offset = 0u;
};

static float shared_part(uint32_t rank, uint32_t row, uint32_t col) {
    return float(int((11u * rank + row + 3u * col) % 121u) - 60) * 0.00029f;
}

static __nv_bfloat16 up_value(uint32_t rank, uint32_t row, uint32_t col) {
    return __float2bfloat16_rn(float(1u + 31u * rank + (17u * row + col) % 113u) * 0.00121f);
}

static void test(uint32_t ranks) {
    const std::array<uint32_t, 6> widths = ranks == 5u
        ? std::array<uint32_t, 6>{1440u, 1440u, 1440u, 1440u, 1408u, 0u}
        : std::array<uint32_t, 6>{1216u, 1216u, 1184u, 1184u, 1184u, 1184u};
    CommV5SimMesh* mesh = nullptr;
    check(kimi_comm_v5_sim_create(ranks, 256u * 1024u, 0, 22528, &mesh) == COMM_V5_OK, "sim_create failed");
    cudaStream_t streams[6];
    for (uint32_t r = 0; r < ranks; ++r) {
        CUDA_OK(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
    }

    for (const TestCase tc : {TestCase{1, 1, 1, false}, {16, 11, 0, true}, {32, 32, 3, false},
                              {4, 4, 4, false}, {64, 64, 4, false}, {250, 250, 1, false}, {251, 251, 0, false},
                              {256, 256, 4, true}, {256, 249, 4, true}, {256, 256, 3, false},
                              {5, 5, 1, false, 2}}) {
        const auto initial = __float2bfloat16_rn(-0.175f);
        std::vector<__nv_bfloat16> prefix(size_t(tc.rows) * hidden, initial);
        auto expected = prefix;
        const bool owner_dense = tc.mode == 4;
        const bool pure_gather = tc.mode == 3;
        std::vector<float> full_shared(size_t(tc.rows) * (routed + hidden), 123.0f);
        for (uint32_t row = 0; row < tc.rows; ++row) {
            for (uint32_t c = 0; c < hidden; ++c) {
                float sum = 0.0f;
                for (uint32_t r = 0; r < ranks; ++r) sum += shared_part(r, row, c);
                full_shared[size_t(row) * (routed + hidden) + routed + c] = sum;
            }
        }

        KimiStepState* state = nullptr;
        if (tc.dynamic) {
            KimiStepState host_state{};
            host_state.active_rows = tc.active;
            CUDA_OK(cudaMalloc(&state, sizeof(host_state)));
            CUDA_OK(cudaMemcpy(state, &host_state, sizeof(host_state), cudaMemcpyHostToDevice));
        }
        __nv_bfloat16 *local[6]{}, *out[6]{};
        float *shared[6]{}, *shared_local[6]{};
        uint32_t col_first = 0;
        for (uint32_t r = 0; r < ranks; ++r) {
            const auto width = widths[r];
            std::vector<__nv_bfloat16> shard(size_t(tc.rows) * width);
            for (uint32_t row = 0; row < tc.rows; ++row) {
                for (uint32_t c = 0; c < width; ++c) {
                    const size_t ix = size_t(row) * width + c;
                    const uint32_t gc = col_first + c;
                    const auto up = up_value(r, row, c);
                    const float residual = full_shared[size_t(row) * (routed + hidden) + routed + gc];
                    shard[ix] = up;
                    if (row < tc.active) {
                        expected[size_t(row) * hidden + gc] = pure_gather ? up : __float2bfloat16_rn(
                            __bfloat162float(initial) + __bfloat162float(up) + residual);
                    }
                }
            }
            col_first += width;
            CUDA_OK(cudaMalloc(&local[r], shard.size() * sizeof(shard[0])));
            CUDA_OK(cudaMemcpy(local[r], shard.data(), shard.size() * sizeof(shard[0]), cudaMemcpyHostToDevice));
            if (owner_dense) {
                std::vector<float> partial(size_t(tc.rows) * hidden);
                for (uint32_t row = 0; row < tc.rows; ++row) {
                    for (uint32_t c = 0; c < hidden; ++c) {
                        partial[size_t(row) * hidden + c] = shared_part(r, row, c);
                    }
                }
                CUDA_OK(cudaMalloc(&shared_local[r], partial.size() * sizeof(float)));
                CUDA_OK(cudaMemcpy(shared_local[r], partial.data(), partial.size() * sizeof(float),
                                   cudaMemcpyHostToDevice));
                CUDA_OK(cudaMalloc(&shared[r], shard.size() * sizeof(float)));
            } else if (!pure_gather) {
                CUDA_OK(cudaMalloc(&shared[r], full_shared.size() * sizeof(float)));
                CUDA_OK(cudaMemcpy(shared[r], full_shared.data(), full_shared.size() * sizeof(float),
                                   cudaMemcpyHostToDevice));
            }
            CUDA_OK(cudaMalloc(&out[r], (prefix.size() + tc.output_offset) * sizeof(prefix[0])));
            CUDA_OK(cudaMemcpy(out[r] + tc.output_offset, prefix.data(), prefix.size() * sizeof(prefix[0]),
                               cudaMemcpyHostToDevice));
        }
        check(col_first == hidden, "reference split does not cover the hidden width");
        CUDA_OK(cudaDeviceSynchronize());
        for (uint32_t r = 0; r < ranks; ++r) {
            const auto mem = kimi_comm_v5_sim_dev_mem(mesh, r);
            if (owner_dense) {
                for (uint32_t first = 0; first < tc.rows; first += COMM_V5_AUX_SHARED_SLOT_ROWS) {
                    const uint32_t remaining = tc.rows - first;
                    const uint32_t rows = remaining < COMM_V5_AUX_SHARED_SLOT_ROWS
                        ? remaining : COMM_V5_AUX_SHARED_SLOT_ROWS;
                    kimi_comm_v5_shared_col_reduce_f32(&mem, shared_local[r] + size_t(first) * hidden,
                        shared[r] + size_t(first) * widths[r], rows, COMM_V5_SLOT_AUX, streams[r]);
                }
            }
            kimi::launch_comm_v5_up_allgather_add_residual_f32(mem,
                local[r], widths[r], shared[r], out[r] + tc.output_offset, state,
                tc.rows, COMM_V5_SLOT_UP_AG, streams[r], tc.mode);
        }
        CUDA_OK(cudaGetLastError());
        for (uint32_t r = 0; r < ranks; ++r) {
            CUDA_OK(cudaStreamSynchronize(streams[r]));
            check(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "up projection collective reported an error");
            CUDA_OK(cudaMemcpy(prefix.data(), out[r] + tc.output_offset, prefix.size() * sizeof(prefix[0]),
                               cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < expected.size(); ++i) {
                if (__bfloat16_as_ushort(prefix[i]) != __bfloat16_as_ushort(expected[i])) {
                    std::fprintf(stderr, "TP%u rank %u mode %d row %zu col %zu: got %#x expected %#x\n",
                        ranks, r, tc.mode, i / hidden, i % hidden,
                        __bfloat16_as_ushort(prefix[i]), __bfloat16_as_ushort(expected[i]));
                    std::exit(EXIT_FAILURE);
                }
            }
            CUDA_OK(cudaFree(local[r]));
            CUDA_OK(cudaFree(shared_local[r]));
            CUDA_OK(cudaFree(shared[r]));
            CUDA_OK(cudaFree(out[r]));
        }
        CUDA_OK(cudaFree(state));
        std::printf("TP%u: %u/%u active rows, mode %d, offset %u, %u columns bit exact\n",
                    ranks, tc.active, tc.rows, tc.mode, tc.output_offset, hidden);
    }
    if (ranks == 5u) {
        for (uint32_t r = 0; r < ranks; ++r) {
            kimi::launch_comm_v5_up_allgather_add_residual_f32(kimi_comm_v5_sim_dev_mem(mesh, r),
                nullptr, widths[r] - 8u, nullptr, nullptr, nullptr, 1u, COMM_V5_SLOT_UP_AG, streams[r], 0);
        }
        CUDA_OK(cudaGetLastError());
        for (uint32_t r = 0; r < ranks; ++r) {
            CUDA_OK(cudaStreamSynchronize(streams[r]));
            check(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_ERR_GPU_OVERFLOW, "wrong TP5 width was accepted");
        }
        std::printf("TP5: invalid shard width rejected on all ranks\n");
    }
    for (uint32_t r = 0; r < ranks; ++r) CUDA_OK(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

int main() {
    test(6u);
    test(5u);
}
