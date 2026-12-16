#include "kimi_kernels.cuh"
#include "../pack/kimi_shard_geometry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

template <typename T> struct DeviceBuffer {
    explicit DeviceBuffer(size_t count) { check(cudaMalloc(&ptr, count * sizeof(T)), "allocate"); }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* ptr = nullptr;
};

std::vector<double> run(const std::string& directory, uint32_t world, uint32_t rows,
                        const __nv_bfloat16* input) {
    std::vector<double> sum(rows * KIMI_HIDDEN);
    for (uint32_t rank = 0u; rank < world; ++rank) {
        const auto channels = kimi::shards::shared_channels(world, rank).count;
        const size_t codes = size_t(channels / 128u) * 56u * 4096u;
        std::vector<uint8_t> weights(3u * codes + 6u * (KIMI_HIDDEN + channels));
        std::ifstream file(directory + "/rank" + std::to_string(rank) + ".bin", std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(weights.data()), weights.size()) ||
            file.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("unexpected shared blob size");
        }
        DeviceBuffer<uint8_t> device_weights(weights.size());
        DeviceBuffer<float> output(rows * KIMI_HIDDEN);
        check(cudaMemcpy(device_weights.ptr, weights.data(), weights.size(), cudaMemcpyHostToDevice), "upload shared weights");
        if (world == 5u) {
            const size_t workspace_bytes = kimi::tp5_shared_k2_workspace_bytes(rank);
            DeviceBuffer<uint8_t> workspace(workspace_bytes);
            if (kimi::launch_tp5_shared_k2_mlp(input, device_weights.ptr, weights.size() - 1u, rank, rows,
                                              workspace.ptr, workspace_bytes, output.ptr, nullptr) != cudaErrorInvalidValue) {
                throw std::runtime_error("TP5 shared accepted a short weight buffer");
            }
            check(kimi::launch_tp5_shared_k2_mlp(input, device_weights.ptr, weights.size(), rank, rows,
                                                workspace.ptr, workspace_bytes, output.ptr, nullptr), "TP5 shared MLP");
            check(cudaDeviceSynchronize(), "execute TP5 shared MLP");
        } else {
            DeviceBuffer<uint32_t> btab(8u * 512u);
            DeviceBuffer<float> partials(kimi::KIMI_SHARED_K2_PART_FLOATS);
            const auto* base = device_weights.ptr;
            kimi::launch_shared_k2_mlp(input, base, base + codes, base + 2u * codes,
                                       reinterpret_cast<const __half*>(base + 3u * codes),
                                       btab.ptr, output.ptr, nullptr, rows, nullptr, partials.ptr);
            check(cudaDeviceSynchronize(), "execute TP6 shared MLP");
        }
        std::vector<float> partial(sum.size());
        check(cudaMemcpy(partial.data(), output.ptr, partial.size() * sizeof(float), cudaMemcpyDeviceToHost),
              "download shared result");
        for (size_t i = 0u; i < sum.size(); ++i) {
            if (!std::isfinite(partial[i])) throw std::runtime_error("invalid rank-local output");
            sum[i] += partial[i];
        }
    }
    return sum;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s TP6_SHARED_DIR TP5_SHARED_DIR\n", argv[0]);
        return 2;
    }
    try {
        constexpr uint32_t rows = 11u;
        std::vector<__nv_bfloat16> host(rows * KIMI_HIDDEN);
        for (size_t i = 0u; i < host.size(); ++i) {
            host[i] = __float2bfloat16_rn(0.7f * std::sin(float(i + 1u) * 0.021f));
        }
        DeviceBuffer<__nv_bfloat16> input(host.size());
        check(cudaMemcpy(input.ptr, host.data(), host.size() * sizeof(host[0]), cudaMemcpyHostToDevice), "upload activations");
        const auto reference = run(argv[1], 6u, rows, input.ptr);
        const auto candidate = run(argv[2], 5u, rows, input.ptr);
        double largest_l2 = 0.0, largest_abs = 0.0;
        for (uint32_t row = 0u; row < rows; ++row) {
            double norm_sq = 0.0, err_sq = 0.0, ref_max = 0.0, err_max = 0.0;
            for (uint32_t col = 0u; col < KIMI_HIDDEN; ++col) {
                size_t i = size_t(row) * KIMI_HIDDEN + col;
                const double err = std::abs(reference[i] - candidate[i]);
                norm_sq += reference[i] * reference[i];
                err_sq += err * err;
                ref_max = std::max(ref_max, std::abs(reference[i]));
                err_max = std::max(err_max, err);
            }
            const double rel = std::sqrt(err_sq / norm_sq);
            if (!std::isfinite(rel) || rel > 2e-6 || err_max > ref_max * 2e-5) {
                std::fprintf(stderr, "row %u relative L2 %.6g, max abs %.6g (max reference %.6g)\n",
                             row, rel, err_max, ref_max);
                throw std::runtime_error("shared expert output exceeds tolerance");
            }
            largest_l2 = std::max(largest_l2, rel);
            largest_abs = std::max(largest_abs, err_max);
        }
        std::printf("%u rows x %u channels: shared TP5 vs TP6 relative L2 at most %.6g, max abs %.6g\n",
                    rows, KIMI_HIDDEN, largest_l2, largest_abs);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
