#include <cstdint>

namespace {

// Scalar observer for the PMUL1X_F16 trellis book. This uses the same coordinate
// mapping as bench_layer1.cu and is meant to check the packed down projection.
__device__ float trellis_weight(const uint8_t* block, uint32_t row, uint32_t col) {
    constexpr uint32_t bits_per_step = 3u;
    constexpr uint32_t words_per_tile = 12u;
    constexpr uint32_t ring = 384u;
    const uint32_t row_tile = row / 16u;
    const uint32_t col_tile = col / 16u;
    const auto* words = reinterpret_cast<const uint32_t*>(block) +
                        (col_tile * 8u + row_tile) * words_per_tile;
    const uint32_t r = row % 16u;
    const uint32_t c = col % 16u;
    const uint32_t lane = (r % 8u) * 4u + (c % 8u) / 2u;
    const uint32_t state_index = (c >= 8u ? 1u : 0u) + (r >= 8u ? 2u : 0u);
    const uint32_t start = (bits_per_step * (4u * lane + 1u) + ring - 20u) % ring;
    const uint32_t word = start / 32u;
    const uint64_t window = (uint64_t(words[word]) << 32u) | words[(word + 1u) % words_per_tile];
    const uint32_t state = uint32_t((window << ((start % 32u) + state_index * bits_per_step)) >> 44u);
    const uint32_t left = state * 0x13755EC1u;
    const uint32_t right = state * 0xF8D9B559u;
    const uint32_t pair = (c % 2u == 0u) ? left & 0xFFFFu : left >> 16u;
    const uint32_t other = (c % 2u == 0u) ? right >> 16u : right & 0xFFFFu;
    const uint32_t sum = (pair & 255u) + (pair >> 8u) + (other & 255u) + (other >> 8u);
    return float(int(sum) - 510) * (1774.0f / 262144.0f);
}

}  // namespace

extern "C" __global__ void routed_projection(const uint8_t* codes, const float* transformed,
                                             float* output, uint32_t units, uint32_t rows) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const uint32_t output_tile = row / 128u;
    float sum = 0.0f;
    for (uint32_t unit = 0u; unit < units; ++unit) {
        const auto* code_tile = codes + (output_tile * units + unit) * 3072u;
        for (uint32_t col = 0u; col < 128u; ++col) {
            sum = fmaf(trellis_weight(code_tile, row % 128u, col), transformed[unit * 128u + col], sum);
        }
    }
    output[row] = sum;
}
