#pragma once

#include "vision_memory.h"
#include "../vision_v1/kimi_vision.h"
#include "../include/kimi_fast_batch.h"
#include "../include/kimi_vision_inject.h"
#include <algorithm>
#include <cstdio>
#include <sys/stat.h>

namespace kimi::vision {

// A single image sequence owns the projection slab until release.
struct ServingTower {
    static constexpr uint32_t max_images = 8;
    static constexpr uint32_t max_rows = 4096;
    static constexpr kimi_vision::VisionGrid largest{1, 128, 128};
    static_assert(largest.num_tokens() == max_rows);
    static constexpr size_t input_bytes = size_t(max_rows) * 4 * 588 * sizeof(float);
    static constexpr size_t output_bytes = size_t(max_rows) * 7168 * sizeof(__nv_bfloat16);

    kimi_vision::VisionEncoder encoder;
    float* patches = nullptr;
    __nv_bfloat16* embeddings = nullptr;
    uint32_t positions[max_rows]{};
    ChunkInjectPlan plan;
    bool enabled = false;
    bool occupied = false;

    void release() {
        encoder.release();
        if (patches) cudaFree(patches);
        if (embeddings) cudaFree(embeddings);
        patches = nullptr;
        embeddings = nullptr;
    }
    ~ServingTower() { release(); }

    static uint64_t workspace_bytes() {
        return input_bytes + output_bytes + kimi_vision::VisionEncoder::workspace_bytes(largest);
    }

    static uint64_t reservation(const std::string& path, uint64_t available) {
        struct stat st{};
        if (stat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) return 0;
        std::string err;
        // Upload needs both the host copy and the weight slab. Apply that bound
        // before the verifier allocates from any untrusted file geometry.
        const auto bytes = kimi_vision::verified_vision_pack_bytes(path.c_str(), available / 2, &err);
        if (!bytes) {
            std::fprintf(stderr, "[vision] pack validation failed: %s\n", err.c_str());
            return 0;
        }
        return bytes + workspace_bytes();
    }

    bool load(const std::string& path, uint64_t plan_room, uint64_t available, cudaStream_t stream) {
        struct stat st{};
        if (stat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) return false;
        const uint64_t file = uint64_t(st.st_size);
        // File size bounds the weight slab. During upload the loader also holds a host copy.
        const uint64_t work = workspace_bytes();
        if (file > plan_room || work > plan_room - file || file > available ||
            std::max(work, file) > available - file) {
            std::fprintf(stderr, "[vision] pack %.1f MiB, workspace %.1f MiB, remaining plan %.1f MiB, "
                         "available %.1f MiB\n", double(file) / (1u << 20), double(work) / (1u << 20),
                         double(plan_room) / (1u << 20), double(available) / (1u << 20));
            return false;
        }
        std::string err;
        if (encoder.init(path.c_str(), stream, &err) && encoder.reserve(largest, stream, &err) &&
            cudaMalloc(&patches, input_bytes) == cudaSuccess &&
            cudaMalloc(&embeddings, output_bytes) == cudaSuccess) return true;
        std::fprintf(stderr, "[vision] reservation or pack load failed: %s\n", err.c_str());
        release();
        (void)cudaGetLastError();
        return false;
    }

    static uint32_t validate(const KimiVisionImage* images, uint32_t count) {
        uint32_t rows = 0;
        if (!images || !count || count > max_images) return 0;
        for (uint32_t i = 0; i < count; ++i) {
            const kimi_vision::VisionGrid grid{1, images[i].gh, images[i].gw};
            if (!grid.valid() || !images[i].patches || grid.num_tokens() > max_rows - rows ||
                images[i].num_floats != size_t(grid.num_patches()) * 588) return 0;
            rows += grid.num_tokens();
        }
        return rows;
    }

    bool bind(const uint32_t* tokens, uint32_t n, uint32_t rows, InjectDesc& desc) {
        if (!enabled || occupied || rows == 0 || rows > max_rows || !tokens) return false;
        if (!collect_positions(tokens, n, positions, rows)) return false;
        desc = {embeddings, positions, rows, kPlaceholderTokenId, &plan};
        return true;
    }

    bool project(const KimiVisionImage* images, uint32_t count, cudaStream_t stream) {
        uint32_t row = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& image = images[i];
            const kimi_vision::VisionGrid g{1, image.gh, image.gw};
            if (cudaMemcpyAsync(patches, image.patches, image.num_floats * sizeof(float),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                !encoder.forward_clip(patches, g, embeddings + size_t(row) * 7168, stream)) {
                (void)cudaStreamSynchronize(stream);
                return false;
            }
            row += g.num_tokens();
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }
};
}  // namespace kimi::vision
