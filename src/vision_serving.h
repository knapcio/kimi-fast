#pragma once

#include "vision_memory.h"
#include "../include/kimi_prefix_images.h"
#include "../vision_v1/kimi_vision.h"
#include "../include/kimi_fast_batch.h"
#include "../include/kimi_vision_inject.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <sys/stat.h>
#include <thread>

#ifndef KIMI_VISION_WORKSPACE_IDLE_SECONDS
#define KIMI_VISION_WORKSPACE_IDLE_SECONDS 120
#endif

namespace kimi::vision {

// Rank zero projects one image batch into the shared embedding slab.
struct ServingTower {
    static constexpr uint32_t max_images = prefix::Images::capacity;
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
    uint32_t preferred_rank = UINT32_MAX;
    bool enabled = false;
    bool single_active = false;
    ProjectionLease lease;
    prefix::Images cache_images{};
    uint64_t projected_images = 0;

    // The engine serializes serving calls. This lock also excludes the idle
    // worker while projecting or changing the sequence pins on the slab.
    std::mutex workspace_mutex;
    uint32_t active_images = 0;

    // Workspace teardown can synchronize the device. Exclude it from serving
    // forwards that may capture a CUDA graph.
    std::unique_lock<std::mutex> lock_for_forward() {
        return idle_worker.joinable() ? std::unique_lock<std::mutex>(workspace_mutex)
                                      : std::unique_lock<std::mutex>();
    }

    void release() {
        if (idle_worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock(workspace_mutex);
                stopping = true;
            }
            workspace_changed.notify_one();
            idle_worker.join();
        }
        release_workspace();
        encoder.release();
    }
    ~ServingTower() { release(); }

    // Caller holds workspace_mutex. Allocate before issuing any mesh command.
    bool ensure_workspace(cudaStream_t stream) {
        if (!embeddings) {
            try {
                std::string err;
                cudaError_t status = cudaSuccess;
                if (encoder.reserve(largest, stream, &err) &&
                    (status = cudaMalloc(&patches, input_bytes)) == cudaSuccess &&
                    (status = cudaMalloc(&embeddings, output_bytes)) == cudaSuccess &&
                    (status = start_idle_worker()) == cudaSuccess) {
                    touch_workspace();
                    return true;
                }
                std::fprintf(stderr, "[vision] could not allocate workspace: %s\n",
                             status == cudaSuccess ? err.c_str() : cudaGetErrorString(status));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[vision] could not allocate workspace: %s\n", e.what());
            }
            release_workspace();
            (void)cudaGetLastError();
            return false;
        }
        touch_workspace();
        return true;
    }

    void finish_batch_image(uint32_t sid) {
        std::lock_guard<std::mutex> lock(workspace_mutex);
        lease.release(sid);
        if (--active_images == 0) touch_workspace();
    }

    // Caller holds workspace_mutex.
    void set_single_active(bool active) {
        if (single_active && !active) touch_workspace();
        single_active = active;
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr auto idle_timeout = std::chrono::seconds(KIMI_VISION_WORKSPACE_IDLE_SECONDS);
    static_assert(idle_timeout.count() > 0);
    std::condition_variable workspace_changed;
    std::thread idle_worker;
    Clock::time_point idle_deadline{};
    bool stopping = false;

    void release_workspace() {
        encoder.release_workspace();
        if (patches) cudaFree(patches);
        if (embeddings) cudaFree(embeddings);
        patches = nullptr;
        embeddings = nullptr;
    }

    void touch_workspace() {
        idle_deadline = Clock::now() + idle_timeout;
        workspace_changed.notify_one();
    }

    cudaError_t start_idle_worker() {
        if (idle_worker.joinable()) return cudaSuccess;
        int device = 0;
        const auto status = cudaGetDevice(&device);
        if (status != cudaSuccess) return status;
        stopping = false;
        idle_worker = std::thread([this, device] {
            std::unique_lock<std::mutex> lock(workspace_mutex);
            while (!stopping) {
                if (!embeddings || active_images || single_active) {
                    workspace_changed.wait(lock);
                } else if (Clock::now() < idle_deadline) {
                    workspace_changed.wait_until(lock, idle_deadline);
                } else if (cudaSetDevice(device) == cudaSuccess) {
                    release_workspace();
                } else {
                    std::fprintf(stderr, "[vision] could not select CUDA device for workspace eviction\n");
                    idle_deadline = Clock::now() + idle_timeout;
                }
            }
        });
        return cudaSuccess;
    }

public:

    static uint64_t workspace_bytes() {
        return input_bytes + output_bytes + kimi_vision::VisionEncoder::workspace_bytes(largest);
    }

    static uint64_t reservation(const std::string& path, uint64_t available) {
        struct stat st{};
        if (stat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) return 0;
        std::string err;
        // Upload needs both the host copy and the weight slab. Apply that bound
        // before the verifier allocates from any untrusted file geometry.
        if (uint64_t(st.st_size) > available / 2) {
            std::fprintf(stderr, "[vision] refused on rank 0: pack upload needs %llu bytes, %llu available\n",
                         2ull * uint64_t(st.st_size), static_cast<unsigned long long>(available));
            return 0;
        }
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
            std::fprintf(stderr, "[vision] refused on rank 0: pack %.1f MiB, workspace %.1f MiB, remaining plan %.1f MiB, "
                         "available %.1f MiB\n", double(file) / (1u << 20), double(work) / (1u << 20),
                         double(plan_room) / (1u << 20), double(available) / (1u << 20));
            return false;
        }
        std::string err;
        if (encoder.load_weights(path.c_str(), stream, &err)) return true;
        std::fprintf(stderr, "[vision] pack load failed: %s\n", err.c_str());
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

    bool bind(const uint32_t* tokens, uint32_t n, uint32_t rows) {
        if (!enabled || single_active || lease.owner != UINT32_MAX || rows == 0 || rows > max_rows || !tokens) return false;
        return collect_positions(tokens, n, positions, rows);
    }

    InjectDesc descriptor(uint32_t rows) {
        return {embeddings, positions, rows, kPlaceholderTokenId, &plan};
    }

    bool bind_cache_images(const KimiVisionImage* images, uint32_t count, const uint64_t (*hashes)[2]) {
        cache_images = {};
        cache_images.count = count;
        cache_images.pack_checksum = encoder.weights().pack_checksum;
        uint32_t row = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& im = images[i];
            const uint32_t rows = kimi_vision::VisionGrid{1, im.gh, im.gw}.num_tokens();
            auto& span = cache_images.spans[i];
            span.begin = positions[row];
            span.end = span.begin + rows;
            if (positions[row + rows - 1] != span.end - 1) return false;
            if (hashes) std::copy_n(hashes[i], 2, span.hash);
            else kimi_vision::image_content_hash(im.patches, im.num_floats, im.gh, im.gw, span.hash);
            row += rows;
        }
        return true;
    }

    bool project(const KimiVisionImage* images, uint32_t count, cudaStream_t stream, uint32_t hit = 0) {
        uint32_t row = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& image = images[i];
            const kimi_vision::VisionGrid g{1, image.gh, image.gw};
            const uint32_t base = row;
            row += g.num_tokens();
            if (positions[row - 1] < hit) continue;
            ++projected_images;
            if (cudaMemcpyAsync(patches, image.patches, image.num_floats * sizeof(float),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                !encoder.forward_clip(patches, g, embeddings + size_t(base) * 7168, stream)) {
                (void)cudaStreamSynchronize(stream);
                return false;
            }
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }
};
}  // namespace kimi::vision
