// vision_v1/kimi_vision.h — Standalone Kimi-K3.1-Pro Vision Tower (MoonViT-3D) + patchmergerv2 Projector
// Runs on one rank in BF16 with FP32 norm/RoPE/softmax/GELU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace kimi_vision {

// Architecture constants (from diagnostics/kimi-fast-20261209/vision/model/config.json)
struct VisionConfig {
    static constexpr uint32_t kPatchSize       = 14u;
    static constexpr uint32_t kPatchDim        = 3u * kPatchSize * kPatchSize;  // 588
    static constexpr uint32_t kMergeKernel     = 2u;
    static constexpr uint32_t kHidden          = 1024u;
    static constexpr uint32_t kQkvHidden       = 1536u;
    static constexpr uint32_t kNumHeads        = 12u;
    static constexpr uint32_t kHeadDim         = 128u;
    static constexpr uint32_t kMlpInter        = 4096u;
    static constexpr uint32_t kNumLayers       = 27u;
    static constexpr uint32_t kPosEmbH         = 64u;
    static constexpr uint32_t kPosEmbW         = 64u;
    static constexpr uint32_t kMaxFrames       = 4u;    // init_pos_emb_time = 4
    static constexpr uint32_t kMaxGridSide     = 512u;
    static constexpr uint32_t kMergeDim        = 4u * kHidden;  // 4096
    static constexpr uint32_t kTextHidden      = 7168u;
    static constexpr uint32_t kExpectedTensors = 168u;
    static constexpr uint32_t kPlaceholderId   = 163605u;  // <|media_pad|>

    // Default RMSNorm eps: 2^-23 = std::numeric_limits<float>::epsilon(), matching PyTorch 2.15
    // torch.nn.RMSNorm(1024, eps=None) on BF16/FP32 inputs (compute dtype is FP32).
    // Configurable at call time so callers can A/B 2^-23 vs 1e-6 vs 2^-7 without repacking weights.
    float vt_norm_eps   = 1.1920928955078125e-7f;  // 2^-23 (FP32 eps)
    float proj_norm_eps = 1e-5f;                   // projector_ln_eps in config.json
};

// Grid geometry for one image (t == 1) or video clip (1 <= t <= 4).
struct VisionGrid {
    uint32_t t  = 1u;
    uint32_t gh = 0u;
    uint32_t gw = 0u;

    constexpr bool valid() const {
        return t >= 1u && t <= VisionConfig::kMaxFrames &&
               gh >= 2u && gw >= 2u && (gh & 1u) == 0u && (gw & 1u) == 0u &&
               gh <= VisionConfig::kMaxGridSide && gw <= VisionConfig::kMaxGridSide;
    }
    constexpr uint32_t spatial_patches() const { return gh * gw; }
    constexpr uint32_t num_patches()     const { return t * gh * gw; }
    constexpr uint32_t num_tokens()      const { return (gh >> 1u) * (gw >> 1u); }
};

struct VisionBlockWeights {
    const __nv_bfloat16* norm0 = nullptr;  // [1024]
    const __nv_bfloat16* norm1 = nullptr;  // [1024]
    const __nv_bfloat16* wqkv  = nullptr;  // [4608, 1024] = [3 * 1536, 1024]
    const __nv_bfloat16* wo    = nullptr;  // [1024, 1536]
    const __nv_bfloat16* fc0   = nullptr;  // [4096, 1024]
    const __nv_bfloat16* fc1   = nullptr;  // [1024, 4096]
};

struct VisionWeights {
    void*    d_slab       = nullptr;  // Contiguous GPU allocation backing the entire SEC_VISION payload
    size_t   slab_bytes   = 0u;
    uint64_t pack_checksum = 0;
    uint64_t section_xxh  = 0ull;

    const __nv_bfloat16* patch_proj = nullptr;  // [1024, 588] (logical [1024, 3, 14, 14])
    const __nv_bfloat16* pos_emb    = nullptr;  // [64, 64, 1024]
    VisionBlockWeights   blocks[VisionConfig::kNumLayers]{};
    const __nv_bfloat16* final_norm = nullptr;  // [1024]
    const __nv_bfloat16* proj0      = nullptr;  // [4096, 4096]
    const __nv_bfloat16* proj2      = nullptr;  // [7168, 4096]
    const __nv_bfloat16* post_norm  = nullptr;  // [7168]

    bool valid() const { return d_slab != nullptr && patch_proj != nullptr && post_norm != nullptr; }
};

// Host-side SEC_VISION descriptor validation (also callable without GPU in host unit tests).
struct PackVisionSummary {
    uint32_t num_tensors   = 0u;
    uint64_t logical_bytes = 0u;
    uint64_t section_xxh64 = 0ull;
};

// Validates a pack_v6 file's header, manifest, SEC_VISION section XXH64, and all 168 tensor descriptors & checksums.
bool verify_vision_pack_host(const char* pack_path, PackVisionSummary* out_summary, std::string* err_out = nullptr);

// Same grid-seeded XXH64 pair as the front. Used by ABI callers without a prepared digest.
void image_content_hash(const float* patches, size_t count, uint32_t gh, uint32_t gw, uint64_t out[2]);
// Verify the standalone serving pack before reserving RAM. Returns zero on failure.
uint64_t verified_vision_pack_bytes(const char* path, uint64_t max_file_bytes, std::string* err_out);

// Loads SEC_VISION from a pack_v6 file (verifying every XXH64 checksum) into a single GPU allocation.
bool load_vision_pack_cuda(const char* pack_path, VisionWeights& out, cudaStream_t stream = nullptr,
                           std::string* err_out = nullptr);
void free_vision_weights(VisionWeights& w);

// Standalone CUDA Vision Encoder (MoonViT-3D + patchmergerv2). Owns cuBLAS handle & reusable scratch workspace.
class VisionEncoder {
public:
    VisionEncoder();
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    bool init(const char* pack_path, cudaStream_t stream = nullptr, std::string* err_out = nullptr);
    // Load the resident pack. reserve() creates the handle and working buffers on demand.
    bool load_weights(const char* pack_path, cudaStream_t stream, std::string* err_out);
    // Attach externally-owned weights (e.g. synthetic unit tests). Does not free `w` on destruction.
    bool init_with_weights(const VisionWeights& w, std::string* err_out = nullptr);
    void release();
    void release_workspace();
    static size_t workspace_bytes(VisionGrid grid);
    bool reserve(VisionGrid grid, cudaStream_t stream, std::string* err_out);

    const VisionWeights& weights() const { return weights_; }

    // Device-to-device forward pass for a single image (t == 1) or video clip (1 <= t <= 4):
    //   d_patches_f32 : [t * gh * gw, 588] normalized FP32 patches (C=3, 14, 14), row-major over (t, gh, gw)
    //   grid          : {t in [1..4], even gh, gw in [2..512]}
    //   d_out_bf16    : [(gh / 2) * (gw / 2), 7168] BF16 projected embeddings (sd2_tpool temporal mean when t > 1)
    bool forward_clip(const float* d_patches_f32, VisionGrid grid, __nv_bfloat16* d_out_bf16,
                      cudaStream_t stream = nullptr, const VisionConfig& cfg = VisionConfig{},
                      std::string* err_out = nullptr);

    bool forward_clip_host(const float* h_patches_f32, VisionGrid grid, uint16_t* h_out_bf16,
                           cudaStream_t stream = nullptr, const VisionConfig& cfg = VisionConfig{},
                           std::string* err_out = nullptr);

    // Variable-grid multi-image / multi-clip batch forward in one call (packed patches -> packed embeddings).
    // Peak workspace scales with max_i(L_i), and each item's output is bit-identical to forward_clip().
    bool forward_batch(const float* d_patches_packed_f32, const VisionGrid* grids, uint32_t num_items,
                       __nv_bfloat16* d_out_packed_bf16, cudaStream_t stream = nullptr,
                       const VisionConfig& cfg = VisionConfig{}, std::string* err_out = nullptr);

    bool forward_batch_host(const float* h_patches_packed_f32, const VisionGrid* grids, uint32_t num_items,
                            uint16_t* h_out_packed_bf16, cudaStream_t stream = nullptr,
                            const VisionConfig& cfg = VisionConfig{}, std::string* err_out = nullptr);

    // Single-image (t == 1) convenience wrappers (preserved for backwards compatibility).
    bool forward(const float* d_patches_f32, uint32_t gh, uint32_t gw, __nv_bfloat16* d_out_bf16,
                 cudaStream_t stream = nullptr, const VisionConfig& cfg = VisionConfig{},
                 std::string* err_out = nullptr);

    bool forward_host(const float* h_patches_f32, uint32_t gh, uint32_t gw, uint16_t* h_out_bf16,
                      cudaStream_t stream = nullptr, const VisionConfig& cfg = VisionConfig{},
                      std::string* err_out = nullptr);

private:
    struct Impl;
    bool ensure_impl(std::string* err_out);
    Impl*         impl_         = nullptr;
    VisionWeights weights_{};
    bool          owns_weights_ = false;
};

// Direct kernel launchers exposed for isolated kernel parity tests.
namespace kernels {

void launch_cast_f32_to_bf16(const float* src, __nv_bfloat16* dst, uint64_t n, cudaStream_t stream);
void launch_add_pos_emb_bilinear(__nv_bfloat16* x, const __nv_bfloat16* pos_emb_64x64,
                                 uint32_t gh, uint32_t gw, cudaStream_t stream);
void launch_add_pos_emb_3d_bilinear(__nv_bfloat16* x, const __nv_bfloat16* pos_emb_64x64,
                                    uint32_t t, uint32_t gh, uint32_t gw, cudaStream_t stream);
void launch_rope_cos_sin_2d(float* cos_out, float* sin_out, uint32_t gh, uint32_t gw, cudaStream_t stream);
void launch_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                         uint32_t rows, uint32_t width, float eps, cudaStream_t stream);
void launch_qkv_split_rope(const __nv_bfloat16* qkv, const float* cos_tbl, const float* sin_tbl,
                           __nv_bfloat16* q_h, __nv_bfloat16* k_h, __nv_bfloat16* v_h,
                           uint32_t L, cudaStream_t stream, uint32_t spatial_L = 0u);
void launch_flash_attn_noncausal_d128(const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
                                      __nv_bfloat16* out_row_major, uint32_t L, cudaStream_t stream);
void launch_gelu_tanh_inplace(__nv_bfloat16* x, uint64_t n, cudaStream_t stream);
void launch_gelu_erf_inplace(__nv_bfloat16* x, uint64_t n, cudaStream_t stream);
void launch_bf16_add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* addend, uint64_t n, cudaStream_t stream);
void launch_sd2_merge_2x2(const __nv_bfloat16* x, __nv_bfloat16* out, uint32_t gh, uint32_t gw, cudaStream_t stream);
void launch_sd2_tpool_merge_2x2(const __nv_bfloat16* x, __nv_bfloat16* out,
                                uint32_t t, uint32_t gh, uint32_t gw, cudaStream_t stream);

}  // namespace kernels

}  // namespace kimi_vision
