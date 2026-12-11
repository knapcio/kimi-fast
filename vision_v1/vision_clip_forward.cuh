#pragma once

#include "kimi_vision.h"
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace kimi_vision::detail {

inline bool fail_msg(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    else std::fprintf(stderr, "[kimi_vision] %s\n", msg.c_str());
    return false;
}

inline bool gemm_bf16_rowmajor(cublasHandle_t handle, const __nv_bfloat16* A, const __nv_bfloat16* B,
                               __nv_bfloat16* C, uint32_t M, uint32_t N, uint32_t K, float beta,
                               std::string* err_out)
{
    // Row-major C[M,N] = A[M,K] @ B[N,K]^T + beta * C[M,N]
    // Col-major C^T[N,M] = B^T^T[N,K] @ A^T[K,M] + beta * C^T[N,M]
    const float alpha = 1.0f;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        int(N), int(M), int(K),
        &alpha,
        B, CUDA_R_16BF, int(K),
        A, CUDA_R_16BF, int(K),
        &beta,
        C, CUDA_R_16BF, int(N),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return fail_msg(err_out, "cublasGemmEx failed with status " + std::to_string(int(st)));
    }
    return true;
}

inline size_t a256_v(size_t v) { return (v + 255u) & ~size_t(255u); }

inline size_t vision_ws_bytes_for(const VisionGrid& g) {
    using C = VisionConfig;
    const size_t sp_L       = g.spatial_patches();
    const size_t L          = g.num_patches();
    const size_t N          = g.num_tokens();
    const size_t x_bytes    = a256_v(L * C::kHidden * 2u);
    const size_t h_bytes    = a256_v(L * C::kHidden * 2u);
    const size_t big_elems  = std::max<size_t>(L * (3u * C::kQkvHidden), N * C::kTextHidden);
    const size_t big_bytes  = a256_v(big_elems * 2u);
    const size_t qkv_bytes  = a256_v(L * C::kQkvHidden * 2u);
    const size_t aux_bytes  = a256_v(std::max<size_t>(3u * qkv_bytes, N * C::kMergeDim * 2u * 2u));
    const size_t rope_bytes = a256_v(sp_L * 64u * sizeof(float));
    return x_bytes + h_bytes + big_bytes + aux_bytes + 2u * rope_bytes;
}

template <class Observer = std::nullptr_t>
bool run_one_clip_ws(cublasHandle_t cublas, const VisionWeights& weights, void* ws_ptr,
                     const float* d_patches_f32, const VisionGrid& grid, __nv_bfloat16* d_out_bf16,
                     cudaStream_t stream, const VisionConfig& cfg, std::string* err_out,
                     Observer observe = nullptr)
{
    using C = VisionConfig;
    const uint32_t sp_L = grid.spatial_patches();
    const uint32_t L    = grid.num_patches();
    const uint32_t N    = grid.num_tokens();

    const size_t x_bytes    = a256_v(size_t(L) * C::kHidden * 2u);
    const size_t h_bytes    = a256_v(size_t(L) * C::kHidden * 2u);
    const size_t big_elems  = std::max<size_t>(size_t(L) * (3u * C::kQkvHidden), size_t(N) * C::kTextHidden);
    const size_t big_bytes  = a256_v(big_elems * 2u);
    const size_t qkv_bytes  = a256_v(size_t(L) * C::kQkvHidden * 2u);
    const size_t aux_bytes  = a256_v(std::max<size_t>(3u * qkv_bytes, size_t(N) * C::kMergeDim * 2u * 2u));
    const size_t rope_bytes = a256_v(size_t(sp_L) * 64u * sizeof(float));

    uint8_t* base = static_cast<uint8_t*>(ws_ptr);
    auto* x_buf    = reinterpret_cast<__nv_bfloat16*>(base); base += x_bytes;
    auto* h_buf    = reinterpret_cast<__nv_bfloat16*>(base); base += h_bytes;
    auto* big_buf  = reinterpret_cast<__nv_bfloat16*>(base); base += big_bytes;
    auto* aux_base = base;                                    base += aux_bytes;
    auto* cos_tbl  = reinterpret_cast<float*>(base);          base += rope_bytes;
    auto* sin_tbl  = reinterpret_cast<float*>(base);

    auto* q_h = reinterpret_cast<__nv_bfloat16*>(aux_base);
    auto* k_h = reinterpret_cast<__nv_bfloat16*>(aux_base + qkv_bytes);
    auto* v_h = reinterpret_cast<__nv_bfloat16*>(aux_base + 2u * qkv_bytes);

    // 1. Patch embedding: patches [L, 588] -> BF16 -> GEMM [L, 1024] + 2D bilinear (+ 1D sincos when t > 1)
    kernels::launch_cast_f32_to_bf16(d_patches_f32, h_buf, uint64_t(L) * C::kPatchDim, stream);
    if (!gemm_bf16_rowmajor(cublas, h_buf, weights.patch_proj, x_buf, L, C::kHidden, C::kPatchDim, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_add_pos_emb_3d_bilinear(x_buf, weights.pos_emb, grid.t, grid.gh, grid.gw, stream);
    kernels::launch_rope_cos_sin_2d(cos_tbl, sin_tbl, grid.gh, grid.gw, stream);

    // 2. 27 Pre-Norm Encoder Blocks (spatio-temporal bidirectional attention over all L = t * gh * gw patches)
    for (uint32_t l = 0u; l < C::kNumLayers; l++) {
        const VisionBlockWeights& B = weights.blocks[l];
        kernels::launch_rmsnorm_bf16(x_buf, B.norm0, h_buf, L, C::kHidden, cfg.vt_norm_eps, stream);
        if (!gemm_bf16_rowmajor(cublas, h_buf, B.wqkv, big_buf, L, 3u * C::kQkvHidden, C::kHidden, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_qkv_split_rope(big_buf, cos_tbl, sin_tbl, q_h, k_h, v_h, L, stream, sp_L);
        kernels::launch_flash_attn_noncausal_d128(q_h, k_h, v_h, big_buf, L, stream);
        if constexpr (!std::is_same_v<Observer, std::nullptr_t>) {
            observe(l, q_h, k_h, v_h, big_buf);
        }
        if (!gemm_bf16_rowmajor(cublas, big_buf, B.wo, h_buf, L, C::kHidden, C::kQkvHidden, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_bf16_add_inplace(x_buf, h_buf, uint64_t(L) * C::kHidden, stream);
        kernels::launch_rmsnorm_bf16(x_buf, B.norm1, h_buf, L, C::kHidden, cfg.vt_norm_eps, stream);
        if (!gemm_bf16_rowmajor(cublas, h_buf, B.fc0, big_buf, L, C::kMlpInter, C::kHidden, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_gelu_tanh_inplace(big_buf, uint64_t(L) * C::kMlpInter, stream);
        if (!gemm_bf16_rowmajor(cublas, big_buf, B.fc1, h_buf, L, C::kHidden, C::kMlpInter, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_bf16_add_inplace(x_buf, h_buf, uint64_t(L) * C::kHidden, stream);
    }

    // 3. Final RMSNorm + sd2_tpool (temporal mean over t + 2x2 spatial concat) -> [N, 4096]
    kernels::launch_rmsnorm_bf16(x_buf, weights.final_norm, h_buf, L, C::kHidden, cfg.vt_norm_eps, stream);
    auto* merged_buf = reinterpret_cast<__nv_bfloat16*>(aux_base);
    auto* proj0_buf  = reinterpret_cast<__nv_bfloat16*>(aux_base + a256_v(size_t(N) * C::kMergeDim * 2u));
    kernels::launch_sd2_tpool_merge_2x2(h_buf, merged_buf, grid.t, grid.gh, grid.gw, stream);

    // 4. patchmergerv2 Projector: Linear(4096->4096) -> GELU(erf) -> Linear(4096->7168) -> RMSNorm(1e-5)
    if (!gemm_bf16_rowmajor(cublas, merged_buf, weights.proj0, proj0_buf, N, C::kMergeDim, C::kMergeDim, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_gelu_erf_inplace(proj0_buf, uint64_t(N) * C::kMergeDim, stream);
    if (!gemm_bf16_rowmajor(cublas, proj0_buf, weights.proj2, big_buf, N, C::kTextHidden, C::kMergeDim, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_rmsnorm_bf16(big_buf, weights.post_norm, d_out_bf16, N, C::kTextHidden, cfg.proj_norm_eps, stream);
    return true;
}

}  // namespace kimi_vision::detail
