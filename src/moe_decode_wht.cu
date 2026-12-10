// moe_decode_wht.cu — Builds the per-layer decode MoE sign-factoring state (MoeDecodeWhtTable).
// Verification is the prefill v7 Wave F check (launch_moe_v7_verify_signs): every expert's gate_su/up_su
// (signs.in) and down_sv (signs.out) 128-blocks must equal block b0 XOR one layer-wide sign pattern,
// bit for bit, with no Inf/NaN. Any mismatch leaves that side of that layer on the baseline kernels. Compact
// layers (MoeLayout::Compact) carry the verified sign vectors in their sign tail and factor on both sides.
#include "kimi_moe_decode_wht.h"
#ifdef KIMI_HAS_PREFILL_V7
#include "moe_prefill_v7.cuh"
#endif

#include <cstddef>
#include <vector>

namespace kimi {

void MoeDecodeWhtTable::release() {
    if (meta_mem) cudaFree(meta_mem);
    if (mag_mem) cudaFree(mag_mem);
    meta_mem = nullptr;
    mag_mem  = nullptr;
    bytes    = 0u;
    n_moe = n_in_ok = n_out_ok = 0u;
    for (auto& w : layer) w = MoeDecodeWht{};
}

#ifndef KIMI_HAS_PREFILL_V7
// Without the v7 verifier no layer can be proven sign-invariant: every layer stays on the baseline.
bool MoeDecodeWhtTable::build(const uint8_t* const*, uint32_t, bool, bool, cudaStream_t, const MoeLayout*) {
    release();
    return true;
}
#else
namespace {

constexpr size_t kMetaAlign  = 256u;
constexpr size_t kXWhtBytes  = size_t(KIMI_MOE_XWHT_ROWS) * KIMI_ROUTED_HIDDEN * sizeof(float);
constexpr size_t kLayerMagsB = size_t(KIMI_EXPERTS) * MOE_DEC_MAG_STRIDE * sizeof(__half);

size_t meta_bytes(uint32_t num_layers) {
    const size_t b = size_t(num_layers) * sizeof(kimi_v7::MoeV7SignMeta);
    return (b + kMetaAlign - 1u) & ~(kMetaAlign - 1u);
}

const uint32_t* meta_mask(const kimi_v7::MoeV7SignMeta* metas, uint32_t l, size_t field_off) {
    return reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(metas + l) + field_off);
}

}  // namespace

bool MoeDecodeWhtTable::build(const uint8_t* const* blobs, uint32_t num_layers, bool use_in, bool use_out,
                              cudaStream_t stream, const MoeLayout* layouts) {
    release();
    error = cudaSuccess;
    if (blobs == nullptr || num_layers == 0u || num_layers > KIMI_NUM_LAYERS || !(use_in || use_out)) return true;
    bool any_blob = false;
    for (uint32_t l = 0u; l < num_layers; l++) any_blob = any_blob || blobs[l] != nullptr;
    if (!any_blob) return true;  // dense-only: no MoE layer, nothing to factor or allocate
    // Every failure below records its CUDA status once in `error` (the verifier launcher leaves it pending).
    const auto fail = [this](cudaError_t e) {
        const cudaError_t pending = cudaGetLastError();
        error = (e != cudaSuccess) ? e : ((pending != cudaSuccess) ? pending : cudaErrorUnknown);
        release();
        return false;
    };
    const size_t mb = meta_bytes(num_layers);
    if (const cudaError_t e = cudaMalloc(&meta_mem, mb + kXWhtBytes); e != cudaSuccess) {
        meta_mem = nullptr;
        return fail(e);
    }
    auto* metas = static_cast<kimi_v7::MoeV7SignMeta*>(meta_mem);
    float* x_wht = reinterpret_cast<float*>(static_cast<uint8_t*>(meta_mem) + mb);

    // 1. Bitwise sign verification of both sides of every MoE layer (device, then one host copy).
    for (uint32_t l = 0u; l < num_layers; l++) {
        if (blobs[l] == nullptr) continue;
        n_moe++;
        const MoeLayout ly = layouts ? layouts[l] : MoeLayout::Full;
        if (!kimi_v7::launch_moe_v7_verify_signs(blobs[l], metas + l, use_in, use_out, stream, ly)) {
            return fail(cudaSuccess);
        }
    }
    std::vector<kimi_v7::MoeV7SignMeta> h_meta(num_layers);
    if (const cudaError_t e = cudaMemcpyAsync(h_meta.data(), metas, size_t(num_layers) * sizeof(kimi_v7::MoeV7SignMeta),
                                              cudaMemcpyDeviceToHost, stream);
        e != cudaSuccess) {
        return fail(e);
    }
    if (const cudaError_t e = cudaStreamSynchronize(stream); e != cudaSuccess) return fail(e);

    // 2. Compact magnitude records only for layers with at least one verified side.
    std::vector<uint32_t> fact;
    for (uint32_t l = 0u; l < num_layers; l++) {
        if (blobs[l] != nullptr && (h_meta[l].sign_in_ok != 0u || h_meta[l].sign_out_ok != 0u)) fact.push_back(l);
    }
    bytes = mb + kXWhtBytes;
    if (!fact.empty()) {
        if (const cudaError_t e = cudaMalloc(&mag_mem, fact.size() * kLayerMagsB); e != cudaSuccess) {
            mag_mem = nullptr;
            return fail(e);
        }
        bytes += fact.size() * kLayerMagsB;
    }
    for (size_t i = 0u; i < fact.size(); i++) {
        const uint32_t l = fact[i];
        __half* mags = reinterpret_cast<__half*>(static_cast<uint8_t*>(mag_mem) + i * kLayerMagsB);
        launch_moe_decode_extract_mags(blobs[l], mags, stream, layouts ? layouts[l] : MoeLayout::Full);
        MoeDecodeWht& w = layer[l];
        w.mags          = mags;
        w.x_wht         = x_wht;
        w.sign_in_mask  = h_meta[l].sign_in_ok
                        ? meta_mask(metas, l, offsetof(kimi_v7::MoeV7SignMeta, sign_in_mask)) : nullptr;
        w.sign_out_mask = h_meta[l].sign_out_ok
                        ? meta_mask(metas, l, offsetof(kimi_v7::MoeV7SignMeta, sign_out_mask)) : nullptr;
        n_in_ok  += h_meta[l].sign_in_ok  ? 1u : 0u;
        n_out_ok += h_meta[l].sign_out_ok ? 1u : 0u;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return fail(e);
    if (const cudaError_t e = cudaStreamSynchronize(stream); e != cudaSuccess) return fail(e);
    return true;
}
#endif  // KIMI_HAS_PREFILL_V7

}  // namespace kimi
