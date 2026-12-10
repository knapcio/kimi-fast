// kimi_moe_decode_wht.h — Per-layer state for the lossless sign-factored decode MoE
// (Pre-WHT FC1 + Post-WHT Down, see MoeDecodeWht in kimi_kernels.cuh).
//
// build() runs the prefill v7 MoeV7SignMeta verifier (launch_moe_v7_verify_signs, bitwise, fail-closed)
// on every MoE layer and extracts the compact per-block magnitude table only for layers where at least
// one side verified. Layers that fail keep the baseline kernels (get() returns the per-side masks, with
// nullptr for a failed side). The rank*.kimi blobs are only read, never modified.
//
// Device memory: 93 x 912 B sign metadata + 224 KiB x_wht scratch + 168 KiB per factored layer
// (92 MoE layers: 15.1 MiB + 0.3 MiB).
#pragma once

#include "kimi_kernels.cuh"
#include <stddef.h>
#include <stdint.h>

namespace kimi {

struct MoeDecodeWhtTable {
    MoeDecodeWht layer[KIMI_NUM_LAYERS] = {};
    void*    meta_mem  = nullptr;  // [num_layers] MoeV7SignMeta + [16, 3584] FP32 x_wht
    void*    mag_mem   = nullptr;  // [n_factored, 896, MOE_DEC_MAG_STRIDE] FP16
    size_t   bytes     = 0u;       // total device bytes held
    uint32_t n_moe     = 0u;       // layers with an expert blob
    uint32_t n_in_ok   = 0u;       // layers using Pre-WHT FC1
    uint32_t n_out_ok  = 0u;       // layers using Post-WHT Down
    cudaError_t error  = cudaSuccess;  // CUDA status of the last failed build() (cudaSuccess after a good one)

    // blobs[l] = layer l expert blob base or nullptr; layouts[l] its MoeLayout (layouts == nullptr: all full).
    // use_in / use_out enable the Pre-WHT FC1 / Post-WHT Down sides. A compact layer's factorization was proven
    // when it was compacted, so its sides come straight from the layer sign tail (no verification pass).
    // Synchronizes `stream`. Returns false only on CUDA errors (the table is then released, every layer is baseline
    // and `error` holds the status). No allocation without at least one expert blob (dense-only layer sets). Builds
    // without the prefill v7 verifier (KIMI_PREFILL_V7=0) keep every layer on the baseline.
    bool build(const uint8_t* const* blobs, uint32_t num_layers, bool use_in, bool use_out, cudaStream_t stream,
               const MoeLayout* layouts = nullptr);
    const MoeDecodeWht* get(uint32_t l) const {
        return (l < KIMI_NUM_LAYERS && layer[l].mags != nullptr) ? &layer[l] : nullptr;
    }
    void release();
    MoeDecodeWhtTable() = default;
    MoeDecodeWhtTable(const MoeDecodeWhtTable&) = delete;
    MoeDecodeWhtTable& operator=(const MoeDecodeWhtTable&) = delete;
    ~MoeDecodeWhtTable() { release(); }
};

}  // namespace kimi
