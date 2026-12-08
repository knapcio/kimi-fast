// turbo_boot.cu — Opt-in `--turbo` boot conversion: MXFP8 dense decode weights -> W4 (MXFP4) tiles on GPU.
#include "turbo_boot.h"
#include "dense_slab_plan.h"
#include "kimi_pack_bridge.h"
#include "kimi_turbo.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace kimi {

namespace {

using slab::ArenaGuard;
using slab::ConvTensor;
using slab::Reloc;
using slab::align256;

constexpr uint32_t kMaxConv = 8u;
constexpr const char* kTag = "turbo";

uint32_t collect_conv(const LoadedLayer& L, ConvTensor* out) {
    uint32_t n = 0u;
    auto add = [&](uint8_t* w, uint8_t* s, uint32_t N, uint32_t K) {
        if (w && s && N > 0u && n < kMaxConv) out[n++] = {w, s, N, K};
    };
    if (!L.is_mla) {
        add(L.w_qkvg, L.s_qkvg, 8192u, KIMI_HIDDEN);
    } else {
        add(L.w_qa,     L.s_qa,     1536u, KIMI_HIDDEN);
        add(L.w_qb,     L.s_qb,     3072u, 1536u);
        add(L.w_kva,    L.s_kva,    576u,  KIMI_HIDDEN);
        add(L.w_g,      L.s_g,      2048u, KIMI_HIDDEN);
        add(L.w_idx_wq, L.s_idx_wq, 4096u, 1536u);
    }
    add(L.w_o, L.s_o, KIMI_HIDDEN, 2048u);
    if (L.is_dense_ffn) {
        add(L.w_dense_gate, L.s_dense_gate, 5632u, KIMI_HIDDEN);
        add(L.w_dense_up,   L.s_dense_up,   5632u, KIMI_HIDDEN);
        add(L.w_dense_down, L.s_dense_down, KIMI_HIDDEN, 5632u);
    } else {
        add(L.w_down_proj, L.s_down_proj, L.down_count, KIMI_HIDDEN);
        add(L.w_up_proj,   L.s_up_proj,   L.up_count,   KIMI_ROUTED_HIDDEN);
    }
    return n;
}

// Device flag raised by the quantizer for NaN weights or reserved scales.
struct BadFlag {
    uint32_t* d = nullptr;
    BadFlag() = default;
    BadFlag(const BadFlag&) = delete;
    BadFlag& operator=(const BadFlag&) = delete;
    ~BadFlag() { if (d) cudaFree(d); }
};

// Enqueues quantization + relocation copies for one layer, then drains `stream` unconditionally: once anything
// was enqueued, the arena must not be freed while GPU writes to it may still be queued.
bool run_layer_kernels(const LoadedLayer& L, const ConvTensor* ct, uint32_t n, const uint64_t* w4_off,
                       const uint64_t* s4_off, const std::vector<Reloc>& rel, uint8_t* base, uint32_t* d_bad,
                       cudaStream_t stream) {
    bool ok = cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), stream) == cudaSuccess;
    for (uint32_t i = 0u; i < n && ok; i++) {
        ok = launch_turbo_quant_l1_to_w4(ct[i].w, ct[i].s, base + w4_off[i], base + s4_off[i],
                                         ct[i].N, ct[i].K, stream, d_bad);
    }
    for (size_t i = 0; i < rel.size() && ok; i++) {
        ok = cudaMemcpyAsync(base + rel[i].dst_off, reinterpret_cast<const void*>(rel[i].src), rel[i].bytes,
                             cudaMemcpyDefault, stream) == cudaSuccess;
    }
    const cudaError_t launch_err = ok ? cudaSuccess : cudaGetLastError();
    const cudaError_t sync_err = cudaStreamSynchronize(stream);  // always, even after a failed enqueue
    uint32_t bad = 0u;
    const bool read_ok = (sync_err == cudaSuccess) &&
                         cudaMemcpy(&bad, d_bad, sizeof(bad), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!ok || !read_ok) {
        std::fprintf(stderr, "[turbo] L%02u: conversion failed (launch: %s, sync: %s)\n", L.layer_idx,
                     cudaGetErrorString(launch_err), cudaGetErrorString(sync_err));
        return false;
    }
    if (bad != 0u) {
        std::fprintf(stderr, "[turbo] L%02u: MXFP8 weights contain E4M3 NaN bytes or reserved UE8M0 0xff scales; "
                     "refusing to quantize them to finite W4 weights\n", L.layer_idx);
        return false;
    }
    return true;
}

bool convert_one_layer(LoadedLayer& L, const std::vector<PackDenseSpan>* spans, uint32_t* d_bad,
                       TurboBootState& st, cudaStream_t stream) {
    ConvTensor ct[kMaxConv];
    const uint32_t n = collect_conv(L, ct);
    std::vector<long> rel_idx;
    if (spans && !slab::plan_relocations(L, *spans, ct, n, rel_idx, kTag)) return false;

    uint64_t total = 0ull;
    uint64_t w4_off[kMaxConv], s4_off[kMaxConv];
    for (uint32_t i = 0u; i < n; i++) {
        const uint64_t wb = uint64_t(ct[i].N) * ct[i].K;
        w4_off[i] = total; total += align256(wb >> 1u);
        s4_off[i] = total; total += align256(wb >> 5u);
    }
    std::vector<Reloc> rel;
    rel.reserve(rel_idx.size());
    uint64_t rel_bytes = 0ull;
    for (long si : rel_idx) {
        rel.push_back({(*spans)[si].ptr, (*spans)[si].bytes, total});
        total += align256((*spans)[si].bytes);
        rel_bytes += (*spans)[si].bytes;
    }
    if (n == 0u && rel.empty()) return true;

    st.arenas.reserve(st.arenas.size() + 1u);  // the hand-off below cannot throw once the arena exists
    ArenaGuard arena;
    if (!arena.buf.alloc(total)) {
        std::fprintf(stderr, "[turbo] L%02u: arena alloc of %llu B failed\n", L.layer_idx, (unsigned long long)total);
        return false;
    }
    auto* base = static_cast<uint8_t*>(arena.buf.ptr);
    if (!run_layer_kernels(L, ct, n, w4_off, s4_off, rel, base, d_bad, stream)) return false;
    for (uint32_t i = 0u; i < n; i++) {
        if (!turbo_register(&st, ct[i].w, ct[i].s, base + w4_off[i], base + s4_off[i], ct[i].N, ct[i].K)) {
            std::fprintf(stderr, "[turbo] L%02u: registering tensor %u (N=%u K=%u) failed\n",
                         L.layer_idx, i, ct[i].N, ct[i].K);
            return false;  // turbo_release() drops the entries registered so far
        }
    }
    slab::apply_relocations(L, rel, base);
    if (spans && !spans->empty() &&
        !slab::verify_no_stale(L, spans->front().ptr, spans->back().ptr + spans->back().bytes, ct, n, kTag)) {
        return false;
    }
    for (uint32_t i = 0u; i < n; i++) {
        const uint64_t wb = uint64_t(ct[i].N) * ct[i].K;
        st.mxfp8_bytes += wb + (wb >> 5u);
        st.w4_bytes    += (wb >> 1u) + (wb >> 5u);
    }
    st.relocated_bytes += rel_bytes;
    st.tensors += n;
    st.arenas.push_back(arena.release());  // owned by the state from here on (freed by turbo_release)
    return true;
}

}  // namespace

bool turbo_convert_layers(std::vector<LoadedLayer>& layers, uint32_t num_layers, PackV6OwnedHandle* pack,
                          uint32_t rank, TurboBootState& state, cudaStream_t stream) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!turbo_claim(&state)) return false;
    std::vector<PackDenseSpan> spans;
    const bool release = (pack != nullptr) && pack_v6_dense_spans(pack, spans);
    if (pack && !release) {
        std::fprintf(stderr, "[turbo r%u] pack_v6 has no SEC_DENSE section; MXFP8 dense weights are kept\n", rank);
    }
    const uint32_t nl = std::min<uint32_t>(num_layers, uint32_t(layers.size()));
    std::vector<uint32_t> last_use;
    if (release && (!slab::validate_spans(spans, kTag, rank) ||
                    !slab::plan_retirement(layers, nl, spans, last_use, kTag))) {
        return false;
    }
    std::vector<uint8_t> live(spans.size(), 1u);
    BadFlag bad;
    if (cudaMalloc(&bad.d, sizeof(uint32_t)) != cudaSuccess) {
        bad.d = nullptr;
        std::fprintf(stderr, "[turbo r%u] cudaMalloc of the NaN flag failed\n", rank);
        return false;
    }
    for (uint32_t l = 0u; l < nl; l++) {
        if (!convert_one_layer(layers[l], release ? &spans : nullptr, bad.d, state, stream)) return false;
        if (!release) continue;
        for (size_t i = 0; i < spans.size(); i++) {
            if (last_use[i] <= l) live[i] = 0u;
        }
        uint64_t released = 0ull;
        const bool ok = pack_v6_release_dense_slabs(pack, spans, live, &released);
        state.released_bytes += released;
        if (!ok) {
            std::fprintf(stderr, "[turbo r%u] releasing SEC_DENSE slabs after L%02u failed\n", rank,
                         layers[l].layer_idx);
            return false;
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[turbo r%u] W4A8 dense decode weights ON (lossy, opt-in): %u tensors, MXFP8 %.2f GiB -> W4 %.2f GiB, "
                 "%.1f MiB relocated, %.2f GiB SEC_DENSE released, %.2f s\n",
                 rank, state.tensors, double(state.mxfp8_bytes) / 1073741824.0, double(state.w4_bytes) / 1073741824.0,
                 double(state.relocated_bytes) / 1048576.0, double(state.released_bytes) / 1073741824.0, sec);
    return true;
}

bool turbo_reserve_expansion_scratch(TurboBootState& state, const cudaStream_t* streams, uint32_t count) {
    // 96 MiB per stream covers the largest group prefill_v7 expands at once (77 MiB: the layer-0 gate + up pair).
    constexpr size_t kReserveBytes = 96ull << 20;
    for (uint32_t i = 0u; i < count; i++) {
        if (!turbo_reserve_scratch(&state, streams[i], kReserveBytes)) return false;
    }
    return true;
}

void turbo_release(TurboBootState& state) {
    turbo_unregister_all(&state);
    for (auto& a : state.arenas) a.free();
    state.arenas.clear();
}

}  // namespace kimi
