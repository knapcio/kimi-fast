// turbo_boot.cu — Opt-in `--turbo` boot conversion: MXFP8 dense decode weights -> W4 (MXFP4) tiles on GPU.
#include "turbo_boot.h"
#include "kimi_pack_bridge.h"
#include "kimi_turbo.cuh"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>

namespace kimi {

namespace {

struct ConvTensor {
    uint8_t* w;
    uint8_t* s;
    uint32_t N;
    uint32_t K;
};

struct Reloc {
    uintptr_t src;
    uint64_t  bytes;
    uint64_t  dst_off;
};

constexpr uint32_t kMaxConv = 8u;

inline uint64_t align256(uint64_t v) { return (v + 255ull) & ~uint64_t(255); }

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

// Every pointer member of LoadedLayer (verify_no_stale() catches any member missing from this list).
std::vector<void**> layer_ptr_fields(LoadedLayer& L) {
#define KP(f) reinterpret_cast<void**>(&L.f)
    return {
        KP(attn_res_norm), KP(attn_res_proj), KP(input_ln), KP(mlp_res_norm), KP(mlp_res_proj), KP(post_attn_ln),
        KP(w_qkvg), KP(s_qkvg), KP(w_fa), KP(s_fa), KP(w_fb), KP(s_fb), KP(w_b), KP(s_b), KP(w_o), KP(s_o),
        KP(conv_q), KP(conv_k), KP(conv_v), KP(dt_bias), KP(a_log), KP(o_norm),
        KP(w_qa), KP(s_qa), KP(q_norm), KP(w_qb), KP(s_qb), KP(w_kva), KP(s_kva), KP(kv_norm),
        KP(w_kvb), KP(s_kvb), KP(kv_b_bf16), KP(wuv_packed), KP(w_g), KP(s_g),
        KP(w_idx_wq), KP(s_idx_wq), KP(w_idx_wk), KP(s_idx_wk), KP(w_idx_w), KP(s_idx_w),
        KP(idx_knorm_w), KP(idx_knorm_b),
        KP(w_dense_gate), KP(s_dense_gate), KP(w_dense_up), KP(s_dense_up), KP(w_dense_down), KP(s_dense_down),
        KP(w_router), KP(router_bias), KP(w_down_proj), KP(s_down_proj), KP(w_up_proj), KP(s_up_proj),
        KP(routed_norm), KP(moe_tp6_buf.ptr), KP(shared_k2_buf.ptr),
        KP(shared_gate_k2), KP(shared_up_k2), KP(shared_down_k2), KP(shared_scales), KP(dense_buf.ptr),
    };
#undef KP
}

bool is_conv_key(uintptr_t v, const ConvTensor* ct, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) {
        if (v == reinterpret_cast<uintptr_t>(ct[i].w) || v == reinterpret_cast<uintptr_t>(ct[i].s)) return true;
    }
    return false;
}

// Index of the span containing address v, or -1.
long span_index(const std::vector<PackDenseSpan>& spans, uintptr_t v) {
    auto it = std::upper_bound(spans.begin(), spans.end(), v,
                               [](uintptr_t x, const PackDenseSpan& s) { return x < s.ptr; });
    if (it == spans.begin()) return -1;
    --it;
    return (v < it->ptr + it->bytes) ? long(it - spans.begin()) : -1;
}

// Safety net over the raw struct: no word may still point into the released SEC_DENSE range,
// except the converted tensors' keys (resolved by the registry, never dereferenced).
bool verify_no_stale(const LoadedLayer& L, uintptr_t lo, uintptr_t hi, const ConvTensor* ct, uint32_t n) {
    static_assert(sizeof(LoadedLayer) % sizeof(uintptr_t) == 0, "LoadedLayer word scan");
    const size_t skip[3] = {
        offsetof(LoadedLayer, moe_tp6_buf) + offsetof(HostNumaBuf, vmm_handle),
        offsetof(LoadedLayer, shared_k2_buf) + offsetof(HostNumaBuf, vmm_handle),
        offsetof(LoadedLayer, dense_buf) + offsetof(HostNumaBuf, vmm_handle),
    };
    const auto* words = reinterpret_cast<const uintptr_t*>(&L);
    for (size_t i = 0; i < sizeof(LoadedLayer) / sizeof(uintptr_t); i++) {
        const size_t off = i * sizeof(uintptr_t);
        if (off == skip[0] || off == skip[1] || off == skip[2]) continue;
        const uintptr_t v = words[i];
        if (v >= lo && v < hi && !is_conv_key(v, ct, n)) {
            std::fprintf(stderr, "[turbo] L%02u: LoadedLayer word at +%zu still points into SEC_DENSE\n",
                         L.layer_idx, off);
            return false;
        }
    }
    return true;
}

// Finds the SEC_DENSE tensors that layer L still references (other than converted keys) and checks that
// every converted tensor is exactly one pack tensor of the expected size.
bool plan_relocations(LoadedLayer& L, const std::vector<PackDenseSpan>& spans, const ConvTensor* ct,
                      uint32_t n, std::vector<long>& rel_idx) {
    rel_idx.clear();
    for (uint32_t i = 0u; i < n; i++) {
        const long iw = span_index(spans, reinterpret_cast<uintptr_t>(ct[i].w));
        const long is = span_index(spans, reinterpret_cast<uintptr_t>(ct[i].s));
        const uint64_t wb = uint64_t(ct[i].N) * ct[i].K;
        if (iw < 0 || is < 0 || spans[iw].ptr != reinterpret_cast<uintptr_t>(ct[i].w) || spans[iw].bytes != wb ||
            spans[is].ptr != reinterpret_cast<uintptr_t>(ct[i].s) || spans[is].bytes != (wb >> 5u)) {
            std::fprintf(stderr, "[turbo] L%02u: converted tensor %u (N=%u K=%u) does not match its pack tensor\n",
                         L.layer_idx, i, ct[i].N, ct[i].K);
            return false;
        }
    }
    if (spans.empty()) return true;
    const uintptr_t lo = spans.front().ptr;
    const uintptr_t hi = spans.back().ptr + spans.back().bytes;
    for (void** f : layer_ptr_fields(L)) {
        const uintptr_t v = reinterpret_cast<uintptr_t>(*f);
        if (v < lo || v >= hi || is_conv_key(v, ct, n)) continue;
        const long si = span_index(spans, v);
        if (si < 0) {
            std::fprintf(stderr, "[turbo] L%02u: pointer %p inside SEC_DENSE matches no tensor\n",
                         L.layer_idx, reinterpret_cast<void*>(v));
            return false;
        }
        if (std::find(rel_idx.begin(), rel_idx.end(), si) == rel_idx.end()) rel_idx.push_back(si);
    }
    return true;
}

bool convert_one_layer(LoadedLayer& L, const std::vector<PackDenseSpan>* spans, TurboBootState& st,
                       cudaStream_t stream) {
    ConvTensor ct[kMaxConv];
    const uint32_t n = collect_conv(L, ct);
    std::vector<long> rel_idx;
    if (spans && !plan_relocations(L, *spans, ct, n, rel_idx)) return false;

    uint64_t total = 0ull;
    uint64_t w4_off[kMaxConv], s4_off[kMaxConv];
    for (uint32_t i = 0u; i < n; i++) {
        const uint64_t wb = uint64_t(ct[i].N) * ct[i].K;
        w4_off[i] = total; total += align256(wb >> 1u);
        s4_off[i] = total; total += align256(wb >> 5u);
        st.mxfp8_bytes += wb + (wb >> 5u);
        st.w4_bytes    += (wb >> 1u) + (wb >> 5u);
    }
    std::vector<Reloc> rel;
    for (long si : rel_idx) {
        rel.push_back({(*spans)[si].ptr, (*spans)[si].bytes, total});
        total += align256((*spans)[si].bytes);
        st.relocated_bytes += (*spans)[si].bytes;
    }
    if (n == 0u && rel.empty()) return true;

    HostNumaBuf arena{};
    if (!arena.alloc(total)) {
        std::fprintf(stderr, "[turbo] L%02u: arena alloc of %llu B failed\n", L.layer_idx, (unsigned long long)total);
        return false;
    }
    auto* base = static_cast<uint8_t*>(arena.ptr);
    bool ok = true;
    for (uint32_t i = 0u; i < n && ok; i++) {
        ok = launch_turbo_quant_l1_to_w4(ct[i].w, ct[i].s, base + w4_off[i], base + s4_off[i],
                                         ct[i].N, ct[i].K, stream);
    }
    for (const Reloc& r : rel) {
        ok = ok && cudaMemcpyAsync(base + r.dst_off, reinterpret_cast<const void*>(r.src), r.bytes,
                                   cudaMemcpyDefault, stream) == cudaSuccess;
    }
    ok = ok && cudaStreamSynchronize(stream) == cudaSuccess;
    for (uint32_t i = 0u; i < n && ok; i++) {
        ok = turbo_register(ct[i].w, ct[i].s, base + w4_off[i], base + s4_off[i], ct[i].N, ct[i].K);
    }
    if (!ok) {
        std::fprintf(stderr, "[turbo] L%02u: conversion failed (%s)\n", L.layer_idx,
                     cudaGetErrorString(cudaGetLastError()));
        arena.free();
        return false;
    }
    for (void** f : layer_ptr_fields(L)) {
        const uintptr_t v = reinterpret_cast<uintptr_t>(*f);
        for (const Reloc& r : rel) {
            if (v >= r.src && v < r.src + r.bytes) {
                *f = base + r.dst_off + (v - r.src);
                break;
            }
        }
    }
    st.tensors += n;
    st.arenas.push_back(arena);  // owned by the state from here on (freed by turbo_release)
    return !(spans && !spans->empty() &&
             !verify_no_stale(L, spans->front().ptr, spans->back().ptr + spans->back().bytes, ct, n));
}

}  // namespace

bool turbo_convert_layers(std::vector<LoadedLayer>& layers, uint32_t num_layers, PackV6OwnedHandle* pack,
                          uint32_t rank, TurboBootState& state, cudaStream_t stream) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<PackDenseSpan> spans;
    const bool release = (pack != nullptr) && pack_v6_dense_spans(pack, spans);
    if (pack && !release) {
        std::fprintf(stderr, "[turbo r%u] pack_v6 has no SEC_DENSE section; MXFP8 dense weights are kept\n", rank);
    }
    std::vector<uint8_t> live(spans.size(), 1u);
    const uint32_t nl = std::min<uint32_t>(num_layers, uint32_t(layers.size()));
    for (uint32_t l = 0u; l < nl; l++) {
        if (!convert_one_layer(layers[l], release ? &spans : nullptr, state, stream)) return false;
        if (release) {
            for (size_t i = 0; i < spans.size(); i++) {
                if (spans[i].layer == layers[l].layer_idx) live[i] = 0u;
            }
            state.released_bytes += pack_v6_release_dense_slabs(pack, spans, live);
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

void turbo_release(TurboBootState& state) {
    turbo_clear_registry();
    for (auto& a : state.arenas) a.free();
    state.arenas.clear();
}

}  // namespace kimi
