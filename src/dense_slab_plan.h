// dense_slab_plan.h — Shared bookkeeping for boot passes that replace pack_v6 SEC_DENSE weights and release the
// MXFP8 slabs (opt-in --turbo W4 conversion, default-mode lossless Z2B compression).
//
// A pass picks "converted" tensors per layer (their MXFP8 pointers stay as registry keys and are never
// dereferenced again), relocates every other SEC_DENSE tensor the layer still references into its own arena,
// and releases each VMM slab once no live tensor remains in it (pack_v6_release_dense_slabs).
#pragma once

#include <stdint.h>

#include <algorithm>
#include <cstdio>
#include <type_traits>
#include <vector>

#include "kimi_loader.h"
#include "kimi_pack_bridge.h"

namespace kimi {
namespace slab {

struct ConvTensor {
    uint8_t* w;
    uint8_t* s;
    uint32_t N;
    uint32_t K;
};

struct Reloc {
    uintptr_t src;
    uint64_t  bytes;
    uint64_t  dst_off;  // offset inside the destination arena
};

constexpr uint32_t kNeverRetire = 0xFFFFFFFFu;

inline uint64_t align256(uint64_t v) { return (v + 255ull) & ~uint64_t(255); }

// Visits every pointer member of LoadedLayer as an lvalue of its declared type (no access through void** or
// raw words). A new LoadedLayer member changes its size and trips the static_assert below, so the list cannot
// silently fall behind the struct.
template <class Layer, class F>
void for_each_layer_ptr(Layer& L, F&& f) {
    f(L.attn_res_norm); f(L.attn_res_proj); f(L.input_ln); f(L.mlp_res_norm); f(L.mlp_res_proj); f(L.post_attn_ln);
    f(L.w_qkvg); f(L.s_qkvg); f(L.w_fa); f(L.s_fa); f(L.w_fb); f(L.s_fb); f(L.w_b); f(L.s_b); f(L.w_o); f(L.s_o);
    f(L.conv_q); f(L.conv_k); f(L.conv_v); f(L.dt_bias); f(L.a_log); f(L.o_norm);
    f(L.w_qa); f(L.s_qa); f(L.q_norm); f(L.w_qb); f(L.s_qb); f(L.w_kva); f(L.s_kva); f(L.kv_norm);
    f(L.w_kvb); f(L.s_kvb); f(L.kv_b_bf16); f(L.wuv_packed); f(L.w_g); f(L.s_g);
    f(L.w_idx_wq); f(L.s_idx_wq); f(L.w_idx_wk); f(L.s_idx_wk); f(L.w_idx_w); f(L.s_idx_w);
    f(L.idx_knorm_w); f(L.idx_knorm_b);
    f(L.w_dense_gate); f(L.s_dense_gate); f(L.w_dense_up); f(L.s_dense_up); f(L.w_dense_down); f(L.s_dense_down);
    f(L.w_router); f(L.router_bias); f(L.w_down_proj); f(L.s_down_proj); f(L.w_up_proj); f(L.s_up_proj);
    f(L.routed_norm); f(L.moe_tp6_buf.ptr); f(L.shared_k2_buf.ptr);
    f(L.shared_gate_k2); f(L.shared_up_k2); f(L.shared_down_k2); f(L.shared_scales); f(L.dense_buf.ptr);
}
// 61 direct pointers + 3 HostNumaBuf (40 B) + 8 x u32 + 3 x size_t + the 8-byte header on LP64 targets, plus the
// MoeLayout moe_layout tag (u32, padded to 8 B; not a pointer).
static_assert(sizeof(void*) != 8u || sizeof(LoadedLayer) == 680u,
              "LoadedLayer changed: add any new pointer member to for_each_layer_ptr, then update the size");

template <class P>
inline uintptr_t addr_of(P p) {
    static_assert(std::is_pointer<P>::value, "for_each_layer_ptr visits pointer members only");
    return reinterpret_cast<uintptr_t>(p);
}

// The helpers below that take tensor records accept any type with ConvTensor's w, s, N, K members (the --turbo
// pass adds a per-tensor format), so callers pass their own arrays without copying.
template <class Conv>
inline bool is_conv_key(uintptr_t v, const Conv* ct, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) {
        if (v == reinterpret_cast<uintptr_t>(ct[i].w) || v == reinterpret_cast<uintptr_t>(ct[i].s)) return true;
    }
    return false;
}

// Index of the span containing address v, or -1 (spans are sorted and validated non-overlapping).
inline long span_index(const std::vector<PackDenseSpan>& spans, uintptr_t v) {
    auto it = std::upper_bound(spans.begin(), spans.end(), v,
                               [](uintptr_t x, const PackDenseSpan& s) { return x < s.ptr; });
    if (it == spans.begin()) return -1;
    --it;
    return (v < it->ptr + it->bytes) ? long(it - spans.begin()) : -1;
}

// The slab-liveness search in pack_v6_release_dense_slabs needs sorted, non-empty, non-overlapping spans.
inline bool validate_spans(const std::vector<PackDenseSpan>& spans, const char* tag, uint32_t rank) {
    for (size_t i = 0; i < spans.size(); i++) {
        const PackDenseSpan& s = spans[i];
        const bool bad = s.ptr == 0u || s.bytes == 0u || s.ptr + s.bytes < s.ptr ||
                         (i + 1u < spans.size() && s.ptr + s.bytes > spans[i + 1u].ptr);
        if (bad) {
            std::fprintf(stderr, "[%s r%u] pack tensor %zu [%p, +%llu) is empty or overlaps the next one; "
                         "refusing to convert\n", tag, rank, i, reinterpret_cast<void*>(s.ptr),
                         (unsigned long long)s.bytes);
            return false;
        }
    }
    return true;
}

// Retirement position of every span: the last layer (loop position) that references it, or that it belongs to.
// Spans referenced by no converted layer and labeled with no converted layer are never retired.
inline bool plan_retirement(const std::vector<LoadedLayer>& layers, uint32_t nl,
                            const std::vector<PackDenseSpan>& spans, std::vector<uint32_t>& last_use,
                            const char* tag) {
    last_use.assign(spans.size(), kNeverRetire);
    if (spans.empty()) return true;
    const uintptr_t lo = spans.front().ptr, hi = spans.back().ptr + spans.back().bytes;
    for (uint32_t l = 0u; l < nl; l++) {
        for (size_t i = 0; i < spans.size(); i++) {
            if (spans[i].layer == layers[l].layer_idx) last_use[i] = l;  // l only grows
        }
        bool ok = true;
        for_each_layer_ptr(layers[l], [&](auto& f) {
            const uintptr_t v = addr_of(f);
            if (v < lo || v >= hi) return;
            const long si = span_index(spans, v);
            if (si < 0) { ok = false; return; }
            last_use[si] = l;
        });
        if (!ok) {
            std::fprintf(stderr, "[%s] L%02u: a pointer inside SEC_DENSE matches no pack tensor\n", tag,
                         layers[l].layer_idx);
            return false;
        }
    }
    return true;
}

// True when (w, s) is exactly one pack tensor pair of N x K E4M3 bytes and N x K / 32 UE8M0 scales.
template <class Conv>
inline bool is_exact_pack_tensor(const std::vector<PackDenseSpan>& spans, const Conv& c) {
    const long iw = span_index(spans, reinterpret_cast<uintptr_t>(c.w));
    const long is = span_index(spans, reinterpret_cast<uintptr_t>(c.s));
    const uint64_t wb = uint64_t(c.N) * c.K;
    return iw >= 0 && is >= 0 && spans[iw].ptr == reinterpret_cast<uintptr_t>(c.w) && spans[iw].bytes == wb &&
           spans[is].ptr == reinterpret_cast<uintptr_t>(c.s) && spans[is].bytes == (wb >> 5u);
}

// Checks that every converted tensor is exactly one pack tensor of the expected size and collects the other
// SEC_DENSE tensors that layer L still references (relocated into its arena before the slab is released).
template <class Conv>
inline bool plan_relocations(const LoadedLayer& L, const std::vector<PackDenseSpan>& spans, const Conv* ct, uint32_t n,
                             std::vector<long>& rel_idx, const char* tag) {
    rel_idx.clear();
    for (uint32_t i = 0u; i < n; i++) {
        if (!is_exact_pack_tensor(spans, ct[i])) {
            std::fprintf(stderr, "[%s] L%02u: converted tensor %u (N=%u K=%u) does not match its pack tensor\n",
                         tag, L.layer_idx, i, ct[i].N, ct[i].K);
            return false;
        }
    }
    if (spans.empty()) return true;
    const uintptr_t lo = spans.front().ptr, hi = spans.back().ptr + spans.back().bytes;
    bool ok = true;
    for_each_layer_ptr(L, [&](auto& f) {
        const uintptr_t v = addr_of(f);
        if (!ok || v < lo || v >= hi || is_conv_key(v, ct, n)) return;
        const long si = span_index(spans, v);
        if (si < 0) { ok = false; return; }
        if (std::find(rel_idx.begin(), rel_idx.end(), si) == rel_idx.end()) rel_idx.push_back(si);
    });
    if (!ok) std::fprintf(stderr, "[%s] L%02u: a pointer inside SEC_DENSE matches no pack tensor\n", tag, L.layer_idx);
    return ok;
}

// Rewrites every LoadedLayer pointer that falls inside a relocated span to its copy at base + dst_off.
inline void apply_relocations(LoadedLayer& L, const std::vector<Reloc>& rel, const uint8_t* base) {
    for_each_layer_ptr(L, [&](auto& f) {
        using P = std::remove_reference_t<decltype(f)>;
        const uintptr_t v = addr_of(f);
        for (const Reloc& r : rel) {
            if (v >= r.src && v < r.src + r.bytes) {
                f = reinterpret_cast<P>(reinterpret_cast<uintptr_t>(base) + r.dst_off + (v - r.src));
                break;
            }
        }
    });
}

// After relocation no pointer member may still point into SEC_DENSE, except the converted tensors' keys
// (resolved by the registry, never dereferenced).
template <class Conv>
inline bool verify_no_stale(const LoadedLayer& L, uintptr_t lo, uintptr_t hi, const Conv* ct, uint32_t n,
                            const char* tag) {
    bool ok = true;
    for_each_layer_ptr(L, [&](auto& f) {
        const uintptr_t v = addr_of(f);
        if (v >= lo && v < hi && !is_conv_key(v, ct, n)) ok = false;
    });
    if (!ok) std::fprintf(stderr, "[%s] L%02u: a LoadedLayer pointer still points into SEC_DENSE\n", tag, L.layer_idx);
    return ok;
}

// Owns a HostNumaBuf arena until it is handed to a boot state.
struct ArenaGuard {
    HostNumaBuf buf{};
    ArenaGuard() = default;
    ArenaGuard(const ArenaGuard&) = delete;
    ArenaGuard& operator=(const ArenaGuard&) = delete;
    ~ArenaGuard() { if (buf.ptr) buf.free(); }
    HostNumaBuf release() { HostNumaBuf b = buf; buf = HostNumaBuf{}; return b; }
};

}  // namespace slab
}  // namespace kimi
