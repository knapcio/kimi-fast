// turbo_boot.cu — Opt-in `--turbo` boot conversion: MXFP8 dense decode weights -> W4 (MXFP4) / W6 (MXFP6) tiles
// on GPU, per the compile-time weight profile (see turbo_boot.h).
#include "turbo_boot.h"
#include "dense_slab_plan.h"
#include "kimi_pack_bridge.h"
#include "kimi_turbo.cuh"
#include "kimi_turbo_w6a8.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <type_traits>

// Compile-time --turbo weight profile: make EXTRA_CXXFLAGS=-DKIMI_TURBO_PROFILE=<0|1|2>.
#ifndef KIMI_TURBO_PROFILE
#define KIMI_TURBO_PROFILE 2
#endif
static_assert(KIMI_TURBO_PROFILE >= 0 && KIMI_TURBO_PROFILE <= 2,
              "KIMI_TURBO_PROFILE must be 0 (W4), 1 (W6) or 2 (HYBRID W4 qkvg + W6)");

// Compile-time --turbo Foveated-EDV MoE unique-expert cap: make EXTRA_CXXFLAGS=-DKIMI_TURBO_EDV_MAX_U=<0 | 31..255>
// (0 disables the filter). A nonzero cap must hold every pinned expert of a 16-row verify (row 0's 16 experts plus
// one pinned pick per draft row: 16 + 15 = 31), so the cap only ever ranks the optional picks.
#ifndef KIMI_TURBO_EDV_MAX_U
#define KIMI_TURBO_EDV_MAX_U 36
#endif
// Bound once, parenthesized, so an expression such as `1&255` is checked as a whole and a floating-point value
// (`31.5`) is rejected instead of being truncated. The range check stays in signed literals so a negative value
// cannot wrap into range through an unsigned comparison.
constexpr auto kRawTurboEdvMaxU = (KIMI_TURBO_EDV_MAX_U);
using RawTurboEdvMaxUType = std::remove_cv_t<decltype(kRawTurboEdvMaxU)>;
static_assert(std::is_integral<RawTurboEdvMaxUType>::value && !std::is_same<RawTurboEdvMaxUType, bool>::value,
              "KIMI_TURBO_EDV_MAX_U must be an integer constant");
static_assert(kimi::kTurboEdvMinU == 31u, "KIMI_TURBO_EDV_MAX_U range check assumes a 31-expert floor");
static_assert(kRawTurboEdvMaxU == 0 || (kRawTurboEdvMaxU >= 31 && kRawTurboEdvMaxU <= 255),
              "KIMI_TURBO_EDV_MAX_U must be 0 (off) or 31..255 unique experts per MoE layer");

// Compile-time --turbo Foveated-EDV draft-row gate renormalization: make EXTRA_CXXFLAGS=-DKIMI_TURBO_EDV_RENORM=0
// keeps each kept draft-row gate at its router value instead of rescaling the kept set to the original row sum.
#ifndef KIMI_TURBO_EDV_RENORM
#define KIMI_TURBO_EDV_RENORM 1
#endif
// Bound once, parenthesized, like KIMI_TURBO_EDV_MAX_U: `2|0` is checked as a whole (2, rejected), and `true` or a
// floating-point value (`0.0`) fails the type check instead of converting to 0 / 1.
constexpr auto kRawTurboEdvRenorm = (KIMI_TURBO_EDV_RENORM);
using RawTurboEdvRenormType = std::remove_cv_t<decltype(kRawTurboEdvRenorm)>;
static_assert(std::is_integral<RawTurboEdvRenormType>::value && !std::is_same<RawTurboEdvRenormType, bool>::value,
              "KIMI_TURBO_EDV_RENORM must be the integer constant 0 or 1");
static_assert(kRawTurboEdvRenorm == 0 || kRawTurboEdvRenorm == 1, "KIMI_TURBO_EDV_RENORM must be 0 or 1");

namespace kimi {

uint32_t turbo_profile() { return uint32_t(KIMI_TURBO_PROFILE); }

bool turbo_edv_renorm() { return kRawTurboEdvRenorm != 0; }

uint32_t turbo_edv_max_u() { return static_cast<uint32_t>(kRawTurboEdvMaxU); }

const char* turbo_profile_name(uint32_t profile) {
    return profile == kTurboProfileW4 ? "W4" : profile == kTurboProfileW6 ? "W6" : "HYBRID";
}

namespace {

// Turbo's conversion record: the slab::ConvTensor fields plus the per-tensor target format. The slab helpers are
// generic over the element type (they read only w, s, N, K), so arrays of this type are passed to them directly.
struct ConvTensor {
    uint8_t* w;
    uint8_t* s;
    uint32_t N;
    uint32_t K;
    TurboFmt fmt;
};

using slab::Reloc;
using slab::align256;

constexpr uint32_t kMaxConv = 8u;
constexpr const char* kTag = "turbo";

// Weight bytes of the tiles of an N x K tensor in format f (scales: N * K / 32 bytes for every format).
inline uint64_t tile_bytes(TurboFmt f, uint64_t wb) { return (f == TurboFmt::kW6) ? (wb >> 2u) * 3u : (wb >> 1u); }

// Profile 0 = all W4, 1 = all W6, 2 = W4 for the KDA w_qkvg (largest decode win) and W6 for everything else.
TurboFmt profile_fmt(bool is_qkvg) {
    const uint32_t p = turbo_profile();
    if (p == kTurboProfileW4) return TurboFmt::kW4;
    if (p == kTurboProfileW6) return TurboFmt::kW6;
    return is_qkvg ? TurboFmt::kW4 : TurboFmt::kW6;
}

uint32_t collect_conv(const LoadedLayer& L, ConvTensor* out) {
    uint32_t n = 0u;
    const TurboFmt rest = profile_fmt(false);
    auto add = [&](uint8_t* w, uint8_t* s, uint32_t N, uint32_t K, TurboFmt f) {
        if (w && s && N > 0u && n < kMaxConv) out[n++] = {w, s, N, K, f};
    };
    if (!L.is_mla) {
        add(L.w_qkvg, L.s_qkvg, 8192u, KIMI_HIDDEN, profile_fmt(true));
    } else {
        add(L.w_qa,     L.s_qa,     1536u, KIMI_HIDDEN, rest);
        add(L.w_qb,     L.s_qb,     3072u, 1536u,       rest);
        add(L.w_kva,    L.s_kva,    576u,  KIMI_HIDDEN, rest);
        add(L.w_g,      L.s_g,      2048u, KIMI_HIDDEN, rest);
        add(L.w_idx_wq, L.s_idx_wq, 4096u, 1536u,       rest);
    }
    add(L.w_o, L.s_o, KIMI_HIDDEN, 2048u, rest);
    if (L.is_dense_ffn) {
        add(L.w_dense_gate, L.s_dense_gate, 5632u, KIMI_HIDDEN, rest);
        add(L.w_dense_up,   L.s_dense_up,   5632u, KIMI_HIDDEN, rest);
        add(L.w_dense_down, L.s_dense_down, KIMI_HIDDEN, 5632u, rest);
    } else {
        add(L.w_down_proj, L.s_down_proj, L.down_count, KIMI_HIDDEN,        rest);
        add(L.w_up_proj,   L.s_up_proj,   L.up_count,   KIMI_ROUTED_HIDDEN, rest);
    }
    return n;
}

// cudaMalloc arena owned until it is handed to the boot state (freed by turbo_release).
struct DevArena {
    uint8_t* p = nullptr;
    size_t   bytes = 0u;
    DevArena() = default;
    DevArena(const DevArena&) = delete;
    DevArena& operator=(const DevArena&) = delete;
    ~DevArena() { if (p) cudaFree(p); }
    bool alloc(size_t n) {
        if (cudaMalloc(&p, n) != cudaSuccess) {
            p = nullptr;
            cudaGetLastError();  // the caller reports the failure; keep later launch checks clean
            return false;
        }
        bytes = n;
        return true;
    }
    void* release() { void* r = p; p = nullptr; return r; }
};

// Device flag raised by the quantizer for NaN weights or reserved scales.
struct BadFlag {
    uint32_t* d = nullptr;
    BadFlag() = default;
    BadFlag(const BadFlag&) = delete;
    BadFlag& operator=(const BadFlag&) = delete;
    ~BadFlag() { if (d) cudaFree(d); }
};

bool launch_quant(const ConvTensor& t, uint8_t* tiles, uint8_t* scales, uint32_t* d_bad, cudaStream_t stream) {
    return (t.fmt == TurboFmt::kW6) ? launch_turbo_quant_l1_to_w6(t.w, t.s, tiles, scales, t.N, t.K, stream, d_bad)
                                    : launch_turbo_quant_l1_to_w4(t.w, t.s, tiles, scales, t.N, t.K, stream, d_bad);
}

// Enqueues quantization + relocation copies for one layer, then drains `stream` unconditionally: once anything
// was enqueued, the arena must not be freed while GPU writes to it may still be queued.
bool run_layer_kernels(const LoadedLayer& L, const ConvTensor* ct, uint32_t n, const uint64_t* w_off,
                       const uint64_t* s_off, const std::vector<Reloc>& rel, uint8_t* base, uint32_t* d_bad,
                       cudaStream_t stream) {
    bool ok = cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), stream) == cudaSuccess;
    for (uint32_t i = 0u; i < n && ok; i++) {
        ok = launch_quant(ct[i], base + w_off[i], base + s_off[i], d_bad, stream);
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
                     "refusing to quantize them to finite W4/W6 weights\n", L.layer_idx);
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
    uint64_t w_off[kMaxConv], s_off[kMaxConv];
    for (uint32_t i = 0u; i < n; i++) {
        const uint64_t wb = uint64_t(ct[i].N) * ct[i].K;
        w_off[i] = total; total += align256(tile_bytes(ct[i].fmt, wb));
        s_off[i] = total; total += align256(wb >> 5u);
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

    st.dev_arenas.reserve(st.dev_arenas.size() + 1u);  // the hand-off below cannot throw once the arena exists
    DevArena arena;
    if (!arena.alloc(total)) {
        std::fprintf(stderr, "[turbo] L%02u: arena cudaMalloc of %llu B failed\n", L.layer_idx,
                     (unsigned long long)total);
        return false;
    }
    uint8_t* base = arena.p;
    if (!run_layer_kernels(L, ct, n, w_off, s_off, rel, base, d_bad, stream)) return false;
    for (uint32_t i = 0u; i < n; i++) {
        if (!turbo_register(&st, ct[i].w, ct[i].s, base + w_off[i], base + s_off[i], ct[i].N, ct[i].K, ct[i].fmt)) {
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
        const bool w6 = ct[i].fmt == TurboFmt::kW6;
        st.mxfp8_bytes += wb + (wb >> 5u);
        (w6 ? st.w6_bytes : st.w4_bytes) += tile_bytes(ct[i].fmt, wb) + (wb >> 5u);
        (w6 ? st.w6_tensors : st.w4_tensors)++;
    }
    st.relocated_bytes += rel_bytes;
    st.tensors += n;
    st.arena_bytes += arena.bytes;
    st.dev_arenas.push_back(arena.release());  // owned by the state from here on (freed by turbo_release)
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
                 "[turbo r%u] profile %u (%s) dense decode weights ON (lossy, opt-in): %u tensors (W4A8 %u, W6A8 %u), "
                 "MXFP8 %.2f GiB -> W4 %.2f GiB + W6 %.2f GiB, %.1f MiB relocated, %.2f GiB cudaMalloc arenas, "
                 "%.2f GiB SEC_DENSE released, %.2f s\n",
                 rank, turbo_profile(), turbo_profile_name(turbo_profile()), state.tensors, state.w4_tensors,
                 state.w6_tensors, double(state.mxfp8_bytes) / 1073741824.0, double(state.w4_bytes) / 1073741824.0,
                 double(state.w6_bytes) / 1073741824.0, double(state.relocated_bytes) / 1048576.0,
                 double(state.arena_bytes) / 1073741824.0, double(state.released_bytes) / 1073741824.0, sec);
    return true;
}

bool turbo_convert_lm_head(uint8_t* w, uint8_t* s, uint32_t rows, uint32_t rank, TurboBootState& state,
                           cudaStream_t stream) {
    if (turbo_profile() == kTurboProfileW4) return true;  // v1.2.0: lm_head stays MXFP8
    if (!w || !s || rows == 0u || (rows & 7u) != 0u) {
        std::fprintf(stderr, "[turbo r%u] lm_head (%u rows) cannot be converted to W6\n", rank, rows);
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const ConvTensor ct{w, s, rows, KIMI_HIDDEN, TurboFmt::kW6};
    const uint64_t wb = uint64_t(rows) * KIMI_HIDDEN;
    const uint64_t s_off = align256(tile_bytes(ct.fmt, wb));
    state.dev_arenas.reserve(state.dev_arenas.size() + 1u);  // the hand-off below cannot throw once the arena exists
    DevArena arena;
    BadFlag bad;
    if (!arena.alloc(s_off + align256(wb >> 5u)) || cudaMalloc(&bad.d, sizeof(uint32_t)) != cudaSuccess) {
        bad.d = nullptr;
        std::fprintf(stderr, "[turbo r%u] lm_head W6 arena / flag allocation failed\n", rank);
        return false;
    }
    uint8_t* base = arena.p;
    bool ok = cudaMemsetAsync(bad.d, 0, sizeof(uint32_t), stream) == cudaSuccess &&
              launch_quant(ct, base, base + s_off, bad.d, stream);
    const cudaError_t launch_err = ok ? cudaSuccess : cudaGetLastError();
    const cudaError_t sync_err = cudaStreamSynchronize(stream);  // always: the arena must outlive queued writes
    uint32_t nan = 0u;
    ok = ok && sync_err == cudaSuccess && cudaMemcpy(&nan, bad.d, sizeof(nan), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!ok || nan != 0u) {
        std::fprintf(stderr, "[turbo r%u] lm_head W6 conversion failed (launch: %s, sync: %s, NaN/reserved scales: %u)\n",
                     rank, cudaGetErrorString(launch_err), cudaGetErrorString(sync_err), nan);
        return false;
    }
    if (!turbo_register(&state, w, s, base, base + s_off, rows, KIMI_HIDDEN, TurboFmt::kW6)) {
        std::fprintf(stderr, "[turbo r%u] registering the W6 lm_head failed\n", rank);
        return false;
    }
    state.lm_head_bytes = tile_bytes(ct.fmt, wb) + (wb >> 5u);
    state.w6_bytes += state.lm_head_bytes;
    state.w6_tensors++;
    state.tensors++;
    state.arena_bytes += arena.bytes;
    state.dev_arenas.push_back(arena.release());  // owned by the state from here on (freed by turbo_release)
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[turbo r%u] lm_head [%u x %u] -> W6A8 (%.1f MiB, MXFP8 copy kept for DSpark), %.1f ms\n",
                 rank, rows, KIMI_HIDDEN, double(state.lm_head_bytes) / 1048576.0, ms);
    return true;
}

bool turbo_reserve_expansion_scratch(TurboBootState& state, const cudaStream_t* streams, uint32_t count) {
    // 96 MiB per stream covers the largest group prefill_v7 expands at once (77 MiB: the layer-0 gate + up pair)
    // and the largest single W6 tensor the MXFP8 prefill GEMM expands (39 MiB: dense gate / up / down).
    constexpr size_t kReserveBytes = 96ull << 20;
    for (uint32_t i = 0u; i < count; i++) {
        if (!turbo_reserve_scratch(&state, streams[i], kReserveBytes)) return false;
    }
    return true;
}

void turbo_release(TurboBootState& state) {
    turbo_unregister_all(&state);
    if (!state.dev_arenas.empty()) cudaDeviceSynchronize();  // queued W4/W6 GEMVs may still read the tiles
    for (void* p : state.dev_arenas) cudaFree(p);
    state.dev_arenas.clear();
    state.arena_bytes = 0ull;
}

}  // namespace kimi
