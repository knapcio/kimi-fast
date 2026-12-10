// bench/test_kda_ares_parity.cu — Wave K-2a bit-exact parity + graph timing.
//   1. 48-CTA Tree-DFS KDA with fused o_norm (KdaTreeImpl::Dfs48 / Dfs48Replay) against the
//      pre-K-2a 64-CTA per-path kernel + separate o_norm launch (KdaTreeImpl::Paths64).
//   2. 7-CTA cluster AttnRes (AttnResImpl::Auto) against the 448-thread kernel (Legacy). Auto
//      selects the cluster only for <= 6 launched rows (42 CTAs, one wave on 48 SMs).
//   3. Tree-DFS schedule forms (KIMI_KDA_LINEAR_FAST): the chain op list against the scheduler's
//      on every topology, and the whole kernel with either form on every topology; then graph timing
//      of both forms (median of 11 replays after 3 warm-ups) on chains and one branched tree.
// Every comparison is byte-for-byte (0 ULP). Needs one GPU; no model weights.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "kimi_kernels.cuh"
#include "kimi_kda_tree.cuh"
#include "../src/short_suffix.h"
#if KIMI_SHORT_SUFFIX_DECODE_PASS && defined(KIMI_HAS_PREFILL_V7)
#include "kda_wy_v7.cuh"
#include <algorithm>
#include <cmath>
#endif

using namespace kimi;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

constexpr uint32_t W = KIMI_KDA_OUT_TP6;   // 2048
constexpr uint32_t R = KIMI_MAX_DECODE_M;  // 16
constexpr uint32_t LOG_CMP = 385u;         // k, v, dec, rate (pad words are never written)

struct Rng {
    uint64_t s;
    uint32_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return uint32_t((z ^ (z >> 31)) >> 32);
    }
    float uni(float lo, float hi) { return lo + (hi - lo) * float(next() >> 8) * (1.0f / 16777216.0f); }
};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

template <typename T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    void alloc(size_t count) { n = count; CK(cudaMalloc(&p, n * sizeof(T))); }
    void up(const std::vector<T>& h, cudaStream_t st) {
        CK(cudaMemcpyAsync(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));  // caller releases the host vector after upload
    }
    void poison(cudaStream_t st) { CK(cudaMemsetAsync(p, 0xFF, n * sizeof(T), st)); }
    std::vector<T> down(size_t count) const {
        std::vector<T> h(count);
        CK(cudaMemcpy(h.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
#if KIMI_SHORT_SUFFIX_DECODE_PASS && defined(KIMI_HAS_PREFILL_V7)
    bool borrowed = false;
    void relocate(void* dst, cudaStream_t st) {
        CK(cudaMemcpyAsync(dst, p, n * sizeof(T), cudaMemcpyDeviceToDevice, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(p));
        p = static_cast<T*>(dst);
        borrowed = true;
    }
    ~Dev() { if (p && !borrowed) cudaFree(p); }
#else
    ~Dev() { if (p) cudaFree(p); }
#endif
};

template <typename T>
void fill_bf16(Dev<T>& d, size_t n, Rng& rng, float lo, float hi, cudaStream_t st) {
    std::vector<uint16_t> h(n);
    for (auto& x : h) x = f2bf(rng.uni(lo, hi));
    d.alloc(n);
    d.up(h, st);
}

void fill_f32(Dev<float>& d, size_t n, Rng& rng, float lo, float hi, cudaStream_t st) {
    std::vector<float> h(n);
    for (auto& x : h) x = rng.uni(lo, hi);
    d.alloc(n);
    d.up(h, st);
}

const __nv_bfloat16* bf(const uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); }
__nv_bfloat16* bf(uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); }

// ------------------------------------------------------------------------------------------
// KDA
// ------------------------------------------------------------------------------------------
struct KdaInputs {
    Dev<uint16_t> qkvg, fb, b, conv_q, conv_k, conv_v, o_norm, hist;
    Dev<float> dt_bias, a_log, state;
    void init(uint64_t seed, cudaStream_t st) {
        Rng rng{seed};
        fill_bf16(qkvg, 4ull * R * W, rng, -2.0f, 2.0f, st);
        fill_bf16(fb, size_t(R) * W, rng, -3.0f, 3.0f, st);
        fill_bf16(b, size_t(R) * KIMI_HEADS_TP6, rng, -3.0f, 3.0f, st);
        fill_bf16(conv_q, size_t(W) * 4u, rng, -0.6f, 0.6f, st);
        fill_bf16(conv_k, size_t(W) * 4u, rng, -0.6f, 0.6f, st);
        fill_bf16(conv_v, size_t(W) * 4u, rng, -0.6f, 0.6f, st);
        fill_bf16(o_norm, KIMI_HEAD_DIM, rng, 0.5f, 1.5f, st);
        fill_bf16(hist, 9ull * W, rng, -2.0f, 2.0f, st);
        fill_f32(dt_bias, W, rng, -0.5f, 0.5f, st);
        fill_f32(a_log, KIMI_HEADS_TP6, rng, -1.0f, 1.0f, st);
        fill_f32(state, size_t(KIMI_HEADS_TP6) * 16384u, rng, -0.2f, 0.2f, st);
    }
};

struct KdaOutputs {
    Dev<float> y, log;
    Dev<uint32_t> arrivals;
    Dev<uint16_t> out, conv_tree;
    Dev<uint8_t> fp8, sc;
    void alloc(cudaStream_t st) {
        arrivals.alloc(KIMI_HEADS_TP6);
        CK(cudaMemsetAsync(arrivals.p, 0, arrivals.n * sizeof(uint32_t), st));
        y.alloc(size_t(R) * W);
        log.alloc(size_t(R) * KIMI_HEADS_TP6 * KIMI_KDA_LOG_STRIDE);
        out.alloc(size_t(R) * W);
        conv_tree.alloc(size_t(R) * 9u * W);
        fp8.alloc(size_t(R) * W);
        sc.alloc(size_t(R) * (W / 32u));
    }
    void poison(cudaStream_t st) { y.poison(st); log.poison(st); out.poison(st); conv_tree.poison(st); fp8.poison(st); sc.poison(st); }
};

void launch_kda(const KdaInputs& in, KdaOutputs& o, const KimiStepState* d_state, uint32_t explicit_m,
                KdaTreeImpl impl, cudaStream_t st) {
    const uint16_t* q = in.qkvg.p;
    __nv_bfloat16* h = const_cast<__nv_bfloat16*>(bf(in.hist.p));
    launch_kda_tree_log_decode(bf(q), bf(q + R * W), bf(q + 2u * R * W), bf(q + 3u * R * W),
                               bf(in.fb.p), bf(in.b.p), bf(in.conv_q.p), bf(in.conv_k.p), bf(in.conv_v.p),
                               in.dt_bias.p, in.a_log.p, bf(in.o_norm.p), h, h + 3u * W, h + 6u * W,
                               in.state.p, o.log.p, bf(o.conv_tree.p), {o.y.p, o.arrivals.p}, bf(o.out.p), o.fp8.p, o.sc.p,
                               d_state, explicit_m, st, impl);
    CK(cudaPeekAtLastError());
}

// Compare only written words in padded records and report the first differing byte.
template <typename T>
bool same_buffer(const char* name, const Dev<T>& ref, const Dev<T>& got, size_t count,
                 size_t stride = 0, size_t used = 0) {
    const auto a = ref.down(count);
    const auto b = got.down(count);
    if (!stride) stride = used = count;
    for (size_t base = 0; base < count; base += stride) {
        const auto* expected = reinterpret_cast<const unsigned char*>(&a[base]);
        const auto* actual = reinterpret_cast<const unsigned char*>(&b[base]);
        const size_t bytes = used * sizeof(T);
        if (std::memcmp(expected, actual, bytes) == 0) continue;
        size_t i = 0;
        while (expected[i] == actual[i]) ++i;
        std::fprintf(stderr, "  %s byte %zu: expected 0x%02x, got 0x%02x\n",
                     name, base * sizeof(T) + i, unsigned(expected[i]), unsigned(actual[i]));
        return false;
    }
    return true;
}

bool same_kda(const KdaOutputs& a, const KdaOutputs& b, uint32_t M, const char* what) {
    const size_t n = size_t(M) * W;
    bool ok = same_buffer("FP32 y", a.y, b.y, n);
    ok &= same_buffer("BF16 output", a.out, b.out, n);
    ok &= same_buffer("MXFP8 output", a.fp8, b.fp8, n);
    ok &= same_buffer("MXFP8 scales", a.sc, b.sc, n / 32u);
    ok &= same_buffer("conv history", a.conv_tree, b.conv_tree, 9u * n);
    ok &= same_buffer("tree log", a.log, b.log, size_t(M) * KIMI_HEADS_TP6 * KIMI_KDA_LOG_STRIDE,
                      KIMI_KDA_LOG_STRIDE, LOG_CMP);
    if (!ok) std::fprintf(stderr, "  [FAIL] KDA mismatch: %s (M=%u)\n", what, M);
    return ok;
}

std::vector<std::vector<int32_t>> kda_topologies() {
    std::vector<std::vector<int32_t>> t;
    for (int32_t m = 1; m <= int32_t(R); m++) {
        std::vector<int32_t> chain(m), star(m);
        for (int32_t r = 0; r < m; r++) { chain[r] = r - 1; star[r] = r ? 0 : -1; }
        t.push_back(chain);
        t.push_back(star);
    }
    t.push_back({-1, 0, 1, 2, 3, 0});                 // DSpark main chain + root sibling
    t.push_back({-1, 0, 0, 1, 2, 3});                 // two chains under the anchor
    t.push_back({-1, -1, 0, 1, -1, 4});               // several committed-root children
    std::vector<int32_t> bin(15);
    for (int32_t r = 0; r < 15; r++) bin[r] = r ? (r - 1) / 2 : -1;
    t.push_back(bin);                                  // complete binary tree
    t.push_back({-1, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8});   // three internal kids per level
    t.push_back({-1, 0, 1, 1, 3, 3, 2, 2, 0, 8, 8, 9, 9, 10, 10, 0}); // two live checkpoints
    Rng rng{0x5EEDull};
    for (int i = 0; i < 240; i++) {
        const int32_t m = 2 + int32_t(rng.next() % (R - 1u));
        std::vector<int32_t> p(m);
        p[0] = -1;
        for (int32_t r = 1; r < m; r++) {
            const uint32_t pick = rng.next() % 8u;
            p[r] = (pick < 5u) ? r - 1 - int32_t(rng.next() % uint32_t(r < 3 ? r : 3))
                               : int32_t(rng.next() % uint32_t(r + 1)) - 1;
        }
        t.push_back(p);
    }
    return t;
}

// Two graph executions may overlap even when each individual graph's replays are ordered.
bool test_kda_concurrent(const KdaInputs& in, KdaOutputs& ref, cudaStream_t st) {
    cudaStream_t streams[2] = {st, nullptr};
    CK(cudaStreamCreateWithFlags(&streams[1], cudaStreamNonBlocking));
    const uint32_t rows[] = {1u, R};
    const KdaTreeImpl impls[] = {KdaTreeImpl::Dfs48, KdaTreeImpl::Dfs48Replay};
    KdaOutputs out[2];
    cudaGraphExec_t exec[2];
    launch_kda(in, ref, nullptr, R, KdaTreeImpl::Paths64, st);
    for (unsigned i = 0; i < 2; ++i) {
        out[i].alloc(streams[i]);
        CK(cudaStreamBeginCapture(streams[i], cudaStreamCaptureModeGlobal));
        out[i].poison(streams[i]);
        launch_kda(in, out[i], nullptr, rows[i], impls[i], streams[i]);
        cudaGraph_t graph;
        CK(cudaStreamEndCapture(streams[i], &graph));
        CK(cudaGraphInstantiate(&exec[i], graph, 0));
        CK(cudaGraphDestroy(graph));
    }
    bool ok = true;
    for (unsigned rep = 0; rep < 8 && ok; ++rep) {
        for (unsigned i = 0; i < 2; ++i) CK(cudaGraphLaunch(exec[i], streams[i]));
        for (unsigned i = 0; i < 2; ++i) CK(cudaStreamSynchronize(streams[i]));
        for (unsigned i = 0; i < 2; ++i) ok &= same_kda(ref, out[i], rows[i], "concurrent graph replay");
    }
    for (auto graph : exec) CK(cudaGraphExecDestroy(graph));
    CK(cudaStreamDestroy(streams[1]));
    return ok;
}

bool test_kda_parity(cudaStream_t st) {
    KdaInputs in;
    in.init(0xC0FFEEull, st);
    KdaOutputs ref, got;
    ref.alloc(st);
    got.alloc(st);
    KimiStepState* d_state = nullptr;
    CK(cudaMalloc(&d_state, sizeof(KimiStepState)));
    const KdaTreeImpl impls[2] = {KdaTreeImpl::Dfs48, KdaTreeImpl::Dfs48Replay};
    const char* names[2] = {"Dfs48", "Dfs48Replay"};
    uint32_t cases = 0;
    for (const auto& par : kda_topologies()) {
        KimiStepState hs{};
        hs.active_rows = uint32_t(par.size());
        for (size_t r = 0; r < par.size(); r++) hs.tree_parent[r] = par[r];
        CK(cudaMemcpyAsync(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice, st));
        ref.poison(st);
        launch_kda(in, ref, d_state, R, KdaTreeImpl::Paths64, st);
        CK(cudaStreamSynchronize(st));
        for (int v = 0; v < 2; v++) {
            for (int rep = 0; rep < 2; rep++) {  // second run proves the arrival counters reset
                got.poison(st);
                launch_kda(in, got, d_state, R, impls[v], st);
                CK(cudaStreamSynchronize(st));
                if (!same_kda(ref, got, hs.active_rows, names[v])) { cudaFree(d_state); return false; }
                cases++;
            }
        }
    }
    for (uint32_t m = 1; m <= R; m++) {  // explicit-M chain mode (d_state == nullptr)
        ref.poison(st);
        launch_kda(in, ref, nullptr, m, KdaTreeImpl::Paths64, st);
        got.poison(st);
        launch_kda(in, got, nullptr, m, KdaTreeImpl::Dfs48, st);
        CK(cudaStreamSynchronize(st));
        if (!same_kda(ref, got, m, "explicit-M chain")) { cudaFree(d_state); return false; }
        cases++;
    }
    cudaFree(d_state);
    if (!test_kda_concurrent(in, ref, st)) return false;
    std::printf("  [PASS] Tree-DFS KDA 0-ULP vs Paths64: %u launches (y, BF16, MXFP8, scales, log, conv)\n", cases);
    return true;
}

// ------------------------------------------------------------------------------------------
// Tree-DFS schedule forms (KIMI_KDA_LINEAR_FAST)
// ------------------------------------------------------------------------------------------
constexpr uint32_t OPS_REC = 1u + kda_detail::DFS_MAX_OPS;  // n_ops, ops

// One warp: the scheduler's op list into out[0], the chain op list (when the vote finds a chain)
// into out[OPS_REC]; out[2 * OPS_REC] = 1 for a chain. parents == nullptr is the explicit-M chain.
__global__ void dfs_schedule_forms_kernel(const int32_t* parents, uint32_t M, uint32_t nslots, uint8_t* out) {
    __shared__ kda_detail::DfsShared sm;
    const uint32_t lane = threadIdx.x;
    if (lane < M) {
        const int32_t p = parents ? parents[lane] : (int32_t(lane) - 1);
        sm.par[lane] = (p >= 0 && p < int32_t(lane)) ? p : -1;
    }
    __syncwarp();
    if (lane == 0u) kda_detail::dfs_build_schedule(sm, M, nslots);
    __syncwarp();
    for (uint32_t i = lane; i < OPS_REC; i += 32u) out[i] = i ? sm.ops[i - 1u] : uint8_t(sm.n_ops);
    __syncwarp();
    for (uint32_t i = lane; i < kda_detail::DFS_MAX_OPS; i += 32u) sm.ops[i] = 0xEEu;
    if (lane == 0u) sm.n_ops = 0xEEu;
    __syncwarp();
    const bool chain = kda_detail::dfs_is_chain(sm, M);
    if (chain) kda_detail::dfs_emit_chain(sm, M);
    __syncwarp();
    for (uint32_t i = lane; i < OPS_REC; i += 32u) out[OPS_REC + i] = i ? sm.ops[i - 1u] : uint8_t(sm.n_ops);
    if (lane == 0u) out[2u * OPS_REC] = chain ? 1u : 0u;
}

bool host_is_chain(const std::vector<int32_t>& par) {
    for (size_t r = 1; r < par.size(); r++) {
        if (par[r] != int32_t(r) - 1) return false;
    }
    return true;
}

// Every topology (and the explicit-M chains), 0 and 2 checkpoint slots: the vote finds exactly the
// chains, and on a chain the two op lists are equal byte for byte.
bool test_dfs_schedule_ops(cudaStream_t st) {
    auto topo = kda_topologies();
    for (uint32_t m = 2; m <= R; m++) {  // one broken link per chain position
        for (uint32_t bad = 1; bad < m; bad++) {
            std::vector<int32_t> p(m);
            for (uint32_t r = 0; r < m; r++) p[r] = int32_t(r) - 1;
            p[bad] = (bad >= 2u) ? int32_t(bad) - 2 : -1;
            topo.push_back(p);
        }
    }
    Dev<int32_t> par;
    par.alloc(R);
    Dev<uint8_t> out;
    out.alloc(2u * OPS_REC + 1u);
    uint32_t cases = 0, chains = 0;
    for (size_t t = 0; t <= topo.size(); t++) {
        const bool explicit_m = (t == topo.size());
        for (uint32_t m = explicit_m ? 1u : uint32_t(topo[t].size()); m <= (explicit_m ? R : topo[t].size()); m++) {
            std::vector<int32_t> p = explicit_m ? std::vector<int32_t>() : topo[t];
            if (!explicit_m) {
                std::vector<int32_t> padded(R, -1);
                std::copy(p.begin(), p.end(), padded.begin());
                par.up(padded, st);
            }
            for (uint32_t slots : {0u, 2u}) {
                dfs_schedule_forms_kernel<<<1, 32, 0, st>>>(explicit_m ? nullptr : par.p, m, slots, out.p);
                CK(cudaGetLastError());
                CK(cudaStreamSynchronize(st));
                const auto h = out.down(2u * OPS_REC + 1u);
                const bool want_chain = explicit_m || host_is_chain(p);
                const bool chain = h[2u * OPS_REC] != 0u;
                const size_t n = 1u + h[0];
                if (chain != want_chain || (chain && std::memcmp(h.data(), h.data() + OPS_REC, n) != 0)) {
                    std::fprintf(stderr, "  [FAIL] DFS schedule forms: M=%u slots=%u chain=%d want=%d\n", m, slots,
                                 int(chain), int(want_chain));
                    return false;
                }
                cases++;
                chains += chain ? 1u : 0u;
            }
        }
    }
    std::printf("  [PASS] DFS chain op list == scheduler op list: %u schedules (%u chains, the rest not taken)\n",
                cases, chains);
    return true;
}

template <uint32_t Sched>
__global__ __launch_bounds__(128, 2)
void dfs_form_kernel(kda_detail::KdaTreeIo io, kda_detail::KdaTreeOut out, const KimiStepState* __restrict__ d_state,
                     uint32_t ck_slots, uint32_t* arrivals) {
    extern __shared__ float4 form_ckpt[];
    __shared__ kda_detail::DfsShared sm;
    uint32_t M = d_state->active_rows;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;
    if (M == 0u) return;
    io.parents = d_state->tree_parent;
    kda_detail::tree_dfs_forward_with<Sched>(sm, reinterpret_cast<float*>(form_ckpt), ck_slots, io, M, blockIdx.x,
                                             blockIdx.y);
    kda_detail::tree_dfs_finish(sm, arrivals + blockIdx.y, io.y_f32, out, M, blockIdx.y);
}

// The production launch (launch_kda_tree_log_decode, Dfs48) with the schedule form `Sched`.
template <uint32_t Sched>
void launch_form(const KdaInputs& in, KdaOutputs& o, const KimiStepState* d_state, cudaStream_t st) {
    const uint16_t* q = in.qkvg.p;
    __nv_bfloat16* h = const_cast<__nv_bfloat16*>(bf(in.hist.p));
    const kda_detail::KdaTreeIo io{
        bf(q), bf(q + R * W), bf(q + 2u * R * W), bf(in.fb.p), bf(in.b.p), bf(in.conv_q.p), bf(in.conv_k.p),
        bf(in.conv_v.p), in.dt_bias.p, in.a_log.p, h, h + 3u * W, h + 6u * W, in.state.p, o.log.p,
        bf(o.conv_tree.p), o.y.p, nullptr};
    const kda_detail::KdaTreeOut out{bf(q + 3u * R * W), bf(in.o_norm.p), bf(o.out.p), o.fp8.p, o.sc.p};
    const uint32_t slots = kda_detail::dfs_checkpoint_slots(dfs_form_kernel<Sched>);
    CK(launch_pdl(dim3(kda_detail::DFS_VSLICES, KIMI_HEADS_TP6), dim3(128u), kda_detail::dfs_smem_bytes(slots), st,
                  dfs_form_kernel<Sched>, io, out, d_state, slots, o.arrivals.p));
}

// Whole kernel, scheduler form against chain form, on every topology.
bool test_dfs_kernel_forms(cudaStream_t st) {
    KdaInputs in;
    in.init(0xF0F0ull, st);
    KdaOutputs a, b;
    a.alloc(st);
    b.alloc(st);
    KimiStepState* d_state = nullptr;
    CK(cudaMalloc(&d_state, sizeof(KimiStepState)));
    uint32_t cases = 0;
    for (const auto& par : kda_topologies()) {
        KimiStepState hs{};
        hs.active_rows = uint32_t(par.size());
        for (size_t r = 0; r < par.size(); r++) hs.tree_parent[r] = par[r];
        CK(cudaMemcpyAsync(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice, st));
        a.poison(st);
        b.poison(st);
        launch_form<kda_detail::DFS_SCHED_BUILD>(in, a, d_state, st);
        launch_form<kda_detail::DFS_SCHED_LINEAR>(in, b, d_state, st);
        CK(cudaStreamSynchronize(st));
        if (!same_kda(a, b, hs.active_rows, "DFS schedule forms")) { cudaFree(d_state); return false; }
        cases++;
    }
    cudaFree(d_state);
    std::printf("  [PASS] Tree-DFS KDA, chain form == scheduler form: %u topologies (y, BF16, MXFP8, scales, log, conv)\n",
                cases);
    return true;
}

template <typename F>
cudaGraphExec_t capture_100(cudaStream_t st, F&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 100; i++) body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphDestroy(g));
    return ge;
}

float replay_us(cudaGraphExec_t ge, cudaStream_t st, cudaEvent_t a, cudaEvent_t b) {
    CK(cudaEventRecord(a, st));
    CK(cudaGraphLaunch(ge, st));
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms * 1000.0f / 100.0f;
}

// Per-launch time of each form: 100 launches per graph, 3 warm-up replays, median of 11 (forms
// interleaved), on chains of 1..16 rows and the DSpark main chain + root sibling.
void time_dfs_forms(cudaStream_t st) {
    KdaInputs in;
    in.init(0xABCDull, st);
    KdaOutputs o;
    o.alloc(st);
    KimiStepState* d_state = nullptr;
    CK(cudaMalloc(&d_state, sizeof(KimiStepState)));
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea));
    CK(cudaEventCreate(&eb));
    std::vector<std::vector<int32_t>> trees;
    for (int32_t m = 1; m <= int32_t(R); m++) {
        std::vector<int32_t> c(m);
        for (int32_t r = 0; r < m; r++) c[r] = r - 1;
        trees.push_back(c);
    }
    trees.push_back({-1, 0, 1, 2, 3, 0});
    for (const auto& par : trees) {
        KimiStepState hs{};
        hs.active_rows = uint32_t(par.size());
        for (size_t r = 0; r < par.size(); r++) hs.tree_parent[r] = par[r];
        CK(cudaMemcpyAsync(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        cudaGraphExec_t gb = capture_100(st, [&] { launch_form<kda_detail::DFS_SCHED_BUILD>(in, o, d_state, st); });
        cudaGraphExec_t gl = capture_100(st, [&] { launch_form<kda_detail::DFS_SCHED_LINEAR>(in, o, d_state, st); });
        for (int i = 0; i < 3; i++) { replay_us(gb, st, ea, eb); replay_us(gl, st, ea, eb); }
        std::vector<float> tb, tl;
        for (int i = 0; i < 11; i++) { tb.push_back(replay_us(gb, st, ea, eb)); tl.push_back(replay_us(gl, st, ea, eb)); }
        std::sort(tb.begin(), tb.end());
        std::sort(tl.begin(), tl.end());
        const float mb = tb[5], ml = tl[5];
        std::printf("  [TIME] KDA DFS M=%2u %s: scheduler %7.2f us | chain form %7.2f us | %+.2f us/layer, x%u KDA "
                    "layers = %+.3f ms/step\n",
                    hs.active_rows, host_is_chain(par) ? "chain " : "branch", mb, ml, ml - mb, KIMI_NUM_KDA_LAYERS,
                    (ml - mb) * KIMI_NUM_KDA_LAYERS / 1000.0f);
        CK(cudaGraphExecDestroy(gb));
        CK(cudaGraphExecDestroy(gl));
    }
    CK(cudaEventDestroy(ea));
    CK(cudaEventDestroy(eb));
    cudaFree(d_state);
}

// ------------------------------------------------------------------------------------------
// AttnRes
// ------------------------------------------------------------------------------------------
constexpr uint32_t AR_ROWS = 64u;

// Launched rows (explicit_m) for d_state decode graphs, matching the engine's max_m buckets.
uint32_t decode_bucket(uint32_t m) { return (m <= 4u) ? 4u : (m <= 6u) ? 6u : (m <= 8u) ? 8u : R; }

struct AresInputs {
    Dev<uint16_t> bank, res_norm, res_proj, out_norm;
    void init(uint64_t seed, cudaStream_t st) {
        Rng rng{seed};
        std::vector<uint16_t> h(size_t(KIMI_MAX_BANK + 1u) * AR_ROWS * KIMI_HIDDEN);
        for (size_t i = 0; i < h.size(); i++) {
            const float scale = 0.25f + float((i / (size_t(AR_ROWS) * KIMI_HIDDEN)) % 5u);
            h[i] = f2bf(rng.uni(-scale, scale));
        }
        bank.alloc(h.size());
        bank.up(h, st);
        fill_bf16(res_norm, KIMI_HIDDEN, rng, 0.2f, 1.8f, st);
        fill_bf16(res_proj, KIMI_HIDDEN, rng, -0.05f, 0.05f, st);
        fill_bf16(out_norm, KIMI_HIDDEN, rng, 0.5f, 1.5f, st);
    }
    AttnResPtrs ptrs(uint32_t n) const {
        AttnResPtrs p{};
        p.num_cands = n;
        for (uint32_t d = 0; d < n; d++) p.cands[d] = bf(bank.p + size_t(d) * AR_ROWS * KIMI_HIDDEN);
        return p;
    }
};

struct AresOutputs {
    Dev<uint16_t> out;
    Dev<uint8_t> fp8, sc;
    void alloc() { out.alloc(size_t(AR_ROWS) * KIMI_HIDDEN); fp8.alloc(size_t(AR_ROWS) * KIMI_HIDDEN); sc.alloc(size_t(AR_ROWS) * 224u); }
    void poison(cudaStream_t st) { out.poison(st); fp8.poison(st); sc.poison(st); }
};

void launch_ares(const AresInputs& in, AresOutputs& o, uint32_t n, bool fp8, const KimiStepState* d_state,
                 uint32_t explicit_m, AttnResImpl impl, cudaStream_t st) {
    CK(launch_attn_res_norm(in.ptrs(n), bf(in.res_norm.p), bf(in.res_proj.p), bf(in.out_norm.p), bf(o.out.p),
                         fp8 ? o.fp8.p : nullptr, fp8 ? o.sc.p : nullptr, d_state, explicit_m, st, impl));
}

bool test_ares_parity(cudaStream_t st) {
    AresInputs in;
    in.init(0xA77E5ull, st);
    AresOutputs ref, got;
    ref.alloc();
    got.alloc();
    KimiStepState* d_state = nullptr;
    CK(cudaMalloc(&d_state, sizeof(KimiStepState)));
    const uint32_t rows[] = {1u, 2u, 6u, 7u, 16u, 33u, 64u};  // 6 | 7 is the cluster cap boundary
    uint32_t cases = 0;
    for (uint32_t n = 1; n <= KIMI_MAX_BANK + 1u; n++) {
        for (uint32_t m : rows) {
            for (int mode = 0; mode < 4; mode++) {
                const bool use_state = (mode & 1) != 0, fp8 = (mode & 2) != 0;
                if (use_state && m > R) continue;
                KimiStepState hs{};
                if (use_state) {
                    hs.active_rows = m;
                    CK(cudaMemcpyAsync(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice, st));
                }
                const KimiStepState* ds = use_state ? d_state : nullptr;
                const uint32_t em = use_state ? decode_bucket(m) : m;
                ref.poison(st);
                got.poison(st);
                launch_ares(in, ref, n, fp8, ds, em, AttnResImpl::Legacy, st);
                launch_ares(in, got, n, fp8, ds, em, AttnResImpl::Auto, st);
                CK(cudaGetLastError());
                CK(cudaStreamSynchronize(st));
                const size_t e = size_t(m) * KIMI_HIDDEN;
                bool ok = same_buffer("BF16 output", ref.out, got.out, e);
                ok &= same_buffer("MXFP8 output", ref.fp8, got.fp8, e);
                ok &= same_buffer("MXFP8 scales", ref.sc, got.sc, size_t(m) * 224u);
                if (!ok) {
                    std::fprintf(stderr, "  [FAIL] AttnRes mismatch n=%u M=%u state=%d fp8=%d\n", n, m, int(use_state), int(fp8));
                    cudaFree(d_state);
                    return false;
                }
                cases++;
            }
        }
    }
    cudaFree(d_state);
    std::printf("  [PASS] Auto AttnRes 0-ULP vs 448-thread kernel: %u cases (n=1..9, M=1..64, cluster M<=6)\n", cases);
    return true;
}

// ------------------------------------------------------------------------------------------
// Graph timing (100 back-to-back launches per graph, 20 replays)
// ------------------------------------------------------------------------------------------
template <typename F>
float graph_us(cudaStream_t st, F&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 100; i++) body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, st));
    for (int i = 0; i < 20; i++) CK(cudaGraphLaunch(ge, st));
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1000.0f / 2000.0f;
}

void time_kernels(cudaStream_t st) {
    KdaInputs in;
    in.init(0xBEEFull, st);
    KdaOutputs o;
    o.alloc(st);
    KimiStepState* d_state = nullptr;
    CK(cudaMalloc(&d_state, sizeof(KimiStepState)));
    const std::vector<int32_t> trees[3] = {{-1, 0, 1, 2, 3, 0}, {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14},
                                           {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7}};
    for (const auto& par : trees) {
        KimiStepState hs{};
        hs.active_rows = uint32_t(par.size());
        for (size_t r = 0; r < par.size(); r++) hs.tree_parent[r] = par[r];
        CK(cudaMemcpyAsync(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice, st));
        const float old_us = graph_us(st, [&] { launch_kda(in, o, d_state, R, KdaTreeImpl::Paths64, st); });
        const float new_us = graph_us(st, [&] { launch_kda(in, o, d_state, R, KdaTreeImpl::Dfs48, st); });
        std::printf("  [TIME] KDA tree M=%2u: Paths64+onorm %7.2f us | Dfs48 fused %7.2f us | x%u KDA layers = %+.3f ms/step\n",
                    hs.active_rows, old_us, new_us, KIMI_NUM_KDA_LAYERS, (new_us - old_us) * KIMI_NUM_KDA_LAYERS / 1000.0f);
    }
    AresInputs ain;
    ain.init(0x1234ull, st);
    AresOutputs ao;
    ao.alloc();
    for (uint32_t m : {6u, 16u}) {
        KimiStepState hs{};
        hs.active_rows = m;
        CK(cudaMemcpyAsync(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice, st));
        float old_sum = 0.0f, new_sum = 0.0f;
        for (uint32_t n = 1; n <= KIMI_MAX_BANK + 1u; n++) {
            const uint32_t em = decode_bucket(m);
            old_sum += graph_us(st, [&] { launch_ares(ain, ao, n, true, d_state, em, AttnResImpl::Legacy, st); });
            new_sum += graph_us(st, [&] { launch_ares(ain, ao, n, true, d_state, em, AttnResImpl::Auto, st); });
        }
        const float per_old = old_sum / 9.0f, per_new = new_sum / 9.0f;
        std::printf("  [TIME] AttnRes M=%2u (mean n=1..9): legacy %6.2f us | auto %6.2f us | x186 launches = %+.3f ms/step\n",
                    m, per_old, per_new, (per_new - per_old) * 186.0f / 1000.0f);
    }
    cudaFree(d_state);
}

#if KIMI_SHORT_SUFFIX_DECODE_PASS && defined(KIMI_HAS_PREFILL_V7)
// Replay a suffix from the same nonzero prefix state on every trial. Reset copies are outside the timed interval.
template<class Reset, class Pass>
float suffix_median_us(Reset reset, Pass pass, cudaStream_t st) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    float samples[15];
    for (int i = -3; i < 15; ++i) {
        reset();
        CK(cudaEventRecord(a, st));
        pass();
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        if (i >= 0) CK(cudaEventElapsedTime(&samples[i], a, b));
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(samples, samples + 15);
    return 1000.0f * samples[7];
}

struct SuffixLayer {
    KdaInputs in, reference;
    KdaOutputs out, expected;
    Dev<float> root;
    Dev<uint16_t> hist;
    size_t init(uint32_t seed, cudaStream_t st) {
        in.init(seed, st);
        reference.init(seed, st);
        out.alloc(st);
        expected.alloc(st);
        root.alloc(in.state.n);
        hist.alloc(in.hist.n);
        CK(cudaMemcpyAsync(root.p, in.state.p, root.n * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(hist.p, in.hist.p, hist.n * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));
        const size_t log_bytes = out.log.n * sizeof(float), conv_bytes = in.hist.n * sizeof(uint16_t);
        const size_t legacy = in.state.n * sizeof(float) + log_bytes + conv_bytes + out.conv_tree.n * sizeof(uint16_t);
        return std::max(legacy, KIMI_MAX_VERIFY_ROWS * (log_bytes / R + conv_bytes / 3));
    }
    void bind(uint8_t* slab, cudaStream_t st) {
        in.state.relocate(slab, st);
        slab += in.state.n * sizeof(float);
        out.log.relocate(slab, st);
        slab += out.log.n * sizeof(float);
        in.hist.relocate(slab, st);
        out.conv_tree.relocate(slab + in.hist.n * sizeof(uint16_t), st);
    }
    void reset(KdaInputs& dst, cudaStream_t st) {
        CK(cudaMemcpyAsync(dst.state.p, root.p, root.n * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.hist.p, hist.p, hist.n * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));
    }
    void prefill(uint32_t m, kimi_v7::KdaWyScratch& wy, cudaStream_t st) {
        auto* q = bf(in.qkvg.p);
        auto* ch = bf(in.hist.p);
        if (!kimi_v7::launch_kda_wy_prefill_v7(q, q + R*W, q + 2*R*W, q + 3*R*W, bf(in.fb.p), bf(in.b.p),
                bf(in.conv_q.p), bf(in.conv_k.p), bf(in.conv_v.p), in.dt_bias.p, in.a_log.p, bf(in.o_norm.p),
                ch, ch + 3*W, ch + 6*W, in.state.p, bf(out.out.p), out.fp8.p, out.sc.p, m, wy, st)) std::exit(2);
    }
};

// WY and decode can round an output differently at a BF16 boundary.
double suffix_output_error(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    auto expand = [](uint16_t bits) {
        uint32_t word = uint32_t(bits) << 16;
        float value;
        std::memcpy(&value, &word, sizeof(value));
        return double(value);
    };
    double error = 0, norm = 0;
    for (size_t j = 0; j < a.size(); ++j) {
        const double ref = expand(a[j]);
        const double delta = ref - expand(b[j]);
        error += delta * delta;
        norm += ref * ref;
    }
    return std::sqrt(error / norm);
}

bool test_short_suffix_kda(cudaStream_t st) {
    constexpr uint32_t layers = 2;
    Dev<uint8_t> slab;
    SuffixLayer layer[layers];
    const size_t stride = layer[0].init(42, st);
    layer[1].init(43, st);
    slab.alloc(layers * stride);
    for (uint32_t l = 0; l < layers; ++l) layer[l].bind(slab.p + l * stride, st);
    Dev<KimiStepState> state;
    state.alloc(1);
    kimi_v7::KdaWyScratch wy;
    if (!wy.alloc()) return false;
    bool ok = true;
    uint32_t tokens[R]{};
    for (uint32_t m = 1u; m <= R; ++m) {
        auto s = short_suffix_state(0u, tokens, m, 32768u);
        s.accepted_count = m;
        CK(cudaMemcpyAsync(state.p, &s, sizeof(s), cudaMemcpyHostToDevice, st));
        auto reset = [&] { for (auto& l : layer) l.reset(l.in, st); };
        const float pf_us = suffix_median_us(reset, [&] {
            for (auto& l : layer) l.prefill(m, wy, st);
        }, st);
        std::vector<float> pf_state[layers];
        std::vector<uint16_t> pf_out[layers];
        bool pass = true;
        for (uint32_t i = 0; i < layers; ++i) {
            auto& l = layer[i];
            pf_state[i] = l.in.state.down(l.root.n);
            pf_out[i] = l.out.out.down(size_t(m) * W);
            l.reset(l.reference, st);
            launch_kda(l.reference, l.expected, state.p, m, KdaTreeImpl::Paths64, st);
            CK(launch_kda_commit_log(l.expected.log.p, l.reference.state.p, state.p, st,
                                     bf(l.expected.conv_tree.p), bf(l.reference.hist.p)));
            CK(cudaStreamSynchronize(st));
            pass &= same_buffer("prefill history", l.reference.hist, l.in.hist, l.hist.n);
        }
        const float dec_us = suffix_median_us(reset, [&] {
            for (auto& l : layer) launch_kda(l.in, l.out, state.p, m, KdaTreeImpl::Dfs48, st);
            auto& l = layer[0];
            CK(launch_kda_commit_log_multi(l.out.log.p, l.in.state.p, bf(l.out.conv_tree.p),
                                           bf(l.in.hist.p), stride, layers, state.p, st));
        }, st);
        double max_rel = 0, max_output_rel = 0;
        size_t diff = 0;
        for (uint32_t i = 0; i < layers; ++i) {
            auto& l = layer[i];
            pass &= same_kda(l.expected, l.out, m, "linear suffix");
            pass &= same_buffer("committed root", l.reference.state, l.in.state, l.root.n);
            pass &= same_buffer("committed history", l.reference.hist, l.in.hist, l.hist.n);
            const double output_rel = suffix_output_error(pf_out[i], l.out.out.down(size_t(m) * W));
            pass &= output_rel < 0.008;  // one BF16 rounding interval in relative L2
            max_output_rel = std::max(max_output_rel, output_rel);
            const auto got = l.in.state.down(l.root.n);
            double err2 = 0, ref2 = 0;
            for (size_t j = 0; j < got.size(); ++j) {
                const float ref = pf_state[i][j];
                diff += std::memcmp(&ref, &got[j], sizeof(float)) != 0;
                const double err = double(ref) - got[j];
                err2 += err * err;
                ref2 += double(ref) * ref;
            }
            const double rel = std::sqrt(err2 / ref2);
            pass &= rel < 1e-4;
            max_rel = std::max(max_rel, rel);
        }
        std::printf("[suffix-kda] M=%u layers=%u prefill_us=%.2f decode_commit_us=%.2f "
                    "state_words_differ=%zu state_rel_l2=%.3g out_rel_l2=%.3g %s\n",
                    m, layers, pf_us, dec_us, diff, max_rel, max_output_rel,
                    pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    wy.free();
    return ok;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    const bool suffix = argc == 2 && std::strcmp(argv[1], "--short-suffix") == 0;
    if (argc != 1 && !suffix) return 2;
#if !KIMI_SHORT_SUFFIX_DECODE_PASS || !defined(KIMI_HAS_PREFILL_V7)
    if (suffix) {
        std::fputs("--short-suffix requires short suffix decode and prefill v7\n", stderr);
        return 2;
    }
#endif
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    const bool cluster = attn_res_cluster_active();
    std::printf("  Seven-CTA occupancy for one row: %s\n", cluster ? "available" : "UNAVAILABLE (legacy fallback)");
    CK(cudaPeekAtLastError());
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
#if KIMI_SHORT_SUFFIX_DECODE_PASS && defined(KIMI_HAS_PREFILL_V7)
    if (suffix) {
        const bool ok = test_short_suffix_kda(st);
        CK(cudaStreamDestroy(st));
        return ok ? 0 : 1;
    }
#endif
    if (!test_kda_parity(st) || !test_dfs_schedule_ops(st) || !test_dfs_kernel_forms(st) || !test_ares_parity(st)) {
        return 1;
    }
    time_kernels(st);
    time_dfs_forms(st);
    CK(cudaStreamDestroy(st));
    std::printf("\nALL WAVE K-2a PARITY TESTS PASSED!\n");
    return 0;
}
