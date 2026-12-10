// bench/test_kda_decode_ab.cu — Single-binary 1-GPU A/B test for KIMI_KDA_DECODE_OPT.
// Compares baseline 128-thread Tree-DFS KDA (Dfs48) against the exact 256-thread Split-Chain
// Tree-DFS KDA (Dfs48Opt: 48/48/32 aligned slices, float4 LDS.128, double-buffered barriers,
// 2x parallel Phase 1 + o_norm epilogue) and baseline vs opt 69-layer commit-log kernels.
//
// Byte-for-byte (0 ULP) equality on all outputs + interleaved timing (3 warmups, median of N runs,
// warm and L2-cold, plus 69-layer CUDA Graph replay). Needs 1 GPU; no model files.
//
// Usage:
//   make build/test_kda_decode_ab && ./build/test_kda_decode_ab [runs=15]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "kimi_kernels.cuh"
#include "kimi_kda_tree.cuh"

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
constexpr uint32_t LOG_CMP = 385u;
constexpr uint32_t KDA_LAYERS = 69u;

// Baseline 128-thread Dfs48 kernel (identical to stack/s151-turbo base)
__global__ __launch_bounds__(128, 2)
void ab_dfs_base_kernel(kda_detail::KdaTreeIo io, kda_detail::KdaTreeOut out,
                        const KimiStepState* __restrict__ d_state,
                        uint32_t explicit_m, uint32_t ck_slots, uint32_t* arrivals) {
    extern __shared__ float4 ck[];
    __shared__ kda_detail::DfsShared sm;
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;
    if (M == 0u) return;
    if (d_state) io.parents = d_state->tree_parent;
    kda_detail::tree_dfs_forward(
        sm, reinterpret_cast<float*>(ck), ck_slots, io, M, blockIdx.x, blockIdx.y);
    kda_detail::tree_dfs_finish(sm, arrivals + blockIdx.y, io.y_f32, out, M, blockIdx.y);
}

// Optimized 256-thread Split-Chain Dfs48Opt kernel
__global__ __launch_bounds__(256, 2)
void ab_dfs_opt_kernel(kda_detail::KdaTreeIo io, kda_detail::KdaTreeOut out,
                       const KimiStepState* __restrict__ d_state,
                       uint32_t explicit_m, uint32_t ck_slots, uint32_t* arrivals) {
    extern __shared__ float4 ck[];
    __shared__ kda_detail::DfsOptShared sm;
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;
    if (M == 0u) return;
    if (d_state) io.parents = d_state->tree_parent;
    kda_detail::tree_dfs_opt_forward(
        sm, reinterpret_cast<float*>(ck), ck_slots, io, M, blockIdx.x, blockIdx.y);
    kda_detail::tree_dfs_opt_finish(sm, arrivals + blockIdx.y, io.y_f32, out, M, blockIdx.y);
}

// Baseline multi-layer commit kernel
__global__ __launch_bounds__(128, 2)
void ab_commit_base_kernel(const float* __restrict__ logs0, float* __restrict__ states0,
                           const __nv_bfloat16* __restrict__ conv_tree0,
                           __nv_bfloat16* __restrict__ conv_out0,
                           uint64_t log_stride_bytes, uint64_t state_stride_bytes,
                           uint64_t conv_tree_stride_bytes, uint64_t conv_out_stride_bytes,
                           uint32_t num_layers,
                           const KimiStepState* __restrict__ d_state) {
    const uint32_t layer = blockIdx.z;
    if (layer >= num_layers) return;
    uint32_t cnt = d_state->accepted_count;
    if (cnt == 0u) return;
    if (cnt > KIMI_MAX_DECODE_M) cnt = KIMI_MAX_DECODE_M;
    const float* logp = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(logs0) + uint64_t(layer) * log_stride_bytes);
    float* stp = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(states0) + uint64_t(layer) * state_stride_bytes);
    const __nv_bfloat16* ct = reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(conv_tree0) + uint64_t(layer) * conv_tree_stride_bytes);
    __nv_bfloat16* co = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(conv_out0) + uint64_t(layer) * conv_out_stride_bytes);

    const uint32_t vs = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const uint32_t warp = tid >> 5u, lane = tid & 31u;
    const uint32_t vcol = vs * 32u + lane, kbase = warp * 32u;

    __shared__ float sm_k[KIMI_HEAD_DIM], sm_v[KIMI_HEAD_DIM], sm_dec[KIMI_HEAD_DIM], sm_part[4][33];
    float* s_ptr = stp + uint64_t(h) * 16384u;
    float s_cur[32];
#pragma unroll 4
    for (uint32_t i = 0u; i < 32u; i++) s_cur[i] = s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol];
    for (uint32_t step = 0u; step < cnt; step++) {
        uint32_t node = d_state->accepted_path[step];
        if (node >= KIMI_MAX_DECODE_M) break;
        const float* lp = logp + (uint64_t(node) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE;
        sm_k[tid] = lp[tid]; sm_v[tid] = lp[128u + tid]; sm_dec[tid] = lp[256u + tid];
        float rate = lp[384u];
        __syncthreads();
        float pred_part = 0.0f;
#pragma unroll 4
        for (uint32_t i = 0u; i < 32u; i++) {
            uint32_t kr = kbase + i;
            float sd = s_cur[i] * sm_dec[kr];
            s_cur[i] = sd;
            pred_part = fmaf(sm_k[kr], sd, pred_part);
        }
        sm_part[warp][lane] = pred_part;
        __syncthreads();
        float pred_v = sm_part[0][lane] + sm_part[1][lane] + sm_part[2][lane] + sm_part[3][lane];
        float delta_v = (sm_v[vcol] - pred_v) * rate;
#pragma unroll 4
        for (uint32_t i = 0u; i < 32u; i++) s_cur[i] = fmaf(sm_k[kbase + i], delta_v, s_cur[i]);
        __syncthreads();
    }
#pragma unroll 4
    for (uint32_t i = 0u; i < 32u; i++) s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol] = s_cur[i];
    if (vs == 0u) {
        uint32_t leaf = d_state->accepted_path[cnt - 1u];
        if (leaf < KIMI_MAX_DECODE_M) {
            uint32_t ch = h * KIMI_HEAD_DIM + tid;
            const __nv_bfloat16* csrc = ct + uint64_t(leaf) * (9ull * KIMI_KDA_OUT_TP6);
#pragma unroll
            for (uint32_t r = 0u; r < 9u; r++) co[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch] = csrc[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
        }
    }
}

// Optimized multi-layer commit kernel
__global__ __launch_bounds__(128, 2)
void ab_commit_opt_kernel(const float* __restrict__ logs0, float* __restrict__ states0,
                          const __nv_bfloat16* __restrict__ conv_tree0,
                          __nv_bfloat16* __restrict__ conv_out0,
                          uint64_t log_stride_bytes, uint64_t state_stride_bytes,
                          uint64_t conv_tree_stride_bytes, uint64_t conv_out_stride_bytes,
                          uint32_t num_layers,
                          const KimiStepState* __restrict__ d_state) {
    const uint32_t layer = blockIdx.z;
    if (layer >= num_layers) return;
    uint32_t cnt = d_state->accepted_count;
    if (cnt == 0u) return;
    if (cnt > KIMI_MAX_DECODE_M) cnt = KIMI_MAX_DECODE_M;
    const float* logp = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(logs0) + uint64_t(layer) * log_stride_bytes);
    float* stp = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(states0) + uint64_t(layer) * state_stride_bytes);
    const __nv_bfloat16* ct = reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(conv_tree0) + uint64_t(layer) * conv_tree_stride_bytes);
    __nv_bfloat16* co = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(conv_out0) + uint64_t(layer) * conv_out_stride_bytes);

    const uint32_t vs = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const uint32_t warp = tid >> 5u, lane = tid & 31u;
    const uint32_t vcol = vs * 32u + lane, kbase = warp * 32u;

    __shared__ kda_detail::KdaCommitOptShared sm;
    float* s_ptr = stp + uint64_t(h) * 16384u;
    float s_cur[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) s_cur[i] = s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol];
    for (uint32_t step = 0u; step < cnt; step++) {
        uint32_t node = d_state->accepted_path[step];
        if (node >= KIMI_MAX_DECODE_M) break;
        const float* lp = logp + (uint64_t(node) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE;
        kda_detail::kda_commit_opt_step(sm, step & 1u, lp, s_cur, tid, warp, lane, vcol);
    }
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol] = s_cur[i];
    if (vs == 0u) {
        uint32_t leaf = d_state->accepted_path[cnt - 1u];
        if (leaf < KIMI_MAX_DECODE_M) {
            uint32_t ch = h * KIMI_HEAD_DIM + tid;
            const __nv_bfloat16* csrc = ct + uint64_t(leaf) * (9ull * KIMI_KDA_OUT_TP6);
#pragma unroll
            for (uint32_t r = 0u; r < 9u; r++) co[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch] = csrc[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
        }
    }
}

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
        CK(cudaStreamSynchronize(st));
    }
    void poison(cudaStream_t st) { CK(cudaMemsetAsync(p, 0xFF, n * sizeof(T), st)); }
    std::vector<T> down(size_t count) const {
        std::vector<T> h(count);
        CK(cudaMemcpy(h.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
    ~Dev() { if (p) cudaFree(p); }
};

template <typename T>
void fill_bf16(Dev<T>& d, size_t n, Rng& rng, float lo, float hi, cudaStream_t st) {
    std::vector<uint16_t> h(n);
    for (auto& x : h) x = f2bf(rng.uni(lo, hi));
    d.alloc(n); d.up(h, st);
}

void fill_f32(Dev<float>& d, size_t n, Rng& rng, float lo, float hi, cudaStream_t st) {
    std::vector<float> h(n);
    for (auto& x : h) x = rng.uni(lo, hi);
    d.alloc(n); d.up(h, st);
}

const __nv_bfloat16* bf(const uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); }
__nv_bfloat16* bf(uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); }

template <typename T>
bool same_buf(const char* name, const Dev<T>& ref, const Dev<T>& got, size_t count,
              size_t stride = 0, size_t used = 0) {
    const auto a = ref.down(count);
    const auto b = got.down(count);
    if (!stride) stride = used = count;
    for (size_t base = 0; base < count; base += stride) {
        const auto* e = reinterpret_cast<const unsigned char*>(&a[base]);
        const auto* g = reinterpret_cast<const unsigned char*>(&b[base]);
        if (std::memcmp(e, g, used * sizeof(T)) == 0) continue;
        size_t i = 0;
        while (e[i] == g[i]) ++i;
        std::fprintf(stderr, "  [FAIL] %s byte %zu: expected 0x%02x, got 0x%02x\n",
                     name, base * sizeof(T) + i, unsigned(e[i]), unsigned(g[i]));
        return false;
    }
    return true;
}

__global__ void l2_flush_readonly_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
    uint32_t acc = 0u;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) *sink = acc;
}

struct L2Flusher {
    uint4* buf = nullptr;
    uint32_t* sink = nullptr;
    size_t n_u4 = (96ull * 1024ull * 1024ull) / sizeof(uint4);
    void init() {
        CK(cudaMalloc(&buf, n_u4 * sizeof(uint4)));
        CK(cudaMalloc(&sink, sizeof(uint32_t)));
        CK(cudaMemset(buf, 0x5A, n_u4 * sizeof(uint4)));
        CK(cudaMemset(sink, 0, sizeof(uint32_t)));
    }
    void flush(cudaStream_t st) { l2_flush_readonly_kernel<<<256, 256, 0, st>>>(buf, n_u4, sink); }
    ~L2Flusher() { if (buf) cudaFree(buf); if (sink) cudaFree(sink); }
};

struct Stats { float med, p25, p75; };
Stats summarize(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return {v[n / 2], v[n / 4], v[(3 * n) / 4]};
}

template <typename Fn>
void time_ab(Fn fn, int runs, bool cold, L2Flusher& fl, cudaStream_t st, Stats out[2]) {
    for (int w = 0; w < 3; w++) { fn(0); fn(1); }
    CK(cudaStreamSynchronize(st));
    std::vector<float> t[2];
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int i = 0; i < runs; i++) {
        int order[2] = {i & 1, (i & 1) ^ 1};
        for (int k = 0; k < 2; k++) {
            int v = order[k];
            if (cold) fl.flush(st);
            CK(cudaEventRecord(e0, st));
            fn(v);
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t[v].push_back(ms * 1000.0f);
        }
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    out[0] = summarize(t[0]);
    out[1] = summarize(t[1]);
}

void print_attrs(const char* name, const void* fn) {
    cudaFuncAttributes a{};
    CK(cudaFuncGetAttributes(&a, fn));
    std::printf("  %-24s regs=%3d  local=%4zu B  static_smem=%5zu B  max_dyn_smem=%5zu B\n",
                name, a.numRegs, size_t(a.localSizeBytes), size_t(a.sharedSizeBytes),
                size_t(a.maxDynamicSharedSizeBytes));
}

}  // namespace

int main(int argc, char** argv) {
    const int runs = (argc > 1) ? std::max(5, std::atoi(argv[1])) : 15;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)  runs=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, runs);

    const uint32_t slots_base = kda_detail::dfs_checkpoint_slots(ab_dfs_base_kernel);
    const uint32_t slots_opt  = kda_detail::dfs_checkpoint_slots(ab_dfs_opt_kernel);
    std::printf("Kernel attributes:\n");
    print_attrs("ab_dfs_base_kernel",  reinterpret_cast<const void*>(ab_dfs_base_kernel));
    print_attrs("ab_dfs_opt_kernel",   reinterpret_cast<const void*>(ab_dfs_opt_kernel));
    print_attrs("ab_commit_base",      reinterpret_cast<const void*>(ab_commit_base_kernel));
    print_attrs("ab_commit_opt",       reinterpret_cast<const void*>(ab_commit_opt_kernel));
    std::printf("  checkpoint slots: base=%u  opt=%u\n", slots_base, slots_opt);
    if (slots_base == 0u || slots_opt == 0u) {
        std::fprintf(stderr, "FAIL: checkpoint SMEM opt-in failed (base=%u opt=%u)\n", slots_base, slots_opt);
        return 2;
    }

    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    Rng rng{0x123456789ABCDEF0ull};

    Dev<uint16_t> qkvg, fb, b, cq, ck, cv, onorm, hist;
    Dev<float> dt, alog, state;
    fill_bf16(qkvg, 4ull * R * W, rng, -2.0f, 2.0f, st);
    fill_bf16(fb, size_t(R) * W, rng, -3.0f, 3.0f, st);
    fill_bf16(b, size_t(R) * KIMI_HEADS_TP6, rng, -3.0f, 3.0f, st);
    fill_bf16(cq, size_t(W) * 4u, rng, -0.6f, 0.6f, st);
    fill_bf16(ck, size_t(W) * 4u, rng, -0.6f, 0.6f, st);
    fill_bf16(cv, size_t(W) * 4u, rng, -0.6f, 0.6f, st);
    fill_bf16(onorm, KIMI_HEAD_DIM, rng, 0.5f, 1.5f, st);
    fill_bf16(hist, 9ull * W, rng, -2.0f, 2.0f, st);
    fill_f32(dt, W, rng, -0.5f, 0.5f, st);
    fill_f32(alog, KIMI_HEADS_TP6, rng, -1.0f, 1.0f, st);
    fill_f32(state, size_t(KIMI_HEADS_TP6) * 16384u, rng, -0.2f, 0.2f, st);

    struct Out {
        Dev<float> y, log;
        Dev<uint32_t> arr;
        Dev<uint16_t> out, conv;
        Dev<uint8_t> fp8, sc;
        void alloc(cudaStream_t s) {
            arr.alloc(KIMI_HEADS_TP6);
            CK(cudaMemsetAsync(arr.p, 0, arr.n * 4u, s));
            y.alloc(size_t(R) * W);
            log.alloc(size_t(R) * KIMI_HEADS_TP6 * KIMI_KDA_LOG_STRIDE);
            out.alloc(size_t(R) * W);
            conv.alloc(size_t(R) * 9u * W);
            fp8.alloc(size_t(R) * W);
            sc.alloc(size_t(R) * (W / 32u));
        }
        void poison(cudaStream_t s) { y.poison(s); log.poison(s); out.poison(s); conv.poison(s); fp8.poison(s); sc.poison(s); }
    } o0, o1;
    o0.alloc(st); o1.alloc(st);

    KimiStepState* d_state = nullptr;
    CK(cudaMalloc(&d_state, sizeof(KimiStepState)));

    auto make_io = [&](Out& o) {
        const uint16_t* q = qkvg.p;
        const __nv_bfloat16* h = bf(hist.p);
        return kda_detail::KdaTreeIo{
            bf(q), bf(q + R * W), bf(q + 2u * R * W), bf(fb.p), bf(b.p),
            bf(cq.p), bf(ck.p), bf(cv.p), dt.p, alog.p,
            h, h + 3u * W, h + 6u * W, state.p, o.log.p, bf(o.conv.p), o.y.p, nullptr};
    };
    auto make_out = [&](Out& o) {
        return kda_detail::KdaTreeOut{bf(qkvg.p + 3u * R * W), bf(onorm.p), bf(o.out.p), o.fp8.p, o.sc.p};
    };

    // 1. Byte-for-byte parity across topologies (chains, stars, DSpark trees, binary, 2-ckpt, random)
    std::vector<std::vector<int32_t>> topos;
    for (int32_t m = 1; m <= int32_t(R); m++) {
        std::vector<int32_t> ch(m), stt(m);
        for (int32_t r = 0; r < m; r++) { ch[r] = r - 1; stt[r] = r ? 0 : -1; }
        topos.push_back(ch);
        topos.push_back(stt);
    }
    topos.push_back({-1, 0, 1, 2, 3, 0});
    topos.push_back({-1, 0, 0, 1, 2, 3});
    topos.push_back({-1, -1, 0, 1, -1, 4});
    topos.push_back({-1, 0, 1, 1, 3, 3, 2, 2, 0, 8, 8, 9, 9, 10, 10, 0});
    for (int i = 0; i < 64; i++) {
        const int32_t m = 2 + int32_t(rng.next() % (R - 1u));
        std::vector<int32_t> p(m);
        p[0] = -1;
        for (int32_t r = 1; r < m; r++) p[r] = int32_t(rng.next() % uint32_t(r + 1)) - 1;
        topos.push_back(p);
    }

    uint32_t passed = 0;
    dim3 grid(kda_detail::DFS_VSLICES, KIMI_HEADS_TP6);
    for (const auto& par : topos) {
        KimiStepState hs{};
        hs.active_rows = uint32_t(par.size());
        for (size_t r = 0; r < par.size(); r++) hs.tree_parent[r] = par[r];
        CK(cudaMemcpyAsync(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice, st));
        for (uint32_t sl_mode = 0; sl_mode < 2; sl_mode++) {
            const uint32_t sb = sl_mode ? 0u : slots_base;
            const uint32_t so = sl_mode ? 0u : slots_opt;
            o0.poison(st); o1.poison(st);
            ab_dfs_base_kernel<<<grid, 128, kda_detail::dfs_smem_bytes(sb), st>>>(
                make_io(o0), make_out(o0), d_state, R, sb, o0.arr.p);
            ab_dfs_opt_kernel<<<grid, 256, kda_detail::dfs_smem_bytes(so), st>>>(
                make_io(o1), make_out(o1), d_state, R, so, o1.arr.p);
            CK(cudaStreamSynchronize(st));
            const size_t n = size_t(hs.active_rows) * W;
            bool ok = same_buf("y", o0.y, o1.y, n) &&
                      same_buf("bf16", o0.out, o1.out, n) &&
                      same_buf("fp8", o0.fp8, o1.fp8, n) &&
                      same_buf("scales", o0.sc, o1.sc, n / 32u) &&
                      same_buf("conv", o0.conv, o1.conv, 9u * n) &&
                      same_buf("log", o0.log, o1.log, size_t(hs.active_rows) * KIMI_HEADS_TP6 * KIMI_KDA_LOG_STRIDE,
                               KIMI_KDA_LOG_STRIDE, LOG_CMP);
            if (!ok) {
                std::fprintf(stderr, "FAIL parity M=%u replay=%u\n", hs.active_rows, sl_mode);
                return 1;
            }
            passed++;
        }
    }
    std::printf("[PASS] Tree-DFS exact 0-ULP parity: %u launches (with & without checkpoints)\n", passed);

    // 2. Commit-log parity + 69-layer timing
    const size_t state_l = size_t(KIMI_HEADS_TP6) * 16384u;
    const size_t log_l   = size_t(R) * KIMI_HEADS_TP6 * KIMI_KDA_LOG_STRIDE;
    const size_t conv_l  = size_t(R) * 9u * W;
    Dev<float> st_init, st0, st1, logs_all;
    Dev<uint16_t> ct_all, co0, co1;
    fill_f32(st_init, KDA_LAYERS * state_l, rng, -0.2f, 0.2f, st);
    st0.alloc(KDA_LAYERS * state_l);
    st1.alloc(KDA_LAYERS * state_l);
    fill_f32(logs_all, KDA_LAYERS * log_l, rng, -0.5f, 0.5f, st);
    fill_bf16(ct_all, KDA_LAYERS * conv_l, rng, -1.0f, 1.0f, st);
    co0.alloc(KDA_LAYERS * 9u * W);
    co1.alloc(KDA_LAYERS * 9u * W);

    KimiStepState hcs{};
    hcs.active_rows = 6u;
    hcs.accepted_count = 4u;
    for (uint32_t i = 0u; i < 4u; i++) hcs.accepted_path[i] = i;
    CK(cudaMemcpyAsync(d_state, &hcs, sizeof(hcs), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(st0.p, st_init.p, st_init.n * 4u, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(st1.p, st_init.p, st_init.n * 4u, cudaMemcpyDeviceToDevice, st));
    co0.poison(st); co1.poison(st);
    dim3 cg(4u, KIMI_HEADS_TP6, KDA_LAYERS);
    const size_t conv_out_l = 9u * W;
    ab_commit_base_kernel<<<cg, 128, 0, st>>>(
        logs_all.p, st0.p, bf(ct_all.p), bf(co0.p),
        log_l * 4u, state_l * 4u, conv_l * 2u, conv_out_l * 2u, KDA_LAYERS, d_state);
    ab_commit_opt_kernel<<<cg, 128, 0, st>>>(
        logs_all.p, st1.p, bf(ct_all.p), bf(co1.p),
        log_l * 4u, state_l * 4u, conv_l * 2u, conv_out_l * 2u, KDA_LAYERS, d_state);
    CK(cudaStreamSynchronize(st));
    if (!same_buf("commit state", st0, st1, st0.n) || !same_buf("commit conv", co0, co1, co0.n)) {
        std::fprintf(stderr, "FAIL commit-log parity\n");
        return 1;
    }
    std::printf("[PASS] 69-layer commit-log exact 0-ULP parity\n");

    // 3. Interleaved A/B timing (warm + cold single-layer, and 69-layer CUDA graph replay)
    L2Flusher fl;
    fl.init();

    struct BenchCase { const char* name; std::vector<int32_t> par; };
    const BenchCase bcases[] = {
        {"chain M=1",           {-1}},
        {"chain M=4",           {-1, 0, 1, 2}},
        {"chain M=6",           {-1, 0, 1, 2, 3, 4}},
        {"DSpark tree M=6",     {-1, 0, 1, 2, 3, 0}},
        {"chain M=8",           {-1, 0, 1, 2, 3, 4, 5, 6}},
        {"chain M=12",          {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}},
        {"chain M=16",          {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}},
        {"2-ckpt tree M=16",    {-1, 0, 1, 1, 3, 3, 2, 2, 0, 8, 8, 9, 9, 10, 10, 0}},
    };

    std::printf("\nSingle-layer A/B (base 128t vs opt 256t Split-Chain):\n");
    for (const auto& bc : bcases) {
        KimiStepState hs{};
        hs.active_rows = uint32_t(bc.par.size());
        for (size_t r = 0; r < bc.par.size(); r++) hs.tree_parent[r] = bc.par[r];
        CK(cudaMemcpyAsync(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));

        auto launch_one = [&](int v) {
            if (v == 0) {
                ab_dfs_base_kernel<<<grid, 128, kda_detail::dfs_smem_bytes(slots_base), st>>>(
                    make_io(o0), make_out(o0), d_state, R, slots_base, o0.arr.p);
            } else {
                ab_dfs_opt_kernel<<<grid, 256, kda_detail::dfs_smem_bytes(slots_opt), st>>>(
                    make_io(o1), make_out(o1), d_state, R, slots_opt, o1.arr.p);
            }
        };
        Stats warm[2], cold[2];
        time_ab(launch_one, runs, false, fl, st, warm);
        time_ab(launch_one, runs, true, fl, st, cold);
        std::printf("  %-18s warm  base %6.2f us [%5.2f..%5.2f]  opt %6.2f us [%5.2f..%5.2f]  delta %+6.2f%%\n",
                    bc.name, warm[0].med, warm[0].p25, warm[0].p75, warm[1].med, warm[1].p25, warm[1].p75,
                    100.0 * (warm[1].med - warm[0].med) / std::max(warm[0].med, 1e-3f));
        std::printf("  %-18s cold  base %6.2f us [%5.2f..%5.2f]  opt %6.2f us [%5.2f..%5.2f]  delta %+6.2f%%\n",
                    bc.name, cold[0].med, cold[0].p25, cold[0].p75, cold[1].med, cold[1].p25, cold[1].p75,
                    100.0 * (cold[1].med - cold[0].med) / std::max(cold[0].med, 1e-3f));
    }

    // 4. 69-layer full-step graph timing (distinct state per layer = real 69 MiB working set!)
    std::printf("\n69-layer CUDA Graph replay (real 69 MiB KDA state working set):\n");
    for (const int idx : {0, 2, 3, 6, 7}) {
        const auto& bc = bcases[idx];
        KimiStepState hs{};
        hs.active_rows = uint32_t(bc.par.size());
        for (size_t r = 0; r < bc.par.size(); r++) hs.tree_parent[r] = bc.par[r];
        CK(cudaMemcpyAsync(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));

        cudaGraphExec_t exec[2]{};
        for (int v = 0; v < 2; v++) {
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (uint32_t l = 0u; l < KDA_LAYERS; l++) {
                auto io = make_io(v ? o1 : o0);
                io.state          = st_init.p + size_t(l) * state_l;
                io.tree_log       = logs_all.p + size_t(l) * log_l;
                io.conv_tree_hist = bf(ct_all.p + size_t(l) * conv_l);
                if (v == 0) {
                    ab_dfs_base_kernel<<<grid, 128, kda_detail::dfs_smem_bytes(slots_base), st>>>(
                        io, make_out(o0), d_state, R, slots_base, o0.arr.p);
                } else {
                    ab_dfs_opt_kernel<<<grid, 256, kda_detail::dfs_smem_bytes(slots_opt), st>>>(
                        io, make_out(o1), d_state, R, slots_opt, o1.arr.p);
                }
            }
            cudaGraph_t g{};
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&exec[v], g, 0));
            CK(cudaGraphDestroy(g));
        }
        Stats gs[2];
        time_ab([&](int v) { CK(cudaGraphLaunch(exec[v], st)); }, runs, false, fl, st, gs);
        std::printf("  %-18s 69x   base %7.2f ms  opt %7.2f ms  delta %+6.2f%%\n",
                    bc.name, gs[0].med * 1e-3f, gs[1].med * 1e-3f,
                    100.0 * (gs[1].med - gs[0].med) / std::max(gs[0].med, 1e-3f));
        CK(cudaGraphExecDestroy(exec[0]));
        CK(cudaGraphExecDestroy(exec[1]));
    }

    // 5. 69-layer commit-log timing (accepted_count = 4)
    CK(cudaMemcpyAsync(d_state, &hcs, sizeof(hcs), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    Stats cs[2];
    time_ab([&](int v) {
        if (v == 0) {
            ab_commit_base_kernel<<<cg, 128, 0, st>>>(
                logs_all.p, st0.p, bf(ct_all.p), bf(co0.p),
                log_l * 4u, state_l * 4u, conv_l * 2u, conv_out_l * 2u, KDA_LAYERS, d_state);
        } else {
            ab_commit_opt_kernel<<<cg, 128, 0, st>>>(
                logs_all.p, st1.p, bf(ct_all.p), bf(co1.p),
                log_l * 4u, state_l * 4u, conv_l * 2u, conv_out_l * 2u, KDA_LAYERS, d_state);
        }
    }, runs, false, fl, st, cs);
    std::printf("\n69-layer commit-log (cnt=4): base %.2f ms  opt %.2f ms  delta %+6.2f%%\n",
                cs[0].med * 1e-3f, cs[1].med * 1e-3f,
                100.0 * (cs[1].med - cs[0].med) / std::max(cs[0].med, 1e-3f));

    cudaFree(d_state);
    CK(cudaStreamDestroy(st));
    return 0;
}
