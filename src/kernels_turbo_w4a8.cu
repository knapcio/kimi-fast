// kernels_turbo_w4a8.cu — Opt-in `--turbo` W4A8 dense decode path for Blackwell sm_121a.
//
//   * Boot quantizer: MXFP8 L1 tiles -> MXFP4 W4 tiles (E2M1 + UE8M0 / 32, see include/kimi_turbo.cuh).
//   * Decode GEMV (M = 1..16): mma.sync m16n8k32 kind::mxf8f6f4 with E4M3 activations x E2M1 weights.
//   * Exact W4 -> MXFP8 L1 expansion into a per-stream scratch for prefill kernels that read L1 tiles.
//   * Pointer registry: converted tensors keep their original MXFP8 pointers as lookup keys, so every
//     existing call site keeps passing LoadedLayer pointers and the launchers pick the W4 data.
#include "kimi_kernels.cuh"
#include "kimi_ptx.cuh"
#include "kimi_turbo.cuh"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <vector>

namespace kimi {

namespace {

__device__ __forceinline__ uint2 ld_evict_u2(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
    return v;
}

// Four E2M1 codes (one per byte, low nibble) -> four E4M3 bytes.
__device__ __forceinline__ uint32_t e2m1x4_to_e4m3x4(uint32_t nib) {
    const uint32_t c = nib & 0x07070707u;
    const uint32_t t = c | (c >> 4u);
    const uint32_t sel = (t & 0xFFu) | ((t >> 8u) & 0xFF00u);
    // Table bytes 0..7 = E4M3 of {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
    return __byte_perm(0x3C383000u, 0x4C484440u, sel) | ((nib & 0x08080808u) << 4u);
}

// ============================================================================
// 1. Boot quantizer: one thread per (row, 32-K block). 128 threads/CTA keeps all 130 registers spill-free.
// ============================================================================
__global__ __launch_bounds__(128)
void turbo_quant_l1_to_w4_kernel(const uint8_t* __restrict__ w8, const uint8_t* __restrict__ s8,
                                 uint8_t* __restrict__ w4, uint8_t* __restrict__ s4,
                                 uint32_t N, uint32_t K)
{
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= uint64_t(N) * KB) return;
    const uint32_t n  = uint32_t(idx / KB);
    const uint32_t kb = uint32_t(idx - uint64_t(n) * KB);
    const uint32_t g = n & 7u, p = kb >> 1u, half = kb & 1u;
    const uint64_t tile = uint64_t(n >> 3u) * P + p;

    const uint4* sp = reinterpret_cast<const uint4*>(w8 + tile * 512ull + g * 64u + half * 32u);
    const uint4 v0 = sp[0], v1 = sp[1];
    const uint32_t q8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    uint32_t words[4];
    s4[idx] = turbo_quant_block32(q8, s8[idx], words);
    // Lane t owns bytes [t*8, t*8 + 8) of row g; this block is word `half` of that pair.
    uint32_t* dst = reinterpret_cast<uint32_t*>(w4 + tile * 256ull + g * 32u + half * 4u);
#pragma unroll
    for (uint32_t t = 0u; t < 4u; t++) dst[t * 2u] = words[t];
}

// ============================================================================
// 2. Exact W4 -> MXFP8 L1 expansion: one thread per 16-byte L1 segment.
// ============================================================================
__global__ __launch_bounds__(256)
void turbo_expand_w4_to_l1_kernel(const uint8_t* __restrict__ w4, uint8_t* __restrict__ w8, uint64_t total_segs)
{
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_segs) return;
    const uint64_t tile = idx >> 5u;           // 32 segments (8 rows x 4) per 512-byte L1 tile
    const uint32_t g    = uint32_t(idx >> 2u) & 7u;
    const uint32_t seg  = uint32_t(idx) & 3u;  // L1 bytes [16*seg, 16*seg + 16) of row g
    const uint32_t blk  = seg >> 1u;
    const uint32_t t0   = seg & 1u;
    const uint8_t* src  = w4 + tile * 256ull + g * 32u + blk * 4u;
    const uint32_t wa = *reinterpret_cast<const uint32_t*>(src + t0 * 8u);
    const uint32_t wb = *reinterpret_cast<const uint32_t*>(src + (t0 | 2u) * 8u);
    uint4 out;
    out.x = e2m1x4_to_e4m3x4(wa);
    out.y = e2m1x4_to_e4m3x4(wa >> 4u);
    out.z = e2m1x4_to_e4m3x4(wb);
    out.w = e2m1x4_to_e4m3x4(wb >> 4u);
    *reinterpret_cast<uint4*>(w8 + tile * 512ull + g * 64u + seg * 16u) = out;
}

// ============================================================================
// 3. W4A8 decode GEMV (M = 1..16), multi-segment, split-K across WK warps.
//    Same activation fragments, scale handling and reduction order as kimi_mxfp8_gemv_q4_kernel;
//    each lane streams one 8-byte W4 word pair per 8x64 tile instead of 16 MXFP8 bytes + 2 shuffles.
// ============================================================================
struct W4SegPack {
    W4Seg    s[8];
    uint32_t row0[9];
    uint32_t num;
};

template <int MT, int WN, int WK, int KU, int OCC>
__global__ __launch_bounds__(WN * WK * 32, OCC)
void kimi_w4a8_gemv_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    W4SegPack segs,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    constexpr int ROWS_CTA = WN * 8 * MT;
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;

    __shared__ float sm_red[WK][16][ROWS_CTA + 4];

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t wi_n = warp % WN;
    const uint32_t wi_k = warp / WN;

    const uint32_t r_cta = blockIdx.x * ROWS_CTA;
    uint32_t si = 0u;
    while (si + 1u < segs.num && r_cta >= segs.row0[si + 1u]) si++;
    const uint8_t* W = segs.s[si].w4;
    const uint8_t* S = segs.s[si].s4;
    __nv_bfloat16* Y = segs.s[si].out;
    const uint32_t N = segs.s[si].N;
    const uint32_t n_cta = r_cta - segs.row0[si];
    if (n_cta >= N) return;

    const uint32_t n0 = n_cta + wi_n * 8u * MT;
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    const uint32_t p0 = (P * wi_k) / WK;
    const uint32_t p1 = (P * (wi_k + 1u)) / WK;
    const uint64_t pol = l2_evict_first_policy();

    float c[MT][4];
    const uint8_t* wrow[MT];
    const uint8_t* srow[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
        c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;
        uint32_t nr = n0 + 8u * i;
        nr = (nr < N) ? nr : 0u;
        wrow[i] = W + uint64_t(nr >> 3u) * (uint64_t(K) * 4u) + lane * 8u;
        srow[i] = S + uint64_t(min(nr + g, N - 1u)) * KB;
    }

    const uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    const bool live0 = (g < M);
    const bool live1 = (g + 8u < M);
    const bool odd   = (lane & 1u) != 0u;
    const uint8_t* arow0 = xq + uint64_t(live0 ? g : 0u) * K + off;
    const uint8_t* arow1 = xq + uint64_t(live1 ? (g + 8u) : 0u) * K + off;
    const uint8_t* srowa = xs + uint64_t(odd ? (live1 ? g + 8u : 0u) : (live0 ? g : 0u)) * KB;
    const bool slive = odd ? live1 : live0;

    uint2 ba[KU][MT], bb[KU][MT];
    auto load_w = [&](uint2 (&b)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u < p1) {
#pragma unroll
                for (int i = 0; i < MT; i++) b[u][i] = ld_evict_u2(wrow[i] + uint64_t(p + u) * 256u, pol);
            }
        }
    };

    auto compute = [&](const uint2 (&b)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u >= p1) break;
            const uint32_t kb0 = 2u * (p + u);
            const uint32_t kb1 = kb0 + 1u;
            const uint2 a0_0 = live0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + kb0 * 32u)) : make_uint2(0u, 0u);
            const uint2 a0_1 = live0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + kb1 * 32u)) : make_uint2(0u, 0u);
            const uint2 a1_0 = live1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb0 * 32u)) : make_uint2(0u, 0u);
            const uint2 a1_1 = live1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb1 * 32u)) : make_uint2(0u, 0u);
            const uint32_t sfap = slive ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srowa + kb0))) : 0x7F7Fu;
            const uint32_t sfa0 = sfap & 0xFFu;
            const uint32_t sfa1 = sfap >> 8u;
#pragma unroll
            for (int i = 0; i < MT; i++) {
                const uint32_t sfbp = uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb0)));
                uint32_t b00, b01, b10, b11;
                w4_word_to_b(b[u][i].x, b00, b01);
                w4_word_to_b(b[u][i].y, b10, b11);
                mma_a8w4_m16n8k32(c[i], a0_0.x, a1_0.x, a0_0.y, a1_0.y, b00, b01, sfa0, sfbp & 0xFFu);
                mma_a8w4_m16n8k32(c[i], a0_1.x, a1_1.x, a0_1.y, a1_1.y, b10, b11, sfa1, sfbp >> 8u);
            }
        }
    };

    if (p0 < p1) {
        load_w(ba, p0);
        uint32_t p = p0;
        for (; p + KU < p1; p += 2u * KU) {
            load_w(bb, p + KU);
            compute(ba, p);
            if (p + 2u * KU < p1) load_w(ba, p + 2u * KU);
            compute(bb, p + KU);
        }
        if (p < p1) compute(ba, p);
    }

#pragma unroll
    for (int i = 0; i < MT; i++) {
        const uint32_t col_base = wi_n * 8u * MT + i * 8u + 2u * t;
        if (live0) {
            sm_red[wi_k][g][col_base]      = c[i][0];
            sm_red[wi_k][g][col_base + 1u] = c[i][1];
        }
        if (live1) {
            sm_red[wi_k][g + 8u][col_base]      = c[i][2];
            sm_red[wi_k][g + 8u][col_base + 1u] = c[i][3];
        }
    }
    __syncthreads();

    const uint32_t total_out = M * ROWS_CTA;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        const uint32_t r = idx / ROWS_CTA;
        const uint32_t lc = idx - r * ROWS_CTA;
        const uint32_t col = n_cta + lc;
        if (col < N) {
            float sum = sm_red[0][r][lc];
#pragma unroll
            for (int k = 1; k < WK; k++) sum += sm_red[k][r][lc];
            Y[uint64_t(r) * N + col] = __float2bfloat16_rn(sum);
        }
    }
}

template <int MT, int WN, int WK, int KU, int OCC>
void launch_w4a8_chunk(const uint8_t* xq, const uint8_t* xs, const W4Seg* segs, uint32_t num_segs,
                       uint32_t K, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream)
{
    constexpr uint32_t ROWS_CTA = WN * 8 * MT;
    W4SegPack sp{};
    sp.num = num_segs;
    sp.row0[0] = 0u;
    for (uint32_t i = 0u; i < num_segs; i++) {
        sp.s[i] = segs[i];
        uint32_t next_r = sp.row0[i] + segs[i].N;
        if (i + 1u < num_segs) next_r = ((next_r + ROWS_CTA - 1u) / ROWS_CTA) * ROWS_CTA;
        sp.row0[i + 1u] = next_r;
    }
    const uint32_t total_n = sp.row0[num_segs];
    if (total_n == 0u) return;
    const uint32_t grid = (total_n + ROWS_CTA - 1u) / ROWS_CTA;
    kimi_w4a8_gemv_kernel<MT, WN, WK, KU, OCC><<<grid, WN * WK * 32, 0, stream>>>(
        xq, xs, sp, K, d_state, explicit_m);
}

using W4ChunkFn = void (*)(const uint8_t*, const uint8_t*, const W4Seg*, uint32_t, uint32_t,
                           const KimiStepState*, uint32_t, cudaStream_t);
struct W4Cfg {
    const char* name;
    W4ChunkFn   fn;
};
// Index 0 is the default for every decode shape: on GB10 (cold L2, M = 1/6/16) it is the fastest or within ~2%
// of the fastest config for kda_qkvg, o_proj and the TP6 MoE down/up projections (build/test_turbo_nvfp4).
// The WK=4 entries share the MXFP8 kernel's split-K order and are kept as 0-ULP parity references.
const W4Cfg kW4Cfgs[] = {
    {"MT1_WN1_WK8_KU2_OCC2",  &launch_w4a8_chunk<1, 1, 8, 2, 2>},
    {"MT1_WN1_WK8_KU4_OCC2",  &launch_w4a8_chunk<1, 1, 8, 4, 2>},
    {"MT1_WN1_WK16_KU4_OCC1", &launch_w4a8_chunk<1, 1, 16, 4, 1>},
    {"MT1_WN2_WK4_KU4_OCC2",  &launch_w4a8_chunk<1, 2, 4, 4, 2>},
    {"MT1_WN1_WK4_KU4_OCC4",  &launch_w4a8_chunk<1, 1, 4, 4, 4>},
    {"MT2_WN2_WK4_KU4_OCC2",  &launch_w4a8_chunk<2, 2, 4, 4, 2>},
};
constexpr int kNumW4Cfgs = int(sizeof(kW4Cfgs) / sizeof(kW4Cfgs[0]));

// ============================================================================
// 4. Registry and per-stream expansion scratch
// ============================================================================
struct TurboEntry {
    uintptr_t      kw;
    uintptr_t      ks;
    const uint8_t* w4;
    const uint8_t* s4;
    uint32_t       N;
    uint32_t       K;
};

std::vector<TurboEntry>& registry() {
    static std::vector<TurboEntry> r;
    return r;
}

struct StreamScratch {
    cudaStream_t st;
    uint8_t*     ptr;
    size_t       cap;
};

std::mutex& scratch_mutex() {
    static std::mutex m;
    return m;
}

std::vector<StreamScratch>& scratches() {
    static std::vector<StreamScratch> v;
    return v;
}

constexpr size_t kMinScratchBytes = 96ull << 20;

inline size_t align256(size_t v) { return (v + 255ull) & ~size_t(255); }

uint8_t* scratch_for_stream(cudaStream_t st, size_t need) {
    std::lock_guard<std::mutex> lk(scratch_mutex());
    StreamScratch* sc = nullptr;
    for (auto& s : scratches()) {
        if (s.st == st) { sc = &s; break; }
    }
    if (sc && sc->cap >= need) return sc->ptr;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        std::fprintf(stderr, "[turbo] cannot grow expansion scratch to %zu B while stream %p is capturing\n",
                     need, static_cast<void*>(st));
        return nullptr;
    }
    if (sc && sc->ptr) {
        cudaStreamSynchronize(st);  // the previous scratch may still be read by queued kernels
        cudaFree(sc->ptr);
        sc->ptr = nullptr;
        sc->cap = 0u;
    }
    const size_t cap = std::max(need, kMinScratchBytes);
    uint8_t* p = nullptr;
    if (cudaMalloc(&p, cap) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "[turbo] expansion scratch cudaMalloc(%zu) failed\n", cap);
        return nullptr;
    }
    if (sc) {
        sc->ptr = p;
        sc->cap = cap;
    } else {
        scratches().push_back({st, p, cap});
    }
    return p;
}

bool turbo_materialize_impl(const uint8_t** w, const uint8_t** s, const uint32_t* rows,
                            uint32_t count, uint32_t K, cudaStream_t stream)
{
    constexpr uint32_t kMax = 8u;
    if (count == 0u) return true;
    if (count > kMax) {
        std::fprintf(stderr, "[turbo] materialize: %u segments > %u\n", count, kMax);
        return false;
    }
    const uint8_t* w4[kMax] = {};
    const uint8_t* s4[kMax] = {};
    int kind[kMax] = {};
    size_t need = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        kind[i] = turbo_resolve(w[i], s[i], rows[i], K, &w4[i], &s4[i]);
        if (kind[i] < 0) {
            std::fprintf(stderr, "[turbo] materialize: misaligned turbo key w=%p s=%p rows=%u K=%u\n",
                         static_cast<const void*>(w[i]), static_cast<const void*>(s[i]), rows[i], K);
            return false;
        }
        if (kind[i] > 0) need += align256(size_t(rows[i]) * K);
    }
    if (need == 0u) return true;
    uint8_t* base = scratch_for_stream(stream, need);
    if (!base) return false;
    size_t off = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        if (kind[i] == 0) continue;
        if (!launch_turbo_expand_w4_to_l1(w4[i], base + off, rows[i], K, stream)) return false;
        w[i] = base + off;
        s[i] = s4[i];  // W4 scales share the MXFP8 [N][K/32] layout
        off += align256(size_t(rows[i]) * K);
    }
    return true;
}

}  // namespace

bool turbo_split_gemv_multi(const uint8_t* xq, const uint8_t* xs, const Fp8Seg* segs, uint32_t num_segs,
                            uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
                            const RdmaQuarterHook* rdma, cudaStream_t stream);

// ============================================================================
// Public API
// ============================================================================
bool turbo_active() { return !registry().empty(); }

int turbo_resolve(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K,
                  const uint8_t** w4, const uint8_t** s4)
{
    const auto& r = registry();
    if (r.empty() || !w) return 0;
    const uintptr_t p = reinterpret_cast<uintptr_t>(w);
    auto it = std::upper_bound(r.begin(), r.end(), p,
                               [](uintptr_t v, const TurboEntry& e) { return v < e.kw; });
    if (it == r.begin()) return 0;
    --it;
    if (p >= it->kw + uint64_t(it->N) * it->K) return 0;
    const uint64_t off = p - it->kw;
    if (K != it->K || (off % (8ull * K)) != 0ull) return -1;
    const uint64_t r0 = off / K;
    if (r0 + rows > it->N) return -1;
    if (reinterpret_cast<uintptr_t>(s) != it->ks + r0 * (K >> 5u)) return -1;
    *w4 = it->w4 + r0 * (K >> 1u);
    *s4 = it->s4 + r0 * (K >> 5u);
    return 1;
}

bool turbo_register(const uint8_t* key_w, const uint8_t* key_s, const uint8_t* w4, const uint8_t* s4,
                    uint32_t N, uint32_t K)
{
    if (!key_w || !key_s || !w4 || !s4 || N == 0u || (N & 7u) != 0u || K < 64u || (K & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(w4) & 15u) != 0u || (reinterpret_cast<uintptr_t>(s4) & 1u) != 0u) {
        return false;
    }
    auto& r = registry();
    const uintptr_t kw = reinterpret_cast<uintptr_t>(key_w);
    const uint64_t span = uint64_t(N) * K;
    for (const auto& e : r) {
        if (kw < e.kw + uint64_t(e.N) * e.K && e.kw < kw + span) return false;  // overlapping keys
    }
    r.push_back({kw, reinterpret_cast<uintptr_t>(key_s), w4, s4, N, K});
    std::sort(r.begin(), r.end(), [](const TurboEntry& a, const TurboEntry& b) { return a.kw < b.kw; });
    TurboHooks& h = turbo_hooks();
    h.materialize = &turbo_materialize_impl;
    h.resolve     = &turbo_resolve;
    h.split_gemv  = &turbo_split_gemv_multi;
    return true;
}

void turbo_clear_registry() {
    turbo_hooks() = TurboHooks{};
    registry().clear();
    std::lock_guard<std::mutex> lk(scratch_mutex());
    for (auto& s : scratches()) {
        if (s.ptr) cudaFree(s.ptr);
    }
    scratches().clear();
}

bool launch_turbo_quant_l1_to_w4(const uint8_t* w8, const uint8_t* s8, uint8_t* w4, uint8_t* s4,
                                 uint32_t N, uint32_t K, cudaStream_t stream)
{
    if (!w8 || !s8 || !w4 || !s4 || N == 0u || (N & 7u) != 0u || K < 64u || (K & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(w8) & 15u) != 0u || (reinterpret_cast<uintptr_t>(w4) & 3u) != 0u) {
        return false;
    }
    const uint64_t threads = uint64_t(N) * (K >> 5u);
    const uint64_t blocks = (threads + 127ull) / 128ull;
    if (blocks > 0x7FFFFFFFull) return false;
    turbo_quant_l1_to_w4_kernel<<<uint32_t(blocks), 128, 0, stream>>>(w8, s8, w4, s4, N, K);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_turbo_expand_w4_to_l1(const uint8_t* w4, uint8_t* w8, uint32_t N, uint32_t K, cudaStream_t stream)
{
    if (!w4 || !w8 || N == 0u || (N & 7u) != 0u || K < 64u || (K & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(w4) & 3u) != 0u || (reinterpret_cast<uintptr_t>(w8) & 15u) != 0u) {
        return false;
    }
    const uint64_t segs = uint64_t(N) * K / 16ull;
    const uint64_t blocks = (segs + 255ull) / 256ull;
    if (blocks > 0x7FFFFFFFull) return false;
    turbo_expand_w4_to_l1_kernel<<<uint32_t(blocks), 256, 0, stream>>>(w4, w8, segs);
    return cudaGetLastError() == cudaSuccess;
}

int turbo_w4a8_gemv_num_cfgs() { return kNumW4Cfgs; }

const char* turbo_w4a8_gemv_cfg_name(int cfg) {
    return (cfg >= 0 && cfg < kNumW4Cfgs) ? kW4Cfgs[cfg].name : "auto";
}

bool launch_w4a8_gemv_multi(const uint8_t* xq, const uint8_t* xs, const W4Seg* segs, uint32_t num_segs,
                            uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
                            cudaStream_t stream, int cfg)
{
    if (!xq || !xs || !segs || num_segs == 0u || K < 64u || (K & 63u) != 0u ||
        (!d_state && (explicit_m == 0u || explicit_m > KIMI_MAX_DECODE_M)) || explicit_m > KIMI_MAX_DECODE_M ||
        cfg >= kNumW4Cfgs) {
        std::fprintf(stderr, "[turbo] launch_w4a8_gemv_multi invalid args (num_segs=%u K=%u M=%u cfg=%d)\n",
                     num_segs, K, explicit_m, cfg);
        return false;
    }
    for (uint32_t i = 0u; i < num_segs; i++) {
        const W4Seg& sg = segs[i];
        if (!sg.w4 || !sg.s4 || !sg.out || sg.N == 0u || (sg.N & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(sg.w4) & 7u) != 0u || (reinterpret_cast<uintptr_t>(sg.s4) & 1u) != 0u) {
            std::fprintf(stderr, "[turbo] launch_w4a8_gemv_multi invalid seg[%u] (N=%u K=%u)\n", i, sg.N, K);
            return false;
        }
    }
    for (uint32_t off = 0u; off < num_segs; off += 8u) {
        const uint32_t n = std::min(num_segs - off, 8u);
        kW4Cfgs[cfg >= 0 ? cfg : 0].fn(xq, xs, segs + off, n, K, d_state, explicit_m, stream);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool turbo_split_gemv_multi(const uint8_t* xq, const uint8_t* xs, const Fp8Seg* segs, uint32_t num_segs,
                            uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
                            const RdmaQuarterHook* rdma, cudaStream_t stream)
{
    W4Seg  w4s[64];
    Fp8Seg f8s[64];
    uint32_t n4 = 0u, n8 = 0u;
    if (num_segs > 64u) return false;
    for (uint32_t i = 0u; i < num_segs; i++) {
        const uint8_t* w4 = nullptr;
        const uint8_t* s4 = nullptr;
        const int kind = turbo_resolve(segs[i].w, segs[i].s, segs[i].N, K, &w4, &s4);
        if (kind < 0) {
            std::fprintf(stderr, "[turbo] GEMV seg[%u] w=%p N=%u K=%u is a misaligned turbo key; skipping launch\n",
                         i, static_cast<const void*>(segs[i].w), segs[i].N, K);
            return true;
        }
        if (kind > 0) w4s[n4++] = {w4, s4, segs[i].out, segs[i].N};
        else          f8s[n8++] = segs[i];
    }
    if (n4 == 0u) return false;
    if (rdma && rdma->stage_buf) {
        std::fprintf(stderr, "[turbo] GEMV with RDMA quarter staging is not supported on W4 weights; skipping launch\n");
        return true;
    }
    launch_w4a8_gemv_multi(xq, xs, w4s, n4, K, d_state, explicit_m, stream);
    if (n8 > 0u) launch_mxfp8_gemv_multi(xq, xs, f8s, n8, K, d_state, explicit_m, rdma, stream, false);
    return true;
}

}  // namespace kimi
