// kda_wy_v7.cu — Sub-Block Shifted-Exponent WY Tensor-Core KDA Prefill (C=64, B_sub=16, Split-FP16 TC)
// Pre-Split FP16 (x = hi + lo / 2048, 22-bit mantissa precision -> rel_L2 <= 1e-5 even at g in [-5, 0])
// driving Blackwell sm_121a 100 TFLOP/s mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + ldmatrix.x4!
#include "kda_wy_v7.cuh"
#include "../include/kimi_ptx.cuh"
#include <math.h>
#if KIMI_PREFILL_KDA_L2
#include <algorithm>
#endif
#if KIMI_PREFILL_KDA_L2_CHECK
#include <cstdio>
#endif

#ifndef KIMI_PREFILL_KDA_SMEM_OPT
#define KIMI_PREFILL_KDA_SMEM_OPT 1
#endif
static_assert((KIMI_PREFILL_KDA_SMEM_OPT) == 0 || (KIMI_PREFILL_KDA_SMEM_OPT) == 1,
              "KIMI_PREFILL_KDA_SMEM_OPT must be 0 or 1");

namespace kimi_v7 {

size_t KdaWyScratch::total_bytes() {
    size_t n_tok  = size_t(KDA_WY_MAX_SUB) * KIMI_KDA_OUT_TP6;
    size_t n_rate = size_t(KDA_WY_MAX_SUB) * KIMI_HEADS_TP6;
    size_t n_chk  = size_t(KDA_WY_MAX_CHK) * KIMI_HEADS_TP6;
    size_t n_p    = n_chk * 64ull * 64ull;
    size_t n_eg   = n_chk * KIMI_HEAD_DIM;
    return (9ull * n_tok + n_rate + n_p + n_eg) * sizeof(float);
}

bool KdaWyScratch::alloc() {
    free();
    size_t n_tok  = size_t(KDA_WY_MAX_SUB) * KIMI_KDA_OUT_TP6;
    size_t n_rate = size_t(KDA_WY_MAX_SUB) * KIMI_HEADS_TP6;
    size_t n_chk  = size_t(KDA_WY_MAX_CHK) * KIMI_HEADS_TP6;
    size_t n_p    = n_chk * 64ull * 64ull;
    size_t n_eg   = n_chk * KIMI_HEAD_DIM;

    auto mk = [](float** p, size_t cnt) { return cudaMalloc(p, cnt * sizeof(float)) == cudaSuccess; };
    if (!mk(&q_prep, n_tok) || !mk(&k_prep, n_tok) || !mk(&v_prep, n_tok) ||
        !mk(&g_log, n_tok)  || !mk(&rate_prep, n_rate) ||
        !mk(&w_buf, n_tok)  || !mk(&u_buf, n_tok) || !mk(&p_buf, n_p) ||
        !mk(&k_dec, n_tok)  || !mk(&q_dec, n_tok) || !mk(&exp_g63, n_eg) ||
        !mk(&y_tmp, n_tok)) {
        free();
        return false;
    }
    return true;
}

void KdaWyScratch::free() {
    auto fr = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fr(q_prep); fr(k_prep); fr(v_prep); fr(g_log); fr(rate_prep);
    fr(w_buf); fr(u_buf); fr(p_buf); fr(k_dec); fr(q_dec); fr(exp_g63); fr(y_tmp);
}

#if KIMI_PREFILL_KDA_L2_CHECK
static constexpr size_t state_elems = KIMI_HEADS_TP6 * KIMI_HEAD_DIM * KIMI_HEAD_DIM;
static constexpr size_t hist_elems = 9u * KIMI_KDA_OUT_TP6;

static constexpr size_t counter_bytes = sizeof(float4);  // The inter64 state uses float4 loads and stores.

size_t KdaWyCheck::bytes(uint32_t rows) {
    return counter_bytes + (1 + KDA_WY_MAX_CKPTS) * (state_elems * 4 + hist_elems * 2)
         + size_t(rows) * KIMI_KDA_OUT_TP6 * 3 + size_t(rows) * (KIMI_KDA_OUT_TP6 / 32);
}

bool KdaWyCheck::alloc(uint32_t rows, uint32_t rank_id) {
    free();
    if (cudaMalloc(&diff, bytes(rows)) != cudaSuccess) return false;
    rank = rank_id;
    state = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(diff) + counter_bytes);
    hist = reinterpret_cast<__nv_bfloat16*>(state + (1 + KDA_WY_MAX_CKPTS) * state_elems);
    for (uint32_t i = 0; i < KDA_WY_MAX_CKPTS; ++i) {
        ck.state[i] = state + (1 + i) * state_elems;
        ck.conv[i] = hist + (1 + i) * hist_elems;
    }
    out = hist + (1 + KDA_WY_MAX_CKPTS) * hist_elems;
    fp8 = reinterpret_cast<uint8_t*>(out + size_t(rows) * KIMI_KDA_OUT_TP6);
    scales = fp8 + size_t(rows) * KIMI_KDA_OUT_TP6;
    return cudaMemset(diff, 0, sizeof(*diff)) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}

static __global__ void count_wy_diff(const uint8_t* a, const uint8_t* b, size_t n,
                                     unsigned long long* total) {
    unsigned count = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        count += a[i] != b[i];
    for (int delta = 16; delta; delta /= 2)
        count += __shfl_down_sync(0xffffffffu, count, delta);
    if ((threadIdx.x & 31u) == 0 && count) atomicAdd(total, (unsigned long long)count);
}

bool KdaWyCheck::compare(const void* ref, const void* got, size_t n, cudaStream_t stream) {
    count_wy_diff<<<128, 256, 0, stream>>>(static_cast<const uint8_t*>(ref),
        static_cast<const uint8_t*>(got), n, diff);
    return cudaGetLastError() == cudaSuccess;
}

bool KdaWyCheck::report(const char* phase) const {
    unsigned long long count = 0;
    bool ok = cudaMemcpy(&count, diff, sizeof(count), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (rank == 0 || count || !ok)
        std::fprintf(stderr, "[kda-l2-check] rank=%u %s steps=%llu byte_mismatches=%llu read_ok=%d\n",
                     rank, phase, steps, count, int(ok));
    return ok;
}

void KdaWyCheck::free() {
    if (diff) {
        if (steps) report("teardown");
        cudaFree(diff);
    }
    *this = {};
}
#endif

namespace {

static constexpr float SPLIT_F16_SCALE     = 2048.0f;
static constexpr float SPLIT_F16_INV_SCALE = 1.0f / 2048.0f;

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ void split_f16(float x, __half& hi, __half& lo) {
    __half h = __float2half_rn(x);
    hi = h;
    lo = __float2half_rn((x - __half2float(h)) * SPLIT_F16_SCALE);
}

__device__ __forceinline__ void split_f16x2(float x0, float x1, __half* dst_hi, __half* dst_lo) {
    uint32_t h01 = kimi::f32x2_to_f16x2(x0, x1);
    *reinterpret_cast<uint32_t*>(dst_hi) = h01;
    const __half2* h2 = reinterpret_cast<const __half2*>(&h01);
    float r0 = (x0 - __half2float(h2->x)) * SPLIT_F16_SCALE;
    float r1 = (x1 - __half2float(h2->y)) * SPLIT_F16_SCALE;
    *reinterpret_cast<uint32_t*>(dst_lo) = kimi::f32x2_to_f16x2(r0, r1);
}

__device__ __forceinline__ void kda_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void kda_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void kda_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}

// ============================================================================
// Step 0A: 16-Row Sliding-Window Conv1d + SiLU + L2-RMS + Log-Decay + Rate
// ============================================================================
__global__ __launch_bounds__(128, 4)
void kda_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ q_raw_base,
    const __nv_bfloat16* __restrict__ k_raw_base,
    const __nv_bfloat16* __restrict__ v_raw_base,
    const __nv_bfloat16* __restrict__ fb_raw_sub,
    const __nv_bfloat16* __restrict__ b_raw_sub,
    const __nv_bfloat16* __restrict__ conv_q,
    const __nv_bfloat16* __restrict__ conv_k,
    const __nv_bfloat16* __restrict__ conv_v,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ conv_hist_q,
    const __nv_bfloat16* __restrict__ conv_hist_k,
    const __nv_bfloat16* __restrict__ conv_hist_v,
    float* __restrict__ q_prep,
    float* __restrict__ k_prep,
    float* __restrict__ v_prep,
    float* __restrict__ g_log,
    float* __restrict__ rate_prep,
    uint32_t tok_off,
    uint32_t M_sub)
{
    uint32_t h  = blockIdx.x;
    uint32_t r0 = blockIdx.y * 8u;
    if (r0 >= M_sub || h >= KIMI_HEADS_TP6) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ch   = h * KIMI_HEAD_DIM + tid;

    __shared__ float sm_red[2][4];
    __shared__ float sm_q_inv;
    __shared__ float sm_k_inv;

    uint2 cq2 = *reinterpret_cast<const uint2*>(conv_q + uint64_t(ch) * 4u);
    uint2 ck2 = *reinterpret_cast<const uint2*>(conv_k + uint64_t(ch) * 4u);
    uint2 cv2 = *reinterpret_cast<const uint2*>(conv_v + uint64_t(ch) * 4u);
    const __nv_bfloat16* cq = reinterpret_cast<const __nv_bfloat16*>(&cq2);
    const __nv_bfloat16* ck = reinterpret_cast<const __nv_bfloat16*>(&ck2);
    const __nv_bfloat16* cv = reinterpret_cast<const __nv_bfloat16*>(&cv2);
    float cq0 = __bfloat162float(cq[0]), cq1 = __bfloat162float(cq[1]), cq2f = __bfloat162float(cq[2]), cq3 = __bfloat162float(cq[3]);
    float ck0 = __bfloat162float(ck[0]), ck1 = __bfloat162float(ck[1]), ck2f = __bfloat162float(ck[2]), ck3 = __bfloat162float(ck[3]);
    float cv0 = __bfloat162float(cv[0]), cv1 = __bfloat162float(cv[1]), cv2f = __bfloat162float(cv[2]), cv3 = __bfloat162float(cv[3]);
    float dtb = dt_bias[ch];
    float exp_a = expf(a_log[h]);

    auto fetch_tap = [&](const __nv_bfloat16* raw, const __nv_bfloat16* hist, int32_t src_r) -> float {
        if (src_r >= 0) return __bfloat162float(raw[uint64_t(src_r) * KIMI_KDA_OUT_TP6 + ch]);
        return __bfloat162float(hist[uint64_t(3 + src_r) * KIMI_KDA_OUT_TP6 + ch]);
    };

    int32_t g_r0 = int32_t(tok_off + r0);
    float hq0 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 3);
    float hq1 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 2);
    float hq2 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 1);
    float hk0 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 3);
    float hk1 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 2);
    float hk2 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 1);
    float hv0 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 3);
    float hv1 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 2);
    float hv2 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 1);

    uint32_t r1 = min(M_sub, r0 + 8u);
    for (uint32_t r = r0; r < r1; r++) {
        uint64_t idx  = uint64_t(r) * KIMI_KDA_OUT_TP6 + ch;
        uint64_t gidx = uint64_t(tok_off + r) * KIMI_KDA_OUT_TP6 + ch;
        float rq = __bfloat162float(q_raw_base[gidx]);
        float rk = __bfloat162float(k_raw_base[gidx]);
        float rv = __bfloat162float(v_raw_base[gidx]);

        float qv = silu_f32(fmaf(hq0, cq0, fmaf(hq1, cq1, fmaf(hq2, cq2f, rq * cq3))));
        float kv = silu_f32(fmaf(hk0, ck0, fmaf(hk1, ck1, fmaf(hk2, ck2f, rk * ck3))));
        float vv = silu_f32(fmaf(hv0, cv0, fmaf(hv1, cv1, fmaf(hv2, cv2f, rv * cv3))));

        hq0 = hq1; hq1 = hq2; hq2 = rq;
        hk0 = hk1; hk1 = hk2; hk2 = rk;
        hv0 = hv1; hv1 = hv2; hv2 = rv;

        float qsq = kimi::warp_sum_f32(qv * qv);
        float ksq = kimi::warp_sum_f32(kv * kv);
        if (lane == 0u) {
            sm_red[0][warp] = qsq;
            sm_red[1][warp] = ksq;
        }
        __syncthreads();
        if (warp == 0u) {
            float tq = kimi::warp_sum_f32((lane < 4u) ? sm_red[0][lane] : 0.0f);
            float tk = kimi::warp_sum_f32((lane < 4u) ? sm_red[1][lane] : 0.0f);
            if (lane == 0u) {
                sm_q_inv = rsqrtf(tq * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f));
                sm_k_inv = rsqrtf(tk * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f)) * kimi::INV_SQRT128;
            }
        }
        __syncthreads();
        float q_inv = sm_q_inv;
        float k_inv = sm_k_inv;

        float fb = __bfloat162float(fb_raw_sub[idx]) + dtb;
        float dec_log = (1.0f / (1.0f + __expf(-(fb * exp_a)))) * KIMI_GATE_LB;

        q_prep[idx] = qv * q_inv * (1.0f / 128.0f);
        k_prep[idx] = kv * k_inv;
        v_prep[idx] = vv;
        g_log[idx]  = dec_log;

        if (tid == 0u) {
            rate_prep[uint64_t(r) * KIMI_HEADS_TP6 + h] =
                1.0f / (1.0f + __expf(-__bfloat162float(b_raw_sub[uint64_t(r) * KIMI_HEADS_TP6 + h])));
        }
    }
}

__global__ __launch_bounds__(256, 4)
void kda_wy_update_conv_hist_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    __nv_bfloat16* __restrict__ conv_hist_q,
    __nv_bfloat16* __restrict__ conv_hist_k,
    __nv_bfloat16* __restrict__ conv_hist_v,
    uint32_t M_sub)
{
    uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= KIMI_KDA_OUT_TP6) return;

    auto get_last = [&](const __nv_bfloat16* raw, const __nv_bfloat16* hist, int32_t src_r) -> __nv_bfloat16 {
        __nv_bfloat16 v = (src_r >= 0)
            ? raw[uint64_t(src_r) * KIMI_KDA_OUT_TP6 + ch]
            : hist[uint64_t(3 + src_r) * KIMI_KDA_OUT_TP6 + ch];
        return __float2bfloat16_rn(__bfloat162float(v));
    };

    __nv_bfloat16 nq0 = get_last(q_raw, conv_hist_q, int32_t(M_sub) - 3);
    __nv_bfloat16 nq1 = get_last(q_raw, conv_hist_q, int32_t(M_sub) - 2);
    __nv_bfloat16 nq2 = get_last(q_raw, conv_hist_q, int32_t(M_sub) - 1);
    __nv_bfloat16 nk0 = get_last(k_raw, conv_hist_k, int32_t(M_sub) - 3);
    __nv_bfloat16 nk1 = get_last(k_raw, conv_hist_k, int32_t(M_sub) - 2);
    __nv_bfloat16 nk2 = get_last(k_raw, conv_hist_k, int32_t(M_sub) - 1);
    __nv_bfloat16 nv0 = get_last(v_raw, conv_hist_v, int32_t(M_sub) - 3);
    __nv_bfloat16 nv1 = get_last(v_raw, conv_hist_v, int32_t(M_sub) - 2);
    __nv_bfloat16 nv2 = get_last(v_raw, conv_hist_v, int32_t(M_sub) - 1);

    conv_hist_q[0u * KIMI_KDA_OUT_TP6 + ch] = nq0;
    conv_hist_q[1u * KIMI_KDA_OUT_TP6 + ch] = nq1;
    conv_hist_q[2u * KIMI_KDA_OUT_TP6 + ch] = nq2;
    conv_hist_k[0u * KIMI_KDA_OUT_TP6 + ch] = nk0;
    conv_hist_k[1u * KIMI_KDA_OUT_TP6 + ch] = nk1;
    conv_hist_k[2u * KIMI_KDA_OUT_TP6 + ch] = nk2;
    conv_hist_v[0u * KIMI_KDA_OUT_TP6 + ch] = nv0;
    conv_hist_v[1u * KIMI_KDA_OUT_TP6 + ch] = nv1;
    conv_hist_v[2u * KIMI_KDA_OUT_TP6 + ch] = nv2;
}

// ============================================================================
// Step 1: 100% Parallel Intra-Chunk Sub-Block Shifted-Exponent WY Factorization!
//   Uses Pre-Split FP16 (mma_m16n8k16_f16 + ldmatrix.x4 / ldmatrix.x4.trans -> 2x TC throughput!)
//   + 8-warp simultaneous A & P off-diag + 4x4 block-triangular T = (I+A)^{-1}
//   SMEM: 93,440 B (91.25 KB <= 99 KB opt-in)
// ============================================================================
struct alignas(128) WyIntraSmem {
    union {
        float G[64][132];             // 33,792 B (cumulative log-decay <= 0)
        struct {
            __half B_hi[64][128];     // 16,384 B (XOR-swizzled seg ^ (r & 7))
            __half B_lo[64][128];     // 16,384 B
        } b;
    } g;
    union {
        float A[64][68];              // 17,408 B
        struct {
            __half T_hi[64][64];      //  8,192 B (XOR-swizzled seg ^ (r & 3))
            __half T_lo[64][64];      //  8,192 B
        } th;
    } a;
    float T[64][68];                  // 17,408 B
    union {
        struct {
            float f0[16][128];        //  8,192 B
            float f1[16][128];        //  8,192 B
            float f2[16][128];        //  8,192 B
        } f;
        struct {
            __half kr_hi[16][128];    //  4,096 B (XOR-swizzled seg ^ (r & 7))
            __half kr_lo[16][128];    //  4,096 B
            __half kc_hi[16][128];    //  4,096 B
            __half kc_lo[16][128];    //  4,096 B
            __half qr_hi[16][128];    //  4,096 B
            __half qr_lo[16][128];    //  4,096 B
        } h;
    } buf;
    float rate[64];                   //    256 B
};
static_assert(sizeof(WyIntraSmem) <= 98304u, "WyIntraSmem must fit inside GB10 99 KB opt-in SMEM");

// With KIMI_PREFILL_KDA_SMEM_OPT=1 the library launches kda_wy_intra_chunk_opt_kernel instead; this kernel stays for
// the A/B instances (test_kda_ab_inst.cu), so its unused-function warning is suppressed in that build only.
#if KIMI_PREFILL_KDA_SMEM_OPT
#pragma nv_diag_suppress 177
#endif
__global__ __launch_bounds__(256, 1)
void kda_wy_intra_chunk_kernel(
    const float* __restrict__ q_prep,
    const float* __restrict__ k_prep,
    const float* __restrict__ v_prep,
    const float* __restrict__ g_log,
    const float* __restrict__ rate_prep,
    float* __restrict__ w_buf,
    float* __restrict__ u_buf,
    float* __restrict__ p_buf,
    float* __restrict__ k_dec,
    float* __restrict__ q_dec,
    float* __restrict__ exp_g63,
    uint32_t M_sub,
    uint32_t num_chunks)
{
    uint32_t c = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (c >= num_chunks || h >= KIMI_HEADS_TP6) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    WyIntraSmem& sm = *reinterpret_cast<WyIntraSmem*>(smem_raw);

    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;  // 0..7
    uint32_t lane  = tid & 31u;
    uint32_t g     = lane >> 2u; // 0..7
    uint32_t t     = lane & 3u;  // 0..3
    uint32_t lm_id = lane >> 3u; // 0..3
    uint32_t lm_r  = lane & 7u;  // 0..7

    uint32_t r0 = c * KDA_WY_CHUNK;
    uint32_t Lc = (r0 + KDA_WY_CHUNK <= M_sub) ? KDA_WY_CHUNK : (M_sub - r0);
    uint32_t h_off = h * KIMI_HEAD_DIM;
    uint64_t ch_idx = uint64_t(c) * KIMI_HEADS_TP6 + h;

    float* p_dst  = p_buf   + ch_idx * (64ull * 64ull);
    float* w_dst  = w_buf   + ch_idx * (64ull * 128ull);
    float* u_dst  = u_buf   + ch_idx * (64ull * 128ull);
    float* kd_dst = k_dec   + ch_idx * (64ull * 128ull);
    float* qd_dst = q_dec   + ch_idx * (64ull * 128ull);
    float* eg_dst = exp_g63 + ch_idx * 128ull;

    // 1. Load rates & compute cumulative log-decay sm.g.G[r][i] <= 0 + exp_G63,
    //    then ALL 256 threads compute Q_dec & K_dec in parallel!
    if (tid < 64u) {
        sm.rate[tid] = (tid < Lc) ? rate_prep[uint64_t(r0 + tid) * KIMI_HEADS_TP6 + h] : 0.0f;
    }
    if (tid < 128u) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < 64u; r++) {
            float gl = (r < Lc) ? g_log[uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + tid] : 0.0f;
            acc += gl;
            sm.g.G[r][tid] = acc;
        }
        eg_dst[tid] = __expf(acc);
    }
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        sm.a.A[idx >> 6u][idx & 63u] = 0.0f;
        p_dst[idx] = 0.0f;
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 8192u; idx += 256u) {
        uint32_t r = idx >> 7u;
        uint32_t i = idx & 127u;
        if (r < Lc) {
            uint64_t gi = uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + i;
            float gr = sm.g.G[r][i];
            float g_last = sm.g.G[63u][i];
            qd_dst[idx] = q_prep[gi] * __expf(gr);
            kd_dst[idx] = k_prep[gi] * __expf(g_last - gr);
        } else {
            qd_dst[idx] = 0.0f;
            kd_dst[idx] = 0.0f;
        }
    }

    // 2A. 4 Diagonal 16x16 sub-blocks (bi == bj): 16 half-warps (1 row tr/half-warp, 8 cols/thread, G/k/q cached in regs!)
    for (uint32_t b = 0u; b < 4u; b++) {
        uint32_t bi = b * 16u;
        if (bi >= Lc) break;
        for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
            uint32_t r = idx >> 7u;
            uint32_t i = idx & 127u;
            uint32_t gr = bi + r;
            if (gr < Lc) {
                uint64_t gi = uint64_t(r0 + gr) * KIMI_KDA_OUT_TP6 + h_off + i;
                sm.buf.f.f0[r][i] = k_prep[gi];
                sm.buf.f.f2[r][i] = q_prep[gi];
            } else {
                sm.buf.f.f0[r][i] = 0.0f;
                sm.buf.f.f2[r][i] = 0.0f;
            }
        }
        __syncthreads();

        uint32_t tr    = tid >> 4u;
        uint32_t hl    = tid & 15u;
        uint32_t d0    = hl << 3u;
        uint32_t rr    = bi + tr;
        uint32_t hmask = (tr & 1u) ? 0xFFFF0000u : 0x0000FFFFu;
        if (rr < Lc) {
            float4 g4a = *reinterpret_cast<const float4*>(&sm.g.G[rr][d0]);
            float4 g4b = *reinterpret_cast<const float4*>(&sm.g.G[rr][d0 + 4u]);
            float4 k4a = *reinterpret_cast<const float4*>(&sm.buf.f.f0[tr][d0]);
            float4 k4b = *reinterpret_cast<const float4*>(&sm.buf.f.f0[tr][d0 + 4u]);
            float4 q4a = *reinterpret_cast<const float4*>(&sm.buf.f.f2[tr][d0]);
            float4 q4b = *reinterpret_cast<const float4*>(&sm.buf.f.f2[tr][d0 + 4u]);
            float gr[8] = {g4a.x, g4a.y, g4a.z, g4a.w, g4b.x, g4b.y, g4b.z, g4b.w};
            float kr[8] = {k4a.x, k4a.y, k4a.z, k4a.w, k4b.x, k4b.y, k4b.z, k4b.w};
            float qr[8] = {q4a.x, q4a.y, q4a.z, q4a.w, q4b.x, q4b.y, q4b.z, q4b.w};
            float rate_r = sm.rate[rr];

            for (uint32_t sr = 0u; sr <= tr; sr++) {
                uint32_t cc = bi + sr;
                float4 gc4a = *reinterpret_cast<const float4*>(&sm.g.G[cc][d0]);
                float4 gc4b = *reinterpret_cast<const float4*>(&sm.g.G[cc][d0 + 4u]);
                float4 kc4a = *reinterpret_cast<const float4*>(&sm.buf.f.f0[sr][d0]);
                float4 kc4b = *reinterpret_cast<const float4*>(&sm.buf.f.f0[sr][d0 + 4u]);
                float gc[8] = {gc4a.x, gc4a.y, gc4a.z, gc4a.w, gc4b.x, gc4b.y, gc4b.z, gc4b.w};
                float kc[8] = {kc4a.x, kc4a.y, kc4a.z, kc4a.w, kc4b.x, kc4b.y, kc4b.z, kc4b.w};
                float d_kk = 0.0f, d_qk = 0.0f;
#pragma unroll
                for (uint32_t z = 0u; z < 8u; z++) {
                    float ks = kc[z] * __expf(gr[z] - gc[z]);
                    if (tr > sr) d_kk = fmaf(kr[z], ks, d_kk);
                    d_qk = fmaf(qr[z], ks, d_qk);
                }
#pragma unroll
                for (uint32_t off = 8u; off > 0u; off >>= 1u) {
                    d_qk += __shfl_xor_sync(hmask, d_qk, off);
                    if (tr > sr) d_kk += __shfl_xor_sync(hmask, d_kk, off);
                }
                if (hl == 0u) {
                    p_dst[rr * 64u + cc] = d_qk;
                    if (tr > sr) sm.a.A[rr][cc] = rate_r * d_kk;
                }
            }
        }
        __syncthreads();
    }

    // 2B. 6 Strictly Lower Off-Diagonal 16x16 sub-blocks via Pre-Split FP16 TC (mma_m16n8k16_f16)!
    //     Row blocks bi = 16, 32, 48 reuse kr/qr across all bj < bi (-44% expf & split_f16!)
    for (uint32_t bi = 16u; bi < 64u; bi += 16u) {
        if (bi >= Lc) break;

        for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
            uint32_t r       = idx >> 7u;
            uint32_t i       = idx & 127u;
            uint32_t seg     = i >> 3u;
            uint32_t swz_col = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
            float anc        = sm.g.G[bi][i];
            uint32_t gr_r    = bi + r;
            float vk = 0.0f, vq = 0.0f;
            if (gr_r < Lc) {
                uint64_t gi = uint64_t(r0 + gr_r) * KIMI_KDA_OUT_TP6 + h_off + i;
                float ex_r  = __expf(sm.g.G[gr_r][i] - anc);
                vk = k_prep[gi] * ex_r;
                vq = q_prep[gi] * ex_r;
            }
            split_f16(vk, sm.buf.h.kr_hi[r][swz_col], sm.buf.h.kr_lo[r][swz_col]);
            split_f16(vq, sm.buf.h.qr_hi[r][swz_col], sm.buf.h.qr_lo[r][swz_col]);
        }

        for (uint32_t bj = 0u; bj < bi; bj += 16u) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                uint32_t r       = idx >> 7u;
                uint32_t i       = idx & 127u;
                uint32_t seg     = i >> 3u;
                uint32_t swz_col = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
                float anc        = sm.g.G[bi][i];
                uint32_t gr_c    = bj + r;
                float vc = (gr_c < Lc)
                    ? (k_prep[uint64_t(r0 + gr_c) * KIMI_KDA_OUT_TP6 + h_off + i] * __expf(anc - sm.g.G[gr_c][i]))
                    : 0.0f;
                split_f16(vc, sm.buf.h.kc_hi[r][swz_col], sm.buf.h.kc_lo[r][swz_col]);
            }
            __syncthreads();

            uint32_t is_p  = warp >> 2u;
            uint32_t khalf = (warp >> 1u) & 1u;
            uint32_t n0    = (warp & 1u) * 8u;
            const __half (*r_hi)[128] = is_p ? sm.buf.h.qr_hi : sm.buf.h.kr_hi;
            const __half (*r_lo)[128] = is_p ? sm.buf.h.qr_lo : sm.buf.h.kr_lo;

            float d_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t ar = (lm_id & 1u) * 8u + lm_r;
            uint32_t br = n0 + lm_r;
            uint32_t k_base = khalf * 4u;
#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; kk++) {
                uint32_t s_lo  = (k_base + kk) * 2u;
                uint32_t a_seg = s_lo + (lm_id >> 1u);
                uint32_t b_seg = s_lo + (lm_id & 1u);
                uint32_t ahi[4], alo[4], bhi[4], blo[4];
                kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &r_hi[ar][(a_seg ^ (ar & 7u)) << 3u]);
                kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &r_lo[ar][(a_seg ^ (ar & 7u)) << 3u]);
                kda_ldmatrix_x4(bhi[0], bhi[1], bhi[2], bhi[3], &sm.buf.h.kc_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                kda_ldmatrix_x4(blo[0], blo[1], blo[2], blo[3], &sm.buf.h.kc_lo[br][(b_seg ^ (br & 7u)) << 3u]);
                kimi::mma_m16n8k16_f16(d_hi, ahi, bhi);
                kimi::mma_m16n8k16_f16(d_lo, ahi, blo);
                kimi::mma_m16n8k16_f16(d_lo, alo, bhi);
            }
            uint32_t slot_base = (is_p * 2u + khalf) * 16u;
            sm.T[slot_base + g][n0 + 2u * t]           = fmaf(d_lo[0], SPLIT_F16_INV_SCALE, d_hi[0]);
            sm.T[slot_base + g][n0 + 2u * t + 1u]      = fmaf(d_lo[1], SPLIT_F16_INV_SCALE, d_hi[1]);
            sm.T[slot_base + g + 8u][n0 + 2u * t]      = fmaf(d_lo[2], SPLIT_F16_INV_SCALE, d_hi[2]);
            sm.T[slot_base + g + 8u][n0 + 2u * t + 1u] = fmaf(d_lo[3], SPLIT_F16_INV_SCALE, d_hi[3]);
            __syncthreads();

            {
                uint32_t rr = tid >> 4u;
                uint32_t cc = tid & 15u;
                float a_val = sm.T[rr][cc] + sm.T[16u + rr][cc];
                float p_val = sm.T[32u + rr][cc] + sm.T[48u + rr][cc];
                sm.a.A[bi + rr][bj + cc] = sm.rate[bi + rr] * a_val;
                p_dst[(bi + rr) * 64u + bj + cc] = p_val;
            }
            __syncthreads();
        }
    }

    // 3. Exact 4x4 Block-Triangular Solve: T = (I + A)^{-1} in SMEM FP32
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) sm.T[idx >> 6u][idx & 63u] = 0.0f;
    __syncthreads();
    if (tid < 64u) {
        uint32_t blk  = tid >> 4u;
        uint32_t col  = tid & 15u;
        uint32_t base = blk * 16u;
        sm.T[base + col][base + col] = 1.0f;
        for (uint32_t row = col + 1u; row < 16u; row++) {
            float s = 0.0f;
            for (uint32_t m = col; m < row; m++) {
                s = fmaf(sm.a.A[base + row][base + m], sm.T[base + m][base + col], s);
            }
            sm.T[base + row][base + col] = -s;
        }
    }
    __syncthreads();

    {
        uint32_t rr = tid >> 4u;
        uint32_t cc = tid & 15u;

        float m10 = 0.0f, m21 = 0.0f, m32 = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; k++) {
            m10 = fmaf(sm.a.A[16u + rr][k],       sm.T[k][cc],             m10);
            m21 = fmaf(sm.a.A[32u + rr][16u + k], sm.T[16u + k][16u + cc], m21);
            m32 = fmaf(sm.a.A[48u + rr][32u + k], sm.T[32u + k][32u + cc], m32);
        }
        sm.buf.f.f0[rr][cc] = -m10;
        sm.buf.f.f1[rr][cc] = -m21;
        sm.buf.f.f2[rr][cc] = -m32;
        __syncthreads();

        float t10 = 0.0f, t21 = 0.0f, t32 = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; k++) {
            t10 = fmaf(sm.T[16u + rr][16u + k], sm.buf.f.f0[k][cc], t10);
            t21 = fmaf(sm.T[32u + rr][32u + k], sm.buf.f.f1[k][cc], t21);
            t32 = fmaf(sm.T[48u + rr][48u + k], sm.buf.f.f2[k][cc], t32);
        }
        sm.T[16u + rr][cc]       = t10;
        sm.T[32u + rr][16u + cc] = t21;
        sm.T[48u + rr][32u + cc] = t32;
        __syncthreads();

        float m20 = 0.0f, m31 = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; k++) {
            m20 = fmaf(sm.a.A[32u + rr][k],       sm.T[k][cc],             m20);
            m20 = fmaf(sm.a.A[32u + rr][16u + k], sm.T[16u + k][cc],       m20);
            m31 = fmaf(sm.a.A[48u + rr][16u + k], sm.T[16u + k][16u + cc], m31);
            m31 = fmaf(sm.a.A[48u + rr][32u + k], sm.T[32u + k][16u + cc], m31);
        }
        sm.buf.f.f0[rr][cc] = -m20;
        sm.buf.f.f1[rr][cc] = -m31;
        __syncthreads();

        float t20 = 0.0f, t31 = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; k++) {
            t20 = fmaf(sm.T[32u + rr][32u + k], sm.buf.f.f0[k][cc], t20);
            t31 = fmaf(sm.T[48u + rr][48u + k], sm.buf.f.f1[k][cc], t31);
        }
        sm.T[32u + rr][cc]       = t20;
        sm.T[48u + rr][16u + cc] = t31;
        __syncthreads();

        float m30 = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; k++) {
            m30 = fmaf(sm.a.A[48u + rr][k],       sm.T[k][cc],       m30);
            m30 = fmaf(sm.a.A[48u + rr][16u + k], sm.T[16u + k][cc], m30);
            m30 = fmaf(sm.a.A[48u + rr][32u + k], sm.T[32u + k][cc], m30);
        }
        sm.buf.f.f0[rr][cc] = -m30;
        __syncthreads();

        float t30 = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; k++) {
            t30 = fmaf(sm.T[48u + rr][48u + k], sm.buf.f.f0[k][cc], t30);
        }
        sm.T[48u + rr][cc] = t30;
    }
    __syncthreads();

    // 4. Pre-split T[64][64] ONCE into XOR-swizzled sm.a.th.{T_hi, T_lo} (reusing sm.a.A!)
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        uint32_t r = idx >> 6u;
        uint32_t c_ = idx & 63u;
        uint32_t seg = c_ >> 3u;
        uint32_t swz = ((seg ^ (r & 3u)) << 3u) | (c_ & 7u);
        split_f16(sm.T[r][c_], sm.a.th.T_hi[r][swz], sm.a.th.T_lo[r][swz]);
    }
    // Pre-split B_k = rate * K * exp(G) into XOR-swizzled sm.g.b.{B_hi, B_lo} (reading sm.g.G before overwrite!)
    // Read into registers first (8192 / 256 = 32 floats/thread -> wait: stage in 2x4096 or read G[r][i] in place safely!)
    // Since G[64][132] is 33,792 B and B_hi[64][128]+B_lo[64][128] is 32,768 B, read G -> regs (32 floats) -> sync -> write B_hi/lo!
    float bk_reg[32];
#pragma unroll
    for (uint32_t z = 0u; z < 32u; z++) {
        uint32_t idx = tid + z * 256u;
        uint32_t r = idx >> 7u;
        uint32_t i = idx & 127u;
        bk_reg[z] = (r < Lc)
            ? (sm.rate[r] * k_prep[uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + i] * __expf(sm.g.G[r][i]))
            : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t z = 0u; z < 32u; z++) {
        uint32_t idx = tid + z * 256u;
        uint32_t r = idx >> 7u;
        uint32_t i = idx & 127u;
        uint32_t seg = i >> 3u;
        uint32_t swz = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
        split_f16(bk_reg[z], sm.g.b.B_hi[r][swz], sm.g.b.B_lo[r][swz]);
    }
    __syncthreads();

    uint32_t wy = warp >> 1u;  // 0..3 -> m0 = wy*16
    uint32_t wx = warp & 1u;   // 0..1 -> n0 = wx*64
    uint32_t m0 = wy * 16u;
    uint32_t n0 = wx * 64u;
    uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_s = (lm_id >> 1u);

    // 4A. Compute W = T @ B_k via 2-pass Split-FP16 mma_m16n8k16_f16 (4 k16 steps, 0 extra acc regs!)
    {
        float acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ni++) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

        // Cross pass: T_hi @ B_lo + T_lo @ B_hi
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; kk++) {
            uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4], alo[4];
            kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.a.th.T_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
            for (uint32_t dp = 0u; dp < 4u; dp++) {
                uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.g.b.B_lo[br][(b_seg ^ (br & 7u)) << 3u]);
                kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
                kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
                kimi::mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
                kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            acc[ni][0] *= SPLIT_F16_INV_SCALE; acc[ni][1] *= SPLIT_F16_INV_SCALE;
            acc[ni][2] *= SPLIT_F16_INV_SCALE; acc[ni][3] *= SPLIT_F16_INV_SCALE;
        }
        // Main pass: T_hi @ B_hi
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; kk++) {
            uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4];
            kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
            for (uint32_t dp = 0u; dp < 4u; dp++) {
                uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2];
                kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
                kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
            }
        }
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t col = n0 + ni * 8u + 2u * t;
            w_dst[(m0 + g) * 128u + col]           = acc[ni][0];
            w_dst[(m0 + g) * 128u + col + 1u]      = acc[ni][1];
            w_dst[(m0 + g + 8u) * 128u + col]      = acc[ni][2];
            w_dst[(m0 + g + 8u) * 128u + col + 1u] = acc[ni][3];
        }
    }
    __syncthreads();

    // 4B. Pre-split B_v = rate * V into sm.g.b.{B_hi, B_lo} -> Compute U = T @ B_v!
    for (uint32_t idx = tid; idx < 8192u; idx += 256u) {
        uint32_t r = idx >> 7u;
        uint32_t i = idx & 127u;
        uint32_t seg = i >> 3u;
        uint32_t swz = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
        float bv = (r < Lc) ? (sm.rate[r] * v_prep[uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + i]) : 0.0f;
        split_f16(bv, sm.g.b.B_hi[r][swz], sm.g.b.B_lo[r][swz]);
    }
    __syncthreads();

    {
        float acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ni++) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; kk++) {
            uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4], alo[4];
            kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.a.th.T_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
            for (uint32_t dp = 0u; dp < 4u; dp++) {
                uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.g.b.B_lo[br][(b_seg ^ (br & 7u)) << 3u]);
                kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
                kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
                kimi::mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
                kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            acc[ni][0] *= SPLIT_F16_INV_SCALE; acc[ni][1] *= SPLIT_F16_INV_SCALE;
            acc[ni][2] *= SPLIT_F16_INV_SCALE; acc[ni][3] *= SPLIT_F16_INV_SCALE;
        }
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; kk++) {
            uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4];
            kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
            for (uint32_t dp = 0u; dp < 4u; dp++) {
                uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2];
                kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
                kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
            }
        }
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t col = n0 + ni * 8u + 2u * t;
            u_dst[(m0 + g) * 128u + col]           = acc[ni][0];
            u_dst[(m0 + g) * 128u + col + 1u]      = acc[ni][1];
            u_dst[(m0 + g + 8u) * 128u + col]      = acc[ni][2];
            u_dst[(m0 + g + 8u) * 128u + col + 1u] = acc[ni][3];
        }
    }
}

#if KIMI_PREFILL_KDA_SMEM_OPT
#pragma nv_diag_default 177
#include "kda_wy_intra_exact_opt.cuh"
#endif

// ============================================================================
// Step 2: 4-Way Value-Column Sliced Pre-Split FP16 SMEM-Resident Inter-Chunk State!
//   Grid: (4 v_slices, 16 heads) = 64 CTAs, Block: 128 threads (4 warps)
//   SMEM: S_hi/lo[128][32] (16 KB) + X_hi/lo[64][128] (32 KB) + eg[128] (0.5 KB) = 48.5 KB -> 2 CTAs/SM!
// ============================================================================
struct alignas(128) WyInterSmem {
    __half S_hi[128][32];  //  8,192 B (XOR-swizzled seg ^ (r & 3))
    __half S_lo[128][32];  //  8,192 B
    union {
        struct {
            __half X_hi[64][128];  // 16,384 B (XOR-swizzled seg ^ (r & 7))
            __half X_lo[64][128];  // 16,384 B
        } x;
        struct {
            __half K_hi[32][128];  //  8,192 B (half of K_dec, XOR-swizzled seg ^ (r & 7))
            __half K_lo[32][128];  //  8,192 B
            __half D_hi[32][32];   //  2,048 B (half of Delta slice, XOR-swizzled seg ^ (r & 3))
            __half D_lo[32][32];   //  2,048 B
        } kd;
    } u;
    float eg[128];         //    512 B
};
static_assert(sizeof(WyInterSmem) <= 50176u, "WyInterSmem must fit 2 CTAs/SM in GB10 99 KB opt-in SMEM");

__global__ __launch_bounds__(128, 2)
void kda_wy_inter_chunk_state_kernel(
    const float* __restrict__ w_buf,
    float* __restrict__ u_buf,
    const float* __restrict__ k_dec,
    const float* __restrict__ q_dec,
    const float* __restrict__ exp_g63,
    float* __restrict__ kda_state,
    float* __restrict__ y_tmp,
    uint32_t M_sub,
    uint32_t num_chunks)
{
    uint32_t vs = blockIdx.x;  // 0..3 -> value cols [vs*32 .. vs*32+31]
    uint32_t h  = blockIdx.y;  // 0..15
    if (vs >= 4u || h >= KIMI_HEADS_TP6) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    WyInterSmem& sm = *reinterpret_cast<WyInterSmem*>(smem_raw);

    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;   // 0..3
    uint32_t lane  = tid & 31u;
    uint32_t g     = lane >> 2u;  // 0..7
    uint32_t t     = lane & 3u;   // 0..3
    uint32_t lm_id = lane >> 3u;  // 0..3
    uint32_t lm_r  = lane & 7u;   // 0..7

    uint32_t v0    = vs * 32u;
    uint32_t h_off = h * KIMI_HEAD_DIM;
    float* st_gmem = kda_state + uint64_t(h) * 16384u;

    // 1. Load & pre-split 128x32 FP32 state slice ONCE into XOR-swizzled S_hi/S_lo!
#pragma unroll
    for (uint32_t i = 0u; i < 8u; i++) {
        uint32_t idx = tid + i * 128u;
        uint32_t r   = idx >> 3u;
        uint32_t f4  = idx & 7u;
        uint32_t seg = f4 >> 1u;  // 0..3 (8 halves per seg)
        uint32_t sub = (f4 & 1u) * 4u;
        uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        float4 v = *reinterpret_cast<const float4*>(st_gmem + uint64_t(r) * 128u + v0 + f4 * 4u);
        split_f16x2(v.x, v.y, &sm.S_hi[r][swz + 0u], &sm.S_lo[r][swz + 0u]);
        split_f16x2(v.z, v.w, &sm.S_hi[r][swz + 2u], &sm.S_lo[r][swz + 2u]);
    }
    __syncthreads();

    uint32_t m0     = warp * 16u;
    uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_s = (lm_id >> 1u);

    auto load_x_split = [&](const float* src) {
        // 64 * 128 = 8192 floats = 2048 float4 -> 16 float4/thread
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            uint32_t r   = i >> 5u;      // 0..63
            uint32_t f4  = i & 31u;      // 0..31
            uint32_t seg = f4 >> 1u;     // 0..15
            uint32_t sub = (f4 & 1u) * 4u;
            uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
            float4 v = reinterpret_cast<const float4*>(src)[i];
            split_f16x2(v.x, v.y, &sm.u.x.X_hi[r][swz + 0u], &sm.u.x.X_lo[r][swz + 0u]);
            split_f16x2(v.z, v.w, &sm.u.x.X_hi[r][swz + 2u], &sm.u.x.X_lo[r][swz + 2u]);
        }
    };

    // 2. Walk chunks c = 0 .. num_chunks - 1
    for (uint32_t c = 0u; c < num_chunks; c++) {
        uint64_t ch_idx = uint64_t(c) * KIMI_HEADS_TP6 + h;
        const float* w_src  = w_buf   + ch_idx * 8192ull;
        float*       u_io   = u_buf   + ch_idx * 8192ull;
        const float* kd_src = k_dec   + ch_idx * 8192ull;
        const float* qd_src = q_dec   + ch_idx * 8192ull;
        const float* eg_src = exp_g63 + ch_idx * 128ull;
        uint32_t r0 = c * KDA_WY_CHUNK;
        uint32_t Lc = (r0 + KDA_WY_CHUNK <= M_sub) ? KDA_WY_CHUNK : (M_sub - r0);

        // 2A. Delta[:, v0..v0+31] = U[:, v0..v0+31] - W @ S[:, v0..v0+31]
        load_x_split(w_src);
        sm.eg[tid] = eg_src[tid];
        __syncthreads();

        {
            float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
            }
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; kk++) {
                uint32_t a_seg = kk * 2u + (lm_id >> 1u);
                uint32_t ahi[4], alo[4];
                kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.x.X_hi[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.u.x.X_lo[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                uint32_t sr = kk * 16u + b_lm_r;
#pragma unroll
                for (uint32_t dp = 0u; dp < 2u; dp++) {
                    uint32_t s_seg = dp * 2u + b_lm_s;
                    uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                    kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.S_hi[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.S_lo[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    kimi::mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                    kimi::mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                }
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ni++) {
                uint32_t col = v0 + ni * 8u + 2u * t;
                uint32_t o0  = (m0 + g) * 128u + col;
                uint32_t o1  = (m0 + g + 8u) * 128u + col;
                u_io[o0]      -= fmaf(acc_lo[ni][0], SPLIT_F16_INV_SCALE, acc_hi[ni][0]);
                u_io[o0 + 1u] -= fmaf(acc_lo[ni][1], SPLIT_F16_INV_SCALE, acc_hi[ni][1]);
                u_io[o1]      -= fmaf(acc_lo[ni][2], SPLIT_F16_INV_SCALE, acc_hi[ni][2]);
                u_io[o1 + 1u] -= fmaf(acc_lo[ni][3], SPLIT_F16_INV_SCALE, acc_hi[ni][3]);
            }
        }
        __syncthreads();

        // 2B. Y_inter[:, v0..v0+31] = Q_dec @ S[:, v0..v0+31]
        load_x_split(qd_src);
        __syncthreads();

        {
            float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
            }
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; kk++) {
                uint32_t a_seg = kk * 2u + (lm_id >> 1u);
                uint32_t ahi[4], alo[4];
                kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.x.X_hi[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.u.x.X_lo[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                uint32_t sr = kk * 16u + b_lm_r;
#pragma unroll
                for (uint32_t dp = 0u; dp < 2u; dp++) {
                    uint32_t s_seg = dp * 2u + b_lm_s;
                    uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                    kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.S_hi[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.S_lo[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    kimi::mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                    kimi::mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                }
            }
            uint32_t r_a = m0 + g;
            uint32_t r_b = r_a + 8u;
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ni++) {
                uint32_t col = v0 + ni * 8u + 2u * t;
                if (r_a < Lc) {
                    y_tmp[uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col]      = fmaf(acc_lo[ni][0], SPLIT_F16_INV_SCALE, acc_hi[ni][0]);
                    y_tmp[uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col + 1u] = fmaf(acc_lo[ni][1], SPLIT_F16_INV_SCALE, acc_hi[ni][1]);
                }
                if (r_b < Lc) {
                    y_tmp[uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col]      = fmaf(acc_lo[ni][2], SPLIT_F16_INV_SCALE, acc_hi[ni][2]);
                    y_tmp[uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col + 1u] = fmaf(acc_lo[ni][3], SPLIT_F16_INV_SCALE, acc_hi[ni][3]);
                }
            }
        }
        __syncthreads();

        // 2C. S_slice = diag(exp_G63) * S_slice + K_dec^T @ Delta[:, v0..v0+31]
        //     Two 32-row K-halves: hardware ldmatrix.x4.trans for BOTH K_dec^T and Delta!
#pragma unroll
        for (uint32_t kh = 0u; kh < 2u; kh++) {
            uint32_t k_off = kh * 32u;
            for (uint32_t i = tid; i < 1024u; i += 128u) {
                uint32_t r   = i >> 5u;
                uint32_t f4  = i & 31u;
                uint32_t seg = f4 >> 1u;
                uint32_t sub = (f4 & 1u) * 4u;
                uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
                float4 v = reinterpret_cast<const float4*>(kd_src + k_off * 128u)[i];
                split_f16x2(v.x, v.y, &sm.u.kd.K_hi[r][swz + 0u], &sm.u.kd.K_lo[r][swz + 0u]);
                split_f16x2(v.z, v.w, &sm.u.kd.K_hi[r][swz + 2u], &sm.u.kd.K_lo[r][swz + 2u]);
            }
#pragma unroll
            for (uint32_t i = 0u; i < 2u; i++) {
                uint32_t idx = tid + i * 128u;
                uint32_t r   = idx >> 3u;
                uint32_t f4  = idx & 7u;
                uint32_t seg = f4 >> 1u;
                uint32_t sub = (f4 & 1u) * 4u;
                uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
                float4 dv = *reinterpret_cast<const float4*>(u_io + (k_off + r) * 128u + v0 + f4 * 4u);
                split_f16x2(dv.x, dv.y, &sm.u.kd.D_hi[r][swz + 0u], &sm.u.kd.D_lo[r][swz + 0u]);
                split_f16x2(dv.z, dv.w, &sm.u.kd.D_hi[r][swz + 2u], &sm.u.kd.D_lo[r][swz + 2u]);
            }
            __syncthreads();

#pragma unroll
            for (uint32_t m_half = 0u; m_half < 2u; m_half++) {
                uint32_t s_m0 = m_half * 64u + warp * 16u;
                float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                    acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
                }
#pragma unroll
                for (uint32_t kk = 0u; kk < 2u; kk++) {
                    // K_dec^T[s_m0..+15, kk*16..+15] via ldmatrix.x4.trans!
                    uint32_t kr    = kk * 16u + (lm_id >> 1u) * 8u + lm_r;
                    uint32_t k_seg = (s_m0 >> 3u) + (lm_id & 1u);
                    uint32_t ahi[4], alo[4];
                    kda_ldmatrix_x4_trans(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.kd.K_hi[kr][(k_seg ^ (kr & 7u)) << 3u]);
                    kda_ldmatrix_x4_trans(alo[0], alo[1], alo[2], alo[3], &sm.u.kd.K_lo[kr][(k_seg ^ (kr & 7u)) << 3u]);
                    uint32_t dr = kk * 16u + b_lm_r;
#pragma unroll
                    for (uint32_t dp = 0u; dp < 2u; dp++) {
                        uint32_t d_seg = dp * 2u + b_lm_s;
                        uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                        kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.u.kd.D_hi[dr][(d_seg ^ (dr & 3u)) << 3u]);
                        kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.u.kd.D_lo[dr][(d_seg ^ (dr & 3u)) << 3u]);
                        kimi::mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                        kimi::mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                        kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                        kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                        kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                        kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                    }
                }
                float eg0 = (kh == 0u) ? sm.eg[s_m0 + g]      : 1.0f;
                float eg1 = (kh == 0u) ? sm.eg[s_m0 + g + 8u] : 1.0f;
                uint32_t r0_s = s_m0 + g;
                uint32_t r1_s = r0_s + 8u;
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ni++) {
                    uint32_t swz0 = ((ni ^ (r0_s & 3u)) << 3u) + 2u * t;
                    uint32_t swz1 = ((ni ^ (r1_s & 3u)) << 3u) + 2u * t;

                    auto upd = [&](uint32_t r_, uint32_t c_, float eg_, float dhi_, float dlo_) {
                        float old_s = fmaf(__half2float(sm.S_lo[r_][c_]), SPLIT_F16_INV_SCALE, __half2float(sm.S_hi[r_][c_]));
                        float add_s = fmaf(dlo_, SPLIT_F16_INV_SCALE, dhi_);
                        float new_s = fmaf(old_s, eg_, add_s);
                        split_f16(new_s, sm.S_hi[r_][c_], sm.S_lo[r_][c_]);
                    };
                    upd(r0_s, swz0,      eg0, acc_hi[ni][0], acc_lo[ni][0]);
                    upd(r0_s, swz0 + 1u, eg0, acc_hi[ni][1], acc_lo[ni][1]);
                    upd(r1_s, swz1,      eg1, acc_hi[ni][2], acc_lo[ni][2]);
                    upd(r1_s, swz1 + 1u, eg1, acc_hi[ni][3], acc_lo[ni][3]);
                }
            }
            __syncthreads();
        }
    }

    // 3. Reconstruct & write final 128x32 FP32 state slice ONCE back to global memory
#pragma unroll
    for (uint32_t i = 0u; i < 8u; i++) {
        uint32_t idx = tid + i * 128u;
        uint32_t r   = idx >> 3u;
        uint32_t f4  = idx & 7u;
        uint32_t seg = f4 >> 1u;
        uint32_t sub = (f4 & 1u) * 4u;
        uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        auto rec = [&](uint32_t c_) {
            return fmaf(__half2float(sm.S_lo[r][c_]), SPLIT_F16_INV_SCALE, __half2float(sm.S_hi[r][c_]));
        };
        float4 v = make_float4(rec(swz + 0u), rec(swz + 1u), rec(swz + 2u), rec(swz + 3u));
        *reinterpret_cast<float4*>(st_gmem + uint64_t(r) * 128u + v0 + f4 * 4u) = v;
    }
}

// ============================================================================
// Step 2 (Lever F-1): 48-CTA 1-Wave Value-Column Sliced Inter-Chunk State!
//   Grid: (3 v_slices, 16 heads) = 48 CTAs (1-wave on 48 SMs), Block: 256 threads (8 warps)
//   Slices: vs=0 -> [0..47] (48 cols), vs=1 -> [48..87] (40 cols), vs=2 -> [88..127] (40 cols)
//   SMEM: stride-56 S_hi/lo[128][56] (28 KB) + union(X_hi/lo[64][128], K_hi/lo[64][128]+D_hi/lo[64][56]) (46 KB)
//         + eg[128] (0.5 KB) = 76,288 B (74.5 KiB <= 98,304 B opt-in, zero bank conflicts on ldmatrix!)
//   State s_reg[6][4] stays in pure FP32 registers across all chunks; Step 2C runs full K=64 in 1 pass.
// ============================================================================
struct alignas(128) WyInterSmem48 {
    __half S_hi[128][56];          // 14,336 B (stride 56 halves = 112 B = 28 banks -> 0 bank conflicts!)
    __half S_lo[128][56];          // 14,336 B
    union {
        struct {
            __half X_hi[64][128];  // 16,384 B (XOR-swizzled seg ^ (r & 7))
            __half X_lo[64][128];  // 16,384 B
        } x;
        struct {
            __half K_hi[64][128];  // 16,384 B (full K=64 K_dec, XOR-swizzled seg ^ (r & 7))
            __half K_lo[64][128];  // 16,384 B
            __half D_hi[64][56];   //  7,168 B (full K=64 Delta slice, stride 56 halves)
            __half D_lo[64][56];   //  7,168 B
        } kd;
    } u;
    float eg[128];                 //    512 B
};
static_assert(sizeof(WyInterSmem48) == 76288u, "WyInterSmem48 must be exact 76,288 B (74.5 KiB)");
static_assert(sizeof(WyInterSmem48) <= 98304u, "WyInterSmem48 must fit inside 99 KB opt-in SMEM");

// Step 2A/2B split-FP16 64x48 tile GEMM: acc_hi/acc_lo = X_{hi,lo}[64x128] @ S_{hi,lo}[128x48] (3 n=8 tiles/warp)
__device__ __forceinline__ void wy48_x_times_s_split_mma(
    WyInterSmem48& sm, uint32_t lm_id, uint32_t a_lm_r, uint32_t b_lm_r,
    uint32_t pair_col, uint32_t single_col, float (&acc_hi)[3][4], float (&acc_lo)[3][4])
{
#pragma unroll
    for (int ti = 0; ti < 3; ti++) {
        acc_hi[ti][0] = acc_hi[ti][1] = acc_hi[ti][2] = acc_hi[ti][3] = 0.0f;
        acc_lo[ti][0] = acc_lo[ti][1] = acc_lo[ti][2] = acc_lo[ti][3] = 0.0f;
    }
#pragma unroll
    for (uint32_t kk = 0u; kk < 8u; kk++) {
        uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4], alo[4];
        kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.x.X_hi[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
        kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.u.x.X_lo[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
        uint32_t sr = kk * 16u + b_lm_r;
        uint32_t bhi0[2], bhi1[2], bhi2[2], blo0[2], blo1[2], blo2[2];
        kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.S_hi[sr][pair_col]);
        kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.S_lo[sr][pair_col]);
        kda_ldmatrix_x2_trans(bhi2[0], bhi2[1], &sm.S_hi[sr][single_col]);
        kda_ldmatrix_x2_trans(blo2[0], blo2[1], &sm.S_lo[sr][single_col]);
        kimi::mma_m16n8k16_f16(acc_hi[0], ahi, bhi0);
        kimi::mma_m16n8k16_f16(acc_hi[1], ahi, bhi1);
        kimi::mma_m16n8k16_f16(acc_hi[2], ahi, bhi2);
        kimi::mma_m16n8k16_f16(acc_lo[0], ahi, blo0);
        kimi::mma_m16n8k16_f16(acc_lo[1], ahi, blo1);
        kimi::mma_m16n8k16_f16(acc_lo[2], ahi, blo2);
        kimi::mma_m16n8k16_f16(acc_lo[0], alo, bhi0);
        kimi::mma_m16n8k16_f16(acc_lo[1], alo, bhi1);
        kimi::mma_m16n8k16_f16(acc_lo[2], alo, bhi2);
    }
}

__global__ __launch_bounds__(256, 1)
void kda_wy_inter_chunk_state_48cta_kernel(
    const float* __restrict__ w_buf,
    float* __restrict__ u_buf,
    const float* __restrict__ k_dec,
    const float* __restrict__ q_dec,
    const float* __restrict__ exp_g63,
    float* __restrict__ kda_state,
    float* __restrict__ y_tmp,
    uint32_t M_sub,
    uint32_t num_chunks)
{
    uint32_t vs = blockIdx.x;  // 0..2 -> [0..47], [48..87], [88..127]
    uint32_t h  = blockIdx.y;  // 0..15
    if (vs >= 3u || h >= KIMI_HEADS_TP6) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    WyInterSmem48& sm = *reinterpret_cast<WyInterSmem48*>(smem_raw);

    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;   // 0..7
    uint32_t lane  = tid & 31u;
    uint32_t g     = lane >> 2u;  // 0..7
    uint32_t t     = lane & 3u;   // 0..3
    uint32_t lm_id = lane >> 3u;  // 0..3
    uint32_t lm_r  = lane & 7u;   // 0..7

    uint32_t v0     = (vs == 0u) ? 0u : ((vs == 1u) ? 48u : 88u);
    uint32_t v_cols = (vs == 0u) ? 48u : 40u;
    uint32_t h_off  = h * KIMI_HEAD_DIM;
    float* st_gmem  = kda_state + uint64_t(h) * 16384u;

    // Warp w owns 16 state rows [w*16 .. w*16+15] in pure FP32 registers across all chunks
    uint32_t s_m0 = warp * 16u;
    uint32_t s_r0 = s_m0 + g;
    uint32_t s_r1 = s_r0 + 8u;

    // 1. Load initial FP32 state slice into registers s_reg[6][4] and split ONCE into S_hi/S_lo
    float s_reg[6][4];
#pragma unroll
    for (uint32_t ni = 0u; ni < 6u; ni++) {
        uint32_t col_local = ni * 8u + 2u * t;
        if (col_local < v_cols) {
            float2 f0 = *reinterpret_cast<const float2*>(st_gmem + uint64_t(s_r0) * 128u + v0 + col_local);
            float2 f1 = *reinterpret_cast<const float2*>(st_gmem + uint64_t(s_r1) * 128u + v0 + col_local);
            s_reg[ni][0] = f0.x;
            s_reg[ni][1] = f0.y;
            s_reg[ni][2] = f1.x;
            s_reg[ni][3] = f1.y;
        } else {
            s_reg[ni][0] = 0.0f;
            s_reg[ni][1] = 0.0f;
            s_reg[ni][2] = 0.0f;
            s_reg[ni][3] = 0.0f;
        }
        split_f16x2(s_reg[ni][0], s_reg[ni][1], &sm.S_hi[s_r0][col_local], &sm.S_lo[s_r0][col_local]);
        split_f16x2(s_reg[ni][2], s_reg[ni][3], &sm.S_hi[s_r1][col_local], &sm.S_lo[s_r1][col_local]);
    }
    // Zero-pad trailing stride columns [48..55] of S_hi/S_lo (columns [40..47] for vs=1,2 are already zeroed above)
    {
        uint32_t pr = tid >> 1u;
        uint32_t pc = 48u + (tid & 1u) * 4u;
        *reinterpret_cast<uint2*>(&sm.S_hi[pr][pc]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&sm.S_lo[pr][pc]) = make_uint2(0u, 0u);
    }
    __syncthreads();

    // 8-warp partition for 64x48 Step 2A & 2B: wy in [0..3] -> 16 rows, wx in [0..1] -> 3 n=8 tiles (24 cols).
    // wx=0 computes ni=0,1 (x4.trans) + ni=2 (x2.trans); wx=1 computes ni=4,5 (x4.trans) + ni=3 (x2.trans).
    uint32_t wy         = warp >> 1u;
    uint32_t wx         = warp & 1u;
    uint32_t m0         = wy * 16u;
    uint32_t a_lm_r     = m0 + (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_r     = (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_s     = (lm_id >> 1u);
    uint32_t pair_ni    = wx * 4u;
    uint32_t single_ni  = 2u + wx;
    uint32_t tile_ni[3] = {pair_ni, pair_ni + 1u, single_ni};
    uint32_t pair_col   = (pair_ni + b_lm_s) * 8u;
    uint32_t single_col = single_ni * 8u;

    auto load_x_split = [&](const float* src) {
        // 64 * 128 = 8192 floats = 2048 float4 -> 8 float4/thread across 256 threads
#pragma unroll
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t i   = tid + k * 256u;
            uint32_t r   = i >> 5u;      // 0..63
            uint32_t f4  = i & 31u;      // 0..31
            uint32_t seg = f4 >> 1u;     // 0..15
            uint32_t sub = (f4 & 1u) * 4u;
            uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
            float4 v = reinterpret_cast<const float4*>(src)[i];
            split_f16x2(v.x, v.y, &sm.u.x.X_hi[r][swz + 0u], &sm.u.x.X_lo[r][swz + 0u]);
            split_f16x2(v.z, v.w, &sm.u.x.X_hi[r][swz + 2u], &sm.u.x.X_lo[r][swz + 2u]);
        }
    };

    // 2. Walk chunks c = 0 .. num_chunks - 1
    for (uint32_t c = 0u; c < num_chunks; c++) {
        uint64_t ch_idx = uint64_t(c) * KIMI_HEADS_TP6 + h;
        const float* w_src  = w_buf   + ch_idx * 8192ull;
        float*       u_io   = u_buf   + ch_idx * 8192ull;
        const float* kd_src = k_dec   + ch_idx * 8192ull;
        const float* qd_src = q_dec   + ch_idx * 8192ull;
        const float* eg_src = exp_g63 + ch_idx * 128ull;
        uint32_t r0 = c * KDA_WY_CHUNK;
        uint32_t Lc = (r0 + KDA_WY_CHUNK <= M_sub) ? KDA_WY_CHUNK : (M_sub - r0);

        // 2A. Delta[:, v0..v0+v_cols-1] = U[:, v0..v0+v_cols-1] - W @ S[:, v0..v0+v_cols-1]
        load_x_split(w_src);
        if (tid < 128u) sm.eg[tid] = eg_src[tid];
        __syncthreads();

        {
            float acc_hi[3][4], acc_lo[3][4];
            wy48_x_times_s_split_mma(sm, lm_id, a_lm_r, b_lm_r, pair_col, single_col, acc_hi, acc_lo);
#pragma unroll
            for (uint32_t ti = 0u; ti < 3u; ti++) {
                uint32_t col_local = tile_ni[ti] * 8u + 2u * t;
                if (col_local < v_cols) {
                    uint32_t col = v0 + col_local;
                    uint32_t o0  = (m0 + g) * 128u + col;
                    uint32_t o1  = (m0 + g + 8u) * 128u + col;
                    u_io[o0]      -= fmaf(acc_lo[ti][0], SPLIT_F16_INV_SCALE, acc_hi[ti][0]);
                    u_io[o0 + 1u] -= fmaf(acc_lo[ti][1], SPLIT_F16_INV_SCALE, acc_hi[ti][1]);
                    u_io[o1]      -= fmaf(acc_lo[ti][2], SPLIT_F16_INV_SCALE, acc_hi[ti][2]);
                    u_io[o1 + 1u] -= fmaf(acc_lo[ti][3], SPLIT_F16_INV_SCALE, acc_hi[ti][3]);
                }
            }
        }
        __syncthreads();

        // 2B. Y_inter[:, v0..v0+v_cols-1] = Q_dec @ S[:, v0..v0+v_cols-1]
        load_x_split(qd_src);
        __syncthreads();

        {
            float acc_hi[3][4], acc_lo[3][4];
            wy48_x_times_s_split_mma(sm, lm_id, a_lm_r, b_lm_r, pair_col, single_col, acc_hi, acc_lo);
            uint32_t r_a = m0 + g;
            uint32_t r_b = r_a + 8u;
#pragma unroll
            for (uint32_t ti = 0u; ti < 3u; ti++) {
                uint32_t col_local = tile_ni[ti] * 8u + 2u * t;
                if (col_local < v_cols) {
                    uint32_t col = v0 + col_local;
                    if (r_a < Lc) {
                        y_tmp[uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col]      = fmaf(acc_lo[ti][0], SPLIT_F16_INV_SCALE, acc_hi[ti][0]);
                        y_tmp[uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col + 1u] = fmaf(acc_lo[ti][1], SPLIT_F16_INV_SCALE, acc_hi[ti][1]);
                    }
                    if (r_b < Lc) {
                        y_tmp[uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col]      = fmaf(acc_lo[ti][2], SPLIT_F16_INV_SCALE, acc_hi[ti][2]);
                        y_tmp[uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col + 1u] = fmaf(acc_lo[ti][3], SPLIT_F16_INV_SCALE, acc_hi[ti][3]);
                    }
                }
            }
        }
        __syncthreads();

        // 2C. Full-K=64 Single-Pass S = diag(exp_G63) * S + K_dec^T @ Delta in pure FP32 registers!
        //     Load full K_dec[64][128] (XOR-swizzled) and full Delta[64][v_cols] (stride 56, zero-padded [v_cols..55])
#pragma unroll
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t i   = tid + k * 256u;
            uint32_t r   = i >> 5u;
            uint32_t f4  = i & 31u;
            uint32_t seg = f4 >> 1u;
            uint32_t sub = (f4 & 1u) * 4u;
            uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
            float4 v = reinterpret_cast<const float4*>(kd_src)[i];
            split_f16x2(v.x, v.y, &sm.u.kd.K_hi[r][swz + 0u], &sm.u.kd.K_lo[r][swz + 0u]);
            split_f16x2(v.z, v.w, &sm.u.kd.K_hi[r][swz + 2u], &sm.u.kd.K_lo[r][swz + 2u]);
        }
        {
            uint32_t r_sub = tid >> 4u;  // 0..15
            uint32_t f4    = tid & 15u;  // 0..15 (0..13 -> cols 0..55)
#pragma unroll
            for (uint32_t pass = 0u; pass < 4u; pass++) {
                uint32_t r = pass * 16u + r_sub;
                if (f4 * 4u < v_cols) {
                    float4 dv = *reinterpret_cast<const float4*>(u_io + r * 128u + v0 + f4 * 4u);
                    split_f16x2(dv.x, dv.y, &sm.u.kd.D_hi[r][f4 * 4u + 0u], &sm.u.kd.D_lo[r][f4 * 4u + 0u]);
                    split_f16x2(dv.z, dv.w, &sm.u.kd.D_hi[r][f4 * 4u + 2u], &sm.u.kd.D_lo[r][f4 * 4u + 2u]);
                } else if (f4 < 14u) {
                    *reinterpret_cast<uint2*>(&sm.u.kd.D_hi[r][f4 * 4u]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sm.u.kd.D_lo[r][f4 * 4u]) = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        // 8 warps cover all 128 state rows (s_m0 = warp * 16) across full K=64 (kk = 0..3) in 1 pass,
        // using 2-pass cross-then-main float acc[6][4] (3 ldmatrix.x4.trans per kk -> 0 B spills!).
        float acc[6][4];
#pragma unroll
        for (int ni = 0; ni < 6; ni++) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

        // Cross pass: K_hi^T @ D_lo + K_lo^T @ D_hi
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; kk++) {
            uint32_t kr    = kk * 16u + (lm_id >> 1u) * 8u + lm_r;
            uint32_t k_seg = (s_m0 >> 3u) + (lm_id & 1u);
            uint32_t ahi[4], alo[4];
            kda_ldmatrix_x4_trans(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.kd.K_hi[kr][(k_seg ^ (kr & 7u)) << 3u]);
            kda_ldmatrix_x4_trans(alo[0], alo[1], alo[2], alo[3], &sm.u.kd.K_lo[kr][(k_seg ^ (kr & 7u)) << 3u]);
            uint32_t dr = kk * 16u + b_lm_r;
#pragma unroll
            for (uint32_t dp = 0u; dp < 3u; dp++) {
                uint32_t d_col = (dp * 2u + b_lm_s) * 8u;
                uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.u.kd.D_hi[dr][d_col]);
                kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.u.kd.D_lo[dr][d_col]);
                kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
                kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
                kimi::mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
                kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 6; ni++) {
            acc[ni][0] *= SPLIT_F16_INV_SCALE;
            acc[ni][1] *= SPLIT_F16_INV_SCALE;
            acc[ni][2] *= SPLIT_F16_INV_SCALE;
            acc[ni][3] *= SPLIT_F16_INV_SCALE;
        }
        // Main pass: K_hi^T @ D_hi
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; kk++) {
            uint32_t kr    = kk * 16u + (lm_id >> 1u) * 8u + lm_r;
            uint32_t k_seg = (s_m0 >> 3u) + (lm_id & 1u);
            uint32_t ahi[4];
            kda_ldmatrix_x4_trans(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.kd.K_hi[kr][(k_seg ^ (kr & 7u)) << 3u]);
            uint32_t dr = kk * 16u + b_lm_r;
#pragma unroll
            for (uint32_t dp = 0u; dp < 3u; dp++) {
                uint32_t d_col = (dp * 2u + b_lm_s) * 8u;
                uint32_t bhi0[2], bhi1[2];
                kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.u.kd.D_hi[dr][d_col]);
                kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
                kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
            }
        }

        // Pure FP32 register state update: S = diag(eg) * S + K_dec^T @ Delta
        float eg0 = sm.eg[s_r0];
        float eg1 = sm.eg[s_r1];
#pragma unroll
        for (uint32_t ni = 0u; ni < 6u; ni++) {
            uint32_t col_local = ni * 8u + 2u * t;
            if (col_local < v_cols) {
                s_reg[ni][0] = fmaf(s_reg[ni][0], eg0, acc[ni][0]);
                s_reg[ni][1] = fmaf(s_reg[ni][1], eg0, acc[ni][1]);
                s_reg[ni][2] = fmaf(s_reg[ni][2], eg1, acc[ni][2]);
                s_reg[ni][3] = fmaf(s_reg[ni][3], eg1, acc[ni][3]);
            }
        }

        // Split updated S once into S_hi/S_lo for the next chunk (skipped on final chunk!)
        if (c + 1u < num_chunks) {
#pragma unroll
            for (uint32_t ni = 0u; ni < 6u; ni++) {
                uint32_t col_local = ni * 8u + 2u * t;
                if (col_local < v_cols) {
                    split_f16x2(s_reg[ni][0], s_reg[ni][1], &sm.S_hi[s_r0][col_local], &sm.S_lo[s_r0][col_local]);
                    split_f16x2(s_reg[ni][2], s_reg[ni][3], &sm.S_hi[s_r1][col_local], &sm.S_lo[s_r1][col_local]);
                }
            }
            __syncthreads();
        }
    }

    // 3. Store final pure-FP32 register-resident state slice directly back to global memory
#pragma unroll
    for (uint32_t ni = 0u; ni < 6u; ni++) {
        uint32_t col_local = ni * 8u + 2u * t;
        if (col_local < v_cols) {
            *reinterpret_cast<float2*>(st_gmem + uint64_t(s_r0) * 128u + v0 + col_local) = make_float2(s_reg[ni][0], s_reg[ni][1]);
            *reinterpret_cast<float2*>(st_gmem + uint64_t(s_r1) * 128u + v0 + col_local) = make_float2(s_reg[ni][2], s_reg[ni][3]);
        }
    }
}

// ============================================================================
// Step 3: 100% Parallel Final Intra-Chunk Output Y += P @ Delta (Pre-Split FP16 TC!)
//   Template FUSE_OUT=true fuses O-Norm * Sigmoid(G) + BF16 + MXFP8 quant in 1 pass,
//   eliminating y_tmp read/write & the standalone onorm_gate_quant kernel launch!
//   Grid: (num_chunks, 16 heads), 256 threads (8 warps), 48 KB SMEM (2 CTAs/SM!)
// ============================================================================
struct alignas(128) WyFinalSmem {
    union {
        struct {
            __half P_hi[64][64];    //  8,192 B (XOR-swizzled seg ^ (r & 3))
            __half P_lo[64][64];    //  8,192 B
            __half D_hi[64][128];   // 16,384 B (XOR-swizzled seg ^ (r & 7))
            __half D_lo[64][128];   // 16,384 B
        } mma;
        float y[64][132];           // 33,792 B (16B aligned, bank-conflict-free epilogue staging!)
    };
};
static_assert(sizeof(WyFinalSmem) == 49152u, "WyFinalSmem must be exact 48 KB for 2 CTAs/SM");

template <bool FUSE_OUT>
__global__ __launch_bounds__(256, 2)
void kda_wy_final_y_kernel(
    const float* __restrict__ p_buf,
    const float* __restrict__ delta,
    float* __restrict__ y_tmp,
    const __nv_bfloat16* __restrict__ g_raw_sub,
    const __nv_bfloat16* __restrict__ o_norm,
    __nv_bfloat16* __restrict__ out_bf16_sub,
    uint8_t* __restrict__ out_fp8_sub,
    uint8_t* __restrict__ out_fp8_scales_sub,
    uint32_t M_sub,
    uint32_t num_chunks)
{
    uint32_t c = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (c >= num_chunks || h >= KIMI_HEADS_TP6) return;

    __shared__ WyFinalSmem sm;

    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;
    uint32_t lane  = tid & 31u;
    uint32_t wy    = warp >> 1u;
    uint32_t wx    = warp & 1u;
    uint32_t g     = lane >> 2u;
    uint32_t t     = lane & 3u;
    uint32_t lm_id = lane >> 3u;
    uint32_t lm_r  = lane & 7u;

    uint64_t ch_idx = uint64_t(c) * KIMI_HEADS_TP6 + h;
    const float* p_src = p_buf + ch_idx * 4096ull;
    const float* d_src = delta + ch_idx * 8192ull;

    for (uint32_t i = tid; i < 1024u; i += 256u) {
        uint32_t r   = i >> 4u;
        uint32_t f4  = i & 15u;
        uint32_t seg = f4 >> 1u;
        uint32_t sub = (f4 & 1u) * 4u;
        uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        float4 v = reinterpret_cast<const float4*>(p_src)[i];
        split_f16x2(v.x, v.y, &sm.mma.P_hi[r][swz + 0u], &sm.mma.P_lo[r][swz + 0u]);
        split_f16x2(v.z, v.w, &sm.mma.P_hi[r][swz + 2u], &sm.mma.P_lo[r][swz + 2u]);
    }
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        uint32_t r   = i >> 5u;
        uint32_t f4  = i & 31u;
        uint32_t seg = f4 >> 1u;
        uint32_t sub = (f4 & 1u) * 4u;
        uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
        float4 v = reinterpret_cast<const float4*>(d_src)[i];
        split_f16x2(v.x, v.y, &sm.mma.D_hi[r][swz + 0u], &sm.mma.D_lo[r][swz + 0u]);
        split_f16x2(v.z, v.w, &sm.mma.D_hi[r][swz + 2u], &sm.mma.D_lo[r][swz + 2u]);
    }
    __syncthreads();

    uint32_t m0     = wy * 16u;
    uint32_t n0     = wx * 64u;
    uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_s = (lm_id >> 1u);

    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ni++) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    // Cross pass: P_hi @ D_lo + P_lo @ D_hi
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; kk++) {
        uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4], alo[4];
        kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.mma.P_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.mma.P_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
        for (uint32_t dp = 0u; dp < 4u; dp++) {
            uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
            kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.mma.D_hi[br][(b_seg ^ (br & 7u)) << 3u]);
            kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.mma.D_lo[br][(b_seg ^ (br & 7u)) << 3u]);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
        }
    }
#pragma unroll
    for (int ni = 0; ni < 8; ni++) {
        acc[ni][0] *= SPLIT_F16_INV_SCALE; acc[ni][1] *= SPLIT_F16_INV_SCALE;
        acc[ni][2] *= SPLIT_F16_INV_SCALE; acc[ni][3] *= SPLIT_F16_INV_SCALE;
    }
    // Main pass: P_hi @ D_hi
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; kk++) {
        uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4];
        kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.mma.P_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
        for (uint32_t dp = 0u; dp < 4u; dp++) {
            uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t bhi0[2], bhi1[2];
            kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.mma.D_hi[br][(b_seg ^ (br & 7u)) << 3u]);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
        }
    }

    uint32_t r0 = c * KDA_WY_CHUNK;
    uint32_t Lc = (r0 + KDA_WY_CHUNK <= M_sub) ? KDA_WY_CHUNK : (M_sub - r0);
    uint32_t h_off = h * KIMI_HEAD_DIM;
    uint32_t r_a = m0 + g;
    uint32_t r_b = r_a + 8u;

    if constexpr (!FUSE_OUT) {
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t col = n0 + ni * 8u + 2u * t;
            if (r_a < Lc) {
                uint64_t idx = uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col;
                y_tmp[idx]      += acc[ni][0];
                y_tmp[idx + 1u] += acc[ni][1];
            }
            if (r_b < Lc) {
                uint64_t idx = uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col;
                y_tmp[idx]      += acc[ni][2];
                y_tmp[idx + 1u] += acc[ni][3];
            }
        }
    } else {
        // Fused O-Norm * Sigmoid(G) + BF16 + MXFP8 Quant!
        // Read Y_inter from y_tmp while storing into SMEM before overwriting WyFinalSmem::y
        float ya0[8], ya1[8], yb0[8], yb1[8];
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t col = n0 + ni * 8u + 2u * t;
            ya0[ni] = ya1[ni] = yb0[ni] = yb1[ni] = 0.0f;
            if (r_a < Lc) {
                float2 f = *reinterpret_cast<const float2*>(y_tmp + uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col);
                ya0[ni] = f.x + acc[ni][0];
                ya1[ni] = f.y + acc[ni][1];
            }
            if (r_b < Lc) {
                float2 f = *reinterpret_cast<const float2*>(y_tmp + uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col);
                yb0[ni] = f.x + acc[ni][2];
                yb1[ni] = f.y + acc[ni][3];
            }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t col = n0 + ni * 8u + 2u * t;
            if (r_a < Lc) { sm.y[r_a][col] = ya0[ni]; sm.y[r_a][col + 1u] = ya1[ni]; }
            if (r_b < Lc) { sm.y[r_b][col] = yb0[ni]; sm.y[r_b][col + 1u] = yb1[ni]; }
        }
        __syncthreads();

        uint32_t col4 = lane << 2u;
        uint2 on2 = *reinterpret_cast<const uint2*>(o_norm + col4);
        const __nv_bfloat162* onb = reinterpret_cast<const __nv_bfloat162*>(&on2);
        float on0 = __bfloat162float(onb[0].x), on1 = __bfloat162float(onb[0].y);
        float on2f = __bfloat162float(onb[1].x), on3 = __bfloat162float(onb[1].y);

        for (uint32_t r = warp; r < Lc; r += 8u) {
            float4 yv = *reinterpret_cast<const float4*>(&sm.y[r][col4]);
            float sq = fmaf(yv.x, yv.x, fmaf(yv.y, yv.y, fmaf(yv.z, yv.z, yv.w * yv.w)));
            float tot = kimi::warp_sum_f32(sq);
            float y_inv = rsqrtf(tot * (1.0f / 128.0f) + KIMI_RMS_EPS);

            uint64_t idx = uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + col4;
            uint2 g2 = *reinterpret_cast<const uint2*>(g_raw_sub + idx);
            const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g2);
            auto calc_fy = [&](float v, float w, __nv_bfloat16 g_b) {
                float gsig = 1.0f / (1.0f + __expf(-__bfloat162float(g_b)));
                return (v * y_inv * w) * gsig;
            };
            float fy0 = calc_fy(yv.x, on0,  gb[0].x);
            float fy1 = calc_fy(yv.y, on1,  gb[0].y);
            float fy2 = calc_fy(yv.z, on2f, gb[1].x);
            float fy3 = calc_fy(yv.w, on3,  gb[1].y);

            if (out_bf16_sub) {
                uint2 out2 = make_uint2(kimi::f32x2_to_bf16x2(fy0, fy1), kimi::f32x2_to_bf16x2(fy2, fy3));
                *reinterpret_cast<uint2*>(out_bf16_sub + idx) = out2;
            }
            if (out_fp8_sub && out_fp8_scales_sub) {
                float mx = fmaxf(fmaxf(fabsf(fy0), fabsf(fy1)), fmaxf(fabsf(fy2), fabsf(fy3)));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                uint32_t sb = kimi::act_scale_ue8m0(mx);
                uint32_t q4 = uint32_t(kimi::quant_e4m3_byte(fy0, sb))
                            | (uint32_t(kimi::quant_e4m3_byte(fy1, sb)) << 8u)
                            | (uint32_t(kimi::quant_e4m3_byte(fy2, sb)) << 16u)
                            | (uint32_t(kimi::quant_e4m3_byte(fy3, sb)) << 24u);
                *reinterpret_cast<uint32_t*>(out_fp8_sub + idx) = q4;
                if ((lane & 7u) == 0u) {
                    out_fp8_scales_sub[uint64_t(r0 + r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + (lane >> 3u)] = static_cast<uint8_t>(sb);
                }
            }
        }
    }
}

#if KIMI_TURBO_KDA_FP16 || defined(KIMI_KDA_FP16_AB_TEST)
#include "kda_wy_fp16.cuh"
#endif

static bool ensure_smem_optin(const void* kernel, size_t bytes) {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) return false;
    if (attr.maxDynamicSharedSizeBytes < int(bytes)) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

static bool ensure_kda_wy_smem_attrs(bool use_inter48) {
#if KIMI_PREFILL_KDA_SMEM_OPT
    if (!ensure_smem_optin(reinterpret_cast<const void*>(kda_wy_intra_chunk_opt_kernel), sizeof(WyIntraSmemOpt))) {
        return false;
    }
#else
    if (!ensure_smem_optin(reinterpret_cast<const void*>(kda_wy_intra_chunk_kernel), sizeof(WyIntraSmem))) {
        return false;
    }
#endif
    if (use_inter48) {
        return ensure_smem_optin(reinterpret_cast<const void*>(kda_wy_inter_chunk_state_48cta_kernel), sizeof(WyInterSmem48));
    }
    return ensure_smem_optin(reinterpret_cast<const void*>(kda_wy_inter_chunk_state_kernel), sizeof(WyInterSmem));
}

}  // namespace

uint32_t kda_wy_v7_turbo_fp16_variant() {
    return (KIMI_TURBO_KDA_FP16 != 0) ? 1u : 0u;
}

bool launch_kda_wy_recurrence_only_v7(
    const float* q_prep, const float* k_prep, const float* v_prep,
    const float* g_log, const float* rate_prep,
    float* kda_state, float* y_out,
    uint32_t M, KdaWyScratch& sc, cudaStream_t stream,
    int inter48_override, uint32_t turbo_fp16)
{
    if (M == 0u || !q_prep || !k_prep || !v_prep || !g_log || !rate_prep || !kda_state || !y_out || !sc.w_buf)
        return false;
    if (turbo_fp16 != 0u && turbo_fp16 != uint32_t(KIMI_TURBO_KDA_FP16)) return false;
    const bool want_inter48 = inter48_override != 0;
    const bool use_inter48  = want_inter48 && (KIMI_HEADS_TP6 == 16u) && (KIMI_HEAD_DIM == 128u);
    if (turbo_fp16 == 0u && !ensure_kda_wy_smem_attrs(use_inter48)) return false;

    for (uint32_t off = 0u; off < M; off += KDA_WY_MAX_SUB) {
        uint32_t M_sub = (off + KDA_WY_MAX_SUB <= M) ? KDA_WY_MAX_SUB : (M - off);
        uint32_t n_chk = (M_sub + KDA_WY_CHUNK - 1u) / KDA_WY_CHUNK;
        uint64_t row_off = uint64_t(off) * KIMI_KDA_OUT_TP6;

#if KIMI_TURBO_KDA_FP16
        if (turbo_fp16 != 0u) {
            kda_wy_intra_fp16_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, 0, stream>>>(
                q_prep + row_off, k_prep + row_off, v_prep + row_off,
                g_log + row_off, rate_prep + uint64_t(off) * KIMI_HEADS_TP6,
                sc.w_buf, sc.u_buf, sc.p_buf, sc.k_dec, sc.q_dec, sc.exp_g63, M_sub, n_chk);
            if (cudaGetLastError() != cudaSuccess) return false;
            kda_wy_inter_chunk_state_48cta_fp16_kernel<<<dim3(3u, KIMI_HEADS_TP6), 256, 0, stream>>>(
                sc.w_buf, sc.u_buf, sc.k_dec, sc.q_dec, sc.exp_g63,
                kda_state, y_out + row_off, M_sub, n_chk);
            if (cudaGetLastError() != cudaSuccess) return false;
            kda_wy_final_y_fp16_kernel<false><<<dim3(n_chk, KIMI_HEADS_TP6), 256, 0, stream>>>(
                sc.p_buf, sc.u_buf, y_out + row_off,
                nullptr, nullptr, nullptr, nullptr, nullptr, M_sub, n_chk);
            if (cudaGetLastError() != cudaSuccess) return false;
            continue;
        }
#endif
#if KIMI_PREFILL_KDA_SMEM_OPT
        kda_wy_intra_chunk_opt_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmemOpt), stream>>>(
            q_prep + row_off, k_prep + row_off, v_prep + row_off,
            g_log + row_off, rate_prep + uint64_t(off) * KIMI_HEADS_TP6,
            sc.w_buf, sc.u_buf, sc.p_buf, sc.k_dec, sc.q_dec, sc.exp_g63, M_sub, n_chk);
#else
        kda_wy_intra_chunk_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmem), stream>>>(
            q_prep + row_off, k_prep + row_off, v_prep + row_off,
            g_log + row_off, rate_prep + uint64_t(off) * KIMI_HEADS_TP6,
            sc.w_buf, sc.u_buf, sc.p_buf, sc.k_dec, sc.q_dec, sc.exp_g63, M_sub, n_chk);
#endif
        if (cudaGetLastError() != cudaSuccess) return false;

        if (use_inter48) {
            kda_wy_inter_chunk_state_48cta_kernel<<<dim3(3u, KIMI_HEADS_TP6), 256, sizeof(WyInterSmem48), stream>>>(
                sc.w_buf, sc.u_buf, sc.k_dec, sc.q_dec, sc.exp_g63,
                kda_state, y_out + row_off, M_sub, n_chk);
        } else {
            kda_wy_inter_chunk_state_kernel<<<dim3(4u, KIMI_HEADS_TP6), 128, sizeof(WyInterSmem), stream>>>(
                sc.w_buf, sc.u_buf, sc.k_dec, sc.q_dec, sc.exp_g63,
                kda_state, y_out + row_off, M_sub, n_chk);
        }
        if (cudaGetLastError() != cudaSuccess) return false;

        kda_wy_final_y_kernel<false><<<dim3(n_chk, KIMI_HEADS_TP6), 256, 0, stream>>>(
            sc.p_buf, sc.u_buf, y_out + row_off,
            nullptr, nullptr, nullptr, nullptr, nullptr, M_sub, n_chk);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

// Interior checkpoints are ascending and strictly inside the call, each with both destinations.
static bool kda_wy_ckpts_valid(const KdaWyCheckpoints* ck, uint32_t M) {
    if (!ck) return true;
    if (ck->n > KDA_WY_MAX_CKPTS) return false;
    for (uint32_t i = 0u; i < ck->n; i++) {
        if (ck->rows[i] == 0u || ck->rows[i] >= M || (i > 0u && ck->rows[i] <= ck->rows[i - 1u]) ||
            !ck->state[i] || !ck->conv[i]) {
            return false;
        }
    }
    return true;
}

// Checkpoint `i` after the slab that ends at row ck.rows[i]: the state the next slab starts from, and the conv history
// a call over the first ck.rows[i] rows would leave. Rows below 3 take the incoming history, copied first.
static bool kda_wy_emit_ckpt(const KdaWyCheckpoints& ck, uint32_t i, const float* kda_state,
                             const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
                             const __nv_bfloat16* hist_q, const __nv_bfloat16* hist_k, const __nv_bfloat16* hist_v,
                             cudaStream_t stream) {
    constexpr size_t kStateBytes = size_t(KIMI_HEADS_TP6) * KIMI_HEAD_DIM * KIMI_HEAD_DIM * sizeof(float);
    constexpr size_t kHistElems  = 3u * size_t(KIMI_KDA_OUT_TP6);
    __nv_bfloat16* dq = ck.conv[i];
    __nv_bfloat16* dk = dq + kHistElems;
    __nv_bfloat16* dv = dk + kHistElems;
    if (cudaMemcpyAsync(ck.state[i], kda_state, kStateBytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return false;
    }
    if (ck.rows[i] < 3u) {
        const size_t hb = kHistElems * sizeof(__nv_bfloat16);
        if (cudaMemcpyAsync(dq, hist_q, hb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(dk, hist_k, hb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(dv, hist_v, hb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return false;
        }
    }
    kda_wy_update_conv_hist_kernel<<<KIMI_KDA_OUT_TP6 / 256u, 256, 0, stream>>>(
        q_raw, k_raw, v_raw, dq, dk, dv, ck.rows[i]);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_kda_wy_prefill_v7(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw, const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
    __nv_bfloat16* conv_hist_q, __nv_bfloat16* conv_hist_k, __nv_bfloat16* conv_hist_v,
    float* kda_state,
    __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_fp8_scales,
    uint32_t M,
#if KIMI_PREFILL_KDA_L2
    KdaWyScratch& storage,
#else
    KdaWyScratch& sc,
#endif
    cudaStream_t stream,
    int inter48_override, const KdaWyCheckpoints* ckpts, uint32_t turbo_fp16
#if KIMI_PREFILL_KDA_L2
    , KdaWyRange range
#endif
    )
{
#if KIMI_PREFILL_KDA_L2
    // Intra finishes reading normalized Q before inter writes Y on the same stream.
    // Reuse its cache lines in the smaller slabs. Keep the 384-row reference layout.
    KdaWyScratch sc = storage;
    if (inter48_override != 0 && range.slab < KDA_WY_MAX_SUB) sc.y_tmp = sc.q_prep;
#endif
    if (M == 0u || !sc.q_prep || !sc.w_buf || !kda_wy_ckpts_valid(ckpts, M)) return false;
    if (turbo_fp16 != 0u && turbo_fp16 != uint32_t(KIMI_TURBO_KDA_FP16)) return false;
    const bool want_inter48 = inter48_override != 0;
    const bool use_inter48  = want_inter48 && (KIMI_HEADS_TP6 == 16u) && (KIMI_HEAD_DIM == 128u);
    if (turbo_fp16 == 0u && !ensure_kda_wy_smem_attrs(use_inter48)) return false;

    const uint32_t n_ckpt = ckpts ? ckpts->n : 0u;
    uint32_t next_ckpt = 0u;
#if KIMI_PREFILL_KDA_L2
    const uint32_t stop = range.end ? range.end : M;
    const uint32_t slab = use_inter48 ? range.slab : KDA_WY_MAX_SUB;
    if (!kda_wy_range_valid(range, M, use_inter48, ckpts)) return false;
    while (next_ckpt < n_ckpt && ckpts->rows[next_ckpt] <= range.begin) ++next_ckpt;
    for (uint32_t off = range.begin, M_sub = 0; off < stop; off += M_sub) {
        uint32_t end = off + std::min(slab, stop - off);
#else
    for (uint32_t off = 0u, M_sub = 0u; off < M; off += M_sub) {
        // A slab ends at KDA_WY_MAX_SUB rows, at the call end, or at the next interior checkpoint.
        uint32_t end = (off + KDA_WY_MAX_SUB <= M) ? off + KDA_WY_MAX_SUB : M;
#endif
        if (next_ckpt < n_ckpt && ckpts->rows[next_ckpt] < end) end = ckpts->rows[next_ckpt];
        M_sub = end - off;
        uint32_t n_chk = (M_sub + KDA_WY_CHUNK - 1u) / KDA_WY_CHUNK;
        uint64_t row_off = uint64_t(off) * KIMI_KDA_OUT_TP6;

        uint32_t prep_y = (M_sub + 7u) / 8u;
        kda_wy_prep_kernel<<<dim3(KIMI_HEADS_TP6, prep_y), 128, 0, stream>>>(
            q_raw, k_raw, v_raw,
            fb_raw + row_off, b_raw + uint64_t(off) * KIMI_HEADS_TP6,
            conv_q, conv_k, conv_v, dt_bias, a_log,
            conv_hist_q, conv_hist_k, conv_hist_v,
            sc.q_prep, sc.k_prep, sc.v_prep, sc.g_log, sc.rate_prep, off, M_sub);
        if (cudaGetLastError() != cudaSuccess) return false;

#if KIMI_TURBO_KDA_FP16
        if (turbo_fp16 != 0u) {
            kda_wy_intra_fp16_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, 0, stream>>>(
                sc.q_prep, sc.k_prep, sc.v_prep, sc.g_log, sc.rate_prep,
                sc.w_buf, sc.u_buf, sc.p_buf, sc.k_dec, sc.q_dec, sc.exp_g63, M_sub, n_chk);
            if (cudaGetLastError() != cudaSuccess) return false;
            kda_wy_inter_chunk_state_48cta_fp16_kernel<<<dim3(3u, KIMI_HEADS_TP6), 256, 0, stream>>>(
                sc.w_buf, sc.u_buf, sc.k_dec, sc.q_dec, sc.exp_g63,
                kda_state, sc.y_tmp, M_sub, n_chk);
            if (cudaGetLastError() != cudaSuccess) return false;
            kda_wy_final_y_fp16_kernel<true><<<dim3(n_chk, KIMI_HEADS_TP6), 256, 0, stream>>>(
                sc.p_buf, sc.u_buf, sc.y_tmp,
                g_raw + row_off, o_norm,
                out_bf16 ? (out_bf16 + row_off) : nullptr,
                out_fp8 ? (out_fp8 + row_off) : nullptr,
                out_fp8_scales ? (out_fp8_scales + uint64_t(off) * (KIMI_KDA_OUT_TP6 / 32u)) : nullptr,
                M_sub, n_chk);
            if (cudaGetLastError() != cudaSuccess) return false;
        } else
#endif
        {
#if KIMI_PREFILL_KDA_SMEM_OPT
            kda_wy_intra_chunk_opt_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmemOpt), stream>>>(
                sc.q_prep, sc.k_prep, sc.v_prep, sc.g_log, sc.rate_prep,
                sc.w_buf, sc.u_buf, sc.p_buf, sc.k_dec, sc.q_dec, sc.exp_g63, M_sub, n_chk);
#else
            kda_wy_intra_chunk_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmem), stream>>>(
                sc.q_prep, sc.k_prep, sc.v_prep, sc.g_log, sc.rate_prep,
                sc.w_buf, sc.u_buf, sc.p_buf, sc.k_dec, sc.q_dec, sc.exp_g63, M_sub, n_chk);
#endif
            if (cudaGetLastError() != cudaSuccess) return false;

            if (use_inter48) {
                kda_wy_inter_chunk_state_48cta_kernel<<<dim3(3u, KIMI_HEADS_TP6), 256, sizeof(WyInterSmem48), stream>>>(
                    sc.w_buf, sc.u_buf, sc.k_dec, sc.q_dec, sc.exp_g63,
                    kda_state, sc.y_tmp, M_sub, n_chk);
            } else {
                kda_wy_inter_chunk_state_kernel<<<dim3(4u, KIMI_HEADS_TP6), 128, sizeof(WyInterSmem), stream>>>(
                    sc.w_buf, sc.u_buf, sc.k_dec, sc.q_dec, sc.exp_g63,
                    kda_state, sc.y_tmp, M_sub, n_chk);
            }
            if (cudaGetLastError() != cudaSuccess) return false;

            kda_wy_final_y_kernel<true><<<dim3(n_chk, KIMI_HEADS_TP6), 256, 0, stream>>>(
                sc.p_buf, sc.u_buf, sc.y_tmp,
                g_raw + row_off, o_norm,
                out_bf16 ? (out_bf16 + row_off) : nullptr,
                out_fp8 ? (out_fp8 + row_off) : nullptr,
                out_fp8_scales ? (out_fp8_scales + uint64_t(off) * (KIMI_KDA_OUT_TP6 / 32u)) : nullptr,
                M_sub, n_chk);
            if (cudaGetLastError() != cudaSuccess) return false;
        }

        if (next_ckpt < n_ckpt && end == ckpts->rows[next_ckpt]) {
            if (!kda_wy_emit_ckpt(*ckpts, next_ckpt, kda_state, q_raw, k_raw, v_raw,
                                  conv_hist_q, conv_hist_k, conv_hist_v, stream)) {
                return false;
            }
            next_ckpt++;
        }
    }

#if KIMI_PREFILL_KDA_L2
    if (stop < M) return true;
#endif
    kda_wy_update_conv_hist_kernel<<<KIMI_KDA_OUT_TP6 / 256u, 256, 0, stream>>>(
        q_raw, k_raw, v_raw, conv_hist_q, conv_hist_k, conv_hist_v, M);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace kimi_v7
