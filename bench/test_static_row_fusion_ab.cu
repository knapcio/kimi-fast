// bench/test_static_row_fusion_ab.cu — Isolated 0-ULP parity & graphed latency A/B for all 3
// barrier-free static row-wise decode fusions (KIMI_STATIC_ROW_FUSE=1):
//   Chain #1 (69x/step): act_quant(128) + fb_gemv(2048x128) -> launch_mxfp8_gemv_bf16_in_k128
//   Chain #2 (24x/step): rms_norm_quant(1536) + mla_kv_norm_append(576) + dsa_k_norm_append(128)
//                        -> launch_mla_post_in_norms_fused (-48 launches/step)
//   Chain #3 (12x/step): cudaMemsetAsync(attn_bank) + launch_attn_res_norm -> fused zero_bank_dst
//
// Build & run:
//   make build/test_static_row_fusion_ab && ./build/test_static_row_fusion_ab
#include "kimi_kernels.cuh"
#include "kimi_ptx.cuh"
#include "z2b_mxfp8_synth.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

namespace {

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

template <class Fn>
double bench_graph_us(uint32_t reps, Fn&& emit_once, cudaStream_t st) {
    cudaGraph_t g{};
    cudaGraphExec_t exec{};
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    for (uint32_t r = 0u; r < reps; ++r) emit_once(r);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(g));

    for (int w = 0; w < 3; ++w) CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<double> samples;
    for (int it = 0; it < 11; ++it) {
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        samples.push_back(double(ms) * 1000.0 / double(reps));
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaGraphExecDestroy(exec));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2u];
}

size_t diff_bytes_dev(const void* a, const void* b, size_t nbytes) {
    std::vector<uint8_t> ha(nbytes), hb(nbytes);
    CK(cudaMemcpy(ha.data(), a, nbytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, nbytes, cudaMemcpyDeviceToHost));
    size_t bad = 0u;
    for (size_t i = 0; i < nbytes; ++i) bad += (ha[i] != hb[i]);
    return bad;
}

size_t diff_sentinel_dev(const void* p, size_t nbytes, uint8_t expected) {
    std::vector<uint8_t> h(nbytes);
    CK(cudaMemcpy(h.data(), p, nbytes, cudaMemcpyDeviceToHost));
    size_t bad = 0u;
    for (size_t i = 0; i < nbytes; ++i) bad += (h[i] != expected);
    return bad;
}

// On-device producer kernel that signals pdl_launch_dependents() early before writing fa_out,
// with a non-elidable __nanosleep delay so any consumer missing pdl_wait() reads stale poisoned bytes.
__global__ void fill_fa_pdl_producer_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                            uint32_t elems, uint32_t salt) {
    kimi::pdl_launch_dependents();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) {
        __nanosleep(50000u);
        const float v = __bfloat162float(src[i]);
        dst[i] = __float2bfloat16_rn(salt ? -v : v);
    }
}

bool test_chain1_fa_fb(cudaStream_t st, KimiStepState* d_state, double& d6_ms) {
    constexpr uint32_t kMaxM = 16u, kN = 2048u, kK = 128u, kReps = 69u;
    std::mt19937 rng(101u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<__nv_bfloat16> h_fa(size_t(kMaxM) * kK);
    for (auto& v : h_fa) v = __float2bfloat16(nd(rng));
    std::vector<uint8_t> h_w, h_s;
    z2b_synth::make_l1_mxfp8(kN, kK, 1001ull, /*heavy=*/1, h_w, h_s);

    auto* d_fa_src = dalloc<__nv_bfloat16>(h_fa.size());
    auto* d_fa     = dalloc<__nv_bfloat16>(h_fa.size());
    auto* d_fq     = dalloc<uint8_t>(size_t(kMaxM) * kK);
    auto* d_fs     = dalloc<uint8_t>(size_t(kMaxM) * (kK / 32u));
    auto* d_w      = dalloc<uint8_t>(h_w.size());
    auto* d_s      = dalloc<uint8_t>(h_s.size());
    auto* d_ref    = dalloc<__nv_bfloat16>(size_t(kMaxM) * kN);
    auto* d_opt    = dalloc<__nv_bfloat16>(size_t(kMaxM) * kN);
    CK(cudaMemcpy(d_fa_src, h_fa.data(), h_fa.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fa,     h_fa.data(), h_fa.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w,      h_w.data(),  h_w.size(),       cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s,      h_s.data(),  h_s.size(),       cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());  // retire default-stream dalloc/upload before nonblocking st

    bool ok = true;
    std::printf("\n[Chain #1 (69x/step)] act_quant(128) + fb_gemv(2048x128) vs launch_mxfp8_gemv_bf16_in_k128:\n");
    for (uint32_t m : {1u, 4u, 6u, 8u, 16u}) {
        bool mok = true;
        for (int use_ds = 0; use_ds < 2; ++use_ds) {
            const uint32_t act = (use_ds && m == 8u) ? 6u : m;
            CK(cudaMemcpyAsync(&d_state->active_rows, &act, sizeof(act), cudaMemcpyHostToDevice, st));
            const KimiStepState* ds = use_ds ? d_state : nullptr;
            const uint32_t fa_elems = m * kK;
            CK(cudaMemsetAsync(d_fa,  0x5a, size_t(kMaxM) * kK * 2u, st));
            CK(cudaMemsetAsync(d_ref, 0x33, size_t(kMaxM) * kN * 2u, st));
            CK(cudaMemsetAsync(d_opt, 0xaa, size_t(kMaxM) * kN * 2u, st));
            // Capture producer -> fused consumer in a CUDA graph to verify upstream PDL ordering on replay.
            cudaGraph_t g{};
            cudaGraphExec_t exec{};
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            fill_fa_pdl_producer_kernel<<<(fa_elems + 127u) / 128u, 128u, 0, st>>>(d_fa_src, d_fa, fa_elems, uint32_t(use_ds));
            kimi::launch_act_quant_bf16_to_mxfp8(d_fa, d_fq, d_fs, m, kK, ds, st);
            kimi::Fp8Seg seg = {d_w, d_s, d_ref, kN};
            kimi::launch_mxfp8_gemv_multi(d_fq, d_fs, &seg, 1u, kK, ds, m, nullptr, st, false);
            CK(cudaMemsetAsync(d_fa, 0x5a, size_t(kMaxM) * kK * 2u, st));
            fill_fa_pdl_producer_kernel<<<(fa_elems + 127u) / 128u, 128u, 0, st>>>(d_fa_src, d_fa, fa_elems, uint32_t(use_ds));
            if (!kimi::launch_mxfp8_gemv_bf16_in_k128(d_fa, d_w, d_s, d_opt, kN, ds, m, st, false)) mok = false;
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaGraphExecDestroy(exec));

            const size_t live_b = size_t(act) * kN * 2u;
            const size_t tail_b = size_t(kMaxM - act) * kN * 2u;
            const size_t d_live = diff_bytes_dev(d_ref, d_opt, live_b);
            const size_t d_tail = diff_sentinel_dev(d_opt + size_t(act) * kN, tail_b, 0xaa);
            if (d_live || d_tail) {
                std::fprintf(stderr, "  [FAIL] Chain #1 M=%u act=%u ds=%d: diff=%zu tail=%zu\n", m, act, use_ds, d_live, d_tail);
                mok = false;
            }
        }
        ok = ok && mok;
        CK(cudaMemcpyAsync(&d_state->active_rows, &m, sizeof(m), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        const double us_base = bench_graph_us(kReps, [&](uint32_t) {
            kimi::launch_act_quant_bf16_to_mxfp8(d_fa, d_fq, d_fs, m, kK, d_state, st);
            kimi::Fp8Seg seg = {d_w, d_s, d_ref, kN};
            kimi::launch_mxfp8_gemv_multi(d_fq, d_fs, &seg, 1u, kK, d_state, m, nullptr, st, false);
        }, st);
        const double us_opt = bench_graph_us(kReps, [&](uint32_t) {
            if (!kimi::launch_mxfp8_gemv_bf16_in_k128(d_fa, d_w, d_s, d_opt, kN, d_state, m, st, false)) std::exit(2);
        }, st);
        const double dm = (us_opt - us_base) * 69.0 / 1000.0;
        if (m == 6u) d6_ms = dm;
        std::printf("  M=%2u | base %5.2f us -> fused %5.2f us (%+5.1f%%, 69L=%+.3f ms) | %s\n",
                    m, us_base, us_opt, 100.0 * (us_opt - us_base) / us_base, dm, mok ? "0-ULP" : "FAIL");
    }
    cudaFree(d_fa_src); cudaFree(d_fa); cudaFree(d_fq); cudaFree(d_fs); cudaFree(d_w); cudaFree(d_s); cudaFree(d_ref); cudaFree(d_opt);
    return ok;
}

bool test_chain2_mla_norms(cudaStream_t st, KimiStepState* d_state, double& d6_ms) {
    constexpr uint32_t kMaxM = 16u, kKvCap = 64u, kReps = 24u;
    std::mt19937 rng(202u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto mk = [&](size_t n) {
        std::vector<__nv_bfloat16> h(n);
        for (auto& v : h) v = __float2bfloat16(nd(rng));
        auto* d = dalloc<__nv_bfloat16>(n);
        CK(cudaMemcpy(d, h.data(), n * 2u, cudaMemcpyHostToDevice));
        return d;
    };
    auto* d_qa  = mk(size_t(kMaxM) * 1536u);
    auto* d_qw  = mk(1536u);
    auto* d_kva = mk(size_t(kMaxM) * 576u);
    auto* d_kvw = mk(512u);
    auto* d_dk  = mk(size_t(kMaxM) * 128u);
    auto* d_dkw = mk(128u);
    auto* d_dkb = mk(128u);

    auto* d_qr_q_ref = dalloc<uint8_t>(size_t(kMaxM) * 1536u);
    auto* d_qr_s_ref = dalloc<uint8_t>(size_t(kMaxM) * 48u);
    auto* d_qr_q_opt = dalloc<uint8_t>(size_t(kMaxM) * 1536u);
    auto* d_qr_s_opt = dalloc<uint8_t>(size_t(kMaxM) * 48u);
    auto* d_kv_ref   = dalloc<__nv_bfloat16>(size_t(kKvCap) * 576u);
    auto* d_kv_opt   = dalloc<__nv_bfloat16>(size_t(kKvCap) * 576u);
    auto* d_ds_ref   = dalloc<__nv_bfloat16>(size_t(kKvCap) * 128u);
    auto* d_ds_opt   = dalloc<__nv_bfloat16>(size_t(kKvCap) * 128u);

    uint32_t h_pos[kMaxM];
    for (uint32_t i = 0u; i < kMaxM; ++i) h_pos[i] = 10u + i;
    CK(cudaDeviceSynchronize());  // retire default-stream dalloc/upload before nonblocking st
    CK(cudaMemcpyAsync(d_state->positions, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice, st));

    bool ok = true;
    std::printf("\n[Chain #2 (24x/step)] rms_norm_quant(1536) + mla_kv_norm_append(576) + dsa_k_norm_append(128) -> 1 kernel:\n");
    for (uint32_t m : {1u, 4u, 6u, 8u, 16u}) {
        bool mok = true;
        for (int staged = 0; staged < 2; ++staged) {
            const uint32_t act = (m == 8u && staged == 1) ? 6u : m;
            CK(cudaMemcpyAsync(&d_state->active_rows, &act, sizeof(act), cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(d_qr_q_ref, 0x33, size_t(kMaxM) * 1536u, st));
            CK(cudaMemsetAsync(d_qr_q_opt, 0x33, size_t(kMaxM) * 1536u, st));
            CK(cudaMemsetAsync(d_qr_s_ref, 0x44, size_t(kMaxM) * 48u, st));
            CK(cudaMemsetAsync(d_qr_s_opt, 0x44, size_t(kMaxM) * 48u, st));
            CK(cudaMemsetAsync(d_kv_ref,   0x55, size_t(kKvCap) * 576u * 2u, st));
            CK(cudaMemsetAsync(d_kv_opt,   0x55, size_t(kKvCap) * 576u * 2u, st));
            CK(cudaMemsetAsync(d_ds_ref,   0x66, size_t(kKvCap) * 128u * 2u, st));
            CK(cudaMemsetAsync(d_ds_opt,   0x66, size_t(kKvCap) * 128u * 2u, st));

            __nv_bfloat16* tkv_r = staged ? d_kv_ref : nullptr;
            __nv_bfloat16* tkv_o = staged ? d_kv_opt : nullptr;
            __nv_bfloat16* tds_r = staged ? d_ds_ref : nullptr;
            __nv_bfloat16* tds_o = staged ? d_ds_opt : nullptr;

            kimi::launch_rms_norm_quant(d_qa, d_qw, nullptr, d_qr_q_ref, d_qr_s_ref, 1536u, d_state, m, st);
            kimi::launch_mla_kv_norm_append(d_kva, d_kvw, d_kv_ref, 0u, kKvCap, d_state, m, st, tkv_r);
            kimi::launch_dsa_k_norm_append(d_dk, d_dkw, d_dkb, d_ds_ref, 0u, kKvCap, d_state, m, st, tds_r);

            kimi::launch_mla_post_in_norms_fused(
                d_qa, d_qw, d_qr_q_opt, d_qr_s_opt,
                d_kva, d_kvw, d_kv_opt, tkv_o,
                d_dk, d_dkw, d_dkb, d_ds_opt, tds_o,
                0u, kKvCap, d_state, m, st);
            CK(cudaStreamSynchronize(st));

            const size_t b_q  = diff_bytes_dev(d_qr_q_ref, d_qr_q_opt, size_t(kMaxM) * 1536u);
            const size_t b_s  = diff_bytes_dev(d_qr_s_ref, d_qr_s_opt, size_t(kMaxM) * 48u);
            const size_t b_kv = diff_bytes_dev(d_kv_ref,   d_kv_opt,   size_t(kKvCap) * 576u * 2u);
            const size_t b_ds = diff_bytes_dev(d_ds_ref,   d_ds_opt,   size_t(kKvCap) * 128u * 2u);
            if (b_q || b_s || b_kv || b_ds) {
                std::fprintf(stderr, "  [FAIL] Chain #2 M=%u staged=%d: dq=%zu ds=%zu dkv=%zu ddsa=%zu\n",
                             m, staged, b_q, b_s, b_kv, b_ds);
                mok = false;
            }
        }
        ok = ok && mok;
        CK(cudaMemcpyAsync(&d_state->active_rows, &m, sizeof(m), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        const double us_base = bench_graph_us(kReps, [&](uint32_t) {
            kimi::launch_rms_norm_quant(d_qa, d_qw, nullptr, d_qr_q_ref, d_qr_s_ref, 1536u, d_state, m, st);
            kimi::launch_mla_kv_norm_append(d_kva, d_kvw, d_kv_ref, 0u, kKvCap, d_state, m, st, d_kv_ref);
            kimi::launch_dsa_k_norm_append(d_dk, d_dkw, d_dkb, d_ds_ref, 0u, kKvCap, d_state, m, st, d_ds_ref);
        }, st);
        const double us_opt = bench_graph_us(kReps, [&](uint32_t) {
            kimi::launch_mla_post_in_norms_fused(
                d_qa, d_qw, d_qr_q_opt, d_qr_s_opt,
                d_kva, d_kvw, nullptr, d_kv_opt,
                d_dk, d_dkw, d_dkb, nullptr, d_ds_opt,
                0u, kKvCap, d_state, m, st);
        }, st);
        const double dm = (us_opt - us_base) * 24.0 / 1000.0;
        if (m == 6u) d6_ms = dm;
        std::printf("  M=%2u | base %5.2f us -> fused %5.2f us (%+5.1f%%, 24L=%+.3f ms) | %s\n",
                    m, us_base, us_opt, 100.0 * (us_opt - us_base) / us_base, dm, mok ? "0-ULP" : "FAIL");
    }
    cudaFree(d_qa); cudaFree(d_qw); cudaFree(d_kva); cudaFree(d_kvw); cudaFree(d_dk); cudaFree(d_dkw); cudaFree(d_dkb);
    cudaFree(d_qr_q_ref); cudaFree(d_qr_s_ref); cudaFree(d_qr_q_opt); cudaFree(d_qr_s_opt);
    cudaFree(d_kv_ref); cudaFree(d_kv_opt); cudaFree(d_ds_ref); cudaFree(d_ds_opt);
    return ok;
}

bool test_chain3_attnres_zero_bank(cudaStream_t st, KimiStepState* d_state, double& d6_ms) {
    constexpr uint32_t kMaxM = 16u, kCands = 6u;
    // Layers 0, 12, ..., 84 advance the bank (capped by KIMI_MAX_BANK = 8).
    constexpr uint32_t kBankClears = KIMI_MAX_BANK;
    constexpr uint32_t kReps = kBankClears;
    std::mt19937 rng(303u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto mk = [&](size_t n) {
        std::vector<__nv_bfloat16> h(n);
        for (auto& v : h) v = __float2bfloat16(nd(rng));
        auto* d = dalloc<__nv_bfloat16>(n);
        CK(cudaMemcpy(d, h.data(), n * 2u, cudaMemcpyHostToDevice));
        return d;
    };
    kimi::AttnResPtrs ap{};
    ap.num_cands = kCands;
    for (uint32_t b = 0u; b < kCands; ++b) ap.cands[b] = mk(size_t(kMaxM) * KIMI_HIDDEN);
    auto* d_rn = mk(KIMI_HIDDEN);
    auto* d_rp = mk(KIMI_HIDDEN);
    auto* d_on = mk(KIMI_HIDDEN);

    auto* d_bf_ref = dalloc<__nv_bfloat16>(size_t(kMaxM) * KIMI_HIDDEN);
    auto* d_bf_opt = dalloc<__nv_bfloat16>(size_t(kMaxM) * KIMI_HIDDEN);
    auto* d_q_ref  = dalloc<uint8_t>(size_t(kMaxM) * KIMI_HIDDEN);
    auto* d_q_opt  = dalloc<uint8_t>(size_t(kMaxM) * KIMI_HIDDEN);
    auto* d_s_ref  = dalloc<uint8_t>(size_t(kMaxM) * (KIMI_HIDDEN / 32u));
    auto* d_s_opt  = dalloc<uint8_t>(size_t(kMaxM) * (KIMI_HIDDEN / 32u));
    auto* d_zb_ref = dalloc<__nv_bfloat16>(size_t(kMaxM) * KIMI_HIDDEN);
    auto* d_zb_opt = dalloc<__nv_bfloat16>(size_t(kMaxM) * KIMI_HIDDEN);
    CK(cudaDeviceSynchronize());  // retire default-stream dalloc/upload before nonblocking st

    bool ok = true;
    std::printf("\n[Chain #3 (%ux/step)] cudaMemsetAsync(attn_bank) + launch_attn_res_norm -> fused zero_bank_dst (cluster=%d):\n",
                kBankClears, int(kimi::attn_res_cluster_active()));
    for (uint32_t m : {1u, 4u, 6u, 8u, 16u}) {
        bool mok = true;
        for (int partial = 0; partial < 2; ++partial) {
            const uint32_t act = (partial && m >= 4u) ? (m - 2u) : m;
            CK(cudaMemcpyAsync(&d_state->active_rows, &act, sizeof(act), cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(d_bf_ref, 0x33, size_t(kMaxM) * KIMI_HIDDEN * 2u, st));
            CK(cudaMemsetAsync(d_bf_opt, 0x33, size_t(kMaxM) * KIMI_HIDDEN * 2u, st));
            CK(cudaMemsetAsync(d_q_ref,  0x44, size_t(kMaxM) * KIMI_HIDDEN, st));
            CK(cudaMemsetAsync(d_q_opt,  0x44, size_t(kMaxM) * KIMI_HIDDEN, st));
            CK(cudaMemsetAsync(d_s_ref,  0x55, size_t(kMaxM) * (KIMI_HIDDEN / 32u), st));
            CK(cudaMemsetAsync(d_s_opt,  0x55, size_t(kMaxM) * (KIMI_HIDDEN / 32u), st));
            CK(cudaMemsetAsync(d_zb_ref, 0x77, size_t(kMaxM) * KIMI_HIDDEN * 2u, st));
            CK(cudaMemsetAsync(d_zb_opt, 0x77, size_t(kMaxM) * KIMI_HIDDEN * 2u, st));

            CK(cudaMemsetAsync(d_zb_ref, 0, uint64_t(m) * KIMI_HIDDEN * 2ull, st));
            CK(kimi::launch_attn_res_norm(ap, d_rn, d_rp, d_on, d_bf_ref, d_q_ref, d_s_ref, d_state, m, st));
            CK(kimi::launch_attn_res_norm(ap, d_rn, d_rp, d_on, d_bf_opt, d_q_opt, d_s_opt, d_state, m, st,
                                          kimi::AttnResImpl::Auto, d_zb_opt, m));
            CK(cudaStreamSynchronize(st));

            const size_t b_bf = diff_bytes_dev(d_bf_ref, d_bf_opt, size_t(kMaxM) * KIMI_HIDDEN * 2u);
            const size_t b_q  = diff_bytes_dev(d_q_ref,  d_q_opt,  size_t(kMaxM) * KIMI_HIDDEN);
            const size_t b_s  = diff_bytes_dev(d_s_ref,  d_s_opt,  size_t(kMaxM) * (KIMI_HIDDEN / 32u));
            const size_t b_zb = diff_bytes_dev(d_zb_ref, d_zb_opt, size_t(kMaxM) * KIMI_HIDDEN * 2u);
            if (b_bf || b_q || b_s || b_zb) {
                std::fprintf(stderr, "  [FAIL] Chain #3 M=%u act=%u: bf=%zu q=%zu s=%zu zb=%zu\n",
                             m, act, b_bf, b_q, b_s, b_zb);
                mok = false;
            }
        }
        ok = ok && mok;
        CK(cudaMemcpyAsync(&d_state->active_rows, &m, sizeof(m), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        const double us_base = bench_graph_us(kReps, [&](uint32_t) {
            CK(cudaMemsetAsync(d_zb_ref, 0, uint64_t(m) * KIMI_HIDDEN * 2ull, st));
            CK(kimi::launch_attn_res_norm(ap, d_rn, d_rp, d_on, d_bf_ref, d_q_ref, d_s_ref, d_state, m, st));
        }, st);
        const double us_opt = bench_graph_us(kReps, [&](uint32_t) {
            CK(kimi::launch_attn_res_norm(ap, d_rn, d_rp, d_on, d_bf_opt, d_q_opt, d_s_opt, d_state, m, st,
                                          kimi::AttnResImpl::Auto, d_zb_opt, m));
        }, st);
        const double dm = (us_opt - us_base) * double(kBankClears) / 1000.0;
        if (m == 6u) d6_ms = dm;
        std::printf("  M=%2u | base %5.2f us -> fused %5.2f us (%+5.1f%%, %uL=%+.3f ms) | %s\n",
                    m, us_base, us_opt, 100.0 * (us_opt - us_base) / us_base, kBankClears, dm, mok ? "0-ULP" : "FAIL");
    }
    for (uint32_t b = 0u; b < kCands; ++b) cudaFree(const_cast<__nv_bfloat16*>(ap.cands[b]));
    cudaFree(d_rn); cudaFree(d_rp); cudaFree(d_on);
    cudaFree(d_bf_ref); cudaFree(d_bf_opt); cudaFree(d_q_ref); cudaFree(d_q_opt);
    cudaFree(d_s_ref); cudaFree(d_s_opt); cudaFree(d_zb_ref); cudaFree(d_zb_opt);
    return ok;
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t st{};
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto* d_state = dalloc<KimiStepState>(1);

    double d1 = 0.0, d2 = 0.0, d3 = 0.0;
    const bool ok1 = test_chain1_fa_fb(st, d_state, d1);
    const bool ok2 = test_chain2_mla_norms(st, d_state, d2);
    const bool ok3 = test_chain3_attnres_zero_bank(st, d_state, d3);

    std::printf("\nEstimated M=6 decode step delta (69x Chain#1 + 24x Chain#2 + %ux Chain#3 = -%u launches/step):\n",
                KIMI_MAX_BANK, 69u + 48u + KIMI_MAX_BANK);
    std::printf("  Chain#1 %+.3f ms + Chain#2 %+.3f ms + Chain#3 %+.3f ms = %+.3f ms/step | %s\n",
                d1, d2, d3, d1 + d2 + d3, (ok1 && ok2 && ok3) ? "ALL 0-ULP PASS" : "FAIL");

    cudaFree(d_state);
    CK(cudaStreamDestroy(st));
    return (ok1 && ok2 && ok3) ? 0 : 1;
}
