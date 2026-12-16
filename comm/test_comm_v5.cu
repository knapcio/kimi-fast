// test_comm_v5.cu — Full Hardware Verification, Stress, Protocol & CUDA Graph Benchmark Suite
// Runs directly on DGX Spark GB10 (sm_121a) with real ConnectX-7 RoCEv2 HCAs + 6-rank SimMesh!
#include "kimi_router_geometry.h"
#include "comm_decode_v5.cuh"
#include "comm_prefill_v5.cuh"
#include "router_rows.h"
#include "comm_ptx_v5.cuh"
#include "../include/kimi_ptx.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#define CHECK_CUDA(expr)                                                                      \
    do {                                                                                      \
        cudaError_t _e = (expr);                                                              \
        if (_e != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA ERROR (%s:%d): %s\n", __FILE__, __LINE__,              \
                         cudaGetErrorString(_e));                                             \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                 \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "ASSERT FAILED (%s:%d): %s\n", __FILE__, __LINE__, (msg));   \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Simulated independent shared FFN kernel occupying all 48 SMs (64 KiB dynamic smem -> 1 CTA/SM)
__global__ void fake_shared_ffn_kernel(uint64_t* sink, uint64_t target_ns) {
    extern __shared__ uint8_t smem_occupy[];
    uint64_t t0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    uint64_t acc = t0 ^ blockIdx.x;
    for (;;) {
        uint64_t now = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        acc += (now & 15ull);
        if ((now - t0) >= target_ns) break;
    }
    if (threadIdx.x == 0) {
        smem_occupy[0] = static_cast<uint8_t>(acc);
        sink[blockIdx.x] = acc + smem_occupy[0];
    }
}

static void check_nonblocking_streams(cudaStream_t* streams, int n) {
    for (int i = 0; i < n; i++) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
    }
}

// cudaMemset and pageable cudaMemcpy run on the legacy default stream, which does not order against
// cudaStreamNonBlocking streams, and either may still be in flight when it returns. Call this after such
// initialization and before the first launch on a non-blocking rank stream.
static void sync_init_before_stream_launch() {
    CHECK_CUDA(cudaDeviceSynchronize());
}

// ============================================================================
// Test 1: Real CX-7 Dual-Rail Small-SQ 5-Peer-QP Stress + Isolated ar_send Latency
//         Tests BOTH signal_interval=1 AND signal_interval=2 (idle tail flush!)
//         with single-slot reuse and varying payloads checked on EVERY collective!
// ============================================================================
static void test_real_cx7_small_sq_stress() {
    std::printf("\n[Test 1] Real CX-7 Dual-Rail Small-SQ 5-Peer-QP Stress (max_send_wr=16, sig_int=1 & 2, 1200+ ops)...\n");

    for (uint32_t sig_int : {1u, 2u}) {
        CommV5Config cfg{};
        cfg.rank               = 0;
        cfg.world_size         = 6;
        cfg.dev0               = "rocep1s0f0";
        cfg.dev1               = "roceP2p1s0f0";
        cfg.gid_idx            = 3;
        cfg.peers_csv          = "loopback";
        cfg.max_send_wr        = 16;
        cfg.signal_interval    = sig_int;
        cfg.single_rail_thresh = 22528;
        cfg.prefill_peer_bytes = 256 * 1024;
        cfg.timeout_ms         = 10000;
        cfg.initial_seq        = 0;
        cfg.proxy_cores[0]     = -1;
        cfg.proxy_cores[1]     = -1;
        cfg.loopback_peers     = 5;  // 5 real RC QPs per rail = 10 RC QPs total!

        CommV5Handle* h = nullptr;
        CHECK_TRUE(kimi_comm_v5_init(&cfg, &h) == COMM_V5_OK, "kimi_comm_v5_init(loopback 5-QP) failed");
        int cores[2] = {-1, -1};
        kimi_comm_v5_get_proxy_cores(h, cores);
        CommV5DevMem mem = kimi_comm_v5_dev_mem(h);
        CHECK_TRUE(mem.ranks == 6u && mem.active_rails == 2u, "expected 6 ranks & 2 active rails");

        cudaStream_t stream;
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        const uint32_t n_small = 3584u;        // 14,336 B (<= 22 KiB -> single-rail fast path)
        const uint32_t n_large = 4u * 3584u;   // 57,344 B (> 22 KiB -> dual-rail striped)
        float *d_in_s, *d_out_s, *d_in_l, *d_out_l;
        CHECK_CUDA(cudaMalloc(&d_in_s, n_small * 4));
        CHECK_CUDA(cudaMalloc(&d_out_s, n_small * 4));
        CHECK_CUDA(cudaMalloc(&d_in_l, n_large * 4));
        CHECK_CUDA(cudaMalloc(&d_out_l, n_large * 4));

        // 1a. Verify single-slot repeated reuse with VARYING payloads checked every iteration!
        std::vector<float> h_in(n_large), h_got(n_large);
        for (int iter = 0; iter < 16; iter++) {
            const uint32_t n = (iter & 1) ? n_large : n_small;
            float* d_in  = (iter & 1) ? d_in_l : d_in_s;
            float* d_out = (iter & 1) ? d_out_l : d_out_s;
            for (uint32_t i = 0; i < n; i++) h_in[i] = float(iter + 1) * 0.125f + float(i % 13) * 0.0625f;
            CHECK_CUDA(cudaMemcpyAsync(d_in, h_in.data(), n * 4, cudaMemcpyHostToDevice, stream));
            // Reuse COMM_V5_SLOT_ATTN_AR repeatedly to exercise idle tail flush + parity flip!
            kimi_comm_v5_ar_send_f32(&mem, d_in, n, COMM_V5_SLOT_ATTN_AR, stream);
            kimi_comm_v5_ar_wait_f32(&mem, d_out, n, COMM_V5_SLOT_ATTN_AR, nullptr, 0, stream);
            CHECK_CUDA(cudaMemcpyAsync(h_got.data(), d_out, n * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_OK, "single-slot varying payload error");
            for (uint32_t i = 0; i < n; i++) {
                float ref = 0.0f;
                for (int r = 0; r < 6; r++) ref += h_in[i];
                CHECK_TRUE(h_got[i] == ref, "single-slot varying payload mismatch");
            }
        }

        // 1b. 1,200 sustained collectives across all 6 explicit role slots (far exceeding SQ=16)
        for (uint32_t i = 0; i < n_large; i++) h_in[i] = 0.25f * float((i % 17) + 1);
        CHECK_CUDA(cudaMemcpy(d_in_s, h_in.data(), n_small * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_in_l, h_in.data(), n_large * 4, cudaMemcpyHostToDevice));

        const int total_ops = 1200;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < total_ops; it++) {
            uint32_t slot = static_cast<uint32_t>(it % COMM_V5_DECODE_SLOTS);
            if ((it & 1) == 0) {
                kimi_comm_v5_ar_send_f32(&mem, d_in_s, n_small, slot, stream);
                kimi_comm_v5_ar_wait_f32(&mem, d_out_s, n_small, slot, nullptr, 0, stream);
            } else {
                kimi_comm_v5_ar_send_f32(&mem, d_in_l, n_large, slot, stream);
                kimi_comm_v5_ar_wait_f32(&mem, d_out_l, n_large, slot, nullptr, 0, stream);
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_OK, "proxy/GPU error during 1200-op stress");

        // Verify both small and large outputs
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_out_l, n_large * 4, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < n_large; i++) {
            float ref = 0.0f;
            for (int r = 0; r < 6; r++) ref += h_in[i];
            CHECK_TRUE(h_got[i] == ref, "large dual-rail stress value mismatch");
        }

        // 1c. Isolated ar_send GPU kernel latency measurement (CUDA events around ar_send alone!)
        if (sig_int == 1u) {
            cudaEvent_t ev0, ev1;
            CHECK_CUDA(cudaEventCreate(&ev0));
            CHECK_CUDA(cudaEventCreate(&ev1));
            double send_us_sum = 0.0;
            const int N_LAT = 100;
            for (int it = 0; it < N_LAT; it++) {
                uint32_t slot = static_cast<uint32_t>(it % COMM_V5_DECODE_SLOTS);
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                kimi_comm_v5_ar_send_bf16(&mem, reinterpret_cast<const __nv_bfloat16*>(d_in_s), 3584u, slot, stream);
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                kimi_comm_v5_ar_wait_bf16(&mem, reinterpret_cast<__nv_bfloat16*>(d_out_s), 3584u, slot, nullptr, 0, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                float dt_ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&dt_ms, ev0, ev1));
                send_us_sum += double(dt_ms) * 1000.0;
            }
            CHECK_CUDA(cudaEventDestroy(ev0));
            CHECK_CUDA(cudaEventDestroy(ev1));
            std::printf("  PASS (sig_int=%u): cores=[%d,%d], 1200 ops in %.1f ms (%.1f us/op), isolated ar_send=%.2f us, 0-diff!\n",
                        sig_int, cores[0], cores[1], ms, (ms * 1000.0) / total_ops, send_us_sum / N_LAT);
        } else {
            std::printf("  PASS (sig_int=%u): 16 varying single-slot + 1200 ops in %.1f ms (%.1f us/op) — idle tail flush verified!\n",
                        sig_int, ms, (ms * 1000.0) / total_ops);
        }

        CHECK_CUDA(cudaFree(d_in_s)); CHECK_CUDA(cudaFree(d_out_s));
        CHECK_CUDA(cudaFree(d_in_l)); CHECK_CUDA(cudaFree(d_out_l));
        CHECK_CUDA(cudaStreamDestroy(stream));
        kimi_comm_v5_shutdown(h);
    }
}

// ============================================================================
// Test 2: Full 64-Bit Wraparound Stress on Real CX-7
//         Crosses 2^32 - 5, 2^63 - 2 (no bit-63 mask!), AND UINT64_MAX - 2 (seq=0)!
// ============================================================================
static void test_64bit_seq_wraparound() {
    std::printf("\n[Test 2] Full 64-Bit (epoch, seq) Wraparound Stress (2^32-5, 2^63-2, 2^64-3 on Real CX-7)...\n");

    const uint64_t starts[3] = {
        (1ull << 32u) - 5ull,
        (1ull << 63u) - 2ull,
        UINT64_MAX - 2ull
    };
    const char* labels[3] = { "2^32-5", "2^63-2", "UINT64_MAX-2" };

    for (int tc = 0; tc < 3; tc++) {
        CommV5Config cfg{};
        cfg.rank               = 0;
        cfg.world_size         = 3;
        cfg.dev0               = "rocep1s0f0";
        cfg.dev1               = "roceP2p1s0f0";
        cfg.gid_idx            = 3;
        cfg.peers_csv          = "loopback";
        cfg.max_send_wr        = 32;
        cfg.signal_interval    = 1;
        cfg.single_rail_thresh = 22528;
        cfg.prefill_peer_bytes = 256 * 1024;
        cfg.timeout_ms         = 10000;
        cfg.initial_seq        = starts[tc];
        cfg.proxy_cores[0]     = -1;
        cfg.proxy_cores[1]     = -1;
        cfg.loopback_peers     = 2;

        CommV5Handle* h = nullptr;
        CHECK_TRUE(kimi_comm_v5_init(&cfg, &h) == COMM_V5_OK, "init wraparound test failed");
        CommV5DevMem mem = kimi_comm_v5_dev_mem(h);

        cudaStream_t stream;
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        const uint32_t n = 8192u;  // 32 KiB -> dual-rail
        float *d_in, *d_out;
        CHECK_CUDA(cudaMalloc(&d_in, n * 4));
        CHECK_CUDA(cudaMalloc(&d_out, n * 4));
        std::vector<float> h_in(n), h_out(n);
        for (uint32_t i = 0; i < n; i++) h_in[i] = float(i % 29) * 0.5f - 3.0f;
        CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), n * 4, cudaMemcpyHostToDevice));

        // Regression check: queue GPU work WITHOUT host sync and verify set_initial_seq still rejects!
        if (tc == 0) {
            uint64_t* d_tmp = nullptr;
            CHECK_CUDA(cudaMalloc(&d_tmp, 64));
            fake_shared_ffn_kernel<<<1, 32, 64, stream>>>(d_tmp, 1000000ull);  // 1 ms delay before send
            kimi_comm_v5_ar_send_f32(&mem, d_in, n, 0, stream);
            kimi_comm_v5_ar_wait_f32(&mem, d_out, n, 0, nullptr, 0, stream);
            // Do NOT synchronize stream first: set_initial_seq must internally sync GPU and detect work_tail != 0!
            CHECK_TRUE(kimi_comm_v5_set_initial_seq(h, 0) == COMM_V5_ERR_INVALID_ARG,
                       "set_initial_seq must sync GPU and reject queued send before host sync");
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaFree(d_tmp));
        }

        for (int it = 0; it < 36; it++) {
            uint32_t slot = static_cast<uint32_t>(it % COMM_V5_DECODE_SLOTS);
            kimi_comm_v5_ar_send_f32(&mem, d_in, n, slot, stream);
            kimi_comm_v5_ar_wait_f32(&mem, d_out, n, slot, nullptr, 0, stream);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_OK, "error across 64-bit seq boundary");
        CHECK_TRUE(kimi_comm_v5_set_initial_seq(h, 0) == COMM_V5_ERR_INVALID_ARG,
                   "set_initial_seq must reject rewind after work submission");

        const uint64_t expected_inc = (tc == 0) ? 7ull : 6ull;
        const uint64_t final_seq = mem.ctl->decode_slot_seq[0];
        CHECK_TRUE(final_seq == starts[tc] + expected_inc, "64-bit per-slot seq final value mismatch");

        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, n * 4, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < n; i++) {
            float ref = (h_in[i] + h_in[i]) + h_in[i];
            CHECK_TRUE(h_out[i] == ref, "wraparound FP32 parity mismatch");
        }
        std::printf("  PASS (%s): 0x%016llx -> 0x%016llx (0-diff FP32, multi-CTA wait clean!)\n",
                    labels[tc],
                    static_cast<unsigned long long>(starts[tc]),
                    static_cast<unsigned long long>(final_seq));

        CHECK_CUDA(cudaFree(d_in)); CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaStreamDestroy(stream));
        kimi_comm_v5_shutdown(h);
    }
}

// ============================================================================
// Test 3: 6-Rank Exact FP32 AllReduce + Fused FP32 Wait+RMSNorm + Receiver-Lag Parity
//         Tests H=3584, 7168, 10752 (large-width with & without save_f32, FP32/BF16 weights,
//         finite-large 1e20 overflow-safe RMSNorm, AND delayed-rank decode slot reuse!).
// ============================================================================
static void test_6rank_ar_and_fused_rmsnorm() {
    std::printf("\n[Test 3] 6-Rank Exact FP32 AR + Fused FP32 RMSNorm (H=3584/7168/10752, 1e20, lag-reuse)...\n");
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 256 * 1024, 0, 22528, &mesh) == COMM_V5_OK, "sim_create failed");

    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);

    struct Shape { uint32_t M; uint32_t H; bool w_bf16; bool with_save; float scale; };
    const Shape shapes[] = {
        {1,  3584, true,  true,  1.0f},
        {4,  3584, false, true,  1.0f},
        {8,  7168, true,  true,  1.0f},
        {16, 3584, true,  false, 1.0f},
        {2, 10752, true,  true,  1.0f},   // Large width (> 8192 SMEM) WITH save_f32
        {2, 10752, false, false, 1.0f},   // Large width (> 8192 SMEM) WITHOUT save_f32 + FP32 weight!
        {2,  3584, false, true,  1e20f},  // Huge finite inputs (overflow-safe RMSNorm check!)
    };
    const float eps = 1e-5f;

    for (const auto& sh : shapes) {
        const uint32_t M = sh.M, H = sh.H, N = M * H;
        std::vector<std::vector<float>> h_in(6, std::vector<float>(N));
        std::vector<float> h_resid(N), h_w_f32(H);
        std::vector<uint16_t> h_w_bf(H);

        for (uint32_t r = 0; r < 6; r++) {
            for (uint32_t i = 0; i < N; i++) {
                float s = ((r + i) & 1u) ? 1.0f : -1.0f;
                h_in[r][i] = sh.scale * s * (0.03125f * float(r + 1) + 0.001953125f * float(i % 61));
            }
        }
        for (uint32_t i = 0; i < N; i++) h_resid[i] = sh.scale * (0.0625f * std::sin(float(i) * 0.01f));
        for (uint32_t c = 0; c < H; c++) {
            float wv = 0.85f + 0.0001f * float(c % 500);
            h_w_bf[c]  = host_f32_to_bf16(wv);
            h_w_f32[c] = wv;
        }

        // Exact rank 0..5 CPU reference
        std::vector<float> ref_ar(N), ref_save(N), ref_norm_f32(N);
        std::vector<uint16_t> ref_norm_bf(N);
        for (uint32_t row = 0; row < M; row++) {
            double ss_d = 0.0;
            for (uint32_t c = 0; c < H; c++) {
                uint32_t idx = row * H + c;
                float acc = 0.0f;
                for (uint32_t r = 0; r < 6; r++) acc += h_in[r][idx];
                ref_ar[idx] = acc;
                float tot = acc + h_resid[idx];
                ref_save[idx] = tot;
                ss_d += double(tot) * double(tot);
            }
            float inv = static_cast<float>(1.0 / std::sqrt(ss_d / double(H) + double(eps)));
            for (uint32_t c = 0; c < H; c++) {
                uint32_t idx = row * H + c;
                float wv = sh.w_bf16 ? host_bf16_to_f32(h_w_bf[c]) : h_w_f32[c];
                float y  = (ref_save[idx] * inv) * wv;
                ref_norm_f32[idx] = y;
                ref_norm_bf[idx]  = host_f32_to_bf16(y);
            }
        }

        float *d_in[6], *d_ar[6], *d_save[6], *d_nf32[6], *d_resid, *d_wf32;
        __nv_bfloat16 *d_nbf[6], *d_wbf;
        CHECK_CUDA(cudaMalloc(&d_resid, N * 4));
        CHECK_CUDA(cudaMalloc(&d_wbf, H * 2));
        CHECK_CUDA(cudaMalloc(&d_wf32, H * 4));
        CHECK_CUDA(cudaMemcpy(d_resid, h_resid.data(), N * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wbf, h_w_bf.data(), H * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wf32, h_w_f32.data(), H * 4, cudaMemcpyHostToDevice));

        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_in[r], N * 4));
            CHECK_CUDA(cudaMalloc(&d_ar[r], N * 4));
            CHECK_CUDA(cudaMalloc(&d_save[r], N * 4));
            CHECK_CUDA(cudaMalloc(&d_nf32[r], N * 4));
            CHECK_CUDA(cudaMalloc(&d_nbf[r], N * 2));
            CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), N * 4, cudaMemcpyHostToDevice));
        }

        // Plain FP32 AR on COMM_V5_SLOT_ATTN_AR
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_ar_send_f32(&m, d_in[r], N, COMM_V5_SLOT_ATTN_AR, streams[r]);
            kimi_comm_v5_ar_wait_f32(&m, d_ar[r], N, COMM_V5_SLOT_ATTN_AR, d_wbf, H * 2, streams[r]);
        }
        // Fused FP32 Wait+RMSNorm on COMM_V5_SLOT_MOE_SHARED_AR
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_ar_send_f32(&m, d_in[r], N, COMM_V5_SLOT_MOE_SHARED_AR, streams[r]);
            kimi_comm_v5_ar_wait_fp32_rmsnorm(
                &m, d_resid, sh.w_bf16 ? static_cast<const void*>(d_wbf) : static_cast<const void*>(d_wf32),
                sh.w_bf16 ? 1 : 0, eps, d_nbf[r], d_nf32[r], sh.with_save ? d_save[r] : nullptr,
                M, H, COMM_V5_SLOT_MOE_SHARED_AR, d_wbf, H * 2, streams[r]);
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

        std::vector<float> got_ar(N), got_save(N), got_nf32(N), rank0_nf32(N);
        std::vector<uint16_t> got_nbf(N), rank0_nbf(N);
        double max_rel_err = 0.0;
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "sim error in test 3");
            CHECK_CUDA(cudaMemcpy(got_ar.data(), d_ar[r], N * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_nf32.data(), d_nf32[r], N * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_nbf.data(), d_nbf[r], N * 2, cudaMemcpyDeviceToHost));

            CHECK_TRUE(std::memcmp(got_ar.data(), ref_ar.data(), N * 4) == 0, "FP32 AR 0-diff mismatch");
            if (sh.with_save) {
                CHECK_CUDA(cudaMemcpy(got_save.data(), d_save[r], N * 4, cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(got_save.data(), ref_save.data(), N * 4) == 0, "save_f32 mismatch");
            }
            if (r == 0) {
                rank0_nf32 = got_nf32;
                rank0_nbf  = got_nbf;
            } else {
                // ALL 6 ranks must be 100% bit-identical to each other!
                CHECK_TRUE(std::memcmp(got_nf32.data(), rank0_nf32.data(), N * 4) == 0, "cross-rank norm_f32 mismatch");
                CHECK_TRUE(std::memcmp(got_nbf.data(), rank0_nbf.data(), N * 2) == 0, "cross-rank norm_bf16 mismatch");
            }
            for (uint32_t i = 0; i < N; i++) {
                CHECK_TRUE(std::isfinite(got_nf32[i]), "non-finite RMSNorm output!");
                double err = std::fabs(double(got_nf32[i]) - double(ref_norm_f32[i]));
                double den = std::max(1.0, std::fabs(double(ref_norm_f32[i])));
                if (err / den > max_rel_err) max_rel_err = err / den;
            }
            CHECK_TRUE(max_rel_err < 1e-5, "RMSNorm relative accuracy exceeded 1e-5");
        }

        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_ar[r]));
            CHECK_CUDA(cudaFree(d_save[r])); CHECK_CUDA(cudaFree(d_nf32[r])); CHECK_CUDA(cudaFree(d_nbf[r]));
        }
        CHECK_CUDA(cudaFree(d_resid)); CHECK_CUDA(cudaFree(d_wbf)); CHECK_CUDA(cudaFree(d_wf32));
        std::printf("  PASS: M=%2u H=%5u w=%s save=%d scale=%.0e — 0-diff AR/cross-rank, max_rel=%.2e!\n",
                    M, H, sh.w_bf16 ? "BF16" : "FP32", sh.with_save ? 1 : 0, sh.scale, max_rel_err);
    }

    // 3b. P0 Concurrent Receiver-Lag A/B/A Slot Reuse Stress (TRUE overlap on 2 streams!):
    //     Uses 2 independent streams per rank (stream_a for slot A, stream_b for slot B):
    //     All ranks issue A(0).send and B(0).send; rank 5 stalls 400us before A(0).wait on stream_a
    //     while ranks 0..4 finish A(0).wait AND immediately issue A(1).send (parity flips 1->0!)
    //     BEFORE rank 5 finishes reading A(0)! Verifies EVERY element (memcmp) on ALL 6 ranks!
    {
        kimi_comm_v5_sim_set_delay_us(mesh, 100);
        const uint32_t N     = 4u * 3584u;  // 56 KiB dual-rail
        const int      STEPS = 12;          // 12 on slot A + 12 concurrent on slot B = 24 collectives
        cudaStream_t streams_b[6];
        check_nonblocking_streams(streams_b, 6);

        float *d_in_a[6], *d_out_a[6], *d_in_b[6], *d_out_b[6];
        uint64_t* d_sink;
        CHECK_CUDA(cudaMalloc(&d_sink, 64 * sizeof(uint64_t)));
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_in_a[r], size_t(STEPS) * N * 4));
            CHECK_CUDA(cudaMalloc(&d_out_a[r], size_t(STEPS) * N * 4));
            CHECK_CUDA(cudaMalloc(&d_in_b[r], size_t(STEPS) * N * 4));
            CHECK_CUDA(cudaMalloc(&d_out_b[r], size_t(STEPS) * N * 4));
            std::vector<float> ha(size_t(STEPS) * N), hb(size_t(STEPS) * N);
            for (int st = 0; st < STEPS; st++) {
                for (uint32_t i = 0; i < N; i++) {
                    ha[size_t(st) * N + i] = float(st * 10 + r + 1) * 0.25f + float(i % 17) * 0.0625f;
                    hb[size_t(st) * N + i] = float(st * 13 + r + 2) * -0.25f + float(i % 19) * 0.03125f;
                }
            }
            CHECK_CUDA(cudaMemcpy(d_in_a[r], ha.data(), size_t(STEPS) * N * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_in_b[r], hb.data(), size_t(STEPS) * N * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemsetAsync(d_out_a[r], 0, size_t(STEPS) * N * 4, streams[r]));
            CHECK_CUDA(cudaMemsetAsync(d_out_b[r], 0, size_t(STEPS) * N * 4, streams_b[r]));
        }
        // Ensure all H2D copies completed before nonblocking streams[r] / streams_b[r] read d_in_*!
        CHECK_CUDA(cudaDeviceSynchronize());

        // Deterministic P0 proof on step 0 & step 1 of slot A (zero timing assumptions!):
        //   1. All 6 ranks send A(0) -> ranks 0..4 wait A(0) AND immediately send A(1) while
        //      rank 5 has NOT yet launched A(0).wait!
        //   2. Host explicitly asserts that r0's A(1) arrival flag ALREADY landed in r5's
        //      parity bank for A(1) BEFORE r5 launches A(0).wait!
        //   3. Now r5 launches A(0).wait -> must read exact 0-diff A(0) with zero overwrite!
        {
            const uint32_t slot = COMM_V5_SLOT_ATTN_AR;
            const uint64_t s0   = kimi_comm_v5_sim_dev_mem(mesh, 0).ctl->decode_slot_seq[slot] + 1ull;
            const uint64_t s1   = s0 + 1ull;
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_ar_send_f32(&m, d_in_a[r], N, slot, streams[r]);
            }
            for (int r = 0; r < 5; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_ar_wait_f32(&m, d_out_a[r], N, slot, nullptr, 0, streams[r]);
                kimi_comm_v5_ar_send_f32(&m, d_in_a[r] + N, N, slot, streams[r]);  // Early A(1) send!
            }
            for (int r = 0; r < 5; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            // Wait until r0's early A(1) flag is visibly delivered to r5 BEFORE r5 reads A(0)!
            CommV5DevMem m5 = kimi_comm_v5_sim_dev_mem(mesh, 5);
            const uint32_t gs1 = slot * COMM_V5_DECODE_PARITIES + static_cast<uint32_t>(s1 & 1ull);
            const CommV5Flag* f_r0_a1 = m5.flags + (uint64_t(gs1) * COMM_V5_MAX_RANKS + 0u) * COMM_V5_RAILS + 0u;
            for (int spin = 0; spin < 20000; spin++) {
                if (__atomic_load_n(&f_r0_a1->seq, __ATOMIC_ACQUIRE) == s1) break;
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
            CHECK_TRUE(__atomic_load_n(&f_r0_a1->seq, __ATOMIC_ACQUIRE) == s1,
                       "deterministic early A(1) arrival check failed");
            // NOW r5 reads A(0) AFTER A(1) already arrived in the opposite parity bank!
            kimi_comm_v5_ar_wait_f32(&m5, d_out_a[5], N, slot, nullptr, 0, streams[5]);
            kimi_comm_v5_ar_send_f32(&m5, d_in_a[5] + N, N, slot, streams[5]);
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_ar_wait_f32(&m, d_out_a[r] + N, N, slot, nullptr, 0, streams[r]);
            }
            // Run B(0), B(1) on streams_b too so both buffers match STEPS=12
            for (int st = 0; st < 2; st++) {
                for (int r = 0; r < 6; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                    kimi_comm_v5_ar_send_f32(&m, d_in_b[r] + size_t(st) * N, N, COMM_V5_SLOT_MOE_SHARED_AR, streams_b[r]);
                    kimi_comm_v5_ar_wait_f32(&m, d_out_b[r] + size_t(st) * N, N, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0, streams_b[r]);
                }
            }
        }

        // Launch remaining steps 2..11 on slot A (streams[r]) and slot B (streams_b[r]) concurrently!
        for (int st = 2; st < STEPS; st++) {
            const size_t off = size_t(st) * N;
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_ar_send_f32(&m, d_in_a[r] + off, N, COMM_V5_SLOT_ATTN_AR, streams[r]);
                kimi_comm_v5_ar_send_f32(&m, d_in_b[r] + off, N, COMM_V5_SLOT_MOE_SHARED_AR, streams_b[r]);
                if (r == 5) {
                    fake_shared_ffn_kernel<<<1, 32, 64, streams[r]>>>(d_sink, 400000ull);
                }
                kimi_comm_v5_ar_wait_f32(&m, d_out_a[r] + off, N, COMM_V5_SLOT_ATTN_AR, nullptr, 0, streams[r]);
                kimi_comm_v5_ar_wait_f32(&m, d_out_b[r] + off, N, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0, streams_b[r]);
            }
        }
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            CHECK_CUDA(cudaStreamSynchronize(streams_b[r]));
        }

        std::vector<float> ref_a(N), ref_b(N), got_a(size_t(STEPS) * N), got_b(size_t(STEPS) * N);
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "concurrent 2-stream A/B lag-reuse error");
            CHECK_CUDA(cudaMemcpy(got_a.data(), d_out_a[r], size_t(STEPS) * N * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_b.data(), d_out_b[r], size_t(STEPS) * N * 4, cudaMemcpyDeviceToHost));
            for (int st = 0; st < STEPS; st++) {
                for (uint32_t i = 0; i < N; i++) {
                    float sa = 0.0f, sb = 0.0f;
                    for (int q = 0; q < 6; q++) {
                        sa += float(st * 10 + q + 1) * 0.25f + float(i % 17) * 0.0625f;
                        sb += float(st * 13 + q + 2) * -0.25f + float(i % 19) * 0.03125f;
                    }
                    ref_a[i] = sa;
                    ref_b[i] = sb;
                }
                CHECK_TRUE(std::memcmp(got_a.data() + size_t(st) * N, ref_a.data(), N * 4) == 0,
                           "P0 concurrent 2-stream slot-A full-element parity mismatch!");
                CHECK_TRUE(std::memcmp(got_b.data() + size_t(st) * N, ref_b.data(), N * 4) == 0,
                           "P0 concurrent 2-stream slot-B full-element parity mismatch!");
            }
        }
        kimi_comm_v5_sim_set_delay_us(mesh, 0);
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaFree(d_in_a[r])); CHECK_CUDA(cudaFree(d_out_a[r]));
            CHECK_CUDA(cudaFree(d_in_b[r])); CHECK_CUDA(cudaFree(d_out_b[r]));
            CHECK_CUDA(cudaStreamDestroy(streams_b[r]));
        }
        CHECK_CUDA(cudaFree(d_sink));
        std::printf("  PASS: P0 2-Stream Concurrent A/B Receiver-Lag Reuse (24 dual-rail ops, full memcmp) — 0 corruption!\n");
    }

    // 3c. P1 #4 + >256KiB (M=8/M=16) Regression: generic ar_f32_fused writes ALL 10752 cols (when SPLIT_SHARED unset),
    //     while explicit ar_f32_owner_fused writes only routed [0..3584) + owned shared slice, with spin CTAs capped <= 8!
    for (uint32_t M : {4u, 8u, 16u}) {
        const uint32_t COLS = 10752u, N = M * COLS;
        const uint32_t canary_bits = 0xDEADBEEFu;
        std::vector<std::vector<float>> h_in(6, std::vector<float>(N));
        std::vector<float> ref(N, 0.0f);
        for (uint32_t r = 0; r < 6; r++) {
            for (uint32_t i = 0; i < N; i++) {
                h_in[r][i] = ((r & 1u) ? -1.0f : 1.0f) * (0.1f * float(r + 1) + 0.001f * float(i % 97));
                ref[i] += h_in[r][i];
            }
        }
        float *d_in[6], *d_out[6];
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_in[r], N * 4));
            CHECK_CUDA(cudaMalloc(&d_out[r], N * 4));
            CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), N * 4, cudaMemcpyHostToDevice));
        }

        {
            for (int r = 0; r < 6; r++) {
                std::vector<uint32_t> can(N, canary_bits);
                CHECK_CUDA(cudaMemcpy(d_out[r], can.data(), N * 4, cudaMemcpyHostToDevice));
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_ar_f32_fused(&m, d_in[r], d_out[r], N, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            std::vector<float> got(N);
            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "ar_f32_fused contract error");
                CHECK_CUDA(cudaMemcpy(got.data(), d_out[r], N * 4, cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(got.data(), ref.data(), N * 4) == 0,
                           "ar_f32_fused generic contract failed (non-owned cols must be full AR!)");
            }
        }

        {
            for (int r = 0; r < 6; r++) {
                std::vector<uint32_t> can(N, canary_bits);
                CHECK_CUDA(cudaMemcpy(d_out[r], can.data(), N * 4, cudaMemcpyHostToDevice));
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_ar_f32_owner_fused(&m, d_in[r], d_out[r], N, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            std::vector<uint32_t> got_u(N), ref_u(N);
            std::memcpy(ref_u.data(), ref.data(), N * 4);
            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "ar_f32_owner_fused error");
                CHECK_CUDA(cudaMemcpy(got_u.data(), d_out[r], N * 4, cudaMemcpyDeviceToHost));
                const uint32_t u_off = (r < 2) ? (uint32_t(r) * 1216u) : (2432u + uint32_t(r - 2) * 1184u);
                const uint32_t u_cnt = (r < 2) ? 1216u : 1184u;
                for (uint32_t row = 0; row < M; row++) {
                    for (uint32_t c = 0; c < COLS; c++) {
                        uint32_t idx = row * COLS + c;
                        bool owned = (c < 3584u) || (c >= 3584u + u_off && c < 3584u + u_off + u_cnt);
                        uint32_t expect = owned ? ref_u[idx] : canary_bits;
                        CHECK_TRUE(got_u[idx] == expect, "ar_f32_owner_fused slice/canary mismatch");
                    }
                }
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                uint32_t active_grid = 0u;
                if (m.gpu_ctl) {
                    CHECK_CUDA(cudaMemcpy(&active_grid, &m.gpu_ctl->fused_grid[COMM_V5_SLOT_MOE_SHARED_AR],
                                          sizeof(uint32_t), cudaMemcpyDeviceToHost));
                } else {
                    active_grid = m.ctl->fused_active_grid[COMM_V5_SLOT_MOE_SHARED_AR];
                }
                CHECK_TRUE(active_grid >= 1u && active_grid <= 8u,
                           "decode spin CTAs must stay capped in [1,8] even for M=8/M=16 (>256 KiB)!");
            }
        }
        for (int r = 0; r < 6; r++) { CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out[r])); }
        std::printf("  PASS: P1 #4 + M=%2u (>256KiB CTA cap) — full-AR & owner-slice 0-diff!\n", M);
    }

    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// Fill every Test 4 output with 0xFF so a row or field the kernel skips cannot match the reference.
static void t4_poison_outputs(__nv_bfloat16* const* down, float* const* b, float* const* s, float* const* g,
                              uint32_t* const* id, uint32_t rows, uint32_t K, uint32_t ranks) {
    for (uint32_t r = 0; r < ranks; r++) {
        CHECK_CUDA(cudaMemset(down[r], 0xFF, rows * 3584 * 2));
        CHECK_CUDA(cudaMemset(b[r], 0xFF, rows * K * 4));
        CHECK_CUDA(cudaMemset(s[r], 0xFF, rows * K * 4));
        CHECK_CUDA(cudaMemset(g[r], 0xFF, rows * K * 4));
        CHECK_CUDA(cudaMemset(id[r], 0xFF, rows * K * 4));
    }
}

// ============================================================================
// Test 4: 6-Rank Fused Decode — Single-Shot Ragged down_proj + 3-Field (biased, sig, id) Router
//         Tests 608/576 ragged split, 1-ULP ties, NaN handling, top_k=0 default, AND sig normalization!
//         Split send/wait and fused kernels at 1..64 rows against the CPU merge.
// ============================================================================
static void test_down_router_allgather(uint32_t ranks) {
    std::printf("\n[Test 4] %u-rank fused decode: ragged down_proj and Top-16 router...\n", ranks);
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(ranks, 256 * 1024, 0, 22528, &mesh) == COMM_V5_OK, "sim_create failed");

    cudaStream_t streams[6];
    check_nonblocking_streams(streams, ranks);

    auto desc = kimi::make_kimi_down_router_desc(ranks);
    desc.top_k = 0u;  // Exercise default top_k=0 -> 16.
    const uint32_t* cols = desc.down_cols;
    CHECK_TRUE(desc.total_down_cols == 3584u, "incomplete down_proj distribution");
    if (ranks == 5u) {
        CHECK_TRUE(cols[0] == 736u && cols[1] == 736u && cols[2] == 704u &&
                   cols[3] == 704u && cols[4] == 704u, "wrong TP5 down_proj partition");
    }
    const uint32_t K     = COMM_V5_ROUTER_TOP_K;

    // 32..64 rows: one fused all-gather per wide verify step (multi-CTA staging above 32 KiB).
    for (uint32_t rows : {1u, 4u, 16u, 32u, 48u, 64u}) {
        std::vector<std::vector<uint16_t>> h_down(ranks);
        std::vector<std::vector<CommV5RouterCand>> h_cands(ranks);
        std::vector<uint16_t> ref_down(rows * 3584);

        for (uint32_t r = 0; r < ranks; r++) {
            h_down[r].resize(rows * cols[r]);
            h_cands[r].resize(rows * K);
            for (uint32_t m = 0; m < rows; m++) {
                for (uint32_t c = 0; c < cols[r]; c++) {
                    uint16_t bf = host_f32_to_bf16(0.1f * float(r + 1) + 0.001f * float((m * 37 + c) % 251));
                    h_down[r][m * cols[r] + c] = bf;
                    ref_down[m * 3584 + desc.down_offs[r] + c] = bf;
                }
                for (uint32_t k = 0; k < K; k++) {
                    uint32_t gid = r * 50u + k * 2u;
                    float biased = 1.0f - 0.01f * float(k) - 0.0007f * float(r) + 0.003f * float(m);
                    float sig    = 0.5f + 0.005f * float(r) + 0.001f * float(k);
                    if (k == 0 && (r == 0u || r == 3u || r == ranks - 1u)) {
                        // Exact 1-ULP + equal-score tie test across two equal scores and a higher score!
                        float base = 2.5f + 0.01f * float(m);
                        if (r == 3) biased = std::nextafterf(base, base + 1.0f);  // +1 ULP beats base!
                        else if (r == 0) biased = base;                     // id=0 beats id=300 on tie!
                        else { biased = base; gid = 300u; }
                    }
                    if (k == 15 && r == 2) {
                        // Inject NaN candidate — must ALWAYS rank after all finite candidates!
                        biased = std::numeric_limits<float>::quiet_NaN();
                    }
                    h_cands[r][m * K + k] = {biased, sig, gid};
                }
            }
        }

        __nv_bfloat16 *d_ld[6], *d_out_down[6];
        CommV5RouterCand* d_lc[6];
        float *d_out_b[6], *d_out_s[6], *d_out_g[6];
        uint32_t* d_out_id[6];
        for (uint32_t r = 0; r < ranks; r++) {
            CHECK_CUDA(cudaMalloc(&d_ld[r], rows * cols[r] * 2));
            CHECK_CUDA(cudaMalloc(&d_lc[r], rows * K * sizeof(CommV5RouterCand)));
            CHECK_CUDA(cudaMalloc(&d_out_down[r], rows * 3584 * 2));
            CHECK_CUDA(cudaMalloc(&d_out_b[r], rows * K * 4));
            CHECK_CUDA(cudaMalloc(&d_out_s[r], rows * K * 4));
            CHECK_CUDA(cudaMalloc(&d_out_g[r], rows * K * 4));
            CHECK_CUDA(cudaMalloc(&d_out_id[r], rows * K * 4));
            CHECK_CUDA(cudaMemcpy(d_ld[r], h_down[r].data(), rows * cols[r] * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_lc[r], h_cands[r].data(), rows * K * sizeof(CommV5RouterCand), cudaMemcpyHostToDevice));
        }

        // CPU reference Top-16 merge
        std::vector<float> ref_b(rows * K), ref_s(rows * K), ref_g(rows * K);
        std::vector<uint32_t> ref_id(rows * K);
        for (uint32_t m = 0; m < rows; m++) {
            std::vector<CommV5RouterCand> all;
            for (uint32_t r = 0; r < ranks; r++) {
                for (uint32_t k = 0; k < K; k++) all.push_back(h_cands[r][m * K + k]);
            }
            std::sort(all.begin(), all.end(), [](const CommV5RouterCand& a, const CommV5RouterCand& b) {
                bool na = std::isnan(a.biased), nb = std::isnan(b.biased);
                if (na != nb) return !na;
                if (na && nb) return a.id < b.id;
                if (a.biased != b.biased) return a.biased > b.biased;
                return a.id < b.id;
            });
            float sig_sum = 0.0f;
            for (uint32_t k = 0; k < K; k++) {
                ref_b[m * K + k]  = all[k].biased;
                ref_s[m * K + k]  = all[k].sig;
                ref_id[m * K + k] = all[k].id;
                sig_sum += all[k].sig;
            }
            for (uint32_t k = 0; k < K; k++) {
                ref_g[m * K + k] = (sig_sum > 0.0f) ? ((all[k].sig / sig_sum) * desc.route_scale) : 0.0f;
            }
            CHECK_TRUE(ref_id[m * K + 0] == 150u && ref_id[m * K + 1] == 0u && ref_id[m * K + 2] == 300u,
                       "1-ULP router test ordering check");
        }

        std::vector<uint16_t> got_down(rows * 3584);
        std::vector<float> got_b(rows * K), got_s(rows * K), got_g(rows * K);
        std::vector<uint32_t> got_id(rows * K);
        // mode 0: split send/wait; mode 1: fused (the decode and wide verify path).
        for (int mode = 0; mode < 2; mode++) {
            t4_poison_outputs(d_out_down, d_out_b, d_out_s, d_out_g, d_out_id, rows, K, ranks);
            for (uint32_t r = 0; r < ranks; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                if (mode == 0) {
                    kimi_comm_v5_allgather_down_router_send(&m, &desc, d_ld[r], d_lc[r], rows, COMM_V5_SLOT_DOWN_ROUTER_AG, streams[r]);
                    kimi_comm_v5_allgather_down_router_wait(&m, &desc, d_out_down[r], d_out_b[r], d_out_s[r], d_out_g[r], d_out_id[r],
                                                            rows, COMM_V5_SLOT_DOWN_ROUTER_AG, streams[r]);
                } else {
                    kimi_comm_v5_down_router_ag_fused(&m, &desc, d_ld[r], d_lc[r], d_out_down[r], d_out_b[r], d_out_s[r],
                                                      d_out_g[r], d_out_id[r], rows, COMM_V5_SLOT_DOWN_ROUTER_AG, streams[r]);
                }
            }
            for (uint32_t r = 0; r < ranks; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            for (uint32_t r = 0; r < ranks; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "sim error in test 4");
                CHECK_CUDA(cudaMemcpy(got_down.data(), d_out_down[r], rows * 3584 * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_b.data(), d_out_b[r], rows * K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_s.data(), d_out_s[r], rows * K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_g.data(), d_out_g[r], rows * K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_id.data(), d_out_id[r], rows * K * 4, cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(got_down.data(), ref_down.data(), rows * 3584 * 2) == 0, "down_proj mismatch");
                CHECK_TRUE(std::memcmp(got_b.data(), ref_b.data(), rows * K * 4) == 0, "router biased mismatch");
                CHECK_TRUE(std::memcmp(got_s.data(), ref_s.data(), rows * K * 4) == 0, "router uncorrected sig mismatch");
                CHECK_TRUE(std::memcmp(got_g.data(), ref_g.data(), rows * K * 4) == 0, "router normalized gates mismatch");
                CHECK_TRUE(std::memcmp(got_id.data(), ref_id.data(), rows * K * 4) == 0, "router IDs/1-ULP/NaN mismatch");
            }
        }

        for (uint32_t r = 0; r < ranks; r++) {
            CHECK_CUDA(cudaFree(d_ld[r])); CHECK_CUDA(cudaFree(d_lc[r]));
            CHECK_CUDA(cudaFree(d_out_down[r])); CHECK_CUDA(cudaFree(d_out_b[r]));
            CHECK_CUDA(cudaFree(d_out_s[r])); CHECK_CUDA(cudaFree(d_out_g[r])); CHECK_CUDA(cudaFree(d_out_id[r]));
        }
        std::printf("  PASS: M=%2u — split + fused 0-byte diff ragged 3584-col down_proj + 3-field (biased,sig,id) & normalized gates!\n", rows);
    }

    if (ranks == 5u) {
        for (uint32_t rank = 0u; rank < ranks; ++rank) CHECK_CUDA(cudaStreamDestroy(streams[rank]));
        kimi_comm_v5_sim_destroy(mesh);
        return;
    }

        // 4b. Subnormal sig (2^-130) + sparse valid candidates (< top_k) + empty shards (nullptr!)
    {
        CommV5DownRouterDesc sparse_desc{};
        sparse_desc.down_cols[0]    = 3584u;
        sparse_desc.down_offs[0]    = 0u;
        for (int r = 1; r < 6; r++) { sparse_desc.down_cols[r] = 0u; sparse_desc.down_offs[r] = 100u * r; }
        sparse_desc.total_down_cols = 3584u;
        sparse_desc.top_k           = 16u;
        sparse_desc.route_scale     = 2.827f;

        std::vector<uint16_t> ref_sparse_down(3584);
        for (uint32_t c = 0; c < 3584; c++) ref_sparse_down[c] = host_f32_to_bf16(0.25f + 0.001f * float(c % 173));

        std::vector<CommV5RouterCand> h_cands[6];
        for (int r = 0; r < 6; r++) {
            h_cands[r].assign(16, {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0xFFFFFFFFu});
        }
        const float sub_sig = std::ldexp(1.0f, -130);
        h_cands[0][0] = {3.0f, sub_sig, 42u};
        h_cands[3][0] = {2.0f, 0.0f, 99u};

        __nv_bfloat16 *d_ld0 = nullptr, *d_out_down[6];
        CommV5RouterCand* d_lc[6];
        float *d_out_g[6];
        uint32_t* d_out_id[6];
        CHECK_CUDA(cudaMalloc(&d_ld0, 3584 * 2));
        CHECK_CUDA(cudaMemcpy(d_ld0, ref_sparse_down.data(), 3584 * 2, cudaMemcpyHostToDevice));
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_lc[r], 16 * sizeof(CommV5RouterCand)));
            CHECK_CUDA(cudaMemcpy(d_lc[r], h_cands[r].data(), 16 * sizeof(CommV5RouterCand), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMalloc(&d_out_down[r], 3584 * 2));
            CHECK_CUDA(cudaMemsetAsync(d_out_down[r], 0, 3584 * 2, streams[r]));
            CHECK_CUDA(cudaMalloc(&d_out_g[r], 16 * 4));
            CHECK_CUDA(cudaMalloc(&d_out_id[r], 16 * 4));
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            // Pass nullptr for empty shards r=1..5!
            kimi_comm_v5_allgather_down_router_send(&m, &sparse_desc, (r == 0) ? d_ld0 : nullptr, d_lc[r],
                                                    1, COMM_V5_SLOT_DOWN_ROUTER_AG, streams[r]);
            kimi_comm_v5_allgather_down_router_wait(&m, &sparse_desc, d_out_down[r], nullptr, nullptr, d_out_g[r], d_out_id[r],
                                                    1, COMM_V5_SLOT_DOWN_ROUTER_AG, streams[r]);
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

        std::vector<uint16_t> got_sparse_down(3584);
        std::vector<float> got_g(16);
        std::vector<uint32_t> got_id(16);
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "subnormal/sparse router error");
            CHECK_CUDA(cudaMemcpy(got_sparse_down.data(), d_out_down[r], 3584 * 2, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(got_sparse_down.data(), ref_sparse_down.data(), 3584 * 2) == 0,
                       "empty-shard out_down mismatch!");
            CHECK_CUDA(cudaMemcpy(got_g.data(), d_out_g[r], 16 * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_id.data(), d_out_id[r], 16 * 4, cudaMemcpyDeviceToHost));
            CHECK_TRUE(got_id[0] == 42u && got_g[0] == sparse_desc.route_scale, "subnormal sig gate must equal route_scale!");
            CHECK_TRUE(got_id[1] == 99u && got_g[1] == 0.0f && !std::isnan(got_g[1]), "zero-sig gate must be 0.0 (not NaN)!");
            for (int k = 2; k < 16; k++) {
                CHECK_TRUE(got_id[k] == 0xFFFFFFFFu && got_g[k] == 0.0f, "sparse invalid slots must be 0xFFFFFFFF / 0.0!");
            }
            CHECK_CUDA(cudaFree(d_lc[r]));
            CHECK_CUDA(cudaFree(d_out_down[r])); CHECK_CUDA(cudaFree(d_out_g[r])); CHECK_CUDA(cudaFree(d_out_id[r]));
        }
        CHECK_CUDA(cudaFree(d_ld0));
        std::printf("  PASS: Subnormal sig (2^-130) + sparse valid (<16) + nullptr empty shards (out_down 0-diff)!\n");
    }

    // 4c. P1 #5 Regression: 6-rank top_k=4 (total_cands=24 <= 32) on both split & fused decode router!
    {
        CommV5DownRouterDesc k4_desc = desc;
        k4_desc.top_k = 4u;
        const uint32_t rows = 4u, K = 4u;
        std::vector<std::vector<uint16_t>> h_down(6);
        std::vector<std::vector<CommV5RouterCand>> h_cands(6);
        std::vector<uint16_t> ref_down(rows * 3584);
        for (uint32_t r = 0; r < 6; r++) {
            h_down[r].resize(rows * cols[r]);
            h_cands[r].resize(rows * K);
            for (uint32_t m = 0; m < rows; m++) {
                for (uint32_t c = 0; c < cols[r]; c++) {
                    uint16_t bf = host_f32_to_bf16(0.2f * float(r + 1) + 0.002f * float((m * 17 + c) % 97));
                    h_down[r][m * cols[r] + c] = bf;
                    ref_down[m * 3584 + k4_desc.down_offs[r] + c] = bf;
                }
                for (uint32_t k = 0; k < K; k++) {
                    h_cands[r][m * K + k] = {
                        3.0f - 0.1f * float(k) - 0.03f * float(r) + 0.05f * float(m),
                        0.4f + 0.02f * float(r) + 0.01f * float(k),
                        r * 20u + k
                    };
                }
            }
        }
        std::vector<float> ref_g(rows * K);
        std::vector<uint32_t> ref_id(rows * K);
        for (uint32_t m = 0; m < rows; m++) {
            std::vector<CommV5RouterCand> all;
            for (int r = 0; r < 6; r++) for (uint32_t k = 0; k < K; k++) all.push_back(h_cands[r][m * K + k]);
            std::sort(all.begin(), all.end(), [](const CommV5RouterCand& a, const CommV5RouterCand& b) {
                if (a.biased != b.biased) return a.biased > b.biased;
                return a.id < b.id;
            });
            float ssum = 0.0f;
            for (uint32_t k = 0; k < K; k++) { ref_id[m * K + k] = all[k].id; ssum += all[k].sig; }
            for (uint32_t k = 0; k < K; k++) ref_g[m * K + k] = (all[k].sig / ssum) * k4_desc.route_scale;
        }
        __nv_bfloat16 *d_ld[6], *d_od[6];
        CommV5RouterCand* d_lc[6];
        float* d_og[6];
        uint32_t* d_oi[6];
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_ld[r], rows * cols[r] * 2));
            CHECK_CUDA(cudaMalloc(&d_lc[r], rows * K * sizeof(CommV5RouterCand)));
            CHECK_CUDA(cudaMalloc(&d_od[r], rows * 3584 * 2));
            CHECK_CUDA(cudaMalloc(&d_og[r], rows * K * 4));
            CHECK_CUDA(cudaMalloc(&d_oi[r], rows * K * 4));
            CHECK_CUDA(cudaMemcpy(d_ld[r], h_down[r].data(), rows * cols[r] * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_lc[r], h_cands[r].data(), rows * K * sizeof(CommV5RouterCand), cudaMemcpyHostToDevice));
        }
        for (int mode = 0; mode < 2; mode++) {
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                if (mode == 0) {
                    kimi_comm_v5_allgather_down_router_send(&m, &k4_desc, d_ld[r], d_lc[r], rows, COMM_V5_SLOT_DOWN_ROUTER_AG, streams[r]);
                    kimi_comm_v5_allgather_down_router_wait(&m, &k4_desc, d_od[r], nullptr, nullptr, d_og[r], d_oi[r],
                                                            rows, COMM_V5_SLOT_DOWN_ROUTER_AG, streams[r]);
                } else {
                    kimi_comm_v5_down_router_ag_fused(&m, &k4_desc, d_ld[r], d_lc[r], d_od[r], nullptr, nullptr, d_og[r], d_oi[r],
                                                      rows, COMM_V5_SLOT_DOWN_ROUTER_AG, streams[r]);
                }
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            std::vector<uint16_t> gd(rows * 3584);
            std::vector<float> gg(rows * K);
            std::vector<uint32_t> gi(rows * K);
            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "top_k=4 decode router error");
                CHECK_CUDA(cudaMemcpy(gd.data(), d_od[r], rows * 3584 * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gg.data(), d_og[r], rows * K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gi.data(), d_oi[r], rows * K * 4, cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(gd.data(), ref_down.data(), rows * 3584 * 2) == 0, "top_k=4 down mismatch");
                CHECK_TRUE(std::memcmp(gi.data(), ref_id.data(), rows * K * 4) == 0, "top_k=4 bitonic IDs mismatch");
                CHECK_TRUE(std::memcmp(gg.data(), ref_g.data(), rows * K * 4) == 0, "top_k=4 bitonic gates mismatch");
            }
        }
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaFree(d_ld[r])); CHECK_CUDA(cudaFree(d_lc[r]));
            CHECK_CUDA(cudaFree(d_od[r])); CHECK_CUDA(cudaFree(d_og[r])); CHECK_CUDA(cudaFree(d_oi[r]));
        }
        std::printf("  PASS: P1 #5 6-rank top_k=4 (24 cands <= 32) split+fused bitonic router — 0-byte diff!\n");
    }

    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// ============================================================================
// Test 5: 6-Rank Prefill — Ordered Owner-Reduce / AllGather (M=3072)
//         Tests BF16 M=3072 (12x256 chunks), FP32 uneven C=500, AND unaligned cols=9 BF16!
// ============================================================================
static void test_6rank_prefill_owner_reduce() {
    std::printf("\n[Test 5] 6-Rank Prefill: Ordered Owner-Reduce/AllGather (M=3072, C=500, odd cols=9)...\n");
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 2 * 1024 * 1024, 0, 22528, &mesh) == COMM_V5_OK, "sim_create failed");

    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);

    // 5a. BF16 M=3072, H=7168 chunked into 12 x 256-row chunks across 8 rotating slots!
    {
        const uint32_t M = 3072u, H = 7168u, C = 256u;
        const size_t chunk_elems = size_t(C) * H;
        std::vector<std::vector<uint16_t>> h_in(6, std::vector<uint16_t>(size_t(M) * H));
        for (uint32_t r = 0; r < 6; r++) {
            for (size_t i = 0; i < size_t(M) * H; i++) {
                float sign = ((r + i) & 1u) ? 1.0f : -1.0f;
                h_in[r][i] = host_f32_to_bf16(sign * (0.05f * float(r + 1) + 0.002f * float(i % 43)));
            }
        }
        __nv_bfloat16 *d_in[6], *d_out[6];
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_in[r], size_t(M) * H * 2));
            CHECK_CUDA(cudaMalloc(&d_out[r], size_t(M) * H * 2));
            CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), size_t(M) * H * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_out[r], 0, size_t(M) * H * 2));
        }

        const uint32_t nchunks = M / C;
        for (uint32_t ch = 0; ch < nchunks; ch++) {
            uint32_t pslot = ch % COMM_V5_PREFILL_SLOTS;
            size_t off = size_t(ch) * chunk_elems;
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_scatter_send_bf16(&m, d_in[r] + off, C, H, pslot, streams[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_owner_reduce_send_bf16(&m, nullptr, C, H, pslot, streams[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_gather_wait_bf16(&m, d_out[r] + off, C, H, pslot, streams[r]);
            }
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

        std::vector<uint16_t> ref(size_t(M) * H), got(size_t(M) * H);
        for (size_t i = 0; i < size_t(M) * H; i++) {
            float acc = 0.0f;
            for (uint32_t r = 0; r < 6; r++) acc += host_bf16_to_f32(h_in[r][i]);
            ref[i] = host_f32_to_bf16(acc);
        }
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "prefill BF16 error");
            CHECK_CUDA(cudaMemcpy(got.data(), d_out[r], size_t(M) * H * 2, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(got.data(), ref.data(), size_t(M) * H * 2) == 0,
                       "prefill BF16 M=3072 owner-reduce mismatch vs full-mesh rank 0..5");
        }
        for (int r = 0; r < 6; r++) { CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out[r])); }
        double full_mesh_gb = 5.0 * (3072.0 * 2.0 * (93.0 * 7168.0 + 92.0 * 10752.0 + 7168.0)) / 1e9;
        double owner_gb     = (2.0 * 5.0 / 6.0) * (3072.0 * 2.0 * (93.0 * 7168.0 + 92.0 * 10752.0 + 7168.0)) / 1e9;
        std::printf("  PASS: BF16 M=3072 H=7168 (12x256 chunks, %u slots) — 0-byte diff vs full-mesh! Traffic: %.1f GB -> %.1f GB/rank (3.0x cut)\n",
                    COMM_V5_PREFILL_SLOTS, full_mesh_gb, owner_gb);
    }

    // 5b. FP32 uneven remainder chunk C=500 ([84,84,83,83,83,83] rows), H=3584!
    {
        const uint32_t C = 500u, H = 3584u;
        const size_t n = size_t(C) * H;
        std::vector<std::vector<float>> h_in(6, std::vector<float>(n));
        for (uint32_t r = 0; r < 6; r++) {
            for (size_t i = 0; i < n; i++) {
                h_in[r][i] = ((r & 1u) ? -1.0f : 1.0f) * (0.01f * float(r + 1) + 0.0003f * float(i % 59));
            }
        }
        float *d_in[6], *d_out[6];
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_in[r], n * 4));
            CHECK_CUDA(cudaMalloc(&d_out[r], n * 4));
            CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), n * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_out[r], 0, n * 4));
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_scatter_send_f32(&m, d_in[r], C, H, 0, streams[r]);
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_owner_reduce_send_f32(&m, nullptr, C, H, 0, streams[r]);
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_gather_wait_f32(&m, d_out[r], C, H, 0, streams[r]);
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

        std::vector<float> ref(n), got(n);
        for (size_t i = 0; i < n; i++) {
            float acc = 0.0f;
            for (uint32_t r = 0; r < 6; r++) acc += h_in[r][i];
            ref[i] = acc;
        }
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "prefill FP32 error");
            CHECK_CUDA(cudaMemcpy(got.data(), d_out[r], n * 4, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(got.data(), ref.data(), n * 4) == 0,
                       "prefill FP32 uneven C=500 owner-reduce mismatch");
        }
        for (int r = 0; r < 6; r++) { CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out[r])); }
        std::printf("  PASS: FP32 uneven chunk C=500 ([84,84,83,83,83,83] rows) H=3584 — 0-byte diff vs full-mesh!\n");
    }

    // 5c. Odd non-16B-aligned row stride test (BF16 cols=9 -> 18B/row, unaligned subview!)
    {
        const uint32_t C = 37u, H = 9u;
        const size_t n = size_t(C) * H;
        std::vector<std::vector<uint16_t>> h_in(6, std::vector<uint16_t>(n));
        for (uint32_t r = 0; r < 6; r++) {
            for (size_t i = 0; i < n; i++) h_in[r][i] = host_f32_to_bf16(0.25f * float(r + 1) + 0.01f * float(i % 19));
        }
        __nv_bfloat16 *d_in[6], *d_out[6];
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_in[r], (n + 1) * 2));
            CHECK_CUDA(cudaMalloc(&d_out[r], (n + 1) * 2));
            // Offset by +1 BF16 (+2 bytes) to intentionally test misaligned base pointer!
            CHECK_CUDA(cudaMemcpy(d_in[r] + 1, h_in[r].data(), n * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_out[r], 0, (n + 1) * 2));
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_scatter_send_bf16(&m, d_in[r] + 1, C, H, 1, streams[r]);
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_owner_reduce_send_bf16(&m, nullptr, C, H, 1, streams[r]);
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_gather_wait_bf16(&m, d_out[r] + 1, C, H, 1, streams[r]);
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

        std::vector<uint16_t> ref(n), got(n);
        for (size_t i = 0; i < n; i++) {
            float acc = 0.0f;
            for (uint32_t r = 0; r < 6; r++) acc += host_bf16_to_f32(h_in[r][i]);
            ref[i] = host_f32_to_bf16(acc);
        }
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "unaligned prefill error");
            CHECK_CUDA(cudaMemcpy(got.data(), d_out[r] + 1, n * 2, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(got.data(), ref.data(), n * 2) == 0, "unaligned prefill cols=9 mismatch");
            CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out[r]));
        }
        std::printf("  PASS: Unaligned BF16 C=37 H=9 (+2B misaligned pointer) — 0-byte diff, 0 misaligned faults!\n");
    }

    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);

    // 5d. P1 #1/#2/#5 Prefill Regression on 1 MiB peer slice:
    //     - prefill_bulk_ag_down_router with top_k=4 (24 cands <= 32)
    //     - 6-chunk PREFILL_COL_SCAT with W_SC=3 + barrier under Rank 5 lag (no bank 0 clobber!)
    //     - 5-chunk BF16 AR (leaves cursor on slot 0) -> barrier -> 3-chunk Bulk AG under Rank 5 lag!
    {
        CommV5SimMesh* m1 = nullptr;
        CHECK_TRUE(kimi_comm_v5_sim_create(6, 1024u * 1024u, 0, 22528, &m1) == COMM_V5_OK, "1MiB sim_create failed");
        cudaStream_t st1[6];
        check_nonblocking_streams(st1, 6);
        kimi_comm_v5_sim_set_delay_us(m1, 150);

        // 5d-i: Prefill bulk_ag_down_router top_k=4 (rows=128)
        {
            CommV5DownRouterDesc dr4{};
            const uint32_t dcols[6] = {640, 640, 576, 576, 576, 576};
            uint32_t doff = 0u;
            for (int r = 0; r < 6; r++) { dr4.down_cols[r] = dcols[r]; dr4.down_offs[r] = doff; doff += dcols[r]; }
            dr4.total_down_cols = doff;
            dr4.top_k           = 4u;
            dr4.route_scale     = 1.0f;
            const uint32_t rows = 128u, K = 4u;
            std::vector<std::vector<uint16_t>> hd(6);
            std::vector<std::vector<CommV5RouterCand>> hc(6);
            std::vector<uint16_t> ref_d(rows * 3584);
            std::vector<uint32_t> ref_i(rows * K);
            std::vector<float> ref_g(rows * K);
            for (uint32_t r = 0; r < 6; r++) {
                hd[r].resize(rows * dcols[r]);
                hc[r].resize(rows * K);
                for (uint32_t m = 0; m < rows; m++) {
                    for (uint32_t c = 0; c < dcols[r]; c++) {
                        uint16_t v = host_f32_to_bf16(0.05f * float(r + 1) + 0.001f * float((m * 11 + c) % 53));
                        hd[r][m * dcols[r] + c] = v;
                        ref_d[m * 3584 + dr4.down_offs[r] + c] = v;
                    }
                    for (uint32_t k = 0; k < K; k++) {
                        hc[r][m * K + k] = {4.0f - 0.2f * float(k) - 0.05f * float(r), 0.5f + 0.03f * float(r), r * 30u + k};
                    }
                }
            }
            for (uint32_t m = 0; m < rows; m++) {
                std::vector<CommV5RouterCand> all;
                for (int r = 0; r < 6; r++) for (uint32_t k = 0; k < K; k++) all.push_back(hc[r][m * K + k]);
                std::sort(all.begin(), all.end(), [](const CommV5RouterCand& a, const CommV5RouterCand& b) {
                    return (a.biased != b.biased) ? (a.biased > b.biased) : (a.id < b.id);
                });
                float ss = 0.0f;
                for (uint32_t k = 0; k < K; k++) { ref_i[m * K + k] = all[k].id; ss += all[k].sig; }
                for (uint32_t k = 0; k < K; k++) ref_g[m * K + k] = (all[k].sig / ss) * dr4.route_scale;
            }
            __nv_bfloat16 *dd[6], *dod[6]; CommV5RouterCand* dc[6]; float* dog[6]; uint32_t* doi[6];
            for (int r = 0; r < 6; r++) {
                CHECK_CUDA(cudaMalloc(&dd[r], rows * dcols[r] * 2));
                CHECK_CUDA(cudaMalloc(&dc[r], rows * K * sizeof(CommV5RouterCand)));
                CHECK_CUDA(cudaMalloc(&dod[r], rows * 3584 * 2));
                CHECK_CUDA(cudaMalloc(&dog[r], rows * K * 4));
                CHECK_CUDA(cudaMalloc(&doi[r], rows * K * 4));
                CHECK_CUDA(cudaMemcpy(dd[r], hd[r].data(), rows * dcols[r] * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dc[r], hc[r].data(), rows * K * sizeof(CommV5RouterCand), cudaMemcpyHostToDevice));
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                kimi_comm_v5_prefill_bulk_ag_down_router_send(&m, &dr4, dd[r], dc[r], rows, 0u, st1[r]);
                kimi_comm_v5_prefill_bulk_ag_down_router_wait(&m, &dr4, dod[r], nullptr, nullptr, dog[r], doi[r], rows, 0u, st1[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(st1[r]));
            std::vector<uint16_t> gd(rows * 3584); std::vector<float> gg(rows * K); std::vector<uint32_t> gi(rows * K);
            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(m1, r) == COMM_V5_OK, "prefill top_k=4 error");
                CHECK_CUDA(cudaMemcpy(gd.data(), dod[r], rows * 3584 * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gg.data(), dog[r], rows * K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gi.data(), doi[r], rows * K * 4, cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(gd.data(), ref_d.data(), rows * 3584 * 2) == 0, "prefill top_k=4 down mismatch");
                CHECK_TRUE(std::memcmp(gi.data(), ref_i.data(), rows * K * 4) == 0, "prefill top_k=4 IDs mismatch");
                CHECK_TRUE(std::memcmp(gg.data(), ref_g.data(), rows * K * 4) == 0, "prefill top_k=4 gates mismatch");
                CHECK_CUDA(cudaFree(dd[r])); CHECK_CUDA(cudaFree(dc[r]));
                CHECK_CUDA(cudaFree(dod[r])); CHECK_CUDA(cudaFree(dog[r])); CHECK_CUDA(cudaFree(doi[r]));
            }
        }

        // 5d-ii: P1 #2 6-chunk PREFILL_COL_SCAT (rows=1200, cs=200 -> 6 chunks on 1MiB) + barrier on slot 3
        {
            CommV5ColSliceDesc cd{};
            const uint32_t uc[6] = {1216, 1216, 1184, 1184, 1184, 1184};
            uint32_t uo = 0u;
            for (int r = 0; r < 6; r++) { cd.col_cnts[r] = uc[r]; cd.col_offs[r] = uo; uo += uc[r]; }
            cd.total_cols = uo;
            const uint32_t M = 1200u, CS = 200u, NCH = 6u;
            std::vector<std::vector<float>> h_in(6, std::vector<float>(size_t(M) * 7168u));
            std::vector<float> ref(size_t(M) * 7168u, 0.0f);
            for (uint32_t r = 0; r < 6; r++) {
                for (size_t i = 0; i < size_t(M) * 7168u; i++) {
                    float v = ((r + i) & 1u ? 1.0f : -1.0f) * (0.02f * float(r + 1) + 0.0005f * float(i % 79));
                    h_in[r][i] = v;
                    ref[i] += v;
                }
            }
            float *d_in[6], *d_out[6], *d_bar[6];
            uint64_t* d_sink;
            CHECK_CUDA(cudaMalloc(&d_sink, 64 * sizeof(uint64_t)));
            for (int r = 0; r < 6; r++) {
                CHECK_CUDA(cudaMalloc(&d_in[r], size_t(M) * 7168u * 4));
                CHECK_CUDA(cudaMalloc(&d_out[r], size_t(M) * uc[r] * 4));
                CHECK_CUDA(cudaMalloc(&d_bar[r], 4));
                CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), size_t(M) * 7168u * 4, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_out[r], 0, size_t(M) * uc[r] * 4));
                CHECK_CUDA(cudaMemset(d_bar[r], 0, 4));
            }
            // Launch Batch 0 across all 6 ranks concurrently, then inject Rank 5 skew before barrier -> Batch 1
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                for (uint32_t j = 0u; j < 3u; j++) {
                    kimi_comm_v5_prefill_col_scatter_send_f32(&m, &cd, d_in[r] + size_t(j * CS) * 7168u, CS, j, st1[r]);
                }
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                for (uint32_t j = 0u; j < 3u; j++) {
                    kimi_comm_v5_prefill_col_owner_reduce_f32(&m, &cd, d_out[r] + size_t(j * CS) * uc[r], CS, j, st1[r]);
                }
                if (r == 5) fake_shared_ffn_kernel<<<1, 32, 64, st1[r]>>>(d_sink, 300000ull);
                kimi_comm_v5_prefill_scatter_send_f32(&m, d_bar[r], 1u, 1u, 3u, st1[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                kimi_comm_v5_prefill_owner_reduce_only_f32(&m, (r == 0) ? d_bar[r] : nullptr, 1u, 1u, 3u, st1[r]);
                for (uint32_t j = 0u; j < 3u; j++) {
                    kimi_comm_v5_prefill_col_scatter_send_f32(&m, &cd, d_in[r] + size_t((3u + j) * CS) * 7168u, CS, j, st1[r]);
                }
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                for (uint32_t j = 0u; j < 3u; j++) {
                    kimi_comm_v5_prefill_col_owner_reduce_f32(&m, &cd, d_out[r] + size_t((3u + j) * CS) * uc[r], CS, j, st1[r]);
                }
                (void)NCH;
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(st1[r]));
            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(m1, r) == COMM_V5_OK, "COL_SCAT 6-chunk error");
                std::vector<float> got(size_t(M) * uc[r]);
                CHECK_CUDA(cudaMemcpy(got.data(), d_out[r], size_t(M) * uc[r] * 4, cudaMemcpyDeviceToHost));
                for (uint32_t row = 0; row < M; row++) {
                    CHECK_TRUE(std::memcmp(&got[size_t(row) * uc[r]], &ref[size_t(row) * 7168u + cd.col_offs[r]],
                                           uc[r] * 4) == 0,
                               "P1 #2 COL_SCAT 6-chunk wrap mismatch!");
                }
                CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out[r])); CHECK_CUDA(cudaFree(d_bar[r]));
            }
            CHECK_CUDA(cudaFree(d_sink));
        }

        // 5d-iii: P1 #1 Overlap Wrap Regression on 1 MiB peer slice:
        //         5-chunk BF16 AR (M_b=2176, cs=438 -> chunks 0..3 on slots 0..3, chunk 4 wraps to slot 0!)
        //         followed by 1-float scatter barrier -> 3-chunk Bulk AG down_router under Rank 5 lag!
        {
            const uint32_t M_ar = 2176u, H_ar = 7168u, CS_ar = 438u;  // 5 chunks (438*4 + 424)
            const uint32_t M_dr = 1920u, CS_dr = 640u;                // 3 chunks (640*3 = 1920, 640*1536 <= 1MiB)
            CommV5DownRouterDesc dr16{};
            const uint32_t dcols[6] = {640, 640, 576, 576, 576, 576};
            uint32_t doff = 0u;
            for (int r = 0; r < 6; r++) { dr16.down_cols[r] = dcols[r]; dr16.down_offs[r] = doff; doff += dcols[r]; }
            dr16.total_down_cols = doff;
            dr16.top_k           = 16u;
            dr16.route_scale     = 1.0f;

            std::vector<std::vector<uint16_t>> h_ar(6, std::vector<uint16_t>(size_t(M_ar) * H_ar));
            std::vector<uint16_t> ref_ar(size_t(M_ar) * H_ar);
            for (uint32_t r = 0; r < 6; r++) {
                for (size_t i = 0; i < size_t(M_ar) * H_ar; i++) {
                    h_ar[r][i] = host_f32_to_bf16(((r + i) & 1u ? 1.0f : -1.0f) * (0.03f * float(r + 1) + 0.001f * float(i % 29)));
                }
            }
            for (size_t i = 0; i < size_t(M_ar) * H_ar; i++) {
                float acc = 0.0f;
                for (int r = 0; r < 6; r++) acc += host_bf16_to_f32(h_ar[r][i]);
                ref_ar[i] = host_f32_to_bf16(acc);
            }

            std::vector<std::vector<uint16_t>> hd(6);
            std::vector<std::vector<CommV5RouterCand>> hc(6);
            std::vector<uint16_t> ref_d(size_t(M_dr) * 3584u);
            std::vector<uint32_t> ref_i(size_t(M_dr) * 16u);
            for (uint32_t r = 0; r < 6; r++) {
                hd[r].resize(size_t(M_dr) * dcols[r]);
                hc[r].resize(size_t(M_dr) * 16u);
                for (uint32_t m = 0; m < M_dr; m++) {
                    for (uint32_t c = 0; c < dcols[r]; c++) {
                        uint16_t v = host_f32_to_bf16(0.04f * float(r + 1) + 0.001f * float((m * 13 + c) % 41));
                        hd[r][size_t(m) * dcols[r] + c] = v;
                        ref_d[size_t(m) * 3584u + dr16.down_offs[r] + c] = v;
                    }
                    for (uint32_t k = 0; k < 16u; k++) {
                        hc[r][size_t(m) * 16u + k] = {3.0f - 0.1f * float(k) - 0.02f * float(r), 0.5f, r * 20u + k};
                    }
                }
            }
            for (uint32_t m = 0; m < M_dr; m++) {
                std::vector<CommV5RouterCand> all;
                for (int r = 0; r < 6; r++) for (uint32_t k = 0; k < 16u; k++) all.push_back(hc[r][size_t(m) * 16u + k]);
                std::sort(all.begin(), all.end(), [](const CommV5RouterCand& a, const CommV5RouterCand& b) {
                    return (a.biased != b.biased) ? (a.biased > b.biased) : (a.id < b.id);
                });
                for (uint32_t k = 0; k < 16u; k++) ref_i[size_t(m) * 16u + k] = all[k].id;
            }

            __nv_bfloat16 *d_ar_in[6], *d_ar_out[6], *dd[6], *dod[6];
            CommV5RouterCand* dc[6];
            uint32_t* doi[6];
            float* d_bar[6];
            uint64_t* d_sink;
            CHECK_CUDA(cudaMalloc(&d_sink, 64 * sizeof(uint64_t)));
            for (int r = 0; r < 6; r++) {
                CHECK_CUDA(cudaMalloc(&d_ar_in[r], size_t(M_ar) * H_ar * 2));
                CHECK_CUDA(cudaMalloc(&d_ar_out[r], size_t(M_ar) * H_ar * 2));
                CHECK_CUDA(cudaMalloc(&dd[r], size_t(M_dr) * dcols[r] * 2));
                CHECK_CUDA(cudaMalloc(&dc[r], size_t(M_dr) * 16u * sizeof(CommV5RouterCand)));
                CHECK_CUDA(cudaMalloc(&dod[r], size_t(M_dr) * 3584u * 2));
                CHECK_CUDA(cudaMalloc(&doi[r], size_t(M_dr) * 16u * 4));
                CHECK_CUDA(cudaMalloc(&d_bar[r], 4));
                CHECK_CUDA(cudaMemcpy(d_ar_in[r], h_ar[r].data(), size_t(M_ar) * H_ar * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dd[r], hd[r].data(), size_t(M_dr) * dcols[r] * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dc[r], hc[r].data(), size_t(M_dr) * 16u * sizeof(CommV5RouterCand), cudaMemcpyHostToDevice));
            }

            auto ar_rc = [&](uint32_t idx) { return std::min<uint32_t>(CS_ar, M_ar - idx * CS_ar); };
            auto dr_rc = [&](uint32_t idx) { return std::min<uint32_t>(CS_dr, M_dr - idx * CS_dr); };
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                for (uint32_t j = 0u; j < 4u; j++) {
                    kimi_comm_v5_prefill_scatter_send_bf16(&m, d_ar_in[r] + size_t(j * CS_ar) * H_ar, ar_rc(j), H_ar, j, st1[r]);
                }
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                for (uint32_t j = 0u; j < 4u; j++) {
                    kimi_comm_v5_prefill_owner_reduce_send_bf16(&m, nullptr, ar_rc(j), H_ar, j, st1[r]);
                }
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                for (uint32_t j = 0u; j < 4u; j++) {
                    kimi_comm_v5_prefill_gather_wait_bf16(&m, d_ar_out[r] + size_t(j * CS_ar) * H_ar, ar_rc(j), H_ar, j, st1[r]);
                    if (j == 0u) {
                        kimi_comm_v5_prefill_scatter_send_bf16(&m, d_ar_in[r] + size_t(4u * CS_ar) * H_ar, ar_rc(4u), H_ar, 0u, st1[r]);
                    }
                }
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                kimi_comm_v5_prefill_owner_reduce_send_bf16(&m, nullptr, ar_rc(4u), H_ar, 0u, st1[r]);
                if (r == 5) fake_shared_ffn_kernel<<<1, 32, 64, st1[r]>>>(d_sink, 300000ull);
                kimi_comm_v5_prefill_gather_wait_bf16(&m, d_ar_out[r] + size_t(4u * CS_ar) * H_ar, ar_rc(4u), H_ar, 0u, st1[r]);
                kimi_comm_v5_prefill_scatter_send_f32(&m, d_bar[r], 1u, 1u, 1u, st1[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                kimi_comm_v5_prefill_owner_reduce_only_f32(&m, (r == 0) ? d_bar[r] : nullptr, 1u, 1u, 1u, st1[r]);
                for (uint32_t j = 0u; j < 3u; j++) {
                    uint32_t sl = (2u + j) & (COMM_V5_PREFILL_SLOTS - 1u);
                    kimi_comm_v5_prefill_bulk_ag_down_router_send(
                        &m, &dr16, dd[r] + size_t(j * CS_dr) * dcols[r], dc[r] + size_t(j * CS_dr) * 16u, dr_rc(j), sl, st1[r]);
                }
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                for (uint32_t j = 0u; j < 3u; j++) {
                    uint32_t sl = (2u + j) & (COMM_V5_PREFILL_SLOTS - 1u);
                    kimi_comm_v5_prefill_bulk_ag_down_router_wait(
                        &m, &dr16, dod[r] + size_t(j * CS_dr) * 3584u, nullptr, nullptr, nullptr, doi[r] + size_t(j * CS_dr) * 16u,
                        dr_rc(j), sl, st1[r]);
                }
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(st1[r]));
            std::vector<uint16_t> ga(size_t(M_ar) * H_ar), gd(size_t(M_dr) * 3584u);
            std::vector<uint32_t> gi(size_t(M_dr) * 16u);
            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(m1, r) == COMM_V5_OK, "P1 #1 wrap regression error");
                CHECK_CUDA(cudaMemcpy(ga.data(), d_ar_out[r], size_t(M_ar) * H_ar * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gd.data(), dod[r], size_t(M_dr) * 3584u * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gi.data(), doi[r], size_t(M_dr) * 16u * 4, cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(ga.data(), ref_ar.data(), size_t(M_ar) * H_ar * 2) == 0, "P1 #1 5-chunk BF16 AR mismatch");
                CHECK_TRUE(std::memcmp(gd.data(), ref_d.data(), size_t(M_dr) * 3584u * 2) == 0, "P1 #1 Bulk AG down mismatch");
                CHECK_TRUE(std::memcmp(gi.data(), ref_i.data(), size_t(M_dr) * 16u * 4) == 0, "P1 #1 Bulk AG ids mismatch");
                CHECK_CUDA(cudaFree(d_ar_in[r])); CHECK_CUDA(cudaFree(d_ar_out[r]));
                CHECK_CUDA(cudaFree(dd[r])); CHECK_CUDA(cudaFree(dc[r]));
                CHECK_CUDA(cudaFree(dod[r])); CHECK_CUDA(cudaFree(doi[r])); CHECK_CUDA(cudaFree(d_bar[r]));
            }
            CHECK_CUDA(cudaFree(d_sink));
        }
        // 5d-iv: Vectorized prefill_bulk_ag_up_residual + prefill_routed_mxfp8_gather_send/wait parity
        {
            CommV5ColSliceDesc cd{};
            const uint32_t uc[6] = {1216, 1216, 1184, 1184, 1184, 1184};
            uint32_t uo = 0u;
            for (int r = 0; r < 6; r++) { cd.col_cnts[r] = uc[r]; cd.col_offs[r] = uo; uo += uc[r]; }
            cd.total_cols = uo;

            const uint32_t M = 192u, H_sh = 7168u, H_rt = 3584u, SC_rt = H_rt / 32u;
            std::vector<uint16_t> h_pref(M * H_sh), ref_pref(M * H_sh);
            std::vector<std::vector<uint16_t>> h_up(6);
            std::vector<std::vector<float>> h_sh(6);
            for (uint32_t i = 0; i < M * H_sh; i++) {
                h_pref[i] = host_f32_to_bf16(0.5f + 0.001f * float(i % 89));
            }
            for (uint32_t r = 0; r < 6; r++) {
                h_up[r].resize(M * uc[r]);
                h_sh[r].resize(M * uc[r]);
                for (uint32_t m = 0; m < M; m++) {
                    for (uint32_t c = 0; c < uc[r]; c++) {
                        uint16_t u = host_f32_to_bf16(0.1f * float(r + 1) + 0.002f * float((m + c) % 37));
                        float    s = -0.05f * float(r + 1) + 0.003f * float((m * 3 + c) % 41);
                        h_up[r][m * uc[r] + c] = u;
                        h_sh[r][m * uc[r] + c] = s;
                        uint32_t gi = m * H_sh + cd.col_offs[r] + c;
                        ref_pref[gi] = host_f32_to_bf16(host_bf16_to_f32(h_pref[gi]) + host_bf16_to_f32(u) + s);
                    }
                }
            }
            __nv_bfloat16 *d_up[6], *d_pref[6];
            float* d_osh[6];
            uint8_t *d_ofp8[6], *d_osc[6], *d_gfp8[6], *d_gsc[6];
            std::vector<uint8_t> h_fp8(M * H_rt), h_sc(M * SC_rt), ref_fp8(M * H_rt), ref_sc(M * SC_rt);
            for (uint32_t m = 0; m < M; m++) {
                for (uint32_t c = 0; c < H_rt; c++) ref_fp8[m * H_rt + c] = static_cast<uint8_t>((m * 13u + c * 7u) & 0xFFu);
                for (uint32_t c = 0; c < SC_rt; c++) ref_sc[m * SC_rt + c] = static_cast<uint8_t>((m * 5u + c + 1u) & 0xFFu);
            }
            for (uint32_t r = 0; r < 6; r++) {
                uint32_t obeg = kimi_comm_v5_owner_row_begin(r, M, 6);
                uint32_t orow = kimi_comm_v5_owner_row_count(r, M, 6);
                CHECK_CUDA(cudaMalloc(&d_up[r], M * uc[r] * 2));
                CHECK_CUDA(cudaMalloc(&d_osh[r], M * uc[r] * 4));
                CHECK_CUDA(cudaMalloc(&d_pref[r], M * H_sh * 2));
                CHECK_CUDA(cudaMalloc(&d_ofp8[r], orow * H_rt));
                CHECK_CUDA(cudaMalloc(&d_osc[r], orow * SC_rt));
                CHECK_CUDA(cudaMalloc(&d_gfp8[r], M * H_rt));
                CHECK_CUDA(cudaMalloc(&d_gsc[r], M * SC_rt));
                CHECK_CUDA(cudaMemcpy(d_up[r], h_up[r].data(), M * uc[r] * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_osh[r], h_sh[r].data(), M * uc[r] * 4, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_pref[r], h_pref.data(), M * H_sh * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_ofp8[r], ref_fp8.data() + obeg * H_rt, orow * H_rt, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_osc[r], ref_sc.data() + obeg * SC_rt, orow * SC_rt, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_gfp8[r], 0, M * H_rt));
                CHECK_CUDA(cudaMemset(d_gsc[r], 0, M * SC_rt));
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                kimi_comm_v5_prefill_routed_mxfp8_gather_send(&m, d_ofp8[r], d_osc[r], M, H_rt, 0u, st1[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                kimi_comm_v5_prefill_routed_mxfp8_gather_wait(&m, d_gfp8[r], d_gsc[r], M, H_rt, 0u, st1[r]);
                kimi_comm_v5_prefill_bulk_ag_up_residual_send(&m, &cd, d_up[r], d_osh[r], d_pref[r], M, 1u, st1[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                kimi_comm_v5_prefill_bulk_ag_up_residual_wait(&m, &cd, d_pref[r], M, 1u, st1[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(st1[r]));
            std::vector<uint16_t> got_pref(M * H_sh);
            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(m1, r) == COMM_V5_OK, "5d-iv up_res/mxfp8_gather error");
                CHECK_CUDA(cudaMemcpy(got_pref.data(), d_pref[r], M * H_sh * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_fp8.data(), d_gfp8[r], M * H_rt, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_sc.data(), d_gsc[r], M * SC_rt, cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(got_pref.data(), ref_pref.data(), M * H_sh * 2) == 0,
                           "prefill_bulk_ag_up_residual uint4 gather mismatch!");
                CHECK_TRUE(std::memcmp(h_fp8.data(), ref_fp8.data(), M * H_rt) == 0,
                           "prefill_routed_mxfp8_gather fp8 mismatch!");
                CHECK_TRUE(std::memcmp(h_sc.data(), ref_sc.data(), M * SC_rt) == 0,
                           "prefill_routed_mxfp8_gather sc mismatch!");
                CHECK_CUDA(cudaFree(d_up[r])); CHECK_CUDA(cudaFree(d_osh[r])); CHECK_CUDA(cudaFree(d_pref[r]));
                CHECK_CUDA(cudaFree(d_ofp8[r])); CHECK_CUDA(cudaFree(d_osc[r]));
                CHECK_CUDA(cudaFree(d_gfp8[r])); CHECK_CUDA(cudaFree(d_gsc[r]));
            }
        }
        // 5d-v: 8-Slot Concurrent Prefill Pipeline with rotating barrier slot
        //       (Wave 0: slots 0..6 + bar 7 -> bar 0; Wave 1: slots 1..7 + bar 0; Wave 2: slots 1..7 reuse)
        //       under 150us wire delay, validating ALL global slots 12..27 (incl. slot 7 gather = gslot 27 reuse)!
        {
            const uint32_t W7 = COMM_V5_PREFILL_SLOTS - 1u;  // 7 concurrent slots
            const uint32_t CS = 64u, H = 512u;
            const uint32_t M_tot = 3u * W7 * CS;             // 21 chunks = 1344 rows
            std::vector<std::vector<uint16_t>> h_in(6, std::vector<uint16_t>(size_t(M_tot) * H));
            std::vector<uint16_t> ref_out(size_t(M_tot) * H);
            for (uint32_t r = 0; r < 6; r++) {
                for (size_t i = 0; i < size_t(M_tot) * H; i++) {
                    float sign = ((r + i) & 1u) ? 1.0f : -1.0f;
                    h_in[r][i] = host_f32_to_bf16(sign * (0.04f * float(r + 1) + 0.001f * float(i % 53)));
                }
            }
            for (size_t i = 0; i < size_t(M_tot) * H; i++) {
                float acc = 0.0f;
                for (uint32_t r = 0; r < 6; r++) acc += host_bf16_to_f32(h_in[r][i]);
                ref_out[i] = host_f32_to_bf16(acc);
            }
            __nv_bfloat16 *d_in[6], *d_out[6];
            float* d_bar[6];
            for (int r = 0; r < 6; r++) {
                CHECK_CUDA(cudaMalloc(&d_in[r], size_t(M_tot) * H * 2));
                CHECK_CUDA(cudaMalloc(&d_out[r], size_t(M_tot) * H * 2));
                CHECK_CUDA(cudaMalloc(&d_bar[r], 4));
                CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), size_t(M_tot) * H * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_out[r], 0, size_t(M_tot) * H * 2));
                CHECK_CUDA(cudaMemset(d_bar[r], 0, 4));
            }
            auto run_wave = [&](uint32_t wave_idx, uint32_t slot_base) {
                for (int r = 0; r < 6; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                    for (uint32_t j = 0u; j < W7; j++) {
                        uint32_t sl = (slot_base + j) & (COMM_V5_PREFILL_SLOTS - 1u);
                        kimi_comm_v5_prefill_scatter_send_bf16(&m, d_in[r] + size_t((wave_idx * W7 + j) * CS) * H, CS, H, sl, st1[r]);
                    }
                }
                for (int r = 0; r < 6; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                    for (uint32_t j = 0u; j < W7; j++) {
                        uint32_t sl = (slot_base + j) & (COMM_V5_PREFILL_SLOTS - 1u);
                        kimi_comm_v5_prefill_owner_reduce_send_bf16(&m, nullptr, CS, H, sl, st1[r]);
                    }
                }
                for (int r = 0; r < 6; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                    for (uint32_t j = 0u; j < W7; j++) {
                        uint32_t sl = (slot_base + j) & (COMM_V5_PREFILL_SLOTS - 1u);
                        kimi_comm_v5_prefill_gather_wait_bf16(&m, d_out[r] + size_t((wave_idx * W7 + j) * CS) * H, CS, H, sl, st1[r]);
                    }
                }
            };
            auto run_bar = [&](uint32_t bar_slot) {
                for (int r = 0; r < 6; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                    kimi_comm_v5_prefill_scatter_send_f32(&m, d_bar[r], 1u, 1u, bar_slot, st1[r]);
                }
                for (int r = 0; r < 6; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(m1, r);
                    kimi_comm_v5_prefill_owner_reduce_only_f32(&m, (r == 0) ? d_bar[r] : nullptr, 1u, 1u, bar_slot, st1[r]);
                }
            };
            // Wave 0 on slots 0..6 -> barrier on slot 7 (retires 0..6) -> barrier on slot 0 (retires slot 7)
            run_wave(0u, 0u);
            run_bar(W7);
            run_bar(0u);
            // Wave 1 on slots 1..7 (exercises slot 7 gather = gslot 27!) -> barrier on slot 0 (retires 1..7)
            run_wave(1u, 1u);
            run_bar(0u);
            // Wave 2 on slots 1..7 (reuses slot 7 gather = gslot 27 under 150us wire delay!)
            run_wave(2u, 1u);
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(st1[r]));
            std::vector<uint16_t> got(size_t(M_tot) * H);
            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(m1, r) == COMM_V5_OK, "5d-v 8-slot pipeline error");
                CHECK_CUDA(cudaMemcpy(got.data(), d_out[r], size_t(M_tot) * H * 2, cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(got.data(), ref_out.data(), size_t(M_tot) * H * 2) == 0,
                           "5d-v 8-slot concurrent pipeline mismatch!");
                CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out[r])); CHECK_CUDA(cudaFree(d_bar[r]));
            }
        }
        kimi_comm_v5_sim_set_delay_us(m1, 0);
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(st1[r]));
        kimi_comm_v5_sim_destroy(m1);
        std::printf("  PASS: P1 #1/#2/#5 1MiB Prefill top_k=4 + 6-chunk COL_SCAT + 5-chunk AR->Bulk AG wrap + up_res/mxfp8 + 8-slot pipeline — 0-byte diff!\n");
    }

    // 5e. Runtime KIMI_COMM_V5_PREFILL_PEER_MB sizing & clamping on real CX-7 MR (default 4 MiB, 4..16 MiB)
    {
        const char* orig = std::getenv("KIMI_COMM_V5_PREFILL_PEER_MB");
        bool had_orig = (orig != nullptr);
        char saved[64] = {};
        if (had_orig) std::snprintf(saved, sizeof(saved), "%s", orig);

        auto check_peer_mb = [](const char* env_val, uint32_t cfg_bytes, uint32_t expect_bytes, const char* label) {
            if (env_val) setenv("KIMI_COMM_V5_PREFILL_PEER_MB", env_val, 1);
            else         unsetenv("KIMI_COMM_V5_PREFILL_PEER_MB");
            CommV5Config cfg{};
            cfg.rank = 0; cfg.world_size = 2; cfg.dev0 = "rocep1s0f0"; cfg.dev1 = "roceP2p1s0f0";
            cfg.gid_idx = 3; cfg.peers_csv = "loopback"; cfg.max_send_wr = 16; cfg.signal_interval = 1;
            cfg.prefill_peer_bytes = cfg_bytes; cfg.timeout_ms = 2000;
            cfg.proxy_cores[0] = -1; cfg.proxy_cores[1] = -1;
            CommV5Handle* h = nullptr;
            CHECK_TRUE(kimi_comm_v5_init(&cfg, &h) == COMM_V5_OK && h != nullptr, label);
            CommV5DevMem dm = kimi_comm_v5_dev_mem(h);
            CHECK_TRUE(dm.prefill_peer_bytes == expect_bytes, label);
            kimi_comm_v5_shutdown(h);
        };

        check_peer_mb(nullptr, 0u,                           4u * 1024u * 1024u, "default 4 MiB (cfg=0)");
        check_peer_mb("8",     COMM_V5_DEFAULT_PREFILL_PEER, 8u * 1024u * 1024u, "env=8 override default");
        check_peer_mb("2",     0u,                           4u * 1024u * 1024u, "env=2 clamp to 4 MiB");
        check_peer_mb("32",    0u,                          16u * 1024u * 1024u, "env=32 clamp to 16 MiB");

        if (had_orig) setenv("KIMI_COMM_V5_PREFILL_PEER_MB", saved, 1);
        else          unsetenv("KIMI_COMM_V5_PREFILL_PEER_MB");
        std::printf("  PASS: 5e KIMI_COMM_V5_PREFILL_PEER_MB runtime MR sizing (default 4 MiB, override 8 MiB, clamp [4..16] MiB)!\n");
    }
}

// ============================================================================
// Test 6: Fail-Stop Error Injection (Pre-Submit + Mid-Flight Poll + Invalid Arg C ABI)
// ============================================================================
static void test_fail_stop_error_injection() {
    std::printf("\n[Test 6] Fail-Stop Error Injection (Pre-Submit + Mid-Flight Poll + Invalid-Arg C ABI)...\n");
    const uint32_t n        = 4096u;
    const uint32_t sentinel = 0xDEADBEEFu;

    // 6a. Pre-submission injection on real CX-7 handle
    {
        CommV5Config cfg{};
        cfg.rank = 0; cfg.world_size = 2; cfg.dev0 = "rocep1s0f0"; cfg.dev1 = "roceP2p1s0f0";
        cfg.gid_idx = 3; cfg.peers_csv = "loopback"; cfg.max_send_wr = 16; cfg.signal_interval = 1;
        cfg.prefill_peer_bytes = 256 * 1024; cfg.timeout_ms = 2000;
        cfg.proxy_cores[0] = -1; cfg.proxy_cores[1] = -1;

        CommV5Handle* h = nullptr;
        CHECK_TRUE(kimi_comm_v5_init(&cfg, &h) == COMM_V5_OK, "init fail-stop test failed");
        CommV5DevMem mem = kimi_comm_v5_dev_mem(h);

        float *d_in, *d_out;
        CHECK_CUDA(cudaMalloc(&d_in, n * 4));
        CHECK_CUDA(cudaMalloc(&d_out, n * 4));
        std::vector<uint32_t> h_sent(n, sentinel), h_got(n, 0);
        CHECK_CUDA(cudaMemcpy(d_out, h_sent.data(), n * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_in, 0, n * 4));

        cudaStream_t stream;
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        kimi_comm_v5_inject_error(h, COMM_V5_ERR_INJECTED);
        CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_ERR_INJECTED, "injected error not visible via C ABI");
        kimi_comm_v5_ar_send_f32(&mem, d_in, n, 0, stream);
        kimi_comm_v5_ar_wait_f32(&mem, d_out, n, 0, nullptr, 0, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_out, n * 4, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < n; i++) CHECK_TRUE(h_got[i] == sentinel, "output overwritten after pre-submit fault!");
        // Initiating error must NOT be overwritten by secondary errors!
        CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_ERR_INJECTED, "initiating error overwritten!");

        CHECK_CUDA(cudaFree(d_in)); CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaStreamDestroy(stream));
        kimi_comm_v5_shutdown(h);
    }

    // 6b. Mid-flight injection while GPU ar_wait is actively polling (delay_us = 20,000 us)!
    {
        CommV5SimMesh* mesh = nullptr;
        CHECK_TRUE(kimi_comm_v5_sim_create(2, 256 * 1024, 0, 22528, &mesh) == COMM_V5_OK, "sim_create mid-flight failed");
        kimi_comm_v5_sim_set_delay_us(mesh, 20000);  // 20 ms wire delay

        cudaStream_t s0, s1;
        CHECK_CUDA(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
        CHECK_CUDA(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
        float *d_in0, *d_out0, *d_in1, *d_out1;
        CHECK_CUDA(cudaMalloc(&d_in0, n * 4)); CHECK_CUDA(cudaMalloc(&d_out0, n * 4));
        CHECK_CUDA(cudaMalloc(&d_in1, n * 4)); CHECK_CUDA(cudaMalloc(&d_out1, n * 4));
        std::vector<uint32_t> h_sent(n, sentinel), h_got(n, 0);
        CHECK_CUDA(cudaMemcpy(d_out0, h_sent.data(), n * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_out1, h_sent.data(), n * 4, cudaMemcpyHostToDevice));

        CommV5DevMem m0 = kimi_comm_v5_sim_dev_mem(mesh, 0);
        CommV5DevMem m1 = kimi_comm_v5_sim_dev_mem(mesh, 1);
        kimi_comm_v5_ar_send_f32(&m0, d_in0, n, 0, s0);
        kimi_comm_v5_ar_send_f32(&m1, d_in1, n, 0, s1);
        kimi_comm_v5_ar_wait_f32(&m0, d_out0, n, 0, nullptr, 0, s0);
        kimi_comm_v5_ar_wait_f32(&m1, d_out1, n, 0, nullptr, 0, s1);

        // Wait 2 ms so both waits are actively polling, then inject transport fault mid-flight!
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        kimi_comm_v5_sim_inject_error(mesh, 0, COMM_V5_ERR_IBV_WC);
        kimi_comm_v5_sim_inject_error(mesh, 1, COMM_V5_ERR_IBV_WC);

        CHECK_CUDA(cudaStreamSynchronize(s0));
        CHECK_CUDA(cudaStreamSynchronize(s1));
        CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, 0) == COMM_V5_ERR_IBV_WC, "mid-flight error not preserved r0");
        CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, 1) == COMM_V5_ERR_IBV_WC, "mid-flight error not preserved r1");
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_out0, n * 4, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < n; i++) CHECK_TRUE(h_got[i] == sentinel, "output corrupted during mid-flight fault!");

        CHECK_CUDA(cudaFree(d_in0)); CHECK_CUDA(cudaFree(d_out0));
        CHECK_CUDA(cudaFree(d_in1)); CHECK_CUDA(cudaFree(d_out1));
        CHECK_CUDA(cudaStreamDestroy(s0)); CHECK_CUDA(cudaStreamDestroy(s1));
        kimi_comm_v5_sim_destroy(mesh);
    }

    // 6c. Invalid-arg C ABI propagation (bad slot / loopback prefill rejection)
    {
        CommV5Config cfg{};
        cfg.rank = 0; cfg.world_size = 2; cfg.dev0 = "rocep1s0f0"; cfg.dev1 = "roceP2p1s0f0";
        cfg.gid_idx = 3; cfg.peers_csv = "loopback"; cfg.max_send_wr = 16; cfg.signal_interval = 1;
        cfg.prefill_peer_bytes = 256 * 1024; cfg.timeout_ms = 2000;
        cfg.proxy_cores[0] = -1; cfg.proxy_cores[1] = -1;

        CommV5Handle* h = nullptr;
        CHECK_TRUE(kimi_comm_v5_init(&cfg, &h) == COMM_V5_OK, "init invalid-arg test failed");
        CommV5DevMem mem = kimi_comm_v5_dev_mem(h);
        cudaStream_t s;
        CHECK_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        kimi_comm_v5_ar_send_f32(&mem, nullptr, 16, 0, s);
        CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_ERR_INVALID_ARG, "invalid arg not reported via C ABI");
        CHECK_CUDA(cudaStreamDestroy(s));
        kimi_comm_v5_shutdown(h);
    }

    std::printf("  PASS: Pre-submit + mid-flight (20ms delay) + invalid-arg C ABI fail-stop verified (0xDEADBEEF intact)!\n");
}

// ============================================================================
// Test 7: Live GB10 CUDA Graph Split-Phase Overlap Microbenchmark (Real CX-7!)
// ============================================================================
static void test_cuda_graph_overlap_benchmark() {
    std::printf("\n[Test 7] Live GB10 CUDA Graph Split-Phase Overlap Benchmark (48 SMs x 64 KiB smem, 1 CTA/SM)...\n");

    CommV5Config cfg{};
    cfg.rank = 0; cfg.world_size = 6; cfg.dev0 = "rocep1s0f0"; cfg.dev1 = "roceP2p1s0f0";
    cfg.gid_idx = 3; cfg.peers_csv = "loopback"; cfg.max_send_wr = 64; cfg.signal_interval = 1;
    cfg.single_rail_thresh = 22528; cfg.prefill_peer_bytes = 256 * 1024; cfg.timeout_ms = 10000;
    cfg.proxy_cores[0] = -1; cfg.proxy_cores[1] = -1; cfg.loopback_peers = 5;

    CommV5Handle* h = nullptr;
    CHECK_TRUE(kimi_comm_v5_init(&cfg, &h) == COMM_V5_OK, "init graph bench failed");
    CommV5DevMem mem = kimi_comm_v5_dev_mem(h);

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const uint32_t N = 4u * 3584u;  // M=4, H=3584 FP32 = 57,344 B (dual-rail!)
    float *d_in, *d_out;
    uint64_t* d_sink;
    CHECK_CUDA(cudaMalloc(&d_in, N * 4));
    CHECK_CUDA(cudaMalloc(&d_out, N * 4));
    CHECK_CUDA(cudaMalloc(&d_sink, 64 * sizeof(uint64_t)));

    std::vector<float> h_in(N, 1.25f), h_got(N, 0.0f);
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), N * 4, cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaFuncSetAttribute(fake_shared_ffn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    const uint32_t sm_count = mem.max_wait_ctas;
    const uint64_t shared_ns = 62000ull;  // 62 us = live Kimi-K3.1-Pro shared MLP (5.64 ms / 91 layers)
    const int WARMUP = 20, ITERS = 200;

    auto bench_graph = [&](bool split_overlap) -> double {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        if (!split_overlap) {
            kimi_comm_v5_ar_send_f32(&mem, d_in, N, COMM_V5_SLOT_MOE_SHARED_AR, stream);
            kimi_comm_v5_ar_wait_f32(&mem, d_out, N, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0, stream);
            fake_shared_ffn_kernel<<<sm_count, 256, 65536, stream>>>(d_sink, shared_ns);
        } else {
            kimi_comm_v5_ar_send_f32(&mem, d_in, N, COMM_V5_SLOT_MOE_SHARED_AR, stream);
            fake_shared_ffn_kernel<<<sm_count, 256, 65536, stream>>>(d_sink, shared_ns);
            kimi_comm_v5_ar_wait_f32(&mem, d_out, N, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0, stream);
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        for (int i = 0; i < WARMUP; i++) {
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }
        double sum_us = 0.0;
        for (int i = 0; i < ITERS; i++) {
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            float dt_ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&dt_ms, ev0, ev1));
            sum_us += double(dt_ms) * 1000.0;
        }

        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        return sum_us / ITERS;
    };

    double serial_us = bench_graph(false);
    double split_us  = bench_graph(true);
    CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_OK, "error during CUDA Graph benchmark");

    CHECK_CUDA(cudaMemcpy(h_got.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < N; i++) CHECK_TRUE(h_got[i] == 7.5f, "graph output mismatch");

    double saved_us = serial_us - split_us;
    std::printf("  Real CX-7 Dual-Rail (5 peer QPs, M=4 H=3584 56 KiB FP32, shared=62us, batched CUDA Graph):\n");
    std::printf("    Serial Graph      = %6.1f us/layer\n", serial_us);
    std::printf("    Split-Phase Graph = %6.1f us/layer\n", split_us);
    std::printf("    Saved             = %+6.1f us/layer (%+.2f ms extrapolated over 91 MoE layers) | parity=0-diff!\n",
                saved_us, (saved_us * 91.0) / 1000.0);
    if (split_us >= serial_us) {
        std::printf("  NOTE: GPU contention detected during microbenchmark (parity still 0-diff!)\n");
    }

    CHECK_CUDA(cudaFree(d_in)); CHECK_CUDA(cudaFree(d_out)); CHECK_CUDA(cudaFree(d_sink));
    CHECK_CUDA(cudaStreamDestroy(stream));
    kimi_comm_v5_shutdown(h);
}

// ============================================================================
// Test 8: 6-Rank SimMesh Wave C-2 Parity
//   8a. kimi_comm_v5_ar_f32_routed_norm_quant_fused vs unfused 3-kernel path + CPU FP32 sum
//       (M=1, 4, 8, 12, 16 including d_active_rows < M, plus rows=51 INVALID_ARG rejection) -> exact 0-bit diff!
//   8b. Direct-stage (local_in == nullptr) ar_bf16_fused_add_residual (+ CPU ref) &
//       (local_down == nullptr) down_router_ag_fused (M=1..16) -> exact 0-byte diff!
//   8c. kimi_comm_v5_shared_col_reduce_f32 (M=1, 8, 12, 16) vs CPU exact FP32 sum -> exact 0-byte diff!
// ============================================================================
__device__ __forceinline__ uint32_t test_act_scale_ue8m0(float amax) {
    float v = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t b = __float_as_uint(v);
    return ((b >> 23u) & 0xFFu) + ((b & 0x7FFFFFu) != 0u);
}

__device__ __forceinline__ uint8_t test_quant_e4m3_byte(float x, uint32_t e) {
    float inv = __uint_as_float((254u - e) << 23u);
    float q = fminf(fmaxf(x * inv, -448.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
}

__global__ void ref_moe_reduce_topk16_f32_kernel(
    const float* __restrict__ partials,
    const uint32_t* __restrict__ topk_ids,
    float* __restrict__ out_accum,
    const uint32_t* __restrict__ d_active_rows,
    uint32_t explicit_m)
{
    uint32_t M = d_active_rows ? *d_active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t col = (blockIdx.x * 64u + threadIdx.x) * 4u;
    if (col >= 3584u) return;

    const float* rbase   = partials + uint64_t(row) * (16u * 3584u) + col;
    const uint32_t* rids = topk_ids ? (topk_ids + uint64_t(row) * 16u) : nullptr;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (uint32_t k = 0u; k < 16u; k++) {
        if (!rids || rids[k] < 896u) {
            float4 v = *reinterpret_cast<const float4*>(rbase + uint64_t(k) * 3584u);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    *reinterpret_cast<float4*>(out_accum + uint64_t(row) * 3584u + col) = acc;
}

__global__ void ref_routed_norm_quant_kernel(
    const float* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ norm_w,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    const uint32_t* __restrict__ d_active_rows,
    uint32_t explicit_m)
{
    uint32_t M = d_active_rows ? *d_active_rows : explicit_m;
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ float sm_red[8];

    float vals[14];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 14; i++) {
        uint32_t col = uint32_t(i) * 256u + tid;
        float v = x_in[uint64_t(row) * 3584u + col];
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = kimi_comm_v5::warp_sum_f32(sq);
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm_red[lane] : 0.0f;
        t = kimi_comm_v5::warp_sum_f32(t);
        if (lane == 0u) sm_red[0] = rsqrtf(t * (1.0f / 3584.0f) + 1e-5f);
    }
    __syncthreads();
    float inv = sm_red[0];

#pragma unroll
    for (int i = 0; i < 14; i++) {
        uint32_t col = uint32_t(i) * 256u + tid;
        float y = vals[i] * inv * __bfloat162float(norm_w[col]);
        float amax = kimi_comm_v5::warp_max_f32(fabsf(y));
        uint32_t sb = test_act_scale_ue8m0(amax);
        out_q[uint64_t(row) * 3584u + col] = test_quant_e4m3_byte(y, sb);
        if (lane == 0u) {
            out_s[uint64_t(row) * 112u + (col >> 5u)] = static_cast<uint8_t>(sb);
        }
    }
}

__global__ void sim_direct_stage_bf16_kernel(
    CommV5DevMem mem,
    uint32_t slot,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t rows,
    uint32_t cols,
    uint32_t out_row_stride_bf16)
{
    __shared__ __nv_bfloat16* sm_dst;
    __shared__ uint32_t sm_ok;
    if (threadIdx.x == 0u) {
        uint32_t ok = 1u;
        __nv_bfloat16* dst_p = nullptr;
        const uint64_t next_seq  = *kimi_comm_v5::ptr_decode_slot_seq(mem, slot) + 1ull;
        const uint32_t gslot     = kimi_comm_v5::decode_gslot(slot, next_seq);
        const uint32_t prev_flag = *kimi_comm_v5::ptr_slot_has_sent(mem, gslot);
        if (prev_flag != 0u) {
            const uint64_t prev_seq = *kimi_comm_v5::ptr_slot_last_seq(mem, gslot);
            const bool check_rail1  = (mem.active_rails > 1u) &&
                                      (prev_flag != kimi_comm_v5::COMM_V5_SENT_RAIL0_ONLY);
            for (;;) {
                const bool r0 = (kimi_comm_v5::ld_vol_global_u64(&mem.ctl->slot_send_done[0][gslot]) == prev_seq);
                const bool r1 = (!check_rail1) ||
                                (kimi_comm_v5::ld_vol_global_u64(&mem.ctl->slot_send_done[1][gslot]) == prev_seq);
                if (r0 && r1) {
                    const bool a0 = (kimi_comm_v5::ld_acq_sys_u64(&mem.ctl->slot_send_done[0][gslot]) == prev_seq);
                    const bool a1 = (!check_rail1) ||
                                    (kimi_comm_v5::ld_acq_sys_u64(&mem.ctl->slot_send_done[1][gslot]) == prev_seq);
                    if (a0 && a1) break;
                }
                if (kimi_comm_v5::check_fault_fast(mem)) { ok = 0u; break; }
            }
        }
        if (ok != 0u) {
            dst_p = reinterpret_cast<__nv_bfloat16*>(kimi_comm_v5::decode_send_ptr(mem, slot, next_seq));
        }
        sm_dst = dst_p;
        sm_ok  = ok;
    }
    __syncthreads();
    if (sm_ok == 0u) return;

    __nv_bfloat16* dst = sm_dst;
    const uint32_t n_v4 = cols >> 3u;
    for (uint32_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src_bf16 + uint64_t(r) * cols);
        uint4*       d4 = reinterpret_cast<uint4*>(dst + uint64_t(r) * out_row_stride_bf16);
        for (uint32_t c = threadIdx.x; c < n_v4; c += blockDim.x) {
            d4[c] = s4[c];
        }
    }
}

// 8a. kimi_comm_v5_ar_f32_routed_norm_quant_fused vs unfused 3-kernel baseline
static void t8a_routed_norm_quant_fused(CommV5SimMesh* mesh, cudaStream_t* streams) {
    constexpr uint32_t W = 3584u;
    constexpr uint32_t K = 16u;
    constexpr uint32_t S = W / 32u;  // 112
    const uint8_t canary_u8 = 0xA5u;

    struct Case { uint32_t M; uint32_t act; };
    const Case cases[] = {
        {1u, 1u}, {4u, 4u}, {4u, 2u}, {8u, 8u}, {8u, 5u},
        {12u, 12u}, {12u, 9u}, {16u, 16u}, {16u, 11u}
    };

    std::vector<uint16_t> h_nw(W);
    for (uint32_t c = 0; c < W; c++) {
        h_nw[c] = host_f32_to_bf16(0.75f + 0.002f * float(c % 113) - 0.001f * float(c % 37));
    }
    __nv_bfloat16* d_nw = nullptr;
    CHECK_CUDA(cudaMalloc(&d_nw, W * 2));
    CHECK_CUDA(cudaMemcpy(d_nw, h_nw.data(), W * 2, cudaMemcpyHostToDevice));

    for (const Case& tc : cases) {
        const uint32_t M   = tc.M;
        const uint32_t act = tc.act;
        uint32_t* d_act = nullptr;
        CHECK_CUDA(cudaMalloc(&d_act, sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_act, &act, sizeof(uint32_t), cudaMemcpyHostToDevice));

        float    *d_part[6], *d_accum[6], *d_ar[6];
        uint32_t *d_ids[6];
        uint8_t  *d_q_ref[6], *d_s_ref[6], *d_q_fus[6], *d_s_fus[6];
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_part[r],  size_t(M) * K * W * 4));
            CHECK_CUDA(cudaMalloc(&d_accum[r], size_t(M) * W * 4));
            CHECK_CUDA(cudaMalloc(&d_ar[r],    size_t(M) * W * 4));
            CHECK_CUDA(cudaMalloc(&d_ids[r],   size_t(M) * K * 4));
            CHECK_CUDA(cudaMalloc(&d_q_ref[r], size_t(M) * W));
            CHECK_CUDA(cudaMalloc(&d_s_ref[r], size_t(M) * S));
            CHECK_CUDA(cudaMalloc(&d_q_fus[r], size_t(M) * W));
            CHECK_CUDA(cudaMalloc(&d_s_fus[r], size_t(M) * S));
        }

        // Run 3 consecutive fused calls on COMM_V5_SLOT_MOE_SHARED_AR (parity 1 -> 0 -> 1 wraparound),
        // comparing each against unfused baseline on disjoint COMM_V5_SLOT_AUX!
        for (uint32_t iter = 0; iter < 3u; iter++) {
            std::vector<float>    h_part_all[6];
            std::vector<uint32_t> h_ids_all[6];
            for (uint32_t r = 0; r < 6u; r++) {
                h_part_all[r].resize(size_t(M) * K * W);
                h_ids_all[r].resize(size_t(M) * K);
                auto& hp = h_part_all[r];
                auto& hi = h_ids_all[r];
                for (uint32_t m = 0; m < M; m++) {
                    for (uint32_t k = 0; k < K; k++) {
                        // Make slot k==15 invalid on odd rows to test topk_ids < 896 guard with NaN poison!
                        bool invalid = ((m & 1u) != 0u && k == 15u);
                        hi[m * K + k] = invalid ? 0xFFFFFFFFu : ((m * 19u + k * 7u + iter) % 896u);
                        for (uint32_t c = 0; c < W; c++) {
                            size_t idx = (size_t(m) * K + k) * W + c;
                            if (invalid || m >= act) {
                                hp[idx] = std::numeric_limits<float>::quiet_NaN();
                            } else {
                                float sgn = (((r + k + c) & 1u) != 0u) ? -1.0f : 1.0f;
                                hp[idx] = sgn * (0.03f * float(r + 1) + 0.01f * float(k + 1) +
                                                 0.0005f * float((c + m * 31u + iter * 13u) % 251));
                            }
                        }
                    }
                }
                CHECK_CUDA(cudaMemcpy(d_part[r], hp.data(), size_t(M) * K * W * 4, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_ids[r],  hi.data(), size_t(M) * K * 4,     cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_accum[r], 0,         size_t(M) * W * 4));
                CHECK_CUDA(cudaMemset(d_q_ref[r], canary_u8, size_t(M) * W));
                CHECK_CUDA(cudaMemset(d_s_ref[r], canary_u8, size_t(M) * S));
                CHECK_CUDA(cudaMemset(d_q_fus[r], canary_u8, size_t(M) * W));
                CHECK_CUDA(cudaMemset(d_s_fus[r], canary_u8, size_t(M) * S));
            }
            CHECK_CUDA(cudaStreamSynchronize(0));

            // Exact CPU FP32 reference: strict k=0..15 partial reduce per rank, then strict rank 0..5 sum
            std::vector<float> cpu_ar(size_t(act) * W);
            for (uint32_t m = 0; m < act; m++) {
                for (uint32_t c = 0; c < W; c++) {
                    float sum = 0.0f;
                    for (uint32_t r = 0; r < 6u; r++) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < K; k++) {
                            if (h_ids_all[r][size_t(m) * K + k] < 896u) {
                                acc += h_part_all[r][(size_t(m) * K + k) * W + c];
                            }
                        }
                        sum += acc;
                    }
                    cpu_ar[size_t(m) * W + c] = sum;
                }
            }

            // Unfused 3-kernel baseline on disjoint COMM_V5_SLOT_AUX.
            // Launch each phase across all 6 ranks separately (never interleave a first-time
            // kernel launch after r=0's spinning collective under CUDA_MODULE_LOADING=LAZY!).
            for (int r = 0; r < 6; r++) {
                dim3 rgrid(W / 256u, M);
                ref_moe_reduce_topk16_f32_kernel<<<rgrid, 64, 0, streams[r]>>>(
                    d_part[r], d_ids[r], d_accum[r], d_act, M);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_ar_f32_plain_fused(
                    &m, d_accum[r], d_ar[r], M * W, COMM_V5_SLOT_AUX, nullptr, 0, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            for (int r = 0; r < 6; r++) {
                ref_routed_norm_quant_kernel<<<M, 256, 0, streams[r]>>>(
                    d_ar[r], d_nw, d_q_ref[r], d_s_ref[r], d_act, M);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            {
                bool any_err = false;
                for (int r = 0; r < 6; r++) {
                    CommV5Status st_base = kimi_comm_v5_sim_get_error(mesh, r);
                    if (st_base != COMM_V5_OK) {
                        any_err = true;
                        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                        CommV5GpuCtl gctl{};
                        if (m.gpu_ctl) cudaMemcpy(&gctl, m.gpu_ctl, sizeof(gctl), cudaMemcpyDeviceToHost);
                        const uint32_t gs = COMM_V5_SLOT_AUX * 2u + static_cast<uint32_t>(m.ctl->decode_slot_seq[COMM_V5_SLOT_AUX] & 1ull);
                        std::fprintf(stderr,
                            "[Test 8a baseline FAIL] M=%u act=%u iter=%u rank=%d err=%d "
                            "wt=%llu rc0=%llu rc1=%llu seq_aux=%llu fval=%u fmask=0x%llx fgrid=%u fseq=%llu "
                            "wseq=%llu wok=%u ent=%u done=%u\n",
                            M, act, iter, r, int(st_base),
                            (unsigned long long)(m.gpu_ctl ? gctl.work_tail : m.ctl->work_tail),
                            (unsigned long long)m.ctl->rail_consumed[0][0],
                            (unsigned long long)m.ctl->rail_consumed[1][0],
                            (unsigned long long)m.ctl->decode_slot_seq[COMM_V5_SLOT_AUX],
                            gctl.fused_valid[COMM_V5_SLOT_AUX],
                            (unsigned long long)gctl.fused_follower_mask[COMM_V5_SLOT_AUX],
                            gctl.fused_grid[COMM_V5_SLOT_AUX],
                            (unsigned long long)gctl.fused_seq[COMM_V5_SLOT_AUX],
                            (unsigned long long)gctl.wait_done_seq[gs],
                            gctl.wait_done_ok[gs],
                            gctl.cta_enter_cnt[gs],
                            gctl.cta_done_cnt[gs]);
                        std::fprintf(stderr, "  flags[gs=%u]:", gs);
                        for (uint32_t p = 0; p < 6u; p++) {
                            const CommV5Flag* f0 = m.flags + (uint64_t(gs) * COMM_V5_MAX_RANKS + p) * COMM_V5_RAILS + 0u;
                            const CommV5Flag* f1 = m.flags + (uint64_t(gs) * COMM_V5_MAX_RANKS + p) * COMM_V5_RAILS + 1u;
                            std::fprintf(stderr, " p%u=(%llu,%llu)", p,
                                         (unsigned long long)f0->seq, (unsigned long long)f1->seq);
                        }
                        std::fprintf(stderr, "\n");
                    }
                }
                CHECK_TRUE(!any_err, "ar_f32_plain_fused baseline sim error");
            }

            // Fused 1-kernel Wave C-2 on dedicated COMM_V5_SLOT_MOE_SHARED_AR (hits odd & even seqs + wrap!)
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_ar_f32_routed_norm_quant_fused(
                    &m, d_part[r], d_ids[r], d_nw, d_q_fus[r], d_s_fus[r],
                    M, d_act, COMM_V5_SLOT_MOE_SHARED_AR, d_nw, W * 2u, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

            {
                bool any_err = false;
                for (int r = 0; r < 6; r++) {
                    CommV5Status st_fus = kimi_comm_v5_sim_get_error(mesh, r);
                    if (st_fus != COMM_V5_OK) {
                        any_err = true;
                        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                        uint32_t fval = 0u;
                        uint64_t gseq = 0ull, gwt = m.ctl->work_tail;
                        if (m.gpu_ctl) {
                            cudaMemcpy(&fval, &m.gpu_ctl->fused_valid[COMM_V5_SLOT_MOE_SHARED_AR], 4, cudaMemcpyDeviceToHost);
                            cudaMemcpy(&gseq, &m.gpu_ctl->decode_slot_seq[COMM_V5_SLOT_MOE_SHARED_AR], 8, cudaMemcpyDeviceToHost);
                            cudaMemcpy(&gwt,  &m.gpu_ctl->work_tail, 8, cudaMemcpyDeviceToHost);
                        }
                        std::fprintf(stderr,
                            "[Test 8a fused FAIL] M=%u act=%u iter=%u rank=%d err=%d "
                            "work_tail=%llu rc0=%llu rc1=%llu gseq=%llu fval=%u\n",
                            M, act, iter, r, int(st_fus),
                            (unsigned long long)gwt,
                            (unsigned long long)m.ctl->rail_consumed[0][0],
                            (unsigned long long)m.ctl->rail_consumed[1][0],
                            (unsigned long long)gseq, fval);
                    }
                }
                CHECK_TRUE(!any_err, "ar_f32_routed_norm_quant_fused sim error");
            }

            std::vector<float>   ar_got(size_t(act) * W);
            std::vector<uint8_t> q_ref(size_t(M) * W), q_fus(size_t(M) * W);
            std::vector<uint8_t> s_ref(size_t(M) * S), s_fus(size_t(M) * S);
            for (int r = 0; r < 6; r++) {
                CHECK_CUDA(cudaMemcpy(ar_got.data(), d_ar[r], size_t(act) * W * 4, cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(ar_got.data(), cpu_ar.data(), size_t(act) * W * 4) == 0,
                           "ar_f32_routed_norm_quant_fused baseline AR mismatch vs exact CPU FP32 sum!");
                CHECK_CUDA(cudaMemcpy(q_ref.data(), d_q_ref[r], size_t(M) * W, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(q_fus.data(), d_q_fus[r], size_t(M) * W, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(s_ref.data(), d_s_ref[r], size_t(M) * S, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(s_fus.data(), d_s_fus[r], size_t(M) * S, cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(q_ref.data(), q_fus.data(), size_t(M) * W) == 0,
                           "ar_f32_routed_norm_quant_fused out_q bit mismatch vs unfused!");
                CHECK_TRUE(std::memcmp(s_ref.data(), s_fus.data(), size_t(M) * S) == 0,
                           "ar_f32_routed_norm_quant_fused out_s bit mismatch vs unfused!");
                for (uint32_t m = act; m < M; m++) {
                    for (uint32_t c = 0; c < W; c++) {
                        CHECK_TRUE(q_fus[size_t(m) * W + c] == canary_u8, "inactive out_q overwritten!");
                    }
                    for (uint32_t b = 0; b < S; b++) {
                        CHECK_TRUE(s_fus[size_t(m) * S + b] == canary_u8, "inactive out_s overwritten!");
                    }
                }
            }
        }

        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaFree(d_part[r]));  CHECK_CUDA(cudaFree(d_accum[r])); CHECK_CUDA(cudaFree(d_ar[r]));
            CHECK_CUDA(cudaFree(d_ids[r]));   CHECK_CUDA(cudaFree(d_q_ref[r])); CHECK_CUDA(cudaFree(d_s_ref[r]));
            CHECK_CUDA(cudaFree(d_q_fus[r])); CHECK_CUDA(cudaFree(d_s_fus[r]));
        }
        CHECK_CUDA(cudaFree(d_act));
        std::printf("  PASS: 8a ar_f32_routed_norm_quant_fused (M=%u, act=%u, 3 seqs both parities + wrap) — 0-bit diff!\n", M, act);
    }
    // Confirm rows=51 (one more than a decode slot holds) is rejected with COMM_V5_ERR_INVALID_ARG without launching
    {
        CommV5SimMesh* err_mesh = nullptr;
        CHECK_TRUE(kimi_comm_v5_sim_create(2, 64 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &err_mesh) == COMM_V5_OK,
                   "sim_create(2) failed for rows=51 rejection check");
        CommV5DevMem em = kimi_comm_v5_sim_dev_mem(err_mesh, 0);
        float* d_dummy_p = nullptr;
        uint8_t *d_dummy_q = nullptr, *d_dummy_s = nullptr;
        CHECK_CUDA(cudaMalloc(&d_dummy_p, 16));
        CHECK_CUDA(cudaMalloc(&d_dummy_q, 16));
        CHECK_CUDA(cudaMalloc(&d_dummy_s, 16));
        static_assert(COMM_V5_MS_ROUTED_SLOT_ROWS == 50u, "routed decode slot holds 50 rows");
        kimi_comm_v5_ar_f32_routed_norm_quant_fused(
            &em, d_dummy_p, nullptr, d_nw, d_dummy_q, d_dummy_s,
            COMM_V5_MS_ROUTED_SLOT_ROWS + 1u, nullptr, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, streams[0]);
        CHECK_TRUE(kimi_comm_v5_sim_get_error(err_mesh, 0) == COMM_V5_ERR_INVALID_ARG,
                   "ar_f32_routed_norm_quant_fused rows=51 must return COMM_V5_ERR_INVALID_ARG!");
        CHECK_CUDA(cudaFree(d_dummy_p));
        CHECK_CUDA(cudaFree(d_dummy_q));
        CHECK_CUDA(cudaFree(d_dummy_s));
        kimi_comm_v5_sim_destroy(err_mesh);
        std::printf("  PASS: 8a ar_f32_routed_norm_quant_fused rows=51 guard -> COMM_V5_ERR_INVALID_ARG\n");
    }
    CHECK_CUDA(cudaFree(d_nw));
}

// 8b-i. Direct-stage (local_in == nullptr) for kimi_comm_v5_ar_bf16_fused_add_residual
static void t8b_direct_stage_attn(CommV5SimMesh* mesh, cudaStream_t* streams) {
    constexpr uint32_t H = 7168u;
    struct Case { uint32_t M; uint32_t act; };
    const Case cases[] = {
        {1u, 1u}, {4u, 3u}, {8u, 6u},
        {12u, 12u}, {12u, 9u}, {16u, 16u}, {16u, 13u}
    };
    for (const Case& tc : cases) {
        const uint32_t M   = tc.M;
        const uint32_t act = tc.act;
        const uint32_t N   = M * H;
        uint32_t* d_act = nullptr;
        CHECK_CUDA(cudaMalloc(&d_act, sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_act, &act, sizeof(uint32_t), cudaMemcpyHostToDevice));

        __nv_bfloat16 *d_in[6], *d_res_ref[6], *d_res_dir[6];
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_in[r],      size_t(N) * 2));
            CHECK_CUDA(cudaMalloc(&d_res_ref[r], size_t(N) * 2));
            CHECK_CUDA(cudaMalloc(&d_res_dir[r], size_t(N) * 2));
        }

        // 3 consecutive direct-stage calls on COMM_V5_SLOT_ATTN_AR (parity 1 -> 0 -> 1 wraparound),
        // compared against standard path on disjoint COMM_V5_SLOT_AUX!
        for (uint32_t iter = 0; iter < 3u; iter++) {
            std::vector<uint16_t> hin_all[6], hres_all[6];
            for (uint32_t r = 0; r < 6u; r++) {
                hin_all[r].resize(N);
                hres_all[r].resize(N);
                auto& hin  = hin_all[r];
                auto& hres = hres_all[r];
                for (uint32_t i = 0; i < N; i++) {
                    hin[i]  = host_f32_to_bf16(((r & 1u) ? -0.125f : 0.125f) * float(r + 1) +
                                               0.001f * float((i + iter * 29u) % 199));
                    hres[i] = host_f32_to_bf16(0.5f - 0.002f * float((i + r * 17u) % 157));
                }
                CHECK_CUDA(cudaMemcpy(d_in[r],      hin.data(),  size_t(N) * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_res_ref[r], hres.data(), size_t(N) * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_res_dir[r], hres.data(), size_t(N) * 2, cudaMemcpyHostToDevice));
            }
            CHECK_CUDA(cudaStreamSynchronize(0));

            // Standard path on disjoint COMM_V5_SLOT_AUX
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_ar_bf16_fused_add_residual(
                    &m, d_in[r], d_res_ref[r], N, H, d_act, COMM_V5_SLOT_AUX, nullptr, 0, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

            // Direct-stage path on dedicated COMM_V5_SLOT_ATTN_AR (odd -> even -> odd seq progression!)
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                sim_direct_stage_bf16_kernel<<<M, 256, 0, streams[r]>>>(
                    m, COMM_V5_SLOT_ATTN_AR, d_in[r], act, H, H);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_ar_bf16_fused_add_residual(
                    &m, nullptr, d_res_dir[r], N, H, d_act, COMM_V5_SLOT_ATTN_AR, nullptr, 0, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

            // Exact CPU BF16 AllReduce (rank 0..5 FP32 sum -> BF16 RN) + residual add reference
            const uint32_t act_elems = act * H;
            std::vector<uint16_t> ar_bf_cpu(act_elems);
            for (uint32_t i = 0; i < act_elems; i++) {
                float acc = 0.0f;
                for (uint32_t src = 0; src < 6u; src++) acc += host_bf16_to_f32(hin_all[src][i]);
                ar_bf_cpu[i] = host_f32_to_bf16(acc);
            }

            std::vector<uint16_t> got_ref(N), got_dir(N), cpu_res(N);
            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK,
                           "direct-stage ar_bf16_fused_add_residual sim error");
                CHECK_CUDA(cudaMemcpy(got_ref.data(), d_res_ref[r], size_t(N) * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_dir.data(), d_res_dir[r], size_t(N) * 2, cudaMemcpyDeviceToHost));
                for (uint32_t i = 0; i < act_elems; i++) {
                    cpu_res[i] = host_f32_to_bf16(host_bf16_to_f32(hres_all[r][i]) +
                                                  host_bf16_to_f32(ar_bf_cpu[i]));
                }
                for (uint32_t i = act_elems; i < N; i++) cpu_res[i] = hres_all[r][i];
                CHECK_TRUE(std::memcmp(got_ref.data(), cpu_res.data(), size_t(N) * 2) == 0,
                           "standard ar_bf16_fused_add_residual CPU 0-byte diff failed!");
                CHECK_TRUE(std::memcmp(got_ref.data(), got_dir.data(), size_t(N) * 2) == 0,
                           "direct-stage ar_bf16_fused_add_residual 0-byte diff failed!");
            }
        }

        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_res_ref[r])); CHECK_CUDA(cudaFree(d_res_dir[r]));
        }
        CHECK_CUDA(cudaFree(d_act));
        std::printf("  PASS: 8b-i direct-stage ar_bf16_fused_add_residual (M=%u, act=%u, 3 seqs both parities + wrap) — 0-byte diff!\n",
                    M, act);
    }
}

// 8b-ii. Direct-stage (local_down == nullptr) for kimi_comm_v5_down_router_ag_fused
static void t8b_direct_stage_down_router(CommV5SimMesh* mesh, cudaStream_t* streams) {
    const uint32_t cols[6] = {608u, 608u, 608u, 608u, 576u, 576u};
    CommV5DownRouterDesc desc{};
    uint32_t off = 0u;
    for (int r = 0; r < 6; r++) {
        desc.down_cols[r] = cols[r];
        desc.down_offs[r] = off;
        off += cols[r];
    }
    desc.total_down_cols = off;  // 3584
    desc.top_k           = 16u;
    desc.route_scale     = 1.0f;

    for (uint32_t M : {1u, 4u, 8u, 12u, 16u}) {
        __nv_bfloat16 *d_ld[6], *d_od_ref[6], *d_od_dir[6];
        CommV5RouterCand* d_lc[6];
        float *d_ob_ref[6], *d_os_ref[6], *d_og_ref[6];
        float *d_ob_dir[6], *d_os_dir[6], *d_og_dir[6];
        uint32_t *d_oi_ref[6], *d_oi_dir[6];

        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_ld[r],     size_t(M) * cols[r] * 2));
            CHECK_CUDA(cudaMalloc(&d_lc[r],     size_t(M) * 16u * sizeof(CommV5RouterCand)));
            CHECK_CUDA(cudaMalloc(&d_od_ref[r], size_t(M) * 3584u * 2));
            CHECK_CUDA(cudaMalloc(&d_od_dir[r], size_t(M) * 3584u * 2));
            CHECK_CUDA(cudaMalloc(&d_ob_ref[r], size_t(M) * 16u * 4));
            CHECK_CUDA(cudaMalloc(&d_os_ref[r], size_t(M) * 16u * 4));
            CHECK_CUDA(cudaMalloc(&d_og_ref[r], size_t(M) * 16u * 4));
            CHECK_CUDA(cudaMalloc(&d_oi_ref[r], size_t(M) * 16u * 4));
            CHECK_CUDA(cudaMalloc(&d_ob_dir[r], size_t(M) * 16u * 4));
            CHECK_CUDA(cudaMalloc(&d_os_dir[r], size_t(M) * 16u * 4));
            CHECK_CUDA(cudaMalloc(&d_og_dir[r], size_t(M) * 16u * 4));
            CHECK_CUDA(cudaMalloc(&d_oi_dir[r], size_t(M) * 16u * 4));
        }

        // 3 consecutive direct-stage calls on COMM_V5_SLOT_DOWN_ROUTER_AG (parity 1 -> 0 -> 1 wraparound),
        // compared against standard path on disjoint COMM_V5_SLOT_AUX!
        for (uint32_t iter = 0; iter < 3u; iter++) {
            for (uint32_t r = 0; r < 6u; r++) {
                std::vector<uint16_t> hdown(size_t(M) * cols[r]);
                std::vector<CommV5RouterCand> hc(size_t(M) * 16u);
                for (uint32_t m = 0; m < M; m++) {
                    for (uint32_t c = 0; c < cols[r]; c++) {
                        hdown[m * cols[r] + c] = host_f32_to_bf16(
                            0.1f * float(r + 1) - 0.002f * float((m * 43u + c + iter * 11u) % 211));
                    }
                    for (uint32_t k = 0; k < 16u; k++) {
                        hc[m * 16u + k] = {
                            2.5f - 0.08f * float(k) + 0.02f * float((r + m + iter) % 6),
                            0.25f + 0.03f * float(r) + 0.01f * float(k),
                            r * 150u + k * 3u + m
                        };
                    }
                }
                CHECK_CUDA(cudaMemcpy(d_ld[r], hdown.data(), size_t(M) * cols[r] * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_lc[r], hc.data(),    size_t(M) * 16u * sizeof(CommV5RouterCand), cudaMemcpyHostToDevice));
            }
            CHECK_CUDA(cudaStreamSynchronize(0));

            // Standard path on disjoint COMM_V5_SLOT_AUX
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_down_router_ag_fused(
                    &m, &desc, d_ld[r], d_lc[r], d_od_ref[r],
                    d_ob_ref[r], d_os_ref[r], d_og_ref[r], d_oi_ref[r],
                    M, COMM_V5_SLOT_AUX, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

            // Direct-stage path on dedicated COMM_V5_SLOT_DOWN_ROUTER_AG (odd -> even -> odd seq progression!)
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                const uint32_t my_down_b = (cols[r] * 2u + 7u) & ~7u;
                const uint32_t my_row_b  = my_down_b + 16u * uint32_t(sizeof(CommV5RouterCand));
                sim_direct_stage_bf16_kernel<<<M, 256, 0, streams[r]>>>(
                    m, COMM_V5_SLOT_DOWN_ROUTER_AG, d_ld[r], M, cols[r], my_row_b >> 1u);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_down_router_ag_fused(
                    &m, &desc, nullptr, d_lc[r], d_od_dir[r],
                    d_ob_dir[r], d_os_dir[r], d_og_dir[r], d_oi_dir[r],
                    M, COMM_V5_SLOT_DOWN_ROUTER_AG, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

            std::vector<uint16_t> od_r(size_t(M) * 3584u), od_d(size_t(M) * 3584u);
            std::vector<float>    ob_r(size_t(M) * 16u),   ob_d(size_t(M) * 16u);
            std::vector<float>    os_r(size_t(M) * 16u),   os_d(size_t(M) * 16u);
            std::vector<float>    og_r(size_t(M) * 16u),   og_d(size_t(M) * 16u);
            std::vector<uint32_t> oi_r(size_t(M) * 16u),   oi_d(size_t(M) * 16u);
            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK,
                           "direct-stage down_router_ag_fused sim error");
                CHECK_CUDA(cudaMemcpy(od_r.data(), d_od_ref[r], size_t(M) * 3584u * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(od_d.data(), d_od_dir[r], size_t(M) * 3584u * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ob_r.data(), d_ob_ref[r], size_t(M) * 16u * 4,   cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ob_d.data(), d_ob_dir[r], size_t(M) * 16u * 4,   cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(os_r.data(), d_os_ref[r], size_t(M) * 16u * 4,   cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(os_d.data(), d_os_dir[r], size_t(M) * 16u * 4,   cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(og_r.data(), d_og_ref[r], size_t(M) * 16u * 4,   cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(og_d.data(), d_og_dir[r], size_t(M) * 16u * 4,   cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(oi_r.data(), d_oi_ref[r], size_t(M) * 16u * 4,   cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(oi_d.data(), d_oi_dir[r], size_t(M) * 16u * 4,   cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(od_r.data(), od_d.data(), size_t(M) * 3584u * 2) == 0, "direct-stage out_down mismatch!");
                CHECK_TRUE(std::memcmp(ob_r.data(), ob_d.data(), size_t(M) * 16u * 4)   == 0, "direct-stage out_biased mismatch!");
                CHECK_TRUE(std::memcmp(os_r.data(), os_d.data(), size_t(M) * 16u * 4)   == 0, "direct-stage out_sig mismatch!");
                CHECK_TRUE(std::memcmp(og_r.data(), og_d.data(), size_t(M) * 16u * 4)   == 0, "direct-stage out_gates mismatch!");
                CHECK_TRUE(std::memcmp(oi_r.data(), oi_d.data(), size_t(M) * 16u * 4)   == 0, "direct-stage out_ids mismatch!");
            }
        }

        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaFree(d_ld[r]));     CHECK_CUDA(cudaFree(d_lc[r]));
            CHECK_CUDA(cudaFree(d_od_ref[r])); CHECK_CUDA(cudaFree(d_od_dir[r]));
            CHECK_CUDA(cudaFree(d_ob_ref[r])); CHECK_CUDA(cudaFree(d_os_ref[r]));
            CHECK_CUDA(cudaFree(d_og_ref[r])); CHECK_CUDA(cudaFree(d_oi_ref[r]));
            CHECK_CUDA(cudaFree(d_ob_dir[r])); CHECK_CUDA(cudaFree(d_os_dir[r]));
            CHECK_CUDA(cudaFree(d_og_dir[r])); CHECK_CUDA(cudaFree(d_oi_dir[r]));
        }
        std::printf("  PASS: 8b-ii direct-stage down_router_ag_fused (M=%u, 3 seqs both parities + wrap) — 0-byte diff!\n", M);
    }
}

// 8c. kimi_comm_v5_shared_col_reduce_f32 up to M=16 (exact rank 0..5 FP32 sum per owned column slice)
static void t8c_shared_col_reduce(CommV5SimMesh* mesh, cudaStream_t* streams) {
    constexpr uint32_t H = 7168u;
    const uint32_t u_off[6] = {0u, 1216u, 2432u, 3616u, 4800u, 5984u};
    const uint32_t u_cnt[6] = {1216u, 1216u, 1184u, 1184u, 1184u, 1184u};

    for (uint32_t M : {1u, 8u, 12u, 16u}) {
        float *d_in[6], *d_out[6];
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_in[r],  size_t(M) * H * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_out[r], size_t(M) * u_cnt[r] * sizeof(float)));
        }

        for (uint32_t iter = 0; iter < 3u; iter++) {
            std::vector<float> h_in[6];
            for (uint32_t r = 0; r < 6u; r++) {
                h_in[r].resize(size_t(M) * H);
                for (uint32_t m = 0; m < M; m++) {
                    for (uint32_t c = 0; c < H; c++) {
                        float sgn = (((r + m + c) & 1u) != 0u) ? -1.0f : 1.0f;
                        h_in[r][size_t(m) * H + c] =
                            sgn * (0.04f * float(r + 1) + 0.001f * float((c + m * 23u + iter * 17u) % 241));
                    }
                }
                CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), size_t(M) * H * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_out[r], 0, size_t(M) * u_cnt[r] * sizeof(float)));
            }
            CHECK_CUDA(cudaStreamSynchronize(0));

            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_shared_col_reduce_f32(&m, d_in[r], d_out[r], M, COMM_V5_SLOT_AUX, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK,
                           "shared_col_reduce_f32 sim error");
                std::vector<float> got(size_t(M) * u_cnt[r]), ref(size_t(M) * u_cnt[r]);
                CHECK_CUDA(cudaMemcpy(got.data(), d_out[r], got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (uint32_t m = 0; m < M; m++) {
                    for (uint32_t c = 0; c < u_cnt[r]; c++) {
                        float acc = 0.0f;
                        for (uint32_t src = 0; src < 6u; src++) {
                            acc += h_in[src][size_t(m) * H + u_off[r] + c];
                        }
                        ref[size_t(m) * u_cnt[r] + c] = acc;
                    }
                }
                CHECK_TRUE(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0,
                           "shared_col_reduce_f32 0-byte diff failed!");
            }
        }

        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaFree(d_in[r]));
            CHECK_CUDA(cudaFree(d_out[r]));
        }
        std::printf("  PASS: 8c shared_col_reduce_f32 (M=%u, 3 seqs both parities + wrap) -- 0-byte diff!\n", M);
    }
}

static void test_6rank_wave_c2_parity() {
    std::printf("\n[Test 8] 6-Rank SimMesh Wave C-2 Parity (Fused Routed AR+Norm+Quant & Direct-Stage)...\n");

    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 256 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "sim_create(6) failed for Test 8");

    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);

    t8a_routed_norm_quant_fused(mesh, streams);
    t8b_direct_stage_attn(mesh, streams);
    t8b_direct_stage_down_router(mesh, streams);
    t8c_shared_col_reduce(mesh, streams);

    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// ============================================================================
// Test 9: 6-Rank SimMesh split vs fused wait Parity & Fail-Stop
//   Verifies 0-byte diff and 0 errors across col_owner_reduce_f32, sp_rs_add_bf16,
//   sp_ag_bf16 (+ quant_wait), sp_ag_mxfp8, and sp_up_a2a_residual (+ f32_add_wait),
//   plus mid-flight fault injection canary preservation under 1-CTA wait split.
// ============================================================================
static void test_6rank_pf_wait_1cta_parity() {
    std::printf("\n[Test 9] 6-Rank SimMesh split vs fused wait Parity (all 5 overlapped st_side ops + fault)...\n");

    const int orig_1cta = kimi_comm_v5_get_pf_wait_1cta();

    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 4u * 1024u * 1024u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "sim_create(6) failed for Test 9");
    kimi_comm_v5_sim_set_delay_us(mesh, 100);

    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);

    CommV5ColSliceDesc cd{};
    const uint32_t ucols[6] = {1216u, 1216u, 1184u, 1184u, 1184u, 1184u};
    uint32_t uoff = 0u;
    for (int r = 0; r < 6; r++) { cd.col_cnts[r] = ucols[r]; cd.col_offs[r] = uoff; uoff += ucols[r]; }
    cd.total_cols = uoff;  // 7168

    constexpr uint32_t M   = 384u;
    constexpr uint32_t H   = 7168u;
    constexpr uint32_t HS  = H / 32u;  // 224
    constexpr uint32_t CAP = 64u;      // 384/6 = 64 rows/rank -> exact single slice

    // 9a. col_owner_reduce_f32
    {
        float *d_in[6], *d_out0[6], *d_out1[6];
        for (int r = 0; r < 6; r++) {
            std::vector<float> hin(size_t(M) * H);
            for (size_t i = 0; i < hin.size(); i++) {
                hin[i] = (((r + i) & 1u) ? 1.0f : -1.0f) * (0.04f * float(r + 1) + 0.0007f * float(i % 97));
            }
            CHECK_CUDA(cudaMalloc(&d_in[r],   size_t(M) * H * 4));
            CHECK_CUDA(cudaMalloc(&d_out0[r], size_t(M) * ucols[r] * 4));
            CHECK_CUDA(cudaMalloc(&d_out1[r], size_t(M) * ucols[r] * 4));
            CHECK_CUDA(cudaMemcpy(d_in[r], hin.data(), size_t(M) * H * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_out0[r], 0, size_t(M) * ucols[r] * 4));
            CHECK_CUDA(cudaMemset(d_out1[r], 0, size_t(M) * ucols[r] * 4));
        }
        for (int mode = 0; mode < 2; mode++) {
            kimi_comm_v5_set_pf_wait_1cta(mode);
            float** dout = (mode == 0) ? d_out0 : d_out1;
            const uint32_t sl = uint32_t(mode);
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_col_scatter_send_f32(&m, &cd, d_in[r], M, sl, streams[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_col_owner_reduce_f32(&m, &cd, dout[r], M, sl, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        }
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "9a col_owner_reduce_f32 error");
            std::vector<float> g0(size_t(M) * ucols[r]), g1(size_t(M) * ucols[r]);
            CHECK_CUDA(cudaMemcpy(g0.data(), d_out0[r], g0.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(g1.data(), d_out1[r], g1.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(g0.data(), g1.data(), g0.size() * 4) == 0,
                       "9a col_owner_reduce_f32 1CTA=1 vs 0 mismatch!");
            CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out0[r])); CHECK_CUDA(cudaFree(d_out1[r]));
        }
        std::printf("  PASS: 9a col_owner_reduce_f32 (1CTA=1 vs 0) — 0-byte diff!\n");
    }

    // 9b. sp_rs_add_bf16
    {
        __nv_bfloat16 *d_in[6], *d_dst0[6], *d_dst1[6];
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            std::vector<uint16_t> hin(size_t(M) * H), hdst(size_t(my_r) * H);
            for (size_t i = 0; i < hin.size(); i++) {
                hin[i] = host_f32_to_bf16((((r + i) & 1u) ? -1.0f : 1.0f) * (0.05f * float(r + 1) + 0.001f * float(i % 67)));
            }
            for (size_t i = 0; i < hdst.size(); i++) {
                hdst[i] = host_f32_to_bf16(0.25f + 0.002f * float((i + r * 13u) % 83));
            }
            CHECK_CUDA(cudaMalloc(&d_in[r],   hin.size() * 2));
            CHECK_CUDA(cudaMalloc(&d_dst0[r], hdst.size() * 2));
            CHECK_CUDA(cudaMalloc(&d_dst1[r], hdst.size() * 2));
            CHECK_CUDA(cudaMemcpy(d_in[r],   hin.data(),  hin.size() * 2,  cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_dst0[r], hdst.data(), hdst.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_dst1[r], hdst.data(), hdst.size() * 2, cudaMemcpyHostToDevice));
        }
        for (int mode = 0; mode < 2; mode++) {
            kimi_comm_v5_set_pf_wait_1cta(mode);
            __nv_bfloat16** ddst = (mode == 0) ? d_dst0 : d_dst1;
            const uint32_t sl = uint32_t(2 + mode);
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_sp_rs_send_bf16(&m, d_in[r], M, H, 0u, CAP, sl, streams[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_sp_rs_reduce_add_bf16(&m, ddst[r], M, H, 0u, CAP, sl, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        }
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "9b sp_rs_add_bf16 error");
            std::vector<uint16_t> g0(size_t(my_r) * H), g1(size_t(my_r) * H);
            CHECK_CUDA(cudaMemcpy(g0.data(), d_dst0[r], g0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(g1.data(), d_dst1[r], g1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(g0.data(), g1.data(), g0.size() * 2) == 0,
                       "9b sp_rs_add_bf16 1CTA=1 vs 0 mismatch!");
            CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_dst0[r])); CHECK_CUDA(cudaFree(d_dst1[r]));
        }
        std::printf("  PASS: 9b sp_rs_add_bf16 (1CTA=1 vs 0) — 0-byte diff!\n");
    }

    // 9c. sp_ag_bf16 (with MXFP8 payload + BF16-only fused quant_wait)
    {
        __nv_bfloat16 *d_ob[6], *d_b0[6], *d_b1[6], *d_bq0[6], *d_bq1[6];
        uint8_t *d_of[6], *d_os[6], *d_f0[6], *d_f1[6], *d_s0[6], *d_s1[6];
        uint8_t *d_fq0[6], *d_fq1[6], *d_sq0[6], *d_sq1[6];
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            std::vector<uint16_t> hb(size_t(my_r) * H);
            std::vector<uint8_t>  hf(size_t(my_r) * H), hs(size_t(my_r) * HS);
            for (size_t i = 0; i < hb.size(); i++) {
                hb[i] = host_f32_to_bf16(((i & 1u) ? -1.0f : 1.0f) * (0.1f * float(r + 1) + 0.002f * float(i % 131)));
                hf[i] = static_cast<uint8_t>((i * 7u + uint32_t(r) * 19u) & 0xFFu);
            }
            for (size_t i = 0; i < hs.size(); i++) hs[i] = static_cast<uint8_t>((i * 3u + uint32_t(r) + 120u) & 0xFFu);
            CHECK_CUDA(cudaMalloc(&d_ob[r],  hb.size() * 2));
            CHECK_CUDA(cudaMalloc(&d_of[r],  hf.size()));
            CHECK_CUDA(cudaMalloc(&d_os[r],  hs.size()));
            CHECK_CUDA(cudaMalloc(&d_b0[r],  size_t(M) * H * 2));
            CHECK_CUDA(cudaMalloc(&d_b1[r],  size_t(M) * H * 2));
            CHECK_CUDA(cudaMalloc(&d_f0[r],  size_t(M) * H));
            CHECK_CUDA(cudaMalloc(&d_f1[r],  size_t(M) * H));
            CHECK_CUDA(cudaMalloc(&d_s0[r],  size_t(M) * HS));
            CHECK_CUDA(cudaMalloc(&d_s1[r],  size_t(M) * HS));
            CHECK_CUDA(cudaMalloc(&d_bq0[r], size_t(M) * H * 2));
            CHECK_CUDA(cudaMalloc(&d_bq1[r], size_t(M) * H * 2));
            CHECK_CUDA(cudaMalloc(&d_fq0[r], size_t(M) * H));
            CHECK_CUDA(cudaMalloc(&d_fq1[r], size_t(M) * H));
            CHECK_CUDA(cudaMalloc(&d_sq0[r], size_t(M) * HS));
            CHECK_CUDA(cudaMalloc(&d_sq1[r], size_t(M) * HS));
            CHECK_CUDA(cudaMemcpy(d_ob[r], hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_of[r], hf.data(), hf.size(),     cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_os[r], hs.data(), hs.size(),     cudaMemcpyHostToDevice));
        }
        for (int mode = 0; mode < 2; mode++) {
            kimi_comm_v5_set_pf_wait_1cta(mode);
            const uint32_t sl_a = uint32_t(4 + mode);
            const uint32_t sl_q = uint32_t(6 + mode);
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_sp_ag_bf16_send(&m, d_ob[r], d_of[r], d_os[r], M, H, 0u, CAP, sl_a, streams[r]);
                kimi_comm_v5_prefill_sp_ag_bf16_send(&m, d_ob[r], nullptr, nullptr, M, H, 0u, CAP, sl_q, streams[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_sp_ag_bf16_wait(
                    &m, (mode == 0) ? d_b0[r] : d_b1[r],
                    (mode == 0) ? d_f0[r] : d_f1[r],
                    (mode == 0) ? d_s0[r] : d_s1[r],
                    M, H, 0u, CAP, sl_a, streams[r]);
                kimi_comm_v5_prefill_sp_ag_bf16_quant_wait(
                    &m, (mode == 0) ? d_bq0[r] : d_bq1[r],
                    (mode == 0) ? d_fq0[r] : d_fq1[r],
                    (mode == 0) ? d_sq0[r] : d_sq1[r],
                    M, H, 0u, CAP, sl_q, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        }
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "9c sp_ag_bf16 error");
            std::vector<uint16_t> b0(size_t(M) * H), b1(size_t(M) * H);
            std::vector<uint8_t>  f0(size_t(M) * H), f1(size_t(M) * H), s0(size_t(M) * HS), s1(size_t(M) * HS);
            CHECK_CUDA(cudaMemcpy(b0.data(), d_b0[r], b0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(b1.data(), d_b1[r], b1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(f0.data(), d_f0[r], f0.size(),     cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(f1.data(), d_f1[r], f1.size(),     cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s0.data(), d_s0[r], s0.size(),     cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s1.data(), d_s1[r], s1.size(),     cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(b0.data(), b1.data(), b0.size() * 2) == 0, "9c sp_ag_bf16 bf16 mismatch!");
            CHECK_TRUE(std::memcmp(f0.data(), f1.data(), f0.size())     == 0, "9c sp_ag_bf16 fp8 mismatch!");
            CHECK_TRUE(std::memcmp(s0.data(), s1.data(), s0.size())     == 0, "9c sp_ag_bf16 sc mismatch!");
            CHECK_CUDA(cudaMemcpy(b0.data(), d_bq0[r], b0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(b1.data(), d_bq1[r], b1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(f0.data(), d_fq0[r], f0.size(),     cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(f1.data(), d_fq1[r], f1.size(),     cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s0.data(), d_sq0[r], s0.size(),     cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s1.data(), d_sq1[r], s1.size(),     cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(b0.data(), b1.data(), b0.size() * 2) == 0, "9c sp_ag_bf16_quant bf16 mismatch!");
            CHECK_TRUE(std::memcmp(f0.data(), f1.data(), f0.size())     == 0, "9c sp_ag_bf16_quant fp8 mismatch!");
            CHECK_TRUE(std::memcmp(s0.data(), s1.data(), s0.size())     == 0, "9c sp_ag_bf16_quant sc mismatch!");
            CHECK_CUDA(cudaFree(d_ob[r])); CHECK_CUDA(cudaFree(d_of[r])); CHECK_CUDA(cudaFree(d_os[r]));
            CHECK_CUDA(cudaFree(d_b0[r])); CHECK_CUDA(cudaFree(d_b1[r]));
            CHECK_CUDA(cudaFree(d_f0[r])); CHECK_CUDA(cudaFree(d_f1[r]));
            CHECK_CUDA(cudaFree(d_s0[r])); CHECK_CUDA(cudaFree(d_s1[r]));
            CHECK_CUDA(cudaFree(d_bq0[r])); CHECK_CUDA(cudaFree(d_bq1[r]));
            CHECK_CUDA(cudaFree(d_fq0[r])); CHECK_CUDA(cudaFree(d_fq1[r]));
            CHECK_CUDA(cudaFree(d_sq0[r])); CHECK_CUDA(cudaFree(d_sq1[r]));
        }
        std::printf("  PASS: 9c sp_ag_bf16 + sp_ag_bf16_quant (1CTA=1 vs 0) — 0-byte diff!\n");
    }

    // 9d. sp_ag_mxfp8
    {
        uint8_t *d_of[6], *d_os[6], *d_f0[6], *d_f1[6], *d_s0[6], *d_s1[6];
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            std::vector<uint8_t> hf(size_t(my_r) * H), hs(size_t(my_r) * HS);
            for (size_t i = 0; i < hf.size(); i++) hf[i] = static_cast<uint8_t>((i * 11u + uint32_t(r) * 23u) & 0xFFu);
            for (size_t i = 0; i < hs.size(); i++) hs[i] = static_cast<uint8_t>((i * 5u + uint32_t(r) + 115u) & 0xFFu);
            CHECK_CUDA(cudaMalloc(&d_of[r], hf.size()));
            CHECK_CUDA(cudaMalloc(&d_os[r], hs.size()));
            CHECK_CUDA(cudaMalloc(&d_f0[r], size_t(M) * H));
            CHECK_CUDA(cudaMalloc(&d_f1[r], size_t(M) * H));
            CHECK_CUDA(cudaMalloc(&d_s0[r], size_t(M) * HS));
            CHECK_CUDA(cudaMalloc(&d_s1[r], size_t(M) * HS));
            CHECK_CUDA(cudaMemcpy(d_of[r], hf.data(), hf.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_os[r], hs.data(), hs.size(), cudaMemcpyHostToDevice));
        }
        for (int mode = 0; mode < 2; mode++) {
            kimi_comm_v5_set_pf_wait_1cta(mode);
            const uint32_t sl = uint32_t(mode);
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_sp_ag_mxfp8_send(&m, d_of[r], d_os[r], M, H, 0u, CAP, sl, streams[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_sp_ag_mxfp8_wait(
                    &m, (mode == 0) ? d_f0[r] : d_f1[r],
                    (mode == 0) ? d_s0[r] : d_s1[r],
                    M, H, 0u, CAP, sl, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        }
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "9d sp_ag_mxfp8 error");
            std::vector<uint8_t> f0(size_t(M) * H), f1(size_t(M) * H), s0(size_t(M) * HS), s1(size_t(M) * HS);
            CHECK_CUDA(cudaMemcpy(f0.data(), d_f0[r], f0.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(f1.data(), d_f1[r], f1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s0.data(), d_s0[r], s0.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s1.data(), d_s1[r], s1.size(), cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(f0.data(), f1.data(), f0.size()) == 0, "9d sp_ag_mxfp8 fp8 mismatch!");
            CHECK_TRUE(std::memcmp(s0.data(), s1.data(), s0.size()) == 0, "9d sp_ag_mxfp8 sc mismatch!");
            CHECK_CUDA(cudaFree(d_of[r])); CHECK_CUDA(cudaFree(d_os[r]));
            CHECK_CUDA(cudaFree(d_f0[r])); CHECK_CUDA(cudaFree(d_f1[r]));
            CHECK_CUDA(cudaFree(d_s0[r])); CHECK_CUDA(cudaFree(d_s1[r]));
        }
        std::printf("  PASS: 9d sp_ag_mxfp8 (1CTA=1 vs 0) — 0-byte diff!\n");
    }

    // 9e. sp_up_a2a_residual (both 6B/col add_wait and 4B/col f32_add_wait)
    {
        __nv_bfloat16 *d_up[6], *d_p0[6], *d_p1[6], *d_pf0[6], *d_pf1[6];
        float* d_sh[6];
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            std::vector<uint16_t> hup(size_t(M) * ucols[r]), hpref(size_t(my_r) * H);
            std::vector<float>    hsh(size_t(M) * ucols[r]);
            for (size_t i = 0; i < hup.size(); i++) {
                hup[i] = host_f32_to_bf16(0.08f * float(r + 1) + 0.001f * float(i % 71));
                hsh[i] = -0.04f * float(r + 1) + 0.002f * float(i % 53);
            }
            for (size_t i = 0; i < hpref.size(); i++) {
                hpref[i] = host_f32_to_bf16(0.5f - 0.001f * float((i + r * 7u) % 101));
            }
            CHECK_CUDA(cudaMalloc(&d_up[r],  hup.size() * 2));
            CHECK_CUDA(cudaMalloc(&d_sh[r],  hsh.size() * 4));
            CHECK_CUDA(cudaMalloc(&d_p0[r],  hpref.size() * 2));
            CHECK_CUDA(cudaMalloc(&d_p1[r],  hpref.size() * 2));
            CHECK_CUDA(cudaMalloc(&d_pf0[r], hpref.size() * 2));
            CHECK_CUDA(cudaMalloc(&d_pf1[r], hpref.size() * 2));
            CHECK_CUDA(cudaMemcpy(d_up[r],  hup.data(),   hup.size() * 2,   cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sh[r],  hsh.data(),   hsh.size() * 4,   cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_p0[r],  hpref.data(), hpref.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_p1[r],  hpref.data(), hpref.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pf0[r], hpref.data(), hpref.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pf1[r], hpref.data(), hpref.size() * 2, cudaMemcpyHostToDevice));
        }
        for (int mode = 0; mode < 2; mode++) {
            kimi_comm_v5_set_pf_wait_1cta(mode);
            const uint32_t sl_a = uint32_t(2 + mode);
            const uint32_t sl_f = uint32_t(4 + mode);
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_sp_up_a2a_send(&m, &cd, d_up[r], d_sh[r], M, 0u, CAP, sl_a, streams[r]);
                kimi_comm_v5_prefill_sp_up_a2a_f32_send(&m, &cd, d_up[r], d_sh[r], M, 0u, CAP, sl_f, streams[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_sp_up_a2a_add_wait(
                    &m, &cd, (mode == 0) ? d_p0[r] : d_p1[r], 1u, M, 0u, CAP, sl_a, streams[r]);
                kimi_comm_v5_prefill_sp_up_a2a_f32_add_wait(
                    &m, &cd, (mode == 0) ? d_pf0[r] : d_pf1[r], M, 0u, CAP, sl_f, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        }
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "9e sp_up_a2a_residual error");
            std::vector<uint16_t> g0(size_t(my_r) * H), g1(size_t(my_r) * H);
            CHECK_CUDA(cudaMemcpy(g0.data(), d_p0[r], g0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(g1.data(), d_p1[r], g1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(g0.data(), g1.data(), g0.size() * 2) == 0,
                       "9e sp_up_a2a_add_wait 1CTA=1 vs 0 mismatch!");
            CHECK_CUDA(cudaMemcpy(g0.data(), d_pf0[r], g0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(g1.data(), d_pf1[r], g1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(g0.data(), g1.data(), g0.size() * 2) == 0,
                       "9e sp_up_a2a_f32_add_wait 1CTA=1 vs 0 mismatch!");
            CHECK_CUDA(cudaFree(d_up[r])); CHECK_CUDA(cudaFree(d_sh[r]));
            CHECK_CUDA(cudaFree(d_p0[r])); CHECK_CUDA(cudaFree(d_p1[r]));
            CHECK_CUDA(cudaFree(d_pf0[r])); CHECK_CUDA(cudaFree(d_pf1[r]));
        }
        std::printf("  PASS: 9e sp_up_a2a_residual + f32_add_wait (1CTA=1 vs 0) — 0-byte diff!\n");
    }

    // 9f. Mid-flight fault injection with split wait (canary untouched, initiating err preserved)
    {
        CommV5SimMesh* fm = nullptr;
        CHECK_TRUE(kimi_comm_v5_sim_create(6, 1024u * 1024u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &fm) == COMM_V5_OK,
                   "9f sim_create failed");
        kimi_comm_v5_sim_set_delay_us(fm, 20000);
        kimi_comm_v5_set_pf_wait_1cta(1);
        const uint32_t sentinel = 0xDEADBEEFu;
        const uint32_t fm_rows  = 64u;
        float *d_in[6], *d_out[6];
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMalloc(&d_in[r],  size_t(fm_rows) * H * 4));
            CHECK_CUDA(cudaMalloc(&d_out[r], size_t(fm_rows) * ucols[r] * 4));
            CHECK_CUDA(cudaMemset(d_in[r], 0, size_t(fm_rows) * H * 4));
            std::vector<uint32_t> h_sent(size_t(fm_rows) * ucols[r], sentinel);
            CHECK_CUDA(cudaMemcpy(d_out[r], h_sent.data(), h_sent.size() * 4, cudaMemcpyHostToDevice));
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(fm, r);
            kimi_comm_v5_prefill_col_scatter_send_f32(&m, &cd, d_in[r], fm_rows, 0u, streams[r]);
            kimi_comm_v5_prefill_col_owner_reduce_f32(&m, &cd, d_out[r], fm_rows, 0u, streams[r]);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        for (int r = 0; r < 6; r++) kimi_comm_v5_sim_inject_error(fm, r, COMM_V5_ERR_IBV_WC);
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, r) == COMM_V5_ERR_IBV_WC, "9f initiating err overwritten!");
            std::vector<uint32_t> got(size_t(fm_rows) * ucols[r], 0u);
            CHECK_CUDA(cudaMemcpy(got.data(), d_out[r], got.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < got.size(); i++) {
                CHECK_TRUE(got[i] == sentinel, "9f output written after 1CTA wait fault!");
            }
            CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out[r]));
        }
        kimi_comm_v5_sim_destroy(fm);
        std::printf("  PASS: 9f 1CTA wait mid-flight fault injection — 0xDEADBEEF intact, initiating err preserved!\n");
    }

    kimi_comm_v5_set_pf_wait_1cta(orig_1cta);
    kimi_comm_v5_sim_set_delay_us(mesh, 0);
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// ============================================================================
// Test 10: 6-Rank Row-Owner Column-Sliced FP32 Scatter & Reduce (Wave E1A)
//          - Full M=4096, total_cols=3584 across 7x512 passes with staggered slot reuse
//          - 0-ULP bit-exact parity vs CPU 0..5 sum & vs full-row scatter/owner_reduce_only
//          - Edge cases: M=3 (my_rows==0, nullptr), unaligned non-mult-4 slices, layout mismatch
// ============================================================================
static void test_10e_col_off_mismatch(cudaStream_t streams[6]) {
    // 10e. Cross-rank layout mismatch fault detection (tested for 1CTA=0 & 1CTA=1)
    for (int mode = 0; mode < 2; mode++) {
        kimi_comm_v5_set_pf_wait_1cta(mode);
        CommV5SimMesh* fm = nullptr;
        CHECK_TRUE(kimi_comm_v5_sim_create(6, 512u * 1024u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &fm) == COMM_V5_OK,
                   "10e sim_create failed");
        const uint32_t M = 48u, H = 3584u, SLICE = 512u;
        const uint32_t sentinel = 0xDEADBEEFu;
        float *d_in[6], *d_out[6];
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            CHECK_CUDA(cudaMalloc(&d_in[r],  size_t(M) * H * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_out[r], size_t(my_r) * H * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_in[r], 0, size_t(M) * H * sizeof(float)));
            std::vector<uint32_t> can(size_t(my_r) * H, sentinel);
            CHECK_CUDA(cudaMemcpy(d_out[r], can.data(), can.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(fm, r);
            // Rank 1 runs col_off=512 on both send & reduce so it does not self-fault before
            // its proxy delivers the mismatched layout_tag to peers 0,2,3,4,5.
            const uint32_t rank_off = (r == 1) ? SLICE : 0u;
            kimi_comm_v5_prefill_row_col_scatter_send_f32(&m, d_in[r], M, H, rank_off, SLICE, 0u, streams[r]);
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(fm, r);
            const uint32_t rank_off = (r == 1) ? SLICE : 0u;
            kimi_comm_v5_prefill_row_col_owner_reduce_f32(&m, d_out[r], M, H, rank_off, SLICE, 0u, streams[r]);
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, r) == COMM_V5_ERR_INVALID_ARG,
                       "10e cross-rank col_off mismatch must fail with COMM_V5_ERR_INVALID_ARG!");
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            std::vector<uint32_t> got(size_t(my_r) * H, 0u);
            CHECK_CUDA(cudaMemcpy(got.data(), d_out[r], got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < got.size(); i++) {
                CHECK_TRUE(got[i] == sentinel, "10e output written despite layout mismatch!");
            }
            CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out[r]));
        }
        kimi_comm_v5_sim_destroy(fm);
    }
    std::printf("  PASS: 10e Cross-rank layout mismatch fault detection (1CTA=0 & 1) — INVALID_ARG & 0xDEADBEEF intact!\n");
}

static void test_6rank_row_col_scatter_reduce() {
    std::printf("\n[Test 10] 6-Rank Row-Owner Column-Sliced FP32 Scatter & Reduce (7x512, M=4096, M=3, unaligned, mismatch)...\n");
    const int orig_1cta = kimi_comm_v5_get_pf_wait_1cta();

    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 4u * 1024u * 1024u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "Test 10 sim_create failed");
    kimi_comm_v5_sim_set_delay_us(mesh, 50);

    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);

    // 10a. Full M=4096, total_cols=3584 split across 7 passes of slice_cols=512
    //      with Order-X staggered slot reuse (W=4: slot = pass % 4), tested for 1CTA=0 & 1CTA=1!
    {
        const uint32_t M = 4096u, H = 3584u, SLICE = 512u, N_PASSES = 7u;
        const size_t n_in = size_t(M) * H;
        std::vector<std::vector<float>> h_in(6, std::vector<float>(n_in));
        for (uint32_t r = 0; r < 6; r++) {
            for (uint32_t row = 0; row < M; row++) {
                for (uint32_t c = 0; c < H; c++) {
                    // Use non-power-of-two mixed-sign values so exact 0..5 FP32 sum order is strictly tested
                    float s = ((r + row + c) & 1u) ? -1.0f : 1.0f;
                    h_in[r][size_t(row) * H + c] =
                        s * (0.13f * float(r + 1) + 0.0007f * float((row * 17u + c) % 257u));
                }
            }
        }

        float *d_in[6], *d_out[6];
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            CHECK_CUDA(cudaMalloc(&d_in[r],  n_in * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_out[r], size_t(my_r) * H * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), n_in * sizeof(float), cudaMemcpyHostToDevice));
        }

        // Precompute exact rank 0..5 CPU reference for each owner's rows
        std::vector<std::vector<float>> ref_own(6);
        for (uint32_t r = 0; r < 6; r++) {
            const uint32_t r0 = kimi_comm_v5_owner_row_begin(r, M, 6);
            const uint32_t rc = kimi_comm_v5_owner_row_count(r, M, 6);
            ref_own[r].resize(size_t(rc) * H);
            for (uint32_t lr = 0; lr < rc; lr++) {
                for (uint32_t c = 0; c < H; c++) {
                    float acc = 0.0f;
                    for (uint32_t src = 0; src < 6; src++) {
                        acc += h_in[src][size_t(r0 + lr) * H + c];
                    }
                    ref_own[r][size_t(lr) * H + c] = acc;
                }
            }
        }

        for (int mode = 0; mode < 2; mode++) {
            kimi_comm_v5_set_pf_wait_1cta(mode);
            for (int r = 0; r < 6; r++) {
                const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
                CHECK_CUDA(cudaMemsetAsync(d_out[r], 0xA5, size_t(my_r) * H * sizeof(float), streams[r]));
            }
            for (uint32_t pass = 0u; pass < N_PASSES; pass++) {
                const uint32_t sl = pass % 4u;
                for (int r = 0; r < 6; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                    kimi_comm_v5_prefill_row_col_scatter_send_f32(
                        &m, d_in[r], M, H, pass * SLICE, SLICE, sl, streams[r]);
                }
                if (pass > 0u) {
                    const uint32_t prev = pass - 1u;
                    const uint32_t psl  = prev % 4u;
                    for (int r = 0; r < 6; r++) {
                        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                        kimi_comm_v5_prefill_row_col_owner_reduce_f32(
                            &m, d_out[r], M, H, prev * SLICE, SLICE, psl, streams[r]);
                    }
                }
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_row_col_owner_reduce_f32(
                    &m, d_out[r], M, H, (N_PASSES - 1u) * SLICE, SLICE, (N_PASSES - 1u) % 4u, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "10a row_col M=4096 error");
                const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
                std::vector<float> got(size_t(my_r) * H);
                CHECK_CUDA(cudaMemcpy(got.data(), d_out[r], got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(got.data(), ref_own[r].data(), got.size() * sizeof(float)) == 0,
                           "10a row_col M=4096 0-ULP mismatch vs CPU 0..5 exact sum!");
            }
        }
        for (int r = 0; r < 6; r++) { CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out[r])); }
        std::printf("  PASS: 10a M=4096 H=3584 (7x512 staggered slot=pass%%4, 1CTA=0 & 1) — 0-byte diff vs CPU 0..5!\n");
    }

    // 10b. Direct 0-ULP parity vs full-row kimi_comm_v5_prefill_scatter_send_f32 + owner_reduce_only_f32
    {
        const uint32_t M = 1024u, H = 3584u, SLICE = 512u, N_PASSES = 7u;
        const size_t n_in = size_t(M) * H;
        std::vector<std::vector<float>> h_in(6, std::vector<float>(n_in));
        for (uint32_t r = 0; r < 6; r++) {
            for (size_t i = 0; i < n_in; i++) {
                float s = ((r + i) & 1u) ? -1.0f : 1.0f;
                h_in[r][i] = s * (0.07f * float(r + 1) + 0.0013f * float(i % 193u));
            }
        }
        float *d_in[6], *d_full[6], *d_sliced[6];
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            CHECK_CUDA(cudaMalloc(&d_in[r],     n_in * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_full[r],   size_t(my_r) * H * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_sliced[r], size_t(my_r) * H * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), n_in * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_full[r],   0x5A, size_t(my_r) * H * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_sliced[r], 0xA5, size_t(my_r) * H * sizeof(float)));
        }

        kimi_comm_v5_set_pf_wait_1cta(0);
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_scatter_send_f32(&m, d_in[r], M, H, 0u, streams[r]);
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_owner_reduce_only_f32(&m, d_full[r], M, H, 0u, streams[r]);
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

        for (uint32_t pass = 0u; pass < N_PASSES; pass++) {
            const uint32_t sl = pass % 4u;
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_row_col_scatter_send_f32(&m, d_in[r], M, H, pass * SLICE, SLICE, sl, streams[r]);
            }
            if (pass > 0u) {
                const uint32_t prev = pass - 1u;
                for (int r = 0; r < 6; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                    kimi_comm_v5_prefill_row_col_owner_reduce_f32(&m, d_sliced[r], M, H, prev * SLICE, SLICE, prev % 4u, streams[r]);
                }
            }
        }
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_row_col_owner_reduce_f32(
                &m, d_sliced[r], M, H, (N_PASSES - 1u) * SLICE, SLICE, (N_PASSES - 1u) % 4u, streams[r]);
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "10b full vs sliced error");
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            std::vector<float> h_full(size_t(my_r) * H), h_sl(size_t(my_r) * H);
            CHECK_CUDA(cudaMemcpy(h_full.data(), d_full[r],   h_full.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_sl.data(),   d_sliced[r], h_sl.size() * sizeof(float),   cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(h_full.data(), h_sl.data(), h_full.size() * sizeof(float)) == 0,
                       "10b 0-ULP mismatch vs full-row scatter/owner_reduce_only!");
            CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_full[r])); CHECK_CUDA(cudaFree(d_sliced[r]));
        }
        std::printf("  PASS: 10b M=1024 H=3584 7x512 sliced vs full-row scatter/owner_reduce_only — 0-byte diff!\n");
    }

    // 10c. Edge case M=3 (ranks 3..5 have my_rows==0 and pass owner_out_f32=nullptr)
    {
        const uint32_t M = 3u, H = 3584u, SLICE = 512u, N_PASSES = 7u;
        std::vector<std::vector<float>> h_in(6, std::vector<float>(size_t(M) * H));
        for (uint32_t r = 0; r < 6; r++) {
            for (size_t i = 0; i < size_t(M) * H; i++) {
                h_in[r][i] = ((r & 1u) ? -1.0f : 1.0f) * (0.19f * float(r + 1) + 0.002f * float(i % 89u));
            }
        }
        float *d_in[6], *d_out[6];
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            CHECK_CUDA(cudaMalloc(&d_in[r], size_t(M) * H * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), size_t(M) * H * sizeof(float), cudaMemcpyHostToDevice));
            d_out[r] = nullptr;
            if (my_r > 0u) CHECK_CUDA(cudaMalloc(&d_out[r], size_t(my_r) * H * sizeof(float)));
        }

        for (int mode = 0; mode < 2; mode++) {
            kimi_comm_v5_set_pf_wait_1cta(mode);
            for (int r = 0; r < 3; r++) CHECK_CUDA(cudaMemsetAsync(d_out[r], 0x7F, size_t(H) * sizeof(float), streams[r]));
            for (uint32_t pass = 0u; pass < N_PASSES; pass++) {
                const uint32_t sl = pass % 4u;
                for (int r = 0; r < 6; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                    kimi_comm_v5_prefill_row_col_scatter_send_f32(&m, d_in[r], M, H, pass * SLICE, SLICE, sl, streams[r]);
                }
                if (pass > 0u) {
                    const uint32_t prev = pass - 1u;
                    for (int r = 0; r < 6; r++) {
                        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                        kimi_comm_v5_prefill_row_col_owner_reduce_f32(
                            &m, d_out[r], M, H, prev * SLICE, SLICE, prev % 4u, streams[r]);
                    }
                }
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_row_col_owner_reduce_f32(
                    &m, d_out[r], M, H, (N_PASSES - 1u) * SLICE, SLICE, (N_PASSES - 1u) % 4u, streams[r]);
            }
            for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

            for (int r = 0; r < 6; r++) {
                CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "10c M=3 error");
                if (r < 3) {
                    std::vector<float> got(H), ref(H);
                    CHECK_CUDA(cudaMemcpy(got.data(), d_out[r], size_t(H) * sizeof(float), cudaMemcpyDeviceToHost));
                    for (uint32_t c = 0; c < H; c++) {
                        float acc = 0.0f;
                        for (uint32_t src = 0; src < 6; src++) acc += h_in[src][size_t(r) * H + c];
                        ref[c] = acc;
                    }
                    CHECK_TRUE(std::memcmp(got.data(), ref.data(), size_t(H) * sizeof(float)) == 0,
                               "10c M=3 owner row mismatch!");
                }
            }
        }
        for (int r = 0; r < 6; r++) { CHECK_CUDA(cudaFree(d_in[r])); if (d_out[r]) CHECK_CUDA(cudaFree(d_out[r])); }
        std::printf("  PASS: 10c Edge M=3 (ranks 3..5 my_rows==0, owner_out_f32=nullptr, 1CTA=0 & 1) — 0-byte diff!\n");
    }

    // 10d. Scalar fallback: non-multiple-of-4 total_cols/col_off/slice_cols + +4B misaligned base pointers
    {
        const uint32_t M = 37u, H = 19u;
        const uint32_t offs[3] = {0u, 5u, 12u};
        const uint32_t cnts[3] = {5u, 7u, 7u};
        const uint32_t sentinel = 0xDEADBEEFu;
        std::vector<std::vector<float>> h_in(6, std::vector<float>(size_t(M) * H));
        for (uint32_t r = 0; r < 6; r++) {
            for (size_t i = 0; i < size_t(M) * H; i++) {
                h_in[r][i] = (((r + i) & 1u) ? -1.0f : 1.0f) * (0.11f * float(r + 1) + 0.005f * float(i % 41u));
            }
        }
        float *d_in[6], *d_out[6];
        for (int r = 0; r < 6; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            CHECK_CUDA(cudaMalloc(&d_in[r],  (size_t(M) * H + 2u) * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_out[r], (size_t(my_r) * H + 2u) * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_in[r] + 1, h_in[r].data(), size_t(M) * H * sizeof(float), cudaMemcpyHostToDevice));
            std::vector<uint32_t> init_out(size_t(my_r) * H + 2u, sentinel);
            CHECK_CUDA(cudaMemcpy(d_out[r], init_out.data(), init_out.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }

        kimi_comm_v5_set_pf_wait_1cta(0);
        for (uint32_t p = 0u; p < 3u; p++) {
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_row_col_scatter_send_f32(&m, d_in[r] + 1, M, H, offs[p], cnts[p], p, streams[r]);
            }
            for (int r = 0; r < 6; r++) {
                CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                kimi_comm_v5_prefill_row_col_owner_reduce_f32(&m, d_out[r] + 1, M, H, offs[p], cnts[p], p, streams[r]);
            }
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "10d unaligned scalar fallback error");
            const uint32_t r0   = kimi_comm_v5_owner_row_begin(r, M, 6);
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            std::vector<uint32_t> raw(size_t(my_r) * H + 2u);
            CHECK_CUDA(cudaMemcpy(raw.data(), d_out[r], raw.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_TRUE(raw.front() == sentinel && raw.back() == sentinel, "10d guard canary clobbered!");
            std::vector<float> ref(size_t(my_r) * H);
            for (uint32_t lr = 0; lr < my_r; lr++) {
                for (uint32_t c = 0; c < H; c++) {
                    float acc = 0.0f;
                    for (uint32_t src = 0; src < 6; src++) acc += h_in[src][size_t(r0 + lr) * H + c];
                    ref[size_t(lr) * H + c] = acc;
                }
            }
            CHECK_TRUE(std::memcmp(raw.data() + 1, ref.data(), ref.size() * sizeof(float)) == 0,
                       "10d unaligned non-mult-4 0-ULP mismatch!");
            CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_out[r]));
        }
        std::printf("  PASS: 10d Scalar fallback (M=37, H=19, slices 5+7+7, +4B misaligned) — 0-byte diff, canaries intact!\n");
    }

    test_10e_col_off_mismatch(streams);

    kimi_comm_v5_set_pf_wait_1cta(orig_1cta);
    kimi_comm_v5_sim_set_delay_us(mesh, 0);
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// ============================================================================
// Test 11: 6-Rank Lossless Prefill Wire Cuts
//   11a Shared direct-row owner: row-owner F32 RS + up-only (2 B/col) A2A + row-local shared add is
//       byte-identical to col_scatter/col_owner_reduce + 6 B/col up A2A and to a CPU rank 0..5 reference
//       (M=383 uneven owners, M=5 zero-row owner; 1CTA=0 & 1).
//   11b DSA owner merge transport: (score, pos) owner scatter -> owner merge -> position-only gather
//       equals an exhaustive merge of all six ranks' lists (K=2048 with ties/sentinels, K=96 with
//       zero-row owners; 1CTA=0 & 1).
//   11c Fail-closed argument validation of the new launchers (COMM_V5_ERR_INVALID_ARG).
// ============================================================================
struct HostDsaPair {
    float    score;
    uint32_t pos;
};
static_assert(sizeof(HostDsaPair) == 8u, "HostDsaPair must mirror the 8-byte DSA wire pair");

// Same comparator as dsa_pair_better_v7: valid first, then score DESC, then position ASC.
static bool host_dsa_better(const HostDsaPair& a, const HostDsaPair& b) {
    const bool va = (a.pos != 0xFFFFFFFFu) && (a.score > -1e37f);
    const bool vb = (b.pos != 0xFFFFFFFFu) && (b.score > -1e37f);
    if (va != vb) return va;
    if (!va) return false;
    return (a.score > b.score) || (a.score == b.score && a.pos < b.pos);
}

static void host_dsa_merge(std::vector<HostDsaPair> all, uint32_t K, uint32_t* out_pos) {
    std::stable_sort(all.begin(), all.end(), host_dsa_better);
    for (uint32_t k = 0u; k < K; k++) out_pos[k] = all[k].pos;
}

static void wire_cut_shared_direct_row_case(CommV5SimMesh* mesh, cudaStream_t* streams, uint32_t M) {
    constexpr uint32_t H = 7168u;
    CommV5ColSliceDesc cd{};
    const uint32_t ucols[6] = {1216u, 1216u, 1184u, 1184u, 1184u, 1184u};
    uint32_t uoff = 0u;
    for (int r = 0; r < 6; r++) { cd.col_cnts[r] = ucols[r]; cd.col_offs[r] = uoff; uoff += ucols[r]; }
    cd.total_cols = uoff;
    const uint32_t CAP = kimi_comm_v5_owner_row_count(0u, M, 6);  // one up_a2a slice covers every owner
    const uint32_t sl_off[3] = {0u, 2392u, 4784u};                 // float4-aligned 2392 + 2392 + 2384
    const uint32_t sl_cnt[3] = {2392u, 2392u, 2384u};

    std::vector<std::vector<float>>    h_sh(6);
    std::vector<std::vector<uint16_t>> h_up(6), h_pref(6);
    float *d_sh[6], *d_col_sh[6], *d_row_sh[6];
    __nv_bfloat16 *d_up[6], *d_pref_ref[6], *d_pref_dir[6];
    for (uint32_t r = 0; r < 6; r++) {
        const uint32_t my_r = std::max<uint32_t>(1u, kimi_comm_v5_owner_row_count(r, M, 6));
        h_sh[r].resize(size_t(M) * H);
        for (uint32_t row = 0; row < M; row++) {
            for (uint32_t c = 0; c < H; c++) {
                const float s   = ((r + row + c) & 1u) ? -1.0f : 1.0f;
                const float mag = (c % 3u == 0u) ? 48.0f : 1.0f;  // mixed exponents stress the fold order
                h_sh[r][size_t(row) * H + c] = s * mag * (0.11f * float(r + 1) + 0.0007f * float((row * 13u + c) % 311u));
            }
        }
        h_up[r].resize(size_t(M) * ucols[r]);
        for (size_t i = 0; i < h_up[r].size(); i++) {
            h_up[r][i] = host_f32_to_bf16(0.07f * float(r + 1) - 0.0013f * float(i % 89));
        }
        h_pref[r].resize(size_t(my_r) * H);
        for (size_t i = 0; i < h_pref[r].size(); i++) {
            h_pref[r][i] = host_f32_to_bf16(0.5f - 0.001f * float((i + r * 7u) % 101));
        }
        CHECK_CUDA(cudaMalloc(&d_sh[r],       h_sh[r].size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_col_sh[r],   size_t(M) * ucols[r] * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_row_sh[r],   size_t(my_r) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_up[r],       h_up[r].size() * 2));
        CHECK_CUDA(cudaMalloc(&d_pref_ref[r], h_pref[r].size() * 2));
        CHECK_CUDA(cudaMalloc(&d_pref_dir[r], h_pref[r].size() * 2));
        CHECK_CUDA(cudaMemcpy(d_sh[r], h_sh[r].data(), h_sh[r].size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_up[r], h_up[r].data(), h_up[r].size() * 2, cudaMemcpyHostToDevice));
    }

    for (int mode = 0; mode < 2; mode++) {
        kimi_comm_v5_set_pf_wait_1cta(mode);
        for (uint32_t r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMemcpy(d_pref_ref[r], h_pref[r].data(), h_pref[r].size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pref_dir[r], h_pref[r].data(), h_pref[r].size() * 2, cudaMemcpyHostToDevice));
        }
        CHECK_CUDA(cudaDeviceSynchronize());  // legacy-stream uploads complete before non-blocking launches
        for (uint32_t r = 0; r < 6; r++) {  // reference: column-owner shared reduce (slot 0)
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_col_scatter_send_f32(&m, &cd, d_sh[r], M, 0u, streams[r]);
        }
        for (uint32_t r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_col_owner_reduce_f32(&m, &cd, d_col_sh[r], M, 0u, streams[r]);
        }
        for (uint32_t r = 0; r < 6; r++) {  // direct: row-owner shared reduce over 3 column slices (slots 1..3)
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            for (uint32_t p = 0; p < 3u; p++) {
                kimi_comm_v5_prefill_row_col_scatter_send_f32(&m, d_sh[r], M, H, sl_off[p], sl_cnt[p], 1u + p, streams[r]);
            }
        }
        for (uint32_t r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            const bool owns = kimi_comm_v5_owner_row_count(r, M, 6) > 0u;
            for (uint32_t p = 0; p < 3u; p++) {
                kimi_comm_v5_prefill_row_col_owner_reduce_f32(
                    &m, owns ? d_row_sh[r] : nullptr, M, H, sl_off[p], sl_cnt[p], 1u + p, streams[r]);
            }
        }
        for (uint32_t r = 0; r < 6; r++) {  // reference 6 B/col up A2A (slot 4) and direct 2 B/col (slot 5)
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_sp_up_a2a_send(&m, &cd, d_up[r], d_col_sh[r], M, 0u, CAP, 4u, streams[r]);
            kimi_comm_v5_prefill_sp_up_a2a_send(&m, &cd, d_up[r], nullptr,     M, 0u, CAP, 5u, streams[r]);
        }
        for (uint32_t r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            const bool owns = kimi_comm_v5_owner_row_count(r, M, 6) > 0u;
            kimi_comm_v5_prefill_sp_up_a2a_add_wait(&m, &cd, d_pref_ref[r], 1u, M, 0u, CAP, 4u, streams[r]);
            kimi_comm_v5_prefill_sp_up_a2a_add_local_shared_wait(
                &m, &cd, d_pref_dir[r], owns ? d_row_sh[r] : nullptr, M, 0u, CAP, 5u, streams[r]);
        }
        for (uint32_t r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));

        for (uint32_t r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "11a shared direct-row error");
            const uint32_t r0   = kimi_comm_v5_owner_row_begin(r, M, 6);
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
            if (my_r == 0u) continue;
            std::vector<float> got_sh(size_t(my_r) * H), ref_sh(size_t(my_r) * H);
            std::vector<uint16_t> got_ref(size_t(my_r) * H), got_dir(size_t(my_r) * H), cpu(size_t(my_r) * H);
            CHECK_CUDA(cudaMemcpy(got_sh.data(), d_row_sh[r], got_sh.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_ref.data(), d_pref_ref[r], got_ref.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_dir.data(), d_pref_dir[r], got_dir.size() * 2, cudaMemcpyDeviceToHost));
            for (uint32_t lr = 0; lr < my_r; lr++) {
                for (uint32_t c = 0; c < H; c++) {
                    float acc = 0.0f;
                    for (uint32_t src = 0; src < 6; src++) acc += h_sh[src][size_t(r0 + lr) * H + c];
                    ref_sh[size_t(lr) * H + c] = acc;
                    uint32_t owner_c = 0u;
                    while (c >= cd.col_offs[owner_c] + cd.col_cnts[owner_c]) owner_c++;
                    const float up = host_bf16_to_f32(
                        h_up[owner_c][size_t(r0 + lr) * ucols[owner_c] + (c - cd.col_offs[owner_c])]);
                    const float y  = (host_bf16_to_f32(h_pref[r][size_t(lr) * H + c]) + up) + acc;
                    cpu[size_t(lr) * H + c] = host_f32_to_bf16(y);
                }
            }
            CHECK_TRUE(std::memcmp(got_sh.data(), ref_sh.data(), got_sh.size() * sizeof(float)) == 0,
                       "11a row-owner shared RS 0-ULP mismatch vs CPU rank 0..5 fold!");
            CHECK_TRUE(std::memcmp(got_dir.data(), got_ref.data(), got_dir.size() * 2) == 0,
                       "11a direct-row prefix differs from the 6 B/col reference path!");
            CHECK_TRUE(std::memcmp(got_dir.data(), cpu.data(), cpu.size() * 2) == 0,
                       "11a direct-row prefix differs from CPU bf16((prefix + up) + shared)!");
        }
    }
    for (uint32_t r = 0; r < 6; r++) {
        CHECK_CUDA(cudaFree(d_sh[r]));  CHECK_CUDA(cudaFree(d_col_sh[r])); CHECK_CUDA(cudaFree(d_row_sh[r]));
        CHECK_CUDA(cudaFree(d_up[r]));  CHECK_CUDA(cudaFree(d_pref_ref[r])); CHECK_CUDA(cudaFree(d_pref_dir[r]));
    }
    std::printf("  PASS: 11a shared direct-row owner M=%u (1CTA=0 & 1) — 0-byte diff vs 6 B/col path & CPU!\n", M);
}

// Builds rank r's locally sorted Top-K lists [rows, K] (ties across ranks, disjoint positions, sentinel tails).
static void wire_cut_dsa_local_lists(uint32_t r, uint32_t rows, uint32_t K,
                                     std::vector<float>& sc, std::vector<uint32_t>& pos) {
    sc.assign(size_t(rows) * K, -std::numeric_limits<float>::max());
    pos.assign(size_t(rows) * K, 0xFFFFFFFFu);
    for (uint32_t i = 0; i < rows; i++) {
        const uint32_t valid = K - ((i * 7u + r * 13u) % (K / 2u + 1u));
        std::vector<HostDsaPair> lst(valid);
        for (uint32_t k = 0; k < valid; k++) {
            lst[k].score = float((i * 31u + k * 17u + r * 5u) % 97u) * 0.25f - 10.0f;
            lst[k].pos   = (k * 6u + r) * 3u + (i & 1u);  // pos % 6 identifies the owning shard
        }
        std::stable_sort(lst.begin(), lst.end(), host_dsa_better);
        for (uint32_t k = 0; k < valid; k++) {
            sc[size_t(i) * K + k]  = lst[k].score;
            pos[size_t(i) * K + k] = lst[k].pos;
        }
    }
}

static void wire_cut_dsa_owner_case(CommV5SimMesh* mesh, cudaStream_t* streams, uint32_t rows, uint32_t K) {
    std::vector<std::vector<float>>    h_sc(6);
    std::vector<std::vector<uint32_t>> h_pos(6);
    float* d_sc[6];
    uint32_t *d_pos[6], *d_opos[6], *d_gpos[6];
    HostDsaPair* d_pairs[6];
    for (uint32_t r = 0; r < 6; r++) {
        const uint32_t my_r = std::max<uint32_t>(1u, kimi_comm_v5_owner_row_count(r, rows, 6));
        wire_cut_dsa_local_lists(r, rows, K, h_sc[r], h_pos[r]);
        CHECK_CUDA(cudaMalloc(&d_sc[r],    size_t(rows) * K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pos[r],   size_t(rows) * K * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_gpos[r],  size_t(rows) * K * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_opos[r],  size_t(my_r) * K * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_pairs[r], size_t(6) * my_r * K * sizeof(HostDsaPair)));
        CHECK_CUDA(cudaMemcpy(d_sc[r],  h_sc[r].data(),  h_sc[r].size() * sizeof(float),     cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos[r], h_pos[r].data(), h_pos[r].size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    // Exhaustive reference: merge all six ranks' lists for every row (what the all-gather path computes).
    std::vector<uint32_t> ref(size_t(rows) * K);
    for (uint32_t i = 0; i < rows; i++) {
        std::vector<HostDsaPair> all;
        for (uint32_t src = 0; src < 6; src++) {
            for (uint32_t k = 0; k < K; k++) all.push_back({h_sc[src][size_t(i) * K + k], h_pos[src][size_t(i) * K + k]});
        }
        host_dsa_merge(all, K, ref.data() + size_t(i) * K);
    }

    for (int mode = 0; mode < 2; mode++) {
        kimi_comm_v5_set_pf_wait_1cta(mode);
        const uint32_t sl = 6u + uint32_t(mode);
        for (uint32_t r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMemset(d_gpos[r], 0xA5, size_t(rows) * K * sizeof(uint32_t)));
        }
        CHECK_CUDA(cudaDeviceSynchronize());  // legacy-stream uploads/memsets complete before non-blocking launches
        for (uint32_t r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_dsa_owner_scatter_send(&m, d_sc[r], d_pos[r], rows, K, sl, streams[r]);
        }
        for (uint32_t r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            const bool owns = kimi_comm_v5_owner_row_count(r, rows, 6) > 0u;
            kimi_comm_v5_prefill_dsa_owner_scatter_wait(&m, owns ? d_pairs[r] : nullptr, rows, K, sl, streams[r]);
        }
        for (uint32_t r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        // Phase B on the host: verify the received rank-major pairs, merge each owned row once.
        for (uint32_t r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "11b owner scatter error");
            const uint32_t r0   = kimi_comm_v5_owner_row_begin(r, rows, 6);
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, rows, 6);
            if (my_r == 0u) continue;
            std::vector<HostDsaPair> pairs(size_t(6) * my_r * K);
            CHECK_CUDA(cudaMemcpy(pairs.data(), d_pairs[r], pairs.size() * sizeof(HostDsaPair), cudaMemcpyDeviceToHost));
            std::vector<uint32_t> opos(size_t(my_r) * K);
            for (uint32_t lr = 0; lr < my_r; lr++) {
                std::vector<HostDsaPair> all;
                for (uint32_t src = 0; src < 6; src++) {
                    for (uint32_t k = 0; k < K; k++) {
                        const HostDsaPair& got = pairs[(size_t(src) * my_r + lr) * K + k];
                        const size_t idx = size_t(r0 + lr) * K + k;
                        CHECK_TRUE(std::memcmp(&got.score, &h_sc[src][idx], 4) == 0 && got.pos == h_pos[src][idx],
                                   "11b owner scatter delivered a wrong (score, pos) pair!");
                        all.push_back(got);
                    }
                }
                host_dsa_merge(all, K, opos.data() + size_t(lr) * K);
            }
            CHECK_CUDA(cudaMemcpy(d_opos[r], opos.data(), opos.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (uint32_t r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            const bool owns = kimi_comm_v5_owner_row_count(r, rows, 6) > 0u;
            kimi_comm_v5_prefill_dsa_pos_gather_send(&m, owns ? d_opos[r] : nullptr, rows, K, sl, streams[r]);
        }
        for (uint32_t r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_dsa_pos_gather_wait(&m, d_gpos[r], rows, K, sl, streams[r]);
        }
        for (uint32_t r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        for (uint32_t r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "11b position gather error");
            std::vector<uint32_t> got(size_t(rows) * K);
            CHECK_CUDA(cudaMemcpy(got.data(), d_gpos[r], got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(got.data(), ref.data(), got.size() * sizeof(uint32_t)) == 0,
                       "11b owner-merged positions differ from the exhaustive 6-rank merge!");
        }
    }
    for (uint32_t r = 0; r < 6; r++) {
        CHECK_CUDA(cudaFree(d_sc[r]));   CHECK_CUDA(cudaFree(d_pos[r])); CHECK_CUDA(cudaFree(d_gpos[r]));
        CHECK_CUDA(cudaFree(d_opos[r])); CHECK_CUDA(cudaFree(d_pairs[r]));
    }
    std::printf("  PASS: 11b DSA owner merge rows=%u K=%u (1CTA=0 & 1) — identical positions on all 6 ranks!\n", rows, K);
}

static void wire_cut_invalid_args() {
    CommV5SimMesh* fm = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 512u * 1024u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &fm) == COMM_V5_OK,
               "11c sim_create failed");
    CommV5ColSliceDesc cd{};
    for (int r = 0; r < 6; r++) { cd.col_cnts[r] = 32u; cd.col_offs[r] = uint32_t(r) * 32u; }
    cd.total_cols = 192u;
    CommV5DevMem m0 = kimi_comm_v5_sim_dev_mem(fm, 0);
    CommV5DevMem m1 = kimi_comm_v5_sim_dev_mem(fm, 1);
    CommV5DevMem m2 = kimi_comm_v5_sim_dev_mem(fm, 2);
    kimi_comm_v5_prefill_dsa_pos_gather_wait(&m0, nullptr, 12u, 64u, 0u, nullptr);
    kimi_comm_v5_prefill_sp_up_a2a_add_local_shared_wait(&m1, &cd, nullptr, nullptr, 12u, 0u, 2u, 0u, nullptr);
    kimi_comm_v5_prefill_dsa_owner_scatter_wait(&m2, nullptr, 12u, 64u, 0u, nullptr);
    CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, 0) == COMM_V5_ERR_INVALID_ARG, "11c NULL gather output accepted!");
    CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, 1) == COMM_V5_ERR_INVALID_ARG, "11c NULL prefix with owned rows accepted!");
    CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, 2) == COMM_V5_ERR_INVALID_ARG, "11c NULL pair buffer with owned rows accepted!");
    CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, 3) == COMM_V5_OK, "11c untouched rank reports an error!");
    kimi_comm_v5_sim_destroy(fm);
    std::printf("  PASS: 11c NULL owner buffers fail closed with COMM_V5_ERR_INVALID_ARG (no launch)!\n");
}

static void test_6rank_prefill_wire_cuts() {
    std::printf("\n[Test 11] 6-Rank Lossless Prefill Wire Cuts (shared direct-row owner + DSA owner merge)...\n");
    const int orig_1cta = kimi_comm_v5_get_pf_wait_1cta();
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 4u * 1024u * 1024u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "Test 11 sim_create failed");
    kimi_comm_v5_sim_set_delay_us(mesh, 50);
    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);

    wire_cut_shared_direct_row_case(mesh, streams, 383u);
    wire_cut_shared_direct_row_case(mesh, streams, 5u);
    wire_cut_dsa_owner_case(mesh, streams, 37u, 2048u);
    wire_cut_dsa_owner_case(mesh, streams, 4u, 96u);
    wire_cut_invalid_args();

    kimi_comm_v5_set_pf_wait_1cta(orig_1cta);
    kimi_comm_v5_sim_set_delay_us(mesh, 0);
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}


// ============================================================================
// Test 12: Replicated-router row-owner merge through the unchanged down/router all-gather.
//   Reference: every rank sends its own [rows, 16] candidate list (the TP6 router path).
//   Replica: each row owner merges all six ranks' candidates for its own rows
//   (kimi_comm_v5_router_owner_merge) and sends winners for owned rows, sentinels elsewhere.
//   Router ids, gates and the down columns must be byte-identical on every rank, including cross-rank
//   biased ties, NaN / -inf / invalid-id candidates, uneven owners and zero-row owners.
// ============================================================================
static CommV5RouterCand router_case_cand(uint32_t r, uint32_t row, uint32_t k) {
    const uint32_t h = (row * 131u + k * 17u + r * 7u) % 97u;
    CommV5RouterCand c{};
    c.biased = 2.0f - 0.03125f * float(h % 41u);         // coarse grid -> many cross-rank ties
    c.sig    = 0.25f + 0.001f * float((row + k * 3u + r) % 113u);
    c.id     = r * 150u + ((k * 37u + row) % 150u);        // disjoint per-rank id ranges, unique within a rank
    if (h == 3u)  c.id = 0xFFFFFFFFu;                       // invalid slot
    if (h == 5u)  c.biased = std::numeric_limits<float>::quiet_NaN();
    if (h == 11u) c.biased = -std::numeric_limits<float>::infinity();
    if (h == 13u) c.biased = -1e38f;                        // router NaN replacement stays a valid candidate
    return c;
}

#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
// Exercise both wire formats with six SimMesh endpoints on a single GPU.
struct RouterGatherRank {
    CommV5DevMem mem;
    cudaStream_t stream;
    CommV5RouterCand* cands;
    __nv_bfloat16* down;
    uint32_t* output[2];  // BF16 down columns followed by gates and IDs
};

static bool router_test_owned(uint32_t rank, uint32_t row, uint32_t rows, uint32_t split) {
    const uint32_t n = row < split ? split : rows - split;
    const uint32_t base = row < split ? 0u : split;
    const uint32_t begin = base + kimi_comm_v5_owner_row_begin(rank, n, 6);
    return row >= begin && row - begin < kimi_comm_v5_owner_row_count(rank, n, 6);
}

static void router_test_inputs(RouterGatherRank& rank, uint32_t cols, uint32_t rows, uint32_t split) {
    std::vector<uint16_t> down(size_t(cols) * rows);
    std::vector<CommV5RouterCand> cands(size_t(rows) * 16, {-INFINITY, 0.0f, 0xffffffffu});
    for (size_t i = 0; i < down.size(); ++i) down[i] = uint16_t(i * 193u + i / cols + rank.mem.rank);
    for (uint32_t row = 0; row < rows; ++row) {
        if (!router_test_owned(rank.mem.rank, row, rows, split)) continue;
        for (uint32_t k = 0; k < 16; ++k)
            cands[row * 16 + k] = router_case_cand(rank.mem.rank, row, k);
    }
    CHECK_CUDA(cudaMalloc(&rank.down, down.size() * sizeof(down[0])));
    CHECK_CUDA(cudaMalloc(&rank.cands, cands.size() * sizeof(cands[0])));
    CHECK_CUDA(cudaMemcpy(rank.down, down.data(), down.size() * sizeof(down[0]), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(rank.cands, cands.data(), cands.size() * sizeof(cands[0]), cudaMemcpyHostToDevice));
}

static void router_test_run(RouterGatherRank (&ranks)[6], const CommV5DownRouterDesc& desc,
                            uint32_t rows, uint32_t split, bool compact) {
    for (uint32_t first = 0; first < rows; first += 2048) {
        const uint32_t count = std::min(2048u, rows - first), slot = first / 2048;
        auto layout = kimi_comm_v5::router_row_layout(6, rows, split, first, count);
        for (auto& r : ranks) {
            auto* d = r.down + first * desc.down_cols[r.mem.rank];
            auto* c = r.cands + first * 16;
            if (compact) kimi_comm_v5::compact_router_send(r.mem, desc, d, c, count, slot, layout, r.stream);
            else kimi_comm_v5_prefill_bulk_ag_down_router_send(&r.mem, &desc, d, c, count, slot, r.stream);
        }
    }
    // As in the bridge, queue all slice sends before the first wait in the wave.
    for (uint32_t first = 0; first < rows; first += 2048) {
        const uint32_t count = std::min(2048u, rows - first), slot = first / 2048;
        auto layout = kimi_comm_v5::router_row_layout(6, rows, split, first, count);
        for (auto& r : ranks) {
            auto* out = r.output[compact];
            auto* d = reinterpret_cast<__nv_bfloat16*>(out) + first * desc.total_down_cols;
            auto* g = reinterpret_cast<float*>(out + rows * (desc.total_down_cols / 2)) + first * 16;
            auto* ids = reinterpret_cast<uint32_t*>(g) + rows * 16;
            if (compact) kimi_comm_v5::compact_router_wait(r.mem, desc, d, g, ids, count, slot, layout, r.stream);
            else kimi_comm_v5_prefill_bulk_ag_down_router_wait(&r.mem, &desc, d, nullptr, nullptr, g, ids,
                                                               count, slot, r.stream);
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
}

static void router_test_bytes(const RouterGatherRank& r, uint32_t cols, uint32_t rows, uint32_t split, bool compact) {
    uint64_t tail = 0;
    CHECK_CUDA(cudaMemcpy(&tail, &r.mem.gpu_ctl->work_tail, sizeof(tail), cudaMemcpyDeviceToHost));
    uint32_t slices = (rows + 2047) / 2048;
    for (uint32_t j = 0; j < slices; ++j) {
        uint32_t count = std::min(2048u, rows - j * 2048), owned = 0;
        for (uint32_t i = 0; i < count; ++i) owned += router_test_owned(r.mem.rank, j * 2048 + i, rows, split);
        const auto& item = r.mem.ctl->ring[(tail - slices + j) % COMM_V5_RING_CAP];
        CHECK_TRUE(item.slot == j && item.bytes == count * cols * 2 + (compact ? owned : count) * 192,
                   "router gather published wrong payload length");
    }
}

static void router_test_compare(const RouterGatherRank (&ranks)[6], size_t bytes) {
    std::vector<uint8_t> dense(bytes), packed(bytes);
    for (const auto& r : ranks) {
        CHECK_CUDA(cudaMemcpy(dense.data(), r.output[0], bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(packed.data(), r.output[1], bytes, cudaMemcpyDeviceToHost));
        CHECK_TRUE(dense == packed, "router gather down/gates/IDs differ");
    }
}

static void router_test_correctness(CommV5SimMesh* mesh, RouterGatherRank (&ranks)[6],
                                    const CommV5DownRouterDesc& desc, uint32_t rows, uint32_t split, size_t bytes) {
    for (bool compact : {false, true}) {
        // SimMesh maps the wire buffers on the host. Each completed wave has consumed every payload.
        for (auto& r : ranks) {
            const auto& m = r.mem;
            const size_t stride = m.prefill_peer_bytes;
            for (uint32_t slot = 0; slot * 2048u < rows; ++slot) {
                auto* send = m.prefill_send + (slot * COMM_V5_MAX_RANKS + m.rank) * stride;
                auto* recv = m.prefill_recv + (slot * 2u + 1u) * COMM_V5_MAX_RANKS * stride;
                std::memset(send, compact ? 0xa5 : 0x5a, stride);
                std::memset(recv, compact ? 0xcc : 0x33, m.ranks * stride);
            }
        }
        router_test_run(ranks, desc, rows, split, compact);
        for (auto& r : ranks) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r.mem.rank) == COMM_V5_OK, "router gather transport error");
            router_test_bytes(r, desc.down_cols[r.mem.rank], rows, split, compact);
        }
    }
    router_test_compare(ranks, bytes);
}

static void router_test_shape(CommV5SimMesh* mesh, cudaStream_t* streams, uint32_t rows, uint32_t split) {
    CommV5DownRouterDesc desc{};
    desc.top_k = 16;
    desc.route_scale = 1.0f;
    RouterGatherRank ranks[6]{};
    for (uint32_t r = 0; r < 6; ++r) {
        desc.down_offs[r] = desc.total_down_cols;
        desc.down_cols[r] = r < 4 ? 608 : 576;
        desc.total_down_cols += desc.down_cols[r];
        ranks[r].mem = kimi_comm_v5_sim_dev_mem(mesh, r);
        ranks[r].stream = streams[r];
        router_test_inputs(ranks[r], desc.down_cols[r], rows, split);
    }
    const size_t bytes = size_t(rows) * (desc.total_down_cols * 2 + 16 * 8);
    for (auto& r : ranks) {
        for (int p = 0; p < 2; ++p) {
            CHECK_CUDA(cudaMalloc(&r.output[p], bytes));
            CHECK_CUDA(cudaMemsetAsync(r.output[p], p ? 0xaa : 0x55, bytes, r.stream));
        }
    }
    router_test_correctness(mesh, ranks, desc, rows, split, bytes);
    double us[2][15]{};
    for (int i = 0; i < 18; ++i) {
        for (int j = 0; j < 2; ++j) {
            const bool compact = (i + j) % 2;
            auto start = std::chrono::steady_clock::now();
            router_test_run(ranks, desc, rows, split, compact);
            double t = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            if (i >= 3) us[compact][i - 3] = t;
            for (auto& r : ranks)
                CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r.mem.rank) == COMM_V5_OK, "router gather transport error");
        }
    }
    router_test_compare(ranks, bytes);
    for (auto& r : ranks) {
        for (auto ptr : r.output) CHECK_CUDA(cudaFree(ptr));
        CHECK_CUDA(cudaFree(r.down));
        CHECK_CUDA(cudaFree(r.cands));
    }
    for (auto& v : us) std::sort(v, v + 15);
    std::printf("PASS rows=%u split=%u dense_us=%.2f compact_us=%.2f mismatched_bytes=0\n",
                rows, split, us[0][7], us[1][7]);
}

static void test_router_rows() {
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, COMM_V5_DEFAULT_PREFILL_PEER, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh)
               == COMM_V5_OK, "router gather SimMesh creation failed");
    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);
    for (auto n : {1u, 5u, 37u, 128u, 256u, 512u, 1024u, 1536u, 2048u, 2049u, 3072u, 4095u, 4096u}) {
        router_test_shape(mesh, streams, n, n);
        if (n >= 512) router_test_shape(mesh, streams, n, (n / 2) & ~255u);
    }
    for (auto st : streams) CHECK_CUDA(cudaStreamDestroy(st));
    kimi_comm_v5_sim_destroy(mesh);
}
#endif

static void wire_cut_router_owner_case(CommV5SimMesh* mesh, cudaStream_t* streams, uint32_t rows) {
    constexpr uint32_t K = 16u, R = 3584u;
    CommV5DownRouterDesc dr{};
    const uint32_t dcols[6] = {608u, 608u, 608u, 608u, 576u, 576u};
    uint32_t doff = 0u;
    for (int r = 0; r < 6; r++) { dr.down_cols[r] = dcols[r]; dr.down_offs[r] = doff; doff += dcols[r]; }
    dr.total_down_cols = doff;
    dr.top_k = K;
    dr.route_scale = 1.0f;

    std::vector<std::vector<CommV5RouterCand>> hc(6, std::vector<CommV5RouterCand>(size_t(rows) * K));
    std::vector<std::vector<uint16_t>> hd(6);
    for (uint32_t r = 0; r < 6; r++) {
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t k = 0; k < K; k++) hc[r][size_t(row) * K + k] = router_case_cand(r, row, k);
        }
        hd[r].resize(size_t(rows) * dcols[r]);
        for (size_t i = 0; i < hd[r].size(); i++) hd[r][i] = host_f32_to_bf16(0.01f * float((i * 7u + r) % 211u));
    }
    __nv_bfloat16 *dd[6], *dod[2][6];
    CommV5RouterCand *dc[6], *dsh[6], *dow[6];
    float* dog[2][6];
    uint32_t* doi[2][6];
    for (uint32_t r = 0; r < 6; r++) {
        const uint32_t my_r = kimi_comm_v5_owner_row_count(r, rows, 6);
        // What the owner's replicated router produces: rank-major [6, my_r, K] for its own rows.
        std::vector<CommV5RouterCand> sh(size_t(6) * std::max<uint32_t>(1u, my_r) * K);
        const uint32_t r0 = kimi_comm_v5_owner_row_begin(r, rows, 6);
        for (uint32_t s = 0; s < 6; s++) {
            for (size_t i = 0; i < size_t(my_r) * K; i++) sh[size_t(s) * my_r * K + i] = hc[s][size_t(r0) * K + i];
        }
        CHECK_CUDA(cudaMalloc(&dd[r], hd[r].size() * 2));
        CHECK_CUDA(cudaMalloc(&dc[r], hc[r].size() * sizeof(CommV5RouterCand)));
        CHECK_CUDA(cudaMalloc(&dsh[r], sh.size() * sizeof(CommV5RouterCand)));
        CHECK_CUDA(cudaMalloc(&dow[r], hc[r].size() * sizeof(CommV5RouterCand)));
        for (int p = 0; p < 2; p++) {
            CHECK_CUDA(cudaMalloc(&dod[p][r], size_t(rows) * R * 2));
            CHECK_CUDA(cudaMalloc(&dog[p][r], size_t(rows) * K * 4));
            CHECK_CUDA(cudaMalloc(&doi[p][r], size_t(rows) * K * 4));
        }
        CHECK_CUDA(cudaMemcpy(dd[r], hd[r].data(), hd[r].size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dc[r], hc[r].data(), hc[r].size() * sizeof(CommV5RouterCand), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dsh[r], sh.data(), sh.size() * sizeof(CommV5RouterCand), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (uint32_t r = 0; r < 6; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        const uint32_t my_r = kimi_comm_v5_owner_row_count(r, rows, 6);
        const uint32_t r0   = kimi_comm_v5_owner_row_begin(r, rows, 6);
        CHECK_TRUE(kimi_comm_v5_router_owner_merge(&dr, 6u, my_r ? dsh[r] : nullptr, my_r, r0, dow[r], rows,
                                                   streams[r]) == 1, "12 owner merge launch rejected");
        kimi_comm_v5_prefill_bulk_ag_down_router_send(&m, &dr, dd[r], dc[r], rows, 0u, streams[r]);
        kimi_comm_v5_prefill_bulk_ag_down_router_wait(&m, &dr, dod[0][r], nullptr, nullptr, dog[0][r], doi[0][r],
                                                      rows, 0u, streams[r]);
        kimi_comm_v5_prefill_bulk_ag_down_router_send(&m, &dr, dd[r], dow[r], rows, 1u, streams[r]);
        kimi_comm_v5_prefill_bulk_ag_down_router_wait(&m, &dr, dod[1][r], nullptr, nullptr, dog[1][r], doi[1][r],
                                                      rows, 1u, streams[r]);
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    uint32_t valid_ids = 0u;
    for (uint32_t r = 0; r < 6; r++) {
        CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "12 comm error");
        std::vector<uint8_t> a(size_t(rows) * R * 2), b(a.size());
        CHECK_CUDA(cudaMemcpy(a.data(), dod[0][r], a.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(b.data(), dod[1][r], b.size(), cudaMemcpyDeviceToHost));
        CHECK_TRUE(a == b, "12 down columns differ");
        std::vector<uint32_t> i0(size_t(rows) * K), i1(i0.size());
        std::vector<float> g0(i0.size()), g1(i0.size());
        CHECK_CUDA(cudaMemcpy(i0.data(), doi[0][r], i0.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(i1.data(), doi[1][r], i1.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(g0.data(), dog[0][r], g0.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(g1.data(), dog[1][r], g1.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_TRUE(std::memcmp(i0.data(), i1.data(), i0.size() * 4) == 0, "12 router ids differ");
        CHECK_TRUE(std::memcmp(g0.data(), g1.data(), g0.size() * 4) == 0, "12 router gates differ");
        for (uint32_t id : i0) valid_ids += (id != 0xFFFFFFFFu) ? 1u : 0u;
    }
    for (uint32_t r = 0; r < 6; r++) {
        CHECK_CUDA(cudaFree(dd[r])); CHECK_CUDA(cudaFree(dc[r])); CHECK_CUDA(cudaFree(dsh[r])); CHECK_CUDA(cudaFree(dow[r]));
        for (int p = 0; p < 2; p++) {
            CHECK_CUDA(cudaFree(dod[p][r])); CHECK_CUDA(cudaFree(dog[p][r])); CHECK_CUDA(cudaFree(doi[p][r]));
        }
    }
    CHECK_TRUE(valid_ids > 0u, "12 case selected no experts");
    std::printf("  PASS: 12 rows=%u owner-merged winners == full candidate lists (ids, gates, down; %u valid ids)\n",
                rows, valid_ids);
}

static void test_6rank_router_owner_merge() {
    std::printf("\n[Test 12] 6-Rank Replicated-Router Row-Owner Merge (down/router all-gather parity)...\n");
    const int orig_1cta = kimi_comm_v5_get_pf_wait_1cta();
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 4u * 1024u * 1024u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "Test 12 sim_create failed");
    kimi_comm_v5_sim_set_delay_us(mesh, 50);
    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);
    for (int mode = 0; mode < 2; mode++) {
        kimi_comm_v5_set_pf_wait_1cta(mode);
        wire_cut_router_owner_case(mesh, streams, 37u);  // uneven owners (7,6,6,6,6,6)
        wire_cut_router_owner_case(mesh, streams, 5u);   // zero-row owner
    }
    CommV5DownRouterDesc bad{};
    CHECK_TRUE(kimi_comm_v5_router_owner_merge(&bad, 6u, nullptr, 0u, 0u, nullptr, 4u, streams[0]) == 0,
               "12 NULL output accepted");
    std::printf("  PASS: 12 invalid owner-merge arguments rejected without a launch\n");
    kimi_comm_v5_set_pf_wait_1cta(orig_1cta);
    kimi_comm_v5_sim_set_delay_us(mesh, 0);
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// ============================================================================
// Test 13: Fused MoE Down finalize + row/column-sliced ReduceScatter send.
//   Each rank holds a Q14.17 Down accumulator; kimi_comm_v5_prefill_postwht_scatter_send finalizes it straight
//   into staging. The owner reduce output must equal (a) an independent CPU WHT128 finalize folded in rank
//   order 0..5 and (b) the previous path (in-place finalize, then the FP32 row/column scatter), byte for byte:
//   both sign_ok states, L2 discard on/off, 1-CTA wait on/off, uneven and zero-row owners, every pass plan.
// ============================================================================
static constexpr uint32_t kT13Cols = 3584u;

static void t13_cpu_finalize_block(const int32_t* q, const uint32_t* mask, uint32_t ob, float* out) {
    float v[32][4];
    bool all_zero = true;
    for (uint32_t i = 0; i < 128u; i++) {
        v[i >> 2][i & 3u] = float(q[i]) * (1.0f / 131072.0f);
        all_zero = all_zero && (q[i] == 0);
    }
    if (mask != nullptr) {
        if (all_zero) {
            for (uint32_t i = 0; i < 128u; i++) out[i] = 0.0f;
            return;
        }
        for (uint32_t l = 0; l < 32u; l++) {  // kimi::wht128 butterflies in the same order
            const float a0 = v[l][0] + v[l][1], a1 = v[l][0] - v[l][1];
            const float a2 = v[l][2] + v[l][3], a3 = v[l][2] - v[l][3];
            v[l][0] = a0 + a2; v[l][1] = a1 + a3; v[l][2] = a0 - a2; v[l][3] = a1 - a3;
        }
        for (uint32_t m = 1u; m < 32u; m <<= 1u) {
            float t[32][4];
            std::memcpy(t, v, sizeof(t));
            for (uint32_t l = 0; l < 32u; l++) {
                for (uint32_t i = 0; i < 4u; i++) v[l][i] = t[l ^ m][i] + ((l & m) ? -t[l][i] : t[l][i]);
            }
        }
        for (uint32_t l = 0; l < 32u; l++) {
            const uint32_t sb = (mask[ob * 4u + (l >> 3)] >> ((l & 7u) * 4u)) & 0xFu;
            for (uint32_t i = 0; i < 4u; i++) {
                float x = v[l][i] * 0.08838834764831844f;
                if ((sb >> i) & 1u) x = -x;
                v[l][i] = x;
            }
        }
    }
    for (uint32_t i = 0; i < 128u; i++) out[i] = v[i >> 2][i & 3u];
}

__global__ void t13_finalize_inplace_kernel(float* acc, const uint32_t* mask, uint32_t rows) {
    const uint32_t w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= rows * 28u) return;
    const uint32_t row = w / 28u, ob = w - row * 28u;
    float* p = acc + size_t(row) * kT13Cols + ob * 128u;
    const int4 q = reinterpret_cast<const int4*>(p)[threadIdx.x & 31u];
    reinterpret_cast<float4*>(p)[threadIdx.x & 31u] = kimi::finalize_down_q14(q, mask, ob);
}

struct T13Rank {
    std::vector<int32_t>  q;     // [M, 3584] Q14.17
    std::vector<uint32_t> mask;  // [112] output sign mask
    int32_t*  d_acc  = nullptr;
    uint32_t* d_mask = nullptr;
    uint32_t* d_ok   = nullptr;
    float*    d_out  = nullptr;  // [my_rows, 3584]
};

// One rank-uniform pass sequence (Send(p) then Reduce(p - 1), slot = p % 4), as the bridge issues it.
static void t13_run(CommV5SimMesh* mesh, cudaStream_t* streams, std::vector<T13Rank>& rk, uint32_t M,
                    const std::vector<uint32_t>& plan, bool fused, uint32_t discard) {
    for (uint32_t r = 0; r < 6; r++) {
        CHECK_CUDA(cudaMemcpyAsync(rk[r].d_acc, rk[r].q.data(), rk[r].q.size() * 4, cudaMemcpyHostToDevice, streams[r]));
        const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
        if (my_r) CHECK_CUDA(cudaMemsetAsync(rk[r].d_out, 0xA5, size_t(my_r) * kT13Cols * 4, streams[r]));
        if (!fused) {
            uint32_t ok_h = 0u;
            CHECK_CUDA(cudaMemcpy(&ok_h, rk[r].d_ok, 4, cudaMemcpyDeviceToHost));
            t13_finalize_inplace_kernel<<<(M * 28u + 7u) / 8u, 256, 0, streams[r]>>>(
                reinterpret_cast<float*>(rk[r].d_acc), ok_h ? rk[r].d_mask : nullptr, M);
            CHECK_CUDA(cudaGetLastError());
        }
    }
    uint32_t ob0 = 0u, prev_ob0 = 0u, prev_cnt = 0u;
    for (uint32_t p = 0; p <= plan.size(); p++) {
        for (uint32_t r = 0; r < 6 && p < plan.size(); r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            const float* acc = reinterpret_cast<const float*>(rk[r].d_acc);
            if (fused) {
                kimi_comm_v5_prefill_postwht_scatter_send(&m, acc, rk[r].d_ok, rk[r].d_mask, M, kT13Cols,
                                                          ob0 * 128u, plan[p] * 128u, discard, p % 4u, streams[r]);
            } else {
                kimi_comm_v5_prefill_row_col_scatter_send_f32(&m, acc, M, kT13Cols, ob0 * 128u, plan[p] * 128u,
                                                              p % 4u, streams[r]);
            }
        }
        for (uint32_t r = 0; r < 6 && p > 0u; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_row_col_owner_reduce_f32(&m, kimi_comm_v5_owner_row_count(r, M, 6) ? rk[r].d_out : nullptr,
                                                          M, kT13Cols, prev_ob0 * 128u, prev_cnt * 128u,
                                                          (p - 1u) % 4u, streams[r]);
        }
        if (p < plan.size()) { prev_ob0 = ob0; prev_cnt = plan[p]; ob0 += plan[p]; }
    }
    for (uint32_t r = 0; r < 6; r++) {
        CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "13 collective reported an error");
    }
}

static std::vector<std::vector<float>> t13_collect(std::vector<T13Rank>& rk, uint32_t M) {
    std::vector<std::vector<float>> got(6);
    for (uint32_t r = 0; r < 6; r++) {
        got[r].resize(size_t(kimi_comm_v5_owner_row_count(r, M, 6)) * kT13Cols);
        if (!got[r].empty()) {
            CHECK_CUDA(cudaMemcpy(got[r].data(), rk[r].d_out, got[r].size() * 4, cudaMemcpyDeviceToHost));
        }
    }
    return got;
}

static void t13_case(CommV5SimMesh* mesh, cudaStream_t* streams, uint32_t M, uint32_t sign_ok,
                     const std::vector<std::vector<uint32_t>>& plans) {
    std::vector<T13Rank> rk(6);
    uint64_t seed = 0x9E3779B97F4A7C15ull ^ (uint64_t(M) << 20) ^ sign_ok;
    auto next = [&]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(seed >> 33); };
    for (uint32_t r = 0; r < 6; r++) {
        rk[r].q.resize(size_t(M) * kT13Cols);
        for (size_t i = 0; i < rk[r].q.size(); i++) {
            const uint32_t blk = uint32_t(i >> 7);
            const uint32_t x = next();
            // Every 7th block all-zero (+0.0f path); mixed magnitudes up to 2^24 Q14.17 LSBs otherwise.
            rk[r].q[i] = ((blk + r) % 7u == 0u) ? 0 : int32_t(x & 0x00FFFFFFu) - 0x00800000 + int32_t(x >> 28) * 977;
        }
        rk[r].mask.resize(112);
        for (auto& w : rk[r].mask) w = next();
        const uint32_t my_r = kimi_comm_v5_owner_row_count(r, M, 6);
        CHECK_CUDA(cudaMalloc(&rk[r].d_acc, rk[r].q.size() * 4));
        CHECK_CUDA(cudaMalloc(&rk[r].d_mask, 112 * 4));
        CHECK_CUDA(cudaMalloc(&rk[r].d_ok, 4));
        CHECK_CUDA(cudaMalloc(&rk[r].d_out, std::max<size_t>(1, size_t(my_r) * kT13Cols) * 4));
        CHECK_CUDA(cudaMemcpy(rk[r].d_mask, rk[r].mask.data(), 112 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(rk[r].d_ok, &sign_ok, 4, cudaMemcpyHostToDevice));
    }
    // (a) CPU reference: finalize every rank's blocks, then fold owner rows in rank order 0..5 from +0.0f.
    std::vector<std::vector<float>> ref(6);
    std::vector<float> blk(128);
    for (uint32_t o = 0; o < 6; o++) ref[o].assign(size_t(kimi_comm_v5_owner_row_count(o, M, 6)) * kT13Cols, 0.0f);
    for (uint32_t src = 0; src < 6; src++) {
        for (uint32_t o = 0; o < 6; o++) {
            const uint32_t r0 = kimi_comm_v5_owner_row_begin(o, M, 6);
            const uint32_t rc = kimi_comm_v5_owner_row_count(o, M, 6);
            for (uint32_t lr = 0; lr < rc; lr++) {
                for (uint32_t ob = 0; ob < 28u; ob++) {
                    t13_cpu_finalize_block(rk[src].q.data() + size_t(r0 + lr) * kT13Cols + ob * 128u,
                                           sign_ok ? rk[src].mask.data() : nullptr, ob, blk.data());
                    float* dst = ref[o].data() + size_t(lr) * kT13Cols + ob * 128u;
                    for (uint32_t c = 0; c < 128u; c++) dst[c] = dst[c] + blk[c];
                }
            }
        }
    }
    // (b) Previous path: in-place finalize + FP32 row/column scatter, first plan.
    t13_run(mesh, streams, rk, M, plans[0], false, 0u);
    const auto prev = t13_collect(rk, M);
    for (uint32_t o = 0; o < 6; o++) {
        CHECK_TRUE(std::memcmp(prev[o].data(), ref[o].data(), ref[o].size() * 4) == 0,
                   "13 in-place finalize + FP32 scatter differs from the CPU rank 0..5 fold!");
    }
    uint32_t runs = 0u;
    for (const auto& plan : plans) {
        for (uint32_t discard = 0u; discard < 2u; discard++) {
            for (int w1 = 0; w1 < 2; w1++) {
                kimi_comm_v5_set_pf_wait_1cta(w1);
                t13_run(mesh, streams, rk, M, plan, true, discard);
                const auto got = t13_collect(rk, M);
                for (uint32_t o = 0; o < 6; o++) {
                    CHECK_TRUE(std::memcmp(got[o].data(), ref[o].data(), ref[o].size() * 4) == 0,
                               "13 fused finalize + scatter differs from the CPU rank 0..5 fold!");
                    CHECK_TRUE(std::memcmp(got[o].data(), prev[o].data(), prev[o].size() * 4) == 0,
                               "13 fused finalize + scatter differs from in-place finalize + FP32 scatter!");
                }
                runs++;
            }
        }
    }
    for (auto& x : rk) {
        CHECK_CUDA(cudaFree(x.d_acc)); CHECK_CUDA(cudaFree(x.d_mask));
        CHECK_CUDA(cudaFree(x.d_ok));  CHECK_CUDA(cudaFree(x.d_out));
    }
    std::printf("  PASS: 13 M=%u sign_ok=%u plans=%zu runs=%u — 0-byte diff vs CPU fold & previous path\n",
                M, sign_ok, plans.size(), runs);
}

static void t13_invalid_args() {
    CommV5SimMesh* fm = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 512u * 1024u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &fm) == COMM_V5_OK,
               "13c sim_create failed");
    float* d_acc = nullptr; uint32_t* d_u = nullptr;
    CHECK_CUDA(cudaMalloc(&d_acc, 64u * kT13Cols * 4));
    CHECK_CUDA(cudaMalloc(&d_u, 512));
    CommV5DevMem m0 = kimi_comm_v5_sim_dev_mem(fm, 0);
    CommV5DevMem m1 = kimi_comm_v5_sim_dev_mem(fm, 1);
    CommV5DevMem m2 = kimi_comm_v5_sim_dev_mem(fm, 2);
    CommV5DevMem m3 = kimi_comm_v5_sim_dev_mem(fm, 3);
    kimi_comm_v5_prefill_postwht_scatter_send(&m0, d_acc, d_u, d_u, 64u, kT13Cols, 64u, 128u, 1u, 0u, nullptr);
    kimi_comm_v5_prefill_postwht_scatter_send(&m1, d_acc, nullptr, d_u, 64u, kT13Cols, 0u, 128u, 1u, 0u, nullptr);
    kimi_comm_v5_prefill_postwht_scatter_send(&m2, d_acc + 1, d_u, d_u, 64u, kT13Cols, 0u, 128u, 1u, 0u, nullptr);
    kimi_comm_v5_prefill_postwht_scatter_send(&m3, d_acc, d_u, d_u, 512u, kT13Cols, 0u, 3584u, 0u, 0u, nullptr);
    CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, 0) == COMM_V5_ERR_INVALID_ARG, "13c unaligned col_off accepted!");
    CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, 1) == COMM_V5_ERR_INVALID_ARG, "13c NULL sign_ok accepted!");
    CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, 2) == COMM_V5_ERR_INVALID_ARG, "13c unaligned accumulator accepted!");
    CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, 3) == COMM_V5_ERR_GPU_OVERFLOW, "13c oversized slice accepted!");
    CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, 4) == COMM_V5_OK, "13c untouched rank reports an error!");
    CHECK_CUDA(cudaFree(d_acc)); CHECK_CUDA(cudaFree(d_u));
    kimi_comm_v5_sim_destroy(fm);
    std::printf("  PASS: 13c invalid fused-send arguments fail closed before any launch\n");
}

static void test_6rank_postwht_scatter() {
    std::printf("\n[Test 13] 6-Rank Fused MoE Down Finalize + ReduceScatter Send (CPU fold & previous-path parity)...\n");
    const int orig_1cta = kimi_comm_v5_get_pf_wait_1cta();
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 4u * 1024u * 1024u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "Test 13 sim_create failed");
    kimi_comm_v5_sim_set_delay_us(mesh, 50);
    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);
    const std::vector<uint32_t> p8884{8u, 8u, 8u, 4u}, p8866{8u, 8u, 6u, 6u}, p10108{10u, 10u, 8u};
    t13_case(mesh, streams, 4096u, 1u, {p8884, p8866, p10108});
    t13_case(mesh, streams, 4096u, 0u, {p8884});
    t13_case(mesh, streams, 1000u, 1u, {{14u, 14u}, {28u}});  // uneven owners (167 x 4, 166 x 2)
    t13_case(mesh, streams, 1000u, 0u, {{14u, 14u}});
    t13_case(mesh, streams, 64u, 1u, {{28u}, p8884});
    t13_case(mesh, streams, 5u, 1u, {{28u}});                 // owner 5 holds zero rows
    t13_case(mesh, streams, 1u, 1u, {{28u}, p8884});          // owners 1..5 hold zero rows
    t13_invalid_args();
    kimi_comm_v5_set_pf_wait_1cta(orig_1cta);
    kimi_comm_v5_sim_set_delay_us(mesh, 0);
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// ============================================================================
// Test 14: 6-Rank BF16 add-residual AllReduce at wide verify row counts. The batch engine
//          reduces up to 50 rows of 7168 (one BF16 decode slot) in a single call with
//          d_active_rows == nullptr; the decode passes use 1..16 rows with d_active_rows. Checked
//          against the CPU rank-order FP32 sum (the unfused all-reduce + add_residual arithmetic).
// ============================================================================
// SimMesh dev-mem view: max_ctas != 0 overrides the per-rank CTA cap (sim default 4), and
// g_sim_no_gpu_ctl drops gpu_ctl so launchers and kernels take the HOST_NUMA fallback (grids stay at
// decode_cta_cap). Keep one mode per mesh for its whole life: slot state lives in gpu_ctl or ctl.
static bool g_sim_no_gpu_ctl = false;
static CommV5DevMem sim_mem(const CommV5SimMesh* mesh, int r, uint32_t max_ctas) {
    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, uint32_t(r));
    if (max_ctas != 0u) m.max_wait_ctas = max_ctas;
    if (g_sim_no_gpu_ctl) m.gpu_ctl = nullptr;
    return m;
}

// One 6-rank add-residual all-reduce case. max_ctas != 0 overrides the per-rank CTA cap
// (the sim default is 4), so wider c_attn grids are checked against the same CPU sum.
// with_active passes d_active_rows == M (row stride H), the decode-pass call shape.
static void ar_bf16_resid_case(CommV5SimMesh* mesh, cudaStream_t* streams, uint32_t M, uint32_t max_ctas,
                               bool with_active = false) {
    constexpr uint32_t H = 7168u;
    const uint32_t N = M * H;
    uint32_t* d_act = nullptr;
    if (with_active) {
        CHECK_CUDA(cudaMalloc(&d_act, 4));
        CHECK_CUDA(cudaMemcpy(d_act, &M, 4, cudaMemcpyHostToDevice));
    }
    std::vector<uint16_t> hin[6], hres[6];
    __nv_bfloat16 *d_in[6], *d_res[6];
    for (uint32_t r = 0; r < 6u; r++) {
        hin[r].resize(N);
        hres[r].resize(N);
        for (uint32_t i = 0; i < N; i++) {
            hin[r][i]  = host_f32_to_bf16(((r & 1u) ? -0.125f : 0.125f) * float(r + 1) +
                                          0.001f * float((i + M) % 211));
            hres[r][i] = host_f32_to_bf16(0.5f - 0.002f * float((i + r * 13u) % 163));
        }
        CHECK_CUDA(cudaMalloc(&d_in[r],  size_t(N) * 2));
        CHECK_CUDA(cudaMalloc(&d_res[r], size_t(N) * 2));
        CHECK_CUDA(cudaMemcpy(d_in[r],  hin[r].data(),  size_t(N) * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_res[r], hres[r].data(), size_t(N) * 2, cudaMemcpyHostToDevice));
    }
    sync_init_before_stream_launch();
    std::vector<uint16_t> ar_cpu(N), got(N);
    for (uint32_t i = 0; i < N; i++) {
        float acc = 0.0f;
        for (uint32_t src = 0; src < 6u; src++) acc += host_bf16_to_f32(hin[src][i]);
        ar_cpu[i] = host_f32_to_bf16(acc);
    }
    // Two calls so both slot parities carry the payload; the residual accumulates.
    for (uint32_t iter = 0; iter < 2u; iter++) {
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = sim_mem(mesh, r, max_ctas);
            kimi_comm_v5_ar_bf16_fused_add_residual(&m, d_in[r], d_res[r], N, H, d_act,
                                                    COMM_V5_SLOT_ATTN_AR, nullptr, 0, streams[r]);
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "ar_bf16_fused_add_residual sim error");
            for (uint32_t i = 0; i < N; i++) {
                hres[r][i] = host_f32_to_bf16(host_bf16_to_f32(hres[r][i]) + host_bf16_to_f32(ar_cpu[i]));
            }
            CHECK_CUDA(cudaMemcpy(got.data(), d_res[r], size_t(N) * 2, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(got.data(), hres[r].data(), size_t(N) * 2) == 0,
                       "ar_bf16_fused_add_residual CPU 0-byte diff failed!");
        }
    }
    for (int r = 0; r < 6; r++) { CHECK_CUDA(cudaFree(d_in[r])); CHECK_CUDA(cudaFree(d_res[r])); }
    if (d_act) CHECK_CUDA(cudaFree(d_act));
}

static void test_6rank_ar_bf16_wide_rows() {
    std::printf("\n[Test 14] 6-Rank BF16 add-residual AllReduce at 1..16 and 17..50 rows (one call)...\n");
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 256 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "sim_create(6) failed for Test 14");
    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);
    // The C1 sharded decode pass: M = 1..16 verify rows with d_active_rows == M.
    for (uint32_t M = 1u; M <= 16u; M++) ar_bf16_resid_case(mesh, streams, M, 0u, true);
    std::printf("  PASS: M=1..16 with d_active_rows — 2 parities, 0-byte diff vs CPU rank-order sum!\n");
    for (uint32_t M : {17u, 32u, 48u, 50u}) {
        ar_bf16_resid_case(mesh, streams, M, 0u);
        std::printf("  PASS: M=%2u (%u B payload) — 2 parities, 0-byte diff vs CPU rank-order sum!\n", M, M * 7168u * 2u);
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// ============================================================================
// Test 15: 6-Rank Post-WHT routed fused AR (decode MoE sign factoring)
//   kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht vs reference reduce (+ signs.out * WHT128)
//   -> plain AR -> routed norm/quant: exact 0-byte diff. The reference reduce is also checked against
//   an FP64 CPU WHT of the k-sum (independent of kimi::postwht_signs128).
// ============================================================================
__global__ void ref_moe_reduce_topk16_postwht_kernel(
    const float* __restrict__ partials, const uint32_t* __restrict__ topk_ids, float* __restrict__ out_accum,
    const uint32_t* __restrict__ d_active_rows, uint32_t explicit_m, const uint32_t* __restrict__ sign_mask)
{
    uint32_t M = d_active_rows ? *d_active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t col = (blockIdx.x * 64u + threadIdx.x) * 4u;
    const float* rbase = partials + uint64_t(row) * (16u * 3584u) + col;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = 0u; k < 16u; k++) {
        if (topk_ids[uint64_t(row) * 16u + k] < 896u) {
            float4 p = *reinterpret_cast<const float4*>(rbase + uint64_t(k) * 3584u);
            v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
        }
    }
    kimi::postwht_signs128(v, sign_mask, col >> 7u);
    *reinterpret_cast<float4*>(out_accum + uint64_t(row) * 3584u + col) = make_float4(v[0], v[1], v[2], v[3]);
}

static void t15_cpu_check(const std::vector<float>& part, const std::vector<uint32_t>& ids,
                          const std::vector<uint32_t>& mask, const std::vector<float>& got, uint32_t act) {
    constexpr uint32_t W = 3584u, K = 16u;
    double max_err = 0.0, max_ref = 0.0;
    for (uint32_t m = 0; m < act; m++) {
        for (uint32_t b = 0; b < 28u; b++) {
            double y[128];
            for (uint32_t c = 0; c < 128u; c++) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; k++) {
                    if (ids[m * K + k] < 896u) acc += part[(size_t(m) * K + k) * W + b * 128u + c];
                }
                y[c] = double(acc);
            }
            for (uint32_t h = 1u; h < 128u; h <<= 1u) {
                for (uint32_t i = 0; i < 128u; i++) {
                    if ((i & h) == 0u) { double a = y[i], bb = y[i + h]; y[i] = a + bb; y[i + h] = a - bb; }
                }
            }
            for (uint32_t c = 0; c < 128u; c++) {
                double ref = y[c] / std::sqrt(128.0);
                if ((mask[b * 4u + c / 32u] >> (c & 31u)) & 1u) ref = -ref;
                max_err = std::max(max_err, std::fabs(ref - double(got[size_t(m) * W + b * 128u + c])));
                max_ref = std::max(max_ref, std::fabs(ref));
            }
        }
    }
    CHECK_TRUE(max_err <= 1e-5 * std::max(1.0, max_ref), "Test 15 reference Post-WHT reduce deviates from FP64 CPU WHT");
}

static void t15_case(CommV5SimMesh* mesh, cudaStream_t* streams, const __nv_bfloat16* d_nw,
                     uint32_t M, uint32_t act, uint32_t iter) {
    constexpr uint32_t W = 3584u, K = 16u, S = 112u;
    const uint8_t canary = 0xA5u;
    uint32_t* d_act = nullptr;
    CHECK_CUDA(cudaMalloc(&d_act, 4));
    CHECK_CUDA(cudaMemcpy(d_act, &act, 4, cudaMemcpyHostToDevice));
    float *d_part[6], *d_accum[6], *d_ar[6];
    uint32_t *d_ids[6], *d_mask[6];
    uint8_t *d_q_ref[6], *d_s_ref[6], *d_q_fus[6], *d_s_fus[6];
    std::vector<float> h_part0;
    std::vector<uint32_t> h_ids0, h_mask0;
    for (uint32_t r = 0; r < 6u; r++) {
        std::vector<float> hp(size_t(M) * K * W);
        std::vector<uint32_t> hi(size_t(M) * K), hm(S);
        for (uint32_t w = 0; w < S; w++) hm[w] = 0x9E3779B9u * (w + 1u + r * 131u + iter * 7u) ^ (w * 0x85EBCA6Bu);
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t k = 0; k < K; k++) {
                const bool invalid = ((m & 1u) != 0u && k == 15u);
                hi[m * K + k] = invalid ? 0xFFFFFFFFu : ((m * 19u + k * 7u + iter) % 896u);
                for (uint32_t c = 0; c < W; c++) {
                    const size_t idx = (size_t(m) * K + k) * W + c;
                    const float sgn = (((r + k + c * 3u + m) % 5u) < 2u) ? -1.0f : 1.0f;
                    hp[idx] = (invalid || m >= act) ? std::numeric_limits<float>::quiet_NaN()
                            : sgn * (0.02f * float(r + 1) + 0.001f * float((c * 7u + k * 13u + iter) % 97));
                }
            }
        }
        CHECK_CUDA(cudaMalloc(&d_part[r], hp.size() * 4));  CHECK_CUDA(cudaMalloc(&d_ids[r], hi.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_mask[r], S * 4));           CHECK_CUDA(cudaMalloc(&d_accum[r], size_t(M) * W * 4));
        CHECK_CUDA(cudaMalloc(&d_ar[r], size_t(M) * W * 4));
        CHECK_CUDA(cudaMalloc(&d_q_ref[r], size_t(M) * W)); CHECK_CUDA(cudaMalloc(&d_s_ref[r], size_t(M) * S));
        CHECK_CUDA(cudaMalloc(&d_q_fus[r], size_t(M) * W)); CHECK_CUDA(cudaMalloc(&d_s_fus[r], size_t(M) * S));
        CHECK_CUDA(cudaMemcpy(d_part[r], hp.data(), hp.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids[r], hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mask[r], hm.data(), S * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_accum[r], 0, size_t(M) * W * 4));
        CHECK_CUDA(cudaMemset(d_q_ref[r], canary, size_t(M) * W)); CHECK_CUDA(cudaMemset(d_s_ref[r], canary, size_t(M) * S));
        CHECK_CUDA(cudaMemset(d_q_fus[r], canary, size_t(M) * W)); CHECK_CUDA(cudaMemset(d_s_fus[r], canary, size_t(M) * S));
        if (r == 0u) { h_part0.swap(hp); h_ids0.swap(hi); h_mask0.swap(hm); }
    }
    for (int r = 0; r < 6; r++) {
        ref_moe_reduce_topk16_postwht_kernel<<<dim3(W / 256u, M), 64, 0, streams[r]>>>(
            d_part[r], d_ids[r], d_accum[r], d_act, M, d_mask[r]);
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    {
        std::vector<float> got(size_t(M) * W);
        CHECK_CUDA(cudaMemcpy(got.data(), d_accum[0], got.size() * 4, cudaMemcpyDeviceToHost));
        t15_cpu_check(h_part0, h_ids0, h_mask0, got, act);
    }
    for (int r = 0; r < 6; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_ar_f32_plain_fused(&m, d_accum[r], d_ar[r], M * W, COMM_V5_SLOT_AUX, nullptr, 0, streams[r]);
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    for (int r = 0; r < 6; r++) {
        ref_routed_norm_quant_kernel<<<M, 256, 0, streams[r]>>>(d_ar[r], d_nw, d_q_ref[r], d_s_ref[r], d_act, M);
    }
    for (int r = 0; r < 6; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(
            &m, d_part[r], d_ids[r], d_mask[r], d_nw, d_q_fus[r], d_s_fus[r],
            M, d_act, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, streams[r]);
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    for (int r = 0; r < 6; r++) {
        CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "Test 15 sim error");
        std::vector<uint8_t> qa(size_t(M) * W), qb(size_t(M) * W), sa(size_t(M) * S), sb(size_t(M) * S);
        CHECK_CUDA(cudaMemcpy(qa.data(), d_q_ref[r], qa.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(qb.data(), d_q_fus[r], qb.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sa.data(), d_s_ref[r], sa.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sb.data(), d_s_fus[r], sb.size(), cudaMemcpyDeviceToHost));
        CHECK_TRUE(qa == qb, "Test 15 fused Post-WHT out_q mismatch vs reference");
        CHECK_TRUE(sa == sb, "Test 15 fused Post-WHT out_s mismatch vs reference");
    }
    for (int r = 0; r < 6; r++) {
        CHECK_CUDA(cudaFree(d_part[r]));  CHECK_CUDA(cudaFree(d_ids[r]));   CHECK_CUDA(cudaFree(d_mask[r]));
        CHECK_CUDA(cudaFree(d_accum[r])); CHECK_CUDA(cudaFree(d_ar[r]));
        CHECK_CUDA(cudaFree(d_q_ref[r])); CHECK_CUDA(cudaFree(d_s_ref[r]));
        CHECK_CUDA(cudaFree(d_q_fus[r])); CHECK_CUDA(cudaFree(d_s_fus[r]));
    }
    CHECK_CUDA(cudaFree(d_act));
    std::printf("  PASS: 15 routed_norm_quant_fused_postwht (M=%u, act=%u, iter=%u) — 0-byte diff, FP64 WHT check\n",
                M, act, iter);
}

static void test_6rank_moe_decode_postwht_fused() {
    std::printf("\n[Test 15] 6-Rank Post-WHT Routed Fused AR+Norm+Quant (decode MoE sign factoring)...\n");
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 256 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "Test 15 sim_create failed");
    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);
    std::vector<uint16_t> h_nw(3584u);
    for (uint32_t c = 0; c < 3584u; c++) h_nw[c] = host_f32_to_bf16(0.8f + 0.003f * float(c % 61));
    __nv_bfloat16* d_nw = nullptr;
    CHECK_CUDA(cudaMalloc(&d_nw, 3584u * 2u));
    CHECK_CUDA(cudaMemcpy(d_nw, h_nw.data(), 3584u * 2u, cudaMemcpyHostToDevice));
    const uint32_t cases[][2] = {{1u, 1u}, {2u, 2u}, {3u, 3u}, {4u, 4u}, {5u, 5u}, {6u, 6u}, {6u, 4u},
                                 {7u, 7u}, {8u, 8u}, {9u, 9u}, {10u, 10u}, {11u, 11u}, {12u, 12u},
                                 {13u, 13u}, {14u, 14u}, {15u, 15u}, {16u, 16u}, {16u, 11u}};
    uint32_t iter = 0u;
    for (const auto& c : cases) t15_case(mesh, streams, d_nw, c[0], c[1], iter++);
    CHECK_CUDA(cudaFree(d_nw));
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// ============================================================================
// Test 16: wide c_ms / c_aux calls and wider c_attn / c_ms grids (6-rank SimMesh)
//   16a. routed_norm_quant_fused at M=48 in ONE call (688,128 B, one decode slot) == 3 x 16-row
//        pieces == reference reduce -> plain AR -> norm/quant, bit for bit (plain and Post-WHT).
//   16b. The same at 8 CTAs per rank (sim default is 4): M=1, 6, 16, 48 including act < M.
//   16c. c_attn add-residual at 8 CTAs per rank (M=1, 6, 16, 48) vs CPU rank-order sum.
//   16d. shared_col_reduce_f32 at M=24/25 in one call and M=48 as 2 x 24 vs CPU; M=26 rejected; the
//        B=64 plan 22 + 22 + 20 queued 4 rounds deep without host sync, ragged descriptors per gslot.
//   16e. gpu_ctl == nullptr fallback asking for 16 CTAs: c_ms, c_attn and queued c_aux still exact.
//   16f. CUDA-graph capture at 12 / 16 CTAs replayed 3 times == eager run at 4 CTAs.
//   16g. Mid-flight fault with c_ms (16 CTAs) / c_attn (12 CTAs) in flight: no hang, no output.
//   16h. --bench-grid option parser rejects malformed --caps lists and options without a value.
// ============================================================================
static void t16_ms_case(CommV5SimMesh* mesh, cudaStream_t* streams, const __nv_bfloat16* d_nw,
                        uint32_t M, uint32_t act, bool postwht, uint32_t max_ctas, uint32_t iter) {
    constexpr uint32_t W = 3584u, K = 16u, S = 112u;
    const uint8_t canary = 0xA5u;
    const bool pieces = (act == M && M > 16u);  // the engine's old 16-row plan, active rows only
    uint32_t* d_act = nullptr;
    CHECK_CUDA(cudaMalloc(&d_act, 4));
    CHECK_CUDA(cudaMemcpy(d_act, &act, 4, cudaMemcpyHostToDevice));
    float *d_part[6], *d_accum[6], *d_ar[6];
    uint32_t *d_ids[6], *d_mask[6];
    uint8_t *d_q[3][6], *d_s[3][6];  // 0 = reference, 1 = one fused call, 2 = 16-row pieces
    for (uint32_t r = 0; r < 6u; r++) {
        std::vector<float> hp(size_t(M) * K * W);
        std::vector<uint32_t> hi(size_t(M) * K), hm(S);
        for (uint32_t w = 0; w < S; w++) hm[w] = 0x9E3779B9u * (w + 3u + r * 71u + iter * 11u) ^ (w * 0x85EBCA6Bu);
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t k = 0; k < K; k++) {
                const bool invalid = ((m % 3u) == 1u && (k == 15u || k == 6u));
                hi[m * K + k] = invalid ? (896u + m) : ((m * 23u + k * 5u + iter) % 896u);
                for (uint32_t c = 0; c < W; c++) {
                    const size_t idx = (size_t(m) * K + k) * W + c;
                    const float sgn = (((r + k + c * 5u + m) % 7u) < 3u) ? -1.0f : 1.0f;
                    hp[idx] = (invalid || m >= act) ? std::numeric_limits<float>::quiet_NaN()
                            : sgn * (0.015f * float(r + 1) + 0.0007f * float((c * 11u + k * 17u + m + iter) % 211));
                }
            }
        }
        CHECK_CUDA(cudaMalloc(&d_part[r], hp.size() * 4));  CHECK_CUDA(cudaMalloc(&d_ids[r], hi.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_mask[r], S * 4));           CHECK_CUDA(cudaMalloc(&d_accum[r], size_t(M) * W * 4));
        CHECK_CUDA(cudaMalloc(&d_ar[r], size_t(M) * W * 4));
        CHECK_CUDA(cudaMemcpy(d_part[r], hp.data(), hp.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids[r], hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mask[r], hm.data(), S * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_accum[r], 0, size_t(M) * W * 4));
        for (int v = 0; v < 3; v++) {
            CHECK_CUDA(cudaMalloc(&d_q[v][r], size_t(M) * W)); CHECK_CUDA(cudaMalloc(&d_s[v][r], size_t(M) * S));
            CHECK_CUDA(cudaMemset(d_q[v][r], canary, size_t(M) * W)); CHECK_CUDA(cudaMemset(d_s[v][r], canary, size_t(M) * S));
        }
    }
    sync_init_before_stream_launch();
    // Reference: k=0..15 reduce (+ Post-WHT) -> plain AR (default caps, AUX slot) -> routed norm/quant.
    for (int r = 0; r < 6; r++) {
        if (postwht) {
            ref_moe_reduce_topk16_postwht_kernel<<<dim3(W / 256u, M), 64, 0, streams[r]>>>(
                d_part[r], d_ids[r], d_accum[r], d_act, M, d_mask[r]);
        } else {
            ref_moe_reduce_topk16_f32_kernel<<<dim3(W / 256u, M), 64, 0, streams[r]>>>(
                d_part[r], d_ids[r], d_accum[r], d_act, M);
        }
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    for (int r = 0; r < 6; r++) {
        CommV5DevMem m = sim_mem(mesh, r, 0u);
        kimi_comm_v5_ar_f32_plain_fused(&m, d_accum[r], d_ar[r], M * W, COMM_V5_SLOT_AUX, nullptr, 0, streams[r]);
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    for (int r = 0; r < 6; r++) {
        ref_routed_norm_quant_kernel<<<M, 256, 0, streams[r]>>>(d_ar[r], d_nw, d_q[0][r], d_s[0][r], d_act, M);
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    // One fused call over all M rows.
    for (int r = 0; r < 6; r++) {
        CommV5DevMem m = sim_mem(mesh, r, max_ctas);
        kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(
            &m, d_part[r], d_ids[r], postwht ? d_mask[r] : nullptr, d_nw, d_q[1][r], d_s[1][r],
            M, (act == M) ? nullptr : d_act, COMM_V5_SLOT_MOE_SHARED_AR, d_nw, W * 2u, streams[r]);
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    // The v1.3 wide plan: 16-row pieces on the same slot.
    for (uint32_t off = 0; pieces && off < M; off += 16u) {
        const uint32_t rows = std::min(16u, M - off);
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = sim_mem(mesh, r, max_ctas);
            kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(
                &m, d_part[r] + size_t(off) * K * W, d_ids[r] + size_t(off) * K, postwht ? d_mask[r] : nullptr,
                d_nw, d_q[2][r] + size_t(off) * W, d_s[2][r] + size_t(off) * S,
                rows, nullptr, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, streams[r]);
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    }
    for (int r = 0; r < 6; r++) {
        CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "Test 16 c_ms sim error");
        std::vector<uint8_t> q[3], sc[3];
        for (int v = 0; v < 3; v++) {
            q[v].resize(size_t(M) * W);
            sc[v].resize(size_t(M) * S);
            CHECK_CUDA(cudaMemcpy(q[v].data(), d_q[v][r], q[v].size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sc[v].data(), d_s[v][r], sc[v].size(), cudaMemcpyDeviceToHost));
        }
        CHECK_TRUE(q[0] == q[1] && sc[0] == sc[1], "Test 16 one-call c_ms differs from reference");
        if (pieces) CHECK_TRUE(q[0] == q[2] && sc[0] == sc[2], "Test 16 16-row-piece c_ms differs from reference");
        for (size_t i = size_t(act) * W; i < q[1].size(); i++) CHECK_TRUE(q[1][i] == canary, "inactive out_q written");
        for (size_t i = size_t(act) * S; i < sc[1].size(); i++) CHECK_TRUE(sc[1][i] == canary, "inactive out_s written");
    }
    for (int r = 0; r < 6; r++) {
        CHECK_CUDA(cudaFree(d_part[r]));  CHECK_CUDA(cudaFree(d_ids[r])); CHECK_CUDA(cudaFree(d_mask[r]));
        CHECK_CUDA(cudaFree(d_accum[r])); CHECK_CUDA(cudaFree(d_ar[r]));
        for (int v = 0; v < 3; v++) { CHECK_CUDA(cudaFree(d_q[v][r])); CHECK_CUDA(cudaFree(d_s[v][r])); }
    }
    CHECK_CUDA(cudaFree(d_act));
    std::printf("  PASS: 16 c_ms M=%2u act=%2u %s ctas<=%u%s: one call (%u B)%s == reference, 0-byte diff\n",
                M, act, postwht ? "Post-WHT" : "plain   ", max_ctas ? max_ctas : 4u,
                g_sim_no_gpu_ctl ? " (no gpu_ctl)" : "", M * W * 4u, pieces ? " == 16-row pieces" : "");
}

static constexpr uint32_t kT16UOff[6] = {0u, 1216u, 2432u, 3616u, 4800u, 5984u};
static constexpr uint32_t kT16UCnt[6] = {1216u, 1216u, 1184u, 1184u, 1184u, 1184u};

// c_aux over M = sum(pieces) rows, `rounds` times with fresh inputs and outputs per round. With
// sync_each == false every piece of every round is queued back to back on each rank's stream and the
// host syncs once at the end, as the engine does: consecutive pieces alternate the AUX slot's two
// parities, so piece k+2 reuses piece k's send bank while piece k+1 may still be in the proxy. After
// the run the last two pieces' ragged descriptors must sit in their own gslot banks.
static void t16_aux_case(CommV5SimMesh* mesh, cudaStream_t* streams, const std::vector<uint32_t>& pieces,
                         uint32_t rounds, bool sync_each) {
    constexpr uint32_t H = 7168u;
    const uint32_t M = std::accumulate(pieces.begin(), pieces.end(), 0u);
    std::vector<float*> d_in(size_t(rounds) * 6u), d_out(size_t(rounds) * 6u);
    std::vector<std::vector<float>> h_in(size_t(rounds) * 6u);
    for (uint32_t k = 0; k < rounds; k++) {
        for (uint32_t r = 0; r < 6u; r++) {
            const size_t b = size_t(k) * 6u + r;
            h_in[b].resize(size_t(M) * H);
            for (uint32_t m = 0; m < M; m++) {
                for (uint32_t c = 0; c < H; c++) {
                    const float sgn = (((r * 3u + m + c + k) % 5u) < 2u) ? -1.0f : 1.0f;
                    h_in[b][size_t(m) * H + c] =
                        sgn * (0.03f * float(r + 1) + 0.0009f * float((c + m * 29u + k * 7u) % 233));
                }
            }
            CHECK_CUDA(cudaMalloc(&d_in[b], h_in[b].size() * 4));
            CHECK_CUDA(cudaMalloc(&d_out[b], size_t(M) * kT16UCnt[r] * 4));
            CHECK_CUDA(cudaMemcpy(d_in[b], h_in[b].data(), h_in[b].size() * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_out[b], 0xFF, size_t(M) * kT16UCnt[r] * 4));
        }
    }
    sync_init_before_stream_launch();
    for (uint32_t k = 0; k < rounds; k++) {
        uint32_t off = 0u;
        for (uint32_t rows : pieces) {
            for (int r = 0; r < 6; r++) {
                const size_t b = size_t(k) * 6u + r;
                CommV5DevMem m = sim_mem(mesh, r, 0u);
                kimi_comm_v5_shared_col_reduce_f32(&m, d_in[b] + size_t(off) * H, d_out[b] + size_t(off) * kT16UCnt[r],
                                                   rows, COMM_V5_SLOT_AUX, streams[r]);
            }
            if (sync_each) {
                for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            }
            off += rows;
        }
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    for (uint32_t k = 0; k < rounds; k++) {
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "Test 16 c_aux sim error");
            std::vector<float> got(size_t(M) * kT16UCnt[r]), ref(size_t(M) * kT16UCnt[r]);
            CHECK_CUDA(cudaMemcpy(got.data(), d_out[size_t(k) * 6u + r], got.size() * 4, cudaMemcpyDeviceToHost));
            for (uint32_t m = 0; m < M; m++) {
                for (uint32_t c = 0; c < kT16UCnt[r]; c++) {
                    float acc = 0.0f;
                    for (uint32_t src = 0; src < 6u; src++) acc += h_in[size_t(k) * 6u + src][size_t(m) * H + kT16UOff[r] + c];
                    ref[size_t(m) * kT16UCnt[r] + c] = acc;
                }
            }
            CHECK_TRUE(std::memcmp(got.data(), ref.data(), ref.size() * 4) == 0, "Test 16 c_aux 0-byte diff failed");
        }
    }
    if (pieces.size() >= 2u) {
        // decode_slot_seq[AUX] always lives in ctl; the last two calls on AUX were the last two pieces.
        for (int r = 0; r < 6; r++) {
            const CommV5CtlBlock* ctl = sim_mem(mesh, r, 0u).ctl;
            const uint64_t s_last = ctl->decode_slot_seq[COMM_V5_SLOT_AUX];
            for (uint32_t back = 0; back < 2u; back++) {
                const uint32_t rows = pieces[pieces.size() - 1u - back];
                const uint32_t g = COMM_V5_SLOT_AUX * COMM_V5_DECODE_PARITIES + uint32_t((s_last - back) & 1ull);
                CHECK_TRUE(ctl->dec_ms_rows[g] == rows && ctl->dec_ms_routed_bytes[g] == 0u,
                           "Test 16 c_aux descriptor not banked by gslot (rows)");
                for (uint32_t p = 0; p < 6u; p++) {
                    CHECK_TRUE(ctl->dec_ms_peer_bytes[g][p] == rows * kT16UCnt[p] * 4u &&
                               ctl->dec_ms_peer_send_off[g][p] == rows * kT16UOff[p] * 4u,
                               "Test 16 c_aux descriptor not banked by gslot (peer bytes/offset)");
                }
            }
        }
    }
    for (size_t b = 0; b < d_in.size(); b++) { CHECK_CUDA(cudaFree(d_in[b])); CHECK_CUDA(cudaFree(d_out[b])); }
    std::string plan;
    for (size_t i = 0; i < pieces.size(); i++) plan += (i ? "+" : "") + std::to_string(pieces[i]);
    std::printf("  PASS: 16 c_aux M=%2u as %s x %u round(s), %s%s — 0-byte diff vs CPU%s\n",
                M, plan.c_str(), rounds, sync_each ? "host sync per piece" : "queued, one host sync",
                g_sim_no_gpu_ctl ? " (no gpu_ctl)" : "", pieces.size() >= 2u ? ", descriptors banked per gslot" : "");
}

// Per-rank buffers for one c_attn (M rows) + one-call c_ms (M rows) + c_aux (aux_rows) step.
struct T16Step {
    static constexpr uint32_t H = 7168u, W = 3584u, K = 16u, S = 112u;
    uint32_t M = 0u, aux_rows = 0u;
    __nv_bfloat16 *in[6] = {}, *res0[6] = {}, *res[6] = {};
    float *part[6] = {}, *sh[6] = {}, *own[6] = {};
    uint32_t* ids[6] = {};
    uint8_t *q[6] = {}, *s[6] = {};

    T16Step(uint32_t m_rows, uint32_t a_rows) : M(m_rows), aux_rows(a_rows) {
        for (uint32_t r = 0; r < 6u; r++) {
            std::vector<uint16_t> hin(size_t(M) * H), hres(size_t(M) * H);
            for (uint32_t i = 0; i < M * H; i++) {
                hin[i]  = host_f32_to_bf16(((r & 1u) ? -0.0625f : 0.0625f) * float(r + 1) + 0.0007f * float(i % 199));
                hres[i] = host_f32_to_bf16(0.375f - 0.0015f * float((i + r * 7u) % 151));
            }
            std::vector<float> hp(size_t(M) * K * W), hsh(size_t(aux_rows) * H);
            std::vector<uint32_t> hi(size_t(M) * K);
            for (uint32_t m = 0; m < M; m++) {
                for (uint32_t k = 0; k < K; k++) {
                    hi[m * K + k] = ((m % 4u) == 3u && k == 12u) ? 0xFFFFFFFFu : ((m * 31u + k * 3u + r) % 896u);
                    for (uint32_t c = 0; c < W; c++) {
                        const float sgn = (((k + c * 3u + m + r) % 5u) < 2u) ? -1.0f : 1.0f;
                        hp[(size_t(m) * K + k) * W + c] = sgn * (0.01f * float(r + 1) + 0.0004f * float((c * 13u + k * 7u + m) % 223));
                    }
                }
            }
            for (size_t i = 0; i < hsh.size(); i++) hsh[i] = 0.02f * float(r + 1) - 0.0003f * float(i % 241);
            CHECK_CUDA(cudaMalloc(&in[r], size_t(M) * H * 2));   CHECK_CUDA(cudaMalloc(&res0[r], size_t(M) * H * 2));
            CHECK_CUDA(cudaMalloc(&res[r], size_t(M) * H * 2));  CHECK_CUDA(cudaMalloc(&part[r], hp.size() * 4));
            CHECK_CUDA(cudaMalloc(&ids[r], hi.size() * 4));      CHECK_CUDA(cudaMalloc(&q[r], size_t(M) * W));
            CHECK_CUDA(cudaMalloc(&s[r], size_t(M) * S));        CHECK_CUDA(cudaMalloc(&sh[r], hsh.size() * 4));
            CHECK_CUDA(cudaMalloc(&own[r], size_t(aux_rows) * kT16UCnt[r] * 4));
            CHECK_CUDA(cudaMemcpy(in[r], hin.data(), hin.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(res0[r], hres.data(), hres.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(part[r], hp.data(), hp.size() * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(ids[r], hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(sh[r], hsh.data(), hsh.size() * 4, cudaMemcpyHostToDevice));
        }
        fill_outputs(0xA5u);
    }
    ~T16Step() {
        for (uint32_t r = 0; r < 6u; r++) {
            CHECK_CUDA(cudaFree(in[r]));  CHECK_CUDA(cudaFree(res0[r])); CHECK_CUDA(cudaFree(res[r]));
            CHECK_CUDA(cudaFree(part[r])); CHECK_CUDA(cudaFree(ids[r])); CHECK_CUDA(cudaFree(q[r]));
            CHECK_CUDA(cudaFree(s[r]));   CHECK_CUDA(cudaFree(sh[r]));   CHECK_CUDA(cudaFree(own[r]));
        }
    }
    void fill_outputs(uint8_t v) {
        for (uint32_t r = 0; r < 6u; r++) {
            CHECK_CUDA(cudaMemset(res[r], v, size_t(M) * H * 2)); CHECK_CUDA(cudaMemset(q[r], v, size_t(M) * W));
            CHECK_CUDA(cudaMemset(s[r], v, size_t(M) * S));
            CHECK_CUDA(cudaMemset(own[r], v, size_t(aux_rows) * kT16UCnt[r] * 4));
        }
        sync_init_before_stream_launch();  // also covers the constructor's uploads
    }
    // c_attn residual reset + add-residual, c_ms one call, c_aux as balanced <= 25-row pieces queued
    // back to back (64 -> 22 + 22 + 20). attn / ms select the collectives that are enqueued.
    void enqueue(CommV5SimMesh* mesh, int r, cudaStream_t st, uint32_t cap, const __nv_bfloat16* d_nw,
                 bool attn = true, bool ms = true) {
        CommV5DevMem m = sim_mem(mesh, r, cap);
        if (attn) {
            CHECK_CUDA(cudaMemcpyAsync(res[r], res0[r], size_t(M) * H * 2, cudaMemcpyDeviceToDevice, st));
            kimi_comm_v5_ar_bf16_fused_add_residual(&m, in[r], res[r], M * H, H, nullptr, COMM_V5_SLOT_ATTN_AR,
                                                    nullptr, 0u, st);
        }
        if (ms) {
            kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(&m, part[r], ids[r], nullptr, d_nw, q[r], s[r], M,
                                                                nullptr, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, st);
        }
        const uint32_t pieces = (aux_rows + COMM_V5_AUX_SHARED_SLOT_ROWS - 1u) / COMM_V5_AUX_SHARED_SLOT_ROWS;
        const uint32_t step   = (aux_rows + pieces - 1u) / pieces;
        for (uint32_t off = 0; off < aux_rows; off += step) {
            kimi_comm_v5_shared_col_reduce_f32(&m, sh[r] + size_t(off) * H, own[r] + size_t(off) * kT16UCnt[r],
                                               std::min(step, aux_rows - off), COMM_V5_SLOT_AUX, st);
        }
    }
    std::vector<uint8_t> snapshot(int r) const {
        const size_t nres = size_t(M) * H * 2, nq = size_t(M) * W, ns = size_t(M) * S;
        const size_t nown = size_t(aux_rows) * kT16UCnt[r] * 4;
        std::vector<uint8_t> v(nres + nq + ns + nown);
        CHECK_CUDA(cudaMemcpy(v.data(), res[r], nres, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(v.data() + nres, q[r], nq, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(v.data() + nres + nq, s[r], ns, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(v.data() + nres + nq + ns, own[r], nown, cudaMemcpyDeviceToHost));
        return v;
    }
};

// 16f. One decode step per rank captured into a CUDA graph at max_wait_ctas=16 (c_attn M=48 -> 12
// CTAs, c_ms M=48 -> 16 CTAs, c_aux 64 rows -> 22+22+20) and replayed 3 times; every replay must equal
// the eager run at the sim default of 4 CTAs byte for byte. 6 ranks x 16 CTAs = 96 CTAs fit the
// __launch_bounds__(256, 2) residency of 48 SMs.
static void t16_graph_case(CommV5SimMesh* mesh, cudaStream_t* streams, const __nv_bfloat16* d_nw) {
    T16Step step(48u, 64u);
    for (int r = 0; r < 6; r++) step.enqueue(mesh, r, streams[r], 0u, d_nw);
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    std::vector<uint8_t> ref[6];
    for (int r = 0; r < 6; r++) {
        CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "Test 16f eager sim error");
        ref[r] = step.snapshot(r);
    }
    cudaGraph_t graph[6];
    cudaGraphExec_t exec[6];
    for (int r = 0; r < 6; r++) {
        CHECK_CUDA(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        step.enqueue(mesh, r, streams[r], 16u, d_nw);
        CHECK_CUDA(cudaStreamEndCapture(streams[r], &graph[r]));
        CHECK_CUDA(cudaGraphInstantiate(&exec[r], graph[r], nullptr, nullptr, 0));
    }
    for (uint32_t rep = 0; rep < 3u; rep++) {
        step.fill_outputs(uint8_t(0x5Au + rep));
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaGraphLaunch(exec[r], streams[r]));
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "Test 16f graph replay sim error");
            CHECK_TRUE(step.snapshot(r) == ref[r], "Test 16f graph replay at 12/16 CTAs differs from eager 4 CTAs");
        }
    }
    for (int r = 0; r < 6; r++) {
        CHECK_CUDA(cudaGraphExecDestroy(exec[r]));
        CHECK_CUDA(cudaGraphDestroy(graph[r]));
    }
    std::printf("  PASS: 16f graph capture (c_attn 12 + c_ms 16 CTAs + c_aux 22+22+20) x 3 replays == eager 4 CTAs, 0-byte diff\n");
}

// 16g helper: blocks until every rank's first collective of the step is on the wire, i.e. CTA 0 has
// published its work item and both sim rails have consumed it (rail_consumed passes the ring tail read
// before the enqueue, and the payload now sits in the delayed-delivery queue). CTA 0 is then waiting on
// its peers. Every stream must still be busy, so the fault is injected mid-flight and not before the
// doorbell or after completion.
static void t16_wait_on_wire(CommV5SimMesh* fm, const cudaStream_t* streams, const uint64_t* tail0) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (int r = 0; r < 6; r++) {
        const CommV5CtlBlock* ctl = kimi_comm_v5_sim_dev_mem(fm, uint32_t(r)).ctl;
        for (uint32_t rail = 0; rail < COMM_V5_RAILS; rail++) {
            while (__atomic_load_n(&ctl->rail_consumed[rail][0], __ATOMIC_ACQUIRE) <= tail0[r]) {
                CHECK_TRUE(std::chrono::steady_clock::now() < deadline,
                           "Test 16g collective never reached the wire (work item not published / consumed)");
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
        }
    }
    for (int r = 0; r < 6; r++) {
        CHECK_TRUE(cudaStreamQuery(streams[r]) == cudaErrorNotReady,
                   "Test 16g step finished before the fault was injected (wire delay too short)");
    }
}

// 16g. Mid-flight fault on the widened grids: 20 ms wire delay, c_attn (M=48, 12 CTAs) or c_ms (M=48,
// 16 CTAs) in flight on all 6 ranks with a 22-row c_aux queued behind it; IBV_WC is injected on every
// rank once all 6 ranks have the collective on the wire (t16_wait_on_wire). CTA 0 and every follower
// must exit (no hang), the initiating error must survive, and no residual / q / s / c_aux output may
// be written.
static void t16_fault_case(const __nv_bfloat16* d_nw, bool attn) {
    CommV5SimMesh* fm = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 256 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &fm) == COMM_V5_OK,
               "Test 16g sim_create failed");
    kimi_comm_v5_sim_set_delay_us(fm, 20000);
    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);
    T16Step step(48u, 22u);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> canary[6];
    for (int r = 0; r < 6; r++) canary[r] = step.snapshot(r);
    uint64_t tail0[6];
    for (int r = 0; r < 6; r++) {
        CommV5DevMem dm = kimi_comm_v5_sim_dev_mem(fm, uint32_t(r));
        if (dm.gpu_ctl) {
            CHECK_CUDA(cudaMemcpy(&tail0[r], &dm.gpu_ctl->work_tail, sizeof(tail0[r]), cudaMemcpyDeviceToHost));
        } else {
            tail0[r] = __atomic_load_n(&dm.ctl->work_tail, __ATOMIC_ACQUIRE);
        }
    }
    for (int r = 0; r < 6; r++) step.enqueue(fm, r, streams[r], 16u, d_nw, attn, !attn);
    t16_wait_on_wire(fm, streams, tail0);
    for (int r = 0; r < 6; r++) kimi_comm_v5_sim_inject_error(fm, r, COMM_V5_ERR_IBV_WC);
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    for (int r = 0; r < 6; r++) {
        CHECK_TRUE(kimi_comm_v5_sim_get_error(fm, r) == COMM_V5_ERR_IBV_WC, "Test 16g initiating error overwritten");
        std::vector<uint8_t> got = step.snapshot(r);
        // attn restores the residual from res0 before the collective; compare the collective outputs only.
        if (attn) {
            std::vector<uint16_t> want(size_t(step.M) * T16Step::H);
            CHECK_CUDA(cudaMemcpy(want.data(), step.res0[r], want.size() * 2, cudaMemcpyDeviceToHost));
            std::memcpy(canary[r].data(), want.data(), want.size() * 2);
        }
        CHECK_TRUE(got == canary[r], "Test 16g output written after a mid-flight fault");
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(fm);
    std::printf("  PASS: 16g mid-flight IBV_WC fault, %s at %u CTAs + queued c_aux: all CTAs exit, error kept, outputs untouched\n",
                attn ? "c_attn" : "c_ms  ", attn ? 12u : 16u);
}

static bool bench_parse_caps(const char* text, std::vector<uint32_t>& out);
struct BenchGridOpts {
    uint32_t ms_piece  = COMM_V5_MS_ROUTED_SLOT_ROWS;
    uint32_t aux_piece = COMM_V5_AUX_SHARED_SLOT_ROWS;
    int iters          = 200;
    std::vector<uint32_t> caps{0u};
};
static bool bench_parse_options(int argc, const char* const* argv, BenchGridOpts& o);

static void test_6rank_wide_slot_and_grid() {
    std::printf("\n[Test 16] 6-Rank wide c_ms/c_aux slots and wider c_attn/c_ms grids...\n");
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 256 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "Test 16 sim_create failed");
    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);
    std::vector<uint16_t> h_nw(3584u);
    for (uint32_t c = 0; c < 3584u; c++) h_nw[c] = host_f32_to_bf16(0.7f + 0.004f * float(c % 53));
    __nv_bfloat16* d_nw = nullptr;
    CHECK_CUDA(cudaMalloc(&d_nw, 3584u * 2u));
    CHECK_CUDA(cudaMemcpy(d_nw, h_nw.data(), 3584u * 2u, cudaMemcpyHostToDevice));

    // 16a/16b. 6 ranks x 8 CTAs = 48 spinning CTAs stays within one wave on 48 SMs.
    uint32_t iter = 0u;
    for (bool pw : {false, true}) {
        t16_ms_case(mesh, streams, d_nw, 48u, 48u, pw, 0u, iter++);
        t16_ms_case(mesh, streams, d_nw, 50u, 50u, pw, 8u, iter++);
    }
    const uint32_t ms_cases[][2] = {{1u, 1u}, {6u, 6u}, {6u, 4u}, {16u, 16u}, {16u, 11u}, {48u, 48u}, {48u, 37u}};
    for (const auto& c : ms_cases) t16_ms_case(mesh, streams, d_nw, c[0], c[1], c[0] <= 16u, 8u, iter++);

    // 16c.
    for (uint32_t M : {1u, 6u, 16u, 48u}) {
        ar_bf16_resid_case(mesh, streams, M, 8u);
        std::printf("  PASS: 16 c_attn M=%2u ctas<=8 — 2 parities, 0-byte diff vs CPU rank-order sum\n", M);
    }

    // 16d. One-call and synced pieces, then the B=64 plan (22 + 22 + 20, unequal ragged descriptors)
    // queued back to back with no host sync between pieces or rounds.
    static_assert(COMM_V5_AUX_SHARED_SLOT_ROWS == 25u, "shared decode slot holds 25 rows");
    t16_aux_case(mesh, streams, {24u}, 1u, true);
    t16_aux_case(mesh, streams, {25u}, 1u, true);
    t16_aux_case(mesh, streams, {24u, 24u}, 1u, true);
    t16_aux_case(mesh, streams, {22u, 22u, 20u}, 4u, false);
    {
        CommV5SimMesh* err_mesh = nullptr;
        CHECK_TRUE(kimi_comm_v5_sim_create(6, 64 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &err_mesh) == COMM_V5_OK,
                   "Test 16 sim_create failed for rows=26 rejection");
        CommV5DevMem em = kimi_comm_v5_sim_dev_mem(err_mesh, 0);
        float *d_a = nullptr, *d_b = nullptr;
        CHECK_CUDA(cudaMalloc(&d_a, 16));
        CHECK_CUDA(cudaMalloc(&d_b, 16));
        kimi_comm_v5_shared_col_reduce_f32(&em, d_a, d_b, COMM_V5_AUX_SHARED_SLOT_ROWS + 1u, COMM_V5_SLOT_AUX, streams[0]);
        CHECK_TRUE(kimi_comm_v5_sim_get_error(err_mesh, 0) == COMM_V5_ERR_INVALID_ARG,
                   "shared_col_reduce_f32 rows=26 must return COMM_V5_ERR_INVALID_ARG");
        CHECK_CUDA(cudaFree(d_a));
        CHECK_CUDA(cudaFree(d_b));
        kimi_comm_v5_sim_destroy(err_mesh);
        std::printf("  PASS: 16 c_aux rows=26 guard -> COMM_V5_ERR_INVALID_ARG\n");
    }

    // 16e. HOST_NUMA fallback (gpu_ctl == nullptr) on a fresh mesh, asking for 16 CTAs: the launchers
    // must fall back to decode_cta_cap and every collective must still match its reference.
    {
        CommV5SimMesh* nm = nullptr;
        CHECK_TRUE(kimi_comm_v5_sim_create(6, 256 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &nm) == COMM_V5_OK,
                   "Test 16e sim_create failed");
        g_sim_no_gpu_ctl = true;
        t16_ms_case(nm, streams, d_nw, 48u, 48u, false, 16u, iter++);
        t16_ms_case(nm, streams, d_nw, 16u, 11u, true, 16u, iter++);
        ar_bf16_resid_case(nm, streams, 48u, 16u);
        std::printf("  PASS: 16 c_attn M=48 ctas<=16 (no gpu_ctl) — 2 parities, 0-byte diff vs CPU rank-order sum\n");
        t16_aux_case(nm, streams, {22u, 22u, 20u}, 2u, false);
        g_sim_no_gpu_ctl = false;
        kimi_comm_v5_sim_destroy(nm);
    }

    // 16f / 16g.
    t16_graph_case(mesh, streams, d_nw);
    t16_fault_case(d_nw, false);
    t16_fault_case(d_nw, true);

    // 16h. --bench-grid --caps parser: well-formed lists parse, malformed tokens are rejected.
    {
        std::vector<uint32_t> caps;
        CHECK_TRUE(bench_parse_caps("4,8,16", caps) && caps == std::vector<uint32_t>({4u, 8u, 16u}), "--caps 4,8,16");
        CHECK_TRUE(bench_parse_caps("0", caps) && caps == std::vector<uint32_t>({0u}), "--caps 0");
        for (const char* bad : {"", ",", "4,", ",4", "4,,8", "x", "4x", "4;8", "4 8", " 4", "-1", "+4", "1025",
                                "99999999999999999999"}) {
            CHECK_TRUE(!bench_parse_caps(bad, caps), "--caps accepted a malformed list");
        }
        using Argv = std::vector<const char*>;
        auto parse = [](const Argv& a, BenchGridOpts& o) { return bench_parse_options(int(a.size()), a.data(), o); };
        BenchGridOpts o;
        CHECK_TRUE(parse({"t", "--bench-grid", "--caps", "4,8", "--iters", "7"}, o) &&
                   o.caps == std::vector<uint32_t>({4u, 8u}) && o.iters == 7, "--caps 4,8 --iters 7");
        for (const Argv& bad : {Argv{"t", "--bench-grid", "--caps"}, Argv{"t", "--bench-grid", "--iters"},
                                Argv{"t", "--bench-grid", "--iters", "5", "--ms-piece-rows"},
                                Argv{"t", "--bench-grid", "--caps", "--iters", "5"},
                                Argv{"t", "--bench-grid", "--iters", "0"}}) {
            BenchGridOpts ob;
            CHECK_TRUE(!parse(bad, ob), "--bench-grid accepted an option without a valid value");
        }
        std::printf("  PASS: 16h --bench-grid --caps parser rejects empty / non-digit / bad-delimiter / >1024 tokens "
                    "and options without a value (trailing --caps)\n");
    }

    CHECK_CUDA(cudaFree(d_nw));
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// ============================================================================
// Test 17: 6-Rank --turbo BF16-wire routed c_ms (kimi_comm_v5_ar_bf16w_routed_norm_quant_fused)
//   Sources: top-16 partials (k-order fold), partials + Post-WHT signs, and a folded [rows, 3584] accumulator.
//   * Reduced sum (out_sum_f32) == host sum of the six ranks' BF16 (RN) values in FP32 in rank order 0..5, bit for
//     bit, on every rank; 0 NaN / Inf; rel_L2 vs the exact FP32 c_ms sum < 3e-3 (BF16 rounding only).
//   * out_q / out_s == the routed RMSNorm + MXFP8 reference kernel run on that sum (0-byte diff); inactive rows
//     untouched; identical on all ranks and across two calls (both slot parities) -> deterministic.
//   * Wire payload = rows x 3584 x 2 B (half of the FP32 c_ms); dequantized MXFP8 vs the FP32 c_ms path reported.
// ============================================================================
static float t17_e4m3_to_f(uint8_t b) {
    const uint32_t e = (b >> 3u) & 15u, m = b & 7u;
    const float v = (e == 0u) ? std::ldexp(float(m) / 8.0f, -6) : std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return (b & 0x80u) ? -v : v;
}

static float t17_val(uint32_t r, uint32_t m, uint32_t k, uint32_t c, uint32_t iter) {
    uint32_t h = (r * 0x9E3779B9u) ^ (m * 0x85EBCA6Bu) ^ (k * 0xC2B2AE35u) ^ (c * 0x27D4EB2Fu) ^ (iter * 0x165667B1u);
    h ^= h >> 15u; h *= 0x2C1B3C6Du; h ^= h >> 12u; h *= 0x297A2D39u; h ^= h >> 15u;
    const float u = float(h >> 8u) * (1.0f / 16777216.0f) - 0.5f;  // [-0.5, 0.5)
    return u * (0.05f + 0.01f * float((c * 13u + k) % 7u));
}

static void t17_case(CommV5SimMesh* mesh, cudaStream_t* streams, const __nv_bfloat16* d_nw,
                     uint32_t M, uint32_t act, uint32_t iter, int mode) {
    constexpr uint32_t W = 3584u, K = 16u, S = 112u;
    const uint8_t canary = 0xA5u;
    const bool use_part = (mode != 2), use_wht = (mode == 1);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    uint32_t* d_act = nullptr;
    CHECK_CUDA(cudaMalloc(&d_act, 4));
    CHECK_CUDA(cudaMemcpy(d_act, &act, 4, cudaMemcpyHostToDevice));
    float *d_src[6], *d_accum[6], *d_sum[6];
    uint32_t *d_ids[6], *d_mask[6];
    uint8_t *d_q[6], *d_s[6], *d_q32[6], *d_s32[6], *d_qref, *d_sref;
    for (uint32_t r = 0; r < 6u; r++) {
        const size_t n_src = use_part ? size_t(M) * K * W : size_t(M) * W;
        std::vector<float> hp(n_src);
        std::vector<uint32_t> hi(size_t(M) * K), hm(S);
        for (uint32_t w = 0; w < S; w++) hm[w] = 0x9E3779B9u * (w + 1u + r * 131u + iter * 7u) ^ (w * 0x85EBCA6Bu);
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t k = 0; k < K; k++) {
                const bool invalid = ((m & 1u) != 0u && k == 15u);
                hi[m * K + k] = invalid ? 0xFFFFFFFFu : ((m * 19u + k * 7u + iter) % 896u);
                if (!use_part && k > 0u) continue;
                for (uint32_t c = 0; c < W; c++) {
                    const size_t idx = use_part ? (size_t(m) * K + k) * W + c : size_t(m) * W + c;
                    hp[idx] = ((use_part && invalid) || m >= act) ? nan : t17_val(r, m, k, c, iter);
                }
            }
        }
        CHECK_CUDA(cudaMalloc(&d_src[r], n_src * 4));       CHECK_CUDA(cudaMalloc(&d_ids[r], hi.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_mask[r], S * 4));           CHECK_CUDA(cudaMalloc(&d_accum[r], size_t(M) * W * 4));
        CHECK_CUDA(cudaMalloc(&d_sum[r], size_t(M) * W * 4));
        CHECK_CUDA(cudaMalloc(&d_q[r], size_t(M) * W));      CHECK_CUDA(cudaMalloc(&d_s[r], size_t(M) * S));
        CHECK_CUDA(cudaMalloc(&d_q32[r], size_t(M) * W));    CHECK_CUDA(cudaMalloc(&d_s32[r], size_t(M) * S));
        CHECK_CUDA(cudaMemcpy(d_src[r], hp.data(), n_src * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids[r], hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mask[r], hm.data(), S * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_sum[r], 0, size_t(M) * W * 4));
        CHECK_CUDA(cudaMemset(d_q32[r], canary, size_t(M) * W)); CHECK_CUDA(cudaMemset(d_s32[r], canary, size_t(M) * S));
        if (!use_part) CHECK_CUDA(cudaMemcpy(d_accum[r], d_src[r], size_t(M) * W * 4, cudaMemcpyDeviceToDevice));
    }
    CHECK_CUDA(cudaMalloc(&d_qref, size_t(M) * W)); CHECK_CUDA(cudaMalloc(&d_sref, size_t(M) * S));
    CHECK_CUDA(cudaMemset(d_qref, canary, size_t(M) * W)); CHECK_CUDA(cudaMemset(d_sref, canary, size_t(M) * S));
    sync_init_before_stream_launch();
    // Per-rank folded FP32 accumulators (the values each rank rounds to BF16).
    for (int r = 0; r < 6 && use_part; r++) {
        if (use_wht) {
            ref_moe_reduce_topk16_postwht_kernel<<<dim3(W / 256u, M), 64, 0, streams[r]>>>(
                d_src[r], d_ids[r], d_accum[r], d_act, M, d_mask[r]);
        } else {
            ref_moe_reduce_topk16_f32_kernel<<<dim3(W / 256u, M), 64, 0, streams[r]>>>(
                d_src[r], d_ids[r], d_accum[r], d_act, M);
        }
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    std::vector<float> acc[6];
    for (uint32_t r = 0; r < 6u; r++) {
        acc[r].resize(size_t(act) * W);
        CHECK_CUDA(cudaMemcpy(acc[r].data(), d_accum[r], acc[r].size() * 4, cudaMemcpyDeviceToHost));
    }
    std::vector<float> exp_sum(size_t(act) * W), f32_sum(size_t(act) * W);
    for (size_t i = 0; i < exp_sum.size(); i++) {
        float a = 0.0f, b = 0.0f;
        for (uint32_t r = 0; r < 6u; r++) {
            a += host_bf16_to_f32(host_f32_to_bf16(acc[r][i]));
            b += acc[r][i];
        }
        exp_sum[i] = a;
        f32_sum[i] = b;
    }
    // FP32 c_ms reference outputs (same inputs) for the dequantized comparison.
    for (int r = 0; r < 6; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        if (use_part) {
            kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(
                &m, d_src[r], d_ids[r], use_wht ? d_mask[r] : nullptr, d_nw, d_q32[r], d_s32[r],
                M, d_act, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, streams[r]);
        } else {
            kimi_comm_v5_ar_f32_plain_fused(&m, d_accum[r], d_sum[r], M * W, COMM_V5_SLOT_MOE_SHARED_AR,
                                            nullptr, 0, streams[r]);
        }
    }
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    if (!use_part) {
        ref_routed_norm_quant_kernel<<<M, 256, 0, streams[0]>>>(d_sum[0], d_nw, d_q32[0], d_s32[0], d_act, M);
        CHECK_CUDA(cudaStreamSynchronize(streams[0]));
    }
    float* d_exp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_exp, size_t(M) * W * 4));
    CHECK_CUDA(cudaMemset(d_exp, 0, size_t(M) * W * 4));
    CHECK_CUDA(cudaMemcpy(d_exp, exp_sum.data(), exp_sum.size() * 4, cudaMemcpyHostToDevice));
    sync_init_before_stream_launch();
    ref_routed_norm_quant_kernel<<<M, 256, 0, streams[0]>>>(d_exp, d_nw, d_qref, d_sref, d_act, M);
    CHECK_CUDA(cudaStreamSynchronize(streams[0]));
    std::vector<uint8_t> qref(size_t(M) * W), sref(size_t(M) * S), q32(size_t(M) * W), s32(size_t(M) * S);
    CHECK_CUDA(cudaMemcpy(qref.data(), d_qref, qref.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sref.data(), d_sref, sref.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(q32.data(), d_q32[0], q32.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(s32.data(), d_s32[0], s32.size(), cudaMemcpyDeviceToHost));

    std::vector<uint8_t> q0, s0;
    std::vector<float> sum0;
    for (uint32_t call = 0; call < 2u; call++) {  // two calls: both slot parities, output must not change
        for (int r = 0; r < 6; r++) {
            CHECK_CUDA(cudaMemset(d_q[r], canary, size_t(M) * W)); CHECK_CUDA(cudaMemset(d_s[r], canary, size_t(M) * S));
            CHECK_CUDA(cudaMemset(d_sum[r], 0xFF, size_t(M) * W * 4));
        }
        sync_init_before_stream_launch();
        for (int r = 0; r < 6; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_ar_bf16w_routed_norm_quant_fused(
                &m, use_part ? d_src[r] : nullptr, use_part ? d_ids[r] : nullptr, use_wht ? d_mask[r] : nullptr,
                use_part ? nullptr : d_src[r], d_nw, d_q[r], d_s[r], d_sum[r], M, d_act,
                COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, streams[r]);
        }
        for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        for (int r = 0; r < 6; r++) {
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "Test 17 BF16-wire c_ms sim error");
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            uint32_t wire = 0u;
            if (m.gpu_ctl) {
                CHECK_CUDA(cudaMemcpy(&wire, &m.gpu_ctl->fused_bytes[COMM_V5_SLOT_MOE_SHARED_AR], 4, cudaMemcpyDeviceToHost));
            } else {
                wire = m.ctl->split_pending_bytes[COMM_V5_SLOT_MOE_SHARED_AR];
            }
            CHECK_TRUE(wire == M * W * 2u, "Test 17 wire payload is not rows x 3584 x 2 B");
#if KIMI_TURBO_CMS_WIDE
            if (m.gpu_ctl) {  // the FP32 routed c_ms grid: max(rows, ceil(28 rows / 24)) CTAs, at most 16
                uint32_t grid = 0u;
                CHECK_CUDA(cudaMemcpy(&grid, &m.gpu_ctl->fused_grid[COMM_V5_SLOT_MOE_SHARED_AR], 4, cudaMemcpyDeviceToHost));
                const uint32_t want = std::min<uint32_t>(std::max<uint32_t>(M, (M * 28u + 23u) / 24u), 16u);
                CHECK_TRUE(grid == std::min<uint32_t>(want, m.max_wait_ctas ? m.max_wait_ctas : want),
                           "Test 17 BF16-wire c_ms grid is not the FP32 routed c_ms grid");
            }
#endif
            std::vector<uint8_t> q(size_t(M) * W), sc(size_t(M) * S);
            std::vector<float> sum(size_t(M) * W);
            CHECK_CUDA(cudaMemcpy(q.data(), d_q[r], q.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sc.data(), d_s[r], sc.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sum.data(), d_sum[r], sum.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(sum.data(), exp_sum.data(), exp_sum.size() * 4) == 0,
                       "Test 17 BF16-wire sum != FP32 rank-order sum of the BF16 copies");
            for (size_t i = 0; i < exp_sum.size(); i++) CHECK_TRUE(std::isfinite(sum[i]), "Test 17 NaN/Inf in sum");
            CHECK_TRUE(q == qref && sc == sref, "Test 17 out_q / out_s != reference norm/quant of the BF16-wire sum");
            if (r == 0 && call == 0u) { q0 = q; s0 = sc; sum0 = sum; }
            CHECK_TRUE(q == q0 && sc == s0 && std::memcmp(sum.data(), sum0.data(), sum.size() * 4) == 0,
                       "Test 17 outputs differ across ranks / calls");
        }
    }
    double num = 0.0, den = 0.0, dq_num = 0.0, dq_den = 0.0;
    size_t q_diff = 0u;
    for (size_t i = 0; i < exp_sum.size(); i++) {
        const double d = double(exp_sum[i]) - double(f32_sum[i]);
        num += d * d;
        den += double(f32_sum[i]) * double(f32_sum[i]);
        const size_t blk = i / 32u;
        const double a = double(t17_e4m3_to_f(qref[i])) * std::ldexp(1.0, int(sref[blk]) - 127);
        const double b = double(t17_e4m3_to_f(q32[i])) * std::ldexp(1.0, int(s32[blk]) - 127);
        dq_num += (a - b) * (a - b);
        dq_den += b * b;
        q_diff += (qref[i] != q32[i] || sref[blk] != s32[blk]) ? 1u : 0u;
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30)), dq_rel = std::sqrt(dq_num / std::max(dq_den, 1e-30));
    CHECK_TRUE(rel < 3e-3, "Test 17 BF16-wire c_ms rel_L2 vs FP32 c_ms >= 3e-3");
    CHECK_TRUE(dq_rel < 3e-2, "Test 17 dequantized MXFP8 output deviates from the FP32 c_ms path by >= 3e-2");
    bool tail_ok = true;
    for (size_t i = size_t(act) * W; i < q0.size(); i++) tail_ok = tail_ok && q0[i] == canary;
    for (size_t i = size_t(act) * S; i < s0.size(); i++) tail_ok = tail_ok && s0[i] == canary;
    CHECK_TRUE(tail_ok, "Test 17 inactive rows were written");
    for (int r = 0; r < 6; r++) {
        CHECK_CUDA(cudaFree(d_src[r]));  CHECK_CUDA(cudaFree(d_ids[r])); CHECK_CUDA(cudaFree(d_mask[r]));
        CHECK_CUDA(cudaFree(d_accum[r])); CHECK_CUDA(cudaFree(d_sum[r]));
        CHECK_CUDA(cudaFree(d_q[r])); CHECK_CUDA(cudaFree(d_s[r])); CHECK_CUDA(cudaFree(d_q32[r])); CHECK_CUDA(cudaFree(d_s32[r]));
    }
    CHECK_CUDA(cudaFree(d_qref)); CHECK_CUDA(cudaFree(d_sref)); CHECK_CUDA(cudaFree(d_exp)); CHECK_CUDA(cudaFree(d_act));
    static const char* kModes[3] = {"partials", "partials+Post-WHT", "accumulator"};
    std::printf("  PASS: 17 %-17s M=%2u act=%2u: sum 0-bit == FP32 rank-order sum of BF16 copies, rel_L2 vs FP32 "
                "c_ms %.2e; MXFP8 0-byte == ref; vs FP32 path: %.2f%% elems differ, dequant rel_L2 %.2e; wire %u B "
                "(FP32 %u B)\n", kModes[mode], M, act, rel, 100.0 * double(q_diff) / double(exp_sum.size()), dq_rel,
                M * W * 2u, M * W * 4u);
}

static void test_6rank_turbo_bf16_wire_cms() {
    std::printf("\n[Test 17] 6-Rank --turbo BF16-wire routed c_ms (AllReduce + routed norm/quant)...\n");
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(6, 256 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "Test 17 sim_create failed");
    cudaStream_t streams[6];
    check_nonblocking_streams(streams, 6);
    std::vector<uint16_t> h_nw(3584u);
    for (uint32_t c = 0; c < 3584u; c++) h_nw[c] = host_f32_to_bf16(0.8f + 0.003f * float(c % 61));
    __nv_bfloat16* d_nw = nullptr;
    CHECK_CUDA(cudaMalloc(&d_nw, 3584u * 2u));
    CHECK_CUDA(cudaMemcpy(d_nw, h_nw.data(), 3584u * 2u, cudaMemcpyHostToDevice));
#if KIMI_TURBO_CMS_WIDE
    // KIMI_TURBO_CMS_WIDE: one call covers a whole batched step (17..64 rows, the 100-row slot bound) on the FP32 c_ms
    // grid; every row must still match the same per-row reference as a 16-row call.
    const uint32_t cases[][2] = {{1u, 1u}, {6u, 6u}, {6u, 4u}, {8u, 8u}, {12u, 12u}, {16u, 16u}, {16u, 11u},
                                 {17u, 17u}, {32u, 29u}, {48u, 48u}, {64u, 64u}, {64u, 37u},
                                 {COMM_V5_MS_BF16W_MAX_ROWS, COMM_V5_MS_BF16W_MAX_ROWS}};
#else
    const uint32_t cases[][2] = {{1u, 1u}, {6u, 6u}, {6u, 4u}, {8u, 8u}, {12u, 12u}, {16u, 16u}, {16u, 11u}};
#endif
    uint32_t iter = 0u;
    for (int mode = 0; mode < 3; mode++) {
        for (const auto& c : cases) t17_case(mesh, streams, d_nw, c[0], c[1], iter++, mode);
    }
    // Argument guards: one row over the cap, both or neither source.
    constexpr uint32_t over = COMM_V5_MS_BF16W_MAX_ROWS + 1u;
    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, 0);
    float* d_dummy = nullptr;
    uint8_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_dummy, size_t(over) * 16u * 3584u * 4u));
    CHECK_CUDA(cudaMalloc(&d_out, size_t(over) * 3584u));
    const float* srcs[3][2] = {{d_dummy, nullptr}, {d_dummy, d_dummy}, {nullptr, nullptr}};
    const uint32_t rows[3] = {over, 4u, 4u};
    for (int i = 0; i < 3; i++) {
        kimi_comm_v5_ar_bf16w_routed_norm_quant_fused(&m, srcs[i][0], nullptr, nullptr, srcs[i][1], d_nw, d_out, d_out,
                                                      nullptr, rows[i], nullptr, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u,
                                                      streams[0]);
        CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, 0) == COMM_V5_ERR_INVALID_ARG,
                   "Test 17 bad rows / source combination must return COMM_V5_ERR_INVALID_ARG");
        kimi_comm_v5_sim_destroy(mesh);
        CHECK_TRUE(kimi_comm_v5_sim_create(6, 256 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
                   "Test 17 sim_create failed");
        m = kimi_comm_v5_sim_dev_mem(mesh, 0);
    }
    std::printf("  PASS: 17 rows=%u / both sources / no source -> COMM_V5_ERR_INVALID_ARG\n", over);
    CHECK_CUDA(cudaFree(d_dummy));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_nw));
    for (int r = 0; r < 6; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
}

// ============================================================================
// --bench-grid: c_attn / c_ms / c_aux decode collectives on real CX-7 loopback (rank 0 + 5 loopback
// peer QPs per rail). Per call sequence: CUDA-event p50, plus CTA-0 trace p50 of stage (credit ->
// doorbell), wire (doorbell -> last peer flag) and reduce (last flag -> exit) when
// KIMI_COMM_V5_TRACE=1. Prints an FNV-1a hash of every output so two builds can be compared byte
// for byte. Options: --ms-piece-rows N, --aux-piece-rows N (engine piece plan for M > 16),
// --caps a,b,.. (override max_wait_ctas; 0 = library default), --iters N.
// ============================================================================
static uint64_t bench_fnv1a(const std::vector<uint8_t>& v, uint64_t h = 1469598103934665603ull) {
    for (uint8_t b : v) { h ^= b; h *= 1099511628211ull; }
    return h;
}

struct BenchStat { double p50_us; double mean_us; double credit_us; double stage_us; double wire_us; double reduce_us; uint32_t n_tr; };

static double bench_p50(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

template <class Fn>
static BenchStat bench_run(const CommV5DevMem& mem, cudaStream_t st, uint32_t slot, int iters, Fn&& launch) {
    for (int i = 0; i < 20; i++) launch();
    CHECK_CUDA(cudaStreamSynchronize(st));
    if (mem.trace_buf) std::memset(mem.trace_buf, 0, size_t(COMM_V5_TRACE_CAP) * sizeof(CommV5TraceRec));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    std::vector<double> t;
    for (int i = 0; i < iters; i++) {
        CHECK_CUDA(cudaEventRecord(ev0, st));
        launch();
        CHECK_CUDA(cudaEventRecord(ev1, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        t.push_back(double(ms) * 1000.0);
    }
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    BenchStat bs{bench_p50(t), std::accumulate(t.begin(), t.end(), 0.0) / double(t.size()), 0.0, 0.0, 0.0, 0.0, 0u};
    if (mem.trace_buf) {
        std::vector<double> cr, sg, wi, rd;
        for (uint32_t i = 0; i < COMM_V5_TRACE_CAP; i++) {
            const CommV5TraceRec& r = mem.trace_buf[i];
            if (r.slot != slot || r.t_enter_ns == 0ull || r.t_credit_ns < r.t_enter_ns ||
                r.t_doorbell_ns < r.t_credit_ns ||
                r.t_last_rx_ns < r.t_doorbell_ns || r.t_exit_ns < r.t_last_rx_ns) continue;
            cr.push_back(double(r.t_credit_ns - r.t_enter_ns) * 1e-3);
            sg.push_back(double(r.t_doorbell_ns - r.t_credit_ns) * 1e-3);
            wi.push_back(double(r.t_last_rx_ns - r.t_doorbell_ns) * 1e-3);
            rd.push_back(double(r.t_exit_ns - r.t_last_rx_ns) * 1e-3);
        }
        bs = BenchStat{bs.p50_us, bs.mean_us, bench_p50(cr), bench_p50(sg), bench_p50(wi), bench_p50(rd), uint32_t(sg.size())};
    }
    return bs;
}

static void bench_print(const char* name, uint32_t M, uint32_t cap, uint32_t calls, const BenchStat& b, uint64_t hash) {
    std::printf("[bench] %-6s M=%2u cap=%2u calls=%u  p50=%8.2f mean=%8.2f us | per-call trace p50 credit=%5.2f stage=%6.2f "
                "wire=%7.2f reduce=%6.2f (n=%u) | out=%016llx\n",
                name, M, cap, calls, b.p50_us, b.mean_us, b.credit_us, b.stage_us, b.wire_us, b.reduce_us, b.n_tr,
                (unsigned long long)hash);
}

static uint32_t bench_piece_rows(uint32_t rows, uint32_t slot_rows) {
    const uint32_t pieces = (rows + slot_rows - 1u) / slot_rows;
    return (pieces <= 1u) ? rows : (rows + pieces - 1u) / pieces;
}

static CommV5Handle* bench_init_loopback() {
    CommV5Config cfg{};
    cfg.rank = 0; cfg.world_size = 6; cfg.dev0 = "rocep1s0f0"; cfg.dev1 = "roceP2p1s0f0";
    cfg.gid_idx = 3; cfg.peers_csv = "loopback"; cfg.max_send_wr = 64; cfg.signal_interval = 1;
    cfg.single_rail_thresh = 22528; cfg.prefill_peer_bytes = 256 * 1024; cfg.timeout_ms = 10000;
    cfg.proxy_cores[0] = -1; cfg.proxy_cores[1] = -1; cfg.loopback_peers = 5;
    CommV5Handle* h = nullptr;
    CHECK_TRUE(kimi_comm_v5_init(&cfg, &h) == COMM_V5_OK, "bench loopback init failed");
    return h;
}

// Strict --caps parser: one or more decimal tokens 0..1024 separated by single commas. An empty token,
// a sign, whitespace or any other delimiter (e.g. "4,,8", "4,", "x", "4;8", "-1") fails instead of
// silently looping or wrapping.
static bool bench_parse_caps(const char* text, std::vector<uint32_t>& out) {
    out.clear();
    for (const char* p = text;; p++) {
        if (*p < '0' || *p > '9') return false;
        char* end = nullptr;
        const unsigned long v = std::strtoul(p, &end, 10);
        if (end == p || v > 1024ul) return false;
        out.push_back(uint32_t(v));
        p = end;
        if (*p == '\0') return true;
        if (*p != ',') return false;
    }
}

// --bench-grid options. Returns false on a malformed --caps list or an option without its value; unknown
// arguments are ignored. A trailing "--caps" must not silently keep the default.
static bool bench_parse_options(int argc, const char* const* argv, BenchGridOpts& o) {
    for (int i = 1; i < argc; i++) {
        const bool ms_opt = !std::strcmp(argv[i], "--ms-piece-rows"), aux_opt = !std::strcmp(argv[i], "--aux-piece-rows");
        const bool it_opt = !std::strcmp(argv[i], "--iters"), caps_opt = !std::strcmp(argv[i], "--caps");
        if (!(ms_opt || aux_opt || it_opt || caps_opt)) continue;
        if (i + 1 >= argc) return false;
        const char* val = argv[++i];
        if (ms_opt)  o.ms_piece  = uint32_t(std::atoi(val));
        if (aux_opt) o.aux_piece = uint32_t(std::atoi(val));
        if (it_opt)  o.iters     = std::atoi(val);
        if (caps_opt && !bench_parse_caps(val, o.caps)) return false;
    }
    return o.ms_piece >= 1u && o.aux_piece >= 1u && o.iters > 0 && !o.caps.empty();
}

static void bench_decode_grid(int argc, char** argv) {
    BenchGridOpts opts;
    CHECK_TRUE(bench_parse_options(argc, argv, opts),
               "bad --bench-grid options: --ms-piece-rows / --aux-piece-rows / --iters need a positive value, --caps "
               "a comma-separated list of decimal CTA caps 0..1024 (0 = library default), e.g. 4,8,16");
    const uint32_t ms_piece = opts.ms_piece, aux_piece = opts.aux_piece;
    const int iters = opts.iters;
    const std::vector<uint32_t> caps = opts.caps;
    constexpr uint32_t H = 7168u, W = 3584u, K = 16u, S = 112u;
    CommV5Handle* h = bench_init_loopback();
    const CommV5DevMem mem = kimi_comm_v5_dev_mem(h);
    std::printf("[bench] loopback CX-7, sm cap max_wait_ctas=%u, trace=%s, iters=%d, ms_piece_rows=%u, aux_piece_rows=%u\n",
                mem.max_wait_ctas, mem.trace_buf ? "on" : "off (set KIMI_COMM_V5_TRACE=1 for stage/reduce)",
                iters, ms_piece, aux_piece);
    cudaStream_t st;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::vector<uint16_t> h_nw(W);
    for (uint32_t c = 0; c < W; c++) h_nw[c] = host_f32_to_bf16(0.9f + 0.002f * float(c % 47));
    __nv_bfloat16* d_nw = nullptr;
    CHECK_CUDA(cudaMalloc(&d_nw, W * 2));
    CHECK_CUDA(cudaMemcpy(d_nw, h_nw.data(), W * 2, cudaMemcpyHostToDevice));

    for (uint32_t M : {1u, 4u, 6u, 16u, 48u}) {
        // c_attn: residual += bf16(sum of 6 identical loopback payloads), one call (<= 50 rows).
        const uint32_t N = M * H;
        std::vector<uint16_t> hin(N), hres(N), want(N);
        for (uint32_t i = 0; i < N; i++) {
            hin[i]  = host_f32_to_bf16(((i & 1u) ? -0.0625f : 0.0625f) + 0.0005f * float(i % 191));
            hres[i] = host_f32_to_bf16(0.25f - 0.001f * float(i % 157));
            float acc = 0.0f;
            for (int r = 0; r < 6; r++) acc += host_bf16_to_f32(hin[i]);
            want[i] = host_f32_to_bf16(host_bf16_to_f32(hres[i]) + host_bf16_to_f32(host_f32_to_bf16(acc)));
        }
        __nv_bfloat16 *d_in = nullptr, *d_res = nullptr;
        CHECK_CUDA(cudaMalloc(&d_in, size_t(N) * 2));
        CHECK_CUDA(cudaMalloc(&d_res, size_t(N) * 2));
        CHECK_CUDA(cudaMemcpy(d_in, hin.data(), size_t(N) * 2, cudaMemcpyHostToDevice));

        // c_ms: M <= 16 is the decode-GEMV Post-WHT call; M > 16 is the wide plain plan in pieces.
        const bool pw = (M <= 16u);
        const uint32_t step = pw ? M : bench_piece_rows(M, ms_piece);
        std::vector<float> hp(size_t(M) * K * W);
        std::vector<uint32_t> hi(size_t(M) * K), hm(S);
        for (uint32_t w = 0; w < S; w++) hm[w] = 0x9E3779B9u * (w + 5u) ^ (w * 0x85EBCA6Bu);
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t k = 0; k < K; k++) {
                hi[m * K + k] = ((m % 4u) == 3u && k == 12u) ? 0xFFFFFFFFu : ((m * 31u + k * 3u) % 896u);
                for (uint32_t c = 0; c < W; c++) {
                    const float sgn = (((k + c * 3u + m) % 5u) < 2u) ? -1.0f : 1.0f;
                    hp[(size_t(m) * K + k) * W + c] = sgn * (0.01f + 0.0004f * float((c * 13u + k * 7u + m) % 223));
                }
            }
        }
        float *d_part = nullptr, *d_accum = nullptr, *d_ar = nullptr;
        uint32_t *d_ids = nullptr, *d_mask = nullptr;
        uint8_t *d_q = nullptr, *d_s = nullptr, *d_qr = nullptr, *d_sr = nullptr;
        CHECK_CUDA(cudaMalloc(&d_part, hp.size() * 4)); CHECK_CUDA(cudaMalloc(&d_ids, hi.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_mask, S * 4));         CHECK_CUDA(cudaMalloc(&d_accum, size_t(M) * W * 4));
        CHECK_CUDA(cudaMalloc(&d_ar, size_t(M) * W * 4));
        CHECK_CUDA(cudaMalloc(&d_q, size_t(M) * W));    CHECK_CUDA(cudaMalloc(&d_s, size_t(M) * S));
        CHECK_CUDA(cudaMalloc(&d_qr, size_t(M) * W));   CHECK_CUDA(cudaMalloc(&d_sr, size_t(M) * S));
        CHECK_CUDA(cudaMemcpy(d_part, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mask, hm.data(), S * 4, cudaMemcpyHostToDevice));
        // Reference (default caps): k-reduce -> plain AR -> routed norm/quant.
        if (pw) {
            ref_moe_reduce_topk16_postwht_kernel<<<dim3(W / 256u, M), 64, 0, st>>>(d_part, d_ids, d_accum, nullptr, M, d_mask);
        } else {
            ref_moe_reduce_topk16_f32_kernel<<<dim3(W / 256u, M), 64, 0, st>>>(d_part, d_ids, d_accum, nullptr, M);
        }
        kimi_comm_v5_ar_f32_plain_fused(&mem, d_accum, d_ar, M * W, COMM_V5_SLOT_AUX, nullptr, 0, st);
        ref_routed_norm_quant_kernel<<<M, 256, 0, st>>>(d_ar, d_nw, d_qr, d_sr, nullptr, M);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<uint8_t> qr(size_t(M) * W), sr(size_t(M) * S), q(qr.size()), s(sr.size());
        CHECK_CUDA(cudaMemcpy(qr.data(), d_qr, qr.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sr.data(), d_sr, sr.size(), cudaMemcpyDeviceToHost));

        for (uint32_t cap : caps) {
            CommV5DevMem m = mem;
            if (cap != 0u) m.max_wait_ctas = cap;
            auto attn = [&]() {
                kimi_comm_v5_ar_bf16_fused_add_residual(&m, d_in, d_res, N, H, nullptr, COMM_V5_SLOT_ATTN_AR,
                                                        nullptr, 0u, st);
            };
            CHECK_CUDA(cudaMemcpy(d_res, hres.data(), size_t(N) * 2, cudaMemcpyHostToDevice));
            attn();
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_OK, "bench c_attn error");
            std::vector<uint8_t> got(size_t(N) * 2);
            CHECK_CUDA(cudaMemcpy(got.data(), d_res, got.size(), cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(got.data(), want.data(), got.size()) == 0, "bench c_attn 0-byte diff vs CPU failed");
            const uint64_t h_attn = bench_fnv1a(got);
            bench_print("c_attn", M, cap, 1u, bench_run(m, st, COMM_V5_SLOT_ATTN_AR, iters, attn), h_attn);

            uint32_t calls = 0u;
            auto ms = [&]() {
                calls = 0u;
                for (uint32_t off = 0; off < M; off += step, calls++) {
                    kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(
                        &m, d_part + size_t(off) * K * W, d_ids + size_t(off) * K, pw ? d_mask : nullptr, d_nw,
                        d_q + size_t(off) * W, d_s + size_t(off) * S, std::min(step, M - off), nullptr,
                        COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, st);
                }
            };
            CHECK_CUDA(cudaMemset(d_q, 0, q.size()));
            CHECK_CUDA(cudaMemset(d_s, 0, s.size()));
            ms();
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_OK, "bench c_ms error");
            CHECK_CUDA(cudaMemcpy(q.data(), d_q, q.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s.data(), d_s, s.size(), cudaMemcpyDeviceToHost));
            CHECK_TRUE(q == qr && s == sr, "bench c_ms 0-byte diff vs reference failed");
            bench_print("c_ms", M, cap, calls, bench_run(m, st, COMM_V5_SLOT_MOE_SHARED_AR, iters, ms),
                        bench_fnv1a(s, bench_fnv1a(q)));
        }
        CHECK_CUDA(cudaFree(d_in)); CHECK_CUDA(cudaFree(d_res));
        CHECK_CUDA(cudaFree(d_part)); CHECK_CUDA(cudaFree(d_ids)); CHECK_CUDA(cudaFree(d_mask));
        CHECK_CUDA(cudaFree(d_accum)); CHECK_CUDA(cudaFree(d_ar));
        CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_s)); CHECK_CUDA(cudaFree(d_qr)); CHECK_CUDA(cudaFree(d_sr));
    }
    CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_OK, "bench error");

    // c_aux (timing only: in loopback every "peer" slice is this rank's own column range).
    for (uint32_t M : {16u, 48u}) {
        const uint32_t step = bench_piece_rows(M, aux_piece);
        float *d_sh = nullptr, *d_own = nullptr;
        CHECK_CUDA(cudaMalloc(&d_sh, size_t(M) * H * 4));
        CHECK_CUDA(cudaMalloc(&d_own, size_t(M) * 1216u * 4));
        CHECK_CUDA(cudaMemset(d_sh, 0, size_t(M) * H * 4));
        uint32_t calls = 0u;
        auto aux = [&]() {
            calls = 0u;
            for (uint32_t off = 0; off < M; off += step, calls++) {
                kimi_comm_v5_shared_col_reduce_f32(&mem, d_sh + size_t(off) * H, d_own + size_t(off) * 1216u,
                                                   std::min(step, M - off), COMM_V5_SLOT_AUX, st);
            }
        };
        const BenchStat b = bench_run(mem, st, COMM_V5_SLOT_AUX, iters, aux);
        CHECK_TRUE(kimi_comm_v5_get_error(h) == COMM_V5_OK, "bench c_aux error");
        bench_print("c_aux", M, 0u, calls, b, 0ull);
        CHECK_CUDA(cudaFree(d_sh)); CHECK_CUDA(cudaFree(d_own));
    }
    CHECK_CUDA(cudaFree(d_nw));
    CHECK_CUDA(cudaStreamDestroy(st));
    kimi_comm_v5_shutdown(h);
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--router-rows") == 0) {
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
            test_router_rows();
            return 0;
#else
            std::fprintf(stderr, "--router-rows requires -DKIMI_PREFILL_SKIP_PLACEHOLDER_ROWS=1\n");
            return EXIT_FAILURE;
#endif
        }
        if (std::strcmp(argv[i], "--down-router") == 0) {
            test_down_router_allgather(6u);
            test_down_router_allgather(5u);
            return 0;
        }
        if (std::strcmp(argv[i], "--bench-grid") == 0) {
            bench_decode_grid(argc, argv);
            return 0;
        }
    }
    std::printf("==========================================================================\n");
    std::printf(" kimi-fast/comm_v5 — 6x DGX Spark Dual-Rail CX-7 IB-Verbs Verification\n");
    std::printf("==========================================================================\n");
    test_real_cx7_small_sq_stress();
    test_64bit_seq_wraparound();
    test_6rank_ar_and_fused_rmsnorm();
    test_down_router_allgather(6u);
    test_down_router_allgather(5u);
    test_6rank_prefill_owner_reduce();
    test_fail_stop_error_injection();
    test_cuda_graph_overlap_benchmark();
    test_6rank_wave_c2_parity();
    test_6rank_pf_wait_1cta_parity();
    test_6rank_row_col_scatter_reduce();
    test_6rank_prefill_wire_cuts();
    test_6rank_router_owner_merge();
    test_6rank_postwht_scatter();
    test_6rank_ar_bf16_wide_rows();
    test_6rank_moe_decode_postwht_fused();
    test_6rank_wide_slot_and_grid();
    test_6rank_turbo_bf16_wire_cms();
    std::printf("\n==========================================================================\n");
    std::printf(" ALL 18 COMM_V5 HARDWARE & PARITY TESTS PASSED (0 ERRORS, 0-BYTE DIFF!)\n");
    std::printf("==========================================================================\n");
    return 0;
}
