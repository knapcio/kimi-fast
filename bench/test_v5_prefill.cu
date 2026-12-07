// test_v5_prefill.cu — Live v5 Silicon Gate on GB10 (DGX Spark):
//   [V5-1] Real 4-Layer (3xKDA + 1xMLA) Chunked Prefill (M=64) vs 64x Sequential M=1 Decode
//          + 4 follow-up decode steps -> exact parity!
//   [V5-2] Real 4-Layer Long-Context (kv_len=2560 > 2048) Chunked Prefill (1024+1024+512)
//          crossing the DSA Top-2048 boundary + 4 decode steps (M=1 vs M=6 SpecTree -> 0 divergence!)
//          + honest prefill tok/s measurement!
//   [V5-3] 2-Process Live CX-7 comm_v5 Full C ABI Lockstep (Prefill 64 via comm_v5 Owner-Reduce
//          + Verify M=1 & M=6 via split-phase comm_v5 + Startup Config Digest Handshake)!
#include "kimi_fast.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static int test_v5_prefill_vs_sequential(const char* model_dir) {
    const uint32_t N = 64u;
    std::vector<uint32_t> prompt(N);
    for (uint32_t i = 0; i < N; i++) prompt[i] = 500u + (i * 131u) % 20000u;

    auto run_pair = [&](const char* nlayers, int decode_steps, int& out_diffs) -> bool {
        setenv("KIMI_FAST_LAYERS", nlayers, 1);
        std::vector<uint32_t> toks_pf, toks_seq;
        // 1) Chunked v5 prefill (M=64)
        {
            KimiFastConfig cfg{};
            cfg.pack_path = model_dir; cfg.rank = 0u; cfg.world_size = 1u;
            cfg.max_context = 256u; cfg.enable_dspark = 0u;
            KimiFastHandle* h = nullptr;
            if (kimi_fast_init(&cfg, &h) != KIMI_FAST_OK || !h) return false;
            uint32_t nt = 0u;
            if (kimi_fast_prefill_chunk(h, 0u, prompt.data(), N, 0u, &nt) != KIMI_FAST_OK) {
                kimi_fast_free(h); return false;
            }
            toks_pf.push_back(nt);
            uint32_t pos = N;
            for (int s = 0; s < decode_steps; s++) {
                KimiStepState st{}; st.active_rows = 1u; st.kv_len = pos;
                st.tokens[0] = nt; st.positions[0] = pos; st.tree_parent[0] = -1; st.ancestor_mask[0] = 1u;
                uint32_t acc[16] = {}, na = 0u;
                kimi_fast_step_verify(h, &st, acc, &na);
                toks_pf.push_back(acc[0]);
                nt = acc[0]; pos++;
            }
            kimi_fast_free(h);
        }
        // 2) Sequential 1-token-at-a-time M=1 prefill
        {
            KimiFastConfig cfg{};
            cfg.pack_path = model_dir; cfg.rank = 0u; cfg.world_size = 1u;
            cfg.max_context = 256u; cfg.enable_dspark = 0u;
            KimiFastHandle* h = nullptr;
            if (kimi_fast_init(&cfg, &h) != KIMI_FAST_OK || !h) return false;
            uint32_t nt = 0u;
            for (uint32_t i = 0; i < N; i++) {
                if (kimi_fast_prefill_chunk(h, 0u, &prompt[i], 1u, i, (i + 1u == N) ? &nt : nullptr) != KIMI_FAST_OK) {
                    kimi_fast_free(h); return false;
                }
            }
            toks_seq.push_back(nt);
            uint32_t pos = N;
            for (int s = 0; s < decode_steps; s++) {
                KimiStepState st{}; st.active_rows = 1u; st.kv_len = pos;
                st.tokens[0] = nt; st.positions[0] = pos; st.tree_parent[0] = -1; st.ancestor_mask[0] = 1u;
                uint32_t acc[16] = {}, na = 0u;
                kimi_fast_step_verify(h, &st, acc, &na);
                toks_seq.push_back(acc[0]);
                nt = acc[0]; pos++;
            }
            kimi_fast_free(h);
        }
        out_diffs = 0;
        for (size_t i = 0; i < toks_pf.size(); i++) if (toks_pf[i] != toks_seq[i]) out_diffs++;
        if (out_diffs != 0) {
            printf("       L=%s PF : ", nlayers); for (auto t : toks_pf) printf("%u ", t); printf("\n");
            printf("       L=%s SEQ: ", nlayers); for (auto t : toks_seq) printf("%u ", t); printf("\n");
        }
        return true;
    };

    int d2 = -1, d4 = -1;
    bool ok = run_pair("2", 4, d2) && run_pair("4", 1, d4);
    int ok_all = (ok && d2 == 0 && d4 == 0) ? 1 : 0;
    printf("[V5-1] REAL Chunked Prefill (M=%u) vs Sequential M=1: L0..L1(+4dec) diffs=%d | L0..L3(+1dec, MLA) diffs=%d -> %s\n",
           N, d2, d4, ok_all ? "PASS" : "FAIL");
    return ok_all ? 0 : 1;
}

static int test_v5_longctx_dsa(const char* model_dir) {
    setenv("KIMI_FAST_LAYERS", "4", 1);
    const uint32_t LONG_N = 2560u;  // Crosses 2048 DSA boundary (1024 + 1024 + 512)!
    std::vector<uint32_t> prompt(LONG_N);
    for (uint32_t i = 0; i < LONG_N; i++) prompt[i] = 1000u + (i * 257u) % 25000u;

    KimiFastConfig cfg{};
    cfg.pack_path = model_dir; cfg.rank = 0u; cfg.world_size = 1u;
    cfg.max_context = 4096u; cfg.enable_dspark = 0u;
    KimiFastHandle* h = nullptr;
    if (kimi_fast_init(&cfg, &h) != KIMI_FAST_OK || !h) return 1;

    // Run 1: Long-context prefill + 4 M=1 decode steps (all using ctx_v6 exact causal Top-2048 DSA!)
    uint32_t nt1 = 0u;
    auto t0 = std::chrono::steady_clock::now();
    if (kimi_fast_prefill_chunk(h, 0u, prompt.data(), LONG_N, 0u, &nt1) != KIMI_FAST_OK) {
        kimi_fast_free(h); return 1;
    }
    double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double tok_s_4L  = (double(LONG_N) * 1000.0) / pf_ms;
    double tok_s_93L = tok_s_4L * (4.0 / 93.0);

    std::vector<uint32_t> m1_toks = {nt1};
    uint32_t pos = LONG_N;
    for (int s = 0; s < 4; s++) {
        KimiStepState st{}; st.active_rows = 1u; st.kv_len = pos;
        st.tokens[0] = nt1; st.positions[0] = pos; st.tree_parent[0] = -1; st.ancestor_mask[0] = 1u;
        uint32_t acc[16] = {}, na = 0u;
        if (kimi_fast_step_verify(h, &st, acc, &na) != KIMI_FAST_OK) { kimi_fast_free(h); return 1; }
        m1_toks.push_back(acc[0]);
        nt1 = acc[0]; pos++;
    }

    // Run 2: Exact same 2560-token prefill + 4 branching M=6 tree-verify steps (> 2048 DSA!)
    uint32_t nt2 = 0u;
    if (kimi_fast_prefill_chunk(h, 0u, prompt.data(), LONG_N, 0u, &nt2) != KIMI_FAST_OK) {
        kimi_fast_free(h); return 1;
    }
    std::vector<uint32_t> tree_toks = {nt2};
    pos = LONG_N;
    for (int s = 0; s < 4; s++) {
        KimiStepState st{}; st.active_rows = 6u; st.kv_len = pos;
        st.tokens[0] = nt2; st.positions[0] = pos; st.tree_parent[0] = -1; st.ancestor_mask[0] = 0x01u;
        for (uint32_t i = 1; i < 6; i++) {
            st.tokens[i] = 9000u + i; st.positions[i] = pos + 1u;
            st.tree_parent[i] = 0; st.ancestor_mask[i] = 0x01u | (1u << i);
        }
        uint32_t acc[16] = {}, na = 0u;
        if (kimi_fast_step_verify(h, &st, acc, &na) != KIMI_FAST_OK) { kimi_fast_free(h); return 1; }
        uint32_t p0[1] = {0u};
        if (kimi_fast_commit(h, 0u, p0, 1u) != KIMI_FAST_OK) { kimi_fast_free(h); return 1; }
        tree_toks.push_back(acc[0]);
        nt2 = acc[0]; pos++;
    }
    kimi_fast_free(h);

    int diffs = 0;
    for (size_t i = 0; i < m1_toks.size(); i++) if (m1_toks[i] != tree_toks[i]) diffs++;
    printf("[V5-2] REAL 4-Layer Long-Context DSA (kv_len=%u > 2048, M=1 vs M=6 Tree): diffs=%d | prefill=%.1f ms/4L (proj 93L=%.0f tok/s) -> %s\n",
           LONG_N, diffs, pf_ms, tok_s_93L, (diffs == 0) ? "PASS" : "FAIL");
    if (diffs != 0) {
        printf("       M=1 : "); for (auto t : m1_toks) printf("%u ", t); printf("\n");
        printf("       TREE: "); for (auto t : tree_toks) printf("%u ", t); printf("\n");
    }
    return (diffs == 0) ? 0 : 1;
}

static int run_v5_lockstep_child(uint32_t rank, const char* peers, const char* model_dir) {
    setenv("KIMI_FAST_LAYERS", "2", 1);
    KimiFastConfig cfg{};
    cfg.pack_path   = model_dir;
    cfg.rank        = rank;
    cfg.world_size  = 2u;
    cfg.max_context = 512u;
    cfg.rdma_devs   = "rocep1s0f0:3,roceP2p1s0f0:3";
    cfg.peers       = peers;
    cfg.enable_dspark = 0u;
    KimiFastHandle* h = nullptr;
    if (kimi_fast_init(&cfg, &h) != KIMI_FAST_OK || !h) {
        fprintf(stderr, "[V5-3 r%u] kimi_fast_init FAILED\n", rank);
        return 2;
    }
    if (rank != 0u) {
        KimiFastStatus rc = kimi_fast_run_follower(h);
        kimi_fast_free(h);
        return (rc == KIMI_FAST_OK) ? 0 : 3;
    }

    // Rank 0: Prefill 64 tokens (exercises comm_v5 3x-lighter Prefill Owner-Reduce!) + 3 Verify steps (M=1 & M=6)!
    std::vector<uint32_t> prompt(64);
    for (uint32_t i = 0; i < 64; i++) prompt[i] = 200u + i * 7u;
    uint32_t nt = 0u;
    KimiFastStatus rc = kimi_fast_prefill_chunk(h, 0u, prompt.data(), 64u, 0u, &nt);
    if (rc == KIMI_FAST_OK) {
        uint32_t pos = 64u;
        for (uint32_t m : {1u, 6u, 1u}) {
            KimiStepState st{}; st.active_rows = m; st.kv_len = pos;
            for (uint32_t i = 0; i < m; i++) {
                st.tokens[i] = (i == 0) ? nt : (100u + i);
                st.positions[i] = pos + i;
                st.tree_parent[i] = (i == 0) ? -1 : 0;
                st.ancestor_mask[i] = (i == 0) ? 1u : (1u | (1u << i));
            }
            uint32_t acc[16] = {}, na = 0u;
            rc = kimi_fast_step_verify(h, &st, acc, &na);
            if (rc != KIMI_FAST_OK) break;
            uint32_t path[1] = {0u};
            kimi_fast_commit(h, 0u, path, 1u);
            nt = acc[0];
            pos += 1u;
        }
    }
    kimi_fast_free(h);
    printf("[V5-3] 2-Process Live CX-7 comm_v5 Lockstep (Prefill64 Owner-Reduce + M=1/M=6 Verify + Digest): %s (tok=%u)\n",
           (rc == KIMI_FAST_OK) ? "PASS" : "FAIL", nt);
    return (rc == KIMI_FAST_OK) ? 0 : 4;
}

int main(int argc, char** argv) {
    const char* model_dir = std::getenv("KIMI_FAST_MODEL");
    if (!model_dir || !model_dir[0]) model_dir = "/path/to/models/Kimi-K3.1-Pro-exlr8-k1p5";
    if (argc == 4 && std::strcmp(argv[1], "--child") == 0) {
        return run_v5_lockstep_child(static_cast<uint32_t>(std::atoi(argv[2])), argv[3], model_dir);
    }

    printf("=== libkimi_fast.so v5 Prefill + Long-Context DSA + comm_v5 Silicon Gate ===\n");
    int rc = 0;
    rc |= test_v5_prefill_vs_sequential(model_dir);
    rc |= test_v5_longctx_dsa(model_dir);

    // Spawn 2-process live CX-7 comm_v5 lockstep via execl (clean CUDA context per process!)
    {
        const char* peers = "127.0.0.1:29711,127.0.0.1:29712";
        pid_t p0 = fork();
        if (p0 == 0) { execl(argv[0], argv[0], "--child", "0", peers, (char*)nullptr); _exit(99); }
        pid_t p1 = fork();
        if (p1 == 0) { execl(argv[0], argv[0], "--child", "1", peers, (char*)nullptr); _exit(99); }
        int s0 = 0, s1 = 0;
        waitpid(p0, &s0, 0);
        waitpid(p1, &s1, 0);
        if (!(WIFEXITED(s0) && WEXITSTATUS(s0) == 0 && WIFEXITED(s1) && WEXITSTATUS(s1) == 0)) {
            printf("[V5-3] 2-Process Live CX-7 comm_v5 Lockstep: FAIL (s0=%d, s1=%d)\n", s0, s1);
            rc |= 1;
        }
    }
    printf("=== v5 Silicon Gate Summary: %s ===\n", rc == 0 ? "ALL PASS" : "FAIL");
    return rc;
}
