// Six-rank public batch API parity and time to both first tokens.
#include "../src/engine_state.h"
#include "../src/engine_ctrl.h"
#include <array>

namespace {
bool agree(kimi::KimiEngine& e, bool ok) {
    uint8_t mine = ok, all = 0;
    return kimi_comm_v5_ctrl_allreduce_and_bytes(e.comm, &mine, &all, 1) && all;
}

// Yield the ordinary follower loop between phases to inspect each rank's own slabs.
template<class F>
bool commands(KimiFastHandle* h, F run) {
    auto& e = *h->eng;
    bool ok;
    if (e.cfg.rank == 0) {
        ok = run();
        kimi::ctrl::CtrlCmd end{kimi::ctrl::CTRL_SHUTDOWN, 0, 0, 0};
        ok = kimi_comm_v5_bcast_ctrl(e.comm, &end, sizeof(end)) && ok;
    } else {
        ok = kimi_fast_run_follower(h) == KIMI_FAST_OK;
    }
    return agree(e, ok);
}

struct Request {
    std::vector<uint32_t> prompt;
    uint32_t prefix, seed, sid = SCHED_INVALID_SEQ, first = UINT32_MAX;

    Request(uint32_t p, uint32_t rows, uint32_t prefix_seed, uint32_t member)
        : prompt(p + rows), prefix(p), seed(member) {
        uint32_t x = prefix_seed;
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (i == prefix) x = 7117u + member;
            x = x * 1664525u + 1013904223u;
            prompt[i] = 1000u + ((x >> 8) % 40000u);
        }
    }

    bool acquire(KimiFastHandle* h, bool check_hit = true) {
        first = UINT32_MAX;
        uint32_t hit;
        if (kimi_fast_seq_acquire(h, prompt.data(), uint32_t(prompt.size()), seed, 0.f, 1.f, 128,
                                  &sid, &hit) != KIMI_BATCH_OK) return false;
        if (check_hit && hit != prefix) {
            fprintf(stderr, "seed=%u expected prefix=%u got=%u\n", seed, prefix, hit);
            return false;
        }
        return true;
    }
};

bool first_tokens(KimiFastHandle* h, Request* requests, unsigned count) {
    uint32_t ids[2]{};
    for (unsigned i = 0; i < count; ++i) ids[i] = requests[i].sid;
    for (unsigned step = 0; step < 512; ++step) {
        KimiBatchSeqResult r[2]{};
        if (kimi_fast_batch_step(h, ids, count, r) != KIMI_BATCH_OK) return false;
        bool done = true;
        for (unsigned i = 0; i < count; ++i) {
            if (r[i].seq_id != ids[i] || r[i].status != KIMI_BATCH_OK) return false;
            if (requests[i].first == UINT32_MAX && r[i].num_tokens) requests[i].first = r[i].tokens[0];
            done &= requests[i].first != UINT32_MAX;
        }
        if (done) return true;
    }
    return false;
}

bool warm_prefix(KimiFastHandle* h, uint32_t prefix, uint32_t prefix_seed) {
    Request warm(prefix, 1, prefix_seed, 17);
    return commands(h, [&] {
        return warm.acquire(h, false) && first_tokens(h, &warm, 1) &&
               kimi_fast_seq_release(h, warm.sid) == KIMI_BATCH_OK;
    });
}

#if KIMI_PACKED_PREFILL
struct Snapshot {
    std::vector<uint8_t> data;
    uint32_t first = UINT32_MAX, next = UINT32_MAX;
    template<class T>
    bool append(const T* src, size_t count) {
        size_t pos = data.size(), bytes = sizeof(T) * count;
        data.resize(pos + bytes);
        return cudaMemcpy(data.data() + pos, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
};

uint32_t active_sid(const kimi::KimiEngine& e, const Request& req) {
    uint32_t sid = 0;
    while (sid < SCHED_MAX_SEQS && !(e.batch_seqs[sid].active && e.batch_seqs[sid].seed == req.seed)) ++sid;
    return sid;
}

// Give each private tail different initial bytes so a missing KV write cannot
// inherit the previous trial's answer when an acquire recycles a physical page.
bool poison_tail(kimi::KimiEngine& e, const Request& r, int poison) {
    uint32_t sid = active_sid(e, r);
    SchedSeqInfo info{};
    if (sid == SCHED_MAX_SEQS || sched_v7_seq_info(e.sched, sid, &info) != SCHED_OK ||
        info.prefill_done != r.prefix || info.num_kv_pages != r.prefix / SCHED_PAGE_TOKENS + 1) return false;
    std::vector<uint32_t> pages(info.num_kv_pages);
    uint32_t got, local;
    if (sched_v7_get_seq_pages_host(e.sched, sid, pages.data(), info.num_kv_pages, &got) != SCHED_OK ||
        got != info.num_kv_pages) return false;
    if (!sched_page_decode_local(pages.back(), got - 1, e.cfg.rank, e.cfg.world_size, true, &local)) return true;
    if (local >= sched_v7_get_gpu_kv_pages_allocated(e.sched)) return false;
    size_t rows = e.ctx_pools.size() * SCHED_PAGE_TOKENS;
    auto* mla = sched_v7_get_mla_kv_slab(e.sched) + local * rows * CTX_V6_MLA_DIM;
    auto* dsa = sched_v7_get_dsa_kv_slab(e.sched) + local * rows * KIMI_IDX_DIM;
    return cudaMemsetAsync(mla, poison, rows * CTX_V6_MLA_DIM * sizeof(*mla), e.stream_main) == cudaSuccess &&
           cudaMemsetAsync(dsa, poison, rows * KIMI_IDX_DIM * sizeof(*dsa), e.stream_main) == cudaSuccess &&
           cudaStreamSynchronize(e.stream_main) == cudaSuccess;
}

// Read the logical sequence in order through its published indirections. Include
// every committed replica on every rank, and only the owner for a sharded page.
bool snapshot(kimi::KimiEngine& e, const Request& req, Snapshot& out) {
    uint32_t sid = active_sid(e, req);
    if (sid == SCHED_MAX_SEQS) return false;
    const auto& m = e.batch_seqs[sid];
    SchedSeqInfo info{};
    if (sched_v7_seq_info(e.sched, sid, &info) != SCHED_OK || info.state != SCHED_SEQ_DECODE ||
        info.prompt_len != req.prompt.size() || info.committed_pos != info.prompt_len ||
        info.prefill_done != info.prompt_len || info.prefix_cached_tokens != req.prefix ||
        info.generated_tokens != 0 || info.rng_seed != req.seed || info.rng_step ||
        !m.in_decode || m.generated != 1 || m.prefill_pos != info.prefill_done ||
        m.all_tokens.size() != req.prompt.size() + 1 || m.next_input_token != m.all_tokens.back() ||
        !std::equal(req.prompt.begin(), req.prompt.end(), m.all_tokens.begin())) return false;
    out.first = m.next_input_token;
    if (!e.cfg.rank && req.first != out.first) return false;
    uint32_t root;
    if (cudaMemcpy(&root, sched_v7_get_seq_kda_roots_dev(e.sched) + sid, sizeof(root),
                   cudaMemcpyDeviceToHost) != cudaSuccess || root != info.kda_root_slot) return false;
    size_t states = e.kda_states.size() * SCHED_KDA_STATE_FLOATS;
    size_t conv = e.kda_states.size() * SCHED_KDA_CONV_ELEMS;
    if (!out.append(sched_v7_get_kda_state_slab(e.sched) + root * states, states) ||
        !out.append(sched_v7_get_kda_conv_slab(e.sched) + root * conv, conv)) return false;
    uint32_t np = (info.prompt_len + SCHED_PAGE_TOKENS - 1) / SCHED_PAGE_TOKENS, got = 0;
    std::vector<uint32_t> pages(np), gpu(np);
    if (np != info.num_kv_pages || sched_v7_get_seq_pages_host(e.sched, sid, pages.data(), np, &got) != SCHED_OK ||
        got != np || cudaMemcpy(gpu.data(), sched_v7_get_seq_page_table_dev(e.sched, sid), np * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost) != cudaSuccess || gpu != pages) return false;
    for (uint32_t lp = 0; lp < np; ++lp) {
        uint32_t local;
        if (!sched_page_decode_local(pages[lp], lp, e.cfg.rank, e.cfg.world_size, true, &local)) continue;
        if (local >= sched_v7_get_gpu_kv_pages_allocated(e.sched)) return false;
        out.data.push_back(uint8_t(lp));  // At most 128 logical pages per test prompt.
        size_t rows = std::min<uint32_t>(SCHED_PAGE_TOKENS, info.prompt_len - lp * SCHED_PAGE_TOKENS);
        for (size_t l = 0; l < e.ctx_pools.size(); ++l) {
            size_t row = (local * e.ctx_pools.size() + l) * SCHED_PAGE_TOKENS;
            if (!out.append(sched_v7_get_mla_kv_slab(e.sched) + row * CTX_V6_MLA_DIM, rows * CTX_V6_MLA_DIM) ||
                !out.append(sched_v7_get_dsa_kv_slab(e.sched) + row * KIMI_IDX_DIM, rows * KIMI_IDX_DIM))
                return false;
        }
    }
    return true;
}

bool inspect_trial(KimiFastHandle* h, Request* req, unsigned count, Snapshot* reference, uint32_t& replay_layer, bool force) {
    auto& e = *h->eng;
    kimi_prefill_v7::PackedMoeProbe probe{};
    if (force) probe.target_layer = replay_layer;
    probe.request_replay = force && e.cfg.rank == 5;
    e.pf_v7_ws.packed_probe = &probe;
    bool ok = commands(h, [&] {
        for (unsigned i = 0; i < count; ++i) if (!req[i].acquire(h)) return false;
        return true;
    });
    for (unsigned i = 0; ok && i < count; ++i) ok = poison_tail(e, req[i], count == 1 ? 0x55 : 0xaa);
    if (agree(e, ok)) ok = commands(h, [&] { return first_tokens(h, req, count); });
    else ok = false;
    e.pf_v7_ws.packed_probe = nullptr;
    if (!ok) return false;
    if (count == 1) ok = e.flush_c1_mirror_to_sched(e.stream_main) == KIMI_BATCH_OK;
    else if (force) ok = probe.replayed && probe.local_replay == (e.cfg.rank == 5);
    else {
        replay_layer = probe.first_clean_layer;
        ok = replay_layer != UINT32_MAX;
    }
    ok = cudaStreamSynchronize(e.stream_main) == cudaSuccess && ok;
    for (unsigned i = 0; ok && i < count; ++i) {
        Snapshot trial;
        ok = snapshot(e, req[i], count == 1 ? reference[i] : trial);
        if (count == 2) ok &= trial.first == reference[i].first && trial.data == reference[i].data;
    }
    if (!ok) fprintf(stderr, "rank=%u prefix=%u rows=%zu state/replay mismatch (layers=%u local=%d replay=%d)\n",
                     e.cfg.rank, req->prefix, req->prompt.size() - req->prefix, probe.layers,
                     int(probe.local_replay), int(probe.replayed));
    if (!agree(e, ok)) return false;
    return commands(h, [&] {
        uint32_t ids[2] = {req[0].sid, count == 2 ? req[1].sid : 0u};
        KimiBatchSeqResult r[2]{};
        if (kimi_fast_batch_step(h, ids, count, r) != KIMI_BATCH_OK) return false;
        for (unsigned i = 0; i < count; ++i) {
            if (r[i].seq_id != ids[i] || r[i].status != KIMI_BATCH_OK || !r[i].num_tokens) return false;
            if (count == 1) reference[i].next = r[i].tokens[0];
            else if (r[i].tokens[0] != reference[i].next) {
                fprintf(stderr, "next decode seed=%u expected=%u got=%u\n", req[i].seed, reference[i].next, r[i].tokens[0]);
                return false;
            }
        }
        for (unsigned i = 0; i < count; ++i)
            if (kimi_fast_seq_release(h, ids[i]) != KIMI_BATCH_OK) return false;
        return true;
    });
}
#endif

bool shape(KimiFastHandle* h, uint32_t p, uint32_t a, uint32_t q, uint32_t b, bool shared, bool parity) {
    Request req[2] = {{p, a, 41, 1}, {q, b, shared ? 41u : 53u, 2}};
#if KIMI_PACKED_PREFILL
    if (parity) {
        Snapshot reference[2];
        uint32_t replay_layer = UINT32_MAX;
        for (unsigned i = 0; i < 2; ++i) if (!inspect_trial(h, req + i, 1, reference + i, replay_layer, false)) return false;
        return inspect_trial(h, req, 2, reference, replay_layer, false) && inspect_trial(h, req, 2, reference, replay_layer, true);
    }
#else
    (void)parity;
#endif
    // Identical arrival order, cache hits and scheduler entry points in both builds.
    return commands(h, [&] {
        std::array<double, 15> samples{};
        for (int run = -3; run < 15; ++run) {
            auto t = std::chrono::steady_clock::now();
            if (!req[0].acquire(h) || !req[1].acquire(h) || !first_tokens(h, req, 2)) return false;
            if (run >= 0) samples[run] =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            for (auto& r : req) if (kimi_fast_seq_release(h, r.sid) != KIMI_BATCH_OK) return false;
        }
        std::sort(samples.begin(), samples.end());
        printf("packed=%d prefix=%u+%u rows=%u+%u both_first_ms=%.3f\n", KIMI_PACKED_PREFILL, p, q, a, b, samples[7]);
        return true;
    });
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 5 || std::strlen(argv[2]) != 1 || argv[2][0] < '0' || argv[2][0] > '5') {
        fprintf(stderr, "usage: %s MODEL RANK PEERS VERBS\n", argv[0]);
        return 2;
    }
    KimiFastConfig cfg{};
    cfg.pack_path = argv[1];
    cfg.rank = unsigned(argv[2][0] - '0');
    cfg.world_size = 6;
    cfg.peers = argv[3];
    cfg.rdma_devs = argv[4];
    cfg.max_context = 65536;
    KimiFastHandle* h = nullptr;
    if (kimi_fast_init(&cfg, &h) != KIMI_FAST_OK) return 1;
    auto& e = *h->eng;
    bool ok = e.has_ctrl && e.rdma_enabled && e.sharded_kv && e.num_layers >= 4 && e.sched;
#if KIMI_PACKED_PREFILL
    ok = ok && e.packed_prefill_enabled();
#endif
    ok = e.has_ctrl && agree(e, ok) && warm_prefix(h, 31744, 41) && warm_prefix(h, 16384, 53);
    for (int pass = 0; ok && pass <= int(KIMI_PACKED_PREFILL); ++pass) {
        ok = shape(h, 0, 9, 0, 17, false, pass) && shape(h, 31744, 1, 16384, 7, false, pass) &&
             shape(h, 31744, 128, 31744, 192, true, pass);
    }
    if (cfg.rank) ok = (kimi_fast_run_follower(h) == KIMI_FAST_OK) && ok;  // rank zero ends this final loop in free
    kimi_fast_free(h);
    printf("rank=%u %s\n", cfg.rank, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
