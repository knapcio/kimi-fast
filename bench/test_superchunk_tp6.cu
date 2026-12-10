// Six-rank C=1 prefill parity with real routed collectives and published scheduler checkpoints.
#include "../src/engine_state.h"
#include "../sched_v7/sched_internal.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if !KIMI_PREFILL_SUPERCHUNK_CHECK
#error "The TP6 parity test requires KIMI_PREFILL_SUPERCHUNK and KIMI_PREFILL_SUPERCHUNK_CHECK"
#endif

extern "C" bool kimi_test_superchunk_prompt(kimi::KimiEngine*, const uint32_t*, uint32_t, uint32_t, uint32_t,
                                           bool, bool (*)(void*, kimi::KimiEngine*, uint32_t), void*);

namespace {
using Bytes = std::vector<uint8_t>;
constexpr uint32_t slice = kimi_v7::MOE_V7_MAX_M;
constexpr size_t row_bytes = KIMI_ROUTED_HIDDEN * sizeof(float);

bool unanimous(CommV5Handle* comm, bool local) {
    uint8_t in = local, out = 0;
    return kimi_comm_v5_ctrl_allreduce_and_bytes(comm, &in, &out, 1) && out == 1;
}

// Every byte has exactly one owner. AND with the non-owners' 0xff reconstructs
// the reference in absolute prompt order even when the two passes partition rows differently.
bool gather_bytes(CommV5Handle* comm, Bytes& data) {
    for (size_t off = 0; off < data.size();) {
        const size_t n = std::min<size_t>(1u << 20, data.size() - off);
        if (!kimi_comm_v5_ctrl_allreduce_and_bytes(comm, data.data() + off, data.data() + off, n)) return false;
        off += n;
    }
    return true;
}

struct RoutedLayer {
    Bytes reference, owners;
};

struct Comparison {
    uint32_t start, rows, rank;
    bool wide = false, ok = true;
    std::vector<RoutedLayer> layers;
    Bytes scratch, kv, kda, conv;

    static void observe(void* user, uint32_t layer, uint32_t pos, uint32_t pass_rows, bool fused,
                        const float* sums, uint32_t count, cudaStream_t stream) {
        auto& t = *static_cast<Comparison*>(user);
        if (pos < t.start || count == 0) return;
        auto& v = t.layers.at(layer);
        if (pos > t.start + t.rows || count > t.start + t.rows - pos || v.reference.empty() ||
            pass_rows != (t.wide ? t.rows : slice) || fused == t.wide) { t.ok = false; return; }
        const size_t row = pos - t.start;
        const size_t n = count * row_bytes;
        uint8_t* ref = v.reference.data() + row * row_bytes;
        uint8_t* dst = t.wide ? t.scratch.data() : ref;
        if (n > t.scratch.size() || cudaMemcpyAsync(dst, sums, n, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) { t.ok = false; return; }
        if (t.wide && std::memcmp(ref, dst, n) != 0) t.ok = false;
        for (size_t i = row; i < row + count; ++i) {
            if (v.owners[i] != 0xffu) t.ok = false;
            v.owners[i] &= uint8_t(~(1u << t.rank));
        }
    }

    bool finish_routes(CommV5Handle* comm) {
        for (auto& v : layers) {
            if (v.reference.empty()) continue;
            if (!gather_bytes(comm, v.owners)) return false;
            for (auto mask : v.owners) {
                unsigned owners = mask ^ 0xffu;
                ok &= owners && (owners & (owners - 1u)) == 0u;
            }
            if (!wide && !gather_bytes(comm, v.reference)) return false;
            std::fill(v.owners.begin(), v.owners.end(), 0xffu);
        }
        return unanimous(comm, ok);
    }
};

bool read_slot(Bytes& dst, const void* slab, size_t stride, uint32_t slot) {
    if (!slab || !stride) return false;
    const size_t off = dst.size();
    dst.resize(off + stride);
    const auto* src = static_cast<const uint8_t*>(slab) + size_t(slot) * stride;
    return cudaMemcpy(dst.data() + off, src, stride, cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool inspect(void* user, kimi::KimiEngine* eng, uint32_t sid) {
    auto& t = *static_cast<Comparison*>(user);
    auto* sched = eng->sched;
    const auto& seq = sched->seqs.at(sid);
    const uint32_t end = t.start + t.rows;
    if (seq.committed_pos != end || seq.prefix_cached_blocks != end / SCHED_PAGE_TOKENS) return false;
    const auto& plan = sched->physical_plan;
    Bytes kv, state, conv;
    for (uint32_t b = 0; b < end / SCHED_PAGE_TOKENS; ++b) {
        uint32_t lp = 0;
        const auto& node = *sched->prefix_cache.nodes.at(seq.pinned_prefix_nodes.at(b));
        if (node.kv_phys_page != seq.kv_pages.at(b)) return false;
        if (sched_page_decode_local(node.kv_phys_page, b, t.rank, 6, true, &lp)) {
            if (lp >= plan.gpu_kv_pages_allocated ||
                !read_slot(kv, sched_v7_get_mla_kv_slab(sched), plan.local_mla_page_bytes, lp) ||
                !read_slot(kv, sched_v7_get_dsa_kv_slab(sched), plan.local_dsa_page_bytes, lp) ||
                !read_slot(kv, sched_v7_get_kv_page_bounds_slab(sched), plan.local_bounds_page_bytes, lp)) return false;
        }
        const uint32_t pos = (b + 1u) * SCHED_PAGE_TOKENS;
        if (pos >= t.start && (pos - t.start) % slice == 0u) {
            const size_t layers = eng->kda_states.size();
            if (node.kda_ckpt_slot >= sched->cfg.kda_slab_slots ||
                !read_slot(state, sched_v7_get_kda_state_slab(sched), layers * SCHED_KDA_STATE_FLOATS * sizeof(float),
                           node.kda_ckpt_slot) ||
                !read_slot(conv, sched_v7_get_kda_conv_slab(sched), layers * SCHED_KDA_CONV_ELEMS * sizeof(__nv_bfloat16),
                           node.kda_ckpt_slot)) return false;
        }
    }
    if (!t.wide) {
        t.kv.swap(kv);
        t.kda.swap(state);
        t.conv.swap(conv);
        return !t.kv.empty() && !t.kda.empty() && !t.conv.empty();
    }
    std::printf("[tp6 r%u] rows=%u KV=%s KDA=%s conv=%s\n", t.rank, t.rows,
                kv == t.kv ? "PASS" : "FAIL", state == t.kda ? "PASS" : "FAIL", conv == t.conv ? "PASS" : "FAIL");
    return kv == t.kv && state == t.kda && conv == t.conv;
}

bool run_shape(kimi::KimiEngine& e, uint32_t rows) {
    const uint32_t start = rows == 4u * slice ? 4u * slice : slice;
    Comparison t{start, rows, e.cfg.rank};
    t.layers.resize(e.num_layers);
    for (uint32_t l = 0; l < e.num_layers; ++l) {
        if (!e.layers[l].moe_tp6_buf.ptr) continue;
        t.layers[l].reference.assign(rows * row_bytes, 0xffu);
        t.layers[l].owners.assign(rows, 0xffu);
    }
    t.scratch.resize(rows * row_bytes / 6u + row_bytes);
    std::vector<uint32_t> prompt(start + rows + SCHED_PAGE_TOKENS + 1);
    for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000u + ((2654435761u * i) ^ rows) % 50000u;
    for (bool wide : {false, true}) {
        t.wide = wide;
        e.pf_v7_ws.free();
        e.pf_super_enabled = wide;
        const auto& plan = e.sched->physical_plan;
        // A missing store must not inherit the previous arm's correct bytes. Acquire zeros the new root.
        const size_t slot_layers = size_t(e.sched->cfg.kda_slab_slots) * e.kda_states.size();
        const int poison = wide ? 0x55 : 0xaa;
        bool ready = e.ensure_pf_v7_ws() &&
            cudaMemset(sched_v7_get_mla_kv_slab(e.sched), 0, plan.mla_kv_slab_bytes) == cudaSuccess &&
            cudaMemset(sched_v7_get_dsa_kv_slab(e.sched), 0, plan.dsa_kv_slab_bytes) == cudaSuccess &&
            cudaMemset(sched_v7_get_kv_page_bounds_slab(e.sched), 0, plan.bounds_slab_bytes) == cudaSuccess &&
            cudaMemset(sched_v7_get_kda_state_slab(e.sched), poison,
                       slot_layers * SCHED_KDA_STATE_FLOATS * sizeof(float)) == cudaSuccess &&
            cudaMemset(sched_v7_get_kda_conv_slab(e.sched), poison,
                       slot_layers * SCHED_KDA_CONV_ELEMS * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaDeviceSynchronize() == cudaSuccess;
        if (!unanimous(e.comm, ready)) return false;
        e.pf_v7_ws.observe_routed = &Comparison::observe;
        e.pf_v7_ws.routed_observer = &t;
        const bool ran = kimi_test_superchunk_prompt(&e, prompt.data(), uint32_t(prompt.size()), start, rows,
                                                     wide, inspect, &t);
        e.pf_v7_ws.observe_routed = nullptr;
        e.pf_v7_ws.routed_observer = nullptr;
        if (!unanimous(e.comm, ran) || !t.finish_routes(e.comm)) return false;
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 6 || argv[3][0] < '0' || argv[3][0] > '5' || argv[3][1] != '\0') {
        std::fprintf(stderr, "usage: %s MODEL_DIR DSPARK_DIR RANK PEERS VERBS\n", argv[0]);
        return 2;
    }
    setenv("KIMI_FAST_DSPARK", argv[2], 1);
    setenv("KIMI_FAST_LAYERS", "6", 1);
    setenv("KIMI_FAST_KV_POOL_TOKENS", "65536", 1);
    unsetenv("KIMI_FAST_NVME_CACHE_DIR");
    KimiFastConfig cfg{};
    cfg.pack_path = argv[1];
    cfg.rank = uint32_t(argv[3][0] - '0');
    cfg.world_size = 6;
    cfg.peers = argv[4];
    cfg.rdma_devs = argv[5];
    cfg.enable_dspark = 1;
    cfg.max_context = 65536;
    KimiFastHandle* h = nullptr;
    if (kimi_fast_init(&cfg, &h) != KIMI_FAST_OK) return 1;
    auto& e = *h->eng;
    // Keep all five tap gathers active in the six-layer fixture.
    for (uint32_t t = 0; t < 5; ++t) e.dspark.tap_layers[t] = t + 1u;
    bool ok = e.has_ctrl && unanimous(e.comm, e.graphs_captured && e.pf_super_enabled && e.num_layers == 6 && !e.ctx_pools.empty() &&
                                     !e.kda_states.empty() && e.layers[1].moe_tp6_buf.ptr);
    for (auto rows : {2u * slice, 3u * slice, 4u * slice}) {
        if (!ok) break;
        ok = run_shape(e, rows);
        if (cfg.rank == 0) std::printf("[tp6] rows=%u serving_parity=%s\n", rows, ok ? "PASS" : "FAIL");
    }
    if (cfg.rank != 0 && e.has_ctrl) kimi_fast_run_follower(h);
    kimi_fast_free(h);
    return ok ? 0 : 1;
}
