// Test 22 compares a pair with two standalone forwards on the same weights.
#pragma once
#include <array>
#include "../src/kimi_prefill_v7_bridge.h"

namespace {
using PackedArgs = kimi_prefill_v7::PrefillV7RunArgs;
using PackedWorkspace = kimi_prefill_v7::PrefillV7Workspace;

// Position-dependent keys exercise the top-k gather on a nonempty prefix.
__global__ void packed_test_prefix(__nv_bfloat16* dst, uint32_t count, uint32_t seed) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        uint32_t h = (i ^ seed) * 0x9e3779b9u;
        h = (h ^ (h >> 16)) * 0x85ebca6bu;
        dst[i] = __float2bfloat16(float(int(h >> 16) - 32768) / 65536.f);
    }
}

struct PackedTestState {
    PackedArgs args;
    CtxV6LayerPool pools[KIMI_NUM_MLA_LAYERS]{};
    float* recurrent[KIMI_NUM_KDA_LAYERS]{};
    __nv_bfloat16* conv[KIMI_NUM_KDA_LAYERS]{};
    bool dirty[KIMI_NUM_MLA_LAYERS]{};
    uint32_t n_kda{}, n_mla{};
    std::vector<uint32_t> tokens;
    uint32_t start, rows, token{}, banks{};

    PackedTestState(PackedArgs base, uint32_t prefix, uint32_t n, unsigned member)
        : args(base), tokens(n), start(prefix), rows(n) {
        CtxV6PoolConfig cfg{};
        cfg.max_context = (start + rows + 256u) & ~255u;
        cfg.world_size = 1u;
        for (unsigned l = 0; l < args.num_layers; ++l) {
            if (args.layers[l].is_mla) ++n_mla;
            else ++n_kda;
        }
        for (unsigned l = 0; l < n_mla; ++l) {
            CHECK_CUDA(ctx_v6_pool_init(&cfg, &pools[l]) == KIMI_FAST_OK ? cudaSuccess : cudaErrorUnknown);
        }
        for (unsigned l = 0; l < n_kda; ++l) {
            CHECK_CUDA(cudaMalloc(&recurrent[l], PackedArgs::kKdaCkptStateFloats * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&conv[l], PackedArgs::kKdaCkptConvElems * sizeof(__nv_bfloat16)));
        }
        CHECK_CUDA(cudaMalloc(&args.out_final_hidden, size_t(rows) * KIMI_HIDDEN * 2));
        CHECK_CUDA(cudaMalloc(&args.logits_local, size_t(args.vocab_count) * 2));
        args.out_bank_cnt = &banks;
        args.ctx_pools = pools;
        args.dsa_bounds_dirty = dirty;
        args.kda_states = recurrent;
        args.conv_hist = conv;
        for (uint32_t r = 0; r < rows; ++r) tokens[r] = (123u + 7919u * r + 719u * member) % KIMI_VOCAB;
    }

    void reset(unsigned member, unsigned poison) {
        // Distinct finite prefix values in every member, with guarded unused KV rows.
        int seed = start ? int(0x39 + member) : 0;
        for (unsigned l = 0; l < n_kda; ++l) {
            CHECK_CUDA(cudaMemset(recurrent[l], seed, PackedArgs::kKdaCkptStateFloats * 4));
            CHECK_CUDA(cudaMemset(conv[l], seed, PackedArgs::kKdaCkptConvElems * 2));
        }
        for (unsigned l = 0; l < n_mla; ++l) {
            auto& pool = pools[l];
            pool.committed_kv_len = start;
            dirty[l] = false;
            for (int dsa = 0; dsa < 2; ++dsa) {
                auto* p = dsa ? pool.d_dsa_pages : pool.d_mla_pages;
                size_t cols = dsa ? KIMI_IDX_DIM : 576u;
                CHECK_CUDA(cudaMemset(p, seed, size_t(pool.cfg.max_context) * cols * 2));
                if (start) {
                    packed_test_prefix<<<256, 256>>>(p, uint32_t(start * cols), 1289u * member + dsa + 3u * l);
                    CHECK_CUDA(cudaGetLastError());
                }
            }
        }
        CHECK_CUDA(cudaMemset(args.logits_local, poison, size_t(args.vocab_count) * 2));
        CHECK_CUDA(cudaMemset(args.out_final_hidden, poison, size_t(rows) * KIMI_HIDDEN * 2));
        banks = token = UINT32_MAX;
    }

    kimi_prefill_v7::PackedPrefillMember member(PackedWorkspace& ws) {
        return {ws, args, tokens.data(), rows, start, true, &token};
    }
    ~PackedTestState() {
        for (unsigned l = 0; l < n_kda; ++l) { cudaFree(recurrent[l]); cudaFree(conv[l]); }
        cudaFree(args.out_final_hidden);
        cudaFree(args.logits_local);
        for (unsigned l = 0; l < n_mla; ++l) ctx_v6_pool_free(&pools[l]);
    }
};

size_t packed_device_diff(const void* a, const void* b, size_t bytes) {
    auto x = t10_d2h(static_cast<const uint8_t*>(a), bytes);
    auto y = t10_d2h(static_cast<const uint8_t*>(b), bytes);
    return t10_bytes_diff(x.data(), y.data(), bytes);
}

size_t packed_state_diff(const PackedTestState& a, const PackedTestState& b) {
    size_t diff = (a.token != b.token) + (a.banks != b.banks);
    for (unsigned l = 0; l < a.n_kda; ++l) {
        diff += packed_device_diff(a.recurrent[l], b.recurrent[l], PackedArgs::kKdaCkptStateFloats * 4);
        diff += packed_device_diff(a.conv[l], b.conv[l], PackedArgs::kKdaCkptConvElems * 2);
    }
    for (unsigned l = 0; l < a.n_mla; ++l) {
        const auto& x = a.pools[l];
        const auto& y = b.pools[l];
        diff += (x.committed_kv_len != a.rows + a.start) + (y.committed_kv_len != b.rows + b.start);
        diff += !a.dirty[l] || !b.dirty[l];
        diff += packed_device_diff(x.d_mla_pages, y.d_mla_pages, size_t(x.cfg.max_context) * 576u * 2);
        diff += packed_device_diff(x.d_dsa_pages, y.d_dsa_pages, size_t(x.cfg.max_context) * KIMI_IDX_DIM * 2);
    }
    diff += packed_device_diff(a.args.logits_local, b.args.logits_local, size_t(a.args.vocab_count) * 2);
    return diff + packed_device_diff(a.args.out_final_hidden, b.args.out_final_hidden, size_t(a.rows) * KIMI_HIDDEN * 2);
}

bool packed_test_shape(const PackedArgs& base, PackedWorkspace (&ws)[2], uint32_t a, uint32_t b,
                       uint32_t p, uint32_t q) {
    PackedTestState ra(base, p, a, 0), rb(base, q, b, 1), pa(base, p, a, 0), pb(base, q, b, 1);
    double times[2][15]{};
    for (int run = -3; run < 15; ++run) {
        for (int j = 0; j < 2; ++j) {
            unsigned packed = unsigned(run + 3 + j) % 2;
            auto& x = packed ? pa : ra;
            auto& y = packed ? pb : rb;
            x.reset(0, packed ? 0xa5 : 0x5a);
            y.reset(1, packed ? 0xaa : 0x55);
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t = std::chrono::steady_clock::now();
            KimiFastStatus rc;
            if (packed) {
                rc = kimi_prefill_v7::exec_packed_prefill_pair_v7(x.member(ws[0]), y.member(ws[1]));
            } else {
                rc = kimi_prefill_v7::exec_prefill_chunk_v7(ws[0], x.args, x.tokens.data(), a, p, true, true, &x.token);
                if (rc == KIMI_FAST_OK) {
                    rc = kimi_prefill_v7::exec_prefill_chunk_v7(ws[0], y.args, y.tokens.data(), b, q, true, true, &y.token);
                }
            }
            if (rc != KIMI_FAST_OK) {
                fprintf(stderr, "[22] rows=%u+%u trial=%d packed=%u status=%d\n", a, b, run + 4, packed, int(rc));
                return false;
            }
            if (run >= 0) times[packed][run] =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        }
        size_t diff = packed_state_diff(ra, pa) + packed_state_diff(rb, pb);
        if (diff) {
            fprintf(stderr, "[22] rows=%u+%u prefix=%u+%u trial=%d mismatches=%zu\n",
                    a, b, p, q, run + 4, diff);
            return false;
        }
    }
    for (auto& sample : times) std::sort(sample, sample + 15);
    printf("[22] layers=%u rows=%u+%u prefix=%u+%u serial_ms=%.3f packed_ms=%.3f mismatches=0\n",
           base.num_layers, a, b, p, q, times[0][7], times[1][7]);
    return true;
}

bool packed_test_replay(PackedWorkspace& ws, const kimi::LoadedLayer& layer, cudaStream_t stream) {
    constexpr uint32_t a = 17, b = 63, n = a + b;
    const size_t width = KIMI_ROUTED_HIDDEN;
    const auto* blobs = static_cast<const uint8_t*>(layer.moe_tp6_buf.ptr);
    std::vector<__nv_bfloat16> lat(n * width);
    std::vector<uint32_t> ids(n * KIMI_TOP_K);
    std::vector<float> gates(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (i * 13u) % KIMI_EXPERTS;
    CHECK_CUDA(cudaMemcpy(ws.topk_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    bool ok = true;
    for (int mode = 0; mode < 3; ++mode) {
        fill_rand_bf16(lat, 10201u, 0.25f);
        std::fill(gates.begin(), gates.end(), 0.1f);
        if (mode == 1) std::fill_n(lat.begin() + (a - 1) * width, width, __float2bfloat16(1e-5f));
        // The post-WHT guard checks the weighted contribution. An infinite gate
        // makes it nonfinite even for a zero activation, independent of the weights.
        if (mode == 2) std::fill_n(gates.begin() + (a + 3) * KIMI_TOP_K, KIMI_TOP_K, INFINITY);
        CHECK_CUDA(cudaMemcpy(ws.down_lat, lat.data(), lat.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.topk_gates, gates.data(), gates.size() * 4, cudaMemcpyHostToDevice));
        for (uint32_t r : {0u, a}) {
            if (!kimi_v7::launch_moe_prefill_v7(ws.down_lat + r * width, ws.topk_ids + r * KIMI_TOP_K,
                    ws.topk_gates + r * KIMI_TOP_K, blobs, ws.moe_f32 + r * width, r ? b : a, ws.moe_sc,
                    stream, ws.ms_in_f32, ws.cfg.max_chunk_m, nullptr, 1, 1, nullptr, layer.moe_layout)) return false;
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto reference = t10_d2h(ws.moe_f32, n * width);
        const auto* bytes = reinterpret_cast<const uint8_t*>(reference.data());
        std::vector<uint8_t> poison(reference.size() * sizeof(float));
        std::transform(bytes, bytes + poison.size(), poison.begin(), [](uint8_t v) { return uint8_t(~v); });
        CHECK_CUDA(cudaMemcpy(ws.moe_f32, poison.data(), poison.size(), cudaMemcpyHostToDevice));
        bool replay = false;
        if (kimi_prefill_v7::exec_packed_moe_pair_v7(ws, layer, a, b, stream, nullptr, &replay) != KIMI_FAST_OK)
            return false;
        auto pair = t10_d2h(ws.moe_f32, n * width);
        size_t diff = t10_bytes_diff(reference.data(), pair.data(), pair.size() * 4);
        printf("[22] layout=%s fallback=%d replay=%d differing_bytes=%zu\n",
               layer.moe_layout == kimi::MoeLayout::Full ? "full" : "compact", mode, int(replay), diff);
        ok &= replay == (mode != 0) && !diff;
    }
    return ok;
}

bool packed_compact_replay(PackedWorkspace& ws, const kimi::LoadedLayer& layer, cudaStream_t stream) {
    kimi::LoadedLayer compact{};
    compact.layer_idx = layer.layer_idx;
    compact.moe_layout = kimi::MoeLayout::Compact;
    if (!compact.moe_tp6_buf.alloc(kimi::moe_cs::kCompactLayerBytes)) return false;
    std::string err;
    bool ok = kimi::moe_cs::compact_layer(static_cast<const uint8_t*>(layer.moe_tp6_buf.ptr),
        static_cast<uint8_t*>(compact.moe_tp6_buf.ptr), &err, nullptr, 4u);
    if (!ok) fprintf(stderr, "[22] compact conversion failed: %s\n", err.c_str());
    else ok = packed_test_replay(ws, compact, stream);
    compact.moe_tp6_buf.free();
    return ok;
}

bool test_packed_prefill(const std::string& model_dir, bool full_model) {
    kimi::Exlr8Loader loader(model_dir, 0, 1);
    std::vector<kimi::LoadedLayer> layers(full_model ? KIMI_NUM_LAYERS : 4u);
    for (unsigned l = 0; l < layers.size(); ++l) if (!loader.load_layer(l, layers[l], true)) return false;
    kimi::HostNumaBuf embed{}, lm{};
    PackedArgs args{};
    uint8_t *w = nullptr, *sc = nullptr;
    __nv_bfloat16 *norm = nullptr, *rn = nullptr, *rp = nullptr;
    if (!loader.load_vocab(embed, lm, &w, &sc, &norm, &rn, &rp)) return false;
    args.layers = layers.data();
    args.num_layers = uint32_t(layers.size());
    args.embed_table = static_cast<const __nv_bfloat16*>(embed.ptr);
    args.w_lm_head = w;
    args.s_lm_head = sc;
    args.final_norm = norm;
    args.out_res_norm = rn;
    args.out_res_proj = rp;
    args.vocab_count = 27312u;
    CHECK_CUDA(cudaStreamCreate(&args.stream_main));
    CHECK_CUDA(cudaStreamCreate(&args.stream_side));
    CHECK_CUDA(cudaEventCreate(&args.ev_split));
    CHECK_CUDA(cudaEventCreate(&args.ev_join));
    PackedWorkspace ws[2]{};
    kimi_prefill_v7::PrefillV7Config cfg{};
    cfg.max_chunk_m = 512;
    cfg.max_kv_len = 32768;
    // The six-rank bulk pass is admitted only when each local shard scores
    // exhaustively. Use exhaustive DSA on the larger contiguous test pool too.
    cfg.enable_dsa_pruning = false;
    if (!ws[0].alloc(cfg) || !ws[1].alloc(cfg)) {
        fprintf(stderr, "[22] paired workspace allocation failed\n");
        return false;
    }
    bool ok = packed_test_replay(ws[0], layers[1], args.stream_main);
    ok &= packed_compact_replay(ws[0], layers[1], args.stream_main);
    for (auto shape : {std::array<uint32_t, 4>{9, 17, 0, 0}, {127, 128, 0, 0}, {128, 192, 0, 0},
                       {255, 255, 0, 0}, {1, 7, 31744, 16384}, {31, 63, 31744, 0},
                       {128, 192, 31744, 32512}, {256, 256, 31744, 1921}}) {
        ok &= packed_test_shape(args, ws, shape[0], shape[1], shape[2], shape[3]);
    }
    for (auto& wspace : ws) wspace.free();
    CHECK_CUDA(cudaEventDestroy(args.ev_split));
    CHECK_CUDA(cudaEventDestroy(args.ev_join));
    CHECK_CUDA(cudaStreamDestroy(args.stream_side));
    CHECK_CUDA(cudaStreamDestroy(args.stream_main));
    for (auto& layer : layers) {
        layer.dense_buf.free();
        layer.moe_tp6_buf.free();
        layer.shared_k2_buf.free();
    }
    embed.free();
    lm.free();
    return ok;
}
}  // namespace
