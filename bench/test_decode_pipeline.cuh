// Six simulated ranks share one GPU. Each rank has private collective state,
// partials and outputs, and the same projection input as its five peers.
struct PipelineMesh {
    CommV5SimMesh* mesh{};
    DecodePipeline pipe[6]{};
    CommV5DevMem mem[6]{};
    cudaStream_t st[6]{};
    PipelineMesh() {
        if (kimi_comm_v5_sim_create(6, 256u * 1024u, 0, 22528, &mesh) != COMM_V5_OK) std::exit(2);
        for (int r = 0; r < 6; ++r) {
            mem[r] = kimi_comm_v5_sim_dev_mem(mesh, r);
            mem[r].max_wait_ctas = 1u;
            CK(cudaStreamCreateWithFlags(st + r, cudaStreamNonBlocking));
        }
        // Initialize wire streams after all six main streams so st[0..5] never alias
        // even when CUDA_DEVICE_MAX_CONNECTIONS is left at the default of 8.
        for (int r = 0; r < 6; ++r) {
            if (!pipe[r].init()) std::exit(2);
        }
    }
    template<class Run, class Compare>
    bool measure(bool capture, Run run, Compare compare, double (&us)[2]) {
        cudaGraphExec_t exec[2][6]{};
        CK(cudaDeviceSynchronize());
        if (capture) {
            for (int mode = 0; mode < 2; ++mode) for (int r = 0; r < 6; ++r) {
                cudaGraph_t graph{};
                CK(cudaStreamBeginCapture(st[r], cudaStreamCaptureModeThreadLocal));
                run(mode, r);
                CK(cudaStreamEndCapture(st[r], &graph));
                CK(cudaGraphInstantiate(&exec[mode][r], graph, cudaGraphInstantiateFlagUseNodePriority));
                CK(cudaGraphDestroy(graph));
            }
        }
        auto replay = [&](int mode) {
            auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < 6; ++r) {
                if (capture) CK(cudaGraphLaunch(exec[mode][r], st[r]));
                else run(mode, r);
            }
            CK(cudaDeviceSynchronize());
            auto elapsed = std::chrono::steady_clock::now() - start;
            for (int r = 0; r < 6; ++r) {
                auto status = kimi_comm_v5_sim_get_error(mesh, r);
                if (status != COMM_V5_OK) {
                    std::fprintf(stderr, "rank %d simulated collective error %d (mode=%d capture=%d)\n",
                                 r, int(status), mode, int(capture));
                    std::exit(2);
                }
            }
            return std::chrono::duration<double, std::micro>(elapsed).count();
        };
        replay(0);
        replay(1);
        auto check = [&] {
            bool ok = compare();
#if KIMI_MOE_DOWN_PIPELINED_CHECK
            for (int r = 0; r < 6; ++r) {
                unsigned long long totals[3];
                CK(cudaMemcpy(totals, pipe[r].counts, sizeof(totals), cudaMemcpyDeviceToHost));
                if (totals[0] || totals[1] || totals[2]) {
                    std::fprintf(stderr, "rank %d CHECK mismatches: down=%llu mla=%llu routed=%llu\n",
                                 r, totals[0], totals[1], totals[2]);
                    ++g_fail;
                    ok = false;
                }
            }
#endif
            return ok;
        };
        bool ok = check();
        for (int mode = 0; mode < 2; ++mode) {
            double samples[15];
            // The first correctness replay was warm-up one.
            for (int i = -2; i < 15; ++i) {
                const double elapsed = replay(mode);
                if (i >= 0) samples[i] = elapsed;
            }
            std::sort(samples, samples + 15);
            us[mode] = samples[7];
            if (capture) for (auto graph : exec[mode]) CK(cudaGraphExecDestroy(graph));
        }
        return check() && ok;
    }
    ~PipelineMesh() {
        for (int r = 0; r < 6; ++r) {
            pipe[r].free();
            CK(cudaStreamDestroy(st[r]));
        }
        kimi_comm_v5_sim_destroy(mesh);
    }
};

struct DownVariant {
    static constexpr uint32_t W = KIMI_ROUTED_HIDDEN, M = KIMI_MOE_WIDE_ROWS, K = KIMI_TOP_K;
    ActiveExpertGroup* groups = dalloc<ActiveExpertGroup>(M * K);
    uint32_t* ng = dalloc<uint32_t>(1);
    uint32_t* btab = dalloc<uint32_t>(M * K * 2048u);
    float* partials = dalloc<float>(M * K * W);
    float* accum = dalloc<float>(M * W);
    float* ar = dalloc<float>(M * W);
    uint8_t* result = dalloc<uint8_t>(M * (W + W/32));
    uint8_t* consumed = dalloc<uint8_t>(M * (W + W/32));
    uint32_t* bt = dalloc<uint32_t>(8u * 512u);
    float* part = dalloc<float>(114688u);
    float* shared = dalloc<float>(16u * KIMI_HIDDEN);
    float* owner = dalloc<float>(16u * 1216u);
    float* shared_consumed = dalloc<float>(16u * 1216u);
    ~DownVariant() {
        for (void* p : std::initializer_list<void*>{groups, ng, btab, partials, accum, ar, result, consumed,
                                                    bt, part, shared, owner, shared_consumed}) cudaFree(p);
    }
    void poison(uint32_t m, int mode) {
        CK(cudaMemset(result, 0xab, m * (W + W/32)));
        CK(cudaMemset(partials, 0x5d, size_t(m) * K * W * sizeof(float)));
        CK(cudaMemset(accum, mode ? 0xf1 : 0x31, m * W * sizeof(float)));
        CK(cudaMemset(ar, mode ? 0xf2 : 0x32, m * W * sizeof(float)));
        CK(cudaMemset(btab, mode ? 0x37 : 0x25, size_t(m) * K * 2048u * sizeof(uint32_t)));
        CK(cudaMemset(shared, mode ? 0xf1 : 0x31, 16u * KIMI_HIDDEN * sizeof(float)));
        CK(cudaMemset(owner, mode ? 0xf1 : 0x31, 16u * 1216u * sizeof(float)));
    }
};

struct SharedWeights {
    static constexpr uint32_t codes = 8u * 56u * 4096u;
    uint8_t* w = dalloc<uint8_t>(3u * codes);
    __half* scales = dalloc<__half>(24576u);
    __nv_bfloat16* x = dalloc<__nv_bfloat16>(16u * KIMI_HIDDEN);
    SharedWeights() {
        std::vector<uint8_t> bytes(3u * codes);
        for (auto& b : bytes) b = static_cast<uint8_t>(rng());
        upload(w, bytes);
        upload(scales, rand_half(24576u, 0.25f, 1.0f));
        upload(x, rand_bf16(16u * KIMI_HIDDEN));
    }
    ~SharedWeights() { cudaFree(w); cudaFree(scales); cudaFree(x); }
};

struct DownRank {
    DownVariant variant[2];
    float* gates = dalloc<float>(KIMI_MOE_WIDE_MAX_GROUPS);
    cudaStream_t side{};
    cudaEvent_t split{}, join{};
    DownRank() {
        int low, high;
        CK(cudaDeviceGetStreamPriorityRange(&low, &high));
        CK(cudaStreamCreateWithPriority(&side, cudaStreamNonBlocking, high));
        CK(cudaEventCreateWithFlags(&split, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    }
    ~DownRank() {
        cudaStreamDestroy(side); cudaEventDestroy(split); cudaEventDestroy(join);
        cudaFree(gates);
    }
    void fork_shared(const SharedWeights& weights, const CommV5DevMem& mem, cudaStream_t main,
                     const KimiStepState* state, uint32_t m, DownVariant& v) {
        CK(cudaEventRecord(split, main));
        CK(cudaStreamWaitEvent(side, split, 0));
        launch_shared_k2_mlp(weights.x, weights.w, weights.w + weights.codes, weights.w + 2u * weights.codes,
                             weights.scales, v.bt, v.shared, state, m, side, v.part);
        kimi_comm_v5_shared_col_reduce_f32(&mem, v.shared, v.owner, m, COMM_V5_SLOT_AUX, side);
        CK(cudaEventRecord(join, side));
    }
};

// The compact sign tail follows all 896 expert records, including the unused ones.
uint8_t* compact_test_blobs(const MoeRig& rig, const std::vector<uint32_t>& mask) {
    auto* blob = dalloc<uint8_t>(moe_cs::kCompactLayerBytes);
    for (uint32_t e = 0; e < kPool; ++e) {
        const auto* src = rig.blobs + size_t(e) * moe_cs::kFullStride;
        auto* dst = blob + size_t(e) * moe_cs::kCompactStride;
        CK(cudaMemcpy(dst, src, moe_cs::kScalesOff, cudaMemcpyDeviceToDevice));
        upload(reinterpret_cast<__half*>(dst + moe_cs::kScalesOff),
               rand_half(moe_cs::kCompactScalesBytes / sizeof(__half), 0.125f, 0.5f));
    }
    upload(reinterpret_cast<uint32_t*>(blob + moe_cs::kSignTailOff) + moe_cs::kMaskWords, mask);
    return blob;
}

void reference_down(const DownInputs& d, DownVariant& v, const CommV5DevMem& mem, const KimiStepState* ds,
                    uint32_t m, bool fused, const __nv_bfloat16* norm, cudaStream_t st) {
    constexpr uint32_t W = KIMI_ROUTED_HIDDEN, K = KIMI_TOP_K;
    auto* sc = v.result + m * W;
    launch_moe_tp6_k1p5_down_quadob(d.btab, d.blobs, d.groups, d.ng, m*K, v.accum, st, d.partials,
                                    ds, m, d.ids, fused, d.wht, d.layout);
    if (fused) {
        const uint32_t step = m > COMM_V5_MS_ROUTED_SLOT_ROWS ? (m+1u)/2u : m;
        for (uint32_t off = 0; off < m; off += step)
            kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(&mem, d.partials + off*K*W,
                d.ids + off*K, moe_dec_postwht_mask(d.wht), norm, v.result + off*W, sc + off*(W/32u),
                std::min(step, m-off), ds ? &ds->active_rows : nullptr, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0, st);
    } else {
        kimi_comm_v5_ar_f32_plain_fused(&mem, v.accum, v.ar, m*W, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0, st);
        launch_routed_norm_quant(v.ar, norm, v.result, sc, ds, m, st);
    }
}

void test_down_pipeline(PipelineMesh& mesh, bool eager_wide = false) {
    constexpr uint32_t W = KIMI_ROUTED_HIDDEN, K = KIMI_TOP_K;
    MoeRig rig;
    std::vector<uint32_t> mask(W/32u);
    for (uint32_t i = 0; i < mask.size(); ++i)
        mask[i] = (0x5a34df90u + i * 0x9e3779b9u) & (i % 4u ? ~0u : ~1u);
    auto* compact = compact_test_blobs(rig, mask);
    SharedWeights shared;
    DownRank ranks[6];
    auto* norm = dalloc<__nv_bfloat16>(W);
    upload(norm, rand_bf16(W));
    auto* state = dalloc<KimiStepState>(1);
    MoeDecodeWht factored{};
    auto* mags = dalloc<__half>(kPool * MOE_DEC_MAG_STRIDE);
    upload(mags, rand_half(kPool * MOE_DEC_MAG_STRIDE, 0.125f, 0.5f));
    auto* signs = dalloc<uint32_t>(W / 32);
    upload(signs, mask);
    factored.mags = mags;
    factored.sign_out_mask = signs;

    for (uint32_t m = 1; m <= KIMI_MOE_WIDE_ROWS; ++m) {
        const uint32_t active = m == 8 ? 3 : m == 16 ? 13 : m;
        CK(cudaMemcpy(&state->active_rows, &active, sizeof(active), cudaMemcpyHostToDevice));
        std::vector<uint32_t> ids;
        std::vector<float> gates;
        make_picks(active, kPool, {}, ids, gates);
        ids[2] = 0xffffffffu;
        upload(rig.d_ids, ids);
        for (auto& rank : ranks) {
            for (auto& g : gates) g *= -0.75f;
            upload(rank.gates, gates);
        }
        const KimiStepState* ds = m <= 16 ? state : nullptr;
        for (MoeLayout layout : {MoeLayout::Full, MoeLayout::Compact}) {
            if (m > 1 && (layout == MoeLayout::Compact) != bool(m % 2u)) continue;
            const auto* blob = layout == MoeLayout::Compact ? compact : rig.blobs;
            for (bool post : {false, true}) {
                if (m > 1 && post != (ds && m % 4u != 2u)) continue;
                const auto* wht = post ? &factored : nullptr;
                for (bool fused : {false, true}) {
                    if (!fused && !ds) continue;
                    const size_t bytes = m * (W + W/32u);
                    for (auto& rank : ranks) for (int mode = 0; mode < 2; ++mode)
                        rank.variant[mode].poison(m, mode);
                    auto run = [&](int mode, int r) {
                        auto& rank = ranks[r];
                        auto& v = rank.variant[mode];
                        auto st = mesh.st[r];
                        if (ds) {
                            rank.fork_shared(shared, mesh.mem[r], st, ds, m, v);
                            launch_moe_group_dispatch(rig.d_ids, rank.gates, v.groups, v.ng, ds, m, st, wht, rig.x);
                        } else {
                            launch_moe_group_dispatch_wide(rig.d_ids, rank.gates, v.groups, v.ng, m, st);
                        }
                        // KIMI_MOE_DOWN_Q1417 builds: FC1 clears the slab's Q14.17 accumulators, as in serving.
                        launch_moe_tp6_k1p5_fc1_fused(rig.x, blob, v.groups, v.ng, m*K, v.btab, st, wht, layout,
                                                      v.partials, m);
                        DownInputs d{v.btab, blob, v.groups, v.ng, m*K, v.partials, rig.d_ids, wht, layout};
                        if (mode == 0) reference_down(d, v, mesh.mem[r], ds, m, fused, norm, st);
                        else if (!mesh.pipe[r].down(d, mesh.mem[r], ds, m, norm, v.result, v.result + m*W,
                                                    v.accum, v.ar, fused, nullptr, 0, st)) std::exit(2);
                        CK(cudaMemcpyAsync(v.consumed, v.result, bytes, cudaMemcpyDeviceToDevice, st));
                        if (ds) {
                            CK(cudaStreamWaitEvent(st, rank.join, 0));
                            CK(cudaMemcpyAsync(v.shared_consumed, v.owner, active * (r < 2 ? 1216u : 1184u) * sizeof(float),
                                               cudaMemcpyDeviceToDevice, st));
                        }
                    };
                    auto compare = [&] {
                        bool ok = true;
                        for (int r = 0; r < 6; ++r) {
                            const auto& a = ranks[r].variant[0];
                            const auto& b = ranks[r].variant[1];
                            ok = same(a.consumed, b.consumed, bytes, "Down q/sc", m) && ok;
                            ok = same(a.partials, b.partials, size_t(m)*K*W*sizeof(float), "Down partials", m) && ok;
                            if (!fused) ok = same(a.ar, b.ar, size_t(active)*W*sizeof(float), "Down AR", m) && ok;
                            if (ds) ok = same(a.shared_consumed, b.shared_consumed, active * (r < 2 ? 1216u : 1184u) *
                                              sizeof(float), "shared owner", m) && ok;
                        }
                        return ok;
                    };
                    double us[2];
                    // Replay via captured graphs by default on 1-GPU SimMesh (eager multi-stream launches across
                    // 12 streams false-serialize under CUDA_DEVICE_MAX_CONNECTIONS=8); pass --pipeline-eager with
                    // CUDA_DEVICE_MAX_CONNECTIONS=32 to time eager M=17..64 launches directly.
                    const bool use_capture = (ds != nullptr) || !eager_wide;
                    bool ok = mesh.measure(use_capture, run, compare, us);
                    std::printf("down M=%u active=%u compact=%d postwht=%d fused=%d eager=%d old_us=%.1f pipe_us=%.1f %s\n",
                                m, active, int(layout == MoeLayout::Compact), int(post), int(fused),
                                int(!use_capture), us[0], us[1], ok ? "PASS" : "FAIL");
                    if (use_capture && !ds && m == 17u && g_env_max_connections >= 16u && g_env_max_connections <= 32u) {
                        for (auto& rank : ranks) for (int mode = 0; mode < 2; ++mode)
                            rank.variant[mode].poison(m, mode);
                        double eager_us[2];
                        const bool eager_ok = mesh.measure(false, run, compare, eager_us);
                        std::printf("down M=%u active=%u compact=%d postwht=%d fused=%d eager=1 old_us=%.1f pipe_us=%.1f %s\n",
                                    m, active, int(layout == MoeLayout::Compact), int(post), int(fused),
                                    eager_us[0], eager_us[1], eager_ok ? "PASS" : "FAIL");
                    }
                }
            }
        }
    }
    cudaFree(compact); cudaFree(mags); cudaFree(signs); cudaFree(state); cudaFree(norm);
}

void test_mla_pipeline(PipelineMesh& mesh, bool v7, bool z2b, bool eager_wide = false) {
    constexpr uint32_t N[] = {1536, 576, 2048, 128, 32};
    constexpr uint32_t M = KIMI_MOE_WIDE_ROWS, K = KIMI_HIDDEN;
    Fp8Seg raw[5]{}, seg[5]{};
    uint8_t* blobs[4]{};
    if (z2b && !z2b_claim(blobs)) std::exit(2);
    uint32_t width = 0;
    for (int i = 0; i < 5; ++i) {
        width += N[i];
        auto* w = dalloc<uint8_t>(N[i]*K);
        auto* s = dalloc<uint8_t>(N[i]*(K/32u));
        auto hw = rand_e4m3(N[i] * K);
        auto hs = rand_ue8m0(N[i] * (K / 32u));
        upload(w, hw);
        upload(s, hs);
        raw[i] = {w, s, nullptr, N[i]};
        if (z2b && i < 4) {
            std::vector<uint8_t> encoded;
            if (!kimi_z2b::z2b_encode(hw.data(), hs.data(), N[i], K, 1u, encoded, nullptr)) std::exit(2);
            kimi_z2b::Z2bHeader header{};
            std::memcpy(&header, encoded.data(), sizeof(header));
            blobs[i] = dalloc<uint8_t>(encoded.size());
            upload(blobs[i], encoded);
            auto view = kimi_z2b::z2b_view_from_blob(blobs[i], header);
            w = dalloc<uint8_t>(N[i] * K);
            s = dalloc<uint8_t>(N[i] * (K/32u));
            if (!z2b_register(blobs, w, s, view)) std::exit(2);
            CK(cudaMemset(w, 0x7f, N[i] * K));
            CK(cudaMemset(s, 0xff, N[i] * (K/32u)));
        }
        seg[i] = {w, s, nullptr, N[i]};
    }
    auto* x = dalloc<uint8_t>(M*K);
    auto* xs = dalloc<uint8_t>(M*(K/32));
    upload(x, rand_e4m3(M*K)); upload(xs, rand_ue8m0(M*(K/32)));
    auto* raw_output = z2b ? dalloc<__nv_bfloat16>(M*width) : nullptr;
    __nv_bfloat16* out[2][6]{};
    for (auto& variant : out) for (auto& p : variant) p = dalloc<__nv_bfloat16>(M*width);
    auto* state = dalloc<KimiStepState>(1);
    for (uint32_t m = 1; m <= KIMI_MOE_WIDE_ROWS; ++m) {
        uint32_t active = m == 16u ? 7u : m;
        CK(cudaMemcpy(&state->active_rows, &active, 4, cudaMemcpyHostToDevice));
        const auto* ds = m <= 16 ? state : nullptr;
        for (auto& variant : out) for (auto* p : variant) CK(cudaMemset(p, 0xbc, m*width*2u));
        auto set_outputs = [&](Fp8Seg (&desc)[5], __nv_bfloat16* dst) {
            for (auto& s : desc) { s.out = dst; dst += m*s.N; }
        };
        if (z2b) {
            CK(cudaMemset(raw_output, 0xbc, m*width*2u));
            set_outputs(raw, raw_output);
            if (!launch_mxfp8_gemv_multi(x, xs, raw, 5u, K, ds, m, nullptr, nullptr, false)) std::exit(2);
        }
        auto run = [&](int mode, int r) {
            set_outputs(seg, out[mode][r]);
            bool ok = mode ? mesh.pipe[r].mla(mesh.mem[r], x, xs, seg, 5u, ds, m, mesh.st[r], v7) :
                launch_mxfp8_gemv_multi(x, xs, seg, 5u, K, ds, m, nullptr, mesh.st[r], v7);
            if (!ok) std::exit(2);
        };
        auto compare = [&] {
            bool ok = true;
            for (int r = 0; r < 6; ++r) {
                ok = same(out[0][r], out[1][r], m*width*2u, "MLA segments", m) && ok;
                if (z2b) ok = same(raw_output, out[1][r], m*width*2u, "raw vs Z2B shard", m) && ok;
            }
            return ok;
        };
        double us[2];
        const bool use_capture = (ds != nullptr) || !eager_wide;
        bool ok = mesh.measure(use_capture, run, compare, us);
        std::printf("mla v7=%d z2b=%d M=%u active=%u eager=%d old_us=%.1f shard_us=%.1f %s\n",
                    int(v7), int(z2b), m, active, int(!use_capture), us[0], us[1], ok ? "PASS" : "FAIL");
        if (use_capture && !ds && m == 17u && g_env_max_connections >= 16u && g_env_max_connections <= 32u) {
            for (auto& variant : out) for (auto* p : variant) CK(cudaMemset(p, 0xbc, m*width*2u));
            double eager_us[2];
            const bool eager_ok = mesh.measure(false, run, compare, eager_us);
            std::printf("mla v7=%d z2b=%d M=%u active=%u eager=1 old_us=%.1f shard_us=%.1f %s\n",
                        int(v7), int(z2b), m, active, eager_us[0], eager_us[1], eager_ok ? "PASS" : "FAIL");
        }
    }
    if (z2b) {
        CK(cudaFree(raw_output));
        z2b_unregister_all(blobs);
        for (int i = 0; i < 4; ++i) {
            CK(cudaFree(blobs[i]));
            CK(cudaFree(const_cast<uint8_t*>(seg[i].w)));
            CK(cudaFree(const_cast<uint8_t*>(seg[i].s)));
        }
    }
    for (auto& s : raw) { cudaFree(const_cast<uint8_t*>(s.w)); cudaFree(const_cast<uint8_t*>(s.s)); }
    for (auto& variant : out) for (auto* p : variant) cudaFree(p);
    cudaFree(x); cudaFree(xs); cudaFree(state);
}
