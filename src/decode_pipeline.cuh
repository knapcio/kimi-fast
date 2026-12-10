// Decode streams, fixed scratch, and the MLA input all-gather.
#pragma once
#include "kimi_ptx.cuh"  // MOE_DEC_Q_* layout of the Q14.17 Down accumulators (KIMI_MOE_DOWN_Q1417)
namespace kimi {
bool DecodePipeline::init() {
    return cudaStreamCreateWithFlags(&wire, cudaStreamNonBlocking) == cudaSuccess &&
           cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) == cudaSuccess &&
           cudaEventCreateWithFlags(&done, cudaEventDisableTiming) == cudaSuccess &&
           cudaMalloc(&pieces, sizeof(DownPiece) * 2u) == cudaSuccess &&
           cudaMalloc(&local, packet_bytes) == cudaSuccess &&
           cudaMemset(local, 0, packet_bytes) == cudaSuccess &&
           cudaMalloc(&gathered, 6u * packet_bytes) == cudaSuccess
#if KIMI_MOE_DOWN_PIPELINED_CHECK
           && cudaMalloc(&reference_workspace, workspace_bytes) == cudaSuccess
           && cudaMalloc(&reference, partial_bytes) == cudaSuccess
           && cudaMalloc(&reference_q, quant_bytes) == cudaSuccess
           && cudaMalloc(&counts, 3u * sizeof(*counts)) == cudaSuccess
           && cudaMemset(counts, 0, 3u * sizeof(*counts)) == cudaSuccess
#endif
           && cudaDeviceSynchronize() == cudaSuccess;
}
void DecodePipeline::free() {
    if (wire) cudaStreamSynchronize(wire);
    if (wire) cudaStreamDestroy(wire);
    if (ready) cudaEventDestroy(ready);
    if (done) cudaEventDestroy(done);
    if (pieces) cudaFree(pieces);
    if (local) cudaFree(local);
    if (gathered) cudaFree(gathered);
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    if (reference_workspace) cudaFree(reference_workspace);
    if (reference) cudaFree(reference);
    if (reference_q) cudaFree(reference_q);
    if (counts) cudaFree(counts);
#endif
}

#if KIMI_MOE_DOWN_PIPELINED_CHECK
#if !KIMI_MOE_DOWN_Q1417
static __global__ void compare_down_slots(const uint32_t* got, const uint32_t* ref, const uint32_t* ids,
                                          const KimiStepState* state, unsigned long long* counts) {
    const uint32_t row = blockIdx.x / KIMI_TOP_K;
    if ((state && row >= state->active_rows) || ids[blockIdx.x] >= KIMI_EXPERTS) return;
    uint32_t bad = 0;
    for (uint32_t c = threadIdx.x; c < KIMI_ROUTED_HIDDEN; c += blockDim.x) {
        const uint32_t i = blockIdx.x * KIMI_ROUTED_HIDDEN + c;
        bad += got[i] != ref[i];
    }
    if (bad) atomicAdd(counts, (unsigned long long)bad);
}
#endif
#if KIMI_MOE_DOWN_Q1417
// Q14.17 builds: the slab holds one row of integer accumulators (fine lanes, escape lanes, block flags) instead of
// per-pick slots, so the check compares those words of every active row.
static __global__ void compare_down_q1417(const uint32_t* got, const uint32_t* ref, const KimiStepState* state,
                                          unsigned long long* counts) {
    const uint32_t row = blockIdx.x;
    if (state && row >= state->active_rows) return;
    uint32_t bad = 0;
    for (uint32_t c = threadIdx.x; c < MOE_DEC_Q_CLEAR_WORDS; c += blockDim.x) {
        const uint64_t i = uint64_t(row) * MOE_DEC_Q_ROW_WORDS + c;
        bad += got[i] != ref[i];
    }
    if (bad) atomicAdd(counts, (unsigned long long)bad);
}
#endif
static __global__ void compare_routed_bytes(const uint8_t* q, const uint8_t* sc, const uint8_t* ref,
                                            const KimiStepState* state, unsigned long long* counts) {
    constexpr uint32_t W = KIMI_ROUTED_HIDDEN;
    const uint32_t row = blockIdx.x;
    if (state && row >= state->active_rows) return;
    uint32_t bad = 0;
    for (uint32_t col = threadIdx.x; col < W; col += blockDim.x)
        bad += q[row * W + col] != ref[row * W + col];
    if (threadIdx.x < W / 32u) {
        const uint32_t i = row * (W / 32u) + threadIdx.x;
        bad += sc[i] != ref[gridDim.x * W + i];
    }
    if (bad) atomicAdd(counts + 2, (unsigned long long)bad);
}
bool DecodePipeline::report(uint32_t rank, uint32_t world, CommV5Handle* comm, cudaStream_t main, bool release, bool local_ok) {
    if (!release) ++steps;
    const bool sample = release || steps == 1 || steps % 64u == 0;
    PipelineCheckVote local[6], all[6];
    std::memset(local, 0xff, sizeof(local));
    auto& vote = local[rank];
    vote = {};
    if (local_ok && cudaStreamSynchronize(main) == cudaSuccess &&
        (!comm || kimi_comm_v5_get_error(comm) == COMM_V5_OK) &&
        cudaMemcpy(vote.mismatches, counts, sizeof(vote.mismatches), cudaMemcpyDeviceToHost) == cudaSuccess)
        vote.valid = 1;
    if (comm && !kimi_comm_v5_ctrl_allreduce_and_bytes(comm, reinterpret_cast<uint8_t*>(local),
                                                        reinterpret_cast<uint8_t*>(all), sizeof(local))) return false;
    unsigned long long totals[3]{};
    const bool match = PipelineCheckVote::summarize(comm ? all : &vote, comm ? world : 1u, totals);
    if (rank == 0u && (sample || !match))
        std::fprintf(stderr, "[moe-pipeline-check] r0 %s steps=%llu down_word_mismatches=%llu "
                             "mla_word_mismatches=%llu routed_byte_mismatches=%llu\n",
                     release ? "release" : "step", (unsigned long long)steps, totals[0], totals[1], totals[2]);
    return match;
}
#endif

static bool join_pipeline_stream(cudaEvent_t event, cudaStream_t producer, cudaStream_t consumer) {
    auto err = cudaEventRecord(event, producer);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(consumer, event, 0);
    if (err != cudaSuccess) latch_launch_error(err);
    return err == cudaSuccess;
}

bool DecodePipeline::down(const DownInputs& d, const CommV5DevMem& mem, const KimiStepState* state,
                          uint32_t rows, const __nv_bfloat16* norm, uint8_t* q, uint8_t* sc,
                          float* accum, float* ar, bool fused, const void* pf, uint32_t bytes, cudaStream_t st) {
    constexpr uint32_t W = KIMI_ROUTED_HIDDEN, K = KIMI_TOP_K;
    const uint32_t cut = (rows + 1u) / 2u;
    if (rows > 1u) launch_down_partition(d, pieces, state, rows, st);
    for (uint32_t p = 0; p < 2; ++p) {
        if (rows == 1u) {
            // Complete 14 whole WHT128 blocks, send their FP32 sums, then
            // normalize once both 1792-column ranges are available.
            constexpr uint32_t half = W / 2u;
            launch_down_half_fold(d, p, accum, state, st);
            if (!join_pipeline_stream(ready, st, wire)) return false;
            kimi_comm_v5_ar_f32_plain_fused(&mem, accum + p * half, ar + p * half, half,
                COMM_V5_SLOT_MOE_SHARED_AR, p ? pf : nullptr, p ? bytes : 0u, wire);
            continue;
        }
        const uint32_t off = p * cut, m = p ? rows - cut : cut;
        launch_down_piece(d, pieces + p, st);
        if (!fused) launch_down_piece_fold(d, pieces + p, off, m, accum, st);
        if (!join_pipeline_stream(ready, st, wire)) return false;
        if (fused) {
            kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(
                &mem, d.partials + off * K * W, d.ids + off * K, moe_dec_postwht_mask(d.wht), norm,
                q + off * W, sc + off * (W / 32u), m, &pieces[p].state.active_rows,
                COMM_V5_SLOT_MOE_SHARED_AR, p ? pf : nullptr, p ? bytes : 0u, wire);
        } else {
            kimi_comm_v5_ar_f32_plain_fused(&mem, accum + off * W, ar + off * W, m * W,
                COMM_V5_SLOT_MOE_SHARED_AR, p ? pf : nullptr, p ? bytes : 0u, wire);
        }
    }
    if (!join_pipeline_stream(done, wire, st)) return false;
    if (!fused || rows == 1u) launch_routed_norm_quant(ar, norm, q, sc, state, rows, st);
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    auto* ref_accum = static_cast<float*>(reference_workspace);
    auto* ref_ar = ref_accum + rows * W;
#if KIMI_MOE_DOWN_Q1417
    // The reference Down adds into its own accumulators, cleared as FC1 cleared the live ones.
    (void)cudaMemset2DAsync(reference, MOE_DEC_Q_ROW_WORDS * 4u, 0, MOE_DEC_Q_CLEAR_WORDS * 4u, rows, st);
#endif
    launch_moe_tp6_k1p5_down_quadob(d.btab, d.blobs, d.groups, d.ng, d.max_groups, ref_accum, st,
                                    reference, state, rows, d.ids, fused, d.wht, d.layout);
#if KIMI_MOE_DOWN_Q1417
    compare_down_q1417<<<rows, 256, 0, st>>>(reinterpret_cast<uint32_t*>(d.partials),
        reinterpret_cast<uint32_t*>(reference), state, counts);
#else
    compare_down_slots<<<rows * K, 256, 0, st>>>(reinterpret_cast<uint32_t*>(d.partials),
        reinterpret_cast<uint32_t*>(reference), d.ids, state, counts);
#endif
    uint8_t* ref_sc = reference_q + rows * W;
    if (fused) {
        const uint32_t step = rows <= COMM_V5_MS_ROUTED_SLOT_ROWS ? rows : cut;
        for (uint32_t off = 0; off < rows; off += step) {
            kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(
                &mem, reference + off * K * W, d.ids + off * K, moe_dec_postwht_mask(d.wht), norm,
                reference_q + off * W, ref_sc + off * (W / 32u), std::min(step, rows - off),
                state ? &state->active_rows : nullptr, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, st);
        }
    } else {
        kimi_comm_v5_ar_f32_plain_fused(&mem, ref_accum, ref_ar, rows * W, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, st);
        launch_routed_norm_quant(ref_ar, norm, reference_q, ref_sc, state, rows, st);
    }
    compare_routed_bytes<<<rows, 256, 0, st>>>(q, sc, reference_q, state, counts);
#endif
    return cudaPeekAtLastError() == cudaSuccess;
}

// Each rank sends its q_a matrix followed by its kv_a matrix. The gather copies the
// BF16 words in rank order. Only active rows are published to the original outputs.
static __global__ void unpack_mla_shards(const __nv_bfloat16* all, __nv_bfloat16* qa_out,
                                         __nv_bfloat16* kva_out, const KimiStepState* state, uint32_t rows, bool v7) {
    const uint32_t r = blockIdx.x, row = blockIdx.y, c = threadIdx.x;
    if (state && row >= state->active_rows) return;
    const MlaInputShard shard = MlaInputShard::for_rank(r, v7);
    const auto* base = all + r * rows * shard.packet_cols;
    qa_out[row * 1536u + r * DecodePipeline::qa + c] = base[row * DecodePipeline::qa + c];
    if (c >= shard.copy_begin && c < shard.copy_begin + shard.copy_count)
        kva_out[row * 576u + shard.kv_begin + c] = base[rows * DecodePipeline::qa + row * shard.kv_cols + c];
}

#if KIMI_MOE_DOWN_PIPELINED_CHECK
template<bool Poison>
static __global__ void check_mla_words(__nv_bfloat16* out, const __nv_bfloat16* ref, uint32_t width,
                                       const KimiStepState* state, unsigned long long* counts) {
    const uint32_t row = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width || (state && row >= state->active_rows)) return;
    const uint32_t i = row * width + c;
    const unsigned short word = __bfloat16_as_ushort(ref[i]);
    if constexpr (Poison) out[i] = __ushort_as_bfloat16(static_cast<unsigned short>(~word));
    else if (__bfloat16_as_ushort(out[i]) != word) atomicAdd(counts + 1, 1ull);
}
#endif
bool DecodePipeline::mla(const CommV5DevMem& mem, const uint8_t* x, const uint8_t* xs, const Fp8Seg* segs,
                         uint32_t n, const KimiStepState* state, uint32_t rows, cudaStream_t st, bool v7) {
    Fp8Seg part[5];
    std::copy_n(segs, n, part);
    const MlaInputShard shard = MlaInputShard::for_rank(mem.rank, v7);
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t width = i ? shard.kv_cols : qa;
        const uint32_t off = i ? shard.kv_begin : qa * mem.rank;
        part[i] = {segs[i].w + off * KIMI_HIDDEN, segs[i].s + off * (KIMI_HIDDEN / 32u),
                   local + (i ? rows * qa : 0u), width};
    }
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    Fp8Seg ref[5];
    auto* dst = static_cast<__nv_bfloat16*>(reference_workspace);
    for (uint32_t i = 0; i < n; ++i) {
        ref[i] = segs[i];
        ref[i].out = dst;
        dst += rows * ref[i].N;
    }
    if (!launch_mxfp8_gemv_multi(x, xs, ref, n, KIMI_HIDDEN, state, rows, nullptr, st, v7)) return false;
    for (uint32_t i = 0; i < n; ++i)
        check_mla_words<true><<<dim3((ref[i].N + 255u)/256u, rows), 256, 0, st>>>(
            segs[i].out, ref[i].out, ref[i].N, state, counts);
#endif
    if (!launch_mxfp8_gemv_multi(x, xs, part, n, KIMI_HIDDEN, state, rows, nullptr, st, v7)) return false;
    constexpr uint32_t slot = COMM_V5_PREFILL_SLOTS - 1u;
    kimi_comm_v5_prefill_sp_ag_bf16_send(&mem, local, nullptr, nullptr, 6u * rows, shard.packet_cols, 0u, rows, slot, st);
    kimi_comm_v5_prefill_sp_ag_bf16_wait(&mem, gathered, nullptr, nullptr, 6u * rows, shard.packet_cols, 0u, rows, slot, st);
    unpack_mla_shards<<<dim3(6, rows), qa, 0, st>>>(gathered, segs[0].out, segs[1].out, state, rows, v7);
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    for (uint32_t i = 0; i < n; ++i)
        check_mla_words<false><<<dim3((ref[i].N + 255u)/256u, rows), 256, 0, st>>>(
            segs[i].out, ref[i].out, ref[i].N, state, counts);
#endif
    const cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess) latch_launch_error(err);
    return err == cudaSuccess;
}
}  // namespace kimi
