#include "tp5_root_decoder.h"

#include "kimi_comm_v5_ext.h"
#include "kimi_kernels.cuh"
#include "tp5_moe_decode.h"
#include "../comm/comm_decode_v5.cuh"
#include "../ctx/kimi_ctx_v6.h"
#include "../pack/kimi_shard_geometry.h"

#include <algorithm>
#include <new>

namespace kimi {
namespace {

using Bf16 = __nv_bfloat16;
constexpr uint32_t ranks = 5u;
constexpr uint32_t context_limit = 524288u;
constexpr uint32_t heads = shards::packed_attention_heads(ranks, 0u);
constexpr uint32_t attention = heads * KIMI_HEAD_DIM;
constexpr uint32_t dense = shards::packed_dense_channels(ranks, 0u);
constexpr uint32_t vocabulary = shards::vocab_rows(ranks, 0u).count;
constexpr uint32_t kda_column = attention * KIMI_HEAD_DIM;
constexpr uint32_t conv_column = 9u * attention;
constexpr uint32_t keep = KIMI_IDX_KEEP;
constexpr uint32_t mla_width = KIMI_KV_LATENT + KIMI_ROPE_DIM;
constexpr uint32_t down_cols = shards::routed_down_rows(ranks, 0u).count;
constexpr uint32_t up_cols = shards::routed_up_rows(ranks, 0u).count;
static_assert(keep == CTX_V6_DSA_KEEP && mla_width == CTX_V6_MLA_DIM);
static_assert(TP5_PREFILL_ROWS <= COMM_V5_AUX_SHARED_SLOT_ROWS);
static_assert(TP5_PREFILL_ROWS * KIMI_ROUTED_HIDDEN * sizeof(float) <= COMM_V5_DECODE_SLOT_BYTES);
static_assert(TP5_PREFILL_ROWS * KIMI_HIDDEN * sizeof(float) <= COMM_V5_DECODE_SLOT_BYTES);

struct NormOutput {
    Bf16* values;
    uint8_t* fp8;
    uint8_t* scales;
};

template <uint32_t Rows> struct FfnBuffers {
    alignas(16) Bf16 norm[Rows * KIMI_HIDDEN], dense_partial[Rows * KIMI_HIDDEN];
    alignas(16) uint8_t norm_fp8[Rows * KIMI_HIDDEN], norm_sc[Rows * (KIMI_HIDDEN / 32u)];
    alignas(16) Bf16 dense_gate[Rows * dense], dense_up[Rows * dense];
    alignas(16) uint8_t dense_q[Rows * dense], dense_sc[Rows * (dense / 32u)];

    alignas(16) RouterCand local_router[Rows * KIMI_TOP_K];
    alignas(16) float logits_router[Rows * KIMI_EXPERTS], gates[Rows * KIMI_TOP_K];
    alignas(16) uint32_t experts[Rows * KIMI_TOP_K];
    alignas(16) Bf16 down[Rows * down_cols], latent[Rows * KIMI_ROUTED_HIDDEN], up[Rows * up_cols];
    alignas(16) float moe_partial[Rows * KIMI_ROUTED_HIDDEN], moe_sum[Rows * KIMI_ROUTED_HIDDEN];
    alignas(16) float shared_partial[Rows * KIMI_HIDDEN], shared_owner[Rows * up_cols];
    alignas(16) uint8_t routed_q[Rows * KIMI_ROUTED_HIDDEN], routed_sc[Rows * (KIMI_ROUTED_HIDDEN / 32u)];

    NormOutput row_norm(uint32_t row) {
        return {norm + size_t(row) * KIMI_HIDDEN, norm_fp8 + size_t(row) * KIMI_HIDDEN,
                norm_sc + size_t(row) * (KIMI_HIDDEN / 32u)};
    }
};

struct PrefillBuffers {
    alignas(16) Bf16 bank[KIMI_MAX_BANK + 1u][TP5_PREFILL_ROWS * KIMI_HIDDEN];
    alignas(16) Bf16 embedding[TP5_PREFILL_ROWS * KIMI_HIDDEN];
    uint32_t input[TP5_PREFILL_ROWS], owners[TP5_PREFILL_ROWS];
    FfnBuffers<TP5_PREFILL_ROWS> ffn;
    alignas(16) Bf16 qkvg[4][TP5_PREFILL_ROWS * attention];
    alignas(16) Bf16 fa[TP5_PREFILL_ROWS * 128u], fb[TP5_PREFILL_ROWS * attention];
    alignas(16) Bf16 beta[TP5_PREFILL_ROWS * heads];
    alignas(16) uint8_t attn_q[TP5_PREFILL_ROWS * attention], attn_sc[TP5_PREFILL_ROWS * (attention / 32u)];
    alignas(16) float attn_partial[TP5_PREFILL_ROWS * KIMI_HIDDEN], attn_sum[TP5_PREFILL_ROWS * KIMI_HIDDEN];
};

template <uint32_t Rows> struct TopKeys {
    alignas(16) float scores[Rows * keep];
    alignas(16) uint32_t pos[Rows * keep];
    alignas(16) uint32_t slots[Rows * keep];
    uint32_t counts[Rows];
};

struct RootBuffers {
    alignas(16) Bf16 bank[KIMI_MAX_BANK + 1u][KIMI_HIDDEN];
    alignas(16) Bf16 embedding[KIMI_HIDDEN], norm[KIMI_HIDDEN], logits[vocabulary];
    alignas(16) uint8_t norm_fp8[KIMI_HIDDEN], norm_sc[KIMI_HIDDEN / 32u];
    alignas(16) float attn_partial[KIMI_HIDDEN], attn_sum[KIMI_HIDDEN];
    float argmax;
    uint32_t id, result, input, owner;

    alignas(16) Bf16 qkvg[4u * attention], fa[128u], fb[attention], beta[heads], attn[attention];
    alignas(16) uint8_t attn_q[attention], attn_sc[attention / 32u];

    alignas(16) Bf16 qa[1536u], qb[heads * 192u], g[attention], kva[mla_width];
    alignas(16) uint8_t qa_q[1536u], qa_sc[1536u / 32u];
    alignas(16) Bf16 index_q[KIMI_IDX_HEADS * KIMI_IDX_DIM], index_k[KIMI_IDX_DIM], index_w[KIMI_IDX_HEADS];
    alignas(16) Bf16 q_abs[heads * KIMI_KV_LATENT], q_pe[heads * KIMI_ROPE_DIM];
    alignas(16) Bf16 out_latent[heads * KIMI_KV_LATENT], selected_mla[keep * mla_width];
    CtxV6BatchGatheredSeqDesc desc;
    uint32_t row_seq;
    uint32_t pages[context_limit / CTX_V6_PAGE_TOKENS];
    TopKeys<1u> local;
    TopKeys<ranks> received;
    TopKeys<1u> selected;

    FfnBuffers<1u> ffn;
};

__global__ void init_attention_layout(RootBuffers* dst) {
    for (uint32_t p = threadIdx.x; p < context_limit / CTX_V6_PAGE_TOKENS; p += blockDim.x) dst->pages[p] = p;
    if (threadIdx.x == 0u) {
        dst->desc = {dst->selected_mla, nullptr, nullptr, dst->selected.counts, nullptr,
                     0u, 1u, 0u, 0u, keep, CTX_V6_GATH_PER_ROW};
        dst->row_seq = 0u;
    }
}

__global__ void short_causal_slots(uint32_t* slots, uint32_t* count, uint32_t length) {
    for (uint32_t i = threadIdx.x; i < length; i += blockDim.x) slots[i] = i;
    if (threadIdx.x == 0u) {
        slots[length] = CTX_V6_STAGED_BIT;
        *count = length + 1u;
    }
}

__global__ void add_attention(Bf16* bank, const float* attention_sum, uint32_t elements) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < elements) {
        const Bf16 attn = __float2bfloat16_rn(attention_sum[c]);
        bank[c] = __float2bfloat16_rn(__bfloat162float(bank[c]) + __bfloat162float(attn));
    }
}

KimiFastStatus cuda_status(cudaError_t status) {
    if (status == cudaSuccess) return KIMI_FAST_OK;
    return status == cudaErrorMemoryAllocation ? KIMI_FAST_ERR_OOM : KIMI_FAST_ERR_CUDA;
}

}  // namespace

struct Tp5RootDecoder::State {
    enum class Phase {
        idle, attention, kv_exchange, mla_output, ffn, experts, expert_reduce, shared, routed_output, head, result, failed
    };

    State(const Tp5RootModel& m, const CommV5DevMem& c, uint32_t context) : model(m), comm(c), capacity(context) {}
    ~State() {
        if (phase != Phase::idle) cudaStreamSynchronize(stream);
        for (auto& pool : pools) ctx_v6_pool_free(&pool);
        ctx_v6_dsa_scratch_free(&dsa);
        ctx_v6_mla_scratch_free_tp5(&mla);
        cudaFree(scratch);
        cudaFree(prefill_scratch);
        if (h_input) cudaFreeHost(h_input);
        cudaFree(kda);
        cudaFree(conv);
        cudaFree(prefix_kda);
        cudaFree(prefix_conv);
        cudaFree(prefix_page_bounds);
        cudaFree(prefix_sub_bounds);
        cudaFree(expert_work);
        cudaFree(shared_work);
    }

    Tp5RootModel model;
    CommV5DevMem comm;
    uint32_t capacity;
    uint32_t committed = 0u;
    uint32_t layer_idx = 0u;
    uint32_t bank = 0u;
    uint32_t kda_idx = 0u;
    uint32_t mla_idx = 0u;
    uint32_t kda_count = 0u;
    uint32_t batch_rows = 0u;
    uint32_t batch_row = 0u;
    uint32_t layer_initial_bank = 0u;
    cudaStream_t stream = nullptr;
    Phase phase = Phase::idle;
    bool sample = true;
    RootBuffers* scratch = nullptr;
    PrefillBuffers* prefill_scratch = nullptr;
    uint32_t* h_input = nullptr;
    float* kda = nullptr;
    Bf16* conv = nullptr;
    uint32_t prefix_length = 0u;
    float* prefix_kda = nullptr;
    Bf16* prefix_conv = nullptr;
    CtxV6PageBounds* prefix_page_bounds = nullptr;
    CtxV6SubBounds* prefix_sub_bounds = nullptr;
    float* expert_work = nullptr;
    void* shared_work = nullptr;
    size_t expert_floats = 0u;
    size_t shared_bytes = 0u;
    std::vector<CtxV6LayerPool> pools;
    CtxV6DsaScratch dsa{};
    CtxV6MlaScratchTp5 mla{};

    bool transport_fault() const {
        return __atomic_load_n(&comm.ctl->fault_flag, __ATOMIC_ACQUIRE) != 0u;
    }

    KimiFastStatus clear_cache() {
        if (transport_fault()) return KIMI_FAST_ERR_RDMA;
        if (kda_count && (cudaMemset(kda, 0, size_t(kda_count) * kda_column * sizeof(float)) != cudaSuccess ||
                          cudaMemset(conv, 0, size_t(kda_count) * conv_column * sizeof(Bf16)) != cudaSuccess)) {
            return KIMI_FAST_ERR_CUDA;
        }
        for (auto& pool : pools) {
            const auto status = ctx_v6_pool_reset(&pool);
            if (status != KIMI_FAST_OK) return status;
        }
        const auto status = cuda_status(cudaStreamSynchronize(nullptr));
        if (status == KIMI_FAST_OK) committed = prefix_length = 0u;
        return status;
    }

    KimiFastStatus copy_prefix(bool save, uint32_t length, cudaStream_t target_stream) {
        if (phase != Phase::idle || !length || (save ? length != committed : length != prefix_length)) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        if (transport_fault()) return KIMI_FAST_ERR_RDMA;
        auto copy = [save, target_stream](void* snapshot, void* live, size_t bytes) {
            return cudaMemcpyAsync(save ? snapshot : live, save ? live : snapshot, bytes,
                                   cudaMemcpyDeviceToDevice, target_stream);
        };
        auto status = cudaSuccess;
        if (kda_count) {
            status = copy(prefix_kda, kda, size_t(kda_count) * kda_column * sizeof(float));
            if (status == cudaSuccess) {
                status = copy(prefix_conv, conv, size_t(kda_count) * conv_column * sizeof(Bf16));
            }
        }

        // The committed KV rows remain in place. Only the last partial page's
        // bounds can have changed since the checkpoint on an append-only sequence.
        const auto page = length / CTX_V6_PAGE_TOKENS;
        const bool owns_tail = (length % CTX_V6_PAGE_TOKENS != 0u) && (page % ranks == comm.rank);
        if (owns_tail) {
            for (size_t layer = 0; layer < pools.size() && status == cudaSuccess; ++layer) {
                const auto& pool = pools[layer];
                const size_t local = page / ranks;
                status = copy(prefix_page_bounds + layer, pool.d_page_bounds + local, sizeof(CtxV6PageBounds));
                if (status == cudaSuccess) {
                    status = copy(prefix_sub_bounds + layer * CTX_V6_SUBS_PER_PAGE,
                                  pool.d_sub_bounds + local * CTX_V6_SUBS_PER_PAGE,
                                  sizeof(CtxV6SubBounds) * CTX_V6_SUBS_PER_PAGE);
                }
            }
        }
        const auto sync = cudaStreamSynchronize(target_stream);
        if (status == cudaSuccess) status = sync;
        if (status != cudaSuccess) {
            phase = Phase::failed;
            return cuda_status(status);
        }
        if (save) {
            prefix_length = length;
        } else {
            for (auto& pool : pools) {
                pool.committed_kv_len = length;
                pool.staged_count = pool.staged_mla_count = pool.staged_dsa_count = 0u;
            }
            committed = length;
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus allocate() {
        const uint32_t rank = comm.rank;
        uint32_t mla_count = 0u;
        for (uint32_t i = 0; i < model.layers.size(); ++i) {
            const auto& l = model.layers[i];
            if (l.layer_idx != i || l.is_dense_ffn != (i == 0u)) return KIMI_FAST_ERR_FORMAT;
            if (l.is_mla) ++mla_count; else ++kda_count;
            if (!l.is_dense_ffn) {
                expert_floats = std::max(expert_floats, tp5_moe_workspace_floats(rank, TP5_PREFILL_ROWS,
                                                                              l.moe_rotated ? i : 0u));
            }
        }
        if (cudaMalloc(&scratch, sizeof(RootBuffers)) != cudaSuccess ||
            cudaMalloc(&prefill_scratch, sizeof(PrefillBuffers)) != cudaSuccess ||
            cudaMallocHost(&h_input, TP5_PREFILL_ROWS * sizeof(uint32_t)) != cudaSuccess ||
            (kda_count && (cudaMalloc(&kda, size_t(kda_count) * kda_column * sizeof(float)) != cudaSuccess ||
                           cudaMalloc(&conv, size_t(kda_count) * conv_column * sizeof(Bf16)) != cudaSuccess ||
                           cudaMalloc(&prefix_kda, size_t(kda_count) * kda_column * sizeof(float)) != cudaSuccess ||
                           cudaMalloc(&prefix_conv, size_t(kda_count) * conv_column * sizeof(Bf16)) != cudaSuccess))) {
            return KIMI_FAST_ERR_OOM;
        }
        if (expert_floats) {
            shared_bytes = tp5_shared_k2_workspace_bytes(rank);
            if (cudaMalloc(&expert_work, expert_floats * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&shared_work, shared_bytes) != cudaSuccess) return KIMI_FAST_ERR_OOM;
        }
        if (mla_count) {
            pools.resize(mla_count);
            if (cudaMalloc(&prefix_page_bounds, size_t(mla_count) * sizeof(CtxV6PageBounds)) != cudaSuccess ||
                cudaMalloc(&prefix_sub_bounds, size_t(mla_count) * CTX_V6_SUBS_PER_PAGE *
                    sizeof(CtxV6SubBounds)) != cudaSuccess) return KIMI_FAST_ERR_OOM;
            // Even short test sequences reserve one page per rank. Admission still uses capacity.
            const CtxV6PoolConfig conf{std::max(capacity, ranks * CTX_V6_PAGE_TOKENS), rank, ranks, 1u};
            for (auto& pool : pools) {
                const auto status = ctx_v6_pool_init(&conf, &pool);
                if (status != KIMI_FAST_OK) return status;
            }
            auto status = ctx_v6_dsa_scratch_init(pools.front().max_local_pages, 1u, &dsa);
            if (status != KIMI_FAST_OK) return status;
            status = ctx_v6_mla_scratch_init_tp5(1u, &mla);
            if (status != KIMI_FAST_OK) return status;
            init_attention_layout<<<1, 256>>>(scratch);
            if (cudaPeekAtLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        }
        return clear_cache();
    }

    RootMlaScratch mla_buffers() const {
        auto& b = *scratch;
        return {b.qa, b.qa_q, b.qa_sc, b.qb, b.g, b.kva, b.index_q, b.index_k, b.index_w,
                b.q_abs, b.q_pe, b.attn, b.attn_q, b.attn_sc};
    }

    uint32_t position() const { return committed + batch_row; }

    Bf16* bank_at(uint32_t index, uint32_t row) const {
        return batch_rows ? prefill_scratch->bank[index] + size_t(row) * KIMI_HIDDEN : scratch->bank[index];
    }

    cudaError_t normalize(const Bf16* weight, const Bf16* proj, const Bf16* out_weight,
                          const NormOutput& output, Bf16* zero = nullptr, uint32_t rows = 1u) {
        AttnResPtrs ptrs{};
        ptrs.num_cands = bank + 1u;
        for (uint32_t i = 0u; i <= bank; ++i) ptrs.cands[i] = bank_at(i, batch_row);
        return launch_attn_res_norm(ptrs, weight, proj, out_weight, output.values, output.fp8, output.scales,
                                    nullptr, rows, stream, AttnResImpl::Legacy, zero, zero ? rows : 0u);
    }

    KimiFastStatus reduce_attention(const float* partial, float* sum, uint32_t rows) {
        kimi_comm_v5_ar_f32_plain_fused(&comm, partial, sum, rows * KIMI_HIDDEN,
                                       COMM_V5_SLOT_ATTN_AR, nullptr, 0u, stream);
        phase = Phase::ffn;
        return cuda_status(cudaPeekAtLastError());
    }

    KimiFastStatus prefill_kda(const LoadedLayer& l, bool new_bank) {
        auto& b = *prefill_scratch;
        const auto output = b.ffn.row_norm(0u);
        const auto status = normalize(l.attn_res_norm, l.attn_res_proj, l.input_ln, output,
                                      new_bank ? bank_at(bank + 1u, 0u) : nullptr, batch_rows);
        if (status != cudaSuccess) return cuda_status(status);
        if (new_bank) ++bank;
        const RootKdaPrefillScratch kda_buffers{{{b.qkvg[0], b.qkvg[1], b.qkvg[2], b.qkvg[3]},
                                                 b.fa, b.fb, b.beta}, scratch->attn, b.attn_q, b.attn_sc};
        const auto rc = launch_target_kda_prefill_partial_fp32(l, comm.rank, output.fp8, output.scales,
            conv + kda_idx * conv_column, kda + kda_idx * kda_column, kda_buffers,
            b.attn_partial, batch_rows, stream);
        if (rc != cudaSuccess) return cuda_status(rc);
        return reduce_attention(b.attn_partial, b.attn_sum, batch_rows);
    }

    KimiFastStatus attention_input(const LoadedLayer& l) {
        auto& b = *scratch;
        const bool new_bank = layer_idx % KIMI_ATTN_RES_BLOCK == 0u && bank < KIMI_MAX_BANK;
        if (batch_rows && !l.is_mla) return prefill_kda(l, new_bank);
        const auto status = normalize(l.attn_res_norm, l.attn_res_proj, l.input_ln, {b.norm, b.norm_fp8, b.norm_sc},
                                      new_bank ? bank_at(bank + 1u, batch_row) : nullptr);
        if (status != cudaSuccess) return cuda_status(status);
        if (new_bank) ++bank;
        if (!l.is_mla) {
            const RootKdaScratch kda_scratch{b.qkvg, b.fa, b.fb, b.beta, b.attn, b.attn_q, b.attn_sc};
            const auto rc = launch_target_kda_root_partial_fp32(l, ranks, comm.rank, b.norm_fp8, b.norm_sc,
                conv + kda_idx * conv_column, kda + kda_idx * kda_column, kda_scratch, b.attn_partial, stream);
            if (rc != cudaSuccess) return cuda_status(rc);
            return reduce_attention(b.attn_partial, b.attn_sum, 1u);
        }

        const auto rc = launch_target_mla_root_prepare(l, ranks, comm.rank, b.norm_fp8, b.norm_sc, mla_buffers(), stream);
        if (rc != cudaSuccess) return cuda_status(rc);
        auto& pool = pools[mla_idx];
        auto ctx_status = ctx_v6_mla_stage_kv(&pool, b.kva, l.kv_norm, 1u, stream);
        if (ctx_status != KIMI_FAST_OK) return ctx_status;
        ctx_status = ctx_v6_dsa_stage_keys(&pool, b.index_k, l.idx_knorm_w, l.idx_knorm_b, 1u, stream);
        if (ctx_status != KIMI_FAST_OK) return ctx_status;
        if (position() < keep) {
            short_causal_slots<<<1, 256, 0, stream>>>(b.selected.slots, b.selected.counts, position());
        } else {
            ctx_status = ctx_v6_dsa_select_topk(&pool, &dsa, b.index_q, b.index_w, nullptr, nullptr, nullptr,
                1u, keep, comm.rank == 0u, 1u, b.local.slots, b.local.pos, b.local.scores, b.local.counts, nullptr, stream);
            if (ctx_status != KIMI_FAST_OK) return ctx_status;
            launch_comm_v5_dsa_topk_allgather(comm, b.local.scores, b.local.pos, b.local.slots, b.local.counts,
                1u, keep, b.received.scores, b.received.pos, b.received.slots, b.received.counts, COMM_V5_SLOT_AUX, stream);
        }
        phase = Phase::kv_exchange;
        return cuda_status(cudaPeekAtLastError());
    }

    KimiFastStatus gather_mla() {
        auto& b = *scratch;
        const auto& pool = pools[mla_idx];
        if (position() >= keep) {
            const auto status = ctx_v6_dsa_merge_ranks_topk(b.received.scores, b.received.pos, b.received.slots,
                b.received.counts, 1u, ranks, keep, b.selected.slots, b.selected.pos, b.selected.scores, b.selected.counts, stream);
            if (status != KIMI_FAST_OK) return status;
        }
        launch_comm_v5_kv_select_allgather_row(comm, pool.d_mla_pages, CTX_V6_PAGE_TOKENS * mla_width,
            pool.max_local_pages, b.pages, pool.max_logical_pages, pool.d_stage_mla, 1u, b.selected.slots,
            b.selected.counts, std::min(position() + 1u, keep), b.selected_mla, COMM_V5_SLOT_AUX, stream);
        phase = Phase::mla_output;
        return cuda_status(cudaPeekAtLastError());
    }

    KimiFastStatus finish_mla(const LoadedLayer& l) {
        auto& b = *scratch;
        auto status = ctx_v6_mla_attend_gathered_batched_tp5(CTX_V6_DESC_KEYS_ALIGNED16,
            &b.desc, &b.row_seq, 1u, 1u, comm.rank, position() < 128u ? nullptr : &mla,
            b.q_abs, b.q_pe, b.out_latent, stream);
        if (status != KIMI_FAST_OK) return status;
        const auto rc = launch_target_mla_root_partial_fp32(l, ranks, comm.rank, b.out_latent, mla_buffers(), b.attn_partial, stream);
        if (rc != cudaSuccess) return cuda_status(rc);
        // The current token is still in staging while computing attention. Bank it only now.
        const uint32_t node = 0u;
        status = ctx_v6_commit_tree_path(&pools[mla_idx], &node, 1u, 0u, stream);
        if (status != KIMI_FAST_OK) return status;
        return reduce_attention(b.attn_partial, b.attn_sum, 1u);
    }

    void next_layer() {
        if (model.layers[layer_idx].is_mla) ++mla_idx; else ++kda_idx;
        layer_initial_bank = bank;
        batch_row = 0u;
        ++layer_idx;
        if (layer_idx == model.layers.size()) {
            if (batch_rows) batch_row = batch_rows - 1u;
            phase = sample ? Phase::head : Phase::result;
        } else phase = Phase::attention;
    }

    template <uint32_t Rows>
    KimiFastStatus start_ffn(const LoadedLayer& l, FfnBuffers<Rows>& b, uint32_t rows) {
        if (l.is_dense_ffn) {
            const RootDenseScratch dense_scratch{b.dense_gate, b.dense_up, b.dense_q, b.dense_sc};
            const auto rc = launch_target_dense_root_partial(l, ranks, comm.rank, b.norm_fp8, b.norm_sc,
                                                              dense_scratch, b.dense_partial, stream, rows);
            if (rc != cudaSuccess) return cuda_status(rc);
            kimi_comm_v5_ar_bf16_fused_add_residual(&comm, b.dense_partial, bank_at(bank, 0u),
                rows * KIMI_HIDDEN, KIMI_HIDDEN,
                nullptr, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, stream);
            next_layer();
        } else {
            const Fp8Seg down{l.w_down_proj, l.s_down_proj, b.down, l.down_count};
            if (!launch_mxfp8_gemv_multi(b.norm_fp8, b.norm_sc, &down, 1u, KIMI_HIDDEN, nullptr, rows, nullptr, stream)) {
                return KIMI_FAST_ERR_CUDA;
            }
            launch_router_bf16_local_topk16(b.norm, l.w_router, l.router_bias, l.router_offset, l.router_count,
                                           b.local_router, b.logits_router, nullptr, rows, stream);
            const auto desc = make_kimi_down_router_desc(ranks);
            static_assert(sizeof(RouterCand) == sizeof(CommV5RouterCand));
            kimi_comm_v5_down_router_ag_fused(&comm, &desc, b.down,
                reinterpret_cast<const CommV5RouterCand*>(b.local_router), b.latent, nullptr, nullptr,
                b.gates, b.experts, rows, COMM_V5_SLOT_DOWN_ROUTER_AG, stream);
            phase = Phase::experts;
        }
        return cuda_status(cudaPeekAtLastError());
    }

    KimiFastStatus ffn_input(const LoadedLayer& l) {
        const bool kda_batch = batch_rows && !l.is_mla;
        const uint32_t rows = kda_batch ? batch_rows : 1u;
        const uint32_t elements = rows * KIMI_HIDDEN;
        const auto* sum = kda_batch ? prefill_scratch->attn_sum : scratch->attn_sum;
        add_attention<<<(elements + 255u) / 256u, 256, 0, stream>>>(bank_at(bank, batch_row), sum, elements);
        if (cudaPeekAtLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        const auto output = batch_rows ? prefill_scratch->ffn.row_norm(batch_row) : scratch->ffn.row_norm(0u);
        const auto status = normalize(l.mlp_res_norm, l.mlp_res_proj, l.post_attn_ln, output, nullptr, rows);
        if (status != cudaSuccess) return cuda_status(status);
        if (!batch_rows) return start_ffn(l, scratch->ffn, 1u);
        if (!kda_batch && batch_row + 1u < batch_rows) {
            // MLA attention and KV publication run in token order within a layer.
            ++batch_row;
            bank = layer_initial_bank;
            phase = Phase::attention;
            return KIMI_FAST_OK;
        }
        return start_ffn(l, prefill_scratch->ffn, batch_rows);
    }

    template <uint32_t Rows>
    KimiFastStatus run_experts(const LoadedLayer& l, FfnBuffers<Rows>& b, uint32_t rows) {
        const auto routed = launch_tp5_moe_decode(b.latent, b.experts, b.gates,
            static_cast<const uint8_t*>(l.moe_tp6_buf.ptr), l.moe_tp6_buf.bytes, comm.rank, rows,
            expert_work, expert_floats, b.moe_partial, stream, l.moe_layout, l.moe_rotated ? layer_idx : 0u);
        if (routed != cudaSuccess) return cuda_status(routed);
        const auto shared = launch_tp5_shared_k2_mlp(b.norm, l.shared_gate_k2, l.shared_k2_bytes,
            comm.rank, rows, shared_work, shared_bytes, b.shared_partial, stream);
        if (shared == cudaSuccess) phase = Phase::expert_reduce;
        return cuda_status(shared);
    }

    template <uint32_t Rows>
    KimiFastStatus reduce_experts(FfnBuffers<Rows>& b, uint32_t rows) {
        kimi_comm_v5_ar_f32_plain_fused(&comm, b.moe_partial, b.moe_sum, rows * KIMI_ROUTED_HIDDEN,
            COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, stream);
        phase = Phase::shared;
        return cuda_status(cudaPeekAtLastError());
    }

    template <uint32_t Rows>
    KimiFastStatus reduce_shared(const LoadedLayer& l, FfnBuffers<Rows>& b, uint32_t rows) {
        launch_routed_norm_quant(b.moe_sum, l.routed_norm, b.routed_q, b.routed_sc, nullptr, rows, stream);
        const Fp8Seg up{l.w_up_proj, l.s_up_proj, b.up, l.up_count};
        if (!launch_mxfp8_gemv_multi(b.routed_q, b.routed_sc, &up, 1u, KIMI_ROUTED_HIDDEN,
                                    nullptr, rows, nullptr, stream)) return KIMI_FAST_ERR_CUDA;
        kimi_comm_v5_shared_col_reduce_f32(&comm, b.shared_partial, b.shared_owner, rows, COMM_V5_SLOT_AUX, stream);
        phase = Phase::routed_output;
        return cuda_status(cudaPeekAtLastError());
    }

    template <uint32_t Rows>
    KimiFastStatus output_routed(const LoadedLayer& l, FfnBuffers<Rows>& b, uint32_t rows) {
        launch_comm_v5_up_allgather_add_residual_f32(comm, b.up, l.up_count, b.shared_owner,
            bank_at(bank, 0u), nullptr, rows, COMM_V5_SLOT_UP_AG, stream, 4);
        next_layer();
        return cuda_status(cudaPeekAtLastError());
    }

    KimiFastStatus output_head() {
        auto& b = *scratch;
        const auto status = normalize(model.res_norm, model.res_proj, model.final_norm, {b.norm, b.norm_fp8, b.norm_sc});
        if (status != cudaSuccess) return cuda_status(status);
        const auto vocab = shards::vocab_rows(ranks, comm.rank);
        const Fp8Seg head{model.lm_w, model.lm_s, b.logits, vocab.count};
        if (!launch_mxfp8_gemv_multi(b.norm_fp8, b.norm_sc, &head, 1u, KIMI_HIDDEN, nullptr, 1u, nullptr, stream)) {
            return KIMI_FAST_ERR_CUDA;
        }
        launch_vocab_local_argmax(b.logits, vocab.first, vocab.count, &b.argmax, &b.id, nullptr, 1u, stream);
        launch_comm_v5_argmax_allgather(comm, &b.argmax, &b.id, nullptr, 1u, &b.result, COMM_V5_SLOT_ARGMAX_AG, stream);
        phase = Phase::result;
        return cuda_status(cudaPeekAtLastError());
    }

    template <uint32_t Rows> KimiFastStatus record_routed(const LoadedLayer& layer, FfnBuffers<Rows>& b, uint32_t rows) {
        switch (phase) {
        case Phase::experts: return run_experts(layer, b, rows);
        case Phase::expert_reduce: return reduce_experts(b, rows);
        case Phase::shared: return reduce_shared(layer, b, rows);
        case Phase::routed_output: return output_routed(layer, b, rows);
        default: return KIMI_FAST_ERR_INVALID_ARG;
        }
    }

    KimiFastStatus record() {
        if (transport_fault()) return KIMI_FAST_ERR_RDMA;
        if (phase == Phase::head) return output_head();
        const auto& layer = model.layers[layer_idx];
        switch (phase) {
        case Phase::attention: return attention_input(layer);
        case Phase::kv_exchange: return gather_mla();
        case Phase::mla_output: return finish_mla(layer);
        case Phase::ffn: return ffn_input(layer);
        default:
            return batch_rows ? record_routed(layer, prefill_scratch->ffn, batch_rows)
                              : record_routed(layer, scratch->ffn, 1u);
        }
    }
};

Tp5RootDecoder::Tp5RootDecoder() = default;
Tp5RootDecoder::~Tp5RootDecoder() = default;

KimiFastStatus Tp5RootDecoder::init(const Tp5RootModel& model, const CommV5DevMem& comm, uint32_t max_context) {
    if (state_ || comm.ranks != ranks || comm.rank >= ranks || comm.loopback_mode || !comm.ctl ||
        !comm.decode_send || !comm.decode_recv || !comm.flags || max_context == 0u || max_context > context_limit ||
        model.layers.empty() || model.layers.size() > KIMI_NUM_LAYERS || !model.embed || !model.lm_w || !model.lm_s ||
        !model.final_norm || !model.res_norm || !model.res_proj) return KIMI_FAST_ERR_INVALID_ARG;
    try {
        auto state = std::make_unique<State>(model, comm, max_context);
        const auto status = state->allocate();
        if (status == KIMI_FAST_OK) state_ = std::move(state);
        return status;
    } catch (const std::bad_alloc&) {
        return KIMI_FAST_ERR_OOM;
    }
}

KimiFastStatus Tp5RootDecoder::reset() {
    if (!state_ || state_->phase != State::Phase::idle) return KIMI_FAST_ERR_INVALID_ARG;
    const auto status = state_->clear_cache();
    if (status != KIMI_FAST_OK) state_->phase = State::Phase::failed;
    return status;
}

uint32_t Tp5RootDecoder::length() const { return state_ ? state_->committed : 0u; }

KimiFastStatus Tp5RootDecoder::save_prefix(cudaStream_t stream) {
    return state_ ? state_->copy_prefix(true, state_->committed, stream) : KIMI_FAST_ERR_INVALID_ARG;
}

KimiFastStatus Tp5RootDecoder::restore_prefix(uint32_t length, cudaStream_t stream) {
    return state_ ? state_->copy_prefix(false, length, stream) : KIMI_FAST_ERR_INVALID_ARG;
}

KimiFastStatus Tp5RootDecoder::begin(uint32_t token, cudaStream_t stream, bool sample) {
    if (!state_ || state_->phase != State::Phase::idle || token >= KIMI_VOCAB) return KIMI_FAST_ERR_INVALID_ARG;
    auto& s = *state_;
    if (s.transport_fault()) return KIMI_FAST_ERR_RDMA;
    if (s.committed >= s.capacity) return KIMI_FAST_ERR_OOM;
    s.stream = stream;
    s.sample = sample;
    s.layer_idx = s.bank = s.kda_idx = s.mla_idx = 0u;
    s.batch_rows = s.batch_row = s.layer_initial_bank = 0u;
    *s.h_input = token;
    auto& b = *s.scratch;
    auto status = cudaMemcpyAsync(&b.input, s.h_input, sizeof(token), cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess) {
        status = launch_tp5_embed_gather(s.comm, s.model.embed, b.bank[0], nullptr, &b.input,
                                         1u, b.embedding, &b.owner, stream);
    }
    s.phase = status == cudaSuccess ? State::Phase::attention : State::Phase::failed;
    return cuda_status(status);
}

KimiFastStatus Tp5RootDecoder::begin_prefill(const uint32_t* tokens, uint32_t rows, cudaStream_t stream, bool sample) {
    if (!tokens || rows == 0u || rows > TP5_PREFILL_ROWS || !state_ || state_->phase != State::Phase::idle ||
        !std::all_of(tokens, tokens + rows, [](uint32_t token) { return token < KIMI_VOCAB; })) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (rows == 1u) return begin(tokens[0], stream, sample);
    auto& s = *state_;
    if (s.transport_fault()) return KIMI_FAST_ERR_RDMA;
    if (rows > s.capacity - s.committed) return KIMI_FAST_ERR_OOM;
    s.stream = stream;
    s.sample = sample;
    s.layer_idx = s.bank = s.kda_idx = s.mla_idx = 0u;
    s.batch_row = s.layer_initial_bank = 0u;
    s.batch_rows = rows;
    std::copy_n(tokens, rows, s.h_input);
    auto& b = *s.prefill_scratch;
    auto status = cudaMemcpyAsync(b.input, s.h_input, size_t(rows) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess) {
        status = launch_tp5_embed_gather(s.comm, s.model.embed, b.bank[0], nullptr, b.input, rows,
                                         b.embedding, b.owners, stream);
    }
    s.phase = status == cudaSuccess ? State::Phase::attention : State::Phase::failed;
    return cuda_status(status);
}

KimiFastStatus Tp5RootDecoder::advance(bool& pending) {
    pending = false;
    if (!state_ || state_->phase == State::Phase::idle || state_->phase == State::Phase::failed ||
        state_->phase == State::Phase::result) return KIMI_FAST_ERR_INVALID_ARG;
    const auto status = state_->record();
    if (status != KIMI_FAST_OK) state_->phase = State::Phase::failed;
    else pending = state_->phase != State::Phase::result;
    return status;
}

KimiFastStatus Tp5RootDecoder::finish(uint32_t& next_token) {
    if (!state_ || state_->phase != State::Phase::result) return KIMI_FAST_ERR_INVALID_ARG;
    auto& s = *state_;
    auto status = cuda_status(cudaStreamSynchronize(s.stream));
    if (s.transport_fault()) status = KIMI_FAST_ERR_RDMA;
    uint32_t token = UINT32_MAX;
    if (status == KIMI_FAST_OK && s.sample) {
        status = cuda_status(cudaMemcpy(&token, &s.scratch->result, sizeof(token), cudaMemcpyDeviceToHost));
        if (status == KIMI_FAST_OK && token >= KIMI_VOCAB) status = KIMI_FAST_ERR_FORMAT;
    }
    if (status == KIMI_FAST_OK) {
        next_token = token;
        s.committed += s.batch_rows ? s.batch_rows : 1u;
        s.batch_rows = s.batch_row = 0u;
        s.phase = State::Phase::idle;
    } else {
        s.phase = State::Phase::failed;
    }
    return status;
}

KimiFastStatus Tp5RootDecoder::decode(uint32_t token, uint32_t& next_token, cudaStream_t stream) {
    return run(token, next_token, stream, true);
}

KimiFastStatus Tp5RootDecoder::ingest(uint32_t token, cudaStream_t stream) {
    uint32_t unused;
    return run(token, unused, stream, false);
}

KimiFastStatus Tp5RootDecoder::run(uint32_t token, uint32_t& next_token, cudaStream_t stream, bool sample) {
    return complete(begin(token, stream, sample), next_token);
}

KimiFastStatus Tp5RootDecoder::prefill(const uint32_t* tokens, uint32_t rows, uint32_t& next_token,
                                      cudaStream_t stream, bool sample) {
    return complete(begin_prefill(tokens, rows, stream, sample), next_token);
}

KimiFastStatus Tp5RootDecoder::complete(KimiFastStatus status, uint32_t& next_token) {
    bool pending = status == KIMI_FAST_OK;
    while (pending) status = advance(pending);
    return status == KIMI_FAST_OK ? finish(next_token) : status;
}

}  // namespace kimi
