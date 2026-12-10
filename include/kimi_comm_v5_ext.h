// kimi_comm_v5_ext.h — Kimi-specific Collectives built on comm_v5's Exact Parity/Epoch/Slot Protocol
//   1. Output-row TP6 up_proj AllGather + Fused (prefix + up + shared_f32) Residual Add (M <= 256!)
//   2. Uneven Vocab (163,840) Distributed Argmax AllGather (active rows only, 0-spill!)
//   3. TP6 DSpark Top-256 Vocab Shortlist AllGather + Exact Global Top-256 + Global LSE Merge!
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "kimi_fast.h"
#include "kimi_dspark_shortlist.h"
#include "../comm_v5/kimi_comm_v5.h"

namespace kimi {

// Output-row TP6 up_proj AllGather ([1216x2, 1184x4] = 7168) + fused residual add:
//   dst_prefix[r, gc] = bf16(dst_prefix[r, gc] + up_rk[r, c] + ms_full_f32[r, 3584 + gc])
// Supports decode (d_state != nullptr, M <= 16) AND prefill slices (d_state == nullptr, M <= 256)!
void launch_comm_v5_up_allgather_add_residual_f32(
    const CommV5DevMem& mem,
    const __nv_bfloat16* local_up_bf16,  // [M, up_count]
    uint32_t up_count,                   // 1216 (r<2) or 1184 (r>=2)
    const float* ms_full_f32,            // [M, 10752] (shared_f32 starts at +3584)
    __nv_bfloat16* dst_prefix,           // [M, 7168]
    const KimiStepState* d_state,
    uint32_t explicit_m,
    uint32_t slot,                       // COMM_V5_SLOT_UP_AG (3)
    cudaStream_t stream,
    int split_shared = -1);

// Distributed Uneven Vocab Argmax AllGather (8 B/row: {val, id}) on COMM_V5_SLOT_ARGMAX_AG (4)
void launch_comm_v5_argmax_allgather(
    const CommV5DevMem& mem,
    const float* local_val,              // [M]
    const uint32_t* local_id,            // [M]
    const KimiStepState* d_state,
    uint32_t explicit_m,
    uint32_t* out_global_id,             // [M]
    uint32_t slot,                       // COMM_V5_SLOT_ARGMAX_AG (4)
    cudaStream_t stream);

// Distributed Uneven Vocab Exact FP64 Gumbel-Max Argmax AllGather (16 B/row: {double score, uint32 id})
void launch_comm_v5_argmax_f64_allgather(
    const CommV5DevMem& mem,
    const void* local_pairs_f64,         // [M] KimiLmHeadArgmaxPairF64 ({double score, uint32_t global_id, uint32_t _pad})
    const KimiStepState* d_state,
    uint32_t explicit_m,
    uint32_t* out_global_id,             // [M]
    uint32_t slot,                       // COMM_V5_SLOT_ARGMAX_AG (4)
    cudaStream_t stream);

// TP6 DSpark Top-256 Vocab Shortlist AllGather + Exact Global Top-256 + Global LSE Merge
// on COMM_V5_SLOT_AUX (5)! (M_blk=7 -> 14,448 B <= 22 KiB -> SINGLE RAIL!)
void launch_comm_v5_shortlist_merge(
    const CommV5DevMem& mem,
    uint32_t* d_short_ids,               // [M_blk, 256] in/out
    float* d_short_vals,                 // [M_blk, 256] in/out
    float* d_short_lse,                  // [M_blk] in/out
    uint32_t M_blk,
    uint32_t slot,                       // COMM_V5_SLOT_AUX (5)
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
    shortlist::CheckCounters* check,
#endif
    cudaStream_t stream);

// Opt-in Exact Top-20 Logprobs Shard AllGather on COMM_V5_SLOT_AUX (5):
// Gathers [num_rows] KimiLogprobShard (192 B/row <= 3,072 B -> SINGLE RAIL!) into [world, num_rows].
void launch_comm_v5_logprobs_allgather(
    const CommV5DevMem& mem,
    const void* d_local_shards,          // [num_rows] KimiLogprobShard
    void* d_out_all_shards,              // [world, num_rows] KimiLogprobShard (nullable on followers)
    uint32_t num_rows,                   // 1..KIMI_MAX_DECODE_M (16)
    uint32_t slot,                       // COMM_V5_SLOT_AUX (5)
    cudaStream_t stream);

// 6-Way Sharded 1M-4M Exact BF16 KV Split-KV Partial AllGather (32.125 KiB/row/rank!)
// Gathers per-rank (d_local_acc [M, 16, 512], d_local_ml [M, 16, 2]) into AllGather layout:
//   d_out_rank_acc [world_size, M, 16, 512] FP32
//   d_out_rank_ml  [world_size, M, 16, 2]   FP32
// Ready directly for ctx_v6_sharded_mla_merge_f32(..., row_major_ranks = 0)!
void launch_comm_v5_mla_partial_allgather(
    const CommV5DevMem& mem,
    const float* d_local_acc,            // [M, 16, 512] FP32
    const float* d_local_ml,             // [M, 16, 2]   FP32
    float* d_out_rank_acc,               // [world, M, 16, 512] FP32
    float* d_out_rank_ml,                // [world, M, 16, 2]   FP32
    uint32_t M,
    uint32_t slot,                       // COMM_V5_SLOT_AUX (5)
    cudaStream_t stream);

// 6-Way Sharded Exact DSA Top-2048 AllGather -> ready directly for ctx_v6_dsa_merge_ranks_topk!
// Packs [M, keep_k] (scores, pos, slots) + [M] counts (<= 384 KiB for M=16, keep_k=2048)
// and unpacks into [M, world, keep_k] + [M, world].
void launch_comm_v5_dsa_topk_allgather(
    const CommV5DevMem& mem,
    const float* d_local_scores,         // [M, keep_k]
    const uint32_t* d_local_pos,         // [M, keep_k]
    const uint32_t* d_local_slots,       // [M, keep_k]
    const uint32_t* d_local_counts,      // [M]
    uint32_t M,
    uint32_t keep_k,                     // <= 2048
    float* d_out_rank_scores,            // [M, world, keep_k]
    uint32_t* d_out_rank_pos,            // [M, world, keep_k]
    uint32_t* d_out_rank_slots,          // [M, world, keep_k]
    uint32_t* d_out_rank_counts,         // [M, world]
    uint32_t slot,                       // COMM_V5_SLOT_AUX (5)
    cudaStream_t stream);

// 6-Way Sharded Zero-Head-Mixing Selected-KV AllGather!
// Gathers exact shared 576-BF16 latent KV vectors (1,152 B/key, shared across all 96 TP heads)
// for one row's `max_keys` selected slots (`<= keep_k`, committed pages owned across ranks 0..world-1
// + replicated causal staged slots) into `d_out_row_kv[0..cnt-1, 576]` (bit-exact uint4 copy!).
// Each rank then attends ONLY its own 16 TP heads via ctx_v6_mla_attend_gathered -> 0 head mixing!
void launch_comm_v5_kv_select_allgather_row(
    const CommV5DevMem& mem,
    const __nv_bfloat16* d_mla_layer_base,  // strided sched_v7 MLA layer base
    uint64_t kv_page_stride_elems,          // num_mla_layers * 256 * 576
    uint32_t max_local_pages,
    const uint32_t* d_global_pages,         // [max_logical_pages] global phys page ID (identical across ranks)
    uint32_t num_logical_pages,
    const __nv_bfloat16* d_stage_mla,       // [staged_count, 576] replicated staged KV (nullable if no staged)
    uint32_t staged_count,
    const uint32_t* d_row_slots,            // [keep_k] selected logical/staged slots (identical across ranks)
    const uint32_t* d_row_count,            // [1] device valid count (or nullptr -> use max_keys)
    uint32_t max_keys,                      // host upper bound on keys to exchange (<= keep_k)
    __nv_bfloat16* d_out_row_kv,            // [keep_k, 576] contiguous gathered BF16 KV
    uint32_t slot,                          // COMM_V5_SLOT_AUX (5)
    cudaStream_t stream);

// Zero-cost conversion of kimi::RouterCand / kimi_v5::RouterCand <-> CommV5RouterCand (12 B):
// Both kimi::RouterCand and CommV5RouterCand have identical layout {float biased, float sig, uint32_t id}!
static_assert(sizeof(CommV5RouterCand) == 12u, "CommV5RouterCand size mismatch");

// Build the exact Kimi TP6 down_proj + router descriptor ([608x4, 576x2] = 3584, route_scale = 1.0f!)
inline CommV5DownRouterDesc make_kimi_tp6_down_router_desc(uint32_t world_size) {
    CommV5DownRouterDesc d{};
    uint32_t off = 0u;
    for (uint32_t r = 0u; r < world_size && r < COMM_V5_MAX_RANKS; r++) {
        uint32_t c = (world_size == 6u) ? ((r < 4u) ? 608u : 576u) : (KIMI_ROUTED_HIDDEN / world_size);
        d.down_offs[r] = off;
        d.down_cols[r] = c;
        off += c;
    }
    d.total_down_cols = off;
    d.top_k           = KIMI_TOP_K;
    d.route_scale     = KIMI_ROUTE_SCALE;  // 1.0f exact Kimi-K3.1-Pro!
    return d;
}

}  // namespace kimi
