#pragma once
#include "decode_l2_prefetch.h"
#include "decode_pipeline_layout.h"
#include "kimi_loader.h"
#include "kimi_turbo.cuh"

namespace kimi::decode_l2 {

inline Range weight_rows(const uint8_t* key, uint32_t first, uint32_t rows) {
    if (!key) return {};
    const void* p = key + size_t(first) * KIMI_HIDDEN;
    uint32_t bytes = rows * KIMI_HIDDEN;
    turbo_l2_prefetch_target(p, bytes);
    return {p, bytes};
}

inline Plan attention_plan(const LoadedLayer& layer, uint32_t rank, bool sharded, bool v7, uint32_t budget) {
    Plan plan{};
    if (layer.is_mla) {
        const auto shard = MlaInputShard::for_rank(rank, v7);
        plan.append(weight_rows(layer.w_qa, sharded ? rank * shard.qa_cols : 0u, sharded ? shard.qa_cols : 1536u));
        plan.append(weight_rows(layer.w_kva, sharded ? shard.kv_begin : 0u, sharded ? shard.kv_cols : 576u));
        plan.append(weight_rows(layer.w_g, 0, 2048));
        plan.append(weight_rows(layer.w_idx_wk, 0, 128));
    } else {
        plan.append(weight_rows(layer.w_qkvg, 0, 8192));
        plan.append(weight_rows(layer.w_fa, 0, 128));
        plan.append(weight_rows(layer.w_b, 0, 16));
    }
    plan.configure(budget);
    return plan;
}

}  // namespace kimi::decode_l2
