// Fixed-size C=1 top-1 path used as the causal prefix of a continuation.
#pragma once
#include "kimi_dspark_tree.h"

#if KIMI_TREE_DEEP_CHAIN
#include "dspark_margin_math.cuh"
#include <algorithm>
namespace kimi::dspark {

// Independent seven-intercept likelihood for observations on the C=1 main chain.
struct DeepFit {
    float slope{}, intercepts[7]{}, info[7][3]{}, grad[7][2]{}, counts[7]{};
    uint32_t total_observations{}, steps_since_refit{}, refits{}, first_refit{};
    uint32_t refit_interval{};
};

void init_deep_fit(DeepFit& fit, uint32_t prompt_tokens);
void observe_deep_step(DeepFit& fit, const DSparkDraftTree& tree, const uint32_t* tokens,
                       const uint32_t* path, uint32_t n, uint32_t bonus, uint32_t sam_mask);
void deep_build_prior(float (&prior)[4]);
void deep_builder_limits(uint32_t& rows, uint32_t& depth, float& survival);
KimiFastStatus continue_chain(DSparkTreeCtx* ctx, const DeepFit& fit, uint32_t depth,
                              DSparkDraftTree& chain, cudaStream_t stream);
void expect_continuation_taps(DSparkTreeCtx* ctx);
bool check_suffix(DSparkTreeCtx* ctx, const DeepFit& fit, const DSparkDraftTree& chain, cudaStream_t stream);

inline float deep_intercept(const DeepFit& fit, uint32_t depth) {
    return fit.intercepts[depth < 6u ? depth : 6u];
}

inline void copy_chain_node(DSparkDraftTree& chain, uint32_t i, const DSparkDraftTree& src, uint32_t j, float probability) {
    chain.tokens[i] = src.tokens[j];
    chain.parents[i] = int32_t(i) - 1;
    chain.depths[i] = i;
    chain.ancestor_mask[i] = (2u << i) - 1u;
    chain.draft_prob[i] = probability;
    chain.path_prob[i] = i ? chain.path_prob[i - 1] * chain.draft_prob[i] : 1.f;
    if (i) chain.expected_accepted += chain.path_prob[i];
    chain.parent_top1_tok[i] = src.parent_top1_tok[j];
    chain.parent_margin[i] = src.parent_margin[j];
    chain.parent_feature[i] = src.parent_feature[j];
    chain.parent_cal_prob[i] = src.parent_cal_prob[j];
}

inline bool deep_chain_prefix(const DSparkDraftTree& first, uint32_t block, const DeepFit& fit,
                              float threshold, DSparkDraftTree& chain) {
    if (!block || block > DSPARK_BLOCK_SIZE || first.num_nodes <= block ||
        first.num_nodes > DSPARK_MAX_TREE_NODES) return false;
    uint32_t parent = 0;
    float survival = 1.f;
    chain = {};
    chain.root_kv_len = first.root_kv_len;
    chain.beam_passes_used = first.beam_passes_used;
    copy_chain_node(chain, 0, first, 0, first.draft_prob[0]);
    for (uint32_t d = 0; d < block; ++d) {
        if (!(first.parent_cal_prob[parent] > 0.f && first.parent_cal_prob[parent] <= 1.f) ||
            !isfinite(first.parent_feature[parent])) return false;
        const float q = dspark_irls_predict_raw(first.parent_feature[parent], 0u, fit.slope,
                                                &fit.intercepts[d < 6u ? d : 6u]);
        survival *= q;
        uint32_t child = parent + 1;
        while (child < first.num_nodes && (first.parents[child] != int32_t(parent) ||
               first.tokens[child] != first.parent_top1_tok[parent])) ++child;
        if (child == first.num_nodes) return false;
        chain.step_conf[d] = q;
        copy_chain_node(chain, d + 1u, first, child, std::clamp(q, 1e-4f, 0.9999f));
        chain.parent_cal_prob[d] = q;
        parent = child;
    }
    chain.num_nodes = block + 1;
    return survival >= threshold;
}

}  // namespace kimi::dspark
#endif
