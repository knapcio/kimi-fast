// dspark_margin_math.cuh — Shared host/device math for DSpark Top-2 Logit Margin + IRLS calibration.
//
// Feature (exact Owen spark-ds41f form):
//   head_feat = clamp(logit(clamp(raw_conf_prob, 1e-6, 1 - 1e-6)), -40, 40)
//   margin    = clamp(isnan(raw_margin) ? 0 : raw_margin, 0, 64)
//   feature   = clamp(head_feat + 2.0 * log1p(margin), -40, 40)
//   p_cal     = sigmoid(slope * feature + intercepts[min(depth, 4)])
#pragma once

#include <math.h>
#include <stdint.h>
#include "kimi_dspark_tree.h"

#ifdef __CUDACC__
#define DSPARK_HD __host__ __device__ __forceinline__
#else
#define DSPARK_HD static inline
#endif

// Maps a raw confidence-head logit to [DSPARK_CONF_EPS, 1 - DSPARK_CONF_EPS] when finite,
// or -1.0f sentinel when non-finite, so extreme finite logits (e.g. -100) never underflow to 0.0f.
DSPARK_HD float dspark_conf_sigmoid(float logit) {
    if (!isfinite(logit)) return -1.0f;
    float p = 1.0f / (1.0f + expf(-logit));
    if (!(p > DSPARK_CONF_EPS)) p = DSPARK_CONF_EPS;
    const float p_hi = 1.0f - DSPARK_CONF_EPS;
    if (p > p_hi) p = p_hi;
    return p;
}

// Sanitizes a raw logit margin: NaN, -inf, or <= 0 -> 0.0f; > MARGIN_CAP -> MARGIN_CAP.
DSPARK_HD float dspark_sanitize_margin(float raw_margin) {
    if (!(raw_margin > 0.0f)) return 0.0f;
    return (raw_margin > DSPARK_MARGIN_CAP) ? DSPARK_MARGIN_CAP : raw_margin;
}

// Extracts top-2 logit margin from sorted top-1 and top-2 shortlist logits.
// Sentinel <= -1e30f indicates an absent candidate (single valid candidate saturates to MARGIN_CAP).
DSPARK_HD float dspark_extract_top2_margin(float top1_logit, float top2_logit) {
    if (!(top1_logit > -1e30f)) return 0.0f;
    if (!(top2_logit > -1e30f)) return DSPARK_MARGIN_CAP;
    return dspark_sanitize_margin(top1_logit - top2_logit);
}

// Computes clamp(clamp(logit(clamp(raw_conf_prob, eps, 1-eps)), -40, 40) + 2*log1p(margin), -40, 40).
DSPARK_HD float dspark_margin_feature(float raw_conf_prob, float raw_margin) {
    float p = (raw_conf_prob > DSPARK_CONF_EPS) ? raw_conf_prob : DSPARK_CONF_EPS;
    const float p_hi = 1.0f - DSPARK_CONF_EPS;
    if (p > p_hi) p = p_hi;
    float head_feat = logf(p / (1.0f - p));
    if (head_feat < -DSPARK_MAX_LOG_ODDS) head_feat = -DSPARK_MAX_LOG_ODDS;
    if (head_feat >  DSPARK_MAX_LOG_ODDS) head_feat =  DSPARK_MAX_LOG_ODDS;
    const float m = dspark_sanitize_margin(raw_margin);
    float feat = head_feat + DSPARK_MARGIN_GAIN * log1pf(m);
    if (feat < -DSPARK_MAX_LOG_ODDS) feat = -DSPARK_MAX_LOG_ODDS;
    if (feat >  DSPARK_MAX_LOG_ODDS) feat =  DSPARK_MAX_LOG_ODDS;
    return feat;
}

// Evaluates sigmoid(slope * feature + intercepts[min(depth, DSPARK_IRLS_NUM_BINS - 1)]),
// clamped strictly inside [DSPARK_CONF_EPS, 1 - DSPARK_CONF_EPS] so extreme log-odds never
// round to 0.0f or 1.0f and stay distinguishable from uninitialized/sentinel parent rows.
DSPARK_HD float dspark_irls_predict_raw(float feature, uint32_t depth,
                                        float slope, const float* intercepts) {
    const uint32_t bin = (depth < DSPARK_IRLS_NUM_BINS) ? depth : (DSPARK_IRLS_NUM_BINS - 1u);
    const float z = slope * feature + intercepts[bin];
    float p = 1.0f / (1.0f + expf(-z));
    if (!(p > DSPARK_CONF_EPS)) p = DSPARK_CONF_EPS;
    const float p_hi = 1.0f - DSPARK_CONF_EPS;
    if (p > p_hi) p = p_hi;
    return p;
}

#if KIMI_TREE_DEEP_CHAIN
DSPARK_HD bool dspark_on_top1_chain(const DSparkDraftTree& tree, uint32_t node) {
    while (node) {
        const uint32_t parent = uint32_t(tree.parents[node]);
        if (parent >= node || tree.parent_top1_tok[parent] != tree.tokens[node]) return false;
        node = parent;
    }
    return true;
}
#endif

#undef DSPARK_HD
