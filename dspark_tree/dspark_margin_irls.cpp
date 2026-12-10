// dspark_margin_irls.cpp — Warm-started 6-parameter Arrowhead Damped Newton-IRLS acceptance
// estimator for DSpark Top-2 Logit Margin + Confidence Head calibration.
//
// Model (1 shared slope + 5 depth intercepts = 6 parameters):
//   f(p_head, margin) = clamp(logit(clamp(p_head, 1e-6, 1-1e-6)) + 2 * log1p(clamp(margin, 0, 64)), -40, 40)
//   P(accept top1 | f, d) = sigmoid(slope * f + intercepts[min(d, 4)])
//
// Each refit solves the (1 + 5) x (1 + 5) arrowhead normal equations (X^T W X + L2 * I) delta = X^T (y - p)
// in closed-form O(K) FP64 arithmetic with observation-count damping n / (n + 50), trust-region clamp
// |delta| <= 1.0, and exponential Fisher curvature retention (0.75) to damp alternating regime swings
// without erasing curvature. Strictly deterministic and lossless (KL = 0.0: target verifies every draft).
#include "kimi_dspark_tree.h"
#include "dspark_margin_math.cuh"
#include "deep_chain.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace {

constexpr float kWarmMarginIntercepts[DSPARK_IRLS_NUM_BINS] = {
    DSPARK_WARM_MARGIN_B0, DSPARK_WARM_MARGIN_B1, DSPARK_WARM_MARGIN_B2, DSPARK_WARM_MARGIN_B3, DSPARK_WARM_MARGIN_B4
};

constexpr float kWarmMarginShortIntercepts[DSPARK_IRLS_NUM_BINS] = {
    DSPARK_WARM_MARGIN_SHORT_B0, DSPARK_WARM_MARGIN_SHORT_B1, DSPARK_WARM_MARGIN_SHORT_B2,
    DSPARK_WARM_MARGIN_SHORT_B3, DSPARK_WARM_MARGIN_SHORT_B4
};

constexpr auto kRawShortPrior = (KIMI_IRLS_SHORT_PRIOR);
static_assert(std::is_integral<decltype(kRawShortPrior)>::value && (kRawShortPrior == 0 || kRawShortPrior == 1),
              "KIMI_IRLS_SHORT_PRIOR must be the integer constant 0 or 1");
constexpr auto kRawFirstRefit = (KIMI_IRLS_FIRST_REFIT);
static_assert(std::is_integral<decltype(kRawFirstRefit)>::value &&
                  (kRawFirstRefit == 0 || (kRawFirstRefit >= int64_t(DSPARK_IRLS_FIRST_REFIT_MIN_OBS) &&
                                           kRawFirstRefit < int64_t(DSPARK_IRLS_REFIT_INTERVAL))),
              "KIMI_IRLS_FIRST_REFIT must be 0 or within DSPARK_IRLS_FIRST_REFIT_MIN_OBS .. DSPARK_IRLS_REFIT_INTERVAL - 1");
constexpr uint32_t kShortPrior = uint32_t(kRawShortPrior);
constexpr uint32_t kFirstRefit = uint32_t(kRawFirstRefit);

constexpr float kWarmHeadIntercepts[DSPARK_IRLS_NUM_BINS] = {
    -0.52f, -0.64f, -0.96f, -0.85f, -0.74f
};

inline uint32_t depth_to_bin(uint32_t depth) {
    return (depth < DSPARK_IRLS_NUM_BINS) ? depth : (DSPARK_IRLS_NUM_BINS - 1u);
}

template<class Fit>
inline void accumulate_obs_f64(Fit* est, uint32_t bin,
                               double feature, double pred_f64, uint32_t accepted) {
    const double f = std::min(std::max(feature, -double(DSPARK_MAX_LOG_ODDS)), double(DSPARK_MAX_LOG_ODDS));
    const double p = std::min(std::max(pred_f64, 1e-12), 1.0 - 1e-12);
    const double y = accepted ? 1.0 : 0.0;
    const double w = p * (1.0 - p);
    const double resid = y - p;

    est->info[bin][0] = float(double(est->info[bin][0]) + w * f * f);
    est->info[bin][1] = float(double(est->info[bin][1]) + w * f);
    est->info[bin][2] = float(double(est->info[bin][2]) + w);
    est->grad[bin][0] = float(double(est->grad[bin][0]) + resid * f);
    est->grad[bin][1] = float(double(est->grad[bin][1]) + resid);
    est->counts[bin]  = float(double(est->counts[bin]) + 1.0);
    est->total_observations++;
}

template<class Fit>
uint32_t refit(Fit* est) {
    if (!est) return 0u;

    constexpr uint32_t K = sizeof(est->intercepts) / sizeof(float);
    const double l2      = double(DSPARK_IRLS_L2);
    const double damping = double(DSPARK_IRLS_DAMPING);
    const double max_stp = double(DSPARK_IRLS_MAX_STEP);

    double a_sum = l2;
    double g0_sum = 0.0;
    double total_n = 0.0;
    double shrink_sum = 0.0;
    double coupling_sum = 0.0;
    double c_reg[K];

    for (uint32_t k = 0u; k < K; k++) {
        const double ak  = double(est->info[k][0]);
        const double bk  = double(est->info[k][1]);
        const double ck  = double(est->info[k][2]) + l2;
        const double g0k = double(est->grad[k][0]);
        const double g1k = double(est->grad[k][1]);
        c_reg[k] = ck;
        a_sum += ak;
        g0_sum += g0k;
        total_n += double(est->counts[k]);
        shrink_sum += (bk * bk) / ck;
        coupling_sum += (bk * g1k) / ck;
    }

    const double denom = a_sum - shrink_sum;
    double step_w = (denom > 1e-12) ? ((g0_sum - coupling_sum) / denom) : 0.0;
    if (total_n > 0.0) {
        step_w *= total_n / (total_n + damping);
    } else {
        step_w = 0.0;
    }

    const double w_cur = double(est->slope);
    if (!std::isfinite(step_w)) step_w = 0.0;
    step_w = std::min(std::max(step_w, -max_stp), max_stp);
    const double new_w = std::min(std::max(w_cur + step_w, 0.0), double(DSPARK_IRLS_MAX_SLOPE));
    const double applied_dw = new_w - w_cur;
    est->slope = float(new_w);

    for (uint32_t k = 0u; k < K; k++) {
        const double bk  = double(est->info[k][1]);
        const double g1k = double(est->grad[k][1]);
        const double nk  = double(est->counts[k]);

        // Back-substitute the bounded applied slope delta (not the unclamped step_w).
        double step_b = (g1k - bk * applied_dw) / c_reg[k];
        if (nk > 0.0) {
            step_b *= nk / (nk + damping);
        } else {
            step_b = 0.0;
        }
        if (!std::isfinite(step_b)) step_b = 0.0;
        step_b = std::min(std::max(step_b, -max_stp), max_stp);
        const double new_b = std::min(
            std::max(double(est->intercepts[k]) + step_b, -double(DSPARK_IRLS_MAX_INTERCEPT)),
            double(DSPARK_IRLS_MAX_INTERCEPT));
        est->intercepts[k] = float(new_b);

        // Retain exponentially decayed raw Fisher curvature; zero consumed gradients.
        est->info[k][0] *= DSPARK_IRLS_INFO_RETENTION;
        est->info[k][1] *= DSPARK_IRLS_INFO_RETENTION;
        est->info[k][2] *= DSPARK_IRLS_INFO_RETENTION;
        est->grad[k][0]  = 0.0f;
        est->grad[k][1]  = 0.0f;
        est->counts[k]  *= DSPARK_IRLS_INFO_RETENTION;
    }

    est->steps_since_refit = 0u;
    est->refits++;
    return 1u;
}

}  // namespace

void dspark_acceptance_estimator_build_prior(DSparkEstimatorBuildPrior* out) {
    if (!out) return;
    out->margin_slope = DSPARK_WARM_MARGIN_SLOPE;
    for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) out->margin_intercepts[k] = kWarmMarginIntercepts[k];
    out->refit_interval = DSPARK_IRLS_REFIT_INTERVAL;
    out->warm_counts    = DSPARK_IRLS_WARM_COUNTS;
    out->warm_curvature = DSPARK_IRLS_WARM_CURVATURE;
    out->first_refit    = kFirstRefit;
    out->short_prior    = kShortPrior;
    out->short_prompt_tokens = DSPARK_WARM_SHORT_PROMPT_TOKENS;
    out->short_margin_slope  = DSPARK_WARM_MARGIN_SHORT_SLOPE;
    for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) out->short_margin_intercepts[k] = kWarmMarginShortIntercepts[k];
}

void kimi::dspark::init_estimator(
    DSparkAcceptanceEstimator* est,
    uint32_t warm_start,
    uint32_t with_margin,
    bool turbo)
{
    if (!est) return;
    std::memset(est, 0, sizeof(*est));
    est->refit_interval = DSPARK_IRLS_REFIT_INTERVAL;
    est->first_refit    = turbo ? 0u : kFirstRefit;
    est->warm_started   = warm_start ? 1u : 0u;
    est->with_margin    = with_margin ? 1u : 0u;

    if (warm_start) {
        est->slope = with_margin ? DSPARK_WARM_MARGIN_SLOPE : DSPARK_WARM_HEAD_SLOPE;
        const float* priors = with_margin ? kWarmMarginIntercepts : kWarmHeadIntercepts;
        const float a_prior = (DSPARK_IRLS_WARM_CURVATURE * 4.0f) / float(DSPARK_IRLS_NUM_BINS);
        for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) {
            est->intercepts[k] = priors[k];
            est->info[k][0]    = a_prior;
            est->info[k][1]    = 0.0f;
            est->info[k][2]    = DSPARK_IRLS_WARM_CURVATURE;
            est->grad[k][0]    = 0.0f;
            est->grad[k][1]    = 0.0f;
            est->counts[k]     = DSPARK_IRLS_WARM_COUNTS;
        }
    } else {
        est->slope = DSPARK_WARM_HEAD_SLOPE;
    }
}

void kimi::dspark::init_estimator_for_prompt(DSparkAcceptanceEstimator* est, uint32_t prompt_tokens, bool turbo) {
    init_estimator(est, 1u, 1u, turbo);
    if (!est || !dspark_warm_prior_is_short(prompt_tokens, !turbo && kShortPrior)) return;
    est->slope = DSPARK_WARM_MARGIN_SHORT_SLOPE;
    for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) est->intercepts[k] = kWarmMarginShortIntercepts[k];
}

extern "C" {

void dspark_acceptance_estimator_init(
    DSparkAcceptanceEstimator* est,
    uint32_t warm_start,
    uint32_t with_margin)
{
    kimi::dspark::init_estimator(est, warm_start, with_margin, false);
}

void dspark_acceptance_estimator_init_for_prompt(
    DSparkAcceptanceEstimator* est,
    uint32_t prompt_tokens)
{
    kimi::dspark::init_estimator_for_prompt(est, prompt_tokens, false);
}

float dspark_acceptance_estimator_predict(
    const DSparkAcceptanceEstimator* est,
    float feature,
    uint32_t depth)
{
    if (!est || !std::isfinite(feature)) return 0.5f;
    const float f = std::min(std::max(feature, -DSPARK_MAX_LOG_ODDS), DSPARK_MAX_LOG_ODDS);
    return dspark_irls_predict_raw(f, depth, est->slope, est->intercepts);
}

void dspark_acceptance_estimator_accumulate_obs(
    DSparkAcceptanceEstimator* est,
    uint32_t depth,
    float feature,
    float pred,
    uint32_t accepted)
{
    if (!est || !std::isfinite(feature) || !std::isfinite(pred)) return;
    if (!(pred >= 0.0f && pred <= 1.0f)) return;
    accumulate_obs_f64(est, depth_to_bin(depth), double(feature), double(pred), accepted);
}

uint32_t dspark_acceptance_estimator_refit(DSparkAcceptanceEstimator* est) {
    return refit(est);
}

uint32_t dspark_acceptance_estimator_observe_tree(
    DSparkAcceptanceEstimator* est,
    const DSparkDraftTree* tree,
    const uint32_t* acc_draft,
    const uint32_t* acc_path,
    uint32_t n_draft,
    uint32_t bonus_token,
    uint32_t sam_node_mask)
{
    if (!est || !tree || !acc_path || tree->num_nodes == 0u || tree->num_nodes > DSPARK_MAX_TREE_NODES) {
        return 0u;
    }
    if (n_draft > 0u && !acc_draft) return 0u;

    const uint32_t path_len = std::min(n_draft + 1u, DSPARK_MAX_TREE_NODES);
    uint32_t observed = 0u;
#if DSPARK_IRLS_OBS_LOG
    // One line per verified step with every observation fed to the estimator (depth:feature:accepted), preceded
    // by the estimator's observation count before the step (0 marks a freshly reset estimator), for offline
    // replay of prior and refit-interval variants.
    char obs_buf[768];
    int obs_len = std::snprintf(obs_buf, sizeof(obs_buf), "P2OBS obs0=%u", est->total_observations);
#endif
    for (uint32_t k = 0u; k < path_len; k++) {
        const uint32_t p = acc_path[k];
        if (p >= tree->num_nodes || p >= DSPARK_MAX_TREE_NODES) break;
        if ((sam_node_mask & (1u << p)) != 0u) continue;

        const float pred = tree->parent_cal_prob[p];
        const float feat = tree->parent_feature[p];
        const uint32_t top1_tok = tree->parent_top1_tok[p];
        // Accept any positive finite probability including FP32-saturated 1.0f (0.0f / -1.0f are sentinels).
        if (!(pred > 0.0f && pred <= 1.0f) || !std::isfinite(feat) || top1_tok >= DSPARK_VOCAB) {
            continue;
        }
        const uint32_t tgt_tok = (k < n_draft) ? acc_draft[k] : bonus_token;
        const uint32_t accepted = (tgt_tok == top1_tok) ? 1u : 0u;
        // Recompute prediction in FP64 from (feature, depth) so FP32-saturated rows stay exact & learnable.
        const uint32_t bin = depth_to_bin(tree->depths[p]);
        const double f64 = std::min(std::max(double(feat), -double(DSPARK_MAX_LOG_ODDS)), double(DSPARK_MAX_LOG_ODDS));
        const double z64 = double(est->slope) * f64 + double(est->intercepts[bin]);
        const double p64 = 1.0 / (1.0 + std::exp(-z64));
        accumulate_obs_f64(est, bin, f64, p64, accepted);
        observed++;
#if DSPARK_IRLS_OBS_LOG
        if (obs_len > 0 && size_t(obs_len) < sizeof(obs_buf)) {
            obs_len += std::snprintf(obs_buf + obs_len, sizeof(obs_buf) - size_t(obs_len), " %u:%.6g:%u",
                                     tree->depths[p], f64, accepted);
        }
#endif
    }
#if DSPARK_IRLS_OBS_LOG
    std::fprintf(stderr, "%s\n", obs_buf);
#endif
    return observed;
}

uint32_t dspark_acceptance_estimator_step_end(DSparkAcceptanceEstimator* est) {
    if (!est) return 0u;
    const uint32_t interval = (est->refit_interval > 0u) ? est->refit_interval : DSPARK_IRLS_REFIT_INTERVAL;
    est->steps_since_refit++;
    const bool early = est->refits == 0u && est->first_refit > 0u && est->first_refit < interval &&
                       est->steps_since_refit >= est->first_refit &&
                       est->total_observations >= DSPARK_IRLS_FIRST_REFIT_MIN_OBS;
    if (!early && est->steps_since_refit < interval) return 0u;
    return dspark_acceptance_estimator_refit(est);
}

uint32_t dspark_acceptance_estimator_observe_step(
    DSparkAcceptanceEstimator* est,
    const DSparkDraftTree* tree,
    const uint32_t* acc_draft,
    const uint32_t* acc_path,
    uint32_t n_draft,
    uint32_t bonus_token,
    uint32_t sam_node_mask)
{
    const uint32_t observed = dspark_acceptance_estimator_observe_tree(
        est, tree, acc_draft, acc_path, n_draft, bonus_token, sam_node_mask);
    if (observed > 0u) dspark_acceptance_estimator_step_end(est);
    return observed;
}

}  // extern "C"

#if KIMI_TREE_DEEP_CHAIN
namespace kimi::dspark {
void deep_build_prior(float (&prior)[4]) {
    const float values[] = {KIMI_TREE_DEEP_CHAIN_B3, KIMI_TREE_DEEP_CHAIN_B4,
                            KIMI_TREE_DEEP_CHAIN_B5, KIMI_TREE_DEEP_CHAIN_B6};
    std::copy_n(values, 4, prior);
}

void init_deep_fit(DeepFit& fit, uint32_t prompt_tokens) {
    DSparkAcceptanceEstimator seed{};
    dspark_acceptance_estimator_init_for_prompt(&seed, prompt_tokens);
    fit = {};
    fit.slope = seed.slope;
    fit.first_refit = seed.first_refit;
    fit.refit_interval = seed.refit_interval;
    std::copy_n(seed.intercepts, 3, fit.intercepts);
    float prior[4];
    deep_build_prior(prior);
    std::copy_n(prior, 4, fit.intercepts + 3);
    for (unsigned i = 0; i < 7; ++i) {
        fit.counts[i] = DSPARK_IRLS_WARM_COUNTS;
        fit.info[i][0] = DSPARK_IRLS_WARM_CURVATURE * 4.f / 7.f;
        fit.info[i][2] = DSPARK_IRLS_WARM_CURVATURE;
    }
}

void observe_deep_step(DeepFit& fit, const DSparkDraftTree& tree, const uint32_t* tokens,
                       const uint32_t* path, uint32_t n, uint32_t bonus, uint32_t sam_mask) {
    const auto before = fit.total_observations;
    for (unsigned i = 0; i <= n && i < DSPARK_MAX_TREE_NODES; ++i) {
        const auto p = path[i];
        if (p >= tree.num_nodes || p >= DSPARK_MAX_TREE_NODES || !dspark_on_top1_chain(tree, p)) break;
        if ((sam_mask >> p & 1u) || !(tree.parent_cal_prob[p] > 0.f && tree.parent_cal_prob[p] <= 1.f) ||
            tree.parent_top1_tok[p] >= DSPARK_VOCAB || !std::isfinite(tree.parent_feature[p])) continue;
        const unsigned bin = std::min(tree.depths[p], 6u);
        const double f = tree.parent_feature[p];
        const double q = 1. / (1. + std::exp(-(fit.slope * f + fit.intercepts[bin])));
        accumulate_obs_f64(&fit, bin, f, q, (i < n ? tokens[i] : bonus) == tree.parent_top1_tok[p]);
    }
    if (fit.total_observations == before) return;
    ++fit.steps_since_refit;
    if (fit.steps_since_refit >= fit.refit_interval ||
        (!fit.refits && fit.first_refit && fit.steps_since_refit >= fit.first_refit &&
         fit.total_observations >= DSPARK_IRLS_FIRST_REFIT_MIN_OBS)) refit(&fit);
}
}  // namespace kimi::dspark
#endif
