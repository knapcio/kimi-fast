// seq_irls.hpp — Per-sequence DSpark margin-IRLS acceptance estimators (header-only, host-testable).
//
// Every scheduler sequence slot owns one estimator. Acquire resets the slot to the warm prior for the request's prompt
// length and mode, so a request never inherits calibration from an earlier occupant or a concurrent sequence.
// The engine calls reset() at acquire and select() for every draft and verify.
#pragma once

#include "../dspark_tree/kimi_dspark_tree.h"

#include <cstdint>

namespace kimi::spec_boost {

// The prior kimi_fast_init enables in the DSpark context (dspark_tree_enable_margin_irls(ctx, 1, 1)).
inline DSparkAcceptanceEstimator margin_irls_prior() {
    DSparkAcceptanceEstimator est{};
    dspark_acceptance_estimator_init(&est, 1u, 1u);
    return est;
}

// Every rank receives the same prompt and runs in the same mode.
inline DSparkAcceptanceEstimator margin_irls_prior_for_prompt(uint32_t prompt_tokens, bool turbo = false) {
    DSparkAcceptanceEstimator est{};
    dspark::init_estimator_for_prompt(&est, prompt_tokens, turbo);
    return est;
}

template <uint32_t N>
class SeqIrlsTable {
public:
    SeqIrlsTable() {
        for (auto& e : est_) e = margin_irls_prior();
    }

    // `prompt_tokens` is the full prompt, including a prefix-cache hit.
    void reset(uint32_t sid, uint32_t prompt_tokens, bool turbo) {
        if (sid < N) est_[sid] = margin_irls_prior_for_prompt(prompt_tokens, turbo);
    }

    // Estimator a draft and verify of `sid` use. Null selects the DSpark context's own estimator: the engine-wide
    // scope (per_seq false) or a caller outside the scheduler (the single-session API).
    DSparkAcceptanceEstimator* select(bool per_seq, bool scheduler_backed, uint32_t sid) {
        return (per_seq && scheduler_backed && sid < N) ? &est_[sid] : nullptr;
    }

private:
    DSparkAcceptanceEstimator est_[N];
};

}  // namespace kimi::spec_boost
