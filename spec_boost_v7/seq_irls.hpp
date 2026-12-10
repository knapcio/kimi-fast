// seq_irls.hpp — Per-sequence DSpark margin-IRLS acceptance estimators (header-only, host-testable).
//
// Every scheduler sequence slot owns one estimator. Acquire resets the slot to the warm prior for the request's prompt
// length (the short-prompt prior of a KIMI_IRLS_SHORT_PRIOR=1 build), so a request never inherits calibration from an
// earlier occupant of its slot or from concurrent sequences. The engine reaches the table only through reset() at
// acquire and select() for every draft and verify.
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

// The prior a sequence with a prompt of `prompt_tokens` tokens starts from. Every rank receives the same prompt, so
// every rank seeds the same estimator.
inline DSparkAcceptanceEstimator margin_irls_prior_for_prompt(uint32_t prompt_tokens) {
    DSparkAcceptanceEstimator est{};
    dspark_acceptance_estimator_init_for_prompt(&est, prompt_tokens);
    return est;
}

template <uint32_t N>
class SeqIrlsTable {
public:
    SeqIrlsTable() {
        for (auto& e : est_) e = margin_irls_prior();
    }

    // `prompt_tokens` is the full prompt, including a prefix-cache hit.
    void reset(uint32_t sid, uint32_t prompt_tokens) {
        if (sid < N) est_[sid] = margin_irls_prior_for_prompt(prompt_tokens);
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
