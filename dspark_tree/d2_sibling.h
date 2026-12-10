#pragma once

#include "kimi_dspark_tree.h"

#include <cstring>

// Report the policy compiled into the translation unit containing the tree kernel.
extern "C" void dspark_tree_d2_build_config(uint32_t bits[4]);

#if KIMI_TREE_D2_SIBLING
extern "C" void dspark_tree_enable_d2_sibling(DSparkTreeCtx* ctx, bool enabled);
extern "C" uint32_t dspark_tree_reserved_d2_token(const DSparkTreeCtx* ctx);

#ifndef KIMI_TREE_D2_SIBLING_MIN_P1
#define KIMI_TREE_D2_SIBLING_MIN_P1 0.70f
#endif
#ifndef KIMI_TREE_D2_SIBLING_P2_LO
#define KIMI_TREE_D2_SIBLING_P2_LO 0.25f
#endif
#ifndef KIMI_TREE_D2_SIBLING_P2_HI
#define KIMI_TREE_D2_SIBLING_P2_HI 0.65f
#endif

namespace kimi::dspark {
constexpr float kD2MinP1 = float(KIMI_TREE_D2_SIBLING_MIN_P1);
constexpr float kD2P2Lo = float(KIMI_TREE_D2_SIBLING_P2_LO);
constexpr float kD2P2Hi = float(KIMI_TREE_D2_SIBLING_P2_HI);
static_assert(0.f <= kD2MinP1 && kD2MinP1 <= 1.f && 0.f <= kD2P2Lo && kD2P2Lo <= kD2P2Hi &&
              kD2P2Hi <= 1.f, "Depth-2 sibling thresholds must form a probability window");

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool d2_in_window(float p1, float p2) {
    return p1 >= kD2MinP1 && p1 <= 1.f && p2 >= kD2P2Lo && p2 <= kD2P2Hi;
}

// Reserve both children while their parent is expanded. Their frontier entries
// retain their original priorities for expanding descendants.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool reserve_d2_pair(DSparkDraftTree& t, uint32_t cap, uint32_t parent, float p1, float p2,
                            const uint32_t* tokens, const float* probs) {
    if (t.num_nodes + 2u > cap || !d2_in_window(p1, p2)) return false;
    for (uint32_t k = 0; k < 2; ++k) {
        const uint32_t row = t.num_nodes++;
        t.tokens[row] = tokens[k];
        t.parents[row] = int32_t(parent);
        t.depths[row] = 2u;
        t.ancestor_mask[row] = t.ancestor_mask[parent] | (1u << row);
        t.draft_prob[row] = probs[k];
        t.path_prob[row] = t.path_prob[parent] * probs[k];
        t.expected_accepted += t.path_prob[row];
    }
    return true;
}

// Fusion can reorder or discard the leaf. Identify it by the complete path.
inline uint32_t d2_verified_row(const DSparkDraftTree& t, uint32_t sibling_plus_one) {
    if (sibling_plus_one == 0u) return 0u;
    for (uint32_t i = 1; i < t.num_nodes; ++i) {
        const int32_t p = t.parents[i];
        if (p > 0 && t.parents[p] == 0 && t.tokens[p] == t.parent_top1_tok[0] &&
            t.tokens[i] + 1u == sibling_plus_one) return i;
    }
    return 0u;
}
}  // namespace kimi::dspark
#endif

namespace kimi::dspark {
static inline void d2_build_config(uint32_t bits[4]) {
    bits[0] = KIMI_TREE_D2_SIBLING;
#if KIMI_TREE_D2_SIBLING
    const float window[] = {kD2MinP1, kD2P2Lo, kD2P2Hi};
    std::memcpy(bits + 1, window, sizeof(window));
#else
    bits[1] = bits[2] = bits[3] = 0u;
#endif
}
}
