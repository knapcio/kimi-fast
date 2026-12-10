// sched_policy_version.h — SCHED_V7_DECISION_POLICY_VERSION (sched_v7.h) as a function of the build switches that
// change proposals or scheduling decisions. Macros only (no CUDA), so host tests can include it.
//
// Every rank runs its own scheduler and drafter and must take the same decisions for the same inputs, so the engine
// compares this value at startup (StartupDigest.sched_policy_version, outside the NVMe fingerprint). The base value is
// 8 with the wide-copy gate on and 9 with it off (sched_v7.h has the history); each switch adds its own bit above bit
// 7, so any two settings give different versions and a build with all of them off keeps 8 / 9:
//   bit 8:  KIMI_BATCH_SAM_SKELETON_FLOOR=1, batched copy drafting takes a skeleton (identifier-renaming) match only
//           over the longest skeleton window (spec_boost_v7/seq_sam.hpp), which changes the draft trees every rank
//           verifies.
//   bit 9:  KIMI_BATCH_DRAFT_TRIM=1, batched steps trim weak fused draft-tree tails before verification
//           (dspark_tree/batch_draft_trim.h), which changes the rows every rank verifies.
//   bit 10: KIMI_HORIZON_CONF_FLOOR=1, the dynamic C=1 verify horizon may go below three rows (down to the root)
//           when every root child is weak (spec_boost_v7/spec_horizon.hpp).
//   bit 11: KIMI_DSPARK_CTX_WITH_TIP=1 (default in include/kimi_dspark_tip.h), a C=1 prefix hit restores the drafter's
//           KV window saved with the radix tip (dspark_tree/tip_window.hpp), which changes the draft trees after a hit.
//   bit 12: KIMI_LONE_DECODER_FAST_PATH=1, a lone decoder with resident peers (or a decode-only burst of one) runs
//           the C=1 path instead of the batched one, which changes the scheduling decisions every rank takes (its
//           arithmetic difference is StartupDigest config_flags bit 5).
//   bit 13: KIMI_TREE_DEEP_CHAIN=1, C=1 conditional depth priors and main-chain continuation.
//   bits 16..23: KIMI_WIDE_COPY_MIN_MATCH when it is not 16 (8..64, spec_boost_v7/copy_index.hpp): the wide-copy
//           gate's threshold.
// The acceptance-estimator switches KIMI_IRLS_SHORT_PRIOR / KIMI_IRLS_FIRST_REFIT are agreed through
// StartupDigest.dspark_irls_variant (src/startup_digest.h), not here.
#pragma once

#include "../include/kimi_dspark_tip.h"

#ifndef KIMI_WIDE_COPY_GATE
#define KIMI_WIDE_COPY_GATE 1
#endif
#ifndef KIMI_WIDE_COPY_MIN_MATCH
#define KIMI_WIDE_COPY_MIN_MATCH 16  // default also in spec_boost_v7/copy_index.hpp
#endif
#ifndef KIMI_BATCH_SAM_SKELETON_FLOOR
#define KIMI_BATCH_SAM_SKELETON_FLOOR 0  // default also in spec_boost_v7/seq_sam.hpp
#endif
#if KIMI_BATCH_SAM_SKELETON_FLOOR != 0 && KIMI_BATCH_SAM_SKELETON_FLOOR != 1
#error "KIMI_BATCH_SAM_SKELETON_FLOOR must be 0 or 1"
#endif
#ifndef KIMI_BATCH_DRAFT_TRIM
#define KIMI_BATCH_DRAFT_TRIM 0
#endif
#if KIMI_BATCH_DRAFT_TRIM != 0 && KIMI_BATCH_DRAFT_TRIM != 1
#error "KIMI_BATCH_DRAFT_TRIM must be 0 or 1"
#endif
#ifndef KIMI_HORIZON_CONF_FLOOR
#define KIMI_HORIZON_CONF_FLOOR 0  // default also in spec_boost_v7/spec_horizon.hpp
#endif
#if KIMI_HORIZON_CONF_FLOOR != 0 && KIMI_HORIZON_CONF_FLOOR != 1
#error "KIMI_HORIZON_CONF_FLOOR must be 0 or 1"
#endif
#ifndef KIMI_LONE_DECODER_FAST_PATH
#define KIMI_LONE_DECODER_FAST_PATH 0
#endif
#if KIMI_LONE_DECODER_FAST_PATH != 0 && KIMI_LONE_DECODER_FAST_PATH != 1
#error "KIMI_LONE_DECODER_FAST_PATH must be 0 or 1"
#endif

#ifndef KIMI_TREE_DEEP_CHAIN
#define KIMI_TREE_DEEP_CHAIN 0
#endif
#if KIMI_TREE_DEEP_CHAIN != 0 && KIMI_TREE_DEEP_CHAIN != 1
#error "KIMI_TREE_DEEP_CHAIN must be 0 or 1"
#endif

#define SCHED_V7_POLICY_VERSION_WITH_DEEP(gate, min_match, skeleton_floor, draft_trim, conf_floor, ctx_with_tip, lone, deep)  \
    (((gate) ? 8u : 9u) +                                                                                         \
     (((skeleton_floor) ? (1u << 8) : 0u) | ((draft_trim) ? (1u << 9) : 0u) | ((conf_floor) ? (1u << 10) : 0u) | \
      ((ctx_with_tip) ? (1u << 11) : 0u) | ((lone) ? (1u << 12) : 0u) |                                         \
      ((deep) ? (1u << 13) : 0u) | ((min_match) == 16 ? 0u : ((unsigned)(min_match) & 0xFFu) << 16)))

#define SCHED_V7_POLICY_VERSION_OF(gate, min_match, skeleton_floor, draft_trim, conf_floor, ctx_with_tip, lone) \
    SCHED_V7_POLICY_VERSION_WITH_DEEP(gate, min_match, skeleton_floor, draft_trim, conf_floor, ctx_with_tip, lone, 0)

#define SCHED_V7_DECISION_POLICY_VERSION                                                                          \
    SCHED_V7_POLICY_VERSION_WITH_DEEP(KIMI_WIDE_COPY_GATE, KIMI_WIDE_COPY_MIN_MATCH, KIMI_BATCH_SAM_SKELETON_FLOOR,      \
                               KIMI_BATCH_DRAFT_TRIM, KIMI_HORIZON_CONF_FLOOR, KIMI_DSPARK_CTX_WITH_TIP,          \
                               KIMI_LONE_DECODER_FAST_PATH, KIMI_TREE_DEEP_CHAIN)
