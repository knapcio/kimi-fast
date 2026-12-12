// sched_policy_version.h — SCHED_V7_DECISION_POLICY_VERSION (sched_v7.h explains the counter) as a function of every
// build switch, and of the one run-time option, that changes proposals or scheduling decisions. Macros and constexpr
// helpers only (no CUDA), so host tests include it.
//
// Every rank runs its own scheduler and drafter and must take the same decisions for the same inputs, so the engine
// compares this value at startup (StartupDigest.sched_policy_version, outside the NVMe fingerprint). The base value is
// 18 with the wide-copy gate on and 19 with it off. Bits 26..28 also select the cache-policy revision.
// Each switch occupies its own bits above the low byte.
//   bit 8       KIMI_BATCH_SAM_SKELETON_FLOOR  batched copy drafting takes a skeleton (identifier-renaming) match only
//                                              over the longest skeleton window (spec_boost_v7/seq_sam.hpp)
//   bit 9       KIMI_BATCH_DRAFT_TRIM          batched steps trim weak fused draft-tree tails before verification
//                                              (dspark_tree/batch_draft_trim.h)
//   bit 10      KIMI_HORIZON_CONF_FLOOR        the dynamic C=1 verify horizon may go below three rows (down to the root)
//                                              when every root child is weak (spec_boost_v7/spec_horizon.hpp)
//   bit 11      KIMI_DSPARK_CTX_WITH_TIP       a C=1 prefix hit restores the drafter's KV window saved with the radix
//                                              tip (dspark_tree/tip_window.hpp; default in include/kimi_dspark_tip.h)
//   bit 12      KIMI_LONE_DECODER_FAST_PATH    a lone decoder with resident peers (or a decode-only burst of one) runs
//                                              the C=1 path (its arithmetic difference: StartupDigest switch_flags)
//   bit 13      KIMI_TREE_D2_SIBLING           C=1 verify trees reserve a calibrated depth-2 runner-up
//                                              (dspark_tree/d2_sibling.h)
//   bit 14      KIMI_TREE_DEEP_CHAIN           greedy C=1 trees take conditional depth priors and may continue the main
//                                              chain past the drafter block (dspark_tree/deep_chain.hpp)
//   bit 15      KIMI_SHORT_SUFFIX_DECODE_PASS  C=1 sharded tails of 1..16 tokens run as decode passes (chunk planning)
//   bits 16..23 KIMI_WIDE_COPY_MIN_MATCH       when it is not 16 (8..64, spec_boost_v7/copy_index.hpp): the wide-copy
//                                              gate's threshold
//   bit 24      KIMI_PREFILL_SUPERCHUNK        complete 4K chunks merge into 8K..16K passes (chunk planning)
//   bit 25      KIMI_PACKED_PREFILL            two concurrent short tails are admitted into one packed pass
//   bit 26      KIMI_REPL_HEAD_DEMOTE          cached replicated heads migrate after release; long heads need
//                                              owner-local capacity
//   bit 27      KIMI_PARTIAL_TIP_CACHE         up to four released partial pages and their recurrent state are kept
//                                              for follow-up requests
//   bit 28      KIMI_COALESCE_COLD_PREFIX      acquire deferral and requested interior KDA checkpoints (cold_prefix.h)
//   bit 29      run-time KV admission cap      KimiFastInitOptions.kv_admission_cap (kimi-serve --kv-admission-cap,
//                                              default off): sched_v7_decision_policy_version(cap) adds it
//   bit 30      KIMI_PREFILL_NEAR_TAIL_CKPT    the penultimate full page gets its own checkpoint from two full pages on
//                                              (chunk boundaries and prefix hits; sched_v7/prefill_plan.h)
//   bit 31      effective turbo control policy (added by startup_apply_control_policy in the engine digest)
// The acceptance-estimator switches KIMI_IRLS_SHORT_PRIOR / KIMI_IRLS_FIRST_REFIT are agreed through
// StartupDigest.dspark_irls_variant (src/startup_digest.h), not here.
#pragma once

#include "cold_prefix.h"
#include "../include/kimi_dspark_tip.h"

#include <stdint.h>

// Per-sequence wide-copy bet size (default 1 since v1.6.0: agentic benchmark 990.1 points / 35.8 tok/s against
// 943.3 / 33.8 with it off, quick outputs identical); defaults in include/kimi_wide_copy_switch.h.
#include "../include/kimi_wide_copy_switch.h"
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
#ifndef KIMI_SHORT_SUFFIX_DECODE_PASS
#define KIMI_SHORT_SUFFIX_DECODE_PASS 0
#endif
#ifndef KIMI_PREFILL_SUPERCHUNK
#define KIMI_PREFILL_SUPERCHUNK 0
#endif
#ifndef KIMI_PACKED_PREFILL
#define KIMI_PACKED_PREFILL 0
#endif
#ifndef KIMI_REPL_HEAD_DEMOTE
#define KIMI_REPL_HEAD_DEMOTE 1  // docs/v151-switches.md, bit 26
#endif
#ifndef KIMI_PARTIAL_TIP_CACHE
#define KIMI_PARTIAL_TIP_CACHE 1  // docs/v151-switches.md, bit 27; default also in sched_v7/prefill_plan.h
#endif
#ifndef KIMI_TREE_D2_SIBLING
#define KIMI_TREE_D2_SIBLING 0  // default also in dspark_tree/kimi_dspark_tree.h
#endif
#if KIMI_TREE_D2_SIBLING != 0 && KIMI_TREE_D2_SIBLING != 1
#error "KIMI_TREE_D2_SIBLING must be 0 or 1"
#endif
#ifndef KIMI_TREE_DEEP_CHAIN
#define KIMI_TREE_DEEP_CHAIN 0
#endif
#if KIMI_TREE_DEEP_CHAIN != 0 && KIMI_TREE_DEEP_CHAIN != 1
#error "KIMI_TREE_DEEP_CHAIN must be 0 or 1"
#endif
#ifndef KIMI_PREFILL_NEAR_TAIL_CKPT
#define KIMI_PREFILL_NEAR_TAIL_CKPT 0  // default also in sched_v7/prefill_plan.h
#endif
#if KIMI_PREFILL_NEAR_TAIL_CKPT != 0 && KIMI_PREFILL_NEAR_TAIL_CKPT != 1
#error "KIMI_PREFILL_NEAR_TAIL_CKPT must be 0 or 1"
#endif

#define SCHED_V7_POLICY_BIT_SKELETON_FLOOR       (1u << 8)
#define SCHED_V7_POLICY_BIT_DRAFT_TRIM           (1u << 9)
#define SCHED_V7_POLICY_BIT_CONF_FLOOR           (1u << 10)
#define SCHED_V7_POLICY_BIT_CTX_WITH_TIP         (1u << 11)
#define SCHED_V7_POLICY_BIT_LONE_DECODER         (1u << 12)
#define SCHED_V7_POLICY_BIT_TREE_D2_SIBLING      (1u << 13)
#define SCHED_V7_POLICY_BIT_TREE_DEEP_CHAIN      (1u << 14)
#define SCHED_V7_POLICY_BIT_SHORT_SUFFIX         (1u << 15)
#define SCHED_V7_POLICY_MIN_MATCH_SHIFT          16u
#define SCHED_V7_POLICY_MIN_MATCH_MASK           (0xFFu << SCHED_V7_POLICY_MIN_MATCH_SHIFT)
#define SCHED_V7_POLICY_BIT_SUPERCHUNK           (1u << 24)
#define SCHED_V7_POLICY_BIT_PACKED_PREFILL       (1u << 25)
#define SCHED_V7_POLICY_BIT_REPL_HEAD_DEMOTE     (1u << 26)
#define SCHED_V7_POLICY_BIT_PARTIAL_TIP_CACHE    (1u << 27)
#define SCHED_V7_POLICY_BIT_COALESCE_COLD_PREFIX (1u << 28)
#define SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP     (1u << 29)
#define SCHED_V7_POLICY_BIT_NEAR_TAIL_CKPT       (1u << 30)
// Effective only in the startup digest when the turbo control policy record follows.
#define SCHED_V7_POLICY_BIT_TURBO_CONTROL        (1u << 31)

// KIMI_WIDE_COPY_MIN_MATCH as bits 16..23 (0 for the default 16).
#define SCHED_V7_POLICY_MIN_MATCH_BITS(min_match)                                                                    \
    ((min_match) == 16 ? 0u : (((unsigned)(min_match) & 0xFFu) << SCHED_V7_POLICY_MIN_MATCH_SHIFT))

// The switch bits of this build (the run-time admission cap is added by sched_v7_decision_policy_version).
#define SCHED_V7_POLICY_SWITCH_BITS                                                                                   \
    (((KIMI_BATCH_SAM_SKELETON_FLOOR) ? SCHED_V7_POLICY_BIT_SKELETON_FLOOR : 0u) |                                    \
     ((KIMI_BATCH_DRAFT_TRIM) ? SCHED_V7_POLICY_BIT_DRAFT_TRIM : 0u) |                                                \
     ((KIMI_HORIZON_CONF_FLOOR) ? SCHED_V7_POLICY_BIT_CONF_FLOOR : 0u) |                                              \
     ((KIMI_DSPARK_CTX_WITH_TIP) ? SCHED_V7_POLICY_BIT_CTX_WITH_TIP : 0u) |                                           \
     ((KIMI_LONE_DECODER_FAST_PATH) ? SCHED_V7_POLICY_BIT_LONE_DECODER : 0u) |                                        \
     ((KIMI_TREE_D2_SIBLING) ? SCHED_V7_POLICY_BIT_TREE_D2_SIBLING : 0u) |                                            \
     ((KIMI_TREE_DEEP_CHAIN) ? SCHED_V7_POLICY_BIT_TREE_DEEP_CHAIN : 0u) |                                            \
     ((KIMI_SHORT_SUFFIX_DECODE_PASS) ? SCHED_V7_POLICY_BIT_SHORT_SUFFIX : 0u) |                                      \
     SCHED_V7_POLICY_MIN_MATCH_BITS(KIMI_WIDE_COPY_MIN_MATCH) |                                                       \
     ((KIMI_PREFILL_SUPERCHUNK) ? SCHED_V7_POLICY_BIT_SUPERCHUNK : 0u) |                                              \
     ((KIMI_PACKED_PREFILL) ? SCHED_V7_POLICY_BIT_PACKED_PREFILL : 0u) |                                              \
     ((KIMI_REPL_HEAD_DEMOTE) ? SCHED_V7_POLICY_BIT_REPL_HEAD_DEMOTE : 0u) |                                          \
     ((KIMI_PARTIAL_TIP_CACHE) ? SCHED_V7_POLICY_BIT_PARTIAL_TIP_CACHE : 0u) |                                        \
     ((KIMI_COALESCE_COLD_PREFIX) ? SCHED_V7_POLICY_BIT_COALESCE_COLD_PREFIX : 0u) |                                  \
     ((KIMI_PREFILL_NEAR_TAIL_CKPT) ? SCHED_V7_POLICY_BIT_NEAR_TAIL_CKPT : 0u))

// Cache placement, admission and overlap dispatch use base 118 / 119 when any serving switch is enabled.
#define SCHED_V7_CACHE_POLICIES (SCHED_V7_POLICY_BIT_REPL_HEAD_DEMOTE | SCHED_V7_POLICY_BIT_PARTIAL_TIP_CACHE | SCHED_V7_POLICY_BIT_COALESCE_COLD_PREFIX)
// The ordered lifetime quote changes admission decisions only on ranks running with the cap.
#define SCHED_V7_POLICY_VERSION(wide_copy_gate, bits) \
    (((wide_copy_gate) ? 18u : 19u) + (((bits) & SCHED_V7_CACHE_POLICIES) ? 100u : 0u) + \
     (((bits) & SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP) ? 2u : 0u) + (bits))
// The copy policy adds 104 (adaptive), 108 (fixed 32) or 112 (fixed 64) to the revision: base pairs 122/123, 126/127,
// 130/131 with the serving switches off, 222/223, 226/227, 230/231 with them (the v1.6.0 default is 222), two more
// with --kv-admission-cap. The low byte stays below 256.
#define SCHED_V7_COPY_REVISION (KIMI_WIDE_COPY_ADAPTIVE ? (104u + (KIMI_WIDE_COPY_FIXED_CAP / 8u)) : 0u)
#define SCHED_V7_BUILD_POLICY_VERSION(gate, bits) (SCHED_V7_POLICY_VERSION(gate, bits) + SCHED_V7_COPY_REVISION)
#define SCHED_V7_DECISION_POLICY_VERSION SCHED_V7_BUILD_POLICY_VERSION(KIMI_WIDE_COPY_GATE, SCHED_V7_POLICY_SWITCH_BITS)
#ifdef __cplusplus
static_assert(((SCHED_V7_BUILD_POLICY_VERSION(0, SCHED_V7_CACHE_POLICIES | SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP)) & 0xFFu) ==
                  (19u + 100u + 2u + SCHED_V7_COPY_REVISION),
              "the decision-policy revision carries into a switch bit");
#endif

#ifdef __cplusplus
// Every single-bit entry of the table (the wide-copy threshold field, bits 16..23, is checked on its own), for the
// host tests: each a single bit above bit 7, no two equal, none inside the threshold field.
constexpr uint32_t kSchedV7PolicySwitchBitTable[] = {
    SCHED_V7_POLICY_BIT_SKELETON_FLOOR,   SCHED_V7_POLICY_BIT_DRAFT_TRIM,           SCHED_V7_POLICY_BIT_CONF_FLOOR,
    SCHED_V7_POLICY_BIT_CTX_WITH_TIP,     SCHED_V7_POLICY_BIT_LONE_DECODER,         SCHED_V7_POLICY_BIT_TREE_D2_SIBLING,
    SCHED_V7_POLICY_BIT_TREE_DEEP_CHAIN,  SCHED_V7_POLICY_BIT_SHORT_SUFFIX,
    SCHED_V7_POLICY_BIT_SUPERCHUNK,       SCHED_V7_POLICY_BIT_PACKED_PREFILL,       SCHED_V7_POLICY_BIT_REPL_HEAD_DEMOTE,
    SCHED_V7_POLICY_BIT_PARTIAL_TIP_CACHE, SCHED_V7_POLICY_BIT_COALESCE_COLD_PREFIX, SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP,
    SCHED_V7_POLICY_BIT_NEAR_TAIL_CKPT,   SCHED_V7_POLICY_BIT_TURBO_CONTROL,
};
constexpr bool sched_v7_policy_bits_distinct() {
    uint32_t seen = SCHED_V7_POLICY_MIN_MATCH_MASK;
    for (uint32_t b : kSchedV7PolicySwitchBitTable) {
        if (b < 0x100u || (b & (b - 1u)) != 0u || (seen & b) != 0u) return false;
        seen |= b;
    }
    return true;
}
static_assert(sched_v7_policy_bits_distinct(), "every decision-policy switch needs its own bit above bit 7");
static_assert(KIMI_WIDE_COPY_MIN_MATCH == 16 || (KIMI_WIDE_COPY_MIN_MATCH >= 8 && KIMI_WIDE_COPY_MIN_MATCH <= 64),
              "KIMI_WIDE_COPY_MIN_MATCH is 8..64");
#endif

