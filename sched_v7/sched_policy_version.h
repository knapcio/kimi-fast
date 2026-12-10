// sched_policy_version.h — SCHED_V7_DECISION_POLICY_VERSION (sched_v7.h explains the counter) as a function of the
// build switches that change the scheduler's decisions. Host-only, no CUDA, so the StartupDigest host test includes it.
//
// Base value 8 with the wide-copy gate on, 9 with it off. Every switch below adds its own bit above bit 8 (the bit positions of the unified table, see the heuristics
// and serving switches), so any two
// switch settings give different versions and the all-off build keeps 8 / 9:
//   bit 15  KIMI_SHORT_SUFFIX_DECODE_PASS  C=1 sharded tails of 1..16 tokens run as decode passes (chunk planning)
//   bit 24  KIMI_PREFILL_SUPERCHUNK        complete 4K chunks merge into 8K..16K passes (chunk planning)
//   bit 25  KIMI_PACKED_PREFILL            two concurrent short tails are admitted into one packed pass
#pragma once

#include <stdint.h>

#ifndef KIMI_WIDE_COPY_GATE
#define KIMI_WIDE_COPY_GATE 1
#endif

#define SCHED_V7_POLICY_BIT_SHORT_SUFFIX   (1u << 15)
#define SCHED_V7_POLICY_BIT_SUPERCHUNK     (1u << 24)
#define SCHED_V7_POLICY_BIT_PACKED_PREFILL (1u << 25)

#if KIMI_SHORT_SUFFIX_DECODE_PASS
#define SCHED_V7_POLICY_SHORT_SUFFIX SCHED_V7_POLICY_BIT_SHORT_SUFFIX
#else
#define SCHED_V7_POLICY_SHORT_SUFFIX 0u
#endif
#if KIMI_PREFILL_SUPERCHUNK
#define SCHED_V7_POLICY_SUPERCHUNK SCHED_V7_POLICY_BIT_SUPERCHUNK
#else
#define SCHED_V7_POLICY_SUPERCHUNK 0u
#endif
#if KIMI_PACKED_PREFILL
#define SCHED_V7_POLICY_PACKED_PREFILL SCHED_V7_POLICY_BIT_PACKED_PREFILL
#else
#define SCHED_V7_POLICY_PACKED_PREFILL 0u
#endif

#define SCHED_V7_DECISION_POLICY_VERSION                                                                               \
    (((KIMI_WIDE_COPY_GATE) ? 8u : 9u) | SCHED_V7_POLICY_SHORT_SUFFIX | SCHED_V7_POLICY_SUPERCHUNK |                  \
     SCHED_V7_POLICY_PACKED_PREFILL)

#ifdef __cplusplus
// The same value for an explicit setting (host tests enumerate every combination).
constexpr uint32_t sched_v7_decision_policy_version(bool wide_copy_gate, bool short_suffix, bool superchunk,
                                                    bool packed_prefill) {
    return (wide_copy_gate ? 8u : 9u) | (short_suffix ? SCHED_V7_POLICY_BIT_SHORT_SUFFIX : 0u) |
           (superchunk ? SCHED_V7_POLICY_BIT_SUPERCHUNK : 0u) | (packed_prefill ? SCHED_V7_POLICY_BIT_PACKED_PREFILL : 0u);
}
#endif
