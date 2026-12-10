// sched_policy_version.h — SCHED_V7_DECISION_POLICY_VERSION (sched_v7.h explains the counter) as a function of every
// build switch, and of the one run-time option, that changes proposals or scheduling decisions. Macros and constexpr
// helpers only (no CUDA), so host tests include it.
//
// Every rank runs its own scheduler and drafter and must take the same decisions for the same inputs, so the engine
// compares this value at startup (StartupDigest.sched_policy_version, outside the NVMe fingerprint). The base value is
// 8 with the wide-copy gate on and 9 with it off (sched_v7.h has the history); every switch adds its own bit above
// bit 7 (the base uses bits 0 and 3 only), so any two settings give different versions and a build with all of them
// off keeps 8 / 9. One table for all packages:
//   bit 15      KIMI_SHORT_SUFFIX_DECODE_PASS  C=1 sharded tails of 1..16 tokens run as decode passes (chunk planning)
//   bit 24      KIMI_PREFILL_SUPERCHUNK        complete 4K chunks merge into 8K..16K passes (chunk planning)
//   bit 25      KIMI_PACKED_PREFILL            two concurrent short tails are admitted into one packed pass
//   bit 26      KIMI_REPL_HEAD_DEMOTE          cached replicated heads migrate after release; long heads need
//                                              owner-local capacity
//   bit 27      KIMI_PARTIAL_TIP_CACHE         up to four released partial pages and their recurrent state are kept
//                                              for follow-up requests
//   bit 28      KIMI_COALESCE_COLD_PREFIX      acquire deferral and requested interior KDA checkpoints (cold_prefix.h)
//   bit 29      run-time KV admission cap      KimiFastInitOptions.kv_admission_cap (kimi-serve --kv-admission-cap,
//                                              default off): sched_v7_decision_policy_version(cap) adds it
#pragma once

#include "cold_prefix.h"

#include <stdint.h>

#ifndef KIMI_WIDE_COPY_GATE
#define KIMI_WIDE_COPY_GATE 1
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
#define KIMI_REPL_HEAD_DEMOTE 0
#endif
#ifndef KIMI_PARTIAL_TIP_CACHE
#define KIMI_PARTIAL_TIP_CACHE 0
#endif

#define SCHED_V7_POLICY_BIT_SHORT_SUFFIX         (1u << 15)
#define SCHED_V7_POLICY_BIT_SUPERCHUNK           (1u << 24)
#define SCHED_V7_POLICY_BIT_PACKED_PREFILL       (1u << 25)
#define SCHED_V7_POLICY_BIT_REPL_HEAD_DEMOTE     (1u << 26)
#define SCHED_V7_POLICY_BIT_PARTIAL_TIP_CACHE    (1u << 27)
#define SCHED_V7_POLICY_BIT_COALESCE_COLD_PREFIX (1u << 28)
#define SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP     (1u << 29)

// The switch bits of this build (the run-time admission cap is added by sched_v7_decision_policy_version).
#define SCHED_V7_POLICY_SWITCH_BITS                                                                                   \
    (((KIMI_SHORT_SUFFIX_DECODE_PASS) ? SCHED_V7_POLICY_BIT_SHORT_SUFFIX : 0u) |                                      \
     ((KIMI_PREFILL_SUPERCHUNK) ? SCHED_V7_POLICY_BIT_SUPERCHUNK : 0u) |                                              \
     ((KIMI_PACKED_PREFILL) ? SCHED_V7_POLICY_BIT_PACKED_PREFILL : 0u) |                                              \
     ((KIMI_REPL_HEAD_DEMOTE) ? SCHED_V7_POLICY_BIT_REPL_HEAD_DEMOTE : 0u) |                                          \
     ((KIMI_PARTIAL_TIP_CACHE) ? SCHED_V7_POLICY_BIT_PARTIAL_TIP_CACHE : 0u) |                                        \
     ((KIMI_COALESCE_COLD_PREFIX) ? SCHED_V7_POLICY_BIT_COALESCE_COLD_PREFIX : 0u))

// Version of an explicit setting: the base value plus the switch bits (all above bit 7).
#define SCHED_V7_POLICY_VERSION(wide_copy_gate, bits) (((wide_copy_gate) ? 8u : 9u) + (bits))
#define SCHED_V7_DECISION_POLICY_VERSION SCHED_V7_POLICY_VERSION(KIMI_WIDE_COPY_GATE, SCHED_V7_POLICY_SWITCH_BITS)

#ifdef __cplusplus
// Every bit of the table, for the host tests (each a single bit above bit 7, no two equal).
constexpr uint32_t kSchedV7PolicySwitchBitTable[] = {
    SCHED_V7_POLICY_BIT_SHORT_SUFFIX,       SCHED_V7_POLICY_BIT_SUPERCHUNK,           SCHED_V7_POLICY_BIT_PACKED_PREFILL,
    SCHED_V7_POLICY_BIT_REPL_HEAD_DEMOTE,   SCHED_V7_POLICY_BIT_PARTIAL_TIP_CACHE,    SCHED_V7_POLICY_BIT_COALESCE_COLD_PREFIX,
    SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP,
};
constexpr bool sched_v7_policy_bits_distinct() {
    uint32_t seen = 0u;
    for (uint32_t b : kSchedV7PolicySwitchBitTable) {
        if (b < 0x100u || (b & (b - 1u)) != 0u || (seen & b) != 0u) return false;
        seen |= b;
    }
    return true;
}
static_assert(sched_v7_policy_bits_distinct(), "every decision-policy switch needs its own bit above bit 7");
#endif
