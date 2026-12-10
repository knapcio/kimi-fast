// sched_policy.h — Scheduler decision-policy version and its switch bits (host-only, no CUDA; sched_v7.h).
//
// Every rank runs its own scheduler, so ranks compare SCHED_V7_DECISION_POLICY_VERSION at startup
// (StartupDigest.sched_policy_version). The value is the base policy (8 with the wide-copy gate on, 9 with it off) plus
// one bit per scheduler policy switch, shifted by 8: every combination of the switches and the gate has its own value
// and a build with every switch off keeps 8 / 9.
#pragma once

// Bits of the switch mask (bit 0 enters the version as 1 << 8).
#define SCHED_V7_POLICY_REPL_HEAD_DEMOTE    1u  // KIMI_REPL_HEAD_DEMOTE
#define SCHED_V7_POLICY_PARTIAL_TIP_CACHE   2u  // KIMI_PARTIAL_TIP_CACHE
#define SCHED_V7_POLICY_COALESCE_COLD_PREFIX 4u  // KIMI_COALESCE_COLD_PREFIX
#define SCHED_V7_POLICY_KV_ADMISSION_CAP    8u  // run-time KV admission cap (kimi-serve --kv-admission-cap)
#define SCHED_V7_POLICY_ALL_BITS            15u

#define SCHED_V7_POLICY_VERSION(wide_copy_gate, mask) (((wide_copy_gate) ? 8u : 9u) + ((mask) << 8u))
