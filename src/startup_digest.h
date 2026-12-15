#pragma once
// startup_digest.h — Cross-rank startup agreement record and its NVMe prefix-cache fingerprint (host-only, no CUDA).
//
// Every follower receives rank 0's StartupDigest at boot and refuses to serve unless all bytes are equal (memcmp).
// Any build-time or run-time setting that changes which collectives run, their order, or a decision every rank must
// take identically belongs in the agreement. The wide-copy model shares sam_bypass via a compact hash.
// The NVMe prefix-cache fingerprint hashes a canonicalised copy of the first kStartupDigestFingerprintBytes bytes
// (the KIMIV807 layout) so settings that never change stored prefill state keep existing disk entries valid; builds
// with the retired KIMI_SHORT_SUFFIX_DECODE_PASS bit also hash the effective per-layer MoE WHT masks (startup_digest_fingerprint_bytes).
#include "../sched/sched_policy_version.h"
#include "../include/kimi_prefill_dynk.h"
#include "../include/kimi_decode_dynk.h"
#include "../spec_boost/wide_copy_model.hpp"
#include "../include/kimi_wide_copy_switch.h"
#include "../prefill/moe_down_plan.h"
#include "../prefill/dsa_dispatch.h"
#include "profile_schedule.h"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace kimi {

constexpr uint32_t kStartupDigestLayerWords = 3u;  // per-layer bitmaps, 96 bits >= KIMI_NUM_LAYERS (93)
constexpr uint32_t kStartupDigestPriorBins  = 5u;  // DSPARK_IRLS_NUM_BINS warm-prior intercepts

// The experimental concurrent short-prefill route can change FP arithmetic.
// Keep this bit in the on-disk fingerprint as well as the boot vote.
constexpr uint32_t kStartupShortPrefill = 1u << 25u;  // sam_ready

// GLINT changes the live gather schedule. Use only sam_ready bits 5 and 28.
// Zero means stock. A disabled arm issues no gather and advertises both bits.
constexpr uint32_t kGlintArm1 = 1u << 5u;
constexpr uint32_t kGlintArm2 = 1u << 28u;
constexpr uint32_t kGlintMask = kGlintArm1 | kGlintArm2;
constexpr uint32_t startup_glint(unsigned arm, bool ready) {
    return ready ? (arm == 1u ? kGlintArm1 : kGlintArm2) : kGlintMask;
}

struct StartupDigest {
    uint64_t magic;
    uint32_t world_size;
    uint32_t num_layers;
    uint32_t tp6_sharded_moe_dense;
    uint32_t dspark_loaded;  // Bits 0..2: loaded, confidence weight, confidence bias. Bit 3: binding reclaim vote.
    uint32_t max_context;    // Physical legacy KV capacity (kv_cap); the logical limit is max_context_tokens.
    uint32_t spec_budget_B;
    uint32_t spec_width_W;
    uint32_t spec_depth_D;
    uint32_t spec_beam_passes;  // startup_digest_spec_passes()
    uint32_t dspark_nvfp4;
    uint32_t mla_mirror_window;  // startup_digest_mirror_window(), zero when disabled (former Dinkelbach word)
    uint32_t sam_enabled;
    uint32_t sam_bypass;  // bit 0 bypass enabled, bits 1..2 wide-copy policy (0 legacy, 1 adaptive, 2/3 fixed 32/64), bit 3 stop-aware wire, bits 4..31 model hash.
    uint32_t sam_ready;  // Bit 0: SAM ready. Bits 20..23: device-only WEFT layout and reader.
    uint32_t temp_bits;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t use_prefill_v7;
    uint32_t sched_ready;
    uint32_t max_concurrency;
    uint32_t sharded_kv;
    uint32_t kv_pool_tokens;
    uint32_t debug_bcast_tree;
    uint32_t opt_flags;
    uint32_t pf_v7_chunk_m;
    uint32_t kda_slab_slots;
    uint32_t spec_dyn_m;
    uint32_t spec_dyn_m4_bits;
    uint32_t spec_dyn_m8_bits;  // Bits of the deep-extension confidence gate (no other value folded in).
    int32_t  decode_split_shared;
    uint32_t batch_digest_interval;
    uint32_t batch_spec_cfg;
    // ---- Fields below the hashed prefix are compared at startup. startup_digest_fingerprint_input projects the ----
    // ---- arithmetic-changing switch bits among them into the canonical prefix of the fingerprint copy.       ----
    // C=1 verify-horizon cost model (spec_horizon.hpp), exact IEEE-754 bit patterns.
    uint32_t horizon_step_ms_bits;
    uint32_t horizon_row_ms_bits;
    uint32_t horizon_turbo_step_ms_bits;
    uint32_t horizon_turbo_row_ms_bits;
    uint32_t sched_policy_version;  // SCHED_V7_DECISION_POLICY_VERSION
    uint32_t max_context_tokens;    // Logical per-request context limit used by request validation.
    uint32_t max_seq_pages;         // Scheduler page-table limit per sequence.
    uint32_t config_flags;          // Configured switches (kStartupConfig*), next to their effective state above.
    // Effective decode MoE sign factoring per layer (bit l: layer l runs Pre-WHT FC1 / Post-WHT Down).
    uint32_t moe_wht_in_layers[kStartupDigestLayerWords];
    uint32_t moe_wht_out_layers[kStartupDigestLayerWords];
    // DSpark margin-IRLS warm prior (kimi_dspark_tree.h): every sequence starts from it, so it decides draft widths
    // until the first refit. Exact IEEE-754 bit patterns of the floats, the refit interval as an integer.
    uint32_t dspark_warm_margin_slope_bits;
    uint32_t dspark_warm_margin_intercept_bits[kStartupDigestPriorBins];
    uint32_t dspark_irls_refit_interval;
    uint32_t dspark_irls_warm_counts_bits;
    uint32_t dspark_irls_warm_curvature_bits;
    // Estimator variants (startup_digest_irls_variant): bits 0..15 the early first refit KIMI_IRLS_FIRST_REFIT, bit 16
    // the short-prompt prior KIMI_IRLS_SHORT_PRIOR, whose exact values follow in a StartupDigestShortPrior exchange.
    // 0 in a build without them (the word was reserved and always 0).
    uint32_t dspark_irls_variant;
    uint32_t switch_flags;   // Package build switches (kStartupSwitch*); 0 in a build without them.
    uint32_t profile_every;  // periodic eager decode cadence (KIMI_FAST_PROFILE_EVERY); zero for normal replay and the
                             // legacy one-shot; outside the NVMe fingerprint
};

// The low 18 bits hold the exact first length (including 2049 and 131072).
// The upper bits hold capacity in 256-row pages. Zero retains the original 8K..16K mirror handshake.
constexpr uint32_t startup_digest_mirror_window(uint32_t first, uint32_t capacity) {
    return first == 8192u && capacity == 16384u ? 0u : first | ((capacity / 256u) << 18u);
}

// Only periodic samples change follower launches. The legacy one-shot is local to rank zero.
inline void startup_digest_set_profile(StartupDigest& d, const ProfileSchedule* schedule) {
    d.profile_every = schedule ? schedule->every : 0u;
}

// Counting detached KV bindings can trigger the batch plan vote. Require all ranks
// to use the same accounting. This does not change the stored KV representation.
constexpr uint32_t kStartupBindingReclaim = 1u << 3u;

// The engine's copy policy is agreed independently of the linked scheduler's revision.
constexpr uint32_t kStartupCopyStopLimit = 1u << 3;  // stop-aware proposal wire format, including legacy width
inline uint32_t startup_copy_policy_bits(uint32_t cap, const spec_boost::WideCopyModel& model = spec_boost::wide_model) {
    return ((1u + cap / 32u) << 1u) | kStartupCopyStopLimit | (model.digest() << 4u);
}

// Turbo prefill experiments are off unless explicitly requested. Unlike
// device scheduling hints, keep these variants out of the stock NVMe cache.
#ifndef KIMI_P18_ROUTER
#define KIMI_P18_ROUTER 0
#endif
static_assert(KIMI_P18_ROUTER == 0 || KIMI_P18_ROUTER == 1);
#ifndef KIMI_P18_SHARED
#define KIMI_P18_SHARED 0
#endif
static_assert(KIMI_P18_SHARED == 0 || KIMI_P18_SHARED == 1);
constexpr uint32_t kStartupKda18 = 1u << 21u;  // Turbo FP16 reuse, digest copy only
constexpr uint32_t kStartupSharedPrefix = 1u << 20u;  // digest copy of pf_v7_chunk_m only
// sam_ready has no free bits. Use only the digest copy of the chunk size
// (256..4096) for the two FC1 flags. The engine's chunk size is untouched.
constexpr uint32_t kStartupFp8Pair = 1u << 31u;
constexpr uint32_t kStartupFp8Direct = 1u << 23u;
constexpr void startup_prefill_trials(StartupDigest& d, uint32_t fp8, bool router) {
    d.sam_ready |= ((fp8 & 3u) << 18u) | (uint32_t(router) << 29u);
    if (fp8 & 4u) d.pf_v7_chunk_m |= kStartupFp8Pair;
    if (fp8 & 8u) d.pf_v7_chunk_m |= kStartupFp8Direct;
}

// config_flags bits.
constexpr uint32_t kStartupConfigEnableDspark = 1u << 0;  // KimiFastConfig.enable_dspark != 0
// Build switches of the C=1 sharded pass's KV cache (src/remote_kv_cache.h): they change the KV gather's payloads (the
// check build also runs a second gather per layer), never the arithmetic, so they stay out of the NVMe fingerprint.
constexpr uint32_t kStartupConfigRemoteKvCache      = 1u << 1;  // KIMI_REMOTE_KV_CACHE=1
constexpr uint32_t kStartupConfigRemoteKvCacheCheck = 1u << 2;  // KIMI_REMOTE_KV_CACHE_CHECK=1 or 2
constexpr uint32_t kStartupConfigRemoteKvCacheCorrupt = 1u << 3;  // KIMI_REMOTE_KV_CACHE_CHECK=2 (positive control)
// Test build that redoes merged C=1 prefill passes with the chunk plan (KIMI_PREFILL_ONE_PASS_FORCE_REDO > 0): it runs
// other passes and collectives, but publishes the chunk plan's states, so it stays out of the NVMe fingerprint.
constexpr uint32_t kStartupConfigOnePassForceRedo = 1u << 4;
// --turbo build switches (set only with --turbo, so default-mode ranks of either build still agree). Both stay out of
// the NVMe fingerprint: KIMI_TURBO_CMS_WIDE changes only the BF16-wire c_ms call shape (same output bits), and a
// sequence that commits a draft row filtered by KIMI_TURBO_BATCH_EDV stops publishing (sched_v7_seq_disable_prefix_
// publish) before that commit, so every published block is still computed exactly.
constexpr uint32_t kStartupConfigTurboCmsWide  = 1u << 5;  // KIMI_TURBO_CMS_WIDE=1 with the BF16-wire c_ms
constexpr uint32_t kStartupConfigTurboBatchEdv = 1u << 6;  // KIMI_TURBO_BATCH_EDV=1 with the EDV filter on
constexpr uint32_t kStartupConfigOnePassForceRedoShift = 16u;  // bits 16..31: its period N (1..65535)
// Build switch KIMI_MOE_DOWN_Q1417: decode MoE Down sums in Q14.17 fixed point instead of FP32 partials. It changes
// every MoE layer's decode output and so the committed KV / KDA states, so it also enters the NVMe fingerprint (as
// sched_ready bit kStartupFingerprintMoeDownQ1417Bit of the fingerprint copy; no live sched_ready field uses it:
// live bits 28 / 29 are the DSpark step variants, masked out of the copy).
constexpr uint32_t kStartupConfigMoeDownQ1417 = 1u << 7;
constexpr uint32_t kStartupFingerprintMoeDownQ1417Bit = 30u;
static_assert(kStartupFingerprintMoeDownQ1417Bit != 28u && kStartupFingerprintMoeDownQ1417Bit != 29u,
              "the Q14.17 fingerprint bit must not alias a live sched_ready bit");
// Bits 8..10: KIMI_TURBO_PREFILL_FP8 as compiled into the linked prefill library (lossy --turbo routed-MoE FC1), with
// or without --turbo. Its effective state (non-zero only with --turbo) is use_prefill_v7 bits 22..23, which the NVMe
// fingerprint keeps.
constexpr uint32_t kStartupConfigTurboPrefillFp8Shift = 8u;
constexpr uint32_t kStartupConfigTurboPrefillFp8Mask  = 7u << kStartupConfigTurboPrefillFp8Shift;
// use_prefill_v7 bits 22..23: the routed-MoE FC1 variant the prefill runs (--turbo only, 0 = exact).
constexpr uint32_t kStartupPrefillTurboFp8Shift = 22u;
constexpr uint32_t kStartupPrefillTurboFp8Mask  = 3u << kStartupPrefillTurboFp8Shift;
// --turbo switches of package p151-turbo. Each has a config_flags bit (compiled in; set with or without --turbo, so
// ranks built with different switch sets refuse to start together; config_flags is not in the NVMe fingerprint) and
// an effective-state bit (non-zero only with --turbo) that the NVMe fingerprint keeps, so --turbo blocks computed with
// one switch set never key the entries of another set, and default-mode blocks stay shared with the all-off build.
// KIMI_TURBO_PREFILL_DYNK sets its config_flags bit only when effective (with --turbo); the fingerprint copy carries
// it in use_prefill_v7 bit kStartupFingerprintTurboPrefillDynkBit (no live use_prefill_v7 bit uses it).
//   KIMI_TURBO_MLA_TC     config_flags 11, sched_ready 1      tensor-core MLA attention (all seven kernels)
//   KIMI_TURBO_DSA_TC     config_flags 12, sched_ready 16     tensor-core strided DSA scoring
//   KIMI_TURBO_KDA_FP16   config_flags 13, use_prefill_v7 24  single-pass FP16 KDA WY prefill
//   KIMI_TURBO_FC1_BTAB   config_flags 14, sched_ready 31     algebraic FP16 B-table decode MoE FC1
//   KIMI_TURBO_PREFILL_DYNK config_flags 15 (effective only), fingerprint use_prefill_v7 bit 3: dynamic experts per
//                         token in prefill
constexpr uint32_t kStartupConfigTurboMlaTc       = 1u << 11u;
constexpr uint32_t kStartupSchedTurboMlaTc        = 1u << 1u;
constexpr uint32_t kStartupConfigTurboDsaTc       = 1u << 12u;
constexpr uint32_t kStartupSchedTurboDsaTc        = 1u << 16u;
constexpr uint32_t kStartupConfigTurboKdaFp16     = 1u << 13u;
constexpr uint32_t kStartupPrefillTurboKdaFp16    = 1u << 24u;
constexpr uint32_t kStartupConfigTurboFc1Btab     = 1u << 14u;
constexpr uint32_t kStartupSchedTurboFc1Btab      = 1u << 31u;
constexpr uint32_t kStartupConfigTurboPrefillDynK = 1u << 15u;
constexpr uint32_t kStartupFingerprintTurboPrefillDynkBit = 3u;
constexpr uint32_t startup_prefill_dynk_flag(bool turbo) {
    return ((KIMI_TURBO_PREFILL_DYNK) && turbo) ? kStartupConfigTurboPrefillDynK : 0u;
}

// Every config_flags switch has its own bit.
constexpr uint32_t kStartupConfigSwitchBits[] = {
    kStartupConfigEnableDspark, kStartupConfigRemoteKvCache, kStartupConfigRemoteKvCacheCheck,
    kStartupConfigRemoteKvCacheCorrupt, kStartupConfigOnePassForceRedo, kStartupConfigTurboCmsWide,
    kStartupConfigTurboBatchEdv, kStartupConfigMoeDownQ1417, kStartupConfigTurboPrefillFp8Mask,
    kStartupConfigTurboMlaTc, kStartupConfigTurboDsaTc, kStartupConfigTurboKdaFp16, kStartupConfigTurboFc1Btab,
    kStartupConfigTurboPrefillDynK, 0xFFFFu << kStartupConfigOnePassForceRedoShift};
constexpr bool startup_bits_disjoint(const uint32_t* bits, size_t n) {
    uint32_t seen = 0u;
    for (size_t i = 0; i < n; i++) {
        if ((seen & bits[i]) != 0u) return false;
        seen |= bits[i];
    }
    return true;
}
static_assert(startup_bits_disjoint(kStartupConfigSwitchBits,
                                    sizeof(kStartupConfigSwitchBits) / sizeof(kStartupConfigSwitchBits[0])),
              "two config_flags switches share a bit");
// The --turbo effective bits must not alias a live bit of their fields (the host test checks the full tables).
static_assert(((kStartupSchedTurboMlaTc | kStartupSchedTurboDsaTc | kStartupSchedTurboFc1Btab) &
               ((1u << 0) | (1u << 2) | (0xFFu << 3) | (0x1Fu << 11) | (0x1Fu << 17) | (0xFFu << 22) |
                (1u << kStartupFingerprintMoeDownQ1417Bit))) == 0u,
              "a --turbo sched_ready bit aliases a live or fingerprint-only sched_ready bit");
static_assert(((kStartupPrefillTurboKdaFp16 | (1u << kStartupFingerprintTurboPrefillDynkBit)) &
               ((1u << 0) | (1u << 1) | (7u << 5) | (0xFFu << 8) | (0x1Fu << 16) | (1u << 21) |
                kStartupPrefillTurboFp8Mask | (15u << 25) | (1u << 30) | (1u << 31))) == 0u,
              "a --turbo use_prefill_v7 bit aliases a live use_prefill_v7 bit");
static_assert((kStartupPrefillTurboKdaFp16 & (1u << kStartupFingerprintTurboPrefillDynkBit)) == 0u,
              "KIMI_TURBO_KDA_FP16 and KIMI_TURBO_PREFILL_DYNK share a use_prefill_v7 bit");
// use_prefill_v7 bit 4: KIMI_WIDE_DECODE_FAST compiled in (17..64-row batched steps run the decode forms with factored
// Pre/Post-WHT MoE and single-pass Z2B). Other arithmetic for those steps' rows, so ranks must agree and the NVMe
// fingerprint keeps the bit (it is not masked in startup_digest_fingerprint_input). A live use_prefill_v7 bit, not a
// config_flags bit: config_flags bits 0..15 are all taken by the p151 packages (bits 16..31 hold the redo period),
// and use_prefill_v7 bits 2, 3 and 24 are taken by their switches.
constexpr uint32_t kStartupPrefillWideDecodeFast = 1u << 4;
static_assert((kStartupPrefillWideDecodeFast &
               (1u | (1u << 1) | (7u << 5) | (0xFFu << 8) | (0x3Fu << 16) | kStartupPrefillTurboFp8Mask |
                (15u << 25) | (1u << 29) | (1u << 30) | (1u << 31) | (1u << 2) | (1u << 3) | (1u << 24))) == 0u,
              "the KIMI_WIDE_DECODE_FAST use_prefill_v7 bit aliases a live, masked or reserved bit");
// use_prefill_v7 bit 29: KIMI_WIDE_DECODE_ROWEXACT compiled in (v1.7.0, work/o-wide-exact, default off): the sharded
// decode passes read merged DSA rows whose candidates all fit 2048 keys in position order. Other arithmetic for rows
// within about 64 tokens below 2048 in DSA steps, so ranks must agree and the NVMe fingerprint keeps the bit (it
// stopped masking bit 29, which no live field has set since a run-time option was removed before v1.1, so every
// other build keeps its fingerprint).
constexpr uint32_t kStartupPrefillWideDecodeRowExact = 1u << 29;
static_assert((kStartupPrefillWideDecodeRowExact &
               (1u | (1u << 1) | (1u << 2) | (1u << 3) | kStartupPrefillWideDecodeFast | (7u << 5) | (0xFFu << 8) |
                (0x3Fu << 16) | kStartupPrefillTurboFp8Mask | kStartupPrefillTurboKdaFp16 | (15u << 25) | (1u << 30) |
                (1u << 31))) == 0u,
              "the KIMI_WIDE_DECODE_ROWEXACT use_prefill_v7 bit aliases another use_prefill_v7 bit");
// use_prefill_v7 bit 2, KIMI_PREFILL_ALPHA_ON_WEIGHTS active (--turbo, prefill v7, pre-WHT FC1): other FC1 arithmetic,
// so it is compared at startup and stays inside the NVMe fingerprint.
constexpr uint32_t kStartupPrefillAlphaOnWeights = 1u << 2;

constexpr bool prefill_alpha_active(bool turbo, bool prefill_v7, bool prewht_fc1) {
    return turbo && prefill_v7 && prewht_fc1;
}

inline void startup_digest_prefill_alpha(StartupDigest& d, bool scale_block_accum) {
    if (scale_block_accum) d.use_prefill_v7 |= kStartupPrefillAlphaOnWeights;
}
static_assert((kStartupPrefillAlphaOnWeights & (kStartupPrefillWideDecodeFast | kStartupPrefillTurboKdaFp16 |
                                                (1u << kStartupFingerprintTurboPrefillDynkBit))) == 0u,
              "the KIMI_PREFILL_ALPHA_ON_WEIGHTS use_prefill_v7 bit aliases another switch");
static_assert((kStartupConfigTurboPrefillFp8Mask & (kStartupConfigTurboCmsWide | kStartupConfigTurboBatchEdv |
                                                    kStartupConfigMoeDownQ1417 | (0xFFFFu << kStartupConfigOnePassForceRedoShift))) == 0u,
              "config_flags bits of KIMI_TURBO_PREFILL_FP8 overlap other switches");
// switch_flags: build switches of the v1.5.1 packages that did not fit config_flags (bits 0..15 taken, bits 16..31 the
// redo period) or whose use_prefill_v7 bit another package already used. Compared at startup like config_flags; a bit
// in kStartupSwitchFingerprintMask changes stored KV / KDA state, so startup_digest_fingerprint_input copies it to the
// same bit of the fingerprint copy's mla_mirror_window word; every other bit is
// startup-only. 0 in a build with all of these switches off, which keeps the all-off NVMe fingerprint.
// Bits 3..8, 11, 13 and 14 belonged to build switches removed after v1.8.0 (named below). They stay reserved.
//   bit 0  KIMI_C1_SHORT_UNFUSED_CHECK    second routed collective on the same slot (wire only)
//   bit 1  KIMI_MLA_LOCAL_MIRROR          other AUX collective sequence; rows read byte-identical (wire only)
//   bit 2  KIMI_MLA_LOCAL_MIRROR_CHECK    the mirror's reference read (wire only)
//   bit 3  KIMI_MOE_DOWN_PIPELINED        two-piece routed collective and MLA input all-gather (wire only)
//   bit 4  KIMI_MOE_DOWN_PIPELINED_CHECK  also runs the reference c_ms (wire only)
//   bit 5  KIMI_MLA_RANK_PARTIAL_LSE      per-rank partial MLA merged by log-sum-exp (other arithmetic: fingerprint)
constexpr uint32_t kStartupSwitchShortUnfusedCheck   = 1u << 0;
constexpr uint32_t kStartupSwitchMlaMirror           = 1u << 1;
constexpr uint32_t kStartupSwitchMlaMirrorCheck      = 1u << 2;
constexpr uint32_t kStartupSwitchDecodePipeline      = 1u << 3;
constexpr uint32_t kStartupSwitchDecodePipelineCheck = 1u << 4;
constexpr uint32_t kStartupSwitchMlaRankPartialLse   = 1u << 5;
// Package p151-prefill:
//   bit 6  KIMI_PACKED_PREFILL                    paired expert pass and its control votes; the published states are
//                                                 those of separate prefills (fallback replay): startup-only
//   bit 7  KIMI_PREFILL_DOWN_TWO_PASS             mid-size Down as two column-sliced RS messages (bit-exact)
//   bit 8  KIMI_PREFILL_DOWN_TWO_PASS_CHECK       one more vote per chunk
//   bit 9  KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS     compact replicated router-row wire format (bit-exact)
//   bit 10 KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK its dense replay
//   bit 11 KIMI_SHORT_SUFFIX_DECODE_PASS          C=1 sharded suffixes of 1..16 tokens run as decode passes, so
//                                                 published prefill state carries decode arithmetic: fingerprint, and
//                                                 the hashed layout also covers the effective WHT masks
constexpr uint32_t kStartupSwitchPackedPrefill       = 1u << 6;
constexpr uint32_t kStartupSwitchDownTwoPass         = 1u << 7;
constexpr uint32_t kStartupSwitchDownCheck           = 1u << 8;
constexpr uint32_t kStartupSwitchCompactRouterRows   = 1u << 9;
constexpr uint32_t kStartupSwitchRouterRowsCheck     = 1u << 10;
constexpr uint32_t kStartupSwitchShortSuffixDecode   = 1u << 11;
// Package p151-serving:
//   bit 12 KIMI_PARTIAL_TIP_CACHE                 separates the RAM-only tip policy from ordinary builds and from caches
//                                                 that admitted tip-derived shards: fingerprint
constexpr uint32_t kStartupSwitchPartialTip          = 1u << 12;
// Package p151-heur:
//   bit 13 KIMI_LONE_DECODER_FAST_PATH            the static C=1 MLA uses the paged kernel's softmax sentinel, so stored
//                                                 decode state can differ: fingerprint
constexpr uint32_t kStartupSwitchLoneDecoder         = 1u << 13;
// work/a151-near-tail-ckpt:
//   bit 14 KIMI_PREFILL_NEAR_TAIL_CKPT            the near-tail cut from two full pages on changes the rows sharing a
//                                                 chunk-wide MoE fallback, also at checkpoints common to both policies:
//                                                 fingerprint
constexpr uint32_t kStartupSwitchNearTailCkpt        = 1u << 14;
// Checked decode prefetch adds a control vote at command boundaries.
constexpr uint32_t kStartupSwitchL2PrefetchCheck     = 1u << 15;
// work/a151-n14-dynk-lean / n16-dynk-adaptive (--turbo only; bits as on the branches, so measured --turbo NVMe keys
// stay valid): bit 16 records compilation of KIMI_TURBO_DECODE_DYNK. Under --turbo, bits 17..18 identify the
// union-aware policy (3; 1 and 2 were retired WIP policies), and bits 19..25 its mode: 101 adaptive, 102..107 fixed
// level 0..5 (n14 builds put the mass threshold 1..100 there). Both fields enter the NVMe fingerprint.
constexpr uint32_t kStartupSwitchTurboDecodeDynk          = 1u << 16;
constexpr uint32_t kStartupSwitchTurboDecodeDynkPolicyShift = 17u;
constexpr uint32_t kStartupSwitchTurboDecodeDynkPolicyMask  = 3u << kStartupSwitchTurboDecodeDynkPolicyShift;
constexpr uint32_t kStartupSwitchTurboDecodeDynkPctShift  = 19u;
constexpr uint32_t kStartupSwitchTurboDecodeDynkPctMask   = 0x7Fu << kStartupSwitchTurboDecodeDynkPctShift;
// Bit 26 marks tokenizer membership. Policy bit 31 gates the extended bitmap
// record, so a rank using the original root-inclusive guard fails at the digest.
constexpr uint32_t kStartupSwitchEdvSpecial = 1u << 26;
constexpr uint32_t kControlFreePins = 1u, kControlVeto = 2u;
constexpr uint32_t startup_control_policy(bool turbo, bool guarded, bool veto) {
    return turbo ? (guarded ? kControlFreePins : 0u) | (veto ? kControlVeto : 0u) : 0u;
}

inline void startup_apply_control_policy(StartupDigest& d, uint32_t policy) {
    if (!policy) return;
    d.switch_flags |= kStartupSwitchEdvSpecial;
    d.sched_policy_version |= SCHED_V7_POLICY_BIT_TURBO_CONTROL;
}

constexpr uint32_t startup_decode_dynk_bits(bool compiled, uint32_t pct, bool turbo) {
    if (!compiled) return 0u;
    const uint32_t pct_bits = (pct << kStartupSwitchTurboDecodeDynkPctShift) & kStartupSwitchTurboDecodeDynkPctMask;
    return kStartupSwitchTurboDecodeDynk | (turbo ? ((3u << kStartupSwitchTurboDecodeDynkPolicyShift) | pct_bits) : 0u);
}
// Codes above the legacy 1..100 thresholds distinguish the batched/per-step policy.
constexpr uint32_t kDynkPolicyCode = 101u + (decode_dynk::kFixedLevel + 1);
constexpr uint32_t startup_decode_dynk_flags(bool turbo) {
    return startup_decode_dynk_bits(decode_dynk::kEnabled, kDynkPolicyCode, turbo);
}
// work/a151-n11-prefill-dsa-thresh (wire only; the branch used bits 16 / 17):
//   bit 27 KIMI_PREFILL_DSA_THRESH                agrees the presence of the four-word DSA dispatch record before its
//                                                 exchange
//   bit 28 workspace geometry                     sharded prefill ranks compare their final workspace plans after the
//                                                 readiness vote
constexpr uint32_t kStartupSwitchDsaDispatch         = 1u << 27;
constexpr uint32_t kStartupPrefillGeometry           = 1u << 28;
// neon/mirror-compact (bit 19 on the branch; 17 and 18 were its earlier protocols, whose peers cannot decode the
// hard-error allocation vote): KIMI_MLA_MIRROR_COMPACT, wire only.
constexpr uint32_t kStartupSwitchMlaMirrorCompact    = 1u << 29;
// work/a151-n15-vision-wiring (bit 22 on the branch; 19 predates image cache spans, 20 the tower placement vote, 21
// per-sequence projection ownership; v160 commit 78f81c4 used bit 30 for the bit-21 protocol, never released):
// KIMI_VISION image control protocol, compiled. Text-only NVMe fingerprints exclude it; image pages carry the
// vision pack checksum and image hashes in their own block keys (include/kimi_prefix_images.h).
constexpr uint32_t kStartupSwitchVision              = 1u << 30;
// neon/prefill-comm-2 (bit 16 on the branch; bit 31 was reserved for it in v1.6.0): KIMI_PREFILL_COMM_OPT, lossless
// prefill wire cuts and overlaps, compiled. Wire only: the NVMe fingerprint excludes it.
constexpr uint32_t kStartupSwitchPrefillCommOpt      = 1u << 31;
// opt_flags bit 30 (free in v1.6.0): the split-half MoE Down reduce-scatter wire is in use (KIMI_PREFILL_COMM_OPT
// with KIMI_PREFILL_SUPERCHUNK_CHECK off). Effective, wire only.
constexpr uint32_t kStartupOptPrefillSplitMoeRs      = 1u << 30;
struct StartupPrefillGeometry {
    kimi_v7::PrefillWorkspaceGeometry primary, packed;
};
static_assert(sizeof(StartupPrefillGeometry) == 48 &&
              std::has_unique_object_representations<StartupPrefillGeometry>::value);

// The readiness channel reduces bytes with AND. For each geometry bit,
// either its value or its complement must survive on every rank.
struct StartupPrefillGeometryVote {
    uint8_t value[sizeof(StartupPrefillGeometry)], complement[sizeof(StartupPrefillGeometry)];

    bool unanimous() const {
        for (size_t i = 0; i < sizeof(value); ++i)
            if ((value[i] | complement[i]) != 0xff) return false;
        return true;
    }
};
inline StartupPrefillGeometryVote startup_geometry_vote(const StartupPrefillGeometry& geometry) {
    StartupPrefillGeometryVote vote{};
    std::memcpy(vote.value, &geometry, sizeof(geometry));
    for (size_t i = 0; i < sizeof(geometry); ++i) vote.complement[i] = uint8_t(~vote.value[i]);
    return vote;
}

struct StartupDsaDispatch {
    kimi_v7::DsaDispatch limits;
    uint32_t check;
};
static_assert(sizeof(StartupDsaDispatch) == 16 && std::has_unique_object_representations<StartupDsaDispatch>::value);
static_assert(KIMI_PREFILL_DSA_THRESH, "the query partition needs the DSA thresholds");
// Query ownership changes the order and dimensions of wire operations. Keep it
// in the rank agreement, outside the cache key, alongside the selector check.
constexpr StartupDsaDispatch startup_dsa_dispatch{kimi_v7::prefill_dsa_dispatch,
    KIMI_PREFILL_DSA_THRESH_CHECK | (2 << 1)};  // query partition 2
constexpr uint32_t kStartupSwitchFingerprintMask     = kStartupSwitchMlaRankPartialLse | kStartupSwitchShortSuffixDecode |
                                                       kStartupSwitchPartialTip | kStartupSwitchLoneDecoder |
                                                       kStartupSwitchNearTailCkpt | kStartupSwitchEdvSpecial |
                                                       kStartupSwitchTurboDecodeDynkPolicyMask |
                                                       kStartupSwitchTurboDecodeDynkPctMask;

constexpr uint32_t startup_router_row_flags(bool compact, bool check) {
    return (compact ? kStartupSwitchCompactRouterRows : 0u) | (check ? kStartupSwitchRouterRowsCheck : 0u);
}
inline void startup_digest_prefill_comm(StartupDigest& d, bool comm_opt, bool superchunk_check) {
    if (comm_opt) d.switch_flags |= kStartupSwitchPrefillCommOpt;
    if (kimi_v7::prefill_split_moe_rs_enabled(comm_opt, superchunk_check)) {
        d.opt_flags |= kStartupOptPrefillSplitMoeRs;
    }
}
constexpr uint32_t startup_down_switch_flags(kimi_v7::DownBuild mode) {
    return (mode != kimi_v7::DownBuild::Single ? kStartupSwitchDownTwoPass : 0u) |
           (mode == kimi_v7::DownBuild::Checked ? kStartupSwitchDownCheck : 0u);
}
// Every switch_flags switch has its own bit.
constexpr uint32_t kStartupSwitchBits[] = {
    kStartupSwitchShortUnfusedCheck, kStartupSwitchMlaMirror, kStartupSwitchMlaMirrorCheck,
    kStartupSwitchDecodePipeline, kStartupSwitchDecodePipelineCheck, kStartupSwitchMlaRankPartialLse,
    kStartupSwitchPackedPrefill, kStartupSwitchDownTwoPass, kStartupSwitchDownCheck, kStartupSwitchCompactRouterRows,
    kStartupSwitchRouterRowsCheck, kStartupSwitchShortSuffixDecode, kStartupSwitchPartialTip, kStartupSwitchLoneDecoder,
    kStartupSwitchNearTailCkpt, kStartupSwitchL2PrefetchCheck, kStartupSwitchTurboDecodeDynk, kStartupSwitchEdvSpecial,
    kStartupSwitchDsaDispatch, kStartupPrefillGeometry, kStartupSwitchMlaMirrorCompact,
    kStartupSwitchVision, kStartupSwitchPrefillCommOpt};
static_assert(startup_bits_disjoint(kStartupSwitchBits, sizeof(kStartupSwitchBits) / sizeof(kStartupSwitchBits[0])),
              "two switch_flags switches share a bit");
// Multi-bit switch_flags fields (each a value, not a set of switches).
constexpr uint32_t kStartupSwitchFields[] = {kStartupSwitchTurboDecodeDynkPolicyMask, kStartupSwitchTurboDecodeDynkPctMask};
constexpr uint32_t startup_or_bits(const uint32_t* bits, size_t n) {
    uint32_t all = 0u;
    for (size_t i = 0; i < n; i++) all |= bits[i];
    return all;
}
constexpr uint32_t kStartupSwitchFieldBits =
    startup_or_bits(kStartupSwitchFields, sizeof(kStartupSwitchFields) / sizeof(kStartupSwitchFields[0]));
static_assert(startup_bits_disjoint(kStartupSwitchFields, sizeof(kStartupSwitchFields) / sizeof(kStartupSwitchFields[0])) &&
                  (kStartupSwitchFieldBits &
                   startup_or_bits(kStartupSwitchBits, sizeof(kStartupSwitchBits) / sizeof(kStartupSwitchBits[0]))) == 0u,
              "a switch_flags field overlaps another field or a switch bit");
// switch_flags is full since v1.7.0: a new switch needs a new word (a new layout magic).
static_assert((kStartupSwitchFieldBits |
               startup_or_bits(kStartupSwitchBits, sizeof(kStartupSwitchBits) / sizeof(kStartupSwitchBits[0]))) ==
                  0xFFFFFFFFu,
              "every switch_flags bit is assigned");

// dspark_irls_variant bits.
constexpr uint32_t kStartupIrlsFirstRefitMask = 0xFFFFu;   // KIMI_IRLS_FIRST_REFIT (steps; 0 = none)
constexpr uint32_t kStartupIrlsShortPrior     = 1u << 16;  // KIMI_IRLS_SHORT_PRIOR=1

constexpr uint32_t startup_digest_irls_variant(uint32_t first_refit, uint32_t short_prior, bool turbo = false) {
    if (turbo) return 0u;
    return (first_refit & kStartupIrlsFirstRefitMask) | (short_prior != 0u ? kStartupIrlsShortPrior : 0u);
}

constexpr size_t kStartupDigestFingerprintBytes = offsetof(StartupDigest, horizon_step_ms_bits);
static_assert(kStartupDigestFingerprintBytes == 136u, "the NVMe fingerprint covers exactly the KIMIV807 layout");
static_assert(offsetof(StartupDigest, spec_beam_passes) == 40u && offsetof(StartupDigest, spec_dyn_m8_bits) == 120u &&
                  offsetof(StartupDigest, batch_spec_cfg) == 132u,
              "pre-existing StartupDigest fields keep their offsets");
static_assert(sizeof(StartupDigest) == 240u, "StartupDigest wire size is 240 bytes");
static_assert(std::is_trivially_copyable<StartupDigest>::value && std::is_standard_layout<StartupDigest>::value,
              "StartupDigest is sent and compared as raw bytes");
static_assert(std::has_unique_object_representations<StartupDigest>::value,
              "StartupDigest must have no padding bytes (memcmp compares every byte)");

// Short-prompt warm prior of the margin estimator (kimi_dspark_tree.h, KIMI_IRLS_SHORT_PRIOR=1). Sent by rank 0 and
// compared byte for byte right after an agreed StartupDigest whose dspark_irls_variant has kStartupIrlsShortPrior, so
// every rank has already agreed that the record follows; builds without the short prior never send it. Exact
// IEEE-754 bit patterns, like the default prior in StartupDigest.
struct StartupDigestShortPrior {
    uint64_t magic;                // KIMI_SHORT_PRIOR_DIGEST_MAGIC
    uint32_t short_prompt_tokens;  // DSPARK_WARM_SHORT_PROMPT_TOKENS: prompts up to this length use the record
    uint32_t slope_bits;
    uint32_t intercept_bits[kStartupDigestPriorBins];
    uint32_t reserved_zero;        // always 0; keeps the size a multiple of 8 so the struct has no padding
};
static_assert(sizeof(StartupDigestShortPrior) == 40u, "StartupDigestShortPrior wire size is 40 bytes");
static_assert(std::is_trivially_copyable<StartupDigestShortPrior>::value &&
                  std::is_standard_layout<StartupDigestShortPrior>::value &&
                  std::has_unique_object_representations<StartupDigestShortPrior>::value,
              "StartupDigestShortPrior is sent and compared as raw bytes without padding");

static constexpr uint64_t KIMI_V8_DIGEST_MAGIC  = 0x4B494D4956383139ull;  // "KIMIV819" (wire handshake)
static constexpr uint64_t KIMI_V8_NVME_FP_MAGIC = 0x4B494D4956383037ull;  // "KIMIV807" (persistent L2 cache compat)
static constexpr uint64_t KIMI_SHORT_PRIOR_DIGEST_MAGIC = 0x4B494D4953503031ull;  // "KIMISP01"

// Collector v2 uses opcode 14. Reject v1 collectors (opcode 13 was taken by Vision).
// Only GLP serving adds the 64-byte record. A capture engine has no steering vector.
constexpr uint64_t startup_glp_magic(bool serving, bool collector) {
    return KIMI_V8_DIGEST_MAGIC ^ (serving ? (1ull << 63) : collector ? (3ull << 61) : 0ull);
}

// spec_beam_passes: the one-pass default (pass-2 band fixed to [0, 1000]) keeps its historical value 1. Every other
// combination stores the pass count in bits 0..7, the pass-2 root band [LO, HI] permille in bits 8..17 and 18..27
// (both endpoints always, 0..1000 fits 10 bits) and bit 28, so each legal combination has its own value.
constexpr uint32_t startup_digest_spec_passes(uint32_t passes, uint32_t band_lo, uint32_t band_hi) {
    return (passes == 1u && band_lo == 0u && band_hi == 1000u)
               ? 1u
               : ((passes & 0xFFu) | ((band_lo & 0x3FFu) << 8u) | ((band_hi & 0x3FFu) << 18u) | (1u << 28u));
}

inline uint32_t startup_digest_float_bits(float v) {
    uint32_t b = 0u;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// Run-time values the NVMe fingerprint uses in place of the live ones (see startup_digest_fingerprint_input).
struct StartupDigestCacheKey {
    uint32_t kv_pool_tokens;  // pool size under the historical (H-2) admission rule
    uint32_t spec_budget_B;   // KIMI_FAST_SPEC_BUDGET value (default 6), not the live budget
    uint32_t spec_depth_D;    // KIMI_FAST_SPEC_DEPTH value (default 5), not the live depth
    uint32_t max_decode_m;    // KIMI_MAX_DECODE_M
    uint32_t kda_slab_slots;  // historical default slot count; 0 keeps the digest value (explicit KIMI_FAST_KDA_SLOTS)
    uint32_t control_policy = 0u;
    uint32_t edv_special_hash = 0u;  // tokenizer membership agreed separately on the control mesh
};

// Canonical NVMe fingerprint input, hashed up to startup_digest_fingerprint_bytes(d). Masks off
// 0-ULP scheduling-only knobs (concurrent-prefill + Wave D HGRP16 / WAIT_1CTA / S1_OVERLAP / 2STAGE_MIN_KV + Wave
// E1-A/B MOE_RS_OVERLAP / MOE_DOWN_OB_STEP / SH_W_BATCH4 + Wave F bit 11 BOOT_REPACK_V7 + sched_ready bits 17..18
// shared direct-row owner / DSA owner merge + bits 19..20 replicated shared K2 / router schedule + bit 21 MoE Down RS
// pass plan) and keeps the persistent magic at KIMIV807 so upgrades and 0-ULP toggles preserve the on-disk L2 cache.
// Retains bit 28 (absorbed sparse MLA), sharded_kv bits 18..28 (SH_TMP_MLA_CAP), and sched_ready bits 12..14 (KDA
// inter48, MoE pre-WHT FC1 and post-WHT Down) because they can alter arithmetic/state. sched_ready bit 24 (draft-only
// W6A8 DSpark layers) is masked: the draft format never changes the KV cache; so are bits 28 / 29 (split-window draft
// attention, W6 w_fc: dspark_step_variants.h). Bit 25 (--turbo EDV without draft-row
// gate renormalization) is kept: it changes committed draft rows. Bit 26 (--turbo EDV-aware verify horizon) is masked
// like the other horizon knobs (spec_dyn_m): it only changes how many rows are verified, and a request that commits
// an EDV-filtered draft row never publishes. Bit 27 (--turbo BF16-wire c_ms) is kept: it changes every MoE layer's
// output. The draft pass count and pass-2 band only change draft trees (the target verifies every row), so
// spec_beam_passes takes the one-pass value. use_prefill_v7 bit 29 (KIMI_WIDE_DECODE_ROWEXACT) is kept: other decode
// arithmetic in DSA steps just below 2048 tokens. use_prefill_v7 bit 1 (one-pass C=1 prefill plan) is masked: it publishes
// the chunk plan's KV and KDA states; use_prefill_v7 bits 22..23 (--turbo lossy routed-MoE FC1 in prefill,
// KIMI_TURBO_PREFILL_FP8) are kept: they change every prefilled KV block and KDA state, so such blocks never key the
// entries of a build without them, or the reverse. config_flags bit 7 (KIMI_MOE_DOWN_Q1417) is carried into sched_ready bit 30 of
// the copy: other decode MoE arithmetic. switch_flags bits in kStartupSwitchFingerprintMask are carried into the same
// bits of mla_mirror_window of the copy. Every other field after the KIMIV807 layout is zeroed and not hashed,
// except in decode-tail builds (switch_flags bit 11, KIMI_SHORT_SUFFIX_DECODE_PASS): their hashed layout extends to the
// effective WHT masks.
inline StartupDigest startup_digest_fingerprint_input(const StartupDigest& d, const StartupDigestCacheKey& k) {
    StartupDigest fp = d;
    fp.magic          = KIMI_V8_NVME_FP_MAGIC;
    fp.sam_ready &= ~(1u << 6u);  // order of two initialization votes, no change to stored states
    fp.use_prefill_v7 &= ~((1u << 1u) | (1u << 26u) | (1u << 27u) | (1u << 30u) | (1u << 31u));
    // --turbo KIMI_TURBO_PREFILL_DYNK (config_flags bit 15, effective only): other prefilled blocks before the
    // protected tail, so the fingerprint copy carries it in use_prefill_v7 bit 3.
    if ((d.config_flags & kStartupConfigTurboPrefillDynK) != 0u) {
        fp.use_prefill_v7 |= 1u << kStartupFingerprintTurboPrefillDynkBit;
    }
#if KIMI_AST_GLINT
    fp.sam_ready &= ~kGlintMask;  // Only short MLA input schedule
#endif
    fp.dspark_loaded  &= 1u;  // preserves the H-2 fingerprint for the same environment overrides
    // Keep WEFT in the live comparison, drop only its layout tag in the disk key.
    // The logical FP8 values and scales are reconstructed exactly. Preserve
    // all unrelated bits, including the W4 arithmetic version if present.
    fp.sam_ready &= ~(15u << 20u);
    fp.sam_ready &= ~(3u << 26u);
    // Order of independent memory operations. Keep the live tag,
    // the same numeric prefix key, and all unrelated bits.
    fp.sam_ready &= ~(255u << 8u);
#if KIMI_B18_ALTO
    fp.sam_ready &= ~(1u << 16u); // batch ALTO changes only prefetch. Retain FINCH bit 17 during trials.
#endif
    fp.kv_pool_tokens = k.kv_pool_tokens;
    fp.spec_budget_B  = k.spec_budget_B;
    fp.sam_ready &= ~(15u << 1u);  // identical MLA computation, short schedule only
    fp.spec_depth_D   = k.spec_depth_D;
    fp.spec_beam_passes = startup_digest_spec_passes(1u, 0u, 1000u);
    fp.spec_dyn_m8_bits = (d.switch_flags & kStartupSwitchEdvSpecial) ? k.edv_special_hash : 0x3f800000u;
    fp.batch_spec_cfg = (fp.batch_spec_cfg & ~0xFFFFu) | (k.max_decode_m << 8u) | 6u;
    fp.spec_dyn_m     &= 1u;
#if KIMI_WIDE_COPY_ADAPTIVE
    fp.sam_bypass &= 1u;  // copy proposals do not change the stored target format or arithmetic
#endif
    fp.opt_flags      &= ~((1u << 10u) | kStartupOptPrefillSplitMoeRs);  // SAM drafting and prefill wire only
    fp.sharded_kv     &= (1u | (0x7FFu << 18u));
    fp.sched_ready    &= (1u | kStartupSchedTurboMlaTc | (0xFFu << 3u) | (1u << 12u) | (1u << 13u) | (1u << 14u) |
                          (1u << 15u) | kStartupSchedTurboDsaTc | (3u << 22u) | (1u << 25u) | (1u << 27u) |
                          kStartupSchedTurboFc1Btab);
    if ((d.config_flags & kStartupConfigMoeDownQ1417) != 0u) fp.sched_ready |= 1u << kStartupFingerprintMoeDownQ1417Bit;
    // Replace the transport-only window with the historical arithmetic switch mask.
    fp.mla_mirror_window = d.switch_flags & kStartupSwitchFingerprintMask;
    // Bits 27..28 of the canonical copy only. Their live switch_flags
    // counterparts describe prefill protocols and are masked out above.
    static_assert(!(kStartupSwitchFingerprintMask & ((kControlFreePins | kControlVeto) << 27)));
    if (d.sched_policy_version & SCHED_V7_POLICY_BIT_TURBO_CONTROL)
        fp.mla_mirror_window |= k.control_policy << 27;
    if (k.kda_slab_slots != 0u) fp.kda_slab_slots = k.kda_slab_slots;
    std::memset(reinterpret_cast<unsigned char*>(&fp) + kStartupDigestFingerprintBytes, 0,
                sizeof(fp) - kStartupDigestFingerprintBytes);
    if (d.switch_flags & kStartupSwitchShortSuffixDecode) {
        std::memcpy(fp.moe_wht_in_layers, d.moe_wht_in_layers, sizeof(fp.moe_wht_in_layers));
        std::memcpy(fp.moe_wht_out_layers, d.moe_wht_out_layers, sizeof(fp.moe_wht_out_layers));
    }
    return fp;
}

// Decode tails publish state computed with the effective per-layer sign masks.
inline size_t startup_digest_fingerprint_bytes(const StartupDigest& d) {
    return (d.switch_flags & kStartupSwitchShortSuffixDecode) != 0u
        ? offsetof(StartupDigest, dspark_warm_margin_slope_bits) : kStartupDigestFingerprintBytes;
}

// KV pool size (tokens) that the NVMe fingerprint records on a boot whose RAM plan clipped the pool: the pool the
// historical (H-2) admission would have granted, i.e. without the draft growth since KIMIV807 and without
// reservations that change transport only (the C=1 KV cache arena, KIMI_REMOTE_KV_CACHE), so those never change the
// fingerprint. Returns `unclipped` when that historical plan fits under the ceiling.
inline uint32_t startup_digest_cache_pool_tokens(uint32_t unclipped, uint64_t ceiling, uint64_t est_total,
                                                 uint64_t base_fixed, uint64_t draft_growth, uint64_t transport_only,
                                                 uint64_t per_local_page, uint32_t world, uint32_t page_tokens) {
    if (est_total - draft_growth - transport_only <= ceiling) return unclipped;
    const auto pages = uint32_t((ceiling - (base_fixed - draft_growth - transport_only)) / per_local_page) * world;
    return pages * page_tokens;
}

// Field table for the mismatch report; together the entries cover every byte of the struct exactly once.
struct StartupDigestField {
    const char* name;
    uint32_t    offset;
    uint32_t    size;
};
#define KIMI_STARTUP_DIGEST_FIELD(f) \
    StartupDigestField{#f, uint32_t(offsetof(StartupDigest, f)), uint32_t(sizeof(StartupDigest::f))}
inline constexpr StartupDigestField kStartupDigestFields[] = {
    KIMI_STARTUP_DIGEST_FIELD(magic),               KIMI_STARTUP_DIGEST_FIELD(world_size),
    KIMI_STARTUP_DIGEST_FIELD(num_layers),          KIMI_STARTUP_DIGEST_FIELD(tp6_sharded_moe_dense),
    KIMI_STARTUP_DIGEST_FIELD(dspark_loaded),       KIMI_STARTUP_DIGEST_FIELD(max_context),
    KIMI_STARTUP_DIGEST_FIELD(spec_budget_B),       KIMI_STARTUP_DIGEST_FIELD(spec_width_W),
    KIMI_STARTUP_DIGEST_FIELD(spec_depth_D),        KIMI_STARTUP_DIGEST_FIELD(spec_beam_passes),
    KIMI_STARTUP_DIGEST_FIELD(dspark_nvfp4),        KIMI_STARTUP_DIGEST_FIELD(mla_mirror_window),
    KIMI_STARTUP_DIGEST_FIELD(sam_enabled),         KIMI_STARTUP_DIGEST_FIELD(sam_bypass),
    KIMI_STARTUP_DIGEST_FIELD(sam_ready),           KIMI_STARTUP_DIGEST_FIELD(temp_bits),
    KIMI_STARTUP_DIGEST_FIELD(seed_lo),             KIMI_STARTUP_DIGEST_FIELD(seed_hi),
    KIMI_STARTUP_DIGEST_FIELD(use_prefill_v7),      KIMI_STARTUP_DIGEST_FIELD(sched_ready),
    KIMI_STARTUP_DIGEST_FIELD(max_concurrency),     KIMI_STARTUP_DIGEST_FIELD(sharded_kv),
    KIMI_STARTUP_DIGEST_FIELD(kv_pool_tokens),      KIMI_STARTUP_DIGEST_FIELD(debug_bcast_tree),
    KIMI_STARTUP_DIGEST_FIELD(opt_flags),           KIMI_STARTUP_DIGEST_FIELD(pf_v7_chunk_m),
    KIMI_STARTUP_DIGEST_FIELD(kda_slab_slots),      KIMI_STARTUP_DIGEST_FIELD(spec_dyn_m),
    KIMI_STARTUP_DIGEST_FIELD(spec_dyn_m4_bits),    KIMI_STARTUP_DIGEST_FIELD(spec_dyn_m8_bits),
    KIMI_STARTUP_DIGEST_FIELD(decode_split_shared), KIMI_STARTUP_DIGEST_FIELD(batch_digest_interval),
    KIMI_STARTUP_DIGEST_FIELD(batch_spec_cfg),      KIMI_STARTUP_DIGEST_FIELD(horizon_step_ms_bits),
    KIMI_STARTUP_DIGEST_FIELD(horizon_row_ms_bits), KIMI_STARTUP_DIGEST_FIELD(horizon_turbo_step_ms_bits),
    KIMI_STARTUP_DIGEST_FIELD(horizon_turbo_row_ms_bits), KIMI_STARTUP_DIGEST_FIELD(sched_policy_version),
    KIMI_STARTUP_DIGEST_FIELD(max_context_tokens),  KIMI_STARTUP_DIGEST_FIELD(max_seq_pages),
    KIMI_STARTUP_DIGEST_FIELD(config_flags),        KIMI_STARTUP_DIGEST_FIELD(moe_wht_in_layers),
    KIMI_STARTUP_DIGEST_FIELD(moe_wht_out_layers),  KIMI_STARTUP_DIGEST_FIELD(dspark_warm_margin_slope_bits),
    KIMI_STARTUP_DIGEST_FIELD(dspark_warm_margin_intercept_bits), KIMI_STARTUP_DIGEST_FIELD(dspark_irls_refit_interval),
    KIMI_STARTUP_DIGEST_FIELD(dspark_irls_warm_counts_bits), KIMI_STARTUP_DIGEST_FIELD(dspark_irls_warm_curvature_bits),
    KIMI_STARTUP_DIGEST_FIELD(dspark_irls_variant), KIMI_STARTUP_DIGEST_FIELD(switch_flags),
    KIMI_STARTUP_DIGEST_FIELD(profile_every),
};
#undef KIMI_STARTUP_DIGEST_FIELD
#define KIMI_SHORT_PRIOR_FIELD(f)                                                       \
    StartupDigestField{#f, uint32_t(offsetof(StartupDigestShortPrior, f)),             \
                       uint32_t(sizeof(StartupDigestShortPrior::f))}
inline constexpr StartupDigestField kStartupShortPriorFields[] = {
    KIMI_SHORT_PRIOR_FIELD(magic),          KIMI_SHORT_PRIOR_FIELD(short_prompt_tokens),
    KIMI_SHORT_PRIOR_FIELD(slope_bits),     KIMI_SHORT_PRIOR_FIELD(intercept_bits),
    KIMI_SHORT_PRIOR_FIELD(reserved_zero),
};
#undef KIMI_SHORT_PRIOR_FIELD

// Prints one line per differing field of a field table (array fields per word) and returns how many fields differ.
template <size_t NFields>
inline uint32_t startup_record_print_diff(FILE* out, const char* prefix, const void* local, const void* r0,
                                          const StartupDigestField (&fields)[NFields]) {
    const auto* a = static_cast<const unsigned char*>(local);
    const auto* b = static_cast<const unsigned char*>(r0);
    uint32_t n_diff = 0u;
    for (const StartupDigestField& f : fields) {
        if (std::memcmp(a + f.offset, b + f.offset, f.size) == 0) continue;
        n_diff++;
        if (f.size == 8u) {
            uint64_t x = 0u, y = 0u;
            std::memcpy(&x, a + f.offset, 8u);
            std::memcpy(&y, b + f.offset, 8u);
            std::fprintf(out, "%s  %s: local=0x%016llx r0=0x%016llx\n", prefix, f.name, (unsigned long long)x,
                         (unsigned long long)y);
            continue;
        }
        for (uint32_t w = 0u; w < f.size / 4u; w++) {
            uint32_t x = 0u, y = 0u;
            std::memcpy(&x, a + f.offset + 4u * w, 4u);
            std::memcpy(&y, b + f.offset + 4u * w, 4u);
            if (x == y) continue;
            if (f.size > 4u) {
                std::fprintf(out, "%s  %s[%u]: local=0x%08x (%u) r0=0x%08x (%u)\n", prefix, f.name, w, x, x, y, y);
            } else {
                std::fprintf(out, "%s  %s: local=0x%08x (%u) r0=0x%08x (%u)\n", prefix, f.name, x, x, y, y);
            }
        }
    }
    return n_diff;
}

// Records exchanged after an agreed digest (engine_api.cu exchange_startup_digest), in this order. Each one follows
// only when the digest every rank has just agreed on says so, so all ranks expect the same records in the same order:
//   1. DSA dispatch thresholds   switch_flags bit 27 (KIMI_PREFILL_DSA_THRESH)
//   2. dynamic K tuning          --turbo with switch_flags bit 16 (KIMI_TURBO_DECODE_DYNK)
//   3. turbo control record      switch_flags bit 26 with decision-policy bit 31 (v1.6.1): the control policy word,
//                                then the tokenizer control-token ID bitmap
//   4. KIMISP01 short prior      dspark_irls_variant bit 16 (KIMI_IRLS_SHORT_PRIOR)
//   5. depth-2 sibling policy    decision-policy bit 13 (KIMI_TREE_D2_SIBLING)
//   6. deep chain limits         decision-policy bit 14 (KIMI_TREE_DEEP_CHAIN)
//   7. KIMIPL01 policy record    the policy-file revision of sched_policy_version (KIMI_POLICY_FILE, v1.7.0)
//   8. GLP stack and content     GLP magic only, two SHA-256 values (64 bytes total)
// With --turbo and KIMI_POLICY_FILE both, the turbo control record (3) comes before the policy record (7); each is
// parsed whole by its own exchange, and neither's presence depends on the other's contents.
inline bool startup_policy_record_follows(const StartupDigest& d) {
    return sched_v7_policy_version_has_policy_file(d.sched_policy_version);
}

inline uint32_t startup_digest_print_diff(FILE* out, const char* prefix, const StartupDigest& local,
                                          const StartupDigest& r0) {
    const uint32_t n = startup_record_print_diff(out, prefix, &local, &r0, kStartupDigestFields);
    if (startup_policy_record_follows(local) != startup_policy_record_follows(r0)) {
        std::fprintf(out, "%s  KIMI_POLICY_FILE build (sched_policy_version revision +%u): local=%d r0=%d; a build with "
                     "the run-time policy record and one without it cannot start together\n",
                     prefix, SCHED_V7_POLICY_FILE_REVISION_STEP, int(startup_policy_record_follows(local)),
                     int(startup_policy_record_follows(r0)));
    }
    return n;
}

inline uint32_t startup_short_prior_print_diff(FILE* out, const char* prefix, const StartupDigestShortPrior& local,
                                               const StartupDigestShortPrior& r0) {
    return startup_record_print_diff(out, prefix, &local, &r0, kStartupShortPriorFields);
}

template<class Record>
inline bool startup_records_match(const Record& local, const Record& root) {
    return std::memcmp(&local, &root, sizeof(Record)) == 0;
}

inline void startup_dispatch_print_diff(FILE* f, const char* prefix,
                                        const StartupDsaDispatch& a, const StartupDsaDispatch& b) {
    std::fprintf(f, "%s stage/keys/slab/check %u/%u/%u/%u vs %u/%u/%u/%u\n", prefix,
                 a.limits.two_stage, a.limits.prune_keys, a.limits.prune_slab, a.check,
                 b.limits.two_stage, b.limits.prune_keys, b.limits.prune_slab, b.check);
}

constexpr const StartupDsaDispatch* compiled_dispatch_record =
    KIMI_PREFILL_DSA_THRESH ? &startup_dsa_dispatch : nullptr;

template<class Exchange>
inline auto exchange_dispatch_digest(StartupDigest& digest, const StartupDsaDispatch* record, Exchange exchange) {
    if (record) digest.switch_flags |= kStartupSwitchDsaDispatch;
    auto status = exchange("digest", digest, startup_digest_print_diff);
    if (status == 0 && record)
        status = exchange("prefill DSA thresholds", *record, startup_dispatch_print_diff);
    return status;
}

}  // namespace kimi
