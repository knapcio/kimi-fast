#pragma once

#include "../prefill_v7/moe_down_plan.h"
// startup_digest.h — Cross-rank startup agreement record and its NVMe prefix-cache fingerprint (host-only, no CUDA).
//
// Every follower receives rank 0's StartupDigest at boot and refuses to serve unless all bytes are equal (memcmp).
// Any build-time or run-time setting that changes which collectives run, their order, or a decision every rank must
// take identically has to appear here exactly: as a named field or a fixed bit, never as a hash that can collide.
// The NVMe cache hashes the canonical KIMIV807 layout, extended with effective MoE masks for decode tails.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace kimi {

constexpr uint32_t kStartupDigestLayerWords = 3u;  // per-layer bitmaps, 96 bits >= KIMI_NUM_LAYERS (93)
constexpr uint32_t kStartupDigestPriorBins  = 5u;  // DSPARK_IRLS_NUM_BINS warm-prior intercepts

struct StartupDigest {
    uint64_t magic;
    uint32_t world_size;
    uint32_t num_layers;
    uint32_t tp6_sharded_moe_dense;
    uint32_t dspark_loaded;  // Bits 0..2: loaded, confidence weight, confidence bias.
    uint32_t max_context;    // Physical legacy KV capacity (kv_cap); the logical limit is max_context_tokens.
    uint32_t spec_budget_B;
    uint32_t spec_width_W;
    uint32_t spec_depth_D;
    uint32_t spec_beam_passes;  // startup_digest_spec_passes()
    uint32_t dspark_nvfp4;
    uint32_t dspark_dinkelbach;
    uint32_t sam_enabled;
    uint32_t sam_bypass;
    uint32_t sam_ready;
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
    // Fields below are compared at startup. The cache key projects state-affecting flags into the KIMIV807 layout.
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
    uint32_t reserved_zero;  // always 0; keeps the size a multiple of 8 so the struct has no padding
};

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
constexpr uint32_t kStartupConfigOnePassForceRedoShift = 16u;  // bits 16..31: its period N (1..65535)
// use_prefill_v7 bit 3, KIMI_SHORT_SUFFIX_DECODE_PASS: C=1 sharded suffixes of 1..16 tokens run as decode passes, so
// published prefill state carries decode arithmetic. Inside the NVMe fingerprint, whose hashed layout then also
// covers the effective per-layer WHT masks (startup_digest_fingerprint_bytes).
constexpr uint32_t kStartupPrefillShortSuffixDecode = 1u << 3;
// KIMI_PACKED_PREFILL: paired expert pass and its control votes; the published states are those of separate
// prefills (fallback replay), so it stays out of the NVMe fingerprint.
constexpr uint32_t kStartupConfigPackedPrefill = 1u << 11;
// Build switch KIMI_MOE_DOWN_Q1417: decode MoE Down sums in Q14.17 fixed point instead of FP32 partials. It changes
// every MoE layer's decode output and so the committed KV / KDA states, so it also enters the NVMe fingerprint (as
// sched_ready bit kStartupFingerprintMoeDownQ1417Bit of the fingerprint copy; no live sched_ready field uses it:
// live bits 28 / 29 are the DSpark step variants, masked out of the copy).
constexpr uint32_t kStartupConfigMoeDownQ1417 = 1u << 7;
constexpr uint32_t kStartupFingerprintMoeDownQ1417Bit = 30u;
static_assert(kStartupFingerprintMoeDownQ1417Bit != 28u && kStartupFingerprintMoeDownQ1417Bit != 29u,
              "the Q14.17 fingerprint bit must not alias a live sched_ready bit");
// Replicated prefill router wire format (KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS) and its optional dense replay
// (KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK). Both affect collective agreement; bit-exact, so not in the NVMe fingerprint.
constexpr uint32_t kStartupConfigCompactRouterRows = 1u << 15;
constexpr uint32_t kStartupConfigRouterRowsCheck   = 1u << 14;

constexpr uint32_t startup_router_row_flags(bool compact, bool check) {
    return (compact ? kStartupConfigCompactRouterRows : 0u) | (check ? kStartupConfigRouterRowsCheck : 0u);
}

// Mid-size Down uses two column-sliced RS messages in place of one full-width scatter (KIMI_PREFILL_DOWN_TWO_PASS;
// KIMI_PREFILL_DOWN_TWO_PASS_CHECK adds a vote per chunk). Bit-exact, so not in the NVMe fingerprint.
constexpr uint32_t kStartupConfigDownTwoPass = 1u << 13;
constexpr uint32_t kStartupConfigDownCheck = 1u << 12;

constexpr uint32_t startup_dspark_down_flags(bool dspark, kimi_v7::DownBuild mode) {
    return (dspark ? kStartupConfigEnableDspark : 0u) |
           (mode != kimi_v7::DownBuild::Single ? kStartupConfigDownTwoPass : 0u) |
           (mode == kimi_v7::DownBuild::Checked ? kStartupConfigDownCheck : 0u);
}

// use_prefill_v7 bit 2, KIMI_PREFILL_ALPHA_ON_WEIGHTS active (--turbo, prefill v7, pre-WHT FC1): other FC1 arithmetic,
// so it is compared at startup and stays inside the NVMe fingerprint.
constexpr uint32_t kStartupPrefillAlphaOnWeights = 1u << 2;

constexpr bool prefill_alpha_active(bool turbo, bool prefill_v7, bool prewht_fc1) {
    return turbo && prefill_v7 && prewht_fc1;
}

inline void startup_digest_prefill_alpha(StartupDigest& d, bool scale_block_accum) {
    if (scale_block_accum) d.use_prefill_v7 |= kStartupPrefillAlphaOnWeights;
}

constexpr size_t kStartupDigestFingerprintBytes = offsetof(StartupDigest, horizon_step_ms_bits);
static_assert(kStartupDigestFingerprintBytes == 136u, "the NVMe fingerprint covers exactly the KIMIV807 layout");
static_assert(offsetof(StartupDigest, spec_beam_passes) == 40u && offsetof(StartupDigest, spec_dyn_m8_bits) == 120u &&
                  offsetof(StartupDigest, batch_spec_cfg) == 132u,
              "pre-existing StartupDigest fields keep their offsets");
static_assert(sizeof(StartupDigest) == 232u, "StartupDigest wire size is 232 bytes");
static_assert(std::is_trivially_copyable<StartupDigest>::value && std::is_standard_layout<StartupDigest>::value,
              "StartupDigest is sent and compared as raw bytes");
static_assert(std::has_unique_object_representations<StartupDigest>::value,
              "StartupDigest must have no padding bytes (memcmp compares every byte)");

static constexpr uint64_t KIMI_V8_DIGEST_MAGIC  = 0x4B494D4956383138ull;  // "KIMIV818" (wire handshake)
static constexpr uint64_t KIMI_V8_NVME_FP_MAGIC = 0x4B494D4956383037ull;  // "KIMIV807" (persistent L2 cache compat)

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
// spec_beam_passes takes the one-pass value. use_prefill_v7 bit 1 (one-pass C=1 prefill plan) is masked: it publishes
// the chunk plan's KV and KDA states. config_flags bit 7 (KIMI_MOE_DOWN_Q1417) is carried into sched_ready bit 30 of
// the copy: other decode MoE arithmetic. Every other field after the KIMIV807 layout is zeroed and not hashed,
// except in decode-tail builds (use_prefill_v7 bit 3): their hashed layout extends to the effective WHT masks.
inline StartupDigest startup_digest_fingerprint_input(const StartupDigest& d, const StartupDigestCacheKey& k) {
    StartupDigest fp = d;
    fp.magic          = KIMI_V8_NVME_FP_MAGIC;
    fp.use_prefill_v7 &= ~((1u << 1u) | (1u << 26u) | (1u << 27u) | (1u << 29u) | (1u << 30u) | (1u << 31u));
    fp.dspark_loaded  &= 1u;  // preserves the H-2 fingerprint for the same environment overrides
    fp.kv_pool_tokens = k.kv_pool_tokens;
    fp.spec_budget_B  = k.spec_budget_B;
    fp.spec_depth_D   = k.spec_depth_D;
    fp.spec_beam_passes = startup_digest_spec_passes(1u, 0u, 1000u);
    fp.spec_dyn_m8_bits = 0x3f800000u;
    fp.batch_spec_cfg = (fp.batch_spec_cfg & ~0xFFFFu) | (k.max_decode_m << 8u) | 6u;
    fp.spec_dyn_m     &= 1u;
    fp.opt_flags      &= ~(1u << 10u);  // per-sequence SAM drafting in batched steps: draft-only
    fp.sharded_kv     &= (1u | (0x7FFu << 18u));
    fp.sched_ready    &= (1u | (0xFFu << 3u) | (1u << 12u) | (1u << 13u) | (1u << 14u) | (1u << 15u) |
                          (3u << 22u) | (1u << 25u) | (1u << 27u));
    if ((d.config_flags & kStartupConfigMoeDownQ1417) != 0u) fp.sched_ready |= 1u << kStartupFingerprintMoeDownQ1417Bit;
    if (k.kda_slab_slots != 0u) fp.kda_slab_slots = k.kda_slab_slots;
    std::memset(reinterpret_cast<unsigned char*>(&fp) + kStartupDigestFingerprintBytes, 0,
                sizeof(fp) - kStartupDigestFingerprintBytes);
    if (d.use_prefill_v7 & kStartupPrefillShortSuffixDecode) {
        std::memcpy(fp.moe_wht_in_layers, d.moe_wht_in_layers, sizeof(fp.moe_wht_in_layers));
        std::memcpy(fp.moe_wht_out_layers, d.moe_wht_out_layers, sizeof(fp.moe_wht_out_layers));
    }
    return fp;
}

// Decode tails publish state computed with the effective per-layer sign masks.
inline size_t startup_digest_fingerprint_bytes(const StartupDigest& d) {
    return (d.use_prefill_v7 & kStartupPrefillShortSuffixDecode) != 0u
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
    KIMI_STARTUP_DIGEST_FIELD(dspark_nvfp4),        KIMI_STARTUP_DIGEST_FIELD(dspark_dinkelbach),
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
    KIMI_STARTUP_DIGEST_FIELD(reserved_zero),
};
#undef KIMI_STARTUP_DIGEST_FIELD

// Prints one line per differing field (array fields per word) and returns how many fields differ.
inline uint32_t startup_digest_print_diff(FILE* out, const char* prefix, const StartupDigest& local,
                                          const StartupDigest& r0) {
    const auto* a = reinterpret_cast<const unsigned char*>(&local);
    const auto* b = reinterpret_cast<const unsigned char*>(&r0);
    uint32_t n_diff = 0u;
    for (const StartupDigestField& f : kStartupDigestFields) {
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

}  // namespace kimi
