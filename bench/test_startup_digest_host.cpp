// test_startup_digest_host.cpp — Host-only checks of the cross-rank StartupDigest (src/startup_digest.h).
//
//   1. Layout: the field table covers every byte once, pre-existing fields keep their KIMIV807 offsets.
//   2. Pass-2 band: every legal (pass count, band) combination encodes to its own spec_beam_passes value, including
//      the band [0, 0] versus the full band [0, 1000]; the one-pass default keeps the value 1.
//   3. Horizon cost model: two models whose old 32-bit tag collided give different digests; the default (94.6 / 7.0)
//      and a -DKIMI_HORIZON_STEP_MS=84.6 -DKIMI_HORIZON_ROW_MS=5.39 build differ in exactly the two cost fields; every
//      DSpark warm-prior value (slope, five intercepts, refit interval, counts, curvature) is compared exactly.
//   3c. Estimator variants: an early first refit and the short-prompt prior each change only dspark_irls_variant
//      (and not the NVMe fingerprint); the all-off build's complete wire bytes are pinned; every short-prompt prior
//      value is compared exactly in its own record, and the record's report names the differing fields.
//   3b. Remote-KV cache: the all-off build sets config_flags bit 1 (src/remote_kv_cache.h), a build without the cache
//      differs from it in exactly config_flags, and both have the same NVMe fingerprint.
//   4. NVMe fingerprint: the canonical input of the all-off build is pinned byte for byte (it equals the KIMIV807
//      input of the previous layout and the v1.5.0 default), and pass count / band, horizon model and every
//      startup-only field leave it unchanged; the Q14.17 decode MoE Down build switch (config_flags bit 7) changes it.
//   4b. --turbo FP8 routed-MoE prefill: the compiled switch is a startup-only difference without --turbo; with
//      --turbo its effective bits give NVMe entries of their own.
//   4c. Bit table: every switch bit of config_flags, sched_ready and use_prefill_v7 is its own (no two switches share
//      a bit) and keeps its fingerprint property.
//   4d. switch_flags: every package switch outside config_flags has its own bit; the wire-only switches keep the
//      fingerprint, the arithmetic ones (kStartupSwitchFingerprintMask) each move it, also together. The multi-bit
//      fields (KIMI_TURBO_DECODE_DYNK policy / threshold) overlap nothing; each (policy, threshold) under --turbo keys its
//      own NVMe entries while the compiled bit alone keeps the default-mode key.
//   5. Mismatch report: names exactly the differing fields.
//   6. Switch tables: every build switch with a StartupDigest bit has its own bit (no overlap with another switch or
//      with a bit the default build sets) and its NVMe-fingerprint property, the all-off build keeps its bytes and its
//      fingerprint, and every decision-policy switch has its own bit, so any two settings give different versions.
//   7. v1.6.0 default build (the switches of kimi_switches.mk KIMI_DEFAULT_ON_SWITCHES at their header default 1): its
//      wire bytes, NVMe fingerprint input and short-prompt prior record are pinned; it differs from the all-off build
//      in exactly mla_mirror_window, use_prefill_v7, sched_policy_version, config_flags, dspark_irls_variant and
//      switch_flags; its NVMe fingerprint differs from the all-off (v1.5.0, and v1.5.1 default) one by exactly
//      KIMI_WIDE_DECODE_FAST (use_prefill_v7 bit 4) and KIMI_PARTIAL_TIP_CACHE (switch_flags bit 12), so it keys NVMe
//      entries of its own, in default mode and with --turbo, also against v1.5.2.
//   8. KIMI_POLICY_FILE (v1.7.0): agreed through the policy-file revision (+20), never bit 31 (the v1.6.1 turbo control
//      policy); the default build equals the v1.6.1 model except the wire-only KIMI_PREFILL_COMM_OPT bits (wire crc
//      0x2b7bd2e6 without them, same NVMe key), --turbo keeps v1.6.1's 0x9c0000de and control fingerprint 0xba8fb174
//      (wire crc 0xfa52bea4 without the comm bits), and a policy-file build fails at the digest against one without, with a report that names the switch.
//
// Most checks start from the all-off build (every switch of KIMI_DEFAULT_ON_SWITCHES at 0, the v1.5.0 configuration)
// and toggle one setting; check 7 relates it to the default build.
// Build: make build/test_startup_digest_host (no CUDA toolkit required).
#if !defined(KIMI_MLA_MIRROR_FIRST_TOKENS) && !defined(KIMI_MLA_MIRROR_CAPACITY_TOKENS)
#define TEST_DEFAULT_MIRROR_WINDOW
#endif
#if !defined(KIMI_PREFILL_DSA_THRESH) && !defined(KIMI_PREFILL_DSA_TWO_STAGE_MIN_TOKENS) && \
    !defined(KIMI_PREFILL_DSA_PRUNE_MIN_KEYS) && !defined(KIMI_PREFILL_DSA_SLAB_PRUNE_MIN)
#define TEST_DEFAULT_DSA_DISPATCH
#endif
#include "mla_local_mirror.h"
#include "startup_digest.h"
#include "slab18.h"
#include "s18_shared.h"
#include "edv_special.h"
#include "decode_pipeline_layout.h"
#include "../prefill/moe_down_plan.h"
#include "profile_schedule.h"
#include "remote_kv_cache.h"
#include "kimi_nvme_cache.h"
#include "../sched/sched_policy_version.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
            std::printf(__VA_ARGS__);                                      \
            std::printf("\n");                                             \
            g_fail++;                                                      \
        }                                                                  \
    } while (0)

using kimi::StartupDigest;

uint32_t fbits(float v) { return kimi::startup_digest_float_bits(v); }

// All-off build (every switch of KIMI_DEFAULT_ON_SWITCHES at 0; the v1.5.0 default): 6 ranks, 93 layers, sharded 2M KV pool, prefill v7, DSpark with confidence head, SAM on,
// T = 0, seed 42, C <= 16, NVMe cache on, MXFP8 + Z2B weights (no --turbo, no v7 repack). Field values as the engine
// computes them in agree_startup_digest / fill_digest_extension.
StartupDigest all_off_build_digest(kimi_v7::DownBuild down = kimi_v7::DownBuild::Single) {
    StartupDigest d{};
    d.magic = kimi::KIMI_V8_DIGEST_MAGIC;
    d.world_size = 6u;
    d.num_layers = 93u;
    d.tp6_sharded_moe_dense = 1u;
    d.dspark_loaded = 7u;
    d.max_context = 4096u;
    d.spec_budget_B = 12u;
    d.spec_width_W = 4u;
    d.spec_depth_D = 7u;
    d.spec_beam_passes = kimi::startup_digest_spec_passes(1u, 0u, 1000u);
    d.dspark_nvfp4 = fbits(0.45f);
    d.mla_mirror_window = 0u;
    d.sam_enabled = 1u;
    d.sam_bypass = 1u | kimi::kStartupCopyStopLimit;
    d.sam_ready = 1u;
    d.temp_bits = fbits(0.0f);
    d.seed_lo = 42u;
    d.seed_hi = 0u;
    d.use_prefill_v7 = 1u | (1u << 31) | (7u << 5) | (4u << 8) | (1u << 16) | (3u << 17) | (7u << 19) | (15u << 25) |
                       (1u << 30);
    d.sched_ready = 1u | (1u << 2) | (1u << 12) | (1u << 13) | (1u << 14) | (1u << 24) | (1u << 17) | (1u << 18) |
                    (1u << 19) | (1u << 20) | (1u << 21);
    d.max_concurrency = 16u;
    d.sharded_kv = 1u | (16384u << 1u) | (((262144u - 81920u) >> 8u) << 18u);
    d.kv_pool_tokens = 2097152u;
    d.debug_bcast_tree = (7u << 1) | (1u << 5) | (7u << 8) | (1u << 15) | (16u << 16u) | (64u << 24u);
    d.opt_flags = 0x3FFu | (0x3FFu << 11) | (0xFu << 22) | (7u << 27) | (1u << 31) | (1u << 21) | (1u << 26);
    d.pf_v7_chunk_m = 4096u;
    d.kda_slab_slots = 22u;
    d.spec_dyn_m = 1u | (8u << 1u) | (128u << 6u) | (4u << 19u) | (1u << 26u) | (1u << 27u) | (1u << 28u) |
                   (1u << 29u) | (1u << 30u) | (1u << 31u);
    d.spec_dyn_m4_bits = fbits(0.35f);
    d.spec_dyn_m8_bits = fbits(0.80f);
    d.decode_split_shared = 1;
    d.batch_digest_interval = 64u;
    d.batch_spec_cfg = 8u | (64u << 8u) | (1024u << 16u);
    d.horizon_step_ms_bits = fbits(94.6f);
    d.horizon_row_ms_bits = fbits(7.0f);
    d.horizon_turbo_step_ms_bits = fbits(75.3f);
    d.horizon_turbo_row_ms_bits = fbits(4.05f);
    d.sched_policy_version = 1u;
    d.max_context_tokens = 2097152u;
    d.max_seq_pages = 8192u;
    d.config_flags = kimi::kStartupConfigEnableDspark | kimi::kStartupConfigRemoteKvCache;
    d.switch_flags = kimi::startup_down_switch_flags(down);
    for (uint32_t l = 1u; l < 93u; l++) {  // layer 0 is dense; MoE layers 1..92 all factored
        d.moe_wht_in_layers[l >> 5u] |= 1u << (l & 31u);
        d.moe_wht_out_layers[l >> 5u] |= 1u << (l & 31u);
    }
    // Default margin-IRLS warm prior (kimi_dspark_tree.h, kWarmMarginIntercepts).
    d.dspark_warm_margin_slope_bits = fbits(0.67f);
    const float b[5] = {-1.41f, -1.79f, -2.25f, -2.25f, -2.23f};
    for (uint32_t k = 0u; k < 5u; k++) d.dspark_warm_margin_intercept_bits[k] = fbits(b[k]);
    d.dspark_irls_refit_interval = 100u;
    d.dspark_irls_warm_counts_bits = fbits(200.0f);
    d.dspark_irls_warm_curvature_bits = fbits(40.0f);
    return d;
}

// v1.6.0 default build: the all-off build with every switch of KIMI_DEFAULT_ON_SWITCHES (kimi_switches.mk) at its
// header default 1, without --turbo. Field values as agree_startup_digest / fill_digest_dspark_prior compute them;
// the other default-on switches have no StartupDigest bit (bit-identical kernels, or agreed by the readiness vote:
// KIMI_DSA_GLOBAL_THRESHOLD, KIMI_LONGCTX_CTRL_SLIM), and the --turbo-only bits stay 0 without --turbo. The model's
// all-off policy word is a placeholder, so the default one is the real version with the three serving policies.
StartupDigest default_build_digest() {
    StartupDigest d = all_off_build_digest();
    d.switch_flags |= kimi::kStartupSwitchMlaMirror;                // KIMI_MLA_LOCAL_MIRROR (wire only)
    d.switch_flags |= kimi::kStartupSwitchMlaMirrorCompact;        // KIMI_MLA_MIRROR_COMPACT (wire only, v1.6.0)
    d.switch_flags |= kimi::kStartupSwitchVision;                  // KIMI_VISION image protocol (wire only, v1.6.0)
    d.mla_mirror_window = kimi::startup_digest_mirror_window(2304u, 32768u);  // its default window (wire only)
    d.use_prefill_v7 |= kimi::kStartupPrefillWideDecodeFast;        // KIMI_WIDE_DECODE_FAST (fingerprint)
    d.switch_flags |= kimi::startup_router_row_flags(true, false);  // KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS (wire only)
    d.switch_flags |= kimi::kStartupSwitchPartialTip;              // KIMI_PARTIAL_TIP_CACHE (fingerprint, v1.6.0)
    d.switch_flags |= kimi::kStartupPrefillGeometry;               // prefill v7 workspace geometry vote (wire only)
    d.switch_flags |= kimi::kStartupSwitchDsaDispatch;             // KIMI_PREFILL_DSA_THRESH record (wire only)
    d.switch_flags |= kimi::kStartupSwitchTurboDecodeDynk;         // KIMI_TURBO_DECODE_DYNK compiled (wire only)
    // KIMI_PREFILL_COMM_OPT (v1.7.0): switch_flags bit 31 and the split MoE Down reduce-scatter in opt_flags bit 30
    // (wire only).
    kimi::startup_digest_prefill_comm(d, true, false);
    // KIMI_WIDE_COPY_ADAPTIVE (v1.6.0): copy policy 1 in sam_bypass bits 1..2 (outside the NVMe key) and +104 in the
    // decision-policy revision.
    d.sam_bypass |= kimi::startup_copy_policy_bits(0u);
    d.sched_policy_version = SCHED_V7_POLICY_VERSION(1u, SCHED_V7_CACHE_POLICIES) + 104u;
    d.config_flags |= (1u << kimi::kStartupConfigTurboPrefillFp8Shift) |  // compiled --turbo switches (startup only)
                      kimi::kStartupConfigTurboKdaFp16 | kimi::kStartupConfigTurboMlaTc | kimi::kStartupConfigTurboDsaTc;
    d.dspark_irls_variant = kimi::startup_digest_irls_variant(24u, 1u);  // KIMI_IRLS_FIRST_REFIT=24, KIMI_IRLS_SHORT_PRIOR=1
    return d;
}

// The same build started with --turbo (HYBRID profile, EDV cap 36, EDV-aware horizon, BF16-wire c_ms; the default build
// also with decode dynamic K in this build's mode, adaptive by default, and the guarded control-token rows): `all_off` selects the all-off build.
StartupDigest turbo_build_digest(bool all_off) {
    StartupDigest d = all_off ? all_off_build_digest() : default_build_digest();
    d.dspark_irls_variant = kimi::startup_digest_irls_variant(all_off ? 0u : 24u, all_off ? 0u : 1u, true);
    d.sched_ready |= (1u << 15) | (2u << 22) | (36u << 3) | (1u << 26) | (1u << 27);
    if (!all_off) {
        d.sched_ready |= kimi::kStartupSchedTurboMlaTc | kimi::kStartupSchedTurboDsaTc;
        d.use_prefill_v7 |= (1u << kimi::kStartupPrefillTurboFp8Shift) | kimi::kStartupPrefillTurboKdaFp16;
        d.config_flags |= kimi::kStartupConfigTurboCmsWide | kimi::kStartupConfigTurboBatchEdv;
        d.switch_flags |= kimi::startup_decode_dynk_bits(true, kimi::kDynkPolicyCode, true) | kimi::kStartupSwitchEdvSpecial;
    }
    return d;
}

kimi::StartupDigestCacheKey default_cache_key() {
    kimi::StartupDigestCacheKey k{};
    k.kv_pool_tokens = 2097152u;
    k.spec_budget_B = 6u;
    k.spec_depth_D = 5u;
    k.max_decode_m = 16u;
    k.kda_slab_slots = 22u;
    return k;
}

// The legacy (KIMIV817) wire words 2..33 of the all-off build above and its KIMIV807 fingerprint input, both computed
// with the pre-extension StartupDigest and canonicalisation code.
constexpr uint32_t kLegacyWireWords[34] = {
    0x56383137u, 0x4b494d49u, 0x00000006u, 0x0000005du, 0x00000001u, 0x00000007u,
    0x00001000u, 0x0000000cu, 0x00000004u, 0x00000007u, 0x00000001u, 0x3ee66666u,
    0x00000000u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000000u, 0x0000002au,
    0x00000000u, 0xde3f04e1u, 0x013e7005u, 0x00000010u, 0x0b008001u, 0x00200000u,
    0x4010872eu, 0xbffffbffu, 0x00001000u, 0x00000016u, 0xfc202011u, 0x3eb33333u,
    0x3f4ccccdu, 0x00000001u, 0x00000040u, 0x04004008u,
};
constexpr uint32_t kAllOffFingerprintWords[34] = {
    0x56383037u, 0x4b494d49u, 0x00000006u, 0x0000005du, 0x00000001u, 0x00000001u,
    0x00001000u, 0x00000006u, 0x00000004u, 0x00000005u, 0x00000001u, 0x3ee66666u,
    0x00000000u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000000u, 0x0000002au,
    0x00000000u, 0x123f04e1u, 0x00007001u, 0x00000010u, 0x0b000001u, 0x00200000u,
    0x4010872eu, 0xbffffbffu, 0x00001000u, 0x00000016u, 0x00000001u, 0x3eb33333u,
    0x3f800000u, 0x00000001u, 0x00000040u, 0x04001006u,
};
constexpr uint32_t kAllOffFingerprintCrc = 0x06a76a15u;  // crc32c(fingerprint input, 136 B, 0x517CC1B7)
// v1.7.0 default build (default_build_digest): crc32c of all 240 wire bytes, its NVMe fingerprint input (136 B) and
// the crc32c of that input, and the crc32c of its 40-byte short-prompt prior record. The fingerprint words equal the
// all-off ones except word 12 (KIMI_PARTIAL_TIP_CACHE) and word 19 (use_prefill_v7 bit 4, KIMI_WIDE_DECODE_FAST).
// v1.6.0's default build had wire crc 0x2b7bd2e6 and the same fingerprint (v1.7.0 adds wire-only bits); v1.5.2's
// default build had wire crc 0x5f09149c and fingerprint crc 0x44986f72 (word 19 only); v1.5.1's had wire crc
// 0xac174627 and the all-off fingerprint.
constexpr uint32_t kDefaultWireCrc = 0x778238cau;
constexpr uint32_t kDefaultFingerprintWords[34] = {
    0x56383037u, 0x4b494d49u, 0x00000006u, 0x0000005du, 0x00000001u, 0x00000001u,
    0x00001000u, 0x00000006u, 0x00000004u, 0x00000005u, 0x00000001u, 0x3ee66666u,
    0x00001000u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000000u, 0x0000002au,
    0x00000000u, 0x123f04f1u, 0x00007001u, 0x00000010u, 0x0b000001u, 0x00200000u,
    0x4010872eu, 0xbffffbffu, 0x00001000u, 0x00000016u, 0x00000001u, 0x3eb33333u,
    0x3f800000u, 0x00000001u, 0x00000040u, 0x04001006u,
};
constexpr uint32_t kDefaultFingerprintCrc = 0x80295202u;
constexpr uint32_t kDefaultShortPriorCrc = 0x55ac4362u;
// crc32c of all 240 wire bytes of the all-off build above (KIMIV819 layout; switch_flags and profile_every 0).
constexpr uint32_t kAllOffWireCrc = 0x62d0e6adu;

uint32_t fingerprint_crc(const StartupDigest& d) {
    const StartupDigest fp = kimi::startup_digest_fingerprint_input(d, default_cache_key());
    return nvme_cache_crc32c(&fp, kimi::startup_digest_fingerprint_bytes(d), 0x517CC1B7u);
}

bool same_fingerprint_input(const StartupDigest& a, const StartupDigest& b) {
    const StartupDigest fa = kimi::startup_digest_fingerprint_input(a, default_cache_key());
    const StartupDigest fb = kimi::startup_digest_fingerprint_input(b, default_cache_key());
    return std::memcmp(&fa, &fb, sizeof(StartupDigest)) == 0;
}

void test_down_two_pass() {
    for (uint32_t m = 1u; m <= 4096u; ++m) {
        const uint32_t old_step = m <= 1170u ? 28u : (m <= 2340u ? 14u : 8u);
        CHECK(kimi_v7::postwht_down_ob_step(m, false) == old_step, "legacy step at M=%u", m);
        const uint32_t step = kimi_v7::postwht_down_ob_step(m, true);
        CHECK(step == ((m >= 512u && m <= 1170u) ? 14u : old_step), "split step at M=%u", m);
        if (step != old_step) {
            CHECK(((m + 5u) / 6u) * step * 128u * 4u <= (4u << 20u), "peer slot at M=%u", m);
        }
    }
    const auto old = all_off_build_digest();
    const auto split = all_off_build_digest(kimi_v7::DownBuild::Split);
    const auto checked = all_off_build_digest(kimi_v7::DownBuild::Checked);
    CHECK((old.switch_flags ^ split.switch_flags) == kimi::kStartupSwitchDownTwoPass &&
          std::memcmp(&old, &split, sizeof(old)) && same_fingerprint_input(old, split),
          "Down wire schedule must differ only at startup");
    CHECK((split.switch_flags ^ checked.switch_flags) == kimi::kStartupSwitchDownCheck &&
          std::memcmp(&split, &checked, sizeof(split)) && same_fingerprint_input(split, checked),
          "Down check vote must differ only at startup");
}

void test_layout() {
    std::printf("[TEST] StartupDigest layout: %zu bytes, fingerprint covers %zu\n", sizeof(StartupDigest),
                kimi::kStartupDigestFingerprintBytes);
    uint32_t next = 0u;
    for (const auto& f : kimi::kStartupDigestFields) {
        CHECK(f.offset == next, "field %s at offset %u, expected %u (gap or overlap)", f.name, f.offset, next);
        CHECK(f.size == 4u || f.size == 8u || f.size == 4u * kimi::kStartupDigestLayerWords ||
                  f.size == 4u * kimi::kStartupDigestPriorBins,
              "field %s size %u", f.name, f.size);
        next = f.offset + f.size;
    }
    CHECK(next == sizeof(StartupDigest), "field table covers %u of %zu bytes", next, sizeof(StartupDigest));
    // The KIMIV807 / KIMIV817 layout: magic, then 32 consecutive 32-bit fields.
    const char* legacy[] = {"world_size",       "num_layers",       "tp6_sharded_moe_dense", "dspark_loaded",
                            "max_context",      "spec_budget_B",    "spec_width_W",          "spec_depth_D",
                            "spec_beam_passes", "dspark_nvfp4",     "mla_mirror_window",     "sam_enabled",
                            "sam_bypass",       "sam_ready",        "temp_bits",             "seed_lo",
                            "seed_hi",          "use_prefill_v7",   "sched_ready",           "max_concurrency",
                            "sharded_kv",       "kv_pool_tokens",   "debug_bcast_tree",      "opt_flags",
                            "pf_v7_chunk_m",    "kda_slab_slots",   "spec_dyn_m",            "spec_dyn_m4_bits",
                            "spec_dyn_m8_bits", "decode_split_shared", "batch_digest_interval", "batch_spec_cfg"};
    for (uint32_t i = 0u; i < 32u; i++) {
        const auto& f = kimi::kStartupDigestFields[i + 1u];
        CHECK(std::strcmp(f.name, legacy[i]) == 0 && f.offset == 8u + 4u * i, "legacy field %u is %s at %u", i,
              f.name, f.offset);
    }
    CHECK(kimi::KIMI_V8_DIGEST_MAGIC == 0x4B494D4956383139ull, "wire magic is not KIMIV819");
    CHECK(kimi::KIMI_V8_NVME_FP_MAGIC == 0x4B494D4956383037ull, "NVMe magic is not KIMIV807");
}

// Inverse of startup_digest_spec_passes for legal values.
bool decode_passes(uint32_t v, uint32_t& passes, uint32_t& lo, uint32_t& hi) {
    if (v == 1u) {
        passes = 1u, lo = 0u, hi = 1000u;
        return true;
    }
    if (((v >> 28u) & 1u) == 0u || (v >> 29u) != 0u) return false;
    passes = v & 0xFFu, lo = (v >> 8u) & 0x3FFu, hi = (v >> 18u) & 0x3FFu;
    return true;
}

void test_mirror_window() {
    const auto off = all_off_build_digest();
#ifdef TEST_DEFAULT_MIRROR_WINDOW
    namespace mirror = kimi::mla_mirror;
    static_assert(mirror::first_length == 2304u && mirror::capacity == (KIMI_MLA_MIRROR_COMPACT ? 32768u : 16384u), "default mirror window");
    static_assert(kimi::startup_digest_mirror_window(mirror::first_length, mirror::capacity) ==
                      (2304u | ((mirror::capacity / 256u) << 18u)),
                  "default mirror handshake");
    static_assert(kimi::startup_digest_mirror_window(8192u, 16384u) == 0u, "v1.5.1 mirror handshake");
#if !KIMI_MLA_LOCAL_MIRROR_CHECK
    static_assert(mirror::base_bytes(24u) == (432ull << 20), "default mirror reservation");
#endif
#endif
    for (uint32_t cap = 16384; cap <= 131072; cap += 256) {
        for (uint32_t first = 2049; first <= cap; first = (first / 256 + 1) * 256) {
            auto on = off;
            on.switch_flags |= kimi::kStartupSwitchMlaMirror;
            on.mla_mirror_window = kimi::startup_digest_mirror_window(first, cap);
            const uint32_t encoded_first = on.mla_mirror_window ? on.mla_mirror_window & 0x3ffffu : 8192u;
            const uint32_t encoded_cap = on.mla_mirror_window ? (on.mla_mirror_window >> 18u) * 256u : 16384u;
            CHECK(encoded_first == first && encoded_cap == cap,
                  "wire window %u..%u", first, cap);
            CHECK(same_fingerprint_input(off, on), "mirror window changed cache key");
        }
    }
}

void test_profile_schedule() {
    uint32_t every = 1u;
    CHECK(kimi::parse_profile_every(nullptr, every) && every == 0u, "unset cadence");
    for (auto v : {"", "0", "-1", "+1", " 2", "2 ", "2x", "1.5", "4294967296"})
        CHECK(!kimi::parse_profile_every(v, every), "invalid cadence '%s' accepted", v);
    for (auto v : {"1", "02", "4294967295"})
        CHECK(kimi::parse_profile_every(v, every), "valid cadence '%s' refused", v);
    CHECK(every == UINT32_MAX, "maximum cadence truncated");
    kimi::ProfileSchedule legacy, periodic;
    periodic.every = 2;
    for (unsigned step = 1; step <= 16; ++step) {
        CHECK(legacy.advance() == (step == 4), "one-shot at %u", step);
        CHECK(periodic.advance() == (step % 2 == 0), "periodic at %u", step);
    }
    periodic.every = 1;
    CHECK(periodic.advance() && periodic.advance(), "every step");
    auto base = all_off_build_digest(), encoded = base;
    kimi::startup_digest_set_profile(encoded, nullptr);
    CHECK(std::memcmp(&base, &encoded, sizeof(base)) == 0, "disabled digest changed");
    kimi::startup_digest_set_profile(encoded, &legacy);
    CHECK(std::memcmp(&base, &encoded, sizeof(base)) == 0, "one-shot depends on follower environment");
    kimi::startup_digest_set_profile(encoded, &periodic);
    auto other = encoded;
    periodic.every = 2;
    kimi::startup_digest_set_profile(other, &periodic);
    CHECK(encoded.profile_every == 1 && other.profile_every == 2, "wrong startup cadence");
    CHECK(std::memcmp(&base, &encoded, sizeof(base)) && std::memcmp(&encoded, &other, sizeof(base)),
          "periodic configurations agree");
    CHECK(same_fingerprint_input(base, other), "profiling changed the NVMe fingerprint");
}

void test_pass_band_encoding() {
    std::printf("[TEST] spec_beam_passes: every legal pass count / pass-2 band is distinct\n");
    CHECK(kimi::startup_digest_spec_passes(1u, 0u, 1000u) == 1u, "one-pass default changed its value");
    const uint32_t zero_band = kimi::startup_digest_spec_passes(2u, 0u, 0u);
    const uint32_t full_band = kimi::startup_digest_spec_passes(2u, 0u, 1000u);
    CHECK(zero_band != full_band, "bands [0,0] and [0,1000] encode to the same value 0x%08x", zero_band);
    StartupDigest a = all_off_build_digest(), b = all_off_build_digest();
    a.spec_beam_passes = zero_band;
    b.spec_beam_passes = full_band;
    CHECK(std::memcmp(&a, &b, sizeof(a)) != 0, "two-pass digests with bands [0,0] and [0,1000] are equal");
    uint32_t n = 0u, bad = 0u;
    for (uint32_t lo = 0u; lo <= 1000u; lo++) {
        for (uint32_t hi = lo; hi <= 1000u; hi++) {
            const uint32_t v = kimi::startup_digest_spec_passes(2u, lo, hi);
            uint32_t p = 0u, l = 0u, h = 0u;
            if (!decode_passes(v, p, l, h) || p != 2u || l != lo || h != hi || v == 1u) bad++;
            n++;
        }
    }
    CHECK(bad == 0u, "%u of %u two-pass combinations do not round-trip", bad, n);
}

void test_horizon_collision() {
    std::printf("[TEST] Horizon cost model: (60, 8.72) and (69.5, 2.12) give different digests\n");
    StartupDigest a = all_off_build_digest(), b = all_off_build_digest();
    a.horizon_step_ms_bits = fbits(60.0f);
    a.horizon_row_ms_bits = fbits(8.72f);
    b.horizon_step_ms_bits = fbits(69.5f);
    b.horizon_row_ms_bits = fbits(2.12f);
    CHECK(std::memcmp(&a, &b, sizeof(a)) != 0, "the two cost models have the same digest");
    StartupDigest c = all_off_build_digest();
    c.horizon_turbo_row_ms_bits = fbits(std::nextafter(4.05f, 5.0f));
    CHECK(std::memcmp(&c, &a, sizeof(a)) != 0 && c.horizon_turbo_row_ms_bits != fbits(4.05f),
          "a one-ulp --turbo row cost change is not visible");
}

void test_dspark_prior() {
    std::printf("[TEST] DSpark warm prior: slope, each intercept, refit interval, counts and curvature are compared\n");
    const StartupDigest base = all_off_build_digest();
    StartupDigest d[9];
    for (auto& x : d) x = base;
    d[0].dspark_warm_margin_slope_bits = fbits(std::nextafter(0.67f, 1.0f));
    for (uint32_t k = 0u; k < 5u; k++) {
        d[1u + k].dspark_warm_margin_intercept_bits[k] = fbits(-1.5f);
    }
    d[6].dspark_irls_refit_interval = 64u;
    d[7].dspark_irls_warm_counts_bits = fbits(100.0f);
    d[8].dspark_irls_warm_curvature_bits = fbits(20.0f);
    for (uint32_t i = 0u; i < 9u; i++) {
        CHECK(std::memcmp(&d[i], &base, sizeof(base)) != 0, "prior variant %u has the default digest", i);
        for (uint32_t j = 0u; j < i; j++) {
            CHECK(std::memcmp(&d[i], &d[j], sizeof(base)) != 0, "prior variants %u and %u collide", i, j);
        }
        CHECK(same_fingerprint_input(d[i], base), "prior variant %u changes the NVMe fingerprint", i);
    }
    // Swapping two intercepts is a different prior, not the same multiset.
    StartupDigest sw = base;
    std::swap(sw.dspark_warm_margin_intercept_bits[0], sw.dspark_warm_margin_intercept_bits[1]);
    CHECK(std::memcmp(&sw, &base, sizeof(base)) != 0, "swapped intercepts give the default digest");
}

void test_fingerprint_pinned() {
    std::printf("[TEST] NVMe fingerprint input of the all-off build is pinned\n");
    const StartupDigest d = all_off_build_digest();
    uint32_t wire[34];
    std::memcpy(wire, &d, sizeof(wire));
    wire[offsetof(StartupDigest, sam_bypass) / 4] &= ~kimi::kStartupCopyStopLimit;
    for (uint32_t i = 2u; i < 34u; i++) {
        CHECK(wire[i] == kLegacyWireWords[i], "all-off wire word %u = 0x%08x, was 0x%08x", i, wire[i],
              kLegacyWireWords[i]);
    }
    const StartupDigest fp = kimi::startup_digest_fingerprint_input(d, default_cache_key());
    uint32_t words[34];
    std::memcpy(words, &fp, sizeof(words));
    for (uint32_t i = 0u; i < 34u; i++) {
        CHECK(words[i] == kAllOffFingerprintWords[i], "fingerprint word %u = 0x%08x, pinned 0x%08x", i, words[i],
              kAllOffFingerprintWords[i]);
    }
    const auto* tail = reinterpret_cast<const unsigned char*>(&fp) + kimi::kStartupDigestFingerprintBytes;
    bool zero = true;
    for (size_t i = 0u; i < sizeof(fp) - kimi::kStartupDigestFingerprintBytes; i++) zero = zero && tail[i] == 0u;
    CHECK(zero, "startup-only fields survive in the fingerprint copy");
    CHECK(fingerprint_crc(d) == kAllOffFingerprintCrc, "all-off fingerprint crc 0x%08x, pinned 0x%08x",
          fingerprint_crc(d), kAllOffFingerprintCrc);
}

void test_turbo_prefill_dynk() {
    std::printf("[TEST] --turbo dynamic experts per token in prefill: agreement bit, NVMe fingerprint, eligibility\n");
    using namespace kimi::prefill_dynk;
    const bool enabled = KIMI_TURBO_PREFILL_DYNK != 0;
    const StartupDigest base = all_off_build_digest();
    StartupDigest plain = base;
    plain.config_flags |= kimi::startup_prefill_dynk_flag(false);
    CHECK(!std::memcmp(&base, &plain, sizeof(base)), "default-mode agreement bytes changed");
    StartupDigest turbo = base;
    turbo.sched_ready |= 1u << 15;
    StartupDigest variant = turbo;
    variant.config_flags |= kimi::startup_prefill_dynk_flag(true);
    CHECK((variant.config_flags ^ turbo.config_flags) == (enabled ? kimi::kStartupConfigTurboPrefillDynK : 0u),
          "incorrect turbo agreement bit");
    CHECK(same_fingerprint_input(turbo, variant) == !enabled &&
          (fingerprint_crc(turbo) != fingerprint_crc(variant)) == enabled, "incorrect turbo cache key");
    CHECK(!eligible_rows(false, 4096u, 8192u) && !eligible_rows(true, 256u, 256u) &&
          eligible_rows(true, 256u, 257u) == (enabled ? 1u : 0u) &&
          eligible_rows(true, 4096u, 4113u) == (enabled ? 3857u : 0u) &&
          eligible_rows(true, 1024u, 8192u) == (enabled ? 1024u : 0u), "incorrect eligible prefix");
    CHECK(sequence_rows(true, 64u, 3808u, 4096u) == (enabled ? 32u : 0u) &&
          !sequence_rows(false, 8u, 64u, 4096u) && !sequence_rows(true, 8u, 4096u, 3072u),
          "incorrect mixed prefill/decode eligibility");
    CHECK(cache_limit(true, 4097u) == (enabled ? 3841u : UINT32_MAX) &&
          cache_limit(true, 8192u) == (enabled ? 7936u : UINT32_MAX) &&
          cache_limit(true, 256u) == (enabled ? 0u : UINT32_MAX) &&
          cache_limit(false, 4097u) == UINT32_MAX, "incorrect prefix cache limit");
    CHECK(!eligible_layer(8u) && eligible_layer(9u) && eligible_layer(84u) && !eligible_layer(85u),
          "incorrect edge layer guard");
    const float lower = std::nextafter(0.875f, 0.0f);
    CHECK(keep_count(0.875f, 1.0f, 1.0f) == 4u && keep_count(lower, 0.875f, 1.0f) == 8u &&
          keep_count(0.5f, lower, 1.0f) == 16u && keep_count(0.0f, 0.0f, 0.0f) == 16u,
          "incorrect retained mass boundary");
}

// Effective policy and threshold key committed decode state. Retired policies used tags 1 and 2.
void test_turbo_decode_dynk() {
    const StartupDigest base = all_off_build_digest();
    StartupDigest plain = base;
    plain.switch_flags |= kimi::startup_decode_dynk_bits(true, 85u, false);
    CHECK(plain.switch_flags == (base.switch_flags | kimi::kStartupSwitchTurboDecodeDynk) &&
          same_fingerprint_input(plain, base), "compiled bit without turbo is startup-only");
    CHECK(kimi::startup_decode_dynk_bits(false, 85u, true) == 0u, "disabled build sets bits");
    StartupDigest turbo = base;
    turbo.sched_ready |= 1u << 15;
    std::vector<uint32_t> crcs = {fingerprint_crc(turbo)};
    for (uint32_t policy : {1u, 2u, 3u}) {
        for (uint32_t pct : {75u, 80u, 85u}) {
            if (policy == 2u && pct != 85u) continue;
            const uint32_t bits = kimi::kStartupSwitchTurboDecodeDynk | (policy << 17u) |
                                  ((policy == 2u ? 0u : pct) << 19u);
            StartupDigest d = turbo;
            d.switch_flags |= bits;
            if (policy == 3u) CHECK(kimi::startup_decode_dynk_bits(true, pct, true) == bits, "union policy bits");
            crcs.push_back(fingerprint_crc(d));
        }
    }
    for (unsigned code = 101; code <= 107; ++code) {
        StartupDigest d = turbo;
        d.switch_flags |= kimi::startup_decode_dynk_bits(true, code, true);
        crcs.push_back(fingerprint_crc(d));
    }
    for (size_t i = 0; i < crcs.size(); ++i)
        for (size_t j = 0; j < i; ++j) CHECK(crcs[i] != crcs[j], "decode policies share a cache key");
    for (bool active : {false, true}) {
        CHECK(kimi::startup_decode_dynk_flags(active) ==
              kimi::startup_decode_dynk_bits(KIMI_TURBO_DECODE_DYNK != 0, kimi::kDynkPolicyCode, active),
              "this build's dyn-K flags");
    }
}

void test_prefill_alpha_digest() {
    std::printf("[TEST] Turbo prefill FC1 arithmetic separates wire and NVMe keys\n");
    const StartupDigest base = all_off_build_digest();
    for (bool turbo : {false, true}) {
        for (bool v7 : {false, true}) {
            for (bool prewht : {false, true}) {
                if (turbo && v7 && prewht) continue;
                StartupDigest legacy = base;
                if (turbo) legacy.sched_ready |= 1u << 15;
                if (!v7) legacy.use_prefill_v7 &= ~1u;
                if (!prewht) legacy.sched_ready &= ~(1u << 13);
                StartupDigest off = legacy;
                kimi::startup_digest_prefill_alpha(off, kimi::prefill_alpha_active(turbo, v7, prewht));
                CHECK(std::memcmp(&off, &legacy, sizeof(off)) == 0 && fingerprint_crc(off) == fingerprint_crc(legacy),
                      "inactive alpha changes agreement or NVMe key (turbo=%d v7=%d prewht=%d)", turbo, v7, prewht);
            }
        }
    }
    StartupDigest turbo = base;
    turbo.sched_ready |= 1u << 15;
    StartupDigest on = turbo;
    kimi::startup_digest_prefill_alpha(on, kimi::prefill_alpha_active(true, true, true));
    CHECK(on.config_flags == turbo.config_flags, "alpha changes config_flags");
    CHECK((on.use_prefill_v7 ^ turbo.use_prefill_v7) == (1u << 2), "missing alpha arithmetic bit");
    CHECK(!same_fingerprint_input(turbo, on) && fingerprint_crc(turbo) != fingerprint_crc(on),
          "old and new turbo arithmetic share an NVMe key");
}

void test_fingerprint_invariance() {
    std::printf("[TEST] NVMe fingerprint ignores decode-only and startup-only settings\n");
    const StartupDigest base = all_off_build_digest();
    struct Variant {
        const char* name;
        void (*apply)(StartupDigest&);
    };
    const Variant variants[] = {
        {"2 passes, band [0,1000]", [](StartupDigest& d) { d.spec_beam_passes = kimi::startup_digest_spec_passes(2u, 0u, 1000u); }},
        {"2 passes, band [0,0]", [](StartupDigest& d) { d.spec_beam_passes = kimi::startup_digest_spec_passes(2u, 0u, 0u); }},
        {"2 passes, band [150,700]", [](StartupDigest& d) { d.spec_beam_passes = kimi::startup_digest_spec_passes(2u, 150u, 700u); }},
        {"split-window draft attention", [](StartupDigest& d) { d.sched_ready |= 1u << 28; }},
        {"W6 draft w_fc", [](StartupDigest& d) { d.sched_ready |= 1u << 29; }},
        {"horizon 84.6 / 5.39", [](StartupDigest& d) {
             d.horizon_step_ms_bits = fbits(84.6f);
             d.horizon_row_ms_bits = fbits(5.39f);
         }},
        {"horizon --turbo 69.4 / 3.3", [](StartupDigest& d) {
             d.horizon_turbo_step_ms_bits = fbits(69.4f);
             d.horizon_turbo_row_ms_bits = fbits(3.3f);
         }},
        {"cold-prefix admission", [](StartupDigest& d) {
             d.sched_policy_version = SCHED_V7_POLICY_VERSION(1u, SCHED_V7_POLICY_BIT_COALESCE_COLD_PREFIX);
         }},
        {"cold-prefix admission without wide copy gate", [](StartupDigest& d) {
             d.sched_policy_version = SCHED_V7_POLICY_VERSION(0u, SCHED_V7_POLICY_BIT_COALESCE_COLD_PREFIX);
         }},
        {"head demotion and KV admission cap", [](StartupDigest& d) {
             d.sched_policy_version = SCHED_V7_POLICY_VERSION(
                 1u, SCHED_V7_POLICY_BIT_REPL_HEAD_DEMOTE | SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP);
         }},
#if KIMI_WIDE_COPY_ADAPTIVE
        {"wide copy adaptive", [](StartupDigest& d) { d.sam_bypass |= kimi::startup_copy_policy_bits(0); }},
        {"wide copy fixed 32", [](StartupDigest& d) { d.sam_bypass |= kimi::startup_copy_policy_bits(32); }},
        {"wide copy fixed 64", [](StartupDigest& d) { d.sam_bypass |= kimi::startup_copy_policy_bits(64); }},
#endif
        {"scheduler policy 2", [](StartupDigest& d) { d.sched_policy_version = 2u; }},
        {"logical context 1M", [](StartupDigest& d) {
             d.max_context_tokens = 1048576u;
             d.max_seq_pages = 4096u;
         }},
        {"enable_dspark off", [](StartupDigest& d) { d.config_flags &= ~kimi::kStartupConfigEnableDspark; }},
        {"short unfused shadow collective", [](StartupDigest& d) { d.switch_flags |= kimi::kStartupSwitchShortUnfusedCheck; }},
        {"MLA mirror", [](StartupDigest& d) { d.switch_flags |= kimi::kStartupSwitchMlaMirror; }},
        {"compact MLA mirror", [](StartupDigest& d) { d.switch_flags |= kimi::kStartupSwitchMlaMirrorCompact; }},
        {"MLA mirror check", [](StartupDigest& d) {
             d.switch_flags |= kimi::kStartupSwitchMlaMirror | kimi::kStartupSwitchMlaMirrorCheck;
         }},
        {"decode pipeline", [](StartupDigest& d) { d.switch_flags |= kimi::kStartupSwitchDecodePipeline; }},
        {"decode L2 prefetch check", [](StartupDigest& d) { d.switch_flags |= kimi::kStartupSwitchL2PrefetchCheck; }},
        {"decode pipeline check", [](StartupDigest& d) { d.switch_flags |= kimi::kStartupSwitchDecodePipelineCheck; }},
        {"vision image acquire", [](StartupDigest& d) { d.switch_flags |= kimi::kStartupSwitchVision; }},
        {"packed prefill on", [](StartupDigest& d) { d.switch_flags |= kimi::kStartupSwitchPackedPrefill; }},
        {"remote KV cache off", [](StartupDigest& d) { d.config_flags &= ~kimi::kStartupConfigRemoteKvCache; }},
        {"remote KV cache check", [](StartupDigest& d) {
             d.config_flags |= kimi::kStartupConfigRemoteKvCache | kimi::kStartupConfigRemoteKvCacheCheck;
         }},
        {"remote KV cache check, positive control", [](StartupDigest& d) {
             d.config_flags |= kimi::kStartupConfigRemoteKvCache | kimi::kStartupConfigRemoteKvCacheCheck |
                               kimi::kStartupConfigRemoteKvCacheCorrupt;
         }},
        {"--turbo BF16-wire c_ms wide", [](StartupDigest& d) { d.config_flags |= kimi::kStartupConfigTurboCmsWide; }},
        {"--turbo batched EDV", [](StartupDigest& d) { d.config_flags |= kimi::kStartupConfigTurboBatchEdv; }},
        {"layer 7 unfactored", [](StartupDigest& d) {
             d.moe_wht_in_layers[0] &= ~(1u << 7u);
             d.moe_wht_out_layers[0] &= ~(1u << 7u);
         }},
    };
    for (const Variant& v : variants) {
        StartupDigest d = base;
        v.apply(d);
        CHECK(std::memcmp(&d, &base, sizeof(d)) != 0, "%s: variant does not change the startup digest", v.name);
        CHECK(same_fingerprint_input(d, base) && fingerprint_crc(d) == kAllOffFingerprintCrc,
              "%s: variant changes the NVMe fingerprint", v.name);
    }
    StartupDigest lone = base;
    lone.switch_flags |= kimi::kStartupSwitchLoneDecoder;
    CHECK(!same_fingerprint_input(lone, base), "static MLA softmax change must separate cached state");
    // Arithmetic that changes stored prefill state still separates fingerprints.
    StartupDigest tips = base;
    tips.switch_flags |= kimi::kStartupSwitchPartialTip;
    CHECK(!same_fingerprint_input(tips, base), "partial-tip builds must use a separate NVMe cache key");
    StartupDigest short_tail = base;
    short_tail.switch_flags |= kimi::kStartupSwitchNearTailCkpt;
    CHECK(fingerprint_crc(short_tail) != kAllOffFingerprintCrc, "near-tail policy reused the all-off NVMe key");
    StartupDigest no_prewht = base;
    no_prewht.sched_ready &= ~(1u << 13u);
    CHECK(!same_fingerprint_input(no_prewht, base), "MoE pre-WHT FC1 (sched_ready bit 13) left the fingerprint");
    // Decode MoE Down in Q14.17 (config_flags bit 7) changes committed states: its own fingerprint, and the
    // fingerprint copy carries it as sched_ready bit 30 while every startup-only field stays zero.
    StartupDigest q1417 = base;
    q1417.config_flags |= kimi::kStartupConfigMoeDownQ1417;
    CHECK(!same_fingerprint_input(q1417, base), "KIMI_MOE_DOWN_Q1417 (config_flags bit 7) left the fingerprint");
    const StartupDigest fq = kimi::startup_digest_fingerprint_input(q1417, default_cache_key());
    const StartupDigest fb = kimi::startup_digest_fingerprint_input(base, default_cache_key());
    CHECK(fq.sched_ready == (fb.sched_ready | (1u << kimi::kStartupFingerprintMoeDownQ1417Bit)) &&
              (fb.sched_ready & (1u << kimi::kStartupFingerprintMoeDownQ1417Bit)) == 0u && fq.config_flags == 0u,
          "KIMI_MOE_DOWN_Q1417 fingerprint encoding");
    CHECK(kimi::kStartupFingerprintMoeDownQ1417Bit == 30u, "KIMI_MOE_DOWN_Q1417 fingerprint bit %u, assigned 30",
          kimi::kStartupFingerprintMoeDownQ1417Bit);
    // The live DSpark step-variant bits (sched_ready 28 / 29) stay masked next to it and never alias it.
    StartupDigest q1417_draft = q1417;
    q1417_draft.sched_ready |= (1u << 28u) | (1u << 29u);
    CHECK(std::memcmp(&q1417_draft, &q1417, sizeof(q1417)) != 0 && same_fingerprint_input(q1417_draft, q1417),
          "DSpark step-variant bits change the Q14.17 fingerprint");
    StartupDigest draft_only = base;
    draft_only.sched_ready |= (1u << 28u) | (1u << 29u);
    CHECK(!same_fingerprint_input(draft_only, q1417), "DSpark step-variant bits alias the Q14.17 fingerprint bit");
}

std::string capture_diff(const StartupDigest& a, const StartupDigest& b, uint32_t& n) {
    FILE* f = std::tmpfile();
    if (!f) return {};
    n = kimi::startup_digest_print_diff(f, "[t]", a, b);
    std::fflush(f);
    std::rewind(f);
    std::string out;
    char buf[256];
    while (std::fgets(buf, sizeof(buf), f)) out += buf;
    std::fclose(f);
    return out;
}

void test_short_suffix_fingerprint() {
    const auto off = all_off_build_digest();
    auto on = off;
    on.switch_flags |= kimi::kStartupSwitchShortSuffixDecode;
    uint32_t n = 0u;
    const auto diff = capture_diff(on, off, n);
    CHECK(n == 1u && diff.find("  switch_flags:") != std::string::npos, "short suffix agreement: %s", diff.c_str());
    CHECK(!same_fingerprint_input(on, off) && fingerprint_crc(on) != fingerprint_crc(off),
          "short suffix shares the prefill cache namespace");
    auto merge = on;
    merge.use_prefill_v7 ^= 1u << 1;
    merge.config_flags |= kimi::kStartupConfigOnePassForceRedo | (3u << kimi::kStartupConfigOnePassForceRedoShift);
    CHECK(fingerprint_crc(merge) == fingerprint_crc(on), "merge admission or redo changes the tail fingerprint");
    for (unsigned l : {0u, 32u, 92u}) {
        auto changed = on;
        changed.moe_wht_in_layers[l / 32] ^= 1u << (l % 32);
        CHECK(fingerprint_crc(changed) != fingerprint_crc(on), "FC1 mask layer %u missing", l);
        changed = on;
        changed.moe_wht_out_layers[l / 32] ^= 1u << (l % 32);
        CHECK(fingerprint_crc(changed) != fingerprint_crc(on), "Down mask layer %u missing", l);
    }
}

// Two builds that differ only in one setting refuse to start together, the report names exactly the differing
// fields, and the NVMe fingerprint is the same (both settings are decode-only).
void expect_startup_only_diff(const char* what, const StartupDigest& other, const char* const* fields, uint32_t n_fields) {
    const StartupDigest def = all_off_build_digest();
    CHECK(std::memcmp(&other, &def, sizeof(def)) != 0, "%s: same digest as the all-off build", what);
    uint32_t n = 0u;
    const std::string out = capture_diff(other, def, n);
    CHECK(n == n_fields, "%s: %u differing fields reported, want %u:\n%s", what, n, n_fields, out.c_str());
    for (uint32_t i = 0u; i < n_fields; i++) {
        CHECK(out.find(std::string("[t]  ") + fields[i] + ":") != std::string::npos, "%s: field %s not named:\n%s",
              what, fields[i], out.c_str());
    }
    CHECK(same_fingerprint_input(other, def) && fingerprint_crc(other) == kAllOffFingerprintCrc,
          "%s: changes the NVMe fingerprint", what);
}

void test_prefill_workspace_agreement() {
    // At 200K tokens a 1M context with 4096-row chunks and draft taps can
    // choose opposite MLA collectives solely from the local Down scratch budget.
    kimi::StartupPrefillGeometry root{{262144, 81920, 1024, 32, 4096, 1048576},
                                     {32768, 32768, 1024, 32, 4096, 32768}};
    auto unanimous = [&](const kimi::StartupPrefillGeometry& other) {
        auto result = kimi::startup_geometry_vote(root);
        auto peer = kimi::startup_geometry_vote(other);
        for (size_t i = 0; i < sizeof(result.value); ++i) {
            result.value[i] &= peer.value[i];
            result.complement[i] &= peer.complement[i];
        }
        return result.unanimous();
    };
    CHECK(unanimous(root), "rejected equal sharded workspace geometry");
    auto smaller = root;
    smaller.primary.mla_tokens = 163840;
    CHECK(root.primary.mla_tokens >= 200000 && smaller.primary.mla_tokens < 200000 && !unanimous(smaller),
          "accepted incompatible full-prefix and selected-key MLA gathers");
    using Geometry = kimi_v7::PrefillWorkspaceGeometry;
    for (auto member : {&kimi::StartupPrefillGeometry::primary, &kimi::StartupPrefillGeometry::packed}) {
        for (auto field : {&Geometry::mla_tokens, &Geometry::dsa_tokens, &Geometry::slab_rows,
                           &Geometry::wave_pages, &Geometry::chunk_rows, &Geometry::kv_tokens}) {
            auto peer = root;
            ++((peer.*member).*field);
            CHECK(!unanimous(peer), "accepted unequal sharded workspace geometry");
        }
    }
    auto legacy = all_off_build_digest(), agreed = legacy;
    agreed.switch_flags |= kimi::kStartupPrefillGeometry;
    CHECK(!kimi::startup_records_match(legacy, agreed) && same_fingerprint_input(legacy, agreed),
          "incorrect geometry advertisement or cache key");
}

void test_dsa_dispatch_record() {
    using namespace kimi_v7;
    auto base = default_build_digest();
    base.switch_flags &= ~kimi::kStartupSwitchDsaDispatch;  // the digest as built, before exchange_dispatch_digest
    const auto record = kimi::startup_dsa_dispatch;
#ifdef TEST_DEFAULT_DSA_DISPATCH
    static_assert(KIMI_PREFILL_DSA_THRESH && prefill_dsa_dispatch.two_stage == 8192 &&
                  !prefill_dsa_dispatch.prune_shard(32768) && prefill_dsa_dispatch.prune_shard(32769) &&
                  !prefill_dsa_dispatch.prune_prefix(32768) && prefill_dsa_dispatch.prune_prefix(32769));
#endif
    using Wire = std::vector<std::vector<uint8_t>>;
    auto handshake = [&](const kimi::StartupDsaDispatch* config, Wire& wire, bool root) {
        auto digest = base;
        unsigned next = 0;
        return kimi::exchange_dispatch_digest(digest, config, [&](const char*, const auto& local, auto) {
            if (root) {
                const auto* bytes = reinterpret_cast<const uint8_t*>(&local);
                wire.emplace_back(bytes, bytes + sizeof(local));
                return 0;
            }
            if (next >= wire.size() || wire[next].size() != sizeof(local)) return 1;
            auto peer = local;
            std::memcpy(&peer, wire[next++].data(), sizeof(peer));
            return kimi::startup_records_match(local, peer) ? 0 : 1;
        });
    };
    Wire on, off, compiled;
    handshake(&record, on, true);
    handshake(nullptr, off, true);
    handshake(kimi::compiled_dispatch_record, compiled, true);
    CHECK(compiled == (KIMI_PREFILL_DSA_THRESH ? on : off), "wrong compiled handshake");
    CHECK(on.size() == 2 && on.back().size() == 16 && off.size() == 1, "wrong dispatch wire size");
    CHECK(handshake(&record, off, false) && handshake(nullptr, on, false), "accepted mixed builds");
    CHECK(!handshake(&record, on, false) && !handshake(nullptr, off, false), "rejected equal builds");
    auto tuned = base;
    std::memcpy(&tuned, on.front().data(), sizeof(tuned));
    CHECK((tuned.switch_flags ^ base.switch_flags) == kimi::kStartupSwitchDsaDispatch && same_fingerprint_input(base, tuned),
          "incorrect dispatch advertisement or cache key");
    for (unsigned field = 0; field < 4; ++field) {
        auto changed = record;
        uint32_t* words[] = {&changed.limits.two_stage, &changed.limits.prune_keys,
                             &changed.limits.prune_slab, &changed.check};
        ++*words[field];
        CHECK(handshake(&changed, on, false), "accepted unequal dispatch word %u", field);
    }
#if KIMI_PREFILL_DSA_THRESH
    CHECK(record.limits.two_stage == KIMI_PREFILL_DSA_TWO_STAGE_MIN_TOKENS &&
          record.limits.prune_keys == KIMI_PREFILL_DSA_PRUNE_MIN_KEYS &&
          record.limits.prune_slab == KIMI_PREFILL_DSA_SLAB_PRUNE_MIN &&
          record.check == (KIMI_PREFILL_DSA_THRESH_CHECK | (2 << 1)),
          "compiled thresholds differ from the wire");
    for (unsigned qpart = 0u; qpart <= 2u; ++qpart) {
        for (unsigned check = 0u; check <= 1u; ++check) {
            auto other = record;
            other.check = check | (qpart << 1);
            Wire own;
            handshake(&other, own, true);
            auto first = base;
            std::memcpy(&first, own.front().data(), sizeof(first));
            CHECK(same_fingerprint_input(base, first), "query wire bits changed NVMe cache key");
            CHECK(!handshake(&other, own, false), "self vote failed for query variant %u", other.check);
            CHECK(bool(handshake(&record, own, false)) == (other.check != record.check),
                  "wrong query dispatch vote local=%u peer=%u", record.check, other.check);
        }
    }
    constexpr DsaDispatch early{8192, 16384, 16384};
    CHECK(dsa_table_limit(early, 8192, 4096, 6, 16384, 16384, 48) == 8192, "eligible early stage");
    CHECK(dsa_table_limit(early, 8192, 4096, 6, 8192, 16384, 48) == 16384 &&
          dsa_table_limit(early, 8192, 4096, 6, 16384, 8192, 48) == 16384 &&
          dsa_table_limit(early, 8192, 4096, 6, 16384, 16384, 47) == 16384 &&
          dsa_table_limit(early, 0, 12288, 6, 16384, 16384, 48) == 16384, "fallback moved");
    const uint32_t owners[] = {33, 33, 33, 33, 33, 33};
    CHECK(dsa_min_shard_keys(owners, 6, 1, 198 * 256) == 8448 &&
          dsa_min_shard_keys(owners, 6, 5, 197 * 256 + 1) == 8193, "partial tail lost");
    const uint32_t uneven[] = {33, 35, 32, 29, 33, 33};
    CHECK(dsa_min_shard_keys(uneven, 6, 1, 195 * 256 - 1) == 29 * 256, "minimum on another shard");
#else
    CHECK(record.limits.two_stage == 16384 && record.limits.prune_keys == 8192 &&
          record.limits.prune_slab == 8192 && !record.check, "off defaults moved");
#endif
}

void test_control_policy() {
    const auto normal = default_build_digest();
    const auto old = turbo_build_digest(false);
    std::set<uint32_t> keys{fingerprint_crc(old)};
    for (bool guarded : {false, true}) for (bool veto : {false, true}) {
        auto d = normal;
        kimi::startup_apply_control_policy(d, kimi::startup_control_policy(false, guarded, veto));
        CHECK(kimi::startup_records_match(normal, d) && same_fingerprint_input(normal, d),
              "control policy changed default mode");
        auto key = default_cache_key();
        key.control_policy = kimi::startup_control_policy(true, guarded, veto);
        d = old;
        d.switch_flags &= ~kimi::kStartupSwitchEdvSpecial;
        const auto off = d;
        kimi::startup_apply_control_policy(d, key.control_policy);
        if (!guarded && !veto) {
            CHECK(kimi::startup_records_match(d, off), "disabled control switches changed the digest");
            continue;
        }
        CHECK(d.sched_policy_version == (old.sched_policy_version | SCHED_V7_POLICY_BIT_TURBO_CONTROL) &&
              d.switch_flags == old.switch_flags && !kimi::startup_records_match(d, old),
              "new policy must reject legacy bitmap before exchange");
        const uint32_t policy[] = {key.control_policy, 0x80u};
        const uint32_t peer[] = {kimi::startup_control_policy(true, guarded, !veto), 0x80u};
        CHECK(!kimi::startup_records_match(policy, peer), "mixed veto records agreed");
        const auto fp = kimi::startup_digest_fingerprint_input(d, key);
        const auto crc = nvme_cache_crc32c(&fp, kimi::startup_digest_fingerprint_bytes(d), 0x517CC1B7u);
        CHECK(keys.insert(crc).second, "turbo control policies reused a fingerprint");
        std::printf("  turbo control guard=%d veto=%d NVMe crc=0x%08x\n", guarded, veto, crc);
    }
}

// KIMI_POLICY_FILE (v1.7.0) is agreed through the policy-file revision (+20 in the low byte of sched_policy_version),
// not through bit 31, which keeps its v1.6.1 meaning (turbo control policy). Default mode without the policy file: the
// v1.6.1 digest plus the wire-only KIMI_PREFILL_COMM_OPT bits, the same NVMe key. --turbo: bit 31 and the control
// fingerprint as in v1.6.1. With the policy file either mode fails at the digest against a build without it, names the
// switch, and keeps its NVMe key.
void test_policy_file_agreement() {
    std::printf("[TEST] KIMI_POLICY_FILE: policy-file revision, v1.6.1 bit 31 and digest bytes kept\n");
    auto wire_crc = [](const StartupDigest& d) { return nvme_cache_crc32c(&d, sizeof(d), 0x517CC1B7u); };
    const StartupDigest normal = default_build_digest();
    StartupDigest v161 = normal;  // v1.6.1 default build: this model without KIMI_PREFILL_COMM_OPT
    v161.switch_flags &= ~kimi::kStartupSwitchPrefillCommOpt;
    v161.opt_flags &= ~kimi::kStartupOptPrefillSplitMoeRs;
    CHECK(wire_crc(v161) == 0x2b7bd2e6u, "v1.6.1 default wire crc model 0x%08x", wire_crc(v161));
    uint32_t n = 0u;
    std::string out = capture_diff(normal, v161, n);
    CHECK(n == 2u && out.find("[t]  switch_flags:") != std::string::npos &&
              out.find("[t]  opt_flags:") != std::string::npos,
          "default build vs v1.6.1: want switch_flags and opt_flags only:\n%s", out.c_str());
    CHECK(fingerprint_crc(normal) == kDefaultFingerprintCrc && fingerprint_crc(v161) == kDefaultFingerprintCrc,
          "default NVMe key moved from v1.6.1");
    CHECK(normal.sched_policy_version == 0x1c0000deu && !kimi::startup_policy_record_follows(normal),
          "default decision-policy version 0x%08x", normal.sched_policy_version);

    StartupDigest pf = normal;
    pf.sched_policy_version += SCHED_V7_POLICY_FILE_REVISION_STEP;
    CHECK(pf.sched_policy_version == 0x1c0000f2u && kimi::startup_policy_record_follows(pf) &&
              (pf.sched_policy_version & SCHED_V7_POLICY_BIT_TURBO_CONTROL) == 0u,
          "policy-file default version 0x%08x", pf.sched_policy_version);
    out = capture_diff(pf, normal, n);
    CHECK(n == 1u && out.find("[t]  sched_policy_version:") != std::string::npos &&
              out.find("KIMI_POLICY_FILE build (sched_policy_version revision +20): local=1 r0=0") != std::string::npos,
          "policy-file mismatch report:\n%s", out.c_str());
    CHECK(same_fingerprint_input(pf, normal), "the policy file changed the NVMe key");

    // --turbo with the v1.6.1 control policy (guarded rows outside the EDV budget).
    const StartupDigest v160_turbo = turbo_build_digest(false);
    StartupDigest turbo = v160_turbo;
    auto key = default_cache_key();
    key.control_policy = kimi::startup_control_policy(true, true, false);
    kimi::startup_apply_control_policy(turbo, key.control_policy);
    CHECK(turbo.sched_policy_version == 0x9c0000deu && !kimi::startup_policy_record_follows(turbo),
          "--turbo decision-policy version 0x%08x (v1.6.1: 0x9c0000de)", turbo.sched_policy_version);
    CHECK(!kimi::startup_records_match(turbo, v160_turbo), "--turbo agrees with v1.6.0 --turbo");
    out = capture_diff(turbo, v160_turbo, n);
    CHECK(n == 1u && out.find("[t]  sched_policy_version:") != std::string::npos,
          "--turbo vs v1.6.0 --turbo: want sched_policy_version only:\n%s", out.c_str());
    const auto fp_crc = [&](const StartupDigest& d) {
        const StartupDigest fp = kimi::startup_digest_fingerprint_input(d, key);
        return nvme_cache_crc32c(&fp, kimi::startup_digest_fingerprint_bytes(d), 0x517CC1B7u);
    };
    CHECK(fp_crc(turbo) == 0xba8fb174u, "--turbo control NVMe crc 0x%08x (v1.6.1: 0xba8fb174)", fp_crc(turbo));
    StartupDigest t161 = turbo;  // v1.6.1 --turbo: the same without KIMI_PREFILL_COMM_OPT
    t161.switch_flags &= ~kimi::kStartupSwitchPrefillCommOpt;
    t161.opt_flags &= ~kimi::kStartupOptPrefillSplitMoeRs;
    out = capture_diff(turbo, t161, n);
    CHECK(n == 2u && fp_crc(t161) == fp_crc(turbo) && wire_crc(t161) == 0xfa52bea4u,
          "--turbo vs v1.6.1 --turbo (wire crc 0x%08x, v1.6.1 0xfa52bea4):\n%s", wire_crc(t161), out.c_str());

    StartupDigest tpf = turbo;
    tpf.sched_policy_version += SCHED_V7_POLICY_FILE_REVISION_STEP;
    CHECK(tpf.sched_policy_version == 0x9c0000f2u && kimi::startup_policy_record_follows(tpf) &&
              (tpf.sched_policy_version & SCHED_V7_POLICY_BIT_TURBO_CONTROL) != 0u,
          "policy-file --turbo version 0x%08x", tpf.sched_policy_version);
    out = capture_diff(tpf, turbo, n);
    CHECK(n == 1u && out.find("local=1 r0=0") != std::string::npos, "policy-file --turbo report:\n%s", out.c_str());
    CHECK(fp_crc(tpf) == fp_crc(turbo), "the policy file changed the --turbo NVMe key");
    std::printf("  default wire crc 0x%08x (v1.6.1 model 0x%08x), NVMe 0x%08x; --turbo wire 0x%08x (v1.6.1 model "
                "0x%08x), NVMe 0x%08x; policy file: default wire 0x%08x, --turbo wire 0x%08x\n",
                wire_crc(normal), wire_crc(v161), fingerprint_crc(normal), wire_crc(turbo), wire_crc(t161),
                fp_crc(turbo), wire_crc(pf), wire_crc(tpf));
}

#if KIMI_TURBO_EDV_SPECIAL_GUARD
void test_edv_special() {
    const std::vector<uint32_t> ids{7, 42, 900};
    auto d = turbo_build_digest(false);
    d.switch_flags |= kimi::startup_decode_dynk_flags(true);
    auto key = default_cache_key();
    const auto base = kimi::startup_digest_fingerprint_input(d, key);
    d.switch_flags |= kimi::kStartupSwitchEdvSpecial;
    key.edv_special_hash = kimi::edv_special_hash(ids);
    const auto a = kimi::startup_digest_fingerprint_input(d, key);
    key.edv_special_hash = kimi::edv_special_hash({7, 43, 900});
    const auto b = kimi::startup_digest_fingerprint_input(d, key);
    CHECK(a.spec_dyn_m8_bits != b.spec_dyn_m8_bits && a.mla_mirror_window ==
          (base.mla_mirror_window | kimi::kStartupSwitchEdvSpecial), "guarded turbo cache keys");
}
#endif

// Every package switch outside config_flags has its own switch_flags bit, the all-off build keeps the pinned bytes,
// the wire-only switches leave the NVMe fingerprint alone and every arithmetic switch moves it to a value of its own
// (also together with the others and with the Q14.17 config_flags switch).
void test_switch_flags_bits() {
    std::printf("[TEST] switch_flags: one bit per package switch, all-off bytes pinned, fingerprint per arithmetic\n");
    uint32_t seen = 0u;
    for (uint32_t b : kimi::kStartupSwitchBits) {
        CHECK(b != 0u && (b & (b - 1u)) == 0u, "switch value 0x%08x is not one bit", b);
        CHECK((seen & b) == 0u, "two switches share switch_flags bit 0x%08x", b);
        seen |= b;
    }
    uint32_t fields = 0u;
    for (uint32_t f : kimi::kStartupSwitchFields) {
        CHECK(f != 0u && (fields & f) == 0u && (seen & f) == 0u, "switch_flags field 0x%08x overlaps", f);
        fields |= f;
    }
    CHECK((kimi::kStartupSwitchFingerprintMask & ~(seen | fields)) == 0u, "fingerprint mask names an unassigned bit");
    // Multi-bit fields: each changes only switch_flags, and the fingerprint exactly when it is in the mask.
    for (uint32_t f : kimi::kStartupSwitchFields) {
        StartupDigest d = all_off_build_digest();
        d.switch_flags |= f & (~f + 1u);
        CHECK(same_fingerprint_input(d, all_off_build_digest()) == ((f & kimi::kStartupSwitchFingerprintMask) == 0u),
              "switch_flags field 0x%08x: NVMe fingerprint property", f);
    }
    const StartupDigest def = all_off_build_digest();
    CHECK(def.switch_flags == 0u && def.mla_mirror_window == 0u, "all-off switch_flags 0x%08x", def.switch_flags);
    CHECK(fingerprint_crc(def) == kAllOffFingerprintCrc, "all-off fingerprint moved");
    std::vector<uint32_t> crcs = {fingerprint_crc(def)};
    StartupDigest q1417 = def;
    q1417.config_flags |= kimi::kStartupConfigMoeDownQ1417;
    crcs.push_back(fingerprint_crc(q1417));
    for (uint32_t b : kimi::kStartupSwitchBits) {
        StartupDigest d = def;
        d.switch_flags |= b;
        uint32_t n = 0u;
        const std::string out = capture_diff(d, def, n);
        CHECK(n == 1u && out.find("[t]  switch_flags:") != std::string::npos,
              "switch_flags bit 0x%08x differs in other fields:\n%s", b, out.c_str());
        const bool fp = (b & kimi::kStartupSwitchFingerprintMask) != 0u;
        CHECK(same_fingerprint_input(d, def) == !fp, "switch_flags bit 0x%08x: NVMe fingerprint property", b);
        if (!fp) continue;
        const StartupDigest got = kimi::startup_digest_fingerprint_input(d, default_cache_key());
        StartupDigest want = kimi::startup_digest_fingerprint_input(def, default_cache_key());
        want.mla_mirror_window |= b;
        if (b == kimi::kStartupSwitchEdvSpecial) want.spec_dyn_m8_bits = default_cache_key().edv_special_hash;
        if (b == kimi::kStartupSwitchShortSuffixDecode) {
            // The short-suffix build also hashes the effective per-layer WHT masks (startup_digest_fingerprint_bytes).
            std::memcpy(want.moe_wht_in_layers, d.moe_wht_in_layers, sizeof(want.moe_wht_in_layers));
            std::memcpy(want.moe_wht_out_layers, d.moe_wht_out_layers, sizeof(want.moe_wht_out_layers));
        }
        CHECK(std::memcmp(&got, &want, sizeof(got)) == 0, "switch_flags bit 0x%08x fingerprint encoding", b);
        crcs.push_back(fingerprint_crc(d));
        StartupDigest dq = d;
        dq.config_flags |= kimi::kStartupConfigMoeDownQ1417;
        crcs.push_back(fingerprint_crc(dq));
    }
    StartupDigest all = def;
    all.switch_flags = seen;
    crcs.push_back(fingerprint_crc(all));
    for (uint32_t i = 0u; i < crcs.size(); i++) {
        for (uint32_t j = 0u; j < i; j++) CHECK(crcs[i] != crcs[j], "arithmetic variants %u and %u share a fingerprint", i, j);
    }
}

void test_default_vs_variant_builds() {
    std::printf("[TEST] Horizon 84.6 / 5.39 and remote-KV-cache-off builds against the all-off build\n");
    const StartupDigest def = all_off_build_digest();
    CHECK(def.horizon_step_ms_bits == 0x42bd3333u && def.horizon_row_ms_bits == 0x40e00000u,
          "default horizon bits 0x%08x 0x%08x", def.horizon_step_ms_bits, def.horizon_row_ms_bits);
    CHECK(((def.config_flags & kimi::kStartupConfigRemoteKvCache) != 0u) == kimi::rkv::kEnabled,
          "all-off digest's remote-KV cache bit does not match remote_kv_cache.h");
    StartupDigest horizon = def;
    horizon.horizon_step_ms_bits = fbits(84.6f);
    horizon.horizon_row_ms_bits = fbits(5.39f);
    CHECK(horizon.horizon_step_ms_bits == 0x42a93333u && horizon.horizon_row_ms_bits == 0x40ac7ae1u,
          "84.6 / 5.39 bits 0x%08x 0x%08x", horizon.horizon_step_ms_bits, horizon.horizon_row_ms_bits);
    const char* horizon_fields[] = {"horizon_step_ms_bits", "horizon_row_ms_bits"};
    expect_startup_only_diff("horizon 84.6 / 5.39", horizon, horizon_fields, 2u);
    StartupDigest no_rkv = def;
    no_rkv.config_flags &= ~kimi::kStartupConfigRemoteKvCache;
    const char* rkv_fields[] = {"config_flags"};
    expect_startup_only_diff("remote KV cache off", no_rkv, rkv_fields, 1u);
}

void test_prefill_comm_digest() {
    std::printf("[TEST] Prefill communication and effective split MoE reduce-scatter agreement\n");
    const StartupDigest off = all_off_build_digest();
    StartupDigest off_checked = off, flat = off, split = off;
    kimi::startup_digest_prefill_comm(off_checked, false, true);
    kimi::startup_digest_prefill_comm(flat, true, true);
    kimi::startup_digest_prefill_comm(split, true, false);

    const char* switch_fields[] = {"switch_flags"};
    expect_startup_only_diff("prefill communication with flat MoE RS", flat, switch_fields, 1u);
    CHECK((flat.switch_flags ^ off.switch_flags) == (1u << 31), "prefill comm must use the v1.6.0 reservation");
    uint32_t n = 0u;
    const std::string diff = capture_diff(split, flat, n);
    CHECK(n == 1u && diff.find("  opt_flags:") != std::string::npos &&
              (split.opt_flags ^ flat.opt_flags) == (1u << 30), "split MoE RS agreement: %s", diff.c_str());
    CHECK(std::memcmp(&off, &off_checked, sizeof(off)) == 0, "diagnostic changes disabled prefill comm");
    CHECK(std::memcmp(&split, &flat, sizeof(split)) != 0 && same_fingerprint_input(split, flat),
          "split and flat MoE RS must disagree at boot and share the NVMe fingerprint");
}

// Lossy --turbo routed-MoE FC1 in prefill (KIMI_TURBO_PREFILL_FP8): a build with it refuses to start next to a build
// without it (config_flags bits 8..10), but without --turbo both key the same NVMe entries. With --turbo the effective
// bits (use_prefill_v7 bits 22..23) separate its NVMe entries from those of --turbo without it and from default-mode
// entries.
void test_turbo_prefill_fp8() {
    std::printf("[TEST] --turbo FP8 routed-MoE prefill: startup agreement and NVMe fingerprint\n");
    const StartupDigest def = all_off_build_digest();
    CHECK((def.config_flags & kimi::kStartupConfigTurboPrefillFp8Mask) == 0u &&
              (def.use_prefill_v7 & kimi::kStartupPrefillTurboFp8Mask) == 0u,
          "the all-off build sets the FP8 prefill bits");
    const uint32_t other_cfg = kimi::kStartupConfigEnableDspark | kimi::kStartupConfigRemoteKvCache |
                               kimi::kStartupConfigRemoteKvCacheCheck | kimi::kStartupConfigRemoteKvCacheCorrupt |
                               kimi::kStartupConfigOnePassForceRedo | kimi::kStartupConfigTurboCmsWide |
                               kimi::kStartupConfigTurboBatchEdv | kimi::kStartupConfigMoeDownQ1417 |
                               (0xFFFFu << kimi::kStartupConfigOnePassForceRedoShift);
    CHECK((kimi::kStartupConfigTurboPrefillFp8Mask & other_cfg) == 0u,
          "config_flags FP8 prefill bits overlap other switches");
    StartupDigest built = def;
    built.config_flags |= 1u << kimi::kStartupConfigTurboPrefillFp8Shift;
    const char* cfg_fields[] = {"config_flags"};
    expect_startup_only_diff("FP8 prefill compiled, no --turbo", built, cfg_fields, 1u);

    StartupDigest turbo = def;  // --turbo, profile 2, EDV cap 36, BF16-wire c_ms, EDV-aware horizon
    turbo.sched_ready |= (1u << 15) | (2u << 22) | (36u << 3) | (1u << 26) | (1u << 27);
    CHECK((turbo.use_prefill_v7 & kimi::kStartupPrefillTurboFp8Mask) == 0u,
          "default prefill bits overlap the FP8 prefill bits");
    StartupDigest turbo_fp8 = turbo;
    turbo_fp8.config_flags |= 1u << kimi::kStartupConfigTurboPrefillFp8Shift;
    turbo_fp8.use_prefill_v7 |= 1u << kimi::kStartupPrefillTurboFp8Shift;
    CHECK(std::memcmp(&turbo_fp8, &turbo, sizeof(turbo)) != 0, "--turbo FP8 prefill keeps the --turbo digest");
    CHECK(!same_fingerprint_input(turbo_fp8, turbo) && fingerprint_crc(turbo_fp8) != fingerprint_crc(turbo),
          "--turbo FP8 prefill shares NVMe entries with --turbo without it");
    CHECK(!same_fingerprint_input(turbo_fp8, def), "--turbo FP8 prefill shares NVMe entries with the all-off build");
    CHECK(!same_fingerprint_input(turbo, def), "--turbo shares NVMe entries with the all-off build");
}

void test_turbo_mla_tc() {
    std::printf("[TEST] --turbo Tensor-Core MLA: startup agreement and NVMe fingerprint\n");
    const StartupDigest def = all_off_build_digest();
    CHECK((def.config_flags & kimi::kStartupConfigTurboMlaTc) == 0u &&
              (def.sched_ready & kimi::kStartupSchedTurboMlaTc) == 0u,
          "the all-off build sets the MLA TC bits");
    StartupDigest built = def;
    built.config_flags |= kimi::kStartupConfigTurboMlaTc;
    const char* cfg_fields[] = {"config_flags"};
    expect_startup_only_diff("MLA TC compiled, no --turbo", built, cfg_fields, 1u);

    StartupDigest turbo = def;
    turbo.sched_ready |= (1u << 15) | (2u << 22) | (36u << 3) | (1u << 26) | (1u << 27);
    StartupDigest turbo_mla = turbo;
    turbo_mla.config_flags |= kimi::kStartupConfigTurboMlaTc;
    turbo_mla.sched_ready  |= kimi::kStartupSchedTurboMlaTc;
    CHECK(std::memcmp(&turbo_mla, &turbo, sizeof(turbo)) != 0, "--turbo MLA TC keeps the --turbo digest");
    CHECK(!same_fingerprint_input(turbo_mla, turbo) && fingerprint_crc(turbo_mla) != fingerprint_crc(turbo),
          "--turbo MLA TC shares NVMe entries with --turbo without it");
    CHECK(!same_fingerprint_input(turbo_mla, def), "--turbo MLA TC shares NVMe entries with the all-off build");
}

void test_turbo_dsa_tc() {
    std::printf("[TEST] --turbo Tensor-Core DSA: startup agreement and NVMe fingerprint\n");
    const StartupDigest def = all_off_build_digest();
    CHECK((def.config_flags & kimi::kStartupConfigTurboDsaTc) == 0u &&
              (def.sched_ready & kimi::kStartupSchedTurboDsaTc) == 0u,
          "the all-off build sets the DSA TC bits");
    StartupDigest built = def;
    built.config_flags |= kimi::kStartupConfigTurboDsaTc;
    const char* cfg_fields[] = {"config_flags"};
    expect_startup_only_diff("DSA TC compiled, no --turbo", built, cfg_fields, 1u);

    StartupDigest turbo = def;
    turbo.sched_ready |= (1u << 15) | (2u << 22) | (36u << 3) | (1u << 26) | (1u << 27);
    StartupDigest turbo_dsa = turbo;
    turbo_dsa.config_flags |= kimi::kStartupConfigTurboDsaTc;
    turbo_dsa.sched_ready  |= kimi::kStartupSchedTurboDsaTc;
    CHECK(std::memcmp(&turbo_dsa, &turbo, sizeof(turbo)) != 0, "--turbo DSA TC keeps the --turbo digest");
    CHECK(!same_fingerprint_input(turbo_dsa, turbo) && fingerprint_crc(turbo_dsa) != fingerprint_crc(turbo),
          "--turbo DSA TC shares NVMe entries with --turbo without it");
    CHECK(!same_fingerprint_input(turbo_dsa, def), "--turbo DSA TC shares NVMe entries with the all-off build");
}

void test_turbo_kda_fp16() {
    std::printf("[TEST] --turbo single-pass FP16 KDA prefill: startup agreement and NVMe fingerprint\n");
    const StartupDigest def = all_off_build_digest();
    CHECK((def.config_flags & kimi::kStartupConfigTurboKdaFp16) == 0u &&
              (def.use_prefill_v7 & kimi::kStartupPrefillTurboKdaFp16) == 0u,
          "the all-off build sets the KDA FP16 bits");
    StartupDigest built = def;
    built.config_flags |= kimi::kStartupConfigTurboKdaFp16;
    const char* cfg_fields[] = {"config_flags"};
    expect_startup_only_diff("KDA FP16 compiled, no --turbo", built, cfg_fields, 1u);

    StartupDigest turbo = def;
    turbo.sched_ready |= (1u << 15) | (2u << 22) | (36u << 3) | (1u << 26) | (1u << 27);
    StartupDigest turbo_kda = turbo;
    turbo_kda.config_flags   |= kimi::kStartupConfigTurboKdaFp16;
    turbo_kda.use_prefill_v7 |= kimi::kStartupPrefillTurboKdaFp16;
    CHECK(std::memcmp(&turbo_kda, &turbo, sizeof(turbo)) != 0, "--turbo KDA FP16 keeps the --turbo digest");
    CHECK(!same_fingerprint_input(turbo_kda, turbo) && fingerprint_crc(turbo_kda) != fingerprint_crc(turbo),
          "--turbo KDA FP16 shares NVMe entries with --turbo without it");
    CHECK(!same_fingerprint_input(turbo_kda, def), "--turbo KDA FP16 shares NVMe entries with the all-off build");
}

void test_turbo_fc1_btab() {
    std::printf("[TEST] --turbo algebraic FP16 B-table decode FC1: startup agreement and NVMe fingerprint\n");
    const StartupDigest def = all_off_build_digest();
    CHECK((def.config_flags & kimi::kStartupConfigTurboFc1Btab) == 0u &&
              (def.sched_ready & kimi::kStartupSchedTurboFc1Btab) == 0u,
          "the all-off build sets the FC1 btab bits");
    StartupDigest built = def;
    built.config_flags |= kimi::kStartupConfigTurboFc1Btab;
    const char* cfg_fields[] = {"config_flags"};
    expect_startup_only_diff("FC1 btab compiled, no --turbo", built, cfg_fields, 1u);

    StartupDigest turbo = def;
    turbo.sched_ready |= (1u << 15) | (2u << 22) | (36u << 3) | (1u << 26) | (1u << 27);
    StartupDigest turbo_fc1 = turbo;
    turbo_fc1.config_flags |= kimi::kStartupConfigTurboFc1Btab;
    turbo_fc1.sched_ready  |= kimi::kStartupSchedTurboFc1Btab;
    CHECK(std::memcmp(&turbo_fc1, &turbo, sizeof(turbo)) != 0, "--turbo FC1 btab keeps the --turbo digest");
    CHECK(!same_fingerprint_input(turbo_fc1, turbo) && fingerprint_crc(turbo_fc1) != fingerprint_crc(turbo),
          "--turbo FC1 btab shares NVMe entries with --turbo without it");
    CHECK(!same_fingerprint_input(turbo_fc1, def), "--turbo FC1 btab shares NVMe entries with the all-off build");
}

// Every switch bit of config_flags, sched_ready and use_prefill_v7 (the fixed protocol bits of the default build
// included) is its own: no two entries of one field share a bit. Each switch also keeps its NVMe fingerprint property:
// `kept` entries change the fingerprint input, the others do not. sched_ready bit 30 is not a live bit: only the
// fingerprint copy carries KIMI_MOE_DOWN_Q1417 there.
struct SwitchBits {
    const char* name;
    int field;      // 0 config_flags, 1 sched_ready, 2 use_prefill_v7
    uint32_t mask;  // every bit the switch can set
    int kept;       // 1 = enters the NVMe fingerprint, 0 = startup-only, -1 = fixed protocol bits (not toggled here)
};

uint32_t& switch_field(StartupDigest& d, int f) {
    return f == 0 ? d.config_flags : (f == 1 ? d.sched_ready : d.use_prefill_v7);
}

void test_switch_bit_table() {
    std::printf("[TEST] StartupDigest bit table: every switch has its own bits and its fingerprint property\n");
    const SwitchBits table[] = {
        {"enable_dspark", 0, kimi::kStartupConfigEnableDspark, 0},
        {"KIMI_REMOTE_KV_CACHE", 0, kimi::kStartupConfigRemoteKvCache, 0},
        {"KIMI_REMOTE_KV_CACHE_CHECK", 0, kimi::kStartupConfigRemoteKvCacheCheck, 0},
        {"KIMI_REMOTE_KV_CACHE_CHECK=2", 0, kimi::kStartupConfigRemoteKvCacheCorrupt, 0},
        {"KIMI_PREFILL_ONE_PASS_FORCE_REDO", 0, kimi::kStartupConfigOnePassForceRedo, 0},
        {"KIMI_PREFILL_ONE_PASS_FORCE_REDO period", 0, 0xFFFFu << kimi::kStartupConfigOnePassForceRedoShift, 0},
        {"KIMI_TURBO_CMS_WIDE", 0, kimi::kStartupConfigTurboCmsWide, 0},
        {"KIMI_TURBO_BATCH_EDV", 0, kimi::kStartupConfigTurboBatchEdv, 0},
        {"KIMI_MOE_DOWN_Q1417", 0, kimi::kStartupConfigMoeDownQ1417, 1},
        {"KIMI_TURBO_PREFILL_FP8 compiled", 0, kimi::kStartupConfigTurboPrefillFp8Mask, 0},
        {"KIMI_TURBO_MLA_TC compiled", 0, kimi::kStartupConfigTurboMlaTc, 0},
        {"KIMI_TURBO_DSA_TC compiled", 0, kimi::kStartupConfigTurboDsaTc, 0},
        {"KIMI_TURBO_KDA_FP16 compiled", 0, kimi::kStartupConfigTurboKdaFp16, 0},
        {"KIMI_TURBO_FC1_BTAB compiled", 0, kimi::kStartupConfigTurboFc1Btab, 0},
        {"KIMI_TURBO_PREFILL_DYNK effective", 0, kimi::kStartupConfigTurboPrefillDynK, 1},
        {"sched_ready fixed (sched, batch budget, repack, KDA inter48, MoE WHT)", 1,
         1u | (1u << 2) | (1u << 11) | (1u << 12) | (1u << 13) | (1u << 14), -1},
        {"KIMI_TURBO_MLA_TC effective", 1, kimi::kStartupSchedTurboMlaTc, 1},
        {"--turbo", 1, 1u << 15, 1},
        {"KIMI_TURBO_DSA_TC effective", 1, kimi::kStartupSchedTurboDsaTc, 1},
        {"--turbo EDV cap", 1, 0xFFu << 3, 1},
        {"prefill wire / replica / RS plan", 1, 0x1Fu << 17, 0},
        {"--turbo weight profile", 1, 3u << 22, 1},
        {"KIMI_DSPARK_DRAFT_W6A8", 1, 1u << 24, 0},
        {"--turbo EDV without renormalization", 1, 1u << 25, 1},
        {"--turbo EDV-aware horizon", 1, 1u << 26, 0},
        {"--turbo BF16-wire c_ms", 1, 1u << 27, 1},
        {"KIMI_DSPARK_GQA_TILED=2", 1, 1u << 28, 0},
        {"KIMI_DSPARK_FC_W6A8", 1, 1u << 29, 0},
        {"KIMI_MOE_DOWN_Q1417 (fingerprint copy only)", 1, 1u << kimi::kStartupFingerprintMoeDownQ1417Bit, -1},
        {"KIMI_TURBO_FC1_BTAB effective", 1, kimi::kStartupSchedTurboFc1Btab, 1},
        {"use_prefill_v7 fixed (v7, RS overlap, Down / residual / ckpt, peer MB, scatter, schedules)", 2,
         1u | (1u << 31) | (7u << 5) | (0xFFu << 8) | (1u << 16) | (3u << 17) | (7u << 19) | (15u << 25) | (1u << 30),
         -1},
        {"KIMI_PREFILL_ONE_PASS", 2, 1u << 1, 0},
        {"KIMI_PREFILL_ALPHA_ON_WEIGHTS active", 2, kimi::kStartupPrefillAlphaOnWeights, 1},
        {"KIMI_WIDE_DECODE_FAST", 2, kimi::kStartupPrefillWideDecodeFast, 1},
        {"KIMI_TURBO_PREFILL_FP8 effective", 2, kimi::kStartupPrefillTurboFp8Mask, 1},
        {"KIMI_TURBO_KDA_FP16 effective", 2, kimi::kStartupPrefillTurboKdaFp16, 1},
        {"KIMI_TURBO_PREFILL_DYNK (fingerprint copy only)", 2, 1u << kimi::kStartupFingerprintTurboPrefillDynkBit, -1},
    };
    constexpr size_t n = sizeof(table) / sizeof(table[0]);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i + 1; j < n; j++) {
            CHECK(table[i].field != table[j].field || (table[i].mask & table[j].mask) == 0u,
                  "%s and %s share bits 0x%08x", table[i].name, table[j].name, table[i].mask & table[j].mask);
        }
    }
    const StartupDigest base = all_off_build_digest();
    for (const SwitchBits& t : table) {
        if (t.kept < 0) continue;
        StartupDigest d = base;
        const uint32_t low = t.mask & (~t.mask + 1u);  // lowest bit of the switch
        switch_field(d, t.field) ^= low;
        CHECK(std::memcmp(&d, &base, sizeof(d)) != 0, "%s: no startup digest change", t.name);
        CHECK(same_fingerprint_input(d, base) == (t.kept == 0), "%s: NVMe fingerprint property (expected %s)", t.name,
              t.kept ? "kept" : "startup-only");
    }
    // The Q14.17 switch is the only one that reaches sched_ready bit 30, and only in the fingerprint copy.
    StartupDigest q = base;
    q.config_flags |= kimi::kStartupConfigMoeDownQ1417;
    const StartupDigest fq = kimi::startup_digest_fingerprint_input(q, default_cache_key());
    CHECK((base.sched_ready & (1u << kimi::kStartupFingerprintMoeDownQ1417Bit)) == 0u &&
              (fq.sched_ready & (1u << kimi::kStartupFingerprintMoeDownQ1417Bit)) != 0u,
          "Q14.17 fingerprint bit");
    // Likewise KIMI_TURBO_PREFILL_DYNK reaches use_prefill_v7 bit 3 only in the fingerprint copy.
    StartupDigest dk = base;
    dk.config_flags |= kimi::kStartupConfigTurboPrefillDynK;
    const StartupDigest fdk = kimi::startup_digest_fingerprint_input(dk, default_cache_key());
    const StartupDigest fb  = kimi::startup_digest_fingerprint_input(base, default_cache_key());
    CHECK((base.use_prefill_v7 & (1u << kimi::kStartupFingerprintTurboPrefillDynkBit)) == 0u &&
              (fb.use_prefill_v7 & (1u << kimi::kStartupFingerprintTurboPrefillDynkBit)) == 0u &&
              (fdk.use_prefill_v7 & (1u << kimi::kStartupFingerprintTurboPrefillDynkBit)) != 0u,
          "KIMI_TURBO_PREFILL_DYNK fingerprint bit");
    // KIMI_WIDE_DECODE_FAST: off in the all-off build, on it changes only use_prefill_v7 and a different NVMe key.
    StartupDigest w = base;
    w.use_prefill_v7 |= kimi::kStartupPrefillWideDecodeFast;
    CHECK((base.use_prefill_v7 & kimi::kStartupPrefillWideDecodeFast) == 0u, "wide decode bit set in the all-off build");
    CHECK(fingerprint_crc(w) != kAllOffFingerprintCrc && fingerprint_crc(base) == kAllOffFingerprintCrc,
          "wide decode NVMe key");
    // The bits other p151 packages assign in use_prefill_v7 (2: prefill alpha, 3: short-suffix decode / partial tip /
    // dynamic-k fingerprint copy, 24: --turbo FP16 KDA) stay clear of it.
    CHECK((kimi::kStartupPrefillWideDecodeFast & ((1u << 2) | (1u << 3) | (1u << 24))) == 0u,
          "wide decode bit aliases a p151 package bit");
    // KIMI_WIDE_DECODE_ROWEXACT (v1.7.0, default off): only use_prefill_v7 bit 29 moves, and it keys its own NVMe
    // entries in the all-off and the default build alike.
    for (const StartupDigest& b : {base, default_build_digest()}) {
        StartupDigest x = b;
        x.use_prefill_v7 |= kimi::kStartupPrefillWideDecodeRowExact;
        uint32_t n = 0u;
        const std::string diff = capture_diff(x, b, n);
        CHECK((b.use_prefill_v7 & kimi::kStartupPrefillWideDecodeRowExact) == 0u && n == 1u &&
                  diff.find("  use_prefill_v7:") != std::string::npos,
              "row-exact wide decode agreement: %s", diff.c_str());
        CHECK(!same_fingerprint_input(x, b) && fingerprint_crc(x) != fingerprint_crc(b), "row-exact wide decode NVMe key");
    }
}

// Package p151-turbo: every switch compiled in but no --turbo keeps the default NVMe fingerprint (the default path is
// the all-off path), and under --turbo every subset of the five switches keys its own NVMe entries.
void test_p151_turbo_switch_sets() {
    std::printf("[TEST] p151-turbo switch sets: default mode shares the fingerprint, --turbo subsets never do\n");
    const StartupDigest def = all_off_build_digest();
    StartupDigest built = def;
    built.config_flags |= kimi::kStartupConfigTurboMlaTc | kimi::kStartupConfigTurboDsaTc |
                          kimi::kStartupConfigTurboKdaFp16 | kimi::kStartupConfigTurboFc1Btab;
    CHECK(same_fingerprint_input(built, def), "compiled switches without --turbo change the NVMe fingerprint");
    struct Eff { uint32_t config, sched, prefill; };
    const Eff eff[] = {
        {kimi::kStartupConfigTurboMlaTc, kimi::kStartupSchedTurboMlaTc, 0u},
        {kimi::kStartupConfigTurboDsaTc, kimi::kStartupSchedTurboDsaTc, 0u},
        {kimi::kStartupConfigTurboKdaFp16, 0u, kimi::kStartupPrefillTurboKdaFp16},
        {kimi::kStartupConfigTurboFc1Btab, kimi::kStartupSchedTurboFc1Btab, 0u},
        {kimi::kStartupConfigTurboPrefillDynK, 0u, 0u},
    };
    constexpr uint32_t n = sizeof(eff) / sizeof(eff[0]);
    std::vector<uint32_t> crcs;
    for (uint32_t set = 0u; set < (1u << n); set++) {
        StartupDigest d = def;
        d.sched_ready |= (1u << 15) | (2u << 22);  // --turbo, HYBRID profile
        for (uint32_t i = 0u; i < n; i++) {
            if ((set & (1u << i)) == 0u) continue;
            d.config_flags |= eff[i].config;
            d.sched_ready |= eff[i].sched;
            d.use_prefill_v7 |= eff[i].prefill;
        }
        crcs.push_back(fingerprint_crc(d));
        CHECK(!same_fingerprint_input(d, def), "--turbo set 0x%02x shares NVMe entries with the all-off build", set);
    }
    for (uint32_t a = 0u; a < crcs.size(); a++) {
        for (uint32_t b = a + 1u; b < crcs.size(); b++) {
            CHECK(crcs[a] != crcs[b], "--turbo sets 0x%02x and 0x%02x share an NVMe fingerprint", a, b);
        }
    }
}

void test_router_row_modes() {
    const StartupDigest dense = all_off_build_digest();
    CHECK(kimi::startup_router_row_flags(false, false) == 0u, "dense router changed default startup flags");
    StartupDigest compact = dense, checked = dense;
    compact.switch_flags |= kimi::startup_router_row_flags(true, false);
    checked.switch_flags |= kimi::startup_router_row_flags(true, true);
    const char* fields[] = {"switch_flags"};
    expect_startup_only_diff("compact router", compact, fields, 1u);
    expect_startup_only_diff("checked compact router", checked, fields, 1u);
    CHECK(std::memcmp(&compact, &checked, sizeof(compact)) != 0, "compact and checked router modes agree");
}

// Short-prompt prior record of a KIMI_IRLS_SHORT_PRIOR=1 build with the default short values (kimi_dspark_tree.h:
// 16,384 tokens, the constants fitted to the k1p5-tuned drafter).
kimi::StartupDigestShortPrior default_short_prior() {
    kimi::StartupDigestShortPrior r{};
    r.magic = kimi::KIMI_SHORT_PRIOR_DIGEST_MAGIC;
    r.short_prompt_tokens = 16384u;
    r.slope_bits = fbits(0.769f);
    const float b[5] = {-1.503f, -1.582f, -1.533f, -1.730f, -1.854f};
    for (uint32_t k = 0u; k < 5u; k++) r.intercept_bits[k] = fbits(b[k]);
    return r;
}

void test_irls_variants() {
    std::printf("[TEST] Estimator variants: early first refit and short-prompt prior\n");
    const StartupDigest def = all_off_build_digest();
    CHECK(def.dspark_irls_variant == 0u && kimi::startup_digest_irls_variant(0u, 0u) == 0u,
          "a build without the variants must keep the reserved word 0");
    CHECK(offsetof(StartupDigest, dspark_irls_variant) == 228u, "the variant word moved from the reserved slot");
    CHECK(nvme_cache_crc32c(&def, sizeof(def), 0x517CC1B7u) == kAllOffWireCrc,
          "all-off build wire bytes changed: crc 0x%08x, pinned 0x%08x",
          nvme_cache_crc32c(&def, sizeof(def), 0x517CC1B7u), kAllOffWireCrc);

    StartupDigest refit24 = def, refit20 = def, shortp = def, both = def;
    refit24.dspark_irls_variant = kimi::startup_digest_irls_variant(24u, 0u);
    refit20.dspark_irls_variant = kimi::startup_digest_irls_variant(20u, 0u);
    shortp.dspark_irls_variant = kimi::startup_digest_irls_variant(0u, 1u);
    both.dspark_irls_variant = kimi::startup_digest_irls_variant(24u, 1u);
    CHECK(refit24.dspark_irls_variant == 24u && shortp.dspark_irls_variant == kimi::kStartupIrlsShortPrior &&
              both.dspark_irls_variant == (24u | kimi::kStartupIrlsShortPrior),
          "variant encoding 0x%08x 0x%08x 0x%08x", refit24.dspark_irls_variant, shortp.dspark_irls_variant,
          both.dspark_irls_variant);
    const char* fields[] = {"dspark_irls_variant"};
    expect_startup_only_diff("first refit 24", refit24, fields, 1u);
    expect_startup_only_diff("short-prompt prior", shortp, fields, 1u);
    expect_startup_only_diff("short-prompt prior + first refit 24", both, fields, 1u);
    const StartupDigest all[] = {def, refit24, refit20, shortp, both};
    for (uint32_t i = 0u; i < 5u; i++) {
        for (uint32_t j = 0u; j < i; j++) {
            CHECK(std::memcmp(&all[i], &all[j], sizeof(def)) != 0, "estimator variants %u and %u collide", i, j);
        }
    }

    // The short-prompt record: layout, and every value compared exactly.
    uint32_t next = 0u;
    for (const auto& f : kimi::kStartupShortPriorFields) {
        CHECK(f.offset == next, "short-prior field %s at offset %u, expected %u", f.name, f.offset, next);
        next = f.offset + f.size;
    }
    CHECK(next == sizeof(kimi::StartupDigestShortPrior), "short-prior field table covers %u of %zu bytes", next,
          sizeof(kimi::StartupDigestShortPrior));
    CHECK(kimi::KIMI_SHORT_PRIOR_DIGEST_MAGIC == 0x4B494D4953503031ull, "short-prior magic is not KIMISP01");
    const kimi::StartupDigestShortPrior base = default_short_prior();
    kimi::StartupDigestShortPrior v[7];
    for (auto& x : v) x = base;
    v[0].slope_bits = fbits(std::nextafter(0.769f, 1.0f));
    for (uint32_t k = 0u; k < 5u; k++) v[1u + k].intercept_bits[k] = fbits(-0.65f);
    v[6].short_prompt_tokens = 4096u;
    for (uint32_t i = 0u; i < 7u; i++) {
        CHECK(std::memcmp(&v[i], &base, sizeof(base)) != 0, "short-prior variant %u has the default record", i);
        for (uint32_t j = 0u; j < i; j++) {
            CHECK(std::memcmp(&v[i], &v[j], sizeof(base)) != 0, "short-prior variants %u and %u collide", i, j);
        }
    }
    FILE* f = std::tmpfile();
    if (f) {
        const uint32_t n0 = kimi::startup_short_prior_print_diff(f, "[t]", base, base);
        const uint32_t n = kimi::startup_short_prior_print_diff(f, "[t]", v[3], base);
        std::fflush(f);
        std::rewind(f);
        std::string out;
        char buf[256];
        while (std::fgets(buf, sizeof(buf), f)) out += buf;
        std::fclose(f);
        CHECK(n0 == 0u && n == 1u && out.find("[t]  intercept_bits[2]:") != std::string::npos,
              "short-prior report (%u, %u):\n%s", n0, n, out.c_str());
    }
}

// The KV pool the fingerprint records on a RAM-clipped boot ignores the C=1 KV cache arena (transport only): the same
// boot with KIMI_REMOTE_KV_CACHE 0 and 1 keys the same NVMe entries, clipped or not.
void test_cache_pool_tokens_transport_only() {
    std::printf("[TEST] NVMe pool tokens ignore the remote-KV cache reservation\n");
    const uint64_t gib = 1ull << 30, ceiling = 116ull * gib, page = 8730000ull, draft = 600ull << 20;
    const uint64_t rkv = 174ull << 20;  // ArenaView::arena_bytes(24)
    const uint32_t unclipped = 2097152u;
    struct Case { uint64_t est_total, base_fixed; };
    const Case cases[] = {
        {ceiling - (100ull << 20), ceiling - 12ull * gib},  // fits without the cache, clipped only with it
        {ceiling + 2ull * gib, ceiling - 9ull * gib},        // clipped with and without
        {ceiling - 4ull * gib, ceiling - 20ull * gib},       // fits in both
    };
    for (const Case& c : cases) {
        const uint32_t off = kimi::startup_digest_cache_pool_tokens(unclipped, ceiling, c.est_total, c.base_fixed,
                                                                    draft, 0u, page, 6u, 256u);
        const uint32_t on  = kimi::startup_digest_cache_pool_tokens(unclipped, ceiling, c.est_total + rkv,
                                                                    c.base_fixed + rkv, draft, rkv, page, 6u, 256u);
        CHECK(off == on, "pool tokens differ with the KV cache reservation: %u vs %u", off, on);
    }
    // Unchanged historical rule for the default build.
    const uint32_t clipped = kimi::startup_digest_cache_pool_tokens(unclipped, ceiling, ceiling + 2ull * gib,
                                                                    ceiling - 9ull * gib, draft, 0u, page, 6u, 256u);
    CHECK(clipped == uint32_t((ceiling - (ceiling - 9ull * gib - draft)) / page) * 6u * 256u,
          "historical clipped pool tokens changed");
}

void test_v160_default_build() {
    std::printf("[TEST] v1.7.0 default build: pinned bytes, fields against the all-off build, its own NVMe key\n");
    const StartupDigest def = default_build_digest();
    const StartupDigest off = all_off_build_digest();
    const uint32_t wire = nvme_cache_crc32c(&def, sizeof(def), 0x517CC1B7u);
    CHECK(wire == kDefaultWireCrc, "default build wire bytes: crc 0x%08x, pinned 0x%08x", wire, kDefaultWireCrc);
    const StartupDigest fp = kimi::startup_digest_fingerprint_input(def, default_cache_key());
    uint32_t words[34];
    std::memcpy(words, &fp, sizeof(words));
    for (uint32_t i = 0u; i < 34u; i++) {
        CHECK(words[i] == kDefaultFingerprintWords[i], "default fingerprint word %u = 0x%08x, pinned 0x%08x", i,
              words[i], kDefaultFingerprintWords[i]);
    }
    CHECK(fingerprint_crc(def) == kDefaultFingerprintCrc, "default fingerprint crc 0x%08x, pinned 0x%08x",
          fingerprint_crc(def), kDefaultFingerprintCrc);
    const kimi::StartupDigestShortPrior sp = default_short_prior();
    const uint32_t sp_crc = nvme_cache_crc32c(&sp, sizeof(sp), 0x517CC1B7u);
    CHECK(sp_crc == kDefaultShortPriorCrc, "default short-prior record crc 0x%08x, pinned 0x%08x", sp_crc,
          kDefaultShortPriorCrc);

    // Against the all-off build: exactly eight fields differ (sam_bypass since KIMI_WIDE_COPY_ADAPTIVE, opt_flags since
    // KIMI_PREFILL_COMM_OPT), so the two refuse to start together.
    uint32_t n = 0u;
    const std::string out = capture_diff(def, off, n);
    CHECK(n == 8u, "default vs all-off: %u differing fields, want 8:\n%s", n, out.c_str());
    for (const char* f : {"mla_mirror_window", "sam_bypass", "use_prefill_v7", "sched_policy_version", "config_flags",
                          "dspark_irls_variant", "switch_flags", "opt_flags"}) {
        CHECK(out.find(std::string("[t]  ") + f + ":") != std::string::npos, "default vs all-off: %s not named:\n%s",
              f, out.c_str());
    }
    // The NVMe key moves by the wide-decode and partial-tip bits: the mirror and its window,
    // the router-row and policy switches, the compiled --turbo switches and the estimator variants are startup-only.
    CHECK(!same_fingerprint_input(def, off) && fingerprint_crc(def) != kAllOffFingerprintCrc,
          "the default build reuses the all-off (v1.5.0 / v1.5.1 default) NVMe entries");
    StartupDigest off_arith = off;
    off_arith.use_prefill_v7 |= kimi::kStartupPrefillWideDecodeFast;
    off_arith.switch_flags |= kimi::kStartupSwitchPartialTip;
    CHECK(same_fingerprint_input(def, off_arith), "unexpected default NVMe fingerprint bits");
    StartupDigest tip = def;
    tip.switch_flags &= ~kimi::kStartupSwitchPartialTip;
    CHECK(!same_fingerprint_input(tip, def) && fingerprint_crc(tip) != fingerprint_crc(def),
          "turning KIMI_PARTIAL_TIP_CACHE off shares default NVMe entries");
    // With --turbo the default build keys its own entries too.
    const StartupDigest t_def = turbo_build_digest(false), t_off = turbo_build_digest(true);
    CHECK(t_def.dspark_irls_variant == 0u && t_def.dspark_irls_variant == t_off.dspark_irls_variant,
          "--turbo must agree on regular refits and skip the short-prior record in either build");
    CHECK(!same_fingerprint_input(t_def, t_off) && fingerprint_crc(t_def) != fingerprint_crc(t_off),
          "--turbo: the default build reuses the all-off NVMe entries");
    CHECK(!same_fingerprint_input(t_def, def), "--turbo shares NVMe entries with default mode");
    // v1.6.0 against v1.5.2 (the same model without the v1.6.0 switches): both modes key NVMe entries of their own.
    const uint32_t v160_bits = kimi::kStartupSwitchPartialTip | kimi::kStartupPrefillGeometry |
                               kimi::kStartupSwitchDsaDispatch | kimi::startup_decode_dynk_bits(true, kimi::kDynkPolicyCode, true) |
                               kimi::kStartupSwitchEdvSpecial;
    StartupDigest v152 = def, t_v152 = t_def;
    v152.switch_flags &= ~v160_bits;
    t_v152.switch_flags &= ~v160_bits;
    v152.sched_policy_version = t_v152.sched_policy_version = 8u;  // v1.5.2
    CHECK(fingerprint_crc(v152) == 0x44986f72u, "v1.5.2 default fingerprint model moved: 0x%08x", fingerprint_crc(v152));
    CHECK(!same_fingerprint_input(v152, def), "the v1.6.0 default build reuses v1.5.2 NVMe entries");
    CHECK(!same_fingerprint_input(t_v152, t_def), "v1.6.0 --turbo reuses v1.5.2 --turbo NVMe entries");
    std::printf("  NVMe fingerprint crc: default 0x%08x (v1.5.2 0x%08x), --turbo 0x%08x (v1.5.2 0x%08x)\n",
                fingerprint_crc(def), fingerprint_crc(v152), fingerprint_crc(t_def), fingerprint_crc(t_v152));
}

void test_mismatch_report() {
    std::printf("[TEST] Mismatch report names the differing fields\n");
    const StartupDigest base = all_off_build_digest();
    uint32_t n = 99u;
    std::string out = capture_diff(base, base, n);
    CHECK(n == 0u && out.empty(), "identical digests report %u fields: %s", n, out.c_str());
    StartupDigest d = base;
    d.spec_beam_passes = kimi::startup_digest_spec_passes(2u, 0u, 0u);
    d.moe_wht_out_layers[2] ^= 1u << 3u;
    d.magic = 0x4B494D4956383137ull;
    out = capture_diff(d, base, n);
    CHECK(n == 3u, "reported %u differing fields, want 3:\n%s", n, out.c_str());
    CHECK(out.find("[t]  spec_beam_passes: local=0x1000") != std::string::npos, "spec_beam_passes not named:\n%s",
          out.c_str());
    CHECK(out.find("[t]  moe_wht_out_layers[2]:") != std::string::npos &&
              out.find("moe_wht_out_layers[0]") == std::string::npos,
          "array word not named precisely:\n%s", out.c_str());
    CHECK(out.find("[t]  magic: local=0x4b494d4956383137 r0=0x4b494d4956383139") != std::string::npos,
          "magic not named:\n%s", out.c_str());
}

}  // namespace

static void test_pipeline_wire_layout() {
    for (bool v7 : {false, true}) {
        unsigned owners[576]{};
        for (uint32_t r = 0; r < 6; ++r) {
            const auto part = kimi::MlaInputShard::for_rank(r, v7);
            CHECK(part.packet_cols == kimi::MlaInputShard::for_rank(0, v7).packet_cols,
                  "MLA gather payload differs on rank %u", r);
            CHECK(part.kv_begin + part.kv_cols <= 576u && part.qa_cols + part.kv_cols <= part.packet_cols,
                  "MLA shard exceeds weights or packet");
            CHECK(part.copy_begin + part.copy_count <= part.kv_cols, "MLA ownership exceeds GEMV output");
            CHECK(!v7 || part.kv_begin % 128u == 0u, "V7 shard must start on a panel");
            for (uint32_t i = 0; i < part.copy_count; ++i) {
                const uint32_t col = part.kv_begin + part.copy_begin + i;
                if (col < 576u) ++owners[col];
            }
        }
        for (unsigned count : owners) CHECK(count == 1, "MLA output column needs exactly one owner");
    }
}

static void test_pipeline_check_vote() {
    kimi::PipelineCheckVote votes[6]{};
    for (auto& v : votes) v.valid = 1;
    unsigned long long totals[3]{};
    CHECK(kimi::PipelineCheckVote::summarize(votes, 6, totals), "clean mesh rejected");
    for (auto& v : votes) {
        v.valid = 0;
        CHECK(!kimi::PipelineCheckVote::summarize(votes, 6, totals), "failed rank accepted");
        v.valid = 1;
        for (unsigned i = 0; i < 3; ++i) {
            unsigned long long mismatch_totals[3]{};
            v.mismatches[i] = 7;
            CHECK(!kimi::PipelineCheckVote::summarize(votes, 6, mismatch_totals), "parity mismatch accepted");
            CHECK(mismatch_totals[i] == 7, "incorrect mismatch total");
            v.mismatches[i] = 0;
        }
    }
}

static void test_switch_bits() {
    // config_flags: every switch (and the force-redo period field) owns its bits.
    const std::pair<const char*, uint32_t> config_bits[] = {
        {"enable_dspark", kimi::kStartupConfigEnableDspark},
        {"KIMI_REMOTE_KV_CACHE", kimi::kStartupConfigRemoteKvCache},
        {"KIMI_REMOTE_KV_CACHE_CHECK", kimi::kStartupConfigRemoteKvCacheCheck},
        {"KIMI_REMOTE_KV_CACHE_CHECK=2", kimi::kStartupConfigRemoteKvCacheCorrupt},
        {"KIMI_PREFILL_ONE_PASS_FORCE_REDO", kimi::kStartupConfigOnePassForceRedo},
        {"KIMI_PREFILL_ONE_PASS_FORCE_REDO period", 0xFFFFu << kimi::kStartupConfigOnePassForceRedoShift},
        {"KIMI_MOE_DOWN_Q1417", kimi::kStartupConfigMoeDownQ1417},
    };
    uint32_t used = 0u;
    for (const auto& b : config_bits) {
        CHECK(b.second != 0u && (used & b.second) == 0u, "config_flags bits of %s (0x%08x) overlap 0x%08x", b.first,
              b.second, used);
        used |= b.second;
    }
    // dspark_irls_variant: first-refit field and short-prior bit are disjoint; a build without them keeps 0.
    CHECK((kimi::kStartupIrlsFirstRefitMask & kimi::kStartupIrlsShortPrior) == 0u, "dspark_irls_variant bits overlap");
    CHECK(kimi::startup_digest_irls_variant(0u, 0u) == 0u, "dspark_irls_variant of a build without the variants is not 0");

    // Decision-policy version: one table for every package (sched/sched_policy_version.h). 18 / 19 with every
    // policy switch off.
    CHECK(SCHED_V7_POLICY_VERSION(1, 0u) == 18u, "all-off policy version with the wide-copy gate");
    CHECK(SCHED_V7_POLICY_VERSION(0, 0u) == 19u, "all-off policy version without the wide-copy gate");
    CHECK(SCHED_V7_POLICY_MIN_MATCH_BITS(16) == 0u, "the default wide-copy threshold adds a bit");
    // Each switch: a single bit above bit 7, none shared, none inside the threshold field (bits 16..23).
    std::vector<uint32_t> options;  // every non-default value of every policy switch
    uint32_t policy_used = SCHED_V7_POLICY_MIN_MATCH_MASK;
    for (uint32_t bit : kSchedV7PolicySwitchBitTable) {
        CHECK(bit >= 256u && (bit & (bit - 1u)) == 0u && (policy_used & bit) == 0u,
              "policy switch bit 0x%x is not a bit of its own above bit 7", bit);
        policy_used |= bit;
        options.push_back(bit);
    }
    for (uint32_t mm = 8u; mm <= 64u; mm++) {
        if (mm == 16u) continue;
        const uint32_t field = SCHED_V7_POLICY_MIN_MATCH_BITS(mm);
        CHECK(field != 0u && (field & ~SCHED_V7_POLICY_MIN_MATCH_MASK) == 0u, "threshold %u leaves bits 16..23", mm);
        options.push_back(field);
    }
    // Every switch off, every single switch and every pair of switches (two thresholds are one switch, not a pair),
    // with and without the wide-copy gate: all versions distinct.
    std::set<uint32_t> versions;
    uint32_t settings = 0u;
    for (uint32_t gate = 0u; gate < 2u; gate++) {
        versions.insert(SCHED_V7_POLICY_VERSION(gate, 0u));
        settings++;
        for (size_t i = 0u; i < options.size(); i++) {
            versions.insert(SCHED_V7_POLICY_VERSION(gate, options[i]));
            settings++;
            for (size_t j = i + 1u; j < options.size(); j++) {
                if ((options[i] & SCHED_V7_POLICY_MIN_MATCH_MASK) && (options[j] & SCHED_V7_POLICY_MIN_MATCH_MASK))
                    continue;
                versions.insert(SCHED_V7_POLICY_VERSION(gate, options[i] | options[j]));
                settings++;
            }
        }
    }
    CHECK(versions.size() == settings, "%zu policy versions for %u switch settings", versions.size(), settings);
    // This build's value is the composition of the switches it was compiled with.
    const uint32_t v = SCHED_V7_DECISION_POLICY_VERSION;
    const uint32_t expect_bits =
        ((KIMI_WIDE_COPY_MIN_MATCH) == 16 ? 0u : (uint32_t(KIMI_WIDE_COPY_MIN_MATCH) << 16)) |
        ((KIMI_REPL_HEAD_DEMOTE) ? (1u << 26) : 0u) | ((KIMI_PARTIAL_TIP_CACHE) ? (1u << 27) : 0u) |
        ((KIMI_COALESCE_COLD_PREFIX) ? (1u << 28) : 0u) | ((KIMI_PREFILL_NEAR_TAIL_CKPT) ? (1u << 30) : 0u);
    // Bit 31 is the v1.6.1 turbo control policy, set by startup_apply_control_policy, never by a build switch.
    CHECK((v & SCHED_V7_POLICY_BIT_TURBO_CONTROL) == 0u, "a build switch sets decision-policy bit 31");
    for (uint32_t mask = 0; mask < 8; ++mask) {
        const uint32_t bits = mask << 26;
        const uint32_t cap = SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP;
        CHECK(SCHED_V7_POLICY_VERSION(1, bits | cap) == SCHED_V7_POLICY_VERSION(1, bits) + cap + 2u,
              "ordered admission policy revision for mask %u", mask);
    }
    for (uint32_t mask = 1; mask < 8; ++mask) {
        const uint32_t bits = mask << 26;
        CHECK(SCHED_V7_POLICY_VERSION(1, bits) == bits + 118u &&
              SCHED_V7_POLICY_VERSION(0, bits) == bits + 119u, "cache policy revision for mask %u", mask);
    }
    const uint32_t revision = (expect_bits & (7u << 26)) ? 100u : 0u;
    const uint32_t expect = ((KIMI_WIDE_COPY_GATE) ? 18u : 19u) + revision + expect_bits +
        (KIMI_WIDE_COPY_ADAPTIVE ? (KIMI_WIDE_COPY_FIXED_CAP == 64 ? 112u :
                                    KIMI_WIDE_COPY_FIXED_CAP == 32 ? 108u : 104u) : 0u) +
        ((KIMI_POLICY_FILE) ? 20u : 0u);
    CHECK(v == expect, "this build's decision-policy version %u, expected %u", v, expect);
    CHECK(sched_v7_policy_version_has_policy_file(v) == (KIMI_POLICY_FILE != 0),
          "this build's version 0x%x does not identify KIMI_POLICY_FILE=%d", v, int(KIMI_POLICY_FILE));
    // The policy-file revision (+20): every revision of every setting, with the cap, the copy policies and the turbo
    // control bit, keeps a value of its own and stays in the low byte.
    std::set<uint32_t> revisions;
    uint32_t revision_settings = 0u;
    for (uint32_t gate = 0u; gate < 2u; gate++)
        for (uint32_t serving : {0u, SCHED_V7_CACHE_POLICIES})
            for (uint32_t cap : {0u, SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP})
                for (uint32_t copy : {0u, 104u, 108u, 112u})
                    for (uint32_t file : {0u, 20u})
                        for (uint32_t control : {0u, SCHED_V7_POLICY_BIT_TURBO_CONTROL}) {
                            const uint32_t pv = (SCHED_V7_POLICY_VERSION(gate, serving | cap) + copy + file) | control;
                            CHECK((pv & ~0xFFu) == (serving | cap | control) &&
                                      sched_v7_policy_version_has_policy_file(pv) == (file != 0u),
                                  "policy-file revision of 0x%x", pv);
                            revisions.insert(pv);
                            revision_settings++;
                        }
    CHECK(revisions.size() == revision_settings, "%zu versions for %u revision settings", revisions.size(),
          revision_settings);
    std::printf("  decision-policy version of this build: %u (0x%x)\n", v, v);
}

static void test_prefill_trials() {
    auto base = turbo_build_digest(false);
    base.sam_ready |= (15u << 20u) | (3u << 16u) | (3u << 24u) | (2u << 26u);
    base.pf_v7_chunk_m = 4096;
    std::set<uint64_t> tags, keys;
    for (unsigned mode = 0; mode < 10; ++mode) for (bool router : {false,true}) {
        auto boot = base;
        kimi::startup_prefill_trials(boot, mode, router);
        CHECK((boot.pf_v7_chunk_m & ~(kimi::kStartupFp8Pair | kimi::kStartupFp8Direct)) == 4096, "chunk size changed");
        CHECK(tags.insert((uint64_t(boot.pf_v7_chunk_m) << 32) | boot.sam_ready).second, "wire collision");
        auto key = kimi::startup_digest_fingerprint_input(boot, default_cache_key());
        CHECK(keys.insert((uint64_t(key.pf_v7_chunk_m) << 32) | key.sam_ready).second, "disk collision");
        const bool stock = !mode && !router;
        CHECK(kimi::startup_records_match(boot, base) == stock, "prefill trial wire mismatch");
        CHECK(same_fingerprint_input(boot, base) == stock, "prefill trial reused stock cache");
    }
}

static void test_kda18_digest() {
    auto base = turbo_build_digest(false);
    // FJ votes including both bits of T18, TM18, TL18 and P18.
    base.pf_v7_chunk_m = 4096u | (3u << 29u) | (1u << 24u) | (1u << 27u) | kimi::kStartupSharedPrefix;
    for (unsigned mode = 0; mode < 10; ++mode) for (bool router : {false,true}) {
        auto stock = base;
        kimi::startup_prefill_trials(stock, mode, router);
        auto trial = stock;
        trial.pf_v7_chunk_m |= kimi::kStartupKda18;
        CHECK(!kimi::startup_records_match(trial, stock), "KDA18 absent from boot vote");
        CHECK(!same_fingerprint_input(trial, stock), "KDA18 reused stock cache");
        CHECK((trial.pf_v7_chunk_m & ~kimi::kStartupKda18) == stock.pf_v7_chunk_m,
              "KDA18 altered another trial or geometry");
    }
}

static void test_p18_shared_digest() {
    auto base = turbo_build_digest(false);
    base.pf_v7_chunk_m = 4096;
    for (unsigned mode = 0; mode < 8; ++mode) for (bool router : {false,true}) {
        auto stock = base;
        kimi::startup_prefill_trials(stock, mode, router);
        auto trial = stock;
        trial.pf_v7_chunk_m |= kimi::kStartupSharedPrefix;
        CHECK(!kimi::startup_records_match(trial, stock), "shared prefix absent from boot vote");
        CHECK(!same_fingerprint_input(trial, stock), "shared prefix reused stock cache");
        CHECK((trial.pf_v7_chunk_m & ~kimi::kStartupSharedPrefix) == stock.pf_v7_chunk_m,
              "shared prefix altered the underlying geometry");
    }
    // Disk salt applied after the vote. Check the no-replica fallback, every
    // partial shared prefix and every router prefix on the full shared tier.
    std::set<uint32_t> salts;
    uint8_t geometry[KIMI_NUM_LAYERS]{};
    for (unsigned i = 0; i <= 2u * (KIMI_NUM_LAYERS - 1u); ++i) {
        if (i > 0) geometry[1u + (i-1u) % (KIMI_NUM_LAYERS-1u)] = i < KIMI_NUM_LAYERS ? 1u : 3u;
        CHECK(salts.insert(nvme_cache_crc32c(geometry, sizeof(geometry), 0x50313853u)).second,
              "replica checkpoint salt collision");
    }
}

static void test_glp_startup_modes() {
    for (auto reference : {default_build_digest(), turbo_build_digest(false)}) {
        for (unsigned policy = 0; policy < 2; ++policy) {
            if (policy) reference.sched_policy_version += SCHED_V7_POLICY_FILE_REVISION_STEP;
            CHECK(reference.magic == kimi::startup_glp_magic(false, false), "legacy wire magic changed");
            auto glp = reference, capture = reference;
            glp.magic = kimi::startup_glp_magic(true, false);
            capture.magic = kimi::startup_glp_magic(false, true);
            CHECK(capture.magic != (reference.magic ^ (1ull << 62)), "legacy GLP collector can join");
            CHECK(!kimi::startup_records_match(glp, reference) && !kimi::startup_records_match(capture, reference)
                  && !kimi::startup_records_match(glp, capture), "GLP mode mismatch passed startup");
            CHECK(kimi::startup_policy_record_follows(glp) == bool(policy), "GLP changed policy exchange");
            CHECK(same_fingerprint_input(reference, glp), "disk separation must use the GLP directory and namespace");
        }
    }
}

// Exercise the full wire product, even schedules that currently select disjoint graphs.
static void test_combined_trials() {
    constexpr uint32_t glint[] = {0u, kimi::startup_glint(1, true), kimi::startup_glint(2, true),
                                  kimi::startup_glint(1, false)};
    constexpr uint32_t occupied = 1u | (15u << 1u) | (1u << 6u) | (255u << 8u) |
                                  (3u << 16u) | (15u << 20u) | (3u << 24u) | (3u << 26u);
    std::set<uint64_t> tags;
    for (uint32_t g : glint) for (unsigned s = 0; s < 4; ++s) for (unsigned fp8 = 0; fp8 < 10; ++fp8)
        for (bool router : {false,true}) for (bool slab : {false,true}) {
            auto d = default_build_digest();
            d.sam_ready = g | kimi::s18::vote(s) | (slab ? kimi::slab18::vote : 0u);
            d.pf_v7_chunk_m = 256;
            kimi::startup_prefill_trials(d, fp8, router);
            const uint32_t tag = d.sam_ready;
            CHECK(!(tag & occupied), "trial overlaps a pre-existing sam_ready bit");
            CHECK(tags.insert((uint64_t(d.pf_v7_chunk_m) << 32) | tag).second, "two trial configurations alias");
            d.sam_ready |= occupied;
            const auto key = kimi::startup_digest_fingerprint_input(d, default_cache_key());
            CHECK((key.sam_ready & ~occupied & ~kimi::kGlintMask) == (tag & ~kimi::kGlintMask),
                  "disk key lost a prefill, SLAB or shared K2 vote");
        }
    CHECK(tags.size() == 640, "incomplete trial matrix");
}

static void test_glint_digest() {
    static_assert(kimi::startup_glint(1, true) == (1u << 5u));
    static_assert(kimi::startup_glint(2, true) == (1u << 28u));
    static_assert(kimi::startup_glint(1, false) == kimi::startup_glint(2, false));
    static_assert((kimi::kGlintMask & (1u << 7u)) == 0u);
    static_assert((kimi::kGlintMask & ((3u << 16u) | kimi::kStartupShortPrefill | (3u << 26u))) == 0u);
    for (auto reference : {default_build_digest(), turbo_build_digest(false)}) {
        // Both batch votes, short prefill and ALTO2 must coexist with GLINT.
        reference.sam_ready |= (1u << 7u) | (3u << 16u) | kimi::kStartupShortPrefill | (2u << 26u);
        for (unsigned arm : {1u, 2u}) {
            auto ready = reference, disabled = reference, other = reference;
            ready.sam_ready |= kimi::startup_glint(arm, true);
            disabled.sam_ready |= kimi::startup_glint(arm, false);
            other.sam_ready |= kimi::startup_glint(3u - arm, true);
            CHECK(!kimi::startup_records_match(ready, disabled), "GLINT readiness hidden by B18 ALTO");
            CHECK(!kimi::startup_records_match(ready, other), "different GLINT arms passed startup");
            CHECK(!kimi::startup_records_match(reference, disabled), "GLINT build mismatch passed startup");
#if KIMI_AST_GLINT
            CHECK(same_fingerprint_input(reference, ready) && same_fingerprint_input(reference, disabled),
                  "GLINT gather changed NVMe key");
            auto shared = ready;
            shared.sam_ready ^= (1u << 7u);
            CHECK(!kimi::startup_records_match(shared, ready), "GLINT shadowed the S18 shared vote");
            ready.sam_ready ^= (1u << 17u);
            CHECK(!same_fingerprint_input(reference, ready), "GLINT dropped the batch FINCH disk bit");
#if !KIMI_B18_ALTO
            disabled.sam_ready ^= (1u << 16u);
            CHECK(!same_fingerprint_input(reference, disabled), "GLINT dropped the ALTO vote");
#endif
#endif
        }
    }
}

static void test_short_prefill_digest() {
    for (const auto& reference : {default_build_digest(), turbo_build_digest(false)}) {
        auto experimental = reference;
        experimental.sam_ready |= kimi::kStartupShortPrefill;
        CHECK(!kimi::startup_records_match(reference, experimental), "short prefill skew passed startup");
        CHECK(!same_fingerprint_input(reference, experimental), "short prefill shared an NVMe key");
    }
}

static void test_copy_model_digest() {
    // Change one policy input at a time. Rank agreement must fail, while the
    // historical NVMe fingerprint and the low mode/bypass bits stay identical.
    auto check_model = [](const kimi::spec_boost::WideCopyModel& model) {
        auto root = default_build_digest(), peer = root;
        peer.sam_bypass = (root.sam_bypass & 1u) | kimi::startup_copy_policy_bits(0, model);
        CHECK(!kimi::startup_records_match(root, peer), "wide model skew passed startup");
        CHECK((root.sam_bypass & 7u) == (peer.sam_bypass & 7u) && same_fingerprint_input(root, peer),
              "wide model changed mode or NVMe key");
    };
    auto model = kimi::spec_boost::wide_model;
    for (auto& level : model.levels) { ++level; check_model(model); --level; }
    for (auto& band : model.bands) { ++band; check_model(model); --band; }
    for (auto& band : model.verify_us)
        for (auto& coefficient : band) { ++coefficient; check_model(model); --coefficient; }
    for (auto* field : {&model.draft_us, &model.bypass_us, &model.reprobe_after, &model.initial_narrow_tokens}) {
        ++*field; check_model(model); --*field;
    }
    for (auto& end : model.prior_ends) { ++end; check_model(model); --end; }
    for (auto* field : {&model.short_decay, &model.prior_weight, &model.narrow_margin,
                        &model.long_prior[0], &model.long_prior[1], &model.long_prior[2], &model.long_prior[3]}) {
        const double saved = *field;
        *field = saved + .125;
        check_model(model);
        *field = saved;
    }
}

int main() {
    {
        StartupDigest old = turbo_build_digest(false), updated = old;
        updated.dspark_loaded |= kimi::kStartupBindingReclaim;
        CHECK(!kimi::startup_records_match(old, updated), "mixed binding reclaim policy agreed");
        CHECK(same_fingerprint_input(old, updated), "binding reclaim changed the NVMe key");
    }
    test_pipeline_wire_layout();
    test_pipeline_check_vote();
    test_down_two_pass();
    test_layout();
    test_profile_schedule();
    test_mirror_window();
    test_pass_band_encoding();
    test_horizon_collision();
    test_dspark_prior();
    test_prefill_trials();
    test_p18_shared_digest();
    test_kda18_digest();
    test_glp_startup_modes();
    test_glint_digest();
    test_combined_trials();
    test_short_prefill_digest();
    test_copy_model_digest();
    test_fingerprint_pinned();
    test_turbo_prefill_dynk();
    test_turbo_decode_dynk();
    test_short_suffix_fingerprint();
    test_fingerprint_invariance();
    test_prefill_alpha_digest();
    test_cache_pool_tokens_transport_only();
    test_default_vs_variant_builds();
    test_turbo_prefill_fp8();
    test_turbo_mla_tc();
    test_turbo_dsa_tc();
    test_turbo_kda_fp16();
    test_turbo_fc1_btab();
    test_switch_bit_table();
    test_p151_turbo_switch_sets();
    test_switch_flags_bits();
    test_prefill_workspace_agreement();
    test_dsa_dispatch_record();
    test_control_policy();
    test_policy_file_agreement();
#if KIMI_TURBO_EDV_SPECIAL_GUARD
    test_edv_special();
#endif
    test_prefill_comm_digest();
    test_router_row_modes();
    test_irls_variants();
    test_mismatch_report();
    test_switch_bits();
    test_v160_default_build();
    if (g_fail) {
        std::printf("test_startup_digest_host: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_startup_digest_host: all checks passed\n");
    return 0;
}
