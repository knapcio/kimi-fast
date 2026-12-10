// test_startup_digest_host.cpp — Host-only checks of the cross-rank StartupDigest (src/startup_digest.h).
//
//   1. Layout: the field table covers every byte once, pre-existing fields keep their KIMIV807 offsets.
//   2. Pass-2 band: every legal (pass count, band) combination encodes to its own spec_beam_passes value, including
//      the band [0, 0] versus the full band [0, 1000]; the one-pass default keeps the value 1.
//   3. Horizon cost model: two models whose old 32-bit tag collided give different digests; the default (94.6 / 7.0)
//      and a -DKIMI_HORIZON_STEP_MS=84.6 -DKIMI_HORIZON_ROW_MS=5.39 build differ in exactly the two cost fields; every
//      DSpark warm-prior value (slope, five intercepts, refit interval, counts, curvature) is compared exactly.
//   3c. Estimator variants: an early first refit and the short-prompt prior each change only dspark_irls_variant
//      (and not the NVMe fingerprint); the default build's complete wire bytes are pinned; every short-prompt prior
//      value is compared exactly in its own record, and the record's report names the differing fields.
//   3b. Remote-KV cache: the default build sets config_flags bit 1 (src/remote_kv_cache.h), a build without the cache
//      differs from it in exactly config_flags, and both have the same NVMe fingerprint.
//   4. NVMe fingerprint: the canonical input of a default production build is pinned byte for byte (it equals the
//      KIMIV807 input of the previous layout), and pass count / band, horizon model and every startup-only field leave
//      it unchanged; the Q14.17 decode MoE Down build switch (config_flags bit 7) changes it.
//   5. Mismatch report: names exactly the differing fields.
//   6. Switch bits: no two build switches share a config_flags or dspark_irls_variant bit; the decision-policy version
//      (sched_v7/sched_policy_version.h) is 8 / 9 with every policy switch off, each switch has its own bit, and every
//      setting of the switches (and of the wide-copy threshold 8..64) gives its own version; this build's version has
//      exactly the bits of the switches it was compiled with.
//
// Build: make build/test_startup_digest_host (no CUDA toolkit required).
#include "startup_digest.h"
#include "remote_kv_cache.h"
#include "kimi_nvme_cache.h"
#include "../sched_v7/sched_policy_version.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <utility>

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

// Production default build: 6 ranks, 93 layers, sharded 2M KV pool, prefill v7, DSpark with confidence head, SAM on,
// T = 0, seed 42, C <= 16, NVMe cache on, MXFP8 + Z2B weights (no --turbo, no v7 repack). Field values as the engine
// computes them in agree_startup_digest / fill_digest_extension.
StartupDigest default_build_digest() {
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
    d.dspark_dinkelbach = 0u;
    d.sam_enabled = 1u;
    d.sam_bypass = 1u;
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

kimi::StartupDigestCacheKey default_cache_key() {
    kimi::StartupDigestCacheKey k{};
    k.kv_pool_tokens = 2097152u;
    k.spec_budget_B = 6u;
    k.spec_depth_D = 5u;
    k.max_decode_m = 16u;
    k.kda_slab_slots = 22u;
    return k;
}

// The legacy (KIMIV817) wire words 2..33 of the default build above and its KIMIV807 fingerprint input, both computed
// with the pre-extension StartupDigest and canonicalisation code.
constexpr uint32_t kLegacyWireWords[34] = {
    0x56383137u, 0x4b494d49u, 0x00000006u, 0x0000005du, 0x00000001u, 0x00000007u,
    0x00001000u, 0x0000000cu, 0x00000004u, 0x00000007u, 0x00000001u, 0x3ee66666u,
    0x00000000u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000000u, 0x0000002au,
    0x00000000u, 0xde3f04e1u, 0x013e7005u, 0x00000010u, 0x0b008001u, 0x00200000u,
    0x4010872eu, 0xbffffbffu, 0x00001000u, 0x00000016u, 0xfc202011u, 0x3eb33333u,
    0x3f4ccccdu, 0x00000001u, 0x00000040u, 0x04004008u,
};
constexpr uint32_t kDefaultFingerprintWords[34] = {
    0x56383037u, 0x4b494d49u, 0x00000006u, 0x0000005du, 0x00000001u, 0x00000001u,
    0x00001000u, 0x00000006u, 0x00000004u, 0x00000005u, 0x00000001u, 0x3ee66666u,
    0x00000000u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000000u, 0x0000002au,
    0x00000000u, 0x123f04e1u, 0x00007001u, 0x00000010u, 0x0b000001u, 0x00200000u,
    0x4010872eu, 0xbffffbffu, 0x00001000u, 0x00000016u, 0x00000001u, 0x3eb33333u,
    0x3f800000u, 0x00000001u, 0x00000040u, 0x04001006u,
};
constexpr uint32_t kDefaultFingerprintCrc = 0x06a76a15u;  // crc32c(fingerprint input, 136 B, 0x517CC1B7)
// crc32c of all 232 wire bytes of the default build above, as the layout before the estimator variants gave them.
constexpr uint32_t kDefaultWireCrc = 0xae73e02fu;

uint32_t fingerprint_crc(const StartupDigest& d) {
    const StartupDigest fp = kimi::startup_digest_fingerprint_input(d, default_cache_key());
    return nvme_cache_crc32c(&fp, kimi::kStartupDigestFingerprintBytes, 0x517CC1B7u);
}

bool same_fingerprint_input(const StartupDigest& a, const StartupDigest& b) {
    const StartupDigest fa = kimi::startup_digest_fingerprint_input(a, default_cache_key());
    const StartupDigest fb = kimi::startup_digest_fingerprint_input(b, default_cache_key());
    return std::memcmp(&fa, &fb, sizeof(StartupDigest)) == 0;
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
                            "spec_beam_passes", "dspark_nvfp4",     "dspark_dinkelbach",     "sam_enabled",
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
    CHECK(kimi::KIMI_V8_DIGEST_MAGIC == 0x4B494D4956383138ull, "wire magic is not KIMIV818");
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

void test_pass_band_encoding() {
    std::printf("[TEST] spec_beam_passes: every legal pass count / pass-2 band is distinct\n");
    CHECK(kimi::startup_digest_spec_passes(1u, 0u, 1000u) == 1u, "one-pass default changed its value");
    const uint32_t zero_band = kimi::startup_digest_spec_passes(2u, 0u, 0u);
    const uint32_t full_band = kimi::startup_digest_spec_passes(2u, 0u, 1000u);
    CHECK(zero_band != full_band, "bands [0,0] and [0,1000] encode to the same value 0x%08x", zero_band);
    StartupDigest a = default_build_digest(), b = default_build_digest();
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
    StartupDigest a = default_build_digest(), b = default_build_digest();
    a.horizon_step_ms_bits = fbits(60.0f);
    a.horizon_row_ms_bits = fbits(8.72f);
    b.horizon_step_ms_bits = fbits(69.5f);
    b.horizon_row_ms_bits = fbits(2.12f);
    CHECK(std::memcmp(&a, &b, sizeof(a)) != 0, "the two cost models have the same digest");
    StartupDigest c = default_build_digest();
    c.horizon_turbo_row_ms_bits = fbits(std::nextafter(4.05f, 5.0f));
    CHECK(std::memcmp(&c, &a, sizeof(a)) != 0 && c.horizon_turbo_row_ms_bits != fbits(4.05f),
          "a one-ulp --turbo row cost change is not visible");
}

void test_dspark_prior() {
    std::printf("[TEST] DSpark warm prior: slope, each intercept, refit interval, counts and curvature are compared\n");
    const StartupDigest base = default_build_digest();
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
    std::printf("[TEST] NVMe fingerprint input of the default build is pinned\n");
    const StartupDigest d = default_build_digest();
    uint32_t wire[34];
    std::memcpy(wire, &d, sizeof(wire));
    for (uint32_t i = 2u; i < 34u; i++) {
        CHECK(wire[i] == kLegacyWireWords[i], "default wire word %u = 0x%08x, was 0x%08x", i, wire[i],
              kLegacyWireWords[i]);
    }
    const StartupDigest fp = kimi::startup_digest_fingerprint_input(d, default_cache_key());
    uint32_t words[34];
    std::memcpy(words, &fp, sizeof(words));
    for (uint32_t i = 0u; i < 34u; i++) {
        CHECK(words[i] == kDefaultFingerprintWords[i], "fingerprint word %u = 0x%08x, pinned 0x%08x", i, words[i],
              kDefaultFingerprintWords[i]);
    }
    const auto* tail = reinterpret_cast<const unsigned char*>(&fp) + kimi::kStartupDigestFingerprintBytes;
    bool zero = true;
    for (size_t i = 0u; i < sizeof(fp) - kimi::kStartupDigestFingerprintBytes; i++) zero = zero && tail[i] == 0u;
    CHECK(zero, "startup-only fields survive in the fingerprint copy");
    CHECK(fingerprint_crc(d) == kDefaultFingerprintCrc, "default fingerprint crc 0x%08x, pinned 0x%08x",
          fingerprint_crc(d), kDefaultFingerprintCrc);
}

void test_fingerprint_invariance() {
    std::printf("[TEST] NVMe fingerprint ignores decode-only and startup-only settings\n");
    const StartupDigest base = default_build_digest();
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
        {"scheduler policy 2", [](StartupDigest& d) { d.sched_policy_version = 2u; }},
        {"logical context 1M", [](StartupDigest& d) {
             d.max_context_tokens = 1048576u;
             d.max_seq_pages = 4096u;
         }},
        {"enable_dspark off", [](StartupDigest& d) { d.config_flags &= ~kimi::kStartupConfigEnableDspark; }},
        {"remote KV cache off", [](StartupDigest& d) { d.config_flags &= ~kimi::kStartupConfigRemoteKvCache; }},
        {"remote KV cache check", [](StartupDigest& d) {
             d.config_flags |= kimi::kStartupConfigRemoteKvCache | kimi::kStartupConfigRemoteKvCacheCheck;
         }},
        {"remote KV cache check, positive control", [](StartupDigest& d) {
             d.config_flags |= kimi::kStartupConfigRemoteKvCache | kimi::kStartupConfigRemoteKvCacheCheck |
                               kimi::kStartupConfigRemoteKvCacheCorrupt;
         }},
        {"layer 7 unfactored", [](StartupDigest& d) {
             d.moe_wht_in_layers[0] &= ~(1u << 7u);
             d.moe_wht_out_layers[0] &= ~(1u << 7u);
         }},
    };
    for (const Variant& v : variants) {
        StartupDigest d = base;
        v.apply(d);
        CHECK(std::memcmp(&d, &base, sizeof(d)) != 0, "%s: variant does not change the startup digest", v.name);
        CHECK(same_fingerprint_input(d, base) && fingerprint_crc(d) == kDefaultFingerprintCrc,
              "%s: variant changes the NVMe fingerprint", v.name);
    }
    StartupDigest lone = base;
    lone.config_flags |= kimi::kStartupConfigLoneDecoder;
    CHECK(!same_fingerprint_input(lone, base), "static MLA softmax change must separate cached state");
    // Arithmetic that changes stored prefill state still separates fingerprints.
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

// Two builds that differ only in one setting refuse to start together, the report names exactly the differing
// fields, and the NVMe fingerprint is the same (both settings are decode-only).
void expect_startup_only_diff(const char* what, const StartupDigest& other, const char* const* fields, uint32_t n_fields) {
    const StartupDigest def = default_build_digest();
    CHECK(std::memcmp(&other, &def, sizeof(def)) != 0, "%s: same digest as the default build", what);
    uint32_t n = 0u;
    const std::string out = capture_diff(other, def, n);
    CHECK(n == n_fields, "%s: %u differing fields reported, want %u:\n%s", what, n, n_fields, out.c_str());
    for (uint32_t i = 0u; i < n_fields; i++) {
        CHECK(out.find(std::string("[t]  ") + fields[i] + ":") != std::string::npos, "%s: field %s not named:\n%s",
              what, fields[i], out.c_str());
    }
    CHECK(same_fingerprint_input(other, def) && fingerprint_crc(other) == kDefaultFingerprintCrc,
          "%s: changes the NVMe fingerprint", what);
}

void test_default_vs_variant_builds() {
    std::printf("[TEST] Horizon 84.6 / 5.39 and remote-KV-cache-off builds against the default build\n");
    const StartupDigest def = default_build_digest();
    CHECK(def.horizon_step_ms_bits == 0x42bd3333u && def.horizon_row_ms_bits == 0x40e00000u,
          "default horizon bits 0x%08x 0x%08x", def.horizon_step_ms_bits, def.horizon_row_ms_bits);
    CHECK(((def.config_flags & kimi::kStartupConfigRemoteKvCache) != 0u) == kimi::rkv::kEnabled,
          "default digest's remote-KV cache bit does not match remote_kv_cache.h");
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

// Short-prompt prior record of a KIMI_IRLS_SHORT_PRIOR=1 build with the default short values (kimi_dspark_tree.h).
kimi::StartupDigestShortPrior default_short_prior() {
    kimi::StartupDigestShortPrior r{};
    r.magic = kimi::KIMI_SHORT_PRIOR_DIGEST_MAGIC;
    r.short_prompt_tokens = 2048u;
    r.slope_bits = fbits(0.67f);
    const float b[5] = {-1.30f, -1.20f, -1.18f, -0.95f, -1.71f};
    for (uint32_t k = 0u; k < 5u; k++) r.intercept_bits[k] = fbits(b[k]);
    return r;
}

void test_irls_variants() {
    std::printf("[TEST] Estimator variants: early first refit and short-prompt prior\n");
    const StartupDigest def = default_build_digest();
    CHECK(def.dspark_irls_variant == 0u && kimi::startup_digest_irls_variant(0u, 0u) == 0u,
          "a build without the variants must keep the reserved word 0");
    CHECK(offsetof(StartupDigest, dspark_irls_variant) == 228u, "the variant word moved from the reserved slot");
    CHECK(nvme_cache_crc32c(&def, sizeof(def), 0x517CC1B7u) == kDefaultWireCrc,
          "default build wire bytes changed: crc 0x%08x, pinned 0x%08x",
          nvme_cache_crc32c(&def, sizeof(def), 0x517CC1B7u), kDefaultWireCrc);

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
    v[0].slope_bits = fbits(std::nextafter(0.67f, 1.0f));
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

void test_mismatch_report() {
    std::printf("[TEST] Mismatch report names the differing fields\n");
    const StartupDigest base = default_build_digest();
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
    CHECK(out.find("[t]  magic: local=0x4b494d4956383137 r0=0x4b494d4956383138") != std::string::npos,
          "magic not named:\n%s", out.c_str());
}

}  // namespace

static void test_switch_bits() {
    // config_flags: every switch (and the force-redo period field) owns its bits.
    const std::pair<const char*, uint32_t> config_bits[] = {
        {"enable_dspark", kimi::kStartupConfigEnableDspark},
        {"KIMI_REMOTE_KV_CACHE", kimi::kStartupConfigRemoteKvCache},
        {"KIMI_REMOTE_KV_CACHE_CHECK", kimi::kStartupConfigRemoteKvCacheCheck},
        {"KIMI_REMOTE_KV_CACHE_CHECK=2", kimi::kStartupConfigRemoteKvCacheCorrupt},
        {"KIMI_PREFILL_ONE_PASS_FORCE_REDO", kimi::kStartupConfigOnePassForceRedo},
        {"KIMI_PREFILL_ONE_PASS_FORCE_REDO period", 0xFFFFu << kimi::kStartupConfigOnePassForceRedoShift},
        {"KIMI_LONE_DECODER_FAST_PATH", kimi::kStartupConfigLoneDecoder},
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
    CHECK(kimi::startup_digest_irls_variant(0u, 0u) == 0u, "dspark_irls_variant of a default build is not 0");

    // Decision-policy version: 8 / 9 with every policy switch off.
    CHECK(SCHED_V7_POLICY_VERSION_OF(1, 16, 0, 0, 0, 0, 0) == 8u, "all-off policy version with the wide-copy gate");
    CHECK(SCHED_V7_POLICY_VERSION_OF(0, 16, 0, 0, 0, 0, 0) == 9u, "all-off policy version without the wide-copy gate");
    // One bit per switch, above bit 7, none shared.
    const uint32_t single[6] = {
        SCHED_V7_POLICY_VERSION_WITH_DEEP(1, 16, 1, 0, 0, 0, 0, 0) - 8u, SCHED_V7_POLICY_VERSION_WITH_DEEP(1, 16, 0, 1, 0, 0, 0, 0) - 8u,
        SCHED_V7_POLICY_VERSION_WITH_DEEP(1, 16, 0, 0, 1, 0, 0, 0) - 8u, SCHED_V7_POLICY_VERSION_WITH_DEEP(1, 16, 0, 0, 0, 1, 0, 0) - 8u,
        SCHED_V7_POLICY_VERSION_WITH_DEEP(1, 16, 0, 0, 0, 0, 1, 0) - 8u, SCHED_V7_POLICY_VERSION_WITH_DEEP(1, 16, 0, 0, 0, 0, 0, 1) - 8u};
    CHECK(single[5] == (1u << 13), "deep-chain policy version uses bit 13");
    uint32_t policy_used = 0u;
    for (uint32_t i = 0u; i < 6u; i++) {
        CHECK(single[i] >= 256u && (single[i] & (single[i] - 1u)) == 0u && (policy_used & single[i]) == 0u,
              "policy switch %u adds 0x%x (not a bit of its own above bit 7)", i, single[i]);
        policy_used |= single[i];
    }
    // Every setting gives its own version.
    std::set<uint32_t> versions;
    uint32_t settings = 0u;
    for (uint32_t gate = 0u; gate < 2u; gate++) {
        for (uint32_t mm = 8u; mm <= 64u; mm++) {
            for (uint32_t bits = 0u; bits < 64u; bits++) {
                versions.insert(SCHED_V7_POLICY_VERSION_WITH_DEEP(gate, mm, bits & 1u, bits & 2u, bits & 4u, bits & 8u,
                                                           bits & 16u, bits & 32u));
                settings++;
            }
        }
    }
    CHECK(versions.size() == settings, "%zu policy versions for %u switch settings", versions.size(), settings);
    // This build's value is the composition of the switches it was compiled with.
    const uint32_t v = SCHED_V7_DECISION_POLICY_VERSION;
    const uint32_t expect = ((KIMI_WIDE_COPY_GATE) ? 8u : 9u) + ((KIMI_BATCH_SAM_SKELETON_FLOOR) ? single[0] : 0u) +
                            ((KIMI_BATCH_DRAFT_TRIM) ? single[1] : 0u) + ((KIMI_HORIZON_CONF_FLOOR) ? single[2] : 0u) +
                            ((KIMI_DSPARK_CTX_WITH_TIP) ? single[3] : 0u) +
                            ((KIMI_LONE_DECODER_FAST_PATH) ? single[4] : 0u) +
                            ((KIMI_TREE_DEEP_CHAIN) ? single[5] : 0u) +
                            ((KIMI_WIDE_COPY_MIN_MATCH) == 16 ? 0u : (uint32_t(KIMI_WIDE_COPY_MIN_MATCH) << 16));
    CHECK(v == expect, "this build's decision-policy version %u, expected %u", v, expect);
    std::printf("  decision-policy version of this build: %u (0x%x)\n", v, v);
}

int main() {
    test_layout();
    test_pass_band_encoding();
    test_horizon_collision();
    test_dspark_prior();
    test_fingerprint_pinned();
    test_fingerprint_invariance();
    test_cache_pool_tokens_transport_only();
    test_default_vs_variant_builds();
    test_irls_variants();
    test_mismatch_report();
    test_switch_bits();
    if (g_fail) {
        std::printf("test_startup_digest_host: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_startup_digest_host: all checks passed\n");
    return 0;
}
