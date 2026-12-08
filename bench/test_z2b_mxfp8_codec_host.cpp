// bench/test_z2b_mxfp8_codec_host.cpp — Z2B-MXFP8 v2 CPU codec test (no GPU).
//
// For synthetic Gaussian, heavy-tailed and adversarial L1 MXFP8 tensors:
//   1. encode, validate, scalar reference decode: weights and scales byte-exact,
//   2. lane-exact warp emulation of every device walk with the shared lane decoder:
//        - WK = 4 slice walk (both half-groups, padding skip at mid) and KS = 8 half-group walks,
//        - SMEM ring escape reader (8 resident windows + 2 in flight, one advance per batch,
//          poisoned SMEM) and the register reader (two words per lane, mod-64 gather),
//   3. corrupt blobs are rejected: header fields, offsets, truncation, ESC stream underrun /
//      overrun against plane1, shifted group offsets, lying max_*_words / n_esc, DELTA4 row_base
//      + delta > 254 (250 + 6 uint8 wrap); scale edge cases (255 -> RAW8, base 248 + 6 = 254 ok),
//   4. compressed size: bpw including scales and all metadata, ESC rate, register-path coverage,
//   5. the two-phase boot encoder (z2b_measure + z2b_encode_meta + z2b_encode_groups in reversed
//      chunks, into a 0xA5-poisoned buffer) reproduces z2b_encode byte for byte.
//
// Usage: test_z2b_mxfp8_codec_host [--full]
#include "kimi_z2b_mxfp8.h"
#include "z2b_mxfp8_synth.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using namespace kimi_z2b;

namespace {

constexpr uint32_t NO_SKIP = 0xFFFFFFFFu;

unsigned host_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return n ? n : 8u;
}

// Z2bEsc<false> in src/kernels_z2b_mxfp8.cu, 32 lanes emulated.
struct EmuRing {
    uint32_t sm[Z2B_RING_WORDS];
    uint32_t pf0[32], pf1[32];
    const uint32_t* g = nullptr;
    uint32_t n = 0, win = 0;

    uint32_t fetch(uint32_t w, uint32_t lane) const {
        const uint32_t i = w * Z2B_WIN_WORDS + lane;
        return i < n ? g[i] : 0u;
    }
    void begin(const uint32_t* words, uint32_t b0, uint32_t b1) {
        for (auto& v : sm) v = 0xDEADBEEFu;  // uninitialized SMEM must never matter
        g = words + b0;
        n = b1 - b0;
        win = 0u;
        for (uint32_t lane = 0; lane < 32u; lane++) {
            for (uint32_t w = 0; w < Z2B_RING_WINDOWS; w++) sm[w * Z2B_WIN_WORDS + lane] = fetch(w, lane);
            pf0[lane] = fetch(Z2B_RING_WINDOWS, lane);
            pf1[lane] = fetch(Z2B_RING_WINDOWS + 1u, lane);
        }
    }
    void bits64(uint32_t pos, uint32_t& lo, uint32_t& hi) const { z2b_ring_bits64(sm, pos, lo, hi); }
    void advance(uint32_t cur) {
        while (cur / Z2B_WIN_BITS > win) {
            for (uint32_t lane = 0; lane < 32u; lane++) {
                sm[(win & (Z2B_RING_WINDOWS - 1u)) * Z2B_WIN_WORDS + lane] = pf0[lane];
                pf0[lane] = pf1[lane];
                pf1[lane] = fetch(win + Z2B_RING_WINDOWS + 2u, lane);
            }
            win++;
        }
    }
};

// Z2bEsc<true>: r0 / r1 of lane l = range words l / 32 + l (0 beyond the range).
struct EmuReg {
    uint32_t W[Z2B_REG_WORDS];
    void begin(const uint32_t* words, uint32_t b0, uint32_t b1) {
        const uint32_t n = b1 - b0;
        for (uint32_t k = 0; k < Z2B_REG_WORDS; k++) W[k] = k < n ? words[b0 + k] : 0u;
    }
    void bits64(uint32_t pos, uint32_t& lo, uint32_t& hi) const { z2b_reg_bits64(W, pos, lo, hi); }
    void advance(uint32_t) {}
};

// One warp walk (Z2bWalk::run / decode-to-L1) over panels [pa, pb) of row tile r8, escape words
// [b[g0], b[g1]), jumping to half-group g0 + 1 at panel pskip. Compares with the raw L1 bytes.
template <class Esc>
bool emu_walk(const Z2bView& v, const uint8_t* w_ref, uint32_t r8, uint32_t pa, uint32_t pb, uint32_t pskip,
              uint32_t g0, uint32_t g1, const char* tag) {
    if (pa >= pb) return true;
    const uint32_t P = v.K >> 6;
    const uint32_t b0 = v.b[g0], b1 = v.b[g1];
    const uint32_t skip_bits = (pskip != NO_SKIP) ? 32u * (v.b[g0 + 1u] - b0) : 0u;
    Esc es;
    es.begin(v.esc, b0, b1);
    uint32_t cur = 0u;
    for (uint32_t p = pa; p < pb; p += Z2B_BATCH) {
        uint32_t pos[Z2B_BATCH][32];
        for (uint32_t u = 0; u < Z2B_BATCH; u++) {  // per-panel warp prefix sums (5 ballots on device)
            uint32_t tot = 0, pre[32];
            for (uint32_t l = 0; l < 32u; l++) {
                const uint32_t c = (p + u < pb) ? v.panels[(size_t(r8) * P + p + u) * Z2B_PANEL_WORDS + Z2B_P1_WORD + l] : 0u;
                pre[l] = tot;
                tot += z2b_esc_count(c);
            }
            if (p + u == pskip) cur = skip_bits;
            for (uint32_t l = 0; l < 32u; l++) pos[u][l] = cur + 4u * pre[l];
            cur += 4u * tot;
        }
        for (uint32_t u = 0; u < Z2B_BATCH && p + u < pb; u++) {
            const uint32_t* rec = v.panels + (size_t(r8) * P + p + u) * Z2B_PANEL_WORDS;
            for (uint32_t l = 0; l < 32u; l++) {
                uint32_t lo, hi;
                es.bits64(pos[u][l], lo, hi);
                const Z2bWords4 w = z2b_lane_decode(rec[2u * l], rec[2u * l + 1u], rec[Z2B_P1_WORD + l], lo, hi, v.t0);
                const uint32_t words[4] = {w.x, w.y, w.z, w.w};
                if (std::memcmp(words, w_ref + ((size_t(r8) * P + p + u) * 32u + l) * 16u, 16u) != 0) {
                    std::printf("  [FAIL] %s emulation mismatch r8=%u p=%u lane=%u\n", tag, r8, p + u, l);
                    return false;
                }
            }
        }
        es.advance(cur);
    }
    return true;
}

struct EmuCount {
    uint64_t ring = 0, reg = 0;  // emulated walks per reader
};

// Every device walk of row tile r8: WK = 4 slices (ring; register when <= 64 words) and KS = 8 /
// decode-to-L1 half-groups (ring; register when <= 64 words).
bool emulate_row_tile(const Z2bView& v, const uint8_t* w_ref, uint32_t r8, EmuCount& n) {
    const uint32_t P = v.K >> 6;
    bool ok = true;
    for (uint32_t s = 0; ok && s < Z2B_WK; s++) {
        uint32_t s0, s1;
        z2b_slice_panels(P, s, s0, s1);
        const uint32_t g = r8 * Z2B_GPR + 2u * s, mid = z2b_half_mid(s0, s1);
        ok = ok && emu_walk<EmuRing>(v, w_ref, r8, s0, s1, mid, g, g + 2u, "WK4/ring");
        n.ring++;
        if (v.b[g + 2u] - v.b[g] <= Z2B_REG_WORDS) {
            ok = ok && emu_walk<EmuReg>(v, w_ref, r8, s0, s1, mid, g, g + 2u, "WK4/reg");
            n.reg++;
        }
        for (uint32_t h = 0; h < 2u; h++) {
            const uint32_t pa = h ? mid : s0, pb = h ? s1 : mid;
            ok = ok && emu_walk<EmuRing>(v, w_ref, r8, pa, pb, NO_SKIP, g + h, g + h + 1u, "KS8/ring");
            n.ring++;
            if (v.b[g + h + 1u] - v.b[g + h] <= Z2B_REG_WORDS) {
                ok = ok && emu_walk<EmuReg>(v, w_ref, r8, pa, pb, NO_SKIP, g + h, g + h + 1u, "KS8/reg");
                n.reg++;
            }
        }
    }
    return ok;
}

bool emulate_tensor(const std::vector<uint8_t>& blob, const std::vector<uint8_t>& w, EmuCount& total) {
    Z2bHeader h;
    std::memcpy(&h, blob.data(), sizeof(h));
    const Z2bView v = z2b_view_from_blob(blob.data(), h);
    const uint32_t R8 = h.N >> 3;
    const unsigned nt = host_threads();
    std::vector<int> ok(nt, 1);
    std::vector<EmuCount> cnt(nt);
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; t++) {
        pool.emplace_back([&, t]() {
            for (uint32_t r8 = t; r8 < R8 && ok[t]; r8 += nt) ok[t] = emulate_row_tile(v, w.data(), r8, cnt[t]);
        });
    }
    for (auto& th : pool) th.join();
    for (unsigned t = 0; t < nt; t++) {
        total.ring += cnt[t].ring;
        total.reg += cnt[t].reg;
        if (!ok[t]) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Corrupt-blob validator tests
// ---------------------------------------------------------------------------
uint32_t* words_at(std::vector<uint8_t>& b, size_t off) { return reinterpret_cast<uint32_t*>(b.data() + off); }

// First half-group with panels (and, if need_esc, with at least one stored escape word).
uint32_t find_group(const std::vector<uint8_t>& blob, const Z2bLayout& L, uint32_t P, bool need_esc) {
    const uint32_t* b = reinterpret_cast<const uint32_t*>(blob.data() + L.off_b);
    for (uint32_t g = 0; g < L.ngroups; g++) {
        uint32_t p0, p1;
        z2b_group_panels(P, g % Z2B_GPR, p0, p1);
        if (p0 < p1 && (!need_esc || b[g + 1u] > b[g])) return g;
    }
    return NO_SKIP;
}

bool corrupt_rejected(const std::vector<uint8_t>& blob) {
    Z2bHeader h;
    std::memcpy(&h, blob.data(), sizeof(h));
    const Z2bLayout L = z2b_layout(h);
    const uint32_t P = h.K >> 6;
    bool ok = z2b_validate_blob(blob.data(), blob.size());
    if (!ok) std::printf("  [FAIL] valid blob rejected\n");
    auto expect = [&](bool accept, const char* what, auto mutate) {
        std::vector<uint8_t> b = blob;
        if (!mutate(b)) return;  // case not applicable to this tensor
        if (z2b_validate_blob(b.data(), b.size()) != accept) {
            std::printf("  [FAIL] corrupt-blob case '%s' %s\n", what, accept ? "rejected" : "accepted");
            ok = false;
        }
    };
    auto hdr = [](std::vector<uint8_t>& b) { return reinterpret_cast<Z2bHeader*>(b.data()); };
    expect(false, "magic", [](std::vector<uint8_t>& b) { b[0] ^= 1u; return true; });
    expect(false, "t0 ESC byte", [&](std::vector<uint8_t>& b) { hdr(b)->t0 |= 1u << 24; return true; });
    expect(false, "t0 exponent > 15", [&](std::vector<uint8_t>& b) { hdr(b)->t0 |= 0x10u << 8; return true; });
    expect(false, "reserved != 0", [&](std::vector<uint8_t>& b) { hdr(b)->reserved[5] = 1u; return true; });
    expect(false, "n_esc lie", [&](std::vector<uint8_t>& b) { hdr(b)->n_esc += 1u; return true; });
    expect(false, "max_half_words lie", [&](std::vector<uint8_t>& b) { hdr(b)->max_half_words -= 1u; return true; });
    expect(false, "max_slice_words lie", [&](std::vector<uint8_t>& b) { hdr(b)->max_slice_words += 1u; return true; });
    expect(false, "b[last] != esc_words", [&](std::vector<uint8_t>& b) { words_at(b, L.off_b)[L.ngroups] ^= 1u; return true; });
    expect(false, "b[0] != 0", [&](std::vector<uint8_t>& b) { words_at(b, L.off_b)[0] = 1u; return true; });
    expect(false, "b not monotone", [&](std::vector<uint8_t>& b) {
        uint32_t* bo = words_at(b, L.off_b);
        bo[1] = bo[L.ngroups] + 1u;
        return true;
    });
    expect(false, "truncated", [](std::vector<uint8_t>& b) { b.resize(b.size() - 256u); return true; });
    // Group offsets shifted by one word (monotone, right total): one group short, its neighbour long.
    expect(false, "b[g] shifted", [&](std::vector<uint8_t>& b) {
        uint32_t* bo = words_at(b, L.off_b);
        for (uint32_t g = 1; g < L.ngroups; g++) {
            if (bo[g] < bo[g + 1u]) { bo[g] += 1u; return true; }
        }
        return false;
    });
    // ESC stream underrun: plane1 claims 16 more escapes (64 bits) than the group stores.
    expect(false, "ESC stream underrun", [&](std::vector<uint8_t>& b) {
        const uint32_t g = find_group(blob, L, P, false);
        if (g == NO_SKIP) return false;
        uint32_t p0, p1;
        z2b_group_panels(P, g % Z2B_GPR, p0, p1);
        uint32_t* c = words_at(b, L.off_panels) + (size_t(g / Z2B_GPR) * P + p0) * Z2B_PANEL_WORDS + Z2B_P1_WORD;
        for (uint32_t l = 0; l < 32u; l++) {
            if (z2b_esc_count(c[l]) == 0u) { c[l] = 0xFFFFFFFFu; return true; }
        }
        return false;
    });
    // ESC stream overrun: plane1 of a whole panel claims no escapes, the group still stores them.
    expect(false, "ESC stream overrun", [&](std::vector<uint8_t>& b) {
        const uint32_t g = find_group(blob, L, P, true);
        if (g == NO_SKIP) return false;
        uint32_t p0, p1;
        z2b_group_panels(P, g % Z2B_GPR, p0, p1);
        uint32_t* c = words_at(b, L.off_panels) + (size_t(g / Z2B_GPR) * P) * Z2B_PANEL_WORDS + Z2B_P1_WORD;
        uint32_t removed = 0;
        for (uint32_t p = p0; p < p1; p++) {
            for (uint32_t l = 0; l < 32u; l++) {
                removed += z2b_esc_count(c[p * Z2B_PANEL_WORDS + l]);
                c[p * Z2B_PANEL_WORDS + l] = 0u;
            }
        }
        return removed > 0u;
    });
    // DELTA4 scales: row_base + delta must stay <= 254 (no uint8 wrap, no NaN).
    if (h.scale_mode == Z2B_SCALE_DELTA4) {
        auto set_row0 = [&](std::vector<uint8_t>& b, uint32_t base, uint32_t d) {
            b[L.off_rbase] = uint8_t(base);
            for (uint32_t p = 0; p < P; p++) b[L.off_scale + p] = 0u;
            b[L.off_scale] = uint8_t(d);
            return true;
        };
        expect(false, "DELTA4 base 250 + 6 (uint8 wrap)", [&](std::vector<uint8_t>& b) { return set_row0(b, 250u, 6u); });
        expect(false, "DELTA4 base 249 + 6 = 255 (NaN)", [&](std::vector<uint8_t>& b) { return set_row0(b, 249u, 6u << 4); });
        expect(false, "DELTA4 base 255 + 0", [&](std::vector<uint8_t>& b) { return set_row0(b, 255u, 0u); });
        expect(true, "DELTA4 base 248 + 6 = 254", [&](std::vector<uint8_t>& b) { return set_row0(b, 248u, 6u); });
    }
    return ok;
}

// Scale edge cases: 255 present -> RAW8 fallback; rows at 240..254 -> DELTA4; both byte-exact.
bool scale_edges() {
    const uint32_t N = 64, K = 256, KB = K / 32u;
    std::vector<uint8_t> w, s;
    z2b_synth::make_l1_mxfp8(N, K, 4242u, 0, w, s);
    bool ok = true;
    for (int mode = 0; mode < 2; mode++) {
        for (uint32_t n = 0; n < N; n++) {
            for (uint32_t k = 0; k < KB; k++) s[size_t(n) * KB + k] = uint8_t(240u + (n + k) % 15u);  // <= 254
        }
        if (mode == 1) s[5] = 255u;
        std::vector<uint8_t> blob, wd(w.size()), sd(s.size());
        Z2bStats st;
        const bool enc = z2b_encode(w.data(), s.data(), N, K, 1u, blob, &st);
        const bool dec = enc && z2b_decode_host(blob.data(), blob.size(), wd.data(), sd.data(), 1u);
        const bool want4 = (mode == 0);
        if (!dec || wd != w || sd != s || st.scale4 != want4) {
            std::printf("  [FAIL] scale edge case %s\n", mode ? "255 -> RAW8" : "240..254 -> DELTA4");
            ok = false;
        }
    }
    std::printf("  scale edges (240..254 -> DELTA4, 255 -> RAW8): %s\n", ok ? "OK" : "FAIL");
    return ok;
}

// The engine boot path writes blobs in place through the planned API; it must match z2b_encode exactly.
bool planned_matches(const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, uint32_t N, uint32_t K,
                     const std::vector<uint8_t>& blob) {
    Z2bEncodePlan plan;
    if (!z2b_measure(w.data(), s.data(), N, K, 1u, plan) || plan.layout.total != blob.size()) return false;
    std::vector<uint8_t> dst(plan.layout.total, 0xA5u);
    const uint32_t ng = plan.layout.ngroups, chunk = std::max(1u, ng / 7u);
    for (uint32_t g1 = ng; g1 > 0u;) {  // reversed chunks: no ordering dependence between ranges
        const uint32_t g0 = g1 > chunk ? g1 - chunk : 0u;
        z2b_encode_groups(plan, w.data(), dst.data(), g0, g1);
        g1 = g0;
    }
    z2b_encode_meta(plan, s.data(), dst.data());
    return dst == blob;
}

struct Shape {
    const char* name;
    uint32_t N, K;
};

// heavy: 0 Gaussian, 1 heavy-tailed, 2 uniform random bytes + wide random scales (adversarial).
bool run_case(const Shape& sh, int heavy, double& raw_acc, double& z_acc) {
    std::vector<uint8_t> w, s;
    if (heavy == 2) z2b_synth::make_l1_random(sh.N, sh.K, 99u + sh.N + sh.K, 100u, 140u, w, s);
    else z2b_synth::make_l1_mxfp8(sh.N, sh.K, 1234u + sh.N + sh.K, heavy, w, s);
    std::vector<uint8_t> blob;
    Z2bStats st;
    if (!z2b_encode(w.data(), s.data(), sh.N, sh.K, host_threads(), blob, &st)) {
        std::printf("  [FAIL] %s: encode\n", sh.name);
        return false;
    }
    std::vector<uint8_t> wd(w.size(), 0xA5u), sd(s.size(), 0xA5u);
    bool ok = z2b_decode_host(blob.data(), blob.size(), wd.data(), sd.data(), host_threads());
    ok = ok && wd == w && sd == s;
    EmuCount ec;
    const bool emu = emulate_tensor(blob, w, ec);
    const bool rej = corrupt_rejected(blob);
    const bool planned = planned_matches(w, s, sh.N, sh.K, blob);
    const double nw = double(sh.N) * sh.K, raw = nw + nw / 32.0;
    raw_acc += raw;
    z_acc += double(blob.size());
    const char* reg = st.max_slice_words <= Z2B_REG_WORDS ? "WK4+KS8" : st.max_half_words <= Z2B_REG_WORDS ? "KS8" : "-";
    std::printf("  %-16s N=%5u K=%5u  %.3f bpw  ratio %.4f  ESC %5.2f%%  E=%u,%u,%u  words half/slice %u/%u  "
                "reg %-7s  scales %s  ref %s  emu %s (%llu ring, %llu reg walks)  corrupt %s  planned %s\n",
                sh.name, sh.N, sh.K, 8.0 * double(blob.size()) / nw, double(blob.size()) / raw,
                100.0 * double(st.esc) / nw, st.exps[0], st.exps[1], st.exps[2], st.max_half_words,
                st.max_slice_words, reg, st.scale4 ? "4-bit" : "8-bit", ok ? "OK" : "FAIL", emu ? "OK" : "FAIL",
                static_cast<unsigned long long>(ec.ring), static_cast<unsigned long long>(ec.reg), rej ? "OK" : "FAIL",
                planned ? "OK" : "FAIL");
    return ok && emu && rej && planned;
}

}  // namespace

int main(int argc, char** argv) {
    const bool full = argc > 1 && std::strcmp(argv[1], "--full") == 0;
    const Shape quick[] = {
        {"kda qkvg", 8192, 7168}, {"o_proj", 7168, 2048}, {"down_proj", 608, 7168}, {"up_proj", 1216, 3584},
        {"tiny K=64", 64, 64},   {"K=128", 256, 128},     {"K=192", 64, 192},      {"K=512", 128, 512},
    };
    const Shape more[] = {
        {"lm_head shard", 27312, 7168}, {"mla q_b", 3072, 1536}, {"dffn down", 7168, 5632}, {"K=1024", 512, 1024},
    };
    bool ok = scale_edges();
    const char* kinds[] = {"Gaussian", "heavy-tailed (3% x4 outliers)", "adversarial uniform-random"};
    for (int heavy = 0; heavy < 3; heavy++) {
        std::printf("=== %s synthetic MXFP8 weights ===\n", kinds[heavy]);
        double raw = 0.0, z = 0.0;
        for (const Shape& sh : quick) ok &= run_case(sh, heavy, raw, z);
        if (full) for (const Shape& sh : more) ok &= run_case(sh, heavy, raw, z);
        std::printf("  aggregate ratio %.4f (%.3f bpw incl. scales + metadata, raw 8.25)\n", z / raw, 8.25 * z / raw);
    }
    std::printf("%s\n", ok ? "[PASS] Z2B-MXFP8 v2 host codec: reference + warp-emulated decode byte-exact, corrupt blobs rejected"
                           : "[FAIL] Z2B-MXFP8 v2 host codec");
    return ok ? 0 : 1;
}
