// z2b_mxfp8_codec.cpp — Z2B-MXFP8 v2 host encoder, validator and scalar reference decoder.
// Format: include/kimi_z2b_mxfp8.h.
#include "kimi_z2b_mxfp8.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

namespace kimi_z2b {

namespace {

// Joins every started worker on scope exit, so a failed thread creation (std::system_error / bad_alloc from
// emplace_back) propagates to the caller instead of destroying joinable threads (std::terminate).
struct JoinAll {
    std::vector<std::thread>& v;
    ~JoinAll() {
        for (auto& t : v) {
            if (t.joinable()) t.join();
        }
    }
};

// Workers must not throw (fn runs outside any try block); a thread-creation failure is rethrown after the
// workers already started have finished.
template <class F>
void parallel_for(size_t n, unsigned threads, F&& fn) {
    const unsigned nt = std::max(1u, std::min<unsigned>(threads ? threads : 1u, unsigned(std::max<size_t>(n, 1u))));
    if (nt == 1u) {
        fn(size_t(0), n);
        return;
    }
    std::vector<std::thread> pool;
    JoinAll join{pool};
    pool.reserve(nt);
    for (unsigned t = 0; t < nt; t++) {
        const size_t b = n * t / nt, e = n * (t + 1u) / nt;
        pool.emplace_back([&fn, b, e]() { fn(b, e); });
    }
}

struct BitWriter {
    uint32_t* words;  // group base (zero-initialized)
    uint64_t pos = 0;
    void put4(uint32_t v) {
        words[pos >> 5] |= v << (pos & 31u);  // 4-bit codes are nibble aligned: never straddle a word
        pos += 4u;
    }
};

struct BitReader {
    const uint32_t* words;
    uint64_t pos = 0;
    uint64_t end = 0;  // bits available in the group
    bool over = false;
    uint32_t get4() {
        if (pos + 4u > end) {
            over = true;
            return 0u;
        }
        const uint32_t v = (words[pos >> 5] >> (pos & 31u)) & 15u;
        pos += 4u;
        return v;
    }
};

inline uint32_t exp_of(uint8_t b) { return (b >> 3) & 15u; }
inline uint32_t nib_of(uint8_t b) { return ((b >> 4) & 8u) | (b & 7u); }

// Exponent -> code (0..2) table of the three most frequent exponents; 3 = ESC (raw 4 bits in the escape stream).
void pick_codes(const uint64_t hist[16], uint8_t code[16], uint32_t exps[3]) {
    uint32_t order[16];
    for (uint32_t i = 0; i < 16u; i++) order[i] = i;
    std::stable_sort(order, order + 16, [&](uint32_t a, uint32_t b) { return hist[a] > hist[b]; });
    std::memset(code, 3, 16);
    for (uint32_t k = 0; k < 3u; k++) {
        exps[k] = order[k];
        code[order[k]] = uint8_t(k);
    }
}

// Bit e set <=> exponent e escapes.
uint32_t esc_bits(const uint8_t code[16]) {
    uint32_t m = 0u;
    for (uint32_t e = 0; e < 16u; e++) m |= uint32_t(code[e] == 3u) << e;
    return m;
}

// Bytes of lane `lane` in panel (r8, p): the raw GEMV fragment W[r8][p][lane>>2][(lane&3)*16..].
inline const uint8_t* lane_bytes(const uint8_t* w, uint32_t P, uint32_t r8, uint32_t p, uint32_t lane) {
    return w + (size_t(r8) * P + p) * 512u + size_t(lane) * 16u;
}

// ESC count of half-group g (row tile g / 8, half-group g % 8) from the source bytes.
uint64_t count_group(const uint8_t* w, uint32_t escm, uint32_t P, uint32_t g) {
    uint32_t p0, p1;
    z2b_group_panels(P, g % Z2B_GPR, p0, p1);
    uint64_t n = 0;
    for (uint32_t p = p0; p < p1; p++) {
        const uint8_t* b = w + (size_t(g / Z2B_GPR) * P + p) * 512u;
        uint32_t c = 0u;
        for (uint32_t j = 0; j < 512u; j++) c += (escm >> exp_of(b[j])) & 1u;
        n += c;
    }
    return n;
}

// Writes the panel records of half-group g and its escape words (zeroed first: they are OR-filled).
void encode_group(const uint8_t* w, const uint8_t code[16], uint32_t P, uint32_t g, uint32_t* panels,
                  uint32_t* escg, uint32_t esc_words) {
    const uint32_t r8 = g / Z2B_GPR;
    uint32_t p0, p1;
    z2b_group_panels(P, g % Z2B_GPR, p0, p1);
    std::memset(escg, 0, size_t(esc_words) * 4u);
    BitWriter we{escg};
    for (uint32_t p = p0; p < p1; p++) {
        uint32_t* rec = panels + (size_t(r8) * P + p) * Z2B_PANEL_WORDS;
        for (uint32_t lane = 0; lane < 32u; lane++) {
            const uint8_t* b = lane_bytes(w, P, r8, p, lane);
            uint32_t x = 0u, y = 0u, c = 0u;
            for (uint32_t m = 0; m < 4u; m++) {
                for (uint32_t i = 0; i < 4u; i++) {
                    const uint8_t v = b[4u * m + i];
                    const uint32_t nib = nib_of(v) << (8u * i + 4u * (m & 1u));
                    if (m < 2u) x |= nib; else y |= nib;
                    c |= uint32_t(code[exp_of(v)]) << z2b_slot(m, i);
                }
            }
            rec[2u * lane] = x;
            rec[2u * lane + 1u] = y;
            rec[Z2B_P1_WORD + lane] = c;
            for (uint32_t j = 0; j < 16u; j++) {  // word-major escape order
                if (code[exp_of(b[j])] == 3u) we.put4(exp_of(b[j]));
            }
        }
    }
}

bool header_ok(const Z2bHeader& h) {
    if (h.magic != Z2B_MAGIC || !z2b_shape_ok(h.N, h.K)) return false;
    if (h.scale_mode != Z2B_SCALE_DELTA4 && h.scale_mode != Z2B_SCALE_RAW8) return false;
    if ((h.t0 & 0xF0F0F0F0u) != 0u || (h.t0 >> 24) != 0u) return false;  // E0..E2 <= 15, ESC byte 0
    for (uint32_t r : h.reserved) {
        if (r != 0u) return false;
    }
    return true;
}

// Escape-stream geometry: every half-group must need exactly its stored words, given the ESC
// codes of its own plane1 words. This bounds every device read (ring windows, register preload,
// gathers at prefix-sum positions) to the half-group's own words for any payload.
bool groups_ok(const uint8_t* blob, const Z2bHeader& h, const Z2bLayout& L) {
    const uint32_t* b = reinterpret_cast<const uint32_t*>(blob + L.off_b);
    const uint32_t* panels = reinterpret_cast<const uint32_t*>(blob + L.off_panels);
    if (b[0] != 0u || b[L.ngroups] != h.esc_words) return false;
    const uint32_t P = h.K >> 6;
    uint64_t n_esc = 0;
    uint32_t max_half = 0, max_slice = 0;
    for (uint32_t g = 0; g < L.ngroups; g++) {
        if (b[g + 1u] < b[g]) return false;
        uint32_t p0, p1;
        z2b_group_panels(P, g % Z2B_GPR, p0, p1);
        uint64_t n = 0;
        for (uint32_t p = p0; p < p1; p++) {
            const uint32_t* c = panels + (size_t(g / Z2B_GPR) * P + p) * Z2B_PANEL_WORDS + Z2B_P1_WORD;
            for (uint32_t lane = 0; lane < 32u; lane++) n += z2b_esc_count(c[lane]);
        }
        const uint32_t words = b[g + 1u] - b[g];
        if ((4u * n + 31u) / 32u != words) return false;  // underrun (too few) or overrun (too many)
        n_esc += n;
        max_half = std::max(max_half, words);
        if (g & 1u) max_slice = std::max(max_slice, b[g + 1u] - b[g - 1u]);
    }
    return n_esc == h.n_esc && max_half == h.max_half_words && max_slice == h.max_slice_words;
}

// DELTA4: row_base + every delta <= 254 (no uint8 wrap, no UE8M0 NaN through the delta path).
bool delta4_ok(const uint8_t* blob, const Z2bHeader& h, const Z2bLayout& L) {
    if (h.scale_mode != Z2B_SCALE_DELTA4) return true;
    const uint32_t P = h.K >> 6;
    const uint8_t* rbase = blob + L.off_rbase;
    const uint8_t* d = blob + L.off_scale;
    for (uint32_t n = 0; n < h.N; n++) {
        uint32_t dmax = 0;
        for (uint32_t p = 0; p < P; p++) {
            const uint32_t v = d[size_t(n) * P + p];
            dmax = std::max(dmax, std::max(v & 15u, v >> 4));
        }
        if (uint32_t(rbase[n]) + dmax > Z2B_SCALE_MAX) return false;
    }
    return true;
}

void encode_scales(const uint8_t* s, uint32_t N, uint32_t K, bool d4, uint8_t* rbase, uint8_t* out) {
    const uint32_t KB = K >> 5, P = K >> 6;
    if (!d4) {
        std::memcpy(out, s, size_t(N) * KB);
        return;
    }
    for (uint32_t n = 0; n < N; n++) {
        const uint8_t* r = s + size_t(n) * KB;
        const uint8_t base = *std::min_element(r, r + KB);
        rbase[n] = base;
        for (uint32_t p = 0; p < P; p++) {
            out[size_t(n) * P + p] = uint8_t((r[2u * p] - base) | ((r[2u * p + 1u] - base) << 4));
        }
    }
}

bool scales_fit_delta4(const uint8_t* s, uint32_t N, uint32_t K) {
    const uint32_t KB = K >> 5;
    for (uint32_t n = 0; n < N; n++) {
        const auto mm = std::minmax_element(s + size_t(n) * KB, s + size_t(n + 1u) * KB);
        if (*mm.second - *mm.first > 15 || *mm.second > int(Z2B_SCALE_MAX)) return false;
    }
    return true;
}

// Exponent histogram of the whole tensor (threaded).
void exponent_hist(const uint8_t* w, size_t total, unsigned nt, uint64_t hist[16]) {
    std::vector<uint64_t> part(size_t(nt) * 16u, 0u);
    parallel_for(nt, nt, [&](size_t b, size_t e) {
        for (size_t t = b; t < e; t++) {
            uint64_t* h = part.data() + t * 16u;
            for (size_t j = total * t / nt; j < total * (t + 1u) / nt; j++) h[exp_of(w[j])]++;
        }
    });
    for (uint32_t e = 0; e < 16u; e++) hist[e] = 0u;
    for (size_t t = 0; t < nt; t++) for (uint32_t e = 0; e < 16u; e++) hist[e] += part[t * 16u + e];
}

}  // namespace

bool z2b_measure(const uint8_t* w_l1, const uint8_t* scales, uint32_t N, uint32_t K, unsigned threads,
                 Z2bEncodePlan& plan) {
    plan = Z2bEncodePlan{};
    if (!w_l1 || !scales || !z2b_shape_ok(N, K)) return false;
    const uint32_t P = K >> 6, ngroups = (N >> 3) * Z2B_GPR;
    const size_t total = size_t(N) * K;
    const unsigned nt = std::max(1u, threads);

    // 1. Exponent histogram -> E0..E2.
    exponent_hist(w_l1, total, nt, plan.hist);
    pick_codes(plan.hist, plan.code, plan.exps);
    const uint32_t escm = esc_bits(plan.code);

    // 2. ESC counts per half-group -> word offsets.
    std::vector<uint64_t> n(ngroups);
    parallel_for(ngroups, nt, [&](size_t b, size_t e) {
        for (size_t g = b; g < e; g++) n[g] = count_group(w_l1, escm, P, uint32_t(g));
    });
    plan.boff.resize(ngroups + 1u);
    uint64_t acc = 0, n_esc = 0;
    uint32_t max_half = 0, max_slice = 0;
    for (uint32_t g = 0; g < ngroups; g++) {
        plan.boff[g] = uint32_t(acc);
        const uint64_t words = (4u * n[g] + 31u) / 32u;
        acc += words;
        n_esc += n[g];
        if (acc > 0xFFFFFFFFull) {
            plan = Z2bEncodePlan{};
            return false;
        }
        max_half = std::max(max_half, uint32_t(words));
        if (g & 1u) max_slice = std::max(max_slice, uint32_t(acc - plan.boff[g - 1u]));
    }
    plan.boff[ngroups] = uint32_t(acc);

    // 3. Header and layout.
    Z2bHeader& h = plan.hdr;
    h.magic = Z2B_MAGIC;
    h.N = N;
    h.K = K;
    h.scale_mode = scales_fit_delta4(scales, N, K) ? Z2B_SCALE_DELTA4 : Z2B_SCALE_RAW8;
    h.t0 = plan.exps[0] | (plan.exps[1] << 8) | (plan.exps[2] << 16);
    h.esc_words = uint32_t(acc);
    h.max_half_words = max_half;
    h.max_slice_words = max_slice;
    h.n_esc = n_esc;
    plan.layout = z2b_layout(h);
    return true;
}

void z2b_encode_meta(const Z2bEncodePlan& plan, const uint8_t* scales, uint8_t* dst) {
    const Z2bHeader& h = plan.hdr;
    const Z2bLayout& L = plan.layout;
    const size_t panels_end = L.off_panels + size_t(h.N >> 3) * (h.K >> 6) * Z2B_PANEL_WORDS * 4u;
    std::memset(dst, 0, L.off_panels);
    std::memcpy(dst, &h, sizeof(h));
    std::memset(dst + panels_end, 0, L.off_esc - panels_end);
    std::memcpy(dst + L.off_b, plan.boff.data(), plan.boff.size() * 4u);
    encode_scales(scales, h.N, h.K, h.scale_mode == Z2B_SCALE_DELTA4, dst + L.off_rbase, dst + L.off_scale);
    const size_t esc_end = L.off_esc + size_t(h.esc_words) * 4u;
    std::memset(dst + esc_end, 0, L.total - esc_end);
}

void z2b_encode_groups(const Z2bEncodePlan& plan, const uint8_t* w_l1, uint8_t* dst, uint32_t g0, uint32_t g1) {
    const Z2bLayout& L = plan.layout;
    uint32_t* panels = reinterpret_cast<uint32_t*>(dst + L.off_panels);
    uint32_t* esc = reinterpret_cast<uint32_t*>(dst + L.off_esc);
    const uint32_t P = plan.hdr.K >> 6;
    g1 = std::min(g1, L.ngroups);
    for (uint32_t g = g0; g < g1; g++) {
        encode_group(w_l1, plan.code, P, g, panels, esc + plan.boff[g], plan.boff[g + 1u] - plan.boff[g]);
    }
}

bool z2b_encode(const uint8_t* w_l1, const uint8_t* scales, uint32_t N, uint32_t K, unsigned threads,
                std::vector<uint8_t>& blob, Z2bStats* stats) {
    Z2bEncodePlan plan;
    if (!z2b_measure(w_l1, scales, N, K, threads, plan)) return false;
    blob.assign(plan.layout.total, 0u);
    uint8_t* B = blob.data();
    z2b_encode_meta(plan, scales, B);
    // Half-groups own disjoint panels and escape word ranges.
    parallel_for(plan.layout.ngroups, std::max(1u, threads), [&](size_t b, size_t e) {
        z2b_encode_groups(plan, w_l1, B, uint32_t(b), uint32_t(e));
    });

    if (stats) {
        *stats = Z2bStats{};
        stats->weights = size_t(N) * K;
        stats->esc = plan.hdr.n_esc;
        for (uint32_t e = 0; e < 16u; e++) stats->hist[e] = plan.hist[e];
        for (uint32_t k = 0; k < 3u; k++) stats->exps[k] = plan.exps[k];
        stats->max_half_words = plan.hdr.max_half_words;
        stats->max_slice_words = plan.hdr.max_slice_words;
        stats->scale4 = plan.hdr.scale_mode == Z2B_SCALE_DELTA4;
    }
    return true;
}

bool z2b_validate_blob(const uint8_t* blob, size_t size) {
    if (!blob || size < sizeof(Z2bHeader)) return false;
    Z2bHeader h;
    std::memcpy(&h, blob, sizeof(h));
    if (!header_ok(h)) return false;
    const Z2bLayout L = z2b_layout(h);
    if (L.total > size) return false;
    return groups_ok(blob, h, L) && delta4_ok(blob, h, L);
}

bool z2b_decode_host(const uint8_t* blob, size_t size, uint8_t* w_l1_out, uint8_t* scales_out, unsigned threads) {
    if (!z2b_validate_blob(blob, size) || !w_l1_out || !scales_out) return false;
    Z2bHeader h;
    std::memcpy(&h, blob, sizeof(h));
    const Z2bLayout L = z2b_layout(h);
    const Z2bView v = z2b_view_from_blob(blob, h);
    const uint32_t P = h.K >> 6, KB = h.K >> 5;
    const uint32_t E[3] = {h.t0 & 15u, (h.t0 >> 8) & 15u, (h.t0 >> 16) & 15u};
    std::atomic<bool> ok{true};
    parallel_for(L.ngroups, std::max(1u, threads), [&](size_t gb, size_t ge) {
        for (size_t g = gb; g < ge; g++) {
            const uint32_t r8 = uint32_t(g / Z2B_GPR);
            BitReader rd{v.esc + v.b[g], 0, uint64_t(v.b[g + 1u] - v.b[g]) * 32u};
            uint32_t p0, p1;
            z2b_group_panels(P, uint32_t(g % Z2B_GPR), p0, p1);
            for (uint32_t p = p0; p < p1; p++) {
                const uint32_t* rec = v.panels + (size_t(r8) * P + p) * Z2B_PANEL_WORDS;
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    const uint32_t x = rec[2u * lane], y = rec[2u * lane + 1u], c = rec[Z2B_P1_WORD + lane];
                    uint8_t* out = w_l1_out + (size_t(r8) * P + p) * 512u + size_t(lane) * 16u;
                    for (uint32_t j = 0; j < 16u; j++) {  // word-major = stream order
                        const uint32_t m = j >> 2, i = j & 3u;
                        const uint32_t nib = ((m < 2u ? x : y) >> (8u * i + 4u * (m & 1u))) & 15u;
                        const uint32_t code = (c >> z2b_slot(m, i)) & 3u;
                        const uint32_t e = code < 3u ? E[code] : rd.get4();
                        out[4u * m + i] = uint8_t(((nib & 8u) << 4) | (e << 3) | (nib & 7u));
                    }
                }
            }
            // Every half-group must consume its stream up to the final (word) padding.
            if (rd.over || (rd.end - rd.pos) >= 32u) ok = false;
        }
    });
    if (h.scale_mode == Z2B_SCALE_RAW8) {
        std::memcpy(scales_out, v.scale, size_t(h.N) * KB);
    } else {
        for (uint32_t n = 0; n < h.N; n++) {
            for (uint32_t p = 0; p < P; p++) {
                const uint32_t d = v.scale[size_t(n) * P + p];
                scales_out[size_t(n) * KB + 2u * p] = uint8_t(uint32_t(v.rbase[n]) + (d & 15u));
                scales_out[size_t(n) * KB + 2u * p + 1u] = uint8_t(uint32_t(v.rbase[n]) + (d >> 4));
            }
        }
    }
    return ok.load();
}

}  // namespace kimi_z2b
