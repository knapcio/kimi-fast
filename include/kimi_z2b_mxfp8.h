// kimi_z2b_mxfp8.h — Z2B-MXFP8 v2: lossless zero-LUT single-escape coalesced bitplane MXFP8.
//
// Shared by host C++ (encoder, reference decoder, validator, warp emulation) and CUDA (GEMV,
// decode-to-L1), so the device lane decoder is the exact code the host tests run.
//
// Source format (unchanged on disk, KIMIV807): L1 tiles W[N/8][K/64][8 rows][64 B E4M3] plus
// per-row UE8M0 scales S[N][K/32]. In the raw GEMV (kimi_mxfp8_gemv_q4_kernel) lane l of the warp
// owning row tile r8 loads the 16 bytes W[r8][p][l>>2][(l&3)*16 ..+15] of panel p (512 B / warp).
// Z2B keeps that fragment layout; every lane rebuilds exactly those 16 bytes in registers.
//
// Every E4M3 byte b = s<<7 | e<<3 | m is split into a raw nibble (s<<3 | m) and its exponent e.
// The tensor-wide exponent histogram picks E0..E2 (the three most frequent exponents).
//   panels [N/8][P] records of 384 B (one contiguous stream per warp slice):
//     words  0..63  plane0: uint2 per lane, nibbles, 8 B/lane/panel (4.000 bpw)
//     words 64..95  plane1: uint32 per lane, 2-bit codes 00/01/10 -> E0/E1/E2, 11 -> ESC (2 bpw)
//   esc   warp-contiguous 4-bit raw exponents of every ESC slot (single escape tier)
// Escape order: panel, then lane 0..31, then word-major inside the lane (word m, then byte i).
//
// Groups: every GEMV split-K slice wk (WK = 4, panels [P*wk/4, P*(wk+1)/4), identical to the raw
// kernel) is cut into two half-groups [p0, mid) and [mid, p1), mid = p0 + (p1 - p0) / 2. Each
// half-group's escape data starts word-aligned; the only metadata is the word offset of every
// half-group (b, 8 * N/8 + 1 entries). A WK = 4 warp walks both halves of its slice and skips the
// (< 32 bit) padding at mid; a KS = 8 warp pair walks one half each (decode helper + MMA owner).
//
// Lane slot layout: the lane's 16 bytes are the little-endian words W0..W3 (byte i of Wm = lane
// byte 4m+i). Nibble of (m, i) sits in byte i of plane0.x (m = 0 low / m = 1 high nibble) or
// plane0.y (m = 2 / m = 3). Its 2-bit code sits at bit z2b_slot(m, i) = 4i + 16(m&1) + 2(m>>1) of
// the plane1 word, so (word >> {0, 16, 2, 18}) & 0x3333 is a byte-permute selector for Wm and
// E0..E2 decode with one PRMT per word. ESC exponents of word m are a contiguous run of the lane's
// escape codes, gathered with a nibble prefix sum + PRMT (no LUT, no branches, no loops).
//
// Scales: per tensor, if every row satisfies max(S) - min(S) <= 15 and max(S) <= 254, store
// row_base[N] = min and 4-bit deltas D[N][P] (byte = d(2p) | d(2p+1) << 4, 0.125 bpw); otherwise
// raw S[N][K/32]. The validator rejects any DELTA4 row with row_base + delta > 254, so decoded
// scales never wrap uint8 and never produce UE8M0 NaN (0xFF) through the delta path.
//
// Device escape readers (data-independent addresses only, never outside [b[g], b[g'])):
//   ring: per-warp SMEM ring of Z2B_RING_WINDOWS coalesced 128 B windows plus
//         Z2B_RING_PREFETCH windows in flight in registers; advanced once per batch of
//         Z2B_BATCH panels.
//   reg : when every walked range fits in Z2B_REG_WORDS words (<= 256 B), the whole range is
//         preloaded into two registers per lane and gathered with __shfl_sync (no SMEM, no
//         refills, no __syncwarp). Word k of the range is read as word (k mod 64).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <vector>

#if defined(__CUDACC__)
#define KIMI_Z2B_HD __host__ __device__ __forceinline__
#else
#define KIMI_Z2B_HD inline
#endif

namespace kimi_z2b {

static constexpr uint32_t Z2B_MAGIC         = 0x3242325Au;  // "Z2B2"
static constexpr uint32_t Z2B_WK            = 4u;           // split-K slices per row tile (= raw GEMV WK)
static constexpr uint32_t Z2B_HALVES        = 2u;           // escape half-groups per slice
static constexpr uint32_t Z2B_GPR           = Z2B_WK * Z2B_HALVES;  // half-groups per row tile
static constexpr uint32_t Z2B_MIN_K         = 64u;
static constexpr uint32_t Z2B_MAX_K         = 65536u;
static constexpr uint32_t Z2B_ALIGN         = 256u;
static constexpr uint32_t Z2B_PANEL_WORDS   = 96u;          // 384 B record: plane0 (64 words) + plane1 (32)
static constexpr uint32_t Z2B_P1_WORD       = 64u;
static constexpr uint32_t Z2B_WIN_WORDS     = 32u;          // one coalesced warp load
static constexpr uint32_t Z2B_WIN_BITS      = Z2B_WIN_WORDS * 32u;
static constexpr uint32_t Z2B_RING_WINDOWS  = 8u;
static constexpr uint32_t Z2B_RING_WORDS    = Z2B_WIN_WORDS * Z2B_RING_WINDOWS;
static constexpr uint32_t Z2B_RING_PREFETCH = 2u;           // windows in flight in registers
static constexpr uint32_t Z2B_BATCH         = 2u;           // panels decoded per ring advance
static constexpr uint32_t Z2B_REG_WORDS     = 64u;          // register path: 2 words per lane
static constexpr uint32_t Z2B_PANEL_ESC_BITS = 512u * 4u;   // worst case: every slot escapes
static constexpr uint32_t Z2B_SCALE_DELTA4  = 4u;
static constexpr uint32_t Z2B_SCALE_RAW8    = 8u;
static constexpr uint32_t Z2B_SCALE_MAX     = 254u;         // DELTA4 rows: row_base + delta <= 254

// A batch starts inside the oldest resident window and may skip < 32 padding bits; a lane gathers
// three words (<= 95 bits past its first code). Everything must stay inside the resident windows.
static_assert(Z2B_WIN_BITS + Z2B_BATCH * Z2B_PANEL_ESC_BITS + 31u + 95u <= Z2B_RING_WINDOWS * Z2B_WIN_BITS,
              "ring must hold a worst-case batch");
static_assert((Z2B_RING_WORDS & (Z2B_RING_WORDS - 1u)) == 0u, "ring size must be a power of two");
static_assert(Z2B_REG_WORDS == 2u * 32u, "register path holds two words per lane");

struct Z2bHeader {
    uint32_t magic;
    uint32_t N;
    uint32_t K;
    uint32_t scale_mode;       // Z2B_SCALE_DELTA4 or Z2B_SCALE_RAW8
    uint32_t t0;               // E0 | E1 << 8 | E2 << 16   (byte 3 = 0: ESC slots)
    uint32_t esc_words;
    uint32_t max_half_words;   // max words of one half-group (KS = 8 walk)
    uint32_t max_slice_words;  // max words of one slice = both halves (WK = 4 walk)
    uint64_t n_esc;            // ESC slots (exact; validated)
    uint32_t reserved[6];      // must be 0
};
static_assert(sizeof(Z2bHeader) == 64u, "Z2bHeader is 64 B");

struct Z2bLayout {
    size_t off_panels = 0;
    size_t off_b      = 0;
    size_t off_rbase  = 0;  // DELTA4 only
    size_t off_scale  = 0;  // DELTA4: D[N][P]; RAW8: S[N][K/32]
    size_t off_esc    = 0;
    size_t total      = 0;
    uint32_t ngroups  = 0;  // half-groups
};

// Device/host view of one encoded tensor (all pointers into one blob allocation).
struct Z2bView {
    const uint32_t* panels;  // [N/8][P][Z2B_PANEL_WORDS]
    const uint32_t* esc;
    const uint32_t* b;       // ngroups + 1 word offsets into esc
    const uint8_t*  rbase;
    const uint8_t*  scale;
    uint32_t t0;
    uint32_t N, K;
    uint32_t scale4;         // 1 = DELTA4
    uint32_t max_half_words, max_slice_words;
};

KIMI_Z2B_HD size_t z2b_align_up(size_t v, size_t a) { return (v + a - 1u) / a * a; }

KIMI_Z2B_HD bool z2b_shape_ok(uint32_t N, uint32_t K) {
    return N >= 8u && (N & 7u) == 0u && K >= Z2B_MIN_K && K <= Z2B_MAX_K && (K & 63u) == 0u;
}

KIMI_Z2B_HD Z2bLayout z2b_layout(const Z2bHeader& h) {
    Z2bLayout L;
    const size_t N = h.N, P = h.K >> 6, KB = h.K >> 5;
    L.ngroups    = (h.N >> 3) * Z2B_GPR;
    L.off_panels = Z2B_ALIGN;  // header occupies the first aligned block
    L.off_b      = z2b_align_up(L.off_panels + (N >> 3) * P * Z2B_PANEL_WORDS * 4u, Z2B_ALIGN);
    L.off_rbase  = z2b_align_up(L.off_b + (size_t(L.ngroups) + 1u) * 4u, Z2B_ALIGN);
    const bool d4 = (h.scale_mode == Z2B_SCALE_DELTA4);
    L.off_scale  = z2b_align_up(L.off_rbase + (d4 ? N : 0u), Z2B_ALIGN);
    L.off_esc    = z2b_align_up(L.off_scale + (d4 ? N * P : N * KB), Z2B_ALIGN);
    L.total      = z2b_align_up(L.off_esc + size_t(h.esc_words) * 4u, Z2B_ALIGN);
    return L;
}

KIMI_Z2B_HD Z2bView z2b_view_from_blob(const void* blob, const Z2bHeader& h) {
    const uint8_t* b = static_cast<const uint8_t*>(blob);
    const Z2bLayout L = z2b_layout(h);
    Z2bView v;
    v.panels = reinterpret_cast<const uint32_t*>(b + L.off_panels);
    v.esc    = reinterpret_cast<const uint32_t*>(b + L.off_esc);
    v.b      = reinterpret_cast<const uint32_t*>(b + L.off_b);
    v.rbase  = b + L.off_rbase;
    v.scale  = b + L.off_scale;
    v.t0     = h.t0;
    v.N      = h.N;
    v.K      = h.K;
    v.scale4 = (h.scale_mode == Z2B_SCALE_DELTA4) ? 1u : 0u;
    v.max_half_words  = h.max_half_words;
    v.max_slice_words = h.max_slice_words;
    return v;
}

// View of rows [r0, r0 + rows) of v (r0 % 8 == 0, rows % 8 == 0, r0 + rows <= v.N). Escape offsets stay
// absolute into v.esc, so only the per-row-tile arrays move; the max_*_words bounds of v stay valid.
KIMI_Z2B_HD Z2bView z2b_subview(const Z2bView& v, uint32_t r0, uint32_t rows) {
    const size_t P = v.K >> 6, KB = v.K >> 5;
    Z2bView o = v;
    o.panels = v.panels + size_t(r0 >> 3) * P * Z2B_PANEL_WORDS;
    o.b      = v.b + size_t(r0 >> 3) * Z2B_GPR;
    o.rbase  = v.scale4 ? v.rbase + r0 : v.rbase;
    o.scale  = v.scale + size_t(r0) * (v.scale4 ? P : KB);
    o.N      = rows;
    return o;
}

// Panel range of split-K slice wk (identical formula to kimi_mxfp8_gemv_q4_kernel).
KIMI_Z2B_HD void z2b_slice_panels(uint32_t P, uint32_t wk, uint32_t& p0, uint32_t& p1) {
    p0 = (P * wk) / Z2B_WK;
    p1 = (P * (wk + 1u)) / Z2B_WK;
}

// First panel of the second half of slice [p0, p1) (the first half is never the larger one).
KIMI_Z2B_HD uint32_t z2b_half_mid(uint32_t p0, uint32_t p1) { return p0 + (p1 - p0) / 2u; }

// Panel range of half-group h (0..7) of a row tile: slice h >> 1, half h & 1.
KIMI_Z2B_HD void z2b_group_panels(uint32_t P, uint32_t h, uint32_t& p0, uint32_t& p1) {
    uint32_t s0, s1;
    z2b_slice_panels(P, h >> 1, s0, s1);
    const uint32_t mid = z2b_half_mid(s0, s1);
    p0 = (h & 1u) ? mid : s0;
    p1 = (h & 1u) ? s1 : mid;
}

// Largest second half of any slice: SMEM staging panels per warp pair of the KS = 8 GEMV.
KIMI_Z2B_HD uint32_t z2b_stage_panels(uint32_t P) {
    const uint32_t smax = (P + Z2B_WK - 1u) / Z2B_WK;
    return smax - smax / 2u;
}

// ---------------------------------------------------------------------------
// Bit helpers (device intrinsics, portable host fallbacks)
// ---------------------------------------------------------------------------
KIMI_Z2B_HD uint32_t z2b_popc(uint32_t v) {
#if defined(__CUDA_ARCH__)
    return uint32_t(__popc(v));
#else
    return uint32_t(__builtin_popcount(v));
#endif
}

KIMI_Z2B_HD uint32_t z2b_funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, sh);
#else
    return uint32_t(((uint64_t(hi) << 32) | lo) >> (sh & 31u));
#endif
}

// Byte permute of table bytes by 2-bit codes held in the low 2 bits of each selector nibble.
KIMI_Z2B_HD uint32_t z2b_prmt(uint32_t table, uint32_t sel) {
    sel &= 0x3333u;
#if defined(__CUDA_ARCH__)
    return __byte_perm(table, 0u, sel);
#else
    uint32_t r = 0u;
    for (uint32_t n = 0u; n < 4u; n++) r |= ((table >> (8u * ((sel >> (4u * n)) & 3u))) & 0xFFu) << (8u * n);
    return r;
#endif
}

KIMI_Z2B_HD uint32_t z2b_slot(uint32_t m, uint32_t i) { return 4u * i + 16u * (m & 1u) + 2u * (m >> 1u); }

// Selector shift of word m inside a slot-layout word: {0, 16, 2, 18}.
KIMI_Z2B_HD uint32_t z2b_word_shift(uint32_t m) { return 16u * (m & 1u) + 2u * (m >> 1u); }

// ESC slots (code 11) of a plane1 word, one bit at the even slot position.
KIMI_Z2B_HD uint32_t z2b_esc_mask(uint32_t c) { return c & (c >> 1) & 0x55555555u; }
KIMI_Z2B_HD uint32_t z2b_esc_count(uint32_t c) { return z2b_popc(z2b_esc_mask(c)); }

struct Z2bWords4 {
    uint32_t x, y, z, w;
};

// v >> s for s in [0, 32] (s = 32 -> 0).
KIMI_Z2B_HD uint32_t z2b_shr(uint32_t v, uint32_t s) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_rc(v, 0u, s);
#else
    return s >= 32u ? 0u : (v >> s);
#endif
}

// Low 32 bits of (hi:lo) >> s for s in [0, 64].
KIMI_Z2B_HD uint32_t z2b_shr64(uint32_t lo, uint32_t hi, uint32_t s) {
    return s < 32u ? z2b_funnel_r(lo, hi, s) : z2b_shr(hi, s - 32u);
}

// Four 4-bit codes (code k at bits 4k) -> byte k.
KIMI_Z2B_HD uint32_t z2b_spread4(uint32_t x) {
    x &= 0xFFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    return (x | (x << 4)) & 0x0F0F0F0Fu;
}

// E4M3 bytes b = s<<7 | e<<3 | m from nibbles (s<<3 | m, one per byte) and exponent bytes e.
KIMI_Z2B_HD uint32_t z2b_word(uint32_t nib4, uint32_t e) {
    return (nib4 & 0x07070707u) | (e << 3) | ((nib4 << 4) & 0x80808080u);
}

// Rebuild this lane's 16 E4M3 bytes from plane0 (px, py), plane1 word c and (hi:lo), the lane's
// ESC exponents (code k at bits 4k, <= 16 codes). Escape order inside a lane is word-major, so the
// escapes of word m are one contiguous run starting after those of words < m; nibble flags f
// (bit 4i) give every slot's in-word rank as a nibble prefix sum (f * 0x1111 - f, values <= 3),
// which gathers the run with one PRMT. Branch-free, no LUT: ~15 integer ops per word.
KIMI_Z2B_HD Z2bWords4 z2b_lane_decode(uint32_t px, uint32_t py, uint32_t c, uint32_t lo, uint32_t hi, uint32_t t0) {
    const uint32_t esc = z2b_esc_mask(c);
    uint32_t base = 0u, out[4];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (uint32_t m = 0; m < 4u; m++) {
        const uint32_t sh = z2b_word_shift(m);
        const uint32_t f = (esc >> sh) & 0x1111u;
        const uint32_t incl = f * 0x1111u;  // nibble i: escapes among bytes 0..i of word m
        const uint32_t vals = z2b_prmt(z2b_spread4(z2b_shr64(lo, hi, 4u * base)), incl - f);
        const uint32_t e = z2b_prmt(t0, c >> sh) | (vals & z2b_prmt(0x0000FF00u, f));
        const uint32_t nib = ((m < 2u ? px : py) >> (4u * (m & 1u))) & 0x0F0F0F0Fu;
        out[m] = z2b_word(nib, e);
        base += (incl >> 12) & 15u;
    }
    return Z2bWords4{out[0], out[1], out[2], out[3]};
}

// ---------------------------------------------------------------------------
// Per-warp escape ring: Z2B_RING_WINDOWS windows of Z2B_WIN_WORDS words; window w lives in slot
// w % Z2B_RING_WINDOWS. Bit positions are relative to the walked range's first word.
// ---------------------------------------------------------------------------
KIMI_Z2B_HD uint32_t z2b_ring_word(const uint32_t* ring, uint32_t bit) {
    return ring[(bit >> 5) & (Z2B_RING_WORDS - 1u)];
}

// 64 stream bits starting at ring bit `pos` (<= 16 four-bit codes of one lane).
KIMI_Z2B_HD void z2b_ring_bits64(const uint32_t* ring, uint32_t pos, uint32_t& lo, uint32_t& hi) {
    const uint32_t w0 = z2b_ring_word(ring, pos), w1 = z2b_ring_word(ring, pos + 32u);
    const uint32_t w2 = z2b_ring_word(ring, pos + 64u);
    lo = z2b_funnel_r(w0, w1, pos & 31u);
    hi = z2b_funnel_r(w1, w2, pos & 31u);
}

// Register path reference: words[k mod 64] (the device reads lane k & 31 of register k >> 5 & 1).
KIMI_Z2B_HD void z2b_reg_bits64(const uint32_t* words64, uint32_t pos, uint32_t& lo, uint32_t& hi) {
    const uint32_t q = pos >> 5;
    const uint32_t w0 = words64[q & 63u], w1 = words64[(q + 1u) & 63u], w2 = words64[(q + 2u) & 63u];
    lo = z2b_funnel_r(w0, w1, pos & 31u);
    hi = z2b_funnel_r(w1, w2, pos & 31u);
}

// ---------------------------------------------------------------------------
// Host API (src/z2b_mxfp8_codec.cpp)
// ---------------------------------------------------------------------------
struct Z2bStats {
    uint64_t weights = 0;
    uint64_t esc     = 0;   // ESC slots (4-bit raw exponents)
    uint64_t hist[16] = {};
    uint32_t exps[3] = {};
    uint32_t max_half_words = 0, max_slice_words = 0;
    bool     scale4  = false;
};

// Encode L1 tiles + UE8M0 scales S[N][K/32] into a self-contained blob (header at offset 0).
// Returns false if the shape is not eligible (z2b_shape_ok) or the blob would overflow 32-bit
// word offsets.
bool z2b_encode(const uint8_t* w_l1, const uint8_t* scales, uint32_t N, uint32_t K, unsigned threads,
                std::vector<uint8_t>& blob, Z2bStats* stats);

// Threaded entry points (threads > 1) may throw std::system_error / std::bad_alloc when a worker thread cannot
// be created; every started worker is joined first.

// Two-phase encoder for callers that place blobs in their own memory (engine boot). z2b_encode is
// z2b_measure + z2b_encode_meta + z2b_encode_groups over [0, layout.ngroups) and yields the same bytes.
struct Z2bEncodePlan {
    Z2bHeader             hdr{};
    Z2bLayout             layout{};
    std::vector<uint32_t> boff;      // ngroups + 1 escape word offsets
    uint64_t              hist[16] = {};
    uint32_t              exps[3] = {};
    uint8_t               code[16] = {};  // exponent -> 2-bit code, 3 = ESC
};

// Phase 1 (reads every weight byte twice): exponent histogram, ESC counts, offsets, header, layout.
// Returns false (plan cleared) on the same conditions as z2b_encode.
bool z2b_measure(const uint8_t* w_l1, const uint8_t* scales, uint32_t N, uint32_t K, unsigned threads,
                 Z2bEncodePlan& plan);
// Phase 2. dst holds plan.layout.total bytes with any prior contents. z2b_encode_meta writes the header,
// offsets, scales and every padding byte; z2b_encode_groups writes the panel records and escape words of
// half-groups [g0, g1). Disjoint group ranges and the meta call may run concurrently.
void z2b_encode_meta(const Z2bEncodePlan& plan, const uint8_t* scales, uint8_t* dst);
void z2b_encode_groups(const Z2bEncodePlan& plan, const uint8_t* w_l1, uint8_t* dst, uint32_t g0, uint32_t g1);

// Fail-closed check of everything a device reader trusts: header (magic, shape, scale mode,
// exponent table, reserved = 0), layout inside `size`, b[0] = 0, monotone b, b[ngroups] =
// esc_words, and for every half-group the ESC count of its plane1 words must need exactly its
// stored words (no stream underrun or overrun for any panel), n_esc and max_half/slice_words exact,
// and every DELTA4 row must satisfy row_base + delta <= 254 (no uint8 wrap). A blob that passes
// keeps every device reader inside its allocation and decodes every payload bit deterministically.
bool z2b_validate_blob(const uint8_t* blob, size_t size);

// Scalar reference decoder (independent of the device lane code): rebuilds L1 tiles and scales.
// Validates first; returns false on any inconsistency.
bool z2b_decode_host(const uint8_t* blob, size_t size, uint8_t* w_l1_out, uint8_t* scales_out, unsigned threads);

}  // namespace kimi_z2b
