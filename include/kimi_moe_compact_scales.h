// kimi_moe_compact_scales.h — CompactExpertScales: lossless (0-ULP) compact layout of one routed k1p5 MoE layer.
//
// Full layout (pack_v6 flags without PACK_V6_FLAG_COMPACT_SCALES): 896 experts x 1,056,768 B
//   [gate codes | up codes | down codes (3 x 344,064 B) | F16 scales (24,576 B)]
//   scales = gate_su[3584], gate_sv[512], up_su[3584], up_sv[512], down_su[512], down_sv[3584].
//
// gate_su / up_su (signs.in) and down_sv (signs.out) are, for every expert and 128-block b, the block's first
// value b0 XOR one layer-wide relative sign pattern (the Wave K-6 / prefill v7 launch_moe_v7_verify_signs
// factorization). The compact layout stores only what that factorization needs:
//
// Compact layout: 896 experts x 1,035,520 B, then one 4 KiB sign tail
//   expert: [gate codes | up codes | down codes | record (3,328 B)]
//     record halves [0, 56) {gate_su b0, up_su b0} pairs per block (half2, like the decode magnitude record),
//                   [56, 84) down_sv b0, [84, 128) zero, [128, 640) gate_sv, [640, 1152) up_sv, [1152, 1664) down_su
//   tail: uint32 sign_in_mask[112] | uint32 sign_out_mask[112] | uint64 magic | uint32 version | zero pad
//     mask bit (col & 31) of word (col >> 5) is set iff column col's sign differs from column 128 * (col / 128),
//     exactly MoeV7SignMeta::sign_in_mask / sign_out_mask.
// Every full value is rebuilt as b0[col / 128] ^ (mask bit << 15): bit-identical to the full layout.
//
// Macro-free on purpose: pack_v6 (kimi_v6::KIMI_* constants) and the kernels (kimi_fast.h KIMI_* macros) both
// include it. Host routines only; the device accessors live in kimi_moe_layout.cuh.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kimi {

// Expert blob layout of one MoE layer (LoadedLayer::moe_layout). Every MoE launcher takes it explicitly.
enum class MoeLayout : uint32_t {
    Full    = 0u,
    Compact = 1u,
};

namespace moe_cs {

constexpr uint32_t kExperts         = 896u;
constexpr uint32_t kBlocks          = 28u;          // 3584 / 128
constexpr uint32_t kCols            = 3584u;
constexpr uint32_t kCodesBytes      = 344064u;      // one of gate / up / down
constexpr uint32_t kScalesOff       = 3u * kCodesBytes;
constexpr uint32_t kFullScalesBytes = 24576u;
constexpr uint32_t kFullStride      = kScalesOff + kFullScalesBytes;  // 1,056,768

// Full scale vector, offsets in halves from kScalesOff.
constexpr uint32_t kFullGateSu = 0u;
constexpr uint32_t kFullGateSv = 3584u;
constexpr uint32_t kFullUpSu   = 4096u;
constexpr uint32_t kFullUpSv   = 7680u;
constexpr uint32_t kFullDownSu = 8192u;
constexpr uint32_t kFullDownSv = 8704u;

// Compact record, offsets in halves from kScalesOff. Block values: gate_su b0 of block b at 2b, up_su b0 at
// 2b + 1, down_sv b0 at kMagDown + b.
constexpr uint32_t kMagGateUp          = 0u;
constexpr uint32_t kMagDown            = 56u;
constexpr uint32_t kMagHalves          = 84u;
constexpr uint32_t mag_gate(uint32_t b) { return kMagGateUp + 2u * b; }
constexpr uint32_t mag_up(uint32_t b)   { return kMagGateUp + 2u * b + 1u; }
constexpr uint32_t mag_down(uint32_t b) { return kMagDown + b; }
constexpr uint32_t kCsGateSv           = 128u;
constexpr uint32_t kCsUpSv             = 640u;
constexpr uint32_t kCsDownSu           = 1152u;
constexpr uint32_t kCompactScalesBytes = 3328u;                               // 1664 halves, 256 B aligned
constexpr uint32_t kCompactStride      = kScalesOff + kCompactScalesBytes;    // 1,035,520

// Per-layer sign tail after the 896 compact experts.
constexpr uint64_t kSignTailOff    = uint64_t(kExperts) * kCompactStride;     // 927,825,920
constexpr uint32_t kSignTailBytes  = 4096u;
constexpr uint32_t kMaskWords      = 112u;                                    // 3584 bits
constexpr uint32_t kTailMagicOff   = 2u * kMaskWords * 4u;                    // 896
constexpr uint64_t kTailMagic      = 0x31305343454F4D4Bull;                   // "KMOECS01"
constexpr uint32_t kTailVersion    = 1u;

constexpr uint64_t kFullLayerBytes    = uint64_t(kExperts) * kFullStride;     // 946,864,128
constexpr uint64_t kCompactLayerBytes = kSignTailOff + kSignTailBytes;        // 927,830,016
constexpr uint64_t kSavedLayerBytes   = kFullLayerBytes - kCompactLayerBytes; // 19,034,112

static_assert(kCompactStride == 1035520u, "compact expert stride");
static_assert(kCompactStride % 256u == 0u && kSignTailOff % 4096u == 0u, "compact alignment");
static_assert(kMagHalves * 2u <= kCsGateSv * 2u && kCsDownSu + 512u == kCompactScalesBytes / 2u,
              "compact record layout");

// Result of the host mirror of launch_moe_v7_verify_signs (both sides) on one full layer.
struct SignFactorization {
    uint32_t sign_in_mask[kMaskWords]  = {};
    uint32_t sign_out_mask[kMaskWords] = {};
    bool     in_ok  = false;
    bool     out_ok = false;
    float    max_abs_in_scale = 0.0f;      // what the GPU verifier stores in MoeV7SignMeta (check_in)
    uint32_t fail_block  = 0xFFFFFFFFu;    // first failing (side, block, expert) for error messages
    uint32_t fail_expert = 0xFFFFFFFFu;
    uint32_t fail_side   = 0xFFFFFFFFu;    // 0 = in (gate_su / up_su), 1 = out (down_sv)
};

namespace detail {

inline uint16_t ld16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2u); return v; }
inline void st16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2u); }
inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4u); return v; }
inline void st32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4u); }

// Full expert e, scale table at half offset `tab`, column col.
inline uint16_t full_scale(const uint8_t* layer, uint32_t e, uint32_t tab, uint32_t col) {
    return ld16(layer + uint64_t(e) * kFullStride + kScalesOff + (uint64_t(tab) + col) * 2u);
}

// Exact F16 -> F32 (the value __half2float returns).
inline float f16_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16u;
    const uint32_t e = (h >> 10u) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            uint32_t ex = 113u;  // 127 - 15 + 1
            while ((m & 0x400u) == 0u) { m <<= 1u; ex--; }
            bits = s | (ex << 23u) | ((m & 0x3FFu) << 13u);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13u);
    } else {
        bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

inline bool f16_nonfinite(uint16_t h) { return (h & 0x7C00u) == 0x7C00u; }

// Joins every thread it holds on destruction, so an exception (including a failed thread creation halfway
// through the pool) can never leave a joinable std::thread behind.
struct JoinedThreads {
    std::vector<std::thread> pool;
    JoinedThreads() = default;
    JoinedThreads(const JoinedThreads&) = delete;
    JoinedThreads& operator=(const JoinedThreads&) = delete;
    ~JoinedThreads() {
        for (auto& th : pool) {
            if (th.joinable()) th.join();
        }
    }
};

// Runs fn(i) for i in [0, n) on up to `threads` threads (the caller included). Every result below is merged in
// index order, so the outcome does not depend on the thread count. The first exception thrown by fn (on any
// thread) or by thread creation stops the remaining work and is rethrown after every started thread joined.
template <class F>
inline void parallel_for(uint32_t n, uint32_t threads, F&& fn) {
    const uint32_t t = std::min(std::max(threads, 1u), n);
    if (t <= 1u) {
        for (uint32_t i = 0u; i < n; i++) fn(i);
        return;
    }
    std::atomic<uint32_t> next{0u};
    std::atomic<bool>     stop{false};
    std::mutex            err_mu;
    std::exception_ptr    err;
    auto record = [&](std::exception_ptr e) {
        stop.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(err_mu);
        if (!err) err = e;
    };
    auto work = [&]() noexcept {
        try {
            for (uint32_t i = next.fetch_add(1u); i < n && !stop.load(std::memory_order_relaxed); i = next.fetch_add(1u)) {
                fn(i);
            }
        } catch (...) {
            record(std::current_exception());
        }
    };
    {
        JoinedThreads jt;
        try {
            jt.pool.reserve(t - 1u);
            for (uint32_t k = 1u; k < t; k++) jt.pool.emplace_back(work);
        } catch (...) {
            record(std::current_exception());
        }
        work();
    }
    if (err) std::rethrow_exception(err);
}

// One side of moe_v7_extract_verify_signs_kernel for block b: reference search over `tabs` in order (first
// expert with a nonzero finite b0), relative sign pattern from it, then every expert of every table must be
// finite and equal b0 ^ pattern. Mirrors the kernel bit for bit, including the max |b0| of the in side.
inline bool verify_block(const uint8_t* layer, const uint32_t* tabs, uint32_t n_tabs, uint32_t b,
                         uint32_t* mask, float* max_abs, uint32_t* fail_expert) {
    uint32_t ref_e = kExperts, ref_tab = tabs[0];
    for (uint32_t ti = 0u; ti < n_tabs && ref_e == kExperts; ti++) {
        for (uint32_t e = 0u; e < kExperts; e++) {
            const uint16_t mag = full_scale(layer, e, tabs[ti], b << 7u) & 0x7FFFu;
            if (mag > 0u && mag < 0x7C00u) { ref_e = e; ref_tab = tabs[ti]; break; }
        }
    }
    uint16_t sx[128];
    for (uint32_t c = 0u; c < 128u; c++) {
        sx[c] = 0u;
        if (ref_e < kExperts) {
            const uint16_t h0 = full_scale(layer, ref_e, ref_tab, b << 7u);
            const uint16_t hc = full_scale(layer, ref_e, ref_tab, (b << 7u) + c);
            sx[c] = static_cast<uint16_t>((hc ^ h0) & 0x8000u);
        }
    }
    for (uint32_t w = 0u; w < 4u; w++) {
        uint32_t m = 0u;
        for (uint32_t l = 0u; l < 32u; l++) m |= (sx[w * 32u + l] != 0u ? 1u : 0u) << l;
        mask[(b << 2u) + w] = m;
    }
    bool ok = true;
    for (uint32_t ti = 0u; ti < n_tabs; ti++) {
        for (uint32_t e = 0u; e < kExperts; e++) {
            const uint16_t b0 = full_scale(layer, e, tabs[ti], b << 7u);
            bool e_ok = (b0 & 0x7FFFu) < 0x7C00u;
            for (uint32_t c = 0u; c < 128u && e_ok; c++) {
                const uint16_t v = full_scale(layer, e, tabs[ti], (b << 7u) + c);
                e_ok = !f16_nonfinite(v) && v == static_cast<uint16_t>(b0 ^ sx[c]);
            }
            if (!e_ok) {
                if (ok && fail_expert) *fail_expert = e;
                ok = false;
            } else if (max_abs) {
                const float a = f16_to_f32(static_cast<uint16_t>(b0 & 0x7FFFu));
                if (a > *max_abs) *max_abs = a;
            }
        }
    }
    return ok;
}

}  // namespace detail

// Host mirror of launch_moe_v7_verify_signs(check_in = check_out = true) on one full-layout layer blob. The 56
// (side, block) checks are independent; results are merged in block order (same for any thread count).
inline SignFactorization verify_layer_signs(const uint8_t* full_layer, uint32_t threads = 1u) {
    SignFactorization f{};
    const uint32_t in_tabs[2] = {kFullGateSu, kFullUpSu};
    const uint32_t out_tab[1] = {kFullDownSv};
    bool     ok[2u * kBlocks];
    uint32_t fe[2u * kBlocks];
    float    mx[kBlocks];
    detail::parallel_for(2u * kBlocks, threads, [&](uint32_t i) {
        const uint32_t b = i % kBlocks;
        fe[i] = 0xFFFFFFFFu;
        if (i < kBlocks) {
            mx[b] = 0.0f;
            ok[i] = detail::verify_block(full_layer, in_tabs, 2u, b, f.sign_in_mask, &mx[b], &fe[i]);
        } else {
            ok[i] = detail::verify_block(full_layer, out_tab, 1u, b, f.sign_out_mask, nullptr, &fe[i]);
        }
    });
    f.in_ok = f.out_ok = true;
    for (uint32_t b = 0u; b < kBlocks; b++) {
        f.max_abs_in_scale = std::max(f.max_abs_in_scale, mx[b]);
        if (!ok[b]) {
            if (f.in_ok) { f.fail_side = 0u; f.fail_block = b; f.fail_expert = fe[b]; }
            f.in_ok = false;
        }
    }
    for (uint32_t b = 0u; b < kBlocks; b++) {
        if (!ok[kBlocks + b]) {
            if (f.out_ok && f.in_ok) { f.fail_side = 1u; f.fail_block = b; f.fail_expert = fe[kBlocks + b]; }
            f.out_ok = false;
        }
    }
    return f;
}

// Rebuilds the full 24,576 B scale vector of one compact expert (record + layer tail). Bit-exact inverse of
// compact_layer for every layer it accepted.
inline void expand_expert_scales(const uint8_t* rec, const uint8_t* tail, uint8_t* full_scales) {
    const uint8_t* in_m  = tail;
    const uint8_t* out_m = tail + kMaskWords * 4u;
    auto rebuild = [&](uint32_t (*mag)(uint32_t), const uint8_t* mask, uint32_t dst_tab) {
        for (uint32_t col = 0u; col < kCols; col++) {
            const uint16_t b0  = detail::ld16(rec + uint64_t(mag(col >> 7u)) * 2u);
            const uint32_t bit = (detail::ld32(mask + (col >> 5u) * 4u) >> (col & 31u)) & 1u;
            detail::st16(full_scales + (uint64_t(dst_tab) + col) * 2u, static_cast<uint16_t>(b0 ^ (bit << 15u)));
        }
    };
    rebuild(mag_gate, in_m, kFullGateSu);
    rebuild(mag_up, in_m, kFullUpSu);
    rebuild(mag_down, out_m, kFullDownSv);
    std::memcpy(full_scales + kFullGateSv * 2u, rec + kCsGateSv * 2u, 1024u);
    std::memcpy(full_scales + kFullUpSv * 2u,   rec + kCsUpSv * 2u,   1024u);
    std::memcpy(full_scales + kFullDownSu * 2u, rec + kCsDownSu * 2u, 1024u);
}

// Structural check of a compact layer (tail magic / version / zero padding, block-start mask bits clear,
// finite block values, zero record padding, and the canonical mask of all-zero blocks). Reads only the records
// and the tail (~150 KiB).
//
// Canonical zero blocks: when every expert's block value on one side of block b has zero magnitude, the full
// verifier (verify_block / moe_v7_extract_verify_signs_kernel) finds no reference expert and its relative sign
// pattern for b is all zero, so compact_layer always writes 0 there. A nonzero mask word for such a block would
// expand to signed zeros the full layout never had; it is rejected.
inline bool validate_compact_layer(const uint8_t* compact_layer, std::string* err,
                                   size_t stride = kCompactStride, size_t codes = kScalesOff) {
    auto fail = [&](const char* m) { if (err) *err = m; return false; };
    const uint8_t* tail = compact_layer + size_t(kExperts) * stride;
    uint64_t magic = 0u;
    std::memcpy(&magic, tail + kTailMagicOff, 8u);
    if (magic != kTailMagic) return fail("compact sign tail magic mismatch");
    if (detail::ld32(tail + kTailMagicOff + 8u) != kTailVersion) return fail("compact sign tail version mismatch");
    for (uint32_t i = kTailMagicOff + 12u; i < kSignTailBytes; i++) {
        if (tail[i] != 0u) return fail("compact sign tail padding is not zero");
    }
    for (uint32_t w = 0u; w < 2u * kMaskWords; w += 4u) {
        if ((detail::ld32(tail + w * 4u) & 1u) != 0u) return fail("compact sign mask sets a block-start bit");
    }
    uint32_t nz_in = 0u, nz_out = 0u;  // bit b: some expert has a nonzero block value on that side of block b
    for (uint32_t e = 0u; e < kExperts; e++) {
        const uint8_t* rec = compact_layer + size_t(e) * stride + codes;
        for (uint32_t i = 0u; i < kMagHalves; i++) {
            const uint32_t mag = detail::ld16(rec + i * 2u) & 0x7FFFu;
            if (mag >= 0x7C00u) return fail("compact block value is not finite");
            if (mag != 0u) {
                if (i < kMagDown) nz_in |= 1u << ((i - kMagGateUp) >> 1u);
                else              nz_out |= 1u << (i - kMagDown);
            }
        }
        for (uint32_t i = kMagHalves * 2u; i < kCsGateSv * 2u; i++) {
            if (rec[i] != 0u) return fail("compact record padding is not zero");
        }
    }
    for (uint32_t b = 0u; b < kBlocks; b++) {
        for (uint32_t w = 0u; w < 4u; w++) {
            if (((nz_in >> b) & 1u) == 0u && detail::ld32(tail + ((b << 2u) + w) * 4u) != 0u) {
                return fail("compact signs.in mask is not zero for an all-zero block");
            }
            if (((nz_out >> b) & 1u) == 0u && detail::ld32(tail + (kMaskWords + (b << 2u) + w) * 4u) != 0u) {
                return fail("compact signs.out mask is not zero for an all-zero block");
            }
        }
    }
    return true;
}

// Required alignment of a bound compact MoE tensor: its section offset and its mapped base address. The pack
// format places tensors at 256 B (PACK_V6_TENSOR_ALIGN); the kernels' vector loads of the records and the sign
// tail rely on it.
constexpr uint64_t kBlobAlign = 256u;

// Binding check of one compact MoE tensor (bridge, kimi_pack_compact --verify): 256 B aligned section offset and
// base address, then validate_compact_layer. Nothing is read from a misaligned blob.
inline bool check_compact_blob(const uint8_t* compact_layer, uint64_t offset_in_section, std::string* err,
                               size_t stride = kCompactStride, size_t codes = kScalesOff) {
    if ((offset_in_section % kBlobAlign) != 0u) {
        if (err) *err = "compact MoE tensor section offset is not 256 B aligned";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(compact_layer) % kBlobAlign) != 0u) {
        if (err) *err = "compact MoE tensor base address is not 256 B aligned";
        return false;
    }
    return validate_compact_layer(compact_layer, err, stride, codes);
}

// Compacts one full layer (kFullLayerBytes) into `out` (kCompactLayerBytes, must not alias). Fails closed,
// writing nothing meaningful, unless both sides pass the bitwise sign verification and every expert's scale
// vector round-trips exactly through expand_expert_scales. `threads` only changes the speed.
inline bool compact_layer(const uint8_t* full_layer, uint8_t* out, std::string* err,
                          SignFactorization* out_fact = nullptr, uint32_t threads = 1u) {
    const SignFactorization f = verify_layer_signs(full_layer, threads);
    if (out_fact) *out_fact = f;
    if (!f.in_ok || !f.out_ok) {
        if (err) {
            *err = std::string("layer is not compact-eligible: ") + (f.fail_side == 0u ? "signs.in" : "signs.out") +
                   " factorization fails at block " + std::to_string(f.fail_block) + ", expert " +
                   std::to_string(f.fail_expert);
        }
        return false;
    }
    uint8_t* tail = out + kSignTailOff;
    std::memset(tail, 0, kSignTailBytes);
    std::memcpy(tail, f.sign_in_mask, sizeof(f.sign_in_mask));
    std::memcpy(tail + kMaskWords * 4u, f.sign_out_mask, sizeof(f.sign_out_mask));
    std::memcpy(tail + kTailMagicOff, &kTailMagic, 8u);
    detail::st32(tail + kTailMagicOff + 8u, kTailVersion);

    std::vector<uint8_t> bad(kExperts, 0u);
    detail::parallel_for(kExperts, threads, [&](uint32_t e) {
        uint8_t check[kFullScalesBytes];
        const uint8_t* src = full_layer + uint64_t(e) * kFullStride;
        uint8_t*       dst = out + uint64_t(e) * kCompactStride;
        std::memcpy(dst, src, kScalesOff);
        const uint8_t* fs  = src + kScalesOff;
        uint8_t*       rec = dst + kScalesOff;
        std::memset(rec, 0, kCompactScalesBytes);
        for (uint32_t b = 0u; b < kBlocks; b++) {
            std::memcpy(rec + mag_gate(b) * 2u, fs + (kFullGateSu + (b << 7u)) * 2u, 2u);
            std::memcpy(rec + mag_up(b) * 2u,   fs + (kFullUpSu + (b << 7u)) * 2u,   2u);
            std::memcpy(rec + mag_down(b) * 2u, fs + (kFullDownSv + (b << 7u)) * 2u, 2u);
        }
        std::memcpy(rec + kCsGateSv * 2u, fs + kFullGateSv * 2u, 1024u);
        std::memcpy(rec + kCsUpSv * 2u,   fs + kFullUpSv * 2u,   1024u);
        std::memcpy(rec + kCsDownSu * 2u, fs + kFullDownSu * 2u, 1024u);
        expand_expert_scales(rec, tail, check);
        bad[e] = std::memcmp(check, fs, kFullScalesBytes) != 0 ? 1u : 0u;
    });
    for (uint32_t e = 0u; e < kExperts; e++) {
        if (bad[e]) {
            if (err) *err = "expert " + std::to_string(e) + " scales do not round-trip bit-exactly";
            return false;
        }
    }
    return validate_compact_layer(out, err);
}

// Expands one compact layer back to the full layout (tests and tooling). Validates the compact layer first.
inline bool expand_layer(const uint8_t* compact_layer, uint8_t* full_out, std::string* err, uint32_t threads = 1u) {
    if (!validate_compact_layer(compact_layer, err)) return false;
    const uint8_t* tail = compact_layer + kSignTailOff;
    detail::parallel_for(kExperts, threads, [&](uint32_t e) {
        const uint8_t* src = compact_layer + uint64_t(e) * kCompactStride;
        uint8_t*       dst = full_out + uint64_t(e) * kFullStride;
        std::memcpy(dst, src, kScalesOff);
        expand_expert_scales(src + kScalesOff, tail, dst + kScalesOff);
    });
    return true;
}

}  // namespace moe_cs
}  // namespace kimi
