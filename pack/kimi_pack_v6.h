// kimi_pack_v6.h — ModelManifest v6, Aligned rank{r}.kimi Format, Packer & Direct-to-VMM Loader
// Strictly self-contained inside kimi-fast/pack/. Zero modifications outside pack/.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../include/kimi_moe_compact_scales.h"

namespace kimi_v6 {

// ============================================================================
// Architecture & Format Constants (Kimi-K3.1-Pro TP6 + DSpark)
// ============================================================================
static constexpr uint64_t PACK_V6_MAGIC             = 0x36564B50494D494Bull;  // "KIMIPKV6"
static constexpr uint32_t PACK_V6_VERSION           = 6u;
static constexpr uint32_t PACK_V6_HEADER_BYTES      = 4096u;
static constexpr uint64_t PACK_V6_DIRECT_ALIGN      = 4096ull;
static constexpr uint64_t PACK_V6_HUGEPAGE_ALIGN    = 2ull * 1024ull * 1024ull;
static constexpr uint32_t PACK_V6_TENSOR_ALIGN      = 256u;

static constexpr uint32_t KIMI_HIDDEN               = 7168u;
static constexpr uint32_t KIMI_ROUTED_HIDDEN        = 3584u;
static constexpr uint32_t KIMI_NUM_LAYERS           = 93u;
static constexpr uint32_t KIMI_EXPERTS              = 896u;
static constexpr uint32_t KIMI_VOCAB                = 163840u;
static constexpr uint32_t KIMI_TP_WORLD             = 6u;
static constexpr uint32_t KIMI_KV_LATENT            = 512u;
static constexpr uint32_t KIMI_HEADS_TP6            = 16u;
static constexpr uint32_t KIMI_HEAD_DIM             = 128u;
static constexpr uint32_t KIMI_EXPERT_CODES_BYTES   = 344064u;   // 4 * 28 * 3072 B
static constexpr uint32_t KIMI_EXPERT_SCALES_FULL   = 24576u;    // Legacy expanded F16 scales
static constexpr uint32_t KIMI_EXPERT_SCALES_COMP   = 4096u;     // Compact exact scales (4 KiB aligned!)
static constexpr uint32_t KIMI_EXPERT_STRIDE_COMP   = 3u * KIMI_EXPERT_CODES_BYTES + KIMI_EXPERT_SCALES_COMP;  // 1,036,288 B
static constexpr uint32_t KIMI_EXPERT_STRIDE_FULL   = 3u * KIMI_EXPERT_CODES_BYTES + KIMI_EXPERT_SCALES_FULL;  // 1,056,768 B
// CompactExpertScales (PACK_V6_FLAG_COMPACT_EXPERT_SCALES, kimi_moe_compact_scales.h): servable, lossless.
static constexpr uint32_t KIMI_EXPERT_SCALES_CS     = kimi::moe_cs::kCompactScalesBytes;                  // 3,328 B
static constexpr uint32_t KIMI_EXPERT_STRIDE_CS     = 3u * KIMI_EXPERT_CODES_BYTES + KIMI_EXPERT_SCALES_CS;  // 1,035,520 B
static constexpr uint64_t KIMI_MOE_LAYER_BYTES_FULL = uint64_t(KIMI_EXPERTS) * KIMI_EXPERT_STRIDE_FULL;
static constexpr uint64_t KIMI_MOE_LAYER_BYTES_CS   = kimi::moe_cs::kCompactLayerBytes;  // 896 experts + 4 KiB sign tail
static_assert(KIMI_EXPERT_STRIDE_CS == kimi::moe_cs::kCompactStride &&
              KIMI_EXPERT_STRIDE_FULL == kimi::moe_cs::kFullStride &&
              KIMI_EXPERT_SCALES_FULL == kimi::moe_cs::kFullScalesBytes &&
              KIMI_EXPERT_CODES_BYTES == kimi::moe_cs::kCodesBytes && KIMI_EXPERTS == kimi::moe_cs::kExperts,
              "pack_v6 expert layout must match kimi_moe_compact_scales.h");
static constexpr uint32_t KIMI_SHARED_CODES_BYTES   = 8u * 56u * 4096u;  // 1,835,008 B
static constexpr uint32_t KIMI_SHARED_SCALES_BYTES  = (7168u + 1024u + 7168u + 1024u + 1024u + 7168u) * 2u;

// Header flags
static constexpr uint32_t PACK_V6_FLAG_EC_MXFP8        = 1u << 0;  // Dense weights stored as lossless EC-MXFP8
// Legacy in-process v0 compact scales (4 KiB records, sign bits as SEC_DENSE tensors): never servable, the bridge
// rejects it. Superseded by PACK_V6_FLAG_COMPACT_EXPERT_SCALES.
static constexpr uint32_t PACK_V6_FLAG_COMPACT_SCALES  = 1u << 1;
static constexpr uint32_t PACK_V6_FLAG_SHARDED_EMBED   = 1u << 2;  // embed_tokens row-sharded across TP6
static constexpr uint32_t PACK_V6_FLAG_SHARDED_ROUTED  = 1u << 3;  // down_proj, up_proj, router output-row sharded
static constexpr uint32_t PACK_V6_FLAG_COALESCED_WUV   = 1u << 4;  // MLA W_uv packed [H][L/2][D][2 BF16]
static constexpr uint32_t PACK_V6_FLAG_HAS_VOCAB       = 1u << 5;
static constexpr uint32_t PACK_V6_FLAG_HAS_DSPARK      = 1u << 6;
static constexpr uint32_t PACK_V6_FLAG_HAS_MOE         = 1u << 7;
// MoE layers use CompactExpertScales (kimi_moe_compact_scales.h): LAYOUT_MOE_CS_TP6 tensors of 896 x 1,035,520 B
// experts + a 4 KiB layer sign tail, header expert_stride_bytes = 1,035,520 and expert_scales_bytes = 3,328.
// Lossless: every kernel gives bit-identical results to the full layout. Packs without it load unchanged.
static constexpr uint32_t PACK_V6_FLAG_COMPACT_EXPERT_SCALES = 1u << 8;
static constexpr uint32_t PACK_V6_FLAG_HAS_VISION            = 1u << 9;  // Contains SEC_VISION (MoonViT-3D + patchmergerv2)
static constexpr uint32_t PACK_V6_FLAG_TP5_EXPERIMENT         = 1u << 10; // Requires explicit TP5 loader geometry
static constexpr uint32_t PACK_V6_FLAG_TP5_ROTATED_MOE        = 1u << 11; // MoE stride is in each tensor descriptor

// Special PackV6TensorDesc::layer_idx sentinels
static constexpr uint32_t PACK_V6_LAYER_VISION = 0xFFFFFFFDu;
static constexpr uint32_t PACK_V6_LAYER_VOCAB  = 0xFFFFFFFEu;
static constexpr uint32_t PACK_V6_LAYER_DSPARK = 0xFFFFFFFFu;

// Precision contract ID (fail-closed mismatch guard)
// Bit-exact IEEE/CUDA E4M3FN saturating round-to-nearest-even (e=15 m=0..6 finite up to 448.0),
// UE8M0 block=32 ceil-power-of-2 scales, exact F16 expert sign-XOR scale reconstruction.
static constexpr uint32_t PACK_V6_PRECISION_CONTRACT = 0x4B335031u;  // "K3P1"

enum PackV6SectionKind : uint32_t {
    SEC_VOCAB     = 0u,
    SEC_DENSE     = 1u,
    SEC_SHARED_K2 = 2u,
    SEC_MOE_K1P5  = 3u,
    SEC_DSPARK    = 4u,
    SEC_EMBED     = 5u,   // Dedicated monolithic VMM section for full [163840, 7168] embed_tokens
    SEC_TEXT_MAX  = 6u,   // Legacy PackV6Summary::section_bytes[] bound (preserves 80 B ABI)
    SEC_VISION    = 6u,   // Standalone BF16 MoonViT-3D vision tower + patchmergerv2 projector (168 tensors)
    SEC_MAX       = 7u,
};

enum PackV6Dtype : uint32_t {
    DTYPE_BF16         = 1u,
    DTYPE_F16          = 2u,
    DTYPE_F32          = 3u,
    DTYPE_I8           = 4u,
    DTYPE_U8           = 5u,
    DTYPE_MXFP8_L1_W   = 6u,   // L1 [N/8][K/64][8][64] E4M3FN
    DTYPE_MXFP8_SCALE  = 7u,   // [N][K/32] UE8M0
    DTYPE_EC_MXFP8     = 8u,   // Self-describing lossless Huffman EC-MXFP8 blob
    DTYPE_TRELLIS_K1P5 = 9u,   // Contiguous TP6 expert blob
    DTYPE_TRELLIS_K2   = 10u,  // Shared trellis_k2 codes
    DTYPE_SIGN_BITS    = 11u,  // 1-bit sign mask (1 = negative)
};

enum PackV6Layout : uint32_t {
    LAYOUT_ROW_MAJOR        = 0u,
    LAYOUT_L1_TILE_8X64     = 1u,
    LAYOUT_EC_MXFP8_BLOB    = 2u,
    LAYOUT_WUV_COALESCED    = 3u,  // [H=16][L/2=256][D=128][2 BF16]
    LAYOUT_MOE_COMPACT_TP6  = 4u,  // [E=896][gate|up|down_T|compact_4k_scales]
    LAYOUT_SHARED_K2_TP6    = 5u,  // [gate|up|down_T|f16_scales]
    LAYOUT_MOE_CS_TP6       = 6u,  // [E=896][gate|up|down_T|3,328 B CompactExpertScales record] + 4 KiB sign tail
    LAYOUT_MOE_FULL_TP5_PROBE = 7u,  // [E=896][gate|up|down_T|variable-width full F16 scales]
    LAYOUT_SHARED_K2_TP5_PROBE = 8u, // [gate|up|down_T|variable-width full F16 scales]
    LAYOUT_MOE_CS_TP5_PROBE = 9u,   // [E=896][gate|up|down_T|compact scales] + 4 KiB layer sign tail
};

// ============================================================================
// Exact TP6 Sharding Geometry Helpers (Row Ownership)
// ============================================================================
struct ShardRange {
    uint32_t row0 = 0;
    uint32_t rows = 0;
};

inline ShardRange tp6_vocab_shard(uint32_t rank) {
    // 4 * 27312 + 2 * 27296 = 163840
    return (rank < 4u) ? ShardRange{rank * 27312u, 27312u}
                       : ShardRange{4u * 27312u + (rank - 4u) * 27296u, 27296u};
}

inline ShardRange tp6_down_proj_shard(uint32_t rank) {
    // 4 * 608 + 2 * 576 = 3584 (exact 32-row CTA aligned)
    return (rank < 4u) ? ShardRange{rank * 608u, 608u}
                       : ShardRange{4u * 608u + (rank - 4u) * 576u, 576u};
}

inline ShardRange tp6_up_proj_shard(uint32_t rank) {
    // 2 * 1216 + 4 * 1184 = 7168 (exact 32-row CTA aligned)
    return (rank < 2u) ? ShardRange{rank * 1216u, 1216u}
                       : ShardRange{2u * 1216u + (rank - 2u) * 1184u, 1184u};
}

inline ShardRange tp6_router_shard(uint32_t rank) {
    // 4 * 150 + 2 * 148 = 896
    return (rank < 4u) ? ShardRange{rank * 150u, 150u}
                       : ShardRange{4u * 150u + (rank - 4u) * 148u, 148u};
}

// ============================================================================
// Compact Exact Expert Scale Layout (4,096 B per expert, bit-identical F16!)
// ============================================================================
struct alignas(64) CompactExpertScales {
    uint16_t gate_su_block[28];   // [0..56)     F16 block scales (28 x 128 = 3584)
    uint16_t up_su_block[28];     // [56..112)   F16 block scales
    uint16_t down_sv_block[28];   // [112..168)  F16 block scales
    uint8_t  pad0[88];            // [168..256)  zero pad to 256 B
    uint16_t gate_sv[512];        // [256..1280) F16 rank slice
    uint16_t up_sv[512];          // [1280..2304) F16 rank slice
    uint16_t down_su[512];        // [2304..3328) F16 rank slice
    uint8_t  pad1[768];           // [3328..4096) zero pad to 4 KiB
};
static_assert(sizeof(CompactExpertScales) == KIMI_EXPERT_SCALES_COMP,
              "CompactExpertScales must be exactly 4096 bytes");

// Reconstruct exact legacy 24,576 B (12,288 x F16) expert scale vector from compact scales + sign bitmasks.
// sign_bits[ch >> 3] & (1 << (ch & 7)): 1 iff sign[ch] == -1, 0 iff sign[ch] == +1.
inline void expand_compact_expert_scales(
    const CompactExpertScales& comp,
    const uint8_t* signs_in_bits,   // [448] bytes (3584 bits)
    const uint8_t* signs_out_bits,  // [448] bytes (3584 bits)
    uint16_t* dst_f16_12288)
{
    uint16_t* p = dst_f16_12288;
    // 1. gate_su[3584] = gate_su_block[b] XOR (sign_in_neg << 15)
    for (uint32_t b = 0; b < 28u; b++) {
        uint16_t sb = comp.gate_su_block[b];
        for (uint32_t c = 0; c < 128u; c++) {
            uint32_t ch = b * 128u + c;
            uint16_t flip = ((signs_in_bits[ch >> 3u] >> (ch & 7u)) & 1u) ? 0x8000u : 0x0000u;
            p[ch] = static_cast<uint16_t>(sb ^ flip);
        }
    }
    p += 3584u;
    // 2. gate_sv[512]
    std::memcpy(p, comp.gate_sv, 512u * 2u);
    p += 512u;
    // 3. up_su[3584]
    for (uint32_t b = 0; b < 28u; b++) {
        uint16_t sb = comp.up_su_block[b];
        for (uint32_t c = 0; c < 128u; c++) {
            uint32_t ch = b * 128u + c;
            uint16_t flip = ((signs_in_bits[ch >> 3u] >> (ch & 7u)) & 1u) ? 0x8000u : 0x0000u;
            p[ch] = static_cast<uint16_t>(sb ^ flip);
        }
    }
    p += 3584u;
    // 4. up_sv[512]
    std::memcpy(p, comp.up_sv, 512u * 2u);
    p += 512u;
    // 5. down_su[512]
    std::memcpy(p, comp.down_su, 512u * 2u);
    p += 512u;
    // 6. down_sv[3584]
    for (uint32_t b = 0; b < 28u; b++) {
        uint16_t sb = comp.down_sv_block[b];
        for (uint32_t c = 0; c < 128u; c++) {
            uint32_t ch = b * 128u + c;
            uint16_t flip = ((signs_out_bits[ch >> 3u] >> (ch & 7u)) & 1u) ? 0x8000u : 0x0000u;
            p[ch] = static_cast<uint16_t>(sb ^ flip);
        }
    }
}

// ============================================================================
// Binary Manifest Structures (POD, little-endian, fail-closed checksummed)
// ============================================================================
struct PackV6Header {
    uint64_t magic;
    uint32_t version;
    uint32_t precision_contract;
    uint32_t rank;
    uint32_t world_size;
    uint32_t start_layer;
    uint32_t num_layers;
    uint32_t total_model_layers;
    uint32_t flags;
    uint32_t num_sections;
    uint32_t num_tensors;
    uint64_t manifest_off;       // 4096
    uint64_t manifest_bytes;     // exact byte length of serialized manifest
    uint64_t manifest_xxh64;     // XXH64 over [manifest_off .. manifest_off + manifest_bytes)
    uint64_t total_file_bytes;   // 4096-aligned total file size
    uint32_t expert_stride_bytes;
    uint32_t expert_scales_bytes;
    uint64_t reserved[8];
    uint64_t header_xxh64;       // XXH64 over header bytes [0 .. offsetof(header_xxh64))
};
static_assert(sizeof(PackV6Header) == 160u, "PackV6Header binary layout must stay 160 bytes");
static_assert(sizeof(PackV6Header) <= PACK_V6_HEADER_BYTES, "PackV6Header must fit in 4 KiB");

struct PackV6SectionDesc {
    uint32_t kind;               // PackV6SectionKind
    uint32_t flags;
    uint64_t file_off;           // 2 MiB aligned in file
    uint64_t file_bytes;         // 4 KiB aligned on disk (O_DIRECT safe)
    uint64_t logical_bytes;      // Exact payload bytes (<= file_bytes)
    uint64_t xxh64;              // XXH64 over [file_off .. file_off + logical_bytes)
};
static_assert(sizeof(PackV6SectionDesc) == 40u, "PackV6SectionDesc binary layout must stay 40 bytes");

struct PackV6LayerMeta {
    uint32_t layer_idx;
    uint32_t is_mla;
    uint32_t is_dense_ffn;
    uint32_t has_moe;
    uint32_t down_row0;
    uint32_t down_rows;
    uint32_t up_row0;
    uint32_t up_rows;
    uint32_t router_row0;
    uint32_t router_rows;
    uint32_t dense_sec;
    uint32_t shared_sec;
    uint32_t moe_sec;
    uint32_t reserved;
    uint64_t dense_off;
    uint64_t dense_bytes;
    uint64_t shared_off;
    uint64_t shared_bytes;
    uint64_t moe_off;
    uint64_t moe_bytes;
};

struct PackV6TensorDesc {
    char     name[64];           // Null-terminated canonical tensor name
    uint32_t section_idx;        // Index into PackV6SectionDesc[]
    uint32_t dtype;              // PackV6Dtype
    uint32_t layout;             // PackV6Layout
    uint32_t layer_idx;          // 0..92, or 0xFFFFFFFE=VOCAB, 0xFFFFFFFF=DSPARK
    uint64_t offset_in_section;  // 256 B aligned within section
    uint64_t byte_len;           // Exact byte length
    uint32_t rank_row0;          // Global row start owned by this rank
    uint32_t rank_rows;          // Global row count owned by this rank
    uint32_t dims[4];            // Logical shape (unused dims = 0)
    uint64_t xxh64;              // XXH64 over tensor payload bytes
};
static_assert(sizeof(PackV6TensorDesc) == 128u, "PackV6TensorDesc binary layout must stay 128 bytes");

// Self-describing lossless EC-MXFP8 blob header inside a tensor payload
struct EcMxfp8BlobHdr {
    uint32_t magic;              // 0x38504D45 ("EMP8")
    uint32_t N;
    uint32_t K;
    uint32_t fixed_bytes;        // N * (K/64) * 36
    uint32_t exp_bytes;          // bitstream bytes including +16B tail pad
    uint32_t row_off_bytes;      // N * 4
    uint64_t reserved;
    uint8_t  lut[256];           // 8-bit canonical decode LUT: (sym << 4) | len
};
static_assert(sizeof(EcMxfp8BlobHdr) == 288, "EcMxfp8BlobHdr size check");
static constexpr uint32_t EC_MXFP8_MAGIC = 0x38504D45u;

// ============================================================================
// Deterministic Exact Math & Checksum Primitives
// ============================================================================
struct Xxh64Stream {
    uint64_t total_len = 0;
    uint64_t seed = 0;
    uint64_t v1 = 0, v2 = 0, v3 = 0, v4 = 0;
    uint8_t  mem[32]{};
    uint32_t memsize = 0;

    void reset(uint64_t s = 0ull);
    void update(const void* data, size_t len);
    uint64_t digest() const;
};

uint64_t xxh64(const void* data, size_t len, uint64_t seed = 0ull);

// Bit-exact IEEE-754 FP32 -> OCP E4M3FN saturating round-to-nearest-even (zero libm, mode-independent)
uint8_t f32_to_e4m3fn_exact(float v);

// Quantize BF16 [N, K] row-major -> L1 tile-packed MXFP8 E4M3FN + UE8M0 scales [N, K/32]
void quantize_bf16_to_l1_mxfp8_exact(
    const uint16_t* bf16_src, uint32_t N, uint32_t K,
    uint8_t* dst_l1_w, uint8_t* dst_scales);

// Encode BF16 [N, K] -> self-describing lossless EC-MXFP8 blob (bit-exact vs L1 MXFP8!)
bool quantize_bf16_to_ec_mxfp8_blob(
    const uint16_t* bf16_src, uint32_t N, uint32_t K,
    std::vector<uint8_t>& out_blob, double* out_avg_bpw = nullptr);

// Decode self-describing EC-MXFP8 blob -> L1 tile-packed MXFP8 E4M3FN + UE8M0 scales (100% bit-exact!)
bool decode_ec_mxfp8_blob_to_l1(
    const uint8_t* blob, size_t blob_bytes,
    uint8_t* dst_l1_w, uint8_t* dst_scales);

// Permute MLA kv_b_bf16 [16, 256, 512] -> w_uk [16, 128, 512] + coalesced w_uv [16][256][128][2 BF16]
void split_and_coalesce_mla_kvb(
    const uint16_t* kv_b_bf16,
    uint16_t* dst_w_uk,
    uint16_t* dst_w_uv_coalesced);

// ============================================================================
// Packer & Direct-to-VMM Fast Loader Public APIs
// ============================================================================
struct PackV6Options {
    std::string model_dir;          // Path to Kimi-K3.1-Pro-exlr8-k1p5
    std::string dspark_dir;         // Optional path to Kimi-K3.1-Pro-DSpark (empty = skip)
    std::string out_path;           // Output path for rank{r}.kimi
    uint32_t    rank           = 0;
    uint32_t    world_size     = KIMI_TP_WORLD;
    uint32_t    start_layer    = 0;
    uint32_t    num_layers     = KIMI_NUM_LAYERS;
    uint32_t    num_threads    = 8;
    bool        pack_vocab     = true;
    bool        pack_moe       = true;
    bool        use_ec_mxfp8   = false;
    // Legacy v0 4 KiB compact scales (PACK_V6_FLAG_COMPACT_SCALES, not servable; test_pack_v6 only). The servable
    // CompactExpertScales layout comes from compact_pack_v6() (kimi_pack_v6 --compact-scales, build/kimi_pack_compact).
    bool        compact_scales = false;
    bool        tp5_compact_expert_scales = false;
    bool        tp5_rotate_moe_shards = false;
    bool        sharded_embed  = false;  // Default false (full self-contained embed_tokens in SEC_EMBED)!
    bool        verbose        = true;
};

struct PackV6Summary {
    uint64_t total_file_bytes  = 0;
    uint64_t section_bytes[SEC_TEXT_MAX] = {};
    uint32_t num_tensors       = 0;
    double   elapsed_sec       = 0.0;
    double   avg_ec_bpw        = 0.0;
};
static_assert(sizeof(PackV6Summary) == 80u, "PackV6Summary ABI size must remain 80 bytes");

// Packs one TP6 rank shard into `opts.out_path` in a single streaming pass (zero page-cache bloat). The file is
// created or truncated and written in place, then fsynced; to keep an existing pack intact until the new one is
// complete, pass a staged path and publish it afterwards (kimi_pack_v6 does this with StagedFile).
bool pack_shard_v6(const PackV6Options& opts, PackV6Summary* out_summary = nullptr);

// 2 MiB HOST_NUMA VMM allocation handle (self-contained in pack_v6, RAII-safe).
// Supports both monolithic alloc() and pipelined chunked physical backing inside ONE contiguous VA!
// len == 0 with handle != 0: a slab its owner already unmapped but whose cuMemRelease failed (kimi_pack_bridge
// slab retirement); VmmBuf::free then only retries the release.
struct VmmSlab {
    size_t   off    = 0;
    size_t   len    = 0;
    uint64_t handle = 0;
};

struct VmmBuf {
    void*                ptr         = nullptr;
    size_t               bytes       = 0;
    size_t               alloc_bytes = 0;
    size_t               gran        = PACK_V6_HUGEPAGE_ALIGN;
    bool                 is_vmm      = false;
    std::vector<VmmSlab> slabs;

    VmmBuf() = default;
    ~VmmBuf() { free(); }
    VmmBuf(const VmmBuf&) = delete;
    VmmBuf& operator=(const VmmBuf&) = delete;
    VmmBuf(VmmBuf&& o) noexcept;
    VmmBuf& operator=(VmmBuf&& o) noexcept;

    bool alloc(size_t nbytes, bool allow_managed_fallback = false);
    bool reserve_va(size_t nbytes);
    bool map_slab(size_t offset, size_t len, VmmSlab& out_slab);
    void free();
};

enum class LoadIoMode : uint32_t {
    DIRECT_AUTO       = 0u,  // Probe direct O_DIRECT -> VMM; fall back to O_DIRECT bounce ring if needed
    DIRECT_VMM_ONLY   = 1u,  // Require direct O_DIRECT into VMM (fail if kernel rejects VMM VMA)
    DIRECT_BOUNCE     = 2u,  // Force O_DIRECT into bounded aligned bounce ring -> parallel memcpy into VMM
    BUFFERED_DONTNEED = 3u,  // Comparison baseline: pread + POSIX_FADV_DONTNEED
};

struct LoadV6Options {
    uint32_t   num_threads             = 4u;
    uint32_t   alloc_threads           = 4u;             // Parallel HOST_NUMA VMM slab creators
    size_t     chunk_bytes             = 8ull << 20;     // 8 MiB per O_DIRECT I/O op (4 KiB aligned)
    size_t     vmm_slab_bytes          = 128ull << 20;   // 128 MiB VMM physical slab granularity (peak e2e!)
    LoadIoMode io_mode                 = LoadIoMode::DIRECT_AUTO;
    bool       pipeline_alloc_and_hash = true;           // Overlap VMM alloc || O_DIRECT DMA || XXH64!
    bool       verify_checksums        = true;
    bool       verify_tensor_hashes    = false;          // Section hashes always verified when verify_checksums=true
    bool       allow_managed_fallback  = false;          // Strict HOST_NUMA VMM by default
    uint32_t   tp5_rank                = UINT32_MAX;     // Require a TP5 pack for this rank when specified
    uint32_t   tp5_layers              = 0u;             // Exact requested prefix starting at layer zero
    bool       metadata_only          = false;          // Validate metadata without mapping or hashing payloads
};

struct LoadV6Stats {
    uint64_t bytes_read         = 0;
    uint64_t logical_bytes      = 0;
    double   alloc_sec          = 0.0;  // Upfront alloc (0 when pipelined!)
    double   io_and_hash_sec    = 0.0;  // Pipeline (alloc+io+hash) or io+hash wall time
    double   total_sec          = 0.0;  // Full wall time (header+manifest+alloc+io+hash)
    double   effective_gbps     = 0.0;  // bytes_read / io_and_hash_sec
    double   total_gbps         = 0.0;  // bytes_read / total_sec (honest end-to-end boot BW!)
    bool     used_direct_vmm    = false;
    bool     used_direct_bounce = false;
    int64_t  mem_avail_before_kb = -1;
    int64_t  mem_avail_after_kb  = -1;
    int64_t  cached_before_kb    = -1;
    int64_t  cached_after_kb     = -1;
};

struct LoadedPackV6 {
    PackV6Header                   header{};
    std::vector<PackV6SectionDesc> sections;
    std::vector<PackV6LayerMeta>   layers;
    std::vector<PackV6TensorDesc>  tensors;
    std::vector<VmmBuf>            section_bufs;
    uint64_t                       tp5_common_xxh64 = 0u;  // Pack contract and replicated tensor descriptors

    const PackV6TensorDesc* find_tensor(const char* name) const;
    const void* tensor_ptr(const PackV6TensorDesc& t) const;
    const void* tensor_ptr(const char* name) const;
    void clear();
};

// Fail-closed direct-to-VMM loader for rank{r}.kimi.
bool load_pack_v6(const std::string& path,
                  const LoadV6Options& opts,
                  LoadedPackV6& out,
                  LoadV6Stats* stats = nullptr,
                  std::string* err_msg = nullptr);

// Reads /proc/meminfo MemAvailable & Cached (in KiB) on Linux; returns false on non-Linux.
bool read_proc_meminfo_kb(int64_t& mem_avail_kb, int64_t& cached_kb);

// ============================================================================
// Full -> CompactExpertScales streaming converter (build/kimi_pack_compact, kimi_pack_v6 --compact-scales)
// ============================================================================
struct CompactPackStats {
    uint64_t src_bytes        = 0;
    uint64_t dst_bytes        = 0;
    uint64_t moe_bytes_before = 0;   // SEC_MOE_K1P5 logical bytes
    uint64_t moe_bytes_after  = 0;
    uint32_t moe_layers       = 0;
    double   elapsed_sec      = 0.0;
};

// Owns one file descriptor; closes it on destruction.
class UniqueFd {
public:
    UniqueFd() = default;
    explicit UniqueFd(int fd) : fd_(fd) {}
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    ~UniqueFd() { reset(); }
    int  get() const { return fd_; }
    void reset(int fd = -1);
private:
    int fd_ = -1;
};

// A file this invocation created exclusively (mkstemp, mode 0600) in the directory of `dst`, named
// ".<dst name>.<tag>.XXXXXX". The destructor unlinks it unless it was published, and only while the name
// still refers to the inode this object created (a replaced name is never removed).
class StagedFile {
public:
    StagedFile() = default;
    StagedFile(const StagedFile&) = delete;
    StagedFile& operator=(const StagedFile&) = delete;
    ~StagedFile();
    bool create(const std::string& dst, const char* tag, std::string& why);
    int                fd() const { return fd_.get(); }
    const std::string& path() const { return path_; }
    // The path still names this object's inode.
    bool owns_path() const;
    // Path that reopens this inode even if the name changed (/proc/self/fd/N on Linux, else path()).
    std::string reopen_path() const;
    // Atomically publishes the staged inode as dst: link(2) fails with EEXIST instead of replacing an existing
    // dst. Then removes the staged name and fsyncs the directory. On failure dst is untouched.
    bool publish(const std::string& dst, std::string& why);
    // Atomically renames the staged file over dst (an existing dst is replaced only here, never truncated), then
    // fsyncs the directory. The staged data must already be on disk. Fails without touching dst if the staged
    // name no longer refers to this object's inode; also fails (dst already replaced) if the directory fsync fails.
    bool publish_replace(const std::string& dst, std::string& why);
private:
    bool prepare_publish(std::string& why);
    UniqueFd    fd_;
    std::string path_;
    uint64_t    dev_ = 0, ino_ = 0;
    bool        published_ = false;
};

// Fails (why set) if `path` exists, including as a dangling symlink.
bool path_absent(const std::string& path, std::string& why);

// Checks the staged pack before it is published (kimi_pack_compact --verify). `path` reopens the staged inode.
using CompactVerifyFn = bool (*)(const std::string& path, void* ctx, std::string& why);

// Streams a full-layout pack into a new CompactExpertScales pack at dst_path. Every source checksum is verified on
// the way (each section's XXH64 including SEC_MOE_K1P5, and each tensor's XXH64), every MoE layer must pass the
// bitwise sign verification (kimi::moe_cs::compact_layer, fail-closed), and the output gets fresh tensor /
// section / manifest / header XXH64s. Only SEC_MOE_K1P5 and the header / manifest change; every other section is
// copied byte for byte. The output is written to a unique staged file next to dst_path (StagedFile), checked by
// `verify` if given, and published with link(2), so an existing dst_path is never replaced and a failure leaves
// no file behind.
bool compact_pack_v6(const std::string& src_path, const std::string& dst_path,
                     CompactPackStats* stats = nullptr, std::string* err_msg = nullptr, bool verbose = true);
bool compact_pack_v6(const std::string& src_path, const std::string& dst_path, CompactPackStats* stats,
                     std::string* err_msg, bool verbose, CompactVerifyFn verify, void* verify_ctx);

// Read one routed layer of an experimental TP5 pack into host memory for a layer test.
// The header, manifest and selected layer payload must pass XXH64. A failed read leaves output untouched.
bool read_tp5_moe_layer(const std::string& path, uint32_t rank, uint32_t layer,
                        std::vector<uint8_t>& output, std::string& why, kimi::MoeLayout scales = kimi::MoeLayout::Full,
                        bool rotated = false);

struct PackedDenseLayer {
    PackV6LayerMeta meta{};
    std::vector<PackV6TensorDesc> tensors;
    std::vector<uint8_t> bytes;
};

// Bound an individual dense section to its layer descriptor for isolated forward tests.
// Tensor offsets returned in output are relative to the beginning of output.bytes.
bool read_pack_v6_dense_layer(const std::string& path, uint32_t world, uint32_t rank, uint32_t layer,
                              size_t max_bytes, PackedDenseLayer& output, std::string& why);

// Read the exact TP5 token-row slice into preallocated memory. Discard its contents
// on failure. Both the manifest and the complete embedding tensor are checksummed.
bool read_tp5_embedding_shard(const std::string& path, uint32_t rank,
                             void* output, size_t output_bytes, std::string& why);

}  // namespace kimi_v6
