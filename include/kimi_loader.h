// kimi_loader.h — Direct O_DIRECT / POSIX_FADV_DONTNEED exlr8-v4 + DSpark Loader
// Streams directly into 2 MiB HOST_NUMA VMM (cuMemCreate) with zero OS page-cache bloat!
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string>
#include <unordered_map>
#include <vector>
#include "kimi_fast.h"
#include "kimi_moe_compact_scales.h"
#include "../dspark_tree/dspark_step_variants.h"

namespace kimi {

// 2 MiB HOST_NUMA VMM allocation (236 GB/s GPU read + ibv_reg_mr compatible!)
struct HostNumaBuf {
    void*    ptr = nullptr;
    size_t   bytes = 0;
    size_t   alloc_bytes = 0;
    bool     is_vmm = false;
    uint64_t vmm_handle = 0;  // CUmemGenericAllocationHandle
    bool     borrowed = false;  // Backed by a pack section owned by PackV6OwnedHandle

    bool alloc(size_t nbytes);
    cudaError_t alloc_cuda(size_t nbytes);
    bool free();
};

// Minimal safetensors header entry
struct StTensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

struct StFile {
    std::string path;
    int fd = -1;
    uint64_t data_base = 0;
    std::unordered_map<std::string, StTensor> tensors;

    StFile() = default;
    ~StFile() { close(); }
    StFile(const StFile&) = delete;
    StFile& operator=(const StFile&) = delete;

    bool open(const std::string& p);
    void close();
    // Reads byte range [rel_off, rel_off + len) with POSIX_FADV_DONTNEED to prevent page-cache bloat
    bool read_range(const StTensor& t, uint64_t rel_off, void* dst, size_t len) const;
    bool read_all(const std::string& name, std::vector<uint8_t>& out) const;
};

// Loaded TP6 per-layer weights on GPU/HOST_NUMA
struct LoadedLayer {
    uint32_t layer_idx = 0;
    bool is_mla = false;
    bool is_dense_ffn = false;

    // Norms & AttnRes (BF16 / FP32)
    __nv_bfloat16* attn_res_norm = nullptr;
    __nv_bfloat16* attn_res_proj = nullptr;
    __nv_bfloat16* input_ln      = nullptr;
    __nv_bfloat16* mlp_res_norm  = nullptr;
    __nv_bfloat16* mlp_res_proj  = nullptr;
    __nv_bfloat16* post_attn_ln  = nullptr;

    // KDA / MLA L1-tiled MXFP8 weights & scales
    uint8_t* w_qkvg = nullptr;   uint8_t* s_qkvg = nullptr;  // KDA [8192, 7168]
    uint8_t* w_fa   = nullptr;   uint8_t* s_fa   = nullptr;  // KDA [128, 7168]
    uint8_t* w_fb   = nullptr;   uint8_t* s_fb   = nullptr;  // KDA TP6 [2048, 128]
    uint8_t* w_b    = nullptr;   uint8_t* s_b    = nullptr;  // KDA TP6 [16, 7168]
    uint8_t* w_o    = nullptr;   uint8_t* s_o    = nullptr;  // [7168, 2048]
    __nv_bfloat16* conv_q = nullptr;  // [2048, 4]
    __nv_bfloat16* conv_k = nullptr;  // [2048, 4]
    __nv_bfloat16* conv_v = nullptr;  // [2048, 4]
    float* dt_bias = nullptr;         // [2048]
    float* a_log   = nullptr;         // [16]
    __nv_bfloat16* o_norm = nullptr;  // [128]

    // MLA-specific
    uint8_t* w_qa   = nullptr;   uint8_t* s_qa   = nullptr;  // [1536, 7168]
    __nv_bfloat16* q_norm = nullptr;                         // [1536]
    uint8_t* w_qb   = nullptr;   uint8_t* s_qb   = nullptr;  // TP6 [3072, 1536]
    uint8_t* w_kva  = nullptr;   uint8_t* s_kva  = nullptr;  // [576, 7168]
    __nv_bfloat16* kv_norm = nullptr;                        // [512]
    uint8_t* w_kvb  = nullptr;   uint8_t* s_kvb  = nullptr;  // TP6 [4096, 512]
    __nv_bfloat16*  kv_b_bf16    = nullptr;                  // Exact TP6 [16, wuk_stride_rows, 512] BF16 for absorbed W_uk
    __nv_bfloat162* wuv_packed   = nullptr;                  // Coalesced TP6 W_uv [16, 256, 128] bf16x2 (2 MiB, 331x faster!)
    uint32_t        wuk_stride_rows = 256u;                  // 256 for safetensors kv_b_bf16, 128 for pack_v6 w_uk!
    uint8_t* w_g    = nullptr;   uint8_t* s_g    = nullptr;  // TP6 [2048, 7168]
    // DSA Indexer
    uint8_t* w_idx_wq = nullptr; uint8_t* s_idx_wq = nullptr; // [4096, 1536]
    uint8_t* w_idx_wk = nullptr; uint8_t* s_idx_wk = nullptr; // [128, 7168]
    uint8_t* w_idx_w  = nullptr; uint8_t* s_idx_w  = nullptr; // [32, 7168]
    __nv_bfloat16* idx_knorm_w = nullptr;                     // [128]
    __nv_bfloat16* idx_knorm_b = nullptr;                     // [128]

    // Layer 0 Dense FFN (TP6: 33792 / 6 = 5632)
    uint8_t* w_dense_gate = nullptr; uint8_t* s_dense_gate = nullptr; // [5632, 7168]
    uint8_t* w_dense_up   = nullptr; uint8_t* s_dense_up   = nullptr; // [5632, 7168]
    uint8_t* w_dense_down = nullptr; uint8_t* s_dense_down = nullptr; // [7168, 5632]

    // MoE dense + router + routed_norm (TP6 output-row sharded when world_size == 6!)
    uint32_t       router_offset = 0;  uint32_t router_count = KIMI_EXPERTS;      // TP6: [150x4, 148x2]
    uint32_t       down_offset   = 0;  uint32_t down_count   = KIMI_ROUTED_HIDDEN;// TP6: [608x4, 576x2]
    uint32_t       up_offset     = 0;  uint32_t up_count     = KIMI_HIDDEN;       // TP6: [1216x2, 1184x4]
    __nv_bfloat16* w_router      = nullptr;  // [router_count, 7168]
    float*         router_bias   = nullptr;  // [router_count]
    size_t         router_w_bytes = 0, router_bias_bytes = 0;
    uint8_t*       w_down_proj   = nullptr;  uint8_t* s_down_proj = nullptr; // [down_count, 7168]
    uint8_t*       w_up_proj     = nullptr;  uint8_t* s_up_proj   = nullptr; // [up_count, 3584]
    __nv_bfloat16* routed_norm   = nullptr;  // [3584]

    // Contiguous TP6 MoE k1p5 blob: [896 * 1,056,768 B] = 946.9 MB/layer (MoeLayout::Full), or the lossless
    // CompactExpertScales layout [896 * 1,035,520 B + 4 KiB sign tail] = 927.8 MB/layer (MoeLayout::Compact).
    // Every MoE launcher takes moe_layout; both layouts give bit-identical results.
    HostNumaBuf moe_tp6_buf;
    MoeLayout   moe_layout = MoeLayout::Full;
    bool        moe_rotated = false;  // TP5 expert blocks are placed by layer index

    // Shared trellis_k2 MLP (TP6: 1024 cols): 3 * 1,835,008 B + F16 scales
    HostNumaBuf shared_k2_buf;
    size_t shared_k2_bytes = 0;
    uint8_t* shared_gate_k2 = nullptr;
    uint8_t* shared_up_k2   = nullptr;
    uint8_t* shared_down_k2 = nullptr;
    __half*  shared_scales  = nullptr;

    // Backing arena for all dense weights of this layer
    HostNumaBuf dense_buf;
};

// Loaded DSpark (5-layer Qwen3 drafter + Markov head + Confidence head)
struct LoadedDSparkLayer {
    __nv_bfloat16* input_ln = nullptr;
    __nv_bfloat16* post_ln  = nullptr;
    __nv_bfloat16* q_norm   = nullptr;  // [64]
    __nv_bfloat16* k_norm   = nullptr;  // [64]
    uint8_t* w_q = nullptr; uint8_t* s_q = nullptr;  // [6144, 7168] (or TP6 [1024, 7168])
    uint8_t* w_k = nullptr; uint8_t* s_k = nullptr;  // [1024, 7168]
    uint8_t* w_v = nullptr; uint8_t* s_v = nullptr;  // [1024, 7168]
    uint8_t* w_o = nullptr; uint8_t* s_o = nullptr;  // [7168, 6144]
    uint8_t* w_gate = nullptr; uint8_t* s_gate = nullptr;  // [14336, 7168]
    uint8_t* w_up   = nullptr; uint8_t* s_up   = nullptr;  // [14336, 7168]
    uint8_t* w_down = nullptr; uint8_t* s_down = nullptr;  // [7168, 14336]
};

struct LoadedDSpark {
    bool loaded = false;
    uint32_t tap_layers[5] = {76, 80, 84, 88, 92};
    uint32_t block_size = 7;
    uint32_t mask_token_id = 163839;
    // TP geometry (unsharded TP1 by default, or exact TP6 when loaded with world_size == 6!)
    uint32_t local_q_heads  = 96;
    uint32_t local_kv_heads = 16;
    uint32_t local_inter    = 14336;
    HostNumaBuf buf;        // safetensors path: w_fc, norms, confidence + Markov heads
    HostNumaBuf layer_buf;  // safetensors path: the 5 layers (freed once the draft context holds W6 copies)
    uint8_t*       w_fc = nullptr; uint8_t* s_fc = nullptr;  // [7168, 35840]
    __nv_bfloat16* hidden_norm = nullptr;                    // [7168]
    __nv_bfloat16* final_norm  = nullptr;                    // [7168]
    __nv_bfloat16* conf_w      = nullptr;                    // [7680]
    __nv_bfloat16* conf_b      = nullptr;                    // [1]
    __nv_bfloat16* markov_w1   = nullptr;                    // [163840, 512]
    __nv_bfloat16* markov_w2   = nullptr;                    // [163840, 512]
    LoadedDSparkLayer layers[5];
    // TP6-sharded fc (compact_head): w_fc / s_fc hold only global rows [fc_row0, fc_row0 + fc_rows).
    uint32_t fc_row0 = 0u;
    uint32_t fc_rows = 7168u;
    void*    head_dev = nullptr;        // compact_head: cudaMalloc arena holding every live head tensor
    uint64_t head_dev_bytes = 0ull;
#if KIMI_DSPARK_FC_W6A8
    // compact_head stored w_fc / s_fc as draft-only W6 tiles [fc_rows/8][560][384 B] + UE8M0 [fc_rows][1120].
    bool     fc_w6 = false;
#endif

    bool fc_sliced() const { return fc_rows != 7168u; }
    // w_fc / s_fc rows starting at global row `row` (fc_row0 <= row < fc_row0 + fc_rows; for W6 tiles row - fc_row0
    // is a multiple of 8).
#if KIMI_DSPARK_FC_W6A8
    const uint8_t* fc_w_rows(uint32_t row) const {
        return w_fc + uint64_t(row - fc_row0) * (fc_w6 ? 35840u / 4u * 3u : 35840u);
    }
#else
    const uint8_t* fc_w_rows(uint32_t row) const { return w_fc + uint64_t(row - fc_row0) * 35840u; }
#endif
    const uint8_t* fc_s_rows(uint32_t row) const { return s_fc + uint64_t(row - fc_row0) * (35840u / 32u); }
    // Copies global rows [row0, row0 + rows) of w_fc / s_fc, both norms, the confidence head and both Markov
    // matrices byte for byte into one cudaMalloc arena and repoints them there, so the original head storage (the
    // safetensors head arena `buf` or the pack's SEC_DSPARK slabs) can be released. The TP6-sharded projection
    // reads only those rows, so drafts stay bit-identical. Returns false with nothing changed on invalid rows, an
    // already compacted head or an allocation / copy failure. With KIMI_DSPARK_FC_W6A8 the w_fc / s_fc rows are
    // requantized to draft-only W6 tiles instead (launch_dspark_quant_w6: deterministic, so every rank holds the same
    // bytes for the same rows) and fc_w6 is set; E4M3 NaN bytes or reserved scales fail the compaction.
    bool compact_head(uint32_t row0, uint32_t rows);

    void free();
};

// Direct exlr8-v4 loader (zero extra disk usage; streams into 2 MiB HOST_NUMA VMM)
class Exlr8Loader {
public:
    Exlr8Loader(const std::string& model_dir, uint32_t rank, uint32_t world_size);

    // Loads one complete layer (dense + contiguous TP6 MoE + shared k2) with signs folded into F16 scales!
    bool load_layer(uint32_t layer_idx, LoadedLayer& out, bool load_moe = true);

    // 8-thread parallel streaming loader for all layers (bounded staging RAM, POSIX_FADV_DONTNEED)
    bool load_layers_parallel(std::vector<LoadedLayer>& out_layers, uint32_t num_layers,
                              uint32_t num_threads = 8u, bool load_moe = true);

    // Loads Kimi-K3.1-Pro-DSpark (5 Qwen3 draft layers + Markov head + Confidence head).
    // When world_size == 6, shards across TP6 (KV-head groups [3,3,3,3,2,2],
    // Q heads [18,18,18,18,12,12], inter [2432x4, 2304x2] — all multiples of 128!).
    static bool load_dspark(const std::string& dspark_dir, LoadedDSpark& out,
                            uint32_t rank = 0u, uint32_t world_size = 1u);

    // Loads dense/exlr8-vocab.safetensors (embed_tokens + sharded lm_head + final norm + output_attn_res)
    bool load_vocab(HostNumaBuf& embed_buf, HostNumaBuf& lm_head_buf,
                    uint8_t** out_lm_w, uint8_t** out_lm_s, __nv_bfloat16** out_final_norm,
                    __nv_bfloat16** out_res_norm = nullptr, __nv_bfloat16** out_res_proj = nullptr);

    // Quantize BF16 [N, K] row-major -> L1 tile-packed MXFP8 E4M3 + UE8M0 scales [N, K/32]
    static void quantize_bf16_to_l1_mxfp8(const uint16_t* bf16_src, uint32_t N, uint32_t K,
                                          uint8_t* dst_l1_w, uint8_t* dst_scales);

private:
    bool load_dense_weights(uint32_t layer_idx, LoadedLayer& out);
    std::string model_dir_;
    uint32_t rank_;
    uint32_t world_;
};

}  // namespace kimi
