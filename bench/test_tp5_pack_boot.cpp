#include "kimi_pack_bridge.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const bool bad_payload = argc == 4 && std::strcmp(argv[3], "--bad-payload") == 0;
    const bool tp6 = argc == 4 && std::strcmp(argv[3], "--tp6") == 0;
    if ((argc != 3 && !bad_payload && !tp6) || (std::strcmp(argv[2], "0") != 0 && std::strcmp(argv[2], "4") != 0)) {
        std::fprintf(stderr, "usage: %s PACK_DIR RANK(0|4) [--bad-payload | --tp6]\n", argv[0]);
        return 2;
    }
    const uint32_t rank = argv[2][0] == '0' ? 0u : 4u;
    kimi::PackV6OwnedHandle* pack = nullptr;
    std::vector<kimi::LoadedLayer> layers;
    kimi::HostNumaBuf embed;
    kimi::LoadedDSpark draft;
    uint8_t *lm_w = nullptr, *lm_s = nullptr;
    __nv_bfloat16 *norm = nullptr, *res_norm = nullptr, *res_proj = nullptr;
    std::string path;
    const bool loaded = kimi::try_load_pack_v6_bridge(argv[1], rank, tp6 ? 6u : 5u, 4u, true, &pack, layers, embed,
        &lm_w, &lm_s, &norm, &res_norm, &res_proj, draft, &path);
    if (bad_payload) {
        if (!loaded && !pack && !path.empty() && layers.empty() && !embed.ptr && !lm_w && !draft.loaded) {
            std::puts("Rejected a corrupted TP5 payload without exposing weight pointers");
            return 0;
        }
        std::fprintf(stderr, "Corrupted TP5 payload was accepted or left partially bound\n");
    }

    constexpr size_t row_bytes = 7168u * sizeof(__nv_bfloat16);
    constexpr uint32_t rows = 32768u;
    constexpr size_t four = 896ull * 1035520u + 4096u;
    constexpr size_t five = 896ull * 1294336u + 4096u;
    const uint32_t shared_cols = rank == 0u ? 1280u : 1152u;
    const size_t shared = (rank == 0u ? 10u : 9u) * 56u * 4096u;
    const auto* token_table = static_cast<const uint16_t*>(embed.ptr);
    bool pass = !bad_payload && loaded && pack && kimi::pack_v6_manifest_hash(pack) && layers.size() == 4u &&
        token_table && lm_w && lm_s && norm && res_norm && res_proj && draft.loaded && draft.conf_w && draft.conf_b &&
        layers[0].is_dense_ffn &&
        !layers[0].moe_tp6_buf.ptr && layers[0].w_dense_down && layers[3].is_mla && layers[3].wuk_stride_rows == 128u;
    if (pass && tp6) {
        pass = !embed.borrowed && embed.bytes == 163840u * row_bytes && token_table[0] == 0x3f80u &&
            draft.local_kv_heads == 3u && draft.local_q_heads == 18u && draft.local_inter == 2432u;
        for (size_t i = 1u; i < layers.size(); ++i) {
            const auto& layer = layers[i];
            pass &= layer.moe_tp6_buf.borrowed && !layer.moe_rotated && layer.moe_layout == kimi::MoeLayout::Full &&
                layer.moe_tp6_buf.bytes == 896ull * 1056768u && layer.down_count == 608u &&
                layer.up_count == 1216u && layer.router_count == 150u;
        }
    } else if (pass) {
        pass = embed.borrowed && embed.bytes == rows * row_bytes && token_table[0] == 0x3f80u &&
            token_table[(rows - 1u) * 7168u] == 0xbf80u && layers[3].kv_b_bf16 && layers[3].wuv_packed &&
            draft.local_kv_heads == (rank == 0u ? 4u : 3u) && draft.local_q_heads == (rank == 0u ? 24u : 18u) &&
            draft.local_inter == (rank == 0u ? 2944u : 2816u);
        for (const auto& layer : layers) {
            if (layer.is_dense_ffn) continue;
            pass &= layer.moe_tp6_buf.borrowed && layer.moe_rotated && layer.moe_layout == kimi::MoeLayout::Compact &&
                layer.moe_tp6_buf.bytes == (rank == 0u && layer.layer_idx == 1u ? four : five) &&
                layer.shared_gate_k2 && layer.shared_up_k2 == layer.shared_gate_k2 + shared &&
                layer.shared_down_k2 == layer.shared_gate_k2 + 2u * shared &&
                layer.shared_scales == reinterpret_cast<const __half*>(layer.shared_gate_k2 + 3u * shared) &&
                layer.shared_k2_bytes == 3u * (shared + (7168u + shared_cols) * sizeof(__half)) &&
                layer.down_count == (rank == 0u ? 736u : 704u) && layer.up_count == (rank == 0u ? 1440u : 1408u) &&
                layer.router_count == (rank == 0u ? 180u : 178u);
        }
    }
    if (pass) {
        uint16_t from_device = 0u;
        pass &= cudaMemcpy(&from_device, token_table, sizeof(from_device), cudaMemcpyDeviceToHost) == cudaSuccess &&
                from_device == 0x3f80u;
    }
    pass &= embed.free() && !embed.ptr;
    for (auto& layer : layers) pass &= layer.moe_tp6_buf.free();
    draft.free();
    kimi::free_pack_v6_bridge(pack);

    if (pass && tp6) std::puts("TP6 bridge retained full expert records, vocabulary and draft geometry");
    else if (pass) std::printf("TP5 bridge rank %u bound four layers, rotated expert strides, shared MLP, borrowed vocabulary and draft\n", rank);
    else std::fprintf(stderr, "TP%u bridge loading or binding assertions failed\n", tp6 ? 6u : 5u);
    return pass ? 0 : 1;
}
