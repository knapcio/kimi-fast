#include "kimi_pack_v6.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: test_tp5_embedding_shard PACK [--corrupt]\n");
        return 2;
    }

    constexpr uint32_t rows = 32768u;
    constexpr uint32_t cols = 7168u;
    constexpr size_t bytes = size_t(rows) * cols * sizeof(uint16_t);
    std::vector<uint16_t> embedding(size_t(rows) * cols);
    std::string why;
    if (argc == 3 && std::strcmp(argv[2], "--corrupt") == 0) {
        if (kimi_v6::read_tp5_embedding_shard(argv[1], 4u, embedding.data(), bytes, why) ||
            why != "embedding read or XXH64 check failed") {
            std::fprintf(stderr, "damaged embedding was not rejected by the payload check: %s\n", why.c_str());
            return 1;
        }
        std::puts("Rejected a corrupt embedding payload");
        return 0;
    }
    if (kimi_v6::read_tp5_embedding_shard(argv[1], 3u, embedding.data(), bytes, why) ||
        kimi_v6::read_tp5_embedding_shard(argv[1], 4u, embedding.data(), bytes - 2u, why)) {
        std::fprintf(stderr, "wrong rank or short buffer was accepted\n");
        return 1;
    }
    if (!kimi_v6::read_tp5_embedding_shard(argv[1], 4u, embedding.data(), bytes, why)) {
        std::fprintf(stderr, "%s\n", why.c_str());
        return 1;
    }
    if (embedding.front() != 0x3f80u || embedding[size_t(rows - 1u) * cols] != 0xbf80u) {
        std::fprintf(stderr, "embedding boundaries differ from the expected fixture\n");
        return 1;
    }
    std::printf("Read and verified %zu bytes of one TP5 shard, with no full embedding allocation\n", bytes);
}
