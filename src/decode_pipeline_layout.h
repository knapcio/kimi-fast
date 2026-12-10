#pragma once
#include <cstdint>

namespace kimi {

// A rank computes kv_cols columns starting at kv_begin. The V7 layout requires
// whole 128-column panels or its complete 64-column tail. The two tail owners
// each publish half, keeping the GEMV segment list and gather size uniform.
struct MlaInputShard {
    static constexpr uint32_t qa_cols = 256;
    static constexpr uint32_t max_packet_cols = qa_cols + 128;
    uint32_t kv_begin, kv_cols, copy_begin, copy_count, packet_cols;

#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr MlaInputShard for_rank(uint32_t rank, bool v7) {
        if (!v7) return {96u * rank, 96u, 0u, 96u, qa_cols + 96u};
        if (rank < 4u) return {128u * rank, 128u, 0u, 128u, max_packet_cols};
        return {512u, 64u, (rank - 4u) * 32u, 32u, max_packet_cols};
    }
};

// Every rank contributes one row to a bytewise AND, filling the other rows with ones.
struct PipelineCheckVote {
    unsigned long long valid;
    unsigned long long mismatches[3];

    static bool summarize(const PipelineCheckVote* votes, uint32_t ranks, unsigned long long (&totals)[3]) {
        bool ok = true;
        for (uint32_t r = 0; r < ranks; ++r) {
            if (votes[r].valid != 1) ok = false;
            for (int i = 0; i < 3; ++i) {
                totals[i] += votes[r].mismatches[i];
                if (votes[r].mismatches[i]) ok = false;
            }
        }
        return ok;
    }
};
}
