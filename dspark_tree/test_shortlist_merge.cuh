#pragma once
#include "../src/dspark_shortlist.cuh"
#include "test_shortlist_cases.h"

namespace shortlist_test {
// Original wire layout, independent of the production accessor and Row.
struct LegacyRows {
    const CommV5DevMem& mem;
    uint64_t seq;
    unsigned row;

    __device__ const uint8_t* operator()(unsigned rk) const {
        const unsigned bank = 2 * COMM_V5_SLOT_AUX + unsigned(seq & 1);
        const uint8_t* base = rk == mem.rank
            ? mem.decode_send + size_t(COMM_V5_DECODE_SLOTS + bank) * COMM_V5_DECODE_SLOT_BYTES
            : mem.decode_recv + size_t(bank * COMM_V5_MAX_RANKS + rk) * COMM_V5_DECODE_SLOT_BYTES;
        return base + row * 2064u;
    }
};

__device__ float legacy_lse(LegacyRows rows) {
    float lses[kRanks], max_l = -1e30f;
    for (unsigned rk = 0; rk < rows.mem.ranks; rk++) {
        lses[rk] = *reinterpret_cast<const float*>(rows(rk) + 2048u);
        if (lses[rk] > max_l) max_l = lses[rk];
    }
    float s = 0.0f;
    for (unsigned rk = 0; rk < rows.mem.ranks; rk++) s += expf(lses[rk] - max_l);
    return max_l + logf(s);
}

struct Output {
    uint32_t ids[kCount];
    float vals[kCount], lse;
};
static_assert(sizeof(Output) == 2048 + 4);

template <bool Sorted>
__global__ __launch_bounds__(256, 2)
void select_received(CommV5DevMem mem, uint64_t seq, unsigned count, Output* out) {
    for (unsigned row = blockIdx.x; row < count; row += gridDim.x) {
        Entry e;
        if constexpr (Sorted) {
            RankRows rows{mem, COMM_V5_SLOT_AUX, seq, row};
            if (threadIdx.x == 0) out[row].lse = global_lse<COMM_V5_MAX_RANKS>(rows, mem.ranks);
            e = merge_sorted(rows, mem.ranks);
        } else {
            LegacyRows rows{mem, seq, row};
            if (threadIdx.x == 0) out[row].lse = legacy_lse(rows);
            e = winner_search<kRanks>(rows, mem.ranks);
        }
        out[row].ids[threadIdx.x] = e.id;
        out[row].vals[threadIdx.x] = e.score;
        __syncthreads();
    }
}

inline int upload(const CommV5DevMem& mem, unsigned parity, unsigned count, bool edge_cases) {
    std::vector<Row> wire(kRanks * count);
    for (unsigned r = 0; r < count; r++) {
        Lists shard = inputs(r + 17 * count + 311 * parity, edge_cases ? (r + count + parity) % 7 : 0);
        for (unsigned rk = 0; rk < kRanks; rk++) {
            Row& row = wire[rk * count + r];
            for (unsigned k = 0; k < kCount; k++) {
                row.ids[k] = shard[rk][k].id;
                row.vals[k] = shard[rk][k].score;
            }
            // Adding five exp(-17) terms after 1 rounds each away. Reversing the
            // additions preserves their sum, so the first row detects a reordered LSE.
            row.lse = (r == 0 && parity == 0) ? (rk == 0 ? 0.0f : -17.0f)
                : float(int(r) - 3 * int(rk) + int(parity)) * 0.375f;
        }
    }
    const unsigned bank = 2 * COMM_V5_SLOT_AUX + parity;
    for (unsigned rk = 0; rk < kRanks; ++rk) {
        auto* recv = mem.decode_recv + size_t(bank * COMM_V5_MAX_RANKS + rk) * COMM_V5_DECODE_SLOT_BYTES;
        auto* dst = recv;
        if (rk == mem.rank) {
            // The local contribution exists only in the send bank.
            CUDA_OK(cudaMemset(recv, 0, count * sizeof(Row)));
            dst = mem.decode_send + size_t(COMM_V5_DECODE_SLOTS + bank) * COMM_V5_DECODE_SLOT_BYTES;
        }
        CUDA_OK(cudaMemcpy(dst, wire.data() + rk * count, count * sizeof(Row), cudaMemcpyHostToDevice));
    }
    return 0;
}

inline int compare(const Output* ref, const Output* merged, unsigned count, unsigned grid) {
    std::vector<Output> a(count), b(count);
    size_t bytes = count * sizeof(Output);
    CUDA_OK(cudaMemcpy(a.data(), ref, bytes, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(b.data(), merged, bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(a.data(), b.data(), bytes) == 0) return 0;
    const auto* x = reinterpret_cast<const unsigned char*>(a.data());
    const auto* y = reinterpret_cast<const unsigned char*>(b.data());
    size_t i = 0;
    while (x[i] == y[i]) ++i;
    std::fprintf(stderr, "shortlist rows=%u grid=%u row=%zu byte=%zu ref=%02x merged=%02x\n",
                 count, grid, i / sizeof(Output), i % sizeof(Output), unsigned(x[i]), unsigned(y[i]));
    return 1;
}

template <bool Sorted>
int time_once(const CommV5DevMem& mem, uint64_t seq, unsigned count, Output* out,
              cudaEvent_t begin, cudaEvent_t end, float& us) {
    CUDA_OK(cudaEventRecord(begin));
    select_received<Sorted><<<count, kCount>>>(mem, seq, count, out);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaEventRecord(end));
    CUDA_OK(cudaEventSynchronize(end));
    float ms;
    CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
    us = ms * 1000.0f;
    return 0;
}

inline int run() {
    CommV5DevMem mem{};
    mem.ranks = kRanks;
    Output *ref, *merged;
    cudaEvent_t begin, end;
    constexpr unsigned max_rows = KIMI_MAX_DECODE_M;
    static_assert(kRanks == COMM_V5_MAX_RANKS && max_rows * sizeof(Row) <= COMM_V5_DECODE_SLOT_BYTES);
    const size_t bank_bytes = size_t(COMM_V5_DECODE_SLOT_BYTES);
    const size_t send_bytes = (COMM_V5_DECODE_SLOTS + COMM_V5_DECODE_GSLOTS) * bank_bytes;
    const size_t recv_bytes = COMM_V5_DECODE_GSLOTS * kRanks * bank_bytes;
    CUDA_OK(cudaMalloc(&mem.decode_send, send_bytes));
    CUDA_OK(cudaMalloc(&mem.decode_recv, recv_bytes));
    CUDA_OK(cudaMemset(mem.decode_send, 0, send_bytes));
    CUDA_OK(cudaMemset(mem.decode_recv, 0, recv_bytes));
    CUDA_OK(cudaMalloc(&ref, max_rows * sizeof(Output)));
    CUDA_OK(cudaMalloc(&merged, max_rows * sizeof(Output)));
    CUDA_OK(cudaEventCreate(&begin));
    CUDA_OK(cudaEventCreate(&end));
    for (unsigned count = 1; count <= max_rows; count++) {
        mem.rank = (count - 1) % kRanks;
        for (unsigned parity = 0; parity < 2; ++parity) {
            if (upload(mem, parity, count, true)) return 2;
        }
        // Both banks are populated before either is read. A capped grid reuses CTA scratch.
        for (uint64_t seq = 18; seq <= 19; ++seq) {
            CUDA_OK(cudaMemset(ref, 0x55, count * sizeof(Output)));
            CUDA_OK(cudaMemset(merged, 0xaa, count * sizeof(Output)));
            select_received<false><<<1, kCount>>>(mem, seq, count, ref);
            CUDA_OK(cudaGetLastError());
            select_received<true><<<1, kCount>>>(mem, seq, count, merged);
            CUDA_OK(cudaGetLastError());
            if (compare(ref, merged, count, 1)) return 1;
        }

        const uint64_t seq = 20 + (count & 1);
        if (upload(mem, seq & 1, count, false)) return 2;
        std::array<float, 15> old_us, new_us;
        for (int i = -3; i < 15; i++) {
            float a, b;
            if (i % 2 == 0 && time_once<false>(mem, seq, count, ref, begin, end, a)) return 2;
            if (time_once<true>(mem, seq, count, merged, begin, end, b)) return 2;
            if (i % 2 != 0 && time_once<false>(mem, seq, count, ref, begin, end, a)) return 2;
            if (i >= 0) { old_us[i] = a; new_us[i] = b; }
        }
        if (compare(ref, merged, count, count)) return 1;
        std::sort(old_us.begin(), old_us.end());
        std::sort(new_us.begin(), new_us.end());
        std::printf("shortlist rows=%u parity=PASS winner_us=%.2f merge_us=%.2f saved_us=%.2f\n",
                    count, old_us[7], new_us[7], old_us[7] - new_us[7]);
    }
    CUDA_OK(cudaEventDestroy(begin));
    CUDA_OK(cudaEventDestroy(end));
    CUDA_OK(cudaFree(mem.decode_send));
    CUDA_OK(cudaFree(mem.decode_recv));
    CUDA_OK(cudaFree(ref));
    CUDA_OK(cudaFree(merged));
    return 0;
}
}  // namespace shortlist_test
