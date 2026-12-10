#pragma once
// uu_union.cuh — union of the rows' selected committed keys, default (sort / merge / dedup) and bitmap forms.
// Included by src/engine_batch.cu and bench/test_uu_union.cu. Both forms write the same arrays with the same bytes:
// uu_unique_keys[0, U) ascending distinct keys, uu_owner_offs / uu_owner_cnts [8], uu_meta[0] = U and
// uu_meta[1] = busiest owner's keys, and every row's remap (index into the keys, or the untouched staged / invalid
// entry) with its count. Every later consumer (gather plans, the remote-KV cache plan, attention index translation)
// reads only these.
#include <stdint.h>
#include <cuda_runtime.h>
#include "kimi_fast.h"
#include "kimi_ctx_v6.h"
#include "sched_v7.h"
#include "sched_page.h"
#include "uu_bitmap.h"

namespace kimi {

// ============================================================================
// Self-Contained 0-Spill CUDA-Graph-Safe Unique-Union + Compact Selected-KV
// Key64 = (owner << 40) | (gp << 8) | off   -> global sort+dedup+owner partition!
// ============================================================================
__global__ __launch_bounds__(1024, 1)
void uu_build_and_sort_rows_kernel(
    const uint32_t* const* __restrict__ seq_gpages_ptrs,
    const uint32_t* __restrict__ seq_n_gp,
    const uint32_t* __restrict__ uu_row_seq,
    const uint32_t* __restrict__ uu_row_mode,   // 0 = DSA slots, 1 = contiguous [0..comm_len)
    const uint32_t* __restrict__ uu_row_comm,
    const uint32_t* __restrict__ d_in_slots,    // [num_uu_rows, slots_stride]
    const uint32_t* __restrict__ d_in_counts,   // [num_uu_rows]
    uint32_t slots_stride,
    uint32_t world_size,
    uint64_t* __restrict__ out_buf,             // [num_uu_rows, 2048]
    uint32_t* __restrict__ out_cnts,            // [num_uu_rows]
    uint32_t seq_dedup = 0u)
{
    uint32_t r   = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..1023 (2 keys/thread = 2048!)
    __shared__ uint64_t sm_keys[2048];
    __shared__ uint32_t sm_wtot[64];
    __shared__ uint32_t sm_wbase[64];
    __shared__ uint32_t sm_row_total;

    uint32_t si        = uu_row_seq[r];
    uint32_t mode      = uu_row_mode[r];
    if (mode >= 2u) {
        if (tid == 0u) out_cnts[r] = 0u;
        return;
    }
    uint32_t comm_len  = uu_row_comm[r];
    if (seq_dedup != 0u && mode == 1u && r > 0u &&
        uu_row_seq[r - 1u] == si && uu_row_mode[r - 1u] == 1u && uu_row_comm[r - 1u] == comm_len) {
        // Non-leader row of the same mode==1 sequence emits the exact same committed [0..comm_len) keys;
        // skipping its bitonic sort + merge + dedup preserves unique_keys bit-for-bit with zero graph recapture.
        if (tid == 0u) out_cnts[r] = 0u;
        return;
    }
    const uint32_t* gp_tbl = seq_gpages_ptrs[si];
    uint32_t n_gp      = seq_n_gp[si];
    uint32_t raw_cnt   = (mode == 0u) ? (d_in_counts ? d_in_counts[r] : slots_stride) : comm_len;
    if (raw_cnt > KIMI_IDX_KEEP) raw_cnt = KIMI_IDX_KEEP;

#pragma unroll
    for (uint32_t h = 0u; h < 2u; h++) {
        uint32_t k = h * 1024u + tid;
        uint64_t key = 0xFFFFFFFFFFFFFFFFull;
        if (k < raw_cnt && gp_tbl) {
            uint32_t lp = 0u, off = 0u;
            bool ok = false;
            if (mode == 0u) {
                uint32_t sv = d_in_slots[uint64_t(r) * slots_stride + k];
                if (sv != CTX_V6_INVALID_SLOT && (sv & CTX_V6_STAGED_BIT) == 0u) {
                    lp  = sv >> 8u;
                    off = sv & 255u;
                    ok  = true;
                }
            } else {
                lp  = k >> 8u;
                off = k & 255u;
                ok  = true;
            }
            if (ok && lp < n_gp) {
                uint32_t gp = gp_tbl[lp];
                if (gp != SCHED_INVALID_SLOT) {
                    uint32_t own = sched_page_owner(gp, lp, world_size);
                    key = (uint64_t(own) << 40u) | (uint64_t(gp) << 8u) | uint64_t(off);
                }
            }
        }
        sm_keys[k] = key;
    }
    __syncthreads();

    // Exact 2048-element SMEM Bitonic Sort (11 outer stages, 1024 compare-exchange pairs/step)
    for (uint32_t k = 2u; k <= 2048u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            uint32_t low  = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
            uint32_t high = low | j;
            bool asc      = ((low & k) == 0u);
            uint64_t a = sm_keys[low], b = sm_keys[high];
            if ((a > b) == asc) {
                sm_keys[low]  = b;
                sm_keys[high] = a;
            }
            __syncthreads();
        }
    }

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    bool     keep_arr[2];
    uint32_t loff_arr[2];
    uint64_t val_arr[2];
#pragma unroll
    for (uint32_t h = 0u; h < 2u; h++) {
        uint32_t i = h * 1024u + tid;
        uint64_t v = sm_keys[i];
        bool kp    = (v != 0xFFFFFFFFFFFFFFFFull) && (i == 0u || v != sm_keys[i - 1u]);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, kp);
        uint32_t l = __popc(m & ((1u << lane) - 1u));
        if (lane == 31u) sm_wtot[h * 32u + warp] = l + (kp ? 1u : 0u);
        keep_arr[h] = kp;
        loff_arr[h] = l;
        val_arr[h]  = v;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t s = 0u;
        for (uint32_t w = 0u; w < 64u; w++) {
            sm_wbase[w] = s;
            s += sm_wtot[w];
        }
        sm_row_total = s;
    }
    __syncthreads();

    uint64_t* dst = out_buf + uint64_t(r) * KIMI_IDX_KEEP;
#pragma unroll
    for (uint32_t h = 0u; h < 2u; h++) {
        if (keep_arr[h]) {
            dst[sm_wbase[h * 32u + warp] + loff_arr[h]] = val_arr[h];
        }
    }
    if (tid == 0u) out_cnts[r] = sm_row_total;
}

__global__ __launch_bounds__(256, 4)
void uu_merge_pairs_kernel(
    const uint64_t* __restrict__ buf_in,
    const uint32_t* __restrict__ cnt_in,
    uint64_t* __restrict__ buf_out,
    uint32_t* __restrict__ cnt_out,
    uint32_t num_rows,
    uint32_t stride)
{
    uint32_t p    = blockIdx.y;
    uint32_t idxA = p * 2u * stride;
    if (idxA >= num_rows) return;
    uint32_t idxB = idxA + stride;
    uint32_t nA   = cnt_in[idxA];
    uint32_t nB   = (idxB < num_rows) ? cnt_in[idxB] : 0u;
    uint32_t nTot = nA + nB;
    uint32_t k    = blockIdx.x * 256u + threadIdx.x;
    if (k == 0u) cnt_out[idxA] = nTot;
    if (k >= nTot) return;

    const uint64_t* A = buf_in  + uint64_t(idxA) * KIMI_IDX_KEEP;
    const uint64_t* B = buf_in  + uint64_t(idxB) * KIMI_IDX_KEEP;
    uint64_t*       O = buf_out + uint64_t(idxA) * KIMI_IDX_KEEP;
    if (nB == 0u) {
        O[k] = A[k];
        return;
    }
    if (nA == 0u) {
        O[k] = B[k];
        return;
    }

    uint32_t lo = (k > nB) ? (k - nB) : 0u;
    uint32_t hi = (k < nA) ? k : nA;
    uint32_t ia = lo;
    while (lo <= hi) {
        uint32_t mid = (lo + hi) >> 1u;
        uint32_t ib  = k - mid;
        if (mid > 0u && ib < nB && A[mid - 1u] > B[ib]) {
            hi = mid - 1u;
        } else if (ib > 0u && mid < nA && B[ib - 1u] > A[mid]) {
            lo = mid + 1u;
        } else {
            ia = mid;
            break;
        }
    }
    uint32_t ib = k - ia;
    bool pickA  = (ib >= nB) || (ia < nA && A[ia] <= B[ib]);
    O[k]        = pickA ? A[ia] : B[ib];
}

__global__ __launch_bounds__(256, 1)
void uu_dedup_owner_partition_kernel(
    const uint64_t* __restrict__ sorted_in,
    const uint32_t* __restrict__ total_cnt_ptr,
    uint32_t world_size,
    uint64_t* __restrict__ out_unique_keys,
    uint32_t* __restrict__ out_owner_offs,
    uint32_t* __restrict__ out_owner_cnts,
    uint32_t* __restrict__ out_meta)  // [0]=U, [1]=max_owner_cnt
{
    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t N    = *total_cnt_ptr;

    __shared__ uint32_t sm_wtot[8];
    __shared__ uint32_t sm_wbase[8];
    __shared__ uint32_t sm_running_u;
    __shared__ uint32_t sm_offs[8];
    __shared__ uint32_t sm_ends[8];
    if (tid == 0u) sm_running_u = 0u;
    if (tid < 8u) { sm_offs[tid] = 0xFFFFFFFFu; sm_ends[tid] = 0u; }
    __syncthreads();

    for (uint32_t base = 0u; base < N; base += 256u) {
        uint32_t idx  = base + tid;
        bool valid    = (idx < N);
        uint64_t val  = valid ? sorted_in[idx] : 0ull;
        bool keep     = valid && (idx == 0u || val != sorted_in[idx - 1u]);
        uint32_t m    = __ballot_sync(0xFFFFFFFFu, keep);
        uint32_t loff = __popc(m & ((1u << lane) - 1u));
        if (lane == 31u) sm_wtot[warp] = loff + (keep ? 1u : 0u);
        __syncthreads();
        if (tid == 0u) {
            uint32_t s = sm_running_u;
            for (uint32_t w = 0u; w < 8u; w++) { sm_wbase[w] = s; s += sm_wtot[w]; }
            sm_running_u = s;
        }
        __syncthreads();
        if (keep) out_unique_keys[sm_wbase[warp] + loff] = val;
        __syncthreads();
    }

    uint32_t U = sm_running_u;
    for (uint32_t u = tid; u < U; u += 256u) {
        uint32_t own = uint32_t(out_unique_keys[u] >> 40u);
        if (own < world_size) {
            if (u == 0u || uint32_t(out_unique_keys[u - 1u] >> 40u) != own) sm_offs[own] = u;
            if (u + 1u == U || uint32_t(out_unique_keys[u + 1u] >> 40u) != own) sm_ends[own] = u + 1u;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t max_own = 0u;
        for (uint32_t r = 0u; r < world_size; r++) {
            uint32_t cnt = (sm_offs[r] != 0xFFFFFFFFu && sm_ends[r] > sm_offs[r])
                ? (sm_ends[r] - sm_offs[r]) : 0u;
            out_owner_offs[r] = (cnt > 0u) ? sm_offs[r] : U;
            out_owner_cnts[r] = cnt;
            if (cnt > max_own) max_own = cnt;
        }
        for (uint32_t r = world_size; r < 8u; r++) {
            out_owner_offs[r] = U;
            out_owner_cnts[r] = 0u;
        }
        out_meta[0] = U;
        out_meta[1] = max_own;
    }
}

__global__ __launch_bounds__(256, 4)
void uu_remap_rows_kernel(
    const uint64_t* __restrict__ unique_keys,
    const uint32_t* __restrict__ uu_meta,
    const uint32_t* const* __restrict__ seq_gpages_ptrs,
    const uint32_t* __restrict__ seq_n_gp,
    const uint32_t* __restrict__ uu_row_seq,
    const uint32_t* __restrict__ uu_row_mode,
    const uint32_t* __restrict__ uu_row_comm,
    const uint32_t* __restrict__ row_start_per_seq, // nullable -> append causal staged [0..r_in_seq] for mode==1
    const uint32_t* __restrict__ d_in_slots,
    const uint32_t* __restrict__ d_in_counts,
    uint32_t in_stride,
    uint32_t world_size,
    uint32_t* __restrict__ out_remap_slots,        // [num_uu_rows, KIMI_IDX_KEEP]
    uint32_t* __restrict__ out_row_counts,         // [num_uu_rows]
    uint32_t row_base = 0u,
    const uint32_t* __restrict__ d_ancestor_mask = nullptr)
{
    uint32_t r        = blockIdx.x;
    uint32_t tid      = threadIdx.x;
    uint32_t si       = uu_row_seq[r];
    uint32_t mode     = uu_row_mode[r];
    if (mode >= 2u) {
        if (tid == 0u && out_row_counts) out_row_counts[r] = 0u;
        return;
    }
    uint32_t comm_len = uu_row_comm[r];
    const uint32_t* gp_tbl = seq_gpages_ptrs[si];
    uint32_t n_gp     = seq_n_gp[si];
    uint32_t U        = uu_meta[0];

    uint32_t r_in_seq   = (row_start_per_seq != nullptr) ? ((row_base + r) - row_start_per_seq[si]) : 0u;
    uint32_t amask      = (mode == 1u && d_ancestor_mask != nullptr) ? d_ancestor_mask[row_base + r] : 0u;
    uint32_t staged_add = 0u;
    if (mode == 1u && row_start_per_seq != nullptr) {
        staged_add = (amask != 0u) ? uint32_t(__popc(amask)) : (r_in_seq + 1u);
    }
    uint32_t raw_cnt  = (mode == 0u) ? (d_in_counts ? d_in_counts[r] : in_stride) : comm_len;
    if (raw_cnt + staged_add > KIMI_IDX_KEEP) raw_cnt = (KIMI_IDX_KEEP > staged_add) ? (KIMI_IDX_KEEP - staged_add) : 0u;
    uint32_t total_out = raw_cnt + staged_add;
    if (tid == 0u && out_row_counts) out_row_counts[r] = total_out;

    for (uint32_t k = tid; k < total_out; k += 256u) {
        uint32_t out_v = CTX_V6_INVALID_SLOT;
        if (k < raw_cnt) {
            if (mode == 0u) {
                uint32_t sv = d_in_slots[uint64_t(r) * in_stride + k];
                if (sv == CTX_V6_INVALID_SLOT || (sv & CTX_V6_STAGED_BIT) != 0u) {
                    out_v = sv;
                } else {
                    uint32_t lp  = sv >> 8u;
                    uint32_t off = sv & 255u;
                    if (lp < n_gp && gp_tbl && gp_tbl[lp] != SCHED_INVALID_SLOT && U > 0u) {
                        uint32_t gp   = gp_tbl[lp];
                        uint64_t key  = (uint64_t(sched_page_owner(gp, lp, world_size)) << 40u) | (uint64_t(gp) << 8u) | uint64_t(off);
                        uint32_t lo = 0u, hi = U;
                        while (lo < hi) {
                            uint32_t mid = (lo + hi) >> 1u;
                            uint64_t mv  = unique_keys[mid];
                            if (mv < key) lo = mid + 1u;
                            else hi = mid;
                        }
                        if (lo < U && unique_keys[lo] == key) out_v = lo;
                    }
                }
            } else {
                uint32_t lp  = k >> 8u;
                uint32_t off = k & 255u;
                if (lp < n_gp && gp_tbl && gp_tbl[lp] != SCHED_INVALID_SLOT && U > 0u) {
                    uint32_t gp   = gp_tbl[lp];
                    uint64_t key  = (uint64_t(sched_page_owner(gp, lp, world_size)) << 40u) | (uint64_t(gp) << 8u) | uint64_t(off);
                    uint32_t lo = 0u, hi = U;
                    while (lo < hi) {
                        uint32_t mid = (lo + hi) >> 1u;
                        uint64_t mv  = unique_keys[mid];
                        if (mv < key) lo = mid + 1u;
                        else hi = mid;
                    }
                    if (lo < U && unique_keys[lo] == key) out_v = lo;
                }
            }
        } else {
            if (amask != 0u) {
                uint32_t target_idx = k - raw_cnt;
                uint32_t m = amask;
                uint32_t bit = 0u;
                while (m != 0u) {
                    uint32_t b = uint32_t(__ffs(int(m)) - 1);
                    if (target_idx == 0u) { bit = b; break; }
                    m &= (m - 1u);
                    target_idx--;
                }
                out_v = CTX_V6_STAGED_BIT | bit;
            } else {
                out_v = CTX_V6_STAGED_BIT | (k - raw_cnt);
            }
        }
        out_remap_slots[uint64_t(r) * KIMI_IDX_KEEP + k] = out_v;
    }
}

#if KIMI_UNION_BITMAP || defined(KIMI_UU_UNION_FORMS)
// ============================================================================
// Bitmap form (KIMI_UNION_BITMAP, src/uu_bitmap.h): mark, compact, remap
// ============================================================================

// Page index of a key in the bitmap's key space; false for a page outside it.
__device__ __forceinline__ bool ubm_page(const ubm::View& b, uint32_t gp, uint32_t lp, uint32_t world, uint32_t* page) {
    const uint32_t own   = sched_page_owner(gp, lp, world);
    const uint32_t local = sched_page_local_index(gp, world);
    const bool     repl  = (gp & SCHED_PAGE_REPL_BIT) != 0u;
    *page = own * b.page_span + local;
    return own < b.owners && (repl ? (local >= b.repl_base && local < b.local_pages) : (local < b.repl_base));
}

// Exclusive block scan of one value per thread (blockDim.x == ubm::kThreads); *total = sum over the block.
__device__ __forceinline__ uint32_t ubm_block_excl_scan(uint32_t x, uint32_t* sm_warp, uint32_t* total) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    uint32_t incl = x;
#pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        const uint32_t y = __shfl_up_sync(0xFFFFFFFFu, incl, d);
        if (lane >= d) incl += y;
    }
    if (lane == 31u) sm_warp[warp] = incl;
    __syncthreads();
    uint32_t before = 0u, sum = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < ubm::kThreads / 32u; w++) {
        const uint32_t t = sm_warp[w];
        before += (w < warp) ? t : 0u;
        sum += t;
    }
    *total = sum;
    __syncthreads();
    return before + incl - x;
}

// One thread per row entry: the committed keys of uu_build_and_sort_rows_kernel set their bit; a newly set bit adds
// one to its chunk's counter (one atomic per chunk and warp).
__global__ __launch_bounds__(ubm::kThreads)
void ubm_mark_kernel(
    ubm::View b,
    const uint32_t* const* __restrict__ seq_gpages_ptrs,
    const uint32_t* __restrict__ seq_n_gp,
    const uint32_t* __restrict__ uu_row_seq,
    const uint32_t* __restrict__ uu_row_mode,
    const uint32_t* __restrict__ uu_row_comm,
    const uint32_t* __restrict__ d_in_slots,
    const uint32_t* __restrict__ d_in_counts,
    uint32_t slots_stride,
    uint32_t world_size,
    uint32_t seq_dedup)
{
    const uint32_t r = blockIdx.y, k = blockIdx.x * ubm::kThreads + threadIdx.x;
    const uint32_t si = uu_row_seq[r], mode = uu_row_mode[r];
    if (mode >= 2u) return;
    const uint32_t comm_len = uu_row_comm[r];
    if (seq_dedup != 0u && mode == 1u && r > 0u &&
        uu_row_seq[r - 1u] == si && uu_row_mode[r - 1u] == 1u && uu_row_comm[r - 1u] == comm_len) {
        return;  // the same committed [0..comm_len) keys as the previous row
    }
    const uint32_t* gp_tbl = seq_gpages_ptrs[si];
    const uint32_t n_gp = seq_n_gp[si];
    uint32_t raw_cnt = (mode == 0u) ? (d_in_counts ? d_in_counts[r] : slots_stride) : comm_len;
    if (raw_cnt > KIMI_IDX_KEEP) raw_cnt = KIMI_IDX_KEEP;
    bool fresh = false;
    uint32_t word = 0u;
    if (k < raw_cnt && gp_tbl) {
        uint32_t lp = k >> 8u, off = k & 255u;
        bool ok = (mode != 0u);
        if (mode == 0u) {
            const uint32_t sv = d_in_slots[uint64_t(r) * slots_stride + k];
            ok  = (sv != CTX_V6_INVALID_SLOT && (sv & CTX_V6_STAGED_BIT) == 0u);
            lp  = sv >> 8u;
            off = sv & 255u;
        }
        const uint32_t gp = (ok && lp < n_gp) ? gp_tbl[lp] : SCHED_INVALID_SLOT;
        uint32_t page = 0u;
        if (gp != SCHED_INVALID_SLOT && ubm_page(b, gp, lp, world_size, &page)) {
            word = page * ubm::kPageWords + (off >> 6u);
            const unsigned long long m = 1ull << (off & 63u);
            fresh = (atomicOr(&b.bits[word], m) & m) == 0ull;
        } else if (gp != SCHED_INVALID_SLOT) {
            atomicAdd(b.bad, 1u);
        }
    }
    const uint32_t chunk = fresh ? (word / ubm::kChunkWords) : 0xFFFFFFFFu;
    const uint32_t peers = __match_any_sync(0xFFFFFFFFu, chunk);
    if (fresh && (threadIdx.x & 31u) == uint32_t(__ffs(int(peers)) - 1)) {
        atomicAdd(&b.chunk_cnt[chunk], uint32_t(__popc(peers)));
    }
}

// Block 0 of the compaction: owner partition and uu_meta from the chunk counters (chunks never span two owners),
// with the values uu_dedup_owner_partition_kernel writes.
__device__ __forceinline__ void ubm_owner_meta(const ubm::View& b, uint32_t world_size, uint32_t n_chunks,
                                               uint32_t* sm_own, uint32_t* out_owner_offs,
                                               uint32_t* out_owner_cnts, uint32_t* out_meta) {
    const uint32_t tid = threadIdx.x, chunks_per_owner = b.page_span / ubm::kChunkPages;
    if (tid < ubm::kMaxOwners) sm_own[tid] = 0u;
    __syncthreads();
    for (uint32_t c = tid; c < n_chunks; c += ubm::kThreads) {
        const uint32_t cnt = b.chunk_cnt[c];
        if (cnt != 0u) atomicAdd(&sm_own[c / chunks_per_owner], cnt);
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t U = 0u;
        for (uint32_t r = 0u; r < world_size; r++) U += sm_own[r];
        uint32_t start = 0u, max_own = 0u;
        for (uint32_t r = 0u; r < ubm::kMaxOwners; r++) {
            const uint32_t cnt = (r < world_size) ? sm_own[r] : 0u;
            out_owner_offs[r] = (cnt > 0u) ? start : U;
            out_owner_cnts[r] = cnt;
            start += cnt;
            if (cnt > max_own) max_own = cnt;
        }
        out_meta[0] = U;
        out_meta[1] = max_own;
    }
}

// One CTA per chunk of 256 words, one word per thread. A chunk's first union index is the sum of the counters before
// it; its words' indices follow by a block scan of their popcounts. Each set bit becomes its key in ascending order;
// the consumed words are kept for the remap (snap, wbase) and cleared.
__global__ __launch_bounds__(ubm::kThreads)
void ubm_emit_kernel(
    ubm::View b,
    uint32_t world_size,
    uint64_t* __restrict__ out_unique_keys,
    uint32_t* __restrict__ out_owner_offs,
    uint32_t* __restrict__ out_owner_cnts,
    uint32_t* __restrict__ out_meta)
{
    __shared__ uint32_t sm_warp[ubm::kThreads / 32u];
    __shared__ uint32_t sm_own[ubm::kMaxOwners];
    const uint32_t c = blockIdx.x, tid = threadIdx.x;
    if (c == 0u) ubm_owner_meta(b, world_size, gridDim.x, sm_own, out_owner_offs, out_owner_cnts, out_meta);
    if (b.chunk_cnt[c] == 0u) return;
    uint32_t before = 0u;
    for (uint32_t i = tid; i < c; i += ubm::kThreads) before += b.chunk_cnt[i];
    uint32_t base = 0u, total = 0u;
    (void)ubm_block_excl_scan(before, sm_warp, &base);
    const uint32_t w = c * ubm::kChunkWords + tid;
    const unsigned long long v = b.bits[w];
    const uint32_t idx = base + ubm_block_excl_scan(uint32_t(__popcll(v)), sm_warp, &total);
    if (v == 0ull) return;
    b.snap[w]  = v;
    b.wbase[w] = idx;
    b.bits[w]  = 0ull;
    const uint32_t page  = w / ubm::kPageWords;
    const uint32_t own   = page / b.page_span;
    const uint32_t local = page - own * b.page_span;
    const uint32_t gp    = (local >= b.repl_base) ? (SCHED_PAGE_REPL_BIT | local) : (local * world_size + own);
    const uint64_t hi    = (uint64_t(own) << 40u) | (uint64_t(gp) << 8u) | uint64_t((w % ubm::kPageWords) * 64u);
    uint32_t i = idx;
    for (unsigned long long m = v; m != 0ull; m &= m - 1ull) {
        out_unique_keys[i++] = hi | uint64_t(__ffsll((long long)m) - 1);
    }
}

// Union index of a committed key: its word's first index plus the set bits below it (INVALID if not in the union).
__device__ __forceinline__ uint32_t ubm_lookup(const ubm::View& b, uint32_t gp, uint32_t lp, uint32_t off,
                                               uint32_t world_size) {
    uint32_t page = 0u;
    if (!ubm_page(b, gp, lp, world_size, &page)) return CTX_V6_INVALID_SLOT;
    const uint32_t w = page * ubm::kPageWords + (off >> 6u);
    const unsigned long long m = 1ull << (off & 63u);
    const unsigned long long v = b.snap[w];
    return ((v & m) != 0ull) ? (b.wbase[w] + uint32_t(__popcll(v & (m - 1ull)))) : CTX_V6_INVALID_SLOT;
}

// Staged entry k - raw_cnt of a row (as uu_remap_rows_kernel): the k-th ancestor bit, or the row's own prefix.
__device__ __forceinline__ uint32_t ubm_staged_entry(uint32_t amask, uint32_t target_idx) {
    if (amask == 0u) return CTX_V6_STAGED_BIT | target_idx;
    uint32_t m = amask, bit = 0u;
    while (m != 0u) {
        const uint32_t b = uint32_t(__ffs(int(m)) - 1);
        if (target_idx == 0u) { bit = b; break; }
        m &= (m - 1u);
        target_idx--;
    }
    return CTX_V6_STAGED_BIT | bit;
}

// uu_remap_rows_kernel with the bitmap lookup in place of the binary search. Block 0 also clears the chunk counters
// (the compaction, which reads all of them, has finished).
__global__ __launch_bounds__(256, 4)
void ubm_remap_rows_kernel(
    ubm::View b,
    uint32_t n_chunks,
    const uint32_t* const* __restrict__ seq_gpages_ptrs,
    const uint32_t* __restrict__ seq_n_gp,
    const uint32_t* __restrict__ uu_row_seq,
    const uint32_t* __restrict__ uu_row_mode,
    const uint32_t* __restrict__ uu_row_comm,
    const uint32_t* __restrict__ row_start_per_seq,
    const uint32_t* __restrict__ d_in_slots,
    const uint32_t* __restrict__ d_in_counts,
    uint32_t in_stride,
    uint32_t world_size,
    uint32_t* __restrict__ out_remap_slots,
    uint32_t* __restrict__ out_row_counts,
    uint32_t row_base,
    const uint32_t* __restrict__ d_ancestor_mask)
{
    const uint32_t r = blockIdx.x, tid = threadIdx.x;
    if (r == 0u) {
        for (uint32_t c = tid; c < n_chunks; c += blockDim.x) {
            if (b.chunk_cnt[c] != 0u) b.chunk_cnt[c] = 0u;
        }
    }
    const uint32_t si = uu_row_seq[r], mode = uu_row_mode[r];
    if (mode >= 2u) {
        if (tid == 0u && out_row_counts) out_row_counts[r] = 0u;
        return;
    }
    const uint32_t comm_len = uu_row_comm[r];
    const uint32_t* gp_tbl  = seq_gpages_ptrs[si];
    const uint32_t n_gp     = seq_n_gp[si];
    const uint32_t r_in_seq = (row_start_per_seq != nullptr) ? ((row_base + r) - row_start_per_seq[si]) : 0u;
    const uint32_t amask    = (mode == 1u && d_ancestor_mask != nullptr) ? d_ancestor_mask[row_base + r] : 0u;
    uint32_t staged_add = 0u;
    if (mode == 1u && row_start_per_seq != nullptr) {
        staged_add = (amask != 0u) ? uint32_t(__popc(amask)) : (r_in_seq + 1u);
    }
    uint32_t raw_cnt = (mode == 0u) ? (d_in_counts ? d_in_counts[r] : in_stride) : comm_len;
    if (raw_cnt + staged_add > KIMI_IDX_KEEP) raw_cnt = (KIMI_IDX_KEEP > staged_add) ? (KIMI_IDX_KEEP - staged_add) : 0u;
    const uint32_t total_out = raw_cnt + staged_add;
    if (tid == 0u && out_row_counts) out_row_counts[r] = total_out;

    for (uint32_t k = tid; k < total_out; k += 256u) {
        uint32_t out_v = CTX_V6_INVALID_SLOT;
        if (k < raw_cnt) {
            uint32_t lp = k >> 8u, off = k & 255u;
            bool committed = true;
            if (mode == 0u) {
                const uint32_t sv = d_in_slots[uint64_t(r) * in_stride + k];
                committed = (sv != CTX_V6_INVALID_SLOT && (sv & CTX_V6_STAGED_BIT) == 0u);
                out_v = committed ? CTX_V6_INVALID_SLOT : sv;
                lp  = sv >> 8u;
                off = sv & 255u;
            }
            if (committed && lp < n_gp && gp_tbl && gp_tbl[lp] != SCHED_INVALID_SLOT) {
                out_v = ubm_lookup(b, gp_tbl[lp], lp, off, world_size);
            }
        } else {
            out_v = ubm_staged_entry(amask, k - raw_cnt);
        }
        out_remap_slots[uint64_t(r) * KIMI_IDX_KEEP + k] = out_v;
    }
}

// One union's inputs and outputs (row arrays start at the wave's first row; remap / row_cnts likewise).
struct UuUnionIo {
    const uint32_t* const* seq_gpages;
    const uint32_t* seq_n_gp;
    const uint32_t* row_seq;
    const uint32_t* row_mode;
    const uint32_t* row_comm;
    const uint32_t* seq_row_starts;  // nullable: mode-1 rows append their staged prefix, equal rows mark once
    const uint32_t* in_slots;        // [n_rows, KIMI_IDX_KEEP]
    const uint32_t* in_counts;       // [n_rows], nullable
    const uint32_t* ancestor_mask;   // nullable
    uint32_t n_rows, row_base, world;
    uint64_t* keys;
    uint32_t* offs;
    uint32_t* cnts;
    uint32_t* meta;
    uint32_t* remap;
    uint32_t* row_cnts;
};

// Bitmap form: three launches whatever the row count.
inline void launch_uu_union_bitmap(const ubm::State& s, const UuUnionIo& io, cudaStream_t st) {
    const ubm::View& b = s.v;
    const uint32_t n_chunks = io.world * (b.page_span / ubm::kChunkPages);
    ubm_mark_kernel<<<dim3(KIMI_IDX_KEEP / ubm::kThreads, io.n_rows), ubm::kThreads, 0, st>>>(
        b, io.seq_gpages, io.seq_n_gp, io.row_seq, io.row_mode, io.row_comm, io.in_slots, io.in_counts,
        KIMI_IDX_KEEP, io.world, io.seq_row_starts != nullptr ? 1u : 0u);
    ubm_emit_kernel<<<n_chunks, ubm::kThreads, 0, st>>>(b, io.world, io.keys, io.offs, io.cnts, io.meta);
    ubm_remap_rows_kernel<<<io.n_rows, 256, 0, st>>>(
        b, n_chunks, io.seq_gpages, io.seq_n_gp, io.row_seq, io.row_mode, io.row_comm, io.seq_row_starts,
        io.in_slots, io.in_counts, KIMI_IDX_KEEP, io.world, io.remap, io.row_cnts, io.row_base, io.ancestor_mask);
}

// Default form, the launch sequence of KimiEngine::launch_uu_union (sort scratch: [16, 2048] keys and [16] counts
// per buffer).
inline void launch_uu_union_sort(const UuUnionIo& io, uint64_t* buf_a, uint32_t* cnt_a, uint64_t* buf_b,
                                 uint32_t* cnt_b, cudaStream_t st) {
    uu_build_and_sort_rows_kernel<<<io.n_rows, 1024, 0, st>>>(
        io.seq_gpages, io.seq_n_gp, io.row_seq, io.row_mode, io.row_comm, io.in_slots, io.in_counts, KIMI_IDX_KEEP,
        io.world, buf_a, cnt_a, io.seq_row_starts != nullptr);
    for (uint32_t stride = 1u; stride < io.n_rows; stride <<= 1u) {
        const uint32_t n_pairs = (io.n_rows + 2u * stride - 1u) / (2u * stride);
        const uint32_t max_out = ((io.n_rows < 2u * stride) ? io.n_rows : 2u * stride) * KIMI_IDX_KEEP;
        uu_merge_pairs_kernel<<<dim3((max_out + 255u) / 256u, n_pairs), 256, 0, st>>>(
            buf_a, cnt_a, buf_b, cnt_b, io.n_rows, stride);
        uint64_t* tb = buf_a; buf_a = buf_b; buf_b = tb;
        uint32_t* tc = cnt_a; cnt_a = cnt_b; cnt_b = tc;
    }
    uu_dedup_owner_partition_kernel<<<1, 256, 0, st>>>(buf_a, cnt_a, io.world, io.keys, io.offs, io.cnts, io.meta);
    uu_remap_rows_kernel<<<io.n_rows, 256, 0, st>>>(
        io.keys, io.meta, io.seq_gpages, io.seq_n_gp, io.row_seq, io.row_mode, io.row_comm, io.seq_row_starts,
        io.in_slots, io.in_counts, KIMI_IDX_KEEP, io.world, io.remap, io.row_cnts, io.row_base, io.ancestor_mask);
}
#endif

#if KIMI_UNION_BITMAP_CHECK
// Check build: block n_rows compares the keys and the owner / meta words, block r < n_rows row r's count and remap.
__device__ __forceinline__ void ubm_check_note(ubm::CheckCounters* chk, unsigned long long n, uint32_t what,
                                               uint32_t index) {
    if (n == 0ull) return;
    atomicAdd(&chk->mismatches, n);
    if (atomicCAS(&chk->first_what, 0u, what) == 0u) chk->first_index = index;
}

__global__ __launch_bounds__(256)
void ubm_check_kernel(ubm::CheckCounters* __restrict__ chk, UuUnionIo got, UuUnionIo ref)
{
    const uint32_t r = blockIdx.x, tid = threadIdx.x;
    unsigned long long bad = 0ull;
    uint32_t first = 0xFFFFFFFFu, what = 0u;
    if (r == got.n_rows) {
        const uint32_t U = got.meta[0], Ur = ref.meta[0];
        const uint32_t n = (U < Ur) ? U : Ur;
        for (uint32_t i = tid; i < n; i += blockDim.x) {
            if (got.keys[i] != ref.keys[i]) { bad++; if (i < first) { first = i; what = 1u; } }
        }
        if (tid < 2u && got.meta[tid] != ref.meta[tid]) { bad++; first = tid; what = 2u; }
        if (tid < ubm::kMaxOwners && (got.offs[tid] != ref.offs[tid] || got.cnts[tid] != ref.cnts[tid])) {
            bad++; first = 2u + tid; what = 2u;
        }
        if (tid == 0u) {
            atomicAdd(&chk->unions, 1ull);
            atomicAdd(&chk->keys, (unsigned long long)Ur);
        }
    } else {
        const uint32_t c = got.row_cnts[r], cr = ref.row_cnts[r];
        const uint32_t n = (c < cr) ? c : cr;
        if (tid == 0u && c != cr) { bad++; first = r; what = 3u; }
        for (uint32_t k = tid; k < n; k += blockDim.x) {
            if (got.remap[uint64_t(r) * KIMI_IDX_KEEP + k] != ref.remap[uint64_t(r) * KIMI_IDX_KEEP + k]) {
                bad++;
                if (what == 0u) { first = r * KIMI_IDX_KEEP + k; what = 4u; }
            }
        }
        if (tid == 0u) atomicAdd(&chk->entries, (unsigned long long)cr);
    }
    ubm_check_note(chk, bad, what, first);
}

// Check build: the default form into the reference arrays, then the comparison (before any consumer runs).
inline void launch_uu_union_check(const ubm::State& s, const UuUnionIo& io, uint64_t* buf_a, uint32_t* cnt_a,
                                  uint64_t* buf_b, uint32_t* cnt_b, uint32_t r0, cudaStream_t st) {
    UuUnionIo ref = io;
    ref.keys     = s.ref_keys;
    ref.offs     = s.ref_offs;
    ref.cnts     = s.ref_cnts;
    ref.meta     = s.ref_meta;
    ref.remap    = s.ref_remap + uint64_t(r0) * KIMI_IDX_KEEP;
    ref.row_cnts = s.ref_row_cnts + r0;
    launch_uu_union_sort(ref, buf_a, cnt_a, buf_b, cnt_b, st);
    ubm_check_kernel<<<io.n_rows + 1u, 256, 0, st>>>(s.check, io, ref);
}
#endif

}  // namespace kimi
