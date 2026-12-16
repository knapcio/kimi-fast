// kimi_comm_v5.h — Next-Gen 6x DGX Spark Dual-Rail CX-7 IB-Verbs Collective Engine
// Self-contained C17/C++17/CUDA ABI for libkimi_comm_v5.a:
//   - Per-QP SQ credit & signaling on every peer QP (0..world-1) with idle tail flush
//   - Full 64-bit (epoch, seq) end-to-end with exact wrap-safe sequence & ring protocols
//   - Double-buffered decode receive parity (seq & 1) preventing fast-rank overwrite races
//   - Strict 2 MiB HOST_NUMA VMM allocation (no silent managed fallback)
//   - Split-phase zero-SM-hold decode AllReduce + fused FP32 Wait+RMSNorm
//   - Single-shot ragged down_proj + full-precision Top-16 router AllGather
//   - 3x-traffic-cut Prefill Ordered Owner-Reduce / AllGather (exact rank 0..5 order)
//
// Lifetime & Concurrency Contract:
//   - Device buffer addresses in CommV5DevMem stay fixed until kimi_comm_v5_shutdown().
//   - Callers must quiesce active collectives & stop replaying CUDA Graphs BEFORE calling
//     kimi_comm_v5_shutdown() (or call kimi_comm_v5_inject_error() first for immediate abort).
//   - Each logical slot (decode 0..5, prefill 0..7) must be owned by at most one stream at
//     a time; when using multiple concurrent streams on distinct slots, submit sends before
//     blocking waits so waiting CTAs cannot starve unstarted sends on the same GPU.
//   - On any transport/protocol fault, kernels fail-stop and record the initiating error
//     readable via kimi_comm_v5_get_error() (and kimi_comm_v5_sim_get_error()).
//   - Asynchronous CUDA kernel execution faults surface via standard CUDA stream sync;
//     host-launch and protocol/RDMA faults surface via kimi_comm_v5_get_error().
#ifndef KIMI_COMM_V5_H
#define KIMI_COMM_V5_H

#include "../include/kimi_vision_switch.h"
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#if defined(__cplusplus) || defined(__CUDACC__)
#include <cuda_bf16.h>
typedef __nv_bfloat16 comm_v5_bf16_t;
#define COMM_V5_ALIGN64 alignas(64)
#else
#include <stdalign.h>
typedef uint16_t comm_v5_bf16_t;
#define COMM_V5_ALIGN64 _Alignas(64)
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Constants & Status Codes
// ============================================================================
#define COMM_V5_MAX_RANKS            6u
#define COMM_V5_RAILS                2u
#define COMM_V5_DECODE_SLOTS         6u
#define COMM_V5_DECODE_PARITIES      2u
#define COMM_V5_PREFILL_SLOTS        8u
// 6 decode slots x 2 parities (0..11) + 8 prefill slots x 2 phases (12..27) = 28 disjoint slots
#define COMM_V5_DECODE_GSLOTS        (COMM_V5_DECODE_SLOTS * COMM_V5_DECODE_PARITIES)
#define COMM_V5_TOTAL_SLOTS          (COMM_V5_DECODE_GSLOTS + COMM_V5_PREFILL_SLOTS * 2u)
#define COMM_V5_SLOT_DONE_STRIDE     32u                  // 4 disjoint 64B cachelines per rail (28 slots <= 32)
#define COMM_V5_RING_CAP             64u
#define COMM_V5_DECODE_SLOT_BYTES    (704u * 1024u)       // Covers M=16 x 10752 FP32 (688,128 B)
// Rows one decode slot carries: routed c_ms stages [rows, 3584] FP32 (50 rows); shared-owner
// c_aux stages all six owner slices, [rows, 7168] FP32 (25 rows).
#define COMM_V5_MS_ROUTED_SLOT_ROWS  (COMM_V5_DECODE_SLOT_BYTES / (3584u * 4u))
#define COMM_V5_AUX_SHARED_SLOT_ROWS (COMM_V5_DECODE_SLOT_BYTES / (7168u * 4u))
// --turbo BF16-wire routed c_ms limits (compile time, default 1; make EXTRA_CXXFLAGS=-DKIMI_TURBO_CMS_WIDE=0 for 0).
// 0: at most 16 rows per call on min(rows, 4) CTAs. 1: up to one decode slot of BF16 rows (100: the payload bound the
// proxy enforces, bytes <= COMM_V5_DECODE_SLOT_BYTES, and the size of each peer's receive bank) on the FP32 routed
// c_ms grid; every output byte is the same for any rows per call and any grid.
#ifndef KIMI_TURBO_CMS_WIDE
#define KIMI_TURBO_CMS_WIDE 1
#endif
#if !(KIMI_TURBO_CMS_WIDE == 0 || KIMI_TURBO_CMS_WIDE == 1)
#error "KIMI_TURBO_CMS_WIDE must be 0 or 1"
#endif
#define COMM_V5_MS_ROUTED_BF16_SLOT_ROWS (COMM_V5_DECODE_SLOT_BYTES / (3584u * 2u))
#if KIMI_TURBO_CMS_WIDE
#define COMM_V5_MS_BF16W_MAX_ROWS COMM_V5_MS_ROUTED_BF16_SLOT_ROWS
#else
#define COMM_V5_MS_BF16W_MAX_ROWS 16u
#endif
#define COMM_V5_DEFAULT_PREFILL_PEER (4u << 20u)          // 4 MiB default per (slot, peer) slice (KIMI_COMM_V5_PREFILL_PEER_MB=4..16)
#define COMM_V5_DEFAULT_SINGLE_RAIL  12288u               // <= 12 KiB uses 1 rail (c_dr 8.4 KB on 1 rail; c_up 14.6 KB on 2 rails)
#define COMM_V5_ROUTER_TOP_K         16u
#define COMM_V5_HUGEPAGE_ALIGN       (2ull * 1024ull * 1024ull)
// WorkItem::flags bit1: decode payload staged in parity-buffered bank [COMM_V5_DECODE_SLOTS + gslot]
#define COMM_V5_WFLAG_DEC_PARITY_SEND (1u << 1u)
#define COMM_V5_TRACE_CAP            2048u

typedef enum CommV5Status {
    COMM_V5_OK                 = 0,
    COMM_V5_ERR_INVALID_ARG    = -1,
    COMM_V5_ERR_ALLOC          = -2,
    COMM_V5_ERR_IBV_INIT       = -3,
    COMM_V5_ERR_TCP_BOOTSTRAP  = -4,
    COMM_V5_ERR_IBV_POST       = -5,
    COMM_V5_ERR_IBV_WC         = -6,
    COMM_V5_ERR_GPU_OVERFLOW   = -7,
    COMM_V5_ERR_GPU_TIMEOUT    = -8,
    COMM_V5_ERR_EPOCH_MISMATCH = -9,
    COMM_V5_ERR_INJECTED       = -10,
    COMM_V5_ERR_CUDA           = -11,
    COMM_V5_ERR_STOPPED        = -12
} CommV5Status;

typedef enum CommV5Op {
    COMM_V5_OP_NONE            = 0u,
    COMM_V5_OP_ALLREDUCE       = 1u,  // Full-mesh 1-shot AllReduce (decode pool)
    COMM_V5_OP_ALLGATHER_RAG   = 2u,  // Ragged AllGather (down_proj + router Top-16)
    COMM_V5_OP_PREFILL_SCATTER  = 3u,  // Per-owner token-row scatter (prefill pool)
    COMM_V5_OP_PREFILL_GATHER   = 4u,  // Owner broadcast of reduced rows (prefill pool)
    COMM_V5_OP_ALLGATHER_BULK   = 5u,  // 1-phase bulk AllGather over prefill pool (variable per-rank bytes)
    COMM_V5_OP_PREFILL_COL_SCAT = 6u,  // Per-owner column-slice scatter (prefill Breakthrough A)
    COMM_V5_OP_DECODE_MS_OWNER  = 7u   // Decode MoE+Shared hybrid owner reduce (shared->owner, routed->all)
} CommV5Op;

// Explicit non-aliasing logical decode slot IDs for all 5 Kimi decode collective roles (+ aux)
typedef enum CommV5DecodeSlot {
    COMM_V5_SLOT_ATTN_AR        = 0u,  // Attention output AllReduce
    COMM_V5_SLOT_DOWN_ROUTER_AG = 1u,  // Bundled ragged down_proj + 3-field router AllGather
    COMM_V5_SLOT_MOE_SHARED_AR  = 2u,  // MoE + shared MLP FP32 AllReduce (+ fused RMSNorm)
    COMM_V5_SLOT_UP_AG          = 3u,  // Output-row up_proj AllGather
    COMM_V5_SLOT_ARGMAX_AG      = 4u,  // Distributed LM-head argmax / logits AllGather
    COMM_V5_SLOT_AUX            = 5u   // Auxiliary / staging decode slot
} CommV5DecodeSlot;

// ============================================================================
// Control Plane Structures (exact 64-byte cacheline alignment)
// ============================================================================
typedef struct CommV5RouterCand {
    float    biased;  // Selection score (sigmoid + expert bias)
    float    sig;     // Uncorrected sigmoid weight (used for Kimi gate normalization!)
    uint32_t id;      // Global expert ID
} CommV5RouterCand;

typedef struct CommV5DownRouterDesc {
    uint32_t down_cols[COMM_V5_MAX_RANKS];   // Per-rank down_proj columns (e.g. 608/576)
    uint32_t down_offs[COMM_V5_MAX_RANKS];   // Non-overlapping column offset per rank
    uint32_t total_down_cols;                // Sum of down_cols (e.g. 3584)
    uint32_t top_k;                          // 0 = default COMM_V5_ROUTER_TOP_K (16); else 1..16
    float    route_scale;                    // Gate normalization scale (0.0f -> 1.0f; Kimi-K3.1-Pro uses 1.0f)
} CommV5DownRouterDesc;

typedef struct CommV5ColSliceDesc {
    uint32_t col_offs[COMM_V5_MAX_RANKS];    // Non-overlapping column offset per rank
    uint32_t col_cnts[COMM_V5_MAX_RANKS];    // Per-rank column count (e.g. 1216x2, 1184x4 = 7168)
    uint32_t total_cols;                     // Sum of col_cnts (7168)
} CommV5ColSliceDesc;

typedef struct CommV5Flag {
    COMM_V5_ALIGN64 uint64_t epoch;       // Written first in 24-byte in-order RC RDMA_WRITE
    uint64_t                 layout_tag;  // Written second: cross-rank layout/op digest (0 or 64-bit hash)
    uint64_t                 seq;         // Written third (last): GPU polls ld.acquire.sys(&seq) == wait_seq
    uint64_t                 pad_[5];
} CommV5Flag;

typedef struct CommV5WorkItem {
    COMM_V5_ALIGN64 uint64_t tag;         // Producer writes exact 0-based ring idx; proxy waits seen == next_idx
    uint64_t                 epoch;       // Full 64-bit session epoch
    uint64_t                 seq;         // Full 64-bit per-slot monotonic collective seq
    uint64_t                 layout_tag;  // Cross-rank layout digest carried in 24-byte flag write
    uint32_t                 op;          // CommV5Op
    uint32_t                 slot;        // Logical slot 0..5 within decode or 0..7 within prefill pool
    uint32_t                 bytes;       // Payload bytes (decode) or bytes_per_row (prefill)
    uint32_t                 flags;       // bit0: prefill pool; bits 16..31: chunk_rows (prefill)
    uint32_t                 aux0;        // Extra op metadata (e.g. max_rank_bytes or cols)
    uint32_t                 aux1;        // Extra op metadata (e.g. rows or elem_bytes)
    uint64_t                 pad_[1];
} CommV5WorkItem;

typedef struct CommV5CtlBlock {
    COMM_V5_ALIGN64 uint64_t fault_flag;                         // Single-load consolidated fault/stop indicator
    uint64_t first_err;                                          // First-error-wins (uint64_t)(-CommV5Status)
    uint64_t err;                                                // Host/proxy fault code
    uint64_t gpu_err;                                            // GPU-side fault code
    uint64_t stop;                                               // Shutdown stop flag
    uint64_t initial_seq;                                        // Base seq offset (first collective gets +1)
    uint64_t epoch;                                              // Session 64-bit epoch (always != 0)
    uint64_t pad_hdr_;
    COMM_V5_ALIGN64 uint64_t work_tail;                          // Dedicated 64B cacheline: GPU CTA0 ring write counter
    uint64_t pad_work_[7];
    COMM_V5_ALIGN64 uint64_t rail_consumed[COMM_V5_RAILS][8];    // Dedicated 64B cacheline per rail (0 & 1 disjoint)
    COMM_V5_ALIGN64 uint64_t slot_send_done[COMM_V5_RAILS][COMM_V5_SLOT_DONE_STRIDE]; // 4 disjoint 64B cachelines per rail (28 slots <= 32)
    COMM_V5_ALIGN64 uint64_t slot_last_seq[COMM_V5_TOTAL_SLOTS]; // Last sent seq per global slot (GPU CTA0 owned)
    uint32_t slot_has_sent[COMM_V5_TOTAL_SLOTS];                 // 1 once slot_last_seq[gslot] is populated
    uint64_t decode_slot_seq[COMM_V5_DECODE_SLOTS];              // Per-slot monotonic 64-bit seq (parity = seq & 1)
    uint64_t decode_last_send_seq[COMM_V5_DECODE_SLOTS];         // Last seq sent from decode_send[slot]
    uint32_t decode_has_sent[COMM_V5_DECODE_SLOTS];              // 1 once decode_send[slot] was sent
    uint32_t decode_pad_[2];
    uint64_t split_pending_seq[COMM_V5_DECODE_SLOTS];            // Pending decode collective seq
    uint32_t split_pending_bytes[COMM_V5_DECODE_SLOTS];          // Pending decode payload/ref bytes
    uint32_t split_pending_op[COMM_V5_DECODE_SLOTS];             // Pending CommV5Op (AR or ALLGATHER_RAG)
    uint32_t split_pending_aux[COMM_V5_DECODE_SLOTS];            // Elem size (AR) or rows (ragged)
    uint32_t split_pending_valid[COMM_V5_DECODE_SLOTS];          // 0=IDLE, 1=SENDING, 2=SENT, 3=WAITING
    CommV5DownRouterDesc split_pending_desc[COMM_V5_DECODE_SLOTS]; // Exact ragged descriptor for zero-collision check
    uint64_t prefill_slot_seq[COMM_V5_PREFILL_SLOTS];            // Per-prefill-slot monotonic 64-bit seq
    uint64_t prefill_pending_seq[COMM_V5_PREFILL_SLOTS];         // Pending prefill scatter or gather seq
    uint32_t prefill_pending_rows[COMM_V5_PREFILL_SLOTS];        // Chunk rows in flight
    uint32_t prefill_pending_cols[COMM_V5_PREFILL_SLOTS];        // Row width in flight
    uint32_t prefill_pending_ebytes[COMM_V5_PREFILL_SLOTS];      // Element size (2=BF16, 4=FP32)
    uint32_t prefill_phase[COMM_V5_PREFILL_SLOTS];               // 0=IDLE,1=SC_CLAIM,2=SC_SENT,3=RD_CLAIM,4=GA_SENT,5=GA_CLAIM
    uint64_t wait_done_seq[COMM_V5_TOTAL_SLOTS];                 // Intra-GPU CTA0->CTAn release seq (no bit-63 mask!)
    uint32_t wait_done_ok[COMM_V5_TOTAL_SLOTS];                  // 1=ok, 0=fault (written before wait_done_seq)
    uint64_t scatter_gate_cnt[COMM_V5_PREFILL_SLOTS];            // Monotonic per-slot CTA0->CTAn scatter gate count
    uint32_t scatter_gate_ok[COMM_V5_PREFILL_SLOTS];             // 1=ok, 0=fault (written before scatter_gate_cnt)
    uint32_t cta_enter_cnt[COMM_V5_TOTAL_SLOTS];                 // Concurrent wait launch overflow guard
    uint32_t cta_done_cnt[COMM_V5_TOTAL_SLOTS];                  // Intra-GPU multi-CTA staging/wait barrier
    uint64_t prefill_scatter_gen[COMM_V5_PREFILL_SLOTS];         // Incremented by last CTA at scatter end
    uint64_t fused_follower_mask[COMM_V5_DECODE_SLOTS];          // Per-CTA bitmask guarding fused decode launches
    uint32_t fused_active_grid[COMM_V5_DECODE_SLOTS];            // Active CTA count of current fused launch
    uint32_t pf_peer_bytes[COMM_V5_PREFILL_SLOTS][COMM_V5_MAX_RANKS];      // Exact per-peer prefill TX bytes
    // DECODE_MS_OWNER ragged descriptor, banked by decode gslot (slot * 2 + (seq & 1)) like the parity
    // send buffer it describes: the GPU writes bank gslot only after wait_slot_send_credit(gslot), so a
    // queued piece on the other parity can never overwrite a descriptor the proxy is still reading.
    uint32_t dec_ms_rows[COMM_V5_DECODE_GSLOTS];                            // Rows for DECODE_MS_OWNER
    uint32_t dec_ms_routed_bytes[COMM_V5_DECODE_GSLOTS];                    // Routed bytes (all peers)
    uint32_t dec_ms_peer_bytes[COMM_V5_DECODE_GSLOTS][COMM_V5_MAX_RANKS];   // Owner shared bytes for peer
    uint32_t dec_ms_peer_send_off[COMM_V5_DECODE_GSLOTS][COMM_V5_MAX_RANKS];// Byte offset in the parity send bank
    CommV5WorkItem ring[COMM_V5_RING_CAP];
} CommV5CtlBlock;

// Lightweight per-collective hop timestamp record (allocated only when KIMI_COMM_V5_TRACE=1)
typedef struct CommV5TraceRec {
    COMM_V5_ALIGN64 uint64_t t_enter_ns;    // GPU %globaltimer at kernel entry (CTA 0 tid 0)
    uint64_t                 t_credit_ns;   // GPU after wait_ring_and_slot_credit
    uint64_t                 t_doorbell_ns; // GPU right before st.release.sys(&wi->tag)
    uint64_t                 t_first_rx_ns; // GPU when 1st peer flag matches (min-peer RTT)
    uint64_t                 t_last_rx_ns;  // GPU when all peer flags match (skew = last - first)
    uint64_t                 t_exit_ns;     // GPU right before slot release (unpack/reduce time)
    uint32_t                 slot;          // Logical decode slot 0..5
    uint32_t                 bytes;
    uint32_t                 cpu_prep_ns;   // CPU rail0: first post_send - w->tag seen
    uint32_t                 cpu_post_ns;   // CPU rail0: last post_send done - first post_send
} CommV5TraceRec;

// GPU HBM-resident barrier/state block (cudaMalloc) avoiding HOST_NUMA C2C storms across follower CTAs
typedef struct CommV5GpuCtl {
    COMM_V5_ALIGN64 uint64_t wait_done_seq[COMM_V5_TOTAL_SLOTS];
    uint64_t                 fused_seq[COMM_V5_DECODE_SLOTS];
    uint64_t                 fused_follower_mask[COMM_V5_DECODE_SLOTS];
    uint64_t                 scatter_gate_cnt[COMM_V5_PREFILL_SLOTS];
    uint64_t                 slot_last_seq[COMM_V5_DECODE_GSLOTS];
    uint32_t                 wait_done_ok[COMM_V5_TOTAL_SLOTS];
    uint32_t                 cta_enter_cnt[COMM_V5_TOTAL_SLOTS];
    uint32_t                 cta_done_cnt[COMM_V5_TOTAL_SLOTS];
    uint32_t                 copy_done_cnt[COMM_V5_TOTAL_SLOTS];
    uint32_t                 fused_valid[COMM_V5_DECODE_SLOTS];
    uint32_t                 fused_op[COMM_V5_DECODE_SLOTS];
    uint32_t                 fused_bytes[COMM_V5_DECODE_SLOTS];
    uint32_t                 fused_grid[COMM_V5_DECODE_SLOTS];
    uint32_t                 scatter_gate_ok[COMM_V5_PREFILL_SLOTS];
    uint32_t                 slot_has_sent[COMM_V5_DECODE_GSLOTS];
    uint32_t                 gpu_pad_[12];
    // Appended after 1152-byte aligned prefix (64B aligned):
    uint64_t                 decode_slot_seq[COMM_V5_DECODE_SLOTS];
    uint64_t                 work_tail;                                     // GPU-owned ring producer counter
    uint64_t                 cached_min_consumed;                           // Monotonic lower bound on min(rail_consumed)
    // Appended at 1216-byte aligned offset (64B aligned):
    uint64_t                 slot_credit_done_seq[COMM_V5_DECODE_GSLOTS];   // Per-gslot retired send seq verified before fence_sys
    uint64_t                 gpu_pad_ext2_[4];
} CommV5GpuCtl;

#ifdef __cplusplus
static_assert(COMM_V5_TOTAL_SLOTS <= COMM_V5_SLOT_DONE_STRIDE, "slot_send_done stride must cover COMM_V5_TOTAL_SLOTS");
static_assert((COMM_V5_SLOT_DONE_STRIDE % 8u) == 0u, "slot_send_done per-rail stride must be 64B cacheline aligned");
static_assert(sizeof(CommV5Flag) == 64, "CommV5Flag must be 64B cacheline aligned");
static_assert(sizeof(CommV5WorkItem) == 64, "CommV5WorkItem must be 64B cacheline aligned");
static_assert(sizeof(CommV5TraceRec) == 64, "CommV5TraceRec must be 64B cacheline aligned");
static_assert((offsetof(CommV5CtlBlock, work_tail) % 64) == 0, "work_tail must occupy own cacheline");
static_assert((offsetof(CommV5CtlBlock, rail_consumed) % 64) == 0, "rail_consumed must be 64B aligned");
static_assert((offsetof(CommV5CtlBlock, slot_send_done) % 64) == 0, "slot_send_done must be 64B aligned");
static_assert((offsetof(CommV5CtlBlock, slot_last_seq) % 64) == 0, "slot_last_seq must be 64B aligned");
static_assert((offsetof(CommV5CtlBlock, ring) % 64) == 0, "ring must be 64B aligned");
static_assert((sizeof(CommV5CtlBlock) % 64) == 0, "CommV5CtlBlock must be 64B aligned");
static_assert(offsetof(CommV5GpuCtl, wait_done_ok) == 480, "CommV5GpuCtl::wait_done_ok ABI offset");
static_assert(offsetof(CommV5GpuCtl, fused_valid) == 928, "CommV5GpuCtl::fused_valid ABI offset");
static_assert(offsetof(CommV5GpuCtl, decode_slot_seq) == 1152, "CommV5GpuCtl::decode_slot_seq 64B aligned offset");
static_assert(offsetof(CommV5GpuCtl, slot_credit_done_seq) == 1216, "CommV5GpuCtl::slot_credit_done_seq 64B aligned offset");
static_assert(sizeof(CommV5GpuCtl) == 1344, "CommV5GpuCtl size check");
static_assert((sizeof(CommV5GpuCtl) % 64) == 0, "CommV5GpuCtl must be 64B aligned");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(COMM_V5_TOTAL_SLOTS <= COMM_V5_SLOT_DONE_STRIDE, "slot_send_done stride must cover COMM_V5_TOTAL_SLOTS");
_Static_assert((COMM_V5_SLOT_DONE_STRIDE % 8u) == 0u, "slot_send_done per-rail stride must be 64B cacheline aligned");
_Static_assert(sizeof(CommV5Flag) == 64, "CommV5Flag must be 64B cacheline aligned");
_Static_assert(sizeof(CommV5WorkItem) == 64, "CommV5WorkItem must be 64B cacheline aligned");
_Static_assert(sizeof(CommV5TraceRec) == 64, "CommV5TraceRec must be 64B cacheline aligned");
_Static_assert((offsetof(CommV5CtlBlock, work_tail) % 64) == 0, "work_tail must occupy own cacheline");
_Static_assert((offsetof(CommV5CtlBlock, rail_consumed) % 64) == 0, "rail_consumed must be 64B aligned");
_Static_assert((offsetof(CommV5CtlBlock, slot_send_done) % 64) == 0, "slot_send_done must be 64B aligned");
_Static_assert((offsetof(CommV5CtlBlock, slot_last_seq) % 64) == 0, "slot_last_seq must be 64B aligned");
_Static_assert((offsetof(CommV5CtlBlock, ring) % 64) == 0, "ring must be 64B aligned");
_Static_assert((sizeof(CommV5CtlBlock) % 64) == 0, "CommV5CtlBlock must be 64B aligned");
_Static_assert(offsetof(CommV5GpuCtl, wait_done_ok) == 480, "CommV5GpuCtl::wait_done_ok ABI offset");
_Static_assert(offsetof(CommV5GpuCtl, fused_valid) == 928, "CommV5GpuCtl::fused_valid ABI offset");
_Static_assert(offsetof(CommV5GpuCtl, decode_slot_seq) == 1152, "CommV5GpuCtl::decode_slot_seq 64B aligned offset");
_Static_assert(offsetof(CommV5GpuCtl, slot_credit_done_seq) == 1216, "CommV5GpuCtl::slot_credit_done_seq 64B aligned offset");
_Static_assert(sizeof(CommV5GpuCtl) == 1344, "CommV5GpuCtl size check");
_Static_assert((sizeof(CommV5GpuCtl) % 64) == 0, "CommV5GpuCtl must be 64B aligned");
#endif

// Device-visible transport descriptor (static addresses forever — CUDA Graph safe!)
typedef struct CommV5DevMem {
    uint8_t*        decode_send;        // [COMM_V5_DECODE_SLOTS(6) * 3 * 704 KiB] (0..5 legacy + 6..17 parity-buffered)
    uint8_t*        decode_recv;        // [COMM_V5_DECODE_SLOTS(6) * 2(parity) * 6 * 704 KiB]
    uint8_t*        prefill_send;       // [COMM_V5_PREFILL_SLOTS(8) * 6 * prefill_peer_bytes]
    uint8_t*        prefill_recv;       // [COMM_V5_PREFILL_SLOTS(8) * 2(phase) * 6 * prefill_peer_bytes]
    CommV5Flag*     flags;              // [COMM_V5_TOTAL_SLOTS(28) * MAX_RANKS(6) * RAILS(2)]
    CommV5CtlBlock* ctl;                // Control block (in same HOST_NUMA VMM region)
    uint64_t        epoch;              // Cached 64-bit session epoch (non-zero)
    uint32_t        rank;               // This rank (0..ranks-1)
    uint32_t        ranks;              // World size (2..6)
    uint32_t        single_rail_thresh; // <= thresh uses rail 0 only
    uint32_t        prefill_peer_bytes; // Bytes per (prefill_slot, peer) slice
    uint32_t        max_wait_ctas;      // <= SM count (or sm_count/world in SimMesh)
    uint64_t        timeout_ns;         // GPU poll timeout in globaltimer ns (0 = disabled)
    uint32_t        loopback_mode;      // 1 = local loopback HCA test mode (decode-only)
    uint32_t        active_rails;       // 1 or 2
    CommV5GpuCtl*   gpu_ctl;            // GPU HBM barrier/state block (cudaMalloc)
    CommV5TraceRec* trace_buf;          // Optional 2048-entry HOST_NUMA hop trace ring (NULL when off)
    uint32_t        trace_enabled;      // 1 when KIMI_COMM_V5_TRACE=1
    uint32_t        credit_fast;        // 1 selects parallel credit acquisition
} CommV5DevMem;

// ============================================================================
// Configuration & Opaque Handle
// ============================================================================
typedef struct CommV5Config {
    uint32_t    rank;
    uint32_t    world_size;          // 2..6
    const char* dev0;                // e.g. "rocep1s0f0"
    const char* dev1;                // e.g. "roceP2p1s0f0" (NULL for single-rail)
    int         gid_idx;             // e.g. 3 (RoCEv2 IPv4 GID)
    const char* peers_csv;           // "host0[:port0],host1[:port1],..." (default port 29500) or "loopback"
    uint32_t    max_send_wr;         // Per-QP SQ depth (default 64; testable down to 16)
    uint32_t    signal_interval;     // 0 or 1 = signal every collective flag WR; >1 = batch with idle tail flush
    uint32_t    single_rail_thresh;  // 0 = default 12288 B (12 KiB)
    uint32_t    prefill_peer_bytes;  // 0 or default = 4 MiB (overridable via KIMI_COMM_V5_PREFILL_PEER_MB=4..16)
    uint64_t    timeout_ms;          // 0 = default 15000 ms
    uint64_t    initial_seq;         // Starting seq offset (first collective gets initial_seq + 1)
    int         proxy_cores[2];      // {-1, -1} = auto-detect top Cortex-X925 cores
    uint32_t    loopback_peers;      // Loopback mode: virtual peer QPs (0 = world_size - 1; 1..5)
    int         gid_idx1;            // Rail-1 GID index; <= 0 with gid_idx1_set == 0 means "same as gid_idx"
    uint32_t    gid_idx1_set;        // Non-zero: use gid_idx1 even when it is 0
} CommV5Config;

typedef struct CommV5Handle CommV5Handle;

// Lifecycle & control plane C ABI
CommV5Status kimi_comm_v5_init(const CommV5Config* cfg, CommV5Handle** out_handle);
// Engine bootstrap. plan_vote is a local request on entry and the mesh-wide request on return.
CommV5Status kimi_comm_v5_init_engine(const CommV5Config* cfg, CommV5Handle** out_handle,
                                     uint32_t local_mib, uint32_t* mesh_mib, int* plan_vote);
#if KIMI_PREFILL_SUPERCHUNK
// Returns zero for a mixed mesh, otherwise the largest requested reservation (including checked scratch).
CommV5Status kimi_comm_v5_init_prefill_reservation(const CommV5Config* cfg, CommV5Handle** out_handle,
                                                   uint32_t local_mib, uint32_t* mesh_mib);
#endif
void         kimi_comm_v5_shutdown(CommV5Handle* handle);
CommV5DevMem kimi_comm_v5_dev_mem(const CommV5Handle* handle);
CommV5Status kimi_comm_v5_get_error(const CommV5Handle* handle);
void         kimi_comm_v5_inject_error(CommV5Handle* handle, CommV5Status err_code);
// Closes the TCP control sockets so every peer's pending or next control read fails at once.
// Idempotent and allocation-free (safe in an exception handler). Call it only from the thread that
// owns the control channel: it is not safe concurrently with another control call or with shutdown.
void         kimi_comm_v5_close_ctrl(CommV5Handle* handle);
// Only valid on loopback handles before any work is submitted (returns COMM_V5_ERR_INVALID_ARG otherwise).
// On real multi-rank meshes, set CommV5Config.initial_seq before kimi_comm_v5_init().
CommV5Status kimi_comm_v5_set_initial_seq(CommV5Handle* handle, uint64_t start_seq);
void         kimi_comm_v5_get_proxy_cores(const CommV5Handle* handle, int out_cores[2]);

// Lockstep TCP control channel (available after non-loopback init; bounded by 30s deadline)
#if KIMI_VISION
// Cold startup tolerates pack IO and graph capture before each rank's first byte.
int kimi_comm_v5_vision_startup_gather(CommV5Handle*, void* records, size_t record_bytes);
int kimi_comm_v5_vision_vote(CommV5Handle*, int status, uint64_t digest,
                             int (*cancel)(const void*), const void* context);
void kimi_comm_v5_close_vision_listener(CommV5Handle*);
// Cancellable, request-local payload socket. Caller owns the descriptor.
int kimi_comm_v5_open_upload(CommV5Handle*, uint32_t tower, int (*cancel)(const void*), const void* context);
#endif
int kimi_comm_v5_bcast_ctrl(CommV5Handle* handle, const void* data, size_t len);
int kimi_comm_v5_recv_ctrl(CommV5Handle* handle, void* data, size_t len);
// Idle-capable variant for top-level follower command headers between requests: waits
// indefinitely until the first byte arrives (aborting on local fault or peer disconnect),
// then enforces a 30s deadline to finish reading the header.
int kimi_comm_v5_recv_ctrl_idle(CommV5Handle* handle, void* data, size_t len);
// Startup/handshake reverse ACK: followers send status_code (0=OK) to rank 0; rank 0 returns 1 iff all followers sent 0.
int kimi_comm_v5_ctrl_ack(CommV5Handle* handle, uint32_t status_code);
// Non-fatal lockstep bitwise-AND over `len` bytes across all ranks (followers -> r0 -> bcast).
// Never closes control sockets on 0-bits (unlike ctrl_ack); returns 1 on transport OK, 0 on TCP fault.
int kimi_comm_v5_ctrl_allreduce_and_bytes(
    CommV5Handle* handle, const uint8_t* local_in, uint8_t* global_out, size_t len);

// In-process 6-rank simulated RDMA mesh (for single-GPU 6-rank exact parity & stress tests)
typedef struct CommV5SimMesh CommV5SimMesh;
CommV5Status kimi_comm_v5_sim_create(uint32_t world_size, uint32_t prefill_peer_bytes,
                                     uint64_t initial_seq, uint32_t single_rail_thresh,
                                     CommV5SimMesh** out_mesh);
void         kimi_comm_v5_sim_destroy(CommV5SimMesh* mesh);
CommV5DevMem kimi_comm_v5_sim_dev_mem(const CommV5SimMesh* mesh, uint32_t rank);
CommV5Status kimi_comm_v5_sim_get_error(const CommV5SimMesh* mesh, uint32_t rank);
void         kimi_comm_v5_sim_inject_error(CommV5SimMesh* mesh, uint32_t rank, CommV5Status err);
void         kimi_comm_v5_sim_set_delay_us(CommV5SimMesh* mesh, uint32_t delay_us);

// ============================================================================
// Split-Phase Decode Collectives (comm_decode_v5.cu)
// ============================================================================

// Split-phase send (1 CTA, returns with 0 SMs held once local staging & doorbell complete)
void kimi_comm_v5_ar_send_bf16(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* local_in,
    uint32_t num_elems,
    uint32_t slot,
    cudaStream_t stream);

void kimi_comm_v5_ar_send_f32(
    const CommV5DevMem* mem,
    const float* local_in,
    uint32_t num_elems,
    uint32_t slot,
    cudaStream_t stream);

// Multi-CTA exact rank-ordered (0..ranks-1) wait + reduce + exact-byte L2 prefetch
void kimi_comm_v5_ar_wait_bf16(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* out_bf16,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream);

void kimi_comm_v5_ar_wait_f32(
    const CommV5DevMem* mem,
    float* out_f32,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream);

// Fused split-phase Wait + exact rank-ordered FP32 reduction + overflow-safe FP32 RMSNorm
void kimi_comm_v5_ar_wait_fp32_rmsnorm(
    const CommV5DevMem* mem,
    const float* resid_f32,
    const void* weight,
    int w_is_bf16,
    float eps,
    comm_v5_bf16_t* norm_out_bf16,
    float* norm_out_f32,
    float* save_f32,
    uint32_t rows,
    uint32_t width,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream);

// Single-shot ragged AllGather combining:
//   - Per-rank output-row down_proj slice (BF16: e.g. [608,608,608,608,576,576] = 3584 cols)
//   - Per-rank local Top-16 router candidates carrying all 3 Kimi fields (biased, sig, id)
//     (12 B/entry = 192 B/row for top_k=16), selecting by highest biased FP32 (smaller ID
//     tie-break) and normalizing uncorrected sig with (sig / sum(sig)) * route_scale!
#ifdef __cplusplus
static_assert(sizeof(CommV5RouterCand) == 12, "CommV5RouterCand must be 12 bytes (biased, sig, id)");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(CommV5RouterCand) == 12, "CommV5RouterCand must be 12 bytes (biased, sig, id)");
#endif

void kimi_comm_v5_allgather_down_router_send(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    const comm_v5_bf16_t* local_down_bf16,   // [rows, down_cols[rank]]
    const CommV5RouterCand* local_cands,     // [rows, top_k] carrying (biased, sig, id)
    uint32_t rows,
    uint32_t slot,
    cudaStream_t stream);

void kimi_comm_v5_allgather_down_router_wait(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    comm_v5_bf16_t* out_down_bf16,           // [rows, total_down_cols]
    float* out_router_biased_opt,            // optional [rows, top_k] winning biased scores
    float* out_router_sig_opt,               // optional [rows, top_k] winning uncorrected sigs
    float* out_router_gates_opt,             // optional [rows, top_k] normalized sig * route_scale / sum(sig)
    uint32_t* out_router_ids,                // [rows, top_k] (NaN-safe, smaller ID breaks ties)
    uint32_t rows,
    uint32_t slot,
    cudaStream_t stream);

// v7 Fused 1-Kernel Decode Collectives (eliminates back-to-back send+wait launch & CAS overhead!)
void kimi_comm_v5_ar_bf16_fused(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* local_in,
    comm_v5_bf16_t* out_bf16,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream);

// Copy each BF16 row bit-for-bit from its owner. All ranks supply the same device row_owners.
// Rows whose owner is outside the communicator keep their output. Out must be 16-byte aligned.
void kimi_comm_v5_gather_owned_bf16(
    const CommV5DevMem* mem, const comm_v5_bf16_t* local_in, comm_v5_bf16_t* out_bf16,
    uint32_t rows, uint32_t row_width, const uint32_t* row_owners, uint32_t slot, cudaStream_t stream);

// Generic full FP32 AllReduce (writes all num_elems values to out_f32)
void kimi_comm_v5_ar_f32_fused(
    const CommV5DevMem* mem,
    const float* local_in,
    float* out_f32,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream);

// Explicit TP6 MoE+Shared owner-slice AllReduce for paired owner up_proj AllGather:
// Reduces routed [rows, 3584] + rank's owned shared [rows, 1216/1184] cols into out_f32 (leaves non-owned shared untouched).
void kimi_comm_v5_ar_f32_owner_fused(
    const CommV5DevMem* mem,
    const float* local_in,
    float* out_f32,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream);

// Opt-in --turbo BF16-wire routed c_ms (same slot protocol as the FP32 routed fused AllReduce): stages this rank's
// routed MoE output as BF16 (RN; rows x 3584 x 2 B on the wire), sums all ranks' BF16 copies in FP32 in rank order
// 0..ranks-1 (bit-identical on every rank), then routed RMSNorm + MXFP8 quant into out_q / out_s like
// kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht. Exactly one source: moe_partials [rows, 16, 3584] (top-16
// fold in k order, topk_ids guard and Post-WHT signs optional) or moe_accum [rows, 3584] (already folded).
// out_sum_f32 (optional, [rows, 3584]) receives the reduced FP32 sum. rows 1..COMM_V5_MS_BF16W_MAX_ROWS (16, or 100
// with KIMI_TURBO_CMS_WIDE=1); d_active_rows as in the FP32 path.
void kimi_comm_v5_ar_bf16w_routed_norm_quant_fused(
    const CommV5DevMem* mem,
    const float* moe_partials,
    const uint32_t* topk_ids,
    const uint32_t* postwht_sign_mask,
    const float* moe_accum,
    const comm_v5_bf16_t* norm_w,
    uint8_t* out_q,
    uint8_t* out_s,
    float* out_sum_f32,
    uint32_t rows,
    const uint32_t* d_active_rows,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream);

// Unconditional plain FP32 AllReduce (never triggers ms_owner even when num_elems % 10752 == 0, e.g. M=6 x 3584)
void kimi_comm_v5_ar_f32_plain_fused(
    const CommV5DevMem* mem,
    const float* local_in,
    float* out_f32,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream);

// Shared-only TP5/TP6 FP32 column-slice owner reduce via COMM_V5_OP_DECODE_MS_OWNER (routed_bytes = 0):
// Stages local_shared_f32 [rows, 7168] -> sends [rows, u_cnt[p]] to owner p -> writes exact
// rank-ordered FP32 sum into contiguous owner_out_f32 [rows, my_ucnt].
// rows is 1..COMM_V5_AUX_SHARED_SLOT_ROWS (25): the staged [rows, 7168] FP32 must fit one decode slot.
void kimi_comm_v5_shared_col_reduce_f32(
    const CommV5DevMem* mem,
    const float* local_shared_f32,
    float* owner_out_f32,
    uint32_t rows,
    uint32_t slot,
    cudaStream_t stream);

void kimi_comm_v5_down_router_ag_fused(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    const comm_v5_bf16_t* local_down_bf16,
    const CommV5RouterCand* local_cands,
    comm_v5_bf16_t* out_down_bf16,
    float* out_router_biased_opt,
    float* out_router_sig_opt,
    float* out_router_gates_opt,
    uint32_t* out_router_ids,
    uint32_t rows,
    uint32_t slot,
    cudaStream_t stream);

// Same as kimi_comm_v5_down_router_ag_fused, with interruptible multi-CTA L2 weight prefetch during RDMA wait.
void kimi_comm_v5_down_router_ag_fused_pf(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    const comm_v5_bf16_t* local_down_bf16,
    const CommV5RouterCand* local_cands,
    comm_v5_bf16_t* out_down_bf16,
    float* out_router_biased_opt,
    float* out_router_sig_opt,
    float* out_router_gates_opt,
    uint32_t* out_router_ids,
    uint32_t rows,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream);

// ============================================================================
// Prefill Ordered Owner-Reduce / AllGather (comm_prefill_v5.cu)
// Note: Prefill requires a real multi-rank mesh or SimMesh (rejected in loopback_mode).
// ============================================================================
static inline uint32_t kimi_comm_v5_owner_row_count(uint32_t r, uint32_t chunk_rows, uint32_t ranks) {
    uint32_t base = chunk_rows / ranks;
    uint32_t rem  = chunk_rows % ranks;
    return base + (r < rem ? 1u : 0u);
}

static inline uint32_t kimi_comm_v5_owner_row_begin(uint32_t r, uint32_t chunk_rows, uint32_t ranks) {
    uint32_t base = chunk_rows / ranks;
    uint32_t rem  = chunk_rows % ranks;
    return r * base + (r < rem ? r : rem);
}

void kimi_comm_v5_prefill_scatter_send_bf16(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* local_in,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_scatter_send_f32(
    const CommV5DevMem* mem,
    const float* local_in,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_owner_reduce_send_bf16(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* owner_out_opt,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_owner_reduce_send_f32(
    const CommV5DevMem* mem,
    float* owner_out_opt,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_gather_wait_bf16(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* out_bf16,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_gather_wait_f32(
    const CommV5DevMem* mem,
    float* out_f32,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

// ============================================================================
// High-Throughput Bulk Prefill AllGather & Breakthrough A/B Owner-Reduce Ops
// ============================================================================

// Bulk 1-phase ragged AllGather of down_proj + Top-16 Router over prefill pool (up to 2048 rows/slot)
void kimi_comm_v5_prefill_bulk_ag_down_router_send(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    const comm_v5_bf16_t* local_down_bf16,
    const CommV5RouterCand* local_cands,
    uint32_t rows,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_bulk_ag_down_router_wait(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    comm_v5_bf16_t* out_down_bf16,
    float* out_router_biased_opt,
    float* out_router_sig_opt,
    float* out_router_gates_opt,
    uint32_t* out_router_ids,
    uint32_t rows,
    uint32_t prefill_slot,
    cudaStream_t stream);

// Breakthrough A (Shared 7168 cols): Scatter FP32 to up_proj col owners -> exact 0..5 FP32 reduce on owner
void kimi_comm_v5_prefill_col_scatter_send_f32(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    const float* local_shared_f32,        // [chunk_rows, total_cols]
    uint32_t chunk_rows,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_col_owner_reduce_f32(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    float* owner_out_f32,                 // [chunk_rows, col_cnts[rank]]
    uint32_t chunk_rows,
    uint32_t prefill_slot,
    cudaStream_t stream);

// Bulk 1-phase up_proj AllGather with owner-computed BF16(prefix + up + shared_owned) residual
void kimi_comm_v5_prefill_bulk_ag_up_residual_send(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    const comm_v5_bf16_t* local_up_bf16,  // [chunk_rows, col_cnts[rank]]
    const float* owner_shared_f32,        // [chunk_rows, col_cnts[rank]] (or NULL)
    const comm_v5_bf16_t* dst_prefix,     // [chunk_rows, total_cols]
    uint32_t chunk_rows,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_bulk_ag_up_residual_wait(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    comm_v5_bf16_t* dst_prefix,           // [chunk_rows, total_cols]
    uint32_t chunk_rows,
    uint32_t prefill_slot,
    cudaStream_t stream);

// Breakthrough B (Routed 3584 cols): Owner-reduce FP32 only (no gather) -> owner routed_norm_quant -> MXFP8+UE8M0 gather
void kimi_comm_v5_prefill_owner_reduce_only_f32(
    const CommV5DevMem* mem,
    float* owner_out_f32,                 // [owner_rows(rank, chunk_rows), cols]
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

// Column-sliced row-owner FP32 scatter & exact rank 0..ranks-1 owner reduce for
// contiguous column slice [col_off .. col_off + slice_cols) of [total_rows, total_cols].
void kimi_comm_v5_prefill_row_col_scatter_send_f32(
    const CommV5DevMem* mem,
    const float* local_in,                // [total_rows, total_cols] FP32
    uint32_t total_rows,
    uint32_t total_cols,
    uint32_t col_off,
    uint32_t slice_cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_row_col_owner_reduce_f32(
    const CommV5DevMem* mem,
    float* owner_out_f32,                 // [owner_rows(rank, total_rows), total_cols] FP32 (nullable iff my_rows==0)
    uint32_t total_rows,
    uint32_t total_cols,
    uint32_t col_off,
    uint32_t slice_cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_routed_mxfp8_gather_send(
    const CommV5DevMem* mem,
    const uint8_t* owner_fp8,             // [owner_rows, 3584]
    const uint8_t* owner_sc,              // [owner_rows, 112]
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_routed_mxfp8_gather_wait(
    const CommV5DevMem* mem,
    uint8_t* out_fp8,                     // [chunk_rows, 3584]
    uint8_t* out_sc,                      // [chunk_rows, 112]
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream);

// Sharded Prefix KV+DSA Bulk AllGather (1,408 B/tok MLA+DSA or 1,152 B/tok MLA-only):
// Gathers owned pages [0..prefix_len) from all ranks into contiguous logical [0..prefix_len) buffers.
void kimi_comm_v5_sharded_prefix_kv_dsa_bulk_send(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* mla_layer_base,
    uint64_t mla_page_stride_elems,
    const comm_v5_bf16_t* dsa_layer_base_opt,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const uint32_t* seq_gpages_dev,
    const uint32_t* rank_lps_dev,
    const uint32_t* rank_own_cnts_dev,
    uint32_t max_own_stride,
    uint32_t prefix_len,
    uint32_t page_off,
    uint32_t page_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_sharded_prefix_kv_dsa_bulk_wait(
    const CommV5DevMem* mem,
    const uint32_t* rank_lps_dev,
    const uint32_t* rank_own_cnts_dev,
    uint32_t max_own_stride,
    uint32_t prefix_len,
    uint32_t page_off,
    uint32_t page_cap,
    comm_v5_bf16_t* out_mla_contig,
    comm_v5_bf16_t* out_dsa_contig_opt,
    uint32_t prefill_slot,
    cudaStream_t stream);

// Sequence-Parallel Prefill Collectives (1/world sharded bank)
void kimi_comm_v5_prefill_sp_rs_send_bf16(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* local_in,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_rs_reduce_add_bf16(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* dst_prefix_sp,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_ag_mxfp8_send(
    const CommV5DevMem* mem,
    const uint8_t* owner_fp8,
    const uint8_t* owner_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_ag_mxfp8_wait(
    const CommV5DevMem* mem,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_ag_bf16_send(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* owner_bf16,
    const uint8_t* owner_fp8_opt,
    const uint8_t* owner_sc_opt,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_ag_bf16_wait(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* out_bf16,
    uint8_t* out_fp8_opt,
    uint8_t* out_sc_opt,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_bcast_mxfp8_row_send(
    const CommV5DevMem* mem,
    const uint8_t* src_fp8,
    const uint8_t* src_sc,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_bcast_mxfp8_row_wait(
    const CommV5DevMem* mem,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_up_a2a_send(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    const comm_v5_bf16_t* local_up_bf16,
    const float* owner_shared_f32_opt,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_up_a2a_add_wait(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    comm_v5_bf16_t* dst_prefix_sp,
    uint32_t has_shared_u32,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

// Sequence-Parallel BF16-only AllGather Wait + Fused Block-32 MXFP8 E4M3+UE8M0 Quant:
// Pairs with kimi_comm_v5_prefill_sp_ag_bf16_send(owner_bf16, NULL, NULL, ...).
void kimi_comm_v5_prefill_sp_ag_bf16_quant_wait(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* out_bf16,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

// Sequence-Parallel Up_A2A 4 B/col FP32 Fused Send/Wait:
// Pre-sums float(local_up_bf16) + owner_shared_f32 into 4 B/col FP32 (1-wave at M=4096).
void kimi_comm_v5_prefill_sp_up_a2a_f32_send(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    const comm_v5_bf16_t* local_up_bf16,
    const float* owner_shared_f32,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_up_a2a_f32_add_wait(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    comm_v5_bf16_t* dst_prefix_sp,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

/* Broadcast [rows, cols] BF16 rows from `src_rank` to all ranks over COMM_V5_OP_ALLGATHER_BULK.
 * `src_bf16` is read only on `src_rank` (may be NULL on other ranks).
 * On receive, if `dst_row_indices_opt == NULL`, row `i` is written linearly to `out_bf16 + i * cols`;
 * otherwise row `i` is written to `out_bf16 + dst_row_indices_opt[i] * cols` when `>= 0` (skipped when `< 0`). */
void kimi_comm_v5_prefill_bcast_bf16_rows_send(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* src_bf16,
    uint32_t rows,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_bcast_bf16_rows_wait(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* out_bf16,
    const int32_t* dst_row_indices_opt,
    uint32_t rows,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t prefill_slot,
    cudaStream_t stream);

// Select the prefill wait kernel (0 = default fused multi-CTA wait,
// 1 = split 1-CTA 1-warp wait kernel + full-grid copy/reduce kernel to avoid SM starvation).
void kimi_comm_v5_set_pf_wait_1cta(int enable);
int  kimi_comm_v5_get_pf_wait_1cta(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  /* KIMI_COMM_V5_H */
