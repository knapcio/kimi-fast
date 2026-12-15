// comm_proxy_v5.cpp — Bulletproof 6-Rank Dual-Rail CX-7 IB-Verbs Proxy & Control Plane
// Implements:
//   - Strict 2 MiB HOST_NUMA VMM allocation (cuMemCreate, zero silent managed fallback)
//   - Dynamic Cortex-X925 core discovery (reads sysfs cpu_capacity / midr_el1)
//   - Per-QP send-queue credits & periodic signaling on EVERY peer QP 0..world-1
//     with automatic 0-byte signaled idle tail flush (zero unsignaled-tail deadlock!)
//   - Prebuilt per-(rail, peer) ibv_send_wr templates + strict CQE wr_id validation
//   - Double-buffered decode receive parity (seq & 1) eliminating fast-rank overwrite races
//   - Full 64-bit wrap-safe ring tag & (epoch, seq) protocols (0/2^32/2^63/2^64 clean)
//   - Negotiated mesh geometry & peer-provided remote buffer offsets with bounded TCP timeouts
//   - Verified quiescence teardown: stop -> cudaSetDevice+Sync -> join -> destroy QPs/MR -> unmap VMM
//   - In-process 6-rank SimMeshV5 with snapshotted ordered delayed delivery
#include "kimi_comm_v5.h"
#include "prefill_reservation.h"
#include "../include/kimi_vision_switch.h"
#if KIMI_VISION
#include "vision_upload.h"
#endif

#include <arpa/inet.h>
#include <cuda.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

inline bool ridx_ge_u64(uint64_t a, uint64_t b) {
    // Ring indices in flight are bounded by <= COMM_V5_RING_CAP (64), so modular diff < 2^62 is exact.
    return static_cast<uint64_t>(a - b) < (1ull << 62u);
}

inline void aarch64_dmb_osh() {
#if defined(__aarch64__)
    asm volatile("dmb osh" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

inline uint64_t read_steady_ns_fast() {
#if defined(__aarch64__)
    static const uint64_t freq = []() {
        uint64_t f = 0ull;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
        return (f > 0ull) ? f : 1000000000ull;
    }();
    uint64_t cnt = 0ull;
    asm volatile("mrs %0, cntvct_el0" : "=r"(cnt));
    return static_cast<uint64_t>((static_cast<unsigned __int128>(cnt) * 1000000000ull) / freq);
#else
    return static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

inline void record_first_err(CommV5CtlBlock* ctl, CommV5Status st) {
    if (!ctl || st == COMM_V5_OK) return;
    uint64_t code = static_cast<uint64_t>(-static_cast<int64_t>(st));
    uint64_t expected = 0ull;
    __atomic_compare_exchange_n(&ctl->first_err, &expected, code, false,
                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    expected = 0ull;
    __atomic_compare_exchange_n(&ctl->err, &expected, code, false,
                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    expected = 0ull;
    __atomic_compare_exchange_n(&ctl->fault_flag, &expected, code, false,
                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}

inline void ctl_signal_stop(CommV5CtlBlock* ctl) {
    if (!ctl) return;
    __atomic_store_n(&ctl->stop, 1ull, __ATOMIC_RELEASE);
    uint64_t expected = 0ull;
    uint64_t stop_code = static_cast<uint64_t>(-static_cast<int64_t>(COMM_V5_ERR_STOPPED));
    __atomic_compare_exchange_n(&ctl->fault_flag, &expected, stop_code, false,
                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}

inline CommV5Status read_ctl_status(const CommV5CtlBlock* ctl) {
    if (!ctl) return COMM_V5_ERR_INVALID_ARG;
    uint64_t fe = __atomic_load_n(&ctl->first_err, __ATOMIC_ACQUIRE);
    if (fe != 0ull) return static_cast<CommV5Status>(-static_cast<int64_t>(fe));
    uint64_t e = __atomic_load_n(&ctl->err, __ATOMIC_ACQUIRE);
    if (e != 0ull) return static_cast<CommV5Status>(-static_cast<int64_t>(e));
    uint64_t ge = __atomic_load_n(&ctl->gpu_err, __ATOMIC_ACQUIRE);
    if (ge != 0ull) return static_cast<CommV5Status>(-static_cast<int64_t>(ge));
    if (__atomic_load_n(&ctl->stop, __ATOMIC_ACQUIRE) != 0ull) return COMM_V5_ERR_STOPPED;
    return COMM_V5_OK;
}

inline bool ctl_has_fault(const CommV5CtlBlock* ctl) {
    return (__atomic_load_n(&ctl->fault_flag, __ATOMIC_ACQUIRE) != 0ull);
}

// ============================================================================
// 1. Strict 2 MiB HOST_NUMA VMM Allocator (NO silent cudaMallocManaged!)
// ============================================================================
struct StrictHostNumaVmm {
    void*    ptr         = nullptr;
    size_t   alloc_bytes = 0;
    uint64_t vmm_handle  = 0;
    int      cuda_dev    = 0;

    bool alloc(size_t nbytes, int dev_id) {
        free();
        if (nbytes == 0) return false;

        static std::once_flag cu_once;
        std::call_once(cu_once, []() {
            cudaFree(0);
            cuInit(0);
        });

        int numa_id = 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12020
        int queried_numa = -1;
        if (cudaDeviceGetAttribute(&queried_numa, cudaDevAttrHostNumaId, dev_id) == cudaSuccess &&
            queried_numa >= 0) {
            numa_id = queried_numa;
        }
#endif

        CUmemAllocationProp prop{};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        prop.location.id   = numa_id;

        size_t gran = COMM_V5_HUGEPAGE_ALIGN;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[comm_v5] cuMemGetAllocationGranularity failed\n");
            return false;
        }
        if (gran < COMM_V5_HUGEPAGE_ALIGN) gran = COMM_V5_HUGEPAGE_ALIGN;
        if (nbytes > SIZE_MAX - (gran - 1u)) return false;
        size_t aligned = (nbytes + gran - 1u) & ~(gran - 1u);

        CUmemGenericAllocationHandle handle = 0;
        if (cuMemCreate(&handle, aligned, &prop, 0) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[comm_v5] cuMemCreate(%zu B, HOST_NUMA=%d) failed\n", aligned, numa_id);
            return false;
        }
        CUdeviceptr dptr = 0;
        if (cuMemAddressReserve(&dptr, aligned, gran, 0, 0) != CUDA_SUCCESS) {
            cuMemRelease(handle);
            std::fprintf(stderr, "[comm_v5] cuMemAddressReserve(%zu B) failed\n", aligned);
            return false;
        }
        if (cuMemMap(dptr, aligned, 0, handle, 0) != CUDA_SUCCESS) {
            cuMemAddressFree(dptr, aligned);
            cuMemRelease(handle);
            std::fprintf(stderr, "[comm_v5] cuMemMap failed\n");
            return false;
        }

        CUmemAccessDesc access[2]{};
        access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[0].location.id   = dev_id;
        access[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        access[1].location.id   = numa_id;
        access[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CUresult sr = cuMemSetAccess(dptr, aligned, access, 2);
        if (sr != CUDA_SUCCESS) {
            // Fallback CPU access location for drivers expecting CU_MEM_LOCATION_TYPE_HOST
            access[1].location.type = CU_MEM_LOCATION_TYPE_HOST;
            access[1].location.id   = 0;
            sr = cuMemSetAccess(dptr, aligned, access, 2);
        }
        if (sr != CUDA_SUCCESS) {
            cuMemUnmap(dptr, aligned);
            cuMemAddressFree(dptr, aligned);
            cuMemRelease(handle);
            std::fprintf(stderr, "[comm_v5] cuMemSetAccess failed (%d)\n", int(sr));
            return false;
        }
        ptr         = reinterpret_cast<void*>(dptr);
        alloc_bytes = aligned;
        vmm_handle  = static_cast<uint64_t>(handle);
        cuda_dev    = dev_id;
        return true;
    }

    bool free() {
        if (!ptr) return true;
        CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
        CUresult r1 = cuMemUnmap(dptr, alloc_bytes);
        CUresult r2 = cuMemAddressFree(dptr, alloc_bytes);
        CUresult r3 = cuMemRelease(static_cast<CUmemGenericAllocationHandle>(vmm_handle));
        ptr         = nullptr;
        alloc_bytes = 0;
        vmm_handle  = 0;
        return (r1 == CUDA_SUCCESS && r2 == CUDA_SUCCESS && r3 == CUDA_SUCCESS);
    }
};

// ============================================================================
// 2. Dynamic Cortex-X925 Core Discovery & Device Query
// ============================================================================
inline void pin_thread_to_core(int core) {
    if (core < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

void select_proxy_cores(const int requested[2], int out[2]) {
    long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 2) ncpu = 2;

    struct CpuScore {
        int cpu;
        int score;
    };
    std::vector<CpuScore> scores;
    scores.reserve(static_cast<size_t>(ncpu));

    for (int c = 0; c < int(ncpu); c++) {
        int sc = 0;
        std::string cap_path = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity";
        std::ifstream fcap(cap_path);
        if (fcap.is_open()) {
            int cap = 0;
            if (fcap >> cap) sc = cap * 10;
        }
        std::string midr_path = "/sys/devices/system/cpu/cpu" + std::to_string(c) +
                                "/regs/identification/midr_el1";
        std::ifstream fmidr(midr_path);
        if (fmidr.is_open()) {
            std::string hex;
            if (fmidr >> hex) {
                unsigned long long v = std::strtoull(hex.c_str(), nullptr, 16);
                unsigned int part = static_cast<unsigned int>((v >> 4u) & 0xFFFu);
                if (part == 0xD85u) sc += 5000;  // Cortex-X925
            }
        }
        if (c == 0) sc -= 100000;
        scores.push_back({c, sc});
    }

    std::stable_sort(scores.begin(), scores.end(), [](const CpuScore& a, const CpuScore& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.cpu > b.cpu;
    });

    out[0] = (requested[0] >= 0 && requested[0] < int(ncpu)) ? requested[0] : scores[0].cpu;
    int fallback1 = (scores.size() > 1) ? scores[1].cpu : scores[0].cpu;
    if (fallback1 == out[0] && scores.size() > 2) fallback1 = scores[2].cpu;
    out[1] = (requested[1] >= 0 && requested[1] < int(ncpu)) ? requested[1] : fallback1;
}

int query_current_cuda_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
    return dev;
}

uint32_t query_sm_count(int dev) {
    int sm = 48;
    int v  = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0) {
        sm = v;
    }
    return static_cast<uint32_t>(sm);
}

uint64_t make_session_epoch() {
    auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    uint64_t ep = static_cast<uint64_t>(now) ^ (static_cast<uint64_t>(::getpid()) << 32u) ^ 0x5A3C96E1A2B4C8D7ull;
    return (ep == 0ull) ? 1ull : ep;
}

inline uint32_t env_u32_or(const char* name, uint32_t def_val);

inline uint32_t resolve_prefill_peer_bytes(uint32_t req_bytes) {
    if (req_bytes == 0u || req_bytes == COMM_V5_DEFAULT_PREFILL_PEER) {
        const char* v = std::getenv("KIMI_COMM_V5_PREFILL_PEER_MB");
        if (v && v[0]) {
            char* endp = nullptr;
            long mb = std::strtol(v, &endp, 10);
            if (endp != v) {
                if (mb < 4L)  mb = 4L;
                if (mb > 16L) mb = 16L;
                return static_cast<uint32_t>(mb) * 1024u * 1024u;
            }
        }
        return COMM_V5_DEFAULT_PREFILL_PEER;
    }
    return req_bytes;
}

// ============================================================================
// 3. Layout Calculator (64-bit aligned; double-buffered decode recv parity)
// ============================================================================
struct RegionLayout {
    size_t   decode_send_off    = 0;
    size_t   decode_recv_off    = 0;
    size_t   prefill_send_off   = 0;
    size_t   prefill_recv_off   = 0;
    size_t   flags_off          = 0;
    size_t   ctl_off            = 0;
    size_t   trace_off          = 0;
    size_t   total_bytes        = 0;
    uint32_t prefill_peer_bytes = COMM_V5_DEFAULT_PREFILL_PEER;
    bool     has_trace          = false;
    bool     valid              = false;

    static RegionLayout compute(uint32_t pf_peer_bytes, bool enable_trace = false) {
        RegionLayout l{};
        const uint32_t resolved = resolve_prefill_peer_bytes(pf_peer_bytes);
        if (resolved > (0xFFFFFFFFu - 4095u)) return l;  // overflow guard
        l.prefill_peer_bytes = (resolved + 4095u) & ~4095u;

        auto align4k = [](size_t v) -> size_t {
            return (v + size_t(4095u)) & ~size_t(4095u);
        };
        size_t off = 0;
        l.decode_send_off  = off;
        // 3x banks: [0..5] legacy non-flagged callers + [6..17] parity-buffered (COMM_V5_WFLAG_DEC_PARITY_SEND)
        off = align4k(off + size_t(COMM_V5_DECODE_SLOTS) * 3u * COMM_V5_DECODE_SLOT_BYTES);
        l.decode_recv_off  = off;
        off = align4k(off + size_t(COMM_V5_DECODE_SLOTS) * COMM_V5_DECODE_PARITIES *
                            COMM_V5_MAX_RANKS * COMM_V5_DECODE_SLOT_BYTES);
        l.prefill_send_off = off;
        off = align4k(off + size_t(COMM_V5_PREFILL_SLOTS) * COMM_V5_MAX_RANKS * size_t(l.prefill_peer_bytes));
        l.prefill_recv_off = off;
        off = align4k(off + size_t(COMM_V5_PREFILL_SLOTS) * 2u * COMM_V5_MAX_RANKS * size_t(l.prefill_peer_bytes));
        l.flags_off        = off;
        off = align4k(off + size_t(COMM_V5_TOTAL_SLOTS) * COMM_V5_MAX_RANKS * COMM_V5_RAILS * sizeof(CommV5Flag));
        l.ctl_off          = off;
        off = align4k(off + sizeof(CommV5CtlBlock));
        l.has_trace        = enable_trace;
        if (enable_trace) {
            l.trace_off = off;
            off = align4k(off + size_t(COMM_V5_TRACE_CAP) * sizeof(CommV5TraceRec));
        }
        l.total_bytes      = off;
        l.valid            = true;
        return l;
    }

    CommV5DevMem bind(uint8_t* base, uint32_t rank, uint32_t world, uint64_t epoch,
                      uint32_t single_thresh, uint64_t timeout_ns, uint32_t active_rails,
                      bool loopback, int cuda_dev) const {
        CommV5DevMem d{};
        d.decode_send        = base + decode_send_off;
        d.decode_recv        = base + decode_recv_off;
        d.prefill_send       = base + prefill_send_off;
        d.prefill_recv       = base + prefill_recv_off;
        d.flags              = reinterpret_cast<CommV5Flag*>(base + flags_off);
        d.ctl                = reinterpret_cast<CommV5CtlBlock*>(base + ctl_off);
        d.epoch              = epoch;
        d.rank               = rank;
        d.ranks              = world;
        d.single_rail_thresh = single_thresh;
        d.prefill_peer_bytes = prefill_peer_bytes;
        d.max_wait_ctas      = query_sm_count(cuda_dev);
        d.timeout_ns         = timeout_ns;
        d.loopback_mode      = loopback ? 1u : 0u;
        d.active_rails       = active_rails;
        d.trace_buf          = has_trace ? reinterpret_cast<CommV5TraceRec*>(base + trace_off) : nullptr;
        d.trace_enabled      = has_trace ? 1u : 0u;
        d.credit_fast        = 1u;
        return d;
    }
};

// Initialize flags, ring tags, and control state so ANY 64-bit initial_seq works cleanly
// (including 0, 2^32-5, 2^63-2, UINT64_MAX-2 where seq=0 is a real collective!).
bool init_gpu_ctl_state(CommV5DevMem& dev, int cuda_dev, uint64_t initial_seq) {
    if (!dev.gpu_ctl) return true;
    CommV5GpuCtl tmp{};
    for (uint32_t s = 0; s < COMM_V5_TOTAL_SLOTS; s++) {
        tmp.wait_done_seq[s] = initial_seq;
    }
    for (uint32_t s = 0; s < COMM_V5_DECODE_SLOTS; s++) {
        tmp.decode_slot_seq[s] = initial_seq;
    }
    tmp.work_tail = 0ull;
    tmp.cached_min_consumed = 0ull;
    for (uint32_t g = 0; g < COMM_V5_DECODE_GSLOTS; g++) {
        tmp.slot_credit_done_seq[g] = initial_seq;
    }
    if (cudaSetDevice(cuda_dev) != cudaSuccess) return false;
    if (cudaMemcpy(dev.gpu_ctl, &tmp, sizeof(tmp), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return (cudaStreamSynchronize(nullptr) == cudaSuccess);
}

// Read effective GPU ring producer tail on host (must be called after GPU quiescence).
// Fails closed if reading gpu_ctl->work_tail fails when gpu_ctl != nullptr; sums gpu_ctl + ctl
// tails so any null-gpu_ctl fallback submissions are also drained.
inline bool read_work_tail_host(const CommV5DevMem& dev, int cuda_dev, uint64_t& out_tail) {
    const uint64_t host_tail = dev.ctl ? __atomic_load_n(&dev.ctl->work_tail, __ATOMIC_ACQUIRE) : 0ull;
    if (dev.gpu_ctl) {
        uint64_t hbm_tail = 0ull;
        if (cudaSetDevice(cuda_dev) != cudaSuccess ||
            cudaMemcpy(&hbm_tail, &dev.gpu_ctl->work_tail, sizeof(hbm_tail), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        out_tail = hbm_tail + host_tail;
        return true;
    }
    out_tail = host_tail;
    return true;
}

bool has_any_submitted_host(const CommV5DevMem& dev, int cuda_dev, bool& out_submitted) {
    uint64_t tail = 0ull;
    if (!read_work_tail_host(dev, cuda_dev, tail)) return false;
    if (tail != 0ull) { out_submitted = true; return true; }
    if (dev.ctl) {
        for (uint32_t r = 0; r < dev.active_rails; r++) {
            if (__atomic_load_n(&dev.ctl->rail_consumed[r][0], __ATOMIC_ACQUIRE) != 0ull) {
                out_submitted = true;
                return true;
            }
        }
        for (uint32_t s = 0; s < COMM_V5_TOTAL_SLOTS; s++) {
            if (dev.ctl->slot_has_sent[s] != 0u) { out_submitted = true; return true; }
        }
    }
    if (dev.gpu_ctl) {
        uint32_t g_sent[COMM_V5_DECODE_GSLOTS] = {};
        if (cudaSetDevice(cuda_dev) != cudaSuccess ||
            cudaMemcpy(g_sent, dev.gpu_ctl->slot_has_sent, sizeof(g_sent), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        for (uint32_t g = 0; g < COMM_V5_DECODE_GSLOTS; g++) {
            if (g_sent[g] != 0u) { out_submitted = true; return true; }
        }
    }
    out_submitted = false;
    return true;
}

bool init_control_state(CommV5DevMem& dev, uint64_t epoch, uint64_t initial_seq, int cuda_dev) {
    std::memset(dev.ctl, 0, sizeof(CommV5CtlBlock));
    dev.ctl->epoch       = epoch;
    dev.ctl->initial_seq = initial_seq;
    for (uint32_t i = 0; i < COMM_V5_RING_CAP; i++) {
        dev.ctl->ring[i].tag = UINT64_MAX;  // Unused sentinel; first producer writes tag = 0
    }
    for (uint32_t s = 0; s < COMM_V5_DECODE_SLOTS; s++) {
        dev.ctl->decode_slot_seq[s] = initial_seq;
    }
    for (uint32_t s = 0; s < COMM_V5_PREFILL_SLOTS; s++) {
        dev.ctl->prefill_slot_seq[s] = initial_seq;
    }
    for (uint32_t s = 0; s < COMM_V5_TOTAL_SLOTS; s++) {
        dev.ctl->wait_done_seq[s] = initial_seq;
        for (uint32_t r = 0; r < COMM_V5_RAILS; r++) {
            dev.ctl->slot_send_done[r][s] = initial_seq;
        }
    }
    const size_t total_flags = size_t(COMM_V5_TOTAL_SLOTS) * COMM_V5_MAX_RANKS * COMM_V5_RAILS;
    for (size_t i = 0; i < total_flags; i++) {
        dev.flags[i].epoch      = 0ull;
        dev.flags[i].layout_tag = 0ull;
        dev.flags[i].seq        = initial_seq;
    }
    const bool ok = init_gpu_ctl_state(dev, cuda_dev, initial_seq);
    if (!ok) {
        record_first_err(dev.ctl, COMM_V5_ERR_CUDA);
    }
    aarch64_dmb_osh();
    return ok;
}

// ============================================================================
// 4. IB-Verbs Helpers & Prebuilt Per-Peer WR Templates
// ============================================================================
ibv_context* open_hca_by_name(const char* name) {
    if (!name || !name[0]) return nullptr;
    int n = 0;
    ibv_device** list = ibv_get_device_list(&n);
    if (!list) return nullptr;
    ibv_context* ctx = nullptr;
    for (int i = 0; i < n; i++) {
        if (std::strcmp(name, ibv_get_device_name(list[i])) == 0) {
            ctx = ibv_open_device(list[i]);
            break;
        }
    }
    ibv_free_device_list(list);
    return ctx;
}

int rail_gid_idx(const CommV5Config* cfg, uint32_t rail) {
    const int rail0 = (cfg->gid_idx >= 0) ? cfg->gid_idx : 3;
    return (rail == 1u && (cfg->gid_idx1_set != 0u || cfg->gid_idx1 > 0)) ? cfg->gid_idx1 : rail0;
}

bool gid_is_zero(const ibv_gid& gid) {
    for (uint8_t b : gid.raw) {
        if (b != 0u) return false;
    }
    return true;
}

bool transition_qp_init_rtr_rts(ibv_qp* qp, uint32_t port_num, int gid_idx,
                                uint32_t remote_qpn, const ibv_gid& remote_gid) {
    ibv_qp_attr attr{};
    attr.qp_state        = IBV_QPS_INIT;
    attr.pkey_index      = 0;
    attr.port_num        = static_cast<uint8_t>(port_num);
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) {
        return false;
    }

    std::memset(&attr, 0, sizeof(attr));
    attr.qp_state           = IBV_QPS_RTR;
    attr.path_mtu           = IBV_MTU_1024;  // Verified CRS812 MTU 1500
    attr.dest_qp_num        = remote_qpn;
    attr.rq_psn             = 0;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer      = 12;
    attr.ah_attr.is_global  = 1;
    attr.ah_attr.port_num   = static_cast<uint8_t>(port_num);
    attr.ah_attr.grh.dgid   = remote_gid;
    attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
    attr.ah_attr.grh.hop_limit  = 64;
    if (ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                      IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) {
        return false;
    }

    std::memset(&attr, 0, sizeof(attr));
    attr.qp_state      = IBV_QPS_RTS;
    attr.timeout       = 18;
    attr.retry_cnt     = 7;
    attr.rnr_retry     = 7;
    attr.sq_psn        = 0;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                      IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)) {
        return false;
    }
    return true;
}

struct PeerWrTemplate {
    ibv_sge     sge_data[2]{};
    ibv_sge     sge_flag{};
    ibv_send_wr wr_data{};
    ibv_send_wr wr_flag{};
    ibv_send_wr wr_flush{};         // 0-byte signaled RDMA_WRITE for idle unsignaled tail flush
    uint64_t    flag_payload[3]{};  // [0]=epoch, [1]=layout_tag, [2]=seq (24B inline RDMA_WRITE)

    void init(uint32_t lkey, uint32_t rkey, uint64_t remote_base, uint64_t epoch) {
        std::memset(this, 0, sizeof(*this));
        flag_payload[0]  = epoch;
        sge_data[0].lkey = lkey;
        sge_data[1].lkey = lkey;
        sge_flag.addr    = reinterpret_cast<uint64_t>(flag_payload);
        sge_flag.length  = sizeof(flag_payload);
        sge_flag.lkey    = 0u;  // IBV_SEND_INLINE needs no lkey

        wr_data.next         = &wr_flag;
        wr_data.sg_list      = sge_data;
        wr_data.num_sge      = 1;
        wr_data.opcode       = IBV_WR_RDMA_WRITE;
        wr_data.wr.rdma.rkey = rkey;

        wr_flag.next         = nullptr;
        wr_flag.sg_list      = &sge_flag;
        wr_flag.num_sge      = 1;
        wr_flag.opcode       = IBV_WR_RDMA_WRITE;
        wr_flag.wr.rdma.rkey = rkey;

        wr_flush.next                = nullptr;
        wr_flush.sg_list             = nullptr;
        wr_flush.num_sge             = 0;
        wr_flush.opcode              = IBV_WR_RDMA_WRITE;
        wr_flush.send_flags          = IBV_SEND_SIGNALED;
        wr_flush.wr.rdma.rkey        = rkey;
        wr_flush.wr.rdma.remote_addr = remote_base;
    }
};

struct SigEntry {
    uint64_t expected_wr_id;
    uint32_t wr_count;
    uint64_t ring_idx;
};

struct RailCtx {
    ibv_context*   ctx    = nullptr;
    ibv_pd*        raw_pd = nullptr;  // underlying PD (MR registration + teardown)
    ibv_td*        td     = nullptr;  // optional per-rail lockless CPU thread domain
    ibv_pd*        pd     = nullptr;  // parent_pd (or raw_pd fallback) used for QP/CQ creation
    ibv_cq*        cq     = nullptr;
    ibv_mr*        mr     = nullptr;
    ibv_qp*        qps[COMM_V5_MAX_RANKS]                  = {};
    uint32_t       remote_rkey[COMM_V5_MAX_RANKS]          = {};
    uint64_t       remote_addr[COMM_V5_MAX_RANKS]          = {};
    uint64_t       remote_decode_recv_off[COMM_V5_MAX_RANKS]  = {};
    uint64_t       remote_prefill_recv_off[COMM_V5_MAX_RANKS] = {};
    uint64_t       remote_flags_off[COMM_V5_MAX_RANKS]        = {};
    PeerWrTemplate tmpl[COMM_V5_MAX_RANKS]{};
    ibv_gid        local_gid{};
    uint32_t       port_num = 1;
    int            gid_idx  = 3;
};

// ============================================================================
// 5. Star TCP Bootstrap Helpers (Negotiated Geometry + Socket Deadlines)
// ============================================================================
struct QpExchangeMsgV5 {
    uint64_t magic;
    uint64_t epoch;
    uint64_t initial_seq;
    uint64_t decode_recv_off;
    uint64_t prefill_recv_off;
    uint64_t flags_off;
    uint32_t rank;
    uint32_t world;
    uint32_t active_rails;
    uint32_t prefill_peer_bytes;
    uint32_t single_rail_thresh;
    uint32_t prefill_slots;
    uint32_t rkey[COMM_V5_RAILS];
    uint64_t addr[COMM_V5_RAILS];
    uint8_t  gid[COMM_V5_RAILS][16];
    uint32_t qpn[COMM_V5_RAILS][COMM_V5_MAX_RANKS];
};

// Vision exchanges verified pack offers before the scheduler startup digest.
#if KIMI_VISION
static constexpr uint64_t COMM_V5_MAGIC = 0x4B494D49434D5641ull;  // "KIMICMVA"
#else
static constexpr uint64_t COMM_V5_MAGIC = 0x4B494D49434D5636ull;  // "KIMICMV6"
#endif

// Whether a peer's bootstrap hello describes the same transport geometry as this rank's own hello (`local`).
// Remote write offsets are computed from the local compile-time slot geometry (COMM_V5_DECODE_SLOT_BYTES, slot,
// parity and rank counts, prefill geometry), and every region offset up to the control block derives from it, so
// equal offsets mean an equal layout: a build with another slot size fails the bootstrap instead of writing at wrong
// offsets inside the peer's region.
static bool qp_hello_matches(const QpExchangeMsgV5& m, const QpExchangeMsgV5& local, uint32_t self_rank,
                             uint32_t expected_rank) {
    const bool layout_ok = (m.decode_recv_off == local.decode_recv_off &&
                            m.prefill_recv_off == local.prefill_recv_off &&
                            m.flags_off == local.flags_off);
    const bool ok = (m.magic == COMM_V5_MAGIC &&
                     m.rank == expected_rank &&
                     m.world == local.world &&
                     m.active_rails == local.active_rails &&
                     m.prefill_peer_bytes == local.prefill_peer_bytes &&
                     m.prefill_slots == local.prefill_slots &&
                     m.single_rail_thresh == local.single_rail_thresh &&
                     m.initial_seq == local.initial_seq &&
                     layout_ok);
    if (!ok) {
        std::fprintf(stderr,
            "[comm_v5 r%u] Bootstrap geometry mismatch vs peer rank=%u: "
            "prefill_peer_bytes=%u(local=%u) prefill_slots=%u(local=%u) rails=%u(local=%u) "
            "decode_recv_off=%llu(local=%llu) prefill_recv_off=%llu(local=%llu) flags_off=%llu(local=%llu)\n",
            self_rank, expected_rank,
            m.prefill_peer_bytes, local.prefill_peer_bytes,
            m.prefill_slots, local.prefill_slots,
            m.active_rails, local.active_rails,
            (unsigned long long)m.decode_recv_off, (unsigned long long)local.decode_recv_off,
            (unsigned long long)m.prefill_recv_off, (unsigned long long)local.prefill_recv_off,
            (unsigned long long)m.flags_off, (unsigned long long)local.flags_off);
    }
    return ok;
}

void set_socket_timeouts(int fd, int sec) {
    if (fd < 0) return;
    timeval tv{};
    tv.tv_sec  = sec;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

// The bootstrap sockets stay open as the control channel, where an idle follower waits for the next header with
// no deadline. Keepalive probes (after 30 s idle, every 10 s, 3 misses) close the channel about 60 s after the
// peer host vanished without a FIN / RST, instead of the system default of about two hours.
void set_ctrl_keepalive(int fd) {
    int on = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof(on));
#if defined(TCP_KEEPIDLE) && defined(TCP_KEEPINTVL) && defined(TCP_KEEPCNT)
    int idle = 30, intvl = 10, cnt = 3;
    ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
    ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
    ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
}

bool tcp_send_all(int fd, const void* buf, size_t len,
                  std::chrono::steady_clock::time_point deadline,
                  const CommV5CtlBlock* fault_ctl = nullptr) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (len > 0) {
        if (fault_ctl && ctl_has_fault(fault_ctl)) return false;
        auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) return false;
        pollfd pfd{fd, POLLOUT, 0};
        int slice_ms = static_cast<int>(std::min<long long>(rem, fault_ctl ? 50LL : 1000LL));
        int pr = ::poll(&pfd, 1, slice_ms);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (n <= 0) return false;
        p += n;
        len -= size_t(n);
    }
    return !(fault_ctl && ctl_has_fault(fault_ctl));
}

bool tcp_recv_all(int fd, void* buf, size_t len,
                  std::chrono::steady_clock::time_point deadline,
                  const CommV5CtlBlock* fault_ctl = nullptr) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (len > 0) {
        if (fault_ctl && ctl_has_fault(fault_ctl)) return false;
        auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) return false;
        pollfd pfd{fd, POLLIN, 0};
        int slice_ms = static_cast<int>(std::min<long long>(rem, fault_ctl ? 50LL : 1000LL));
        int pr = ::poll(&pfd, 1, slice_ms);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) return false;
        ssize_t n = ::recv(fd, p, len, MSG_DONTWAIT);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (n <= 0) return false;
        p += n;
        len -= size_t(n);
    }
    return !(fault_ctl && ctl_has_fault(fault_ctl));
}

// Receive an entire message on the persistent control channel:
// - If `wait_first_byte` is true (follower waiting between requests for a command header),
//   waits indefinitely until the first byte arrives (still checking fault_ctl & peer disconnect
//   every 50 ms), then enforces `timeout_ms` to complete any remaining bytes of that message.
// - If `wait_first_byte` is false (in-flight payload or handshake), enforces `timeout_ms`
//   immediately so a stalled coordinator mid-frame cannot strand followers forever.
bool tcp_recv_ctrl_msg(int fd, void* buf, size_t len, int timeout_ms,
                       bool wait_first_byte,
                       const CommV5CtlBlock* fault_ctl) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    bool deadline_armed = !wait_first_byte;
    std::chrono::steady_clock::time_point deadline{};
    if (deadline_armed) {
        deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    }
    while (len > 0) {
        if (fault_ctl && ctl_has_fault(fault_ctl)) return false;
        int slice_ms = 50;
        if (deadline_armed) {
            auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now()).count();
            if (rem <= 0) return false;
            slice_ms = static_cast<int>(std::min<long long>(rem, 50LL));
        }
        pollfd pfd{fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, slice_ms);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) return false;
        ssize_t n = ::recv(fd, p, len, MSG_DONTWAIT);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (n <= 0) return false;  // Peer closed / reset / error
        if (!deadline_armed) {
            deadline_armed = true;
            deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        }
        p += n;
        len -= size_t(n);
    }
    return !(fault_ctl && ctl_has_fault(fault_ctl));
}

int tcp_accept_with_deadline(int srv_fd, std::chrono::steady_clock::time_point deadline,
                             sockaddr_in* out_peer_addr = nullptr) {
    for (;;) {
        auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) return -1;
        pollfd pfd{srv_fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, static_cast<int>(std::min<long long>(rem, 1000LL)));
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) return -1;
        // srv_fd is SOCK_NONBLOCK, so spurious/stale poll readiness returns EAGAIN instead of blocking!
        sockaddr_in peer_sin{};
        socklen_t peer_len = sizeof(peer_sin);
        int cfd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&peer_sin), &peer_len);
        if (cfd < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (cfd >= 0 && out_peer_addr) *out_peer_addr = peer_sin;
        return cfd;
    }
}

int tcp_connect_with_deadline(const sockaddr_in& sin, std::chrono::steady_clock::time_point deadline,
                              const in_addr* bind_addr = nullptr) {
    while (std::chrono::steady_clock::now() < deadline) {
        int cfd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
        if (cfd < 0) return -1;
        if (bind_addr != nullptr) {
            sockaddr_in local_sin{};
            local_sin.sin_family = AF_INET;
            local_sin.sin_addr   = *bind_addr;
            local_sin.sin_port   = 0;
            if (::bind(cfd, reinterpret_cast<const sockaddr*>(&local_sin), sizeof(local_sin)) != 0) {
                ::close(cfd);
                return -1;
            }
        }
        int rc = ::connect(cfd, reinterpret_cast<const sockaddr*>(&sin), sizeof(sin));
        if (rc == 0) return cfd;
        if (errno == EINPROGRESS) {
            for (;;) {
                auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - std::chrono::steady_clock::now()).count();
                if (rem <= 0) { ::close(cfd); return -1; }
                pollfd pfd{cfd, POLLOUT, 0};
                int pr = ::poll(&pfd, 1, static_cast<int>(std::min<long long>(rem, 500LL)));
                if (pr == 0) continue;
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                int so_err = 0;
                socklen_t slen = sizeof(so_err);
                if (::getsockopt(cfd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
                    return cfd;
                }
                break;
            }
        }
        ::close(cfd);
        auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(std::min<long long>(rem, 100LL)));
    }
    return -1;
}

struct BootstrapFdsGuard {
    int srv_fd = -1;
    std::vector<int> peer_fds;
    ~BootstrapFdsGuard() {
        if (srv_fd >= 0) ::close(srv_fd);
        for (int fd : peer_fds) {
            if (fd >= 0) ::close(fd);
        }
    }
};

bool parse_host_port(const std::string& ep, std::string& host, uint16_t& port,
                     in_addr* out_addr = nullptr) {
    if (ep.empty()) return false;
    auto col = ep.rfind(':');
    if (col == std::string::npos) {
        host = ep;
        if (port == 0u) port = 29500u;
    } else {
        host = ep.substr(0, col);
        std::string pstr = ep.substr(col + 1);
        if (pstr.empty()) return false;
        char* endp = nullptr;
        long p = std::strtol(pstr.c_str(), &endp, 10);
        if (endp == pstr.c_str() || *endp != '\0' || p <= 0 || p > 65535) return false;
        port = static_cast<uint16_t>(p);
    }
    in_addr addr{};
    if (::inet_pton(AF_INET, host.c_str(), &addr) != 1) return false;
    if (out_addr) *out_addr = addr;
    return true;
}

inline uint32_t env_u32_or(const char* name, uint32_t def_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def_val;
    char* endp = nullptr;
    unsigned long val = std::strtoul(v, &endp, 10);
    if (endp == v) return def_val;
    return static_cast<uint32_t>(val);
}

inline void boost_proxy_thread_priority() {
    if (env_u32_or("KIMI_COMM_V5_PROXY_RT", 1u) == 0u) return;
    sched_param sp{};
    sp.sched_priority = 50;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0) {
        int rc = ::nice(-10);
        (void)rc;
    }
}

inline void dump_trace_summary(const CommV5TraceRec* buf, uint64_t total_count, uint32_t rank) {
    if (!buf || total_count == 0ull || rank != 0u) return;
    const uint64_t n_rec = std::min<uint64_t>(total_count, COMM_V5_TRACE_CAP);
    static const char* kSlotNames[COMM_V5_DECODE_SLOTS] = {
        "c_attn", "c_dr", "c_ms", "c_up", "c_argm", "c_aux"
    };
    auto pct = [](std::vector<double>& v, double p) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        size_t idx = static_cast<size_t>(p * double(v.size() - 1));
        return v[idx];
    };
    for (uint32_t s = 0u; s < COMM_V5_DECODE_SLOTS; s++) {
        std::vector<double> v_cred, v_stage, v_rtt, v_skew, v_red, v_cprep, v_cpost;
        for (uint64_t i = 0ull; i < n_rec; i++) {
            const CommV5TraceRec& r = buf[i];
            if (r.slot != s || r.t_enter_ns == 0ull || r.t_doorbell_ns < r.t_enter_ns) continue;
            if (r.t_credit_ns >= r.t_enter_ns) {
                v_cred.push_back(double(r.t_credit_ns - r.t_enter_ns) * 1e-3);
                if (r.t_doorbell_ns >= r.t_credit_ns) {
                    v_stage.push_back(double(r.t_doorbell_ns - r.t_credit_ns) * 1e-3);
                }
            }
            if (r.t_first_rx_ns >= r.t_doorbell_ns) {
                v_rtt.push_back(double(r.t_first_rx_ns - r.t_doorbell_ns) * 1e-3);
            }
            if (r.t_last_rx_ns >= r.t_first_rx_ns && r.t_first_rx_ns > 0ull) {
                v_skew.push_back(double(r.t_last_rx_ns - r.t_first_rx_ns) * 1e-3);
            }
            if (r.t_exit_ns >= r.t_last_rx_ns && r.t_last_rx_ns > 0ull) {
                v_red.push_back(double(r.t_exit_ns - r.t_last_rx_ns) * 1e-3);
            }
            v_cprep.push_back(double(r.cpu_prep_ns) * 1e-3);
            v_cpost.push_back(double(r.cpu_post_ns) * 1e-3);
        }
        if (v_rtt.empty()) continue;
        std::fprintf(stderr,
            "[comm_v5 trace r%u slot=%u(%s) n=%zu] p50(us): credit=%.2f stage=%.2f min_rtt=%.2f skew=%.2f reduce=%.2f | "
            "cpu_prep=%.2f cpu_post=%.2f | p95_skew=%.2f p95_rtt=%.2f\n",
            rank, s, kSlotNames[s], v_rtt.size(),
            pct(v_cred, 0.50), pct(v_stage, 0.50), pct(v_rtt, 0.50), pct(v_skew, 0.50), pct(v_red, 0.50),
            pct(v_cprep, 0.50), pct(v_cpost, 0.50),
            pct(v_skew, 0.95), pct(v_rtt, 0.95));
    }
}

inline void build_ms_owner_segments(
    uint32_t shared_send_off, uint32_t shared_bytes,
    uint32_t routed_send_off, uint32_t routed_bytes,
    uint32_t seg_off, uint32_t seg_len,
    int& out_nseg, uint32_t out_off[2], uint32_t out_len[2])
{
    out_nseg = 0;
    if (seg_len == 0u) return;
    const uint32_t seg_end = seg_off + seg_len;
    if (shared_bytes > 0u) {
        uint32_t a0 = std::max(seg_off, 0u);
        uint32_t a1 = std::min(seg_end, shared_bytes);
        if (a1 > a0) {
            out_off[out_nseg] = shared_send_off + a0;
            out_len[out_nseg] = a1 - a0;
            out_nseg++;
        }
    }
    if (routed_bytes > 0u) {
        uint32_t b0 = std::max(seg_off, shared_bytes);
        uint32_t b1 = std::min(seg_end, shared_bytes + routed_bytes);
        if (b1 > b0) {
            out_off[out_nseg] = routed_send_off + (b0 - shared_bytes);
            out_len[out_nseg] = b1 - b0;
            out_nseg++;
        }
    }
}

inline void rail_split_span(uint32_t total_bytes, uint32_t single_thresh,
                            uint32_t active_rails, uint32_t rail_id,
                            bool& rail_participates, uint32_t& part_off, uint32_t& part_len) {
    if (active_rails <= 1u || total_bytes <= single_thresh) {
        rail_participates = (rail_id == 0u);
        part_off = 0u;
        part_len = rail_participates ? total_bytes : 0u;
        return;
    }
    rail_participates = true;
    uint32_t half = ((total_bytes / 2u) + 63u) & ~63u;
    if (rail_id == 0u) {
        part_off = 0u;
        part_len = std::min(half, total_bytes);
    } else {
        part_off = half;
        part_len = (total_bytes > half) ? (total_bytes - half) : 0u;
    }
}


// Per-rail completion state of CommV5Handle::proxy_loop: per-QP in-flight / unsignaled WR counts,
// the FIFO of signaled WRs matched against CQEs, and the per-gslot send credits they retire.
struct ProxyRailState {
    static constexpr uint32_t FIFO_CAP = 256u;

    const CommV5DevMem&      dev;
    RailCtx*                 rc;
    CommV5CtlBlock*          ctl;
    const std::atomic<bool>& running;
    uint32_t                 rail_id;
    uint32_t                 max_send_wr;

    uint32_t qp_in_flight[COMM_V5_MAX_RANKS] = {};
    uint32_t qp_unsig[COMM_V5_MAX_RANKS]     = {};
    uint64_t qp_last_ridx[COMM_V5_MAX_RANKS] = {};
    uint64_t qp_done_ridx[COMM_V5_MAX_RANKS] = {};
    bool     qp_has_done[COMM_V5_MAX_RANKS]  = {};
    uint64_t qp_wr_nonce[COMM_V5_MAX_RANKS]  = {};
    uint32_t total_cqe_pending               = 0u;
    uint32_t total_unsig_pending             = 0u;
    uint32_t max_in_flight                   = 0u;

    SigEntry sig_fifo[COMM_V5_MAX_RANKS][FIFO_CAP]{};
    uint32_t fifo_head[COMM_V5_MAX_RANKS] = {};
    uint32_t fifo_tail[COMM_V5_MAX_RANKS] = {};

    uint64_t slot_pending_ridx[COMM_V5_TOTAL_SLOTS] = {};
    uint64_t slot_pending_seq[COMM_V5_TOTAL_SLOTS]  = {};
    bool     slot_pending[COMM_V5_TOTAL_SLOTS]      = {};

    ProxyRailState(const CommV5DevMem& d, RailCtx* r, const std::atomic<bool>& run,
                   uint32_t rail, uint32_t send_wr)
        : dev(d), rc(r), ctl(d.ctl), running(run), rail_id(rail), max_send_wr(send_wr) {}

    void record_err(CommV5Status st) { record_first_err(ctl, st); }

    void update_slot_credits() {
        bool any_peer    = false;
        uint64_t min_rid = 0ull;
        for (uint32_t p = 0; p < dev.ranks; p++) {
            if (p == dev.rank || !rc->qps[p]) continue;
            if (!qp_has_done[p]) return;
            if (!any_peer || !ridx_ge_u64(qp_done_ridx[p], min_rid)) {
                min_rid  = qp_done_ridx[p];
                any_peer = true;
            }
        }
        if (!any_peer) return;
        for (uint32_t s = 0; s < COMM_V5_TOTAL_SLOTS; s++) {
            if (slot_pending[s] && ridx_ge_u64(min_rid, slot_pending_ridx[s])) {
                __atomic_store_n(&ctl->slot_send_done[rail_id][s], slot_pending_seq[s], __ATOMIC_RELEASE);
                slot_pending[s] = false;
            }
        }
    }

    bool drain_cq() {
        ibv_wc wc[32];
        int got = ibv_poll_cq(rc->cq, 32, wc);
        if (got < 0) {
            std::fprintf(stderr, "[comm_v5 r%u rail%u] ibv_poll_cq failed (%d)\n",
                         dev.rank, rail_id, got);
            record_err(COMM_V5_ERR_IBV_WC);
            return false;
        }
        for (int i = 0; i < got; i++) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                std::fprintf(stderr, "[comm_v5 r%u rail%u] WC error status=%d wr_id=0x%llx\n",
                             dev.rank, rail_id, int(wc[i].status),
                             static_cast<unsigned long long>(wc[i].wr_id));
                record_err(COMM_V5_ERR_IBV_WC);
                return false;
            }
            const uint32_t peer = static_cast<uint32_t>((wc[i].wr_id >> 56u) & 0xFFu);
            if (peer >= dev.ranks || !rc->qps[peer] || fifo_head[peer] == fifo_tail[peer]) {
                std::fprintf(stderr, "[comm_v5 r%u rail%u] Unexpected CQE peer=%u wr_id=0x%llx\n",
                             dev.rank, rail_id, peer, static_cast<unsigned long long>(wc[i].wr_id));
                record_err(COMM_V5_ERR_IBV_WC);
                return false;
            }
            SigEntry e = sig_fifo[peer][fifo_head[peer] % FIFO_CAP];
            if (wc[i].wr_id != e.expected_wr_id) {
                std::fprintf(stderr, "[comm_v5 r%u rail%u] CQE wr_id mismatch peer=%u got=0x%llx want=0x%llx\n",
                             dev.rank, rail_id, peer,
                             static_cast<unsigned long long>(wc[i].wr_id),
                             static_cast<unsigned long long>(e.expected_wr_id));
                record_err(COMM_V5_ERR_IBV_WC);
                return false;
            }
            fifo_head[peer]++;
            if (total_cqe_pending > 0u) total_cqe_pending--;
            qp_in_flight[peer] = (e.wr_count >= qp_in_flight[peer])
                ? 0u : (qp_in_flight[peer] - e.wr_count);
            if (!qp_has_done[peer] || ridx_ge_u64(e.ring_idx, qp_done_ridx[peer])) {
                qp_done_ridx[peer] = e.ring_idx;
                qp_has_done[peer]  = true;
            }
        }
        if (got > 0) {
            uint32_t m_if = 0u;
            for (uint32_t p = 0u; p < dev.ranks; p++) {
                if (qp_in_flight[p] > m_if) m_if = qp_in_flight[p];
            }
            max_in_flight = m_if;
            update_slot_credits();
        }
        return true;
    }

    bool flush_unsignaled_tails(bool allow_during_stop) {
        if (total_unsig_pending == 0u) return true;
        for (uint32_t peer = 0; peer < dev.ranks; peer++) {
            if (peer == dev.rank || !rc->qps[peer] || qp_unsig[peer] == 0u) continue;
            while ((qp_in_flight[peer] + 1u > max_send_wr ||
                    (fifo_tail[peer] - fifo_head[peer]) >= (FIFO_CAP - 1u)) &&
                   (allow_during_stop || running.load(std::memory_order_relaxed))) {
                if (!drain_cq()) return false;
                if (!allow_during_stop && ctl_has_fault(ctl)) return false;
            }
            const uint64_t nonce = ++qp_wr_nonce[peer];
            const uint64_t wr_id = (uint64_t(peer) << 56u) | (nonce & 0x00FFFFFFFFFFFFFFull);
            const uint32_t retire_cnt = qp_unsig[peer] + 1u;
            total_unsig_pending -= qp_unsig[peer];
            qp_in_flight[peer] += 1u;
            if (qp_in_flight[peer] > max_in_flight) max_in_flight = qp_in_flight[peer];
            qp_unsig[peer]      = 0u;
            sig_fifo[peer][fifo_tail[peer] % FIFO_CAP] = {wr_id, retire_cnt, qp_last_ridx[peer]};
            fifo_tail[peer]++;
            total_cqe_pending++;

            PeerWrTemplate& t = rc->tmpl[peer];
            t.wr_flush.wr_id  = wr_id;
            ibv_send_wr* bad  = nullptr;
            if (ibv_post_send(rc->qps[peer], &t.wr_flush, &bad) != 0) {
                record_err(COMM_V5_ERR_IBV_POST);
                return false;
            }
        }
        return true;
    }

    // Per-QP SQ headroom before posting one work item (callers skip this while max_in_flight leaves
    // ample credit). Returns false when the loop must stop; loop_err is set for CQ errors only, a
    // fault/stop observed while waiting exits cleanly as before.
    bool make_sq_headroom(bool& loop_err) {
        uint32_t recomputed_max = 0u;
        for (uint32_t step = 1u; step < dev.ranks; step++) {
            const uint32_t peer = (dev.rank + step) % dev.ranks;
            if (!rc->qps[peer]) continue;
            while ((qp_in_flight[peer] + 2u > max_send_wr ||
                    (fifo_tail[peer] - fifo_head[peer]) >= (FIFO_CAP - 2u)) &&
                   running.load(std::memory_order_relaxed)) {
                if (!drain_cq()) { loop_err = true; return false; }
                if (ctl_has_fault(ctl)) return false;
            }
            if (qp_in_flight[peer] > recomputed_max) recomputed_max = qp_in_flight[peer];
        }
        max_in_flight = recomputed_max;
        return true;
    }

    // Shutdown drain: flush unsignaled tails and reap every outstanding CQE. Returns true when clean.
    bool shutdown_drain() {
        if (!flush_unsignaled_tails(true)) return false;
        for (int k = 0; k < 5000; k++) {
            uint32_t rem = 0;
            for (uint32_t p = 0; p < dev.ranks; p++) rem += (fifo_tail[p] - fifo_head[p]);
            if (rem == 0) break;
            if (!drain_cq()) return false;
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        for (uint32_t p = 0; p < dev.ranks; p++) {
            if (fifo_tail[p] != fifo_head[p] || qp_unsig[p] != 0u) return false;
        }
        return true;
    }
};

// Work-item fields the per-peer segment builder needs (read once from the ring entry).
struct ProxyItemArgs {
    uint32_t op;
    uint32_t slot;
    uint32_t bytes;
    uint32_t wflags;
    uint32_t chunk_rows;
    uint32_t parity;
    uint32_t pf_phase;
    uint32_t global_slot;
    uint32_t aux1;
    uint32_t part_off;  // Decode rail split of `bytes` (non-MS_OWNER ops)
    uint32_t part_len;
    bool     is_prefill;
};

// RDMA source / destination offsets and source segments of one work item for one peer.
struct PeerSegs {
    uint32_t dest_slot_rank = 0u;
    uint64_t src_slot_off   = 0ull;
    uint64_t dst_remote_off = 0ull;
    uint32_t seg_remote_off = 0u;
    uint32_t seg_src_off[2] = {};
    uint32_t seg_src_len[2] = {};
    int      nseg           = 0;
};

CommV5Status proxy_peer_segments(const RegionLayout& layout, const RailCtx* rc, const CommV5DevMem& dev,
                                 uint32_t rail_id, const ProxyItemArgs& a, uint32_t peer, PeerSegs& o) {
    const CommV5CtlBlock* ctl = dev.ctl;
    o.dest_slot_rank = dev.loopback_mode ? peer : dev.rank;
    if (!a.is_prefill) {
        const bool parity_send = (a.wflags & COMM_V5_WFLAG_DEC_PARITY_SEND) != 0u;
        o.src_slot_off = layout.decode_send_off +
            uint64_t(parity_send ? (COMM_V5_DECODE_SLOTS + a.global_slot) : a.slot) * COMM_V5_DECODE_SLOT_BYTES;
        const uint64_t bank = uint64_t(a.slot) * COMM_V5_DECODE_PARITIES + a.parity;
        o.dst_remote_off = rc->remote_decode_recv_off[peer] +
            (bank * COMM_V5_MAX_RANKS + o.dest_slot_rank) * COMM_V5_DECODE_SLOT_BYTES;
        if (a.op != COMM_V5_OP_DECODE_MS_OWNER) {
            o.seg_remote_off = a.part_off;
            if (a.part_len > 0u) {
                o.nseg           = 1;
                o.seg_src_off[0] = a.part_off;
                o.seg_src_len[0] = a.part_len;
            }
            return COMM_V5_OK;
        }
        // Ragged descriptor of this item's parity send bank (gslot), never the other parity's.
        const uint32_t routed_bytes    = ctl->dec_ms_routed_bytes[a.global_slot];
        const uint32_t routed_send_off = a.aux1;
        const uint32_t shared_bytes    = ctl->dec_ms_peer_bytes[a.global_slot][peer];
        const uint32_t shared_send_off = ctl->dec_ms_peer_send_off[a.global_slot][peer];
        const uint64_t total_b64       = uint64_t(shared_bytes) + uint64_t(routed_bytes);
        if (total_b64 > COMM_V5_DECODE_SLOT_BYTES ||
            uint64_t(shared_send_off) + shared_bytes > COMM_V5_DECODE_SLOT_BYTES ||
            uint64_t(routed_send_off) + routed_bytes > COMM_V5_DECODE_SLOT_BYTES) {
            return COMM_V5_ERR_GPU_OVERFLOW;
        }
        bool dummy_act = false;
        uint32_t p_off = 0u, p_len = 0u;
        rail_split_span(static_cast<uint32_t>(total_b64), dev.single_rail_thresh, dev.active_rails, rail_id,
                        dummy_act, p_off, p_len);
        o.seg_remote_off = p_off;
        build_ms_owner_segments(shared_send_off, shared_bytes, routed_send_off, routed_bytes,
                                p_off, p_len, o.nseg, o.seg_src_off, o.seg_src_len);
        return COMM_V5_OK;
    }

    uint64_t slice_bytes64 = 0ull;
    uint32_t src_owner = dev.rank;
    if (a.op == COMM_V5_OP_PREFILL_SCATTER) {
        uint32_t s_rows = kimi_comm_v5_owner_row_count(peer, a.chunk_rows, dev.ranks);
        slice_bytes64 = uint64_t(s_rows) * uint64_t(a.bytes);
        src_owner = peer;
    } else if (a.op == COMM_V5_OP_PREFILL_GATHER) {
        uint32_t s_rows = kimi_comm_v5_owner_row_count(dev.rank, a.chunk_rows, dev.ranks);
        slice_bytes64 = uint64_t(s_rows) * uint64_t(a.bytes);
        src_owner = dev.rank;
    } else if (a.op == COMM_V5_OP_ALLGATHER_BULK) {
        slice_bytes64 = uint64_t(a.bytes);
        src_owner = dev.rank;
    } else if (a.op == COMM_V5_OP_PREFILL_COL_SCAT) {
        slice_bytes64 = uint64_t(ctl->pf_peer_bytes[a.slot][peer]);
        src_owner = peer;
    } else {
        return COMM_V5_ERR_INVALID_ARG;
    }
    if (slice_bytes64 > uint64_t(layout.prefill_peer_bytes)) return COMM_V5_ERR_GPU_OVERFLOW;
    bool dummy_act = false;
    uint32_t p_off = 0u, p_len = 0u;
    rail_split_span(static_cast<uint32_t>(slice_bytes64), dev.single_rail_thresh, dev.active_rails, rail_id,
                    dummy_act, p_off, p_len);
    o.src_slot_off = layout.prefill_send_off +
        (uint64_t(a.slot) * COMM_V5_MAX_RANKS + src_owner) * layout.prefill_peer_bytes;
    o.dst_remote_off = rc->remote_prefill_recv_off[peer] +
        (uint64_t(a.slot * 2u + a.pf_phase) * COMM_V5_MAX_RANKS + o.dest_slot_rank) * layout.prefill_peer_bytes;
    o.seg_remote_off = p_off;
    if (p_len > 0u) {
        o.nseg           = 1;
        o.seg_src_off[0] = p_off;
        o.seg_src_len[0] = p_len;
    }
    return COMM_V5_OK;
}

}  // namespace

// ============================================================================
// 6. Real IB-Verbs Dual-Rail Handle
// ============================================================================
struct CommV5Handle {
    StrictHostNumaVmm region;
    RegionLayout      layout{};
    CommV5DevMem      dev{};
    RailCtx*          rails[COMM_V5_RAILS] = {nullptr, nullptr};
    std::thread       threads[COMM_V5_RAILS];
    std::atomic<bool> running{false};
    std::vector<int>  ctrl_fds;
#if KIMI_VISION
    int vision_listener = -1;
    sockaddr_in vision_local{}, vision_root{}, vision_peer[COMM_V5_MAX_RANKS]{};
#endif
    uint32_t          max_send_wr                      = 64u;
    uint32_t          signal_interval                  = 1u;
    uint32_t          max_inline_data                  = 512u;
    int               proxy_cores[2]                   = {-1, -1};
    int               cuda_dev                         = 0;
    bool              trace_enabled                    = false;
    std::atomic<uint64_t> trace_count{0ull};
    std::atomic<bool> rail_drained_clean[COMM_V5_RAILS]{true, true};

    void record_err(CommV5Status st) {
        record_first_err(dev.ctl, st);
    }

    void proxy_loop(uint32_t rail_id) {
        pin_thread_to_core(proxy_cores[rail_id]);
        boost_proxy_thread_priority();
        RailCtx* rc         = rails[rail_id];
        CommV5CtlBlock* ctl = dev.ctl;
        const uint64_t base_addr = reinterpret_cast<uint64_t>(region.ptr);
        static constexpr uint32_t FIFO_CAP = ProxyRailState::FIFO_CAP;

        uint64_t next_idx = 0ull;  // Exact 0-based ring tag expected
        ProxyRailState ps(dev, rc, running, rail_id, max_send_wr);

        const uint32_t sig_wrs = (signal_interval <= 1u)
            ? 1u
            : static_cast<uint32_t>(std::max<uint64_t>(
                  2ull, std::min<uint64_t>(uint64_t(signal_interval) * 2ull, uint64_t(max_send_wr) / 2ull)));

        const uint64_t idle_flush_ns = uint64_t(250u) * 1000ull;
        const bool     do_trace      = trace_enabled && (dev.trace_buf != nullptr) && (rail_id == 0u);
        uint32_t       idle_spins    = 0u;
        uint64_t       idle_t0_ns    = 0ull;

        bool loop_err = false;
        while (running.load(std::memory_order_relaxed) && !loop_err) {

            const uint32_t ring_pos = static_cast<uint32_t>(next_idx % COMM_V5_RING_CAP);
            CommV5WorkItem* w       = &ctl->ring[ring_pos];

            uint64_t seen = __atomic_load_n(&w->tag, __ATOMIC_ACQUIRE);
            if (__builtin_expect(seen != next_idx, 1)) {
                if (idle_spins == 0u) {
                    idle_t0_ns = (ps.total_unsig_pending > 0u) ? read_steady_ns_fast() : 0ull;
                }
                idle_spins++;
                if ((idle_spins & 31u) == 0u) {
                    if (ps.total_cqe_pending > 0u && !ps.drain_cq()) { loop_err = true; break; }
                    if (ps.total_unsig_pending > 0u && (read_steady_ns_fast() - idle_t0_ns) >= idle_flush_ns) {
                        if (!ps.flush_unsignaled_tails(false)) { loop_err = true; break; }
                        idle_t0_ns = read_steady_ns_fast();
                    }
                }
                if ((idle_spins & 63u) == 0u && ctl_has_fault(ctl)) break;
                if (idle_spins >= 8u) {
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#endif
                }
                continue;
            }
            idle_spins = 0u;
            const uint64_t trace_c0 = __builtin_expect(do_trace, 0) ? read_steady_ns_fast() : 0ull;
            // __ATOMIC_ACQUIRE (ldar on aarch64) already orders w->* loads after w->tag.

            const uint64_t w_epoch    = w->epoch;
            const uint64_t seq        = w->seq;
            const uint64_t layout_tag = w->layout_tag;
            const uint32_t op         = w->op;
            const uint32_t slot     = w->slot;
            const uint32_t bytes    = w->bytes;
            const uint32_t wflags   = w->flags;
            const bool is_prefill   = (wflags & 1u) != 0u;
            const uint32_t parity   = static_cast<uint32_t>(seq & 1ull);
            const uint32_t pf_phase = (op == COMM_V5_OP_PREFILL_GATHER || op == COMM_V5_OP_ALLGATHER_BULK) ? 1u : 0u;
            const uint32_t global_slot = is_prefill
                ? (COMM_V5_DECODE_GSLOTS + slot * 2u + pf_phase)
                : (slot * COMM_V5_DECODE_PARITIES + parity);

            if (w_epoch != dev.epoch) {
                record_err(COMM_V5_ERR_EPOCH_MISMATCH);
                loop_err = true;
                break;
            }
            if ((!is_prefill && (slot >= COMM_V5_DECODE_SLOTS || bytes > COMM_V5_DECODE_SLOT_BYTES)) ||
                (is_prefill && (slot >= COMM_V5_PREFILL_SLOTS || dev.loopback_mode != 0u))) {
                record_err(COMM_V5_ERR_GPU_OVERFLOW);
                loop_err = true;
                break;
            }

            uint32_t ref_bytes  = ((op == COMM_V5_OP_ALLGATHER_RAG || op == COMM_V5_OP_DECODE_MS_OWNER) && w->aux0 > 0u)
                ? w->aux0 : bytes;
            uint32_t chunk_rows = (wflags >> 16u) & 0xFFFFu;

            bool rail_active = true;
            uint32_t part_off = 0u, part_len = 0u;
            if (!is_prefill) {
                if (dev.active_rails <= 1u || ref_bytes <= dev.single_rail_thresh) {
                    rail_active = (rail_id == 0u);
                    part_off = 0u;
                    part_len = rail_active ? bytes : 0u;
                } else {
                    rail_active = true;
                    uint32_t half = ((bytes / 2u) + 63u) & ~63u;
                    part_off = (rail_id == 0u) ? 0u : half;
                    part_len = (rail_id == 0u) ? std::min(half, bytes)
                                               : ((bytes > half) ? (bytes - half) : 0u);
                }
            } else {
                rail_active = (dev.active_rails > 1u) ? true : (rail_id == 0u);
            }

            if (!rail_active) {
                if (ps.total_cqe_pending > 0u && !ps.drain_cq()) { loop_err = true; break; }
                __atomic_store_n(&ctl->slot_send_done[rail_id][global_slot], seq, __ATOMIC_RELEASE);
                next_idx++;
                __atomic_store_n(&ctl->rail_consumed[rail_id][0], next_idx, __ATOMIC_RELEASE);
                continue;
            }

            // Ensure per-QP SQ headroom BEFORE posting (fast-path skips 5-peer loop when SQ has ample credit!)
            if (__builtin_expect(ps.max_in_flight + 2u > max_send_wr || ps.total_cqe_pending >= (FIFO_CAP / 2u), 0)) {
                if (!ps.make_sq_headroom(loop_err)) break;
            }

            ps.slot_pending_ridx[global_slot] = next_idx;
            ps.slot_pending_seq[global_slot]  = seq;
            ps.slot_pending[global_slot]      = true;

            const uint64_t trace_c1 = __builtin_expect(do_trace && !is_prefill, 0) ? read_steady_ns_fast() : 0ull;
            const ProxyItemArgs item{op, slot, bytes, wflags, chunk_rows, parity, pf_phase, global_slot,
                                     w->aux1, part_off, part_len, is_prefill};

            // Deterministic staggered peer posting permutation: (rank + step) % ranks!
            for (uint32_t step = 1u; step < dev.ranks; step++) {
                const uint32_t peer = (dev.rank + step) % dev.ranks;
                if (!rc->qps[peer]) continue;

                PeerSegs sg{};
                const CommV5Status seg_st = proxy_peer_segments(layout, rc, dev, rail_id, item, peer, sg);
                if (seg_st != COMM_V5_OK) {
                    record_err(seg_st);
                    loop_err = true;
                    break;
                }

                const uint64_t peer_flag_off = rc->remote_flags_off[peer] +
                    ((uint64_t(global_slot) * COMM_V5_MAX_RANKS + sg.dest_slot_rank) * COMM_V5_RAILS + rail_id)
                    * sizeof(CommV5Flag);

                const uint32_t wrs_now = (sg.nseg > 0) ? 2u : 1u;
                ps.qp_in_flight[peer] += wrs_now;
                if (ps.qp_in_flight[peer] > ps.max_in_flight) ps.max_in_flight = ps.qp_in_flight[peer];
                ps.qp_unsig[peer]      += wrs_now;
                ps.total_unsig_pending += wrs_now;
                ps.qp_last_ridx[peer]   = next_idx;

                const bool must_signal = (signal_interval <= 1u) ||
                                         (ps.qp_unsig[peer] >= sig_wrs) ||
                                         (ps.qp_in_flight[peer] + 2u >= max_send_wr);
                const uint64_t nonce = must_signal ? (++ps.qp_wr_nonce[peer]) : ps.qp_wr_nonce[peer];
                const uint64_t wr_id = (uint64_t(peer) << 56u) | (nonce & 0x00FFFFFFFFFFFFFFull);

                if (must_signal) {
                    const uint32_t retire_cnt = ps.qp_unsig[peer];
                    ps.total_unsig_pending -= retire_cnt;
                    ps.qp_unsig[peer] = 0u;
                    ps.sig_fifo[peer][ps.fifo_tail[peer] % FIFO_CAP] = {wr_id, retire_cnt, next_idx};
                    ps.fifo_tail[peer]++;
                    ps.total_cqe_pending++;
                }

                PeerWrTemplate& t = rc->tmpl[peer];
                t.flag_payload[1] = layout_tag;
                t.flag_payload[2] = seq;

                t.wr_flag.wr_id               = wr_id;
                t.wr_flag.send_flags          = static_cast<unsigned int>(IBV_SEND_INLINE) |
                                                (must_signal ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u);
                t.wr_flag.wr.rdma.remote_addr = rc->remote_addr[peer] + peer_flag_off;

                ibv_send_wr* head = &t.wr_flag;
                if (sg.nseg > 0) {
                    uint32_t total_seg_len = 0u;
                    for (int si = 0; si < sg.nseg; si++) {
                        t.sge_data[si].addr   = base_addr + sg.src_slot_off + sg.seg_src_off[si];
                        t.sge_data[si].length = sg.seg_src_len[si];
                        total_seg_len += sg.seg_src_len[si];
                    }
                    t.wr_data.num_sge    = sg.nseg;
                    t.wr_data.wr_id      = wr_id;
                    t.wr_data.send_flags = (sg.nseg == 1 && total_seg_len <= max_inline_data)
                        ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u;
                    t.wr_data.wr.rdma.remote_addr = rc->remote_addr[peer] + sg.dst_remote_off + sg.seg_remote_off;
                    head = &t.wr_data;
                }

                ibv_send_wr* bad = nullptr;
                if (ibv_post_send(rc->qps[peer], head, &bad) != 0) {
                    std::fprintf(stderr, "[comm_v5 r%u rail%u] ibv_post_send failed peer=%u in_flight=%u/%u\n",
                                 dev.rank, rail_id, peer, ps.qp_in_flight[peer], max_send_wr);
                    record_err(COMM_V5_ERR_IBV_POST);
                    loop_err = true;
                    break;
                }
            }
            if (loop_err) break;

            if (__builtin_expect(do_trace && !is_prefill, 0)) {
                const uint64_t trace_c2 = read_steady_ns_fast();
                CommV5TraceRec& tr = dev.trace_buf[next_idx & (COMM_V5_TRACE_CAP - 1u)];
                tr.cpu_prep_ns = static_cast<uint32_t>(trace_c1 - trace_c0);
                tr.cpu_post_ns = static_cast<uint32_t>(trace_c2 - trace_c1);
                trace_count.fetch_add(1ull, std::memory_order_relaxed);
            }

            next_idx++;
            __atomic_store_n(&ctl->rail_consumed[rail_id][0], next_idx, __ATOMIC_RELEASE);
        }

        // Shutdown drain: flush any unsignaled tails and reap all outstanding CQEs!
        const bool drained = !loop_err && ps.shutdown_drain();
        rail_drained_clean[rail_id].store(drained, std::memory_order_release);
    }

    void teardown() {
        // 1. If healthy, drain GPU work AND outbound ring entries BEFORE stopping proxies
        //    so the final outbound collective is never dropped while a peer waits on it!
        bool gpu_quiesced = true;
        if (dev.ctl && !ctl_has_fault(dev.ctl)) {
            if (region.ptr) {
                if (cudaSetDevice(cuda_dev) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                    std::fprintf(stderr, "[comm_v5] WARNING: GPU quiescence sync failed during teardown\n");
                    gpu_quiesced = false;
                }
            }
            if (gpu_quiesced && running.load(std::memory_order_acquire)) {
                uint64_t tail = 0ull;
                if (!read_work_tail_host(dev, cuda_dev, tail)) {
                    std::fprintf(stderr, "[comm_v5] WARNING: failed to read gpu_ctl->work_tail during teardown\n");
                    record_err(COMM_V5_ERR_CUDA);
                } else {
                    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                    bool all_caught_up = false;
                    while (std::chrono::steady_clock::now() < dl && !ctl_has_fault(dev.ctl)) {
                        all_caught_up = true;
                        for (uint32_t r = 0; r < dev.active_rails; r++) {
                            if (__atomic_load_n(&dev.ctl->rail_consumed[r][0], __ATOMIC_ACQUIRE) != tail) {
                                all_caught_up = false;
                                break;
                            }
                        }
                        if (all_caught_up) break;
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                    if (!all_caught_up) {
                        std::fprintf(stderr, "[comm_v5] WARNING: teardown timed out with undrained ring entries\n");
                        record_err(COMM_V5_ERR_STOPPED);
                    }
                }
            }
        }

        // 2. Signal stop so any blocked GPU poll or proxy loop aborts cleanly
        ctl_signal_stop(dev.ctl);

        // 3. Ensure GPU is synchronized (covers fault-abort teardown too) BEFORE touching QPs/MRs/VMM!
        if (region.ptr) {
            if (cudaSetDevice(cuda_dev) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "[comm_v5] WARNING: GPU quiescence sync failed during teardown\n");
                gpu_quiesced = false;
            }
        }

        // 3. Stop and join proxy threads
        running.store(false, std::memory_order_release);
        for (uint32_t r = 0; r < COMM_V5_RAILS; r++) {
            if (threads[r].joinable()) threads[r].join();
        }

        if (trace_enabled && dev.trace_buf) {
            dump_trace_summary(dev.trace_buf, trace_count.load(std::memory_order_acquire), dev.rank);
        }

#if KIMI_VISION
        kimi_comm_v5_close_vision_listener(this);
#endif
        // 4. Close TCP control sockets
        for (int fd : ctrl_fds) {
            if (fd >= 0) ::close(fd);
        }
        ctrl_fds.clear();

        // 5. Destroy QPs -> deregister MRs -> destroy CQs -> dealloc parent_pd/td/raw_pd -> close HCAs
        bool nic_quiesced = true;
        for (uint32_t r = 0; r < COMM_V5_RAILS; r++) {
            if (!rail_drained_clean[r].load(std::memory_order_acquire)) {
                std::fprintf(stderr, "[comm_v5] WARNING: rail %u had unretired SQ entries at shutdown\n", r);
            }
            if (rails[r]) {
                for (uint32_t p = 0; p < COMM_V5_MAX_RANKS; p++) {
                    if (rails[r]->qps[p]) {
                        if (ibv_destroy_qp(rails[r]->qps[p]) != 0) nic_quiesced = false;
                        rails[r]->qps[p] = nullptr;
                    }
                }
                if (rails[r]->mr) {
                    if (ibv_dereg_mr(rails[r]->mr) != 0) nic_quiesced = false;
                    rails[r]->mr = nullptr;
                }
                if (rails[r]->cq)  { ibv_destroy_cq(rails[r]->cq); rails[r]->cq = nullptr; }
                if (rails[r]->pd && rails[r]->pd != rails[r]->raw_pd) {
                    ibv_dealloc_pd(rails[r]->pd);
                }
                rails[r]->pd = nullptr;
                if (rails[r]->td) {
                    ibv_dealloc_td(rails[r]->td);
                    rails[r]->td = nullptr;
                }
                if (rails[r]->raw_pd) {
                    ibv_dealloc_pd(rails[r]->raw_pd);
                    rails[r]->raw_pd = nullptr;
                }
                if (rails[r]->ctx) { ibv_close_device(rails[r]->ctx); rails[r]->ctx = nullptr; }
                delete rails[r];
                rails[r] = nullptr;
            }
        }

        // 6. Release HOST_NUMA VMM region & GPU barrier block ONLY if cleanly quiesced!
        if (gpu_quiesced && dev.gpu_ctl) {
            cudaSetDevice(cuda_dev);
            cudaFree(dev.gpu_ctl);
            dev.gpu_ctl = nullptr;
        }
        if (gpu_quiesced && nic_quiesced) {
            region.free();
        } else if (region.ptr) {
            std::fprintf(stderr, "[comm_v5] Retaining HOST_NUMA mapping to prevent DMA/GPU UAF\n");
        }
        dev = {};
    }
};

bool init_ibv_rails(CommV5Handle* h, const char* const devs[COMM_V5_RAILS], uint32_t active_rails,
                    uint32_t rank, uint32_t world, const int gid_idx[COMM_V5_RAILS], QpExchangeMsgV5& my_msg) {
    const uint64_t cq_calc = uint64_t(h->max_send_wr) * uint64_t(COMM_V5_MAX_RANKS) * 2ull;
    const int cq_depth = static_cast<int>(std::min<uint64_t>(std::max<uint64_t>(256ull, cq_calc), 65536ull));
    for (uint32_t r = 0; r < active_rails; r++) {
        auto* rc = new RailCtx();
        h->rails[r] = rc;
        rc->gid_idx = gid_idx[r];
        rc->ctx     = open_hca_by_name(devs[r]);
        if (!rc->ctx) {
            std::fprintf(stderr, "[comm_v5] Failed to open HCA %s\n", devs[r]);
            return false;
        }
        rc->raw_pd = ibv_alloc_pd(rc->ctx);
        rc->pd     = rc->raw_pd;
        if (!rc->raw_pd) {
            std::fprintf(stderr, "[comm_v5] Failed pd on %s\n", devs[r]);
            return false;
        }
        // Standard CPU-side libibverbs thread domain eliminates single-threaded QP/CQ spinlocks
        ibv_td_init_attr td_attr{};
        rc->td = ibv_alloc_td(rc->ctx, &td_attr);
        if (rc->td) {
            ibv_parent_domain_init_attr pd_attr{};
            pd_attr.pd        = rc->raw_pd;
            pd_attr.td        = rc->td;
            pd_attr.comp_mask = 0;
            ibv_pd* ppd = ibv_alloc_parent_domain(rc->ctx, &pd_attr);
            if (ppd) {
                rc->pd = ppd;
            } else {
                ibv_dealloc_td(rc->td);
                rc->td = nullptr;
            }
        }
#ifdef IBV_CQ_INIT_ATTR_MASK_PD
        if (rc->td) {
            ibv_cq_init_attr_ex cq_ex{};
            cq_ex.cqe           = static_cast<uint32_t>(cq_depth);
            cq_ex.comp_mask     = IBV_CQ_INIT_ATTR_MASK_PD;
            cq_ex.parent_domain = rc->pd;
            ibv_cq_ex* cqx      = ibv_create_cq_ex(rc->ctx, &cq_ex);
            if (cqx) rc->cq = ibv_cq_ex_to_cq(cqx);
        }
#endif
        if (!rc->cq) {
            rc->cq = ibv_create_cq(rc->ctx, cq_depth, nullptr, nullptr, 0);
        }
        if (!rc->cq) {
            std::fprintf(stderr, "[comm_v5] Failed cq on %s\n", devs[r]);
            return false;
        }
        rc->mr = ibv_reg_mr(rc->raw_pd, h->region.ptr, h->region.alloc_bytes,
                            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
        if (!rc->mr || ibv_query_gid(rc->ctx, 1, rc->gid_idx, &rc->local_gid) != 0) {
            std::fprintf(stderr, "[comm_v5] Failed mr/gid on %s (gid=%d)\n", devs[r], rc->gid_idx);
            return false;
        }
        if (gid_is_zero(rc->local_gid)) {
            std::fprintf(stderr, "[comm_v5] GID index %d on %s is empty (all-zero GID); "
                                 "pick a populated RoCE v2 index (show_gids)\n", rc->gid_idx, devs[r]);
            return false;
        }
        my_msg.rkey[r] = rc->mr->rkey;
        my_msg.addr[r] = reinterpret_cast<uint64_t>(h->region.ptr);
        std::memcpy(my_msg.gid[r], rc->local_gid.raw, 16);

        for (uint32_t p = 0; p < world; p++) {
            if (p == rank) continue;
            ibv_qp_init_attr qia{};
            qia.send_cq             = rc->cq;
            qia.recv_cq             = rc->cq;
            qia.qp_type             = IBV_QPT_RC;
            qia.cap.max_send_wr     = h->max_send_wr;
            qia.cap.max_recv_wr     = 16;
            qia.cap.max_send_sge    = 2;
            qia.cap.max_recv_sge    = 2;
            qia.cap.max_inline_data = h->max_inline_data;
            rc->qps[p] = ibv_create_qp(rc->pd, &qia);
            if (!rc->qps[p] && h->max_inline_data > 512u) {
                qia.cap.max_inline_data = 512u;
                rc->qps[p] = ibv_create_qp(rc->pd, &qia);
                if (rc->qps[p]) h->max_inline_data = 512u;
            }
            if (!rc->qps[p] && h->max_inline_data > 64u) {
                qia.cap.max_inline_data = 64u;
                rc->qps[p] = ibv_create_qp(rc->pd, &qia);
                if (rc->qps[p]) h->max_inline_data = 64u;
            }
            if (!rc->qps[p]) {
                std::fprintf(stderr, "[comm_v5] Failed ibv_create_qp(rail=%u, peer=%u, sq=%u)\n",
                             r, p, h->max_send_wr);
                return false;
            }
            my_msg.qpn[r][p] = rc->qps[p]->qp_num;
        }
    }
    return true;
}

bool connect_peer_qps(CommV5Handle* h, const std::vector<QpExchangeMsgV5>& all_msgs,
                      uint32_t active_rails, uint32_t rank, uint32_t world, uint64_t epoch) {
    for (uint32_t r = 0; r < active_rails; r++) {
        RailCtx* rc = h->rails[r];
        for (uint32_t p = 0; p < world; p++) {
            if (p == rank) continue;
            ibv_gid pgid{};
            std::memcpy(pgid.raw, all_msgs[p].gid[r], 16);
            if (!transition_qp_init_rtr_rts(rc->qps[p], 1, rc->gid_idx, all_msgs[p].qpn[r][rank], pgid)) {
                return false;
            }
            rc->remote_rkey[p]             = all_msgs[p].rkey[r];
            rc->remote_addr[p]             = all_msgs[p].addr[r];
            rc->remote_decode_recv_off[p]  = all_msgs[p].decode_recv_off;
            rc->remote_prefill_recv_off[p] = all_msgs[p].prefill_recv_off;
            rc->remote_flags_off[p]        = all_msgs[p].flags_off;
            rc->tmpl[p].init(rc->mr->lkey, rc->remote_rkey[p], rc->remote_addr[p], epoch);
        }
    }
    return true;
}

bool complete_ready_go_handshake(CommV5Handle* h, uint32_t rank, uint32_t world, bool qp_ok,
                                 int& srv_fd, std::vector<int>& peer_fds,
                                 std::chrono::steady_clock::time_point boot_dl) {
    uint8_t ready_b = qp_ok ? 0x5Au : 0x00u;
    if (rank == 0) {
        bool all_ok = qp_ok;
        for (uint32_t p = 1; p < world; p++) {
            uint8_t b = 0;
            if (!tcp_recv_all(peer_fds[p], &b, 1, boot_dl) || b != 0x5Au) all_ok = false;
        }
        uint8_t go = all_ok ? 0xA5u : 0x00u;
        for (uint32_t p = 1; p < world; p++) {
            if (!tcp_send_all(peer_fds[p], &go, 1, boot_dl)) {
                // Never keep sending GO after a broken-mesh send failure!
                all_ok = false;
                go     = 0x00u;
                break;
            }
        }
#if KIMI_VISION
        h->vision_listener = srv_fd;
#else
        ::close(srv_fd);
#endif
        srv_fd = -1;
        if (!all_ok) return false;
        h->ctrl_fds.reserve(world - 1u);
        for (uint32_t p = 1; p < world; p++) {
            h->ctrl_fds.push_back(peer_fds[p]);
            peer_fds[p] = -1;
        }
#if KIMI_VISION
        socklen_t len = sizeof(sockaddr_in);
        for (uint32_t r = 1; r < world; ++r)
            if (::getpeername(h->ctrl_fds[r - 1], reinterpret_cast<sockaddr*>(&h->vision_peer[r]), &len)) return false;
#endif
        return true;
    }
    uint8_t go = 0;
    const bool ok = tcp_send_all(peer_fds[0], &ready_b, 1, boot_dl) &&
                    tcp_recv_all(peer_fds[0], &go, 1, boot_dl) && (go == 0xA5u);
    if (!ok) return false;
    h->ctrl_fds.reserve(1u);
    h->ctrl_fds.push_back(peer_fds[0]);
    peer_fds[0] = -1;
#if KIMI_VISION
    socklen_t len = sizeof(sockaddr_in);
    if (::getsockname(h->ctrl_fds[0], reinterpret_cast<sockaddr*>(&h->vision_local), &len) ||
        ::getpeername(h->ctrl_fds[0], reinterpret_cast<sockaddr*>(&h->vision_root), &len)) return false;
    h->vision_local.sin_port = 0;
#endif
    return true;
}

// ============================================================================
// 7. Public C ABI Implementation (Exception-Safe)
// ============================================================================
extern "C" {

CommV5Status kimi_comm_v5_init_engine(const CommV5Config* cfg, CommV5Handle** out_handle,
                                     [[maybe_unused]] uint32_t local_mib, uint32_t* mesh_mib,
                                     int* plan_vote) {
    if (!cfg || !out_handle || cfg->world_size < 2u || cfg->world_size > COMM_V5_MAX_RANKS) {
        return COMM_V5_ERR_INVALID_ARG;
    }
    *out_handle = nullptr;
    const uint32_t vote_capability = plan_vote ? (*plan_vote ? 2u : 1u) : 0u;
    if (plan_vote) *plan_vote = 0;
    if (mesh_mib) *mesh_mib = 0;
    const bool is_loopback = (!cfg->peers_csv || std::strcmp(cfg->peers_csv, "loopback") == 0);
    if (!is_loopback && cfg->rank >= cfg->world_size) {
        return COMM_V5_ERR_INVALID_ARG;
    }

    CommV5Handle* h = nullptr;
    try {
        h = new CommV5Handle();
        h->cuda_dev        = query_current_cuda_device();
        h->trace_enabled   = (env_u32_or("KIMI_COMM_V5_TRACE", 0u) != 0u);
        h->max_send_wr     = (cfg->max_send_wr >= 8u) ? std::min(cfg->max_send_wr, 4096u) : 64u;
        h->signal_interval = cfg->signal_interval ? cfg->signal_interval : 1u;
        h->max_inline_data = 912u;
        select_proxy_cores(cfg->proxy_cores, h->proxy_cores);

        const uint32_t active_rails  = (cfg->dev1 && cfg->dev1[0]) ? 2u : 1u;
        const uint32_t single_thresh = (cfg->single_rail_thresh == 0u)
            ? COMM_V5_DEFAULT_SINGLE_RAIL : cfg->single_rail_thresh;
        const uint64_t max_ms     = UINT64_MAX / 1000000ull;
        const uint64_t clamped_ms = (cfg->timeout_ms == 0u) ? 15000ull : std::min(cfg->timeout_ms, max_ms);
        const uint64_t timeout_ns = clamped_ms * 1000000ull;

        h->layout = RegionLayout::compute(cfg->prefill_peer_bytes, h->trace_enabled);
        if (!h->layout.valid || !h->region.alloc(h->layout.total_bytes, h->cuda_dev)) {
            delete h;
            return COMM_V5_ERR_ALLOC;
        }
        std::memset(h->region.ptr, 0, h->layout.total_bytes);

        uint64_t epoch = make_session_epoch();
        uint32_t rank  = is_loopback ? 0u : cfg->rank;
        uint32_t lb_world = (cfg->loopback_peers > 0u)
            ? (std::min(cfg->loopback_peers, COMM_V5_MAX_RANKS - 1u) + 1u)
            : cfg->world_size;
        uint32_t world = is_loopback
            ? std::min(COMM_V5_MAX_RANKS, std::max(2u, lb_world))
            : cfg->world_size;

        const char* devs[COMM_V5_RAILS] = {
            (cfg->dev0 && cfg->dev0[0]) ? cfg->dev0 : "rocep1s0f0",
            (cfg->dev1 && cfg->dev1[0]) ? cfg->dev1 : "roceP2p1s0f0"
        };
        const int gid_idx[COMM_V5_RAILS] = {rail_gid_idx(cfg, 0u), rail_gid_idx(cfg, 1u)};

        QpExchangeMsgV5 my_msg{};
        my_msg.magic              = COMM_V5_MAGIC;
        my_msg.epoch              = epoch;
        my_msg.initial_seq        = cfg->initial_seq;
        my_msg.decode_recv_off    = h->layout.decode_recv_off;
        my_msg.prefill_recv_off   = h->layout.prefill_recv_off;
        my_msg.flags_off          = h->layout.flags_off;
        my_msg.rank               = rank;
        my_msg.world              = world;
        my_msg.active_rails       = active_rails;
        my_msg.prefill_peer_bytes = h->layout.prefill_peer_bytes;
        my_msg.single_rail_thresh = single_thresh;
        my_msg.prefill_slots      = COMM_V5_PREFILL_SLOTS;

        if (!init_ibv_rails(h, devs, active_rails, rank, world, gid_idx, my_msg)) {
            h->teardown();
            delete h;
            return COMM_V5_ERR_IBV_INIT;
        }

        CommV5GpuCtl* gctl = nullptr;
        cudaSetDevice(h->cuda_dev);
        if (cudaMalloc(&gctl, sizeof(CommV5GpuCtl)) != cudaSuccess) {
            h->teardown();
            delete h;
            return COMM_V5_ERR_ALLOC;
        }
        h->dev.gpu_ctl = gctl;

        if (is_loopback) {
            for (uint32_t r = 0; r < active_rails; r++) {
                RailCtx* rc = h->rails[r];
                for (uint32_t p = 1; p < world; p++) {
                    if (!transition_qp_init_rtr_rts(rc->qps[p], 1, rc->gid_idx, rc->qps[p]->qp_num, rc->local_gid)) {
                        std::fprintf(stderr, "[comm_v5] Loopback QP RTS failed rail=%u peer=%u\n", r, p);
                        h->teardown();
                        delete h;
                        return COMM_V5_ERR_IBV_INIT;
                    }
                    rc->remote_rkey[p]             = rc->mr->rkey;
                    rc->remote_addr[p]             = reinterpret_cast<uint64_t>(h->region.ptr);
                    rc->remote_decode_recv_off[p]  = h->layout.decode_recv_off;
                    rc->remote_prefill_recv_off[p] = h->layout.prefill_recv_off;
                    rc->remote_flags_off[p]        = h->layout.flags_off;
                    rc->tmpl[p].init(rc->mr->lkey, rc->remote_rkey[p], rc->remote_addr[p], epoch);
                }
            }
        } else {
            std::vector<std::string> eps;
            {
                std::stringstream ss(cfg->peers_csv);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    if (!item.empty()) eps.push_back(item);
                }
            }
            std::vector<std::string> peer_hosts(world);
            std::vector<uint16_t>    peer_ports(world, 29500u);
            std::vector<in_addr>     peer_addrs(world);
            bool peers_ok = (eps.size() >= world);
            for (uint32_t i = 0; peers_ok && i < world; i++) {
                peers_ok = parse_host_port(eps[i], peer_hosts[i], peer_ports[i], &peer_addrs[i]);
            }
            if (!peers_ok) {
                h->teardown();
                delete h;
                return COMM_V5_ERR_TCP_BOOTSTRAP;
            }
            const uint16_t     r0_port = peer_ports[0];
            const in_addr      r0_addr = peer_addrs[0];

            std::vector<QpExchangeMsgV5> all_msgs(world);
            // The unused second-rail self-QP negotiates the pre-digest plan vote, even on a single rail.
            // Legacy callers send zero. Default-window engines support the vote but never request it.
            my_msg.qpn[1][rank] = vote_capability;
            all_msgs[rank] = my_msg;
            BootstrapFdsGuard bguard;
            const auto boot_dl = std::chrono::steady_clock::now() + std::chrono::seconds(30);

            auto msg_matches_local = [&](const QpExchangeMsgV5& m, uint32_t expected_rank) -> bool {
                return qp_hello_matches(m, my_msg, rank, expected_rank);
            };

            if (rank == 0) {
                bguard.srv_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
                if (bguard.srv_fd < 0) { h->teardown(); delete h; return COMM_V5_ERR_TCP_BOOTSTRAP; }
                int one = 1;
                ::setsockopt(bguard.srv_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
                set_socket_timeouts(bguard.srv_fd, 30);
                // Bind strictly to rank 0's configured fabric IPv4 (or 127.0.0.1 for local loopback;
                // falls back to INADDR_ANY only when 0.0.0.0 is explicitly specified in --peers).
                sockaddr_in sin{};
                sin.sin_family = AF_INET;
                sin.sin_addr   = r0_addr;
                sin.sin_port   = htons(r0_port);
                if (::bind(bguard.srv_fd, reinterpret_cast<sockaddr*>(&sin), sizeof(sin)) != 0 ||
                    ::listen(bguard.srv_fd, 16) != 0) {
                    h->teardown();
                    delete h;
                    return COMM_V5_ERR_TCP_BOOTSTRAP;
                }
                bguard.peer_fds.resize(world, -1);
                for (uint32_t c = 1; c < world; c++) {
                    sockaddr_in peer_sin{};
                    int cfd = tcp_accept_with_deadline(bguard.srv_fd, boot_dl, &peer_sin);
                    if (cfd < 0) {
                        h->teardown();
                        delete h;
                        return COMM_V5_ERR_TCP_BOOTSTRAP;
                    }
                    int nd = 1;
                    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
                    set_ctrl_keepalive(cfd);
                    set_socket_timeouts(cfd, 30);
                    QpExchangeMsgV5 msg{};
                    if (!tcp_recv_all(cfd, &msg, sizeof(msg), boot_dl) ||
                        msg.rank == 0 || msg.rank >= world ||
                        !msg_matches_local(msg, msg.rank) ||
                        bguard.peer_fds[msg.rank] >= 0) {
                        ::close(cfd);
                        h->teardown();
                        delete h;
                        return COMM_V5_ERR_TCP_BOOTSTRAP;
                    }
                    const uint32_t expected_ip = peer_addrs[msg.rank].s_addr;
                    const uint32_t actual_ip   = peer_sin.sin_addr.s_addr;
                    // Strict exact IPv4 match (including exact loopback IP); wildcard only if 0.0.0.0 configured.
                    const bool ip_ok = (actual_ip == expected_ip) ||
                                       (expected_ip == htonl(INADDR_ANY));
                    if (!ip_ok) {
                        char got_buf[INET_ADDRSTRLEN] = {};
                        char exp_buf[INET_ADDRSTRLEN] = {};
                        ::inet_ntop(AF_INET, &peer_sin.sin_addr, got_buf, sizeof(got_buf));
                        ::inet_ntop(AF_INET, &peer_addrs[msg.rank], exp_buf, sizeof(exp_buf));
                        std::fprintf(stderr, "[comm_v5] Rejecting bootstrap peer rank=%u from unexpected IP %s (expected %s)\n",
                                     msg.rank, got_buf, exp_buf);
                        ::close(cfd);
                        h->teardown();
                        delete h;
                        return COMM_V5_ERR_TCP_BOOTSTRAP;
                    }
                    msg.epoch                = epoch;
                    all_msgs[msg.rank]       = msg;
                    bguard.peer_fds[msg.rank] = cfd;
                }
                for (uint32_t p = 1; p < world; p++) {
                    if (!tcp_send_all(bguard.peer_fds[p], all_msgs.data(), world * sizeof(QpExchangeMsgV5), boot_dl)) {
                        h->teardown();
                        delete h;
                        return COMM_V5_ERR_TCP_BOOTSTRAP;
                    }
                }
            } else {
                sockaddr_in sin{};
                sin.sin_family = AF_INET;
                sin.sin_port   = htons(r0_port);
                sin.sin_addr   = r0_addr;
                const in_addr& my_addr = peer_addrs[rank];
                const bool bind_local_ip = (my_addr.s_addr != htonl(INADDR_ANY));
                int cfd = tcp_connect_with_deadline(sin, boot_dl, bind_local_ip ? &my_addr : nullptr);
                if (cfd < 0) {
                    h->teardown();
                    delete h;
                    return COMM_V5_ERR_TCP_BOOTSTRAP;
                }
                bguard.peer_fds.push_back(cfd);
                int nd = 1;
                ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
                set_ctrl_keepalive(cfd);
                set_socket_timeouts(cfd, 30);
                if (!tcp_send_all(cfd, &my_msg, sizeof(my_msg), boot_dl) ||
                    !tcp_recv_all(cfd, all_msgs.data(), world * sizeof(QpExchangeMsgV5), boot_dl)) {
                    h->teardown();
                    delete h;
                    return COMM_V5_ERR_TCP_BOOTSTRAP;
                }
                bool valid_table = (all_msgs[0].epoch != 0ull);
                for (uint32_t p = 0; p < world && valid_table; p++) {
                    if (!msg_matches_local(all_msgs[p], p) || all_msgs[p].epoch != all_msgs[0].epoch) {
                        valid_table = false;
                    }
                }
                if (!valid_table) {
                    h->teardown();
                    delete h;
                    return COMM_V5_ERR_TCP_BOOTSTRAP;
                }
                epoch = all_msgs[0].epoch;
            }

            const int vote = kimi::comm::mirror_plan_vote(all_msgs);
            if (vote < 0) {
                std::fprintf(stderr, "[comm_v5 r%u] custom MLA mirror requires startup plan voting on every rank\n", rank);
                h->teardown();
                delete h;
                return COMM_V5_ERR_TCP_BOOTSTRAP;
            }
            if (plan_vote) *plan_vote = vote;
            // Initialize control block & receive flags BEFORE transitioning QPs to RTS or sending GO!
            h->dev = h->layout.bind(static_cast<uint8_t*>(h->region.ptr), rank, world, epoch,
                                    single_thresh, timeout_ns, active_rails, is_loopback, h->cuda_dev);
            h->dev.gpu_ctl = gctl;
            const bool ctrl_ok = init_control_state(h->dev, epoch, cfg->initial_seq, h->cuda_dev);
            const bool qp_ok   = ctrl_ok && connect_peer_qps(h, all_msgs, active_rails, rank, world, epoch);
            if (!complete_ready_go_handshake(h, rank, world, qp_ok, bguard.srv_fd, bguard.peer_fds, boot_dl)) {
                h->teardown();
                delete h;
                return ctrl_ok ? COMM_V5_ERR_IBV_INIT : COMM_V5_ERR_CUDA;
            }
#if KIMI_VISION
            if (!plan_vote) kimi_comm_v5_close_vision_listener(h);
#endif
        }

        if (is_loopback) {
            h->dev = h->layout.bind(static_cast<uint8_t*>(h->region.ptr), rank, world, epoch,
                                    single_thresh, timeout_ns, active_rails, is_loopback, h->cuda_dev);
            h->dev.gpu_ctl = gctl;
            if (!init_control_state(h->dev, epoch, cfg->initial_seq, h->cuda_dev)) {
                h->teardown();
                delete h;
                return COMM_V5_ERR_CUDA;
            }
        }

        h->running.store(true, std::memory_order_release);
        for (uint32_t r = 0; r < active_rails; r++) {
            h->threads[r] = std::thread([h, r]() { h->proxy_loop(r); });
        }
        *out_handle = h;
        return COMM_V5_OK;
    } catch (...) {
        if (h) {
            h->teardown();
            delete h;
        }
        return COMM_V5_ERR_ALLOC;
    }
}

CommV5Status kimi_comm_v5_init(const CommV5Config* cfg, CommV5Handle** out_handle) {
    return kimi_comm_v5_init_engine(cfg, out_handle, 0, nullptr, nullptr);
}


void kimi_comm_v5_shutdown(CommV5Handle* handle) {
    if (!handle) return;
    handle->teardown();
    delete handle;
}

CommV5DevMem kimi_comm_v5_dev_mem(const CommV5Handle* handle) {
    return handle ? handle->dev : CommV5DevMem{};
}

CommV5Status kimi_comm_v5_get_error(const CommV5Handle* handle) {
    if (!handle || !handle->dev.ctl) return COMM_V5_ERR_INVALID_ARG;
    return read_ctl_status(handle->dev.ctl);
}

void kimi_comm_v5_inject_error(CommV5Handle* handle, CommV5Status err_code) {
    if (!handle || !handle->dev.ctl || err_code == COMM_V5_OK) return;
    handle->record_err(err_code);
}

void kimi_comm_v5_close_ctrl(CommV5Handle* handle) {
    if (!handle) return;
    for (int& cfd : handle->ctrl_fds) {
        if (cfd >= 0) { ::close(cfd); cfd = -1; }
    }
}

CommV5Status kimi_comm_v5_set_initial_seq(CommV5Handle* handle, uint64_t start_seq) {
    if (!handle || !handle->dev.ctl) return COMM_V5_ERR_INVALID_ARG;
    if (handle->dev.loopback_mode == 0u) return COMM_V5_ERR_INVALID_ARG;
    // Synchronize GPU FIRST so any already-queued send advances work_tail before we inspect it!
    if (cudaSetDevice(handle->cuda_dev) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return COMM_V5_ERR_CUDA;
    }
    bool submitted = false;
    if (!has_any_submitted_host(handle->dev, handle->cuda_dev, submitted)) {
        return COMM_V5_ERR_CUDA;
    }
    if (submitted) {
        return COMM_V5_ERR_INVALID_ARG;
    }
    // Update HBM baselines BEFORE mutating host ctl/flags; fault closed if HBM copy fails.
    if (!init_gpu_ctl_state(handle->dev, handle->cuda_dev, start_seq)) {
        handle->record_err(COMM_V5_ERR_CUDA);
        return COMM_V5_ERR_CUDA;
    }
    // Update seq baselines in place WITHOUT clearing ring[].tag (proxies stay safely idle!)
    handle->dev.ctl->initial_seq = start_seq;
    for (uint32_t s = 0; s < COMM_V5_DECODE_SLOTS; s++) {
        handle->dev.ctl->decode_slot_seq[s] = start_seq;
    }
    for (uint32_t s = 0; s < COMM_V5_PREFILL_SLOTS; s++) {
        handle->dev.ctl->prefill_slot_seq[s] = start_seq;
    }
    for (uint32_t s = 0; s < COMM_V5_TOTAL_SLOTS; s++) {
        handle->dev.ctl->wait_done_seq[s] = start_seq;
        for (uint32_t r = 0; r < COMM_V5_RAILS; r++) {
            handle->dev.ctl->slot_send_done[r][s] = start_seq;
        }
    }
    const size_t total_flags = size_t(COMM_V5_TOTAL_SLOTS) * COMM_V5_MAX_RANKS * COMM_V5_RAILS;
    for (size_t i = 0; i < total_flags; i++) {
        handle->dev.flags[i].epoch      = 0ull;
        handle->dev.flags[i].layout_tag = 0ull;
        handle->dev.flags[i].seq        = start_seq;
    }
    aarch64_dmb_osh();
    return COMM_V5_OK;
}

void kimi_comm_v5_get_proxy_cores(const CommV5Handle* handle, int out_cores[2]) {
    if (!out_cores) return;
    if (!handle) {
        out_cores[0] = out_cores[1] = -1;
        return;
    }
    out_cores[0] = handle->proxy_cores[0];
    out_cores[1] = handle->proxy_cores[1];
}

int kimi_comm_v5_bcast_ctrl(CommV5Handle* handle, const void* data, size_t len) {
    if (!handle || handle->dev.rank != 0 || handle->ctrl_fds.empty()) return 0;
    auto close_all = [&]() {
        for (int& cfd : handle->ctrl_fds) {
            if (cfd >= 0) { ::close(cfd); cfd = -1; }
        }
    };
    if (ctl_has_fault(handle->dev.ctl)) {
        close_all();
        return 0;
    }
    // Single shared 30s deadline across all peers; polls fault state mid-transfer!
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(30000);
    for (int fd : handle->ctrl_fds) {
        if (fd < 0 || !tcp_send_all(fd, data, len, deadline, handle->dev.ctl)) {
            if (!ctl_has_fault(handle->dev.ctl)) handle->record_err(COMM_V5_ERR_TCP_BOOTSTRAP);
            close_all();
            return 0;
        }
    }
    if (ctl_has_fault(handle->dev.ctl)) {
        close_all();
        return 0;
    }
    return 1;
}

static int recv_ctrl_impl(CommV5Handle* handle, void* data, size_t len, bool wait_first_byte) {
    if (!handle || handle->dev.rank == 0 || handle->ctrl_fds.empty()) return 0;
    if (ctl_has_fault(handle->dev.ctl)) {
        if (handle->ctrl_fds[0] >= 0) { ::close(handle->ctrl_fds[0]); handle->ctrl_fds[0] = -1; }
        return 0;
    }
    if (handle->ctrl_fds[0] < 0 ||
        !tcp_recv_ctrl_msg(handle->ctrl_fds[0], data, len, 30000, wait_first_byte, handle->dev.ctl)) {
        if (!ctl_has_fault(handle->dev.ctl)) handle->record_err(COMM_V5_ERR_TCP_BOOTSTRAP);
        if (handle->ctrl_fds[0] >= 0) { ::close(handle->ctrl_fds[0]); handle->ctrl_fds[0] = -1; }
        return 0;
    }
    if (ctl_has_fault(handle->dev.ctl)) {
        if (handle->ctrl_fds[0] >= 0) { ::close(handle->ctrl_fds[0]); handle->ctrl_fds[0] = -1; }
        return 0;
    }
    return 1;
}

int kimi_comm_v5_recv_ctrl(CommV5Handle* handle, void* data, size_t len) {
    return recv_ctrl_impl(handle, data, len, /*wait_first_byte=*/false);
}

int kimi_comm_v5_recv_ctrl_idle(CommV5Handle* handle, void* data, size_t len) {
    return recv_ctrl_impl(handle, data, len, /*wait_first_byte=*/true);
}

#if KIMI_VISION
void kimi_comm_v5_close_vision_listener(CommV5Handle* h) {
    if (h->vision_listener >= 0) ::close(h->vision_listener);
    h->vision_listener = -1;
}

static int vision_control_failure(CommV5Handle* h) {
    h->record_err(COMM_V5_ERR_TCP_BOOTSTRAP);
    kimi_comm_v5_close_ctrl(h);
    return KIMI_BATCH_ERR_RDMA;
}

int kimi_comm_v5_vision_startup_gather(CommV5Handle* h, void* records, size_t bytes) {
    if (!h || !records || !bytes || bytes > SIZE_MAX / COMM_V5_MAX_RANKS || h->ctrl_fds.empty()) return 0;
    using namespace kimi::vision;
    bool ok = gather_records(h->dev.rank, h->dev.ranks, h->ctrl_fds.data(), static_cast<uint8_t*>(records), bytes,
        [&](int fd, uint8_t* p, size_t n) { return tcp_recv_ctrl_msg(fd, p, n, 30000, true, h->dev.ctl); },
        [&](int fd, const uint8_t* p, size_t n) {
            return tcp_send_all(fd, p, n, SocketClock::now() + std::chrono::seconds(30), h->dev.ctl);
        }, [] {});
    if (!ok) vision_control_failure(h);
    return ok;
}

static kimi::vision::CancelCheck vision_mesh_fault(CommV5Handle* h) {
    return {[](const void* ctl) -> int { return ctl_has_fault(static_cast<const CommV5CtlBlock*>(ctl)); }, h->dev.ctl};
}

int kimi_comm_v5_vision_vote(CommV5Handle* h, int status, uint64_t digest,
                             int (*cancel)(const void*), const void* context) {
    using namespace kimi::vision;
    ImageVote votes[COMM_V5_MAX_RANKS]{};
    votes[h->dev.rank] = {status, digest};
    // A slow projection is not a broken socket. Poll for mesh faults and EOF while waiting.
    const auto deadline = SocketClock::time_point::max();
    const int rc = request_vote(h->dev.rank, h->dev.ranks, h->ctrl_fds.data(), votes, deadline,
                                vision_mesh_fault(h), {cancel, context});
    return rc == KIMI_BATCH_ERR_RDMA ? vision_control_failure(h) : rc;
}

// Request setup never reads or writes a control socket.
int kimi_comm_v5_open_upload(CommV5Handle* h, uint32_t tower, int (*cancel)(const void*), const void* context) {
    using namespace kimi::vision;
    const auto deadline = SocketClock::now() + std::chrono::seconds(30);
    const CancelCheck stop{cancel, context};
    if (h->dev.rank) {
        const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
        if (fd < 0) return -1;
        if (!stop() && !::bind(fd, reinterpret_cast<sockaddr*>(&h->vision_local), sizeof(sockaddr_in))) {
            if (!::connect(fd, reinterpret_cast<sockaddr*>(&h->vision_root), sizeof(sockaddr_in))) return fd;
            if (errno == EINPROGRESS && socket_ready(fd, POLLOUT, deadline, stop)) {
                int err = 0;
                socklen_t len = sizeof(err);
                if (!::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) && !err) return fd;
            }
        }
        ::close(fd);
    } else {
        return accept_upload(h->vision_listener, h->vision_peer[tower].sin_addr.s_addr, deadline, stop);
    }
    return -1;
}
#endif

int kimi_comm_v5_ctrl_ack(CommV5Handle* handle, uint32_t status_code) {
    if (!handle || handle->ctrl_fds.empty()) return 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
    if (handle->dev.rank == 0u) {
        int all_ok = 1;
        for (int& fd : handle->ctrl_fds) {
            uint32_t st = 1u;
            if (fd < 0 || !tcp_recv_all(fd, &st, sizeof(st), deadline, handle->dev.ctl) || st != 0u) {
                all_ok = 0;
            }
        }
        if (!all_ok) {
            for (int& cfd : handle->ctrl_fds) {
                if (cfd >= 0) { ::close(cfd); cfd = -1; }
            }
            if (!ctl_has_fault(handle->dev.ctl)) handle->record_err(COMM_V5_ERR_TCP_BOOTSTRAP);
        }
        return all_ok;
    } else {
        int fd = handle->ctrl_fds[0];
        if (fd < 0 || !tcp_send_all(fd, &status_code, sizeof(status_code), deadline, handle->dev.ctl)) {
            if (handle->ctrl_fds[0] >= 0) { ::close(handle->ctrl_fds[0]); handle->ctrl_fds[0] = -1; }
            if (!ctl_has_fault(handle->dev.ctl)) handle->record_err(COMM_V5_ERR_TCP_BOOTSTRAP);
            return 0;
        }
        return (status_code == 0u) ? 1 : 0;
    }
}

int kimi_comm_v5_ctrl_allreduce_and_bytes(
    CommV5Handle* handle, const uint8_t* local_in, uint8_t* global_out, size_t len)
{
    if (!handle || !local_in || !global_out || len == 0u || handle->ctrl_fds.empty()) return 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
    if (handle->dev.rank == 0u) {
        if (ctl_has_fault(handle->dev.ctl)) {
            for (int& cfd : handle->ctrl_fds) { if (cfd >= 0) { ::close(cfd); cfd = -1; } }
            return 0;
        }
        std::memmove(global_out, local_in, len);
        // Fixed stack chunk: the acquire fence votes through here when the host is out of memory.
        uint8_t peer_buf[512];
        for (int& fd : handle->ctrl_fds) {
            for (size_t off = 0u; off < len; off += sizeof(peer_buf)) {
                const size_t n = std::min(len - off, sizeof(peer_buf));
                if (fd < 0 || !tcp_recv_all(fd, peer_buf, n, deadline, handle->dev.ctl)) {
                    for (int& cfd : handle->ctrl_fds) { if (cfd >= 0) { ::close(cfd); cfd = -1; } }
                    if (!ctl_has_fault(handle->dev.ctl)) handle->record_err(COMM_V5_ERR_TCP_BOOTSTRAP);
                    return 0;
                }
                for (size_t i = 0u; i < n; i++) global_out[off + i] &= peer_buf[i];
            }
        }
        return kimi_comm_v5_bcast_ctrl(handle, global_out, len);
    } else {
        if (ctl_has_fault(handle->dev.ctl)) {
            if (handle->ctrl_fds[0] >= 0) { ::close(handle->ctrl_fds[0]); handle->ctrl_fds[0] = -1; }
            return 0;
        }
        int fd = handle->ctrl_fds[0];
        if (fd < 0 || !tcp_send_all(fd, local_in, len, deadline, handle->dev.ctl)) {
            if (handle->ctrl_fds[0] >= 0) { ::close(handle->ctrl_fds[0]); handle->ctrl_fds[0] = -1; }
            if (!ctl_has_fault(handle->dev.ctl)) handle->record_err(COMM_V5_ERR_TCP_BOOTSTRAP);
            return 0;
        }
        return kimi_comm_v5_recv_ctrl(handle, global_out, len);
    }
}

// ============================================================================
// 8. In-Process 6-Rank Simulated RDMA Mesh (Exact Wire Protocol on Single GB10)
// ============================================================================
struct CommV5SimMesh {
    uint32_t              world    = 0;
    int                   cuda_dev = 0;
    RegionLayout          layout{};
    StrictHostNumaVmm     regions[COMM_V5_MAX_RANKS];
    CommV5DevMem          devs[COMM_V5_MAX_RANKS]{};
    std::atomic<bool>     running{false};
    std::atomic<uint32_t> delay_us{0u};
    std::atomic<size_t>   pending_delayed[COMM_V5_RAILS]{0u, 0u};
    std::thread           rail_threads[COMM_V5_RAILS];

    void sim_rail_loop(uint32_t rail_id) {
        uint64_t next_idx[COMM_V5_MAX_RANKS] = {};

        struct DelayedWrite {
            std::chrono::steady_clock::time_point due;
            uint32_t src_rank;
            uint32_t dst_rank;
            uint32_t global_slot;
            uint64_t dst_off;
            uint64_t epoch;
            uint64_t layout_tag;
            uint64_t seq;
            std::vector<uint8_t> data;  // Snapshotted payload bytes before retiring send credit!
        };
        std::vector<DelayedWrite> pending;
        std::chrono::steady_clock::time_point last_due[COMM_V5_MAX_RANKS][COMM_V5_MAX_RANKS]{};

        auto deliver_flag = [&](uint32_t src_rank, uint32_t dst_rank, uint32_t global_slot,
                                uint64_t epoch, uint64_t layout_tag, uint64_t seq) {
            aarch64_dmb_osh();
            CommV5Flag* fp = devs[dst_rank].flags +
                (uint64_t(global_slot) * COMM_V5_MAX_RANKS + src_rank) * COMM_V5_RAILS + rail_id;
            __atomic_store_n(&fp->epoch,      epoch,      __ATOMIC_RELEASE);
            __atomic_store_n(&fp->layout_tag, layout_tag, __ATOMIC_RELEASE);
            __atomic_store_n(&fp->seq,        seq,        __ATOMIC_RELEASE);
        };

        auto flush_delayed = [&](const DelayedWrite& dw) {
            uint8_t* dst_base = static_cast<uint8_t*>(regions[dw.dst_rank].ptr);
            if (!dw.data.empty()) {
                std::memcpy(dst_base + dw.dst_off, dw.data.data(), dw.data.size());
            }
            deliver_flag(dw.src_rank, dw.dst_rank, dw.global_slot, dw.epoch, dw.layout_tag, dw.seq);
        };

        while (running.load(std::memory_order_relaxed)) {
            bool any = false;
            auto now = std::chrono::steady_clock::now();

            size_t wi = 0;
            while (wi < pending.size()) {
                if (now >= pending[wi].due) {
                    flush_delayed(pending[wi]);
                    pending.erase(pending.begin() + wi);
                    pending_delayed[rail_id].store(pending.size(), std::memory_order_release);
                    any = true;
                } else {
                    wi++;
                }
            }

            for (uint32_t r = 0; r < world; r++) {
                CommV5CtlBlock* ctl = devs[r].ctl;
                if (ctl_has_fault(ctl)) continue;

                const uint32_t ring_pos = static_cast<uint32_t>(next_idx[r] % COMM_V5_RING_CAP);
                CommV5WorkItem* w       = &ctl->ring[ring_pos];
                uint64_t seen = __atomic_load_n(&w->tag, __ATOMIC_ACQUIRE);
                if (seen != next_idx[r]) continue;
                any = true;
                aarch64_dmb_osh();

                const uint64_t epoch      = w->epoch;
                const uint64_t seq        = w->seq;
                const uint64_t layout_tag = w->layout_tag;
                const uint32_t op         = w->op;
                const uint32_t slot     = w->slot;
                const uint32_t bytes    = w->bytes;
                const uint32_t wflags   = w->flags;
                const bool is_prefill   = (wflags & 1u) != 0u;
                const uint32_t parity   = static_cast<uint32_t>(seq & 1ull);
                const uint32_t pf_phase = (op == COMM_V5_OP_PREFILL_GATHER || op == COMM_V5_OP_ALLGATHER_BULK) ? 1u : 0u;
                const uint32_t global_slot = is_prefill
                    ? (COMM_V5_DECODE_GSLOTS + slot * 2u + pf_phase)
                    : (slot * COMM_V5_DECODE_PARITIES + parity);
                const uint32_t chunk_rows = (wflags >> 16u) & 0xFFFFu;

                if (epoch != devs[r].epoch) {
                    record_first_err(ctl, COMM_V5_ERR_EPOCH_MISMATCH);
                    continue;
                }

                bool rail_act = true;
                uint32_t part_off = 0u, part_len = 0u;
                uint32_t ref_bytes = ((op == COMM_V5_OP_ALLGATHER_RAG || op == COMM_V5_OP_DECODE_MS_OWNER) && w->aux0 > 0u)
                    ? w->aux0 : bytes;
                if (!is_prefill) {
                    if (ref_bytes <= devs[r].single_rail_thresh) {
                        rail_act = (rail_id == 0u);
                        part_off = 0u;
                        part_len = rail_act ? bytes : 0u;
                    } else {
                        rail_act = true;
                        uint32_t half = ((bytes / 2u) + 63u) & ~63u;
                        part_off = (rail_id == 0u) ? 0u : half;
                        part_len = (rail_id == 0u) ? std::min(half, bytes)
                                                   : ((bytes > half) ? (bytes - half) : 0u);
                    }
                }

                bool alloc_ok = true;
                if (rail_act) {
                    const uint32_t d_us = delay_us.load(std::memory_order_relaxed);
                    uint8_t* src_base   = static_cast<uint8_t*>(regions[r].ptr);
                    for (uint32_t step = 1u; step < world; step++) {
                        const uint32_t peer = (r + step) % world;
                        uint64_t s_off = 0ull, d_off = 0ull;
                        uint32_t seg_remote_off = part_off;
                        uint32_t total_seg_len  = 0u;
                        uint32_t seg_src_off[2] = {};
                        uint32_t seg_src_len[2] = {};
                        int      nseg           = 0;

                        if (!is_prefill) {
                            const bool parity_send = (wflags & COMM_V5_WFLAG_DEC_PARITY_SEND) != 0u;
                            s_off = layout.decode_send_off +
                                uint64_t(parity_send ? (COMM_V5_DECODE_SLOTS + global_slot) : slot) * COMM_V5_DECODE_SLOT_BYTES;
                            const uint64_t bank = uint64_t(slot) * COMM_V5_DECODE_PARITIES + parity;
                            d_off = layout.decode_recv_off +
                                (bank * COMM_V5_MAX_RANKS + r) * COMM_V5_DECODE_SLOT_BYTES;
                            if (op == COMM_V5_OP_DECODE_MS_OWNER) {
                                // Ragged descriptor bank of this item's parity send buffer (gslot).
                                uint32_t routed_bytes    = ctl->dec_ms_routed_bytes[global_slot];
                                uint32_t routed_send_off = w->aux1;
                                uint32_t shared_bytes    = ctl->dec_ms_peer_bytes[global_slot][peer];
                                uint32_t shared_send_off = ctl->dec_ms_peer_send_off[global_slot][peer];
                                uint32_t total_b = shared_bytes + routed_bytes;
                                bool dummy_act = false;
                                uint32_t p_off = 0u, p_len = 0u;
                                rail_split_span(total_b, devs[r].single_rail_thresh, COMM_V5_RAILS, rail_id,
                                                dummy_act, p_off, p_len);
                                seg_remote_off = p_off;
                                total_seg_len  = p_len;
                                build_ms_owner_segments(shared_send_off, shared_bytes,
                                                        routed_send_off, routed_bytes,
                                                        p_off, p_len, nseg, seg_src_off, seg_src_len);
                            } else if (part_len > 0u) {
                                nseg = 1;
                                seg_src_off[0] = part_off;
                                seg_src_len[0] = part_len;
                                total_seg_len  = part_len;
                            }
                        } else {
                            uint32_t s_bytes = 0u;
                            uint32_t src_owner = r;
                            if (op == COMM_V5_OP_PREFILL_SCATTER) {
                                s_bytes   = kimi_comm_v5_owner_row_count(peer, chunk_rows, world) * bytes;
                                src_owner = peer;
                            } else if (op == COMM_V5_OP_PREFILL_GATHER) {
                                s_bytes   = kimi_comm_v5_owner_row_count(r, chunk_rows, world) * bytes;
                                src_owner = r;
                            } else if (op == COMM_V5_OP_ALLGATHER_BULK) {
                                s_bytes   = bytes;
                                src_owner = r;
                            } else if (op == COMM_V5_OP_PREFILL_COL_SCAT) {
                                s_bytes   = ctl->pf_peer_bytes[slot][peer];
                                src_owner = peer;
                            }
                            bool dummy_act = false;
                            uint32_t p_off = 0u, p_len = 0u;
                            rail_split_span(s_bytes, devs[r].single_rail_thresh, COMM_V5_RAILS, rail_id,
                                            dummy_act, p_off, p_len);
                            s_off = layout.prefill_send_off +
                                (uint64_t(slot) * COMM_V5_MAX_RANKS + src_owner) * layout.prefill_peer_bytes;
                            d_off = layout.prefill_recv_off +
                                (uint64_t(slot * 2u + pf_phase) * COMM_V5_MAX_RANKS + r) * layout.prefill_peer_bytes;
                            seg_remote_off = p_off;
                            total_seg_len  = p_len;
                            if (p_len > 0u) {
                                nseg = 1;
                                seg_src_off[0] = p_off;
                                seg_src_len[0] = p_len;
                            }
                        }

                        auto due = now + std::chrono::microseconds(d_us);
                        // Preserve strict per-(src, dst) RC QP FIFO delivery even if delay_us decreases!
                        const bool has_older = (last_due[r][peer] > now);
                        if (d_us == 0u && !has_older) {
                            uint8_t* dst_base = static_cast<uint8_t*>(regions[peer].ptr);
                            uint32_t cur_d = 0u;
                            for (int si = 0; si < nseg; si++) {
                                std::memcpy(dst_base + d_off + seg_remote_off + cur_d,
                                            src_base + s_off + seg_src_off[si], seg_src_len[si]);
                                cur_d += seg_src_len[si];
                            }
                            deliver_flag(r, peer, global_slot, epoch, layout_tag, seq);
                        } else {
                            if (due < last_due[r][peer]) due = last_due[r][peer];
                            last_due[r][peer] = due;
                            try {
                                DelayedWrite dw{};
                                dw.due         = due;
                                dw.src_rank    = r;
                                dw.dst_rank    = peer;
                                dw.global_slot = global_slot;
                                dw.dst_off     = d_off + seg_remote_off;
                                dw.epoch       = epoch;
                                dw.layout_tag  = layout_tag;
                                dw.seq         = seq;
                                if (total_seg_len > 0u) {
                                    dw.data.resize(total_seg_len);
                                    uint32_t cur_d = 0u;
                                    for (int si = 0; si < nseg; si++) {
                                        std::memcpy(dw.data.data() + cur_d,
                                                    src_base + s_off + seg_src_off[si], seg_src_len[si]);
                                        cur_d += seg_src_len[si];
                                    }
                                }
                                pending.push_back(std::move(dw));
                                pending_delayed[rail_id].store(pending.size(), std::memory_order_release);
                            } catch (...) {
                                record_first_err(ctl, COMM_V5_ERR_ALLOC);
                                alloc_ok = false;
                                break;
                            }
                        }
                    }
                }
                if (!alloc_ok) continue;

                __atomic_store_n(&ctl->slot_send_done[rail_id][global_slot], seq, __ATOMIC_RELEASE);
                next_idx[r]++;
                __atomic_store_n(&ctl->rail_consumed[rail_id][0], next_idx[r], __ATOMIC_RELEASE);
            }
            if (!any) std::this_thread::yield();
        }
    }

    void destroy() {
        bool any_fault = false;
        for (uint32_t r = 0; r < world; r++) {
            if (devs[r].ctl && ctl_has_fault(devs[r].ctl)) any_fault = true;
        }
        bool gpu_quiesced = true;
        if (!any_fault) {
            if (cudaSetDevice(cuda_dev) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "[comm_v5 sim] WARNING: GPU quiescence sync failed during destroy\n");
                gpu_quiesced = false;
            }
            if (gpu_quiesced && running.load(std::memory_order_acquire)) {
                uint64_t tails[COMM_V5_MAX_RANKS] = {};
                bool tails_ok = true;
                for (uint32_t r = 0; r < world; r++) {
                    if (devs[r].ctl && !read_work_tail_host(devs[r], cuda_dev, tails[r])) {
                        std::fprintf(stderr, "[comm_v5 sim] WARNING: failed to read gpu_ctl->work_tail for rank %u\n", r);
                        tails_ok = false;
                        break;
                    }
                }
                if (tails_ok) {
                    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                    bool all_done = false;
                    while (std::chrono::steady_clock::now() < dl) {
                        all_done = true;
                        // Check rail_consumed FIRST, then pending_delayed (worker increments pending_delayed
                        // BEFORE advancing rail_consumed, so checking in this order prevents observing 0 prematurely!)
                        for (uint32_t r = 0; r < world && all_done; r++) {
                            if (!devs[r].ctl) continue;
                            const uint64_t tail = tails[r];
                            for (uint32_t rail = 0; rail < COMM_V5_RAILS; rail++) {
                                if (__atomic_load_n(&devs[r].ctl->rail_consumed[rail][0], __ATOMIC_ACQUIRE) != tail) {
                                    all_done = false;
                                    break;
                                }
                            }
                        }
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        for (uint32_t rail = 0; rail < COMM_V5_RAILS && all_done; rail++) {
                            if (pending_delayed[rail].load(std::memory_order_acquire) != 0u) {
                                all_done = false;
                                break;
                            }
                        }
                        if (all_done) break;
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                    if (!all_done) {
                        std::fprintf(stderr, "[comm_v5 sim] WARNING: destroy timed out with undrained ring/delayed writes\n");
                    }
                }
            }
        }
        for (uint32_t r = 0; r < world; r++) {
            ctl_signal_stop(devs[r].ctl);
        }
        if (cudaSetDevice(cuda_dev) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "[comm_v5 sim] WARNING: GPU quiescence sync failed during destroy\n");
            gpu_quiesced = false;
        }
        running.store(false, std::memory_order_release);
        for (uint32_t rail = 0; rail < COMM_V5_RAILS; rail++) {
            if (rail_threads[rail].joinable()) rail_threads[rail].join();
        }
        if (gpu_quiesced) {
            cudaSetDevice(cuda_dev);
            for (uint32_t r = 0; r < world; r++) {
                if (devs[r].gpu_ctl) {
                    cudaFree(devs[r].gpu_ctl);
                    devs[r].gpu_ctl = nullptr;
                }
                regions[r].free();
            }
        }
    }
};

CommV5Status kimi_comm_v5_sim_create(uint32_t world_size, uint32_t prefill_peer_bytes,
                                     uint64_t initial_seq, uint32_t single_rail_thresh,
                                     CommV5SimMesh** out_mesh) {
    if (!out_mesh || world_size < 2u || world_size > COMM_V5_MAX_RANKS) {
        return COMM_V5_ERR_INVALID_ARG;
    }
    *out_mesh = nullptr;
    CommV5SimMesh* m = nullptr;
    try {
        m = new CommV5SimMesh();
        m->world    = world_size;
        m->cuda_dev = query_current_cuda_device();
        m->layout   = RegionLayout::compute(prefill_peer_bytes);
        if (!m->layout.valid) {
            delete m;
            return COMM_V5_ERR_INVALID_ARG;
        }
        const uint64_t epoch       = make_session_epoch();
        const uint32_t thresh      = (single_rail_thresh == 0u) ? COMM_V5_DEFAULT_SINGLE_RAIL : single_rail_thresh;
        const uint32_t sm_cnt      = query_sm_count(m->cuda_dev);
        const uint32_t sim_ctas    = std::max(1u, std::min(4u, sm_cnt / world_size));

        for (uint32_t r = 0; r < world_size; r++) {
            if (!m->regions[r].alloc(m->layout.total_bytes, m->cuda_dev)) {
                for (uint32_t k = 0; k < r; k++) {
                    if (m->devs[k].gpu_ctl) cudaFree(m->devs[k].gpu_ctl);
                    m->regions[k].free();
                }
                delete m;
                return COMM_V5_ERR_ALLOC;
            }
            std::memset(m->regions[r].ptr, 0, m->layout.total_bytes);
            m->devs[r] = m->layout.bind(static_cast<uint8_t*>(m->regions[r].ptr), r, world_size, epoch,
                                        thresh, 15000ull * 1000000ull, COMM_V5_RAILS, false, m->cuda_dev);
            cudaSetDevice(m->cuda_dev);
            if (cudaMalloc(&m->devs[r].gpu_ctl, sizeof(CommV5GpuCtl)) != cudaSuccess) {
                for (uint32_t k = 0; k <= r; k++) {
                    if (m->devs[k].gpu_ctl) cudaFree(m->devs[k].gpu_ctl);
                    m->regions[k].free();
                }
                delete m;
                return COMM_V5_ERR_ALLOC;
            }
            m->devs[r].max_wait_ctas = sim_ctas;
            init_control_state(m->devs[r], epoch, initial_seq, m->cuda_dev);
            if (ctl_has_fault(m->devs[r].ctl)) {
                for (uint32_t k = 0; k <= r; k++) {
                    if (m->devs[k].gpu_ctl) cudaFree(m->devs[k].gpu_ctl);
                    m->regions[k].free();
                }
                delete m;
                return COMM_V5_ERR_CUDA;
            }
        }
        m->running.store(true, std::memory_order_release);
        for (uint32_t rail = 0; rail < COMM_V5_RAILS; rail++) {
            m->rail_threads[rail] = std::thread([m, rail]() { m->sim_rail_loop(rail); });
        }
        *out_mesh = m;
        return COMM_V5_OK;
    } catch (...) {
        if (m) {
            m->destroy();
            delete m;
        }
        return COMM_V5_ERR_ALLOC;
    }
}

void kimi_comm_v5_sim_destroy(CommV5SimMesh* mesh) {
    if (!mesh) return;
    mesh->destroy();
    delete mesh;
}

CommV5DevMem kimi_comm_v5_sim_dev_mem(const CommV5SimMesh* mesh, uint32_t rank) {
    if (!mesh || rank >= mesh->world) return CommV5DevMem{};
    return mesh->devs[rank];
}

CommV5Status kimi_comm_v5_sim_get_error(const CommV5SimMesh* mesh, uint32_t rank) {
    if (!mesh || rank >= mesh->world || !mesh->devs[rank].ctl) return COMM_V5_ERR_INVALID_ARG;
    return read_ctl_status(mesh->devs[rank].ctl);
}

void kimi_comm_v5_sim_inject_error(CommV5SimMesh* mesh, uint32_t rank, CommV5Status err) {
    if (!mesh || rank >= mesh->world || !mesh->devs[rank].ctl || err == COMM_V5_OK) return;
    record_first_err(mesh->devs[rank].ctl, err);
}

void kimi_comm_v5_sim_set_delay_us(CommV5SimMesh* mesh, uint32_t delay_us) {
    if (!mesh) return;
    mesh->delay_us.store(delay_us, std::memory_order_release);
}

}  // extern "C"
