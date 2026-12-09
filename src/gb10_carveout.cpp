// gb10_carveout.cpp — GB10 Display Scanout Carve-Out allocator via /dev/nvidiactl RM ioctls + CUDA VMM.
#include "gb10_carveout.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <mutex>

namespace kimi {

namespace {

constexpr const char* kRmCtlPath = "/dev/nvidiactl";

// NVIDIA RM escape codes, class IDs, and control commands (open-gpu-kernel-modules ABI).
constexpr uint32_t kNvEscRmFree    = 0x29u;
constexpr uint32_t kNvEscRmControl = 0x2Au;
constexpr uint32_t kNvEscRmAlloc   = 0x2Bu;

constexpr uint32_t kNv01Root         = 0x00u;
constexpr uint32_t kNv01Device0      = 0x80u;
constexpr uint32_t kNv01MemorySystem = 0x3Eu;

constexpr uint32_t kNv0000CtrlGpuGetAttachedIds       = 0x0201u;
constexpr uint32_t kNv0000CtrlGpuGetIdInfoV2          = 0x0205u;
constexpr uint32_t kNv0000CtrlGpuAttachIds            = 0x0215u;
constexpr uint32_t kNv0000CtrlGpuGetUuidFromGpuId     = 0x0275u;
constexpr uint32_t kNv0000CtrlOsUnixExportObjectToFd  = 0x3D05u;

constexpr uint32_t kNv0000GpuAttachAllProbed = 0x0000FFFFu;
constexpr uint32_t kNv0000GpuInvalidId       = 0xFFFFFFFFu;
constexpr uint32_t kNv0000UuidBinarySha1     = 0x2u;
constexpr uint32_t kNv0000ExportTypeRm       = 1u;
constexpr uint32_t kNvMaxDevices             = 32u;
constexpr uint32_t kNvUuidMaxLen             = 256u;
constexpr uint32_t kNvErrNoMemory            = 0x51u;

constexpr uint32_t kRmOwnerTag       = 0x73706B31u;  // 'spk1'
constexpr uint32_t kRmHandleDevice   = 0x10001u;
constexpr uint32_t kRmHandleMemory   = 0x20001u;
constexpr uint32_t kNvos32TypeImage  = 0u;
constexpr uint32_t kNvos32AlignForce = 0x00000100u;
constexpr uint32_t kNvos32Attr =
    (3u << 23) |  // NVOS32_ATTR_PAGE_SIZE_HUGE
    (1u << 25) |  // NVOS32_ATTR_LOCATION_PCI
    (2u << 27) |  // NVOS32_ATTR_PHYSICALITY_CONTIGUOUS
    (1u << 29);   // NVOS32_ATTR_COHERENCY_CACHED
constexpr uint32_t kNvos32Attr2IsoHuge2M =
    (1u << 18) |  // NVOS32_ATTR2_ISO_YES
    (1u << 20);   // NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB
constexpr uint32_t kNvos32Attr2GpuCacheYes = 1u << 2;
constexpr uint32_t kNvos32Attr2GpuCacheNo  = 2u << 2;

struct NvOs21Params {
    uint32_t hRoot, hObjectParent, hObjectNew, hClass;
    uint64_t pAllocParms;
    uint32_t paramsSize, status;
};
struct NvOs00Params {
    uint32_t hRoot, hObjectParent, hObjectOld, status;
};
struct NvOs54Params {
    uint32_t hClient, hObject, cmd, flags;
    uint64_t params;
    uint32_t paramsSize, status;
};
struct Nv0000AllocParams {
    uint32_t hClient, processID;
    char     processName[100];
    uint64_t pOsPidInfo;
};
struct Nv0080AllocParams {
    uint32_t deviceId, hClientShare, hTargetClient, hTargetDevice, flags;
    uint64_t vaSpaceSize, vaStartInternal, vaLimitInternal;
    uint32_t vaMode;
};
struct NvMemoryAllocationParams {
    uint32_t owner, type, flags, width, height;
    int32_t  pitch;
    uint32_t attr, attr2, format, comprCovg, zcullCovg;
    uint64_t rangeLo, rangeHi, size, alignment, offset, limit, address;
    uint32_t ctagOffset, hVASpace, internalflags, tag;
    int32_t  numaNode;
};
struct Nv0000AttachIdsParams {
    uint32_t gpuIds[kNvMaxDevices];
    uint32_t failedId;
};
struct Nv0000AttachedIdsParams {
    uint32_t gpuIds[kNvMaxDevices];
};
struct Nv0000GpuIdInfoV2Params {
    uint32_t gpuId, gpuFlags, deviceInstance, subDeviceInstance, sliStatus, boardId, gpuInstance;
    int32_t  numaId;
};
struct Nv0000UuidFromGpuIdParams {
    uint32_t gpuId, flags;
    uint8_t  gpuUuid[kNvUuidMaxLen];
    uint32_t uuidStrLen;
};
struct Nv0000ExportObjectToFdParams {
    uint32_t type, hDevice, hParent, hObject;
    int32_t  fd;
    uint32_t flags;
};

static_assert(sizeof(NvOs21Params) == 32u && sizeof(NvOs00Params) == 16u && sizeof(NvOs54Params) == 32u, "RM header ABI");
static_assert(sizeof(Nv0000AllocParams) == 120u && sizeof(Nv0080AllocParams) == 56u, "RM client/device ABI");
static_assert(sizeof(NvMemoryAllocationParams) == 128u && sizeof(Nv0000ExportObjectToFdParams) == 24u, "RM mem ABI");

struct CarveoutState {
    std::mutex mu;
    size_t     used            = 0u;
    size_t     soft_cap        = kGb10CarveoutMaxBytes;
    uint64_t   free_gen        = 0ull;
    uint32_t   dev_probed_mask = 0u;
    uint32_t   dev_gb10_mask   = 0u;
    bool       perm_unavail    = false;
};

CarveoutState& state() {
    static CarveoutState s;
    return s;
}

int xioctl(int fd, unsigned long req, void* arg) {
    int rc;
    do {
        rc = ::ioctl(fd, req, arg);
    } while (rc < 0 && errno == EINTR);
    return rc;
}

bool rm_alloc(int fd, uint32_t root, uint32_t parent, uint32_t hnew, uint32_t hcls, void* parms, uint32_t psize,
              uint32_t* out_obj, uint32_t* out_status) {
    NvOs21Params req{};
    req.hRoot         = root;
    req.hObjectParent = parent;
    req.hObjectNew    = hnew;
    req.hClass        = hcls;
    req.pAllocParms   = reinterpret_cast<uintptr_t>(parms);
    req.paramsSize    = psize;
    if (xioctl(fd, _IOWR('F', kNvEscRmAlloc, NvOs21Params), &req) < 0) return false;
    if (out_status) *out_status = req.status;
    if (req.status != 0u) return false;
    if (out_obj) *out_obj = req.hObjectNew;
    return true;
}

bool rm_control(int fd, uint32_t client, uint32_t obj, uint32_t cmd, void* parms, uint32_t psize, uint32_t* out_status) {
    NvOs54Params req{};
    req.hClient    = client;
    req.hObject    = obj;
    req.cmd        = cmd;
    req.params     = reinterpret_cast<uintptr_t>(parms);
    req.paramsSize = psize;
    if (xioctl(fd, _IOWR('F', kNvEscRmControl, NvOs54Params), &req) < 0) return false;
    if (out_status) *out_status = req.status;
    return req.status == 0u;
}

void rm_free(int fd, uint32_t root, uint32_t parent, uint32_t obj) {
    NvOs00Params req{root, parent, obj, 0u};
    (void)xioctl(fd, _IOWR('F', kNvEscRmFree, NvOs00Params), &req);
}

void ensure_cuda_ready() {
    static std::once_flag once;
    std::call_once(once, []() {
        (void)cudaFree(nullptr);
        (void)cuInit(0u);
    });
}

bool is_gb10_device(int dev) {
    CUdevice cudev = 0;
    int major = 0, minor = 0, integrated = 0;
    if (cuDeviceGet(&cudev, dev) != CUDA_SUCCESS) return false;
    if (cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cudev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cudev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, cudev) != CUDA_SUCCESS) {
        return false;
    }
    return major == 12 && minor == 1 && integrated != 0;
}

bool is_perm_open_errno(int err) {
    return err == ENOENT || err == EACCES || err == EPERM || err == ENODEV || err == ENXIO;
}

bool probe_platform_locked(CarveoutState& s, int dev) {
    if (s.perm_unavail) return false;
    if (::access(kRmCtlPath, R_OK | W_OK) != 0) {
        if (is_perm_open_errno(errno)) s.perm_unavail = true;
        return false;
    }
    if (dev >= 0 && dev < 32) {
        const uint32_t bit = 1u << static_cast<uint32_t>(dev);
        if ((s.dev_probed_mask & bit) == 0u) {
            s.dev_probed_mask |= bit;
            if (is_gb10_device(dev)) s.dev_gb10_mask |= bit;
        }
        return (s.dev_gb10_mask & bit) != 0u;
    }
    return is_gb10_device(dev);
}

bool resolve_rm_device_instance(int ctl_fd, uint32_t hclient, int dev, uint32_t* out_inst) {
    CUdevice cudev = 0;
    CUuuid uuid{};
    if (cuDeviceGet(&cudev, dev) != CUDA_SUCCESS || cuDeviceGetUuid(&uuid, cudev) != CUDA_SUCCESS) return false;
    Nv0000AttachedIdsParams attached{};
    if (!rm_control(ctl_fd, hclient, hclient, kNv0000CtrlGpuGetAttachedIds, &attached, sizeof(attached), nullptr)) {
        return false;
    }
    for (uint32_t gid : attached.gpuIds) {
        if (gid == 0u || gid == kNv0000GpuInvalidId) continue;
        Nv0000UuidFromGpuIdParams ureq{};
        ureq.gpuId = gid;
        ureq.flags = kNv0000UuidBinarySha1;
        if (!rm_control(ctl_fd, hclient, hclient, kNv0000CtrlGpuGetUuidFromGpuId, &ureq, sizeof(ureq), nullptr)) {
            continue;
        }
        if (std::memcmp(ureq.gpuUuid, uuid.bytes, 16u) == 0) {
            Nv0000GpuIdInfoV2Params info{};
            info.gpuId = gid;
            if (!rm_control(ctl_fd, hclient, hclient, kNv0000CtrlGpuGetIdInfoV2, &info, sizeof(info), nullptr)) {
                return false;
            }
            *out_inst = info.deviceInstance;
            return true;
        }
    }
    return false;
}

bool rm_carveout_import(int dev, size_t alloc_bytes, bool gpu_cacheable, CUmemGenericAllocationHandle* out_handle,
                        uint32_t* out_rm_status, bool* out_perm_unavail) {
    *out_rm_status = 0u;
    *out_perm_unavail = false;
    const int ctl_fd = ::open(kRmCtlPath, O_RDWR | O_CLOEXEC);
    if (ctl_fd < 0) {
        if (is_perm_open_errno(errno)) *out_perm_unavail = true;
        return false;
    }
    uint32_t hclient = 0u, hdev = 0u, hmem = 0u, dev_inst = 0u;
    int export_fd = -1;
    bool ok = false;

    Nv0000AllocParams root_p{};
    if (!rm_alloc(ctl_fd, 0u, 0u, 0u, kNv01Root, &root_p, sizeof(root_p), &hclient, out_rm_status)) {
        if (*out_rm_status == 0u) *out_perm_unavail = true;
    } else {
        Nv0000AttachIdsParams attach{};
        attach.gpuIds[0] = kNv0000GpuAttachAllProbed;
        attach.gpuIds[1] = kNv0000GpuInvalidId;
        if (rm_control(ctl_fd, hclient, hclient, kNv0000CtrlGpuAttachIds, &attach, sizeof(attach), out_rm_status) &&
            resolve_rm_device_instance(ctl_fd, hclient, dev, &dev_inst)) {
            Nv0080AllocParams dev_p{};
            dev_p.deviceId     = dev_inst;
            dev_p.hClientShare = hclient;
            if (rm_alloc(ctl_fd, hclient, hclient, kRmHandleDevice, kNv01Device0, &dev_p, sizeof(dev_p), &hdev,
                         out_rm_status)) {
                NvMemoryAllocationParams mem_p{};
                mem_p.owner     = kRmOwnerTag;
                mem_p.type      = kNvos32TypeImage;
                mem_p.flags     = kNvos32AlignForce;
                mem_p.attr      = kNvos32Attr;
                mem_p.attr2     = kNvos32Attr2IsoHuge2M |
                                  (gpu_cacheable ? kNvos32Attr2GpuCacheYes : kNvos32Attr2GpuCacheNo);
                mem_p.size      = alloc_bytes;
                mem_p.alignment = kGb10CarveoutGranule;
                if (rm_alloc(ctl_fd, hclient, hdev, kRmHandleMemory, kNv01MemorySystem, &mem_p, sizeof(mem_p), &hmem,
                             out_rm_status)) {
                    export_fd = ::open(kRmCtlPath, O_RDWR | O_CLOEXEC);
                    if (export_fd >= 0) {
                        Nv0000ExportObjectToFdParams exp_p{};
                        exp_p.type    = kNv0000ExportTypeRm;
                        exp_p.hDevice = hdev;
                        exp_p.hParent = hdev;
                        exp_p.hObject = hmem;
                        exp_p.fd      = export_fd;
                        if (rm_control(ctl_fd, hclient, hclient, kNv0000CtrlOsUnixExportObjectToFd, &exp_p,
                                       sizeof(exp_p), out_rm_status)) {
                            void* fd_handle = reinterpret_cast<void*>(static_cast<uintptr_t>(export_fd));
                            ok = (cuMemImportFromShareableHandle(out_handle, fd_handle,
                                                                 CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) ==
                                  CUDA_SUCCESS);
                        }
                    }
                }
            }
        }
    }

    if (export_fd >= 0) ::close(export_fd);
    if (hmem) rm_free(ctl_fd, hclient, hdev, hmem);
    if (hdev) rm_free(ctl_fd, hclient, hclient, hdev);
    if (hclient) rm_free(ctl_fd, hclient, 0u, hclient);
    ::close(ctl_fd);
    return ok;
}

bool map_vmm_device(CUmemGenericAllocationHandle handle, size_t alloc_bytes, int dev, void** out_ptr) {
    CUdeviceptr dptr = 0u;
    if (cuMemAddressReserve(&dptr, alloc_bytes, kGb10CarveoutGranule, 0u, 0ull) != CUDA_SUCCESS) return false;
    if (cuMemMap(dptr, alloc_bytes, 0u, handle, 0ull) != CUDA_SUCCESS) {
        (void)cuMemAddressFree(dptr, alloc_bytes);
        return false;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = dev;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (cuMemSetAccess(dptr, alloc_bytes, &access, 1u) != CUDA_SUCCESS) {
        (void)cuMemUnmap(dptr, alloc_bytes);
        (void)cuMemAddressFree(dptr, alloc_bytes);
        return false;
    }
    *out_ptr = reinterpret_cast<void*>(dptr);
    return true;
}

bool fallback_cuda_malloc(Gb10CarveoutBuf& out, size_t nbytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, nbytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    out.ptr           = p;
    out.bytes         = nbytes;
    out.alloc_bytes   = nbytes;
    out.vmm_handle    = 0ull;
    out.is_carveout   = false;
    out.gpu_cacheable = true;
    return true;
}

}  // namespace

bool gb10_carveout_alloc(Gb10CarveoutBuf& out, size_t nbytes, bool gpu_cacheable, bool allow_fallback) {
    if (!gb10_carveout_free(out)) return false;
    if (nbytes == 0u) return true;

    ensure_cuda_ready();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        dev = 0;
    }

    const size_t aligned = gb10_carveout_align(nbytes);
    bool reserved = false;
    uint64_t reserved_free_gen = 0ull;
    if (aligned > 0u && aligned <= kGb10CarveoutMaxBytes) {
        CarveoutState& s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (probe_platform_locked(s, dev) && aligned <= s.soft_cap && s.used <= s.soft_cap - aligned) {
            s.used += aligned;
            reserved_free_gen = s.free_gen;
            reserved = true;
        }
    }

    if (reserved) {
        CUmemGenericAllocationHandle handle = 0u;
        uint32_t rm_status = 0u;
        bool perm_unavail = false;
        void* dptr = nullptr;
        if (rm_carveout_import(dev, aligned, gpu_cacheable, &handle, &rm_status, &perm_unavail)) {
            if (map_vmm_device(handle, aligned, dev, &dptr)) {
                out.ptr           = dptr;
                out.bytes         = nbytes;
                out.alloc_bytes   = aligned;
                out.vmm_handle    = static_cast<uint64_t>(handle);
                out.is_carveout   = true;
                out.gpu_cacheable = gpu_cacheable;
                return true;
            }
            (void)cuMemRelease(handle);
        }
        CarveoutState& s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        s.used = (s.used >= aligned) ? (s.used - aligned) : 0u;
        if (perm_unavail) s.perm_unavail = true;
        if (rm_status == kNvErrNoMemory && s.free_gen == reserved_free_gen) {
            const size_t cap = (s.used + aligned > kGb10CarveoutGranule)
                                   ? (s.used + aligned - kGb10CarveoutGranule)
                                   : 0u;
            s.soft_cap = std::min(s.soft_cap, cap);
        }
    }

    return allow_fallback ? fallback_cuda_malloc(out, nbytes) : false;
}

bool gb10_carveout_free(Gb10CarveoutBuf& buf) {
    if (!buf.ptr && buf.vmm_handle == 0ull) {
        buf = Gb10CarveoutBuf{};
        return true;
    }
    if (buf.is_carveout) {
        if (buf.ptr) {
            const CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(buf.ptr);
            if (!buf.unmapped) {
                if (cuMemUnmap(dptr, buf.alloc_bytes) != CUDA_SUCCESS) return false;
                buf.unmapped = true;
            }
            if (cuMemAddressFree(dptr, buf.alloc_bytes) == CUDA_SUCCESS) {
                buf.ptr = nullptr;
            }
        }
        if (buf.vmm_handle != 0ull) {
            if (cuMemRelease(static_cast<CUmemGenericAllocationHandle>(buf.vmm_handle)) == CUDA_SUCCESS) {
                buf.vmm_handle = 0ull;
                CarveoutState& s = state();
                std::lock_guard<std::mutex> lk(s.mu);
                s.used = (s.used >= buf.alloc_bytes) ? (s.used - buf.alloc_bytes) : 0u;
                s.free_gen++;
                s.soft_cap = kGb10CarveoutMaxBytes;
            }
        }
        if (buf.ptr || buf.vmm_handle != 0ull) return false;
    } else {
        if (cudaFree(buf.ptr) != cudaSuccess) return false;
    }
    buf = Gb10CarveoutBuf{};
    return true;
}

size_t gb10_carveout_used_bytes() {
    CarveoutState& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.used;
}

size_t gb10_carveout_remaining_bytes() {
    ensure_cuda_ready();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        dev = 0;
    }
    CarveoutState& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!probe_platform_locked(s, dev)) return 0u;
    return (s.soft_cap > s.used) ? (s.soft_cap - s.used) : 0u;
}

}  // namespace kimi
