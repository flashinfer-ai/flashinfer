#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <tvm/ffi/tvm_ffi.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace decodem {

// Private to the three host translation units. Never thrown after submission.
struct StreamClusterRefusal {};

inline void check(cudaError_t err, const char* site) {
  TVM_FFI_ICHECK_EQ(err, cudaSuccess) << site << ": " << cudaGetErrorString(err);
}

// Per-kernel, per-device bitmask cache for one-time cudaFuncSetAttribute opt-ins.
// Each call site passes a distinct Tag type so each concrete kernel specialization
// tracks its own configured-device bitmask.
template <typename Tag>
inline cudaError_t ensure_func_attrs_once(int device_id, const void* kernel,
                                          bool non_portable_cluster, int max_dynamic_smem) {
  static std::atomic<uint64_t> configured_devices{0};
  uint64_t const bit = (device_id >= 0 && device_id < 64) ? (uint64_t{1} << device_id) : 0;
  if (bit != 0 && (configured_devices.load(std::memory_order_acquire) & bit) != 0) {
    return cudaSuccess;
  }
  if (non_portable_cluster) {
    cudaError_t err =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (err != cudaSuccess) return err;
  }
  if (max_dynamic_smem >= 0) {
    cudaError_t err =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic_smem);
    if (err != cudaSuccess) return err;
  }
  if (bit != 0) {
    configured_devices.fetch_or(bit, std::memory_order_release);
  }
  return cudaSuccess;
}

inline cudaError_t get_device_sm_count(int device_id, int* out_numsm) {
  constexpr int kMaxCachedDevices = 64;
  static std::array<std::atomic<int>, kMaxCachedDevices> sm_counts{};
  if (device_id >= 0 && device_id < kMaxCachedDevices) {
    int count = sm_counts[device_id].load(std::memory_order_relaxed);
    if (count > 0) {
      *out_numsm = count;
      return cudaSuccess;
    }
    cudaError_t err = cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device_id);
    if (err != cudaSuccess) return err;
    if (count > 0) {
      sm_counts[device_id].store(count, std::memory_order_relaxed);
    }
    *out_numsm = count;
    return cudaSuccess;
  }
  return cudaDeviceGetAttribute(out_numsm, cudaDevAttrMultiProcessorCount, device_id);
}

namespace detail {

using StreamGetCtx = CUresult(CUDAAPI*)(CUstream, CUcontext*);
#if CUDA_VERSION >= 12040
using CtxFromGreenCtx = CUresult(CUDAAPI*)(CUcontext*, CUgreenCtx);
#endif
#if CUDA_VERSION >= 12050
using StreamGetCtxV2 = CUresult(CUDAAPI*)(CUstream, CUcontext*, CUgreenCtx*);
#endif
using CtxGetId = CUresult(CUDAAPI*)(CUcontext, unsigned long long*);

template <typename Proc>
inline Proc load_driver_proc(char const* name, int version) {
  void* address = nullptr;
  CUdriverProcAddressQueryResult status{};
  if (cuGetProcAddress(name, &address, version, CU_GET_PROC_ADDRESS_DEFAULT, &status) !=
          CUDA_SUCCESS ||
      status != CU_GET_PROC_ADDRESS_SUCCESS) {
    return nullptr;
  }
  return reinterpret_cast<Proc>(address);
}

struct DriverApi {
  StreamGetCtx stream_ctx = nullptr;
#if CUDA_VERSION >= 12050
  StreamGetCtxV2 stream_ctx_v2 = nullptr;
#endif
#if CUDA_VERSION >= 12040
  CtxFromGreenCtx ctx_from_green_ctx = nullptr;
#endif
  CtxGetId ctx_id = nullptr;

  DriverApi() {
    int driver = 0;
    if (cuDriverGetVersion(&driver) != CUDA_SUCCESS) return;
    stream_ctx = load_driver_proc<StreamGetCtx>("cuStreamGetCtx", 9020);
    if (driver >= 12000) {
      ctx_id = load_driver_proc<CtxGetId>("cuCtxGetId", 12000);
    }
#if CUDA_VERSION >= 12040
    if (driver >= 12040) {
      ctx_from_green_ctx = load_driver_proc<CtxFromGreenCtx>("cuCtxFromGreenCtx", 12040);
    }
#endif
#if CUDA_VERSION >= 12050
    if (driver >= 12050) {
      stream_ctx_v2 = load_driver_proc<StreamGetCtxV2>("cuStreamGetCtx", 12050);
    }
#endif
  }
};

inline DriverApi const& driver_api() {
  static DriverApi const api;
  return api;
}

inline CUcontext green_context_of(DriverApi const& api, CUstream stream) {
#if CUDA_VERSION >= 12050
  if (api.stream_ctx_v2 == nullptr || api.ctx_from_green_ctx == nullptr) return nullptr;
  CUcontext context = nullptr;
  CUgreenCtx green = nullptr;
  if (api.stream_ctx_v2(stream, &context, &green) != CUDA_SUCCESS || green == nullptr) {
    return nullptr;
  }
  context = nullptr;
  return api.ctx_from_green_ctx(&context, green) == CUDA_SUCCESS ? context : nullptr;
#else
  (void)api;
  (void)stream;
  return nullptr;
#endif
}

// Resolve a never-reused CUDA context ID for `stream` on `device_id`.
// Uses only CUDA graph capture-safe driver queries (never `cuStreamGetId` /
// `cudaStreamGetId`, which fail and invalidate a capturing stream).
inline bool resolve_stream_context_id(cudaStream_t stream, int device_id, uint64_t* out_ctx_id) {
  DriverApi const& api = driver_api();
  if (api.ctx_id == nullptr) return false;

  uintptr_t const raw_stream = reinterpret_cast<uintptr_t>(stream);
  CUstream const cu_stream = reinterpret_cast<CUstream>(stream);
  CUcontext context = nullptr;
  if (raw_stream <= 2) {
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) return false;
  } else if (api.stream_ctx == nullptr || api.stream_ctx(cu_stream, &context) != CUDA_SUCCESS) {
    context = nullptr;
  }
  if (context == nullptr) {
    // Non-default stream: never fall back to cuCtxGetCurrent(), which may hold the full primary
    // context while the caller submits onto a green-context stream without pushing that context.
    context = green_context_of(api, cu_stream);
    if (context == nullptr) return false;
  }

  constexpr int kMaxCachedDevices = 64;
  if (device_id >= 0 && device_id < kMaxCachedDevices) {
    struct PrimaryCtxCache {
      std::once_flag init;
      CUcontext handle = nullptr;
      uint64_t ctx_id = 0;
      bool valid = false;
    };
    static std::array<PrimaryCtxCache, kMaxCachedDevices> primary_ctxs{};
    auto& primary = primary_ctxs[device_id];
    std::call_once(primary.init, [&] {
      CUdevice cu_dev = 0;
      CUcontext handle = nullptr;
      unsigned long long id = 0;
      if (cuDeviceGet(&cu_dev, device_id) == CUDA_SUCCESS &&
          cuDevicePrimaryCtxRetain(&handle, cu_dev) == CUDA_SUCCESS &&
          api.ctx_id(handle, &id) == CUDA_SUCCESS) {
        primary.handle = handle;
        primary.ctx_id = static_cast<uint64_t>(id);
        primary.valid = true;
      }
    });
    if (primary.valid && context == primary.handle) {
      *out_ctx_id = primary.ctx_id;
      return true;
    }
  }

  unsigned long long id = 0;
  if (api.ctx_id(context, &id) != CUDA_SUCCESS) return false;
  *out_ctx_id = static_cast<uint64_t>(id);
  return true;
}

inline bool kernel_requires_cluster(const void* kernel) {
  constexpr size_t kSlots = 64;
  struct Slot {
    const void* kernel = nullptr;
    bool requires_cluster = false;
  };
  thread_local std::array<Slot, kSlots> cache{};
  size_t const idx =
      ((reinterpret_cast<uintptr_t>(kernel) >> 4) * 11400714819323198485ULL) & (kSlots - 1);
  auto& slot = cache[idx];
  if (slot.kernel == kernel) {
    return slot.requires_cluster;
  }
  cudaFuncAttributes attr{};
  check(cudaFuncGetAttributes(&attr, kernel), "decodem function attributes");
  bool const req = attr.requiredClusterWidth > 1 || attr.requiredClusterHeight > 1 ||
                   attr.requiredClusterDepth > 1;
  slot.kernel = kernel;
  slot.requires_cluster = req;
  return req;
}

struct AdmitKey {
  int device_id;
  uint64_t ctx_id;
  const void* kernel;
  uint32_t block_x;
  uint32_t block_y;
  uint32_t block_z;
  uint32_t cluster_x;
  uint32_t cluster_y;
  uint32_t cluster_z;
  uint32_t dynamic_smem_bytes;
  uint8_t dynamic_cluster;
  uint8_t sched_policy;

  bool operator==(AdmitKey const& o) const noexcept {
    return device_id == o.device_id && ctx_id == o.ctx_id && kernel == o.kernel &&
           block_x == o.block_x && block_y == o.block_y && block_z == o.block_z &&
           cluster_x == o.cluster_x && cluster_y == o.cluster_y && cluster_z == o.cluster_z &&
           dynamic_smem_bytes == o.dynamic_smem_bytes && dynamic_cluster == o.dynamic_cluster &&
           sched_policy == o.sched_policy;
  }
};

inline size_t hash_admit_key(AdmitKey const& k) noexcept {
  uint64_t h = k.ctx_id ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.device_id)) << 32);
  auto mix = [&h](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
  mix(reinterpret_cast<uintptr_t>(k.kernel));
  mix((static_cast<uint64_t>(k.block_x) << 32) | k.dynamic_smem_bytes);
  mix((static_cast<uint64_t>(k.cluster_x) << 32) | (static_cast<uint64_t>(k.cluster_y) << 16) |
      k.cluster_z);
  mix((static_cast<uint64_t>(k.block_y) << 32) | (static_cast<uint64_t>(k.block_z) << 16) |
      (static_cast<uint64_t>(k.dynamic_cluster) << 8) | k.sched_policy);
  return static_cast<size_t>(h);
}

struct AdmitSlot {
  bool occupied = false;
  AdmitKey key{};
  bool admitted = false;
};

inline AdmitSlot& admit_cache_slot(AdmitKey const& key) {
  constexpr size_t kSlots = 128;
  thread_local std::array<AdmitSlot, kSlots> cache{};
  return cache[hash_admit_key(key) & (kSlots - 1)];
}

}  // namespace detail

template <class Kernel>
void admit(const cudaLaunchConfig_t& cfg, Kernel kernel) {
  // Some specializations use __cluster_dims__, HMMA supplies the dimensions
  // in cfg, and ordinary single-CTA kernels require no cluster admission.
  bool dynamic_cluster = false;
  bool cacheable = true;
  uint32_t cluster_x = 0;
  uint32_t cluster_y = 0;
  uint32_t cluster_z = 0;
  uint8_t sched_policy = 0;
  for (unsigned i = 0; i < cfg.numAttrs; ++i) {
    if (cfg.attrs[i].id == cudaLaunchAttributeClusterDimension) {
      dynamic_cluster = true;
      cluster_x = cfg.attrs[i].val.clusterDim.x;
      cluster_y = cfg.attrs[i].val.clusterDim.y;
      cluster_z = cfg.attrs[i].val.clusterDim.z;
    } else if (cfg.attrs[i].id == cudaLaunchAttributeClusterSchedulingPolicyPreference) {
      sched_policy = static_cast<uint8_t>(cfg.attrs[i].val.clusterSchedulingPolicyPreference);
    } else {
      cacheable = false;
    }
  }
  const void* kernel_ptr = reinterpret_cast<const void*>(kernel);
  if (!dynamic_cluster && !detail::kernel_requires_cluster(kernel_ptr)) {
    return;
  }

  int device_id = -1;
  uint64_t ctx_id = 0;
  if (cacheable) {
    if (cudaGetDevice(&device_id) != cudaSuccess ||
        !detail::resolve_stream_context_id(cfg.stream, device_id, &ctx_id)) {
      cacheable = false;
    }
  }

  detail::AdmitKey key{};
  detail::AdmitSlot* slot = nullptr;
  if (cacheable) {
    key = detail::AdmitKey{device_id,
                           ctx_id,
                           kernel_ptr,
                           cfg.blockDim.x,
                           cfg.blockDim.y,
                           cfg.blockDim.z,
                           cluster_x,
                           cluster_y,
                           cluster_z,
                           static_cast<uint32_t>(cfg.dynamicSmemBytes),
                           static_cast<uint8_t>(dynamic_cluster),
                           sched_policy};
    slot = &detail::admit_cache_slot(key);
    if (slot->occupied && slot->key == key) {
      if (!slot->admitted) throw StreamClusterRefusal{};
      return;
    }
  }

  int active = -1;
  cudaError_t err = cudaOccupancyMaxActiveClusters(&active, kernel, &cfg);
  if (err == cudaErrorInvalidClusterSize) {
    // This handled runtime error must not leak into the subsequent stock call.
    cudaError_t pending = cudaGetLastError();
    if (pending != err) check(pending, "decodem pending CUDA error");
    if (slot != nullptr) {
      slot->occupied = true;
      slot->key = key;
      slot->admitted = false;
    }
    throw StreamClusterRefusal{};
  }
  check(err, "decodem cluster occupancy");
  bool const admitted = active > 0;
  if (slot != nullptr) {
    slot->occupied = true;
    slot->key = key;
    slot->admitted = admitted;
  }
  if (!admitted) throw StreamClusterRefusal{};
  TVM_FFI_ICHECK_GT(active, 0);
}

template <class Kernel, class... Args>
void submit(dim3 grid, dim3 block, size_t bytes, cudaStream_t stream, Kernel kernel, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = stream;
  admit(cfg, kernel);
  check(cudaLaunchKernelEx(&cfg, kernel, args...), "decodem launch");
}

}  // namespace decodem
