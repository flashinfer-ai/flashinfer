// TVM-FFI binding/launch TU for the SM90 W4A16 mxfp4 latent routed MoE kernels.
// The framework-independent device code lives in
// include/flashinfer/fused_moe/fused_moe_w4a16_mxfp4_latent_sm90/kernels.cuh;
// this TU keeps the host-side launch glue and dispatch.

#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <flashinfer/fused_moe/fused_moe_w4a16_mxfp4_latent_sm90/kernels.cuh>

#include "tvm_ffi_utils.h"

namespace {

inline void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    // Report the saved return value, but do not leave this synchronous API
    // failure for the next call's post-launch cudaGetLastError check.
    static_cast<void>(cudaGetLastError());
    TVM_FFI_ICHECK(false) << "w4a16_mxfp4_latent_routed_moe: " << what
                          << " failed: " << cudaGetErrorString(status);
  }
}

constexpr size_t kDecodeSmem = LH * 2 + RCAP * 8;

#if CUDA_VERSION >= 12040
// Resolve through the runtime already linked into the module. decltype is
// unevaluated: it does not import the named function from the driver DSO.
template <typename Fn>
Fn green_entry(const char* name) {
  void* ptr = nullptr;
  cudaDriverEntryPointQueryResult query{};
#if CUDART_VERSION >= 12050
  check_cuda(cudaGetDriverEntryPointByVersion(name, &ptr, 12040, cudaEnableDefault, &query), name);
#else
  check_cuda(cudaGetDriverEntryPoint(name, &ptr, cudaEnableDefault, &query), name);
#endif
  TVM_FFI_ICHECK(query == cudaDriverEntryPointSuccess && ptr != nullptr)
      << "w4a16_mxfp4_latent_routed_moe: driver entry unavailable: " << name;
  return reinterpret_cast<Fn>(ptr);
}
#endif

int decode_grid(int device, cudaStream_t stream) {
  static std::atomic<int> blocks_per_sm[64] = {};
  const bool cacheable = device >= 0 && device < 64;
  int nb = cacheable ? blocks_per_sm[device].load(std::memory_order_relaxed) : 0;
  if (!nb) {
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, moe_dec_k, 512, kDecodeSmem),
               "cudaOccupancyMaxActiveBlocksPerMultiprocessor(moe_dec_k)");
    TVM_FFI_ICHECK(nb > 0) << "moe_dec_k cannot reside on this device";
    if (cacheable) blocks_per_sm[device].store(nb, std::memory_order_relaxed);
  }

  int driver = 0;
  check_cuda(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
  if (driver >= 12040) {
#if CUDA_VERSION >= 12040
    static const auto get_green =
        green_entry<decltype(&cuStreamGetGreenCtx)>("cuStreamGetGreenCtx");
    CUgreenCtx green = nullptr;
    CUresult status = get_green(stream, &green);
    TVM_FFI_ICHECK(status == CUDA_SUCCESS) << "cuStreamGetGreenCtx failed: " << int(status);
    if (green != nullptr) {
      static const auto get_resource =
          green_entry<decltype(&cuGreenCtxGetDevResource)>("cuGreenCtxGetDevResource");
      CUdevResource resource{};
      status = get_resource(green, &resource, CU_DEV_RESOURCE_TYPE_SM);
      TVM_FFI_ICHECK(status == CUDA_SUCCESS) << "cuGreenCtxGetDevResource failed: " << int(status);
      TVM_FFI_ICHECK(resource.type == CU_DEV_RESOURCE_TYPE_SM && resource.sm.smCount > 0)
          << "empty stream SM resource";
      return std::min<long long>(DGRID, 1LL * nb * resource.sm.smCount);
    }
#else
    // Old headers cannot describe CUdevResource. Do not infer that the
    // *driver* lacks green streams from the toolkit used to build this TU.
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(DGRID);
    config.blockDim = dim3(512);
    config.dynamicSmemBytes = kDecodeSmem;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    int clusters = 0;
    check_cuda(cudaOccupancyMaxActiveClusters(&clusters, moe_dec_k, &config),
               "cudaOccupancyMaxActiveClusters(moe_dec_k)");
    TVM_FFI_ICHECK(clusters > 0) << "no resident decode blocks on stream";
    return std::min(DGRID, clusters);
#endif
  }
  // Non-green stream (including default streams), or pre-green driver.
  int sms = 0;
  check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device),
             "cudaDeviceGetAttribute(multiProcessorCount)");
  TVM_FFI_ICHECK(sms > 0) << "empty device SM resource";
  return std::min<long long>(DGRID, 1LL * nb * sms);
}

// Makes x's device current for the whole enqueue sequence (allocations,
// occupancy queries and kernel launches all act on the CURRENT device) and
// restores the caller's device on scope exit, including on exceptions.
class ScopedSetDevice {
 public:
  explicit ScopedSetDevice(int device) {
    check_cuda(cudaGetDevice(&previous_), "cudaGetDevice");
    if (previous_ != device) {
      check_cuda(cudaSetDevice(device), "cudaSetDevice");
      restore_ = true;
    }
  }
  ScopedSetDevice(ScopedSetDevice const&) = delete;
  ScopedSetDevice& operator=(ScopedSetDevice const&) = delete;
  ~ScopedSetDevice() {
    if (restore_) static_cast<void>(cudaSetDevice(previous_));
  }

 private:
  int previous_ = -1;
  bool restore_ = false;
};

}  // namespace

// Byte offsets of the per-call scratch regions for T tokens: routing tables,
// the activated intermediate and the FP32 combine accumulator.
struct WorkspaceLayout {
  size_t off_x, off_p, off_w, off_h, off_acc, bytes;
  explicit WorkspaceLayout(int64_t T) {
    const size_t cap = static_cast<size_t>(T) * KTOP;
    off_x = 512;
    off_p = off_x + (cap + EL) * sizeof(int);
    off_w = off_p + cap * sizeof(int);
    off_h = off_w + cap * sizeof(float);
    off_acc = off_h + cap * IH * sizeof(__half);
    bytes = off_acc + static_cast<size_t>(T) * LH * sizeof(float);
  }
};

int64_t w4a16_mxfp4_latent_routed_moe_workspace_size_run(int64_t num_tokens) {
  TVM_FFI_ICHECK(num_tokens > 0) << "w4a16_mxfp4_latent_routed_moe: token count must be positive";
  return static_cast<int64_t>(WorkspaceLayout(num_tokens).bytes);
}

// `workspace` is caller-owned scratch of at least
// w4a16_mxfp4_latent_routed_moe_workspace_size(T) bytes on x's device. The
// launcher holds no state between calls: nothing is allocated, cached or
// freed here, so eager calls and CUDA-graph capture take the same path and
// the buffer's lifetime and stream ordering belong to the caller's allocator.
void w4a16_mxfp4_latent_routed_moe_run(TensorView x, TensorView w13p, TensorView w13s,
                                       TensorView w2p, TensorView w2s, TensorView ids,
                                       TensorView tw, TensorView workspace, TensorView out) {
  int T = (int)x.shape()[0];
  const int device = x.device().device_id;
  ScopedSetDevice device_guard(device);
  cudaStream_t st = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
  int MT = (T <= 64) ? 1 : MMM;

  const WorkspaceLayout layout(T);
  const size_t off_e = 0, off_m = 256, off_x = layout.off_x, off_p = layout.off_p;
  const size_t off_w = layout.off_w, off_h = layout.off_h, off_acc = layout.off_acc;
  int nout = T * LH;
  TVM_FFI_ICHECK(workspace.device().device_type == kDLCUDA &&
                 workspace.device().device_id == device)
      << "w4a16_mxfp4_latent_routed_moe: workspace must be on x's device";
  TVM_FFI_ICHECK(workspace.ndim() == 1 && workspace.dtype().bits == 8)
      << "w4a16_mxfp4_latent_routed_moe: workspace must be a 1-D uint8 buffer";
  TVM_FFI_ICHECK(static_cast<size_t>(workspace.shape()[0]) >= layout.bytes)
      << "w4a16_mxfp4_latent_routed_moe: workspace holds " << workspace.shape()[0]
      << " bytes, need " << layout.bytes;
  const int coop = MT == 1 ? decode_grid(device, st) : 0;
  void* ws_ptr = workspace.data_ptr();
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(ws_ptr) % 16 == 0)
      << "w4a16_mxfp4_latent_routed_moe: workspace must be 16-byte aligned";
  char* b = static_cast<char*>(ws_ptr);
  int* eoff = reinterpret_cast<int*>(b + off_e);
  int* moff = reinterpret_cast<int*>(b + off_m);
  int* mex = reinterpret_cast<int*>(b + off_x);
  int* ptok = reinterpret_cast<int*>(b + off_p);
  float* pw = reinterpret_cast<float*>(b + off_w);
  __half* hbuf = reinterpret_cast<__half*>(b + off_h);
  __nv_bfloat16* hbufb = reinterpret_cast<__nv_bfloat16*>(b + off_h);

  float* acc = reinterpret_cast<float*>(b + off_acc);
  check_cuda(cudaMemsetAsync(acc, 0, (size_t)nout * sizeof(float), st), "cudaMemsetAsync(acc)");
  if (MT != 1) {
    route_k<false><<<1, 256, 0, st>>>(static_cast<const int*>(ids.data_ptr()),
                                      static_cast<const float*>(tw.data_ptr()), T, MT, eoff, moff,
                                      mex, ptok, pw, nullptr);
    check_cuda(cudaGetLastError(), "route_k<false>");
  }

  if (MT == 1) {
    const __nv_bfloat16* xp = static_cast<const __nv_bfloat16*>(x.data_ptr());
    const uint8_t* a1 = static_cast<const uint8_t*>(w13p.data_ptr());
    const uint8_t* a2 = static_cast<const uint8_t*>(w13s.data_ptr());
    const uint8_t* a3 = static_cast<const uint8_t*>(w2p.data_ptr());
    const uint8_t* a4 = static_cast<const uint8_t*>(w2s.data_ptr());
    const int* a5 = static_cast<const int*>(ids.data_ptr());
    const float* a6 = static_cast<const float*>(tw.data_ptr());
    void* args[] = {(void*)&xp, (void*)&a1, (void*)&a2,   (void*)&a3, (void*)&a4,
                    (void*)&a5, (void*)&a6, (void*)&hbuf, (void*)&T,  (void*)&acc};
    check_cuda(cudaLaunchCooperativeKernel((const void*)moe_dec_k, dim3(coop), dim3(512), args,
                                           kDecodeSmem, st),
               "cudaLaunchCooperativeKernel(moe_dec_k)");
  } else {
    size_t sm1 = (size_t)(MMM + 2 * MNT) * MSTR * 2;
    size_t sm2 = (size_t)(MMM + 2 * MNT) * MSTR * 2;
    fc1_m_k<<<528, 256, sm1, st>>>(static_cast<const __nv_bfloat16*>(x.data_ptr()),
                                   static_cast<const uint8_t*>(w13p.data_ptr()),
                                   static_cast<const uint8_t*>(w13s.data_ptr()), eoff, moff, mex,
                                   ptok, hbufb);
    check_cuda(cudaGetLastError(), "fc1_m_k");
    fc2_m_k<<<528, 256, sm2, st>>>(hbufb, static_cast<const uint8_t*>(w2p.data_ptr()),
                                   static_cast<const uint8_t*>(w2s.data_ptr()), eoff, moff, mex,
                                   ptok, pw, acc);
    check_cuda(cudaGetLastError(), "fc2_m_k");
  }
  finalize_k<<<(nout + 255) / 256, 256, 0, st>>>(acc, static_cast<__nv_bfloat16*>(out.data_ptr()),
                                                 nout);
  check_cuda(cudaGetLastError(), "finalize_k");
}

// Exported by csrc/flashinfer_fused_moe_w4a16_mxfp4_latent_sm90_binding.cu
