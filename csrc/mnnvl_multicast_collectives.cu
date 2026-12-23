/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// NVSwitch hardware multicast and sentinel one-shot collectives over 3-stage
// symmetric memory buffers (CUDA-graph safe; pure device-side stage state).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include "tvm_ffi_utils.h"

namespace flashinfer::comm::mnnvl_multicast {

constexpr uint32_t kSentinel = 0xFFFFFFFFu;
constexpr uint32_t kSanitized = 0x7FFFFFFFu;
constexpr int kAgThreads = 128;
constexpr int kRsThreads = 256;
constexpr int kSrcPerGroup = 8;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint4 sanitize_v4(uint4 v) {
  v.x = v.x == kSentinel ? kSanitized : v.x;
  v.y = v.y == kSentinel ? kSanitized : v.y;
  v.z = v.z == kSentinel ? kSanitized : v.z;
  v.w = v.w == kSentinel ? kSanitized : v.w;
  return v;
}

__device__ __forceinline__ bool landed_v4(uint4 v) {
  return v.x != kSentinel && v.y != kSentinel && v.z != kSentinel && v.w != kSentinel;
}

__device__ __forceinline__ uint4 ld_volatile_v4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_multimem_v4(uint4* mc, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(mc), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ void st_remote_v4(uint4* p, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 multimem_ld_reduce_bf16_v4(const uint4* mc) {
  uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(mc)
               : "memory");
#else
  asm volatile("trap;");
#endif
  return v;
}

__device__ __forceinline__ void multimem_red_add_u32_rel(uint32_t* mc, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;" ::"l"(mc), "r"(val) : "memory");
#else
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void finish_ag_stage(uint32_t* state, int stage,
                                                uint32_t received_pkts) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t const total = gridDim.x * gridDim.y;
    __threadfence();
    uint32_t const old = atomicAdd(&state[1], 1u);
    if (old == total - 1u) {
      state[2 + stage] = received_pkts;
      state[0] = (stage + 1) % 3;
      state[1] = 0u;
      __threadfence();
    }
  }
}

struct AgParams {
  const uint4* in;
  uint4* out;
  uint4* mc;
  uint4* local;
  uint32_t* state;  // [0]=stage, [1]=arrivals, [2..4]=dirty pkts per stage
  int64_t stage_pkts;
  int n_pkt;
  int rank;
  int world;
  int use_mc;
  const uint64_t* peers;
};

__global__ void __launch_bounds__(kAgThreads) multicast_all_gather_kernel(AgParams a) {
  pdl_wait();
  int const stage = static_cast<int>(*reinterpret_cast<volatile uint32_t*>(&a.state[0]));
  int const dirty = (stage + 2) % 3;
  uint32_t const dirty_n = a.state[2 + dirty];
  uint4* const cur_local = a.local + stage * a.stage_pkts;
  uint4* const dirty_local = a.local + dirty * a.stage_pkts;

  int const p = blockIdx.x * kAgThreads + threadIdx.x;
  int const g = blockIdx.y;
  uint4 mine = make_uint4(0, 0, 0, 0);
  if (p < a.n_pkt) {
    mine = a.in[p];
    if (g == 0) {
      int64_t const off = stage * a.stage_pkts + static_cast<int64_t>(a.rank) * a.n_pkt + p;
      uint4 const s = sanitize_v4(mine);
      if (a.use_mc) {
        st_multimem_v4(a.mc + off, s);
      } else {
        for (int r = 0; r < a.world; ++r) {
          if (r != a.rank) {
            st_remote_v4(reinterpret_cast<uint4*>(a.peers[r]) + off, s);
          }
        }
      }
    }
  }

  // Re-arm the stage from two calls ago while peer packets are in flight.
  {
    int64_t const tid =
        (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * kAgThreads + threadIdx.x;
    int64_t const stride = static_cast<int64_t>(gridDim.x) * gridDim.y * kAgThreads;
    uint4 const sent = make_uint4(kSentinel, kSentinel, kSentinel, kSentinel);
    for (int64_t i = tid; i < dirty_n; i += stride) {
      dirty_local[i] = sent;
    }
  }

  if (p < a.n_pkt) {
    int const s0 = g * kSrcPerGroup;
    uint4 v[kSrcPerGroup];
#pragma unroll
    for (int j = 0; j < kSrcPerGroup; ++j) {
      int const s = s0 + j;
      if (s < a.world && s != a.rank) {
        v[j] = ld_volatile_v4(cur_local + static_cast<int64_t>(s) * a.n_pkt + p);
      }
    }
#pragma unroll
    for (int j = 0; j < kSrcPerGroup; ++j) {
      int const s = s0 + j;
      if (s >= a.world) {
        continue;
      }
      uint4* const dst = a.out + static_cast<int64_t>(s) * a.n_pkt + p;
      if (s == a.rank) {
        *dst = mine;
        continue;
      }
      uint4 x = v[j];
      while (!landed_v4(x)) {
        x = ld_volatile_v4(cur_local + static_cast<int64_t>(s) * a.n_pkt + p);
      }
      *dst = x;
    }
  }

  finish_ag_stage(a.state, stage, static_cast<uint32_t>(a.world) * a.n_pkt);
  pdl_trigger();
}

struct RsParams {
  const uint4* in;
  uint4* out;
  uint4* mc;
  uint4* local;
  uint32_t* mc_barrier;
  uint32_t* loc_barrier;
  uint32_t* state;  // [0]=stage (0..2), [1]=gen, [2]=p1_arrived, [3]=ready_gen, [4]=p2_done
  int64_t stage_pkts;
  int slice_pkts;
  int rank;
  int world;
};

__global__ void __launch_bounds__(kRsThreads) multicast_reduce_scatter_bf16_kernel(RsParams a) {
  pdl_wait();
  int const stage = static_cast<int>(*reinterpret_cast<volatile uint32_t*>(&a.state[0]));
  uint32_t const gen = (*reinterpret_cast<volatile uint32_t*>(&a.state[1])) + 1u;
  int64_t const gtid = static_cast<int64_t>(blockIdx.x) * kRsThreads + threadIdx.x;
  int64_t const stride = static_cast<int64_t>(gridDim.x) * kRsThreads;
  int64_t const total_pkts = static_cast<int64_t>(a.world) * a.slice_pkts;

  uint4* const dst_stage = a.local + stage * a.stage_pkts;
  for (int64_t i = gtid; i < total_pkts; i += stride) {
    dst_stage[i] = a.in[i];
  }

  // Co-resident grid + cross-GPU NVSwitch multicast barrier (requires gridDim.x <= SM count).
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    uint32_t const arrived = atomicAdd(&a.state[2], 1u) + 1u;
    if (arrived == gridDim.x) {
      a.state[2] = 0u;
      multimem_red_add_u32_rel(a.mc_barrier + stage, 1u);
      // Uses of `stage` including `gen`: (gen - 1) / 3 + 1.
      uint32_t const target_cnt = (((gen - 1u) / 3u) + 1u) * static_cast<uint32_t>(a.world);
      while (ld_acquire_sys_u32(a.loc_barrier + stage) < target_cnt) {
      }
      st_release_gpu_u32(&a.state[3], gen);
    } else {
      while (ld_acquire_gpu_u32(&a.state[3]) < gen) {
      }
    }
  }
  __syncthreads();

  uint4 const* const mc_slice =
      a.mc + stage * a.stage_pkts + static_cast<int64_t>(a.rank) * a.slice_pkts;
  for (int64_t i = gtid; i < a.slice_pkts; i += stride) {
    a.out[i] = multimem_ld_reduce_bf16_v4(mc_slice + i);
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    uint32_t const done = atomicAdd(&a.state[4], 1u) + 1u;
    if (done == gridDim.x) {
      a.state[4] = 0u;
      a.state[0] = (stage + 1) % 3;
      a.state[1] = gen;
      __threadfence();
    }
  }
  pdl_trigger();
}

void check_common_args(TensorView inp, TensorView out, TensorView state, int64_t local_base,
                       int64_t stage_bytes, int64_t rank, int64_t world_size, int64_t shard_bytes,
                       int64_t inp_bytes, int64_t out_bytes) {
  TVM_FFI_ICHECK(shard_bytes > 0 && (shard_bytes % 16) == 0)
      << "shard byte size must be positive and 16-byte aligned, got " << shard_bytes;
  TVM_FFI_ICHECK(world_size >= 2 && rank >= 0 && rank < world_size)
      << "invalid rank/world_size: rank=" << rank << ", world_size=" << world_size;
  TVM_FFI_ICHECK(stage_bytes > 0 && (stage_bytes % 16) == 0)
      << "stage_bytes must be positive and 16-byte aligned, got " << stage_bytes;
  TVM_FFI_ICHECK(shard_bytes <= stage_bytes / world_size)
      << "payload exceeds stage_bytes: " << shard_bytes << " * " << world_size << " > "
      << stage_bytes;
  TVM_FFI_ICHECK(shard_bytes / 16 <= std::numeric_limits<int>::max())
      << "shard byte size exceeds packet limit";
  TVM_FFI_ICHECK_EQ(inp.numel() * get_element_size(inp), inp_bytes) << "inp byte size mismatch";
  TVM_FFI_ICHECK_EQ(out.numel() * get_element_size(out), out_bytes) << "out byte size mismatch";
  TVM_FFI_ICHECK(state.dtype() == dl_int32 || state.dtype() == dl_uint32)
      << "state must be int32 or uint32";
  TVM_FFI_ICHECK(state.numel() >= 5) << "state must hold at least 5 int32/uint32 elements";
  TVM_FFI_ICHECK(local_base != 0 && (static_cast<uintptr_t>(local_base) & 15ULL) == 0ULL)
      << "local_base must be non-null and 16-byte aligned";
  const uintptr_t inp_addr = reinterpret_cast<uintptr_t>(inp.data_ptr());
  const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out.data_ptr());
  TVM_FFI_ICHECK((inp_addr & 15ULL) == 0ULL) << "inp must be 16-byte aligned";
  TVM_FFI_ICHECK((out_addr & 15ULL) == 0ULL) << "out must be 16-byte aligned";
  TVM_FFI_ICHECK(inp_addr + static_cast<size_t>(inp_bytes) <= out_addr ||
                 out_addr + static_cast<size_t>(out_bytes) <= inp_addr)
      << "inp and out must not overlap";
}

template <typename Kernel, typename Params>
void launch_ex(Kernel kernel, dim3 grid, int threads, Params const& p, bool pdl,
               cudaStream_t stream, char const* name) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  if (pdl) {
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
  cudaError_t const err = cudaLaunchKernelEx(&cfg, kernel, p);
  TVM_FFI_ICHECK(err == cudaSuccess) << name << " launch failed: " << cudaGetErrorString(err);
}

}  // namespace flashinfer::comm::mnnvl_multicast

void mnnvl_multicast_all_gather(TensorView inp, TensorView out, int64_t mc_base, int64_t local_base,
                                TensorView state, int64_t stage_bytes, int64_t rank,
                                int64_t world_size, int64_t nbytes, TensorView peers, bool use_mc,
                                bool launch_with_pdl) {
  namespace mc = flashinfer::comm::mnnvl_multicast;
  CHECK_INPUT(inp);
  CHECK_INPUT(out);
  CHECK_INPUT(state);
  CHECK_INPUT(peers);
  CHECK_DEVICE(inp, out);
  CHECK_DEVICE(inp, state);
  CHECK_DEVICE(inp, peers);

  mc::check_common_args(inp, out, state, local_base, stage_bytes, rank, world_size, nbytes, nbytes,
                        nbytes * world_size);
  TVM_FFI_ICHECK(stage_bytes / 16 <= std::numeric_limits<uint32_t>::max())
      << "stage_bytes exceeds packet count limit";
  if (use_mc) {
    TVM_FFI_ICHECK(mc_base != 0 && (static_cast<uintptr_t>(mc_base) & 15ULL) == 0ULL)
        << "mc_base must be non-null and 16-byte aligned when use_mc=true";
  } else {
    TVM_FFI_ICHECK(peers.dtype() == dl_int64 || peers.dtype() == dl_uint64)
        << "peers must be int64 or uint64";
    TVM_FFI_ICHECK(peers.numel() >= world_size)
        << "peers must hold at least world_size entries when use_mc=false";
  }

  mc::AgParams a{};
  a.in = static_cast<uint4 const*>(inp.data_ptr());
  a.out = static_cast<uint4*>(out.data_ptr());
  a.mc = reinterpret_cast<uint4*>(mc_base);
  a.local = reinterpret_cast<uint4*>(local_base);
  a.state = static_cast<uint32_t*>(state.data_ptr());
  a.stage_pkts = stage_bytes / 16;
  a.n_pkt = static_cast<int>(nbytes / 16);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world_size);
  a.use_mc = use_mc ? 1 : 0;
  a.peers = static_cast<uint64_t const*>(peers.data_ptr());

  dim3 grid((a.n_pkt + mc::kAgThreads - 1) / mc::kAgThreads,
            (a.world + mc::kSrcPerGroup - 1) / mc::kSrcPerGroup);
  ffi::CUDADeviceGuard device_guard(inp.device().device_id);
  mc::launch_ex(mc::multicast_all_gather_kernel, grid, mc::kAgThreads, a, launch_with_pdl,
                get_stream(inp.device()), "mnnvl_multicast_all_gather");
}

void mnnvl_multicast_reduce_scatter_bf16(TensorView inp, TensorView out, int64_t mc_base,
                                         int64_t local_base, int64_t mc_barrier,
                                         int64_t loc_barrier, TensorView state, int64_t stage_bytes,
                                         int64_t rank, int64_t world_size, int64_t slice_bytes,
                                         int64_t ctas, bool launch_with_pdl) {
  namespace mc = flashinfer::comm::mnnvl_multicast;
  CHECK_INPUT_AND_TYPE(inp, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(out, dl_bfloat16);
  CHECK_INPUT(state);
  CHECK_DEVICE(inp, out);
  CHECK_DEVICE(inp, state);

  mc::check_common_args(inp, out, state, local_base, stage_bytes, rank, world_size, slice_bytes,
                        slice_bytes * world_size, slice_bytes);
  TVM_FFI_ICHECK(mc_base != 0 && (static_cast<uintptr_t>(mc_base) & 15ULL) == 0ULL)
      << "mc_base must be non-null and 16-byte aligned";
  TVM_FFI_ICHECK(mc_barrier != 0 && loc_barrier != 0)
      << "mc_barrier and loc_barrier must be non-null";
  TVM_FFI_ICHECK(ctas > 0) << "ctas must be positive, got " << ctas;

  mc::RsParams a{};
  a.in = static_cast<uint4 const*>(inp.data_ptr());
  a.out = static_cast<uint4*>(out.data_ptr());
  a.mc = reinterpret_cast<uint4*>(mc_base);
  a.local = reinterpret_cast<uint4*>(local_base);
  a.mc_barrier = reinterpret_cast<uint32_t*>(mc_barrier);
  a.loc_barrier = reinterpret_cast<uint32_t*>(loc_barrier);
  a.state = static_cast<uint32_t*>(state.data_ptr());
  a.stage_pkts = stage_bytes / 16;
  a.slice_pkts = static_cast<int>(slice_bytes / 16);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world_size);

  ffi::CUDADeviceGuard device_guard(inp.device().device_id);
  mc::launch_ex(mc::multicast_reduce_scatter_bf16_kernel, dim3(static_cast<int>(ctas)),
                mc::kRsThreads, a, launch_with_pdl, get_stream(inp.device()),
                "mnnvl_multicast_reduce_scatter_bf16");
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(mnnvl_multicast_all_gather, mnnvl_multicast_all_gather);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mnnvl_multicast_reduce_scatter_bf16,
                              mnnvl_multicast_reduce_scatter_bf16);
