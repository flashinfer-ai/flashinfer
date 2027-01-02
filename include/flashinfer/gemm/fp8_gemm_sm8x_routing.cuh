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
// Fused SM8x FP8/MXFP8 routing and row-grouping kernels.
// Replaces multi-kernel PyTorch routing chains in flashinfer/gemm/fp8_gemm_sm8x.py
// (_group_rows, m_indptr -> ids, masked_m -> ids, starts/ends -> ids, m_keys clamp)
// with single-launch, CUDA-graph-safe CUDA kernels (no host syncs, no intermediate buffers).
#ifndef FLASHINFER_GEMM_FP8_GEMM_SM8X_ROUTING_CUH_
#define FLASHINFER_GEMM_FP8_GEMM_SM8X_ROUTING_CUH_

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>

#include "tvm_ffi_utils.h"

namespace flashinfer::fp8_gemm_sm8x_routing {

constexpr int kMaxSmemGroups = 4096;
constexpr int kBlockThreads = 256;
constexpr int kGroupThreads = 1024;

__device__ __forceinline__ int clamp_i64_to_i32(int64_t v, int64_t lo, int64_t hi) {
  if (v < lo) v = lo;
  if (v > hi) v = hi;
  return static_cast<int>(v);
}

__device__ __forceinline__ int upper_bound_i32(const int* __restrict__ arr, int n, int key) {
  int lo = 0;
  int hi = n;
  while (lo < hi) {
    const int mid = lo + ((hi - lo) >> 1);
    if (arr[mid] <= key) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__device__ __forceinline__ int upper_bound_i64(const int64_t* __restrict__ arr, int n,
                                               int64_t key) {
  int lo = 0;
  int hi = n;
  while (lo < hi) {
    const int mid = lo + ((hi - lo) >> 1);
    if (arr[mid] <= key) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

template <bool kMax>
__device__ __forceinline__ int scan_op(int a, int b) {
  if constexpr (kMax) {
    return a > b ? a : b;
  } else {
    return a + b;
  }
}

template <bool kMax>
__device__ __forceinline__ int warp_inclusive_scan(int val, int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int up = __shfl_up_sync(0xffffffffu, val, off);
    if (lane >= off) {
      val = scan_op<kMax>(val, up);
    }
  }
  return val;
}

// Block-wide inclusive scan over arr[0..n-1] (kThreads threads, kThreads/32 warps, identity = 0).
template <bool kMax, int kThreads>
__device__ __forceinline__ void block_inclusive_scan(int* __restrict__ arr, int n, int* warp_buf) {
  constexpr int kWarps = kThreads / 32;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  int running = 0;
  for (int base = 0; base < n; base += kThreads) {
    const int idx = base + tid;
    const int val = (idx < n) ? arr[idx] : 0;
    const int w_prefix = warp_inclusive_scan<kMax>(val, lane);
    if (lane == 31) {
      warp_buf[warp] = w_prefix;
    }
    __syncthreads();
    if (warp == 0) {
      int wv = (lane < kWarps) ? warp_buf[lane] : 0;
#pragma unroll
      for (int off = 1; off < kWarps; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, wv, off);
        if (lane >= off) {
          wv = scan_op<kMax>(wv, up);
        }
      }
      if (lane < kWarps) {
        warp_buf[lane] = wv;
      }
    }
    __syncthreads();
    int prefix = scan_op<kMax>(w_prefix, running);
    if (warp > 0) {
      prefix = scan_op<kMax>(prefix, warp_buf[warp - 1]);
    }
    if (idx < n) {
      arr[idx] = prefix;
    }
    running = scan_op<kMax>(running, warp_buf[kWarps - 1]);
    __syncthreads();
  }
}

// Multi-CTA single-launch replacement for _group_rows(starts, ends, rows, r, max_blocks, meta,
// rowmap, perm). Each CTA scans the small L2-resident group table in shared memory, then all CTAs
// partition max_blocks across SMs in parallel with coalesced rowmap writes and no inter-CTA sync.
template <typename IdxT>
__global__ __launch_bounds__(kGroupThreads, 1) void fp8_group_rows_kernel(
    const IdxT* __restrict__ starts, const IdxT* __restrict__ ends, const void* __restrict__ perm,
    const int perm_is_i64, const int64_t rows, const int r, const int groups, const int max_blocks,
    int* __restrict__ meta, int* __restrict__ rowmap) {
  extern __shared__ int smem_group[];
  // Layout: [end[groups], sz[groups], s[groups]] -> 3 * groups ints.
  int* smem_end = smem_group;
  int* smem_sz = smem_group + groups;
  int* smem_s = smem_group + 2 * groups;
  __shared__ int warp_buf[kGroupThreads / 32];

  const int tid = threadIdx.x;
  for (int g = tid; g < groups; g += kGroupThreads) {
    const int s = clamp_i64_to_i32(static_cast<int64_t>(starts[g]), 0, rows);
    const int e = clamp_i64_to_i32(static_cast<int64_t>(ends[g]), 0, rows);
    const int sz = e > s ? (e - s) : 0;
    const int nbg = sz > 0 ? ((sz - 1) / r + 1) : 0;
    smem_s[g] = s;
    smem_sz[g] = sz;
    smem_end[g] = nbg;
  }
  __syncthreads();

  block_inclusive_scan<false, kGroupThreads>(smem_end, groups, warp_buf);

  const int total_blocks = smem_end[groups - 1];
  if (blockIdx.x == 0 && tid == 0) {
    meta[0] = total_blocks;
  }
  if (max_blocks == 0) {
    return;
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int kNumWarps = kGroupThreads / 32;
  const int global_warp = static_cast<int>(blockIdx.x) * kNumWarps + warp;
  const int total_warps = static_cast<int>(gridDim.x) * kNumWarps;

  if (r == 8 || r == 16 || r == 32) {
    const int r_shift = (r == 8) ? 3 : ((r == 16) ? 4 : 5);
    const int r_mask = r - 1;
    const int blocks_per_warp = 32 >> r_shift;
    const int sub_lane = lane >> r_shift;
    const int j = lane & r_mask;
    const int step = total_warps * blocks_per_warp;

    for (int blk_base = global_warp * blocks_per_warp; blk_base < max_blocks; blk_base += step) {
      const int blk = blk_base + sub_lane;
      int64_t row_base = 0;
      if (blk < max_blocks) {
        const int ub = upper_bound_i32(smem_end, groups, blk);
        const int e = ub < groups ? ub : (groups - 1);
        const int sz_e = smem_sz[e];
        const int nbg_e = sz_e > 0 ? ((sz_e - 1) / r + 1) : 0;
        const int64_t start_blk = static_cast<int64_t>(smem_end[e]) - nbg_e;
        const int64_t local = static_cast<int64_t>(blk) - start_blk;
        const int64_t rem = static_cast<int64_t>(sz_e) - local * r;
        const int cnt = rem <= 0 ? 0 : (rem >= r ? r : static_cast<int>(rem));
        row_base = static_cast<int64_t>(smem_s[e]) + local * r;
        if (j == 0) {
          meta[1 + blk] = e;
          meta[1 + max_blocks + blk] = cnt;
        }
        const int64_t out_idx = static_cast<int64_t>(blk) * r + j;
        if (j < cnt) {
          const int64_t row_idx = row_base + j;
          if (perm != nullptr) {
            rowmap[out_idx] = perm_is_i64
                                  ? static_cast<int>(static_cast<const int64_t*>(perm)[row_idx])
                                  : static_cast<const int32_t*>(perm)[row_idx];
          } else {
            rowmap[out_idx] = static_cast<int>(row_idx);
          }
        } else {
          rowmap[out_idx] = -1;
        }
      }
    }
  } else {
    for (int blk = global_warp; blk < max_blocks; blk += total_warps) {
      int cnt = 0;
      int64_t row_base = 0;
      if (lane == 0) {
        const int ub = upper_bound_i32(smem_end, groups, blk);
        const int e = ub < groups ? ub : (groups - 1);
        const int sz_e = smem_sz[e];
        const int nbg_e = sz_e > 0 ? ((sz_e - 1) / r + 1) : 0;
        const int64_t start_blk = static_cast<int64_t>(smem_end[e]) - nbg_e;
        const int64_t local = static_cast<int64_t>(blk) - start_blk;
        const int64_t rem = static_cast<int64_t>(sz_e) - local * r;
        cnt = rem <= 0 ? 0 : (rem >= r ? r : static_cast<int>(rem));
        row_base = static_cast<int64_t>(smem_s[e]) + local * r;
        meta[1 + blk] = e;
        meta[1 + max_blocks + blk] = cnt;
      }
      cnt = __shfl_sync(0xffffffffu, cnt, 0);
      row_base = __shfl_sync(0xffffffffu, row_base, 0);
      const int64_t out_base = static_cast<int64_t>(blk) * r;
      for (int j = lane; j < r; j += 32) {
        if (j < cnt) {
          const int64_t row_idx = row_base + j;
          if (perm != nullptr) {
            rowmap[out_base + j] =
                perm_is_i64 ? static_cast<int>(static_cast<const int64_t*>(perm)[row_idx])
                            : static_cast<const int32_t*>(perm)[row_idx];
          } else {
            rowmap[out_base + j] = static_cast<int>(row_idx);
          }
        } else {
          rowmap[out_base + j] = -1;
        }
      }
    }
  }
}

// Fused m_indptr -> ids kernel: computes nondecreasing cummax(clamp(m_indptr, 0, rows)) in shared
// memory and writes upper_bound(cummax, t) - 1 for each t in [0, rows).
template <typename IdxT>
__global__ __launch_bounds__(kBlockThreads) void fp8_indptr_ids_kernel(
    const IdxT* __restrict__ m_indptr, const int groups, const int64_t rows,
    int* __restrict__ out_ids) {
  extern __shared__ int smem_ip[];
  __shared__ int warp_buf[8];

  const int tid = threadIdx.x;
  for (int g = tid; g < groups; g += kBlockThreads) {
    smem_ip[g] = clamp_i64_to_i32(static_cast<int64_t>(m_indptr[g]), 0, rows);
  }
  __syncthreads();
  block_inclusive_scan<true, kBlockThreads>(smem_ip, groups, warp_buf);

  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * kBlockThreads + tid; t < rows; t += stride) {
    const int ub = upper_bound_i32(smem_ip, groups, static_cast<int>(t));
    out_ids[t] = ub - 1;
  }
}

// Fused masked_m -> ids kernel: for idx in [0, batches * m), writes b if t < masked_m[b] else -1.
template <typename IdxT>
__global__ __launch_bounds__(kBlockThreads) void fp8_masked_ids_kernel(
    const IdxT* __restrict__ masked_m, const int batches, const int64_t m,
    int* __restrict__ out_ids) {
  const int64_t total = static_cast<int64_t>(batches) * m;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; idx < total;
       idx += stride) {
    const int b = static_cast<int>(idx / m);
    const int64_t t = idx - static_cast<int64_t>(b) * m;
    out_ids[idx] = (t < static_cast<int64_t>(masked_m[b])) ? b : -1;
  }
}

// Fused starts/ends -> ids kernel (_span_ids): loads starts and ends into shared memory and writes
// g if t < ends[g] else -1 for each t in [0, rows).
template <typename IdxT>
__global__ __launch_bounds__(kBlockThreads) void fp8_span_ids_kernel(
    const IdxT* __restrict__ starts, const IdxT* __restrict__ ends, const int groups,
    const int64_t rows, int* __restrict__ out_ids) {
  extern __shared__ int64_t smem_span[];
  int64_t* smem_s = smem_span;
  int64_t* smem_e = smem_span + groups;

  const int tid = threadIdx.x;
  for (int g = tid; g < groups; g += kBlockThreads) {
    smem_s[g] = static_cast<int64_t>(starts[g]);
    smem_e[g] = static_cast<int64_t>(ends[g]);
  }
  __syncthreads();

  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * kBlockThreads + tid; t < rows; t += stride) {
    const int g = upper_bound_i64(smem_s, groups, t) - 1;
    const int end_idx = g < 0 ? (groups - 1) : g;
    out_ids[t] = (t < smem_e[end_idx]) ? g : -1;
  }
}

// Fused m_keys clamp + int32 conversion: out[i] = clamp(m_keys[i], -1, groups).
template <typename IdxT>
__global__ __launch_bounds__(kBlockThreads) void fp8_clamp_ids_kernel(
    const IdxT* __restrict__ m_keys, const int groups, const int64_t rows,
    int* __restrict__ out_ids) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < rows;
       i += stride) {
    out_ids[i] = clamp_i64_to_i32(static_cast<int64_t>(m_keys[i]), -1, groups);
  }
}

inline void check_routing_launch(const char* name) {
  const cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "fp8_gemm_sm8x_routing: " << name << " launch failed: " << cudaGetErrorString(err);
}

template <int Tag, typename KernelT>
inline void set_max_smem_if_needed(KernelT kern, int smem_bytes, int dev_id, const char* name) {
  if (smem_bytes <= 32 * 1024) {
    return;
  }
  static std::atomic<int> configured[64] = {};
  if (dev_id < 64 && configured[dev_id].load(std::memory_order_relaxed)) {
    return;
  }
  const cudaError_t err = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kMaxSmemGroups * 3 * sizeof(int64_t));
  TVM_FFI_ICHECK(err == cudaSuccess) << "fp8_gemm_sm8x_routing: cudaFuncSetAttribute(" << name
                                     << ") failed: " << cudaGetErrorString(err);
  if (dev_id < 64) {
    configured[dev_id].store(1, std::memory_order_relaxed);
  }
}

void group_rows(TensorView starts, TensorView ends, int64_t rows, int64_t r, int64_t max_blocks,
                TensorView meta, TensorView rowmap, tvm::ffi::Optional<TensorView> perm) {
  CHECK_INPUT(starts);
  CHECK_INPUT(ends);
  CHECK_INPUT_AND_TYPE(meta, dl_int32);
  CHECK_INPUT_AND_TYPE(rowmap, dl_int32);
  CHECK_DEVICE(meta, starts);
  CHECK_DEVICE(meta, ends);
  CHECK_DEVICE(meta, rowmap);
  TVM_FFI_ICHECK(starts.ndim() == 1 && ends.ndim() == 1) << "starts and ends must be 1D";
  const int64_t groups = starts.size(0);
  TVM_FFI_ICHECK(groups >= 1 && groups <= kMaxSmemGroups && ends.size(0) == groups)
      << "starts and ends must be non-empty, <= " << kMaxSmemGroups << ", and equal length";
  TVM_FFI_ICHECK(starts.dtype() == dl_int32 || starts.dtype() == dl_int64)
      << "starts must have dtype int32 or int64";
  TVM_FFI_ICHECK(ends.dtype() == starts.dtype()) << "ends must match starts dtype";
  TVM_FFI_ICHECK(rows >= 0 && rows <= INT_MAX && r >= 1 && r <= INT_MAX && max_blocks >= 0 &&
                 max_blocks <= INT_MAX)
      << "rows/r/max_blocks out of range";
  TVM_FFI_ICHECK(meta.numel() >= 1 + 2 * max_blocks && rowmap.numel() >= max_blocks * r)
      << "meta or rowmap buffer too small";

  const void* perm_ptr = nullptr;
  int perm_is_i64 = 0;
  if (perm.has_value()) {
    TensorView pv = perm.value();
    CHECK_INPUT(pv);
    CHECK_DEVICE(meta, pv);
    TVM_FFI_ICHECK(pv.ndim() == 1 && pv.size(0) >= rows) << "perm must be 1D with length >= rows";
    TVM_FFI_ICHECK(pv.dtype() == dl_int32 || pv.dtype() == dl_int64)
        << "perm must have dtype int32 or int64";
    perm_ptr = pv.data_ptr();
    perm_is_i64 = (pv.dtype() == dl_int64) ? 1 : 0;
  }

  ffi::CUDADeviceGuard device_guard(meta.device().device_id);
  cudaStream_t stream = get_stream(meta.device());
  const int dev_id = meta.device().device_id;
  const int smem_bytes = static_cast<int>(3 * groups * sizeof(int));
  const int grid =
      max_blocks == 0
          ? 1
          : static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((max_blocks + 7) / 8, 128)));

  if (starts.dtype() == dl_int32) {
    auto kern = fp8_group_rows_kernel<int32_t>;
    set_max_smem_if_needed<0>(kern, smem_bytes, dev_id, "group_rows_i32");
    kern<<<grid, kGroupThreads, smem_bytes, stream>>>(
        static_cast<const int32_t*>(starts.data_ptr()),
        static_cast<const int32_t*>(ends.data_ptr()), perm_ptr, perm_is_i64, rows,
        static_cast<int>(r), static_cast<int>(groups), static_cast<int>(max_blocks),
        static_cast<int*>(meta.data_ptr()), static_cast<int*>(rowmap.data_ptr()));
  } else {
    auto kern = fp8_group_rows_kernel<int64_t>;
    set_max_smem_if_needed<1>(kern, smem_bytes, dev_id, "group_rows_i64");
    kern<<<grid, kGroupThreads, smem_bytes, stream>>>(
        static_cast<const int64_t*>(starts.data_ptr()),
        static_cast<const int64_t*>(ends.data_ptr()), perm_ptr, perm_is_i64, rows,
        static_cast<int>(r), static_cast<int>(groups), static_cast<int>(max_blocks),
        static_cast<int*>(meta.data_ptr()), static_cast<int*>(rowmap.data_ptr()));
  }
  check_routing_launch("group_rows");
}

void indptr_ids(TensorView m_indptr, int64_t rows, TensorView out_ids) {
  CHECK_INPUT(m_indptr);
  CHECK_INPUT_AND_TYPE(out_ids, dl_int32);
  CHECK_DEVICE(out_ids, m_indptr);
  TVM_FFI_ICHECK(m_indptr.ndim() == 1) << "m_indptr must be 1D";
  TVM_FFI_ICHECK(m_indptr.dtype() == dl_int32 || m_indptr.dtype() == dl_int64)
      << "m_indptr must have dtype int32 or int64";
  const int64_t groups = m_indptr.size(0);
  TVM_FFI_ICHECK(groups >= 1 && groups <= kMaxSmemGroups)
      << "m_indptr length must be in [1, " << kMaxSmemGroups << "]";
  TVM_FFI_ICHECK(rows >= 0 && rows <= INT_MAX && out_ids.numel() >= rows)
      << "rows or out_ids buffer invalid";
  if (rows == 0) return;

  const int smem_bytes = static_cast<int>(groups * sizeof(int));
  const int grid = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>((rows + kBlockThreads - 1) / kBlockThreads, 1024)));

  ffi::CUDADeviceGuard device_guard(m_indptr.device().device_id);
  cudaStream_t stream = get_stream(m_indptr.device());

  if (m_indptr.dtype() == dl_int32) {
    fp8_indptr_ids_kernel<int32_t><<<grid, kBlockThreads, smem_bytes, stream>>>(
        static_cast<const int32_t*>(m_indptr.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  } else {
    fp8_indptr_ids_kernel<int64_t><<<grid, kBlockThreads, smem_bytes, stream>>>(
        static_cast<const int64_t*>(m_indptr.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  }
  check_routing_launch("indptr_ids");
}

void masked_ids(TensorView masked_m, int64_t m, TensorView out_ids) {
  CHECK_INPUT(masked_m);
  CHECK_INPUT_AND_TYPE(out_ids, dl_int32);
  CHECK_DEVICE(out_ids, masked_m);
  TVM_FFI_ICHECK(masked_m.ndim() == 1) << "masked_m must be 1D";
  TVM_FFI_ICHECK(masked_m.dtype() == dl_int32 || masked_m.dtype() == dl_int64)
      << "masked_m must have dtype int32 or int64";
  const int64_t batches = masked_m.size(0);
  TVM_FFI_ICHECK(batches >= 1 && batches <= INT_MAX && m >= 0) << "batches or m out of range";
  const int64_t total = batches * m;
  TVM_FFI_ICHECK(out_ids.numel() >= total) << "out_ids buffer too small";
  if (total == 0) return;

  const int grid = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>((total + kBlockThreads - 1) / kBlockThreads, 1024)));

  ffi::CUDADeviceGuard device_guard(masked_m.device().device_id);
  cudaStream_t stream = get_stream(masked_m.device());

  if (masked_m.dtype() == dl_int32) {
    fp8_masked_ids_kernel<int32_t><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const int32_t*>(masked_m.data_ptr()), static_cast<int>(batches), m,
        static_cast<int*>(out_ids.data_ptr()));
  } else {
    fp8_masked_ids_kernel<int64_t><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const int64_t*>(masked_m.data_ptr()), static_cast<int>(batches), m,
        static_cast<int*>(out_ids.data_ptr()));
  }
  check_routing_launch("masked_ids");
}

void span_ids(TensorView starts, TensorView ends, int64_t rows, TensorView out_ids) {
  CHECK_INPUT(starts);
  CHECK_INPUT(ends);
  CHECK_INPUT_AND_TYPE(out_ids, dl_int32);
  CHECK_DEVICE(out_ids, starts);
  CHECK_DEVICE(out_ids, ends);
  TVM_FFI_ICHECK(starts.ndim() == 1 && ends.ndim() == 1) << "starts and ends must be 1D";
  const int64_t groups = starts.size(0);
  TVM_FFI_ICHECK(groups >= 1 && groups <= kMaxSmemGroups && ends.size(0) == groups)
      << "starts and ends must be non-empty, <= " << kMaxSmemGroups << ", and equal length";
  TVM_FFI_ICHECK(starts.dtype() == dl_int32 || starts.dtype() == dl_int64)
      << "starts must have dtype int32 or int64";
  TVM_FFI_ICHECK(ends.dtype() == starts.dtype()) << "ends must match starts dtype";
  TVM_FFI_ICHECK(rows >= 0 && out_ids.numel() >= rows) << "rows or out_ids buffer invalid";
  if (rows == 0) return;

  const int smem_bytes = static_cast<int>(2 * groups * sizeof(int64_t));
  const int grid = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>((rows + kBlockThreads - 1) / kBlockThreads, 1024)));

  ffi::CUDADeviceGuard device_guard(starts.device().device_id);
  cudaStream_t stream = get_stream(starts.device());
  const int dev_id = starts.device().device_id;

  if (starts.dtype() == dl_int32) {
    auto kern = fp8_span_ids_kernel<int32_t>;
    set_max_smem_if_needed<2>(kern, smem_bytes, dev_id, "span_ids_i32");
    kern<<<grid, kBlockThreads, smem_bytes, stream>>>(
        static_cast<const int32_t*>(starts.data_ptr()),
        static_cast<const int32_t*>(ends.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  } else {
    auto kern = fp8_span_ids_kernel<int64_t>;
    set_max_smem_if_needed<3>(kern, smem_bytes, dev_id, "span_ids_i64");
    kern<<<grid, kBlockThreads, smem_bytes, stream>>>(
        static_cast<const int64_t*>(starts.data_ptr()),
        static_cast<const int64_t*>(ends.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  }
  check_routing_launch("span_ids");
}

void clamp_ids(TensorView m_keys, int64_t groups, TensorView out_ids) {
  CHECK_INPUT(m_keys);
  CHECK_INPUT_AND_TYPE(out_ids, dl_int32);
  CHECK_DEVICE(out_ids, m_keys);
  TVM_FFI_ICHECK(m_keys.dtype() == dl_int32 || m_keys.dtype() == dl_int64)
      << "m_keys must have dtype int32 or int64";
  TVM_FFI_ICHECK(groups >= 0 && groups <= INT_MAX) << "groups out of range";
  const int64_t rows = m_keys.numel();
  TVM_FFI_ICHECK(out_ids.numel() >= rows) << "out_ids buffer too small";
  if (rows == 0) return;

  const int grid = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>((rows + kBlockThreads - 1) / kBlockThreads, 1024)));

  ffi::CUDADeviceGuard device_guard(m_keys.device().device_id);
  cudaStream_t stream = get_stream(m_keys.device());

  if (m_keys.dtype() == dl_int32) {
    fp8_clamp_ids_kernel<int32_t><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const int32_t*>(m_keys.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  } else {
    fp8_clamp_ids_kernel<int64_t><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const int64_t*>(m_keys.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  }
  check_routing_launch("clamp_ids");
}

}  // namespace flashinfer::fp8_gemm_sm8x_routing

#endif  // FLASHINFER_GEMM_FP8_GEMM_SM8X_ROUTING_CUH_
