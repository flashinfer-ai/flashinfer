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
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "mma_utils.cuh"

namespace flashinfer::sm90_ssd_combined {

constexpr int kMaxCudaDevices = 64;
constexpr int kChunkSize = 128;
constexpr int kWarpSize = 32;
constexpr float kLog2E = 1.4426950408889634f;

enum class StateDtype : int {
  kFP32 = 0,
  kBF16 = 1,
  kFP16 = 2,
};

__device__ __forceinline__ float load_dt_as_float(const void* ptr, int64_t idx, bool is_bf16) {
  return is_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx])
                 : static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ float load_state_as_float(const float* p, int64_t idx) { return p[idx]; }
__device__ __forceinline__ float load_state_as_float(const __nv_bfloat16* p, int64_t idx) {
  return __bfloat162float(p[idx]);
}
__device__ __forceinline__ float load_state_as_float(const __half* p, int64_t idx) {
  return __half2float(p[idx]);
}

__device__ __forceinline__ void store_float_as_state(float* p, int64_t idx, float v) { p[idx] = v; }
__device__ __forceinline__ void store_float_as_state(__nv_bfloat16* p, int64_t idx, float v) {
  p[idx] = __float2bfloat16_rn(v);
}
__device__ __forceinline__ void store_float_as_state(__half* p, int64_t idx, float v) {
  p[idx] = __float2half_rn(v);
}

struct alignas(8) Bf16x4 {
  __nv_bfloat162 lo;
  __nv_bfloat162 hi;
};

struct alignas(8) Halfx4 {
  __half2 lo;
  __half2 hi;
};

__device__ __forceinline__ float4 load_state_vec4_as_float4(const float* p, int64_t vec_idx) {
  return reinterpret_cast<const float4*>(p)[vec_idx];
}
__device__ __forceinline__ float4 load_state_vec4_as_float4(const __nv_bfloat16* p,
                                                            int64_t vec_idx) {
  const Bf16x4 raw = reinterpret_cast<const Bf16x4*>(p)[vec_idx];
  const float2 f01 = __bfloat1622float2(raw.lo);
  const float2 f23 = __bfloat1622float2(raw.hi);
  return make_float4(f01.x, f01.y, f23.x, f23.y);
}
__device__ __forceinline__ float4 load_state_vec4_as_float4(const __half* p, int64_t vec_idx) {
  const Halfx4 raw = reinterpret_cast<const Halfx4*>(p)[vec_idx];
  const float2 f01 = __half22float2(raw.lo);
  const float2 f23 = __half22float2(raw.hi);
  return make_float4(f01.x, f01.y, f23.x, f23.y);
}

__device__ __forceinline__ void store_float4_as_state_vec4(float* p, int64_t vec_idx, float4 v) {
  reinterpret_cast<float4*>(p)[vec_idx] = v;
}
__device__ __forceinline__ void store_float4_as_state_vec4(__nv_bfloat16* p, int64_t vec_idx,
                                                           float4 v) {
  const Bf16x4 raw{__float22bfloat162_rn(make_float2(v.x, v.y)),
                   __float22bfloat162_rn(make_float2(v.z, v.w))};
  reinterpret_cast<Bf16x4*>(p)[vec_idx] = raw;
}
__device__ __forceinline__ void store_float4_as_state_vec4(__half* p, int64_t vec_idx, float4 v) {
  const Halfx4 raw{__float22half2_rn(make_float2(v.x, v.y)),
                   __float22half2_rn(make_float2(v.z, v.w))};
  reinterpret_cast<Halfx4*>(p)[vec_idx] = raw;
}

__device__ __forceinline__ float load_state_any(const void* ptr, int64_t idx,
                                                StateDtype state_dtype) {
  if (state_dtype == StateDtype::kFP32) return static_cast<const float*>(ptr)[idx];
  if (state_dtype == StateDtype::kBF16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
  }
  return __half2float(static_cast<const __half*>(ptr)[idx]);
}

__device__ __forceinline__ void store_state_any(void* ptr, int64_t idx, float val,
                                                StateDtype state_dtype) {
  if (state_dtype == StateDtype::kFP32) {
    static_cast<float*>(ptr)[idx] = val;
  } else if (state_dtype == StateDtype::kBF16) {
    static_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(val);
  } else {
    static_cast<__half*>(ptr)[idx] = __float2half_rn(val);
  }
}

__device__ __forceinline__ float warp_segmented_prefix_sum(float val, int key) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int offset = 1; offset < kWarpSize; offset <<= 1) {
    const float earlier_v = __shfl_up_sync(0xffffffffu, val, offset);
    const int earlier_k = __shfl_up_sync(0xffffffffu, key, offset);
    if (lane >= offset && earlier_k == key) {
      val += earlier_v;
    }
  }
  return val;
}

__device__ __forceinline__ void compute_4warp_seg_carries(const float* s_warp_cs,
                                                          const int* s_warp_first_key,
                                                          const int* s_warp_last_key,
                                                          float* s_warp_carry) {
  // Single-thread (tid == 0) computation of segmented carry-in for the 4 warps of a 128-token
  // chunk (non-decreasing keys).
  float c0 = 0.0f;
  float c1 = (s_warp_last_key[0] == s_warp_first_key[1]) ? s_warp_cs[0] : 0.0f;
  float c2 = (s_warp_last_key[1] == s_warp_first_key[2])
                 ? (s_warp_cs[1] + ((s_warp_first_key[1] == s_warp_last_key[1]) ? c1 : 0.0f))
                 : 0.0f;
  float c3 = (s_warp_last_key[2] == s_warp_first_key[3])
                 ? (s_warp_cs[2] + ((s_warp_first_key[2] == s_warp_last_key[2]) ? c2 : 0.0f))
                 : 0.0f;
  s_warp_carry[0] = c0;
  s_warp_carry[1] = c1;
  s_warp_carry[2] = c2;
  s_warp_carry[3] = c3;
}

// ---------------------------------------------------------------------------
// Stage 0 (Varlen): Device-side cu_seqlens / seq_idx normalization (zero host sync)
// ---------------------------------------------------------------------------

__global__ void preprocess_cu_seqlens_kernel(
    const int32_t* __restrict__ cu_seqlens,  // [num_seqs+1]
    int seq_len, int num_seqs,
    int32_t* __restrict__ seq_idx_out,  // [seq_len]
    int32_t* __restrict__ seq_bounds    // [num_seqs * 2]
) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < num_seqs) {
    seq_bounds[tid * 2 + 0] = cu_seqlens[tid];
    seq_bounds[tid * 2 + 1] = cu_seqlens[tid + 1];
  }
  if (tid < seq_len) {
    // Upper-bound binary search: find largest s in [0, num_seqs - 1] with cu_seqlens[s] <= tid.
    int lo = 0;
    int hi = num_seqs - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (cu_seqlens[mid] <= tid) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    seq_idx_out[tid] = lo;
  }
}

template <typename IdxT>
__global__ void preprocess_seq_idx_kernel(
    const IdxT* __restrict__ seq_idx_in,  // [seq_len]
    int seq_len, int num_seqs,
    int32_t* __restrict__ seq_idx_out,  // [seq_len]
    int32_t* __restrict__ seq_bounds    // [num_seqs * 2] (zeroed)
) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= seq_len) return;
  const int32_t s = static_cast<int32_t>(seq_idx_in[t]);
  seq_idx_out[t] = s;
  if (s < 0 || s >= num_seqs) return;
  if (t == 0 || static_cast<int32_t>(seq_idx_in[t - 1]) != s) {
    seq_bounds[s * 2 + 0] = t;
  }
  if (t == seq_len - 1 || static_cast<int32_t>(seq_idx_in[t + 1]) != s) {
    seq_bounds[s * 2 + 1] = t + 1;
  }
}

inline cudaError_t launch_varlen_preprocess_cu_seqlens(const int32_t* cu_seqlens, int seq_len,
                                                       int num_seqs, int32_t* seq_idx_out,
                                                       int32_t* seq_bounds, cudaStream_t stream) {
  const int total = (seq_len > num_seqs) ? seq_len : num_seqs;
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  preprocess_cu_seqlens_kernel<<<blocks, threads, 0, stream>>>(cu_seqlens, seq_len, num_seqs,
                                                               seq_idx_out, seq_bounds);
  return cudaGetLastError();
}

inline cudaError_t launch_varlen_preprocess_seq_idx(const void* seq_idx_in, bool is_int64,
                                                    int seq_len, int num_seqs, int32_t* seq_idx_out,
                                                    int32_t* seq_bounds, cudaStream_t stream) {
  cudaError_t err = cudaMemsetAsync(seq_bounds, 0, sizeof(int32_t) * 2 * num_seqs, stream);
  if (err != cudaSuccess) return err;
  const int threads = 256;
  const int blocks = (seq_len + threads - 1) / threads;
  if (is_int64) {
    preprocess_seq_idx_kernel<int64_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int64_t*>(seq_idx_in), seq_len, num_seqs, seq_idx_out, seq_bounds);
  } else {
    preprocess_seq_idx_kernel<int32_t><<<blocks, threads, 0, stream>>>(
        static_cast<const int32_t*>(seq_idx_in), seq_len, num_seqs, seq_idx_out, seq_bounds);
  }
  return cudaGetLastError();
}

// Fast base-2 exponential helper (1 MUFU ex2.approx vs ~15-op IEEE expf).
__device__ __forceinline__ float exp2_fast(float x) { return exp2f(x * kLog2E); }

__device__ __forceinline__ bool bf16x2_has_nonfinite(uint32_t u) {
  return ((u & 0x7F800000u) == 0x7F800000u) || ((u & 0x00007F80u) == 0x00007F80u);
}

__device__ __forceinline__ bool sCx_has_nonfinite_128x64(const __nv_bfloat16* sCx, int tid) {
  bool local_nf = false;
  const uint4* u4 = reinterpret_cast<const uint4*>(sCx);
#pragma unroll
  for (int i = tid; i < 1024; i += 128) {
    const uint4 v = u4[i];
    if (bf16x2_has_nonfinite(v.x) || bf16x2_has_nonfinite(v.y) || bf16x2_has_nonfinite(v.z) ||
        bf16x2_has_nonfinite(v.w)) {
      local_nf = true;
    }
  }
  return __syncthreads_or(local_nf) != 0;
}

template <auto Kernel>
inline cudaError_t ensure_dynamic_smem(int smem_bytes, int static_smem_bytes = 0) {
  if (smem_bytes + static_smem_bytes <= 48 * 1024) {
    return cudaSuccess;
  }
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;

  static std::atomic<int> configured_smem[kMaxCudaDevices]{};
  static std::mutex mu;
  if (dev >= 0 && dev < kMaxCudaDevices) {
    if (smem_bytes <= configured_smem[dev].load(std::memory_order_acquire)) {
      return cudaSuccess;
    }
    std::lock_guard<std::mutex> lock(mu);
    if (smem_bytes <= configured_smem[dev].load(std::memory_order_relaxed)) {
      return cudaSuccess;
    }
    err = cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (err != cudaSuccess) return err;

    configured_smem[dev].store(smem_bytes, std::memory_order_release);
    return cudaSuccess;
  }
  return cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
}

__device__ __forceinline__ float warp_prefix_sum(float val) {
  const int lane = threadIdx.x % kWarpSize;
  for (int offset = 1; offset < kWarpSize; offset <<= 1) {
    const float earlier = __shfl_up_sync(0xffffffff, val, offset);
    if (lane >= offset) {
      val += earlier;
    }
  }
  return val;
}

__device__ __host__ __forceinline__ void super_chunk_range(int sc, int nchunks, int num_sc,
                                                           int& ch_start, int& ch_end) {
  const int base = nchunks / num_sc;
  const int rem = nchunks % num_sc;
  ch_start = sc * base + (sc < rem ? sc : rem);
  ch_end = ch_start + base + (sc < rem ? 1 : 0);
}

// ---------------------------------------------------------------------------
// Stage 1a: chunk_cumsum
// ---------------------------------------------------------------------------

__global__ void chunk_cumsum_kernel(const void* __restrict__ dt,  // [batch, seq_len, nheads]
                                    bool dt_is_bf16,
                                    const float* __restrict__ A,       // [nheads]
                                    const void* __restrict__ dt_bias,  // [nheads] or nullptr
                                    bool dt_bias_is_bf16, int seq_len, bool dt_softplus,
                                    float dt_min, float dt_max,
                                    float* __restrict__ dt_proc,  // [batch, nheads, nchunks, 128]
                                    float* __restrict__ dA_cs     // [batch, nheads, nchunks, 128]
) {
  __shared__ float s_mem[kChunkSize / kWarpSize];

  const int nheads = gridDim.y, nchunks = gridDim.x;
  const int b = blockIdx.z, h = blockIdx.y, ch = blockIdx.x;

  const int tid = threadIdx.x;
  const int warp = tid / kWarpSize, lane = tid % kWarpSize;
  const int t = ch * kChunkSize + tid;

  const int64_t dt_batch_offset = static_cast<int64_t>(b) * seq_len * nheads;

  float dt_val = 0.0f;
  float dA = 0.0f;

  if (t < seq_len) {
    dt_val =
        load_dt_as_float(dt, dt_batch_offset + static_cast<int64_t>(t) * nheads + h, dt_is_bf16);
    if (dt_bias != nullptr) {
      dt_val += load_dt_as_float(dt_bias, h, dt_bias_is_bf16);
    }
    if (dt_softplus) {
      // Overflow-safe softplus: max(x, 0) + log1p(exp(-|x|))
      dt_val = fmaxf(dt_val, 0.0f) + log1pf(expf(-fabsf(dt_val)));
    }
    dt_val = fminf(fmaxf(dt_val, dt_min), dt_max);
    // Clamp per-step log-decay >= -110.0f before prefix sum so a single huge dt
    // step cannot absorb subsequent smaller steps in FP32.
    dA = fmaxf(dt_val * A[h], -110.0f);
  }

  dA = warp_prefix_sum(dA);

  if (lane == kWarpSize - 1) {
    s_mem[warp] = dA;
  }

  __syncthreads();

  if (warp == 0) {
    float prefix_sum = (lane < (kChunkSize / kWarpSize)) ? s_mem[lane] : 0.0f;
    prefix_sum = warp_prefix_sum(prefix_sum);
    if (lane < (kChunkSize / kWarpSize)) {
      s_mem[lane] = prefix_sum;
    }
  }

  __syncthreads();

  if (warp > 0) {
    dA += s_mem[warp - 1];
  }

  const int64_t out_idx =
      ((static_cast<int64_t>(b) * nheads + h) * nchunks + ch) * kChunkSize + tid;

  dt_proc[out_idx] = dt_val;
  dA_cs[out_idx] = dA;
}

inline cudaError_t launch_chunk_cumsum(const void* dt,  // [batch, seq_len, nheads]
                                       bool dt_is_bf16,
                                       const float* A,       // [nheads]
                                       const void* dt_bias,  // [nheads] or nullptr
                                       bool dt_bias_is_bf16, bool dt_softplus, float dt_min,
                                       float dt_max, int batch, int seq_len, int nchunks,
                                       int nheads,
                                       float* dt_proc,  // [batch, nheads, nchunks, 128]
                                       float* dA_cs,    // [batch, nheads, nchunks, 128]
                                       cudaStream_t stream) {
  dim3 grid(nchunks, nheads, batch);
  dim3 block(kChunkSize);

  chunk_cumsum_kernel<<<grid, block, 0, stream>>>(dt, dt_is_bf16, A, dt_bias, dt_bias_is_bf16,
                                                  seq_len, dt_softplus, dt_min, dt_max, dt_proc,
                                                  dA_cs);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 1b (K1): chunk_state
// ---------------------------------------------------------------------------

template <bool kFuseCumsum, bool kVarlen = false>
__global__ void __launch_bounds__(128, 4) chunk_state_tc_kernel(
    const __nv_bfloat16* __restrict__ x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* __restrict__ B,  // [batch, seq_len, ngroups, nDim]
    const void* __restrict__ dt,          // [batch, seq_len, nheads] (used iff kFuseCumsum)
    bool dt_is_bf16,
    const float* __restrict__ A,       // [nheads] (used iff kFuseCumsum)
    const void* __restrict__ dt_bias,  // [nheads] or nullptr (used iff kFuseCumsum)
    bool dt_bias_is_bf16, bool dt_softplus, float dt_min, float dt_max,
    float* __restrict__ dt_proc,  // [batch, nheads, nchunks, 128] (out if kFuseCumsum else in)
    float* __restrict__ dA_cs,    // [batch, nheads, nchunks, 128] (out if kFuseCumsum else in)
    int seq_len, int ngroups, int dDim, int ndTiles, int nDim, int nnTiles,
    float* __restrict__ S_local,                   // [batch, nchunks, nheads, dDim, nDim]
    const int32_t* __restrict__ seq_idx = nullptr  // [seq_len] (used iff kVarlen)
) {
  // CTA (1 warpgroup = 128 threads) computes a [64, 128] tile of S_local via wgmma.m64n128k16.
  // Place 1024B-aligned SWIZZLE_128B buffers first (each [64, 64] strip is 8192 B = 8 * 1024 B,
  // so zero padding waste and SMEM address bits[9:7] == 000 for base_offset == 0).
  __shared__ __align__(1024) __nv_bfloat16 sx_hi[64 * 64];
  __shared__ __align__(1024) __nv_bfloat16 sx_lo[64 * 64];
  __shared__ __align__(1024) __nv_bfloat16 sB[2][64 * 64];
  __shared__ __align__(16) float sw[kChunkSize];
  __shared__ float s_warp_cs[kChunkSize / kWarpSize];
  __shared__ int s_warp_first_key[kChunkSize / kWarpSize];
  __shared__ int s_warp_last_key[kChunkSize / kWarpSize];
  __shared__ float s_warp_carry[kChunkSize / kWarpSize];
  __shared__ float s_dA_end;

  const int tiles_per_head = ndTiles * nnTiles;
  const int nheads = gridDim.y / tiles_per_head, nchunks = gridDim.x;
  const int b = blockIdx.z, h = blockIdx.y / tiles_per_head, tile_idx = blockIdx.y % tiles_per_head,
            ch = blockIdx.x;
  const int d_tile = tile_idx / nnTiles, n_tile = tile_idx % nnTiles;
  const int d_base = d_tile * 64, n_base = n_tile * 128;
  const int g = h / (nheads / ngroups);

  const int tid = threadIdx.x;
  const int warp = tid / kWarpSize, lane = tid % kWarpSize;

  const int64_t delta_idx = ((static_cast<int64_t>(b) * nheads + h) * nchunks + ch) * kChunkSize;

  if constexpr (kFuseCumsum) {
    const int t = ch * kChunkSize + tid;
    const int64_t dt_batch_offset = static_cast<int64_t>(b) * seq_len * nheads;
    float dt_val = 0.0f;
    float dA = 0.0f;
    if (t < seq_len) {
      dt_val =
          load_dt_as_float(dt, dt_batch_offset + static_cast<int64_t>(t) * nheads + h, dt_is_bf16);
      if (dt_bias != nullptr) {
        dt_val += load_dt_as_float(dt_bias, h, dt_bias_is_bf16);
      }
      if (dt_softplus) {
        dt_val = fmaxf(dt_val, 0.0f) + log1pf(expf(-fabsf(dt_val)));
      }
      dt_val = fminf(fmaxf(dt_val, dt_min), dt_max);
      dA = fmaxf(dt_val * A[h], -110.0f);
    }

    if constexpr (kVarlen) {
      const int my_seq = seq_idx[(t < seq_len) ? t : (seq_len - 1)];
      dA = warp_segmented_prefix_sum(dA, my_seq);
      if (lane == 0) s_warp_first_key[warp] = my_seq;
      if (lane == kWarpSize - 1) {
        s_warp_cs[warp] = dA;
        s_warp_last_key[warp] = my_seq;
      }
      __syncthreads();

      if (tid == 0) {
        compute_4warp_seg_carries(s_warp_cs, s_warp_first_key, s_warp_last_key, s_warp_carry);
      }
      __syncthreads();

      if (warp > 0 && my_seq == s_warp_first_key[warp]) {
        dA += s_warp_carry[warp];
      }
      if (d_tile == 0 && n_tile == 0) {
        dt_proc[delta_idx + tid] = dt_val;
        dA_cs[delta_idx + tid] = dA;
      }
      if (tid == kChunkSize - 1) {
        s_dA_end = dA;
      }
      __syncthreads();
      const int seq_last = s_warp_last_key[3];
      sw[tid] = (my_seq == seq_last) ? (expf(s_dA_end - dA) * dt_val) : 0.0f;
    } else {
      dA = warp_prefix_sum(dA);
      if (lane == kWarpSize - 1) {
        s_warp_cs[warp] = dA;
      }
      __syncthreads();

      if (warp == 0) {
        float prefix_sum = (lane < (kChunkSize / kWarpSize)) ? s_warp_cs[lane] : 0.0f;
        prefix_sum = warp_prefix_sum(prefix_sum);
        if (lane < (kChunkSize / kWarpSize)) {
          s_warp_cs[lane] = prefix_sum;
        }
      }
      __syncthreads();

      if (warp > 0) {
        dA += s_warp_cs[warp - 1];
      }
      if (d_tile == 0 && n_tile == 0) {
        dt_proc[delta_idx + tid] = dt_val;
        dA_cs[delta_idx + tid] = dA;
      }
      if (tid == kChunkSize - 1) {
        s_dA_end = dA;
      }
      __syncthreads();
      sw[tid] = expf(s_dA_end - dA) * dt_val;
    }
  } else {
    const float dA_end = dA_cs[delta_idx + kChunkSize - 1];
    sw[tid] = expf(dA_end - dA_cs[delta_idx + tid]) * dt_proc[delta_idx + tid];
  }
  __syncthreads();

  const __nv_bfloat16* B_base = B + static_cast<int64_t>(b) * seq_len * ngroups * nDim;
  const __nv_bfloat16* x_base = x + static_cast<int64_t>(b) * seq_len * nheads * dDim;

  float acc[64] = {};

  for (int k_base = 0; k_base < kChunkSize; k_base += 64) {
    // 8 threads load 1 row (16B each), 128 threads load 16 rows per iter
    const int row_inside = tid / 8;
    const int col = (tid % 8) * 8;

#pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 16) {
      const int row = r0 + row_inside;
      const int swiz = swizzle_64_offset(row, col);
      const int t = ch * kChunkSize + k_base + row;
      const bool active_t =
          (t < seq_len) && (!kVarlen || (kFuseCumsum && seq_idx[t] == s_warp_last_key[3]));
      const int64_t b_row_off = (static_cast<int64_t>(t) * ngroups + g) * nDim;

      const int n_col0 = n_base + col;
      const bool valid_b0 = active_t && (n_col0 < nDim);
      cp_async_cg_16B(sB[0] + swiz, valid_b0 ? (B_base + b_row_off + n_col0) : B_base,
                      valid_b0 ? 16 : 0);

      const int n_col1 = n_base + 64 + col;
      const bool valid_b1 = active_t && (n_col1 < nDim);
      cp_async_cg_16B(sB[1] + swiz, valid_b1 ? (B_base + b_row_off + n_col1) : B_base,
                      valid_b1 ? 16 : 0);
    }
    cp_async_commit();

#pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 16) {
      const int row = r0 + row_inside;
      const int swiz = swizzle_64_offset(row, col);

      const int t = ch * kChunkSize + k_base + row;
      const bool active_t =
          (t < seq_len) && (!kVarlen || (kFuseCumsum && seq_idx[t] == s_warp_last_key[3]));
      const int d_col = d_base + col;

      const bool valid_x = active_t && (d_col < dDim);
      if (!valid_x) {
        *reinterpret_cast<uint4*>(sx_hi + swiz) = uint4{};
        *reinterpret_cast<uint4*>(sx_lo + swiz) = uint4{};
        continue;
      }
      const __nv_bfloat16* g_x = x_base + (static_cast<int64_t>(t) * nheads + h) * dDim + d_col;

      const uint4 loaded = reinterpret_cast<const uint4*>(g_x)[0];
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&loaded);
      const float w = sw[k_base + row];

#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 xf = __bfloat1622float2(x2[i]);
        const float v0 = xf.x * w;
        const float v1 = xf.y * w;

        const __nv_bfloat162 hi = __floats2bfloat162_rn(v0, v1);
        const float2 hi_f = __bfloat1622float2(hi);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v0 - hi_f.x, v1 - hi_f.y);
        reinterpret_cast<__nv_bfloat162*>(sx_hi + swiz)[i] = hi;
        reinterpret_cast<__nv_bfloat162*>(sx_lo + swiz)[i] = lo;
      }
    }
    cp_async_wait_group<0>();
    fence_proxy_async_shared_cta();
    __syncthreads();

    wgmma_fence_acc(acc);
    wgmma_fence();

#pragma unroll
    for (int k0 = 0; k0 < 64; k0 += 16) {
      const uint64_t desc_x_hi =
          make_wgmma_desc(sx_hi + k0 * 64, /*lbo=*/128, /*sbo=*/1024, kWgmmaSwizzle128B);
      const uint64_t desc_x_lo =
          make_wgmma_desc(sx_lo + k0 * 64, /*lbo=*/128, /*sbo=*/1024, kWgmmaSwizzle128B);
      // sB[0] (n=0..63) and sB[1] (n=64..127) are contiguous 8192 B strips -> LBO = 8192 B.
      const uint64_t desc_b =
          make_wgmma_desc(sB[0] + k0 * 64, /*lbo=*/8192, /*sbo=*/1024, kWgmmaSwizzle128B);

      wgmma_m64n128k16_ss_bf16<1, 1>(acc, desc_x_hi, desc_b);
      wgmma_m64n128k16_ss_bf16<1, 1>(acc, desc_x_lo, desc_b);
    }

    wgmma_commit_group();
    wgmma_wait_group<0>();
    wgmma_fence_acc(acc);

    if (k_base == 0) __syncthreads();
  }

  float* out_base = S_local + ((static_cast<int64_t>(b) * nchunks + ch) * nheads + h) * dDim * nDim;

  const int r0 = d_base + warp * 16 + (lane >> 2);
  const int r1 = r0 + 8;

#pragma unroll
  for (int atom_n = 0; atom_n < 16; ++atom_n) {
    const int c = n_base + atom_n * 8 + (lane & 3) * 2;
    if (c >= nDim) continue;
    if (r0 < dDim) {
      *reinterpret_cast<float2*>(&out_base[static_cast<int64_t>(r0) * nDim + c]) =
          make_float2(acc[atom_n * 4 + 0], acc[atom_n * 4 + 1]);
    }
    if (r1 < dDim) {
      *reinterpret_cast<float2*>(&out_base[static_cast<int64_t>(r1) * nDim + c]) =
          make_float2(acc[atom_n * 4 + 2], acc[atom_n * 4 + 3]);
    }
  }
}

// XOR-swizzled FP32 state layout [64, 128] (0 bank conflicts on float2/float4 accesses).
__device__ __forceinline__ int swizzle_s_fp32(int row, int col) {
  return row * 128 + (col ^ ((row & 7) << 2));
}

inline CUresult make_tmap_4d_bf16(CUtensorMap* tmap, void* ptr, uint64_t d0, uint64_t d1,
                                  uint64_t d2, uint64_t d3, uint32_t box0, uint32_t box2,
                                  CUtensorMapL2promotion l2_promo) {
  uint64_t globalDim[4] = {d0, d1, d2, d3};
  uint64_t globalStrides[3] = {d0 * 2, d1 * d0 * 2, d2 * d1 * d0 * 2};
  uint32_t boxDim[4] = {box0, 1, box2, 1};
  uint32_t elemStrides[4] = {1, 1, 1, 1};
  return cuTensorMapEncodeTiled(tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, ptr, globalDim,
                                globalStrides, boxDim, elemStrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B, l2_promo,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

inline CUresult make_tmap_3d_cb(CUtensorMap* tmap, void* ptr, uint64_t bcg) {
  uint64_t globalDim[3] = {128, 128, bcg};
  uint64_t globalStrides[2] = {128 * 4, 128 * 128 * 4};
  uint32_t boxDim[3] = {32, 64, 1};
  uint32_t elemStrides[3] = {1, 1, 1};
  return cuTensorMapEncodeTiled(tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, ptr, globalDim,
                                globalStrides, boxDim, elemStrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// Bitwise-exact 4-warp prefix sum: lane 3 stores ((w0+w1)+w2)+w3 == dA[127] so no extra barrier
// is needed to broadcast dA_end.
__device__ __forceinline__ void warp0_prefix_sum_4(float* s_warp_cs, int lane) {
  const float w_orig = (lane < 4) ? s_warp_cs[lane] : 0.0f;
  float ps = warp_prefix_sum(w_orig);
  const float ps2 = __shfl_sync(0xffffffffu, ps, 2);
  if (lane == 3) ps = ps2 + w_orig;
  if (lane < 4) s_warp_cs[lane] = ps;
}

template <bool kVarlen = false>
__global__ void __launch_bounds__(128, 3) super_chunk_state_kernel(
    const __grid_constant__ CUtensorMap tmap_x,  // [batch, seq_len, nheads, dDim] box 64x64
    const __grid_constant__ CUtensorMap tmap_B,  // [batch, seq_len, ngroups, nDim] box 64x64
    const void* __restrict__ dt,                 // [batch, seq_len, nheads]
    bool dt_is_bf16,
    const float* __restrict__ A,       // [nheads]
    const void* __restrict__ dt_bias,  // [nheads] or nullptr
    bool dt_bias_is_bf16, bool dt_softplus, float dt_min, float dt_max,
    float* __restrict__ dt_proc,  // [batch, nheads, nchunks, 128]
    float* __restrict__ dA_cs,    // [batch, nheads, nchunks, 128]
    int seq_len, int nchunks, int ngroups, int dDim, int ndTiles, int nDim, int nnTiles,
    float* __restrict__ S_sc,                      // [batch, num_sc, nheads, dDim, nDim]
    float* __restrict__ dA_sc_end,                 // [batch, nheads, num_sc]
    const int32_t* __restrict__ seq_idx = nullptr  // [seq_len] (used iff kVarlen)
) {
  // Zero static SMEM so `smem_raw` starts at address 0x0 (guaranteed 1024B-aligned for
  // SWIZZLE_128B WGMMA descriptors with base_offset == 0).
  // Layout (66,560 B total; 3 CTAs/SM = 199,680 B <= 232,448 B Hopper max SMEM):
  //   [ 0 KB,  8 KB): sx_hi[64 * 64]       (SWIZZLE_128B)
  //   [ 8 KB, 16 KB): sx_lo[64 * 64]       (SWIZZLE_128B)
  //   [16 KB, 48 KB): sB[2][2][64 * 64]    (2-stage TMA, SWIZZLE_128B, LBO = 8192 B)
  //   [48 KB, 64 KB): sx_raw[2][64 * 64]   (2-stage TMA, SWIZZLE_128B)
  //   [64 KB, 65 KB): sw[128], s_warp_cs[4], bar_step[2], varlen seg scratch (48 B)
  // Epilogue reuses [0 KB, 32 KB) as XOR-swizzled sS_fp32[64 * 128] -> coalesced STG.128.
  extern __shared__ char smem_raw[];
  __nv_bfloat16* sx_hi = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
  __nv_bfloat16* sx_lo = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
  __nv_bfloat16* sB_base = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
  __nv_bfloat16* sx_raw_base = reinterpret_cast<__nv_bfloat16*>(smem_raw + 49152);
  float* sw = reinterpret_cast<float*>(smem_raw + 65536);
  float* s_warp_cs = sw + kChunkSize;
  uint64_t* bar_step0 = reinterpret_cast<uint64_t*>(smem_raw + 65536 + 544);
  uint64_t* bar_step1 = bar_step0 + 1;
  int* s_warp_first_key = reinterpret_cast<int*>(smem_raw + 65536 + 560);
  int* s_warp_last_key = s_warp_first_key + 4;
  float* s_warp_carry = reinterpret_cast<float*>(s_warp_last_key + 4);

  const int tiles_per_head = ndTiles * nnTiles;
  // Head-inner grid (blockIdx.x = h * tiles_per_head + tile_id, blockIdx.y = sc) keeps all heads
  // on the same super-chunk active concurrently for maximal B L2 cache reuse.
  const int nheads = gridDim.x / tiles_per_head, num_sc = gridDim.y;
  const int h = blockIdx.x / tiles_per_head, tile_id = blockIdx.x % tiles_per_head, sc = blockIdx.y,
            b = blockIdx.z;
  const int d_tile = tile_id / nnTiles, n_tile = tile_id % nnTiles;
  const int d_base = d_tile * 64, n_base = n_tile * 128;
  const int g = h / (nheads / ngroups);

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int row_inside = tid >> 3;
  const int col = (tid & 7) * 8;

  int ch_start, ch_end;
  super_chunk_range(sc, nchunks, num_sc, ch_start, ch_end);
  const int total_steps = (ch_end - ch_start) * 2;
  if (total_steps <= 0) return;

  const int64_t dt_batch_offset = static_cast<int64_t>(b) * seq_len * nheads;
  const float A_h = A[h];
  const float dt_bias_h =
      (dt_bias != nullptr) ? load_dt_as_float(dt_bias, h, dt_bias_is_bf16) : 0.0f;

  auto load_raw_dt = [&](int ch_c) -> float {
    const int t = ch_c * kChunkSize + tid;
    return (t < seq_len)
               ? load_dt_as_float(dt, dt_batch_offset + static_cast<int64_t>(t) * nheads + h,
                                  dt_is_bf16)
               : 0.0f;
  };

  // Issue first chunk's strided dt load before mbarrier_init so it hides behind init + TMA.
  float pref_dt = load_raw_dt(ch_start);

  if (tid == 0) {
    mbarrier_init(bar_step0, 1);
    mbarrier_init(bar_step1, 1);
    fence_mbarrier_init();
  }
  __syncthreads();

  uint32_t ph0 = 0, ph1 = 0;

  auto issue_step_tma = [&](int stage, int step_idx) {
    if (tid == 0) {
      const int ch = ch_start + (step_idx >> 1);
      const int k_base = (step_idx & 1) * 64;
      __nv_bfloat16* sB0 = sB_base + stage * (2 * 64 * 64);
      __nv_bfloat16* sB1 = sB0 + 64 * 64;
      __nv_bfloat16* sx_raw = sx_raw_base + stage * (64 * 64);
      uint64_t* bar = (stage == 0) ? bar_step0 : bar_step1;
      mbarrier_arrive_expect_tx(bar, 24576);
      tma_load_4d(sB0, &tmap_B, bar, n_base, g, ch * kChunkSize + k_base, b);
      tma_load_4d(sB1, &tmap_B, bar, n_base + 64, g, ch * kChunkSize + k_base, b);
      tma_load_4d(sx_raw, &tmap_x, bar, d_base, h, ch * kChunkSize + k_base, b);
    }
  };

  auto compute_cumsum = [&](int ch_c, float raw_dt) -> float {
    const int64_t delta_idx =
        ((static_cast<int64_t>(b) * nheads + h) * nchunks + ch_c) * kChunkSize;
    const int t = ch_c * kChunkSize + tid;
    float dt_val = 0.0f;
    float dA = 0.0f;
    if (t < seq_len) {
      dt_val = raw_dt;
      if (dt_bias != nullptr) dt_val += dt_bias_h;
      if (dt_softplus) dt_val = fmaxf(dt_val, 0.0f) + log1pf(exp2f(-fabsf(dt_val) * kLog2E));
      dt_val = fminf(fmaxf(dt_val, dt_min), dt_max);
      dA = fmaxf(dt_val * A_h, -110.0f);
    }

    if constexpr (kVarlen) {
      const int my_seq = seq_idx[(t < seq_len) ? t : (seq_len - 1)];
      dA = warp_segmented_prefix_sum(dA, my_seq);
      if (lane == 0) s_warp_first_key[warp] = my_seq;
      if (lane == kWarpSize - 1) {
        s_warp_cs[warp] = dA;
        s_warp_last_key[warp] = my_seq;
      }
      __syncthreads();

      if (tid == 0) {
        compute_4warp_seg_carries(s_warp_cs, s_warp_first_key, s_warp_last_key, s_warp_carry);
      }
      __syncthreads();

      if (warp > 0 && my_seq == s_warp_first_key[warp]) {
        dA += s_warp_carry[warp];
      }
      if (d_tile == 0 && n_tile == 0) {
        dt_proc[delta_idx + tid] = dt_val;
        dA_cs[delta_idx + tid] = dA;
      }
      const float dA_end =
          s_warp_cs[3] + ((s_warp_first_key[3] == s_warp_last_key[3]) ? s_warp_carry[3] : 0.0f);
      const int seq_last = s_warp_last_key[3];
      sw[tid] = (my_seq == seq_last) ? (exp2_fast(dA_end - dA) * dt_val) : 0.0f;
      return dA_end;
    } else {
      dA = warp_prefix_sum(dA);
      if (lane == kWarpSize - 1) s_warp_cs[warp] = dA;
      __syncthreads();

      if (warp == 0) warp0_prefix_sum_4(s_warp_cs, lane);
      __syncthreads();

      if (warp > 0) dA += s_warp_cs[warp - 1];
      if (d_tile == 0 && n_tile == 0) {
        dt_proc[delta_idx + tid] = dt_val;
        dA_cs[delta_idx + tid] = dA;
      }

      const float dA_end = s_warp_cs[3];
      sw[tid] = exp2_fast(dA_end - dA) * dt_val;
      return dA_end;
    }
  };

  // Prologue: prefetch first half-chunk (B + X) via TMA while computing ch_start cumsum + sw.
  issue_step_tma(0, 0);

  float acc[64] = {};
  float pending_chunk_dA = compute_cumsum(ch_start, pref_dt);
  float dA_sc = pending_chunk_dA;
  int cur_seq_first = kVarlen ? s_warp_first_key[0] : 0;
  int cur_seq_last = kVarlen ? s_warp_last_key[3] : 0;
  bool pending_reset = false;
  __syncthreads();  // publish sw[0..127] for ch_start
  if (ch_start + 1 < ch_end) {
    pref_dt = load_raw_dt(ch_start + 1);
  }

  for (int step = 0; step < total_steps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const int ch = ch_start + (step >> 1);
    const int k_base = (step & 1) * 64;

    if (step + 1 < total_steps) {
      issue_step_tma(nxt, step + 1);
    }

    if (k_base == 0 && ch > ch_start) {
      if (kVarlen && pending_reset) {
#pragma unroll
        for (int i = 0; i < 64; ++i) acc[i] = 0.0f;
        dA_sc = pending_chunk_dA;
      } else {
        const float decay = exp2_fast(pending_chunk_dA);
#pragma unroll
        for (int i = 0; i < 64; ++i) acc[i] *= decay;
        dA_sc += pending_chunk_dA;
      }
      if (ch + 1 < ch_end) {
        // Prefetch ch+1's strided dt early so its load latency hides behind chunk ch.
        pref_dt = load_raw_dt(ch + 1);
      }
    }

    if (cur == 0) {
      mbarrier_wait(bar_step0, ph0);
    } else {
      mbarrier_wait(bar_step1, ph1);
    }

    __nv_bfloat16* sB_cur = sB_base + cur * (2 * 64 * 64);
    const __nv_bfloat16* sx_raw_cur = sx_raw_base + cur * (64 * 64);
    const bool chunk_has_boundary = kVarlen && (cur_seq_first != cur_seq_last);
#pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 16) {
      const int row = r0 + row_inside;
      const int swiz = swizzle_64_offset(row, col);

      if constexpr (kVarlen) {
        if (chunk_has_boundary) {
          const int t = ch * kChunkSize + k_base + row;
          const int row_seq = seq_idx[(t < seq_len) ? t : (seq_len - 1)];
          if (row_seq != cur_seq_last) {
            *reinterpret_cast<uint4*>(sx_hi + swiz) = uint4{};
            *reinterpret_cast<uint4*>(sx_lo + swiz) = uint4{};
            *reinterpret_cast<uint4*>(sB_cur + swiz) = uint4{};
            *reinterpret_cast<uint4*>(sB_cur + 64 * 64 + swiz) = uint4{};
            continue;
          }
        }
      }

      const uint4 loaded = *reinterpret_cast<const uint4*>(sx_raw_cur + swiz);
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&loaded);
      const float w = sw[k_base + row];

      uint4 hi_vec, lo_vec;
      __nv_bfloat162* hi2 = reinterpret_cast<__nv_bfloat162*>(&hi_vec);
      __nv_bfloat162* lo2 = reinterpret_cast<__nv_bfloat162*>(&lo_vec);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 xf = __bfloat1622float2(x2[i]);
        const float v0 = xf.x * w;
        const float v1 = xf.y * w;

        const __nv_bfloat162 hi = __floats2bfloat162_rn(v0, v1);
        const float2 hi_f = __bfloat1622float2(hi);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v0 - hi_f.x, v1 - hi_f.y);
        hi2[i] = hi;
        lo2[i] = lo;
      }
      *reinterpret_cast<uint4*>(sx_hi + swiz) = hi_vec;
      *reinterpret_cast<uint4*>(sx_lo + swiz) = lo_vec;
    }

    fence_proxy_async_shared_cta();
    __syncthreads();

    wgmma_fence_acc(acc);
    wgmma_fence();

#pragma unroll
    for (int k0 = 0; k0 < 64; k0 += 16) {
      const uint64_t desc_x_hi =
          make_wgmma_desc(sx_hi + k0 * 64, /*lbo=*/128, /*sbo=*/1024, kWgmmaSwizzle128B);
      const uint64_t desc_x_lo =
          make_wgmma_desc(sx_lo + k0 * 64, /*lbo=*/128, /*sbo=*/1024, kWgmmaSwizzle128B);
      const uint64_t desc_b =
          make_wgmma_desc(sB_cur + k0 * 64, /*lbo=*/8192, /*sbo=*/1024, kWgmmaSwizzle128B);

      wgmma_m64n128k16_ss_bf16<1, 1>(acc, desc_x_hi, desc_b);
      wgmma_m64n128k16_ss_bf16<1, 1>(acc, desc_x_lo, desc_b);
    }

    wgmma_commit_group();

    // On k_base == 64, sw[0..127] was already consumed before the barrier above: overlap ch+1's
    // entire cumsum + sw expf with these 8 m64n128k16 WGMMAs!
    if (k_base == 64 && ch + 1 < ch_end) {
      pending_chunk_dA = compute_cumsum(ch + 1, pref_dt);
      if constexpr (kVarlen) {
        const int next_seq_first = s_warp_first_key[0];
        const int next_seq_last = s_warp_last_key[3];
        pending_reset = (next_seq_first != cur_seq_last) || (next_seq_first != next_seq_last);
        cur_seq_first = next_seq_first;
        cur_seq_last = next_seq_last;
      }
    }

    wgmma_wait_group<0>();
    wgmma_fence_acc(acc);

    if (step + 1 < total_steps) __syncthreads();
  }

  // Coalesced STG.128 Epilogue: stage acc[64] -> XOR-swizzled sS_fp32[64, 128] in smem_raw[0..32KB)
  // so 128 threads emit full 128-byte coalesced float4 cache-line writes to S_sc.
  __syncthreads();
  float* sS_out = reinterpret_cast<float*>(smem_raw);
  const int r0_local = warp * 16 + (lane >> 2);
  const int r1_local = r0_local + 8;
#pragma unroll
  for (int atom_n = 0; atom_n < 16; ++atom_n) {
    const int c_local = atom_n * 8 + (lane & 3) * 2;
    *reinterpret_cast<float2*>(sS_out + swizzle_s_fp32(r0_local, c_local)) =
        make_float2(acc[atom_n * 4 + 0], acc[atom_n * 4 + 1]);
    *reinterpret_cast<float2*>(sS_out + swizzle_s_fp32(r1_local, c_local)) =
        make_float2(acc[atom_n * 4 + 2], acc[atom_n * 4 + 3]);
  }
  __syncthreads();

  float* out_base = S_sc + ((static_cast<int64_t>(b) * num_sc + sc) * nheads + h) * dDim * nDim;
  const int r_in = tid >> 5;        // 0..3
  const int col4 = (tid & 31) * 4;  // 0..124
  const int n_off = n_base + col4;
  if (n_off < nDim) {
#pragma unroll 4
    for (int i = 0; i < 16; ++i) {
      const int row = i * 4 + r_in;
      const int d_off = d_base + row;
      if (d_off < dDim) {
        const float4 v = *reinterpret_cast<const float4*>(sS_out + swizzle_s_fp32(row, col4));
        *reinterpret_cast<float4*>(&out_base[static_cast<int64_t>(d_off) * nDim + n_off]) = v;
      }
    }
  }

  if (d_tile == 0 && n_tile == 0 && tid == 0) {
    dA_sc_end[(static_cast<int64_t>(b) * nheads + h) * num_sc + sc] = dA_sc;
  }
}

inline cudaError_t launch_chunk_state(const __nv_bfloat16* x,  // [batch, seq_len, nheads, dDim]
                                      const __nv_bfloat16* B,  // [batch, seq_len, ngroups, nDim]
                                      const float* dt_proc,    // [batch, nheads, nchunks, 128]
                                      const float* dA_cs,      // [batch, nheads, nchunks, 128]
                                      int batch, int seq_len, int nchunks, int nheads, int ngroups,
                                      int dDim, int nDim,
                                      float* S_local,  // [batch, nchunks, nheads, dDim, nDim]
                                      cudaStream_t stream) {
  const bool valid =
      (dDim % 8 == 0) && (nDim % 8 == 0) && (reinterpret_cast<uintptr_t>(x) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(B) % 16 == 0) && (reinterpret_cast<uintptr_t>(S_local) % 8 == 0);
  if (!valid) {
    return cudaErrorInvalidValue;
  }
  const int ndTiles = (dDim + 63) / 64;
  const int nnTiles = (nDim + 127) / 128;
  dim3 grid(nchunks, nheads * ndTiles * nnTiles, batch);
  dim3 block(128);

  chunk_state_tc_kernel<false><<<grid, block, 0, stream>>>(
      x, B, nullptr, false, nullptr, nullptr, false, false, 0.0f, 0.0f, const_cast<float*>(dt_proc),
      const_cast<float*>(dA_cs), seq_len, ngroups, dDim, ndTiles, nDim, nnTiles, S_local);
  return cudaGetLastError();
}

inline cudaError_t launch_chunk_cumsum_state(
    const __nv_bfloat16* x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* B,  // [batch, seq_len, ngroups, nDim]
    const void* dt,          // [batch, seq_len, nheads]
    bool dt_is_bf16,
    const float* A,       // [nheads]
    const void* dt_bias,  // [nheads] or nullptr
    bool dt_bias_is_bf16, bool dt_softplus, float dt_min, float dt_max, int batch, int seq_len,
    int nchunks, int nheads, int ngroups, int dDim, int nDim,
    float* dt_proc,  // [batch, nheads, nchunks, 128]
    float* dA_cs,    // [batch, nheads, nchunks, 128]
    float* S_local,  // [batch, nchunks, nheads, dDim, nDim]
    cudaStream_t stream, const int32_t* seq_idx = nullptr) {
  const bool valid =
      (dDim % 8 == 0) && (nDim % 8 == 0) && (reinterpret_cast<uintptr_t>(x) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(B) % 16 == 0) && (reinterpret_cast<uintptr_t>(S_local) % 8 == 0);
  if (!valid) {
    return cudaErrorInvalidValue;
  }
  const int ndTiles = (dDim + 63) / 64;
  const int nnTiles = (nDim + 127) / 128;
  dim3 grid(nchunks, nheads * ndTiles * nnTiles, batch);
  dim3 block(128);

  if (seq_idx != nullptr) {
    chunk_state_tc_kernel<true, true><<<grid, block, 0, stream>>>(
        x, B, dt, dt_is_bf16, A, dt_bias, dt_bias_is_bf16, dt_softplus, dt_min, dt_max, dt_proc,
        dA_cs, seq_len, ngroups, dDim, ndTiles, nDim, nnTiles, S_local, seq_idx);
  } else {
    chunk_state_tc_kernel<true, false><<<grid, block, 0, stream>>>(
        x, B, dt, dt_is_bf16, A, dt_bias, dt_bias_is_bf16, dt_softplus, dt_min, dt_max, dt_proc,
        dA_cs, seq_len, ngroups, dDim, ndTiles, nDim, nnTiles, S_local, nullptr);
  }
  return cudaGetLastError();
}

inline cudaError_t launch_super_chunk_state(
    const __nv_bfloat16* x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* B,  // [batch, seq_len, ngroups, nDim]
    const void* dt,          // [batch, seq_len, nheads]
    bool dt_is_bf16,
    const float* A,       // [nheads]
    const void* dt_bias,  // [nheads] or nullptr
    bool dt_bias_is_bf16, bool dt_softplus, float dt_min, float dt_max, int batch, int seq_len,
    int nchunks, int num_sc, int nheads, int ngroups, int dDim, int nDim,
    float* dt_proc,    // [batch, nheads, nchunks, 128]
    float* dA_cs,      // [batch, nheads, nchunks, 128]
    float* S_sc,       // [batch, num_sc, nheads, dDim, nDim]
    float* dA_sc_end,  // [batch, nheads, num_sc]
    cudaStream_t stream, const int32_t* seq_idx = nullptr) {
  const bool valid = (num_sc >= 1) && (num_sc <= nchunks) && (dDim % 8 == 0) && (nDim % 8 == 0) &&
                     (reinterpret_cast<uintptr_t>(x) % 16 == 0) &&
                     (reinterpret_cast<uintptr_t>(B) % 16 == 0) &&
                     (reinterpret_cast<uintptr_t>(S_sc) % 16 == 0);
  if (!valid) {
    return cudaErrorInvalidValue;
  }

  CUtensorMap tmap_x, tmap_B;
  if (make_tmap_4d_bf16(&tmap_x, const_cast<__nv_bfloat16*>(x), dDim, nheads, seq_len, batch, 64,
                        64, CU_TENSOR_MAP_L2_PROMOTION_NONE) != CUDA_SUCCESS) {
    return cudaErrorInvalidValue;
  }
  if (make_tmap_4d_bf16(&tmap_B, const_cast<__nv_bfloat16*>(B), nDim, ngroups, seq_len, batch, 64,
                        64, CU_TENSOR_MAP_L2_PROMOTION_L2_256B) != CUDA_SUCCESS) {
    return cudaErrorInvalidValue;
  }

  const int ndTiles = (dDim + 63) / 64;
  const int nnTiles = (nDim + 127) / 128;
  dim3 grid(nheads * ndTiles * nnTiles, num_sc, batch);
  dim3 block(128);

  constexpr int kSmemBytes = 66560;  // 65 KB (sx_hi/lo + 2-stage TMA sB/sx_raw + sw/s_warp_cs/bars)
  if (seq_idx != nullptr) {
    cudaError_t attr_err = ensure_dynamic_smem<super_chunk_state_kernel<true>>(kSmemBytes);
    if (attr_err != cudaSuccess) return attr_err;
    super_chunk_state_kernel<true><<<grid, block, kSmemBytes, stream>>>(
        tmap_x, tmap_B, dt, dt_is_bf16, A, dt_bias, dt_bias_is_bf16, dt_softplus, dt_min, dt_max,
        dt_proc, dA_cs, seq_len, nchunks, ngroups, dDim, ndTiles, nDim, nnTiles, S_sc, dA_sc_end,
        seq_idx);
  } else {
    cudaError_t attr_err = ensure_dynamic_smem<super_chunk_state_kernel<false>>(kSmemBytes);
    if (attr_err != cudaSuccess) return attr_err;
    super_chunk_state_kernel<false><<<grid, block, kSmemBytes, stream>>>(
        tmap_x, tmap_B, dt, dt_is_bf16, A, dt_bias, dt_bias_is_bf16, dt_softplus, dt_min, dt_max,
        dt_proc, dA_cs, seq_len, nchunks, ngroups, dDim, ndTiles, nDim, nnTiles, S_sc, dA_sc_end,
        nullptr);
  }
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 2 (K2): pass_state
// ---------------------------------------------------------------------------

template <typename StateT>
__global__ void pass_state_kernel(
    const float* S_local,                   // [batch, nchunks, nheads, dDim, nDim]
    const float* __restrict__ dA_cs,        // [batch, nheads, nchunks, dA_stride]
    const StateT* __restrict__ init_state,  // [batch, nheads, dDim, nDim] or nullptr
    int nchunks, int dA_stride, int dDim, int nDim,
    float* S_in,                      // [batch, nchunks, nheads, dDim, nDim] (may alias S_local)
    StateT* __restrict__ final_state  // [batch, nheads, dDim, nDim] or nullptr
) {
  constexpr int kMaxCachedChunks = 256;
  __shared__ float s_decay[kMaxCachedChunks];

  const int nheads = gridDim.y;
  const int b = blockIdx.z, h = blockIdx.y;

  const int64_t da_head_base = (static_cast<int64_t>(b) * nheads + h) * nchunks;
  const int cached_chunks = (nchunks < kMaxCachedChunks) ? nchunks : kMaxCachedChunks;
  for (int c = threadIdx.x; c < cached_chunks; c += blockDim.x) {
    const int64_t da_idx = (da_head_base + c) * dA_stride + (dA_stride - 1);
    s_decay[c] = exp2_fast(dA_cs[da_idx]);
  }
  __syncthreads();

  const int state_elems = dDim * nDim;
  const int local_e_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_e_idx >= state_elems) return;

  const int64_t e_idx = (static_cast<int64_t>(b) * nheads + h) * state_elems + local_e_idx;
  float running = (init_state != nullptr) ? load_state_as_float(init_state, e_idx) : 0.0f;

  const int64_t chunk_stride = static_cast<int64_t>(nheads) * state_elems;
  int64_t s_idx = (static_cast<int64_t>(b) * nchunks * nheads + h) * state_elems + local_e_idx;

  // Software-pipeline 1 chunk ahead (peeling the last chunk removes the inner branch).
  float cur_local = S_local[s_idx];

  for (int ch = 0; ch < nchunks - 1; ++ch) {
    const float next_local = S_local[s_idx + chunk_stride];
    S_in[s_idx] = running;

    const float decay = (ch < kMaxCachedChunks)
                            ? s_decay[ch]
                            : exp2_fast(dA_cs[(da_head_base + ch) * dA_stride + (dA_stride - 1)]);
    running = decay * running + cur_local;

    cur_local = next_local;
    s_idx += chunk_stride;
  }
  {
    const int last_ch = nchunks - 1;
    S_in[s_idx] = running;
    if (final_state != nullptr) {
      const float decay =
          (last_ch < kMaxCachedChunks)
              ? s_decay[last_ch]
              : exp2_fast(dA_cs[(da_head_base + last_ch) * dA_stride + (dA_stride - 1)]);
      running = decay * running + cur_local;
      store_float_as_state(final_state, e_idx, running);
    }
  }
}

template <typename StateT>
__global__ void pass_state_vec4_kernel(
    const float* S_local,                   // [batch, nchunks, nheads, dDim, nDim]
    const float* __restrict__ dA_cs,        // [batch, nheads, nchunks, dA_stride]
    const StateT* __restrict__ init_state,  // [batch, nheads, dDim, nDim] or nullptr
    int nchunks, int dA_stride, int dDim, int nDim,
    float* S_in,                      // [batch, nchunks, nheads, dDim, nDim] (may alias S_local)
    StateT* __restrict__ final_state  // [batch, nheads, dDim, nDim] or nullptr
) {
  constexpr int kMaxCachedChunks = 256;
  __shared__ float s_decay[kMaxCachedChunks];

  const int nheads = gridDim.y;
  const int b = blockIdx.z, h = blockIdx.y;

  const int64_t da_head_base = (static_cast<int64_t>(b) * nheads + h) * nchunks;
  const int cached_chunks = (nchunks < kMaxCachedChunks) ? nchunks : kMaxCachedChunks;
  for (int c = threadIdx.x; c < cached_chunks; c += blockDim.x) {
    const int64_t da_idx = (da_head_base + c) * dA_stride + (dA_stride - 1);
    s_decay[c] = exp2_fast(dA_cs[da_idx]);
  }
  __syncthreads();

  const int vec_elems = (dDim * nDim) / 4;
  const int local_elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_elem_idx >= vec_elems) return;

  const int64_t elem_idx = (static_cast<int64_t>(b) * nheads + h) * vec_elems + local_elem_idx;
  float4 running =
      (init_state != nullptr) ? load_state_vec4_as_float4(init_state, elem_idx) : float4{};

  const int64_t chunk_stride = static_cast<int64_t>(nheads) * vec_elems;
  int64_t s_idx = (static_cast<int64_t>(b) * nchunks * nheads + h) * vec_elems + local_elem_idx;

  // Software-pipeline 1 chunk ahead so LDG(ch+1) overlaps with STG(ch) even when S_in == S_local.
  float4 cur_local = reinterpret_cast<const float4*>(S_local)[s_idx];

  for (int ch = 0; ch < nchunks; ++ch) {
    float4 next_local;
    if (ch + 1 < nchunks) {
      next_local = reinterpret_cast<const float4*>(S_local)[s_idx + chunk_stride];
    }
    reinterpret_cast<float4*>(S_in)[s_idx] = running;

    const float decay = (ch < kMaxCachedChunks)
                            ? s_decay[ch]
                            : exp2_fast(dA_cs[(da_head_base + ch) * dA_stride + (dA_stride - 1)]);
    running.x = decay * running.x + cur_local.x;
    running.y = decay * running.y + cur_local.y;
    running.z = decay * running.z + cur_local.z;
    running.w = decay * running.w + cur_local.w;

    cur_local = next_local;
    s_idx += chunk_stride;
  }

  if (final_state != nullptr) {
    store_float4_as_state_vec4(final_state, elem_idx, running);
  }
}

template <typename StateT>
inline cudaError_t launch_pass_state_typed(
    const float* S_local,      // [batch, nchunks, nheads, dDim, nDim]
    const float* dA_cs,        // [batch, nheads, nchunks, dA_stride]
    const StateT* init_state,  // [batch, nheads, dDim, nDim] or nullptr
    int batch, int nchunks, int nheads, int dDim, int nDim,
    float* S_in,          // [batch, nchunks, nheads, dDim, nDim]
    StateT* final_state,  // [batch, nheads, dDim, nDim] or nullptr
    cudaStream_t stream, int dA_stride) {
  // Use float4 vectorization only when total vec4 warps >= 1024 (~2 warps per H100 warp
  // scheduler across 132 SMs, i.e. total_vec4 >= 32768). Below this threshold, scalar
  // 1-float/thread (still 128B-coalesced) maintains 4x higher warp occupancy to hide L2 latency.
  constexpr size_t kStateVecAlign = 4 * sizeof(StateT);
  const int64_t total_vec4 = static_cast<int64_t>(batch) * nheads * ((dDim * nDim) / 4);
  const bool use_vec4 =
      (total_vec4 >= 32768) && ((dDim * nDim) % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(S_local) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(S_in) % 16 == 0) &&
      (final_state == nullptr || reinterpret_cast<uintptr_t>(final_state) % kStateVecAlign == 0) &&
      (init_state == nullptr || reinterpret_cast<uintptr_t>(init_state) % kStateVecAlign == 0);
  if (!use_vec4) {
    dim3 grid((dDim * nDim + 255) / 256, nheads, batch);
    dim3 block(256);

    pass_state_kernel<StateT><<<grid, block, 0, stream>>>(S_local, dA_cs, init_state, nchunks,
                                                          dA_stride, dDim, nDim, S_in, final_state);
  } else {
    const int vec_elems = (dDim * nDim) / 4;
    dim3 grid((vec_elems + 63) / 64, nheads, batch);
    dim3 block(64);

    pass_state_vec4_kernel<StateT><<<grid, block, 0, stream>>>(
        S_local, dA_cs, init_state, nchunks, dA_stride, dDim, nDim, S_in, final_state);
  }
  return cudaGetLastError();
}

inline cudaError_t launch_pass_state(
    const float* S_local,    // [batch, nchunks, nheads, dDim, nDim]
    const float* dA_cs,      // [batch, nheads, nchunks, dA_stride]
    const void* init_state,  // [batch, nheads, dDim, nDim] or nullptr
    int batch, int nchunks, int nheads, int dDim, int nDim,
    float* S_in,        // [batch, nchunks, nheads, dDim, nDim]
    void* final_state,  // [batch, nheads, dDim, nDim] or nullptr
    cudaStream_t stream, int dA_stride = kChunkSize, StateDtype state_dtype = StateDtype::kFP32) {
  switch (state_dtype) {
    case StateDtype::kFP32:
      return launch_pass_state_typed<float>(S_local, dA_cs, static_cast<const float*>(init_state),
                                            batch, nchunks, nheads, dDim, nDim, S_in,
                                            static_cast<float*>(final_state), stream, dA_stride);
    case StateDtype::kBF16:
      return launch_pass_state_typed<__nv_bfloat16>(
          S_local, dA_cs, static_cast<const __nv_bfloat16*>(init_state), batch, nchunks, nheads,
          dDim, nDim, S_in, static_cast<__nv_bfloat16*>(final_state), stream, dA_stride);
    case StateDtype::kFP16:
      return launch_pass_state_typed<__half>(S_local, dA_cs, static_cast<const __half*>(init_state),
                                             batch, nchunks, nheads, dDim, nDim, S_in,
                                             static_cast<__half*>(final_state), stream, dA_stride);
    default:
      return cudaErrorInvalidValue;
  }
}

template <typename StateT>
__global__ void pass_state_varlen_kernel(
    const float* S_local,                   // [1, num_units, nheads, dDim, nDim]
    const float* __restrict__ dA_cs,        // [1, nheads, num_units, dA_stride]
    const StateT* __restrict__ init_state,  // [num_seqs, nheads, dDim, nDim] or nullptr
    const int32_t* __restrict__ seq_idx,    // [seq_len]
    int seq_len, int nchunks, int num_units, int num_seqs, int dA_stride, int dDim, int nDim,
    float* S_in,                      // [1, num_units, nheads, dDim, nDim] (may alias S_local)
    StateT* __restrict__ final_state  // [num_seqs, nheads, dDim, nDim] or nullptr
) {
  constexpr int kMaxCachedUnits = 256;
  __shared__ float s_decay[kMaxCachedUnits];
  __shared__ int32_t s_first_arr[kMaxCachedUnits];
  __shared__ int32_t s_last_arr[kMaxCachedUnits];
  __shared__ uint8_t s_ends_arr[kMaxCachedUnits];

  const int nheads = gridDim.y;
  const int h = blockIdx.y;

  const int64_t da_head_base = static_cast<int64_t>(h) * num_units;
  const int cached_units = (num_units < kMaxCachedUnits) ? num_units : kMaxCachedUnits;
  for (int u = threadIdx.x; u < cached_units; u += blockDim.x) {
    const int64_t da_idx = (da_head_base + u) * dA_stride + (dA_stride - 1);
    s_decay[u] = exp2_fast(dA_cs[da_idx]);
    int ch_s, ch_e;
    super_chunk_range(u, nchunks, num_units, ch_s, ch_e);
    const int t_first = ch_s * kChunkSize;
    const int t_last_raw = ch_e * kChunkSize;
    const int t_last = ((t_last_raw < seq_len) ? t_last_raw : seq_len) - 1;
    const int32_t sf = seq_idx[t_first];
    const int32_t sl = seq_idx[t_last];
    s_first_arr[u] = sf;
    s_last_arr[u] = sl;
    s_ends_arr[u] = (t_last + 1 >= seq_len || seq_idx[t_last + 1] != sl) ? 1 : 0;
  }
  __syncthreads();

  const int state_elems = dDim * nDim;
  const int local_e_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_e_idx >= state_elems) return;

  const int64_t seq_stride = static_cast<int64_t>(nheads) * state_elems;
  const int64_t head_elem_off = static_cast<int64_t>(h) * state_elems + local_e_idx;

  const int64_t unit_stride = static_cast<int64_t>(nheads) * state_elems;
  int64_t s_idx = head_elem_off;

  float running = 0.0f;
  int32_t prev_s_last = -1;
  float cur_local = S_local[s_idx];

  for (int u = 0; u < num_units; ++u) {
    float next_local = 0.0f;
    if (u + 1 < num_units) {
      next_local = S_local[s_idx + unit_stride];
    }

    float decay;
    int32_t sf, sl;
    uint8_t ends_here;
    if (u < kMaxCachedUnits) {
      decay = s_decay[u];
      sf = s_first_arr[u];
      sl = s_last_arr[u];
      ends_here = s_ends_arr[u];
    } else {
      decay = exp2_fast(dA_cs[(da_head_base + u) * dA_stride + (dA_stride - 1)]);
      int ch_s, ch_e;
      super_chunk_range(u, nchunks, num_units, ch_s, ch_e);
      const int t_first = ch_s * kChunkSize;
      const int t_last_raw = ch_e * kChunkSize;
      const int t_last = ((t_last_raw < seq_len) ? t_last_raw : seq_len) - 1;
      sf = seq_idx[t_first];
      sl = seq_idx[t_last];
      ends_here = (t_last + 1 >= seq_len || seq_idx[t_last + 1] != sl) ? 1 : 0;
    }

    float s_in_u;
    if (u == 0 || sf != prev_s_last) {
      s_in_u = (init_state != nullptr && sf >= 0 && sf < num_seqs)
                   ? load_state_as_float(init_state,
                                         static_cast<int64_t>(sf) * seq_stride + head_elem_off)
                   : 0.0f;
    } else {
      s_in_u = running;
    }
    S_in[s_idx] = s_in_u;

    if (sl == sf) {
      running = decay * s_in_u + cur_local;
    } else {
      const float init_last =
          (init_state != nullptr && sl >= 0 && sl < num_seqs)
              ? load_state_as_float(init_state,
                                    static_cast<int64_t>(sl) * seq_stride + head_elem_off)
              : 0.0f;
      running = decay * init_last + cur_local;
    }

    if (final_state != nullptr && ends_here && sl >= 0 && sl < num_seqs) {
      store_float_as_state(final_state, static_cast<int64_t>(sl) * seq_stride + head_elem_off,
                           running);
    }

    prev_s_last = sl;
    cur_local = next_local;
    s_idx += unit_stride;
  }
}

template <typename StateT>
__global__ void pass_state_varlen_vec4_kernel(
    const float* S_local,                   // [1, num_units, nheads, dDim, nDim]
    const float* __restrict__ dA_cs,        // [1, nheads, num_units, dA_stride]
    const StateT* __restrict__ init_state,  // [num_seqs, nheads, dDim, nDim] or nullptr
    const int32_t* __restrict__ seq_idx,    // [seq_len]
    int seq_len, int nchunks, int num_units, int num_seqs, int dA_stride, int dDim, int nDim,
    float* S_in,                      // [1, num_units, nheads, dDim, nDim] (may alias S_local)
    StateT* __restrict__ final_state  // [num_seqs, nheads, dDim, nDim] or nullptr
) {
  constexpr int kMaxCachedUnits = 256;
  __shared__ float s_decay[kMaxCachedUnits];
  __shared__ int32_t s_first_arr[kMaxCachedUnits];
  __shared__ int32_t s_last_arr[kMaxCachedUnits];
  __shared__ uint8_t s_ends_arr[kMaxCachedUnits];

  const int nheads = gridDim.y;
  const int h = blockIdx.y;

  const int64_t da_head_base = static_cast<int64_t>(h) * num_units;
  const int cached_units = (num_units < kMaxCachedUnits) ? num_units : kMaxCachedUnits;
  for (int u = threadIdx.x; u < cached_units; u += blockDim.x) {
    const int64_t da_idx = (da_head_base + u) * dA_stride + (dA_stride - 1);
    s_decay[u] = exp2_fast(dA_cs[da_idx]);
    int ch_s, ch_e;
    super_chunk_range(u, nchunks, num_units, ch_s, ch_e);
    const int t_first = ch_s * kChunkSize;
    const int t_last_raw = ch_e * kChunkSize;
    const int t_last = ((t_last_raw < seq_len) ? t_last_raw : seq_len) - 1;
    const int32_t sf = seq_idx[t_first];
    const int32_t sl = seq_idx[t_last];
    s_first_arr[u] = sf;
    s_last_arr[u] = sl;
    s_ends_arr[u] = (t_last + 1 >= seq_len || seq_idx[t_last + 1] != sl) ? 1 : 0;
  }
  __syncthreads();

  const int vec_elems = (dDim * nDim) / 4;
  const int local_elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_elem_idx >= vec_elems) return;

  const int64_t seq_stride = static_cast<int64_t>(nheads) * vec_elems;
  const int64_t head_elem_off = static_cast<int64_t>(h) * vec_elems + local_elem_idx;

  const int64_t unit_stride = static_cast<int64_t>(nheads) * vec_elems;
  int64_t s_idx = head_elem_off;

  float4 running = float4{};
  int32_t prev_s_last = -1;
  float4 cur_local = reinterpret_cast<const float4*>(S_local)[s_idx];

  for (int u = 0; u < num_units; ++u) {
    float4 next_local;
    if (u + 1 < num_units) {
      next_local = reinterpret_cast<const float4*>(S_local)[s_idx + unit_stride];
    }

    float decay;
    int32_t sf, sl;
    uint8_t ends_here;
    if (u < kMaxCachedUnits) {
      decay = s_decay[u];
      sf = s_first_arr[u];
      sl = s_last_arr[u];
      ends_here = s_ends_arr[u];
    } else {
      decay = exp2_fast(dA_cs[(da_head_base + u) * dA_stride + (dA_stride - 1)]);
      int ch_s, ch_e;
      super_chunk_range(u, nchunks, num_units, ch_s, ch_e);
      const int t_first = ch_s * kChunkSize;
      const int t_last_raw = ch_e * kChunkSize;
      const int t_last = ((t_last_raw < seq_len) ? t_last_raw : seq_len) - 1;
      sf = seq_idx[t_first];
      sl = seq_idx[t_last];
      ends_here = (t_last + 1 >= seq_len || seq_idx[t_last + 1] != sl) ? 1 : 0;
    }

    float4 s_in_u;
    if (u == 0 || sf != prev_s_last) {
      s_in_u = (init_state != nullptr && sf >= 0 && sf < num_seqs)
                   ? load_state_vec4_as_float4(
                         init_state, static_cast<int64_t>(sf) * seq_stride + head_elem_off)
                   : float4{};
    } else {
      s_in_u = running;
    }
    reinterpret_cast<float4*>(S_in)[s_idx] = s_in_u;

    if (sl == sf) {
      running.x = decay * s_in_u.x + cur_local.x;
      running.y = decay * s_in_u.y + cur_local.y;
      running.z = decay * s_in_u.z + cur_local.z;
      running.w = decay * s_in_u.w + cur_local.w;
    } else {
      const float4 init_last =
          (init_state != nullptr && sl >= 0 && sl < num_seqs)
              ? load_state_vec4_as_float4(init_state,
                                          static_cast<int64_t>(sl) * seq_stride + head_elem_off)
              : float4{};
      running.x = decay * init_last.x + cur_local.x;
      running.y = decay * init_last.y + cur_local.y;
      running.z = decay * init_last.z + cur_local.z;
      running.w = decay * init_last.w + cur_local.w;
    }

    if (final_state != nullptr && ends_here && sl >= 0 && sl < num_seqs) {
      store_float4_as_state_vec4(final_state, static_cast<int64_t>(sl) * seq_stride + head_elem_off,
                                 running);
    }

    prev_s_last = sl;
    cur_local = next_local;
    s_idx += unit_stride;
  }
}

template <typename StateT>
inline cudaError_t launch_pass_state_varlen_typed(const float* S_local, const float* dA_cs,
                                                  const StateT* init_state, const int32_t* seq_idx,
                                                  int seq_len, int nchunks, int num_units,
                                                  int num_seqs, int nheads, int dDim, int nDim,
                                                  float* S_in, StateT* final_state,
                                                  cudaStream_t stream, int dA_stride) {
  constexpr size_t kStateVecAlign = 4 * sizeof(StateT);
  const int64_t total_vec4 = static_cast<int64_t>(nheads) * ((dDim * nDim) / 4);
  const bool use_vec4 =
      (total_vec4 >= 32768) && ((dDim * nDim) % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(S_local) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(S_in) % 16 == 0) &&
      (final_state == nullptr || reinterpret_cast<uintptr_t>(final_state) % kStateVecAlign == 0) &&
      (init_state == nullptr || reinterpret_cast<uintptr_t>(init_state) % kStateVecAlign == 0);
  if (!use_vec4) {
    dim3 grid((dDim * nDim + 255) / 256, nheads, 1);
    dim3 block(256);
    pass_state_varlen_kernel<StateT>
        <<<grid, block, 0, stream>>>(S_local, dA_cs, init_state, seq_idx, seq_len, nchunks,
                                     num_units, num_seqs, dA_stride, dDim, nDim, S_in, final_state);
  } else {
    const int vec_elems = (dDim * nDim) / 4;
    dim3 grid((vec_elems + 63) / 64, nheads, 1);
    dim3 block(64);
    pass_state_varlen_vec4_kernel<StateT>
        <<<grid, block, 0, stream>>>(S_local, dA_cs, init_state, seq_idx, seq_len, nchunks,
                                     num_units, num_seqs, dA_stride, dDim, nDim, S_in, final_state);
  }
  return cudaGetLastError();
}

inline cudaError_t launch_pass_state_varlen(const float* S_local, const float* dA_cs,
                                            const void* init_state, const int32_t* seq_idx,
                                            int seq_len, int nchunks, int num_units, int num_seqs,
                                            int nheads, int dDim, int nDim, float* S_in,
                                            void* final_state, cudaStream_t stream, int dA_stride,
                                            StateDtype state_dtype) {
  switch (state_dtype) {
    case StateDtype::kFP32:
      return launch_pass_state_varlen_typed<float>(
          S_local, dA_cs, static_cast<const float*>(init_state), seq_idx, seq_len, nchunks,
          num_units, num_seqs, nheads, dDim, nDim, S_in, static_cast<float*>(final_state), stream,
          dA_stride);
    case StateDtype::kBF16:
      return launch_pass_state_varlen_typed<__nv_bfloat16>(
          S_local, dA_cs, static_cast<const __nv_bfloat16*>(init_state), seq_idx, seq_len, nchunks,
          num_units, num_seqs, nheads, dDim, nDim, S_in, static_cast<__nv_bfloat16*>(final_state),
          stream, dA_stride);
    case StateDtype::kFP16:
      return launch_pass_state_varlen_typed<__half>(
          S_local, dA_cs, static_cast<const __half*>(init_state), seq_idx, seq_len, nchunks,
          num_units, num_seqs, nheads, dDim, nDim, S_in, static_cast<__half*>(final_state), stream,
          dA_stride);
    default:
      return cudaErrorInvalidValue;
  }
}

// Writes final_states for:
//   1. Empty (0-length) packed sequences (copies init_state[s] or 0) on both paths.
//   2. Non-empty sequences ending strictly mid-chunk (last_t < ch_last_t) on the 4-kernel path
//      (only_empty == false).
__global__ void varlen_boundary_final_state_kernel(
    const __nv_bfloat16* __restrict__ x,     // [1, seq_len, nheads, dDim] (used if !only_empty)
    const __nv_bfloat16* __restrict__ B,     // [1, seq_len, ngroups, nDim] (used if !only_empty)
    const float* __restrict__ dt_proc,       // [1, nheads, nchunks, 128] (used if !only_empty)
    const float* __restrict__ dA_cs,         // [1, nheads, nchunks, 128] (used if !only_empty)
    const float* __restrict__ S_in,          // [1, nchunks, nheads, dDim, nDim] or nullptr
    const void* __restrict__ init_state,     // [num_seqs, nheads, dDim, nDim] or nullptr
    const int32_t* __restrict__ seq_bounds,  // [num_seqs * 2]
    int seq_len, int nchunks, int ngroups, int dDim, int nDim, StateDtype state_dtype,
    bool only_empty,
    void* __restrict__ final_state  // [num_seqs, nheads, dDim, nDim]
) {
  __shared__ float sw_seg[kChunkSize];

  const int nheads = gridDim.y;
  const int s = blockIdx.x;
  const int h = blockIdx.y;
  const int state_elems = dDim * nDim;
  const int local_e = blockIdx.z * blockDim.x + threadIdx.x;

  const int seg_lo_seq = seq_bounds[s * 2 + 0];
  const int seg_hi_seq = seq_bounds[s * 2 + 1];

  const int64_t fs_off = (static_cast<int64_t>(s) * nheads + h) * state_elems + local_e;

  if (seg_lo_seq >= seg_hi_seq) {
    if (local_e < state_elems) {
      const float val =
          (init_state != nullptr) ? load_state_any(init_state, fs_off, state_dtype) : 0.0f;
      store_state_any(final_state, fs_off, val, state_dtype);
    }
    return;
  }

  if (only_empty) return;
  if (seg_lo_seq < 0 || seg_hi_seq > seq_len) return;

  const int last_t = seg_hi_seq - 1;
  const int ch = last_t / kChunkSize;
  const int ch_start_t = ch * kChunkSize;
  const int ch_last_t =
      ((ch_start_t + kChunkSize < seq_len) ? (ch_start_t + kChunkSize) : seq_len) - 1;
  if (last_t == ch_last_t) return;  // Already written by pass_state_varlen.

  const int seg_start = (seg_lo_seq > ch_start_t) ? seg_lo_seq : ch_start_t;
  const int seg_len = seg_hi_seq - seg_start;
  const int64_t dtA_base = (static_cast<int64_t>(h) * nchunks + ch) * kChunkSize;
  const float dA_end = dA_cs[dtA_base + (last_t - ch_start_t)];

  if (threadIdx.x < seg_len) {
    const int k = (seg_start - ch_start_t) + threadIdx.x;
    sw_seg[threadIdx.x] = exp2_fast(dA_end - dA_cs[dtA_base + k]) * dt_proc[dtA_base + k];
  }
  __syncthreads();

  if (local_e >= state_elems) return;

  const int d_idx = local_e / nDim;
  const int n_idx = local_e % nDim;
  const int g = h / (nheads / ngroups);
  const float seg_decay = exp2_fast(dA_end);

  float acc = 0.0f;
  if (seg_lo_seq < ch_start_t) {
    const int64_t sin_off = (static_cast<int64_t>(ch) * nheads + h) * state_elems + local_e;
    acc = seg_decay * S_in[sin_off];
  } else if (init_state != nullptr) {
    acc = seg_decay * load_state_any(init_state, fs_off, state_dtype);
  }

  for (int i = 0; i < seg_len; ++i) {
    const int t = seg_start + i;
    const float xv = __bfloat162float(x[(static_cast<int64_t>(t) * nheads + h) * dDim + d_idx]);
    const float bv = __bfloat162float(B[(static_cast<int64_t>(t) * ngroups + g) * nDim + n_idx]);
    acc += sw_seg[i] * xv * bv;
  }

  store_state_any(final_state, fs_off, acc, state_dtype);
}

inline cudaError_t launch_varlen_boundary_final_state(
    const __nv_bfloat16* x, const __nv_bfloat16* B, const float* dt_proc, const float* dA_cs,
    const float* S_in, const void* init_state, const int32_t* seq_bounds, int seq_len, int nchunks,
    int num_seqs, int nheads, int ngroups, int dDim, int nDim, StateDtype state_dtype,
    bool only_empty, void* final_state, cudaStream_t stream) {
  if (final_state == nullptr) return cudaSuccess;
  dim3 grid(num_seqs, nheads, (dDim * nDim + 255) / 256);
  dim3 block(256);
  varlen_boundary_final_state_kernel<<<grid, block, 0, stream>>>(
      x, B, dt_proc, dA_cs, S_in, init_state, seq_bounds, seq_len, nchunks, ngroups, dDim, nDim,
      state_dtype, only_empty, final_state);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 3a (K3a): bmm_cb
// ---------------------------------------------------------------------------

// Hopper TMA + WGMMA lower-triangular CB = C @ B^T with coalesced float4 epilogue.
// Computes the 3 lower-triangular 64x64 tiles per (b, ch, g); zeros upper triangle of diagonal
// tiles (tile_id == 0 and tile_id == 2).
__global__ void __launch_bounds__(128, 3) bmm_cb_wgmma_kernel(
    const __grid_constant__ CUtensorMap tmap_C,  // [batch, seq_len, ngroups, nDim] box 64x64
    const __grid_constant__ CUtensorMap tmap_B,  // [batch, seq_len, ngroups, nDim] box 64x64
    int nchunks, int ngroups, int nDim,
    float* __restrict__ CB  // [batch, nchunks, ngroups, 128, 128]
) {
  // Zero static SMEM so smem_raw starts at 0x0 (1024B-aligned for SWIZZLE_128B WGMMA).
  // Layout (32,832 B):
  //   [ 0 KB, 16 KB): sC[2][64 * 64] bf16 (2-stage TMA)
  //   [16 KB, 32 KB): sB[2][64 * 64] bf16 (2-stage TMA)
  //   [32 KB, +16 B): bar[2]
  // Epilogue reuses [0 KB, 16 KB) as XOR-swizzled sOut[64 * 64] fp32 -> coalesced STG.128.
  extern __shared__ char smem_raw[];
  __nv_bfloat16* sC_base = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
  __nv_bfloat16* sB_base = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
  uint64_t* bar0 = reinterpret_cast<uint64_t*>(smem_raw + 32768);
  uint64_t* bar1 = bar0 + 1;

  const int ch = blockIdx.x / 3;
  const int tile_id = blockIdx.x % 3;
  const int m_blk = (tile_id == 0) ? 0 : 1;
  const int n_blk = (tile_id == 2) ? 1 : 0;
  const int g = blockIdx.y;
  const int b = blockIdx.z;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    mbarrier_init(bar0, 1);
    mbarrier_init(bar1, 1);
    fence_mbarrier_init();
  }
  __syncthreads();

  auto issue_k_tile = [&](int stage, int k_tile) {
    if (tid == 0) {
      uint64_t* bar = (stage == 0) ? bar0 : bar1;
      __nv_bfloat16* sC_dst = sC_base + stage * (64 * 64);
      __nv_bfloat16* sB_dst = sB_base + stage * (64 * 64);
      mbarrier_arrive_expect_tx(bar, 16384);
      tma_load_4d(sC_dst, &tmap_C, bar, k_tile * 64, g, ch * kChunkSize + m_blk * 64, b);
      tma_load_4d(sB_dst, &tmap_B, bar, k_tile * 64, g, ch * kChunkSize + n_blk * 64, b);
    }
  };

  const int num_k_tiles = (nDim + 63) / 64;
  issue_k_tile(0, 0);

  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

  uint32_t ph0 = 0, ph1 = 0;
  wgmma_fence_acc(acc);
  for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
    const int cur = k_tile & 1;
    if (k_tile + 1 < num_k_tiles) {
      if (k_tile > 0) {
        // Stage (cur ^ 1) was read by (k_tile - 1)'s WGMMA; wait for it to finish before reusing.
        wgmma_wait_group<0>();
        __syncthreads();
      }
      issue_k_tile(cur ^ 1, k_tile + 1);
    }
    if (cur == 0) {
      mbarrier_wait(bar0, ph0);
    } else {
      mbarrier_wait(bar1, ph1);
    }

    const __nv_bfloat16* sC_cur = sC_base + cur * (64 * 64);
    const __nv_bfloat16* sB_cur = sB_base + cur * (64 * 64);
    wgmma_fence();
#pragma unroll
    for (int k0 = 0; k0 < 64; k0 += 16) {
      const uint64_t desc_c = make_wgmma_desc(sC_cur + k0, 16, 1024, kWgmmaSwizzle128B);
      const uint64_t desc_b = make_wgmma_desc(sB_cur + k0, 16, 1024, kWgmmaSwizzle128B);
      wgmma_m64n64k16_ss_bf16<0, 0>(acc, desc_c, desc_b);
    }
    wgmma_commit_group();
  }
  wgmma_wait_group<0>();
  wgmma_fence_acc(acc);
  __syncthreads();

  // Stage through XOR-swizzled sOut[64, 64] -> coalesced 128-bit float4 global stores.
  float* sOut = reinterpret_cast<float*>(smem_raw + 0);
  const int r0 = warp * 16 + (lane >> 2);
  const int r1 = r0 + 8;
  const int gr0 = m_blk * 64 + r0;
  const int gr1 = m_blk * 64 + r1;
#pragma unroll
  for (int atom_n = 0; atom_n < 8; ++atom_n) {
    const int c = atom_n * 8 + (lane & 3) * 2;
    const int gc = n_blk * 64 + c;
    float v0 = acc[atom_n * 4 + 0];
    float v1 = acc[atom_n * 4 + 1];
    float v2 = acc[atom_n * 4 + 2];
    float v3 = acc[atom_n * 4 + 3];
    if (tile_id != 1) {
      if (gr0 < gc) v0 = 0.0f;
      if (gr0 < gc + 1) v1 = 0.0f;
      if (gr1 < gc) v2 = 0.0f;
      if (gr1 < gc + 1) v3 = 0.0f;
    }
    *reinterpret_cast<float2*>(sOut + r0 * 64 + (c ^ ((r0 & 3) << 2))) = make_float2(v0, v1);
    *reinterpret_cast<float2*>(sOut + r1 * 64 + (c ^ ((r1 & 3) << 2))) = make_float2(v2, v3);
  }
  __syncthreads();

  float* out_base =
      CB + ((static_cast<int64_t>(b) * nchunks + ch) * ngroups + g) * kChunkSize * kChunkSize;
  const int r_in = tid >> 4;      // 0..7
  const int c4 = (tid & 15) * 4;  // 0..60
#pragma unroll
  for (int r_blk = 0; r_blk < 64; r_blk += 8) {
    const int r = r_blk + r_in;
    *reinterpret_cast<float4*>(out_base + (m_blk * 64 + r) * kChunkSize + n_blk * 64 + c4) =
        *reinterpret_cast<const float4*>(sOut + r * 64 + (c4 ^ ((r & 3) << 2)));
  }
}

inline cudaError_t launch_bmm_cb(const __nv_bfloat16* B,  // [batch, seq_len, ngroups, nDim]
                                 const __nv_bfloat16* C,  // [batch, seq_len, ngroups, nDim]
                                 int batch, int seq_len, int nchunks, int ngroups, int nDim,
                                 float* CB,  // [batch, nchunks, ngroups, 128, 128]
                                 cudaStream_t stream) {
  const bool valid = (nDim % 8 == 0) && (reinterpret_cast<uintptr_t>(B) % 16 == 0) &&
                     (reinterpret_cast<uintptr_t>(C) % 16 == 0) &&
                     (reinterpret_cast<uintptr_t>(CB) % 16 == 0);
  if (!valid) {
    return cudaErrorInvalidValue;
  }
  CUtensorMap tmap_C, tmap_B;
  if (make_tmap_4d_bf16(&tmap_C, const_cast<__nv_bfloat16*>(C), nDim, ngroups, seq_len, batch, 64,
                        64, CU_TENSOR_MAP_L2_PROMOTION_L2_256B) != CUDA_SUCCESS ||
      make_tmap_4d_bf16(&tmap_B, const_cast<__nv_bfloat16*>(B), nDim, ngroups, seq_len, batch, 64,
                        64, CU_TENSOR_MAP_L2_PROMOTION_L2_256B) != CUDA_SUCCESS) {
    return cudaErrorInvalidValue;
  }
  constexpr int kSmemBytes = 32832;
  dim3 grid(nchunks * 3, ngroups, batch);
  dim3 block(128);
  bmm_cb_wgmma_kernel<<<grid, block, kSmemBytes, stream>>>(tmap_C, tmap_B, nchunks, ngroups, nDim,
                                                           CB);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 3b (K3b): chunk_scan + epilogue
// ---------------------------------------------------------------------------

template <bool kVarlen = false>
__global__ void __launch_bounds__(128, kVarlen ? 3 : 4) chunk_scan_tc_kernel(
    const __nv_bfloat16* __restrict__ x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* __restrict__ C,  // [batch, seq_len, ngroups, nDim]
    const float* __restrict__ CB,         // [batch, nchunks, ngroups, 128, 128]
    const float* __restrict__ dt_proc,    // [batch, nheads, nchunks, 128]
    const float* __restrict__ dA_cs,      // [batch, nheads, nchunks, 128]
    const float* __restrict__ S_in,       // [batch, nchunks, nheads, dDim, nDim]
    const __nv_bfloat16* __restrict__ D,  // [nheads] or [nheads, dDim] or nullptr
    bool d_has_dDim,
    const __nv_bfloat16* __restrict__ z,  // [batch, seq_len, nheads, dDim] or nullptr
    int seq_len, int ngroups, int dDim, int ndTiles, int nDim,
    __nv_bfloat16* __restrict__ out,                // [batch, seq_len, nheads, dDim]
    const int32_t* __restrict__ seq_idx = nullptr,  // [seq_len] (used iff kVarlen)
    const void* __restrict__ init_state = nullptr,  // [num_seqs, nheads, dDim, nDim] (kVarlen)
    int num_seqs = 0, StateDtype state_dtype = StateDtype::kFP32) {
  // Place 1024B-aligned SWIZZLE_128B buffers first (SMEM address bits[9:7] == 000 for
  // base_offset == 0). For kVarlen=false (tight 128-reg launch bound), keep sS_hi and sS_lo as
  // distinct arrays so nvcc preserves 0-spill register allocation (sInitY is never instantiated).
  // For kVarlen=true, unify both halves with sInitY in a single 16 KiB union to avoid UB.
  constexpr int kNV = kVarlen ? 1 : (64 * 64);
  constexpr int kVL = kVarlen ? (64 * 64) : 1;
  __shared__ __align__(1024) __nv_bfloat16 sS_hi_nv[kNV];
  __shared__ __align__(1024) __nv_bfloat16 sS_lo_nv[kNV];
  __shared__ __align__(1024) union {
    struct {
      __nv_bfloat16 hi[kVL];
      __nv_bfloat16 lo[kVL];
    } s;
    float init_y[kVL];
  } sS_u;
  __shared__ __align__(1024) __nv_bfloat16 sCx[kChunkSize * 64];
  __shared__ __align__(16) float sdt[kChunkSize];
  __shared__ __align__(16) float sdA[kChunkSize];
  __shared__ __align__(16) int32_t s_seq_idx[kVarlen ? kChunkSize : 1];

  const int nheads = gridDim.y / ndTiles, nchunks = gridDim.x;
  const int b = blockIdx.z, h = blockIdx.y / ndTiles, dt = blockIdx.y % ndTiles, ch = blockIdx.x;
  const int g = h / (nheads / ngroups), d_base = dt * 64;

  const int tid = threadIdx.x;
  const int warp = tid / 32, lane = tid % 32;
  const int row_band[2] = {warp * 16, 64 + warp * 16};

  float acc[2][32] = {};

  const int64_t dtA_idx =
      ((static_cast<int64_t>(b) * nheads + h) * nchunks + ch) * kChunkSize + tid;

  sdt[tid] = dt_proc[dtA_idx];
  sdA[tid] = dA_cs[dtA_idx];
  if constexpr (kVarlen) {
    const int t_tok = ch * kChunkSize + tid;
    s_seq_idx[tid] = seq_idx[(t_tok < seq_len) ? t_tok : (seq_len - 1)];
    __syncthreads();
  }
  const int32_t seq_first = kVarlen ? s_seq_idx[0] : 0;
  const int32_t seq_last = kVarlen ? s_seq_idx[kChunkSize - 1] : 0;
  const bool has_boundary = kVarlen && (seq_first != seq_last);

  const __nv_bfloat16* C_base = C + static_cast<int64_t>(b) * seq_len * ngroups * nDim;
  const float* S_in_base =
      S_in + ((static_cast<int64_t>(b) * nchunks + ch) * nheads + h) * dDim * nDim;

  for (int n_base = 0; n_base < nDim; n_base += 64) {
    // for sC, each thread load 16B once
    // consecutive 8 threads to load 1 row
    const int row_inside_c = tid / 8;
    const int col_c = tid % 8 * 8;
    const int k_c = n_base + col_c;

#pragma unroll
    for (int r0 = 0; r0 < kChunkSize; r0 += 16) {
      const int row = r0 + row_inside_c;
      const int swiz = swizzle_64_offset(row, col_c);

      const int t_c = ch * kChunkSize + row;
      const bool valid_c = (t_c < seq_len) && (k_c < nDim);
      const __nv_bfloat16* g_c =
          valid_c ? C_base + ((static_cast<int64_t>(t_c) * ngroups) + g) * nDim + k_c : C_base;
      cp_async_cg_16B(sCx + swiz, g_c, valid_c ? 16 : 0);
    }
    cp_async_commit();

    const int row_inside_s_in = tid / 16;
    const int col_s_in = tid % 16 * 4;
    const int k_s_in = n_base + col_s_in;

#pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 8) {
      const int row = r0 + row_inside_s_in;
      const int swiz = swizzle_64_elem(row, col_s_in);

      const int d_offset = d_base + row;
      const bool valid_s_in = (d_offset < dDim) && (k_s_in < nDim);

      const float* g_s_in =
          valid_s_in ? S_in_base + static_cast<int64_t>(d_offset) * nDim + k_s_in : S_in_base;

      const float4 loaded = valid_s_in ? reinterpret_cast<const float4*>(g_s_in)[0] : float4{};

      const __nv_bfloat162 hi0 = __floats2bfloat162_rn(loaded.x, loaded.y);
      const __nv_bfloat162 hi1 = __floats2bfloat162_rn(loaded.z, loaded.w);
      const float2 hi0_f = __bfloat1622float2(hi0);
      const float2 hi1_f = __bfloat1622float2(hi1);
      const __nv_bfloat162 lo0 = __floats2bfloat162_rn(loaded.x - hi0_f.x, loaded.y - hi0_f.y);
      const __nv_bfloat162 lo1 = __floats2bfloat162_rn(loaded.z - hi1_f.x, loaded.w - hi1_f.y);

      if constexpr (kVarlen) {
        reinterpret_cast<__nv_bfloat162*>(sS_u.s.hi + swiz)[0] = hi0;
        reinterpret_cast<__nv_bfloat162*>(sS_u.s.hi + swiz)[1] = hi1;
        reinterpret_cast<__nv_bfloat162*>(sS_u.s.lo + swiz)[0] = lo0;
        reinterpret_cast<__nv_bfloat162*>(sS_u.s.lo + swiz)[1] = lo1;
      } else {
        reinterpret_cast<__nv_bfloat162*>(sS_hi_nv + swiz)[0] = hi0;
        reinterpret_cast<__nv_bfloat162*>(sS_hi_nv + swiz)[1] = hi1;
        reinterpret_cast<__nv_bfloat162*>(sS_lo_nv + swiz)[0] = lo0;
        reinterpret_cast<__nv_bfloat162*>(sS_lo_nv + swiz)[1] = lo1;
      }
    }
    cp_async_wait_group<0>();
    fence_proxy_async_shared_cta();
    __syncthreads();

    wgmma_fence_acc(acc[0]);
    wgmma_fence_acc(acc[1]);
    wgmma_fence();

#pragma unroll
    for (int k0 = 0; k0 < 64; k0 += 16) {
      // Phase 1: C [128, 64] K-major @ S_in^T [64, 64] K-major (TransA = 0, TransB = 0).
      const uint64_t desc_c0 =
          make_wgmma_desc(sCx + k0, /*lbo=*/16, /*sbo=*/1024, kWgmmaSwizzle128B);
      const uint64_t desc_c1 =
          make_wgmma_desc(sCx + 64 * 64 + k0, /*lbo=*/16, /*sbo=*/1024, kWgmmaSwizzle128B);
      const uint64_t desc_s_hi = make_wgmma_desc((kVarlen ? sS_u.s.hi : sS_hi_nv) + k0, /*lbo=*/16,
                                                 /*sbo=*/1024, kWgmmaSwizzle128B);
      const uint64_t desc_s_lo = make_wgmma_desc((kVarlen ? sS_u.s.lo : sS_lo_nv) + k0, /*lbo=*/16,
                                                 /*sbo=*/1024, kWgmmaSwizzle128B);

      wgmma_m64n64k16_ss_bf16<0, 0>(acc[0], desc_c0, desc_s_hi);
      wgmma_m64n64k16_ss_bf16<0, 0>(acc[1], desc_c1, desc_s_hi);
      wgmma_m64n64k16_ss_bf16<0, 0>(acc[0], desc_c0, desc_s_lo);
      wgmma_m64n64k16_ss_bf16<0, 0>(acc[1], desc_c1, desc_s_lo);
    }

    wgmma_commit_group();
    wgmma_wait_group<0>();
    wgmma_fence_acc(acc[0]);
    wgmma_fence_acc(acc[1]);

    __syncthreads();
  }

#pragma unroll
  for (int m_blk = 0; m_blk < 2; ++m_blk) {
    const int r0 = row_band[m_blk] + (lane >> 2);
    const int r1 = r0 + 8;
    const bool keep0 = !kVarlen || !has_boundary || (s_seq_idx[r0] == seq_first);
    const bool keep1 = !kVarlen || !has_boundary || (s_seq_idx[r1] == seq_first);
    const float w0 = keep0 ? expf(sdA[r0]) : 0.0f;
    const float w1 = keep1 ? expf(sdA[r1]) : 0.0f;
#pragma unroll
    for (int atom_n = 0; atom_n < 8; ++atom_n) {
      acc[m_blk][atom_n * 4 + 0] = keep0 ? (acc[m_blk][atom_n * 4 + 0] * w0) : 0.0f;
      acc[m_blk][atom_n * 4 + 1] = keep0 ? (acc[m_blk][atom_n * 4 + 1] * w0) : 0.0f;
      acc[m_blk][atom_n * 4 + 2] = keep1 ? (acc[m_blk][atom_n * 4 + 2] * w1) : 0.0f;
      acc[m_blk][atom_n * 4 + 3] = keep1 ? (acc[m_blk][atom_n * 4 + 3] * w1) : 0.0f;
    }
    if constexpr (kVarlen) {
      if (has_boundary && init_state != nullptr) {
        // Reuse sS_u.init_y (16 KB = 64 * 64 FP32, free after Phase 1 WGMMA) to compute
        // mid-chunk initial_state contributions without keeping acc[0/1] live in an inner k-loop.
        float* sInitY = sS_u.init_y;
        const int r_base_m = m_blk * 64;
        for (int idx = tid; idx < 64 * 64; idx += 128) {
          const int r_loc = idx >> 6;
          const int d_loc = idx & 63;
          const int row_idx = r_base_m + r_loc;
          const int32_t sr = s_seq_idx[row_idx];
          const int tr = ch * kChunkSize + row_idx;
          const int d_off = d_base + d_loc;
          float val = 0.0f;
          if (sr != seq_first && tr < seq_len && d_off < dDim && sr >= 0 && sr < num_seqs) {
            const __nv_bfloat16* c_row = C_base + (static_cast<int64_t>(tr) * ngroups + g) * nDim;
            const int64_t init_off =
                ((static_cast<int64_t>(sr) * nheads + h) * dDim + d_off) * nDim;
            float dot = 0.0f;
            for (int k = 0; k < nDim; ++k) {
              dot += __bfloat162float(c_row[k]) *
                     load_state_any(init_state, init_off + k, state_dtype);
            }
            val = expf(sdA[row_idx]) * dot;
          }
          sInitY[idx] = val;
        }
        __syncthreads();
        const int r0_loc = warp * 16 + (lane >> 2);
        const int r1_loc = r0_loc + 8;
#pragma unroll
        for (int atom_n = 0; atom_n < 8; ++atom_n) {
          const int c_loc = atom_n * 8 + (lane & 3) * 2;
          const float2 v0 = *reinterpret_cast<const float2*>(sInitY + r0_loc * 64 + c_loc);
          const float2 v1 = *reinterpret_cast<const float2*>(sInitY + r1_loc * 64 + c_loc);
          acc[m_blk][atom_n * 4 + 0] += v0.x;
          acc[m_blk][atom_n * 4 + 1] += v0.y;
          acc[m_blk][atom_n * 4 + 2] += v1.x;
          acc[m_blk][atom_n * 4 + 3] += v1.y;
        }
        __syncthreads();
      }
    }
  }

  const __nv_bfloat16* x_base = x + static_cast<int64_t>(b) * seq_len * nheads * dDim;

#pragma unroll
  for (int r0 = 0; r0 < kChunkSize; r0 += 16) {
    const int row = r0 + tid / 8;
    const int col = tid % 8 * 8;
    const int swiz = swizzle_64_offset(row, col);

    const int t = ch * kChunkSize + row;

    bool valid_x = (t < seq_len) && (d_base + col < dDim);
    const __nv_bfloat16* g_x =
        valid_x ? x_base + (static_cast<int64_t>(t) * nheads + h) * dDim + d_base + col : x_base;
    cp_async_cg_16B(sCx + swiz, g_x, valid_x ? 16 : 0);
  }

  cp_async_commit();
  cp_async_wait_group<0>();
  fence_proxy_async_shared_cta();
  __syncthreads();

  const float* CB_base =
      CB + ((static_cast<int64_t>(b) * nchunks + ch) * ngroups + g) * kChunkSize * kChunkSize;

  auto pack_m_pair_full = [&](int r, float da_r, int c, float da_c0, float da_c1, float dt_c0,
                              float dt_c1, uint32_t& hi_out, uint32_t& lo_out) {
    const float2 cb2 = *reinterpret_cast<const float2*>(&CB_base[r * kChunkSize + c]);
    float m0 = expf(da_r - da_c0) * dt_c0 * cb2.x;
    float m1 = expf(da_r - da_c1) * dt_c1 * cb2.y;
    if constexpr (kVarlen) {
      if (has_boundary) {
        const int32_t sr = s_seq_idx[r];
        if (sr != s_seq_idx[c]) m0 = 0.0f;
        if (sr != s_seq_idx[c + 1]) m1 = 0.0f;
      }
    }
    const __nv_bfloat162 hi = __floats2bfloat162_rn(m0, m1);
    const float2 hi_f = __bfloat1622float2(hi);
    const __nv_bfloat162 lo = __floats2bfloat162_rn(m0 - hi_f.x, m1 - hi_f.y);
    hi_out = *reinterpret_cast<const uint32_t*>(&hi);
    lo_out = *reinterpret_cast<const uint32_t*>(&lo);
  };

  auto pack_m_pair_diag = [&](int r, float da_r, int c, float da_c0, float da_c1, float dt_c0,
                              float dt_c1, uint32_t& hi_out, uint32_t& lo_out) {
    float m0 = 0.0f, m1 = 0.0f;
    if (r >= c) {
      const float2 cb2 = *reinterpret_cast<const float2*>(&CB_base[r * kChunkSize + c]);
      if constexpr (kVarlen) {
        const int32_t sr = s_seq_idx[r];
        if (!has_boundary || sr == s_seq_idx[c]) {
          m0 = expf(da_r - da_c0) * dt_c0 * cb2.x;
        }
        if (r >= c + 1 && (!has_boundary || sr == s_seq_idx[c + 1])) {
          m1 = expf(da_r - da_c1) * dt_c1 * cb2.y;
        }
      } else {
        m0 = expf(da_r - da_c0) * dt_c0 * cb2.x;
        if (r >= c + 1) {
          m1 = expf(da_r - da_c1) * dt_c1 * cb2.y;
        }
      }
    }
    const __nv_bfloat162 hi = __floats2bfloat162_rn(m0, m1);
    const float2 hi_f = __bfloat1622float2(hi);
    const __nv_bfloat162 lo = __floats2bfloat162_rn(m0 - hi_f.x, m1 - hi_f.y);
    hi_out = *reinterpret_cast<const uint32_t*>(&hi);
    lo_out = *reinterpret_cast<const uint32_t*>(&lo);
  };

  // Phase 2: Lower-triangular M @ X via WGMMA RS mode (A in regs, B = sCx [128, 64] MN-major).
  // On boundary chunks containing non-finite X, isolate sequences via guarded per-row accumulation
  // so 0 * NaN/Inf in WGMMA never leaks across packed requests; finite boundary chunks run WGMMA.
  const bool x_nonfinite = (kVarlen && has_boundary) ? sCx_has_nonfinite_128x64(sCx, tid) : false;

  if constexpr (kVarlen) {
    if (has_boundary && x_nonfinite) {
      for (int m_blk = 0; m_blk < 2; ++m_blk) {
        const int r0 = row_band[m_blk] + (lane >> 2);
        const int r1 = r0 + 8;
        const float da_r0 = sdA[r0];
        const float da_r1 = sdA[r1];
        const int32_t sr0 = s_seq_idx[r0];
        const int32_t sr1 = s_seq_idx[r1];
        const int k_limit = (m_blk == 0) ? 64 : kChunkSize;
#pragma unroll 1
        for (int c = 0; c < k_limit; ++c) {
          if (ch * kChunkSize + c >= seq_len) break;
          const int32_t sc_tok = s_seq_idx[c];
          const bool do0 = (c <= r0) && (sc_tok == sr0);
          const bool do1 = (c <= r1) && (sc_tok == sr1);
          if (!do0 && !do1) continue;
          const float da_c = sdA[c];
          const float dt_c = sdt[c];
          const float m0 = do0 ? (expf(da_r0 - da_c) * dt_c * CB_base[r0 * kChunkSize + c]) : 0.0f;
          const float m1 = do1 ? (expf(da_r1 - da_c) * dt_c * CB_base[r1 * kChunkSize + c]) : 0.0f;
#pragma unroll
          for (int atom_n = 0; atom_n < 8; ++atom_n) {
            const int c_local = atom_n * 8 + (lane & 3) * 2;
            const float2 xf = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(sCx + swizzle_64_elem(c, c_local)));
            if (do0) {
              acc[m_blk][atom_n * 4 + 0] += m0 * xf.x;
              acc[m_blk][atom_n * 4 + 1] += m0 * xf.y;
            }
            if (do1) {
              acc[m_blk][atom_n * 4 + 2] += m1 * xf.x;
              acc[m_blk][atom_n * 4 + 3] += m1 * xf.y;
            }
          }
        }
      }
    }
  }

  if (!(kVarlen && has_boundary && x_nonfinite)) {
#pragma unroll
    for (int m_blk = 0; m_blk < 2; ++m_blk) {
      const int r_base = row_band[m_blk];
      const int r0 = r_base + (lane >> 2);
      const int r1 = r0 + 8;
      const float da_r0 = sdA[r0];
      const float da_r1 = sdA[r1];
      const int k_limit = (m_blk == 0) ? 64 : kChunkSize;

      for (int k0 = 0; k0 < k_limit; k0 += 16) {
        uint32_t frag_a_hi[4] = {};
        uint32_t frag_a_lo[4] = {};

        if (k0 <= r_base) {
          const int c0 = k0 + (lane & 3) * 2;
          const int c1 = c0 + 8;

          const float da_c0_0 = sdA[c0], da_c0_1 = sdA[c0 + 1];
          const float dt_c0_0 = sdt[c0], dt_c0_1 = sdt[c0 + 1];
          const float da_c1_0 = sdA[c1], da_c1_1 = sdA[c1 + 1];
          const float dt_c1_0 = sdt[c1], dt_c1_1 = sdt[c1 + 1];

          if (k0 < r_base) {
            pack_m_pair_full(r0, da_r0, c0, da_c0_0, da_c0_1, dt_c0_0, dt_c0_1, frag_a_hi[0],
                             frag_a_lo[0]);
            pack_m_pair_full(r1, da_r1, c0, da_c0_0, da_c0_1, dt_c0_0, dt_c0_1, frag_a_hi[1],
                             frag_a_lo[1]);
            pack_m_pair_full(r0, da_r0, c1, da_c1_0, da_c1_1, dt_c1_0, dt_c1_1, frag_a_hi[2],
                             frag_a_lo[2]);
            pack_m_pair_full(r1, da_r1, c1, da_c1_0, da_c1_1, dt_c1_0, dt_c1_1, frag_a_hi[3],
                             frag_a_lo[3]);
          } else {
            pack_m_pair_diag(r0, da_r0, c0, da_c0_0, da_c0_1, dt_c0_0, dt_c0_1, frag_a_hi[0],
                             frag_a_lo[0]);
            pack_m_pair_diag(r1, da_r1, c0, da_c0_0, da_c0_1, dt_c0_0, dt_c0_1, frag_a_hi[1],
                             frag_a_lo[1]);
            pack_m_pair_diag(r0, da_r0, c1, da_c1_0, da_c1_1, dt_c1_0, dt_c1_1, frag_a_hi[2],
                             frag_a_lo[2]);
            pack_m_pair_diag(r1, da_r1, c1, da_c1_0, da_c1_1, dt_c1_0, dt_c1_1, frag_a_hi[3],
                             frag_a_lo[3]);
          }
        }

        const uint64_t desc_x =
            make_wgmma_desc(sCx + k0 * 64, /*lbo=*/128, /*sbo=*/1024, kWgmmaSwizzle128B);

        wgmma_fence_acc(acc[m_blk]);
        wgmma_fence_reg(frag_a_hi);
        wgmma_fence_reg(frag_a_lo);
        wgmma_fence();
        wgmma_m64n64k16_rs_bf16<1>(acc[m_blk], frag_a_hi, desc_x);
        wgmma_m64n64k16_rs_bf16<1>(acc[m_blk], frag_a_lo, desc_x);
        wgmma_commit_group();
        wgmma_wait_group<0>();
        wgmma_fence_acc(acc[m_blk]);
      }
    }
  }

  // Phase 3: Vectorized epilogue (optional D skip + optional z SiLU gate + bf162 stores)
  const float d_scalar = (D != nullptr && !d_has_dDim) ? __bfloat162float(D[h]) : 0.0f;

#pragma unroll
  for (int m_blk = 0; m_blk < 2; ++m_blk) {
    const int r0 = row_band[m_blk] + (lane >> 2);
    const int r1 = r0 + 8;
    const int t0 = ch * kChunkSize + r0;
    const int t1 = ch * kChunkSize + r1;

#pragma unroll
    for (int atom_n = 0; atom_n < 8; ++atom_n) {
      const int c_local = atom_n * 8 + (lane & 3) * 2;
      const int d0 = d_base + c_local;
      if (d0 >= dDim) continue;

      float d_val0 = d_scalar;
      float d_val1 = d_scalar;
      if (D != nullptr && d_has_dDim) {
        d_val0 = __bfloat162float(D[h * dDim + d0]);
        d_val1 = __bfloat162float(D[h * dDim + d0 + 1]);
      }

      auto write_pair = [&](int r, int t, float y0, float y1) {
        if (t >= seq_len) return;
        if (D != nullptr) {
          const __nv_bfloat162 x2 =
              *reinterpret_cast<const __nv_bfloat162*>(sCx + swizzle_64_elem(r, c_local));
          const float2 xf = __bfloat1622float2(x2);
          y0 += d_val0 * xf.x;
          y1 += d_val1 * xf.y;
        }
        const int64_t out_idx = ((static_cast<int64_t>(b) * seq_len + t) * nheads + h) * dDim + d0;
        if (z != nullptr) {
          const __nv_bfloat162 z2 = *reinterpret_cast<const __nv_bfloat162*>(&z[out_idx]);
          const float2 zf = __bfloat1622float2(z2);
          y0 *= zf.x / (1.0f + expf(-zf.x));
          y1 *= zf.y / (1.0f + expf(-zf.y));
        }
        *reinterpret_cast<__nv_bfloat162*>(&out[out_idx]) = __floats2bfloat162_rn(y0, y1);
      };

      write_pair(r0, t0, acc[m_blk][atom_n * 4 + 0], acc[m_blk][atom_n * 4 + 1]);
      write_pair(r1, t1, acc[m_blk][atom_n * 4 + 2], acc[m_blk][atom_n * 4 + 3]);
    }
  }
}

inline cudaError_t launch_chunk_scan(
    const __nv_bfloat16* x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* C,  // [batch, seq_len, ngroups, nDim]
    const float* CB,         // [batch, nchunks, ngroups, 128, 128]
    const float* dt_proc,    // [batch, nheads, nchunks, 128]
    const float* dA_cs,      // [batch, nheads, nchunks, 128]
    const float* S_in,       // [batch, nchunks, nheads, dDim, nDim]
    const __nv_bfloat16* D,  // [nheads] or [nheads, dDim] or nullptr
    bool d_has_dDim,
    const __nv_bfloat16* z,  // [batch, seq_len, nheads, dDim] or nullptr
    int batch, int seq_len, int nchunks, int nheads, int ngroups, int dDim, int nDim,
    __nv_bfloat16* out,  // [batch, seq_len, nheads, dDim]
    cudaStream_t stream, const int32_t* seq_idx = nullptr, const void* init_state = nullptr,
    int num_seqs = 0, StateDtype state_dtype = StateDtype::kFP32) {
  const bool valid =
      (dDim % 8 == 0) && (nDim % 8 == 0) && (reinterpret_cast<uintptr_t>(x) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(C) % 16 == 0) && (reinterpret_cast<uintptr_t>(S_in) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(CB) % 8 == 0) && (reinterpret_cast<uintptr_t>(out) % 4 == 0) &&
      (z == nullptr || reinterpret_cast<uintptr_t>(z) % 4 == 0);
  if (!valid) {
    return cudaErrorInvalidValue;
  }

  const int ndTiles = (dDim + 63) / 64;
  dim3 grid(nchunks, nheads * ndTiles, batch);
  dim3 block(128);

  if (seq_idx != nullptr) {
    chunk_scan_tc_kernel<true><<<grid, block, 0, stream>>>(
        x, C, CB, dt_proc, dA_cs, S_in, D, d_has_dDim, z, seq_len, ngroups, dDim, ndTiles, nDim,
        out, seq_idx, init_state, num_seqs, state_dtype);
  } else {
    chunk_scan_tc_kernel<false><<<grid, block, 0, stream>>>(
        x, C, CB, dt_proc, dA_cs, S_in, D, d_has_dDim, z, seq_len, ngroups, dDim, ndTiles, nDim,
        out, nullptr, nullptr, 0, StateDtype::kFP32);
  }
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 3b (K3b_sc): super_chunk_scan (S_smem V4 — Hopper TMA + Shifted Pivot)
// ---------------------------------------------------------------------------
// 1-warpgroup (128 threads) per (super-chunk, head, d_tile, batch).
// Keeps the exact FP32 running state sS_fp32[64, 128] pinned in SMEM (XOR-swizzled
// to eliminate 8-way float2 bank conflicts) across all chunks in the super-chunk:
//   Prologue: when sc == 0 && !has_init_state, fast-zero sS_fp32 and skip Phase 1 on ch == 0;
//             otherwise 1-thread TMA C[ch_start, n=0] -> sCx (16 KB, SWIZZLE_128B) +
//             cp.async S_sc[b, sc, h] -> sS_fp32 (32 KB), overlapped with ch_start scalars.
//   Per chunk ch in [ch_start, ch_end):
//     Phase 1: Y_inter = exp2_fast(dA) * (C @ sS_fp32^T) (1-thread TMA C, WGMMA SS m64n64k16,
//                                                        split-BF16 S directly from SMEM; skipped
//                                                        on ch == 0 when !has_init_state)
//     P1->2:   Split-X TMA X[0..63] (8 KB, waited before Strip 0 WGMMA) + X[64..127] (8 KB,
//              waited before Strip 4 WGMMA) + CB[0] (8 KB) overlapped with decay scaling.
//     Phase 2: Y_intra = M @ X                          (2-stage TMA sCB[2], 64-bit LDS
//                                                        s_inv_exp_dt, -55 half-range + one-shot
//                                                        -110 chunk pivot, strip-to-strip
//                                                        wgmma_wait_group<1>() RS WGMMA overlap)
//     Phase 3: Epilogue (+ D * X, * SiLU(z))         (kHasZ=false: stage acc0 -> sBuf1, acc1 ->
//                                                     sBuf0[1] + 1-thread TMA Store out, overlapped
//                                                     with Phase 4; kHasZ=true: FP32 sY_fp32 +
//                                                     coalesced LDG.128(z) / STG.128(out))
//     Phase 4: Inline S update directly in sS_fp32   (2-stage TMA sB[2][32,128], WGMMA SS
//                                                     m64n128k16, prefetches C[ch+1, n=0] on
//                                                     step=3, skipped on last chunk)
//
// Dynamic SMEM: 76,416 B (74.6 KB) -> 3 CTAs/SM (229.2 KB <= 232.4 KB Hopper max SMEM), 0 B spills.
__device__ __forceinline__ int swizzle_y_fp32(int row, int col) {
  return row * 64 + (col ^ ((row & 3) << 3));
}

template <bool kHasZ, bool kVarlen = false>
__global__ void __launch_bounds__(128, 3) super_chunk_scan_kernel(
    const __grid_constant__ CUtensorMap tmap_x,    // [batch, seq_len, nheads, dDim] box 64x64
    const __grid_constant__ CUtensorMap tmap_B,    // [batch, seq_len, ngroups, nDim] box 32x64
    const __grid_constant__ CUtensorMap tmap_C,    // [batch, seq_len, ngroups, nDim] box 128x64
    const __grid_constant__ CUtensorMap tmap_CB,   // [batch*nchunks*ngroups, 128, 128] box 64x32
    const __grid_constant__ CUtensorMap tmap_out,  // [batch, seq_len, nheads, dDim] box 64x64
    const float* __restrict__ dt_proc,             // [batch, nheads, nchunks, 128]
    const float* __restrict__ dA_cs,               // [batch, nheads, nchunks, 128]
    const float* __restrict__ S_sc,                // [batch, num_sc, nheads, dDim, nDim]
    const __nv_bfloat16* __restrict__ D,           // [nheads] or [nheads, dDim] or nullptr
    bool d_has_dDim,
    const __nv_bfloat16* __restrict__ z,  // [batch, seq_len, nheads, dDim] or nullptr
    int seq_len, int nchunks, int ngroups, int dDim, int ndTiles, int nDim, bool has_init_state,
    __nv_bfloat16* __restrict__ out,  // [batch, seq_len, nheads, dDim] (used when kHasZ)
    const __nv_bfloat16* __restrict__ C_ptr = nullptr,  // [1, seq_len, ngroups, nDim] (kVarlen)
    const int32_t* __restrict__ seq_idx = nullptr,      // [seq_len] (kVarlen)
    const void* __restrict__ init_state = nullptr,      // [num_seqs, nheads, dDim, nDim] (kVarlen)
    void* __restrict__ final_state = nullptr,           // [num_seqs, nheads, dDim, nDim] (kVarlen)
    int num_seqs = 0, StateDtype state_dtype = StateDtype::kFP32) {
  // Zero static SMEM so `smem_raw` starts at address 0x0 (1024B-aligned for SWIZZLE_128B WGMMA).
  // Layout (76,416 B for BOTH non-varlen and varlen -> +1,024 B reserved = 77,440 B/CTA ->
  // 3 CTAs/SM = 232,320 B <= 233,472 B Hopper max SMEM):
  //   [ 0 KB, 16 KB): sCx     [128 * 64] bf16  (P1: C; P2/P3/P4: X, SWIZZLE_128B)
  //   [16 KB, 32 KB): sBuf0   [16 KB]          (P1: sS_hi/lo; P2: sCB[2]; P3/P4: sB[2] + acc1)
  //   [32 KB, 40 KB): sBuf1   [ 8 KB]          (P3: acc0 store; P4: sx_hi + sx_lo)
  //   [40 KB, 72 KB): sS_fp32 [64 * 128] fp32  (XOR-swizzled running FP32 state across chunks)
  //   [72 KB, 74.5K): sdt[128], sdA[128], s_exp_dA[128], s_inv_exp_dt[128] (aliased by P4 sw),
  //                   s_seq_idx[128] (kVarlen)
  //   [74.5K, +56 B): 7 mbarriers (bar_c, bar_x0, bar_x1, bar_cb0, bar_cb1, bar_b0, bar_b1)
  extern __shared__ char smem_raw[];
  __nv_bfloat16* sCx = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
  __nv_bfloat16* sBuf0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
  __nv_bfloat16* sBuf1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
  float* sS_fp32 = reinterpret_cast<float*>(smem_raw + 40960);
  float* sdt = reinterpret_cast<float*>(smem_raw + 73728);
  float* sdA = sdt + kChunkSize;
  float* s_exp_dA = sdA + kChunkSize;
  float* s_inv_exp_dt = s_exp_dA + kChunkSize;
  float* sw = s_inv_exp_dt;  // P2 s_inv_exp_dt is dead in P4; aliasing saves 512 B for 3 CTAs/SM.
  int32_t* s_seq_idx = reinterpret_cast<int32_t*>(s_inv_exp_dt + kChunkSize);
  uint64_t* mbar_base = reinterpret_cast<uint64_t*>(smem_raw + 76288);
  uint64_t* bar_c = mbar_base + 0;
  uint64_t* bar_x0 = mbar_base + 1;
  uint64_t* bar_x1 = mbar_base + 2;
  uint64_t* bar_cb0 = mbar_base + 3;
  uint64_t* bar_cb1 = mbar_base + 4;
  uint64_t* bar_b0 = mbar_base + 5;
  uint64_t* bar_b1 = mbar_base + 6;

  // Head-inner grid (blockIdx.x = h * ndTiles + d_tile, blockIdx.y = sc) keeps all heads on the
  // same super-chunk active concurrently for maximal C/B/CB L2 cache reuse.
  const int nheads = gridDim.x / ndTiles;
  const int num_sc = gridDim.y;
  const int h = blockIdx.x / ndTiles;
  const int d_tile = blockIdx.x % ndTiles;
  const int sc = blockIdx.y;
  const int b = blockIdx.z;
  const int d_base = d_tile * 64;
  const int g = h / (nheads / ngroups);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_band[2] = {warp * 16, 64 + warp * 16};

  int ch_start, ch_end;
  super_chunk_range(sc, nchunks, num_sc, ch_start, ch_end);
  if (ch_start >= ch_end) return;

  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 7; ++i) mbarrier_init(mbar_base + i, 1);
    fence_mbarrier_init();
  }
  __syncthreads();

  // Scalar phase tracking keeps local stack frame at 0 bytes.
  uint32_t ph_c = 0, ph_x0 = 0, ph_x1 = 0;
  uint32_t ph_cb0 = 0, ph_cb1 = 0;
  uint32_t ph_b0 = 0, ph_b1 = 0;

  const float d_scalar = (D != nullptr && !d_has_dDim) ? __bfloat162float(D[h]) : 0.0f;

  auto issue_c_tma = [&](int ch_c, int n_base) {
    if (tid == 0) {
      mbarrier_arrive_expect_tx(bar_c, 16384);
      tma_load_4d(sCx, &tmap_C, bar_c, n_base, g, ch_c * kChunkSize, b);
    }
  };

  auto issue_x_tma = [&](int ch_x) {
    if (tid == 0) {
      // Split X into rows [0..63] (8 KB, needed at Strip 0) and [64..127] (8 KB, not needed
      // until Strip 4) so Strip 0 only waits on 8 KB.
      mbarrier_arrive_expect_tx(bar_x0, 8192);
      tma_load_4d(sCx, &tmap_x, bar_x0, d_base, h, ch_x * kChunkSize, b);
      mbarrier_arrive_expect_tx(bar_x1, 8192);
      tma_load_4d(sCx + 64 * 64, &tmap_x, bar_x1, d_base, h, ch_x * kChunkSize + 64, b);
    }
  };

  auto issue_cb_tma = [&](int stage, int ch_cb, int m_blk_s, int k_strip_s) {
    if (tid == 0) {
      float* dst = reinterpret_cast<float*>(sBuf0) + stage * (64 * 32);
      uint64_t* bar = (stage == 0) ? bar_cb0 : bar_cb1;
      mbarrier_arrive_expect_tx(bar, 8192);
      tma_load_3d(dst, &tmap_CB, bar, k_strip_s * 32, m_blk_s * 64,
                  (b * nchunks + ch_cb) * ngroups + g);
    }
  };

  auto wait_cb_stage = [&](int stage) {
    if (stage == 0) {
      mbarrier_wait(bar_cb0, ph_cb0);
    } else {
      mbarrier_wait(bar_cb1, ph_cb1);
    }
  };

  auto issue_b32_tma = [&](int stage, int ch_b, int k_base_s) {
    if (tid == 0) {
      __nv_bfloat16* sB0 = sBuf0 + stage * (2 * 32 * 64);
      __nv_bfloat16* sB1 = sB0 + 32 * 64;
      uint64_t* bar = (stage == 0) ? bar_b0 : bar_b1;
      mbarrier_arrive_expect_tx(bar, 8192);
      tma_load_4d(sB0, &tmap_B, bar, 0, g, ch_b * kChunkSize + k_base_s, b);
      tma_load_4d(sB1, &tmap_B, bar, 64, g, ch_b * kChunkSize + k_base_s, b);
    }
  };

  auto wait_b_stage = [&](int stage) {
    if (stage == 0) {
      mbarrier_wait(bar_b0, ph_b0);
    } else {
      mbarrier_wait(bar_b1, ph_b1);
    }
  };

  auto load_scalars = [&](int ch_s) {
    const int64_t dtA_idx =
        ((static_cast<int64_t>(b) * nheads + h) * nchunks + ch_s) * kChunkSize + tid;
    const float dt_v = dt_proc[dtA_idx];
    const float dA_v = dA_cs[dtA_idx];
    sdt[tid] = dt_v;
    sdA[tid] = dA_v;
    s_exp_dA[tid] = exp2f(dA_v * kLog2E);
    // [-55, +55] half-range: exp(55) = 7.69e23; store +inf outside so __syncthreads_and(isfinite)
    // disables factored path on out-of-range dA or extreme-dt overflow.
    s_inv_exp_dt[tid] = (fabsf(dA_v) <= 55.0f) ? (exp2f(-dA_v * kLog2E) * dt_v) : INFINITY;
    if constexpr (kVarlen) {
      const int t_tok = ch_s * kChunkSize + tid;
      s_seq_idx[tid] = seq_idx[(t_tok < seq_len) ? t_tok : (seq_len - 1)];
    }
  };

  // Prologue: when sc == 0 and no initial_states are provided, sS_fp32 is identically zero so we
  // zero it in SMEM and skip Phase 1 on ch == 0. Otherwise TMA C[ch_start, n=0] + cp.async S_sc.
  bool c0_prefetched = false;
  if (sc == 0 && !has_init_state) {
    float4* sS_f4 = reinterpret_cast<float4*>(sS_fp32);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = tid; i < 2048; i += 128) sS_f4[i] = z4;
    load_scalars(ch_start);
    __syncthreads();
  } else {
    issue_c_tma(ch_start, 0);
    c0_prefetched = true;

    const float* S_in_base =
        S_sc + ((static_cast<int64_t>(b) * num_sc + sc) * nheads + h) * dDim * nDim;
    const int row_in = tid >> 5;      // 0..3
    const int col4 = (tid & 31) * 4;  // 0..124
#pragma unroll 4
    for (int i = 0; i < 16; ++i) {
      const int row = i * 4 + row_in;
      const int d_off = d_base + row;
      const bool valid = (d_off < dDim) && (col4 < nDim);
      cp_async_cg_16B(sS_fp32 + swizzle_s_fp32(row, col4),
                      valid ? (S_in_base + static_cast<int64_t>(d_off) * nDim + col4) : S_in_base,
                      valid ? 16 : 0);
    }
    cp_async_commit();

    load_scalars(ch_start);

    cp_async_wait_group<0>();
    __syncthreads();
  }

  for (int ch = ch_start; ch < ch_end; ++ch) {
    // Capture true chunk decay before Phase 2's optional in-place chunk pivot overwrites s_exp_dA.
    const float chunk_decay = s_exp_dA[kChunkSize - 1];
    const int32_t seq_first = kVarlen ? s_seq_idx[0] : 0;
    const int32_t seq_last = kVarlen ? s_seq_idx[kChunkSize - 1] : 0;
    const bool has_boundary = kVarlen && (seq_first != seq_last);

    // Phases 1-3 share acc0[32] (rows 0..63) and acc1[32] (rows 64..127); scoped here so
    // their register lifetime ends before Phase 4's s_acc[64] (0 B local spills).
    {
      float acc0[32];
      float acc1[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
      }

      // -----------------------------------------------------------------------
      // Phase 1: Inter-chunk Y_inter = exp(dA) * (C @ sS_fp32^T)
      // Skipped on ch == 0 when no initial_states are provided.
      // -----------------------------------------------------------------------
      if (ch > 0 || has_init_state) {
        __nv_bfloat16* sS_hi = sBuf0;
        __nv_bfloat16* sS_lo = sBuf0 + 64 * 64;

#pragma unroll 1
        for (int n_base = 0; n_base < nDim; n_base += 64) {
          if (!(n_base == 0 && c0_prefetched)) {
            issue_c_tma(ch, n_base);
          }
          if (n_base == 0) c0_prefetched = false;

          // Split sS_fp32 directly from SMEM into BF16 hi/lo while TMA C is in flight.
          const int row_in_s = tid >> 4;     // 0..7
          const int col_s = (tid & 15) * 4;  // 0..60
#pragma unroll
          for (int r0 = 0; r0 < 64; r0 += 8) {
            const int row = r0 + row_in_s;
            const int swiz = swizzle_64_elem(row, col_s);
            const float4 loaded =
                *reinterpret_cast<const float4*>(sS_fp32 + swizzle_s_fp32(row, n_base + col_s));

            const __nv_bfloat162 hi0 = __floats2bfloat162_rn(loaded.x, loaded.y);
            const __nv_bfloat162 hi1 = __floats2bfloat162_rn(loaded.z, loaded.w);
            const float2 hi0_f = __bfloat1622float2(hi0);
            const float2 hi1_f = __bfloat1622float2(hi1);
            const __nv_bfloat162 lo0 =
                __floats2bfloat162_rn(loaded.x - hi0_f.x, loaded.y - hi0_f.y);
            const __nv_bfloat162 lo1 =
                __floats2bfloat162_rn(loaded.z - hi1_f.x, loaded.w - hi1_f.y);

            *reinterpret_cast<uint2*>(sS_hi + swiz) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&hi0), *reinterpret_cast<const uint32_t*>(&hi1));
            *reinterpret_cast<uint2*>(sS_lo + swiz) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&lo0), *reinterpret_cast<const uint32_t*>(&lo1));
          }

          mbarrier_wait(bar_c, ph_c);
          fence_proxy_async_shared_cta();
          __syncthreads();

          wgmma_fence_acc(acc0);
          wgmma_fence_acc(acc1);
          wgmma_fence();
#pragma unroll
          for (int k0 = 0; k0 < 64; k0 += 16) {
            const uint64_t desc_c0 =
                make_wgmma_desc(sCx + k0, /*lbo=*/16, /*sbo=*/1024, kWgmmaSwizzle128B);
            const uint64_t desc_c1 =
                make_wgmma_desc(sCx + 64 * 64 + k0, /*lbo=*/16, /*sbo=*/1024, kWgmmaSwizzle128B);
            const uint64_t desc_s_hi =
                make_wgmma_desc(sS_hi + k0, /*lbo=*/16, /*sbo=*/1024, kWgmmaSwizzle128B);
            const uint64_t desc_s_lo =
                make_wgmma_desc(sS_lo + k0, /*lbo=*/16, /*sbo=*/1024, kWgmmaSwizzle128B);
            wgmma_m64n64k16_ss_bf16<0, 0>(acc0, desc_c0, desc_s_hi);
            wgmma_m64n64k16_ss_bf16<0, 0>(acc1, desc_c1, desc_s_hi);
            wgmma_m64n64k16_ss_bf16<0, 0>(acc0, desc_c0, desc_s_lo);
            wgmma_m64n64k16_ss_bf16<0, 0>(acc1, desc_c1, desc_s_lo);
          }
          wgmma_commit_group();
          wgmma_wait_group<0>();
          wgmma_fence_acc(acc0);
          wgmma_fence_acc(acc1);
          __syncthreads();
        }
      }

      // Overlap TMA of X[ch] (split 8 KB top + 8 KB bottom) and CB[0] with Phase 1 decay scaling.
      // When a varlen boundary chunk has non-zero initial_states, temporarily reuse sBuf0 (16 KB)
      // to stage mid-chunk C @ init_state^T before issuing CB[0] TMA into sBuf0.
      const bool defer_cb0 =
          kVarlen && has_boundary && (init_state != nullptr) && (ch > 0 || has_init_state);
      issue_x_tma(ch);
      if (!defer_cb0) {
        issue_cb_tma(0, ch, 0, 0);
      }

      if (ch > 0 || has_init_state) {
        const int r00 = row_band[0] + (lane >> 2);
        const int r01 = r00 + 8;
        const int r10 = row_band[1] + (lane >> 2);
        const int r11 = r10 + 8;
        const bool keep00 = !kVarlen || !has_boundary || (s_seq_idx[r00] == seq_first);
        const bool keep01 = !kVarlen || !has_boundary || (s_seq_idx[r01] == seq_first);
        const bool keep10 = !kVarlen || !has_boundary || (s_seq_idx[r10] == seq_first);
        const bool keep11 = !kVarlen || !has_boundary || (s_seq_idx[r11] == seq_first);
        const float w00 = keep00 ? s_exp_dA[r00] : 0.0f;
        const float w01 = keep01 ? s_exp_dA[r01] : 0.0f;
        const float w10 = keep10 ? s_exp_dA[r10] : 0.0f;
        const float w11 = keep11 ? s_exp_dA[r11] : 0.0f;
#pragma unroll
        for (int atom_n = 0; atom_n < 8; ++atom_n) {
          acc0[atom_n * 4 + 0] = keep00 ? (acc0[atom_n * 4 + 0] * w00) : 0.0f;
          acc0[atom_n * 4 + 1] = keep00 ? (acc0[atom_n * 4 + 1] * w00) : 0.0f;
          acc0[atom_n * 4 + 2] = keep01 ? (acc0[atom_n * 4 + 2] * w01) : 0.0f;
          acc0[atom_n * 4 + 3] = keep01 ? (acc0[atom_n * 4 + 3] * w01) : 0.0f;
          acc1[atom_n * 4 + 0] = keep10 ? (acc1[atom_n * 4 + 0] * w10) : 0.0f;
          acc1[atom_n * 4 + 1] = keep10 ? (acc1[atom_n * 4 + 1] * w10) : 0.0f;
          acc1[atom_n * 4 + 2] = keep11 ? (acc1[atom_n * 4 + 2] * w11) : 0.0f;
          acc1[atom_n * 4 + 3] = keep11 ? (acc1[atom_n * 4 + 3] * w11) : 0.0f;
        }
        if constexpr (kVarlen) {
          if (defer_cb0) {
            float* sInitY = reinterpret_cast<float*>(sBuf0);
            auto stage_midchunk_half = [&](float(&cur_acc)[32], int m_blk) {
              const int r_base_m = m_blk * 64;
              for (int idx = tid; idx < 64 * 64; idx += 128) {
                const int r_loc = idx >> 6;
                const int d_loc = idx & 63;
                const int row_idx = r_base_m + r_loc;
                const int32_t sr = s_seq_idx[row_idx];
                const int tr = ch * kChunkSize + row_idx;
                const int d_off = d_base + d_loc;
                float val = 0.0f;
                if (sr != seq_first && tr < seq_len && d_off < dDim && sr >= 0 && sr < num_seqs) {
                  const __nv_bfloat16* c_row =
                      C_ptr + (static_cast<int64_t>(tr) * ngroups + g) * nDim;
                  const int64_t init_off =
                      ((static_cast<int64_t>(sr) * nheads + h) * dDim + d_off) * nDim;
                  float dot = 0.0f;
                  for (int k = 0; k < nDim; ++k) {
                    dot += __bfloat162float(c_row[k]) *
                           load_state_any(init_state, init_off + k, state_dtype);
                  }
                  val = s_exp_dA[row_idx] * dot;
                }
                sInitY[idx] = val;
              }
              __syncthreads();
              const int r0_loc = warp * 16 + (lane >> 2);
              const int r1_loc = r0_loc + 8;
#pragma unroll
              for (int atom_n = 0; atom_n < 8; ++atom_n) {
                const int c_loc = atom_n * 8 + (lane & 3) * 2;
                const float2 v0 = *reinterpret_cast<const float2*>(sInitY + r0_loc * 64 + c_loc);
                const float2 v1 = *reinterpret_cast<const float2*>(sInitY + r1_loc * 64 + c_loc);
                cur_acc[atom_n * 4 + 0] += v0.x;
                cur_acc[atom_n * 4 + 1] += v0.y;
                cur_acc[atom_n * 4 + 2] += v1.x;
                cur_acc[atom_n * 4 + 3] += v1.y;
              }
              __syncthreads();
            };
            stage_midchunk_half(acc0, 0);
            stage_midchunk_half(acc1, 1);
            issue_cb_tma(0, ch, 0, 0);
          }
        }
      }

      // -----------------------------------------------------------------------
      // Phase 2: Intra-chunk Y_intra = M @ X
      //   - 2-stage TMA swizzled sCB[2] overlaps next CB strip with WGMMA
      //   - Upper-triangular warps (k0 > r_base) skip CB reads + split-BF16 ALU
      //   - Factored exp(dA_r)*(exp(-dA_c)*dt_c) via 64-bit LDS for dA_end >= -55,
      //     extended to -110 <= dA_end < -55 via one-shot in-place shifted pivot
      //     (exact IEEE expf fallback when dA_end < -110)
      //   - Double-buffered fragA[2] overlaps sub=1 M prep with sub=0 RS WGMMA
      // -----------------------------------------------------------------------
      {
        float* sCB_base = reinterpret_cast<float*>(sBuf0);
        const int r0_in = warp * 16 + (lane >> 2);
        const int r1_in = r0_in + 8;
        const float dA_end_val = sdA[kChunkSize - 1];
        bool chunk_factored = false;
        if (!has_boundary) {
          if (__syncthreads_and(isfinite(s_inv_exp_dt[tid])) != 0) {
            chunk_factored = true;
          } else if (dA_end_val >= -110.0f && dA_end_val < -55.0f && dA_end_val <= sdA[0]) {
            // One-shot in-place shifted pivot reuses s_exp_dA / s_inv_exp_dt (s_exp_dA was already
            // consumed by Phase 1 decay scaling above; chunk_decay was saved before Phase 1).
            const float piv = 0.5f * dA_end_val;
            const float dA_t = sdA[tid];
            const float e_col =
                (fabsf(piv - dA_t) <= 55.0f) ? (exp2f((piv - dA_t) * kLog2E) * sdt[tid]) : INFINITY;
            if (__syncthreads_and(isfinite(e_col)) != 0) {
              s_exp_dA[tid] = exp2f((dA_t - piv) * kLog2E);
              s_inv_exp_dt[tid] = e_col;
              __syncthreads();
              chunk_factored = true;
            }
          }
        }

        bool x_nonfinite = false;
        if constexpr (kVarlen) {
          if (has_boundary) {
            mbarrier_wait(bar_x0, ph_x0);
            mbarrier_wait(bar_x1, ph_x1);
            x_nonfinite = sCx_has_nonfinite_128x64(sCx, tid);
          }
        }

        if (kVarlen && has_boundary && x_nonfinite) {
          float* sTmpY = reinterpret_cast<float*>(sBuf1);  // 8 KB = 32 * 64 FP32 (free in Phase 2)
          auto accum_strip_isolated = [&](float(&cur_acc)[32], int m_blk, int k_strip,
                                          int cur_stage, bool is_first, bool has_next,
                                          int next_m_blk, int next_k_strip) {
            if (!is_first) __syncthreads();
            if (has_next) {
              issue_cb_tma(cur_stage ^ 1, ch, next_m_blk, next_k_strip);
            }
            wait_cb_stage(cur_stage);
            const float* sCB_cur = sCB_base + cur_stage * (64 * 32);

            for (int half_r = 0; half_r < 64; half_r += 32) {
              for (int idx = tid; idx < 32 * 64; idx += 128) {
                const int r_in = half_r + (idx >> 6);
                const int d_loc = idx & 63;
                const int row_g = m_blk * 64 + r_in;
                const float dA_r = sdA[row_g];
                const int32_t sr = s_seq_idx[row_g];
                float sum = 0.0f;
                for (int c_l = 0; c_l < 32; ++c_l) {
                  const int c_g = k_strip * 32 + c_l;
                  if (c_g > row_g || ch * kChunkSize + c_g >= seq_len) break;
                  if (s_seq_idx[c_g] == sr) {
                    const float cb_v =
                        sCB_cur[r_in * 32 + (((c_l >> 2) ^ (r_in & 7)) << 2) + (c_l & 3)];
                    const float m_v = cb_v * exp2_fast(dA_r - sdA[c_g]) * sdt[c_g];
                    const float xv = __bfloat162float(sCx[swizzle_64_elem(c_g, d_loc)]);
                    sum += m_v * xv;
                  }
                }
                sTmpY[idx] = sum;
              }
              __syncthreads();
              if ((warp >> 1) == (half_r >> 5)) {
                const int r0_sub = (warp & 1) * 16 + (lane >> 2);
                const int r1_sub = r0_sub + 8;
#pragma unroll
                for (int atom_n = 0; atom_n < 8; ++atom_n) {
                  const int c_loc = atom_n * 8 + (lane & 3) * 2;
                  const float2 v0 = *reinterpret_cast<const float2*>(sTmpY + r0_sub * 64 + c_loc);
                  const float2 v1 = *reinterpret_cast<const float2*>(sTmpY + r1_sub * 64 + c_loc);
                  cur_acc[atom_n * 4 + 0] += v0.x;
                  cur_acc[atom_n * 4 + 1] += v0.y;
                  cur_acc[atom_n * 4 + 2] += v1.x;
                  cur_acc[atom_n * 4 + 3] += v1.y;
                }
              }
              __syncthreads();
            }
          };
          accum_strip_isolated(acc0, 0, 0, 0, true, true, 0, 1);
          accum_strip_isolated(acc0, 0, 1, 1, false, true, 1, 0);
#pragma unroll 1
          for (int k_strip = 0; k_strip < 4; ++k_strip) {
            accum_strip_isolated(acc1, 1, k_strip, k_strip & 1, false, k_strip + 1 < 4, 1,
                                 k_strip + 1);
          }
        } else {
          uint32_t hi0[4], lo0[4], hi1[4], lo1[4];

          auto run_cb_strip = [&](float(&acc)[32], int m_blk, int k_strip, int cur_stage,
                                  bool is_first_phase2, bool is_first_acc, bool wait_x0,
                                  bool wait_x1, bool has_next, int next_m_blk, int next_k_strip,
                                  bool prefetch_b0) {
            if (!is_first_phase2) __syncthreads();
            if (has_next) {
              issue_cb_tma(cur_stage ^ 1, ch, next_m_blk, next_k_strip);
            } else if (prefetch_b0) {
              // sCB[0] ([16KB..24KB)) was retired by this __syncthreads(): prefetch Phase 4's
              // B[ch, 0..31] right now so it overlaps with Strip 5 AND Phase 3 Epilogue!
              issue_b32_tma(0, ch, 0);
            }
            wait_cb_stage(cur_stage);

            const float* sCB_cur = sCB_base + cur_stage * (64 * 32);
            const int r_base = m_blk * 64 + warp * 16;
            const int row0 = m_blk * 64 + r0_in;
            const int row1 = m_blk * 64 + r1_in;
            const float dA_r0 = sdA[row0];
            const float dA_r1 = sdA[row1];
            const float er0 = chunk_factored ? s_exp_dA[row0] : 0.0f;
            const float er1 = chunk_factored ? s_exp_dA[row1] : 0.0f;

            auto build_sub_frags = [&](int sub, uint32_t(&f_hi)[4], uint32_t(&f_lo)[4]) {
              const int k0 = k_strip * 32 + sub * 16;
              if (k0 > r_base) {
                f_hi[0] = f_hi[1] = f_hi[2] = f_hi[3] = 0;
                f_lo[0] = f_lo[1] = f_lo[2] = f_lo[3] = 0;
                return;
              }
              const int sc_k_base = sub * 16;
              const int c0_g = k0 + (lane & 3) * 2;
              const int c1_g = c0_g + 8;
              const int c0_l = sc_k_base + (lane & 3) * 2;
              const int c1_l = c0_l + 8;

              auto read_cb_pair = [&](int r_local, int c_local) -> float2 {
                const int swiz_c = ((c_local >> 2) ^ (r_local & 7)) << 2;
                return *reinterpret_cast<const float2*>(sCB_cur + r_local * 32 + swiz_c +
                                                        (c_local & 3));
              };
              auto split_pair = [](float2 v, uint32_t& hi_out, uint32_t& lo_out) {
                const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
                const float2 hf = __bfloat1622float2(h);
                const __nv_bfloat162 l = __floats2bfloat162_rn(v.x - hf.x, v.y - hf.y);
                hi_out = *reinterpret_cast<const uint32_t*>(&h);
                lo_out = *reinterpret_cast<const uint32_t*>(&l);
              };

              if (k0 < r_base) {
                if (chunk_factored) {
                  const float2 wc0 = *reinterpret_cast<const float2*>(s_inv_exp_dt + c0_g);
                  const float2 wc1 = *reinterpret_cast<const float2*>(s_inv_exp_dt + c1_g);
                  const float2 cb00 = read_cb_pair(r0_in, c0_l);
                  const float2 cb10 = read_cb_pair(r1_in, c0_l);
                  const float2 cb01 = read_cb_pair(r0_in, c1_l);
                  const float2 cb11 = read_cb_pair(r1_in, c1_l);
                  split_pair(make_float2(cb00.x * er0 * wc0.x, cb00.y * er0 * wc0.y), f_hi[0],
                             f_lo[0]);
                  split_pair(make_float2(cb10.x * er1 * wc0.x, cb10.y * er1 * wc0.y), f_hi[1],
                             f_lo[1]);
                  split_pair(make_float2(cb01.x * er0 * wc1.x, cb01.y * er0 * wc1.y), f_hi[2],
                             f_lo[2]);
                  split_pair(make_float2(cb11.x * er1 * wc1.x, cb11.y * er1 * wc1.y), f_hi[3],
                             f_lo[3]);
                } else {
                  auto make_full = [&](int row, float dA_r, int c_g, float2 cb) -> float2 {
                    float m0 = cb.x * exp2_fast(dA_r - sdA[c_g]) * sdt[c_g];
                    float m1 = cb.y * exp2_fast(dA_r - sdA[c_g + 1]) * sdt[c_g + 1];
                    if constexpr (kVarlen) {
                      if (has_boundary) {
                        const int32_t sr = s_seq_idx[row];
                        if (sr != s_seq_idx[c_g]) m0 = 0.0f;
                        if (sr != s_seq_idx[c_g + 1]) m1 = 0.0f;
                      }
                    }
                    return make_float2(m0, m1);
                  };
                  split_pair(make_full(row0, dA_r0, c0_g, read_cb_pair(r0_in, c0_l)), f_hi[0],
                             f_lo[0]);
                  split_pair(make_full(row1, dA_r1, c0_g, read_cb_pair(r1_in, c0_l)), f_hi[1],
                             f_lo[1]);
                  split_pair(make_full(row0, dA_r0, c1_g, read_cb_pair(r0_in, c1_l)), f_hi[2],
                             f_lo[2]);
                  split_pair(make_full(row1, dA_r1, c1_g, read_cb_pair(r1_in, c1_l)), f_hi[3],
                             f_lo[3]);
                }
              } else {
                if (chunk_factored) {
                  const float2 wc0 = *reinterpret_cast<const float2*>(s_inv_exp_dt + c0_g);
                  const float2 wc1 = *reinterpret_cast<const float2*>(s_inv_exp_dt + c1_g);
                  auto make_diag_f = [](int row, float er, int c_g, float2 wc,
                                        float2 cb) -> float2 {
                    return make_float2((c_g <= row) ? (cb.x * (er * wc.x)) : 0.0f,
                                       (c_g + 1 <= row) ? (cb.y * (er * wc.y)) : 0.0f);
                  };
                  split_pair(make_diag_f(row0, er0, c0_g, wc0, read_cb_pair(r0_in, c0_l)), f_hi[0],
                             f_lo[0]);
                  split_pair(make_diag_f(row1, er1, c0_g, wc0, read_cb_pair(r1_in, c0_l)), f_hi[1],
                             f_lo[1]);
                  split_pair(make_diag_f(row0, er0, c1_g, wc1, read_cb_pair(r0_in, c1_l)), f_hi[2],
                             f_lo[2]);
                  split_pair(make_diag_f(row1, er1, c1_g, wc1, read_cb_pair(r1_in, c1_l)), f_hi[3],
                             f_lo[3]);
                } else {
                  auto make_diag_e = [&](int row, float dA_r, int c_g, float2 cb) -> float2 {
                    float m0 = 0.0f, m1 = 0.0f;
                    if constexpr (kVarlen) {
                      const int32_t sr = s_seq_idx[row];
                      if (c_g <= row && (!has_boundary || sr == s_seq_idx[c_g])) {
                        m0 = cb.x * exp2_fast(dA_r - sdA[c_g]) * sdt[c_g];
                      }
                      if (c_g + 1 <= row && (!has_boundary || sr == s_seq_idx[c_g + 1])) {
                        m1 = cb.y * exp2_fast(dA_r - sdA[c_g + 1]) * sdt[c_g + 1];
                      }
                    } else {
                      if (c_g <= row) m0 = cb.x * exp2_fast(dA_r - sdA[c_g]) * sdt[c_g];
                      if (c_g + 1 <= row) m1 = cb.y * exp2_fast(dA_r - sdA[c_g + 1]) * sdt[c_g + 1];
                    }
                    return make_float2(m0, m1);
                  };
                  split_pair(make_diag_e(row0, dA_r0, c0_g, read_cb_pair(r0_in, c0_l)), f_hi[0],
                             f_lo[0]);
                  split_pair(make_diag_e(row1, dA_r1, c0_g, read_cb_pair(r1_in, c0_l)), f_hi[1],
                             f_lo[1]);
                  split_pair(make_diag_e(row0, dA_r0, c1_g, read_cb_pair(r0_in, c1_l)), f_hi[2],
                             f_lo[2]);
                  split_pair(make_diag_e(row1, dA_r1, c1_g, read_cb_pair(r1_in, c1_l)), f_hi[3],
                             f_lo[3]);
                }
              }
            };

            const uint64_t desc_x0 = make_wgmma_desc(sCx + (k_strip * 32) * 64, /*lbo=*/128,
                                                     /*sbo=*/1024, kWgmmaSwizzle128B);
            const uint64_t desc_x1 = make_wgmma_desc(sCx + (k_strip * 32 + 16) * 64, /*lbo=*/128,
                                                     /*sbo=*/1024, kWgmmaSwizzle128B);

            // Pipeline sub=0 with previous strip's sub=1 WGMMA (hi0/lo0 already retired by
            // wait_group<1> at previous strip end). Then drain previous strip's sub=1 before
            // overwriting hi1/lo1.
            build_sub_frags(0, hi0, lo0);
            if (wait_x0 && !(kVarlen && has_boundary)) mbarrier_wait(bar_x0, ph_x0);
            if (wait_x1 && !(kVarlen && has_boundary)) mbarrier_wait(bar_x1, ph_x1);

            wgmma_fence_reg(hi0);
            wgmma_fence_reg(lo0);
            wgmma_fence();
            wgmma_m64n64k16_rs_bf16<1>(acc, hi0, desc_x0);
            wgmma_m64n64k16_rs_bf16<1>(acc, lo0, desc_x0);
            wgmma_commit_group();

            if (!is_first_acc) wgmma_wait_group<1>();
            build_sub_frags(1, hi1, lo1);
            wgmma_fence_reg(hi1);
            wgmma_fence_reg(lo1);
            wgmma_fence();
            wgmma_m64n64k16_rs_bf16<1>(acc, hi1, desc_x1);
            wgmma_m64n64k16_rs_bf16<1>(acc, lo1, desc_x1);
            wgmma_commit_group();
            wgmma_wait_group<1>();
          };

          const bool need_b0 = (ch + 1 < ch_end) && !has_boundary;
          wgmma_fence_acc(acc0);
          run_cb_strip(acc0, 0, 0, 0, true, true, true, false, true, 0, 1, false);
          run_cb_strip(acc0, 0, 1, 1, false, false, false, false, true, 1, 0, false);
          wgmma_wait_group<0>();
          wgmma_fence_acc(acc0);

          wgmma_fence_acc(acc1);
#pragma unroll 1
          for (int k_strip = 0; k_strip < 4; ++k_strip) {
            run_cb_strip(acc1, 1, k_strip, k_strip & 1, false, (k_strip == 0), false,
                         (k_strip == 2), k_strip + 1 < 4, 1, k_strip + 1,
                         (k_strip == 3) && need_b0);
          }
          wgmma_wait_group<0>();
          wgmma_fence_acc(acc1);
        }
      }

      // -----------------------------------------------------------------------
      // Phase 3: Epilogue (+ D * X, * SiLU(z), out)
      //   - kHasZ=false: stage acc0 -> sBuf1 (8 KB, SWIZZLE_128B) -> TMA Store,
      //                  stage acc1 -> sBuf0[1] (8 KB, SWIZZLE_128B) -> TMA Store
      //                  (overlaps acc1 TMA Store with Phase 4 sw expf + step=0 sx_hi/lo)
      //   - kHasZ=true:  stage 64x64 FP32 in [24KB..40KB) (16 KB, XOR-swizzled) -> coalesced
      //                  LDG.128(z) + FP32 SiLU gate + coalesced STG.128 (zero double-rounding)
      // -----------------------------------------------------------------------
      if constexpr (!kHasZ) {
        auto stage_half_bf16 = [&](const float(&cur_acc)[32], int m_blk, __nv_bfloat16* dst_smem) {
          const int r0_local = warp * 16 + (lane >> 2);
          const int r1_local = r0_local + 8;
          const int r0_chunk = m_blk * 64 + r0_local;
          const int r1_chunk = m_blk * 64 + r1_local;
#pragma unroll
          for (int atom_n = 0; atom_n < 8; ++atom_n) {
            const int c_local = atom_n * 8 + (lane & 3) * 2;
            const int d0 = d_base + c_local;
            float d_val0 = d_scalar, d_val1 = d_scalar;
            if (D != nullptr && d_has_dDim && d0 < dDim) {
              d_val0 = __bfloat162float(D[h * dDim + d0]);
              d_val1 = __bfloat162float(D[h * dDim + d0 + 1]);
            }
            float y00 = cur_acc[atom_n * 4 + 0], y01 = cur_acc[atom_n * 4 + 1];
            float y10 = cur_acc[atom_n * 4 + 2], y11 = cur_acc[atom_n * 4 + 3];
            if (D != nullptr) {
              const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                  sCx + swizzle_64_elem(r0_chunk, c_local)));
              const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                  sCx + swizzle_64_elem(r1_chunk, c_local)));
              y00 += d_val0 * xf0.x;
              y01 += d_val1 * xf0.y;
              y10 += d_val0 * xf1.x;
              y11 += d_val1 * xf1.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(dst_smem + swizzle_64_elem(r0_local, c_local)) =
                __floats2bfloat162_rn(y00, y01);
            *reinterpret_cast<__nv_bfloat162*>(dst_smem + swizzle_64_elem(r1_local, c_local)) =
                __floats2bfloat162_rn(y10, y11);
          }
          fence_proxy_async_shared_cta();
          __syncthreads();
          if (tid == 0) {
            tma_store_4d(dst_smem, &tmap_out, d_base, h, ch * kChunkSize + m_blk * 64, b);
            tma_store_commit_group();
          }
        };

        // acc0 -> sBuf1 ([32KB..40KB)); its __syncthreads() also retires sCB[1] ([24KB..32KB)).
        stage_half_bf16(acc0, 0, sBuf1);
        // acc1 -> sBuf0[1] ([24KB..32KB)), overlapped with acc0 TMA store.
        stage_half_bf16(acc1, 1, sBuf0 + 4096);
      } else {
        // Ensure all warps have finished reading sCB[1] ([24KB..32KB)) before reusing
        // [24KB..40KB) as a 16 KB (64x64) FP32 staging buffer for exact z-gated epilogue.
        __syncthreads();
        float* sY_fp32 = reinterpret_cast<float*>(smem_raw + 24576);

        auto run_coalesced_z_half = [&](const float(&cur_acc)[32], int m_blk) {
          const int r0_local = warp * 16 + (lane >> 2);
          const int r1_local = r0_local + 8;
          const int r0_chunk = m_blk * 64 + r0_local;
          const int r1_chunk = m_blk * 64 + r1_local;
#pragma unroll
          for (int atom_n = 0; atom_n < 8; ++atom_n) {
            const int c_local = atom_n * 8 + (lane & 3) * 2;
            const int d0 = d_base + c_local;
            float d_val0 = d_scalar, d_val1 = d_scalar;
            if (D != nullptr && d_has_dDim && d0 < dDim) {
              d_val0 = __bfloat162float(D[h * dDim + d0]);
              d_val1 = __bfloat162float(D[h * dDim + d0 + 1]);
            }
            float y00 = cur_acc[atom_n * 4 + 0], y01 = cur_acc[atom_n * 4 + 1];
            float y10 = cur_acc[atom_n * 4 + 2], y11 = cur_acc[atom_n * 4 + 3];
            if (D != nullptr) {
              const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                  sCx + swizzle_64_elem(r0_chunk, c_local)));
              const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                  sCx + swizzle_64_elem(r1_chunk, c_local)));
              y00 += d_val0 * xf0.x;
              y01 += d_val1 * xf0.y;
              y10 += d_val0 * xf1.x;
              y11 += d_val1 * xf1.y;
            }
            *reinterpret_cast<float2*>(sY_fp32 + swizzle_y_fp32(r0_local, c_local)) =
                make_float2(y00, y01);
            *reinterpret_cast<float2*>(sY_fp32 + swizzle_y_fp32(r1_local, c_local)) =
                make_float2(y10, y11);
          }
          __syncthreads();

          const int r_in = tid >> 3;       // 0..15
          const int col8 = (tid & 7) * 8;  // 0..56
          const int d0 = d_base + col8;
          if (d0 < dDim) {
#pragma unroll
            for (int r0 = 0; r0 < 64; r0 += 16) {
              const int row = r0 + r_in;
              const int t = ch * kChunkSize + m_blk * 64 + row;
              if (t < seq_len) {
                const int64_t out_idx =
                    ((static_cast<int64_t>(b) * seq_len + t) * nheads + h) * dDim + d0;
                const uint4 z_u = *reinterpret_cast<const uint4*>(&z[out_idx]);
                const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&z_u);
                const float4 y_lo =
                    *reinterpret_cast<const float4*>(sY_fp32 + swizzle_y_fp32(row, col8));
                const float4 y_hi =
                    *reinterpret_cast<const float4*>(sY_fp32 + swizzle_y_fp32(row, col8 + 4));
                const float y_arr[8] = {y_lo.x, y_lo.y, y_lo.z, y_lo.w,
                                        y_hi.x, y_hi.y, y_hi.z, y_hi.w};
                uint4 out_u;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                  const float2 zf = __bfloat1622float2(z2[p]);
                  const float g0 = y_arr[p * 2 + 0] * (zf.x / (1.0f + expf(-zf.x)));
                  const float g1 = y_arr[p * 2 + 1] * (zf.y / (1.0f + expf(-zf.y)));
                  o2[p] = __floats2bfloat162_rn(g0, g1);
                }
                *reinterpret_cast<uint4*>(&out[out_idx]) = out_u;
              }
            }
          }
          if (m_blk == 0) __syncthreads();
        };

        run_coalesced_z_half(acc0, 0);
        run_coalesced_z_half(acc1, 1);
      }
    }  // end Phases 1-3 accumulator scope

    // -------------------------------------------------------------------------
    // Phase 4: Inline state update sS_fp32 = exp(dA_end) * sS_fp32 + (w * X)^T @ B
    //   - Uniform chunks (!has_boundary): fast 2-stage TMA + WGMMA path
    //   - Boundary chunks (kVarlen && has_boundary): per-segment FP32 final_state
    //     emission + trailing-segment sS_fp32 update (using 8-row tiling -> 0 B spills)
    // -------------------------------------------------------------------------
    if constexpr (kVarlen) {
      if (has_boundary) {
        if constexpr (!kHasZ) {
          if (tid == 0) tma_store_wait_group<0>();
        }
        __syncthreads();

        __nv_bfloat16* sx_hi = sBuf1;
        __nv_bfloat16* sx_lo = sBuf1 + 32 * 64;
        const int row_inside = tid >> 3;  // 0..15
        const int col = (tid & 7) * 8;    // 0..56
        const int r0_w = warp * 16 + (lane >> 2);
        const int r1_w = r0_w + 8;

        int seg_lo = 0;
        while (seg_lo < kChunkSize) {
          const int32_t seg_s = s_seq_idx[seg_lo];
          int seg_hi = seg_lo + 1;
          while (seg_hi < kChunkSize && s_seq_idx[seg_hi] == seg_s) ++seg_hi;
          const bool is_last_seg = (seg_hi == kChunkSize);
          const bool need_emit_final =
              (final_state != nullptr) && (seg_s >= 0 && seg_s < num_seqs) &&
              (!is_last_seg || (ch + 1 < ch_end && seq_idx[(ch + 1) * kChunkSize] != seg_s));
          const bool need_update_smem =
              is_last_seg && (ch + 1 < ch_end) && (seq_idx[(ch + 1) * kChunkSize] == seg_s);

          if (need_emit_final || need_update_smem) {
            const float dA_seg_end = sdA[seg_hi - 1];
            const float seg_decay = exp2_fast(dA_seg_end);
            const bool use_prev_smem = (seg_lo == 0);

            sw[tid] = (tid >= seg_lo && tid < seg_hi)
                          ? (exp2_fast(dA_seg_end - sdA[tid]) * sdt[tid])
                          : 0.0f;
            __syncthreads();

            const int step_lo = seg_lo >> 5;
            const int step_hi = (seg_hi + 31) >> 5;
            issue_b32_tma(0, ch, step_lo * 32);

            {
              float s_acc[64];
#pragma unroll
              for (int i = 0; i < 64; ++i) s_acc[i] = 0.0f;

#pragma unroll 1
              for (int step = step_lo; step < step_hi; ++step) {
                const int cur = (step - step_lo) & 1;
                const int nxt = cur ^ 1;
                const int k_base = step * 32;

                if (step + 1 < step_hi) {
                  issue_b32_tma(nxt, ch, k_base + 32);
                }

                const __nv_bfloat16* sX_cur = sCx + k_base * 64;
#pragma unroll
                for (int r0 = 0; r0 < 32; r0 += 16) {
                  const int row = r0 + row_inside;
                  const int swiz = swizzle_64_offset(row, col);
                  const int k_idx = k_base + row;
                  if (k_idx < seg_lo || k_idx >= seg_hi) {
                    *reinterpret_cast<uint4*>(sx_hi + swiz) = uint4{};
                    *reinterpret_cast<uint4*>(sx_lo + swiz) = uint4{};
                    continue;
                  }
                  const float w_val = sw[k_idx];
                  const uint4 raw = *reinterpret_cast<const uint4*>(sX_cur + swiz);
                  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&raw);

                  uint4 hi_u, lo_u;
                  __nv_bfloat162* hi2 = reinterpret_cast<__nv_bfloat162*>(&hi_u);
                  __nv_bfloat162* lo2 = reinterpret_cast<__nv_bfloat162*>(&lo_u);
#pragma unroll
                  for (int p = 0; p < 4; ++p) {
                    const float2 xf = __bfloat1622float2(x2[p]);
                    const float v0 = xf.x * w_val;
                    const float v1 = xf.y * w_val;
                    const __nv_bfloat162 h_pair = __floats2bfloat162_rn(v0, v1);
                    const float2 hf = __bfloat1622float2(h_pair);
                    hi2[p] = h_pair;
                    lo2[p] = __floats2bfloat162_rn(v0 - hf.x, v1 - hf.y);
                  }
                  *reinterpret_cast<uint4*>(sx_hi + swiz) = hi_u;
                  *reinterpret_cast<uint4*>(sx_lo + swiz) = lo_u;
                }

                wait_b_stage(cur);
                __nv_bfloat16* sB_cur = sBuf0 + cur * (2 * 32 * 64);
                if (k_base < seg_lo || k_base + 32 > seg_hi) {
#pragma unroll
                  for (int r0 = 0; r0 < 32; r0 += 16) {
                    const int row = r0 + row_inside;
                    const int k_idx = k_base + row;
                    if (k_idx < seg_lo || k_idx >= seg_hi) {
                      const int swiz = swizzle_64_offset(row, col);
                      *reinterpret_cast<uint4*>(sB_cur + swiz) = uint4{};
                      *reinterpret_cast<uint4*>(sB_cur + 32 * 64 + swiz) = uint4{};
                    }
                  }
                }
                fence_proxy_async_shared_cta();
                __syncthreads();

                wgmma_fence_acc(s_acc);
                wgmma_fence();
#pragma unroll
                for (int k0 = 0; k0 < 32; k0 += 16) {
                  const uint64_t desc_x_hi = make_wgmma_desc(sx_hi + k0 * 64, /*lbo=*/128,
                                                             /*sbo=*/1024, kWgmmaSwizzle128B);
                  const uint64_t desc_x_lo = make_wgmma_desc(sx_lo + k0 * 64, /*lbo=*/128,
                                                             /*sbo=*/1024, kWgmmaSwizzle128B);
                  const uint64_t desc_b = make_wgmma_desc(sB_cur + k0 * 64, /*lbo=*/4096,
                                                          /*sbo=*/1024, kWgmmaSwizzle128B);
                  wgmma_m64n128k16_ss_bf16<1, 1>(s_acc, desc_x_hi, desc_b);
                  wgmma_m64n128k16_ss_bf16<1, 1>(s_acc, desc_x_lo, desc_b);
                }
                wgmma_commit_group();
                wgmma_wait_group<0>();
                wgmma_fence_acc(s_acc);
                if (step + 1 < step_hi) __syncthreads();
              }

              // Merge s_acc into sS_fp32 (for seg_lo == 0 combine with incoming sS_fp32; for
              // seg_lo > 0 old sS_fp32 is dead, so overwrite sS_fp32 directly as staging buffer).
#pragma unroll
              for (int atom_n = 0; atom_n < 16; ++atom_n) {
                const int c = atom_n * 8 + (lane & 3) * 2;
                float2 s0 = make_float2(s_acc[atom_n * 4 + 0], s_acc[atom_n * 4 + 1]);
                float2 s1 = make_float2(s_acc[atom_n * 4 + 2], s_acc[atom_n * 4 + 3]);
                if (use_prev_smem) {
                  const float2 p0 =
                      *reinterpret_cast<const float2*>(sS_fp32 + swizzle_s_fp32(r0_w, c));
                  const float2 p1 =
                      *reinterpret_cast<const float2*>(sS_fp32 + swizzle_s_fp32(r1_w, c));
                  s0.x += seg_decay * p0.x;
                  s0.y += seg_decay * p0.y;
                  s1.x += seg_decay * p1.x;
                  s1.y += seg_decay * p1.y;
                }
                *reinterpret_cast<float2*>(sS_fp32 + swizzle_s_fp32(r0_w, c)) = s0;
                *reinterpret_cast<float2*>(sS_fp32 + swizzle_s_fp32(r1_w, c)) = s1;
              }
            }  // end s_acc[64] scope

            __syncthreads();
            if (tid < nDim) {
              const int64_t seq_state_base =
                  (static_cast<int64_t>(seg_s) * nheads + h) * dDim * nDim;
              for (int d_loc = 0; d_loc < 64; ++d_loc) {
                const int d_off = d_base + d_loc;
                float val = sS_fp32[swizzle_s_fp32(d_loc, tid)];
                if (!use_prev_smem && init_state != nullptr && d_off < dDim && seg_s >= 0 &&
                    seg_s < num_seqs) {
                  val += seg_decay *
                         load_state_any(init_state,
                                        seq_state_base + static_cast<int64_t>(d_off) * nDim + tid,
                                        state_dtype);
                  if (need_update_smem) {
                    sS_fp32[swizzle_s_fp32(d_loc, tid)] = val;
                  }
                }
                if (need_emit_final && d_off < dDim) {
                  store_state_any(final_state,
                                  seq_state_base + static_cast<int64_t>(d_off) * nDim + tid, val,
                                  state_dtype);
                }
              }
            }
            __syncthreads();
          }
          seg_lo = seg_hi;
        }

        if (ch + 1 < ch_end) {
          const int32_t next_ch_seq = seq_idx[(ch + 1) * kChunkSize];
          if (next_ch_seq != seq_last && tid < nDim) {
            const int64_t next_base =
                (static_cast<int64_t>(next_ch_seq) * nheads + h) * dDim * nDim;
            for (int d_loc = 0; d_loc < 64; ++d_loc) {
              const int d_off = d_base + d_loc;
              float val = 0.0f;
              if (init_state != nullptr && d_off < dDim && next_ch_seq >= 0 &&
                  next_ch_seq < num_seqs) {
                val = load_state_any(
                    init_state, next_base + static_cast<int64_t>(d_off) * nDim + tid, state_dtype);
              }
              sS_fp32[swizzle_s_fp32(d_loc, tid)] = val;
            }
          }
          __syncthreads();  // Ensure all threads finished reading sCx before C[ch+1] TMA load.
          issue_c_tma(ch + 1, 0);
          c0_prefetched = true;
          load_scalars(ch + 1);
          __syncthreads();
        }
        continue;
      }
    }

    if (ch + 1 < ch_end) {
      const float dA_end = sdA[kChunkSize - 1];
      sw[tid] = exp2_fast(dA_end - sdA[tid]) * sdt[tid];
      if constexpr (!kHasZ) {
        // Ensure acc0 TMA store finished reading sBuf1 before step=0 writes sx_hi/sx_lo.
        if (tid == 0) tma_store_wait_group<1>();
      }
      __syncthreads();

      float s_acc[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) s_acc[i] = 0.0f;

      __nv_bfloat16* sx_hi = sBuf1;
      __nv_bfloat16* sx_lo = sBuf1 + 32 * 64;
      const int row_inside = tid >> 3;  // 0..15
      const int col = (tid & 7) * 8;    // 0..56

#pragma unroll 1
      for (int step = 0; step < 4; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int k_base = step * 32;

        if (step == 1 || step == 2) {
          issue_b32_tma(nxt, ch, k_base + 32);
        }

        // Scale X[ch, k_base..k_base+31] (already in sCx) by w and split into BF16 hi/lo.
        const __nv_bfloat16* sX_cur = sCx + k_base * 64;
#pragma unroll
        for (int r0 = 0; r0 < 32; r0 += 16) {
          const int row = r0 + row_inside;
          const int swiz = swizzle_64_offset(row, col);
          const float w_val = sw[k_base + row];
          const uint4 raw = *reinterpret_cast<const uint4*>(sX_cur + swiz);
          const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&raw);

          uint4 hi_u, lo_u;
          __nv_bfloat162* hi2 = reinterpret_cast<__nv_bfloat162*>(&hi_u);
          __nv_bfloat162* lo2 = reinterpret_cast<__nv_bfloat162*>(&lo_u);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 xf = __bfloat1622float2(x2[p]);
            const float v0 = xf.x * w_val;
            const float v1 = xf.y * w_val;
            const __nv_bfloat162 h_pair = __floats2bfloat162_rn(v0, v1);
            const float2 hf = __bfloat1622float2(h_pair);
            hi2[p] = h_pair;
            lo2[p] = __floats2bfloat162_rn(v0 - hf.x, v1 - hf.y);
          }
          *reinterpret_cast<uint4*>(sx_hi + swiz) = hi_u;
          *reinterpret_cast<uint4*>(sx_lo + swiz) = lo_u;
        }

        if (step == 0) {
          // acc1 TMA store drained during sw exp2_fast + step=0 sx_hi/lo; now safe to load
          // B[32..63] into sBuf0[1] ([24KB..32KB)).
          if constexpr (!kHasZ) {
            if (tid == 0) tma_store_wait_group<0>();
          }
          issue_b32_tma(1, ch, 32);
        }

        wait_b_stage(cur);
        fence_proxy_async_shared_cta();
        __syncthreads();

        // On step == 3, all threads have finished reading sCx: prefetch C[ch+1, n=0] -> sCx
        // so it overlaps with step=3 WGMMA + sS_fp32 update + ch+1 scalar loads.
        if (step == 3) {
          issue_c_tma(ch + 1, 0);
          c0_prefetched = true;
        }

        const __nv_bfloat16* sB_cur = sBuf0 + cur * (2 * 32 * 64);
        wgmma_fence_acc(s_acc);
        wgmma_fence();
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
          const uint64_t desc_x_hi =
              make_wgmma_desc(sx_hi + k0 * 64, /*lbo=*/128, /*sbo=*/1024, kWgmmaSwizzle128B);
          const uint64_t desc_x_lo =
              make_wgmma_desc(sx_lo + k0 * 64, /*lbo=*/128, /*sbo=*/1024, kWgmmaSwizzle128B);
          const uint64_t desc_b =
              make_wgmma_desc(sB_cur + k0 * 64, /*lbo=*/4096, /*sbo=*/1024, kWgmmaSwizzle128B);
          wgmma_m64n128k16_ss_bf16<1, 1>(s_acc, desc_x_hi, desc_b);
          wgmma_m64n128k16_ss_bf16<1, 1>(s_acc, desc_x_lo, desc_b);
        }
        wgmma_commit_group();
        wgmma_wait_group<0>();
        wgmma_fence_acc(s_acc);
        if (step + 1 < 4) __syncthreads();
      }

      // Direct register -> XOR-swizzled sS_fp32 SMEM update (zero bank conflicts, zero L1/L2).
      const int r0 = warp * 16 + (lane >> 2);
      const int r1 = r0 + 8;
#pragma unroll
      for (int atom_n = 0; atom_n < 16; ++atom_n) {
        const int c = atom_n * 8 + (lane & 3) * 2;
        float2 s0 = *reinterpret_cast<const float2*>(sS_fp32 + swizzle_s_fp32(r0, c));
        s0.x = chunk_decay * s0.x + s_acc[atom_n * 4 + 0];
        s0.y = chunk_decay * s0.y + s_acc[atom_n * 4 + 1];
        *reinterpret_cast<float2*>(sS_fp32 + swizzle_s_fp32(r0, c)) = s0;

        float2 s1 = *reinterpret_cast<const float2*>(sS_fp32 + swizzle_s_fp32(r1, c));
        s1.x = chunk_decay * s1.x + s_acc[atom_n * 4 + 2];
        s1.y = chunk_decay * s1.y + s_acc[atom_n * 4 + 3];
        *reinterpret_cast<float2*>(sS_fp32 + swizzle_s_fp32(r1, c)) = s1;
      }

      if constexpr (kVarlen) {
        const int32_t next_ch_seq = seq_idx[(ch + 1) * kChunkSize];
        if (next_ch_seq != seq_last) {
          __syncthreads();
          if (tid < nDim) {
            const int64_t cur_seq_base =
                (static_cast<int64_t>(seq_last) * nheads + h) * dDim * nDim;
            const int64_t next_seq_base =
                (static_cast<int64_t>(next_ch_seq) * nheads + h) * dDim * nDim;
            for (int d_loc = 0; d_loc < 64; ++d_loc) {
              const int d_off = d_base + d_loc;
              if (final_state != nullptr && d_off < dDim && seq_last >= 0 && seq_last < num_seqs) {
                store_state_any(final_state,
                                cur_seq_base + static_cast<int64_t>(d_off) * nDim + tid,
                                sS_fp32[swizzle_s_fp32(d_loc, tid)], state_dtype);
              }
              float next_val = 0.0f;
              if (init_state != nullptr && d_off < dDim && next_ch_seq >= 0 &&
                  next_ch_seq < num_seqs) {
                next_val = load_state_any(init_state,
                                          next_seq_base + static_cast<int64_t>(d_off) * nDim + tid,
                                          state_dtype);
              }
              sS_fp32[swizzle_s_fp32(d_loc, tid)] = next_val;
            }
          }
        }
      }

      load_scalars(ch + 1);
      __syncthreads();
    } else {
      if constexpr (!kHasZ) {
        if (tid == 0) tma_store_wait_group<0>();
      }
    }
  }
}

inline cudaError_t launch_super_chunk_scan(
    const __nv_bfloat16* x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* B,  // [batch, seq_len, ngroups, nDim]
    const __nv_bfloat16* C,  // [batch, seq_len, ngroups, nDim]
    const float* CB,         // [batch, nchunks, ngroups, 128, 128]
    const float* dt_proc,    // [batch, nheads, nchunks, 128]
    const float* dA_cs,      // [batch, nheads, nchunks, 128]
    const float* S_sc,       // [batch, num_sc, nheads, dDim, nDim] (read-only)
    const __nv_bfloat16* D,  // [nheads] or [nheads, dDim] or nullptr
    bool d_has_dDim,
    const __nv_bfloat16* z,  // [batch, seq_len, nheads, dDim] or nullptr
    int batch, int seq_len, int nchunks, int num_sc, int nheads, int ngroups, int dDim, int nDim,
    __nv_bfloat16* out,  // [batch, seq_len, nheads, dDim]
    cudaStream_t stream, bool has_init_state = true, const int32_t* seq_idx = nullptr,
    const void* init_state = nullptr, void* final_state = nullptr, int num_seqs = 0,
    StateDtype state_dtype = StateDtype::kFP32) {
  const bool valid =
      (num_sc >= 1) && (num_sc <= nchunks) && (nDim <= 128) && (dDim % 8 == 0) && (nDim % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(x) % 16 == 0) && (reinterpret_cast<uintptr_t>(B) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(C) % 16 == 0) && (reinterpret_cast<uintptr_t>(S_sc) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(CB) % 16 == 0) && (reinterpret_cast<uintptr_t>(out) % 16 == 0) &&
      (z == nullptr || reinterpret_cast<uintptr_t>(z) % 16 == 0);
  if (!valid) {
    return cudaErrorInvalidValue;
  }

  // Encode Hopper TMA descriptors. X and out are accessed once per head (L2_PROMOTION_NONE);
  // B, C, and CB are reused across all heads in each group (L2_PROMOTION_L2_256B).
  CUtensorMap tmap_x, tmap_B, tmap_C, tmap_CB, tmap_out;
  if (make_tmap_4d_bf16(&tmap_x, const_cast<__nv_bfloat16*>(x), dDim, nheads, seq_len, batch, 64,
                        64, CU_TENSOR_MAP_L2_PROMOTION_NONE) != CUDA_SUCCESS) {
    return cudaErrorInvalidValue;
  }
  if (make_tmap_4d_bf16(&tmap_B, const_cast<__nv_bfloat16*>(B), nDim, ngroups, seq_len, batch, 64,
                        32, CU_TENSOR_MAP_L2_PROMOTION_L2_256B) != CUDA_SUCCESS) {
    return cudaErrorInvalidValue;
  }
  if (make_tmap_4d_bf16(&tmap_C, const_cast<__nv_bfloat16*>(C), nDim, ngroups, seq_len, batch, 64,
                        128, CU_TENSOR_MAP_L2_PROMOTION_L2_256B) != CUDA_SUCCESS) {
    return cudaErrorInvalidValue;
  }
  if (make_tmap_3d_cb(&tmap_CB, const_cast<float*>(CB),
                      static_cast<uint64_t>(batch) * nchunks * ngroups) != CUDA_SUCCESS) {
    return cudaErrorInvalidValue;
  }
  if (z == nullptr) {
    if (make_tmap_4d_bf16(&tmap_out, out, dDim, nheads, seq_len, batch, 64, 64,
                          CU_TENSOR_MAP_L2_PROMOTION_NONE) != CUDA_SUCCESS) {
      return cudaErrorInvalidValue;
    }
  } else {
    tmap_out = tmap_x;  // unused when kHasZ == true
  }

  const int ndTiles = (dDim + 63) / 64;
  dim3 grid(nheads * ndTiles, num_sc, batch);
  dim3 block(128);

  constexpr int kSmemBytes = 76416;  // 74.625 KB (+1 KB reserved = 77,440 B -> 3 CTAs/SM <= 228 KB)
  if (seq_idx != nullptr) {
    if (z != nullptr) {
      cudaError_t attr_err = ensure_dynamic_smem<super_chunk_scan_kernel<true, true>>(kSmemBytes);
      if (attr_err != cudaSuccess) return attr_err;
      super_chunk_scan_kernel<true, true><<<grid, block, kSmemBytes, stream>>>(
          tmap_x, tmap_B, tmap_C, tmap_CB, tmap_out, dt_proc, dA_cs, S_sc, D, d_has_dDim, z,
          seq_len, nchunks, ngroups, dDim, ndTiles, nDim, has_init_state, out, C, seq_idx,
          init_state, final_state, num_seqs, state_dtype);
    } else {
      cudaError_t attr_err = ensure_dynamic_smem<super_chunk_scan_kernel<false, true>>(kSmemBytes);
      if (attr_err != cudaSuccess) return attr_err;
      super_chunk_scan_kernel<false, true><<<grid, block, kSmemBytes, stream>>>(
          tmap_x, tmap_B, tmap_C, tmap_CB, tmap_out, dt_proc, dA_cs, S_sc, D, d_has_dDim, z,
          seq_len, nchunks, ngroups, dDim, ndTiles, nDim, has_init_state, out, C, seq_idx,
          init_state, final_state, num_seqs, state_dtype);
    }
    return cudaGetLastError();
  }

  if (z != nullptr) {
    cudaError_t attr_err = ensure_dynamic_smem<super_chunk_scan_kernel<true, false>>(kSmemBytes);
    if (attr_err != cudaSuccess) return attr_err;
    super_chunk_scan_kernel<true, false><<<grid, block, kSmemBytes, stream>>>(
        tmap_x, tmap_B, tmap_C, tmap_CB, tmap_out, dt_proc, dA_cs, S_sc, D, d_has_dDim, z, seq_len,
        nchunks, ngroups, dDim, ndTiles, nDim, has_init_state, out);
  } else {
    cudaError_t attr_err = ensure_dynamic_smem<super_chunk_scan_kernel<false, false>>(kSmemBytes);
    if (attr_err != cudaSuccess) return attr_err;
    super_chunk_scan_kernel<false, false><<<grid, block, kSmemBytes, stream>>>(
        tmap_x, tmap_B, tmap_C, tmap_CB, tmap_out, dt_proc, dA_cs, S_sc, D, d_has_dDim, z, seq_len,
        nchunks, ngroups, dDim, ndTiles, nDim, has_init_state, out);
  }
  return cudaGetLastError();
}

}  // namespace flashinfer::sm90_ssd_combined
