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

__global__ void chunk_cumsum_kernel(const float* __restrict__ dt,       // [batch, seq_len, nheads]
                                    const float* __restrict__ A,        // [nheads]
                                    const float* __restrict__ dt_bias,  // [nheads] or nullptr
                                    int seq_len, bool dt_softplus, float dt_min, float dt_max,
                                    float* __restrict__ dt_proc,  // [batch, nheads, nchunks, 128]
                                    float* __restrict__ dA_cs     // [batch, nheads, nchunks, 128]
) {
  __shared__ float s_mem[kChunkSize / kWarpSize];

  const int nheads = gridDim.y, nchunks = gridDim.x;
  const int b = blockIdx.z, h = blockIdx.y, ch = blockIdx.x;

  const int tid = threadIdx.x;
  const int warp = tid / kWarpSize, lane = tid % kWarpSize;
  const int t = ch * kChunkSize + tid;

  const float* dt_base = dt + static_cast<int64_t>(b) * seq_len * nheads;

  float dt_val = 0.0f;
  float dA = 0.0f;

  if (t < seq_len) {
    dt_val = dt_base[static_cast<int64_t>(t) * nheads + h];
    if (dt_bias != nullptr) {
      dt_val += dt_bias[h];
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

inline cudaError_t launch_chunk_cumsum(const float* dt,       // [batch, seq_len, nheads]
                                       const float* A,        // [nheads]
                                       const float* dt_bias,  // [nheads] or nullptr
                                       bool dt_softplus, float dt_min, float dt_max, int batch,
                                       int seq_len, int nchunks, int nheads,
                                       float* dt_proc,  // [batch, nheads, nchunks, 128]
                                       float* dA_cs,    // [batch, nheads, nchunks, 128]
                                       cudaStream_t stream) {
  dim3 grid(nchunks, nheads, batch);
  dim3 block(kChunkSize);

  chunk_cumsum_kernel<<<grid, block, 0, stream>>>(dt, A, dt_bias, seq_len, dt_softplus, dt_min,
                                                  dt_max, dt_proc, dA_cs);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 1b (K1): chunk_state
// ---------------------------------------------------------------------------

__global__ void chunk_state_kernel(
    const __nv_bfloat16* __restrict__ x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* __restrict__ B,  // [batch, seq_len, ngroups, nDim]
    const float* __restrict__ dt_proc,    // [batch, nheads, nchunks, 128]
    const float* __restrict__ dA_cs,      // [batch, nheads, nchunks, 128]
    int seq_len, int ngroups, int dDim, int nDim,
    float* __restrict__ S_local  // [batch, nchunks, nheads, dDim, nDim]
) {
  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sx = smem;                      // [kChunkSize, dDim]
  __nv_bfloat16* sB = smem + kChunkSize * dDim;  // [kChunkSize, nDim]

  __shared__ float sw[kChunkSize];

  const int nheads = gridDim.y, nchunks = gridDim.x;
  const int b = blockIdx.z, h = blockIdx.y, ch = blockIdx.x;
  const int g = h / (nheads / ngroups);
  const int tid = threadIdx.x;

  const __nv_bfloat16* x_base = x + static_cast<int64_t>(b) * seq_len * nheads * dDim;
  const __nv_bfloat16* B_base = B + static_cast<int64_t>(b) * seq_len * ngroups * nDim;

  for (int i = tid; i < kChunkSize * dDim; i += blockDim.x) {
    const int local_t = i / dDim;
    const int d = i % dDim;
    const int t = ch * kChunkSize + local_t;

    sx[i] = (t < seq_len) ? x_base[(static_cast<int64_t>(t) * nheads + h) * dDim + d]
                          : __float2bfloat16(0.0f);
  }

  for (int i = tid; i < kChunkSize * nDim; i += blockDim.x) {
    const int local_t = i / nDim;
    const int n = i % nDim;
    const int t = ch * kChunkSize + local_t;

    sB[i] = (t < seq_len) ? B_base[(static_cast<int64_t>(t) * ngroups + g) * nDim + n]
                          : __float2bfloat16(0.0f);
  }

  if (tid < kChunkSize) {
    const int64_t base_idx = ((static_cast<int64_t>(b) * nheads + h) * nchunks + ch) * kChunkSize;
    const float dt = dt_proc[base_idx + tid];
    const float dA_end = dA_cs[base_idx + kChunkSize - 1];
    const float dA = dA_cs[base_idx + tid];

    sw[tid] = expf(fminf(dA_end - dA, 0.0f)) * dt;
  }

  __syncthreads();

  float* out_base = S_local + ((static_cast<int64_t>(b) * nchunks + ch) * nheads + h) * dDim * nDim;

  for (int i = tid; i < dDim * nDim; i += blockDim.x) {
    const int row = i / nDim;
    const int col = i % nDim;

    float sum = 0.0f;
    for (int j = 0; j < kChunkSize; ++j) {
      sum += __bfloat162float(sx[j * dDim + row]) * sw[j] * __bfloat162float(sB[j * nDim + col]);
    }
    out_base[row * nDim + col] = sum;
  }
}

template <bool kFuseCumsum>
__global__ void __launch_bounds__(128, 4) chunk_state_tc_kernel(
    const __nv_bfloat16* __restrict__ x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* __restrict__ B,  // [batch, seq_len, ngroups, nDim]
    const float* __restrict__ dt,         // [batch, seq_len, nheads] (used iff kFuseCumsum)
    const float* __restrict__ A,          // [nheads] (used iff kFuseCumsum)
    const float* __restrict__ dt_bias,    // [nheads] or nullptr (used iff kFuseCumsum)
    bool dt_softplus, float dt_min, float dt_max,
    float* __restrict__ dt_proc,  // [batch, nheads, nchunks, 128] (out if kFuseCumsum else in)
    float* __restrict__ dA_cs,    // [batch, nheads, nchunks, 128] (out if kFuseCumsum else in)
    int seq_len, int ngroups, int dDim, int ndTiles, int nDim, int nnTiles,
    float* __restrict__ S_local  // [batch, nchunks, nheads, dDim, nDim]
) {
  // CTA (1 warpgroup = 128 threads) computes a [64, 128] tile of S_local via wgmma.m64n128k16.
  // Place 1024B-aligned SWIZZLE_128B buffers first (each [64, 64] strip is 8192 B = 8 * 1024 B,
  // so zero padding waste and SMEM address bits[9:7] == 000 for base_offset == 0).
  __shared__ __align__(1024) __nv_bfloat16 sx_hi[64 * 64];
  __shared__ __align__(1024) __nv_bfloat16 sx_lo[64 * 64];
  __shared__ __align__(1024) __nv_bfloat16 sB[2][64 * 64];
  __shared__ __align__(16) float sw[kChunkSize];
  __shared__ float s_warp_cs[kChunkSize / kWarpSize];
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
    const float* dt_base = dt + static_cast<int64_t>(b) * seq_len * nheads;
    float dt_val = 0.0f;
    float dA = 0.0f;
    if (t < seq_len) {
      dt_val = dt_base[static_cast<int64_t>(t) * nheads + h];
      if (dt_bias != nullptr) {
        dt_val += dt_bias[h];
      }
      if (dt_softplus) {
        dt_val = fmaxf(dt_val, 0.0f) + log1pf(expf(-fabsf(dt_val)));
      }
      dt_val = fminf(fmaxf(dt_val, dt_min), dt_max);
      dA = fmaxf(dt_val * A[h], -110.0f);
    }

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
    sw[tid] = expf(fminf(s_dA_end - dA, 0.0f)) * dt_val;
  } else {
    const float dA_end = dA_cs[delta_idx + kChunkSize - 1];
    sw[tid] = expf(fminf(dA_end - dA_cs[delta_idx + tid], 0.0f)) * dt_proc[delta_idx + tid];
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
      const int64_t b_row_off = (static_cast<int64_t>(t) * ngroups + g) * nDim;

      const int n_col0 = n_base + col;
      const bool valid_b0 = (t < seq_len) && (n_col0 < nDim);
      cp_async_cg_16B(sB[0] + swiz, valid_b0 ? (B_base + b_row_off + n_col0) : B_base,
                      valid_b0 ? 16 : 0);

      const int n_col1 = n_base + 64 + col;
      const bool valid_b1 = (t < seq_len) && (n_col1 < nDim);
      cp_async_cg_16B(sB[1] + swiz, valid_b1 ? (B_base + b_row_off + n_col1) : B_base,
                      valid_b1 ? 16 : 0);
    }
    cp_async_commit();

#pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 16) {
      const int row = r0 + row_inside;
      const int swiz = swizzle_64_offset(row, col);

      const int t = ch * kChunkSize + k_base + row;
      const int d_col = d_base + col;

      const bool valid_x = (t < seq_len) && (d_col < dDim);
      const __nv_bfloat16* g_x =
          valid_x ? x_base + (static_cast<int64_t>(t) * nheads + h) * dDim + d_col : x_base;

      const uint4 loaded = valid_x ? reinterpret_cast<const uint4*>(g_x)[0] : uint4{};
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

__global__ void __launch_bounds__(128, 3) super_chunk_state_kernel(
    const __nv_bfloat16* __restrict__ x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* __restrict__ B,  // [batch, seq_len, ngroups, nDim]
    const float* __restrict__ dt,         // [batch, seq_len, nheads]
    const float* __restrict__ A,          // [nheads]
    const float* __restrict__ dt_bias,    // [nheads] or nullptr
    bool dt_softplus, float dt_min, float dt_max,
    float* __restrict__ dt_proc,  // [batch, nheads, nchunks, 128]
    float* __restrict__ dA_cs,    // [batch, nheads, nchunks, 128]
    int seq_len, int nchunks, int ngroups, int dDim, int ndTiles, int nDim, int nnTiles,
    float* __restrict__ S_sc,      // [batch, num_sc, nheads, dDim, nDim]
    float* __restrict__ dA_sc_end  // [batch, nheads, num_sc]
) {
  // Zero static SMEM so `smem_raw` starts at address 0x0 (guaranteed 1024B-aligned for
  // SWIZZLE_128B WGMMA descriptors with base_offset == 0).
  // Layout (66,560 B total; 3 CTAs/SM = 199,680 B <= 228 KB Hopper max SMEM):
  //   [ 0 KB,  8 KB): sx_hi[64 * 64]          (SWIZZLE_128B)
  //   [ 8 KB, 16 KB): sx_lo[64 * 64]          (SWIZZLE_128B)
  //   [16 KB, 48 KB): sB[2][2][64 * 64]       (2-stage cp.async, SWIZZLE_128B, LBO = 8192 B)
  //   [48 KB, 64 KB): sx_raw[2][64 * 64]      (2-stage cp.async, linear 16B-aligned)
  //   [64 KB, 65 KB): sw[128], s_warp_cs[4], s_dA_end
  extern __shared__ char smem_raw[];
  __nv_bfloat16* sx_hi = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
  __nv_bfloat16* sx_lo = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
  __nv_bfloat16* sB_base = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
  __nv_bfloat16* sx_raw_base = reinterpret_cast<__nv_bfloat16*>(smem_raw + 49152);
  float* sw = reinterpret_cast<float*>(smem_raw + 65536);
  float* s_warp_cs = sw + kChunkSize;
  float* s_dA_end = s_warp_cs + (kChunkSize / kWarpSize);

  const int tiles_per_head = ndTiles * nnTiles;
  const int num_sc = gridDim.x, nheads = gridDim.y / tiles_per_head;
  const int sc = blockIdx.x, h = blockIdx.y / tiles_per_head, tile_id = blockIdx.y % tiles_per_head,
            b = blockIdx.z;
  const int d_tile = tile_id / nnTiles, n_tile = tile_id % nnTiles;
  const int d_base = d_tile * 64, n_base = n_tile * 128;
  const int g = h / (nheads / ngroups);

  const int tid = threadIdx.x;
  const int warp = tid / kWarpSize, lane = tid % kWarpSize;
  const int row_inside = tid / 8;
  const int col = (tid % 8) * 8;

  const float* dt_base = dt + static_cast<int64_t>(b) * seq_len * nheads;
  const float A_h = A[h];
  const float dt_bias_h = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;
  const __nv_bfloat16* B_base = B + static_cast<int64_t>(b) * seq_len * ngroups * nDim;
  const __nv_bfloat16* x_base = x + static_cast<int64_t>(b) * seq_len * nheads * dDim;

  int ch_start, ch_end;
  super_chunk_range(sc, nchunks, num_sc, ch_start, ch_end);
  const int total_steps = (ch_end - ch_start) * 2;

  auto issue_step_load = [&](int stage, int step_idx) {
    const int ch = ch_start + (step_idx >> 1);
    const int k_base = (step_idx & 1) * 64;
    __nv_bfloat16* sB0 = sB_base + stage * (2 * 64 * 64);
    __nv_bfloat16* sB1 = sB0 + 64 * 64;
    __nv_bfloat16* sx_raw = sx_raw_base + stage * (64 * 64);

    const int n_col0 = n_base + col;
    const int n_col1 = n_base + 64 + col;
    const int d_col = d_base + col;

#pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 16) {
      const int row = r0 + row_inside;
      const int swiz = swizzle_64_offset(row, col);
      const int t = ch * kChunkSize + k_base + row;
      const int64_t b_row_off = (static_cast<int64_t>(t) * ngroups + g) * nDim;

      const bool valid_b0 = (t < seq_len) && (n_col0 < nDim);
      cp_async_cg_16B(sB0 + swiz, valid_b0 ? (B_base + b_row_off + n_col0) : B_base,
                      valid_b0 ? 16 : 0);

      const bool valid_b1 = (t < seq_len) && (n_col1 < nDim);
      cp_async_cg_16B(sB1 + swiz, valid_b1 ? (B_base + b_row_off + n_col1) : B_base,
                      valid_b1 ? 16 : 0);

      const bool valid_x = (t < seq_len) && (d_col < dDim);
      const __nv_bfloat16* g_x =
          valid_x ? x_base + (static_cast<int64_t>(t) * nheads + h) * dDim + d_col : x_base;
      cp_async_cg_16B(sx_raw + row * 64 + col, g_x, valid_x ? 16 : 0);
    }
    cp_async_commit();
  };

  // Prologue: prefetch first half-chunk (B + raw x) before dt/dA cumsum so its global
  // latency overlaps with the first chunk's prefix sum.
  issue_step_load(0, 0);

  float acc[64] = {};
  float dA_sc = 0.0f;

  for (int step = 0; step < total_steps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const int ch = ch_start + (step >> 1);
    const int k_base = (step & 1) * 64;

    if (step + 1 < total_steps) {
      issue_step_load(nxt, step + 1);
    }

    if (k_base == 0) {
      const int64_t delta_idx =
          ((static_cast<int64_t>(b) * nheads + h) * nchunks + ch) * kChunkSize;
      const int t = ch * kChunkSize + tid;
      float dt_val = 0.0f;
      float dA = 0.0f;
      if (t < seq_len) {
        dt_val = dt_base[static_cast<int64_t>(t) * nheads + h];
        if (dt_bias != nullptr) {
          dt_val += dt_bias_h;
        }
        if (dt_softplus) {
          dt_val = fmaxf(dt_val, 0.0f) + log1pf(expf(-fabsf(dt_val)));
        }
        dt_val = fminf(fmaxf(dt_val, dt_min), dt_max);
        dA = fmaxf(dt_val * A_h, -110.0f);
      }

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
        *s_dA_end = dA;
      }
      __syncthreads();

      const float dA_end = *s_dA_end;
      sw[tid] = expf(fminf(dA_end - dA, 0.0f)) * dt_val;

      const float chunk_dA = fminf(dA_end, 0.0f);
      if (ch > ch_start) {
        const float decay = expf(chunk_dA);
#pragma unroll
        for (int i = 0; i < 64; ++i) {
          acc[i] *= decay;
        }
      }
      dA_sc += chunk_dA;
      __syncthreads();
    }

    if (step + 1 < total_steps) {
      cp_async_wait_group<1>();
    } else {
      cp_async_wait_group<0>();
    }

    // Each thread converts the exact 4 rows it cp_async'd into sx_raw[cur] (no extra barrier
    // needed before reading sx_raw[cur]), packing split-BF16 outputs as 128-bit STS.128 stores.
    const __nv_bfloat16* sx_raw_cur = sx_raw_base + cur * (64 * 64);
#pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 16) {
      const int row = r0 + row_inside;
      const int swiz = swizzle_64_offset(row, col);

      const uint4 loaded = *reinterpret_cast<const uint4*>(sx_raw_cur + row * 64 + col);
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

    const __nv_bfloat16* sB_cur = sB_base + cur * (2 * 64 * 64);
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
    wgmma_wait_group<0>();
    wgmma_fence_acc(acc);

    if (step + 1 < total_steps) __syncthreads();
  }

  float* out_base = S_sc + ((static_cast<int64_t>(b) * num_sc + sc) * nheads + h) * dDim * nDim;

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
  const bool use_tc =
      (dDim % 8 == 0) && (nDim % 8 == 0) && (reinterpret_cast<uintptr_t>(x) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(B) % 16 == 0) && (reinterpret_cast<uintptr_t>(S_local) % 8 == 0);
  if (!use_tc) {
    dim3 grid(nchunks, nheads, batch);
    dim3 block(256);

    const int smem_bytes = kChunkSize * (dDim + nDim) * static_cast<int>(sizeof(__nv_bfloat16));
    const int static_smem_bytes = kChunkSize * static_cast<int>(sizeof(float));
    cudaError_t attr_err = ensure_dynamic_smem<chunk_state_kernel>(smem_bytes, static_smem_bytes);
    if (attr_err != cudaSuccess) return attr_err;

    chunk_state_kernel<<<grid, block, smem_bytes, stream>>>(x, B, dt_proc, dA_cs, seq_len, ngroups,
                                                            dDim, nDim, S_local);
  } else {
    const int ndTiles = (dDim + 63) / 64;
    const int nnTiles = (nDim + 127) / 128;
    dim3 grid(nchunks, nheads * ndTiles * nnTiles, batch);
    dim3 block(128);

    chunk_state_tc_kernel<false><<<grid, block, 0, stream>>>(
        x, B, nullptr, nullptr, nullptr, false, 0.0f, 0.0f, const_cast<float*>(dt_proc),
        const_cast<float*>(dA_cs), seq_len, ngroups, dDim, ndTiles, nDim, nnTiles, S_local);
  }
  return cudaGetLastError();
}

inline cudaError_t launch_chunk_cumsum_state(
    const __nv_bfloat16* x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* B,  // [batch, seq_len, ngroups, nDim]
    const float* dt,         // [batch, seq_len, nheads]
    const float* A,          // [nheads]
    const float* dt_bias,    // [nheads] or nullptr
    bool dt_softplus, float dt_min, float dt_max, int batch, int seq_len, int nchunks, int nheads,
    int ngroups, int dDim, int nDim,
    float* dt_proc,  // [batch, nheads, nchunks, 128]
    float* dA_cs,    // [batch, nheads, nchunks, 128]
    float* S_local,  // [batch, nchunks, nheads, dDim, nDim]
    cudaStream_t stream) {
  const bool use_tc =
      (dDim % 8 == 0) && (nDim % 8 == 0) && (reinterpret_cast<uintptr_t>(x) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(B) % 16 == 0) && (reinterpret_cast<uintptr_t>(S_local) % 8 == 0);
  if (!use_tc) {
    cudaError_t err = launch_chunk_cumsum(dt, A, dt_bias, dt_softplus, dt_min, dt_max, batch,
                                          seq_len, nchunks, nheads, dt_proc, dA_cs, stream);
    if (err != cudaSuccess) return err;
    return launch_chunk_state(x, B, dt_proc, dA_cs, batch, seq_len, nchunks, nheads, ngroups, dDim,
                              nDim, S_local, stream);
  }
  const int ndTiles = (dDim + 63) / 64;
  const int nnTiles = (nDim + 127) / 128;
  dim3 grid(nchunks, nheads * ndTiles * nnTiles, batch);
  dim3 block(128);

  chunk_state_tc_kernel<true><<<grid, block, 0, stream>>>(x, B, dt, A, dt_bias, dt_softplus, dt_min,
                                                          dt_max, dt_proc, dA_cs, seq_len, ngroups,
                                                          dDim, ndTiles, nDim, nnTiles, S_local);
  return cudaGetLastError();
}

inline cudaError_t launch_super_chunk_state(
    const __nv_bfloat16* x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* B,  // [batch, seq_len, ngroups, nDim]
    const float* dt,         // [batch, seq_len, nheads]
    const float* A,          // [nheads]
    const float* dt_bias,    // [nheads] or nullptr
    bool dt_softplus, float dt_min, float dt_max, int batch, int seq_len, int nchunks, int num_sc,
    int nheads, int ngroups, int dDim, int nDim,
    float* dt_proc,    // [batch, nheads, nchunks, 128]
    float* dA_cs,      // [batch, nheads, nchunks, 128]
    float* S_sc,       // [batch, num_sc, nheads, dDim, nDim]
    float* dA_sc_end,  // [batch, nheads, num_sc]
    cudaStream_t stream) {
  const bool valid = (num_sc >= 1) && (num_sc <= nchunks) && (dDim % 8 == 0) && (nDim % 8 == 0) &&
                     (reinterpret_cast<uintptr_t>(x) % 16 == 0) &&
                     (reinterpret_cast<uintptr_t>(B) % 16 == 0) &&
                     (reinterpret_cast<uintptr_t>(S_sc) % 8 == 0);
  if (!valid) {
    return cudaErrorInvalidValue;
  }
  const int ndTiles = (dDim + 63) / 64;
  const int nnTiles = (nDim + 127) / 128;
  dim3 grid(num_sc, nheads * ndTiles * nnTiles, batch);
  dim3 block(128);

  constexpr int kSmemBytes = 66560;  // 65 KB (sx_hi/lo + 2-stage sB/sx_raw + sw/s_warp_cs/s_dA_end)
  cudaError_t attr_err = ensure_dynamic_smem<super_chunk_state_kernel>(kSmemBytes);
  if (attr_err != cudaSuccess) return attr_err;

  super_chunk_state_kernel<<<grid, block, kSmemBytes, stream>>>(
      x, B, dt, A, dt_bias, dt_softplus, dt_min, dt_max, dt_proc, dA_cs, seq_len, nchunks, ngroups,
      dDim, ndTiles, nDim, nnTiles, S_sc, dA_sc_end);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 2 (K2): pass_state
// ---------------------------------------------------------------------------

__global__ void pass_state_kernel(
    const float* S_local,                  // [batch, nchunks, nheads, dDim, nDim]
    const float* __restrict__ dA_cs,       // [batch, nheads, nchunks, dA_stride]
    const float* __restrict__ init_state,  // [batch, nheads, dDim, nDim] or nullptr
    int nchunks, int dA_stride, int dDim, int nDim,
    float* S_in,                     // [batch, nchunks, nheads, dDim, nDim] (may alias S_local)
    float* __restrict__ final_state  // [batch, nheads, dDim, nDim]
) {
  constexpr int kMaxCachedChunks = 256;
  __shared__ float s_decay[kMaxCachedChunks];

  const int nheads = gridDim.y;
  const int b = blockIdx.z, h = blockIdx.y;

  const int64_t da_head_base = (static_cast<int64_t>(b) * nheads + h) * nchunks;
  const int cached_chunks = (nchunks < kMaxCachedChunks) ? nchunks : kMaxCachedChunks;
  for (int c = threadIdx.x; c < cached_chunks; c += blockDim.x) {
    const int64_t da_idx = (da_head_base + c) * dA_stride + (dA_stride - 1);
    s_decay[c] = expf(fminf(dA_cs[da_idx], 0.0f));
  }
  __syncthreads();

  const int state_elems = dDim * nDim;
  const int local_e_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_e_idx >= state_elems) return;

  const int64_t e_idx = (static_cast<int64_t>(b) * nheads + h) * state_elems + local_e_idx;
  float running = (init_state != nullptr) ? init_state[e_idx] : 0.0f;

  const int64_t chunk_stride = static_cast<int64_t>(nheads) * state_elems;
  int64_t s_idx = (static_cast<int64_t>(b) * nchunks * nheads + h) * state_elems + local_e_idx;

  // Software-pipeline 1 chunk ahead (peeling the last chunk removes the inner branch).
  float cur_local = S_local[s_idx];

  for (int ch = 0; ch < nchunks - 1; ++ch) {
    const float next_local = S_local[s_idx + chunk_stride];
    S_in[s_idx] = running;

    const float decay =
        (ch < kMaxCachedChunks)
            ? s_decay[ch]
            : expf(fminf(dA_cs[(da_head_base + ch) * dA_stride + (dA_stride - 1)], 0.0f));
    running = decay * running + cur_local;

    cur_local = next_local;
    s_idx += chunk_stride;
  }
  {
    const int last_ch = nchunks - 1;
    S_in[s_idx] = running;
    const float decay =
        (last_ch < kMaxCachedChunks)
            ? s_decay[last_ch]
            : expf(fminf(dA_cs[(da_head_base + last_ch) * dA_stride + (dA_stride - 1)], 0.0f));
    running = decay * running + cur_local;
  }

  final_state[e_idx] = running;
}

__global__ void pass_state_vec4_kernel(
    const float* S_local,                  // [batch, nchunks, nheads, dDim, nDim]
    const float* __restrict__ dA_cs,       // [batch, nheads, nchunks, dA_stride]
    const float* __restrict__ init_state,  // [batch, nheads, dDim, nDim] or nullptr
    int nchunks, int dA_stride, int dDim, int nDim,
    float* S_in,                     // [batch, nchunks, nheads, dDim, nDim] (may alias S_local)
    float* __restrict__ final_state  // [batch, nheads, dDim, nDim]
) {
  constexpr int kMaxCachedChunks = 256;
  __shared__ float s_decay[kMaxCachedChunks];

  const int nheads = gridDim.y;
  const int b = blockIdx.z, h = blockIdx.y;

  const int64_t da_head_base = (static_cast<int64_t>(b) * nheads + h) * nchunks;
  const int cached_chunks = (nchunks < kMaxCachedChunks) ? nchunks : kMaxCachedChunks;
  for (int c = threadIdx.x; c < cached_chunks; c += blockDim.x) {
    const int64_t da_idx = (da_head_base + c) * dA_stride + (dA_stride - 1);
    s_decay[c] = expf(fminf(dA_cs[da_idx], 0.0f));
  }
  __syncthreads();

  const int vec_elems = (dDim * nDim) / 4;
  const int local_elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_elem_idx >= vec_elems) return;

  const int64_t elem_idx = (static_cast<int64_t>(b) * nheads + h) * vec_elems + local_elem_idx;
  float4 running =
      (init_state != nullptr) ? reinterpret_cast<const float4*>(init_state)[elem_idx] : float4{};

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

    const float decay =
        (ch < kMaxCachedChunks)
            ? s_decay[ch]
            : expf(fminf(dA_cs[(da_head_base + ch) * dA_stride + (dA_stride - 1)], 0.0f));
    running.x = decay * running.x + cur_local.x;
    running.y = decay * running.y + cur_local.y;
    running.z = decay * running.z + cur_local.z;
    running.w = decay * running.w + cur_local.w;

    cur_local = next_local;
    s_idx += chunk_stride;
  }

  reinterpret_cast<float4*>(final_state)[elem_idx] = running;
}

inline cudaError_t launch_pass_state(
    const float* S_local,     // [batch, nchunks, nheads, dDim, nDim]
    const float* dA_cs,       // [batch, nheads, nchunks, dA_stride]
    const float* init_state,  // [batch, nheads, dDim, nDim] or nullptr
    int batch, int nchunks, int nheads, int dDim, int nDim,
    float* S_in,         // [batch, nchunks, nheads, dDim, nDim]
    float* final_state,  // [batch, nheads, dDim, nDim]
    cudaStream_t stream, int dA_stride = kChunkSize) {
  // Use float4 vectorization only when total vec4 warps >= 1024 (~2 warps per H100 warp
  // scheduler across 132 SMs, i.e. total_vec4 >= 32768). Below this threshold, scalar
  // 1-float/thread (still 128B-coalesced) maintains 4x higher warp occupancy to hide L2 latency.
  const int64_t total_vec4 = static_cast<int64_t>(batch) * nheads * ((dDim * nDim) / 4);
  const bool use_vec4 =
      (total_vec4 >= 32768) && ((dDim * nDim) % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(S_local) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(S_in) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(final_state) % 16 == 0) &&
      (init_state == nullptr || reinterpret_cast<uintptr_t>(init_state) % 16 == 0);
  if (!use_vec4) {
    dim3 grid((dDim * nDim + 255) / 256, nheads, batch);
    dim3 block(256);

    pass_state_kernel<<<grid, block, 0, stream>>>(S_local, dA_cs, init_state, nchunks, dA_stride,
                                                  dDim, nDim, S_in, final_state);
  } else {
    const int vec_elems = (dDim * nDim) / 4;
    dim3 grid((vec_elems + 63) / 64, nheads, batch);
    dim3 block(64);

    pass_state_vec4_kernel<<<grid, block, 0, stream>>>(S_local, dA_cs, init_state, nchunks,
                                                       dA_stride, dDim, nDim, S_in, final_state);
  }
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 3a (K3a): bmm_cb
// ---------------------------------------------------------------------------

__global__ void bmm_cb_kernel(
    const __nv_bfloat16* __restrict__ B,  // [batch, seq_len, ngroups, nDim]
    const __nv_bfloat16* __restrict__ C,  // [batch, seq_len, ngroups, nDim]
    int seq_len, int nDim,
    float* __restrict__ CB  // [batch, nchunks, ngroups, 128, 128]
) {
  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sB = smem;                      // [kChunkSize, nDim]
  __nv_bfloat16* sC = smem + kChunkSize * nDim;  // [kChunkSize, nDim]

  const int ngroups = gridDim.y, nchunks = gridDim.x;
  const int b = blockIdx.z, g = blockIdx.y, ch = blockIdx.x;
  const int tid = threadIdx.x;

  const int64_t batch_offset = static_cast<int64_t>(b) * seq_len * ngroups * nDim;
  const __nv_bfloat16* B_base = B + batch_offset;
  const __nv_bfloat16* C_base = C + batch_offset;

  for (int i = tid; i < kChunkSize * nDim; i += blockDim.x) {
    const int row = i / nDim;
    const int col = i % nDim;
    const int t = ch * kChunkSize + row;
    const int64_t elem_offset = (static_cast<int64_t>(t) * ngroups + g) * nDim + col;

    sB[i] = (t < seq_len) ? B_base[elem_offset] : __float2bfloat16(0.0f);
    sC[i] = (t < seq_len) ? C_base[elem_offset] : __float2bfloat16(0.0f);
  }

  __syncthreads();

  float* out_base =
      CB + ((static_cast<int64_t>(b) * nchunks + ch) * ngroups + g) * kChunkSize * kChunkSize;

  for (int i = tid; i < kChunkSize * kChunkSize; i += blockDim.x) {
    const int row = i / kChunkSize;
    const int col = i % kChunkSize;

    float sum = 0.0f;
    if (row >= col) {
      for (int n = 0; n < nDim; ++n) {
        sum += __bfloat162float(sC[row * nDim + n]) * __bfloat162float(sB[col * nDim + n]);
      }
    }
    out_base[row * kChunkSize + col] = sum;
  }
}

// Computes the 3 lower-triangular 64x64 tiles of CB = C @ B^T per (b, ch, g).
// Only entries with row >= col are defined; the upper-right 64x64 block is skipped.
__global__ void bmm_cb_tc_kernel(
    const __nv_bfloat16* __restrict__ B,  // [batch, seq_len, ngroups, nDim]
    const __nv_bfloat16* __restrict__ C,  // [batch, seq_len, ngroups, nDim]
    int seq_len, int nDim,
    float* __restrict__ CB  // [batch, nchunks, ngroups, 128, 128]
) {
  __shared__ __align__(16) __nv_bfloat16 sB[2 * 64 * 64];
  __shared__ __align__(16) __nv_bfloat16 sC[2 * 64 * 64];

  constexpr int kAtomM = 2, kAtomN = 4;

  const int ngroups = gridDim.y, nchunks = gridDim.x / 3;
  const int b = blockIdx.z, g = blockIdx.y, ch = blockIdx.x / 3, ch_tile_id = blockIdx.x % 3;
  const int ch_row_base = (ch_tile_id == 0) ? 0 : 64, ch_col_base = (ch_tile_id < 2) ? 0 : 64;

  const int tid = threadIdx.x;
  const int warp = tid / 32, lane = tid % 32;
  const int warp_m = warp / 2, warp_n = warp % 2;

  const __nv_bfloat16* B_base = B + static_cast<int64_t>(b) * seq_len * ngroups * nDim;
  const __nv_bfloat16* C_base = C + static_cast<int64_t>(b) * seq_len * ngroups * nDim;

  auto load_stage = [&](int stage, int k_tile) {
    // each thread load 16B once,
    // 8 threads 1 row, 128 threads 16 rows,
    // 4 iterations to cover 64 rows
    __nv_bfloat16* sB_stage = sB + stage * (64 * 64);
    __nv_bfloat16* sC_stage = sC + stage * (64 * 64);

    const int row_inside = tid >> 3;
    const int col = (tid & 7) * 8;
    const int k = k_tile * 64 + col;

#pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 16) {
      const int row = r0 + row_inside;
      const int swiz = swizzle_64_offset(row, col);

      const int t_b = ch * kChunkSize + ch_col_base + row;
      const bool valid_b = (t_b < seq_len) && (k < nDim);
      const __nv_bfloat16* g_b =
          valid_b ? B_base + (static_cast<int64_t>(t_b) * ngroups + g) * nDim + k : B_base;
      cp_async_cg_16B(sB_stage + swiz, g_b, valid_b ? 16 : 0);

      const int t_c = ch * kChunkSize + ch_row_base + row;
      const bool valid_c = (t_c < seq_len) && (k < nDim);
      const __nv_bfloat16* g_c =
          valid_c ? C_base + (static_cast<int64_t>(t_c) * ngroups + g) * nDim + k : C_base;
      cp_async_cg_16B(sC_stage + swiz, g_c, valid_c ? 16 : 0);
    }
  };

  float acc[kAtomM][kAtomN][4] = {};

  // prologue
  load_stage(0, 0);
  cp_async_commit();

  const int num_k_tiles = (nDim + 63) / 64;

  for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
    const int cur = k_tile & 1;
    const int nxt = cur ^ 1;

    if (k_tile + 1 < num_k_tiles) {
      load_stage(nxt, k_tile + 1);
      cp_async_commit();
      cp_async_wait_group<1>();
    } else {
      cp_async_wait_group<0>();
    }

    __syncthreads();

    __nv_bfloat16* sB_cur = sB + cur * 64 * 64;
    __nv_bfloat16* sC_cur = sC + cur * 64 * 64;

#pragma unroll
    for (int k0 = 0; k0 < 64; k0 += 16) {
      const int comp = lane / 8;
      uint32_t frag_a[kAtomM][4];
      uint32_t frag_b[kAtomN / 2][4];

#pragma unroll
      for (int atom_m = 0; atom_m < kAtomM; ++atom_m) {
        const int c_row = warp_m * 32 + atom_m * 16 + (comp % 2) * 8 + (lane % 8);
        const int c_col = k0 + (comp / 2) * 8;
        ldmatrix_x4(frag_a[atom_m][0], frag_a[atom_m][1], frag_a[atom_m][2], frag_a[atom_m][3],
                    sC_cur + swizzle_64_offset(c_row, c_col));
      }

#pragma unroll
      for (int nb = 0; nb < kAtomN / 2; ++nb) {
        const int b_row = warp_n * 32 + nb * 16 + (comp / 2) * 8 + (lane % 8);
        const int b_col = k0 + (comp % 2) * 8;
        ldmatrix_x4(frag_b[nb][0], frag_b[nb][1], frag_b[nb][2], frag_b[nb][3],
                    sB_cur + swizzle_64_offset(b_row, b_col));
      }

#pragma unroll
      for (int atom_m = 0; atom_m < kAtomM; ++atom_m) {
#pragma unroll
        for (int nb = 0; nb < kAtomN / 2; ++nb) {
          mma_m16n8k16_bf16(acc[atom_m][nb * 2][0], acc[atom_m][nb * 2][1], acc[atom_m][nb * 2][2],
                            acc[atom_m][nb * 2][3], frag_a[atom_m][0], frag_a[atom_m][1],
                            frag_a[atom_m][2], frag_a[atom_m][3], frag_b[nb][0], frag_b[nb][1]);
          mma_m16n8k16_bf16(acc[atom_m][nb * 2 + 1][0], acc[atom_m][nb * 2 + 1][1],
                            acc[atom_m][nb * 2 + 1][2], acc[atom_m][nb * 2 + 1][3],
                            frag_a[atom_m][0], frag_a[atom_m][1], frag_a[atom_m][2],
                            frag_a[atom_m][3], frag_b[nb][2], frag_b[nb][3]);
        }
      }
    }

    if (k_tile + 2 < num_k_tiles) {
      __syncthreads();
    }
  }

  float* out_base =
      CB + ((static_cast<int64_t>(b) * nchunks + ch) * ngroups + g) * kChunkSize * kChunkSize;

#pragma unroll
  for (int atom_m = 0; atom_m < kAtomM; ++atom_m) {
    const int r0 = ch_row_base + warp_m * 32 + atom_m * 16 + (lane >> 2);
    const int r1 = r0 + 8;
#pragma unroll
    for (int atom_n = 0; atom_n < kAtomN; ++atom_n) {
      const int c0 = ch_col_base + warp_n * 32 + atom_n * 8 + (lane & 3) * 2;
      float v0 = acc[atom_m][atom_n][0];
      float v1 = acc[atom_m][atom_n][1];
      float v2 = acc[atom_m][atom_n][2];
      float v3 = acc[atom_m][atom_n][3];
      if (ch_tile_id != 1) {
        if (r0 < c0) v0 = 0.0f;
        if (r0 < c0 + 1) v1 = 0.0f;
        if (r1 < c0) v2 = 0.0f;
        if (r1 < c0 + 1) v3 = 0.0f;
      }
      *reinterpret_cast<float2*>(&out_base[r0 * kChunkSize + c0]) = make_float2(v0, v1);
      *reinterpret_cast<float2*>(&out_base[r1 * kChunkSize + c0]) = make_float2(v2, v3);
    }
  }
}

inline cudaError_t launch_bmm_cb(const __nv_bfloat16* B,  // [batch, seq_len, ngroups, nDim]
                                 const __nv_bfloat16* C,  // [batch, seq_len, ngroups, nDim]
                                 int batch, int seq_len, int nchunks, int ngroups, int nDim,
                                 float* CB,  // [batch, nchunks, ngroups, 128, 128]
                                 cudaStream_t stream) {
  const bool use_tc = (nDim % 8 == 0) && (reinterpret_cast<uintptr_t>(B) % 16 == 0) &&
                      (reinterpret_cast<uintptr_t>(C) % 16 == 0) &&
                      (reinterpret_cast<uintptr_t>(CB) % 8 == 0);
  if (!use_tc) {
    dim3 grid(nchunks, ngroups, batch);
    dim3 block(256);

    const int smem_bytes = 2 * kChunkSize * nDim * static_cast<int>(sizeof(__nv_bfloat16));
    cudaError_t attr_err = ensure_dynamic_smem<bmm_cb_kernel>(smem_bytes);
    if (attr_err != cudaSuccess) return attr_err;

    bmm_cb_kernel<<<grid, block, smem_bytes, stream>>>(B, C, seq_len, nDim, CB);
  } else {
    dim3 grid(nchunks * 3, ngroups, batch);
    dim3 block(128);

    bmm_cb_tc_kernel<<<grid, block, 0, stream>>>(B, C, seq_len, nDim, CB);
  }
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 3b (K3b): chunk_scan + epilogue
// ---------------------------------------------------------------------------

__global__ void chunk_scan_kernel(
    const __nv_bfloat16* __restrict__ x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* __restrict__ C,  // [batch, seq_len, ngroups, nDim]
    const float* __restrict__ CB,         // [batch, nchunks, ngroups, 128, 128]
    const float* __restrict__ dt_proc,    // [batch, nheads, nchunks, 128]
    const float* __restrict__ dA_cs,      // [batch, nheads, nchunks, 128]
    const float* __restrict__ S_in,       // [batch, nchunks, nheads, dDim, nDim]
    const __nv_bfloat16* __restrict__ D,  // [nheads] or [nheads, dDim] or nullptr
    bool d_has_dDim,
    const __nv_bfloat16* __restrict__ z,  // [batch, seq_len, nheads, dDim] or nullptr
    int seq_len, int ngroups, int dDim, int nDim,
    __nv_bfloat16* __restrict__ out  // [batch, seq_len, nheads, dDim]
) {
  __shared__ float sdt[kChunkSize];
  __shared__ float sdA[kChunkSize];

  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sx = smem;                      // [kChunkSize, dDim]
  __nv_bfloat16* sC = smem + kChunkSize * dDim;  // [kChunkSize, nDim]

  const int nheads = gridDim.y, nchunks = gridDim.x;
  const int b = blockIdx.z, h = blockIdx.y, ch = blockIdx.x;
  const int g = h / (nheads / ngroups);
  const int tid = threadIdx.x;

  {
    const int local_t_idx = tid % kChunkSize;
    const int64_t t_idx =
        ((static_cast<int64_t>(b) * nheads + h) * nchunks + ch) * kChunkSize + local_t_idx;
    if (tid < kChunkSize) {
      sdt[local_t_idx] = dt_proc[t_idx];
    } else {
      sdA[local_t_idx] = dA_cs[t_idx];
    }
  }

  const __nv_bfloat16* x_base = x + static_cast<int64_t>(b) * seq_len * nheads * dDim;
  const __nv_bfloat16* C_base = C + static_cast<int64_t>(b) * seq_len * ngroups * nDim;

  for (int i = tid; i < kChunkSize * dDim; i += blockDim.x) {
    const int local_t = i / dDim;
    const int d = i % dDim;
    const int t = ch * kChunkSize + local_t;

    sx[i] = (t < seq_len) ? x_base[(static_cast<int64_t>(t) * nheads + h) * dDim + d]
                          : __float2bfloat16(0.0f);
  }

  for (int i = tid; i < kChunkSize * nDim; i += blockDim.x) {
    const int local_t = i / nDim;
    const int n = i % nDim;
    const int t = ch * kChunkSize + local_t;

    sC[i] = (t < seq_len) ? C_base[(static_cast<int64_t>(t) * ngroups + g) * nDim + n]
                          : __float2bfloat16(0.0f);
  }

  __syncthreads();

  const float* S_in_base =
      S_in + ((static_cast<int64_t>(b) * nchunks + ch) * nheads + h) * dDim * nDim;
  const float* CB_base =
      CB + ((static_cast<int64_t>(b) * nchunks + ch) * ngroups + g) * kChunkSize * kChunkSize;

  for (int i = tid; i < kChunkSize * dDim; i += blockDim.x) {
    const int row = i / dDim;
    const int col = i % dDim;
    const int t = ch * kChunkSize + row;

    if (t >= seq_len) continue;

    float y_inter = 0.0f;
    for (int n = 0; n < nDim; ++n) {
      y_inter += __bfloat162float(sC[row * nDim + n]) * S_in_base[col * nDim + n];
    }
    y_inter *= expf(fminf(sdA[row], 0.0f));

    float y_intra = 0.0f;
    for (int k = 0; k <= row; ++k) {
      y_intra += expf(fminf(sdA[row] - sdA[k], 0.0f)) * sdt[k] * CB_base[row * kChunkSize + k] *
                 __bfloat162float(sx[k * dDim + col]);
    }

    const int64_t out_idx = ((static_cast<int64_t>(b) * seq_len + t) * nheads + h) * dDim + col;

    float y = y_inter + y_intra;
    if (D != nullptr) {
      const float d_val = __bfloat162float(d_has_dDim ? D[h * dDim + col] : D[h]);
      y += d_val * __bfloat162float(sx[row * dDim + col]);
    }
    if (z != nullptr) {
      const float z_val = __bfloat162float(z[out_idx]);
      y *= z_val / (1.0f + expf(-z_val));
    }
    out[out_idx] = __float2bfloat16(y);
  }
}

__global__ void __launch_bounds__(128, 4) chunk_scan_tc_kernel(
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
    __nv_bfloat16* __restrict__ out  // [batch, seq_len, nheads, dDim]
) {
  // Place 1024B-aligned SWIZZLE_128B buffers first (8192 B, 8192 B, 16384 B -> 0 B padding,
  // SMEM address bits[9:7] == 000 for base_offset == 0).
  __shared__ __align__(1024) __nv_bfloat16 sS_hi[64 * 64];
  __shared__ __align__(1024) __nv_bfloat16 sS_lo[64 * 64];
  __shared__ __align__(1024) __nv_bfloat16 sCx[kChunkSize * 64];
  __shared__ __align__(16) float sdt[kChunkSize];
  __shared__ __align__(16) float sdA[kChunkSize];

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

      reinterpret_cast<__nv_bfloat162*>(sS_hi + swiz)[0] = hi0;
      reinterpret_cast<__nv_bfloat162*>(sS_hi + swiz)[1] = hi1;
      reinterpret_cast<__nv_bfloat162*>(sS_lo + swiz)[0] = lo0;
      reinterpret_cast<__nv_bfloat162*>(sS_lo + swiz)[1] = lo1;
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
      const uint64_t desc_s_hi =
          make_wgmma_desc(sS_hi + k0, /*lbo=*/16, /*sbo=*/1024, kWgmmaSwizzle128B);
      const uint64_t desc_s_lo =
          make_wgmma_desc(sS_lo + k0, /*lbo=*/16, /*sbo=*/1024, kWgmmaSwizzle128B);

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
    const float w0 = expf(fminf(sdA[row_band[m_blk] + (lane >> 2)], 0.0f));
    const float w1 = expf(fminf(sdA[row_band[m_blk] + (lane >> 2) + 8], 0.0f));
#pragma unroll
    for (int atom_n = 0; atom_n < 8; ++atom_n) {
      acc[m_blk][atom_n * 4 + 0] *= w0;
      acc[m_blk][atom_n * 4 + 1] *= w0;
      acc[m_blk][atom_n * 4 + 2] *= w1;
      acc[m_blk][atom_n * 4 + 3] *= w1;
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
    const float m0 = expf(fminf(da_r - da_c0, 0.0f)) * dt_c0 * cb2.x;
    const float m1 = expf(fminf(da_r - da_c1, 0.0f)) * dt_c1 * cb2.y;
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
      m0 = expf(fminf(da_r - da_c0, 0.0f)) * dt_c0 * cb2.x;
      if (r >= c + 1) {
        m1 = expf(fminf(da_r - da_c1, 0.0f)) * dt_c1 * cb2.y;
      }
    }
    const __nv_bfloat162 hi = __floats2bfloat162_rn(m0, m1);
    const float2 hi_f = __bfloat1622float2(hi);
    const __nv_bfloat162 lo = __floats2bfloat162_rn(m0 - hi_f.x, m1 - hi_f.y);
    hi_out = *reinterpret_cast<const uint32_t*>(&hi);
    lo_out = *reinterpret_cast<const uint32_t*>(&lo);
  };

  // Phase 2: Lower-triangular M @ X via WGMMA RS mode (A in regs, B = sCx [128, 64] MN-major).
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
    cudaStream_t stream) {
  const bool use_tc =
      (dDim % 8 == 0) && (nDim % 8 == 0) && (reinterpret_cast<uintptr_t>(x) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(C) % 16 == 0) && (reinterpret_cast<uintptr_t>(S_in) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(CB) % 8 == 0) && (reinterpret_cast<uintptr_t>(out) % 4 == 0) &&
      (z == nullptr || reinterpret_cast<uintptr_t>(z) % 4 == 0);

  if (!use_tc) {
    dim3 grid(nchunks, nheads, batch);
    dim3 block(256);

    const int smem_bytes = kChunkSize * (dDim + nDim) * static_cast<int>(sizeof(__nv_bfloat16));
    const int static_smem_bytes = 2 * kChunkSize * static_cast<int>(sizeof(float));
    cudaError_t attr_err = ensure_dynamic_smem<chunk_scan_kernel>(smem_bytes, static_smem_bytes);
    if (attr_err != cudaSuccess) return attr_err;

    chunk_scan_kernel<<<grid, block, smem_bytes, stream>>>(
        x, C, CB, dt_proc, dA_cs, S_in, D, d_has_dDim, z, seq_len, ngroups, dDim, nDim, out);
  } else {
    const int ndTiles = (dDim + 63) / 64;

    dim3 grid(nchunks, nheads * ndTiles, batch);
    dim3 block(128);

    chunk_scan_tc_kernel<<<grid, block, 0, stream>>>(x, C, CB, dt_proc, dA_cs, S_in, D, d_has_dDim,
                                                     z, seq_len, ngroups, dDim, ndTiles, nDim, out);
  }
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 3b (K3b_sc): super_chunk_scan (S_smem V3)
// ---------------------------------------------------------------------------
// 1-warpgroup (128 threads) per (super-chunk, head, d_tile, batch).
// Keeps the exact FP32 running state sS_fp32[64, 128] pinned in SMEM (XOR-swizzled
// to eliminate 8-way float2 bank conflicts) across all chunks in the super-chunk:
//   Prologue: cp.async S_sc[b, sc, h] -> sS_fp32 (32 KB) + C[ch_start, n=0] -> sCx (16 KB),
//             overlapped with ch_start scalar loads + expf.
//   Per chunk ch in [ch_start, ch_end):
//     Phase 1: Y_inter = exp(dA) * (C @ sS_fp32^T)   (WGMMA SS m64n64k16, split-BF16 S from SMEM)
//     Phase 2: Y_intra = M @ X                       (2-stage swizzled sCB[2], upper-tri skip,
//                                                     factored exp(dA_r)*exp(-dA_c) when dA>=-40,
//                                                     double-buffered fragA[2] RS WGMMA overlap)
//     Phase 3: Coalesced 128-bit Epilogue            (staged through XOR-swizzled sBuf1 / sY_fp32
//                                                     for coalesced LDG.128(z)/STG.128(out),
//                                                     overlapped with B[0..31] cp.async prefetch)
//     Phase 4: Inline S update directly in sS_fp32   (2-stage sB[2][32,128], WGMMA SS m64n128k16,
//                                                     prefetches C[ch+1, n=0] + scalars on step=3,
//                                                     skipped on last chunk; 0 L1/L2 state traffic)
//
// Dynamic SMEM: 76,288 B (74.5 KB) -> 3 CTAs/SM (228.9 KB <= 232.4 KB Hopper max SMEM), 0 B spills.
__device__ __forceinline__ int swizzle_s_fp32(int row, int col) {
  return row * 128 + (col ^ ((row & 7) << 2));
}

__device__ __forceinline__ int swizzle_y_fp32(int row, int col) {
  return row * 64 + (col ^ ((row & 3) << 3));
}

template <bool kHasZ>
__global__ void __launch_bounds__(128, 3) super_chunk_scan_kernel(
    const __nv_bfloat16* __restrict__ x,  // [batch, seq_len, nheads, dDim]
    const __nv_bfloat16* __restrict__ B,  // [batch, seq_len, ngroups, nDim]
    const __nv_bfloat16* __restrict__ C,  // [batch, seq_len, ngroups, nDim]
    const float* __restrict__ CB,         // [batch, nchunks, ngroups, 128, 128]
    const float* __restrict__ dt_proc,    // [batch, nheads, nchunks, 128]
    const float* __restrict__ dA_cs,      // [batch, nheads, nchunks, 128]
    const float* __restrict__ S_sc,       // [batch, num_sc, nheads, dDim, nDim] (read-only)
    const __nv_bfloat16* __restrict__ D,  // [nheads] or [nheads, dDim] or nullptr
    bool d_has_dDim,
    const __nv_bfloat16* __restrict__ z,  // [batch, seq_len, nheads, dDim] or nullptr
    int seq_len, int nchunks, int ngroups, int dDim, int ndTiles, int nDim,
    __nv_bfloat16* __restrict__ out  // [batch, seq_len, nheads, dDim]
) {
  // Zero static SMEM so `smem_raw` starts at address 0x0 (1024B-aligned for SWIZZLE_128B WGMMA).
  // Layout (76,288 B = 74.5 KB; 3 CTAs/SM = 228,864 B <= 232,448 B Hopper max dynamic SMEM):
  //   [ 0 KB, 16 KB): sCx     [128 * 64] bf16  (P1: C; P2/P3/P4: X, SWIZZLE_128B)
  //   [16 KB, 32 KB): sBuf0   [16 KB]          (P1: sS_hi/sS_lo; P2: sCB[2]; P4: sB[2][32*128])
  //   [32 KB, 40 KB): sBuf1   [ 8 KB]          (P3: coalesced epi staging; P4: sx_hi + sx_lo)
  //   [40 KB, 72 KB): sS_fp32 [64 * 128] fp32  (XOR-swizzled running FP32 state across chunks)
  //   [72 KB, 74.5K): sdt[128], sdA[128], sw[128], s_exp_dA[128], s_inv_exp_dt[128]
  extern __shared__ char smem_raw[];
  __nv_bfloat16* sCx = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
  __nv_bfloat16* sBuf0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
  __nv_bfloat16* sBuf1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
  float* sS_fp32 = reinterpret_cast<float*>(smem_raw + 40960);
  float* sdt = reinterpret_cast<float*>(smem_raw + 73728);
  float* sdA = sdt + kChunkSize;
  float* sw = sdA + kChunkSize;
  float* s_exp_dA = sw + kChunkSize;
  float* s_inv_exp_dt = s_exp_dA + kChunkSize;

  const int num_sc = gridDim.x;
  const int nheads = gridDim.y / ndTiles;
  const int sc = blockIdx.x;
  const int h = blockIdx.y / ndTiles;
  const int d_tile = blockIdx.y % ndTiles;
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

  const float d_scalar = (D != nullptr && !d_has_dDim) ? __bfloat162float(D[h]) : 0.0f;
  const __nv_bfloat16* C_base = C + static_cast<int64_t>(b) * seq_len * ngroups * nDim;

  auto issue_c_tile = [&](int ch_c, int n_base) {
    const int row_in_c = tid >> 3;    // 0..15
    const int col_c = (tid & 7) * 8;  // 0..56
    const int k_c = n_base + col_c;
#pragma unroll
    for (int r0 = 0; r0 < kChunkSize; r0 += 16) {
      const int row = r0 + row_in_c;
      const int swiz = swizzle_64_offset(row, col_c);
      const int t_c = ch_c * kChunkSize + row;
      const bool valid_c = (t_c < seq_len) && (k_c < nDim);
      const __nv_bfloat16* g_c =
          valid_c ? C_base + (static_cast<int64_t>(t_c) * ngroups + g) * nDim + k_c : C_base;
      cp_async_cg_16B(sCx + swiz, g_c, valid_c ? 16 : 0);
    }
  };

  auto load_scalars = [&](int ch_s) {
    const int64_t dtA_idx =
        ((static_cast<int64_t>(b) * nheads + h) * nchunks + ch_s) * kChunkSize + tid;
    const float dt_v = dt_proc[dtA_idx];
    const float dA_v = dA_cs[dtA_idx];
    const float dA_clamped = fminf(dA_v, 0.0f);
    sdt[tid] = dt_v;
    sdA[tid] = dA_v;
    s_exp_dA[tid] = expf(dA_clamped);
    s_inv_exp_dt[tid] = (dA_clamped >= -40.0f) ? (expf(-dA_clamped) * dt_v) : 0.0f;
  };

  // Prologue: async-load S_sc[b, sc, h] -> sS_fp32 (32 KB) and C[ch_start, n=0] -> sCx (16 KB),
  // overlapped with ch_start scalar loads + expf. Wait only for S_sc so C stays in flight
  // during Phase 1's sS_fp32 -> sS_hi/sS_lo split.
  bool c0_prefetched = true;
  {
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
    cp_async_commit();  // Group A: S_sc

    issue_c_tile(ch_start, 0);
    cp_async_commit();  // Group B: C[ch_start, n=0]

    load_scalars(ch_start);

    cp_async_wait_group<1>();
    fence_proxy_async_shared_cta();
    __syncthreads();
  }

  for (int ch = ch_start; ch < ch_end; ++ch) {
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
      // -----------------------------------------------------------------------
      {
        __nv_bfloat16* sS_hi = sBuf0;
        __nv_bfloat16* sS_lo = sBuf0 + 64 * 64;

#pragma unroll 1
        for (int n_base = 0; n_base < nDim; n_base += 64) {
          if (!(n_base == 0 && c0_prefetched)) {
            issue_c_tile(ch, n_base);
            cp_async_commit();
          }
          if (n_base == 0) c0_prefetched = false;

          // Split sS_fp32 directly from SMEM into BF16 hi/lo while C is in flight.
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

          cp_async_wait_group<0>();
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

      // Overlap cp.async of X[ch] -> sCx and first CB strip -> sCB[0] with Phase 1 decay scaling.
      const float* CB_base =
          CB + ((static_cast<int64_t>(b) * nchunks + ch) * ngroups + g) * kChunkSize * kChunkSize;
      float* sCB_base = reinterpret_cast<float*>(sBuf0);

      auto issue_cb_strip = [&](int stage, int m_blk_s, int k_strip_s) {
        float* dst = sCB_base + stage * (64 * 32);
        const int r_in = tid >> 3;
        const int c4 = (tid & 7) * 4;
        const int g_col = k_strip_s * 32 + c4;
#pragma unroll
        for (int r0 = 0; r0 < 64; r0 += 16) {
          const int row = r0 + r_in;
          const int swiz_c = ((c4 >> 2) ^ (row & 7)) << 2;
          cp_async_cg_16B(dst + row * 32 + swiz_c,
                          CB_base + (m_blk_s * 64 + row) * kChunkSize + g_col, 16);
        }
      };

      {
        const __nv_bfloat16* x_base = x + static_cast<int64_t>(b) * seq_len * nheads * dDim;
        const int row_in_x = tid >> 3;    // 0..15
        const int col_x = (tid & 7) * 8;  // 0..56
#pragma unroll
        for (int r0 = 0; r0 < kChunkSize; r0 += 16) {
          const int row = r0 + row_in_x;
          const int swiz = swizzle_64_offset(row, col_x);
          const int t = ch * kChunkSize + row;
          const bool valid_x = (t < seq_len) && (d_base + col_x < dDim);
          const __nv_bfloat16* g_x =
              valid_x ? x_base + (static_cast<int64_t>(t) * nheads + h) * dDim + d_base + col_x
                      : x_base;
          cp_async_cg_16B(sCx + swiz, g_x, valid_x ? 16 : 0);
        }
      }
      issue_cb_strip(0, 0, 0);
      cp_async_commit();

      {
        const float w00 = s_exp_dA[row_band[0] + (lane >> 2)];
        const float w01 = s_exp_dA[row_band[0] + (lane >> 2) + 8];
        const float w10 = s_exp_dA[row_band[1] + (lane >> 2)];
        const float w11 = s_exp_dA[row_band[1] + (lane >> 2) + 8];
#pragma unroll
        for (int atom_n = 0; atom_n < 8; ++atom_n) {
          acc0[atom_n * 4 + 0] *= w00;
          acc0[atom_n * 4 + 1] *= w00;
          acc0[atom_n * 4 + 2] *= w01;
          acc0[atom_n * 4 + 3] *= w01;
          acc1[atom_n * 4 + 0] *= w10;
          acc1[atom_n * 4 + 1] *= w10;
          acc1[atom_n * 4 + 2] *= w11;
          acc1[atom_n * 4 + 3] *= w11;
        }
      }

      // -----------------------------------------------------------------------
      // Phase 2: Intra-chunk Y_intra = M @ X
      //   - 2-stage swizzled sCB[2] overlaps next CB strip cp.async with WGMMA
      //   - Upper-triangular warps (k0 > r_base) skip CB reads + split-BF16 ALU
      //   - Factored exp(dA_r)*(exp(-dA_c)*dt_c) when dA_end >= -40 (exact fallback otherwise)
      //   - Double-buffered fragA[2] overlaps sub=1 M prep with sub=0 RS WGMMA
      // -----------------------------------------------------------------------
      {
        const int r0_in = warp * 16 + (lane >> 2);
        const int r1_in = r0_in + 8;
        const bool use_factored = (sdA[kChunkSize - 1] >= -40.0f);

        auto run_cb_strip = [&](float(&acc)[32], int m_blk, int k_strip, int cur_stage,
                                bool has_next, int next_m_blk, int next_k_strip) {
          if (has_next) {
            issue_cb_strip(cur_stage ^ 1, next_m_blk, next_k_strip);
            cp_async_commit();
            cp_async_wait_group<1>();
          } else {
            cp_async_wait_group<0>();
          }
          fence_proxy_async_shared_cta();
          __syncthreads();

          const float* sCB_cur = sCB_base + cur_stage * (64 * 32);
          const int row0 = m_blk * 64 + r0_in;
          const int row1 = m_blk * 64 + r1_in;
          const float dA_r0 = sdA[row0];
          const float dA_r1 = sdA[row1];
          const float er0 = use_factored ? s_exp_dA[row0] : 0.0f;
          const float er1 = use_factored ? s_exp_dA[row1] : 0.0f;

          auto build_sub_frags = [&](int sub, uint32_t(&f_hi)[4], uint32_t(&f_lo)[4]) {
            const int k0 = k_strip * 32 + sub * 16;
            const int r_base = m_blk * 64 + warp * 16;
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
              if (use_factored) {
                const float w_c0_0 = s_inv_exp_dt[c0_g], w_c0_1 = s_inv_exp_dt[c0_g + 1];
                const float w_c1_0 = s_inv_exp_dt[c1_g], w_c1_1 = s_inv_exp_dt[c1_g + 1];
                const float2 cb00 = read_cb_pair(r0_in, c0_l);
                const float2 cb10 = read_cb_pair(r1_in, c0_l);
                const float2 cb01 = read_cb_pair(r0_in, c1_l);
                const float2 cb11 = read_cb_pair(r1_in, c1_l);
                split_pair(make_float2(cb00.x * er0 * w_c0_0, cb00.y * er0 * w_c0_1), f_hi[0],
                           f_lo[0]);
                split_pair(make_float2(cb10.x * er1 * w_c0_0, cb10.y * er1 * w_c0_1), f_hi[1],
                           f_lo[1]);
                split_pair(make_float2(cb01.x * er0 * w_c1_0, cb01.y * er0 * w_c1_1), f_hi[2],
                           f_lo[2]);
                split_pair(make_float2(cb11.x * er1 * w_c1_0, cb11.y * er1 * w_c1_1), f_hi[3],
                           f_lo[3]);
              } else {
                auto make_full = [&](float dA_r, int c_g, float2 cb) -> float2 {
                  return make_float2(cb.x * expf(fminf(dA_r - sdA[c_g], 0.0f)) * sdt[c_g],
                                     cb.y * expf(fminf(dA_r - sdA[c_g + 1], 0.0f)) * sdt[c_g + 1]);
                };
                split_pair(make_full(dA_r0, c0_g, read_cb_pair(r0_in, c0_l)), f_hi[0], f_lo[0]);
                split_pair(make_full(dA_r1, c0_g, read_cb_pair(r1_in, c0_l)), f_hi[1], f_lo[1]);
                split_pair(make_full(dA_r0, c1_g, read_cb_pair(r0_in, c1_l)), f_hi[2], f_lo[2]);
                split_pair(make_full(dA_r1, c1_g, read_cb_pair(r1_in, c1_l)), f_hi[3], f_lo[3]);
              }
            } else {
              auto make_diag = [&](int row, float dA_r, float er, int c_g, float2 cb) -> float2 {
                float m0 = 0.0f, m1 = 0.0f;
                if (use_factored) {
                  if (c_g <= row) m0 = cb.x * (er * s_inv_exp_dt[c_g]);
                  if (c_g + 1 <= row) m1 = cb.y * (er * s_inv_exp_dt[c_g + 1]);
                } else {
                  if (c_g <= row) m0 = cb.x * expf(fminf(dA_r - sdA[c_g], 0.0f)) * sdt[c_g];
                  if (c_g + 1 <= row)
                    m1 = cb.y * expf(fminf(dA_r - sdA[c_g + 1], 0.0f)) * sdt[c_g + 1];
                }
                return make_float2(m0, m1);
              };
              split_pair(make_diag(row0, dA_r0, er0, c0_g, read_cb_pair(r0_in, c0_l)), f_hi[0],
                         f_lo[0]);
              split_pair(make_diag(row1, dA_r1, er1, c0_g, read_cb_pair(r1_in, c0_l)), f_hi[1],
                         f_lo[1]);
              split_pair(make_diag(row0, dA_r0, er0, c1_g, read_cb_pair(r0_in, c1_l)), f_hi[2],
                         f_lo[2]);
              split_pair(make_diag(row1, dA_r1, er1, c1_g, read_cb_pair(r1_in, c1_l)), f_hi[3],
                         f_lo[3]);
            }
          };

          uint32_t hi0[4], lo0[4], hi1[4], lo1[4];
          const uint64_t desc_x0 = make_wgmma_desc(sCx + (k_strip * 32) * 64, /*lbo=*/128,
                                                   /*sbo=*/1024, kWgmmaSwizzle128B);
          const uint64_t desc_x1 = make_wgmma_desc(sCx + (k_strip * 32 + 16) * 64, /*lbo=*/128,
                                                   /*sbo=*/1024, kWgmmaSwizzle128B);

          // Issue sub=0 WGMMA, then prepare sub=1 fragments while sub=0 executes on Tensor Core.
          build_sub_frags(0, hi0, lo0);
          wgmma_fence_acc(acc);
          wgmma_fence_reg(hi0);
          wgmma_fence_reg(lo0);
          wgmma_fence();
          wgmma_m64n64k16_rs_bf16<1>(acc, hi0, desc_x0);
          wgmma_m64n64k16_rs_bf16<1>(acc, lo0, desc_x0);
          wgmma_commit_group();

          build_sub_frags(1, hi1, lo1);
          wgmma_fence_reg(hi1);
          wgmma_fence_reg(lo1);
          wgmma_fence();
          wgmma_m64n64k16_rs_bf16<1>(acc, hi1, desc_x1);
          wgmma_m64n64k16_rs_bf16<1>(acc, lo1, desc_x1);
          wgmma_commit_group();

          wgmma_wait_group<0>();
          wgmma_fence_acc(acc);
        };

        run_cb_strip(acc0, 0, 0, 0, true, 0, 1);
        run_cb_strip(acc0, 0, 1, 1, true, 1, 0);
#pragma unroll 1
        for (int k_strip = 0; k_strip < 4; ++k_strip) {
          run_cb_strip(acc1, 1, k_strip, k_strip & 1, k_strip + 1 < 4, 1, k_strip + 1);
        }
      }

      // Prefetch Phase 4's B[ch, 0..31] into sBuf0[stage=0] (sCB[0] was already consumed on
      // k_strip=2 before k_strip=3's __syncthreads()) so it overlaps with Phase 3 Epilogue!
      if (ch + 1 < ch_end) {
        const __nv_bfloat16* B_base = B + static_cast<int64_t>(b) * seq_len * ngroups * nDim;
        __nv_bfloat16* sB0 = sBuf0;
        __nv_bfloat16* sB1 = sBuf0 + 32 * 64;
        const int r_in = tid >> 3;
        const int col = (tid & 7) * 8;
#pragma unroll
        for (int r0 = 0; r0 < 32; r0 += 16) {
          const int row = r0 + r_in;
          const int swiz = swizzle_64_offset(row, col);
          const int t = ch * kChunkSize + row;
          const int64_t b_row_off = (static_cast<int64_t>(t) * ngroups + g) * nDim;
          const bool valid_b0 = (t < seq_len) && (col < nDim);
          cp_async_cg_16B(sB0 + swiz, valid_b0 ? (B_base + b_row_off + col) : B_base,
                          valid_b0 ? 16 : 0);
          const bool valid_b1 = (t < seq_len) && (64 + col < nDim);
          cp_async_cg_16B(sB1 + swiz, valid_b1 ? (B_base + b_row_off + 64 + col) : B_base,
                          valid_b1 ? 16 : 0);
        }
        cp_async_commit();
      }

      // -----------------------------------------------------------------------
      // Phase 3: Coalesced 128-bit Epilogue (+ D * X, * SiLU(z), STG.128 -> out)
      //   - kHasZ=false: stage 64x64 BF16 in sBuf1 (8 KB, XOR-swizzled) -> coalesced STG.128
      //   - kHasZ=true:  stage 64x64 FP32 in [24KB..40KB) (16 KB, XOR-swizzled) -> coalesced
      //                  LDG.128(z) + FP32 SiLU gate + coalesced STG.128 (zero double-rounding)
      // -----------------------------------------------------------------------
      if constexpr (!kHasZ) {
        auto run_coalesced_half = [&](const float(&cur_acc)[32], int m_blk) {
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
            *reinterpret_cast<__nv_bfloat162*>(sBuf1 + swizzle_64_elem(r0_local, c_local)) =
                __floats2bfloat162_rn(y00, y01);
            *reinterpret_cast<__nv_bfloat162*>(sBuf1 + swizzle_64_elem(r1_local, c_local)) =
                __floats2bfloat162_rn(y10, y11);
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
                const uint4 vec =
                    *reinterpret_cast<const uint4*>(sBuf1 + swizzle_64_offset(row, col8));
                const int64_t out_idx =
                    ((static_cast<int64_t>(b) * seq_len + t) * nheads + h) * dDim + d0;
                *reinterpret_cast<uint4*>(&out[out_idx]) = vec;
              }
            }
          }
          if (m_blk == 0) __syncthreads();
        };

        run_coalesced_half(acc0, 0);
        run_coalesced_half(acc1, 1);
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
    //   - 2-stage double-buffered sB[2][32, 128] in sBuf0 (16 KB)
    //   - sx_hi[32, 64] + sx_lo[32, 64] in sBuf1 (8 KB)
    //   - Direct register -> XOR-swizzled sS_fp32 SMEM update (0 L1/L2 traffic!)
    //   - Skipped on the last chunk of the super-chunk.
    // -------------------------------------------------------------------------
    if (ch + 1 < ch_end) {
      const float dA_end = sdA[kChunkSize - 1];
      sw[tid] = expf(fminf(dA_end - sdA[tid], 0.0f)) * sdt[tid];
      __syncthreads();

      float s_acc[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) s_acc[i] = 0.0f;

      const __nv_bfloat16* B_base = B + static_cast<int64_t>(b) * seq_len * ngroups * nDim;
      __nv_bfloat16* sx_hi = sBuf1;
      __nv_bfloat16* sx_lo = sBuf1 + 32 * 64;
      const int row_inside = tid >> 3;  // 0..15
      const int col = (tid & 7) * 8;    // 0..56

      auto issue_b32 = [&](int stage, int k_base_s) {
        __nv_bfloat16* sB0 = sBuf0 + stage * (2 * 32 * 64);
        __nv_bfloat16* sB1 = sB0 + 32 * 64;
#pragma unroll
        for (int r0 = 0; r0 < 32; r0 += 16) {
          const int row = r0 + row_inside;
          const int swiz = swizzle_64_offset(row, col);
          const int t = ch * kChunkSize + k_base_s + row;
          const int64_t b_row_off = (static_cast<int64_t>(t) * ngroups + g) * nDim;
          const bool valid_b0 = (t < seq_len) && (col < nDim);
          cp_async_cg_16B(sB0 + swiz, valid_b0 ? (B_base + b_row_off + col) : B_base,
                          valid_b0 ? 16 : 0);
          const bool valid_b1 = (t < seq_len) && (64 + col < nDim);
          cp_async_cg_16B(sB1 + swiz, valid_b1 ? (B_base + b_row_off + 64 + col) : B_base,
                          valid_b1 ? 16 : 0);
        }
      };

#pragma unroll 1
      for (int step = 0; step < 4; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int k_base = step * 32;

        if (step + 1 < 4) {
          issue_b32(nxt, k_base + 32);
          cp_async_commit();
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

        if (step + 1 < 4) {
          cp_async_wait_group<1>();
        } else {
          cp_async_wait_group<0>();
        }
        fence_proxy_async_shared_cta();
        __syncthreads();

        // On step == 3, all threads have finished reading sCx: prefetch C[ch+1, n=0] -> sCx
        // so it overlaps with step=3 WGMMA + sS_fp32 update + ch+1 scalar loads.
        if (step == 3) {
          issue_c_tile(ch + 1, 0);
          cp_async_commit();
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
      const float decay = expf(fminf(dA_end, 0.0f));
      const int r0 = warp * 16 + (lane >> 2);
      const int r1 = r0 + 8;
#pragma unroll
      for (int atom_n = 0; atom_n < 16; ++atom_n) {
        const int c = atom_n * 8 + (lane & 3) * 2;
        float2 s0 = *reinterpret_cast<const float2*>(sS_fp32 + swizzle_s_fp32(r0, c));
        s0.x = decay * s0.x + s_acc[atom_n * 4 + 0];
        s0.y = decay * s0.y + s_acc[atom_n * 4 + 1];
        *reinterpret_cast<float2*>(sS_fp32 + swizzle_s_fp32(r0, c)) = s0;

        float2 s1 = *reinterpret_cast<const float2*>(sS_fp32 + swizzle_s_fp32(r1, c));
        s1.x = decay * s1.x + s_acc[atom_n * 4 + 2];
        s1.y = decay * s1.y + s_acc[atom_n * 4 + 3];
        *reinterpret_cast<float2*>(sS_fp32 + swizzle_s_fp32(r1, c)) = s1;
      }

      load_scalars(ch + 1);
      __syncthreads();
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
    cudaStream_t stream) {
  const bool valid =
      (num_sc >= 1) && (num_sc <= nchunks) && (nDim <= 128) && (dDim % 8 == 0) && (nDim % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(x) % 16 == 0) && (reinterpret_cast<uintptr_t>(B) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(C) % 16 == 0) && (reinterpret_cast<uintptr_t>(S_sc) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(CB) % 16 == 0) && (reinterpret_cast<uintptr_t>(out) % 16 == 0) &&
      (z == nullptr || reinterpret_cast<uintptr_t>(z) % 16 == 0);
  if (!valid) {
    return cudaErrorInvalidValue;
  }

  const int ndTiles = (dDim + 63) / 64;
  dim3 grid(num_sc, nheads * ndTiles, batch);
  dim3 block(128);

  constexpr int kSmemBytes = 76288;  // 74.5 KB (3 CTAs/SM = 228.9 KB <= 232.4 KB Hopper max SMEM)
  if (z != nullptr) {
    cudaError_t attr_err = ensure_dynamic_smem<super_chunk_scan_kernel<true>>(kSmemBytes);
    if (attr_err != cudaSuccess) return attr_err;
    super_chunk_scan_kernel<true>
        <<<grid, block, kSmemBytes, stream>>>(x, B, C, CB, dt_proc, dA_cs, S_sc, D, d_has_dDim, z,
                                              seq_len, nchunks, ngroups, dDim, ndTiles, nDim, out);
  } else {
    cudaError_t attr_err = ensure_dynamic_smem<super_chunk_scan_kernel<false>>(kSmemBytes);
    if (attr_err != cudaSuccess) return attr_err;
    super_chunk_scan_kernel<false>
        <<<grid, block, kSmemBytes, stream>>>(x, B, C, CB, dt_proc, dA_cs, S_sc, D, d_has_dDim, z,
                                              seq_len, nchunks, ngroups, dDim, ndTiles, nDim, out);
  }
  return cudaGetLastError();
}

}  // namespace flashinfer::sm90_ssd_combined
