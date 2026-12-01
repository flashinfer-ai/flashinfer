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
  const int warp = tid / kWarpSize;
  const int lane = tid % kWarpSize;
  const int idx = ch * kChunkSize + tid;

  const float* dt_base = dt + static_cast<int64_t>(b) * seq_len * nheads;

  float dt_val = 0.0f;
  float dA = 0.0f;

  if (idx < seq_len) {
    dt_val = dt_base[static_cast<int64_t>(idx) * nheads + h];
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

inline cudaError_t launch_chunk_state(const __nv_bfloat16* x,  // [batch, seq_len, nheads, dDim]
                                      const __nv_bfloat16* B,  // [batch, seq_len, ngroups, nDim]
                                      const float* dt_proc,    // [batch, nheads, nchunks, 128]
                                      const float* dA_cs,      // [batch, nheads, nchunks, 128]
                                      int batch, int seq_len, int nchunks, int nheads, int ngroups,
                                      int dDim, int nDim,
                                      float* S_local,  // [batch, nchunks, nheads, dDim, nDim]
                                      cudaStream_t stream) {
  dim3 grid(nchunks, nheads, batch);
  dim3 block(256);

  const int smem_bytes = kChunkSize * (dDim + nDim) * static_cast<int>(sizeof(__nv_bfloat16));
  const int static_smem_bytes = kChunkSize * static_cast<int>(sizeof(float));
  cudaError_t attr_err = ensure_dynamic_smem<chunk_state_kernel>(smem_bytes, static_smem_bytes);
  if (attr_err != cudaSuccess) return attr_err;

  chunk_state_kernel<<<grid, block, smem_bytes, stream>>>(x, B, dt_proc, dA_cs, seq_len, ngroups,
                                                          dDim, nDim, S_local);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Stage 2 (K2): pass_state
// ---------------------------------------------------------------------------

__global__ void pass_state_kernel(
    const float* __restrict__ S_local,     // [batch, nchunks, nheads, dDim, nDim]
    const float* __restrict__ dA_cs,       // [batch, nheads, nchunks, 128]
    const float* __restrict__ init_state,  // [batch, nheads, dDim, nDim] or nullptr
    int nchunks, int dDim, int nDim,
    float* __restrict__ S_in,        // [batch, nchunks, nheads, dDim, nDim]
    float* __restrict__ final_state  // [batch, nheads, dDim, nDim]
) {
  const int nheads = gridDim.y;
  const int b = blockIdx.z, h = blockIdx.y;

  const int state_elems = dDim * nDim;
  const int local_e_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_e_idx >= state_elems) return;

  const int64_t e_idx = (static_cast<int64_t>(b) * nheads + h) * state_elems + local_e_idx;
  float running = (init_state != nullptr) ? init_state[e_idx] : 0.0f;

  for (int ch = 0; ch < nchunks; ++ch) {
    const int64_t s_idx =
        ((static_cast<int64_t>(b) * nchunks + ch) * nheads + h) * state_elems + local_e_idx;
    S_in[s_idx] = running;

    const int64_t da_idx =
        ((static_cast<int64_t>(b) * nheads + h) * nchunks + ch) * kChunkSize + (kChunkSize - 1);
    const float dA_chunk_end = dA_cs[da_idx];

    running = expf(fminf(dA_chunk_end, 0.0f)) * running + S_local[s_idx];
  }

  final_state[e_idx] = running;
}

inline cudaError_t launch_pass_state(
    const float* S_local,     // [batch, nchunks, nheads, dDim, nDim]
    const float* dA_cs,       // [batch, nheads, nchunks, 128]
    const float* init_state,  // [batch, nheads, dDim, nDim] or nullptr
    int batch, int nchunks, int nheads, int dDim, int nDim,
    float* S_in,         // [batch, nchunks, nheads, dDim, nDim]
    float* final_state,  // [batch, nheads, dDim, nDim]
    cudaStream_t stream) {
  dim3 grid((dDim * nDim + 255) / 256, nheads, batch);
  dim3 block(256);

  pass_state_kernel<<<grid, block, 0, stream>>>(S_local, dA_cs, init_state, nchunks, dDim, nDim,
                                                S_in, final_state);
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
    const int idx = ch * kChunkSize + row;
    const int64_t elem_offset = (static_cast<int64_t>(idx) * ngroups + g) * nDim + col;

    sB[i] = (idx < seq_len) ? B_base[elem_offset] : __float2bfloat16(0.0f);
    sC[i] = (idx < seq_len) ? C_base[elem_offset] : __float2bfloat16(0.0f);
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
  dim3 grid(nchunks, nheads, batch);
  dim3 block(256);

  const int smem_bytes = kChunkSize * (dDim + nDim) * static_cast<int>(sizeof(__nv_bfloat16));
  const int static_smem_bytes = 2 * kChunkSize * static_cast<int>(sizeof(float));
  cudaError_t attr_err = ensure_dynamic_smem<chunk_scan_kernel>(smem_bytes, static_smem_bytes);
  if (attr_err != cudaSuccess) return attr_err;

  chunk_scan_kernel<<<grid, block, smem_bytes, stream>>>(
      x, C, CB, dt_proc, dA_cs, S_in, D, d_has_dDim, z, seq_len, ngroups, dDim, nDim, out);
  return cudaGetLastError();
}

}  // namespace flashinfer::sm90_ssd_combined
