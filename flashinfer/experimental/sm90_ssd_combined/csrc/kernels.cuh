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

#include <cmath>
#include <cstdint>

namespace flashinfer::sm90_ssd_combined {

constexpr int kChunkSize = 128;
constexpr int kWarpSize = 32;

template <typename KernelT>
inline cudaError_t ensure_dynamic_smem(KernelT kernel, int smem_bytes, int static_smem_bytes = 0) {
  if (smem_bytes + static_smem_bytes > 48 * 1024) {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  }
  return cudaSuccess;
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
  cudaError_t attr_err = ensure_dynamic_smem(chunk_state_kernel, smem_bytes, static_smem_bytes);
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

inline cudaError_t launch_bmm_cb(const __nv_bfloat16* B,  // [batch, seq_len, ngroups, nDim]
                                 const __nv_bfloat16* C,  // [batch, seq_len, ngroups, nDim]
                                 int batch, int seq_len, int nchunks, int ngroups, int nDim,
                                 float* CB,  // [batch, nchunks, ngroups, 128, 128]
                                 cudaStream_t stream) {
  dim3 grid(nchunks, ngroups, batch);
  dim3 block(256);

  const int smem_bytes = 2 * kChunkSize * nDim * static_cast<int>(sizeof(__nv_bfloat16));
  cudaError_t attr_err = ensure_dynamic_smem(bmm_cb_kernel, smem_bytes);
  if (attr_err != cudaSuccess) return attr_err;

  bmm_cb_kernel<<<grid, block, smem_bytes, stream>>>(B, C, seq_len, nDim, CB);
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
  cudaError_t attr_err = ensure_dynamic_smem(chunk_scan_kernel, smem_bytes, static_smem_bytes);
  if (attr_err != cudaSuccess) return attr_err;

  chunk_scan_kernel<<<grid, block, smem_bytes, stream>>>(
      x, C, CB, dt_proc, dA_cs, S_in, D, d_has_dDim, z, seq_len, ngroups, dDim, nDim, out);
  return cudaGetLastError();
}

}  // namespace flashinfer::sm90_ssd_combined
