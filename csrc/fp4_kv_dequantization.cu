/*
 * Copyright (c) 2025 by FlashInfer team.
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

// FP4 KV cache dequantization kernels with linear (non-swizzled) block scale layout.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include "flashinfer/utils.cuh"
#include "tvm_ffi_utils.h"

// Number of elements per block scale group
constexpr int NVFP4_BLOCK_SIZE = 16;

// Decode an E2M1 nibble in registers bit-for-bit (including -0.0f for nibble 8).
__device__ __forceinline__ float e2m1_nibble_to_float(uint32_t nibble) {
  const uint32_t mag = nibble & 0x7u;
  const uint32_t bits = (mag > 1u) ? (0x3f000000u + (mag << 22)) : (mag ? 0x3f000000u : 0u);
  return __uint_as_float(bits | ((nibble & 0x8u) << 28));
}

__device__ __forceinline__ float decode_fp8_e4m3_scale(uint8_t scale_byte) {
  return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&scale_byte));
}

template <typename OutType>
__device__ __forceinline__ uint32_t pack_pair_to_u32(float v0, float v1) {
  if constexpr (std::is_same_v<OutType, __nv_bfloat16>) {
    __nv_bfloat162 packed = __float22bfloat162_rn(make_float2(v0, v1));
    return *reinterpret_cast<const uint32_t*>(&packed);
  } else {
    half2 packed = __float22half2_rn(make_float2(v0, v1));
    return *reinterpret_cast<const uint32_t*>(&packed);
  }
}

template <typename OutType>
__device__ __forceinline__ uint4 dequant_fp4x8_to_uint4(uint32_t packed_fp4, float block_scale,
                                                        float global_scale) {
  uint4 out;
  out.x = pack_pair_to_u32<OutType>(
      e2m1_nibble_to_float(packed_fp4 & 0xfu) * block_scale * global_scale,
      e2m1_nibble_to_float((packed_fp4 >> 4) & 0xfu) * block_scale * global_scale);
  out.y = pack_pair_to_u32<OutType>(
      e2m1_nibble_to_float((packed_fp4 >> 8) & 0xfu) * block_scale * global_scale,
      e2m1_nibble_to_float((packed_fp4 >> 12) & 0xfu) * block_scale * global_scale);
  out.z = pack_pair_to_u32<OutType>(
      e2m1_nibble_to_float((packed_fp4 >> 16) & 0xfu) * block_scale * global_scale,
      e2m1_nibble_to_float((packed_fp4 >> 20) & 0xfu) * block_scale * global_scale);
  out.w = pack_pair_to_u32<OutType>(
      e2m1_nibble_to_float((packed_fp4 >> 24) & 0xfu) * block_scale * global_scale,
      e2m1_nibble_to_float((packed_fp4 >> 28) & 0xfu) * block_scale * global_scale);
  return out;
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* ptr) {
  return static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8) |
         (static_cast<uint32_t>(ptr[2]) << 16) | (static_cast<uint32_t>(ptr[3]) << 24);
}

template <typename OutType>
__device__ __forceinline__ void dequant_row_slice_8(const uint8_t* __restrict__ row_fp4,
                                                    uint8_t scale_byte, float global_scale,
                                                    OutType* __restrict__ dst, int vec_idx,
                                                    bool aligned_fp4, bool aligned_out) {
  const uint32_t packed_fp4 = aligned_fp4
                                  ? __ldg(reinterpret_cast<const uint32_t*>(row_fp4) + vec_idx)
                                  : load_u32_unaligned(row_fp4 + vec_idx * 4);
  const float block_scale = decode_fp8_e4m3_scale(scale_byte);
  const uint4 out_vec = dequant_fp4x8_to_uint4<OutType>(packed_fp4, block_scale, global_scale);
  if (aligned_out) {
    __stcs(reinterpret_cast<uint4*>(dst) + vec_idx, out_vec);
  } else {
    const OutType* src = reinterpret_cast<const OutType*>(&out_vec);
    OutType* out_ptr = dst + vec_idx * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_ptr[i] = src[i];
    }
  }
}

// Dense NVFP4 KV dequantization for K >= 2048 (vecs_per_row >= BLOCK_SIZE): 8 elts/thread via __ldg.
template <typename OutType, int BLOCK_SIZE = 256>
__global__ __launch_bounds__(BLOCK_SIZE) void nvfp4_dequant_2d_kernel(
    const uint8_t* __restrict__ fp4_data, const uint8_t* __restrict__ block_scales,
    const float* __restrict__ global_scale_ptr, OutType* __restrict__ output, const int K_packed,
    const int K_scales, const int vecs_per_row) {
  const int64_t row = blockIdx.x;
  const int vec_idx = blockIdx.y * BLOCK_SIZE + threadIdx.x;
  if (vec_idx >= vecs_per_row) return;

  const float global_scale = __ldg(global_scale_ptr);
  const uint8_t* row_fp4 = fp4_data + row * K_packed;
  const uint8_t scale_byte = __ldg(block_scales + row * K_scales + (vec_idx >> 1));
  dequant_row_slice_8<OutType>(row_fp4, scale_byte, global_scale, output + row * (K_packed * 2),
                               vec_idx, true, true);
}

// Flat dense kernel for power-of-2 K < 2048: packs short rows per CTA with shift/mask indexing.
template <typename OutType, int BLOCK_SIZE = 256>
__global__ __launch_bounds__(BLOCK_SIZE) void nvfp4_dequant_flat_pow2_kernel(
    const uint8_t* __restrict__ fp4_data, const uint8_t* __restrict__ block_scales,
    const float* __restrict__ global_scale_ptr, OutType* __restrict__ output,
    const int64_t total_rows, const int K_packed, const int K_scales, const int log2_vecs_per_row) {
  constexpr int LOG2_BLOCK_SIZE = (BLOCK_SIZE == 256) ? 8 : 7;
  const int vec_idx = threadIdx.x & ((1 << log2_vecs_per_row) - 1);
  const int64_t row = (static_cast<int64_t>(blockIdx.x) << (LOG2_BLOCK_SIZE - log2_vecs_per_row)) +
                      (threadIdx.x >> log2_vecs_per_row);
  if (row >= total_rows) return;

  const float global_scale = __ldg(global_scale_ptr);
  const uint8_t* row_fp4 = fp4_data + row * K_packed;
  const uint8_t scale_byte = __ldg(block_scales + row * K_scales + (vec_idx >> 1));
  dequant_row_slice_8<OutType>(row_fp4, scale_byte, global_scale, output + row * (K_packed * 2),
                               vec_idx, true, true);
}

// Generic flat dense kernel for non-power-of-2 small K (e.g., K = 48, 96, 192) or unaligned views.
template <typename OutType, int BLOCK_SIZE = 256>
__global__ __launch_bounds__(BLOCK_SIZE) void nvfp4_dequant_flat_kernel(
    const uint8_t* __restrict__ fp4_data, const uint8_t* __restrict__ block_scales,
    const float* __restrict__ global_scale_ptr, OutType* __restrict__ output,
    const int64_t total_vecs, const int K_packed, const int K_scales, const int vecs_per_row,
    const bool aligned_fp4, const bool aligned_out) {
  const int64_t global_vec = static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE + threadIdx.x;
  if (global_vec >= total_vecs) return;

  const int64_t row = global_vec / vecs_per_row;
  const int vec_idx = static_cast<int>(global_vec - row * vecs_per_row);
  const float global_scale = __ldg(global_scale_ptr);
  const uint8_t* row_fp4 = fp4_data + row * K_packed;
  const uint8_t scale_byte = __ldg(block_scales + row * K_scales + (vec_idx >> 1));
  dequant_row_slice_8<OutType>(row_fp4, scale_byte, global_scale, output + row * (K_packed * 2),
                               vec_idx, aligned_fp4, aligned_out);
}

// Fused K+V 3D-grid paged NVFP4 KV dequantization for equal head_dims and batch_size <= 65535.
template <typename OutType, typename IdType, int BLOCK_SIZE>
__global__ __launch_bounds__(BLOCK_SIZE) void nvfp4_paged_dequant_fused_kv_3d_kernel(
    const uint8_t* __restrict__ paged_k_cache, const uint8_t* __restrict__ paged_v_cache,
    const uint8_t* __restrict__ paged_k_scales, const uint8_t* __restrict__ paged_v_scales,
    const IdType* __restrict__ block_tables, const int32_t* __restrict__ seq_lens,
    const float* __restrict__ k_global_scale_ptr, const float* __restrict__ v_global_scale_ptr,
    OutType* __restrict__ output_k, OutType* __restrict__ output_v, const int max_seq_len,
    const int block_table_stride, const int num_pages, const int page_size, const int num_heads,
    const int head_dim, const int vecs_per_head, const int tokens_per_block,
    const int64_t k_stride_page, const int64_t k_stride_n, const int64_t k_stride_h,
    const int64_t v_stride_page, const int64_t v_stride_n, const int64_t v_stride_h,
    const int64_t ks_stride_page, const int64_t ks_stride_n, const int64_t ks_stride_h,
    const int64_t vs_stride_page, const int64_t vs_stride_n, const int64_t vs_stride_h) {
  const int batch = blockIdx.z;
  const int seq_len = __ldg(seq_lens + batch);
  const int token = blockIdx.x * tokens_per_block;
  if (token >= seq_len) return;

  const int page_offset = token / page_size;
  const int entry_idx = token - page_offset * page_size;
  const IdType page =
      __ldg(block_tables + static_cast<int64_t>(batch) * block_table_stride + page_offset);
  if (tokens_per_block == 1 && (page < 0 || page >= num_pages)) return;

  const bool packed = static_cast<int64_t>(num_heads) * vecs_per_head <= BLOCK_SIZE;
  int local_tok = 0;
  int head = 0;
  int vec_idx = 0;
  if (packed) {
    const int local_tid = threadIdx.x;
    const int threads_per_tok = num_heads * vecs_per_head;
    local_tok = local_tid / threads_per_tok;
    if (local_tok >= tokens_per_block) return;
    const int rem = local_tid - local_tok * threads_per_tok;
    head = rem / vecs_per_head;
    vec_idx = rem - head * vecs_per_head;
  } else if (vecs_per_head <= BLOCK_SIZE) {
    const int heads_per_block = BLOCK_SIZE / vecs_per_head;
    const int local_head = threadIdx.x / vecs_per_head;
    head = blockIdx.y * heads_per_block + local_head;
    vec_idx = threadIdx.x - local_head * vecs_per_head;
    if (local_head >= heads_per_block || head >= num_heads) return;
  } else {
    head = blockIdx.y;
  }

  const int tok = token + local_tok;
  if (tok >= max_seq_len || tok >= seq_len) return;
  if (packed && head >= num_heads) return;

  // When tokens_per_block > 1 crosses a page boundary, resolve each token's page independently.
  IdType tok_page = page;
  int tok_entry = entry_idx + local_tok;
  if (local_tok > 0 && tok_entry >= page_size) {
    const int po = tok / page_size;
    tok_entry = tok - po * page_size;
    tok_page = __ldg(block_tables + static_cast<int64_t>(batch) * block_table_stride + po);
  }
  if (tok_page < 0 || tok_page >= num_pages) return;

  const int64_t k_cache_base = static_cast<int64_t>(tok_page) * k_stride_page +
                               static_cast<int64_t>(tok_entry) * k_stride_n +
                               static_cast<int64_t>(head) * k_stride_h;
  const int64_t v_cache_base = static_cast<int64_t>(tok_page) * v_stride_page +
                               static_cast<int64_t>(tok_entry) * v_stride_n +
                               static_cast<int64_t>(head) * v_stride_h;
  const int64_t k_scale_base = static_cast<int64_t>(tok_page) * ks_stride_page +
                               static_cast<int64_t>(tok_entry) * ks_stride_n +
                               static_cast<int64_t>(head) * ks_stride_h;
  const int64_t v_scale_base = static_cast<int64_t>(tok_page) * vs_stride_page +
                               static_cast<int64_t>(tok_entry) * vs_stride_n +
                               static_cast<int64_t>(head) * vs_stride_h;

  const uint8_t* k_fp4 = paged_k_cache + k_cache_base;
  const uint8_t* v_fp4 = paged_v_cache + v_cache_base;
  const uint8_t* k_sf = paged_k_scales + k_scale_base;
  const uint8_t* v_sf = paged_v_scales + v_scale_base;

  const int64_t out_base =
      ((static_cast<int64_t>(batch) * max_seq_len + tok) * num_heads + head) * head_dim;
  OutType* k_out = output_k + out_base;
  OutType* v_out = output_v + out_base;

  const bool k_aligned_fp4 = (reinterpret_cast<uintptr_t>(k_fp4) & 3u) == 0;
  const bool v_aligned_fp4 = (reinterpret_cast<uintptr_t>(v_fp4) & 3u) == 0;
  const bool k_aligned_out = (reinterpret_cast<uintptr_t>(k_out) & 15u) == 0;
  const bool v_aligned_out = (reinterpret_cast<uintptr_t>(v_out) & 15u) == 0;

  const float k_global_scale = __ldg(k_global_scale_ptr);
  const float v_global_scale = __ldg(v_global_scale_ptr);

  if (vecs_per_head <= BLOCK_SIZE) {
    dequant_row_slice_8<OutType>(k_fp4, __ldg(k_sf + (vec_idx >> 1)), k_global_scale, k_out,
                                 vec_idx, k_aligned_fp4, k_aligned_out);
    dequant_row_slice_8<OutType>(v_fp4, __ldg(v_sf + (vec_idx >> 1)), v_global_scale, v_out,
                                 vec_idx, v_aligned_fp4, v_aligned_out);
  } else {
    for (int vi = threadIdx.x; vi < vecs_per_head; vi += BLOCK_SIZE) {
      dequant_row_slice_8<OutType>(k_fp4, __ldg(k_sf + (vi >> 1)), k_global_scale, k_out, vi,
                                   k_aligned_fp4, k_aligned_out);
      dequant_row_slice_8<OutType>(v_fp4, __ldg(v_sf + (vi >> 1)), v_global_scale, v_out, vi,
                                   v_aligned_fp4, v_aligned_out);
    }
  }
}

// Single-tensor 3D-grid paged NVFP4 KV dequantization (used when k_head_dim != v_head_dim).
template <typename OutType, typename IdType, int BLOCK_SIZE>
__global__ __launch_bounds__(BLOCK_SIZE) void nvfp4_paged_dequant_single_3d_kernel(
    const uint8_t* __restrict__ paged_cache, const uint8_t* __restrict__ paged_scales,
    const IdType* __restrict__ block_tables, const int32_t* __restrict__ seq_lens,
    const float* __restrict__ global_scale_ptr, OutType* __restrict__ output, const int max_seq_len,
    const int block_table_stride, const int num_pages, const int page_size, const int num_heads,
    const int head_dim, const int vecs_per_head, const int tokens_per_block,
    const int64_t cache_stride_page, const int64_t cache_stride_n, const int64_t cache_stride_h,
    const int64_t scale_stride_page, const int64_t scale_stride_n, const int64_t scale_stride_h) {
  const int batch = blockIdx.z;
  const int seq_len = __ldg(seq_lens + batch);
  const int token = blockIdx.x * tokens_per_block;
  if (token >= seq_len) return;

  const int page_offset = token / page_size;
  const int entry_idx = token - page_offset * page_size;
  const IdType page =
      __ldg(block_tables + static_cast<int64_t>(batch) * block_table_stride + page_offset);
  if (tokens_per_block == 1 && (page < 0 || page >= num_pages)) return;

  const bool packed = static_cast<int64_t>(num_heads) * vecs_per_head <= BLOCK_SIZE;
  int local_tok = 0;
  int head = 0;
  int vec_idx = 0;
  if (packed) {
    const int local_tid = threadIdx.x;
    const int threads_per_tok = num_heads * vecs_per_head;
    local_tok = local_tid / threads_per_tok;
    if (local_tok >= tokens_per_block) return;
    const int rem = local_tid - local_tok * threads_per_tok;
    head = rem / vecs_per_head;
    vec_idx = rem - head * vecs_per_head;
  } else if (vecs_per_head <= BLOCK_SIZE) {
    const int heads_per_block = BLOCK_SIZE / vecs_per_head;
    const int local_head = threadIdx.x / vecs_per_head;
    head = blockIdx.y * heads_per_block + local_head;
    vec_idx = threadIdx.x - local_head * vecs_per_head;
    if (local_head >= heads_per_block || head >= num_heads) return;
  } else {
    head = blockIdx.y;
  }

  const int tok = token + local_tok;
  if (tok >= max_seq_len || tok >= seq_len) return;
  if (packed && head >= num_heads) return;

  IdType tok_page = page;
  int tok_entry = entry_idx + local_tok;
  if (local_tok > 0 && tok_entry >= page_size) {
    const int po = tok / page_size;
    tok_entry = tok - po * page_size;
    tok_page = __ldg(block_tables + static_cast<int64_t>(batch) * block_table_stride + po);
  }
  if (tok_page < 0 || tok_page >= num_pages) return;

  const int64_t cache_base = static_cast<int64_t>(tok_page) * cache_stride_page +
                             static_cast<int64_t>(tok_entry) * cache_stride_n +
                             static_cast<int64_t>(head) * cache_stride_h;
  const int64_t scale_base = static_cast<int64_t>(tok_page) * scale_stride_page +
                             static_cast<int64_t>(tok_entry) * scale_stride_n +
                             static_cast<int64_t>(head) * scale_stride_h;

  const uint8_t* row_fp4 = paged_cache + cache_base;
  const uint8_t* row_scales = paged_scales + scale_base;
  OutType* row_output =
      output + ((static_cast<int64_t>(batch) * max_seq_len + tok) * num_heads + head) * head_dim;

  const bool aligned_fp4 = (reinterpret_cast<uintptr_t>(row_fp4) & 3u) == 0;
  const bool aligned_out = (reinterpret_cast<uintptr_t>(row_output) & 15u) == 0;
  const float global_scale = __ldg(global_scale_ptr);

  if (vecs_per_head <= BLOCK_SIZE) {
    dequant_row_slice_8<OutType>(row_fp4, __ldg(row_scales + (vec_idx >> 1)), global_scale,
                                 row_output, vec_idx, aligned_fp4, aligned_out);
  } else {
    for (int vi = threadIdx.x; vi < vecs_per_head; vi += BLOCK_SIZE) {
      dequant_row_slice_8<OutType>(row_fp4, __ldg(row_scales + (vi >> 1)), global_scale, row_output,
                                   vi, aligned_fp4, aligned_out);
    }
  }
}

// Fallback 1D paged kernel for batch_size > 65535 or head_blocks > 65535.
template <typename OutType, typename IdType, int MAX_THREADS = 256>
__global__ __launch_bounds__(MAX_THREADS) void nvfp4_paged_dequant_single_1d_kernel(
    const uint8_t* __restrict__ paged_cache, const uint8_t* __restrict__ paged_scales,
    const IdType* __restrict__ block_tables, const int32_t* __restrict__ seq_lens,
    const float* __restrict__ global_scale_ptr, OutType* __restrict__ output,
    const int64_t total_rows, const int max_seq_len, const int block_table_stride,
    const int num_pages, const int page_size, const int num_heads, const int head_dim,
    const int vecs_per_head, const int64_t cache_stride_page, const int64_t cache_stride_n,
    const int64_t cache_stride_h, const int64_t scale_stride_page, const int64_t scale_stride_n,
    const int64_t scale_stride_h) {
  const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= static_cast<uint32_t>(total_rows)) return;

  const int head = static_cast<int>(row % static_cast<uint32_t>(num_heads));
  const uint32_t batch_token = row / static_cast<uint32_t>(num_heads);
  const int token = static_cast<int>(batch_token % static_cast<uint32_t>(max_seq_len));
  const int batch = static_cast<int>(batch_token / static_cast<uint32_t>(max_seq_len));
  if (token >= __ldg(seq_lens + batch)) return;

  const int page_offset = token / page_size;
  const int entry_idx = token - page_offset * page_size;
  const IdType page =
      __ldg(block_tables + static_cast<int64_t>(batch) * block_table_stride + page_offset);
  if (page < 0 || page >= num_pages) return;

  const uint8_t* row_fp4 = paged_cache + static_cast<int64_t>(page) * cache_stride_page +
                           static_cast<int64_t>(entry_idx) * cache_stride_n +
                           static_cast<int64_t>(head) * cache_stride_h;
  const uint8_t* row_scales = paged_scales + static_cast<int64_t>(page) * scale_stride_page +
                              static_cast<int64_t>(entry_idx) * scale_stride_n +
                              static_cast<int64_t>(head) * scale_stride_h;
  OutType* row_output =
      output + ((static_cast<int64_t>(batch) * max_seq_len + token) * num_heads + head) * head_dim;

  const bool aligned_fp4 = (reinterpret_cast<uintptr_t>(row_fp4) & 3u) == 0;
  const bool aligned_out = (reinterpret_cast<uintptr_t>(row_output) & 15u) == 0;
  const float global_scale = __ldg(global_scale_ptr);

  for (int vi = threadIdx.x; vi < vecs_per_head; vi += blockDim.x) {
    dequant_row_slice_8<OutType>(row_fp4, __ldg(row_scales + (vi >> 1)), global_scale, row_output,
                                 vi, aligned_fp4, aligned_out);
  }
}

void nvfp4_kv_dequant(TensorView fp4_data, TensorView block_scales, TensorView global_scale,
                      TensorView output) {
  CHECK_INPUT(fp4_data);
  CHECK_INPUT(block_scales);
  CHECK_CUDA(global_scale);
  CHECK_INPUT(output);

  const int M = fp4_data.size(0);
  const int K = fp4_data.size(1) * 2;

  TVM_FFI_ICHECK(fp4_data.ndim() == 2) << "fp4_data must be 2D";
  TVM_FFI_ICHECK(block_scales.ndim() == 2) << "block_scales must be 2D";
  TVM_FFI_ICHECK(output.ndim() == 2) << "output must be 2D";
  TVM_FFI_ICHECK(output.size(0) == M) << "output row count mismatch";
  TVM_FFI_ICHECK(output.size(1) == K) << "output column count mismatch";
  TVM_FFI_ICHECK(block_scales.size(0) == M) << "block_scales row count mismatch";
  TVM_FFI_ICHECK(K % NVFP4_BLOCK_SIZE == 0)
      << "K dimension must be divisible by " << NVFP4_BLOCK_SIZE;
  TVM_FFI_ICHECK(block_scales.size(1) == K / NVFP4_BLOCK_SIZE)
      << "block_scales column count mismatch";
  TVM_FFI_ICHECK(block_scales.device().device_id == fp4_data.device().device_id)
      << "block_scales must be on the same device as fp4_data";
  TVM_FFI_ICHECK(global_scale.device().device_id == fp4_data.device().device_id)
      << "global_scale must be on the same device as fp4_data";
  TVM_FFI_ICHECK(output.device().device_id == fp4_data.device().device_id)
      << "output must be on the same device as fp4_data";

  ffi::CUDADeviceGuard device_guard(fp4_data.device().device_id);
  cudaStream_t stream = get_stream(fp4_data.device());

  if (M == 0 || K == 0) {
    return;
  }

  const float* scale_ptr = static_cast<const float*>(global_scale.data_ptr());
  const int K_packed = K / 2;
  const int K_scales = K / NVFP4_BLOCK_SIZE;
  const int vecs_per_row = K / 8;
  const bool aligned_fp4 = (reinterpret_cast<uintptr_t>(fp4_data.data_ptr()) & 3u) == 0;
  const bool aligned_out = (reinterpret_cast<uintptr_t>(output.data_ptr()) & 15u) == 0;

  constexpr int BLOCK_SIZE = 256;

  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(output.dtype(), c_type, [&] {
    if (aligned_fp4 && aligned_out && vecs_per_row >= BLOCK_SIZE) {
      dim3 grid(M, (vecs_per_row + BLOCK_SIZE - 1) / BLOCK_SIZE);
      nvfp4_dequant_2d_kernel<c_type, BLOCK_SIZE><<<grid, BLOCK_SIZE, 0, stream>>>(
          static_cast<const uint8_t*>(fp4_data.data_ptr()),
          static_cast<const uint8_t*>(block_scales.data_ptr()), scale_ptr,
          static_cast<c_type*>(output.data_ptr()), K_packed, K_scales, vecs_per_row);
    } else if (aligned_fp4 && aligned_out && vecs_per_row < BLOCK_SIZE &&
               (vecs_per_row & (vecs_per_row - 1)) == 0) {
      const int log2_vpr = __builtin_ctz(vecs_per_row);
      const int rows_per_block = BLOCK_SIZE >> log2_vpr;
      const int blocks =
          static_cast<int>((static_cast<int64_t>(M) + rows_per_block - 1) / rows_per_block);
      nvfp4_dequant_flat_pow2_kernel<c_type, BLOCK_SIZE><<<blocks, BLOCK_SIZE, 0, stream>>>(
          static_cast<const uint8_t*>(fp4_data.data_ptr()),
          static_cast<const uint8_t*>(block_scales.data_ptr()), scale_ptr,
          static_cast<c_type*>(output.data_ptr()), static_cast<int64_t>(M), K_packed, K_scales,
          log2_vpr);
    } else {
      const int64_t total_vecs = static_cast<int64_t>(M) * vecs_per_row;
      const int blocks = static_cast<int>((total_vecs + BLOCK_SIZE - 1) / BLOCK_SIZE);
      nvfp4_dequant_flat_kernel<c_type, BLOCK_SIZE><<<blocks, BLOCK_SIZE, 0, stream>>>(
          static_cast<const uint8_t*>(fp4_data.data_ptr()),
          static_cast<const uint8_t*>(block_scales.data_ptr()), scale_ptr,
          static_cast<c_type*>(output.data_ptr()), total_vecs, K_packed, K_scales, vecs_per_row,
          aligned_fp4, aligned_out);
    }
    FLASHINFER_CUDA_CHECK(cudaGetLastError());
    return true;
  });
}

void nvfp4_paged_kv_dequant(TensorView paged_k_cache, TensorView paged_v_cache, TensorView k_scales,
                            TensorView v_scales, TensorView block_tables, TensorView seq_lens,
                            TensorView k_global_scale, TensorView v_global_scale,
                            TensorView output_k, TensorView output_v, int64_t kv_layout) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(paged_k_cache);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(paged_v_cache);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(k_scales);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(v_scales);
  CHECK_CUDA(block_tables);
  CHECK_INPUT(seq_lens);
  CHECK_CUDA(k_global_scale);
  CHECK_CUDA(v_global_scale);
  CHECK_CUDA(output_k);
  CHECK_CUDA(output_v);

  TVM_FFI_ICHECK(kv_layout == 0 || kv_layout == 1)
      << "kv_layout must be 0 (NHD) or 1 (HND), got " << kv_layout;
  TVM_FFI_ICHECK(paged_k_cache.ndim() == 4) << "paged_k_cache must be 4D";
  TVM_FFI_ICHECK(paged_v_cache.ndim() == 4) << "paged_v_cache must be 4D";
  TVM_FFI_ICHECK(k_scales.ndim() == 4) << "k_scales must be 4D";
  TVM_FFI_ICHECK(v_scales.ndim() == 4) << "v_scales must be 4D";
  TVM_FFI_ICHECK(block_tables.ndim() == 2) << "block_tables must be 2D";
  TVM_FFI_ICHECK(seq_lens.ndim() == 1) << "seq_lens must be 1D";
  TVM_FFI_ICHECK(output_k.ndim() == 4) << "output_k must be 4D";
  TVM_FFI_ICHECK(output_v.ndim() == 4) << "output_v must be 4D";

  TVM_FFI_ICHECK(paged_k_cache.dtype() == dl_uint8) << "paged_k_cache must have dtype uint8";
  TVM_FFI_ICHECK(paged_v_cache.dtype() == dl_uint8) << "paged_v_cache must have dtype uint8";
  TVM_FFI_ICHECK(k_scales.dtype() == dl_float8_e4m3fn || k_scales.dtype() == dl_uint8)
      << "k_scales must have dtype float8_e4m3fn or uint8";
  TVM_FFI_ICHECK(v_scales.dtype() == dl_float8_e4m3fn || v_scales.dtype() == dl_uint8)
      << "v_scales must have dtype float8_e4m3fn or uint8";
  TVM_FFI_ICHECK(seq_lens.dtype() == dl_int32) << "seq_lens must have dtype int32";
  TVM_FFI_ICHECK(k_global_scale.dtype() == dl_float32) << "k_global_scale must have dtype float32";
  TVM_FFI_ICHECK(v_global_scale.dtype() == dl_float32) << "v_global_scale must have dtype float32";
  TVM_FFI_ICHECK(k_global_scale.numel() == 1) << "k_global_scale must be a scalar tensor";
  TVM_FFI_ICHECK(v_global_scale.numel() == 1) << "v_global_scale must be a scalar tensor";
  TVM_FFI_ICHECK(output_k.dtype() == output_v.dtype())
      << "output_k and output_v must have the same dtype";

  const int num_pages = paged_k_cache.size(0);
  const int page_size = kv_layout == 1 ? paged_k_cache.size(2) : paged_k_cache.size(1);
  const int num_heads = kv_layout == 1 ? paged_k_cache.size(1) : paged_k_cache.size(2);
  const int k_packed_dim = paged_k_cache.size(3);
  const int v_packed_dim = paged_v_cache.size(3);
  const int k_head_dim = k_packed_dim * 2;
  const int v_head_dim = v_packed_dim * 2;
  const int k_scale_dim = k_scales.size(3);
  const int v_scale_dim = v_scales.size(3);

  TVM_FFI_ICHECK(k_head_dim > 0) << "k_head_dim must be positive";
  TVM_FFI_ICHECK(v_head_dim > 0) << "v_head_dim must be positive";
  TVM_FFI_ICHECK(k_head_dim % NVFP4_BLOCK_SIZE == 0)
      << "k_head_dim must be divisible by " << NVFP4_BLOCK_SIZE;
  TVM_FFI_ICHECK(v_head_dim % NVFP4_BLOCK_SIZE == 0)
      << "v_head_dim must be divisible by " << NVFP4_BLOCK_SIZE;
  TVM_FFI_ICHECK(k_scale_dim == k_head_dim / NVFP4_BLOCK_SIZE)
      << "k_scales last dim must be k_head_dim / " << NVFP4_BLOCK_SIZE;
  TVM_FFI_ICHECK(v_scale_dim == v_head_dim / NVFP4_BLOCK_SIZE)
      << "v_scales last dim must be v_head_dim / " << NVFP4_BLOCK_SIZE;

  const int batch_size = output_k.size(0);
  const int max_seq_len = output_k.size(1);

  TVM_FFI_ICHECK(output_k.size(2) == num_heads) << "output_k num_heads mismatch";
  TVM_FFI_ICHECK(output_k.size(3) == k_head_dim) << "output_k head_dim mismatch";
  TVM_FFI_ICHECK(output_v.size(0) == batch_size) << "output_v batch_size mismatch";
  TVM_FFI_ICHECK(output_v.size(1) == max_seq_len) << "output_v max_seq_len mismatch";
  TVM_FFI_ICHECK(output_v.size(2) == num_heads) << "output_v num_heads mismatch";
  TVM_FFI_ICHECK(output_v.size(3) == v_head_dim) << "output_v head_dim mismatch";

  TVM_FFI_ICHECK(block_tables.size(0) == batch_size) << "block_tables batch_size mismatch";
  TVM_FFI_ICHECK(seq_lens.size(0) == batch_size) << "seq_lens batch_size mismatch";

  auto check_cache_shape = [&](TensorView data, TensorView scales, const int packed_dim,
                               const int scale_dim, const char* name) {
    TVM_FFI_ICHECK(data.size(0) == num_pages) << name << " page count mismatch";
    TVM_FFI_ICHECK(scales.size(0) == num_pages) << name << " scale page count mismatch";
    if (kv_layout == 0) {
      TVM_FFI_ICHECK(data.size(1) == page_size) << name << " page_size mismatch";
      TVM_FFI_ICHECK(data.size(2) == num_heads) << name << " num_heads mismatch";
      TVM_FFI_ICHECK(data.size(3) == packed_dim) << name << " packed_dim mismatch";
      TVM_FFI_ICHECK(scales.size(1) == page_size) << name << " scale page_size mismatch";
      TVM_FFI_ICHECK(scales.size(2) == num_heads) << name << " scale num_heads mismatch";
      TVM_FFI_ICHECK(scales.size(3) == scale_dim) << name << " scale_dim mismatch";
    } else {
      TVM_FFI_ICHECK(data.size(1) == num_heads) << name << " num_heads mismatch";
      TVM_FFI_ICHECK(data.size(2) == page_size) << name << " page_size mismatch";
      TVM_FFI_ICHECK(data.size(3) == packed_dim) << name << " packed_dim mismatch";
      TVM_FFI_ICHECK(scales.size(1) == num_heads) << name << " scale num_heads mismatch";
      TVM_FFI_ICHECK(scales.size(2) == page_size) << name << " scale page_size mismatch";
      TVM_FFI_ICHECK(scales.size(3) == scale_dim) << name << " scale_dim mismatch";
    }
  };
  check_cache_shape(paged_k_cache, k_scales, k_packed_dim, k_scale_dim, "K cache");
  check_cache_shape(paged_v_cache, v_scales, v_packed_dim, v_scale_dim, "V cache");

  CHECK_DEVICE(paged_k_cache, paged_v_cache);
  CHECK_DEVICE(paged_k_cache, k_scales);
  CHECK_DEVICE(paged_k_cache, v_scales);
  CHECK_DEVICE(paged_k_cache, block_tables);
  CHECK_DEVICE(paged_k_cache, seq_lens);
  CHECK_DEVICE(paged_k_cache, k_global_scale);
  CHECK_DEVICE(paged_k_cache, v_global_scale);
  CHECK_DEVICE(paged_k_cache, output_k);
  CHECK_DEVICE(paged_k_cache, output_v);

  auto k_strides = paged_k_cache.strides();
  auto v_strides = paged_v_cache.strides();
  auto k_scale_strides = k_scales.strides();
  auto v_scale_strides = v_scales.strides();
  const int64_t k_stride_page = k_strides[0];
  const int64_t k_stride_n = kv_layout == 1 ? k_strides[2] : k_strides[1];
  const int64_t k_stride_h = kv_layout == 1 ? k_strides[1] : k_strides[2];
  const int64_t v_stride_page = v_strides[0];
  const int64_t v_stride_n = kv_layout == 1 ? v_strides[2] : v_strides[1];
  const int64_t v_stride_h = kv_layout == 1 ? v_strides[1] : v_strides[2];
  const int64_t k_scale_stride_page = k_scale_strides[0];
  const int64_t k_scale_stride_n = kv_layout == 1 ? k_scale_strides[2] : k_scale_strides[1];
  const int64_t k_scale_stride_h = kv_layout == 1 ? k_scale_strides[1] : k_scale_strides[2];
  const int64_t v_scale_stride_page = v_scale_strides[0];
  const int64_t v_scale_stride_n = kv_layout == 1 ? v_scale_strides[2] : v_scale_strides[1];
  const int64_t v_scale_stride_h = kv_layout == 1 ? v_scale_strides[1] : v_scale_strides[2];

  ffi::CUDADeviceGuard device_guard(paged_k_cache.device().device_id);
  cudaStream_t stream = get_stream(paged_k_cache.device());

  if (batch_size == 0 || max_seq_len == 0 || num_heads == 0) {
    return;
  }

  TVM_FFI_ICHECK(page_size > 0) << "page_size must be positive";
  const int64_t min_blocks_per_seq =
      (static_cast<int64_t>(max_seq_len) + page_size - 1) / page_size;
  TVM_FFI_ICHECK(block_tables.size(1) >= min_blocks_per_seq)
      << "block_tables column count insufficient for max_seq_len";

  CHECK_INPUT(block_tables);
  CHECK_INPUT(output_k);
  CHECK_INPUT(output_v);

  const int k_vecs_per_head = k_head_dim / 8;
  const int v_vecs_per_head = v_head_dim / 8;

  DISPATCH_DLPACK_IDTYPE_TO_CTYPE(block_tables.dtype(), id_type, [&] {
    DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(output_k.dtype(), out_type, [&] {
      if (k_head_dim == v_head_dim) {
        const int64_t threads_per_tok = static_cast<int64_t>(num_heads) * k_vecs_per_head;
        const int block_size = (threads_per_tok <= 128) ? 128 : 256;
        const int tokens_per_block =
            (threads_per_tok <= block_size) ? static_cast<int>(block_size / threads_per_tok) : 1;
        const int64_t heads_per_block =
            (k_vecs_per_head < block_size) ? (block_size / k_vecs_per_head) : 1;
        const int64_t head_blocks =
            (threads_per_tok <= block_size)
                ? 1
                : (static_cast<int64_t>(num_heads) + heads_per_block - 1) / heads_per_block;

        if (batch_size <= 65535 && head_blocks <= 65535) {
          const int token_blocks = (max_seq_len + tokens_per_block - 1) / tokens_per_block;
          dim3 grid(token_blocks, static_cast<unsigned int>(head_blocks), batch_size);
          if (block_size == 128) {
            nvfp4_paged_dequant_fused_kv_3d_kernel<out_type, id_type, 128>
                <<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(paged_k_cache.data_ptr()),
                    static_cast<const uint8_t*>(paged_v_cache.data_ptr()),
                    static_cast<const uint8_t*>(k_scales.data_ptr()),
                    static_cast<const uint8_t*>(v_scales.data_ptr()),
                    static_cast<const id_type*>(block_tables.data_ptr()),
                    static_cast<const int32_t*>(seq_lens.data_ptr()),
                    static_cast<const float*>(k_global_scale.data_ptr()),
                    static_cast<const float*>(v_global_scale.data_ptr()),
                    static_cast<out_type*>(output_k.data_ptr()),
                    static_cast<out_type*>(output_v.data_ptr()), max_seq_len, block_tables.size(1),
                    num_pages, page_size, num_heads, k_head_dim, k_vecs_per_head, tokens_per_block,
                    k_stride_page, k_stride_n, k_stride_h, v_stride_page, v_stride_n, v_stride_h,
                    k_scale_stride_page, k_scale_stride_n, k_scale_stride_h, v_scale_stride_page,
                    v_scale_stride_n, v_scale_stride_h);
          } else {
            nvfp4_paged_dequant_fused_kv_3d_kernel<out_type, id_type, 256>
                <<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(paged_k_cache.data_ptr()),
                    static_cast<const uint8_t*>(paged_v_cache.data_ptr()),
                    static_cast<const uint8_t*>(k_scales.data_ptr()),
                    static_cast<const uint8_t*>(v_scales.data_ptr()),
                    static_cast<const id_type*>(block_tables.data_ptr()),
                    static_cast<const int32_t*>(seq_lens.data_ptr()),
                    static_cast<const float*>(k_global_scale.data_ptr()),
                    static_cast<const float*>(v_global_scale.data_ptr()),
                    static_cast<out_type*>(output_k.data_ptr()),
                    static_cast<out_type*>(output_v.data_ptr()), max_seq_len, block_tables.size(1),
                    num_pages, page_size, num_heads, k_head_dim, k_vecs_per_head, tokens_per_block,
                    k_stride_page, k_stride_n, k_stride_h, v_stride_page, v_stride_n, v_stride_h,
                    k_scale_stride_page, k_scale_stride_n, k_scale_stride_h, v_scale_stride_page,
                    v_scale_stride_n, v_scale_stride_h);
          }
          FLASHINFER_CUDA_CHECK(cudaGetLastError());
          return true;
        }
      }

      // Split K/V launch when k_head_dim != v_head_dim or extreme batch_size/head count.
      auto launch_single = [&](const TensorView& cache, const TensorView& scales,
                               const TensorView& gscale, const TensorView& out, const int head_dim,
                               const int vecs_per_head, const int64_t sp, const int64_t sn,
                               const int64_t sh, const int64_t ssp, const int64_t ssn,
                               const int64_t ssh) {
        const int64_t threads_per_tok = static_cast<int64_t>(num_heads) * vecs_per_head;
        const int block_size = (threads_per_tok <= 128) ? 128 : 256;
        const int tokens_per_block =
            (threads_per_tok <= block_size) ? static_cast<int>(block_size / threads_per_tok) : 1;
        const int64_t heads_per_block =
            (vecs_per_head < block_size) ? (block_size / vecs_per_head) : 1;
        const int64_t head_blocks =
            (threads_per_tok <= block_size)
                ? 1
                : (static_cast<int64_t>(num_heads) + heads_per_block - 1) / heads_per_block;

        if (batch_size <= 65535 && head_blocks <= 65535) {
          const int token_blocks = (max_seq_len + tokens_per_block - 1) / tokens_per_block;
          dim3 grid(token_blocks, static_cast<unsigned int>(head_blocks), batch_size);
          if (block_size == 128) {
            nvfp4_paged_dequant_single_3d_kernel<out_type, id_type, 128><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(cache.data_ptr()),
                static_cast<const uint8_t*>(scales.data_ptr()),
                static_cast<const id_type*>(block_tables.data_ptr()),
                static_cast<const int32_t*>(seq_lens.data_ptr()),
                static_cast<const float*>(gscale.data_ptr()),
                static_cast<out_type*>(out.data_ptr()), max_seq_len, block_tables.size(1),
                num_pages, page_size, num_heads, head_dim, vecs_per_head, tokens_per_block, sp, sn,
                sh, ssp, ssn, ssh);
          } else {
            nvfp4_paged_dequant_single_3d_kernel<out_type, id_type, 256><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(cache.data_ptr()),
                static_cast<const uint8_t*>(scales.data_ptr()),
                static_cast<const id_type*>(block_tables.data_ptr()),
                static_cast<const int32_t*>(seq_lens.data_ptr()),
                static_cast<const float*>(gscale.data_ptr()),
                static_cast<out_type*>(out.data_ptr()), max_seq_len, block_tables.size(1),
                num_pages, page_size, num_heads, head_dim, vecs_per_head, tokens_per_block, sp, sn,
                sh, ssp, ssn, ssh);
          }
        } else {
          const int64_t total_rows =
              static_cast<int64_t>(batch_size) * static_cast<int64_t>(max_seq_len) * num_heads;
          TVM_FFI_ICHECK_LE(total_rows, std::numeric_limits<int>::max())
              << "total_rows exceeds INT32_MAX for 1D paged dequantization fallback";
          constexpr int MAX_1D_THREADS = 256;
          const int block_x = vecs_per_head < MAX_1D_THREADS ? vecs_per_head : MAX_1D_THREADS;
          const int rows_per_block =
              (vecs_per_head <= MAX_1D_THREADS) ? (MAX_1D_THREADS / block_x) : 1;
          const int64_t num_blocks = (total_rows + rows_per_block - 1) / rows_per_block;
          dim3 block(block_x, rows_per_block);
          nvfp4_paged_dequant_single_1d_kernel<out_type, id_type, MAX_1D_THREADS>
              <<<static_cast<unsigned int>(num_blocks), block, 0, stream>>>(
                  static_cast<const uint8_t*>(cache.data_ptr()),
                  static_cast<const uint8_t*>(scales.data_ptr()),
                  static_cast<const id_type*>(block_tables.data_ptr()),
                  static_cast<const int32_t*>(seq_lens.data_ptr()),
                  static_cast<const float*>(gscale.data_ptr()),
                  static_cast<out_type*>(out.data_ptr()), total_rows, max_seq_len,
                  block_tables.size(1), num_pages, page_size, num_heads, head_dim, vecs_per_head,
                  sp, sn, sh, ssp, ssn, ssh);
        }
        FLASHINFER_CUDA_CHECK(cudaGetLastError());
      };

      launch_single(paged_k_cache, k_scales, k_global_scale, output_k, k_head_dim, k_vecs_per_head,
                    k_stride_page, k_stride_n, k_stride_h, k_scale_stride_page, k_scale_stride_n,
                    k_scale_stride_h);
      launch_single(paged_v_cache, v_scales, v_global_scale, output_v, v_head_dim, v_vecs_per_head,
                    v_stride_page, v_stride_n, v_stride_h, v_scale_stride_page, v_scale_stride_n,
                    v_scale_stride_h);
      return true;
    });
    return true;
  });
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(nvfp4_kv_dequant, nvfp4_kv_dequant);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(nvfp4_paged_kv_dequant, nvfp4_paged_kv_dequant);
