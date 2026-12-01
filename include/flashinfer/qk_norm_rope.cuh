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

#include <cstdint>
#include <cub/block/block_reduce.cuh>

namespace flashinfer {

// A token/head CTA keeps both NeoX halves on chip. Rounding the RMSNorm
// result to BF16 before rotation preserves the separate operations' contract.
template <typename PosType, typename SlotType>
__global__ void QKRMSNormRopeAppendKernel(const __nv_bfloat16* qkv, const __nv_bfloat16* q_weight,
                                          const __nv_bfloat16* k_weight, const float* cos_sin,
                                          const PosType* positions, const SlotType* slots,
                                          __nv_bfloat16* out_q, __nv_bfloat16* key_cache,
                                          __nv_bfloat16* value_cache, int num_q_heads,
                                          int num_kv_heads, float eps) {
  constexpr int kHeadDim = 128;
  const int64_t row = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  const bool is_q = head < num_q_heads;
  const int local_head = is_q ? head : head - num_q_heads;
  const int64_t stride = int64_t(num_q_heads + 2 * num_kv_heads) * kHeadDim;
  const float x = __bfloat162float(qkv[row * stride + head * kHeadDim + d]);
  const auto* weight = is_q ? q_weight : k_weight;

  using Reduce = cub::BlockReduce<float, kHeadDim>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float inv_rms;
  __shared__ __nv_bfloat16 normalized[kHeadDim];
  const float sum = Reduce(temp).Sum(x * x);
  if (d == 0) inv_rms = rsqrtf(sum / kHeadDim + eps);
  __syncthreads();
  normalized[d] = __float2bfloat16_rn(x * inv_rms * __bfloat162float(weight[d]));
  __syncthreads();

  const int64_t table_offset = int64_t(positions[row]) * kHeadDim;
  const float a = __bfloat162float(normalized[d]);
  const float b = __bfloat162float(normalized[d ^ (kHeadDim / 2)]);
  const float c = cos_sin[table_offset + d % (kHeadDim / 2)];
  const float s = cos_sin[table_offset + kHeadDim / 2 + d % (kHeadDim / 2)];
  const auto rotated = __float2bfloat16_rn(a * c + (d < kHeadDim / 2 ? -b : b) * s);
  if (is_q) {
    out_q[(row * num_q_heads + local_head) * kHeadDim + d] = rotated;
  } else {
    const int64_t slot = slots[row];
    if (slot >= 0) {
      const int64_t dst = (slot * num_kv_heads + local_head) * kHeadDim + d;
      key_cache[dst] = rotated;
      value_cache[dst] =
          qkv[row * stride + (num_q_heads + num_kv_heads + local_head) * kHeadDim + d];
    }
  }
}

template <typename PosType, typename SlotType>
cudaError_t QKRMSNormRopeAppend(const __nv_bfloat16* qkv, const __nv_bfloat16* q_weight,
                                const __nv_bfloat16* k_weight, const float* cos_sin,
                                const PosType* positions, const SlotType* slots,
                                __nv_bfloat16* out_q, __nv_bfloat16* key_cache,
                                __nv_bfloat16* value_cache, int num_tokens, int num_q_heads,
                                int num_kv_heads, float eps, cudaStream_t stream) {
  if (num_tokens == 0) return cudaSuccess;
  const dim3 grid(num_tokens, num_q_heads + num_kv_heads);
  QKRMSNormRopeAppendKernel<<<grid, 128, 0, stream>>>(qkv, q_weight, k_weight, cos_sin, positions,
                                                      slots, out_q, key_cache, value_cache,
                                                      num_q_heads, num_kv_heads, eps);
  return cudaGetLastError();
}
}  // namespace flashinfer
