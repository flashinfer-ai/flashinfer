/*
 * Copyright (c) 2024 by FlashInfer team.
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

#include <cuda_runtime.h>

#include <cstdint>

namespace flashinfer {
namespace quantization {

// Pack four byte predicates in little-endian bit order. __vsetne4
// normalizes nonzero bytes to 1 even for noncanonical bool storage.
__device__ __forceinline__ unsigned PackFour(unsigned word) {
  return (__vsetne4(word, 0) * 0x10204080u) >> 28;
}

template <int BlockBytes>
__global__ void BsrPackBits(const uint8_t* mask, const int32_t* ptr, uint8_t* out, int32_t* offsets,
                            int rows, int cols, int nnz) {
  const int br = blockIdx.x;
  const int start = ptr[br], end = ptr[br + 1];
  const int bytes = BlockBytes ? BlockBytes : cols / 8;
  if (start < 0 || end > nnz || start > end) return;
  if (threadIdx.x == 0 && blockIdx.y == 0) {
    offsets[br] = start * rows * bytes;
    if (br == gridDim.x - 1) offsets[br + 1] = end * rows * bytes;
  }
  if (start == end) return;
  const int r = blockIdx.y * 8 + threadIdx.x / 32;
  if (r >= rows) return;
  const int width = (end - start) * bytes;
  const int dst = start * rows * bytes + r * width;
  for (int x = threadIdx.x % 32; x < width; x += 32) {
    const int src = ((start + x / bytes) * rows + r) * bytes + x % bytes;
    const uint2 data = reinterpret_cast<const uint2*>(mask)[src];
    out[dst + x] = PackFour(data.x) | (PackFour(data.y) << 4);
  }
}

}  // namespace quantization
}  // namespace flashinfer
