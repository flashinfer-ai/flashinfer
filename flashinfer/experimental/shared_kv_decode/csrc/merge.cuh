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

#include <flashinfer/math.cuh>
#include <flashinfer/vec_dtypes.cuh>

namespace flashinfer::shared_kv_decode {

// A participant not in the current plan must never observe stale partials.
template <typename T, int D>
__global__ void Merge(const float* partial, const float2* stats, const int* spans, T* out,
                      float* lse, int heads, int splits, int num_rows) {
  constexpr int V = D / 32;
  int lane = threadIdx.x % 32;
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= num_rows) return;
  int64_t off = int64_t(row) * splits;
  alignas(16) float acc[V] = {};
  float total = 0.f, m = -math::inf;
  bool bad = false;
  // Merge at most one warp of states per iteration. Loop in logical
  // split order so that task queue order cannot change the reduction.
  for (int base = 0; base < splits; base += 32) {
    int s = base + lane;
    int n = s < splits ? spans[(row / heads) * splits + s] : 0;
    // Live splits form a prefix for every valid request. Avoid walking
    // the entire reservation for a short request in a long-context graph.
    bad = __any_sync(0xffffffff, n < 0);
    int steps = __popc(__ballot_sync(0xffffffff, n > 0));
    if (bad || !steps) break;
    float2 state = n > 0 ? stats[off + s] : make_float2(-math::inf, 0.f);
    float peak = fmaxf(m, state.x);
#pragma unroll
    for (int stride = 16; stride; stride /= 2) {
      peak = fmaxf(peak, math::shfl_xor_sync(peak, stride));
    }
    float center = peak == -math::inf ? 0.f : peak;
    float scale = math::ptx_exp2(m - center);
    m = peak;
    float weight = math::ptx_exp2(state.x - center);
    float denom = state.y * weight;
#pragma unroll
    for (int stride = 16; stride; stride /= 2) denom += math::shfl_xor_sync(denom, stride);
    total = total * scale + denom;
#pragma unroll
    for (int d = 0; d < V; ++d) acc[d] *= scale;
#pragma unroll 4
    for (int j = 0; j < steps; ++j) {
      float w = __shfl_sync(0xffffffff, weight, j);
      if (w != 0.f) {
        const float* p = partial + (off + base + j) * D + lane * V;
        if constexpr (V == 4) {
          auto v = *reinterpret_cast<const float4*>(p);
          acc[0] += w * v.x;
          acc[1] += w * v.y;
          acc[2] += w * v.z;
          acc[3] += w * v.w;
        } else {
          auto v = *reinterpret_cast<const float2*>(p);
          acc[0] += w * v.x;
          acc[1] += w * v.y;
        }
      }
    }
    if (steps < 32) break;
  }
  float inv = total > 0 ? 1.f / total : 0.f;
#pragma unroll
  for (int d = 0; d < V; ++d) acc[d] = bad ? nanf("") : acc[d] * inv;
  vec_cast<T, float>::template cast<V>(out + int64_t(row) * D + lane * V, acc);
  if (lane == 0 && lse)
    lse[row] = bad ? nanf("") : (total > 0 ? m + math::ptx_log2(total) : -math::inf);
}

}  // namespace flashinfer::shared_kv_decode
