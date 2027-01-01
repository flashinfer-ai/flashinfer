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
#include <flashinfer/permuted_smem.cuh>
#include <flashinfer/vec_dtypes.cuh>

namespace flashinfer::shared_kv_decode {

template <typename T>
struct Params {
  const T *q, *k, *v;
  const int *count, *headers, *rows, *snapshot, *spans;
  float* partial;
  float2* stats;
  int64_t stride_q, stride_p, stride_t, stride_h;
  int log_page, splits, kv_heads, group, q_len, tile_rows;
  float scale;
};

// One CTA can serve up to 64 query rows with the same physical KV interval.
constexpr int kWarps = 4;
constexpr int kTileN = 32;

using Smem = smem_t<SwizzleMode::k128B>;

// Each warp owns 16 rows of the packed (request, query, GQA head) tile.
// Overlap the next K load with softmax and PV, and V with the next QK.
template <typename T, int D>
__device__ __forceinline__ void Stage(const Params<T>& a, const T* x, const int* ids, Smem sm,
                                      int kv_head, int start, int n) {
  constexpr int Stride = D / 8;
  constexpr int N = kTileN;
  constexpr int Rows = kWarps * 32 / Stride;
  static_assert(N % Rows == 0);
  // Zero fill both K and V. A zero weight cannot suppress a NaN in padding.
  const int c = threadIdx.x % Stride;
#pragma unroll
  for (int i = 0; i < N; i += Rows) {
    int r = i + threadIdx.x / Stride;
    int t = start + r;
    bool valid = t < n;
    int page = valid ? ids[t >> a.log_page] : 0;
    int pos = t & ((1 << a.log_page) - 1);
    int64_t offset = page * a.stride_p + pos * a.stride_t + kv_head * a.stride_h + c * 8;
    sm.load_128b_async<cp_async::SharedMemFillMode::kFillZero>(
        Smem::get_permuted_offset<Stride>(r, c), x + offset, valid);
  }
}

template <typename T, int D>
__global__ void Attend(const __grid_constant__ Params<T> a) {
  constexpr int Stride = D / 8;
  constexpr int N = kTileN;
  constexpr int K = D / 16;
  constexpr int L = N / 16;
  __shared__ uint4 cache[2][N * Stride];
  Smem keys(cache[0]), values(cache[1]);
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int total = *a.count * a.kv_heads;
  for (uint32_t task = blockIdx.x; task < static_cast<uint32_t>(total); task += gridDim.x) {
    int id = task / a.kv_heads;
    int h = task % a.kv_heads;
    // (page offset, number of requests, valid tokens, logical split).
    int4 entry = reinterpret_cast<const int4*>(a.headers)[id];
    int n = entry.z, split = entry.w;
    const int* ids = a.snapshot + entry.x;
    const int* requests = a.rows + id * a.tile_rows;
    Stage<T, D>(a, a.k, ids, keys, h, 0, n);
    cp_async::commit_group();
    Stage<T, D>(a, a.v, ids, values, h, 0, n);
    cp_async::commit_group();

    // Idle warps still participate in every async copy and CTA barrier.
    bool has_rows = warp * 16 < entry.y * a.q_len * a.group;
    int out_idx[2], limit[2];
    uint32_t q[K][4];
    if (has_rows) {
      // m16n8k16 gives each group of four lanes two rows eight apart.
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int r = warp * 16 + lane / 4 + 8 * j;
        int token = r / a.group;
        int req = token / a.q_len;
        int b = req < entry.y ? requests[req] : 0;
        int qpos = token % a.q_len;
        int qrow = ((b * a.q_len + qpos) * a.kv_heads + h) * a.group + r % a.group;
        out_idx[j] = req < entry.y ? qrow : -1;
        // Causal verification can start in the penultimate split. The
        // following split alone suffices since q_len never exceeds a split.
        int after = (a.q_len > 1 && split + 1 < a.splits) ? a.spans[b * a.splits + split + 1] : 0;
        limit[j] = n - max(0, a.q_len - 1 - qpos - max(after, 0));
        const T* qptr = a.q + (b * a.q_len + qpos) * a.stride_q + (h * a.group + r % a.group) * D +
                        (lane % 4) * 2;
#pragma unroll
        for (int t = 0; t < K; ++t) {
          q[t][j] = *reinterpret_cast<const uint32_t*>(qptr + t * 16);
          q[t][j + 2] = *reinterpret_cast<const uint32_t*>(qptr + t * 16 + 8);
        }
      }
    }
    // Keep the unnormalised state in FP32 until the final merge.
    float maximum[2] = {-math::inf, -math::inf};
    float norm[2] = {0.f, 0.f};
    float o[K][8] = {};
    for (int start = 0; start < n; start += N) {
      cp_async::wait_group<1>();
      __syncthreads();
      alignas(8) float s[L][8] = {};
      if (has_rows) {
#pragma unroll
        for (int t = 0; t < K; ++t) {
#pragma unroll
          for (int x = 0; x < L; ++x) {
            uint32_t k[4];
            keys.ldmatrix_m8n8x4(Smem::get_permuted_offset<Stride>(
                                     x * 16 + 8 * (lane / 16) + lane % 8, 2 * t + (lane / 8) % 2),
                                 k);
            mma::mma_sync_m16n16k16_row_col_f16f16f32<T>(s[x], q[t], k);
          }
        }
      }
      __syncthreads();
      if (start + N < n) Stage<T, D>(a, a.k, ids, keys, h, start + N, n);
      cp_async::commit_group();
      if (has_rows) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float peak = maximum[j];
#pragma unroll
          for (int x = 0; x < L; ++x) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              int p = 4 * (c / 2) + 2 * j + c % 2;
              int key = start + 16 * x + 8 * (c / 2) + (lane % 4) * 2 + c % 2;
              s[x][p] = key < limit[j] ? s[x][p] : -math::inf;
              peak = fmaxf(peak, s[x][p]);
            }
          }
          peak = fmaxf(peak, math::shfl_xor_sync(peak, 2));
          peak = fmaxf(peak, math::shfl_xor_sync(peak, 1));
          float scale =
              maximum[j] == -math::inf ? 0.f : math::ptx_exp2((maximum[j] - peak) * a.scale);
          // A completely masked tile contributes zero mass, including
          // when this query's last valid key is in an earlier split.
          float center = peak == -math::inf ? 0.f : peak;
          maximum[j] = peak;
          norm[j] *= scale;
#pragma unroll
          for (int t = 0; t < K; ++t) {
#pragma unroll
            for (int c = 0; c < 4; ++c) o[t][4 * (c / 2) + 2 * j + c % 2] *= scale;
          }
#pragma unroll
          for (int x = 0; x < L; ++x) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              int p = 4 * (c / 2) + 2 * j + c % 2;
              s[x][p] = math::ptx_exp2((s[x][p] - center) * a.scale);
              norm[j] += s[x][p];
            }
          }
        }
      }
      cp_async::wait_group<1>();
      __syncthreads();
      if (has_rows) {
#pragma unroll
        for (int x = 0; x < L; ++x) {
          alignas(4) T prob[8];
          vec_cast<T, float>::template cast<8>(prob, s[x]);
#pragma unroll
          for (int t = 0; t < K; ++t) {
            uint32_t v[4];
            values.ldmatrix_m8n8x4_trans(
                Smem::get_permuted_offset<Stride>(x * 16 + lane % 16, 2 * t + lane / 16), v);
            mma::mma_sync_m16n16k16_row_col_f16f16f32<T>(o[t], reinterpret_cast<uint32_t*>(prob),
                                                         v);
          }
        }
      }
      __syncthreads();
      if (start + N < n) Stage<T, D>(a, a.v, ids, values, h, start + N, n);
      cp_async::commit_group();
    }
    // Each (request, query, head, split) has exactly one writer.
    if (!has_rows) continue;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      norm[j] += math::shfl_xor_sync(norm[j], 2);
      norm[j] += math::shfl_xor_sync(norm[j], 1);
      if (out_idx[j] >= 0) {
        int64_t slot = int64_t(out_idx[j]) * a.splits + split;
        if (lane % 4 == 0) a.stats[slot] = make_float2(maximum[j] * a.scale, norm[j]);
        float* ptr = a.partial + slot * D + 2 * (lane % 4);
#pragma unroll
        for (int t = 0; t < K; ++t) {
          *reinterpret_cast<float2*>(ptr + t * 16) = make_float2(o[t][j * 2], o[t][j * 2 + 1]);
          *reinterpret_cast<float2*>(ptr + t * 16 + 8) =
              make_float2(o[t][j * 2 + 4], o[t][j * 2 + 5]);
        }
      }
    }
  }
}

}  // namespace flashinfer::shared_kv_decode
