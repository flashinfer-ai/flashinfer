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
#ifndef FLASHINFER_GEMM_FP8_DECODE_SM120_CUH_
#define FLASHINFER_GEMM_FP8_DECODE_SM120_CUH_

#include <cuda_runtime.h>
#include <cutlass/float8.h>

#include <cstdint>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/mma_sm120.hpp>

namespace flashinfer::gemm {

// One warp computes W[16,K] x X[8,K]^T. Stage just the streaming weights
// through shared memory. X is reused by every warp and goes straight into
// registers. Both paths keep the original four K=32 MMAs per scale step.
template <typename DTypeOut, bool CheckTail>
__global__ void Sm120Fp8Decode(const uint8_t* x, const uint8_t* weight, const float* scale_x,
                               const float* scale_w, DTypeOut* out, int m, int n, int k) {
  using Block = cutlass::uint128_t;
  using Mma = cute::SM120_16x8x32_TN<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float>;
  __shared__ uint4 storage[2][16][8];
  auto* smem = reinterpret_cast<Block(*)[16][8]>(storage);

  const int lane = threadIdx.x;
  const int group = lane / 4;
  const int col = blockIdx.x * 16;
  const int tiles = k / 128 + (CheckTail && k % 128 != 0);
  const int64_t row_stride = k / 16;
  const Block* w = reinterpret_cast<const Block*>(weight) + col * row_stride;
  // A short M replicates a valid row in registers. Its output lanes are masked.
  const uint32_t* a =
      reinterpret_cast<const uint32_t*>(x + int64_t{min(group, m - 1)} * k) + lane % 4;

  auto prefetch = [&](int tile) {
    if (tile < tiles) {
      // XOR the 16-byte sector with the row to spread each ldmatrix over the banks.
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        const int r = i + lane / 8;
        const int sector = lane % 8;
        const int offset = 8 * tile + sector;
        auto& dst = smem[tile & 1][r][(r & 7) ^ sector];
        const int64_t src = r * row_stride + offset;
        if constexpr (CheckTail) {
          // Use a valid address even for a zero-byte copy in the last row.
          const bool valid = col + r < n && offset < row_stride;
          cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<Block>::copy(w[valid ? src : 0], dst, valid);
        } else {
          cute::SM80_CP_ASYNC_CACHEGLOBAL<Block>::copy(w[src], dst);
        }
      }
    }
    // Commit an empty group at the tail so wait<1> consumes the last real tile.
    cute::cp_async_fence();
  };

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  prefetch(0);
  const float scale = *scale_x * *scale_w;
  float sum[4] = {};
#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    uint32_t act[4][2], weights[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // Each group of four lanes reads a complete 16-byte sector or zeros.
      const int sector = 8 * tile + 2 * j;
      act[j][0] = !CheckTail || sector < row_stride ? a[4 * sector] : 0;
      act[j][1] = !CheckTail || sector + 1 < row_stride ? a[4 * sector + 4] : 0;
    }
    prefetch(tile + 1);
    cute::cp_async_wait<1>();
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int sector = 2 * j + lane / 16;
      auto& frag = weights[j];
      cute::SM75_U32x4_LDSM_N::copy(smem[tile & 1][lane % 16][(lane & 7) ^ sector], frag[0],
                                    frag[1], frag[2], frag[3]);
    }
    // Finish all cross-lane reads before the next prefetch can recycle this slot.
    __syncwarp();
    float part[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      auto& f = weights[j];
      Mma::fma(part[0], part[1], part[2], part[3], f[0], f[1], f[2], f[3], act[j][0], act[j][1],
               part[0], part[1], part[2], part[3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] = fmaf(part[i], scale, sum[i]);
  }
  cute::cp_async_wait<0>();

  // MMA's rows are output columns after swapping the operands.
  const int row = 2 * (lane % 4);
  if (row < m) {
    DTypeOut* dst = out + int64_t{row} * n + col + group;
    dst[0] = DTypeOut(sum[0]);
    if (!CheckTail || col + 8 < n) dst[8] = DTypeOut(sum[2]);
    if (row + 1 < m) {
      dst += n;
      dst[0] = DTypeOut(sum[1]);
      if (!CheckTail || col + 8 < n) dst[8] = DTypeOut(sum[3]);
    }
  }
}

}  // namespace flashinfer::gemm

#endif  // FLASHINFER_GEMM_FP8_DECODE_SM120_CUH_
