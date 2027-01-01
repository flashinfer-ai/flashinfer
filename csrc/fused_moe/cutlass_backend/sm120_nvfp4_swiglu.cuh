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

#include <cfloat>
#include <cstdint>
#include <type_traits>

#include "cute/arch/mma_sm120.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "tensorrt_llm/kernels/quantization_utils.cuh"

namespace flashinfer::sm120_nvfp4 {

__device__ __forceinline__ void cpAsync16(void* dst, void const* src, int valid_bytes = 16) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :
               : "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src),
                 "r"(valid_bytes));
}

__device__ __forceinline__ uint4 ldmatrixX4(void const* addr) {
  uint4 x;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
               : "r"(static_cast<unsigned>(__cvta_generic_to_shared(addr))));
  return x;
}

// 3-stage pipeline buffer: 128 A rows + 128 W_up rows + 128 W_gate rows (128 FP4
// elements = 64 bytes = 4 uint4s per row) plus UE4M3 block scales for each operand.
struct Stage {
  uint4 data[384][4];
  unsigned sf[3][2][128];
};

// Maps a linear row within a 128-row NVFP4 scale-factor tile to its swizzled
// 32x4 uint32 offset matching TmaWarpSpecializedGroupedGemmInput.
__device__ __forceinline__ int sfSwizzle(int row) { return (row % 32) * 4 + row / 32; }

// Fused SM120/SM121 grouped NVFP4 GEMM1 + SwiGLU + NVFP4 requantization kernel.
//
// Each 256-thread (8-warp) CTA computes a 128x128 intermediate output tile by
// loading A once and pairing matching 128-column W_up and W_gate slices in the
// same CTA, rounding GEMM outputs through EpilogueType to match the unfused
// GEMM1 -> doActivationKernel contract, and writing packed NVFP4 values plus
// swizzled UE4M3 block scales directly for GEMM2.
template <typename EpilogueType>
__global__ __launch_bounds__(256, 1) void sm120Nvfp4SwigluGemm1Kernel(
    uint4 const* __restrict__ a, uint4 const* __restrict__ w, unsigned const* __restrict__ a_sf,
    unsigned const* __restrict__ w_sf, unsigned* __restrict__ out, unsigned* __restrict__ out_sf,
    float const* __restrict__ alpha, float const* __restrict__ act_global_scale,
    bool use_per_expert_act_scale, int64_t const* __restrict__ expert_offsets, int num_experts,
    int hidden_size, int inter_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  using Vec2 =
      std::conditional_t<std::is_same_v<EpilogueType, __nv_bfloat16>, __nv_bfloat162, __half2>;
  using Mma =
      cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cutlass::float_e2m1_t, cutlass::float_e2m1_t,
                                                    float, cutlass::float_ue4m3_t, 16>;

  extern __shared__ Stage smem[];
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;

  // Map blockIdx.y to (expert, row_base) using the monotonic closed-form tile
  // prefix f(e) = offsets[e] / 128 + e, which over-allocates at most one empty
  // block per expert boundary without an auxiliary prefix-sum kernel.
  int lo = 0;
  int hi = num_experts;
  while (lo < hi) {
    int const mid = (lo + hi) >> 1;
    if (expert_offsets[mid + 1] / 128 + mid + 1 <= static_cast<int64_t>(blockIdx.y)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo == num_experts) return;

  int const expert = lo;
  int64_t const expert_start = expert_offsets[expert];
  int64_t const row_base = (static_cast<int64_t>(blockIdx.y) - expert - expert_start / 128) * 128;
  int64_t const remaining = expert_offsets[expert + 1] - expert_start - row_base;
  if (remaining <= 0) return;
  int const m = remaining < 128 ? static_cast<int>(remaining) : 128;

  int const col = static_cast<int>(blockIdx.x) * 128;
  // Matches getOffsetActivationSF(expert, expert_start, ..., NVFP4) tile index.
  int64_t const sf_tile_row =
      (expert_start + static_cast<int64_t>(expert) * 127 + 127) / 128 + row_base / 128;
  int const k_steps = hidden_size / 128;
  int64_t const k_vec4 = hidden_size / 32;
  int64_t const k_sf_u32 = hidden_size / 64;

  auto issue_stage = [&](int k) {
    Stage& s = smem[k % 3];
    int const r = tid >> 2;
    int const c = tid & 3;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int const row = r + j * 64;
      bool const in_bounds = row < m;
      uint4 const* src = in_bounds ? (a + (expert_start + row_base + row) * k_vec4 + k * 4 + c) : a;
      cpAsync16(&s.data[row][c ^ (row & 3)], src, in_bounds ? 16 : 0);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int const row = r + j * 64;
      int64_t const w_row = static_cast<int64_t>(expert) * 2 * inter_size + col + (row & 127) +
                            (row >> 7) * inter_size;
      cpAsync16(&s.data[128 + row][c ^ (row & 3)], w + w_row * k_vec4 + k * 4 + c);
    }
    if (tid < 192) {
      int const g = tid >> 6;
      int const idx = (tid & 63) * 4;
      unsigned const* src = (g == 0)
                                ? (a_sf + sf_tile_row * (static_cast<int64_t>(hidden_size) * 2))
                                : (w_sf + (static_cast<int64_t>(expert) * 2 * inter_size + col +
                                           static_cast<int64_t>(g - 1) * inter_size) *
                                              k_sf_u32);
      cpAsync16(&s.sf[g][0][0] + idx, src + static_cast<int64_t>(k) * 256 + idx);
    }
    asm volatile("cp.async.commit_group;");
  };

  issue_stage(0);
  if (1 < k_steps) {
    issue_stage(1);
  } else {
    asm volatile("cp.async.commit_group;");
  }

  float acc[4][8][4] = {};
  int const warp_m = (warp >> 2) * 64;
  int const warp_n = (warp & 3) * 32;
  bool const warp_active = warp_m < m;

  for (int k = 0; k < k_steps; ++k) {
    if (k + 2 < k_steps) {
      issue_stage(k + 2);
    } else {
      asm volatile("cp.async.commit_group;");
    }
    asm volatile("cp.async.wait_group 2;" ::: "memory");
    __syncthreads();

    if (warp_active) {
      Stage const& s = smem[k % 3];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint4 x[4];
        uint4 y[4];
        unsigned sx[4];
        unsigned sy[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          x[i] = ldmatrixX4(
              &s.data[warp_m + i * 16 + (lane & 15)][(2 * h + (lane >> 4)) ^ (lane & 3)]);
          sx[i] = s.sf[0][h][sfSwizzle(warp_m + i * 16 + (lane >> 2) + (lane & 1) * 8)];
          int const n = warp_n + (i & 1) * 16;
          y[i] = ldmatrixX4(
              &s.data[128 + (i >> 1) * 128 + n + (lane & 15)][(2 * h + (lane >> 4)) ^ (lane & 3)]);
          sy[2 * i] = s.sf[1 + (i >> 1)][h][sfSwizzle(n + (lane >> 2))];
          sy[2 * i + 1] = s.sf[1 + (i >> 1)][h][sfSwizzle(n + 8 + (lane >> 2))];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            auto& d = acc[i][j];
            uint4 const b = y[j >> 1];
            uint4 const v = x[i];
            Mma::fma(d[0], d[1], d[2], d[3], v.x, v.y, v.z, v.w, (j & 1) ? b.y : b.x,
                     (j & 1) ? b.w : b.z, d[0], d[1], d[2], d[3], sx[i], sy[j]);
          }
        }
      }
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();

  // Reuse pipeline shared memory as a 128x128 EpilogueType staging tile (swizzled
  // across 16-byte chunks) for bank-conflict-free warp FP4 requantization.
  auto tile = reinterpret_cast<Vec2(*)[64]>(smem);
  if (warp_active) {
    float const g = alpha[expert];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int z = 0; z < 2; ++z) {
          Vec2 v;
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            float const up = static_cast<float>(EpilogueType(acc[i][j][2 * z + q] * g));
            float const gate = static_cast<float>(EpilogueType(acc[i][4 + j][2 * z + q] * g));
            EpilogueType const val =
                EpilogueType(cutlass::epilogue::thread::SiLu<float>{}(gate)*up);
            if (q)
              v.y = val;
            else
              v.x = val;
          }
          int const r = warp_m + i * 16 + (lane >> 2) + z * 8;
          tile[r][(warp_n / 2 + j * 4 + (lane & 3)) ^ ((r & 7) * 4)] = v;
        }
      }
    }
  }
  __syncthreads();

  float const out_scale = act_global_scale[use_per_expert_act_scale ? expert : 0];
  int64_t const out_sf_base =
      sf_tile_row * (static_cast<int64_t>(inter_size) * 2) + static_cast<int64_t>(col) * 2;
  int64_t const out_row_stride = inter_size / 8;
  int const c = tid & 15;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int const r = i * 16 + (tid >> 4);
    if (r < m) {
      // Lanes (c, c ^ 1) share the same row r, matching cvt_warp_fp16_to_fp4's
      // 2-thread scale-group shuffle mask.
      tensorrt_llm::kernels::PackedVec<EpilogueType, 8> vec;
      *reinterpret_cast<uint4*>(&vec) = *reinterpret_cast<uint4*>(&tile[r][(c ^ (r & 7)) * 4]);
      uint8_t* sf_ptr =
          (c & 1)
              ? nullptr
              : (reinterpret_cast<uint8_t*>(out_sf + out_sf_base + (c >> 3) * 128 + sfSwizzle(r)) +
                 ((c & 7) >> 1));
      out[(expert_start + row_base + r) * out_row_stride + col / 8 + c] =
          tensorrt_llm::kernels::cvt_warp_fp16_to_fp4<EpilogueType, 16, 8, false>(vec, out_scale,
                                                                                  sf_ptr);
    }
  }
#endif
}

template <typename EpilogueType>
inline void launchSm120Nvfp4SwigluGemm1(void const* a, void const* w, void const* a_sf,
                                        void const* w_sf, void* out, void* out_sf,
                                        float const* alpha, float const* act_global_scale,
                                        bool use_per_expert_act_scale,
                                        int64_t const* expert_offsets, int num_experts,
                                        int64_t max_rows, int hidden_size, int inter_size,
                                        cudaStream_t stream) {
  constexpr size_t shared_bytes = 3 * sizeof(Stage);
  TLLM_CUDA_CHECK(cudaFuncSetAttribute(sm120Nvfp4SwigluGemm1Kernel<EpilogueType>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
  dim3 const grid(static_cast<unsigned>(inter_size / 128),
                  static_cast<unsigned>(max_rows / 128 + num_experts));
  sm120Nvfp4SwigluGemm1Kernel<EpilogueType><<<grid, 256, shared_bytes, stream>>>(
      reinterpret_cast<uint4 const*>(a), reinterpret_cast<uint4 const*>(w),
      reinterpret_cast<unsigned const*>(a_sf), reinterpret_cast<unsigned const*>(w_sf),
      reinterpret_cast<unsigned*>(out), reinterpret_cast<unsigned*>(out_sf), alpha,
      act_global_scale, use_per_expert_act_scale, expert_offsets, num_experts, hidden_size,
      inter_size);
}

}  // namespace flashinfer::sm120_nvfp4
