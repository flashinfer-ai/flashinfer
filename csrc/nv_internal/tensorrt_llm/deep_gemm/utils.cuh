/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License.
 * You may obtain a copy of the License at
 *
 * https://opensource.org/licenses/MIT
 *
 *
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#ifndef NVRTC_JIT_COMPILATION
#include <exception>

class AssertionException : public std::exception {
 private:
  std::string message{};

 public:
  explicit AssertionException(std::string const& message) : message(message) {}

  char const* what() const noexcept override { return message.c_str(); }
};
#endif

#ifndef DG_HOST_ASSERT
#ifdef NVRTC_JIT_COMPILATION
#define DG_HOST_ASSERT(cond) ((void)0)
#else
#define DG_HOST_ASSERT(cond)                                                         \
  do {                                                                               \
    if (not(cond)) {                                                                 \
      printf("Assertion failed: %s:%d, condition: %s\n", __FILE__, __LINE__, #cond); \
      throw AssertionException("Assertion failed: " #cond);                          \
    }                                                                                \
  } while (0)
#endif
#endif

#ifndef DG_DEVICE_ASSERT
#define DG_DEVICE_ASSERT(cond)                                                       \
  do {                                                                               \
    if (not(cond)) {                                                                 \
      printf("Assertion failed: %s:%d, condition: %s\n", __FILE__, __LINE__, #cond); \
      asm("trap;");                                                                  \
    }                                                                                \
  } while (0)
#endif

#ifndef DG_STATIC_ASSERT
#define DG_STATIC_ASSERT(cond, reason) static_assert(cond, reason)
#endif

template <typename T>
__device__ __host__ constexpr T ceil_div(T a, T b) {
  return (a + b - 1) / b;
}

namespace deep_gemm {

// The host launch and the standalone JIT kernel must agree on every byte of dynamic SMEM.
struct GemmSmemLayout {
  static constexpr int kCapacity = 232448;
  // Cap dynamic SMEM below 228 KB/2 and 228 KB/3 to leave static SMEM and rounding headroom.
  static constexpr int kTwoCtaCapacity = 114688;
  static constexpr int kThreeCtaCapacity = 74752;
  int d_bytes, a_stage_bytes, b_stage_bytes;
  int scale_bytes, scale_stride_bytes;
  int stages_and_barriers_bytes, num_d_buffers;

  __host__ __device__ constexpr GemmSmemLayout(int stages, int m, int n, int k, bool swap_ab)
      : d_bytes(m * n * 2),
        a_stage_bytes(m * k),
        b_stage_bytes(n * k),
        scale_bytes((swap_ab ? n : m) * static_cast<int>(sizeof(float))),
        scale_stride_bytes(ceil_div(scale_bytes, 128) * 128),
        stages_and_barriers_bytes(stages *
                                  (a_stage_bytes + b_stage_bytes + scale_stride_bytes + 2 * 8)),
        num_d_buffers(2 * d_bytes + stages_and_barriers_bytes <= kCapacity ? 2 : 1) {}

  __host__ __device__ constexpr int size() const {
    return num_d_buffers * d_bytes + stages_and_barriers_bytes;
  }
};

// Host launch grid sizing and device __launch_bounds__ must agree on CTA residency per SM.
__host__ __device__ constexpr int get_ctas_per_sm(bool swap_ab, int block_m, int block_n,
                                                  int smem_size, int num_groups, int shape_k,
                                                  int num_tma_multicast) {
  bool const is_short_k_narrow = (shape_k <= 512 && block_n <= 32);
  bool const is_long_k_narrow = (block_n == 8 && shape_k > 512 && (shape_k % 512) == 0 &&
                                 smem_size == GemmSmemLayout(4, 64, 8, 128, true).size());
  if (swap_ab && block_m == 64 && num_groups > 1 && num_tma_multicast == 1) {
    if (is_long_k_narrow) {
      return 3;
    }
    if (is_short_k_narrow) {
      if (smem_size <= GemmSmemLayout::kThreeCtaCapacity) {
        return 3;
      }
      if (smem_size <= GemmSmemLayout::kTwoCtaCapacity) {
        return 2;
      }
    }
  }
  return 1;
}

__host__ __device__ constexpr int get_ctas_per_sm_for_layout(bool swap_ab, int block_m, int block_n,
                                                             int block_k, int num_stages,
                                                             int num_groups, int shape_k,
                                                             int num_tma_multicast) {
  return get_ctas_per_sm(swap_ab, block_m, block_n,
                         GemmSmemLayout(num_stages, block_m, block_n, block_k, swap_ab).size(),
                         num_groups, shape_k, num_tma_multicast);
}

}  // namespace deep_gemm
