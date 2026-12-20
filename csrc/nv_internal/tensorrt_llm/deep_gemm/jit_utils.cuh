/*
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
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "scheduler.cuh"

// Report NVRTC and CUDA driver errors as C++ exceptions. These used to call
// exit(1), which ended the Python process without unwinding: pytest exited 1
// without writing its JUnit XML and the failing test was never reported. TVM-FFI
// turns the exception into a Python RuntimeError on the calling test instead.
#define CHECK_NVRTC(call)                                                                   \
  do {                                                                                      \
    nvrtcResult result = call;                                                              \
    if (result != NVRTC_SUCCESS) {                                                          \
      throw std::runtime_error(std::string("NVRTC error: ") + nvrtcGetErrorString(result) + \
                               " (" #call ") at " __FILE__ ":" + std::to_string(__LINE__)); \
    }                                                                                       \
  } while (0)

#define CHECK_CUDA(call)                                                                    \
  do {                                                                                      \
    CUresult result = call;                                                                 \
    if (result != CUDA_SUCCESS) {                                                           \
      const char* error_string = "unknown CUDA driver error";                               \
      cuGetErrorString(result, &error_string);                                              \
      throw std::runtime_error(std::string("CUDA driver error: ") + error_string +          \
                               " (" #call ") at " __FILE__ ":" + std::to_string(__LINE__)); \
    }                                                                                       \
  } while (0)

namespace deep_gemm::jit {

using GemmConfig = std::tuple<int, int, int, int, int>;  // block_m, block_n, num_stages,
                                                         // num_tma_multicast, best_smem_size

std::string gemm_type_to_string(deep_gemm::GemmType gemm_type);

int div_up(int a, int b);
int get_smem_size(int num_stages, int block_m, int block_n, int block_k = 128,
                  bool swap_ab = false);
bool is_tma_multicast_legal(int n, int block_n, int num_tma_multicast, int num_sms);
GemmConfig get_best_gemm_config(uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                                int num_groups, int num_device_sms,
                                bool is_grouped_contiguous = false, bool swap_ab = false,
                                bool allow_tma_multicast = true);
}  // namespace deep_gemm::jit

namespace deep_gemm::jit {

inline std::string gemm_type_to_string(deep_gemm::GemmType gemm_type) {
  switch (gemm_type) {
    case deep_gemm::GemmType::Normal:
      return std::string("Normal");
    case deep_gemm::GemmType::GroupedContiguous:
      return std::string("GroupedContiguous");
    case deep_gemm::GemmType::GroupedMasked:
      return std::string("GroupedMasked");
    case deep_gemm::GemmType::GroupedWithOffset:
      return std::string("GroupedWithOffset");
    case deep_gemm::GemmType::StridedBatched:
      return std::string("StridedBatched");
    // Add other GEMM types as needed
    default:
      return std::string("Unknown");
  }
}

inline int div_up(int a, int b) { return (a + b - 1) / b; }

inline int get_smem_size(int num_stages, int block_m, int block_n, int block_k, bool swap_ab) {
  return GemmSmemLayout(num_stages, block_m, block_n, block_k, swap_ab).size();
}

inline bool is_tma_multicast_legal(int n, int block_n, int num_tma_multicast, int num_sms) {
  if (num_tma_multicast == 1) {
    return true;
  }
  return (n % (block_n * num_tma_multicast) == 0) && num_sms % num_tma_multicast == 0;
}

inline double expected_poisson_tiles(double lambda, int block_n) {
  if (lambda <= 0.0) {
    return 0.0;
  }
  if (lambda <= 32.0) {
    double p = std::exp(-lambda);
    double sum = 0.0;
    int const max_k = static_cast<int>(lambda + 8.0 * std::sqrt(lambda) + 16.0);
    for (int k = 1; k <= max_k; ++k) {
      p *= lambda / static_cast<double>(k);
      sum += p * static_cast<double>((k + block_n - 1) / block_n);
    }
    return sum;
  }
  // E[ceil(X / block_n)] = sum_{j>=0} P(X > j * block_n) via continuity-corrected normal tail.
  double const sigma = std::sqrt(lambda);
  double const inv_sqrt2_sigma = 1.0 / std::sqrt(2.0 * lambda);
  int const j_lo = std::max(1, static_cast<int>((lambda - 5.0 * sigma) / block_n));
  int const j_hi = static_cast<int>((lambda + 5.0 * sigma) / block_n) + 1;
  double sum = (1.0 - std::exp(-lambda)) + static_cast<double>(j_lo - 1);
  for (int j = j_lo; j <= j_hi; ++j) {
    sum += 0.5 * std::erfc((static_cast<double>(j) * block_n + 0.5 - lambda) * inv_sqrt2_sigma);
  }
  return sum;
}

inline GemmConfig get_best_grouped_swapab_config(uint32_t shape_m, uint32_t shape_n,
                                                 uint32_t shape_k, int num_device_sms) {
  struct CacheEntry {
    uint32_t shape_m = 0;
    uint32_t shape_n = 0;
    uint32_t shape_k = 0;
    int num_device_sms = 0;
    bool valid = false;
    GemmConfig config{};
  };
  constexpr size_t kCacheSize = 64;
  thread_local std::array<CacheEntry, kCacheSize> cache{};
  uint64_t h =
      (static_cast<uint64_t>(shape_m) * 0x9e3779b185ebca87ULL) ^
      (static_cast<uint64_t>(shape_n) * 0xc2b2ae3d27d4eb4fULL) ^
      (static_cast<uint64_t>(shape_k) * 0x165667b19e3779f9ULL) ^
      (static_cast<uint64_t>(static_cast<uint32_t>(num_device_sms)) * 0x85ebca77c2b2ae63ULL);
  h ^= h >> 33;
  auto& entry = cache[static_cast<size_t>(h) & (kCacheSize - 1)];
  if (entry.valid && entry.shape_m == shape_m && entry.shape_n == shape_n &&
      entry.shape_k == shape_k && entry.num_device_sms == num_device_sms) {
    return entry.config;
  }
  auto cache_and_return = [&](GemmConfig cfg) -> GemmConfig {
    entry = {shape_m, shape_n, shape_k, num_device_sms, true, cfg};
    return cfg;
  };

  constexpr int block_k = 128;
  // Approximate FP8 compute-to-HBM ridge in tokens/expert (78-SM H20 vs 132-SM H100/H200).
  double const ridge_tokens = num_device_sms == 78 ? 34.0 : 210.0;
  double const lambda = static_cast<double>(shape_n > 0 ? shape_n : 1u);
  int const k_blocks = std::max(1, div_up(static_cast<int>(shape_k), block_k));
  // Bandwidth-bound low-M long-K grouped decode: 3-CTA/SM M64xN8 with 4 stages.
  if (shape_n <= 2 && shape_k > 512 && (shape_k % 512) == 0 && shape_m >= 2048) {
    GemmSmemLayout const layout(4, 64, 8, block_k, true);
    if (layout.size() <= GemmSmemLayout::kThreeCtaCapacity) {
      return cache_and_return(std::make_tuple(64, 8, 4, 1, layout.size()));
    }
  }
  // Short-K small-M grouped GEMM uses 3-CTA/SM BLOCK_M=64 to increase per-SM concurrency.
  // Keep BLOCK_M dividing shape_m so SwapAB TMA D stores never clip SMEM row pitch.
  bool const use_three_cta_sm = (shape_k <= 512 && shape_n <= 24);
  int const block_m = (use_three_cta_sm || shape_m <= 64 || (shape_m % 128) != 0) ? 64 : 128;
  int const smem_cap =
      use_three_cta_sm ? GemmSmemLayout::kThreeCtaCapacity : GemmSmemLayout::kCapacity;
  int const max_block_n = use_three_cta_sm ? 32 : 128;

  int best_block_n = 16;
  int best_num_stages = 4;
  int best_smem_size = 0;
  double best_cost = 1e30;
  constexpr int kThreeCtaStages[] = {6, 5, 4};
  constexpr int kDefaultStages[] = {8, 7, 6, 5, 4};

  for (int block_n = 8; block_n <= max_block_n; block_n += 8) {
    int stages = 0;
    int num_d_buffers = 1;
    int smem_size = 0;
    auto const try_stage = [&](int s) -> bool {
      GemmSmemLayout const layout(s, block_m, block_n, block_k, true);
      if (layout.size() <= smem_cap) {
        stages = s;
        num_d_buffers = layout.num_d_buffers;
        smem_size = layout.size();
        return true;
      }
      return false;
    };
    if (use_three_cta_sm) {
      for (int s : kThreeCtaStages) {
        if (try_stage(s)) break;
      }
    } else {
      for (int s : kDefaultStages) {
        if (try_stage(s)) break;
      }
    }
    if (stages == 0) continue;

    double const expected_tiles = expected_poisson_tiles(lambda, block_n);
    double const tile_overhead =
        (0.45 + 0.35 * static_cast<double>(block_n) / static_cast<double>(block_m)) /
        static_cast<double>(k_blocks);
    double const mem_cost = expected_tiles * (1.0 + tile_overhead);
    // Scale ridge for 1-WG (block_m=64) and 3-CTA/SM residency.
    double const eff_ridge = ridge_tokens * (use_three_cta_sm ? 0.75 : (block_m == 64 ? 0.5 : 1.0));
    double const math_cost = expected_tiles * (static_cast<double>(block_n) + 3.0) / eff_ridge;
    double const d_penalty =
        num_d_buffers == 1 ? (0.20 / static_cast<double>(k_blocks) + 0.03) * expected_tiles : 0.0;
    double const stage_penalty = (!use_three_cta_sm && stages < 6)
                                     ? 0.03 * static_cast<double>(6 - stages) * expected_tiles
                                     : 0.0;
    double const cost = std::max(mem_cost, math_cost) + 0.05 * std::min(mem_cost, math_cost) +
                        d_penalty + stage_penalty + 0.0004 * static_cast<double>(block_n);
    if (cost < best_cost) {
      best_cost = cost;
      best_block_n = block_n;
      best_num_stages = stages;
      best_smem_size = smem_size;
    }
  }
  return cache_and_return(
      std::make_tuple(block_m, best_block_n, best_num_stages, 1, best_smem_size));
}

inline GemmConfig get_best_gemm_config(uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                                       int num_groups, int num_device_sms,
                                       bool is_grouped_contiguous, bool swap_ab,
                                       bool allow_tma_multicast) {
  if (swap_ab && num_groups > 1) {
    return get_best_grouped_swapab_config(shape_m, shape_n, shape_k, num_device_sms);
  }
  // Choose candidate block sizes
  std::vector<int> block_ms;
  block_ms.push_back((!is_grouped_contiguous && shape_m <= 64) ? 64 : 128);

  // Candidate block sizes for N dimension
  std::vector<int> block_ns;
  for (int i = 16; i <= 128; i += 8) {
    block_ns.push_back(i);
  }

  // Lambda functions for calculating waves and utilization
  auto fix_wave_saturate = [num_device_sms](int x) -> int { return x == 0 ? num_device_sms : x; };

  auto get_num_waves = [shape_m, shape_n, num_groups, num_device_sms](int block_m,
                                                                      int block_n) -> int {
    return div_up(div_up(shape_m, block_m) * div_up(shape_n, block_n) * num_groups, num_device_sms);
  };

  auto get_last_wave_util = [shape_m, shape_n, num_groups, num_device_sms, &fix_wave_saturate](
                                int block_m, int block_n) -> int {
    return fix_wave_saturate((div_up(shape_m, block_m) * div_up(shape_n, block_n) * num_groups) %
                             num_device_sms);
  };

  // Find best block sizes
  int best_block_m = 0;
  int best_block_n = 0;
  for (int block_m : block_ms) {
    for (int block_n : block_ns) {
      bool success = false;
      int num_waves = get_num_waves(block_m, block_n);
      int best_num_waves = best_block_m == 0 ? INT_MAX : get_num_waves(best_block_m, best_block_n);

      if (best_block_m == 0 || best_block_n == 0) {
        success = true;
      } else if (num_waves < best_num_waves) {
        success = true;
      } else if (num_waves == best_num_waves) {
        // Check last wave utilization
        int util = get_last_wave_util(block_m, block_n);
        int best_util = get_last_wave_util(best_block_m, best_block_n);
        success = util > best_util ||
                  (util == best_util &&
                   (block_m > best_block_m || (block_m == best_block_m && block_n < best_block_n)));
      }

      if (success) {
        best_block_m = block_m;
        best_block_n = block_n;
      }
    }
  }

  // Find best number of stages
  int best_num_stages = 0;
  int best_smem_size = 0;

  std::vector<int> stage_candidates;
  if (!swap_ab && 128 % best_block_n != 0) {
    stage_candidates = {6, 5, 4};
  } else {
    stage_candidates = {8, 7, 6, 5, 4};
  }

  for (int num_stages : stage_candidates) {
    int smem_size = get_smem_size(num_stages, best_block_m, best_block_n, 128, swap_ab);
    if (smem_size <= GemmSmemLayout::kCapacity) {
      best_num_stages = num_stages;
      best_smem_size = smem_size;
      break;
    }
  }

  // Determine TMA multicast settings (only GemmType::Normal supports cluster multicast).
  int best_num_tma_multicast = 1;

  if (allow_tma_multicast && !is_grouped_contiguous) {
    if (!swap_ab) {
      if (shape_m >= 1024 && is_tma_multicast_legal(shape_n, best_block_n, 2, num_device_sms) &&
          num_groups == 1) {
        best_num_tma_multicast = 2;
      }
    } else {
      if (shape_n >= 1024 && is_tma_multicast_legal(shape_m, best_block_m, 2, num_device_sms) &&
          num_groups == 1) {
        best_num_tma_multicast = 2;
      }
    }
  }

  return std::make_tuple(best_block_m, best_block_n, best_num_stages, best_num_tma_multicast,
                         best_smem_size);
}
}  // namespace deep_gemm::jit
