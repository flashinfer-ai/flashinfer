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
// sm_90a "large" (Cake): one CTA of 384 threads per query row, or per pair of rows of a request
// over the union of their keys (pair, from 256 query rows). With few rows, each row's keys are
// split over up to 32 CTAs of one cooperative launch; the last CTA of a row merges the partials
// (split, split_lean). Every CTA takes over half of the SM's shared memory, so one
// runs per SM.
#include <algorithm>

#include "../../common.cuh"
#include "../scratch.cuh"
#include "cake_generated/pair_device.cuh"
#include "cake_generated/plain_device.cuh"
#include "cake_generated/split_device.cuh"
#include "cake_generated/split_lean_device.cuh"

using namespace flashinfer::sdsa_nvfp4;

namespace {
constexpr int kSmemPlain = 231168;
constexpr int kSmemSplit = 224384;
constexpr int kSmemSplitLean = 225024;
constexpr int kSmemPair = 228480;
constexpr int kPairMinRows = 256;  // query rows from which row pairs share their keys
constexpr int kThreads = 384;
constexpr int64_t kPartialFloats = 16512;  // per CTA of a split
constexpr int kMaxCoop = 132;              // CTAs of a cooperative launch the partials hold
constexpr int64_t kPartialBytes = AlignUp(kMaxCoop * kPartialFloats * 4);
// The kernels form gather offsets in 16-byte units in 32 bits (page * 1152 + ...).
constexpr int64_t kMaxPages = 3728270;
}  // namespace

int64_t large_workspace_bytes() { return sm90::kCounterBytes + kPartialBytes; }

void large_run(TensorView query, TensorView kv_cache, TensorView positions, TensorView block_table,
               double bmm1_scale, double bmm2_scale, TensorView out, char* workspace) {
  TVM_FFI_CHECK(kv_cache.size(0) <= kMaxPages, ValueError)
      << "the sm_90a large kernel takes a kv_cache of at most " << kMaxPages << " pages";
  const int R = static_cast<int>(query.size(0));
  const int B = static_cast<int>(block_table.size(0));
  const int tw = static_cast<int>(block_table.size(1));
  const int rows = R / B;
  const int nh = static_cast<int>(query.size(1));
  const int device = query.device().device_id;
  const std::pair<const void*, int> kernels[] = {
      {reinterpret_cast<const void*>(cake_plain::device::kernel_kf_cake_plain), kSmemPlain},
      {reinterpret_cast<const void*>(cake_split::device::kernel_kf_cake_split), kSmemSplit},
      {reinterpret_cast<const void*>(cake_split_lean::device::kernel_kf_cake_split_lean),
       kSmemSplitLean},
      {reinterpret_cast<const void*>(cake_pair::device::kernel_kf_cake_pair), kSmemPair},
  };
  for (const auto& [kernel, smem] : kernels) SetMaxDynamicSmem(kernel, smem, device);
  const int max_coop = std::min(kMaxCoop, SmCount(device));
  auto* counters = reinterpret_cast<unsigned*>(workspace);
  auto* partials = reinterpret_cast<float*>(workspace + sm90::kCounterBytes);

  // Stock arithmetic: K and V are RN_E4M3(value / 6), so the scores and the output take the 6
  // back; the scores are in the log2 domain, and l sums 448 p.
  const float sc1 = static_cast<float>(bmm1_scale * 6.0 * 1.4426950408889634);
  const float sc2 = static_cast<float>(bmm2_scale * 6.0);
  auto* q = Ptr<uint8_t>(query);
  auto* kv = Ptr<uint8_t>(kv_cache);
  auto* pos = Ptr<int>(positions);
  auto* bt = Ptr<int>(block_table);
  auto* o = Ptr<unsigned>(out);
  cudaLaunchConfig_t cfg = {};
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.stream = Stream(device);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;
  attr[0].val.cooperative = 1;
  auto launch = [&](auto kernel, int grid, int smem, bool cooperative, int splits) {
    cfg.gridDim = dim3(grid, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.attrs = cooperative ? attr : nullptr;
    cfg.numAttrs = cooperative ? 1 : 0;
    CheckCuda(cudaLaunchKernelEx(&cfg, kernel, q, kv, pos, bt, o, cooperative ? partials : nullptr,
                                 cooperative ? counters : nullptr, sc1, sc2, rows, tw, splits, nh),
              "large launch");
  };

  // Row pairs share the union of their keys: even rows per request, contexts of at most 2048
  // pages. From 256 rows the pairs fill the GPU without key splits.
  if (rows % 2 == 0 && tw <= 2048 && R >= kPairMinRows) {
    launch(cake_pair::device::kernel_kf_cake_pair, R / 2, kSmemPair, false, 1);
    return;
  }
  int splits = 1;
  if (2 * R <= max_coop) {
    splits = std::min(max_coop / R, 32);
    if (R > 1 && splits > 16) splits = 16;  // several rows: shorter merges beat finer slices
  }
  if (splits > 2) {
    launch(cake_split::device::kernel_kf_cake_split, R * splits, kSmemSplit, true, splits);
  } else if (splits == 2) {  // many tiles per CTA: per-key offsets precomputed once
    launch(cake_split_lean::device::kernel_kf_cake_split_lean, R * splits, kSmemSplitLean, true,
           splits);
  } else {
    launch(cake_plain::device::kernel_kf_cake_plain, R, kSmemPlain, false, 1);
  }
}
