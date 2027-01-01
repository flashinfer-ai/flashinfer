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
// sm_90a "large" (Cake): CTAs of 384 threads, one per SM, over one query row, or over the union
// of the keys of up to eight rows of a request. By shape:
// - request: up to eight rows share an exact key bitmap for tables of up to 128 pages;
// - full_request: on wide tables, up to eight heads can share an entire request's
//   keys. At 16 heads, quad_tail can split seven rows into four and three;
// - group (from 128 rows, at most 16 heads): 4 rows (else 2) of a request share their keys;
//   group_split also splits a group's keys over a cooperative grid;
// - pair: 2 rows share keys on short tables. Seven-row verification can
//   schedule the unpaired rows after the pairs. On wide tables
//   a mixed grid runs pairs and single rows; quad can fold two waves of pairs
//   into one wave of four-row groups for up to 16 heads;
// - one_tile (1 row): 64 CTAs of one 64-key tile each, merged by the cooperative grid;
// - csplit16 (up to 8 rows), cluster (8-15 rows), csplit2 (2, 4, 5 or 6 CTAs): a row's keys
//   split over the CTAs of a thread block cluster, merged through distributed shared memory;
// - split, split_lean (few rows): a row's keys split over up to 32 CTAs of a cooperative grid;
// - swap (from 128 requests of 1 row of at most 8 heads), else plain: one CTA per row.
// The cooperative kernels write their partials to the workspace and merge them after a grid sync.
#include <algorithm>
#include <iterator>
#include <mutex>
#include <unordered_map>

#include "../../common.cuh"
#include "cake_generated/cluster_device.cuh"
#include "cake_generated/csplit16_device.cuh"
#include "cake_generated/csplit2_device.cuh"
#include "cake_generated/group_device.cuh"
#include "cake_generated/group_split_device.cuh"
#include "cake_generated/one_tile_device.cuh"
#include "cake_generated/plain_device.cuh"
#include "cake_generated/split_device.cuh"
#include "cake_generated/split_lean_device.cuh"
#include "cake_generated/swap_device.cuh"

// Wide pair decode can fall back to the plain body during graph replay.
#include "cake_generated/pair_device.cuh"

using namespace flashinfer::sdsa_nvfp4;

namespace {
constexpr int kSmemPlain = 231168;
constexpr int kSmemSplit = 224384;
constexpr int kSmemOneTile = 44416;
constexpr int kSmemSwap = 113024;
constexpr int kSmemCluster = 218496;
constexpr int kSmemSplitLean = 225024;
constexpr int kSmemPair = 228480;
constexpr int kSmemCsplit = 224384;
constexpr int kSmemGroup = 230528;
constexpr int kCsplit = 16;          // CTAs of a csplit16 cluster (a non-portable size)
constexpr int kClusterSize = 8;      // portable split, four 64-key tiles per CTA
constexpr int kGroup4MinRows = 128;  // query rows from which groups of 4 rows share their keys
constexpr int kGroup2MinRows = 256;  // query rows from which groups of 2 rows share their keys
constexpr int kGroupMaxSplits = 16;  // key splits of a row group
constexpr int kPairMinRows = 256;    // query rows from which row pairs share their keys
constexpr int kOneTileCtas = 64;
constexpr int kThreads = 384;
constexpr int64_t kPartialFloats = 16512;  // per CTA of a cooperative grid
constexpr int kMaxCoop = 132;              // CTAs of a cooperative grid the partials hold
constexpr int64_t kPartialBytes = AlignUp(kMaxCoop * kPartialFloats * 4);
// The kernels form gather offsets in 16-byte units in 32 bits (page * 1152 + ...).
constexpr int64_t kMaxPages = 3728270;

#define SDSA_KERNEL(name) cake_##name::device::kernel_kf_cake_##name

// Indexed by cluster width. Each specialization has a static cluster dimension.
using cake_csplit2::device::kernel_kf_cake_csplit2;
using SplitKernel = decltype(&kernel_kf_cake_csplit2<2>);
const SplitKernel kSplitKernels[] = {nullptr,
                                     nullptr,
                                     kernel_kf_cake_csplit2<2>,
                                     nullptr,
                                     kernel_kf_cake_csplit2<4>,
                                     kernel_kf_cake_csplit2<5>,
                                     kernel_kf_cake_csplit2<6>};

// Per device: the kernels' shared memory set up, and how many CTAs or clusters run at once.
struct Limits {
  int max_coop;      // CTAs of a cooperative grid
  int max_csplit16;  // csplit16 clusters
  bool cluster8;     // an 8-CTA cluster of `cluster` fits
  int max_cluster8;  // concurrent clusters for the portable split
  int max_clusters[std::size(kSplitKernels)] = {};
};

const Limits& LoadLimits(int device) {
  static std::mutex mutex;
  static std::unordered_map<int, Limits> limits;
  std::lock_guard<std::mutex> lock(mutex);
  auto found = limits.find(device);
  if (found != limits.end()) return found->second;
  const std::pair<const void*, int> kernels[] = {
      {reinterpret_cast<const void*>(SDSA_KERNEL(plain)), kSmemPlain},
      {reinterpret_cast<const void*>(SDSA_KERNEL(split)), kSmemSplit},
      {reinterpret_cast<const void*>(SDSA_KERNEL(split_lean)), kSmemSplitLean},
      {reinterpret_cast<const void*>(SDSA_KERNEL(pair)), std::max(kSmemPlain, kSmemPair)},
      {reinterpret_cast<const void*>(cake_pair::device::kernel_kf_cake_quad), kSmemPlain},
      {reinterpret_cast<const void*>(SDSA_KERNEL(one_tile)), kSmemOneTile},
      {reinterpret_cast<const void*>(SDSA_KERNEL(swap)), kSmemSwap},
      {reinterpret_cast<const void*>(SDSA_KERNEL(cluster)), kSmemCluster},
      {reinterpret_cast<const void*>(SDSA_KERNEL(csplit16)), kSmemCsplit},
      {reinterpret_cast<const void*>(cake_group::device::kernel_kf_cake_request), kSmemGroup},
      {reinterpret_cast<const void*>(cake_pair::device::kernel_kf_cake_full_request), kSmemPlain},
      {reinterpret_cast<const void*>(cake_pair::device::kernel_kf_cake_quad_tail), kSmemPlain},
      {reinterpret_cast<const void*>(SDSA_KERNEL(group)), kSmemGroup},
      {reinterpret_cast<const void*>(SDSA_KERNEL(group_split)), kSmemGroup},
  };
  for (const auto& [kernel, smem] : kernels) {
    CheckCuda(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem),
              "cudaFuncSetAttribute");
  }
  CheckCuda(cudaFuncSetAttribute(SDSA_KERNEL(csplit16),
                                 cudaFuncAttributeNonPortableClusterSizeAllowed, 1),
            "cudaFuncSetAttribute");
  Limits l{std::min(kMaxCoop, SmCount(device)), 0, false, 0};
  cudaLaunchAttribute cluster[1];
  cluster[0].id = cudaLaunchAttributeClusterDimension;
  cluster[0].val.clusterDim = {kCsplit, 1, 1};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kCsplit * 8);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = kSmemCsplit;
  cfg.attrs = cluster;
  cfg.numAttrs = 1;
  // A query that fails leaves the count 0: its path is not taken.
  if (cudaOccupancyMaxActiveClusters(&l.max_csplit16, SDSA_KERNEL(csplit16), &cfg) != cudaSuccess)
    l.max_csplit16 = 0;
  for (unsigned width = 2; width < std::size(kSplitKernels); ++width) {
    const auto kernel = kSplitKernels[width];
    if (!kernel) continue;
    CheckCuda(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemCsplit),
        "cudaFuncSetAttribute");
    cluster[0].val.clusterDim = {width, 1, 1};
    cfg.gridDim = dim3(width * (kMaxCoop / width));
    if (cudaOccupancyMaxActiveClusters(&l.max_clusters[width], kernel, &cfg) != cudaSuccess)
      l.max_clusters[width] = 0;
  }
  int cluster_size = 0;
  cfg.gridDim = dim3(kClusterSize * (kMaxCoop / kClusterSize));
  cfg.dynamicSmemBytes = kSmemCluster;
  cfg.numAttrs = 0;
  l.cluster8 = cudaOccupancyMaxPotentialClusterSize(&cluster_size, SDSA_KERNEL(cluster), &cfg) ==
                   cudaSuccess &&
               cluster_size >= kClusterSize;
  if (l.cluster8 &&
      cudaOccupancyMaxActiveClusters(&l.max_cluster8, SDSA_KERNEL(cluster), &cfg) != cudaSuccess)
    l.max_cluster8 = 0;
  cudaGetLastError();
  return limits.emplace(device, l).first->second;
}

// The per-device entries are immutable and never erased. Avoid locking twice
// when small_run_sized checks residency and then forwards to large_run.
const Limits& LimitsOf(int device) {
  static thread_local int cached_device = -1;
  static thread_local const Limits* cached = nullptr;
  if (!cached || device != cached_device) {
    cached = &LoadLimits(device);
    cached_device = device;
  }
  return *cached;
}

// MTP verification: the eight-way split avoids a second merge launch. A
// second wave costs more than it saves, even for one excess row.
bool Cluster8Shape(int64_t total, int64_t rows) {
  return rows > 1 && rows <= 8 && total >= kClusterSize && total < 2 * kClusterSize;
}

// With up to 16 heads, the shorter distributed merge pays for itself if
// every row fits in one wave. Leave headroom for cluster placement within GPCs.
int VerificationSplit(int64_t total, int64_t rows, int64_t heads, int64_t table_width) {
  // Keep the same reduction for native and padded heads on dense-only tables.
  if (table_width <= 2048 / 64) return 0;
  if (rows <= 1 || rows > 8 || heads > 16 || total < 16 || total > 30) return 0;
  if (total == 16) return 6;
  return total <= 22 ? 5 : 4;
}
}  // namespace

int64_t large_workspace_bytes() { return kPartialBytes; }

// Wide tables need a dictionary instead of the union bitmaps. The device
// chooses a prefix to pair at replay time and runs other rows independently.
static bool WidePair(TensorView query, TensorView kv_cache, TensorView positions,
                     TensorView block_table) {
  constexpr int kMaxTableWidth = (1 << 20) / 64;
  constexpr int kMaxDecodeRows = 8;
  constexpr int kMaxTotalRows = 128 * kMaxDecodeRows;
  const int64_t width = block_table.size(1);
  const int64_t total = query.size(0);
  const int64_t rows = total / block_table.size(0);
  constexpr int kSms = cake_pair::device::kPairSms;
  if (width <= 4096 || width > kMaxTableWidth || total <= kSms || total > kMaxTotalRows ||
      rows > kMaxDecodeRows || rows < 2 || kv_cache.size(0) > kMaxPages ||
      reinterpret_cast<uintptr_t>(Ptr<int>(positions)) % alignof(int4) != 0) {
    return false;
  }
  const auto pairs = block_table.size(0) * (rows / 2);
  if (pairs < kSms && total - pairs > kSms) return false;
  return SmCount(query.device().device_id) == kSms;
}

bool sm90_prefer_large(TensorView query, TensorView kv_cache, TensorView positions,
                       TensorView block_table) {
  const int64_t total = query.size(0);
  const int64_t rows = total / block_table.size(0);
  const int width = VerificationSplit(total, rows, query.size(1), block_table.size(1));
  if (width) {
    return kv_cache.size(0) <= kMaxPages &&
           total <= LimitsOf(query.device().device_id).max_clusters[width];
  }
  if (Cluster8Shape(total, rows)) {
    return kv_cache.size(0) <= kMaxPages &&
           total <= LimitsOf(query.device().device_id).max_cluster8;
  }
  return WidePair(query, kv_cache, positions, block_table);
}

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
  const Limits& limits = LimitsOf(device);
  const int max_coop = limits.max_coop;
  auto* partials = reinterpret_cast<float*>(workspace);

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
  cfg.stream = Stream(device);
  cudaLaunchAttribute attr[1];
  // kind: 0 plain launch, 1 cooperative grid, n > 1 clusters of n CTAs.
  auto launch = [&](auto kernel, int grid, int threads, int smem, int kind, int splits,
                    auto... extra) {
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.numAttrs = kind == 0 ? 0 : 1;
    cfg.attrs = kind == 0 ? nullptr : attr;
    if (kind == 1) {
      attr[0].id = cudaLaunchAttributeCooperative;
      attr[0].val.cooperative = 1;
    } else if (kind > 1) {
      attr[0].id = cudaLaunchAttributeClusterDimension;
      attr[0].val.clusterDim = {static_cast<unsigned>(kind), 1, 1};
    }
    CheckCuda(cudaLaunchKernelEx(&cfg, kernel, q, kv, pos, bt, o, kind == 1 ? partials : nullptr,
                                 static_cast<unsigned*>(nullptr), sc1, sc2, rows, tw, splits, nh,
                                 extra...),
              "large launch");
  };

  // Amortize the fixed bitmap scan over at least five rows. At eight rows
  // the existing four-row route also shares keys, so require a fuller wave.
  constexpr int request_sms = cake_pair::device::kPairSms;
  const int min_batch = rows == 8 ? 5 * request_sms / 6 : 2 * request_sms / 3;
  if (tw <= cake_group::device::kRequestPages && rows >= 5 && rows <= 8 && B >= min_batch &&
      B <= request_sms && (nh <= 8 || (nh <= 16 && rows == 7)) &&
      reinterpret_cast<uintptr_t>(pos) % alignof(int4) == 0 && max_coop == request_sms) {
    const int width = nh <= 8 ? 8 : 4;
    launch(cake_group::device::kernel_kf_cake_request, B * ((rows + width - 1) / width), kThreads,
           kSmemGroup, 0, 1, width);
    return;
  }

  // Groups of G rows of at most 16 heads share the union of their keys: the union's bitmap holds
  // G bits per position of the request (G tw <= 8192).
  int G = 0;
  if (rows % 4 == 0 && nh <= 16 && tw <= 2048 && R >= kGroup4MinRows) {
    G = 4;
  } else if (rows % 2 == 0 && nh <= 16 && tw <= 4096 && R >= kGroup2MinRows) {
    G = 2;
  }
  if (G > 0) {
    const int groups = R / G;
    int splits = 1;  // a power of two: the hash split
    while (splits * 2 <= kGroupMaxSplits && splits * 2 * groups <= max_coop) splits *= 2;
    if (splits > 1) {
      launch(SDSA_KERNEL(group_split), groups * splits, kThreads, kSmemGroup, 1, splits, G);
    } else {
      launch(SDSA_KERNEL(group), groups, kThreads, kSmemGroup, 0, 1, G);
    }
    return;
  }
  // The short-table path uses bitmaps. Wide tables use a bounded dictionary.
  if (rows == cake_pair::device::kCompactOddRows && nh == 32 &&
      tw <= cake_group::device::kRequestPages && B >= cake_pair::device::kCompactOddMinBatch &&
      B <= request_sms && max_coop == request_sms &&
      reinterpret_cast<uintptr_t>(pos) % alignof(int4) == 0) {
    // Keep enough CTAs and shared memory for the unpaired replay path.
    launch(SDSA_KERNEL(pair), R, kThreads, std::max(kSmemPlain, kSmemPair), 0, 1);
    return;
  }
  if (rows % 2 == 0 && tw <= 2048 && R >= kPairMinRows) {
    launch(SDSA_KERNEL(pair), R / 2, kThreads, kSmemPair, 0, 1);
    return;
  }
  if (WidePair(query, kv_cache, positions, block_table)) {
    // A single 64-head tile covers every row on the small shards.
    if (nh <= 8 && rows >= 5 && B >= cake_pair::device::kFullMinBatch &&
        B <= cake_pair::device::kFullMaxBatch) {
      launch(cake_pair::device::kernel_kf_cake_full_request, R, kThreads, kSmemPlain, 0, 1);
      return;
    }
    // Four rows fit the 64-head tile. Fold two or four waves of pairs
    // into one or two waves of groups; leave partial waves on the mixed grid.
    const bool even_waves =
        (R > cake_pair::device::kSecondWave && R <= 4 * cake_pair::device::kPairSms) ||
        R > cake_pair::device::kFourthWave;
    if (nh == 16 && rows == 7 && B >= cake_pair::device::kPartialQuadMinBatch &&
        B <= cake_pair::device::kFullMaxBatch) {
      launch(cake_pair::device::kernel_kf_cake_quad_tail, R, kThreads, kSmemPlain, 0, 1);
      return;
    }
    if (nh <= 16 && rows % 4 == 0 && even_waves) {
      launch(cake_pair::device::kernel_kf_cake_quad, R, kThreads, kSmemPlain, 0, 1);
      return;
    }
    launch(SDSA_KERNEL(pair), R, kThreads, std::max(kSmemPlain, kSmemPair), 0, 1);
    return;
  }
  if (R == 1 && max_coop >= kOneTileCtas) {
    launch(SDSA_KERNEL(one_tile), kOneTileCtas, 256, kSmemOneTile, 1, kOneTileCtas);
    return;
  }
  if ((rows == 1 && R == kClusterSize && limits.cluster8) ||
      (Cluster8Shape(R, rows) && R <= limits.max_cluster8)) {
    launch(SDSA_KERNEL(cluster), R * kClusterSize, kThreads, kSmemCluster, 0, kClusterSize);
    return;
  }
  const int width = VerificationSplit(R, rows, nh, tw);
  if (width && R <= limits.max_clusters[width]) {
    launch(kSplitKernels[width], R * width, kThreads, kSmemCsplit, width, width);
    return;
  }
  // Up to 8 rows: a cluster of 16 CTAs per row, when every cluster runs at once.
  if (R * kCsplit <= kMaxCoop && R <= limits.max_csplit16 && !(rows == 1 && R == 8)) {
    launch(SDSA_KERNEL(csplit16), R * kCsplit, kThreads, kSmemCsplit, kCsplit, kCsplit);
    return;
  }
  // Rows that would take two cooperative splits: 2-CTA clusters.
  if (R * 2 <= kMaxCoop && R * 4 > kMaxCoop && R <= limits.max_clusters[2]) {
    launch(kSplitKernels[2], R * 2, kThreads, kSmemCsplit, 2, 2);
    return;
  }
  int splits = 1;
  if (2 * R <= max_coop) {
    splits = std::min(max_coop / R, 32);
    if (R > 1 && splits > 16) splits = 16;  // several rows: shorter merges beat finer slices
  }
  if (splits > 2) {
    launch(SDSA_KERNEL(split), R * splits, kThreads, kSmemSplit, 1, splits);
  } else if (splits == 2) {  // many tiles per CTA: per-key offsets precomputed once
    launch(SDSA_KERNEL(split_lean), R * splits, kThreads, kSmemSplitLean, 1, splits);
  } else if (R >= 128 && rows == 1 && nh <= 8) {
    launch(SDSA_KERNEL(swap), R, 256, kSmemSwap, 0, 1);
  } else {
    launch(SDSA_KERNEL(plain), R, kThreads, kSmemPlain, 0, 1);
  }
}
