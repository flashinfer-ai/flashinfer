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

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace flashinfer::shared_kv_decode {

struct PlanParams {
  const int *table, *lengths, *indptr;
  int64_t stride;  // dense row stride, or flat index capacity for CSR
  int batch, width, page_size, num_pages, pages, splits, height;
  int *count, *headers, *rows, *snapshot, *spans, *order, *wide;
  int4* choices;
};

constexpr int kPlanWarps = 8;
constexpr int kStripe = 64 / kPlanWarps;
constexpr unsigned kFull = 0xffffffffu;

// Keep counter reset on the compute queue when replayed in a CUDA graph.
__global__ void ResetCount(int* count) { *count = 0; }

__device__ __forceinline__ int Rank(unsigned peers, int lane) {
  return __popc(peers & ((1u << lane) - 1u));
}

// z=0 preserves the caller's order and takes the only page snapshot.
// Other CTAs verify both proposed orderings against the same input.
__device__ __forceinline__ int Row(const PlanParams& a, int split, int b) {
  if (!blockIdx.z || b >= a.batch) return b;
  return (blockIdx.z == 1 ? a.order : a.wide)[split * a.batch + b];
}

// Each lane represents one request. Split the equivalence classes into
// fixed-height tiles, preserving cohort order within each class.
__device__ __forceinline__ void Commit(const PlanParams& a, int b, int split, int start, int n,
                                       unsigned peers) {
  int lane = threadIdx.x % 32;
  if (b < a.batch) a.spans[b * a.splits + split] = n;
  int rank = Rank(peers, lane);
  int local = rank % a.height;
  unsigned leaders = __ballot_sync(kFull, n > 0 && local == 0);
  int offset = 0;
  if (lane == 0 && leaders) offset = atomicAdd(a.count, __popc(leaders));
  offset = __shfl_sync(kFull, offset, 0);
  if (n <= 0) return;
  // The nearest preceding leader in the same class owns this row.
  int leader = 31 - __clz(leaders & peers & (kFull >> (31 - lane)));
  int task = offset + Rank(leaders, leader);
  a.rows[task * a.height + local] = b;
  if (local == 0) {
    a.headers[4 * task] = b * a.splits * a.pages + start;
    a.headers[4 * task + 1] = min(a.height, __popc(peers) - rank);
    a.headers[4 * task + 2] = n;
    a.headers[4 * task + 3] = split;
  }
}

// Score layouts independently. Each lane records the exact class of
// one (row, split). Only the selected layout writes to the task queue.
__device__ __forceinline__ void Emit(const PlanParams& a, int split, int start, int n,
                                     unsigned peers) {
  int i = blockIdx.y * 32 + threadIdx.x % 32;
  if (!a.choices) {
    Commit(a, i, split, start, n, peers);
    return;
  }
  if (i < a.batch) {
    int idx = (blockIdx.z * a.splits + split) * a.batch + i;
    a.choices[idx] = make_int4(Row(a, split, i), start, n, int(peers));
  }
}

// Number of 32-key K/V stages issued by this tile. Count only its leader.
__device__ __forceinline__ int Stages(int n, unsigned peers, int lane, int height) {
  return n > 0 && Rank(peers, lane) % height == 0 ? (n + 31) / 32 : 0;
}

// Propagate the lowest lane through alternating equivalence classes.
// Disconnected components may choose different cuts without losing
// any tile obtainable with a cohort-wide boundary.
__device__ __forceinline__ unsigned Component(unsigned first, unsigned last) {
  if (!__any_sync(kFull, last & ~first)) return first;
  int label = __ffs(first);
  bool changed;
  do {
    int next = __reduce_min_sync(first, __reduce_min_sync(last, label));
    changed = label != next;
    label = next;
  } while (__any_sync(kFull, changed));
  return __match_any_sync(kFull, label);
}

// One warp per eight candidate boundaries. A prefix/suffix scan of exact
// page-match masks lets all cuts share the same page comparisons.
__device__ __forceinline__ void ChooseCut(const PlanParams& a, int split, int n,
                                          const unsigned (&masks)[kStripe]) {
  const int unit = max(1, a.pages / 32);
  const int middle = min(32, a.pages);
  __shared__ unsigned stripes[kPlanWarps][32], selected[2][kPlanWarps][32];
  __shared__ int scores[kPlanWarps][32];
  __shared__ unsigned first[32], last[32];
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  unsigned suffix[kStripe + 1];
  // Any two rows sharing the left part must agree on the first
  // column. Sharing a nonempty right part requires equal lengths and
  // agreement on the last live column. These two relations bound every
  // possible sharing class, including when groups cross.
  int extent = unit * a.page_size;
  if (warp == 0) first[lane] = masks[0] & __match_any_sync(kFull, min(n, extent));
  unsigned length_match = __match_any_sync(kFull, n);
  int end = (max(n, 1) - 1) / extent;
  unsigned all = kFull;
#pragma unroll
  for (int i = 0; i < kStripe; ++i) {
    if (end == warp * kStripe + i) last[lane] = masks[i] & length_match;
    all &= masks[i];
  }
  stripes[warp][lane] = all;
  __syncthreads();
  unsigned group = Component(first[lane], last[lane]);
  unsigned left = kFull, right = kFull;
#pragma unroll
  for (int w = 0; w < kPlanWarps; ++w) {
    if (w < warp) left &= stripes[w][lane];
    if (w > warp) right &= stripes[w][lane];
  }
  suffix[kStripe] = right;
#pragma unroll
  for (int i = kStripe - 1; i >= 0; --i) suffix[i] = masks[i] & suffix[i + 1];

  int best = INT_MAX;
  unsigned best_l = 0, best_r = 0;
#pragma unroll
  for (int i = 0; i < kStripe; ++i) {
    int cut = warp * kStripe + i;
    if (cut > 0 && cut < middle * 2) {
      int l = min(n, cut * unit * a.page_size);
      int r = n < 0 ? -1 : n - l;
      unsigned ml = left & __match_any_sync(kFull, l);
      unsigned mr = suffix[i] & __match_any_sync(kFull, r);
      int cost = Stages(l, ml, lane, a.height) + Stages(r, mr, lane, a.height);
      cost = __reduce_add_sync(group, cost);
      // Prefer balanced intervals, then the earliest cut, on a tie.
      int score = (cost * 64 + abs(cut - middle)) * 64 + cut;
      if (score < best) {
        best = score;
        best_l = ml;
        best_r = mr;
      }
    }
    left &= masks[i];
  }
  scores[warp][lane] = best;
  selected[0][warp][lane] = best_l;
  selected[1][warp][lane] = best_r;
  __syncthreads();
  if (warp >= 2) return;
  int score = INT_MAX;
#pragma unroll
  for (int w = 0; w < kPlanWarps; ++w) score = min(score, scores[w][lane]);
  int cut = score % 64;
  int span = min(n, cut * unit * a.page_size);
  if (warp && n >= 0) span = n - span;
  Emit(a, split + warp, split * a.pages + warp * cut * unit, span,
       selected[warp][cut / kStripe][lane]);
}

// Read either an ordinary block table or FlashInfer's indptr / indices /
// last-page-length vectors. Invalid offsets must never reach a page load.
__device__ __forceinline__ int Sequence(const PlanParams& a, int b, int64_t& offset) {
  offset = 0;
  if (b >= a.batch) return 0;
  int n = a.lengths[b];
  if (!a.indptr) {
    offset = int64_t(b) * a.stride;
    return n >= 0 && n <= a.width * a.page_size ? n : -1;
  }
  int start = a.indptr[b], end = a.indptr[b + 1];
  if (start < 0 || end < start || end > a.stride || end - start > a.width) return -1;
  if (start == end) return 0;
  offset = start;
  return n > 0 && n <= a.page_size ? (end - start - 1) * a.page_size + n : -1;
}

// A stable rank within a fixed set of 128 rows or its larger parent.
// Two probes propose neighbors only. All live pages must still match.
constexpr int kPool = 128;
constexpr int kParent = 4 * kPool;

__device__ __forceinline__ void Propose(const PlanParams& a, int split, int step, int* order,
                                        uint2* probes, uint64_t* keys, int width) {
  int lane = threadIdx.x;
  int base = blockIdx.y * blockDim.x;
  int first = lane / width * width;
  int end = min(first + width, a.batch - base);
  uint2 x = probes[lane];
  bool left = false, right = false;
#pragma unroll 8
  for (int i = first; i < end; ++i) {
    left |= i != lane && probes[i].x == x.x;
    right |= i != lane && probes[i].y == x.y;
  }
  // A private ID should not scramble requests sharing the other probe.
  uint64_t key = (uint64_t(left ? x.x : UINT_MAX) << 32) | (right ? x.y : UINT_MAX);
  keys[lane] = key;
  __syncthreads();
  if (lane >= end) return;
  int pos = first;
#pragma unroll 8
  for (int i = first; i < end; ++i) {
    pos += keys[i] < key || (keys[i] == key && i < lane);
  }
  int loc = split * a.batch + base + pos;
  order[loc] = base + lane;
  if (step == 2 && split + 1 < a.splits) order[loc + a.batch] = base + lane;
}

template <int Pool>
__global__ void Cluster(const __grid_constant__ PlanParams a, int step) {
  __shared__ uint2 probes[Pool];
  __shared__ uint64_t keys[Pool];
  int lane = threadIdx.x;
  int b = blockIdx.y * Pool + lane;
  int split = blockIdx.x * step;
  int start = split * a.pages;
  int mid = start + step * a.pages / 2;
  int64_t off;
  int n = Sequence(a, b, off);
  uint2 probe = make_uint2(UINT_MAX, UINT_MAX);
  if (n > start * a.page_size) probe.x = a.table[off + start];
  if (n > int64_t(mid) * a.page_size) probe.y = a.table[off + mid];
  probes[lane] = probe;
  __syncthreads();
  Propose(a, split, step, a.order, probes, keys, kPool);
  if constexpr (Pool > kPool) {
    __syncthreads();
    Propose(a, split, step, a.wide, probes, keys, Pool);
  }
}

// First optimize the original vs. proposed order within every child.
// Then compare the sum of child minima with a single parent proposal.
// Decide for both halves of a pair together to preserve exact cuts.
template <int Pool>
__global__ __launch_bounds__(Pool * 2) void Select(const __grid_constant__ PlanParams a) {
  constexpr int W = kPool / 32;
  __shared__ int2 scores[2 * Pool / 32];
  const int lane = threadIdx.x % 32;
  const int i = blockIdx.y * Pool + threadIdx.x % Pool;
  const int split = blockIdx.x * (blockDim.x / Pool) + threadIdx.x / Pool;
  const bool valid = i < a.batch && split < a.splits;
  const int slot = split * a.batch + i;
  int4 identity = make_int4(a.batch, 0, 0, 0), grouped = identity, parent = identity;
  if (valid) {
    identity = a.choices[slot];
    grouped = a.choices[slot + a.batch * a.splits];
    if constexpr (Pool > kPool) parent = a.choices[slot + 2 * a.batch * a.splits];
  }
  // One warp can sum 32 ceil(n/32) terms for n <= INT_MAX - 31.
  // Aggregate warp totals in 64 bits.
  int original = Stages(identity.z, identity.w, lane, a.height);
  int local = __reduce_add_sync(kFull, Stages(grouped.z, grouped.w, lane, a.height) - original);
  int wide = 0;
  if constexpr (Pool > kPool) {
    wide = __reduce_add_sync(kFull, Stages(parent.z, parent.w, lane, a.height) - original);
  }
  if (!lane) scores[threadIdx.x / 32] = make_int2(local, wide);
  __syncthreads();
  if (split >= a.splits) return;
  int4 picked = identity;
  int64_t best = 0, delta = 0;
#pragma unroll
  for (int c = 0; c < Pool / kPool; ++c) {
    int64_t diff = 0;
#pragma unroll
    for (int w = 0; w < W; ++w) {
      int2 v = scores[c * W + w];
      diff += v.x;
      delta += v.y;
      if (blockDim.x > Pool) {
        v = scores[c * W + w + Pool / 32];
        diff += v.x;
        delta += v.y;
      }
    }
    if (diff < 0) {
      best += diff;
      if (c == threadIdx.x % Pool / kPool) picked = grouped;
    }
  }
  if constexpr (Pool > kPool) {
    if (delta < best) picked = parent;
  }
  if (valid) a.order[slot] = picked.x;
  Commit(a, picked.x, split, picked.y, picked.z, picked.w);
}

// Fixed intervals can be arbitrarily long when the caller limits scratch.
// Stream through bounded panels and combine the partial equivalence classes.
__device__ __forceinline__ void Fixed(const PlanParams& a, int split) {
  constexpr int Rows = 32 / kPlanWarps;
  __shared__ int ids[32][33], live[32];
  __shared__ unsigned matches[kPlanWarps][32];
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int base = blockIdx.y * 32;
  int start = split * a.pages;
  int remaining[Rows], requests[Rows];
  int64_t offsets[Rows];
#pragma unroll
  for (int i = 0; i < Rows; ++i) {
    int b = Row(a, split, base + warp + i * kPlanWarps);
    requests[i] = b;
    int len = Sequence(a, b, offsets[i]);
    remaining[i] = len >= 0 ? min(max(0, len - start * a.page_size), a.pages * a.page_size) : -1;
  }
  unsigned peers = kFull;
  for (int j = 0; j < a.pages; j += 32) {
    int idx = j + lane;
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
      int r = warp + i * kPlanWarps;
      bool active = idx < a.pages && idx * a.page_size < remaining[i];
      int id = active ? a.table[offsets[i] + start + idx] : 0;
      if (__any_sync(kFull, id < 0 || id >= a.num_pages)) remaining[i] = -1;
      ids[r][lane] = id;
      if (active && !blockIdx.z) a.snapshot[requests[i] * a.splits * a.pages + start + idx] = id;
      if (lane == 0) live[r] = remaining[i];
    }
    __syncthreads();
#pragma unroll
    for (int p = warp; p < 32; p += kPlanWarps) {
      peers &= __match_any_sync(kFull, ids[lane][p]);
    }
    __syncthreads();
  }
  matches[warp][lane] = peers;
  __syncthreads();
  if (warp != 0) return;
  int n = live[lane];
  peers = __match_any_sync(kFull, n);
#pragma unroll
  for (int w = 0; w < kPlanWarps; ++w) peers &= matches[w][lane];
  Emit(a, split, start, n, peers);
}

// Each warp owns eight columns of Unit physical pages each. Read adjacent
// IDs in vectors, then transpose within the warp to match across requests.
// The final column may be partial. Zero padding cannot extend a match
// because both sides of every cut also compare the live token count.
template <int Unit>
__device__ __forceinline__ void Paired(const PlanParams& a, int split) {
  constexpr int Vectors = Unit == 1 ? 2 : 4;
  constexpr int Rows = 32 / Vectors;
  constexpr int Panels = kStripe * Unit / (4 * Vectors);
  __shared__ int4 panel[kPlanWarps][32][Vectors + 1];
  __shared__ unsigned flags[kPlanWarps];
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int base = blockIdx.y * 32;
  int start = split * a.pages;
  int64_t offset;
  int b = Row(a, split, base + lane);
  int len = Sequence(a, b, offset);
  int n = len < 0 ? -1 : min(max(0, len - start * a.page_size), 2 * a.pages * a.page_size);
  unsigned masks[kStripe];
  bool bad = false;
#pragma unroll
  for (int i = 0; i < kStripe; ++i) masks[i] = kFull;
#pragma unroll
  for (int p = 0; p < Panels; ++p) {
    int at = ((warp * Panels + p) * Vectors + lane % Vectors) * 4;
#pragma unroll
    for (int i = 0; i < 32; i += Rows) {
      int row = i + lane / Vectors;
      int live = __shfl_sync(kFull, n, row);
      auto off = __shfl_sync(kFull, offset, row);
      int target = __shfl_sync(kFull, b, row);
      int4 x = make_int4(0, 0, 0, 0);
      if (at * a.page_size < live) {
        const int* src = a.table + off + start + at;
        int* dst = a.snapshot + target * a.splits * a.pages + start + at;
        if ((at + 3) * a.page_size < live &&
            (reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) % 16 == 0) {
          x = *reinterpret_cast<const int4*>(src);
          if (!blockIdx.z) *reinterpret_cast<int4*>(dst) = x;
        } else {
          x.x = src[0];
          if ((at + 1) * a.page_size < live) x.y = src[1];
          if ((at + 2) * a.page_size < live) x.z = src[2];
          if ((at + 3) * a.page_size < live) x.w = src[3];
          if (!blockIdx.z) {
            dst[0] = x.x;
            if ((at + 1) * a.page_size < live) dst[1] = x.y;
            if ((at + 2) * a.page_size < live) dst[2] = x.z;
            if ((at + 3) * a.page_size < live) dst[3] = x.w;
          }
        }
      }
      panel[warp][row][lane % Vectors] = x;
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < Vectors; ++i) {
      int4 x = panel[warp][lane][i];
      int col = (p * Vectors + i) * 4;
      bad |=
          min(min(x.x, x.y), min(x.z, x.w)) < 0 || max(max(x.x, x.y), max(x.z, x.w)) >= a.num_pages;
      masks[col / Unit] &= __match_any_sync(kFull, x.x);
      masks[(col + 1) / Unit] &= __match_any_sync(kFull, x.y);
      masks[(col + 2) / Unit] &= __match_any_sync(kFull, x.z);
      masks[(col + 3) / Unit] &= __match_any_sync(kFull, x.w);
    }
    __syncwarp();
  }
  // A single out-of-range ID must suppress every task for this row in
  // the pair, including candidates evaluated by the other warps.
  unsigned invalid = __ballot_sync(kFull, bad);
  if (lane == 0) flags[warp] = invalid;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kPlanWarps; ++i) invalid |= flags[i];
  if (invalid & (1u << lane)) n = -1;
  ChooseCut(a, split, n, masks);
}

template <int Unit>
__global__ void BuildTiles(const __grid_constant__ PlanParams a) {
  int split = blockIdx.x * (Unit ? 2 : 1);
  if constexpr (Unit != 0) {
    if (split + 1 < a.splits) {
      Paired<Unit>(a, split);
      return;
    }
  }
  Fixed(a, split);
}
}  // namespace flashinfer::shared_kv_decode
