// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int kThreads = 256;
constexpr int kItems = 8;
constexpr int kMaxFastBlocks = kThreads * kItems;
constexpr int kTopK = 512;
constexpr int kWidth = 2052;

__device__ __forceinline__ int find_request(int token, const int* __restrict__ cu, int batch) {
  int lo = 0;
  int hi = batch;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (cu[mid] <= token)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

__device__ __forceinline__ int4 v18_identity_value(int col4, int count) {
  const int c = col4 << 2;
  int4 v;
  v.x = (c < count) ? c : -1;
  v.y = (c + 1 < count) ? c + 1 : -1;
  v.z = (c + 2 < count) ? c + 2 : -1;
  v.w = (col4 == kWidth / 4 - 1) ? count : ((c + 3 < count) ? c + 3 : -1);
  return v;
}

__device__ __forceinline__ void v18_store_cs(int4* p, const int4& v) {
  asm volatile("st.global.cs.v4.s32 [%0], {%1,%2,%3,%4};\n" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

__device__ __forceinline__ float block_score(const __nv_fp8_e4m3* __restrict__ q,
                                             const __nv_fp8_e4m3* __restrict__ k) {
  float score = 0.0f;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    float dot = 0.0f;
#pragma unroll 4
    for (int d = 0; d < 128; ++d) {
      dot = fmaf(static_cast<float>(q[h * 128 + d]), static_cast<float>(k[d]), dot);
    }
    score += qsa_relu_exact(dot);
  }
  return score;
}

// Find the bucket containing the descending one-based rank.  Bins are split
// into contiguous per-thread runs so the final reverse walk is local.
__device__ __forceinline__ void find_radix_crossing(const int* histogram, int bins, int rank,
                                                    int* warp_prefix, int* result) {
  int tid = static_cast<int>(threadIdx.x);
  int lane = tid & 31;
  int warp = tid >> 5;
  int bins_per_thread = bins / kThreads;
  int base = tid * bins_per_thread;
  int local = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    if (i < bins_per_thread) local += histogram[base + i];

  int inclusive = local;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) inclusive += other;
  }
  if (lane == 31) warp_prefix[warp] = inclusive;
  __syncthreads();
  if (tid == 0) {
    int sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      int count = warp_prefix[w];
      warp_prefix[w] = sum;
      sum += count;
    }
    warp_prefix[8] = sum;
  }
  __syncthreads();

  int below = warp_prefix[warp] + inclusive - local;
  int above = warp_prefix[8] - below - local;
#pragma unroll
  for (int i = 7; i >= 0; --i) {
    if (i < bins_per_thread) {
      int count = histogram[base + i];
      if (above < rank && rank <= above + count) {
        result[0] = base + i;
        result[1] = above;
      }
      above += count;
    }
  }
  __syncthreads();
}

__global__ __launch_bounds__(kThreads, 1) void qsa_indexer_kernel(
    const __nv_fp8_e4m3* __restrict__ qi, const __nv_fp8_e4m3* __restrict__ ck,
    const int* __restrict__ cu, const int* __restrict__ cpage_base, int* __restrict__ packed,
    int total_tokens, int batch) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (token >= total_tokens) return;

  // The common W5 shape has two short requests.  Verify that invariant from
  // cu_seqlens on-device; an uneven split with a scored row takes the exact
  // path below.
  if (batch == 2 && total_tokens == 4057) {
    const int split = cu[1];
    if (split <= 2051 && total_tokens - split <= 2051) {
      int4* out4 = reinterpret_cast<int4*>(packed);
      const int g0 = token * (2 * kThreads) + tid;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int g = g0 + k * kThreads;
        const int row = g / (kWidth / 4);
        const int col4 = g - row * (kWidth / 4);
        const int count = row - (row >= split ? split : 0) + 1;
        v18_store_cs(out4 + g, v18_identity_value(col4, count));
      }
      // The remaining one-int4-per-row tail is a disjoint flat interval;
      // assign it to the first 16 CTAs for coalesced stores.
      constexpr int kTailCtas = (4057 + kThreads - 1) / kThreads;
      if (token < kTailCtas) {
        const int g = total_tokens * (2 * kThreads) + token * kThreads + tid;
        if (g >= total_tokens * (2 * kThreads + 1)) return;
        const int row = g / (kWidth / 4);
        const int col4 = g - row * (kWidth / 4);
        const int count = row - (row >= split ? split : 0) + 1;
        v18_store_cs(out4 + g, v18_identity_value(col4, count));
      }
      return;
    }
  }

  int req = find_request(token, cu, batch);
  int pos = token - cu[req];
  int visible = (pos + 1) >> 2;
  int* out = packed + static_cast<long long>(token) * kWidth;

  // For <=512 visible blocks, top-k contains every visible block.  Expansion
  // plus the causal tail is exactly the ascending interval [0, pos].
  if (visible <= kTopK) {
    int4* out4 = reinterpret_cast<int4*>(out);
    for (int v = tid; v < 512; v += kThreads) {
      int j = v << 2;
      out4[v] = make_int4(j <= pos ? j : -1, j + 1 <= pos ? j + 1 : -1, j + 2 <= pos ? j + 2 : -1,
                          j + 3 <= pos ? j + 3 : -1);
    }
    if (tid == 0) {
      out4[512] = make_int4(2048 <= pos ? 2048 : -1, 2049 <= pos ? 2049 : -1,
                            2050 <= pos ? 2050 : -1, pos + 1);
    }
    return;
  }

  const __nv_fp8_e4m3* q = qi + static_cast<long long>(token) * 512;
  const __nv_fp8_e4m3* keys = ck + (static_cast<long long>(cpage_base[req]) * 64) * 128;

  __shared__ uint32_t score_keys[kMaxFastBlocks];
  __shared__ int histogram[2048];
  __shared__ int radix_result[2];
  __shared__ int warp_counts[8];
  __shared__ int warp_offsets[9];
  __shared__ int selected_base;
  __shared__ int equal_base;

  // The dispatcher sends at most 6000 tokens here, so visible <= 1500 and one
  // kMaxFastBlocks score buffer always covers the row (the host launch checks
  // this bound).
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    int b = tid + i * kThreads;
    if (b < visible) {
      float s = block_score(q, keys + static_cast<long long>(b) * 128);
      score_keys[b] = qsa_score_key_exact(s);
    } else {
      score_keys[b] = 0;
    }
  }
  __syncthreads();

  // Three exact radix rounds locate the 512th FP32 score.  All scores are
  // nonnegative, so their unsigned bit patterns have the same ordering.
  for (int i = tid; i < 1024; i += kThreads) histogram[i] = 0;
  __syncthreads();
  for (int i = 0; i < kItems; ++i) {
    int b = tid + i * kThreads;
    if (b < visible) atomicAdd(&histogram[score_keys[b] >> 21], 1);
  }
  __syncthreads();
  find_radix_crossing(histogram, 1024, kTopK, warp_offsets, radix_result);
  int high = radix_result[0];
  int rank_high = kTopK - radix_result[1];

  for (int i = tid; i < 2048; i += kThreads) histogram[i] = 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    int b = tid + i * kThreads;
    uint32_t bits = score_keys[b];
    if (b < visible && static_cast<int>(bits >> 21) == high)
      atomicAdd(&histogram[(bits >> 10) & 0x7ffu], 1);
  }
  __syncthreads();
  find_radix_crossing(histogram, 2048, rank_high, warp_offsets, radix_result);
  int middle = radix_result[0];
  int rank_middle = rank_high - radix_result[1];

  for (int i = tid; i < 1024; i += kThreads) histogram[i] = 0;
  __syncthreads();
  uint32_t upper_prefix = (static_cast<uint32_t>(high) << 11) | static_cast<uint32_t>(middle);
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    int b = tid + i * kThreads;
    uint32_t bits = score_keys[b];
    if (b < visible && (bits >> 10) == upper_prefix) atomicAdd(&histogram[bits & 0x3ffu], 1);
  }
  __syncthreads();
  find_radix_crossing(histogram, 1024, rank_middle, warp_offsets, radix_result);
  uint32_t threshold_score = (static_cast<uint32_t>(high) << 21) |
                             (static_cast<uint32_t>(middle) << 10) |
                             static_cast<uint32_t>(radix_result[0]);
  int equal_needed = rank_middle - radix_result[1];

  // Scan selected flags in block-index order.  Ballots provide warp-local
  // prefix ranks; eight warp counts provide the CTA prefix.  This directly
  // emits ascending ids, eliminating a second key sort.
  if (tid == 0) {
    selected_base = 0;
    equal_base = 0;
  }
  __syncthreads();
  int lane = tid & 31;
  int warp = tid >> 5;
#pragma unroll
  for (int tile = 0; tile < kItems; ++tile) {
    int b = tile * kThreads + tid;
    uint32_t score_bits = score_keys[b];
    bool equal = b < visible && score_bits == threshold_score;
    unsigned int equal_vote = __ballot_sync(0xffffffffu, equal);
    if (lane == 0) warp_counts[warp] = __popc(equal_vote);
    __syncthreads();
    if (tid == 0) {
      int base = equal_base;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        warp_offsets[w] = base;
        base += warp_counts[w];
      }
      equal_base = base;
    }
    __syncthreads();
    unsigned int lower = (1u << lane) - 1u;
    int equal_rank = warp_offsets[warp] + __popc(equal_vote & lower);
    bool chosen =
        b < visible && (score_bits > threshold_score || (equal && equal_rank < equal_needed));
    unsigned int vote = __ballot_sync(0xffffffffu, chosen);
    if (lane == 0) warp_counts[warp] = __popc(vote);
    __syncthreads();
    if (tid == 0) {
      int base = selected_base;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        warp_offsets[w] = base;
        base += warp_counts[w];
      }
      selected_base = base;
    }
    __syncthreads();
    if (chosen) {
      int rank = warp_offsets[warp] + __popc(vote & lower);
      int v = b * 4;
      out[rank * 4 + 0] = v + 0;
      out[rank * 4 + 1] = v + 1;
      out[rank * 4 + 2] = v + 2;
      out[rank * 4 + 3] = v + 3;
    }
    __syncthreads();
  }

  int tail = pos + 1 - visible * 4;
  if (tid < 3) out[2048 + tid] = (tid < tail) ? visible * 4 + tid : -1;
  if (tid == 0) out[kWidth - 1] = 2048 + tail;
}
