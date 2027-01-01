// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>
#include <cub/block/block_radix_sort.cuh>

namespace flashinfer::qsa_scorer {

enum class Reduction { kMax, kMean, kSumRelu };

struct Params {
  const int32_t *pages, *indptr, *lengths, *requests, *block_bases;
  int32_t *indices, *error;
  uint8_t* bitmap;
  int64_t q_row, q_head, k_page, k_token, k_head;
  int rows, num_requests, num_pages, num_entries, page_size;
  int kv_heads, group_size, top_k, num_blocks;
  Reduction reduction;
};

constexpr int kThreads = 256;

// Each lane loads eight adjacent elements. One subgroup scores a token, reusing a
// KV head's key vector for the queries in its GQA group.
template <typename T, int Dim>
__device__ __forceinline__ float Score(const Params& p, const T* q, const T* k) {
  struct alignas(16) Vec {
    T x[8];
  };
  constexpr int lanes = Dim / 8;
  const int lane = threadIdx.x % lanes;
  const unsigned mask = (0xffffffffu >> (32 - lanes)) << ((threadIdx.x % 32) - lane);
  float score = 0.f;
  for (int h = 0; h < p.kv_heads; ++h) {
    Vec key = reinterpret_cast<const Vec*>(k + h * p.k_head)[lane];
    float group = p.reduction == Reduction::kMax ? -CUDART_INF_F : 0.f;
    for (int g = 0; g < p.group_size; ++g) {
      Vec query = reinterpret_cast<const Vec*>(q + (h * p.group_size + g) * p.q_head)[lane];
      float dot = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot = fmaf(float(query.x[i]), float(key.x[i]), dot);
      }
#pragma unroll
      for (int d = lanes / 2; d; d /= 2) {
        dot += __shfl_down_sync(mask, dot, d, lanes);
      }
      if (p.reduction == Reduction::kMax) {
        group = fmaxf(group, dot);
      } else {
        group += p.reduction == Reduction::kMean ? dot : fmaxf(0.f, dot);
      }
    }
    score += p.reduction == Reduction::kMean ? group / p.group_size : group;
  }
  return score;
}

// Check even unreferenced CSR entries in checked eager mode. Kernels still guard
// every device-derived address when these diagnostics are disabled or captured.
__device__ inline void CheckMetadata(const Params& p) {
  int64_t tid = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  int64_t stride = int64_t(gridDim.x) * kThreads;
  for (int64_t i = tid; i <= p.num_requests; i += stride) {
    int offset = p.indptr[i];
    if ((i == 0 && offset != 0) || (i == p.num_requests && offset != p.num_entries) ||
        (i && offset < p.indptr[i - 1])) {
      atomicOr(p.error, 1);
    }
  }
  for (int64_t i = tid; i < p.num_entries; i += stride) {
    if (unsigned(p.pages[i]) >= unsigned(p.num_pages)) atomicOr(p.error, 2);
  }
}

template <int Items>
__device__ __forceinline__ void WriteBitmap(const Params& p, uint32_t* bits,
                                            const int (&ids)[Items], int keep, int base,
                                            bool clear) {
  constexpr int tile = kThreads * Items;
  // Several winners can select the same four-token block. Combine them in
  // shared memory before writing one byte per global block, even on replay.
  for (int64_t first = 0; first < p.num_blocks; first += tile * 32) {
    int width = min(tile * 32, int(p.num_blocks - first));
    for (int i = threadIdx.x; i * 32 < width; i += kThreads) bits[i] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      if (threadIdx.x * Items + i < keep && ids[i] >= 0) {
        int64_t bit = base + ids[i] / 4 - first;
        if (bit >= 0 && bit < width) atomicOr(&bits[bit / 32], 1u << (bit % 32));
      }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += kThreads) {
      const bool selected = (bits[i / 32] >> (i % 32)) & 1;
      if (clear || selected) p.bitmap[int64_t(blockIdx.x) * p.num_blocks + first + i] = selected;
    }
    __syncthreads();
  }
}

template <typename T, int Dim, int Items>
__global__ void ScorerTopk(Params p, const T* q, const T* k) {
  constexpr int tile = kThreads * Items;
  constexpr int lanes = Dim / 8;
  using Sort = cub::BlockRadixSort<float, kThreads, Items, int>;
  __shared__ union {
    float scores[tile];
    typename Sort::TempStorage sort;
    uint32_t bits[tile];
  } smem;

  if (p.error) CheckMetadata(p);
  const int row = blockIdx.x;
  if (row >= p.rows) return;
  const int req = p.requests ? p.requests[row] : row;
  const bool mapped = unsigned(req) < unsigned(p.num_requests);
  const int begin = mapped ? p.indptr[req] : -1;
  const int end = mapped ? p.indptr[req + 1] : -1;
  int length = p.lengths[row];
  const int base = p.block_bases ? p.block_bases[row] : 0;
  // A zero-width bitmap can have a null data pointer. Still validate explicit block bases.
  const bool check_bitmap = p.bitmap || p.block_bases;
  if (begin < 0 || end < begin || end > p.num_entries || length < 0 ||
      length > int64_t(end - begin) * p.page_size ||
      (check_bitmap && (base < 0 || base + (int64_t(length) + 3) / 4 > p.num_blocks))) {
    if (p.error && threadIdx.x == 0) atomicOr(p.error, 4);
    length = 0;
  }

  const int target = min(length, p.top_k);
  int32_t* out = p.indices + int64_t(row) * p.top_k;
  for (int64_t rank = int64_t(target) + threadIdx.x; rank < p.top_k; rank += kThreads) {
    out[rank] = -1;
  }

  // The four-item instance only serves K <= 512 and never needs a second pass.
  constexpr bool wide = Items > 4;
  // A very wide selection can exceed the register budget. Resume below the
  // last emitted (score, ID) in that case, without allocating global scratch.
  __shared__ float cutoff;
  __shared__ int cutoff_id;
  int written = 0;
  do {
    const int batch = min(3 * tile / 4, target - written);
    float scores[Items];
    int ids[Items];
    // Keep the best K pairs in registers. Appending new tokens in logical order
    // makes CUB's stable descending sort break ties by the lower logical index,
    // including ties spanning tiles and non-monotonic physical page tables.
    int keep = 0;
    for (int start = 0; start < length;) {
      const int count = min(tile - keep, length - start);
      for (int i = threadIdx.x / lanes; i < count; i += kThreads / lanes) {
        int token = start + i;
        int page = p.pages[begin + token / p.page_size];
        float score = -CUDART_INF_F;
        if (unsigned(page) < unsigned(p.num_pages)) {
          const T* key = k + page * p.k_page + (token % p.page_size) * p.k_token;
          score = Score<T, Dim>(p, q + row * p.q_row, key);
          if (wide && written && (score > cutoff || (score == cutoff && token <= cutoff_id))) {
            score = -CUDART_INF_F;
          }
        }
        if (threadIdx.x % lanes == 0) smem.scores[i] = score;
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        const int offset = int(threadIdx.x) * Items + i - keep;
        if (offset >= 0) {
          scores[i] = offset < count ? smem.scores[offset] : -CUDART_INF_F;
          ids[i] = scores[i] == -CUDART_INF_F ? -1 : start + offset;
        }
      }
      __syncthreads();
      Sort(smem.sort).SortDescending(scores, ids);
      __syncthreads();
      start += count;
      keep = min(start, batch);
    }

#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int rank = threadIdx.x * Items + i;
      if (rank < batch) {
        out[written + rank] = ids[i];
        if (wide && rank == batch - 1) {
          cutoff = scores[i];
          cutoff_id = ids[i];
        }
      }
    }
    if (p.bitmap) WriteBitmap(p, smem.bits, ids, keep, base, written == 0);
    if constexpr (!wide) return;
    written += batch;
    __syncthreads();
  } while (written < target);
}

}  // namespace flashinfer::qsa_scorer
