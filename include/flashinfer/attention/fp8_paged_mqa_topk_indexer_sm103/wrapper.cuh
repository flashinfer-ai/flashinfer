// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace wrapper_detail {
// Live-value check. It runs on kStatusSlots CTAs so its depth does not grow
// with the row count or the size of the key pool: CTA b takes every
// kStatusSlots-th group of weight rows and scale entries and writes its own
// status byte on every call (fresh, never a sticky error, and no ordering
// between CTAs is needed). The bytes fill two 64-bit words, which Unpack ORs
// with two loads. Integer comparisons intentionally avoid FTZ: all positive
// IEEE encodings through +inf compare equal iff bit-equal. A row is valid
// iff its first weight is positive and not NaN and the other three are
// bit-equal to it.
constexpr int kStatusSlots = 16;
constexpr int kCheckThreads = 1024;

static __global__ void Check(const float* weights, int64_t t, const float* scale, int64_t n,
                             unsigned char* status) {
  bool bad_scale = false, bad_weights = false;
  const int64_t lane = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t lanes = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = 4 * lane; i < n; i += 4 * lanes)
    for (int j = 0; j < 4 && i + j < n; ++j)
      bad_scale |= __float_as_uint(scale[i + j]) != 0x3f800000u;
  for (int64_t r = lane; r < t; r += lanes) {
    const float* row = weights + 4 * r;
    unsigned v0 = __float_as_uint(row[0]), v1 = __float_as_uint(row[1]);
    unsigned v2 = __float_as_uint(row[2]), v3 = __float_as_uint(row[3]);
    bad_weights |= v0 == 0 || v0 > 0x7f800000u || v1 != v0 || v2 != v0 || v3 != v0;
  }
  int s = __syncthreads_or(bad_scale);
  int w = __syncthreads_or(bad_weights);
  if (!threadIdx.x) status[blockIdx.x] = (unsigned char)((s ? 1 : 0) | (w ? 2 : 0));
}

template <int Width, int K>
static __global__ void Unpack(const int* packed, const int* visible, const uint64_t* status,
                              int* repair_error, int* out, int64_t t, int64_t rows) {
  static_assert(kStatusSlots == 16, "status is read as two 64-bit words");
  bool valid = (status[0] | status[1]) == 0;
  if (!valid && !blockIdx.x && !threadIdx.x) atomicOr(repair_error, 16);
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    int count = valid && r < t ? visible[r] : 0;
    for (int j = threadIdx.x; j < K; j += blockDim.x)
      out[r * K + j] = j < count ? packed[r * Width + 4 * j] >> 2 : -1;
  }
}
}  // namespace wrapper_detail
