/*
 * Copyright (c) 2022-2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <cub/cub.cuh>

namespace moe::dev::routing {

namespace topk {

////////////////////////////////////////////////////////////////////////////////////////////////////
namespace cg = cooperative_groups;

////////////////////////////////////////////////////////////////////////////////////////////////////

static constexpr int WarpSize = 32;
static constexpr int MaxNumExpertsUnit = 128;
static constexpr int MaxSupportedTopExperts = 32;

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename TypeExpW_>
struct TopKRedType {
  using TypeExpW = TypeExpW_;
  static_assert(std::is_same_v<TypeExpW, float> || std::is_same_v<TypeExpW, half> ||
                    std::is_same_v<TypeExpW, __nv_bfloat16>,
                "Top K reduction only implemented for float, float16 and bfloat16");

  using TypeCmp = std::conditional_t<sizeof(TypeExpW) == 4, uint64_t, uint32_t>;
  using IdxT = std::conditional_t<sizeof(TypeExpW) == 4, int32_t, int16_t>;
  static constexpr int moveBits = (sizeof(TypeExpW) == 4) ? 32 : 16;
  static constexpr int maxIdx = 65535;

  TypeCmp compVal;

  static __host__ __device__ inline TypeCmp makeCmpVal(TypeExpW val, int32_t idx = 0) {
    auto valueBits = cub::Traits<TypeExpW>::TwiddleIn(
        reinterpret_cast<typename cub::Traits<TypeExpW>::UnsignedBits&>(val));
    TypeCmp compactTmp = valueBits;
    compactTmp = (compactTmp << moveBits) | (0xFFFF & (maxIdx - idx));
    // Use 65535 minus idx to give higher priority to elements with smaller indices.
    return compactTmp;
  }

  static __host__ __device__ inline void unpack(TypeExpW& value, int32_t& index, TypeCmp cmp) {
    // Since idx is always smaller than 65536 and positive, we can directly use it as the lower 16
    // bits
    index = maxIdx - static_cast<int32_t>(cmp & 0xFFFF);

    auto compactTmp = cmp >> moveBits;
    auto valueBits = cub::Traits<TypeExpW>::TwiddleOut(
        reinterpret_cast<typename cub::Traits<TypeExpW>::UnsignedBits&>(compactTmp));
    value = reinterpret_cast<TypeExpW&>(valueBits);
  }

  __host__ __device__ TopKRedType() = default;

  __host__ __device__ TopKRedType(TypeExpW val, int32_t idx) : compVal(makeCmpVal(val, idx)) {}

  __host__ __device__ operator TypeCmp() const noexcept { return compVal; }

  __device__ inline TypeCmp reduce(cg::thread_block_tile<WarpSize> const& warp) {
    // 32-bit keys (bf16/fp16) reduce with redux.sync.max.u32 directly. 64-bit keys
    // (float) split into hi=value / lo=idx-complement and take two
    // redux.sync.max.u32 (masking non-winning lanes' lo to 0), re-packed to the
    // lexicographic 64-bit max -- bit-identical to cg::reduce, used as the fallback
    // when fast redux is unavailable.
#ifdef __CUDA_ARCH__
    static constexpr bool hasFastRedux = (__CUDA_ARCH__ / 100) >= 9;
#else
    static constexpr bool hasFastRedux = false;
#endif
    if constexpr (!hasFastRedux) {
      return cg::reduce(warp, compVal, cg::greater<TypeCmp>{});
    } else if constexpr (sizeof(TypeCmp) == 8) {
      uint32_t hi = static_cast<uint32_t>(compVal >> 32);
      uint32_t lo = static_cast<uint32_t>(compVal & 0xffffffffu);
      uint32_t maxHi;
      asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(maxHi) : "r"(hi));
      uint32_t loContrib = (hi == maxHi) ? lo : 0u;
      uint32_t maxLo;
      asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(maxLo) : "r"(loContrib));
      return (static_cast<TypeCmp>(maxHi) << 32) | static_cast<TypeCmp>(maxLo);
    } else {
      TypeCmp result;
      asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(result) : "r"(compVal));
      return result;
    }
  }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

#define TOPK_SWAP(I, J)                                   \
  {                                                       \
    auto pairMin = min(topK[I].compVal, topK[J].compVal); \
    auto pairMax = max(topK[I].compVal, topK[J].compVal); \
    topK[I].compVal = pairMax;                            \
    topK[J].compVal = pairMin;                            \
  }

// Helper to check if N is a power of 2
template <int N>
struct IsPowerOf2 {
  static constexpr bool value = (N > 0) && ((N & (N - 1)) == 0);
};

// Helper to compute the next power of 2 (>= N).
template <int N>
struct NextPow2 {
 private:
  static constexpr unsigned u = static_cast<unsigned>(N - 1);
  static constexpr unsigned s1 = u | (u >> 1);
  static constexpr unsigned s2 = s1 | (s1 >> 2);
  static constexpr unsigned s3 = s2 | (s2 >> 4);
  static constexpr unsigned s4 = s3 | (s3 >> 8);
  static constexpr unsigned s5 = s4 | (s4 >> 16);

 public:
  static constexpr int value = (N <= 1) ? 1 : static_cast<int>(s5 + 1);
};

// Batcher's odd-even mergesort as compile-time template recursion (straight-line
// SASS). Built on the span P = NextPow2<Size>; any comparator touching the padded
// tail [Size, P) is dropped at compile time, so every N (incl. non-pow-2) sorts
// the real elements with no runtime padding or storage.
template <int A, int B, int Size, typename T>
__device__ __forceinline__ void topkCompareSwap(T* a) {
  if constexpr (A < Size && B < Size) {
    if (a[A] < a[B]) {
      T tmp = a[A];
      a[A] = a[B];
      a[B] = tmp;
    }
  } else {
    (void)a;
  }
}

// Inner pair-merge loop unrolled as template recursion.
template <int I, int End, int Step, int PairStride, int Size, typename T>
__device__ __forceinline__ void topkMergePairs(T* a) {
  if constexpr (I + Step < End) {
    topkCompareSwap<I, I + Step, Size, T>(a);
    topkMergePairs<I + PairStride, End, Step, PairStride, Size, T>(a);
  } else {
    (void)a;
  }
}

// Batcher's odd-even merge of two sorted halves spanning [Lo, Lo+N) at stride R.
template <int Lo, int N, int R, int Size, typename T>
__device__ __forceinline__ void topkOEM(T* a) {
  constexpr int M = R * 2;
  if constexpr (M < N) {
    topkOEM<Lo, N, M, Size, T>(a);
    topkOEM<Lo + R, N - R, M, Size, T>(a);
    topkMergePairs<Lo + R, Lo + N, R, M, Size, T>(a);
  } else if constexpr (R < N) {
    topkCompareSwap<Lo, Lo + R, Size, T>(a);
  } else {
    (void)a;
  }
}

// Recursive Batcher's odd-even mergesort over the span [Lo, Lo+N). Size is the
// number of real (non-sentinel) elements used to drop padded comparators.
template <int Lo, int N, int Size, typename T>
__device__ __forceinline__ void topkSortBatcher(T* a) {
  if constexpr (N > 1) {
    constexpr int Half = N / 2;
    topkSortBatcher<Lo, Half, Size, T>(a);
    topkSortBatcher<Lo + Half, N - Half, Size, T>(a);
    topkOEM<Lo, N, 1, Size, T>(a);
  } else {
    (void)a;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
template <int N, typename RedType>
struct Sort {
  static_assert(N > 0 && N <= 64, "Sort only supports N in range [1, 64]");

  static __device__ void run(RedType* topK) {
    if constexpr (IsPowerOf2<N>::value) {
// Bitonic sort for power-of-2 sizes - more efficient
#pragma unroll
      for (int k = 2; k <= N; k *= 2) {
#pragma unroll
        for (int j = k / 2; j > 0; j /= 2) {
#pragma unroll
          for (int i = 0; i < N; ++i) {
            int ixj = i ^ j;
            if (ixj > i) {
              if ((i & k) == 0) {
                if (topK[i].compVal < topK[ixj].compVal) {
                  auto tmp = topK[i].compVal;
                  topK[i].compVal = topK[ixj].compVal;
                  topK[ixj].compVal = tmp;
                }
              } else {
                if (topK[i].compVal > topK[ixj].compVal) {
                  auto tmp = topK[i].compVal;
                  topK[i].compVal = topK[ixj].compVal;
                  topK[ixj].compVal = tmp;
                }
              }
            }
          }
        }
      }
    } else {
      // Non-power-of-2: Batcher OEM over NextPow2<N>, preserving the same
      // descending order as the prior odd-even transposition sort.
      constexpr int P = NextPow2<N>::value;
      topkSortBatcher<0, P, N, RedType>(topK);
    }
  }
};

template <typename RedType>
struct Sort<1, RedType> {
  static __device__ void run(RedType* topK) {}
};

template <typename RedType>
struct Sort<2, RedType> {
  static __device__ void run(RedType* topK) { TOPK_SWAP(0, 1); }
};

template <typename RedType>
struct Sort<3, RedType> {
  static __device__ void run(RedType* topK) {
    TOPK_SWAP(0, 1);
    TOPK_SWAP(1, 2);
    TOPK_SWAP(0, 1);
  }
};

template <typename RedType>
struct Sort<4, RedType> {
  static __device__ void run(RedType* topK) {
    TOPK_SWAP(0, 2);
    TOPK_SWAP(1, 3);
    TOPK_SWAP(0, 1);
    TOPK_SWAP(2, 3);
    TOPK_SWAP(1, 2);
  }
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void topkSort3DpxU32(uint32_t& a, uint32_t& b, uint32_t& c) {
  uint32_t const x = a;
  uint32_t const y = b;
  uint32_t const z = c;
  uint32_t const hi = __vimax3_u32(x, y, z);
  uint32_t const lo = __vimin3_u32(x, y, z);
  uint32_t t, mid;
  asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t) : "r"(x), "r"(y), "r"(z));
  asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(t), "r"(hi), "r"(lo));
  a = hi;
  b = mid;
  c = lo;
}
#endif

template <typename RedType>
struct Sort<8, RedType> {
  static __device__ void run(RedType* topK) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (sizeof(typename RedType::TypeCmp) == 4) {
      topkSort3DpxU32(topK[0].compVal, topK[1].compVal, topK[2].compVal);
      topkSort3DpxU32(topK[3].compVal, topK[4].compVal, topK[5].compVal);
      TOPK_SWAP(6, 7);
      TOPK_SWAP(0, 3);
      topkSort3DpxU32(topK[1].compVal, topK[4].compVal, topK[6].compVal);
      topkSort3DpxU32(topK[2].compVal, topK[5].compVal, topK[7].compVal);
      topkSort3DpxU32(topK[2].compVal, topK[3].compVal, topK[4].compVal);
      topkSort3DpxU32(topK[0].compVal, topK[1].compVal, topK[2].compVal);
      topkSort3DpxU32(topK[4].compVal, topK[5].compVal, topK[6].compVal);
      return;
    }
#endif
    // Optimal 19-comparator sorting network (vs 24-comparator bitonic).
    TOPK_SWAP(0, 2);
    TOPK_SWAP(1, 3);
    TOPK_SWAP(4, 6);
    TOPK_SWAP(5, 7);
    TOPK_SWAP(0, 4);
    TOPK_SWAP(1, 5);
    TOPK_SWAP(2, 6);
    TOPK_SWAP(3, 7);
    TOPK_SWAP(0, 1);
    TOPK_SWAP(2, 3);
    TOPK_SWAP(4, 5);
    TOPK_SWAP(6, 7);
    TOPK_SWAP(2, 4);
    TOPK_SWAP(3, 5);
    TOPK_SWAP(1, 4);
    TOPK_SWAP(3, 6);
    TOPK_SWAP(1, 2);
    TOPK_SWAP(3, 4);
    TOPK_SWAP(5, 6);
  }
};

template <typename RedType>
struct Sort<12, RedType> {
  static __device__ void run(RedType* topK) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (sizeof(typename RedType::TypeCmp) == 4) {
      topkSort3DpxU32(topK[0].compVal, topK[1].compVal, topK[2].compVal);
      topkSort3DpxU32(topK[3].compVal, topK[4].compVal, topK[5].compVal);
      topkSort3DpxU32(topK[6].compVal, topK[7].compVal, topK[8].compVal);
      topkSort3DpxU32(topK[9].compVal, topK[10].compVal, topK[11].compVal);
      topkSort3DpxU32(topK[0].compVal, topK[5].compVal, topK[10].compVal);
      topkSort3DpxU32(topK[1].compVal, topK[6].compVal, topK[11].compVal);
      topkSort3DpxU32(topK[2].compVal, topK[4].compVal, topK[8].compVal);
      topkSort3DpxU32(topK[3].compVal, topK[7].compVal, topK[9].compVal);
      topkSort3DpxU32(topK[0].compVal, topK[1].compVal, topK[3].compVal);
      topkSort3DpxU32(topK[2].compVal, topK[6].compVal, topK[7].compVal);
      topkSort3DpxU32(topK[4].compVal, topK[5].compVal, topK[9].compVal);
      topkSort3DpxU32(topK[8].compVal, topK[10].compVal, topK[11].compVal);
      TOPK_SWAP(1, 2);
      topkSort3DpxU32(topK[3].compVal, topK[4].compVal, topK[6].compVal);
      topkSort3DpxU32(topK[5].compVal, topK[7].compVal, topK[8].compVal);
      TOPK_SWAP(9, 10);
      topkSort3DpxU32(topK[2].compVal, topK[3].compVal, topK[4].compVal);
      TOPK_SWAP(5, 6);
      topkSort3DpxU32(topK[7].compVal, topK[8].compVal, topK[9].compVal);
      return;
    }
#endif
    topkSortBatcher<0, 16, 12, RedType>(topK);
  }
};

template <typename RedType>
struct Sort<16, RedType> {
  static __device__ void run(RedType* topK) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (sizeof(typename RedType::TypeCmp) == 4) {
      topkSort3DpxU32(topK[0].compVal, topK[1].compVal, topK[2].compVal);
      topkSort3DpxU32(topK[3].compVal, topK[4].compVal, topK[5].compVal);
      TOPK_SWAP(6, 7);
      topkSort3DpxU32(topK[8].compVal, topK[9].compVal, topK[10].compVal);
      topkSort3DpxU32(topK[11].compVal, topK[12].compVal, topK[13].compVal);
      TOPK_SWAP(14, 15);
      TOPK_SWAP(0, 3);
      topkSort3DpxU32(topK[1].compVal, topK[4].compVal, topK[6].compVal);
      topkSort3DpxU32(topK[2].compVal, topK[5].compVal, topK[7].compVal);
      TOPK_SWAP(8, 11);
      topkSort3DpxU32(topK[9].compVal, topK[12].compVal, topK[14].compVal);
      topkSort3DpxU32(topK[10].compVal, topK[13].compVal, topK[15].compVal);
      topkSort3DpxU32(topK[2].compVal, topK[3].compVal, topK[4].compVal);
      topkSort3DpxU32(topK[10].compVal, topK[11].compVal, topK[12].compVal);
      topkSort3DpxU32(topK[0].compVal, topK[1].compVal, topK[2].compVal);
      topkSort3DpxU32(topK[4].compVal, topK[5].compVal, topK[6].compVal);
      topkSort3DpxU32(topK[8].compVal, topK[9].compVal, topK[10].compVal);
      topkSort3DpxU32(topK[12].compVal, topK[13].compVal, topK[14].compVal);
      TOPK_SWAP(0, 10);
      TOPK_SWAP(1, 9);
      TOPK_SWAP(2, 8);
      TOPK_SWAP(4, 15);
      TOPK_SWAP(5, 14);
      TOPK_SWAP(6, 13);
      TOPK_SWAP(7, 12);
      topkSort3DpxU32(topK[0].compVal, topK[1].compVal, topK[2].compVal);
      topkSort3DpxU32(topK[3].compVal, topK[6].compVal, topK[10].compVal);
      topkSort3DpxU32(topK[4].compVal, topK[7].compVal, topK[9].compVal);
      topkSort3DpxU32(topK[5].compVal, topK[8].compVal, topK[11].compVal);
      TOPK_SWAP(12, 15);
      topkSort3DpxU32(topK[3].compVal, topK[4].compVal, topK[5].compVal);
      topkSort3DpxU32(topK[6].compVal, topK[7].compVal, topK[8].compVal);
      topkSort3DpxU32(topK[9].compVal, topK[10].compVal, topK[11].compVal);
      topkSort3DpxU32(topK[12].compVal, topK[13].compVal, topK[14].compVal);
      return;
    }
#endif
    // Optimal 60-comparator Green sorting network (vs 80-comparator bitonic).
    TOPK_SWAP(0, 1);
    TOPK_SWAP(2, 3);
    TOPK_SWAP(4, 5);
    TOPK_SWAP(6, 7);
    TOPK_SWAP(8, 9);
    TOPK_SWAP(10, 11);
    TOPK_SWAP(12, 13);
    TOPK_SWAP(14, 15);
    TOPK_SWAP(0, 2);
    TOPK_SWAP(1, 3);
    TOPK_SWAP(4, 6);
    TOPK_SWAP(5, 7);
    TOPK_SWAP(8, 10);
    TOPK_SWAP(9, 11);
    TOPK_SWAP(12, 14);
    TOPK_SWAP(13, 15);
    TOPK_SWAP(0, 4);
    TOPK_SWAP(1, 5);
    TOPK_SWAP(2, 6);
    TOPK_SWAP(3, 7);
    TOPK_SWAP(8, 12);
    TOPK_SWAP(9, 13);
    TOPK_SWAP(10, 14);
    TOPK_SWAP(11, 15);
    TOPK_SWAP(0, 8);
    TOPK_SWAP(1, 9);
    TOPK_SWAP(2, 10);
    TOPK_SWAP(3, 11);
    TOPK_SWAP(4, 12);
    TOPK_SWAP(5, 13);
    TOPK_SWAP(6, 14);
    TOPK_SWAP(7, 15);
    TOPK_SWAP(5, 10);
    TOPK_SWAP(6, 9);
    TOPK_SWAP(3, 12);
    TOPK_SWAP(13, 14);
    TOPK_SWAP(7, 11);
    TOPK_SWAP(1, 2);
    TOPK_SWAP(4, 8);
    TOPK_SWAP(1, 4);
    TOPK_SWAP(7, 13);
    TOPK_SWAP(2, 8);
    TOPK_SWAP(11, 14);
    TOPK_SWAP(2, 4);
    TOPK_SWAP(5, 6);
    TOPK_SWAP(9, 10);
    TOPK_SWAP(11, 13);
    TOPK_SWAP(3, 8);
    TOPK_SWAP(7, 12);
    TOPK_SWAP(6, 8);
    TOPK_SWAP(10, 12);
    TOPK_SWAP(3, 5);
    TOPK_SWAP(7, 9);
    TOPK_SWAP(3, 4);
    TOPK_SWAP(5, 6);
    TOPK_SWAP(7, 8);
    TOPK_SWAP(9, 10);
    TOPK_SWAP(11, 12);
    TOPK_SWAP(6, 7);
    TOPK_SWAP(8, 9);
  }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int K, typename Type>
__forceinline__ __device__ void reduceTopK(cg::thread_block_tile<WarpSize> const& warp,
                                           Type (&out)[K], int32_t (&outIdx)[K], Type value,
                                           int32_t idx, Type const minValue, int actualK = K) {
  static_assert(K > 0, "Top K must have K > 0");
  static_assert(K < WarpSize, "Top K must have K < WarpSize");
  using RedType = TopKRedType<Type>;
  RedType topK{value, idx};
  typename RedType::TypeCmp packedMax{};
#pragma unroll
  for (int kk = 0; kk < actualK; ++kk)  //@todo: check if actualK is correct
  {
    topK = kk > 0 && packedMax == topK.compVal ? RedType{minValue, idx} : topK;
    // get the next largest value
    packedMax = topK.reduce(warp);
    RedType::unpack(out[kk], outIdx[kk], packedMax);
  }
};

template <int K, typename Type, int N>
__forceinline__ __device__ void reduceTopK(cg::thread_block_tile<WarpSize> const& warp,
                                           Type (&out)[K], int32_t (&outIdx)[K], Type (&value)[N],
                                           int32_t (&idx)[N], Type const minValue,
                                           int actualK = K) {
  static_assert(K > 0, "Top K must have K > 0");
  static_assert(K <= WarpSize, "Top K must have K <= WarpSize");
  static_assert(N > 0, "Top K must have N > 0");
  static_assert(N <= 64, "Only support candidates number less than or equal to 64*32=2048");
  using RedType = TopKRedType<Type>;
  RedType topK[N];
#pragma unroll
  for (int nn = 0; nn < N; ++nn) {
    topK[nn] = RedType{value[nn], idx[nn]};
  }

  Sort<N, RedType>::run(topK);

  typename RedType::TypeCmp packedMax{};
  for (int kk = 0; kk < actualK; ++kk) {
    bool update = kk > 0 && packedMax == topK[0].compVal;
#pragma unroll
    for (int nn = 0; nn < N; ++nn) {
      topK[nn] = update && nn == N - 1 ? RedType{minValue, idx[nn]}
                 : update              ? topK[nn + 1]
                                       : topK[nn];
    }
    // get the next largest value
    packedMax = topK[0].reduce(warp);
    RedType::unpack(out[kk], outIdx[kk], packedMax);
  }
};

/// Capacity of the per-warp candidate buffer used by reduceTopKPrefiltered.
static constexpr int PrefilterTopKMaxCandidates = 2 * WarpSize;
/// reduceTopKPrefilteredForLane sorts more candidates than this, up to 32, across the warp (a
/// fixed cost); it ranks the other counts by comparing each candidate with every other one (a
/// cost per candidate).
static constexpr int PrefilterTopKSortMinCandidates = 16;

/// Value prefilter for an exact top-K over N elements per lane.
///
/// The K-th largest of the 32 per-lane maxima is a lower bound on the K-th largest value:
/// K lanes each own an element at or above it, so every top-K element has a value at or above
/// the bound. Those candidates (typically a little more than K) are written as packed
/// (value, index) keys to the warp-private `scratch` buffer (PrefilterTopKMaxCandidates keys).
///
/// Returns the number of candidates, or -1 when the bound does not exceed `minValue` (fewer than
/// K lanes hold an element above it) or admits more than PrefilterTopKMaxCandidates candidates.
/// On success every candidate is above `minValue` and at least `actualK` candidates exist.
template <typename Type, int N>
__forceinline__ __device__ int32_t prefilterTopKCandidates(
    cg::thread_block_tile<WarpSize> const& warp, Type (&value)[N], int32_t (&idx)[N],
    Type const minValue, int actualK, typename TopKRedType<Type>::TypeCmp* scratch) {
  using RedType = TopKRedType<Type>;
  int32_t const laneIdx = static_cast<int32_t>(warp.thread_rank());

  // Order-preserving value bits (the high part of the packed key).
  uint32_t bits[N];
  uint32_t laneMax = 0;
#pragma unroll
  for (int nn = 0; nn < N; ++nn) {
    bits[nn] = static_cast<uint32_t>(RedType::makeCmpVal(value[nn], idx[nn]) >> RedType::moveBits);
    laneMax = max(laneMax, bits[nn]);
  }

  // Descending bitonic sort of the per-lane maxima; lane j then holds the (j+1)-th largest.
  uint32_t sorted = laneMax;
#pragma unroll
  for (int k = 2; k <= WarpSize; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      uint32_t const other = warp.shfl_xor(sorted, j);
      bool const keepMax = ((laneIdx & j) == 0) == ((laneIdx & k) == 0);
      sorted = keepMax ? max(sorted, other) : min(sorted, other);
    }
  }
  uint32_t const bound = warp.shfl(sorted, actualK - 1);
  uint32_t const minBits =
      static_cast<uint32_t>(RedType::makeCmpVal(minValue, 0) >> RedType::moveBits);
  if (bound <= minBits) {
    return -1;
  }

  // Candidate flags as a bit mask: the count is its popcount, and the compaction below tests
  // bits rather than repeating the comparisons.
  using MaskT = std::conditional_t<(N <= 32), uint32_t, uint64_t>;
  static_assert(N <= 64, "at most 64 elements per lane");
  MaskT mask = 0;
#pragma unroll
  for (int nn = 0; nn < N; ++nn) {
    mask |= bits[nn] >= bound ? MaskT{1} << nn : MaskT{0};
  }
  int32_t const count = N <= 32 ? __popc(static_cast<uint32_t>(mask)) : __popcll(mask);
  int32_t inclusive = count;
#pragma unroll
  for (int offset = 1; offset < WarpSize; offset <<= 1) {
    int32_t const up = warp.shfl_up(inclusive, offset);
    inclusive += laneIdx >= offset ? up : 0;
  }
  int32_t const total = warp.shfl(inclusive, WarpSize - 1);
  if (total > PrefilterTopKMaxCandidates) {
    return -1;
  }

  // The packed key is the value bits computed above over the index complement (makeCmpVal).
  typename RedType::TypeCmp* dst = scratch + (inclusive - count);
#pragma unroll
  for (int nn = 0; nn < N; ++nn) {
    if ((mask >> nn) & 1) {
      *dst++ = (static_cast<typename RedType::TypeCmp>(bits[nn]) << RedType::moveBits) |
               (0xFFFF & (RedType::maxIdx - idx[nn]));
    }
  }
  warp.sync();
  return total;
}

/// Exact top-K over N elements per lane, computed on the prefilter candidates
/// (prefilterTopKCandidates) with reduceTopK's packed (value, index) keys, so the selected
/// experts, their order and the lower-index-wins tie-breaking are identical to reduceTopK over
/// all N * 32 elements. Returns false without writing `out` / `outIdx` when the prefilter does
/// not apply; the caller then runs reduceTopK. `scratch` is free again on return.
template <int K, typename Type, int N>
__forceinline__ __device__ bool reduceTopKPrefiltered(
    cg::thread_block_tile<WarpSize> const& warp, Type (&out)[K], int32_t (&outIdx)[K],
    Type (&value)[N], int32_t (&idx)[N], Type const minValue, int actualK,
    typename TopKRedType<Type>::TypeCmp* scratch) {
  static_assert(K > 0 && K <= WarpSize, "Top K must have 0 < K <= WarpSize");
  using RedType = TopKRedType<Type>;
  int32_t const laneIdx = static_cast<int32_t>(warp.thread_rank());
  int32_t const total = prefilterTopKCandidates(warp, value, idx, minValue, actualK, scratch);
  if (total < 0) {
    return false;
  }
  // The padding slots (minValue) and reduceTopK's minValue sentinels are never selected.
  if (total <= WarpSize) {
    Type candValue[1];
    int32_t candIdx[1];
    RedType::unpack(candValue[0], candIdx[0],
                    laneIdx < total ? scratch[laneIdx] : RedType::makeCmpVal(minValue, laneIdx));
    warp.sync();
    reduceTopK(warp, out, outIdx, candValue, candIdx, minValue, actualK);
  } else {
    Type candValue[2];
    int32_t candIdx[2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      int32_t const slot = cc * WarpSize + laneIdx;
      RedType::unpack(candValue[cc], candIdx[cc],
                      slot < total ? scratch[slot] : RedType::makeCmpVal(minValue, slot));
    }
    warp.sync();
    reduceTopK(warp, out, outIdx, candValue, candIdx, minValue, actualK);
  }
  return true;
}

/// Lane-owned counterpart of reduceTopKPrefiltered: lane k < actualK receives the k-th largest
/// element (the same element reduceTopKForLane gives it); the other lanes receive
/// (minValue, -1). More than PrefilterTopKSortMinCandidates and at most 32 candidates are sorted
/// across the warp; otherwise each candidate's rank is the number of candidates with a larger
/// packed key, and the candidate is moved to the lane of its rank. Returns false without writing
/// when the prefilter does not apply; the caller then runs reduceTopKForLane.
template <typename Type, int N>
__forceinline__ __device__ bool reduceTopKPrefilteredForLane(
    cg::thread_block_tile<WarpSize> const& warp, Type& out, int32_t& outIdx, Type (&value)[N],
    int32_t (&idx)[N], Type const minValue, int actualK,
    typename TopKRedType<Type>::TypeCmp* scratch) {
  using RedType = TopKRedType<Type>;
  using TypeCmp = typename RedType::TypeCmp;
  int32_t const laneIdx = static_cast<int32_t>(warp.thread_rank());
  int32_t const total = prefilterTopKCandidates(warp, value, idx, minValue, actualK, scratch);
  if (total < 0) {
    return false;
  }
  if (total > PrefilterTopKSortMinCandidates && total <= WarpSize) {
    // One candidate per lane: a descending bitonic sort of the packed keys leaves the k-th largest
    // in lane k. The 0 fillers sort last, below every candidate key.
    TypeCmp key = laneIdx < total ? scratch[laneIdx] : TypeCmp{0};
    warp.sync();
#pragma unroll
    for (int k = 2; k <= WarpSize; k <<= 1) {
#pragma unroll
      for (int j = k >> 1; j > 0; j >>= 1) {
        TypeCmp const other = warp.shfl_xor(key, j);
        bool const keepMax = ((laneIdx & j) == 0) == ((laneIdx & k) == 0);
        key = keepMax ? max(key, other) : min(key, other);
      }
    }
    if (laneIdx < actualK) {
      RedType::unpack(out, outIdx, key);
    } else {
      out = minValue;
      outIdx = -1;
    }
    return true;
  }
  static constexpr int SlotsPerLane = PrefilterTopKMaxCandidates / WarpSize;
  TypeCmp key[SlotsPerLane];
  int32_t rank[SlotsPerLane];
#pragma unroll
  for (int cc = 0; cc < SlotsPerLane; ++cc) {
    int32_t const slot = cc * WarpSize + laneIdx;
    key[cc] = slot < total ? scratch[slot] : TypeCmp{0};
    rank[cc] = 0;
  }
  // Keys are unique (they include the expert index), so the ranks are a permutation.
  for (int32_t jj = 0; jj < total; ++jj) {
    TypeCmp const other = scratch[jj];
#pragma unroll
    for (int cc = 0; cc < SlotsPerLane; ++cc) {
      rank[cc] += other > key[cc] ? 1 : 0;
    }
  }
  warp.sync();
#pragma unroll
  for (int cc = 0; cc < SlotsPerLane; ++cc) {
    if (cc * WarpSize + laneIdx < total && rank[cc] < actualK) {
      scratch[rank[cc]] = key[cc];
    }
  }
  warp.sync();
  if (laneIdx < actualK) {
    RedType::unpack(out, outIdx, scratch[laneIdx]);
  } else {
    out = minValue;
    outIdx = -1;
  }
  warp.sync();
  return true;
}

/// Capability envelope for the high-expert lane-owned routing specialization.
/// This predicate is shared by compile-time tier selection and runtime dispatch;
/// dispatch tables still decide which concrete tiers are instantiated.
static constexpr int HighExpertLaneOwnedTopKMinExperts = 512;
static constexpr int HighExpertLaneOwnedTopKMaxExperts = 1024;
static constexpr int HighExpertLaneOwnedTopKMinTopExperts = 9;
static constexpr int HighExpertLaneOwnedTopKMaxTopExperts = 16;

__host__ __device__ constexpr bool isInHighExpertLaneOwnedTopKRange(int numExperts,
                                                                    int numTopExperts) {
  return numExperts >= HighExpertLaneOwnedTopKMinExperts &&
         numExperts <= HighExpertLaneOwnedTopKMaxExperts &&
         numTopExperts >= HighExpertLaneOwnedTopKMinTopExperts &&
         numTopExperts <= HighExpertLaneOwnedTopKMaxTopExperts;
}

// Exact-K variant that returns only the result owned by this lane. The generic
// reduceTopK interface materializes K scores and K indices per thread even though
// routing kernels ultimately consume only element laneIdx. For high-K tiers that
// dynamic lane-indexed array is placed in local memory and can spill the sorted
// candidates as well. Keeping a single packed result per lane lets nvcc scalarize
// the output while preserving the same comparison and tie-breaking order.
template <int K, typename Type, int N>
__forceinline__ __device__ void reduceTopKForLane(cg::thread_block_tile<WarpSize> const& warp,
                                                  Type& out, int32_t& outIdx, Type (&value)[N],
                                                  int32_t (&idx)[N], Type const minValue,
                                                  int32_t laneIdx) {
  static_assert(K > 0, "Top K must have K > 0");
  static_assert(K <= WarpSize, "Top K must have K <= WarpSize");
  static_assert(N > 0, "Top K must have N > 0");
  static_assert(N <= 64, "Only support candidates number less than or equal to 64*32=2048");
  using RedType = TopKRedType<Type>;
  RedType topK[N];
#pragma unroll
  for (int nn = 0; nn < N; ++nn) {
    topK[nn] = RedType{value[nn], idx[nn]};
  }

  Sort<N, RedType>::run(topK);

  typename RedType::TypeCmp packedMax{};
  typename RedType::TypeCmp lanePacked{};
#pragma unroll
  for (int kk = 0; kk < K; ++kk) {
    bool update = kk > 0 && packedMax == topK[0].compVal;
#pragma unroll
    for (int nn = 0; nn < N; ++nn) {
      topK[nn] = update && nn == N - 1 ? RedType{minValue, idx[nn]}
                 : update              ? topK[nn + 1]
                                       : topK[nn];
    }
    packedMax = topK[0].reduce(warp);
    if (laneIdx == kk) {
      lanePacked = packedMax;
    }
  }

  if (laneIdx < K) {
    RedType::unpack(out, outIdx, lanePacked);
  } else {
    out = minValue;
    outIdx = -1;
  }
}
#undef TOPK_SWAP
}  // namespace topk
}  // namespace moe::dev::routing
