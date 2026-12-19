/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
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
#include <cutlass/arch/arch.h>
#include <flashinfer/exception.h>
#include <flashinfer/logging.h>

#include <cstdint>
#include <cstdlib>
#include <cub/cub.cuh>
#include <cute/arch/cluster_sm90.hpp>
#include <type_traits>

#include "RoutingDevKernel.h"
#include "RoutingKernel.h"
#include "RoutingKernelTopK.cuh"

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace moe::dev {

////////////////////////////////////////////////////////////////////////////////////////////////////
namespace routing {

namespace cg = cooperative_groups;

////////////////////////////////////////////////////////////////////////////////////////////////////

static constexpr int WarpSize = 32;
static constexpr int NumBlocksPerCluster = 8;
// Performance tuning knob.
static constexpr int NumEltsPerOffsetTilePerThread = 8;
// Default number of SMs to leave available for overlapping kernels when using cooperative launch.
static constexpr int kDefaultReservedSMsForOverlapping = 8;
static constexpr char kReservedSMsForOverlappingEnv[] =
    "FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS";

template <typename KernelParams>
__device__ __forceinline__ void writeNumNonExitingCtas(KernelParams const& params, int32_t value) {
  params.mPtrNumNonExitingCtas[0] = value;
  // Every caller reaches this write only after its routing kernel's
  // cudaGridDependencySynchronize() when PDL is enabled. This prevents routing call N+1 from
  // resetting counters while call N's dependent GEMMs may still claim work. Without PDL, stream
  // ordering provides the corresponding cross-call ordering.
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    int32_t* counters = params.mPtrLocalityCounters[side];
    if (counters != nullptr) {
      counters[0] = 0;
      counters[32] = 0;
    }
  }
}

// Parsed reserved-SM value and whether it came from the environment.
struct ReservedSMsForOverlappingConfig {
  // Number of SMs to reserve for overlapping kernels.
  long reservedSms;
  // True when reservedSms was read from FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS.
  bool isSet;
};

struct CoopLaunchSMCounts {
  int moeSms;
  int reservedSms;
};

// Return the reserved-SM configuration for TRT-LLM fused MoE overlap.
// The value is read from FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS once per
// process. When the variable is not set, the default reserved-SM count is used
// and isSet is false so error messages can identify the source of the value.
inline ReservedSMsForOverlappingConfig getReservedSMsForOverlappingConfig() {
  static ReservedSMsForOverlappingConfig const config = [] {
    char const* env = std::getenv(kReservedSMsForOverlappingEnv);
    if (env == nullptr) {
      return ReservedSMsForOverlappingConfig{kDefaultReservedSMsForOverlapping, false};
    }
    char* end = nullptr;
    long const value = std::strtol(env, &end, 10);
    FLASHINFER_CHECK(end != env && *end == '\0', kReservedSMsForOverlappingEnv,
                     " must be an integer, got ", env);
    return ReservedSMsForOverlappingConfig{value, true};
  }();
  return config;
}

// Return the cooperative-launch SM allocation after reserving SMs.
// Validate the effective reserved-SM count against the runtime SM count before
// subtraction so the number of SMs used by MoE is always positive.
inline CoopLaunchSMCounts getCoopLaunchSMCounts(int smCount) {
  ReservedSMsForOverlappingConfig const config = getReservedSMsForOverlappingConfig();
  char const* source = config.isSet ? kReservedSMsForOverlappingEnv : "default reserved SM count";
  FLASHINFER_CHECK(config.reservedSms >= 0 && config.reservedSms < smCount, source,
                   " must satisfy 0 <= value < SM count (", smCount, "), got ", config.reservedSms);
  int const reservedSms = static_cast<int>(config.reservedSms);
  return CoopLaunchSMCounts{smCount - reservedSms, reservedSms};
}

// The cooperative permutation kernel has one thread per expert. With many routes per thread, the
// wide variant runs CoopKernelWideNumThreads threads per CTA instead, so a CTA keeps more routes
// in flight to hide the packed-TopK load and shared-memory atomic latency; threads at or above
// the expert count only process routes. Below CoopKernelWideMinExpandedIdxPerThread routes per
// expert thread, the larger CTA's longer block-wide scan and barriers cost more than they save.
static constexpr int CoopKernelWideNumThreads = 1024;
static constexpr int CoopKernelWideMaxExpandedIdxPerThread = 16;
static constexpr int CoopKernelWideMinExpandedIdxPerThread = 4;

inline bool useWideCoopKernel(int32_t numBlocksCoop, uint32_t numThreadsCoop, int32_t numTokens,
                              int32_t topK) {
  int64_t const expandedIdxSize = int64_t{numTokens} * topK;
  return numThreadsCoop < CoopKernelWideNumThreads &&
         expandedIdxSize >
             int64_t{CoopKernelWideMinExpandedIdxPerThread} * numBlocksCoop * numThreadsCoop &&
         expandedIdxSize <= int64_t{CoopKernelWideMaxExpandedIdxPerThread} * numBlocksCoop *
                                CoopKernelWideNumThreads;
}

inline void logCoopLaunchSMCounts(CoopLaunchSMCounts const& counts) {
  static bool logged = false;
  if (!logged) {
    logged = true;
    FLASHINFER_LOG_INFO(
        "TRT-LLM fused MoE cooperative launch SM allocation: {} SMs used for MoE, {} SMs "
        "reserved for overlapping kernels (total SMs: {})",
        counts.moeSms, counts.reservedSms, counts.moeSms + counts.reservedSms);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

/// Dereference a type-erased pointer at the given index, reading the value in its native dtype.
/// Returns float since routing computations are done in float for numerical stability.
__forceinline__ __device__ float loadScalar(void const* ptr, int idx,
                                            batchedGemm::trtllm::gen::Dtype dtype) {
  namespace tg = batchedGemm::trtllm::gen;
  switch (dtype) {
    case tg::Dtype::Fp32:
      return static_cast<float const*>(ptr)[idx];
    case tg::Dtype::Bfloat16:
      return static_cast<float>(static_cast<__nv_bfloat16 const*>(ptr)[idx]);
    default:
      return 0.f;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

static __device__ inline float sigmoid_accurate(float x) { return 0.5f * tanhf(0.5f * x) + 0.5f; }

/// The 1 / (1 + exp(-x)) form of torch.sigmoid. Unlike sigmoid_accurate, it keeps its relative
/// precision for very negative x down to about -87: tanhf rounds to -1 near x = -18, so
/// sigmoid_accurate returns 0 there, while sigmoid(-20) is still 2.06e-9.
static __device__ inline float sigmoid_exp(float x) { return 1.0f / (1.0f + expf(-x)); }

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename T>
__host__ __device__ constexpr T mulLog2(T a, T bLog2) {
  return a << bLog2;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename T>
__host__ __device__ constexpr T divUpLog2(T a, T bLog2) {
  return ((a + (1 << bLog2) - 1) >> bLog2);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename T>
__host__ __device__ constexpr T divUpMulLog2(T a, T bLog2) {
  return mulLog2<T>(divUpLog2<T>(a, bLog2), bLog2);
}

////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
__host__ __device__ constexpr T mulTileN(T a, T tileN) {
  return a * tileN;
}

////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
__host__ __device__ constexpr T divUpTileN(T a, T tileN) {
  return (a + tileN - 1) / tileN;
}

////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
__host__ __device__ constexpr T divUpMulTileN(T a, T tileN) {
  return divUpTileN(a, tileN) * tileN;
}

// The thread writing a tile's MnLimit owns its unused routing-map entries.
// TMA gathers may read these rows even though the GEMM masks their outputs.
// Write -1 to suppress those loads, without touching live rows or allocation slack.
__device__ __forceinline__ void initRoutingTilePadding(int32_t* tokenIdx, int32_t begin,
                                                       int32_t end) {
  if (tokenIdx == nullptr) return;
  // Vectorize the bulk stores, including when a caller supplies an offset view.
  for (; begin < end && reinterpret_cast<uintptr_t>(tokenIdx + begin) % alignof(int4) != 0;
       ++begin) {
    tokenIdx[begin] = -1;
  }
  for (; end - begin >= 4; begin += 4) {
    *reinterpret_cast<int4*>(tokenIdx + begin) = make_int4(-1, -1, -1, -1);
  }
  for (; begin < end; ++begin) {
    tokenIdx[begin] = -1;
  }
}

// Optional padding for consumers that gather expanded token/top-k indices.
// Cluster blocks share the aligned stores through rank and stride.
template <typename Params>
__device__ __forceinline__ void initRoutingExpandedIdxPadding(Params const& params, int32_t begin,
                                                              int32_t end, int32_t rank = 0,
                                                              int32_t stride = 1) {
  if (!params.mFillExpandedIdxPadding) return;
  int32_t* indices = params.mPtrPermutedIdxToExpandedIdx;
  if (indices == nullptr) return;
  int32_t const value = params.mExpandedIdxPadding;
  // Keep vector stores aligned even when the caller supplies an offset view.
  int32_t const head = min(
      end,
      begin + static_cast<int32_t>(
                  (alignof(int4) - reinterpret_cast<uintptr_t>(indices + begin) % alignof(int4)) %
                  alignof(int4)) /
                  static_cast<int32_t>(sizeof(int32_t)));
  int32_t const tail = head + (end - head) / 4 * 4;
  if (rank == 0) {
    for (int32_t i = begin; i < head; ++i) indices[i] = value;
    for (int32_t i = tail; i < end; ++i) indices[i] = value;
  }
  for (int32_t i = head + rank * 4; i < tail; i += stride * 4) {
    *reinterpret_cast<int4*>(indices + i) = make_int4(value, value, value, value);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

__host__ __device__ constexpr int32_t getBits(int32_t value, int idx) {
  int mask = idx == 0 ? 0x000000FF : idx == 1 ? 0x0000FF00 : idx == 2 ? 0x00FF0000 : 0xFF000000;
  return (value & mask) >> (idx * 8);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool IsZero = false>
__host__ __device__ constexpr void setBits(int32_t& value, int32_t newBits, int idx) {
  if constexpr (!IsZero) {
    int mask = idx == 0 ? 0xFFFFFF00 : idx == 1 ? 0xFFFF00FF : idx == 2 ? 0xFF00FFFF : 0x00FFFFFF;
    value &= mask;
  }
  value |= (newBits << (idx * 8));
}

////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename DataType>
__device__ void initArr(int startIdx, int numElts, int stride, DataType* arr, DataType value) {
  if (arr != nullptr) {
    for (int i = startIdx; i < numElts; i += stride) {
      arr[i] = value;
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename DataType, int VecSize>
__device__ void calcSoftmax(cg::thread_block_tile<WarpSize> const& warp,
                            DataType (&scores)[VecSize]) {
  // Compute in float to support half/bfloat16 inputs safely.
  float maxScore = -INFINITY;
  float sumScore = 0.f;
  // Get the max score for each token
#pragma unroll
  for (int i = 0; i < VecSize; ++i) {
    float si = static_cast<float>(scores[i]);
    maxScore = si >= maxScore ? si : maxScore;
  }
  maxScore = cg::reduce(warp, maxScore, cg::greater<float>());

  // Get the summation of scores for each token
#pragma unroll
  for (int i = 0; i < VecSize; ++i) {
    float si = static_cast<float>(scores[i]);
    float e = expf(si - maxScore);
    scores[i] = static_cast<DataType>(e);
    sumScore += e;
  }
  sumScore = cg::reduce(warp, sumScore, cg::plus<float>());

  // Normalize the scores
#pragma unroll
  for (int i = 0; i < VecSize; ++i) {
    float si = static_cast<float>(scores[i]) / sumScore;
    scores[i] = static_cast<DataType>(si);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename DataType>
__device__ DataType calcSoftmax(cg::thread_block_tile<WarpSize> const& warp, DataType score,
                                int32_t laneIdx, int32_t NumTopExperts) {
  // Compute in float to support half/bfloat16 inputs safely.
  // cg::reduce with cg::greater<T> only supports float/double and integer types;
  // using __nv_bfloat16 or __half directly can generate unsupported redux.sync.max instructions.
  float maxScore = -INFINITY;
  if (laneIdx < NumTopExperts) {
    float si = static_cast<float>(score);
    maxScore = si >= maxScore ? si : maxScore;
  }
  maxScore = cg::reduce(warp, maxScore, cg::greater<float>());

  float sumScore = 0.f;
  float newScore = 0.f;
  // Get the summation of scores for each token
  if (laneIdx < NumTopExperts) {
    newScore = static_cast<float>(score) - maxScore;
    newScore = expf(newScore);
    sumScore += newScore;
  }
  sumScore = cg::reduce(warp, sumScore, cg::plus<float>());

  if (laneIdx < NumTopExperts) {
    score = static_cast<DataType>(newScore / sumScore);
  }

  return score;
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// The NumBlocks CTAs of one cluster share the expanded indexes and exchange their histograms
// through distributed shared memory. With NumBlocks == 1 a single CTA (no cluster) does all of it.
// The CUDA headers declare the cluster intrinsics only for SM90+, so the statements using them are
// compiled only there, also in branches that if constexpr discards. Below SM90 only the single-CTA
// permutation of precomputed top-k ids compiles.
template <typename KernelParams, typename BaseType, int NumThreads, int NumWarps,
          int MaxNumTopExperts, bool LoadExpertIdxFromGlobal = false,
          typename PrecomputedExpertId = int32_t, int NumBlocks = NumBlocksPerCluster>
__device__ void routingPermutation(KernelParams params,
                                   PackedScoreIdx<BaseType>* smemPackedScoreIdx,
                                   int32_t const warpIdx, uint32_t const clusterBlockRank,
                                   PrecomputedExpertId const* precomputedExpertIds = nullptr) {
  using OutputT = typename KernelParams::OutputT;
  using TypePacked = PackedScoreIdx<BaseType>;
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900))
  static_assert(NumBlocks == 1 && LoadExpertIdxFromGlobal,
                "Below SM90 only the single-CTA permutation of precomputed top-k ids compiles");
#endif

  // When MaxNumExperts > NumThreads, each thread handles multiple experts. Use ceiling division
  // so non-divisible expert tiers (notably E=896 with 256- or 512-thread cluster blocks) are
  // represented by a zero-padded tail in the block scan. Every shared-memory/global-memory access
  // below is guarded by expert < params.mNumExperts, so the padded items exist only in registers
  // and contribute zero to the scan.
  static constexpr int MaxNumExperts = KernelParams::MaxNumExperts;
  static constexpr int ExpertsPerThread =
      MaxNumExperts <= NumThreads ? 1 : (MaxNumExperts + NumThreads - 1) / NumThreads;
  static_assert(ExpertsPerThread * NumThreads >= MaxNumExperts,
                "Thread-local expert slots must cover MaxNumExperts");

  static constexpr int MaxNumTokensSingleCluster = NumBlocks * NumThreads;
  // Number of threads in the cluster.
  static constexpr int NumThreadsPerCluster = NumThreads * NumBlocks;
  // same as max num tokens
  static constexpr int MaxExpandedIdxPerThread =
      (MaxNumTokensSingleCluster * MaxNumTopExperts + NumThreadsPerCluster - 1) /
      NumThreadsPerCluster;

  // Needed for the exclusive sum of token offsets.
  // Note: the scan might include more bins than needed, with bin counts of 0 to pad
  using Scan = cub::BlockScan<int32_t, NumThreads, cub::BLOCK_SCAN_WARP_SCANS>;
  __shared__ typename Scan::TempStorage tempStorage;

  uint32_t const clusterThreadIdx = NumThreads * clusterBlockRank + threadIdx.x;
  // Every caller waits on the primary grid before calling; the device token count is read once
  // here, after that wait.
  int32_t const numActiveTokens = routingActiveTokenCount(params);
  auto expandedIdxSize = numActiveTokens * params.mTopK;

  // number of experts may exceed number of threads — size by MaxNumExperts
  __shared__ int32_t __align__(128) smemExpertCount[MaxNumExperts];
  __shared__ int32_t __align__(128) smemExpertOffset[MaxNumExperts];

  // pre-fill the counts with 0 — each thread handles ExpertsPerThread experts
#pragma unroll
  for (int e = 0; e < ExpertsPerThread; e++) {
    int expert = threadIdx.x * ExpertsPerThread + e;
    if (expert < params.mNumExperts) {
      smemExpertCount[expert] = 0;
    }
  }
  __syncthreads();

  // each thread keeps some number of "expanded indexes" assigned to it
  // note that expanded indexes simply represent tokens here.
  // for each of these, we keep the associated expert and offset within expert in registers
  int32_t expertIndexes[MaxExpandedIdxPerThread];
  int32_t expertOffsets[MaxExpandedIdxPerThread];
  auto localExpertExtent = params.mNumLocalExperts << params.mLocalExpertsStrideLog2;

  // Define a lambda to avoid code duplication in both branches.
  auto loopBody = [&](int ii, int expandedIdx) {
    TypePacked scoreIdx;
    if constexpr (LoadExpertIdxFromGlobal) {
      if (precomputedExpertIds != nullptr) {
        scoreIdx = TypePacked{static_cast<BaseType>(params.mPtrTopKWeights[expandedIdx]),
                              static_cast<int16_t>(precomputedExpertIds[expandedIdx])};
      } else if (params.mPtrTopKIds != nullptr) {
        scoreIdx = TypePacked{static_cast<BaseType>(params.mPtrTopKWeights[expandedIdx]),
                              static_cast<int16_t>(params.mPtrTopKIds[expandedIdx])};
      } else {
        scoreIdx = TypePacked{static_cast<BaseType>(params.mPtrTopKPacked[expandedIdx].score),
                              static_cast<int16_t>(params.mPtrTopKPacked[expandedIdx].idx)};
      }
    } else {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
      TypePacked const* remoteSmem = cg::cluster_group::map_shared_rank(
          smemPackedScoreIdx, expandedIdx / (NumWarps * params.mTopK));
      scoreIdx = remoteSmem[expandedIdx % (NumWarps * params.mTopK)];
#endif
    }

    expertIndexes[ii] = scoreIdx.idx;
    // check whether this expert is local to our GPU at all and ignore if not
    auto localExpertIdx = scoreIdx.idx - params.mLocalExpertsStartIdx;
    auto isLocalExpert = localExpertIdx >= 0 && localExpertIdx < localExpertExtent &&
                         (localExpertIdx & ((1 << params.mLocalExpertsStrideLog2) - 1)) == 0;
    expertOffsets[ii] = isLocalExpert ? atomicAdd(smemExpertCount + scoreIdx.idx, 1) : 0;
    if (params.mPtrTopKWeights != nullptr && params.mPtrTopKIds == nullptr &&
        precomputedExpertIds == nullptr) {
      params.mPtrTopKWeights[expandedIdx] = OutputT{scoreIdx.score};
    }
  };

  int constexpr IterStride = 4;
#pragma unroll
  for (int32_t ii0 = 0; ii0 < MaxExpandedIdxPerThread; ii0 += IterStride) {
    // Whether it's safe to do multiple iterations without bound checks.
    bool const takeFastPath = (ii0 + IterStride) * NumThreadsPerCluster <= expandedIdxSize;
    if (takeFastPath) {
#pragma unroll
      for (int32_t jj = 0; jj < IterStride; jj++) {
        int const ii = ii0 + jj;
        auto expandedIdx = static_cast<int32_t>(clusterThreadIdx) + ii * NumThreadsPerCluster;
        loopBody(ii, expandedIdx);
      }
    } else {
      bool doBreak = false;
#pragma unroll
      for (int32_t jj = 0; jj < IterStride; jj++) {
        int const ii = ii0 + jj;
        auto expandedIdx = static_cast<int32_t>(clusterThreadIdx) + ii * NumThreadsPerCluster;
        if (expandedIdx >= expandedIdxSize) {
          doBreak = true;
          break;
        }
        loopBody(ii, expandedIdx);
      }
      if (doBreak) {
        break;
      }
    }
  }
  // Make local histogram (token counts per expert) available to all threads in the cluster.
  if constexpr (NumBlocks > 1) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
#endif
  } else {
    __syncthreads();
  }

  //
  // Each thread now represents ExpertsPerThread experts
  //

  // Total number of tokens for each expert this thread handles.
  int32_t count[ExpertsPerThread];
  // Per-expert offset for this block.
  int32_t blockExpertOffset[ExpertsPerThread];

#pragma unroll
  for (int e = 0; e < ExpertsPerThread; e++) {
    int expert = threadIdx.x * ExpertsPerThread + e;
    count[e] = 0;
    blockExpertOffset[e] = 0;

    if (expert < params.mNumExperts) {
      if constexpr (NumBlocks == 1) {
        count[e] = smemExpertCount[expert];
      } else {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
        // Get the histogram bin from each rank for this expert.
        int32_t expertCounts[NumBlocks];
#pragma unroll
        for (int rank = 0; rank < NumBlocks; rank++) {
          int32_t const* remoteSmem = cg::cluster_group::map_shared_rank(smemExpertCount, rank);
          expertCounts[rank] = rank * NumWarps < numActiveTokens ? remoteSmem[expert] : 0;
        }

        // Compute an exclusive prefix sum of the block-local count.
#pragma unroll
        for (int rank = 0; rank < NumBlocks; rank++) {
          if (rank == clusterBlockRank) {
            blockExpertOffset[e] = count[e];
          }
          count[e] += expertCounts[rank];
        }
#endif
      }
    }
  }

  // Arrive: we do not access distributed shared memory after this point.
  if constexpr (NumBlocks > 1) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    __cluster_barrier_arrive();
#endif
  }

  // Compute the runtime config for projections
  // Whether or not an expert is local is taken into account when smemExpertCount is computed
  // so we do not need to take it into account here.
  int32_t numCta[ExpertsPerThread];
#pragma unroll
  for (int e = 0; e < ExpertsPerThread; e++) {
    if (params.mIsPow2) {
      numCta[e] = divUpLog2<int32_t>(count[e], params.mPaddingLog2);
    } else {
      numCta[e] = divUpTileN<int32_t>(count[e], params.mTileTokensDim);
    }
  }

  int32_t ctaOffset[ExpertsPerThread];
  int32_t numNonExitingCtas;
  Scan(tempStorage).ExclusiveSum(numCta, ctaOffset, numNonExitingCtas);

#pragma unroll
  for (int e = 0; e < ExpertsPerThread; e++) {
    int expert = threadIdx.x * ExpertsPerThread + e;
    if (expert < params.mNumExperts) {
      // DA's fused multi-tile preamble reuses this routing pass as the authoritative per-expert
      // count producer. Publish once per cluster because every cluster block sees the same count.
      if (clusterBlockRank == 0 && params.mPtrNumTokensPerExpert != nullptr) {
        params.mPtrNumTokensPerExpert[expert] = count[e];
      }
      // Strided loop to share this work between blocks.
      for (int32_t cta = clusterBlockRank; cta < numCta[e]; cta += NumBlocks) {
        const int32_t localExpertIdx =
            (expert - params.mLocalExpertsStartIdx) >> params.mLocalExpertsStrideLog2;
        params.mPtrCtaIdxXyToBatchIdx[ctaOffset[e] + cta] = localExpertIdx;
        // Write CTA-level MnLimits using ctaTile = cgaTile / clusterSize
        int32_t mnLimit1;
        int32_t mnLimit2;
        if (params.mIsPow2) {
          mnLimit1 = mulLog2<int32_t>(ctaOffset[e] + cta + 1, params.mPaddingLog2);
          mnLimit2 = mulLog2<int32_t>(ctaOffset[e], params.mPaddingLog2) + count[e];
        } else {
          mnLimit1 = mulTileN<int32_t>(ctaOffset[e] + cta + 1, params.mTileTokensDim);
          mnLimit2 = mulTileN<int32_t>(ctaOffset[e], params.mTileTokensDim) + count[e];
        }
        params.mPtrCtaIdxXyToMnLimit[ctaOffset[e] + cta] = min(mnLimit1, mnLimit2);
        initRoutingTilePadding(params.mPtrPermutedIdxToTokenIdx, min(mnLimit1, mnLimit2), mnLimit1);
      }

      // get the padded offset associated with this expert (token-space, CGA granularity)
      int32_t offset;
      if (params.mIsPow2) {
        offset = mulLog2<int32_t>(ctaOffset[e], params.mPaddingLog2);
      } else {
        offset = mulTileN<int32_t>(ctaOffset[e], params.mTileTokensDim);
      }

      // Share expanded-map padding across cluster blocks; a small batch may have
      // only one tile per expert, leaving all other blocks idle in the CTA loop.
      initRoutingExpandedIdxPadding(params, offset + count[e],
                                    offset + numCta[e] * params.mTileTokensDim, clusterBlockRank,
                                    NumBlocks);

      // write expert offsets to shared
      smemExpertOffset[expert] = offset + blockExpertOffset[e];
    }
  }

  // write out padded count
  if (clusterBlockRank == 0 && warpIdx == NumWarps - 1 && cute::elect_one_sync()) {
    int32_t permutedIdxSize;
    if (params.mIsPow2) {
      permutedIdxSize = mulLog2<int32_t>(numNonExitingCtas, params.mPaddingLog2);
    } else {
      permutedIdxSize = mulTileN<int32_t>(numNonExitingCtas, params.mTileTokensDim);
    }
    params.mPtrPermutedIdxSize[0] = permutedIdxSize;
    writeNumNonExitingCtas(params, numNonExitingCtas);
  }

  // make expert offsets available to all threads
  __syncthreads();

  // Wait: we cannot exit while other blocks may be accessing the current block's shared memory.
  // Note: I observed a perf benefit to doing this before the final loop so the compiler can
  // implement break with EXIT.
  if constexpr (NumBlocks > 1) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    __cluster_barrier_wait();
#endif
  }

  // each thread has the same "expanded indexes" assigned to it as above
  // at this point, we know the final offsets of experts and the offsets within
  // experts, which allows writing the final index values

#pragma unroll
  for (int32_t ii = 0; ii < MaxExpandedIdxPerThread; ++ii) {
    auto expandedIdx = static_cast<int32_t>(clusterThreadIdx) + ii * NumThreadsPerCluster;
    if (expandedIdx >= expandedIdxSize) {
      break;
    }
    auto expertIdx = expertIndexes[ii];
    // check whether this expert is local to our GPU at all
    auto localExpertIdx = static_cast<int32_t>(expertIdx) - params.mLocalExpertsStartIdx;
    auto isLocalExpert = localExpertIdx >= 0 && localExpertIdx < localExpertExtent &&
                         (localExpertIdx & ((1 << params.mLocalExpertsStrideLog2) - 1)) == 0;
    auto tokenIdx = expandedIdx / params.mTopK;
    auto permutedIdx =
        isLocalExpert ? int32_t{smemExpertOffset[expertIdx]} + expertOffsets[ii] : int32_t{-1};
    if (params.mPtrExpandedIdxToPermutedIdx != nullptr) {
      params.mPtrExpandedIdxToPermutedIdx[expandedIdx] = permutedIdx;
    }
    if (params.mPtrPermutedIdxToExpandedIdx != nullptr && isLocalExpert) {
      params.mPtrPermutedIdxToExpandedIdx[permutedIdx] = expandedIdx;
    }
    if (params.mPtrPermutedIdxToTokenIdx != nullptr && isLocalExpert) {
      params.mPtrPermutedIdxToTokenIdx[permutedIdx] = tokenIdx;
    }
  }

  // Trigger the secondary kernel AFTER all global memory writes are complete.
  // The downstream kernels (permute, FC1 GEMM) depend on mPtrCtaIdxXyToBatchIdx,
  // mPtrCtaIdxXyToMnLimit, mPtrNumNonExitingCtas, mPtrPermutedIdxSize, AND
  // mPtrExpandedIdxToPermutedIdx / mPtrPermutedIdxToTokenIdx.
  // Triggering before the permutation writes causes the consumer to read stale data → NaN.
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if (params.mUsePdl) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Two-step approach (if number of tokens exceed limits of what cluster / cooperative launch
// variants can handle): in order to minimize the amount of data to exchange through global memory,
// we will compute the local histograms in smem twice: the first kernel will get us the total number
// of tokens per expert. The second kernel will use the smem and L2 atomics to get corresponding
// element and tile offsets.
//
// Note: the histogram calculation could also be fused with routingMainKernel, but this might be
// inefficient if we have one CTA per token doing a single global atomic.
template <typename KernelParams>
__global__ void __launch_bounds__(KernelParams::MaxNumExperts <= 1024 ? KernelParams::MaxNumExperts
                                                                      : 1024)
    routingIndicesHistogramKernel(KernelParams params) {
  using OutputT = typename KernelParams::OutputT;
  static constexpr int MaxNumExperts = KernelParams::MaxNumExperts;
  // Cap actual thread count at 1024 when MaxNumExperts > 1024.
  static constexpr int NumThreadsBlock = MaxNumExperts <= 1024 ? MaxNumExperts : 1024;
  static constexpr int ExpertsPerThread = MaxNumExperts / NumThreadsBlock;
  static_assert(MaxNumExperts % NumThreadsBlock == 0,
                "MaxNumExperts must be a multiple of NumThreadsBlock");

  // number of experts is bounded by MaxNumExperts (may exceed thread count)
  __shared__ int32_t __align__(128) smemExpertCount[MaxNumExperts];

  // For unrolling.
  uint32_t constexpr NumEltsPerThread = 8;

  // Pre-fill the counts with 0 — each thread handles ExpertsPerThread experts
#pragma unroll
  for (int e = 0; e < ExpertsPerThread; e++) {
    int expert = threadIdx.x * ExpertsPerThread + e;
    if (expert < params.mNumExperts) {
      smemExpertCount[expert] = 0;
    }
  }
  __syncthreads();

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  // Wait on primary grid and trigger secondary kernel.
  if (params.mUsePdl) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif  // if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))

  uint32_t const expandedIdxSize = routingActiveTokenCount(params) * params.mTopK;
  uint32_t const localExpertExtent = params.mNumLocalExperts << params.mLocalExpertsStrideLog2;

  // Use NumThreadsBlock (actual thread count) for grid-stride addressing
  uint32_t const gridBlockOffset = blockIdx.x * NumThreadsBlock;
  uint32_t const gridStride = gridDim.x * NumThreadsBlock;

  // Define a lambda to avoid code duplication in branches.
  auto loopBody = [&](int expandedIdx) {
    PackedScoreIdx<OutputT> scoreIdx;
    int idx;
    if (params.mPtrTopKIds != nullptr) {
      idx = params.mPtrTopKIds[expandedIdx];
    } else {
      // If params.mPtrTopKIds != nullptr, we don't need to store the weights
      if (params.mPtrTopKWeights != nullptr) {
        scoreIdx = params.mPtrTopKPacked[expandedIdx];
        idx = scoreIdx.idx;
        params.mPtrTopKWeights[expandedIdx] = static_cast<OutputT>(scoreIdx.score);
      }
    }
    // check whether this expert is local to our GPU at all and ignore if not
    auto localExpertIdx = idx - params.mLocalExpertsStartIdx;
    auto isLocalExpert = localExpertIdx >= 0 && localExpertIdx < localExpertExtent &&
                         (localExpertIdx & ((1 << params.mLocalExpertsStrideLog2) - 1)) == 0;
    if (isLocalExpert) {
      atomicAdd(&smemExpertCount[idx], 1);
    }
  };

  // Grid-stride loop using NumThreadsBlock as block width.
  for (uint32_t expandedIdx0 = gridBlockOffset * NumEltsPerThread; expandedIdx0 < expandedIdxSize;
       expandedIdx0 += gridStride * NumEltsPerThread) {
    // Fast path if bound checks aren't necessary
    if (expandedIdx0 + NumEltsPerThread * NumThreadsBlock <= expandedIdxSize) {
#pragma unroll
      for (uint32_t ii = 0; ii < NumEltsPerThread; ii++) {
        uint32_t expandedIdx = expandedIdx0 + ii * NumThreadsBlock + threadIdx.x;
        loopBody(expandedIdx);
      }
    } else {
      for (uint32_t expandedIdx = expandedIdx0 + threadIdx.x; expandedIdx < expandedIdxSize;
           expandedIdx += NumThreadsBlock) {
        loopBody(expandedIdx);
      }
    }
  }
  __syncthreads();

  //
  // Each thread now represents ExpertsPerThread experts
  //

  // Reduce histograms with atomics.
#pragma unroll
  for (int e = 0; e < ExpertsPerThread; e++) {
    int expert = threadIdx.x * ExpertsPerThread + e;
    if (expert < params.mNumExperts) {
      int32_t const localExpertCount = smemExpertCount[expert];
      atomicAdd(&params.mPtrExpertCounts[expert], localExpertCount);
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename KernelParams>
__global__ void __launch_bounds__(KernelParams::MaxNumExperts <= 1024 ? KernelParams::MaxNumExperts
                                                                      : 1024)
    routingIndicesOffsetsKernel(KernelParams params) {
  using OutputT = typename KernelParams::OutputT;
  static constexpr int MaxNumExperts = KernelParams::MaxNumExperts;
  // Cap actual thread count at 1024 when MaxNumExperts > 1024.
  static constexpr int NumThreadsBlock = MaxNumExperts <= 1024 ? MaxNumExperts : 1024;
  static constexpr int ExpertsPerThread = MaxNumExperts / NumThreadsBlock;
  static_assert(MaxNumExperts % NumThreadsBlock == 0,
                "MaxNumExperts must be a multiple of NumThreadsBlock");

  // number of experts — shared memory sized by MaxNumExperts (may exceed thread count)
  __shared__ int32_t __align__(128) smemExpertOffset[MaxNumExperts];
  __shared__ int32_t __align__(128) smemExpertCount[MaxNumExperts];
  __shared__ int32_t __align__(128) smemExpertTileOffset[MaxNumExperts];
  // BlockScan uses actual thread count; array overload handles ExpertsPerThread items per thread
  using Scan = cub::BlockScan<int32_t, NumThreadsBlock, cub::BLOCK_SCAN_WARP_SCANS>;
  __shared__ typename Scan::TempStorage tempStorage;
  static constexpr int MaxExpandedIdxPerThread = NumEltsPerOffsetTilePerThread;
  // Tile size uses actual thread count
  static constexpr int MaxExpandedIdxPerBlock = NumThreadsBlock * MaxExpandedIdxPerThread;

  int32_t const warpIdx = __shfl_sync(0xffffffff, threadIdx.x / WarpSize, 0);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  // Wait on primary grid.
  if (params.mUsePdl) {
    cudaGridDependencySynchronize();
  }
#endif  // if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))

  // The device token count is an input like the histogram: read once, after the wait.
  uint32_t const expandedIdxSize = routingActiveTokenCount(params) * params.mTopK;
  uint32_t const numTiles =
      (expandedIdxSize + MaxExpandedIdxPerBlock - 1) / (MaxExpandedIdxPerBlock);

  // The expert offsets are common to all tiles of all blocks.
  // Load the histogram, scan it and write offsets to shared memory.

  //
  // Each thread represents ExpertsPerThread experts.
  //

  // Get total count for each expert this thread handles.
  int32_t count[ExpertsPerThread];
#pragma unroll
  for (int e = 0; e < ExpertsPerThread; e++) {
    int expert = threadIdx.x * ExpertsPerThread + e;
    count[e] = (expert < params.mNumExperts) ? params.mPtrExpertCounts[expert] : 0;
  }

  // Compute the runtime config for projections
  // Whether or not an expert is local is taken into account when the histogram is computed
  // so we do not need to take it into account here.
  int32_t numCta[ExpertsPerThread];
#pragma unroll
  for (int e = 0; e < ExpertsPerThread; e++) {
    if (params.mIsPow2) {
      numCta[e] = divUpLog2<int32_t>(count[e], params.mPaddingLog2);
    } else {
      numCta[e] = divUpTileN<int32_t>(count[e], params.mTileTokensDim);
    }
  }
  int32_t ctaOffset[ExpertsPerThread];
  int32_t numNonExitingCtas;
  Scan(tempStorage).ExclusiveSum(numCta, ctaOffset, numNonExitingCtas);

#pragma unroll
  for (int e = 0; e < ExpertsPerThread; e++) {
    int expert = threadIdx.x * ExpertsPerThread + e;
    if (expert < params.mNumExperts) {
      // Get the padded offset associated with this expert (token-space, CGA granularity)
      int32_t offset;
      if (params.mIsPow2) {
        offset = mulLog2<int32_t>(ctaOffset[e], params.mPaddingLog2);
      } else {
        offset = mulTileN<int32_t>(ctaOffset[e], params.mTileTokensDim);
      }

      // Write expert offsets to shared
      smemExpertOffset[expert] = offset;
    }
  }

  // Sync to make expert offsets available to all threads.
  __syncthreads();

  // The first block writes out padded count (use last warp of actual thread count)
  if (blockIdx.x == 0 && warpIdx == NumThreadsBlock / WarpSize - 1 && cute::elect_one_sync()) {
    int32_t permutedIdxSize;
    if (params.mIsPow2) {
      permutedIdxSize = mulLog2<int32_t>(numNonExitingCtas, params.mPaddingLog2);
    } else {
      permutedIdxSize = mulTileN<int32_t>(numNonExitingCtas, params.mTileTokensDim);
    }
    params.mPtrPermutedIdxSize[0] = permutedIdxSize;
    writeNumNonExitingCtas(params, numNonExitingCtas);
  }

#pragma unroll
  for (int e = 0; e < ExpertsPerThread; e++) {
    int expert = threadIdx.x * ExpertsPerThread + e;
    if (expert < params.mNumExperts) {
      // Strided loop to share this work between blocks.
      for (int32_t cta = blockIdx.x; cta < numCta[e]; cta += gridDim.x) {
        const int32_t localExpertIdx =
            (expert - params.mLocalExpertsStartIdx) >> params.mLocalExpertsStrideLog2;
        params.mPtrCtaIdxXyToBatchIdx[ctaOffset[e] + cta] = localExpertIdx;
        // Write CTA-level MnLimits using ctaTile = cgaTile / clusterSize
        int32_t mnLimit1;
        int32_t mnLimit2;
        if (params.mIsPow2) {
          mnLimit1 = mulLog2<int32_t>(ctaOffset[e] + cta + 1, params.mPaddingLog2);
          mnLimit2 = mulLog2<int32_t>(ctaOffset[e], params.mPaddingLog2) + count[e];
        } else {
          mnLimit1 = mulTileN<int32_t>(ctaOffset[e] + cta + 1, params.mTileTokensDim);
          mnLimit2 = mulTileN<int32_t>(ctaOffset[e], params.mTileTokensDim) + count[e];
        }
        params.mPtrCtaIdxXyToMnLimit[ctaOffset[e] + cta] = min(mnLimit1, mnLimit2);
        initRoutingTilePadding(params.mPtrPermutedIdxToTokenIdx, min(mnLimit1, mnLimit2), mnLimit1);
        initRoutingExpandedIdxPadding(params, min(mnLimit1, mnLimit2), mnLimit1);
      }
    }
  }

  //
  // Now loop on indices and compute offsets.
  //

  // Grid-stride loop on 1D "tiles" of input indices.
  for (uint32_t tileIdx = blockIdx.x; tileIdx < numTiles; tileIdx += gridDim.x) {
    if (tileIdx > 0) {
      // Sync for safe reuse of smem buffers.
      __syncthreads();
    }

    // Pre-fill the counts with 0 — each thread handles ExpertsPerThread experts
#pragma unroll
    for (int e = 0; e < ExpertsPerThread; e++) {
      int expert = threadIdx.x * ExpertsPerThread + e;
      if (expert < params.mNumExperts) {
        smemExpertCount[expert] = 0;
      }
    }
    __syncthreads();

    // each thread keeps has some number of "expanded indexes" assigned to it
    // for each of these, we keep the associated expert and offset within expert in registers
    int32_t expertIndexes[MaxExpandedIdxPerThread];
    int32_t expertOffsets[MaxExpandedIdxPerThread];
    auto localExpertExtent = params.mNumLocalExperts << params.mLocalExpertsStrideLog2;

    // Define a lambda to avoid code duplication in branches.
    auto loopBody = [&](int ii, int expandedIdx) {
      expertIndexes[ii] = params.mPtrTopKIds ? params.mPtrTopKIds[expandedIdx]
                                             : params.mPtrTopKPacked[expandedIdx].idx;
      // check whether this expert is local to our GPU at all and ignore if not
      auto localExpertIdx = expertIndexes[ii] - params.mLocalExpertsStartIdx;
      auto isLocalExpert = localExpertIdx >= 0 && localExpertIdx < localExpertExtent &&
                           (localExpertIdx & ((1 << params.mLocalExpertsStrideLog2) - 1)) == 0;
      expertOffsets[ii] = isLocalExpert ? atomicAdd(smemExpertCount + expertIndexes[ii], 1) : 0;
    };

    // For all tiles but the last, all indices are in bounds.
    if (tileIdx < numTiles - 1) {
#pragma unroll
      for (int32_t ii = 0; ii < MaxExpandedIdxPerThread; ii += 1) {
        auto expandedIdx = tileIdx * MaxExpandedIdxPerBlock + ii * NumThreadsBlock + threadIdx.x;
        loopBody(ii, expandedIdx);
      }
    } else {
      // For the last tile, we need to exit the loop when out of bounds.
      int constexpr IterStride = 4;
      static_assert(MaxExpandedIdxPerThread % IterStride == 0);

#pragma unroll
      for (int32_t ii0 = 0; ii0 < MaxExpandedIdxPerThread; ii0 += IterStride) {
        bool const takeFastPath =
            tileIdx * MaxExpandedIdxPerBlock + (ii0 + IterStride) * NumThreadsBlock <=
            expandedIdxSize;
        if (takeFastPath) {
#pragma unroll
          for (int32_t jj = 0; jj < IterStride; jj++) {
            int const ii = ii0 + jj;
            auto expandedIdx =
                tileIdx * MaxExpandedIdxPerBlock + ii * NumThreadsBlock + threadIdx.x;
            loopBody(ii, expandedIdx);
          }
        } else {
          bool doBreak = false;
#pragma unroll
          for (int32_t jj = 0; jj < IterStride; jj++) {
            int const ii = ii0 + jj;
            auto expandedIdx =
                tileIdx * MaxExpandedIdxPerBlock + ii * NumThreadsBlock + threadIdx.x;
            if (expandedIdx >= expandedIdxSize) {
              doBreak = true;
              break;
            }
            loopBody(ii, expandedIdx);
          }
          if (doBreak) {
            break;
          }
        }
      }
    }

    // Make local histogram (token counts per expert) available to all threads in the block.
    __syncthreads();

    //
    // Each thread now represents ExpertsPerThread experts
    //

#pragma unroll
    for (int e = 0; e < ExpertsPerThread; e++) {
      int expert = threadIdx.x * ExpertsPerThread + e;
      if (expert < params.mNumExperts) {
        // Add the local bin count to the common bin count and get a per-CTA offset.
        int32_t const localExpertCount = smemExpertCount[expert];
        int32_t const tileExpertOffset =
            atomicAdd(&params.mPtrExpertCounts[params.mNumExperts + expert], localExpertCount);

        // Make per-expert tile offsets available to all threads in the block.
        smemExpertTileOffset[expert] = tileExpertOffset + smemExpertOffset[expert];
      }
    }
    __syncthreads();

    // Add tile offset and element offset and write to global memory.
    auto storeLoopBody = [&](int ii, int expandedIdx) {
      int32_t expertIdx = expertIndexes[ii];
      // check whether this expert is local to our GPU at all
      auto localExpertIdx = static_cast<int32_t>(expertIdx) - params.mLocalExpertsStartIdx;
      auto isLocalExpert = localExpertIdx >= 0 && localExpertIdx < localExpertExtent &&
                           (localExpertIdx & ((1 << params.mLocalExpertsStrideLog2) - 1)) == 0;
      auto tokenIdx = expandedIdx / params.mTopK;
      auto permutedIdx =
          isLocalExpert ? (expertOffsets[ii] + smemExpertTileOffset[expertIdx]) : int32_t{-1};
      if (params.mPtrExpandedIdxToPermutedIdx != nullptr) {
        params.mPtrExpandedIdxToPermutedIdx[expandedIdx] = permutedIdx;
      }
      if (params.mPtrPermutedIdxToExpandedIdx != nullptr && isLocalExpert) {
        params.mPtrPermutedIdxToExpandedIdx[permutedIdx] = expandedIdx;
      }
      if (params.mPtrPermutedIdxToTokenIdx != nullptr && isLocalExpert) {
        params.mPtrPermutedIdxToTokenIdx[permutedIdx] = tokenIdx;
      }
    };
    // Bound checks only in last tile.
    if (tileIdx < numTiles - 1) {
#pragma unroll
      for (int32_t ii = 0; ii < MaxExpandedIdxPerThread; ii += 1) {
        auto expandedIdx = tileIdx * MaxExpandedIdxPerBlock + ii * NumThreadsBlock + threadIdx.x;
        storeLoopBody(ii, expandedIdx);
      }
    } else {
#pragma unroll
      for (int32_t ii = 0; ii < MaxExpandedIdxPerThread; ii += 1) {
        auto expandedIdx = tileIdx * MaxExpandedIdxPerBlock + ii * NumThreadsBlock + threadIdx.x;
        if (expandedIdx >= expandedIdxSize) {
          break;
        }
        storeLoopBody(ii, expandedIdx);
      }
    }
  }

  // Trigger the secondary kernel after writing the permutation indices.
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if (params.mUsePdl) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename KernelParams>
__global__ void __launch_bounds__(KernelParams::MaxNumExperts <= 1024 ? KernelParams::MaxNumExperts
                                                                      : 1024)
    routingInitExpertCounts(KernelParams params) {
  // Cap actual thread count at 1024 when MaxNumExperts > 1024.
  static constexpr int NumThreadsBlock =
      KernelParams::MaxNumExperts <= 1024 ? KernelParams::MaxNumExperts : 1024;

  // initialize the mPtrExpertCounts
  int32_t expertCountsNum = 2 * params.mNumExperts;
  int32_t globalThreadIdx = blockIdx.x * NumThreadsBlock + threadIdx.x;
  int32_t globalThreadStride = gridDim.x * NumThreadsBlock;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  // Wait on primary grid.
  if (params.mUsePdl) {
    cudaGridDependencySynchronize();
  }
#endif  // if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))

  initArr(globalThreadIdx, expertCountsNum, globalThreadStride, params.mPtrExpertCounts, 0);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  // Trigger secondary kernel.
  if (params.mUsePdl) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif  // if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Cooperative launch kernel: fuses histogram + offsets computation for medium token counts.
// This kernel is shared by routingCustom, routingDeepSeek, and can be used by other routing
// methods. It uses cooperative groups to synchronize across multiple CTAs and compute expert
// counts, offsets, and permutation indices in a single kernel launch.
//
// Requirements:
//   - MaxNumExperts <= 1024 (enforced by static_assert)
//   - SM90+ architecture (cooperative groups)
//   - mPtrPermutedIdxSize must be non-null (needed for permutation)
//
// The kernel handles both mPtrTopKIds and mPtrTopKPacked input formats.
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
// NumThreads is MaxNumExperts (routingIndicesCoopKernel) or CoopKernelWideNumThreads
// (routingIndicesCoopKernelWide); GenericExpandedIdxPerThread is the per-thread route capacity.
template <typename KernelParams, int NumThreads, int GenericExpandedIdxPerThread>
__device__ __forceinline__ void routingIndicesCoopKernelImpl(KernelParams const& params) {
  // number of experts is bounded by number of threads (coop kernel requires MaxNumExperts <= 1024)
  using OutputT = typename KernelParams::OutputT;
  static constexpr int MaxNumExperts = KernelParams::MaxNumExperts;
  static_assert(MaxNumExperts <= NumThreads && NumThreads <= 1024,
                "Coop kernel requires MaxNumExperts <= NumThreads <= 1024");
  // Threads at or above MaxNumExperts (wide variant only) process routes but own no expert.
  bool const ownsExpert = NumThreads == MaxNumExperts || threadIdx.x < MaxNumExperts;

  __shared__ int32_t __align__(128) smemExpertCount[MaxNumExperts];
  __shared__ int32_t __align__(128) smemExpertOffset[MaxNumExperts];
  // needed for the exclusive sum of token offsets
  using Scan = cub::BlockScan<int32_t, NumThreads, cub::BLOCK_SCAN_WARP_SCANS>;
  __shared__ typename Scan::TempStorage tempStorage;
  // Lane-owned high-expert/high-topK tiers use this kernel only while four
  // expanded indices per thread cover the runtime batch. Keeping the bounded
  // range explicit lets the compiler scalarize the expert/offset state instead
  // of spilling the generic 64-entry arrays to local memory.
  static constexpr int MaxExpandedIdxPerThread =
      topk::isInHighExpertLaneOwnedTopKRange(MaxNumExperts, KernelParams::MaxNumTopExperts)
          ? 4
          : GenericExpandedIdxPerThread;

  // Initialize grid.
  cg::grid_group grid = cg::this_grid();
  int32_t const gridBlockIdx = blockIdx.x;
  int32_t const gridThreadIdx = NumThreads * gridBlockIdx + threadIdx.x;
  int32_t const numBlocks = gridDim.x;
  int32_t const numThreadsPerGrid = numBlocks * NumThreads;

  int32_t const warpIdx = __shfl_sync(0xffffffff, threadIdx.x / WarpSize, 0);

  // pre-fill the counts with 0 — each expert's thread
  if (ownsExpert) {
    smemExpertCount[threadIdx.x] = 0;
  }
  __syncthreads();

  // then wait on primary grid; the device token count below is an input like the top-k ids
  if (params.mUsePdl) {
    cudaGridDependencySynchronize();
  }

  auto expandedIdxSize = routingActiveTokenCount(params) * params.mTopK;

  // Expanded-index assignment. The default grid stride spreads one CTA's
  // indices over the whole batch; since an expert's rows are laid out in CTA
  // arrival order, they end up drawn from everywhere and a downstream
  // grouped-GEMM tile gathers across the entire activation tensor. With
  // mUseContiguousRouteWindows each CTA owns one contiguous span instead, so a
  // tile gathers from a few narrow token windows. See
  // DataBase::mUseContiguousRouteWindows for the measured effect.
  //
  // The span is sized to keep every CTA busy rather than fixed at the
  // per-thread maximum. The coop path is only selected when
  // expandedIdxSize <= numBlocks * NumThreads * MaxExpandedIdxPerThread, so
  // rounding the per-CTA share up to a NumThreads multiple stays within the
  // per-thread budget and the grid still covers the batch.
  int32_t const idxPerBlockRequested =
      divUpMulTileN<int32_t>(divUpTileN<int32_t>(expandedIdxSize, numBlocks), NumThreads);
  // Fall back to the grid stride if one CTA's contiguous span would not fit in
  // its per-thread budget, which would silently drop routes.
  bool const contiguousWindows = params.mUseContiguousRouteWindows &&
                                 idxPerBlockRequested <= NumThreads * MaxExpandedIdxPerThread;
  int32_t const idxPerBlock = contiguousWindows ? idxPerBlockRequested : 0;
  auto expandedIdxAt = [&](int32_t ii) {
    return contiguousWindows
               ? gridBlockIdx * idxPerBlock + ii * NumThreads + static_cast<int32_t>(threadIdx.x)
               : gridThreadIdx + ii * numThreadsPerGrid;
  };
  // Exclusive upper bound on the indices this CTA owns. A CTA's span is
  // usually shorter than MaxExpandedIdxPerThread iterations, and the remaining
  // iterations would otherwise land inside the *next* CTA's span -- still below
  // expandedIdxSize, so the size check alone would not stop them and every
  // route in the overlap would be counted and permuted more than once.
  int32_t const idxEnd =
      contiguousWindows ? min(expandedIdxSize, (gridBlockIdx + 1) * idxPerBlock) : expandedIdxSize;

  // each thread keeps has some number of "expanded indexes" assigned to it
  // for each of these, we keep the associated expert and offset within expert in registers
  int32_t expertIndexes[MaxExpandedIdxPerThread];
  int32_t expertOffsets[MaxExpandedIdxPerThread];
  auto localExpertExtent = params.mNumLocalExperts << params.mLocalExpertsStrideLog2;
  int constexpr IterStride = 4;
  static_assert(MaxExpandedIdxPerThread % IterStride == 0);

  // Define a lambda to avoid code duplication in both branches.
  // Use shared device function for expert index extraction.
  auto loopBody = [&](int ii, int expandedIdx) {
    int32_t expertIdx =
        getExpertIdxFromInputWithWeights(params, expandedIdx, params.mPtrTopKWeights);
    expertIndexes[ii] = expertIdx;
    // check whether this expert is local to our GPU at all and ignore if not
    auto localExpertIdx = expertIdx - params.mLocalExpertsStartIdx;
    auto isLocalExpert = localExpertIdx >= 0 && localExpertIdx < localExpertExtent &&
                         (localExpertIdx & ((1 << params.mLocalExpertsStrideLog2) - 1)) == 0;
    expertOffsets[ii] = isLocalExpert ? atomicAdd(smemExpertCount + expertIdx, 1) : 0;
  };

#pragma unroll
  for (int32_t ii0 = 0; ii0 < MaxExpandedIdxPerThread; ii0 += IterStride) {
    // The unguarded fast path relies on the grid-stride bound; contiguous
    // windows end at a CTA-dependent index, so they always take the guarded
    // path. Both mappings are monotonic in ii, so the break stays correct.
    bool const takeFastPath =
        !contiguousWindows && (ii0 + IterStride) * numThreadsPerGrid <= expandedIdxSize;
    if (takeFastPath) {
#pragma unroll
      for (int32_t jj = 0; jj < IterStride; jj++) {
        int const ii = ii0 + jj;
        loopBody(ii, expandedIdxAt(ii));
      }
    } else {
      bool doBreak = false;
#pragma unroll
      for (int32_t jj = 0; jj < IterStride; jj++) {
        int const ii = ii0 + jj;
        auto expandedIdx = expandedIdxAt(ii);
        if (expandedIdx >= idxEnd) {
          doBreak = true;
          break;
        }
        loopBody(ii, expandedIdx);
      }
      if (doBreak) {
        break;
      }
    }
  }

  // Make histogram (token counts per expert) available to all threads in the block.
  __syncthreads();

  //
  // Each thread now represents one expert
  //

  // Add the local bin count to the common bin count and get a per-CTA offset.
  int32_t const localExpertCount = ownsExpert ? smemExpertCount[threadIdx.x] : 0;

  int32_t blockExpertOffset = 0;
  if (threadIdx.x < params.mNumExperts) {
    blockExpertOffset = atomicAdd(&params.mPtrExpertCounts[threadIdx.x], localExpertCount);
  }

  // Sync to wait for completion of the histogram reduction.
  grid.sync();

  // Get total count for this expert.
  int32_t count = (threadIdx.x < params.mNumExperts) ? params.mPtrExpertCounts[threadIdx.x] : 0;
  // DA needs the live per-expert histogram for selection and tile-specific body metadata. Reuse
  // this routing pass's authoritative count so capture keeps one routing producer instead of
  // adding a second histogram kernel; ordinary callers pass null and preserve their write set.
  if (threadIdx.x < params.mNumExperts && params.mPtrNumTokensPerExpert != nullptr) {
    params.mPtrNumTokensPerExpert[threadIdx.x] = count;
  }

  int32_t numCta;
  if (params.mIsPow2) {
    numCta = divUpLog2<int32_t>(count, params.mPaddingLog2);
  } else {
    numCta = divUpTileN<int32_t>(count, params.mTileTokensDim);
  }

  int32_t ctaOffset;
  int32_t numNonExitingCtas;
  Scan(tempStorage).ExclusiveSum(numCta, ctaOffset, numNonExitingCtas);

  for (int32_t cta = gridBlockIdx; cta < numCta; cta += numBlocks) {
    const int32_t localExpertIdx =
        (threadIdx.x - params.mLocalExpertsStartIdx) >> params.mLocalExpertsStrideLog2;
    params.mPtrCtaIdxXyToBatchIdx[ctaOffset + cta] = localExpertIdx;
    // Write CTA-level MnLimits using ctaTile = cgaTile / clusterSize
    int32_t mnLimit1;
    int32_t mnLimit2;
    if (params.mIsPow2) {
      mnLimit1 = mulLog2<int32_t>(ctaOffset + cta + 1, params.mPaddingLog2);
      mnLimit2 = mulLog2<int32_t>(ctaOffset, params.mPaddingLog2) + count;
    } else {
      mnLimit1 = mulTileN<int32_t>(ctaOffset + cta + 1, params.mTileTokensDim);
      mnLimit2 = mulTileN<int32_t>(ctaOffset, params.mTileTokensDim) + count;
    }
    params.mPtrCtaIdxXyToMnLimit[ctaOffset + cta] = min(mnLimit1, mnLimit2);
    initRoutingTilePadding(params.mPtrPermutedIdxToTokenIdx, min(mnLimit1, mnLimit2), mnLimit1);
    initRoutingExpandedIdxPadding(params, min(mnLimit1, mnLimit2), mnLimit1);
  }

  // get the padded offset associated with this expert (token-space, CGA granularity)
  int32_t offset;
  if (params.mIsPow2) {
    offset = mulLog2<int32_t>(ctaOffset, params.mPaddingLog2);
  } else {
    offset = mulTileN<int32_t>(ctaOffset, params.mTileTokensDim);
  }
  int32_t permutedIdxSize;
  if (params.mIsPow2) {
    permutedIdxSize = mulLog2<int32_t>(numNonExitingCtas, params.mPaddingLog2);
  } else {
    permutedIdxSize = mulTileN<int32_t>(numNonExitingCtas, params.mTileTokensDim);
  }

  // write out padded count
  if (gridBlockIdx == 0 && warpIdx == NumThreads / WarpSize - 1 && cute::elect_one_sync()) {
    params.mPtrPermutedIdxSize[0] = permutedIdxSize;
    writeNumNonExitingCtas(params, numNonExitingCtas);
  }

  // write expert offsets to shared
  if (ownsExpert) {
    smemExpertOffset[threadIdx.x] = offset + blockExpertOffset;
  }

  // make expert offsets available to all threads
  __syncthreads();

  // each thread has the same "expanded indexes" assigned to it as above
#pragma unroll
  for (int32_t ii = 0; ii < MaxExpandedIdxPerThread; ++ii) {
    auto expandedIdx = expandedIdxAt(ii);
    if (expandedIdx >= idxEnd) {
      break;
    }
    auto expertIdx = expertIndexes[ii];
    // check whether this expert is local to our GPU at all
    auto localExpertIdx = static_cast<int32_t>(expertIdx) - params.mLocalExpertsStartIdx;
    auto isLocalExpert = localExpertIdx >= 0 && localExpertIdx < localExpertExtent &&
                         (localExpertIdx & ((1 << params.mLocalExpertsStrideLog2) - 1)) == 0;
    auto tokenIdx = expandedIdx / params.mTopK;
    auto permutedIdx =
        isLocalExpert ? int32_t{smemExpertOffset[expertIdx]} + expertOffsets[ii] : int32_t{-1};
    if (params.mPtrExpandedIdxToPermutedIdx != nullptr) {
      params.mPtrExpandedIdxToPermutedIdx[expandedIdx] = permutedIdx;
    }
    if (params.mPtrPermutedIdxToExpandedIdx != nullptr && isLocalExpert) {
      params.mPtrPermutedIdxToExpandedIdx[permutedIdx] = expandedIdx;
    }
    if (params.mPtrPermutedIdxToTokenIdx != nullptr && isLocalExpert) {
      params.mPtrPermutedIdxToTokenIdx[permutedIdx] = tokenIdx;
    }
  }

  // Trigger the secondary kernel after writing the permutation indices.
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if (params.mUsePdl) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
}

template <typename KernelParams>
__global__ void __launch_bounds__(KernelParams::MaxNumExperts)
    routingIndicesCoopKernel(KernelParams params) {
  routingIndicesCoopKernelImpl<KernelParams, KernelParams::MaxNumExperts, 64>(params);
}

template <typename KernelParams>
__global__ void __launch_bounds__(CoopKernelWideNumThreads)
    routingIndicesCoopKernelWide(KernelParams params) {
  routingIndicesCoopKernelImpl<KernelParams, CoopKernelWideNumThreads,
                               CoopKernelWideMaxExpandedIdxPerThread>(params);
}
#else
template <typename KernelParams>
__global__ void routingIndicesCoopKernel(KernelParams params) {
  assert(false && "routingIndicesCoopKernel is only supported on SM90+ architectures");
}

template <typename KernelParams>
__global__ void routingIndicesCoopKernelWide(KernelParams params) {
  assert(false && "routingIndicesCoopKernelWide is only supported on SM90+ architectures");
}
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// Shared device functions for coop kernel (used by both routingCustom and routingDeepSeek)
////////////////////////////////////////////////////////////////////////////////////////////////////

// This is the only difference between routingCustom and routingDeepSeek coop kernels.
// For routingCustom: also writes to mPtrTopKWeights if provided.
// For routingDeepSeek: simpler version that doesn't write weights.
template <typename KernelParams>
__forceinline__ __device__ int32_t getExpertIdxFromInput(KernelParams const& params,
                                                         int32_t expandedIdx) {
  if (params.mPtrTopKIds != nullptr) {
    return params.mPtrTopKIds[expandedIdx];
  } else {
    return params.mPtrTopKPacked[expandedIdx].idx;
  }
}

// Overload for routingCustom that also writes topK weights if provided.
template <typename KernelParams>
__forceinline__ __device__ int32_t getExpertIdxFromInputWithWeights(
    KernelParams const& params, int32_t expandedIdx, typename KernelParams::OutputT* topKWeights) {
  if (params.mPtrTopKIds != nullptr) {
    return params.mPtrTopKIds[expandedIdx];
  } else {
    PackedScoreIdx<typename KernelParams::OutputT> scoreIdx = params.mPtrTopKPacked[expandedIdx];
    if (topKWeights != nullptr) {
      topKWeights[expandedIdx] = static_cast<typename KernelParams::OutputT>(scoreIdx.score);
    }
    return scoreIdx.idx;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace routing
}  // namespace moe::dev
