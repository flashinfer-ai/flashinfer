/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "flashinfer/trtllm/fused_moe/DevKernel.h"
#include "flashinfer/trtllm/fused_moe/RoutingCustomPolicy.cuh"
#include "flashinfer/trtllm/fused_moe/RoutingMiniMax2SingleCta.h"

namespace moe::dev::routing {
namespace routingMiniMax2SingleCta {

namespace {

// Match the routingCustom <128 experts, top-8> tier used for this MiniMax2 shape.
using ExpertSelect = TopKExpertSelect<SigmoidBiasPreprocess, ScaledSumNormalizePostprocess>;
static constexpr int kTierMaxNumTopExperts = 8;
using Params = routingCustom::KernelParams<float, __nv_bfloat16, kNumExperts, kTierMaxNumTopExperts,
                                           ExpertSelect>;

static constexpr int kVecSize = kNumExperts / WarpSize;
static constexpr int kNumExpertWarps = kNumExperts / WarpSize;
static constexpr int kMaskWords = (kMaxNumTokens + 31) / 32;
static constexpr int kMaxNumThreads = 1024;

static_assert(kNumExperts % WarpSize == 0);
static_assert(kTopK <= kTierMaxNumTopExperts);
static_assert(kNumExperts <= kMaxNumThreads);

__global__ void __launch_bounds__(kMaxNumThreads) routingMiniMax2SingleCtaKernel(Params params) {
  // Expert e, token t: bit (t & 31) of word e * kMaskWords + (t >> 5).
  __shared__ uint32_t smemTokenMask[kNumExperts * kMaskWords];
  __shared__ uint8_t smemExpertOfPair[kMaxNumTokens * kTopK];
  // Exclusive scan of the tile-padded row counts over experts.
  __shared__ int32_t smemRowOffset[kNumExperts];
  __shared__ int32_t smemWarpNumCtas[kNumExpertWarps];

  int32_t const tid = threadIdx.x;
  int32_t const numThreads = blockDim.x;
  int32_t const warpIdx = tid / WarpSize;
  int32_t const laneIdx = tid % WarpSize;
  int32_t const numWarps = numThreads / WarpSize;
  int32_t const numTokens = params.mNumTokens;
  int32_t const numTokenWords = (numTokens + 31) >> 5;
  int32_t const paddingLog2 = params.mPaddingLog2;

  for (int i = tid; i < kNumExperts * kMaskWords; i += numThreads) {
    smemTokenMask[i] = 0u;
  }
  __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (params.mUsePdl) {
    cudaGridDependencySynchronize();
    // Downstream GEMMs guard every routing-dependent load with a grid dependency wait,
    // so they can launch and run their prologue while this CTA computes the routing.
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif

  // Reuse the routingCustom expert selection, one warp per token.
  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<WarpSize>(block);
  for (int tokenIdx = warpIdx; tokenIdx < numTokens; tokenIdx += numWarps) {
    float warpTopKScore[kTierMaxNumTopExperts];
    int32_t warpTopKExpertIdx[kTierMaxNumTopExperts];
    ExpertSelect::template apply<float, float, kVecSize, kTierMaxNumTopExperts>(
        warp, warpTopKScore, warpTopKExpertIdx, laneIdx, kNumExperts, kTopK,
        params.mPtrScores + tokenIdx * kNumExperts, params);

    if (laneIdx < kTopK) {
      int32_t const expertIdx = warpTopKExpertIdx[laneIdx];
      if (params.mPtrTopKWeights != nullptr) {
        params.mPtrTopKWeights[tokenIdx * kTopK + laneIdx] = __nv_bfloat16{warpTopKScore[laneIdx]};
      }
      if (params.mPtrRoutingReplayOut != nullptr) {
        params.mPtrRoutingReplayOut[tokenIdx * kTopK + laneIdx] = static_cast<int16_t>(expertIdx);
      }
      smemExpertOfPair[tokenIdx * kTopK + laneIdx] = static_cast<uint8_t>(expertIdx);
      atomicOr(&smemTokenMask[expertIdx * kMaskWords + (tokenIdx >> 5)], 1u << (tokenIdx & 31));
    }
  }
  __syncthreads();

  // One thread per expert computes counts and CTA offsets within its warp.
  int32_t count = 0;
  int32_t numCta = 0;
  int32_t ctaOffsetInWarp = 0;
  if (tid < kNumExperts) {
    for (int w = 0; w < numTokenWords; ++w) {
      count += __popc(smemTokenMask[tid * kMaskWords + w]);
    }
    numCta = divUpLog2<int32_t>(count, paddingLog2);
    int32_t inclCtas = numCta;
#pragma unroll
    for (int o = 1; o < WarpSize; o <<= 1) {
      int32_t const c = __shfl_up_sync(0xffffffffu, inclCtas, o);
      if (laneIdx >= o) {
        inclCtas += c;
      }
    }
    if (laneIdx == WarpSize - 1) {
      smemWarpNumCtas[warpIdx] = inclCtas;
    }
    ctaOffsetInWarp = inclCtas - numCta;
  }
  __syncthreads();

  if (tid < kNumExperts) {
    int32_t ctaOffset = ctaOffsetInWarp;
    int32_t numNonExitingCtas = 0;
#pragma unroll
    for (int w = 0; w < kNumExpertWarps; ++w) {
      int32_t const c = smemWarpNumCtas[w];
      if (w < warpIdx) {
        ctaOffset += c;
      }
      numNonExitingCtas += c;
    }
    int32_t const rowOffset = mulLog2<int32_t>(ctaOffset, paddingLog2);
    smemRowOffset[tid] = rowOffset;

    // All experts are local, so the local expert index is the expert index.
    int32_t const mnLimit2 = rowOffset + count;
    for (int cta = 0; cta < numCta; ++cta) {
      params.mPtrCtaIdxXyToBatchIdx[ctaOffset + cta] = tid;
      int32_t const mnLimit1 = mulLog2<int32_t>(ctaOffset + cta + 1, paddingLog2);
      int32_t const mnLimit = min(mnLimit1, mnLimit2);
      params.mPtrCtaIdxXyToMnLimit[ctaOffset + cta] = mnLimit;
      initRoutingTilePadding(params.mPtrPermutedIdxToExpandedIdx, mnLimit, mnLimit1);
      initRoutingTilePadding(params.mPtrPermutedIdxToTokenIdx, mnLimit, mnLimit1);
    }
    if (tid == 0) {
      params.mPtrPermutedIdxSize[0] = mulLog2<int32_t>(numNonExitingCtas, paddingLog2);
      params.mPtrNumNonExitingCtas[0] = numNonExitingCtas;
    }
  }
  __syncthreads();

  // Rank each (token, k) pair within its expert's token mask to preserve token order.
  int32_t const numPairs = numTokens * kTopK;
  for (int expandedIdx = tid; expandedIdx < numPairs; expandedIdx += numThreads) {
    int32_t const tokenIdx = expandedIdx / kTopK;
    int32_t const expertIdx = smemExpertOfPair[expandedIdx];
    uint32_t const* mask = &smemTokenMask[expertIdx * kMaskWords];
    int32_t const tokenWord = tokenIdx >> 5;
    int32_t rank = 0;
    for (int w = 0; w < tokenWord; ++w) {
      rank += __popc(mask[w]);
    }
    rank += __popc(mask[tokenWord] & ((1u << (tokenIdx & 31)) - 1u));
    int32_t const permutedIdx = smemRowOffset[expertIdx] + rank;
    if (params.mPtrExpandedIdxToPermutedIdx != nullptr) {
      params.mPtrExpandedIdxToPermutedIdx[expandedIdx] = permutedIdx;
    }
    if (params.mPtrPermutedIdxToExpandedIdx != nullptr) {
      params.mPtrPermutedIdxToExpandedIdx[permutedIdx] = expandedIdx;
    }
    if (params.mPtrPermutedIdxToTokenIdx != nullptr) {
      params.mPtrPermutedIdxToTokenIdx[permutedIdx] = tokenIdx;
    }
  }
}

// Match routingCustom::run's process-static FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN parsing
// so both force-on ("1"/"on"/"ON") and force-off ("0"/"off"/"OFF") take routingCustom::run.
bool hasExplicitBlockPerTokenOverride() {
  static bool const overrideSet = []() {
    char const* raw = std::getenv("FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN");
    if (raw == nullptr) return false;
    return std::strcmp(raw, "1") == 0 || std::strcmp(raw, "on") == 0 ||
           std::strcmp(raw, "ON") == 0 || std::strcmp(raw, "0") == 0 ||
           std::strcmp(raw, "off") == 0 || std::strcmp(raw, "OFF") == 0;
  }();
  return overrideSet;
}

// Query each call because a process can switch its current device.
bool isSupportedDevice() {
  int device;
  int major;
  int minor;
  CHECK_CUDA_ERROR(cudaGetDevice(&device));
  CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  return major == 10 && (minor == 0 || minor == 3);
}

bool isSupportedCall(routingCustom::Data const& data, int32_t numFusedSharedExpert,
                     int32_t nGroup) {
  return data.mNumTokens >= kMinNumTokens && data.mNumTokens <= kMaxNumTokens &&
         data.mPreprocessType == RoutingPreprocessType::SigmoidBias &&
         data.mPostprocessType == RoutingPostprocessType::ScaledSumNormalize &&
         data.mDtypeInput == tg::Dtype::Fp32 && data.mDtypeBias == tg::Dtype::Fp32 &&
         data.mDtypeOutput == tg::Dtype::Bfloat16 && data.mNumExperts == kNumExperts &&
         data.mTopK == kTopK && numFusedSharedExpert == 0 && data.mNumFusedSharedExperts == 0 &&
         nGroup <= 1 && data.mLocalExpertsStartIdx == 0 && data.mLocalExpertsStrideLog2 == 0 &&
         data.mNumLocalExperts == kNumExperts && data.mPtrTopKIds == nullptr &&
         data.mPtrScores != nullptr && data.mPtrRoutingBias != nullptr &&
         data.mPtrNumActiveTokens == nullptr && data.mPtrNumTokensPerExpert == nullptr &&
         !data.mFillExpandedIdxPadding && data.mPaddingLog2 > 0 && data.mPaddingLog2 < 31 &&
         (1 << data.mPaddingLog2) == data.mTileTokensDim && data.mPtrPermutedIdxSize != nullptr &&
         data.mPtrCtaIdxXyToBatchIdx != nullptr && data.mPtrCtaIdxXyToMnLimit != nullptr &&
         data.mPtrNumNonExitingCtas != nullptr;
}

}  // namespace

bool run(routingCustom::Data const& data, int32_t numFusedSharedExpert, int32_t nGroup,
         cudaStream_t stream) {
  if (hasExplicitBlockPerTokenOverride() || !isSupportedCall(data, numFusedSharedExpert, nGroup) ||
      !isSupportedDevice()) {
    return false;
  }

  Params const params = Params::setKernelParams(data);
  int32_t const numThreads =
      std::min(std::max(data.mNumTokens * WarpSize, kNumExperts), kMaxNumThreads);

  cudaLaunchConfig_t config{};
  config.gridDim = dim3(1, 1, 1);
  config.blockDim = dim3(numThreads, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = int(data.mUsePdl);
  config.attrs = attrs;
  config.numAttrs = 1;
  CHECK_CUDA_ERROR(cudaLaunchKernelEx(&config, routingMiniMax2SingleCtaKernel, params));
  return true;
}

}  // namespace routingMiniMax2SingleCta
}  // namespace moe::dev::routing
