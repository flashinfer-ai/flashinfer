/*
 * Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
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

#include <cuda.h>

#include <iostream>
#include <string>

#include "flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/trtllm/gen/DtypeDecl.h"
#include "flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/trtllm/gen/SfLayoutDecl.h"
// #include <cuda_runtime_api.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_size.h>
#include <cutlass/numeric_types.h>

#include "../../exception.h"
// #include <tensorrt_llm/common/assert.h>
#include "flashinfer/trtllm/common/cudaUtils.h"
#include "tensorrt_llm/common/logger.h"

namespace moe::dev {

#define CHECK_CUDA_ERROR(cmd)                                                                \
  do {                                                                                       \
    cudaError_t e = cmd;                                                                     \
    if (e != cudaSuccess) {                                                                  \
      std::cout << "CUDA error in " << __FILE__ << ":" << __LINE__ << " executing '" << #cmd \
                << "': " << cudaGetErrorString(e);                                           \
    }                                                                                        \
    FLASHINFER_CHECK(e == cudaSuccess, "Got CUDA error. See above for details.");            \
  } while (0)
////////////////////////////////////////////////////////////////////////////////////////////////////

#define LAUNCH_ESC(...) __VA_ARGS__

#if defined(__CUDACC__)
// Tokens the activation / finalize kernels visit: the host count, clamped by the optional device
// count (rows at or beyond it hold no token). A value below zero counts as zero, as in routing.
template <typename Params>
__device__ __forceinline__ int32_t activeTokenCount(Params const& params) {
  return params.numActiveTokensPtr == nullptr
             ? params.numTokens
             : max(0, min(params.numTokens, __ldg(params.numActiveTokensPtr)));
}
#endif

#define LAUNCH_PDL(data, coopLaunch, types, kernel, numBlocks, numThreads, smemSize, stream) \
  cudaLaunchConfig_t config{};                                                               \
  config.gridDim = numBlocks;                                                                \
  config.blockDim = numThreads;                                                              \
  config.dynamicSmemBytes = smemSize;                                                        \
  config.stream = (cudaStream_t)stream;                                                      \
                                                                                             \
  cudaLaunchAttribute attributes[2] = {};                                                    \
  attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;                     \
  attributes[0].val.programmaticStreamSerializationAllowed = int(data.mUsePdl);              \
  attributes[1].id = cudaLaunchAttributeCooperative;                                         \
  attributes[1].val.cooperative = int(coopLaunch);                                           \
  config.attrs = attributes;                                                                 \
  config.numAttrs = 2;                                                                       \
  if (data.mUsePdl) {                                                                        \
    auto params = KernelParams<types, true>::setKernelParams(data);                          \
    auto kernelTyped = kernel<KernelParams<types, true>>;                                    \
    if (smemSize > 48 * 1024)                                                                \
      CHECK_CUDA_ERROR(cudaFuncSetAttribute(                                                 \
          kernelTyped, cudaFuncAttributeMaxDynamicSharedMemorySize, smemSize));              \
    CHECK_CUDA_ERROR(cudaLaunchKernelEx(&config, kernelTyped, params));                      \
  } else {                                                                                   \
    auto params = KernelParams<types, false>::setKernelParams(data);                         \
    auto kernelTyped = kernel<KernelParams<types, false>>;                                   \
    if (smemSize > 48 * 1024)                                                                \
      CHECK_CUDA_ERROR(cudaFuncSetAttribute(                                                 \
          kernelTyped, cudaFuncAttributeMaxDynamicSharedMemorySize, smemSize));              \
    CHECK_CUDA_ERROR(cudaLaunchKernelEx(&config, kernelTyped, params));                      \
  }

#define LAUNCH(data, kernel, numBlocks, numThreads, smemSize, stream)                              \
  if (data.mDtypeElt == tg::Dtype::Fp16) {                                                         \
    LAUNCH_PDL(data, false, cutlass::half_t, kernel, numBlocks, numThreads, smemSize, stream);     \
  } else if (data.mDtypeElt == tg::Dtype::E4m3) {                                                  \
    LAUNCH_PDL(data, false, cutlass::float_e4m3_t, kernel, numBlocks, numThreads, smemSize,        \
               stream);                                                                            \
  } else if (data.mDtypeElt == tg::Dtype::Bfloat16) {                                              \
    LAUNCH_PDL(data, false, cutlass::bfloat16_t, kernel, numBlocks, numThreads, smemSize, stream); \
  } else {                                                                                         \
    FLASHINFER_WARN("Unsupported dtypeElt");                                                       \
  }

#define LAUNCH_NUM_TOKENS_PER_CTA(data, type, numTokensPerCta, kernel, numBlocks, numThreads,      \
                                  smemSize, stream)                                                \
  if (numTokensPerCta == 4) {                                                                      \
    LAUNCH_PDL(data, false, LAUNCH_ESC(type, 4), kernel, numBlocks, numThreads, smemSize, stream); \
  } else if (numTokensPerCta == 2) {                                                               \
    LAUNCH_PDL(data, false, LAUNCH_ESC(type, 2), kernel, numBlocks, numThreads, smemSize, stream); \
  } else if (numTokensPerCta == 1) {                                                               \
    LAUNCH_PDL(data, false, LAUNCH_ESC(type, 1), kernel, numBlocks, numThreads, smemSize, stream); \
  } else {                                                                                         \
    FLASHINFER_WARN("Unsupported numTokensPerCta");                                                \
  }

#define LAUNCH_ACTIVATION(data, kernel, numTokensPerCta, numBlocks, numThreads, smemSize, stream) \
  if (data.mDtypeElt == tg::Dtype::Fp16) {                                                        \
    LAUNCH_NUM_TOKENS_PER_CTA(data, cutlass::half_t, numTokensPerCta, kernel, numBlocks,          \
                              numThreads, smemSize, stream);                                      \
  } else if (data.mDtypeElt == tg::Dtype::E4m3) {                                                 \
    LAUNCH_NUM_TOKENS_PER_CTA(data, cutlass::float_e4m3_t, numTokensPerCta, kernel, numBlocks,    \
                              numThreads, smemSize, stream);                                      \
  } else if (data.mDtypeElt == tg::Dtype::Bfloat16) {                                             \
    LAUNCH_NUM_TOKENS_PER_CTA(data, cutlass::bfloat16_t, numTokensPerCta, kernel, numBlocks,      \
                              numThreads, smemSize, stream);                                      \
  } else {                                                                                        \
    FLASHINFER_WARN("Unsupported dtypeElt");                                                      \
  }

// Keep the second-input choice compile-time. With the fp32 output of bf16 / fp16 elements this
// makes 10 (element, output, expert-weight) type triples x 3 top-k unrolls x 2 second-input x 2 PDL
// = 120 instantiations per kernel, trading build time / binary size for an unchanged hot path.
#define LAUNCH_FINALIZE_PDL(data, types, kernel, numBlocks, numThreads, smemSize, stream)      \
  if (data.inPtr2 != nullptr) {                                                                \
    LAUNCH_PDL(data, false, LAUNCH_ESC(types, true), kernel, numBlocks, numThreads, smemSize,  \
               stream);                                                                        \
  } else {                                                                                     \
    LAUNCH_PDL(data, false, LAUNCH_ESC(types, false), kernel, numBlocks, numThreads, smemSize, \
               stream);                                                                        \
  }

// Finalize launches: KernelParams<elt, out, expW, topK, secondInput, pdl>. The output type is the
// element type unless Data::mDtypeOut asks for fp32 (bf16 / fp16 elements only).
#define LAUNCH_EXPW_TYPED(launch, data, kernel, typeElt, typeOut, topK, numBlocks, numThreads, \
                          smemSize, stream)                                                    \
  if (data.mDtypeExpW == tg::Dtype::Fp32) {                                                    \
    launch(data, LAUNCH_ESC(typeElt, typeOut, float, topK), kernel, numBlocks, numThreads,     \
           smemSize, stream);                                                                  \
  } else if (data.mDtypeExpW == tg::Dtype::Bfloat16) {                                         \
    launch(data, LAUNCH_ESC(typeElt, typeOut, cutlass::bfloat16_t, topK), kernel, numBlocks,   \
           numThreads, smemSize, stream);                                                      \
  } else {                                                                                     \
    FLASHINFER_WARN("Unsupported dtypeExpW");                                                  \
  }

#define LAUNCH_EXPW_ELT(launch, data, kernel, typeElt, topK, numBlocks, numThreads, smemSize,      \
                        stream)                                                                    \
  if (data.mDtypeOut == tg::Dtype::Fp32) {                                                         \
    LAUNCH_EXPW_TYPED(launch, data, kernel, typeElt, float, topK, numBlocks, numThreads, smemSize, \
                      stream);                                                                     \
  } else if (data.mDtypeOut == tg::Dtype::Void || data.mDtypeOut == data.mDtypeElt) {              \
    LAUNCH_EXPW_TYPED(launch, data, kernel, typeElt, typeElt, topK, numBlocks, numThreads,         \
                      smemSize, stream);                                                           \
  } else {                                                                                         \
    FLASHINFER_WARN("Unsupported dtypeOut");                                                       \
  }

#define LAUNCH_EXPW(launch, data, kernel, topK, numBlocks, numThreads, smemSize, stream)          \
  if (data.mDtypeElt == tg::Dtype::Fp16) {                                                        \
    LAUNCH_EXPW_ELT(launch, data, kernel, cutlass::half_t, topK, numBlocks, numThreads, smemSize, \
                    stream);                                                                      \
  } else if (data.mDtypeElt == tg::Dtype::E4m3) {                                                 \
    if (data.mDtypeOut == tg::Dtype::Void || data.mDtypeOut == tg::Dtype::E4m3) {                 \
      LAUNCH_EXPW_TYPED(launch, data, kernel, cutlass::float_e4m3_t, cutlass::float_e4m3_t, topK, \
                        numBlocks, numThreads, smemSize, stream);                                 \
    } else {                                                                                      \
      FLASHINFER_WARN("Unsupported dtypeOut for e4m3 elements");                                  \
    }                                                                                             \
  } else if (data.mDtypeElt == tg::Dtype::Bfloat16) {                                             \
    LAUNCH_EXPW_ELT(launch, data, kernel, cutlass::bfloat16_t, topK, numBlocks, numThreads,       \
                    smemSize, stream);                                                            \
  } else {                                                                                        \
    FLASHINFER_WARN("Unsupported dtypeElt");                                                      \
  }

#define LAUNCH_TOPK_EXPW_WITH(launch, data, kernel, numBlocks, numThreads, smemSize, stream) \
  if (data.topK % 4 == 0) {                                                                  \
    LAUNCH_EXPW(launch, data, kernel, 4, numBlocks, numThreads, smemSize, stream);           \
  } else if (data.topK % 2 == 0) {                                                           \
    LAUNCH_EXPW(launch, data, kernel, 2, numBlocks, numThreads, smemSize, stream);           \
  } else {                                                                                   \
    LAUNCH_EXPW(launch, data, kernel, 1, numBlocks, numThreads, smemSize, stream);           \
  }

#define LAUNCH_TOPK_EXPW(data, kernel, numBlocks, numThreads, smemSize, stream) \
  LAUNCH_TOPK_EXPW_WITH(LAUNCH_FINALIZE_PDL, data, kernel, numBlocks, numThreads, smemSize, stream)

// DeepSeek finalize is intrinsically single-input. Keep UseSecondInput fixed to false while still
// dispatching both PDL variants through LAUNCH_PDL.
#define LAUNCH_FINALIZE_SINGLE_INPUT_PDL(data, types, kernel, numBlocks, numThreads, smemSize, \
                                         stream)                                               \
  LAUNCH_PDL(data, false, LAUNCH_ESC(types, false), kernel, numBlocks, numThreads, smemSize, stream)

#define LAUNCH_TOPK_EXPW_SINGLE_INPUT(data, kernel, numBlocks, numThreads, smemSize, stream)   \
  LAUNCH_TOPK_EXPW_WITH(LAUNCH_FINALIZE_SINGLE_INPUT_PDL, data, kernel, numBlocks, numThreads, \
                        smemSize, stream)

////////////////////////////////////////////////////////////////////////////////////////////////////
// NOTE: Old routing-specific macros (LAUNCH_TILEN, LAUNCH_ROUTING_LLAMA4,
// LAUNCH_ROUTING_DEEPSEEK_*, LAUNCH_ROUTING_WITH_NUM_EXPERTS) have been moved to
// RoutingDevKernel.h which uses the new template signature with runtime isPow2/UsePdl.
////////////////////////////////////////////////////////////////////////////////////////////////////

namespace activation {

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace tg = batchedGemm::trtllm::gen;

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Data {
  tg::Dtype mDtypeElt{tg::Dtype::Fp16};
  bool mUsePdl{false};
  bool mUseDeepSeekFp8{false};
  // DeepSeek FP8 only: side of the square FP32 scale block, 128 (checkpoint
  // layout) or 32 (vLLM's re-blocked TP shards). The CTA always spans 128
  // output elements; at 32 each warp owns one scale block.
  int32_t mDeepSeekSfBlockSize{128};
  bool mUseSitu{false};
  // Unfused BF16 SiTU retains the public [up0, gate0, up1, gate1, ...] weight layout.
  bool mInterleavedInput{false};

  void* inPtr;
  void* outPtr;
  float* inDqSfsPtr = nullptr;
  float* outDqSfsPtr = nullptr;

  int32_t innerDim;
  int32_t numTokens;
  // Optional device count of leading live tokens; see MoERunnerArgs::num_active_tokens_ptr.
  int32_t const* numActiveTokensPtr = nullptr;
  int32_t topK;
  int32_t* expandedIdxToPermutedIdx;

  int32_t const* totalNumPaddedTokens;

  // Optional per-local-expert gated-activation controls, [localNumExperts] each. For SwiGLU,
  // null means alpha=1, beta=0, no clamp. For SiTU, null means alpha=1, beta=1, no clamp.
  // The trtllm-gen cubins apply these in the fused FC1 epilogue; the unfused activation kernel
  // below (DeepSeek FP8) has to apply them itself.
  float const* gatedActAlphaPtr = nullptr;
  float const* gatedActBetaPtr = nullptr;
  float const* gatedActClampLimitPtr = nullptr;
  // Maps a permuted-token tile to its local expert, i.e. the batch index of the FC1 GEMM.
  // Only read when one of the pointers above is set.
  int32_t const* ctaIdxXyToBatchIdx = nullptr;
  int32_t tileTokensDim{0};

  // Persistent DeepSeek FP8 activation (activationDeepSeekKernelPersistent128): the permuted
  // row -> token map (-1 for the padding rows inside an expert's last tile; at least
  // totalMaxPaddedTokens entries) and the upper bound on the padded row count (the permuted
  // buffers hold at least this many rows; the live count is *totalNumPaddedTokens, on the
  // device). The persistent kernel runs only when persistentActivationSupported() holds (map and
  // bound set, 128-wide scale blocks, a row width that is a whole number of blocks, 16-byte
  // aligned buffers, and the tile -> expert map when the per-expert controls are set); otherwise
  // the pair-parallel activationDeepSeekKernel runs.
  int32_t const* permutedIdxToTokenIdx = nullptr;
  int32_t totalMaxPaddedTokens{0};
};

template <typename Type_, int32_t NumTokensPerCta_, bool UsePdl_>
struct KernelParams {
  using Type = Type_;
  static constexpr int32_t NumTokensPerCta = NumTokensPerCta_;
  static constexpr bool UsePdl = UsePdl_;

  Type const* inPtr;
  Type* outPtr;

  float* inDqSfsPtr = nullptr;
  float* outDqSfsPtr = nullptr;
  int32_t deepSeekSfBlockSize{128};

  int32_t innerDim;
  int32_t numTokens;
  int32_t const* numActiveTokensPtr = nullptr;
  int32_t topK;
  int32_t* expandedIdxToPermutedIdx;

  int32_t const* totalNumPaddedTokens;

  bool useSitu{false};
  bool interleavedInput{false};
  float const* gatedActAlphaPtr = nullptr;
  float const* gatedActBetaPtr = nullptr;
  float const* gatedActClampLimitPtr = nullptr;
  int32_t const* ctaIdxXyToBatchIdx = nullptr;
  int32_t tileTokensDim{0};

  int32_t const* permutedIdxToTokenIdx = nullptr;
  int32_t totalMaxPaddedTokens{0};

  static KernelParams setKernelParams(Data const& data) {
    KernelParams params;

    params.inPtr = (Type*)data.inPtr;
    params.outPtr = (Type*)data.outPtr;
    params.inDqSfsPtr = data.inDqSfsPtr;
    params.outDqSfsPtr = data.outDqSfsPtr;
    params.deepSeekSfBlockSize = data.mDeepSeekSfBlockSize;

    params.expandedIdxToPermutedIdx = data.expandedIdxToPermutedIdx;

    params.innerDim = data.innerDim;
    params.numTokens = data.numTokens;
    params.numActiveTokensPtr = data.numActiveTokensPtr;
    params.topK = data.topK;
    params.totalNumPaddedTokens = data.totalNumPaddedTokens;

    params.useSitu = data.mUseSitu;
    params.interleavedInput = data.mInterleavedInput;
    params.gatedActAlphaPtr = data.gatedActAlphaPtr;
    params.gatedActBetaPtr = data.gatedActBetaPtr;
    params.gatedActClampLimitPtr = data.gatedActClampLimitPtr;
    params.ctaIdxXyToBatchIdx = data.ctaIdxXyToBatchIdx;
    params.tileTokensDim = data.tileTokensDim;

    params.permutedIdxToTokenIdx = data.permutedIdxToTokenIdx;
    params.totalMaxPaddedTokens = data.totalMaxPaddedTokens;

    return params;
  }
};

void run(Data const& data, void* stream);

}  // namespace activation

namespace convertsf {

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace tg = batchedGemm::trtllm::gen;

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Data {
  bool mUsePdl{false};

  void* inSfPtr = nullptr;
  void* outSfPtr = nullptr;
  int32_t hiddenDimSf;
  int32_t numTokens;
  tg::SfLayout sfLayoutSrc;
  tg::SfLayout sfLayoutDst;
};

template <typename Type_, bool UsePdl_>
struct KernelParams {
  using Type = Type_;
  static constexpr bool UsePdl = UsePdl_;

  void const* inSfPtr = nullptr;
  void* outSfPtr = nullptr;
  int32_t hiddenDimSf;
  int32_t numTokens;
  tg::SfLayout sfLayoutSrc;
  tg::SfLayout sfLayoutDst;

  static KernelParams setKernelParams(Data const& data) {
    KernelParams params;

    params.inSfPtr = data.inSfPtr;
    params.outSfPtr = data.outSfPtr;
    params.hiddenDimSf = data.hiddenDimSf;
    params.numTokens = data.numTokens;
    params.sfLayoutSrc = data.sfLayoutSrc;
    params.sfLayoutDst = data.sfLayoutDst;

    return params;
  }
};

void run(Data const& data, void* stream);

////////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace convertsf

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace permute {

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace tg = batchedGemm::trtllm::gen;

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Data {
  tg::Dtype mDtypeElt{tg::Dtype::Fp16};
  bool mUsePdl{false};
  bool mUseDeepSeekFp8{false};

  void* inPtr;
  void* outPtr;
  float* inDqSfsPtr = nullptr;
  float* outDqSfsPtr = nullptr;
  int32_t* expandedIdxToPermutedIdx;
  int32_t hiddenDim;
  int32_t numTokens;
  int32_t topK;
  int32_t const* totalNumPaddedTokens;
};

template <typename Type_, bool UsePdl_>
struct KernelParams {
  using Type = Type_;
  static constexpr bool UsePdl = UsePdl_;

  Type const* inPtr;
  Type* outPtr;
  float const* inDqSfsPtr;
  float* outDqSfsPtr;
  int32_t* expandedIdxToPermutedIdx;
  int32_t hiddenDim;
  int32_t numTokens;
  int32_t topK;
  int32_t const* totalNumPaddedTokens;
  bool useDeepSeekFp8;

  static KernelParams setKernelParams(Data const& data) {
    KernelParams params;

    params.inPtr = (Type*)data.inPtr;
    params.outPtr = (Type*)data.outPtr;
    params.inDqSfsPtr = data.inDqSfsPtr;
    params.outDqSfsPtr = data.outDqSfsPtr;
    params.expandedIdxToPermutedIdx = data.expandedIdxToPermutedIdx;
    params.hiddenDim = data.hiddenDim;
    params.numTokens = data.numTokens;
    params.topK = data.topK;
    params.totalNumPaddedTokens = data.totalNumPaddedTokens;
    params.useDeepSeekFp8 = data.mUseDeepSeekFp8;

    return params;
  }
};

void run(Data const& data, void* stream);

////////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace permute

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace finalize {

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace tg = batchedGemm::trtllm::gen;

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Data {
  tg::Dtype mDtypeElt{tg::Dtype::Fp16};
  // Output element type: Void means mDtypeElt; Fp32 converts bf16 / fp16 inputs on store.
  tg::Dtype mDtypeOut{tg::Dtype::Void};
  tg::Dtype mDtypeExpW{tg::Dtype::Bfloat16};
  bool mUsePdl{false};
  bool mUseDeepSeekFp8{false};
  // The GEMM producing inPtr already stored every token with exactly one local expert in outPtr
  // (scaled by its expert weight); only zero rows and multi-expert tokens remain.
  bool mSingleExpertTokensDone{false};
  // Write the zero rows of tokens without a local expert. When false, their rows of outPtr (and
  // of outDqSfsPtr) are left as they are, for callers that never read them.
  bool mZeroRowsWithoutLocalExpert{true};

  void* inPtr;
  void* inPtr2 = nullptr;
  void* outPtr;
  float* inDqSfsPtr = nullptr;
  float* outDqSfsPtr = nullptr;

  void* expertWeightsPtr;
  int32_t* expandedIdxToPermutedIdx;

  int32_t numTokens;
  // Optional device count of leading live tokens; rows at or beyond it are not written.
  int32_t const* numActiveTokensPtr = nullptr;
  int32_t numExperts;
  int32_t topK;
  // Final output row width of the MoE block.
  int32_t hiddenDim;
  // Hidden dimension output stride of FC2.
  int32_t hiddenDimPadded;
  int32_t const* totalNumPaddedTokens;
};

template <typename Type_, typename TypeOut_, typename TypeExpW_, int TopKUnrollFactor_,
          bool UseSecondInput_, bool UsePdl_>
struct KernelParams {
  using Type = Type_;
  using TypeOut = TypeOut_;
  using TypeExpW = TypeExpW_;
  static constexpr int TopKUnrollFactor = TopKUnrollFactor_;
  static constexpr bool UseSecondInput = UseSecondInput_;
  static constexpr bool UsePdl = UsePdl_;

  Type const* inPtr;
  Type const* inPtr2;
  TypeExpW const* expertWeightsPtr;
  TypeOut* outPtr;

  float* inDqSfsPtr = nullptr;
  float* outDqSfsPtr = nullptr;

  int32_t* expandedIdxToPermutedIdx;

  int32_t hiddenDim;
  int32_t hiddenDimPadded;
  int32_t numTokens;
  int32_t const* numActiveTokensPtr = nullptr;
  int32_t numExperts;
  int32_t topK;
  int32_t const* totalNumPaddedTokens;
  bool zeroRowsWithoutLocalExpert;

  static KernelParams setKernelParams(Data const& data) {
    KernelParams params;

    params.inPtr = (Type*)data.inPtr;
    params.inPtr2 = (Type*)data.inPtr2;
    params.expertWeightsPtr = (TypeExpW*)data.expertWeightsPtr;
    params.outPtr = (TypeOut*)data.outPtr;
    params.numActiveTokensPtr = data.numActiveTokensPtr;
    params.inDqSfsPtr = data.inDqSfsPtr;
    params.outDqSfsPtr = data.outDqSfsPtr;

    params.expandedIdxToPermutedIdx = data.expandedIdxToPermutedIdx;

    params.hiddenDim = data.hiddenDim;
    params.hiddenDimPadded = data.hiddenDimPadded;
    params.numTokens = data.numTokens;
    params.numExperts = data.numExperts;
    params.topK = data.topK;
    params.totalNumPaddedTokens = data.totalNumPaddedTokens;
    params.zeroRowsWithoutLocalExpert = data.mZeroRowsWithoutLocalExpert;

    return params;
  }
};

void run(Data const& data, void* stream);

////////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace finalize

////////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace moe::dev
