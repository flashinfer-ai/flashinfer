/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION. All rights reserved.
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

#include <cfloat>
#include <cstdint>
#include <cstring>
#include <cuda/std/bit>
#include <cuda/std/cfloat>
#include <iterator>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "../../exception.h"
#include "../../utils.cuh"
#include "../common.h"
#include "cuda_runtime_api.h"
#include "flashInferMetaInfo.h"
#include "fmhaReduction.h"
#include "fmhaRunnerParams.h"
#include "kernelParams.h"
#include "lse.cuh"

#ifdef TLLM_GEN_FMHA_CUBIN_PATH
static const std::string tllm_gen_fmha_cubin_path = std::string(TLLM_GEN_FMHA_CUBIN_PATH);
#else
static_assert(false, "TLLM_GEN_FMHA_CUBIN_PATH macro is not defined when compiling");
#endif

#ifdef TLLM_GEN_FMHA_METAINFO_HASH
static const std::string tllm_gen_fmha_metainfo_hash = std::string(TLLM_GEN_FMHA_METAINFO_HASH);
#else
static_assert(false, "TLLM_GEN_FMHA_METAINFO_HASH macro is not defined when compiling");
#endif

namespace flashinfer::trtllm_cubin_loader {
std::string getCubin(const std::string& kernelName, const std::string& sha256);
}  // namespace flashinfer::trtllm_cubin_loader
using flashinfer::trtllm_cubin_loader::getCubin;

// Check if two SM values are family/specific versions of the same architecture
// Returns true only if one is a family version and the other is a compatible specific version
constexpr bool isFamilySpecificSMPair(int sm1, int sm2) {
  if ((sm1 == kSM_100f && (sm2 == kSM_100 || sm2 == kSM_103 || sm2 == kSM_107)) ||
      (sm2 == kSM_100f && (sm1 == kSM_100 || sm1 == kSM_103 || sm1 == kSM_107))) {
    return true;
  }
  return false;
}

constexpr bool isSMCompatible(int gpuSM, int kernelSM) {
  if (gpuSM == kSM_103) {
    return kernelSM == kSM_100f || kernelSM == kSM_103;
  } else if (gpuSM == kSM_107) {
    return kernelSM == kSM_100f || kernelSM == kSM_107;
  } else if (gpuSM == kSM_100) {
    return kernelSM == kSM_100f || kernelSM == kSM_100;
  }

  return gpuSM == kernelSM;
}

////////////////////////////////////////////////////////////////////////////////////////////////////
class TllmGenFmhaKernel {
 public:
  static constexpr int kDynamicNumTokensPerPageThreshold = 128;
  static constexpr int kDynamicNumTokensPerPageKernelKey = 128;
  // Waves of CTAs for multi-CTA KV when one wave gives at most 2 splits. Keep <= 4: the separate
  // reduction kernel needs base CTAs <= 2 x SMs (runFmhaReduction in fmhaReduction.cu).
  static constexpr int kMaxNumWavesForKvSplit = 4;
  static_assert(kMaxNumWavesForKvSplit >= 1 && kMaxNumWavesForKvSplit <= 4);
  // Raised splits need enough mainloop work to amortize extra CTA waves and KV reduction.
  static constexpr int kMinKvTilesPerMultiWaveSplit = 24;
  // Mode 2 (wave fill): splits up to the largest CGA cluster, within this many waves. More than
  // 4 waves is fine here: base CTAs are at most the SM count whenever one wave gives a split.
  static constexpr int kMaxWaveFillKvSplits = 16;
  static constexpr int kMaxNumWavesForWaveFillKvSplit = 8;
  // Mode 2 above this one-wave split: the 4-wave split capped at 16.
  static constexpr int kMaxOneWaveSplitsForWaveFill = 8;
  // Mode 2 minimum attention window (from max_seq_len or the window size) per raised split.
  static constexpr int kMinKvTokensPerWaveFillSplit = 4096;
  // Max KV splits per CGA cluster, and the per-CTA KV length up to which clamping to it pays off.
  static constexpr int kMaxCgaSmemReductionCtasPerSeqKv = 16;
  static constexpr int kMaxSeqLenKvPerCtaForCgaClamp = 4096;

  // The parameters for launching the kernel.
  // maxNumCtasQ, maxNumCtasKv, numCtasX, numCtasY, numCtasZ, clusterDimX
  struct CtaLaunchParams {
    // The maximum number of CTAs in Q dimension.
    int mMaxNumCtasQ;
    // The maximum number of CTAs in Kv dimension.
    int mMaxNumCtasKv;
    // The number of CTAs in X dimension.
    int mNumCtasX;
    // The number of CTAs in Y dimension.
    int mNumCtasY;
    // The number of CTAs in Z dimension.
    int mNumCtasZ;
    // The cluster size in the X dimension.
    int mClusterDimX;
    // True if the multi-wave rule changed mMaxNumCtasKv from the one-wave rule.
    bool mMultiWaveKvSplit;
  };

 public:
  using KernelMeta = tensorrt_llm::kernels::TllmGenFmhaKernelMetaInfo;
  using RunnerParams = TllmGenFmhaRunnerParams;
  using SelectKernelParams = TllmGenSelectKernelParams;

  // Ctor.
  TllmGenFmhaKernel(KernelMeta const* pMetaStart, unsigned int nMetaCount, Data_type dtypeQ,
                    Data_type dtypeK, Data_type dtypeV, Data_type dtypeOut, unsigned int smArch,
                    int numEltsPerSageAttnBlkQ = 0, int numEltsPerSageAttnBlkK = 0,
                    int numEltsPerSageAttnBlkP = 0, int numEltsPerSageAttnBlkV = 0)
      : mDtypeQ(dtypeQ),
        mDtypeK(dtypeK),
        mDtypeV(dtypeV),
        mDtypeOut(dtypeOut),
        mNumEltsPerSageAttnBlkQ(numEltsPerSageAttnBlkQ),
        mNumEltsPerSageAttnBlkK(numEltsPerSageAttnBlkK),
        mNumEltsPerSageAttnBlkP(numEltsPerSageAttnBlkP),
        mNumEltsPerSageAttnBlkV(numEltsPerSageAttnBlkV),
        mKernelMeta(pMetaStart),
        mKernelMetaCount(nMetaCount),
        mSM(smArch),
        mMaxDeviceSmemSize(queryMaxDeviceSmemSize(smArch)) {}

  static constexpr unsigned int kSmemOptInThreshold = 48 * 1024;
  static constexpr unsigned int kRubinLegacySmemCap = 228 * 1024;
  static constexpr unsigned int kStaticSmemReserve = 1024;

  static bool isRubinOversized(unsigned int sm, unsigned int sharedMemBytes) {
    return sm == kSM_107 && (sharedMemBytes + kStaticSmemReserve > kRubinLegacySmemCap);
  }

  void setupKernelSmem(CUfunction func, KernelMeta const& kernelMeta) const {
    // CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE and the ALLOW_OVERSIZED enum value require
    // CUDA >= 13.4; CUDA 13.3 only ships the launch-attribute half of this API.
#if CUDA_VERSION >= 13040
    if (isRubinOversized(mSM, kernelMeta.mSharedMemBytes)) {
      cuErrCheck(cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE,
                                    CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY));
      return;
    }
#endif
    if (kernelMeta.mSharedMemBytes >= kSmemOptInThreshold) {
      cuErrCheck(cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                    kernelMeta.mSharedMemBytes));
    }
  }

  void appendOversizedSmemLaunchAttr(CUlaunchAttribute* launch_attribute,
                                     CUlaunchConfig& launch_config,
                                     KernelMeta const& kernelMeta) const {
#if CUDA_VERSION >= 13040
    if (isRubinOversized(mSM, kernelMeta.mSharedMemBytes)) {
      IKL_LOG_DEBUG(
          "TRTLLM-Gen launch info: using oversized shared memory for kernel %s (smem=%u bytes)",
          kernelMeta.mFuncName, kernelMeta.mSharedMemBytes);
      launch_attribute[launch_config.numAttrs].id = CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE;
      launch_attribute[launch_config.numAttrs].value.sharedMemoryMode =
          CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY;
      launch_config.numAttrs += 1;
    }
#endif
  }

  static unsigned int queryMaxDeviceSmemSize(unsigned int smArch) {
    CUdevice device;
    cuErrCheck(cuCtxGetDevice(&device));
    int smem_bytes = 0;
#if CUDA_VERSION >= 13040
    if (smArch == kSM_107) {
      cuErrCheck(cuDeviceGetAttribute(
          &smem_bytes, CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK, device));
      return static_cast<unsigned int>(smem_bytes);
    }
#endif
    cuErrCheck(cuDeviceGetAttribute(&smem_bytes,
                                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device));
    return static_cast<unsigned int>(smem_bytes);
  }

  void loadKernels() {
    for (unsigned int i = 0; i < mKernelMetaCount; ++i) {
      auto const& kernelMeta = mKernelMeta[i];
      IKL_LOG_DEBUG("Checking tllmgen attention kernel %s", kernelMeta.mFuncName);
      if (kernelMeta.mSharedMemBytes + kStaticSmemReserve > mMaxDeviceSmemSize) {
        continue;
      }
      if (isSMCompatible(mSM, kernelMeta.mSM) && kernelMeta.mDataTypeQ == mDtypeQ &&
          kernelMeta.mDataTypeK == mDtypeK && kernelMeta.mDataTypeV == mDtypeV &&
          kernelMeta.mDataTypeO == mDtypeOut &&
          kernelMeta.mNumEltsPerSageAttnBlkQ == mNumEltsPerSageAttnBlkQ &&
          kernelMeta.mNumEltsPerSageAttnBlkK == mNumEltsPerSageAttnBlkK &&
          kernelMeta.mNumEltsPerSageAttnBlkP == mNumEltsPerSageAttnBlkP &&
          kernelMeta.mNumEltsPerSageAttnBlkV == mNumEltsPerSageAttnBlkV) {
        // Store metadata for later use.
        IKL_LOG_DEBUG("Adding tllmgen attention kernel %s", kernelMeta.mFuncName);
        // Check for hash conflicts.
        uint64_t hash = hashID(kernelMeta);
        if (mKernelMetaMap.find(hash) != mKernelMetaMap.end()) {
          // The kernelMeta of the existing kernel.
          auto const& existingKernelMeta = mKernelMeta[mKernelMetaMap.at(hash)];
          FLASHINFER_CHECK(isFamilySpecificSMPair(existingKernelMeta.mSM, kernelMeta.mSM),
                           "Hash conflicts exist between %s and %s.", existingKernelMeta.mFuncName,
                           kernelMeta.mFuncName);

          // Prefer specific SM version over family version (replace if existing is family).
          if (existingKernelMeta.mSM == kSM_100f) {
            mKernelMetaMap[hash] = i;
          }
        } else {
          mKernelMetaMap[hash] = i;
        }
      }
    }
  }

  size_t getNumLoadedKernels() const { return mKernelMetaMap.size(); }

  inline int getBf16QFp8KvTransformMode(bool enablesKOnlyTransform,
                                        bool separateTransformedKv) const {
    FLASHINFER_CHECK(!(enablesKOnlyTransform && separateTransformedKv),
                     "BF16Q FP8KV transform mode cannot be both K-only and separate K/V.");
    if (enablesKOnlyTransform) {
      return static_cast<int>(Bf16QFp8KvTransformMode::KOnly);
    }
    if (separateTransformedKv) {
      return static_cast<int>(Bf16QFp8KvTransformMode::SeparateKv);
    }
    return static_cast<int>(Bf16QFp8KvTransformMode::Full);
  }

  inline bool isBf16QFp8KvGeneration() const {
    return mDtypeQ == DATA_TYPE_BF16 && mDtypeK == DATA_TYPE_E4M3 && mDtypeV == DATA_TYPE_E4M3 &&
           mDtypeOut == DATA_TYPE_BF16;
  }

  inline bool isNvFp4Kv() const { return mDtypeK == DATA_TYPE_E2M1 && mDtypeV == DATA_TYPE_E2M1; }

  inline bool supportsGqaGroupingTokensHeadsQ(SelectKernelParams const& selectKernelParams) const {
    // NVFP4 K/V is eligible independently of query/output dtype and workload shape.
    return mDtypeQ == mDtypeK || isNvFp4Kv() ||
           (isBf16QFp8KvGeneration() &&
            selectKernelParams.mBf16QFp8KvTransformMode != Bf16QFp8KvTransformMode::Full);
  }

  inline uint64_t hashID(int qkvLayout, int maskType, int kernelType, int scheduler,
                         int multiCtasKvMode, int headDimPerCtaV, int headDimQk, int headDimV,
                         int tileSizeQ, int tileSizeKv, int numTokensPerPage,
                         bool dynamicNumTokensPerPage, bool reuseSmemKForV, bool uses2CtaMma,
                         bool groupsTokensHeadsQ, int sparseMlaType, bool skipsSoftmax,
                         int bf16QFp8KvTransformMode, bool uses2QSlidingWindowKernel,
                         bool fp16Softmax, bool usesSpcompress, bool fusesDsv4InvRopeFp8Quant,
                         bool usesDsv4Ue8m0ScaleO) const {
    FLASHINFER_CHECK((headDimPerCtaV >= 32) && (headDimQk >= 32) && (headDimV >= 32) &&
                         (headDimPerCtaV <= 1024) && (headDimQk <= 1024) && (headDimV <= 1024),
                     "Expect (32 <= headDim <= 1024), got headDimPerCtaV=%d, headDimQk=%d, "
                     "headDimV=%d",
                     headDimPerCtaV, headDimQk, headDimV);
    // The numTokensPerPage must be 0 (unused for non-paged kernels) or power of 2.
    FLASHINFER_CHECK(numTokensPerPage == 0 || ((numTokensPerPage & (numTokensPerPage - 1)) == 0),
                     "The numTokensPerPage must be 0 or power of 2.");
    FLASHINFER_CHECK(tileSizeQ <= 128 && tileSizeKv <= 128,
                     "The tileSizeQ and tileSizeKv must be <= 128.");
    FLASHINFER_CHECK((tileSizeQ & (tileSizeQ - 1)) == 0 && (tileSizeKv & (tileSizeKv - 1)) == 0,
                     "The tileSizeQ and tileSizeKv must be power of 2.");
    FLASHINFER_CHECK(tileSizeKv == 64 || tileSizeKv == 128, "The tileSizeKv must be 64 or 128.");
    FLASHINFER_CHECK(sparseMlaType >= 0 && sparseMlaType <= 3,
                     "The sparse MLA type must fit in 2 bits.");
    FLASHINFER_CHECK(bf16QFp8KvTransformMode >= 0 && bf16QFp8KvTransformMode <= 2,
                     "The BF16Q FP8KV transform mode must fit in 2 bits.");
    FLASHINFER_CHECK(!usesDsv4Ue8m0ScaleO || fusesDsv4InvRopeFp8Quant,
                     "DSv4 UE8M0 output scales require the fused inverse-RoPE FP8 epilogue.");
    // The enum fields are packed tightly, so an out-of-range value would alias onto its neighbour
    // instead of producing a distinct key. Check them rather than trusting the exporter.
    uint64_t const numTokensPerPageLog2 =
        numTokensPerPage == 0 ? 0 : static_cast<uint64_t>(log2(numTokensPerPage));
    FLASHINFER_CHECK(qkvLayout >= 0 && qkvLayout < 4 && maskType >= 0 && maskType < 8 &&
                         kernelType >= 0 && kernelType < 8 && scheduler >= 0 && scheduler < 4 &&
                         multiCtasKvMode >= 0 && multiCtasKvMode < 4 &&
                         bf16QFp8KvTransformMode >= 0 && bf16QFp8KvTransformMode < 4 &&
                         numTokensPerPageLog2 < 16,
                     "Kernel attribute out of range for the hash key: qkvLayout=%d, maskType=%d, "
                     "kernelType=%d, tileScheduler=%d, multiCtasKvMode=%d, "
                     "bf16QFp8KvTransformMode=%d, numTokensPerPage=%d",
                     qkvLayout, maskType, kernelType, scheduler, multiCtasKvMode,
                     bf16QFp8KvTransformMode, numTokensPerPage);
    // Format of the hash key. The enum fields are packed to their actual width rather than a
    // round 4 bits, which is what makes room for fp16Softmax and usesSpcompress; the key is a
    // private lookup key (nothing persists it), so the layout can move as long as
    // hashID(KernelMeta) and hashFromRunnerParams() move with it.
    // Bit 0  - 1 : qkvLayout.
    // Bit 2  - 4 : maskType.
    // Bit 5  - 7 : kernelType.
    // Bit 8  - 9 : tileScheduler.
    // Bit 10 - 11: multiCtasKvMode.
    // Bit 12 - 19: (headDimPerCtaV >> 3).
    // Bit 20 - 27: (headDimQk >> 3).
    // Bit 28 - 35: (headDimV >> 3).
    // Bit 36 - 37: (tileSizeKv >> 6).
    // Bit 38 - 41: (log2(numTokensPerPage)).
    // Bit 42 - 44: (log2(tileSizeQ)).
    // Bit 45 - 45: reuseSmemKForV.
    // Bit 46 - 46: uses2CtaMma.
    // Bit 47 - 48: sparseMlaType (0=none, 1=static token sparse, 2=dynamic token sparse).
    // Bit 49 - 49: skipsSoftmax.
    // Bit 50 - 50: dynamicNumTokensPerPage.
    // Bit 51 - 52: BF16Q FP8KV transform mode (0=full, 1=K-only, 2=separate K/V).
    // Bit 53 - 53: groupsTokensHeadsQ.
    // Bit 54 - 54: uses2QSlidingWindowKernel (Keeps generation 2Qx1KV SlidingWindowCustom).
    // Bit 55 - 55: fp16Softmax.
    // Bit 56 - 56: usesSpcompress.
    // Bit 57 - 57: fusesDsv4InvRopeFp8Quant.
    // Bit 58 - 58: usesDsv4Ue8m0ScaleO.
    // Bit 59 - 63: unused.
    return (static_cast<uint64_t>(qkvLayout) << 0) | (static_cast<uint64_t>(maskType) << 2) |
           (static_cast<uint64_t>(kernelType) << 5) | (static_cast<uint64_t>(scheduler) << 8) |
           (static_cast<uint64_t>(multiCtasKvMode) << 10) |
           (static_cast<uint64_t>(headDimPerCtaV >> 3) << 12) |
           (static_cast<uint64_t>(headDimQk >> 3) << 20) |
           (static_cast<uint64_t>(headDimV >> 3) << 28) |
           (static_cast<uint64_t>(tileSizeKv >> 6) << 36) | (numTokensPerPageLog2 << 38) |
           (static_cast<uint64_t>(log2(tileSizeQ)) << 42) |
           (static_cast<uint64_t>(reuseSmemKForV) << 45) |
           (static_cast<uint64_t>(uses2CtaMma) << 46) |
           (static_cast<uint64_t>(sparseMlaType) << 47) |
           (static_cast<uint64_t>(skipsSoftmax) << 49) |
           (static_cast<uint64_t>(dynamicNumTokensPerPage) << 50) |
           (static_cast<uint64_t>(bf16QFp8KvTransformMode) << 51) |
           (static_cast<uint64_t>(groupsTokensHeadsQ) << 53) |
           (static_cast<uint64_t>(uses2QSlidingWindowKernel) << 54) |
           (static_cast<uint64_t>(fp16Softmax) << 55) |
           (static_cast<uint64_t>(usesSpcompress) << 56) |
           (static_cast<uint64_t>(fusesDsv4InvRopeFp8Quant) << 57) |
           (static_cast<uint64_t>(usesDsv4Ue8m0ScaleO) << 58);
  }

  inline bool is2QSlidingWindowKernel(KernelMeta const& kernelMeta) const {
    return kernelMeta.mKernelType == static_cast<int>(FmhaKernelType::KeepsMmaAbForGeneration) &&
           kernelMeta.mGroupsTokensHeadsQ && kernelMeta.mStepQ == 2 * kernelMeta.mTileSizeQ;
  }

  inline bool isDynamicNumTokensPerPageKernel(KernelMeta const& kernelMeta) const {
    return kernelMeta.mNumTokensPerPage == kDynamicNumTokensPerPageKernelKey &&
           std::strstr(kernelMeta.mFuncName, "P128") == nullptr;
  }

  uint64_t hashID(KernelMeta const& kernelMeta) const {
    // flashInferMetaInfo.h and the TRTLLM_GEN_FMHA cubins are distributed as one versioned
    // artifact. Requiring the semantic field names here intentionally makes a mismatched legacy
    // header fail at compile time instead of interpreting different metadata.
    return hashID(
        kernelMeta.mQkvLayout, kernelMeta.mMaskType, kernelMeta.mKernelType,
        kernelMeta.mTileScheduler, kernelMeta.mMultiCtasKvMode, kernelMeta.mHeadDimPerCtaV,
        kernelMeta.mHeadDimQk, kernelMeta.mHeadDimV, kernelMeta.mTileSizeQ, kernelMeta.mTileSizeKv,
        kernelMeta.mNumTokensPerPage, isDynamicNumTokensPerPageKernel(kernelMeta),
        kernelMeta.mReuseSmemKForV, kernelMeta.m2CtaMma, kernelMeta.mGroupsTokensHeadsQ,
        kernelMeta.mSparseAttn, kernelMeta.mSkipsSoftmaxWhenPossible,
        getBf16QFp8KvTransformMode(kernelMeta.mEnablesBf16QFp8KvKOnlyTransform,
                                   kernelMeta.mSeparateTransformedKv),
        is2QSlidingWindowKernel(kernelMeta), kernelMeta.mFp16Softmax, kernelMeta.mUsesSpcompress,
        kernelMeta.mFusesDsv4InvRopeFp8Quant, kernelMeta.mUsesDsv4Ue8m0ScaleO);
  }

  std::pair<bool, std::string> checkIfKernelExist(RunnerParams const& params) const {
    if (params.mHeadDimQk < 32 || params.mHeadDimQk > 1024 || (params.mHeadDimQk % 8) != 0 ||
        params.mHeadDimV < 32 || params.mHeadDimV > 1024 || (params.mHeadDimV % 8) != 0) {
      return std::make_pair(
          false, "Unsupported head dimensions (must be multiples of 8 in [32, 1024]): headDimQk=" +
                     std::to_string(params.mHeadDimQk) +
                     ", headDimV=" + std::to_string(params.mHeadDimV));
    }
    if (params.mNumHeadsQ <= 0 || params.mNumHeadsKv <= 0 ||
        (params.mNumHeadsQ % params.mNumHeadsKv) != 0) {
      return std::make_pair(false,
                            "numHeadsQ must be a positive multiple of numHeadsKv: numHeadsQ=" +
                                std::to_string(params.mNumHeadsQ) +
                                ", numHeadsKv=" + std::to_string(params.mNumHeadsKv));
    }
    if (isPagedKv(params.mQkvLayout) && !isSparseMla(params.mSparseMlaType)) {
      if (params.mNumTokensPerPage <= 0 ||
          (params.mNumTokensPerPage & (params.mNumTokensPerPage - 1)) != 0 ||
          (!useDynamicNumTokensPerPage(params) && params.mNumTokensPerPage >= (1 << 16))) {
        return std::make_pair(false, "Paged KV requires a power-of-2 numTokensPerPage, got " +
                                         std::to_string(params.mNumTokensPerPage));
      }
    }
    if (isGenerationKernel(params.mKernelType) && isMlaGenKernel(params)) {
      int const hqPerKv = params.mNumHeadsQPerKv;
      if (hqPerKv > 64 && hqPerKv < 128 && (hqPerKv & (hqPerKv - 1)) != 0) {
        return std::make_pair(false, "Non-power-of-two MLA numHeadsQPerKv must be <= 64, got " +
                                         std::to_string(hqPerKv));
      }
      if (!isSparseMla(params.mSparseMlaType) &&
          !((params.mLeftSlidingWindow == -1 ||
             params.mMaxSeqLenKv <= params.mLeftSlidingWindow + 1) &&
            params.mRightSlidingWindow <= 0 && params.mChunkedAttentionSize == 0)) {
        return std::make_pair(
            false,
            "TRTLLM-GEN MLA generation requires a window that covers the whole KV sequence.");
      }
    }
    // The selectKernelParams that might be updated.
    SelectKernelParams selectKernelParams{params};
    // Select the kernel.
    selectKernel(params, selectKernelParams);
    // Hash the runner params.
    auto [hashId, info] = hashFromRunnerParams(params, selectKernelParams);
    auto const findMetaIter = mKernelMetaMap.find(hashId);
    if (findMetaIter == mKernelMetaMap.end()) {
      return std::make_pair(false, info);
    }
    auto const& kernelMeta = mKernelMeta[findMetaIter->second];
    int const numHeadsPerCta =
        kernelMeta.mGroupsHeadsQ ? std::min(params.mNumHeadsQPerKv, kernelMeta.mStepQ) : 1;
    if ((params.mNumHeadsQ % numHeadsPerCta) != 0) {
      return std::make_pair(false, "numHeadsQ (" + std::to_string(params.mNumHeadsQ) +
                                       ") is not divisible by numHeadsPerCta (" +
                                       std::to_string(numHeadsPerCta) + "): " + info);
    }
    if ((kernelMeta.mHeadDimV % selectKernelParams.mHeadDimPerCtaV) != 0) {
      return std::make_pair(false, "headDimV (" + std::to_string(kernelMeta.mHeadDimV) +
                                       ") is not divisible by headDimPerCtaV (" +
                                       std::to_string(selectKernelParams.mHeadDimPerCtaV) +
                                       "): " + info);
    }
    return std::make_pair(true, info);
  }

  // Planning-only query for dense MLA. This is the first kernel selected by run(), whose
  // head divisibility check precedes every reselection trigger. Passing this check does not
  // certify later launch conditions. Read registry metadata without loading a cubin.
  int getMlaInitialHeadDivisor(RunnerParams const& params) const {
    FLASHINFER_CHECK(isGenerationKernel(params.mKernelType) && isMlaGenKernel(params) &&
                         !isSparseMla(params.mSparseMlaType),
                     "The MLA head-divisibility query requires dense MLA generation.");
    SelectKernelParams selectKernelParams{params};
    selectKernel(params, selectKernelParams);
    auto const [hashId, info] = hashFromRunnerParams(params, selectKernelParams);
    auto const found = mKernelMetaMap.find(hashId);
    FLASHINFER_CHECK(found != mKernelMetaMap.end(), "Trtllm-gen kernels not found: " + info);
    auto const& kernelMeta = mKernelMeta[found->second];
    return kernelMeta.mGroupsHeadsQ ? std::min(params.mNumHeadsQPerKv, kernelMeta.mStepQ) : 1;
  }

  // start here
  void run(RunnerParams const& params) const {
    // Opt-in multi-wave KV split, FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT (see
    // multiWaveKvSplitMode). Enable it for long contexts, decode batches near the SM count, and
    // CUDA graphs captured with a large max_seq_len. Raised splits retain a minimum mainloop
    // length, using the effective attention window and the selected kernel's KV step. The split
    // cannot see device-side KV lengths, so a loose bound can still oversplit short requests.
    // If it cannot launch, select again from a fresh state with the one-wave rule (the stock path).
    bool const allowMultiWaveKvSplit =
        multiWaveKvSplitMode() != 0 && params.mMultiCtasKvScratchBytes > 0;
    if (!allowMultiWaveKvSplit || !tryRun(params, /*allowMultiWaveKvSplit=*/true)) {
      tryRun(params, /*allowMultiWaveKvSplit=*/false);
    }
  }

 private:
  // FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT, read once: "1" = up to 4 waves when one wave gives
  // <= 2 splits and enough mainloop work, "2" = wave fill for one-wave splits 1..15; anything
  // else keeps the stock rule.
  static int multiWaveKvSplitMode() {
    static int const mode = [] {
      char const* env = std::getenv("FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT");
      if (env == nullptr || env[0] == '\0' || env[1] != '\0') return 0;
      return env[0] == '1' ? 1 : env[0] == '2' ? 2 : 0;
    }();
    return mode;
  }

  // One kernel selection and launch; all selection state is built here. Returns false before any
  // launch only if a multi-wave split cannot launch; with allowMultiWaveKvSplit false it launches.
  bool tryRun(RunnerParams const& params, bool allowMultiWaveKvSplit) const {
    SelectKernelParams selectKernelParams{params};
    CtaLaunchParams ctaLaunchParams{};

    // Kernel selection loop (bounded). Each pass may update selectKernelParams (e.g. switch
    // MultiCtasKvMode to Disabled, upgrade to CgaSmemReduction, or reduce headDimPerCtaV) and
    // request a re-select via mSelectNewKernel. Each trigger fires at most once, so the sequence
    // converges in at most kMaxKernelSelectionPasses passes.
    static constexpr int kMaxKernelSelectionPasses = 4;
    CUfunction func{};
    KernelMeta kernelMeta{};
    for (int pass = 0; pass < kMaxKernelSelectionPasses; ++pass) {
      selectKernel(params, selectKernelParams);
      std::tie(func, kernelMeta) = loadKernel(params, selectKernelParams);
      computeCtaAndClusterConfig(ctaLaunchParams, params, kernelMeta, selectKernelParams,
                                 allowMultiWaveKvSplit);
      if (!selectKernelParams.mSelectNewKernel) {
        break;
      }
      FLASHINFER_CHECK(pass + 1 < kMaxKernelSelectionPasses,
                       "trtllm-gen kernel selection did not converge in %d passes.",
                       kMaxKernelSelectionPasses);
    }

    int32_t totalNumCtas = 0;
    if (!fitsMultiCtasKvScratch(params, kernelMeta, ctaLaunchParams, allowMultiWaveKvSplit,
                                totalNumCtas)) {
      return false;
    }

    // Prepare the kernel parameters.
    auto kernelParams =
        KernelParams::setKernelParams(params, kernelMeta, ctaLaunchParams.mMaxNumCtasQ,
                                      ctaLaunchParams.mMaxNumCtasKv, totalNumCtas);

    // Override SageAttention parameters.
    auto sageParamEncode = [](int blockSize) -> int32_t {
      FLASHINFER_CHECK((blockSize & (blockSize - 1)) == 0,
                       "SageAttention block size must be a power of 2.");
      return blockSize == 0 ? 0 : cuda::std::countr_zero(static_cast<unsigned int>(blockSize));
    };
    kernelParams.ptrSageAttnSfsQ = params.ptrSageAttnSfsQ;
    kernelParams.ptrSageAttnSfsK = params.ptrSageAttnSfsK;
    kernelParams.ptrSageAttnSfsP = params.ptrSageAttnSfsP;
    kernelParams.ptrSageAttnSfsV = params.ptrSageAttnSfsV;
    kernelParams.mLogNumEltsPerSageAttnBlkQ = sageParamEncode(kernelMeta.mNumEltsPerSageAttnBlkQ);
    kernelParams.mLogNumEltsPerSageAttnBlkK = sageParamEncode(kernelMeta.mNumEltsPerSageAttnBlkK);
    kernelParams.mLogNumEltsPerSageAttnBlkP = sageParamEncode(kernelMeta.mNumEltsPerSageAttnBlkP);
    kernelParams.mLogNumEltsPerSageAttnBlkV = sageParamEncode(kernelMeta.mNumEltsPerSageAttnBlkV);

    void* kernelParamsList[] = {&kernelParams};
    CUlaunchAttribute launch_attribute[4] = {};
    CUlaunchConfig launch_config{};
    buildLaunchConfig(launch_config, launch_attribute, kernelMeta, ctaLaunchParams, params);

    // Debug info.
    IKL_LOG_DEBUG(
        "TRTLLM-Gen launch info (in TllmGenFmhaKernel %s, %s, %s, %s, %d): kernelName = %s",
        toStr(mDtypeQ), toStr(mDtypeK), toStr(mDtypeV), toStr(mDtypeOut), mSM,
        kernelMeta.mFuncName);
    IKL_LOG_DEBUG(
        "TRTLLM-Gen launch info: maxSeqLenQ = %d, "
        "maxSeqLenKv = %d, "
        "numHeadsQ = %d, "
        "numHeadsKv = %d, batchSize = %d, kernelType = %d",
        params.mMaxSeqLenQ, params.mMaxSeqLenKv, params.mNumHeadsQ, params.mNumHeadsKv,
        params.mBatchSize, static_cast<int>(params.mKernelType));
    IKL_LOG_DEBUG(
        "TRTLLM-Gen launch info: numCtasX = %d, numCtasY = %d, numCtasZ = %d, clusterDimX = %d",
        ctaLaunchParams.mNumCtasX, ctaLaunchParams.mNumCtasY, ctaLaunchParams.mNumCtasZ,
        ctaLaunchParams.mClusterDimX);

    setNonPortableClusterIfNeeded(func, ctaLaunchParams);

    // Force GmemReduction if CgaSmemReduction would need more than one wave (cluster occupancy
    // limit). TODO: find a better heuristic of using CgaSmemReduction.
    if (isCgaSmemReduction(selectKernelParams.mMultiCtasKvMode)) {
      int maxActiveClusters = 1;
      cuErrCheck(cuOccupancyMaxActiveClusters(&maxActiveClusters, func, &launch_config));
      if (maxActiveClusters * ctaLaunchParams.mClusterDimX <
          ctaLaunchParams.mNumCtasX * ctaLaunchParams.mNumCtasY * ctaLaunchParams.mNumCtasZ) {
        selectKernelParams.mForceGmemReduction = true;
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::GmemReduction;
        selectKernel(params, selectKernelParams);
        std::tie(func, kernelMeta) = loadKernel(params, selectKernelParams);
        computeCtaAndClusterConfig(ctaLaunchParams, params, kernelMeta, selectKernelParams,
                                   allowMultiWaveKvSplit);
        if (allowMultiWaveKvSplit && selectKernelParams.mSelectNewKernel) {
          return false;
        }
        FLASHINFER_CHECK(!selectKernelParams.mSelectNewKernel,
                         "trtllm-gen kernel selection did not converge after CgaSmemReduction "
                         "fallback to GmemReduction.");
        if (!fitsMultiCtasKvScratch(params, kernelMeta, ctaLaunchParams, allowMultiWaveKvSplit,
                                    totalNumCtas)) {
          return false;
        }
        // Rebuild kernelParams: setKernelParams uses kernelMeta (TMA descriptors, tile shapes)
        // which changed when switching from CgaSmemReduction to GmemReduction kernel.
        kernelParams =
            KernelParams::setKernelParams(params, kernelMeta, ctaLaunchParams.mMaxNumCtasQ,
                                          ctaLaunchParams.mMaxNumCtasKv, totalNumCtas);
        buildLaunchConfig(launch_config, launch_attribute, kernelMeta, ctaLaunchParams, params);
        setNonPortableClusterIfNeeded(func, ctaLaunchParams);
      }
    }

    IKL_LOG_DEBUG(
        "TRTLLM-Gen final launch: kernelName = %s, multiCtasKvMode = %d, numCtasX = %d, "
        "numCtasY = %d, numCtasZ = %d",
        kernelMeta.mFuncName, static_cast<int>(selectKernelParams.mMultiCtasKvMode),
        ctaLaunchParams.mNumCtasX, ctaLaunchParams.mNumCtasY, ctaLaunchParams.mNumCtasZ);
    cuErrCheck(cuLaunchKernelEx(&launch_config, func, kernelParamsList, nullptr));

    // Run the separate reduction kernel if needed.
    tensorrt_llm::kernels::runFmhaReduction(kernelMeta, kernelParams, params.mMultiProcessorCount,
                                            params.enable_pdl, params.stream);

    if (params.lsePtr != nullptr) {
      FLASHINFER_CUDA_CHECK(
          flashinfer::ComputeLSEFromMD(params.softmaxStatsPtr, params.lsePtr, params.mSumOfSeqLensQ,
                                       params.mNumHeadsQ, params.lseStrideTokens, params.lseScale,
                                       params.lseStrideHeads, params.enable_pdl, params.stream));
    }
    return true;
  }

  // Checks that the split-KV partials fit in the scratch. Partial stats are max(SMs, CTAs) x stepQ
  // float2 for a multi-wave split and SMs x stepQ float2 for the stock split (the stock layout of
  // setKernelParams), and partial O is CTAs x stepQ x headDimPerCtaV (x2 for 2CtaMma) elements of
  // 2 bytes (fmhaReduction.cu). The scratch capacity is taken after the LSE buffer and alignment,
  // so they are not subtracted here. Products are checked in 64 bits before any narrowing.
  // totalNumCtas is the CTA count to size the partial stats for: 0 (stock layout) unless the
  // multi-wave rule changed the split. A split that does not fit returns false while
  // allowMultiWaveKvSplit is set, so run() selects again with the stock rule. The stock split
  // writes partials only with a GMEM reduction; the scratch is the rest of the workspace buffer,
  // so a stock split that does not fit raises.
  bool fitsMultiCtasKvScratch(RunnerParams const& params, KernelMeta const& kernelMeta,
                              CtaLaunchParams const& ctaLaunchParams, bool allowMultiWaveKvSplit,
                              int32_t& totalNumCtas) const {
    totalNumCtas = 0;
    bool const multiWave = ctaLaunchParams.mMultiWaveKvSplit;
    auto const multiCtasKvMode = static_cast<MultiCtasKvMode>(kernelMeta.mMultiCtasKvMode);
    if (!multiWave && !isGmemReduction(multiCtasKvMode) &&
        !isGmemReductionWithSeparateKernel(multiCtasKvMode)) {
      return true;
    }
    // acc *= x; false on int64 overflow. Written without __builtin_mul_overflow, which
    // MSVC does not provide; the operands are non-negative counts.
    auto const mulTo = [](int64_t& acc, int64_t x) {
      if (acc < 0 || x < 0 || (x != 0 && acc > INT64_MAX / x)) {
        return false;
      }
      acc *= x;
      return true;
    };
    // bytes stays -1 if a product overflows int64.
    int64_t numCtas = ctaLaunchParams.mNumCtasX;
    int64_t bytes = -1;
    if (mulTo(numCtas, ctaLaunchParams.mNumCtasY) && mulTo(numCtas, ctaLaunchParams.mNumCtasZ) &&
        numCtas <= INT32_MAX) {
      int64_t statsBytes = multiWave ? std::max<int64_t>(params.mMultiProcessorCount, numCtas)
                                     : params.mMultiProcessorCount;
      int64_t partialOBytes = numCtas;
      if (mulTo(statsBytes, kernelMeta.mStepQ) && mulTo(statsBytes, sizeof(float2)) &&
          mulTo(partialOBytes, kernelMeta.mStepQ) &&
          mulTo(partialOBytes, kernelMeta.mHeadDimPerCtaV) &&
          mulTo(partialOBytes, kernelMeta.m2CtaMma ? 2 : 1) &&
          mulTo(partialOBytes, /*bytesPerPartialElt=*/2) &&
          statsBytes <= INT64_MAX - partialOBytes) {
        bytes = statsBytes + partialOBytes;
      }
    }
    bool const fits = bytes >= 0 && static_cast<uint64_t>(bytes) <= params.mMultiCtasKvScratchBytes;
    if (!multiWave) {
      if (!fits && !allowMultiWaveKvSplit) {
        std::ostringstream oss;
        oss << "Buffer overflow when allocating memory for trtllm_gen_scratch_workspace (the "
               "split-KV partials of "
            << numCtas << " CTAs) with size " << bytes << ", but only "
            << params.mMultiCtasKvScratchBytes
            << " bytes available in AlignedAllocator. Increase the workspace buffer size.";
        FLASHINFER_ERROR(oss.str());
      }
      return fits;
    }
    if (!fits) {
      return false;
    }
    totalNumCtas = static_cast<int32_t>(numCtas);
    return true;
  }

  // Fill a CUlaunchConfig and its associated attribute array from the current kernel and CTA
  // params. The caller owns the storage for launch_attribute (must be an array of at least 3
  // elements) and is responsible for ensuring it outlives launch_config.
  void buildLaunchConfig(CUlaunchConfig& launch_config, CUlaunchAttribute* launch_attribute,
                         KernelMeta const& kernelMeta, CtaLaunchParams const& ctaLaunchParams,
                         RunnerParams const& params) const {
    launch_config.blockDimX = kernelMeta.mThreadsPerCTA;
    launch_config.blockDimY = 1;
    launch_config.blockDimZ = 1;
    launch_config.gridDimX = ctaLaunchParams.mNumCtasX;
    launch_config.gridDimY = ctaLaunchParams.mNumCtasY;
    launch_config.gridDimZ = ctaLaunchParams.mNumCtasZ;
    launch_config.hStream = params.stream;
    launch_config.sharedMemBytes = kernelMeta.mSharedMemBytes;
    launch_attribute[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    launch_attribute[0].value.clusterDim.x = ctaLaunchParams.mClusterDimX;
    launch_attribute[0].value.clusterDim.y = 1;
    launch_attribute[0].value.clusterDim.z = 1;
    launch_attribute[1].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE;
    launch_attribute[1].value.clusterSchedulingPolicyPreference =
        ctaLaunchParams.mClusterDimX > 1 ? CU_CLUSTER_SCHEDULING_POLICY_SPREAD
                                         : CU_CLUSTER_SCHEDULING_POLICY_DEFAULT;
    launch_attribute[2].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    launch_attribute[2].value.programmaticStreamSerializationAllowed = params.enable_pdl;
    launch_config.attrs = launch_attribute;
    launch_config.numAttrs = 3;
    appendOversizedSmemLaunchAttr(launch_attribute, launch_config, kernelMeta);
  }

  // Enable non-portable cluster sizes when clusterDimX exceeds the portable limit of 8.
  void setNonPortableClusterIfNeeded(CUfunction func,
                                     CtaLaunchParams const& ctaLaunchParams) const {
    if (ctaLaunchParams.mClusterDimX > 8) {
      cuErrCheck(cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                                    1  // Enable non-portable cluster sizes
                                    ));
    }
  }

  // Is it MLA generation kernel ?
  inline bool isMlaGenKernel(RunnerParams const& params) const { return params.isMla(); }

  inline bool useDynamicNumTokensPerPage(RunnerParams const& params) const {
    return isPagedKv(params.mQkvLayout) && !isSparseMla(params.mSparseMlaType) &&
           params.mHeadDimQk == params.mHeadDimV &&
           params.mNumTokensPerPage >= kDynamicNumTokensPerPageThreshold;
  }

  void selectNumTokensPerPage(RunnerParams const& params,
                              SelectKernelParams& selectKernelParams) const {
    selectKernelParams.mDynamicNumTokensPerPage = false;
    if (isSparseMla(params.mSparseMlaType)) {
      // SparseMla kernels use a fixed numTokensPerPage = 1.
      selectKernelParams.mNumTokensPerPage = 1;
    } else if (!isPagedKv(params.mQkvLayout)) {
      // NumTokensPerPage is set to 0 when not selecting pagedKv-layout kernels.
      selectKernelParams.mNumTokensPerPage = 0;
    } else if (useDynamicNumTokensPerPage(params)) {
      FLASHINFER_CHECK((params.mNumTokensPerPage & (params.mNumTokensPerPage - 1)) == 0,
                       "Dynamic numTokensPerPage requires a power-of-2 page size, got %d.",
                       params.mNumTokensPerPage);
      selectKernelParams.mDynamicNumTokensPerPage = true;
      selectKernelParams.mNumTokensPerPage = kDynamicNumTokensPerPageKernelKey;
    } else {
      selectKernelParams.mNumTokensPerPage = params.mNumTokensPerPage;
    }
  }

  bool hasCgaSmemReductionKernel(RunnerParams const& params,
                                 SelectKernelParams selectKernelParams) const {
    selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::CgaSmemReduction;
    auto const hashId = hashFromRunnerParams(params, selectKernelParams).first;
    return mKernelMetaMap.find(hashId) != mKernelMetaMap.end();
  }

  // Compute the number of CTAs in X, Y and Z dimension and the cluster size in the X dimension.
  // allowMultiWaveKvSplit is false for the tile-search probes, so the tile choice is stock.
  void computeCtaAndClusterConfig(CtaLaunchParams& ctaLaunchParams, RunnerParams const& params,
                                  KernelMeta const& kernelMeta,
                                  SelectKernelParams& selectKernelParams,
                                  bool allowMultiWaveKvSplit = false) const {
    bool isDsv3MinLatencyMode = params.mBatchSize == 1 && params.mMaxSeqLenQ >= 1 &&
                                params.mMaxSeqLenQ <= 16 && params.mHeadDimQk == 576 &&
                                params.mHeadDimV == 512;
    // Do we need to select a new kernel ?
    selectKernelParams.mSelectNewKernel = false;
    // Set below only if the multi-wave rule changes numCtasPerSeqKv.
    ctaLaunchParams.mMultiWaveKvSplit = false;

    // The number of Ctas per Q sequence.
    int numCtasPerSeqQ = (params.mMaxSeqLenQ + kernelMeta.mStepQ - 1) / kernelMeta.mStepQ;
    // The generation-phase kernels might need to group both tokensQ and headsQ into one CTA.
    if (params.mMaxSeqLenQ > 1 && !isContextKernel(params.mKernelType)) {
      // Each CTA handles one tokenQ by default for spec-decoding generation kernel.
      if (!kernelMeta.mGroupsTokensHeadsQ) {
        numCtasPerSeqQ = params.mMaxSeqLenQ;
      } else {
        // Compute numTokensPerCtaQ where each CTA must process complete numGroupedHeadsQ.
        // Note that each CTA must process complete numHeadsQPerKv.
        int numTokensPerCtaQ = std::max(1, kernelMeta.mStepQ / params.mNumHeadsQPerKv);
        // Group both headsQ and tokensQ into one CTA.
        numCtasPerSeqQ = flashinfer::ceil_div(params.mMaxSeqLenQ, numTokensPerCtaQ);
      }
    }

    // Compute the grid dimension Y.
    int numHeadsPerCta =
        kernelMeta.mGroupsHeadsQ ? std::min(params.mNumHeadsQPerKv, kernelMeta.mStepQ) : 1;
    int numCtasForAllHeadsQ = params.mNumHeadsQ / numHeadsPerCta;
    FLASHINFER_CHECK(numHeadsPerCta * numCtasForAllHeadsQ == params.mNumHeadsQ,
                     "The numHeadsQ/numHeadsKv is not supported.");
    // Take the number of headDim CTAs.
    FLASHINFER_CHECK(kernelMeta.mHeadDimV % selectKernelParams.mHeadDimPerCtaV == 0,
                     "The headDimPerCtaV is not supported.");
    int numCtasPerHeadDim = kernelMeta.mHeadDimV / selectKernelParams.mHeadDimPerCtaV;
    // Compute the current numCtasX.
    int numCtasX = numCtasPerSeqQ;
    // Update the numCtasY.
    int numCtasY = numCtasForAllHeadsQ * numCtasPerHeadDim;
    // Compute the grid dimension Z.
    int numCtasZ = params.mBatchSize;
    // The 2CtaMma kernels will use 2 Ctas in the x dimension (only used by MLA generation kernels)
    // for heads, so numCtasPerHeadDim and numCtasForAllHeadsQ will be handled by the 2Ctas in the x
    // dimension.
    if (isMlaGenKernel(params) && selectKernelParams.mUses2CtaMma) {
      FLASHINFER_CHECK(numCtasForAllHeadsQ == 2 && numCtasPerHeadDim == 2,
                       "Internal error: numCtasPerHeadDim should be 2.");
      numCtasX *= 2;
      numCtasY /= (numCtasForAllHeadsQ * numCtasPerHeadDim);
    }

    // First split the seqLenKv into multiple CTAs if the utilization is not full.
    // The number of Ctas per KV sequence.
    int numCtasPerSeqKv = 1;
    // Consider the multiCtasKvMode for better GPU utilization.
    if (isMultiCtasKvEnabled(selectKernelParams.mMultiCtasKvMode)) {
      // The maximum attention window (the maximum number of tokensKv that will be attended to).
      int maxAttentionWindow{params.mMaxSeqLenKv};
      // The sparseMla only selects topK tokensKv.
      if (isSparseMla(params.mSparseMlaType)) {
        maxAttentionWindow = std::min(params.mMaxSeqLenKv, params.mSparseMlaTopK);
      }
      // Some of the tilesKv will be skipped if the sliding window attention or chunked attention is
      // used.
      if (isSlidingOrChunkedCausalMask(selectKernelParams.mMaskType)) {
        if (params.mChunkedAttentionSize > 0) {
          maxAttentionWindow = std::min(params.mMaxSeqLenKv, params.mChunkedAttentionSize);
        } else {
          FLASHINFER_CHECK(params.mLeftSlidingWindow >= 0 && params.mRightSlidingWindow >= 0,
                           "Sliding-window attention requires both window bounds to be >= 0 when "
                           "chunked attention is disabled.");
          // Consider that the first tileKv might contain tokensKv that is out of the attention
          // window.
          maxAttentionWindow =
              std::min(params.mMaxSeqLenKv, params.mLeftSlidingWindow + params.mRightSlidingWindow +
                                                1 + kernelMeta.mStepKv - 1);
        }
      }

      // The maximum number Ctas per Kv sequence, which makes sure that each CtaKv has work to do.
      // The factor of 2 is applied here to ensure the reduction overhead does not outweigh the
      // benefits of a shorter mainloop.
      int const maxNumCtasPerSeqKv =
          (maxAttentionWindow + 2 * kernelMeta.mStepKv - 1) / (2 * kernelMeta.mStepKv);
      int tunedMaxNumCtasPerSeqKv = maxNumCtasPerSeqKv;
      // Cap BF16Q+FP8KV separate-transform splits so the runtime key selects
      // CGA reduction when the smaller split is expected.
      if (isBf16QFp8KvGeneration() &&
          selectKernelParams.mBf16QFp8KvTransformMode == Bf16QFp8KvTransformMode::SeparateKv &&
          isSwapsMmaAbForGenerationKernel(selectKernelParams.mKernelType) &&
          !isGmemReductionWithSeparateKernel(selectKernelParams.mMultiCtasKvMode) &&
          params.mHeadDimV < 512) {
        int const clusterDimX = selectKernelParams.mUses2CtaMma ? 2 : 1;
        int const maxKvSplitsPerCgaCluster = 16 / clusterDimX;
        if (maxNumCtasPerSeqKv <= numCtasForAllHeadsQ * maxKvSplitsPerCgaCluster) {
          int const launchedClusters =
              flashinfer::ceil_div(numCtasX, clusterDimX) * numCtasY * numCtasZ;
          int const residentSplitBudget = std::max(
              4, flashinfer::ceil_div(params.mMultiProcessorCount * 13 / 20, launchedClusters));
          int const targetMaxNumCtasPerSeqKv =
              std::min(maxNumCtasPerSeqKv, std::min(maxKvSplitsPerCgaCluster, residentSplitBudget));
          if (targetMaxNumCtasPerSeqKv > 1 && targetMaxNumCtasPerSeqKv < maxNumCtasPerSeqKv) {
            int const targetTileSizePerCtaKv =
                isSlidingOrChunkedCausalMask(selectKernelParams.mMaskType) &&
                        params.mLeftSlidingWindow >= 0
                    ? flashinfer::ceil_div(params.mLeftSlidingWindow + 1,
                                           targetMaxNumCtasPerSeqKv - 1)
                    : flashinfer::ceil_div(maxAttentionWindow, targetMaxNumCtasPerSeqKv);
            if (targetTileSizePerCtaKv <= 1024) {
              tunedMaxNumCtasPerSeqKv = targetMaxNumCtasPerSeqKv;
            }
          }
        }
      }
      // Compute numCtasPerSeqKv. One wave leaves SMs idle when it gives few splits, so use more
      // waves: shorter CTAs also balance mixed KV lengths. Not for MLA (own rules). Base CTAs
      // must not exceed the counters the launcher allocates: round_up(max(B x Hq, SMs), 8).
      int64_t const baseNumCtas = static_cast<int64_t>(numCtasX) * numCtasY * numCtasZ;
      int64_t const oneWaveSplits = params.mMultiProcessorCount / baseNumCtas;
      int64_t const numCounters = std::max<int64_t>(
          static_cast<int64_t>(params.mBatchSize) * params.mNumHeadsQ, params.mMultiProcessorCount);
      bool const multiWaveAllowed = allowMultiWaveKvSplit && !isMlaGenKernel(params) &&
                                    baseNumCtas <= (numCounters + 7) / 8 * 8;
      bool const waveFill = multiWaveAllowed && multiWaveKvSplitMode() == 2 && oneWaveSplits >= 1 &&
                            oneWaveSplits < kMaxWaveFillKvSplits;
      bool const multiWave = multiWaveAllowed && !waveFill && oneWaveSplits <= 2;
      int64_t const numWaves = multiWave ? kMaxNumWavesForKvSplit : 1;
      int32_t const oneWaveNumCtasPerSeqKv = static_cast<int32_t>(
          std::min<int64_t>(tunedMaxNumCtasPerSeqKv, std::max<int64_t>(1, oneWaveSplits)));
      int64_t multiWaveNumCtasPerSeqKv = std::min<int64_t>(
          tunedMaxNumCtasPerSeqKv,
          std::max<int64_t>(1, numWaves * params.mMultiProcessorCount / baseNumCtas));
      if (multiWave) {
        // Use the effective window and this kernel's KV step, not the history capacity alone.
        // Cap only the opt-in increase; the stock split remains valid for shorter mainloops.
        int64_t const maxSplitsForMainloop =
            maxAttentionWindow /
            (static_cast<int64_t>(kMinKvTilesPerMultiWaveSplit) * kernelMeta.mStepKv);
        int64_t const cappedSplits = std::max<int64_t>(
            oneWaveNumCtasPerSeqKv, std::min(multiWaveNumCtasPerSeqKv, maxSplitsForMainloop));
        if (cappedSplits < multiWaveNumCtasPerSeqKv && cappedSplits > oneWaveNumCtasPerSeqKv) {
          // A mainloop-limited grid may leave a mostly empty last wave. Use a partial increase
          // only when its CTA slots are better utilized than the stock split's.
          int64_t const stockWaves =
              flashinfer::ceil_div(baseNumCtas * oneWaveNumCtasPerSeqKv,
                                   static_cast<int64_t>(params.mMultiProcessorCount));
          int64_t const cappedWaves = flashinfer::ceil_div(
              baseNumCtas * cappedSplits, static_cast<int64_t>(params.mMultiProcessorCount));
          multiWaveNumCtasPerSeqKv =
              cappedSplits * stockWaves > oneWaveNumCtasPerSeqKv * cappedWaves
                  ? cappedSplits
                  : oneWaveNumCtasPerSeqKv;
        } else {
          multiWaveNumCtasPerSeqKv = cappedSplits;
        }
      }
      if (waveFill) {
        int64_t const sm = params.mMultiProcessorCount;
        int64_t const window = maxAttentionWindow;
        int64_t const maxSplits = std::min<int64_t>(tunedMaxNumCtasPerSeqKv, kMaxWaveFillKvSplits);
        multiWaveNumCtasPerSeqKv = oneWaveNumCtasPerSeqKv;
        if (oneWaveSplits > kMaxOneWaveSplitsForWaveFill) {
          int64_t const splits =
              std::min<int64_t>(maxSplits, kMaxNumWavesForKvSplit * sm / baseNumCtas);
          if (splits > oneWaveNumCtasPerSeqKv &&
              flashinfer::ceil_div(window, splits) >= kMinKvTokensPerWaveFillSplit) {
            multiWaveNumCtasPerSeqKv = splits;
          }
        } else {
          // A nearly empty last wave costs a full wave when KV lengths are similar: take the
          // largest split whose fill (CTAs / CTA slots of its waves) is >= 4/5 of the fullest's.
          auto slots = [&](int64_t splits) {
            return flashinfer::ceil_div(baseNumCtas * splits, sm) * sm;
          };
          int64_t lastSplits = oneWaveNumCtasPerSeqKv;
          int64_t fullest = oneWaveNumCtasPerSeqKv;
          for (int64_t splits = lastSplits + 1;
               splits <= maxSplits && baseNumCtas * splits <= kMaxNumWavesForWaveFillKvSplit * sm &&
               flashinfer::ceil_div(window, splits) >= kMinKvTokensPerWaveFillSplit;
               ++splits) {
            lastSplits = splits;
            if (splits * slots(fullest) > fullest * slots(splits)) fullest = splits;
          }
          for (int64_t splits = lastSplits; splits > oneWaveNumCtasPerSeqKv; --splits) {
            if (5 * splits * slots(fullest) >= 4 * fullest * slots(splits)) {
              multiWaveNumCtasPerSeqKv = splits;
              break;
            }
          }
        }
      }
      // The grid must fit in int32.
      ctaLaunchParams.mMultiWaveKvSplit = multiWaveNumCtasPerSeqKv != oneWaveNumCtasPerSeqKv &&
                                          multiWaveNumCtasPerSeqKv * baseNumCtas <= INT32_MAX;
      numCtasPerSeqKv = ctaLaunchParams.mMultiWaveKvSplit
                            ? static_cast<int32_t>(multiWaveNumCtasPerSeqKv)
                            : oneWaveNumCtasPerSeqKv;
      // Clamp >16 splits to 16 so small-batch long-KV decode keeps the CGA reduction.
      // Benchmarked: 16-split CGA beats >16-split GMEM while each CTA walks <= 4096 KV tokens;
      // beyond that, the extra CTAs win.
      // Multi-token (spec-decode) D256 is excluded: the clamp measured slightly slower there.
      if (numCtasPerSeqKv > kMaxCgaSmemReductionCtasPerSeqKv &&
          (params.mMaxSeqLenQ == 1 || params.mHeadDimV != 256) && params.mHeadDimV < 512 &&
          !isDsv3MinLatencyMode && !selectKernelParams.mForceGmemReduction &&
          isSwapsMmaAbForGenerationKernel(selectKernelParams.mKernelType) &&
          flashinfer::ceil_div(maxAttentionWindow, kMaxCgaSmemReductionCtasPerSeqKv) <=
              kMaxSeqLenKvPerCtaForCgaClamp &&
          (isCgaSmemReduction(selectKernelParams.mMultiCtasKvMode) ||
           (isGmemReduction(selectKernelParams.mMultiCtasKvMode) &&
            hasCgaSmemReductionKernel(params, selectKernelParams)))) {
        numCtasPerSeqKv = kMaxCgaSmemReductionCtasPerSeqKv;
      }
      // Update the numCtasX.
      numCtasX *= numCtasPerSeqKv;
      // The current total number of CTAs.
      int totalNumCtas = numCtasX * numCtasZ * numCtasY;
      // Disable the multiCtasKvMode if there is only one CtaKv.
      if (numCtasPerSeqKv <= 1) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::Disabled;
        // Enable the persistent scheduler for better performance.
        selectKernelParams.mTileScheduler = TileScheduler::Persistent;
        // Need to select a different kernel.
        selectKernelParams.mSelectNewKernel = true;
      } else if (totalNumCtas < params.mMultiProcessorCount && isMlaGenKernel(params) &&
                 !isSparseMla(params.mSparseMlaType) && selectKernelParams.mTileSizeKv == 128 &&
                 getEnvUseTileSizeKv64ForTrtllmGen()) {
        // Use smaller tileSizeKv to fully utilize the SMs.
        selectKernelParams.mTileSizeKv = 64;
        // Need to select a different kernel.
        selectKernelParams.mSelectNewKernel = true;
      }

      // The P32 cubin inventory contains an H576/V512 CGA kernel for the split-V
      // headDimPerCtaV=128 form. Let the first selection pass split V, then use CGA for the
      // exact one-token decode shape when the matching dtype-specific cubin is registered.
      bool const useMlaH512Cga = isDsv3MinLatencyMode && params.mMaxSeqLenQ == 1 &&
                                 selectKernelParams.mNumTokensPerPage == 32 &&
                                 selectKernelParams.mHeadDimPerCtaV == 128 &&
                                 selectKernelParams.mTileSizeQ == 16 &&
                                 hasCgaSmemReductionKernel(params, selectKernelParams);
      bool const useCgaSmemReduction =
          (!isDsv3MinLatencyMode && params.mHeadDimV < 512) || useMlaH512Cga;

      // Enable the CgaSmemReduction if the numCtasPerSeqKv <= 16 as the maximum cluster dimension
      // is 16. The swapsMmaAbForGeneration kernels, and token-sparse MQA of either kernel type,
      // ship CgaSmemReduction variants.
      // Other headDimV >= 512 shapes remain excluded because the cubin inventory is incomplete,
      // and tileSizeQ >= 32 CGA variants can exceed the device shared-memory limit.
      if (useCgaSmemReduction && numCtasPerSeqKv > 1 && numCtasPerSeqKv <= 16 &&
          (isSwapsMmaAbForGenerationKernel(selectKernelParams.mKernelType) ||
           params.isSparseMqa()) &&
          isGmemReduction(selectKernelParams.mMultiCtasKvMode) &&
          !selectKernelParams.mForceGmemReduction) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::CgaSmemReduction;
        // Need to select a different kernel.
        selectKernelParams.mSelectNewKernel = true;
      }

      // Add the debug info when multiCtasKvMode is enabled.
      if (numCtasPerSeqKv > 1) {
        IKL_LOG_DEBUG(
            "TRTLLM-Gen launch info: multiCtasKvMode is enabled with tileSizeKv = %d, "
            "numCtasPerSeqKv = %d, "
            "numCtasPerSeqQ = "
            "%d, numCtasY = %d, numCtasZ = %d",
            selectKernelParams.mTileSizeKv, numCtasPerSeqKv, numCtasPerSeqQ, numCtasY, numCtasZ);
      }
    }

    // The cluster size in the X dimension.
    int clusterDimX = selectKernelParams.mUses2CtaMma ? 2 : 1;
    if (isCgaSmemReduction(selectKernelParams.mMultiCtasKvMode)) {
      // Note 2CtaMma and CgaSmemReduction cannot be used together currently.
      clusterDimX *= numCtasPerSeqKv;
    }

    // Compute the current number of CTAs in total.
    int totalNumCtas = numCtasX * numCtasZ * numCtasY;

    // Then split the headDimV into multiple CTAs if there are still unused SMs.
    if (isMlaGenKernel(params) && !selectKernelParams.mGroupsTokensHeadsQ &&
        !selectKernelParams.mReuseSmemKForV && !selectKernelParams.mSelectNewKernel &&
        !selectKernelParams.mUses2CtaMma) {
      // Split the headDimV into multiple CTAs if the utilization is not full.
      // It doesn't work with reuseSmemKForV currently.
      // TODO: find better heuristic of splitting headDimV across multiple CTAs.

      int corrFactor = isDsv3MinLatencyMode ? 1 : 2;
      if (selectKernelParams.mHeadDimPerCtaV == 512 &&
          totalNumCtas * corrFactor <= params.mMultiProcessorCount) {
        // Use smaller headDimPerCtaV to fully utilize the SMs.
        selectKernelParams.mHeadDimPerCtaV =
            totalNumCtas * 2 * corrFactor <= params.mMultiProcessorCount ? 128 : 256;
        // Need to select a different kernel.
        selectKernelParams.mSelectNewKernel = true;
      }
    }

    // Update the parameters for launching the kernel.
    ctaLaunchParams.mMaxNumCtasQ = numCtasPerSeqQ;
    ctaLaunchParams.mMaxNumCtasKv = numCtasPerSeqKv;
    ctaLaunchParams.mNumCtasX = numCtasX;
    ctaLaunchParams.mNumCtasY = numCtasY;
    ctaLaunchParams.mNumCtasZ = numCtasZ;
    ctaLaunchParams.mClusterDimX = clusterDimX;
  }

  // Determine if we should use the SwapsMmaAbForGeneration kernel for MLA generation.
  bool useSwapsMmaAbMlaGenKernel(RunnerParams const& params) const {
    // Use the SwapsMmaAbForGeneration kernel for MLA generation when the following conditions are
    // met:
    // 1. The seqLenPerCtaKv <= 1024 based on the benchmark results (this might be fine-tuned
    // later).
    // 2. The numCtas (after splitting the heads across multiple CTAs) <=
    // params.mMultiProcessorCount.

    // The maximum number Ctas per Kv sequence, which makes sure that each CtaKv has work to do.
    // Here we assume the stepKv is 256.
    int64_t const maxNumCtasPerSeqKv = flashinfer::ceil_div(params.mMaxSeqLenKv, 256);
    int64_t const headCtas = flashinfer::ceil_div(params.mNumHeadsQPerKv, 16);
    int64_t const mpCount = params.mMultiProcessorCount;
    if (params.mBatchSize <= 0 || params.mMaxSeqLenQ <= 0 || headCtas <= 0 || mpCount <= 0 ||
        params.mBatchSize > mpCount / params.mMaxSeqLenQ) {
      return false;
    }
    int64_t const batchQ =
        static_cast<int64_t>(params.mBatchSize) * static_cast<int64_t>(params.mMaxSeqLenQ);
    if (batchQ > mpCount / headCtas) {
      return false;
    }
    // The number of Ctas (guaranteed to be in [1, mpCount]).
    int64_t const numCtas = batchQ * headCtas;
    // Compute numCtasPerSeqKv.
    int64_t const numCtasPerSeqKv =
        std::min(maxNumCtasPerSeqKv, std::max<int64_t>(1, mpCount / numCtas));
    // Compute the seqLenPerCtaKv.
    int64_t const seqLenPerCtaKv =
        flashinfer::ceil_div(static_cast<int64_t>(params.mMaxSeqLenKv), numCtasPerSeqKv);
    // Whether we should use the SwapsMmaAbForGeneration kernel for MLA generation.
    return seqLenPerCtaKv <= 1024;
  }

  // Return the smallest shipped MLA head tile that contains a head group below 64 heads which
  // cannot serve as its own tile: non-power-of-two groups, and any group below the Q8 floor.
  // Power-of-two groups of at least 8 heads and groups with at least 128 heads return zero so
  // callers preserve their existing heuristics; the unsupported 65-127 gap has no Q128 MLA cubin.
  static int getPaddedMlaTileSizeQ(int numHeadsQPerKv) {
    FLASHINFER_CHECK(numHeadsQPerKv > 0, "The numHeadsQPerKv must be positive, got %d.",
                     numHeadsQPerKv);
    if (numHeadsQPerKv >= 128 ||
        (numHeadsQPerKv >= 8 && (numHeadsQPerKv & (numHeadsQPerKv - 1)) == 0)) {
      return 0;
    }
    FLASHINFER_CHECK(numHeadsQPerKv <= 64,
                     "Non-power-of-two MLA numHeadsQPerKv must be <= 64, got %d.", numHeadsQPerKv);
    return std::max(8, flashinfer::UpPowerOfTwo(numHeadsQPerKv));
  }

  // Select the sparse MLA generation kernel.
  // Heuristics benchmarked on B200 (SM=148, sparseMlaTopK=2048).
  void selectSparseMlaGenerationKernel(RunnerParams const& params,
                                       SelectKernelParams& selectKernelParams) const {
    // numHeadsQ <= 32 : SwapsMmaAbForGeneration
    //   Non-power-of-two head counts use one padded Q8/Q16/Q32 tile. Power-of-two head counts use
    //   tileSizeQ = numHeadsQPerKv/2 for short queries at batch=1, otherwise numHeadsQPerKv.
    //   Threshold: maxSeqLenQ <= 16 and batchSize * maxNumCtasPerSeqKv <= MP/8
    //   (crossover at batch=1->2 on B200).
    //   Short-query benchmarks (seqLenKv=8192, topK=2048): half tileSizeQ wins by 2-6% at
    //     batch=1; full tileSizeQ wins by 2-11% at batch>=2.
    // numHeadsQ > 32 : KeepsMmaAbForGeneration, tileSizeQ = 64
    //   numHeadsQ=128 at large batch : 2CTA (clusterDimX=2, headDimPerCtaV=256)
    //   otherwise                    : 1CTA, headDimPerCtaV fine-tuned later
    //   Note: at small batch e4m3 prefers SwapsMmaAb tileSizeQ=32 (+10%), but fp16 prefers
    //   KeepsMmaAb tileSizeQ=64 (+19% at numHeadsQ=128). We keep KeepsMmaAb for numHeadsQ>=64
    //   to avoid penalizing fp16.

    FmhaKernelType& kernelType = selectKernelParams.mKernelType;
    int& tileSizeQ = selectKernelParams.mTileSizeQ;

    if (params.mNumHeadsQPerKv <= 32) {
      kernelType = FmhaKernelType::SwapsMmaAbForGeneration;
      selectKernelParams.mTileSizeKv = 128;
      // mMultiCtasKvMode defaults to GmemReduction from the constructor. computeCtaAndClusterConfig
      // may upgrade it to CgaSmemReduction; that update is preserved naturally across
      // re-selections. The base tileSizeQ is numHeadsQPerKv (one CTA covers all Q heads per token).
      // At batch=1 short queries under-utilize the GPU, so halve tileSizeQ to create 2x more
      // head-splitting CTAs. Long-query prefill already has Q-axis parallelism; halving the tile
      // duplicates the KV loads for each token.
      // Threshold: maxSeqLenQ <= 16 and batchSize * maxNumCtasPerSeqKv <= MP/8.
      //   effectiveSeqLenKv = min(seqLen, topK) = 2048 -> maxNumCtasPerSeqKv = 16.
      //   Condition: batchSize * 16 <= MP/8 -> batchSize <= 1 (crossover at batch=1->2).
      // Only halve when half tileSizeQ >= 8 (no valid SwapsMmaAb kernel below tileSizeQ=8).
      int const fullTileSizeQ = params.mNumHeadsQPerKv;
      int const halfTileSizeQ = fullTileSizeQ / 2;
      int const effectiveSeqLenKv = std::min(params.mMaxSeqLenKv, params.mSparseMlaTopK);
      int const maxNumCtasPerSeqKv =
          flashinfer::ceil_div(effectiveSeqLenKv, selectKernelParams.mTileSizeKv);
      bool const useHalfTileSizeQ =
          halfTileSizeQ >= 8 &&
          static_cast<int64_t>(params.mBatchSize) * static_cast<int64_t>(maxNumCtasPerSeqKv) <=
              static_cast<int64_t>(params.mMultiProcessorCount / 8) &&
          params.mMaxSeqLenQ <= 16;
      tileSizeQ = useHalfTileSizeQ ? halfTileSizeQ : fullTileSizeQ;
    } else {
      // numHeadsQ > 32: use KeepsMmaAbForGeneration.
      kernelType = FmhaKernelType::KeepsMmaAbForGeneration;
      tileSizeQ = 64;
      selectKernelParams.mTileSizeKv = 128;
      // Upgrade GmemReduction (constructor default) to GmemReductionWithSeparateKernel.
      // If computeCtaAndClusterConfig already set it to Disabled (numCtasPerSeqKv==1), the
      // isGmemReduction() guard is false and the Disabled state is preserved on re-selection.
      if (isGmemReduction(selectKernelParams.mMultiCtasKvMode)) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::GmemReductionWithSeparateKernel;
      }
      // For numHeadsQ=128, use 2CTA when there are enough CTAs to amortize 2CTA overhead.
      // numCtasPerToken = numHeadsQPerKv / tileSizeQ (number of CTAs per token per batch item).
      // Benchmarks (fp16/e4m3, sparseMlaTopK=2048):
      //   decode, s_q=1:
      //     batch=1  : 1CTA wins by ~20%;  batch=8  : 1CTA wins by 3-8%
      //     batch=16 : 2CTA wins by 8-16%; batch=32+: 2CTA wins by 12-20%
      //   prefill/spec, s_q>1, DS MLA generation:
      //     2CTA wins by ~20-50% because it avoids the 1CTA h128 path's duplicated head-dim work.
      // Threshold: batchSize * numCtasPerToken * 8 > MP -> crossover at batch ~ MP/16 ~ 9.
      int const numCtasPerToken = params.mNumHeadsQPerKv / 64;
      bool const use2CtaForMultiTokenMla = params.mMaxSeqLenQ > 1;
      bool const use2Cta =
          params.mNumHeadsQPerKv == 128 &&
          (use2CtaForMultiTokenMla ||
           static_cast<int64_t>(params.mBatchSize) * static_cast<int64_t>(numCtasPerToken) * 8 >
               static_cast<int64_t>(params.mMultiProcessorCount));
      if (use2Cta) {
        selectKernelParams.mUses2CtaMma = true;
        selectKernelParams.mHeadDimPerCtaV = 256;
      }
    }
    // Preserve the legacy heuristic above for power-of-two groups of at least 8 heads. Any other
    // group must fit in one padded tile because the final head CTA cannot process a partial tile.
    if (int const paddedTileSizeQ = getPaddedMlaTileSizeQ(params.mNumHeadsQPerKv);
        paddedTileSizeQ != 0) {
      tileSizeQ = paddedTileSizeQ;
    }
  }

  inline bool usesGroupedMlaGenerationKernel(RunnerParams const& params) const {
    bool const usesSupportedDtypes = (mDtypeQ == DATA_TYPE_BF16 && mDtypeK == DATA_TYPE_BF16 &&
                                      mDtypeV == DATA_TYPE_BF16 && mDtypeOut == DATA_TYPE_BF16) ||
                                     (mDtypeQ == DATA_TYPE_E4M3 && mDtypeK == DATA_TYPE_E4M3 &&
                                      mDtypeV == DATA_TYPE_E4M3 && mDtypeOut == DATA_TYPE_BF16);
    bool const usesSupportedHeadRatio =
        params.mNumHeadsQPerKv == 8 || params.mNumHeadsQPerKv == 16 || params.mNumHeadsQPerKv == 32;

    return !isSparseMla(params.mSparseMlaType) && params.mMaxSeqLenQ > 1 &&
           usesSupportedHeadRatio && params.mBatchSize >= 1 && params.mBatchSize <= 16 &&
           params.mNumTokensPerPage == 32 && params.mHeadDimQk == 576 && params.mHeadDimV == 512 &&
           usesSupportedDtypes;
  }

  // Grouped MLA generation packs query tokens and local Q heads into Q64 CTAs.
  void selectGroupedMlaGenerationKernel(RunnerParams const& params,
                                        SelectKernelParams& selectKernelParams) const {
    selectKernelParams.mKernelType = FmhaKernelType::KeepsMmaAbForGeneration;
    selectKernelParams.mTileSizeQ = 64;
    selectKernelParams.mTileSizeKv = 128;
    // Preserve Disabled/Persistent selected by an earlier low-KV pass.
    if (isMultiCtasKvEnabled(selectKernelParams.mMultiCtasKvMode)) {
      selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::GmemReductionWithSeparateKernel;
      selectKernelParams.mTileScheduler = TileScheduler::Static;
    }
    selectKernelParams.mForceGmemReduction = true;
    selectKernelParams.mMaskType = TrtllmGenAttentionMaskType::Dense;
    selectKernelParams.mReuseSmemKForV = false;
    selectKernelParams.mGroupsTokensHeadsQ = true;
    selectKernelParams.mUses2CtaMma = false;

    int64_t const groupedRows =
        static_cast<int64_t>(params.mMaxSeqLenQ) * static_cast<int64_t>(params.mNumHeadsQPerKv);
    int64_t const baseNumCtas = static_cast<int64_t>(params.mBatchSize) *
                                static_cast<int64_t>(params.mNumHeadsKv) *
                                flashinfer::ceil_div(groupedRows, int64_t{64});
    if (baseNumCtas <= 1) {
      selectKernelParams.mHeadDimPerCtaV = 128;
    } else if (baseNumCtas <= 4) {
      selectKernelParams.mHeadDimPerCtaV = 256;
    } else {
      selectKernelParams.mHeadDimPerCtaV = 512;
    }
    selectKernelParams.mHeadDimPerCtaV =
        std::min(selectKernelParams.mHeadDimPerCtaV, params.mHeadDimV);
  }

  // Select the MLA generation kernel.
  void selectMlaGenerationKernel(RunnerParams const& params,
                                 SelectKernelParams& selectKernelParams) const {
    if (params.mFusesDsv4InvRopeFp8Quant) {
      FLASHINFER_CHECK(params.isSparseMla() && params.mHeadDimQk == 512 &&
                           params.mHeadDimV == 512 && params.mNumHeadsQPerKv == 128,
                       "DSv4 RopeQuant requires dynamic sparse MLA with 128 query heads and "
                       "head dimension 512.");
      selectKernelParams.mKernelType = FmhaKernelType::KeepsMmaAbForGeneration;
      selectKernelParams.mTileScheduler = TileScheduler::Persistent;
      selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::Disabled;
      selectKernelParams.mForceGmemReduction = true;
      selectKernelParams.mHeadDimPerCtaV = 256;
      selectKernelParams.mTileSizeQ = 64;
      selectKernelParams.mTileSizeKv = 128;
      selectKernelParams.mReuseSmemKForV = false;
      selectKernelParams.mGroupsTokensHeadsQ = false;
      selectKernelParams.mUses2CtaMma = true;
      return;
    }

    if (usesGroupedMlaGenerationKernel(params)) {
      selectGroupedMlaGenerationKernel(params, selectKernelParams);
      return;
    }
    selectKernelParams.mGroupsTokensHeadsQ = false;

    // The kernel type.
    FmhaKernelType& kernelType = selectKernelParams.mKernelType;
    // The tile size for Q.
    int& tileSizeQ = selectKernelParams.mTileSizeQ;

    if (isSparseMla(params.mSparseMlaType)) {
      selectSparseMlaGenerationKernel(params, selectKernelParams);
    } else {
      int const paddedTileSizeQ = getPaddedMlaTileSizeQ(params.mNumHeadsQPerKv);
      // Non-sparse MLA: use SwapsMmaAb when numHeadsQPerKv <= 32 or seqLenPerCtaKv is small.
      // Padded Q64 must use KeepsMmaAb so split-KV also follows its standalone-reducer path.
      bool const useSwapsMmaAb =
          paddedTileSizeQ != 0 ? paddedTileSizeQ <= 32
                               : params.mNumHeadsQPerKv <= 32 || useSwapsMmaAbMlaGenKernel(params);

      if (useSwapsMmaAb) {
        kernelType = FmhaKernelType::SwapsMmaAbForGeneration;
        tileSizeQ = paddedTileSizeQ != 0 ? paddedTileSizeQ : (params.mNumHeadsQPerKv <= 8 ? 8 : 16);
      } else {
        kernelType = FmhaKernelType::KeepsMmaAbForGeneration;
        tileSizeQ = 64;
        // Always use the separate reduction kernel.
        if (isMultiCtasKvEnabled(selectKernelParams.mMultiCtasKvMode)) {
          selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::GmemReductionWithSeparateKernel;
        }
        // For non-sparse MLA, always use 2CTA for numHeadsQPerKv=128 (legacy behavior).
        if (params.mNumHeadsQPerKv == 128) {
          selectKernelParams.mUses2CtaMma = true;
          selectKernelParams.mHeadDimPerCtaV = 256;
        }
      }
    }
  }

  void syncGqaGenerationTraitsForKernelHash(RunnerParams const& params,
                                            SelectKernelParams& selectKernelParams) const {
    // Same-dtype GQA generation cubins export this trait for every tile size, including runtime
    // shapes where the resulting CTA covers only one query token.
    selectKernelParams.mGroupsTokensHeadsQ = true;
    bool const multiCtasKvEnabled = isMultiCtasKvEnabled(selectKernelParams.mMultiCtasKvMode);
    if (selectKernelParams.mKernelType == FmhaKernelType::KeepsMmaAbForGeneration &&
        params.mHeadDimV > 256) {
      // Current GQA keepsMmaAb H512 cubins are registered in the split-V
      // headDimPerCtaV=256 form; full-V H512 is a cubin coverage follow-up.
      selectKernelParams.mHeadDimPerCtaV = 256;
      if (multiCtasKvEnabled) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::GmemReductionWithSeparateKernel;
      }
    } else {
      // SwapsMmaAb hashes the full-V form; undo a previous keepsMmaAb separate-reduction upgrade
      // when the tile-size cost model walks back to swapsMmaAb.
      selectKernelParams.mHeadDimPerCtaV = params.mHeadDimV;
      if (multiCtasKvEnabled &&
          selectKernelParams.mMultiCtasKvMode == MultiCtasKvMode::GmemReductionWithSeparateKernel) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::GmemReduction;
      }
    }
  }

  // Selects a heuristic tileSizeQ if groupsTokensHeadsQ is true.
  void selectTileSizeQForGqaGeneration(RunnerParams const& params,
                                       SelectKernelParams& selectKernelParams) const {
    // Define the per-tile mainloop cost model for different tileSizeQ choices.
    std::unordered_map<int, float> kernelMainloopCost = {
        {128, 2.2},  // Cost factor when tileSizeQ = 128
        {64, 1.68},  // Cost factor when tileSizeQ = 64
        {32, 1.48},  // Cost factor when tileSizeQ = 32
        {16, 1.2},   // Cost factor when tileSizeQ = 16
        {8, 1.0}     // Cost factor when tileSizeQ = 8
    };

    bool const isBf16QFp8KvFullTransform =
        isBf16QFp8KvGeneration() &&
        selectKernelParams.mBf16QFp8KvTransformMode == Bf16QFp8KvTransformMode::SeparateKv;

    // Define the per-tile reduction cost model for different tileSizeQ choices.
    std::unordered_map<int, float> kernelReductionCost = {
        {128, 1.32},  // Reduction cost factor when tileSizeQ = 128
        {64, 1.2},    // Reduction cost factor when tileSizeQ = 64
        {32, 1.08},   // Reduction cost factor when tileSizeQ = 32
        {16, 1.03},   // Reduction cost factor when tileSizeQ = 16
        {8, 1.0}      // Reduction cost factor when tileSizeQ = 8
    };

    // Full-transform kernels pay conversion work in the KV mainloop, so bias the model toward
    // keeping enough KV parallelism without changing the reduction model.
    float const kernelMainloopCostFactor = isBf16QFp8KvFullTransform ? 2.0f : 1.0f;
    // The reduction cost emulated as a sequence length factor.
    float const kernelReductionSeqLenFactor = 128.0f;

    // The parameters for launching the kernel.
    CtaLaunchParams ctaLaunchParams;
    // The copy of the selectKernelParams, which makes sure it won't modify the original
    // selectKernelParams when computing the number of CTAs.
    SelectKernelParams selectKernelParamsCopy = selectKernelParams;
    // Look up metadata without loading cubins so availability queries stay metadata-only and
    // unused candidate cubins are never loaded during heuristic probing.
    auto canComputeCtaConfig = [&](KernelMeta const& meta, SelectKernelParams const& sel) {
      int const headsPerCta =
          meta.mGroupsHeadsQ ? std::min(params.mNumHeadsQPerKv, meta.mStepQ) : 1;
      return (params.mNumHeadsQ % headsPerCta) == 0 && (meta.mHeadDimV % sel.mHeadDimPerCtaV) == 0;
    };
    KernelMeta const* kernelMetaPtr = findKernelMeta(params, selectKernelParamsCopy);
    if (kernelMetaPtr == nullptr || !canComputeCtaConfig(*kernelMetaPtr, selectKernelParamsCopy)) {
      return;
    }
    // Compute numCtasX, numCtasY and numCtasZ.
    computeCtaAndClusterConfig(ctaLaunchParams, params, *kernelMetaPtr, selectKernelParamsCopy);

    // If there are no free SMs or tileSizeQ is already the smallest one, skip the heuristic
    // selection.
    int64_t const initialNumCtas = static_cast<int64_t>(ctaLaunchParams.mNumCtasX) *
                                   static_cast<int64_t>(ctaLaunchParams.mNumCtasY) *
                                   static_cast<int64_t>(ctaLaunchParams.mNumCtasZ);
    if (initialNumCtas * 2 > static_cast<int64_t>(params.mMultiProcessorCount) ||
        selectKernelParamsCopy.mTileSizeQ <= 8) {
      // No need to select the kernel further.
      return;
    }

    // Candidate tile sizes for tileSizeQ to explore.
    int const candidateTileSizesQ[] = {128, 64, 32, 16, 8};

    // The default tileSizeQ.
    int defaultTileSizeQ = selectKernelParamsCopy.mTileSizeQ;
    // The selected tileSizeQ.
    int selectedTileSizeQ = selectKernelParamsCopy.mTileSizeQ;

    // The minimum modeling kernel time.
    float globalModelingKernelTime = FLT_MAX;
    // Loop over each candidate tile size.
    for (int tileSizeQ : candidateTileSizesQ) {
      // Only consider candidates <= default tileSizeQ and ensure each CTA processes full
      // numHeadsQPerKv.
      if (tileSizeQ > defaultTileSizeQ || tileSizeQ < params.mNumHeadsQPerKv) {
        continue;
      }

      selectKernelParamsCopy.mTileSizeQ = tileSizeQ;
      if (tileSizeQ >= 64) {
        selectKernelParamsCopy.mKernelType = FmhaKernelType::KeepsMmaAbForGeneration;
      } else {
        selectKernelParamsCopy.mKernelType = FmhaKernelType::SwapsMmaAbForGeneration;
      }
      // Keep headDimPerCtaV and multiCtasKvMode in sync with the candidate kernelType so
      // findKernelMeta hashes a registered kernel.
      syncGqaGenerationTraitsForKernelHash(params, selectKernelParamsCopy);

      kernelMetaPtr = findKernelMeta(params, selectKernelParamsCopy);
      if (kernelMetaPtr == nullptr ||
          !canComputeCtaConfig(*kernelMetaPtr, selectKernelParamsCopy)) {
        continue;
      }
      auto const& kernelMeta = *kernelMetaPtr;

      // Compute the number of CTAs.
      computeCtaAndClusterConfig(ctaLaunchParams, params, kernelMeta, selectKernelParamsCopy);

      // Compute the seqLenPerCtaKv.
      int32_t seqLenPerCtaKv =
          flashinfer::ceil_div(flashinfer::ceil_div(params.mMaxSeqLenKv, kernelMeta.mStepKv),
                               ctaLaunchParams.mMaxNumCtasKv) *
          kernelMeta.mStepKv;

      // Compute the modeling kernel time = mainloop cost + reduction cost.
      float modelingKernelTime =
          kernelMainloopCostFactor * kernelMainloopCost.at(tileSizeQ) * seqLenPerCtaKv +
          kernelReductionCost.at(tileSizeQ) * kernelReductionSeqLenFactor *
              ctaLaunchParams.mMaxNumCtasKv;

      // Compute the total number of CTAs.
      int64_t numCtas = static_cast<int64_t>(ctaLaunchParams.mNumCtasX) *
                        static_cast<int64_t>(ctaLaunchParams.mNumCtasY) *
                        static_cast<int64_t>(ctaLaunchParams.mNumCtasZ);
      // Compute the number of waves.
      int64_t numWaves =
          flashinfer::ceil_div(numCtas, static_cast<int64_t>(params.mMultiProcessorCount));
      // Compute the total modeling kernel time.
      modelingKernelTime *= numWaves;

      // If this candidate has a lower time than the global minimum, update the global minimum.
      if (modelingKernelTime < globalModelingKernelTime) {
        globalModelingKernelTime = modelingKernelTime;
        selectedTileSizeQ = tileSizeQ;
      }
    }

    // Update the tileSizeQ.
    selectKernelParams.mTileSizeQ = selectedTileSizeQ;
    // Update the kernel type.
    if (selectKernelParams.mTileSizeQ >= 64) {
      selectKernelParams.mKernelType = FmhaKernelType::KeepsMmaAbForGeneration;
    } else {
      selectKernelParams.mKernelType = FmhaKernelType::SwapsMmaAbForGeneration;
    }
    // Apply the same sync to the committed kernelType; the probe above mutated only the copy.
    syncGqaGenerationTraitsForKernelHash(params, selectKernelParams);
  }

  // Selects a heuristic kernel for GQA generation.
  void selectGqGenerationKernel(RunnerParams const& params,
                                SelectKernelParams& selectKernelParams) const {
    // The kernel type.
    FmhaKernelType& kernelType = selectKernelParams.mKernelType;
    // The tile size for Q.
    int& tileSizeQ = selectKernelParams.mTileSizeQ;
    selectKernelParams.mGroupsTokensHeadsQ = false;

    // Generic mixed precision kernels don't work with groupsTokensHeadsQ = true. BF16Q+FP8KV
    // transform paths present BF16 K to BMM1, so they can use the grouped-token cubins.
    // Single-token NVFP4 decode uses the existing ungrouped cubins because grouped
    // single-token NVFP4 shows a small performance regression.
    bool const singleTokenNvFp4 = params.mMaxSeqLenQ == 1 && isNvFp4Kv();
    if (!supportsGqaGroupingTokensHeadsQ(selectKernelParams) || singleTokenNvFp4) {
      selectKernelParams.mGroupsTokensHeadsQ = false;
      tileSizeQ = params.mNumHeadsQPerKv <= 8 ? 8 : 16;
      kernelType = FmhaKernelType::SwapsMmaAbForGeneration;
      return;
    }
    selectKernelParams.mGroupsTokensHeadsQ = true;

    // The number of tokensQ and headsQ that can be grouped into one CTA.
    int64_t numTokensHeadsQ =
        static_cast<int64_t>(params.mNumHeadsQPerKv) * static_cast<int64_t>(params.mMaxSeqLenQ);
    // When numHeadsQPerKv >= 64, use KeepsMmaAbForGeneration kernel.
    if (numTokensHeadsQ <= 8) {
      tileSizeQ = 8;
      kernelType = FmhaKernelType::SwapsMmaAbForGeneration;
    } else if (numTokensHeadsQ <= 16) {
      tileSizeQ = 16;
      kernelType = FmhaKernelType::SwapsMmaAbForGeneration;
    } else if (numTokensHeadsQ <= 32) {
      tileSizeQ = 32;
      kernelType = FmhaKernelType::SwapsMmaAbForGeneration;
    } else if (numTokensHeadsQ <= 64) {
      tileSizeQ = 64;
      kernelType = FmhaKernelType::KeepsMmaAbForGeneration;
    } else {
      tileSizeQ = 128;
      kernelType = FmhaKernelType::KeepsMmaAbForGeneration;
    }

    // Normalize traits before the cost-model probe calls loadKernel().
    syncGqaGenerationTraitsForKernelHash(params, selectKernelParams);
    // Token-sparse MQA cubins process one query token per CTA, so the tile must hold all of its
    // heads: the index table is addressed per KV head, not per head group. (MLA does not get here.)
    if (params.isSparseMqa()) {
      selectKernelParams.mGroupsTokensHeadsQ = false;
      return;
    }

    // When maxSeqLenQ > 1, use an experimental kernel-timing model to select the best kernel that
    // groups both tokensQ and headsQ into one CTA.
    if (params.mMaxSeqLenQ > 1 && !params.mKeepGqaGenerationQueryTile) {
      selectTileSizeQForGqaGeneration(params, selectKernelParams);
    }
  }

  // Select a kernel based on the heuristic.
  void selectKernel(RunnerParams const& params, SelectKernelParams& selectKernelParams) const {
    bool const isMlaGeneration = isGenerationKernel(params.mKernelType) && isMlaGenKernel(params);

    // Normalize this before heuristic probing; some GQA-generation heuristics load candidate
    // kernels while selecting tileSizeQ.
    selectNumTokensPerPage(params, selectKernelParams);

    // Select the kernel based on the kernel type.
    if (isMlaGeneration) {
      selectMlaGenerationKernel(params, selectKernelParams);
      // TRTLLM-GEN MLA generation kernels are exported with dense mask metadata. Each generation
      // CTA processes a bounded query tile, so the runtime sequence lengths/indices provide the
      // effective masking.
      selectKernelParams.mMaskType = TrtllmGenAttentionMaskType::Dense;
      if (!isSparseMla(params.mSparseMlaType)) {
        FLASHINFER_CHECK(
            (params.mLeftSlidingWindow == -1 ||
             params.mMaxSeqLenKv <= params.mLeftSlidingWindow + 1) &&
                params.mRightSlidingWindow <= 0 && params.mChunkedAttentionSize == 0,
            std::string(
                "TRTLLM-GEN MLA generation requires a window that covers the whole KV sequence "
                "(maxSeqLenKv=") +
                std::to_string(params.mMaxSeqLenKv) +
                ", leftSlidingWindow=" + std::to_string(params.mLeftSlidingWindow) +
                ", rightSlidingWindow=" + std::to_string(params.mRightSlidingWindow) +
                ", chunkedAttentionSize=" + std::to_string(params.mChunkedAttentionSize) + ").");
      }
    } else if (isGenerationKernel(params.mKernelType)) {
      selectGqGenerationKernel(params, selectKernelParams);
    }

    // For headDimV > 256, set headDimPerCtaV to 256 for context and keepsMmaAbForGeneration
    // kernels. swapsMmaAbForGeneration has enough TMEM resources to hold the full headDimV.
    // Called for context and GQA generation; MLA sets headDimPerCtaV separately.
    if (params.mHeadDimV > 256 && !isMlaGenKernel(params) &&
        !isSwapsMmaAbForGenerationKernel(selectKernelParams.mKernelType)) {
      selectKernelParams.mHeadDimPerCtaV = 256;
    }

    // The caller supplies the final mask type. Window parameters are runtime values and must not
    // silently rewrite Dense/Causal selection because the producer validates those combinations.
  }

  std::pair<uint64_t, std::string> hashFromRunnerParams(
      RunnerParams const& params, SelectKernelParams& selectKernelParams) const {
    // Debug info.
    std::string info =
        "qkvLayout=" + std::to_string(static_cast<int>(params.mQkvLayout)) +
        ", maskType=" + std::to_string(static_cast<int>(selectKernelParams.mMaskType)) +
        ", kernelType=" + std::to_string(static_cast<int>(selectKernelParams.mKernelType)) +
        ", tileScheduler=" + std::to_string(static_cast<int>(selectKernelParams.mTileScheduler)) +
        ", multiCtasKvMode=" +
        std::to_string(static_cast<int>(selectKernelParams.mMultiCtasKvMode)) +
        ", headDimPerCtaV=" + std::to_string(selectKernelParams.mHeadDimPerCtaV) +
        ", headDimQk=" + std::to_string(params.mHeadDimQk) +
        ", headDimV=" + std::to_string(params.mHeadDimV) +
        ", tileSizeQ=" + std::to_string(selectKernelParams.mTileSizeQ) +
        ", tileSizeKv=" + std::to_string(selectKernelParams.mTileSizeKv) +
        ", numTokensPerPage=" + std::to_string(selectKernelParams.mNumTokensPerPage) +
        ", dynamicNumTokensPerPage=" + std::to_string(selectKernelParams.mDynamicNumTokensPerPage) +
        ", reuseSmemKForV=" + std::to_string(selectKernelParams.mReuseSmemKForV) +
        ", uses2CtaMma=" + std::to_string(selectKernelParams.mUses2CtaMma) +
        ", groupsTokensHeadsQ=" + std::to_string(selectKernelParams.mGroupsTokensHeadsQ) +
        ", sparseMlaType=" + std::to_string(static_cast<int>(params.mSparseMlaType)) +
        ", skipsSoftmax=" + std::to_string(selectKernelParams.mSkipsSoftmaxWhenPossible) +
        ", bf16QFp8KvTransformMode=" +
        std::to_string(static_cast<int>(selectKernelParams.mBf16QFp8KvTransformMode)) +
        ", fp16Softmax=" + std::to_string(selectKernelParams.mUseFp16Softmax) +
        ", usesSpcompress=" + std::to_string(selectKernelParams.mUsesSpcompress) +
        ", fusesDsv4InvRopeFp8Quant=" +
        std::to_string(selectKernelParams.mFusesDsv4InvRopeFp8Quant) +
        ", usesDsv4Ue8m0ScaleO=" + std::to_string(selectKernelParams.mFusesDsv4InvRopeFp8Quant);
    IKL_LOG_DEBUG(
        "Searching for kernel traits (%d available) in TllmGenFmhaKernel(%s, %s, %s, %s, %d) %s",
        getNumLoadedKernels(), toStr(mDtypeQ), toStr(mDtypeK), toStr(mDtypeV), toStr(mDtypeOut),
        mSM, info.c_str());

    return std::make_pair(
        hashID(static_cast<int>(params.mQkvLayout), static_cast<int>(selectKernelParams.mMaskType),
               static_cast<int>(selectKernelParams.mKernelType),
               static_cast<int>(selectKernelParams.mTileScheduler),
               static_cast<int>(selectKernelParams.mMultiCtasKvMode),
               selectKernelParams.mHeadDimPerCtaV, params.mHeadDimQk, params.mHeadDimV,
               selectKernelParams.mTileSizeQ, selectKernelParams.mTileSizeKv,
               selectKernelParams.mNumTokensPerPage, selectKernelParams.mDynamicNumTokensPerPage,
               selectKernelParams.mReuseSmemKForV, selectKernelParams.mUses2CtaMma,
               selectKernelParams.mGroupsTokensHeadsQ, static_cast<int>(params.mSparseMlaType),
               selectKernelParams.mSkipsSoftmaxWhenPossible,
               static_cast<int>(selectKernelParams.mBf16QFp8KvTransformMode),
               /*uses2QSlidingWindowKernel=*/false, selectKernelParams.mUseFp16Softmax,
               selectKernelParams.mUsesSpcompress, selectKernelParams.mFusesDsv4InvRopeFp8Quant,
               /*usesDsv4Ue8m0ScaleO=*/selectKernelParams.mFusesDsv4InvRopeFp8Quant),
        info);
  }

  // Metadata-only kernel lookup (never downloads or loads a cubin).
  KernelMeta const* findKernelMeta(RunnerParams const& params,
                                   SelectKernelParams& selectKernelParams) const {
    auto [hashId, info] = hashFromRunnerParams(params, selectKernelParams);
    auto const findMetaIter = mKernelMetaMap.find(hashId);
    if (findMetaIter == mKernelMetaMap.end()) {
      return nullptr;
    }
    return &mKernelMeta[findMetaIter->second];
  }

  // Load a single kernel (called by `run()` when needed).
  std::pair<CUfunction, KernelMeta> loadKernel(RunnerParams const& params,
                                               SelectKernelParams& selectKernelParams) const {
    // Hash the runner params.
    auto [hashId, info] = hashFromRunnerParams(params, selectKernelParams);
    auto const findMetaIter = mKernelMetaMap.find(hashId);

    // Add debug info when kernels are not found.
    FLASHINFER_CHECK(findMetaIter != mKernelMetaMap.end(), "Trtllm-gen kernels not found: " + info);

    // The meta index.
    auto const metaIndex = findMetaIter->second;

    // Load the function if not found.
    if (mFunctions.find(hashId) == mFunctions.end()) {
      // Load the kernel on-demand.
      auto const& kernelMeta = mKernelMeta[metaIndex];
      CUmodule hmod{0};
      std::string kernelName(kernelMeta.mFuncName);

      // Check if the module is already loaded.
      auto findModuleIter = mModules.find(kernelMeta.mFuncName);
      auto capitalizeFirst = [](std::string str) {
        if (!str.empty()) {
          str[0] = std::toupper(str[0]);
        }
        return str;
      };
      if (findModuleIter == mModules.end()) {
        // Load the module.
        std::string cubin_path = tllm_gen_fmha_cubin_path + "/" + kernelMeta.mFuncName + ".cubin";
        std::string cubin = getCubin(cubin_path, kernelMeta.sha256);
        if (cubin.empty()) {
          throw std::runtime_error("Failed to load cubin for " + kernelName);
        }
        cuErrCheck(cuModuleLoadData(&hmod, cubin.data()));
        mModules[kernelName] = hmod;
      } else {
        hmod = findModuleIter->second;
      }

      // Load the function.
      KernelInfo funcInfo;
      funcInfo.mMetaInfoIndex = metaIndex;
      cuErrCheck(cuModuleGetFunction(&funcInfo.mDeviceFunction, hmod, kernelMeta.mFuncName));

      setupKernelSmem(funcInfo.mDeviceFunction, kernelMeta);

      // Cache the loaded function.
      mFunctions[hashId] = funcInfo;
    }

    // Retrieve the loaded kernel.
    auto const& kernelInfo = mFunctions.at(hashId);
    auto const& kernelMeta = mKernelMeta[kernelInfo.mMetaInfoIndex];
    CUfunction func = kernelInfo.mDeviceFunction;

    // Return the function and kernelMeta.
    return std::make_pair(func, kernelMeta);
  }

  Data_type mDtypeQ, mDtypeK, mDtypeV, mDtypeOut;
  int mNumEltsPerSageAttnBlkQ, mNumEltsPerSageAttnBlkK, mNumEltsPerSageAttnBlkP,
      mNumEltsPerSageAttnBlkV;
  KernelMeta const* mKernelMeta;
  unsigned int mKernelMetaCount;
  unsigned int mSM;
  unsigned int mMaxDeviceSmemSize;
  mutable std::unordered_map<std::string, CUmodule> mModules;

  mutable std::unordered_map<uint64_t, unsigned int> mKernelMetaMap;

  struct KernelInfo {
    unsigned int mMetaInfoIndex;
    CUfunction mDeviceFunction;
  };

  mutable std::unordered_map<uint64_t, KernelInfo> mFunctions;
};

////////////////////////////////////////////////////////////////////////////////////////////////////

class TllmFmhaKernelFactory {
 public:
  using KernelType = TllmGenFmhaKernel;

  KernelType const* getKernels(const typename KernelType::KernelMeta* pKernelList,
                               unsigned int nbKernels, Data_type dtypeQ, Data_type dtypeK,
                               Data_type dtypeV, Data_type dtypeOut, unsigned int sm,
                               int numEltsPerSageAttnBlkQ = 0, int numEltsPerSageAttnBlkK = 0,
                               int numEltsPerSageAttnBlkP = 0, int numEltsPerSageAttnBlkV = 0) {
    static std::mutex s_mutex;
    std::lock_guard<std::mutex> lg(s_mutex);

    auto const id = hashID(dtypeQ, dtypeK, dtypeV, dtypeOut, sm, numEltsPerSageAttnBlkQ,
                           numEltsPerSageAttnBlkK, numEltsPerSageAttnBlkP, numEltsPerSageAttnBlkV);
    auto const findIter = mKernels.find(id);
    if (findIter == mKernels.end()) {
      KernelType* newKernel = new KernelType{pKernelList,
                                             nbKernels,
                                             dtypeQ,
                                             dtypeK,
                                             dtypeV,
                                             dtypeOut,
                                             sm,
                                             numEltsPerSageAttnBlkQ,
                                             numEltsPerSageAttnBlkK,
                                             numEltsPerSageAttnBlkP,
                                             numEltsPerSageAttnBlkV};
      newKernel->loadKernels();
      mKernels.insert(std::make_pair(id, std::unique_ptr<KernelType>(newKernel)));
      IKL_LOG_DEBUG(
          "Loading new kernel for dtypeQ=%s, dtypeK=%s, dtypeV=%s, dtypeOut=%s, sm=%d with %d "
          "loaded kernels",
          toStr(dtypeQ), toStr(dtypeK), toStr(dtypeV), toStr(dtypeOut), sm,
          newKernel->getNumLoadedKernels());
      return newKernel;
    }
    return findIter->second.get();
  }

  static TllmFmhaKernelFactory& Get() {
    int deviceId;
    cudaGetDevice(&deviceId);
    static std::unique_ptr<TllmFmhaKernelFactory> sFactory[32] = {nullptr};
    if (sFactory[deviceId] == nullptr) {
      FLASHINFER_CHECK(deviceId < 32, "Invalid deviceId %d (max is 32 devices)", deviceId);
      sFactory[deviceId] = std::make_unique<TllmFmhaKernelFactory>(TllmFmhaKernelFactory());
    }

    return *(sFactory[deviceId]);
  }

 private:
  TllmFmhaKernelFactory() = default;

  inline uint64_t hashID(Data_type dtypeQ, Data_type dtypeK, Data_type dtypeV, Data_type dtypeOut,
                         unsigned int sm, int numEltsPerSageAttnBlkQ, int numEltsPerSageAttnBlkK,
                         int numEltsPerSageAttnBlkP, int numEltsPerSageAttnBlkV) const {
    // Encode sage block sizes as log2(size)+1 (0 when unused) to fit in 4 bits each.
    auto const sageEncode = [](int n) -> uint64_t {
      return n > 0 ? static_cast<uint64_t>(log2f(static_cast<float>(n))) + 1 : 0;
    };
    // Bit layout:
    // Bits  0-15: sm
    // Bits 16-19: dtypeQ
    // Bits 20-23: dtypeK
    // Bits 24-27: dtypeV
    // Bits 28-31: dtypeOut
    // Bits 32-35: numEltsPerSageAttnBlkQ (log2+1 encoding)
    // Bits 36-39: numEltsPerSageAttnBlkK
    // Bits 40-43: numEltsPerSageAttnBlkP
    // Bits 44-47: numEltsPerSageAttnBlkV
    return static_cast<uint64_t>(sm) | static_cast<uint64_t>(dtypeQ) << 16 |
           static_cast<uint64_t>(dtypeK) << 20 | static_cast<uint64_t>(dtypeV) << 24 |
           static_cast<uint64_t>(dtypeOut) << 28 | sageEncode(numEltsPerSageAttnBlkQ) << 32 |
           sageEncode(numEltsPerSageAttnBlkK) << 36 | sageEncode(numEltsPerSageAttnBlkP) << 40 |
           sageEncode(numEltsPerSageAttnBlkV) << 44;
  }

  std::unordered_map<uint64_t, const std::unique_ptr<KernelType>> mKernels;
};

inline TllmGenFmhaKernel const* getTllmFmhaKernels(Data_type dtypeQ, Data_type dtypeK,
                                                   Data_type dtypeV, Data_type dtypeOut,
                                                   unsigned int sm, int numEltsPerSageAttnBlkQ = 0,
                                                   int numEltsPerSageAttnBlkK = 0,
                                                   int numEltsPerSageAttnBlkP = 0,
                                                   int numEltsPerSageAttnBlkV = 0) {
#ifndef EXCLUDE_SM_100
  return TllmFmhaKernelFactory::Get().getKernels(
      tensorrt_llm::kernels::sTllmGenFmhaKernelMetaInfos,
      sizeof(tensorrt_llm::kernels::sTllmGenFmhaKernelMetaInfos) /
          sizeof(tensorrt_llm::kernels::sTllmGenFmhaKernelMetaInfos[0]),
      dtypeQ, dtypeK, dtypeV, dtypeOut, sm, numEltsPerSageAttnBlkQ, numEltsPerSageAttnBlkK,
      numEltsPerSageAttnBlkP, numEltsPerSageAttnBlkV);
#else
  return nullptr;
#endif  // EXCLUDE_SM_100
}
