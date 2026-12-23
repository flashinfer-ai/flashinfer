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

#include <cuda_fp8.h>
#include <cuda_runtime_api.h>
#include <float.h>

#include "flashinfer/exception.h"
#include "flashinfer/math.cuh"
#include "flashinfer/trtllm/common/config.h"
#include "flashinfer/trtllm/common/cudaTypeUtils.cuh"
#include "flashinfer/trtllm/common/cudaUtils.h"
#include "flashinfer/trtllm/fmha/fmhaReduction.h"
#include "flashinfer/trtllm/fmha/kernelUtils.h"
#include "flashinfer/utils.cuh"

TRTLLM_NAMESPACE_BEGIN
namespace kernels {

////////////////////////////////////////////////////////////////////////////////////////////////////

#define NumThreadsPerCta 512

// DSv4 output epilogue: inverse RoPE, UE8M0 block scales, and E4M3 values. This matches the
// fused-cubin output contract when a BF16 split-KV kernel needs a separate reduction.
namespace dsv4 {

constexpr int kHeadDim = 512;
constexpr int kRopeDim = 64;
constexpr int kQuantBlock = 128;
constexpr int kHeadsPerGroup = 8;
constexpr float kE4m3Max = 448.f;
constexpr float kAmaxFloor = 1e-10f;

__device__ __forceinline__ void inverseRopePair(float& even, float& odd, float cosVal,
                                                float sinVal) {
  float const e = even;
  float const o = odd;
  even = e * cosVal + o * sinVal;
  odd = o * cosVal - e * sinVal;
}

__device__ __forceinline__ int32_t ue8m0ExponentFromAmax(float amax) {
  amax = fmaxf(amax, kAmaxFloor);
  int32_t exponent = ilogbf(amax) - 8;
  if (ldexpf(kE4m3Max, exponent) < amax) {
    ++exponent;
  }
  return min(max(exponent + 127, 0), 255);
}

__device__ __forceinline__ int64_t valueOffset(int32_t group, int32_t token, int32_t headInGroup,
                                               int32_t dim, int32_t numTokens) {
  return (((static_cast<int64_t>(group) * numTokens + token) * kHeadsPerGroup) + headInGroup) *
             kHeadDim +
         dim;
}

__device__ __forceinline__ int64_t scaleByteOffset(int32_t group, int32_t headInGroup,
                                                   int32_t token, int32_t block,
                                                   int64_t scaleBufM) {
  return ((static_cast<int64_t>(group) * kHeadsPerGroup + headInGroup) * scaleBufM + token) *
             sizeof(int32_t) +
         block;
}

}  // namespace dsv4

template <int32_t TileSizePerCtaQ, int32_t HeadDimPerCta, bool IsE4m3Bmm, typename DtypeO,
          typename DtypePartialO, bool Dsv4OutputEpilogue = false>
__global__ void __launch_bounds__(NumThreadsPerCta, 2)
    fmhaReductionKernel(KernelParams const params, bool isTokenSparse, bool groupsTokensHeadsQ,
                        bool supportsVarSparseMlaTopKLens, int32_t numCtasForReduction,
                        int32_t numCtasForAllHeads, int32_t headDimV, int32_t numHeadDimCtasV) {
  // clang-format off
  // The shape of partialO buffer: [batchSize, numHeadCtas, numCtasQ, numCtasKv, TileSizePerCtaQ, headDimPerCta].
  // The shape of final O buffer: [batchSize, numCtasQ, numHeadsQ, headDim].
  // The shape of attentionSinks buffer: [numHeadsQ].
  // The shape of partialStats buffer: [batchSize, numHeadCtas, numCtasQ, numCtasKv, TileSizePerCtaQ], where each element is a float2 (max/sum).
  // The shape of softmaxStats buffer: [batchSize, numCtasQ, numHeadsQ], where each element is a float2 (max/sum).
  // Note that numValidRows includes both numValidTokens and numHeadsQPerKv if grouping headsQ.
  // clang-format on

  // The batchIdx.
  int32_t const batchIdx{static_cast<int32_t>(blockIdx.z)};
  // The headCtaIdxO.
  int32_t const headCtaIdxO{static_cast<int32_t>(blockIdx.y)};
  // The headDimCtaIdxV.
  int32_t const headDimCtaIdxV{static_cast<int32_t>(blockIdx.y % numHeadDimCtasV)};
  // The headGrpIdxO.
  int32_t const headGrpIdxO{static_cast<int32_t>(blockIdx.y / numHeadDimCtasV)};
  // The ctaIdxQ.
  int32_t const ctaIdxQ{static_cast<int32_t>(blockIdx.x % params.mMaxNumCtasQ)};
  // The ctaIdx for the reduction work.
  int32_t const ctaIdxForReduction{static_cast<int32_t>(blockIdx.x / params.mMaxNumCtasQ)};
  // The numHeadsQPerKvCta.
  int32_t const numHeadsQPerKvCta{min(params.mNumHeadsQPerKv, TileSizePerCtaQ)};
  // The headIdxO.
  int32_t const headIdxO{headGrpIdxO * numHeadsQPerKvCta};
  // The warpGrpThreadIdx.
  int32_t const warpGrpThreadIdx{static_cast<int32_t>(threadIdx.x)};

  // Whether one thread per row computes the attention sink term (see the prologue below).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1030)
  bool constexpr ComputesSinkTermPerRow{true};
#else
  bool constexpr ComputesSinkTermPerRow{false};
#endif
  // The prologue ends with a __syncthreads() that every thread must reach, and which threads exit
  // early depends on cumSeqLensQ. So, on that path, two threads load it and share it through
  // shared memory, and every thread of the CTA uses the same values.
  __shared__ int32_t sharedCumSeqLensQ[2];
  bool const sharesCumSeqLensQ{ComputesSinkTermPerRow && params.ptrAttentionSinks != nullptr &&
                               params.ptrCumSeqLensQ != nullptr};
  if (sharesCumSeqLensQ) {
    if (warpGrpThreadIdx < 2) {
      sharedCumSeqLensQ[warpGrpThreadIdx] = params.ptrCumSeqLensQ[batchIdx + warpGrpThreadIdx];
    }
    __syncthreads();
  }

  // The seqOffsetQ in token units (cumSeqLensQ is already token-relative).
  // Fixed-Q batches are packed by mMaxSeqLenQ; grouped CTA coverage can include padded rows.
  int32_t const seqOffsetQ{params.ptrCumSeqLensQ == nullptr ? batchIdx * params.mMaxSeqLenQ
                           : sharesCumSeqLensQ              ? sharedCumSeqLensQ[0]
                                                            : params.ptrCumSeqLensQ[batchIdx]};
  // The seqLenQ.
  int32_t const seqLenQ{
      params.ptrCumSeqLensQ == nullptr
          ? params.mMaxSeqLenQ
          : (sharesCumSeqLensQ ? sharedCumSeqLensQ[1] : params.ptrCumSeqLensQ[batchIdx + 1]) -
                seqOffsetQ};
  // The number of validTokens.
  int32_t const numValidTokens{
      min(seqLenQ - ctaIdxQ * params.mNumTokensPerCtaQ, params.mNumTokensPerCtaQ)};
  // The number of validRows.
  int32_t const numValidRows{numValidTokens * numHeadsQPerKvCta};
  // Early exit if there are no valid tokens.
  if (numValidTokens <= 0) {
    return;
  }

  // The last tokenQ index (relative to the request) processed by this CTA.
  int32_t const lastTokenIdxQ{ctaIdxQ * params.mNumTokensPerCtaQ + numValidTokens - 1};

  // The actual number of seqLenKv. Block-sparse attention uses per-KV-head sequence lengths
  // laid out as [numHeadsKv, batchSize].
  int32_t seqLenKv;
  if (params.mUseBlockSparseAttention) {
    int32_t const headIdxKv{headIdxO / params.mNumHeadsQPerKv};
    seqLenKv = params.ptrSeqLensKv[headIdxKv * params.mBatchSize + batchIdx];
  } else {
    seqLenKv = params.ptrSeqLensKv[batchIdx];
  }
  // Consider the causal-mask speculative decoding. Use the per-batch seqLenQ (not mMaxSeqLenQ)
  // so variable-length batches get the correct KV extent; these agree when seqLenQ ==
  // mMaxSeqLenQ.
  seqLenKv = max(seqLenKv - seqLenQ + lastTokenIdxQ + 1, 0);
  // Consider sparseAttnTopK and variable sparse MLA topK lengths.
  if (supportsVarSparseMlaTopKLens) {
    seqLenKv = params.ptrSparseMlaTopKLens[seqOffsetQ + ctaIdxQ * params.mNumTokensPerCtaQ];
  } else if (isTokenSparse) {
    seqLenKv = min(seqLenKv, params.mSparseAttnTopK);
  }
  // The actual number of CtasKv (TileSizeKv is always 128 for now).
  int32_t numCtasKv{min((seqLenKv + 127) / 128, params.mMaxNumCtasKv)};

  // The tileIdx in the batch/head dimension.
  int64_t const batchHeadTileIdx{
      ((batchIdx * static_cast<int32_t>(gridDim.y) + headCtaIdxO) * params.mMaxNumCtasQ + ctaIdxQ)};

  // The offset of the partialStats buffer.
  int64_t const partialStatsOffset{batchHeadTileIdx * params.mMaxNumCtasKv * TileSizePerCtaQ};
  // The offset of the partialO buffer.
  int64_t const partialOOffset{partialStatsOffset * HeadDimPerCta};
  // The offset of the softmaxStats buffer.
  int64_t const softmaxStatsOffset{
      ((seqOffsetQ + ctaIdxQ * params.mNumTokensPerCtaQ) * numCtasForAllHeads + headGrpIdxO) *
      numHeadsQPerKvCta};
  // The offset of the O buffer.
  int64_t const oOffset{softmaxStatsOffset * headDimV + headDimCtaIdxV * HeadDimPerCta};

  // The partialStats pointer.
  float2* partialStatsPtr = reinterpret_cast<float2*>(params.ptrPartialStats) + partialStatsOffset;
  // The partialO pointer.
  DtypePartialO* partialOPtr =
      reinterpret_cast<DtypePartialO*>(params.ptrPartialO) + partialOOffset;
  // The softmaxStats pointer.
  float2* softmaxStatsPtr = reinterpret_cast<float2*>(params.ptrSoftmaxStats) + softmaxStatsOffset;
  // The O pointer.
  DtypeO* oPtr = reinterpret_cast<DtypeO*>(params.ptrO) + oOffset;
  // The attentionSinks pointer.
  float const* attentionSinksPtr =
      params.ptrAttentionSinks == nullptr ? nullptr : params.ptrAttentionSinks + headIdxO;

  // Whether to store the softmax stats.
  bool const storesSoftmaxStats{params.ptrSoftmaxStats != nullptr};

  // The softmaxScaleLog2. Prefer the device-side scale when supplied.
  float const softmaxScaleLog2 = params.ptrScaleSoftmaxLog2 != nullptr ? *params.ptrScaleSoftmaxLog2
                                                                       : params.mScaleSoftmaxLog2;

  int32_t constexpr NumBytesPerPartialElt{sizeof(DtypePartialO)};
  static_assert(NumBytesPerPartialElt == 2,
                "The data type of partialO should be either fp16 or bf16.");

  // The threads in the warp-group should load different values from one partial output
  // [numValidRows, headDim], and then iterate over partial outputs from different CTAs.
  int32_t constexpr NumEltsPer16BVec{16 / NumBytesPerPartialElt};
  static_assert((HeadDimPerCta * NumBytesPerPartialElt) % 16 == 0, "Not implemented");

  // The number of unrolled iterations to issue multiple LDGs.
  int32_t constexpr UnrollSize{4};

  // The number of processed rows in one slice where each CTA will process one slice.
  int32_t constexpr NumBytesPerHeadDim{HeadDimPerCta * NumBytesPerPartialElt};
  int32_t constexpr NumBytePerSlice{NumThreadsPerCta * 16};
  static_assert(NumBytePerSlice % NumBytesPerHeadDim == 0, "Not implemented");
  int32_t constexpr NumRowsPerSlice{NumBytePerSlice / NumBytesPerHeadDim};
  // The actual number of tensor slices for the reduction.
  int32_t numSlices{(numValidRows + NumRowsPerSlice - 1) / NumRowsPerSlice};

  // The number of slices that each CTA will process.
  int32_t numSlicesPerCta{(numSlices + numCtasForReduction - 1) / numCtasForReduction};
  // The start slice index for the current CTA.
  int32_t startSliceIdx{ctaIdxForReduction * numSlicesPerCta};
  // The end slice index for the current CTA.
  int32_t endSliceIdx{min(startSliceIdx + numSlicesPerCta, numSlices)};

  // The total number of rows in the partial buffers.
  int32_t numRowsInPartialBuffers{TileSizePerCtaQ};

  // The attention sink term is evaluated in FP64 (log2e_d is a double), and all threads of a row
  // need the same value. Compute capability 10.3 runs FP64 at 1/64 of the FP32 rate, so there one
  // thread per row computes it here, from the same max (fmaxf over the same partial stats, which
  // does not depend on the order) and with the same expression, so the result is bit-identical to
  // computing it in every thread. Where FP64 is fast, this extra pass costs more than it saves.
  __shared__ float attentionSinkVals[ComputesSinkTermPerRow ? TileSizePerCtaQ : 1];
  // The first row and the number of rows processed by this CTA.
  int32_t const firstRowIdx{startSliceIdx * NumRowsPerSlice};
  int32_t const numRowsPerCta{(endSliceIdx - startSliceIdx) * NumRowsPerSlice};
  if (ComputesSinkTermPerRow && attentionSinksPtr != nullptr && numRowsPerCta > 0) {
// Wait for the primary kernel to complete.
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    for (int32_t ii = warpGrpThreadIdx; ii < numRowsPerCta; ii += NumThreadsPerCta) {
      int32_t const validRowIdx{min(firstRowIdx + ii, numValidRows - 1)};
      // The local headIdxO (see the mapping of validRowIdx in the reduction loop).
      int32_t const localHeadIdxO{groupsTokensHeadsQ ? validRowIdx % params.mNumHeadsQPerKv
                                                     : validRowIdx};
      float2 const* rowPartialStatsPtr = partialStatsPtr + validRowIdx;
      float maxVal{-FLT_MAX};
      for (int32_t jj = 0; jj < numCtasKv; jj += UnrollSize) {
#pragma unroll
        for (int32_t kk = 0; kk < UnrollSize; ++kk) {
          int32_t ctaIdxKv = min(jj + kk, numCtasKv - 1);
          maxVal = fmaxf(maxVal, rowPartialStatsPtr[ctaIdxKv * numRowsInPartialBuffers].x);
        }
      }
      attentionSinkVals[ii] = exp2f(attentionSinksPtr[localHeadIdxO] * flashinfer::math::log2e_d -
                                    maxVal * softmaxScaleLog2);
    }
    __syncthreads();
  }

  // Iterate over different slices.
  // Split the reduction work across multiple CtasKv to reduce the latency.
  for (int32_t sliceIdx = startSliceIdx; sliceIdx < endSliceIdx; ++sliceIdx) {
    // The base offset that each thread points to.
    int32_t const baseOffset{warpGrpThreadIdx * NumEltsPer16BVec};
    // The index in the row dimension.
    int32_t const rowIdx{sliceIdx * NumRowsPerSlice + (baseOffset / HeadDimPerCta)};
    // Does this thread point to a valid row ?
    bool const isValidRow{rowIdx < numValidRows};
    int32_t validRowIdx{min(rowIdx, numValidRows - 1)};
    int32_t loadRowIdx{validRowIdx};
    // The index in the headDim dimension.
    int32_t const headDimIdx{baseOffset % HeadDimPerCta};
    // The memory load offset.
    int64_t const destMemOffset{loadRowIdx * HeadDimPerCta + headDimIdx};
    // The memory store offset.
    int64_t gmemStoreOffset{validRowIdx * headDimV + headDimIdx};
    // The local headIdxO.
    int32_t localHeadIdxO{validRowIdx};
    // The rowIdx of softmaxStats.
    int32_t softmaxStatsRowIdx{validRowIdx};
    // If grouping both tokens and headsQ, map validRowIdx into tokenIdx and headIdxInGrp.
    if (groupsTokensHeadsQ) {
      int32_t tokenIdx{validRowIdx / params.mNumHeadsQPerKv};
      int32_t headIdxInGrp{validRowIdx % params.mNumHeadsQPerKv};
      localHeadIdxO = headIdxInGrp;
      softmaxStatsRowIdx = tokenIdx * params.mNumHeadsQ + headIdxInGrp;
      gmemStoreOffset = int64_t(softmaxStatsRowIdx) * headDimV + headDimIdx;
    }

// Wait for the primary kernel to complete.
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif

    // Add offset to the pointers.
    float2* localPartialStatsPtr = partialStatsPtr + loadRowIdx;
    DtypePartialO* localPartialOPtr = partialOPtr + destMemOffset;

    // Reduce max, sum and partialO vectors from different CtasKv.
    float sumVal{0.f};
    float oldMaxVal{-FLT_MAX}, maxVal{-FLT_MAX};
    float outputVals[NumEltsPer16BVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int32_t ii = 0; ii < numCtasKv; ii += UnrollSize) {
      // The partialStats array and partialO array.
      float2 partialStatsArray[UnrollSize];
      uint4 partialOArray[UnrollSize];
#pragma unroll
      for (int32_t jj = 0; jj < UnrollSize; ++jj) {
        int32_t ctaIdxKv = min(ii + jj, numCtasKv - 1);
        partialStatsArray[jj] = localPartialStatsPtr[ctaIdxKv * numRowsInPartialBuffers];
        partialOArray[jj] = *reinterpret_cast<uint4 const*>(
            localPartialOPtr + ctaIdxKv * numRowsInPartialBuffers * HeadDimPerCta);
      }
#pragma unroll
      for (int32_t jj = 0; jj < UnrollSize; ++jj) {
        // Whether the ctaIdxKv is valid.
        bool const isValidCtaIdxKv = (ii + jj) < numCtasKv;
        // The local max and sum values.
        auto partialStats = partialStatsArray[jj];
        float localMax = partialStats.x;
        float localSum = partialStats.y;
        // Update the max value.
        maxVal = fmaxf(maxVal, localMax);
        // Compute the correction scales.
        float corrScale0 = isValidCtaIdxKv ? exp2f(softmaxScaleLog2 * (oldMaxVal - maxVal)) : 1.f;
        float corrScale1 = isValidCtaIdxKv ? exp2f(softmaxScaleLog2 * (localMax - maxVal)) : 0.f;
        // Update the old max value.
        oldMaxVal = maxVal;
        // The partialO value.
        uint4 vec = partialOArray[jj];
        // Reduce sum and finalO.
        sumVal = sumVal * corrScale0 + localSum * corrScale1;
        convertToFloatAndAccumulate<DtypePartialO>(outputVals, vec, corrScale0, corrScale1);
      }
    }

    // Update the sums with the attention sink value.
    if (attentionSinksPtr != nullptr) {
      float attentionSinkVal =
          ComputesSinkTermPerRow
              ? attentionSinkVals[rowIdx - firstRowIdx]
              : exp2f(attentionSinksPtr[localHeadIdxO] * flashinfer::math::log2e_d -
                      maxVal * softmaxScaleLog2);
      // Multiply the attention sink value by 448.f if the MMA data type is e4m3 as the sum value
      // has also included the 448.f quantization scale.
      sumVal += IsE4m3Bmm ? attentionSinkVal * 448.f : attentionSinkVal;
    }

    // Stores the final softmax stats values to global memory if needed (Helix attention, which
    // splits seqLenKv across GPUs).
    if (storesSoftmaxStats && isValidRow && headDimIdx == 0) {
      // The softmaxScale.
      float softmaxScale = (softmaxScaleLog2 * (1.f / flashinfer::math::log2e_d));
      // The sumScale to unscale the 448.f quantization scale from P.
      float sumScale = IsE4m3Bmm ? (1.f / 448.f) : 1.f;
      // The final max and sum values.
      float2 stats{maxVal * softmaxScale, sumVal * sumScale};
      // Store the final max and sum values to global memory.
      reinterpret_cast<float2*>(softmaxStatsPtr)[softmaxStatsRowIdx] = stats;
    }

    // The final normalized scale.
    // If the output data type is e4m3, make sure that sumVal is divided by the quantization scale
    // (448.f), so 1.0f / (sumVal / 448.f) = 448.f / sumVal.
    float normalizedScale{IsE4m3Bmm ? (448.f / sumVal) : (1.0f / sumVal)};
    float2 normalizedScale2{normalizedScale, normalizedScale};

    // Apply the normalized scale to the reduced O values.
    for (int ii = 0; ii < NumEltsPer16BVec / 2; ++ii) {
      float2& f2 = reinterpret_cast<float2*>(outputVals)[ii];
      mul(f2, f2, normalizedScale2);
    }

    if constexpr (Dsv4OutputEpilogue) {
      static_assert(
          HeadDimPerCta % dsv4::kQuantBlock == 0 && dsv4::kQuantBlock % NumEltsPer16BVec == 0,
          "A quant block must be owned by whole lanes of one CTA");
      static_assert(NumEltsPer16BVec * sizeof(__nv_fp8_e4m3) == sizeof(uint2),
                    "The E4M3 vector store assumes 8 elements");

      int64_t const absRowIdx{softmaxStatsOffset + softmaxStatsRowIdx};
      int32_t const tokenIdx{static_cast<int32_t>(absRowIdx / params.mNumHeadsQ)};
      int32_t const headIdx{static_cast<int32_t>(absRowIdx % params.mNumHeadsQ)};
      int32_t const dimIdx{headDimCtaIdxV * HeadDimPerCta + headDimIdx};

      int32_t constexpr RopeStart{dsv4::kHeadDim - dsv4::kRopeDim};
      if (dimIdx >= RopeStart) {
        int32_t const position{params.ptrSeqLensKv[batchIdx] - seqLenQ + tokenIdx - seqOffsetQ};
        float const* cosSin{params.ptrDsv4InvRopeCosSinCache +
                            static_cast<int64_t>(position) * dsv4::kRopeDim};
#pragma unroll
        for (int32_t ii = 0; ii < NumEltsPer16BVec; ii += 2) {
          int32_t const pairIdx{(dimIdx + ii - RopeStart) >> 1};
          dsv4::inverseRopePair(outputVals[ii], outputVals[ii + 1], cosSin[pairIdx],
                                cosSin[dsv4::kRopeDim / 2 + pairIdx]);
        }
      }

      float amax{0.f};
#pragma unroll
      for (int32_t ii = 0; ii < NumEltsPer16BVec; ++ii) {
        amax = fmaxf(amax, fabsf(outputVals[ii]));
      }
#pragma unroll
      for (int32_t offset = 1; offset < dsv4::kQuantBlock / NumEltsPer16BVec; offset <<= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
      }
      int32_t const biasedExp{dsv4::ue8m0ExponentFromAmax(amax)};

      if (isValidRow) {
        int32_t const group{headIdx / dsv4::kHeadsPerGroup};
        int32_t const headInGroup{headIdx % dsv4::kHeadsPerGroup};
        float const invScale{__frcp_rn(__int_as_float(biasedExp << 23))};
        __nv_fp8_e4m3 quantized[NumEltsPer16BVec];
#pragma unroll
        for (int32_t ii = 0; ii < NumEltsPer16BVec; ++ii) {
          quantized[ii] = static_cast<__nv_fp8_e4m3>(
              fminf(fmaxf(outputVals[ii] * invScale, -dsv4::kE4m3Max), dsv4::kE4m3Max));
        }
        *reinterpret_cast<uint2*>(
            reinterpret_cast<__nv_fp8_e4m3*>(params.ptrO) +
            dsv4::valueOffset(group, tokenIdx, headInGroup, dimIdx, params.mSumOfSeqLensQ)) =
            *reinterpret_cast<uint2 const*>(quantized);
        if (dimIdx % dsv4::kQuantBlock == 0) {
          reinterpret_cast<uint8_t*>(params.ptrDsv4OScale)[dsv4::scaleByteOffset(
              group, headInGroup, tokenIdx, dimIdx / dsv4::kQuantBlock, params.mDsv4ScaleBufM)] =
              static_cast<uint8_t>(biasedExp);
        }
      }
      continue;
    }

    // Convert the float values to DtypeO, and Store it to global memory.
    if (isValidRow) {
      convertAndStoreToGmem<DtypeO>(reinterpret_cast<char*>(oPtr + gmemStoreOffset), outputVals);
    }
  }

// Trigger the secondary kernel.
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

#define SELECT_FMHA_REDUCTION_KERNEL(TileSizePerCtaQ, HeadDimPerCta)                            \
  if (kernelMeta.mDataTypeQ == DATA_TYPE_E4M3) {                                                \
    if (kernelMeta.mDataTypeO == DATA_TYPE_E4M3) {                                              \
      kernel = &fmhaReductionKernel<TileSizePerCtaQ, HeadDimPerCta, true, __nv_fp8_e4m3, half>; \
    } else if (kernelMeta.mDataTypeO == DATA_TYPE_FP16) {                                       \
      kernel = &fmhaReductionKernel<TileSizePerCtaQ, HeadDimPerCta, true, half, half>;          \
    } else if (kernelMeta.mDataTypeO == DATA_TYPE_BF16) {                                       \
      kernel = &fmhaReductionKernel<TileSizePerCtaQ, HeadDimPerCta, true, __nv_bfloat16,        \
                                    __nv_bfloat16>;                                             \
    } else {                                                                                    \
      FLASHINFER_CHECK(false, "Not implemented");                                               \
    }                                                                                           \
  } else {                                                                                      \
    FLASHINFER_CHECK(kernelMeta.mDataTypeQ == kernelMeta.mDataTypeO, "Not implemented");        \
    if (kernelMeta.mDataTypeQ == DATA_TYPE_FP16) {                                              \
      kernel = &fmhaReductionKernel<TileSizePerCtaQ, HeadDimPerCta, false, half, half>;         \
    } else if (kernelMeta.mDataTypeQ == DATA_TYPE_BF16) {                                       \
      kernel = &fmhaReductionKernel<TileSizePerCtaQ, HeadDimPerCta, false, __nv_bfloat16,       \
                                    __nv_bfloat16>;                                             \
    } else {                                                                                    \
      FLASHINFER_CHECK(false, "Not implemented");                                               \
    }                                                                                           \
  }

#define SELECT_FMHA_REDUCTION_KERNEL_WITH_HEAD_DIM_PER_CTA(HeadDimPerCta) \
  if (kernelMeta.mTileSizeQ == 64) {                                      \
    SELECT_FMHA_REDUCTION_KERNEL(64, HeadDimPerCta);                      \
  } else if (kernelMeta.mTileSizeQ == 128) {                              \
    SELECT_FMHA_REDUCTION_KERNEL(128, HeadDimPerCta);                     \
  } else {                                                                \
    FLASHINFER_CHECK(false, "Not implemented");                           \
  }

////////////////////////////////////////////////////////////////////////////////////////////////////

void runFmhaReduction(TllmGenFmhaKernelMetaInfo const& kernelMeta, KernelParams const& params,
                      int32_t multiProcessorCount, bool enable_pdl, cudaStream_t stream) {
  // Skip the kernel if not using the separate reduction kernel.
  if (!isGmemReductionWithSeparateKernel(
          static_cast<MultiCtasKvMode>(kernelMeta.mMultiCtasKvMode))) {
    return;
  }

  bool const dsv4OutputEpilogue = params.ptrDsv4OScale != nullptr;

  // This should only be enabled when using keepsMmaAbForGeneration kernel.
  FLASHINFER_CHECK(
      isKeepsMmaAbForGenerationKernel(static_cast<FmhaKernelType>(kernelMeta.mKernelType)),
      "Not implemented");
  // The tileSizeQ should be 64 or 128 and tileSizeKv should be 128 for those kernels.
  FLASHINFER_CHECK((kernelMeta.mTileSizeQ == 64 || kernelMeta.mTileSizeQ == 128) &&
                       kernelMeta.mTileSizeKv == 128,
                   "Not implemented");

  // The headDimPerCtaV.
  int32_t const headDimPerCtaV =
      kernelMeta.m2CtaMma ? kernelMeta.mHeadDimPerCtaV * 2 : kernelMeta.mHeadDimPerCtaV;
  FLASHINFER_CHECK(headDimPerCtaV == 64 || headDimPerCtaV == 128 || headDimPerCtaV == 256 ||
                       headDimPerCtaV == 512,
                   "Not implemented");

  // The number of slices for the reduction work.
  int32_t const numSlices = (headDimPerCtaV * /* bytesPerPartialElt */ 2 * kernelMeta.mTileSizeQ) /
                            (NumThreadsPerCta * 16);
  // The number of heads computed by a single CTA.
  int numHeadsPerCta{1};
  if (kernelMeta.mGroupsHeadsQ) {
    numHeadsPerCta = std::min(params.mNumHeadsQPerKv, kernelMeta.mTileSizeQ);
  }
  // The number of Ctas for all heads.
  int32_t const numCtasForAllHeads{params.mNumHeadsQ / numHeadsPerCta};
  // The number of Ctas for headDim.
  int32_t const numHeadDimCtasV{kernelMeta.mHeadDimV / headDimPerCtaV};

  // The 512 threads will split the reduction work of TileSizePerCtaQ * HeadDimPerCta.
  dim3 blockDim(NumThreadsPerCta);
  dim3 gridDim;
  // Each CTA processes one tokenQ.
  gridDim.x = params.mMaxNumCtasQ;
  // The head dimension.
  gridDim.y = numCtasForAllHeads * numHeadDimCtasV;
  // The batch dimension.
  gridDim.z = params.mBatchSize;

  // The maximum number of Ctas for the reduction work.
  // This avoids having too many waves of CTAs which can have obvious launching overheads.
  int32_t const maxNumCtasForReduction{(multiProcessorCount * 2) /
                                       static_cast<int32_t>(gridDim.x * gridDim.y * gridDim.z)};
  // The number of Ctas for the reduction work.
  int32_t const numCtasForReduction{std::min(maxNumCtasForReduction, numSlices)};
  // Launch more CTAs to split the reduction work if needed.
  gridDim.x *= numCtasForReduction;

  // The PDL attribute.
  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute[0].val.programmaticStreamSerializationAllowed = enable_pdl ? 1 : 0;
  cudaLaunchConfig_t config;
  config.gridDim = gridDim;
  config.blockDim = blockDim;
  config.stream = stream;
  config.dynamicSmemBytes = 0;
  config.attrs = attribute;
  config.numAttrs = 1;

  // Select the kernel function pointer.
  void (*kernel)(KernelParams const, bool, bool, bool, int32_t, int32_t, int32_t, int32_t) =
      nullptr;
  if (dsv4OutputEpilogue) {
    FLASHINFER_CHECK(kernelMeta.mGroupsHeadsQ && !kernelMeta.mGroupsTokensHeadsQ &&
                         kernelMeta.mTileSizeQ == 64 && headDimPerCtaV >= 128 &&
                         params.mNumHeadsQ % numHeadsPerCta == 0,
                     "Not implemented");
    if (headDimPerCtaV == 128) {
      kernel = &fmhaReductionKernel<64, 128, true, __nv_bfloat16, __nv_bfloat16, true>;
    } else if (headDimPerCtaV == 256) {
      kernel = &fmhaReductionKernel<64, 256, true, __nv_bfloat16, __nv_bfloat16, true>;
    } else {
      kernel = &fmhaReductionKernel<64, 512, true, __nv_bfloat16, __nv_bfloat16, true>;
    }
  } else if (headDimPerCtaV == 64) {
    SELECT_FMHA_REDUCTION_KERNEL_WITH_HEAD_DIM_PER_CTA(64);
  } else if (headDimPerCtaV == 128) {
    SELECT_FMHA_REDUCTION_KERNEL_WITH_HEAD_DIM_PER_CTA(128);
  } else if (headDimPerCtaV == 256) {
    SELECT_FMHA_REDUCTION_KERNEL_WITH_HEAD_DIM_PER_CTA(256);
  } else if (headDimPerCtaV == 512) {
    SELECT_FMHA_REDUCTION_KERNEL_WITH_HEAD_DIM_PER_CTA(512);
  }

  // Launch the kernel.
  bool const supportsVarSparseMlaTopKLens =
      isDynamicTokenSparseMla(static_cast<TrtllmGenSparseMlaType>(kernelMeta.mSparseAttn)) &&
      kernelMeta.mHeadDimQk == 512 && kernelMeta.mHeadDimV == 512;
  if (supportsVarSparseMlaTopKLens) {
    FLASHINFER_CHECK(params.ptrSparseMlaTopKLens != nullptr,
                     "Dynamic sparse MLA reduction requires sparseMlaTopkLengths.");
  }
  cudaLaunchKernelEx(&config, kernel, params, kernelMeta.mSparseAttn != 0,
                     kernelMeta.mGroupsTokensHeadsQ, supportsVarSparseMlaTopKLens,
                     numCtasForReduction, numCtasForAllHeads, kernelMeta.mHeadDimV,
                     numHeadDimCtasV);
  cudaError_t err = cudaGetLastError();
  FLASHINFER_CHECK(err == cudaSuccess, "Failed to launch kernel: ", cudaGetErrorString(err));
}

////////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace kernels
TRTLLM_NAMESPACE_END
