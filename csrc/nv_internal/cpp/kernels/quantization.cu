/*
 * Copyright (c) 2019-2023, NVIDIA CORPORATION.  All rights reserved.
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

#include <cuda.h>
#include <cudaTypedefs.h>
#include <float.h>

#include <cub/cub.cuh>
#include <limits>
#include <type_traits>

#include "flashinfer/trtllm/common/config.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaTypeUtils.cuh"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/common/quantTypeUtils.cuh"
#include "tensorrt_llm/common/reduceKernelUtils.cuh"
#include "tensorrt_llm/kernels/quantization.cuh"
#include "tensorrt_llm/kernels/quantization.h"

using namespace tensorrt_llm::common;

TRTLLM_NAMESPACE_BEGIN
namespace kernels {

template <typename T>
void invokeQuantization(int8_t* dst, T const* src, int64_t const size, float const* scalePtr,
                        cudaStream_t stream, int maxGridSize) {
  TLLM_CHECK_WITH_INFO(size % 4 == 0,
                       "[ERROR][invokeQuantization] size should be a multiple of 4.\n");

  int numBlocks{static_cast<int>((size + 255) / 256)};
  dim3 grid(std::min(numBlocks, maxGridSize));
  TLLM_CHECK_WITH_INFO(grid.x <= maxGridSize,
                       "[ERROR][invokeQuantization] grid max size is exceeded\n");
  dim3 block(64);
  if (std::is_same_v<T, float>) {
    quantizedKernel<<<grid, block, 0, stream>>>((char4*)dst, (float4 const*)src, size / 4,
                                                scalePtr);
  } else if (std::is_same_v<T, half>) {
    quantizedKernel<<<grid, block, 0, stream>>>((char4*)dst, (half2 const*)src, size / 4, scalePtr);
  }
#ifdef ENABLE_BF16
  else if (std::is_same_v<T, __nv_bfloat16>) {
    quantizedKernel<<<grid, block, 0, stream>>>((char4*)dst, (__nv_bfloat162 const*)src, size / 4,
                                                scalePtr);
  }
#endif
}

template void invokeQuantization<float>(int8_t* dst, float const* src, int64_t const size,
                                        float const* scalePtr, cudaStream_t stream,
                                        int maxGridSize);

template void invokeQuantization<half>(int8_t* dst, half const* src, int64_t const size,
                                       float const* scalePtr, cudaStream_t stream, int maxGridSize);

#ifdef ENABLE_BF16
template void invokeQuantization<__nv_bfloat16>(int8_t* dst, __nv_bfloat16 const* src,
                                                int64_t const size, float const* scalePtr,
                                                cudaStream_t stream, int maxGridSize);
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////////////////////////
// Helper function for grid configuration with swizzled layouts

inline int computeEffectiveRows(int m, QuantizationSFLayout layout) {
  int effectiveRows = m;
  bool isSfSwizzledLayout = (layout == QuantizationSFLayout::SWIZZLED_128x4 ||
                             layout == QuantizationSFLayout::SWIZZLED_8x4);
  if (isSfSwizzledLayout) {
    int rowTile = (layout == QuantizationSFLayout::SWIZZLED_128x4) ? 128 : 8;
    int numPaddedRows = (m + rowTile - 1) / rowTile * rowTile;  // Round up to rowTile
    effectiveRows = numPaddedRows;
  }
  return effectiveRows;
}

// Resident threads/SM if the device uses the LOADS_IN_FLIGHT=2 kernels, else 0. That is
// devices with <= 1024 threads/SM (today only SM107); major >= 10 is where the device code
// uses kSm100EltsPerThread. Cached per device.
inline int twoLoadsMaxThreadsPerSM() {
  static thread_local int cachedDevice = -1;
  static thread_local int cachedValue = 0;
  int device = -1;
  cudaGetDevice(&device);
  if (device != cachedDevice) {
    int maxThreadsPerSM = 0, major = 0;
    cudaDeviceGetAttribute(&maxThreadsPerSM, cudaDevAttrMaxThreadsPerMultiProcessor, device);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cachedValue = (major >= 10 && maxThreadsPerSM <= 1024) ? maxThreadsPerSM : 0;
    cachedDevice = device;
  }
  return cachedValue;
}

// Device-side CVT_FP16_TO_*_ELTS_PER_THREAD (the host pass sees 8).
constexpr int kSm100EltsPerThread =
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)) ? 16
                                                                                             : 8;

template <typename Fn>
void dispatchNVFP44Over6Config(std::false_type, bool disableFP4QuantFastMath, NVFP44Over6ErrMode,
                               bool, int, Fn& fn) {
  if (disableFP4QuantFastMath) {
    fn(std::true_type{}, std::false_type{});
  } else {
    fn(std::false_type{}, std::false_type{});
  }
}

template <typename DisableFP4QuantFastMathTag, int E4M3_MAX, NVFP44Over6ErrMode ERR_MODE,
          typename Fn>
void dispatchNVFP44Over6ErrFastMath(bool errUseFastMath, Fn& fn) {
  if (errUseFastMath) {
    fn(DisableFP4QuantFastMathTag{}, NVFP44Over6Config<E4M3_MAX, ERR_MODE, true>{});
  } else {
    fn(DisableFP4QuantFastMathTag{}, NVFP44Over6Config<E4M3_MAX, ERR_MODE, false>{});
  }
}

template <typename DisableFP4QuantFastMathTag, int E4M3_MAX, typename Fn>
void dispatchNVFP44Over6ErrMode(NVFP44Over6ErrMode errMode, bool errUseFastMath, Fn& fn) {
  switch (errMode) {
    case NVFP44Over6ErrMode::MAE:
      dispatchNVFP44Over6ErrFastMath<DisableFP4QuantFastMathTag, E4M3_MAX, NVFP44Over6ErrMode::MAE>(
          errUseFastMath, fn);
      break;
    case NVFP44Over6ErrMode::MSE:
      dispatchNVFP44Over6ErrFastMath<DisableFP4QuantFastMathTag, E4M3_MAX, NVFP44Over6ErrMode::MSE>(
          errUseFastMath, fn);
      break;
    default:
      TLLM_CHECK_WITH_INFO(false, "Unsupported NVFP4 4over6 error mode.");
  }
}

template <typename DisableFP4QuantFastMathTag, typename Fn>
void dispatchNVFP44Over6E4M3Max(NVFP44Over6ErrMode errMode, bool errUseFastMath, int e4m3Max,
                                Fn& fn) {
  if (e4m3Max == 256) {
    dispatchNVFP44Over6ErrMode<DisableFP4QuantFastMathTag, 256>(errMode, errUseFastMath, fn);
  } else {
    TLLM_CHECK_WITH_INFO(e4m3Max == 448, "Unsupported NVFP4 4over6 E4M3 max.");
    dispatchNVFP44Over6ErrMode<DisableFP4QuantFastMathTag, 448>(errMode, errUseFastMath, fn);
  }
}

template <typename Fn>
void dispatchNVFP44Over6Config(std::true_type, bool disableFP4QuantFastMath,
                               NVFP44Over6ErrMode errMode, bool errUseFastMath, int e4m3Max,
                               Fn& fn) {
  if (disableFP4QuantFastMath) {
    dispatchNVFP44Over6E4M3Max<std::true_type>(errMode, errUseFastMath, e4m3Max, fn);
  } else {
    dispatchNVFP44Over6E4M3Max<std::false_type>(errMode, errUseFastMath, e4m3Max, fn);
  }
}

template <typename Fn>
void dispatchConfiguredNVFP44Over6(bool use4Over6, bool disableFP4QuantFastMath,
                                   NVFP44Over6ErrMode errMode, bool errUseFastMath, int e4m3Max,
                                   Fn& fn) {
  if (use4Over6) {
    dispatchNVFP44Over6Config(std::true_type{}, disableFP4QuantFastMath, errMode, errUseFastMath,
                              e4m3Max, fn);
  } else {
    dispatchNVFP44Over6Config(std::false_type{}, disableFP4QuantFastMath, NVFP44Over6ErrMode::MAE,
                              false, 448, fn);
  }
}

template <bool USE_UE8M0, bool USE_ROW_WISE_SCALE, bool USE_INVERSE_SCALE, typename Fn>
struct FP4KernelConfigAdapter {
  Fn& fn;

  template <typename DisableFP4QuantFastMathTag, typename NVFP4ConfigTag>
  void operator()(DisableFP4QuantFastMathTag, NVFP4ConfigTag) const {
    fn(std::integral_constant<bool, USE_UE8M0>{},
       std::integral_constant<bool, USE_ROW_WISE_SCALE>{},
       std::integral_constant<bool, USE_INVERSE_SCALE>{}, DisableFP4QuantFastMathTag{},
       NVFP4ConfigTag{});
  }
};

template <BlockScaleQuantizationType QUANTIZATION_TYPE, int SF_VEC_SIZE, bool USE_ROW_WISE_SCALE,
          bool USE_INVERSE_SCALE, typename Fn>
void dispatchFP4UseUE8M0(bool useUE8M0, bool use4Over6, bool disableFP4QuantFastMath,
                         NVFP44Over6ErrMode errMode, bool errUseFastMath, int e4m3Max, Fn& fn) {
  if (useUE8M0) {
    FP4KernelConfigAdapter<true, USE_ROW_WISE_SCALE, USE_INVERSE_SCALE, Fn> adapter{fn};
    dispatchNVFP44Over6Config(std::false_type{}, disableFP4QuantFastMath, NVFP44Over6ErrMode::MAE,
                              false, 448, adapter);
  } else {
    FP4KernelConfigAdapter<false, USE_ROW_WISE_SCALE, USE_INVERSE_SCALE, Fn> adapter{fn};
    if constexpr (QUANTIZATION_TYPE == BlockScaleQuantizationType::FP16_TO_FP4 &&
                  SF_VEC_SIZE == 16) {
      dispatchConfiguredNVFP44Over6(use4Over6, disableFP4QuantFastMath, errMode, errUseFastMath,
                                    e4m3Max, adapter);
    } else {
      dispatchNVFP44Over6Config(std::false_type{}, disableFP4QuantFastMath, NVFP44Over6ErrMode::MAE,
                                false, 448, adapter);
    }
  }
}

template <BlockScaleQuantizationType QUANTIZATION_TYPE, int SF_VEC_SIZE, bool USE_ROW_WISE_SCALE,
          typename Fn>
void dispatchFP4InverseScale(bool useUE8M0, bool use4Over6, bool inverseScale,
                             bool disableFP4QuantFastMath, NVFP44Over6ErrMode errMode,
                             bool errUseFastMath, int e4m3Max, Fn& fn) {
  if (inverseScale) {
    dispatchFP4UseUE8M0<QUANTIZATION_TYPE, SF_VEC_SIZE, USE_ROW_WISE_SCALE, true>(
        useUE8M0, use4Over6, disableFP4QuantFastMath, errMode, errUseFastMath, e4m3Max, fn);
  } else {
    dispatchFP4UseUE8M0<QUANTIZATION_TYPE, SF_VEC_SIZE, USE_ROW_WISE_SCALE, false>(
        useUE8M0, use4Over6, disableFP4QuantFastMath, errMode, errUseFastMath, e4m3Max, fn);
  }
}

template <BlockScaleQuantizationType QUANTIZATION_TYPE, int SF_VEC_SIZE, typename Fn>
void dispatchFP4KernelConfig(bool useUE8M0, bool useRowWiseScale, bool use4Over6, bool inverseScale,
                             bool disableFP4QuantFastMath, NVFP44Over6ErrMode errMode,
                             bool errUseFastMath, int e4m3Max, Fn& fn) {
  if (useRowWiseScale) {
    dispatchFP4InverseScale<QUANTIZATION_TYPE, SF_VEC_SIZE, true>(useUE8M0, use4Over6, inverseScale,
                                                                  disableFP4QuantFastMath, errMode,
                                                                  errUseFastMath, e4m3Max, fn);
  } else {
    dispatchFP4InverseScale<QUANTIZATION_TYPE, SF_VEC_SIZE, false>(
        useUE8M0, use4Over6, inverseScale, disableFP4QuantFastMath, errMode, errUseFastMath,
        e4m3Max, fn);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// MXFP8 Quantization

template <typename T>
void invokeMxFP8Quantization(int b, int m, int n, int padded_n, T const* input, int64_t* output,
                             int32_t* SFOutput, QuantizationSFLayout layout,
                             int multiProcessorCount, bool enable_pdl, cudaStream_t stream) {
  if (b == 0 || m == 0 || n == 0) {
    return;  // a zero-sized grid or block is a launch error, not a no-op
  }
  // Fixed SF_VEC_SIZE as 32
  // TODO: TMA quantization for MXFP8 is not supported yet because of SF_VEC_SIZE = 32.
  static constexpr int SF_VEC_SIZE = 32;

  // Grid, Block size.
  // Each thread converts 8/16 values.
  // Two-load path: block = half a row of vectors.
  int const numColThreads = n / kSm100EltsPerThread;
  int const twoLoadsThreadsPerSM = twoLoadsMaxThreadsPerSM();
  bool const twoLoads = twoLoadsThreadsPerSM > 0 && numColThreads % 64 == 0;
  dim3 block(twoLoads ? std::min(numColThreads / 2, 512) : 128);
  int const numBlocksPerSM = twoLoads ? std::max(1, twoLoadsThreadsPerSM / int(block.x))
                                      : static_cast<int>(std::max(1u, 2048u / block.x));
  int effectiveRows = computeEffectiveRows(m, layout);
  dim3 grid(std::min(effectiveRows, multiProcessorCount * numBlocksPerSM));

  // Launch the cvt kernel.
  cudaLaunchConfig_t config;
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;
  auto launch = [&](auto kernel) {
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, b, m, n, padded_n, input, nullptr,
                                       reinterpret_cast<uint32_t*>(output),
                                       reinterpret_cast<uint32_t*>(SFOutput), layout));
  };
  if (twoLoads) {
    launch(quantize_with_block_size<BlockScaleQuantizationType::FP16_TO_MXFP8, T, SF_VEC_SIZE, true,
                                    false, false, false, std::false_type, 2>);
  } else {
    launch(
        quantize_with_block_size<BlockScaleQuantizationType::FP16_TO_MXFP8, T, SF_VEC_SIZE, true>);
  }
}

template <typename T>
void invokeSiluAndMulMxFP8Quantization(int numExperts, int m, int n, int padded_n, T const* input,
                                       int32_t const* mask, bool use_silu_and_mul, uint8_t* output,
                                       uint32_t* SFOutput, int multiProcessorCount, bool enable_pdl,
                                       cudaStream_t stream) {
  TLLM_CHECK_WITH_INFO(numExperts >= 0 && m >= 0, "numExperts and m must be >= 0");
  TLLM_CHECK_WITH_INFO(n > 0 && n % 32 == 0, "n must be a positive multiple of 32");
  TLLM_CHECK_WITH_INFO(padded_n >= n && padded_n % 128 == 0,
                       "padded_n must be a multiple of 128 and >= n");
  if (numExperts == 0 || m == 0) {
    return;
  }
  // Vector accesses: 16 input values per load, 16 output bytes per store.
  constexpr size_t kInputAlignment = sizeof(T) * 16;
  TLLM_CHECK_WITH_INFO(reinterpret_cast<uintptr_t>(input) % kInputAlignment == 0,
                       "input must be %zu-byte aligned", kInputAlignment);
  constexpr size_t kOutputAlignment = 16;
  TLLM_CHECK_WITH_INFO(reinterpret_cast<uintptr_t>(output) % kOutputAlignment == 0,
                       "output must be %zu-byte aligned", kOutputAlignment);

  // A thread converts 16 values. blockDim.x is a multiple of 32 that covers a row in the fewest
  // balanced passes; narrow rows stack along y.
  constexpr int kMaxBlockThreads = 256;
  int const numColThreads = padded_n / 16;
  int const numColPasses = (numColThreads + kMaxBlockThreads - 1) / kMaxBlockThreads;
  int const blockX = PadUpFn((numColThreads + numColPasses - 1) / numColPasses, 32);
  int const blockY = std::max(1, kMaxBlockThreads / blockX);
  dim3 const block(blockX, blockY);

  // The mask is read on the device, so the grid covers all numExperts * m rows, capped at one wave
  // of resident blocks; the kernel spreads the valid rows over it.
  int64_t const numRows = static_cast<int64_t>(numExperts) * m;
  TLLM_CHECK_WITH_INFO(numRows <= std::numeric_limits<int32_t>::max(),
                       "numExperts * m must fit in int32");
  size_t const smemBytes = (numExperts + 1) * sizeof(int32_t);
  constexpr size_t kMaxSmemBytes = 48 * 1024;
  TLLM_CHECK_WITH_INFO(smemBytes <= kMaxSmemBytes, "numExperts must be at most %zu",
                       kMaxSmemBytes / sizeof(int32_t) - 1);
  auto const kernel =
      use_silu_and_mul ? cvt_fp16_to_mxfp8_expert<T, true> : cvt_fp16_to_mxfp8_expert<T, false>;
  int numBlocksPerSM = 0;
  TLLM_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSM, kernel,
                                                                blockX * blockY, smemBytes));
  int64_t const numRowBlocks = (numRows + blockY - 1) / blockY;
  dim3 const grid(static_cast<unsigned>(
      std::min<int64_t>(numRowBlocks, multiProcessorCount * std::max(1, numBlocksPerSM))));

  launchWithPdlWhenEnabled("cvt_fp16_to_mxfp8_expert", enable_pdl, kernel, grid, block, smemBytes,
                           stream, numExperts, m, n, padded_n, input, mask, output, SFOutput);
}

// Do per-token (row) quantization from fp16/bf16/fp32 to int8/fp8_e4m3.
template <typename T, typename QuantT>
void invokePerTokenQuantization(QuantT* dst, T const* src, int64_t const numRows,
                                int64_t const numCols, float const* clampPtr, float* scalePtr,
                                float* sumPtr, QuantMode quantMode, cudaStream_t stream) {
  // each block is responsible for a single row
  dim3 const block(512);
  dim3 const grid(numRows);

  // The number of elements in the packed uint4 vec.
  static constexpr int NUM_ELTS_PER_VEC = sizeof(uint4) / sizeof(T);
  TLLM_CHECK_WITH_INFO(numCols % NUM_ELTS_PER_VEC == 0, "Not supported.");

  // Cache vectors to smem to avoid reloading.
  size_t const dynamicSmemSz = numCols * sizeof(T);
  // Need to check if smem capacity is enough.
  bool useSmem = true;
  if (dynamicSmemSz >= 48 * 1024) {
    cudaError_t res =
        cudaFuncSetAttribute(perTokenQuantization<T, QuantT, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, dynamicSmemSz);
    // Fall back to reloading-reversion if smem is not enough.
    useSmem = (res == cudaSuccess);
  }

  // Enable min_scaling_factor if it is fp8 rowwise per-token quantization.
  bool hasFp8MinScaling = quantMode.hasFp8RowWise();
  // Do we use smem ?
  if (useSmem) {
    perTokenQuantization<T, QuantT, true><<<grid, block, dynamicSmemSz, stream>>>(
        dst, src, numRows, numCols, clampPtr, scalePtr, sumPtr, hasFp8MinScaling);
  } else {
    perTokenQuantization<T, QuantT, false><<<grid, block, 0, stream>>>(
        dst, src, numRows, numCols, clampPtr, scalePtr, sumPtr, hasFp8MinScaling);
  }
}

#define INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(T, QuantT)                                    \
  template void invokePerTokenQuantization(QuantT* dst, const T* src, const int64_t numRows,    \
                                           const int64_t numCols, float const* clampPtr,        \
                                           float* scalePtr, float* sumPtr, QuantMode quantMode, \
                                           cudaStream_t stream)

INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(float, int8_t);
INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(half, int8_t);
#ifdef ENABLE_BF16
INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(__nv_bfloat16, int8_t);
#endif

#ifdef ENABLE_FP8
INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(float, __nv_fp8_e4m3);
INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(half, __nv_fp8_e4m3);
#ifdef ENABLE_BF16
INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(__nv_bfloat16, __nv_fp8_e4m3);
#endif
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// TMA tensor map creation helpers

template <typename T>
CUtensorMap make_3d_tma_copy_desc(T* global_address, uint64_t gmem_dim[3],
                                  uint64_t stride_in_bytes[2], uint32_t smem_dim[3],
                                  CUtensorMapSwizzle swizzle_type) {
  CUtensorMap tensor_map{};
  constexpr uint32_t rank = 3;
  uint32_t elem_strides[rank] = {1, 1, 1};

  // Get pointer to cuTensorMapEncodeTiled
  cudaDriverEntryPointQueryResult driver_status;
  void* cuTensorMapEncodeTiled_ptr = nullptr;

#if CUDA_VERSION >= 12050
  cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &cuTensorMapEncodeTiled_ptr, 12000,
                                   cudaEnableDefault, &driver_status);
#else
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &cuTensorMapEncodeTiled_ptr, cudaEnableDefault,
                          &driver_status);
#endif

  if (driver_status != cudaDriverEntryPointSuccess) {
    TLLM_CHECK_WITH_INFO(false, "Failed to get cuTensorMapEncodeTiled entry point");
  }

  auto encode_func =
      reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(cuTensorMapEncodeTiled_ptr);

  CUtensorMapDataType data_type;
  if constexpr (std::is_same_v<T, half>) {
    data_type = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    data_type = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  } else if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
    data_type = CU_TENSOR_MAP_DATA_TYPE_UINT8;
  } else {
    data_type = CU_TENSOR_MAP_DATA_TYPE_UINT8;
  }

  CUresult result =
      encode_func(&tensor_map, data_type, rank, global_address, gmem_dim, stride_in_bytes, smem_dim,
                  elem_strides, CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle_type,
                  CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
                  CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TLLM_CHECK_WITH_INFO(result == CUDA_SUCCESS, "Failed to encode TMA tensor map");
  return tensor_map;
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Per-token Nvfp4 kernel

template <typename T, QuantizationSFLayout SF_LAYOUT>
struct Nvfp4QuantAndPerTokenScaleLauncher {
  static constexpr uint32_t BLOCK_SIZE = 128;

  uint32_t m;
  uint32_t n;
  T const* input;
  float globalScaleInv;
  int32_t* expandedIdxToPermutedIdx;
  uint8_t* weightOutput;
  uint8_t* scaleOutput;
  float* perTokenScaleOutput;
  uint32_t smem_size;
  dim3 block;
  dim3 grid;
  cudaStream_t stream;
  bool enable_pdl;
  float const* globalScaleInvPtr;

  template <typename DisableFP4QuantFastMathTag, typename NVFP4ConfigTag>
  void operator()(DisableFP4QuantFastMathTag, NVFP4ConfigTag) const {
    if constexpr (std::is_same_v<T, float>) {
      TLLM_CHECK_WITH_INFO(!IsNVFP44Over6Config<NVFP4ConfigTag>::value,
                           "NVFP4 4over6 requires fp16 or bf16 input");
      nvfp4QuantAndPerTokenScaleFP32Kernel<BLOCK_SIZE, SF_LAYOUT>
          <<<grid, block, smem_size, stream>>>(m, n, input, globalScaleInv,
                                               expandedIdxToPermutedIdx, weightOutput, scaleOutput,
                                               perTokenScaleOutput);
    } else {
      launchWithPdlWhenEnabled(
          "nvfp4QuantAndPerTokenScaleKernel", enable_pdl,
          nvfp4QuantAndPerTokenScaleKernel<T, BLOCK_SIZE, SF_LAYOUT, /*CACHE_INPUT*/ false,
                                           DisableFP4QuantFastMathTag::value, NVFP4ConfigTag>,
          grid, block, smem_size, stream, m, n, input, globalScaleInv, expandedIdxToPermutedIdx,
#if defined(FLASHINFER_FP4_SOFTWARE_CVT)
          weightOutput, scaleOutput, perTokenScaleOutput, globalScaleInvPtr);
#else
          weightOutput, scaleOutput, perTokenScaleOutput);
#endif
    }
  }
};

template <typename T, QuantizationSFLayout SF_LAYOUT>
void dispatchNvfp4QuantAndPerTokenScale(bool use4Over6, bool disableFP4QuantFastMath,
                                        NVFP44Over6ErrMode errMode, bool errUseFastMath,
                                        int e4m3Max, uint32_t m, uint32_t n, T const* input,
                                        float globalScaleInv, int32_t* expandedIdxToPermutedIdx,
                                        uint8_t* weightOutput, uint8_t* scaleOutput,
                                        float* perTokenScaleOutput, uint32_t smem_size, dim3 block,
                                        dim3 grid, cudaStream_t stream, bool enable_pdl,
                                        float const* globalScaleInvPtr) {
  Nvfp4QuantAndPerTokenScaleLauncher<T, SF_LAYOUT> launcher{m,
                                                            n,
                                                            input,
                                                            globalScaleInv,
                                                            expandedIdxToPermutedIdx,
                                                            weightOutput,
                                                            scaleOutput,
                                                            perTokenScaleOutput,
                                                            smem_size,
                                                            block,
                                                            grid,
                                                            stream,
                                                            enable_pdl,
                                                            globalScaleInvPtr};
  dispatchConfiguredNVFP44Over6(use4Over6, disableFP4QuantFastMath, errMode, errUseFastMath,
                                e4m3Max, launcher);
}

template <typename T>
void invokeNvfp4QuantAndPerTokenScale(uint32_t m, uint32_t n, T const* input, float globalScaleInv,
                                      int32_t* expandedIdxToPermutedIdx, uint8_t* weightOutput,
                                      uint8_t* scaleOutput, float* perTokenScaleOutput,
                                      QuantizationSFLayout sfLayout, NVFP4RecipeSpec const& recipe,
                                      cudaStream_t stream, bool enable_pdl,
                                      float const* globalScaleInvPtr) {
  // Kernel packs 16 values per thread via PackedVec load/store.
  TLLM_CHECK_WITH_INFO(n % 16 == 0, "n must be a multiple of 16 for NVFP4 quantization");
#if defined(FLASHINFER_FP4_SOFTWARE_CVT)
  TLLM_CHECK(!(globalScaleInvPtr && std::is_same_v<T, float>));  // Only fp16/bf16 kernels read it.
#else
  TLLM_CHECK(!globalScaleInvPtr);
#endif
  // currently, nvfp4 per-token quantization kernel is only used on sm100f so always load 256bit.
  constexpr uint32_t ELTS_PER_THREAD = std::is_same_v<T, float> ? 8 : 16;
  constexpr uint32_t BLOCK_SIZE = 128;
  uint32_t smem_size;
  if constexpr (std::is_same_v<T, float>) {
    // fp32 path caches per-vec scales (n/SF_VEC_SIZE floats, but we conservatively allocate
    smem_size = n / ELTS_PER_THREAD * sizeof(float);
  } else {
    // caching input in shared memory doesn't improve speed.
    smem_size = 0;
  }
  dim3 block(BLOCK_SIZE);
  dim3 grid(m);
  // FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH is a separate knob and stays env-driven.
  bool const disableFP4QuantFastMath = tensorrt_llm::common::getEnvDisableFP4QuantFastMath();

#define DISPATCH_NVFP4_PER_TOKEN_LAYOUT(SF_LAYOUT)                                         \
  dispatchNvfp4QuantAndPerTokenScale<T, SF_LAYOUT>(                                        \
      recipe.use4Over6, disableFP4QuantFastMath, recipe.errMode, recipe.errUseFastMath,    \
      recipe.e4m3Max, m, n, input, globalScaleInv, expandedIdxToPermutedIdx, weightOutput, \
      scaleOutput, perTokenScaleOutput, smem_size, block, grid, stream, enable_pdl,        \
      globalScaleInvPtr)

  switch (sfLayout) {
    case QuantizationSFLayout::LINEAR:
      DISPATCH_NVFP4_PER_TOKEN_LAYOUT(QuantizationSFLayout::LINEAR);
      break;
    case QuantizationSFLayout::SWIZZLED_128x4:
      DISPATCH_NVFP4_PER_TOKEN_LAYOUT(QuantizationSFLayout::SWIZZLED_128x4);
      break;
    case QuantizationSFLayout::SWIZZLED_8x4:
      DISPATCH_NVFP4_PER_TOKEN_LAYOUT(QuantizationSFLayout::SWIZZLED_8x4);
      break;
    default:
      TLLM_CHECK_WITH_INFO(false,
                           "Unsupported QuantizationSFLayout. Supported values are: LINEAR,"
                           " SWIZZLED_128x4 and SWIZZLED_8x4.");
  }

#undef DISPATCH_NVFP4_PER_TOKEN_LAYOUT
}

// Instantiate the function.
template void invokeNvfp4QuantAndPerTokenScale<float>(
    uint32_t m, uint32_t n, float const* input, float globalScaleInv,
    int32_t* expandedIdxToPermutedIdx, uint8_t* weightOutput, uint8_t* scaleOutput,
    float* perTokenScaleOutput, QuantizationSFLayout sfLayout, NVFP4RecipeSpec const& recipe,
    cudaStream_t stream, bool enable_pdl, float const* globalScaleInvPtr);
template void invokeNvfp4QuantAndPerTokenScale<half>(
    uint32_t m, uint32_t n, half const* input, float globalScaleInv,
    int32_t* expandedIdxToPermutedIdx, uint8_t* weightOutput, uint8_t* scaleOutput,
    float* perTokenScaleOutput, QuantizationSFLayout sfLayout, NVFP4RecipeSpec const& recipe,
    cudaStream_t stream, bool enable_pdl, float const* globalScaleInvPtr);
#ifdef ENABLE_BF16
template void invokeNvfp4QuantAndPerTokenScale<__nv_bfloat16>(
    uint32_t m, uint32_t n, __nv_bfloat16 const* input, float globalScaleInv,
    int32_t* expandedIdxToPermutedIdx, uint8_t* weightOutput, uint8_t* scaleOutput,
    float* perTokenScaleOutput, QuantizationSFLayout sfLayout, NVFP4RecipeSpec const& recipe,
    cudaStream_t stream, bool enable_pdl, float const* globalScaleInvPtr);
#endif

// One warp per expanded row. Reads the layout nvfp4QuantAndPerTokenScaleKernel writes:
// n / 2 bytes of packed E2M1 and n / 16 E4M3 scales per permuted row.
template <QuantizationSFLayout SF_LAYOUT>
__global__ void nvfp4PermutedRowsToExpandedKernel(uint32_t m, uint32_t n,
                                                  int32_t const* expandedIdxToPermutedIdx,
                                                  uint8_t const* weight, uint8_t const* scale,
                                                  float const* perTokenScale, uint8_t* weightOut,
                                                  uint8_t* scaleOut, float* perTokenScaleOut) {
  constexpr uint32_t SF_VEC_SIZE = 16;
  uint32_t const lane = threadIdx.x % 32;
  int64_t const expandedIdx = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (expandedIdx >= m) {
    return;
  }
  int32_t const permutedIdx = expandedIdxToPermutedIdx[expandedIdx];
  bool const valid = permutedIdx >= 0;
  // One scale block covers 16 elements, i.e. one 8-byte word of packed E2M1.
  uint32_t const numVecs = n / SF_VEC_SIZE;
  auto* dst = reinterpret_cast<uint2*>(weightOut) + expandedIdx * numVecs;
  auto const* src =
      reinterpret_cast<uint2 const*>(weight) + int64_t(valid ? permutedIdx : 0) * numVecs;
  for (uint32_t vecIdx = lane; vecIdx < numVecs; vecIdx += 32) {
    uint8_t sf = 0;
    if (valid) {
      int64_t sfOffset;
      if constexpr (SF_LAYOUT == QuantizationSFLayout::SWIZZLED_128x4) {
        sfOffset = get_sf_out_offset_128x4(permutedIdx, vecIdx, numVecs);
      } else if constexpr (SF_LAYOUT == QuantizationSFLayout::SWIZZLED_8x4) {
        sfOffset = get_sf_out_offset_8x4(permutedIdx, vecIdx, numVecs);
      } else {
        sfOffset = int64_t(permutedIdx) * numVecs + vecIdx;
      }
      sf = scale[sfOffset];
    }
    dst[vecIdx] = valid ? src[vecIdx] : make_uint2(0, 0);
    scaleOut[expandedIdx * numVecs + vecIdx] = sf;
  }
  if (lane == 0) {
    perTokenScaleOut[expandedIdx] = valid ? perTokenScale[permutedIdx] : 0.f;
  }
}

void invokeNvfp4PermutedRowsToExpanded(uint32_t m, uint32_t n,
                                       int32_t const* expandedIdxToPermutedIdx,
                                       uint8_t const* weight, uint8_t const* scale,
                                       float const* perTokenScale, QuantizationSFLayout sfLayout,
                                       uint8_t* weightOut, uint8_t* scaleOut,
                                       float* perTokenScaleOut, cudaStream_t stream) {
  TLLM_CHECK_WITH_INFO(n % 16 == 0, "n must be a multiple of 16 for NVFP4");
  if (m == 0) {
    return;
  }
  constexpr uint32_t kRowsPerBlock = 8;

#define LAUNCH_NVFP4_PERMUTED_ROWS_TO_EXPANDED(SF_LAYOUT)                                    \
  nvfp4PermutedRowsToExpandedKernel<SF_LAYOUT>                                               \
      <<<(m + kRowsPerBlock - 1) / kRowsPerBlock, kRowsPerBlock * 32, 0, stream>>>(          \
          m, n, expandedIdxToPermutedIdx, weight, scale, perTokenScale, weightOut, scaleOut, \
          perTokenScaleOut)

  switch (sfLayout) {
    case QuantizationSFLayout::LINEAR:
      LAUNCH_NVFP4_PERMUTED_ROWS_TO_EXPANDED(QuantizationSFLayout::LINEAR);
      break;
    case QuantizationSFLayout::SWIZZLED_128x4:
      LAUNCH_NVFP4_PERMUTED_ROWS_TO_EXPANDED(QuantizationSFLayout::SWIZZLED_128x4);
      break;
    case QuantizationSFLayout::SWIZZLED_8x4:
      LAUNCH_NVFP4_PERMUTED_ROWS_TO_EXPANDED(QuantizationSFLayout::SWIZZLED_8x4);
      break;
    default:
      TLLM_CHECK_WITH_INFO(false,
                           "Unsupported QuantizationSFLayout. Supported values are: LINEAR,"
                           " SWIZZLED_128x4 and SWIZZLED_8x4.");
  }

#undef LAUNCH_NVFP4_PERMUTED_ROWS_TO_EXPANDED
}

template <typename T, QuantizationSFLayout SF_LAYOUT>
struct Nvfp4QuantWithStaticScaleLauncher {
  static constexpr uint32_t BLOCK_SIZE = 128;
  uint32_t m;
  uint32_t n;
  T const* input;
  float globalEncodeScale;
  int32_t* expandedIdxToPermutedIdx;
  uint8_t* weightOutput;
  uint8_t* scaleOutput;
  dim3 block;
  dim3 grid;
  cudaStream_t stream;
  bool enable_pdl;

  template <typename DisableFP4QuantFastMathTag, typename NVFP4ConfigTag>
  void operator()(DisableFP4QuantFastMathTag, NVFP4ConfigTag) const {
    launchWithPdlWhenEnabled(
        "nvfp4QuantWithStaticScaleKernel", enable_pdl,
        nvfp4QuantWithStaticScaleKernel<T, BLOCK_SIZE, SF_LAYOUT, DisableFP4QuantFastMathTag::value,
                                        NVFP4ConfigTag>,
        grid, block, 0, stream, m, n, input, globalEncodeScale, expandedIdxToPermutedIdx,
        weightOutput, scaleOutput);
  }
};

template <typename T, QuantizationSFLayout SF_LAYOUT>
void dispatchNvfp4QuantWithStaticScale(bool use4Over6, bool disableFP4QuantFastMath,
                                       NVFP44Over6ErrMode errMode, bool errUseFastMath, int e4m3Max,
                                       uint32_t m, uint32_t n, T const* input,
                                       float globalEncodeScale, int32_t* expandedIdxToPermutedIdx,
                                       uint8_t* weightOutput, uint8_t* scaleOutput, dim3 block,
                                       dim3 grid, cudaStream_t stream, bool enable_pdl) {
  Nvfp4QuantWithStaticScaleLauncher<T, SF_LAYOUT> launcher{m,
                                                           n,
                                                           input,
                                                           globalEncodeScale,
                                                           expandedIdxToPermutedIdx,
                                                           weightOutput,
                                                           scaleOutput,
                                                           block,
                                                           grid,
                                                           stream,
                                                           enable_pdl};
  dispatchConfiguredNVFP44Over6(use4Over6, disableFP4QuantFastMath, errMode, errUseFastMath,
                                e4m3Max, launcher);
}

template <typename T>
void invokeNvfp4QuantWithStaticScale(uint32_t m, uint32_t n, T const* input,
                                     float globalEncodeScale, int32_t* expandedIdxToPermutedIdx,
                                     uint8_t* weightOutput, uint8_t* scaleOutput,
                                     QuantizationSFLayout sfLayout, NVFP4RecipeSpec const& recipe,
                                     cudaStream_t stream, bool enable_pdl) {
  TLLM_CHECK_WITH_INFO(n % 16 == 0, "n must be a multiple of 16 for NVFP4 quantization");
  constexpr uint32_t BLOCK_SIZE = 128;
  dim3 block(BLOCK_SIZE);
  dim3 grid(m);
  bool const disableFP4QuantFastMath = tensorrt_llm::common::getEnvDisableFP4QuantFastMath();

#define DISPATCH_NVFP4_STATIC_SCALE_LAYOUT(SF_LAYOUT)                                              \
  dispatchNvfp4QuantWithStaticScale<T, SF_LAYOUT>(                                                 \
      recipe.use4Over6, disableFP4QuantFastMath, recipe.errMode, recipe.errUseFastMath,            \
      recipe.e4m3Max, m, n, input, globalEncodeScale, expandedIdxToPermutedIdx, weightOutput,      \
      scaleOutput, block, grid, stream, enable_pdl)

  switch (sfLayout) {
    case QuantizationSFLayout::LINEAR:
      DISPATCH_NVFP4_STATIC_SCALE_LAYOUT(QuantizationSFLayout::LINEAR);
      break;
    case QuantizationSFLayout::SWIZZLED_128x4:
      DISPATCH_NVFP4_STATIC_SCALE_LAYOUT(QuantizationSFLayout::SWIZZLED_128x4);
      break;
    case QuantizationSFLayout::SWIZZLED_8x4:
      DISPATCH_NVFP4_STATIC_SCALE_LAYOUT(QuantizationSFLayout::SWIZZLED_8x4);
      break;
    default:
      TLLM_CHECK_WITH_INFO(false,
                           "Unsupported QuantizationSFLayout. Supported values are: LINEAR,"
                           " SWIZZLED_128x4 and SWIZZLED_8x4.");
  }

#undef DISPATCH_NVFP4_STATIC_SCALE_LAYOUT
}

template void invokeNvfp4QuantWithStaticScale<half>(uint32_t m, uint32_t n, half const* input,
                                                    float globalEncodeScale,
                                                    int32_t* expandedIdxToPermutedIdx,
                                                    uint8_t* weightOutput, uint8_t* scaleOutput,
                                                    QuantizationSFLayout sfLayout,
                                                    NVFP4RecipeSpec const& recipe,
                                                    cudaStream_t stream, bool enable_pdl);
#ifdef ENABLE_BF16
template void invokeNvfp4QuantWithStaticScale<__nv_bfloat16>(
    uint32_t m, uint32_t n, __nv_bfloat16 const* input, float globalEncodeScale,
    int32_t* expandedIdxToPermutedIdx, uint8_t* weightOutput, uint8_t* scaleOutput,
    QuantizationSFLayout sfLayout, NVFP4RecipeSpec const& recipe, cudaStream_t stream,
    bool enable_pdl);
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// FP4/MXFP8 Quantization

// The TMA kernel's work items are (batch, row tile) pairs over the rows its SF layout pads to.
template <typename T>
int64_t tmaWorkTiles(int b, int m, QuantizationSFLayout layout) {
  constexpr int rowTile = TmaKernelTraits<T>::TMA_ROW_TILE;
  int64_t rowTiles = (computeEffectiveRows(m, layout) + rowTile - 1) / rowTile;
  return rowTiles * std::max(b, 1);
}

// Filling and draining the TMA pipeline costs ~2 us more than the vectorized kernel's launch, which
// its higher bandwidth repays only on large inputs: ~32 MiB on B200 and RTX 5080 (cold L2). Its
// grid spans the work tiles, which must also give every SM one. SM107 breaks even by total rows.
template <typename T>
bool useTmaQuantization(int b, int m, int n, QuantizationSFLayout layout, int multiProcessorCount) {
  if (m < 1024 || n % TmaKernelTraits<T>::TMA_COL_CHUNK != 0) {
    return false;
  }
  thread_local int const smVersion = tensorrt_llm::common::getSMVersion();
  if (smVersion == 107) {
    return static_cast<int64_t>(b) * m >=
           (layout == QuantizationSFLayout::SWIZZLED_128x4 ? 2048 : 3072);
  }
  constexpr int64_t kMinTmaInputBytes = 32ll << 20;
  return tmaWorkTiles<T>(b, m, layout) >= multiProcessorCount &&
         static_cast<int64_t>(b) * m * n * sizeof(T) >= kMinTmaInputBytes;
}

template <BlockScaleQuantizationType QUANTIZATION_TYPE, typename T, int SF_VEC_SIZE>
struct FP4QuantizationTmaLauncher {
  cudaLaunchConfig_t* config;
  size_t smem_size;
  int b;
  int m;
  int n;
  T const* input;
  float const* SFScale;
  int64_t* output;
  int32_t* SFOutput;
  QuantizationSFLayout layout;
  CUtensorMap tensor_map;

  template <typename UseUE8M0Tag, typename UseRowWiseScaleTag, typename UseInverseScaleTag,
            typename DisableFP4QuantFastMathTag, typename NVFP4ConfigTag>
  void operator()(UseUE8M0Tag, UseRowWiseScaleTag, UseInverseScaleTag, DisableFP4QuantFastMathTag,
                  NVFP4ConfigTag) const {
    auto* kernel_instance =
        &quantize_with_block_size_tma<QUANTIZATION_TYPE, T, SF_VEC_SIZE, UseUE8M0Tag::value,
                                      UseRowWiseScaleTag::value, UseInverseScaleTag::value,
                                      DisableFP4QuantFastMathTag::value, NVFP4ConfigTag>;
    cudaFuncSetAttribute(kernel_instance, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(config, kernel_instance, b, m, n, n, input, SFScale,
                                       reinterpret_cast<uint32_t*>(output),
                                       reinterpret_cast<uint32_t*>(SFOutput), layout, tensor_map));
  }
};

template <BlockScaleQuantizationType QUANTIZATION_TYPE, typename T, int SF_VEC_SIZE>
struct FP4QuantizationLauncher {
  int b;
  int m;
  int n;
  T const* input;
  float const* SFScale;
  int64_t* output;
  int32_t* SFOutput;
  QuantizationSFLayout layout;
  dim3 grid;
  dim3 block;
  cudaStream_t stream;
  cudaLaunchConfig_t* config;
  bool twoLoads = false;

  template <typename UseUE8M0Tag, typename UseRowWiseScaleTag, typename UseInverseScaleTag,
            typename DisableFP4QuantFastMathTag, typename NVFP4ConfigTag>
  void operator()(UseUE8M0Tag, UseRowWiseScaleTag, UseInverseScaleTag, DisableFP4QuantFastMathTag,
                  NVFP4ConfigTag) const {
    auto* kernel_instance =
        &quantize_with_block_size<QUANTIZATION_TYPE, T, SF_VEC_SIZE, UseUE8M0Tag::value,
                                  UseRowWiseScaleTag::value, UseInverseScaleTag::value,
                                  DisableFP4QuantFastMathTag::value, NVFP4ConfigTag>;
    if constexpr (QUANTIZATION_TYPE == BlockScaleQuantizationType::FP16_TO_FP4) {
      if constexpr (SF_VEC_SIZE == 32) {
        if (twoLoads) {
          kernel_instance =
              &quantize_with_block_size<QUANTIZATION_TYPE, T, SF_VEC_SIZE, UseUE8M0Tag::value,
                                        UseRowWiseScaleTag::value, UseInverseScaleTag::value,
                                        DisableFP4QuantFastMathTag::value, NVFP4ConfigTag, 2>;
        }
      }
      TLLM_CUDA_CHECK(cudaLaunchKernelEx(config, kernel_instance, b, m, n, n, input, SFScale,
                                         reinterpret_cast<uint32_t*>(output),
                                         reinterpret_cast<uint32_t*>(SFOutput), layout));
    } else {
      kernel_instance<<<grid, block, 0, stream>>>(b, m, n, n, input, SFScale,
                                                  reinterpret_cast<uint32_t*>(output),
                                                  reinterpret_cast<uint32_t*>(SFOutput), layout);
    }
  }
};

// Helper function to launch TMA quantization kernel
template <BlockScaleQuantizationType quantization_type, typename T, int SF_VEC_SIZE>
void launchFP4QuantizationTma(int b, int m, int n, T const* input, float const* SFScale,
                              int64_t* output, int32_t* SFOutput, bool useUE8M0,
                              QuantizationSFLayout layout, int multiProcessorCount, bool enable_pdl,
                              bool use_row_wise_scale, bool use4Over6, bool inverse_scale,
                              bool disableFP4QuantFastMath, NVFP44Over6ErrMode errMode,
                              bool errUseFastMath, int e4m3Max, cudaStream_t stream) {
  using Traits = TmaKernelTraits<T>;
  constexpr int TMA_ROW_TILE = Traits::TMA_ROW_TILE;
  constexpr int TMA_COL_TILE = Traits::TMA_COL_TILE;
  constexpr int NUM_CONSUMER_WARPS = 8;

  // Grid and block configuration for TMA kernel
  // TMA kernel uses 288 threads: 1 producer warp + 8 consumer warps
  dim3 block(288);
  dim3 grid(static_cast<unsigned>(
      std::min<int64_t>(tmaWorkTiles<T>(b, m, layout), multiProcessorCount * 2)));

  // Dynamic shared memory size
  size_t smem_size = get_tma_smem_size<T>();

  // Create 3D TMA tensor map descriptor
  // The TMA kernel loads a box of [TMA_COL_TILE, TMA_ROW_TILE, NUM_CONSUMER_WARPS] elements per TMA
  // call Global tensor is treated as [TMA_COL_TILE, B*M, num_tiles] where num_tiles = N /
  // TMA_COL_TILE. We use b * m (not b * effectiveRows) because batches are stored contiguously
  // without padding between them.
  int num_col_tiles = (n + TMA_COL_TILE - 1) / TMA_COL_TILE;
  uint64_t gmem_dim[3] = {
      static_cast<uint64_t>(TMA_COL_TILE),  // Elements per tile (contiguous in memory)
      static_cast<uint64_t>(b * m),         // Total rows across all batches
      static_cast<uint64_t>(num_col_tiles)  // Number of column tiles
  };
  uint64_t stride_in_bytes[2] = {
      static_cast<uint64_t>(n * sizeof(T)),            // Stride between rows (in bytes)
      static_cast<uint64_t>(TMA_COL_TILE * sizeof(T))  // Stride between tiles (in bytes)
  };
  uint32_t smem_dim[3] = {
      static_cast<uint32_t>(TMA_COL_TILE),       // Elements loaded per tile
      static_cast<uint32_t>(TMA_ROW_TILE),       // Rows loaded per TMA call
      static_cast<uint32_t>(NUM_CONSUMER_WARPS)  // Number of tiles loaded (for 8 consumer warps)
  };

  // CUtensorMap carries the alignment required by the CUDA headers.
  // Use SWIZZLE_128B for half/bf16 (2-byte types), SWIZZLE_NONE for FP8 (1-byte types)
  constexpr CUtensorMapSwizzle swizzle_type =
      (std::is_same_v<T, half> || std::is_same_v<T, __nv_bfloat16>)
          ? CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B
          : CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE;
  CUtensorMap tensor_map = make_3d_tma_copy_desc(const_cast<T*>(input), gmem_dim, stride_in_bytes,
                                                 smem_dim, swizzle_type);

  // Select and launch the TMA kernel
  cudaLaunchConfig_t config;
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem_size;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;

  FP4QuantizationTmaLauncher<quantization_type, T, SF_VEC_SIZE> launcher{
      &config, smem_size, b, m, n, input, SFScale, output, SFOutput, layout, tensor_map};

  dispatchFP4KernelConfig<quantization_type, SF_VEC_SIZE>(
      useUE8M0, use_row_wise_scale, use4Over6, inverse_scale, disableFP4QuantFastMath, errMode,
      errUseFastMath, e4m3Max, launcher);
}

template <typename T, int SF_VEC_SIZE>
void invokeFP4Quantization(int b, int m, int n, T const* input, float const* SFScale,
                           int64_t* output, int32_t* SFOutput, bool useUE8M0,
                           QuantizationSFLayout layout, int multiProcessorCount, bool enable_pdl,
                           bool use_row_wise_scale, bool inverse_scale,
                           NVFP4RecipeSpec const& recipe, cudaStream_t stream) {
  if (b == 0 || m == 0 || n == 0) {
    return;  // a zero-sized grid or block is a launch error, not a no-op
  }
  // The FP8 branch ignores `recipe`: FP8->FP4 has no 4over6 kernel, and an env-driven
  // recipe was always silently ignored there. Python rejects an explicit one.
#ifdef ENABLE_FP8
  if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
#ifndef FLASHINFER_FP4_QUANT_NO_TMA
    // Use TMA kernel for large inputs (high throughput mode)
    if constexpr (SF_VEC_SIZE == 16) {
      if (useTmaQuantization<T>(b, m, n, layout, multiProcessorCount)) {
        launchFP4QuantizationTma<BlockScaleQuantizationType::FP8_TO_FP4, T, SF_VEC_SIZE>(
            b, m, n, input, SFScale, output, SFOutput, useUE8M0, layout, multiProcessorCount,
            enable_pdl, use_row_wise_scale, false, inverse_scale, false, NVFP44Over6ErrMode::MAE,
            false, 448, stream);
        return;
      }
    }
#endif
    // Original non-TMA path for small inputs or SF_VEC_SIZE != 16
    // Grid, Block size.
    // Each thread converts 16 values.
    dim3 block(std::min(int(n / CVT_FP8_TO_FP4_ELTS_PER_THREAD), 512));
    // Get number of blocks per SM (assume we can fully utilize the SM).
    int const numBlocksPerSM = std::max(1u, 2048u / block.x);
    int effectiveRows = computeEffectiveRows(m, layout);
    dim3 grid(std::min(effectiveRows, multiProcessorCount * numBlocksPerSM));

    FP4QuantizationLauncher<BlockScaleQuantizationType::FP8_TO_FP4, T, SF_VEC_SIZE> launcher{
        b, m, n, input, SFScale, output, SFOutput, layout, grid, block, stream, nullptr};

    dispatchFP4KernelConfig<BlockScaleQuantizationType::FP8_TO_FP4, SF_VEC_SIZE>(
        useUE8M0, use_row_wise_scale, false, inverse_scale, false, NVFP44Over6ErrMode::MAE, false,
        448, launcher);
  } else
#endif
  {
#ifndef FLASHINFER_FP4_QUANT_NO_TMA
    // Use TMA kernel for large inputs (high throughput mode)
    if constexpr (SF_VEC_SIZE == 16) {
      if (useTmaQuantization<T>(b, m, n, layout, multiProcessorCount)) {
        launchFP4QuantizationTma<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE>(
            b, m, n, input, SFScale, output, SFOutput, useUE8M0, layout, multiProcessorCount,
            enable_pdl, use_row_wise_scale, recipe.use4Over6, inverse_scale,
            tensorrt_llm::common::getEnvDisableFP4QuantFastMath(), recipe.errMode,
            recipe.errUseFastMath, recipe.e4m3Max, stream);
        return;
      }
    }
#endif
    // Original non-TMA path for small inputs or SF_VEC_SIZE != 16
    // Grid, Block size.
    // Each thread converts 8 values.
    // MXFP4 two-load path: block = half a row of vectors.
    int const numColThreads = n / kSm100EltsPerThread;
    int const twoLoadsThreadsPerSM = SF_VEC_SIZE == 32 ? twoLoadsMaxThreadsPerSM() : 0;
    bool const twoLoads = twoLoadsThreadsPerSM > 0 && numColThreads % 64 == 0;
    dim3 block(twoLoads ? std::min(numColThreads / 2, 512)
                        : std::min(int(n / CVT_FP16_TO_FP4_ELTS_PER_THREAD), 512));
    int const numBlocksPerSM = twoLoads ? std::max(1, twoLoadsThreadsPerSM / int(block.x))
                                        : static_cast<int>(std::max(1u, 2048u / block.x));
    int effectiveRows = computeEffectiveRows(m, layout);
    dim3 grid(std::min(effectiveRows, multiProcessorCount * numBlocksPerSM));

    // Launch the cvt kernel.
    cudaLaunchConfig_t config;
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
    config.numAttrs = 1;
    config.attrs = attrs;
    // FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH is a separate knob and stays env-driven.
    bool const disableFP4QuantFastMath = tensorrt_llm::common::getEnvDisableFP4QuantFastMath();

    FP4QuantizationLauncher<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE> launcher{
        b, m, n, input, SFScale, output, SFOutput, layout, grid, block, stream, &config, twoLoads};

    dispatchFP4KernelConfig<BlockScaleQuantizationType::FP16_TO_FP4, SF_VEC_SIZE>(
        useUE8M0, use_row_wise_scale, recipe.use4Over6, inverse_scale, disableFP4QuantFastMath,
        recipe.errMode, recipe.errUseFastMath, recipe.e4m3Max, launcher);
  }
}

template <typename T>
__global__ void block_scale_interleave_kernel(int numBatches, int numRows, int numRowsPadded,
                                              int numCols, int numColsPadded, T const* SFIn,
                                              T* SFOutput) {
  for (int rowIdx = blockIdx.x; rowIdx < numRowsPadded; rowIdx += gridDim.x) {
    for (int batchIdx = 0; batchIdx < numBatches; batchIdx++) {
      for (int colIdx = threadIdx.x; colIdx < numColsPadded; colIdx += blockDim.x) {
        T sf = 0;
        if (rowIdx < numRows && colIdx < numCols) {
          int64_t inOffset = batchIdx * numRows * numCols + rowIdx * numCols + colIdx;
          sf = SFIn[inOffset];
        }

        // Without batching, the math in get_sf_out_offset is the same as
        // int const numSfTilesK = (numCols + 4 - 1) / 4;
        // int const tileOffset = ((mi / 128) * numSfTilesK + ki / 4) * 512;
        // int const dstIdx = tileOffset + (mi % 32) * 16 + ((mi % 128) / 32) * 4 + ki % 4;
        auto dstIdx = get_sf_out_offset_128x4(batchIdx, rowIdx, colIdx, numRows, numCols);
        SFOutput[dstIdx] = sf;
      }
    }
  }
}

__global__ void block_scale_interleave_reverse_kernel(int numBatches, int numRows, int numCols,
                                                      uint8_t const* SFIn, uint8_t* SFOutput) {
  for (int rowIdx = blockIdx.x; rowIdx < numRows; rowIdx += gridDim.x) {
    for (int batchIdx = 0; batchIdx < numBatches; batchIdx++) {
      for (int colIdx = threadIdx.x; colIdx < numCols; colIdx += blockDim.x) {
        // Get the swizzled input index using the same swizzling pattern
        auto srcIdx = get_sf_out_offset_128x4(batchIdx, rowIdx, colIdx, numRows, numCols);
        auto sf = SFIn[srcIdx];

        // Output goes to linear layout
        int64_t outOffset = batchIdx * numRows * numCols + rowIdx * numCols + colIdx;
        SFOutput[outOffset] = sf;
      }
    }
  }
}

// This is intended for weight loading, so m and n are large, b <= 256
template <typename T>
void invokeBlockScaleInterleave(int b, int m, int m_padded, int n, int n_padded, T const* SFIn,
                                T* SFOutput, int multiProcessorCount, cudaStream_t stream) {
  // Each thread reads 1 int8 value
  dim3 block(std::min(n_padded, 1024));
  // Get number of blocks per SM (assume we can fully utilize the SM).
  int const numBlocksPerSM = std::max(1u, 4096u / block.x);
  dim3 grid(std::min(m_padded, multiProcessorCount * numBlocksPerSM));

  block_scale_interleave_kernel<T>
      <<<grid, block, 0, stream>>>(b, m, m_padded, n, n_padded, SFIn, SFOutput);
}

// Explicit template instantiations for the types used by other compilation units
template void invokeBlockScaleInterleave<uint8_t>(int b, int m, int m_padded, int n, int n_padded,
                                                  uint8_t const* SFIn, uint8_t* SFOutput,
                                                  int multiProcessorCount, cudaStream_t stream);
template void invokeBlockScaleInterleave<__nv_bfloat16>(int b, int m, int m_padded, int n,
                                                        int n_padded, __nv_bfloat16 const* SFIn,
                                                        __nv_bfloat16* SFOutput,
                                                        int multiProcessorCount,
                                                        cudaStream_t stream);

// This is intended for weight loading, so m and n are large, b <= 256
void invokeBlockScaleInterleaveReverse(int b, int m, int n, uint8_t const* SFIn, uint8_t* SFOutput,
                                       int multiProcessorCount, cudaStream_t stream) {
  // Each thread reads 1 int8 value
  dim3 block(std::min(n, 1024));
  // Get number of blocks per SM (assume we can fully utilize the SM).
  int const numBlocksPerSM = std::max(1u, 4096u / block.x);
  dim3 grid(std::min(m, multiProcessorCount * numBlocksPerSM));

  block_scale_interleave_reverse_kernel<<<grid, block, 0, stream>>>(b, m, n, SFIn, SFOutput);
}

template <typename T>
struct SiluAndMulNVFP4QuantizationLauncher {
  void* output;
  void* output_scale;
  void* input;
  void* input_global_scale;
  void* mask;
  bool use_silu_and_mul;
  int m_topk;
  int k;
  int n_experts;
  dim3 grid;
  dim3 block;
  cudaStream_t stream;

  template <typename DisableFP4QuantFastMathTag, typename NVFP4ConfigTag>
  void operator()(DisableFP4QuantFastMathTag, NVFP4ConfigTag) const {
    cvt_fp16_to_fp4_expert<T, false, DisableFP4QuantFastMathTag::value, NVFP4ConfigTag>
        <<<grid, block, 0, stream>>>(
            m_topk, k, reinterpret_cast<T*>(input), reinterpret_cast<float*>(input_global_scale),
            reinterpret_cast<uint32_t*>(output), reinterpret_cast<uint32_t*>(output_scale),
            reinterpret_cast<int32_t*>(mask), use_silu_and_mul, n_experts);
  }
};

template <typename T>
void invokeSiluAndMulNVFP4Quantization(void* output, void* output_scale, void* input,
                                       void* input_global_scale, void* mask, bool use_silu_and_mul,
                                       int m_topk, int k, int n_experts,
                                       NVFP4RecipeSpec const& recipe, cudaStream_t stream) {
  int device;
  TLLM_CUDA_CHECK(cudaGetDevice(&device));
  int multiProcessorCount;
  TLLM_CUDA_CHECK(
      cudaDeviceGetAttribute(&multiProcessorCount, cudaDevAttrMultiProcessorCount, device));

  // Grid, Block size.
  // Each thread converts 8 values.
  TLLM_CHECK_WITH_INFO(k > 0, "k must be > 0");
  int const workSizePerRow = max(1, k / CVT_FP16_TO_FP4_ELTS_PER_THREAD);
  int const totalWorkSize = m_topk * workSizePerRow;
  dim3 block(std::min(workSizePerRow, 512));
  // Get number of blocks per SM (assume we can fully utilize the SM).
  int const numBlocksPerSM = 2048 / block.x;
  dim3 grid(std::min(static_cast<int>((totalWorkSize + block.x - 1) / block.x),
                     multiProcessorCount * numBlocksPerSM));
  while (grid.x <= multiProcessorCount && block.x > 64) {
    grid.x *= 2;
    block.x = (block.x + 1) / 2;
#if defined(FLASHINFER_FP4_SOFTWARE_CVT)
    block.x += block.x % 2;  // on SM8x two lanes share each scale: keep them in one block
#endif
  }

  // TODO: Should relax this to allow any grid size.
  // Only deal with the mask case.
  TLLM_CHECK_WITH_INFO(mask != nullptr, "mask must be non-null for expert NVFP4 path");
  TLLM_CHECK_WITH_INFO(n_experts > 0, "n_experts must be > 0");
  grid.x = (grid.x + n_experts - 1) / n_experts * n_experts;
  // FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH is a separate knob and stays env-driven.
  bool const disableFP4QuantFastMath = tensorrt_llm::common::getEnvDisableFP4QuantFastMath();
  SiluAndMulNVFP4QuantizationLauncher<T> launcher{
      output, output_scale, input, input_global_scale, mask, use_silu_and_mul, m_topk, k, n_experts,
      grid,   block,        stream};
  dispatchConfiguredNVFP44Over6(recipe.use4Over6, disableFP4QuantFastMath, recipe.errMode,
                                recipe.errUseFastMath, recipe.e4m3Max, launcher);
  return;
}

// Instantiate the function.
template void invokeFP4Quantization<half, 16>(int b, int m, int n, half const* input,
                                              float const* SFScale, int64_t* output,
                                              int32_t* SFOutput, bool useUE8M0,
                                              QuantizationSFLayout layout, int multiProcessorCount,
                                              bool enable_pdl, bool use_row_wise_scale,
                                              bool inverse_scale, NVFP4RecipeSpec const& recipe,
                                              cudaStream_t stream);
template void invokeFP4Quantization<half, 32>(int b, int m, int n, half const* input,
                                              float const* SFScale, int64_t* output,
                                              int32_t* SFOutput, bool useUE8M0,
                                              QuantizationSFLayout layout, int multiProcessorCount,
                                              bool enable_pdl, bool use_row_wise_scale,
                                              bool inverse_scale, NVFP4RecipeSpec const& recipe,
                                              cudaStream_t stream);
template void invokeMxFP8Quantization<half>(int b, int m, int n, int padded_n, half const* input,
                                            int64_t* output, int32_t* SFOutput,
                                            QuantizationSFLayout layout, int multiProcessorCount,
                                            bool enable_pdl, cudaStream_t stream);
template void invokeSiluAndMulNVFP4Quantization<half>(void* output, void* output_scale, void* input,
                                                      void* input_global_scale, void* mask,
                                                      bool use_silu_and_mul, int m_topk, int k,
                                                      int n_experts, NVFP4RecipeSpec const& recipe,
                                                      cudaStream_t stream);
template void invokeSiluAndMulMxFP8Quantization<half>(int numExperts, int m, int n, int padded_n,
                                                      half const* input, int32_t const* mask,
                                                      bool use_silu_and_mul, uint8_t* output,
                                                      uint32_t* SFOutput, int multiProcessorCount,
                                                      bool enable_pdl, cudaStream_t stream);

#ifdef ENABLE_BF16
template void invokeFP4Quantization<__nv_bfloat16, 16>(
    int b, int m, int n, __nv_bfloat16 const* input, float const* SFScale, int64_t* output,
    int32_t* SFOutput, bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount,
    bool enable_pdl, bool use_row_wise_scale, bool inverse_scale, NVFP4RecipeSpec const& recipe,
    cudaStream_t stream);
template void invokeFP4Quantization<__nv_bfloat16, 32>(
    int b, int m, int n, __nv_bfloat16 const* input, float const* SFScale, int64_t* output,
    int32_t* SFOutput, bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount,
    bool enable_pdl, bool use_row_wise_scale, bool inverse_scale, NVFP4RecipeSpec const& recipe,
    cudaStream_t stream);
template void invokeMxFP8Quantization<__nv_bfloat16>(int b, int m, int n, int padded_n,
                                                     __nv_bfloat16 const* input, int64_t* output,
                                                     int32_t* SFOutput, QuantizationSFLayout layout,
                                                     int multiProcessorCount, bool enable_pdl,
                                                     cudaStream_t stream);
template void invokeSiluAndMulNVFP4Quantization<__nv_bfloat16>(
    void* output, void* output_scale, void* input, void* input_global_scale, void* mask,
    bool use_silu_and_mul, int m_topk, int k, int n_experts, NVFP4RecipeSpec const& recipe,
    cudaStream_t stream);
template void invokeSiluAndMulMxFP8Quantization<__nv_bfloat16>(
    int numExperts, int m, int n, int padded_n, __nv_bfloat16 const* input, int32_t const* mask,
    bool use_silu_and_mul, uint8_t* output, uint32_t* SFOutput, int multiProcessorCount,
    bool enable_pdl, cudaStream_t stream);

#endif

#ifdef ENABLE_FP8
template void invokeFP4Quantization<__nv_fp8_e4m3, 16>(
    int b, int m, int n, __nv_fp8_e4m3 const* input, float const* SFScale, int64_t* output,
    int32_t* SFOutput, bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount,
    bool enable_pdl, bool use_row_wise_scale, bool inverse_scale, NVFP4RecipeSpec const& recipe,
    cudaStream_t stream);
template void invokeFP4Quantization<__nv_fp8_e4m3, 32>(
    int b, int m, int n, __nv_fp8_e4m3 const* input, float const* SFScale, int64_t* output,
    int32_t* SFOutput, bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount,
    bool enable_pdl, bool use_row_wise_scale, bool inverse_scale, NVFP4RecipeSpec const& recipe,
    cudaStream_t stream);

#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace kernels
TRTLLM_NAMESPACE_END
