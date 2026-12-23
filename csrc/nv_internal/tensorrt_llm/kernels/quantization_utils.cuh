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

#pragma once

#include <optional>

#include "flashinfer/trtllm/common/config.h"
#include "tensorrt_llm/common/cudaTypeUtils.cuh"
#include "tensorrt_llm/kernels/quantization.h"

using namespace tensorrt_llm::common;

TRTLLM_NAMESPACE_BEGIN
namespace kernels {

////////////////////////////////////////////////////////////////////////////////////////////////////
// DstVec type traits for quantization

template <typename T, int NUM_ELTS>
struct DstVec {
  static_assert("not implemented.");
};

template <>
struct DstVec<float2, 2> {
  using Type = uint32_t;
};

template <>
struct DstVec<half2, 4> {
  using Type = uint2;
};

#ifdef ENABLE_BF16

template <>
struct DstVec<__nv_bfloat162, 4> {
  using Type = uint2;
};

#endif  // ENABLE_BF16

template <typename T>
struct DstVec<T, 4> {
  static_assert(sizeof(T) == 4, "not implemented.");
  using Type = uint32_t;
};

template <typename T>
struct DstVec<T, 8> {
  static_assert(sizeof(T) == 2, "not implemented.");
  using Type = uint2;
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// Helper function of getting the absMax of all elements in the vector after clamping.
// Pack two elements in order to use possible hmax2 instructions.
template <typename T>
inline __device__ void clampAndAbsMax(T& localMax, uint4& vec, T const clampMin, T const clampMax) {
  static constexpr int NUM_ELTS = sizeof(uint4) / sizeof(T);

#pragma unroll
  for (int i = 0; i < NUM_ELTS; ++i) {
    T& val = reinterpret_cast<T*>(&vec)[i];
    val = cuda_clamp(val, clampMin, clampMax);
    localMax = cuda_max(localMax, cuda_abs(val));
  }
}

// Helper function of quantizing the vector and storing it to global memory.
// Pack two elements in order to use fast convert instructions.
template <typename T, typename QuantT, bool USE_SMEM>
inline __device__ void quantizeAndStore(QuantT* dstPtr, uint4 vec, T const clampMin,
                                        T const clampMax, float const scaleOrigQuant) {
  static constexpr int NUM_ELTS = sizeof(uint4) / sizeof(T);

  using DstVecType = typename DstVec<T, NUM_ELTS>::Type;
  DstVecType dstVec;
#pragma unroll
  for (int i = 0; i < NUM_ELTS; ++i) {
    T val = reinterpret_cast<T*>(&vec)[i];
    // Values loaded from smem has already been clamped.
    if constexpr (!USE_SMEM) {
      val = cuda_clamp(val, clampMin, clampMax);
    }
    float2 val2 = cuda_cast<float2>(val);
    val2.x *= scaleOrigQuant;
    val2.y *= scaleOrigQuant;
    QuantT quantVal = cuda_cast<QuantT>(val2);
    reinterpret_cast<QuantT*>(&dstVec)[i] = quantVal;
  }
  // Store to destination buffer.
  *reinterpret_cast<DstVecType*>(dstPtr) = dstVec;
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// FP4/MXFP8 Conversion Functions

#if defined(FLASHINFER_FP4_SOFTWARE_CVT)
// cvt.rn.satfinite.e2m1x2.f32 for one value: ties-to-even against the E2M1 midpoints, NaN -> +6.
// The bits test the magnitude: >= 1.75, then >= 3.5 or 0.75, then > 5, 2.5, 1.25 or 0.25.
__device__ __forceinline__ uint32_t fp32_to_e2m1_sw(float x) {
  uint32_t const bits = __float_as_uint(x);
  uint32_t const mag = bits & 0x7FFFFFFFu;
#if defined(FLASHINFER_FP4_SOFTWARE_CVT_FFMA)  // FMA-based; opt-in per module (SM80 W4A16)
  uint32_t const lowc =
      __float_as_uint(__fmaf_rn(__uint_as_float(mag), 2.f, 8388608.f)) - 0x4B000000u;
  uint32_t const q = ((mag + 0x1FFFFFu + (mag >> 22 & 1u)) >> 22) - 252u;
  uint32_t const code = mag < 0x40000000u ? lowc : (q < 7u ? q : 7u);
  return (mag > 0x7F800000u ? 0u : bits >> 28 & 0x8u) | code;
#else
  uint32_t const hi = mag >= 0x3FE00000u;
  uint32_t const mid = mag >= (hi ? 0x40600000u : 0x3F400000u);
  uint32_t const lo =
      mag > (hi ? (mid ? 0x40A00000u : 0x40200000u) : (mid ? 0x3FA00000u : 0x3E800000u));
  return (mag > 0x7F800000u ? 0u : bits >> 28 & 0x8u) | hi << 2 | mid << 1 | lo;
#endif
}

// The NVFP4 scale and payload products flush FP32 subnormals, as the -use_fast_math modules do.
__device__ __forceinline__ float nvfp4_quantize_mul(float a, float b) {
  float result;
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

// Below SM89: bit-exact __nv_fp8_e4m3(x).__x and its float, without the double and half emulation.
__device__ __forceinline__ uint8_t fp32_to_e4m3_sw(float x) {
  uint32_t const bits = __float_as_uint(x), mag = bits & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) return 0x7Fu;
  uint32_t const n = ((mag + 0x7FFFFu + (mag >> 20 & 1u)) >> 20) - 0x3C0u;  // satfinite at 0x7E
  uint32_t const v =
      mag < 0x3C800000u ? __float2uint_rn(__uint_as_float(mag) * 512.f) : (n < 0x7Eu ? n : 0x7Eu);
  return static_cast<uint8_t>((bits >> 24 & 0x80u) | v);
}

__device__ __forceinline__ float e4m3_to_fp32_sw(uint8_t v) {
  float f;  // exponent and mantissa in FP32 places times 2^120, not FTZ (subnormal codes)
  asm("mul.rn.f32 %0, %1, 0f7B800000;" : "=f"(f) : "f"(__uint_as_float((v & 0x7Fu) << 20)));
  return (v & 0x7Fu) == 0x7Fu ? __uint_as_float(0x7FFFFFFFu)
                              : __uint_as_float(__float_as_uint(f) | (v & 0x80u) << 24);
}

// e2m1_code_to_float of the low 4 bits without the switch: as e4m3_to_fp32_sw, times 2^126.
__device__ __forceinline__ float e2m1_to_fp32_sw(uint32_t code) {
  float f;
  asm("mul.rn.f32 %0, %1, 0f7E800000;"
      : "=f"(f)
      : "f"(__uint_as_float((code & 7u) << 22 | (code & 8u) << 28)));
  return f;
}
#endif

// Convert 8 float32 values into 8 e2m1 values (represented as one uint32_t).
inline __device__ uint32_t fp32_vec_to_e2m1(float (&array)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint32_t val;
  asm volatile(
      "{\n"
      ".reg .b8 byte0;\n"
      ".reg .b8 byte1;\n"
      ".reg .b8 byte2;\n"
      ".reg .b8 byte3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
      "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
      "}"
      : "=r"(val)
      : "f"(array[0]), "f"(array[1]), "f"(array[2]), "f"(array[3]), "f"(array[4]), "f"(array[5]),
        "f"(array[6]), "f"(array[7]));
  return val;
#elif defined(FLASHINFER_FP4_SOFTWARE_CVT)
  uint32_t val = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) val |= fp32_to_e2m1_sw(array[i]) << (4 * i);
  return val;
#else
  // static_assert(false, "not supported.");
  return 0;
#endif
}

// Convert 4 float2 values into 8 e2m1 values (represented as one uint32_t).
inline __device__ uint32_t fp32_vec_to_e2m1(float2 (&array)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint32_t val;
  asm volatile(
      "{\n"
      ".reg .b8 byte0;\n"
      ".reg .b8 byte1;\n"
      ".reg .b8 byte2;\n"
      ".reg .b8 byte3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
      "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
      "}"
      : "=r"(val)
      : "f"(array[0].x), "f"(array[0].y), "f"(array[1].x), "f"(array[1].y), "f"(array[2].x),
        "f"(array[2].y), "f"(array[3].x), "f"(array[3].y));
  return val;
#elif defined(FLASHINFER_FP4_SOFTWARE_CVT)
  uint32_t val = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    val |= (fp32_to_e2m1_sw(array[i].x) | fp32_to_e2m1_sw(array[i].y) << 4) << (8 * i);
  return val;
#else
  // static_assert(false, "not supported.");
  return 0;
#endif
}

// Convert 8 float2 values into 16 e2m1 values (represented as one uint64_t).
inline __device__ uint64_t fp32_vec_to_e2m1(float2 (&array)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint64_t val;
  asm volatile(
      "{\n"
      ".reg .b8 byte0;\n"
      ".reg .b8 byte1;\n"
      ".reg .b8 byte2;\n"
      ".reg .b8 byte3;\n"
      ".reg .b8 byte4;\n"
      ".reg .b8 byte5;\n"
      ".reg .b8 byte6;\n"
      ".reg .b8 byte7;\n"
      ".reg .b32 val0;\n"
      ".reg .b32 val1;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte0,  %2,  %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte1,  %4,  %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte2,  %6,  %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte3,  %8,  %7;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte4, %10,  %9;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte5, %12, %11;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte6, %14, %13;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte7, %16, %15;\n"
      "mov.b32 val0, {byte0, byte1, byte2, byte3};\n"
      "mov.b32 val1, {byte4, byte5, byte6, byte7};\n"
      "mov.b64 %0, {val0, val1};\n"
      "}"
      : "=l"(val)
      : "f"(array[0].x), "f"(array[0].y), "f"(array[1].x), "f"(array[1].y), "f"(array[2].x),
        "f"(array[2].y), "f"(array[3].x), "f"(array[3].y), "f"(array[4].x), "f"(array[4].y),
        "f"(array[5].x), "f"(array[5].y), "f"(array[6].x), "f"(array[6].y), "f"(array[7].x),
        "f"(array[7].y));
  return val;
#elif defined(FLASHINFER_FP4_SOFTWARE_CVT)
  return fp32_vec_to_e2m1(reinterpret_cast<float2(&)[4]>(array[0])) |
         uint64_t(fp32_vec_to_e2m1(reinterpret_cast<float2(&)[4]>(array[4]))) << 32;
#else
  // static_assert(false, "not supported.");
  return 0;
#endif
}

inline __device__ uint32_t elect_one_sync() {
  uint32_t pred = 0;
  uint32_t laneid = 0;
  asm volatile(
      "{\n"
      ".reg .b32 %%rx;\n"
      ".reg .pred %%px;\n"
      "     elect.sync %%rx|%%px, %2;\n"
      "@%%px mov.s32 %1, 1;\n"
      "     mov.s32 %0, %%rx;\n"
      "}\n"
      : "+r"(laneid), "+r"(pred)
      : "r"(0xFFFFFFFF));
  return pred;
}

// Convert 4 float2 values into 8 e4m3 values (represented as one uint64_t).
inline __device__ uint64_t fp32_vec_to_e4m3(float2 (&array)[4]) {
  union {
    uint64_t val;
    __nv_fp8x2_e4m3 elts[4];
  } u;

  static_assert(sizeof(u.val) == sizeof(u.elts),
                "Expected to alias uint64_t and __nv_fp8x2_e4m3[4]");

  u.elts[0] = __nv_fp8x2_e4m3(array[0]);
  u.elts[1] = __nv_fp8x2_e4m3(array[1]);
  u.elts[2] = __nv_fp8x2_e4m3(array[2]);
  u.elts[3] = __nv_fp8x2_e4m3(array[3]);
  return u.val;
}

// Convert 8 float2 values into 16 e4m3 values (represented as one uint4).
inline __device__ uint4 fp32_vec_to_e4m3(float2 (&array)[8]) {
  union {
    uint4 val;
    __nv_fp8x2_e4m3 elts[8];
  } u;

  static_assert(sizeof(u.val) == sizeof(u.elts), "Expected to alias uint4 and __nv_fp8x2_e4m3[8]");

  u.elts[0] = __nv_fp8x2_e4m3(array[0]);
  u.elts[1] = __nv_fp8x2_e4m3(array[1]);
  u.elts[2] = __nv_fp8x2_e4m3(array[2]);
  u.elts[3] = __nv_fp8x2_e4m3(array[3]);
  u.elts[4] = __nv_fp8x2_e4m3(array[4]);
  u.elts[5] = __nv_fp8x2_e4m3(array[5]);
  u.elts[6] = __nv_fp8x2_e4m3(array[6]);
  u.elts[7] = __nv_fp8x2_e4m3(array[7]);
  return u.val;
}

// Fast reciprocal.
inline __device__ float reciprocal_approximate_ftz(float a) {
  float b;
  asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
  return b;
}

__device__ __forceinline__ float mx_quantize_mul(float a, float b) {
  // MX quantization preserves FP32 subnormals, including when the caller is
  // compiled with -use_fast_math. Match the CuTe DSL scale/payload arithmetic.
  float result;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

__device__ __forceinline__ float ue8m0_inverse_scale(uint8_t exp) {
  // Byte zero encodes 2^-127, so its inverse must remain 2^127.
  return __uint_as_float(uint32_t(max(254 - int(exp), 0)) << 23);
}

__device__ __forceinline__ float e2m1_code_to_float(uint8_t code) {
  uint8_t const magnitude = code & 0x7;
  float value = 0.0f;
  switch (magnitude) {
    case 1:
      value = 0.5f;
      break;
    case 2:
      value = 1.0f;
      break;
    case 3:
      value = 1.5f;
      break;
    case 4:
      value = 2.0f;
      break;
    case 5:
      value = 3.0f;
      break;
    case 6:
      value = 4.0f;
      break;
    case 7:
      value = 6.0f;
      break;
    default:
      value = 0.0f;
      break;
  }
  if ((code & 0x8) != 0) {
    value = -value;
  }
  return value;
}

__device__ __forceinline__ float2 e2m1x2_byte_to_float2(uint32_t byteVal) {
  float2 result;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "{\n"
      ".reg .b8 byte0, byte1, byte2, byte3;\n"
      ".reg .b32 h2;\n"
      ".reg .b16 lo, hi;\n"
      ".reg .b32 code_lo, code_hi;\n"
      ".reg .b32 bits_lo, bits_hi;\n"
      ".reg .f32 f_lo, f_hi;\n"
      ".reg .pred negzero_lo, negzero_hi;\n"
      "mov.b32 {byte0, byte1, byte2, byte3}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 h2, byte0;\n"
      "mov.b32 {lo, hi}, h2;\n"
      "cvt.f32.f16 f_lo, lo;\n"
      "cvt.f32.f16 f_hi, hi;\n"
      "mov.b32 bits_lo, f_lo;\n"
      "mov.b32 bits_hi, f_hi;\n"
      "and.b32 code_lo, %2, 0xF;\n"
      "shr.u32 code_hi, %2, 4;\n"
      "and.b32 code_hi, code_hi, 0xF;\n"
      "setp.eq.u32 negzero_lo, code_lo, 0x8;\n"
      "setp.eq.u32 negzero_hi, code_hi, 0x8;\n"
      "selp.u32 bits_lo, 0x80000000, bits_lo, negzero_lo;\n"
      "selp.u32 bits_hi, 0x80000000, bits_hi, negzero_hi;\n"
      "mov.b32 %0, bits_lo;\n"
      "mov.b32 %1, bits_hi;\n"
      "}"
      : "=f"(result.x), "=f"(result.y)
      : "r"(byteVal));
#elif defined(FLASHINFER_FP4_SOFTWARE_CVT)
  result.x = e2m1_to_fp32_sw(byteVal);
  result.y = e2m1_to_fp32_sw(byteVal >> 4);
#else
  result.x = e2m1_code_to_float(static_cast<uint8_t>(byteVal & 0xF));
  result.y = e2m1_code_to_float(static_cast<uint8_t>((byteVal >> 4) & 0xF));
#endif
  return result;
}

__device__ __forceinline__ float2 e2m1x2_byte_scaled_e4m3_to_float2(uint32_t byteVal,
                                                                    uint8_t scaleVal) {
  float2 result;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "{\n"
      ".reg .b8 byte0, byte1, byte2, byte3;\n"
      ".reg .b16 fp8_pair;\n"
      ".reg .b16 scale_h, unused_h;\n"
      ".reg .b16 lo, hi;\n"
      ".reg .b32 q_h2;\n"
      ".reg .b32 scale_h2;\n"
      ".reg .b32 prod_h2;\n"
      "mov.b32 {byte0, byte1, byte2, byte3}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 q_h2, byte0;\n"
      "cvt.u16.u32 fp8_pair, %3;\n"
      "cvt.rn.f16x2.e4m3x2 scale_h2, fp8_pair;\n"
      "mov.b32 {scale_h, unused_h}, scale_h2;\n"
      "mov.b32 scale_h2, {scale_h, scale_h};\n"
      "mul.rn.f16x2 prod_h2, q_h2, scale_h2;\n"
      "mov.b32 {lo, hi}, prod_h2;\n"
      "cvt.f32.f16 %0, lo;\n"
      "cvt.f32.f16 %1, hi;\n"
      "}"
      : "=f"(result.x), "=f"(result.y)
      : "r"(byteVal), "r"(static_cast<uint32_t>(scaleVal)));
#elif defined(FLASHINFER_FP4_SOFTWARE_CVT)
  // Exact in fp32, as in f16: the factors carry at most 2 and 4 significant bits.
  result = e2m1x2_byte_to_float2(byteVal);
  float const scale = e4m3_to_fp32_sw(scaleVal);
  result = make_float2(result.x * scale, result.y * scale);
#else
  result.x = 0.0f;
  result.y = 0.0f;
#endif
  return result;
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Type converters for packed vectors

template <class Type>
struct TypeConverter {
  using PackedType = void;
};

template <>
struct TypeConverter<half> {
  using PackedType = half2;
};

#ifdef ENABLE_BF16
template <>
struct TypeConverter<__nv_bfloat16> {
  using PackedType = __nv_bfloat162;
};
#endif

// Define a packed data type parameterized by the number of elements.
// For half/bf16: uses half2/bfloat162, so NUM_ELTS elements require NUM_ELTS/2 pairs.
// For FP8: uses __nv_fp8x2_e4m3, so NUM_ELTS elements require NUM_ELTS/2 pairs.
template <class Type, int NUM_ELTS = 8>
struct PackedVec {
  typename TypeConverter<Type>::PackedType elts[NUM_ELTS / 2];
  static_assert(sizeof(elts) == sizeof(Type) * NUM_ELTS,
                "Vector size should match the number of elements per thread.");
};

// Specialization for FP8 with default 16 elements
template <int NUM_ELTS>
struct PackedVec<__nv_fp8_e4m3, NUM_ELTS> {
  __nv_fp8x2_e4m3 elts[NUM_ELTS / 2];
  static_assert(sizeof(elts) == sizeof(__nv_fp8_e4m3) * NUM_ELTS,
                "Vector size should match the number of elements per thread.");
};

////////////////////////////////////////////////////////////////////////////////////////////////////
// Quantization helper functions

template <typename NVFP4_4OVER6_CONFIG>
__device__ __forceinline__ float compute_4over6_error_rn(float diff) {
  if constexpr (NVFP4_4OVER6_CONFIG::errMode == NVFP44Over6ErrMode::MSE) {
    return __fmul_rn(diff, diff);
  } else if constexpr (NVFP4_4OVER6_CONFIG::errMode == NVFP44Over6ErrMode::MAE) {
    return fabsf(diff);
  } else {
    static_assert(NVFP4_4OVER6_CONFIG::errMode == NVFP44Over6ErrMode::MAE,
                  "Unsupported NVFP4 4over6 error mode.");
  }
}

// Membermask for the __shfl_xor_sync butterfly among the NUM_THREADS_PER_SF
// lanes that share one scale factor:
// - Restricts synchronization to the aligned 2- or 4-lane SF group rather than
//   the full warp (`0xffffffff`), which violates the CUDA warp-shuffle contract
//   when a warp straddles a padding column boundary (`colIdx >= numColThreads`)
//   or when `blockDim.x` is not a multiple of 32 (e.g. `invokeFP4Quantization`
//   launching `n / 8` or `n / 16` threads).
template <int NUM_THREADS_PER_SF>
__device__ __forceinline__ uint32_t cvt_sf_group_shfl_mask() {
  static_assert(NUM_THREADS_PER_SF == 2 || NUM_THREADS_PER_SF == 4, "Unsupported SF group size.");
  constexpr uint32_t kGroupSize = static_cast<uint32_t>(NUM_THREADS_PER_SF);
  constexpr uint32_t kGroupMask = (1U << kGroupSize) - 1U;
  uint32_t laneId = 0;
  asm("mov.u32 %0, %%laneid;" : "=r"(laneId));
  return kGroupMask << (laneId & ~(kGroupSize - 1U));
}

// Butterfly max reduction across the NUM_THREADS_PER_SF lanes sharing one scale factor:
// - Full warps (`__activemask() == 0xffffffffu`) use constant `0xffffffffu` so ptxas emits
//   direct `SHFL.BFLY` instructions instead of the `WARPSYNC.COLLECTIVE` subgroup fallback
//   triggered by a lane-varying `sfGroupMask`.
// - Partial warps (`colIdx >= numColThreads` tail padding or `blockDim.x % 32 != 0`) fall back
//   to `cvt_sf_group_shfl_mask<NUM_THREADS_PER_SF>()`.
template <int NUM_THREADS_PER_SF, typename VecMaxT>
__device__ __forceinline__ VecMaxT cvt_sf_group_reduce_max(VecMaxT localMax) {
  if constexpr (NUM_THREADS_PER_SF >= 2) {
    if (__activemask() == 0xffffffffu) {
      localMax = cuda_max(__shfl_xor_sync(0xffffffffu, localMax, 1), localMax);
      if constexpr (NUM_THREADS_PER_SF == 4) {
        localMax = cuda_max(__shfl_xor_sync(0xffffffffu, localMax, 2), localMax);
      }
    } else {
      uint32_t const sfGroupMask = cvt_sf_group_shfl_mask<NUM_THREADS_PER_SF>();
      localMax = cuda_max(__shfl_xor_sync(sfGroupMask, localMax, 1), localMax);
      if constexpr (NUM_THREADS_PER_SF == 4) {
        localMax = cuda_max(__shfl_xor_sync(sfGroupMask, localMax, 2), localMax);
      }
    }
  }
  return localMax;
}

template <class Type, int SF_VEC_SIZE, int CVT_ELTS_PER_THREAD, bool UE8M0_SF,
          bool DISABLE_FP4_QUANT_FAST_MATH = false, typename NVFP4_4OVER6_CONFIG = std::false_type>
__device__ std::conditional_t<CVT_ELTS_PER_THREAD == 16, uint64_t, uint32_t> cvt_warp_fp16_to_fp4(
    PackedVec<Type, CVT_ELTS_PER_THREAD>& vec, float SFScaleVal, uint8_t* SFout,
    float rowAmax = 0.0f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 || defined(FLASHINFER_FP4_SOFTWARE_CVT))
  static_assert(CVT_ELTS_PER_THREAD == 8 || CVT_ELTS_PER_THREAD == 16,
                "CVT_ELTS_PER_THREAD must be 8 or 16");
  static_assert(std::is_same_v<NVFP4_4OVER6_CONFIG, std::false_type> ||
                    IsNVFP44Over6Config<NVFP4_4OVER6_CONFIG>::value,
                "NVFP4_4OVER6_CONFIG must be std::false_type or NVFP44Over6Config.");
  static_assert(!IsNVFP44Over6Config<NVFP4_4OVER6_CONFIG>::value || !UE8M0_SF,
                "NVFP4 4over6 requires E4M3 scale factors");
  static_assert(!IsNVFP44Over6Config<NVFP4_4OVER6_CONFIG>::value || SF_VEC_SIZE == 16,
                "NVFP4 4over6 requires NVFP4 scale blocks");

  using ReturnType = std::conditional_t<CVT_ELTS_PER_THREAD == 16, uint64_t, uint32_t>;

  // Get absolute maximum values among the local 8 values.
  auto localMax = cuda_abs(vec.elts[0]);

// Local maximum value.
#pragma unroll
  for (int i = 1; i < CVT_ELTS_PER_THREAD / 2; i++) {
    localMax = cuda_max(localMax, cuda_abs(vec.elts[i]));
  }

  constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / CVT_ELTS_PER_THREAD;
  // Get the absolute maximum among all 16 values (two threads for 16, four threads for 32).
  localMax = cvt_sf_group_reduce_max<CVT_NUM_THREADS_PER_SF>(localMax);
  // Get the final absolute maximum values.
  float vecMax = float(cuda_max(localMax.x, localMax.y));

  // 8 bits representation of the SF.
  uint8_t fp8SFVal;
  float outputScale;
  // Write the SF to global memory (STG.8).
  if constexpr (UE8M0_SF) {
    __nv_fp8_e8m0 tmp;
    // Scale the max value to the range of E2m1.
    vecMax = mx_quantize_mul(vecMax, reciprocal_approximate_ftz(6.0f));
    tmp.__x = __nv_cvt_float_to_e8m0(vecMax, __NV_SATFINITE, cudaRoundPosInf);

    fp8SFVal = tmp.__x;
    outputScale = ue8m0_inverse_scale(fp8SFVal);
  } else if constexpr (!IsNVFP44Over6Config<NVFP4_4OVER6_CONFIG>::value &&
                       DISABLE_FP4_QUANT_FAST_MATH) {
    // Get the SF (max value of the vector / max value of e2m1).
    // maximum value of e2m1 = 6.0.
    constexpr float fp4_max_inv = 1.0f / 6.0f;
    float SFValue = vecMax != 0.0f ? vecMax * (SFScaleVal * fp4_max_inv) : 0.0f;

    // Here SFValue is always positive, so E4M3 is the same as UE4M3.
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
    fp8SFVal = tmp.__x;
    SFValue = static_cast<float>(tmp);
    // Match TE's encode scale: min(1 / (fp32(fp8(SFValue)) * (1 / SFScaleVal)), fp32_max).
    outputScale =
        vecMax != 0 ? fminf(__fdiv_rn(1.0f, SFValue * __fdiv_rn(1.0f, SFScaleVal)), FLT_MAX) : 0.0f;
  } else if constexpr (!IsNVFP44Over6Config<NVFP4_4OVER6_CONFIG>::value) {
    // Get the SF (max value of the vector / max value of e2m1).
    // maximum value of e2m1 = 6.0.
    // TODO: use half as compute data type.
    // Compute this independent reciprocal before the E4M3 zero-scale check,
    // so the scale conversion does not delay it.
    float const reciprocalSFScaleVal = reciprocal_approximate_ftz(SFScaleVal);
#if defined(FLASHINFER_FP4_SOFTWARE_CVT) && __CUDA_ARCH__ < 1000
    auto SFValue = nvfp4_quantize_mul(SFScaleVal,
                                      nvfp4_quantize_mul(vecMax, reciprocal_approximate_ftz(6.0f)));
#else
    auto SFValue = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));
#endif

    // Here SFValue is always positive, so E4M3 is the same as UE4M3.
#if defined(FLASHINFER_FP4_SOFTWARE_CVT) && __CUDA_ARCH__ < 890
    fp8SFVal = fp32_to_e4m3_sw(SFValue);
    SFValue = e4m3_to_fp32_sw(fp8SFVal);
#else
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
    fp8SFVal = tmp.__x;
    SFValue = static_cast<float>(tmp);
#endif
    // Get the output scale.
    // Recipe: final_scale = reciprocal(fp32(fp8(SFValue * SFScaleVal)) * reciprocal(SFScaleVal))
    // A nonzero block can round to a zero E4M3 scale; match the CuTe zero-scale contract.
#if defined(FLASHINFER_FP4_SOFTWARE_CVT) && __CUDA_ARCH__ < 1000
    outputScale =
        fp8SFVal != 0
            ? reciprocal_approximate_ftz(nvfp4_quantize_mul(SFValue, reciprocalSFScaleVal))
            : 0.0f;
#else
    outputScale = fp8SFVal != 0 ? reciprocal_approximate_ftz(SFValue * reciprocalSFScaleVal) : 0.0f;
#endif
  }

  if constexpr (!UE8M0_SF && IsNVFP44Over6Config<NVFP4_4OVER6_CONFIG>::value) {
#if !(defined(FLASHINFER_FP4_SOFTWARE_CVT) && __CUDA_ARCH__ < 1000)
    if (vecMax == 0.0f) {
      if (SFout) {
        *SFout = 0;
      }
      return ReturnType{0};
    }
#endif

    constexpr float E2M1_MAX_VALUE = 6.0f;
    float sfHighPrecision6;
    if constexpr (DISABLE_FP4_QUANT_FAST_MATH) {
      sfHighPrecision6 = __fmul_rn(__fdiv_rn(vecMax, E2M1_MAX_VALUE), SFScaleVal);
    } else {
      sfHighPrecision6 = SFScaleVal * (vecMax * reciprocal_approximate_ftz(E2M1_MAX_VALUE));
    }
    float sfHighPrecision4;
    if constexpr (DISABLE_FP4_QUANT_FAST_MATH) {
      sfHighPrecision4 = __fmul_rn(sfHighPrecision6, 1.5f);
    } else {
      sfHighPrecision4 = sfHighPrecision6 * 1.5f;
    }

#if defined(FLASHINFER_FP4_SOFTWARE_CVT) && __CUDA_ARCH__ < 890
    uint8_t const fp8SFVal4 = fp32_to_e4m3_sw(sfHighPrecision4);
    uint8_t const fp8SFVal6 = fp32_to_e4m3_sw(sfHighPrecision6);
    float const sfValue4 = e4m3_to_fp32_sw(fp8SFVal4);
    float const sfValue6 = e4m3_to_fp32_sw(fp8SFVal6);
#else
    __nv_fp8_e4m3 tmp4 = __nv_fp8_e4m3(sfHighPrecision4);
    __nv_fp8_e4m3 tmp6 = __nv_fp8_e4m3(sfHighPrecision6);
    uint8_t const fp8SFVal4 = tmp4.__x;
    uint8_t const fp8SFVal6 = tmp6.__x;
    float const sfValue4 = static_cast<float>(tmp4);
    float const sfValue6 = static_cast<float>(tmp6);
#endif
    float globalDecodeScale;
    if constexpr (DISABLE_FP4_QUANT_FAST_MATH) {
      globalDecodeScale = __fdiv_rn(1.0f, SFScaleVal);
    } else {
      globalDecodeScale = reciprocal_approximate_ftz(SFScaleVal);
    }
    constexpr float ERROR_DENOM = E2M1_MAX_VALUE * float(NVFP4_4OVER6_CONFIG::e4m3Max);
    float outputScale4;
    float outputScale6;
    if constexpr (DISABLE_FP4_QUANT_FAST_MATH) {
      outputScale4 = fminf(__fdiv_rn(1.0f, __fmul_rn(sfValue4, globalDecodeScale)), FLT_MAX);
      outputScale6 = fminf(__fdiv_rn(1.0f, __fmul_rn(sfValue6, globalDecodeScale)), FLT_MAX);
    } else {
      outputScale4 = reciprocal_approximate_ftz(sfValue4 * globalDecodeScale);
      outputScale6 = reciprocal_approximate_ftz(sfValue6 * globalDecodeScale);
    }

    float2 fp2Vals[CVT_ELTS_PER_THREAD / 2];
    float2 fp2Vals4[CVT_ELTS_PER_THREAD / 2];
    float2 fp2Vals6[CVT_ELTS_PER_THREAD / 2];

#pragma unroll
    for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++) {
      if constexpr (std::is_same_v<Type, half>) {
        fp2Vals[i] = __half22float2(vec.elts[i]);
      } else {
        fp2Vals[i] = __bfloat1622float2(vec.elts[i]);
      }
      if constexpr (DISABLE_FP4_QUANT_FAST_MATH) {
        fp2Vals4[i].x = __fmul_rn(fp2Vals[i].x, outputScale4);
        fp2Vals4[i].y = __fmul_rn(fp2Vals[i].y, outputScale4);
        fp2Vals6[i].x = __fmul_rn(fp2Vals[i].x, outputScale6);
        fp2Vals6[i].y = __fmul_rn(fp2Vals[i].y, outputScale6);
      } else {
        fp2Vals4[i].x = fp2Vals[i].x * outputScale4;
        fp2Vals4[i].y = fp2Vals[i].y * outputScale4;
        fp2Vals6[i].x = fp2Vals[i].x * outputScale6;
        fp2Vals6[i].y = fp2Vals[i].y * outputScale6;
      }
    }

    ReturnType const e2m1Vec4 = fp32_vec_to_e2m1(fp2Vals4);
    ReturnType const e2m1Vec6 = fp32_vec_to_e2m1(fp2Vals6);
    uint64_t const e2m1Bits4 = static_cast<uint64_t>(e2m1Vec4);
    uint64_t const e2m1Bits6 = static_cast<uint64_t>(e2m1Vec6);
    float error4 = 0.0f;
    float error6 = 0.0f;

    // On SM8x in software, each element's errors are kept and added up after the loop.
    [[maybe_unused]] float errors4[CVT_ELTS_PER_THREAD], errors6[CVT_ELTS_PER_THREAD];
    auto const addError = [](float& error, [[maybe_unused]] float& kept, float elementError) {
#if defined(FLASHINFER_FP4_SOFTWARE_CVT) && __CUDA_ARCH__ < 1000
      kept = elementError;
#else
      error = __fadd_rn(error, elementError);
#endif
    };

#if defined(FLASHINFER_FP4_SOFTWARE_CVT) && __CUDA_ARCH__ < 1000
    // Per token: __fdiv_rn(x, ERROR_DENOM) as its fast path (reciprocal, one FMA correction) with
    // no range check, exact for |x| in [2^-101, FLT_MAX] (FTZ or not); x = c rowAmax with c 0 (+0:
    // the same error) or |c| in [2^-10, 2^12].
    if (!NVFP4_4OVER6_CONFIG::errUseFastMath && rowAmax >= 0x1p-90f && rowAmax <= 0x1p100f) {
      constexpr float kInv = 1.0f / ERROR_DENOM;
#pragma unroll
      for (int i = 0; i < CVT_ELTS_PER_THREAD; i++) {
        auto const error = [&](uint64_t bits, float sfValue) {
          float const e2m1 = e2m1_to_fp32_sw(static_cast<uint32_t>(bits >> (4 * i)));
          float const x = __fmul_rn(__fmul_rn(e2m1, sfValue), rowAmax);
          float const q = __fmul_rn(x, kInv);
          return compute_4over6_error_rn<NVFP4_4OVER6_CONFIG>(
              __fsub_rn(__fmaf_rn(__fmaf_rn(-ERROR_DENOM, q, x), kInv, q),
                        i % 2 ? fp2Vals[i / 2].y : fp2Vals[i / 2].x));
        };
        errors4[i] = error(e2m1Bits4, sfValue4);
        errors6[i] = error(e2m1Bits6, sfValue6);
      }
      goto blockErrors;  // the upstream loop below stays as is for the other rows
    }
#endif
#pragma unroll
    for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++) {
      uint32_t const byte4 = static_cast<uint32_t>((e2m1Bits4 >> (8 * i)) & 0xFF);
      uint32_t const byte6 = static_cast<uint32_t>((e2m1Bits6 >> (8 * i)) & 0xFF);
      if constexpr (NVFP4_4OVER6_CONFIG::errUseFastMath) {
        float2 const candidate4 = e2m1x2_byte_scaled_e4m3_to_float2(byte4, fp8SFVal4);
        float2 const candidate6 = e2m1x2_byte_scaled_e4m3_to_float2(byte6, fp8SFVal6);
        float2 originalScaled;
        float diff4;
        float diff6;
        originalScaled.x = __fmul_rn(fp2Vals[i].x, SFScaleVal);
        originalScaled.y = __fmul_rn(fp2Vals[i].y, SFScaleVal);
        diff4 = __fsub_rn(candidate4.x, originalScaled.x);
        addError(error4, errors4[2 * i], compute_4over6_error_rn<NVFP4_4OVER6_CONFIG>(diff4));
        diff6 = __fsub_rn(candidate6.x, originalScaled.x);
        addError(error6, errors6[2 * i], compute_4over6_error_rn<NVFP4_4OVER6_CONFIG>(diff6));
        diff4 = __fsub_rn(candidate4.y, originalScaled.y);
        addError(error4, errors4[2 * i + 1], compute_4over6_error_rn<NVFP4_4OVER6_CONFIG>(diff4));
        diff6 = __fsub_rn(candidate6.y, originalScaled.y);
        addError(error6, errors6[2 * i + 1], compute_4over6_error_rn<NVFP4_4OVER6_CONFIG>(diff6));
      } else {
        float2 const e2m1Val4 = e2m1x2_byte_to_float2(byte4);
        float2 const e2m1Val6 = e2m1x2_byte_to_float2(byte6);
        float diff4;
        float dequant4 =
            rowAmax > 0.0f
                ? __fdiv_rn(__fmul_rn(__fmul_rn(e2m1Val4.x, sfValue4), rowAmax), ERROR_DENOM)
                : __fmul_rn(__fmul_rn(e2m1Val4.x, sfValue4), globalDecodeScale);
        diff4 = __fsub_rn(dequant4, fp2Vals[i].x);
        addError(error4, errors4[2 * i], compute_4over6_error_rn<NVFP4_4OVER6_CONFIG>(diff4));

        float diff6;
        float dequant6 =
            rowAmax > 0.0f
                ? __fdiv_rn(__fmul_rn(__fmul_rn(e2m1Val6.x, sfValue6), rowAmax), ERROR_DENOM)
                : __fmul_rn(__fmul_rn(e2m1Val6.x, sfValue6), globalDecodeScale);
        diff6 = __fsub_rn(dequant6, fp2Vals[i].x);
        addError(error6, errors6[2 * i], compute_4over6_error_rn<NVFP4_4OVER6_CONFIG>(diff6));

        dequant4 = rowAmax > 0.0f
                       ? __fdiv_rn(__fmul_rn(__fmul_rn(e2m1Val4.y, sfValue4), rowAmax), ERROR_DENOM)
                       : __fmul_rn(__fmul_rn(e2m1Val4.y, sfValue4), globalDecodeScale);
        diff4 = __fsub_rn(dequant4, fp2Vals[i].y);
        addError(error4, errors4[2 * i + 1], compute_4over6_error_rn<NVFP4_4OVER6_CONFIG>(diff4));

        dequant6 = rowAmax > 0.0f
                       ? __fdiv_rn(__fmul_rn(__fmul_rn(e2m1Val6.y, sfValue6), rowAmax), ERROR_DENOM)
                       : __fmul_rn(__fmul_rn(e2m1Val6.y, sfValue6), globalDecodeScale);
        diff6 = __fsub_rn(dequant6, fp2Vals[i].y);
        addError(error6, errors6[2 * i + 1], compute_4over6_error_rn<NVFP4_4OVER6_CONFIG>(diff6));
      }
    }

#if defined(FLASHINFER_FP4_SOFTWARE_CVT) && __CUDA_ARCH__ < 1000
  blockErrors:
    // Block errors add up in element order, as in a 16-element thread, so the 4/6 choice is width
    // independent: the pair's upper thread continues the lower thread's sum; both take its total.
    auto const addErrors = [&] {
#pragma unroll
      for (int i = 0; i < CVT_ELTS_PER_THREAD; i++) {
        error4 = __fadd_rn(error4, errors4[i]);
        error6 = __fadd_rn(error6, errors6[i]);
      }
    };
    addErrors();
    if constexpr (CVT_NUM_THREADS_PER_SF >= 2) {
      uint32_t const sfGroupMask = cvt_sf_group_shfl_mask<CVT_NUM_THREADS_PER_SF>();
      error4 = __shfl_sync(sfGroupMask, error4, 0, 2);
      error6 = __shfl_sync(sfGroupMask, error6, 0, 2);
      addErrors();
      error4 = __shfl_sync(sfGroupMask, error4, 1, 2);
      error6 = __shfl_sync(sfGroupMask, error6, 1, 2);
    }
    // A zero block returns only now: every lane in the SF group must reach the shuffles.
    if (vecMax == 0.0f) {
      if (SFout) *SFout = 0;
      return ReturnType{0};
    }
    if constexpr (CVT_NUM_THREADS_PER_SF == 4) {
      uint32_t const sfGroupMask = cvt_sf_group_shfl_mask<CVT_NUM_THREADS_PER_SF>();
      error4 = __fadd_rn(error4, __shfl_xor_sync(sfGroupMask, error4, 2));
      error6 = __fadd_rn(error6, __shfl_xor_sync(sfGroupMask, error6, 2));
    }
#else
    if constexpr (CVT_NUM_THREADS_PER_SF >= 2) {
      if (__activemask() == 0xffffffffu) {
        error4 = __fadd_rn(error4, __shfl_xor_sync(0xffffffffu, error4, 1));
        error6 = __fadd_rn(error6, __shfl_xor_sync(0xffffffffu, error6, 1));
        if constexpr (CVT_NUM_THREADS_PER_SF == 4) {
          error4 = __fadd_rn(error4, __shfl_xor_sync(0xffffffffu, error4, 2));
          error6 = __fadd_rn(error6, __shfl_xor_sync(0xffffffffu, error6, 2));
        }
      } else {
        uint32_t const sfGroupMask = cvt_sf_group_shfl_mask<CVT_NUM_THREADS_PER_SF>();
        error4 = __fadd_rn(error4, __shfl_xor_sync(sfGroupMask, error4, 1));
        error6 = __fadd_rn(error6, __shfl_xor_sync(sfGroupMask, error6, 1));
        if constexpr (CVT_NUM_THREADS_PER_SF == 4) {
          error4 = __fadd_rn(error4, __shfl_xor_sync(sfGroupMask, error4, 2));
          error6 = __fadd_rn(error6, __shfl_xor_sync(sfGroupMask, error6, 2));
        }
      }
    }
#endif

    if (error4 < error6) {
      if (SFout) {
        *SFout = fp8SFVal4;
      }
      return e2m1Vec4;
    }
    if (SFout) {
      *SFout = fp8SFVal6;
    }
    return e2m1Vec6;
  }

  if (SFout) {
    // Write the SF to global memory (STG.8).
    *SFout = fp8SFVal;
  }

  // Convert the input to float.
  float2 fp2Vals[CVT_ELTS_PER_THREAD / 2];

#pragma unroll
  for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++) {
    if constexpr (std::is_same_v<Type, half>) {
      fp2Vals[i] = __half22float2(vec.elts[i]);
    } else {
      fp2Vals[i] = __bfloat1622float2(vec.elts[i]);
    }
    if constexpr (UE8M0_SF) {
      fp2Vals[i].x = mx_quantize_mul(fp2Vals[i].x, outputScale);
      fp2Vals[i].y = mx_quantize_mul(fp2Vals[i].y, outputScale);
    } else {
#if defined(FLASHINFER_FP4_SOFTWARE_CVT) && __CUDA_ARCH__ < 1000
      fp2Vals[i].x = nvfp4_quantize_mul(fp2Vals[i].x, outputScale);
      fp2Vals[i].y = nvfp4_quantize_mul(fp2Vals[i].y, outputScale);
#else
      fp2Vals[i].x *= outputScale;
      fp2Vals[i].y *= outputScale;
#endif
    }
  }

  // Convert to e2m1 values.
  ReturnType e2m1Vec = fp32_vec_to_e2m1(fp2Vals);

  // Write the e2m1 values to global memory.
  return e2m1Vec;
#else
  return 0;
#endif
}

template <class Type, int SF_VEC_SIZE, int CVT_ELTS_PER_THREAD, bool UE8M0_SF,
          bool TE_EXACT_NVFP4 = false>
__device__ std::conditional_t<CVT_ELTS_PER_THREAD == 16, uint64_t, uint32_t>
cvt_warp_fp16_to_fp4_with_vec_max(PackedVec<Type, CVT_ELTS_PER_THREAD>& vec, float SFScaleVal,
                                  float reciprocalSFScaleVal, float vecMax, uint8_t* SFout) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  static_assert(CVT_ELTS_PER_THREAD == 8 || CVT_ELTS_PER_THREAD == 16,
                "CVT_ELTS_PER_THREAD must be 8 or 16");

  using ReturnType = std::conditional_t<CVT_ELTS_PER_THREAD == 16, uint64_t, uint32_t>;

  // 8 bits representation of the SF.
  uint8_t fp8SFVal;
  float outputScale;
  // Write the SF to global memory (STG.8).
  if constexpr (UE8M0_SF) {
    __nv_fp8_e8m0 tmp;
    // Scale the max value to the range of E2m1.
    vecMax = mx_quantize_mul(vecMax, reciprocal_approximate_ftz(6.0f));
    tmp.__x = __nv_cvt_float_to_e8m0(vecMax, __NV_SATFINITE, cudaRoundPosInf);

    fp8SFVal = tmp.__x;
    outputScale = ue8m0_inverse_scale(fp8SFVal);
  } else if constexpr (TE_EXACT_NVFP4) {
    // Get the SF (max value of the vector / max value of e2m1).
    // maximum value of e2m1 = 6.0.
    constexpr float fp4_max_inv = 1.0f / 6.0f;
    float SFValue = vecMax != 0.0f ? vecMax * (SFScaleVal * fp4_max_inv) : 0.0f;

    // Here SFValue is always positive, so E4M3 is the same as UE4M3.
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
    fp8SFVal = tmp.__x;
    SFValue = static_cast<float>(tmp);
    // Match TE's encode scale: 1 / (fp32(fp8(SFValue)) * reciprocalSFScaleVal).
    outputScale = vecMax != 0 ? __fdiv_rn(1.0f, SFValue * reciprocalSFScaleVal) : 0.0f;
  } else {
    // Get the SF (max value of the vector / max value of e2m1).
    // maximum value of e2m1 = 6.0.
    // TODO: use half as compute data type.
    auto SFValue = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));

    // Here SFValue is always positive, so E4M3 is the same as UE4M3.
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
    fp8SFVal = tmp.__x;
    SFValue = static_cast<float>(tmp);
    outputScale = fp8SFVal != 0 ? reciprocal_approximate_ftz(SFValue * reciprocalSFScaleVal) : 0.0f;
  }

  if (SFout) {
    // Write the SF to global memory (STG.8).
    *SFout = fp8SFVal;
  }

  // Convert the input to float.
  float2 fp2Vals[CVT_ELTS_PER_THREAD / 2];

#pragma unroll
  for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++) {
    if constexpr (std::is_same_v<Type, half>) {
      fp2Vals[i] = __half22float2(vec.elts[i]);
    } else {
      fp2Vals[i] = __bfloat1622float2(vec.elts[i]);
    }
    if constexpr (UE8M0_SF) {
      fp2Vals[i].x = mx_quantize_mul(fp2Vals[i].x, outputScale);
      fp2Vals[i].y = mx_quantize_mul(fp2Vals[i].y, outputScale);
    } else {
      fp2Vals[i].x *= outputScale;
      fp2Vals[i].y *= outputScale;
    }
  }

  // Convert to e2m1 values.
  ReturnType e2m1Vec = fp32_vec_to_e2m1(fp2Vals);

  // Write the e2m1 values to global memory.
  return e2m1Vec;
#else
  return 0;
#endif
}

template <class Type, int SF_VEC_SIZE, int CVT_ELTS_PER_THREAD, bool UE8M0_SF>
__device__ uint64_t cvt_warp_fp8_to_fp4(PackedVec<Type, CVT_ELTS_PER_THREAD>& vec, float SFScaleVal,
                                        uint8_t* SFout) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 || defined(FLASHINFER_FP4_SOFTWARE_CVT))

  // Because the return value is a uint64_t, we need to ensure that the CVT_ELTS_PER_THREAD is 16.
  static_assert(CVT_ELTS_PER_THREAD == 16, "CVT_ELTS_PER_THREAD must be 16");

  float const dequant_to_fp16_scale = 6.f * reciprocal_approximate_ftz(SFScaleVal);

  // Dequant fp8 to fp16
  __half2 vec_half2[8];
#pragma unroll
  for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++) {
    float2 tmp = static_cast<float2>(vec.elts[i]);
    tmp.x *= dequant_to_fp16_scale;
    tmp.y *= dequant_to_fp16_scale;
    vec_half2[i] = __float22half2_rn(tmp);
  }

  // Get absolute maximum values among the local 8 values.
  auto localMax = __habs2(vec_half2[0]);
  // Local maximum value.
#pragma unroll
  for (int i = 1; i < CVT_ELTS_PER_THREAD / 2; i++) {
    localMax = __hmax2(localMax, __habs2(vec_half2[i]));
  }

  constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / CVT_ELTS_PER_THREAD;
  // For block 32, reduce the local max across the two threads sharing the scale factor.
  localMax = cvt_sf_group_reduce_max<CVT_NUM_THREADS_PER_SF>(localMax);

  // Get the final absolute maximum values.
  float vecMax = float(__hmax(localMax.x, localMax.y));

  // Get the SF (max value of the vector / max value of e2m1).
  // maximum value of e2m1 = 6.0.
  // TODO: use half as compute data type.
  float SFValue = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));
  float SFValueNarrow;
  float outputScale;
  // 8 bits representation of the SF.
  uint8_t fp8SFVal;
  // Write the SF to global memory (STG.8).
  if constexpr (UE8M0_SF) {
    __nv_fp8_e8m0 tmp;
    tmp.__x = __nv_cvt_float_to_e8m0(SFValue, __NV_SATFINITE, cudaRoundPosInf);
    fp8SFVal = tmp.__x;
    outputScale = vecMax != 0.0f ? SFScaleVal * ue8m0_inverse_scale(fp8SFVal) : 0.0f;
  } else {
    // Here SFValue is always positive, so E4M3 is the same as UE4M3.
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
    fp8SFVal = tmp.__x;
    SFValueNarrow = static_cast<float>(tmp);
    // Get the output scale.
    // Recipe: final_scale = reciprocal(fp32(fp8(SFValue * SFScaleVal))) * reciprocal(SFScaleVal))
    outputScale = SFValue != 0 ? SFScaleVal * reciprocal_approximate_ftz(SFValueNarrow) : 0.0f;
  }

  if (SFout) {
    // Write the SF to global memory (STG.8).
    *SFout = fp8SFVal;
  }

  // Convert the input to float.
  float2 fp2Vals[CVT_ELTS_PER_THREAD / 2];

#pragma unroll
  for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++) {
    fp2Vals[i] = __half22float2(vec_half2[i]);
    fp2Vals[i].x *= outputScale;
    fp2Vals[i].y *= outputScale;
  }

  // Convert to e2m1 values.
  uint64_t e2m1Vec = fp32_vec_to_e2m1(fp2Vals);

  // Write the e2m1 values to global memory.
  return e2m1Vec;
#else
  return 0;
#endif
}

// Quantizes the provided PackedVec into the uint64_t (8 e4m3) or uint4 (16 e4m3) output.
template <class Type, int SF_VEC_SIZE, int CVT_ELTS_PER_THREAD>
__device__ std::conditional_t<CVT_ELTS_PER_THREAD == 16, uint4, uint64_t> cvt_warp_fp16_to_mxfp8(
    PackedVec<Type, CVT_ELTS_PER_THREAD>& vec, uint8_t* SFout) {
  using ReturnType = std::conditional_t<CVT_ELTS_PER_THREAD == 16, uint4, uint64_t>;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 || defined(FLASHINFER_FP4_SOFTWARE_CVT))
  static_assert(CVT_ELTS_PER_THREAD == 8 || CVT_ELTS_PER_THREAD == 16,
                "CVT_ELTS_PER_THREAD must be 8 or 16");
  // Get absolute maximum values among the local elements.
  auto localMax = cuda_abs(vec.elts[0]);

// Local maximum value.
#pragma unroll
  for (int i = 1; i < CVT_ELTS_PER_THREAD / 2; i++) {
    localMax = cuda_max(localMax, cuda_abs(vec.elts[i]));
  }

  constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / CVT_ELTS_PER_THREAD;
  // Get the absolute maximum among all 16 values (two threads for 16, four threads for 32).
  localMax = cvt_sf_group_reduce_max<CVT_NUM_THREADS_PER_SF>(localMax);
  // Get the final absolute maximum values.
  float vecMax = float(cuda_max(localMax.x, localMax.y));

  // Get the SF (max value of the vector / max value of mxfp8).
  float SFValue = mx_quantize_mul(vecMax, reciprocal_approximate_ftz(448.0f));
  // 8 bits representation of the SF.
  uint8_t fp8SFVal;
  // Write the SF to global memory (STG.8).
  __nv_fp8_e8m0 tmpSFVal;
  tmpSFVal.__x = __nv_cvt_float_to_e8m0(SFValue, __NV_SATFINITE, cudaRoundPosInf);
  fp8SFVal = tmpSFVal.__x;
  float outputScale = ue8m0_inverse_scale(fp8SFVal);

  if (SFout) {
    // Write the SF to global memory (STG.8).
    *SFout = fp8SFVal;
  }

  // Convert the input to float.
  float2 fp2Vals[CVT_ELTS_PER_THREAD / 2];

#pragma unroll
  for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++) {
    if constexpr (std::is_same_v<Type, half>) {
      fp2Vals[i] = __half22float2(vec.elts[i]);
    } else {
      fp2Vals[i] = __bfloat1622float2(vec.elts[i]);
    }
    fp2Vals[i].x = mx_quantize_mul(fp2Vals[i].x, outputScale);
    fp2Vals[i].y = mx_quantize_mul(fp2Vals[i].y, outputScale);
    // Saturate to +/-E4M3 max (448) so inf / overflow map to the max finite
    // value instead of NaN. This matches torch's saturating float8_e4m3fn cast.
    fp2Vals[i].x = fmaxf(fminf(fp2Vals[i].x, 448.0f), -448.0f);
    fp2Vals[i].y = fmaxf(fminf(fp2Vals[i].y, 448.0f), -448.0f);
  }

  // Convert to e4m3 values. Overload selected by `fp2Vals` array length:
  // ELTS_PER_THREAD=8 -> uint64_t (8 e4m3); ELTS_PER_THREAD=16 -> uint4 (16 e4m3).
  ReturnType e4m3Vec = fp32_vec_to_e4m3(fp2Vals);

  // Write the e4m3 values to global memory.
  return e4m3Vec;
#else
  return ReturnType{};
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Scale factor offset calculation functions

inline __device__ __host__ int64_t get_sf_out_offset_128x4(int batchIdx, int mIdx, int kIdx,
                                                           int numRows, int numColVecs) {
  // batched tensor
  // SF layout [numBTiles, numMTiles, numKTiles, 32 (mTile), 4 (mTile), 4(kTile)]
  // --> index [bTileIdx, mTileIdx, kTileIdx, outerMIdx, innerMIdx, innerKIdx]
  int32_t innerKIdx = (kIdx % 4);
  int64_t innerKStride = 1;

  int32_t innerMIdx = (mIdx % (32 * 4)) / 32;
  int64_t innerMStride = 4 * innerKStride;  // 4

  // M tile layout [32, 4] is column-major.
  int32_t outerMIdx = (mIdx % 32);
  int64_t outerMStride = 4 * innerMStride;  // 16

  int32_t kTileIdx = (kIdx / 4);
  int64_t kTileStride = 32 * outerMStride;  // 512

  // SF vector size 16 or 32. We round the "numCols" up to a multiple of 64 or 128.
  // It is the same as rounding the "numColVecs" up to a multiple of 4.
  int32_t numKTiles = (numColVecs + 4 - 1) / 4;

  int32_t mTileIdx = mIdx / (32 * 4);
  int64_t mTileStride = numKTiles * kTileStride;

  // Each SF block has 128 rows so pad rows to the multiple of 128.
  int32_t numMTiles = (numRows + 128 - 1) / 128;
  int64_t bTileStride = numMTiles * mTileStride;

  // Compute the global offset.
  int64_t SFOffset = batchIdx * bTileStride + mTileIdx * mTileStride + kTileIdx * kTileStride +
                     outerMIdx * outerMStride + innerMIdx * innerMStride + innerKIdx * innerKStride;

  return SFOffset;
}

inline __device__ __host__ int64_t get_sf_out_offset_8x4(int batchIdx, int mIdx, int kIdx,
                                                         int numRows, int numCols) {
  // batched tensor
  // SF layout [numBTiles, numMTiles, numKTiles, 8 (mTile), 4(kTile)]
  // --> index [bTileIdx, mTileIdx, kTileIdx, innerMIdx, innerKIdx]
  const int32_t mTile = 8;
  int32_t innerKIdx = (kIdx % 4);
  int64_t innerKStride = 1;

  int32_t innerMIdx = (mIdx % mTile);
  int64_t mStride = 4 * innerKStride;

  int32_t kTileIdx = (kIdx / 4);
  int64_t kTileStride = mTile * mStride;

  int32_t numKTiles = (numCols + 4 - 1) / 4;
  int32_t mTileIdx = mIdx / mTile;
  int64_t mTileStride = numKTiles * kTileStride;

  int32_t numMTiles = (numRows + 8 - 1) / 8;
  int64_t bTileStride = numMTiles * mTileStride;

  int64_t SFOffset = batchIdx * bTileStride + mTileIdx * mTileStride + kTileIdx * kTileStride +
                     innerMIdx * mStride + innerKIdx * innerKStride;

  return SFOffset;
}

inline __device__ __host__ int64_t get_sf_out_offset_128x4(int mIdx, int kIdx, int numColVecs) {
  // SF layout [numMTiles, numKTiles, 32 (mTile), 4 (mTile), 4(kTile)]
  // --> index [mTileIdx, kTileIdx, outerMIdx, innerMIdx, innerKIdx]

  int32_t innerKIdx = (kIdx % 4);
  int64_t innerKStride = 1;

  int32_t innerMIdx = (mIdx % (32 * 4)) / 32;
  int64_t innerMStride = 4 * innerKStride;  // 4

  // M tile layout [32, 4] is column-major.
  int32_t outerMIdx = (mIdx % 32);
  int64_t outerMStride = 4 * innerMStride;  // 16

  int32_t kTileIdx = (kIdx / 4);
  int64_t kTileStride = 32 * outerMStride;  // 512

  // SF vector size 16 or 32. We round the "numCols" up to a multiple of 64 or 128.
  // It is the same as rounding the "numColVecs" up to a multiple of 4.
  int32_t numKTiles = (numColVecs + 4 - 1) / 4;

  int32_t mTileIdx = mIdx / (32 * 4);
  int64_t mTileStride = numKTiles * kTileStride;

  // Compute the global offset.
  int64_t SFOffset = mTileIdx * mTileStride + kTileIdx * kTileStride + outerMIdx * outerMStride +
                     innerMIdx * innerMStride + innerKIdx * innerKStride;

  return SFOffset;
}

inline __device__ __host__ int64_t get_sf_out_offset_8x4(int mIdx, int kIdx, int numCols) {
  // SF layout [numMTiles, numKTiles, 8 (mTile), 4(kTile)]
  // --> index [mTileIdx, kTileIdx, innerMIdx, innerKIdx]
  const int32_t mTile = 8;
  int32_t innerKIdx = (kIdx % 4);
  int64_t innerKStride = 1;

  int32_t innerMIdx = (mIdx % mTile);
  int64_t mStride = 4 * innerKStride;

  int32_t kTileIdx = (kIdx / 4);
  int64_t kTileStride = mTile * mStride;

  int32_t numKTiles = (numCols + 4 - 1) / 4;
  int32_t mTileIdx = mIdx / mTile;
  int64_t mTileStride = numKTiles * kTileStride;

  int64_t SFOffset = mTileIdx * mTileStride + kTileIdx * kTileStride + innerMIdx * mStride +
                     innerKIdx * innerKStride;

  return SFOffset;
}

template <class SFType, int CVT_NUM_THREADS_PER_SF>
__device__ uint8_t* cvt_quant_get_sf_out_offset(std::optional<int> batchIdx, int rowIdx,
                                                int colVecIdx, std::optional<int> numRows,
                                                int numColVecs, SFType* SFout,
                                                QuantizationSFLayout layout) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 || defined(FLASHINFER_FP4_SOFTWARE_CVT))
  static_assert(CVT_NUM_THREADS_PER_SF == 1 || CVT_NUM_THREADS_PER_SF == 2 ||
                CVT_NUM_THREADS_PER_SF == 4);

  // One pair of threads write one SF to global memory.
  // TODO: stage through smem for packed STG.32
  // is it better than STG.8 from 4 threads ?
  if (threadIdx.x % CVT_NUM_THREADS_PER_SF == 0) {
    if (layout == QuantizationSFLayout::SWIZZLED_128x4 ||
        layout == QuantizationSFLayout::SWIZZLED_8x4) {
      // SF vector index (16 elements share one SF in the K dimension).
      // numRows and numCols are unpadded.
      uint32_t kIdx = colVecIdx / CVT_NUM_THREADS_PER_SF;
      uint32_t mIdx = rowIdx;

      uint32_t SFOffset;
      if (batchIdx.has_value()) {
        SFOffset =
            layout == QuantizationSFLayout::SWIZZLED_128x4
                ? get_sf_out_offset_128x4(batchIdx.value(), mIdx, kIdx, numRows.value(), numColVecs)
                : get_sf_out_offset_8x4(batchIdx.value(), mIdx, kIdx, numRows.value(), numColVecs);
      } else {
        SFOffset = layout == QuantizationSFLayout::SWIZZLED_128x4
                       ? get_sf_out_offset_128x4(mIdx, kIdx, numColVecs)
                       : get_sf_out_offset_8x4(mIdx, kIdx, numColVecs);
      }
      return reinterpret_cast<uint8_t*>(SFout) + SFOffset;
    } else if (layout == QuantizationSFLayout::LINEAR) {
      // Linear row-major layout, no padding required.
      uint32_t KTileIdx = colVecIdx / CVT_NUM_THREADS_PER_SF;

      uint32_t numKTiles = numColVecs;
      uint32_t mTileStride = numKTiles;

      uint32_t BTileStride = numRows.value_or(0) * mTileStride;

      uint32_t SFOffset = batchIdx.value_or(0) * BTileStride + rowIdx * mTileStride + KTileIdx;
      return reinterpret_cast<uint8_t*>(SFout) + SFOffset;
    } else {
      return nullptr;
    }
  }
#endif
  return nullptr;
}

template <class SFType, int CVT_FP4_SF_VEC_SIZE, int CVT_FP4_NUM_THREADS_PER_SF>
__device__ uint8_t* cvt_quant_to_fp4_get_sf_out_offset(int rowIdx, int colIdx, int numCols,
                                                       SFType* SFout) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 || defined(FLASHINFER_FP4_SOFTWARE_CVT))
  static_assert(CVT_FP4_NUM_THREADS_PER_SF == 1 || CVT_FP4_NUM_THREADS_PER_SF == 2);

  // One pair of threads write one SF to global memory.
  // TODO: stage through smem for packed STG.32
  // is it better than STG.8 from 4 threads ?
  if (threadIdx.x % CVT_FP4_NUM_THREADS_PER_SF == 0) {
    // SF vector index (16 elements share one SF in the K dimension).
    int32_t kIdx = colIdx / CVT_FP4_NUM_THREADS_PER_SF;
    int32_t mIdx = rowIdx;

    // SF layout [numMTiles, numKTiles, 32 (mTile), 4 (mTile), 4(kTile)]
    // --> index [mTileIdx, kTileIdx, outerMIdx, innerMIdx, innerKIdx]

    int32_t mTileIdx = mIdx / (32 * 4);
    // SF vector size 16.
    int factor = CVT_FP4_SF_VEC_SIZE * 4;
    int32_t numKTiles = (numCols + factor - 1) / factor;
    int64_t mTileStride = numKTiles * 32 * 4 * 4;

    int32_t kTileIdx = (kIdx / 4);
    int64_t kTileStride = 32 * 4 * 4;

    // M tile layout [32, 4] is column-major.
    int32_t outerMIdx = (mIdx % 32);
    int64_t outerMStride = 4 * 4;

    int32_t innerMIdx = (mIdx % (32 * 4)) / 32;
    int64_t innerMStride = 4;

    int32_t innerKIdx = (kIdx % 4);
    int64_t innerKStride = 1;

    // Compute the global offset.
    int64_t SFOffset = mTileIdx * mTileStride + kTileIdx * kTileStride + outerMIdx * outerMStride +
                       innerMIdx * innerMStride + innerKIdx * innerKStride;

    return reinterpret_cast<uint8_t*>(SFout) + SFOffset;
  }
#endif
  return nullptr;
}

__device__ __forceinline__ float silu(const float& val) { return val / (1.0f + __expf(-val)); }

template <class Type, int CVT_ELTS_PER_THREAD>
inline __device__ void silu_and_mul(PackedVec<Type, CVT_ELTS_PER_THREAD>& x_vec,
                                    const PackedVec<Type, CVT_ELTS_PER_THREAD>& y_vec) {
  float2 x[CVT_ELTS_PER_THREAD / 2];
  float2 y[CVT_ELTS_PER_THREAD / 2];

#pragma unroll
  for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++) {
    if constexpr (std::is_same_v<Type, half>) {
      x[i] = __half22float2(x_vec.elts[i]);
      y[i] = __half22float2(y_vec.elts[i]);
      x[i].x = silu(x[i].x) * y[i].x;
      x[i].y = silu(x[i].y) * y[i].y;
      x_vec.elts[i] = __float22half2_rn(x[i]);
    } else {
      x[i] = __bfloat1622float2(x_vec.elts[i]);
      y[i] = __bfloat1622float2(y_vec.elts[i]);
      x[i].x = silu(x[i].x) * y[i].x;
      x[i].y = silu(x[i].y) * y[i].y;
      x_vec.elts[i] = __float22bfloat162_rn(x[i]);
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Helper functions for quantization kernel with TMA in high throughput mode

template <typename FuncT>
struct PatternVisitor {
  FuncT func;

  __device__ __host__ explicit PatternVisitor(FuncT&& func) : func(std::forward<FuncT>(func)) {}

  __device__ __host__ auto operator[](const uint32_t& i) { return func(i); }
};

template <class InputType>
struct TmaKernelTraits;

// Base template for 2-byte types (half, __nv_bfloat16)
// 2 bytes per element, 16 elements per thread = 32 bytes = 2 float4s
template <class T>
struct TmaKernelTraitsTwoBytes {
  using InputType = T;
  using SmemType = T;

  static constexpr int TMA_ROW_TILE = 16;
  static constexpr int TMA_COL_TILE = 64;  // 64 elements = 128 bytes
  static constexpr int NUM_STAGES = 4;
  static constexpr int SMEM_ROWS = TMA_ROW_TILE;      // Must match TMA_ROW_TILE for TMA loads
  static constexpr int SMEM_COLS = 8 * TMA_COL_TILE;  // 8 warps * 64 cols
  static constexpr int THREADS_PER_ROW = 4;           // laneIdx % 4
  static constexpr int ROWS_PER_WARP = 8;             // 32 / 4
  static constexpr int ROW_ITERATIONS = TMA_ROW_TILE / ROWS_PER_WARP;  // 2
  static constexpr int ELTS_PER_THREAD = 16;
  static constexpr int NUM_CONSUMER_WARPS = 8;
  // Columns per producer step; the kernel walks n only in whole chunks.
  static constexpr int TMA_COL_CHUNK = NUM_CONSUMER_WARPS * TMA_COL_TILE;

  static constexpr size_t SMEM_DATA_SIZE = NUM_STAGES * SMEM_ROWS * SMEM_COLS * sizeof(SmemType);
  static constexpr int SMEM_STAGE_SIZE = SMEM_ROWS * SMEM_COLS;

  // Thread indexing helper - encapsulates all index calculations
  struct ThreadIndexing {
    int const colIdxLocal;    // Thread's local column index within warp tile (constant)
    int const rowIdxLocal;    // Thread's local row index within warp (constant)
    int const baseColIdx;     // Base column index for this thread (constant)
    int const baseColVecIdx;  // Base column vector index (constant)
    int colIdx;               // Thread's global column index (in elements)
    int colVecIdx;            // Thread's column index in SF vector units

    __device__ ThreadIndexing(int laneIdx, int consumerWarpIdx)
        : colIdxLocal(laneIdx % THREADS_PER_ROW),
          rowIdxLocal(laneIdx / THREADS_PER_ROW),
          baseColIdx(consumerWarpIdx * TMA_COL_TILE + colIdxLocal * ELTS_PER_THREAD),
          baseColVecIdx(consumerWarpIdx * (TMA_COL_TILE / ELTS_PER_THREAD) + colIdxLocal),
          colIdx(baseColIdx),
          colVecIdx(baseColVecIdx) {}

    __device__ void reset() {
      colIdx = baseColIdx;
      colVecIdx = baseColVecIdx;
    }

    __device__ void advance_col() {
      colIdx += NUM_CONSUMER_WARPS * TMA_COL_TILE;
      colVecIdx = colIdx / ELTS_PER_THREAD;
    }
  };

  // Load input vector from shared memory for 2-byte types
  // Uses SWIZZLE_128B indexing, loads 2 float4s (32 bytes = 16 elements)
  template <typename PackedVecT>
  __device__ static PackedVecT load_input_vec(float4 const* base_float4, int threadRowIdxLocal,
                                              int threadColIdxLocal) {
    // Compute swizzled indices for SWIZZLE_128B
    int swizzled_col = threadColIdxLocal * 2;  // Each thread reads 2 float4s
    int col_after_swizzle_0 = threadRowIdxLocal ^ swizzled_col;
    int col_after_swizzle_1 = threadRowIdxLocal ^ (swizzled_col + 1);
    int float4_idx_0 = threadRowIdxLocal * TMA_COL_TILE / 8 + col_after_swizzle_0;
    int float4_idx_1 = threadRowIdxLocal * TMA_COL_TILE / 8 + col_after_swizzle_1;

    // Load 2 float4s (32 bytes)
    float4 load_data[2];
    load_data[0] = base_float4[float4_idx_0];
    load_data[1] = base_float4[float4_idx_1];
    return reinterpret_cast<PackedVecT&>(load_data[0]);
  }
};

// Specialization for half
template <>
struct TmaKernelTraits<half> : TmaKernelTraitsTwoBytes<half> {};

// Specialization for BF16
#ifdef ENABLE_BF16
template <>
struct TmaKernelTraits<__nv_bfloat16> : TmaKernelTraitsTwoBytes<__nv_bfloat16> {};
#endif

// Specialization for FP8 input (FP8_TO_FP4 native)
// FP8: 1 byte per element, 16 elements per thread = 16 bytes = 1 float4
template <>
struct TmaKernelTraits<__nv_fp8_e4m3> {
  using InputType = __nv_fp8_e4m3;
  using SmemType = __nv_fp8_e4m3;

  static constexpr int TMA_ROW_TILE = 8;
  static constexpr int TMA_COL_TILE = 128;  // 128 FP8 elements = 128 bytes
  static constexpr int NUM_STAGES = 6;
  static constexpr int SMEM_ROWS = TMA_ROW_TILE;      // Must match TMA_ROW_TILE for TMA loads
  static constexpr int SMEM_COLS = 8 * TMA_COL_TILE;  // 8 warps * 128 cols
  static constexpr int THREADS_PER_ROW = 8;           // laneIdx % 8
  static constexpr int ROWS_PER_WARP = 4;             // 32 / 8
  static constexpr int ROW_ITERATIONS = TMA_ROW_TILE / ROWS_PER_WARP;  // 2
  static constexpr int ELTS_PER_THREAD = 16;
  static constexpr int NUM_CONSUMER_WARPS = 8;
  // Columns per producer step; the kernel walks n only in whole chunks.
  static constexpr int TMA_COL_CHUNK = NUM_CONSUMER_WARPS * TMA_COL_TILE;

  static constexpr size_t SMEM_DATA_SIZE = NUM_STAGES * SMEM_ROWS * SMEM_COLS * sizeof(SmemType);
  static constexpr int SMEM_STAGE_SIZE = SMEM_ROWS * SMEM_COLS;

  // Thread indexing helper - encapsulates all index calculations
  struct ThreadIndexing {
    int const colIdxLocal;    // Thread's local column index within warp tile (constant)
    int const rowIdxLocal;    // Thread's local row index within warp (constant)
    int const baseColIdx;     // Base column index for this thread (constant)
    int const baseColVecIdx;  // Base column vector index (constant)
    int colIdx;               // Thread's global column index (in elements)
    int colVecIdx;            // Thread's column index in SF vector units

    __device__ ThreadIndexing(int laneIdx, int consumerWarpIdx)
        : colIdxLocal(laneIdx % THREADS_PER_ROW),
          rowIdxLocal(laneIdx / THREADS_PER_ROW),
          baseColIdx(consumerWarpIdx * TMA_COL_TILE + colIdxLocal * ELTS_PER_THREAD),
          baseColVecIdx(consumerWarpIdx * (TMA_COL_TILE / ELTS_PER_THREAD) + colIdxLocal),
          colIdx(baseColIdx),
          colVecIdx(baseColVecIdx) {}

    __device__ void reset() {
      colIdx = baseColIdx;
      colVecIdx = baseColVecIdx;
    }

    __device__ void advance_col() {
      colIdx += NUM_CONSUMER_WARPS * TMA_COL_TILE;
      colVecIdx = colIdx / ELTS_PER_THREAD;
    }
  };

  // Load input vector from shared memory for FP8
  // Uses linear indexing (no swizzle), loads 1 float4 (16 bytes = 16 FP8 elements)
  template <typename PackedVecT>
  __device__ static PackedVecT load_input_vec(float4 const* base_float4, int threadRowIdxLocal,
                                              int threadColIdxLocal) {
    // Linear indexing: compute float4 offset directly
    int float4_idx = threadRowIdxLocal * (TMA_COL_TILE / 16) + threadColIdxLocal;

    // Load 1 float4 (16 bytes)
    float4 load_data = base_float4[float4_idx];
    return reinterpret_cast<PackedVecT&>(load_data);
  }
};

// Shared memory size constants (for kernel launch)
constexpr size_t TMA_BARRIER_SECTION_SIZE = 1024;  // Reserved for barriers (aligned)

template <class InputType>
constexpr size_t get_tma_smem_size() {
  return TMA_BARRIER_SECTION_SIZE + TmaKernelTraits<InputType>::SMEM_DATA_SIZE;
}

}  // namespace kernels
TRTLLM_NAMESPACE_END
