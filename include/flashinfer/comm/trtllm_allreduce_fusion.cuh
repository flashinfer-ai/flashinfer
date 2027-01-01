#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#if CUDA_VERSION >= 12080
#include <cuda_fp4.h>
#endif

#include <cuda/atomic>
#include <cuda/std/limits>
#include <cuda/std/optional>
#include <tuple>
#include <type_traits>

#include "../exception.h"
#include "../fp4_layout.cuh"
#include "../logging.h"
#include "../utils.cuh"
#include "../vec_dtypes.cuh"

namespace flashinfer {

namespace trtllm_allreduce_fusion {

using flashinfer::QuantizationSFLayout;

namespace details {

static constexpr int CVT_FP4_ELTS_PER_THREAD = 8;
static constexpr int CVT_FP4_SF_VEC_SIZE = 16;
static constexpr int kBytesPerAccess = 16;
// The Lamport clear-size slot counts 16-bit units (see LamportComm); one store clears this many.
static constexpr int kClearUnitsPerAccess = kBytesPerAccess / 2;
static constexpr int kOneShotMaxToken = 128;
static constexpr int kBarrierFlagCount = 256;
static constexpr float kFP8E4M3Max = 448.0f;
// E4M3FN's smallest positive subnormal is 2^-9. Clamp dynamic
// scales to min_subnormal / max_finite so zero/tiny rows do not
// produce a zero scale.
static constexpr float kFP8E4M3MinSubnormal = 1.0f / 512.0f;
static constexpr float kDynamicFP8MinScale = kFP8E4M3MinSubnormal / kFP8E4M3Max;
static constexpr float kUE8M0MinScaleInput = 1e-10f;

__device__ __forceinline__ float compute_ue8m0_scale(float group_absmax) {
  float scale = fmaxf(group_absmax / kFP8E4M3Max, kUE8M0MinScaleInput);
  unsigned int scale_bits = __float_as_uint(scale);
  if (scale_bits & 0x7fffff) {
    scale_bits = (scale_bits + 0x800000) & 0x7f800000;
  }
  return __uint_as_float(scale_bits);
}

__device__ __forceinline__ void write_packed_ue8m0_scale(void* scale_out, int token_id,
                                                         int token_num, int hidden_dim,
                                                         int group_size, int tma_aligned_mn,
                                                         int group_idx_in_row, float group_absmax) {
  float scale = compute_ue8m0_scale(group_absmax);
  int groups_per_row = hidden_dim / group_size;
  int k_num_packed = (groups_per_row + 3) / 4;
  int pack_idx = group_idx_in_row / 4;
  int pos = group_idx_in_row % 4;
  int elem_idx = pack_idx * tma_aligned_mn + token_id;

  unsigned int bits = __float_as_uint(scale);
  reinterpret_cast<uint8_t*>(scale_out)[elem_idx * 4 + pos] =
      static_cast<uint8_t>((bits >> 23u) & 0xffu);

  if (group_idx_in_row == groups_per_row - 1) {
    for (int p = pos + 1; p < 4; p++) {
      reinterpret_cast<uint8_t*>(scale_out)[elem_idx * 4 + p] = 0;
    }
  }

  // The final packed column only allocates token_num rows. Earlier columns
  // include the TMA-aligned token padding and must be initialized explicitly.
  if (token_id == token_num - 1 && group_idx_in_row == 0) {
    for (int pad_t = token_num; pad_t < tma_aligned_mn; pad_t++) {
      for (int pk = 0; pk < k_num_packed - 1; pk++) {
        reinterpret_cast<uint32_t*>(scale_out)[pk * tma_aligned_mn + pad_t] = 0;
      }
    }
  }
}
// MXFP8: 32 consecutive elements share one UE8M0 scale.
static constexpr int kMXFP8SFVecSize = 32;

}  // namespace details

namespace maths {
// // ============================== Cast ==============================
template <typename T_OUT, typename T_IN>
__device__ inline T_OUT cuda_cast(T_IN val) {
  return val;
}

template <>
__device__ inline float2 cuda_cast<float2, int2>(int2 val) {
  return make_float2(val.x, val.y);
}

template <>
__device__ inline float2 cuda_cast<float2, float>(float val) {
  return make_float2(val, val);
}

template <>
__device__ inline float2 cuda_cast<float2, half2>(half2 val) {
  return __half22float2(val);
}

template <>
__device__ inline half2 cuda_cast<half2, float2>(float2 val) {
  return __float22half2_rn(val);
}

template <>
__device__ inline half2 cuda_cast<half2, float>(float val) {
  return __float2half2_rn(val);
}

template <>
__device__ inline half2 cuda_cast<half2, half>(half val) {
  return __half2half2(val);
}

template <>
__device__ inline int8_t cuda_cast<int8_t, half>(half val) {
  union {
    int8_t int8[2];
    int16_t int16;
  };

  union {
    half fp16;
    int16_t int16_in;
  };

  fp16 = val;
  asm volatile("cvt.rni.sat.s8.f16 %0, %1;" : "=h"(int16) : "h"(int16_in));
  return int8[0];
}

template <>
__device__ inline int16_t cuda_cast<int16_t, half2>(half2 val) {
  union {
    int8_t int8[2];
    int16_t int16;
  };

  int8[0] = cuda_cast<int8_t>(val.x);
  int8[1] = cuda_cast<int8_t>(val.y);
  return int16;
}

template <>
__device__ inline int8_t cuda_cast<int8_t, float>(float val) {
  union {
    int8_t int8[2];
    int16_t int16;
  };

  asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=h"(int16) : "f"(val));
  return int8[0];
}

template <>
__device__ inline int16_t cuda_cast<int16_t, float2>(float2 val) {
  union {
    int8_t int8[2];
    int16_t int16;
  };

  int8[0] = cuda_cast<int8_t>(val.x);
  int8[1] = cuda_cast<int8_t>(val.y);
  return int16;
}

template <>
__device__ inline half2 cuda_cast<half2, int16_t>(int16_t val) {
  union {
    int8_t int8[2];
    int16_t int16;
  };

  int16 = val;
  return make_half2(int8[0], int8[1]);
}

template <>
__device__ inline float2 cuda_cast<float2, int16_t>(int16_t val) {
  union {
    int8_t int8[2];
    int16_t int16;
  };

  int16 = val;
  return make_float2(int8[0], int8[1]);
}

template <>
__device__ inline __nv_bfloat16 cuda_cast(int32_t val) {
  return static_cast<float>(val);
}

template <>
__device__ inline __nv_bfloat16 cuda_cast(int8_t val) {
  return static_cast<float>(val);
}

template <>
__device__ inline int8_t cuda_cast(__nv_bfloat16 val) {
  return static_cast<float>(val);
}

template <>
__device__ inline float cuda_cast<float, __nv_bfloat16>(__nv_bfloat16 val) {
  return __bfloat162float(val);
}

inline __device__ float2 bf1622float2(const __nv_bfloat162 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  float2 f_val;
  f_val.x = __low2float(val);
  f_val.y = __high2float(val);
  return f_val;
#else
  return __bfloat1622float2(val);
#endif
}

template <>
__device__ inline float2 cuda_cast<float2, __nv_bfloat162>(__nv_bfloat162 val) {
  return bf1622float2(val);
}

template <>
__device__ inline half cuda_cast<half, __nv_bfloat16>(__nv_bfloat16 val) {
  return __float2half(__bfloat162float(val));
}

inline __device__ int16_t bf1622int16(__nv_bfloat162 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  float2 f_val;
  f_val.x = max(min(__low2float(val), 127.f), -128.f);
  f_val.y = max(min(__high2float(val), 127.f), -128.f);

  union {
    int8_t int8[2];
    int16_t int16;
  };

  int8[0] = static_cast<int8_t>(static_cast<short>(f_val.x));
  int8[1] = static_cast<int8_t>(static_cast<short>(f_val.y));
  return int16;
#else
  val = __hmin2(val, make_bfloat162(127., 127.));
  val = __hmax2(val, make_bfloat162(-128., -128.));

  union {
    int8_t int8[2];
    int16_t int16;
  };

  int8[0] = static_cast<int8_t>(static_cast<short>(val.x));
  int8[1] = static_cast<int8_t>(static_cast<short>(val.y));
  return int16;
#endif
}

template <>
__device__ inline int16_t cuda_cast<int16_t, __nv_bfloat162>(__nv_bfloat162 val) {
  return bf1622int16(val);
}

template <>
__device__ inline __nv_bfloat16 cuda_cast<__nv_bfloat16, float>(float val) {
  return __float2bfloat16(val);
}

template <>
__device__ inline __nv_bfloat16 cuda_cast<__nv_bfloat16, half>(half val) {
  return __float2bfloat16(__half2float(val));
}

inline __device__ __nv_bfloat162 bf162bf162(const __nv_bfloat16 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __nv_bfloat162 val2;
  val2.x = val;
  val2.y = val;
  return val2;
#else
  return __bfloat162bfloat162(val);
#endif
}

template <>
__device__ inline __nv_bfloat162 cuda_cast<__nv_bfloat162, __nv_bfloat16>(__nv_bfloat16 val) {
  return bf162bf162(val);
}

template <>
__device__ inline __nv_bfloat162 cuda_cast<__nv_bfloat162, float>(float val) {
  return __float2bfloat162_rn(val);
}

inline __device__ __nv_bfloat162 float22bf162(const float2 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  return __floats2bfloat162_rn(val.x, val.y);
#else
  return __float22bfloat162_rn(val);
#endif
}

template <>
__device__ inline __nv_bfloat162 cuda_cast<__nv_bfloat162, float2>(float2 val) {
  return float22bf162(val);
}

template <>
__device__ inline __nv_bfloat162 cuda_cast<__nv_bfloat162, int16_t>(int16_t val) {
  union {
    int8_t int8[2];
    int16_t int16;
  };

  int16 = val;
  __nv_bfloat162 res;
  res.x = cuda_cast<__nv_bfloat16>(int8[0]);
  res.y = cuda_cast<__nv_bfloat16>(int8[1]);
  return res;
}

template <>
__device__ inline __nv_bfloat162 cuda_cast<__nv_bfloat162, half2>(half2 val) {
  return float22bf162(__half22float2(val));
}

// // ============================== Abs ==============================
template <typename T>
__device__ inline T cuda_abs(T val) {
  assert(false);
  return {};
}

template <>
__device__ inline float cuda_abs(float val) {
  return fabs(val);
}

template <>
__device__ inline float2 cuda_abs(float2 val) {
  return make_float2(fabs(val.x), fabs(val.y));
}

template <>
__device__ inline half cuda_abs(half val) {
  return __habs(val);
}

template <>
__device__ inline half2 cuda_abs(half2 val) {
  return __habs2(val);
}

#if __CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__)
template <>
__device__ inline __nv_bfloat16 cuda_abs(__nv_bfloat16 val) {
  return __habs(val);
}

template <>
__device__ inline __nv_bfloat162 cuda_abs(__nv_bfloat162 val) {
  return __habs2(val);
}
#endif

// // ============================== Max ==============================
template <typename To, typename Ti>
__device__ inline To cuda_max(Ti val) {
  return cuda_cast<To>(val);
};

template <>
__device__ inline float cuda_max(float2 val) {
  return fmaxf(val.x, val.y);
}

template <>
__device__ inline half cuda_max(half2 val) {
  return __hmax(val.x, val.y);
}

template <>
__device__ inline __nv_bfloat16 cuda_max(__nv_bfloat162 val) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
  return __hmax(val.x, val.y);
#else
  assert(0);
  asm volatile("brkpt;\n" ::);
  return __nv_bfloat16(0);
#endif
}

// Binary maximum: compute the max of two values.
template <typename T>
__device__ inline T cuda_max(T val1, T val2) {
  return (val1 > val2) ? val1 : val2;
}

template <>
__device__ inline float2 cuda_max(float2 val1, float2 val2) {
  float2 out;
  out.x = fmaxf(val1.x, val2.x);
  out.y = fmaxf(val1.y, val2.y);
  return out;
}

template <>
__device__ inline half2 cuda_max(half2 val1, half2 val2) {
  return __hmax2(val1, val2);
}

template <>
__device__ inline __nv_bfloat162 cuda_max(__nv_bfloat162 val1, __nv_bfloat162 val2) {
  return __hmax2(val1, val2);
}

// // ============================== Reciprocal ==============================
// Fast reciprocal.
inline __device__ float reciprocal_approximate_ftz(float a) {
  float b;
  asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
  return b;
}
}  // namespace maths

namespace utils {

static constexpr int kWarpSize = 32;
static constexpr unsigned int kFullWarpMask = 0xffffffffU;

template <typename T, int NUM>
__inline__ __device__ T warpReduceSumV2(T* val) {
#pragma unroll
  for (int i = 0; i < NUM; i++) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
      val[i] += __shfl_xor_sync(kFullWarpMask, val[i], mask, kWarpSize);
  }
  return (T)(0.0f);
}

template <typename T, int NUM>
__inline__ __device__ T warpReduceSumPartialV2(T* val, int active_lanes) {
  int lane = threadIdx.x & (kWarpSize - 1);
  unsigned int active_mask = active_lanes == kWarpSize ? kFullWarpMask : (1U << active_lanes) - 1;
#pragma unroll
  for (int i = 0; i < NUM; i++) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      T other = __shfl_xor_sync(active_mask, val[i], mask, kWarpSize);
      if ((lane ^ mask) < active_lanes) {
        val[i] += other;
      }
    }
  }
  return (T)(0.0f);
}

template <typename T, int NUM>
__inline__ __device__ T blockReduceSumV2(T* val) {
  static __shared__ T shared[NUM][33];
  int lane = threadIdx.x & 0x1f;
  int wid = threadIdx.x >> 5;
  int warp_count = ceil_div(blockDim.x, kWarpSize);
  int tail_lanes = blockDim.x & (kWarpSize - 1);
  bool is_partial_warp = tail_lanes != 0 && wid == warp_count - 1;

  if (is_partial_warp) {
    warpReduceSumPartialV2<T, NUM>(val, tail_lanes);
  } else {
    warpReduceSumV2<T, NUM>(val);
  }

  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < NUM; i++) {
      shared[i][wid] = val[i];
    }
  }

  __syncthreads();

  bool is_mask = threadIdx.x < warp_count;
#pragma unroll
  for (int i = 0; i < NUM; i++) {
    val[i] = is_mask ? shared[i][lane] : (T)(0.0f);
  }
  if (is_partial_warp) {
    warpReduceSumPartialV2<T, NUM>(val, tail_lanes);
  } else {
    warpReduceSumV2<T, NUM>(val);
  }
  return (T)0.0f;
}

template <typename T, int NUM>
__inline__ __device__ T warpReduceMaxV2(T* val) {
#pragma unroll
  for (int i = 0; i < NUM; i++) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      val[i] = fmaxf(val[i], __shfl_xor_sync(kFullWarpMask, val[i], mask, kWarpSize));
    }
  }
  return (T)(0.0f);
}

template <typename T, int NUM>
__inline__ __device__ T warpReduceMaxPartialV2(T* val, int active_lanes) {
  int lane = threadIdx.x & (kWarpSize - 1);
  unsigned int active_mask = active_lanes == kWarpSize ? kFullWarpMask : (1U << active_lanes) - 1;
#pragma unroll
  for (int i = 0; i < NUM; i++) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      T other = __shfl_xor_sync(active_mask, val[i], mask, kWarpSize);
      if ((lane ^ mask) < active_lanes) {
        val[i] = fmaxf(val[i], other);
      }
    }
  }
  return (T)(0.0f);
}

template <typename T, int NUM>
__inline__ __device__ T blockReduceMaxV2(T* val) {
  static __shared__ T shared[NUM][33];
  int lane = threadIdx.x & 0x1f;
  int wid = threadIdx.x >> 5;
  int warp_count = ceil_div(blockDim.x, kWarpSize);
  int tail_lanes = blockDim.x & (kWarpSize - 1);
  bool is_partial_warp = tail_lanes != 0 && wid == warp_count - 1;

  if (is_partial_warp) {
    warpReduceMaxPartialV2<T, NUM>(val, tail_lanes);
  } else {
    warpReduceMaxV2<T, NUM>(val);
  }

  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < NUM; i++) {
      shared[i][wid] = val[i];
    }
  }

  __syncthreads();

  bool is_mask = threadIdx.x < warp_count;
#pragma unroll
  for (int i = 0; i < NUM; i++) {
    val[i] = is_mask ? shared[i][lane]
                     : maths::cuda_cast<T>(-cuda::std::numeric_limits<float>::infinity());
  }
  if (is_partial_warp) {
    warpReduceMaxPartialV2<T, NUM>(val, tail_lanes);
  } else {
    warpReduceMaxV2<T, NUM>(val);
  }
  return (T)0.0f;
}

inline int getSMVersion() {
  int device{-1};
  FLASHINFER_CUDA_CALL(cudaGetDevice(&device));
  int sm_major = 0;
  int sm_minor = 0;
  FLASHINFER_CUDA_CALL(
      cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device));
  FLASHINFER_CUDA_CALL(
      cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, device));
  return sm_major * 10 + sm_minor;
}

inline int getSMRegisters() {
  int device{-1};
  FLASHINFER_CUDA_CALL(cudaGetDevice(&device));
  int regs_per_block;
  FLASHINFER_CUDA_CALL(
      cudaDeviceGetAttribute(&regs_per_block, cudaDevAttrMaxRegistersPerBlock, device));
  return regs_per_block;
}

inline __device__ int64_t get_sf_out_offset_128x4(cuda::std::optional<int> batchIdx, int mIdx,
                                                  int kIdx, cuda::std::optional<int> numRows,
                                                  int numCols) {
  // SF layout [numMTiles, numKTiles, 32 (mTile), 4 (mTile), 4(kTile)]
  // --> index [mTileIdx, kTileIdx, outerMIdx, innerMIdx, innerKIdx]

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

  // SF vector size 16. We round the "numCols" up to a multiple of 64.
  int factor = details::CVT_FP4_SF_VEC_SIZE * 4;
  int32_t numKTiles = (numCols + factor - 1) / factor;
  int32_t mTileIdx = mIdx / (32 * 4);
  int64_t mTileStride = numKTiles * kTileStride;

  // Each SF block has 128 rows so pad rows to the multiple of 128.
  int32_t numMTiles = (numRows.value_or(0) + 128 - 1) / 128;
  int64_t bTileStride = numMTiles * mTileStride;

  // Compute the global offset.
  int64_t SFOffset = batchIdx.value_or(0) * bTileStride + mTileIdx * mTileStride +
                     kTileIdx * kTileStride + outerMIdx * outerMStride + innerMIdx * innerMStride +
                     innerKIdx * innerKStride;

  return SFOffset;
}

template <class SFType, int CVT_FP4_NUM_THREADS_PER_SF>
__device__ uint8_t* cvt_quant_to_fp4_get_sf_out_offset(cuda::std::optional<int> batchIdx,
                                                       int rowIdx, int colIdx,
                                                       cuda::std::optional<int> numRows,
                                                       int numCols, SFType* SFout,
                                                       QuantizationSFLayout layout) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  static_assert(CVT_FP4_NUM_THREADS_PER_SF == 1 || CVT_FP4_NUM_THREADS_PER_SF == 2);

  // One pair of threads write one SF to global memory.
  // TODO: stage through smem for packed STG.32
  // is it better than STG.8 from 4 threads ?
  if (threadIdx.x % CVT_FP4_NUM_THREADS_PER_SF == 0) {
    if (layout == QuantizationSFLayout::SWIZZLED_128x4) {
      // SF vector index (16 elements share one SF in the K dimension).
      // numRows and numCols are unpadded.
      int32_t kIdx = colIdx / CVT_FP4_NUM_THREADS_PER_SF;
      int32_t mIdx = rowIdx;

      auto SFOffset = get_sf_out_offset_128x4(batchIdx, mIdx, kIdx, numRows, numCols);
      return reinterpret_cast<uint8_t*>(SFout) + SFOffset;
    } else if (layout == QuantizationSFLayout::LINEAR) {
      // Linear row-major layout, no padding required.
      int32_t KTileIdx = colIdx / CVT_FP4_NUM_THREADS_PER_SF;

      int32_t numKTiles = numCols / details::CVT_FP4_SF_VEC_SIZE;
      int64_t mTileStride = numKTiles;

      int64_t BTileStride = numRows.value_or(0) * mTileStride;

      int64_t SFOffset = batchIdx.value_or(0) * BTileStride + rowIdx * mTileStride + KTileIdx;
      return reinterpret_cast<uint8_t*>(SFout) + SFOffset;
    } else {
      return nullptr;
    }
  }
#endif
  return nullptr;
}

__forceinline__ __device__ uint32_t pack_bytes(uint8_t c0, uint8_t c1, uint8_t c2, uint8_t c3) {
  uint32_t val0 = c0;
  uint32_t val1 = c1;
  uint32_t val2 = c2;
  uint32_t val3 = c3;

  return (val3 << 24) | (val2 << 16) | (val1 << 8) | val0;
}

// Convert single float2 pair to e2m1 (2 float32 -> 2 e2m1, returns uint8_t)
// Optimization: allows pipelined processing to reduce register usage
// Note: "=r" constraint always allocates 32-bit register regardless of variable type
inline __device__ uint8_t fp32_pair_to_e2m1(float2 pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint32_t val32;
  asm volatile(
      "{\n"
      ".reg .b8 byte0;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
      "mov.b32 %0, {byte0, 0, 0, 0};\n"
      "}"
      : "=r"(val32)
      : "f"(pair.x), "f"(pair.y));
  return static_cast<uint8_t>(val32 & 0xFF);  // Extract low 8 bits
#else
  return 0;
#endif
}

#if CUDA_VERSION >= 12080
// Convert 8 float32 values into 8 e2m1 values (represented as one uint32_t).
// NOTE: bypass sm_100 requirement by __nv_cvt_float2_to_fp4x2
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
#else
  uint32_t val;
  __nv_fp4x2_storage_t vals[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    vals[i] = __nv_cvt_float2_to_fp4x2(*(((float2*)array) + i), __NV_E2M1, cudaRoundNearest);
  }
  val = pack_bytes(vals[0], vals[1], vals[2], vals[3]);
  return val;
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
#else
  uint32_t val;
  __nv_fp4x2_storage_t vals[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    vals[i] = __nv_cvt_float2_to_fp4x2(array[i], __NV_E2M1, cudaRoundNearest);
  }
  val = pack_bytes(vals[0], vals[1], vals[2], vals[3]);
  return val;
#endif
}

// Quantizes the provided PackedVec into the uint32_t output
template <typename T, uint32_t VEC_SIZE, bool UE8M0_SF = false>
__device__ uint32_t cvt_warp_fp16_to_fp4(vec_t<T, VEC_SIZE>& vec, float SFScaleVal,
                                         uint8_t* SFout) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  // Pre-compute constant: reciprocal of 6.0 (maximum value of e2m1)
  static constexpr float RECIPROCAL_6 = 1.0f / 6.0f;

  // Get absolute maximum values among the local 8 values.
  auto localMax = maths::cuda_abs(get_vec2_element(vec, 0));

#pragma unroll
  for (int i = 1; i < details::CVT_FP4_ELTS_PER_THREAD / 2; i++) {
    localMax = maths::cuda_max(localMax, maths::cuda_abs(get_vec2_element(vec, i)));
  }

  // Get the absolute maximum among all 16 values (two threads).
  localMax = maths::cuda_max(__shfl_xor_sync(uint32_t(-1), localMax, 1), localMax);
  // Get the final absolute maximum values.
  // Optimization: compute vecMax and reuse localMax space (localMax no longer needed)
  float vecMax = float(maths::cuda_max(localMax.x, localMax.y));

  // Get the SF (max value of the vector / max value of e2m1).
  // maximum value of e2m1 = 6.0.
  // Optimization: compute quantized SF directly, avoid storing intermediate SFValue
  uint8_t fp8SFVal;
  float quantized_sf;
  if constexpr (UE8M0_SF) {
#if (__CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10 >= 12080)
    __nv_fp8_e8m0 tmp;
    float sf_value = SFScaleVal * (vecMax * RECIPROCAL_6);
    tmp.__x = __nv_cvt_float_to_e8m0(sf_value, __NV_SATFINITE, cudaRoundPosInf);
    quantized_sf = static_cast<float>(tmp);
    fp8SFVal = tmp.__x;
#else
#error "FP8 E8M0 support requires CUDA 12.8 or newer."
#endif
  } else {
    // Here SFValue is always positive, so E4M3 is the same as UE4M3.
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFScaleVal * (vecMax * RECIPROCAL_6));
    fp8SFVal = tmp.__x;
    quantized_sf = static_cast<float>(tmp);
  }
  // Get the output scale directly (optimization: avoid storing intermediate SFValue)
  // Recipe: final_scale = reciprocal(fp32(fp8(SFValue * SFScaleVal))) * reciprocal(SFScaleVal))
  // Optimization: mathematically equivalent to SFScaleVal / quantized_sf, but more efficient
  // (reduces 1 reciprocal call and 1 multiply operation)
  float outputScale = quantized_sf != 0 ? SFScaleVal / quantized_sf : 0.0f;

  if (SFout) {
    // Write the SF to global memory (STG.8).
    *SFout = fp8SFVal;
  }

  // Convert the input to float and quantize (pipelined to reduce register usage).
  // Optimization: use single float2 instead of array to reduce register pressure from 32 bytes to 8
  // bytes
  uint32_t e2m1Vec = 0;

#pragma unroll
  for (int i = 0; i < details::CVT_FP4_ELTS_PER_THREAD / 2; i++) {
    // Reuse single float2 register instead of array
    float2 fp2Val;
    if constexpr (std::is_same_v<T, half>) {
      fp2Val = __half22float2(get_vec2_element(vec, i));
    } else {
      fp2Val = __bfloat1622float2(get_vec2_element(vec, i));
    }
    fp2Val.x *= outputScale;
    fp2Val.y *= outputScale;

    // Convert pair immediately and pack into result
    uint8_t e2m1Pair = fp32_pair_to_e2m1(fp2Val);
    e2m1Vec |= (static_cast<uint32_t>(e2m1Pair) << (i * 8));
  }

  // Write the e2m1 values to global memory.
  return e2m1Vec;
#else
  return 0;
#endif
}

#endif

// UE8M0 biased exponent of ceil_pow2(value), saturated to [0, 254]. Bit-exact with
// __nv_cvt_float_to_e8m0(value, __NV_SATFINITE, cudaRoundPosInf) and with FlashInfer's
// CuTe-DSL mxfp8_quantize (float_to_ue8m0_fast).
__device__ __forceinline__ uint32_t float_to_ue8m0_ceil(float value) {
  if (value <= 0.f) {
    return 0u;
  }
  uint32_t bits = __float_as_uint(value);
  uint32_t exp_biased = (bits >> 23) & 0xffu;
  uint32_t mantissa = bits & 0x7fffffu;
  uint32_t bump = mantissa != 0u ? 1u : 0u;
  if (exp_biased == 0u && mantissa <= 0x400000u) {
    bump = 0u;
  }
  uint32_t result = exp_biased + bump;
  return result > 254u ? 254u : result;
}

// Byte offset of MXFP8 scale factor (row, sf_col) in the LINEAR or SWIZZLED_128x4 layout.
__device__ __forceinline__ int64_t mxfp8_sf_offset(int row, int sf_col, int num_sf_cols,
                                                   QuantizationSFLayout layout) {
  if (layout == QuantizationSFLayout::LINEAR) {
    return static_cast<int64_t>(row) * num_sf_cols + sf_col;
  }
  // SWIZZLED_128x4: [numMTiles, numKTiles, 32 (mTile), 4 (mTile), 4 (kTile)]
  int num_k_tiles = (num_sf_cols + 3) / 4;
  return static_cast<int64_t>(row / 128) * num_k_tiles * 512 +
         static_cast<int64_t>(sf_col / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 +
         (sf_col % 4);
}

// MXFP8 quantization (E4M3 data, one UE8M0 scale per 32 elements) of one thread's VEC_SIZE
// consecutive elements vals = x[row, col : col + VEC_SIZE), shared by the allreduce fusion kernels.
//
// The kMXFP8SFVecSize / VEC_SIZE threads holding one 32-element scale group must be consecutive,
// lane-aligned lanes of one warp (col / VEC_SIZE == lane modulo the group size) and must call this
// together; they reduce the group's amax with warp shuffles. Numerics match FlashInfer's
// mxfp8_quantize (backend="cute-dsl") applied to the same bf16/fp16 values:
// scale = ue8m0_ceil(amax * (1 / 448)), q = satfinite_rn(clamp(x * 2^-scale)).
//
// quant_out is [rows, hidden_dim] E4M3. scale_out holds the scales of every row; for the swizzled
// layout the group leader of the last group also zeroes its row's column padding. Padding rows
// [rows, round_up(rows, 128)) are left unwritten: a GEMM row only reads its own scales, so they
// reach only output rows that are never stored.
template <typename T, int VEC_SIZE>
__device__ __forceinline__ void mxfp8_quantize_store(T const* vals, int row, int col,
                                                     int hidden_dim, QuantizationSFLayout layout,
                                                     void* quant_out, void* scale_out) {
  constexpr int kSfVec = details::kMXFP8SFVecSize;
  constexpr int kThreadsPerSf = kSfVec / VEC_SIZE;
  static_assert(kSfVec % VEC_SIZE == 0 && kThreadsPerSf <= 32, "Invalid MXFP8 vector size");
  static_assert(VEC_SIZE % 2 == 0, "MXFP8 packing converts element pairs");

  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < VEC_SIZE; ++i) {
    amax = fmaxf(amax, fabsf(static_cast<float>(vals[i])));
  }
  constexpr unsigned int kGroupLanes =
      kThreadsPerSf >= 32 ? 0xffffffffu : ((1u << kThreadsPerSf) - 1u);
  unsigned int const mask = kGroupLanes << ((threadIdx.x & 31) & ~(kThreadsPerSf - 1));
#pragma unroll
  for (int offset = 1; offset < kThreadsPerSf; offset *= 2) {
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, offset));
  }

  constexpr float kInvE4M3Max = 1.0f / details::kFP8E4M3Max;
  uint32_t sf = float_to_ue8m0_ceil(amax * kInvE4M3Max);
  // 2^(127 - sf): exact inverse of the UE8M0 scale; 0 for sf == 0.
  float inv_scale =
      sf == 0u ? 0.f
               : __uint_as_float(static_cast<uint32_t>(max(254 - static_cast<int>(sf), 0)) << 23);

  using PackedQuantizedType = std::conditional_t<VEC_SIZE == 4, float, float2>;
  static_assert(sizeof(PackedQuantizedType) == VEC_SIZE, "Unsupported MXFP8 vector size");
  PackedQuantizedType ret;
#pragma unroll
  for (int i = 0; i < VEC_SIZE; i += 2) {
    float2 f;
    f.x = static_cast<float>(vals[i]) * inv_scale;
    f.y = static_cast<float>(vals[i + 1]) * inv_scale;
    f.x = fmaxf(fminf(f.x, details::kFP8E4M3Max), -details::kFP8E4M3Max);
    f.y = fmaxf(fminf(f.y, details::kFP8E4M3Max), -details::kFP8E4M3Max);
    reinterpret_cast<__nv_fp8x2_storage_t*>(&ret)[i / 2] =
        __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
  }
  int64_t const elem_offset = static_cast<int64_t>(row) * hidden_dim + col;
  *reinterpret_cast<PackedQuantizedType*>(reinterpret_cast<uint8_t*>(quant_out) + elem_offset) =
      ret;

  if ((col / VEC_SIZE) % kThreadsPerSf != 0) {
    return;
  }
  uint8_t* sf_out = reinterpret_cast<uint8_t*>(scale_out);
  int const num_sf_cols = hidden_dim / kSfVec;
  int const sf_col = col / kSfVec;
  sf_out[mxfp8_sf_offset(row, sf_col, num_sf_cols, layout)] = static_cast<uint8_t>(sf);
  if (layout != QuantizationSFLayout::SWIZZLED_128x4 || sf_col != num_sf_cols - 1) {
    return;
  }
  int const padded_cols = (num_sf_cols + 3) / 4 * 4;
  for (int c = num_sf_cols; c < padded_cols; ++c) {
    sf_out[mxfp8_sf_offset(row, c, num_sf_cols, layout)] = 0;
  }
}

}  // namespace utils

template <typename T, uint32_t VEC_SIZE>
__device__ __forceinline__ vec_t<T, VEC_SIZE> vec_add(const vec_t<T, VEC_SIZE>& a,
                                                      const vec_t<T, VEC_SIZE>& b) {
  vec_t<T, VEC_SIZE> ret;
#pragma unroll
  for (int i = 0; i < VEC_SIZE; ++i) {
    ret[i] = static_cast<float>(a[i]) + static_cast<float>(b[i]);
  }
  return ret;
}

enum class AllReduceFusionPattern : int {
  kAllReduce = 0,
  kARResidualRMSNorm = 1,
  kARResidualRMSNormFP8Quant = 2,
  kARResidualRMSNormFP4Quant = 3,
  // The difference between these two and the standard version is that the NormOut version outputs
  // the result of the norm.
  kARResidualRMSNormOutFP8Quant = 4,
  kARResidualRMSNormOutFP4Quant = 5,
  // Per-token-group FP8 quantization with UE8M0 packed scales
  kARResidualRMSNormPerTokenGroupFP8PackedQuant = 8,
  // Same as above but also outputs the norm result
  kARResidualRMSNormOutPerTokenGroupFP8PackedQuant = 9,
  kARResidualRMSNormDynamicFP8Quant = 10,
  kARResidualRMSNormOutDynamicFP8Quant = 11,
  // 12 is kMoEFinalizeARResidualRMSNormFP8Quant (MNNVL CuTe DSL only, Python side).
  // MXFP8 quantization (E4M3 data, one UE8M0 scale per 32 elements) with the
  // scale factors written in the SWIZZLED_128x4 (or LINEAR) layout.
  kARResidualRMSNormMXFP8Quant = 13,
  // Same as above but also outputs the norm result
  kARResidualRMSNormOutMXFP8Quant = 14,
};

enum class QuantType : int {
  kNone = 0,
  kFP8 = 1,
  kFP4 = 2,
  kPerTokenGroupFP8Packed = 3,  // Per-token-group FP8 with dynamic UE8M0 scales
  kDynamicFP8 = 4,
  kMXFP8 = 5,
};

template <AllReduceFusionPattern Pattern>
struct FusionPatternTraits;

#define DEFINE_FUSION_PATTERN_TRAITS(pattern, hasAllReduceOut, hasResidual, hasResidualOut, \
                                     hasRMSNorm, hasNormOut, quantType)                     \
  template <>                                                                               \
  struct FusionPatternTraits<pattern> {                                                     \
    static constexpr bool kHasAllReduceOut = hasAllReduceOut;                               \
    static constexpr bool kHasResidual = hasResidual;                                       \
    static constexpr bool kHasResidualOut = hasResidualOut;                                 \
    static constexpr bool kHasRMSNorm = hasRMSNorm;                                         \
    static constexpr bool kHasNormOut = hasNormOut;                                         \
    static constexpr QuantType kQuantType = quantType;                                      \
  };

DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kAllReduce, true, false, false, false, false,
                             QuantType::kNone);
DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kARResidualRMSNorm, false, true, true, true,
                             true, QuantType::kNone);
DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kARResidualRMSNormFP8Quant, false, true, true,
                             true, false, QuantType::kFP8);
DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kARResidualRMSNormFP4Quant, false, true, true,
                             true, false, QuantType::kFP4);
DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kARResidualRMSNormOutFP8Quant, false, true,
                             true, true, true, QuantType::kFP8);
DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kARResidualRMSNormOutFP4Quant, false, true,
                             true, true, true, QuantType::kFP4);
DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kARResidualRMSNormPerTokenGroupFP8PackedQuant,
                             false, true, true, true, false, QuantType::kPerTokenGroupFP8Packed);
DEFINE_FUSION_PATTERN_TRAITS(
    AllReduceFusionPattern::kARResidualRMSNormOutPerTokenGroupFP8PackedQuant, false, true, true,
    true, true, QuantType::kPerTokenGroupFP8Packed);
DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kARResidualRMSNormDynamicFP8Quant, false, true,
                             true, true, false, QuantType::kDynamicFP8);
DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kARResidualRMSNormOutDynamicFP8Quant, false,
                             true, true, true, true, QuantType::kDynamicFP8);
DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kARResidualRMSNormMXFP8Quant, false, true,
                             true, true, false, QuantType::kMXFP8);
DEFINE_FUSION_PATTERN_TRAITS(AllReduceFusionPattern::kARResidualRMSNormOutMXFP8Quant, false, true,
                             true, true, true, QuantType::kMXFP8);
#undef DEFINE_FUSION_PATTERN_TRAITS

template <AllReduceFusionPattern Pattern>
constexpr bool HasResidual = FusionPatternTraits<Pattern>::kHasResidual;
template <AllReduceFusionPattern Pattern>
constexpr bool HasRMSNorm = FusionPatternTraits<Pattern>::kHasRMSNorm;
template <AllReduceFusionPattern Pattern>
constexpr bool HasAllReduceOut = FusionPatternTraits<Pattern>::kHasAllReduceOut;
template <AllReduceFusionPattern Pattern>
constexpr bool HasResidualOut = FusionPatternTraits<Pattern>::kHasResidualOut;
template <AllReduceFusionPattern Pattern>
constexpr bool HasNormOut = FusionPatternTraits<Pattern>::kHasNormOut;
template <AllReduceFusionPattern Pattern>
constexpr QuantType GetQuantType = FusionPatternTraits<Pattern>::kQuantType;

template <typename T>
struct AllReduceFusionParams {
  int nranks;
  int rank;
  int size;
  int hidden_dim;
  void** workspace;
  void* allreduce_in;
  void* allreduce_out;
  void* residual_in;
  void* residual_out;
  void* norm_out;
  void* quant_out;
  void* scale_out;
  void* rms_gamma;
  float rms_eps;
  // 0 for standard RMSNorm (out = gamma * x * rsqrt(...)),
  // 1 for Gemma / Qwen3.5 (out = (1 + gamma) * x * rsqrt(...)).
  float weight_bias = 0.f;
  float* scale_factor;
  bool use_oneshot;
  QuantizationSFLayout layout = QuantizationSFLayout::SWIZZLED_128x4;
  cudaStream_t stream;
  AllReduceFusionPattern pattern;
  bool trigger_completion_at_end = true;
  int block_quant_group_size = 0;
  int tma_aligned_mn = 0;
};

template <int NRanks>
struct SyncComm {
  __device__ __forceinline__ SyncComm(void** workspace) {
    counter_ptr = &reinterpret_cast<int*>(workspace[NRanks * 3])[0];
    flag_ptr = &reinterpret_cast<int*>(workspace[NRanks * 3])[1];
    for (int r = 0; r < NRanks; ++r) {
      comm_bufs[r] = workspace[r];
      barrier_flags[r] = workspace[NRanks + r];
    }
    __shared__ int s_flag_value;
#if defined(__CUDA_ARCH__)
    if (threadIdx.x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> flag_ref(*flag_ptr);
      s_flag_value = flag_ref.load(cuda::memory_order_relaxed);
    }
    __syncthreads();
    flag_value = s_flag_value;
    if (threadIdx.x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> counter_ref(*counter_ptr);
      counter_ref.fetch_add(1, cuda::memory_order_release);
    }
#else
    (void)s_flag_value;
    flag_value = 0;
#endif
  }

  __device__ __forceinline__ void update(int new_flag_value) {
#if defined(__CUDA_ARCH__)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> counter_ref(*counter_ptr);
      while (counter_ref.load(cuda::memory_order_acquire) != static_cast<int>(gridDim.x)) {
      }
      cuda::atomic_ref<int, cuda::thread_scope_device> flag_ref(*flag_ptr);
      flag_ref.store(new_flag_value, cuda::memory_order_relaxed);
      counter_ref.store(0, cuda::memory_order_relaxed);
    }
#else
    (void)new_flag_value;
#endif
  }

  int* counter_ptr;
  int* flag_ptr;
  void* comm_bufs[NRanks];
  void* barrier_flags[NRanks];
  int flag_value;
};

template <int NRanks>
struct LamportComm {
  __device__ __forceinline__ LamportComm(void** workspace, int rank) {
    counter_ptr = &reinterpret_cast<int*>(workspace[NRanks * 3])[0];
    flag_ptr = &reinterpret_cast<int*>(workspace[NRanks * 3])[2];
    // Size of the previous Lamport kernel's write to its sub-buffer, in 16-bit units. Every
    // Lamport kernel on this workspace reads and writes it whatever its dtype, including the
    // cake kernels (csrc/cake_trtllm_moe_allreduce_union, csrc/cake_moe_finalize_allreduce_fusion),
    // which count bf16 / fp16 elements, so the unit is fixed at 2 bytes; readers round it up to
    // whole 16-byte stores.
    clear_ptr = &reinterpret_cast<int*>(workspace[NRanks * 3])[4];
    int comm_size = reinterpret_cast<int*>(workspace[NRanks * 3])[3];
    __shared__ int s_meta[2];
#if defined(__CUDA_ARCH__)
    if (threadIdx.x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> flag_ref(*flag_ptr);
      cuda::atomic_ref<int, cuda::thread_scope_device> clear_ref(*clear_ptr);
      s_meta[0] = flag_ref.load(cuda::memory_order_relaxed);
      s_meta[1] = clear_ref.load(cuda::memory_order_relaxed);
    }
    __syncthreads();
    flag_value = s_meta[0];
    clear_size = s_meta[1];
    if (threadIdx.x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> counter_ref(*counter_ptr);
      counter_ref.fetch_add(1, cuda::memory_order_release);
    }
#else
    (void)s_meta;
    flag_value = 0;
    clear_size = 0;
#endif
    int data_offset = flag_value % 3;
    int clear_offset = (flag_value + 2) % 3;
    for (int r = 0; r < NRanks; ++r) {
      data_bufs[r] = reinterpret_cast<uint8_t*>(workspace[2 * NRanks + r]) +
                     static_cast<int64_t>(data_offset) * comm_size;
    }
    clear_buf = reinterpret_cast<uint8_t*>(workspace[2 * NRanks + rank]) +
                static_cast<int64_t>(clear_offset) * comm_size;
  }

  __device__ __forceinline__ void update(int new_clear_size) {
#if defined(__CUDA_ARCH__)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> counter_ref(*counter_ptr);
      while (counter_ref.load(cuda::memory_order_acquire) != static_cast<int>(gridDim.x)) {
      }
      cuda::atomic_ref<int, cuda::thread_scope_device> flag_ref(*flag_ptr);
      cuda::atomic_ref<int, cuda::thread_scope_device> clear_ref(*clear_ptr);
      flag_ref.store((flag_value + 1) % 3, cuda::memory_order_relaxed);
      clear_ref.store(new_clear_size, cuda::memory_order_relaxed);
      counter_ref.store(0, cuda::memory_order_relaxed);
    }
#else
    (void)new_clear_size;
#endif
  }

  int* counter_ptr;
  int* flag_ptr;
  int* clear_ptr;
  uint8_t* data_bufs[NRanks];
  uint8_t* clear_buf;
  int clear_size;
  int flag_value;
};

template <int NRanks>
class Barrier {
 public:
  __device__ __forceinline__ Barrier(int rank, SyncComm<NRanks> const& comm) {
    if (threadIdx.x < NRanks) {
      m_flag_value = comm.flag_value;
      int current_rank = rank;
      int target_rank = threadIdx.x;
      m_target_flag = reinterpret_cast<int*>(comm.barrier_flags[target_rank]) + current_rank;
      m_current_flag = reinterpret_cast<int*>(comm.barrier_flags[current_rank]) +
                       blockIdx.x * NRanks + target_rank;
    }
  }

  __device__ __forceinline__ void sync() {
    __syncthreads();
    if (threadIdx.x < NRanks) {
      m_flag_value = next_flag(m_flag_value);
      // To avoid the ABA problem, we need to synchronize the correct flag value to all
      // barrier_flags, even if the corresponding CTA has not been launched.
      // The slot of this block is written last: the peer only waits on that slot, so its
      // release store must order the stores to the slots of CTAs that are not launched now.
      // Otherwise a later launch with a larger grid can see a slot still holding the flag
      // from two barriers ago, which also differs from prev_flag, and pass early.
      //
      // The other slots can be relaxed. In a later launch, CTA j waits on slot j until it
      // differs from prev_flag. Within a launch, slot j is written only by the peer's CTA j
      // as its own slot, with a release store, so the store that ends the wait always pairs
      // with the acquire load. The relaxed value backfilled into slot j by an earlier launch
      // is ordered before that launch's own-slot release, which this rank acquired, and that
      // launch completes before the later one starts; so the wait cannot observe the older
      // flag from before the backfill.
      for (int flag_idx = blockIdx.x + gridDim.x; flag_idx < details::kBarrierFlagCount;
           flag_idx += gridDim.x) {
        st_flag_relaxed(m_target_flag + flag_idx * NRanks, m_flag_value);
      }
      st_flag(m_target_flag + blockIdx.x * NRanks, m_flag_value);
      while (ld_flag(m_current_flag) == prev_flag(m_flag_value)) {
      }
    }
    __syncthreads();
  }

 protected:
  __device__ __forceinline__ void st_flag(int* addr, int flag) {
    asm volatile("st.global.release.sys.b32 [%1], %0;" ::"r"(flag), "l"(addr));
  }

  __device__ __forceinline__ void st_flag_relaxed(int* addr, int flag) {
    asm volatile("st.global.relaxed.sys.b32 [%1], %0;" ::"r"(flag), "l"(addr));
  }

  __device__ __forceinline__ int ld_flag(int* addr) {
    int flag;
    asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(flag) : "l"(addr));
    return flag;
  }

  __device__ __forceinline__ int next_flag(int flag) { return flag == 2 ? 0 : flag + 1; }

  __device__ __forceinline__ int prev_flag(int flag) { return flag == 0 ? 2 : flag - 1; }

 public:
  int m_flag_value;

 private:
  int* m_target_flag;
  int* m_current_flag;
};

template <AllReduceFusionPattern Pattern, typename T>
class FusedOp {
  static constexpr int VEC_SIZE = details::kBytesPerAccess / sizeof(T);

 public:
  __device__ __forceinline__ FusedOp(AllReduceFusionParams<T> const& params, int access_id,
                                     int access_id_in_token)
      : m_params(params), m_access_id(access_id), m_access_id_in_token(access_id_in_token) {
    if constexpr (HasRMSNorm<Pattern>) {
      m_gamma_val.load(reinterpret_cast<T*>(params.rms_gamma) + m_access_id_in_token * VEC_SIZE);
    }
    if constexpr (HasResidual<Pattern>) {
      m_residual_val.load(reinterpret_cast<T*>(params.residual_in) + m_access_id * VEC_SIZE);
    }
    if constexpr (GetQuantType<Pattern> == QuantType::kFP8) {
      m_scale_factor = 1.f / *(params.scale_factor);
    } else if constexpr (GetQuantType<Pattern> == QuantType::kFP4) {
      m_scale_factor = *(params.scale_factor);
    } else if constexpr (GetQuantType<Pattern> == QuantType::kDynamicFP8) {
      m_scale_factor = 0.f;
    }
  }

  // template <typename T>
  __device__ __forceinline__ void update(int access_id) {
    if (m_access_id != access_id) {
      m_access_id = access_id;
      if constexpr (HasResidual<Pattern>) {
        m_residual_val.load(reinterpret_cast<T*>(m_params.residual_in) + m_access_id * VEC_SIZE);
      }
    }
  }

  // template <typename T, uint32_t VEC_SIZE>
  __device__ __forceinline__ void operator()(vec_t<T, VEC_SIZE> val, int token_id) {
    if constexpr (HasAllReduceOut<Pattern>) {
      val.store(reinterpret_cast<T*>(m_params.allreduce_out) + m_access_id * VEC_SIZE);
    }
    if constexpr (HasResidual<Pattern>) {
      val = vec_add<T, VEC_SIZE>(val, m_residual_val);
      if constexpr (HasResidualOut<Pattern>) {
        val.store(reinterpret_cast<T*>(m_params.residual_out) + m_access_id * VEC_SIZE);
      }
    }
    if constexpr (HasRMSNorm<Pattern>) {
      val = rms_norm(val, m_gamma_val);
      if constexpr (HasNormOut<Pattern>) {
        val.store(reinterpret_cast<T*>(m_params.norm_out) + m_access_id * VEC_SIZE);
      }
    }

#if CUDA_VERSION >= 12080
    if constexpr (GetQuantType<Pattern> == QuantType::kFP4) {
      // NOTE(Yingyi): might update later
      auto sf_out = utils::cvt_quant_to_fp4_get_sf_out_offset<uint32_t, 2>(
          cuda::std::nullopt /* batchIdx */, token_id, m_access_id_in_token,
          cuda::std::nullopt /* numRows */, m_params.hidden_dim,
          reinterpret_cast<uint32_t*>(m_params.scale_out), m_params.layout);
      reinterpret_cast<uint32_t*>(m_params.quant_out)[m_access_id] =
          utils::cvt_warp_fp16_to_fp4<T, VEC_SIZE>(val, m_scale_factor, sf_out);
    } else
#endif
        if constexpr (GetQuantType<Pattern> == QuantType::kFP8) {
      using PackedQuantizedType = std::conditional_t<std::is_same_v<T, float>, float, float2>;
      PackedQuantizedType ret;
#pragma unroll
      for (int i = 0; i < VEC_SIZE; ++i) {
        reinterpret_cast<__nv_fp8_e4m3*>(&ret)[i] = static_cast<__nv_fp8_e4m3>(
            static_cast<float>(reinterpret_cast<T*>(&val)[i]) * m_scale_factor);
      }
      reinterpret_cast<PackedQuantizedType*>(m_params.quant_out)[m_access_id] = ret;
    } else if constexpr (GetQuantType<Pattern> == QuantType::kPerTokenGroupFP8Packed) {
      // Per-token-group FP8 quantization with UE8M0 packed scales.
      int group_size = m_params.block_quant_group_size;
      int groups_in_block = blockDim.x * VEC_SIZE / group_size;
      int block_elem_start = threadIdx.x * VEC_SIZE;

      // --- Group absmax reduction ---
      // use warp-shuffle reduce when group fits cleanly in a warp
      // (group_size divisible by VEC_SIZE, group_size_in_vecs is power of 2 and <= 32).
      // otherwise use shared-memory atomicMax
      int group_size_in_vecs = group_size / VEC_SIZE;
      bool use_warp_shuffle = (group_size % VEC_SIZE == 0) && (group_size_in_vecs <= 32) &&
                              (group_size_in_vecs & (group_size_in_vecs - 1)) == 0;

      // per-element group absmax
      float elem_group_absmax[VEC_SIZE];
      extern __shared__ unsigned int smem_group_absmax[];

      if (use_warp_shuffle) {
        float local_absmax = 0.0f;
#pragma unroll
        for (int i = 0; i < VEC_SIZE; ++i) {
          float v = fabsf(static_cast<float>(reinterpret_cast<T*>(&val)[i]));
          local_absmax = fmaxf(local_absmax, v);
        }
        // Butterfly all-reduce within the quantization group using warp shuffles.
        for (int offset = group_size_in_vecs / 2; offset > 0; offset /= 2) {
          local_absmax = fmaxf(local_absmax, __shfl_xor_sync(0xffffffff, local_absmax, offset));
        }
#pragma unroll
        for (int i = 0; i < VEC_SIZE; ++i) {
          elem_group_absmax[i] = local_absmax;
        }
      } else {
        // use shared-memory atomicMax for group max reduction
        for (int g = threadIdx.x; g < groups_in_block; g += blockDim.x) {
          smem_group_absmax[g] = 0;
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < VEC_SIZE; ++i) {
          int local_group = (block_elem_start + i) / group_size;
          float absval = fabsf(static_cast<float>(reinterpret_cast<T*>(&val)[i]));
          atomicMax(&smem_group_absmax[local_group], __float_as_uint(absval));
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < VEC_SIZE; ++i) {
          int local_group = (block_elem_start + i) / group_size;
          elem_group_absmax[i] = __uint_as_float(smem_group_absmax[local_group]);
        }
      }

      using PackedQuantizedType = std::conditional_t<std::is_same_v<T, float>, float, float2>;
      PackedQuantizedType ret;
#pragma unroll
      for (int i = 0; i < VEC_SIZE; ++i) {
        float y_s = details::compute_ue8m0_scale(elem_group_absmax[i]);
        float q = static_cast<float>(reinterpret_cast<T*>(&val)[i]) / y_s;
        q = fminf(fmaxf(q, -details::kFP8E4M3Max), details::kFP8E4M3Max);
        reinterpret_cast<__nv_fp8_e4m3*>(&ret)[i] = static_cast<__nv_fp8_e4m3>(q);
      }
      reinterpret_cast<PackedQuantizedType*>(m_params.quant_out)[m_access_id] = ret;

      // write packed UE8M0 scales
      // For warp-shuffle path: one thread per group (first thread in each group).
      // For smem path: one thread per group in the block (threadIdx.x < groups_in_block).
      int block_first_elem = (m_access_id_in_token - threadIdx.x) * VEC_SIZE;
      int token_num = m_params.size / m_params.hidden_dim;

      if (use_warp_shuffle) {
        int lane_in_group = m_access_id_in_token % group_size_in_vecs;
        if (lane_in_group == 0) {
          int group_idx_in_row = m_access_id_in_token / group_size_in_vecs;
          details::write_packed_ue8m0_scale(
              m_params.scale_out, token_id, token_num, m_params.hidden_dim, group_size,
              m_params.tma_aligned_mn, group_idx_in_row, elem_group_absmax[0]);
        }
      } else {
        // Loop: groups_in_block may exceed blockDim.x when group_size < VEC_SIZE
        for (int local_group = threadIdx.x; local_group < groups_in_block;
             local_group += blockDim.x) {
          float group_absmax = __uint_as_float(smem_group_absmax[local_group]);
          int group_idx_in_row = block_first_elem / group_size + local_group;
          details::write_packed_ue8m0_scale(
              m_params.scale_out, token_id, token_num, m_params.hidden_dim, group_size,
              m_params.tma_aligned_mn, group_idx_in_row, group_absmax);
        }
      }
    } else if constexpr (GetQuantType<Pattern> == QuantType::kMXFP8) {
      mxfp8_quant(val, token_id);
    } else if constexpr (GetQuantType<Pattern> == QuantType::kDynamicFP8) {
      float token_scale = dynamic_token_fp8_scale(val, token_id);
      using PackedQuantizedType = std::conditional_t<std::is_same_v<T, float>, float, float2>;
      PackedQuantizedType ret;
#pragma unroll
      for (int i = 0; i < VEC_SIZE; ++i) {
        float q = static_cast<float>(reinterpret_cast<T*>(&val)[i]) / token_scale;
        q = fminf(fmaxf(q, -details::kFP8E4M3Max), details::kFP8E4M3Max);
        reinterpret_cast<__nv_fp8_e4m3*>(&ret)[i] = static_cast<__nv_fp8_e4m3>(q);
      }
      reinterpret_cast<PackedQuantizedType*>(m_params.quant_out)[m_access_id] = ret;
    } else {
      static_assert(GetQuantType<Pattern> == QuantType::kNone, "Invalid quant type");
    }
  }

 protected:
  __device__ __forceinline__ void mxfp8_quant(vec_t<T, VEC_SIZE> const& val, int token_id) {
    utils::mxfp8_quantize_store<T, VEC_SIZE>(
        reinterpret_cast<T const*>(&val), token_id, m_access_id_in_token * VEC_SIZE,
        m_params.hidden_dim, m_params.layout, m_params.quant_out, m_params.scale_out);
  }

  __device__ __forceinline__ vec_t<T, VEC_SIZE> rms_norm(vec_t<T, VEC_SIZE> const& residual,
                                                         vec_t<T, VEC_SIZE> const& gamma) {
    __shared__ float s_val;
    vec_t<T, VEC_SIZE> norm_out;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      float v = static_cast<float>(reinterpret_cast<T const*>(&residual)[i]);
      acc += v * v;
    }
    utils::blockReduceSumV2<float, 1>(&acc);
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    if (cluster.num_blocks() > 1) {
      if (threadIdx.x == 0) {
        s_val = acc;
        acc = 0.f;
      }
      cluster.sync();
      if (threadIdx.x == 0) {
        for (int i = 0; i < cluster.num_blocks(); ++i) {
          acc += *cluster.map_shared_rank(&s_val, i);
        }
      }
      cluster.sync();
    }
#endif
    if (threadIdx.x == 0) {
      s_val = rsqrtf(acc / m_params.hidden_dim + m_params.rms_eps);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      reinterpret_cast<T*>(&norm_out)[i] = static_cast<T>(
          static_cast<float>(reinterpret_cast<T const*>(&residual)[i]) * s_val *
          (m_params.weight_bias + static_cast<float>(reinterpret_cast<T const*>(&gamma)[i])));
    }
    return norm_out;
  }

  __device__ __forceinline__ float dynamic_token_fp8_scale(vec_t<T, VEC_SIZE> const& val,
                                                           int token_id) {
    __shared__ float s_val;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      float v = static_cast<float>(reinterpret_cast<T const*>(&val)[i]);
      acc = fmaxf(acc, fabsf(v));
    }
    utils::blockReduceMaxV2<float, 1>(&acc);
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    if (cluster.num_blocks() > 1) {
      if (threadIdx.x == 0) {
        s_val = acc;
        acc = 0.f;
      }
      cluster.sync();
      if (threadIdx.x == 0) {
        for (int i = 0; i < cluster.num_blocks(); ++i) {
          acc = fmaxf(acc, *cluster.map_shared_rank(&s_val, i));
        }
      }
      cluster.sync();
    }
#endif
    if (threadIdx.x == 0) {
      s_val = fmaxf(acc / details::kFP8E4M3Max, details::kDynamicFP8MinScale);
      reinterpret_cast<float*>(m_params.scale_out)[token_id] = s_val;
    }
    __syncthreads();
    return s_val;
  }

 private:
  AllReduceFusionParams<T> const& m_params;
  int m_access_id;
  int m_access_id_in_token;
  float m_scale_factor;
  vec_t<T, VEC_SIZE> m_residual_val;
  vec_t<T, VEC_SIZE> m_gamma_val;
};

template <typename T>
struct neg_zero {
  static constexpr T value = -T(0);
};

template <>
struct neg_zero<half> {
  static constexpr unsigned short neg_zero_bits = 0x8000U;
  static constexpr __half value = __half_raw{neg_zero_bits};
};

template <>
struct neg_zero<nv_bfloat16> {
  static constexpr unsigned short neg_zero_bits = 0x8000U;
  static constexpr __nv_bfloat16 value = __nv_bfloat16_raw{neg_zero_bits};
};

template <>
struct neg_zero<float> {
  static constexpr unsigned int neg_zero_bits = 0x80000000U;
  static constexpr float value = -0.0f;
};

template <typename T>
__device__ bool is_negative_zero(T) {
  return false;
}

// float specialization
template <>
__device__ bool is_negative_zero<float>(float x) {
  return (__float_as_int(x) == 0x80000000);
}

// double specialization
template <>
__device__ bool is_negative_zero<double>(double x) {
  return (__double_as_longlong(x) == 0x8000000000000000ULL);
}

// __half specialization
template <>
__device__ bool is_negative_zero<__half>(__half x) {
  return (__half_as_ushort(x) == 0x8000);
}

// __nv_bfloat16 specialization
template <>
__device__ bool is_negative_zero<__nv_bfloat16>(__nv_bfloat16 x) {
  return (__bfloat16_as_ushort(x) == 0x8000);
}

template <typename T, uint32_t VEC_SIZE>
__device__ __forceinline__ bool has_neg_zero(const vec_t<T, VEC_SIZE>& vec) {
#pragma unroll
  for (int i = 0; i < VEC_SIZE; ++i) {
    if (is_negative_zero(vec[i])) {
      return true;
    }
  }
  return false;
}

template <typename T, uint32_t VEC_SIZE>
__device__ __forceinline__ void remove_neg_zero(vec_t<T, VEC_SIZE>& vec) {
#pragma unroll
  for (int i = 0; i < VEC_SIZE; ++i) {
    vec[i] = (is_negative_zero(vec[i])) ? static_cast<T>(0.f) : vec[i];
  }
}

template <typename T>
__device__ __forceinline__ void set_neg_zero(T* addr) {
  vec_t<T, details::kBytesPerAccess / sizeof(T)> val;
  val.fill(neg_zero<T>::value);
  val.store_global_volatile(addr);
}

template <typename T, uint32_t VEC_SIZE, int NRanks, bool Fp32Acc>
__device__ __forceinline__ vec_t<T, VEC_SIZE> allreduce_sum(vec_t<T, VEC_SIZE>* vals) {
  if constexpr (Fp32Acc) {
    static_assert(!std::is_same_v<T, float>);
    // Optimization: process one element at a time to reduce register usage
    // Instead of storing acc_f32[VEC_SIZE] (32 bytes), process and convert immediately
    vec_t<T, VEC_SIZE> acc;
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      float acc_f32 = static_cast<float>(reinterpret_cast<T*>(&vals[0])[i]);
#pragma unroll
      for (int r = 1; r < NRanks; ++r) {
        acc_f32 += static_cast<float>(reinterpret_cast<T*>(&vals[r])[i]);
      }
      acc[i] = static_cast<T>(acc_f32);
    }
    return acc;
  } else {
    vec_t<T, VEC_SIZE> acc = vals[0];
#pragma unroll
    for (int r = 1; r < NRanks; ++r) {
      acc = vec_add<T, VEC_SIZE>(acc, vals[r]);
    }
    return acc;
  }
}

template <typename T>
class IndexHelper {
 public:
  __device__ __forceinline__ IndexHelper(AllReduceFusionParams<T> const& params) {
    static constexpr int VEC_SIZE = details::kBytesPerAccess / sizeof(T);
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    cg::grid_group grid = cg::this_grid();
    token_id = grid.cluster_rank();
    access_id_in_token = cluster.thread_rank();
    token_stride = grid.num_clusters();
#else
    token_id = blockIdx.x;
    access_id_in_token = threadIdx.x;
    token_stride = gridDim.x;
#endif
    access_id = token_id * params.hidden_dim / VEC_SIZE + access_id_in_token;
    access_stride = token_stride * params.hidden_dim / VEC_SIZE;
    tot_access = params.size / VEC_SIZE;
  }

  int token_id;
  int access_id_in_token;
  int token_stride;
  int access_id;
  int access_stride;
  int tot_access;
};

template <AllReduceFusionPattern Pattern, typename T, int NRanks, bool Fp32Acc,
          bool TriggerCompletionAtEnd = true>
__global__ void allreduce_fusion_kernel_oneshot_lamport(AllReduceFusionParams<T> params) {
  static constexpr int VEC_SIZE = details::kBytesPerAccess / sizeof(T);
  IndexHelper<T> index_helper(params);
  int token_id = index_helper.token_id;
  int access_id_in_token = index_helper.access_id_in_token;
  int token_stride = index_helper.token_stride;
  int access_id = index_helper.access_id;
  int access_stride = index_helper.access_stride;
  int tot_access = index_helper.tot_access;
  // The clear pattern is fp32 -0 (0x80000000 per word) for every T. A later Lamport kernel of any
  // dtype on this workspace must still see "not written": an fp32 reader needs the full word, a
  // bf16 / fp16 reader (trtllm or cake) tests each 16-bit half for 0x8000 and finds it in the high
  // half. bf16 -0 pairs (0x80008000) would read as a finished fp32 value.
  vec_t<float, details::kBytesPerAccess / sizeof(float)> clear_vec;
  clear_vec.fill(-0.0f);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
  if constexpr (!TriggerCompletionAtEnd) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
  // Constructed after the grid dependency sync: the constructor loads rms_gamma and
  // residual_in, and under PDL this kernel can start before the producer that writes
  // residual_in has completed.
  FusedOp<Pattern, T> fused_op(params, access_id, access_id_in_token);
  LamportComm<NRanks> comm(params.workspace, params.rank);
  int clear_access = static_cast<int>((comm.clear_size + details::kClearUnitsPerAccess - 1) /
                                      details::kClearUnitsPerAccess);

  for (int idx = access_id; idx < tot_access; idx += access_stride) {
    vec_t<T, VEC_SIZE> val;
    val.load(reinterpret_cast<T*>(params.allreduce_in) + idx * VEC_SIZE);
    remove_neg_zero<T, VEC_SIZE>(val);
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      // Push data to other ranks
      val.store(reinterpret_cast<T*>(comm.data_bufs[r]) +
                (params.rank * tot_access + idx) * VEC_SIZE);
    }
  }
  for (int idx = access_id; idx < clear_access; idx += access_stride) {
    // Clear comm buffer that previous kernel used
    clear_vec.store(reinterpret_cast<float*>(comm.clear_buf) +
                    idx * details::kClearUnitsPerAccess / 2);
  }

  for (int idx = access_id, tidx = token_id; idx < tot_access;
       idx += access_stride, tidx += token_stride) {
    fused_op.update(idx);
    vec_t<T, VEC_SIZE> vals[NRanks];
    bool done = false;

    while (!done) {
      done = true;
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        // LDG.128 from local rank
        vals[r].load_global_volatile(reinterpret_cast<T*>(comm.data_bufs[params.rank]) +
                                     (r * tot_access + idx) * VEC_SIZE);
        done &= !has_neg_zero<T, VEC_SIZE>(vals[r]);
      }
    }
    vec_t<T, VEC_SIZE> sum_val = allreduce_sum<T, VEC_SIZE, NRanks, Fp32Acc>(vals);
    fused_op(sum_val, tidx);
  }

  comm.update(params.size * NRanks * static_cast<int>(sizeof(T)) / 2);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if constexpr (TriggerCompletionAtEnd) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
}

template <AllReduceFusionPattern Pattern, typename T, int NRanks, bool Fp32Acc>
__global__ void allreduce_fusion_kernel_twoshot_sync(AllReduceFusionParams<T> params,
                                                     std::array<int, NRanks> begin_tokens,
                                                     std::array<int, NRanks> token_num_per_ranks) {
  static constexpr int VEC_SIZE = details::kBytesPerAccess / sizeof(T);
  IndexHelper<T> index_helper(params);
  int token_id = index_helper.token_id;
  int access_id_in_token = index_helper.access_id_in_token;
  int token_stride = index_helper.token_stride;
  int access_id = index_helper.access_id;
  int access_stride = index_helper.access_stride;
  int tot_access = index_helper.tot_access;
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  // Constructed after the grid dependency sync, for the same reason as the one-shot
  // kernel above.
  FusedOp<Pattern, T> fused_op(params, access_id, access_id_in_token);
  SyncComm<NRanks> comm(params.workspace);
#pragma unroll
  for (int r = 0; r < NRanks; ++r) {
    int comm_access_id = access_id + begin_tokens[r] * params.hidden_dim / VEC_SIZE;
    int comm_tot_access = (begin_tokens[r] + token_num_per_ranks[r]) * params.hidden_dim / VEC_SIZE;
    for (int idx = comm_access_id; idx < comm_tot_access; idx += access_stride) {
      reinterpret_cast<float4*>(comm.comm_bufs[params.rank])[idx] =
          reinterpret_cast<float4*>(params.allreduce_in)[idx];
    }
  }
  Barrier<NRanks> barrier(params.rank, comm);
  barrier.sync();
  int comm_access_id = access_id + begin_tokens[params.rank] * params.hidden_dim / VEC_SIZE;
  int comm_tot_access =
      (begin_tokens[params.rank] + token_num_per_ranks[params.rank]) * params.hidden_dim / VEC_SIZE;
  for (int idx = comm_access_id; idx < comm_tot_access; idx += access_stride) {
    vec_t<T, VEC_SIZE> vals[NRanks];
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      vals[r].load(reinterpret_cast<T*>(comm.comm_bufs[r]) + idx * VEC_SIZE);
    }
    vec_t<T, VEC_SIZE> sum_val = allreduce_sum<T, VEC_SIZE, NRanks, Fp32Acc>(vals);
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      sum_val.store(reinterpret_cast<T*>(comm.comm_bufs[r]) + (tot_access + idx) * VEC_SIZE);
    }
  }
  barrier.sync();
#pragma unroll
  for (int r = 0; r < NRanks; ++r) {
    int comm_access_id = access_id + begin_tokens[r] * params.hidden_dim / VEC_SIZE;
    int comm_token_id = token_id + begin_tokens[r];
    int comm_tot_access = (begin_tokens[r] + token_num_per_ranks[r]) * params.hidden_dim / VEC_SIZE;
    for (int idx = comm_access_id, tidx = comm_token_id; idx < comm_tot_access;
         idx += access_stride, tidx += token_stride) {
      fused_op.update(idx);
      vec_t<T, VEC_SIZE> sum_val;
      sum_val.load(reinterpret_cast<T*>(comm.comm_bufs[params.rank]) +
                   (tot_access + idx) * VEC_SIZE);
      fused_op(sum_val, tidx);
    }
  }
  comm.update(barrier.m_flag_value);
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

int get_sm_count() {
  static int sm_count = 0;
  if (sm_count == 0) {
    int device_id;
    FLASHINFER_CUDA_CALL(cudaGetDevice(&device_id));
    FLASHINFER_CUDA_CALL(
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id));
  }
  return sm_count;
}

template <AllReduceFusionPattern Pattern, typename T, int NRanks, bool Fp32Acc,
          bool TriggerCompletionAtEnd = true>
cudaError_t launch_oneshot_lamport(AllReduceFusionParams<T> const& params,
                                   cudaLaunchConfig_t& cfg) {
  FLASHINFER_CUDA_CALL(cudaLaunchKernelEx(
      &cfg,
      allreduce_fusion_kernel_oneshot_lamport<Pattern, T, NRanks, Fp32Acc, TriggerCompletionAtEnd>,
      params));
  return cudaSuccess;
}

template <AllReduceFusionPattern Pattern, typename T, int NRanks, bool Fp32Acc,
          bool TriggerCompletionAtEnd = true>
int get_registers_per_thread_oneshot() {
  auto kernel =
      allreduce_fusion_kernel_oneshot_lamport<Pattern, T, NRanks, Fp32Acc, TriggerCompletionAtEnd>;
  cudaFuncAttributes attr;
  cudaFuncGetAttributes(&attr, kernel);
  return attr.numRegs;
}

template <AllReduceFusionPattern Pattern, typename T, int NRanks, bool Fp32Acc>
cudaError_t launch_twoshot_sync(AllReduceFusionParams<T> const& params, cudaLaunchConfig_t& cfg,
                                std::array<int, NRanks> begin_tokens,
                                std::array<int, NRanks> token_num_per_ranks) {
  FLASHINFER_CUDA_CALL(
      cudaLaunchKernelEx(&cfg, allreduce_fusion_kernel_twoshot_sync<Pattern, T, NRanks, Fp32Acc>,
                         params, begin_tokens, token_num_per_ranks));
  return cudaSuccess;
}

template <AllReduceFusionPattern Pattern, typename T, int NRanks, bool Fp32Acc>
int get_registers_per_thread_twoshot() {
  auto kernel = allreduce_fusion_kernel_twoshot_sync<Pattern, T, NRanks, Fp32Acc>;
  cudaFuncAttributes attr;
  cudaFuncGetAttributes(&attr, kernel);
  return attr.numRegs;
}

bool use_oneshot(int token_num) { return token_num <= details::kOneShotMaxToken; }

template <AllReduceFusionPattern Pattern, typename T, int NRanks, bool Fp32Acc>
cudaError_t allreduce_fusion_kernel_launcher(AllReduceFusionParams<T> const& params,
                                             bool launch_with_pdl) {
  static constexpr int VEC_SIZE = details::kBytesPerAccess / sizeof(T);
  FLASHINFER_CHECK(params.size % params.hidden_dim == 0, "params.size % params.hidden_dim != 0");
  FLASHINFER_CHECK(params.hidden_dim % VEC_SIZE == 0, "params.hidden_dim % VEC_SIZE != 0");
  static int SM = utils::getSMVersion();
  int token_num = params.size / params.hidden_dim;
  bool oneshot = params.use_oneshot;
  int cluster_num = token_num;
  std::array<int, NRanks> begin_tokens, token_num_per_ranks;
  if (!oneshot) {
    int remaining_token = token_num % NRanks;
    int token_num_per_rank = token_num / NRanks;
    cluster_num = token_num_per_rank;
    if (remaining_token) {
      cluster_num++;
    }
    for (int r = 0; r < NRanks; ++r) {
      begin_tokens[r] = r * token_num_per_rank + (remaining_token > r ? r : remaining_token);
      token_num_per_ranks[r] = token_num_per_rank + (remaining_token > r ? 1 : 0);
    }
  }
  int threads_per_token = params.hidden_dim / VEC_SIZE;
  // Clamp to the largest cluster the device can launch.
  static const int max_cluster_size =
      GetMaxClusterSize(reinterpret_cast<void const*>(
                            allreduce_fusion_kernel_oneshot_lamport<Pattern, T, NRanks, Fp32Acc>),
                        128);
  int cluster_size = std::min(8, max_cluster_size);
  while (threads_per_token % cluster_size != 0 && cluster_size > 1) {
    cluster_size /= 2;
  }
  int threads_per_block = threads_per_token / cluster_size;
  while (threads_per_block < 128 && cluster_size >= 2) {
    threads_per_block *= 2;
    cluster_size /= 2;
  }
  int sm_count = get_sm_count();
  int registers_per_thread;
  if (oneshot) {
    if (params.trigger_completion_at_end) {
      registers_per_thread = get_registers_per_thread_oneshot<Pattern, T, NRanks, Fp32Acc, true>();
    } else {
      registers_per_thread = get_registers_per_thread_oneshot<Pattern, T, NRanks, Fp32Acc, false>();
    }
  } else {
    registers_per_thread = get_registers_per_thread_twoshot<Pattern, T, NRanks, Fp32Acc>();
  }
  static int max_registers = -1;
  if (max_registers < 0) {
    max_registers = utils::getSMRegisters();
  }
  int max_threads_per_block = min(max_registers / registers_per_thread, 1024);

  int block_size = threads_per_block;
  auto is_power_of_two = [](int x) { return x > 0 && (x & (x - 1)) == 0; };
  auto adjust_for_sm_count = [&](int& threads_per_block_ref, int& cluster_size_ref) {
    while (cluster_num * cluster_size_ref > sm_count && cluster_size_ref > 1 &&
           threads_per_block_ref <= max_threads_per_block / 2) {
      threads_per_block_ref *= 2;
      cluster_size_ref /= 2;
    }
  };
  // Save a known-good baseline launch configuration before FP4 specialization.
  // This baseline always preserves full token coverage.
  int baseline_threads_per_block = threads_per_block;
  int baseline_cluster_size = cluster_size;

  // FP4 optimization: keep occupancy-friendly candidates, but only accept
  // configurations with power-of-two cluster_size to avoid unstable schedules.
  if constexpr (GetQuantType<Pattern> == QuantType::kFP4) {
    auto try_fp4_block_size = [&](int candidate_block_size) -> bool {
      if (candidate_block_size < 128 || candidate_block_size > max_threads_per_block) {
        return false;
      }
      if (threads_per_token % candidate_block_size != 0) {
        return false;
      }
      int candidate_cluster_size = threads_per_token / candidate_block_size;
      if (candidate_cluster_size > 8 || !is_power_of_two(candidate_cluster_size)) {
        return false;
      }
      block_size = candidate_block_size;
      cluster_size = candidate_cluster_size;
      return true;
    };
    if (!try_fp4_block_size(160) && !try_fp4_block_size(192)) {
      (void)try_fp4_block_size(128);
    }
    threads_per_block = block_size;
  }

  // SM count check: adjust if cluster_num * cluster_size > sm_count
  // But respect FP4 optimization if already applied
  adjust_for_sm_count(threads_per_block, cluster_size);
  block_size = threads_per_block;

  if (oneshot && threads_per_block * cluster_size != threads_per_token) {
    // Fallback to baseline launch config when FP4 specialization produces
    // an invalid coverage configuration.
    threads_per_block = baseline_threads_per_block;
    cluster_size = baseline_cluster_size;
    adjust_for_sm_count(threads_per_block, cluster_size);
    block_size = threads_per_block;
  }

  FLASHINFER_CHECK(!oneshot || threads_per_block * cluster_size == threads_per_token,
                   "oneshot launch config mismatch: threads_per_block * cluster_size != "
                   "threads_per_token");

  if constexpr (GetQuantType<Pattern> == QuantType::kPerTokenGroupFP8Packed) {
    FLASHINFER_CHECK(params.block_quant_group_size > 0,
                     "block_quant_group_size must be > 0 for per-token-group FP8 quant");
    FLASHINFER_CHECK(params.hidden_dim % params.block_quant_group_size == 0,
                     "hidden_dim must be divisible by block_quant_group_size");
    // Adjust cluster_size so that each block handles a whole number of groups.
    // This ensures no quantization group spans two thread blocks, which is
    // required because the shared-memory absmax reduction is block-local.
    while (cluster_size > 1 &&
           (threads_per_block * VEC_SIZE) % params.block_quant_group_size != 0) {
      threads_per_block *= 2;
      cluster_size /= 2;
    }
    block_size = threads_per_block;
    FLASHINFER_CHECK((block_size * VEC_SIZE) % params.block_quant_group_size == 0,
                     "Cannot satisfy group alignment: block elements must be "
                     "a multiple of block_quant_group_size");
  }

  if constexpr (GetQuantType<Pattern> == QuantType::kMXFP8) {
    FLASHINFER_CHECK(params.hidden_dim % details::kMXFP8SFVecSize == 0,
                     "hidden_dim must be divisible by 32 for MXFP8 quant");
    FLASHINFER_CHECK(params.scale_out != nullptr && params.quant_out != nullptr,
                     "quant_out and scale_out are required for MXFP8 quant");
    FLASHINFER_CHECK(params.layout == QuantizationSFLayout::SWIZZLED_128x4 ||
                         params.layout == QuantizationSFLayout::LINEAR,
                     "MXFP8 quant supports the SWIZZLED_128x4 and LINEAR scale layouts");
    // A 32-element scale group spans kMXFP8SFVecSize / VEC_SIZE consecutive threads; keep
    // every group inside one block (and therefore inside one warp) by widening the block.
    while (cluster_size > 1 && (threads_per_block * VEC_SIZE) % details::kMXFP8SFVecSize != 0) {
      threads_per_block *= 2;
      cluster_size /= 2;
    }
    block_size = threads_per_block;
    FLASHINFER_CHECK((block_size * VEC_SIZE) % details::kMXFP8SFVecSize == 0,
                     "block elements must be a multiple of 32 for MXFP8 quant");
  }

  // Check conditions using the final block_size (not threads_per_block)
  FLASHINFER_CHECK(oneshot || block_size >= params.nranks, "not oneshot, or block_size < nranks");
  FLASHINFER_CHECK(block_size <= 1024 && cluster_size > 0,
                   "block_size > 1024 or cluster_size <= 0");

  int grid_size = (std::min(sm_count, cluster_num * cluster_size) / cluster_size) * cluster_size;
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attribute[2];
  cfg.gridDim = grid_size;
  cfg.blockDim = block_size;
  cfg.dynamicSmemBytes = 0;
  if constexpr (GetQuantType<Pattern> == QuantType::kPerTokenGroupFP8Packed) {
    int groups_in_block = block_size * VEC_SIZE / params.block_quant_group_size;
    cfg.dynamicSmemBytes = groups_in_block * sizeof(unsigned int);
  }
  cfg.stream = params.stream;
  attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute[0].val.programmaticStreamSerializationAllowed = launch_with_pdl ? 1 : 0;
  attribute[1].id = cudaLaunchAttributeClusterDimension;
  attribute[1].val.clusterDim.x = cluster_size;
  attribute[1].val.clusterDim.y = 1;
  attribute[1].val.clusterDim.z = 1;
  cfg.attrs = attribute;
  cfg.numAttrs = SM >= 90 ? 2 : 0;
  if (oneshot) {
    bool trigger_completion_at_end = params.trigger_completion_at_end;
    if (trigger_completion_at_end) {
      FLASHINFER_CUDA_CALL(
          (launch_oneshot_lamport<Pattern, T, NRanks, Fp32Acc, true>(params, cfg)));
    } else {
      FLASHINFER_CUDA_CALL(
          (launch_oneshot_lamport<Pattern, T, NRanks, Fp32Acc, false>(params, cfg)));
    }
  } else {
    FLASHINFER_CUDA_CALL((launch_twoshot_sync<Pattern, T, NRanks, Fp32Acc>(
        params, cfg, begin_tokens, token_num_per_ranks)));
  }
  return cudaSuccess;
}

template <typename T>
cudaError_t allreduce_fusion_op(AllReduceFusionParams<T> const& params, bool launch_with_pdl,
                                bool fp32_acc) {
#define DISPATCH_ACC_TYPE(T, Pattern, NRanks)                                                      \
  if constexpr (std::is_same_v<T, float>) {                                                        \
    return allreduce_fusion_kernel_launcher<Pattern, T, NRanks, false>(params, launch_with_pdl);   \
  } else {                                                                                         \
    if (fp32_acc) {                                                                                \
      return allreduce_fusion_kernel_launcher<Pattern, T, NRanks, true>(params, launch_with_pdl);  \
    } else {                                                                                       \
      return allreduce_fusion_kernel_launcher<Pattern, T, NRanks, false>(params, launch_with_pdl); \
    }                                                                                              \
  }

#define DISPATCH_PATTERN(T, NRanks)                                                               \
  switch (params.pattern) {                                                                       \
    case AllReduceFusionPattern::kAllReduce:                                                      \
      DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kAllReduce, NRanks);                           \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNorm:                                              \
      DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kARResidualRMSNorm, NRanks);                   \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNormFP8Quant:                                      \
      DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kARResidualRMSNormFP8Quant, NRanks);           \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNormFP4Quant:                                      \
      if constexpr (!std::is_same_v<T, float> && CUDA_VERSION >= 12080) {                         \
        DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kARResidualRMSNormFP4Quant, NRanks);         \
      } else {                                                                                    \
        FLASHINFER_CHECK(CUDA_VERSION >= 12080, "FP4Quant requires CUDA 12.8 or higher");         \
        FLASHINFER_CHECK(false, "FP4Quant pattern cannot work with DType=float");                 \
      }                                                                                           \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNormOutFP8Quant:                                   \
      DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kARResidualRMSNormOutFP8Quant, NRanks);        \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNormOutFP4Quant:                                   \
      if constexpr (!std::is_same_v<T, float> && CUDA_VERSION >= 12080) {                         \
        DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kARResidualRMSNormOutFP4Quant, NRanks);      \
      } else {                                                                                    \
        FLASHINFER_CHECK(CUDA_VERSION >= 12080, "OutFP4Quant requires CUDA 12.8 or higher");      \
        FLASHINFER_CHECK(false, "OutFP4Quant pattern cannot work with DType=float");              \
      }                                                                                           \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNormPerTokenGroupFP8PackedQuant:                   \
      DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kARResidualRMSNormPerTokenGroupFP8PackedQuant, \
                        NRanks);                                                                  \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNormOutPerTokenGroupFP8PackedQuant:                \
      DISPATCH_ACC_TYPE(                                                                          \
          T, AllReduceFusionPattern::kARResidualRMSNormOutPerTokenGroupFP8PackedQuant, NRanks);   \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNormDynamicFP8Quant:                               \
      DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kARResidualRMSNormDynamicFP8Quant, NRanks);    \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNormOutDynamicFP8Quant:                            \
      DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kARResidualRMSNormOutDynamicFP8Quant, NRanks); \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNormMXFP8Quant:                                    \
      DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kARResidualRMSNormMXFP8Quant, NRanks);         \
      break;                                                                                      \
    case AllReduceFusionPattern::kARResidualRMSNormOutMXFP8Quant:                                 \
      DISPATCH_ACC_TYPE(T, AllReduceFusionPattern::kARResidualRMSNormOutMXFP8Quant, NRanks);      \
      break;                                                                                      \
    default:                                                                                      \
      FLASHINFER_CHECK(false, "Unsupported allreduce fusion pattern");                            \
  }

  switch (params.nranks) {
    case 2:
      DISPATCH_PATTERN(T, 2);
      break;
    case 4:
      DISPATCH_PATTERN(T, 4);
      break;
    case 8:
      DISPATCH_PATTERN(T, 8);
      break;
    case 16:
      DISPATCH_PATTERN(T, 16);
      break;
    default:
      FLASHINFER_ERROR(
          "allreduce_fusion_kernel: unsupported ranks number! Supported ranks: 2, 4, 8, 16.");
  }
}

}  // namespace trtllm_allreduce_fusion

}  // namespace flashinfer
