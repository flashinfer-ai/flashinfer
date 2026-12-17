/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// QSA sparse paged attention and MQA indexer kernels with float16, bfloat16
// and float8_e4m3fn element types.
// The tensor-core path uses one K=16 code path on every supported target:
// targets with native K=16 half MMA issue a single instruction (two for
// m16n16k16), while targets that only provide earlier tensor-core MMA use the
// equivalent multiple-m16n8k8 decomposition from FlashInfer's mma.cuh
// compatibility layer. FP8-e4m3 decoding goes through FlashInfer's shared
// vec_cast<half, __nv_fp8_e4m3>. FP8 operands in bfloat16 calls convert to
// bfloat16 fragments on load and use native bfloat16 MMA when the compiled
// target provides it, otherwise the kernel dispatches at compile time to the
// scalar CUDA-core FP32 accumulation fallback. Every supported element type
// works on every supported target.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <flashinfer/mma.cuh>
#include <flashinfer/vec_dtypes.cuh>

namespace flashinfer {
namespace qsa_native {

constexpr int kHeadDim = 256;
constexpr int kTileTokens = 32;
constexpr int kNumWarps = 4;
constexpr int kThreads = kNumWarps * 32;
constexpr int kWarpTokens = kTileTokens / kNumWarps;  // 8
constexpr int kMaxSplits = 128;

// Format codes shared with the host launcher and Python wrapper.
// Q/KV format: 0 = float16, 1 = float8_e4m3fn, 2 = bfloat16.
// Output/gate format: 0 = float16, 1 = bfloat16.
constexpr int qsa_low_precision_kind(int format) {
  return format == 0 ? 0 : (format == 2 ? 1 : -1);
}

constexpr bool qsa_low_precision_compatible(int a, int b) { return a < 0 || b < 0 || a == b; }

constexpr bool qsa_kv_formats_compatible(int q_format, int kv_format) {
  return qsa_low_precision_compatible(qsa_low_precision_kind(q_format),
                                      qsa_low_precision_kind(kv_format));
}

// FP8 may combine with one low-precision format.
constexpr bool qsa_attn_formats_compatible(int q_format, int kv_format, int out_format) {
  const int out_lowp = out_format == 1 ? 2 : 0;
  return qsa_kv_formats_compatible(q_format, kv_format) &&
         qsa_kv_formats_compatible(q_format, out_lowp) &&
         qsa_kv_formats_compatible(kv_format, out_lowp);
}
__device__ __forceinline__ void mma_m16n8k8_half(float* d, uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
#else
  static_assert(__CUDA_ARCH__ >= 750,
                "QSA native half MMA requires a supported tensor-core target");
#endif
#endif
}

// Single m16n8k16 tile. Targets with native K=16 half MMA issue one
// instruction; other supported targets use the same two-m16n8k8 decomposition
// as FlashInfer's mma.cuh compatibility layer (qsa_sparse_paged.cuh uses the
// same helper for BF16). Keeping the K=16 fragment layout for every supported
// target lets the kernels below share one code path. m16n16k16 tiles call
// FlashInfer's mma::mma_sync_m16n16k16_row_col_f16f16f32<half>, which likewise
// falls back to multiple m16n8k8 instructions where K=16 half MMA is absent.
__device__ __forceinline__ void mma_m16n8k16_half(float* d, uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(FLASHINFER_MMA_F16F16F32_M16N8K16_ENABLED) && defined(__CUDA_ARCH__)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  mma_m16n8k8_half(d, a0, a1, b0);
  mma_m16n8k8_half(d, a2, a3, b1);
#endif
}

// Native bfloat16 MMA exists only on targets that provide it. Kernels select
// the scalar fallback at compile time when it is absent, so these helpers are
// never instantiated for such targets; the dependent static_assert catches an
// accidental call instead of emitting a runtime trap.
template <typename T = void>
__device__ __forceinline__ void mma_m16n8k16_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  static_assert(sizeof(T*) == 0, "bfloat16 MMA called for a target without native BF16 MMA");
#endif
#endif
}

template <typename T = void>
__device__ __forceinline__ void mma_m16n16k16_bf16(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[2]), "r"(b[3]));
#else
  static_assert(sizeof(T*) == 0, "bfloat16 MMA called for a target without native BF16 MMA");
#endif
#endif
}

// Decode four contiguous e4m3fn bytes with FlashInfer's shared converter.
__device__ __forceinline__ uint2 dequant_e4m3x4(uint32_t packed) {
  uint2 out;
  vec_cast<half, __nv_fp8_e4m3>::cast<4>(reinterpret_cast<half*>(&out),
                                         reinterpret_cast<const __nv_fp8_e4m3*>(&packed));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
  // The shared software fast path maps the e4m3fn NaN encodings 0x7f/0xff to
  // finite values. Restore canonical half NaNs so every path propagates NaN.
  const uint32_t x_lo = ((packed & 0x7Fu) == 0x7Fu) ? 0x7E00u : (out.x & 0xFFFFu);
  const uint32_t x_hi = (((packed >> 8) & 0x7Fu) == 0x7Fu) ? 0x7E00u : (out.x >> 16);
  const uint32_t y_lo = (((packed >> 16) & 0x7Fu) == 0x7Fu) ? 0x7E00u : (out.y & 0xFFFFu);
  const uint32_t y_hi = (((packed >> 24) & 0x7Fu) == 0x7Fu) ? 0x7E00u : (out.y >> 16);
  out.x = x_lo | (x_hi << 16);
  out.y = y_lo | (y_hi << 16);
#endif
  return out;
}

// QK dimension permutations for the K=16 path (from FlashInfer's
// qsa_sparse_paged.cuh). Each quad lane t reads four contiguous dims; Q is
// staged with the same permutation so a dot product and its output column
// are unaffected by the order while 8/16-byte loads stay aligned and bank
// conflicts are avoided.
template <int KVFmt>
__device__ __forceinline__ int qk_dim_k16(int s, int t) {
  if constexpr (KVFmt == 1) {
    return 64 * t + 16 * (((s / 4) + 2 * (t / 2)) % 4) + 4 * (s % 4);
  } else {
    return 64 * t + 8 * (((s / 2) + 2 * t) % 8) + 4 * (s % 2);
  }
}

// Indexer head_dim=128 permutation for the K=16 path: eight k-steps of
// four contiguous dims per quad lane, rotated by 2 chunks per lane to spread
// shared-memory banks.
__device__ __forceinline__ int indexer_qk_dim_k16(int s, int t) {
  return 32 * t + 4 * ((s + 2 * t) % 8);
}

__device__ __forceinline__ uint32_t pack_half2_bits(float a, float b) {
  uint32_t ha = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(a)));
  uint32_t hb = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(b)));
  return ha | (hb << 16);
}

__device__ __forceinline__ uint16_t float_to_bf16_bits(float x) {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2_bits(float a, float b) {
  uint32_t ba = static_cast<uint32_t>(float_to_bf16_bits(a));
  uint32_t bb = static_cast<uint32_t>(float_to_bf16_bits(b));
  return ba | (bb << 16);
}

__device__ __forceinline__ uint32_t half2_bits_to_bf16x2(uint32_t h2) {
  uint32_t lo = static_cast<uint32_t>(
      float_to_bf16_bits(__half2float(__ushort_as_half(static_cast<uint16_t>(h2 & 0xFFFFu)))));
  uint32_t hi = static_cast<uint32_t>(
      float_to_bf16_bits(__half2float(__ushort_as_half(static_cast<uint16_t>(h2 >> 16)))));
  return lo | (hi << 16);
}

__device__ __forceinline__ uint2 half4_bits_to_bf16x4(uint2 h4) {
  return make_uint2(half2_bits_to_bf16x2(h4.x), half2_bits_to_bf16x2(h4.y));
}

template <int OutFmt>
__device__ __forceinline__ float unpack_out_elem(uint16_t bits);

template <>
__device__ __forceinline__ float unpack_out_elem<0>(uint16_t bits) {
  return __half2float(__ushort_as_half(bits));
}

template <>
__device__ __forceinline__ float unpack_out_elem<1>(uint16_t bits) {
  return bf16_bits_to_float(bits);
}

template <int OutFmt>
__device__ __forceinline__ uint16_t pack_out_elem(float x);

template <>
__device__ __forceinline__ uint16_t pack_out_elem<0>(float x) {
  return __half_as_ushort(__float2half_rn(x));
}

template <>
__device__ __forceinline__ uint16_t pack_out_elem<1>(float x) {
  return float_to_bf16_bits(x);
}

// Scalar element loaders for the CUDA-core fallback kernels. Format codes are
// shared with the Q/KV format contract: 0 = float16, 1 = float8_e4m3fn,
// 2 = bfloat16. BF16 values are converted through bit moves so no native
// BF16 arithmetic instructions are required.
template <int Fmt>
__device__ __forceinline__ float scalar_load_elem(const uint8_t* row, int dim);

template <>
__device__ __forceinline__ float scalar_load_elem<0>(const uint8_t* row, int dim) {
  const uint16_t bits = *reinterpret_cast<const uint16_t*>(row + dim * 2);
  return __half2float(__ushort_as_half(bits));
}

template <>
__device__ __forceinline__ float scalar_load_elem<1>(const uint8_t* row, int dim) {
  return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(row + dim));
}

template <>
__device__ __forceinline__ float scalar_load_elem<2>(const uint8_t* row, int dim) {
  const uint16_t bits = *reinterpret_cast<const uint16_t*>(row + dim * 2);
  return bf16_bits_to_float(bits);
}

__device__ __forceinline__ float sigmoid_exp2(float x) {
  return 1.0f / (1.0f + exp2f(-x * 1.4426950408889634f));
}

__device__ __forceinline__ float canonical_nan() { return __int_as_float(0x7fc00000); }

// Store each split's maximum and normalizer separately so the merge can
// subtract the global maximum before applying the normalizer without losing
// weight precision to a large common score offset. Empty splits store
// (-inf, 0); splits whose valid tokens all scored -inf store (+inf, 0) so the
// merge can distinguish them from empty splits; NaN statistics stay NaN so
// the merge poisons the row instead of dropping it.
__device__ __forceinline__ void split_stats(float m, float l, bool any_valid, float* out_max,
                                            float* out_sum) {
  if (isnan(m) || isnan(l)) {
    *out_max = canonical_nan();
    *out_sum = canonical_nan();
  } else if (l > 0.0f) {
    *out_max = m;
    *out_sum = l;
  } else {
    *out_max = any_valid ? INFINITY : -INFINITY;
    *out_sum = 0.0f;
  }
}

// Normalize a single-split output accumulator and apply the value scale after
// normalization, before output rounding and gating.
__device__ __forceinline__ float normalized_output(float value, float m, float l, bool any_valid,
                                                   float output_scale) {
  if (isnan(m) || isnan(l)) return canonical_nan();
  if (l > 0.0f) return (value / l) * output_scale;
  if (any_valid && m == -INFINITY) return canonical_nan();
  return value * 0.0f;
}

__device__ __forceinline__ float softmax_rescale(float old_m, float new_m) {
  return (old_m == -INFINITY) ? 0.0f : exp2f(old_m - new_m);
}

__device__ __forceinline__ float softmax_weight(float score, float new_m) {
  return (score == -INFINITY && new_m == -INFINITY) ? 0.0f : exp2f(score - new_m);
}

__device__ __forceinline__ float relu_propagate_nan(float x) {
  return isnan(x) ? x : fmaxf(x, 0.0f);
}

template <int KVFmt>
struct AttnSmemLayout {
  static constexpr int kRowBytes = (KVFmt == 1) ? 272 : 528;  // fp8 / 16-bit padded
  static constexpr int kQOffset = 0;
  // [16 ksteps][32 lanes] uint4, 8 KiB.
  static constexpr int kQBytes = 16 * 32 * 16;
  static constexpr int kKOffset = kQOffset + kQBytes;
  static constexpr int kKBytes = kTileTokens * kRowBytes;
  // K and V share one tile buffer: QK^T finishes with K (followed by the
  // row-max barrier) before V is loaded, so V overwrites K in place. This
  // cuts the FP8 tile from 27 KiB to 18 KiB (2 -> 3 CTAs/SM at 64 KiB shared
  // memory) and the FP16 tile from 43.5 KiB to 26.5 KiB (1 -> 2 CTAs/SM).
  static constexpr int kVOffset = kKOffset;
  static constexpr int kPOffset = kKOffset + kKBytes;
  // [4 token chunks][32 lanes] uint2; PV combines two chunks per K=16 step.
  static constexpr int kPBytes = 4 * 32 * 8;
  static constexpr int kRowMaxOffset = kPOffset + kPBytes;
  static constexpr int kRowMaxBytes = 4 * 16 * 4;
  static constexpr int kRowSumOffset = kRowMaxOffset + kRowMaxBytes;
  static constexpr int kRowSumBytes = 4 * 16 * 4;
  static constexpr int kValidOffset = kRowSumOffset + kRowSumBytes;
  static constexpr int kValidBytes = 32;
  static constexpr int kTotalBytes = kValidOffset + kValidBytes;
};

struct AttnParams {
  const uint8_t* q;
  const uint8_t* k_data;
  const uint8_t* v_data;
  const int32_t* indices;
  const int32_t* block_table;
  const int32_t* token_to_req;
  const uint8_t* gate;
  uint8_t* out;
  float* partial_out;
  float* partial_max;
  float* partial_sum;

  int64_t q_stride_row;
  int64_t q_stride_head;
  int64_t k_stride_block;
  int64_t k_stride_token;
  int64_t k_stride_head;
  int64_t v_stride_block;
  int64_t v_stride_token;
  int64_t v_stride_head;
  int64_t indices_stride_row;
  int64_t table_stride_req;
  int64_t gate_stride_row;
  int64_t gate_stride_head;
  int64_t out_stride_row;
  int64_t out_stride_head;

  float score_scale;
  float output_scale;

  int num_rows;
  int num_qo_heads;
  int num_kv_heads;
  int group_size;
  int num_blocks;
  int page_size;
  int num_requests;
  int table_width;
  int topk;
  int num_tiles;
  int num_splits;
};

struct MergeParams {
  const float* partial_out;
  const float* partial_max;
  const float* partial_sum;
  const uint8_t* gate;
  uint8_t* out;
  int64_t gate_stride_row;
  int64_t gate_stride_head;
  int64_t out_stride_row;
  int64_t out_stride_head;
  int64_t split_stride;  // num_rows * num_qo_heads * 256
  int num_rows;
  int num_qo_heads;
  int num_splits;
  float output_scale;
};

template <int QFmt, int KVFmt, int OutFmt>
__device__ __forceinline__ void attn_splitk_tensor_body(const AttnParams& p, uint8_t* smem_raw) {
  using Smem = AttnSmemLayout<KVFmt>;
  constexpr bool kUseBf16Mma = (QFmt == 2 || KVFmt == 2);
  uint8_t* q_smem = smem_raw + Smem::kQOffset;
  uint8_t* k_smem = smem_raw + Smem::kKOffset;
  uint8_t* v_smem = smem_raw + Smem::kVOffset;
  uint8_t* p_smem = smem_raw + Smem::kPOffset;
  float* row_max_smem = reinterpret_cast<float*>(smem_raw + Smem::kRowMaxOffset);
  float* row_sum_smem = reinterpret_cast<float*>(smem_raw + Smem::kRowSumOffset);
  uint8_t* valid_smem = smem_raw + Smem::kValidOffset;
  constexpr int kRowBytes = Smem::kRowBytes;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row = blockIdx.x;
  const int split = blockIdx.z;

  for (int kv_head = blockIdx.y; kv_head < p.num_kv_heads; kv_head += gridDim.y) {
    const int request = p.token_to_req[row];
    const bool req_valid = (request >= 0 && request < p.num_requests);
    const int safe_req = min(max(request, 0), p.num_requests - 1);
    const int raw_valid_count = p.indices[row * p.indices_stride_row + p.topk];
    const int valid_count = min(max(raw_valid_count, 0), p.topk);
    int tile_limit = valid_count / kTileTokens + (valid_count % kTileTokens != 0 ? 1 : 0);
    if (tile_limit > p.num_tiles) tile_limit = p.num_tiles;

    const int first_head = kv_head * p.group_size;
    const int64_t q_head_base = static_cast<int64_t>(first_head) * p.q_stride_head;

    // Load Q into shared MMA A fragments [16 ksteps][32 lanes] uint4, four
    // contiguous dims per lane. Every supported target uses the same K=16
    // layout.
    uint4* q_frag = reinterpret_cast<uint4*>(q_smem);
    const uint8_t* q_row_ptr = p.q + static_cast<int64_t>(row) * p.q_stride_row + q_head_base;
    auto load_q4 = [](const uint8_t* ptr, int dim) -> uint2 {
      uint2 v = make_uint2(0u, 0u);
      if constexpr (QFmt == 0) {
        // q only guarantees 4-byte alignment; load two half2 words.
        v.x = *reinterpret_cast<const uint32_t*>(ptr + dim * 2);
        v.y = *reinterpret_cast<const uint32_t*>(ptr + dim * 2 + 4);
      } else if constexpr (QFmt == 1) {
        v = dequant_e4m3x4(*reinterpret_cast<const uint32_t*>(ptr + dim));
        if constexpr (kUseBf16Mma) v = half4_bits_to_bf16x4(v);
      } else {
        v.x = *reinterpret_cast<const uint32_t*>(ptr + dim * 2);
        v.y = *reinterpret_cast<const uint32_t*>(ptr + dim * 2 + 4);
      }
      return v;
    };
#pragma unroll 1
    for (int item = tid; item < 16 * 32; item += kThreads) {
      const int s = item >> 5;
      const int l = item & 31;
      const int lg = l >> 2;
      const int lt = l & 3;
      const int dim = qk_dim_k16<KVFmt>(s, lt);
      uint2 lo = make_uint2(0u, 0u);
      uint2 hi = make_uint2(0u, 0u);
      if (lg < p.group_size) {
        const uint8_t* ptr = q_row_ptr + static_cast<int64_t>(lg) * p.q_stride_head;
        lo = load_q4(ptr, dim);
      }
      if (lg + 8 < p.group_size) {
        const uint8_t* ptr = q_row_ptr + static_cast<int64_t>(lg + 8) * p.q_stride_head;
        hi = load_q4(ptr, dim);
      }
      q_frag[item] = make_uint4(lo.x, hi.x, lo.y, hi.y);
    }

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;
    bool any_valid = false;
    // [4 dim-pair tiles][8 floats]: two m16n8k16 results (two N=8 dim groups).
    float o[4][8];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int j = 0; j < 8; ++j) o[c][j] = 0.0f;
    }

    const int64_t table_req_base = static_cast<int64_t>(safe_req) * p.table_stride_req;
    const int64_t k_head_off = static_cast<int64_t>(kv_head) * p.k_stride_head;
    const int64_t v_head_off = static_cast<int64_t>(kv_head) * p.v_stride_head;

    // Per-thread token assignment for global -> shared K/V tile loads.
    const int load_token = tid >> 2;  // 0..31
    const int load_sub = tid & 3;     // 0..3

    for (int tile = split; tile < tile_limit; tile += p.num_splits) {
      const int tile_base = tile * kTileTokens;
      const int col = tile_base + load_token;
      bool valid = req_valid && (col < valid_count);
      int64_t k_src_off = 0;
      int64_t v_src_off = 0;
      if (valid) {
        const int sel = p.indices[row * p.indices_stride_row + col];
        if (sel < 0) {
          valid = false;
        } else {
          const int logical_page = sel / p.page_size;
          const int page_off = sel - logical_page * p.page_size;
          if (logical_page >= p.table_width) {
            valid = false;
          } else {
            const int physical = p.block_table[table_req_base + logical_page];
            if (physical < 0 || physical >= p.num_blocks) {
              valid = false;
            } else {
              k_src_off = static_cast<int64_t>(physical) * p.k_stride_block +
                          static_cast<int64_t>(page_off) * p.k_stride_token;
              v_src_off = static_cast<int64_t>(physical) * p.v_stride_block +
                          static_cast<int64_t>(page_off) * p.v_stride_token;
            }
          }
        }
      }
      if (load_sub == 0) valid_smem[load_token] = valid ? 1u : 0u;

      uint8_t* kdst = k_smem + load_token * kRowBytes;
      uint8_t* vdst = v_smem + load_token * kRowBytes;
      auto load_tile = [&](const uint8_t* base, int64_t src_off, int64_t head_off, uint8_t* dst) {
        if constexpr (KVFmt != 1) {
          // 16-bit cache (FP16 or BF16): 256 values = 512 bytes = 32 chunks of 16B.
          if (valid) {
            const uint8_t* src = base + src_off + head_off;
#pragma unroll
            for (int c = load_sub; c < 32; c += 4) {
              *reinterpret_cast<uint4*>(dst + c * 16) =
                  *reinterpret_cast<const uint4*>(src + c * 16);
            }
          } else {
            const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int c = load_sub; c < 32; c += 4) {
              *reinterpret_cast<uint4*>(dst + c * 16) = zero;
            }
          }
        } else {
          // FP8-e4m3 cache: 256 bytes = 16 chunks of 16B.
          if (valid) {
            const uint8_t* src = base + src_off + head_off;
#pragma unroll
            for (int c = load_sub; c < 16; c += 4) {
              *reinterpret_cast<uint4*>(dst + c * 16) =
                  *reinterpret_cast<const uint4*>(src + c * 16);
            }
          } else {
            const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int c = load_sub; c < 16; c += 4) {
              *reinterpret_cast<uint4*>(dst + c * 16) = zero;
            }
          }
        }
      };
      load_tile(p.k_data, k_src_off, k_head_off, kdst);
      __syncthreads();
#pragma unroll
      for (int k = 0; k < kTileTokens; ++k) {
        any_valid = any_valid || (valid_smem[k] != 0);
      }

      // QK^T: 16 q-head rows x 8 tokens per warp.
      float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const int ktok = warp * kWarpTokens + g;
      const uint8_t* krow = k_smem + ktok * kRowBytes;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint4 qa = q_frag[s * 32 + lane];
        const int dim = qk_dim_k16<KVFmt>(s, t);
        uint2 kb;
        if constexpr (KVFmt == 1) {
          kb = dequant_e4m3x4(*reinterpret_cast<const uint32_t*>(krow + dim));
          if constexpr (kUseBf16Mma) kb = half4_bits_to_bf16x4(kb);
        } else if constexpr (KVFmt == 2) {
          kb = *reinterpret_cast<const uint2*>(krow + dim * 2);
        } else {
          kb = *reinterpret_cast<const uint2*>(krow + dim * 2);
        }
        if constexpr (kUseBf16Mma) {
          mma_m16n8k16_bf16(sc, qa.x, qa.y, qa.z, qa.w, kb.x, kb.y);
        } else {
          mma_m16n8k16_half(sc, qa.x, qa.y, qa.z, qa.w, kb.x, kb.y);
        }
      }

      const int tok0 = warp * kWarpTokens + 2 * t;
      const bool v0 = valid_smem[tok0] != 0;
      const bool v1 = valid_smem[tok0 + 1] != 0;
      float s0 = sc[0] * p.score_scale;
      float s1 = sc[1] * p.score_scale;
      float s2 = sc[2] * p.score_scale;
      float s3 = sc[3] * p.score_scale;
      if (!v0) {
        s0 = -INFINITY;
        s2 = -INFINITY;
      }
      if (!v1) {
        s1 = -INFINITY;
        s3 = -INFINITY;
      }

      // Row max across this warp's tokens, then across warps.
      float rm0 = fmaxf(s0, s1);
      float rm1 = fmaxf(s2, s3);
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
      if (t == 0) {
        row_max_smem[warp * 16 + g] = rm0;
        row_max_smem[warp * 16 + g + 8] = rm1;
      }
      __syncthreads();

      // All warps have finished QK^T (and the row-max reduction reads no K), so
      // the K buffer can now be overwritten with the V tile. The following
      // barrier (before PV) publishes V to the whole block.
      load_tile(p.v_data, v_src_off, v_head_off, vdst);

      float tile_max0 = row_max_smem[g];
      float tile_max1 = row_max_smem[g + 8];
#pragma unroll
      for (int w = 1; w < kNumWarps; ++w) {
        tile_max0 = fmaxf(tile_max0, row_max_smem[w * 16 + g]);
        tile_max1 = fmaxf(tile_max1, row_max_smem[w * 16 + g + 8]);
      }
      const float new_m0 = fmaxf(m0, tile_max0);
      const float new_m1 = fmaxf(m1, tile_max1);
      const float alpha0 = softmax_rescale(m0, new_m0);
      const float alpha1 = softmax_rescale(m1, new_m1);

      const float p0 = v0 ? softmax_weight(s0, new_m0) : 0.0f;
      const float p1 = v1 ? softmax_weight(s1, new_m0) : 0.0f;
      const float p2 = v0 ? softmax_weight(s2, new_m1) : 0.0f;
      const float p3 = v1 ? softmax_weight(s3, new_m1) : 0.0f;

      // P fragment for PV: A[row g, tokens 2t..2t+1] low, A[row g+8] high.
      uint2* p_frag = reinterpret_cast<uint2*>(p_smem);
      if constexpr (kUseBf16Mma) {
        p_frag[warp * 32 + lane] = make_uint2(pack_bf16x2_bits(p0, p1), pack_bf16x2_bits(p2, p3));
      } else {
        p_frag[warp * 32 + lane] = make_uint2(pack_half2_bits(p0, p1), pack_half2_bits(p2, p3));
      }

      float ts0 = p0 + p1;
      float ts1 = p2 + p3;
      ts0 += __shfl_xor_sync(0xffffffffu, ts0, 1);
      ts0 += __shfl_xor_sync(0xffffffffu, ts0, 2);
      ts1 += __shfl_xor_sync(0xffffffffu, ts1, 1);
      ts1 += __shfl_xor_sync(0xffffffffu, ts1, 2);
      if (t == 0) {
        row_sum_smem[warp * 16 + g] = ts0;
        row_sum_smem[warp * 16 + g + 8] = ts1;
      }
      __syncthreads();

      float total0 = row_sum_smem[g];
      float total1 = row_sum_smem[g + 8];
#pragma unroll
      for (int w = 1; w < kNumWarps; ++w) {
        total0 += row_sum_smem[w * 16 + g];
        total1 += row_sum_smem[w * 16 + g + 8];
      }
      l0 = l0 * alpha0 + total0;
      l1 = l1 * alpha1 + total1;
      m0 = new_m0;
      m1 = new_m1;

      // o[c][0..3] is the first n8 result [r0c0,r0c1,r1c0,r1c1],
      // o[c][4..7] the second n8 result at dim +1.
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        o[c][0] *= alpha0;
        o[c][1] *= alpha0;
        o[c][4] *= alpha0;
        o[c][5] *= alpha0;
        o[c][2] *= alpha1;
        o[c][3] *= alpha1;
        o[c][6] *= alpha1;
        o[c][7] *= alpha1;
      }

      // PV: output dim slice per warp = 64 dims, two K=16 token steps.
      // Each c is a dim pair within a lane group's 8-dim chunk; one m16n16k16
      // call covers 16 output dims whose per-lane result dims are contiguous
      // [64*warp + 16*t, +16). On targets without native K=16 half MMA,
      // FlashInfer's compatibility wrapper expands this into m16n8k8 instructions.
      const int vdims = warp * 64 + 8 * g;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const uint2 pa = p_frag[(2 * kk) * 32 + lane];
        const uint2 pb = p_frag[(2 * kk + 1) * 32 + lane];
        uint32_t avec[4] = {pa.x, pa.y, pb.x, pb.y};
        const int tok_base = kk * 16 + 2 * t;
        const int tok_idx[4] = {tok_base, tok_base + 1, tok_base + 8, tok_base + 9};
        uint32_t d[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if constexpr (KVFmt == 1) {
            const uint2 raw =
                *reinterpret_cast<const uint2*>(v_smem + tok_idx[j] * kRowBytes + vdims);
            uint2 d0 = dequant_e4m3x4(raw.x);
            uint2 d1 = dequant_e4m3x4(raw.y);
            if constexpr (kUseBf16Mma) {
              d0 = half4_bits_to_bf16x4(d0);
              d1 = half4_bits_to_bf16x4(d1);
            }
            d[j][0] = d0.x;
            d[j][1] = d0.y;
            d[j][2] = d1.x;
            d[j][3] = d1.y;
          } else {
            const uint4 raw =
                *reinterpret_cast<const uint4*>(v_smem + tok_idx[j] * kRowBytes + vdims * 2);
            d[j][0] = raw.x;
            d[j][1] = raw.y;
            d[j][2] = raw.z;
            d[j][3] = raw.w;
          }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t b[4];
          b[0] = __byte_perm(d[0][c], d[1][c], 0x5410u);
          b[1] = __byte_perm(d[2][c], d[3][c], 0x5410u);
          b[2] = __byte_perm(d[0][c], d[1][c], 0x7632u);
          b[3] = __byte_perm(d[2][c], d[3][c], 0x7632u);
          if constexpr (kUseBf16Mma) {
            mma_m16n16k16_bf16(o[c], avec, b);
          } else {
            mma::mma_sync_m16n16k16_row_col_f16f16f32<half>(o[c], avec, b);
          }
        }
      }
      __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int head0 = first_head + g;
    const int head1 = first_head + g + 8;
    const bool valid_head0 = (g < p.group_size);
    const bool valid_head1 = (g + 8 < p.group_size);

    // Reorder each lane's MMA accumulator into 16 contiguous output dims
    // [64*warp + 16*t, +16) for row 0 (head g) and row 1 (head g+8).
    float outv[2][16];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        outv[r][2 * c] = o[c][2 * r];
        outv[r][2 * c + 1] = o[c][2 * r + 4];
        outv[r][8 + 2 * c] = o[c][2 * r + 1];
        outv[r][9 + 2 * c] = o[c][2 * r + 5];
      }
    }

    if (p.num_splits > 1) {
      const int64_t split_row = static_cast<int64_t>(split) * p.num_rows + row;
      const int64_t out_split_base = split_row * p.num_qo_heads * static_cast<int64_t>(kHeadDim);
      const int64_t stats_split_base = split_row * p.num_qo_heads;
#pragma unroll
      for (int p2 = 0; p2 < 8; ++p2) {
        const int dim0 = warp * 64 + 16 * t + 2 * p2;
        if (valid_head0) {
          const int64_t base = out_split_base + static_cast<int64_t>(head0) * kHeadDim + dim0;
          p.partial_out[base] = outv[0][2 * p2] * inv0;
          p.partial_out[base + 1] = outv[0][2 * p2 + 1] * inv0;
        }
        if (valid_head1) {
          const int64_t base = out_split_base + static_cast<int64_t>(head1) * kHeadDim + dim0;
          p.partial_out[base] = outv[1][2 * p2] * inv1;
          p.partial_out[base + 1] = outv[1][2 * p2 + 1] * inv1;
        }
      }
      // Every warp holds the same split statistics after the cross-warp
      // reduction; only warp 0 writes them so the stores are race-free.
      if (warp == 0 && t == 0) {
        if (valid_head0) {
          split_stats(m0, l0, any_valid, &p.partial_max[stats_split_base + head0],
                      &p.partial_sum[stats_split_base + head0]);
        }
        if (valid_head1) {
          split_stats(m1, l1, any_valid, &p.partial_max[stats_split_base + head1],
                      &p.partial_sum[stats_split_base + head1]);
        }
      }
    } else {
      const int64_t out_row_base = static_cast<int64_t>(row) * p.out_stride_row;
      const int64_t gate_row_base = static_cast<int64_t>(row) * p.gate_stride_row;
#pragma unroll
      for (int p2 = 0; p2 < 8; ++p2) {
        const int dim0 = warp * 64 + 16 * t + 2 * p2;
        if (valid_head0) {
          const int64_t out_off =
              out_row_base + static_cast<int64_t>(head0) * p.out_stride_head + dim0 * 2;
          const int64_t gate_off =
              gate_row_base + static_cast<int64_t>(head0) * p.gate_stride_head + dim0 * 2;
          const uint32_t gbits = *reinterpret_cast<const uint32_t*>(p.gate + gate_off);
          const float gv0 = unpack_out_elem<OutFmt>(static_cast<uint16_t>(gbits & 0xFFFFu));
          const float gv1 = unpack_out_elem<OutFmt>(static_cast<uint16_t>(gbits >> 16));
          const uint16_t r0 = pack_out_elem<OutFmt>(
              normalized_output(outv[0][2 * p2], m0, l0, any_valid, p.output_scale));
          const uint16_t r1 = pack_out_elem<OutFmt>(
              normalized_output(outv[0][2 * p2 + 1], m0, l0, any_valid, p.output_scale));
          const uint16_t y0 =
              pack_out_elem<OutFmt>(unpack_out_elem<OutFmt>(r0) * sigmoid_exp2(gv0));
          const uint16_t y1 =
              pack_out_elem<OutFmt>(unpack_out_elem<OutFmt>(r1) * sigmoid_exp2(gv1));
          *reinterpret_cast<uint32_t*>(p.out + out_off) =
              static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
        }
        if (valid_head1) {
          const int64_t out_off =
              out_row_base + static_cast<int64_t>(head1) * p.out_stride_head + dim0 * 2;
          const int64_t gate_off =
              gate_row_base + static_cast<int64_t>(head1) * p.gate_stride_head + dim0 * 2;
          const uint32_t gbits = *reinterpret_cast<const uint32_t*>(p.gate + gate_off);
          const float gv0 = unpack_out_elem<OutFmt>(static_cast<uint16_t>(gbits & 0xFFFFu));
          const float gv1 = unpack_out_elem<OutFmt>(static_cast<uint16_t>(gbits >> 16));
          const uint16_t r0 = pack_out_elem<OutFmt>(
              normalized_output(outv[1][2 * p2], m1, l1, any_valid, p.output_scale));
          const uint16_t r1 = pack_out_elem<OutFmt>(
              normalized_output(outv[1][2 * p2 + 1], m1, l1, any_valid, p.output_scale));
          const uint16_t y0 =
              pack_out_elem<OutFmt>(unpack_out_elem<OutFmt>(r0) * sigmoid_exp2(gv0));
          const uint16_t y1 =
              pack_out_elem<OutFmt>(unpack_out_elem<OutFmt>(r1) * sigmoid_exp2(gv1));
          *reinterpret_cast<uint32_t*>(p.out + out_off) =
              static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
        }
      }
    }
  }
}

template <int OutFmt>
__global__ void __launch_bounds__(kHeadDim) merge_splitk_kernel(const MergeParams p) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;  // one thread per output dim (256)
  const int ns = p.num_splits;
  __shared__ float max_s[kMaxSplits];
  __shared__ float sum_s[kMaxSplits];
  __shared__ float w_s[kMaxSplits];
  __shared__ float den_s;
  __shared__ int nan_s;
  __shared__ int all_neg_inf_s;

  for (int head = blockIdx.y; head < p.num_qo_heads; head += gridDim.y) {
    if (tid < ns) {
      const int64_t stat_idx =
          (static_cast<int64_t>(tid) * p.num_rows + row) * p.num_qo_heads + head;
      max_s[tid] = p.partial_max[stat_idx];
      sum_s[tid] = p.partial_sum[stat_idx];
    }
    __syncthreads();
    if (tid == 0) {
      float mx = -INFINITY;
      bool any_nan = false;
      bool any_neg_inf = false;
      for (int s = 0; s < ns; ++s) {
        const float m = max_s[s];
        const float l = sum_s[s];
        if (isnan(m) || isnan(l)) {
          any_nan = true;
        } else if (m == INFINITY || l == INFINITY) {
          any_neg_inf = true;
        } else if (l > 0.0f && m > -INFINITY) {
          mx = fmaxf(mx, m);
        }
      }
      float den = 0.0f;
      const bool any = mx > -INFINITY;
      for (int s = 0; s < ns; ++s) {
        const float m = max_s[s];
        const float l = sum_s[s];
        float w = 0.0f;
        if (any && !isnan(m) && !isnan(l) && l > 0.0f && m > -INFINITY && m < INFINITY &&
            l < INFINITY) {
          w = exp2f(m - mx) * l;
        }
        w_s[s] = w;
        den += w;
      }
      den_s = den;
      nan_s = any_nan ? 1 : 0;
      all_neg_inf_s = any_neg_inf ? 1 : 0;
    }
    __syncthreads();

    const int dim = tid;
    const int64_t base = (static_cast<int64_t>(row) * p.num_qo_heads + head) * kHeadDim + dim;
    float sum = 0.0f;
    for (int s = 0; s < ns; ++s) {
      const float out_val = p.partial_out[base + static_cast<int64_t>(s) * p.split_stride];
      if (isnan(out_val)) {
        sum = canonical_nan();
      } else {
        const float w = w_s[s];
        if (w != 0.0f) {
          sum += out_val * w;
        }
      }
    }
    const float den = den_s;
    const float merged = (nan_s != 0 || isnan(sum))
                             ? canonical_nan()
                             : ((den > 0.0f) ? ((sum / den) * p.output_scale)
                                             : ((all_neg_inf_s != 0) ? canonical_nan() : 0.0f));
    const uint16_t rounded_bits = pack_out_elem<OutFmt>(merged);
    const float rounded = unpack_out_elem<OutFmt>(rounded_bits);
    const int64_t gate_off = static_cast<int64_t>(row) * p.gate_stride_row +
                             static_cast<int64_t>(head) * p.gate_stride_head + dim * 2;
    const float gv = unpack_out_elem<OutFmt>(*reinterpret_cast<const uint16_t*>(p.gate + gate_off));
    const uint16_t out_bits = pack_out_elem<OutFmt>(rounded * sigmoid_exp2(gv));
    const int64_t out_off = static_cast<int64_t>(row) * p.out_stride_row +
                            static_cast<int64_t>(head) * p.out_stride_head + dim * 2;
    *reinterpret_cast<uint16_t*>(p.out + out_off) = out_bits;
    __syncthreads();
  }
}

// Scalar CUDA-core attention fallback for bfloat16 calls (including FP8
// operands) on targets without native BF16 MMA. It
// computes the same sparse paged GQA attention, split-K partial layout and
// max/normalizer merge as the tensor-core kernel. Output columns are mapped
// eight threads per q-head row, each owning 32 contiguous dims; scores for a
// 32-token tile are broadcast across the eight-thread group with warp shuffles.
template <int QFmt, int KVFmt, int OutFmt>
__device__ __forceinline__ void attn_splitk_scalar_body(const AttnParams& p, uint8_t* smem_raw) {
  using Smem = AttnSmemLayout<KVFmt>;
  constexpr int kQRowBytes = (QFmt == 1) ? 256 : 512;
  constexpr int kKVRowBytes = (KVFmt == 1) ? 256 : 512;
  constexpr int kQBytes = 16 * kQRowBytes;
  constexpr int kKVBytes = kTileTokens * kKVRowBytes;
  constexpr int kValidOffset = kQBytes + kKVBytes;
  static_assert(kValidOffset + kTileTokens <= Smem::kTotalBytes,
                "scalar QSA shared-memory layout exceeds AttnSmemLayout");
  uint8_t* q_smem = smem_raw;
  uint8_t* kv_smem = smem_raw + kQBytes;
  uint8_t* valid_smem = smem_raw + kValidOffset;

  const int tid = threadIdx.x;
  const int head_local = tid >> 3;  // 0..15
  const int sub = tid & 7;          // 0..7, 32 output dims per thread
  const int lane = tid & 31;
  const int lane_group_base = lane & ~7;
  const int row = blockIdx.x;
  const int split = blockIdx.z;

  for (int kv_head = blockIdx.y; kv_head < p.num_kv_heads; kv_head += gridDim.y) {
    const int request = p.token_to_req[row];
    const bool req_valid = (request >= 0 && request < p.num_requests);
    const int safe_req = min(max(request, 0), p.num_requests - 1);
    const int raw_valid_count = p.indices[row * p.indices_stride_row + p.topk];
    const int valid_count = min(max(raw_valid_count, 0), p.topk);
    int tile_limit = valid_count / kTileTokens + (valid_count % kTileTokens != 0 ? 1 : 0);
    if (tile_limit > p.num_tiles) tile_limit = p.num_tiles;

    const int first_head = kv_head * p.group_size;
    const int64_t q_head_base = static_cast<int64_t>(first_head) * p.q_stride_head;
    const uint8_t* q_row_ptr = p.q + static_cast<int64_t>(row) * p.q_stride_row + q_head_base;

    // Stage Q in its storage dtype, row-major per local q head. Every supported
    // Q layout guarantees 4-byte aligned base and outer strides.
    constexpr int kQWords = kQRowBytes / 4;
#pragma unroll 1
    for (int item = tid; item < 16 * kQWords; item += kThreads) {
      const int h = item / kQWords;
      const int w = item - h * kQWords;
      uint32_t val = 0u;
      if (h < p.group_size) {
        val = *reinterpret_cast<const uint32_t*>(q_row_ptr +
                                                 static_cast<int64_t>(h) * p.q_stride_head + w * 4);
      }
      *reinterpret_cast<uint32_t*>(q_smem + h * kQRowBytes + w * 4) = val;
    }

    float o[32];
#pragma unroll
    for (int d = 0; d < 32; ++d) o[d] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    bool any_valid = false;

    const int64_t table_req_base = static_cast<int64_t>(safe_req) * p.table_stride_req;
    const int64_t k_head_off = static_cast<int64_t>(kv_head) * p.k_stride_head;
    const int64_t v_head_off = static_cast<int64_t>(kv_head) * p.v_stride_head;
    const int load_token = tid >> 2;
    const int load_sub = tid & 3;
    constexpr int kChunks = kKVRowBytes / 16;

    for (int tile = split; tile < tile_limit; tile += p.num_splits) {
      const int tile_base = tile * kTileTokens;
      const int col = tile_base + load_token;
      bool valid = req_valid && (col < valid_count);
      int64_t k_src_off = 0;
      int64_t v_src_off = 0;
      if (valid) {
        const int sel = p.indices[row * p.indices_stride_row + col];
        if (sel < 0) {
          valid = false;
        } else {
          const int logical_page = sel / p.page_size;
          const int page_off = sel - logical_page * p.page_size;
          if (logical_page >= p.table_width) {
            valid = false;
          } else {
            const int physical = p.block_table[table_req_base + logical_page];
            if (physical < 0 || physical >= p.num_blocks) {
              valid = false;
            } else {
              k_src_off = static_cast<int64_t>(physical) * p.k_stride_block +
                          static_cast<int64_t>(page_off) * p.k_stride_token;
              v_src_off = static_cast<int64_t>(physical) * p.v_stride_block +
                          static_cast<int64_t>(page_off) * p.v_stride_token;
            }
          }
        }
      }
      if (load_sub == 0) valid_smem[load_token] = valid ? 1u : 0u;

      uint8_t* kdst = kv_smem + load_token * kKVRowBytes;
      auto load_tile = [&](const uint8_t* base, int64_t src_off, int64_t head_off, uint8_t* dst) {
        if (valid) {
          const uint8_t* src = base + src_off + head_off;
#pragma unroll
          for (int c = load_sub; c < kChunks; c += 4) {
            *reinterpret_cast<uint4*>(dst + c * 16) = *reinterpret_cast<const uint4*>(src + c * 16);
          }
        } else {
          const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int c = load_sub; c < kChunks; c += 4) {
            *reinterpret_cast<uint4*>(dst + c * 16) = zero;
          }
        }
      };
      load_tile(p.k_data, k_src_off, k_head_off, kdst);
      __syncthreads();
#pragma unroll
      for (int k = 0; k < kTileTokens; ++k) {
        any_valid = any_valid || (valid_smem[k] != 0);
      }

      // Each of the eight threads in a head group scores four tokens.
      int toks[4] = {sub, sub + 8, sub + 16, sub + 24};
      float sc[4];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int tok = toks[kk];
        float s = -INFINITY;
        if (head_local < p.group_size && valid_smem[tok]) {
          const uint8_t* qrow = q_smem + head_local * kQRowBytes;
          const uint8_t* krow = kv_smem + tok * kKVRowBytes;
          float dot = 0.0f;
#pragma unroll 4
          for (int d = 0; d < kHeadDim; ++d) {
            dot += scalar_load_elem<QFmt>(qrow, d) * scalar_load_elem<KVFmt>(krow, d);
          }
          s = dot * p.score_scale;
        }
        sc[kk] = s;
      }
      __syncthreads();

      load_tile(p.v_data, v_src_off, v_head_off, kdst);
      __syncthreads();

      float tile_max = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
      tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1));
      tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2));
      tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 4));
      const float new_m = fmaxf(m, tile_max);
      const float alpha = softmax_rescale(m, new_m);
      float pv[4];
      float psum = 0.0f;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int tok = toks[kk];
        const float prob =
            (head_local < p.group_size && valid_smem[tok]) ? softmax_weight(sc[kk], new_m) : 0.0f;
        pv[kk] = prob;
        psum += prob;
      }
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      psum += __shfl_xor_sync(0xffffffffu, psum, 4);
      m = new_m;
      l = l * alpha + psum;
      const int dim_base = sub * 32;
      if (head_local < p.group_size) {
#pragma unroll
        for (int d = 0; d < 32; ++d) o[d] *= alpha;
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        float broadcast[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          broadcast[s] = __shfl_sync(0xffffffffu, pv[kk], lane_group_base + s);
        }
        if (head_local < p.group_size) {
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            const float prob = broadcast[s];
            const int tok = s + 8 * kk;
            const uint8_t* vrow = kv_smem + tok * kKVRowBytes;
#pragma unroll
            for (int d = 0; d < 32; ++d) {
              o[d] += prob * scalar_load_elem<KVFmt>(vrow, dim_base + d);
            }
          }
        }
      }
      __syncthreads();
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (head_local < p.group_size) {
      const int head = first_head + head_local;
      const int dim_base = sub * 32;
      if (p.num_splits > 1) {
        const int64_t split_row = static_cast<int64_t>(split) * p.num_rows + row;
        const int64_t out_split_base = split_row * p.num_qo_heads * static_cast<int64_t>(kHeadDim);
        const int64_t stats_split_base = split_row * p.num_qo_heads;
        const int64_t base = out_split_base + static_cast<int64_t>(head) * kHeadDim + dim_base;
#pragma unroll
        for (int d = 0; d < 32; ++d) {
          p.partial_out[base + d] = o[d] * inv;
        }
        if (sub == 0) {
          split_stats(m, l, any_valid, &p.partial_max[stats_split_base + head],
                      &p.partial_sum[stats_split_base + head]);
        }
      } else {
        const int64_t out_head_base = static_cast<int64_t>(row) * p.out_stride_row +
                                      static_cast<int64_t>(head) * p.out_stride_head;
        const int64_t gate_head_base = static_cast<int64_t>(row) * p.gate_stride_row +
                                       static_cast<int64_t>(head) * p.gate_stride_head;
#pragma unroll
        for (int d = 0; d < 32; ++d) {
          const int dim = dim_base + d;
          const uint16_t rbits =
              pack_out_elem<OutFmt>(normalized_output(o[d], m, l, any_valid, p.output_scale));
          const float rounded = unpack_out_elem<OutFmt>(rbits);
          const uint16_t gbits =
              *reinterpret_cast<const uint16_t*>(p.gate + gate_head_base + dim * 2);
          const float gv = unpack_out_elem<OutFmt>(gbits);
          const uint16_t ybits = pack_out_elem<OutFmt>(rounded * sigmoid_exp2(gv));
          *reinterpret_cast<uint16_t*>(p.out + out_head_base + dim * 2) = ybits;
        }
      }
    }
  }
}

// Dispatch at compile time: targets without native BF16 MMA run the scalar
// fallback for bfloat16 calls (including FP8 operands), while float16/FP8
// calls always use the tensor-core path. kForceScalar selects the scalar body
// for testing.
template <int QFmt, int KVFmt, int OutFmt, bool kForceScalar = false>
__global__ void __launch_bounds__(kThreads) attn_splitk_kernel(const AttnParams p) {
  static_assert(qsa_attn_formats_compatible(QFmt, KVFmt, OutFmt),
                "QSA native attention received an unsupported format combination");
  extern __shared__ __align__(16) uint8_t smem_raw[];
  constexpr bool kNeedsBf16Mma = (QFmt == 2 || KVFmt == 2);
#if defined(__CUDA_ARCH__)
  constexpr bool kHasNativeBf16Mma = __CUDA_ARCH__ >= 800;
#else
  constexpr bool kHasNativeBf16Mma = true;
#endif
  if constexpr (kForceScalar || (kNeedsBf16Mma && !kHasNativeBf16Mma)) {
    attn_splitk_scalar_body<QFmt, KVFmt, OutFmt>(p, smem_raw);
  } else {
    attn_splitk_tensor_body<QFmt, KVFmt, OutFmt>(p, smem_raw);
  }
}

// ---------------------------------------------------------------------------
// QSA indexer MQA scoring kernel: logits[row, col] = sum_h relu(q[row,h]·k[col])
// k_cache is FP16 or BF16 [blocks, page_size, 1, 128]. One CTA handles one
// request and 64 compressed columns (4 warps x 16 columns).
// ---------------------------------------------------------------------------

constexpr int kIndexerHeadDim = 128;
constexpr int kIndexerWarpCols = 16;
constexpr int kIndexerTileCols = kNumWarps * kIndexerWarpCols;  // 64
constexpr int kIndexerRowStride = 136;                          // halfs, padded (272 bytes)
constexpr int kIndexerWarpSmemBytes = kIndexerWarpCols * kIndexerRowStride * 2;  // 4352
constexpr int kIndexerSmemBytes = kNumWarps * kIndexerWarpSmemBytes;             // 17408

struct LogitsParams {
  const uint8_t* q;
  const uint8_t* k_cache;
  const int32_t* page_table;
  const int32_t* visible;
  float* logits;
  int64_t q_stride_row;
  int64_t q_stride_head;
  int64_t k_stride_block;
  int64_t k_stride_token;
  int64_t table_stride_req;
  int64_t logits_stride_row;
  int num_requests;
  int decode_query_len;
  int num_heads;
  int page_size;
  int table_width;
  int columns;
  int num_blocks;
  int num_tiles;
};

template <typename Params>
__device__ __forceinline__ bool indexer_column_valid(const Params& p, int64_t table_req_base,
                                                     int col) {
  if (col < 0 || col >= p.columns) return false;
  const int logical_page = col / p.page_size;
  if (logical_page >= p.table_width) return false;
  const int physical = p.page_table[table_req_base + logical_page];
  return physical >= 0 && physical < p.num_blocks;
}

template <int QFmt, int KVFmt>
__device__ __forceinline__ void paged_mqa_logits_tensor_body(const LogitsParams& p,
                                                             uint8_t* smem_raw) {
  constexpr bool kUseBf16Mma = (QFmt == 2 || KVFmt == 2);
  const int request = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  int max_visible = 0;
  const int row_base = request * p.decode_query_len;
  for (int qr = 0; qr < p.decode_query_len; ++qr) {
    const int v = p.visible[row_base + qr];
    if (v > max_visible) max_visible = v;
  }
  if (max_visible > p.columns) max_visible = p.columns;

  uint8_t* ksm = smem_raw + warp * kIndexerWarpSmemBytes;
  const int64_t table_req_base = static_cast<int64_t>(request) * p.table_stride_req;

  // Grid-stride over column tiles so a wider logits workspace can exceed the
  // grid.y limit while still covering every column.
  for (int tile = blockIdx.y; tile < p.num_tiles; tile += gridDim.y) {
    const int col_base = tile * kIndexerTileCols + warp * kIndexerWarpCols;
    if (col_base >= max_visible) break;

    // Load 16 key rows (16B chunks): 16 rows x 16 chunks = 256 chunks / 32 lanes.
#pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
      const int idx = lane + iter * 32;
      const int r = idx >> 4;
      const int c = idx & 15;
      const int col = col_base + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (col < max_visible) {
        const int logical_page = col / p.page_size;
        const int page_off = col - logical_page * p.page_size;
        if (logical_page < p.table_width) {
          const int physical = p.page_table[table_req_base + logical_page];
          if (physical >= 0 && physical < p.num_blocks) {
            const uint8_t* src = p.k_cache + static_cast<int64_t>(physical) * p.k_stride_block +
                                 static_cast<int64_t>(page_off) * p.k_stride_token + c * 16;
            val = *reinterpret_cast<const uint4*>(src);
          }
        }
      }
      *reinterpret_cast<uint4*>(ksm + r * kIndexerRowStride * 2 + c * 16) = val;
    }
    __syncwarp();

    for (int qr = 0; qr < p.decode_query_len; ++qr) {
      const int row = row_base + qr;
      const int visible = p.visible[row];
      int width = min(visible, p.columns);
      if (width > max_visible) width = max_visible;
      if (col_base >= width) continue;

      float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const uint8_t* q_row = p.q + static_cast<int64_t>(row) * p.q_stride_row;
      // K=16 MMA, A = 16 key-token rows, B = up to 8 query heads. Targets
      // without native K=16 half MMA use the two-m16n8k8 fallback in
      // mma_m16n8k16_half with the same layout.
      uint2 bq[8];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        uint2 q4 = make_uint2(0u, 0u);
        if (g < p.num_heads) {
          const uint8_t* ptr = q_row + static_cast<int64_t>(g) * p.q_stride_head;
          const int dim = indexer_qk_dim_k16(s, t);
          if constexpr (QFmt == 0) {
            // q only guarantees 4-byte alignment; load two half2 words.
            q4.x = *reinterpret_cast<const uint32_t*>(ptr + dim * 2);
            q4.y = *reinterpret_cast<const uint32_t*>(ptr + dim * 2 + 4);
          } else if constexpr (QFmt == 1) {
            q4 = dequant_e4m3x4(*reinterpret_cast<const uint32_t*>(ptr + dim));
            if constexpr (kUseBf16Mma) q4 = half4_bits_to_bf16x4(q4);
          } else {
            q4.x = *reinterpret_cast<const uint32_t*>(ptr + dim * 2);
            q4.y = *reinterpret_cast<const uint32_t*>(ptr + dim * 2 + 4);
          }
        }
        bq[s] = q4;
      }
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int dim = indexer_qk_dim_k16(s, t);
        const int off = g * kIndexerRowStride * 2 + dim * 2;
        const uint2 klo = *reinterpret_cast<const uint2*>(ksm + off);
        const uint2 khi = *reinterpret_cast<const uint2*>(ksm + off + 8 * kIndexerRowStride * 2);
        if constexpr (kUseBf16Mma) {
          mma_m16n8k16_bf16(sc, klo.x, khi.x, klo.y, khi.y, bq[s].x, bq[s].y);
        } else {
          mma_m16n8k16_half(sc, klo.x, khi.x, klo.y, khi.y, bq[s].x, bq[s].y);
        }
      }
      const int head0 = 2 * t;
      const int head1 = head0 + 1;
      const float s0 = (head0 < p.num_heads) ? relu_propagate_nan(sc[0]) : 0.0f;
      const float s1 = (head1 < p.num_heads) ? relu_propagate_nan(sc[1]) : 0.0f;
      const float s2 = (head0 < p.num_heads) ? relu_propagate_nan(sc[2]) : 0.0f;
      const float s3 = (head1 < p.num_heads) ? relu_propagate_nan(sc[3]) : 0.0f;
      float r0 = s0 + s1;
      float r1 = s2 + s3;
      r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
      r0 += __shfl_xor_sync(0xffffffffu, r0, 2);
      r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
      r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
      if (t == 0) {
        const int col0 = col_base + g;
        const int col1 = col_base + g + 8;
        const int64_t log_row = static_cast<int64_t>(row) * p.logits_stride_row;
        if (col0 < width) {
          p.logits[log_row + col0] = indexer_column_valid(p, table_req_base, col0) ? r0 : 0.0f;
        }
        if (col1 < width) {
          p.logits[log_row + col1] = indexer_column_valid(p, table_req_base, col1) ? r1 : 0.0f;
        }
      }
    }
    __syncwarp();
  }
}

// Scalar CUDA-core MQA logits fallback for bfloat16 calls (including FP8
// operands) on targets without native BF16 MMA. One thread owns one compressed
// column; the block stages a 64-column K tile in the same shared-memory layout
// as the tensor-core kernel.
template <int QFmt, int KVFmt>
__device__ __forceinline__ void paged_mqa_logits_scalar_body(const LogitsParams& p,
                                                             uint8_t* smem_raw) {
  constexpr int kRowBytes = kIndexerRowStride * 2;  // 272 bytes, 16B aligned
  const int request = blockIdx.x;
  const int tid = threadIdx.x;

  int max_visible = 0;
  const int row_base = request * p.decode_query_len;
  for (int qr = 0; qr < p.decode_query_len; ++qr) {
    const int v = p.visible[row_base + qr];
    if (v > max_visible) max_visible = v;
  }
  if (max_visible > p.columns) max_visible = p.columns;

  const int64_t table_req_base = static_cast<int64_t>(request) * p.table_stride_req;
  constexpr int kChunksPerRow = kIndexerHeadDim * 2 / 16;  // 16
  constexpr int kTotalChunks = kIndexerTileCols * kChunksPerRow;

  // Grid-stride over column tiles so a wider logits workspace can exceed the
  // grid.y limit while still covering every column.
  for (int tile = blockIdx.y; tile < p.num_tiles; tile += gridDim.y) {
    const int col_base = tile * kIndexerTileCols;
    if (col_base >= max_visible) break;
#pragma unroll
    for (int idx = tid; idx < kTotalChunks; idx += kThreads) {
      const int r = idx >> 4;
      const int c = idx & 15;
      const int col = col_base + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (col < max_visible) {
        const int logical_page = col / p.page_size;
        const int page_off = col - logical_page * p.page_size;
        if (logical_page < p.table_width) {
          const int physical = p.page_table[table_req_base + logical_page];
          if (physical >= 0 && physical < p.num_blocks) {
            const uint8_t* src = p.k_cache + static_cast<int64_t>(physical) * p.k_stride_block +
                                 static_cast<int64_t>(page_off) * p.k_stride_token + c * 16;
            val = *reinterpret_cast<const uint4*>(src);
          }
        }
      }
      *reinterpret_cast<uint4*>(smem_raw + r * kRowBytes + c * 16) = val;
    }
    __syncthreads();

    if (tid < kIndexerTileCols) {
      const int col = col_base + tid;
      const bool col_valid = indexer_column_valid(p, table_req_base, col);
      const uint8_t* krow = smem_raw + tid * kRowBytes;
      for (int qr = 0; qr < p.decode_query_len; ++qr) {
        const int row = row_base + qr;
        const int visible = p.visible[row];
        int width = min(visible, p.columns);
        if (width > max_visible) width = max_visible;
        if (col >= width) continue;
        const uint8_t* q_row = p.q + static_cast<int64_t>(row) * p.q_stride_row;
        float score = 0.0f;
        for (int h = 0; h < p.num_heads; ++h) {
          const uint8_t* qrow = q_row + static_cast<int64_t>(h) * p.q_stride_head;
          float dot = 0.0f;
#pragma unroll 4
          for (int d = 0; d < kIndexerHeadDim; ++d) {
            dot += scalar_load_elem<QFmt>(qrow, d) * scalar_load_elem<KVFmt>(krow, d);
          }
          score += relu_propagate_nan(dot);
        }
        p.logits[static_cast<int64_t>(row) * p.logits_stride_row + col] = col_valid ? score : 0.0f;
      }
    }
    __syncthreads();
  }
}

template <int QFmt, int KVFmt, bool kForceScalar = false>
__global__ void __launch_bounds__(kThreads) paged_mqa_logits_kernel(const LogitsParams p) {
  static_assert(qsa_kv_formats_compatible(QFmt, KVFmt),
                "QSA native indexer received an unsupported format combination");
  extern __shared__ __align__(16) uint8_t smem_raw[];
  constexpr bool kNeedsBf16Mma = (QFmt == 2 || KVFmt == 2);
#if defined(__CUDA_ARCH__)
  constexpr bool kHasNativeBf16Mma = __CUDA_ARCH__ >= 800;
#else
  constexpr bool kHasNativeBf16Mma = true;
#endif
  if constexpr (kForceScalar || (kNeedsBf16Mma && !kHasNativeBf16Mma)) {
    paged_mqa_logits_scalar_body<QFmt, KVFmt>(p, smem_raw);
  } else {
    paged_mqa_logits_tensor_body<QFmt, KVFmt>(p, smem_raw);
  }
}

// ---------------------------------------------------------------------------
// QSA prefill indexer MQA scoring kernel: logits[row, col] = sum_h relu(q[row,h]·k[col])
// for packed prefill rows, bounded chunks of the logits workspace, and
// variable visible-column prefixes per row. k_cache is FP16
// [blocks, page_size, 1, 128]. One CTA covers one request, up to 64 query rows
// and 64 compressed columns; 8 warps share the 64-column K tile and each warp
// consumes a different subset of query rows for tensor-core reuse.
// ---------------------------------------------------------------------------

constexpr int kIndexerPrefillTileCols = 64;
constexpr int kIndexerPrefillTileRows = 64;
constexpr int kIndexerPrefillWarps = 8;
constexpr int kIndexerPrefillThreads = kIndexerPrefillWarps * 32;
constexpr int kIndexerPrefillSmemBytes =
    kIndexerPrefillTileCols * kIndexerRowStride * 2 +
    (kIndexerPrefillTileRows + 1) * static_cast<int>(sizeof(int));

struct PrefillLogitsParams {
  const uint8_t* q;
  const uint8_t* k_cache;
  const int32_t* page_table;
  const int32_t* query_start_loc;
  const int32_t* visible;
  float* logits;
  int64_t q_stride_row;
  int64_t q_stride_head;
  int64_t k_stride_block;
  int64_t k_stride_token;
  int64_t table_stride_req;
  int64_t logits_stride_row;
  int num_requests;
  int num_heads;
  int page_size;
  int table_width;
  int columns;
  int logits_width;
  int num_blocks;
  int max_query_len;
  int query_offset;
  int num_queries;
};

template <int QFmt, int KVFmt>
__device__ __forceinline__ void paged_mqa_prefill_logits_tensor_body(const PrefillLogitsParams& p,
                                                                     uint8_t* smem_raw) {
  constexpr int kRowBytes = kIndexerRowStride * 2;  // 272 bytes, 16B aligned
  constexpr bool kUseBf16Mma = (QFmt == 2 || KVFmt == 2);
  uint8_t* ksm = smem_raw;
  int* s_width = reinterpret_cast<int*>(smem_raw + kIndexerPrefillTileCols * kRowBytes);
  int* s_max_visible = s_width + kIndexerPrefillTileRows;

  const int request = blockIdx.x;
  const int query_base = p.query_start_loc[0];
  const int req_start = max(p.query_start_loc[request] - query_base, p.query_offset);
  const int req_end =
      min(p.query_start_loc[request + 1] - query_base, p.query_offset + p.num_queries);
  const int tid = threadIdx.x;
  const int64_t table_req_base = static_cast<int64_t>(request) * p.table_stride_req;
  constexpr int kChunksPerRow = kIndexerHeadDim * 2 / 16;  // 16
  constexpr int kTotalChunks = kIndexerPrefillTileCols * kChunksPerRow;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int max_cols = min(p.columns, p.logits_width);
  const int num_col_tiles = static_cast<int>(
      (static_cast<int64_t>(max_cols) + kIndexerPrefillTileCols - 1) / kIndexerPrefillTileCols);

  // Grid-stride over column tiles so a wider logits workspace can exceed the
  // grid.z limit while still covering every column.
  for (int col_tile = blockIdx.z; col_tile < num_col_tiles; col_tile += gridDim.z) {
    const int col_base = col_tile * kIndexerPrefillTileCols;

    // Grid-stride over row tiles so a max_query_len smaller than the actual
    // request length still covers every row of the chunk.
    for (int row_tile = blockIdx.y;; row_tile += gridDim.y) {
      const int row_start = req_start + row_tile * kIndexerPrefillTileRows;
      if (row_start >= req_end) break;
      const int tile_rows = min(kIndexerPrefillTileRows, req_end - row_start);

      if (tid < kIndexerPrefillTileRows) {
        int width = 0;
        if (tid < tile_rows) {
          width = p.visible[row_start + tid];
          width = max(width, 0);
          if (width > p.columns) width = p.columns;
          if (width > p.logits_width) width = p.logits_width;
        }
        s_width[tid] = width;
      }
      __syncthreads();
      if (tid == 0) {
        int max_visible = 0;
#pragma unroll
        for (int i = 0; i < kIndexerPrefillTileRows; ++i) {
          const int width = s_width[i];
          if (width > max_visible) max_visible = width;
        }
        s_max_visible[0] = max_visible;
      }
      __syncthreads();
      const int max_visible = s_max_visible[0];

      if (col_base < max_visible) {
        // Load 64 compressed key rows (16 uint4 chunks each) into shared memory.
#pragma unroll
        for (int idx = tid; idx < kTotalChunks; idx += kIndexerPrefillThreads) {
          const int r = idx >> 4;
          const int c = idx & 15;
          const int col = col_base + r;
          uint4 val = make_uint4(0u, 0u, 0u, 0u);
          if (col < max_visible) {
            const int logical_page = col / p.page_size;
            const int page_off = col - logical_page * p.page_size;
            if (logical_page < p.table_width) {
              const int physical = p.page_table[table_req_base + logical_page];
              if (physical >= 0 && physical < p.num_blocks) {
                const uint8_t* src = p.k_cache + static_cast<int64_t>(physical) * p.k_stride_block +
                                     static_cast<int64_t>(page_off) * p.k_stride_token + c * 16;
                val = *reinterpret_cast<const uint4*>(src);
              }
            }
          }
          *reinterpret_cast<uint4*>(ksm + r * kRowBytes + c * 16) = val;
        }
        __syncthreads();

        for (int rr = warp; rr < tile_rows; rr += kIndexerPrefillWarps) {
          const int width = s_width[rr];
          if (width <= col_base) continue;
          const int abs_row = row_start + rr;
          const int logit_row = abs_row - p.query_offset;
          float* log_row = p.logits + static_cast<int64_t>(logit_row) * p.logits_stride_row;
          const uint8_t* q_row = p.q + static_cast<int64_t>(abs_row) * p.q_stride_row;

          uint2 bq[8];
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            uint2 q4 = make_uint2(0u, 0u);
            if (g < p.num_heads) {
              const uint8_t* ptr = q_row + static_cast<int64_t>(g) * p.q_stride_head;
              const int dim = indexer_qk_dim_k16(s, t);
              if constexpr (QFmt == 0) {
                q4.x = *reinterpret_cast<const uint32_t*>(ptr + dim * 2);
                q4.y = *reinterpret_cast<const uint32_t*>(ptr + dim * 2 + 4);
              } else if constexpr (QFmt == 1) {
                q4 = dequant_e4m3x4(*reinterpret_cast<const uint32_t*>(ptr + dim));
                if constexpr (kUseBf16Mma) q4 = half4_bits_to_bf16x4(q4);
              } else {
                q4.x = *reinterpret_cast<const uint32_t*>(ptr + dim * 2);
                q4.y = *reinterpret_cast<const uint32_t*>(ptr + dim * 2 + 4);
              }
            }
            bq[s] = q4;
          }

          // Four independent accumulator chains (16 keys each) expose MMA ILP.
          float sc[4][4] = {{0.0f}};
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            const int dim = indexer_qk_dim_k16(s, t);
            const uint32_t b0 = bq[s].x;
            const uint32_t b1 = bq[s].y;
#pragma unroll
            for (int gg = 0; gg < 4; ++gg) {
              const int off = (gg * 16 + g) * kRowBytes + dim * 2;
              const uint2 klo = *reinterpret_cast<const uint2*>(ksm + off);
              const uint2 khi = *reinterpret_cast<const uint2*>(ksm + off + 8 * kRowBytes);
              if constexpr (kUseBf16Mma) {
                mma_m16n8k16_bf16(sc[gg], klo.x, khi.x, klo.y, khi.y, b0, b1);
              } else {
                mma_m16n8k16_half(sc[gg], klo.x, khi.x, klo.y, khi.y, b0, b1);
              }
            }
          }
#pragma unroll
          for (int gg = 0; gg < 4; ++gg) {
            const int head0 = 2 * t;
            const int head1 = head0 + 1;
            const float s0 = (head0 < p.num_heads) ? relu_propagate_nan(sc[gg][0]) : 0.0f;
            const float s1 = (head1 < p.num_heads) ? relu_propagate_nan(sc[gg][1]) : 0.0f;
            const float s2 = (head0 < p.num_heads) ? relu_propagate_nan(sc[gg][2]) : 0.0f;
            const float s3 = (head1 < p.num_heads) ? relu_propagate_nan(sc[gg][3]) : 0.0f;
            float r0 = s0 + s1;
            float r1 = s2 + s3;
            r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
            r0 += __shfl_xor_sync(0xffffffffu, r0, 2);
            r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
            r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
            if (t == 0) {
              const int col0 = col_base + gg * 16 + g;
              const int col1 = col0 + 8;
              if (col0 < width) {
                log_row[col0] = indexer_column_valid(p, table_req_base, col0) ? r0 : 0.0f;
              }
              if (col1 < width) {
                log_row[col1] = indexer_column_valid(p, table_req_base, col1) ? r1 : 0.0f;
              }
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// Scalar CUDA-core packed-prefill MQA logits fallback for bfloat16 calls
// (including FP8 operands) on targets without native BF16 MMA. Four threads cooperate per
// compressed column, each owning every fourth query row in the tile.
template <int QFmt, int KVFmt>
__device__ __forceinline__ void paged_mqa_prefill_logits_scalar_body(const PrefillLogitsParams& p,
                                                                     uint8_t* smem_raw) {
  constexpr int kRowBytes = kIndexerRowStride * 2;  // 272 bytes, 16B aligned
  constexpr int kRowGroups = kIndexerPrefillThreads / kIndexerPrefillTileCols;
  int* s_width = reinterpret_cast<int*>(smem_raw + kIndexerPrefillTileCols * kRowBytes);
  int* s_max_visible = s_width + kIndexerPrefillTileRows;

  const int request = blockIdx.x;
  const int query_base = p.query_start_loc[0];
  const int req_start = max(p.query_start_loc[request] - query_base, p.query_offset);
  const int req_end =
      min(p.query_start_loc[request + 1] - query_base, p.query_offset + p.num_queries);
  const int tid = threadIdx.x;
  const int64_t table_req_base = static_cast<int64_t>(request) * p.table_stride_req;
  constexpr int kChunksPerRow = kIndexerHeadDim * 2 / 16;  // 16
  constexpr int kTotalChunks = kIndexerPrefillTileCols * kChunksPerRow;
  const int col_local = tid & (kIndexerPrefillTileCols - 1);
  const int row_group = tid >> 6;
  const uint8_t* krow = smem_raw + col_local * kRowBytes;
  const int max_cols = min(p.columns, p.logits_width);
  const int num_col_tiles = static_cast<int>(
      (static_cast<int64_t>(max_cols) + kIndexerPrefillTileCols - 1) / kIndexerPrefillTileCols);

  // Grid-stride over column tiles so a wider logits workspace can exceed the
  // grid.z limit while still covering every column.
  for (int col_tile = blockIdx.z; col_tile < num_col_tiles; col_tile += gridDim.z) {
    const int col_base = col_tile * kIndexerPrefillTileCols;
    const int col = col_base + col_local;
    const bool col_active = (col < p.columns && col < p.logits_width);
    const bool col_valid = col_active && indexer_column_valid(p, table_req_base, col);

    // Grid-stride over row tiles so a max_query_len smaller than the actual
    // request length still covers every row of the chunk.
    for (int row_tile = blockIdx.y;; row_tile += gridDim.y) {
      const int row_start = req_start + row_tile * kIndexerPrefillTileRows;
      if (row_start >= req_end) break;
      const int tile_rows = min(kIndexerPrefillTileRows, req_end - row_start);

      if (tid < kIndexerPrefillTileRows) {
        int width = 0;
        if (tid < tile_rows) {
          width = p.visible[row_start + tid];
          width = max(width, 0);
          if (width > p.columns) width = p.columns;
          if (width > p.logits_width) width = p.logits_width;
        }
        s_width[tid] = width;
      }
      __syncthreads();
      if (tid == 0) {
        int max_visible = 0;
#pragma unroll
        for (int i = 0; i < kIndexerPrefillTileRows; ++i) {
          const int width = s_width[i];
          if (width > max_visible) max_visible = width;
        }
        s_max_visible[0] = max_visible;
      }
      __syncthreads();
      const int max_visible = s_max_visible[0];

      if (col_base < max_visible) {
#pragma unroll
        for (int idx = tid; idx < kTotalChunks; idx += kIndexerPrefillThreads) {
          const int r = idx >> 4;
          const int c = idx & 15;
          const int col_idx = col_base + r;
          uint4 val = make_uint4(0u, 0u, 0u, 0u);
          if (col_idx < max_visible) {
            const int logical_page = col_idx / p.page_size;
            const int page_off = col_idx - logical_page * p.page_size;
            if (logical_page < p.table_width) {
              const int physical = p.page_table[table_req_base + logical_page];
              if (physical >= 0 && physical < p.num_blocks) {
                const uint8_t* src = p.k_cache + static_cast<int64_t>(physical) * p.k_stride_block +
                                     static_cast<int64_t>(page_off) * p.k_stride_token + c * 16;
                val = *reinterpret_cast<const uint4*>(src);
              }
            }
          }
          *reinterpret_cast<uint4*>(smem_raw + r * kRowBytes + c * 16) = val;
        }
        __syncthreads();

        if (col_active) {
          for (int rr = row_group; rr < tile_rows; rr += kRowGroups) {
            const int width = s_width[rr];
            if (col >= width) continue;
            const int abs_row = row_start + rr;
            const int logit_row = abs_row - p.query_offset;
            float* log_row = p.logits + static_cast<int64_t>(logit_row) * p.logits_stride_row;
            const uint8_t* q_row = p.q + static_cast<int64_t>(abs_row) * p.q_stride_row;
            float score = 0.0f;
            for (int h = 0; h < p.num_heads; ++h) {
              const uint8_t* qrow = q_row + static_cast<int64_t>(h) * p.q_stride_head;
              float dot = 0.0f;
#pragma unroll 4
              for (int d = 0; d < kIndexerHeadDim; ++d) {
                dot += scalar_load_elem<QFmt>(qrow, d) * scalar_load_elem<KVFmt>(krow, d);
              }
              score += relu_propagate_nan(dot);
            }
            log_row[col] = col_valid ? score : 0.0f;
          }
        }
      }
      __syncthreads();
    }
  }
}

template <int QFmt, int KVFmt, bool kForceScalar = false>
__global__ void __launch_bounds__(kIndexerPrefillThreads)
    paged_mqa_prefill_logits_kernel(const PrefillLogitsParams p) {
  static_assert(qsa_kv_formats_compatible(QFmt, KVFmt),
                "QSA native prefill indexer received an unsupported format combination");
  extern __shared__ __align__(16) uint8_t smem_raw[];
  constexpr bool kNeedsBf16Mma = (QFmt == 2 || KVFmt == 2);
#if defined(__CUDA_ARCH__)
  constexpr bool kHasNativeBf16Mma = __CUDA_ARCH__ >= 800;
#else
  constexpr bool kHasNativeBf16Mma = true;
#endif
  if constexpr (kForceScalar || (kNeedsBf16Mma && !kHasNativeBf16Mma)) {
    paged_mqa_prefill_logits_scalar_body<QFmt, KVFmt>(p, smem_raw);
  } else {
    paged_mqa_prefill_logits_tensor_body<QFmt, KVFmt>(p, smem_raw);
  }
}

// Host-side launch helpers (implemented in qsa_native.cu).
cudaError_t LaunchSparsePagedAttention(const AttnParams& p, int q_format, int kv_format,
                                       int out_format, cudaStream_t stream,
                                       bool force_scalar = false);
cudaError_t LaunchPagedMqaLogits(const LogitsParams& p, int q_format, int kv_format,
                                 cudaStream_t stream, bool force_scalar = false);
cudaError_t LaunchPagedMqaPrefillLogits(const PrefillLogitsParams& p, int q_format, int kv_format,
                                        cudaStream_t stream, bool force_scalar = false);

}  // namespace qsa_native
}  // namespace flashinfer
