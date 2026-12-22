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
#ifndef FLASHINFER_ATTENTION_QSA_SPARSE_PAGED_CUH_
#define FLASHINFER_ATTENTION_QSA_SPARSE_PAGED_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <flashinfer/cp_async.cuh>
#include <flashinfer/math.cuh>
#include <flashinfer/mma.cuh>
#include <flashinfer/utils.cuh>
#include <flashinfer/vec_dtypes.cuh>
#include <type_traits>
#include <utility>

namespace flashinfer {
namespace qsa_sparse_paged {

// Sparse paged GQA attention over an NVFP4, FP8-e4m3 or BF16 KV cache (head_dim 256), with the
// semantics of vLLM's Triton qsa_sparse_paged_attention: one CTA per (row, KV head, split) walks
// tiles of the row's selection, the attention output is rounded to BF16 before the FP32 output
// gate, and split selections are merged through their log2-domain LSE.
//
// Within a tile, QK splits tokens across the four warps (warp w scores its tokens over all 256
// dims) and PV splits dims (warp w accumulates 64 output dims over all tokens), so a warp holds a
// 16x64 FP32 accumulator rather than 16x256. Each warp copies its own QK tokens' K and V rows, so
// it only waits for its own K copies; V and the softmax exchange share two CTA barriers per tile.
// Lane l of a warp owns that warp's token l: it reads the selection three tiles ahead and the
// block table two tiles ahead, so the copies never wait on index or page lookups.
//
// QK takes BF16 operands; K is decoded exactly to BF16 (E2M1 times its E4M3 block scale, or
// E4M3). PV takes BF16 operands for NVFP4 and BF16, which keeps small probabilities normal, and
// FP16 operands for FP8 like the Triton kernel. Both accumulate in FP32. K is decoded straight
// into MMA B fragments; a dot product and an output column do not care about the order of dims,
// so both are permuted (see qk_dim):
//  * QK: quad lane t only touches dims [64t, 64t + 64) of a token, and Q is staged with the same
//    permutation, already in A-fragment order. FP8 and BF16 rotate each lane's 16-byte reads so
//    the four lanes of a token hit different banks.
//  * PV: column n of warp w's n8 tile i is physical dim 64w + 8n + i, so a lane reads one dim
//    group per token, and its output dims per row end up contiguous: [64w + 16t, +16).
// Row strides of 144 (NVFP4) and 272 (FP8) bytes keep both read patterns free of bank conflicts.
// BF16 rows are unpadded 512 bytes and store 16-byte chunk c of stage token r at c ^ (r % 8)
// instead, so three BF16 CTAs fit in the 228 KB of an SM90 SM.

enum class KvFormat { kNVFP4, kFP8, kBF16 };

constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kNumWarps = 4;
constexpr uint32_t kNumThreads = kNumWarps * 32;
// Merge warps at most, kMergeDepth splits each: NVFP4 merges up to 64 splits in one pass, BF16
// and FP8 up to 128.
template <KvFormat F>
constexpr uint32_t kMergeWarps = F == KvFormat::kNVFP4 ? 8 : 16;
constexpr int kMergeDepth = 8;            // splits in flight per merge warp
constexpr float kMaskedScore = -1.0e20f;  // the Triton kernel's sentinel

template <KvFormat F>
struct KvTraits;
template <>
struct KvTraits<KvFormat::kNVFP4> {
  static constexpr uint32_t kChunks = kHeadDim / 32 + 1;  // 16-byte copies: E2M1 data, scales
  static constexpr uint32_t kRowBytes = 16 * kChunks;
  static constexpr uint32_t kTileTokens = 64;
  using PvType = nv_bfloat16;
};
template <>
struct KvTraits<KvFormat::kFP8> {
  static constexpr uint32_t kChunks = kHeadDim / 16;
  static constexpr uint32_t kRowBytes = 16 * kChunks + 16;
  static constexpr uint32_t kTileTokens = 64;
  using PvType = half;
};
template <>
struct KvTraits<KvFormat::kBF16> {
  static constexpr uint32_t kChunks = kHeadDim / 8;
  static constexpr uint32_t kRowBytes = 16 * kChunks;
  // Two 64-token stages would exceed the shared memory of SM86, SM89 and SM12x.
  static constexpr uint32_t kTileTokens = 32;
  using PvType = nv_bfloat16;
};

struct Params {
  const nv_bfloat16* q;
  const uint8_t* k_data;
  const uint8_t* v_data;
  const uint8_t* k_sf;  // NVFP4 only
  const uint8_t* v_sf;
  const int32_t* indices;
  const int32_t* seq_lens;  // Optional logical token bound per row, no count column.
  const int32_t* block_table;
  const int32_t* token_to_req;
  const nv_bfloat16* gate;  // contiguous [num_rows, num_qo_heads, kHeadDim]
  nv_bfloat16* out;
  float* partial_out;  // [num_splits, num_rows, num_qo_heads, kHeadDim], split > 1 only
  float* partial_lse;  // [num_splits, num_rows, num_qo_heads], split > 1 only
  int64_t q_stride_row, q_stride_head;
  int64_t data_stride_block, data_stride_token, data_stride_head;  // bytes, shared by K and V
  int64_t sf_stride_block, sf_stride_token, sf_stride_head;        // bytes, shared by K and V
  int64_t indices_stride_row, table_stride_req;
  int64_t out_stride_row, out_stride_head;
  float score_scale;   // log2(e) / sqrt(head_dim) * K scale
  float output_scale;  // V scale
  int32_t num_rows, num_requests, num_blocks, page_size, table_width;
  int32_t topk, group_size, num_qo_heads, num_tiles, num_splits;
};

// The fields of Params the merge reads. Its launch takes them alone, so each merge CTA reads its
// arguments from fewer constant-cache lines than the attention kernel's parameters span.
struct MergeParams {
  const nv_bfloat16* gate;
  nv_bfloat16* out;
  float* partial_out;
  float* partial_lse;
  int64_t out_stride_row, out_stride_head;
  int32_t num_rows, num_qo_heads, num_splits;
};

template <KvFormat F>
struct SharedStorage {
  using Traits = KvTraits<F>;
  alignas(16) uint8_t k[2][Traits::kTileTokens][Traits::kRowBytes];  // [stage][token]
  alignas(16) uint8_t v[2][Traits::kTileTokens][Traits::kRowBytes];
  alignas(16) uint4 q[kHeadDim / 16][32];             // Q A fragments by k-step and lane
  alignas(16) uint4 p[Traits::kTileTokens / 16][32];  // P A fragments by k-step and lane
  float row_max[kNumWarps][16];
  float row_sum[kNumWarps][16];
};

// First of the four physical dims that quad lane t feeds k-step s of the QK MMA.
template <KvFormat F>
__device__ __forceinline__ uint32_t qk_dim(uint32_t s, uint32_t t) {
  if constexpr (F == KvFormat::kNVFP4) {
    return 64 * t + 4 * s;
  } else if constexpr (F == KvFormat::kFP8) {
    return 64 * t + 16 * ((s / 4 + 2 * (t / 2)) % 4) + 4 * (s % 4);
  } else {
    return 64 * t + 8 * ((s / 2 + 2 * t) % 8) + 4 * (s % 2);
  }
}

// Byte offset of 16-byte chunk c in a K/V row of stage token r. Only r % 8 matters, so a
// warp-local token index works too: each warp owns whole 8-token groups.
template <KvFormat F>
__device__ __forceinline__ uint32_t chunk_offset(uint32_t c, uint32_t r) {
  return 16 * (F == KvFormat::kBF16 ? c ^ (r % 8) : c);
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

// Broadcast 16-bit element i (0..3) of a decoded uint2 to both halves of a 16x2 register.
__device__ __forceinline__ uint32_t broadcast16(uint2 v, uint32_t i) {
  return __byte_perm(i < 2 ? v.x : v.y, 0u, i % 2 ? 0x3232u : 0x1010u);
}

__device__ __forceinline__ float sigmoid(float x) {
  return math::ptx_rcp(1.f + math::ptx_exp2(-x * math::log2e));
}

template <typename T>
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  if constexpr (std::is_same_v<T, half>) {
    __half2 r = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&r);
  } else {
    __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&r);
  }
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float* c, const uint4& a, uint32_t b0,
                                                  uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// Copy this warp's rows of one tile (K or V). Lane l holds the byte offset of token l and bit l
// of `valid` says whether it exists; invalid rows are zero-filled, never read: a masked score
// times a non-finite row would still poison the accumulator.
template <KvFormat F>
__device__ __forceinline__ void copy_rows(uint8_t* rows, const uint8_t* data, const uint8_t* sf,
                                          int64_t data_offset, int64_t sf_offset, uint32_t valid,
                                          uint32_t lane) {
  using Traits = KvTraits<F>;
  constexpr uint32_t kCopies = Traits::kTileTokens / kNumWarps * Traits::kChunks;
#pragma unroll
  for (uint32_t e0 = 0; e0 < kCopies; e0 += 32) {
    const uint32_t e = e0 + lane, token = e / Traits::kChunks, chunk = e % Traits::kChunks;
    const uint8_t* src = data + __shfl_sync(0xffffffffu, data_offset, token) + 16 * chunk;
    if constexpr (F == KvFormat::kNVFP4) {
      const int64_t token_sf = __shfl_sync(0xffffffffu, sf_offset, token);
      if (chunk == Traits::kChunks - 1) src = sf + token_sf;
    }
    if (kCopies % 32 == 0 || e < kCopies) {
      cp_async::pred_load_128b<cp_async::PrefetchMode::kNoPrefetch,
                               cp_async::SharedMemFillMode::kFillZero>(
          rows + token * Traits::kRowBytes + chunk_offset<F>(chunk, token), src,
          (valid >> token) & 1u);
    }
  }
}

// NVFP4 copy sources of one tile: lane l copies 16-byte column l % 8 of warp tokens l / 8 + 4i,
// and lanes below 16 the scales of token l. Gathered once per tile, shared by K and V.
struct Nvfp4Sources {
  int64_t data[4];
  int64_t sf;
  uint32_t valid;  // bit i: data[i], bit 4: sf
};

__device__ __forceinline__ Nvfp4Sources gather_nvfp4(int64_t data_offset, int64_t sf_offset,
                                                     uint32_t valid, uint32_t lane) {
  Nvfp4Sources s;
  s.valid = 0;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t token = lane / 8 + 4 * i;
    s.data[i] = __shfl_sync(0xffffffffu, data_offset, token) + 16 * (lane % 8);
    s.valid |= ((valid >> token) & 1u) << i;
  }
  s.sf = __shfl_sync(0xffffffffu, sf_offset, lane % 16);
  s.valid |= (lane < 16 ? (valid >> lane) & 1u : 0u) << 4;
  return s;
}

// cp.async of 16 bytes, zero-filled when !pred, with the L2 evict-first policy: KV rows are read
// once.
__device__ __forceinline__ void pred_load_128b_evict_first(void* smem, const void* gmem,
                                                           bool pred) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (__CUDACC_VER_MAJOR__ < 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ < 4))
  // ptxas before CUDA 13.4 miscompiles cp.async with a cache policy on SM12x (illegal
  // instruction at runtime), so these builds drop the hint.
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem),
               "r"(pred ? 16 : 0));
#else
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst),
               "l"(gmem), "r"(pred ? 16 : 0), "l"(0x12F0000000000000ull));
#endif
}

__device__ __forceinline__ void copy_nvfp4(uint8_t* rows, const uint8_t* data, const uint8_t* sf,
                                           const Nvfp4Sources& s, uint32_t lane) {
  constexpr uint32_t kRowBytes = KvTraits<KvFormat::kNVFP4>::kRowBytes;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    pred_load_128b_evict_first(rows + (lane / 8 + 4 * i) * kRowBytes + 16 * (lane % 8),
                               data + s.data[i], (s.valid >> i) & 1u);
  }
  if (lane < 16) {
    pred_load_128b_evict_first(rows + lane * kRowBytes + kHeadDim / 2, sf + s.sf,
                               (s.valid >> 4) & 1u);
  }
}

// E2M1 x8 to BF16 times 2^120, and E4M3 x4 block scales to BF16 times 2^-120: both exact, and so
// is their product, which skips the bias multiply of the E4M3 conversion.
// PRMT as written: nvcc refolds a __byte_perm chain on constants into one more op per eight codes.
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

__device__ __forceinline__ void e2m1x8_to_bf16x8_x2p120(uint32_t packed, uint32_t* d) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200 && \
    __CUDA_ARCH__ == 1200 &&                                                           \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
  // UE8M0 0xf7 encodes 2^120. This is paired with the existing
  // 2^-120 scale representation; no change to input quantization.
  asm("{ .reg .b8 b0,b1,b2,b3; .reg .b16 factor;\n"
      "  mov.b32 {b0,b1,b2,b3}, %4; mov.b16 factor, 0xf7f7;\n"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0, b0, factor;\n"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %1, b1, factor;\n"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %2, b2, factor;\n"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %3, b3, factor; }"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(packed));
#else
  constexpr uint32_t kHi0 = 0x7B7B7B00u, kHi1 = 0x7C7C7C7Cu;
  constexpr uint32_t kLo0 = 0xC0800000u, kLo1 = 0xC0804000u;
  const uint32_t mag = packed & 0x77777777u;
  const uint32_t mag_b = prmt(mag, mag, 0x3232u);
  uint32_t hi_a = prmt(kHi0, kHi1, mag);
  uint32_t hi_b = prmt(kHi0, kHi1, mag_b);
  const uint32_t lo_a = prmt(kLo0, kLo1, mag);
  const uint32_t lo_b = prmt(kLo0, kLo1, mag_b);
  hi_a |= prmt(packed << 4, packed, 0xD9C8u) & 0x80808080u;
  hi_b |= prmt(packed << 4, packed, 0xFBEAu) & 0x80808080u;
  d[0] = prmt(lo_a, hi_a, 0x5140u);
  d[1] = prmt(lo_a, hi_a, 0x7362u);
  d[2] = prmt(lo_b, hi_b, 0x5140u);
  d[3] = prmt(lo_b, hi_b, 0x7362u);
#endif
}

// The same decode with nibbles 0, 2 / 1, 3 / 4, 6 / 5, 7 paired: given two tokens' bytes
// interleaved, each output holds one dim of both tokens, a PV B half.
__device__ __forceinline__ void e2m1x8_pairs_to_bf16x8_x2p120(uint32_t packed, uint32_t* d) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200 && \
    __CUDA_ARCH__ == 1200 &&                                                           \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
  // Swap nibble 1 with 2 and 5 with 6 so the two tokens of a PV pair
  // occupy one byte. The MMA fragment order remains unchanged.
  const uint32_t flip = (packed ^ (packed >> 4)) & 0x00f000f0u;
  packed ^= flip ^ (flip << 4);
  // UE8M0 0xf7 encodes 2^120. This is paired with the existing
  // 2^-120 scale representation; no change to input quantization.
  asm("{ .reg .b8 b0,b1,b2,b3; .reg .b16 factor;\n"
      "  mov.b32 {b0,b1,b2,b3}, %4; mov.b16 factor, 0xf7f7;\n"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0, b0, factor;\n"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %1, b1, factor;\n"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %2, b2, factor;\n"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %3, b3, factor; }"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(packed));
#else
  constexpr uint32_t kHi0 = 0x7B7B7B00u, kHi1 = 0x7C7C7C7Cu;
  constexpr uint32_t kLo0 = 0xC0800000u, kLo1 = 0xC0804000u;
  const uint32_t mag = packed & 0x77777777u;
  const uint32_t mag_b = prmt(mag, mag, 0x3232u);
  uint32_t hi_a = prmt(kHi0, kHi1, mag);
  uint32_t hi_b = prmt(kHi0, kHi1, mag_b);
  const uint32_t lo_a = prmt(kLo0, kLo1, mag);
  const uint32_t lo_b = prmt(kLo0, kLo1, mag_b);
  hi_a |= prmt(packed << 4, packed, 0xD9C8u) & 0x80808080u;
  hi_b |= prmt(packed << 4, packed, 0xFBEAu) & 0x80808080u;
  d[0] = prmt(lo_a, hi_a, 0x6240u);
  d[1] = prmt(lo_a, hi_a, 0x7351u);
  d[2] = prmt(lo_b, hi_b, 0x6240u);
  d[3] = prmt(lo_b, hi_b, 0x7351u);
#endif
}

__device__ __forceinline__ uint2 e4m3x4_to_bf16x4_x2m120(uint32_t q) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200 && \
    __CUDA_ARCH__ == 1200 &&                                                           \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
  uint2 result;
  // UE8M0 0x07 encodes 2^-120. Preserve the paired subnormal scales.
  asm("{ .reg .b16 b0,b1,factor;\n"
      "  mov.b32 {b0,b1}, %2; mov.b16 factor, 0x0707;\n"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, b0, factor;\n"
      "  cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %1, b1, factor; }"
      : "=r"(result.x), "=r"(result.y)
      : "r"(q));
  return result;
#else
  q = __byte_perm(q, q, 0x1302u);
  return make_uint2((q & 0x80008000u) | ((q & 0x7F007F00u) >> 4),
                    ((q << 8) & 0x80008000u) | (((q << 8) & 0x7F007F00u) >> 4));
#endif
}

// Only the split-one, contiguous SM120 NVFP4 path uses a private K
// buffer per warp. The CTA synchronizes before the single V buffer is reused.
struct alignas(16) Sm120PrefillStorage {
  using Traits = KvTraits<KvFormat::kNVFP4>;
  alignas(16) uint8_t k[1][Traits::kTileTokens][Traits::kRowBytes];
  alignas(16) uint8_t v[1][Traits::kTileTokens][Traits::kRowBytes];
  uint4 q[6][32];
  uint4 p[Traits::kTileTokens / 16][32];
  // One aligned vector per head lets each warp read all four contributions
  // together. Reduce in warp order, as in the generic split-K implementation.
  static_assert(kNumWarps == 4);
  alignas(16) float row_max[16][kNumWarps];
  alignas(16) float row_sum[16][kNumWarps];
};
static_assert(sizeof(Sm120PrefillStorage) == 24064);

// Neighbouring queries often read the same selected KV blocks. Permit
// reuse in L1 in addition to L2. A masked slot is still zero-filled.
__device__ __forceinline__ void copy_slot_prefill(uint8_t* rows, const uint8_t* data,
                                                  const uint8_t* sf, const Nvfp4Sources& src,
                                                  uint32_t lane) {
  constexpr int kPitch = KvTraits<KvFormat::kNVFP4>::kRowBytes;
  auto copy = [](uint8_t* dst, const uint8_t* input, bool valid) {
    const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(input),
                 "r"(valid ? 16 : 0));
  };
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    copy(rows + (lane / 8 + 4 * i) * kPitch + 16 * (lane % 8), data + src.data[i],
         (src.valid >> (4 * i)) & 1u);
  }
  if (lane < 16) {
    copy(rows + lane * kPitch + kHeadDim / 2, sf + src.sf, (src.valid >> 16) & 1u);
  }
}

// Keep the launch bounds and the shared layout in sync.
template <int Splits>
constexpr bool kSm120CompactSlots = Splits == 1 || Splits == 13 || Splits == 33;

// Qwen slot tables on SM120. The caller checks all byte strides and alignment.
// SplitCount=0 means a dynamic number of decode splits. One split selects
// compact prefill storage. With 33 splits a CTA owns one tile and can use
// the same storage without double buffering. With 13 splits each CTA
// processes two or three tiles using the compact prefill pipeline.
template <int KvHeads, int SplitCount, bool packed, int TopK = 2051>
__device__ __forceinline__ void Sm120SlotImpl(const Params& p, const int group = 0,
                                              const int head0 = 0, const bool second = false) {
  constexpr auto F = KvFormat::kNVFP4;
  using Traits = KvTraits<F>;
  using PvType = typename Traits::PvType;
  constexpr uint32_t kTileTokens = Traits::kTileTokens, kRowBytes = Traits::kRowBytes;
  constexpr uint32_t kWarpTokens = kTileTokens / kNumWarps;  // QK tokens per warp: 16
  constexpr uint32_t kQkTiles = kWarpTokens / 8;             // n8 tiles per warp
  extern __shared__ __align__(16) uint8_t smem_buffer[];
  static_assert(TopK == 2051 || (TopK == 2054 && KvHeads == 2 && SplitCount == 13));
  constexpr bool kCompact = kSm120CompactSlots<SplitCount>;
  constexpr bool kAdvanceEarly = SplitCount == 1 || SplitCount == 4;
  using Storage = std::conditional_t<kCompact, Sm120PrefillStorage, SharedStorage<F>>;
  Storage& smem = *reinterpret_cast<Storage*>(smem_buffer);
  const int row = packed ? 4 * group + 3
                         : (SplitCount == 1 ? p.num_rows - 1 - int(blockIdx.y) : int(blockIdx.y));
  const int kv_head = blockIdx.x, split = blockIdx.z;
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int stride = SplitCount ? SplitCount : p.num_splits;
  const int64_t indices_row = int64_t(row) * p.indices_stride_row;

  // Lane l < kWarpTokens owns this warp's token l of every tile.
  const int owned_column = int(kWarpTokens * warp + lane);
  auto load_index = [&](int tile) {
    const int column = tile * int(kTileTokens) + owned_column;
    if constexpr (packed) return lane < kWarpTokens ? column : -1;
    return lane < kWarpTokens && tile < 33 && column < TopK ? p.indices[indices_row + column] : -1;
  };
  // Tiles past the row's valid count are read here but never copied.
  int index0 = load_index(split), index1 = load_index(split + stride);
  int index2 = load_index(split + 2 * stride), index3 = load_index(split + 3 * stride);
  const int request = p.token_to_req[row];
  int valid_count = TopK;
  // Determine the last potentially live column without assuming sorted or dense indices.
  // All earlier holes, physical slot checks, and order within a split remain intact.
  if constexpr (packed) {
    valid_count = row + 1 + (second ? p.num_rows : 0);
  } else if constexpr (SplitCount == 1) {
    __shared__ int ends[kNumWarps];
    int last = 0;
    for (int i = 2048 + 32 * int(warp); i >= 0; i -= int(kNumThreads)) {
      const int col = i + int(lane);
      const bool live = col < TopK && p.indices[indices_row + col] >= 0;
      const unsigned mask = __ballot_sync(0xffffffffu, live);
      if (mask) {
        last = i + 32 - __clz(mask);
        break;
      }
    }
    if (lane == 0) ends[warp] = last;
    __syncthreads();
    valid_count = max(max(ends[0], ends[1]), max(ends[2], ends[3]));
  }
  const int seq_len = packed ? valid_count : (p.seq_lens ? p.seq_lens[row] : INT_MAX);
  const bool request_ok = request >= 0 && request < p.num_requests;
  const int64_t table_row = int64_t(min(max(request, 0), p.num_requests - 1)) * p.table_stride_req;
  const int first_head = kv_head * 12;
  auto source_row = [&](int head) { return packed ? group * 4 + (head0 + head) / 12 : row; };
  auto source_head = [&](int head) { return first_head + (packed ? (head0 + head) % 12 : head); };

  constexpr uint32_t kQLoads = kHeadDim / 16 * 32 / kNumThreads;
  uint2 q_lo[kQLoads], q_hi[kQLoads];
  // Six of sixteen Q fragments live in shared memory. A CTA barrier
  // publishes them before the first QK multiply.
  uint4 q_registers[10];
  if constexpr (kCompact) {
    auto qptr = [&](int h) {
      return p.q + int64_t(source_row(h)) * p.q_stride_row + source_head(h) * kHeadDim + 64 * t;
    };
    const nv_bfloat16* src = qptr(int(g));
#pragma unroll
    for (uint32_t i = 0; i < 10; i += 2) {
      uint4 l = *reinterpret_cast<const uint4*>(src + 4 * i);
      uint4 h = packed  ? *reinterpret_cast<const uint4*>(qptr(int(g + 8)) + 4 * i)
                : g < 4 ? *reinterpret_cast<const uint4*>(src + 4 * i + 8 * kHeadDim)
                        : make_uint4(0, 0, 0, 0);
      q_registers[i] = make_uint4(l.x, h.x, l.y, h.y);
      q_registers[i + 1] = make_uint4(l.z, h.z, l.w, h.w);
    }
    // Use registers first so shared reads can overlap the earlier MMAs.
    if (warp < 3) {
      const uint32_t offset = 40 + 8 * warp;
      uint4 l = *reinterpret_cast<const uint4*>(src + offset);
      uint4 h = packed  ? *reinterpret_cast<const uint4*>(qptr(int(g + 8)) + offset)
                : g < 4 ? *reinterpret_cast<const uint4*>(src + offset + 8 * kHeadDim)
                        : make_uint4(0, 0, 0, 0);
      smem.q[2 * warp][lane] = make_uint4(l.x, h.x, l.y, h.y);
      smem.q[2 * warp + 1][lane] = make_uint4(l.z, h.z, l.w, h.w);
    }
  } else {
#pragma unroll
    for (uint32_t i = 0; i < kQLoads; ++i) {
      const uint32_t e = threadIdx.x + i * kNumThreads, s = e / 32, eg = e % 32 / 4, et = e % 4;
      const nv_bfloat16* src =
          p.q + int64_t(row) * p.q_stride_row + (first_head + int(eg)) * 256 + qk_dim<F>(s, et);
      q_lo[i] = int(eg) < 12 ? *reinterpret_cast<const uint2*>(src) : make_uint2(0, 0);
      q_hi[i] =
          int(eg) + 8 < 12 ? *reinterpret_cast<const uint2*>(src + 8 * 256) : make_uint2(0, 0);
    }
  }

  auto qfrag = [&](uint32_t i) {
    if constexpr (kCompact) {
      if (i < 10) return q_registers[i];
      return smem.q[i - 10][lane];
    } else {
      return smem.q[i][lane];
    }
  };

  // Each table entry points to one physical token, with one or two local KV heads.
  auto lookup = [&](int index, int& page) {
    page = request_ok && index >= 0 && index < seq_len && index < p.table_width
               ? p.block_table[table_row + index]
               : -1;
  };
  // With page_size=1 and contiguous NVFP4 rows, the scale row begins at data_offset / 8.
  // The caller bounds the number of pages, so byte offsets fit in uint32_t.
  auto gather_slots = [](uint32_t off, uint32_t mask, uint32_t id) {
    Nvfp4Sources s;
    // Store data flags four bits apart in compact mode. Only the low
    // 16 ballot bits can be set. Keep bit 16 for this lane's scale.
    s.valid = kCompact ? mask >> (id / 8) : 0;
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      const uint32_t tok = id / 8 + 4 * i;
      s.data[i] = __shfl_sync(0xffffffffu, uint32_t(off), tok) + 16 * (id % 8);
      if constexpr (!kCompact) s.valid |= ((mask >> tok) & 1u) << i;
    }
    // Only lanes 0..15 copy scales. Each already owns its source row.
    s.sf = uint32_t(off) >> 3;
    s.valid |= ((mask >> id) & 1u) << (kCompact ? 16 : 4);
    return s;
  };
  auto locate = [&](int page, uint32_t& data_offset) {
    const bool valid = page >= 0 && page < p.num_blocks;
    const uint32_t block = valid ? page : 0;
    data_offset = block * (128 * KvHeads) + kv_head * 128;
    return __ballot_sync(0xffffffffu, valid);
  };
  // Each of the eleven splits visits exactly three tiles in the original order.
  // A short sequence still uses the same masks in the QK and PV steps.
  const int tile_end =
      SplitCount == 11
          ? split + 3 * stride
          : min(33, (min(valid_count, TopK) + int(kTileTokens) - 1) / int(kTileTokens));
  int page, next_page;
  uint32_t data_offset;
  uint8_t* const k_rows = &smem.k[0][kWarpTokens * warp][0];
  uint8_t* const v_rows = &smem.v[0][kWarpTokens * warp][0];
  constexpr uint32_t kStageBytes = kTileTokens * kRowBytes;
  Nvfp4Sources src, next_src;
  auto copy_tile = [&](uint8_t* rows, const uint8_t* data, const uint8_t* sf,
                       const Nvfp4Sources& sources) {
    if constexpr (kCompact) {
      copy_slot_prefill(rows, data, sf, sources, lane);
    } else {
      copy_nvfp4(rows, data, sf, sources, lane);
    }
  };
  lookup(index0, page);
  lookup(index1, next_page);
  uint32_t valid = locate(page, data_offset);
  src = gather_slots(data_offset, valid, lane);
  if (split < tile_end) {
    copy_tile(k_rows, p.k_data, p.k_sf, src);
  }
  cp_async::commit_group();
  if constexpr (!kCompact) {
    if (split < tile_end) {
      copy_tile(v_rows, p.v_data, p.v_sf, src);
    }
    cp_async::commit_group();
  }
  uint32_t next_valid = locate(next_page, data_offset);
  next_src = gather_slots(data_offset, next_valid, lane);
  lookup(index2, next_page);
  int ahead_index = index3;

  if constexpr (!kCompact) {
#pragma unroll
    for (uint32_t i = 0; i < kQLoads; ++i) {
      const uint32_t e = threadIdx.x + i * kNumThreads;
      smem.q[e / 32][e % 32] = make_uint4(q_lo[i].x, q_hi[i].x, q_lo[i].y, q_hi[i].y);
    }
  }

  float o[4][8] = {};  // n16 accumulators: tiles 2c (o[c][0..3]) and 2c + 1 (o[c][4..7])
  float m[2] = {kMaskedScore, kMaskedScore}, l[2] = {0.f, 0.f};  // rows g and g + 8
  __syncthreads();                                               // Q

  uint32_t stage = 0;
#pragma unroll(SplitCount == 11 ? 3 : 1)
  for (int tile = split; tile < tile_end; tile += stride, stage ^= 1) {
    const bool has_next = tile + stride < tile_end;
    // This warp's K rows are its own copies; V needs everyone's, published by the P barrier.
    if constexpr (kCompact) {
      // The next K tile can be consumed once our copies land. All
      // warps must finish the previous PV before V can be overwritten.
      cp_async::wait_group<0>();
      __syncthreads();
      copy_tile(v_rows, p.v_data, p.v_sf, src);
      cp_async::commit_group();
    } else {
      cp_async::wait_group<1>();
      __syncwarp();
      if (has_next) {
        copy_tile(k_rows + (stage ^ 1) * kStageBytes, p.k_data, p.k_sf, next_src);
      }
      cp_async::commit_group();
    }

    // QK, s[4 * i + j]: row g + 8 * (j / 2), warp-local token 8i + 2t + j % 2.
    float s[4 * kQkTiles] = {};
    const uint8_t* k0 = k_rows + (kCompact ? 0 : stage * kStageBytes) + g * kRowBytes;
    {
      const uint8_t* k1 = k0 + 8 * kRowBytes;
      uint2 sf0, sf1;  // block scales 4t .. 4t + 3 of each token
      sf0 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k0 + kHeadDim / 2 + 4 * t));
      sf1 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k1 + kHeadDim / 2 + 4 * t));
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
        const uint4 raw0 = *reinterpret_cast<const uint4*>(k0 + 32 * t + 16 * h);
        const uint4 raw1 = *reinterpret_cast<const uint4*>(k1 + 32 * t + 16 * h);
        const uint32_t w0[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
        const uint32_t w1[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
          const uint32_t pair = 4 * h + i;  // k-steps 2 * pair and 2 * pair + 1
          uint32_t d0[4], d1[4];
          e2m1x8_to_bf16x8_x2p120(w0[i], d0);
          e2m1x8_to_bf16x8_x2p120(w1[i], d1);
          const uint32_t scale0 = broadcast16(sf0, pair / 2), scale1 = broadcast16(sf1, pair / 2);
#pragma unroll
          for (uint32_t k = 0; k < 4; ++k) {
            d0[k] = mul_bf16x2(d0[k], scale0);
            d1[k] = mul_bf16x2(d1[k], scale1);
          }
          uint4 a = qfrag(2 * pair);
          uint32_t b[4] = {d0[0], d0[1], d1[0], d1[1]};
          mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, &a.x, b);
          a = qfrag(2 * pair + 1);
          uint32_t b2[4] = {d0[2], d0[3], d1[2], d1[3]};
          mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, &a.x, b2);
        }
      }
    }

    if constexpr (kCompact) {
      // No other warp reads these K rows. All lanes must finish QK
      // before the next async copy overwrites their current tile.
      __syncwarp();
      if (has_next) {
        copy_tile(k_rows, p.k_data, p.k_sf, next_src);
      }
      cp_async::commit_group();
    }

    // Each lane handles two distinct query heads. Keep separate 16-key masks
    // because these heads may belong to different causal rows.
    unsigned live[2] = {valid, valid};
    if constexpr (packed) {
#pragma unroll
      for (unsigned r = 0; r < 2; ++r) {
        const int cut = seq_len - (row - source_row(g + 8 * r)) - int(tile * 64 + warp * 16);
        live[r] &= (1u << min(16, max(0, cut))) - 1;
      }
    }
    bool ok[4 * kQkTiles];
    float row_max[2] = {kMaskedScore, kMaskedScore};
#pragma unroll
    for (uint32_t j = 0; j < 4 * kQkTiles; ++j) {
      const int col = 8 * (j / 4) + 2 * t + j % 2;
      ok[j] = ((packed ? live[(j / 2) % 2] : valid) >> col) & 1u;
      // The prefill row maximum starts at a finite floor, including for
      // empty tiles. Subtracting it from -inf gives zero after exp2.
      constexpr float invalid = SplitCount == 1 ? -math::inf : kMaskedScore;
      s[j] = ok[j] ? s[j] * p.score_scale : invalid;
      row_max[(j / 2) % 2] = fmaxf(row_max[(j / 2) % 2], s[j]);
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      row_max[r] = fmaxf(row_max[r], math::shfl_xor_sync(row_max[r], 1));
      row_max[r] = fmaxf(row_max[r], math::shfl_xor_sync(row_max[r], 2));
      if (t == 0) {
        if constexpr (kCompact) {
          smem.row_max[g + 8 * r][warp] = row_max[r];
        } else {
          smem.row_max[warp][g + 8 * r] = row_max[r];
        }
      }
    }
    // Also retires every warp's previous PV, which frees the other V stage.
    __syncthreads();
    if constexpr (!kCompact) {
      if (has_next) {
        copy_tile(v_rows + (stage ^ 1) * kStageBytes, p.v_data, p.v_sf, next_src);
      }
      cp_async::commit_group();
    }

    float m_new[2], row_sum[2] = {0.f, 0.f};
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      m_new[r] = m[r];
      if constexpr (kCompact) {
        const auto local = *reinterpret_cast<const float4*>(smem.row_max[g + 8 * r]);
        m_new[r] = fmaxf(m_new[r], local.x);
        m_new[r] = fmaxf(m_new[r], local.y);
        m_new[r] = fmaxf(m_new[r], local.z);
        m_new[r] = fmaxf(m_new[r], local.w);
      } else {
#pragma unroll
        for (uint32_t w = 0; w < kNumWarps; ++w)
          m_new[r] = fmaxf(m_new[r], smem.row_max[w][g + 8 * r]);
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < 4 * kQkTiles; ++j) {
      if constexpr (SplitCount == 1) {
        s[j] = math::ptx_exp2(s[j] - m_new[(j / 2) % 2]);
      } else {
        s[j] = ok[j] ? math::ptx_exp2(s[j] - m_new[(j / 2) % 2]) : 0.f;
      }
      row_sum[(j / 2) % 2] += s[j];
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      row_sum[r] += math::shfl_xor_sync(row_sum[r], 1);
      row_sum[r] += math::shfl_xor_sync(row_sum[r], 2);
      if (t == 0) {
        if constexpr (kCompact) {
          smem.row_sum[g + 8 * r][warp] = row_sum[r];
        } else {
          smem.row_sum[warp][g + 8 * r] = row_sum[r];
        }
      }
    }
    // The current V copies are already issued and all validity tests finished.
    // Overlap the prefill and four-split verification lookups with PV. The latter
    // keeps both V stages and visits eight or nine tiles per CTA.
    auto advance = [&]() {
      if constexpr (kCompact) src = next_src;
      valid = next_valid;
      next_valid = locate(next_page, data_offset);
      next_src = gather_slots(data_offset, next_valid, lane);
      lookup(ahead_index, next_page);
      ahead_index = load_index(tile + 4 * stride);
    };
    if constexpr (kAdvanceEarly) advance();

    // The S accumulator of each n8 tile is half of a PV A fragment: k-step token // 16, low or
    // high eight tokens.
#pragma unroll
    for (uint32_t i = 0; i < kQkTiles; ++i) {
      const uint32_t token = kWarpTokens * warp + 8 * i;
      reinterpret_cast<uint2*>(&smem.p[token / 16][lane])[token / 8 % 2] = make_uint2(
          pack2<PvType>(s[4 * i], s[4 * i + 1]), pack2<PvType>(s[4 * i + 2], s[4 * i + 3]));
    }
    if constexpr (kCompact) {
      cp_async::wait_group<1>();
    } else {
      cp_async::wait_group<2>();
    }
    __syncthreads();

#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      const float alpha = math::ptx_exp2(m[r] - m_new[r]);
      float tile_sum = 0.f;
      if constexpr (kCompact) {
        const auto local = *reinterpret_cast<const float4*>(smem.row_sum[g + 8 * r]);
        tile_sum += local.x;
        tile_sum += local.y;
        tile_sum += local.z;
        tile_sum += local.w;
      } else {
#pragma unroll
        for (uint32_t w = 0; w < kNumWarps; ++w) tile_sum += smem.row_sum[w][g + 8 * r];
      }
      l[r] = l[r] * alpha + tile_sum;
      m[r] = m_new[r];
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        o[c][2 * r] *= alpha;
        o[c][2 * r + 1] *= alpha;
        o[c][2 * r + 4] *= alpha;
        o[c][2 * r + 5] *= alpha;
      }
    }

    // PV: k-step kk is tokens 16kk .. 16kk + 15; this lane needs tokens 2t, 2t + 1, 2t + 8, 2t + 9
    // at physical dims 64 * warp + 8g .. + 7.
    const uint8_t* v_tile = &smem.v[kCompact ? 0 : stage][0][0];
#pragma unroll
    for (uint32_t kk = 0; kk < kTileTokens / 16; ++kk) {
      uint4 a = smem.p[kk][lane];
      uint32_t d[4][4];
      {
        // d[2p + h][k]: dim 4h + k of tokens j = 2p and 2p + 1.
        uint32_t w[4], sf_packed = 0;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint8_t* v_row = v_tile + (16 * kk + 2 * t + j % 2 + 8 * (j / 2)) * kRowBytes;
          w[j] = *reinterpret_cast<const uint32_t*>(v_row + 32 * warp + 4 * g);
          sf_packed |= uint32_t(v_row[kHeadDim / 2 + 4 * warp + g / 2]) << (8 * j);
        }
        const uint2 sf = e4m3x4_to_bf16x4_x2m120(sf_packed);
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200 && \
    __CUDA_ARCH__ == 1200 &&                                                           \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
        // Gather the two tokens' even and odd dimensions separately.
        // The BF16 pair order is the same as in the interleaved MMA tile.
#pragma unroll
        for (uint32_t p = 0; p < 2; ++p) {
          constexpr uint32_t lo = 0x0f0f0f0fu;
          const uint32_t u = w[2 * p], v = w[2 * p + 1];
          const uint32_t even = (u & lo) | ((v << 4) & ~lo);
          const uint32_t odd = ((u >> 4) & lo) | (v & ~lo);
          uint32_t e[4], o[4];
          e2m1x8_to_bf16x8_x2p120(even, e);
          e2m1x8_to_bf16x8_x2p120(odd, o);
          const uint32_t scale = p == 0 ? sf.x : sf.y;
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            d[2 * p + j / 2][2 * (j % 2)] = mul_bf16x2(e[j], scale);
            d[2 * p + j / 2][2 * (j % 2) + 1] = mul_bf16x2(o[j], scale);
          }
        }
#else
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
          e2m1x8_pairs_to_bf16x8_x2p120(
              __byte_perm(w[i / 2 * 2], w[i / 2 * 2 + 1], i % 2 ? 0x7362u : 0x5140u), d[i]);
#pragma unroll
          for (uint32_t k = 0; k < 4; ++k) d[i][k] = mul_bf16x2(d[i][k], i < 2 ? sf.x : sf.y);
        }
#endif
      }
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        // Pair one dim across two tokens: n8 tile 2c takes the low halves, 2c + 1 the high.
        uint32_t b[4];
        {
          const uint32_t h = c / 2, k = 2 * (c % 2);
          b[0] = d[h][k], b[1] = d[2 + h][k], b[2] = d[h][k + 1], b[3] = d[2 + h][k + 1];
        }
        mma::mma_sync_m16n16k16_row_col_f16f16f32<PvType>(o[c], &a.x, b);
      }
    }

    if constexpr (!kAdvanceEarly) advance();
  }

  const uint32_t dim0 = 64 * warp + 16 * t;
#pragma unroll
  for (uint32_t r = 0; r < 2; ++r) {
    const int head = int(g + 8 * r);
    if (!packed && head >= 12) continue;
    const bool has_values = l[r] > 0.f;
    const float inv = p.output_scale / fmaxf(l[r], 1.0e-20f);
    float v[16];
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      v[2 * c] = o[c][2 * r];
      v[2 * c + 1] = o[c][2 * r + 4];
      v[8 + 2 * c] = o[c][2 * r + 1];
      v[9 + 2 * c] = o[c][2 * r + 5];
    }
#pragma unroll
    for (uint32_t j = 0; j < 16; ++j) v[j] = has_values ? v[j] * inv : 0.f;
    const int qo_head = packed ? source_head(head) : first_head + head;
    const int dest_row = packed ? source_row(head) : row;
    if constexpr (SplitCount == 1) {
      nv_bfloat16* out = p.out + int64_t(dest_row) * p.out_stride_row + qo_head * 256 + dim0;
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
        uint4 out8;
        nv_bfloat16* ov = reinterpret_cast<nv_bfloat16*>(&out8);
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
          ov[j] = __float2bfloat16(v[8 * h + j]);
        }
        reinterpret_cast<uint4*>(out)[h] = out8;
      }
    } else {
      const int64_t partial_row = (int64_t(split) * p.num_rows + row) * (12 * KvHeads) + qo_head;
      float4* partial = reinterpret_cast<float4*>(p.partial_out + partial_row * kHeadDim + dim0);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        partial[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
      }
      if (warp == 0 && t == 0) {
        p.partial_lse[partial_row] = has_values ? m[r] + math::ptx_log2(l[r]) : -math::inf;
      }
    }
  }
}

template <int KvHeads, int SplitCount = 1, int TopK = 2051>
__global__ void __launch_bounds__(kNumThreads, kSm120CompactSlots<SplitCount> ? 4 : 1)
    Sm120SlotAttentionKernel(const Params p) {
  Sm120SlotImpl<KvHeads, SplitCount, false, TopK>(p);
}

// Each candidate quartet has four adjacent block positions per local KV head.
// The final position is vacant when three full blocks cover all 48 query heads.
// Rows outside the checked span never read the prefix mask.
static __global__ void __launch_bounds__(kNumThreads, 4)
    Sm120JoinedPrefill(const Params p, int groups, const uint8_t* prefix_mask) {
  const int row = p.num_rows - 1 - int(blockIdx.y);
  const int group = row / 4;
  if (group < groups && prefix_mask[group]) {
    const int lane = row % 4;
    if (lane < 3) Sm120SlotImpl<2, 1, true>(p, group, lane * 16, prefix_mask[group] == 2);
  } else {
    Sm120SlotImpl<2, 1, false>(p);
  }
}

static __global__ void Sm120CheckPrefix(Params p, uint8_t* flags) {
  const int first = blockIdx.x * 4;
  // Reject sparse continuations before scanning all four rows. Every thread
  // reads the same two endpoints. Passing this check never authorizes packing.
  const int32_t* lead = p.indices + int64_t(first) * p.indices_stride_row;
  if (lead[0] != 0 || lead[2048] >= 0) {
    if (threadIdx.x == 0) flags[blockIdx.x] = 0;
    return;
  }
  // A second equal-length chunk may still start before the dense 2K boundary.
  // This index is only a hint. The full group, mask and cache bounds are checked below.
  const bool second = p.num_rows < 2048 && (p.num_rows % 4 == 0) && lead[p.num_rows] == p.num_rows;
  const int length = first + 1 + (second ? p.num_rows : 0);
  const int request = p.token_to_req[first];
  bool bad = length > 2045 || request < 0 || request >= p.num_requests;
  // Groups start at multiples of four, so all four rows have the same tile count.
  const int row = first + (int(threadIdx.x) >> 6);
  const int count = length + (int(threadIdx.x) >> 6);
  bad |= p.seq_lens[row] < count || p.token_to_req[row] != request || count > p.table_width;
  const int lane = int(threadIdx.x) & 63;
  const int32_t* ptr = p.indices + int64_t(row) * p.indices_stride_row;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int c = lane + j * 64;
    const int v = ptr[c];
    bad |= c < count ? v != c : v >= 0;
  }
  if (lane < 3) bad |= ptr[2048 + lane] >= 0;
  // Guard all three page-table reads independently of the per-row checks.
  bad |= length + 3 > p.table_width;
  // The last three V rows are shared by a strict subset of these queries.
  // A zero probability must never multiply an E4M3 NaN hidden by the mask.
  // Check only the extra rows. Invalid slots are zero-filled by the loader.
  if (!bad && threadIdx.x < 96) {
    const int pos = length + int(threadIdx.x / 32);
    const int page = p.block_table[int64_t(request) * p.table_stride_req + pos];
    if (page >= 0 && page < p.num_blocks) {
      const int64_t scale = int64_t(page) * p.sf_stride_block + threadIdx.x % 32;
      bad |= (p.v_sf[scale] & 0x7f) == 0x7f;
    }
  }
  const int mismatch = __syncthreads_or(bad);
  if (threadIdx.x == 0) flags[blockIdx.x] = mismatch ? 0 : (second ? 2 : 1);
}

template <KvFormat F>
__global__ void __launch_bounds__(kNumThreads) SparsePagedAttentionKernel(const Params p) {
  using Traits = KvTraits<F>;
  using PvType = typename Traits::PvType;
  constexpr uint32_t kTileTokens = Traits::kTileTokens, kRowBytes = Traits::kRowBytes;
  constexpr uint32_t kWarpTokens = kTileTokens / kNumWarps;  // QK tokens per warp: 16 or 8
  constexpr uint32_t kQkTiles = kWarpTokens / 8;             // n8 tiles per warp
  extern __shared__ __align__(16) uint8_t smem_buffer[];
  SharedStorage<F>& smem = *reinterpret_cast<SharedStorage<F>*>(smem_buffer);
  const int row = F == KvFormat::kNVFP4 ? blockIdx.y : blockIdx.x;
  const int kv_head = F == KvFormat::kNVFP4 ? blockIdx.x : blockIdx.y, split = blockIdx.z;
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int stride = p.num_splits;
  const int64_t indices_row = int64_t(row) * p.indices_stride_row;

  // Lane l < kWarpTokens owns this warp's token l of every tile.
  const int owned_column = int(kWarpTokens * warp + lane);
  auto load_index = [&](int tile) {
    const int column = tile * int(kTileTokens) + owned_column;
    return lane < kWarpTokens && tile < p.num_tiles && column < p.topk
               ? p.indices[indices_row + column]
               : -1;
  };
  // Tiles past the row's valid count are read here but never copied.
  int index0 = load_index(split), index1 = load_index(split + stride);
  int index2 = load_index(split + 2 * stride), index3 = load_index(split + 3 * stride);
  const int request = p.token_to_req[row];
  // The trailing column holds the row's valid-entry count, never a token index.
  const int valid_count = p.seq_lens ? p.topk : p.indices[indices_row + p.topk];
  const int seq_len = p.seq_lens ? p.seq_lens[row] : INT_MAX;
  const bool request_ok = request >= 0 && request < p.num_requests;
  const int64_t table_row = int64_t(min(max(request, 0), p.num_requests - 1)) * p.table_stride_req;
  const int first_head = kv_head * p.group_size;

  // Q in A-fragment order: k-step s, lane (g, t) holds rows g and g + 8 at dims qk_dim(s, t) .. +3.
  // NVFP4 holds Q in registers until the first tile's copies are issued, so its page lookups never
  // wait on Q stores. FP8 and BF16 keep the strided loop: unrolled, it slowed their large split-1
  // shapes (BF16 on SM80, FP8 on SM90).
  constexpr bool kStoreQLate = F == KvFormat::kNVFP4;
  constexpr uint32_t kQLoads = kHeadDim / 16 * 32 / kNumThreads;
  uint2 q_lo[kQLoads], q_hi[kQLoads];
  if constexpr (!kStoreQLate) {
    for (uint32_t e = threadIdx.x; e < kHeadDim / 16 * 32; e += kNumThreads) {
      const uint32_t s = e / 32, eg = e % 32 / 4, et = e % 4;
      const nv_bfloat16* src = p.q + int64_t(row) * p.q_stride_row +
                               (first_head + int(eg)) * p.q_stride_head + qk_dim<F>(s, et);
      const uint2 lo =
          int(eg) < p.group_size ? *reinterpret_cast<const uint2*>(src) : make_uint2(0, 0);
      const uint2 hi = int(eg) + 8 < p.group_size
                           ? *reinterpret_cast<const uint2*>(src + 8 * p.q_stride_head)
                           : make_uint2(0, 0);
      smem.q[s][e % 32] = make_uint4(lo.x, hi.x, lo.y, hi.y);
    }
  } else {
#pragma unroll
    for (uint32_t i = 0; i < kQLoads; ++i) {
      const uint32_t e = threadIdx.x + i * kNumThreads, s = e / 32, eg = e % 32 / 4, et = e % 4;
      const nv_bfloat16* src = p.q + int64_t(row) * p.q_stride_row +
                               (first_head + int(eg)) * p.q_stride_head + qk_dim<F>(s, et);
      q_lo[i] = int(eg) < p.group_size ? *reinterpret_cast<const uint2*>(src) : make_uint2(0, 0);
      q_hi[i] = int(eg) + 8 < p.group_size
                    ? *reinterpret_cast<const uint2*>(src + 8 * p.q_stride_head)
                    : make_uint2(0, 0);
    }
  }

  // Selection index -> (physical page or -1, page offset), then -> byte offsets and valid bits.
  // NVFP4: index / page_size as (umulhi(index, mul) + index) >> shift, exact for 0 <= index < 2^31.
  // mul - 1 = floor(n * 2^32 / page_size) with n = 2^shift - page_size < page_size: a reciprocal
  // estimate within 2^12, then two exact remainder corrections. A 64-bit division here compiles to
  // a call that first waits for every load issued above.
  uint32_t page_shift = 0, page_mul = 0;
  if constexpr (F == KvFormat::kNVFP4) {
    const uint32_t page_size = uint32_t(p.page_size);
    page_shift = 32 - __clz(page_size - 1);
    const uint32_t n = (1u << page_shift) - page_size;
    const int64_t scaled = int64_t(uint64_t(n) << 32);
    const float rcp = math::ptx_rcp(float(page_size));
    uint32_t q = __float2uint_rz(float(n) * 4294967296.f * rcp);
    q += __float2int_rd(float(scaled - int64_t(uint64_t(q) * page_size)) * rcp);
    const int64_t r = scaled - int64_t(uint64_t(q) * page_size);
    page_mul = (r < 0 ? q - 1 : r >= page_size ? q + 1 : q) + 1;
  }
  auto lookup = [&](int index, int& page, int& offset) {
    const int safe = max(index, 0);
    const int logical_page =
        F == KvFormat::kNVFP4
            ? int((__umulhi(uint32_t(safe), page_mul) + uint32_t(safe)) >> page_shift)
            : safe / p.page_size;
    offset = safe - logical_page * p.page_size;
    page = request_ok && index >= 0 && index < seq_len && logical_page < p.table_width
               ? p.block_table[table_row + logical_page]
               : -1;
  };
  auto locate = [&](int page, int offset, int64_t& data_offset, int64_t& sf_offset) {
    const bool valid = page >= 0 && page < p.num_blocks;
    const int64_t block = valid ? page : 0;
    data_offset =
        block * p.data_stride_block + offset * p.data_stride_token + kv_head * p.data_stride_head;
    if constexpr (F == KvFormat::kNVFP4) {
      sf_offset =
          block * p.sf_stride_block + offset * p.sf_stride_token + kv_head * p.sf_stride_head;
    }
    return __ballot_sync(0xffffffffu, valid);
  };
  const int tile_end =
      min(p.num_tiles, (min(valid_count, p.topk) + int(kTileTokens) - 1) / int(kTileTokens));
  int page, offset, next_page, next_offset;
  int64_t data_offset, sf_offset = 0;
  uint8_t* const k_rows = &smem.k[0][kWarpTokens * warp][0];
  uint8_t* const v_rows = &smem.v[0][kWarpTokens * warp][0];
  constexpr uint32_t kStageBytes = kTileTokens * kRowBytes;
  Nvfp4Sources src, next_src;
  auto copy_tile = [&](uint8_t* rows, const uint8_t* data, const uint8_t* sf, uint32_t tile_valid,
                       const Nvfp4Sources& sources) {
    if constexpr (F == KvFormat::kNVFP4) {
      copy_nvfp4(rows, data, sf, sources, lane);
    } else {
      copy_rows<F>(rows, data, sf, data_offset, sf_offset, tile_valid, lane);
    }
  };
  lookup(index0, page, offset);
  lookup(index1, next_page, next_offset);
  uint32_t valid = locate(page, offset, data_offset, sf_offset);
  if constexpr (F == KvFormat::kNVFP4) src = gather_nvfp4(data_offset, sf_offset, valid, lane);
  if (split < tile_end) {
    copy_tile(k_rows, p.k_data, p.k_sf, valid, src);
  }
  cp_async::commit_group();
  if (split < tile_end) {
    copy_tile(v_rows, p.v_data, p.v_sf, valid, src);
  }
  cp_async::commit_group();
  uint32_t next_valid = locate(next_page, next_offset, data_offset, sf_offset);
  if constexpr (F == KvFormat::kNVFP4)
    next_src = gather_nvfp4(data_offset, sf_offset, next_valid, lane);
  lookup(index2, next_page, next_offset);
  int ahead_index = index3;

  if constexpr (kStoreQLate) {
#pragma unroll
    for (uint32_t i = 0; i < kQLoads; ++i) {
      const uint32_t e = threadIdx.x + i * kNumThreads;
      smem.q[e / 32][e % 32] = make_uint4(q_lo[i].x, q_hi[i].x, q_lo[i].y, q_hi[i].y);
    }
  }

  float o[4][8] = {};  // n16 accumulators: tiles 2c (o[c][0..3]) and 2c + 1 (o[c][4..7])
  float m[2] = {kMaskedScore, kMaskedScore}, l[2] = {0.f, 0.f};  // rows g and g + 8
  __syncthreads();                                               // Q

  uint32_t stage = 0;
  for (int tile = split; tile < tile_end; tile += stride, stage ^= 1) {
    const bool has_next = tile + stride < tile_end;
    // This warp's K rows are its own copies; V needs everyone's, published by the P barrier.
    cp_async::wait_group<1>();
    __syncwarp();
    if (has_next) {
      copy_tile(k_rows + (stage ^ 1) * kStageBytes, p.k_data, p.k_sf, next_valid, next_src);
    }
    cp_async::commit_group();

    // QK, s[4 * i + j]: row g + 8 * (j / 2), warp-local token 8i + 2t + j % 2.
    float s[4 * kQkTiles] = {};
    const uint8_t* k0 = k_rows + stage * kStageBytes + g * kRowBytes;
    if constexpr (F == KvFormat::kNVFP4) {
      const uint8_t* k1 = k0 + 8 * kRowBytes;
      uint2 sf0, sf1;  // block scales 4t .. 4t + 3 of each token
      sf0 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k0 + kHeadDim / 2 + 4 * t));
      sf1 = e4m3x4_to_bf16x4_x2m120(*reinterpret_cast<const uint32_t*>(k1 + kHeadDim / 2 + 4 * t));
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
        const uint4 raw0 = *reinterpret_cast<const uint4*>(k0 + 32 * t + 16 * h);
        const uint4 raw1 = *reinterpret_cast<const uint4*>(k1 + 32 * t + 16 * h);
        const uint32_t w0[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
        const uint32_t w1[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
          const uint32_t pair = 4 * h + i;  // k-steps 2 * pair and 2 * pair + 1
          uint32_t d0[4], d1[4];
          e2m1x8_to_bf16x8_x2p120(w0[i], d0);
          e2m1x8_to_bf16x8_x2p120(w1[i], d1);
          const uint32_t scale0 = broadcast16(sf0, pair / 2), scale1 = broadcast16(sf1, pair / 2);
#pragma unroll
          for (uint32_t k = 0; k < 4; ++k) {
            d0[k] = mul_bf16x2(d0[k], scale0);
            d1[k] = mul_bf16x2(d1[k], scale1);
          }
          uint4 a = smem.q[2 * pair][lane];
          uint32_t b[4] = {d0[0], d0[1], d1[0], d1[1]};
          mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, &a.x, b);
          a = smem.q[2 * pair + 1][lane];
          uint32_t b2[4] = {d0[2], d0[3], d1[2], d1[3]};
          mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, &a.x, b2);
        }
      }
    } else if constexpr (F == KvFormat::kFP8) {
      const uint8_t* k1 = k0 + 8 * kRowBytes;
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {  // k-steps 4c .. 4c + 3
        const uint32_t dim = qk_dim<F>(4 * c, t);
        const uint4 raw0 = *reinterpret_cast<const uint4*>(k0 + dim);
        const uint4 raw1 = *reinterpret_cast<const uint4*>(k1 + dim);
        uint32_t w0[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
        uint32_t w1[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
          uint2 d0, d1;
          fast_dequant_f8f16x4<__nv_fp8_e4m3, nv_bfloat16>(&w0[i], &d0);
          fast_dequant_f8f16x4<__nv_fp8_e4m3, nv_bfloat16>(&w1[i], &d1);
          uint4 a = smem.q[4 * c + i][lane];
          uint32_t b[4] = {d0.x, d0.y, d1.x, d1.y};
          mma::mma_sync_m16n16k16_row_col_f16f16f32<nv_bfloat16>(s, &a.x, b);
        }
      }
    } else {
#pragma unroll
      for (uint32_t c = 0; c < 8; ++c) {  // k-steps 2c and 2c + 1
        const uint4 raw =
            *reinterpret_cast<const uint4*>(k0 + chunk_offset<F>(qk_dim<F>(2 * c, t) / 8, g));
        mma_m16n8k16_bf16(s, smem.q[2 * c][lane], raw.x, raw.y);
        mma_m16n8k16_bf16(s, smem.q[2 * c + 1][lane], raw.z, raw.w);
      }
    }

    bool ok[4 * kQkTiles];
    float row_max[2] = {kMaskedScore, kMaskedScore};
#pragma unroll
    for (uint32_t j = 0; j < 4 * kQkTiles; ++j) {
      ok[j] = (valid >> (8 * (j / 4) + 2 * t + j % 2)) & 1u;
      s[j] = ok[j] ? s[j] * p.score_scale : kMaskedScore;
      row_max[(j / 2) % 2] = fmaxf(row_max[(j / 2) % 2], s[j]);
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      row_max[r] = fmaxf(row_max[r], math::shfl_xor_sync(row_max[r], 1));
      row_max[r] = fmaxf(row_max[r], math::shfl_xor_sync(row_max[r], 2));
      if (t == 0) smem.row_max[warp][g + 8 * r] = row_max[r];
    }
    // Also retires every warp's previous PV, which frees the other V stage.
    __syncthreads();
    if (has_next) {
      copy_tile(v_rows + (stage ^ 1) * kStageBytes, p.v_data, p.v_sf, next_valid, next_src);
    }
    cp_async::commit_group();

    float m_new[2], row_sum[2] = {0.f, 0.f};
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      m_new[r] = m[r];
#pragma unroll
      for (uint32_t w = 0; w < kNumWarps; ++w)
        m_new[r] = fmaxf(m_new[r], smem.row_max[w][g + 8 * r]);
    }
#pragma unroll
    for (uint32_t j = 0; j < 4 * kQkTiles; ++j) {
      s[j] = ok[j] ? math::ptx_exp2(s[j] - m_new[(j / 2) % 2]) : 0.f;
      row_sum[(j / 2) % 2] += s[j];
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      row_sum[r] += math::shfl_xor_sync(row_sum[r], 1);
      row_sum[r] += math::shfl_xor_sync(row_sum[r], 2);
      if (t == 0) smem.row_sum[warp][g + 8 * r] = row_sum[r];
    }
    // The S accumulator of each n8 tile is half of a PV A fragment: k-step token // 16, low or
    // high eight tokens.
#pragma unroll
    for (uint32_t i = 0; i < kQkTiles; ++i) {
      const uint32_t token = kWarpTokens * warp + 8 * i;
      reinterpret_cast<uint2*>(&smem.p[token / 16][lane])[token / 8 % 2] = make_uint2(
          pack2<PvType>(s[4 * i], s[4 * i + 1]), pack2<PvType>(s[4 * i + 2], s[4 * i + 3]));
    }
    cp_async::wait_group<2>();
    __syncthreads();

#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      const float alpha = math::ptx_exp2(m[r] - m_new[r]);
      float tile_sum = 0.f;
#pragma unroll
      for (uint32_t w = 0; w < kNumWarps; ++w) tile_sum += smem.row_sum[w][g + 8 * r];
      l[r] = l[r] * alpha + tile_sum;
      m[r] = m_new[r];
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        o[c][2 * r] *= alpha;
        o[c][2 * r + 1] *= alpha;
        o[c][2 * r + 4] *= alpha;
        o[c][2 * r + 5] *= alpha;
      }
    }

    // PV: k-step kk is tokens 16kk .. 16kk + 15; this lane needs tokens 2t, 2t + 1, 2t + 8, 2t + 9
    // at physical dims 64 * warp + 8g .. + 7.
    const uint8_t* v_tile = &smem.v[stage][0][0];
#pragma unroll
    for (uint32_t kk = 0; kk < kTileTokens / 16; ++kk) {
      uint4 a = smem.p[kk][lane];
      uint32_t d[4][4];
      if constexpr (F == KvFormat::kNVFP4) {
        // d[2p + h][k]: dim 4h + k of tokens j = 2p and 2p + 1.
        uint32_t w[4], sf_packed = 0;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint8_t* v_row = v_tile + (16 * kk + 2 * t + j % 2 + 8 * (j / 2)) * kRowBytes;
          w[j] = *reinterpret_cast<const uint32_t*>(v_row + 32 * warp + 4 * g);
          sf_packed |= uint32_t(v_row[kHeadDim / 2 + 4 * warp + g / 2]) << (8 * j);
        }
        const uint2 sf = e4m3x4_to_bf16x4_x2m120(sf_packed);
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200 && \
    __CUDA_ARCH__ == 1200 &&                                                           \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
        // Gather the two tokens' even and odd dimensions separately.
        // The BF16 pair order is the same as in the interleaved MMA tile.
#pragma unroll
        for (uint32_t p = 0; p < 2; ++p) {
          constexpr uint32_t lo = 0x0f0f0f0fu;
          const uint32_t u = w[2 * p], v = w[2 * p + 1];
          const uint32_t even = (u & lo) | ((v << 4) & ~lo);
          const uint32_t odd = ((u >> 4) & lo) | (v & ~lo);
          uint32_t e[4], o[4];
          e2m1x8_to_bf16x8_x2p120(even, e);
          e2m1x8_to_bf16x8_x2p120(odd, o);
          const uint32_t scale = p == 0 ? sf.x : sf.y;
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            d[2 * p + j / 2][2 * (j % 2)] = mul_bf16x2(e[j], scale);
            d[2 * p + j / 2][2 * (j % 2) + 1] = mul_bf16x2(o[j], scale);
          }
        }
#else
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
          e2m1x8_pairs_to_bf16x8_x2p120(
              __byte_perm(w[i / 2 * 2], w[i / 2 * 2 + 1], i % 2 ? 0x7362u : 0x5140u), d[i]);
#pragma unroll
          for (uint32_t k = 0; k < 4; ++k) d[i][k] = mul_bf16x2(d[i][k], i < 2 ? sf.x : sf.y);
        }
#endif
      } else {
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t token = 16 * kk + 2 * t + j % 2 + 8 * (j / 2);
          const uint8_t* v_row = v_tile + token * kRowBytes;
          if constexpr (F == KvFormat::kFP8) {
            uint2 raw = *reinterpret_cast<const uint2*>(v_row + 64 * warp + 8 * g);
            fast_dequant_f8f16x4<__nv_fp8_e4m3, half>(&raw.x, reinterpret_cast<uint2*>(d[j]));
            fast_dequant_f8f16x4<__nv_fp8_e4m3, half>(&raw.y, reinterpret_cast<uint2*>(d[j] + 2));
          } else {
            const uint4 raw =
                *reinterpret_cast<const uint4*>(v_row + chunk_offset<F>(8 * warp + g, token));
            d[j][0] = raw.x, d[j][1] = raw.y, d[j][2] = raw.z, d[j][3] = raw.w;
          }
        }
      }
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        // Pair one dim across two tokens: n8 tile 2c takes the low halves, 2c + 1 the high.
        uint32_t b[4];
        if constexpr (F == KvFormat::kNVFP4) {
          const uint32_t h = c / 2, k = 2 * (c % 2);
          b[0] = d[h][k], b[1] = d[2 + h][k], b[2] = d[h][k + 1], b[3] = d[2 + h][k + 1];
        } else {
          b[0] = __byte_perm(d[0][c], d[1][c], 0x5410u),
          b[1] = __byte_perm(d[2][c], d[3][c], 0x5410u);
          b[2] = __byte_perm(d[0][c], d[1][c], 0x7632u),
          b[3] = __byte_perm(d[2][c], d[3][c], 0x7632u);
        }
        mma::mma_sync_m16n16k16_row_col_f16f16f32<PvType>(o[c], &a.x, b);
      }
    }

    // Advance the lookups: offsets for the tile after next, pages and indices further ahead.
    valid = next_valid;
    next_valid = locate(next_page, next_offset, data_offset, sf_offset);
    if constexpr (F == KvFormat::kNVFP4)
      next_src = gather_nvfp4(data_offset, sf_offset, next_valid, lane);
    lookup(ahead_index, next_page, next_offset);
    ahead_index = load_index(tile + 4 * stride);
  }

  const uint32_t dim0 = 64 * warp + 16 * t;
#pragma unroll
  for (uint32_t r = 0; r < 2; ++r) {
    const int head = int(g + 8 * r);
    if (head >= p.group_size) continue;
    const bool has_values = l[r] > 0.f;
    const float inv = p.output_scale / fmaxf(l[r], 1.0e-20f);
    float v[16];
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      v[2 * c] = o[c][2 * r];
      v[2 * c + 1] = o[c][2 * r + 4];
      v[8 + 2 * c] = o[c][2 * r + 1];
      v[9 + 2 * c] = o[c][2 * r + 5];
    }
#pragma unroll
    for (uint32_t j = 0; j < 16; ++j) v[j] = has_values ? v[j] * inv : 0.f;
    const int qo_head = first_head + head;
    if (p.num_splits == 1) {
      // Round to BF16 like the unfused path, then apply the gate in FP32.
      const nv_bfloat16* gate =
          p.gate ? p.gate + (int64_t(row) * p.num_qo_heads + qo_head) * kHeadDim + dim0 : nullptr;
      nv_bfloat16* out =
          p.out + int64_t(row) * p.out_stride_row + qo_head * p.out_stride_head + dim0;
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
        uint4 gate8 = gate ? reinterpret_cast<const uint4*>(gate)[h] : uint4{}, out8;
        const nv_bfloat16* gv = reinterpret_cast<const nv_bfloat16*>(&gate8);
        nv_bfloat16* ov = reinterpret_cast<nv_bfloat16*>(&out8);
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
          const float attn = __bfloat162float(__float2bfloat16(v[8 * h + j]));
          ov[j] = __float2bfloat16(p.gate ? attn * sigmoid(__bfloat162float(gv[j])) : attn);
        }
        reinterpret_cast<uint4*>(out)[h] = out8;
      }
    } else {
      const int64_t partial_row = (int64_t(split) * p.num_rows + row) * p.num_qo_heads + qo_head;
      float4* partial = reinterpret_cast<float4*>(p.partial_out + partial_row * kHeadDim + dim0);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        partial[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
      }
      if (warp == 0 && t == 0) {
        p.partial_lse[partial_row] = has_values ? m[r] + math::ptx_log2(l[r]) : -math::inf;
      }
    }
  }
}

// One CTA per (row, query head): LSE-weighted sum of the split outputs, BF16 rounding, FP32 gate.
// Each warp merges a contiguous chunk of the splits, kMergeDepth at a time, issuing a group's
// loads before using any of them, and lane l owns dims [8l, 8l + 8); the warps' sums are then
// rescaled to a common max. The launch gives one warp per kMergeDepth splits, at most kMergeWarps;
// kOneWarp is the single-warp NVFP4 launch: its splits fit one group, which it stops after, and it
// keeps its sum in registers.
template <KvFormat F, bool kOneWarp = false, int FixedDepth = 0>
__global__ void __launch_bounds__(32 * kMergeWarps<F>) MergeKernel(const MergeParams p) {
  static_assert(FixedDepth == 0 || (kOneWarp && FixedDepth > 0 && FixedDepth <= kMergeDepth));
  const int row = blockIdx.x, head = blockIdx.y;
  const uint32_t num_warps = kOneWarp ? 1 : blockDim.x / 32, warp = kOneWarp ? 0 : threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t dim = 8 * lane;
  const int64_t row_head = int64_t(row) * p.num_qo_heads + head;
  const int64_t split_pitch = int64_t(p.num_rows) * p.num_qo_heads;
  const int chunk = (p.num_splits + int(num_warps) - 1) / int(num_warps);
  const int first = int(warp) * chunk, last = min(first + chunk, p.num_splits);
  uint4 gate8 = make_uint4(0, 0, 0, 0);
  if (warp == 0 && p.gate)
    gate8 = *reinterpret_cast<const uint4*>(p.gate + row_head * kHeadDim + dim);

  float m = -math::inf, den = 0.f, acc[8] = {};
  for (int base = first; base < last; base += kMergeDepth) {
    const int depth = FixedDepth ? FixedDepth : (kOneWarp ? last - base : kMergeDepth);
    float lse[kMergeDepth];
    float4 part[kMergeDepth][2];
#pragma unroll
    for (int k = 0; k < kMergeDepth; ++k) {
      if (k == depth) break;
      const int64_t split_row = (base + k) * split_pitch + row_head;
      const float4* src =
          reinterpret_cast<const float4*>(p.partial_out + split_row * kHeadDim + dim);
      const bool ok = kOneWarp || base + k < last;
      lse[k] = ok ? p.partial_lse[split_row] : -math::inf;
      part[k][0] = ok ? src[0] : make_float4(0.f, 0.f, 0.f, 0.f);
      part[k][1] = ok ? src[1] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float next_m = m;
#pragma unroll
    for (int k = 0; k < kMergeDepth; ++k) {
      if (k == depth) break;
      next_m = fmaxf(next_m, lse[k]);
    }
    if (next_m == -math::inf) continue;  // no values yet
    const float alpha = math::ptx_exp2(m - next_m);
    den *= alpha;
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) acc[j] *= alpha;
    m = next_m;
#pragma unroll
    for (int k = 0; k < kMergeDepth; ++k) {
      if (k == depth) break;
      const float w = math::ptx_exp2(lse[k] - m);
      const float* v = reinterpret_cast<const float*>(part[k]);
      den += w;
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) acc[j] += w * v[j];
    }
    if (depth < kMergeDepth) {  // the skipped slots would add +0, which turns a -0 sum into +0
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) acc[j] += 0.f;
    }
  }

  // Normalizes the sum, rounds it to BF16, and applies the gate.
  auto store = [&](float total, const float(&merged)[8]) {
    const float inv = total > 0.f ? 1.f / total : 0.f;
    const nv_bfloat16* gv = reinterpret_cast<const nv_bfloat16*>(&gate8);
    uint4 out8;
    nv_bfloat16* ov = reinterpret_cast<nv_bfloat16*>(&out8);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
      const float attn = __bfloat162float(__float2bfloat16(merged[j] * inv));
      ov[j] = __float2bfloat16(p.gate ? attn * sigmoid(__bfloat162float(gv[j])) : attn);
    }
    *reinterpret_cast<uint4*>(p.out + int64_t(row) * p.out_stride_row + head * p.out_stride_head +
                              dim) = out8;
  };
  if constexpr (kOneWarp) {  // a lone warp already holds the whole sum
    store(den, acc);
    return;
  }

  __shared__ float warp_m[kMergeWarps<F>], warp_den[kMergeWarps<F>];
  float4(*warp_acc)[kHeadDim / 4];
  if constexpr (F == KvFormat::kNVFP4) {
    __shared__ float4 acc[kMergeWarps<F>][kHeadDim / 4];
    warp_acc = acc;
  } else {
    // Sized by the launch to the warps it runs, so few-split merges keep their occupancy.
    extern __shared__ __align__(16) uint8_t smem_buffer[];
    warp_acc = reinterpret_cast<float4(*)[kHeadDim / 4]>(smem_buffer);
  }
  if (lane == 0) {
    warp_m[warp] = m;
    warp_den[warp] = den;
  }
  warp_acc[warp][2 * lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  warp_acc[warp][2 * lane + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  __syncthreads();
  if (warp != 0) return;

  float max_m = -math::inf;
  for (uint32_t w = 0; w < num_warps; ++w) max_m = fmaxf(max_m, warp_m[w]);
  float total = 0.f, merged[8] = {};
  if (max_m > -math::inf) {
    for (uint32_t w = 0; w < num_warps; ++w) {
      const float scale = math::ptx_exp2(warp_m[w] - max_m);
      const float* v = reinterpret_cast<const float*>(&warp_acc[w][2 * lane]);
      total += scale * warp_den[w];
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) merged[j] += scale * v[j];
    }
  }
  store(total, merged);
}

template <KvFormat F>
inline cudaError_t PrepareKernel() {
  constexpr int kSmemBytes = sizeof(SharedStorage<F>);
  return cudaFuncSetAttribute(SparsePagedAttentionKernel<F>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
}

// Resident CTAs per SM, for sizing splits to the device.
template <KvFormat F>
inline cudaError_t CtasPerSm(int* num_ctas) {
  cudaError_t status = PrepareKernel<F>();
  if (status != cudaSuccess) return status;
  return cudaOccupancyMaxActiveBlocksPerMultiprocessor(num_ctas, SparsePagedAttentionKernel<F>,
                                                       kNumThreads, sizeof(SharedStorage<F>));
}

template <KvFormat F>
inline cudaError_t SparsePagedAttention(const Params& p, cudaStream_t stream,
                                        uint8_t* prefix_mask = nullptr) {
  cudaError_t status = PrepareKernel<F>();
  if (status != cudaSuccess) return status;
  const int num_kv_heads = p.num_qo_heads / p.group_size;
  bool verify_four_splits = false;
  if constexpr (F == KvFormat::kNVFP4) {
    // The KV head goes in grid x, so the KV heads of a row launch next to each other; in the NHD
    // layout their scales share 32-byte sectors. Grid y holds at most 65535 rows, so larger
    // batches launch in row chunks. num_rows stays the full count, the row pitch of the split
    // partials.
    auto kernel = SparsePagedAttentionKernel<F>;
    size_t smem_bytes = sizeof(SharedStorage<F>);
    // One physical token per slot. Bounds on block counts keep the largest
    // K/V byte offset exchanged by a warp representable by a uint32_t.
    // Speculative draft has three additional columns. Keep the same split
    // order and validate the entire last tile, including those three indices.
    const bool draft = p.topk == 2054 && p.num_rows == 8 && p.num_qo_heads == 24 &&
                       p.num_splits == 13 && p.q_stride_row % 8 == 0 &&
                       reinterpret_cast<uintptr_t>(p.q) % 16 == 0;
    const bool slot_layout = p.seq_lens && !p.gate && (p.topk == 2051 || draft) &&
                             p.group_size == 12 && p.num_tiles == 33 && p.page_size == 1 &&
                             p.q_stride_head == 256 && p.out_stride_head == 256 &&
                             p.data_stride_head == 128 && p.sf_stride_head == 16 &&
                             ((p.num_rows >= 320 && p.num_splits == 1 && p.q_stride_row % 8 == 0 &&
                               reinterpret_cast<uintptr_t>(p.q) % 16 == 0) ||
                              (p.num_rows <= 128 && p.num_splits > 1));
    const bool two_kv_heads = slot_layout && p.num_qo_heads == 24 && p.num_blocks <= (1 << 24) &&
                              p.data_stride_block == 256 && p.sf_stride_block == 32;
    const bool one_kv_head = slot_layout && p.num_qo_heads == 12 && p.num_blocks <= (1 << 25) &&
                             p.data_stride_block == 128 && p.sf_stride_block == 16;
    if ((one_kv_head || two_kv_heads) && GetCudaComputeCapability() == std::make_pair(12, 0)) {
      if (p.num_splits == 1) {
        kernel = one_kv_head ? Sm120SlotAttentionKernel<1> : Sm120SlotAttentionKernel<2>;
        smem_bytes = sizeof(Sm120PrefillStorage);
      } else if (two_kv_heads && p.num_rows == 24 && p.num_splits == 4 && p.q_stride_row % 8 == 0 &&
                 reinterpret_cast<uintptr_t>(p.q) % 16 == 0) {
        verify_four_splits = true;
        kernel = Sm120SlotAttentionKernel<2, 4>;
      } else if (p.num_splits == 11) {
        kernel = one_kv_head ? Sm120SlotAttentionKernel<1, 11> : Sm120SlotAttentionKernel<2, 11>;
      } else if (two_kv_heads && p.num_rows == 8 && p.num_splits == 13 && p.q_stride_row % 8 == 0 &&
                 reinterpret_cast<uintptr_t>(p.q) % 16 == 0) {
        // Eight rows and two KV heads give 208 CTAs. Keep the existing split and merge order.
        smem_bytes = sizeof(Sm120PrefillStorage);
        kernel = draft ? Sm120SlotAttentionKernel<2, 13, 2054> : Sm120SlotAttentionKernel<2, 13>;
      } else if (p.num_splits == 33 && p.q_stride_row % 8 == 0 &&
                 reinterpret_cast<uintptr_t>(p.q) % 16 == 0) {
        // Only compact storage reads Q in 16-byte vectors.
        smem_bytes = sizeof(Sm120PrefillStorage);
        kernel = one_kv_head ? Sm120SlotAttentionKernel<1, 33> : Sm120SlotAttentionKernel<2, 33>;
      } else {
        kernel = one_kv_head ? Sm120SlotAttentionKernel<1, 0> : Sm120SlotAttentionKernel<2, 0>;
      }
      status =
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
      if (status != cudaSuccess) return status;
    }
    // One flag per group of four consecutive queries. Validation and consumption
    // are ordered on the caller's stream, including after a graph replay.
    if (two_kv_heads && prefix_mask && p.num_splits == 1 &&
        GetCudaComputeCapability() == std::make_pair(12, 0)) {
      const int groups = min(p.num_rows, 2048) / 4;
      Sm120CheckPrefix<<<groups, 256, 0, stream>>>(p, prefix_mask);
      status = cudaGetLastError();
      if (status != cudaSuccess) return status;
      Sm120JoinedPrefill<<<dim3(2, p.num_rows), kNumThreads, smem_bytes, stream>>>(p, groups,
                                                                                   prefix_mask);
      return cudaGetLastError();
    }
    constexpr int kMaxRows = 65535;
    for (int row0 = 0; row0 < p.num_rows; row0 += kMaxRows) {
      Params chunk = p;
      chunk.q += row0 * p.q_stride_row;
      chunk.indices += row0 * p.indices_stride_row;
      if (chunk.seq_lens) chunk.seq_lens += row0;
      chunk.token_to_req += row0;
      if (chunk.gate) chunk.gate += int64_t(row0) * p.num_qo_heads * kHeadDim;
      chunk.out += row0 * p.out_stride_row;
      if (p.num_splits > 1) {
        chunk.partial_out += int64_t(row0) * p.num_qo_heads * kHeadDim;
        chunk.partial_lse += int64_t(row0) * p.num_qo_heads;
      }
      const dim3 grid(num_kv_heads, min(p.num_rows - row0, kMaxRows), p.num_splits);
      kernel<<<grid, kNumThreads, smem_bytes, stream>>>(chunk);
      status = cudaGetLastError();
      if (status != cudaSuccess) return status;
    }
  } else {
    const dim3 grid(p.num_rows, num_kv_heads, p.num_splits);
    SparsePagedAttentionKernel<F><<<grid, kNumThreads, sizeof(SharedStorage<F>), stream>>>(p);
  }
  if (p.num_splits > 1) {
    const MergeParams merge{p.gate,           p.out,
                            p.partial_out,    p.partial_lse,
                            p.out_stride_row, p.out_stride_head,
                            p.num_rows,       p.num_qo_heads,
                            p.num_splits};
    const int warps = min(int(kMergeWarps<F>), (p.num_splits + kMergeDepth - 1) / kMergeDepth);
    const size_t acc_bytes = F == KvFormat::kNVFP4 ? 0 : warps * kHeadDim * sizeof(float);
    const dim3 grid(p.num_rows, p.num_qo_heads);
    if constexpr (F == KvFormat::kNVFP4) {
      if (verify_four_splits) {
        // Load all four partials together. Preserve the single-warp accumulation order.
        MergeKernel<F, true, 4><<<grid, 32, 0, stream>>>(merge);
        return cudaGetLastError();
      }
      if (warps == 1) {
        MergeKernel<F, true><<<grid, 32, 0, stream>>>(merge);
        return cudaGetLastError();
      }
    }
    MergeKernel<F><<<grid, 32 * warps, acc_bytes, stream>>>(merge);
  }
  return cudaGetLastError();
}

}  // namespace qsa_sparse_paged
}  // namespace flashinfer

#endif  // FLASHINFER_ATTENTION_QSA_SPARSE_PAGED_CUH_
