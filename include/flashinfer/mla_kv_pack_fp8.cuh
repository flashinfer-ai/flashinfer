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
#ifndef FLASHINFER_MLA_KV_PACK_FP8_CUH_
#define FLASHINFER_MLA_KV_PACK_FP8_CUH_

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace flashinfer {

// Fused MLA context K/V pack: bf16 [k_nope | v] per head + shared bf16 k_pe
// -> fp8 e4m3 key = [k_nope | k_pe broadcast] and fp8 e4m3 value = v, in one
// pass over HBM. The conversion is the saturating e4m3 cast
// (cvt.rn.satfinite: RNE, finite overflow and +-inf -> +-448, NaN -> 0x7F),
// i.e. torch >= 2.13 Tensor.to(float8_e4m3fn) on the GPU.
//
// Head geometry is fixed at (nope 128 | v 128) x rope 64 (MLA layout);
// the head COUNT is a runtime argument, with a fully unrolled instantiation
// for 12 local heads (96 heads / TP8) plus multi-warp head splitting for
// small token counts and batched load hoisting for high head counts.
namespace mla_kv_pack {

constexpr int kNopeDim = 128;
constexpr int kRopeDim = 64;
constexpr int kVDim = 128;
constexpr int kKVDim = kNopeDim + kVDim;     // 256 bf16 per head in
constexpr int kQKDim = kNopeDim + kRopeDim;  // 192 fp8 per head out
constexpr int kWarpsPerBlock = 8;
constexpr int kThreads = 32 * kWarpsPerBlock;

// 16 B granules per head/row.
constexpr int kKVUint4PerHead = kKVDim * 2 / 16;     // 32
constexpr int kKeyUint2PerHead = kQKDim / 8;         // 24
constexpr int kValUint2PerHead = kVDim / 8;          // 16
constexpr int kRopeUint4PerRow = kRopeDim * 2 / 16;  // 8

// Eight bf16 (one 16 B load) -> eight e4m3 (saturating RNE), packed into 8 B.
// bf16 -> f32 is an exact bit shift, so the f32-source cvt (PTX ISA 7.8+,
// every CUDA >= 11.8 toolkit) gives the same bytes as a bf16x2-source cvt
// while building on the deployment toolkit; the first source operand lands in
// the high byte (element 1). The four 16-bit results are packed with explicit
// mov.b32 register pairs instead of shift/or arithmetic.
__device__ __forceinline__ uint2 cvt_octet_satfinite(const uint4 bits) {
  uint2 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  // No fp8 cvt before sm_89; the Python guard never dispatches here. The asm
  // is excluded (not just skipped) so ptxas never sees it for older targets.
  __trap();
  out = make_uint2(0u, 0u);
#else
  asm("{\n\t"
      ".reg .b16 p0, p1, p2, p3;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 p0, %2, %3;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 p1, %4, %5;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 p2, %6, %7;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 p3, %8, %9;\n\t"
      "mov.b32 %0, {p0, p1};\n\t"
      "mov.b32 %1, {p2, p3};\n\t"
      "}"
      : "=r"(out.x), "=r"(out.y)
      : "f"(__uint_as_float(bits.x & 0xFFFF0000u)), "f"(__uint_as_float(bits.x << 16)),
        "f"(__uint_as_float(bits.y & 0xFFFF0000u)), "f"(__uint_as_float(bits.y << 16)),
        "f"(__uint_as_float(bits.z & 0xFFFF0000u)), "f"(__uint_as_float(bits.z << 16)),
        "f"(__uint_as_float(bits.w & 0xFFFF0000u)), "f"(__uint_as_float(bits.w << 16)));
#endif
  return out;
}

// Specialized 12-local-head single-warp-per-token kernel for medium/large token
// counts. Hoists all 6 head-pair loads (12 x 16 B) per warp and computes a
// single per-lane output base pointer and stride so the 16 B stores issue
// without per-pair key/value branch divergence.
template <int kWPB, int kMinBlocks>
__global__ __launch_bounds__(32 * kWPB, kMinBlocks) void MLAKVPackFP8H12Kernel(
    const uint4* __restrict__ kv, const uint4* __restrict__ pe, uint2* __restrict__ key,
    uint2* __restrict__ value, int64_t tokens) {
  constexpr int kLocalHeads = 12;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int64_t token = static_cast<int64_t>(blockIdx.x) * kWPB + warp;
  const int64_t token_stride = static_cast<int64_t>(gridDim.x) * kWPB;

  const int rope_piece = lane & 7;
  const int rope_head_group = lane >> 3;
  const int head_select = lane >> 4;
  const int sub = lane & 15;
  const int is_value = sub >> 3;
  const int piece = sub & 7;

  const int64_t dst_step = is_value ? (2LL * kValUint2PerHead) : (2LL * kKeyUint2PerHead);

  for (; token < tokens; token += token_stride) {
    const uint4* kv_row = kv + token * (static_cast<int64_t>(kLocalHeads) * kKVUint4PerHead);
    uint2* key_row = key + token * (static_cast<int64_t>(kLocalHeads) * kKeyUint2PerHead);
    uint2* value_row = value + token * (static_cast<int64_t>(kLocalHeads) * kValUint2PerHead);

    uint2 rope = make_uint2(0, 0);
    if (lane < 8) rope = cvt_octet_satfinite(pe[token * kRopeUint4PerRow + lane]);

    const uint4* base_src = kv_row + head_select * kKVUint4PerHead + sub * 2;
    uint2* dst_base = is_value ? (value_row + head_select * kValUint2PerHead + piece * 2)
                               : (key_row + head_select * kKeyUint2PerHead + piece * 2);

    uint4 s0[6];
    uint4 s1[6];
#pragma unroll
    for (int p = 0; p < 6; p++) {
      const uint4* src = base_src + p * (2 * kKVUint4PerHead);
      s0[p] = src[0];
      s1[p] = src[1];
    }
#pragma unroll
    for (int p = 0; p < 6; p++) {
      const uint2 lo = cvt_octet_satfinite(s0[p]);
      const uint2 hi = cvt_octet_satfinite(s1[p]);
      *reinterpret_cast<uint4*>(dst_base + p * dst_step) = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }

    uint2 rope_piece_value;
    rope_piece_value.x = __shfl_sync(0xffffffffu, rope.x, rope_piece);
    rope_piece_value.y = __shfl_sync(0xffffffffu, rope.y, rope_piece);
#pragma unroll
    for (int head = rope_head_group; head < kLocalHeads; head += 4) {
      key_row[head * kKeyUint2PerHead + (kNopeDim / 8) + rope_piece] = rope_piece_value;
    }
  }
}

// General fused MLA pack kernel with 2D (token-block, head-slice) parallelism
// and compile-time batched head-pair load hoisting (kBatch pairs = 2*kBatch
// 16 B loads in flight per warp). Partitioning head_pairs on the host into
// (base_pairs, rem_pairs) avoids integer division on the GPU; each warp owns a
// contiguous even-aligned head slice [head_start, head_end) and computes one
// branchless output base pointer for its key or value half-warp.
template <int kWPB, int kMinBlocks, int kBatch>
__global__ __launch_bounds__(32 * kWPB, kMinBlocks) void MLAKVPackFP8SplitKernel(
    const uint4* __restrict__ kv, const uint4* __restrict__ pe, uint2* __restrict__ key,
    uint2* __restrict__ value, int64_t tokens, int num_heads, int base_pairs, int rem_pairs) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int64_t token = static_cast<int64_t>(blockIdx.x) * kWPB + warp;
  const int64_t token_stride = static_cast<int64_t>(gridDim.x) * kWPB;

  const int rope_piece = lane & 7;
  const int rope_head_group = lane >> 3;
  const int head_select = lane >> 4;
  const int sub = lane & 15;
  const int is_value = sub >> 3;
  const int piece = sub & 7;

  const int by = blockIdx.y;
  const int pair_start = by * base_pairs + (by < rem_pairs ? by : rem_pairs);
  const int pair_count = base_pairs + (by < rem_pairs ? 1 : 0);
  const int head_start = pair_start << 1;
  const int head_end_raw = head_start + (pair_count << 1);
  const int head_end = head_end_raw < num_heads ? head_end_raw : num_heads;

  const int64_t kv_row_stride = static_cast<int64_t>(num_heads) * kKVUint4PerHead;
  const int64_t key_row_stride = static_cast<int64_t>(num_heads) * kKeyUint2PerHead;
  const int64_t val_row_stride = static_cast<int64_t>(num_heads) * kValUint2PerHead;
  const int64_t dst_step = is_value ? (2LL * kValUint2PerHead) : (2LL * kKeyUint2PerHead);

  for (; token < tokens; token += token_stride) {
    const uint4* kv_row = kv + token * kv_row_stride;
    uint2* key_row = key + token * key_row_stride;
    uint2* value_row = value + token * val_row_stride;

    uint2 rope = make_uint2(0, 0);
    if (lane < 8) rope = cvt_octet_satfinite(pe[token * kRopeUint4PerRow + lane]);

    const int first_head = head_start + head_select;
    const uint4* base_src = kv_row + static_cast<int64_t>(first_head) * kKVUint4PerHead + sub * 2;
    uint2* dst_base = is_value ? (value_row + static_cast<int64_t>(first_head) * kValUint2PerHead +
                                  piece * 2)
                               : (key_row + static_cast<int64_t>(first_head) * kKeyUint2PerHead +
                                  piece * 2);

    int p = 0;
    for (; p + kBatch <= pair_count; p += kBatch) {
      uint4 s0[kBatch];
      uint4 s1[kBatch];
      // When head_end is odd (only possible for odd num_heads on the last y-slice),
      // the final pair's odd half-warp (head == head_end) is out of bounds.
      if (head_start + ((p + kBatch) << 1) <= head_end) {
#pragma unroll
        for (int b = 0; b < kBatch; b++) {
          const uint4* src = base_src + static_cast<int64_t>(p + b) * (2 * kKVUint4PerHead);
          s0[b] = src[0];
          s1[b] = src[1];
        }
#pragma unroll
        for (int b = 0; b < kBatch; b++) {
          const uint2 lo = cvt_octet_satfinite(s0[b]);
          const uint2 hi = cvt_octet_satfinite(s1[b]);
          *reinterpret_cast<uint4*>(dst_base + static_cast<int64_t>(p + b) * dst_step) =
              make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
      } else {
#pragma unroll
        for (int b = 0; b < kBatch; b++) {
          const int head = first_head + ((p + b) << 1);
          if (head < head_end) {
            const uint4* src = base_src + static_cast<int64_t>(p + b) * (2 * kKVUint4PerHead);
            const uint2 lo = cvt_octet_satfinite(src[0]);
            const uint2 hi = cvt_octet_satfinite(src[1]);
            *reinterpret_cast<uint4*>(dst_base + static_cast<int64_t>(p + b) * dst_step) =
                make_uint4(lo.x, lo.y, hi.x, hi.y);
          }
        }
      }
    }
    for (int head = head_start + (p << 1) + head_select; head < head_end; head += 2) {
      const int rel_pair = (head - first_head) >> 1;
      const uint4* src = base_src + static_cast<int64_t>(rel_pair) * (2 * kKVUint4PerHead);
      const uint2 lo = cvt_octet_satfinite(src[0]);
      const uint2 hi = cvt_octet_satfinite(src[1]);
      *reinterpret_cast<uint4*>(dst_base + static_cast<int64_t>(rel_pair) * dst_step) =
          make_uint4(lo.x, lo.y, hi.x, hi.y);
    }

    uint2 rope_piece_value;
    rope_piece_value.x = __shfl_sync(0xffffffffu, rope.x, rope_piece);
    rope_piece_value.y = __shfl_sync(0xffffffffu, rope.y, rope_piece);
    for (int head = head_start + rope_head_group; head < head_end; head += 4) {
      key_row[static_cast<int64_t>(head) * kKeyUint2PerHead + (kNopeDim / 8) + rope_piece] =
          rope_piece_value;
    }
  }
}

struct LaunchPlan {
  int warps_per_block;
  int warps_per_token;
  int base_pairs;
  int rem_pairs;
  // 0: H12<8,2>, 1: H12<4,4>, 2: Split<4,4,4>, 3: Split<8,2,2>, 4: Split<8,2,8>
  int kind;
};

inline LaunchPlan select_launch_plan(int64_t tokens, int num_heads) {
  const int head_pairs = (num_heads + 1) >> 1;
  if (num_heads == 12 && tokens >= 256) {
    return {tokens < 2048 ? 4 : 8, 1, head_pairs, 0, tokens < 2048 ? 1 : 0};
  }

  // Small token counts under-saturate SMs with 1 warp/token. Split head pairs
  // across gridDim.y warps so all SMs stay busy without shrinking any warp
  // below its minimum useful head-pair granularity.
  if (tokens <= 512 && head_pairs >= 2) {
    const int64_t total_pairs = tokens * static_cast<int64_t>(head_pairs);
    const int min_pairs = (total_pairs <= 512 || (tokens <= 32 && head_pairs >= 16)) ? 1 : 2;
    const int max_wpt_raw = head_pairs / min_pairs;
    const int max_wpt = max_wpt_raw > 32 ? 32 : max_wpt_raw;
    if (max_wpt >= 2) {
      const int64_t target_warps =
          (tokens <= 256 && head_pairs >= 16) ? 1024 : (min_pairs == 1 ? 512 : 768);
      int wpt = static_cast<int>((target_warps + tokens - 1) / tokens);
      if (wpt > max_wpt) wpt = max_wpt;
      if (wpt >= 2) {
        return {4, wpt, head_pairs / wpt, head_pairs % wpt, 2};
      }
    }
  }

  // Single warp per token: hoist 8 head-pairs (16 x 16 B loads = 8 KB/warp)
  // for high head counts (>= 48 heads) that stream from HBM; keep 2-pair
  // batching for moderate head counts to preserve occupancy in L2.
  const int kind = head_pairs >= 24 ? 4 : 3;
  return {8, 1, head_pairs, 0, kind};
}

}  // namespace mla_kv_pack

/*!
 * \brief Launch the fused bf16 -> saturating-e4m3 MLA context K/V pack.
 * \param kv_nope [tokens, num_heads, 256] bf16, contiguous ([k_nope | v] per head)
 * \param k_pe    [tokens, 64] bf16, contiguous (shared across heads)
 * \param key     [tokens, num_heads, 192] fp8 e4m3, contiguous (out)
 * \param value   [tokens, num_heads, 128] fp8 e4m3, contiguous (out)
 */
inline cudaError_t MLAKVPackFP8(const void* kv_nope, const void* k_pe, void* key, void* value,
                                int64_t tokens, int num_heads, cudaStream_t stream) {
  using namespace mla_kv_pack;
  if (tokens <= 0) return cudaSuccess;
  if (num_heads <= 0) return cudaErrorInvalidValue;
  const uint4* kv = static_cast<const uint4*>(kv_nope);
  const uint4* pe = static_cast<const uint4*>(k_pe);
  uint2* k = static_cast<uint2*>(key);
  uint2* v = static_cast<uint2*>(value);
  const LaunchPlan plan = select_launch_plan(tokens, num_heads);
  const int64_t blocks64 = (tokens + plan.warps_per_block - 1) / plan.warps_per_block;
  const unsigned blocks_x =
      static_cast<unsigned>(blocks64 > 0x7fffffffLL ? 0x7fffffffLL : blocks64);
  const dim3 grid(blocks_x, static_cast<unsigned>(plan.warps_per_token));
  const unsigned threads = static_cast<unsigned>(32 * plan.warps_per_block);

  switch (plan.kind) {
    case 0:
      MLAKVPackFP8H12Kernel<8, 2><<<grid, threads, 0, stream>>>(kv, pe, k, v, tokens);
      break;
    case 1:
      MLAKVPackFP8H12Kernel<4, 4><<<grid, threads, 0, stream>>>(kv, pe, k, v, tokens);
      break;
    case 2:
      MLAKVPackFP8SplitKernel<4, 4, 4><<<grid, threads, 0, stream>>>(
          kv, pe, k, v, tokens, num_heads, plan.base_pairs, plan.rem_pairs);
      break;
    case 3:
      MLAKVPackFP8SplitKernel<8, 2, 2><<<grid, threads, 0, stream>>>(
          kv, pe, k, v, tokens, num_heads, plan.base_pairs, plan.rem_pairs);
      break;
    default:
      MLAKVPackFP8SplitKernel<8, 2, 8><<<grid, threads, 0, stream>>>(
          kv, pe, k, v, tokens, num_heads, plan.base_pairs, plan.rem_pairs);
      break;
  }
  return cudaGetLastError();
}

}  // namespace flashinfer

#endif  // FLASHINFER_MLA_KV_PACK_FP8_CUH_
