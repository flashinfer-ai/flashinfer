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

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "flashinfer/trtllm/common/config.h"
#include "tensorrt_llm/common/cudaUtils.h"

#if defined(ENABLE_BF16) && defined(ENABLE_FP8) && defined(COMPILE_HOPPER_TMA_GEMMS)

TRTLLM_NAMESPACE_BEGIN

namespace kernels::cutlass_kernels {

namespace sm90_fp8_bs_smallt {

constexpr int kMaxTokens = 8;
constexpr int kMaxTopK = 16;
constexpr int64_t kMaxDirectWeightBytes = 224LL << 20;  // 224 MiB active-weight roofline cutoff
constexpr size_t kMaxStaticSmemBytes = 48 * 1024;
constexpr size_t kFc2StageAllMaxBytes = 36 * 1024;
constexpr int kFc2ChunkElemsFallback = 2048;

__device__ __forceinline__ void sync_pdl() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void trigger_pdl() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ uint4 ld_global_nc_na_256b(void const* ptr) {
  uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
#else
  v = *reinterpret_cast<uint4 const*>(ptr);
#endif
  return v;
}

__device__ __forceinline__ void unpack_e4m3x4(uint32_t v, __half2& lo, __half2& hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t a, b;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a) : "h"(static_cast<uint16_t>(v & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(b) : "h"(static_cast<uint16_t>(v >> 16)));
  lo = *reinterpret_cast<__half2*>(&a);
  hi = *reinterpret_cast<__half2*>(&b);
#else
  __half2_raw const ra =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v & 0xFFFFu), __NV_E4M3);
  __half2_raw const rb =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v >> 16), __NV_E4M3);
  lo = ra;
  hi = rb;
#endif
}

// Compute 16-element dot product between raw E4M3 weights (in [-448, 448]) and
// 1x128 E4M3-quantized activations unpacked to FP16 scaled by 2^-6 (peak |x| <= 7.0).
// Accumulate in FP32 to match WGMMA FP32 accumulators and avoid FP16 cancellation error.
__device__ __forceinline__ float dot16_e4m3_h2(uint4 w, uint4 x_lo, uint4 x_hi) {
  __half2 const* x0 = reinterpret_cast<__half2 const*>(&x_lo);
  __half2 const* x1 = reinterpret_cast<__half2 const*>(&x_hi);
  __half2 a, b;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  auto accum2 = [](__half2 u, __half2 v, float& s0, float& s1) {
    float2 const fu = __half22float2(u);
    float2 const fv = __half22float2(v);
    s0 = fmaf(fu.x, fv.x, s0);
    s1 = fmaf(fu.y, fv.y, s1);
  };
  unpack_e4m3x4(w.x, a, b);
  accum2(a, x0[0], acc0, acc1);
  accum2(b, x0[1], acc0, acc1);
  unpack_e4m3x4(w.y, a, b);
  accum2(a, x0[2], acc0, acc1);
  accum2(b, x0[3], acc0, acc1);
  unpack_e4m3x4(w.z, a, b);
  accum2(a, x1[0], acc0, acc1);
  accum2(b, x1[1], acc0, acc1);
  unpack_e4m3x4(w.w, a, b);
  accum2(a, x1[2], acc0, acc1);
  accum2(b, x1[3], acc0, acc1);
  return acc0 + acc1;
}

__device__ __forceinline__ float fast_silu(float g) { return g / (1.0f + __expf(-g)); }

// Quantize one 128-element BF16 K-block to DeepSeek 1x128 E4M3 (matching the grouped
// DeepGEMM path's activation quantization semantics) using a half-warp (16 lanes x 8 BF16),
// then unpack to FP16 scaled by 2^-6 (exact exponent shift, zero mantissa rounding, peak 7.0).
// Returns blk_scale = (clamped_amax / 448.0) * 64.0 = clamped_amax / 7.0 via out_blk_scale.
__device__ __forceinline__ void quantize_bf16_block128_to_h2(uint4 raw, unsigned half_mask,
                                                             uint4& out_h2, float& out_blk_scale) {
  __nv_bfloat162 const* bp = reinterpret_cast<__nv_bfloat162 const*>(&raw);
  float2 const f0 = __bfloat1622float2(bp[0]);
  float2 const f1 = __bfloat1622float2(bp[1]);
  float2 const f2 = __bfloat1622float2(bp[2]);
  float2 const f3 = __bfloat1622float2(bp[3]);
  float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
#pragma unroll
  for (int off = 8; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, off));
  }
  float inv_s = 1.0f;
  float blk_s = 1.0f;
  if (amax > 0.0f && isfinite(amax)) {
    float const clamped = fmaxf(amax, 1e-10f);
    inv_s = 448.0f / clamped;
    blk_s = clamped * (64.0f / 448.0f);
  } else if (amax == 0.0f) {
    inv_s = 0.0f;
    blk_s = 0.0f;
  }
  __half2 const kScaleDown = __float2half2_rn(0.015625f);  // 2^-6: exact power of 2
  auto quant_pair = [&](float2 f) -> __half2 {
    float const x0 = f.x * inv_s;
    float const x1 = f.y * inv_s;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t q;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q) : "f"(x0), "f"(x1));
    uint32_t h_raw;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_raw) : "h"(q));
    __half2 const h = *reinterpret_cast<__half2*>(&h_raw);
#else
    __nv_fp8x2_storage_t const q =
        __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    __half2 const h = __nv_cvt_fp8x2_to_halfraw2(q, __NV_E4M3);
#endif
    return __hmul2(h, kScaleDown);
  };
  __half2* hp = reinterpret_cast<__half2*>(&out_h2);
  hp[0] = quant_pair(f0);
  hp[1] = quant_pair(f1);
  hp[2] = quant_pair(f2);
  hp[3] = quant_pair(f3);
  out_blk_scale = blk_s;
}

// ============================================================================
// Pre-Quantization Helpers (Eliminate Redundant Per-CTA Activation Quantization)
// ============================================================================

// Quantize BF16 [R, K] once into pre-packed chunked FP16*2^-6 uint4 layout and FP32 block scales.
// When topk_ids != nullptr (used for Hb[S, I]), skips slots routed to non-local experts.
template <int LANES_PER_CHUNK>
__global__ void sm90_fp8_bs_smallt_prequant_h2_kernel(
    __nv_bfloat16 const* __restrict__ src, uint4* __restrict__ dst_u4, float* __restrict__ dst_s,
    int const* __restrict__ topk_ids, int R, int K, int start_expert, int num_experts_per_node) {
  sync_pdl();

  int const tid = static_cast<int>(threadIdx.x);
  int const r = static_cast<int>(blockIdx.y);
  bool active = (r < R);
  if (active && topk_ids != nullptr) {
    int const e_local = topk_ids[r] - start_expert;
    active = (e_local >= 0 && e_local < num_experts_per_node);
  }
  if (active) {
    constexpr int kChunkKbs = LANES_PER_CHUNK / 8;
    int const Sk = K >> 7;
    int const num_chunks = (Sk + kChunkKbs - 1) / kChunkKbs;
    int const hw = tid >> 4;
    int const hl = tid & 15;
    unsigned const half_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int const kb = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 4) + hw;
    if (kb < Sk) {
      uint4 const raw =
          reinterpret_cast<uint4 const*>(src + static_cast<size_t>(r) * K)[kb * 16 + hl];
      uint4 out_v;
      float blk_s;
      quantize_bf16_block128_to_h2(raw, half_mask, out_v, blk_s);
      int const chunk = kb / kChunkKbs;
      int const kb_in_chunk = kb - chunk * kChunkKbs;
      int const owner = (kb_in_chunk << 3) | (hl >> 1);
      int const half_sel = hl & 1;
      size_t const row_stride_u4 = static_cast<size_t>(num_chunks) * (2 * LANES_PER_CHUNK);
      dst_u4[static_cast<size_t>(r) * row_stride_u4 +
             static_cast<size_t>(chunk) * (2 * LANES_PER_CHUNK) + half_sel * LANES_PER_CHUNK +
             owner] = out_v;
      if (hl == 0) {
        dst_s[static_cast<size_t>(r) * Sk + kb] = blk_s;
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    trigger_pdl();
  }
}

// ============================================================================
// Direct Small-T Decode Kernels (2-Row FC1+SwiGLU -> 4-Row FC2+Reduce)
// ============================================================================

// FC1 + fused SwiGLU (rows [0:I] = up, rows [I:2I] = gate -> silu(gate) * up).
// Grid: (tiles_n, T * KTOP), Block: 128 threads (4 warps, 64 regs/thread, 0 spills).
// Each warp computes 2 adjacent even/odd output pairs (j0, j0 + 1) sharing the same
// 128-row weight scale block and SMEM-staged pre-quantized X[t], issuing 4 coalesced
// 512B warp loads per chunk.
__global__ __launch_bounds__(128, 8) void sm90_fp8_bs_smallt_fc1_direct_kernel(
    uint4 const* __restrict__ Xq_u4, float const* __restrict__ Xs, uint8_t const* __restrict__ W13,
    float const* __restrict__ W13S, int const* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ Hb, int H, int I, int Sh, int Sn1, int KTOP, int start_expert,
    int num_experts_per_node) {
  sync_pdl();

  int const tid = static_cast<int>(threadIdx.x);
  int const slot = static_cast<int>(blockIdx.y);
  int const e_local = topk_ids[slot] - start_expert;
  if (e_local < 0 || e_local >= num_experts_per_node) {
    if (tid == 0) {
      trigger_pdl();
    }
    return;
  }

  extern __shared__ uint4 smem_fc1[];
  int const num_chunks = (H + 511) >> 9;
  int const row_u4 = num_chunks * 64;
  uint4* const xs_u4 = smem_fc1;
  float* const x_blk_scales = reinterpret_cast<float*>(xs_u4 + row_u4);

  int const t = slot / KTOP;
  uint4 const* const src_u4 = Xq_u4 + static_cast<size_t>(t) * row_u4;
  for (int i = tid; i < row_u4; i += 128) {
    xs_u4[i] = src_u4[i];
  }
  float const* const src_s = Xs + static_cast<size_t>(t) * Sh;
  for (int i = tid; i < Sh; i += 128) {
    x_blk_scales[i] = src_s[i];
  }
  __syncthreads();

  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const lane_kb = lane >> 3;
  int const full_chunks = H >> 9;
  int const n_stride = static_cast<int>(gridDim.x) * 8;
  size_t const w_expert_base = static_cast<size_t>(e_local) * static_cast<size_t>(2 * I) * H;
  size_t const s_expert_base = static_cast<size_t>(e_local) * static_cast<size_t>(Sn1) * Sh;

  for (int j0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 2; j0 < I; j0 += n_stride) {
    uint8_t const* const Wu0 = W13 + w_expert_base + static_cast<size_t>(j0) * H;
    uint8_t const* const Wu1 = Wu0 + H;
    uint8_t const* const Wg0 = Wu0 + static_cast<size_t>(I) * H;
    uint8_t const* const Wg1 = Wg0 + H;
    // j0 is always even and I is a multiple of 128, so j0 and j0 + 1 share one 128-row scale block.
    float const* const Su = W13S + s_expert_base + static_cast<size_t>(j0 >> 7) * Sh;
    float const* const Sg = W13S + s_expert_base + static_cast<size_t>((I + j0) >> 7) * Sh;

    float accU0 = 0.0f;
    float accG0 = 0.0f;
    float accU1 = 0.0f;
    float accG1 = 0.0f;
    for (int c = 0; c < full_chunks; ++c) {
      int const k0 = (c << 9) + (lane << 4);
      uint4 const wu0 = ld_global_nc_na_256b(Wu0 + k0);
      uint4 const wg0 = ld_global_nc_na_256b(Wg0 + k0);
      uint4 const wu1 = ld_global_nc_na_256b(Wu1 + k0);
      uint4 const wg1 = ld_global_nc_na_256b(Wg1 + k0);

      int const kb = (c << 2) + lane_kb;
      float const xs = x_blk_scales[kb];
      float const su = __ldg(Su + kb) * xs;
      float const sg = __ldg(Sg + kb) * xs;

      uint4 const x_lo = xs_u4[c * 64 + lane];
      uint4 const x_hi = xs_u4[c * 64 + 32 + lane];
      accU0 = fmaf(su, dot16_e4m3_h2(wu0, x_lo, x_hi), accU0);
      accG0 = fmaf(sg, dot16_e4m3_h2(wg0, x_lo, x_hi), accG0);
      accU1 = fmaf(su, dot16_e4m3_h2(wu1, x_lo, x_hi), accU1);
      accG1 = fmaf(sg, dot16_e4m3_h2(wg1, x_lo, x_hi), accG1);
    }
    if ((H & 511) != 0) {
      int const k0 = (full_chunks << 9) + (lane << 4);
      if (k0 < H) {
        uint4 const wu0 = ld_global_nc_na_256b(Wu0 + k0);
        uint4 const wg0 = ld_global_nc_na_256b(Wg0 + k0);
        uint4 const wu1 = ld_global_nc_na_256b(Wu1 + k0);
        uint4 const wg1 = ld_global_nc_na_256b(Wg1 + k0);
        int const kb = (full_chunks << 2) + lane_kb;
        float const xs = x_blk_scales[kb];
        float const su = __ldg(Su + kb) * xs;
        float const sg = __ldg(Sg + kb) * xs;
        uint4 const x_lo = xs_u4[full_chunks * 64 + lane];
        uint4 const x_hi = xs_u4[full_chunks * 64 + 32 + lane];
        accU0 = fmaf(su, dot16_e4m3_h2(wu0, x_lo, x_hi), accU0);
        accG0 = fmaf(sg, dot16_e4m3_h2(wg0, x_lo, x_hi), accG0);
        accU1 = fmaf(su, dot16_e4m3_h2(wu1, x_lo, x_hi), accU1);
        accG1 = fmaf(sg, dot16_e4m3_h2(wg1, x_lo, x_hi), accG1);
      }
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      accU0 += __shfl_xor_sync(0xFFFFFFFFu, accU0, off);
      accG0 += __shfl_xor_sync(0xFFFFFFFFu, accG0, off);
      accU1 += __shfl_xor_sync(0xFFFFFFFFu, accU1, off);
      accG1 += __shfl_xor_sync(0xFFFFFFFFu, accG1, off);
    }
    if (lane == 0) {
      __nv_bfloat162 const out2 =
          __float22bfloat162_rn(make_float2(fast_silu(accG0) * accU0, fast_silu(accG1) * accU1));
      *reinterpret_cast<__nv_bfloat162*>(Hb + static_cast<size_t>(slot) * I + j0) = out2;
    }
  }

  __syncthreads();
  if (tid == 0) {
    trigger_pdl();
  }
}

// FC2 + fused top-k weighted reduction directly into BF16 output.
// Grid: (H / ROWS_PER_CTA, T), Block: BLOCK_THREADS (128 for L=8/16, 256 for L=32; 0 spills).
// Each sub-warp of LANES_PER_ROW lanes computes 4 hidden rows (d0..d3) sharing one 128-row
// scale block and pre-quantized Hb in SMEM, issuing 4 LDG.128 per expert and PDL-prefetching
// expert 0's W2 + W2S before cudaGridDependencySynchronize().
template <int LANES_PER_ROW, int BLOCK_THREADS, int MIN_BLOCKS, bool STAGE_ALL_HB>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS) void sm90_fp8_bs_smallt_fc2_direct_kernel(
    uint4 const* __restrict__ Hbq_u4, float const* __restrict__ Hbs, uint8_t const* __restrict__ W2,
    float const* __restrict__ W2S, int const* __restrict__ topk_ids,
    float const* __restrict__ topk_w, __nv_bfloat16* __restrict__ out, int H, int I, int Sh, int Si,
    int KTOP, int start_expert, int num_experts_per_node, bool skip_nonlocal_write) {
  constexpr int kBlockWarps = BLOCK_THREADS / 32;
  constexpr int kSubwarpsPerWarp = 32 / LANES_PER_ROW;
  constexpr int kChunkElems = LANES_PER_ROW * 16;
  constexpr int kChunkKbs = LANES_PER_ROW / 8;

  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const sub_id = lane / LANES_PER_ROW;
  int const sub_lane = lane & (LANES_PER_ROW - 1);
  int const t = static_cast<int>(blockIdx.y);

  // For L=8 (4 subwarps -> 16 rows/warp), L=16 (2 -> 8 rows/warp), L=32 (1 -> 4 rows/warp):
  // warp_d0 is aligned to 4 * kSubwarpsPerWarp which divides 128, so d0..d3 share d_blk.
  int const warp_d0 = (static_cast<int>(blockIdx.x) * kBlockWarps + warp) * (4 * kSubwarpsPerWarp);
  int const d0 = warp_d0 + sub_id;
  int const d1 = d0 + kSubwarpsPerWarp;
  int const d2 = d0 + 2 * kSubwarpsPerWarp;
  int const d3 = d0 + 3 * kSubwarpsPerWarp;
  int const d_blk = d0 >> 7;
  int const j0 = sub_lane << 4;
  int const k_blk0 = sub_lane >> 3;

  __shared__ int s_local_slot[kMaxTopK];
  __shared__ int s_local_eid[kMaxTopK];
  __shared__ float s_local_tw[kMaxTopK];
  __shared__ int s_n_local;

  if (tid == 0) {
    int nl = 0;
    for (int s = 0; s < KTOP; ++s) {
      int const el = topk_ids[t * KTOP + s] - start_expert;
      if (el >= 0 && el < num_experts_per_node) {
        s_local_slot[nl] = s;
        s_local_eid[nl] = el;
        s_local_tw[nl] = (topk_w != nullptr) ? topk_w[t * KTOP + s] : 1.0f;
        ++nl;
      }
    }
    s_n_local = nl;
  }
  __syncthreads();

  int const n_local = s_n_local;
  if (n_local == 0) {
    sync_pdl();
    if (!skip_nonlocal_write && sub_lane == 0) {
      __nv_bfloat16 const zero = __float2bfloat16_rn(0.0f);
      out[static_cast<size_t>(t) * H + d0] = zero;
      out[static_cast<size_t>(t) * H + d1] = zero;
      out[static_cast<size_t>(t) * H + d2] = zero;
      out[static_cast<size_t>(t) * H + d3] = zero;
    }
    __syncthreads();
    if (tid == 0) {
      trigger_pdl();
    }
    return;
  }

  // Prefetch W2 and W2S for local expert 0 (4 rows) while Hb pre-quantization completes (PDL).
  int const e0 = s_local_eid[0];
  size_t const base0 = static_cast<size_t>(e0) * static_cast<size_t>(H) * I;
  uint4 const pre_w0 = ld_global_nc_na_256b(W2 + base0 + static_cast<size_t>(d0) * I + j0);
  uint4 const pre_w1 = ld_global_nc_na_256b(W2 + base0 + static_cast<size_t>(d1) * I + j0);
  uint4 const pre_w2 = ld_global_nc_na_256b(W2 + base0 + static_cast<size_t>(d2) * I + j0);
  uint4 const pre_w3 = ld_global_nc_na_256b(W2 + base0 + static_cast<size_t>(d3) * I + j0);
  float const pre_sc = __ldg(W2S + (static_cast<size_t>(e0) * Sh + d_blk) * Si + k_blk0);

  sync_pdl();

  extern __shared__ uint4 smem_fc2[];
  int const chunks_per_slot = I / kChunkElems;
  int const slot_u4 = chunks_per_slot * (2 * LANES_PER_ROW);
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  if constexpr (STAGE_ALL_HB) {
    uint4* const hb_u4 = smem_fc2;
    float* const hb_blk_scales =
        reinterpret_cast<float*>(hb_u4 + static_cast<size_t>(n_local) * slot_u4);

    int const total_u4 = n_local * slot_u4;
    for (int idx = tid; idx < total_u4; idx += BLOCK_THREADS) {
      int const li = idx / slot_u4;
      int const off = idx - li * slot_u4;
      int const slot = t * KTOP + s_local_slot[li];
      hb_u4[idx] = Hbq_u4[static_cast<size_t>(slot) * slot_u4 + off];
    }
    int const total_s = n_local * Si;
    for (int idx = tid; idx < total_s; idx += BLOCK_THREADS) {
      int const li = idx / Si;
      int const kb = idx - li * Si;
      int const slot = t * KTOP + s_local_slot[li];
      hb_blk_scales[idx] = Hbs[static_cast<size_t>(slot) * Si + kb];
    }
    __syncthreads();

    for (int li = 0; li < n_local; ++li) {
      int const e = s_local_eid[li];
      float const tw = s_local_tw[li];
      uint8_t const* const w_d0 = W2 + (static_cast<size_t>(e) * H + d0) * I;
      uint8_t const* const w_d1 = W2 + (static_cast<size_t>(e) * H + d1) * I;
      uint8_t const* const w_d2 = W2 + (static_cast<size_t>(e) * H + d2) * I;
      uint8_t const* const w_d3 = W2 + (static_cast<size_t>(e) * H + d3) * I;
      float const* const wsc = W2S + (static_cast<size_t>(e) * Sh + d_blk) * Si;
      float const* const hb_sc = hb_blk_scales + li * Si;
      int const slot_chunk_base = li * chunks_per_slot;

      int c = 0;
      if (li == 0) {
        uint4 const x_lo = hb_u4[sub_lane];
        uint4 const x_hi = hb_u4[LANES_PER_ROW + sub_lane];
        float const eff = tw * pre_sc * hb_sc[k_blk0];
        acc0 = fmaf(eff, dot16_e4m3_h2(pre_w0, x_lo, x_hi), acc0);
        acc1 = fmaf(eff, dot16_e4m3_h2(pre_w1, x_lo, x_hi), acc1);
        acc2 = fmaf(eff, dot16_e4m3_h2(pre_w2, x_lo, x_hi), acc2);
        acc3 = fmaf(eff, dot16_e4m3_h2(pre_w3, x_lo, x_hi), acc3);
        c = 1;
      }
      for (; c < chunks_per_slot; ++c) {
        int const k0 = c * kChunkElems + j0;
        uint4 const w0 = ld_global_nc_na_256b(w_d0 + k0);
        uint4 const w1 = ld_global_nc_na_256b(w_d1 + k0);
        uint4 const w2 = ld_global_nc_na_256b(w_d2 + k0);
        uint4 const w3 = ld_global_nc_na_256b(w_d3 + k0);
        int const kb = c * kChunkKbs + k_blk0;
        float const eff = tw * __ldg(wsc + kb) * hb_sc[kb];
        int const idx = (slot_chunk_base + c) * (2 * LANES_PER_ROW);
        uint4 const x_lo = hb_u4[idx + sub_lane];
        uint4 const x_hi = hb_u4[idx + LANES_PER_ROW + sub_lane];
        acc0 = fmaf(eff, dot16_e4m3_h2(w0, x_lo, x_hi), acc0);
        acc1 = fmaf(eff, dot16_e4m3_h2(w1, x_lo, x_hi), acc1);
        acc2 = fmaf(eff, dot16_e4m3_h2(w2, x_lo, x_hi), acc2);
        acc3 = fmaf(eff, dot16_e4m3_h2(w3, x_lo, x_hi), acc3);
      }
    }
  } else {
    // Streaming-SMEM fallback for very large k * I (> 36 KiB): stages one 2048-element
    // chunk of pre-quantized Hb per expert at a time (~4.2 KiB SMEM regardless of I or KTOP).
    uint4* const hb_u4 = smem_fc2;
    float* const hb_blk_scales = reinterpret_cast<float*>(hb_u4 + (kFc2ChunkElemsFallback / 8));

    for (int li = 0; li < n_local; ++li) {
      int const e = s_local_eid[li];
      float const tw = s_local_tw[li];
      int const slot = t * KTOP + s_local_slot[li];
      uint8_t const* const w_d0 = W2 + (static_cast<size_t>(e) * H + d0) * I;
      uint8_t const* const w_d1 = W2 + (static_cast<size_t>(e) * H + d1) * I;
      uint8_t const* const w_d2 = W2 + (static_cast<size_t>(e) * H + d2) * I;
      uint8_t const* const w_d3 = W2 + (static_cast<size_t>(e) * H + d3) * I;
      float const* const wsc = W2S + (static_cast<size_t>(e) * Sh + d_blk) * Si;
      uint4 const* const src_slot_u4 = Hbq_u4 + static_cast<size_t>(slot) * slot_u4;
      float const* const src_slot_s = Hbs + static_cast<size_t>(slot) * Si;

      for (int k_base = 0; k_base < I; k_base += kFc2ChunkElemsFallback) {
        int const chunk_elems = min(kFc2ChunkElemsFallback, I - k_base);
        int const chunk_kbs = chunk_elems >> 7;
        int const kb_offset = k_base >> 7;
        int const local_chunks = chunk_elems / kChunkElems;
        int const chunk_start = k_base / kChunkElems;
        int const chunk_u4 = local_chunks * (2 * LANES_PER_ROW);
        uint4 const* const src_u4 =
            src_slot_u4 + static_cast<size_t>(chunk_start) * (2 * LANES_PER_ROW);
        for (int idx = tid; idx < chunk_u4; idx += BLOCK_THREADS) {
          hb_u4[idx] = src_u4[idx];
        }
        for (int idx = tid; idx < chunk_kbs; idx += BLOCK_THREADS) {
          hb_blk_scales[idx] = src_slot_s[kb_offset + idx];
        }
        __syncthreads();

        int lc = 0;
        if (k_base == 0 && li == 0) {
          uint4 const x_lo = hb_u4[sub_lane];
          uint4 const x_hi = hb_u4[LANES_PER_ROW + sub_lane];
          float const eff = tw * pre_sc * hb_blk_scales[k_blk0];
          acc0 = fmaf(eff, dot16_e4m3_h2(pre_w0, x_lo, x_hi), acc0);
          acc1 = fmaf(eff, dot16_e4m3_h2(pre_w1, x_lo, x_hi), acc1);
          acc2 = fmaf(eff, dot16_e4m3_h2(pre_w2, x_lo, x_hi), acc2);
          acc3 = fmaf(eff, dot16_e4m3_h2(pre_w3, x_lo, x_hi), acc3);
          lc = 1;
        }
        for (; lc < local_chunks; ++lc) {
          int const k0 = k_base + lc * kChunkElems + j0;
          uint4 const w0 = ld_global_nc_na_256b(w_d0 + k0);
          uint4 const w1 = ld_global_nc_na_256b(w_d1 + k0);
          uint4 const w2 = ld_global_nc_na_256b(w_d2 + k0);
          uint4 const w3 = ld_global_nc_na_256b(w_d3 + k0);
          int const lkb = lc * kChunkKbs + k_blk0;
          float const eff = tw * __ldg(wsc + kb_offset + lkb) * hb_blk_scales[lkb];
          uint4 const x_lo = hb_u4[lc * (2 * LANES_PER_ROW) + sub_lane];
          uint4 const x_hi = hb_u4[lc * (2 * LANES_PER_ROW) + LANES_PER_ROW + sub_lane];
          acc0 = fmaf(eff, dot16_e4m3_h2(w0, x_lo, x_hi), acc0);
          acc1 = fmaf(eff, dot16_e4m3_h2(w1, x_lo, x_hi), acc1);
          acc2 = fmaf(eff, dot16_e4m3_h2(w2, x_lo, x_hi), acc2);
          acc3 = fmaf(eff, dot16_e4m3_h2(w3, x_lo, x_hi), acc3);
        }
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int off = LANES_PER_ROW >> 1; off >= 1; off >>= 1) {
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
    acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, off);
    acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, off);
  }
  if (sub_lane == 0) {
    out[static_cast<size_t>(t) * H + d0] = __float2bfloat16_rn(acc0);
    out[static_cast<size_t>(t) * H + d1] = __float2bfloat16_rn(acc1);
    out[static_cast<size_t>(t) * H + d2] = __float2bfloat16_rn(acc2);
    out[static_cast<size_t>(t) * H + d3] = __float2bfloat16_rn(acc3);
  }

  __syncthreads();
  if (tid == 0) {
    trigger_pdl();
  }
}

// ============================================================================
// Host Launch Helpers & Eligibility Logic
// ============================================================================

inline bool is16ByteAligned(void const* p) {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & uintptr_t(15)) == 0;
}

inline size_t alignUp256(size_t n) { return (n + 255) & ~size_t(255); }

// Workspace layout for the small-T direct path:
//   [Hb (BF16, S*I*2)] [Xq_u4 (FP16*2^-6, T*chunks_x*1024)] [Xs (FP32, T*Sh*4)]
//   [Hbq_u4 (FP16*2^-6, S*I*2)] [Hbs (FP32, S*Si*4)]
// Returns 0 when the problem falls outside the small-T envelope.
inline size_t requiredWorkspaceBytes(int64_t num_rows, int64_t hidden_size, int64_t inter_size,
                                     int experts_per_token) {
  if (num_rows < 1 || num_rows > kMaxTokens || experts_per_token < 1 ||
      experts_per_token > kMaxTopK || hidden_size < 128 || hidden_size > INT32_MAX ||
      (hidden_size % 128) != 0 || inter_size < 128 || inter_size > (INT32_MAX / 2) ||
      (inter_size % 128) != 0) {
    return 0;
  }
  int64_t const route_count = num_rows * static_cast<int64_t>(experts_per_token);
  if (hidden_size > (kMaxDirectWeightBytes / (route_count * 3)) / inter_size) {
    return 0;
  }
  size_t const T = static_cast<size_t>(num_rows);
  size_t const H = static_cast<size_t>(hidden_size);
  size_t const I = static_cast<size_t>(inter_size);
  size_t const S = static_cast<size_t>(route_count);
  size_t const Sh = H >> 7;
  size_t const Si = I >> 7;
  size_t const num_chunks_x = (H + 511) >> 9;
  size_t off = 0;
  off += alignUp256(S * I * sizeof(__nv_bfloat16));          // Hb
  off += alignUp256(T * num_chunks_x * 64 * sizeof(uint4));  // Xq_u4
  off += alignUp256(T * Sh * sizeof(float));                 // Xs
  off += alignUp256(S * I * sizeof(__half));  // Hbq_u4 (exact: chunks * 2 * L * 16 == I * 2)
  off += alignUp256(S * Si * sizeof(float));  // Hbs
  return off;
}

inline int selectDirectFc1TilesN(int I, int S, int sm_count) {
  int const max_tiles_n = I / 8;
  int const target_ctas = sm_count * 6;
  if (max_tiles_n * S <= sm_count * 8) {
    return max_tiles_n;
  }
  int best = max_tiles_n;
  for (int div = 2; div <= max_tiles_n; div *= 2) {
    if (max_tiles_n % div != 0) {
      break;
    }
    int const cand = max_tiles_n / div;
    if (cand * S >= target_ctas) {
      best = cand;
    } else {
      break;
    }
  }
  return best;
}

template <int LANES_PER_ROW, int BLOCK_THREADS, int MIN_BLOCKS>
inline void launchDirectFc2Impl(__nv_bfloat16 const* hb, uint4* hbq_u4, float* hbs,
                                uint8_t const* w2, float const* w2_scales, int const* topk_ids,
                                float const* topk_w, __nv_bfloat16* out, int T, int H, int I,
                                int Sh, int Si, int KTOP, int S, int start_expert,
                                int num_experts_per_node, bool skip_nonlocal_write, bool enable_pdl,
                                cudaStream_t stream) {
  constexpr int kBlockWarps = BLOCK_THREADS / 32;
  constexpr int kSubwarpsPerWarp = 32 / LANES_PER_ROW;
  constexpr int kRowsPerCta = kBlockWarps * 4 * kSubwarpsPerWarp;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = enable_pdl ? 1 : 0;

  // Pre-quantize Hb[S, I] once for local slots (PDL-overlapped with FC1 and FC2).
  {
    cudaLaunchConfig_t qcfg{};
    qcfg.gridDim = dim3(static_cast<unsigned int>((Si + 7) / 8), static_cast<unsigned int>(S));
    qcfg.blockDim = dim3(128);
    qcfg.dynamicSmemBytes = 0;
    qcfg.stream = stream;
    qcfg.attrs = &attr;
    qcfg.numAttrs = 1;
    cudaLaunchKernelEx(&qcfg, sm90_fp8_bs_smallt_prequant_h2_kernel<LANES_PER_ROW>, hb, hbq_u4, hbs,
                       topk_ids, S, I, start_expert, num_experts_per_node);
  }

  size_t const all_hb_smem = static_cast<size_t>(KTOP) * (static_cast<size_t>(I) * sizeof(__half) +
                                                          static_cast<size_t>(Si) * sizeof(float));
  bool const stage_all = (all_hb_smem <= kFc2StageAllMaxBytes);
  size_t const smem_bytes =
      stage_all ? all_hb_smem
                : (static_cast<size_t>(kFc2ChunkElemsFallback) * sizeof(__half) +
                   static_cast<size_t>(kFc2ChunkElemsFallback / 128) * sizeof(float));

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<unsigned int>(H / kRowsPerCta), static_cast<unsigned int>(T));
  cfg.blockDim = dim3(BLOCK_THREADS);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  if (stage_all) {
    cudaLaunchKernelEx(
        &cfg, sm90_fp8_bs_smallt_fc2_direct_kernel<LANES_PER_ROW, BLOCK_THREADS, MIN_BLOCKS, true>,
        hbq_u4, hbs, w2, w2_scales, topk_ids, topk_w, out, H, I, Sh, Si, KTOP, start_expert,
        num_experts_per_node, skip_nonlocal_write);
  } else {
    cudaLaunchKernelEx(
        &cfg, sm90_fp8_bs_smallt_fc2_direct_kernel<LANES_PER_ROW, BLOCK_THREADS, MIN_BLOCKS, false>,
        hbq_u4, hbs, w2, w2_scales, topk_ids, topk_w, out, H, I, Sh, Si, KTOP, start_expert,
        num_experts_per_node, skip_nonlocal_write);
  }
}

inline bool tryLaunchSm90Fp8BlockScaleSmallTMoe(
    __nv_bfloat16 const* input_activations, __nv_fp8_e4m3 const* fc1_expert_weights,
    float const* fc1_scales, __nv_fp8_e4m3 const* fc2_expert_weights, float const* fc2_scales,
    int const* token_selected_experts, float const* token_final_scales, __nv_bfloat16* final_output,
    char* workspace_ptr, int64_t num_rows, int64_t hidden_size, int64_t inter_size,
    int num_experts_per_node, int start_expert, int experts_per_token, bool skip_nonlocal_write,
    bool enable_pdl, cudaStream_t stream) {
  if (num_rows < 1 || num_rows > kMaxTokens || experts_per_token < 1 ||
      experts_per_token > kMaxTopK || hidden_size < 128 || hidden_size > INT32_MAX ||
      (hidden_size % 128) != 0 || inter_size < 128 || inter_size > (INT32_MAX / 2) ||
      (inter_size % 128) != 0 || num_experts_per_node <= 0 || num_experts_per_node >= (1 << 24)) {
    return false;
  }
  if (!is16ByteAligned(input_activations) || !is16ByteAligned(fc1_expert_weights) ||
      !is16ByteAligned(fc2_expert_weights) || !is16ByteAligned(final_output) ||
      !is16ByteAligned(workspace_ptr)) {
    return false;
  }

  // Defer to grouped FP8 Tensor-Core GEMMs once active expert weight traffic exceeds the
  // launch-overhead / memory-latency regime (e.g., EP8 I=2048 or TP8 T >= 8).
  int64_t const route_count = num_rows * static_cast<int64_t>(experts_per_token);
  if (hidden_size > (kMaxDirectWeightBytes / (route_count * 3)) / inter_size) {
    return false;
  }

  int const T = static_cast<int>(num_rows);
  int const H = static_cast<int>(hidden_size);
  int const I = static_cast<int>(inter_size);
  int const KTOP = experts_per_token;
  int const S = T * KTOP;
  int const Sh = H >> 7;
  int const Si = I >> 7;
  int const Sn1 = (2 * I) >> 7;

  // Direct FC1 stages pre-quantized X[t] in default 48 KiB SMEM.
  int const fc1_num_chunks = (H + 511) >> 9;
  size_t const fc1_smem_bytes = static_cast<size_t>(fc1_num_chunks) * 64 * sizeof(uint4) +
                                static_cast<size_t>(Sh) * sizeof(float);
  if (fc1_smem_bytes > kMaxStaticSmemBytes) {
    return false;
  }

  auto const* w13_u8 = reinterpret_cast<uint8_t const*>(fc1_expert_weights);
  auto const* w2_u8 = reinterpret_cast<uint8_t const*>(fc2_expert_weights);

  // Carve 256B-aligned workspace slices (guaranteed sized via requiredWorkspaceBytes).
  size_t off = 0;
  auto* hb = reinterpret_cast<__nv_bfloat16*>(workspace_ptr + off);
  off += alignUp256(static_cast<size_t>(S) * I * sizeof(__nv_bfloat16));
  auto* xq_u4 = reinterpret_cast<uint4*>(workspace_ptr + off);
  off += alignUp256(static_cast<size_t>(T) * fc1_num_chunks * 64 * sizeof(uint4));
  auto* xs = reinterpret_cast<float*>(workspace_ptr + off);
  off += alignUp256(static_cast<size_t>(T) * Sh * sizeof(float));
  auto* hbq_u4 = reinterpret_cast<uint4*>(workspace_ptr + off);
  off += alignUp256(static_cast<size_t>(S) * I * sizeof(__half));
  auto* hbs = reinterpret_cast<float*>(workspace_ptr + off);

  static int const sm_count = tensorrt_llm::common::getMultiProcessorCount();
  int const tiles_n = selectDirectFc1TilesN(I, S, sm_count);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = enable_pdl ? 1 : 0;

  // 1. Pre-quantize input activations X[T, H] once (T tiny CTAs, PDL-overlapped with FC1).
  {
    cudaLaunchConfig_t qcfg{};
    qcfg.gridDim = dim3(static_cast<unsigned int>((Sh + 7) / 8), static_cast<unsigned int>(T));
    qcfg.blockDim = dim3(128);
    qcfg.dynamicSmemBytes = 0;
    qcfg.stream = stream;
    qcfg.attrs = &attr;
    qcfg.numAttrs = 1;
    cudaLaunchKernelEx(&qcfg, sm90_fp8_bs_smallt_prequant_h2_kernel<32>, input_activations, xq_u4,
                       xs, static_cast<int const*>(nullptr), T, H, 0, 0);
  }

  // 2. Direct 2-row FC1 + fused SwiGLU.
  {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned int>(tiles_n), static_cast<unsigned int>(S));
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = fc1_smem_bytes;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, sm90_fp8_bs_smallt_fc1_direct_kernel, xq_u4, xs, w13_u8, fc1_scales,
                       token_selected_experts, hb, H, I, Sh, Sn1, KTOP, start_expert,
                       num_experts_per_node);
  }

  // 3. Pre-quantize Hb[S, I] once + Direct 4-row FC2 + fused weighted reduction (PDL-overlapped).
  if ((I % 512) == 0) {
    launchDirectFc2Impl<32, 256, 3>(hb, hbq_u4, hbs, w2_u8, fc2_scales, token_selected_experts,
                                    token_final_scales, final_output, T, H, I, Sh, Si, KTOP, S,
                                    start_expert, num_experts_per_node, skip_nonlocal_write,
                                    enable_pdl, stream);
  } else if ((I % 256) == 0) {
    launchDirectFc2Impl<16, 128, 6>(hb, hbq_u4, hbs, w2_u8, fc2_scales, token_selected_experts,
                                    token_final_scales, final_output, T, H, I, Sh, Si, KTOP, S,
                                    start_expert, num_experts_per_node, skip_nonlocal_write,
                                    enable_pdl, stream);
  } else {
    launchDirectFc2Impl<8, 128, 6>(hb, hbq_u4, hbs, w2_u8, fc2_scales, token_selected_experts,
                                   token_final_scales, final_output, T, H, I, Sh, Si, KTOP, S,
                                   start_expert, num_experts_per_node, skip_nonlocal_write,
                                   enable_pdl, stream);
  }

  return true;
}

}  // namespace sm90_fp8_bs_smallt

}  // namespace kernels::cutlass_kernels

TRTLLM_NAMESPACE_END

#endif  // defined(ENABLE_BF16) && defined(ENABLE_FP8) && defined(COMPILE_HOPPER_TMA_GEMMS)
