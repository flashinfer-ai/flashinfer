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

// Generalized, Deterministic, Bandwidth-Bound NVFP4 (W4A4) MoE Decode Kernel for Blackwell SM120.
// Addresses flashinfer-ai/flashinfer#5561 (decode-sized batches T=1..8, arbitrary I % 64 == 0).
//
// Key design properties:
// 1. Zero routing / compaction pre-pass: consumes raw topk_ids [T, K] and topk_weights [T, K].
// 2. Exact cross-token expert deduplication: each unique selected expert's FP4 weights + E4M3
//    scales are streamed from GDDR7/HBM exactly once across all tokens routed to that expert.
// 3. Exact integer __dp4a block-scaled FP4 dot products (16-element blocks, ModelOpt recipe).
// 4. Bit-for-bit deterministic output: zero floating-point/bf16 global atomics; last CTA of each
//    output row tile sums FP32 partials in exact k = 0..TOPK-1 order and rounds once to BF16.
// 5. Programmatic Dependent Launch (PDL): overlaps GEMM2 weight prefetching with GEMM1 epilogue.
// 6. CUDA-graph safe: accepts caller-managed workspace (no global static tensors, no per-call
//    dynamic allocations on the hot path) and handles both ordinary and reciprocal global input
//    scales on device. A workspace holds per-launch state (hq/hsf/part_out and the done[] reducer
//    election), so launches that may run concurrently (e.g. on different streams without
//    ordering) must use separate workspaces.
// 7. Generalized: supports runtime H (multiple of 128), I (multiple of 64), TOPK (<= 16), plus
//    compile-time specialized fast paths and configurable GEMM2 row tile (64 vs 128).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <map>
#include <mutex>
#include <utility>

#include "tvm_ffi_utils.h"

namespace flashinfer::sm120_det_moe {

constexpr int MAXT = 8;
constexpr int MAX_TOPK = 16;
constexpr int MAXSLOT = MAXT * MAX_TOPK;  // 128

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float load_input_scale_multiplier(const float* __restrict__ p, int idx,
                                                             bool is_reciprocal) {
  const float v = p[idx];
  if (is_reciprocal) return v;
  return (v != 0.f) ? __frcp_rn(v) : 0.f;
}

__device__ __forceinline__ uint8_t to_e4m3(float v, float& back) {
  const __nv_fp8_e4m3 t = __nv_fp8_e4m3(v);
  back = static_cast<float>(t);
  return t.__x;
}

__device__ __forceinline__ float e4m3_to_float(uint32_t code) {
  __nv_fp8_e4m3 t;
  t.__x = static_cast<uint8_t>(code);
  return static_cast<float>(t);
}

// Quantize 16 fp32 values -> 8 bytes packed E2M1 (low nibble = even element) + E4M3 block scale.
// Matches FlashInfer / TensorRT-LLM fast-math NVFP4 activation quantization recipe.
__device__ __forceinline__ uint2 quant16_nvfp4(const float (&v)[16], float gs, float& sf_val) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fabsf(v[i]));
  }
  float sf = 0.f;
  (void)to_e4m3(gs * (amax * rcp_approx(6.0f)), sf);
  const float out_scale = (amax != 0.f && sf != 0.f) ? rcp_approx(sf * rcp_approx(gs)) : 0.f;
  sf_val = sf;

  uint32_t w[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t packed = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float a = v[h * 8 + 2 * p] * out_scale;
      const float b = v[h * 8 + 2 * p + 1] * out_scale;
      uint16_t r;
      asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}"
          : "=h"(r)
          : "f"(a), "f"(b));
      packed |= (static_cast<uint32_t>(r & 0xFFu)) << (8 * p);
    }
    w[h] = packed;
  }
  return make_uint2(w[0], w[1]);
}

// Decode 8 E2M1 codes -> int8 x2 values ({0,1,2,3,4,6,8,12} signed), split into even/odd quads
// for __dp4a.
__device__ __forceinline__ int2 fp4x8_to_i8_x2(uint32_t q) {
  constexpr uint32_t t0 = 0x03020100u;
  constexpr uint32_t t1 = 0x0C080604u;
  constexpr uint32_t t2 = 0xFDFEFF00u;
  constexpr uint32_t t3 = 0xF4F8FAFCu;
  const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
  uint32_t tmp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t s = q >> (16 * i);
    const uint32_t lo = __byte_perm(t0, t1, s);
    const uint32_t hi = __byte_perm(t2, t3, s);
    tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
  }
  return make_int2(static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x6420)),
                   static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x7531)));
}

// Canonical 128x4 MMA block-scale swizzle offset (matches FlashInfer convert_sf_to_mma_layout /
// convert_sf_from_mma_layout physical storage order (E, M//128, K//64, 32, 4, 4)).
__device__ __forceinline__ size_t sf_quad_offset(int row, int quad, int kq) {
  return (static_cast<size_t>(row >> 7) * kq + quad) * 512 + (row & 31) * 16 +
         ((row & 127) >> 5) * 4;
}

__device__ __forceinline__ void quant_bf16_block16(const __nv_bfloat16* __restrict__ src, float gs,
                                                   int2* __restrict__ dst8, float& sf) {
  const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(src));
  const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(src) + 1);
  float v[16];
  const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
  const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 a = __bfloat1622float2(h0[i]);
    const float2 c = __bfloat1622float2(h1[i]);
    v[2 * i] = a.x;
    v[2 * i + 1] = a.y;
    v[8 + 2 * i] = c.x;
    v[8 + 2 * i + 1] = c.y;
  }
  const uint2 q = quant16_nvfp4(v, gs, sf);
  dst8[0] = fp4x8_to_i8_x2(q.x);
  dst8[1] = fp4x8_to_i8_x2(q.y);
}

// =================================================================================================
// GEMM1 + SwiGLU + Re-quantize to NVFP4
// One CTA per (slot_pos in 0..T*K-1, 16-row intermediate tile jt in 0..I/16-1).
// Duplicate experts exit immediately; first owner reads weights ONCE for all tokens routed to it.
// Supports both [up; gate] (GATE_FIRST=false, b12x/CUTLASS default) and [gate; up]
// (GATE_FIRST=true).
// =================================================================================================
constexpr int G1_THREADS = 128;

template <int H_STATIC, int I_STATIC, int TOPK_STATIC, bool GATE_FIRST, bool PIPELINE_WEIGHTS>
__global__ void __launch_bounds__(G1_THREADS)
    sm120_det_moe_gemm1_kernel(const __nv_bfloat16* __restrict__ x, int T, int H_rt, int I_rt,
                               int TOPK_rt, const int* __restrict__ ids,
                               const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sf,
                               const float* __restrict__ g1_alpha,
                               const float* __restrict__ a1_gs_p, bool a1_gs_per_expert,
                               const float* __restrict__ a2_gs_p, bool a2_gs_per_expert,
                               bool input_scales_are_reciprocal, int n_experts,
                               uint32_t* __restrict__ hq, float* __restrict__ hsf) {
  const int H = (H_STATIC > 0) ? H_STATIC : H_rt;
  const int I = (I_STATIC > 0) ? I_STATIC : I_rt;
  const int TOPK = (TOPK_STATIC > 0) ? TOPK_STATIC : TOPK_rt;
  const int HB = H >> 4;         // H / 16 scale blocks
  const int HQ = (HB + 3) >> 2;  // ceil(H / 64) scale quads
  const int IB = I >> 4;         // I / 16 scale blocks
  const int W13_ROWS = 2 * I;
  const int W1_SF_ROWS = (W13_ROWS + 127) & ~127;
  const int W1_SF_COLS = (HB + 3) & ~3;

  extern __shared__ int2 s_x[];  // [te][H/8] int2, followed by [te][HB] float
  __shared__ int s_ids[MAXSLOT];
  __shared__ unsigned s_mask;
  __shared__ float s_dot[32][MAXT];
  __shared__ float s_act[MAXT][16];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n = T * TOPK;
  const int n_jt = I >> 4;
  const int pos = blockIdx.x / n_jt;
  const int jt = blockIdx.x % n_jt;

  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (tid < n) s_ids[tid] = ids[tid];
  if (tid == 0) s_mask = 0;
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const int e = s_ids[pos];
  if (e < 0 || e >= n_experts) return;
  if (__syncthreads_or(tid < pos && s_ids[tid] == e)) return;

  // Collect bitmask of tokens routed to expert e
  if (tid < n && s_ids[tid] == e) {
    atomicOr(&s_mask, 1u << (tid / TOPK));
  }

  // Map warp/lane to 32 rows (16 up + 16 gate) x 4 lanes per row
  const int r = warp * 8 + (lane >> 2);
  const int q0 = lane & 3;
  const int is_second_half = (r >= 16) ? 1 : 0;
  const int grow = (is_second_half ? I : 0) + jt * 16 + (r & 15);
  const uint8_t* wrow = w13 + (static_cast<size_t>(e) * W13_ROWS + grow) * (H >> 1);
  const uint8_t* sfe = w13_sf + static_cast<size_t>(e) * W1_SF_ROWS * W1_SF_COLS;

  float acc[MAXT];
#pragma unroll
  for (int t = 0; t < MAXT; ++t) acc[t] = 0.f;

  if constexpr (!PIPELINE_WEIGHTS && H_STATIC > 0) {
    // Pre-issue all GDDR7 weight loads before quantizing x to overlap DRAM latency with x quant.
    constexpr int N_ITERS = ((H_STATIC / 64) + 3) / 4;
    uint4 wv[N_ITERS][2];
    uint32_t sv[N_ITERS];
#pragma unroll
    for (int i = 0; i < N_ITERS; ++i) {
      const int q = q0 + 4 * i;
      if (q < HQ) {
        const uint4* p = reinterpret_cast<const uint4*>(wrow + q * 32);
        wv[i][0] = __ldcs(p);
        wv[i][1] = __ldcs(p + 1);
        sv[i] = __ldg(reinterpret_cast<const unsigned int*>(sfe + sf_quad_offset(grow, q, HQ)));
      }
    }
    __syncthreads();

    const unsigned mask = s_mask;
    const int te = __popc(mask);
    float* s_xsf = reinterpret_cast<float*>(s_x + te * (H >> 3));
    const float a1_gs =
        load_input_scale_multiplier(a1_gs_p, a1_gs_per_expert ? e : 0, input_scales_are_reciprocal);
    for (int c = tid; c < te * HB; c += G1_THREADS) {
      const int rk = c / HB;
      const int b = c % HB;
      unsigned m = mask;
      for (int k = 0; k < rk; ++k) m &= m - 1;
      const int t = __ffs(m) - 1;
      quant_bf16_block16(x + static_cast<size_t>(t) * H + b * 16, a1_gs,
                         s_x + rk * (H >> 3) + b * 2, s_xsf[rk * HB + b]);
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < N_ITERS; ++i) {
      const int q = q0 + 4 * i;
      if (q >= HQ) break;
      int2 wi[8];
      const uint32_t* ww = reinterpret_cast<const uint32_t*>(&wv[i][0]);
#pragma unroll
      for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8_x2(ww[k]);
      float wsf[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv[i] >> (8 * b)) & 0xFFu);
#pragma unroll
      for (int rk = 0; rk < MAXT; ++rk) {
        if (rk >= te) break;
        float part = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          int s = 0;
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int2 xv = s_x[rk * (H >> 3) + q * 8 + b * 2 + k];
            s = __dp4a(wi[b * 2 + k].x, xv.x, s);
            s = __dp4a(wi[b * 2 + k].y, xv.y, s);
          }
          part = fmaf(static_cast<float>(s), wsf[b] * s_xsf[rk * HB + q * 4 + b], part);
        }
        acc[rk] += part;
      }
    }
  } else {
    // Double-buffered software-pipelined weight streaming: low register pressure -> higher SM120
    // occupancy, and works for ANY runtime H (multiple of 128).
    __syncthreads();
    const unsigned mask = s_mask;
    const int te = __popc(mask);
    float* s_xsf = reinterpret_cast<float*>(s_x + te * (H >> 3));
    const float a1_gs =
        load_input_scale_multiplier(a1_gs_p, a1_gs_per_expert ? e : 0, input_scales_are_reciprocal);

    // Issue first quad load before quantizing x so DRAM fetch starts early
    uint4 wv_cur0, wv_cur1;
    uint32_t sv_cur = 0;
    if (q0 < HQ) {
      const uint4* p0 = reinterpret_cast<const uint4*>(wrow + q0 * 32);
      wv_cur0 = __ldcs(p0);
      wv_cur1 = __ldcs(p0 + 1);
      sv_cur = __ldg(reinterpret_cast<const unsigned int*>(sfe + sf_quad_offset(grow, q0, HQ)));
    }

    for (int c = tid; c < te * HB; c += G1_THREADS) {
      const int rk = c / HB;
      const int b = c % HB;
      unsigned m = mask;
      for (int k = 0; k < rk; ++k) m &= m - 1;
      const int t = __ffs(m) - 1;
      quant_bf16_block16(x + static_cast<size_t>(t) * H + b * 16, a1_gs,
                         s_x + rk * (H >> 3) + b * 2, s_xsf[rk * HB + b]);
    }
    __syncthreads();

    const int n_iters = (HQ + 3) >> 2;
    for (int i = 0; i < n_iters; ++i) {
      const int q = q0 + 4 * i;
      if (q >= HQ) break;
      const int q_next = q + 4;
      uint4 wv_nxt0, wv_nxt1;
      uint32_t sv_nxt = 0;
      if (q_next < HQ) {
        const uint4* pn = reinterpret_cast<const uint4*>(wrow + q_next * 32);
        wv_nxt0 = __ldcs(pn);
        wv_nxt1 = __ldcs(pn + 1);
        sv_nxt =
            __ldg(reinterpret_cast<const unsigned int*>(sfe + sf_quad_offset(grow, q_next, HQ)));
      }

      uint4 wbuf[2] = {wv_cur0, wv_cur1};
      int2 wi[8];
      const uint32_t* ww = reinterpret_cast<const uint32_t*>(wbuf);
#pragma unroll
      for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8_x2(ww[k]);
      float wsf[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv_cur >> (8 * b)) & 0xFFu);

#pragma unroll
      for (int rk = 0; rk < MAXT; ++rk) {
        if (rk >= te) break;
        float part = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          int s = 0;
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int2 xv = s_x[rk * (H >> 3) + q * 8 + b * 2 + k];
            s = __dp4a(wi[b * 2 + k].x, xv.x, s);
            s = __dp4a(wi[b * 2 + k].y, xv.y, s);
          }
          part = fmaf(static_cast<float>(s), wsf[b] * s_xsf[rk * HB + q * 4 + b], part);
        }
        acc[rk] += part;
      }
      wv_cur0 = wv_nxt0;
      wv_cur1 = wv_nxt1;
      sv_cur = sv_nxt;
    }
  }

  const unsigned mask = s_mask;
  const int te = __popc(mask);
  const float alpha = g1_alpha[e] * 0.25f;
#pragma unroll
  for (int rk = 0; rk < MAXT; ++rk) {
    if (rk >= te) break;
    float v = acc[rk];
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    if (q0 == 0) s_dot[r][rk] = v * alpha;
  }
  __syncthreads();

  // SwiGLU on bf16-rounded gemm1 outputs (matching FlashInfer CUTLASS/b12x numerics)
  for (int c = tid; c < 16 * te; c += G1_THREADS) {
    const int j = c & 15;
    const int rk = c >> 4;
    const float r0 = __bfloat162float(__float2bfloat16(s_dot[j][rk]));
    const float r1 = __bfloat162float(__float2bfloat16(s_dot[16 + j][rk]));
    const float gate = GATE_FIRST ? r0 : r1;
    const float up = GATE_FIRST ? r1 : r0;
    s_act[rk][j] = __bfloat162float(__float2bfloat16(gate * (1.f / (1.f + __expf(-gate))) * up));
  }
  __syncthreads();

  if (tid < te) {
    const int rk = tid;
    unsigned m = mask;
    for (int k = 0; k < rk; ++k) m &= m - 1;
    const int t = __ffs(m) - 1;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = s_act[rk][j];
    const float a2_gs =
        load_input_scale_multiplier(a2_gs_p, a2_gs_per_expert ? e : 0, input_scales_are_reciprocal);
    float sf = 0.f;
    const uint2 q = quant16_nvfp4(v, a2_gs, sf);
    const size_t pair = static_cast<size_t>(pos) * MAXT + t;
    hq[pair * (I >> 3) + 2 * jt] = q.x;
    hq[pair * (I >> 3) + 2 * jt + 1] = q.y;
    hsf[pair * IB + jt] = sf;
  }
}

// =================================================================================================
// GEMM2 + Deterministic Top-K Ordered Final Reduction
// Configurable G2_ROWS (64 with 128 threads -> 40 tiles for H=2560, better wave balance on 188 SMs;
// or 128 with 256 threads -> 20 tiles).
// =================================================================================================
template <int H_STATIC, int I_STATIC, int TOPK_STATIC, int G2_ROWS>
__global__ void __launch_bounds__(G2_ROWS * 2)
    sm120_det_moe_gemm2_kernel(int T, int H_rt, int I_rt, int TOPK_rt, const int* __restrict__ ids,
                               const float* __restrict__ tw, const uint32_t* __restrict__ hq,
                               const float* __restrict__ hsf, const uint8_t* __restrict__ w2,
                               const uint8_t* __restrict__ w2_sf,
                               const float* __restrict__ g2_alpha, float* __restrict__ part_out,
                               unsigned* __restrict__ done, __nv_bfloat16* __restrict__ out,
                               int n_experts) {
  constexpr int G2_THREADS = G2_ROWS * 2;
  const int H = (H_STATIC > 0) ? H_STATIC : H_rt;
  const int I = (I_STATIC > 0) ? I_STATIC : I_rt;
  const int TOPK = (TOPK_STATIC > 0) ? TOPK_STATIC : TOPK_rt;
  const int IB = I >> 4;
  const int IQ = (IB + 3) >> 2;
  const int W2_SF_ROWS = (H + 127) & ~127;
  const int W2_SF_COLS = (IB + 3) & ~3;
  const int g2_tiles = H / G2_ROWS;

  extern __shared__ int2 s_h[];  // [MAXT][I/8] int2, then [MAXT][IB] float
  __shared__ int s_ids[MAXSLOT];
  __shared__ int s_fpos[MAXSLOT];
  __shared__ unsigned s_mask;
  __shared__ bool s_last;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n = T * TOPK;
  const int pos = blockIdx.x / g2_tiles;
  const int tile = blockIdx.x % g2_tiles;

  if (tid < n) s_ids[tid] = ids[tid];
  if (tid == 0) s_mask = 0;
  __syncthreads();

  // First position of each active selection (for tile reduction and n_active count)
  int fp = -1;
  if (tid < n) {
    const int ej = s_ids[tid];
    if (ej >= 0 && ej < n_experts) {
      fp = tid;
      for (int k = 0; k < tid; ++k) {
        if (s_ids[k] == ej) {
          fp = k;
          break;
        }
      }
    }
    s_fpos[tid] = fp;
  }
  const int n_active = __syncthreads_count(tid < n && fp == tid);

  // Handle degenerate case: all tokens padded (n_active == 0) -> pos == 0 zeroes output tile
  if (n_active == 0) {
    if (pos == 0) {
      for (int c = tid; c < T * (G2_ROWS / 4); c += G2_THREADS) {
        const int t = c / (G2_ROWS / 4);
        const int r4 = (c % (G2_ROWS / 4)) * 4;
        uint2 z = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(out + static_cast<size_t>(t) * H + tile * G2_ROWS + r4) = z;
      }
    }
    return;
  }

  const int e = s_ids[pos];
  if (e < 0 || e >= n_experts) return;
  if (__syncthreads_or(tid < pos && s_ids[tid] == e)) return;

  if (tid < n && s_ids[tid] == e) {
    atomicOr(&s_mask, 1u << (tid / TOPK));
  }

  const int row = warp * 16 + (lane >> 1);
  const int q0 = lane & 1;
  const int grow = tile * G2_ROWS + row;
  const uint8_t* wrow = w2 + (static_cast<size_t>(e) * H + grow) * (I >> 1);
  const uint8_t* sfe = w2_sf + static_cast<size_t>(e) * W2_SF_ROWS * W2_SF_COLS;

  float part[MAXT];
#pragma unroll
  for (int rk = 0; rk < MAXT; ++rk) part[rk] = 0.f;

  if constexpr (I_STATIC > 0 && (I_STATIC / 64) <= 16) {
    constexpr int N_ITERS = (I_STATIC / 64 + 1) / 2;
    uint4 wv[N_ITERS][2];
    uint32_t sv[N_ITERS];
#pragma unroll
    for (int i = 0; i < N_ITERS; ++i) {
      const int q = q0 + 2 * i;
      if (q < IQ) {
        const uint4* p = reinterpret_cast<const uint4*>(wrow + q * 32);
        wv[i][0] = __ldcs(p);
        wv[i][1] = __ldcs(p + 1);
        sv[i] = __ldg(reinterpret_cast<const unsigned int*>(sfe + sf_quad_offset(grow, q, IQ)));
      }
    }

    // Wait for GEMM1 intermediate h via PDL (overlapped with GEMM2 weight fetches above!)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();

    const unsigned mask = s_mask;
    const int te = __popc(mask);
    float* s_hsf = reinterpret_cast<float*>(s_h + te * (I >> 3));

    for (int c = tid; c < te * (I >> 3); c += G2_THREADS) {
      const int rk = c / (I >> 3);
      const int k = c % (I >> 3);
      unsigned m = mask;
      for (int j = 0; j < rk; ++j) m &= m - 1;
      const int t = __ffs(m) - 1;
      s_h[rk * (I >> 3) + k] =
          fp4x8_to_i8_x2(__ldcg(hq + (static_cast<size_t>(pos) * MAXT + t) * (I >> 3) + k));
    }
    for (int c = tid; c < te * IB; c += G2_THREADS) {
      const int rk = c / IB;
      const int k = c % IB;
      unsigned m = mask;
      for (int j = 0; j < rk; ++j) m &= m - 1;
      const int t = __ffs(m) - 1;
      s_hsf[rk * IB + k] = __ldcg(hsf + (static_cast<size_t>(pos) * MAXT + t) * IB + k);
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < N_ITERS; ++i) {
      const int q = q0 + 2 * i;
      if (q >= IQ) break;
      int2 wi[8];
      const uint32_t* ww = reinterpret_cast<const uint32_t*>(&wv[i][0]);
#pragma unroll
      for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8_x2(ww[k]);
      float wsf[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv[i] >> (8 * b)) & 0xFFu);
#pragma unroll
      for (int rk = 0; rk < MAXT; ++rk) {
        if (rk >= te) break;
        float p = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          int s = 0;
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int2 hv = s_h[rk * (I >> 3) + q * 8 + b * 2 + k];
            s = __dp4a(wi[b * 2 + k].x, hv.x, s);
            s = __dp4a(wi[b * 2 + k].y, hv.y, s);
          }
          p = fmaf(static_cast<float>(s), wsf[b] * s_hsf[rk * IB + q * 4 + b], p);
        }
        part[rk] += p;
      }
    }
  } else {
    // Generic streaming path for large or runtime I
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();

    const unsigned mask = s_mask;
    const int te = __popc(mask);
    float* s_hsf = reinterpret_cast<float*>(s_h + te * (I >> 3));

    for (int c = tid; c < te * (I >> 3); c += G2_THREADS) {
      const int rk = c / (I >> 3);
      const int k = c % (I >> 3);
      unsigned m = mask;
      for (int j = 0; j < rk; ++j) m &= m - 1;
      const int t = __ffs(m) - 1;
      s_h[rk * (I >> 3) + k] =
          fp4x8_to_i8_x2(__ldcg(hq + (static_cast<size_t>(pos) * MAXT + t) * (I >> 3) + k));
    }
    for (int c = tid; c < te * IB; c += G2_THREADS) {
      const int rk = c / IB;
      const int k = c % IB;
      unsigned m = mask;
      for (int j = 0; j < rk; ++j) m &= m - 1;
      const int t = __ffs(m) - 1;
      s_hsf[rk * IB + k] = __ldcg(hsf + (static_cast<size_t>(pos) * MAXT + t) * IB + k);
    }
    __syncthreads();

    const int n_iters = (IQ + 1) >> 1;
    for (int i = 0; i < n_iters; ++i) {
      const int q = q0 + 2 * i;
      if (q >= IQ) break;
      const uint4* ptr = reinterpret_cast<const uint4*>(wrow + q * 32);
      uint4 wbuf[2] = {__ldcs(ptr), __ldcs(ptr + 1)};
      uint32_t sv = __ldg(reinterpret_cast<const unsigned int*>(sfe + sf_quad_offset(grow, q, IQ)));
      int2 wi[8];
      const uint32_t* ww = reinterpret_cast<const uint32_t*>(wbuf);
#pragma unroll
      for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8_x2(ww[k]);
      float wsf[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv >> (8 * b)) & 0xFFu);
#pragma unroll
      for (int rk = 0; rk < MAXT; ++rk) {
        if (rk >= te) break;
        float p = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          int s = 0;
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int2 hv = s_h[rk * (I >> 3) + q * 8 + b * 2 + k];
            s = __dp4a(wi[b * 2 + k].x, hv.x, s);
            s = __dp4a(wi[b * 2 + k].y, hv.y, s);
          }
          p = fmaf(static_cast<float>(s), wsf[b] * s_hsf[rk * IB + q * 4 + b], p);
        }
        part[rk] += p;
      }
    }
  }

  // Store unweighted expert partial per (pos, token) so duplicate experts per token work cleanly,
  // and multiply by tw[t * TOPK + k] in deterministic top-k order during final reduction.
  const unsigned mask = s_mask;
  const int te = __popc(mask);
  const float alpha = g2_alpha[e] * 0.25f;
  unsigned m = mask;
#pragma unroll
  for (int rk = 0; rk < MAXT; ++rk) {
    if (rk >= te) break;
    const float v = part[rk] + __shfl_xor_sync(0xffffffffu, part[rk], 1);
    const int t = __ffs(m) - 1;
    m &= m - 1;
    if (q0 == 0) {
      part_out[(static_cast<size_t>(pos) * MAXT + t) * H + grow] = v * alpha;
    }
  }

  // Deterministic barrier: last CTA of this output row tile performs exact k=0..TOPK-1 FP32 sum.
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    s_last = (atomicAdd(done + tile, 1u) == static_cast<unsigned>(n_active - 1));
  }
  __syncthreads();

  if (s_last) {
    __threadfence();
    for (int c = tid; c < T * (G2_ROWS / 4); c += G2_THREADS) {
      const int t = c / (G2_ROWS / 4);
      const int r4 = (c % (G2_ROWS / 4)) * 4;
      float4 acc_out = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k = 0; k < TOPK; ++k) {
        const int p = s_fpos[t * TOPK + k];
        if (p < 0) continue;
        const float w_tk = tw[t * TOPK + k];
        const float4 a = __ldcg(reinterpret_cast<const float4*>(
            part_out + (static_cast<size_t>(p) * MAXT + t) * H + tile * G2_ROWS + r4));
        acc_out.x = fmaf(w_tk, a.x, acc_out.x);
        acc_out.y = fmaf(w_tk, a.y, acc_out.y);
        acc_out.z = fmaf(w_tk, a.z, acc_out.z);
        acc_out.w = fmaf(w_tk, a.w, acc_out.w);
      }
      const __nv_bfloat162 lo = __floats2bfloat162_rn(acc_out.x, acc_out.y);
      const __nv_bfloat162 hi = __floats2bfloat162_rn(acc_out.z, acc_out.w);
      uint2 packed;
      packed.x = *reinterpret_cast<const uint32_t*>(&lo);
      packed.y = *reinterpret_cast<const uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(out + static_cast<size_t>(t) * H + tile * G2_ROWS + r4) = packed;
    }
    __syncthreads();
    if (tid == 0) done[tile] = 0u;
  }
}

// Raise `kernel`'s dynamic shared-memory limit on device `dev_id` to at least `dyn_bytes`.
// The configured limit is tracked per (kernel, device) and only ever grows, so host launch variants
// that share one kernel instantiation never lower each other's limit. The starting value is the
// kernel's own default (cudaFuncAttributes::maxDynamicSharedSizeBytes), which already excludes its
// static shared memory. The mutex covers the lookup, the attribute update and the cache write.
inline void ensure_dynamic_smem(const void* kernel, int dev_id, int dyn_bytes, const char* name) {
  static std::mutex mutex;
  static std::map<std::pair<const void*, int>, int> limits;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = limits.find({kernel, dev_id});
  if (it == limits.end()) {
    cudaFuncAttributes attr;
    const cudaError_t err = cudaFuncGetAttributes(&attr, kernel);
    TVM_FFI_ICHECK_EQ(err, cudaSuccess)
        << "cudaFuncGetAttributes(" << name << ") failed: " << cudaGetErrorString(err);
    it = limits.emplace(std::make_pair(kernel, dev_id), attr.maxDynamicSharedSizeBytes).first;
  }
  if (dyn_bytes <= it->second) return;
  const cudaError_t err =
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes);
  TVM_FFI_ICHECK_EQ(err, cudaSuccess) << "cudaFuncSetAttribute(" << name << ", " << dyn_bytes
                                      << " B) failed: " << cudaGetErrorString(err);
  it->second = dyn_bytes;
}

template <int H_STATIC, int I_STATIC, int TOPK_STATIC, bool GATE_FIRST, bool PIPELINE_W1,
          int G2_ROWS>
void launch_impl(TensorView x, TensorView topk_ids, TensorView topk_w, TensorView w13,
                 TensorView w13_sf, TensorView g1_alpha, TensorView a1_gs, TensorView w2,
                 TensorView w2_sf, TensorView g2_alpha, TensorView a2_gs, TensorView hq,
                 TensorView hsf, TensorView part_out, TensorView done, TensorView out, bool pdl,
                 bool input_scales_are_reciprocal) {
  const int T = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int I = static_cast<int>(w13.size(1)) / 2;
  const int TOPK = static_cast<int>(topk_ids.size(1));
  const int n_experts = static_cast<int>(w13.size(0));
  const bool a1_gs_per_expert = a1_gs.numel() == n_experts;
  const bool a2_gs_per_expert = a2_gs.numel() == n_experts;

  const int HB = H >> 4;
  const int IB = I >> 4;
  const int g1_smem =
      T * ((H >> 3) * static_cast<int>(sizeof(int2)) + HB * static_cast<int>(sizeof(float)));
  const int g2_smem =
      T * ((I >> 3) * static_cast<int>(sizeof(int2)) + IB * static_cast<int>(sizeof(float)));

  const int dev_id = x.device().device_id;
  auto* gemm1 =
      sm120_det_moe_gemm1_kernel<H_STATIC, I_STATIC, TOPK_STATIC, GATE_FIRST, PIPELINE_W1>;
  auto* gemm2 = sm120_det_moe_gemm2_kernel<H_STATIC, I_STATIC, TOPK_STATIC, G2_ROWS>;
  ensure_dynamic_smem(reinterpret_cast<const void*>(gemm1), dev_id, g1_smem, "gemm1");
  ensure_dynamic_smem(reinterpret_cast<const void*>(gemm2), dev_id, g2_smem, "gemm2");

  const cudaStream_t stream = get_stream(x.device());
  cudaLaunchAttribute lattr[1];
  lattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  lattr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;

  {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(T * TOPK * (I >> 4));
    cfg.blockDim = dim3(G1_THREADS);
    cfg.dynamicSmemBytes = g1_smem;
    cfg.stream = stream;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(
        &cfg, gemm1, static_cast<const __nv_bfloat16*>(x.data_ptr()), T, H, I, TOPK,
        static_cast<const int*>(topk_ids.data_ptr()), static_cast<const uint8_t*>(w13.data_ptr()),
        static_cast<const uint8_t*>(w13_sf.data_ptr()),
        static_cast<const float*>(g1_alpha.data_ptr()), static_cast<const float*>(a1_gs.data_ptr()),
        a1_gs_per_expert, static_cast<const float*>(a2_gs.data_ptr()), a2_gs_per_expert,
        input_scales_are_reciprocal, n_experts, static_cast<uint32_t*>(hq.data_ptr()),
        static_cast<float*>(hsf.data_ptr()));
    TVM_FFI_ICHECK_EQ(err, cudaSuccess)
        << "sm120_det_moe_gemm1_kernel launch failed: " << cudaGetErrorString(err);
  }
  {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(T * TOPK * (H / G2_ROWS));
    cfg.blockDim = dim3(G2_ROWS * 2);
    cfg.dynamicSmemBytes = g2_smem;
    cfg.stream = stream;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(
        &cfg, gemm2, T, H, I, TOPK, static_cast<const int*>(topk_ids.data_ptr()),
        static_cast<const float*>(topk_w.data_ptr()), static_cast<const uint32_t*>(hq.data_ptr()),
        static_cast<const float*>(hsf.data_ptr()), static_cast<const uint8_t*>(w2.data_ptr()),
        static_cast<const uint8_t*>(w2_sf.data_ptr()),
        static_cast<const float*>(g2_alpha.data_ptr()), static_cast<float*>(part_out.data_ptr()),
        static_cast<unsigned*>(done.data_ptr()), static_cast<__nv_bfloat16*>(out.data_ptr()),
        n_experts);
    TVM_FFI_ICHECK_EQ(err, cudaSuccess)
        << "sm120_det_moe_gemm2_kernel launch failed: " << cudaGetErrorString(err);
  }
}

void sm120_det_nvfp4_moe_decode(TensorView x, TensorView topk_ids, TensorView topk_w,
                                TensorView w13, TensorView w13_sf, TensorView g1_alpha,
                                TensorView a1_gs, TensorView w2, TensorView w2_sf,
                                TensorView g2_alpha, TensorView a2_gs, TensorView hq,
                                TensorView hsf, TensorView part_out, TensorView done,
                                TensorView out, bool pdl, int64_t g2_rows, bool pipeline_w1,
                                bool gate_first, bool input_scales_are_reciprocal) {
  CHECK_CUDA(x);
  CHECK_CUDA(topk_ids);
  CHECK_CUDA(topk_w);
  CHECK_CUDA(w13);
  CHECK_CUDA(w13_sf);
  CHECK_CUDA(g1_alpha);
  CHECK_CUDA(a1_gs);
  CHECK_CUDA(w2);
  CHECK_CUDA(w2_sf);
  CHECK_CUDA(g2_alpha);
  CHECK_CUDA(a2_gs);
  CHECK_CUDA(hq);
  CHECK_CUDA(hsf);
  CHECK_CUDA(part_out);
  CHECK_CUDA(done);
  CHECK_CUDA(out);

  CHECK_DIM(2, x);
  CHECK_DIM(2, topk_ids);
  CHECK_DIM(2, topk_w);
  CHECK_DIM(3, w13);
  CHECK_DIM(3, w2);
  CHECK_DIM(2, out);

  const int64_t T = x.size(0);
  const int64_t H = x.size(1);
  const int64_t n_experts = w13.size(0);
  const int64_t I = w13.size(1) / 2;
  const int64_t TOPK = topk_ids.size(1);

  TVM_FFI_ICHECK(T >= 1 && T <= MAXT) << "T must be in [1, 8], got " << T;
  TVM_FFI_ICHECK(TOPK >= 1 && TOPK <= MAX_TOPK) << "TOPK must be in [1, 16], got " << TOPK;
  TVM_FFI_ICHECK(H > 0 && H % 128 == 0 && I > 0 && I % 64 == 0)
      << "H must be positive multiple of 128 and I positive multiple of 64, got H=" << H
      << " I=" << I;
  TVM_FFI_ICHECK(g2_rows == 64 || g2_rows == 128) << "g2_rows must be 64 or 128, got " << g2_rows;
  TVM_FFI_ICHECK(x.dtype() == dl_bfloat16 && x.is_contiguous()) << "x must be contiguous bf16";
  TVM_FFI_ICHECK(out.dtype() == dl_bfloat16 && out.is_contiguous() && out.size(0) == T &&
                 out.size(1) == H)
      << "out must be contiguous bf16 [T, H]";
  TVM_FFI_ICHECK(topk_ids.dtype() == dl_int32 && topk_ids.is_contiguous() && topk_ids.size(0) == T)
      << "topk_ids must be contiguous int32 [T, TOPK]";
  TVM_FFI_ICHECK(topk_w.dtype() == dl_float32 && topk_w.is_contiguous() && topk_w.size(0) == T &&
                 topk_w.size(1) == TOPK)
      << "topk_w must be contiguous float32 [T, TOPK]";
  TVM_FFI_ICHECK(get_element_size(w13) == 1 && w13.is_contiguous() && w13.size(1) == 2 * I &&
                 w13.size(2) == H / 2)
      << "w13 must be contiguous 1-byte [E, 2*I, H/2]";
  TVM_FFI_ICHECK(get_element_size(w2) == 1 && w2.is_contiguous() && w2.size(0) == n_experts &&
                 w2.size(1) == H && w2.size(2) == I / 2)
      << "w2 must be contiguous 1-byte [E, H, I/2]";
  // 128x4-swizzled block scales are padded to 128 rows and 4 scale columns per expert.
  const int64_t w13_sf_bytes = n_experts * ((2 * I + 127) / 128 * 128) * ((H / 16 + 3) / 4 * 4);
  const int64_t w2_sf_bytes = n_experts * ((H + 127) / 128 * 128) * ((I / 16 + 3) / 4 * 4);
  TVM_FFI_ICHECK(get_element_size(w13_sf) == 1 && w13_sf.is_contiguous() &&
                 w13_sf.numel() >= w13_sf_bytes)
      << "w13_sf must be contiguous 1-byte MMA-swizzled block scales with at least " << w13_sf_bytes
      << " bytes, got " << w13_sf.numel();
  TVM_FFI_ICHECK(get_element_size(w2_sf) == 1 && w2_sf.is_contiguous() &&
                 w2_sf.numel() >= w2_sf_bytes)
      << "w2_sf must be contiguous 1-byte MMA-swizzled block scales with at least " << w2_sf_bytes
      << " bytes, got " << w2_sf.numel();
  TVM_FFI_ICHECK(g1_alpha.dtype() == dl_float32 && g1_alpha.is_contiguous() &&
                 g1_alpha.numel() >= n_experts)
      << "g1_alpha must be contiguous float32 [E]";
  TVM_FFI_ICHECK(g2_alpha.dtype() == dl_float32 && g2_alpha.is_contiguous() &&
                 g2_alpha.numel() >= n_experts)
      << "g2_alpha must be contiguous float32 [E]";
  TVM_FFI_ICHECK(a1_gs.dtype() == dl_float32 && a1_gs.is_contiguous() &&
                 (a1_gs.numel() == 1 || a1_gs.numel() == n_experts))
      << "a1_gs must be contiguous float32 [1] or [E]";
  TVM_FFI_ICHECK(a2_gs.dtype() == dl_float32 && a2_gs.is_contiguous() &&
                 (a2_gs.numel() == 1 || a2_gs.numel() == n_experts))
      << "a2_gs must be contiguous float32 [1] or [E]";

  const int64_t slots = T * TOPK;
  TVM_FFI_ICHECK(hq.dtype() == dl_int32 && hq.is_contiguous() &&
                 hq.numel() >= slots * MAXT * (I / 8))
      << "hq workspace too small";
  TVM_FFI_ICHECK(hsf.dtype() == dl_float32 && hsf.is_contiguous() &&
                 hsf.numel() >= slots * MAXT * (I / 16))
      << "hsf workspace too small";
  TVM_FFI_ICHECK(part_out.dtype() == dl_float32 && part_out.is_contiguous() &&
                 part_out.numel() >= slots * MAXT * H)
      << "part_out workspace too small";
  TVM_FFI_ICHECK(done.dtype() == dl_int32 && done.is_contiguous() && done.numel() >= H / g2_rows)
      << "done workspace too small";

  // Vectorized accesses: x/w13/w2/part_out use 16-byte loads, out uses 8-byte stores and the
  // block scales use 4-byte loads. Check effective addresses so aligned sub-views still work.
  auto check_align = [](const TensorView& t, uintptr_t align, const char* name) {
    TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0)
        << name << " must be " << align << "-byte aligned";
  };
  check_align(x, 16, "x");
  check_align(w13, 16, "w13");
  check_align(w2, 16, "w2");
  check_align(part_out, 16, "part_out");
  check_align(out, 8, "out");
  check_align(w13_sf, 4, "w13_sf");
  check_align(w2_sf, 4, "w2_sf");

  ffi::CUDADeviceGuard device_guard(x.device().device_id);

  // Compile-time fast paths for Qwen3.8-Flash-Next TP1 (H=2560, I=640, K=10), TP2 (H=2560, I=320,
  // K=10), Qwen3.5 (H=2048, I=512, K=8), plus runtime-generic fallback for ANY (H%128==0, I%64==0,
  // K<=16).
#define DISPATCH_VARIANT(HS, IS, KS)                                                               \
  do {                                                                                             \
    if (!gate_first) {                                                                             \
      if (g2_rows == 64) {                                                                         \
        if (pipeline_w1)                                                                           \
          launch_impl<HS, IS, KS, false, true, 64>(                                                \
              x, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, hq,   \
              hsf, part_out, done, out, pdl, input_scales_are_reciprocal);                         \
        else                                                                                       \
          launch_impl<HS, IS, KS, false, false, 64>(                                               \
              x, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, hq,   \
              hsf, part_out, done, out, pdl, input_scales_are_reciprocal);                         \
      } else {                                                                                     \
        if (pipeline_w1)                                                                           \
          launch_impl<HS, IS, KS, false, true, 128>(                                               \
              x, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, hq,   \
              hsf, part_out, done, out, pdl, input_scales_are_reciprocal);                         \
        else                                                                                       \
          launch_impl<HS, IS, KS, false, false, 128>(                                              \
              x, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, hq,   \
              hsf, part_out, done, out, pdl, input_scales_are_reciprocal);                         \
      }                                                                                            \
    } else {                                                                                       \
      if (g2_rows == 64)                                                                           \
        launch_impl<HS, IS, KS, true, true, 64>(x, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, \
                                                w2, w2_sf, g2_alpha, a2_gs, hq, hsf, part_out,     \
                                                done, out, pdl, input_scales_are_reciprocal);      \
      else                                                                                         \
        launch_impl<HS, IS, KS, true, true, 128>(                                                  \
            x, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, hq,     \
            hsf, part_out, done, out, pdl, input_scales_are_reciprocal);                           \
    }                                                                                              \
    return;                                                                                        \
  } while (0)

  if (H == 2560 && I == 640 && TOPK == 10) {
    DISPATCH_VARIANT(2560, 640, 10);
  } else if (H == 2560 && I == 320 && TOPK == 10) {
    DISPATCH_VARIANT(2560, 320, 10);
  } else if (H == 2048 && I == 512 && TOPK == 8) {
    DISPATCH_VARIANT(2048, 512, 8);
  } else {
    // Generic runtime path (works for ANY H%128==0, I%64==0, TOPK<=16, e.g. I=768, I=1024, I=2304)
    DISPATCH_VARIANT(0, 0, 0);
  }
#undef DISPATCH_VARIANT
}

}  // namespace flashinfer::sm120_det_moe

TVM_FFI_DLL_EXPORT_TYPED_FUNC(sm120_det_nvfp4_moe_decode,
                              flashinfer::sm120_det_moe::sm120_det_nvfp4_moe_decode);
