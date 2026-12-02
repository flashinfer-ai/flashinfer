// SPDX-License-Identifier: Apache-2.0
// Small-T (T <= kMaxSmallRows) FP8 Up+Mix with shared-memory operand staging.
// Same contract, operands, fragment mapping, accumulation order and epilogue as
// w8a16::launch_up in weight_only.cuh (which covers T <= 24), hence
// bit-identical output there, for L in {64, 192, 320, 448}: the
// HC contract L + 4 <= round_up(L, 128) admits only L = 64 (mod 128), so only odd
// K64 step counts are instantiated. Other L, or a residual that is not 16-byte
// aligned, use that register kernel.
//
// Up is a small-K GEMM (K = L, N = 4H, M = T <= 80) far below one wave of tiles:
// its time is a dependency chain, not throughput, so raising occupancy does not
// help. The chain after the PDL wait is reduced to one L2 round trip:
//  * Every CTA reads the whole [T, L] activation tile. The CTA stages it once
//    with L1-allocating cp.async (CTAs sharing an SM hit L1; bypassing L1
//    concentrates every CTA's requests on the same few L2 lines), into token rows
//    skewed by 16 bytes so that the eight rows of an MMA B fragment fall in
//    distinct banks. Warps read B fragments in fragment order: no quad shuffle.
//  * For T > 8 the residual rows and current sums join the same cp.async group;
//    plain loads issued before cp.async.wait_all were scheduled after it,
//    serializing a second round trip.
//  * K is a template constant, so ptxas pipelines the shared loads of step s + 1
//    under the MMAs of step s.
//  * Before the PDL wait only immutable weights, scales and RMS-weight bits are
//    loaded, and nothing consumes them there: forming gamma before the wait
//    stalled the warp on that load ahead of the wait and the activation fetch.
// Geometry: grid H / (8 kW) CTAs of 128 threads; warp c = branch c covers 8 kW
// hidden indices over all of K and all NT token tiles. kW = 2 (all 16 MMA rows)
// for T > 8, kW = 1 for T <= 8, as measured on GB300 at H = 2560, L = 320.
#pragma once
#include "weight_only.cuh"

namespace flashinfer::hc_sum::w8a16::smem_up {

using detail::kBranches;
using detail::kStepK;
using detail::kTokenTile;
using detail::UpParams;

constexpr int kMaxSteps = 7;  // L <= 448
constexpr int kThreads = 32 * kBranches;
// Token rows of the small-T path; static shared memory (mix, residual
// and sums staging) is about 3.2 KB per token tile.
constexpr int kMaxSmallRows = 80;

__host__ __device__ constexpr int row_bytes(int steps) { return steps * kStepK * 2 + 16; }

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return uint32_t(__cvta_generic_to_shared(ptr));
}

// L1-allocating 16-byte copy; src_bytes = 0 zero-fills the destination.
__device__ __forceinline__ void cp_async_ca16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes)
               : "memory");
}

template <int H, int NT, int kSteps>
__global__ void __launch_bounds__(kThreads, NT == 1 ? 3 : 2)
    up_smem_kernel(const UpParams __grid_constant__ p) {
  static_assert(H > 0 && H % 512 == 0 && H <= 16384);
  static_assert(NT >= 1 && NT * kTokenTile <= kMaxSmallRows);
  static_assert(kSteps >= 1 && kSteps <= kMaxSteps);
  constexpr int kW = NT == 1 ? 1 : 2;      // weight rows per lane: g (and g + 8)
  constexpr bool kStageEpilogue = NT > 1;  // residual/sums in the cp.async group
  constexpr int kRows = 8 * kW;
  constexpr int kTokens = NT * kTokenTile;
  constexpr int kRowBytes = row_bytes(kSteps);
  extern __shared__ __align__(16) uint8_t s_act[];  // [kTokens][kRowBytes]
  __shared__ float s_mix[kBranches][kTokens][kRows];
  __shared__ __align__(16) unsigned short s_res[kStageEpilogue ? kTokens : 1][kBranches][kRows];
  __shared__ __align__(16) float s_sum[kStageEpilogue ? kTokens : 1][kBranches];

  const int tid = threadIdx.x;
  const int branch = tid / 32;
  const int lane = tid % 32;
  const int g = lane / 4;
  const int quad = lane % 4;
  const int h0 = blockIdx.x * kRows;

  // Immutable operands only; none of them is consumed before the PDL wait.
  uint32_t w[kSteps][kW][4];
#pragma unroll
  for (int i = 0; i < kW; ++i) {
    const uint8_t* wp =
        p.qup + (int64_t(branch) * H + h0 + g + 8 * i) * p.weight_stride + quad * 16;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) detail::load_weight(w[s][i], wp + s * kStepK, true);
  }
  float scale[kW];
  unsigned short gamma_bits[kW];
#pragma unroll
  for (int i = 0; i < kW; ++i) {
    const int h = h0 + g + 8 * i;
    scale[i] = __ldg(p.scales + int64_t(branch) * H + h);
    gamma_bits[i] =
        __ldg(reinterpret_cast<const unsigned short*>(p.norm) + int64_t(h) * kBranches + branch);
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // No activation, statistic or output access is allowed before this wait.
  if (blockIdx.x == 0) {
    for (int i = tid; i < kBranches * p.rows; i += kThreads) p.next_sums[i] = 0.0f;
  }

  // Activation tile, zero-filled past T: 16-byte chunks, kSteps * 8 per token row.
  constexpr int kChunks = kSteps * 8;
  const uint32_t act = smem_u32(s_act);
  for (int c = tid; c < kTokens * kChunks; c += kThreads) {
    const int t = c / kChunks;
    const int k8 = c - t * kChunks;
    const bool valid = t < p.rows;
    cp_async_ca16(act + t * kRowBytes + k8 * 16,
                  p.down + int64_t(valid ? t : 0) * p.down_stride + k8 * 8, valid ? 16u : 0u);
  }

  // Token-side epilogue operands of tokens 8j + 2q + e; rows past T stay zero.
  float sum[NT][2] = {};
  unsigned short res[NT][2][kW] = {};
  if constexpr (kStageEpilogue) {
    // Residual: one 16-byte chunk (8 hidden indices) per token, branch and half.
    for (int c = tid; c < p.rows * kBranches * kW; c += kThreads) {
      const int t = c / (kBranches * kW);
      const int b = (c / kW) % kBranches;
      const int k = c % kW;
      cp_async_ca16(smem_u32(&s_res[t][b][8 * k]),
                    p.residual + (int64_t(t) * kBranches + b) * H + h0 + 8 * k, 16u);
    }
    for (int t = tid; t < p.rows; t += kThreads) {
      cp_async_ca16(smem_u32(&s_sum[t][0]), p.sums + t * kBranches, 16u);
    }
  } else {
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int t = j * kTokenTile + 2 * quad + e;
        if (t < p.rows) {
          sum[j][e] = detail::load_input_float(p.sums + t * kBranches + branch);
#pragma unroll
          for (int i = 0; i < kW; ++i) {
            res[j][e][i] = detail::load_input_bf16(
                p.residual + (int64_t(t) * kBranches + branch) * H + h0 + g + 8 * i);
          }
        }
      }
    }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  if constexpr (kStageEpilogue) {
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int t = j * kTokenTile + 2 * quad + e;
        if (t < p.rows) {
          sum[j][e] = s_sum[t][branch];
#pragma unroll
          for (int i = 0; i < kW; ++i) res[j][e][i] = s_res[t][branch][g + 8 * i];
        }
      }
    }
  }

  // B fragment word i of tile j, step s = elements 16q + 2i, 2i + 1 of token row
  // 8j + g: two 16-byte shared loads, already in the K order of mma_k64.
  float acc[NT][4] = {};
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    uint32_t x[NT][8];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const uint8_t* src = s_act + (j * kTokenTile + g) * kRowBytes + (s * kStepK + 16 * quad) * 2;
      const uint4 a = *reinterpret_cast<const uint4*>(src);
      const uint4 b = *reinterpret_cast<const uint4*>(src + 16);
      x[j][0] = a.x;
      x[j][1] = a.y;
      x[j][2] = a.z;
      x[j][3] = a.w;
      x[j][4] = b.x;
      x[j][5] = b.y;
      x[j][6] = b.z;
      x[j][7] = b.w;
    }
    detail::mma_k64<NT, kW>(acc, w[s], x);
  }

  // acc[j][2i + e] = row g + 8i, token 8j + 2q + e. Same arithmetic as up_kernel.
  float gamma[kW];
#pragma unroll
  for (int i = 0; i < kW; ++i) gamma[i] = 1.0f + __uint_as_float(uint32_t(gamma_bits[i]) << 16);
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int t = j * kTokenTile + 2 * quad + e;
      const float inv = rsqrtf(sum[j][e] * (1.0f / H) + p.eps);
#pragma unroll
      for (int i = 0; i < kW; ++i) {
        const float r = __uint_as_float(uint32_t(res[j][e][i]) << 16);
        const float normed = __bfloat162float(__float2bfloat16_rn(r * inv * gamma[i]));
        s_mix[branch][t][g + 8 * i] = detail::sigmoid(acc[j][2 * i + e] * scale[i]) * normed;
      }
    }
  }
  __syncthreads();

  for (int idx = tid; idx < p.rows * kRows; idx += kThreads) {
    const int t = idx / kRows;
    const int r = idx % kRows;
    float mix = 0.0f;
#pragma unroll
    for (int c = 0; c < kBranches; ++c) mix += s_mix[c][t][r];
    p.mixed[int64_t(t) * H + h0 + r] = __float2bfloat16_rn(0.25f * mix);
  }
}

namespace detail_launch {

template <int H, int NT, int kSteps>
cudaError_t launch(const UpParams& params, cudaStream_t stream) {
  constexpr int kW = NT == 1 ? 1 : 2;
  const size_t smem = size_t(NT) * kTokenTile * row_bytes(kSteps);
  const auto kernel = up_smem_kernel<H, NT, kSteps>;
  if constexpr (NT > 3) {
    // Static (about 3.2 KB per token tile) plus dynamic staging can pass the
    // default 48 KB per block. Idempotent, per current device and not
    // stream-ordered (capture-safe).
    const cudaError_t err =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    if (err != cudaSuccess) return err;
  }
  return detail::launch_pdl(kernel, dim3(H / (8 * kW)), kThreads, smem, stream, params);
}

template <int H, int NT>
cudaError_t launch_steps(int steps, const UpParams& params, cudaStream_t stream) {
  switch (steps) {
    case 1:
      return launch<H, NT, 1>(params, stream);
    case 3:
      return launch<H, NT, 3>(params, stream);
    case 5:
      return launch<H, NT, 5>(params, stream);
    case 7:
      return launch<H, NT, 7>(params, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace detail_launch

// Same arguments, checks and outputs as w8a16::launch_up, which it calls for an
// L outside {64, 192, 320, 448} or a residual base that is not 16-byte aligned.
template <int H>
cudaError_t launch_up(const nv_bfloat16* down, const uint8_t* qup, const float* scales,
                      const nv_bfloat16* residual, const nv_bfloat16* norm, const float* sums,
                      nv_bfloat16* mixed, float* next_sums, int rows, int lowrank, int down_stride,
                      int weight_stride, float eps, cudaStream_t stream) {
  static_assert(H > 0 && H % 512 == 0 && H <= 16384);
  using namespace detail;
  if (lowrank <= 0 || lowrank % kStepK != 0 || lowrank / kStepK > kMaxSteps ||
      (lowrank / kStepK) % 2 == 0 || !aligned(residual, 16)) {
    if (rows > kMaxRows) return cudaErrorNotSupported;  // the register kernel's limit
    return w8a16::launch_up<H>(down, qup, scales, residual, norm, sums, mixed, next_sums, rows,
                               lowrank, down_stride, weight_stride, eps, stream);
  }
  if (rows < 0 || rows > kMaxSmallRows || down_stride < lowrank || down_stride % 8 != 0 ||
      weight_stride < lowrank || weight_stride % 16 != 0 || !valid_eps(eps) || !aligned(down, 16) ||
      !aligned(qup, 16) || !aligned(norm, 8) || !aligned(sums, 16)) {
    return cudaErrorInvalidValue;
  }
  if (rows == 0) return cudaSuccess;
  const uintptr_t sums_begin = reinterpret_cast<uintptr_t>(sums);
  const uintptr_t next_begin = reinterpret_cast<uintptr_t>(next_sums);
  const uintptr_t stat_bytes = sizeof(float) * kBranches * uintptr_t(rows);
  if (next_begin < sums_begin + stat_bytes && sums_begin < next_begin + stat_bytes) {
    return cudaErrorInvalidValue;
  }
  const UpParams params{down,      qup,  scales,  residual,    norm,          sums, mixed,
                        next_sums, rows, lowrank, down_stride, weight_stride, eps};
  const int steps = lowrank / kStepK;
  switch (ceil_div(rows, kTokenTile)) {
    case 1:
      return detail_launch::launch_steps<H, 1>(steps, params, stream);
    case 2:
      return detail_launch::launch_steps<H, 2>(steps, params, stream);
    case 3:
      return detail_launch::launch_steps<H, 3>(steps, params, stream);
    case 4:
      return detail_launch::launch_steps<H, 4>(steps, params, stream);
    case 5:
      return detail_launch::launch_steps<H, 5>(steps, params, stream);
    case 6:
      return detail_launch::launch_steps<H, 6>(steps, params, stream);
    case 7:
      return detail_launch::launch_steps<H, 7>(steps, params, stream);
    case 8:
      return detail_launch::launch_steps<H, 8>(steps, params, stream);
    case 9:
      return detail_launch::launch_steps<H, 9>(steps, params, stream);
    case 10:
      return detail_launch::launch_steps<H, 10>(steps, params, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace flashinfer::hc_sum::w8a16::smem_up
