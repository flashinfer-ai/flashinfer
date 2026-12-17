// SPDX-License-Identifier: Apache-2.0
// FP8 (E4M3FN) weight-only, BF16 activation tensor-core kernels for the small-T
// (T <= 24) HC Down+Inject and Up+Mix on SM100/SM103. They consume and reset the
// same FP32 square sums as kernels.cuh. Weights keep the natural row-major
// storage shared with the large-T route: one finite E4M3FN byte per element and
// one positive FP32 scale per output channel, applied after the dot product.
// Bytes are decoded exactly to BF16 in registers and multiplied by
// register-fed mma.sync m16n8k16 with FP32 accumulation; nothing is dequantized
// to memory and no MMA operand passes through shared memory.
//
// Fragment mapping (swap-AB): MMA rows are weight rows (output channels), MMA
// columns are 8 tokens. Per K64 step, lane (g = lane / 4, q = lane % 4) loads
// the 16 weight bytes [16q, 16q + 16) of rows g and g + 8. Activations use
// coalesced 128-bit loads and a quad exchange to form the matching 16 values.
// The step's
// MMA u (0..3) takes elements 16q + 4u + {0, 1} as k = 2q, 2q + 1 and
// 16q + 4u + {2, 3} as k = 2q + 8, 2q + 9 on BOTH operands. That permutes K
// identically for A and B, so each dot product is unchanged.
//
// Down+Inject: grid ceil((L + 4) / R), R = 8 or 16 output channels per CTA,
// 128 * S threads. Warp w covers branch w % 4 over the (w / 4)-th of S
// contiguous K slices of that branch, for all token tiles. Partial dots meet in
// shared memory once, after the K loop, where the per-branch scale and inverse
// RMS apply to complete branch dots and branches are added in a fixed order.
//
// Up+Mix: grid H / R, R = 8 or 16 hidden indices per CTA, 128 threads. Warp c
// covers branch c over all of L and forms its gated, normalized term in
// registers; the CTA then adds the four branch terms in order.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace flashinfer::hc_sum::w8a16 {
namespace detail {

constexpr int kBranches = 4;
constexpr int kMaxRows = 24;
constexpr int kTokenTile = 8;  // MMA N
constexpr int kStepK = 64;     // K per pipeline step: four m16n8k16
constexpr int kMaxSplit = 4;   // Down K slices per branch
constexpr int kDownMaxThreads = 32 * kBranches * kMaxSplit;
constexpr int kUpThreads = 32 * kBranches;

__host__ __device__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ float sigmoid(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }

// Four E4M3FN bytes to two BF16x2 words in order (byte 0 in the low half of
// lo), exact for every finite code. Mirrors the W8A16 GEMM's converters.
__device__ __forceinline__ void e4m3x4_to_bf16x4(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
  // cvt.rn.bf16x2.e4m3x2: PTX ISA 9.2 (CUDA 13.2), sm_100+.
  asm("{\n"
      ".reg .b16 l, h;\n"
      "mov.b32 {l, h}, %2;\n"
      "cvt.rn.bf16x2.e4m3x2 %0, l;\n"
      "cvt.rn.bf16x2.e4m3x2 %1, h;\n"
      "}\n"
      : "=r"(lo), "=r"(hi)
      : "r"(w));
#else
  // Sign-extend each byte to 16 bits, keep magnitude bits at [10:4] and the
  // sign at [15]; one BF16x2 multiply by 2^120 rebiases the exponent and
  // scales E4M3 denormals exactly.
  asm("{\n"
      ".reg .b32 lo_s, hi_s, k;\n"
      "mov.b32 k, 0x7B807B80;\n"
      "prmt.b32 lo_s, %2, 0, 0x9180;\n"
      "prmt.b32 hi_s, %2, 0, 0xB3A2;\n"
      "shl.b32 lo_s, lo_s, 4;\n"
      "shl.b32 hi_s, hi_s, 4;\n"
      "and.b32 lo_s, lo_s, 0x87F087F0;\n"
      "and.b32 hi_s, hi_s, 0x87F087F0;\n"
      "mul.rn.bf16x2 %0, lo_s, k;\n"
      "mul.rn.bf16x2 %1, hi_s, k;\n"
      "}\n"
      : "=r"(lo), "=r"(hi)
      : "r"(w));
#endif
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Immutable weights, streamed once: last-use policy. Legal before the PDL wait.
__device__ __forceinline__ void load_weight(uint32_t (&dst)[4], const uint8_t* src, bool valid) {
  dst[0] = dst[1] = dst[2] = dst[3] = 0u;
  if (valid) {
    asm volatile("ld.global.lu.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "l"(src));
  }
}

// PDL predecessors may write these inputs during this kernel's lifetime.
// Use coherent loads, ordered after the dependency wait, instead of __ldg.
__device__ __forceinline__ void load_input_v4(uint32_t* dst, const void* src) {
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
               : "l"(src)
               : "memory");
}

__device__ __forceinline__ float load_input_float(const float* src) {
  float value;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(value) : "l"(src) : "memory");
  return value;
}

// Swap lane bit 1 with register-index bit 2 inside each quad. Vector loads
// cover adjacent 16-byte chunks; the result matches the weight K permutation.
__device__ __forceinline__ void activation_fragment(uint32_t (&v)[8]) {
  const bool high = (threadIdx.x & 2) != 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t other = __shfl_xor_sync(0xffffffffu, high ? v[i] : v[i + 4], 2, 4);
    if (high) {
      v[i] = other;
    } else {
      v[i + 4] = other;
    }
  }
}

__device__ __forceinline__ unsigned short load_input_bf16(const nv_bfloat16* src) {
  unsigned short value;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(value) : "l"(src) : "memory");
  return value;
}

// One K64 step for NT token tiles and kW weight rows per lane (rows g and,
// with kW == 2, g + 8; otherwise MMA rows 8..15 are zero). See the file
// comment for the K order; w[i][u] holds elements 16q + 4u + {0..3}.
template <int NT, int kW>
__device__ __forceinline__ void mma_k64(float (&acc)[NT][4], const uint32_t (&w)[kW][4],
                                        const uint32_t (&x)[NT][8]) {
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    uint32_t lo0, hi0, lo1 = 0u, hi1 = 0u;
    e4m3x4_to_bf16x4(w[0][u], lo0, hi0);
    if constexpr (kW == 2) e4m3x4_to_bf16x4(w[1][u], lo1, hi1);
#pragma unroll
    for (int j = 0; j < NT; ++j) mma_bf16(acc[j], lo0, lo1, hi0, hi1, x[j][2 * u], x[j][2 * u + 1]);
  }
}

// Register pipeline of one warp over `steps` K64 steps. Weights (the DRAM
// stream) run deeper than activations (L2-resident). Pointers already include
// the lane's vector-load offset and the warp's K start.
template <int NT, int kW>
struct KLoop {
  static_assert(NT >= 1 && NT * kTokenTile <= kMaxRows && (kW == 1 || kW == 2));
  static constexpr int kWeightStages = 8 / kW;
  static constexpr int kActStages = NT == 1 ? 4 : 2;
  static_assert(kWeightStages % kActStages == 0);

  uint32_t ring_w[kWeightStages][kW][4];
  uint32_t ring_x[kActStages][NT][8];
  const uint8_t* w[kW];
  bool w_valid[kW];
  const nv_bfloat16* x[NT];
  bool x_valid[NT];
  int steps;

  __device__ __forceinline__ void load_w(int stage, int s) {
#pragma unroll
    for (int i = 0; i < kW; ++i) load_weight(ring_w[stage][i], w[i] + s * kStepK, w_valid[i]);
  }

  // Rows past T are zero; every lane still runs every MMA.
  __device__ __forceinline__ void load_x(int stage, int s) {
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int i = 0; i < 8; ++i) ring_x[stage][j][i] = 0u;
      if (x_valid[j]) {
        load_input_v4(ring_x[stage][j], x[j] + s * kStepK);
        load_input_v4(ring_x[stage][j] + 4, x[j] + s * kStepK + 32);
      }
    }
  }

  // Before the PDL wait: weights only.
  __device__ __forceinline__ void prefetch_weights() {
#pragma unroll
    for (int d = 0; d < kWeightStages; ++d) {
      if (d < steps) load_w(d, d);
    }
  }

  // After the PDL wait.
  __device__ __forceinline__ void run(float (&acc)[NT][4]) {
#pragma unroll
    for (int d = 0; d < kActStages; ++d) {
      if (d < steps) load_x(d, d);
    }
#pragma unroll 1
    for (int s0 = 0; s0 < steps; s0 += kWeightStages) {
#pragma unroll
      for (int d = 0; d < kWeightStages; ++d) {
        const int s = s0 + d;
        if (s < steps) {
          // Refill a slot only after its MMAs: no second copy of a stage is
          // live, which matters under the 128-register bound of 512 threads.
          const int da = d % kActStages;
          // Transform only the consumed tile; a shuffle in load_x would
          // wait on the new prefetch before other ready stages can run.
#pragma unroll
          for (int j = 0; j < NT; ++j) activation_fragment(ring_x[da][j]);
          mma_k64<NT, kW>(acc, ring_w[d], ring_x[da]);
          if (s + kWeightStages < steps) load_w(d, s + kWeightStages);
          if (s + kActStages < steps) load_x(da, s + kActStages);
        }
      }
    }
  }
};

struct DownParams {
  const nv_bfloat16* residual;
  const float* sums;
  const uint8_t* qdown;
  const float* scales;
  nv_bfloat16* down;
  float* alpha;
  int rows;
  int lowrank;
  int npad;
  int down_stride;
  float eps;
};

template <int H, int NT, int kW>
__global__ void __launch_bounds__(kDownMaxThreads)
    down_kernel(const DownParams __grid_constant__ p) {
  static_assert(H > 0 && H % 512 == 0 && H <= 16384);
  constexpr int kRows = 8 * kW;
  constexpr int kTokens = NT * kTokenTile;
  __shared__ __align__(16) float s_dot[kBranches * kMaxSplit][kRows][kTokens];
  __shared__ float s_scale[kBranches * kRows];
  __shared__ float s_inv[kTokens * kBranches];

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int g = lane / 4;
  const int quad = lane % 4;
  const int split = blockDim.x / (32 * kBranches);
  const int branch = warp % kBranches;
  const int part = warp / kBranches;
  const int outputs = p.lowrank + kBranches;
  const int n0 = blockIdx.x * kRows;
  const int steps = H / kStepK / split;
  const int k0 = part * steps * kStepK + quad * 16;
  const int activation_k0 = part * steps * kStepK + 8 * (2 * (quad & 1) + (quad >> 1));

  KLoop<NT, kW> loop;
  loop.steps = steps;
#pragma unroll
  for (int i = 0; i < kW; ++i) {
    // Rows past L + 4 are zero; padding rows up to Npad are never read.
    const int n = n0 + g + 8 * i;
    loop.w_valid[i] = n < outputs;
    loop.w[i] = p.qdown + (int64_t(branch) * p.npad + min(n, outputs - 1)) * H + k0;
  }
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int t = j * kTokenTile + g;
    loop.x_valid[j] = t < p.rows;
    loop.x[j] = p.residual + (int64_t(min(t, p.rows - 1)) * kBranches + branch) * H + activation_k0;
  }

  // Immutable weight scales and weights may be loaded before the dependency.
  float epi_scale = 0.0f;
  if (tid < kBranches * kRows) {
    const int n = n0 + tid % kRows;
    if (n < outputs) epi_scale = __ldg(p.scales + int64_t(tid / kRows) * p.npad + n);
  }
  loop.prefetch_weights();

  // Activations and carried sums may still be produced on this stream.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float epi_sum = 0.0f;
  if (tid < kBranches * kTokens && tid / kBranches < p.rows) {
    epi_sum = load_input_float(p.sums + tid);
  }

  float acc[NT][4] = {};
  loop.run(acc);

  if (tid < kBranches * kRows) s_scale[tid] = epi_scale;
  if (tid < kBranches * kTokens) s_inv[tid] = rsqrtf(epi_sum * (1.0f / H) + p.eps);
  // acc[j] = rows (g, g + 8) x tokens (8j + 2q, 8j + 2q + 1).
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int t = j * kTokenTile + 2 * quad;
    *reinterpret_cast<float2*>(&s_dot[warp][g][t]) = make_float2(acc[j][0], acc[j][1]);
    if constexpr (kW == 2) {
      *reinterpret_cast<float2*>(&s_dot[warp][g + 8][t]) = make_float2(acc[j][2], acc[j][3]);
    }
  }
  __syncthreads();

  for (int idx = tid; idx < p.rows * kRows; idx += blockDim.x) {
    const int t = idx / kRows;
    const int r = idx % kRows;
    const int n = n0 + r;
    if (n >= outputs) continue;
    float raw = 0.0f;
#pragma unroll
    for (int c = 0; c < kBranches; ++c) {
      float branch_dot = 0.0f;
      for (int s = 0; s < split; ++s) branch_dot += s_dot[c + kBranches * s][r][t];
      raw += branch_dot * s_scale[c * kRows + r] * s_inv[t * kBranches + c];
    }
    const float x = 0.25f * raw;
    if (n < p.lowrank) {
      p.down[int64_t(t) * p.down_stride + n] = __float2bfloat16_rn(x * sigmoid(x));
    } else {
      p.alpha[t * kBranches + n - p.lowrank] = 2.0f * sigmoid(x);
    }
  }
}

struct UpParams {
  const nv_bfloat16* down;
  const uint8_t* qup;
  const float* scales;
  const nv_bfloat16* residual;
  const nv_bfloat16* norm;
  const float* sums;
  nv_bfloat16* mixed;
  float* next_sums;
  int rows;
  int lowrank;
  int down_stride;
  int weight_stride;
  float eps;
};

template <int H, int NT, int kW>
__global__ void __launch_bounds__(kUpThreads) up_kernel(const UpParams __grid_constant__ p) {
  static_assert(H > 0 && H % 512 == 0 && H <= 16384);
  constexpr int kRows = 8 * kW;
  constexpr int kTokens = NT * kTokenTile;
  static_assert(kBranches * kMaxRows <= kUpThreads);
  __shared__ float s_mix[kBranches][kTokens][kRows];

  const int tid = threadIdx.x;
  const int branch = tid / 32;
  const int lane = tid % 32;
  const int g = lane / 4;
  const int quad = lane % 4;
  const int h0 = blockIdx.x * kRows;

  KLoop<NT, kW> loop;
  loop.steps = p.lowrank / kStepK;
#pragma unroll
  for (int i = 0; i < kW; ++i) {
    loop.w_valid[i] = true;
    loop.w[i] = p.qup + (int64_t(branch) * H + h0 + g + 8 * i) * p.weight_stride + quad * 16;
  }
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int t = j * kTokenTile + g;
    loop.x_valid[j] = t < p.rows;
    loop.x[j] =
        p.down + int64_t(min(t, p.rows - 1)) * p.down_stride + 8 * (2 * (quad & 1) + (quad >> 1));
  }

  // Immutable per-row operands of this lane's accumulator rows g + 8i.
  float scale[kW];
  float gamma[kW];
#pragma unroll
  for (int i = 0; i < kW; ++i) {
    const int h = h0 + g + 8 * i;
    scale[i] = __ldg(p.scales + int64_t(branch) * H + h);
    const unsigned short bits =
        __ldg(reinterpret_cast<const unsigned short*>(p.norm) + int64_t(h) * kBranches + branch);
    gamma[i] = 1.0f + __uint_as_float(uint32_t(bits) << 16);
  }
  loop.prefetch_weights();

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // No activation, statistic or output access is allowed before this wait.
  if (blockIdx.x == 0 && tid < kBranches * p.rows) p.next_sums[tid] = 0.0f;

  // Token-side operands of tokens 8j + 2q + e; they do not depend on logits.
  float sum[NT][2];
  unsigned short res[NT][2][kW];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int t = j * kTokenTile + 2 * quad + e;
      sum[j][e] = 0.0f;
#pragma unroll
      for (int i = 0; i < kW; ++i) res[j][e][i] = 0;
      if (t < p.rows) {
        sum[j][e] = load_input_float(p.sums + t * kBranches + branch);
#pragma unroll
        for (int i = 0; i < kW; ++i) {
          res[j][e][i] =
              load_input_bf16(p.residual + (int64_t(t) * kBranches + branch) * H + h0 + g + 8 * i);
        }
      }
    }
  }

  float acc[NT][4] = {};
  loop.run(acc);

  // acc[j][2i + e] = row g + 8i, token 8j + 2q + e.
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
        s_mix[branch][t][g + 8 * i] = sigmoid(acc[j][2 * i + e] * scale[i]) * normed;
      }
    }
  }
  __syncthreads();

  for (int idx = tid; idx < p.rows * kRows; idx += kUpThreads) {
    const int t = idx / kRows;
    const int r = idx % kRows;
    float mix = 0.0f;
#pragma unroll
    for (int c = 0; c < kBranches; ++c) mix += s_mix[c][t][r];
    p.mixed[int64_t(t) * H + h0 + r] = __float2bfloat16_rn(0.25f * mix);
  }
}

inline bool aligned(const void* ptr, uintptr_t bytes) {
  return reinterpret_cast<uintptr_t>(ptr) % bytes == 0;
}

inline bool valid_eps(float eps) { return std::isfinite(eps) && eps > 0.0f; }

inline cudaError_t multiprocessor_count(int& count) {
  int device = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err == cudaSuccess) {
    err = cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
  }
  return err;
}

// Token tiles (1..3) and weight rows per lane (1: R = 8, 2: R = 16).
template <typename Launch>
cudaError_t dispatch_tiles(int rows, bool wide, Launch&& launch) {
  const auto with_rows = [&](auto nt) {
    return wide ? launch(nt, std::integral_constant<int, 2>{})
                : launch(nt, std::integral_constant<int, 1>{});
  };
  switch (ceil_div(rows, kTokenTile)) {
    case 1:
      return with_rows(std::integral_constant<int, 1>{});
    case 2:
      return with_rows(std::integral_constant<int, 2>{});
    case 3:
      return with_rows(std::integral_constant<int, 3>{});
    default:
      return cudaErrorInvalidValue;
  }
}

template <typename Kernel, typename Params>
cudaError_t launch_pdl(Kernel kernel, dim3 grid, int threads, size_t smem, cudaStream_t stream,
                       Params params) {
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = dim3(threads);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, params);
}

}  // namespace detail

// residual[T,4,H] BF16, sums[T,4] FP32, qdown[4,Npad,H] E4M3FN bytes,
// scales[4,Npad] FP32. Writes down[t, :L] = bf16(silu(raw / 4)) and alpha[T,4] =
// 2 * sigmoid(raw / 4) from the four Inject rows; down[t, L:stride] is never
// touched. Outputs must not alias inputs.
template <int H>
cudaError_t launch_down(const nv_bfloat16* residual, const float* sums, const uint8_t* qdown,
                        const float* scales, nv_bfloat16* down, float* alpha, int rows, int lowrank,
                        int npad, int down_stride, float eps, cudaStream_t stream) {
  static_assert(H > 0 && H % 512 == 0 && H <= 16384);
  using namespace detail;
  if (rows < 0 || rows > kMaxRows || lowrank <= 0 || lowrank % kStepK != 0 ||
      npad < lowrank + kBranches || npad % 8 != 0 || down_stride < lowrank || !valid_eps(eps) ||
      !aligned(residual, 16) || !aligned(qdown, 16) || !aligned(sums, 16)) {
    return cudaErrorInvalidValue;
  }
  if (rows == 0) return cudaSuccess;
  int sms = 0;
  const cudaError_t err = multiprocessor_count(sms);
  if (err != cudaSuccess) return err;
  // Narrow output: prefer 8-channel tiles until 16-channel tiles alone cover
  // the device, then split each branch's K over more warps while CTAs are few.
  const int outputs = lowrank + kBranches;
  const bool wide = ceil_div(outputs, 16) >= sms;
  const int tiles = ceil_div(outputs, wide ? 16 : 8);
  const int split = tiles <= sms ? kMaxSplit : tiles <= 2 * sms ? 2 : 1;
  const DownParams params{residual, sums,    qdown, scales,      down, alpha,
                          rows,     lowrank, npad,  down_stride, eps};
  return dispatch_tiles(rows, wide, [&](auto nt, auto kw) {
    constexpr int NT = decltype(nt)::value;
    constexpr int KW = decltype(kw)::value;
    return launch_pdl(down_kernel<H, NT, KW>, dim3(tiles), 32 * kBranches * split, 0, stream,
                      params);
  });
}

// down[T, stride] BF16 (first L columns read), qup[4,H,weight_stride] E4M3FN
// bytes, scales[4,H] FP32, residual[T,4,H] BF16, norm[H,4] BF16 (gamma = 1 +
// norm), sums[T,4] FP32. Writes mixed[T,H] BF16 and zeroes next_sums[T,4], which
// must not overlap sums; current sums are only read.
template <int H>
cudaError_t launch_up(const nv_bfloat16* down, const uint8_t* qup, const float* scales,
                      const nv_bfloat16* residual, const nv_bfloat16* norm, const float* sums,
                      nv_bfloat16* mixed, float* next_sums, int rows, int lowrank, int down_stride,
                      int weight_stride, float eps, cudaStream_t stream) {
  static_assert(H > 0 && H % 512 == 0 && H <= 16384);
  using namespace detail;
  if (rows < 0 || rows > kMaxRows || lowrank <= 0 || lowrank % kStepK != 0 ||
      down_stride < lowrank || down_stride % 8 != 0 || weight_stride < lowrank ||
      weight_stride % 16 != 0 || !valid_eps(eps) || !aligned(down, 16) || !aligned(qup, 16) ||
      !aligned(norm, 8) || !aligned(sums, 16)) {
    return cudaErrorInvalidValue;
  }
  if (rows == 0) return cudaSuccess;
  const uintptr_t sums_begin = reinterpret_cast<uintptr_t>(sums);
  const uintptr_t next_begin = reinterpret_cast<uintptr_t>(next_sums);
  const uintptr_t stat_bytes = sizeof(float) * kBranches * uintptr_t(rows);
  if (next_begin < sums_begin + stat_bytes && sums_begin < next_begin + stat_bytes) {
    return cudaErrorInvalidValue;
  }
  int sms = 0;
  const cudaError_t err = multiprocessor_count(sms);
  if (err != cudaSuccess) return err;
  // 16-row tiles once they still give two CTAs per SM, else 8-row tiles.
  const bool wide = H / 16 >= 2 * sms;
  const int tiles = H / (wide ? 16 : 8);
  const UpParams params{down,      qup,  scales,  residual,    norm,          sums, mixed,
                        next_sums, rows, lowrank, down_stride, weight_stride, eps};
  return dispatch_tiles(rows, wide, [&](auto nt, auto kw) {
    constexpr int NT = decltype(nt)::value;
    constexpr int KW = decltype(kw)::value;
    return launch_pdl(up_kernel<H, NT, KW>, dim3(tiles), kUpThreads, 0, stream, params);
  });
}

}  // namespace flashinfer::hc_sum::w8a16
