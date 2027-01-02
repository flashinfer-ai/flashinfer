// SPDX-License-Identifier: Apache-2.0
// Adapted from NVlabs/Sana, techniques/sparse_backends/sol_attn2/sm103
// at b7eae64b10f32fb0195670614f4c2db525247d27. Modifications for FlashInfer:
// compact GQA, strided QKV, fused rotation, learned sinks and SM107a E2M1.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "sol_attn2.cuh"

namespace {
struct DevStateTrueV3 {
  int sms = 148;
  bool ok = false;
  cudaStream_t st_v = nullptr;
  cudaEvent_t ev_in = nullptr, ev_v = nullptr;
};
std::mutex g_tv3_mu;
std::unordered_map<int, DevStateTrueV3> g_tv3_st;
DevStateTrueV3& get_tv3_state(int dev) {
  std::lock_guard<std::mutex> lk(g_tv3_mu);
  auto& d = g_tv3_st[dev];
  if (!d.ok) {
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&d.st_v, cudaStreamNonBlocking));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&d.ev_in, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&d.ev_v, cudaEventDisableTiming));
    auto set = [](auto fn, size_t sz) {
      C10_CUDA_CHECK(
          cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sz));
    };
    constexpr size_t sz_s = sizeof(SmemTrueV3<5, 4, 256>);
    set(f4_sol_aas_true512_kernel<true, true>, sz_s);
    set(f4_sol_aas_true512_kernel<true, true, true>, sz_s);
    d.ok = true;
  }
  return d;
}

}  // namespace

// ======================================================================================
// PyBind11 API
// ======================================================================================
#ifndef SOL_ATTN2_E2M1
// Same sign-magnitude INT4 and UE4M3 operands as Mean. Only the 128-element
// query centre and the unpadded key centres escape this stage.
#endif
namespace {

#ifndef SOL_ATTN2_E2M1
__device__ __forceinline__ float prep_weighted(uint32_t code, float step) {
  const float v = float(code & 7u) * step;
  return (code & 8u) ? -v : v;
}

// Each weight before the add is an exact product of a 3-bit magnitude,
// a UE4M3 scale and a count in 0..8. Thus FP32 FMA retains the same sum.
__device__ __forceinline__ void prep_q_accum(uint32_t pair, float step, float& x, float& y) {
  asm("{ .reg .b16 l,h; .reg .f32 a,b; .reg .b64 q,s,scale,v;"
      " mov.b32 {l,h},%2; cvt.f32.f16 a,l; cvt.f32.f16 b,h;"
      " mov.b64 q,{a,b}; mov.b64 scale,{%3,%3}; mov.b64 s,{%4,%5};"
      " fma.rn.f32x2 v,q,scale,s; mov.b64 {%0,%1},v; }"
      : "=f"(x), "=f"(y)
      : "r"(pair), "f"(step), "f"(x), "f"(y));
}

__device__ __forceinline__ uint32_t prep_q_e4pair(uint32_t raw) {
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(out) : "h"(uint16_t(raw)));
  return out;
}

template <bool half>
#endif
__device__ __forceinline__ void prep_q_step(uint32_t bits, float step, float (&s)[8]) {
#ifndef SOL_ATTN2_E2M1
  if constexpr (half) {
#endif
#pragma unroll
#ifdef SOL_ATTN2_E2M1
    for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], prep_weighted(bits >> (4 * j), step));
#else
  for (int j = 0; j < 4; ++j) {
    const uint32_t x = bits >> (4 * j);
    const uint32_t pair = (x & 0x00070007u) | ((x << 12) & 0x80008000u);
    prep_q_accum(pair, step * 16777216.f, s[j], s[j + 4]);
  }
}
else {
  const uint32_t even = (bits & 0x07070707u) | ((bits << 4) & 0x80808080u);
  const uint32_t odd = ((bits >> 4) & 0x07070707u) | (bits & 0x80808080u);
  prep_q_accum(prep_q_e4pair(even), step * 512.f, s[0], s[2]);
  prep_q_accum(prep_q_e4pair(even >> 16), step * 512.f, s[4], s[6]);
  prep_q_accum(prep_q_e4pair(odd), step * 512.f, s[1], s[3]);
  prep_q_accum(prep_q_e4pair(odd >> 16), step * 512.f, s[5], s[7]);
}
#endif
  }

  __global__ void decode_groups_mean(const uint8_t* __restrict__ q, const uint8_t* __restrict__ k,
                                     float* __restrict__ qc, float* __restrict__ kc, int nq, int ng,
                                     int nb, int tq, bool shared_kv) {
    const int tile = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int groups = (nq + 3) / 4;
    if (tile >= groups) {
      const int i = (tile - groups) * 16 + tid / 16;
      if (i >= nb) return;
      const int w = tid & 15, sg = w >> 1, r = i & 255;
      // Decode from the shared centers into independent per-Q-head FP32 workspaces.
      const uint8_t* raw = k + (size_t(shared_kv ? 0 : h) * ng + (i >> 8)) * 18432;
      const int physical = (r & 128) + ((r & 64) >> 5) + 4 * (r & 31) + ((r & 32) >> 5);
      const int sf = 16384 + (sg >> 2) * 1024 + 4 * physical + (sg & 3);
      const int offset = (r >> 3) * 512 + (w >> 2) * 128 + (r & 7) * 16 + (w & 3) * 4;
      const uint32_t bits = *reinterpret_cast<const uint32_t*>(raw + offset);
      const float step = ue4m3_dec(raw[sf]);
      float* dst = kc + (size_t(h) * nb + i) * 128;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t a = bits >> (16 * j);
        reinterpret_cast<float4*>(dst)[2 * w + j] =
            make_float4(prep_weighted(a, step), prep_weighted(a >> 4, step),
                        prep_weighted(a >> 8, step), prep_weighted(a >> 12, step));
      }
      return;
    }
    // Four rows of query blocks per CTA. Two warps in each block divide
    // the 128 channels while each subgroup owns one of four partial sums.
    const int block = tile * 4 + tid / 64;
    if (block >= nq) return;
    const int w = ((tid >> 5) & 1) * 8 + (tid & 7), sg = w >> 1, g = (tid >> 3) & 3;
    const int valid = min(128, tq - block * 128);
    const size_t qi = size_t(h) * nq + block;
    const uint8_t* raw = q + qi * 11264 + 9216;
    float s[8] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 4 * i + g;
      const int sf = 1024 + (sg >> 2) * 512 + r * 16 + (sg & 3);
      const int offset = (r >> 3) * 512 + (w >> 2) * 128 + (r & 7) * 16 + (w & 3) * 4;
      const uint32_t bits = *reinterpret_cast<const uint32_t*>(raw + offset);
      const float count = float(min(8, max(0, valid - 8 * r)));
      const float step = ue4m3_dec(raw[sf]) * count;
#ifdef SOL_ATTN2_E2M1
      prep_q_step(bits, step, s);
#else
    prep_q_step<false>(bits, step, s);
#endif
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = s[i];
      s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, a, 8));
      s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, a, 16));
      s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, a, 24));
    }
    if (g == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s[i] = valid == 128 ? __fmul_rn(s[i], 1.f / 128.f) : __fdiv_rn(s[i], float(valid));
      }
      float4* out = reinterpret_cast<float4*>(qc + qi * 128 + 8 * w);
      out[0] = make_float4(s[0], s[1], s[2], s[3]);
      out[1] = make_float4(s[4], s[5], s[6], s[7]);
    }
  }

  void decode_mean(torch::Tensor q, torch::Tensor k, torch::Tensor qc, torch::Tensor kc,
                   int64_t tq) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && k.dim() == 3 && q.size(2) == 11264 &&
                k.size(2) == 18432);
    const auto h = q.size(0), nq = q.size(1), ng = k.size(1);
    TORCH_CHECK(qc.dim() == 3 && kc.dim() == 3 && qc.size(0) == h && kc.size(0) == h);
    const auto nb = kc.size(1);
    const bool shared_kv = h == 8 && k.size(0) == 1;
    TORCH_CHECK(h > 0 && h <= 65535 && (k.size(0) == h || shared_kv) && nb > 0 && nb <= 33554432);
    TORCH_CHECK(ng == (nb + 255) / 256 && tq > 0 && tq <= 2147483391LL && nq == (tq + 127) / 128);
    TORCH_CHECK(qc.size(1) == nq && qc.size(2) == 128 && kc.size(2) == 128);
    for (const auto& t : {q, k, qc, kc})
      TORCH_CHECK(t.device() == q.device() && t.is_contiguous() && !(uintptr_t(t.data_ptr()) & 15));
    c10::cuda::CUDAGuard guard(q.device());
    decode_groups_mean<<<dim3((nq + 3) / 4 + (nb + 15) / 16, h), 256, 0,
                         at::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<uint8_t>(), k.data_ptr<uint8_t>(), qc.data_ptr<float>(), kc.data_ptr<float>(),
        int(nq), int(ng), int(nb), int(tq), shared_kv);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  }

}  // namespace

namespace {

// Keep PyTorch's two rounded operations. Input and output are FP32 even
// when compiled in the fast-math translation unit used by the Core.
__device__ __forceinline__ float prep_mul32(float a, float b) {
  float out;
  asm("mul.rn.f32 %0,%1,%2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ float prep_add32(float a, float b) {
  float out;
  asm("add.rn.f32 %0,%1,%2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ float prep_dot4(const float* x, const float* y, bool few) {
  // Matches PyTorch CUDA Reduce.cuh (128 columns). Rows shorter than
  // the CTA's 16 output slots use 64 or 128 threads for one row.
  float a = prep_add32(0.f, prep_mul32(x[0], y[0]));
  float b = prep_add32(0.f, prep_mul32(x[32], y[32]));
  float c = prep_add32(0.f, prep_mul32(x[64], y[64]));
  float d = prep_add32(0.f, prep_mul32(x[96], y[96]));
  if (few) return prep_add32(prep_add32(a, c), prep_add32(b, d));
  return prep_add32(prep_add32(prep_add32(a, b), c), d);
}

__global__ void __launch_bounds__(256, 4)
    prep_moment_dots(const float* __restrict__ q, const float* __restrict__ mu,
                     const float* __restrict__ qcov, float2* __restrict__ out, int nq, int rows) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const size_t i = size_t(row) * 128 + lane;
  float m = prep_dot4(q + i, mu + size_t(row / nq) * 128 + lane, rows < 16);
  float v = prep_dot4(q + i, qcov + i, rows < 16);
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    m = prep_add32(m, __shfl_down_sync(0xffffffffu, m, offset));
    v = prep_add32(v, __shfl_down_sync(0xffffffffu, v, offset));
  }
  if (!lane) {
    float sd;
    const float positive = v < 0.f ? 0.f : v;
    asm("sqrt.rn.f32 %0,%1;" : "=f"(sd) : "f"(positive));
    out[row] = make_float2(m, sd);
  }
}

void moment_dots(torch::Tensor q, torch::Tensor mu, torch::Tensor qcov, torch::Tensor out) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(2) == 128 && qcov.sizes() == q.sizes());
  const auto h = q.size(0), nq = q.size(1);
  TORCH_CHECK(h > 0 && nq > 0 && h * nq <= 2147483647LL);
  TORCH_CHECK(mu.dim() == 3 && mu.size(0) == h && mu.size(1) == 1 && mu.size(2) == 128);
  TORCH_CHECK(out.dim() == 3 && out.size(0) == h && out.size(1) == nq && out.size(2) == 2);
  for (const auto& t : {q, mu, qcov, out})
    TORCH_CHECK(t.device() == q.device() && t.is_contiguous() && !(uintptr_t(t.data_ptr()) & 15));
  c10::cuda::CUDAGuard guard(q.device());
  prep_moment_dots<<<(h * nq + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<float>(), mu.data_ptr<float>(), qcov.data_ptr<float>(),
      reinterpret_cast<float2*>(out.data_ptr<float>()), int(nq), int(h * nq));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

}  // namespace

namespace {

// FP32 K mean on a private [heads, blocks, 128] contiguous tensor.
// Matches PyTorch CUDA Reduce.cuh: 4 accumulators per y lane, then block-y
// offsets 2 and 1. For a split reduction reproduce the staging order
// using one warp per original partial block, without changing the two BMMs.
__device__ __forceinline__ float prep_sub32(float a, float b) {
  float out;
  asm("sub.rn.f32 %0,%1,%2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ float prep_four_sums(float value) {
  value = prep_add32(value, __shfl_down_sync(0xffffffffu, value, 16));
  return prep_add32(value, __shfl_down_sync(0xffffffffu, value, 8));
}

// Each y lane follows one of the 16 independent accumulator chains.
// The two reduction levels must keep PyTorch's FP32 addition order.
template <int count>
__global__ void __launch_bounds__(128, 4)
    prep_center_keys(float* __restrict__ k, float* __restrict__ mu, int nb, float factor) {
  __shared__ float partial[16][8], mean[8];
  const int x = threadIdx.x, y = threadIdx.y, h = blockIdx.y;
  const int d = blockIdx.x * 8 + x;
  k += (h * nb) * 128 + d;
  float values[count], sum = 0.f;
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const int row = y + i * 16;
    values[i] = row < nb ? k[row * 128] : 0.f;
    sum = prep_add32(sum, values[i]);
  }
  partial[y][x] = sum;
  __syncthreads();
  if (y < 4) {
    float total = partial[y][x];
#pragma unroll
    for (int i = 1; i < 4; ++i) total = prep_add32(total, partial[y + 4 * i][x]);
    const float result = prep_mul32(prep_four_sums(total), factor);
    if (!y) mean[x] = mu[h * 128 + d] = result;
  }
  __syncthreads();
  const float m = mean[x];
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const int row = y + i * 16;
    if (row < nb) k[row * 128] = prep_sub32(values[i], m);
  }
}

constexpr int kResidentParts = 24;
constexpr int kMaxParts = 192;

// A warp computes a partial for eight channels. With more than one wave
// of partials, reuse the warps and reload K after the mean is available.
template <bool resident>
__global__ void __launch_bounds__(resident ? kResidentParts * 32 : 1024, 1)
    prep_center_keys_split(float* __restrict__ k, float* __restrict__ mu, int nb, float factor) {
  __shared__ float partial[resident ? kResidentParts : kMaxParts][8], mean[8];
  const int x = threadIdx.x, y = threadIdx.y, h = blockIdx.y;
  const int d = blockIdx.x * 8 + x;
  const int parts = (nb + 63) / 64, stride = parts * 4;
  k += (h * nb) * 128 + d;
  float values[16];
  for (int r = y; r < stride; r += blockDim.y) {
    float sums[4] = {};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int row = r + i * stride;
      const float v = row < nb ? k[row * 128] : 0.f;
      if constexpr (resident) values[i] = v;
      sums[i & 3] = prep_add32(sums[i & 3], v);
    }
    const float p =
        prep_four_sums(prep_add32(prep_add32(prep_add32(sums[0], sums[1]), sums[2]), sums[3]));
    if ((r & 3) == 0) partial[r / 4][x] = p;
  }
  __syncthreads();
  if (y < 4) {
    float total = 0.f;
#pragma unroll 4
    for (int i = y; i < parts; i += 4) total = prep_add32(total, partial[i][x]);
    const float result = prep_mul32(prep_four_sums(total), factor);
    if (!y) mean[x] = mu[h * 128 + d] = result;
  }
  __syncthreads();
  const float m = mean[x];
  if constexpr (resident) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int row = y + i * stride;
      if (row < nb) k[row * 128] = prep_sub32(values[i], m);
    }
  } else {
#pragma unroll 8
    for (int row = y; row < nb; row += blockDim.y) k[row * 128] = prep_sub32(k[row * 128], m);
  }
}

bool center_keys(torch::Tensor k, torch::Tensor mu) {
  TORCH_CHECK(k.is_cuda() && k.dim() == 3 && k.size(2) == 128);
  const auto h = k.size(0), nb = k.size(1);
  TORCH_CHECK(mu.dim() == 3 && mu.size(0) == h && mu.size(1) == 1 && mu.size(2) == 128);
  TORCH_CHECK(k.device() == mu.device() && k.is_contiguous() && mu.is_contiguous());
  TORCH_CHECK(!(uintptr_t(k.data_ptr()) & 15) && !(uintptr_t(mu.data_ptr()) & 15));
  TORCH_CHECK(k.data_ptr() != mu.data_ptr());
  if (!(h > 0 && h <= 64 && nb >= 64 && nb <= kMaxParts * 64)) return false;
  c10::cuda::CUDAGuard guard(k.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  if (props->major != 10 || props->minor != 3) return false;
  const float factor = float(h * 128) / float(h * 128 * nb);
  const dim3 grid(16, h);
  if (nb <= 640) {
    prep_center_keys<40><<<grid, dim3(8, 16), 0, at::cuda::getCurrentCUDAStream()>>>(
        k.data_ptr<float>(), mu.data_ptr<float>(), int(nb), factor);
  } else if (nb <= 1020) {
    // Keep the same 16 reduction lanes with a larger register tile. Reduce.cuh
    // switches to split reduction when ceil(nb / 4) reaches 256, at nb = 1021.
    prep_center_keys<64><<<grid, dim3(8, 16), 0, at::cuda::getCurrentCUDAStream()>>>(
        k.data_ptr<float>(), mu.data_ptr<float>(), int(nb), factor);
  } else {
    // Reduce.cuh chooses ceil(nb/64) partial blocks only when the
    // hardware target permits it. Fall back on smaller partitions.
    const int parts = int((nb + 63) / 64);
    const int target = props->multiProcessorCount * (props->maxThreadsPerMultiProcessor / 128);
    if ((target + h - 1) / h < parts) return false;
    if (parts <= kResidentParts) {
      prep_center_keys_split<true>
          <<<grid, dim3(8, 4 * parts), 0, at::cuda::getCurrentCUDAStream()>>>(
              k.data_ptr<float>(), mu.data_ptr<float>(), int(nb), factor);
    } else {
      prep_center_keys_split<false><<<grid, dim3(8, 128), 0, at::cuda::getCurrentCUDAStream()>>>(
          k.data_ptr<float>(), mu.data_ptr<float>(), int(nb), factor);
    }
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return true;
}

}  // namespace

#ifdef SOL2_PERM
static inline const int32_t* check_perm_ptr(const torch::Tensor& Perm, int64_t p_pin, int T, int H,
                                            torch::Device dev) {
  if (Perm.numel() == 0) return nullptr;
  TORCH_CHECK(p_pin >= 0 && p_pin < T && (p_pin % 128) == 0,
              "p_pin must be a multiple of 128 in [0, T)");
  TORCH_CHECK(Perm.is_cuda() && Perm.device() == dev && Perm.is_contiguous() &&
                  Perm.scalar_type() == torch::kInt32,
              "Perm must be contiguous CUDA int32 on the active device");
  TORCH_CHECK(Perm.dim() == 2 && Perm.size(0) == H && Perm.size(1) == (int64_t)(T - p_pin),
              "Perm must have shape [H, T - p_pin]");
  return Perm.data_ptr<int32_t>();
}
#endif

void f4_true512_prep(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor Q4_pack,
                     torch::Tensor K64_data, torch::Tensor SFK64, torch::Tensor V64T_pack,
                     torch::Tensor V64_bar, torch::Tensor KC256, torch::Tensor VC4T,
                     torch::Tensor K_mean, torch::Tensor K_var, torch::Tensor Q8_mu,
                     torch::Tensor Row_dev, torch::Tensor HDEV, int64_t pfx_tokens, bool smooth_k
#ifdef SOL2_PERM
                     ,
                     torch::Tensor Perm, int64_t p_pin
#endif
) {
  TORCH_CHECK(pfx_tokens >= 0 && pfx_tokens <= Q.size(1));
  const int shift = pfx_tokens == Q.size(1) ? 0 : int(pfx_tokens);
  c10::cuda::CUDAGuard guard(Q.device());
  auto st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.sizes() == K.sizes() && Q.size(2) > 0 &&
                  Q.size(2) <= 65535 && K.size(2) > 0 && Q.size(2) % K.size(2) == 0,
              "K and V must have matching shape and a positive head count dividing Q heads");
  for (const auto& x : {Q, K, V}) {
    TORCH_CHECK(x.device() == Q.device() && x.scalar_type() == torch::kBFloat16 &&
                    (x.stride(1) == 1280 || x.stride(1) == x.size(2) * 128) && x.stride(2) == 128 &&
                    x.stride(3) == 1 && x.size(0) == 1 && x.size(1) == Q.size(1) && x.size(1) > 0 &&
                    x.size(1) <= 2147483391LL && Q.size(2) == 8 && K.size(2) == 1 &&
                    x.size(3) == 128 && (uintptr_t(x.data_ptr()) & 15) == 0,
                "expected aligned BF16 QKV or views into packed [T,10,128]");
  }
  auto& ds = get_tv3_state(Q.device().index());
  const int T_q = (int)Q.size(1), T_k = (int)K.size(1), H = (int)Q.size(2);
  const int Hkv = (int)K.size(2);
  const auto packed_heads = K64_data.size(0);
  TORCH_CHECK(packed_heads == H || (packed_heads == 1 && H == 8 && Hkv == 1),
              "single packed KV bank requires MAGI-2 8:1 GQA");
  for (const auto& buf : {SFK64, V64T_pack, V64_bar, KC256, VC4T})
    TORCH_CHECK(buf.size(0) == packed_heads, "inconsistent packed KV head counts");
  const int kv_group = int(packed_heads) / Hkv;
#ifdef SOL2_PERM
  TORCH_CHECK(Hkv == H, "GQA does not support fused permutation");
  if (Perm.numel() > 0) TORCH_CHECK(T_q == T_k, "perm requires self-attention (T_q == T_k)");
  const int32_t* perm_p = check_perm_ptr(Perm, p_pin, T_k, H, Q.device());
#endif
  const int NQ = (T_q + 127) / 128, NB64 = (T_k + 63) / 64, NB256 = (T_k + 255) / 256;
  const int NB_A256 = (NB64 + 255) / 256, NB_A128 = (NB64 + 127) / 128;
  const float sl2_d64 = (float)((1.0 / std::sqrt(128.0)) * 1.4426950408889634 / 64.0);
  // Overlap independent prep_v64 on secondary stream st_v alongside K64 -> Q4Q8 chain.
  C10_CUDA_CHECK(cudaEventRecord(ds.ev_in, st));
  C10_CUDA_CHECK(cudaStreamWaitEvent(ds.st_v, ds.ev_in, 0));
  prep_v64_true512_kernel<<<dim3(NB256 * 4, int(packed_heads)), 256, 0, ds.st_v>>>(
      reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()),
      V64T_pack.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(V64_bar.data_ptr<at::BFloat16>()) SOL2_PERM_ARG, T_k, Hkv,
      NB64, NB256, kv_group, shift, V.stride(1) / 128);
  prep_kc_vc4t_hdev_true512_kernel<<<dim3(NB_A256, int(packed_heads)), 256, 0, ds.st_v>>>(
      reinterpret_cast<const __nv_bfloat16*>(V64_bar.data_ptr<at::BFloat16>()),
      Row_dev.data_ptr<float>(), KC256.data_ptr<uint8_t>(), VC4T.data_ptr<uint8_t>(),
      HDEV.data_ptr<float>(), T_q, NB64, NB_A256, NB_A128, NQ);
  C10_CUDA_CHECK(cudaEventRecord(ds.ev_v, ds.st_v));
  prep_k64_true512_kernel<-1><<<dim3(NB64, int(packed_heads)), 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()),
      K64_data.data_ptr<uint8_t>(), SFK64.data_ptr<uint8_t>(),
      KC256.data_ptr<uint8_t>() SOL2_PERM_ARG, T_k, Hkv, NB64, NB256, NB_A256, smooth_k, kv_group,
      false, nullptr, nullptr, 1e-6f, nullptr, nullptr, nullptr, nullptr, false, shift,
      K.stride(1) / 128);
  prep_q4_and_q8bar_true512_kernel<-1><<<dim3(16 * NQ, H), 32, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()), K_mean.data_ptr<float>(),
      K_var.data_ptr<float>(), Q4_pack.data_ptr<uint8_t>(), Q8_mu.data_ptr<float>(),
      Row_dev.data_ptr<float>() SOL2_PERM_ARG, T_q, H, NQ, sl2_d64, false, nullptr, nullptr, 1e-6f,
      nullptr, nullptr, nullptr, nullptr, false, shift, Q.stride(1) / 128);
  C10_CUDA_CHECK(cudaStreamWaitEvent(st, ds.ev_v, 0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void f4_true512_run(torch::Tensor Q4_pack, torch::Tensor K64_data, torch::Tensor SFK64,
                    torch::Tensor V64T_pack, torch::Tensor KC256, torch::Tensor VC4T,
                    torch::Tensor Q8_mu, torch::Tensor HDEV, torch::Tensor O_out,
                    torch::Tensor Exec_cnt, torch::Tensor Route_out, torch::Tensor CTR, int64_t T_q,
                    int64_t T_k, int64_t pfx_tokens, double z_tau, bool smooth_k, bool dump_route,
                    torch::Tensor Sinks, int64_t shift
#ifdef SOL2_PERM
                    ,
                    torch::Tensor Perm, int64_t p_pin
#endif
) {
  c10::cuda::CUDAGuard guard(Q4_pack.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int H = (int)Q4_pack.size(0), NQ = (int)Q4_pack.size(1);
  const auto packed_heads = K64_data.size(0);
  const bool shared_kv = H == 8 && packed_heads == 1;
  TORCH_CHECK(packed_heads == H || shared_kv, "invalid packed KV head count");
  for (const auto& buf : {SFK64, V64T_pack, KC256, VC4T})
    TORCH_CHECK(buf.size(0) == packed_heads, "inconsistent packed KV head counts");
#ifdef SOL2_PERM
  TORCH_CHECK(!shared_kv, "shared KV requires ordinary prep without fused permutation");
  if (Perm.numel() > 0) TORCH_CHECK(T_q == T_k, "perm requires self-attention (T_q == T_k)");
  const int32_t* perm_p = check_perm_ptr(Perm, p_pin, (int)T_q, H, Q4_pack.device());
#endif
  const int NB64 = (int)((T_k + 63) / 64), NB256 = (int)((T_k + 255) / 256);
  const int NB_A256 = (NB64 + 255) / 256, NB_A128 = (NB64 + 127) / 128;
  auto& d = get_tv3_state(Q4_pack.device().index());
  const int grid = std::min(d.sms, H * NQ);
  const float sl2 = (float)((1.0 / std::sqrt(128.0)) * 1.4426950408889634 / 64.0);

  TORCH_CHECK(dump_route && smooth_k && shared_kv && T_q > 0 && T_q == T_k,
              "expected the MAGI-2 compact saved-state shape");
  TORCH_CHECK(Sinks.is_contiguous() && Sinks.device() == Q4_pack.device() &&
                  (Sinks.numel() == H || Sinks.numel() == 0) && shift >= 0 && shift < T_q,
              "invalid sink or shift");
  TORCH_CHECK(O_out.is_contiguous() && O_out.device() == Q4_pack.device() && O_out.dim() == 3 &&
                  O_out.size(0) >= T_q && O_out.size(0) <= INT_MAX && O_out.size(1) == H &&
                  O_out.size(2) == 128,
              "expected padded output");
  const int sink_blks64 = (int)(pfx_tokens / 64);
  uint8_t* rp = dump_route ? Route_out.data_ptr<uint8_t>() : nullptr;
  if (dump_route)
    TORCH_CHECK(Route_out.is_contiguous() && Route_out.device() == Q4_pack.device() &&
                    ((uintptr_t)rp & 3) == 0 &&
                    Route_out.numel() == 4LL * H * (NQ * ((NB64 + 31LL) >> 5) + 2 * T_q),
                "need aligned training state [uint32 mask, FP32 basis, FP32 denominator]");
  constexpr size_t sz = sizeof(SmemTrueV3<5, 4, 256>);
  // Prefix query tiles visit every KV block. When a head has at most
  // two waves of work, run these heavy tiles for all heads early.
  const bool interleave = sink_blks64 > 0 && sink_blks64 < NB64 && NQ <= 2 * grid;
  auto kernel = interleave ? f4_sol_aas_true512_kernel<true, true, true>
                           : f4_sol_aas_true512_kernel<true, true>;
  kernel<<<grid, 512, sz, st>>>(
      Q4_pack.data_ptr<uint8_t>(), K64_data.data_ptr<uint8_t>(), SFK64.data_ptr<uint8_t>(),
      V64T_pack.data_ptr<uint8_t>(), KC256.data_ptr<uint8_t>(), VC4T.data_ptr<uint8_t>(),
      Q8_mu.data_ptr<float>(), HDEV.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(O_out.data_ptr<at::BFloat16>()),
      Exec_cnt.data_ptr<int32_t>(), rp, CTR.data_ptr<int32_t>() SOL2_PERM_ARG, (int)T_q, (int)T_k,
      H, NQ, NB64, NB256, NB_A256, NB_A128, sink_blks64, (float)z_tau, sl2, shared_kv,
      Sinks.numel() ? Sinks.data_ptr<float>() : nullptr, (int)shift, int(O_out.size(0)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Match the FP32 routing reference without changing global TF32 settings.
torch::Tensor covariance_query(torch::Tensor q, torch::Tensor k) {
  at::NoTF32Guard guard;
  auto cov = at::bmm(k.transpose(1, 2), k).div_(k.size(1));
  return at::bmm(q, cov);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("covariance_query", &covariance_query);
  m.def("center_keys", &center_keys);
  m.def("moment_dots", &moment_dots);
  m.def("decode_mean", &decode_mean);
  m.def("prep", &f4_true512_prep, "Sol-Attn2 4-bit Prep");
  m.def("run", &f4_true512_run, "Sol-Attn2 4-bit Single-Core Forward");
}
