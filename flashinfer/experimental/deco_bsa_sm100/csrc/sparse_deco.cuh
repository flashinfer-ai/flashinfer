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
#include <cuda_fp8.h>
#include <math_constants.h>

#include <cuda/ptx>

namespace flashinfer::deco_bsa {
namespace ptx = cuda::ptx;
using bf16 = __nv_bfloat16;

// Each input row consists of 16 aligned vectors. The two passes use a
// single power-of-two scale over the entire uncentered V tensor.
struct alignas(16) Vector {
  bf16 x[8];
};

template <bool Scan>
__global__ void raw_v_kernel(const Vector* v, uint2* codes, float* scale) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const Vector data = v[i];
  if constexpr (Scan) {
    unsigned peak = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) peak = max(peak, __bfloat16_as_ushort(data.x[j]) & 0x7fffu);
    peak = __reduce_max_sync(0xffffffff, peak);
    if (threadIdx.x % 32 == 0) {
      float ratio = fmaxf(0x1p-100f, __uint_as_float(peak << 16) / 448.f);
      unsigned bits = (__float_as_uint(ratio) + 0x7fffffu) & 0xff800000u;
      atomicMax(reinterpret_cast<unsigned*>(scale), bits);
    }
  } else {
    float inv = 1.f / (*scale);
    unsigned words[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      auto* x = data.x + j * 4;
      float4 y =
          make_float4(float(x[0]) * inv, float(x[1]) * inv, float(x[2]) * inv, float(x[3]) * inv);
      words[j] = __nv_fp8x4_e4m3(y).__x;
    }
    codes[i] = make_uint2(words[0], words[1]);
  }
}

struct alignas(1024) Tile {
  uint8_t data[128][128];
  uint8_t sf[3][512];
};

struct Stage {
  Tile k;
  alignas(1024) uint8_t v[128][128];
  bf16 mean[128];
  float alpha[128], weight[128];
  unsigned mask;
};

struct Shared {
  Tile q;
  Stage stages[4];
  alignas(1024) uint8_t ones[128][128];
  float anchor[128], norm[128];
  uint64_t qk_ready[2], pv_ready;
  unsigned base;
};

__device__ inline unsigned addr(const void* ptr) { return __cvta_generic_to_shared(ptr); }

__device__ inline uint64_t descriptor(const void* ptr, bool swizzle = true) {
  // tcgen05 descriptor, in 16-byte units. The scale atoms are plain 32x16B.
  return (addr(ptr) >> 4) | (1ull << 46) | (swizzle ? (2ull << 61) | (64ull << 32) : (8ull << 32));
}

__device__ inline void copy16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(addr(dst)), "l"(src) : "memory");
}

template <int Bytes>
__device__ inline void stage_rows(uint8_t dst[][128], const uint8_t* src, int heads) {
  // Rank-32 Q/K use 96 bytes of a 128-byte row. V uses the entire row.
  int row = threadIdx.x / 8;
  int col = threadIdx.x % 8;
  if (col * 16 < Bytes) {
#pragma unroll
    for (int r = row; r < 128; r += 32)
      copy16(&dst[r][16 * (col ^ (r % 8))], src + size_t(r) * heads * 128 + col * 16);
  }
}

__device__ inline void stage_qk(Tile& dst, const uint8_t* src, const uint8_t* sf, int heads) {
  stage_rows<96>(dst.data, src, heads);
  int t = threadIdx.x;
  if (t < 96) copy16(&dst.sf[t / 32][(t % 32) * 16], sf + t * 16);
}

// TMEM columns [0,128) scores, [128,160) P, [160,184) Q/K scales,
// [192,336) PV and sums, [352,480) second score tile. Every CTA owns all four quadrants of one
// 512-column allocation.
constexpr int kP = 128, kQS = 160, kKS = 172, kPV = 192, kScoreStride = 352;

__device__ inline void issue_qk(unsigned base, const Tile& q, const Tile& k, int step) {
  unsigned dst = base + kScoreStride * (step & 1);
  constexpr unsigned desc = (8u << 24) | (16u << 17) | (1u << 7) | (1u << 10);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    unsigned qs = base + kQS + i * 4, ks = base + kKS + i * 4;
    if (step == 0) ptx::tcgen05_cp_32x128b_warpx4(ptx::cta_group_1, qs, descriptor(q.sf[i], false));
    ptx::tcgen05_cp_32x128b_warpx4(ptx::cta_group_1, ks, descriptor(k.sf[i], false));
    // Three K=64 products cover 128 rotated channels and 2 x rank residuals.
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,%6,0; "
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],%1,%2,%3,[%4],[%5],p; "
        "}" ::"r"(dst),
        "l"(descriptor(q.data) + i * 2), "l"(descriptor(k.data) + i * 2), "r"(desc), "r"(qs),
        "r"(ks), "r"(i)
        : "memory");
  }
}

template <bool SkipMass>
__device__ inline void issue_pv(unsigned base, const Stage& s, unsigned mask, const void* ones) {
  constexpr unsigned desc = (8u << 24) | ((SkipMass ? 16u : 18u) << 17) | (1u << 16) | (1u << 4);
  uint64_t vd = descriptor(s.v);
  // The extra PV columns sum the rounded probabilities on Tensor Cores.
  if (!SkipMass) vd |= uint64_t((addr(ones) - addr(s.v)) >> 4) << 16;
  unsigned accumulate = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (mask & (1u << i)) {
      asm volatile(
          "{ .reg .pred p; setp.ne.b32 p,%4,0; "
          "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0],[%1],%2,%3,p; }" ::"r"(base + kPV),
          "r"(base + kP + i * 8), "l"(vd + i * 256), "r"(desc), "r"(accumulate)
          : "memory");
      accumulate = 1;
    }
  }
}

__device__ inline void wait_mma(uint64_t* barrier, unsigned phase) {
  while (!ptx::mbarrier_try_wait_parity(barrier, phase)) {
  }
  ptx::tcgen05_fence_after_thread_sync();
}

// Each lane in the first warp group owns a complete query row.
template <bool SkipMass>
__device__ inline void softmax(unsigned row, unsigned source, Stage& stage, float scale,
                               float& anchor, float& mass) {
  unsigned scores[8][16];
  float peaks[8];
#if __CUDA_ARCH__ == 1030
  // SM103 returns a per-lane maximum alongside each TMEM load.
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    auto& v = scores[i];
    asm volatile(
        "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]),
          "=r"(v[7]), "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]),
          "=r"(v[14]), "=r"(v[15]), "=f"(peaks[i])
        : "r"(source + 16 * i)
        : "memory");
  }
  ptx::tcgen05_wait_ld();
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) peaks[i] = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < 8; ++i) ptx::tcgen05_ld_32x32b(scores[i], source + i * 16);
  ptx::tcgen05_wait_ld();
#pragma unroll
  for (int i = 0; i < 128; ++i)
    peaks[i % 8] = fmaxf(peaks[i % 8], __uint_as_float(scores[i / 16][i % 16]));
#endif
  float peak = peaks[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) peak = fmaxf(peak, peaks[i]);
  float next = fmaxf(anchor, peak * scale);
  float alpha = exp2f(anchor - next);
  float old_mass = mass * alpha;
  float weight = 0;
  unsigned vote = 0;
#pragma unroll
  for (int fragment = 0; fragment < 4; ++fragment) {
    unsigned packed[8];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const unsigned* x = &scores[fragment * 2 + j / 4][(j % 4) * 4];
      // Use eight extra binades in E4M3. The common shift cancels in O.
      float4 p = make_float4(exp2f(fmaf(__uint_as_float(x[0]), scale, (8.f - next))),
                             exp2f(fmaf(__uint_as_float(x[1]), scale, (8.f - next))),
                             exp2f(fmaf(__uint_as_float(x[2]), scale, (8.f - next))),
                             exp2f(fmaf(__uint_as_float(x[3]), scale, (8.f - next))));
      __nv_fp8x4_e4m3 fp8(p);
      packed[j] = fp8.__x;
      if constexpr (SkipMass) {
        float4 rounded = static_cast<float4>(fp8);
        sum += (rounded.x + rounded.y) + (rounded.z + rounded.w);
      }
    }
    ptx::tcgen05_st_32x32b(row + kP + fragment * 8, packed);
    if constexpr (SkipMass) {
      // All 128 rows share each K=32 PV instruction. Keep the fragment
      // if any row needs it, but always include its mass in the correction.
      weight += sum;
      if (sum > 0.0008f * old_mass) vote |= 1u << fragment;
    }
  }
  if constexpr (SkipMass) {
    vote = __reduce_or_sync(0xffffffff, vote);
    if (threadIdx.x % 32 == 0) atomicOr(&stage.mask, vote);
    stage.weight[threadIdx.x] = weight;
    mass = old_mass + weight;
  }
  stage.alpha[threadIdx.x] = alpha;
  anchor = next;
  ptx::tcgen05_wait_st();
}

struct Params {
  const uint8_t *q, *k, *qs, *ks, *v;
  const bf16* mean;
  const float *score_scale, *v_scale;
  const int* ids;
  bf16* out;
  float* lse;
  int blocks, heads, keep;
};

template <bool SkipMass, bool SkipMean>
__global__ __launch_bounds__(256) void sparse_kernel(Params p) {
  extern __shared__ __align__(1024) uint8_t storage[];
  Shared& sm = *reinterpret_cast<Shared*>(storage);
  const unsigned t = threadIdx.x, r = t % 128;
  const int qb = blockIdx.x;
  const size_t bh = blockIdx.y;
  const size_t tile = bh * p.blocks;
  const size_t start = (bh / p.heads * p.blocks * 128 * p.heads + bh % p.heads) * 128;
  const size_t stride = size_t(p.heads) * 128 * 128;
  const int* ids = p.ids + (tile + qb) * p.keep;
  if (t < 32) {
    ptx::tcgen05_alloc(ptx::cta_group_1, &sm.base, 512);
    ptx::tcgen05_relinquish_alloc_permit(ptx::cta_group_1);
  }
  if (t == 0) {
    ptx::mbarrier_init(&sm.qk_ready[0], 1);
    ptx::mbarrier_init(&sm.qk_ready[1], 1);
    ptx::mbarrier_init(&sm.pv_ready, 1);
  }
  stage_qk(sm.q, p.q + start + qb * stride, p.qs + (tile + qb) * 1536, p.heads);
  bool valid = true;
  int previous = -1;
  auto prefetch = [&](int i) {
    int id = ids[i];
    valid &= id > previous && id < p.blocks;
    previous = id;
    if (id < 0 || id >= p.blocks) id = 0;
    Stage& s = sm.stages[i % 4];
    stage_qk(s.k, p.k + start + id * stride, p.ks + (tile + id) * 1536, p.heads);
    stage_rows<128>(s.v, p.v + start + id * stride, p.heads);
    if (!SkipMean && t < 16) copy16(s.mean + t * 8, p.mean + (tile + id) * 128 + t * 8);
    if (SkipMass && t == 0) s.mask = 0;
  };
  auto wait_copies = []() {
    asm volatile("cp.async.wait_all; fence.proxy.async.shared::cta;" ::: "memory");
    ptx::tcgen05_fence_before_thread_sync();
    // The two warp groups reach this barrier at different PCs.
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    ptx::tcgen05_fence_after_thread_sync();
  };
  if (!SkipMass && t < 128) {
    *reinterpret_cast<uint4*>(&sm.ones[r][(r % 8) * 16]) =
        make_uint4(0x38383838, 0x38383838, 0x38383838, 0x38383838);
  }
  prefetch(0);
  if (p.keep > 1) prefetch(1);
  wait_copies();
  const unsigned base = sm.base;
  const unsigned row = base + ((r / 32) << 21);
  if (t == 0) {
    issue_qk(base, sm.q, sm.stages[0].k, 0);
    ptx::tcgen05_commit(ptx::cta_group_1, &sm.qk_ready[0]);
    if (p.keep > 1) {
      issue_qk(base, sm.q, sm.stages[1].k, 1);
      ptx::tcgen05_commit(ptx::cta_group_1, &sm.qk_ready[1]);
    }
  }
  // Four K/V slots cover PV(i-1), softmax(i), QK(i+1) and prefetch(i+2).
  // Give each warp group its own loop so that the live output accumulator
  // does not compete with a complete softmax row for registers.
  if (t < 128) {
    float anchor = -CUDART_INF_F, mass = 0;
    for (int i = 0; i < p.keep; ++i) {
      Stage& s = sm.stages[i % 4];
      if (i + 2 < p.keep) prefetch(i + 2);
      wait_mma(&sm.qk_ready[i & 1], (i >> 1) & 1);
      softmax<SkipMass>(row, row + kScoreStride * (i & 1), s, *p.score_scale, anchor, mass);
      wait_copies();
      unsigned mask = SkipMass ? s.mask : 15u;
      if (t == 0) {
        issue_pv<SkipMass>(base, s, mask, sm.ones);
        ptx::tcgen05_commit(ptx::cta_group_1, &sm.pv_ready);
        if (i + 2 < p.keep) {
          issue_qk(base, sm.q, sm.stages[(i + 2) % 4].k, i + 2);
          ptx::tcgen05_commit(ptx::cta_group_1, &sm.qk_ready[i & 1]);
        }
      }
    }
    sm.anchor[r] = anchor;
  } else {
    float acc[128] = {};
    float mass = 0;
    for (int i = 0; i < p.keep; ++i) {
      Stage& s = sm.stages[i % 4];
      if (i + 2 < p.keep) prefetch(i + 2);
      wait_copies();
      unsigned mask = SkipMass ? s.mask : 15u;
      wait_mma(&sm.pv_ready, i & 1);
      float alpha = s.alpha[r], weight;
      if constexpr (SkipMass) {
        weight = s.weight[r];
      } else {
        unsigned sum[1];
        ptx::tcgen05_ld_32x32b(sum, row + kPV + 128);
        ptx::tcgen05_wait_ld();
        weight = __uint_as_float(sum[0]);
      }
      mass = fmaf(mass, alpha, weight);
#pragma unroll
      for (int j = 0; j < 128; j += 32) {
        unsigned pv[32] = {};
        if (mask) {
          ptx::tcgen05_ld_32x32b(pv, row + kPV + j);
          ptx::tcgen05_wait_ld();
        }
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          float v = __uint_as_float(pv[c]);
          if (!SkipMean) v = fmaf(weight, float(s.mean[j + c]), v);
          acc[j + c] = fmaf(acc[j + c], alpha, v);
        }
      }
    }
    sm.norm[r] = mass;
    bf16* out = p.out + start + qb * stride + size_t(r) * p.heads * 128;
    float scale = valid ? *p.v_scale / mass : CUDART_NAN_F;
#pragma unroll
    for (int j = 0; j < 128; j += 8) {
      alignas(16) bf16 packed[8];
#pragma unroll
      for (int c = 0; c < 8; c++) packed[c] = bf16(acc[j + c] * scale);
      *reinterpret_cast<uint4*>(out + j) = *reinterpret_cast<const uint4*>(packed);
    }
  }

  ptx::tcgen05_fence_before_thread_sync();
  __syncthreads();
  if (t < 32) ptx::tcgen05_dealloc(ptx::cta_group_1, base, 512);
  if (t < 128)
    p.lse[(tile + qb) * 128 + r] =
        valid ? (sm.anchor[r] - 8.f + __log2f(sm.norm[r])) * 0.6931471805599453f : CUDART_NAN_F;
}
}  // namespace flashinfer::deco_bsa
