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
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <cuda/ptx>

namespace flashinfer::deco_bsa {
namespace ptx = cuda::ptx;
using bf16 = __nv_bfloat16;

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
  uint64_t qk_ready[2], pv_ready[2], p_ready[2], score_empty, ready[4], free_slot[4];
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
  int row = (threadIdx.x % 128) / 8;
  int col = threadIdx.x % 8;
  if (col * 16 < Bytes) {
#pragma unroll
    for (int r = row; r < 128; r += 16)
      copy16(&dst[r][16 * (col ^ (r % 8))], src + size_t(r) * heads * 128 + col * 16);
  }
}

__device__ inline void stage_qk(Tile& dst, const uint8_t* src, const uint8_t* sf, int heads) {
  stage_rows<96>(dst.data, src, heads);
  int t = threadIdx.x % 128;
  if (t < 96) copy16(&dst.sf[t / 32][(t % 32) * 16], sf + t * 16);
}

// One 512-column TMEM allocation. The score tile can be reused as soon
// as softmax has read it. P and PV alternate so that the previous PV can
// drain while the tensor cores execute the next one.
//   [0,128) scores, [128,160) P0, [160,184) Q/K scale factors,
//   [192,336) PV0 and sums, [336,480) PV1 and sums, [480,512) P1.
constexpr int kP = 128, kQS = 160, kKS = 172, kPV = 192;
constexpr int kPStride = 352, kPVStride = 144;

__device__ inline void issue_qk(unsigned base, const Tile& q, const Tile& k, int step) {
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
        "}" ::"r"(base),
        "l"(descriptor(q.data) + i * 2), "l"(descriptor(k.data) + i * 2), "r"(desc), "r"(qs),
        "r"(ks), "r"(i)
        : "memory");
  }
}

template <bool SkipMass>
__device__ inline void issue_pv(unsigned base, const Stage& s, unsigned mask, const void* ones,
                                int step) {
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
          "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0],[%1],%2,%3,p; }" ::"r"(
              base + kPV + kPVStride * (step & 1)),
          "r"(base + kP + kPStride * (step & 1) + i * 8), "l"(vd + i * 256), "r"(desc),
          "r"(accumulate)
          : "memory");
      accumulate = 1;
    }
  }
}

__device__ inline void wait_stage(uint64_t* barrier, unsigned phase) {
  while (!ptx::mbarrier_try_wait_parity(barrier, phase)) {
  }
  ptx::tcgen05_fence_after_thread_sync();
}

__device__ inline void release_warp(uint64_t* bar) {
  ptx::tcgen05_fence_before_thread_sync();
  __syncwarp();
  if (threadIdx.x % 32 == 0)
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(addr(bar)) : "memory");
}

// Match dense DeCo I-ExpCast. In units of 2^-149, the low 16 bits
// interpolate exp2 in the half encoding. Negative patterns clamp to zero.
__device__ inline unsigned exp_pair(unsigned a, unsigned b, float scale, float bias) {
  unsigned p;
  asm("{ .reg .b64 x,s,t,z; .reg .b32 lo,hi;"
      "mov.b64 x, {%1,%2}; mov.b64 s, {%3,%3}; mov.b64 t, {%4,%4};"
      "fma.rn.f32x2 z,x,s,t; mov.b64 {lo,hi},z;"
      "cvt.pack.sat.u16.s32 %0,hi,lo; }"
      : "=r"(p)
      : "r"(a), "r"(b), "f"(scale), "f"(bias));
  return p;
}

// Each lane in the first warp group owns a complete query row.
template <bool SkipMass>
__device__ inline void softmax(unsigned source, Stage& stage, float scale, float& anchor,
                               float& mass, uint64_t* empty, int step) {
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
  release_warp(empty);
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) peaks[i] = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < 8; ++i) ptx::tcgen05_ld_32x32b(scores[i], source + i * 16);
  ptx::tcgen05_wait_ld();
  release_warp(empty);
#pragma unroll
  for (int i = 0; i < 128; ++i)
    peaks[i % 8] = fmaxf(peaks[i % 8], __uint_as_float(scores[i / 16][i % 16]));
#endif
  float peak = peaks[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) peak = fmaxf(peak, peaks[i]);
  float next = peak * scale > anchor + 4.f ? peak * scale : anchor;
  float scale_sub, bias;
  asm("mul.rn.f32 %0,%1,%2;" : "=f"(scale_sub) : "f"(scale), "f"(0x1p-139f));
  asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(bias) : "f"(-next), "f"(0x1p-139f), "f"(19.f * 0x1p-139f));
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
      unsigned lo = exp_pair(x[0], x[1], scale_sub, bias);
      unsigned hi = exp_pair(x[2], x[3], scale_sub, bias);
      __nv_fp8x4_e4m3 fp8;
      asm("{ .reg .b16 l,h; cvt.rn.satfinite.e4m3x2.f16x2 l,%1;"
          "cvt.rn.satfinite.e4m3x2.f16x2 h,%2; mov.b32 %0, {l,h}; }"
          : "=r"(fp8.__x)
          : "r"(lo), "r"(hi));
      packed[j] = fp8.__x;
      if constexpr (SkipMass) {
        float4 rounded = static_cast<float4>(fp8);
        sum += (rounded.x + rounded.y) + (rounded.z + rounded.w);
      }
    }
    ptx::tcgen05_st_32x32b(source + kP + kPStride * (step & 1) + fragment * 8, packed);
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

__device__ inline float2 muladd(float2 x, float y, float2 z) {
  float2 dst;
  asm("{ .reg .b64 a,b,c,d; mov.b64 a,{%2,%3};mov.b64 b,{%4,%4};mov.b64 c,{%5,%6};"
      "fma.rn.f32x2 d,a,b,c; mov.b64 {%0,%1},d;}"
      : "=f"(dst.x), "=f"(dst.y)
      : "f"(x.x), "f"(x.y), "f"(y), "f"(z.x), "f"(z.y));
  return dst;
}

__device__ inline void tma_tile(void* dst, const CUtensorMap* map, int head, int row,
                                uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
      " [%0], [%1, {0, %2, %3}], [%4];" ::"r"(addr(dst)),
      "l"(map), "r"(head), "r"(row), "r"(addr(bar))
      : "memory");
}

__device__ inline void tma_linear(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
      " [%0], [%1], %2, [%3];" ::"r"(addr(dst)),
      "l"(src), "r"(bytes), "r"(addr(bar))
      : "memory");
}

struct Params {
  const uint8_t *q, *qs, *ks;
  const bf16* mean;
  const float *score_scale, *v_scale;
  const int* ids;
  bf16* out;
  float* lse;
  int blocks, heads, keep;
  CUtensorMap k_map, v_map;
};

template <bool SkipMass, bool SkipMean>
__global__ __launch_bounds__(384) void sparse_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t storage[];
  Shared& sm = *reinterpret_cast<Shared*>(storage);
  const unsigned t = threadIdx.x, r = t % 128;
  const int qb = blockIdx.x;
  const size_t bh = blockIdx.y;
  const size_t tile = bh * p.blocks;
  const size_t start = (bh / p.heads * p.blocks * 128 * p.heads + bh % p.heads) * 128;
  const size_t stride = size_t(p.heads) * 128 * 128;
  const int* ids = p.ids + (tile + qb) * p.keep;
  // Softmax and output each need a full row of registers. The two
  // producer warps (TMA and MMA) share the last, smaller register budget.
  if (t >= 256) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");
  }
  if (t < 32) {
    ptx::tcgen05_alloc(ptx::cta_group_1, &sm.base, 512);
    ptx::tcgen05_relinquish_alloc_permit(ptx::cta_group_1);
  }
  if (t == 0) {
    ptx::mbarrier_init(&sm.qk_ready[0], 1);
    ptx::mbarrier_init(&sm.qk_ready[1], 1);
    ptx::mbarrier_init(&sm.pv_ready[0], 1);
    ptx::mbarrier_init(&sm.pv_ready[1], 1);
    ptx::mbarrier_init(&sm.p_ready[0], 4);
    ptx::mbarrier_init(&sm.p_ready[1], 4);
    ptx::mbarrier_init(&sm.score_empty, 4);
    for (int j = 0; j < 4; j++) {
      ptx::mbarrier_init(&sm.ready[j], 1);
      ptx::mbarrier_init(&sm.free_slot[j], 4);
    }
  }
  if (t < 128) stage_qk(sm.q, p.q + start + qb * stride, p.qs + (tile + qb) * 1536, p.heads);
  bool bad = false;
  for (int j = t; j < p.keep; j += 384) {
    int id = ids[j];
    bad |= id < 0 || id >= p.blocks || (j && id <= ids[j - 1]);
  }
  if (!SkipMass && t < 128) {
    *reinterpret_cast<uint4*>(&sm.ones[r][(r % 8) * 16]) =
        make_uint4(0x38383838, 0x38383838, 0x38383838, 0x38383838);
  }
  asm volatile("cp.async.wait_all; fence.proxy.async.shared::cta;" ::: "memory");
  bool valid = !__syncthreads_or(bad);
  const unsigned base = sm.base;
  const unsigned row = base + ((r / 32) << 21);
  // The MMA warp consumes TMA stages and the double-buffered P tiles.
  if (t == 288) {
    wait_stage(&sm.ready[0], 0);
    issue_qk(base, sm.q, sm.stages[0].k, 0);
    ptx::tcgen05_commit(ptx::cta_group_1, &sm.qk_ready[0]);
    for (int i = 0; i < p.keep; ++i) {
      // QK(i+1) overlaps the register-only part of softmax(i).
      if (i + 1 < p.keep) {
        wait_stage(&sm.ready[(i + 1) % 4], ((i + 1) / 4) & 1);
        wait_stage(&sm.score_empty, i & 1);
        issue_qk(base, sm.q, sm.stages[(i + 1) % 4].k, i + 1);
        ptx::tcgen05_commit(ptx::cta_group_1, &sm.qk_ready[(i + 1) & 1]);
      }
      wait_stage(&sm.p_ready[i & 1], (i / 2) & 1);
      // The output warp group releases a PV slot every two iterations
      // and the corresponding K/V stage every four.
      if (i >= 2) wait_stage(&sm.free_slot[(i - 2) % 4], ((i - 2) / 4) & 1);
      Stage& s = sm.stages[i % 4];
      issue_pv<SkipMass>(base, s, SkipMass ? s.mask : 15u, sm.ones, i);
      ptx::tcgen05_commit(ptx::cta_group_1, &sm.pv_ready[i & 1]);
    }
  }
  // A four-stage TMA ring separates indexed K/V loads from the two consumers.
  // Give each warp group its own loop so that the live output accumulator
  // does not compete with a complete softmax row for registers.
  if (t >= 256) {
    if (t == 256) {
      for (int j = 0; j < p.keep; ++j) {
        int id = ids[j];
        if (id < 0 || id >= p.blocks) id = 0;
        int slot = j % 4;
        if (j >= 4) wait_stage(&sm.free_slot[slot], ((j / 4) - 1) & 1);
        Stage& s = sm.stages[slot];
        uint64_t* bar = &sm.ready[slot];
        if (SkipMass) s.mask = 0;
        unsigned bytes = 2 * 128 * 128 + 1536 + (SkipMean ? 0 : 256);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr(bar)),
                     "r"(bytes)
                     : "memory");
        int head = bh % p.heads;
        int token = (bh / p.heads * p.blocks + id) * 128;
        tma_tile(s.k.data, &p.k_map, head, token, bar);
        tma_tile(s.v, &p.v_map, head, token, bar);
        tma_linear(s.k.sf, p.ks + (tile + id) * 1536, 1536, bar);
        if (!SkipMean) tma_linear(s.mean, p.mean + (tile + id) * 128, 256, bar);
      }
    }
  } else if (t < 128) {
    float anchor = -CUDART_INF_F, mass = 0;
    for (int i = 0; i < p.keep; ++i) {
      Stage& s = sm.stages[i % 4];
      wait_stage(&sm.qk_ready[i & 1], (i >> 1) & 1);
      softmax<SkipMass>(row, s, *p.score_scale, anchor, mass, &sm.score_empty, i);
      release_warp(&sm.p_ready[i & 1]);
    }
    sm.anchor[r] = anchor;
  } else {
    float2 acc[64] = {};
    float mass = 0;
    for (int i = 0; i < p.keep; ++i) {
      Stage& s = sm.stages[i % 4];
      wait_stage(&sm.pv_ready[i & 1], (i / 2) & 1);
      unsigned mask = SkipMass ? s.mask : 15u;
      float alpha = s.alpha[r], weight;
      if constexpr (SkipMass) {
        weight = s.weight[r];
      } else {
        unsigned sum[1];
        ptx::tcgen05_ld_32x32b(sum, row + kPV + kPVStride * (i & 1) + 128);
        ptx::tcgen05_wait_ld();
        weight = __uint_as_float(sum[0]);
      }
      mass = fmaf(mass, alpha, weight);
#pragma unroll
      for (int j = 0; j < 128; j += 32) {
        unsigned pv[32] = {};
        if (mask) {
          ptx::tcgen05_ld_32x32b(pv, row + kPV + kPVStride * (i & 1) + j);
          ptx::tcgen05_wait_ld();
        }
#pragma unroll
        for (int c = 0; c < 32; c += 2) {
          float2 value = make_float2(__uint_as_float(pv[c]), __uint_as_float(pv[c + 1]));
          if constexpr (!SkipMean) {
            // BF16 occupies the high bits of FP32. Expand a packed
            // pair with shifts, avoiding a conversion per channel.
            unsigned pair = *reinterpret_cast<const unsigned*>(s.mean + j + c);
            float2 mean =
                make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000));
            value = muladd(mean, weight, value);
          }
          acc[(j + c) / 2] = muladd(acc[(j + c) / 2], alpha, value);
        }
      }
      release_warp(&sm.free_slot[i % 4]);
    }
    sm.norm[r] = mass;
    bf16* out = p.out + start + qb * stride + size_t(r) * p.heads * 128;
    float scale = valid ? *p.v_scale / mass : CUDART_NAN_F;
#pragma unroll
    for (int j = 0; j < 128; j += 8) {
      alignas(16) bf16 packed[8];
#pragma unroll
      for (int c = 0; c < 8; c += 2) {
        float2 v = acc[(j + c) / 2];
        packed[c] = bf16(v.x * scale);
        packed[c + 1] = bf16(v.y * scale);
      }
      *reinterpret_cast<uint4*>(out + j) = *reinterpret_cast<const uint4*>(packed);
    }
  }

  ptx::tcgen05_fence_before_thread_sync();
  __syncthreads();
  if (t < 32) ptx::tcgen05_dealloc(ptx::cta_group_1, base, 512);
  if (t < 128)
    p.lse[(tile + qb) * 128 + r] =
        valid ? (sm.anchor[r] - 4.f + __log2f(sm.norm[r])) * 0.6931471805599453f : CUDART_NAN_F;
}
}  // namespace flashinfer::deco_bsa
