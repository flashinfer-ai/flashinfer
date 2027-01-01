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

// Separate loaders let a completed QK release K before PV. The paired
// path on SM100 holds both operands until the corresponding PV completes.
// Only SM103 uses different depths for the two rings.
#ifdef FLASHINFER_DECO_SM103
constexpr bool kSm103 = true;
#else
constexpr bool kSm103 = false;
#endif
constexpr int kStages = kSm103 ? 6 : 5;
constexpr int kKeyStages = kSm103 ? 4 : 5;
template <bool Paired>
constexpr int kThreads = Paired ? 352 : 384;
constexpr int kCachedIds = kSm103 ? 1024 : 512;
// Use all 16 sum columns on SM100 to amortize mean correction.
// SM103 is faster with two smaller corrections.
constexpr int kMeanTiles = kSm103 ? 8 : 16;
constexpr int kMeanMmas = kMeanTiles == 16 ? 3 : 2;

struct Stage {
  alignas(1024) uint8_t v[128][128];
};

// Separate K and V arrays let the two loader warps run ahead independently.
// The paired and optional SM100 paths retain the interleaved stage layout.
template <bool Separate>
struct TileRings {
  Tile q;
  Tile keys[kKeyStages];
  uint64_t key_free[kKeyStages], key_ready[kKeyStages];
  Stage stages[kStages];
  __device__ Tile& key(int slot) { return keys[slot]; }
};

template <>
struct TileRings<false> {
  Tile q;
  uint64_t key_free[kKeyStages], key_ready[kKeyStages];
  struct {
    Tile k;
    alignas(1024) uint8_t v[128][128];
  } stages[kStages];
  __device__ Tile& key(int slot) { return stages[slot].k; }
};

// Only the two-loader SM100 path without approximations uses per-lane
// notifications for drained scores. The producer waits for every reader of the TMEM slot.
template <bool SkipMass, bool SkipMean, bool Paired>
constexpr bool kPerLane = !kSm103 && !Paired && !SkipMass && !SkipMean;

template <bool PerLane>
struct Shared : TileRings<kSm103 || PerLane> {
  // With mass voting the warps write weights directly. Otherwise the PV
  // uses one-hot columns to sum the rounded probabilities.
#ifdef FLASHINFER_DECO_SM103
  alignas(1024) uint32_t ones[4 * kMeanTiles][32];
#else
  union alignas(1024) {
    uint32_t ones[4 * kMeanTiles][32];
    float weights[kMeanTiles][128];
  };
#endif
  alignas(1024) bf16 vmean[2][kMeanTiles][128];
  alignas(1024) bf16 bmean[3][16][64];
  alignas(1024) bf16 amean[kMeanMmas][128][16];

#ifdef FLASHINFER_DECO_SM103
  float weights[kMeanTiles][128];
#endif
  unsigned mask[kStages];
  uint64_t p_free[2], drained[2], qk_ready[2], anchor_ready[8], pv_ready[1], p_ready[2],
      ready[kStages], free_slot[kStages];
  unsigned base;
  int idx[kCachedIds];
  // Mass voting and some SM103 layouts use per-warp barriers.
  // The tagged path carries the step in-band with the anchor.
  union {
    float anchor[2][128];
    unsigned long long tagged_anchor[128];
  };
  float mass[128];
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

// Two score tiles [0,256), two P tiles [256,320), stationary Q
// [320,344), Q/K scale factors [344,368) and one PV accumulator
// with per-tile sums [368,512). One Q copy covers the whole list.
constexpr int kP = 256, kQT = 320, kQS = 344, kKS = 356, kPV = 368;
constexpr int kPStride = 32;

__device__ __forceinline__ void copy_scales(unsigned dest, const Tile& t) {
#pragma unroll
  for (int u = 0; u < 3; ++u)
    ptx::tcgen05_cp_32x128b_warpx4(ptx::cta_group_1, dest + u * 4, descriptor(t.sf[u], false));
}
__device__ inline void issue_qk(unsigned base, const Tile& k, int step) {
#if __CUDA_ARCH__ == 1030
  // Two K=96 instructions cover the 192 packed channels. Each advances
  // by 48 data bytes and six UE4M3 scales. The second starts halfway
  // through a four-scale atom for both operands.
#pragma unroll
  for (int i = 0; i < 2; i++) {
    unsigned desc = (8u << 24) | (16u << 17) | (1u << 7) | (1u << 10) | (1u << 31) |
                    (i ? (1u << 30) | (1u << 5) : 0);
    uint64_t bd = descriptor(k.data);
    bd |= ((bd & 0x3fffull) << 16);
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,%6,0; "
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],[%1],%2,%3,[%4],[%5],p; "
        "}" ::"r"(base + (step & 1) * 128),
        "r"(base + kQT + i * 12), "l"(bd + i * 3), "r"(desc), "r"(base + kQS + 4 * i),
        "r"(base + kKS + 4 * i), "r"(i)
        : "memory");
  }
#else
  constexpr unsigned desc = (8u << 24) | (16u << 17) | (1u << 7) | (1u << 10);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    unsigned qs = base + kQS + i * 4, ks = base + kKS + i * 4;

    // Three K=64 products cover 128 rotated channels and 2 x rank residuals.
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,%6,0; "
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],[%1],%2,%3,[%4],[%5],p; "
        "}" ::"r"(base + (step & 1) * 128),
        "r"(base + kQT + i * 8), "l"(descriptor(k.data) + i * 2), "r"(desc), "r"(qs), "r"(ks),
        "r"(i)
        : "memory");
  }
#endif
}

// The wide PV appends a per-tile sum of the rounded probabilities to
// the output. Shift the one-hot columns by the position in the batch.
template <bool SkipMass, class ValueStage>
__device__ inline void issue_pv(unsigned base, const ValueStage& s, const void* ones, int wg,
                                int step, unsigned mask) {
  constexpr unsigned desc = (8u << 24) | ((SkipMass ? 16u : 18u) << 17) | (1u << 16) | (1u << 4);
  uint64_t vd = descriptor(s.v);
  if constexpr (!SkipMass) {
    // Within each group of eight, address a different 16-byte chunk.
    // The second group uses another 4 KiB block of one-hot columns.
    unsigned group = (unsigned(step) % kMeanTiles) / 8;
    vd |= uint64_t(((addr(ones) - addr(s.v)) >> 4) + (step & 7) + group * 256) << 16;
  }
  unsigned accumulate = step != 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    if (!(mask & (1u << i))) continue;
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,%4,0; "
        "tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::discard [%0],[%1],%2,%3,p; }" ::"r"(
            base + kPV),
        "r"(base + kP + kPStride * wg + i * 8),
        "l"(vd + i * (SkipMass ? 256ull : (256ull - (256ull << 16)))), "r"(desc), "r"(accumulate)
        : "memory");
    accumulate = 1;
  }
}

__device__ inline float2 muladd(float2 x, float y, float2 z) {
  float2 dst;
  asm("{ .reg .b64 a,b,c,d; mov.b64 a,{%2,%3};mov.b64 b,{%4,%4};mov.b64 c,{%5,%6};"
      "fma.rn.f32x2 d,a,b,c; mov.b64 {%0,%1},d;}"
      : "=f"(dst.x), "=f"(dst.y)
      : "f"(x.x), "f"(x.y), "f"(y), "f"(z.x), "f"(z.y));
  return dst;
}

// Chain PV and correction MMAs with the same accumulator address and
// shape. The third zero-padded V-mean tile preserves the 16 sum columns.
template <bool SkipMass, bool PerLane>
__device__ inline void apply_mean(unsigned base, Shared<PerLane>& sm) {
  uint64_t b =
      uint64_t(addr(sm.bmean) >> 4) | (2ull << 61) | (1ull << 46) | (64ull << 32) | (128ull << 16);
  constexpr unsigned dsc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((SkipMass ? 16u : 18u) << 17) | (8u << 24) | (1u << 16);
#pragma unroll
  for (int i = 0; i < kMeanMmas; ++i) {
    uint64_t a = uint64_t(addr(sm.amean[i]) >> 4) | (6ull << 61) | (1ull << 46) | (16ull << 32) |
                 (1ull << 16);
    asm volatile(
        "{ .reg .pred p; setp.eq.u32 p,0,0; "
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" ::"r"(base + kPV),
        "l"(a), "l"(b), "r"(dsc)
        : "memory");
  }
}

// A successful test already acquires this phase. A miss must still
// wait before reading data. The producer cannot wrap the phase again
// until this consumer releases the corresponding tile or row anchor.
__device__ inline unsigned probe_stage(uint64_t* bar, unsigned phase) {
  unsigned res;
  asm volatile(
      "{.reg .pred done; mbarrier.test_wait.parity.shared::cta.b64 done, [%1], %2; "
      "selp.u32 %0, 1, 0, done;}"
      : "=r"(res)
      : "r"(addr(bar)), "r"(phase)
      : "memory");
  return res;
}
__device__ inline void wait_stage(uint64_t* barrier, unsigned phase, unsigned ready = 0) {
  if (!ready) {
    while (!ptx::mbarrier_try_wait_parity(barrier, phase)) {
    }
  }
  ptx::tcgen05_fence_after_thread_sync();
}

template <bool PerLane = false>
__device__ inline void commit_ready(uint64_t* bar) {
  ptx::tcgen05_fence_before_thread_sync();
  if constexpr (PerLane) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(addr(bar)) : "memory");
  } else {
    __syncwarp();
    unsigned leader = 0;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; @p mov.u32 %0, 1; }" : "+r"(leader));
    if (leader)
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(addr(bar)) : "memory");
  }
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

template <bool SkipMass>
__device__ __forceinline__ void rescale(unsigned pv, float alpha) {
  if (__any_sync(0xffffffff, alpha != 1.0f)) {
#pragma unroll
    for (int j = 0; j < (SkipMass ? 128 : 144); j += 16) {
      unsigned words[16];
      ptx::tcgen05_ld_32x32b(words, pv + j);
      ptx::tcgen05_wait_ld();
#pragma unroll
      for (int k = 0; k < 16; k++) words[k] = __float_as_uint(__uint_as_float(words[k]) * alpha);
      ptx::tcgen05_st_32x32b(pv + j, words);
    }
    ptx::tcgen05_wait_st();
  }
}

// Use three K=16 MMAs for 16 weights (one per BF16 component). With
// eight weights we pack (high, middle) and (low, zero) into two MMAs. Each
// rounded subtraction extracts another eight significant bits. For
// x >= 2^-103 even its least significant bit is a normal BF16 power.
// The three components therefore cover all 24 significand bits. Route
// smaller nonzero sums directly through FP32 FMA. Unused slots have zero weight.
template <bool SkipMass, bool SkipMean, bool PerLane>
__device__ __forceinline__ void stage_means(Shared<PerLane>& sm, int r, unsigned pv, int bank,
                                            float& mass) {
  // With both options enabled, voting already computed the normalizer
  // and raw V has no pending mean correction.
  if constexpr (SkipMass && SkipMean) return;
  unsigned sums[kMeanTiles], zero[kMeanTiles] = {};
  if constexpr (SkipMass) {
#pragma unroll
    for (int j = 0; j < kMeanTiles; j++) {
      sums[j] = __float_as_uint(sm.weights[j][r]);
      sm.weights[j][r] = 0;
    }
  } else {
    ptx::tcgen05_ld_32x32b(sums, pv + 128);
  }
  if constexpr (!SkipMean) {
    int i = r >> 4, c = r & 7, h = (r >> 3) & 1;
    int off = (c ^ i) * 8;
    uint4 vec = *reinterpret_cast<uint4*>(sm.vmean[bank][i] + h * 64 + c * 8);
    *reinterpret_cast<uint4*>(sm.bmean[h][i] + off) = vec;
    uint4 vec2 = vec;
    if constexpr (kMeanTiles == 16)
      vec2 = *reinterpret_cast<uint4*>(sm.vmean[bank][i + 8] + h * 64 + c * 8);
    *reinterpret_cast<uint4*>(sm.bmean[h][i + 8] + off) = vec2;
  }
  if constexpr (!SkipMass) {
    ptx::tcgen05_wait_ld();
    ptx::tcgen05_st_32x32b(pv + 128, zero);
  }
  alignas(16) bf16 hi[kMeanTiles], lo[kMeanTiles];
  alignas(16) bf16 fine[kMeanTiles];
  float tail[kMeanTiles];
  // All weights are nonnegative. The unsigned subtraction excludes
  // zero while testing the exponent range before the BF16 conversion.
  unsigned tiny = 0u;
#pragma unroll
  for (int j = 0; j < kMeanTiles; j++) {
    if (sums[j] - 1u < __float_as_uint(0x1p-103f) - 1u) tiny |= 1u << j;
  }
  bool slow = __any_sync(0xffffffff, tiny != 0);
#pragma unroll
  for (int j = 0; j < kMeanTiles; j++) {
    float x = __uint_as_float(sums[j]);
    if constexpr (!SkipMass) mass += x;
    tail[j] = (tiny & (1u << j)) ? x : 0.f;
    x = (tiny & (1u << j)) ? 0.f : x;
    hi[j] = bf16(x);
    float rem = __fsub_rn(x, float(hi[j]));
    lo[j] = bf16(rem);
    fine[j] = bf16(__fsub_rn(rem, float(lo[j])));
  }
  if constexpr (!SkipMean) {
    if (slow) {
#pragma unroll 1
      for (int j = 0; j < 128; j += 16) {
        unsigned words[16];
        ptx::tcgen05_ld_32x32b(words, pv + j);
        ptx::tcgen05_wait_ld();
#pragma unroll(kSm103 ? 8 : 4)
        for (int i = 0; i < kMeanTiles; ++i) {
          const bf16* row = sm.vmean[bank][i] + j;
          float weight = tail[i];
#pragma unroll
          for (int k = 0; k < 16; k += 2) {
            unsigned p = *reinterpret_cast<const unsigned*>(row + k);
            float2 v = make_float2(__uint_as_float(p << 16), __uint_as_float(p & 0xffff0000));
            float2 z = make_float2(__uint_as_float(words[k]), __uint_as_float(words[k + 1]));
            float2 value = muladd(v, weight, z);
            words[k] = __float_as_uint(value.x);
            words[k + 1] = __float_as_uint(value.y);
          }
        }
        ptx::tcgen05_st_32x32b(pv + j, words);
      }
      ptx::tcgen05_wait_st();
    }
    int sw = ((r >> 2) & 1) * 8;
    if constexpr (kMeanTiles == 16) {
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        int out = sw ^ (side * 8);
        *reinterpret_cast<uint4*>(sm.amean[0][r] + out) =
            *reinterpret_cast<const uint4*>(hi + side * 8);
        *reinterpret_cast<uint4*>(sm.amean[1][r] + out) =
            *reinterpret_cast<const uint4*>(lo + side * 8);
        *reinterpret_cast<uint4*>(sm.amean[2][r] + out) =
            *reinterpret_cast<const uint4*>(fine + side * 8);
      }
    } else {
      *reinterpret_cast<uint4*>(sm.amean[1][r] + sw) = *reinterpret_cast<const uint4*>(fine);
      *reinterpret_cast<uint4*>(sm.amean[1][r] + (sw ^ 8)) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(sm.amean[0][r] + sw) = *reinterpret_cast<const uint4*>(hi);
      *reinterpret_cast<uint4*>(sm.amean[0][r] + (sw ^ 8)) = *reinterpret_cast<const uint4*>(lo);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if constexpr (!SkipMass) ptx::tcgen05_wait_st();
}

__device__ inline float exp_scale(float x) {
  float value;
  asm("mul.rn.f32 %0,%1,%2;" : "=f"(value) : "f"(x), "f"(0x1p-139f));
  return value;
}

// A producer cannot overwrite a row until the other group
// consumes it and publishes the next step. The aligned 64-bit word
// contains the step and the unmodified FP32 anchor. Relaxed
// accesses suffice because no other payload is published here.
__device__ __forceinline__ unsigned long long read_anchor(unsigned long long* ptr) {
  unsigned long long value;
  asm volatile("ld.relaxed.cta.shared::cta.u64 %0, [%1];"
               : "=l"(value)
               : "r"(addr(ptr))
               : "memory");
  return value;
}

template <bool SkipMass, bool SkipMean, bool Tagged, bool PerLane>
__device__ __forceinline__ void softmax(unsigned source, Shared<PerLane>& sm, int wg, int r,
                                        float scale, float& anchor, float& mass, int step,
                                        float scale_sub, unsigned& scores_ready,
                                        unsigned long long hint) {
  const unsigned start = source;
  source += 128 * wg;
  // The previous group can publish its anchor while we load scores.
  unsigned anchor_ready = 0;
  if constexpr (!Tagged) {
    if (step > 0)
      anchor_ready = probe_stage(sm.anchor_ready + (1 - wg) * 4 + (r / 32), ((step - 1) >> 1) & 1);
  }
  unsigned scores[4][32];
#if __CUDA_ARCH__ == 1030
  // The speculative read precedes the QK wait. Check its step after the loads.
  unsigned long long tagged = hint;
  float peaks[4];
#pragma unroll
  for (int block = 0; block < 4; block++) {
    auto& v = scores[block];
    asm volatile(
        "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, [%33];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]),
          "=r"(v[7]), "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]),
          "=r"(v[14]), "=r"(v[15]), "=r"(v[16]), "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]),
          "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]), "=r"(v[25]), "=r"(v[26]), "=r"(v[27]),
          "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31]), "=f"(peaks[block])
        : "r"(source + block * 32)
        : "memory");
  }
  ptx::tcgen05_wait_ld();
  commit_ready<PerLane>(sm.drained + wg);
  float peak = peaks[0];
#pragma unroll
  for (int i = 1; i < 4; i++) peak = fmaxf(peak, peaks[i]);
  if constexpr (Tagged) {
    while (!__all_sync(0xffffffff, (tagged >> 32) == unsigned(step)))
      tagged = read_anchor(sm.tagged_anchor + r);
    anchor = __uint_as_float(unsigned(tagged));
  } else if (step > 0) {
    wait_stage(sm.anchor_ready + (1 - wg) * 4 + (r / 32), ((step - 1) >> 1) & 1, anchor_ready);
    anchor = sm.anchor[1 - wg][r];
  }

#else
#pragma unroll
  for (int i = 0; i < 4; i++) ptx::tcgen05_ld_32x32b(scores[i], source + i * 32);
  if constexpr (Tagged) {
    unsigned long long tagged = read_anchor(sm.tagged_anchor + r);
    if constexpr (PerLane) {
      // Let QK reuse the score slot while we wait for the previous anchor.
      ptx::tcgen05_wait_ld();
      commit_ready<PerLane>(sm.drained + wg);
    }
    while (!__all_sync(0xffffffff, (tagged >> 32) == unsigned(step)))
      tagged = read_anchor(sm.tagged_anchor + r);
    anchor = __uint_as_float(unsigned(tagged));
  } else if (step > 0) {
    wait_stage(sm.anchor_ready + (1 - wg) * 4 + (r / 32), ((step - 1) >> 1) & 1, anchor_ready);
    anchor = sm.anchor[1 - wg][r];
  }

  if constexpr (!PerLane) {
    ptx::tcgen05_wait_ld();
    commit_ready<PerLane>(sm.drained + wg);
  }
  constexpr int partials = PerLane ? 2 : 8;
  float peaks[partials];
#pragma unroll
  for (int i = 0; i < partials; i++) peaks[i] = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < 128; i++)
    peaks[i % partials] = fmaxf(peaks[i % partials], __uint_as_float(scores[i / 32][i % 32]));
  float peak = peaks[0];
#pragma unroll
  for (int i = 1; i < partials; i++) peak = fmaxf(peak, peaks[i]);
#endif
  float next = peak * scale > anchor + 4.f ? peak * scale : anchor;
  if constexpr (Tagged) {
    auto published = (static_cast<unsigned long long>(step + 1) << 32) | __float_as_uint(next);
    asm volatile("st.relaxed.cta.shared::cta.u64 [%0], %1;"
                 :
                 : "r"(addr(sm.tagged_anchor + r)), "l"(published)
                 : "memory");
  } else {
    sm.anchor[wg][r] = next;
    // A vote must also publish the updated row sum before signaling.
    if constexpr (!SkipMass) commit_ready(sm.anchor_ready + wg * 4 + (r / 32));
  }
  float weight = 0, old_mass = 0;
  unsigned vote = 0;
  if constexpr (SkipMass) old_mass = sm.mass[r] * exp2f(anchor - next);
  float bias;
  asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(bias) : "f"(-next), "f"(0x1p-139f), "f"(19.f * 0x1p-139f));

  // Probe before packing P, then wait for PV only if the probe missed.
  unsigned reuse = 0;
  if constexpr (PerLane) {
    if (step >= 2) reuse = probe_stage(sm.p_free + wg, ((step >> 1) - 1) & 1);
  }
  unsigned packed[32];
#pragma unroll
  for (int fragment = 0; fragment < 4; fragment++) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const unsigned* x = &scores[fragment][j * 4];
      unsigned lo = exp_pair(x[0], x[1], scale_sub, bias);
      unsigned hi = exp_pair(x[2], x[3], scale_sub, bias);
      __nv_fp8x4_e4m3 fp8;
      asm("{ .reg .b16 l,h; cvt.rn.satfinite.e4m3x2.f16x2 l,%1;"
          "cvt.rn.satfinite.e4m3x2.f16x2 h,%2; mov.b32 %0, {l,h}; }"
          : "=r"(fp8.__x)
          : "r"(lo), "r"(hi));
      packed[fragment * 8 + j] = fp8.__x;
      if constexpr (SkipMass) {
        float4 rounded = static_cast<float4>(fp8);
        sum += (rounded.x + rounded.y) + (rounded.z + rounded.w);
      }
    }
    if constexpr (SkipMass) {
      weight += sum;
      if (sum > 0.0008f * old_mass) vote |= 1u << fragment;
    }
  }
  // The score and probability buffers have different lifetimes. The QK
  // issuer can start the next score tile as soon as the loads finish.
  // Wait only here, just before reusing the corresponding probability tile.
  if (step >= 2) wait_stage(sm.p_free + wg, ((step >> 1) - 1) & 1, reuse);
  if constexpr (PerLane) {
    // Issue two independent TMEM stores. The final wait covers both.
#pragma unroll
    for (int i = 0; i < 2; i++) {
      unsigned part[16];
#pragma unroll
      for (int j = 0; j < 16; j++) part[j] = packed[i * 16 + j];
      ptx::tcgen05_st_32x32b(start + kP + wg * kPStride + i * 16, part);
    }
  } else {
    ptx::tcgen05_st_32x32b(start + kP + wg * kPStride, packed);
  }
  // Probe the next score tile while the current probability store drains.
  scores_ready = probe_stage(sm.qk_ready + wg, 1 ^ ((step >> 1) & 1));
  // Updating the output in place also depends on PV(step-1) on anchor
  // changes and at the end of each group of tile sums.
  if (step > 0 && (__any_sync(0xffffffff, next != anchor) || !(step % kMeanTiles))) {
    unsigned pv = start + kPV;
    wait_stage(sm.free_slot + (step - 1) % kStages, ((step - 1) / kStages) & 1);
    float alpha = next == anchor ? 1.f : exp2f(anchor - next);
    rescale<SkipMass>(pv, alpha);
    if constexpr (!SkipMass) {
      mass = sm.mass[r] * alpha;
    } else if constexpr (!SkipMean) {
#pragma unroll
      for (int j = 0; j < kMeanTiles; j++) sm.weights[j][r] *= alpha;
    }
    if (!(step % kMeanTiles))
      stage_means<SkipMass, SkipMean>(sm, r, pv, ((step - 1) / kMeanTiles) & 1, mass);
    if constexpr (!SkipMass) sm.mass[r] = mass;
  }
  if constexpr (SkipMass) {
    // All rows must agree to skip. Count every fragment towards both
    // normalization and the mean correction, including omitted fragments.
    vote = __reduce_or_sync(0xffffffff, vote);
    if (!(r & 31)) atomicOr(sm.mask + step % kStages, vote);
    if constexpr (!SkipMean) sm.weights[step % kMeanTiles][r] = weight;
    sm.mass[r] = old_mass + weight;
    commit_ready(sm.anchor_ready + wg * 4 + (r / 32));
  }
  anchor = next;
  ptx::tcgen05_wait_st();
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

template <bool KeysOnly, bool SkipMean, bool SkipMass, bool Paired = false, bool PerLane>
__device__ __forceinline__ void load_tiles(Shared<PerLane>& sm, const Params& p, const int* ids,
                                           size_t tile, int head, size_t first, unsigned elected) {
  constexpr int stages = KeysOnly ? kKeyStages : kStages;
  constexpr unsigned kBytes = sizeof(Tile::data) + sizeof(Tile::sf);
  constexpr unsigned vBytes = sizeof(Stage::v) + (SkipMean ? 0 : 128 * sizeof(bf16));
  constexpr unsigned bytes = (KeysOnly || Paired ? kBytes : 0) + (KeysOnly ? 0 : vBytes);
  auto* free = KeysOnly ? sm.key_free : sm.free_slot;
  auto* ready = KeysOnly ? sm.key_ready : sm.ready;
#pragma unroll(KeysOnly || SkipMass ? 1 : 4)
  for (int i = 0; i < p.keep; ++i) {
    int id = i < kCachedIds ? sm.idx[i] : ids[i];
    if (id < 0 || id >= p.blocks) id = 0;
    int slot = i % stages;
    if (i >= stages) wait_stage(free + slot, ((i / stages) - 1) & 1);
    auto* bar = ready + slot;
    __syncwarp();
    if (elected) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr(bar)),
                   "r"(bytes)
                   : "memory");
      if constexpr (KeysOnly || Paired) {
        Tile& key = sm.key(slot);
        tma_tile(key.data, &p.k_map, head, first + id * 128, bar);
        tma_linear(key.sf, p.ks + (tile + id) * 1536, 1536, bar);
      }
      if constexpr (!KeysOnly) {
        tma_tile(sm.stages[slot].v, &p.v_map, head, first + id * 128, bar);
        if constexpr (!SkipMean) {
          tma_linear(sm.vmean[(i / kMeanTiles) & 1][i % kMeanTiles], p.mean + (tile + id) * 128,
                     256, bar);
        }
      }
    }
  }
}

template <bool SkipMass, bool SkipMean, bool Paired, bool Tagged>
__global__ __launch_bounds__(kThreads<Paired>,
                             1) void sparse_kernel(const __grid_constant__ Params p) {
  static_assert(!Paired || (!kSm103 && kKeyStages == kStages));
  extern __shared__ __align__(1024) uint8_t storage[];
  constexpr bool direct = kPerLane<SkipMass, SkipMean, Paired>;
  static_assert(!Tagged || !SkipMass);
  // Tagged SM103 signals completion of P per lane but releases scores per warp.
  constexpr bool notify_p = Tagged && !Paired && !SkipMean;
  using Storage = Shared<direct>;
  auto& sm = *reinterpret_cast<Storage*>(storage);
  const int t = threadIdx.x, r = t & 127, wg = __shfl_sync(0xffffffff, t >> 5, 0) >> 2;
  const int qb = blockIdx.x;

  size_t bh = blockIdx.y, tile = bh * p.blocks;
  int head = bh % p.heads;
  size_t first = bh / p.heads * p.blocks * 128;
  size_t start = (first * p.heads + head) * 128;
  size_t stride = size_t(p.heads) * 128 * 128;
  const int* ids = p.ids + (tile + qb) * p.keep;
  if (t < 32) {
    ptx::tcgen05_alloc(ptx::cta_group_1, &sm.base, 512);
    ptx::tcgen05_relinquish_alloc_permit(ptx::cta_group_1);
  }
  if (t < 2) {
    ptx::mbarrier_init(sm.p_free + t, 1);
    ptx::mbarrier_init(sm.drained + t, direct ? 128 : 4);
    ptx::mbarrier_init(sm.qk_ready + t, 1);
    ptx::mbarrier_init(sm.p_ready + t, notify_p ? 128 : 4);
    if (!t) ptx::mbarrier_init(sm.pv_ready, 1);
  }
  if constexpr (!Tagged) {
    if (t < 8) ptx::mbarrier_init(sm.anchor_ready + t, 1);
  }
  if (!Paired && t < kKeyStages) {
    ptx::mbarrier_init(sm.key_ready + t, 1);
    ptx::mbarrier_init(sm.key_free + t, 1);
  }
  if (t < kStages) {
    if constexpr (SkipMass) sm.mask[t] = 0;
    ptx::mbarrier_init(sm.ready + t, 1);
    ptx::mbarrier_init(sm.free_slot + t, 1);
  }
  if (t < 128) {
    stage_qk(sm.q, p.q + start + qb * stride, p.qs + (tile + qb) * 1536, p.heads);
    sm.mass[r] = 0;
    if constexpr (Tagged) sm.tagged_anchor[r] = __float_as_uint(-CUDART_INF_F);
    if constexpr (!SkipMean) {
      if constexpr (SkipMass) {
#pragma unroll
        for (int j = 0; j < kMeanTiles; j++) sm.weights[j][r] = 0;
      }
#pragma unroll
      for (int i = r >> 4; i < kMeanTiles; i += 8) {
        *reinterpret_cast<uint4*>(sm.vmean[0][i] + (r & 15) * 8) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sm.vmean[1][i] + (r & 15) * 8) = make_uint4(0, 0, 0, 0);
      }
    }
  }
  // Validation already reads the indices. Stage short lists here to
  // keep serial global loads out of the TMA producer's inner loop.
  bool bad = false;
  for (int j = t; j < p.keep; j += kThreads<Paired>) {
    int x = ids[j];
    bad |= x < 0 || x >= p.blocks || (j > 0 && x <= ids[j - 1]);
    if (j < kCachedIds) sm.idx[j] = x;
  }
  if constexpr (!SkipMass) {
    if (!SkipMean && t < 128) {
      *reinterpret_cast<uint4*>(sm.bmean[2][t >> 3] + (t & 7) * 8) = make_uint4(0, 0, 0, 0);
    }
    for (int j = t; j < 4 * kMeanTiles * 32; j += kThreads<Paired>) {
      const int lane = j & 31, x = ((lane >> 2) ^ ((j >> 5) & 7)) + (j / 1024) * 8;
      sm.ones[j >> 5][lane] = (lane % 4 == x / 4) ? 0x38u << (8 * (x % 4)) : 0u;
    }
  }
  asm volatile("cp.async.wait_all; fence.proxy.async.shared::cta;" ::: "memory");
  bool valid = !__syncthreads_or(bad);
  const unsigned base = sm.base;
  unsigned row = base + ((r / 32) << 21);
  // Keep the producer loops and barrier waits uniform across each warp.
  // Only its elected lane issues TMA, MMA and the corresponding commits.
  unsigned elected = 0;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; @p mov.u32 %0, 1; }" : "+r"(elected));
  const int warp = __shfl_sync(0xffffffff, t >> 5, 0);
  if (!Paired && warp == 11) {
    load_tiles<true, SkipMean, SkipMass>(sm, p, ids, tile, head, first, elected);
  } else if (warp == 8) {
    load_tiles<false, SkipMean, SkipMass, Paired>(sm, p, ids, tile, head, first, elected);
  } else if (warp == 9) {
    if (elected) {
      copy_scales(base + kQS, sm.q);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        asm volatile("tcgen05.cp.cta_group::1.128x256b [%0],%1;" ::"r"(base + kQT + j * 8),
                     "l"(descriptor(sm.q.data) + j * 2)
                     : "memory");
      }
    }
#pragma unroll 4
    for (int i = 0; i < p.keep; ++i) {
      // The producer owns this score slot again once all four softmax
      // warps have loaded the previous contents into registers.
      auto* ready = Paired ? sm.ready : sm.key_ready;
      wait_stage(ready + i % kKeyStages, (i / kKeyStages) & 1);
      // Stage K scales while the previous scores drain. Only the
      // following MMA writes the score tile.
      if (elected) copy_scales(base + kKS, sm.key(i % kKeyStages));
      if (i >= 2) wait_stage(sm.drained + (i & 1), ((i >> 1) - 1) & 1);
      __syncwarp();
      if (elected) {
        issue_qk(base, sm.key(i % kKeyStages), i);
        if constexpr (!Paired) ptx::tcgen05_commit(ptx::cta_group_1, sm.key_free + i % kKeyStages);
        ptx::tcgen05_commit(ptx::cta_group_1, sm.qk_ready + (i & 1));
      }
    }
  } else if (warp == 10) {
#pragma unroll 4
    for (int i = 0; i < p.keep; ++i) {
      if constexpr (!Paired) wait_stage(sm.ready + i % kStages, (i / kStages) & 1);
      wait_stage(sm.p_ready + (i & 1), (i >> 1) & 1);
      // Consume the completed vote once and clear it before releasing
      // the slot. Do not reuse a cached mask across ring iterations.
      __syncwarp();
      if (elected) {
        unsigned mask = 15u;
        if constexpr (SkipMass) mask = atomicExch(sm.mask + i % kStages, 0u);
        issue_pv<SkipMass>(base, sm.stages[i % kStages], sm.ones, i & 1, i, mask);
        // Mean correction still writes the output but no longer reads P.
        // Release P independently of the output and the V stage.
        ptx::tcgen05_commit(ptx::cta_group_1, sm.p_free + (i & 1));
        if (!SkipMean && i > 0 && !(i % kMeanTiles)) apply_mean<SkipMass>(base, sm);
        ptx::tcgen05_commit(ptx::cta_group_1, sm.free_slot + i % kStages);
      }
    }
    if constexpr (!SkipMean) {
      wait_stage(sm.p_ready, ((p.keep + 1) >> 1) & 1);
      __syncwarp();
      if (elected) {
        apply_mean<SkipMass>(base, sm);
        ptx::tcgen05_commit(ptx::cta_group_1, sm.pv_ready);
      }
    }
  } else if (warp < 8) {
    float scale = 0.f, scale_sub = 0.f;
    if constexpr (!kSm103 || Tagged) {
      scale = __ldg(p.score_scale);
      scale_sub = exp_scale(scale);
    }
    float anchor = -CUDART_INF_F, mass = 0;
    unsigned scores_ready = 0;
    for (int i = wg; i < p.keep; i += 2) {
      // Probe before waiting for QK so the shared load can overlap the MMA.
      // The previous group may still be writing. Softmax retries a stale read.
      unsigned long long hint = 0;
      if constexpr (kSm103 && Tagged) hint = read_anchor(sm.tagged_anchor + r);
      wait_stage(sm.qk_ready + wg, (i >> 1) & 1, scores_ready);
      if constexpr (kSm103 && !Tagged) {
        scale = *p.score_scale;
        scale_sub = exp_scale(scale);
      }
      softmax<SkipMass, SkipMean, Tagged>(row, sm, wg, r, scale, anchor, mass, i, scale_sub,
                                          scores_ready, hint);
      commit_ready<notify_p>(sm.p_ready + wg);
    }
    if (!wg) {
      unsigned pv = row + kPV;
      int last = p.keep - 1;
      wait_stage(sm.free_slot + last % kStages, (last / kStages) & 1);
      if constexpr (Tagged) {
        anchor = __uint_as_float(unsigned(sm.tagged_anchor[r]));
      } else {
        anchor = sm.anchor[last & 1][r];
      }
      mass = sm.mass[r];
      stage_means<SkipMass, SkipMean>(sm, r, pv, ((p.keep - 1) / kMeanTiles) & 1, mass);
      if constexpr (!SkipMean) {
        commit_ready<notify_p>(sm.p_ready);
        wait_stage(sm.pv_ready, 0);
      }
      bf16* out = p.out + start + qb * stride + size_t(r) * 128 * p.heads;
      float inv = valid ? *p.v_scale / mass : CUDART_NAN_F;
#pragma unroll
      for (int j = 0; j < 128; j += 32) {
        unsigned words[32];
        ptx::tcgen05_ld_32x32b(words, pv + j);
        ptx::tcgen05_wait_ld();
#pragma unroll
        for (int k = 0; k < 32; k += 8) {
          alignas(16) bf16 data[8];
#pragma unroll
          for (int c = 0; c < 8; c++) data[c] = bf16(__uint_as_float(words[k + c]) * inv);
          *reinterpret_cast<uint4*>(out + j + k) = *reinterpret_cast<uint4*>(data);
        }
      }
      p.lse[(tile + qb) * 128 + r] =
          valid ? (anchor - 4.f + __log2f(mass)) * 0.6931471805599453f : CUDART_NAN_F;
    }
  }
  ptx::tcgen05_fence_before_thread_sync();
  __syncthreads();
  if (t < 32) ptx::tcgen05_dealloc(ptx::cta_group_1, base, 512);
}
}  // namespace flashinfer::deco_bsa
