// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cutlass/numeric_types.h>
#include <math_constants.h>

#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <type_traits>

namespace flashinfer::native_qk {

constexpr int kKeys = 128;
constexpr int kTopK = 2048;
constexpr int kValue = 512;
constexpr int kThreads = 512;
constexpr int kScoreThreads = 256;

// Only a narrow, multi-tile FP4 CTA has enough independent V work to
// amortize two extra warp groups for the score and softmax pipeline.
template <int N, bool FP4PV>
__host__ __device__ constexpr int decode_threads(bool one_tile) {
  return N == 16 && FP4PV && !one_tile ? kThreads + kScoreThreads : kThreads;
}
constexpr float kFp8Max = 448.f;
// A tile maximum maps to E2M1 6 with an exactly representable scale of 256.
// The denominator always uses the unrounded weights.
constexpr float kFp4ProbabilityGain = 1536.f;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

struct Params {
  const void* q;
  bool q_fp8;
  const uint8_t* kv;
  const int32_t* indices;
  const int32_t* lengths;
  __nv_bfloat16* out;
  float* lse;
  __nv_bfloat16* partial;
  float* maxima;
  float* masses;
  int64_t capacity;
  int64_t index_stride, page_stride;
  int page_size;  // Zero for packed rows, otherwise page_stride includes padding.
  int heads;
  int splits;
  float scale_log2;
  int prefix;
};

// K64 E2M1 and K32 E4M3 have the same 32-byte footprint and SW32 layout.
// Q and K each consist of eight NoPE atoms followed by two RoPE atoms.
template <int Rows>
struct alignas(256) Atom {
  uint8_t data[Rows][32];

  __device__ uint8_t* at(int row, int byte) { return &data[row][byte ^ ((row & 4) << 2)]; }
};

struct alignas(128) Scales {
  uint32_t data[8][128];

  __device__ uint32_t& at(int atom, int row) { return data[atom][4 * (row % 32) + row / 32]; }
};

struct alignas(1024) Fp8Values {
  uint8_t v[4][4][32][128];
};
// Two stacked 64x64 identities share their E2M1 data. On successive
// MMAs the scale masks select the upper and lower 64 channels.
struct TransposeBasis {
  Atom<128> matrix;
  alignas(128) uint32_t sf[2][128];
};

struct alignas(1024) Fp4Values {
  Atom<128> value[4][2];
  Scales vs, ps;
  // Transpose only the 32 scale bytes of each key. Pad by a 16-byte
  // vector so adjacent channel blocks start on different shared banks.
  union {
    alignas(16) uint8_t by_channel[kValue / 16][kKeys + 16];
    TransposeBasis basis;
  };
  float inv_p[128];
  // Round-to-nearest FP32 reciprocals, also rounded to half2 for query packing.
  float inv_v[128];
};

// Wide QK leaves the logits in TMEM. Keep the per-side maxima, unrounded
// FP32 partial sums and block maxima in the space other paths use for logits.
struct WideSoftmax {
  float peak[2][128];
  float4 partial[8][128];
  // Each score lane consumes all four 16-key maxima for its own head.
  alignas(16) float block_peak[2][128][4];
  uint32_t masks[4];
};

template <int N, bool FP4PV>
struct Shared {
  std::conditional_t<FP4PV, Fp4Values, Fp8Values> pv;
  Atom<128> k[10];
  // Multi-tile H96 uses Q as the 128-row operand. The single-tile
  // schedule still consumes only its first N rows on the B side.
  Atom<(N == 96 && FP4PV) ? 128 : N> q[10];
  Atom<N> prob[4];
  Scales ks, qs;
  uint8_t raw_scales[128][32];
  union {
    float scores[N][128];
    std::conditional_t<N == 96 && FP4PV, WideSoftmax, int> wide;
  };
  float maximum[N], mass[N], alpha[N], beta[N];
  int valid[128];
  uint64_t done;
  uint32_t tmem;
  uint64_t pv_done[4];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
using namespace cute;
__device__ __forceinline__ float exp2_fast(float x) {
  // Softmax arguments are nonpositive. Flush subnormal probabilities.
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

using F4 = cutlass::float_e2m1_t;
using F8 = cutlass::float_e4m3_t;
using SF = cutlass::float_ue4m3_t;
using Major = UMMA::Major;

template <int Rows, class T = F8>
using KLayout =
    decltype(tile_to_shape(UMMA::Layout_K_SW32_Atom<T>{},
                           Shape<Int<Rows>, Int<256 / sizeof_bits_v<T>>>{}, Step<_1, _2>{}));

template <class Layout, class Fragment>
__device__ __forceinline__ void copy_scales(uint32_t* src, uint32_t addr) {
  static_assert(cosize_v<Layout> == 512);
  auto s = make_tensor(make_smem_ptr(reinterpret_cast<SF*>(src)), Layout{});
  auto t = make_tensor<Fragment>(shape(Layout{}));
  t.data() = make_tmem_ptr<SF>(addr);
  auto compact_s = make_tensor(s.data(), filter_zeros(s.layout()));
  auto compact_t = make_tensor(t.data(), filter_zeros(t.layout()));
  using Copy = SM100_UTCCP_4x32dp128bit_1cta;
  auto copy_atom = make_utccp_copy(Copy{}, compact_t);
  auto slice = copy_atom.get_slice(0);
  auto desc = get_utccp_smem_desc_tensor<Copy>(slice.partition_S(compact_s));
  auto dst = slice.partition_D(compact_t);
  copy(copy_atom, desc, dst);
}

// Keep the scale-factor layout identical when a warp stages a later
// operand before issuing the current block-scaled MMA.
template <int N>
__device__ __forceinline__ void stage_fp4_scales(uint32_t* scales_a, uint32_t* scales_b,
                                                 uint32_t sa, uint32_t sb, bool load_a = true,
                                                 bool load_b = true) {
  using Op = SM100_MMA_MXF4_SS<F4, F4, float, SF, 128, N, 16, Major::K, Major::K>;
  using Traits = MMA_Traits<Op>;
  using Tile = Shape<Int<128>, Int<N>, Int<64>>;
  using Config = cutlass::detail::Sm1xxBlockScaledConfig<16>;
  auto tiled = make_tiled_mma(MMA_Atom<Op>{});
  using LayoutA = decltype(Config::deduce_smem_layoutSFA(tiled, Tile{}));
  using LayoutB = decltype(Config::deduce_smem_layoutSFB(tiled, Tile{}));
  if (load_a) copy_scales<LayoutA, typename Traits::FrgTypeSFA>(scales_a, sa);
  if (load_b) copy_scales<LayoutB, typename Traits::FrgTypeSFB>(scales_b, sb);
}

// One elected lane orders scale copies, both MMA kinds, and the commit.
template <int Width = 0, int Rows>
__device__ __forceinline__ void mma_fp4(Atom<128>& lhs, Atom<Rows>& rhs, uint32_t* scales_a,
                                        uint32_t* scales_b, uint32_t c, uint32_t sa, uint32_t sb,
                                        bool load_b, bool accumulate, bool load_a = true) {
  constexpr int N = Width ? Width : Rows;
  static_assert(N <= Rows);
  using Op = SM100_MMA_MXF4_SS<F4, F4, float, SF, 128, N, 16, Major::K, Major::K>;
  using Traits = MMA_Traits<Op>;
  using Tile = Shape<Int<128>, Int<N>, Int<64>>;
  auto tiled = make_tiled_mma(MMA_Atom<Op>{});
  stage_fp4_scales<N>(scales_a, scales_b, sa, sb, load_a, load_b);
  auto slice = tiled.get_slice(_0{});
  auto a = make_tensor(make_smem_ptr(reinterpret_cast<F4*>(&lhs)), KLayout<128, F4>{});
  auto b = make_tensor(make_smem_ptr(reinterpret_cast<F4*>(&rhs)), KLayout<N, F4>{});
  uint64_t da = slice.partition_fragment_A(a)(0, 0, 0);
  uint64_t db = slice.partition_fragment_B(b)(0, 0, 0);
  // sa and sb already point at whole TMEM columns, so both byte IDs are zero.
  uint64_t desc = UMMA::make_runtime_instr_desc_block_scaled<>(Traits{}.idesc_, 0, 0);
  asm volatile(
      "{ .reg .pred p;\n"
      "setp.ne.b32 p, %4, 0;\n"
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
      "[%0], %1, %2, %3, [%5], [%6], p; }" ::"r"(c),
      "l"(da), "l"(db), "r"(uint32_t(desc >> 32)), "r"(int(accumulate)), "r"(sa), "r"(sb)
      : "memory");
}

template <int N, bool Transposed, int Rows>
__device__ __forceinline__ void mma_fp8(uint8_t* a, Atom<Rows>& b, uint32_t c, bool accumulate) {
  static_assert(N <= Rows);
  constexpr auto major = Transposed ? Major::MN : Major::K;
  using VLayout = decltype(tile_to_shape(UMMA::Layout_MN_SW128_Atom<F8>{},
                                         Shape<Int<128>, Int<32>>{}, Step<_1, _2>{}));
  using ALayout = std::conditional_t<Transposed, VLayout, KLayout<128>>;
  auto lhs = make_tensor(make_smem_ptr(reinterpret_cast<F8*>(a)), ALayout{});
  auto rhs = make_tensor(make_smem_ptr(reinterpret_cast<F8*>(&b)), KLayout<N>{});
  uint64_t da = UMMA::make_umma_desc<major>(lhs);
  uint64_t db = UMMA::make_umma_desc<Major::K>(rhs);
  auto instr = UMMA::make_instr_desc<F8, F8, float, 128, N, major, Major::K>();
  uint64_t desc = UMMA::make_runtime_instr_desc<>(instr);
  asm volatile(
      "{ .reg .pred p; .reg .b32 z;\n"
      "setp.ne.b32 p, %4, 0;\n"
      "mov.b32 z, 0;\n"
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {z,z,z,z}, p; }" ::"r"(c),
      "l"(da), "l"(db), "r"(uint32_t(desc >> 32)), "r"(int(accumulate))
      : "memory");
}

__device__ __forceinline__ void commit(uint64_t* done) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(
                   uint32_t(__cvta_generic_to_shared(done)))
               : "memory");
}

__device__ __forceinline__ void wait(uint64_t* done, int phase) {
  uint32_t ready;
  do {
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
        "selp.u32 %0, 1, 0, p; }"
        : "=r"(ready)
        : "r"(uint32_t(__cvta_generic_to_shared(done))), "r"(phase)
        : "memory");
  } while (!ready);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void publish() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void load8(uint32_t col, uint32_t (&r)[8]) {
  uint32_t addr = col + ((threadIdx.x & 96) << 16);
  SM100_TMEM_LOAD_32dp32b8x::copy(addr, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  uint32_t out;
  asm("{ .reg .b16 lo, hi;\n"
      "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi}; }"
      : "=r"(out)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return out;
}

__device__ __forceinline__ uint32_t fp4x8(const float* x) {
  uint32_t out;
  asm("{ .reg .b8 a,b,c,d;\n"
      "cvt.rn.satfinite.e2m1x2.f32 a, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 c, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 d, %8, %7;\n"
      "mov.b32 %0, {a,b,c,d}; }"
      : "=r"(out)
      : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
  return out;
}

__device__ __forceinline__ uint32_t pack_half8(const uint32_t* packed) {
  uint32_t codes;
  asm("{ .reg .b8 a,b,c,d; "
      "cvt.rn.satfinite.e2m1x2.f16x2 a, %1; cvt.rn.satfinite.e2m1x2.f16x2 b, %2; "
      "cvt.rn.satfinite.e2m1x2.f16x2 c, %3; cvt.rn.satfinite.e2m1x2.f16x2 d, %4; "
      "mov.b32 %0, {a,b,c,d}; }"
      : "=r"(codes)
      : "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]));
  return codes;
}

template <int N, int Live, class Storage>
__device__ __forceinline__ void quantize_q_block(Storage& s, uint4 bytes, int h, int b) {
  uint32_t words[] = {bytes.x, bytes.y, bytes.z, bytes.w};
  __half2 pairs[8];
  __half2 peak = __float2half2_rn(0.f);
  CUTE_UNROLL
  for (int j = 0; j < 8; ++j) {
    uint16_t byte_pair = words[j / 2] >> (16 * (j % 2));
    uint32_t bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(bits) : "h"(byte_pair));
    pairs[j] = __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
    peak = __hmax2(peak, __habs2(pairs[j]));
  }
  float m = fmaxf(__low2float(peak), __high2float(peak));
  __nv_fp8_e4m3 sf(m * (1.f / 6.f));
  __half2 inv;
  // The basis initialization publishes the reciprocal table.
  // Entry zero handles blocks below the scale range.
  if constexpr (Live < N)
    inv = __float2half2_rn(s.pv.inv_v[sf.__x & 127]);
  else
    inv = __float2half2_rn(sf.__x ? 1.f / float(sf) : 0.f);
  uint32_t packed[8];
  CUTE_UNROLL
  for (int j = 0; j < 8; ++j) {
    __half2_raw pair = __hmul2(pairs[j], inv);
    packed[j] = uint32_t(pair.x) | (uint32_t(pair.y) << 16);
  }
  auto* dst = s.q[b / 4].at(h, (b % 4) * 8);
  *reinterpret_cast<uint2*>(dst) = make_uint2(pack_half8(packed), pack_half8(packed + 4));
  reinterpret_cast<uint8_t*>(&s.qs.at(b / 4, h))[b % 4] = sf.__x;
}

template <int N, int Threads = kThreads, int Live = N, class Storage, class Q>
__device__ __forceinline__ void quantize_q(Storage& s, const Q* q, int heads,
                                           int tid = threadIdx.x) {
  // UTCCP transfers 128 scale rows even for the narrower B operands.
  if constexpr (N < 128) {
    for (int i = tid; i < 8 * (128 - N); i += Threads)
      s.qs.at(i / (128 - N), N + i % (128 - N)) = 0;
  }
  // In the full-width sparse path Q is the 128-row MMA operand.
  // Zero-fill the last 32 rows and only quantize the live query heads.
  static_assert(Live == N || (N == 128 && Live == 96));
  if constexpr (Live < N) {
    constexpr int padding = N - Live;
    for (int i = tid; i < 10 * padding * 2; i += Threads) {
      int atom = i / (padding * 2), row = Live + (i / 2) % padding;
      *reinterpret_cast<uint4*>(s.q[atom].at(row, 16 * (i & 1))) = make_uint4(0, 0, 0, 0);
    }
    for (int i = tid; i < 8 * padding; i += Threads) s.qs.at(i / padding, Live + i % padding) = 0;
  }
  if constexpr (Live < N && std::is_same_v<Q, __nv_fp8_e4m3>) {
    // The full-width CTA covers 96 * 32 blocks with 512 lanes. Issue all
    // six vector reads before consuming their first E4M3 pair.
    constexpr int blocks = Live * 32 / Threads;
    static_assert(Live * 32 % Threads == 0);
    uint4 bytes[blocks];
    CUTE_UNROLL
    for (int j = 0; j < blocks; ++j) {
      int i = tid + j * Threads, h = i / 32, b = i % 32;
      const auto* src = q + (h < heads ? h : 0) * 576 + b * 16;
      auto& w = bytes[j];
      asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                   : "l"(src)
                   : "memory");
    }
    if (tid < Live * 4) {
      int row = tid / 4, d = (tid % 4) * 16;
      const auto* rope = q + (row < heads ? row : 0) * 576 + 512 + d;
      auto* dst = s.q[8 + d / 32].at(row, d % 32);
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(rope);
    }
    CUTE_UNROLL
    for (int j = 0; j < blocks; ++j) {
      int i = tid + j * Threads;
      quantize_q_block<N, Live>(s, bytes[j], i / 32, i % 32);
    }
    return;
  }
  for (int i = tid; i < Live * 32; i += Threads) {
    int h = i / 32, b = i % 32;
    const auto* src = q + (h < heads ? h : 0) * 576 + b * 16;
    if constexpr (std::is_same_v<Q, __nv_fp8_e4m3>) {
      // One vector load covers an entire block. E4M3 inputs widen
      // exactly to half2, so the absolute maximum is unchanged.
      uint4 bytes = *reinterpret_cast<const uint4*>(src);
      quantize_q_block<N, Live>(s, bytes, h, b);
      continue;
    }
    // Each group starts at a 16-byte boundary for both query types.
    alignas(16) Q group[16];
    CUTE_UNROLL
    for (int j = 0; j < sizeof(Q); ++j)
      reinterpret_cast<uint4*>(group)[j] = reinterpret_cast<const uint4*>(src)[j];
    float x[16], amax = 0.f;
    CUTE_UNROLL
    for (int j = 0; j < 16; ++j) {
      x[j] = float(group[j]);
      amax = fmaxf(amax, fabsf(x[j]));
    }
    __nv_fp8_e4m3 sf(amax * (1.f / 6.f));
    float inv = sf.__x ? 1.f / float(sf) : 0.f;
    CUTE_UNROLL
    for (int j = 0; j < 16; ++j) x[j] *= inv;
    auto* dst = s.q[b / 4].at(h, (b % 4) * 8);
    *reinterpret_cast<uint2*>(dst) = make_uint2(fp4x8(x), fp4x8(x + 8));
    auto* scales = reinterpret_cast<uint8_t*>(&s.qs.at(b / 4, h));
    scales[b % 4] = sf.__x;
  }
  for (int i = tid; i < Live * 16; i += Threads) {
    int h = i / 16, d = (i % 16) * 4;
    const auto* src = q + (h < heads ? h : 0) * 576 + 512 + d;
    auto* dst = s.q[8 + d / 32].at(h, d % 32);
    if constexpr (std::is_same_v<Q, __nv_fp8_e4m3>) {
      *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
    } else {
      *reinterpret_cast<uint32_t*>(dst) =
          fp8x4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
    }
  }
}

template <bool PrefetchLine = false>
__device__ __forceinline__ void copy16(uint8_t* dst, const uint8_t* src, bool valid) {
  if constexpr (PrefetchLine) {
    asm volatile("cp.async.cg.shared.global.L2::64B [%0], [%1], 16, %2;" ::"r"(
                     uint32_t(__cvta_generic_to_shared(dst))),
                 "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
                     uint32_t(__cvta_generic_to_shared(dst))),
                 "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
  }
}

// In the wide FP8 pipeline, each half warp copies one K atom for eight
// keys. The two halves cover the same keys, with disjoint destinations.
template <bool Striped>
__device__ __forceinline__ int gather_row(int tid) {
  return Striped ? (tid / 32) * 8 + (tid / 2) % 8 : tid / 4;
}

// Read the next list entry before working on the current tile. The KV
// transfer depends on that entry, so waiting until the gather serializes
// the sparse lookup with the rest of the CTA.
template <bool Striped>
__device__ __forceinline__ int lookup(const Params& p, int pos, int end, int token) {
  const int i = pos + gather_row<Striped>(threadIdx.x);
  if (i >= end) return -1;
  const int32_t* src = p.indices + int64_t(token) * p.index_stride + i;
  int index;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(index) : "l"(src));
  return index;
}

// Write a complete 32-key scale matrix in the row order expected by
// the scale-factor copy. XOR the bank and the 16-byte sector so both
// the K vector loads and the V transposed loads distribute across banks.
template <bool Permute>
__device__ __forceinline__ uint8_t* scale_sector(uint8_t (*raw)[32], int row, int lane) {
  if constexpr (Permute) {
    int slot = 4 * (row % 32) + row / 32;
    return &raw[slot ^ ((slot >> 2) & 3)][16 * (lane ^ ((row ^ (row >> 2)) & 1))];
  } else {
    return &raw[row][lane * 16];
  }
}

__device__ __forceinline__ void init_probability_table(float* table, int tid) {
  // Probabilities produce nonnegative E4M3 scales. Code 127 is reserved.
  if (tid < 128) {
    __nv_fp8_e4m3 sf;
    sf.__x = tid;
    table[tid] = tid > 0 && tid < 127 ? kFp4ProbabilityGain / float(sf) : 0.f;
  }
}

template <class Storage>
__device__ __forceinline__ void pack_key_scales(Storage& s, int tid) {
  const int slot = tid ^ ((tid >> 2) & 3), swap = ((tid >> 2) ^ (tid >> 4)) & 1;
  auto lo = *reinterpret_cast<uint4*>(s.raw_scales[slot] + 16 * swap);
  auto hi = *reinterpret_cast<uint4*>(s.raw_scales[slot] + 16 * (1 - swap));
  uint32_t sf[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  CUTE_UNROLL
  for (int i = 0; i < 2; i++) {
    uint32_t r0 = sf[i], r1 = sf[i + 2], r2 = sf[i + 4], r3 = sf[i + 6];
    uint32_t u = __byte_perm(r0, r1, 0x5140), v = __byte_perm(r2, r3, 0x5140);
    uint32_t w = __byte_perm(r0, r1, 0x7362), z = __byte_perm(r2, r3, 0x7362);
    s.ks.data[i * 4][tid] = __byte_perm(u, v, 0x5410);
    s.ks.data[i * 4 + 1][tid] = __byte_perm(u, v, 0x7632);
    s.ks.data[i * 4 + 2][tid] = __byte_perm(w, z, 0x5410);
    s.ks.data[i * 4 + 3][tid] = __byte_perm(w, z, 0x7632);
  }
}

__device__ __forceinline__ void transpose_scales(uint8_t (*raw)[32], int row, int sector,
                                                 uint32_t (&out)[4]) {
  auto addr = uint32_t(__cvta_generic_to_shared(scale_sector<true>(raw, row, sector)));
  asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0,%1,%2,%3}, [%4];"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
               : "r"(addr)
               : "memory");
}

// Four lanes cooperatively gather one physical slot. Zero-fill holes
// before the MMA so invalid V cannot contaminate PV even with zero probability.
template <bool Striped, bool Flat = false, int N, bool FP4PV>
__device__ __forceinline__ bool gather(Shared<N, FP4PV>& s, const Params& p, int index) {
  int row = gather_row<Striped>(threadIdx.x);
  int lane = Striped ? (threadIdx.x & 1) | ((threadIdx.x >> 3) & 2) : threadIdx.x % 4;
  bool valid = index >= 0 && index < p.capacity;
  if (lane == 0) s.valid[row] = valid;

  int slot = valid ? index : 0;
  int64_t offset = int64_t(slot) * 352;
  if (!Flat && p.page_size) {
    int page = slot / p.page_size;
    offset = int64_t(page) * p.page_stride + int64_t(slot - page * p.page_size) * 352;
  }
  const auto* src = p.kv + offset;
  CUTE_UNROLL
  for (int i = 0; i < 5; ++i) {
    copy16<Striped>(s.k[2 * i + lane / 2].at(row, (lane % 2) * 16), src + i * 64 + lane * 16,
                    valid);
  }
  if (lane < 2) {
    copy16<Striped>(scale_sector<(FP4PV && N == 96)>(s.raw_scales, row, lane),
                    src + 320 + lane * 16, valid);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  return valid;
}

template <bool Striped, int N, bool FP4PV>
__device__ __forceinline__ void stage_scales(Shared<N, FP4PV>& s) {
  // Write scales for two adjacent atoms per lane. Match the row order to
  // Scales::at so the warp stores to 32 distinct banks.
  if constexpr (Striped) {
    int tid = threadIdx.x, i = tid / 128, row = (tid & 7) + ((tid & 24) << 2) + ((tid & 96) >> 2);
    const auto* sf = reinterpret_cast<const uint32_t*>(s.raw_scales[row]);
    int j = i >> 1;
    uint32_t u = __byte_perm(sf[j], sf[j + 2], (i & 1) ? 0x7362 : 0x5140);
    uint32_t v = __byte_perm(sf[j + 4], sf[j + 6], (i & 1) ? 0x7362 : 0x5140);
    s.ks.at(2 * i, row) = __byte_perm(u, v, 0x5410);
    s.ks.at(2 * i + 1, row) = __byte_perm(u, v, 0x7632);
    return;
  }
  if constexpr (N == 96 && FP4PV) {
    const int tid = threadIdx.x;
    if (tid < 128) {
      pack_key_scales(s, tid);
    } else if (tid < 384) {
      const int lane = tid & 31, group = (tid - 128) / 64, sector = (tid >> 5) & 1;
      uint32_t v[4];
      transpose_scales(s.raw_scales, group * 32 + lane, sector, v);
      CUTE_UNROLL
      for (int j = 0; j < 4; ++j) {
        const int col = 16 * sector + 8 * (j & 1) + (lane >> 2),
                  off = 16 * (j >> 1) + 4 * (lane & 3);
        *reinterpret_cast<uint32_t*>(&s.pv.by_channel[col][32 * group + off]) = v[j];
      }
    }
    return;
  }
  int row = threadIdx.x / 4, lane = threadIdx.x % 4;
  CUTE_UNROLL
  for (int a = lane; a < 8; a += 4) {
    // The four scales for atom a are physically at 320 + a + 8 * j.
    const auto* b = &s.raw_scales[row][a];
    if constexpr (FP4PV) {
      CUTE_UNROLL
      for (int j = 0; j < 4; ++j) s.pv.by_channel[8 * j + a][row] = b[8 * j];
    }
    s.ks.at(a, row) =
        uint32_t(b[0]) | (uint32_t(b[8]) << 8) | (uint32_t(b[16]) << 16) | (uint32_t(b[24]) << 24);
  }
}

template <bool Broadcast = false>
__device__ __forceinline__ uint2 expand8(uint32_t packed, uint32_t scale) {
  uint2 result;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4)
  // PTX 9.4 can multiply the original nibbles without widening them.
  asm("{ .reg .b16 lo,hi; mov.b32 {lo,hi}, %2;\n"
      "mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite %0, lo, %3;\n"
      "mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite %1, hi, %3; }"
      : "=r"(result.x), "=r"(result.y)
      : "r"(packed), "r"(Broadcast ? scale : scale * 0x01010101u));
#else
  // E2M1 * E4M3 is exact in half. Round once, on conversion to E4M3.
  uint32_t scale_pair;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;"
      : "=r"(scale_pair)
      : "h"(uint16_t(Broadcast ? scale : scale * 257)));
  asm("{ .reg .b8 a,b,c,d; .reg .b32 x,y,z,w; .reg .b16 e,f,g,h;\n"
      "mov.b32 {a,b,c,d}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 x,a; cvt.rn.f16x2.e2m1x2 y,b;\n"
      "cvt.rn.f16x2.e2m1x2 z,c; cvt.rn.f16x2.e2m1x2 w,d;\n"
      "mul.rn.f16x2 x,x,%3; mul.rn.f16x2 y,y,%3;\n"
      "mul.rn.f16x2 z,z,%3; mul.rn.f16x2 w,w,%3;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 e,x; cvt.rn.satfinite.e4m3x2.f16x2 f,y;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 g,z; cvt.rn.satfinite.e4m3x2.f16x2 h,w;\n"
      "mov.b32 %0,{e,f}; mov.b32 %1,{g,h}; }"
      : "=r"(result.x), "=r"(result.y)
      : "r"(packed), "r"(scale_pair));
#endif
  return result;
}

template <bool Striped, int N, bool FP4PV>
__device__ __forceinline__ void unpack_v(Shared<N, FP4PV>& s) {
  int row = threadIdx.x / 4, lane = threadIdx.x % 4;
  uint2 scales{};
  if constexpr (Striped) {
    // Consecutive SW128 stores use opposite 64-byte halves.
    row ^= threadIdx.x & 4;
    scales = *reinterpret_cast<const uint2*>(&s.raw_scales[row][lane * 8]);
  }
  CUTE_UNROLL
  for (int a = 0; a < 8; ++a) {
    uint2 codes = *reinterpret_cast<const uint2*>(s.k[a].at(row, lane * 8));
    uint32_t scale = Striped ? (((a < 4 ? scales.x : scales.y) >> (8 * (a % 4))) & 255)
                             : s.raw_scales[row][8 * lane + a];
    uint2 lo = expand8(codes.x, scale), hi = expand8(codes.y, scale);
    // SW128 XORs the 16-byte subvector with the low three bits of the row.
    int byte = ((a % 2 * 4 + lane) ^ (row % 8)) * 16;
    auto* dst = &s.pv.v[a / 2][row / 32][row % 32][byte];
    *reinterpret_cast<uint4*>(dst) = make_uint4(lo.x, lo.y, hi.x, hi.y);
  }
}

// A cached scale covers 16 channels of *one* key. After gather, PV
// reduces over 16 unrelated keys for *one* channel. Decode adjacent
// channels together, transpose in registers and pack directly to SW32.
// Invalid rows were zero-filled by cp.async (including their scales).
template <int VParts, class Storage, class Input>
__device__ __forceinline__ void requantize_v(Storage& s, Input& t) {
  const int tid = threadIdx.x;
  constexpr int pairs_per_group = 256 / VParts;
  const int channel = (tid % pairs_per_group) * 2;
  const int atom = channel / 64 + (VParts == 1 ? 0 : int(blockIdx.z) * (8 / VParts));
  const int sf_offset = (channel % 64) / 16 * 8 + atom;
  uint2 first_x, first_y;
  uint32_t scales_x = 0, scales_y = 0;
#pragma unroll 2
  for (int step = 0; step < 4 / VParts; ++step) {
    const int group = (tid / pairs_per_group) * (4 / VParts) + step;
    // One vector supplies the source scales for all 16 candidates.
    // Each pair of neighboring rows shares a packed E4M3 conversion.
    const uint4 bytes = *reinterpret_cast<const uint4*>(&s.pv.by_channel[sf_offset][group * 16]);
    const uint32_t sf[] = {bytes.x, bytes.y, bytes.z, bytes.w};
    __half2 pairs[16];
    __half2 peaks[4] = {};
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) {
      int row = group * 16 + i;
      uint32_t code = *t.k[atom].at(row, channel % 64 / 2);
      uint16_t scale_pair = uint16_t(sf[i / 4] >> ((i % 4) / 2 * 16));
      uint32_t bits, scale_bits;
      asm("{ .reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, %1; "
          "cvt.rn.f16x2.e2m1x2 %0, a; }"
          : "=r"(bits)
          : "r"(code));
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(scale_bits) : "h"(scale_pair));
      __half2 vals = __halves2half2(__ushort_as_half(uint16_t(bits)), __ushort_as_half(bits >> 16));
      __half scale = __ushort_as_half(uint16_t(scale_bits >> (16 * (i % 2))));
      pairs[i] = __hmul2(vals, __half2half2(scale));
      peaks[i % 4] = i < 4 ? __habs2(pairs[i]) : __hmax2(peaks[i % 4], __habs2(pairs[i]));
    }
    const __half2 peak = __hmax2(__hmax2(peaks[0], peaks[1]), __hmax2(peaks[2], peaks[3]));
    // For every E2M1 magnitude times a finite E4M3 block scale, rounding
    // peak/6 in half first yields the same E4M3 byte as the float path.
    // Both reciprocals are rounded back to half before the final multiply.
    uint16_t sf_pair;
    __half2_raw norm = __hmul2(peak, __float2half2_rn(1.f / 6.f));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;"
        : "=h"(sf_pair)
        : "r"(uint32_t(norm.x) | (uint32_t(norm.y) << 16)));
    uint32_t half_pair;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(half_pair) : "h"(sf_pair));
    float fx = __half2float(__ushort_as_half(uint16_t(half_pair))),
          fy = __half2float(__ushort_as_half(half_pair >> 16));
    float rx, ry;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rx) : "f"(fx));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(ry) : "f"(fy));
    const auto inv = __floats2half2_rn(fx ? rx : 0.f, fy ? ry : 0.f);
    const int tile = channel / 128, d = channel % 128;
    const int k = group / 4, b = group % 4;
    Atom<128>& v = s.pv.value[tile][k];
    // Convert even and odd candidates separately. Each byte holds
    // two channels. Blend nibbles after rounding, preserving key order.
    uint32_t xbits[2], ybits[2];
    CUTE_UNROLL
    for (int half = 0; half < 2; ++half) {
      uint32_t words[2][4];
      CUTE_UNROLL
      for (int i = 0; i < 8; ++i) {
        __half2_raw code = __hmul2(pairs[half * 8 + i], inv);
        words[i & 1][i / 2] = uint32_t(code.x) | uint32_t(code.y) << 16;
      }
      uint32_t even = pack_half8(words[0]), odd = pack_half8(words[1]);
      xbits[half] = (even & 0x0f0f0f0fu) | ((odd << 4) & 0xf0f0f0f0u);
      ybits[half] = ((even >> 4) & 0x0f0f0f0fu) | (odd & 0xf0f0f0f0u);
    }
    uint2 x = make_uint2(xbits[0], xbits[1]), y = make_uint2(ybits[0], ybits[1]);
    if constexpr (VParts == 4) {
      *reinterpret_cast<uint2*>(v.at(d, b * 8)) = x;
      *reinterpret_cast<uint2*>(v.at(d + 1, b * 8)) = y;
    } else if ((step & 1) == 0) {
      first_x = x;
      first_y = y;
    } else {
      *reinterpret_cast<uint4*>(v.at(d, (b - 1) * 8)) = make_uint4(first_x.x, first_x.y, x.x, x.y);
      *reinterpret_cast<uint4*>(v.at(d + 1, (b - 1) * 8)) =
          make_uint4(first_y.x, first_y.y, y.x, y.y);
    }
    if constexpr (VParts == 1) {
      scales_x |= uint32_t(uint8_t(sf_pair)) << (8 * step);
      scales_y |= uint32_t(uint8_t(sf_pair >> 8)) << (8 * step);
      if (step == 3) {
        s.pv.vs.at(tile * 2 + k, d) = scales_x;
        s.pv.vs.at(tile * 2 + k, d + 1) = scales_y;
      }
    } else {
      reinterpret_cast<uint8_t*>(&s.pv.vs.at(tile * 2 + k, d))[b] = uint8_t(sf_pair);
      reinterpret_cast<uint8_t*>(&s.pv.vs.at(tile * 2 + k, d + 1))[b] = uint8_t(sf_pair >> 8);
    }
  }
}

__device__ __forceinline__ uint64_t pack_f32_pair(float a, float b) {
  return __double_as_longlong(__hiloint2double(__float_as_int(b), __float_as_int(a)));
}
// Both outputs round separately in FP32. Keep the subtraction and the
// masked score scaling separate, and preserve the denominator tree.
enum class PairOp { Sub, Mul, Add };
template <PairOp Op>
__device__ __forceinline__ float2 pair_op(float a, float b, float c, float d) {
  uint64_t x = pack_f32_pair(a, b), y = pack_f32_pair(c, d), z;
  if constexpr (Op == PairOp::Sub)
    asm("sub.rn.f32x2 %0, %1, %2;" : "=l"(z) : "l"(x), "l"(y));
  else if constexpr (Op == PairOp::Mul)
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(z) : "l"(x), "l"(y));
  else
    asm("add.rn.f32x2 %0, %1, %2;" : "=l"(z) : "l"(x), "l"(y));
  return make_float2(__uint_as_float(uint32_t(z)), __uint_as_float(uint32_t(z >> 32)));
}
// Invalid keys are zero-filled on gather. The offset is zero on valid
// rows, so the product still rounds only once, as in the unmasked path.
__device__ __forceinline__ float2 apply_mask(uint32_t a, uint32_t b, float scale, bool valid) {
  uint64_t val = uint64_t(a) | (uint64_t(b) << 32), scl = pack_f32_pair(scale, scale), result;
  const float bias = valid ? 0.f : -CUDART_INF_F;
  asm("fma.rn.f32x2 %0,%1,%2,%3;"
      : "=l"(result)
      : "l"(val), "l"(scl), "l"(pack_f32_pair(bias, bias)));
  return make_float2(__uint_as_float(uint32_t(result)), __uint_as_float(uint32_t(result >> 32)));
}
template <bool DedicatedScores = false, int N, bool FP4PV>
__device__ __forceinline__ void read_scores(Shared<N, FP4PV>& s, float scale) {
  const uint32_t base = s.tmem;
  int tid = threadIdx.x - (DedicatedScores ? (N == 96 ? kScoreThreads : kThreads) : 0);
  // Warp groups read disjoint sets of eight TMEM columns.
  const int key = tid % 128;
  const int group = tid / 128;
  if (group * 8 < N) {
    bool valid = s.valid[key];
#pragma unroll 1
    for (int h = group * 8; h < N; h += 32) {
      uint32_t r[8];
      load8(base + h, r);
      CUTE_UNROLL
      for (int j = 0; j < 8; ++j)
        s.scores[h + j][key] = valid ? __uint_as_float(r[j]) * scale : -CUDART_INF_F;
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  }
  if constexpr (DedicatedScores) {
    // Only the score warps enter here. Barrier 0 belongs to the whole CTA.
    asm volatile("barrier.cta.sync 1, %0;" ::"n"(kScoreThreads) : "memory");
  } else {
    __syncthreads();
  }
}

// Assign one complete 16-key probability block to each lane, eight lanes
// per head. XOR the key group into the vector offset on both sides of the
// shared transpose to keep the float4 reads distributed across banks.
template <int H, class Storage, class Tile>
__device__ __forceinline__ void grouped_softmax(Storage& s, Tile& t, int slot = 0) {
  constexpr int C = 16;
  const int tid = threadIdx.x & 127;
  constexpr int width = 128 / C;
  const int lane = tid & (width - 1), col = lane * C;
#pragma unroll 1
  for (int h = tid / width; h < H; h += 128 / width) {
    float4 x[C / 4];
    float peak = -CUDART_INF_F;
    CUTE_UNROLL
    for (int i = 0; i < C / 4; ++i) {
      x[i] = *reinterpret_cast<const float4*>(&s.scores[h][(col + 4 * i) ^ ((col >> 3) & 12)]);
      peak = fmaxf(peak, fmaxf(fmaxf(x[i].x, x[i].y), fmaxf(x[i].z, x[i].w)));
    }
    // exp2 is monotone. Only exponentiate the block maximum once to
    // obtain its scale, keeping the FP32 denominator reduction unchanged.
    const float block_peak = peak;
    CUTE_UNROLL
    for (int delta = width / 2; delta; delta /= 2)
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, delta));
    float m = peak == -CUDART_INF_F ? 0.f : peak;
    const float maxw = exp2_fast(block_peak - m);
    float w[C], part[C / 4];
    CUTE_UNROLL
    for (int i = 0; i < C / 4; ++i) {
      auto lo = pair_op<PairOp::Sub>(x[i].x, x[i].y, m, m),
           hi = pair_op<PairOp::Sub>(x[i].z, x[i].w, m, m);
      float a = exp2_fast(lo.x), b = exp2_fast(lo.y), c = exp2_fast(hi.x), d = exp2_fast(hi.y);
      w[i * 4] = a;
      w[i * 4 + 1] = b;
      w[i * 4 + 2] = c;
      w[i * 4 + 3] = d;
      part[i] = (a + b) + (c + d);
    }

    __nv_fp8_e4m3 sf(maxw * (kFp4ProbabilityGain / 6.f));
    float inv = s.pv.inv_p[sf.__x];
    CUTE_UNROLL
    for (int i = 0; i < C; i += 2) {
      auto q = pair_op<PairOp::Mul>(w[i], w[i + 1], inv, inv);
      w[i] = q.x;
      w[i + 1] = q.y;
    }
    uint8_t* dst = t.prob[col / 64].at(h, (col % 64) / 2);
    *reinterpret_cast<uint2*>(dst) = make_uint2(fp4x8(w), fp4x8(w + 8));

    reinterpret_cast<uint8_t*>(&s.ps[slot][col / 64][4 * h])[col % 64 / 16] = sf.__x;
    // Preserve the FP32 reduction tree of the four-key lane schedule.
    // Exchange groups 64, 32, 16 keys apart, then add offsets 8 and 4.
    CUTE_UNROLL
    for (int step = width / 2; step; step /= 2) {
      CUTE_UNROLL
      for (int i = 0; i < C / 4; i += 2) {
        auto p2 =
            pair_op<PairOp::Add>(part[i], part[i + 1], __shfl_xor_sync(0xffffffff, part[i], step),
                                 __shfl_xor_sync(0xffffffff, part[i + 1], step));
        part[i] = p2.x;
        part[i + 1] = p2.y;
      }
    }
    float mass = (part[0] + part[2]) + (part[1] + part[3]);
    if (lane == 0) {
      t.alpha[h] = peak;
      t.beta[h] = mass;
    }
  }
  // Reuse the output factors as per-head scratch, then distribute
  // the online merge across the active heads before publishing PV.
  asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
  // Spread the narrow CTA's merge, QK, PV and transpose issue work
  // across distinct warp positions instead of always using warp 0.
  const int merge_tid = tid ^ 64;
  if (merge_tid < H) {
    const int head = merge_tid;
    float my_max = t.alpha[head], my_mass = t.beta[head];
    float prev = s.maximum[head], next = fmaxf(prev, my_max);
    float alpha = prev == next ? 1.f : exp2_fast(prev - next);
    float beta = my_max == next ? 1.f : exp2_fast(my_max - next);
    s.maximum[head] = next;
    s.mass[head] = s.mass[head] * alpha + my_mass * beta;
    t.alpha[head] = alpha;
    t.beta[head] = beta;
  }
}

template <int N, bool FP4PV, bool OneTile, bool DedicatedScores = false, class Storage, class Tile>
__device__ __forceinline__ void softmax(Storage& s, Tile& t) {
  int tid = int(threadIdx.x) - (DedicatedScores ? (N == 96 ? kScoreThreads : kThreads) : 0);
  int col = (tid % 32) * 4;
#pragma unroll 1
  for (int h = tid / 32; h < N; h += (DedicatedScores ? kScoreThreads : kThreads) / 32) {
    float4 x = *reinterpret_cast<float4*>(&s.scores[h][col]);
    float m = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
    asm("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(m) : "f"(m));
    // Guard empty tiles before subtracting the tile maximum. Both the
    // probability and the FP32 denominator must be zero in that case.
    float anchor = m;
    if (m == -CUDART_INF_F) m = 0.f;
    float a = exp2_fast(x.x - m), b = exp2_fast(x.y - m), c = exp2_fast(x.z - m),
          d = exp2_fast(x.w - m);
    if constexpr (FP4PV) {
      float peak = fmaxf(fmaxf(a, b), fmaxf(c, d));
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
      __nv_fp8_e4m3 sf(peak * (kFp4ProbabilityGain / 6.f));
      float r = s.pv.inv_p[sf.__x];
      uint16_t packed;
      asm("{ .reg .b8 lo,hi; cvt.rn.satfinite.e2m1x2.f32 lo, %2, %1; "
          "cvt.rn.satfinite.e2m1x2.f32 hi, %4, %3; mov.b16 %0, {lo,hi}; }"
          : "=h"(packed)
          : "f"(a * r), "f"(b * r), "f"(c * r), "f"(d * r));
      *reinterpret_cast<uint16_t*>(t.prob[col / 64].at(h, (col % 64) / 2)) = packed;
      if (col % 16 == 0) {
        reinterpret_cast<uint8_t*>(&s.pv.ps.at(col / 64, h))[col % 64 / 16] = sf.__x;
      }
    } else {
      auto* dst = t.prob[col / 32].at(h, col % 32);
      *reinterpret_cast<uint32_t*>(dst) = fp8x4(a * kFp8Max, b * kFp8Max, c * kFp8Max, d * kFp8Max);
    }
    float mass = (a + b) + (c + d);
    CUTE_UNROLL
    for (int delta = 16; delta; delta /= 2) mass += __shfl_xor_sync(0xffffffff, mass, delta);
    if (col == 0) {
      m = anchor;
      if constexpr (OneTile) {
        s.maximum[h] = m;
        s.mass[h] = mass;
      } else {
        float prev = s.maximum[h], next = fmaxf(prev, m);
        float alpha = prev == next ? 1.f : exp2_fast(prev - next),
              beta = m == next ? 1.f : exp2_fast(m - next);
        s.maximum[h] = next;
        s.mass[h] = s.mass[h] * alpha + mass * beta;
        t.alpha[h] = alpha;
        t.beta[h] = beta;
      }
    }
  }
}

// Preserve the FP32 rounding order of each original scalar update. The
// narrow ring rounds PV * beta first, then fuses the prior output * alpha.
// The wide schedule rounds the previous output * alpha first.
template <bool RingOrder = false>
__device__ __forceinline__ void update_scaled_pair(float* o, const uint32_t* r, uint64_t alpha,
                                                   uint64_t beta) {
  const uint64_t acc =
      __double_as_longlong(__hiloint2double(__float_as_int(o[1]), __float_as_int(o[0])));
  const uint64_t val = uint64_t(r[0]) | (uint64_t(r[1]) << 32);
  uint64_t result = RingOrder ? val : acc;
  // Early-clobber protects the input of the second instruction.
  asm("mul.rn.f32x2 %0, %0, %1; fma.rn.f32x2 %0, %2, %3, %0;"
      : "+&l"(result)
      : "l"(RingOrder ? beta : alpha), "l"(RingOrder ? acc : val), "l"(RingOrder ? alpha : beta));
  o[0] = __uint_as_float(uint32_t(result));
  o[1] = __uint_as_float(uint32_t(result >> 32));
}

template <bool RingOrder = false>
__device__ __forceinline__ void update_pair(float* o, const uint32_t* r, const float* alpha,
                                            const float* beta) {
  const auto a = *reinterpret_cast<const uint64_t*>(alpha);
  const auto b = *reinterpret_cast<const uint64_t*>(beta);
  update_scaled_pair<RingOrder>(o, r, a, b);
}

template <bool OneTile, int N, bool FP4PV>
__device__ __forceinline__ void update_output(Shared<N, FP4PV>& s, float (&o)[N]) {
  // Each of four warp groups reads a different 128-feature PV result.
  const uint32_t base = s.tmem;
  constexpr int stride = 8;
  CUTE_UNROLL
  for (int h = 0; h < N; h += stride) {
    uint32_t r[stride];
    load8(base + threadIdx.x / 128 * N + h, r);
    CUTE_UNROLL
    for (int j = 0; j < stride; ++j) {
      int i = h + j;
      if constexpr (OneTile)
        o[i] = __uint_as_float(r[j]);
      else if (j % 2 == 0) {
        update_pair(o + i, r + j, s.alpha + i, s.beta + i);
      }
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

// Permute the identity rows and undo the same permutation at the V
// stores. Bits 3 and 4 of the lane select the high two channel bits,
// spreading the scale stores across all 32 banks within each warp.
__device__ __forceinline__ int basis_row(int row) { return row ^ ((row & 24) << 2); }

__device__ __forceinline__ void init_basis(TransposeBasis& basis, int tid) {
  if (tid < 256) {
    const int row = tid / 2, half = tid % 2;
    *reinterpret_cast<uint4*>(basis.matrix.at(row, 16 * half)) = make_uint4(0, 0, 0, 0);
    // E4M3 1.0 selects the live rows. All other rows contribute zero.
    basis.sf[half][4 * (row % 32) + row / 32] = basis_row(row) / 64 == half ? 0x38383838u : 0;
  }
  __syncthreads();
  // Each byte encodes two columns. E2M1 1.0 is 0x2.
  if (tid < 128)
    *basis.matrix.at(tid, (basis_row(tid) % 64) / 2) = 2u << (4 * (basis_row(tid) & 1));
}

// The first transpose shares its K scales with the start of QK. The
// last warp issues slices 1..3 using the remaining six K blocks
// from QK, after all eight V warps release the previous TMEM slice.
__device__ __forceinline__ void issue_wide(Shared<96, true>& s, int f, uint32_t base) {
  if (cute::elect_one_sync()) {
    CUTE_UNROLL
    for (int z = 0; z < 2; ++z) {
      int atom = 2 * f + z;
      mma_fp4(s.pv.basis.matrix, s.k[atom], s.pv.basis.sf[z], s.ks.data[atom], base + 320,
              base + 504 + 4 * z, base + 448 + 4 * (atom - 2), false, z != 0, false);
    }
    commit(&s.pv_done[0]);
  }
}

// I * K^T transposes four 128-channel slices. Products of finite E2M1
// and E4M3 values are exact here. Each lane now owns one channel and
// four complete 16-key blocks, so scale reduction needs no shuffles.
template <bool Wide, class Storage>
__device__ __forceinline__ void repack_values(Storage& s, int iteration = 0) {
  const uint32_t base = s.tmem;
  const int tid = int(threadIdx.x) - (Wide ? 0 : 256), ch = basis_row(tid % 128), k = tid / 128;
  CUTE_UNROLL
  for (int f = 0; f < 4; ++f) {
    int slot = f & 1;
    if constexpr (Wide)
      wait(&s.pv_done[0], slot);
    else
      wait(&s.vready[slot], f / 2);
    uint32_t r[64];
    const uint32_t addr = base + (Wide ? 320 : 112 + slot * 128) + 64 * k + ((tid & 96) << 16);
#if __CUDA_ARCH__ == 1030
    float peaks[4];
#endif
    CUTE_UNROLL
    for (int g = 0; g < 4; g++) {
#if __CUDA_ARCH__ == 1030
      asm volatile(
          "tcgen05.ld.red.sync.aligned.32x32b.x16.max.abs.f32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
          : "=r"(r[g * 16 + 0]), "=r"(r[g * 16 + 1]), "=r"(r[g * 16 + 2]), "=r"(r[g * 16 + 3]),
            "=r"(r[g * 16 + 4]), "=r"(r[g * 16 + 5]), "=r"(r[g * 16 + 6]), "=r"(r[g * 16 + 7]),
            "=r"(r[g * 16 + 8]), "=r"(r[g * 16 + 9]), "=r"(r[g * 16 + 10]), "=r"(r[g * 16 + 11]),
            "=r"(r[g * 16 + 12]), "=r"(r[g * 16 + 13]), "=r"(r[g * 16 + 14]), "=r"(r[g * 16 + 15]),
            "=f"(peaks[g])
          : "r"(addr + 16 * g)
          : "memory");
#else
      // SM100 lacks the reducing load. Read the same FP32 fragment and
      // compute its per-lane absolute maximum after the load completes.
      auto* x = r + 16 * g;
      SM100_TMEM_LOAD_32dp32b16x::copy(addr + 16 * g, x[0], x[1], x[2], x[3], x[4], x[5], x[6],
                                       x[7], x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15]);
#endif
    }
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    if constexpr (Wide) {
      // Eight reader warps release the single transpose buffer to warp 15.
      // The next slice cannot complete until that warp observes all arrivals.
      // The last slice is protected by the CTA publish before PV.
      if (f < 3) {
        asm volatile("barrier.cta.arrive 3, 288;" ::: "memory");
      }
    } else {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(
                       uint32_t(__cvta_generic_to_shared(&s.vfree[slot])))
                   : "memory");
    }
    uint32_t sf = 0;
#if __CUDA_ARCH__ == 1030
    CUTE_UNROLL
    for (int p = 0; p < 2; ++p) {
      uint16_t q;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;"
          : "=h"(q)
          : "f"(peaks[p * 2 + 1] * (1.f / 6.f)), "f"(peaks[p * 2] * (1.f / 6.f)));
      sf |= uint32_t(q) << (16 * p);
    }
    // Fetch the four scale factors before converting any V pairs.
    float factors[4];
    if constexpr (Wide) {
      CUTE_UNROLL
      for (int j = 0; j < 4; j++) factors[j] = s.pv.inv_v[uint8_t(sf >> (8 * j))];
    }
#endif
    uint4 first_half;
    uint2 x;
    CUTE_UNROLL
    for (int g = 0; g < 4; ++g) {
      uint2 y;
#if __CUDA_ARCH__ == 1030
      // One of four 16-key groups multiplies pairs in FP32 and converts
      // directly to E2M1. Keep the other groups on the half2 path. In the
      // ring, slice zero also waits for the previous PV before storing V.
      // Scheduling the direct conversion earlier on that slice worked best
      // on SM103. See test_value_scale_pairs for the finite input domain.
      const int direct_group = Wide ? 0 : (f == 0 ? 1 : 3);
      if (g == direct_group) {
        float scale;
        if constexpr (Wide) {
          scale = factors[g];
        } else {
          scale = s.pv.inv_v_fp32[uint8_t(sf >> (8 * g))];
        }
        float scaled[16];
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2) {
          float u = __uint_as_float(r[16 * g + i]), v = __uint_as_float(r[16 * g + i + 1]);
          auto q = pair_op<PairOp::Mul>(u, v, scale, scale);
          scaled[i] = q.x;
          scaled[i + 1] = q.y;
        }
        y = make_uint2(fp4x8(scaled), fp4x8(scaled + 8));

      } else
#endif
      {
        __half2 pair[8];
        CUTE_UNROLL
        for (int i = 0; i < 8; i++) {
          pair[i] = __floats2half2_rn(__uint_as_float(r[16 * g + 2 * i]),
                                      __uint_as_float(r[16 * g + 2 * i + 1]));
        }
#if __CUDA_ARCH__ != 1030
        float peak = 0.f;
        CUTE_UNROLL
        for (int i = 0; i < 16; i++) peak = fmaxf(peak, fabsf(__uint_as_float(r[16 * g + i])));
        __nv_fp8_e4m3 sc(peak * (1.f / 6.f));
        sf |= uint32_t(sc.__x) << (g * 8);
#endif
        const uint8_t code = uint8_t(sf >> (8 * g));
        // Round the reciprocal before multiplying the pairs.
        __half2 scale;
        if constexpr (Wide) {
#if __CUDA_ARCH__ == 1030
          scale = __float2half2_rn(factors[g]);
#else
          scale = __float2half2_rn(s.pv.inv_v[code]);
#endif
        } else
          scale = s.pv.inv_v[code];
        uint32_t packed[8];
        CUTE_UNROLL
        for (int i = 0; i < 8; i++) {
          __half2_raw v = __hmul2(pair[i], scale);
          packed[i] = uint32_t(v.x) | (uint32_t(v.y) << 16);
        }
        y = make_uint2(pack_half8(packed), pack_half8(packed + 4));
      }
      if ((g & 1) == 0) {
        x = y;
      } else {
        const uint4 row = make_uint4(x.x, x.y, y.x, y.y);
        if constexpr (!Wide) {
          // Keep both packed 32-key halves in registers before waiting.
          // The preceding tile can still read V while we convert this slice.
          if (f == 0) {
            if (g == 1) {
              first_half = row;
              continue;
            }
            if (iteration) wait(&s.tile[(iteration - 1) % 3].pv[0], ((iteration - 1) / 3) & 1);
            *reinterpret_cast<uint4*>(s.pv.value[f][k].at(ch, 0)) = first_half;
          }
        }
        *reinterpret_cast<uint4*>(s.pv.value[f][k].at(ch, g / 2 * 16)) = row;
      }
    }
    s.pv.vs.at(2 * f + k, ch) = sf;
  }
}

// Each 128-thread group owns 64 keys. A lane reads one query head.
// Load the logits twice so the first pass needs only one 16-value
// fragment at a time. Retaining all 64 values spills on SM103.
__device__ __forceinline__ void wide_probabilities(Shared<96, true>& s, float scale) {
  const int tid = threadIdx.x - 256, h = tid & 127, side = tid / 128;
  const auto base = s.tmem + 64 * side + ((tid & 96) << 16);
  float peak = -CUDART_INF_F;

  if (h < 96) {
#if __CUDA_ARCH__ == 1030
    // With no holes and a monotone scale, issue all four signed maximum
    // reductions before the wait. Only the four maxima remain live.
    if ((s.wide.masks[2 * side] & s.wide.masks[2 * side + 1]) == 0xffffffffu && scale >= 0) {
      float blocks[4];
      CUTE_UNROLL
      for (int a = 0; a < 4; a++) {
        const uint32_t addr = base + 16 * a;
        uint32_t v[16];
        asm volatile(
            "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
            : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]),
              "=r"(v[7]), "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]),
              "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=f"(blocks[a])
            : "r"(addr)
            : "memory");
      }
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      CUTE_UNROLL
      for (int a = 0; a < 4; ++a) {
        float block = blocks[a] * scale;
        peak = fmaxf(peak, block);
        s.wide.block_peak[side][h][a] = block;
      }

    } else
#endif
    {
// A zero-filled hole can dominate negative logits. Mask in FP32 here
// and on SM100, which lacks the reducing TMEM load.
#pragma unroll 1
      for (int a = 0; a < 4; a++) {
        const uint32_t addr = base + 16 * a;
        uint32_t v[16];
        SM100_TMEM_LOAD_32dp32b16x::copy(addr, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8],
                                         v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        const uint16_t mask = s.wide.masks[side * 2 + a / 2] >> (16 * (a & 1));
        float block = -CUDART_INF_F;
        CUTE_UNROLL
        for (int i = 0; i < 16; i++)
          if (mask & (1 << i)) block = fmaxf(block, __uint_as_float(v[i]) * scale);
        peak = fmaxf(peak, block);
        s.wide.block_peak[side][h][a] = block;
      }
    }
    s.wide.peak[side][h] = peak;
  }
  // Six score warps exchange row maxima. Warp 11 needs both halves
  // to compute the online softmax factors while those warps quantize P.
  asm volatile("barrier.cta.sync 1, 224;" ::: "memory");
  if (h < 96) {
    peak = fmaxf(peak, s.wide.peak[1 - side][h]);
    float m = peak == -CUDART_INF_F ? 0.f : peak;
    // Round the four probability scales together. A group still uses the
    // original FP32 block maximum and the common 128-key row maximum.
    const float* peak4 = s.wide.block_peak[side][h];
    float factors[4];
    CUTE_UNROLL
    for (int i = 0; i < 4; i++) factors[i] = exp2_fast(peak4[i] - m) * (kFp4ProbabilityGain / 6.f);
    const uint32_t scales = fp8x4(factors[0], factors[1], factors[2], factors[3]);

#pragma unroll 1
    for (int pair = 0; pair < 2; ++pair) {
      // Two adjacent 16-key groups make one aligned 16-byte SW32 store.
      uint2 lo;
      CUTE_UNROLL
      for (int half = 0; half < 2; ++half) {
        const int a = 2 * pair + half;
        uint32_t v[16];
        SM100_TMEM_LOAD_32dp32b16x::copy(base + 16 * a, v[0], v[1], v[2], v[3], v[4], v[5], v[6],
                                         v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14],
                                         v[15]);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        const uint16_t mask = s.wide.masks[side * 2 + a / 2] >> (16 * (a & 1));
        float w[16];
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2) {
          auto x =
              pair_op<PairOp::Mul>(__uint_as_float(v[i]), __uint_as_float(v[i + 1]), scale, scale);
          auto z = pair_op<PairOp::Sub>(x.x, x.y, m, m);
          w[i] = exp2_fast(z.x);
          w[i + 1] = exp2_fast(z.y);
        }
        if (mask != 65535) {
          CUTE_UNROLL
          for (int i = 0; i < 16; i++)
            if (!(mask & (1 << i))) w[i] = 0.f;
        }
        const float inv = s.pv.inv_p[uint8_t(scales >> (8 * a))];
        float mass[4];
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 4) mass[i / 4] = (w[i] + w[i + 1]) + (w[i + 2] + w[i + 3]);
        // Pair sums in offsets 0/8 and 4/12 for the final two-lane merge.
        s.wide.partial[4 * side + a][h] = make_float4(mass[0], mass[2], mass[1], mass[3]);
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2) {
          auto p = pair_op<PairOp::Mul>(w[i], w[i + 1], inv, inv);
          w[i] = p.x;
          w[i + 1] = p.y;
        }
        const uint2 val = make_uint2(fp4x8(w), fp4x8(w + 8));
        if (half == 0)
          lo = val;
        else
          *reinterpret_cast<uint4*>(s.prob[side].at(h, 16 * pair)) =
              make_uint4(lo.x, lo.y, val.x, val.y);
      }
    }
    s.pv.ps.at(side, h) = scales;
  } else {
    CUTE_UNROLL
    for (int j = 0; j < 3; j++) {
      const int head = j * 32 + (tid & 31);
      float peak = fmaxf(s.wide.peak[0][head], s.wide.peak[1][head]);
      float prev = s.maximum[head], next = fmaxf(prev, peak);
      float alpha = prev == next ? 1.f : exp2_fast(prev - next);
      float beta = peak == next ? 1.f : exp2_fast(peak - next);
      s.maximum[head] = next;
      s.alpha[head] = alpha;
      s.beta[head] = beta;
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

// The first six V warps merge the denominator concurrently with PV and
// the gather. Reduce offsets 64, 32 and 16 within each lane, then 8
// and 4 across the pair, preserving the original FP32 addition tree.
__device__ __forceinline__ void merge_wide_mass(Shared<96, true>& s) {
  const int tid = threadIdx.x;
  if (tid < 192) {
    const int h = tid / 2;
    float2 pairs[8];
    CUTE_UNROLL
    for (int i = 0; i < 8; i++) pairs[i] = reinterpret_cast<const float2*>(s.wide.partial[i])[tid];
    CUTE_UNROLL
    for (int n = 4; n > 0; n /= 2) {
      CUTE_UNROLL
      for (int j = 0; j < n; j++)
        pairs[j] = pair_op<PairOp::Add>(pairs[j].x, pairs[j].y, pairs[j + n].x, pairs[j + n].y);
    }
    float halfmass = pairs[0].x + pairs[0].y;
    float mass = halfmass + __shfl_xor_sync(0xffffffff, halfmass, 1);
    if ((tid & 1) == 0) {
      // Keep the original multiply and FMA order across the handoff.
      s.mass[h] = __fmaf_rn(mass, s.beta[h], __fmul_rn(s.mass[h], s.alpha[h]));
    }
  }
}

template <bool FP4PV>
__device__ __forceinline__ float finish(const Params& p, int64_t row, float m, float mass,
                                        bool write_lse = true) {
  if (write_lse && p.lse) p.lse[row] = mass > 0.f ? (m + log2f(mass)) * kLn2 : -CUDART_INF_F;
  constexpr float gain = FP4PV ? kFp4ProbabilityGain : kFp8Max;
  return mass > 0.f ? 1.f / (gain * mass) : 0.f;
}

// Invert the two-slice assignment in update_stripes for both direct and
// split output. A lane writes the same channel of 48 consecutive heads,
// then the corresponding channel 128 positions later.
__device__ __forceinline__ int2 stripe_position(int tid, int i) {
  const int group = tid / 128;
  return make_int2((group % 2) * 48 + i % 48, (group / 2 * 2 + i / 48) * 128 + tid % 128);
}

template <bool FP4PV, int VParts, bool Stripes, bool Mixed, int N>
__device__ __forceinline__ void write_result(Shared<N, FP4PV>& s, const Params& p,
                                             const float (&o)[N], int first, int heads, int token,
                                             int split, int parts) {
  int tid = threadIdx.x;
  // Only the H96 dispatcher launches the 96-head specialization.
  static_assert(!Stripes || (FP4PV && N == 96 && VParts == 1));
  const int row_heads = Stripes ? N : p.heads;
  const int head_start = Stripes ? 0 : first;
  int64_t base = int64_t(token) * row_heads + head_start;
  if (parts == 1) {
    if (tid < heads) s.alpha[tid] = finish<FP4PV>(p, base + tid, s.maximum[tid], s.mass[tid]);
    __syncthreads();
    CUTE_UNROLL
    for (int h = 0; h < N; ++h) {
      if constexpr (Stripes) {
        const int2 pos = stripe_position(tid, h);
        p.out[(base + pos.x) * 512 + pos.y] = __float2bfloat16_rn(o[h] * s.alpha[pos.x]);
      } else if (h < heads && tid < kThreads)
        p.out[(base + h) * 512 + tid] = __float2bfloat16_rn(o[h] * s.alpha[h]);
    }
  } else {
    int64_t part =
        (int64_t(token - (Mixed ? p.prefix : 0)) * (Mixed ? 2 : p.splits) + split) * row_heads +
        head_start;
    if (tid < heads && (VParts == 1 || blockIdx.z == 0)) {
      p.maxima[part + tid] = s.maximum[tid];
      p.masses[part + tid] = s.mass[tid];
    }
    if (tid >= kThreads / VParts) return;
    const int dim = tid + (VParts == 1 ? 0 : int(blockIdx.z) * (512 / VParts));
    CUTE_UNROLL
    for (int h = 0; h < N; ++h) {
      if constexpr (Stripes) {
        const int2 pos = stripe_position(tid, h);
        p.partial[(part + pos.x) * 512 + pos.y] = __float2bfloat16_rn(o[h]);
      } else if (h < heads)
        p.partial[(part + h) * 512 + dim] = __float2bfloat16_rn(o[h]);
    }
  }
}

// Each of the four warp groups covers 48 heads and two consecutive
// 128-channel slices. The two slices share four alpha/beta pairs per
// iteration. Keeping 48 values per slice also matches the QK spill area.
__device__ __forceinline__ void update_stripes(Shared<96, true>& s, float (&o)[96]) {
  const int group = threadIdx.x / 128;
  const int first_head = (group % 2) * 48;
  const int first_slice = (group / 2) * 2;
  const uint32_t addr = s.tmem + 96 * first_slice + first_head + ((threadIdx.x & 96) << 16);
  CUTE_UNROLL
  for (int h = 0; h < 48; h += 4) {
    uint32_t r[2][4];
    CUTE_UNROLL
    for (int f = 0; f < 2; ++f)
      SM100_TMEM_LOAD_32dp32b4x::copy(addr + 96 * f + h, r[f][0], r[f][1], r[f][2], r[f][3]);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    uint64_t alpha[2], beta[2];
    asm("ld.shared.v2.b64 {%0,%1}, [%2];"
        : "=l"(alpha[0]), "=l"(alpha[1])
        : "r"(uint32_t(__cvta_generic_to_shared(s.alpha + first_head + h)))
        : "memory");
    asm("ld.shared.v2.b64 {%0,%1}, [%2];"
        : "=l"(beta[0]), "=l"(beta[1])
        : "r"(uint32_t(__cvta_generic_to_shared(s.beta + first_head + h)))
        : "memory");
    CUTE_UNROLL
    for (int j = 0; j < 2; ++j) {
      CUTE_UNROLL
      for (int f = 0; f < 2; ++f)
        update_scaled_pair(o + f * 48 + h + 2 * j, r[f] + 2 * j, alpha[j], beta[j]);
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
#endif

// In a mixed grid each full-wave row has one CTA. Two neighboring CTAs
// share each tail row, with only the tail occupying split workspace.
struct RowPlan {
  int token, split, parts;
};

template <bool Mixed>
__device__ __forceinline__ RowPlan row_plan(const Params& p) {
  const int bid = blockIdx.x;
  const int u = bid - p.prefix;
  const bool direct = u < 0;
  const int token = Mixed ? (direct ? bid : p.prefix + (u >> 1)) : bid;
  const int split = Mixed ? (direct ? 0 : (u & 1)) : int(blockIdx.y);
  const int parts = Mixed ? (direct ? 1 : 2) : p.splits;
  return {token, split, parts};
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
// Keep QK at [0,96) and all four PV slices at [96,480) across tiles.
// The remaining 32 columns hold two K and six Q scale slots.
constexpr int kWideOutput = 96;
constexpr int kWideKScales = kWideOutput + 4 * 96;
constexpr int kWideQScales = kWideKScales + 2 * 4;
static_assert(kWideQScales + 6 * 4 == 512);

__device__ __forceinline__ void wide_ld8_async(uint32_t addr, uint32_t (&r)[8]) {
  SM100_TMEM_LOAD_32dp32b8x::copy(addr, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}

__device__ __forceinline__ void wide_st8_async(uint32_t addr, const uint32_t (&r)[8]) {
  SM100_TMEM_STORE_32dp32b8x::copy(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], addr);
}

// Each warp processes three pairs of heads. The FP32 denominator
// reduction stays in the original 4-key lane and 32-lane warp order.
template <class Storage, class Tile>
__device__ __forceinline__ void online_wide_softmax(Storage& s, Tile& t, float2 (&maximum)[3],
                                                    float2 (&mass_state)[3], bool last) {
  const int tid = threadIdx.x, lane = tid & 31, group = tid / 128;
  const int col = (lane * 4) ^ ((lane >> 2) & 3);
  const auto* scores = reinterpret_cast<const float2(*)[128]>(t.scores);
  CUTE_UNROLL
  for (int i = 0; i < 3; ++i) {
    const int pair = 12 * group + ((tid / 32) & 3) + 4 * i;
    const int h = 2 * pair;
    float2 x[4];
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j) x[j] = scores[pair][col ^ j];
    float lo = fmaxf(fmaxf(x[0].x, x[1].x), fmaxf(x[2].x, x[3].x));
    float hi = fmaxf(fmaxf(x[0].y, x[1].y), fmaxf(x[2].y, x[3].y));
    asm("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(lo) : "f"(lo));
    asm("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(hi) : "f"(hi));
    const float2 prev = maximum[i];
    lo = fmaxf(prev.x, lo);
    hi = fmaxf(prev.y, hi);
    maximum[i] = make_float2(lo, hi);
    const float m0 = lo == -CUDART_INF_F ? 0.f : lo, m1 = hi == -CUDART_INF_F ? 0.f : hi;
    float2 w[4], q[4];
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j) {
      const auto d = pair_op<PairOp::Sub>(x[j].x, x[j].y, m0, m1);
      w[j] = make_float2(exp2_fast(d.x), exp2_fast(d.y));
      q[j] = pair_op<PairOp::Mul>(w[j].x, w[j].y, kFp8Max, kFp8Max);
    }
    auto& prob = s.prob[lane / 8];
    *reinterpret_cast<uint32_t*>(prob.at(h, (lane % 8) * 4)) =
        fp8x4(q[0].x, q[1].x, q[2].x, q[3].x);
    *reinterpret_cast<uint32_t*>(prob.at(h + 1, (lane % 8) * 4)) =
        fp8x4(q[0].y, q[1].y, q[2].y, q[3].y);
    auto a = pair_op<PairOp::Add>(w[0].x, w[0].y, w[1].x, w[1].y);
    auto b = pair_op<PairOp::Add>(w[2].x, w[2].y, w[3].x, w[3].y);
    auto mass = pair_op<PairOp::Add>(a.x, a.y, b.x, b.y);
    CUTE_UNROLL
    for (int delta = 16; delta; delta /= 2)
      mass = pair_op<PairOp::Add>(mass.x, mass.y, __shfl_xor_sync(0xffffffff, mass.x, delta),
                                  __shfl_xor_sync(0xffffffff, mass.y, delta));
    if (lane == 0) {
      const float ax = prev.x == lo ? 1.f : exp2_fast(prev.x - lo);
      const float ay = prev.y == hi ? 1.f : exp2_fast(prev.y - hi);
      if (last) *reinterpret_cast<float2*>(s.maximum + h) = make_float2(lo, hi);
      *reinterpret_cast<float2*>(s.alpha + h) = make_float2(ax, ay);
      const auto prior = mass_state[i];
      const auto updated =
          make_float2(__fmaf_rn(prior.x, ax, mass.x), __fmaf_rn(prior.y, ay, mass.y));
      mass_state[i] = updated;
      if (last) *reinterpret_cast<float2*>(s.mass + h) = updated;
    }
  }
}

__device__ __forceinline__ void load_wide_factors(const float* p, uint64_t* dst) {
  asm volatile("ld.shared.v2.b64 {%0,%1}, [%2];"
               : "=l"(dst[0]), "=l"(dst[1])
               : "r"(uint32_t(__cvta_generic_to_shared(p)))
               : "memory");
}

__device__ __forceinline__ void multiply_wide_pair(uint32_t* r, uint64_t alpha) {
  uint64_t x = uint64_t(r[0]) | (uint64_t(r[1]) << 32);
  asm("mul.rn.f32x2 %0, %0, %1;" : "+l"(x) : "l"(alpha));
  r[0] = uint32_t(x);
  r[1] = uint32_t(x >> 32);
}

// Own 24 heads across all four slices. A single factor load serves four
// independent TMEM transactions. Wait for stores only at the PV handoff.
template <class Storage>
__device__ __forceinline__ void correct_wide_output(Storage& s) {
  const int tid = threadIdx.x, group = tid / 128, lane = tid & 31, first = group * 24;
  const uint32_t base = s.tmem + kWideOutput + first + ((tid & 96) << 16);
  // Only this group's four score warps produce these factors.
  asm volatile("barrier.cta.sync %0, 128; tcgen05.fence::after_thread_sync;"
               :
               : "r"(1 + group)
               : "memory");
  const uint32_t changed = __ballot_sync(0xffffffff, lane < 24 && s.alpha[first + lane] != 1.f);
  CUTE_UNROLL
  for (int h = 0; h < 24; h += 8) {
    if (!(changed & (0xffu << h))) continue;
    uint32_t r[4][8];
    CUTE_UNROLL
    for (int f = 0; f < 4; ++f) wide_ld8_async(base + h + 96 * f, r[f]);
    uint64_t alpha[4];
    load_wide_factors(s.alpha + first + h, alpha);
    load_wide_factors(s.alpha + first + h + 4, alpha + 2);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    CUTE_UNROLL
    for (int f = 0; f < 4; ++f) {
      CUTE_UNROLL
      for (int j = 0; j < 8; j += 2) multiply_wide_pair(r[f] + j, alpha[j / 2]);
      wide_st8_async(base + h + 96 * f, r[f]);
    }
  }
  asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
}

template <class Storage>
__device__ __forceinline__ void write_wide_output(Storage& s, const Params& p, int token, int split,
                                                  bool empty) {
  const int tid = threadIdx.x;
  const int64_t row = (int64_t(token) * p.splits + split) * 96;
  const bool direct = p.splits == 1;
  if (direct) {
    if (tid < 96) s.alpha[tid] = finish<false>(p, row + tid, s.maximum[tid], s.mass[tid]);
  } else if (tid < 96) {
    p.maxima[row + tid] = s.maximum[tid];
    p.masses[row + tid] = s.mass[tid];
  }
  if (direct || empty) __syncthreads();
  if (tid >= kThreads) return;
  auto* out = (direct ? p.out : p.partial) + row * kValue + tid;
  // An empty split has no initialized PV data to read.
  if (empty) {
#pragma unroll 8
    for (int h = 0; h < 96; ++h) out[h * kValue] = __float2bfloat16_rn(0.f);
    return;
  }
  const uint32_t addr = s.tmem + kWideOutput + (tid / 128) * 96 + ((tid & 96) << 16);
#pragma unroll 1
  for (int h = 0; h < 96; h += 16) {
    uint32_t r[16];
    SM100_TMEM_LOAD_32dp32b16x::copy(addr + h, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
                                     r[9], r[10], r[11], r[12], r[13], r[14], r[15]);
    uint64_t alpha[8];
    if (direct) {
      CUTE_UNROLL
      for (int j = 0; j < 16; j += 4) load_wide_factors(s.alpha + h + j, alpha + j / 2);
    }
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (direct) {
      CUTE_UNROLL
      for (int j = 0; j < 16; j += 2) multiply_wide_pair(r + j, alpha[j / 2]);
    }
    CUTE_UNROLL
    for (int j = 0; j < 16; ++j) out[(h + j) * kValue] = __float2bfloat16_rn(__uint_as_float(r[j]));
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
#endif

template <int N, bool FP4PV, bool OneTile, int VParts = 1, bool Flat = false, bool Mixed = false>
__global__ void __launch_bounds__((decode_threads<N, FP4PV>(OneTile)))
    decode(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t storage[];
  auto& s = *reinterpret_cast<Shared<N, FP4PV>*>(storage);
  static_assert(N != 96 || FP4PV || OneTile);
  constexpr int kColumns = 4 * N + 72 <= 256 ? 256 : 512;
  static_assert(4 * N + 72 <= kColumns);
  static_assert(VParts == 1 || (N == 16 && FP4PV && OneTile && (VParts == 2 || VParts == 4)));
  int tid = threadIdx.x, first = VParts == 1 ? blockIdx.z * N : 0, heads = min(N, p.heads - first);
  const auto [token, split, parts] = row_plan<Mixed>(p);
  int length = p.lengths ? min(p.lengths[token], kTopK) : kTopK;
  // Keep 128-key tiles intact even when the split sizes are uneven.
  constexpr int tiles = kTopK / kKeys;

  int begin = (OneTile ? split : split * tiles / parts) * kKeys;
  int limit = (OneTile ? split + 1 : (split + 1) * tiles / parts) * kKeys;
  int end = min(limit, length);
  float o[N] = {};
  if constexpr (FP4PV) {
    init_probability_table(s.pv.inv_p, tid);
    if (N == 96 && !OneTile && tid < 128) {
      __nv_fp8_e4m3 vsf;
      vsf.__x = tid;
      s.pv.inv_v[tid] = tid > 0 && tid < 127 ? __frcp_rn(float(vsf)) : 0.f;
    }
    // Clear unused scale lanes once, before any warp can write P.
    if (tid < 256) s.pv.ps.data[tid / 128][tid % 128] = 0;
  }
  if constexpr (N == 96 && FP4PV && !OneTile) {
    // Wide FP4 reuses the first FP8 slice barrier for transpose completion.
    init_basis(s.pv.basis, tid);
    if (tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(
                       uint32_t(__cvta_generic_to_shared(&s.pv_done[tid])))
                   : "memory");

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
  }
  if (tid < N) {
    s.maximum[tid] = -CUDART_INF_F;
    s.mass[tid] = 0.f;
  }
  if (tid < 32) {
    if (tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(
                       uint32_t(__cvta_generic_to_shared(&s.done)))
                   : "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    cute::TMEM::Allocator1Sm allocator;
    allocator.allocate(kColumns, &s.tmem);
    allocator.release_allocation_lock();
  }
  constexpr bool wide_tile = N == 96 && FP4PV && !OneTile;
  constexpr bool dedicated_scores = wide_tile || decode_threads<N, FP4PV>(OneTile) > kThreads;
  constexpr int issuer_warp = wide_tile ? 10 : (dedicated_scores ? kThreads / 32 : 0);
  // The wide tile uses [0,128) for QK, [128,320) for parked O and
  // [320,448) for a V slice. K, Q and the identity occupy [448,472),
  // [472,504) and [504,512). PV then reuses [0,384) for its results
  // and [416,456) for V/P scales. Only Q and the identity persist.
  constexpr int a_scales = wide_tile ? 416 : 4 * N;
  constexpr int q_scales = a_scales + 32;
  constexpr int p_scales = wide_tile ? 448 : q_scales + 32;
  int pos = begin;
  bool live =
      tid < kThreads && pos < end && gather<false, Flat>(s, p, lookup<false>(p, pos, end, token));
  if (pos < end && tid < kThreads) {
    int64_t offset = (int64_t(token) * p.heads + first) * 576;
    if (p.q_fp8)
      quantize_q<wide_tile ? 128 : N, kThreads, N>(
          s, static_cast<const __nv_fp8_e4m3*>(p.q) + offset, heads);
    else
      quantize_q<wide_tile ? 128 : N, kThreads, N>(
          s, static_cast<const __nv_bfloat16*>(p.q) + offset, heads);
  }
  bool first_tile = true;
  while (pos < end) {
    const int next_index =
        OneTile || tid >= kThreads ? -1 : lookup<false>(p, pos + kKeys, end, token);

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    // An empty wide tile has zero probability mass. Preserve the
    // unconditional wide handoff without doing a CTA vote.
    if constexpr (FP4PV && !wide_tile) {
      if (!__syncthreads_or(live)) {
        pos += kKeys;
        if (tid < kThreads && pos < end) live = gather<false, Flat>(s, p, next_index);
        continue;
      }
    } else {
      __syncthreads();
    }
    if constexpr (wide_tile) {
      // Save the validity bits before the next gather overwrites them.
      if (tid < 128) {
        pack_key_scales(s, tid);
        uint32_t m = __ballot_sync(0xffffffff, s.valid[tid]);
        if ((tid & 31) == 0) s.wide.masks[tid / 32] = m;
      }
    } else if (tid < kThreads)
      stage_scales<false>(s);
    publish();
    const uint32_t base = s.tmem;
    if (tid / 32 == issuer_warp && cute::elect_one_sync()) {
      if constexpr (wide_tile) {
        // The first two K scales are consumed by both the transpose and QK.
        // After that, atom 2 can overwrite atom 0, and atom 3 can overwrite 1.
        CUTE_UNROLL
        for (int z = 0; z < 2; z++)
          mma_fp4(s.pv.basis.matrix, s.k[z], s.pv.basis.sf[z], s.ks.data[z], base + 320,
                  base + 504 + 4 * z, base + 448 + 4 * z, true, z != 0, first_tile);
        commit(&s.pv_done[0]);
        CUTE_UNROLL
        for (int a = 0; a < 8; a++) {
          // Stage K4..7 four atoms ahead. K2..3 reuse the K0..1
          // columns, so defer those copies until both reads have issued.
          if (a >= 2 && a < 4)
            stage_fp4_scales<128>(nullptr, s.ks.data[a], 0, base + 448 + 4 * (a - 2), false, true);
          if (a < 4)
            stage_fp4_scales<128>(nullptr, s.ks.data[a + 4], 0, base + 448 + 4 * (a + 2), false,
                                  true);
          mma_fp4(s.q[a], s.k[a], s.qs.data[a], s.ks.data[a], base, base + 472 + 4 * a,
                  base + 448 + 4 * (a < 2 ? a : a - 2), false, a != 0, first_tile);
        }
        CUTE_UNROLL
        for (int a = 8; a < 10; a++) mma_fp8<128, false>(&s.q[a].data[0][0], s.k[a], base, true);
      } else {
        CUTE_UNROLL
        for (int a = 0; a < 8; ++a)
          mma_fp4<N>(s.k[a], s.q[a], s.ks.data[a], s.qs.data[a], base, base + a_scales + 4 * a,
                     base + q_scales + 4 * a, OneTile || first_tile, a != 0);
        CUTE_UNROLL
        for (int a = 8; a < 10; a++) mma_fp8<N, false>(&s.k[a].data[0][0], s.q[a], base, true);
      }
      commit(&s.done);
    }

    // Park half of each lane's FP32 output in [128,320) during QK.
    if constexpr (wide_tile) {
      // The publish barrier above protects the preceding PV reads.
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const uint32_t addr = s.tmem + 128 + (tid / 128) * 48 + ((tid & 96) << 16);
      uint32_t r[48];
      CUTE_UNROLL
      for (int j = 0; j < 48; j++) r[j] = __float_as_uint(o[j]);
      SM100_TMEM_STORE_32dp32b32x::copy(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9],
                                        r[10], r[11], r[12], r[13], r[14], r[15], r[16], r[17],
                                        r[18], r[19], r[20], r[21], r[22], r[23], r[24], r[25],
                                        r[26], r[27], r[28], r[29], r[30], r[31], addr);
      SM100_TMEM_STORE_32dp32b16x::copy(r[32], r[33], r[34], r[35], r[36], r[37], r[38], r[39],
                                        r[40], r[41], r[42], r[43], r[44], r[45], r[46], r[47],
                                        addr + 32);
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    if constexpr (dedicated_scores) {
      // Wide tiles use eight V warps, six score warps, one warp for
      // online softmax factors and one for the remaining transposes.
      // The narrow tile uses four groups for V and two for scores.
      if (tid < (wide_tile ? 256 : kThreads)) {
        if constexpr (wide_tile) {
          repack_values<true>(s);
          // Every V reader has waited for transpose 3. Its issuer waited
          // for QK before issuing transpose 1, so neither MMA still reads
          // K. Score warps use the saved validity mask and TMEM, allowing
          // the V warps to refill their half without a CTA rendezvous.
          if (pos + kKeys < end) gather<false, Flat>(s, p, next_index);
        } else
          requantize_v<VParts>(s, s);
      } else {
        wait(&s.done, 0);
        if constexpr (wide_tile) {
          if (tid / 32 != 15) {
            wide_probabilities(s, p.scale_log2);
          } else {
            // The QK wait above makes the six remaining K scales available.
            // Each handoff matches the eight arrivals in repack_values.

            CUTE_UNROLL
            for (int f = 0; f < 3; ++f) {
              asm volatile("barrier.cta.sync 3, 288; tcgen05.fence::after_thread_sync;" ::
                               : "memory");
              issue_wide(s, f + 1, base);
            }
          }
        } else {
          read_scores<true>(s, p.scale_log2);
          softmax<N, FP4PV, OneTile, true>(s, s);
        }
      }
    } else {
      if constexpr (FP4PV)
        requantize_v<VParts>(s, s);
      else
        unpack_v<false>(s);
      wait(&s.done, 0);
      read_scores(s, p.scale_log2);
      // The current scores and V are now independent of K and the validity
      // mask. Refill their storage while softmax and PV consume this block.
      if constexpr (!OneTile) {
        pos += kKeys;
        if (tid < kThreads && pos < end) live = gather<false, Flat>(s, p, next_index);
      }
      softmax<N, FP4PV, OneTile>(s, s);
    }
    if constexpr (wide_tile) {
      const uint32_t addr = base + 128 + (tid / 128) * 48 + ((tid & 96) << 16);
      uint32_t r[48];
      SM100_TMEM_LOAD_32dp32b32x::copy(addr, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
                                       r[9], r[10], r[11], r[12], r[13], r[14], r[15], r[16], r[17],
                                       r[18], r[19], r[20], r[21], r[22], r[23], r[24], r[25],
                                       r[26], r[27], r[28], r[29], r[30], r[31]);
      SM100_TMEM_LOAD_32dp32b16x::copy(addr + 32, r[32], r[33], r[34], r[35], r[36], r[37], r[38],
                                       r[39], r[40], r[41], r[42], r[43], r[44], r[45], r[46],
                                       r[47]);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      CUTE_UNROLL
      for (int j = 0; j < 48; j++) o[j] = __uint_as_float(r[j]);
    }
    publish();
    if (tid / 32 == issuer_warp && cute::elect_one_sync()) {
      // Stage both P scales and the first V pair. For the remaining
      // slices, send the next pair of V scales two atoms ahead.
      if constexpr (wide_tile) {
        CUTE_UNROLL
        for (int a = 0; a < 2; a++) {
          stage_fp4_scales<N>(s.pv.vs.data[a], s.pv.ps.data[a], base + a_scales + 4 * a,
                              base + p_scales + 4 * a);
        }
      }
      CUTE_UNROLL
      for (int tile = 0; tile < 4 / VParts; ++tile) {
        if constexpr (FP4PV) {
          // Reuse the QK scale columns only after that MMA has retired.
          CUTE_UNROLL
          for (int a = 0; a < 2; ++a) {
            int atom = 2 * tile + a;
            if constexpr (wide_tile) {
              const int next = atom + 2;
              if (next < 8)
                stage_fp4_scales<N>(s.pv.vs.data[next], nullptr, base + a_scales + 4 * next, 0,
                                    true, false);
            }
            mma_fp4(s.pv.value[tile][a], s.prob[a], s.pv.vs.data[atom], s.pv.ps.data[a],
                    base + tile * N, base + a_scales + 4 * atom, base + p_scales + 4 * a,
                    !wide_tile && tile == 0, a != 0, !wide_tile);
          }
        } else {
          CUTE_UNROLL
          for (int a = 0; a < 4; ++a)
            mma_fp8<N, true>(&s.pv.v[tile][a][0][0], s.prob[a], base + tile * N, a != 0);
        }
      }
      commit(&s.done);
    }
    if constexpr (wide_tile) merge_wide_mass(s);
    if constexpr (dedicated_scores) {
      // The score warps fetch the remaining 64 keys after the PV launch.
      // Narrow CTAs still fetch the entire tile here.
      pos += kKeys;
      if ((!wide_tile || tid >= 256) && tid < kThreads && pos < end)
        live = gather<false, Flat>(s, p, next_index);
    }
    // Wide FP4 factors were published before PV. The denominator update
    // is not consumed until the next tile's CTA sync or the final store.
    wait(&s.done, 1);
    if constexpr (wide_tile) {
      update_stripes(s, o);
    } else if (tid < kThreads / VParts) {
      update_output<OneTile>(s, o);
    }
    first_tile = false;
    if constexpr (OneTile) break;
  }
  // Permit the reducer to start its prologue while we drain the output.
  // Every CTA signals, including empty splits and direct rows in a mixed grid.
  if (p.splits > 1) cudaTriggerProgrammaticLaunchCompletion();
  // All output warp groups must finish their final TMEM loads before free.
  __syncthreads();
  if (tid < 32) cute::TMEM::Allocator1Sm().free(s.tmem, kColumns);
  write_result<FP4PV, VParts, wide_tile, Mixed>(s, p, o, first, heads, token, split, parts);
#endif
}

template <bool FP4PV, int Splits>
__global__ void combine(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const int lane = threadIdx.x % 32;
  const int tid = Splits == 16 ? blockIdx.z * 32 + lane : threadIdx.x;
  const int64_t row = int64_t(blockIdx.x + p.prefix) * p.heads + blockIdx.y;
  const int64_t base = int64_t(blockIdx.x) * p.splits * p.heads + blockIdx.y;
  // At 16 splits, use four independent one-warp CTAs per head to hide
  // the numerator loads. For smaller splits each of four warps in
  // the CTA computes its own weights. Only thread zero writes the LSE.
  struct alignas(8) Quad {
    __nv_bfloat162 lo, hi;
  };
  Quad partial[Splits];

  // A programmatic launch may precede visibility of the partials and stats.
  cudaGridDependencySynchronize();
  CUTE_UNROLL
  for (int i = 0; i < Splits; ++i)
    partial[i] = reinterpret_cast<const Quad*>(p.partial)[(base + i * p.heads) * 128 + tid];
  int64_t src = base + lane * p.heads;
  float m = lane < Splits ? p.maxima[src] : -CUDART_INF_F;
  float mass = lane < Splits ? p.masses[src] : 0.f;
  float best = m;
  // Skip leading additions of zero. Pad 3 and 6 to the next power
  // of two, retaining the same reduction tree for lane zero.
  constexpr int half_width = Splits <= 2 ? 1 : Splits <= 4 ? 2 : Splits <= 8 ? 4 : 8;
  asm("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(best) : "f"(m));
  float weight = mass > 0.f ? exp2_fast(m - best) : 0.f;
  mass *= weight;
  CUTE_UNROLL
  for (int d = half_width; d; d /= 2) mass += __shfl_xor_sync(0xffffffff, mass, d);
  float inv = finish<FP4PV>(p, row, best, mass, tid == 0);
  inv = __shfl_sync(0xffffffff, inv, 0);
  float4 o = {};
  CUTE_UNROLL
  for (int i = 0; i < Splits; ++i) {
    const float2 lo = __bfloat1622float2(partial[i].lo);
    const float2 hi = __bfloat1622float2(partial[i].hi);
    const float4 v = make_float4(lo.x, lo.y, hi.x, hi.y);

    float w = __shfl_sync(0xffffffff, weight, i);
    o.x += v.x * w;
    o.y += v.y * w;
    o.z += v.z * w;
    o.w += v.w * w;
  }
  if constexpr (FP4PV && Splits != 16) {
    auto* dst = reinterpret_cast<Quad*>(p.out + row * 512);
    dst[tid] = Quad{__floats2bfloat162_rn(o.x * inv, o.y * inv),
                    __floats2bfloat162_rn(o.z * inv, o.w * inv)};
  } else {
    auto* dst = reinterpret_cast<__nv_bfloat162*>(p.out + row * 512 + tid * 4);
    dst[0] = __floats2bfloat162_rn(o.x * inv, o.y * inv);
    dst[1] = __floats2bfloat162_rn(o.z * inv, o.w * inv);
  }
#endif
}

// Each K slot owns its input scales, mask, probabilities and MMA events.
// In the FP8 ring, pv[f] also releases the corresponding 16 KiB V slice.
struct alignas(256) RingTile {
  Atom<128> k[10];
  alignas(128) uint8_t raw_scales[128][32];
  // Once QK retires the scale storage can hold eight heads of logits.
  union {
    Scales ks;
    float logits[8][128];
  };
  int valid[128];
  Atom<16> prob[4];
  float alpha[16], beta[16];
  uint64_t scores, pv[4];
};

struct alignas(1024) PackedRing {
  TransposeBasis basis;
  uint64_t vready[2], vfree[2];
  struct {
    Atom<128> value[4][2];
    Scales vs;
    float inv_p[128];
    __half2 inv_v[128];
    float inv_v_fp32[128];
  } pv;
  RingTile tile[3];
  Atom<16> q[10];
  Scales qs;
  float maximum[16], mass[16];
  alignas(16) float scores[16][128];
  alignas(128) uint32_t ps[3][2][128];

  uint32_t tmem;
};
static_assert(sizeof(PackedRing) <= 227 * 1024);

struct alignas(1024) Ring {
  uint8_t v[4][4][32][128];
  struct {
    uint64_t ready, readers_done, p_ready, v_ready[4], output_done;
  } sync[3];
  RingTile tile[3];
  Atom<16> q[10];
  // The first QK copies Q scales into persistent TMEM columns.
  union {
    Scales qs;
    float scores[8][128];
  };
  float maximum[16], mass[16];

  uint32_t tmem;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void init_bar(uint64_t* bar) {
  asm volatile(
      "mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(uint32_t(__cvta_generic_to_shared(bar)))
      : "memory");
}
template <int Threads>
__device__ __forceinline__ void init_count(uint64_t* bar) {
  asm volatile(
      "mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(uint32_t(__cvta_generic_to_shared(bar))),
      "n"(Threads)
      : "memory");
}

__device__ __forceinline__ void arrive_count(uint64_t* bar) {
  asm volatile(
      "mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(uint32_t(__cvta_generic_to_shared(bar)))
      : "memory");
}

template <int Id, int Threads = 128>
__device__ __forceinline__ void rendezvous() {
  asm volatile("barrier.cta.sync %0, %1;" ::"n"(Id), "n"(Threads) : "memory");
}

// Fetch the four indices needed by this lane while the previous tile
// is still in flight. Mask by length before dereferencing the index row.
__device__ __forceinline__ void ring_indices(int (&ids)[4], const Params& p, int token, int pos,
                                             int end, int tid = threadIdx.x) {
  const auto* row = p.indices + int64_t(token) * p.index_stride;
  CUTE_UNROLL
  for (int i = 0; i < 4; ++i) {
    const int j = pos + gather_row<true>(tid) + 32 * i;
    ids[i] = -1;
    if (j < end) asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(ids[i]) : "l"(row + j));
  }
}

template <bool FP4PV, bool Flat = false, class Tile>
__device__ __forceinline__ void ring_copy(Tile& t, const Params& p, const int (&ids)[4]) {
  // Each half warp writes one 32-byte atom for eight keys.
  int tid = threadIdx.x & 127, lane = (tid & 1) | ((tid >> 3) & 2);
  CUTE_UNROLL
  for (int i = 0; i < 4; i++) {
    int row = gather_row<true>(tid) + i * 32;
    int id = ids[i];
    bool valid = id >= 0 && id < p.capacity;
    if (lane == 0) t.valid[row] = valid;
    int slot = valid ? id : 0;
    int64_t offset = int64_t(slot) * 352;
    if (!Flat && p.page_size) {
      int page = slot / p.page_size;
      offset = int64_t(page) * p.page_stride + int64_t(slot - page * p.page_size) * 352;
    }
    auto* src = p.kv + offset;
    CUTE_UNROLL
    for (int j = 0; j < 5; j++)
      copy16<true>(t.k[2 * j + lane / 2].at(row, (lane % 2) * 16), src + j * 64 + lane * 16, valid);
    if (lane < 2) {
      copy16<true>(scale_sector<FP4PV>(t.raw_scales, row, lane), src + 320 + 16 * lane, valid);
    }
    if (i % 2) asm volatile("cp.async.commit_group;" ::: "memory");
  }
}

template <class Tile>
__device__ __forceinline__ void ring_swizzle(Tile& t) {
  const int tid = threadIdx.x & 127;
  const int row = (tid & 7) + ((tid & 24) << 2) + ((tid >> 5) << 3);
  const auto* sf = reinterpret_cast<const uint32_t*>(t.raw_scales[row]);
  CUTE_UNROLL
  for (int i = 0; i < 2; i++) {
    uint32_t r0 = sf[i], r1 = sf[i + 2], r2 = sf[i + 4], r3 = sf[i + 6];
    uint32_t u = __byte_perm(r0, r1, 0x5140), v = __byte_perm(r2, r3, 0x5140);
    uint32_t w = __byte_perm(r0, r1, 0x7362), z = __byte_perm(r2, r3, 0x7362);
    t.ks.at(i * 4, row) = __byte_perm(u, v, 0x5410);
    t.ks.at(i * 4 + 1, row) = __byte_perm(u, v, 0x7632);
    t.ks.at(i * 4 + 2, row) = __byte_perm(w, z, 0x5410);
    t.ks.at(i * 4 + 3, row) = __byte_perm(w, z, 0x7632);
  }
}

// The four 16 KiB slices have independent producers. Read packed K
// before waiting for the previous PV to release this slice.
template <int Threads, bool PreloadV>
__device__ __forceinline__ void ring_unpack(Ring& s, RingTile& t, int b, int f) {
  const int tid = (threadIdx.x - 384) % Threads;
  const int lane = tid & 3;
  if constexpr (PreloadV) {
    // For an unsplit H12 row, expand two 16-key batches before the wait.
    // Further preloading raises register pressure and slows down split rows.
    static_assert(Threads == 64);
    uint4 values[2][2];
    CUTE_UNROLL
    for (int row0 = 0; row0 < 32; row0 += Threads / 4) {
      const int row = row0 + ((tid >> 2) ^ (tid & 4));
      uint16_t scales = *reinterpret_cast<const uint16_t*>(&t.raw_scales[row][8 * lane + 2 * f]);
      CUTE_UNROLL
      for (int i = 0; i < 2; ++i) {
        uint2 codes = *reinterpret_cast<const uint2*>(t.k[2 * f + i].at(row, lane * 8));
        uint32_t scale = __byte_perm(scales, 0, 0x1111u * i);
        uint2 lo = expand8<true>(codes.x, scale), hi = expand8<true>(codes.y, scale);
        values[row0 / 16][i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
      }
    }
    if (b) wait(&s.tile[(b - 1) % 3].pv[f], ((b - 1) / 3) & 1);
    CUTE_UNROLL
    for (int j = 0; j < 2; j++) {
      const int row = j * 16 + ((tid >> 2) ^ (tid & 4));
      CUTE_UNROLL
      for (int i = 0; i < 2; i++) {
        const int byte = ((i * 4 + lane) ^ (row % 8)) * 16;
        *reinterpret_cast<uint4*>(&s.v[f][row / 32][row % 32][byte]) = values[j][i];
      }
    }
  }
  CUTE_UNROLL
  for (int row0 = PreloadV ? 32 : 0; row0 < 128; row0 += Threads / 4) {
    const int row = row0 + ((tid >> 2) ^ (tid & 4));
    uint16_t scales = *reinterpret_cast<const uint16_t*>(&t.raw_scales[row][8 * lane + 2 * f]);
    CUTE_UNROLL
    for (int i = 0; i < 2; ++i) {
      uint2 codes = *reinterpret_cast<const uint2*>(t.k[2 * f + i].at(row, lane * 8));
      uint32_t scale = __byte_perm(scales, 0, 0x1111u * i);
      uint2 lo = expand8<true>(codes.x, scale), hi = expand8<true>(codes.y, scale);
      const int byte = ((i * 4 + lane) ^ (row % 8)) * 16;
      // Each PV completion also serves as its slice's v_free event.
      if (b && row0 == 0 && i == 0) wait(&s.tile[(b - 1) % 3].pv[f], ((b - 1) / 3) & 1);
      *reinterpret_cast<uint4*>(&s.v[f][row / 32][row % 32][byte]) =
          make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
  }
}

// Two warp groups read eight heads each from TMEM. Transpose through
// retired scale storage so one warp reduces all 128 keys for a head.
template <int H>
__device__ __forceinline__ void ring_softmax(Ring& s, RingTile& t, uint32_t addr, float scale,
                                             float2& peaks, float2& masses, bool last) {
  int tid = threadIdx.x - 128, key = tid % 128, warp = tid / 32, col = (tid % 32) * 4;
  {
    int h = tid / 128 * 8;
    uint32_t r[8];
    load8(addr + h, r);
    bool valid = t.valid[key];
    CUTE_UNROLL
    for (int j = 0; j < 8; j += 2) {
      auto pair = apply_mask(r[j], r[j + 1], scale, valid);
      (h ? t.logits[j][key] : s.scores[j][key]) = pair.x;
      (h ? t.logits[j + 1][key] : s.scores[j + 1][key]) = pair.y;
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  }
  rendezvous<2, 256>();
  // A warp reduces h and h+8 together. Keep both online states across
  // tiles and publish the final maximum and denominator only once.
  const int h = warp;
  float4 x = *reinterpret_cast<float4*>(&s.scores[h][col]);
  float4 y = h + 8 < H ? *reinterpret_cast<float4*>(&t.logits[h][col]) : make_float4(0, 0, 0, 0);
  const float old = peaks.x, old2 = peaks.y;
  float m = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
  float n = fmaxf(fmaxf(y.x, y.y), fmaxf(y.z, y.w));
  asm("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(m) : "f"(m));
  asm("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(n) : "f"(n));
  const float best = fmaxf(old, m), best2 = fmaxf(old2, n);
  m = best == -CUDART_INF_F ? 0.f : best;
  n = best2 == -CUDART_INF_F ? 0.f : best2;
  float2 w[4], q[4];
  CUTE_UNROLL
  for (int j = 0; j < 4; j++) {
    const auto d = pair_op<PairOp::Sub>(reinterpret_cast<float*>(&x)[j],
                                        reinterpret_cast<float*>(&y)[j], m, n);
    w[j] = make_float2(exp2_fast(d.x), exp2_fast(d.y));
    q[j] = pair_op<PairOp::Mul>(w[j].x, w[j].y, kFp8Max, kFp8Max);
  }
  *reinterpret_cast<uint32_t*>(t.prob[col / 32].at(h, col % 32)) =
      fp8x4(q[0].x, q[1].x, q[2].x, q[3].x);
  if (h + 8 < H)
    *reinterpret_cast<uint32_t*>(t.prob[col / 32].at(h + 8, col % 32)) =
        fp8x4(q[0].y, q[1].y, q[2].y, q[3].y);
  auto a = pair_op<PairOp::Add>(w[0].x, w[0].y, w[1].x, w[1].y);
  auto b = pair_op<PairOp::Add>(w[2].x, w[2].y, w[3].x, w[3].y);
  auto mass = pair_op<PairOp::Add>(a.x, a.y, b.x, b.y);
  CUTE_UNROLL
  for (int i = 16; i; i /= 2)
    mass = pair_op<PairOp::Add>(mass.x, mass.y, __shfl_xor_sync(0xffffffff, mass.x, i),
                                __shfl_xor_sync(0xffffffff, mass.y, i));
  peaks = make_float2(best, best2);
  if (!col) {
    float alpha = old == best ? 1.f : exp2_fast(old - best);
    masses.x = __fmaf_rn(masses.x, alpha, mass.x);
    if (last) {
      s.maximum[h] = best;
      s.mass[h] = masses.x;
    }
    t.alpha[h] = alpha;
    if (h + 8 < H) {
      float alpha2 = old2 == best2 ? 1.f : exp2_fast(old2 - best2);
      masses.y = __fmaf_rn(masses.y, alpha2, mass.y);
      if (last) {
        s.maximum[h + 8] = best2;
        s.mass[h + 8] = masses.y;
      }
      t.alpha[h + 8] = alpha2;
    }
  }
}

// The two output groups each own two slices. Only changed head groups
// require a TMEM round trip. The first PV initializes O, including holes.
template <int H>
__device__ __forceinline__ void correct_ring_output(Ring& s, RingTile& t, int f) {
  const int lane = threadIdx.x & 31;
  // Each group owns slices f and f+2. All four warps see the same mask.
  // Queue both slices for every dirty quartet before the single load wait.
  const unsigned dirty_mask = __ballot_sync(0xffffffff, lane < H && t.alpha[lane] != 1.f);
  if (!dirty_mask) return;
  const uint32_t base = s.tmem + 48 + 16 * f + ((threadIdx.x & 96) << 16);
  uint32_t r[H / 4][2][4];
  CUTE_UNROLL
  for (int i = 0; i < H / 4; ++i) {
    if (!(dirty_mask & (15u << (4 * i)))) continue;
    CUTE_UNROLL
    for (int g = 0; g < 2; ++g)
      SM100_TMEM_LOAD_32dp32b4x::copy(base + 4 * i + 32 * g, r[i][g][0], r[i][g][1], r[i][g][2],
                                      r[i][g][3]);
  }
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  CUTE_UNROLL
  for (int i = 0; i < H / 4; ++i) {
    if (!(dirty_mask & (15u << (4 * i)))) continue;
    uint64_t factors[2];
    load_wide_factors(t.alpha + 4 * i, factors);
    CUTE_UNROLL
    for (int g = 0; g < 2; ++g) {
      CUTE_UNROLL
      for (int j = 0; j < 2; ++j) multiply_wide_pair(r[i][g] + 2 * j, factors[j]);
      SM100_TMEM_STORE_32dp32b4x::copy(r[i][g][0], r[i][g][1], r[i][g][2], r[i][g][3],
                                       base + 4 * i + 32 * g);
    }
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;" ::"r"(5 + f) : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

template <int H>
__device__ __forceinline__ void ring_p4(PackedRing& s, RingTile& t, int slot, float scale) {
  const uint32_t base = s.tmem;
  const int tid = threadIdx.x & 127;
  bool valid = t.valid[tid];
  // Fetch both eight-head halves together and only publish live heads.
  const uint32_t addr = base + slot * 16 + ((threadIdx.x & 96) << 16);
  uint32_t r[16];
  SM100_TMEM_LOAD_32dp32b16x::copy(addr, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9],
                                   r[10], r[11], r[12], r[13], r[14], r[15]);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  CUTE_UNROLL
  for (int j = 0; j < H; j += 2) {
    auto pair = apply_mask(r[j], r[j + 1], scale, valid);
    s.scores[j][tid ^ ((tid >> 3) & 12)] = pair.x;
    s.scores[j + 1][tid ^ ((tid >> 3) & 12)] = pair.y;
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  rendezvous<2>();
  grouped_softmax<H>(s, t, slot);
}

template <int H>
__device__ __forceinline__ void ring_update(PackedRing& s, int b, float (&o)[4][16]) {
  auto& t = s.tile[b % 3];
  wait(&t.pv[0], (b / 3) & 1);
  // Keep the load address on this side of the PV wait. On SM103,
  // computing it ahead of the wait spills it across the retry loop.
  uint32_t base;
  asm volatile("mov.u32 %0, %1;" : "=r"(base) : "r"(s.tmem));
  if constexpr (H == 12) {
    // For each group of four live heads, load the four channel slices
    // together. Reuse a single pair of factors across all four slices.
    CUTE_UNROLL
    for (int h = 0; h < H; h += 4) {
      uint32_t r[4][4];
      CUTE_UNROLL
      for (int f = 0; f < 4; ++f) {
        uint32_t addr = base + 48 + 16 * f + h + ((threadIdx.x & 96) << 16);
        SM100_TMEM_LOAD_32dp32b4x::copy(addr, r[f][0], r[f][1], r[f][2], r[f][3]);
      }
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      CUTE_UNROLL
      for (int i = 0; i < 4; i += 2) {
        auto alpha = *reinterpret_cast<const uint64_t*>(t.alpha + h + i);
        auto beta = *reinterpret_cast<const uint64_t*>(t.beta + h + i);
        CUTE_UNROLL
        for (int f = 0; f < 4; ++f) update_scaled_pair<true>(o[f] + h + i, r[f] + i, alpha, beta);
      }
    }
  } else {
    CUTE_UNROLL
    for (int f = 0; f < 4; f++) {
      uint32_t r[16];
      SM100_TMEM_LOAD_32dp32b16x::copy(base + 48 + 16 * f + ((threadIdx.x & 96) << 16), r[0], r[1],
                                       r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11],
                                       r[12], r[13], r[14], r[15]);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      CUTE_UNROLL
      for (int i = 0; i < H; i += 2) update_pair<true>(o[f] + i, r + i, t.alpha + i, t.beta + i);
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

// IDs 3..5 publish K and its scales to the QK and transpose issuers.
// Four loader warps arrive. Each issuer waits, then commits to its own
// completion barrier for the score or V consumers.
// IDs 6..8 publish the validity mask to P, with
// the preceding output group joining on reuse to protect alpha and beta.
// IDs 9..11 join 4 P, 8 V, 4 output and 1 PV issuer warp. The output
// group releases the preceding TMEM result before the next PV writes it.
// IDs 12..14 let the loader refill K.
// IDs 1, 2 and 15 synchronize the output, score and load groups.
// The FP8 ring counts arrivals from the threads that own each resource.
// The 128 K loaders notify P and V. All P and V readers release the K slot.
// Output readers release P and its correction factors after PV retires.
template <bool Producer, int Threads>
__device__ __forceinline__ void stage_bar(int id) {
  if constexpr (Producer)
    asm volatile("barrier.cta.arrive %0, %1;" ::"r"(id), "n"(Threads) : "memory");
  else
    asm volatile("barrier.cta.sync %0, %1;" ::"r"(id), "n"(Threads) : "memory");
}
#endif

// Both rings place the three score tiles in TMEM [0,48).
// FP4 uses [48,112) for PV and [112,368) for two 128x128 V tiles.
// Q, K, identity, V, P and the transpose issuer's private K scales start
// at columns 368, 400, 432, 440, 472 and 480, ending at 512.
// FP8 keeps O in [48,112), K scales in [240,336) and Q scales in [336,368).
// The first group gathers K, then two groups reduce scores. Long splits
// dedicate one extra warp to QK after the output groups. Each V slice
// uses one or two warps. The final two groups correct O, issue PV and
// write the result once per split. Only setup and teardown span the CTA.
template <bool Prefetch, int H, int Tiles = 0, bool FP4PV = false, bool Mixed = false,
          bool PreloadV = false>
__global__ void __launch_bounds__((FP4PV ? 736 : (Prefetch ? 928 : 768)))
    ring_decode(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t storage[];
  static_assert(!FP4PV || Prefetch);
  constexpr int v_threads = Prefetch ? 64 : 32;
  constexpr int output_begin = 384 + 4 * v_threads;
  using Storage = std::conditional_t<FP4PV, PackedRing, Ring>;
  auto& s = *reinterpret_cast<Storage*>(storage);
  const int tid = threadIdx.x;
  const auto [token, split, parts] = row_plan<Mixed>(p);

  const int length = p.lengths ? max(0, min(p.lengths[token], kTopK)) : kTopK;
  constexpr int tiles = kTopK / kKeys;
  const int begin = (split * tiles / parts) * kKeys;
  const int limit = ((split + 1) * tiles / parts) * kKeys;
  const int count = (max(0, min(limit, length) - begin) + kKeys - 1) / kKeys;
  if constexpr (FP4PV) {
    // Fill both halves of each identity row once, then publish with Q.
    if (tid >= 480) {
      const int i = tid - 480, row = i / 2, half = i % 2;
      const int ch = basis_row(row);
      const int word = (ch % 64) / 8 - 4 * half;
      const unsigned int one = 2u << (4 * (ch & 7));
      *reinterpret_cast<uint4*>(s.basis.matrix.at(row, 16 * half)) = make_uint4(
          word == 0 ? one : 0, word == 1 ? one : 0, word == 2 ? one : 0, word == 3 ? one : 0);
      s.basis.sf[half][4 * (row % 32) + row / 32] = ch / 64 == half ? 0x38383838u : 0;
    }
    if (tid < 2) {
      init_bar(&s.vready[tid]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 256;" ::"r"(
                       uint32_t(__cvta_generic_to_shared(&s.vfree[tid])))
                   : "memory");
    }
    if (tid >= 608) {
      const int j = tid - 608;
      init_probability_table(s.pv.inv_p, j);
      s.pv.inv_v[j] = __float2half2_rn(s.pv.inv_p[j] * (1.f / kFp4ProbabilityGain));
#if __CUDA_ARCH__ == 1030
      __nv_fp8_e4m3 vsf;
      vsf.__x = j;
      s.pv.inv_v_fp32[j] = j > 0 && j < 127 ? __frcp_rn(float(vsf)) : 0.f;
#endif
    }
    for (int j = tid; j < 768; j += 736) s.ps[j / 256][j / 128 % 2][j % 128] = 0;
  }
  if (tid < H) {
    s.maximum[tid] = -CUDART_INF_F;
    s.mass[tid] = 0;
  }
  if (tid < 3) {
    auto& t = s.tile[tid];
    if constexpr (!FP4PV) {
      init_count<128>(&s.sync[tid].ready);
      init_count<256 + 4 * v_threads>(&s.sync[tid].readers_done);
      init_count<256>(&s.sync[tid].p_ready);
      for (int f = 0; f < 4; ++f) init_count<v_threads>(&s.sync[tid].v_ready[f]);
      init_count<256>(&s.sync[tid].output_done);
    }
    init_bar(&t.scores);
    for (int i = 0; i < (FP4PV ? 1 : 4); ++i) init_bar(&t.pv[i]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (tid >= 128 && tid < 160) {
    cute::TMEM::Allocator1Sm allocator;
    allocator.allocate(512, &s.tmem);
    allocator.release_allocation_lock();
  }
  int ids[4];
  const int end = min(length, limit);
  if (tid < 128) {
    if (count) {
      ring_indices(ids, p, token, begin, end);
      ring_copy<FP4PV>(s.tile[0], p, ids);
      ring_indices(ids, p, token, begin + kKeys, end);
    }
  } else if (count) {
    int64_t off = int64_t(token) * p.heads * 576;
    if (p.q_fp8)
      quantize_q<16, FP4PV ? 608 : output_begin + (Prefetch ? 160 : 128)>(
          s, static_cast<const __nv_fp8_e4m3*>(p.q) + off, p.heads, tid - 128);
    else
      quantize_q<16, FP4PV ? 608 : output_begin + (Prefetch ? 160 : 128)>(
          s, static_cast<const __nv_bfloat16*>(p.q) + off, p.heads, tid - 128);
  }
  publish();
  const uint32_t base = s.tmem;
  if (tid < 128) {
    const bool issue = !FP4PV && !Prefetch && tid < 32 && cute::elect_one_sync();
    CUTE_UNROLL
    for (int b = 0; b < (Tiles ? Tiles : count); b++) {
      if constexpr (Tiles > 0) {
        if (b >= count) break;
      }
      auto& t = s.tile[b % 3];
      if constexpr (Prefetch) {
        // Two committed copy groups per tile. Keep the next pair in
        // flight while swizzling the current tile, then drain the tail.
        if (b + 1 < count) {
          if (b >= 2) {
            if constexpr (FP4PV)
              stage_bar<false, 512>(12 + (b + 1) % 3);
            else
              wait(&s.sync[(b + 1) % 3].readers_done, ((b - 2) / 3) & 1);
          }
          ring_copy<FP4PV>(s.tile[(b + 1) % 3], p, ids);
          ring_indices(ids, p, token, begin + kKeys * (b + 2), end);
          asm volatile("cp.async.wait_group 2;" ::: "memory");
        } else {
          asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        rendezvous<FP4PV ? 15 : 4>();
      } else {
        if (b >= 3) wait(&s.sync[b % 3].readers_done, ((b - 3) / 3) & 1);
        if (b) {
          ring_copy<FP4PV>(t, p, ids);
          ring_indices(ids, p, token, begin + kKeys * (b + 1), end);
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        rendezvous<FP4PV ? 15 : 4>();
      }
      if constexpr (FP4PV) {
        pack_key_scales(t, tid);
      } else {
        ring_swizzle(t);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if constexpr (FP4PV || !Prefetch) rendezvous<FP4PV ? 15 : 4>();
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if constexpr (FP4PV) {
        stage_bar<true, 192>(3 + b % 3);
        if (b < 3)
          stage_bar<true, 256>(6 + b % 3);
        else
          stage_bar<true, 384>(6 + b % 3);
      } else {
        arrive_count(&s.sync[b % 3].ready);
      }
      if (issue) {
        uint32_t col = base + 16 * (b % 3);
        CUTE_UNROLL
        for (int a = 0; a < 8; ++a)
          mma_fp4(t.k[a], s.q[a], t.ks.data[a], s.qs.data[a], col,
                  base + 240 + 32 * (b % 3) + 4 * a, base + 336 + 4 * a, b == 0, a != 0);
        CUTE_UNROLL
        for (int a = 8; a < 10; ++a) mma_fp8<16, false>(&t.k[a].data[0][0], s.q[a], col, true);
        commit(&t.scores);
      }
    }
  } else if constexpr (FP4PV) {
    // Independent QK and PV issuers let the loader start the next gather
    // and the output group retire the previous result without issuing MMAs.
    if (tid / 32 == 20) {
      for (int b = 0; b < count; b++) {
        auto& t = s.tile[b % 3];
        stage_bar<false, 192>(3 + b % 3);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (cute::elect_one_sync()) {
          uint32_t col = base + 16 * (b % 3);
          // Send all K scales before issuing QK. The Q scales stay in
          // tensor memory across tiles and only need one copy.
          CUTE_UNROLL
          for (int a = 0; a < 8; ++a)
            stage_fp4_scales<16>(t.ks.data[a], s.qs.data[a], base + 400 + 4 * a, base + 368 + 4 * a,
                                 true, b == 0);
          CUTE_UNROLL
          for (int a = 0; a < 8; ++a)
            mma_fp4(t.k[a], s.q[a], t.ks.data[a], s.qs.data[a], col, base + 400 + 4 * a,
                    base + 368 + 4 * a, false, a != 0, false);
          CUTE_UNROLL
          for (int a = 8; a < 10; ++a) mma_fp8<16, false>(&t.k[a].data[0][0], s.q[a], col, true);
          commit(&t.scores);
        }
      }
    } else if (tid / 32 == 22) {
      for (int b = 0; b < count; b++) {
        auto& t = s.tile[b % 3];
        stage_bar<false, 544>(9 + b % 3);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (cute::elect_one_sync()) {
          // Materialize the base in the elected lane to shorten its live range.
          uint32_t pv_base;
          asm volatile("mov.u32 %0, %1;" : "=r"(pv_base) : "r"(base));
          // Stage V and P together before issuing the four PV slices.
          CUTE_UNROLL
          for (int f = 0; f < 4; ++f) {
            CUTE_UNROLL
            for (int a = 0; a < 2; ++a) {
              const int atom = 2 * f + a;
              stage_fp4_scales<16>(s.pv.vs.data[atom], s.ps[b % 3][a], pv_base + 440 + 4 * atom,
                                   pv_base + 472 + 4 * a, true, f == 0);
            }
          }
          CUTE_UNROLL
          for (int f = 0; f < 4; ++f) {
            CUTE_UNROLL
            for (int a = 0; a < 2; ++a) {
              const int atom = 2 * f + a;
              mma_fp4(s.pv.value[f][a], t.prob[a], s.pv.vs.data[atom], s.ps[b % 3][a],
                      pv_base + 48 + f * 16, pv_base + 440 + 4 * atom, pv_base + 472 + 4 * a, false,
                      a != 0, false);
            }
          }
          commit(&t.pv[0]);
        }
      }
    } else if (tid >= 640) {
      // The transpose warp computes I * K^T with FP4 block scales. The two MMAs
      // select disjoint channel halves, producing the transposed values
      // exactly in FP32. Consumers release each slot after the TMEM load.
      // Each tile visits each slot twice, so the parity repeats per tile.
      for (int b = 0; b < count; ++b) {
        auto& t = s.tile[b % 3];
        stage_bar<false, 192>(3 + b % 3);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        CUTE_UNROLL
        for (int f = 0; f < 4; ++f) {
          if (b || f >= 2) wait(&s.vfree[f % 2], (f / 2) ^ 1);
          if (cute::elect_one_sync()) {
            CUTE_UNROLL
            for (int z = 0; z < 2; ++z) {
              int atom = 2 * f + z;
              mma_fp4(s.basis.matrix, t.k[atom], s.basis.sf[z], t.ks.data[atom],
                      base + 112 + 128 * (f % 2), base + 432 + 4 * z, base + 480 + 4 * atom, true,
                      z != 0, b == 0 && f == 0);
            }
            commit(&s.vready[f % 2]);
          }
        }
      }
    } else if (tid >= 512) {
      int local_tid = tid - 512;
      float o[4][16] = {};

      for (int b = 0; b < count; b++) {
        // The issuer joins the same barrier before overwriting PV in TMEM.
        stage_bar<false, 544>(9 + b % 3);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        ring_update<H>(s, b, o);
        if (b + 3 < count) {
          // Recompute the slot here. Keeping it live across the PV wait
          // spills both the slot and the trip count on SM103.
          int tile;
          asm volatile("mov.u32 %0, %1;" : "=r"(tile) : "r"(b));
          stage_bar<true, 384>(6 + tile % 3);
        }
      }
      if (p.splits > 1) cudaTriggerProgrammaticLaunchCompletion();
      int64_t row = int64_t(token) * p.heads,
              part = (int64_t(token - (Mixed ? p.prefix : 0)) * (Mixed ? 2 : p.splits) + split) *
                     p.heads;
      if (local_tid < H) {
        if (parts == 1)
          s.mass[local_tid] =
              finish<true>(p, row + local_tid, s.maximum[local_tid], s.mass[local_tid]);
        else {
          p.maxima[part + local_tid] = s.maximum[local_tid];
          p.masses[part + local_tid] = s.mass[local_tid];
        }
      }
      rendezvous<1>();
      // The last PV waits for every score and transpose reader, and
      // rendezvous<1> covers the four output warps' last TMEM loads.
      // Empty splits only need the initial publish after allocation.
      if (local_tid < 32) cute::TMEM::Allocator1Sm().free(s.tmem, 512);
      CUTE_UNROLL
      for (int h = 0; h < H; ++h) {
        float scale = parts == 1 ? s.mass[h] : 1.f;
        auto* dst = parts == 1 ? p.out + (row + h) * 512 : p.partial + (part + h) * 512;
        CUTE_UNROLL
        for (int f = 0; f < 4; f++) dst[local_tid + 128 * f] = __float2bfloat16_rn(o[f][h] * scale);
      }
    } else {
      for (int b = 0; b < count; b++) {
        auto& t = s.tile[b % 3];
        if (tid < 256) {
          if (b < 3)
            stage_bar<false, 256>(6 + b % 3);
          else
            stage_bar<false, 384>(6 + b % 3);
          wait(&t.scores, (b / 3) & 1);
          ring_p4<H>(s, t, b % 3, p.scale_log2);
        } else {
          // vready already orders each TMEM read after the K loads and
          // transpose. Only the issuer needs to join the loader barrier.
          repack_values<false>(s, b);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        stage_bar<true, 544>(9 + b % 3);
        if (b + 3 < count) stage_bar<true, 512>(12 + b % 3);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      }
    }
  } else if (Prefetch && tid >= output_begin + 256) {
    for (int b = 0; b < count; ++b) {
      auto& t = s.tile[b % 3];
      wait(&s.sync[b % 3].ready, (b / 3) & 1);
      if (cute::elect_one_sync()) {
        uint32_t col = base + 16 * (b % 3);
        CUTE_UNROLL
        for (int a = 0; a < 8; ++a)
          stage_fp4_scales<16>(t.ks.data[a], s.qs.data[a], base + 240 + 32 * (b % 3) + 4 * a,
                               base + 336 + 4 * a, true, b == 0);
        CUTE_UNROLL
        for (int a = 0; a < 8; ++a)
          mma_fp4(t.k[a], s.q[a], t.ks.data[a], s.qs.data[a], col,
                  base + 240 + 32 * (b % 3) + 4 * a, base + 336 + 4 * a, false, a != 0, false);
        CUTE_UNROLL
        for (int a = 8; a < 10; ++a) mma_fp8<16, false>(&t.k[a].data[0][0], s.q[a], col, true);
        commit(&t.scores);
      }
    }
  } else if (tid >= output_begin) {
    int local_tid = threadIdx.x - output_begin;
    const int f = local_tid / 128;
    const int slice = local_tid / 32 % 2 * 2 + f;
    const bool issuer = (local_tid & 127) < 64 && cute::elect_one_sync();
    CUTE_UNROLL
    for (int b = 0; b < (Tiles ? Tiles : count); b++) {
      if constexpr (Tiles > 0) {
        if (b >= count) break;
      }
      auto& t = s.tile[b % 3];
      auto& sync = s.sync[b % 3];
      if (b) {
        auto& prev = s.tile[(b - 1) % 3];
        wait(&prev.pv[f], ((b - 1) / 3) & 1);
        wait(&prev.pv[f + 2], ((b - 1) / 3) & 1);
        // P for b+2 will reuse the previous tile's probability storage.
        if (b + 2 < count) arrive_count(&s.sync[(b - 1) % 3].output_done);
      }
      wait(&sync.p_ready, (b / 3) & 1);
      if (b) correct_ring_output<H>(s, t, f);
      if (issuer) {
        wait(&sync.v_ready[slice], (b / 3) & 1);
        CUTE_UNROLL
        for (int a = 0; a < 4; ++a)
          mma_fp8<16, true>(&s.v[slice][a][0][0], t.prob[a], base + 48 + slice * 16,
                            b != 0 || a != 0);
        commit(&t.pv[slice]);
      }
    }
    int64_t row = int64_t(token) * p.heads,
            part = (int64_t(token - (Mixed ? p.prefix : 0)) * (Mixed ? 2 : p.splits) + split) *
                   p.heads;
    if (local_tid < H) {
      if (parts == 1)
        s.mass[local_tid] =
            finish<false>(p, row + local_tid, s.maximum[local_tid], s.mass[local_tid]);
      else {
        p.maxima[part + local_tid] = s.maximum[local_tid];
        p.masses[part + local_tid] = s.mass[local_tid];
      }
    }
    rendezvous<1, 256>();
    CUTE_UNROLL
    for (int g = 0; g < 2; ++g) {
      int tile = f + 2 * g;
      if (count) wait(&s.tile[(count - 1) % 3].pv[tile], ((count - 1) / 3) & 1);
      CUTE_UNROLL
      for (int h = 0; h < H; h += 8) {
        uint32_t r[8] = {};
        if (count) load8(base + 48 + tile * 16 + h, r);
        CUTE_UNROLL
        for (int j = 0; j < 8 && h + j < H; ++j) {
          float scale = parts == 1 ? s.mass[h + j] : 1.f;
          auto* dst = parts == 1 ? p.out + (row + h + j) * 512 : p.partial + (part + h + j) * 512;
          dst[local_tid + 256 * g] = __float2bfloat16_rn(__uint_as_float(r[j]) * scale);
        }
      }
    }
    // Signal after the partial stores, before the CTA joins and frees TMEM.
    if (p.splits > 1) cudaTriggerProgrammaticLaunchCompletion();
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  } else {
    float2 peaks = make_float2(-CUDART_INF_F, -CUDART_INF_F), masses = {};
    CUTE_UNROLL
    for (int b = 0; b < (Tiles ? Tiles : count); b++) {
      if constexpr (Tiles > 0) {
        if (b >= count) break;
      }
      auto& t = s.tile[b % 3];
      auto& sync = s.sync[b % 3];
      wait(&sync.ready, (b / 3) & 1);
      if (tid < 384) {
        if (b >= 3) wait(&sync.output_done, ((b - 3) / 3) & 1);
        wait(&t.scores, (b / 3) & 1);
        ring_softmax<H>(s, t, base + 16 * (b % 3), p.scale_log2, peaks, masses, b + 1 == count);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        arrive_count(&sync.p_ready);
        // The first eight heads share the same transpose scratch across slots.
        rendezvous<2, 256>();
      } else {
        const int f = (tid - 384) / v_threads;
        ring_unpack<v_threads, PreloadV>(s, t, b, f);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        arrive_count(&sync.v_ready[f]);
      }
      if (b + 3 < count) arrive_count(&sync.readers_done);
    }
  }
  if constexpr (!FP4PV) {
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (tid < 32) cute::TMEM::Allocator1Sm().free(s.tmem, 512);
  }
#endif
}

// The 48 KiB K payload and its two scale layouts become FP32 score scratch
// only after the QK and the four V readers finish. Keep probabilities outside
// that union so the next gather can start before all PV slices retire.
struct WideInput {
  Atom<128> k[10];
  alignas(128) uint8_t raw_scales[128][32];
  Scales ks;
  int valid[128];
};
struct WideTile {
  union {
    WideInput input;
    float scores[96][128];
  };
  uint64_t ready, qk, v_done, read_done, free, pv[4], v_ready[4];
};
struct alignas(1024) WideRing {
  uint8_t v[2][4][32][128];
  WideTile tile[3];
  Atom<96> prob[4];
  Atom<96> q[10];
  Scales qs;
  float maximum[96], mass[96], alpha[96];
  uint32_t tmem;
};
static_assert(sizeof(WideRing) <= 227 * 1024);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
// Alternate K scale columns. Only Q slots 0 and 1 are evicted each tile.
__device__ __forceinline__ void wide_ring_qk(WideRing& s, WideTile& t, uint32_t base, int b) {
  auto& k = t.input;
  stage_fp4_scales<96>(k.ks.data[0], s.qs.data[0], base + kWideKScales, base + kWideQScales);
  CUTE_UNROLL
  for (int a = 0; a < 8; ++a) {
    const int next = a + 1;
    if (next < 8)
      stage_fp4_scales<96>(k.ks.data[next], s.qs.data[next], base + kWideKScales + 4 * (next % 2),
                           base + kWideQScales + 4 * (next % 6), true, b == 0 || (next % 6) < 2);
    mma_fp4<96>(k.k[a], s.q[a], k.ks.data[a], s.qs.data[a], base, base + kWideKScales + 4 * (a % 2),
                base + kWideQScales + 4 * (a % 6), false, a != 0, false);
  }
  CUTE_UNROLL
  for (int a = 8; a < 10; a++) mma_fp8<96, false>(&k.k[a].data[0][0], s.q[a], base, true);
  commit(&t.qk);
}

__device__ __forceinline__ void wide_ring_scores(WideTile& t, uint32_t base, int phase,
                                                 float scale) {
  const int tid = threadIdx.x, key = tid & 127, group = tid / 128, first = group * 24;
  const uint32_t addr = base + first + ((tid & 96) << 16);
  wait(&t.qk, phase);
  uint32_t r[3][8];
  CUTE_UNROLL
  for (int i = 0; i < 3; ++i) wide_ld8_async(addr + 8 * i, r[i]);
  // Distribute both contiguous stores and stride-four reads across banks.
  const int col = key ^ ((key >> 4) & 3);
  const bool valid = t.input.valid[key];
  asm volatile("tcgen05.wait::ld.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
  // The next QK can reuse the score columns. Before writing the union,
  // wait for all V lanes to capture their packed codes and scales.
  arrive_count(&t.read_done);
  wait(&t.v_done, phase);
  auto* scores = reinterpret_cast<float2(*)[128]>(t.scores);
  CUTE_UNROLL
  for (int i = 0; i < 3; ++i) {
    CUTE_UNROLL
    for (int j = 0; j < 8; j += 2) {
      auto v = pair_op<PairOp::Mul>(__uint_as_float(r[i][j]), __uint_as_float(r[i][j + 1]), scale,
                                    scale);
      scores[first / 2 + 4 * i + j / 2][col] =
          valid ? v : make_float2(-CUDART_INF_F, -CUDART_INF_F);
    }
  }
  asm volatile("barrier.cta.sync %0, 128;" ::"r"(1 + group) : "memory");
}
#endif

// Four groups compute softmax and correct 24 heads each. Four loader
// warps feed three K slots and issue QK. Eight V warps own four logical
// slices. Slices 0/2 and 1/3 share physical storage to fit in 227 KiB.
// Each slice waits for its predecessor's PV before overwriting that buffer.
template <bool Flat>
__global__ void __launch_bounds__(896) wide_ring_decode(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t storage[];
  auto& s = *reinterpret_cast<WideRing*>(storage);
  const int tid = threadIdx.x, token = blockIdx.x, split = blockIdx.y;
  constexpr int tiles = kTopK / kKeys;
  const int begin = split * tiles / p.splits * kKeys;
  const int limit = (split + 1) * tiles / p.splits * kKeys;
  const int end = p.lengths ? max(0, min(limit, p.lengths[token])) : limit;
  const int count = (max(0, end - begin) + kKeys - 1) / kKeys;
  if (tid < 96) {
    s.maximum[tid] = -CUDART_INF_F;
    s.mass[tid] = 0.f;
  }
  if (tid < 3) {
    auto& t = s.tile[tid];
    init_count<128>(&t.ready);
    init_count<256>(&t.v_done);
    init_count<512>(&t.read_done);
    init_count<512>(&t.free);
    init_bar(&t.qk);
    for (int f = 0; f < 4; ++f) init_count<64>(&t.v_ready[f]);
    for (int f = 0; f < 4; ++f) init_bar(&t.pv[f]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (tid < 32) {
    cute::TMEM::Allocator1Sm allocator;
    allocator.allocate(512, &s.tmem);
    allocator.release_allocation_lock();
  }
  int ids[4];
  if (count && tid >= 512 && tid < 640) {
    ring_indices(ids, p, token, begin, end, tid - 512);
    ring_copy<false, Flat>(s.tile[0].input, p, ids);
    if (count > 1) {
      ring_indices(ids, p, token, begin + kKeys, end, tid - 512);
      ring_copy<false, Flat>(s.tile[1].input, p, ids);
      ring_indices(ids, p, token, begin + 2 * kKeys, end, tid - 512);
    }
  } else if (count) {
    const int qtid = tid < 512 ? tid : tid - 128;
    const int64_t off = int64_t(token) * 96 * 576;
    if (p.q_fp8)
      quantize_q<96, 768>(s, static_cast<const __nv_fp8_e4m3*>(p.q) + off, 96, qtid);
    else
      quantize_q<96, 768>(s, static_cast<const __nv_bfloat16*>(p.q) + off, 96, qtid);
  }
  publish();
  const uint32_t base = s.tmem;
  if (tid >= 512 && tid < 640) {
    for (int b = 0; b < count; ++b) {
      auto& t = s.tile[b % 3];
      if (!b && count > 1)
        asm volatile("cp.async.wait_group 2;" ::: "memory");
      else
        asm volatile("cp.async.wait_group 0;" ::: "memory");
      rendezvous<5>();
      ring_swizzle(t.input);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      arrive_count(&t.ready);
      if (tid < 544) {
        wait(&t.ready, (b / 3) & 1);
        if (b) wait(&s.tile[(b - 1) % 3].read_done, ((b - 1) / 3) & 1);
        if (cute::elect_one_sync()) wide_ring_qk(s, t, base, b);
      }
      // Slots 0 and 1 were issued during Q packing. Refill the following
      // slot once all score lanes have read its old logits.
      if (b && b + 1 < count) {
        auto& next = s.tile[(b + 1) % 3];
        if (b >= 2) wait(&next.free, ((b - 2) / 3) & 1);
        ring_copy<false, Flat>(next.input, p, ids);
        ring_indices(ids, p, token, begin + (b + 2) * kKeys, end, tid - 512);
      }
    }
  } else if (tid >= 640) {
    const int f = (tid - 640) / 64;
    for (int b = 0; b < count; ++b) {
      auto& t = s.tile[b % 3];
      wait(&t.ready, (b / 3) & 1);
      const int lane = tid & 3;
      uint2 codes[8][2];
      uint16_t scales[8];
      CUTE_UNROLL
      for (int k = 0; k < 8; ++k) {
        const int row = 16 * k + (((tid & 63) >> 2) ^ (tid & 4));
        scales[k] = *reinterpret_cast<const uint16_t*>(&t.input.raw_scales[row][8 * lane + 2 * f]);
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i)
          codes[k][i] = *reinterpret_cast<const uint2*>(t.input.k[2 * f + i].at(row, lane * 8));
      }
      // Retire K before waiting for a PV that depends on the new scores.
      arrive_count(&t.v_done);
      if (f >= 2)
        wait(&t.pv[f - 2], (b / 3) & 1);
      else if (b)
        wait(&s.tile[(b - 1) % 3].pv[f + 2], ((b - 1) / 3) & 1);
      CUTE_UNROLL
      for (int k = 0; k < 8; ++k) {
        const int row = 16 * k + (((tid & 63) >> 2) ^ (tid & 4));
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i) {
          uint32_t scale = __byte_perm(scales[k], 0, 0x1111u * i);
          uint2 lo = expand8<true>(codes[k][i].x, scale), hi = expand8<true>(codes[k][i].y, scale);
          const int byte = ((i * 4 + lane) ^ (row % 8)) * 16;
          *reinterpret_cast<uint4*>(&s.v[f % 2][row / 32][row % 32][byte]) =
              make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      arrive_count(&t.v_ready[f]);
    }
  } else {
    const int f = tid / 128;
    float2 peaks[3], masses[3] = {};
    CUTE_UNROLL
    for (int i = 0; i < 3; i++) peaks[i] = make_float2(-CUDART_INF_F, -CUDART_INF_F);
    for (int b = 0; b < count; ++b) {
      auto& t = s.tile[b % 3];
      wide_ring_scores(t, base, (b / 3) & 1, p.scale_log2);
      // All four previous PV slices read the same P and contribute to
      // every correction group. Join them before overwriting P or O.
      if (b) {
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) wait(&s.tile[(b - 1) % 3].pv[j], ((b - 1) / 3) & 1);
      }
      online_wide_softmax(s, t, peaks, masses, b + 1 == count);
      if (b + 3 < count) arrive_count(&t.free);
      if (b) correct_wide_output(s);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      rendezvous<6, 512>();
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if ((tid & 127) < 32 && cute::elect_one_sync()) {
        wait(&t.v_ready[f], (b / 3) & 1);
        CUTE_UNROLL
        for (int a = 0; a < 4; ++a)
          mma_fp8<96, true>(&s.v[f % 2][a][0][0], s.prob[a], base + kWideOutput + 96 * f,
                            b != 0 || a != 0);
        commit(&t.pv[f]);
      }
    }
    if (count) wait(&s.tile[(count - 1) % 3].pv[f], ((count - 1) / 3) & 1);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (p.splits > 1) cudaTriggerProgrammaticLaunchCompletion();
  write_wide_output(s, p, token, split, !count);
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (tid < 32) cute::TMEM::Allocator1Sm().free(s.tmem, 512);
#endif
}

template <int N, bool FP4PV>
cudaError_t launch(const Params& p, int tokens, cudaStream_t stream) {
  int bytes = sizeof(Shared<N, FP4PV>);
  int threads = decode_threads<N, FP4PV>(p.splits == 16);
  auto kernel = decode<N, FP4PV, true>;
  dim3 grid(tokens, p.splits, (p.heads + N - 1) / N);
  if (p.splits != 16) {
    const bool flat = !p.page_size || p.page_stride == int64_t(p.page_size) * 352;
    if constexpr (N == 96 && !FP4PV) {
      bytes = sizeof(WideRing);
      threads = 896;
      kernel = flat ? wide_ring_decode<true> : wide_ring_decode<false>;
    } else {
      kernel = decode<N, FP4PV, false>;
      if constexpr (N == 96) {
        if (flat) kernel = decode<N, FP4PV, false, 1, true>;
      }
    }
  }
  if constexpr (N == 16) {
    if constexpr (FP4PV) {
      // K3.1 uses 12 or 16 local heads. One-tile splits keep the short path.
      if ((p.heads == 12 || p.heads == 16) && p.splits <= 8) {
        threads = 736;
        bytes = sizeof(PackedRing);
        kernel = p.heads == 12 ? ring_decode<true, 12, 0, true> : ring_decode<true, 16, 0, true>;
      }
      // Fill one wave for short batches by splitting the transpose across
      // CTAs. They repeat QK but write disjoint output channels, and only
      // the first publishes the shared maximum and probability mass.
      if (p.heads <= 16 && p.splits == 16 && tokens <= 2) {
        kernel = decode<N, true, true, 4>;
        grid.z = 4;
      } else if (p.heads <= 16 && p.splits == 16 && tokens <= 4) {
        kernel = decode<N, true, true, 2>;
        grid.z = 2;
      }
    } else if (p.heads <= 16 && p.splits <= 8) {
      // Keep the single-block specialization for 16 splits.
      bytes = sizeof(Ring);
      // Long splits amortize a separate QK issuer and a second V warp
      // per slice. Short splits issue QK from the first load warp.
      const bool prefetch = p.splits <= 2;
      threads = prefetch ? 928 : 768;
      // Pre-expand V only for unsplit H12. For short splits the last
      // block may contain only a prefix. Preserve the per-row early exit.
      if (p.heads == 12 && p.splits == 1)
        kernel = ring_decode<true, 12, 0, false, false, true>;
      else if (p.heads == 12 && p.splits == 8)
        kernel = ring_decode<false, 12, 2>;
      else if (p.heads == 12 && p.splits == 4)
        kernel = ring_decode<false, 12, 4>;
      else
        kernel = p.heads == 12 ? (prefetch ? ring_decode<true, 12> : ring_decode<false, 12>)
                               : (prefetch ? ring_decode<true, 16> : ring_decode<false, 16>);
    }
  }
  if constexpr (FP4PV && (N == 16 || N == 96)) {
    if (p.prefix) {
      grid = dim3(tokens + (tokens - p.prefix));
      if constexpr (N == 96) {
        kernel = !p.page_size || p.page_stride == int64_t(p.page_size) * 352
                     ? decode<96, true, false, 1, true, true>
                     : decode<96, true, false, 1, false, true>;
      } else {
        kernel = ring_decode<true, 12, 0, true, true>;
      }
    }
  }
  auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (status != cudaSuccess) return status;
  kernel<<<grid, threads, bytes, stream>>>(p);
  status = cudaGetLastError();
  if (status != cudaSuccess || p.splits == 1) return status;
  // Stream capture records a programmatic edge from decode to combine.
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(tokens - p.prefix, p.heads, p.splits == 16 ? 4 : 1);
  config.blockDim = dim3(p.splits == 16 ? 32 : 128);
  config.stream = stream;
  config.attrs = &attr;
  config.numAttrs = 1;
  switch (p.splits) {
    case 2:
      return cudaLaunchKernelEx(&config, combine<FP4PV, 2>, p);
    case 3:
      return cudaLaunchKernelEx(&config, combine<FP4PV, 3>, p);
    case 4:
      return cudaLaunchKernelEx(&config, combine<FP4PV, 4>, p);
    case 6:
      return cudaLaunchKernelEx(&config, combine<FP4PV, 6>, p);
    case 8:
      return cudaLaunchKernelEx(&config, combine<FP4PV, 8>, p);
    case 16:
      return cudaLaunchKernelEx(&config, combine<FP4PV, 16>, p);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace flashinfer::native_qk
