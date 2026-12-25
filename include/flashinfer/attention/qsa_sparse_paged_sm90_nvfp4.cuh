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
#include <cuda_runtime.h>
#include <limits.h>
#include <math_constants.h>
#include <stdint.h>

#include <atomic>
#include <type_traits>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#error "qsa_sparse_paged_sm90_nvfp4.cuh requires SM90 or newer (stmatrix.trans)."
#endif

// SM90 (Hopper) NVFP4 QSA prefill fast path (GQA group size 8, head_dim = 256).
// Amortizes NVFP4 dequantization across query rows via a stream-local workspace
// using a lossless 12-bit intermediate representation for finite E2M1 * E4M3
// products (applied before global k_scale / v_scale). Assumes finite E4M3 block
// scales, matching e4m3x4_to_bf16x4_x2m120 in qsa_sparse_paged.cuh.
namespace flashinfer {
namespace qsa_sparse_paged_sm90 {

// Allow space for the zero row and pair alignment in the dense layout.
__host__ __device__ constexpr int workspace_rows(int n) { return (n + 3) & ~1; }

struct Args {
  const void *q, *gate;
  void *out, *workspace;
  const unsigned char *k, *v, *ks, *vs;
  long long ds[3], ss[3];
  const int *indices, *table, *req;
  int rows, heads, blocks, page, width, requests, pages;
  float score_scale, vscale;
  unsigned page_mul, page_shift;
  // blocks counts workspace slots. A nonzero pool selects table-order
  // expansion and bounds the source physical block IDs independently.
  int pool;
  // Stage a subset of KV heads without changing the Q/gate/output stride.
  int active;
  int sms;
};
// Workspace lengths in uint4 vectors. Pack V as well as K only for
// compact gathers with register or shared-memory page translations.
__host__ __device__ constexpr int vectors(bool packed) { return packed ? 24 : 32; }
__host__ __device__ constexpr int row_vectors(bool pack_k, bool pack_v) {
  return vectors(pack_k) + vectors(pack_v);
}

enum class Packing { Plain, K, V, KV };
__host__ __device__ constexpr bool packs_k(Packing p) {
  return p == Packing::K || p == Packing::KV;
}
__host__ __device__ constexpr bool packs_v(Packing p) {
  return p == Packing::V || p == Packing::KV;
}

inline int64_t workspace_vectors(const Args& a, Packing layout) {
  return static_cast<int64_t>(a.active) * workspace_rows(a.blocks * a.page) *
         row_vectors(packs_k(layout), packs_v(layout));
}

constexpr int MaxSharedPages = 8192;

// Allocation and kernel dispatch must agree on the per-invocation layout.
inline Packing packing_for(const Args& a) {
  const int sms = a.sms;
  long long tiles = (long long)((a.rows + 7) / 8) * a.heads;
  if ((long long)a.pages * a.page <= 2LL * a.width || tiles < 3 * sms / 4) return Packing::Plain;
  if (a.pages > 32) {
    long long entries = (long long)a.pages * a.requests;
    return entries > 0 && entries <= MaxSharedPages && entries <= 8LL * a.width ? Packing::KV
                                                                                : Packing::K;
  }
  if (a.blocks * a.page <= 24 * 1024) return Packing::Plain;
  // On shorter grids, keep K in native MMA order without unpack or Q
  // rebias, but still cut the number of asynchronous V transfers.
  return tiles <= 4 * sms ? Packing::V : Packing::KV;
}

using bf = __nv_bfloat16;
using u32 = unsigned;
constexpr unsigned FULL = 0xffffffff;
#define D __device__ __forceinline__

D u32 pack(float a, float b) {
  auto pair = __floats2bfloat162_rn(a, b);
  return reinterpret_cast<u32&>(pair);
}

// Divide E2M1 by four so that the entire BF16 magnitude fits in bits
// [13:6]. PRMT looks up four magnitudes in parallel. The scale absorbs
// the exact inverse power of two and, for compact rows, the 2^-112
// exponent offset. Even the smallest nonzero scale is normal (2^-119)
// after this conversion; all products remain exact BF16 values.
template <bool Packed>
D u32 scale_pair(unsigned char x) {
  __nv_fp8_e4m3 sf;
  sf.__x = x;
  float f = (Packed ? 0x1p-110f : 4.f) * float(sf);
  return pack(f, f);
}
D u32 scaled_pair(u32 mag, u32 signs, u32 scale) {
  u32 bits = (mag << 6) | (signs & 0x80008000u);
  u32 result;
  asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(result) : "r"(bits), "r"(scale));
  return result;
}
D uint2 decode4(u32 x, u32 scale) {
  u32 mag = __byte_perm(0xfbfaf800u, 0xfffefdfcu, x & 0x7777);
  return make_uint2(
      scaled_pair(__byte_perm(mag, 0, 0x4140), __byte_perm(x << 4, x, 0x4000), scale),
      scaled_pair(__byte_perm(mag, 0, 0x4342), __byte_perm(x << 4, x, 0x5110), scale));
}

// In dense mode pair 64-byte K fragments of neighboring tokens into one
// cache line. Each K occupies the original first 512 bytes of a KV slot in
// ordinary sparse mode. V follows K at the end of each slot.
template <int Group, bool PackV = false>
D int k_offset(int token, int fragment, int column) {
  if constexpr (Group == 1) return token * row_vectors(false, PackV) + fragment * 4 + column;
  int slot = (token & ~1) + fragment / 4;
  return slot * 64 + (fragment % 4) * 8 + (token & 1) * 4 + column;
}

// Finite E2M1 * E4M3 products need at most six significant bits, and
// have exponent in [-10,11] or are zero. Scaling by 2^-112 leaves every
// nonzero product normal, with biased exponent in [5,26]. Each BF16 then
// has bits 12..14 and 0..1 zero. Pack four pairs into three words, storing
// pair four in those holes. The three rotated masks exactly cover payload.
constexpr u32 payload = 0x8ffc8ffcu, outer = 0x20032003u, middle = 0x70037003u;
static_assert(((outer << 2) | (middle << 8) | (middle >> 24) | (outer << 10) | (outer >> 22)) ==
              payload);
D u32 shift_pair(u32 v, u32 power) {
  u32 x;
  asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(x) : "r"(v), "r"(power));
  return x;
}
D u32 encode(u32 v, int lane) {
  // Sixteen lanes cover four consecutive fragments. Each of the first
  // three quads receives the corresponding word from the last quad.
  v &= payload;
  u32 d = __shfl_sync(FULL, v, lane | 12);
  u32 rot = __funnelshift_r(d, d, 8);
  // B and C share one XOR-and-mask in the decoder. Cancel their
  // ordinary payload bits here, where they are available via shuffle.
  u32 peer = __shfl_xor_sync(FULL, v, 12);
  int i = (lane / 4) % 4;
  u32 extra = i == 0   ? (d >> 2) & outer
              : i == 1 ? (rot ^ (peer << 2)) & middle
                       : ((rot ^ peer) >> 2) & outer;
  return v | extra;
}
template <bool ScaledQ>
D u32 restore(u32 x) {
  if constexpr (ScaledQ) return x & payload;
  return shift_pair(x & payload, 0x77807780u);  // BF16x2 2^112
}
template <bool ScaledQ>
D u32 fourth(u32 a, u32 b, u32 c) {
  u32 bc = (b ^ (c << 2)) & (middle | (outer << 2));
  u32 v = ((a & outer) << 2) | __funnelshift_l(bc, bc, 8);
  if constexpr (ScaledQ) return v;
  return shift_pair(v, 0x77807780u);
}

// V goes through ldmatrix.trans which pairs values from different tokens.
// The spare bits must stay inside each 16-bit component during packing.
D u32 swap_bytes(u32 v) { return __byte_perm(v, 0, 0x2301); }
D u32 encode_v(u32 v, int lane) {
  u32 d = __shfl_sync(FULL, v, lane | 6);
  int i = (lane / 2) % 4;
  u32 extra = i == 0   ? (d >> 2) & outer
              : i == 1 ? swap_bytes(d) & middle
                       : swap_bytes(d >> 2) & outer;
  return (v & payload) | extra;
}
D u32 fourth_v(u32 a, u32 b, u32 c) {
  // Merge B and C before the byte permutation. The selected bits of C
  // shift within each byte; all three reconstructed fields are disjoint.
  u32 bc = (b & middle) | ((c & outer) << 2);
  return ((a & outer) << 2) | swap_bytes(bc);
}

// One warp per token. Reserve row zero for padding. Keep V in dimension
// order for ldmatrix.trans; prepack K into 128-bit vectors of pairs at
// d, d+8, d+16, d+24 for two consecutive m16n8k16 instructions. The product
// of E2M1 and E4M3 fits in BF16; leave the global scales for attention.
template <int Group, bool Packed, bool PackV, bool Remap>
__global__ void expand(const Args a, int* slots) {
  int lane = threadIdx.x % 32;
  int h = blockIdx.y;
  // The grid supplies the page directly. If there are more pages than
  // grid.z permits, each page fits in a CTA and grid.x enumerates pages.
  int blk = a.blocks > 65535 ? blockIdx.x : blockIdx.z;
  int tile = a.blocks > 65535 ? 0 : blockIdx.x;
  int off = tile * 4 + threadIdx.x / 32;
  if (off >= a.page) return;
  int count = a.blocks * a.page;
  int t = blk * a.page + off + Group;
  int pitch = Group == 1 ? count + 1 : workspace_rows(count);
  constexpr int stride = row_vectors(Packed, PackV);
  auto base = (uint4*)a.workspace + (long long)h * pitch * stride;
  auto kd = base + (Packed ? t * stride + (lane / 16) * 12 + lane % 16
                           : k_offset<Group, PackV>(t, lane / 4, lane % 4));
  auto vd = base + t * stride + vectors(Packed);
  if (t == Group) {
    if constexpr (Packed) {
      if (lane < 24) base[lane] = make_uint4(0, 0, 0, 0);
    } else
      base[k_offset<Group, PackV>(0, lane / 4, lane % 4)] = make_uint4(0, 0, 0, 0);
    if (lane < vectors(PackV)) base[vectors(Packed) + lane] = make_uint4(0, 0, 0, 0);
  }
  // The padding row has already been initialized, even if slot zero
  // has no physical mapping. Invalid slots are never read by attention.
  if constexpr (Remap) {
    int src = a.table[blk];
    bool valid = unsigned(src) < unsigned(a.pool);
    // One writer per table entry. All following attention launches on
    // this stream see ordinary page IDs indexing the smaller workspace.
    if (h == 0 && off == 0 && lane == 0) slots[blk] = valid ? blk : -1;
    if (!valid) return;
    blk = src;
  }
  long long data = blk * a.ds[0] + off * a.ds[1] + h * a.ds[2];
  long long sf = blk * a.ss[0] + off * a.ss[1] + h * a.ss[2];
  // A quad shares one aligned 32-element K vector. Pick one byte from
  // each word to build the required MMA pair order. V needs no reorder.
  uint4 k = ((const uint4*)(a.k + data))[lane / 4];
  u32 v = ((const u32*)(a.v + data))[lane];
  unsigned ks = ((const unsigned short*)(a.ks + sf))[lane / 4];
  u32 vs = scale_pair<PackV>(a.vs[sf + lane / 2]);
  u32 select = 0x40 + (lane % 4) * 0x11;
  auto k0 = decode4(__byte_perm(k.x, k.y, select), scale_pair<Packed>(ks & 255));
  auto k1 = decode4(__byte_perm(k.z, k.w, select), scale_pair<Packed>(ks >> 8));
  auto v0 = decode4(v, vs);
  auto v1 = decode4(v >> 16, vs);
  if constexpr (Packed) {
    uint4 data4 =
        make_uint4(encode(k0.x, lane), encode(k0.y, lane), encode(k1.x, lane), encode(k1.y, lane));
    if (lane % 16 < 12) *kd = data4;
  } else
    *kd = make_uint4(k0.x, k0.y, k1.x, k1.y);
  if constexpr (PackV) {
    uint4 v4 = make_uint4(encode_v(v0.x, lane), encode_v(v0.y, lane), encode_v(v1.x, lane),
                          encode_v(v1.y, lane));
    if (lane % 8 < 6) vd[(lane / 8) * 6 + lane % 8] = v4;
  } else {
    vd[lane] = make_uint4(v0.x, v0.y, v1.x, v1.y);
  }
}

D void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
D int logical(Args const& a, int row, int pos, int count) {
  return pos < count ? a.indices[(long long)row * (a.width + 1) + pos] : -1;
}
template <int Group, bool CacheTable, bool SharedTable>
D int resolve(Args const& a, int request, int entry, int x, const int* translations) {
  // Valid x is nonnegative int32, so 2*x fits unsigned. The reciprocal
  // is exact after flooring (see launch_qsa); negative x is always masked.
  unsigned page = __umulhi(unsigned(x) * 2u, a.page_mul) >> a.page_shift;
  if constexpr (CacheTable) {
    int delta = __shfl_sync(FULL, entry, page & 31);
    // Here pages*page fits int32. One unsigned check rejects negative
    // and out-of-table indices. An invalid page adds INT_MIN, mapping
    // the entire in-range offset interval to negative values.
    return unsigned(x) < unsigned(a.pages * a.page) ? max(0, x + delta) : 0;
  }
  if constexpr (SharedTable) {
    // A valid token has a valid request: the caller clamps count to
    // zero and masks initial indices on invalid requests.
    return unsigned(x) < unsigned(a.pages * a.page) ? max(0, x + translations[page]) : 0;
  }
  int b = (x >= 0 && page < a.pages) ? a.table[(long long)request * a.pages + page] : -1;
  return unsigned(b) < unsigned(a.blocks) ? Group + b * a.page + (x - page * a.page) : 0;
}
template <bool PackK, bool PackV>
D void copy_tile(u32 sm, const uint4* base, int idx, int lane) {
// Each octet copies a full aligned cache line. Swizzle the eight vectors
// within a line so ldmatrix can read down the column without conflicts.
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    int row = i + lane / 8;
    int tok = __shfl_sync(FULL, idx, row);
    auto src = base + (PackK ? tok : tok * row_vectors(PackK, PackV)) + (lane & 7);
    u32 off = sm + (32 * row + ((lane ^ row) & 7)) * 16;
#pragma unroll
    for (int j = 0; j < (PackV ? 3 : 4); ++j) {
      // The sustained and indirect-load paths both pack K and cache V.
      if constexpr (PackK)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(off + j * 128),
                     "l"(src + j * 8)
                     : "memory");
      else
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(off + j * 128),
                     "l"(src + j * 8)
                     : "memory");
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int Group, bool Packed, bool PackV, bool ScaledQ>
struct KTile {
  uint4 x[8], y[8];
  D void load(const uint4* base, int idx, int r, int c) {
    int t0 = __shfl_sync(FULL, idx, r);
    int t1 = __shfl_sync(FULL, idx, r + 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[i] = base[k_offset<Group, PackV>(t0, i, c)];
      y[i] = base[k_offset<Group, PackV>(t1, i, c)];
    }
  }
};

// Six register vectors decode to the same eight fragments as plain K.
// The fourth fragment of each group comes from rotating the spare bits
// back into the payload field. No floating-point rounding is required.
template <bool ScaledQ>
struct PackedFragments {
  uint4 p[6];
  D uint4 operator[](int i) const {
    int j = (i / 4) * 3;
    if (i % 4 == 3) {
      auto a = p[j], b = p[j + 1], c = p[j + 2];
      return make_uint4(fourth<ScaledQ>(a.x, b.x, c.x), fourth<ScaledQ>(a.y, b.y, c.y),
                        fourth<ScaledQ>(a.z, b.z, c.z), fourth<ScaledQ>(a.w, b.w, c.w));
    }
    auto v = p[j + i % 4];
    return make_uint4(restore<ScaledQ>(v.x), restore<ScaledQ>(v.y), restore<ScaledQ>(v.z),
                      restore<ScaledQ>(v.w));
  }
};
template <bool PackV, bool ScaledQ>
struct KTile<1, true, PackV, ScaledQ> {
  PackedFragments<ScaledQ> x, y;
  D void load(const uint4* base, int idx, int r, int c) {
    int t0 = __shfl_sync(FULL, idx, r);
    int t1 = __shfl_sync(FULL, idx, r + 8);
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      x.p[i] = base[t0 + 4 * i + c];
      y.p[i] = base[t1 + 4 * i + c];
    }
  }
};
template <bool Pair>
D void add_pv(float* acc, u32 sm, int lane, uint2 p, float* other, uint2 q) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    int t = (lane & 7) + (lane / 16) * 8;
    // The XOR swizzle only affects the low three vector bits. Share
    // four base registers and fold the rest into ldmatrix immediates.
    int col = 2 * (i % 4) + ((lane / 8) & 1);
    u32 addr = sm + (t * 32 + (col ^ (t & 7))) * 16 + (i / 4) * 128;
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(addr)
                 : "memory");
    mma(acc + 4 * i, v.x, v.y, v.z, v.w, p.x, p.y);
    if constexpr (Pair) mma(other + 4 * i, v.x, v.y, v.z, v.w, q.x, q.y);
  }
}

D void add_compact_pv(float* acc, u32 sm, int lane, uint2 p) {
  // All nonzero V components are normal after scaling by 2^-112.
  // Apply the inverse power of two to P after BF16 rounding. Its entries
  // are at most 256, so even scaled they are <=2^120 in BF16, and the
  // products accumulated by MMA are unchanged.
  u32 lo = shift_pair(p.x, 0x77807780u);
  u32 hi = shift_pair(p.y, 0x77807780u);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    uint4 v[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int i = g * 3 + j;
      int t = (lane & 7) + (lane / 16) * 8;
      int col = 2 * (i % 4) + ((lane / 8) & 1);
      u32 addr = sm + (t * 32 + (col ^ (t & 7))) * 16 + (i / 4) * 128;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w)
                   : "r"(addr)
                   : "memory");
      mma(acc + 16 * g + 4 * j, v[j].x & payload, v[j].y & payload, v[j].z & payload,
          v[j].w & payload, lo, hi);
    }
    mma(acc + 16 * g + 12, fourth_v(v[0].x, v[1].x, v[2].x), fourth_v(v[0].y, v[1].y, v[2].y),
        fourth_v(v[0].z, v[1].z, v[2].z), fourth_v(v[0].w, v[1].w, v[2].w), lo, hi);
  }
}

D uint2 update(const Args& a, float* out, float& mx, float& sum, float* s, u32 mask, int c) {
// Four lanes per head. Masked entries use -inf so valid logits below any
// finite threshold keep their exact softmax; when mx is still -inf (no valid
// token seen yet), sub=0 avoids (-inf) - (-inf) = NaN.
#pragma unroll
  for (int j = 0; j < 4; ++j)
    s[j] = (mask & (1u << (8 * (j / 2) + j % 2))) ? s[j] * a.score_scale : -CUDART_INF_F;
  float m = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
  float rescale = 1.f;
  // Avoid rescaling 64 registers on every new maximum. Let the common
  // softmax shift lag by up to eight log2 units: weights stay <=256, and
  // with |V|<=2688 and width <2^30, the absolute sum stays below 2^50.
  // Keep the original update cadence for tiny vscale so the larger
  // denominator cannot cause additional underflow in vscale / sum.
  float lag = a.vscale >= 0x1p-80f ? 8.f : 0.f;
  if (__any_sync(FULL, m > mx + lag)) {
    m = fmaxf(m, mx);
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 1));
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 2));
    rescale = mx > -CUDART_INF_F ? exp2f(mx - m) : 0.f;
    mx = m;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float scale = __shfl_sync(FULL, rescale, 4 * (2 * c + j));
#pragma unroll
      for (int i = 0; i < 32; ++i) out[2 * i + j] *= scale;
    }
  }
  float p[4];
  float sub = mx > -CUDART_INF_F ? mx : 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) p[j] = exp2f(s[j] - sub);
  sum = sum * rescale + ((p[0] + p[1]) + (p[2] + p[3]));
  // Probabilities are already in the B operand layout for V^T @ P.
  return make_uint2(pack(p[0], p[1]), pack(p[2], p[3]));
}

template <int Group, bool Packed, bool PackV, bool ScaledQ>
D void accumulate(const Args& a, KTile<Group, Packed, PackV, ScaledQ>& k, const u32* query,
                  float* out, float& mx, float& sum, u32 mask, const uint4* base, int next, u32 sm,
                  int lane) {
  int r = lane / 4, c = lane % 4;
  // Multiply Q K^T. Each 128-bit K vector directly supplies two B
  // operands. Four independent accumulation chains consume the two
  // token groups (x/y) and the lower/upper depth halves (0/1). Combine
  // the matching halves in FP32; cross terms aren't used.
  float x0[4] = {}, x1[4] = {}, y0[4] = {}, y1[4] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const u32* q = query + 8 * i;
    mma(x0, q[0], q[1], q[2], q[3], k.x[i].x, k.x[i].y);
    mma(y0, q[0], q[1], q[2], q[3], k.y[i].x, k.y[i].y);
    mma(x1, q[0], q[1], q[2], q[3], k.x[i + 4].x, k.x[i + 4].y);
    mma(y1, q[0], q[1], q[2], q[3], k.y[i + 4].x, k.y[i + 4].y);
    mma(x0, q[4], q[5], q[6], q[7], k.x[i].z, k.x[i].w);
    mma(y0, q[4], q[5], q[6], q[7], k.y[i].z, k.y[i].w);
    mma(x1, q[4], q[5], q[6], q[7], k.x[i + 4].z, k.x[i + 4].w);
    mma(y1, q[4], q[5], q[6], q[7], k.y[i + 4].z, k.y[i + 4].w);
  }
  k.load(base, next, r, c);
  float s[4] = {x0[0] + x1[2], x0[1] + x1[3], y0[0] + y1[2], y0[1] + y1[3]};
  uint2 p = update(a, out, mx, sum, s, mask, c);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncwarp();
  if constexpr (PackV)
    add_compact_pv(out, sm, lane, p);
  else
    add_pv<false>(out, sm, lane, p, nullptr, {});
}

constexpr int PrefixWarps = 4;
// All warps in the CTA share the same contiguous 16 tokens. Paired K
// already has neighboring tokens in complementary banks. For token-major
// K, swap 64-byte halves in odd rows to obtain the same bank separation.
template <int Group>
D void copy_prefix(uint4* ring, const uint4* base, int pos, int end) {
  if (pos < end) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    u32 dst = __cvta_generic_to_shared(ring + (pos & 63) * 64);
    static_assert(16 % PrefixWarps == 0);
#pragma unroll
    for (int i = 0; i < 16 / PrefixWarps; ++i) {
      int t = warp + i * PrefixWarps;
      const uint4* src = base + (pos + t) * 64 + lane;
      int col = Group == 1 ? (lane ^ ((t & 1) * 4)) : lane;
      u32 kd = dst + (t * 32 + col) * 16;
      u32 vd = dst + (512 + t * 32 + (lane ^ (t & 7))) * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(kd), "l"(src) : "memory");
      // Zero-fill unused V positions, which may hold uninitialized data.
      asm volatile(
          "{ .reg .pred pad; setp.ge.s32 pad, %2, %3;\n\t"
          "cp.async.cg.shared.global [%0], [%1], 16, pad; }" ::"r"(vd),
          "l"(src + 32), "r"(pos + t), "r"(end)
          : "memory");
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// One packed pair of adjacent output dimensions, with the sigmoid and
// final multiply in FP32. The attention values have already rounded to BF16.
D u32 gated(u32 value, u32 gate) {
  float a = __uint_as_float(value << 16);
  float b = __uint_as_float(value & 0xffff0000u);
  float ga = __uint_as_float(gate << 16);
  float gb = __uint_as_float(gate & 0xffff0000u);
  return pack(a * (1.f / (1.f + expf(-ga))), b * (1.f / (1.f + expf(-gb))));
}

D void finish(const Args& a, long long start, float* out, float sum, int lane, uint4* stage,
              u32 sm) {
  int c = lane % 4;
  // Issue all gate loads together, before normalization and transpose.
  uint4 gates[8];
#pragma unroll
  for (int head = 0; head < 8; ++head)
    gates[head] = ((const uint4*)a.gate)[start / 8 + head * 32 + lane];
  sum += __shfl_xor_sync(FULL, sum, 1);
  sum += __shfl_xor_sync(FULL, sum, 2);
  float norm = sum > 0 ? a.vscale / sum : 0.f;
  float den[2] = {__shfl_sync(FULL, norm, 8 * c), __shfl_sync(FULL, norm, 8 * c + 4)};
// Reuse the V buffer to transpose the rounded tiles from
// [dimension,head] to [head,dimension]. XOR the head into the vector
// index to avoid shared bank conflicts in both directions.
#pragma unroll
  for (int i = 0; i < 32; i += 4) {
    u32 values[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      values[j] = pack(out[2 * (i + j)] * den[0], out[2 * (i + j) + 1] * den[1]);
    int head = lane & 7;
    u32 addr = sm + (head * 32 + ((i + lane / 8) ^ head)) * 16;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(addr),
                 "r"(values[0]), "r"(values[1]), "r"(values[2]), "r"(values[3])
                 : "memory");
  }
  __syncwarp();
#pragma unroll
  for (int head = 0; head < 8; ++head) {
    long long offset = start / 8 + head * 32 + lane;
    uint4 value = stage[head * 32 + (lane ^ head)];
    uint4 g = gates[head];
    ((uint4*)a.out)[offset] = make_uint4(gated(value.x, g.x), gated(value.y, g.y),
                                         gated(value.z, g.z), gated(value.w, g.w));
  }
}

// Warp-local attention for arbitrary selections.
template <int Group, Packing Layout, bool CacheTable, bool SharedTable = false,
          bool StagedQ = false>
D void attend_row(const Args& a, int row, int h, int lane, uint4* stage,
                  const int* deltas = nullptr, const uint4* staged_q = nullptr) {
  u32 sm = __cvta_generic_to_shared(stage);
  int r = lane / 4, c = lane % 4;
  long long start = ((long long)row * a.heads + h) * 8 * 256;
  // A failed prefix check leaves both Q rows resident in separate scratch.
  // Otherwise share the V buffer with the Q prologue, one head per copy.
  if constexpr (!StagedQ) {
#pragma unroll
    for (int head = 0; head < 8; ++head) {
      u32 dst = sm + (head * 32 + (lane ^ head)) * 16;
      auto src = (const uint4*)a.q + start / 8 + head * 32 + lane;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  // Fetch the first two tiles together with the request and row count.
  // These reads only depend on shape, not on the result of another load.
  const int* selection = a.indices + (long long)row * (a.width + 1);
  int request = a.req[row];
  // Cache short page tables in the warp, one translation per lane. With
  // at most 32 pages and the workspace cap, all deltas fit int32.
  int entry = INT_MIN;
  if (CacheTable && unsigned(request) < unsigned(a.requests) && lane < a.pages) {
    int b = a.table[(long long)request * a.pages + lane];
    if (unsigned(b) < unsigned(a.blocks)) entry = (b - lane) * a.page + Group;
  }
  int valid = selection[a.width];
  int initial = selection[min(lane, a.width)];
  int count = unsigned(request) < unsigned(a.requests) ? min(a.width, valid) : 0;
  initial = lane < count ? initial : -1;
  int pitch = Group == 1 ? a.blocks * a.page + 1 : workspace_rows(a.blocks * a.page);
  constexpr bool PackV = packs_v(Layout);
  constexpr bool PackK = packs_k(Layout);
  auto base = (const uint4*)a.workspace + (long long)h * pitch * row_vectors(PackK, PackV);
  float out[64] = {}, mx = -CUDART_INF_F, sum = 0.f;
  // With packed K, broadcast uint4 offsets rather than token numbers.
  // Both operands can use the result and zero remains the padding marker.
  constexpr int step = PackK ? row_vectors(PackK, PackV) : 1;
  const int* trans = nullptr;
  if constexpr (SharedTable)
    trans = deltas + (unsigned(request) < unsigned(a.requests) ? request * a.pages : 0);
  int idx = step * resolve<Group, CacheTable, SharedTable>(
                       a, request, entry, __shfl_sync(FULL, initial, lane % 16), trans);
  int ahead = __shfl_sync(FULL, initial, 16 + lane % 16);
  // Loop-carried K overlaps the next tile's loads with softmax and PV.
  KTile<Group, PackK, PackV, false> first;
  first.load(base, idx, r, c);
  u32 query[32];
  u32 qsm = sm;
  if constexpr (StagedQ) {
    qsm = __cvta_generic_to_shared(staged_q);
  } else {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
  }
#pragma unroll
  for (int i = 0; i < 32; i += 4) {
    int head = lane & 7;
    // MMA rows 0..7 hold Q[:,:128], rows 8..15 hold Q[:,128:].
    int vec = i / 2 + lane / 16 + ((lane / 8) & 1) * 16;
    u32 addr = qsm + (head * 32 + (vec ^ head)) * 16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(query[i]), "=r"(query[i + 1]), "=r"(query[i + 2]), "=r"(query[i + 3])
                 : "r"(addr)
                 : "memory");
  }
  __syncwarp();
  auto gather = [&](auto scaled_q_tag, const auto& tile0) {
    constexpr bool ScaledQ = decltype(scaled_q_tag)::value;
    KTile<Group, PackK, PackV, ScaledQ> k;
    if constexpr (ScaledQ) {
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        k.x.p[i] = tile0.x.p[i];
        k.y.p[i] = tile0.y.p[i];
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) query[i] = shift_pair(query[i], 0x77807780u);
    } else {
      k = tile0;
    }
#pragma unroll 1
    for (int pos = 0; pos < count; pos += 16) {
      int next = step * resolve<Group, CacheTable, SharedTable>(a, request, entry, ahead, trans);
      // Lane c in each quad scores token pairs [2c,2c+1] and [2c+8,2c+9].
      u32 mask = __ballot_sync(FULL, idx != 0) >> (2 * c);
      copy_tile<PackK, PackV>(sm, base + vectors(PackK), idx, lane);
      ahead = logical(a, row, pos + 32 + (lane % 16), count);
      idx = next;
      accumulate<Group>(a, k, query, out, mx, sum, mask, base, next, sm, lane);
      __syncwarp();
    }
  };
  if constexpr (PackK) {
    // Move the exact 2^112 factor from every K to Q once. BF16 inputs
    // below 2^16 have enough exponent range. Preserve the original path
    // for non-finite, subnormal, or larger inputs, uniformly per warp.
    u32 unsafe = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      u32 v = query[i] & 0x7fff7fffu;
      // Each half of v is <= 0x7fff, so the additions cannot carry
      // between halves. The top bit marks >=0x4780 or [1,0x7f].
      unsafe |= (v + 0x38803880u) | ((v + 0x7fff7fffu) ^ (v + 0x7f807f80u));
    }
    if (__any_sync(FULL, unsafe & 0x80008000u))
      gather(std::false_type{}, first);
    else
      gather(std::true_type{}, first);
  } else {
    gather(std::false_type{}, first);
  }
  finish(a, start, out, sum, lane, stage, sm);
}

// Compare whole vectors from both rows, then verify every remaining index
// with scalar loads. Handling the (possibly unequal) tails separately
// avoids predication on the main loads. Called only after count validation.
D bool identity_prefixes(const int* s0, const int* s1, int n0, int n1, int lane) {
  bool aligned = ((uintptr_t(s0) | uintptr_t(s1)) & 15) == 0;
  int common = aligned ? (min(n0, n1) & ~3) : 0;
  u32 diff = 0;
  // Both tails normally fit in one warp iteration. This also covers
  // both full rows if either address doesn't permit a vector access.
  for (int i = common + lane; i < max(n0, n1); i += 32) {
    if (i < n0) diff |= s0[i] ^ i;
    if (i < n1) diff |= s1[i] ^ i;
  }
#pragma unroll 8
  for (int i = 4 * lane; i < common; i += 128) {
    int4 a = ((const int4*)s0)[i / 4];
    int4 b = ((const int4*)s1)[i / 4];
    diff |= (a.x ^ i) | (a.y ^ (i + 1)) | (a.z ^ (i + 2)) | (a.w ^ (i + 3));
    diff |= (b.x ^ i) | (b.y ^ (i + 1)) | (b.z ^ (i + 2)) | (b.w ^ (i + 3));
  }
  return diff == 0;
}

// Both queries exist whether or not the prefix test succeeds. Overlap
// their transfer with the selection checks, then drain before either path.
D void stage_pair(const Args& a, uint4* stage, int row, int lane) {
  long long start = ((long long)row * a.heads + blockIdx.y) * 8 * 256;
  long long stride = (long long)a.heads * 8 * 256;
  u32 sm = __cvta_generic_to_shared(stage);
#pragma unroll
  for (int h = 0; h < 16; ++h) {
    u32 dst = sm + (h * 32 + (lane ^ (h & 7))) * 16;
    auto src = (const uint4*)a.q + (start + (h / 8) * stride) / 8 + (h & 7) * 32 + lane;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// For two rows, all sixteen M positions are useful. Accumulate first and
// second halves of the depth separately like the single-row path.
template <int Group>
D void prefix_pair(const Args& a, uint4* ring, const uint4* base, int row, int end, int n0, int n1,
                   int lane) {
  int warp = threadIdx.x / 32, r = lane / 4, c = lane % 4;
  long long start = ((long long)row * a.heads + blockIdx.y) * 8 * 256;
  long long stride = (long long)a.heads * 8 * 256;
  // Q occupies only slots 2 and 3, so start filling the first half of
  // the ring while moving Q from shared memory into registers.
  static_assert(PrefixWarps * 512 <= 2048);
  auto stage = ring + 2048 + warp * 512;
  u32 sm = __cvta_generic_to_shared(stage);
  copy_prefix<Group>(ring, base, 0, end);
  copy_prefix<Group>(ring, base, 16, end);
  u32 query[64];
#pragma unroll
  for (int i = 0; i < 64; i += 4) {
    int vec = i / 2 + lane / 16;
    u32 addr = sm + ((lane & 15) * 32 + (vec ^ (lane & 7))) * 16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(query[i]), "=r"(query[i + 1]), "=r"(query[i + 2]), "=r"(query[i + 3])
                 : "r"(addr)
                 : "memory");
  }
  __syncthreads();
  float out0[64] = {}, out1[64] = {};
  float mx0 = -CUDART_INF_F, mx1 = -CUDART_INF_F, sum0 = 0.f, sum1 = 0.f;
  copy_prefix<Group>(ring, base, 32, end);
#pragma unroll 1
  for (int pos = 0; pos < end; pos += 16) {
    // Four 16-KiB slots. Wait for the oldest of three pending copies;
    // synchronize all readers before recycling the preceding tile's slot.
    // copy_prefix commits empty groups during pipeline drain.
    asm volatile("cp.async.wait_group 2;" ::: "memory");
    __syncthreads();
    copy_prefix<Group>(ring, base, pos + 48, end);
    auto tile = ring + (pos & 63) * 64;
    float x[2][4] = {}, y[2][4] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int off = Group == 1 ? r * 32 + ((i * 4 + c) ^ ((r & 1) * 4))
                           : ((r & ~1) + i / 4) * 32 + (i % 4) * 8 + (r & 1) * 4 + c;
      uint4 l = tile[off], u = tile[off + 256];
      const u32* q = query + 8 * i;
      mma(x[i / 4], q[0], q[1], q[2], q[3], l.x, l.y);
      mma(y[i / 4], q[0], q[1], q[2], q[3], u.x, u.y);
      mma(x[i / 4], q[4], q[5], q[6], q[7], l.z, l.w);
      mma(y[i / 4], q[4], q[5], q[6], q[7], u.z, u.w);
    }
    float s0[4] = {x[0][0] + x[1][0], x[0][1] + x[1][1], y[0][0] + y[1][0], y[0][1] + y[1][1]};
    float s1[4] = {x[0][2] + x[1][2], x[0][3] + x[1][3], y[0][2] + y[1][2], y[0][3] + y[1][3]};
    uint2 p0 = update(a, out0, mx0, sum0, s0, __ballot_sync(FULL, pos + lane < n0) >> (2 * c), c);
    uint2 p1 = update(a, out1, mx1, sum1, s1, __ballot_sync(FULL, pos + lane < n1) >> (2 * c), c);
    add_pv<true>(out0, __cvta_generic_to_shared(tile + 512), lane, p0, out1, p1);
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  finish(a, start, out0, sum0, lane, stage, sm);
  __syncwarp();
  finish(a, start + stride, out1, sum1, lane, stage, sm);
}

template <int Group, int Warps, Packing Layout, bool CacheTable, bool Paired>
__global__ void attend(const Args a) {
  extern __shared__ uint4 stages[];
  constexpr bool SharedTable = Layout == Packing::KV && !CacheTable;
  int warp = Warps == 1 ? 0 : threadIdx.x / 32;
  int lane = Warps == 1 ? threadIdx.x : threadIdx.x % 32;
  if constexpr (Paired) {
    static_assert(Warps == PrefixWarps && CacheTable);
    // Mirror consecutive KV heads so that increasing causal lengths are
    // followed by decreasing ones instead of a long tail in every head.
    int tile = (blockIdx.y & 1) ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
    // For multiple requests, interleave equally sized ranges to group
    // CTAs by estimated prefix length. This permutation is bijective
    // even when the actual requests are uneven or interleaved.
    if (Group == 2 && a.requests > 1 && gridDim.x % a.requests == 0) {
      int span = gridDim.x / a.requests;
      tile = (unsigned(tile) % a.requests) * span + unsigned(tile) / a.requests;
    }
    int row = tile * (2 * Warps) + warp * 2;
    int last = (tile + 1) * (2 * Warps) - 1;
    auto pair_q = stages + 2048 + warp * 512;
    stage_pair(a, pair_q, row, lane);
    // The last row's count is only a proposed upper bound. The vote
    // verifies every selection, request, count and mapping before use.
    int req = a.req[last];
    int b =
        unsigned(req) < unsigned(a.requests) && a.pages ? a.table[(long long)req * a.pages] : -1;
    int end = a.indices[(long long)last * (a.width + 1) + a.width];
    bool ok = unsigned(b) < unsigned(a.blocks) && end > 0 && end <= a.page && end <= a.width;
    const int* s0 = a.indices + (long long)row * (a.width + 1);
    const int* s1 = s0 + a.width + 1;
    int n0 = s0[a.width], n1 = s1[a.width];
    ok &= req == a.req[row] && req == a.req[row + 1] && n0 >= 0 && n1 >= 0 && max(n0, n1) <= end;
    if (ok) ok = identity_prefixes(s0, s1, n0, n1, lane);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    if (__syncthreads_and(ok)) {
      int pitch = Group == 1 ? a.blocks * a.page + 1 : workspace_rows(a.blocks * a.page);
      long long start = (long long)blockIdx.y * pitch + (long long)b * a.page + Group;
      prefix_pair<Group>(a, stages, (const uint4*)a.workspace + start * 64, row, end, n0, n1, lane);
    } else {
#pragma unroll 1
      for (int j = 0; j < 2; ++j) {
        attend_row<Group, Packing::Plain, true, false, true>(
            a, row + j, blockIdx.y, lane, stages + warp * 512, nullptr, pair_q + j * 256);
        __syncwarp();
      }
    }
  } else {
    int* deltas = nullptr;
    if constexpr (SharedTable) {
      // Store translations for all requests, so a CTA may cross request
      // boundaries. The 8192-entry limit and 160K physical row bound
      // ensure page offsets, signed deltas, and logical span fit int32.
      deltas = (int*)(stages + Warps * 512);
      int entries = a.requests * a.pages;
#pragma unroll 8
      for (int i = threadIdx.x; i < entries; i += Warps * 32) {
        int b = a.table[i];
        int j = a.requests == 1 ? i : unsigned(i) % unsigned(a.pages);
        deltas[i] = unsigned(b) < unsigned(a.blocks) ? (b - j) * a.page + Group : INT_MIN;
      }
      // All warps participate, even on a partial final block.
      __syncthreads();
    }
    int row = blockIdx.x * Warps + warp;
    if (Warps > 1 && row >= a.rows) return;
    attend_row<Group, Layout, CacheTable, SharedTable>(a, row, blockIdx.y, lane,
                                                       stages + warp * 512, deltas);
  }
}

template <int Group, int Warps, Packing Layout, bool CacheTable, bool Paired>
inline cudaError_t launch_attention(Args a, cudaStream_t stream, int device_id) {
  constexpr int rows = Paired ? 2 * Warps : Warps;
  dim3 tiles((a.rows + rows - 1) / rows, a.active);
  constexpr int scratch = Paired ? 64 * 1024 : Warps * 16 * 32 * sizeof(uint4);
  constexpr bool shared = Layout == Packing::KV && !CacheTable;
  constexpr int max_bytes = scratch + (shared ? sizeof(int) * MaxSharedPages : 0);
  int bytes = scratch + (shared ? sizeof(int) * a.requests * a.pages : 0);
  if constexpr (max_bytes > 48 * 1024) {
    static std::atomic<uint64_t> configured_devices{0};
    const bool trackable = device_id >= 0 && device_id < 64;
    const uint64_t bit = trackable ? (uint64_t{1} << device_id) : 0;
    if (!trackable || (configured_devices.load(std::memory_order_acquire) & bit) == 0) {
      cudaError_t err =
          cudaFuncSetAttribute(attend<Group, Warps, Layout, CacheTable, Paired>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, max_bytes);
      if (err != cudaSuccess) return err;
      if (trackable) configured_devices.fetch_or(bit, std::memory_order_release);
    }
  }
  attend<Group, Warps, Layout, CacheTable, Paired><<<tiles, Warps * 32, bytes, stream>>>(a);
  return cudaGetLastError();
}

template <int Group, int Warps, Packing Layout, bool CacheTable, bool Paired = false>
inline cudaError_t launch_kernel(Args a, cudaStream_t stream, int device_id) {
  // The dispatch cap of 160K token-heads implies page <= 2 if blocks > 65535.
  dim3 grid =
      a.blocks > 65535 ? dim3(a.blocks, a.active) : dim3((a.page + 3) / 4, a.active, a.blocks);
  static_assert(Layout == Packing::Plain || (Group == 1 && !Paired));
  if (a.pool) {
    int* slots = (int*)((uint4*)a.workspace + workspace_vectors(a, Layout));
    expand<Group, packs_k(Layout), packs_v(Layout), true><<<grid, 128, 0, stream>>>(a, slots);
    a.table = slots;
  } else {
    expand<Group, packs_k(Layout), packs_v(Layout), false><<<grid, 128, 0, stream>>>(a, nullptr);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  if constexpr (Group == 1 && Warps == 8 && CacheTable && Layout == Packing::Plain) {
    // A long chunk filling much of its logical capacity may start with
    // causal prefixes. Probe at most one selection width of whole CTAs;
    // the device still verifies every index and gathers normally on a miss.
    constexpr int rowsPerPairBlock = 2 * PrefixWarps;
    int probe = a.width / rowsPerPairBlock * rowsPerPairBlock;
    if (a.page % 16 == 0 && a.page >= a.width && a.rows >= 2LL * a.width &&
        (long long)a.pages * a.page <= 2LL * a.rows &&
        (long long)probe * a.heads >= (long long)a.sms * rowsPerPairBlock) {
      Args leading = a;
      leading.rows = probe;
      err =
          launch_attention<1, PrefixWarps, Packing::Plain, true, true>(leading, stream, device_id);
      if (err != cudaSuccess) return err;
      long long skip = (long long)probe * a.heads * 8 * 256;
      a.q = (const bf*)a.q + skip;
      a.gate = (const bf*)a.gate + skip;
      a.out = (bf*)a.out + skip;
      a.req += probe;
      a.indices += (long long)probe * (a.width + 1);
      a.rows -= probe;
    }
  }
  return launch_attention<Group, Warps, Layout, CacheTable, Paired>(a, stream, device_id);
}

template <int Group, int Warps>
inline cudaError_t launch_plain(Args a, cudaStream_t stream, int device_id) {
  if (a.pages <= 32) return launch_kernel<Group, Warps, Packing::Plain, true>(a, stream, device_id);
  return launch_kernel<Group, Warps, Packing::Plain, false>(a, stream, device_id);
}

inline cudaError_t launch_qsa(Args a, cudaStream_t stream, int device_id) {
  // With s = ceil(log2(page)), M = ceil(2^(31+s)/page) fits uint32.
  // For x < 2^31, x*M/2^(31+s) exceeds x/page by less than 2^-s
  // (at most 1/page), so the integer quotient never rounds up.
  a.page_shift = a.page == 1 ? 0 : 32 - __builtin_clz(unsigned(a.page - 1));
  a.page_mul = ((1ull << (31 + a.page_shift)) + a.page - 1) / a.page;
  // Estimate parallelism without inspecting device-side indices. Register
  // usage limits residency to one eight-warp block per SM on Hopper.
  const int sms = a.sms;
  long long tiles = (long long)((a.rows + 7) / 8) * a.heads;
  if ((long long)a.pages * a.page <= 2LL * a.width) {
    // Only full groups for the block-wide check; aligned pages keep the
    // last 16-token load in bounds and preserve packed K pair alignment.
    if (a.pages <= 32 && a.page % 16 == 0 && a.rows % (2 * PrefixWarps) == 0 && tiles >= 2 * sms)
      return launch_kernel<2, PrefixWarps, Packing::Plain, true, true>(a, stream, device_id);
    return launch_plain<2, 1>(a, stream, device_id);
  }
  if (tiles < 3 * sms / 4) {
    // Too little parallelism for an eight-warp grid.
    return launch_plain<1, 1>(a, stream, device_id);
  }
  switch (packing_for(a)) {
    case Packing::K:
      return launch_kernel<1, 8, Packing::K, false>(a, stream, device_id);
    case Packing::V:
      return launch_kernel<1, 8, Packing::V, true>(a, stream, device_id);
    case Packing::KV:
      // Stream order lets the next expand reuse the entire scratch,
      // including the optional slot table, once attention is finished.
      for (int h = 0; h < a.heads; h += a.active) {
        Args part = a;
        part.k += (long long)h * a.ds[2];
        part.v += (long long)h * a.ds[2];
        part.ks += (long long)h * a.ss[2];
        part.vs += (long long)h * a.ss[2];
        part.q = (const bf*)a.q + (long long)h * 8 * 256;
        part.gate = (const bf*)a.gate + (long long)h * 8 * 256;
        part.out = (bf*)a.out + (long long)h * 8 * 256;
        cudaError_t err = a.pages <= 32
                              ? launch_kernel<1, 8, Packing::KV, true>(part, stream, device_id)
                              : launch_kernel<1, 8, Packing::KV, false>(part, stream, device_id);
        if (err != cudaSuccess) return err;
      }
      return cudaSuccess;
    case Packing::Plain:
      return launch_kernel<1, 8, Packing::Plain, true>(a, stream, device_id);
  }
  return cudaSuccess;
}

#undef D

}  // namespace qsa_sparse_paged_sm90
}  // namespace flashinfer
