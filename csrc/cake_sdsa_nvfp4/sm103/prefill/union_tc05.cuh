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
// sm_103a "prefill" (Kernel Factory campaign sdsa2-prefill-gb300, candidate sdsa_nvfp4_union_tc05):
// SDSA prefill attention over an NVFP4 KV cache with the stock arithmetic. Per pass over whole
// requests, three kernels:
//  1. UnionKernel: one CTA per group of 4 consecutive rows of a request. Dedups the group's keys
//  with
//     a shared-memory hash table (key -> 4-bit row mask), orders the union by row pattern (keys all
//     rows share first, then each row's private keys) and writes it (key indices + masks + count)
//     into the group's own output rows, which the attention kernel overwrites last. It flags every
//     key it uses in a per-(request, position) flag array.
//  2. ConvertKernel: every flagged key of the pass to FP8, once, into a workspace indexed by
//     (request, position): RN_satfinite_E4M3(fl32(e2m1 * sf) * fl32(1/6)) from an 8-entry
//     per-scale table (the stock conversion, bit-exact).
//  3. AttnKernel (persistent): per group, 4 rows x 32 heads = 128 query rows (TMEM lanes) against
//     the union in tiles of 128 keys. 8 softmax warps (two per row, one thread per head and column
//     half), 1 MMA warp (tcgen05.mma kind::f8f6f4, FP32 accumulators in TMEM: S double-buffered,
//     O 256 columns), 4 producer warps (cp.async gathers of the FP8 K/V rows into 128B-swizzled
//     shared memory). Online softmax against the exact running max; P = RN_satfinite_E4M3(448 p),
//     with 448 p computed as exp2(s c - m c + log2 448); l over the unrounded 448 p.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>

namespace flashinfer {
namespace sdsa_nvfp4 {
namespace prefill_tc05 {

constexpr int TOPK = 2048;
constexpr int HEADS = 32;
constexpr int HDIM = 256;
constexpr int GROUP_ROWS = 4;
constexpr int UMAX = GROUP_ROWS * TOPK;  // 8192
constexpr int HT = 16384;                // hash table entries
constexpr int TILE_N = 128;
constexpr int PAGE_BYTES = 18432;
constexpr int KV_ROW = 512;  // FP8 workspace bytes per key: K 256 | V 256
// Output bytes per query row: a group's union (int32 key indices, uint8 row masks, int32 count:
// at most 5 * 2048 + 4 bytes per row) fits its own output rows.
constexpr int OUT_ROW_BYTES = HEADS * HDIM * 2;
static_assert(5 * TOPK + 4 <= OUT_ROW_BYTES, "a group's union must fit its output rows");

// The union of group g's rows [r0, r0 + nrows) of request b, in those rows of the output:
// key indices int32[cap], row masks uint8[cap], count int32; cap = nrows * TOPK (a multiple of the
// key tile, so the union padded to whole tiles fits).
struct GroupUnion {
  int* keys;
  uint8_t* masks;
  int* count;
};
__device__ __forceinline__ GroupUnion group_union(void* out, int rows, int b, int r0, int nrows) {
  uint8_t* base = static_cast<uint8_t*>(out) + ((size_t)b * rows + r0) * OUT_ROW_BYTES;
  const size_t cap = (size_t)nrows * TOPK;
  return {reinterpret_cast<int*>(base), base + 4 * cap, reinterpret_cast<int*>(base + 5 * cap)};
}

// ------------------------------------------------------------------------------------------------
// PTX helpers
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ bool mbar_try_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, "
      "0, p;\n}\n"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, "
      "1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_try_wait(bar, parity)) {
  }
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

// SMEM matrix descriptor, 128B swizzle (layout type 2), version 1 (sm100).
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)((lbo >> 4) & 0x3FFF) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)1 << 46;
  d |= (uint64_t)2 << 61;
  return d;
}
// Instruction descriptor, kind::f8f6f4, E4M3 x E4M3 -> F32.
__host__ __device__ constexpr uint32_t make_idesc(int M, int N, int b_mn_major) {
  return (1u << 4)                       // D = F32
         | (0u << 7) | (0u << 10)        // A, B = E4M3
         | ((uint32_t)b_mn_major << 16)  // B major
         | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ void mma_f8(uint32_t d_tmem, uint64_t adesc, uint64_t bdesc,
                                       uint32_t idesc, uint32_t accum) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
      " tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n}\n" ::"r"(d_tmem),
      "l"(adesc), "l"(bdesc), "r"(idesc), "r"(accum)
      : "memory");
}
__device__ __forceinline__ void mma_commit(uint32_t bar) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar)
      : "memory");
}

#define TMEM_LD32(taddr, r)                                                                        \
  asm volatile(                                                                                    \
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "                                                    \
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%"                           \
      "18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"                            \
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),        \
        "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]),    \
        "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), \
        "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), \
        "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])                                         \
      : "r"(taddr)                                                                                 \
      : "memory")

#define TMEM_ST32(taddr, r)                                                                   \
  asm volatile(                                                                               \
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "                                         \
      "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%"                             \
      "17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(taddr),        \
      "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), \
      "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]),       \
      "r"(r[15]), "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]),     \
      "r"(r[22]), "r"(r[23]), "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]),     \
      "r"(r[29]), "r"(r[30]), "r"(r[31])                                                      \
      : "memory")

// tcgen05.wait::ld that the compiler cannot move register uses above: the loaded registers are
// in/out operands.
#define TMEM_WAIT_LD_DEP(r)                                                                    \
  asm volatile("tcgen05.wait::ld.sync.aligned;"                                                \
               : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]), "+r"(r[4]), "+r"(r[5]),       \
                 "+r"(r[6]), "+r"(r[7]), "+r"(r[8]), "+r"(r[9]), "+r"(r[10]), "+r"(r[11]),     \
                 "+r"(r[12]), "+r"(r[13]), "+r"(r[14]), "+r"(r[15]), "+r"(r[16]), "+r"(r[17]), \
                 "+r"(r[18]), "+r"(r[19]), "+r"(r[20]), "+r"(r[21]), "+r"(r[22]), "+r"(r[23]), \
                 "+r"(r[24]), "+r"(r[25]), "+r"(r[26]), "+r"(r[27]), "+r"(r[28]), "+r"(r[29]), \
                 "+r"(r[30]), "+r"(r[31])                                                      \
               :                                                                               \
               : "memory")

__device__ __forceinline__ void tmem_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

// 8 E2M1 values (one 32-bit word, value i in nibble i) with E4M3 scale byte sb -> 8 E4M3 bytes, in
// order. Each byte is RN_satfinite_E4M3(fl32(e2m1 * sf) * fl32(1/6)): the magnitude from the
// per-scale table of the 8 magnitudes times |sf|, the sign the code's sign XOR the scale's (zeros
// included, as the product's sign is).
__device__ __forceinline__ uint2 nvfp4x8_to_e4m3(uint32_t w, uint32_t sb) {
  __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(sb & 0x7Fu), __NV_E4M3);
  const float sf = __half2float(__half(hr));  // |sf|
  const uint32_t scale_sign = (sb & 0x80u) ? 0x80808080u : 0u;
  const float c6 = 1.0f / 6.0f;
  const float a = __fmul_rn(sf, c6);                   // |e2m1| = 1
  const float b = __fmul_rn(__fmul_rn(sf, 1.5f), c6);  // |e2m1| = 1.5
  // magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}: power-of-two multiples of a or b are exact in FP32
  const uint32_t lut_lo = f2_to_e4m3x2(0.0f, 0.5f * a) | (f2_to_e4m3x2(a, b) << 16);
  const uint32_t lut_hi =
      f2_to_e4m3x2(2.0f * a, 2.0f * b) | (f2_to_e4m3x2(4.0f * a, 4.0f * b) << 16);
  uint2 out;
  {
    const uint32_t mag = prmt(lut_lo, lut_hi, w & 0x7777u);
    const uint32_t pos =
        prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, w & 0xFFFFu);           // 0x7F positive, 0x00 negative
    out.x = (mag | (~(pos << 7) & 0x80808080u)) ^ scale_sign;  // bit 0 of each byte -> sign
  }
  {
    const uint32_t wh = w >> 16;
    const uint32_t mag = prmt(lut_lo, lut_hi, wh & 0x7777u);
    const uint32_t pos = prmt(0x7F7F7F7Fu, 0x7F7F7F7Fu, wh);
    out.y = (mag | (~(pos << 7) & 0x80808080u)) ^ scale_sign;
  }
  return out;
}

// ------------------------------------------------------------------------------------------------
// Kernel 1: union + conversion
// ------------------------------------------------------------------------------------------------
constexpr int UNION_THREADS = 1024;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;
constexpr int PER_THREAD = UMAX / UNION_THREADS;   // 16
constexpr int SMEM_UNION = HT * 4 + 2 * UMAX * 2;  // hash table + key list + sorted key list

__device__ __forceinline__ uint32_t hash_pos(uint32_t p) { return (p * 2654435761u) >> (32 - 14); }

// Grid: the pass's groups, from group g_begin (request b_begin's first). A key's index is
// (b - b_begin) * keyspace + position, keyspace = the block table's width in tokens; positions
// outside [0, keyspace) count as padding.
__global__ void __launch_bounds__(UNION_THREADS, 2)
    UnionKernel(const int* __restrict__ positions, int rows, int groups_per_req, int keyspace,
                int g_begin, int b_begin, void* out, uint8_t* __restrict__ flags) {
  constexpr int NW =
      UNION_THREADS / 32;  // 16 warps; warp w inserts positions of its own lanes only
  extern __shared__ uint32_t usmem[];
  uint32_t* table = usmem;  // HT entries: (pos << 4) | row mask
  uint16_t* ulist =
      reinterpret_cast<uint16_t*>(usmem + HT);  // per warp: table index of keys it added
  uint16_t* usort = ulist + UMAX;               // all keys in pattern order
  __shared__ int wcnt[NW][16];                  // per warp, per pattern: count, then running cursor
  __shared__ int tot;
  const int tid = threadIdx.x;
  const unsigned lane = tid & 31;
  const int warp = tid >> 5;
  const int g = g_begin + blockIdx.x;
  const int b = g / groups_per_req;
  const int r0 = (g % groups_per_req) * GROUP_ROWS;
  const int nrows = min(GROUP_ROWS, rows - r0);
  const int* pos_base = positions + ((size_t)b * rows + r0) * TOPK;
  const GroupUnion gu = group_union(out, rows, b, r0, nrows);
  const int key_base = (b - b_begin) * keyspace;

  int pv[PER_THREAD];
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) {
    const int i = tid + k * UNION_THREADS;
    const int p = (i < nrows * TOPK) ? __ldg(pos_base + i) : -1;
    pv[k] = (p < keyspace) ? p : -1;
  }
  for (int i = tid; i < HT; i += UNION_THREADS) table[i] = EMPTY;
  __syncthreads();

  // insert: the table maps each key to the mask of the group's rows that select it
#pragma unroll 1
  for (int k = 0; k < PER_THREAD; ++k) {
    const int p = pv[k];
    if (p >= 0) {
      const uint32_t bit = 1u << ((tid + k * UNION_THREADS) / TOPK);
      uint32_t h = hash_pos((uint32_t)p);
      while (true) {
        uint32_t cur = table[h];
        if (cur == EMPTY) {
          const uint32_t old = atomicCAS(&table[h], EMPTY, ((uint32_t)p << 4) | bit);
          if (old == EMPTY) break;
          cur = old;
        }
        if ((cur >> 4) == (uint32_t)p) {
          atomicOr(&table[h], bit);
          break;
        }
        h = (h + 1) & (HT - 1);
      }
    }
  }
  __syncthreads();  // masks are final

  // Each key goes to the list of the warp holding it in the first row that selects it, in the
  // order of the positions: the union's order (hence the summation order) does not depend on
  // which thread inserted a key first, so results are deterministic.
  uint16_t* mylist = ulist + warp * (32 * PER_THREAD);
  int len = 0;
#pragma unroll 1
  for (int k = 0; k < PER_THREAD; ++k) {
    const int p = pv[k];
    bool own = false;
    uint32_t h = 0;
    if (p >= 0) {
      h = hash_pos((uint32_t)p);
      while ((table[h] >> 4) != (uint32_t)p) h = (h + 1) & (HT - 1);
      const int row = (tid + k * UNION_THREADS) / TOPK;
      own = __ffs(table[h] & 15) - 1 == row;
    }
    const unsigned om = __ballot_sync(0xFFFFFFFFu, own);
    if (own) mylist[len + __popc(om & ((1u << lane) - 1))] = (uint16_t)h;
    len += __popc(om);
  }
  __syncwarp();

  // per-warp pattern counts (the leader of each pattern updates the warp's counter: no atomics)
  if (lane < 16) wcnt[warp][lane] = 0;
  __syncwarp();
  for (int i0 = 0; i0 < len; i0 += 32) {
    const int i = i0 + lane;
    const bool valid = i < len;
    const int m = valid ? (int)(table[mylist[i]] & 15) : 16;
    const unsigned peers = __match_any_sync(0xFFFFFFFFu, m);
    if (valid && (unsigned)(__ffs(peers) - 1) == lane)
      wcnt[warp][m] += __popc(peers);  // one leader per pattern
    __syncwarp();
  }
  __syncthreads();
  if (tid < 32) {
    // order: keys of all rows, then each row's private keys, then mixed patterns; warps in order
    // within a pattern lane m: pattern m's total and per-warp exclusive offsets; then a scan over
    // the pattern order
    const int m = tid & 15;
    int run = 0, own[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      own[w] = run;
      run += (tid < 16) ? wcnt[w][m] : 0;
    }
    // position of pattern m in the order {15, 1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14}
    const uint64_t rank_of =
        0x0EDAC984B7635210ull;  // nibble m = rank of pattern m (pattern 0 unused)
    const int rk = (int)((rank_of >> (4 * m)) & 15);
    // exclusive prefix of totals in rank order: sum totals of patterns with smaller rank
    int before = 0, total = 0;
#pragma unroll
    for (int q = 1; q < 16; ++q) {
      const int tq = __shfl_sync(0xFFFFFFFFu, run, q);
      const int rq = (int)((rank_of >> (4 * q)) & 15);
      before += (rq < rk) ? tq : 0;
      total += tq;
    }
    __syncwarp();
    if (tid < 16 && m > 0) {
#pragma unroll
      for (int w = 0; w < NW; ++w) wcnt[w][m] = before + own[w];
    }
    if (tid == 0) tot = total;
  }
  __syncthreads();
  const int U = tot;
  // scatter in pattern order (same entries, same order as the count)
  for (int i0 = 0; i0 < len; i0 += 32) {
    const int i = i0 + lane;
    const bool valid = i < len;
    const int h = valid ? mylist[i] : 0;
    const int m = valid ? (int)(table[h] & 15) : 16;
    const unsigned peers = __match_any_sync(0xFFFFFFFFu, m);
    const int leader = __ffs(peers) - 1;
    int start = 0;
    if (valid && leader == (int)lane) {
      start = wcnt[warp][m];  // this warp's cursor for pattern m
      wcnt[warp][m] = start + __popc(peers);
    }
    start = __shfl_sync(0xFFFFFFFFu, start, leader);
    if (valid) usort[start + __popc(peers & ((1u << lane) - 1))] = (uint16_t)h;
    __syncwarp();
  }
  __syncthreads();
  // positions -> key indices, padded to a whole tile with the first key (converted), mask 0
  const int T = (U + TILE_N - 1) / TILE_N;
  if (U > 0) {
#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
      const int i = tid + k * UNION_THREADS;
      if (i < T * TILE_N) {
        const uint32_t ev = table[usort[i < U ? i : 0]];
        const int key = key_base + (int)(ev >> 4);
        gu.keys[i] = key;
        gu.masks[i] = (i < U) ? (uint8_t)(ev & 15) : (uint8_t)0;
        if (i < U) flags[key] = 1;  // mark for conversion (plain stores of the same value)
      }
    }
  }
  if (tid == 0) *gu.count = U;
}

// Converts every flagged key of the pass to FP8 K/V rows of the workspace: 8 lanes per key, each
// lane 32 values of K and 32 of V. Key k is position k % keyspace of request b_begin + k /
// keyspace.
constexpr int CONVERT_THREADS = 256;
__global__ void __launch_bounds__(CONVERT_THREADS)
    ConvertKernel(const uint8_t* __restrict__ kv, const int* __restrict__ block_table,
                  int table_width, int keyspace, int b_begin, const uint8_t* __restrict__ flags,
                  int nkeys, uint8_t* __restrict__ ws) {
  const int lane = threadIdx.x & 31;
  const int key = (int)(((size_t)blockIdx.x * CONVERT_THREADS + threadIdx.x) >> 3);
  const int li = lane & 7;
  if (key >= nkeys) return;
  if (flags[key] == 0) return;
  const int b = b_begin + key / keyspace;
  const int position = key % keyspace;
  const int page = __ldg(block_table + (size_t)b * table_width + (position >> 6));
  const int t = position & 63;
  const uint8_t* pg = kv + (size_t)page * PAGE_BYTES;
  const uint4 kd = *reinterpret_cast<const uint4*>(pg + t * 128 + li * 16);
  const uint4 vd = *reinterpret_cast<const uint4*>(pg + 9216 + t * 128 + li * 16);
  const uint32_t ks = *reinterpret_cast<const uint16_t*>(pg + 8192 + t * 16 + li * 2);
  // V scales of token t, groups 2li and 2li+1: byte ((t/4)*4 + s/4)*16 + (s%4)*4 + t%4
  const int s0 = 2 * li, s1 = 2 * li + 1;
  const uint32_t vs0 = pg[17408 + ((t >> 2) * 4 + (s0 >> 2)) * 16 + (s0 & 3) * 4 + (t & 3)];
  const uint32_t vs1 = pg[17408 + ((t >> 2) * 4 + (s1 >> 2)) * 16 + (s1 & 3) * 4 + (t & 3)];
  const uint2 k0 = nvfp4x8_to_e4m3(kd.x, ks & 0xFF);
  const uint2 k1 = nvfp4x8_to_e4m3(kd.y, ks & 0xFF);
  const uint2 k2 = nvfp4x8_to_e4m3(kd.z, ks >> 8);
  const uint2 k3 = nvfp4x8_to_e4m3(kd.w, ks >> 8);
  const uint2 v0 = nvfp4x8_to_e4m3(vd.x, vs0);
  const uint2 v1 = nvfp4x8_to_e4m3(vd.y, vs0);
  const uint2 v2 = nvfp4x8_to_e4m3(vd.z, vs1);
  const uint2 v3 = nvfp4x8_to_e4m3(vd.w, vs1);
  uint8_t* dst = ws + (size_t)key * KV_ROW + li * 32;
  reinterpret_cast<uint4*>(dst)[0] = make_uint4(k0.x, k0.y, k1.x, k1.y);
  reinterpret_cast<uint4*>(dst)[1] = make_uint4(k2.x, k2.y, k3.x, k3.y);
  reinterpret_cast<uint4*>(dst + 256)[0] = make_uint4(v0.x, v0.y, v1.x, v1.y);
  reinterpret_cast<uint4*>(dst + 256)[1] = make_uint4(v2.x, v2.y, v3.x, v3.y);
}

// ------------------------------------------------------------------------------------------------
// Kernel 2: attention
// ------------------------------------------------------------------------------------------------
// Warps 0..7: softmax, two per TMEM lane quadrant (row of the group): warp w owns lanes 32*(w%4)..
// and columns [64h, 64h+64) of S and [128h, 128h+128) of O, h = w / 4; the pair exchanges its
// partial row max. Warp 8: TMEM allocation and MMA issue. Warps 9..12: producers (Q, then K/V tiles
// via cp.async).
constexpr int NUM_SOFTMAX_WARPS = 8;
constexpr int MMA_WARP = 8;
constexpr int PRODUCER_WARP0 = 9;
constexpr int NUM_PRODUCER_WARPS = 4;
constexpr int ATTN_THREADS = (NUM_SOFTMAX_WARPS + 1 + NUM_PRODUCER_WARPS) * 32;  // 416
constexpr int KSTAGES = 2;
constexpr int VSTAGES = 3;

constexpr int Q_BYTES = 128 * 256;        // 32 KB
constexpr int KV_TILE_BYTES = 128 * 256;  // 32 KB
constexpr int P_BYTES = 128 * 128;        // 16 KB
constexpr int OFF_Q = 0;
constexpr int OFF_K = OFF_Q + Q_BYTES;
constexpr int OFF_V = OFF_K + KSTAGES * KV_TILE_BYTES;
constexpr int OFF_P = OFF_V + VSTAGES * KV_TILE_BYTES;
constexpr int OFF_X = OFF_P + 2 * P_BYTES;  // max exchange: [parity][half][128] floats
constexpr int OFF_BAR = OFF_X + 2 * 2 * 128 * 4;
constexpr int NUM_BARS = 1 + 2 * KSTAGES + 2 * VSTAGES + 2 + 2 + 1 + 1 + 1 + 1;
constexpr int SMEM_ATTN = OFF_BAR + NUM_BARS * 8 + 16;  // + TMEM ptr

constexpr uint32_t IDESC_QK = make_idesc(128, 128, 0);
constexpr uint32_t IDESC_PV = make_idesc(128, 256, 1);
constexpr float LOG2_448 = 8.807354922057604f;

__device__ __forceinline__ float fmax3(float a, float b, float c) {
  float d;
  asm("max.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
__device__ __forceinline__ void ffma2(float& d0, float& d1, float a0, float a1, float b0, float b1,
                                      float c0, float c1) {
  asm("{\n .reg .b64 ra, rb, rc, rd;\n mov.b64 ra, {%2, %3};\n mov.b64 rb, {%4, %5};\n mov.b64 rc, "
      "{%6, %7};\n"
      " fma.rn.f32x2 rd, ra, rb, rc;\n mov.b64 {%0, %1}, rd;\n}\n"
      : "=f"(d0), "=f"(d1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1), "f"(c0), "f"(c1));
}
__device__ __forceinline__ void fadd2(float& d0, float& d1, float a0, float a1, float b0,
                                      float b1) {
  asm("{\n .reg .b64 ra, rb, rd;\n mov.b64 ra, {%2, %3};\n mov.b64 rb, {%4, %5};\n"
      " add.rn.f32x2 rd, ra, rb;\n mov.b64 {%0, %1}, rd;\n}\n"
      : "=f"(d0), "=f"(d1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}
__device__ __forceinline__ void fmul2(float& d0, float& d1, float a0, float a1, float b0,
                                      float b1) {
  asm("{\n .reg .b64 ra, rb, rd;\n mov.b64 ra, {%2, %3};\n mov.b64 rb, {%4, %5};\n"
      " mul.rn.f32x2 rd, ra, rb;\n mov.b64 {%0, %1}, rd;\n}\n"
      : "=f"(d0), "=f"(d1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}
__device__ __forceinline__ void pair_sync(int q) {
  asm volatile("bar.sync %0, 64;" ::"r"(1 + q) : "memory");
}

// out holds each group's union (UnionKernel) until the group's epilogue overwrites its rows: only
// the CTA of a group reads its union, and every read precedes the epilogue (the last tile's K/V
// loads and mask loads come before its PV, which the epilogue waits for), so out is not
// __restrict__.
__global__ void __launch_bounds__(ATTN_THREADS, 1)
    AttnKernel(const uint8_t* __restrict__ query, const uint8_t* __restrict__ ws, int g_begin,
               int g_end, int rows, int groups_per_req, float c2, float out_scale,
               __nv_bfloat16* out, float* lse) {
  // Persistent: CTA c processes groups g_begin + c, + gridDim.x, ... up to g_end (groups without
  // keys only get zero outputs). Barrier phases use the CTA's running tile count jj (and group
  // ordinal for per-group barriers).
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw;
  if ((smem_u32(smem) & 1023) != 0)
    __trap();  // 128B-swizzled operands need 1024-byte aligned tiles
  const uint32_t sbase = smem_u32(smem);
  const uint32_t sQ = sbase + OFF_Q;
  const uint32_t sK = sbase + OFF_K;
  const uint32_t sV = sbase + OFF_V;
  const uint32_t sP = sbase + OFF_P;
  float* xch = reinterpret_cast<float*>(smem + OFF_X);
  const uint32_t bar0 = sbase + OFF_BAR;
  const uint32_t bar_q = bar0;  // Q tile loaded (per group)
  auto bar_kfull = [&](int s) { return bar0 + 8 * (1 + s); };
  auto bar_kempty = [&](int s) { return bar0 + 8 * (1 + KSTAGES + s); };
  auto bar_vfull = [&](int s) { return bar0 + 8 * (1 + 2 * KSTAGES + s); };
  auto bar_vempty = [&](int s) { return bar0 + 8 * (1 + 2 * KSTAGES + VSTAGES + s); };
  auto bar_sfull = [&](int s) { return bar0 + 8 * (1 + 2 * KSTAGES + 2 * VSTAGES + s); };
  auto bar_sempty = [&](int s) { return bar0 + 8 * (3 + 2 * KSTAGES + 2 * VSTAGES + s); };
  const uint32_t bar_pfull = bar0 + 8 * (5 + 2 * KSTAGES + 2 * VSTAGES);
  const uint32_t bar_odone = bar0 + 8 * (6 + 2 * KSTAGES + 2 * VSTAGES);
  const uint32_t bar_qfree = bar0 + 8 * (7 + 2 * KSTAGES + 2 * VSTAGES);  // last QK of a group done
  const uint32_t bar_ofree =
      bar0 + 8 * (8 + 2 * KSTAGES + 2 * VSTAGES);  // group's O read by the epilogue
  uint32_t* tmem_ptr_smem = reinterpret_cast<uint32_t*>(smem + OFF_BAR + NUM_BARS * 8);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  auto union_of = [&](int g) {
    const int r0 = (g % groups_per_req) * GROUP_ROWS;
    return group_union(out, rows, g / groups_per_req, r0, min(GROUP_ROWS, rows - r0));
  };
  auto tiles_of = [&](int g) { return (*union_of(g).count + TILE_N - 1) / TILE_N; };

  if (tid == 0) {
    mbar_init(bar_q, 64);
    for (int s = 0; s < KSTAGES; ++s) {
      mbar_init(bar_kfull(s), 64);
      mbar_init(bar_kempty(s), 1);
    }
    for (int s = 0; s < VSTAGES; ++s) {
      mbar_init(bar_vfull(s), 64);
      mbar_init(bar_vempty(s), 1);
    }
    for (int s = 0; s < 2; ++s) {
      mbar_init(bar_sfull(s), 1);
      mbar_init(bar_sempty(s), NUM_SOFTMAX_WARPS * 32);
    }
    mbar_init(bar_pfull, NUM_SOFTMAX_WARPS * 32);
    mbar_init(bar_odone, 1);
    mbar_init(bar_qfree, 1);
    mbar_init(bar_ofree, NUM_SOFTMAX_WARPS * 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    fence_proxy_async();
  }
  if (warp == MMA_WARP) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(
                     smem_u32(tmem_ptr_smem))
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tmem = *tmem_ptr_smem;
  const uint32_t tS = tmem;        // S buffers: columns [0,128), [128,256)
  const uint32_t tO = tmem + 256;  // O: columns [256, 512)

  if (warp >= PRODUCER_WARP0) {
    // ---------------------------------------------------------------- producers
    const int pw = warp - PRODUCER_WARP0;  // 0,1: Q + K halves; 2,3: V halves
    const bool is_k = pw < 2;
    const int hw = pw & 1;
    const int sub = lane >> 4;
    const int ch = lane & 15;
    int jj = 0, gq = 0;
    for (int g = g_begin + blockIdx.x; g < g_end; g += gridDim.x) {
      const int T = tiles_of(g);
      if (T == 0) continue;
      const int* gslots = union_of(g).keys;
      if (is_k) {
        // Q tile: 128 rows (row-in-group * 32 + head) x 256 B, once the previous group's last QK is
        // done
        const int b = g / groups_per_req;
        const int r0 = (g % groups_per_req) * GROUP_ROWS;
        const int nrows = min(GROUP_ROWS, rows - r0);
        const uint8_t* qsrc = query + ((size_t)b * rows + r0) * HEADS * HDIM;
        if (gq > 0) mbar_wait(bar_qfree, (gq - 1) & 1);
        const int qt = hw * 32 + lane;  // 0..63
        for (int i = 0; i < 32; ++i) {
          const int c = qt + i * 64;  // 16-byte chunk index over 128 rows x 16 chunks
          const int m = c >> 4, cq = c & 15;
          const uint32_t dst = sQ + (cq >> 3) * 16384 + m * 128 + (((cq & 7) ^ (m & 7)) << 4);
          if ((m >> 5) < nrows) {
            cp_async16(dst, qsrc + (size_t)m * HDIM + cq * 16);
          } else {
            asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" ::"r"(dst), "r"(0) : "memory");
          }
        }
        cp_async_commit();
        cp_async_wait_all();
        fence_proxy_async();
        mbar_arrive(bar_q);
      }
      for (int j = 0; j < T; ++j, ++jj) {
        const int kbase = j * TILE_N + hw * 64;
        const int s_lo = gslots[kbase + lane];
        const int s_hi = gslots[kbase + 32 + lane];
        if (is_k) {
          const int st = jj % KSTAGES;
          if (jj >= KSTAGES) mbar_wait(bar_kempty(st), ((jj / KSTAGES) - 1) & 1);
          const uint32_t dbase = sK + st * KV_TILE_BYTES + (ch >> 3) * 16384;
#pragma unroll
          for (int i = 0; i < 32; ++i) {
            const int kl = 2 * i + sub;  // 0..63 within this warp's half
            const int slot = __shfl_sync(0xFFFFFFFFu, i < 16 ? s_lo : s_hi, kl & 31);
            const int kk = hw * 64 + kl;
            const uint32_t dst = dbase + kk * 128 + (((ch & 7) ^ (kk & 7)) << 4);
            cp_async16(dst, ws + (size_t)slot * KV_ROW + ch * 16);
          }
          cp_async_commit();
          cp_async_wait_all();
          fence_proxy_async();
          mbar_arrive(bar_kfull(st));
        } else {
          const int st = jj % VSTAGES;
          if (jj >= VSTAGES) mbar_wait(bar_vempty(st), ((jj / VSTAGES) - 1) & 1);
          const uint32_t dbase = sV + st * KV_TILE_BYTES + (ch >> 3) * 16384;
#pragma unroll
          for (int i = 0; i < 32; ++i) {
            const int kl = 2 * i + sub;
            const int slot = __shfl_sync(0xFFFFFFFFu, i < 16 ? s_lo : s_hi, kl & 31);
            const int kk = hw * 64 + kl;
            const uint32_t dst = dbase + kk * 128 + (((ch & 7) ^ (kk & 7)) << 4);
            cp_async16(dst, ws + (size_t)slot * KV_ROW + 256 + ch * 16);
          }
          cp_async_commit();
          cp_async_wait_all();
          fence_proxy_async();
          mbar_arrive(bar_vfull(st));
        }
      }
      ++gq;
    }
  } else if (warp == MMA_WARP) {
    // ---------------------------------------------------------------- MMA issuer
    if (lane == 0) {
      // QK(n) needs its group's Q, K tile n and S buffer n%2 free (softmax read S(n-2)); PV(n)
      // needs P(n), V tile n and, for a group's first tile, the previous group's O read out. Issue
      // whichever is ready, QK at most two tiles ahead of PV.
      auto next_group = [&](int g, int& T) {
        for (g += gridDim.x; g < g_end; g += gridDim.x)
          if ((T = tiles_of(g)) > 0) break;
        return g;
      };
      int qT = 0, pT = 0;
      int qg = g_begin + blockIdx.x;
      if (qg < g_end && (qT = tiles_of(qg)) == 0) qg = next_group(qg, qT);
      int pg = qg;
      pT = qT;
      int qj = 0, qgq = 0, nq = 0;
      int pj = 0, pgq = 0, np = 0;
      int last_vs = -1, last_vph = 0;
      while (pg < g_end) {
        if (qg < g_end && nq <= np + 1) {
          const int ks = nq % KSTAGES;
          const int sb = nq & 1;
          if ((qj > 0 || mbar_test(bar_q, qgq & 1)) &&
              mbar_test(bar_kfull(ks), (nq / KSTAGES) & 1) &&
              (nq < 2 || mbar_test(bar_sempty(sb), ((nq >> 1) - 1) & 1))) {
            tc_fence_after();
            const uint32_t kaddr = sK + ks * KV_TILE_BYTES;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
              const uint32_t off = (kk >> 2) * 16384 + (kk & 3) * 32;
              const uint64_t ad = make_desc_sw128(sQ + off, 16, 1024);
              const uint64_t bd = make_desc_sw128(kaddr + off, 16, 1024);
              mma_f8(tS + sb * 128, ad, bd, IDESC_QK, kk > 0);
            }
            mma_commit(bar_sfull(sb));
            mma_commit(bar_kempty(ks));
            ++nq;
            if (++qj == qT) {
              mma_commit(bar_qfree);
              qj = 0;
              ++qgq;
              qg = next_group(qg, qT);
            }
            continue;
          }
        }
        if (np < nq) {
          const int vs = np % VSTAGES;
          if ((pj > 0 || pgq == 0 || mbar_test(bar_ofree, (pgq - 1) & 1)) &&
              mbar_test(bar_pfull, np & 1) && mbar_test(bar_vfull(vs), (np / VSTAGES) & 1)) {
            tc_fence_after();
            const uint32_t vaddr = sV + vs * KV_TILE_BYTES;
            const uint32_t paddr = sP + (np & 1) * P_BYTES;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              const uint64_t ad = make_desc_sw128(paddr + kk * 32, 16, 1024);
              const uint64_t bd = make_desc_sw128(vaddr + kk * 4096, 16384, 1024);
              mma_f8(tO, ad, bd, IDESC_PV, (pj > 0 || kk > 0) ? 1u : 0u);
            }
            mma_commit(bar_odone);
            mma_commit(bar_vempty(vs));
            last_vs = vs;
            last_vph = (np / VSTAGES) & 1;
            ++np;
            if (++pj == pT) {
              pj = 0;
              ++pgq;
              pg = next_group(pg, pT);
            }
          }
        }
      }
      // the last commit's arrival must land before the CTA can exit
      if (last_vs >= 0) mbar_wait(bar_vempty(last_vs), last_vph);
    }
    __syncwarp();
  } else {
    // ---------------------------------------------------------------- softmax (warps 0..7)
    const int q = warp & 3;    // row within the group (TMEM lane quadrant); lane = head
    const int hf = warp >> 2;  // column half
    const int m_lane = q * 32 + lane;
    const uint32_t lane_off = (uint32_t)(q * 32) << 16;
    const uint32_t half_mask = hf ? 0xFFFF0000u : 0x0000FFFFu;
    const uint32_t prow0 = sP + m_lane * 128;
    int jt = 0;
    for (int g = g_begin + blockIdx.x; g < g_end; g += gridDim.x) {
      const int T = tiles_of(g);
      const int b = g / groups_per_req;
      const int r0 = (g % groups_per_req) * GROUP_ROWS;
      const int nrows = min(GROUP_ROWS, rows - r0);
      __nv_bfloat16* orow = out + ((((size_t)b * rows + r0) + q) * HEADS + lane) * HDIM + hf * 128;
      if (T == 0) {
        if (lse != nullptr && hf == 0 && q < nrows)
          lse[(((size_t)b * rows + r0) + q) * HEADS + lane] = -INFINITY;
        if (q < nrows) {
          uint4* dst = reinterpret_cast<uint4*>(orow);
          for (int i = 0; i < 16; ++i) dst[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        continue;
      }
      // plain loads: these output rows are written later in this kernel
      const uint8_t* gmasks = union_of(g).masks;
      float m_run = -INFINITY;
      float l_run = 0.f;  // over this half's columns
      uint32_t msk_next = reinterpret_cast<const uint32_t*>(gmasks)[lane];
      for (int j = 0; j < T; ++j) {
        const int jj = jt + j;
        const uint32_t msk = msk_next;
        if (j + 1 < T)
          msk_next = reinterpret_cast<const uint32_t*>(gmasks + (j + 1) * TILE_N)[lane];
        // key 4*lane + i of the tile -> bit lane of word i; this half's keys are bits [16h, 16h+16)
        uint32_t mw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) mw[i] = __ballot_sync(0xFFFFFFFFu, (msk >> (8 * i + q)) & 1u);
        const bool row_any = (mw[0] | mw[1] | mw[2] | mw[3]) != 0u;
        const bool half_full = ((mw[0] & mw[1] & mw[2] & mw[3]) & half_mask) == half_mask;
        const int sb = jj & 1;
        mbar_wait(bar_sfull(sb), (jj >> 1) & 1);
        __syncwarp();
        tc_fence_after();
        // P buffer sb was last read by PV(jj-2), observed complete during tile jj-1
        const uint32_t prow = prow0 + sb * P_BYTES;
        if (!row_any) {
          tc_fence_before();
          mbar_arrive(bar_sempty(sb));
#pragma unroll
          for (int c = 4 * hf; c < 4 * hf + 4; ++c)
            asm volatile(
                "st.shared.v4.u32 [%0], {%1,%1,%1,%1};" ::"r"(prow + ((c ^ (m_lane & 7)) << 4)),
                "r"(0)
                : "memory");
          fence_proxy_async();
          if (jj > 0) mbar_wait(bar_odone, (jj - 1) & 1);  // observe every PV completion in order
          mbar_arrive(bar_pfull);
          continue;
        }
        float s[64];
        {
          uint32_t* su = reinterpret_cast<uint32_t*>(s);
          const uint32_t ta = tS + sb * 128 + hf * 64 + lane_off;
          TMEM_LD32(ta + 0, (su + 0));
          TMEM_LD32(ta + 32, (su + 32));
          TMEM_WAIT_LD_DEP((su + 0));
          TMEM_WAIT_LD_DEP((su + 32));
        }
        tc_fence_before();
        mbar_arrive(bar_sempty(sb));
        if (!half_full) {
#pragma unroll
          for (int k = 0; k < 64; ++k) {
            const bool v = (mw[k & 3] >> (16 * hf + (k >> 2))) & 1u;
            s[k] = v ? s[k] : -INFINITY;
          }
        }
        float mx = fmax3(s[0], s[1], s[2]);
#pragma unroll
        for (int k = 3; k < 63; k += 2) mx = fmax3(mx, s[k], s[k + 1]);
        mx = fmaxf(mx, s[63]);
        xch[(sb * 2 + hf) * 128 + m_lane] = mx;
        pair_sync(q);
        mx = fmaxf(mx, xch[(sb * 2 + (hf ^ 1)) * 128 + m_lane]);
        const float m_new = fmaxf(m_run, mx);
        const bool need = (m_run != -INFINITY) && (m_new > m_run);
        const float alpha = need ? ex2f((m_run - m_new) * c2) : 1.0f;
        m_run = m_new;
        const float bias = LOG2_448 - m_new * c2;
        float sum0 = 0.f, sum1 = 0.f;
        uint32_t pk[16];
#pragma unroll
        for (int k4 = 0; k4 < 16; ++k4) {
          const int k = k4 * 4;
          float x0, x1, x2, x3;
          ffma2(x0, x1, s[k], s[k + 1], c2, c2, bias, bias);
          ffma2(x2, x3, s[k + 2], s[k + 3], c2, c2, bias, bias);
          const float p0 = ex2f(x0), p1 = ex2f(x1), p2 = ex2f(x2), p3 = ex2f(x3);
          fadd2(sum0, sum1, sum0, sum1, p0, p1);
          fadd2(sum0, sum1, sum0, sum1, p2, p3);
          pk[k4] = f2_to_e4m3x2(p0, p1) | (f2_to_e4m3x2(p2, p3) << 16);
        }
        l_run = l_run * alpha + (sum0 + sum1);
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          const int c = 4 * hf + cc;
          asm volatile(
              "st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(prow + ((c ^ (m_lane & 7)) << 4)),
              "r"(pk[4 * cc]), "r"(pk[4 * cc + 1]), "r"(pk[4 * cc + 2]), "r"(pk[4 * cc + 3])
              : "memory");
        }
        fence_proxy_async();
        // PV(jj-1) done: O holds every earlier tile of the group (waited every tile so the parity
        // stays unambiguous)
        if (jj > 0) {
          mbar_wait(bar_odone, (jj - 1) & 1);
          __syncwarp();
          tc_fence_after();
        }
        if (__any_sync(0xFFFFFFFFu, need)) {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            uint32_t o[32];
            const uint32_t ta = tO + hf * 128 + c * 32 + lane_off;
            TMEM_LD32(ta, o);
            TMEM_WAIT_LD_DEP(o);
#pragma unroll
            for (int i = 0; i < 32; i += 2) {
              float a0, a1;
              fmul2(a0, a1, __uint_as_float(o[i]), __uint_as_float(o[i + 1]), alpha, alpha);
              o[i] = __float_as_uint(a0);
              o[i + 1] = __float_as_uint(a1);
            }
            TMEM_ST32(ta, o);
          }
          tmem_wait_st();
        }
        tc_fence_before();
        mbar_arrive(bar_pfull);
      }
      jt += T;
      // epilogue: the group's last PV done -> combine l of the two halves, read O, release O, store
      mbar_wait(bar_odone, (jt - 1) & 1);
      __syncwarp();
      tc_fence_after();
      float* lx = xch + ((jt & 1) * 2) * 128;  // the exchange slot the next tile would use
      lx[hf * 128 + m_lane] = l_run;
      pair_sync(q);
      const float l_tot = l_run + lx[(hf ^ 1) * 128 + m_lane];
      pair_sync(q);
      const float inv = (l_tot > 0.f) ? out_scale / l_tot : 0.f;
      // base-2 LSE of the scaled scores: m_run is the raw score max, l_tot sums 448 * 2^(s c2 - m
      // c2)
      if (lse != nullptr && hf == 0 && q < nrows)
        lse[(((size_t)b * rows + r0) + q) * HEADS + lane] =
            (l_tot > 0.f) ? m_run * c2 + __log2f(l_tot) - LOG2_448 : -INFINITY;
      uint32_t pkb[4][16];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint32_t o[32];
        TMEM_LD32(tO + hf * 128 + c * 32 + lane_off, o);
        TMEM_WAIT_LD_DEP(o);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          __nv_bfloat162 h2 = __floats2bfloat162_rn(__uint_as_float(o[2 * i]) * inv,
                                                    __uint_as_float(o[2 * i + 1]) * inv);
          pkb[c][i] = *reinterpret_cast<uint32_t*>(&h2);
        }
      }
      tc_fence_before();
      mbar_arrive(bar_ofree);
      if (q < nrows) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint4* dst = reinterpret_cast<uint4*>(orow + c * 32);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            dst[i] =
                make_uint4(pkb[c][4 * i], pkb[c][4 * i + 1], pkb[c][4 * i + 2], pkb[c][4 * i + 3]);
        }
      }
    }
  }
  tc_fence_before();
  __syncthreads();
  if (warp == MMA_WARP) {
    tc_fence_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem) : "memory");
  }
}

// ------------------------------------------------------------------------------------------------
// Host
// ------------------------------------------------------------------------------------------------
// Keys (request positions) one pass converts: a pass covers whole requests, as many as have
// table_width * 64 positions each within its capacity. The workspace holds a pass's FP8 K/V rows,
// then its per-key flags: KV_ROW + 1 bytes per key. The capacity is what the caller's workspace
// holds, at least kKeyCapacity (256K positions: a request's block table of up to 4096 pages, 256K
// tokens, fits one pass) and at most kMaxKeyCapacity (key indices stay well within int).
constexpr int64_t kKeyCapacity = 262144;
constexpr int64_t kMaxKeyCapacity = int64_t{1} << 24;
// Workspace bytes of the smallest capacity (the module's minimum for this kernel).
constexpr int64_t kWorkspaceBytes = kKeyCapacity * (KV_ROW + 1);

// The key capacity of a workspace of workspace_bytes (at least kWorkspaceBytes).
inline int64_t KeyCapacity(int64_t workspace_bytes) {
  return std::min(std::max(workspace_bytes / (KV_ROW + 1), kKeyCapacity), kMaxKeyCapacity);
}

// Whether a call fits this kernel's workspace (a request's block table of at most key_capacity
// positions); the caller runs another kernel otherwise.
inline bool Fits(int64_t table_width, int64_t key_capacity) {
  return table_width * 64 <= key_capacity;
}

// query FP8 [B * rows, 32, 256], kv_cache uint8 [pages, 2, 64, 144], positions int32
// [B * rows, 2048], block_table int32 [B, table_width], out BF16 [B * rows, 32, 256].
inline void Run(const uint8_t* query, const uint8_t* kv_cache, const int* positions,
                const int* block_table, int64_t batch, int64_t rows, int64_t table_width,
                float bmm1_scale_log2, float out_scale, __nv_bfloat16* out, char* workspace,
                int64_t key_capacity, int sms, cudaStream_t stream, float* lse = nullptr) {
  const int keyspace = static_cast<int>(table_width * 64);
  const int groups_per_req = static_cast<int>((rows + GROUP_ROWS - 1) / GROUP_ROWS);
  const int64_t reqs_per_pass = key_capacity / keyspace;
  uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
  uint8_t* flags = ws + key_capacity * KV_ROW;
  for (int64_t b0 = 0; b0 < batch; b0 += reqs_per_pass) {
    const int64_t b1 = std::min<int64_t>(batch, b0 + reqs_per_pass);
    const int nkeys = static_cast<int>((b1 - b0) * keyspace);
    const int g_begin = static_cast<int>(b0 * groups_per_req);
    const int g_end = static_cast<int>(b1 * groups_per_req);
    CheckCuda(cudaMemsetAsync(flags, 0, nkeys, stream), "cudaMemsetAsync");
    UnionKernel<<<g_end - g_begin, UNION_THREADS, SMEM_UNION, stream>>>(
        positions, static_cast<int>(rows), groups_per_req, keyspace, g_begin, static_cast<int>(b0),
        out, flags);
    ConvertKernel<<<static_cast<int>(((int64_t)nkeys * 8 + CONVERT_THREADS - 1) / CONVERT_THREADS),
                    CONVERT_THREADS, 0, stream>>>(kv_cache, block_table,
                                                  static_cast<int>(table_width), keyspace,
                                                  static_cast<int>(b0), flags, nkeys, ws);
    AttnKernel<<<std::min(g_end - g_begin, sms), ATTN_THREADS, SMEM_ATTN, stream>>>(
        query, ws, g_begin, g_end, static_cast<int>(rows), groups_per_req, bmm1_scale_log2,
        out_scale, out, lse);
  }
  CheckCuda(cudaGetLastError(), "prefill kernel launch");
}

}  // namespace prefill_tc05
}  // namespace sdsa_nvfp4
}  // namespace flashinfer
