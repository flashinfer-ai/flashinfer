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

// Specialized SM90 batch-prefill (chunked-prefill context) attention for an
// fp8 (e4m3) query over an fp8 (e4m3) paged KV cache: GQA 8 query heads over
// 1 KV head, head_dim 128, page size 16, NHD layout, causal, bf16 output.
// Per-sequence float32 Q/K/V descales ((batch, num_kv_heads) ABI; the K and Q
// descales fold into the softmax scale, the V descale folds into the final
// normalisation).
//
// Hopper warpgroup kernel. QK^T widens finite e4m3 inputs
// exactly to fp16 and issues eight m64n96k16 RS operations with fp32 D
// (register-resident Q, cp.async two-stage K/V pipeline through dynamic
// shared memory, BN=96 key tiles); softmax statistics are fp32 online-softmax
// with a deferred-renormalisation cap. PV uses six m64n128k16 RS operations
// with fp16 operands and fp32 D. vt_build stages transposed fp8 pages and
// emits the long-query tile list; each CTA restores logical key order while
// widening the current V tile into its separate half-precision panel.
// The fp32 O accumulator is
// renormalised in fp32 and rounded once to bf16. Short-query (decode-like, q_len <= 16) requests
// run split-KV with an fp32 partial-state merge (`combine_kernel`) — packed q_len <= 8 rows in a
// 128-thread kernel, the rest at full width; long-query requests run one CTA per 16-token query
// tile, optionally split over the KV axis using a captured runtime split ceiling;
// combine_prefill reads only each task's active partials. Decode producers are always
// launched and use live metadata to select active work, including capacity-shaped graphs.
//
// OUTPUT PRECISION: the denominator uses FP32 tile-local probabilities.  The
// numerator encodes 256*p in fp16 RN and restores the tile product by 1/256.
// The local encoding-loss charge uses the actual encoded bits; it does not
// establish a bound on tensor-core accumulation. The
// live-extrema summaries use order-independent atomic max/or reductions.
//
// Keep the row reference in raw dot-product units through the split merge.
// Only a centered difference needs to be multiplied by the descales.
//
// Host contract of the device code (asserted by the Python dispatcher at plan
// time, never read back from the device):
//  * q / out are contiguous [total_q, 8, 128] (1024-element rows);
//  * k_cache / v_cache are contiguous [num_pages, 16, 1, 128] e4m3 (2048-byte
//    pages);
//  * block_table is a contiguous int32 [batch, max_pages_per_seq] table of
//    physical page ids, one leading run per request (zero-padded tails are
//    never dereferenced past a request's page count);
//  * seq_lens (kv length) >= per-request q_len (chunked-prefill alignment:
//    query row `pos` of request r sees kv_len_r - q_len_r + pos + 1 keys);
//  * every referenced physical page id is < vt_pages = vt.numel() / 2048, and
//    v_cache holds at least vt_pages pages (vt_build transforms pages
//    [0, vt_pages) exactly once per call);
//  * the plan-time workspace relations checked in `run` below hold
//    (po/pml split-KV partial states, po2/pml2 prefill partial states when
//    psplit > 1, int2 task list sized for every 16-row query tile).
//
// `init` must run once per device before the first `run` (dynamic smem
// opt-in), outside CUDA-graph capture. `run` performs no allocation, no
// synchronisation and no attribute queries: it launches on the caller's
// current stream and is CUDA-graph capturable.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#ifndef FLASHINFER_RESEARCH_PR9576_REPAIR_ROWS_FP64_CUH_
#define FLASHINFER_RESEARCH_PR9576_REPAIR_ROWS_FP64_CUH_

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace pr9576_repair {
namespace detail {

static __device__ __forceinline__ double raw(uint8_t bits) {
  __nv_fp8_e4m3 x;
  x.__x = bits;
  return static_cast<double>(static_cast<float>(x));  // exact widening
}

// Neumaier addition. Keep the correction separate across page boundaries.
static __device__ __forceinline__ void add_signed(double x, double& sum, double& corr) {
  const double t = __dadd_rn(sum, x);
  const double e =
      fabs(sum) >= fabs(x) ? __dadd_rn(__dsub_rn(sum, t), x) : __dadd_rn(__dsub_rn(x, t), sum);
  corr = __dadd_rn(corr, e);
  sum = t;
}

// One CTA owns a query row and visits its eight heads in fixed order.  This
// keeps the exact per-head repair arithmetic while avoiding seven flag-only
// CTAs for the common case where no head needs repair.
static __global__ __launch_bounds__(128) void repair_kernel(
    const uint8_t* q, const uint8_t* k_cache, const uint8_t* v_cache, const int32_t* block_table,
    const int32_t* seq_lens, const int32_t* cu_seqlens_q, const float* q_descale,
    const float* k_descale, const float* v_descale, const uint8_t* flags, __nv_bfloat16* out,
    int64_t B, int64_t NB) {
  const int row = static_cast<int>(blockIdx.x);
  // On graph replay the captured grid can exceed the active query extent.
  if (row >= cu_seqlens_q[B]) return;
  const int d = threadIdx.x, warp = d >> 5, lane = d & 31;
  __shared__ double Q[128], tile[16], mag, vscale, best, den;
  __shared__ int prefix, sign;
  __shared__ uint64_t bt0, page0;
  if (d == 0) {
    int64_t lo = 0, hi = B;
    while (lo < hi) {
      const int64_t mid = lo + (hi - lo) / 2;
      if (cu_seqlens_q[mid + 1] <= row)
        lo = mid + 1;
      else
        hi = mid;
    }
    prefix = seq_lens[lo] - (cu_seqlens_q[lo + 1] - row) + 1;
    bt0 = uint64_t(lo) * uint64_t(NB);
    const double s = __dmul_rn(double(q_descale[lo]), double(k_descale[lo]));
    sign = s < 0.0 ? -1 : 1;
    mag = __ddiv_rn(fabs(s), sqrt(128.0));
    vscale = double(v_descale[lo]);
  }
  __syncthreads();

  for (int h = 0; h < 8; ++h) {
    const uint64_t rh = uint64_t(row) * 8 + h;
    // Four warp leaders read the same immutable byte and broadcast it.  This
    // remains CTA-uniform without a shared flag or an inter-head barrier.
    const int active = __shfl_sync(0xffffffffu, lane == 0 ? int(flags[rh]) : 0, 0);
    if (!active) continue;

    Q[d] = raw(q[rh * 128 + d]);
    __syncthreads();
    double sum = 0.0, corr = 0.0;
    double z = 0.0, zcorr = 0.0;  // used by thread 0 only
    for (int pass = 0; pass < 2; ++pass) {
      for (int64_t base = 0; base < prefix; base += 16) {
        const int count = prefix - base < 16 ? int(prefix - base) : 16;
        if (d == 0) page0 = uint64_t(block_table[bt0 + base / 16]) * 2048;
        __syncthreads();
        for (int j = warp; j < count; j += 4) {
          const uint64_t k0 = page0 + j * 128;
          double dot = 0.0;
#pragma unroll
          for (int i = lane; i < 128; i += 32) dot = __fma_rn(Q[i], raw(k_cache[k0 + i]), dot);
#pragma unroll
          for (int delta = 16; delta; delta >>= 1)
            dot = __dadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, delta));
          if (lane == 0) tile[j] = sign < 0 ? -dot : dot;
        }
        __syncthreads();
        if (pass == 0) {
          if (d == 0) {
            double m = base == 0 ? tile[0] : best;
            for (int j = 0; j < count; ++j) m = fmax(m, tile[j]);
            best = m;
          }
        } else {
          if (d < count) tile[d] = exp(__dmul_rn(__dsub_rn(tile[d], best), mag));
          __syncthreads();
          for (int j = 0; j < count; ++j) {
            const double w = tile[j];
            const double v = raw(v_cache[page0 + j * 128 + d]);
            const double p = __dmul_rn(w, v);
            const double pe = __fma_rn(w, v, -p);
            add_signed(p, sum, corr);
            add_signed(pe, sum, corr);
            if (d == 0) add_signed(w, z, zcorr);
          }
        }
        __syncthreads();  // done with tile and page0; also publishes final best
      }
    }
    if (d == 0) den = __dadd_rn(z, zcorr);
    __syncthreads();
    out[rh * 128 + d] = __double2bfloat16(__dmul_rn(__ddiv_rn(__dadd_rn(sum, corr), den), vscale));
  }
}
}  // namespace detail

// Asynchronous, current H200 device, explicit caller stream. See companion
// contract for device-side shape/content preconditions (not host-inspected).
static inline cudaError_t launch_repair_rows_fp64(
    const uint8_t* q, const uint8_t* k_cache, const uint8_t* v_cache, const int32_t* block_table,
    const int32_t* seq_lens, const int32_t* cu_seqlens_q, const float* q_descale,
    const float* k_descale, const float* v_descale, const uint8_t* flags, __nv_bfloat16* out,
    int64_t TQ, int64_t B, int64_t NB, cudaStream_t stream) {
  if (TQ < 0 || TQ > INT32_MAX || B < 0 || NB < 0) return cudaErrorInvalidValue;
  if (!TQ) return cudaSuccess;
  if (!B || !NB || !q || !k_cache || !v_cache || !block_table || !seq_lens || !cu_seqlens_q ||
      !q_descale || !k_descale || !v_descale || !flags || !out)
    return cudaErrorInvalidValue;
  detail::repair_kernel<<<static_cast<unsigned>(TQ), 128, 0, stream>>>(
      q, k_cache, v_cache, block_table, seq_lens, cu_seqlens_q, q_descale, k_descale, v_descale,
      flags, out, B, NB);
  return cudaGetLastError();
}
}  // namespace pr9576_repair
#endif  // FLASHINFER_RESEARCH_PR9576_REPAIR_ROWS_FP64_CUH_

#include <cfloat>
#include <climits>
#include <initializer_list>

#define HQ 8
#define DIMH 128
#define PAGE 16
#define BQ 16
#define BN 96
#define NWARP 8
#define NTHREAD (NWARP * 32)
#define KPITCH 144 /* bytes per key row in Ksh */
#define KSTAGE 2
#define VSTAGE 2
#define VPITCH 16384 /* bytes per V^T stage (16 atoms x 8dim x 128B) */
#define NSPLIT_MAX 64
/* Prefill partial capacity.  <=32 so one warp of combine_prefill holds every
   partial of a row in its lanes. */
#define PART_SPLIT_MAX 32
/* Target key tiles per prefill partial.  Shorter accumulation chains cut both
   the runtime of the longest partial and the conservative FP32 accumulation
   charge the guard carries into its acceptance radius. */
#define PART_TILES 96
#define MIN_TILES_PER_SPLIT 6

__device__ __forceinline__ uint32_t sm_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

template <bool WIDE>
__device__ __forceinline__ const uint8_t* page_addr(const uint8_t* base, int page, uint32_t tail) {
  if (WIDE) return base + (size_t)(uint32_t)page * 2048 + tail;
  return base + (uint32_t)page * 2048u + tail;
}

__device__ __forceinline__ int split_count(int tiles) {
  int ns = tiles / MIN_TILES_PER_SPLIT;
  if (ns < 1) ns = 1;
  if (ns > NSPLIT_MAX) ns = NSPLIT_MAX;
  return ns;
}

#define MMA_F8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)       \
  asm volatile(                                              \
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 " \
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)               \
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))

#define MMA_F16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)      \
  asm volatile(                                              \
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "   \
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)               \
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))

#define LDMT4(r0, r1, r2, r3, a, off)                                                          \
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4+" #off "];\n" \
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)                                        \
               : "r"(a))

#define LDS32(d, a, off) asm volatile("ld.shared.b32 %0, [%1+" #off "];\n" : "=r"(d) : "r"(a))

__device__ __forceinline__ uint64_t make_wgmma_desc(const void* p, uint32_t dim_k_bytes,
                                                    uint32_t dim_mn_bytes) {
  const uint64_t addr = (uint64_t)sm_u32(p);
  return ((addr & 0x3ffffu) >> 4) | ((((uint64_t)dim_k_bytes & 0x3ffffu) >> 4) << 16) |
         ((((uint64_t)dim_mn_bytes & 0x3ffffu) >> 4) << 32);
}

__device__ __forceinline__ uint64_t make_wgmma_desc_sw128(const void* p, uint32_t dim_k_bytes,
                                                          uint32_t dim_mn_bytes) {
  return make_wgmma_desc(p, dim_k_bytes, dim_mn_bytes) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_pv(float (&d)[16][4], const uint32_t (&a)[4],
                                         uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
      "{%64,%65,%66,%67},%68,1,1,1,1;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
        "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
        "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]),
        "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]),
        "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]),
        "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]),
        "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]),
        "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]),
        "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]),
        "+f"(d[15][2]), "+f"(d[15][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)
      : "memory");
}

__device__ __forceinline__ void wgmma_qk(float (&d)[8][4], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "%32,%33,1,1,1;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
        "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
        "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]),
        "+f"(d[7][2]), "+f"(d[7][3])
      : "l"(desc_a), "l"(desc_b)
      : "memory");
}

/* QK with f16 accumulator: 16 packed registers instead of 32 f32 registers.
   The result is already paired for the f16x2 softmax and e4m3x2 quantizer. */
__device__ __forceinline__ void wgmma_qk16(uint32_t (&d)[24], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23},%24,%25,1,1,1;\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]),
        "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]),
        "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]),
        "+r"(d[21]), "+r"(d[22]), "+r"(d[23])
      : "l"(desc_a), "l"(desc_b)
      : "memory");
}

__device__ __forceinline__ uint32_t cvt_f8x2_f16x2(unsigned short v) {
  uint32_t r;
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(v));
  return r;
}

__device__ __forceinline__ void cvt16(uint4 in, uint32_t out[8]) {
  const uint32_t* w = (const uint32_t*)&in;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i + 0] = cvt_f8x2_f16x2((unsigned short)(w[i] & 0xffffu));
    out[2 * i + 1] = cvt_f8x2_f16x2((unsigned short)(w[i] >> 16));
  }
}

__device__ __forceinline__ uint32_t widen_q_pair(const uint8_t* p) {
  return cvt_f8x2_f16x2(*reinterpret_cast<const unsigned short*>(p));
}

// Issue all eight K16 operations as one group.  A separate wait below carries
// every A and D register as an operand so neither lifetime can end while the
// successor raw-tile copy is issued in the WGMMA shadow.
__device__ __forceinline__ void qk_half_issue(float (&d)[48], const uint32_t (&a)[32],
                                              uint64_t slab0, uint64_t slab1) {
#define QKH_D                                                                                    \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%" \
  "25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}"
#define QKH_MMA(A, B, P) \
  "wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 " QKH_D "," A "," B "," P ",1,1,0;\n"
#define QKH_OUT(i) "=f"(d[i]), "=f"(d[i + 1]), "=f"(d[i + 2]), "=f"(d[i + 3])
#define QKH_IN(i) "r"(a[i]), "r"(a[i + 1]), "r"(a[i + 2]), "r"(a[i + 3])
  asm volatile(
      "{\n.reg .pred no,yes;\nsetp.ne.u32 no,0,0;\nsetp.eq.u32 "
      "yes,0,0;\nwgmma.fence.sync.aligned;\n" QKH_MMA("{%48,%49,%50,%51}", "%80", "no") QKH_MMA(
          "{%52,%53,%54,%55}", "%81", "yes") QKH_MMA("{%56,%57,%58,%59}", "%82", "yes")
          QKH_MMA("{%60,%61,%62,%63}", "%83", "yes") QKH_MMA("{%64,%65,%66,%67}", "%84", "yes")
              QKH_MMA("{%68,%69,%70,%71}", "%85", "yes") QKH_MMA("{%72,%73,%74,%75}", "%86", "yes")
                  QKH_MMA("{%76,%77,%78,%79}", "%87", "yes") "wgmma.commit_group.sync.aligned;\n}"
      : QKH_OUT(0), QKH_OUT(4), QKH_OUT(8), QKH_OUT(12), QKH_OUT(16), QKH_OUT(20), QKH_OUT(24),
        QKH_OUT(28), QKH_OUT(32), QKH_OUT(36), QKH_OUT(40), QKH_OUT(44)
      : QKH_IN(0), QKH_IN(4), QKH_IN(8), QKH_IN(12), QKH_IN(16), QKH_IN(20), QKH_IN(24), QKH_IN(28),
        "l"(slab0), "l"(slab0 + 2), "l"(slab0 + 4), "l"(slab0 + 6), "l"(slab1), "l"(slab1 + 2),
        "l"(slab1 + 4), "l"(slab1 + 6)
      : "memory");
#undef QKH_IN
#undef QKH_OUT
#undef QKH_MMA
#undef QKH_D
}

__device__ __forceinline__ void qk_half_wait(float (&d)[48], const uint32_t (&a)[32]) {
#define QKHW_OUT(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define QKHW_IN(i) "r"(a[i]), "r"(a[i + 1]), "r"(a[i + 2]), "r"(a[i + 3])
  asm volatile("wgmma.wait_group.sync.aligned 0;\n"
               : QKHW_OUT(0), QKHW_OUT(4), QKHW_OUT(8), QKHW_OUT(12), QKHW_OUT(16), QKHW_OUT(20),
                 QKHW_OUT(24), QKHW_OUT(28), QKHW_OUT(32), QKHW_OUT(36), QKHW_OUT(40), QKHW_OUT(44)
               : QKHW_IN(0), QKHW_IN(4), QKHW_IN(8), QKHW_IN(12), QKHW_IN(16), QKHW_IN(20),
                 QKHW_IN(24), QKHW_IN(28)
               : "memory");
#undef QKHW_IN
#undef QKHW_OUT
}

// Explicit non-FTZ operations for the positive local charge, independent of
// compilation-unit FTZ defaults. p_hat is exact: nonzero supplied half/256 >= 2^-22.
__device__ __forceinline__ float pv_abs_loss(float p, float p_hat) {
  float pos, neg, e;
  asm("sub.rp.f32 %0,%3,%4;\n\tsub.rp.f32 %1,%4,%3;\n\tmax.f32 %2,%0,%1;"
      : "=&f"(pos), "=&f"(neg), "=f"(e)
      : "f"(p), "f"(p_hat));
  return e;
}
__device__ __forceinline__ float pv_add_up(float x, float y) {
  float r;
  asm("add.rp.f32 %0,%1,%2;" : "=f"(r) : "f"(x), "f"(y));
  return r;
}
__device__ __forceinline__ uint32_t pv_pack_pair(float lo, float hi, float& err) {
  __half2_raw bits = __floats2half2_rn(256.f * lo, 256.f * hi);
  // WGMMA leaves input-subnormal handling unspecified. Supply normal half
  // operands or zero explicitly and charge the exact resulting encoding loss.
  if ((bits.x & 0x7c00u) == 0) bits.x &= 0x8000u;
  if ((bits.y & 0x7c00u) == 0) bits.y &= 0x8000u;
  const float2 decoded = __half22float2(static_cast<__half2>(bits));
  err = pv_add_up(
      err, pv_add_up(pv_abs_loss(lo, decoded.x * 0x1p-8f), pv_abs_loss(hi, decoded.y * 0x1p-8f)));
  return uint32_t(bits.x) | (uint32_t(bits.y) << 16);
}

__device__ __forceinline__ void pv_half_issue(float (&d)[16][4], const uint32_t (&a)[24],
                                              uint64_t slab0, uint64_t slab1) {
#define PVH_D                                                                                    \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%" \
  "25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%" \
  "48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"
#define PVH_MMA(A, B, P) \
  "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 " PVH_D "," A "," B "," P ",1,1,0;\n"
#define PVH_OUT(j) "=f"(d[j][0]), "=f"(d[j][1]), "=f"(d[j][2]), "=f"(d[j][3])
#define PVH_IN(i) "r"(a[i]), "r"(a[i + 1]), "r"(a[i + 2]), "r"(a[i + 3])
  asm volatile(
      "{\n.reg .pred no,yes;\nsetp.ne.u32 no,0,0;\nsetp.eq.u32 "
      "yes,0,0;\nwgmma.fence.sync.aligned;\n" PVH_MMA("{%64,%65,%66,%67}", "%88", "no")
          PVH_MMA("{%68,%69,%70,%71}", "%89", "yes") PVH_MMA("{%72,%73,%74,%75}", "%90", "yes")
              PVH_MMA("{%76,%77,%78,%79}", "%91", "yes") PVH_MMA("{%80,%81,%82,%83}", "%92", "yes")
                  PVH_MMA("{%84,%85,%86,%87}", "%93", "yes") "wgmma.commit_group.sync.aligned;\n}"
      : PVH_OUT(0), PVH_OUT(1), PVH_OUT(2), PVH_OUT(3), PVH_OUT(4), PVH_OUT(5), PVH_OUT(6),
        PVH_OUT(7), PVH_OUT(8), PVH_OUT(9), PVH_OUT(10), PVH_OUT(11), PVH_OUT(12), PVH_OUT(13),
        PVH_OUT(14), PVH_OUT(15)
      : PVH_IN(0), PVH_IN(4), PVH_IN(8), PVH_IN(12), PVH_IN(16), PVH_IN(20), "l"(slab0),
        "l"(slab0 + 2), "l"(slab0 + 4), "l"(slab0 + 6), "l"(slab1), "l"(slab1 + 2)
      : "memory");
#undef PVH_IN
#undef PVH_OUT
#undef PVH_MMA
#undef PVH_D
}

/* Separate wait, mirroring the QK split: every A and D register is an operand
   so neither lifetime can end while the CTA runs the successor's K widening
   and raw-tile copy in the PV shadow. */
__device__ __forceinline__ void pv_half_wait(float (&d)[16][4], const uint32_t (&a)[24]) {
#define PVHW_OUT(j) "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3])
#define PVHW_IN(i) "r"(a[i]), "r"(a[i + 1]), "r"(a[i + 2]), "r"(a[i + 3])
  asm volatile("wgmma.wait_group.sync.aligned 0;\n"
               : PVHW_OUT(0), PVHW_OUT(1), PVHW_OUT(2), PVHW_OUT(3), PVHW_OUT(4), PVHW_OUT(5),
                 PVHW_OUT(6), PVHW_OUT(7), PVHW_OUT(8), PVHW_OUT(9), PVHW_OUT(10), PVHW_OUT(11),
                 PVHW_OUT(12), PVHW_OUT(13), PVHW_OUT(14), PVHW_OUT(15)
               : PVHW_IN(0), PVHW_IN(4), PVHW_IN(8), PVHW_IN(12), PVHW_IN(16), PVHW_IN(20)
               : "memory");
#undef PVHW_IN
#undef PVHW_OUT
}

__device__ __forceinline__ uint32_t pack_h2(float v) {
  __half2 h = __float2half2_rn(v);
  return *(const uint32_t*)&h;
}

__device__ __forceinline__ unsigned short cvt2_e4m3(float hi, float lo) {
  unsigned short r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float2 dequant_e4m3x2(unsigned short v) {
  const uint32_t hbits = cvt_f8x2_f16x2(v);
  return __half22float2(*reinterpret_cast<const __half2*>(&hbits));
}

__device__ __forceinline__ void wgmma_qk_r(float (&d)[48], const uint32_t* a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},"
      "{%48,%49,%50,%51},%52,1,1,1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
        "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
        "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
      : "memory");
}

__device__ __forceinline__ double score_scale(float q, float k) {
  return (0.08838834764831845 * 1.4426950408889634) * q * k;
}

/* Clamp the descale product into the fp32-representable range before the
   per-score multiply.  Beyond FLT_MAX every centred difference already
   saturates exp2 to 0 (s < ref) or 1 (s == ref), and the smallest non-zero
   |s - ref| a raw e4m3 dot product can produce (~2^-18) still overflows the
   exponent argument at FLT_MAX, so the clamp is value-preserving while
   removing the fp64 multiply from the inner softmax loop.  A NaN descale
   compares false and propagates unchanged. */
__device__ __forceinline__ float mag_f32(double magnitude) {
  if (magnitude > 3.4028234663852886e38) magnitude = 3.4028234663852886e38;
  return static_cast<float>(magnitude);
}

__device__ __forceinline__ float ex2_approx(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float weight(float s, float ref, float magnitude) {
  return s == -INFINITY ? 0.f : exp2f((s - ref) * magnitude);
}

/* scale-D = 0 variant: the first K-slice of a group overwrites the
   accumulator instead of adding to a separately zeroed register set, which
   removes 48 register zero-writes per lane per tile. */
__device__ __forceinline__ void wgmma_qk_r_z(float (&d)[48], const uint32_t* a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},"
      "{%48,%49,%50,%51},%52,0,1,1;\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
        "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]),
        "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]),
        "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]),
        "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]),
        "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]),
        "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
      : "memory");
}

__device__ __forceinline__ void wgmma_pv8(float (&d)[16][4], const uint32_t* a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
      "{%64,%65,%66,%67},%68,1,1,1;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
        "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
        "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]),
        "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]),
        "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]),
        "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]),
        "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]),
        "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]),
        "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]),
        "+f"(d[15][2]), "+f"(d[15][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)
      : "memory");
}

/* scale-D = 0: overwrite the tile accumulator on the first K-slice of a
   PV group, removing 64 register zero-writes per lane per PV group. */
__device__ __forceinline__ void wgmma_pv8_z(float (&d)[16][4], const uint32_t* a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
      "{%64,%65,%66,%67},%68,0,1,1;\n"
      : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]),
        "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
        "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]),
        "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
        "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]),
        "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]),
        "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]), "=f"(d[10][0]), "=f"(d[10][1]),
        "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]),
        "=f"(d[11][3]), "=f"(d[12][0]), "=f"(d[12][1]), "=f"(d[12][2]), "=f"(d[12][3]),
        "=f"(d[13][0]), "=f"(d[13][1]), "=f"(d[13][2]), "=f"(d[13][3]), "=f"(d[14][0]),
        "=f"(d[14][1]), "=f"(d[14][2]), "=f"(d[14][3]), "=f"(d[15][0]), "=f"(d[15][1]),
        "=f"(d[15][2]), "=f"(d[15][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)
      : "memory");
}

/* Packed-f16 PV accumulation halves the accumulator register footprint and
   shortens the dependent WGMMA drain. */
__device__ __forceinline__ void wgmma_pv8_h(uint32_t (&d)[32], const uint32_t* a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35},%36,1,1,1;\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]),
        "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]),
        "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]),
        "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
        "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)
      : "memory");
}

/* within-page key that supplies PV slot j (bit permutation k = [s0,s2,s3,s1]) */
#define VPERM(j) \
  (((j) & 1) | ((((j) >> 2) & 1) << 1) | ((((j) >> 3) & 1) << 2) | ((((j) >> 1) & 1) << 3))

// st[] fields are parallel to the two original ml arrays, not interleaved
// with them. qnorm is repeated per split to avoid a competing global writer.
struct GState {
  float e, qnorm;
  int depth, tiles, bad;
};
struct Guard {
  GState *dec, *pre;
  unsigned* ext;
  uint8_t* flags;
};
__device__ inline float raw8(unsigned x) {
  return dequant_e4m3x2(static_cast<unsigned short>(x & 255)).x;
}
__device__ inline int shift_for(float x) {
  if (!(x > 0 && isfinite(x))) return 0;
  int k = min(126, 8 - ilogbf(x));
  return k - (scalbnf(x, k) > 448.f);
}
__device__ inline bool normal_weight(float w) { return isfinite(w) && w >= FLT_MIN; }
__device__ inline float quad_sum(float x) {
  x += __shfl_xor_sync(0xffffffff, x, 1);
  return x + __shfl_xor_sync(0xffffffff, x, 2);
}
__device__ inline int quad_bad(int x) {
  x |= __shfl_xor_sync(0xffffffff, x, 1);
  return x | __shfl_xor_sync(0xffffffff, x, 2);
}
// Non-FTZ subtraction, upward-rounded magnitude and positive additions.
__device__ inline float loss(float r, float decoded, float restore) {
  // Upward-rounded magnitude bound without the fp64 pipe.  Bracket the
  // product with directed rounding, then bound both signs of the difference
  // upward: for every dr in [drl, drh], r - dr <= ru(r - drl) and
  // dr - r <= ru(drh - r), so the maximum is an upper bound of the exact
  // |r - decoded*restore| for any rounding of the product.  Non-FTZ
  // directed add/mul, so subnormal residuals keep their value.  The result
  // is never smaller than the fp64 form, so the guard stays conservative.
  const float drh = __fmul_ru(decoded, restore), drl = __fmul_rd(decoded, restore);
  return fmaxf(__fsub_ru(r, drl), __fsub_ru(drh, r));
}
__device__ inline double radius(Guard g, int r, GState a, double den, float inv, float qs, float ks,
                                float vs, int splits) {
  const unsigned* ext = g.ext + size_t(r) * 3;
  constexpr double u = 0x1p-22;
  double scale = fabs(double(qs) * ks) * 0.08838834764831845;
  double log2scale = scale * 1.4426950408889634;
  double v = double(raw8(ext[1])) * fabs(double(vs));
  if (ext[2] || a.bad || !isfinite(scale) || !isfinite(v) || !isfinite(a.qnorm) || !isfinite(den) ||
      !(den >= FLT_MIN) || !isfinite(a.e) || a.e < 0 || !isfinite(inv) ||
      (vs != 0 && fabsf(inv) < FLT_MIN) || (log2scale != 0 && log2scale < FLT_MIN) ||
      log2scale > FLT_MAX || 1. / den < FLT_MIN ||
      fabs(double(vs)) * double(raw8(ext[1])) > FLT_MAX)
    return INFINITY;
  // Unchanged experimental guard for comparison with 4ba5. The 128*u
  // QK model and the tensor-core contribution to H below are unverified.
  // Bounding half encoding loss does not bound FP16 PV accumulation error.
  double delta = (128 * u / (1 - 128 * u)) * a.qnorm / (1 - 128 * u) * raw8(ext[0]) * scale;
  double qcharge = delta >= 0.55 ? 2. : fmin(2., expm1(2 * delta));
  double n = 512. + 16. * a.tiles + 4. * splits;
  if (!(n * u < 1.)) return INFINITY;
  double h = n * u / (1 - n * u), eta = 4 * u + expm1(4 * u * 128 * 0.69314718055994531);
  // local probability, tile -> running, partial -> final; only the old
  // running mass traverses subsequent reference changes.
  double H = expm1(log1p(h) + (double(a.depth) + 3) * log1p(eta));
  if (!(H < 0.5)) return INFINITY;
  // Absolute FTZ allowance in raw final frame. Tile factors <=256,
  // running/split factors <=1; encoded 256*p <=256, raw |V|<=448.
  // Count scalar terms across *all* tiles, not only the longest path.
  double flush = double(FLT_MIN) * 0x1p30 * (1. + double(a.tiles)) * splits;
  double lower = den / (1 + H) - flush;
  if (!(lower > 0.)) return INFINITY;
  double x = (a.e / den) * (1 + H) / (1 - H) + flush / lower;
  double R = v * (x + qcharge + H * (4 + 2 * x) / (1 - H)) +
             flush / lower * (1. + v + fabs(double(vs))) + double(FLT_MIN);
  return isfinite(R) ? nextafter(R * (1. + 0x1p-40), double(INFINITY)) : double(INFINITY);
}
__device__ inline bool passes(float y, double R) {
  if (!isfinite(y) || !isfinite(R)) return false;
  double stored = __bfloat162float(__float2bfloat16_rn(y));
  double lo = __dsub_rd(double(y), R), hi = __dadd_ru(double(y), R);
  lo = fmin(lo, double(__bfloat162float(__double2bfloat16(lo))));
  hi = fmax(hi, double(__bfloat162float(__double2bfloat16(hi))));
  return isfinite(stored) && isfinite(lo) && isfinite(hi) &&
         fabs(stored - lo) <= 0.02 + 0.04 * fabs(lo) && fabs(stored - hi) <= 0.02 + 0.04 * fabs(hi);
}
#define KVSUM_PPB 8
// One CTA per KVSUM_PPB logical pages of a request. Only this summary, not V^T,
// follows the block table. Invalid slots are reduction identities.
static __global__ __launch_bounds__(128) void live_kv_summary(const uint8_t* kcp,
                                                              const uint8_t* vcp, const int* bt,
                                                              const int* sl, const int* cu, int NB,
                                                              unsigned* ext) {
  const int r = blockIdx.y, tid = threadIdx.x;
  if (cu[r] == cu[r + 1]) return;
  const int len = sl[r];
  const int npages = len / 16 + (len % 16 != 0);
  const int page0 = blockIdx.x * KVSUM_PPB;
  if (page0 >= npages) return;
  /* Each CTA now summarises KVSUM_PPB logical pages instead of one. The
     per-page CTA cost (launch, block-table load, three atomics) dominated a
     body that moved only 4 KiB, so the scan ran far below DRAM rate; the
     max/or reductions are associative, so folding the pages into one CTA
     reduction leaves the published extrema bit-identical. */
  unsigned km = 0, vm = 0, bad = 0;
  for (int pp = 0; pp < KVSUM_PPB; ++pp) {
    const int page = page0 + pp;
    if (page >= npages) break;
    const uint64_t pg = uint64_t(bt[uint64_t(r) * NB + page]);
    if ((tid >> 3) < len - page * 16) {
      const uint64_t off = pg * 2048 + tid * 16;
      const uint4 keys = *reinterpret_cast<const uint4*>(kcp + off);
      const uint4 vals = *reinterpret_cast<const uint4*>(vcp + off);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        unsigned k = reinterpret_cast<const uint8_t*>(&keys)[i] & 127;
        unsigned v = reinterpret_cast<const uint8_t*>(&vals)[i] & 127;
        bad |= (k == 127 || v == 127);
        if (k < 127) km = max(km, k);
        if (v < 127) vm = max(vm, v);
      }
    }
  }
  ext += size_t(r) * 3;
  __shared__ unsigned wk[4], wv[4], wb[4];
  for (int i = 16; i; i >>= 1) {
    km = max(km, __shfl_down_sync(~0u, km, i));
    vm = max(vm, __shfl_down_sync(~0u, vm, i));
    bad |= __shfl_down_sync(~0u, bad, i);
  }
  if (!(tid & 31)) {
    wk[tid / 32] = km;
    wv[tid / 32] = vm;
    wb[tid / 32] = bad;
  }
  __syncthreads();
  if (!tid) {
    for (int i = 1; i < 4; i++) {
      km = max(km, wk[i]);
      vm = max(vm, wv[i]);
      bad |= wb[i];
    }
    atomicMax(ext, km);
    atomicMax(ext + 1, vm);
    if (bad) atomicOr(ext + 2, 1u);
  }
}

/* Build the transposed V scratch: one CTA per paged KV block, emitting a
   [128 dim][16 slot] fp8 tile so the PV wgmma can read V as a K-major
   (keys-contiguous) B operand without any in-kernel transpose. */
extern "C" __global__ __launch_bounds__(128, 8) void vt_build(const uint8_t* __restrict__ vcp,
                                                              uint8_t* __restrict__ gvt,
                                                              const int* __restrict__ cup,
                                                              int2* __restrict__ tasks, int B,
                                                              int npt) {
  /* Every physical cache page is transformed exactly once.  The former
     (NB,B) launch revisited the same page-table address space and created
     many empty CTAs for ragged batches. */
  const int pg = blockIdx.x;
  __shared__ __align__(16) uint8_t buf[2048];
  const int tid = threadIdx.x;
  if (pg == 0)
    for (int i = tid; i < npt; i += blockDim.x) tasks[i] = make_int2(-1, 0);
  *(uint4*)(buf + tid * 16) = *(const uint4*)(vcp + (size_t)pg * 2048 + tid * 16);
  __syncthreads();
  if (pg == 0 && tid == 0) {
    int ntask = 0;
    for (int r = 0; r < B; ++r) {
      const int qlen = cup[r + 1] - cup[r];
      const int nt = qlen > BQ ? (qlen + BQ - 1) / BQ : 0;
      for (int bx = 0; bx < nt; ++bx) tasks[ntask++] = make_int2(r, bx);
    }
  }
  uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int j = 0; j < 16; ++j) w[j >> 2] |= (uint32_t)buf[VPERM(j) * 128 + tid] << ((j & 3) * 8);
  *(uint4*)(gvt + (size_t)pg * 2048 + tid * 16) = make_uint4(w[0], w[1], w[2], w[3]);
}

/* Build an exact compact list of long-query tiles on the current stream.
   This small planning launch removes the rectangular B x max_q grid without
   adding a request scan or CTA barrier to every attention tile. */
extern "C" __global__ __launch_bounds__(128,
                                        1) void build_prefill_tasks(const int* __restrict__ cup,
                                                                    int2* __restrict__ tasks, int B,
                                                                    int npt) {
  for (int i = threadIdx.x; i < npt; i += blockDim.x) tasks[i] = make_int2(-1, 0);
  __syncthreads();
  if (threadIdx.x == 0) {
    int out = 0;
    for (int r = 0; r < B; ++r) {
      const int qlen = cup[r + 1] - cup[r];
      const int nt = qlen > BQ ? (qlen + BQ - 1) / BQ : 0;
      for (int bx = 0; bx < nt; ++bx) tasks[out++] = make_int2(r, bx);
    }
  }
}

template <int MODE, bool WIDE, int PS = 0> /* 0: direct, 1: split prefill, 2/3: decode */
/* The 256-thread specialisations need far more than the 128 registers a
   two-resident-CTA bound allows: at the PV issue point acc[16][4] and
   tile_acc[16][4] alone are 128 fp32 values per lane, before the Q fragment,
   the packed P fragment and the still-live scores.  Ask for one resident CTA
   so ptxas can keep that live range in registers; MODE 3 is 128 threads and
   keeps the two-CTA bound. */
__global__ __launch_bounds__((MODE == 3 ? 128 : NTHREAD), (MODE == 3 ? 2 : 1)) void attn_kernel(
    const uint8_t* __restrict__ qp, const uint8_t* __restrict__ kcp,
    const uint8_t* __restrict__ vcp, const int* __restrict__ btp, const int* __restrict__ slp,
    const int* __restrict__ cup, const float* __restrict__ qds, const float* __restrict__ kds,
    const float* __restrict__ vds, __nv_bfloat16* __restrict__ outp, float* __restrict__ po,
    float2* __restrict__ pml, int NB, int B, float* __restrict__ po2, float2* __restrict__ pml2,
    int TQ, int PSPLIT, const int2* __restrict__ tasks, Guard guard) {
  constexpr bool PACK = (MODE == 3);
  constexpr bool SPLIT = (MODE >= 2);
  constexpr bool PART = (MODE == 1);
  int r, bx;
  if (SPLIT) {
    r = blockIdx.y;
    bx = blockIdx.x;
  } else {
    const int2 task = tasks[blockIdx.x];
    r = task.x;
    bx = task.y;
    if (r < 0) return;
  }
  const int q0 = cup[r], q1 = cup[r + 1];
  const int qlen = q1 - q0;
  int p0;
  if (SPLIT) {
    if (qlen <= 0 || qlen > BQ) return;
    if (PACK && qlen > 8) return;
    if (!PACK && qlen <= 8) return;
    p0 = 0;
  } else {
    if (qlen <= BQ) return;
    p0 = bx * BQ;
    if (p0 >= qlen) return;
  }

  const int kvlen = slp[r];
  const int npages = (kvlen + PAGE - 1) / PAGE;
  const int base = kvlen - qlen; /* row pos sees keys <= base+pos */
  const int lastrow = min(p0 + BQ - 1, qlen - 1);
  const int maxkey = base + lastrow;  /* inclusive */
  const int nkv = (maxkey + BN) / BN; /* ceil((maxkey+1)/BN) */
  const int minbound = base + p0;

  int tb = 0, te = nkv;
  bool nullsplit = false;
  const int zs = PART ? (int)blockIdx.z : 0;
  if (SPLIT) {
    const int ns = split_count(nkv);
    if (bx >= ns) return;
    tb = (nkv * bx) / ns;
    te = (nkv * (bx + 1)) / ns;
  } else if (PART) {
    /* The launch carries a shape-only split count; the actual causal range of
       this request decides how many of those partials are used.  Splits
       [ps_eff, PSPLIT) publish a neutral (-inf, 0) partial and no numerator,
       so every key tile of the range still belongs to exactly one partial.
       Capping the tiles per partial also caps the conservative FP32
       accumulation charge the guard has to carry for this row. */
    const int ps = PS ? PS : PSPLIT;
    const int want = (nkv + PART_TILES - 1) / PART_TILES;
    const int ps_eff = max(1, min(ps, want));
    if (zs >= ps_eff) {
      tb = te = 0;
      nullsplit = true;
    } else {
      const int per = (nkv + ps_eff - 1) / ps_eff;
      tb = zs * per;
      te = min(nkv, tb + per);
      if (tb >= nkv) te = tb; /* empty chunk: emit a null partial */
    }
  }

  extern __shared__ __align__(1024) char smem[];
  uint8_t* Ksh = (uint8_t*)smem;
  uint8_t* Vsh = (uint8_t*)(smem + KSTAGE * BN * DIMH);
  constexpr int slab_bytes = BN * 64 * sizeof(__half);
  uint8_t* Khalf = Vsh + VSTAGE * VPITCH;
  /* The widened V^T panel no longer aliases the widened K panel.  Keeping the
     two disjoint is what lets the V widening of a tile run inside that tile's
     QK WGMMA shadow and lets the next tile's K widening run while the other
     warpgroup is still draining its PV: both CTA joins that the alias used to
     require disappear. */
  uint8_t* Vhalf = Khalf + 2 * slab_bytes;
  const uint64_t slab0 = make_wgmma_desc_sw128(Khalf, 1, 1024);
  const uint64_t slab1 = make_wgmma_desc_sw128(Khalf + slab_bytes, 1, 1024);
  const uint64_t vslab0 = make_wgmma_desc_sw128(Vhalf, 1, 1024);
  const uint64_t vslab1 = make_wgmma_desc_sw128(Vhalf + 16384, 1, 1024);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (PART && nullsplit) {
    /* combine_prefill derives the same active count and never reads these
       neutral zero-weight partials, so they require no state publication. */
    return;
  }
  const int hA = PACK ? 2 * warp : warp;
  const int hB = PACK ? hA + 1 : warp;

  const double scale = score_scale(qds[r], kds[r]);
  const float magnitude = mag_f32(fabs(scale));
  /* The softmax weight of a masked (-inf) score is a hard zero.  With a
     strictly positive magnitude exp2f((-inf - ref) * magnitude) already IS
     that hard zero, so the per-element -inf select in weight() is dead.  The
     single exceptional magnitude is +0: there (-inf) * 0 is NaN.  Substituting
     2^-60 for an exactly-zero magnitude keeps the masked value at zero and
     leaves every visible weight at exactly 1, because |s - ref| <= 2^26 for a
     raw e4m3 dot product and exp2f of an argument of magnitude <= 2^-34
     rounds to 1.0f.  A NaN magnitude is passed through unchanged so that it
     still poisons the row. */
  const float mag_eff = (magnitude == 0.f) ? 0x1p-60f : magnitude;
  const bool negscale = scale < 0;
  const float vdsc = vds[r];

  /* ---- load loop-invariant Q into the wgmma A register fragment ---- */
  const int rowA = lane >> 2, rowB = PACK ? rowA : rowA + 8;
  const int pA = min(p0 + rowA, qlen - 1);
  const int pB = min(p0 + rowB, qlen - 1);
  const uint8_t* qrowA = qp + (size_t)(q0 + pA) * 1024 + hA * 128;
  const uint8_t* qrowB = qp + (size_t)(q0 + pB) * 1024 + hB * 128;
  // Original raw fragments only feed the unchanged qnorm reduction.
  const uint8_t* qgA = qrowA + (lane & 3) * 4;
  const uint8_t* qgB = qrowB + (lane & 3) * 4;
  uint32_t qa[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = ((i >> 1) << 2) + ((i & 1) << 1);
    qa[idx + 0] = *(const uint32_t*)(qgA + i * 16);
    qa[idx + 1] = *(const uint32_t*)(qgB + i * 16);
  }
  GState stA = {}, stB = {};
  stA.tiles = stB.tiles = te - tb;
  for (int i = 0; i < 16; i += 2)
    for (int j = 0; j < 4; j++) {
      stA.qnorm += fabsf(raw8(qa[i] >> (8 * j)));
      stB.qnorm += fabsf(raw8(qa[i + 1] >> (8 * j)));
    }
  stA.qnorm = quad_sum(stA.qnorm);
  stB.qnorm = quad_sum(stB.qnorm);
  uint32_t q16[32];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int k = s * 16 + 2 * (lane & 3);
    q16[4 * s] = widen_q_pair(qrowA + k);
    q16[4 * s + 1] = widen_q_pair(qrowB + k);
    q16[4 * s + 2] = widen_q_pair(qrowA + k + 8);
    q16[4 * s + 3] = widen_q_pair(qrowB + k + 8);
  }
  /* ---- loader index setup ---- */
  const int kkey0 = tid >> 3;      /* 0..31 */
  const int koff = (tid & 7) * 16; /* byte offset in row */
  const int page_sel = PACK ? 0 : tid >> 7;
  const uint32_t page_byte = (uint32_t)(tid & 127) << 4;
  const int* btrow = btp + (size_t)r * NB;
  /* V^T staging: 16B chunk = one (dim, page) pair of the transposed tile */
  const int vdim = tid & 127;
  const int vpg = PACK ? 0 : tid >> 7;
  const int vx = vdim & 7;
  const int vsh0 = (vdim >> 3) * 1024 + vx * 128;
  const uint32_t vbyte = (uint32_t)vdim << 4;

  float acc[16][4] = {};
  float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;

  /* Reusable stagers.  The raw copy of a successor tile and the widening of
     its K panel are both issued from inside a WGMMA shadow below, so both are
     factored out of the loop body. */
  auto stage_copy = [&](int stage, int tk) {
#pragma unroll
    for (int i = 0; i < (PACK ? BN / 16 : BN / 32); ++i) {
      const int key = kkey0 + i * (PACK ? 16 : 32);
      const uint32_t ko = (uint32_t)(key * 128 + (((tid & 7) * 16) ^ ((key & 7) * 16)));
      const int pgk = btrow[min(tk * (BN / PAGE) + (PACK ? i : i * 2 + page_sel), npages - 1)];
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(
                       sm_u32(Ksh + stage * (BN * DIMH)) + ko),
                   "l"(page_addr<WIDE>(kcp, pgk, page_byte)));
      const int vc = PACK ? i : vpg + 2 * i;
      const int pgv = btrow[min(tk * (BN / PAGE) + vc, npages - 1)];
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(
                       sm_u32(Vsh + stage * VPITCH) + (uint32_t)(vsh0 + ((vc ^ vx) << 4))),
                   "l"(page_addr<WIDE>(vcp, pgv, vbyte)));
    }
    asm volatile("cp.async.commit_group;\n");
  };
  /* Each loader widens its own completed raw chunk into the half-K panel.
     Each group of eight features is a separate 16-byte atom: XOR each atom
     index independently.  Keys at or beyond kvlen are widened from a zero
     source, which is the exact additive identity for their masked scores. */
  auto widen_k = [&](int stage, int kv0n) {
#pragma unroll
    for (int i = 0; i < (PACK ? BN / 16 : BN / 32); ++i) {
      const int n = kkey0 + i * (PACK ? 16 : 32);
      uint4 raw = make_uint4(0, 0, 0, 0);
      if (n < kvlen - kv0n)
        raw = *reinterpret_cast<const uint4*>(Ksh + stage * (BN * DIMH) + n * 128 +
                                              (koff ^ ((n & 7) * 16)));
      uint32_t h[8];
      cvt16(raw, h);
      uint8_t* row = Khalf + (koff >> 6) * slab_bytes + n * 128;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int atom = ((koff & 63) >> 3) + j;
        *reinterpret_cast<uint4*>(row + ((atom ^ (n & 7)) * 16)) =
            make_uint4(h[4 * j], h[4 * j + 1], h[4 * j + 2], h[4 * j + 3]);
      }
    }
  };

  /* ---- prologue: stage the first K/V tile and widen its K panel ---- */
  if (te > tb) {
    stage_copy(0, tb);
    /* the "memory" clobber keeps the compiler from hoisting the widening's
       plain loads above the wait (the wait orders the hardware copies, not
       the compiler's instruction placement) */
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    widen_k(0, tb * BN);
  }
  int kbi = 0;

  for (int t = tb; t < te; ++t) {
    const int kv0 = t * BN;
    uint8_t* Vb = Vsh + kbi * VPITCH;
    const int kbw = kbi ^ 1;

    /* cp.async completion and the K widening above are generic-proxy writes;
       the WGMMA shared-memory operand reads are async-proxy. Order them with
       an async-proxy fence before the CTA barrier (wgmma.fence only covers
       the accumulator registers). */
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    float scores[48];
    qk_half_issue(scores, q16, slab0, slab1);

    // Stage only a real successor while the eight QK WGMMAs are in flight.
    // Every committed copy group has a matching wait in the PV shadow below,
    // so no dead stage is ever written or waited on.
    if (t + 1 < te) stage_copy(kbw, t + 1);

    /* Widen a whole 16-byte V^T atom per iteration, inside the QK WGMMA
       shadow: the half-V^T panel is disjoint from the half-K panel the QK
       WGMMAs are reading, so no join is needed in front of these stores.
       An atom's even byte pairs are the first eight keys and its odd pairs
       the second eight; cvt16 therefore feeds two 16-byte destination atoms
       with identical pair conversions.

       Keys at or beyond kvlen in the tail tile are zeroed here in registers
       instead of by a separate scrub of the raw stage.  The causal mask
       zeroes their P, but f16 0 * NaN = NaN, so a NaN e4m3 bit pattern in an
       unwritten slot of a partly filled cache page (or in a clamp-restaged
       page) would otherwise reach the PV accumulator for valid rows.  Tail K
       is zeroed during widening; the causal score mask still applies per
       query.  vt_build permutes the within-page key order (slot j holds key
       VPERM(j)), so the test is on the key a slot holds, not the slot index.
       Masking the thread's own loaded atom removes the cross-thread scrub
       hazard the separate pass had, hence one more CTA join. */
    const bool vtail = (kv0 + BN > kvlen);
    /* blockDim.x is fixed by the launch bound of this instantiation and
       divides the atom count exactly (3 atoms per thread at 256 threads, 6 at
       128), so the conversion is a fixed-count fully unrolled sequence: no
       loop bound test, and ptxas can hoist all three shared loads ahead of
       the conversions instead of serialising load-convert-store. */
    constexpr int VNTH = (MODE == 3 ? 128 : NTHREAD);
    constexpr int VITER = DIMH * (BN / 16) / VNTH;
    static_assert(VITER * VNTH == DIMH * (BN / 16), "V^T atoms must divide the CTA");
#pragma unroll
    for (int it = 0; it < VITER; ++it) {
      const int idx = tid + it * VNTH;
      const int d = idx & (DIMH - 1), a = idx >> 7;
      uint4 raw = *reinterpret_cast<const uint4*>(Vb + d * 128 + ((a ^ (d & 7)) * 16));
      if (vtail) {
        const int lim = kvlen - kv0 - a * 16; /* keys < lim are live */
        uint32_t w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
#pragma unroll
        for (int ss = 0; ss < 16; ++ss) {
          const uint32_t bm = ~(0xffu << ((ss & 3) * 8));
          const bool z = (VPERM(ss) >= lim);
          if (ss < 4)
            w0 = z ? (w0 & bm) : w0;
          else if (ss < 8)
            w1 = z ? (w1 & bm) : w1;
          else if (ss < 12)
            w2 = z ? (w2 & bm) : w2;
          else
            w3 = z ? (w3 & bm) : w3;
        }
        raw = make_uint4(w0, w1, w2, w3);
      }
      uint32_t h[8];
      cvt16(raw, h);
      const int g0 = 2 * a, g1 = g0 + 1;
      *reinterpret_cast<uint4*>(Vhalf + (g0 >> 3) * 16384 + d * 128 + (((g0 & 7) ^ (d & 7)) * 16)) =
          make_uint4(h[0], h[2], h[4], h[6]);
      *reinterpret_cast<uint4*>(Vhalf + (g1 >> 3) * 16384 + d * 128 + (((g1 & 7) ^ (d & 7)) * 16)) =
          make_uint4(h[1], h[3], h[5], h[7]);
    }

    // Keep all Q A registers and score D registers live until completion.
    qk_half_wait(scores, q16);

    /* One join now publishes both the half-V^T panel this iteration wrote and
       the QK scores both warpgroups finished. */
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    const bool domask = kv0 + BN - 1 > minbound;
    // Track a true tile-local maximum independently from the lagging global
    // accumulator reference.  Probabilities are packed relative to this tile
    // maximum, then converted back to the global reference after WGMMA.
    float mxA = -INFINITY, mxB = -INFINITY, smnA = INFINITY, smnB = INFINITY;
    /* Interior tiles (no causal boundary, non-negative descale product) are
       the overwhelming majority of the key loop: give them a row-max reduction
       with no per-score key arithmetic, predicate or select.  The general path
       below is unchanged. */
    /* The score-finiteness audit is folded into the traversal that already
       reads every score, so the key loop no longer makes a second pass over
       the 96 fp32 registers.  Predicates and operand values are unchanged.
       On an interior tile kv0 + BN - 1 <= minbound <= minbound + row, so the
       visibility predicate of the audit is identically true and its key
       arithmetic is dead; a float is non-finite exactly when its IEEE
       exponent field is all ones, so the unsigned maximum of the exponent
       fields equals 0x7f800000 iff some audited score was Inf or NaN. */
    if (!domask && !negscale) {
      /* A raw e4m3 dot product over 128 terms is bounded by 128*448*448, so
         the 24 audited scores of a lane sum to at most 2^31 and the sum is
         non-finite exactly when one of them is.  One fp32 add replaces the
         exponent mask and unsigned maximum per score. */
      float fsA = 0.f, fsB = 0.f;
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const float a = scores[4 * j + i];
          const float b = scores[4 * j + 2 + i];
          fsA += a;
          fsB += b;
          mxA = fmaxf(mxA, a);
          mxB = fmaxf(mxB, b);
          smnA = fminf(smnA, a);
          smnB = fminf(smnB, b);
        }
      }
      stA.bad |= !isfinite(fsA);
      stB.bad |= !isfinite(fsB);
    } else {
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          int key = kv0 + j * 8 + (lane & 3) * 2 + i;
          float& a = scores[4 * j + i];
          float& b = scores[4 * j + 2 + i];
          const bool vA = !(domask && key > minbound + rowA);
          const bool vB = !(domask && key > minbound + rowB);
          stA.bad |= vA && !isfinite(a);
          stB.bad |= vB && !isfinite(b);
          a = vA ? (negscale ? -a : a) : -INFINITY;
          b = vB ? (negscale ? -b : b) : -INFINITY;
          mxA = fmaxf(mxA, a);
          mxB = fmaxf(mxB, b);
          smnA = fminf(smnA, vA ? a : INFINITY);
          smnB = fminf(smnB, vB ? b : INFINITY);
        }
      }
    }
#pragma unroll
    for (int delta = 1; delta <= 2; delta *= 2) {
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, delta));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, delta));
    }
    // Retain the bounded lagging reference to avoid repeatedly rescaling all
    // 64 FP32 numerator registers.  Tile-local packing below remains <= 1.
    if (mxA > mA && (mA == -INFINITY || (mxA - mA) * magnitude > 8)) {
      float c = weight(mA, mxA, magnitude);
      if (mA != -INFINITY) {
        stA.depth++;
        stA.bad |= !normal_weight(c);
      }
      stA.e *= c;
      mA = mxA;
      lA *= c;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        acc[j][0] *= c;
        acc[j][1] *= c;
      }
    }
    if (mxB > mB && (mB == -INFINITY || (mxB - mB) * magnitude > 8)) {
      float c = weight(mB, mxB, magnitude);
      if (mB != -INFINITY) {
        stB.depth++;
        stB.bad |= !normal_weight(c);
      }
      stB.e *= c;
      mB = mxB;
      lB *= c;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        acc[j][2] *= c;
        acc[j][3] *= c;
      }
    }
    /* exp2f is monotone and mag_eff > 0, so the smallest visible score of a
       lane carries the smallest probability of that lane: the per-element
       FTZ/NaN range test of the packing loop is exactly one test on that
       minimum.  Clamping the reference off -inf keeps (-inf) - ref at -inf
       for a fully masked row instead of NaN. */
    const float refA = fmaxf(mxA, -FLT_MAX);
    const float refB = fmaxf(mxB, -FLT_MAX);
    {
      const float amA = ex2_approx((smnA - refA) * mag_eff);
      const float amB = ex2_approx((smnB - refB) * mag_eff);
      stA.bad |=
          (int)((__float_as_uint(amA) - 0x00800000u) > 0x3f000000u) & (int)(smnA != INFINITY);
      stB.bad |=
          (int)((__float_as_uint(amB) - 0x00800000u) > 0x3f000000u) & (int)(smnB != INFINITY);
    }
    const float tile_scaleA = weight(mxA, mA, magnitude);
    stA.bad |= mxA != -INFINITY && !normal_weight(tile_scaleA * 0x1p-8f);
    const float tile_scaleB = weight(mxB, mB, magnitude);
    stB.bad |= mxB != -INFINITY && !normal_weight(tile_scaleB * 0x1p-8f);
    float sumA = 0.f, sumB = 0.f;
    float tile_acc[16][4];
    uint32_t ph[24];
    float errA = 0.f, errB = 0.f;
    // Per K16: (A,B) for keys 2u+[0,1], then (A,B) for 8+2u+[0,1].
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      /* ex2.approx.ftz.f32 directly: the probabilities that .ftz turns from
         subnormal into zero are exactly the ones the FTZ audit above already
         rejects (both are < FLT_MIN), and a subnormal exponent argument
         flushes to 0 where exp2 is 1.0 either way, so the flagged set and
         every accepted value are unchanged. */
      float a0 = ex2_approx((scores[4 * j + 0] - refA) * mag_eff);
      float a1 = ex2_approx((scores[4 * j + 1] - refA) * mag_eff);
      float b0 = ex2_approx((scores[4 * j + 2] - refB) * mag_eff);
      float b1 = ex2_approx((scores[4 * j + 3] - refB) * mag_eff);
      sumA += a0 + a1;
      sumB += b0 + b1;
      ph[2 * j] = pv_pack_pair(a0, a1, errA);
      ph[2 * j + 1] = pv_pack_pair(b0, b1, errB);
    }
    lA = fmaf(tile_scaleA, sumA, lA);
    lB = fmaf(tile_scaleB, sumB, lB);

    stA.e = fmaf(tile_scaleA, errA, stA.e);
    stB.e = fmaf(tile_scaleB, errB, stB.e);
    pv_half_issue(tile_acc, ph, vslab0, vslab1);
    /* The half-K panel is disjoint from the half-V^T panel the PV WGMMAs are
       reading, and the join above is already ordered after every thread's QK
       wait, so the successor's K widening can run entirely inside the PV
       shadow.  Its raw source is the copy group committed in the QK shadow of
       this same iteration. */
    if (t + 1 < te) {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      widen_k(kbw, (t + 1) * BN);
    }
    pv_half_wait(tile_acc, ph);
    // Each warpgroup has drained its own PV operands.  The accumulator update
    // below is register-only, so let it overlap the other warpgroup's tail.
#pragma unroll
    for (int j = 0; j < 16; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float tile_scale = i < 2 ? tile_scaleA : tile_scaleB;
        acc[j][i] = fmaf(tile_scale * 0x1p-8f, tile_acc[j][i], acc[j][i]);
      }
    }
    /* No join is needed here.  Every cross-warpgroup hazard is carried by the
       two joins of the next iteration: the first publishes the half-K panel
       this iteration wrote in the PV shadow and is ordered after every
       thread's PV wait, which also releases the half-V^T panel the next
       iteration rewrites and the raw stage the next copy reuses. */
    kbi = kbw;
  }

  /* Denominator lanes share the same lagging reference max and rescale, so
     their partial sums can stay independent through the key loop. */
  lA += __shfl_xor_sync(0xffffffffu, lA, 1);
  lA += __shfl_xor_sync(0xffffffffu, lA, 2);
  lB += __shfl_xor_sync(0xffffffffu, lB, 1);
  lB += __shfl_xor_sync(0xffffffffu, lB, 2);

  stA.e = quad_sum(stA.e);
  stA.bad = quad_bad(stA.bad || !isfinite(stA.e));
  stB.e = quad_sum(stB.e);
  stB.bad = quad_bad(stB.bad || !isfinite(stB.e));
  /* ---- epilogue ---- */
  if (SPLIT) {
    /* partial results: unnormalised acc + (raw reference, denom) per row/head */
    float* oA = po + ((((size_t)bx * B + r) * BQ + rowA) * HQ + hA) * DIMH + (lane & 3) * 2;
    float* oB = po + ((((size_t)bx * B + r) * BQ + rowB) * HQ + hB) * DIMH + (lane & 3) * 2;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const float2 aA = make_float2(acc[nt][0], acc[nt][1]);
      const float2 aB = make_float2(acc[nt][2], acc[nt][3]);
      if (rowA < qlen) *(float2*)(oA + nt * 8) = aA;
      if (rowB < qlen) *(float2*)(oB + nt * 8) = aB;
    }
    if ((lane & 3) == 0) {
      size_t mbase = (((size_t)bx * B + r) * BQ) * HQ;
      if (rowA < qlen) {
        pml[mbase + (size_t)rowA * HQ + hA] = make_float2(mA, lA);
        guard.dec[mbase + (size_t)rowA * HQ + hA] = stA;
      }
      if (rowB < qlen) {
        pml[mbase + (size_t)rowB * HQ + hB] = make_float2(mB, lB);
        guard.dec[mbase + (size_t)rowB * HQ + hB] = stB;
      }
    }
    return;
  }
  if (PART) {
    const int gA0 = p0 + rowA, gB0 = p0 + rowB;
    const size_t rowbase = (size_t)zs * TQ + q0;
    if (gA0 < qlen) {
      float* oA = po2 + ((rowbase + gA0) * HQ + hA) * DIMH + (lane & 3) * 2;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        *(float2*)(oA + nt * 8) = make_float2(acc[nt][0], acc[nt][1]);
      }
      if ((lane & 3) == 0) {
        pml2[(rowbase + gA0) * HQ + hA] = make_float2(mA, lA);
        guard.pre[(rowbase + gA0) * HQ + hA] = stA;
      }
    }
    if (gB0 < qlen) {
      float* oB = po2 + ((rowbase + gB0) * HQ + hB) * DIMH + (lane & 3) * 2;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        *(float2*)(oB + nt * 8) = make_float2(acc[nt][2], acc[nt][3]);
      }
      if ((lane & 3) == 0) {
        pml2[(rowbase + gB0) * HQ + hB] = make_float2(mB, lB);
        guard.pre[(rowbase + gB0) * HQ + hB] = stB;
      }
    }
    return;
  }
  float iA = (lA > 0.f ? 1.f / lA : 0.f) * vdsc;
  float iB = (lB > 0.f ? 1.f / lB : 0.f) * vdsc;
  double radA = radius(guard, r, stA, lA, iA, qds[r], kds[r], vdsc, 1);
  double radB = radius(guard, r, stB, lB, iB, qds[r], kds[r], vdsc, 1);
  int failA = 0, failB = 0;
  const int gA = p0 + rowA, gB = p0 + rowB;
  __nv_bfloat16* oA = outp + (size_t)(q0 + gA) * 1024 + hA * 128 + (lane & 3) * 2;
  __nv_bfloat16* oB = outp + (size_t)(q0 + gB) * 1024 + hB * 128 + (lane & 3) * 2;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    if (gA < qlen) {
      const float2 a = make_float2(acc[nt][0], acc[nt][1]);
      failA |= !passes(a.x * iA, radA) || !passes(a.y * iA, radA);
      __nv_bfloat162 v = __floats2bfloat162_rn(a.x * iA, a.y * iA);
      *(__nv_bfloat162*)(oA + nt * 8) = v;
    }
    if (gB < qlen) {
      const float2 a = make_float2(acc[nt][2], acc[nt][3]);
      failB |= !passes(a.x * iB, radB) || !passes(a.y * iB, radB);
      __nv_bfloat162 v = __floats2bfloat162_rn(a.x * iB, a.y * iB);
      *(__nv_bfloat162*)(oB + nt * 8) = v;
    }
  }
  failA = quad_bad(failA);
  failB = quad_bad(failB);
  if (!(lane & 3)) {
    if (gA < qlen) guard.flags[(size_t)(q0 + gA) * HQ + hA] = !!failA;
    if (gB < qlen) guard.flags[(size_t)(q0 + gB) * HQ + hB] = !!failB;
  }
}

/* combine split-KV partials for the long-query (prefill) rows */
__global__ __launch_bounds__(256, 2) void combine_prefill(
    const float* __restrict__ po2, const float2* __restrict__ pml2, const int* __restrict__ slp,
    const int* __restrict__ cup, const float* __restrict__ qds, const float* __restrict__ kds,
    const float* __restrict__ vds, __nv_bfloat16* __restrict__ outp, int TQ, int B,
    const int2* __restrict__ tasks, Guard guard, int PS) {
  const int tid = threadIdx.x;
  const int h = tid >> 5;
  const int lane = tid & 31;
  const int2 task = tasks[blockIdx.x];
  if (task.x < 0) return;
  const int rr = task.x;
  const int qlen = cup[rr + 1] - cup[rr];
  const int local_row = task.y * BQ + (int)blockIdx.y;
  if (local_row >= qlen) return;
  const int lastrow = min(task.y * BQ + BQ - 1, qlen - 1);
  const int nkv = (slp[rr] - qlen + lastrow + BN) / BN;
  const int active = max(1, min(PS, (nkv + PART_TILES - 1) / PART_TILES));
  const int row = cup[rr] + local_row;
  const int d = lane * 4;
  const size_t moff = (size_t)row * HQ + h;
  const size_t mstride = (size_t)TQ * HQ;
  float2 ml = lane < active ? pml2[moff + (size_t)lane * mstride] : make_float2(-INFINITY, 0.f);
  float M = ml.x;
  for (int delta = 16; delta; delta >>= 1) M = fmaxf(M, __shfl_down_sync(0xffffffffu, M, delta));
  M = __shfl_sync(0xffffffffu, M, 0);
  float wl = weight(ml.x, M, mag_f32(fabs(score_scale(qds[rr], kds[rr]))));
  float den = wl * ml.y;
  for (int delta = 16; delta; delta >>= 1) den += __shfl_down_sync(0xffffffffu, den, delta);
  den = __shfl_sync(0xffffffffu, den, 0);
  GState merged = {};
  float num0 = 0.f, num1 = 0.f, num2 = 0.f, num3 = 0.f;
  for (int z = 0; z < active; ++z) {
    float w = __shfl_sync(0xffffffffu, wl, z);
    float ref = __shfl_sync(~0u, ml.x, z);
    if (!lane) {
      GState a = guard.pre[moff + (size_t)z * mstride];
      merged.e = fmaf(w, a.e, merged.e);
      merged.depth = max(merged.depth, a.depth);
      merged.tiles = max(merged.tiles, a.tiles);
      merged.qnorm = fmaxf(merged.qnorm, a.qnorm);
      merged.bad |= a.bad || (ref != -INFINITY && !normal_weight(w));
    }
    /* A neutral partial carries no numerator; its weight is zero and its
       po2 slice is never written, so the load is skipped warp-uniformly. */
    if (ref == -INFINITY) continue;
    const float4 v = *(const float4*)(po2 + (moff + (size_t)z * mstride) * DIMH + d);
    num0 = fmaf(w, v.x, num0);
    num1 = fmaf(w, v.y, num1);
    num2 = fmaf(w, v.z, num2);
    num3 = fmaf(w, v.w, num3);
  }
  float inv = lane == 0 ? (den > 0.f ? 1.f / den : 0.f) * vds[rr] : 0.f;
  inv = __shfl_sync(0xffffffffu, inv, 0);
  double rad = 0.;
  if (!lane) rad = radius(guard, rr, merged, den, inv, qds[rr], kds[rr], vds[rr], PS);
  rad = __shfl_sync(~0u, rad, 0);
  int fail = __any_sync(~0u, !passes(num0 * inv, rad) || !passes(num1 * inv, rad) ||
                                 !passes(num2 * inv, rad) || !passes(num3 * inv, rad));
  if (!lane) guard.flags[(size_t)row * HQ + h] = fail;
  __nv_bfloat16* dst = outp + (size_t)row * 1024 + h * 128 + d;
  *(__nv_bfloat162*)dst = __floats2bfloat162_rn(num0 * inv, num1 * inv);
  *(__nv_bfloat162*)(dst + 2) = __floats2bfloat162_rn(num2 * inv, num3 * inv);
}

/* combine split-KV partials for the short-query (decode) requests */
extern "C" __global__ __launch_bounds__(256, 2) void combine_kernel(
    const float* __restrict__ po, const float2* __restrict__ pml, const int* __restrict__ slp,
    const int* __restrict__ cup, const float* __restrict__ qds, const float* __restrict__ kds,
    const float* __restrict__ vds, __nv_bfloat16* __restrict__ outp, int B, Guard guard) {
  const int r = blockIdx.y;
  const int q0 = cup[r], q1 = cup[r + 1];
  const int qlen = q1 - q0;
  if (qlen <= 0 || qlen > BQ) return;
  const int p = blockIdx.x;
  if (p >= qlen) return;
  const int h = threadIdx.x >> 5;
  const int kvlen = slp[r];
  const int nkv = (kvlen + BN - 1) / BN;
  const int ns = split_count(nkv);
  const int lane = threadIdx.x & 31;
  const int d = lane * 4;

  const size_t moff = (((size_t)r * BQ + p) * HQ + h);
  const size_t ooff = ((((size_t)r * BQ + p) * HQ + h) * DIMH + d);
  const size_t mstride = (size_t)B * BQ * HQ;
  const size_t ostride = (size_t)B * BQ * HQ * DIMH;

  const int z0 = lane;
  const int z1 = lane + 32;
  float2 ml0 = z0 < ns ? pml[moff + (size_t)z0 * mstride] : make_float2(-INFINITY, 0.f);
  float2 ml1 = z1 < ns ? pml[moff + (size_t)z1 * mstride] : make_float2(-INFINITY, 0.f);
  float M = fmaxf(ml0.x, ml1.x);
  for (int delta = 16; delta; delta >>= 1) M = fmaxf(M, __shfl_down_sync(0xffffffffu, M, delta));
  M = __shfl_sync(0xffffffffu, M, 0);
  const float magnitude = mag_f32(fabs(score_scale(qds[r], kds[r])));
  float w0 = weight(ml0.x, M, magnitude);
  float w1 = weight(ml1.x, M, magnitude);
  float den = fmaf(w0, ml0.y, w1 * ml1.y);
  for (int delta = 16; delta; delta >>= 1) den += __shfl_down_sync(0xffffffffu, den, delta);
  den = __shfl_sync(0xffffffffu, den, 0);
  GState merged = {};
  float num0 = 0.f, num1 = 0.f, num2 = 0.f, num3 = 0.f;
  for (int z = 0; z < min(ns, 32); ++z) {
    float w = __shfl_sync(0xffffffffu, w0, z);
    float ref = __shfl_sync(~0u, ml0.x, z);
    if (!lane) {
      GState a = guard.dec[moff + (size_t)z * mstride];
      merged.e = fmaf(w, a.e, merged.e);
      merged.depth = max(merged.depth, a.depth);
      merged.tiles = max(merged.tiles, a.tiles);
      merged.qnorm = a.qnorm;
      merged.bad |= a.bad || (ref != -INFINITY && !normal_weight(w));
    }
    float4 v = *(const float4*)(po + ooff + (size_t)z * ostride);
    num0 = fmaf(w, v.x, num0);
    num1 = fmaf(w, v.y, num1);
    num2 = fmaf(w, v.z, num2);
    num3 = fmaf(w, v.w, num3);
  }
  for (int z = 32; z < ns; ++z) {
    float w = __shfl_sync(0xffffffffu, w1, z - 32);
    float ref = __shfl_sync(~0u, ml1.x, z - 32);
    if (!lane) {
      GState a = guard.dec[moff + (size_t)z * mstride];
      merged.e = fmaf(w, a.e, merged.e);
      merged.depth = max(merged.depth, a.depth);
      merged.tiles = max(merged.tiles, a.tiles);
      merged.qnorm = a.qnorm;
      merged.bad |= a.bad || (ref != -INFINITY && !normal_weight(w));
    }
    float4 v = *(const float4*)(po + ooff + (size_t)z * ostride);
    num0 = fmaf(w, v.x, num0);
    num1 = fmaf(w, v.y, num1);
    num2 = fmaf(w, v.z, num2);
    num3 = fmaf(w, v.w, num3);
  }
  float inv = lane == 0 ? (den > 0.f ? 1.f / den : 0.f) * vds[r] : 0.f;
  inv = __shfl_sync(0xffffffffu, inv, 0);
  double rad = 0.;
  if (!lane) rad = radius(guard, r, merged, den, inv, qds[r], kds[r], vds[r], ns);
  rad = __shfl_sync(~0u, rad, 0);
  int fail = __any_sync(~0u, !passes(num0 * inv, rad) || !passes(num1 * inv, rad) ||
                                 !passes(num2 * inv, rad) || !passes(num3 * inv, rad));
  if (!lane) guard.flags[(size_t)(q0 + p) * HQ + h] = fail;
  __nv_bfloat16* dst = outp + (size_t)(q0 + p) * 1024 + h * 128 + d;
  *(__nv_bfloat162*)dst = __floats2bfloat162_rn(num0 * inv, num1 * inv);
  *(__nv_bfloat162*)(dst + 2) = __floats2bfloat162_rn(num2 * inv, num3 * inv);
}
