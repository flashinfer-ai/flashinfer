// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
// QSA stage-1 token top-k indexer, SM107 (Rubin)
//
// Algebraic short-circuit: nb = min(vis, 512).  When vis <= 512 every visible
// block is selected, so the selected set is {0..vis-1} regardless of score and
// the ascending packed row degenerates to 0,1,...,pos (count = pos+1).  Only
// tokens with vis > 512 (pos >= 2051) need scoring + selection, and the host
// can bound how many such tokens exist from NUM_CPAGES alone.
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "tvm_ffi_utils.h"

#define CR 4
#define KTOP 512
#define PWIDTH 2052
#define ROW_V4 513
#define CPAGE 64
#define IDXH 4
#define IDXD 128
#define FASTPOS 2051
#define NTS 256      /* threads, store kernel                    */
#define NTK 256      /* threads, eight scoring/selection warps   */
#define TM 16        /* tokens per top-k CTA                     */
#define SCSTR PWIDTH /* scores temporarily occupy output rows    */
#define VCAP 2048    /* max vis served by the smem score buffer  */

typedef unsigned char u8;

// streaming store: output rows are never read back, keep them evict-first in L2
__device__ __forceinline__ void st_cs(int4* p, int4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

__device__ __forceinline__ int findReqWarp(const int* __restrict__ cu, int B, int t) {
  int lo = 0, hi = B - 1;
  const int lane = threadIdx.x & 31;
  while (hi > lo) {
    int step = (hi - lo) / 32 + 1;
    int idx = lo + lane * step;
    if (idx > hi) idx = hi;
    unsigned b = __ballot_sync(0xFFFFFFFFu, cu[idx] <= t);
    if (b == 0u) break;
    int last = 31 - __clz(b);
    int nlo = lo + last * step;
    if (nlo > hi) nlo = hi;
    int nhi = nlo + step - 1;
    if (nhi > hi) nhi = hi;
    lo = nlo;
    hi = nhi;
  }
  return lo;
}

// ------------------------------------------------------- store kernel ------
extern "C" __global__ void __launch_bounds__(NTS)
    qsa_store(const int* __restrict__ cu, int* __restrict__ packed, int T, int B, int chunkLen,
              int rowsPerCta) {
  const int nt = blockDim.x;
  const int tid = threadIdx.x;
  const int row0 = blockIdx.x * rowsPerCta;
  if (row0 >= T) return;
  int jb = blockIdx.y * chunkLen;
  int je = jb + chunkLen;
  if (je > ROW_V4) je = ROW_V4;
  if (jb >= je) return;

  int r = findReqWarp(cu, B, row0);
  int cbeg = cu[r], cend = cu[r + 1];
  for (int q = 0; q < rowsPerCta; ++q) {
    const int row = row0 + q;
    if (row >= T) break;
    while (row >= cend && r < B - 1) {
      ++r;
      cbeg = cend;
      cend = cu[r + 1];
    }
    const int cnt = row - cbeg + 1;
    if (cnt > FASTPOS) continue;  // top-k kernel owns this row
    int4* out = reinterpret_cast<int4*>(packed + (size_t)row * PWIDTH);
    for (int j = jb + tid; j < je; j += nt) {
      const int b = j << 2;
      int4 v;
      v.x = (b + 0 < cnt) ? (b + 0) : -1;
      v.y = (b + 1 < cnt) ? (b + 1) : -1;
      v.z = (b + 2 < cnt) ? (b + 2) : -1;
      v.w = (b + 3 < cnt) ? (b + 3) : -1;
      if (j == ROW_V4 - 1) v.w = cnt;
      st_cs(out + j, v);
    }
  }
}

// -------------------------------------------------------- top-k kernel -----
__device__ __forceinline__ void mma_fp8(float& d0, float& d1, float& d2, float& d3, unsigned a0,
                                        unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dec2(unsigned short src, float& a, float& b) {
  __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)src, __NV_E4M3);
  float2 f = __half22float2(__half2(hr));
  a = f.x;
  b = f.y;
}

// fallback (vis > VCAP): recompute one (token, block) score from global fp8
__device__ float scoreG(const u8* __restrict__ qp, const u8* __restrict__ kp) {
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (int d0 = 0; d0 < IDXD; d0 += 8) {
    uint2 kr = *reinterpret_cast<const uint2*>(kp + d0);
    float kf[8];
    // Extract the halfwords by shift/mask instead of an unsigned short view
    // of the uint2 (not type-accessible under the aliasing rules); the
    // little-endian halfword order is unchanged.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned int kword = (i < 2) ? kr.x : kr.y;
      dec2(static_cast<unsigned short>(kword >> (16 * (i & 1))), kf[2 * i], kf[2 * i + 1]);
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint2 qr = *reinterpret_cast<const uint2*>(qp + h * IDXD + d0);
      float qf[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const unsigned int qword = (i < 2) ? qr.x : qr.y;
        dec2(static_cast<unsigned short>(qword >> (16 * (i & 1))), qf[2 * i], qf[2 * i + 1]);
      }
      float s = (h == 0) ? a0 : (h == 1) ? a1 : (h == 2) ? a2 : a3;
#pragma unroll
      for (int j = 0; j < 8; ++j) s = __fmaf_rn(qf[j], kf[j], s);
      if (h == 0)
        a0 = s;
      else if (h == 1)
        a1 = s;
      else if (h == 2)
        a2 = s;
      else
        a3 = s;
    }
  }
  return qsa_relu_exact(a0) + qsa_relu_exact(a1) + qsa_relu_exact(a2) + qsa_relu_exact(a3);
}
