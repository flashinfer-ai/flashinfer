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

#ifndef DEVICE_ONLY
namespace ffi = tvm::ffi;
#endif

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
#define TN 128       /* blocks per MMA tile                      */
#define QPAD 272     /* padded fp16 row stride in smem (bytes)   */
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
__device__ __forceinline__ void mma_f16(float* d, unsigned a0, unsigned a1, unsigned a2,
                                        unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8(float& d0, float& d1, float& d2, float& d3, unsigned a0,
                                        unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                     const void* p) {
  unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}
__device__ __forceinline__ void ldm2(unsigned& r0, unsigned& r1, const void* p) {
  unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(a));
}

// 16 fp8 bytes -> 16 fp16 (32 bytes), exact for e4m3
__device__ __forceinline__ void cvt16(const uint4& raw, uint4& o0, uint4& o1) {
  // Extract the halfwords by shift/mask instead of an unsigned short view of
  // the uint4 (not type-accessible under the aliasing rules); the
  // little-endian halfword order is unchanged.
  unsigned out[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned word = (i < 2) ? raw.x : (i < 4) ? raw.y : (i < 6) ? raw.z : raw.w;
    const unsigned short p = static_cast<unsigned short>(word >> (16 * (i & 1)));
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)p, __NV_E4M3);
    union {
      __half2_raw h;
      unsigned u;
    } c;
    c.h = hr;
    out[i] = c.u;
  }
  o0 = make_uint4(out[0], out[1], out[2], out[3]);
  o1 = make_uint4(out[4], out[5], out[6], out[7]);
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

// -------------------------------------------- dedicated identity packers ---
// For T <= FASTPOS every request row has at most KTOP complete blocks, so the
// exact packed result is the ascending interval [0, pos], followed by -1 pad
// and the valid count in the final column.
__device__ __forceinline__ void pack_identity_row(int* __restrict__ out, int pos) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int v = tid; v < ROW_V4; v += NTS) {
    const int j = v << 2;
    reinterpret_cast<int4*>(out)[v] =
        make_int4(j <= pos ? j : -1, j + 1 <= pos ? j + 1 : -1, j + 2 <= pos ? j + 2 : -1,
                  j == PWIDTH - 4 ? pos + 1 : (j + 3 <= pos ? j + 3 : -1));
  }
}

__global__ __launch_bounds__(NTS, 4) void pack_rows_kernel(const int* __restrict__ cu,
                                                           int* __restrict__ packed, int T, int B) {
  const int token = static_cast<int>(blockIdx.x);
  if (token >= T) return;
  const int req = B == 1 ? 0 : findReqWarp(cu, B, token);
  const int pos = B == 1 ? token : token - cu[req];
  pack_identity_row(packed + static_cast<size_t>(token) * PWIDTH, pos);
}

__global__ __launch_bounds__(NTS, 4) void pack_by_request_kernel(const int* __restrict__ cu,
                                                                 int* __restrict__ packed, int B) {
  const int req = static_cast<int>(blockIdx.x);
  if (req >= B) return;
  const int begin = cu[req];
  const int end = cu[req + 1];
  for (int token = begin; token < end; ++token) {
    const int pos = token - begin;
    pack_identity_row(packed + static_cast<size_t>(token) * PWIDTH, pos);
  }
}

// ------------------------------------------------------------------ host ---
#ifndef DEVICE_ONLY
void Run(ffi::TensorView qi, ffi::TensorView ck, ffi::TensorView cu, ffi::TensorView cpb,
         ffi::TensorView packed) {
  const int T = (int)qi.shape()[0];
  const int B = (int)cpb.shape()[0];
  cudaStream_t stream = (cudaStream_t)TVMFFIEnvGetStream(kDLCUDA, packed.device().device_id);

  if (T <= FASTPOS) {
    if (B >= 64) {
      pack_by_request_kernel<<<B, NTS, 0, stream>>>((const int*)cu.data_ptr(),
                                                    (int*)packed.data_ptr(), B);
    } else {
      pack_rows_kernel<<<T, NTS, 0, stream>>>((const int*)cu.data_ptr(), (int*)packed.data_ptr(), T,
                                              B);
    }
    return;
  }

  int R = (T <= 1024) ? 1 : (T <= 2048) ? 2 : (T <= 4096) ? 4 : 8;
  int nrow = (T + R - 1) / R;
  int nch = 1;
  if (nrow < 448) {
    nch = (448 + nrow - 1) / nrow;
    if (nch > 4) nch = 4;
  }
  int chunkLen = (ROW_V4 + nch - 1) / nch;

  qsa_store<<<dim3((unsigned)nrow, (unsigned)nch, 1u), NTS, 0, stream>>>(
      (const int*)cu.data_ptr(), (int*)packed.data_ptr(), T, B, chunkLen, R);

  // No request can contain a slow row when T <= FASTPOS.  Otherwise launch a
  // metadata-independent upper bound; excess CTAs return after reading cu.
  // This remains correct for arbitrary in-scope request partitions.
  if (T > FASTPOS) {
    int ntiles = (T + TM - 1) / TM + B;
    qsa_topk<<<(unsigned)ntiles, NTK, 0, stream>>>(
        (const u8*)qi.data_ptr(), (const u8*)ck.data_ptr(), (const int*)cu.data_ptr(),
        (const int*)cpb.data_ptr(), (int*)packed.data_ptr(), B);
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Run);
#endif
