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
#ifndef FLASHINFER_KDA_BATCH_INVARIANT_VERIFY_CUH_
#define FLASHINFER_KDA_BATCH_INVARIANT_VERIFY_CUH_

// Record and settlement of the multi-token verify of kda.bf16.c16: bytes and counts, no row
// arithmetic.

#include <flashinfer/kda/batch_invariant_decode.cuh>

namespace flashinfer {
namespace kda {
namespace bi_verify {

using bi_decode::CH;
using bi_decode::D;
using bi_decode::STAMP;
constexpr int NTHR = 256;
// per (slot, head): rows pending, count word after, open rows before, cached rows recorded (-1)
constexpr int META = 4;

// cached rows below `rows`: per thread one 16-byte piece of each buffer, two of the fp32 rows
struct RowPieces {
  uint4 k, f0, f1, r, u, l;
};
__device__ __forceinline__ RowPieces load_rows(const uint16_t* K, const float* F, const uint16_t* R,
                                               const uint16_t* U, const uint16_t* L, int rows,
                                               int tid) {
  RowPieces x;
  if (tid < rows * 16) {
    x.k = *reinterpret_cast<const uint4*>(K + tid * 8);
    x.r = *reinterpret_cast<const uint4*>(R + tid * 8);
    x.u = *reinterpret_cast<const uint4*>(U + tid * 8);
  }
  if (tid < rows * 32) x.f0 = *reinterpret_cast<const uint4*>(F + tid * 4);
  if (tid + NTHR < rows * 32) x.f1 = *reinterpret_cast<const uint4*>(F + (tid + NTHR) * 4);
  if (tid < rows * 2) x.l = *reinterpret_cast<const uint4*>(L + tid * 8);
  return x;
}
__device__ __forceinline__ void store_rows(const RowPieces& x, uint16_t* K, float* F, uint16_t* R,
                                           uint16_t* U, uint16_t* L, int rows, int tid) {
  if (tid < rows * 16) {
    *reinterpret_cast<uint4*>(K + tid * 8) = x.k;
    *reinterpret_cast<uint4*>(R + tid * 8) = x.r;
    *reinterpret_cast<uint4*>(U + tid * 8) = x.u;
  }
  if (tid < rows * 32) *reinterpret_cast<uint4*>(F + tid * 4) = x.f0;
  if (tid + NTHR < rows * 32) *reinterpret_cast<uint4*>(F + (tid + NTHR) * 4) = x.f1;
  if (tid < rows * 2) *reinterpret_cast<uint4*>(L + tid * 8) = x.l;
}

// the first STAMP values of a row, for the step kernel's test of a state the caller replaced
struct Head {
  uint32_t w[STAMP];
};
__device__ __forceinline__ Head load_head(const float* p) {
  Head x;
#pragma unroll
  for (int i = 0; i < STAMP; ++i) x.w[i] = reinterpret_cast<const uint32_t*>(p)[i];
  return x;
}
__device__ __forceinline__ bool differ(const Head& a, const Head& b) {
  uint32_t d = 0u;
#pragma unroll
  for (int i = 0; i < STAMP; ++i) d |= a.w[i] ^ b.w[i];
  return d != 0u;
}

// Settle each slot's pending verify with accepted[b] rows kept, then record for a span of n rows.
__global__ void __launch_bounds__(NTHR)
    SettleKernel(const int* __restrict__ idx, const int* __restrict__ accepted, int n, float* state,
                 uint16_t* state16, int* cnt, float* pref, uint16_t* Kc, float* Kf, uint16_t* Rc,
                 uint16_t* Uc, uint16_t* Lc, float* stamp, int* meta, float* vpref,
                 const float* __restrict__ phist, float* vstate, uint16_t* vK, float* vF,
                 uint16_t* vR, uint16_t* vU, uint16_t* vL, int cap, int H, int S) {
  const int tid = threadIdx.x, h = blockIdx.x % H, b = blockIdx.x / H;
  const int slot = idx[b];
  const int kept = accepted ? accepted[b] : 0;
  if (slot < 0 || slot >= S) return;
  const size_t sh = (size_t)slot * H + h, r16 = sh * CH * D;
  float* S32 = state + sh * D * D;
  float* V32 = vstate + sh * D * D;
  // three rounds of loads, each issued whole before its first use: by slot, by the record's counts
  const int* m = meta + sh * META;
  const int pending = m[0], after = m[1], before = m[2], saved = m[3];
  const int c0 = cnt[sh];
  const Head s_cur = load_head(S32), s_old = load_head(stamp + sh * STAMP),
             p_cur = load_head(pref + sh * D);
  float p_now = 0.0f, p_rec = 0.0f, p_row = 0.0f;
  if (tid < D) {
    p_now = pref[sh * D + tid];
    p_rec = vpref[sh * D + tid];
  }
  const int a = accepted ? (kept < 0 ? 0 : kept) : pending;
  // read ahead of the checks below: the row index stays inside the record whatever the meta holds
  const Head p_last =
      load_head(phist + (sh * cap + (pending > 0 && pending <= cap ? pending - 1 : 0)) * D);
  if (tid < D && a > 0 && a <= cap) p_row = phist[(sh * cap + a - 1) * D + tid];
  const bool moved = c0 < 0 || differ(s_cur, s_old);
  // the record stands only while the count word (every later write renumbers it), the state and
  // the prefix are as the verify left them
  const bool live = pending > 0 && pending <= cap && saved < CH && c0 == after && !moved &&
                    !differ(p_cur, p_last);
  const bool back = live && a < pending;
  const int pos = before + a;
  // kept rows stop before the boundary the verify crossed: its state and rows come back
  const bool undo = back && saved >= 0 && pos < CH;
  const float pv = !back ? p_now : (a > 0 ? p_row : p_rec);
  __syncthreads();
  if (back && tid < D) pref[sh * D + tid] = pv;
  if (undo) {
    uint16_t* S16 = state16 + sh * D * D;
    // the state and its bf16 copy as the step header's begin writes it
    float4 x[8], y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[i] = *reinterpret_cast<const float4*>(V32 + 8 * (tid + i * NTHR));
      y[i] = *reinterpret_cast<const float4*>(V32 + 8 * (tid + i * NTHR) + 4);
    }
    // the recorded rows are loaded before the first store
    const RowPieces rp =
        load_rows(vK + r16, vF + r16, vR + r16, vU + r16, vL + sh * CH * CH, saved, tid);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e8 = 8 * (tid + i * NTHR);
      *reinterpret_cast<float4*>(S32 + e8) = x[i];
      *reinterpret_cast<float4*>(S32 + e8 + 4) = y[i];
      *reinterpret_cast<uint4*>(S16 + e8) =
          make_uint4(bi_decode::f2bf_x2(x[i].x, x[i].y), bi_decode::f2bf_x2(x[i].z, x[i].w),
                     bi_decode::f2bf_x2(y[i].x, y[i].y), bi_decode::f2bf_x2(y[i].z, y[i].w));
    }
    if (tid < STAMP) stamp[sh * STAMP + tid] = V32[tid];
    store_rows(rp, Kc + r16, Kf + r16, Rc + r16, Uc + r16, Lc + sh * CH * CH, saved, tid);
  }
  // the slot's count now: where the kept rows leave it, else as found
  const int p = back ? (pos & (CH - 1)) : (moved ? 0 : (c0 & (CH - 1)));
  if (n <= 0) {
    if (tid == 0) {
      meta[sh * META] = 0;
      if (back) cnt[sh] = bi_decode::next_count(c0, p);
    }
    return;
  }
  __syncthreads();
  const int rows = p + n - CH;
  if (tid < D) vpref[sh * D + tid] = pv;
  if (rows >= 0) {
    // one round of loads before the first store; after an undo the record already holds the state
    uint4 x[16];
    if (!undo) {
#pragma unroll
      for (int i = 0; i < 16; ++i)
        x[i] = *reinterpret_cast<const uint4*>(S32 + 4 * (tid + i * NTHR));
    }
    const RowPieces rp =
        load_rows(Kc + r16, Kf + r16, Rc + r16, Uc + r16, Lc + sh * CH * CH, rows, tid);
    if (!undo) {
#pragma unroll
      for (int i = 0; i < 16; ++i) *reinterpret_cast<uint4*>(V32 + 4 * (tid + i * NTHR)) = x[i];
    }
    store_rows(rp, vK + r16, vF + r16, vR + r16, vU + r16, vL + sh * CH * CH, rows, tid);
  }
  // the word the span leaves: one more write behind the count as this kernel leaves it
  const int c1 = back ? bi_decode::next_count(c0, p) : c0;
  const int c2 = bi_decode::next_count(c1, (p + n) & (CH - 1));
  if (tid < META) {
    const int w[META] = {n, c2, p, rows < 0 ? -1 : rows};
    meta[sh * META + tid] = w[tid];
  }
  if (tid == 0 && back) cnt[sh] = c1;
}

inline cudaError_t Settle(const int* slots, const int* accepted, int n, float* state,
                          uint16_t* state_bf16, int* cnt, float* prefix, uint16_t* k_inv_rows,
                          float* k_inv_f32_rows, uint16_t* rhs_rows, uint16_t* update_rows,
                          uint16_t* l_rows, float* stamp, int* meta, float* v_prefix,
                          const float* prefix_rows, float* v_state, uint16_t* v_k, float* v_kf,
                          uint16_t* v_r, uint16_t* v_u, uint16_t* v_l, int cap, int batch,
                          int num_heads, int num_slots, cudaStream_t stream) {
  SettleKernel<<<batch * num_heads, NTHR, 0, stream>>>(
      slots, accepted, n, state, state_bf16, cnt, prefix, k_inv_rows, k_inv_f32_rows, rhs_rows,
      update_rows, l_rows, stamp, meta, v_prefix, prefix_rows, v_state, v_k, v_kf, v_r, v_u, v_l,
      cap, num_heads, num_slots);
  return cudaGetLastError();
}

}  // namespace bi_verify
}  // namespace kda
}  // namespace flashinfer

#endif  // FLASHINFER_KDA_BATCH_INVARIANT_VERIFY_CUH_
