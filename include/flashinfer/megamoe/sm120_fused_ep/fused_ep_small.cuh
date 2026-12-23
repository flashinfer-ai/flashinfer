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
// fused_ep_small.cuh: TileMode::kSmall128 (M=128 x N<=32, 1 CTA/SM, 110 CTAs)
//   Direct-register W4A4 (mxf4nvf4.m16n8k64) & Strict W4A8 (mxf8f6f4.m16n8k32) small-B path
//   for 4-GPU single-socket all-LSA (B = 1..128, rows <= 16):
//     - Reuses the EXACT SAME ncclWindow_t symmetric buffer & FusedEpArgs (0 cudaIpc!)
//     - Zero grid.sync(), t=0 pf0 L2 weight prefetch, optional in-kernel fused BF16 quant,
//       1-pass expert-sorted ulist dispatch, direct BF16 small_comb return, <2us LSA barrier!
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fused_ep {

constexpr int kSmallMaxT = 256;
constexpr int kSmallWarps = 8;
constexpr int kSmallThreads = kSmallWarps * 32;  // 256 threads/CTA, 1 CTA/SM
constexpr int kSmallM = 128;                     // 8 warps x 16 weight rows
constexpr int kPfAheadSmall = 128;
static_assert(kSmallWarps == 8, "lsa_disp_prog fixed stride 8 requires kSmallWarps == 8");
static_assert(kSmallMaxComm <= kMaxCommLsa, "kSmallMaxComm must fit within kMaxCommLsa");

__device__ __forceinline__ void atomic_add_smem_agg(int* base, int idx) {
  const unsigned m = __match_any_sync(__activemask(), idx);
  const int leader = __ffs(m) - 1;
  if ((int(threadIdx.x) & 31) == leader) atomicAdd(base + idx, __popc(m));
}

__device__ __forceinline__ int atomic_inc_smem_agg(int* base, int idx) {
  const unsigned mask = __activemask();
  const unsigned same = __match_any_sync(mask, idx);
  const int lane = int(threadIdx.x) & 31;
  const int leader = __ffs(same) - 1;
  int base_slot = 0;
  if (lane == leader) base_slot = atomicAdd(base + idx, __popc(same));
  base_slot = __shfl_sync(mask, base_slot, leader);
  return base_slot + __popc(same & ((1u << lane) - 1u));
}

__device__ __forceinline__ void quad_transpose(uint32_t (&v)[4], int c) {
#pragma unroll
  for (int m = 2; m >= 1; m >>= 1) {
    const bool hi = (c & m) != 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (q & m) continue;
      const uint32_t r = __shfl_xor_sync(0xffffffffu, hi ? v[q] : v[q | m], m);
      if (hi)
        v[q] = r;
      else
        v[q | m] = r;
    }
  }
}

__device__ __forceinline__ uint32_t spread4(uint32_t w, uint32_t half_selector) {
  const uint32_t t = __byte_perm(w, 0u, half_selector);
  return ((t & 0x000F000Fu) << 2) | ((t & 0x00F000F0u) << 6);
}

template <ActDtype kAct, int NH, bool kKeep>
__device__ __forceinline__ void item_gemm_small128(float (&acc)[NH][4], const uint8_t* W,
                                                   const uint32_t* WS, int nb0, int N, int K,
                                                   int scale_layout,
                                                   const uint8_t* const (&xrow)[NH],
                                                   const uint32_t* const (&xsrow)[NH], int lane) {
  const int g = lane >> 2, c = lane & 3;
  const int kq = K >> 7;  // K / 128 (even since K % 256 == 0)
  const uint4* wp[2];
#pragma unroll
  for (int r = 0; r < 2; ++r)
    wp[r] = reinterpret_cast<const uint4*>(W + size_t(nb0 * 16 + g + 8 * r) * (K >> 1)) + c;
  int sp_step = 16;
  const uint32_t* sp = ws_lane_ptr(WS, nb0, N, kq, lane, scale_layout, sp_step);
#pragma unroll
  for (int h = 0; h < NH; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
  const char* pf = reinterpret_cast<const char*>(W) + size_t(nb0 * 16 + (lane & 15)) * (K >> 1);
  auto ldw = [&](const uint4* p) { return kKeep ? __ldcg(p) : __ldcs(p); };

  if constexpr (kAct == ActDtype::kMXFP4) {
    const uint32_t* xp32[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) xp32[h] = reinterpret_cast<const uint32_t*>(xrow[h]) + c;
    for (int k0 = 0; k0 < kq; k0 += 2) {
      if (lane < 16 && k0 * 64 + kPfAheadSmall < (K >> 1))
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + k0 * 64 + kPfAheadSmall));
      uint4 wq[2][2];
      uint32_t sfa[2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int r = 0; r < 2; ++r) wq[p][r] = ldw(wp[r] + (k0 + p) * 4);
        sfa[p] = __ldg(sp + size_t(k0 + p) * sp_step);
      }
      uint32_t wv[2][4][2];
#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          uint32_t v[4] = {wq[p][r].x, wq[p][r].y, wq[p][r].z, wq[p][r].w};
          quad_transpose(v, c);
#pragma unroll
          for (int b = 0; b < 4; ++b) wv[p][b][r] = v[b];
        }
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int k128 = k0 + p;
        uint32_t sfb[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) sfb[h] = __ldca(xsrow[h] + k128);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const uint16_t sel = uint16_t(u * 2);
          const uint32_t af[4] = {wv[p][u * 2][0], wv[p][u * 2][1], wv[p][u * 2 + 1][0],
                                  wv[p][u * 2 + 1][1]};
#pragma unroll
          for (int h = 0; h < NH; ++h) {
            const uint32_t b0 = __ldca(xp32[h] + k128 * 16 + u * 8);
            const uint32_t b1 = __ldca(xp32[h] + k128 * 16 + u * 8 + 4);
            mma_w4a4(acc[h], af, b0, b1, sfa[p], sel, sfb[h], sel);
          }
        }
      }
    }
  } else {
    const uint2* xp64[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) xp64[h] = reinterpret_cast<const uint2*>(xrow[h]) + c;
    for (int k0 = 0; k0 < kq; k0 += 2) {
      if (lane < 16 && k0 * 64 + kPfAheadSmall < (K >> 1))
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + k0 * 64 + kPfAheadSmall));
      uint4 wq[2][2];
      uint32_t sfa[2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int r = 0; r < 2; ++r) wq[p][r] = ldw(wp[r] + (k0 + p) * 4);
        sfa[p] = __ldg(sp + size_t(k0 + p) * sp_step);
      }
      uint32_t wv[2][4][2];
#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          uint32_t v[4] = {wq[p][r].x, wq[p][r].y, wq[p][r].z, wq[p][r].w};
          quad_transpose(v, c);
#pragma unroll
          for (int b = 0; b < 4; ++b) wv[p][b][r] = v[b];
        }
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int k128 = k0 + p;
        uint32_t sfb[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) sfb[h] = __ldca(xsrow[h] + k128);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint16_t sel = uint16_t(u);
          const uint32_t wg = wv[p][u][0], wg8 = wv[p][u][1];
          const uint32_t af[4] = {spread4(wg, 0x4140u), spread4(wg8, 0x4140u),
                                  spread4(wg, 0x4342u), spread4(wg8, 0x4342u)};
#pragma unroll
          for (int h = 0; h < NH; ++h) {
            const uint2 b = __ldca(xp64[h] + (k128 * 4 + u) * 4);
            mma_w4a8(acc[h], af, b.x, b.y, sfa[p], sel, sfb[h], sel);
          }
        }
      }
    }
  }
}

template <int kCommMax>
struct SmallMapSmem {
  int w_off[kMaxEl][kMaxWorld + 1];
  uint16_t need[kMaxWE][kCommMax];
  int grp_prefix[kMaxEl + 1];
  int row_prefix[kMaxEl + 1];
  int ne[kMaxEl];
  short nch[kMaxEl];
  unsigned char cs[kMaxEl];
  unsigned char cpi_p[kMaxEl];
  int eff_lag;
};

template <int kCommMax>
__device__ __forceinline__ void token_src_smem(const SmallMapSmem<kCommMax>& sm, int el, int r_idx,
                                               int W, int& w_out, int& i_out) {
  int w = 0;
  while (w < W - 1 && r_idx >= sm.w_off[el][w + 1]) ++w;
  w_out = w;
  i_out = r_idx - sm.w_off[el][w];
}

template <ActDtype kAct, int NH, bool kKeep, int kCommMax>
__device__ __forceinline__ void chunk_small128(bool fc1, const FusedEpArgs& a,
                                               const SmallMapSmem<kCommMax>& sm,
                                               const uint2* stab2_in, const uint8_t* disp_in,
                                               float* s_tile, int el, int r0, int nrow,
                                               size_t rbase, int rb, int nb0, int warp, int lane) {
  constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  const int H = a.H, I = a.I, W = a.W, TCAP = a.TCAP, TOPK = a.TOPK;
  const int g = lane >> 2, c = lane & 3;
  const size_t act_stride = kIsFp8 ? size_t(H) : size_t(H >> 1);
  const size_t inter_stride = kIsFp8 ? size_t(I) : size_t(I >> 1);
  const size_t RX = kIsFp8 ? disp_row_bytes_fp8(H) : disp_row_bytes_fp4(H);
  const int isw = inter_s_words(I);

  float acc[NH][4];
  const uint8_t* xr[NH];
  const uint32_t* xs[NH];
  if (fc1) {
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      const int j = r0 + ((h * 8 + g < nrow) ? (h * 8 + g) : 0);
      int w, i;
      token_src_smem(sm, el, j, W, w, i);
      const uint2 st2 = __ldcg(stab2_in + (size_t(el) * W + w) * TCAP + i);
      const int t = int((st2.x >> 19) & 0x1FFFu);
      if (w == a.rank && a.x_bf16 == nullptr) {
        xr[h] = a.x_act + size_t(t) * act_stride;
        xs[h] = reinterpret_cast<const uint32_t*>(a.x_sf + size_t(t) * (H >> 5));
      } else {
        const uint8_t* row = disp_in + (size_t(w) * TCAP + t) * RX;
        xr[h] = row;
        xs[h] = reinterpret_cast<const uint32_t*>(row + act_stride);
      }
    }
    const uint8_t* w1_el = a.w1_ptr + size_t(el) * (size_t(2 * I) * (H >> 1));
    const uint32_t* ws1_el = a.w1_sfb + size_t(el) * a.w1s_stride_u32;
    item_gemm_small128<kAct, NH, kKeep>(acc, w1_el, ws1_el, nb0, 2 * I, H, a.scale_layout, xr, xs,
                                        lane);
    constexpr int kItemInter = kSmallM / 2;  // 64
    constexpr int kGroups = kItemInter / 32; // 2
    const int col = warp * 8 + g;
#pragma unroll
    for (int th = 0; th < NH; ++th)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float gate_raw = acc[th][h];
        const float up_raw = acc[th][2 + h];
        const float gate = (a.swiglu_limit > 0.f) ? fminf(gate_raw, a.swiglu_limit) : gate_raw;
        const float up = (a.swiglu_limit > 0.f)
                             ? fminf(fmaxf(up_raw, -a.swiglu_limit), a.swiglu_limit)
                             : up_raw;
        s_tile[(th * 8 + 2 * c + h) * kItemInter + col] = gate / (1.f + __expf(-gate)) * up;
      }
    __syncthreads();
    for (int u = int(threadIdx.x); u < nrow * kGroups; u += kSmallThreads) {
      const int tk = u >> 1, gi = u & 1;
      float v[32];
      float amax = 0.f;
      bool has_nan = false;
#pragma unroll
      for (int q = 0; q < 32; ++q) {
        const float fv = s_tile[tk * kItemInter + gi * 32 + q];
        v[q] = fv;
        if (fv != fv) has_nan = true;
        amax = fmaxf(amax, fabsf(fv));
      }
      const size_t r = rbase + r0 + tk;
      const int grp = rb * kGroups + gi;
      if constexpr (!kIsFp8) {
        uint32_t q4[4];
        const uint8_t sc = quant32_mxfp4(v, amax, has_nan, q4);
        *reinterpret_cast<uint4*>(a.inter + r * inter_stride + grp * 16) =
            make_uint4(q4[0], q4[1], q4[2], q4[3]);
        reinterpret_cast<uint8_t*>(a.inter_s + r * isw)[grp] = sc;
      } else {
        uint32_t q8[8];
        const uint8_t sc = quant32_mxfp8(v, amax, has_nan, q8);
        uint4* dst_i = reinterpret_cast<uint4*>(a.inter + r * inter_stride + grp * 32);
        dst_i[0] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
        dst_i[1] = make_uint4(q8[4], q8[5], q8[6], q8[7]);
        reinterpret_cast<uint8_t*>(a.inter_s + r * isw)[grp] = sc;
      }
    }
    __syncthreads();
  } else {
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      const size_t r = rbase + r0 + ((h * 8 + g < nrow) ? (h * 8 + g) : 0);
      xr[h] = a.inter + r * inter_stride;
      xs[h] = a.inter_s + r * isw;
    }
    const uint8_t* w2_el = a.w2_ptr + size_t(el) * (size_t(H) * (I >> 1));
    const uint32_t* ws2_el = a.w2_sfb + size_t(el) * a.w2s_stride_u32;
    item_gemm_small128<kAct, NH, kKeep>(acc, w2_el, ws2_el, nb0, H, I, a.scale_layout, xr, xs,
                                        lane);
    const int col = warp * 16 + g;
#pragma unroll
    for (int th = 0; th < NH; ++th)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        s_tile[(th * 8 + 2 * c + h) * kSmallM + col] = acc[th][h];
        s_tile[(th * 8 + 2 * c + h) * kSmallM + col + 8] = acc[th][2 + h];
      }
    __syncthreads();
    constexpr int kVec = kSmallM / 8;  // 16
    for (int u = int(threadIdx.x); u < nrow * kVec; u += kSmallThreads) {
      const int tk = u / kVec, q = u % kVec;
      int w, i;
      token_src_smem(sm, el, r0 + tk, W, w, i);
      const uint2 st2 = __ldcg(stab2_in + (size_t(el) * W + w) * TCAP + i);
      const int t = int((st2.x >> 19) & 0x1FFFu);
      const int k_idx = int(st2.x & 7u);
      uint32_t pk[4];
#pragma unroll
      for (int pp = 0; pp < 4; ++pp) {
        const __nv_bfloat162 b2 =
            __floats2bfloat162_rn(s_tile[tk * kSmallM + q * 8 + 2 * pp],
                                  s_tile[tk * kSmallM + q * 8 + 2 * pp + 1]);
        pk[pp] = *reinterpret_cast<const uint32_t*>(&b2);
      }
      __nv_bfloat16* const dst =
          reinterpret_cast<__nv_bfloat16*>(a.peer_lsa[w] + a.off.small_comb) +
          (size_t(t) * TOPK + k_idx) * H + rb * kSmallM + q * 8;
      const uint4 out_v = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      *reinterpret_cast<uint4*>(dst) = out_v;
    }
    __syncthreads();
  }
}

template <int kCommMax>
__device__ __forceinline__ int small_items_before(const SmallMapSmem<kCommMax>& sm, int q, int EL,
                                                  int lag, int nblk1, int nblk2) {
  const int g1 = sm.grp_prefix[min(q, EL)];
  const int g2 = (q > lag) ? sm.grp_prefix[min(q - lag, EL)] : 0;
  return g1 * nblk1 + g2 * nblk2;
}

template <ActDtype kAct, int kMaxNH = 4>
__global__ void __launch_bounds__(kSmallThreads, 1)
fused_ep_small128_kernel(const __grid_constant__ FusedEpArgs a) {
  constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  constexpr int kCommMax = (kMaxNH == 2) ? 4 : kSmallMaxComm;
  constexpr int kTileFloats = ((kMaxNH * 8 * kSmallM) > (kMaxWE * kCommMax))
                                  ? (kMaxNH * 8 * kSmallM)
                                  : (kMaxWE * kCommMax);
  __shared__ int s_item, s_ok, s_epoch, s_need_rdy;
  __shared__ unsigned s_rdy[kMaxEl / 32];
  __shared__ SmallMapSmem<kCommMax> sm;
  __shared__ __align__(16) float s_tile[kTileFloats];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = int(blockIdx.x);
  const int ncta = int(gridDim.x);
  const int H = a.H, I = a.I, EL = a.EL, W = a.W, TOPK = a.TOPK, TCAP = a.TCAP, T = a.T;
  const int NC = a.n_comm_lsa;
  const int MS_LSA = meta_ints_lsa(EL);
  const size_t act_stride = kIsFp8 ? size_t(H) : size_t(H >> 1);
  const size_t RX = kIsFp8 ? disp_row_bytes_fp8(H) : disp_row_bytes_fp4(H);
  const int64_t we64 = int64_t(W) * EL;
  const int my_proto = proto_sig_v10((kMaxNH == 2) ? 2 : 1, NC, int(kAct), H >> 8, TOPK, EL);

  if (tid == 0) {
    s_epoch = a.ctrl->epoch + 1;
    if (bid == 0 && a.record_ts) a.ctrl->ts[0] = gtime();
  }
  if (tid < kMaxEl / 32) s_rdy[tid] = 0u;
  __syncthreads();
  const int epoch = s_epoch;
  const int rhalf = (epoch & 1) * W * MS_LSA;

  uint2* const stab2_in = reinterpret_cast<uint2*>(a.sym_local + a.off.stab2_in);
  uint8_t* const disp_in = a.sym_local + a.off.disp_in;
  int* const lsa_meta_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_meta_flag);
  uint64_t* const lsa_disp_prog = reinterpret_cast<uint64_t*>(a.sym_local + a.off.lsa_disp_prog);
  int* const lsa_ret_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_ret_flag);
  const bool is_comm = (bid < NC);

  // ---------------- Phase 1: Zero-grid.sync routing exchange (W tail CTAs) ----------------
  {
    const int d = ncta - 1 - bid;
    if (d >= 0 && d < W) {
      int* const dst =
          reinterpret_cast<int*>(a.peer_lsa[d] + a.off.meta_in) + rhalf + a.rank * MS_LSA;
      int* const red = reinterpret_cast<int*>(s_tile);
      const int NR = EL * (1 + NC);
      for (int u = tid; u < NR; u += kSmallThreads) red[u] = 0;
      __syncthreads();
      for (int t = tid; t < T; t += kSmallThreads) {
        int er[kMaxTopk];
        const int64_t* ids = a.topk_ids + size_t(t) * TOPK;
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          int e = (k < TOPK) ? map_eid(a, ids[k], we64) : -1;
          if (e >= 0) {
#pragma unroll
            for (int j = 0; j < k; ++j)
              if (er[j] == e) e = -1;
          }
          er[k] = e;
        }
        int f[kMaxWorld];
#pragma unroll
        for (int d2 = 0; d2 < kMaxWorld; ++d2) f[d2] = EL;
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          const int e = er[k];
          if (e < 0) continue;
          const int own = e / EL, loc = e - own * EL;
          if (own == d) atomic_add_smem_agg(red, loc);
#pragma unroll
          for (int d2 = 0; d2 < kMaxWorld; ++d2)
            if (own == d2) f[d2] = min(f[d2], loc);
        }
        const int t_mod = t % NC;
#pragma unroll
        for (int d2 = 0; d2 < kMaxWorld; ++d2) {
          if (d2 >= W || f[d2] >= EL) continue;
          const int el0 = f[d2] + (d2 > d ? 1 : 0);
          if (el0 < EL) atomic_add_smem_agg(red, EL + el0 * NC + t_mod);
        }
      }
      __syncthreads();
      if (tid == 0) *reinterpret_cast<int4*>(dst) = make_int4(T, my_proto, 0x56390010, NC);
      int* const rdst = dst + 4;
      for (int v = tid; v < (NR + 3) / 4; v += kSmallThreads) {
        int q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = (4 * v + j < NR) ? red[4 * v + j] : 0;
        *reinterpret_cast<int4*>(rdst + 4 * v) = make_int4(q[0], q[1], q[2], q[3]);
      }
      fence_acq_rel_sys();
      __syncthreads();
      if (tid == 0) {
        int* pf = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.lsa_meta_flag);
        st_rel_sys_i32(pf + a.rank, epoch);
        if (d == a.rank && a.record_ts) a.ctrl->ts[1] = gtime();
      }
      __syncthreads();
    }
  }

  // ---------------- t=0 L2 prefetch of locally routed experts' FC1 weights ----------------
  if (!is_comm && a.pf0_bytes > 0) {
    unsigned* known = s_rdy;
    __syncthreads();
    for (int u = tid; u < T * TOPK; u += kSmallThreads) {
      const int me = map_eid(a, a.topk_ids[u], we64);
      if (me >= 0 && me / EL == a.rank) {
        const int loc = me % EL;
        atomicOr(&known[loc >> 5], 1u << (loc & 31));
      }
    }
    __syncthreads();
    uint32_t nk = 0;
    for (int q = 0; q < kMaxEl / 32; ++q) nk += uint32_t(__popc(known[q]));
    if (nk > 0) {
      const size_t l1_stride = size_t(2 * I) * (H >> 1);
      const size_t l2_stride = size_t(H) * (I >> 1);
      const uint32_t max_lines1 = uint32_t(l1_stride >> 7);
      const uint32_t max_lines2 = uint32_t(l2_stride >> 7);
      const uint32_t budget_lines = uint32_t(a.pf0_bytes >> 7);
      const bool pf_both = (uint64_t(nk) * (max_lines1 + max_lines2) <= uint64_t(budget_lines));
      const uint32_t lpe = pf_both ? (max_lines1 + max_lines2) : min(max_lines1, budget_lines / nk);
      const uint32_t lines = lpe * nk;
      const int nb = ncta - NC, b = bid - NC;
      if (nb > 0 && b >= 0 && lpe > 0) {
        for (uint32_t l = uint32_t(b) * kSmallThreads + tid; l < lines;
             l += uint32_t(nb) * kSmallThreads) {
          int ki = int(l / lpe), el = -1;
          const uint32_t line_in_el = l - uint32_t(ki) * lpe;
          for (int q = 0; q < kMaxEl / 32 && el < 0; ++q) {
            const int pc = __popc(known[q]);
            if (ki < pc) {
              unsigned rest = known[q];
              for (int z = 0; z < ki; ++z) rest &= rest - 1;
              el = q * 32 + __ffs(rest) - 1;
            } else {
              ki -= pc;
            }
          }
          const char* p = (line_in_el < max_lines1)
                              ? (reinterpret_cast<const char*>(a.w1_ptr + size_t(el) * l1_stride) +
                                 size_t(line_in_el) * 128)
                              : (reinterpret_cast<const char*>(a.w2_ptr + size_t(el) * l2_stride) +
                                 size_t(line_in_el - max_lines1) * 128);
          asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
          if (nk >= 16)
            asm volatile("nanosleep.u32 512;");
          else if (nk >= 8)
            asm volatile("nanosleep.u32 128;");
        }
      }
    }
    __syncthreads();
    if (tid < kMaxEl / 32) s_rdy[tid] = 0u;
    __syncthreads();
  }

  // ---------------- Phase 2: 1-pass expert-sorted ulist dispatch + optional fused BF16 quant ----------------
  if (is_comm) {
    int* const hist = reinterpret_cast<int*>(s_tile);
    int* const sbase_s = hist + kMaxWE;
    const int c = bid;
    const int WE = W * EL;
    int* const ulist = a.ulist + size_t(c) * TCAP * (W + TOPK);
    int* const uslot = ulist + size_t(TCAP) * W;

    if (a.x_bf16 != nullptr && T > c) {
      const int nblk = H >> 5;
      const int my_nt = (T - 1 - c) / NC + 1;
      const int total_q = my_nt * nblk;
      uint8_t* const my_inbox = disp_in + size_t(a.rank) * TCAP * RX;
      for (int idx = tid; idx < total_q; idx += kSmallThreads) {
        const int ti = idx / nblk;
        const int blk = idx - ti * nblk;
        const int t = c + ti * NC;
        uint8_t* const row_dst = my_inbox + size_t(t) * RX;
        const uint4* src = reinterpret_cast<const uint4*>(a.x_bf16 + size_t(t) * H + blk * 32);
        if constexpr (!kIsFp8) {
          quant32_bf16_to_mxfp4(src, reinterpret_cast<uint4*>(row_dst + blk * 16),
                                row_dst + act_stride + blk);
        } else {
          quant32_bf16_to_mxfp8(src, reinterpret_cast<uint4*>(row_dst + blk * 32),
                                row_dst + act_stride + blk);
        }
      }
    }

    for (int u = tid; u < WE; u += kSmallThreads) hist[u] = sbase_s[u] = 0;
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
      for (int t = (pass == 1 ? c + tid * NC : tid); t < T;
           t += (pass == 1 ? kSmallThreads * NC : kSmallThreads)) {
        const int rem = (pass == 1) ? c : (t % NC);
        if (pass == 0 && rem > c) continue;
        const bool mine = (rem == c);
        int er[kMaxTopk];
        const int64_t* ids = a.topk_ids + size_t(t) * TOPK;
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          int e = (k < TOPK) ? map_eid(a, ids[k], we64) : -1;
          if (e >= 0) {
#pragma unroll
            for (int j = 0; j < k; ++j)
              if (er[j] == e) e = -1;
          }
          er[k] = e;
        }
        int f[kMaxWorld];
#pragma unroll
        for (int d2 = 0; d2 < kMaxWorld; ++d2) f[d2] = EL;
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          const int e = er[k];
          if (e < 0) continue;
          if (pass == 0 && rem < c) atomic_add_smem_agg(sbase_s, e);
          if (!mine) continue;
          if (pass == 1) uslot[size_t(t) * TOPK + k] = atomic_inc_smem_agg(sbase_s, e);
          const int own = e / EL, loc = e - own * EL;
#pragma unroll
          for (int d2 = 0; d2 < kMaxWorld; ++d2)
            if (own == d2) f[d2] = min(f[d2], loc);
        }
        if (!mine) continue;
#pragma unroll
        for (int d2 = 0; d2 < kMaxWorld; ++d2) {
          if (d2 < W && f[d2] < EL) {
            const int key = f[d2] * W + d2;
            if (pass == 0)
              atomic_add_smem_agg(hist, key);
            else
              ulist[atomic_inc_smem_agg(hist, key)] = (t << 3) | d2;
          }
        }
      }
      __syncthreads();
      if (pass == 0) {
        if (warp == 0) {
          int run = 0;
          for (int base = 0; base < WE; base += 32) {
            const int i = base + lane;
            const int v = (i < WE) ? hist[i] : 0;
            int incl = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int y = __shfl_up_sync(0xffffffffu, incl, o);
              if (lane >= o) incl += y;
            }
            if (i < WE) hist[i] = run + incl - v;
            run += __shfl_sync(0xffffffffu, incl, 31);
          }
        }
        __syncthreads();
      }
    }
    fence_acq_rel_gpu();
    const int nunits = hist[WE - 1];
    __syncthreads();

    const int n4 = kIsFp8 ? (H / 16) : (H / 32);
    const int n2 = H / 256;
    int done = 0;
    for (int q = warp; q < nunits; q += kSmallWarps) {
      const int u = ulist[q], t = u >> 3, d = u & 7;
      const int64_t id_l = (lane < TOPK) ? a.topk_ids[size_t(t) * TOPK + lane] : -1;
      int e = map_eid(a, id_l, we64);
      const unsigned dup_m = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && (__ffs(dup_m) - 1) != lane) e = -1;
      if (e >= 0 && e / EL == d) {
        const uint32_t meta = (uint32_t(t) << 19) | (uint32_t(t) << 6) | uint32_t(lane);
        uint2* st_dst = reinterpret_cast<uint2*>(a.peer_lsa[d] + a.off.stab2_in);
        st_dst[(size_t(e % EL) * W + a.rank) * TCAP + uslot[size_t(t) * TOPK + lane]] =
            make_uint2(meta, 0u);
      }
      if (d != a.rank) {
        uint8_t* const dst_row =
            a.peer_lsa[d] + a.off.disp_in + (size_t(a.rank) * TCAP + t) * RX;
        const uint8_t* const my_row =
            (a.x_bf16 != nullptr) ? (disp_in + (size_t(a.rank) * TCAP + t) * RX) : nullptr;
        const uint4* const src4 =
            reinterpret_cast<const uint4*>(my_row ? my_row : (a.x_act + size_t(t) * act_stride));
        uint4* const dst4 = reinterpret_cast<uint4*>(dst_row);
#pragma unroll 1
        for (int b = 0; b < n4; b += 4 * 32) {
          uint4 v[4];
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
            if (b + jj * 32 + lane < n4)
              v[jj] = my_row ? __ldca(src4 + b + jj * 32 + lane)
                             : __ldg(src4 + b + jj * 32 + lane);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
            if (b + jj * 32 + lane < n4) dst4[b + jj * 32 + lane] = v[jj];
        }
        const uint2* const sf_src = reinterpret_cast<const uint2*>(
            my_row ? (my_row + act_stride) : (a.x_sf + size_t(t) * (H >> 5)));
        if (lane < n2)
          reinterpret_cast<uint2*>(dst_row + act_stride)[lane] =
              my_row ? __ldca(sf_src + lane) : __ldg(sf_src + lane);
      }
      ++done;
      if ((done & 1) == 0 || q + kSmallWarps >= nunits) {
        fence_acq_rel_sys();
        __syncwarp();
        if (lane < W) {
          uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[lane] + a.off.lsa_disp_prog);
          st_rel_sys_u64(pp + (a.rank * kMaxCommLsa + c) * kSmallWarps + warp,
                         prog_val64(uint32_t(epoch), uint32_t(done)));
        }
      }
    }
    __syncthreads();
    if (tid == 0 && c == 0 && a.record_ts) a.ctrl->ts[2] = gtime();
  }

  // ---------------- Phase 3: Parallel SMEM Map Decode (zero global gmap traffic!) ----------------
  if (tid == 0) {
    bool ok = true;
    for (int w = 0; w < W && ok; ++w) {
      if (!wait_ge_i32(lsa_meta_flag + w, epoch, true)) ok = false;
    }
    const int* const rb_chk =
        reinterpret_cast<const int*>(a.sym_local + a.off.meta_in) + rhalf;
    if (ok) {
      for (int w = 0; w < W; ++w) {
        if (__ldcg(rb_chk + w * MS_LSA + 2) != 0x56390010 ||
            __ldcg(rb_chk + w * MS_LSA + 1) != my_proto ||
            __ldcg(rb_chk + w * MS_LSA + 3) != NC) {
          ok = false;
          atomicCAS(&a.ctrl->err_code, 0, kErrProto);
          if (bid == 0) atomicAdd(&a.ctrl->err_count, 1);
        }
      }
    } else {
      atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
      atomicAdd(&a.ctrl->err_count, 1);
    }
    s_ok = ok ? 1 : 0;
  }
  __syncthreads();

  if (s_ok) {
    const int* const rb = reinterpret_cast<const int*>(a.sym_local + a.off.meta_in) + rhalf;
    int* const diff = reinterpret_cast<int*>(s_tile);
    for (int u = tid; u < W * EL; u += kSmallThreads) {
      const int w = u / EL, el = u - w * EL;
      sm.w_off[el][w] = __ldcg(rb + w * MS_LSA + 4 + el);
    }
    for (int u = tid; u < W * EL * NC; u += kSmallThreads) {
      const int w = u / (EL * NC), r = u - w * (EL * NC);
      diff[u] = __ldcg(rb + w * MS_LSA + 4 + EL + r);
    }
    __syncthreads();
    for (int u = warp; u < W * NC; u += kSmallWarps) {
      const int w = u / NC, cc = u - w * NC;
      int run = 0;
      for (int base = 0; base < EL; base += 32) {
        const int el = base + lane;
        int incl = (el < EL) ? diff[(w * EL + el) * NC + cc] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int y = __shfl_up_sync(0xffffffffu, incl, o);
          if (lane >= o) incl += y;
        }
        if (el < EL)
          sm.need[w * EL + el][cc] = sm.w_off[el][w] ? uint16_t(run + incl) : uint16_t(0);
        run += __shfl_sync(0xffffffffu, incl, 31);
      }
    }
    __syncthreads();
    for (int el = tid; el < EL; el += kSmallThreads) {
      int sum = 0;
      for (int w = 0; w < W; ++w) {
        const int cw = sm.w_off[el][w];
        sm.w_off[el][w] = sum;
        sum += cw;
      }
      sm.w_off[el][W] = sum;
      sm.ne[el] = sum;
    }
    __syncthreads();
    if (warp == 0) {
      int gsum = 0, rsum = 0;
      const int nblk1_m = (2 * I) / kSmallM;
      for (int base = 0; base < EL; base += 32) {
        const int el = base + lane;
        int ng = 0, nr = 0;
        if (el < EL) {
          const int ne = sm.ne[el];
          if (ne == 0) {
            sm.nch[el] = 0;
            sm.cs[el] = 8;
            sm.cpi_p[el] = 1;
          } else {
            constexpr int kCsCap = kMaxNH * 8;
            const int nch = (ne + kCsCap - 1) / kCsCap;
            const int cs = (nch > 1) ? kCsCap : ((ne + 7) & ~7);
            int cpi_p = 1;
            if (a.skew_cpi > 0 && ne > a.skew_cpi && nch > 8) {
              const int max_cpi = min(nch, 4);
              const int ng_t = (nch + max_cpi - 1) / max_cpi;
              cpi_p = (nch + ng_t - 1) / ng_t;
            }
            ng = (nch + cpi_p - 1) / cpi_p;
            nr = (ne + 7) & ~7;
            sm.nch[el] = short(nch);
            sm.cs[el] = static_cast<unsigned char>(cs);
            sm.cpi_p[el] = static_cast<unsigned char>(cpi_p);
          }
        }
        int ig = ng, ir = nr;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int v1 = __shfl_up_sync(0xffffffffu, ig, o);
          const int v2 = __shfl_up_sync(0xffffffffu, ir, o);
          if (lane >= o) {
            ig += v1;
            ir += v2;
          }
        }
        if (el < EL) {
          sm.grp_prefix[el + 1] = gsum + ig;
          sm.row_prefix[el + 1] = rsum + ir;
        }
        gsum += __shfl_sync(0xffffffffu, ig, 31);
        rsum += __shfl_sync(0xffffffffu, ir, 31);
      }
      __syncwarp();
      if (lane == 0) {
        sm.grp_prefix[0] = 0;
        sm.row_prefix[0] = 0;
        int eff_lag;
        if (a.lag > 0) {
          eff_lag = min(EL, a.lag);
        } else if (gsum * nblk1_m <= 2 * ncta || (T <= 4 && W * T * TOPK <= EL * 4)) {
          eff_lag = EL;
        } else {
          int wave1_lag = EL;
          for (int el = 1; el <= EL; ++el) {
            if (sm.grp_prefix[el] * nblk1_m >= ncta) {
              wave1_lag = el;
              break;
            }
          }
          eff_lag = (wave1_lag < EL) ? max(8, wave1_lag) : EL;
        }
        sm.eff_lag = eff_lag;
      }
    }
    __syncthreads();

    // ---------------- Phase 4: Persistent M=128 Direct-Reg Queue ----------------
    const int nblk1 = (2 * I) / kSmallM;
    const int nblk2 = H / kSmallM;
    const int lag = max(1, min(sm.eff_lag, EL));
    const int total_g = sm.grp_prefix[EL];
    const int total_items = total_g * (nblk1 + nblk2);
    int local_fc2_done = 0;

    while (true) {
      if (tid == 0) s_item = atomicAdd(&a.ctrl->queue, 1);
      __syncthreads();
      const int item = s_item;
      if (item >= total_items) break;

      int lo = 0, hi = EL + lag;
      while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (small_items_before(sm, mid, EL, lag, nblk1, nblk2) <= item)
          lo = mid;
        else
          hi = mid;
      }
      const int cur_step = lo;
      const int rem = item - small_items_before(sm, cur_step, EL, lag, nblk1, nblk2);
      const int n1q = (cur_step < EL)
                          ? ((sm.grp_prefix[cur_step + 1] - sm.grp_prefix[cur_step]) * nblk1)
                          : 0;
      const bool l1_c = (rem < n1q);
      const int el = l1_c ? cur_step : (cur_step - lag);
      const int loc = l1_c ? rem : (rem - n1q);
      const int nb = l1_c ? nblk1 : nblk2;
      const int gi = loc / nb;
      const int rb = loc - gi * nb;
      const int cpi_p = int(sm.cpi_p[el]);
      const int c0 = gi * cpi_p;
      const int c1 = min(int(sm.nch[el]), c0 + cpi_p);
      const int cs = int(sm.cs[el]);
      const int ne = sm.ne[el];
      const size_t rbase = size_t(sm.row_prefix[el]);
      const int nb0 = rb * 8 + warp;

      if (l1_c) {
        if (!((s_rdy[el >> 5] >> (el & 31)) & 1u)) {
          bool need_wait = true;
          if (NC > 1) {
            if (tid == 0) {
              s_need_rdy = (ld_acq_gpu_i32(&a.ctrl->el_ready[el]) == epoch) ? 0 : 1;
            }
            __syncthreads();
            need_wait = (s_need_rdy != 0);
          }
          if (need_wait) {
            const int blk_bytes = (H >> 6) * 512;
            const char* pbase = reinterpret_cast<const char*>(
                a.w1_ptr + size_t(el) * (size_t(2 * I) * (H >> 1)) +
                size_t(nb0) * 16 * (H >> 1));
            const int pf_lim = min(8192, blk_bytes);
            for (int o = lane * 128; o < pf_lim; o += 32 * 128)
              asm volatile("prefetch.global.L2 [%0];" ::"l"(pbase + o));
            if (warp == 0) {
              bool ok_d = true;
              for (int u = lane; u < W * NC * kSmallWarps; u += 32) {
                const int w = u / (NC * kSmallWarps);
                const int cc = (u / kSmallWarps) % NC;
                const int dw = u & 7;
                const int nd = int(sm.need[w * EL + el][cc]);
                if (nd > dw) {
                  const uint32_t need_dw = uint32_t((nd - 1 - dw) / kSmallWarps + 1);
                  if (!wait_prog_u64(lsa_disp_prog + (w * kMaxCommLsa + cc) * kSmallWarps + dw,
                                     uint32_t(epoch), need_dw))
                    ok_d = false;
                }
              }
              ok_d = __all_sync(0xffffffffu, ok_d);
              __syncwarp();
              if (lane == 0) {
                if (ok_d) {
                  if (NC > 1) st_rel_gpu_i32(&a.ctrl->el_ready[el], epoch);
                  s_ok = 1;
                  if (el == 0 && bid == NC && a.record_ts) a.ctrl->ts[3] = gtime();
                } else {
                  s_ok = 0;
                  atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                  atomicAdd(&a.ctrl->err_count, 1);
                }
              }
            }
            __syncthreads();
            if (!s_ok) break;
          }
          if (tid == 0) s_rdy[el >> 5] |= (1u << (el & 31));
        }
      } else {
        if (tid == 0) {
          const int need_l1 = (sm.grp_prefix[el + 1] - sm.grp_prefix[el]) * nblk1;
          if (!wait_ge_i32(&a.ctrl->l1_done[el], need_l1, false)) {
            s_ok = 0;
            atomicCAS(&a.ctrl->err_code, 0, kErrL1Wait);
            atomicAdd(&a.ctrl->err_count, 1);
          } else {
            s_ok = 1;
          }
        }
        __syncthreads();
        if (!s_ok) break;
      }

      for (int ch = c0; ch < c1; ++ch) {
        const int r0 = ch * cs;
        const int nrow = min(cs, ne - r0);
        if (ch + 1 < c1) {
          chunk_small128<kAct, kMaxNH, true>(l1_c, a, sm, stab2_in, disp_in, s_tile, el, r0, nrow,
                                             rbase, rb, nb0, warp, lane);
        } else if (nrow <= 8) {
          chunk_small128<kAct, 1, false>(l1_c, a, sm, stab2_in, disp_in, s_tile, el, r0, nrow,
                                         rbase, rb, nb0, warp, lane);
        } else if (nrow <= 16 || kMaxNH <= 2) {
          chunk_small128<kAct, 2, false>(l1_c, a, sm, stab2_in, disp_in, s_tile, el, r0, nrow,
                                         rbase, rb, nb0, warp, lane);
        } else if (nrow <= 24) {
          if constexpr (kMaxNH >= 3)
            chunk_small128<kAct, 3, false>(l1_c, a, sm, stab2_in, disp_in, s_tile, el, r0, nrow,
                                           rbase, rb, nb0, warp, lane);
        } else {
          if constexpr (kMaxNH >= 4)
            chunk_small128<kAct, 4, false>(l1_c, a, sm, stab2_in, disp_in, s_tile, el, r0, nrow,
                                           rbase, rb, nb0, warp, lane);
        }
      }

      if (tid == 0) {
        if (l1_c) {
          fence_acq_rel_gpu();
          atomicAdd(&a.ctrl->l1_done[el], 1);
        } else {
          ++local_fc2_done;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      const int n_fc2_total = total_g * nblk2;
      bool is_last = false;
      if (n_fc2_total == 0) {
        is_last = (bid == NC);
      } else if (local_fc2_done > 0) {
        fence_acq_rel_sys();
        is_last = (atom_add_acq_rel_gpu(&a.ctrl->l2_done, local_fc2_done) + local_fc2_done ==
                   n_fc2_total);
      }
      if (is_last) {
        fence_acq_rel_sys();
        for (int w = 0; w < W; ++w) {
          if (w == a.rank) continue;
          int* pf = reinterpret_cast<int*>(a.peer_lsa[w] + a.off.lsa_ret_flag);
          st_rel_sys_i32(pf + a.rank, epoch);
        }
        st_rel_gpu_i32(lsa_ret_flag + a.rank, epoch);
        if (a.record_ts) a.ctrl->ts[5] = gtime();
      }
    }
  }

  // ---------------- Phase 5: Direct BF16 Combine (SMEM-cached routing & weights) ----------------
  __syncthreads();
  if (tid == 0) {
    bool ok = true;
    for (int w = 0; w < W && ok; ++w) {
      if (!wait_ge_i32(lsa_ret_flag + w, epoch, w != a.rank)) ok = false;
    }
    if (!ok) {
      atomicCAS(&a.ctrl->err_code, 0, kErrRetWait);
      atomicAdd(&a.ctrl->err_count, 1);
    }
    s_ok = ok ? 1 : 0;
  }
  __syncthreads();

  if (s_ok && T > 0) {
    const __nv_bfloat16* const comb =
        reinterpret_cast<const __nv_bfloat16*>(a.sym_local + a.off.small_comb);
    const int nvt = H / 8;
    const int NV = T * nvt;
    const int vpc = (NV + ncta - 1) / ncta;
    const int v0 = bid * vpc;
    const int v1 = min(NV, v0 + vpc);
    if (v0 < v1) {
      const int tt0 = v0 / nvt;
      const int tt1 = (v1 - 1) / nvt + 1;
      constexpr int kCombMaxTok = 64;
      for (int tbase = tt0; tbase < tt1; tbase += kCombMaxTok) {
        const int ntk = min(kCombMaxTok, tt1 - tbase);
        const int stride = (ntk * TOPK + 3) & ~3;
        int* const s_e = reinterpret_cast<int*>(s_tile);
        float* const s_wk = s_tile + stride;
        for (int j = tid; j < ntk * TOPK; j += kSmallThreads) {
          const int t = tbase + j / TOPK;
          const int k = j % TOPK;
          const int64_t* const ids = a.topk_ids + size_t(t) * TOPK;
          const int64_t id = ids[k];
          int e = map_eid(a, id, we64);
          if (e >= 0) {
            for (int jj = 0; jj < k; ++jj)
              if (map_eid(a, ids[jj], we64) == e) {
                e = -1;
                break;
              }
          }
          s_e[j] = e;
          s_wk[j] = (e >= 0) ? (a.topk_w[size_t(t) * TOPK + k] * a.routed_scale) : 0.f;
        }
        __syncthreads();
        for (int lt = 0; lt < ntk; ++lt) {
          const int t = tbase + lt;
          const int h_lo = max(0, v0 - t * nvt);
          const int h_hi = min(nvt, v1 - t * nvt);
          if (h_lo >= h_hi) continue;
          for (int hv = h_lo + tid; hv < h_hi; hv += kSmallThreads) {
            const int h8 = hv << 3;
            float s[8] = {};
            for (int k = 0; k < TOPK; ++k) {
              if (s_e[lt * TOPK + k] < 0) continue;
              const float wk = s_wk[lt * TOPK + k];
              const uint4 u =
                  __ldcg(reinterpret_cast<const uint4*>(comb + (size_t(t) * TOPK + k) * H + h8));
              const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const float2 f = __bfloat1622float2(b2[r]);
                s[2 * r] += wk * f.x;
                s[2 * r + 1] += wk * f.y;
              }
            }
            uint32_t pk[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * r], s[2 * r + 1]);
              pk[r] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            *reinterpret_cast<uint4*>(a.out + size_t(t) * H + h8) =
                make_uint4(pk[0], pk[1], pk[2], pk[3]);
          }
        }
        __syncthreads();
      }
    }
  }
  __syncthreads();

  // ---------------- Phase 6: Reset (zero cross-GPU exit barrier for pure LSA) ----------------
  if (tid == 0) {
    fence_acq_rel_gpu();
    s_ok = (atomicAdd(&a.ctrl->exit_bar, 1) == ncta - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_ok) {
    for (int i = tid; i < EL; i += kSmallThreads) a.ctrl->l1_done[i] = 0;
    if (tid == 0) {
      a.ctrl->queue = 0;
      a.ctrl->l2_done = 0;
      a.ctrl->exit_bar = 0;
      if (a.record_ts) {
        const uint64_t t_end = gtime();
        a.ctrl->ts[7] = t_end;
        a.ctrl->ts[8] = t_end;
      }
      a.ctrl->epoch = epoch;
      fence_acq_rel_gpu();
    }
  }
}

}  // namespace fused_ep
