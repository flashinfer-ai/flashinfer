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
// fused_ep_mid64.cuh: TileMode::kMid64 (M=64, kR=48, 3 CTA/SM = 330/468 CTAs, 160 threads/CTA)
//   Pure-LSA mid-B & skewed-routing high-MLP path for both:
//     - W4A4 (kMXFP4): K=256 SW128 2D-TMA (8 KB/stage) + SW128 cp.async X (6 KB/stage), 2 stages
//     - W4A8 (kFP8):   K=256 UINT8 SW128 TMA (8 KB/stage) decoupled from K=128 SW128 cp.async FP8 X
//     (6 KB/stage), 2 stages
//   Shared properties (both fit in 32,256 B <= 33,024 B -> 3 CTAs/SM on SM120!):
//     - Reuses the EXACT SAME ncclWindow_t symmetric buffer, FusedEpArgs, GinMap, GinCtrl (0
//     cudaIpc!)
//     - Full 3-way owner-side BF16 local_fold pre-reduction + s_ret 64B direct PCIe BAR1
//     bulk_s2g_1d
//       + coalesced uint4 scale flush + progressive combine + zero cross-GPU exit barrier.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fused_ep {

constexpr int kMidMathWarps = 4;  // M=64 (4 warps x 16 weight rows)
constexpr int kMidProdWarp = 4;
constexpr int kMidTotalWarps = 5;
constexpr int kMidThreads = kMidTotalWarps * 32;  // 160 threads/CTA, 3 CTA/SM
static_assert(kMidTotalWarps <= 8, "lsa_disp_prog fixed stride 8 requires kMidTotalWarps <= 8");

template <ActDtype kAct, bool kHwUnpack = false>
struct FusedEpMid64Geo {
  static constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  static constexpr bool kHwUnpackFp8 = kIsFp8 && kHwUnpack;
  static constexpr int kM = 64;
  static constexpr int kTileNH = 6;
  static constexpr int kR = 48;  // 48 rows for BOTH FP4 and FP8!
  static constexpr int kStages = 2;
  static constexpr int kWRowBytes =
      (!kIsFp8 || kHwUnpackFp8) ? 128 : 64;  // SW128 (FP4 / HW FP8) vs SW64 (SW FP8)
  static constexpr int kWTxBytes =
      kIsFp8 ? (kM * 64) : (kM * 128);             // 4 KB (FP8 K=128) or 8 KB (FP4 K=256)
  static constexpr int kXRowBytes = 128;           // SW128: K=256 FP4 (128B) or K=128 FP8 (128B)
  static constexpr int kWBytes = kM * kWRowBytes;  // 8192 B (FP4 / HW FP8) or 4096 B (SW FP8)
  static constexpr int kXBytes = kR * kXRowBytes;  // 6144 B
  static constexpr int kWRingBytes =
      kStages * kWBytes;  // 16384 B (FP4 / HW FP8) or 8192 B (SW FP8)
  static constexpr int kStageBytes =
      kWBytes + kXBytes;  // 14336 B (FP4 / HW FP8) or 10240 B (SW FP8) (1024B-aligned!)
  static constexpr int kRingsBytes =
      kStages * kStageBytes;                   // 28672 B (FP4 / HW FP8) or 20480 B (SW FP8)
  static constexpr int kSfaOff = kRingsBytes;  // 28672 B (FP4 / HW FP8) or 20480 B (SW FP8)
  static constexpr int kSfaBytes =
      kIsFp8 ? (kStages * 512) : 0;  // 1024 B (FP8 2x512B cp.async SMEM sfa!)

  static constexpr int kI8F32Bytes = kR * 64 * 4;  // 12288 B
  static constexpr int kPreMetaOff = kI8F32Bytes;  // + 6 * 48 * 4 = 13440 B
  static constexpr int kWorkBytes = ((kRingsBytes + kSfaBytes) + 255) &
                                    ~255;  // 29696 B (HW FP8) / 21504 B (SW FP8) / 28672 B (FP4)

  static constexpr int kBarOff = kWorkBytes;     // 32 B (unified wfull[2] + wempty[2])
  static constexpr int kScalOff = kBarOff + 32;  // 112 B (28 ints)
  static constexpr int kMetaOff =
      kScalOff + 112;  // compact uint16_t[48] = 96 B (total 240 B <= 256 B!)
  static constexpr int kTailAligned = ((32 + 112 + kR * 2) + 255) & ~255;  // 256 B

  static constexpr int kRetOff =
      kWorkBytes + kTailAligned;      // 29952 B (HW FP8) / 21760 B (SW FP8) / 28928 B (FP4)
  static constexpr int kRetCap = kR;  // 48
  static constexpr int kRetBytes = kRetCap * kM;  // 3072 B
  static constexpr int kSmemBytes =
      kRetOff +
      kRetBytes;  // 33024 B (HW FP8) / 24832 B (SW FP8) / 32000 B (FP4) <= 33024 B (3 CTA/SM!)
  static_assert(kSmemBytes <= 33024, "FusedEpMid64Geo SMEM exceeds SM120 3-CTA/SM budget");
};

__device__ __forceinline__ uint16_t ld_shared_u16_m64(uint32_t addr) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void st_shared_u16_m64(uint32_t addr, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;" ::"r"(addr), "h"(v) : "memory");
}
__device__ __forceinline__ void ld_fp4_quad_raw_s128_m64(uint32_t (&raw)[4], uint32_t addr) {
  asm volatile(
      "{\n"
      " .reg .b16 h0, h1, h2, h3;\n"
      " ld.shared.u16 h0, [%4+0];\n"
      " ld.shared.u16 h1, [%4+1024];\n"
      " ld.shared.u16 h2, [%4+8];\n"
      " ld.shared.u16 h3, [%4+1032];\n"
      " cvt.u32.u16 %0, h0;\n"
      " cvt.u32.u16 %1, h1;\n"
      " cvt.u32.u16 %2, h2;\n"
      " cvt.u32.u16 %3, h3;\n"
      "}\n"
      : "=r"(raw[0]), "=r"(raw[1]), "=r"(raw[2]), "=r"(raw[3])
      : "r"(addr)
      : "memory");
}
__device__ __forceinline__ uint32_t unpack_fp4_word_m64(uint32_t packed) {
  const uint32_t lo = packed << 2;
  const uint32_t hi = packed >> 2;
  return __byte_perm(lo, hi, 0x5140u) & 0x3c3c3c3cu;
}
__device__ __forceinline__ void unpack_fp4_quad_m64(uint32_t (&af)[4], const uint32_t (&raw)[4]) {
  af[0] = unpack_fp4_word_m64(raw[0]);
  af[1] = unpack_fp4_word_m64(raw[1]);
  af[2] = unpack_fp4_word_m64(raw[2]);
  af[3] = unpack_fp4_word_m64(raw[3]);
}

template <ActDtype kAct, bool kFold = true, bool kHwUnpack = false>
__global__ void __launch_bounds__(kMidThreads, 3)
    fused_ep_mid64_kernel(const __grid_constant__ FusedEpArgs a) {
  using G = FusedEpMid64Geo<kAct, kHwUnpack>;
  constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  constexpr int kDispWarps = kMidTotalWarps;  // 5 warps/CTA in Phase 2 dispatch
  extern __shared__ __align__(1024) uint8_t dyn[];
  const uint32_t sbase = smem_u32(dyn);
  const uint32_t wfull = sbase + G::kBarOff;
  const uint32_t wempty = wfull + 16;
  int* const s_scal = reinterpret_cast<int*>(dyn + G::kScalOff);
  int& s_item = s_scal[0];
  int& s_ok = s_scal[1];
  int& s_el = s_scal[2];
  int& s_rb = s_scal[3];
  int& s_l1 = s_scal[4];
  int& s_c0 = s_scal[5];
  int& s_c1 = s_scal[6];
  int& s_cs = s_scal[7];
  int& s_ne = s_scal[8];
  int& s_rbase = s_scal[9];
  int& s_yrow = s_scal[10];
  int& s_n_last = s_scal[11];
  int& s_n_send = s_scal[12];
  int& s_ch = s_scal[13];
  int& s_rem_rdy = s_scal[14];
  int& s_rem_ok = s_scal[15];
  int& s_need_rdy = s_scal[16];
  int& s_total_g = s_scal[17];
  int& s_n_sc_flush = s_scal[18];
  int& s_cur_step = s_scal[19];
  unsigned* const s_rdy = reinterpret_cast<unsigned*>(s_scal + 20);
  int& s_cur_item_off = s_scal[24];
  int& s_local_fc2 = s_scal[25];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = int(blockIdx.x);
  const int ncta = int(gridDim.x);
  const int W = a.W, EL = a.EL, H = a.H, I = a.I, T = a.T, TOPK = a.TOPK, TCAP = a.TCAP;
  const int NC = a.n_comm_lsa;
  const int MS_LSA = meta_ints_lsa(EL);
  const int act_stride = kIsFp8 ? H : (H >> 1);
  const int inter_stride = kIsFp8 ? I : (I >> 1);
  const int RX = int(kIsFp8 ? disp_row_bytes_fp8(H) : disp_row_bytes_fp4(H));
  const int SC_BYTES = int(ret_scale_bytes(H));
  const int64_t we64 = int64_t(W) * EL;
  const int my_proto = proto_sig_v10(kFold ? 3 : 4, NC, int(kAct), H >> 8, TOPK, EL);

  int* const meta_in = reinterpret_cast<int*>(a.sym_local + a.off.meta_in);
  uint2* const stab2_in = reinterpret_cast<uint2*>(a.sym_local + a.off.stab2_in);
  uint8_t* const disp_in = a.sym_local + a.off.disp_in;
  uint8_t* const ret_in = a.sym_local + a.off.ret_in;
  int* const lsa_meta_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_meta_flag);
  uint64_t* const lsa_disp_prog = reinterpret_cast<uint64_t*>(a.sym_local + a.off.lsa_disp_prog);
  int* const lsa_ret_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_ret_flag);

  if (tid == 0) {
    prefetch_tmap(&a.w1_tmap);
    prefetch_tmap(&a.w2_tmap);
#pragma unroll
    for (int st = 0; st < G::kStages; ++st) {
      mbar_init(wfull + st * 8, 1 + 32);
      mbar_init(wempty + st * 8, kMidMathWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    s_scal[0] = a.ctrl->epoch + 1;
    if (bid == 0 && a.record_ts) a.ctrl->ts[0] = gtime();
  }
  if (tid < kMaxEl / 32) s_rdy[tid] = 0u;
  __syncthreads();
  const int epoch = s_scal[0];
  const int rhalf = (epoch & 1) * W * MS_LSA;

  // ---------------- Phase 1: Zero-grid.sync routing exchange (W tail CTAs) ----------------
  {
    const int d = ncta - 1 - bid;
    if (d >= 0 && d < W) {
      int* const dst =
          reinterpret_cast<int*>(a.peer_lsa[d] + a.off.meta_in) + rhalf + a.rank * MS_LSA;
      int* const red = reinterpret_cast<int*>(dyn);
      const int NR = EL * (1 + NC);
      const int NR_copy = kFold ? NR : (NR + 1);
      const int red_bytes = (NR_copy * 4 + 255) & ~255;
      int16_t* const s_ids = reinterpret_cast<int16_t*>(dyn + red_bytes);
      constexpr int kTileT = 256;
      for (int u = tid; u < NR_copy; u += kMidThreads) red[u] = 0;
      __syncthreads();
      int my_ob = 0;
      for (int tbase = 0; tbase < T; tbase += kTileT) {
        const int ntk = min(kTileT, T - tbase);
        const int ntot = ntk * TOPK;
        const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
        for (int u = tid; u < ntot; u += kMidThreads) {
          const int64_t id = g_ids[u];
          s_ids[u] = static_cast<int16_t>(map_eid(a, id, we64));
        }
        __syncthreads();
        for (int lt = tid; lt < ntk; lt += kMidThreads) {
          const int t = tbase + lt;
          const int16_t* const tid_p = s_ids + lt * TOPK;
          int er[kMaxTopk];
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            int e = (k < TOPK) ? int(tid_p[k]) : -1;
            if (e >= 0) {
#pragma unroll
              for (int j = 0; j < k; ++j)
                if (er[j] == e) e = -1;
            }
            er[k] = e;
          }
          int f0 = EL, f1 = EL, f2 = EL, f3 = EL, f4 = EL, f5 = EL, f6 = EL, f7 = EL;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            const int e = er[k];
            if (e < 0) continue;
            const int own = e / EL, loc = e - own * EL;
            if (own == d) atomic_add_smem_agg(red, loc);
            if constexpr (!kFold) {
              if (own < d) ++my_ob;
            }
            if (own == 0)
              f0 = min(f0, loc);
            else if (own == 1)
              f1 = min(f1, loc);
            else if (own == 2)
              f2 = min(f2, loc);
            else if (own == 3)
              f3 = min(f3, loc);
            else if (own == 4)
              f4 = min(f4, loc);
            else if (own == 5)
              f5 = min(f5, loc);
            else if (own == 6)
              f6 = min(f6, loc);
            else if (own == 7)
              f7 = min(f7, loc);
          }
          const int t_mod = t % NC;
          auto add_diff = [&](int d2, int fv) {
            if (d2 < W && fv < EL) {
              const int el0 = fv + (d2 > d ? 1 : 0);
              if (el0 < EL) atomic_add_smem_agg(red, EL + el0 * NC + t_mod);
            }
          };
          add_diff(0, f0);
          add_diff(1, f1);
          add_diff(2, f2);
          add_diff(3, f3);
          add_diff(4, f4);
          add_diff(5, f5);
          add_diff(6, f6);
          add_diff(7, f7);
        }
        __syncthreads();
      }
      if constexpr (!kFold) {
        if (my_ob > 0) atomicAdd(&red[NR], my_ob);
        __syncthreads();
      }
      if (tid == 0) *reinterpret_cast<int4*>(dst) = make_int4(T, my_proto, 0x56390010, NC);
      int* const rdst = dst + 4;
      for (int v = tid; v < (NR_copy + 3) / 4; v += kMidThreads) {
        int q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = (4 * v + j < NR_copy) ? red[4 * v + j] : 0;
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

  // ---------------- t=0 L2 prefetch of locally routed experts' FC1 weights (rows <= 16)
  // ----------------
  if (bid > NC && bid < ncta - W && a.pf0_bytes > 0) {
    unsigned* known = s_rdy;
    __syncthreads();
    for (int u = tid; u < T * TOPK; u += kMidThreads) {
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
      const uint32_t max_lines = uint32_t(l1_stride >> 7);
      const uint32_t budget_lines = uint32_t(a.pf0_bytes >> 7);
      const uint32_t lpe = min(max_lines, budget_lines / nk);
      const uint32_t lines = lpe * nk;
      const int nb = ncta - W - NC - 1;
      const int b = bid - NC - 1;
      if (nb > 0 && b >= 0 && lpe > 0) {
        for (uint32_t l = uint32_t(b) * kMidThreads + tid; l < lines;
             l += uint32_t(nb) * kMidThreads) {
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
          const char* p = reinterpret_cast<const char*>(a.w1_ptr + size_t(el) * l1_stride) +
                          size_t(line_in_el) * 128;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
          if (nk >= 16) asm volatile("nanosleep.u32 512;");
        }
      }
    }
    __syncthreads();
    if (tid < kMaxEl / 32) s_rdy[tid] = 0u;
    __syncthreads();
  }

  // ---------------- Phase 2: NC Comm CTAs 1-pass expert-sorted ulist dispatch ----------------
  const int n4_act = kIsFp8 ? (H / 16) : (H / 32);
  const int n2_sf = H / 256;
  if (bid < NC) {
    int* const hist = reinterpret_cast<int*>(dyn);
    int* const sbase_s = hist + kMaxWE;
    int* const ecnt = sbase_s + kMaxWE;
    const int c = bid;
    const int WE = W * EL;
    int* const ulist = a.ulist + size_t(c) * TCAP * (W + TOPK);
    int* const uslot = ulist + size_t(TCAP) * W;

    if (a.x_bf16 != nullptr && T > c) {
      const int nblk = H >> 5;
      const int my_nt = (T - 1 - c) / NC + 1;
      const int total_q = my_nt * nblk;
      uint8_t* const my_inbox = disp_in + size_t(a.rank) * TCAP * RX;
      for (int idx = tid; idx < total_q; idx += kMidThreads) {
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

    for (int u = tid; u < WE; u += kMidThreads) {
      hist[u] = sbase_s[u] = 0;
      if constexpr (!kFold) ecnt[u] = 0;
    }
    __syncthreads();
    int16_t* const s_ids = reinterpret_cast<int16_t*>(dyn + (kFold ? 4096 : 6144));
    constexpr int kTileT = 256;
    for (int pass = 0; pass < 2; ++pass) {
      for (int tbase = 0; tbase < T; tbase += kTileT) {
        const int ntk = min(kTileT, T - tbase);
        const int ntot = ntk * TOPK;
        const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
        for (int u = tid; u < ntot; u += kMidThreads) {
          const int64_t id = g_ids[u];
          s_ids[u] = static_cast<int16_t>(map_eid(a, id, we64));
        }
        __syncthreads();
        const int off_c = (c - (tbase % NC) + NC) % NC;
        const int lt_start = (pass == 1) ? (off_c + tid * NC) : tid;
        const int lt_step = (pass == 1) ? (kMidThreads * NC) : kMidThreads;
        for (int lt = lt_start; lt < ntk; lt += lt_step) {
          const int t = tbase + lt;
          const int rem = (pass == 1) ? c : (t % NC);
          if constexpr (kFold) {
            if (pass == 0 && rem > c) continue;
          }
          const bool mine = (rem == c);
          const int16_t* const tid_p = s_ids + lt * TOPK;
          int er[kMaxTopk];
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            int e = (k < TOPK) ? int(tid_p[k]) : -1;
            if (e >= 0) {
#pragma unroll
              for (int j = 0; j < k; ++j)
                if (er[j] == e) e = -1;
            }
            er[k] = e;
          }
          int f0 = EL, f1 = EL, f2 = EL, f3 = EL, f4 = EL, f5 = EL, f6 = EL, f7 = EL;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            const int e = er[k];
            if (e < 0) continue;
            if (pass == 0) {
              if (rem < c) atomic_add_smem_agg(sbase_s, e);
              if constexpr (!kFold) atomic_add_smem_agg(ecnt, e);
            }
            if (!mine) continue;
            if (pass == 1) {
              const int slot = atomic_inc_smem_agg(sbase_s, e);
              uslot[size_t(t) * TOPK + k] = slot;
              if constexpr (!kFold) a.pos_table[size_t(t) * TOPK + k] = ecnt[e] + slot;
            }
            const int own = e / EL, loc = e - own * EL;
            if (own == 0)
              f0 = min(f0, loc);
            else if (own == 1)
              f1 = min(f1, loc);
            else if (own == 2)
              f2 = min(f2, loc);
            else if (own == 3)
              f3 = min(f3, loc);
            else if (own == 4)
              f4 = min(f4, loc);
            else if (own == 5)
              f5 = min(f5, loc);
            else if (own == 6)
              f6 = min(f6, loc);
            else if (own == 7)
              f7 = min(f7, loc);
          }
          if (!mine) continue;
          auto emit_u = [&](int d, int fv) {
            if (d < W && fv < EL) {
              const int key = fv * W + d;
              if (pass == 0)
                atomic_add_smem_agg(hist, key);
              else
                ulist[atomic_inc_smem_agg(hist, key)] = (t << 3) | d;
            }
          };
          emit_u(0, f0);
          emit_u(1, f1);
          emit_u(2, f2);
          emit_u(3, f3);
          emit_u(4, f4);
          emit_u(5, f5);
          emit_u(6, f6);
          emit_u(7, f7);
        }
        __syncthreads();
      }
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
        } else if (!kFold && warp == 1) {
          int run = 0;
          for (int base = 0; base < WE; base += 32) {
            const int i = base + lane;
            const int v = (i < WE) ? ecnt[i] : 0;
            int incl = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int y = __shfl_up_sync(0xffffffffu, incl, o);
              if (lane >= o) incl += y;
            }
            if (i < WE) ecnt[i] = run + incl - v;
            run += __shfl_sync(0xffffffffu, incl, 31);
          }
        }
        __syncthreads();
      }
    }
    fence_acq_rel_gpu();
    const int nunits = hist[WE - 1];
    __syncthreads();

    int done = 0;
    for (int q = warp; q < nunits; q += kDispWarps) {
      const int u = ulist[q], t = u >> 3, d = u & 7;
      const int64_t id_l = (lane < TOPK) ? a.topk_ids[size_t(t) * TOPK + lane] : -1;
      int e = map_eid(a, id_l, we64);
      const unsigned dup_m = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && (__ffs(dup_m) - 1) != lane) e = -1;
      const bool hit_d = (e >= 0 && e / EL == d);
      const unsigned hit_mask = __ballot_sync(0xffffffffu, hit_d);
      const int hit_cnt = __popc(hit_mask);
      if (hit_d) {
        const uint32_t meta =
            (uint32_t(t) << 19) | (uint32_t(t) << 6) | uint32_t(kFold ? hit_cnt : lane);
        const uint32_t wk_bits = __float_as_uint(a.topk_w[size_t(t) * TOPK + lane]);
        uint2* st_dst = reinterpret_cast<uint2*>(a.peer_lsa[d] + a.off.stab2_in);
        st_dst[(size_t(e % EL) * W + a.rank) * TCAP + uslot[size_t(t) * TOPK + lane]] =
            make_uint2(meta, wk_bits);
      }
      if (d != a.rank) {
        const uint8_t* const my_row =
            (a.x_bf16 != nullptr) ? (disp_in + (size_t(a.rank) * TCAP + t) * RX) : nullptr;
        const uint4* const src4 =
            reinterpret_cast<const uint4*>(my_row ? my_row : (a.x_act + size_t(t) * act_stride));
        const uint2* const sf_src = reinterpret_cast<const uint2*>(
            my_row ? (my_row + act_stride) : (a.x_sf + size_t(t) * (H >> 5)));
        uint8_t* const dst_row = a.peer_lsa[d] + a.off.disp_in + (size_t(a.rank) * TCAP + t) * RX;
        uint4* const dst4 = reinterpret_cast<uint4*>(dst_row);
#pragma unroll 1
        for (int b = 0; b < n4_act; b += 4 * 32) {
          uint4 v[4];
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
            if (b + jj * 32 + lane < n4_act)
              v[jj] = my_row ? __ldca(src4 + b + jj * 32 + lane) : __ldg(src4 + b + jj * 32 + lane);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
            if (b + jj * 32 + lane < n4_act) dst4[b + jj * 32 + lane] = v[jj];
        }
        if (lane < n2_sf)
          reinterpret_cast<uint2*>(dst_row + act_stride)[lane] =
              my_row ? __ldca(sf_src + lane) : __ldg(sf_src + lane);
      }
      ++done;
      const bool fire_prog =
          (q + kDispWarps >= nunits) || ((done <= 8) ? ((done & 1) == 0) : (((done - 8) & 3) == 0));
      if (fire_prog) {
        fence_acq_rel_sys();
        __syncwarp();
        if (lane < W) {
          uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[lane] + a.off.lsa_disp_prog);
          st_rel_sys_u64(pp + (a.rank * kMaxCommLsa + c) * 8 + warp,
                         prog_val64(uint32_t(epoch), uint32_t(done)));
        }
      }
    }
    __syncthreads();
    if (tid == 0 && c == 0 && a.record_ts) a.ctrl->ts[2] = gtime();
  }

  // ---------------- Phase 3: CTA NC builds L2-resident GinMap (warp-parallel!) ----------------
  GinMap* const gmap = a.gmap;
  if (bid == NC) {
    if (tid == 0) {
      bool ok = true;
      for (int w = 0; w < W && ok; ++w) {
        if (!wait_ge_i32(lsa_meta_flag + w, epoch, w != a.rank)) ok = false;
      }
      if (!ok) {
        atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
        atomicAdd(&a.ctrl->err_count, 1);
      } else {
        const int* const rb_chk = meta_in + rhalf;
        for (int w = 0; w < W; ++w) {
          if (__ldcg(rb_chk + w * MS_LSA + 2) != 0x56390010 ||
              __ldcg(rb_chk + w * MS_LSA + 1) != my_proto ||
              __ldcg(rb_chk + w * MS_LSA + 3) != NC) {
            ok = false;
            atomicCAS(&a.ctrl->err_code, 0, kErrProto);
            atomicAdd(&a.ctrl->err_count, 1);
          }
        }
      }
      s_ok = ok ? 1 : 0;
      if (!ok) {
        a.ctrl->gmap_err = epoch;
        fence_acq_rel_gpu();
        st_rel_gpu_i32(&a.ctrl->gmap_ready, epoch);
      }
    }
    __syncthreads();
    if (s_ok) {
      const int* const rb = meta_in + rhalf;
      int* const diff = reinterpret_cast<int*>(dyn);
      for (int u = tid; u < W * EL; u += kMidThreads) {
        const int w = u / EL, el = u - w * EL;
        gmap->cnt[w][el] = __ldcg(rb + w * MS_LSA + 4 + el);
        for (int cc = 0; cc < NC; ++cc) gmap->need[u][cc] = 0;
      }
      for (int u = tid; u < W * EL * NC; u += kMidThreads) {
        const int w = u / (EL * NC), r = u - w * (EL * NC);
        diff[u] = __ldcg(rb + w * MS_LSA + 4 + EL + r);
      }
      __syncthreads();
      for (int u = warp; u < W * NC; u += kMidTotalWarps) {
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
          if (el < EL) gmap->need[w * EL + el][cc] = gmap->cnt[w][el] ? (run + incl) : 0;
          run += __shfl_sync(0xffffffffu, incl, 31);
        }
      }
      if constexpr (!kFold) {
        for (int w = warp; w < W; w += kMidTotalWarps) {
          int run = __ldcg(rb + w * MS_LSA + 4 + EL * (1 + NC));
          for (int base = 0; base < EL; base += 32) {
            const int el = base + lane;
            const int v = (el < EL) ? gmap->cnt[w][el] : 0;
            int incl = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int y = __shfl_up_sync(0xffffffffu, incl, o);
              if (lane >= o) incl += y;
            }
            if (el < EL) gmap->pos_base[w][el] = run + incl - v;
            run += __shfl_sync(0xffffffffu, incl, 31);
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        int k = 0;
        for (int step = 1; step < W; ++step)
          gmap->w_ord[k++] = static_cast<unsigned char>((a.rank + step) % W);
        gmap->w_ord[k++] = static_cast<unsigned char>(a.rank);
      }
      __syncthreads();
      int* const s_ne = reinterpret_cast<int*>(dyn);
      for (int el = tid; el < EL; el += kMidThreads) {
        int sum = 0;
        for (int k = 0; k < W; ++k) {
          gmap->w_off[el][k] = sum;
          sum += gmap->cnt[int(gmap->w_ord[k])][el];
        }
        gmap->w_off[el][W] = sum;
        gmap->ne[el] = sum;
        s_ne[el] = sum;
      }
      __syncthreads();
      if (warp == 0) {
        int tot_ne = 0, max_ne = 0, act_el = 0, tot_nch = 0, max_nch = 0;
        for (int base = 0; base < EL; base += 32) {
          const int el = base + lane;
          const int ne = (el < EL) ? s_ne[el] : 0;
          const int nch_e = (ne > 0) ? ((ne + G::kR - 1) / G::kR) : 0;
          tot_ne += ne;
          act_el += (ne > 0) ? 1 : 0;
          tot_nch += nch_e;
          max_ne = max(max_ne, ne);
          max_nch = max(max_nch, nch_e);
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
          tot_ne += __shfl_xor_sync(0xffffffffu, tot_ne, o);
          act_el += __shfl_xor_sync(0xffffffffu, act_el, o);
          tot_nch += __shfl_xor_sync(0xffffffffu, tot_nch, o);
          max_ne = max(max_ne, __shfl_xor_sync(0xffffffffu, max_ne, o));
          max_nch = max(max_nch, __shfl_xor_sync(0xffffffffu, max_nch, o));
        }
        const int mean_ne = act_el > 0 ? (tot_ne / act_el) : 0;
        const int eff_el = (a.el_logical > 0 && a.el_logical < EL) ? a.el_logical : EL;
        const bool is_skewed = (act_el * 4 < eff_el * 3) || (max_nch * act_el > tot_nch * 2) ||
                               (max_ne > 3 * max(1, mean_ne));
        const int nblk1_m = (2 * I) / G::kM;
        const bool high_par = (!is_skewed) && (act_el * nblk1_m >= ncta);
        if (lane == 0) {
          int out_p = 0;
          for (int e = 0; e < EL; ++e) {
            if (s_ne[e] > 0) {
              gmap->ord[out_p++] = static_cast<unsigned char>(e);
            } else {
              gmap->nch[e] = 0;
              gmap->cs[e] = 8;
              gmap->cpi_p[e] = 1;
            }
          }
        }
        __syncwarp();
        int gsum = 0, rsum = 0, max_ng = 0;
        int wave1_lag = act_el;
        for (int base = 0; base < act_el; base += 32) {
          const int pos = base + lane;
          int ng = 0, nr = 0;
          if (pos < act_el) {
            const int el = int(gmap->ord[pos]);
            const int ne = s_ne[el];
            const int nch = (ne + G::kR - 1) / G::kR;
            const int cs = (nch > 1) ? G::kR : ((ne + 7) & ~7);
            int cpi_p = 1;
            if (nch > 1) {
              if (!is_skewed && nch <= 4) {
                cpi_p = nch;  // 1 group/expert -> 1x weight load from GDDR7!
              } else if (a.skew_cpi > 0 && ne > a.skew_cpi) {
                if (high_par && nch <= 10) {
                  cpi_p = nch;
                } else {
                  const int max_cpi = min(nch, (nch <= 4) ? 2 : 4);
                  const int ng_t = (nch + max_cpi - 1) / max_cpi;
                  cpi_p = (nch + ng_t - 1) / ng_t;
                }
              }
            }
            ng = (nch + cpi_p - 1) / cpi_p;
            nr = (ne + 7) & ~7;
            gmap->nch[el] = short(nch);
            gmap->cs[el] = static_cast<unsigned char>(cs);
            gmap->cpi_p[el] = static_cast<unsigned char>(cpi_p);
          }
          max_ng = max(max_ng, ng);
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
          const int gp_end = gsum + ig;
          if (pos < act_el) {
            gmap->grp_prefix[pos + 1] = gp_end;
            gmap->row_prefix[pos + 1] = rsum + ir;
          }
          const unsigned hit =
              __ballot_sync(0xffffffffu, (pos < act_el) && (gp_end * nblk1_m >= ncta));
          if (wave1_lag == act_el && hit != 0u) wave1_lag = base + __ffs(hit);
          gsum += __shfl_sync(0xffffffffu, ig, 31);
          rsum += __shfl_sync(0xffffffffu, ir, 31);
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1)
          max_ng = max(max_ng, __shfl_xor_sync(0xffffffffu, max_ng, o));
        __syncwarp();
        if (lane == 0) {
          gmap->grp_prefix[0] = 0;
          gmap->row_prefix[0] = 0;
          gmap->act_el = act_el;
          gmap->uniform_1g = (!is_skewed && max_ng == 1 && act_el > 0) ? 1 : 0;
          gmap->is_skewed = is_skewed ? 1 : 0;
          const int wave_g = max(1, (ncta + nblk1_m - 1) / nblk1_m);
          int eff_lag;
          if (a.lag > 0) {
            eff_lag = a.lag;
          } else {
            eff_lag = max(8, min(16, wave_g));
          }
          gmap->eff_lag = eff_lag;
          if (a.record_ts) a.ctrl->ts[9] = gtime();
          fence_acq_rel_gpu();
          st_rel_gpu_i32(&a.ctrl->gmap_ready, epoch);
        }
      }
    }
    __syncthreads();
  } else {
    if (tid == 0) {
      s_ok = wait_ge_i32(&a.ctrl->gmap_ready, epoch, false) ? 1 : 0;
      if (s_ok && a.ctrl->gmap_err == epoch) s_ok = 0;
    }
    __syncthreads();
  }

  // ---------------- Phase 4: Persistent M=64 (3 CTA/SM) SW128 TMA Queue ----------------
  if (s_ok) {
    const int nblk1 = (2 * I) / G::kM;
    const int nblk2 = H / G::kM;
    const int isw = inter_s_words(I);
    if (tid == 0) {
      const int act_el_q = gmap->act_el;
      s_total_g = (act_el_q > 0) ? gmap->grp_prefix[act_el_q] : 0;
      s_cur_step = 0;  // repurposed as s_gid (current global group id)
      s_cur_item_off = 0;
      s_local_fc2 = 0;
    }
    __syncthreads();
    const int total_items = s_total_g * (nblk1 + nblk2);

    const int g_l = lane >> 2;
    const int c_l = lane & 3;
    const int mi_l = lane >> 3;
    const int a_row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int mrow = warp * 16 + g_l;
    const int b_row = (lane & 7) + 8 * (mi_l >> 1);
    const uint32_t w_off0 =
        (!kIsFp8 || G::kHwUnpackFp8)
            ? (uint32_t(a_row * 128) + uint32_t(((lane >> 4) << 4) ^ ((a_row & 7) << 4)))
            : (uint32_t(mrow * 64) + (uint32_t((mrow >> 1) & 3) << 4) + uint32_t(c_l * 2));
    const uint32_t x_off0 = uint32_t(b_row * 128) + uint32_t(((mi_l & 1) ^ (lane & 7)) << 4);
    constexpr uint32_t kXPairStride = 16u * 128u;  // 2048 B

    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    uint32_t pstate = 0u;  // FP4: bit0=ws, bit2=wph, bit3=wwrap | FP8:
                           // bit0=ws,bit1=wph,bit2=ww,bit3=xs,bit4=xph,bit5=xw
    int ret_fl = 0;
    int my_gid = 0;

    while (true) {
      if (tid == 0) s_item = atomicAdd(&a.ctrl->queue, 1);
      __syncthreads();
      const int item = s_item;
      if (item >= total_items) break;

      if (tid == 0) {
        const int total_g = s_total_g;
        const int lag = (total_g > 0) ? max(1, min(gmap->eff_lag, total_g)) : 1;
        int cur_step = s_cur_step;
        int cur_item_off = s_cur_item_off;
        bool is_l1 = true;
        int g = 0, rb = 0;
        while (cur_step < total_g + lag) {
          const int n1 = (cur_step < total_g) ? nblk1 : 0;
          const int p2 = cur_step - lag;
          const int n2 = (p2 >= 0 && p2 < total_g) ? nblk2 : 0;
          const int step_tot = n1 + n2;
          if (item < cur_item_off + step_tot) {
            const int rem = item - cur_item_off;
            is_l1 = (rem < n1);
            g = is_l1 ? cur_step : p2;
            rb = is_l1 ? rem : (rem - n1);
            break;
          }
          cur_item_off += step_tot;
          ++cur_step;
        }
        s_cur_step = cur_step;
        s_cur_item_off = cur_item_off;
        my_gid = g;
        const bool u1g = (gmap->uniform_1g != 0);
        int el, pos, c0, c1;
        if (u1g) {
          pos = g;
          el = int(gmap->ord[g]);
          c0 = 0;
          c1 = int(gmap->nch[el]);
        } else {
          int lo = 0, hi = gmap->act_el - 1;
          while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (gmap->grp_prefix[mid] <= g)
              lo = mid;
            else
              hi = mid - 1;
          }
          pos = lo;
          el = int(gmap->ord[pos]);
          const int gi = g - gmap->grp_prefix[pos];
          const int cpi_p = int(gmap->cpi_p[el]);
          c0 = gi * cpi_p;
          c1 = min(int(gmap->nch[el]), c0 + cpi_p);
        }
        s_l1 = is_l1 ? 1 : 0;
        s_el = el;
        s_rb = rb;
        s_c0 = c0;
        s_c1 = c1;
        s_cs = int(gmap->cs[el]);
        s_ne = gmap->ne[el];
        s_rbase = gmap->row_prefix[pos];
        s_yrow = (is_l1 ? (el * (2 * I)) : (el * H)) + rb * G::kM;
        s_ok = 1;
        s_need_rdy = 0;
        if (s_l1) {
          if (!((s_rdy[s_el >> 5] >> (s_el & 31)) & 1u)) {
            if (ld_acq_gpu_i32(&a.ctrl->el_ready[s_el]) == epoch) {
              s_rdy[s_el >> 5] |= (1u << (s_el & 31));
            } else {
              s_need_rdy = 1;
            }
          }
        } else {
          const int* l1p = u1g ? &a.ctrl->l1_done[el] : &a.grp_l1_done[g];
          if (!wait_ge_i32(l1p, nblk1, false)) {
            s_ok = 0;
            atomicCAS(&a.ctrl->err_code, 0, kErrL1Wait);
            atomicAdd(&a.ctrl->err_count, 1);
          }
        }
      }
      __syncthreads();
      if (s_need_rdy) {
        if (warp == 0) {
          const int el_w = s_el;
          bool ok_e = true;
          for (int u = lane; u < W * NC * kDispWarps; u += 32) {
            const int w = u / (NC * kDispWarps);
            const int cc = (u / kDispWarps) % NC;
            const int dw = u % kDispWarps;
            const int nd = gmap->need[w * EL + el_w][cc];
            if (nd > dw) {
              const uint32_t need_dw = uint32_t((nd - 1 - dw) / kDispWarps + 1);
              if (!wait_prog_u64(lsa_disp_prog + (w * kMaxCommLsa + cc) * 8 + dw, uint32_t(epoch),
                                 need_dw))
                ok_e = false;
            }
          }
          ok_e = __all_sync(0xffffffffu, ok_e);
          __syncwarp();
          if (lane == 0) {
            if (ok_e) {
              st_rel_gpu_i32(&a.ctrl->el_ready[el_w], epoch);
              s_rdy[el_w >> 5] |= (1u << (el_w & 31));
              if (el_w == 0 && bid == NC && a.record_ts) a.ctrl->ts[3] = gtime();
            } else {
              s_ok = 0;
              atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
              atomicAdd(&a.ctrl->err_count, 1);
            }
          }
        }
        __syncthreads();
      }
      if (!s_ok) break;

      const bool l1_c = (s_l1 != 0);
      const int el = s_el;
      const int rb = s_rb;
      const int cs = s_cs;
      const int ne = s_ne;
      const size_t rbase = size_t(s_rbase);
      const int K_dim = l1_c ? H : I;
      const int N_dim = l1_c ? (2 * I) : H;
      const int nst128 = K_dim >> 7;
      const int nst256 = K_dim >> 8;  // K/256 for BOTH FP4 & FP8!
      const CUtensorMap* const wmap = l1_c ? &a.w1_tmap : &a.w2_tmap;
      const uint32_t s_meta_u32 = sbase + G::kMetaOff;
      const int y_row = s_yrow;

      const uint32_t* const ws_el = l1_c ? (a.w1_sfb + size_t(el) * a.w1s_stride_u32)
                                         : (a.w2_sfb + size_t(el) * a.w2s_stride_u32);
      const int nb0 = rb * kMidMathWarps + warp;
      int sp_step = 16;
      const uint32_t* const sp0 =
          ws_lane_ptr(ws_el, nb0, N_dim, nst128, lane, a.scale_layout, sp_step);

      for (int ch = s_c0; ch < s_c1; ++ch) {
        if (tid == 0) s_ch = ch;
        const int r0 = ch * cs;
        const int nrow = min(cs, ne - r0);

        if (l1_c && tid < G::kR) {
          const int jr = (tid < nrow) ? tid : 0;
          int w, i;
          token_src(gmap, el, r0 + jr, W, w, i);
          const uint2 st2 = __ldcg(stab2_in + (size_t(el) * W + w) * TCAP + i);
          const int u_idx = int((st2.x >> 6) & 0x1FFFu);
          st_shared_u16_m64(s_meta_u32 + uint32_t(tid * 2), uint16_t((u_idx << 3) | w));
        }
        __syncthreads();

        float acc[G::kTileNH][4];
        if (warp == kMidProdWarp) {
          constexpr int kXIterMax = 12;  // 48 rows / 4 rows per step (8 lanes/row x 16B = 128B)
          const int xch = lane & 7;
          const int r_in = lane >> 3;
          const int active_xiters = (nrow + 3) >> 2;
          const uint8_t* xptrs[kXIterMax];
#pragma unroll
          for (int it = 0; it < kXIterMax; ++it) {
            if (it >= active_xiters) break;
            const int row = it * 4 + r_in;
            if (row < nrow) {
              const uint8_t* src_row;
              if (l1_c) {
                const uint16_t wt = ld_shared_u16_m64(s_meta_u32 + uint32_t(row * 2));
                const int w = int(wt & 7u), u_idx = int(wt >> 3);
                src_row = (w == a.rank && a.x_bf16 == nullptr)
                              ? (a.x_act + size_t(u_idx) * act_stride)
                              : (disp_in + (size_t(w) * TCAP + u_idx) * RX);
              } else {
                src_row = a.inter + (rbase + r0 + row) * inter_stride;
              }
              xptrs[it] = src_row + xch * 16;
            } else {
              xptrs[it] = nullptr;
            }
          }
          const uint64_t tma_hint = (ch + 1 < s_c1) ? kTmaEvictNormal : kTmaEvictFirst;
          const int nst_loop = kIsFp8 ? nst128 : nst256;
          const uint32_t* const sfa_base_p =
              (kIsFp8 && a.scale_layout == 1) ? (ws_el + size_t(rb >> 1) * 128 + size_t(lane * 4))
                                              : nullptr;
          for (int st = 0; st < nst_loop; ++st) {
            const uint32_t ws = pstate & 1u;
            const uint32_t wph = (pstate >> 2) & 1u;
            if (pstate & 8u) mbar_wait_sleep(wempty + ws * 8, wph ^ 1u);
            const uint32_t sb = sbase + ws * G::kStageBytes;
            const uint32_t fb = wfull + ws * 8;
            if (lane == 0) {
              mbar_expect_tx_arrive(fb, G::kWTxBytes);
              tma_load_2d(sb, wmap, st * G::kWRowBytes, y_row, fb, tma_hint);
            }
            if constexpr (kIsFp8) {
              if (sfa_base_p != nullptr) {
                const uint32_t sfa_dst = sbase + uint32_t(G::kSfaOff + ws * 512 + lane * 16);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sfa_dst),
                             "l"(sfa_base_p + size_t(st) * N_dim));
              }
            }
            const size_t koff = size_t(st) * 128u;
            const uint32_t xdst_base = sb + G::kWBytes;
#pragma unroll
            for (int it = 0; it < kXIterMax; ++it) {
              if (it >= active_xiters) break;
              const int row = it * 4 + r_in;
              if (row < nrow) {
                const int sw = xch ^ (row & 7);
                const uint32_t dst = xdst_base + uint32_t(row * 128 + sw * 16);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst),
                             "l"(xptrs[it] + koff));
              }
            }
            cpasync_mbar_arrive_noinc(fb);
            const uint32_t nws = ws + 1u;
            pstate = (nws == 2u) ? (((pstate & ~3u) ^ 4u) | 8u) : ((pstate & ~3u) | nws);
          }
        } else {
          // Pre-resolve this lane's activation scale pointers once per chunk (zero SMEM needed!)
          const uint32_t* xsp[G::kTileNH];
#pragma unroll
          for (int h = 0; h < G::kTileNH; ++h) {
            const int row = h * 8 + g_l;
            if (l1_c) {
              const uint16_t wt = ld_shared_u16_m64(s_meta_u32 + uint32_t(row * 2));
              const int w = int(wt & 7u), u_idx = int(wt >> 3);
              xsp[h] = (w == a.rank && a.x_bf16 == nullptr)
                           ? reinterpret_cast<const uint32_t*>(a.x_sf + size_t(u_idx) * (H >> 5))
                           : reinterpret_cast<const uint32_t*>(
                                 disp_in + (size_t(w) * TCAP + u_idx) * RX + act_stride);
            } else {
              const int rr = (row < nrow) ? row : 0;
              xsp[h] = a.inter_s + (rbase + r0 + rr) * isw;
            }
          }
#pragma unroll
          for (int h = 0; h < G::kTileNH; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;

          auto run_kloop = [&](auto act_pairs_tag) {
            constexpr int kActP = decltype(act_pairs_tag)::value;
            constexpr int kActH = kActP * 2;
            if constexpr (!kIsFp8) {
              for (int st = 0; st < nst256; ++st) {
                const uint32_t ws = pstate & 1u;
                const uint32_t wph = (pstate >> 2) & 1u;
                mbar_wait_sleep(wfull + ws * 8, wph);
                const uint32_t sb = sbase + ws * G::kStageBytes;
                const uint32_t wb0 = sb + w_off0;
                const uint32_t xb0 = sb + G::kWBytes + x_off0;
                uint32_t br[2][4];
                ldsm_b16x4(br[0], xb0);
                uint32_t af0[4];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                  const uint32_t sfa0 = __ldg(sp0 + (st * 2 + half) * sp_step);
                  uint32_t sfb[kActH];
#pragma unroll
                  for (int h = 0; h < kActH; ++h) sfb[h] = __ldca(xsp[h] + st * 2 + half);
#pragma unroll
                  for (int u = 0; u < 2; ++u) {
                    const int u4 = half * 2 + u;
                    const uint16_t sel = uint16_t(u * 2);
                    ldsm_b16x4(af0, wb0 ^ uint32_t(u4 << 5));
                    const uint32_t xbu = xb0 ^ uint32_t(u4 << 5);
#pragma unroll
                    for (int pp = 0; pp < kActP; ++pp) {
                      const int h = pp * 2;
                      const int bp = (u4 * kActP + pp) & 1;
                      const int bn = bp ^ 1;
                      if (pp + 1 < kActP) {
                        ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                      } else if (u4 + 1 < 4) {
                        ldsm_b16x4(br[bn], xb0 ^ uint32_t((u4 + 1) << 5));
                      } else {
                        __syncwarp();
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        if (lane == 0) mbar_arrive(wempty + ws * 8);
                      }
                      mma_w4a4(acc[h], af0, br[bp][0], br[bp][1], sfa0, sel, sfb[h], sel);
                      mma_w4a4(acc[h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sfb[h + 1], sel);
                    }
                  }
                }
                const uint32_t nws = ws + 1u;
                pstate = (nws == 2u) ? ((pstate & ~3u) ^ 4u) : ((pstate & ~3u) | nws);
              }
            } else {
              const bool use_smem_sfa = (a.scale_layout == 1);
              const int sub_sf = ((((rb & 1) * 4) + warp) << 1) | (lane & 1);
              const uint32_t sfa_off = uint32_t((g_l * 16 + (sub_sf ^ ((g_l >> 1) * 4))) * 4);
              for (int st = 0; st < nst128; ++st) {
                const uint32_t ws = pstate & 1u;
                const uint32_t wph = (pstate >> 2) & 1u;
                mbar_wait_sleep(wfull + ws * 8, wph);
                const uint32_t sfa =
                    use_smem_sfa ? ld_shared_u32(sbase + uint32_t(G::kSfaOff + ws * 512) + sfa_off)
                                 : __ldg(sp0 + size_t(st) * sp_step);
                uint32_t sfb[kActH];
#pragma unroll
                for (int h = 0; h < kActH; ++h) sfb[h] = __ldca(xsp[h] + st);
                const uint32_t sb = sbase + ws * G::kStageBytes;
                const uint32_t wb0 = sb + w_off0;
                const uint32_t xb0 = sb + G::kWBytes + x_off0;
                uint32_t af[2][4];
                uint32_t br[2][4];
                if constexpr (G::kHwUnpackFp8) {
                  ldsm_b4x16_p64(af[0], wb0);
                } else {
                  ld_fp4_quad_raw_s64(af[0], wb0);
                }
                ldsm_b16x4(br[0], xb0);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                  const uint16_t sel = uint16_t(u);
                  const int au = u & 1;
                  const int an = au ^ 1;
                  if constexpr (G::kHwUnpackFp8) {
                    if (u + 1 < 4) ldsm_b4x16_p64(af[an], wb0 ^ uint32_t((u + 1) << 5));
                    af[au][0] <<= 2;
                    af[au][1] <<= 2;
                    af[au][2] <<= 2;
                    af[au][3] <<= 2;
                  } else {
                    if (u + 1 < 4) ld_fp4_quad_raw_s64(af[an], wb0 ^ uint32_t((u + 1) << 4));
                    unpack_fp4_quad_u8(af[au], af[au]);
                  }
                  const uint32_t xbu = xb0 ^ uint32_t(u << 5);
#pragma unroll
                  for (int pp = 0; pp < kActP; ++pp) {
                    const int h = pp * 2;
                    const int bp = (u * kActP + pp) & 1;
                    const int bn = bp ^ 1;
                    if (pp + 1 < kActP) {
                      ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                    } else if (u + 1 < 4) {
                      ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                    } else {
                      __syncwarp();
                      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                      if (lane == 0) mbar_arrive(wempty + ws * 8);
                    }
                    mma_w4a8(acc[h], af[au], br[bp][0], br[bp][1], sfa, sel, sfb[h], sel);
                    mma_w4a8(acc[h + 1], af[au], br[bp][2], br[bp][3], sfa, sel, sfb[h + 1], sel);
                  }
                }
                const uint32_t nws = ws + 1u;
                pstate = (nws == 2u) ? ((pstate & ~3u) ^ 4u) : ((pstate & ~3u) | nws);
              }
            }
          };
          if (nrow <= 16)
            run_kloop(std::integral_constant<int, 1>{});
          else if (nrow <= 32)
            run_kloop(std::integral_constant<int, 2>{});
          else
            run_kloop(std::integral_constant<int, 3>{});
        }
        __syncthreads();

        const int r0_e = s_ch * s_cs;
        const int nrow_e = min(s_cs, s_ne - r0_e);

        if (l1_c) {
          constexpr int kEpiPitch = 33;
          if (warp < kMidMathWarps) {
            const int col = warp * 8 + g_l;
#pragma unroll
            for (int th = 0; th < G::kTileNH; ++th) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const float gate_raw = acc[th][h];
                const float up_raw = acc[th][2 + h];
                const float gate =
                    (a.swiglu_limit > 0.f) ? fminf(gate_raw, a.swiglu_limit) : gate_raw;
                const float up = (a.swiglu_limit > 0.f)
                                     ? fminf(fmaxf(up_raw, -a.swiglu_limit), a.swiglu_limit)
                                     : up_raw;
                const int tk = th * 8 + 2 * c_l + h;
                st_shared_f32(sbase + uint32_t((tk * kEpiPitch + col) * 4),
                              gate / (1.f + __expf(-gate)) * up);
              }
            }
          }
          __syncthreads();
          if (tid < nrow_e) {
            const int tk = tid;
            const uint32_t row_s = sbase + uint32_t((tk * kEpiPitch) * 4);
            const size_t r = rbase + r0_e + tk;
            const int grp = rb;
            if constexpr (!kIsFp8) {
              float amax = 0.f;
              bool has_nan = false;
#pragma unroll
              for (int q32 = 0; q32 < 32; ++q32) {
                const float fv = ld_shared_f32(row_s + uint32_t(q32 * 4));
                if (fv != fv) has_nan = true;
                amax = fmaxf(amax, fabsf(fv));
              }
              constexpr float kRcp6 = 0.1666666716337204f;
              int e = 0;
              if (has_nan) {
                e = 254;
              } else if (amax > 0.f) {
                const int bits = __float_as_int(mul_rn_ieee(amax, kRcp6));
                e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
                e = max(0, min(254, e));
              }
              const float inv = __int_as_float((254 - e) << 23);
              uint32_t q4[4];
#pragma unroll
              for (int ww = 0; ww < 4; ++ww) {
                uint32_t wv = 0u;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                  const int q0 = ww * 8 + p * 2;
                  const float f0 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t(q0 * 4)), inv);
                  const float f1 = mul_rn_ieee(ld_shared_f32(row_s + uint32_t((q0 + 1) * 4)), inv);
                  uint32_t b8;
                  asm volatile(
                      "{\n"
                      " .reg .b8 t;\n"
                      " cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n"
                      " mov.b32 %0, {t, 0, 0, 0};\n"
                      "}\n"
                      : "=r"(b8)
                      : "f"(f0), "f"(f1));
                  wv |= (b8 & 0xFFu) << (p * 8);
                }
                q4[ww] = wv;
              }
              *reinterpret_cast<uint4*>(a.inter + r * inter_stride + grp * 16) =
                  make_uint4(q4[0], q4[1], q4[2], q4[3]);
              reinterpret_cast<uint8_t*>(a.inter_s + r * isw)[grp] = uint8_t(e);
            } else {
              float v[32];
              float amax = 0.f;
              bool has_nan = false;
#pragma unroll
              for (int q32 = 0; q32 < 32; ++q32) {
                const float fv = ld_shared_f32(row_s + uint32_t(q32 * 4));
                v[q32] = fv;
                if (fv != fv) has_nan = true;
                amax = fmaxf(amax, fabsf(fv));
              }
              uint32_t q8[8];
              const uint8_t sc = quant32_mxfp8(v, amax, has_nan, q8);
              uint4* const dst_i = reinterpret_cast<uint4*>(a.inter + r * inter_stride + grp * 32);
              dst_i[0] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
              dst_i[1] = make_uint4(q8[4], q8[5], q8[6], q8[7]);
              reinterpret_cast<uint8_t*>(a.inter_s + r * isw)[grp] = sc;
            }
          }
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncthreads();
        } else {
          // ---- FC2 Epilogue: 3-Way Owner-Side BF16 local_fold Pre-Reduction + s_ret 64B bulk_s2g
          // ----
          uint32_t* const s_row_wt = reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff);
          float* const s_row_wk = reinterpret_cast<float*>(dyn + G::kPreMetaOff + G::kR * 4);
          uint32_t* const s_send_wt = reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff + G::kR * 8);
          uint32_t* const s_sc_flush =
              reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff + G::kR * 12);
          uint32_t* const s_last_list =
              reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff + G::kR * 16);
          uint32_t* const s_send_list =
              reinterpret_cast<uint32_t*>(dyn + G::kPreMetaOff + G::kR * 20);

          if (warp < kMidMathWarps) {
            const int col0 = warp * 16 + g_l;
#pragma unroll
            for (int th = 0; th < G::kTileNH; ++th) {
              const int r_even = th * 8 + 2 * c_l;
              const uint32_t b0 = uint32_t((r_even * 64 + col0) * 4);
              const uint32_t b1 = uint32_t(((r_even + 1) * 64 + col0) * 4);
              st_shared_f32(sbase + b0, acc[th][0]);
              st_shared_f32(sbase + b1, acc[th][1]);
              st_shared_f32(sbase + b0 + 32u, acc[th][2]);
              st_shared_f32(sbase + b1 + 32u, acc[th][3]);
            }
          } else {
            if constexpr (kFold) {
              if (lane == 0) {
                s_n_last = 0;
                s_n_send = 0;
                s_n_sc_flush = 0;
              }
              for (int tk = lane; tk < nrow_e; tk += 32) {
                int w, i;
                token_src(gmap, el, r0_e + tk, W, w, i);
                const uint2 st2 = __ldcg(stab2_in + (size_t(el) * W + w) * TCAP + i);
                const uint32_t t = (st2.x >> 19) & 0x1FFFu;
                const uint32_t tag = st2.x & 0xFu;
                s_row_wt[tk] = (t << 7) | (tag << 3) | uint32_t(w);
                s_row_wk[tk] = __uint_as_float(st2.y) * a.routed_scale;
              }
            } else if (lane == 0 && ret_fl > 0) {
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              ret_fl = 0;
            }
          }
          __syncthreads();

          const int q4 = tid & 3;
          const int r_tid = tid >> 2;
          const unsigned half_mask = 0xFu << (lane & ~3);

          auto load_s_f32_weighted = [&](int tk, float wk, float4& v0, float4& v1, float4& v2,
                                         float4& v3) {
            const uint32_t blk_f = sbase + uint32_t((tk * 64 + q4 * 16) * 4);
            const int rot_q = (q4 >> 1) & 1;
            uint4 o0 = ld_shared_u32x4(blk_f + uint32_t((0 ^ rot_q) << 4));
            uint4 o1 = ld_shared_u32x4(blk_f + uint32_t((1 ^ rot_q) << 4));
            uint4 o2 = ld_shared_u32x4(blk_f + uint32_t((2 ^ rot_q) << 4));
            uint4 o3 = ld_shared_u32x4(blk_f + uint32_t((3 ^ rot_q) << 4));
            if (rot_q) {
              uint4 t0 = o0;
              o0 = o1;
              o1 = t0;
              uint4 t2 = o2;
              o2 = o3;
              o3 = t2;
            }
            const float4* const p0 = reinterpret_cast<const float4*>(&o0);
            const float4* const p1 = reinterpret_cast<const float4*>(&o1);
            const float4* const p2 = reinterpret_cast<const float4*>(&o2);
            const float4* const p3 = reinterpret_cast<const float4*>(&o3);
            v0 = make_float4(p0->x * wk, p0->y * wk, p0->z * wk, p0->w * wk);
            v1 = make_float4(p1->x * wk, p1->y * wk, p1->z * wk, p1->w * wk);
            v2 = make_float4(p2->x * wk, p2->y * wk, p2->z * wk, p2->w * wk);
            v3 = make_float4(p3->x * wk, p3->y * wk, p3->z * wk, p3->w * wk);
          };
          auto pack_bf16x8 = [](float4 a0, float4 a1) -> uint4 {
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(a0.x, a0.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(a0.z, a0.w);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(a1.x, a1.y);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(a1.z, a1.w);
            return make_uint4(
                *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
                *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
          };
          auto unpack_bf16x8 = [](uint4 u, float4& a0, float4& a1) {
            const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            const float2 f2 = __bfloat1622float2(b2[2]);
            const float2 f3 = __bfloat1622float2(b2[3]);
            a0 = make_float4(f0.x, f0.y, f1.x, f1.y);
            a1 = make_float4(f2.x, f2.y, f3.x, f3.y);
          };
          auto f4_amax = [](float4 f, float cur) {
            cur = fmaxf(cur, fmaxf(fabsf(f.x), fabsf(f.y)));
            return fmaxf(cur, fmaxf(fabsf(f.z), fabsf(f.w)));
          };
          auto pack_f4 = [](float4 f, float inv) -> uint32_t {
            const float v[4] = {f.x, f.y, f.z, f.w};
            uint32_t wd = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              int qi = __float2int_rn(v[b] * inv);
              qi = max(-127, min(127, qi));
              wd |= uint32_t(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * b);
            }
            return wd;
          };

          if constexpr (!kFold) {
            if (warp < kMidMathWarps) {
              for (int base = 0; base < nrow_e; base += 32) {
                const int tk = base + r_tid;
                if (tk < nrow_e) {
                  float4 v0, v1, v2, v3;
                  load_s_f32_weighted(tk, 1.f, v0, v1, v2, v3);
                  float amax = 0.f;
                  amax = f4_amax(v0, amax);
                  amax = f4_amax(v1, amax);
                  amax = f4_amax(v2, amax);
                  amax = f4_amax(v3, amax);
                  amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));
                  amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 2));
                  __nv_bfloat16 sc_b = __float2bfloat16_rn(amax * (1.f / 127.f));
                  if (isfinite(amax) && __bfloat162float(sc_b) * 127.f < amax) {
                    sc_b = __ushort_as_bfloat16(uint16_t(__bfloat16_as_ushort(sc_b) + 1u));
                  }
                  const float sc_f = __bfloat162float(sc_b);
                  const float inv = (sc_f > 0.f) ? (1.f / sc_f) : 0.f;
                  *reinterpret_cast<uint4*>(dyn + G::kRetOff + tk * 64 + q4 * 16) = make_uint4(
                      pack_f4(v0, inv), pack_f4(v1, inv), pack_f4(v2, inv), pack_f4(v3, inv));
                  if (q4 == 0) {
                    reinterpret_cast<uint16_t*>(dyn + G::kPreMetaOff)[tk] =
                        __bfloat16_as_ushort(sc_b);
                  }
                }
              }
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            }
            __syncthreads();
            if (warp == kMidProdWarp && nrow_e > 0) {
              for (int tk = lane; tk < nrow_e; tk += 32) {
                int w, i;
                token_src(gmap, el, r0_e + tk, W, w, i);
                const int gpos = gmap->pos_base[w][el] + i;
                uint16_t* const dst_sc = reinterpret_cast<uint16_t*>(a.peer_lsa[w] + a.off.ret_in +
                                                                     size_t(H) * TCAP * TOPK) +
                                         size_t(rb) * (size_t(TCAP) * TOPK) + gpos;
                const uint16_t sc_u16 = reinterpret_cast<const uint16_t*>(dyn + G::kPreMetaOff)[tk];
                if (w == a.rank) {
                  *dst_sc = sc_u16;
                } else {
                  asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(dst_sc), "h"(sc_u16) : "memory");
                }
              }
              if (lane == 0) {
                bool issued = false;
#pragma unroll 1
                for (int k = 0; k < W; ++k) {
                  const int w = int(gmap->w_ord[k]);
                  const int w_start = gmap->w_off[el][k];
                  const int w_end = gmap->w_off[el][k + 1];
                  const int j0 = max(r0_e, w_start);
                  const int j1 = min(r0_e + nrow_e, w_end);
                  if (j1 > j0) {
                    const uint32_t src_s = sbase + uint32_t(G::kRetOff + (j0 - r0_e) * 64);
                    const int gpos = gmap->pos_base[w][el] + (j0 - w_start);
                    uint8_t* const dst_g = a.peer_lsa[w] + a.off.ret_in +
                                           (size_t(rb) * (size_t(TCAP) * TOPK) + gpos) * 64;
                    bulk_s2g_1d(dst_g, src_s, uint32_t((j1 - j0) * 64));
                    issued = true;
                  }
                }
                if (issued) {
                  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  ret_fl = 1;
                }
              }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
          } else {
            if (warp < kMidMathWarps) {
              for (int base = 0; base < nrow_e; base += 32) {
                const int tk = base + r_tid;
                if (tk < nrow_e) {
                  const uint32_t wt = s_row_wt[tk];
                  const int w = int(wt & 7u);
                  const int hit_cnt = int((wt >> 3) & 15u);
                  const int t = int(wt >> 7);
                  if (w == a.rank || hit_cnt >= 2) {
                    float4 v0, v1, v2, v3;
                    load_s_f32_weighted(tk, s_row_wk[tk], v0, v1, v2, v3);
                    const uint4 b0 = pack_bf16x8(v0, v1);
                    const uint4 b1 = pack_bf16x8(v2, v3);
                    if (w == a.rank) {
                      uint4* const lf = reinterpret_cast<uint4*>(
                          a.local_fold + (size_t(w) * TCAP + t) * H + rb * 64 + q4 * 16);
                      if (hit_cnt == 1) {
                        st_cg_u4(lf, b0);
                        st_cg_u4(lf + 1, b1);
                      } else {
                        red_add_bf16x8(lf, b0);
                        red_add_bf16x8(lf + 1, b1);
                      }
                    } else {
                      uint4* const lf0 = reinterpret_cast<uint4*>(
                                             a.local_fold + (size_t(w) * TCAP + t) * H + rb * 64) +
                                         q4;
                      red_add_bf16x8(lf0, b0);
                      red_add_bf16x8(lf0 + 4, b1);
                    }
                  }
                }
              }
              fence_acq_rel_gpu();
            } else if (lane == 0 && ret_fl > 0) {
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              ret_fl = 0;
            }
            __syncthreads();

            if (tid < nrow_e) {
              const int tk = tid;
              const uint32_t wt = s_row_wt[tk];
              const int w = int(wt & 7u);
              const int hit_cnt = int((wt >> 3) & 15u);
              const int t = int(wt >> 7);
              if (w != a.rank) {
                if (hit_cnt == 1) {
                  s_send_list[atomicAdd(&s_n_send, 1)] = uint32_t(tk);
                  s_send_wt[tk] = (uint32_t(t) << 3) | uint32_t(w);
                } else {
                  int* const fptr = a.fcnt + (size_t(w) * TCAP + t) * nblk2 + rb;
                  if (atom_add_acq_rel_gpu(fptr, 1) == hit_cnt - 1) {
                    st_cg_u32(reinterpret_cast<uint32_t*>(fptr), 0u);
                    s_last_list[atomicAdd(&s_n_last, 1)] = uint32_t(tk);
                    s_send_list[atomicAdd(&s_n_send, 1)] = 0x10000u | uint32_t(tk);
                    s_send_wt[tk] = (uint32_t(t) << 3) | uint32_t(w);
                  } else {
                    s_send_wt[tk] = 0xFFFFFFFFu;
                  }
                }
              } else {
                s_send_wt[tk] = 0xFFFFFFFFu;
              }
            }
            __syncthreads();

            const int n_send = s_n_send;
            if (n_send > 0) {
              if (warp < kMidMathWarps) {
                for (int base = 0; base < n_send; base += 32) {
                  const int si_loc = base + r_tid;
                  if (si_loc < n_send) {
                    const uint32_t ent = s_send_list[si_loc];
                    const int tk = int(ent & 0xFFFFu);
                    const uint32_t wt = s_send_wt[tk];
                    const int w = int(wt & 7u);
                    const int t = int(wt >> 3);
                    float4 v0, v1, v2, v3;
                    if ((ent & 0x10000u) == 0u) {
                      load_s_f32_weighted(tk, s_row_wk[tk], v0, v1, v2, v3);
                    } else {
                      const uint4* const lf0 =
                          reinterpret_cast<const uint4*>(a.local_fold + (size_t(w) * TCAP + t) * H +
                                                         rb * 64) +
                          q4;
                      const uint4 r0 = __ldcg(lf0);
                      const uint4 r1 = __ldcg(lf0 + 4);
                      unpack_bf16x8(r0, v0, v1);
                      unpack_bf16x8(r1, v2, v3);
                    }
                    float amax = 0.f;
                    amax = f4_amax(v0, amax);
                    amax = f4_amax(v1, amax);
                    amax = f4_amax(v2, amax);
                    amax = f4_amax(v3, amax);
                    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 2));
                    __nv_bfloat16 sc_b = __float2bfloat16_rn(amax * (1.f / 127.f));
                    if (isfinite(amax) && __bfloat162float(sc_b) * 127.f < amax) {
                      sc_b = __ushort_as_bfloat16(uint16_t(__bfloat16_as_ushort(sc_b) + 1u));
                    }
                    const float sc_f = __bfloat162float(sc_b);
                    const float inv = (sc_f > 0.f) ? (1.f / sc_f) : 0.f;
                    *reinterpret_cast<uint4*>(dyn + G::kRetOff + si_loc * 64 + q4 * 16) =
                        make_uint4(pack_f4(v0, inv), pack_f4(v1, inv), pack_f4(v2, inv),
                                   pack_f4(v3, inv));
                    if (q4 == 0) {
                      uint16_t* const lsc16 = reinterpret_cast<uint16_t*>(a.ret_stage);
                      const size_t base_sc = (size_t(w) * TCAP + t) * (SC_BYTES >> 1) + rb;
                      asm volatile("st.global.cg.u16 [%0], %1;" ::"l"(lsc16 + base_sc),
                                   "h"(__bfloat16_as_ushort(sc_b))
                                   : "memory");
                      int* const fsc = a.fcnt_sc + size_t(w) * TCAP + t;
                      if (atom_add_acq_rel_gpu(fsc, 1) == nblk2 - 1) {
                        st_cg_u32(reinterpret_cast<uint32_t*>(fsc), 0u);
                        s_sc_flush[atomicAdd(&s_n_sc_flush, 1)] = wt;
                      }
                    }
                  }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              }
              __syncthreads();

              if (warp == kMidProdWarp && lane == 0) {
                for (int si_loc = 0; si_loc < n_send; ++si_loc) {
                  const int tk = int(s_send_list[si_loc] & 0xFFFFu);
                  const uint32_t wt = s_send_wt[tk];
                  const int dst_w = int(wt & 7u);
                  const int t = int(wt >> 3);
                  uint8_t* const dst_g =
                      a.peer_lsa[dst_w] + a.off.ret_in + (size_t(a.rank) * TCAP + t) * H + rb * 64;
                  bulk_s2g_1d(dst_g, sbase + uint32_t(G::kRetOff + si_loc * 64), 64u);
                }
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                ret_fl = 1;
              } else if (warp < kMidMathWarps) {
                const int n_last = s_n_last;
                if (n_last > 0) {
                  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                  for (int base = 0; base < n_last; base += 32) {
                    const int li = base + r_tid;
                    if (li < n_last) {
                      const int tk = int(s_last_list[li]);
                      const uint32_t wt = s_send_wt[tk];
                      const int w = int(wt & 7u);
                      const int t = int(wt >> 3);
                      uint4* const lf0 = reinterpret_cast<uint4*>(
                                             a.local_fold + (size_t(w) * TCAP + t) * H + rb * 64) +
                                         q4;
                      st_cs_u4(lf0, z4);
                      st_cs_u4(lf0 + 4, z4);
                    }
                  }
                }
                const int n_fl = s_n_sc_flush;
                if (n_fl > 0) {
                  const int sc_u4 = int(SC_BYTES >> 4);
                  for (int fi = warp; fi < n_fl; fi += kMidMathWarps) {
                    const uint32_t wt = s_sc_flush[fi];
                    const int w = int(wt & 7u);
                    const int t = int(wt >> 3);
                    if (lane < sc_u4) {
                      const uint4* const src_sc = reinterpret_cast<const uint4*>(
                          a.ret_stage + (size_t(w) * TCAP + t) * SC_BYTES);
                      uint4* const dst_sc = reinterpret_cast<uint4*>(
                          a.peer_lsa[w] + a.off.ret_in + size_t(W) * TCAP * H +
                          (size_t(a.rank) * TCAP + t) * SC_BYTES);
                      st_cs_u4(dst_sc + lane, __ldcg(src_sc + lane));
                    }
                  }
                }
              }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
          }  // if constexpr (!kFold)
        }
      }  // for ch

      if (tid == 0) {
        if (l1_c) {
          fence_acq_rel_gpu();
          atomicAdd((gmap->uniform_1g != 0) ? &a.ctrl->l1_done[el] : &a.grp_l1_done[my_gid], 1);
          if (a.record_ts) a.ctrl->ts[10] = gtime();
        } else {
          s_local_fc2 += 1;
        }
      }
      __syncthreads();
    }  // while work queue

    if (warp == kMidProdWarp && lane == 0 && ret_fl > 0) {
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");
      ret_fl = 0;
    }
    __syncthreads();

    if (tid == 0) {
      const int n_fc2_total = s_total_g * nblk2;
      const int local_fc2_done = s_local_fc2;
      bool is_last_fc2 = false;
      if (n_fc2_total == 0) {
        is_last_fc2 = (bid == NC);
      } else if (local_fc2_done > 0) {
        fence_acq_rel_sys();
        is_last_fc2 = (atom_add_acq_rel_gpu(&a.ctrl->l2_done, local_fc2_done) + local_fc2_done ==
                       n_fc2_total);
      }
      if (is_last_fc2) {
        if (a.record_ts) a.ctrl->ts[5] = gtime();
        fence_acq_rel_sys();
        for (int w = 0; w < W; ++w) {
          if (w == a.rank) continue;
          int* pf = reinterpret_cast<int*>(a.peer_lsa[w] + a.off.lsa_ret_flag);
          st_rel_sys_i32(pf + a.rank, epoch);
        }
        st_rel_gpu_i32(lsa_ret_flag + a.rank, epoch);
      }
    }
  }

  // ---------------- Phase 5: Progressive Flat-v Combine ----------------
  __syncthreads();
  if (tid == 0) {
    s_ok = wait_ge_i32(lsa_ret_flag + a.rank, epoch, false) ? 1 : 0;
    s_rem_ok = 1;
    unsigned rdy_mask = s_ok ? (1u << a.rank) : 0u;
    if (s_ok) {
      for (int w = 0; w < W; ++w) {
        if (w == a.rank) continue;
        const int v = ld_acq_sys_i32(lsa_ret_flag + w);
        if (static_cast<int>(static_cast<unsigned>(v) - static_cast<unsigned>(epoch)) >= 0)
          rdy_mask |= (1u << w);
      }
    }
    s_rem_rdy = int(rdy_mask);
  }
  __syncthreads();

  const bool local_ok = (s_ok != 0);
  const unsigned full_mask = (1u << W) - 1u;
  const unsigned early_mask = static_cast<unsigned>(s_rem_rdy);
  const bool need_rem_wait = local_ok && (early_mask != full_mask);
  const bool did_early = need_rem_wait && (T > 0);
  const int nvt = H / 8;
  const int NV = T * nvt;
  const int vpc = (NV + ncta - 1) / ncta;
  const int v0 = bid * vpc;
  const int v1 = min(NV, v0 + vpc);

  auto run_combine_pass = [&](unsigned peer_mask, bool read_prev_out, bool zero_local,
                              bool keep_out_l2) {
    const int tt0 = v0 / nvt;
    const int tt1 = (v1 - 1) / nvt + 1;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (!kFold) {
      constexpr int kCombMaxTok = 64;
      for (int tbase = tt0; tbase < tt1; tbase += kCombMaxTok) {
        const int ntk = min(kCombMaxTok, tt1 - tbase);
        const int stride = (ntk * TOPK + 3) & ~3;
        int* const s_op = reinterpret_cast<int*>(dyn);
        float* const s_wk = reinterpret_cast<float*>(s_op + stride);
        for (int j = tid; j < ntk * TOPK; j += kMidThreads) {
          const int t = tbase + j / TOPK;
          const int k = j % TOPK;
          const int64_t* const ids = a.topk_ids + size_t(t) * TOPK;
          const int64_t id = ids[k];
          int e = map_eid(a, id, we64);
          if (e >= 0) {
            for (int jj = 0; jj < k; ++jj) {
              if (map_eid(a, ids[jj], we64) == e) {
                e = -1;
                break;
              }
            }
          }
          s_op[j] =
              (e >= 0)
                  ? (((e / EL) << 24) | (__ldcg(a.pos_table + size_t(t) * TOPK + k) & 0xFFFFFF))
                  : -1;
          s_wk[j] = (e >= 0) ? (a.topk_w[size_t(t) * TOPK + k] * a.routed_scale) : 0.f;
        }
        __syncthreads();
        const int cv0 = max(v0, tbase * nvt);
        const int cv1 = min(v1, (tbase + ntk) * nvt);
        int v = cv0 + tid;
        if (v < cv1) {
          int t = v / nvt;
          int hv = v - t * nvt;
          for (; v < cv1; v += kMidThreads) {
            const int lt = t - tbase;
            unsigned act_k = 0u;
            for (int k = 0; k < TOPK; ++k) {
              const int op = s_op[lt * TOPK + k];
              if (op >= 0 && ((peer_mask >> (op >> 24)) & 1u)) act_k |= (1u << k);
            }
            if (!(read_prev_out && act_k == 0u)) {
              const int h8 = hv << 3;
              __nv_bfloat16* const out_p = a.out + size_t(t) * H + h8;
              uint4 out4;
              if (!read_prev_out && act_k == 0u) {
                out4 = z4;
              } else {
                float s[8] = {};
                if (read_prev_out) {
                  const uint4 u = *reinterpret_cast<const uint4*>(out_p);
                  const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
                  for (int r = 0; r < 4; ++r) {
                    const float2 f = __bfloat1622float2(b2[r]);
                    s[2 * r] = f.x;
                    s[2 * r + 1] = f.y;
                  }
                }
                const int rb_c = h8 >> 6;
                const int off_m = h8 & 63;
                const int n_slots = TCAP * TOPK;
                const uint16_t* const sc_base =
                    reinterpret_cast<const uint16_t*>(ret_in + size_t(H) * size_t(n_slots));
                const size_t rb_slot_off = size_t(rb_c) * size_t(n_slots);
#pragma unroll 1
                for (int k = 0; k < TOPK; ++k) {
                  if (!((act_k >> k) & 1u)) continue;
                  const int gpos = s_op[lt * TOPK + k] & 0xFFFFFF;
                  const size_t sc_idx = rb_slot_off + size_t(gpos);
                  const uint16_t sc_u16 = __ldcg(sc_base + sc_idx);
                  const float sc_w =
                      s_wk[lt * TOPK + k] * __bfloat162float(__ushort_as_bfloat16(sc_u16));
                  const uint2 q8 =
                      __ldcg(reinterpret_cast<const uint2*>(ret_in + sc_idx * 64 + off_m));
                  const int8_t* const qb = reinterpret_cast<const int8_t*>(&q8);
#pragma unroll
                  for (int r = 0; r < 8; ++r) s[r] += sc_w * float(qb[r]);
                }
                auto pk2 = [](float a0, float a1) -> uint32_t {
                  const __nv_bfloat162 b2 = __floats2bfloat162_rn(a0, a1);
                  return *reinterpret_cast<const uint32_t*>(&b2);
                };
                out4 =
                    make_uint4(pk2(s[0], s[1]), pk2(s[2], s[3]), pk2(s[4], s[5]), pk2(s[6], s[7]));
              }
              if (keep_out_l2)
                *reinterpret_cast<uint4*>(out_p) = out4;
              else
                st_cs_u4(reinterpret_cast<uint4*>(out_p), out4);
            }
            hv += kMidThreads;
            while (hv >= nvt) {
              hv -= nvt;
              ++t;
            }
          }
        }
        __syncthreads();
      }
      return;
    }
    constexpr int kCombMaxTok = 128;
    for (int tbase = tt0; tbase < tt1; tbase += kCombMaxTok) {
      const int ntk = min(kCombMaxTok, tt1 - tbase);
      unsigned* const s_owners = reinterpret_cast<unsigned*>(dyn);
      for (int j = tid; j < ntk; j += kMidThreads) {
        const int t = tbase + j;
        const int64_t* const ids = a.topk_ids + size_t(t) * TOPK;
        unsigned om = 0u;
        for (int k = 0; k < TOPK; ++k) {
          const int64_t id = ids[k];
          const int me = map_eid(a, id, we64);
          if (me >= 0) om |= 1u << (me / EL);
        }
        s_owners[j] = om;
      }
      __syncthreads();
      const int cv0 = max(v0, tbase * nvt);
      const int cv1 = min(v1, (tbase + ntk) * nvt);
      int v = cv0 + tid;
      if (v < cv1) {
        int t = v / nvt;
        int hv = v - t * nvt;
        for (; v < cv1; v += kMidThreads) {
          const unsigned active = s_owners[t - tbase] & peer_mask;
          if (!(read_prev_out && active == 0u)) {
            const int h8 = hv << 3;
            __nv_bfloat16* const out_p = a.out + size_t(t) * H + h8;
            const __nv_bfloat16* const lf_p = a.local_fold + (size_t(a.rank) * TCAP + t) * H + h8;
            const bool has_local = !read_prev_out && (((active >> a.rank) & 1u) != 0u);
            const unsigned rem_act = active & ~(1u << a.rank);
            uint4 out4;
            if (!read_prev_out && rem_act == 0u) {
              out4 = has_local ? __ldcg(reinterpret_cast<const uint4*>(lf_p)) : z4;
            } else {
              float s[8] = {};
              if (read_prev_out || has_local) {
                const uint4 u = read_prev_out ? *reinterpret_cast<const uint4*>(out_p)
                                              : __ldcg(reinterpret_cast<const uint4*>(lf_p));
                const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  const float2 f = __bfloat1622float2(b2[r]);
                  s[2 * r] = f.x;
                  s[2 * r + 1] = f.y;
                }
              }
              const int sc_col = hv >> 3;
              for (int w = 0; w < W; ++w) {
                if (!((rem_act >> w) & 1u)) continue;
                const uint16_t sc_u16 =
                    __ldcg(reinterpret_cast<const uint16_t*>(ret_in + size_t(W) * TCAP * H +
                                                             (size_t(w) * TCAP + t) * SC_BYTES) +
                           sc_col);
                const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                const uint2 q8 = __ldcg(
                    reinterpret_cast<const uint2*>(ret_in + (size_t(w) * TCAP + t) * H + h8));
                const int8_t* const qb = reinterpret_cast<const int8_t*>(&q8);
#pragma unroll
                for (int r = 0; r < 8; ++r) s[r] += sc_f * float(qb[r]);
              }
              uint32_t pk[4];
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * r], s[2 * r + 1]);
                pk[r] = *reinterpret_cast<const uint32_t*>(&b2);
              }
              out4 = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            }
            if (keep_out_l2)
              *reinterpret_cast<uint4*>(out_p) = out4;
            else
              st_cs_u4(reinterpret_cast<uint4*>(out_p), out4);
          }
          hv += kMidThreads;
          while (hv >= nvt) {
            hv -= nvt;
            ++t;
          }
        }
      }
      __syncthreads();
      if (zero_local) {
        int vz = cv0 + tid;
        if (vz < cv1) {
          int t = vz / nvt;
          int hv = vz - t * nvt;
          for (; vz < cv1; vz += kMidThreads) {
            if ((s_owners[t - tbase] >> a.rank) & 1u) {
              st_cs_u4(reinterpret_cast<uint4*>(a.local_fold + (size_t(a.rank) * TCAP + t) * H +
                                                (hv << 3)),
                       z4);
            }
            hv += kMidThreads;
            while (hv >= nvt) {
              hv -= nvt;
              ++t;
            }
          }
        }
        __syncthreads();
      }
    }
  };

  if (did_early && v0 < v1) {
    run_combine_pass(early_mask, /*read_prev_out=*/false, /*zero_local=*/true,
                     /*keep_out_l2=*/true);
  }
  if (need_rem_wait) {
    if (tid == 0) {
      for (int w = 0; w < W; ++w) {
        if ((early_mask >> w) & 1u) continue;
        if (!wait_ge_i32(lsa_ret_flag + w, epoch, true)) s_rem_ok = 0;
      }
    }
    __syncthreads();
  }
  const bool all_ok = local_ok && (s_rem_ok != 0);
  if (!all_ok && tid == 0) {
    atomicCAS(&a.ctrl->err_code, 0, kErrRetWait);
    atomicAdd(&a.ctrl->err_count, 1);
  }
  __syncthreads();
  if (all_ok && v0 < v1) {
    if (did_early) {
      run_combine_pass(full_mask & ~early_mask, /*read_prev_out=*/true, /*zero_local=*/false,
                       /*keep_out_l2=*/false);
    } else {
      run_combine_pass(full_mask, /*read_prev_out=*/false, /*zero_local=*/true,
                       /*keep_out_l2=*/false);
    }
  }
  __syncthreads();

  // ---------------- Phase 6: Local Reset (zero cross-GPU exit barrier for pure LSA)
  // ----------------
  if (tid == 0) {
    fence_acq_rel_gpu();
    s_ok = (atomicAdd(&a.ctrl->exit_bar, 1) == ncta - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_ok) {
    const bool gmap_ok = (a.ctrl->gmap_ready == epoch && a.ctrl->gmap_err != epoch);
    const int act_reset = gmap_ok ? a.gmap->act_el : 0;
    const int tg_reset = (gmap_ok && act_reset > 0) ? a.gmap->grp_prefix[act_reset] : 0;
    const bool u1g_reset = gmap_ok && (a.gmap->uniform_1g != 0);
    if (u1g_reset) {
      for (int p = tid; p < act_reset; p += kMidThreads) a.ctrl->l1_done[int(a.gmap->ord[p])] = 0;
    } else {
      for (int i = tid; i < tg_reset; i += kMidThreads) a.grp_l1_done[i] = 0;
    }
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
