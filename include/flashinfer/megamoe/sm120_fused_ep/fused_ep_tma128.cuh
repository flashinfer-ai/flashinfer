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
// fused_ep_tma128.cuh: TileMode::kTmaX128 v3 (12-Warp Warp-Specialized Async-Epilogue M=128, R=128)
//   High-arithmetic-intensity unified GIN/hybrid kernel for large-B FP8 & skewed routing:
//     - 12 warps (384 threads, 1 CTA/SM -> SAME 168-reg/thread SM120 budget as 9 warps!)
//       * Warps 0..7 (256 threads): Dedicated Math Warps (4x2 M x N grid, 32 W rows x 64 tok
//       rows/warp)
//       * Warp  8    ( 32 threads): Dedicated TMA Producer Warp (2D-TMA W + 2D-TMA X + cp.async
//       s_sfb)
//       * Warps 9..11( 96 threads): Dedicated Async Epilogue Warps (SwiGLU+MXFP8 quant || FC2
//       fold+INT8 ret)
//     - DISJOINT 32 KB s_epi_d alongside 2-stage 64 KB K-loop ring (100,864 B <= 101,376 B SM120
//     opt-in SMEM)
//       -> ZERO epilogue bubble on Math warps!
//     - Dedicated 16 Scatter CTAs (384 threads/CTA) scatter incoming RDMA chunks in parallel with
//     GEMM,
//       then fall through directly into the 12-warp GEMM queue!
//     - Shares the exact same ncclWindow_t, Track 2A progressive dispatch, and 2-CTA GIN return
//     engine.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nccl_device.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace fused_ep {

// kTmaMathWarps..kTmaThreads defined in fused_ep.cuh

// TmaTask defined in fused_ep.cuh

template <ActDtype kAct, bool kHwUnpack = false>
struct FusedEpTma128Geo {
  static constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  static constexpr bool kHwUnpackFp8 = kIsFp8 && kHwUnpack;
  static constexpr int kM = 128;
  static constexpr int kR = 128;
  static constexpr int kStages = kIsFp8 ? 2 : 3;
  static constexpr int kWRowBytes =
      kHwUnpackFp8 ? 128 : 64;               // 16U4 SW128 (HW FP8) vs UINT8 SW64 (FP4 & SW FP8)
  static constexpr int kWTxBytes = kM * 64;  // 8192 B DRAM tx for all modes!
  static constexpr int kXRowBytes = kIsFp8 ? 128 : 64;  // SW128 (FP8) vs SW64 (FP4)
  static constexpr int kXTxBytes = kR * kXRowBytes;     // 8192 B (FP4) or 16384 B (FP8)
  static constexpr int kWBytes = kM * kWRowBytes;       // 8192 B (FP4 & SW FP8) or 16384 B (HW FP8)
  static constexpr int kXBytes = kR * kXRowBytes;       // 8192 B (FP4) or 16384 B (FP8)
  static constexpr int kStageBytes =
      kWBytes + kXBytes;  // 16384 B (FP4) / 24576 B (SW FP8) / 32768 B (HW FP8)
  static constexpr int kRingsBytes =
      kStages * kStageBytes;  // 49152 B (FP4 & SW FP8) / 65536 B (HW FP8)

  static constexpr int kSfbOff = kRingsBytes;         // 49152 B (FP4 & SW FP8) / 65536 B (HW FP8)
  static constexpr int kSfbBytes = kStages * kR * 4;  // 1536 B (FP4) or 1024 B (FP8)
  static constexpr int kSfaOff =
      kSfbOff + kSfbBytes;  // 50688 B (FP4) / 50176 B (SW FP8) / 66560 B (HW FP8)
  static constexpr int kSfaBytes = kStages * 512;  // 1536 B (FP4) or 1024 B (FP8)
  static constexpr int kWorkBytes = kRingsBytes;   // scratch region for Phase 1/2/3/5

  static constexpr int kBarOff = (kSfaOff + kSfaBytes + 15) & ~15;
  static constexpr int kBarBytes = (2 * kStages + 6) * 8;  // 80 B (FP8) or 96 B (FP4)
  static constexpr int kScalOff = kBarOff + kBarBytes;     // 20 ints = 80 B
  static constexpr int kTaskOff = kScalOff + 80;           // 3 * 32B TmaTask = 96 B
  static constexpr int kEpiMetaOff = (kTaskOff + 3 * int(sizeof(TmaTask)) + 15) & ~15;
  static constexpr int kEpiMetaBytes =
      kR * 4;  // s_row_wt[128] = 512 B (wk computed via warp-bcast!)
  static constexpr int kLsaListOff = kEpiMetaOff + kEpiMetaBytes;
  static constexpr int kLsaListBytes =
      kR * 2;  // uint8_t s_send_list[128] + s_sc_flush[128] = 256 B
  static constexpr int kEpiDOff = (kLsaListOff + kLsaListBytes + 15) & ~15;
  static constexpr int kEpiDBytes = 32768;  // 128x64 F32 (FC1) or 128x128 BF16 (FC2)
  static constexpr int kSmemBytes =
      kEpiDOff + kEpiDBytes;  // 101376 B (HW FP8) / 84992 B (SW FP8) / 86032 B (FP4)
  static_assert(kSmemBytes <= 101376, "FusedEpTma128Geo SMEM exceeds SM120 99KB opt-in budget");
};

template <bool kHasGin, ActDtype kAct, bool kRetFp6 = false, bool kHwUnpack = false>
__global__ void __launch_bounds__(kTmaThreads, 1)
    fused_ep_tma128_kernel(const __grid_constant__ FusedEpArgs a) {
  using G = FusedEpTma128Geo<kAct, kHwUnpack>;
  constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  extern __shared__ __align__(1024) uint8_t dyn[];
  const uint32_t sbase = smem_u32(dyn);
  const uint32_t wfull = sbase + G::kBarOff;
  const uint32_t wempty = wfull + G::kStages * 8;
  const uint32_t task_full = wempty + G::kStages * 8;
  const uint32_t task_free = task_full + 16;
  const uint32_t epi_full = task_free + 16;
  const uint32_t epi_free = epi_full + 8;

  int* const s_scal = reinterpret_cast<int*>(dyn + G::kScalOff);
  int& s_epoch = s_scal[0];
  int& s_ok = s_scal[1];
  int& s_err_entry = s_scal[2];
  int& s_rem_rdy = s_scal[3];
  int& s_rem_ok = s_scal[4];
  int& s_total_g = s_scal[5];
  int& s_total_ch = s_scal[6];
  int& s_lag = s_scal[7];
  int& s_total_items = s_scal[8];
  int& s_local_fc2 = s_scal[9];
  int& s_sc_id = s_scal[10];
  int& s_n_gin_pack = s_scal[11];
  int& s_n_sc_flush = s_scal[12];

  TmaTask* const s_task = reinterpret_cast<TmaTask*>(dyn + G::kTaskOff);
  TmaTask* const s_epi_task = s_task + 2;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = int(blockIdx.x);
  const int ncta = int(gridDim.x);
  const int W = a.W, EL = a.EL, H = a.H, I = a.I, T = a.T, TOPK = a.TOPK, TCAP = a.TCAP;
  const int RCAP = a.ret_cap;
  const int MS = meta_ints(EL);
  const int MS_LSA = meta_ints_lsa(EL);
  const int act_stride = kIsFp8 ? H : (H >> 1);
  const int inter_stride = kIsFp8 ? I : (I >> 1);
  const int RX = int(kIsFp8 ? disp_row_bytes_fp8(H) : disp_row_bytes_fp4(H));
  const int R_RET = int(ret_row_bytes(H));
  const int SC_BYTES = int(ret_scale_bytes(H));
  const int Q_BYTES_FP6 = (H * 3) >> 2;
  const int SC_BYTES_FP6 = (((H >> 5) * 2) + 15) & ~15;
  const int R_RET_USE = kRetFp6 ? (Q_BYTES_FP6 + SC_BYTES_FP6) : R_RET;
  const int MAX_R_DST = TCAP * TOPK;
  const uint32_t gin_mask = a.gin_mask;
  const uint32_t all_rem_mask = ((1u << W) - 1u) & ~(1u << a.rank);
  const bool has_lsa_peer = ((all_rem_mask & ~gin_mask) != 0u);

  if (tid == 0) {
    prefetch_tmap(&a.w1_tmap);
    prefetch_tmap(&a.w2_tmap);
    prefetch_tmap(&a.x_tmap);
    prefetch_tmap(&a.inter_tmap);
#pragma unroll
    for (int st = 0; st < G::kStages; ++st) {
      mbar_init(wfull + st * 8, 1 + 32);
      mbar_init(wempty + st * 8, kTmaMathWarps);
    }
    mbar_init(task_full + 0, 1);
    mbar_init(task_full + 8, 1);
    mbar_init(task_free + 0, kTmaMathWarps);
    mbar_init(task_free + 8, kTmaMathWarps);
    mbar_init(epi_full, kTmaMathWarps * 32);
    mbar_init(epi_free, kTmaEpiWarps * 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    s_epoch = a.ctrl->epoch + 1;
    s_err_entry = ld_acq_gpu_i32(&a.ctrl->err_count);
    int cg = 0, nc = 0;
    if constexpr (kHasGin) {
      cg = 1;
      if (W > 1) {
        if (a.comm_per_gin == 0) {
          cg = 1;
          nc = __popc(gin_mask) + 1;
        } else {
          cg = (a.n_gin_ctx >= 2 && (a.comm_per_gin >= 2 || __popc(gin_mask) > 5)) ? 2 : 1;
          nc = cg;
        }
      }
    }
    s_scal[13] = cg;
    s_scal[14] = nc;
    {
      const uint32_t lsa_rem_m = all_rem_mask & ~gin_mask;
      const int nl = __popc(lsa_rem_m);
      const uint32_t sock_m = (W == 8) ? ((a.rank < 4) ? 0x0Fu : 0xF0u) : 0xFFu;
      const int n_intra = __popc(lsa_rem_m & sock_m);
      const bool use_7p = (nl >= 1) && (a.p2p_gate == 9 || a.p2p_gate == 10 ||
                                        (a.p2p_gate == -1 && W >= 8 && nl >= 3 && T >= 256));
      const bool use_wv =
          use_7p && (a.p2p_gate == 10) && (W == 8) && (n_intra > 0) && (n_intra < nl);
      const bool use_dg =
          (nl >= 1) && (use_7p || (T >= 512 && (a.p2p_gate == 1 || a.p2p_gate == 2)));
      int p2p_fl = 0;
      if (use_7p) p2p_fl |= 1;
      if (use_wv) p2p_fl |= 2;
      if (use_dg) p2p_fl |= 4;
      s_scal[15] = p2p_fl;
      s_scal[16] = nl;
      s_scal[17] = n_intra;
    }
    if (bid == 0 && a.record_ts) a.ctrl->ts[0] = gtime();
  }
  __syncthreads();
  const int c_gin = s_scal[13];
  const int n_comm_ctas = s_scal[14];
  const int epoch = s_epoch;
  int* const meta_out = reinterpret_cast<int*>(a.sym_local + a.off.meta_out);
  const size_t db_slot = (a.zero_barrier != 0) ? size_t(epoch & 1) : 0u;
  const size_t off_stab2_in = a.off.stab2_in + db_slot * a.off.stab2_in_stride;
  const size_t off_disp_in = a.off.disp_in + db_slot * a.off.disp_in_stride;
  const size_t off_ret_in = a.off.ret_in + db_slot * a.off.ret_in_stride;
  const size_t off_ret_idx_in = a.off.ret_idx_in + db_slot * a.off.ret_idx_in_stride;
  const size_t off_lsa_disp_prog = a.off.lsa_disp_prog + db_slot * a.off.lsa_disp_prog_stride;
  int* const meta_in = reinterpret_cast<int*>(a.sym_local + a.off.meta_in);
  uint2* const stab2_out = reinterpret_cast<uint2*>(a.sym_local + a.off.stab2_out);
  uint2* const stab2_in = reinterpret_cast<uint2*>(a.sym_local + off_stab2_in);
  uint8_t* const disp_out = a.sym_local + a.off.disp_out;
  uint8_t* const disp_in = a.sym_local + off_disp_in;
  uint8_t* const ret_pack_out = a.sym_local + a.off.ret_pack_out;
  uint8_t* const ret_in = a.sym_local + off_ret_in;
  uint16_t* const ret_idx_out = reinterpret_cast<uint16_t*>(a.sym_local + a.off.ret_idx_out);
  uint16_t* const ret_idx_in = reinterpret_cast<uint16_t*>(a.sym_local + off_ret_idx_in);
  int* const lsa_meta_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_meta_flag);
  uint64_t* const lsa_disp_prog = reinterpret_cast<uint64_t*>(a.sym_local + off_lsa_disp_prog);
  int* const lsa_ret_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_ret_flag);
  const int my_proto = proto_sig_v10(5, 0, int(kAct), H >> 8, TOPK, EL);
  const int gin_mhalf = (epoch & 1) * W * MS_LSA;
  const int64_t we64 = int64_t(W * EL);

  // ===============================================================================================
  // PHASE 1: Parallel Multi-CTA (W * p1_P) tail CTAs build meta + stab2 + u_tok_map (identity ord)
  // ===============================================================================================
  {
    const int p1_P =
        (T >= 256) ? min(kP1MaxP, max(1, (ncta - n_comm_ctas - 1 - 2 * max(0, W - 1)) / max(1, W)))
                   : 1;
    const int p1_idx = ncta - 1 - bid;
    if (p1_idx >= 0 && p1_idx < W * p1_P) {
      const int d = p1_idx / p1_P;
      const int sub = p1_idx - d * p1_P;
      const int t0 = (sub * T) / p1_P;
      const int t1 = ((sub + 1) * T) / p1_P;
      const int ntk_sub = t1 - t0;
      const bool cache_tok = (ntk_sub <= 512);
      const bool d_is_gin = (d != a.rank) && (((gin_mask >> d) & 1u) != 0u);
      const bool track_ls = kHasGin && (d != a.rank);

      int* const s_el_cnt = reinterpret_cast<int*>(dyn);
      int* const s_u_cnt = s_el_cnt + kMaxEl;
      int* const s_ls_cnt = s_u_cnt + kMaxEl;
      int* const s_el_cur = s_ls_cnt + kMaxEl;
      int* const s_u_cur = s_el_cur + kMaxEl;
      int* const s_ls_cur = s_u_cur + kMaxEl;
      int16_t* const s_ids = reinterpret_cast<int16_t*>(dyn + 4096);
      uint32_t* const s_w = reinterpret_cast<uint32_t*>(dyn + 12288);

      int* const p1_sub_el = a.p1_scratch + (size_t(d) * kP1MaxP) * kMaxEl;
      int* const p1_sub_u = a.p1_scratch + (size_t(kMaxWorld + d) * kP1MaxP) * kMaxEl;
      int* const p1_sub_r = a.p1_scratch + (size_t(2 * kMaxWorld + d) * kP1MaxP) * kMaxEl;
      int* const mo = (d == a.rank)
                          ? (meta_in + gin_mhalf + size_t(a.rank) * MS)
                          : (d_is_gin ? (meta_out + size_t(d) * MS)
                                      : (reinterpret_cast<int*>(a.peer_lsa[d] + a.off.meta_in) +
                                         gin_mhalf + size_t(a.rank) * MS));
      uint2* const st_dst =
          (d == a.rank) ? (stab2_in + size_t(a.rank) * MAX_R_DST)
                        : (d_is_gin ? (stab2_out + size_t(d) * MAX_R_DST)
                                    : (reinterpret_cast<uint2*>(a.peer_lsa[d] + off_stab2_in) +
                                       size_t(a.rank) * MAX_R_DST));

      for (int u = tid; u < EL; u += kTmaThreads) {
        s_el_cnt[u] = s_u_cnt[u] = s_ls_cnt[u] = 0;
      }
      __syncthreads();

      // Step 1: Count per-expert, fs, and ls histograms (caching deduplicated loc & w in SMEM)
      if (cache_tok) {
        const int ntot = ntk_sub * TOPK;
        const int64_t* const g_ids = a.topk_ids + size_t(t0) * TOPK;
        const uint32_t* const g_w = reinterpret_cast<const uint32_t*>(a.topk_w + size_t(t0) * TOPK);
        for (int u = tid; u < ntot; u += kTmaThreads) {
          s_ids[u] = static_cast<int16_t>(map_eid(a, g_ids[u], we64));
          s_w[u] = g_w[u];
        }
        __syncthreads();
        for (int j = tid; j < ntk_sub; j += kTmaThreads) {
          int16_t* const tid_p = s_ids + j * TOPK;
          int er[kMaxTopk];
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            int e = (k < TOPK) ? int(tid_p[k]) : -1;
            if (e >= 0) {
#pragma unroll
              for (int m = 0; m < k; ++m)
                if (er[m] == e) e = -1;
            }
            er[k] = e;
          }
          int fs = EL;
          int ls = -1;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            const int e = er[k];
            int loc = -1;
            if (e >= 0 && e / EL == d) {
              loc = e - d * EL;
              atomic_add_smem_agg(s_el_cnt, loc);
              fs = min(fs, loc);
              ls = max(ls, loc);
            }
            if (k < TOPK) tid_p[k] = static_cast<int16_t>(loc);
          }
          if (fs < EL) {
            atomic_add_smem_agg(s_u_cnt, fs);
            if (track_ls) atomic_add_smem_agg(s_ls_cnt, ls);
          }
        }
        __syncthreads();
      } else {
        constexpr int kTileT0 = 384;
        for (int tbase = t0; tbase < t1; tbase += kTileT0) {
          const int ntk = min(kTileT0, t1 - tbase);
          const int ntot = ntk * TOPK;
          const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
          for (int u = tid; u < ntot; u += kTmaThreads) {
            s_ids[u] = static_cast<int16_t>(map_eid(a, g_ids[u], we64));
          }
          __syncthreads();
          if (tid < ntk) {
            const int16_t* const tid_p = s_ids + tid * TOPK;
            int er[kMaxTopk];
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              int e = (k < TOPK) ? int(tid_p[k]) : -1;
              if (e >= 0) {
#pragma unroll
                for (int m = 0; m < k; ++m)
                  if (er[m] == e) e = -1;
              }
              er[k] = e;
            }
            int fs = EL;
            int ls = -1;
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              const int e = er[k];
              if (e >= 0 && e / EL == d) {
                const int loc = e - d * EL;
                atomic_add_smem_agg(s_el_cnt, loc);
                fs = min(fs, loc);
                ls = max(ls, loc);
              }
            }
            if (fs < EL) {
              atomic_add_smem_agg(s_u_cnt, fs);
              if (track_ls) atomic_add_smem_agg(s_ls_cnt, ls);
            }
          }
          __syncthreads();
        }
      }

      // Step 2: Single-barrier prefix sums across p1_P CTAs and EL experts
      if (p1_P == 1) {
        if (warp == 0) {
          int r_run = 0, u_run = 0, ls_run = 0;
          for (int base = 0; base < EL; base += 32) {
            const int el = base + lane;
            const int c = (el < EL) ? s_el_cnt[el] : 0;
            const int u = (el < EL) ? s_u_cnt[el] : 0;
            const int l = (el < EL) ? s_ls_cnt[el] : 0;
            int ic = c, iu = u, il = l;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int yc = __shfl_up_sync(0xffffffffu, ic, o);
              const int yu = __shfl_up_sync(0xffffffffu, iu, o);
              const int yl = __shfl_up_sync(0xffffffffu, il, o);
              if (lane >= o) {
                ic += yc;
                iu += yu;
                il += yl;
              }
            }
            if (el < EL) {
              mo[el] = c;
              s_el_cur[el] = r_run + ic - c;
              s_u_cur[el] = u_run + iu - u;
              s_ls_cur[el] = ls_run + il - l;
            }
            r_run += __shfl_sync(0xffffffffu, ic, 31);
            u_run += __shfl_sync(0xffffffffu, iu, 31);
            ls_run += __shfl_sync(0xffffffffu, il, 31);
          }
          if (lane == 0) {
            mo[EL] = u_run;
            mo[EL + 1] = r_run;
            mo[EL + 2] = T;
            mo[EL + 3] = my_proto;
            a.ctrl->g_peer_u_tot[d] = u_run;
            a.ctrl->g_peer_r_tot[d] = r_run;
          }
        }
        __syncthreads();
      } else {
        for (int u = tid; u < EL; u += kTmaThreads) {
          p1_sub_el[sub * kMaxEl + u] = s_el_cnt[u];
          p1_sub_u[sub * kMaxEl + u] = s_u_cnt[u];
          if (track_ls) p1_sub_r[sub * kMaxEl + u] = s_ls_cnt[u];
        }
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
          s_scal[15] = (atom_add_acq_rel_gpu(&a.ctrl->p1_bar0[d], 1) == p1_P - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_scal[15] != 0) {
          if (tid == 0) a.ctrl->p1_bar0[d] = 0;
          for (int e = tid; e < EL; e += kTmaThreads) {
            int se = 0, su = 0, sr = 0;
            for (int s = 0; s < p1_P; ++s) {
              const int ce = p1_sub_el[s * kMaxEl + e];
              p1_sub_el[s * kMaxEl + e] = se;
              se += ce;
              const int cu = p1_sub_u[s * kMaxEl + e];
              p1_sub_u[s * kMaxEl + e] = su;
              su += cu;
              if (track_ls) {
                const int cr = p1_sub_r[s * kMaxEl + e];
                p1_sub_r[s * kMaxEl + e] = sr;
                sr += cr;
              }
            }
            s_el_cnt[e] = se;
            s_u_cnt[e] = su;
            s_ls_cnt[e] = sr;
            mo[e] = se;
          }
          __syncthreads();
          if (warp == 0) {
            int r_run = 0, u_run = 0, ls_run = 0;
            for (int base = 0; base < EL; base += 32) {
              const int el = base + lane;
              const int c = (el < EL) ? s_el_cnt[el] : 0;
              const int u = (el < EL) ? s_u_cnt[el] : 0;
              const int l = (el < EL) ? s_ls_cnt[el] : 0;
              int ic = c, iu = u, il = l;
#pragma unroll
              for (int o = 1; o < 32; o <<= 1) {
                const int yc = __shfl_up_sync(0xffffffffu, ic, o);
                const int yu = __shfl_up_sync(0xffffffffu, iu, o);
                const int yl = __shfl_up_sync(0xffffffffu, il, o);
                if (lane >= o) {
                  ic += yc;
                  iu += yu;
                  il += yl;
                }
              }
              if (el < EL) {
                s_el_cur[el] = r_run + ic - c;
                s_u_cur[el] = u_run + iu - u;
                s_ls_cur[el] = ls_run + il - l;
              }
              r_run += __shfl_sync(0xffffffffu, ic, 31);
              u_run += __shfl_sync(0xffffffffu, iu, 31);
              ls_run += __shfl_sync(0xffffffffu, il, 31);
            }
            if (lane == 0) {
              mo[EL] = u_run;
              mo[EL + 1] = r_run;
              mo[EL + 2] = T;
              mo[EL + 3] = my_proto;
              a.ctrl->g_peer_u_tot[d] = u_run;
              a.ctrl->g_peer_r_tot[d] = r_run;
            }
          }
          __syncthreads();
          for (int e = tid; e < EL; e += kTmaThreads) {
            const int be = s_el_cur[e];
            const int bu = s_u_cur[e];
            const int bl = s_ls_cur[e];
            for (int s = 0; s < p1_P; ++s) {
              p1_sub_el[s * kMaxEl + e] += be;
              p1_sub_u[s * kMaxEl + e] += bu;
              if (track_ls) p1_sub_r[s * kMaxEl + e] += bl;
            }
          }
          if (d == a.rank)
            fence_acq_rel_gpu();
          else
            fence_acq_rel_sys();
          __syncthreads();
          if (tid == 0) st_rel_gpu_i32(&a.ctrl->p1_step1[d], epoch);
        } else {
          if (tid == 0) wait_ge_i32(&a.ctrl->p1_step1[d], epoch, false);
          __syncthreads();
        }
        for (int u = tid; u < EL; u += kTmaThreads) {
          s_el_cur[u] = p1_sub_el[sub * kMaxEl + u];
          s_u_cur[u] = p1_sub_u[sub * kMaxEl + u];
          if (track_ls) s_ls_cur[u] = p1_sub_r[sub * kMaxEl + u];
        }
        __syncthreads();
      }

      // Step 3: Scatter u_tok_map, tok_u_slot, and stab2 in parallel across p1_P CTAs
      uint16_t* const tok_u_slot = reinterpret_cast<uint16_t*>(a.ret_stage);
      if (cache_tok) {
        for (int j = tid; j < ntk_sub; j += kTmaThreads) {
          const int t = t0 + j;
          const int16_t* const tid_p = s_ids + j * TOPK;
          const uint32_t* const tw_p = s_w + j * TOPK;
          int fs = EL;
          int ls = -1;
          int hit_cnt = 0;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            if (k < TOPK) {
              const int loc = int(tid_p[k]);
              if (loc >= 0) {
                fs = min(fs, loc);
                ls = max(ls, loc);
                ++hit_cnt;
              }
            }
          }
          if (hit_cnt > 0) {
            const int u_idx = atomic_inc_smem_agg(s_u_cur, fs);
            int u_ret = u_idx;
            if (d != a.rank) {
              a.u_tok_map[size_t(d) * TCAP + u_idx] = uint16_t(t);
              if constexpr (kHasGin) {
                u_ret = atomic_inc_smem_agg(s_ls_cur, ls);
                tok_u_slot[size_t(t) * 8 + d] = uint16_t(u_ret);
              }
            }
            const uint32_t u_field = (d == a.rank) ? uint32_t(t) : uint32_t(u_idx);
            const uint32_t meta = (uint32_t(t) << 19) | (u_field << 6) | uint32_t(hit_cnt);
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              if (k < TOPK) {
                const int loc = int(tid_p[k]);
                if (loc >= 0) {
                  const int rpos = atomic_inc_smem_agg(s_el_cur, loc);
                  uint32_t w_pack = tw_p[k];
                  if constexpr (kHasGin) {
                    if (d != a.rank) {
                      const uint16_t wb16 =
                          __bfloat16_as_ushort(__float2bfloat16_rn(__uint_as_float(tw_p[k])));
                      w_pack = (uint32_t(wb16) << 16) | uint32_t(u_ret);
                    }
                  }
                  st_dst[rpos] = make_uint2(meta, w_pack);
                }
              }
            }
          } else {
            if constexpr (kHasGin) {
              if (d != a.rank) tok_u_slot[size_t(t) * 8 + d] = 0xFFFFu;
            }
          }
        }
        __syncthreads();
      } else {
        constexpr int kTileT1 = 384;
        for (int tbase = t0; tbase < t1; tbase += kTileT1) {
          const int ntk = min(kTileT1, t1 - tbase);
          const int ntot = ntk * TOPK;
          const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
          const uint32_t* const g_w =
              reinterpret_cast<const uint32_t*>(a.topk_w + size_t(tbase) * TOPK);
          for (int u = tid; u < ntot; u += kTmaThreads) {
            s_ids[u] = static_cast<int16_t>(map_eid(a, g_ids[u], we64));
            s_w[u] = g_w[u];
          }
          __syncthreads();
          if (tid < ntk) {
            const int t = tbase + tid;
            const int16_t* const tid_p = s_ids + tid * TOPK;
            const uint32_t* const tw_p = s_w + tid * TOPK;
            int er[kMaxTopk];
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              int e = (k < TOPK) ? int(tid_p[k]) : -1;
              if (e >= 0) {
#pragma unroll
                for (int m = 0; m < k; ++m)
                  if (er[m] == e) e = -1;
              }
              er[k] = e;
            }
            int fs = EL;
            int ls = -1;
            int hit_cnt = 0;
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              const int e = er[k];
              if (e >= 0 && e / EL == d) {
                const int loc = e - d * EL;
                fs = min(fs, loc);
                ls = max(ls, loc);
                ++hit_cnt;
              }
            }
            if (hit_cnt > 0) {
              const int u_idx = atomic_inc_smem_agg(s_u_cur, fs);
              int u_ret = u_idx;
              if (d != a.rank) {
                a.u_tok_map[size_t(d) * TCAP + u_idx] = uint16_t(t);
                if constexpr (kHasGin) {
                  u_ret = atomic_inc_smem_agg(s_ls_cur, ls);
                  tok_u_slot[size_t(t) * 8 + d] = uint16_t(u_ret);
                }
              }
              const uint32_t u_field = (d == a.rank) ? uint32_t(t) : uint32_t(u_idx);
              const uint32_t meta = (uint32_t(t) << 19) | (u_field << 6) | uint32_t(hit_cnt);
#pragma unroll
              for (int k = 0; k < kMaxTopk; ++k) {
                const int e = er[k];
                if (e >= 0 && e / EL == d) {
                  const int loc = e - d * EL;
                  const int rpos = atomic_inc_smem_agg(s_el_cur, loc);
                  uint32_t w_pack = tw_p[k];
                  if constexpr (kHasGin) {
                    if (d != a.rank) {
                      const uint16_t wb16 =
                          __bfloat16_as_ushort(__float2bfloat16_rn(__uint_as_float(tw_p[k])));
                      w_pack = (uint32_t(wb16) << 16) | uint32_t(u_ret);
                    }
                  }
                  st_dst[rpos] = make_uint2(meta, w_pack);
                }
              }
            } else {
              if constexpr (kHasGin) {
                if (d != a.rank) tok_u_slot[size_t(t) * 8 + d] = 0xFFFFu;
              }
            }
          }
          __syncthreads();
        }
      }
      if (d == a.rank) {
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
          if (p1_P == 1 || atom_add_acq_rel_gpu(&a.ctrl->p1_bar1[d], 1) == p1_P - 1) {
            if (p1_P > 1) a.ctrl->p1_bar1[d] = 0;
            st_rel_gpu_i32(&a.ctrl->local_meta_flag, epoch);
            if (a.record_ts) a.ctrl->ts[1] = gtime();
          }
        }
      } else {
        fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) {
          if (p1_P == 1 || atom_add_acq_rel_gpu(&a.ctrl->p1_bar1[d], 1) == p1_P - 1) {
            if (p1_P > 1) a.ctrl->p1_bar1[d] = 0;
            if (!d_is_gin) {
              int* pf = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.lsa_meta_flag);
              st_rel_sys_i32(pf + a.rank, epoch);
            }
            st_rel_gpu_i32(&a.ctrl->route_ready[d], epoch);
          }
        }
      }
      __syncthreads();
    }
  }

  // ===============================================================================================
  // PHASE 2 / 3 / 4: GIN Comm CTAs || Pack -> Scatter -> 12-Warp Warp-Specialized GEMM
  // ===============================================================================================
  if (kHasGin && bid < n_comm_ctas) {
    if constexpr (kHasGin) {
      const bool per_peer_comm = (a.comm_per_gin == 0);
      const int sub_c = per_peer_comm ? 0 : bid;
      int comm_peer_d = -1;
      if (per_peer_comm) {
        int n_gp = 0;
        for (int dd = 0; dd < W; ++dd) {
          if (dd != a.rank && ((gin_mask >> dd) & 1u) != 0u) {
            if (bid == n_gp) comm_peer_d = dd;
            ++n_gp;
          }
        }
      }
      const bool is_sender_w = per_peer_comm ? (comm_peer_d >= 0 && warp == 0) : (warp < W);
      const int sender_d = per_peer_comm ? comm_peer_d : warp;
      const bool is_waiter_w =
          per_peer_comm ? (comm_peer_d < 0 && warp == 0) : (bid == 0 && warp == 8);
      if (is_sender_w) {
        const int d = sender_d;
        if (d != a.rank && ((gin_mask >> d) & 1u) != 0u && lane == 0) {
          auto put_disp_prog = [&](auto& gin_d, const ncclTeam& wt, int peer, int u0, int u1,
                                   ncclGinSignal_t sig, uint64_t add_u, bool attach_sig) {
            constexpr size_t kMaxChunk = 128u * 1024u;
            const size_t total = size_t(u1 - u0) * RX;
            const size_t dst_base = off_disp_in + (size_t(a.rank) * TCAP + u0) * RX;
            const size_t src_base = a.off.disp_out + (size_t(peer) * TCAP + u0) * RX;
            for (size_t off = 0; off < total; off += kMaxChunk) {
              const size_t len = min(kMaxChunk, total - off);
              if (!attach_sig || off + len < total) {
                gin_d.put(wt, peer, a.win, dst_base + off, a.win, src_base + off, len,
                          ncclGin_None{}, ncclGin_None{}, ncclCoopThread(), ncclGin_None{},
                          cuda::thread_scope_thread, cuda::thread_scope_device);
              } else {
                gin_d.put(wt, peer, a.win, dst_base + off, a.win, src_base + off, len,
                          ncclGin_StrongSignalAdd{sig, add_u}, ncclGin_None{}, ncclCoopThread(),
                          ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
              }
            }
          };
          const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
          const int ret_ctx =
              (c_gin >= 2 && a.n_gin_ctx > 1 + sub_c) ? (1 + sub_c) : ((a.n_gin_ctx > 1) ? 1 : 0);
          int ok_w = 1;
          ncclGinRequest_t req_f{};
          ncclGinRequest_t req_d_f{};
          bool disp_flush_issued = false;
          if (sub_c == 0) {
            if (!wait_ge_i32(&a.ctrl->route_ready[d], epoch, false)) ok_w = 0;
            if (ok_w) {
              ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                                  NCCL_GIN_RESOURCE_SHARING_THREAD};
              const int r_tot = a.ctrl->g_peer_r_tot[d];
              if (r_tot > 0) {
                gin_d.put(wt, d, a.win,
                          a.off.meta_in + (size_t(gin_mhalf) + size_t(a.rank) * MS) * sizeof(int),
                          a.win, a.off.meta_out + size_t(d) * MS * sizeof(int),
                          size_t(MS) * sizeof(int), ncclGin_None{}, ncclGin_None{},
                          ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                          cuda::thread_scope_device, ncclGinOptFlagsAggregateRequests);
                constexpr size_t kMaxStabChunk = 128u * 1024u;
                const size_t st_total = size_t(r_tot) * sizeof(uint2);
                const size_t st_dst = off_stab2_in + size_t(a.rank) * MAX_R_DST * sizeof(uint2);
                const size_t st_src = a.off.stab2_out + size_t(d) * MAX_R_DST * sizeof(uint2);
                for (size_t off = 0; off < st_total; off += kMaxStabChunk) {
                  const size_t len = min(kMaxStabChunk, st_total - off);
                  if (off + len < st_total) {
                    gin_d.put(wt, d, a.win, st_dst + off, a.win, st_src + off, len, ncclGin_None{},
                              ncclGin_None{}, ncclCoopThread(), ncclGin_None{},
                              cuda::thread_scope_thread, cuda::thread_scope_device);
                  } else {
                    gin_d.put(wt, d, a.win, st_dst + off, a.win, st_src + off, len,
                              ncclGin_StrongSignalAdd{sig_meta(a.rank, W), 1ull}, ncclGin_None{},
                              ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                              cuda::thread_scope_device);
                  }
                }
              } else {
                gin_d.put(wt, d, a.win,
                          a.off.meta_in + (size_t(gin_mhalf) + size_t(a.rank) * MS) * sizeof(int),
                          a.win, a.off.meta_out + size_t(d) * MS * sizeof(int),
                          size_t(MS) * sizeof(int),
                          ncclGin_StrongSignalAdd{sig_meta(a.rank, W), 1ull}, ncclGin_None{},
                          ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                          cuda::thread_scope_device);
              }
              const int u_tot = a.ctrl->g_peer_u_tot[d];
              const int dpace = eff_disp_pace(a, kHasGin, kIsFp8);
              const bool pace_disp = (dpace == 1 || dpace == 3)
                                         ? false
                                         : ((dpace == 2) ? true : (r_tot * W * 2 > T * TOPK * 3));
              const int u_step_raw = max(64, ((u_tot + 7) / 8 + 63) & ~63);
              const int u_step_cap =
                  (dpace == 2 || dpace == 3) ? (kIsFp8 ? 64 : 128) : (kIsFp8 ? 128 : 256);
              const int u_step =
                  (pace_disp || dpace == 3) ? min(u_step_cap, u_step_raw) : u_step_raw;
              int u_sent = 0;
              bool has_disp_pace = false;
              ncclGinRequest_t req_pace{};
              const uint64_t t0_d = gtime();
              while (u_sent < u_tot && ok_w) {
                const int u_rdy = ld_acq_gpu_i32(&a.ctrl->disp_pack_prog[d]);
                if (u_rdy > u_sent) {
                  const int cap = (u_sent == 0) ? 64 : u_step;
                  const int u_next = min(u_rdy, min(u_tot, u_sent + cap));
                  fence_acq_rel_sys();
                  put_disp_prog(gin_d, wt, d, u_sent, u_next, sig_disp_u(a.rank, W),
                                uint64_t(u_next - u_sent), true);
                  u_sent = u_next;
                  if (pace_disp && u_sent < u_tot) {
                    if (has_disp_pace) {
                      gin_d.wait(req_pace, ncclCoopThread(), ncclGin_None{},
                                 cuda::memory_order_acquire);
                    }
                    gin_d.flushAsync(wt, uint32_t(d), &req_pace, ncclCoopThread());
                    has_disp_pace = true;
                  }
                } else {
                  if (gtime() - t0_d > kSpinNs) {
                    ok_w = 0;
                    atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                    atomicAdd(&a.ctrl->err_count, 1);
                  } else {
                    asm volatile("nanosleep.u32 32;");
                  }
                }
              }
              if (has_disp_pace) {
                gin_d.wait(req_pace, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
              }
              if (ok_w && ret_ctx != 0) {
                gin_d.flushAsync(wt, uint32_t(d), &req_d_f, ncclCoopThread());
                disp_flush_issued = true;
              }
            }
          }
          if (ok_w) {
            if (!wait_ge_i32(&a.ctrl->gmap_ready, epoch, false) || a.ctrl->gmap_err == epoch)
              ok_w = 0;
          }
          ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r{*a.dev_comm, ret_ctx,
                                                              NCCL_GIN_RESOURCE_SHARING_THREAD};
          bool sent_ret_sig = false;
          if (ok_w) {
            const int expect_ret = a.gmap->expect_ret[d];
            const int rpace = eff_ret_pace(a, kHasGin, kIsFp8);
            const bool is_skewed_ret = (a.gmap->is_skewed != 0);
            const int ret_shift = calc_ret_shift(expect_ret, rpace, is_skewed_ret);
            const int ret_chk = 1 << ret_shift;
            const int n_chks = (expect_ret + ret_chk - 1) >> ret_shift;
            const uint64_t* const ring = a.g_ret_ring + size_t(d) * TCAP;
            const uint64_t t0 = gtime();
            const size_t max_ret_chunk = (rpace == 3) ? (64u * 1024u) : (128u * 1024u);
            const bool do_ret_ecn = (rpace == 1 || rpace == 3)
                                        ? true
                                        : ((rpace == 4 || rpace == 5 || rpace == 6 || rpace == 7 ||
                                            rpace == 11 || rpace == 15)
                                               ? (is_skewed_ret || expect_ret >= 256)
                                               : false);
            const size_t pace_bytes =
                (rpace == 3 || rpace == 4)
                    ? 131072u
                    : ((rpace == 1 || rpace == 7 || rpace == 11 || rpace == 15)
                           ? 524288u
                           : ((rpace == 6) ? 1048576u : ((rpace == 5) ? 393216u : 262144u)));
            size_t bytes_since_flush = 0;
            bool has_pace_req = false;
            while (ok_w) {
              const int qi = atomicAdd(&a.ctrl->g_ret_tail[d], 1);
              if (qi >= n_chks) break;
              uint64_t entry = 0ull;
              while (true) {
                entry = ld_acq_gpu_u64(ring + qi);
                if (uint32_t(entry >> 32) == uint32_t(epoch)) break;
                if (gtime() - t0 > kSpinNs) {
                  ok_w = 0;
                  atomicCAS(&a.ctrl->err_code, 0, kErrRingWait);
                  atomicAdd(&a.ctrl->err_count, 1);
                  break;
                }
                asm volatile("nanosleep.u32 32;");
              }
              if (!ok_w) break;
              const int chk = int(entry & 0xFFFFu);
              const int r0_c = chk << ret_shift;
              const int nb = min(ret_chk, expect_ret - r0_c);
              fence_acq_rel_sys();
              const size_t dst_off = off_ret_in + (size_t(a.rank) * TCAP + r0_c) * R_RET_USE;
              const size_t src_off = a.off.ret_pack_out + (size_t(d) * TCAP + r0_c) * R_RET_USE;
              const size_t ret_total = size_t(nb) * R_RET_USE;
              const bool attach_ret_sig = (c_gin == 1 && qi + 1 == n_chks);
              for (size_t off = 0; off < ret_total; off += max_ret_chunk) {
                const size_t len = min(max_ret_chunk, ret_total - off);
                if (attach_ret_sig && off + len >= ret_total) {
                  gin_r.put(wt, d, a.win, dst_off + off, a.win, src_off + off, len,
                            ncclGin_StrongSignalAdd{sig_ret(a.rank, W), 1ull}, ncclGin_None{},
                            ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                            cuda::thread_scope_device);
                  sent_ret_sig = true;
                } else {
                  gin_r.put(wt, d, a.win, dst_off + off, a.win, src_off + off, len, ncclGin_None{},
                            ncclGin_None{}, ncclCoopThread(), ncclGin_None{},
                            cuda::thread_scope_thread, cuda::thread_scope_device);
                }
              }
              if (do_ret_ecn) {
                bytes_since_flush += ret_total;
                if ((qi + 1 < n_chks) && bytes_since_flush >= pace_bytes) {
                  if (has_pace_req) {
                    gin_r.wait(req_f, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
                  }
                  gin_r.flushAsync(wt, uint32_t(d), &req_f, ncclCoopThread());
                  has_pace_req = true;
                  bytes_since_flush = 0;
                }
              }
            }
            if (has_pace_req) {
              gin_r.wait(req_f, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
            }
          }
          if (ok_w && !sent_ret_sig) {
            gin_r.signal(wt, d, ncclGin_StrongSignalAdd{sig_ret(a.rank, W), 1ull}, ncclCoopThread(),
                         ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
          }
          gin_r.flushAsync(wt, uint32_t(d), &req_f, ncclCoopThread());
          gin_r.wait(req_f, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
          if (sub_c == 0) {
            ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                                NCCL_GIN_RESOURCE_SHARING_THREAD};
            if (!disp_flush_issued) {
              gin_d.flushAsync(wt, uint32_t(d), &req_d_f, ncclCoopThread());
            }
            gin_d.wait(req_d_f, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
          }
        }
      } else if (is_waiter_w) {
        ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                            NCCL_GIN_RESOURCE_SHARING_THREAD};
        const int ret_ctx0 = (a.n_gin_ctx > 1) ? 1 : 0;
        const int ret_ctx1 = (a.n_gin_ctx > 2) ? 2 : ret_ctx0;
        ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r0{*a.dev_comm, ret_ctx0,
                                                             NCCL_GIN_RESOURCE_SHARING_THREAD};
        ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r1{*a.dev_comm, ret_ctx1,
                                                             NCCL_GIN_RESOURCE_SHARING_THREAD};
        const uint64_t t0 = gtime();
        int lane_ok = 1;
        if (lane < W) {
          const int w = lane;
          if (w == a.rank) {
            while (
                static_cast<int>(static_cast<unsigned>(ld_acq_gpu_i32(&a.ctrl->local_meta_flag)) -
                                 static_cast<unsigned>(epoch)) < 0) {
              if (gtime() - t0 > kSpinNs) {
                lane_ok = 0;
                break;
              }
            }
          } else if ((gin_mask >> w) & 1u) {
            const ncclGinSignal_t sg = sig_meta(w, W);
            const uint64_t target_sig = a.ctrl->gin_ep_prog[w] + 1ull;
            while (gin_d.readSignal(sg, 64, cuda::memory_order_acquire) < target_sig) {
              const uint64_t dt = gtime() - t0;
              if (dt > kSpinNs) {
                lane_ok = 0;
                break;
              }
              if (dt > 200000ull) asm volatile("nanosleep.u32 32;");
            }
          } else {
            if (!wait_ge_i32(lsa_meta_flag + w, epoch, true)) lane_ok = 0;
          }
        }
        int ok_i = __all_sync(0xffffffffu, lane_ok) ? 1 : 0;
        if (lane == 0) {
          if (ok_i) {
            if (a.record_ts) a.ctrl->ts[3] = gtime();
            st_rel_gpu_i32(&a.ctrl->disp_ready[0], epoch);
          } else {
            atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
            atomicAdd(&a.ctrl->err_count, 1);
            a.ctrl->gmap_err = epoch;
            st_rel_gpu_i32(&a.ctrl->disp_ready[0], epoch);
          }
        }
        ok_i = __shfl_sync(0xffffffffu, ok_i, 0);
        if (ok_i) {
          if (lane == 0) {
            if (!wait_ge_i32(&a.ctrl->gmap_ready, epoch, false) || a.ctrl->gmap_err == epoch)
              ok_i = 0;
          }
          ok_i = __shfl_sync(0xffffffffu, ok_i, 0);
        }
        uint32_t disp_pending = 0u;
        uint32_t ret_pending = ok_i ? gin_mask : 0u;
        int* const expect_u = reinterpret_cast<int*>(dyn + 8192);
        uint32_t* const last_u = reinterpret_cast<uint32_t*>(dyn + 8224);
        if (ok_i && lane == 0) {
          for (int w = 0; w < W; ++w) {
            expect_u[w] = a.gmap->expect_ret[w];
            last_u[w] = 0u;
            if ((gin_mask >> w) & 1u) {
              st_rel_gpu_u64(&a.ctrl->disp_u_ready[w], prog_val64(uint32_t(epoch), 0u));
              if (expect_u[w] > 0) disp_pending |= (1u << w);
            }
          }
        }
        disp_pending = __shfl_sync(0xffffffffu, disp_pending, 0);
        while ((disp_pending | ret_pending) && ok_i) {
          int ready_w = -1;
          int progressed = 0;
          if (lane == 0) {
            for (int w = 0; w < W; ++w) {
              if (!((disp_pending >> w) & 1u)) continue;
              const uint64_t cur64 =
                  gin_d.readSignal(sig_disp_u(w, W), 64, cuda::memory_order_acquire) -
                  a.ctrl->gin_disp_u_base[w];
              const uint32_t u_rdy = uint32_t(min(cur64, uint64_t(expect_u[w])));
              if (u_rdy > last_u[w]) {
                last_u[w] = u_rdy;
                st_rel_gpu_u64(&a.ctrl->disp_u_ready[w], prog_val64(uint32_t(epoch), u_rdy));
                progressed = 1;
                if (int(u_rdy) >= expect_u[w]) {
                  disp_pending &= ~(1u << w);
                  if (disp_pending == 0u && a.record_ts) a.ctrl->ts[4] = gtime();
                }
              }
            }
            for (int w = 0; w < W; ++w) {
              if (!((ret_pending >> w) & 1u)) continue;
              const uint64_t target_sig = a.ctrl->gin_ep[w] + 1ull;
              bool done_w =
                  (gin_r0.readSignal(sig_ret(w, W), 64, cuda::memory_order_acquire) >= target_sig);
              if (c_gin >= 2) {
                const uint64_t target_sig_r1 = a.ctrl->gin_ep_r1[w] + 1ull;
                done_w = done_w && (gin_r1.readSignal(sig_ret(w, W), 64,
                                                      cuda::memory_order_acquire) >= target_sig_r1);
              }
              if (done_w) {
                ready_w = w;
                progressed = 1;
                break;
              }
            }
            if (!progressed) {
              if (gtime() - t0 > kSpinNs) {
                ok_i = 0;
                atomicCAS(&a.ctrl->err_code, 0, disp_pending ? kErrDispWait : kErrRetWait);
                atomicAdd(&a.ctrl->err_count, 1);
              } else {
                asm volatile("nanosleep.u32 32;");
              }
            }
          }
          ready_w = __shfl_sync(0xffffffffu, ready_w, 0);
          ok_i = __shfl_sync(0xffffffffu, ok_i, 0);
          disp_pending = __shfl_sync(0xffffffffu, disp_pending, 0);
          if (ready_w >= 0) {
            if (lane == 0) st_rel_gpu_i32(&a.ctrl->ret_peer_ready[ready_w], epoch);
            ret_pending &= ~(1u << ready_w);
          }
        }
        if (ok_i && lane == 0 && a.record_ts) a.ctrl->ts[6] = gtime();
      }
      __syncthreads();
    }
  } else {
    // Progressive Pack CTAs (immediately rejoin Phase 4 when done!)
    const int p_per = ((!kHasGin && T >= 256) || T >= 1024) ? 2 : 1;
    const int n_pack_ctas = (W > 1) ? (p_per * (W - 1)) : 0;
    {
      const int pack_idx = bid - (n_comm_ctas + 1);
      if (pack_idx >= 0 && pack_idx < n_pack_ctas) {
        const int d = (a.rank + 1 + ((p_per == 2) ? (pack_idx >> 1) : pack_idx)) % W;
        const int sub_p = (p_per == 2) ? (pack_idx & 1) : 0;
        const bool d_is_gin = (((gin_mask >> d) & 1u) != 0u);
        if (tid == 0) s_ok = wait_ge_i32(&a.ctrl->route_ready[d], epoch, false) ? 1 : 0;
        __syncthreads();
        const bool d_is_cross = (W == 8) && ((d / 4) != (a.rank / 4));
        const bool d_is_intra = !d_is_cross;
        const bool do_7p = (!d_is_gin) && ((s_scal[15] & 1) != 0);
        const bool do_dg = (!d_is_gin) && ((s_scal[15] & 4) != 0);
        if (s_ok && do_7p) {
          if (tid == 0) {
            const int cap_p = (W >= 8) ? kMaxRankP2pPeers8G : 4;
            s_ok = p2p_peer_gate_acquire(a.ctrl, d, sub_p, epoch, cap_p, (s_scal[15] & 2) != 0,
                                         s_scal[17], d_is_cross)
                       ? 1
                       : 0;
          }
          __syncthreads();
        }
        if (s_ok) {
          const int u_tot = a.ctrl->g_peer_u_tot[d];
          constexpr int kUBlk = 64;
          const int n4_act = int(act_stride >> 4);
          const int n2_sf = H >> 8;
          const int pack_warps =
              d_is_gin ? kTmaTotalWarps
                       : max(1, min(kTmaTotalWarps, int(size_t(G::kWorkBytes) / size_t(RX))));
          const bool db_pack =
              (!d_is_gin) && (size_t(pack_warps) * 2 * size_t(RX) <= size_t(G::kWorkBytes));
          const size_t w_base_off = size_t(warp) * (db_pack ? (2 * size_t(RX)) : size_t(RX));
          const uint32_t tx_bytes = uint32_t((act_stride + size_t(H >> 5) + 15) & ~size_t(15));
          if (!d_is_gin && u_tot == 0 && sub_p == 0 && tid == 0) {
            uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[d] + off_lsa_disp_prog);
            st_rel_sys_u64(pp + a.rank, prog_val64(uint32_t(epoch), 0u));
          }
          for (int blk = sub_p; blk * kUBlk < u_tot; blk += p_per) {
            const int u0 = blk * kUBlk;
            const int u1 = min(u_tot, u0 + kUBlk);
            int b_slot = 0, b_fl = 0;
            if (warp < pack_warps) {
              for (int u = u0 + warp; u < u1; u += pack_warps) {
                const int t = int(a.u_tok_map[size_t(d) * TCAP + u]);
                const uint4* const src_act =
                    reinterpret_cast<const uint4*>(a.x_act + size_t(t) * act_stride);
                const uint2* const src_sf =
                    reinterpret_cast<const uint2*>(a.x_sf + size_t(t) * (H >> 5));
                if (d_is_gin) {
                  uint8_t* const dst_row = disp_out + (size_t(d) * TCAP + u) * RX;
                  uint4* const dst_act = reinterpret_cast<uint4*>(dst_row);
                  for (int j = lane; j < n4_act; j += 32) dst_act[j] = __ldg(src_act + j);
                  if (lane < n2_sf)
                    reinterpret_cast<uint2*>(dst_row + act_stride)[lane] = __ldg(src_sf + lane);
                } else {
                  if (db_pack) {
                    if (b_fl >= 2) {
                      if (lane == 0) {
                        asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                      }
                      __syncwarp();
                      b_fl = 1;
                    }
                  } else if (b_fl >= 1) {
                    if (lane == 0) {
                      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    }
                    __syncwarp();
                    b_fl = 0;
                  }
                  const size_t cur_off = w_base_off + (db_pack ? (size_t(b_slot) * RX) : 0u);
                  uint4* const s_act = reinterpret_cast<uint4*>(dyn + cur_off);
                  for (int j = lane; j < n4_act; j += 32) s_act[j] = __ldg(src_act + j);
                  if (lane < n2_sf)
                    reinterpret_cast<uint2*>(dyn + cur_off + act_stride)[lane] =
                        __ldg(src_sf + lane);
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  __syncwarp();
                  if (lane == 0) {
                    uint8_t* const dst_row =
                        a.peer_lsa[d] + off_disp_in + (size_t(a.rank) * TCAP + u) * RX;
                    bulk_s2g_1d(dst_row, sbase + uint32_t(cur_off), tx_bytes);
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  }
                  b_fl = db_pack ? min(b_fl + 1, 2) : 1;
                  if (db_pack) b_slot ^= 1;
                }
              }
            }
            if (!d_is_gin && b_fl > 0) {
              if (lane == 0) {
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              __syncwarp();
            }
            fence_acq_rel_sys();
            __syncthreads();
            if (tid == 0) {
              bool p_ok = true;
              if (p_per > 1 && blk > 0) p_ok = wait_ge_i32(&a.ctrl->disp_pack_prog[d], u0, false);
              if (p_ok) {
                if (!d_is_gin) {
                  uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[d] + off_lsa_disp_prog);
                  st_rel_sys_u64(pp + a.rank, prog_val64(uint32_t(epoch), uint32_t(u1)));
                  fence_acq_rel_sys();
                }
                st_rel_gpu_i32(&a.ctrl->disp_pack_prog[d], u1);
                if (u1 >= u_tot && pack_idx == 0 && a.record_ts) a.ctrl->ts[2] = gtime();
              }
            }
            __syncthreads();
          }
        }
        if ((do_7p || do_dg) && tid == 0) {
          if (atom_add_acq_rel_gpu(&a.ctrl->lsa_ret_done[d], 1) == p_per - 1) {
            if (s_ok && do_7p) p2p_peer_gate_release(a.ctrl, d_is_intra);
            if (do_dg && atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[0], 1) == s_scal[16] - 1) {
              st_rel_gpu_i32(&a.ctrl->p1d_ready, epoch);
            }
          }
        }
        __syncthreads();
      }
    }

    // Map Builder (bid == n_comm_ctas): chunks of kR=128 rows + ch_prefix for Dedicated Scatter!
    GinMap* const gmap = a.gmap;
    if (bid == n_comm_ctas) {
      if (tid == 0) {
        bool ok = true;
        if constexpr (!kHasGin) {
          for (int w = 0; w < W && ok; ++w) {
            if (w == a.rank) {
              if (!wait_ge_i32(&a.ctrl->local_meta_flag, epoch, false)) ok = false;
            } else {
              if (!wait_ge_i32(lsa_meta_flag + w, epoch, true)) ok = false;
            }
          }
          if (!ok) {
            atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
            atomicAdd(&a.ctrl->err_count, 1);
          } else if (a.record_ts) {
            a.ctrl->ts[3] = gtime();
          }
        } else {
          ok = wait_ge_i32(&a.ctrl->disp_ready[0], epoch, false);
          if (ok && a.ctrl->gmap_err == epoch) ok = false;
        }
        if (ok) {
          for (int w = 0; w < W; ++w) {
            const int* mi = meta_in + gin_mhalf + size_t(w) * MS;
            if (__ldcg(mi + EL + 3) != my_proto || __ldcg(mi + EL) > TCAP) {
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
        if (warp < W) {
          const int w = warp;
          const int* const mi = meta_in + gin_mhalf + size_t(w) * MS;
          if (lane == 0) {
            gmap->expect_ret[w] = __ldcg(mi + EL);
            gmap->expect_r[w] = __ldcg(mi + EL + 1);
          }
          int rb_run = 0;
          for (int base = 0; base < EL; base += 32) {
            const int el = base + lane;
            const int c = (el < EL) ? __ldcg(mi + el) : 0;
            int ic = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int y = __shfl_up_sync(0xffffffffu, ic, o);
              if (lane >= o) ic += y;
            }
            if (el < EL) {
              gmap->cnt[w][el] = c;
              gmap->el_r_base[w][el] = rb_run + ic - c;
            }
            rb_run += __shfl_sync(0xffffffffu, ic, 31);
          }
        }
        __syncthreads();
        int* const s_ne = reinterpret_cast<int*>(dyn);
        for (int el = tid; el < EL; el += kTmaThreads) {
          int sum = 0;
          for (int w = 0; w < W; ++w) sum += gmap->cnt[w][el];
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
          const int n_comp = max(1, ncta - n_comm_ctas);
          const int nblk1_m = (2 * I) / G::kM;
          if (lane == 0) {
            int k = 0;
            auto add_w = [&](int w) { gmap->w_ord[k++] = static_cast<unsigned char>(w); };
            auto add_gin = [&]() {
              for (int step = 1; step < W; ++step) {
                const int w = (a.rank + step) % W;
                if (((gin_mask >> w) & 1u) != 0u) add_w(w);
              }
            };
            auto add_lsa = [&]() {
              for (int step = 1; step < W; ++step) {
                const int w = (a.rank + step) % W;
                if (((gin_mask >> w) & 1u) == 0u) add_w(w);
              }
            };
            const int raw_wm = tune_word_mode(a);
            const int wmode =
                (raw_wm == 5)
                    ? 0
                    : ((raw_wm != 0) ? raw_wm
                                     : ((kHasGin && is_skewed && (T >= 512 || EL > 16)) ? 1 : 0));
            if (wmode == 1) {
              add_w(a.rank);
              add_lsa();
              add_gin();
            } else if (wmode == 2) {
              add_lsa();
              add_gin();
              add_w(a.rank);
            } else if (wmode == 3) {
              add_w(a.rank);
              add_gin();
              add_lsa();
            } else {
              add_gin();
              add_lsa();
              add_w(a.rank);
            }
            int out_p = 0;
            for (int e = 0; e < EL; ++e) {
              if (s_ne[e] > 0) {
                gmap->ord[out_p++] = static_cast<unsigned char>(e);
              } else {
                gmap->nch[e] = 0;
                gmap->cs[e] = G::kR;
                gmap->cpi_p[e] = 1;
              }
            }
          }
          __syncwarp();
          int gsum = 0, rsum = 0, csum = 0, max_ng = 0;
          for (int base = 0; base < act_el; base += 32) {
            const int pos = base + lane;
            int ng = 0, nr = 0, nc = 0;
            if (pos < act_el) {
              const int el = int(gmap->ord[pos]);
              const int ne = s_ne[el];
              {
                const int nch = (ne + G::kR - 1) / G::kR;
                const int cmode = tune_cpi_mode(a);
                int cpi_p = 1;
                if (nch > 1) {
                  if (cmode == 1) {
                    cpi_p = 1;
                  } else if (cmode == 2) {
                    cpi_p = (nch >= 32) ? 2 : 1;
                  } else if (!is_skewed && act_el * nblk1_m >= 2 * n_comp && nch <= 10) {
                    cpi_p = nch;
                  } else if (is_skewed && nch >= 16) {
                    cpi_p = 4;
                  } else {
                    const int max_cpi = min(nch, 4);
                    const int ng_t = (nch + max_cpi - 1) / max_cpi;
                    cpi_p = (nch + ng_t - 1) / ng_t;
                  }
                }
                ng = (nch + cpi_p - 1) / cpi_p;
                nr = (ne + 7) & ~7;
                nc = nch;
                gmap->nch[el] = short(nch);
                gmap->cs[el] = static_cast<unsigned char>(G::kR);
                gmap->cpi_p[el] = static_cast<unsigned char>(cpi_p);
              }
            }
            max_ng = max(max_ng, ng);
            int ig = ng, ir = nr, ic = nc;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int v1 = __shfl_up_sync(0xffffffffu, ig, o);
              const int v2 = __shfl_up_sync(0xffffffffu, ir, o);
              const int v3 = __shfl_up_sync(0xffffffffu, ic, o);
              if (lane >= o) {
                ig += v1;
                ir += v2;
                ic += v3;
              }
            }
            if (pos < act_el) {
              gmap->grp_prefix[pos + 1] = gsum + ig;
              gmap->row_prefix[pos + 1] = rsum + ir;
              gmap->ch_prefix[pos + 1] = csum + ic;
            }
            gsum += __shfl_sync(0xffffffffu, ig, 31);
            rsum += __shfl_sync(0xffffffffu, ir, 31);
            csum += __shfl_sync(0xffffffffu, ic, 31);
          }
#pragma unroll
          for (int o = 16; o >= 1; o >>= 1)
            max_ng = max(max_ng, __shfl_xor_sync(0xffffffffu, max_ng, o));
          __syncwarp();
          if (lane == 0) {
            gmap->grp_prefix[0] = 0;
            gmap->row_prefix[0] = 0;
            gmap->ch_prefix[0] = 0;
            gmap->act_el = act_el;
            gmap->uniform_1g = (!is_skewed && max_ng == 1 && act_el > 0) ? 1 : 0;
            gmap->is_skewed = is_skewed ? 1 : 0;
            s_scal[15] = is_skewed ? 1 : 0;
            s_scal[16] = gsum;
          }
        }
        __syncthreads();
        for (int el = tid; el < EL; el += kTmaThreads) {
          int sum = 0;
          for (int k = 0; k < W; ++k) {
            gmap->w_off[el][k] = sum;
            sum += gmap->cnt[int(gmap->w_ord[k])][el];
          }
          gmap->w_off[el][W] = sum;
        }
        __syncthreads();
        if (tid == 0) {
          const bool is_skewed = (s_scal[15] != 0);
          const int gsum = s_scal[16];
          const int n_comp = max(1, ncta - n_comm_ctas);
          const int nblk1_m = (2 * I) / G::kM;
          const int raw_qm = tune_queue_mode(a);
          const int qmode =
              (raw_qm == 5)
                  ? 0
                  : ((raw_qm != 0)
                         ? raw_qm
                         : ((kHasGin && is_skewed && (gin_mask != 0u) && (T >= 512 || EL > 16))
                                ? 2
                                : 0));
          const int lmode = tune_lag_mode(a);
          const bool build_sched = kHasGin && (gin_mask != 0u) &&
                                   ((qmode >= 2 && qmode <= 4) || (qmode >= 6 && qmode <= 8)) &&
                                   (gsum > 0) && (gsum <= GinMap::kMaxSchedGrp);
          gmap->use_grp_sched = build_sched ? 1 : 0;
          const int act_el_s = gmap->act_el;
          if (build_sched) {
            const int win_e =
                (qmode == 3 || qmode == 8) ? max(1, act_el_s) : ((qmode == 4) ? 2 : 4);
            int out_i = 0;
            for (int w0 = 0; w0 < act_el_s; w0 += win_e) {
              const int w1 = min(act_el_s, w0 + win_e);
              const bool gin_first = (qmode == 6 || qmode == 8) || (qmode == 7 && w0 >= win_e);
              for (int pass = 0; pass < 2; ++pass) {
                const bool want_g = gin_first ? (pass == 0) : (pass == 1);
                for (int p = w0; p < w1; ++p) {
                  const int el_p = int(gmap->ord[p]);
                  const int g0 = gmap->grp_prefix[p];
                  const int g1 = gmap->grp_prefix[p + 1];
                  const int cpi_e = int(gmap->cpi_p[el_p]);
                  const int ne_e = gmap->ne[el_p];
                  for (int g = g0; g < g1; ++g) {
                    const int gi = g - g0;
                    const int r0 = gi * cpi_e * G::kR;
                    const int r1 = min(ne_e, (gi + 1) * cpi_e * G::kR);
                    const bool has_g = chunk_has_gin_row(gmap, gin_mask, el_p, r0, r1, W);
                    if (has_g == want_g) {
                      gmap->grp_sched[out_i++] = uint16_t(g);
                    }
                  }
                }
              }
            }
          }
          const int wave_g = max(1, (n_comp + nblk1_m - 1) / nblk1_m);
          int eff_lag;
          if (a.lag > 0) {
            eff_lag = a.lag;
          } else if (qmode >= 11) {
            const int act_el = act_el_s;
            const int avg_fc1_per_e = max(1, (gsum * nblk1_m) / max(1, act_el));
            const int wave_e = (n_comp + avg_fc1_per_e - 1) / avg_fc1_per_e;
            eff_lag = (act_el > 0) ? max(1, min(act_el, max(2, wave_e))) : 1;
          } else if (lmode == 2) {
            eff_lag = max(4, min(24, wave_g));
          } else if (lmode == 3) {
            eff_lag = (T <= 512) ? max(1, min(3, (wave_g + 1) >> 1)) : max(2, min(6, wave_g));
          } else if constexpr (!kHasGin) {
            eff_lag = max(1, min(4, wave_g));
          } else {
            eff_lag = (T <= 512) ? max(2, min(12, wave_g)) : max(4, min(16, wave_g));
          }
          gmap->eff_lag = eff_lag;
          gmap->ret_batch_eff =
              (a.ret_batch > 0)
                  ? a.ret_batch
                  : ((T <= 256) ? 8 : (T <= 512 ? (is_skewed ? 16 : 12) : (is_skewed ? 24 : 16)));
          if (a.record_ts) a.ctrl->ts[9] = gtime();
          fence_acq_rel_gpu();
          st_rel_gpu_i32(&a.ctrl->gmap_ready, epoch);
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

    // =============================================================================================
    if (s_ok && ((s_scal[15] & 4) != 0)) {
      if (tid == 0 && !wait_ge_i32(&a.ctrl->p1d_ready, epoch, false)) s_ok = 0;
      __syncthreads();
    }
    // PHASE 4A: Dedicated Overlapped Scatter CTAs (disp_in -> x_pool, 384 threads/CTA)
    //   16 idle-at-t=0 CTAs (+ Map Builder) scatter chunks in expert order while ~90 CTAs start
    //   12-warp GEMM immediately! Once all scatter chunks finish, Scatter CTAs join Phase 4B GEMM!
    // =============================================================================================
    if (s_ok) {
      const int nblk1 = (2 * I) / G::kM;
      const int nblk2 = H / G::kM;
      const int nst_h = H >> 7;
      const int n4_act = int(act_stride >> 4);
      const int act_el_q = gmap->act_el;
      const size_t sf_row_stride =
          (size_t((act_el_q > 0) ? gmap->row_prefix[act_el_q] : 0) + 131u) & ~size_t(3);

      if (tid == 0) {
        const int tg = (act_el_q > 0) ? gmap->grp_prefix[act_el_q] : 0;
        s_total_g = tg;
        s_total_ch = (act_el_q > 0) ? gmap->ch_prefix[act_el_q] : 0;
        s_lag = (tg > 0) ? max(1, min(gmap->eff_lag, tg)) : 1;
        s_total_items = tg * (nblk1 + nblk2);
        s_local_fc2 = 0;
      }
      __syncthreads();

      const int total_ch = s_total_ch;
      const int raw_sm = tune_scat_mode(a);
      const int smode = (raw_sm == 3)
                            ? 0
                            : ((raw_sm != 0) ? raw_sm
                                             : ((kHasGin && (gin_mask != 0u) &&
                                                 (gmap->is_skewed != 0) && (T >= 512 || EL > 16))
                                                    ? 1
                                                    : 0));
      const int n_scat_want =
          min(total_ch, (smode == 4 || smode == 5)
                            ? ((ncta <= 128) ? ((T >= 1024) ? 8 : 6) : 16)
                            : ((smode == 6) ? ((ncta <= 128) ? 8 : 16)
                                            : ((smode == 1 || smode == 2)
                                                   ? 16
                                                   : ((T >= 256) ? 16 : ((T >= 128) ? 8 : 4)))));
      const int scat_start = n_comm_ctas + 1 + n_pack_ctas;
      const int scat_end = min(ncta - W, scat_start + max(0, n_scat_want - 1));
      const bool is_scat_cta = (bid == n_comm_ctas) || (bid >= scat_start && bid < scat_end);
      const bool two_pass_scat = (smode == 1 || smode == 5) && kHasGin && (gin_mask != 0u);
      const int scat_rank = (bid == n_comm_ctas) ? 0 : (1 + (bid - scat_start));
      const int pass2_cap = (smode == 5) ? ((ncta <= 128) ? ((T >= 1024) ? 8 : 6) : 12) : 4;
      const int max_pass = (two_pass_scat && scat_rank < pass2_cap) ? 2 : 1;

      if (is_scat_cta && total_ch > 0) {
        uint32_t* const s_wu = reinterpret_cast<uint32_t*>(dyn);  // 128 * 4 = 512 B
        int* const s_need_u = reinterpret_cast<int*>(dyn + 512);  // [kMaxWorld]
        for (int sc_pass = 0; sc_pass < max_pass && s_ok; ++sc_pass) {
          int* const sc_q = (sc_pass == 0) ? &a.ctrl->scat_q : &a.ctrl->scat_q1;
          while (true) {
            if (tid == 0) s_sc_id = atomicAdd(sc_q, 1);
            __syncthreads();
            const int sc_id = s_sc_id;
            if (sc_id >= total_ch) {
              __syncthreads();
              break;
            }

            int lo = 0, hi = act_el_q - 1;
            while (lo < hi) {
              const int mid = (lo + hi + 1) >> 1;
              if (gmap->ch_prefix[mid] <= sc_id)
                lo = mid;
              else
                hi = mid - 1;
            }
            const int el = int(gmap->ord[lo]);
            const int ch = sc_id - gmap->ch_prefix[lo];
            const int r0 = ch * G::kR;
            const int ne = gmap->ne[el];
            const int nrow = min(G::kR, ne - r0);
            if (two_pass_scat) {
              const bool has_g = chunk_has_gin_row(gmap, gin_mask, el, r0, r0 + nrow, W);
              if ((sc_pass == 0 && has_g) || (sc_pass == 1 && !has_g)) {
                __syncthreads();
                continue;
              }
            }
            const size_t rbase = size_t(gmap->row_prefix[lo]);

            if (tid < W) s_need_u[tid] = 0;
            __syncthreads();
            if (tid < nrow) {
              int w, i;
              token_src(gmap, el, r0 + tid, W, w, i);
              const uint2 st2 =
                  __ldcg(stab2_in + size_t(w) * MAX_R_DST + gmap->el_r_base[w][el] + i);
              const int u_idx = int((st2.x >> 6) & 0x1FFFu);
              s_wu[tid] = (uint32_t(w) << 16) | uint32_t(u_idx);
              if (w != a.rank) atomicMax(&s_need_u[w], u_idx + 1);
            }
            __syncthreads();
            if (warp == 0) {
              bool ok_l = true;
              if (lane < W && lane != a.rank) {
                const int need_u = s_need_u[lane];
                if (need_u > 0) {
                  const bool w_gin = (((gin_mask >> lane) & 1u) != 0u);
                  const uint64_t* const p_prog =
                      w_gin ? &a.ctrl->disp_u_ready[lane] : (lsa_disp_prog + lane);
                  if (!wait_prog_u64_scope(p_prog, uint32_t(epoch), uint32_t(need_u), !w_gin)) {
                    ok_l = false;
                  }
                }
              }
              if (!__all_sync(0xffffffffu, ok_l) && lane == 0) {
                s_ok = 0;
                atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                atomicAdd(&a.ctrl->err_count, 1);
              }
            }
            __syncthreads();
            if (!s_ok) break;
            for (int row = warp; row < nrow; row += kTmaTotalWarps) {
              const uint32_t wu = s_wu[row];
              const int w = int(wu >> 16);
              const int u_idx = int(wu & 0xFFFFu);
              const uint8_t* xp;
              const uint8_t* xsp;
              if (w == a.rank) {
                xp = a.x_act + size_t(u_idx) * act_stride;
                xsp = a.x_sf + size_t(u_idx) * (H >> 5);
              } else {
                const uint8_t* drow = disp_in + (size_t(w) * TCAP + u_idx) * RX;
                xp = drow;
                xsp = drow + act_stride;
              }
              const size_t dst_r = rbase + r0 + row;
              const uint4* const src4 = reinterpret_cast<const uint4*>(xp);
              uint4* const dst4 = reinterpret_cast<uint4*>(a.x_pool + dst_r * act_stride);
              for (int j = lane; j < n4_act; j += 32) dst4[j] = __ldg(src4 + j);
              const uint32_t* const sf_src32 = reinterpret_cast<const uint32_t*>(xsp);
              for (int j = lane; j < nst_h; j += 32)
                a.x_sf_pool[size_t(j) * sf_row_stride + dst_r] = __ldg(sf_src32 + j);
            }
            asm volatile("fence.proxy.async.global;" ::: "memory");
            fence_acq_rel_gpu();
            __syncthreads();
            if (tid == 0) st_rel_gpu_u64(&a.grp_x_done[sc_id], prog_val64(uint32_t(epoch), 1u));
            __syncthreads();
          }
        }
      }
      __syncthreads();

      // ===========================================================================================
      // PHASE 4B: 12-Warp Warp-Specialized Async-Epilogue GEMM (ZERO __syncthreads() between
      // tiles!)
      //   - Warp 8:     TMA Producer (claims queue, waits x_done/l1_done, streams W+X+s_sfb)
      //   - Warps 0..7: Math Warps (MMA K-loop -> disjoint 32KB s_epi_d -> next tile immediately!)
      //   - Warps 9..11: Async Epilogue (SwiGLU+MXFP8 quant || FC2 local_fold + INT8 quant + ret)
      // ===========================================================================================
      if (s_ok) {
        const int total_g = s_total_g;
        const int lag = s_lag;
        const int total_items = s_total_items;
        const int is_skewed = gmap->is_skewed;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();

        const int qmode_c = tune_queue_mode(a);
        if (warp == kTmaProdWarp) {
          // ---- WARP 8: TMA PRODUCER ----
          int cur_step = 0, cur_item_off = 0;
          uint32_t pstate = 0u;  // bits [1:0]=ws, bit 2=wph, bit 3=wwrap
          int t_idx = 0;
          bool prod_ok = true;

          while (prod_ok) {
            int item = 0;
            if (lane == 0) item = atomicAdd(&a.ctrl->queue, 1);
            item = __shfl_sync(0xffffffffu, item, 0);
            if (item >= total_items) break;

            int is_l1 = 1, g = 0, rb = 0, pos = 0, gi = 0;
            if (qmode_c >= 11) {
              while (cur_step < act_el_q + lag) {
                const int ng1 = (cur_step < act_el_q)
                                    ? (gmap->grp_prefix[cur_step + 1] - gmap->grp_prefix[cur_step])
                                    : 0;
                const int pe2 = cur_step - lag;
                const int ng2 = (pe2 >= 0 && pe2 < act_el_q)
                                    ? (gmap->grp_prefix[pe2 + 1] - gmap->grp_prefix[pe2])
                                    : 0;
                const int n1 = ng1 * nblk1;
                const int n2 = ng2 * nblk2;
                const int step_tot = n1 + n2;
                if (item < cur_item_off + step_tot) {
                  const int rem = item - cur_item_off;
                  if (rem < n1) {
                    is_l1 = 1;
                    pos = cur_step;
                    rb = rem / ng1;
                    gi = rem - rb * ng1;
                  } else {
                    is_l1 = 0;
                    pos = pe2;
                    const int r2 = rem - n1;
                    if (qmode_c == 14) {
                      gi = r2 / nblk2;
                      rb = r2 - gi * nblk2;
                    } else {
                      rb = r2 / ng2;
                      gi = r2 - rb * ng2;
                    }
                  }
                  break;
                }
                cur_item_off += step_tot;
                ++cur_step;
              }
              g = gmap->grp_prefix[pos] + gi;
            } else {
              while (cur_step < total_g + lag) {
                const int n1 = (cur_step < total_g) ? nblk1 : 0;
                const int p2 = cur_step - lag;
                const int n2 = (p2 >= 0 && p2 < total_g) ? nblk2 : 0;
                const int step_tot = n1 + n2;
                if (item < cur_item_off + step_tot) {
                  const int rem = item - cur_item_off;
                  is_l1 = (rem < n1) ? 1 : 0;
                  const int g_ord = is_l1 ? cur_step : p2;
                  g = (gmap->use_grp_sched != 0) ? int(gmap->grp_sched[g_ord]) : g_ord;
                  rb = is_l1 ? rem : (rem - n1);
                  break;
                }
                cur_item_off += step_tot;
                ++cur_step;
              }
              if (gmap->uniform_1g != 0) {
                pos = g;
                gi = 0;
              } else {
                int lo = 0, hi = act_el_q - 1;
                while (lo < hi) {
                  const int mid = (lo + hi + 1) >> 1;
                  if (gmap->grp_prefix[mid] <= g)
                    lo = mid;
                  else
                    hi = mid - 1;
                }
                pos = lo;
                gi = g - gmap->grp_prefix[pos];
              }
            }
            const int el = int(gmap->ord[pos]);
            const int nch_e = int(gmap->nch[el]);
            const int cpi_p = int(gmap->cpi_p[el]);
            const int c0 = gi * cpi_p;
            const int c1 = min(nch_e, c0 + cpi_p);
            const int cstep = 1;
            const int ne = gmap->ne[el];
            const int rbase = gmap->row_prefix[pos];
            const int ch_base = gmap->ch_prefix[pos];
            const int y_row = (is_l1 ? (el * (2 * I)) : (el * H)) + rb * G::kM;
            const int K_dim = is_l1 ? H : I;
            const int N_dim = is_l1 ? (2 * I) : H;
            const int nst = K_dim >> 7;
            const CUtensorMap* const wmap = is_l1 ? &a.w1_tmap : &a.w2_tmap;
            const CUtensorMap* const xmap = is_l1 ? &a.x_tmap : &a.inter_tmap;
            const uint32_t* const xs_pool = is_l1 ? a.x_sf_pool : a.inter_s;
            const uint32_t* const ws_el_p = is_l1 ? (a.w1_sfb + size_t(el) * a.w1s_stride_u32)
                                                  : (a.w2_sfb + size_t(el) * a.w2s_stride_u32);
            const uint32_t* const sfa_base = ws_el_p + size_t(rb) * 128 + size_t(lane * 4);

            if (!is_l1) {
              int l1_ok = 1;
              if (lane == 0) {
                if (!wait_ge_i32(&a.grp_l1_done[g], nblk1, false)) {
                  l1_ok = 0;
                  atomicCAS(&a.ctrl->err_code, 0, kErrL1Wait);
                  atomicAdd(&a.ctrl->err_count, 1);
                }
              }
              if (!__shfl_sync(0xffffffffu, l1_ok, 0)) {
                prod_ok = false;
                break;
              }
            }

            for (int ch = c0; ch < c1; ch += cstep) {
              if (is_l1) {
                int x_ok = 1;
                if (lane == 0) {
                  if (!wait_prog_u64_scope(&a.grp_x_done[ch_base + ch], uint32_t(epoch), 1u,
                                           false)) {
                    x_ok = 0;
                    atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                    atomicAdd(&a.ctrl->err_count, 1);
                  }
                }
                if (!__shfl_sync(0xffffffffu, x_ok, 0)) {
                  prod_ok = false;
                  break;
                }
              }
              const int r0 = ch * G::kR;
              const int nrow = min(G::kR, ne - r0);
              const int is_last_ch = (ch + cstep >= c1) ? 1 : 0;

              const int tslot = t_idx & 1;
              const uint32_t tph = uint32_t((t_idx >> 1) & 1);
              if (t_idx >= 2) mbar_wait_sleep(task_free + tslot * 8, tph ^ 1u);
              if (lane == 0) {
                s_task[tslot].el = el;
                s_task[tslot].rb = rb;
                s_task[tslot].r0 = r0;
                s_task[tslot].nrow = nrow;
                s_task[tslot].rbase = rbase;
                s_task[tslot].is_l1 = is_l1;
                s_task[tslot].my_gid = g;
                s_task[tslot].is_last_ch = is_last_ch;
                mbar_arrive(task_full + tslot * 8);
              }
              ++t_idx;

              const uint64_t tma_hint =
                  (!is_last_ch || c1 < nch_e) ? kTmaEvictNormal : kTmaEvictFirst;
              const int x_yrow = rbase + r0;
              const uint32_t* const xs_base = xs_pool + size_t(x_yrow) + size_t(lane * 4);

              for (int st = 0; st < nst; ++st) {
                const uint32_t ws = pstate & 3u;
                const uint32_t wph = (pstate >> 2) & 1u;
                if (pstate & 8u) mbar_wait_sleep(wempty + ws * 8, wph ^ 1u);
                const uint32_t sb = sbase + ws * G::kStageBytes;
                const uint32_t fb = wfull + ws * 8;
                if (lane == 0) {
                  mbar_expect_tx_arrive(fb, G::kWTxBytes + G::kXTxBytes);
                  tma_load_2d(sb, wmap, st * G::kWRowBytes, y_row, fb, tma_hint);
                  tma_load_2d(sb + G::kWBytes, xmap, st * G::kXRowBytes, x_yrow, fb,
                              kTmaEvictNormal);
                }
                const uint32_t sfb_s = sbase + uint32_t(G::kSfbOff + ws * (G::kR * 4));
                asm volatile(
                    "cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sfb_s + uint32_t(lane * 16)),
                    "l"(xs_base + size_t(st) * sf_row_stride));
                if (a.scale_layout == 1) {
                  const uint32_t sfa_s = sbase + uint32_t(G::kSfaOff + ws * 512);
                  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(
                                   sfa_s + uint32_t(lane * 16)),
                               "l"(sfa_base + size_t(st) * N_dim));
                }
                cpasync_mbar_arrive_noinc(fb);
                const uint32_t nws = ws + 1u;
                pstate = (nws == uint32_t(G::kStages)) ? (((pstate & ~3u) ^ 4u) | 8u)
                                                       : ((pstate & ~3u) | nws);
              }
            }
          }
          // Send termination sentinel to Math warps
          const int tslot = t_idx & 1;
          const uint32_t tph = uint32_t((t_idx >> 1) & 1);
          if (t_idx >= 2) mbar_wait_sleep(task_free + tslot * 8, tph ^ 1u);
          if (lane == 0) {
            s_task[tslot].el = -1;
            mbar_arrive(task_full + tslot * 8);
          }
        } else if (warp < kTmaMathWarps) {
          // ---- WARPS 0..7: DEDICATED MATH WARPS (ZERO EPILOGUE BUBBLE!) ----
          const int warp_m = warp >> 1;  // 0..3
          const int warp_n = warp & 1;   // 0..1
          const int g_l = lane >> 2;     // 0..7
          const int c_l = lane & 3;      // 0..3
          const int mi_l = lane >> 3;    // 0..3
          const int mrow = warp_m * 32 + g_l;
          const int a_row = warp_m * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
          const int b_row_0 = (lane & 7) + 8 * (mi_l >> 1);
          const uint32_t w_off0 =
              G::kHwUnpackFp8
                  ? (uint32_t(a_row * 128) + uint32_t(((lane >> 4) << 4) ^ ((a_row & 7) << 4)))
                  : (kIsFp8 ? (uint32_t(mrow * 64) + (uint32_t((mrow >> 1) & 3) << 4) +
                               uint32_t(c_l * 2))
                            : (uint32_t(a_row * 64) +
                               uint32_t(((lane >> 4) << 4) ^ (((a_row >> 1) & 3) << 4))));
          const uint32_t x_off_base =
              kIsFp8 ? (uint32_t(b_row_0 * 128) + uint32_t(((mi_l & 1) ^ (lane & 7)) << 4))
                     : (uint32_t(b_row_0 * 64) +
                        uint32_t(((mi_l & 1) << 4) ^ (((b_row_0 >> 1) & 3) << 4)));
          constexpr uint32_t kWBlkStride = 16u * G::kWRowBytes;
          constexpr uint32_t kXPairStride = 16u * G::kXRowBytes;
          const uint32_t epi_d_base = sbase + uint32_t(G::kEpiDOff);
          const int sub0_sf = (warp_m << 2) | (lane & 1);
          const uint32_t sfa_off0 = uint32_t((g_l * 16 + (sub0_sf ^ ((g_l >> 1) * 4))) * 4);

          uint32_t pstate = 0u;
          int t_idx = 0;
          bool first_epi = true;
          uint32_t epi_free_ph = 0u;

          while (true) {
            const int tslot = t_idx & 1;
            const uint32_t tph = uint32_t((t_idx >> 1) & 1);
            mbar_wait_sleep(task_full + tslot * 8, tph);
            const int el = s_task[tslot].el;
            const int rb = s_task[tslot].rb;
            const int nrow = s_task[tslot].nrow;
            const int is_l1 = s_task[tslot].is_l1;
            if (tid == 0) {
              s_scal[16] = s_task[tslot].r0;
              s_scal[17] = s_task[tslot].rbase;
              s_scal[18] = s_task[tslot].my_gid;
              s_scal[19] = s_task[tslot].is_last_ch;
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(task_free + tslot * 8);
            ++t_idx;
            if (el < 0) break;

            const int K_dim = is_l1 ? H : I;
            const int N_dim = is_l1 ? (2 * I) : H;
            const int nst = K_dim >> 7;

            float acc[2][8][4];
#pragma unroll
            for (int mb = 0; mb < 2; ++mb)
#pragma unroll
              for (int h = 0; h < 8; ++h)
                acc[mb][h][0] = acc[mb][h][1] = acc[mb][h][2] = acc[mb][h][3] = 0.f;

            const int row_split = (nrow <= 32) ? 16 : ((nrow <= 64) ? 32 : 64);
            const int b_row_base = warp_n * row_split;
            const int wn_rows = max(0, min(row_split, nrow - b_row_base));
            const uint32_t x_off0 = x_off_base + uint32_t(b_row_base * G::kXRowBytes);
            auto run_kloop = [&](auto act_pairs_tag) {
              constexpr int kActP = decltype(act_pairs_tag)::value;
              constexpr int kActH = kActP * 2;
              for (int st = 0; st < nst; ++st) {
                const uint32_t ws = pstate & 3u;
                const uint32_t wph = (pstate >> 2) & 1u;
                if constexpr (kActP > 0) {
                  mbar_wait_sleep(wfull + ws * 8, wph);
                  uint32_t sfa0, sfa1;
                  if (__builtin_expect(a.scale_layout == 1, 1)) {
                    const uint32_t sfa_b = sbase + uint32_t(G::kSfaOff + ws * 512);
                    sfa0 = ld_shared_u32(sfa_b + sfa_off0);
                    sfa1 = ld_shared_u32(sfa_b + (sfa_off0 ^ 8u));
                  } else {
                    const uint32_t* const ws_el = is_l1
                                                      ? (a.w1_sfb + size_t(el) * a.w1s_stride_u32)
                                                      : (a.w2_sfb + size_t(el) * a.w2s_stride_u32);
                    const int nb0 = rb * 8 + warp_m * 2;
                    int sp_step = 16;
                    const uint32_t* const sp0 =
                        ws_lane_ptr(ws_el, nb0 + 0, N_dim, nst, lane, a.scale_layout, sp_step);
                    const uint32_t* const sp1 =
                        ws_lane_ptr(ws_el, nb0 + 1, N_dim, nst, lane, a.scale_layout, sp_step);
                    sfa0 = __ldg(sp0 + st * sp_step);
                    sfa1 = __ldg(sp1 + st * sp_step);
                  }
                  const uint32_t sb = sbase + ws * G::kStageBytes;
                  const uint32_t wb0 = sb + w_off0;
                  const uint32_t xb0 = sb + G::kWBytes + x_off0;
                  const uint32_t sfb_b =
                      sbase + uint32_t(G::kSfbOff + ws * (G::kR * 4) + (b_row_base + g_l) * 4);
                  uint32_t br[2][4];
                  uint32_t af0[4], af1[4];
                  ldsm_b16x4(br[0], xb0);
                  if constexpr (!kIsFp8) {
                    uint32_t sfb[kActH];
#pragma unroll
                    for (int h = 0; h < kActH; ++h)
                      sfb[h] = ld_shared_u32(sfb_b + uint32_t(h * 32));
                    ldsm_b16x4(af0, wb0);
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                      const uint16_t sel = uint16_t(u * 2);
                      ldsm_b16x4(af1, (wb0 + kWBlkStride) ^ uint32_t(u << 5));
                      const uint32_t xbu = xb0 ^ uint32_t(u << 5);
#pragma unroll
                      for (int pp = 0; pp < kActP; ++pp) {
                        const int h = pp * 2;
                        const int bp = (u * kActP + pp) & 1;
                        const int bn = bp ^ 1;
                        if (pp + 1 < kActP) {
                          ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                        } else if (u + 1 < 2) {
                          ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                        }
                        mma_w4a4(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sfb[h], sel);
                        mma_w4a4(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sfb[h + 1],
                                 sel);
                        if (pp + 1 == kActP) {
                          if (u + 1 < 2) {
                            ldsm_b16x4(af0, wb0 ^ uint32_t((u + 1) << 5));
                          } else {
                            __syncwarp();
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            if (lane == 0) mbar_arrive(wempty + ws * 8);
                          }
                        }
                        mma_w4a4(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sfb[h], sel);
                        mma_w4a4(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sfb[h + 1],
                                 sel);
                      }
                    }
                  } else if constexpr (!G::kHwUnpackFp8) {
                    ld_fp4_quad_raw_s64(af0, wb0);
                    ld_fp4_quad_raw_s64(af1, wb0 + kWBlkStride);
                    unpack_fp4_quad_u8(af0, af0);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                      const uint16_t sel = uint16_t(u);
                      if (u > 0) {
                        ld_fp4_quad_raw_s64(af1, (wb0 + kWBlkStride) ^ uint32_t(u << 4));
                        unpack_fp4_quad_u8(af0, af0);
                      }
                      const uint32_t xbu = xb0 ^ uint32_t(u << 5);
#pragma unroll
                      for (int pp = 0; pp < kActP; ++pp) {
                        const int h = pp * 2;
                        const int bp = (u * kActP + pp) & 1;
                        const int bn = bp ^ 1;
                        const uint32_t sb0 = ld_shared_u32(sfb_b + uint32_t(h * 32));
                        const uint32_t sb1 = ld_shared_u32(sfb_b + uint32_t((h + 1) * 32));
                        if (pp + 1 < kActP) {
                          ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                        } else if (u + 1 < 4) {
                          ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                        }
                        mma_w4a8(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sb0, sel);
                        mma_w4a8(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sb1, sel);
                        if (pp == 0) {
                          unpack_fp4_quad_u8(af1, af1);
                        }
                        if (pp + 1 == kActP) {
                          if (u + 1 < 4) {
                            ld_fp4_quad_raw_s64(af0, wb0 ^ uint32_t((u + 1) << 4));
                          } else {
                            __syncwarp();
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            if (lane == 0) mbar_arrive(wempty + ws * 8);
                          }
                        }
                        mma_w4a8(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sb0, sel);
                        mma_w4a8(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sb1, sel);
                      }
                    }
                  } else if constexpr (!kRetFp6) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                      const uint16_t sel = uint16_t(u);
                      ldsm_b4x16_p64(af0, wb0 ^ uint32_t(u << 5));
                      ldsm_b4x16_p64(af1, (wb0 + kWBlkStride) ^ uint32_t(u << 5));
                      af0[0] <<= 2;
                      af0[1] <<= 2;
                      af0[2] <<= 2;
                      af0[3] <<= 2;
                      af1[0] <<= 2;
                      af1[1] <<= 2;
                      af1[2] <<= 2;
                      af1[3] <<= 2;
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
                        const uint32_t sb0 = ld_shared_u32(sfb_b + uint32_t(h * 32));
                        const uint32_t sb1 = ld_shared_u32(sfb_b + uint32_t((h + 1) * 32));
                        mma_w4a8(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sb0, sel);
                        mma_w4a8(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sb1, sel);
                        mma_w4a8(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sb0, sel);
                        mma_w4a8(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sb1, sel);
                      }
                    }
                  } else {
                    ldsm_b4x16_p64(af0, wb0);
                    ldsm_b4x16_p64(af1, wb0 + kWBlkStride);
                    af0[0] <<= 2;
                    af0[1] <<= 2;
                    af0[2] <<= 2;
                    af0[3] <<= 2;
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                      const uint16_t sel = uint16_t(u);
                      if (u > 0) ldsm_b4x16_p64(af1, (wb0 + kWBlkStride) ^ uint32_t(u << 5));
                      const uint32_t xbu = xb0 ^ uint32_t(u << 5);
#pragma unroll
                      for (int pp = 0; pp < kActP; ++pp) {
                        const int h = pp * 2;
                        const int bp = (u * kActP + pp) & 1;
                        const int bn = bp ^ 1;
                        const uint32_t sb0 = ld_shared_u32(sfb_b + uint32_t(h * 32));
                        const uint32_t sb1 = ld_shared_u32(sfb_b + uint32_t((h + 1) * 32));
                        if (pp + 1 < kActP) {
                          ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                        } else if (u + 1 < 4) {
                          ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                        }
                        if (pp == 0) {
                          af1[0] <<= 2;
                          af1[1] <<= 2;
                          af1[2] <<= 2;
                          af1[3] <<= 2;
                        }
                        mma_w4a8(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sb0, sel);
                        mma_w4a8(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sb1, sel);
                        if (pp + 1 == kActP) {
                          if (u + 1 < 4) {
                            ldsm_b4x16_p64(af0, wb0 ^ uint32_t((u + 1) << 5));
                          } else {
                            __syncwarp();
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            if (lane == 0) mbar_arrive(wempty + ws * 8);
                          }
                        }
                        mma_w4a8(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sb0, sel);
                        if (pp + 1 == kActP && u + 1 < 4) {
                          af0[0] <<= 2;
                          af0[1] <<= 2;
                          af0[2] <<= 2;
                          af0[3] <<= 2;
                        }
                        mma_w4a8(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sb1, sel);
                      }
                    }
                  }
                } else {
                  mbar_wait_sleep(wfull + ws * 8, wph);
                  __syncwarp();
                  if (lane == 0) mbar_arrive(wempty + ws * 8);
                }
                const uint32_t nws = ws + 1u;
                pstate =
                    (nws == uint32_t(G::kStages)) ? ((pstate & ~3u) ^ 4u) : ((pstate & ~3u) | nws);
              }
            };
            if (wn_rows == 0)
              run_kloop(std::integral_constant<int, 0>{});
            else if (wn_rows <= 16)
              run_kloop(std::integral_constant<int, 1>{});
            else if (wn_rows <= 32)
              run_kloop(std::integral_constant<int, 2>{});
            else if (wn_rows <= 48)
              run_kloop(std::integral_constant<int, 3>{});
            else
              run_kloop(std::integral_constant<int, 4>{});

            // Wait for Epilogue warps to finish previous tile's s_epi_d
            if (!first_epi) {
              mbar_wait_sleep(epi_free, epi_free_ph);
              epi_free_ph ^= 1u;
            }
            first_epi = false;

            if (is_l1) {
              // FC1: SwiGLU in registers -> 128x64 F32 (32 KB) in s_epi_d (0 bank conflicts!)
#pragma unroll
              for (int mb = 0; mb < 2; ++mb) {
                const int col = (warp_m * 2 + mb) * 8 + g_l;
#pragma unroll
                for (int th = 0; th < 8; ++th) {
                  if (th * 8 < wn_rows) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                      const float gate_raw = acc[mb][th][h];
                      const float up_raw = acc[mb][th][2 + h];
                      const float gate =
                          (a.swiglu_limit > 0.f) ? fminf(gate_raw, a.swiglu_limit) : gate_raw;
                      const float up = (a.swiglu_limit > 0.f)
                                           ? fminf(fmaxf(up_raw, -a.swiglu_limit), a.swiglu_limit)
                                           : up_raw;
                      const int tk = b_row_base + th * 8 + 2 * c_l + h;
                      const int col_sw = col ^ (((tk >> 1) & 3) << 3);
                      st_shared_f32(epi_d_base + uint32_t((tk * 64 + col_sw) * 4),
                                    gate / (1.f + __expf(-gate)) * up);
                    }
                  }
                }
              }
            } else {
              // FC2: warp-pair bf16x2 transpose -> 128x128 BF16 (32 KB) in s_epi_d (0 bank
              // conflicts!)
              const bool odd_g = (g_l & 1) != 0;
              const int sub = g_l >> 1;  // 0..3
#pragma unroll
              for (int mb = 0; mb < 2; ++mb) {
                const int chunk_lo = (warp_m * 2 + mb) * 2;
                const int chunk_hi = chunk_lo + 1;
#pragma unroll
                for (int th = 0; th < 8; ++th) {
                  if (th * 8 < wn_rows) {
                    const int row = b_row_base + th * 8 + 2 * c_l + (odd_g ? 1 : 0);
                    const int sw = (row >> 1) & 3;
                    {
                      const float a0 = acc[mb][th][0];
                      const float a1 = acc[mb][th][1];
                      const float mate = __shfl_xor_sync(0xffffffffu, odd_g ? a0 : a1, 4);
                      const __nv_bfloat162 b2 =
                          __floats2bfloat162_rn(odd_g ? mate : a0, odd_g ? a1 : mate);
                      const uint32_t off =
                          uint32_t(row * 256 + ((chunk_lo ^ sw) << 4) + (sub << 2));
                      st_shared_u32_tma(epi_d_base + off, *reinterpret_cast<const uint32_t*>(&b2));
                    }
                    {
                      const float a0 = acc[mb][th][2];
                      const float a1 = acc[mb][th][3];
                      const float mate = __shfl_xor_sync(0xffffffffu, odd_g ? a0 : a1, 4);
                      const __nv_bfloat162 b2 =
                          __floats2bfloat162_rn(odd_g ? mate : a0, odd_g ? a1 : mate);
                      const uint32_t off =
                          uint32_t(row * 256 + ((chunk_hi ^ sw) << 4) + (sub << 2));
                      st_shared_u32_tma(epi_d_base + off, *reinterpret_cast<const uint32_t*>(&b2));
                    }
                  }
                }
              }
            }
            if (tid == 0) {
              s_epi_task->el = el;
              s_epi_task->rb = rb;
              s_epi_task->r0 = s_scal[16];
              s_epi_task->nrow = nrow;
              s_epi_task->rbase = s_scal[17];
              s_epi_task->is_l1 = is_l1;
              s_epi_task->my_gid = s_scal[18];
              s_epi_task->is_last_ch = s_scal[19];
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbar_arrive(epi_full);
          }

          // Send termination sentinel to Epilogue warps
          if (!first_epi) {
            mbar_wait_sleep(epi_free, epi_free_ph);
          }
          if (tid == 0) s_epi_task->el = -1;
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          mbar_arrive(epi_full);
        } else {
          // ---- WARPS 9..11 (96 threads): DEDICATED ASYNC EPILOGUE WARPS ----
          const int etid = tid - 288;    // 0..95 (warps 9..11 = tid 288..383)
          const int ewarp = warp - 9;    // 0..2
          const int r_etid = etid >> 3;  // 0..11 (12 tokens in parallel)
          const int q_row = etid & 7;    // 0..7 (8 threads/token x 16 cols = 128 cols)
          const int mh = q_row >> 2;     // 0..1 (64-col half)
          const unsigned half_mask = 0xFu << (lane & ~3);
          const unsigned grp_mask = 0xFFu << (lane & ~7);
          const uint32_t epi_d_base = sbase + uint32_t(G::kEpiDOff);
          uint32_t* const s_row_wt = reinterpret_cast<uint32_t*>(dyn + G::kEpiMetaOff);
          uint8_t* const s_send_list = reinterpret_cast<uint8_t*>(dyn + G::kLsaListOff);
          uint8_t* const s_sc_flush = s_send_list + G::kR;

          uint32_t epi_full_ph = 0u;
          int local_fc2_done = 0;

          auto pack_bf16x8 = [](float4 a0, float4 a1) -> uint4 {
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(a0.x, a0.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(a0.z, a0.w);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(a1.x, a1.y);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(a1.z, a1.w);
            return make_uint4(
                *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
                *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
          };
          auto unpack_bf16x8_w = [](uint4 u, float wk, float4& a0, float4& a1) {
            const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            const float2 f2 = __bfloat1622float2(b2[2]);
            const float2 f3 = __bfloat1622float2(b2[3]);
            a0 = make_float4(f0.x * wk, f0.y * wk, f1.x * wk, f1.y * wk);
            a1 = make_float4(f2.x * wk, f2.y * wk, f3.x * wk, f3.y * wk);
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

          while (true) {
            mbar_wait_sleep(epi_full, epi_full_ph);
            epi_full_ph ^= 1u;
            const int el = s_epi_task->el;
            if (el < 0) break;
            const int rb = s_epi_task->rb;
            const int r0 = s_epi_task->r0;
            const int nrow = s_epi_task->nrow;
            const size_t rbase = size_t(s_epi_task->rbase);
            const int is_l1 = s_epi_task->is_l1;
            const int my_gid = s_epi_task->my_gid;
            const int is_last_ch = s_epi_task->is_last_ch;

            if (is_l1) {
              // FC1 Epilogue: 96 threads quantize nrow * 2 groups of 32 F32 -> inter + inter_s
              const int ngrp = nrow * 2;
              for (int gidx = etid; gidx < ngrp; gidx += 96) {
                const int tk = gidx >> 1;
                const int gi = gidx & 1;
                const int sw = ((tk >> 1) & 3) << 3;
                const uint32_t row_base = epi_d_base + uint32_t(tk * 64 * 4);
                const size_t r = rbase + r0 + tk;
                const int grp = rb * 2 + gi;
                float amax = 0.f;
                bool has_nan = false;
#pragma unroll
                for (int q32 = 0; q32 < 32; ++q32) {
                  const int col_sw = (gi * 32 + q32) ^ sw;
                  const float fv = ld_shared_f32(row_base + uint32_t(col_sw * 4));
                  if (fv != fv) has_nan = true;
                  amax = fmaxf(amax, fabsf(fv));
                }
                if constexpr (!kIsFp8) {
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
                      const float f0 = mul_rn_ieee(
                          ld_shared_f32(row_base + uint32_t(((gi * 32 + q0) ^ sw) * 4)), inv);
                      const float f1 = mul_rn_ieee(
                          ld_shared_f32(row_base + uint32_t(((gi * 32 + q0 + 1) ^ sw) * 4)), inv);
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
                  reinterpret_cast<uint8_t*>(a.inter_s + size_t(grp >> 2) * sf_row_stride +
                                             r)[grp & 3] = uint8_t(e);
                } else {
                  constexpr float kRcp448 = 0.0022321429569274187f;
                  int e = 0;
                  if (has_nan) {
                    e = 254;
                  } else if (amax > 0.f) {
                    const int bits = __float_as_int(mul_rn_ieee(amax, kRcp448));
                    e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
                    e = max(0, min(254, e));
                  }
                  const float inv = __int_as_float((254 - e) << 23);
                  uint4* const dst_i =
                      reinterpret_cast<uint4*>(a.inter + r * inter_stride + grp * 32);
#pragma unroll
                  for (int hh = 0; hh < 2; ++hh) {
                    uint32_t q4[4];
#pragma unroll
                    for (int ww = 0; ww < 4; ++ww) {
                      const int q0 = (hh * 4 + ww) * 4;
                      const float f0 = mul_rn_ieee(
                          ld_shared_f32(row_base + uint32_t(((gi * 32 + q0 + 0) ^ sw) * 4)), inv);
                      const float f1 = mul_rn_ieee(
                          ld_shared_f32(row_base + uint32_t(((gi * 32 + q0 + 1) ^ sw) * 4)), inv);
                      const float f2 = mul_rn_ieee(
                          ld_shared_f32(row_base + uint32_t(((gi * 32 + q0 + 2) ^ sw) * 4)), inv);
                      const float f3 = mul_rn_ieee(
                          ld_shared_f32(row_base + uint32_t(((gi * 32 + q0 + 3) ^ sw) * 4)), inv);
                      asm volatile(
                          "{\n"
                          " .reg .b16 h0, h1;\n"
                          " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
                          " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
                          " mov.b32 %0, {h0, h1};\n"
                          "}\n"
                          : "=r"(q4[ww])
                          : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
                    }
                    dst_i[hh] = make_uint4(q4[0], q4[1], q4[2], q4[3]);
                  }
                  reinterpret_cast<uint8_t*>(a.inter_s + size_t(grp >> 2) * sf_row_stride +
                                             r)[grp & 3] = uint8_t(e);
                }
              }
              asm volatile("barrier.sync 14, 96;" ::: "memory");
              if (is_last_ch && etid == 0) {
                fence_acq_rel_gpu();
                atomicAdd(&a.grp_l1_done[my_gid], 1);
                if (a.record_ts) a.ctrl->ts[10] = gtime();
              }
            } else if constexpr (!kHasGin) {
              // Pure-LSA: local_fold dedup + in-place s_epi_d 128B bulk_s2g_1d TMA BAR1 return +
              // coalesced scale flush!
              if (etid == 0) {
                s_n_gin_pack = 0;
                s_n_sc_flush = 0;
              }
              asm volatile("barrier.sync 14, 96;" ::: "memory");

              auto quant_to_smem_and_sc = [&](int tk, int w, int t_orig, float4 v0, float4 v1,
                                              float4 v2, float4 v3) {
                if constexpr (kRetFp6) {
                  float amax = 0.f;
                  amax = f4_amax(v0, amax);
                  amax = f4_amax(v1, amax);
                  amax = f4_amax(v2, amax);
                  amax = f4_amax(v3, amax);
                  amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));
                  __nv_bfloat16 sc_b = __float2bfloat16_rn(amax * (1.f / 7.5f));
                  if (isfinite(amax) && __bfloat162float(sc_b) * 7.5f < amax) {
                    sc_b = __ushort_as_bfloat16(uint16_t(__bfloat16_as_ushort(sc_b) + 1u));
                  }
                  const float sc_f = __bfloat162float(sc_b);
                  const float inv = (sc_f > 1e-30f) ? (1.f / sc_f) : 0.f;
                  uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
                  pack_f4_e2m3(v0, inv, l0, h0);
                  pack_f4_e2m3(v1, inv, l1, h1);
                  pack_f4_e2m3(v2, inv, l2, h2);
                  pack_f4_e2m3(v3, inv, l3, h3);
                  const uint32_t lo_x = l0 | (l1 << 16);
                  const uint32_t lo_y = l2 | (l3 << 16);
                  const uint32_t hi_w = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
                  const uint32_t lo_px = __shfl_xor_sync(half_mask, lo_x, 1);
                  const uint32_t lo_py = __shfl_xor_sync(half_mask, lo_y, 1);
                  const int quad_leader = lane & ~3;
                  const uint32_t hi_0 = __shfl_sync(half_mask, hi_w, quad_leader + 0);
                  const uint32_t hi_2 = __shfl_sync(half_mask, hi_w, quad_leader + 2);
                  const uint32_t hi_3 = __shfl_sync(half_mask, hi_w, quad_leader + 3);
                  const int grp8_leader = lane & ~7;
                  const uint32_t sc_u16 = uint32_t(__bfloat16_as_ushort(sc_b));
                  const uint32_t sc1 = __shfl_sync(grp_mask, sc_u16, grp8_leader + 2);
                  const uint32_t sc2 = __shfl_sync(grp_mask, sc_u16, grp8_leader + 4);
                  const uint32_t sc3 = __shfl_sync(grp_mask, sc_u16, grp8_leader + 6);
                  const int mh = q_row >> 2;
                  const int q4 = q_row & 3;
                  const uint4 packed_q = (q4 == 1) ? make_uint4(hi_0, hi_w, hi_2, hi_3)
                                                   : make_uint4(lo_x, lo_y, lo_px, lo_py);
                  const int u4_off = mh * 3 + ((q4 == 0) ? 0 : ((q4 == 2) ? 1 : 2));
                  __syncwarp(grp_mask);
                  if (q4 != 3) {
                    *reinterpret_cast<uint4*>(dyn + G::kEpiDOff + tk * 256 + u4_off * 16) =
                        packed_q;
                  }
                  if (q_row == 0) {
                    uint2* const rsc =
                        reinterpret_cast<uint2*>(a.ret_stage +
                                                 (size_t(w) * TCAP + t_orig) * SC_BYTES_FP6) +
                        rb;
                    const uint32_t p0 = sc_u16 | (sc1 << 16);
                    const uint32_t p1 = sc2 | (sc3 << 16);
                    asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" ::"l"(rsc), "r"(p0), "r"(p1)
                                 : "memory");
                    int* const fsc = a.fcnt_sc + size_t(w) * TCAP + t_orig;
                    if (atom_add_acq_rel_gpu(fsc, 1) == nblk2 - 1) {
                      st_cg_u32(reinterpret_cast<uint32_t*>(fsc), 0u);
                      s_sc_flush[atomicAdd(&s_n_sc_flush, 1)] = uint8_t(tk);
                    }
                  }
                } else {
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
                  const uint4 packed_q = make_uint4(pack_f4(v0, inv), pack_f4(v1, inv),
                                                    pack_f4(v2, inv), pack_f4(v3, inv));
                  __syncwarp(grp_mask);
                  *reinterpret_cast<uint4*>(dyn + G::kEpiDOff + tk * 256 + q_row * 16) = packed_q;
                  const uint16_t sc_u16 = __bfloat16_as_ushort(sc_b);
                  const uint16_t sc1 = uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 4));
                  if (q_row == 0) {
                    uint32_t* const rsc =
                        reinterpret_cast<uint32_t*>(a.ret_stage +
                                                    (size_t(w) * TCAP + t_orig) * SC_BYTES) +
                        rb;
                    st_cg_u32(rsc, uint32_t(sc_u16) | (uint32_t(sc1) << 16));
                    int* const fsc = a.fcnt_sc + size_t(w) * TCAP + t_orig;
                    if (atom_add_acq_rel_gpu(fsc, 1) == nblk2 - 1) {
                      st_cg_u32(reinterpret_cast<uint32_t*>(fsc), 0u);
                      s_sc_flush[atomicAdd(&s_n_sc_flush, 1)] = uint8_t(tk);
                    }
                  }
                }
              };

              // Pass 1: warp-broadcast (wt, wk) + local_fold writes + immediate in-place quant for
              // hit_cnt==1
              const int grp_leader = lane & ~7;
              for (int tk = r_etid; tk < nrow; tk += 12) {
                uint32_t wt = 0u;
                float wk = 0.f;
                if (q_row == 0) {
                  int w0, i0;
                  token_src(gmap, el, r0 + tk, W, w0, i0);
                  const int r_pos = gmap->el_r_base[w0][el] + i0;
                  const uint2 st2 = __ldcg(stab2_in + size_t(w0) * MAX_R_DST + r_pos);
                  const uint32_t hc0 = st2.x & 0xFu;
                  const uint32_t t0 = (st2.x >> 19) & 0x1FFFu;
                  wt = (t0 << 7) | (hc0 << 3) | uint32_t(w0);
                  wk = __uint_as_float(st2.y) * a.routed_scale;
                  s_row_wt[tk] = wt;
                }
                wt = __shfl_sync(grp_mask, wt, grp_leader);
                wk = __shfl_sync(grp_mask, wk, grp_leader);
                const int w = int(wt & 7u);
                const int hit_cnt = int((wt >> 3) & 15u);
                const int t_orig = int(wt >> 7);
                const int sw = (tk >> 1) & 3;
                const uint32_t row_off = epi_d_base + uint32_t(tk * 256);
                const uint4 u0 = ld_shared_u32x4(row_off + uint32_t(((2 * q_row) ^ sw) << 4));
                const uint4 u1 = ld_shared_u32x4(row_off + uint32_t(((2 * q_row + 1) ^ sw) << 4));
                float4 v0, v1, v2, v3;
                unpack_bf16x8_w(u0, wk, v0, v1);
                unpack_bf16x8_w(u1, wk, v2, v3);
                if (w == a.rank) {
                  const uint4 b0 = pack_bf16x8(v0, v1);
                  const uint4 b1 = pack_bf16x8(v2, v3);
                  uint4* const lf = reinterpret_cast<uint4*>(
                      a.local_fold + (size_t(w) * TCAP + t_orig) * H + rb * G::kM + q_row * 16);
                  if (hit_cnt == 1) {
                    st_cg_u4(lf, b0);
                    st_cg_u4(lf + 1, b1);
                  } else {
                    red_add_bf16x8(lf, b0);
                    red_add_bf16x8(lf + 1, b1);
                  }
                } else if (hit_cnt == 1) {
                  quant_to_smem_and_sc(tk, w, t_orig, v0, v1, v2, v3);
                  if (q_row == 0) {
                    s_send_list[atomicAdd(&s_n_gin_pack, 1)] = uint8_t(tk);
                  }
                } else {
                  const uint4 b0 = pack_bf16x8(v0, v1);
                  const uint4 b1 = pack_bf16x8(v2, v3);
                  uint4* const lf0 =
                      reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + t_orig) * H +
                                               rb * G::kM) +
                      q_row;
                  red_add_bf16x8(lf0, b0);
                  red_add_bf16x8(lf0 + 8, b1);
                }
              }
              fence_acq_rel_gpu();
              asm volatile("barrier.sync 14, 96;" ::: "memory");

              // Pass 1B: 1-fence fcnt completion check for folded remote routes (hit_cnt > 1)
              for (int tk = etid; tk < nrow; tk += 96) {
                const uint32_t wt = s_row_wt[tk];
                const int w = int(wt & 7u);
                const int hit_cnt = int((wt >> 3) & 15u);
                if (w != a.rank && hit_cnt > 1) {
                  const int t_orig = int(wt >> 7);
                  int* const fc = a.fcnt + (size_t(w) * TCAP + t_orig) * nblk2 + rb;
                  if (atom_add_acq_rel_gpu(fc, 1) + 1 == hit_cnt) {
                    st_cg_u32(reinterpret_cast<uint32_t*>(fc), 0u);
                    s_send_list[atomicAdd(&s_n_gin_pack, 1)] = uint8_t(tk | 0x80u);
                  }
                }
              }
              asm volatile("barrier.sync 14, 96;" ::: "memory");

              // Pass 2: Read completed folded rows from local_fold, zero local_fold, quantize into
              // s_epi_d
              const int n_send = s_n_gin_pack;
              for (int si = r_etid; si < n_send; si += 12) {
                const uint8_t ent = s_send_list[si];
                if (ent & 0x80u) {
                  const int tk = int(ent & 0x7Fu);
                  const uint32_t wt = s_row_wt[tk];
                  const int w = int(wt & 7u);
                  const int t_orig = int(wt >> 7);
                  uint4* const lf0 =
                      reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + t_orig) * H +
                                               rb * G::kM) +
                      q_row;
                  const uint4 r0_f = __ldcg(lf0);
                  const uint4 r1_f = __ldcg(lf0 + 8);
                  st_cs_u4(lf0, make_uint4(0u, 0u, 0u, 0u));
                  st_cs_u4(lf0 + 8, make_uint4(0u, 0u, 0u, 0u));
                  float4 v0, v1, v2, v3;
                  unpack_bf16x8_w(r0_f, 1.f, v0, v1);
                  unpack_bf16x8_w(r1_f, 1.f, v2, v3);
                  quant_to_smem_and_sc(tk, w, t_orig, v0, v1, v2, v3);
                }
              }
              fence_acq_rel_gpu();
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              asm volatile("barrier.sync 14, 96;" ::: "memory");

              // Pass 3: bulk_s2g_1d TMA BAR1 return (96B FP6 or 128B INT8) overlapped with
              // coalesced scale flush!
              if (etid == 0) {
                for (int si = 0; si < n_send; ++si) {
                  const int tk = int(s_send_list[si] & 0x7Fu);
                  const uint32_t wt = s_row_wt[tk];
                  const int dst_w = int(wt & 7u);
                  const int t_orig = int(wt >> 7);
                  if constexpr (kRetFp6) {
                    uint8_t* const dst_g = a.peer_lsa[dst_w] + off_ret_in +
                                           (size_t(a.rank) * TCAP + t_orig) * R_RET_USE + rb * 96;
                    bulk_s2g_1d(dst_g, epi_d_base + uint32_t(tk * 256), 96u);
                  } else {
                    uint8_t* const dst_g = a.peer_lsa[dst_w] + off_ret_in +
                                           (size_t(a.rank) * TCAP + t_orig) * H + rb * G::kM;
                    bulk_s2g_1d(dst_g, epi_d_base + uint32_t(tk * 256), uint32_t(G::kM));
                  }
                }
                if (n_send > 0) {
                  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                }
              } else if (ewarp >= 1) {
                const int n_fl = s_n_sc_flush;
                const int sc_bytes_use = kRetFp6 ? SC_BYTES_FP6 : SC_BYTES;
                const int sc_u4 = int(sc_bytes_use >> 4);
                for (int fi = ewarp - 1; fi < n_fl; fi += 2) {
                  const uint32_t wt = s_row_wt[s_sc_flush[fi]];
                  const int w = int(wt & 7u);
                  const int t_orig = int(wt >> 7);
                  if (lane < sc_u4) {
                    const uint4* const src_sc = reinterpret_cast<const uint4*>(
                        a.ret_stage + (size_t(w) * TCAP + t_orig) * sc_bytes_use);
                    uint4* const dst_sc =
                        kRetFp6 ? reinterpret_cast<uint4*>(
                                      a.peer_lsa[w] + off_ret_in +
                                      (size_t(a.rank) * TCAP + t_orig) * R_RET_USE + Q_BYTES_FP6)
                                : reinterpret_cast<uint4*>(
                                      a.peer_lsa[w] + off_ret_in + size_t(W) * TCAP * H +
                                      (size_t(a.rank) * TCAP + t_orig) * SC_BYTES);
                    st_cs_u4(dst_sc + lane, __ldcg(src_sc + lane));
                  }
                }
              }
              asm volatile("barrier.sync 14, 96;" ::: "memory");
              if (is_last_ch && etid == 0) ++local_fc2_done;
            } else {
              // kHasGin V6: ls=max(loc)-ordered local_fold deduplicated RDMA streaming return!
              //   - Reduces RDMA return traffic by -34% to -45% (expect_ret[w] unique rows vs
              //   expect_r[w] routes)
              //   - Preserves monotonic el=0..EL-1 compute-RDMA streaming overlap via ls-ordered
              //   u_ret + g_ret_ring!
              if (etid == 0) s_n_gin_pack = 0;
              asm volatile("barrier.sync 14, 96;" ::: "memory");

              auto quant_to_gin_row = [&](int w, int u_ret, float4 v0, float4 v1, float4 v2,
                                          float4 v3) {
                const bool w_is_gin = (((gin_mask >> w) & 1u) != 0u);
                uint8_t* const rrow = w_is_gin
                                          ? (ret_pack_out + (size_t(w) * TCAP + u_ret) * R_RET_USE)
                                          : (a.peer_lsa[w] + off_ret_in +
                                             (size_t(a.rank) * TCAP + u_ret) * R_RET_USE);
                if constexpr (kRetFp6) {
                  float amax = 0.f;
                  amax = f4_amax(v0, amax);
                  amax = f4_amax(v1, amax);
                  amax = f4_amax(v2, amax);
                  amax = f4_amax(v3, amax);
                  amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));
                  __nv_bfloat16 sc_b = __float2bfloat16_rn(amax * (1.f / 7.5f));
                  if (isfinite(amax) && __bfloat162float(sc_b) * 7.5f < amax) {
                    sc_b = __ushort_as_bfloat16(uint16_t(__bfloat16_as_ushort(sc_b) + 1u));
                  }
                  const float sc_f = __bfloat162float(sc_b);
                  const float inv = (sc_f > 1e-30f) ? (1.f / sc_f) : 0.f;
                  uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
                  pack_f4_e2m3(v0, inv, l0, h0);
                  pack_f4_e2m3(v1, inv, l1, h1);
                  pack_f4_e2m3(v2, inv, l2, h2);
                  pack_f4_e2m3(v3, inv, l3, h3);
                  const uint32_t lo_x = l0 | (l1 << 16);
                  const uint32_t lo_y = l2 | (l3 << 16);
                  const uint32_t hi_w = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
                  const uint32_t lo_px = __shfl_xor_sync(half_mask, lo_x, 1);
                  const uint32_t lo_py = __shfl_xor_sync(half_mask, lo_y, 1);
                  const int quad_leader = lane & ~3;
                  const uint32_t hi_0 = __shfl_sync(half_mask, hi_w, quad_leader + 0);
                  const uint32_t hi_2 = __shfl_sync(half_mask, hi_w, quad_leader + 2);
                  const uint32_t hi_3 = __shfl_sync(half_mask, hi_w, quad_leader + 3);
                  const int grp8_leader = lane & ~7;
                  const uint32_t sc_u16 = uint32_t(__bfloat16_as_ushort(sc_b));
                  const uint32_t sc1 = __shfl_sync(grp_mask, sc_u16, grp8_leader + 2);
                  const uint32_t sc2 = __shfl_sync(grp_mask, sc_u16, grp8_leader + 4);
                  const uint32_t sc3 = __shfl_sync(grp_mask, sc_u16, grp8_leader + 6);
                  const int mh = q_row >> 2;
                  const int q4 = q_row & 3;
                  const uint4 packed_q = (q4 == 1) ? make_uint4(hi_0, hi_w, hi_2, hi_3)
                                                   : make_uint4(lo_x, lo_y, lo_px, lo_py);
                  const int u4_off = mh * 3 + ((q4 == 0) ? 0 : ((q4 == 2) ? 1 : 2));
                  if (q4 != 3) {
                    st_cs_u4(reinterpret_cast<uint4*>(rrow + rb * 96) + u4_off, packed_q);
                  }
                  if (q_row == 0) {
                    uint2* const rsc = reinterpret_cast<uint2*>(rrow + Q_BYTES_FP6) + rb;
                    const uint32_t p0 = sc_u16 | (sc1 << 16);
                    const uint32_t p1 = sc2 | (sc3 << 16);
                    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(rsc), "r"(p0), "r"(p1)
                                 : "memory");
                  }
                } else {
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
                  const uint4 packed_q = make_uint4(pack_f4(v0, inv), pack_f4(v1, inv),
                                                    pack_f4(v2, inv), pack_f4(v3, inv));
                  const uint16_t sc_u16 = __bfloat16_as_ushort(sc_b);
                  const uint16_t sc1 = uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 4));
                  st_cs_u4(reinterpret_cast<uint4*>(rrow + rb * G::kM + q_row * 16), packed_q);
                  if (q_row == 0) {
                    uint32_t* const rsc = reinterpret_cast<uint32_t*>(rrow + H) + rb;
                    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(rsc),
                                 "r"(uint32_t(sc_u16) | (uint32_t(sc1) << 16))
                                 : "memory");
                  }
                }
              };

              // Pass 1: warp-broadcast (wt, wk) + immediate quant for hit_cnt==1 + local_fold for
              // hit_cnt>1
              const int grp_leader = lane & ~7;
              for (int tk = r_etid; tk < nrow; tk += 12) {
                uint32_t wt = 0u;
                float wk = 0.f;
                if (q_row == 0) {
                  int w0, i0;
                  token_src(gmap, el, r0 + tk, W, w0, i0);
                  const int r_pos = gmap->el_r_base[w0][el] + i0;
                  const uint2 st2 = __ldcg(stab2_in + size_t(w0) * MAX_R_DST + r_pos);
                  const uint32_t hc0 = st2.x & 0xFu;
                  uint32_t idx_val;
                  if (w0 == a.rank) {
                    idx_val = (st2.x >> 19) & 0x1FFFu;
                    wk = __uint_as_float(st2.y) * a.routed_scale;
                  } else {
                    idx_val = st2.y & 0xFFFFu;
                    wk = __bfloat162float(__ushort_as_bfloat16(uint16_t(st2.y >> 16))) *
                         a.routed_scale;
                  }
                  wt = (idx_val << 7) | (hc0 << 3) | uint32_t(w0);
                  s_row_wt[tk] = wt;
                }
                wt = __shfl_sync(grp_mask, wt, grp_leader);
                wk = __shfl_sync(grp_mask, wk, grp_leader);
                const int w = int(wt & 7u);
                const int hit_cnt = int((wt >> 3) & 15u);
                const int idx_val = int(wt >> 7);
                const int sw = (tk >> 1) & 3;
                const uint32_t row_off = epi_d_base + uint32_t(tk * 256);
                const uint4 u0 = ld_shared_u32x4(row_off + uint32_t(((2 * q_row) ^ sw) << 4));
                const uint4 u1 = ld_shared_u32x4(row_off + uint32_t(((2 * q_row + 1) ^ sw) << 4));
                float4 v0, v1, v2, v3;
                unpack_bf16x8_w(u0, wk, v0, v1);
                unpack_bf16x8_w(u1, wk, v2, v3);
                if (w == a.rank) {
                  const uint4 b0 = pack_bf16x8(v0, v1);
                  const uint4 b1 = pack_bf16x8(v2, v3);
                  uint4* const lf = reinterpret_cast<uint4*>(
                      a.local_fold + (size_t(w) * TCAP + idx_val) * H + rb * G::kM + q_row * 16);
                  if (hit_cnt == 1) {
                    st_cg_u4(lf, b0);
                    st_cg_u4(lf + 1, b1);
                  } else {
                    red_add_bf16x8(lf, b0);
                    red_add_bf16x8(lf + 1, b1);
                  }
                } else if (hit_cnt == 1) {
                  quant_to_gin_row(w, idx_val, v0, v1, v2, v3);
                  if (q_row == 0 && ((gin_mask >> w) & 1u)) {
                    s_send_list[atomicAdd(&s_n_gin_pack, 1)] = uint8_t(tk);
                  }
                } else {
                  const uint4 b0 = pack_bf16x8(v0, v1);
                  const uint4 b1 = pack_bf16x8(v2, v3);
                  uint4* const lf0 =
                      reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + idx_val) * H +
                                               rb * G::kM) +
                      q_row;
                  red_add_bf16x8(lf0, b0);
                  red_add_bf16x8(lf0 + 8, b1);
                }
              }
              fence_acq_rel_gpu();
              asm volatile("barrier.sync 14, 96;" ::: "memory");

              // Pass 1B: 1-fence fcnt completion check for folded remote routes (keyed by
              // ls-ordered u_ret!)
              for (int tk = etid; tk < nrow; tk += 96) {
                const uint32_t wt = s_row_wt[tk];
                const int w = int(wt & 7u);
                const int hit_cnt = int((wt >> 3) & 15u);
                if (w != a.rank && hit_cnt > 1) {
                  const int u_ret = int(wt >> 7);
                  int* const fc = a.fcnt + (size_t(w) * TCAP + u_ret) * nblk2 + rb;
                  if (atom_add_acq_rel_gpu(fc, 1) + 1 == hit_cnt) {
                    st_cg_u32(reinterpret_cast<uint32_t*>(fc), 0u);
                    s_send_list[atomicAdd(&s_n_gin_pack, 1)] = uint8_t(tk | 0x80u);
                  }
                }
              }
              asm volatile("barrier.sync 14, 96;" ::: "memory");

              // Pass 2: Read completed folded rows from local_fold, zero local_fold, quantize to
              // ret_pack_out[w][u_ret]
              const int n_send = s_n_gin_pack;
              for (int si = r_etid; si < n_send; si += 12) {
                const uint8_t ent = s_send_list[si];
                if (ent & 0x80u) {
                  const int tk = int(ent & 0x7Fu);
                  const uint32_t wt = s_row_wt[tk];
                  const int w = int(wt & 7u);
                  const int u_ret = int(wt >> 7);
                  uint4* const lf0 =
                      reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + u_ret) * H +
                                               rb * G::kM) +
                      q_row;
                  const uint4 r0_f = __ldcg(lf0);
                  const uint4 r1_f = __ldcg(lf0 + 8);
                  st_cs_u4(lf0, make_uint4(0u, 0u, 0u, 0u));
                  st_cs_u4(lf0 + 8, make_uint4(0u, 0u, 0u, 0u));
                  float4 v0, v1, v2, v3;
                  unpack_bf16x8_w(r0_f, 1.f, v0, v1);
                  unpack_bf16x8_w(r1_f, 1.f, v2, v3);
                  quant_to_gin_row(w, u_ret, v0, v1, v2, v3);
                }
              }
              fence_acq_rel_gpu();
              asm volatile("barrier.sync 14, 96;" ::: "memory");

              // Pass 3: Warp-aggregated dynamic-granularity (8/16/32-row) chunk readiness counter
              // in a.fcnt_sc!
              const size_t chk_stride = TCAP;
              for (int base = 0; base < n_send; base += 96) {
                const int si = base + etid;
                int key = -1;
                if (si < n_send) {
                  const int tk = int(s_send_list[si] & 0x7Fu);
                  const uint32_t wt = s_row_wt[tk];
                  const int w = int(wt & 7u);
                  if (w != a.rank && ((gin_mask >> w) & 1u)) {
                    const int exp_w = gmap->expect_ret[w];
                    const int rshift = calc_ret_shift(exp_w, eff_ret_pace(a, kHasGin, kIsFp8),
                                                      gmap->is_skewed != 0);
                    const int chk = int(wt >> 7) >> rshift;
                    key = (w << 16) | chk;
                  }
                }
                const unsigned eq = __match_any_sync(0xffffffffu, key);
                if (key >= 0) {
                  const int leader = __ffs(int(eq)) - 1;
                  if (lane == leader) {
                    const int cnt = __popc(eq);
                    const int w = key >> 16;
                    const int chk = key & 0xFFFF;
                    const int exp_w = gmap->expect_ret[w];
                    const int rshift = calc_ret_shift(exp_w, eff_ret_pace(a, kHasGin, kIsFp8),
                                                      gmap->is_skewed != 0);
                    const int rchk = 1 << rshift;
                    const int chk_rows = min(rchk, exp_w - (chk << rshift));
                    const int target = chk_rows * nblk2;
                    int* const cc = a.fcnt_sc + size_t(w) * chk_stride + chk;
                    if (atom_add_acq_rel_gpu(cc, cnt) + cnt == target) {
                      st_cg_u32(reinterpret_cast<uint32_t*>(cc), 0u);
                      const int qslot = atomicAdd(&a.ctrl->g_ret_head[w], 1);
                      st_rel_gpu_u64(a.g_ret_ring + size_t(w) * TCAP + qslot,
                                     (uint64_t(uint32_t(epoch)) << 32) | uint32_t(chk));
                    }
                  }
                }
              }
              asm volatile("barrier.sync 14, 96;" ::: "memory");
              if (is_last_ch && etid == 0) ++local_fc2_done;
            }

            mbar_arrive(epi_free);
          }

          if constexpr (!kHasGin) {
            if (etid == 0) {
              asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
              asm volatile("fence.proxy.async.global;" ::: "memory");
            }
          }
          if (etid == 0) s_local_fc2 = local_fc2_done;
        }
        __syncthreads();

        if (tid == 0) {
          if (has_lsa_peer)
            fence_acq_rel_sys();
          else
            fence_acq_rel_gpu();
          const int n_fc2_total = s_total_g * nblk2;
          const int local_fc2_done = s_local_fc2;
          bool is_last_fc2 = false;
          if (n_fc2_total == 0) {
            is_last_fc2 = (bid == n_comm_ctas);
          } else if (local_fc2_done > 0) {
            is_last_fc2 =
                (atom_add_acq_rel_gpu(&a.ctrl->l2_done, local_fc2_done) + local_fc2_done ==
                 n_fc2_total);
          }
          if (is_last_fc2) {
            if (a.record_ts) a.ctrl->ts[5] = gtime();
            if (has_lsa_peer) {
              fence_acq_rel_sys();
              for (int w = 0; w < W; ++w) {
                if (w == a.rank || ((gin_mask >> w) & 1u) != 0u) continue;
                int* pf = reinterpret_cast<int*>(a.peer_lsa[w] + a.off.lsa_ret_flag);
                st_rel_sys_i32(pf + a.rank, epoch);
              }
            }
            st_rel_gpu_i32(lsa_ret_flag + a.rank, epoch);
          }
        }
      }
    }
  }

  // ===============================================================================================
  // PHASE 5: Progressive Flat-v Combine (384 threads/CTA!)
  // ===============================================================================================
  __syncwarp(0xffffffffu);
  __syncthreads();
  const int comb_base = kHasGin ? n_comm_ctas : 0;
  if (!(kHasGin && bid < comb_base)) {
    if (tid == 0) {
      s_ok = wait_ge_i32(lsa_ret_flag + a.rank, epoch, false) ? 1 : 0;
      s_rem_ok = 1;
      unsigned rdy_mask = s_ok ? (1u << a.rank) : 0u;
      if (s_ok) {
        const unsigned fm0 = (1u << W) - 1u;
        const uint64_t t0_e = (T >= 512) ? gtime() : 0ull;
        while (true) {
          for (int w = 0; w < W; ++w) {
            if ((rdy_mask >> w) & 1u) continue;
            const int v = ((gin_mask >> w) & 1u) ? ld_acq_gpu_i32(&a.ctrl->ret_peer_ready[w])
                                                 : ld_acq_sys_i32(lsa_ret_flag + w);
            if (static_cast<int>(static_cast<unsigned>(v) - static_cast<unsigned>(epoch)) >= 0)
              rdy_mask |= (1u << w);
          }
          if (rdy_mask == fm0 || T < 512) break;
          const uint64_t el_ns = gtime() - t0_e;
          if ((rdy_mask != (1u << a.rank)) ? (el_ns >= 400ull) : (el_ns >= 600ull)) break;
          asm volatile("nanosleep.u32 32;");
        }
      }
      s_rem_rdy = int(rdy_mask);
    }
    __syncthreads();

    const bool local_ok = (s_ok != 0);
    const unsigned full_mask = (1u << W) - 1u;
    const unsigned early_mask = static_cast<unsigned>(s_rem_rdy);
    const int nvt = H / 8;
    const bool use_warp_comb = ((nvt & 31) == 0);
    const int nwc = nvt >> 5;
    const int NV = T * nvt;
    const int NW = T * nwc;
    const int n_comb = max(1, ncta - comb_base);
    const int wpc = (NW + n_comb - 1) / n_comb;
    const int wc0 = (bid >= comb_base) ? ((bid - comb_base) * wpc) : 0;
    const int wc1 = (bid >= comb_base) ? min(NW, wc0 + wpc) : 0;
    const int vpc = (NV + n_comb - 1) / n_comb;
    const int v0 =
        use_warp_comb ? (wc0 << 5) : ((bid >= comb_base) ? ((bid - comb_base) * vpc) : 0);
    const int v1 = use_warp_comb ? (wc1 << 5) : ((bid >= comb_base) ? min(NV, v0 + vpc) : 0);

    auto run_combine_pass = [&](unsigned peer_mask, bool read_prev_out, bool zero_local,
                                bool keep_out_l2) {
      const int tt0 = v0 / nvt;
      const int tt1 = (v1 - 1) / nvt + 1;
      constexpr int kCombMaxTok = 128;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      const uint16_t* const tok_u_slot = reinterpret_cast<const uint16_t*>(a.ret_stage);
      for (int tbase = tt0; tbase < tt1; tbase += kCombMaxTok) {
        const int ntk = min(kCombMaxTok, tt1 - tbase);
        unsigned* const s_owners = reinterpret_cast<unsigned*>(dyn);
        uint16_t* const s_uslot = reinterpret_cast<uint16_t*>(dyn + 512);
        for (int j = tid; j < ntk; j += kTmaThreads) {
          const int t = tbase + j;
          const int64_t* const ids = a.topk_ids + size_t(t) * TOPK;
          const uint16_t* const us_in = tok_u_slot + size_t(t) * 8;
          unsigned om = 0u;
          for (int k = 0; k < TOPK; ++k) {
            const int64_t id = ids[k];
            const int me = map_eid(a, id, we64);
            if (me >= 0) om |= 1u << (me / EL);
          }
          if constexpr (kHasGin) {
            for (int w = 0; w < W; ++w) s_uslot[j * 8 + w] = us_in[w];
          }
          s_owners[j] = om;
        }
        __syncthreads();
        if (use_warp_comb) {
          const int cwc0 = max(wc0, tbase * nwc);
          const int cwc1 = min(wc1, (tbase + ntk) * nwc);
          const int c_wid = tid >> 5;
          const int c_lane = tid & 31;
          constexpr int kCombMaxRem = kMaxWorld - 1;
          constexpr int kCombPeerBytes = kRetFp6 ? 208 : 272;
          constexpr int kCombBufBytes = kCombMaxRem * kCombPeerBytes;
          static_assert(2560 + kTmaTotalWarps * 2 * kCombBufBytes <= G::kWorkBytes,
                        "tma128 Phase 5 double buffer exceeds G::kWorkBytes");
          uint8_t* const s_wbuf_base = dyn + 2560 + c_wid * (2 * kCombBufBytes);
          int c_flip = 0;
          int cur_t = (cwc0 + c_wid) / nwc;
          int cur_chk = (cwc0 + c_wid) - cur_t * nwc;
          for (int wc = cwc0 + c_wid; wc < cwc1; wc += kTmaTotalWarps) {
            const int t = cur_t;
            const int chk = cur_chk;
            cur_chk += kTmaTotalWarps;
            while (cur_chk >= nwc) {
              cur_chk -= nwc;
              ++cur_t;
            }
            const int tj = t - tbase;
            const unsigned active = s_owners[tj] & peer_mask;
            if (read_prev_out && active == 0u) continue;
            const int hv = (chk << 5) | c_lane;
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
              if constexpr (kRetFp6) {
                const uint16_t* const us_row = s_uslot + tj * 8;
                const int off_q = chk * 192;
                const int off_sc = chk * 16;
                uint32_t w_pack = 0u;
                int np = 0;
                for (int w = 0; w < W; ++w) {
                  if (!((rem_act >> w) & 1u)) continue;
                  if constexpr (kHasGin) {
                    if (us_row[w] == 0xFFFFu) continue;
                  }
                  w_pack |= (uint32_t(w) << (np * 4));
                  ++np;
                }
                uint8_t* const s_wbuf = s_wbuf_base + c_flip * kCombBufBytes;
                c_flip ^= 1;
                const int tot_ld = np * 13;
                for (int idx = c_lane; idx < tot_ld; idx += 32) {
                  const int pi = (idx * 5042) >> 16;
                  const int li = idx - pi * 13;
                  const int w = int((w_pack >> (pi * 4)) & 0xFu);
                  const int slot_w = kHasGin ? int(us_row[w]) : t;
                  const uint8_t* const rrow = ret_in + (size_t(w) * TCAP + slot_w) * R_RET_USE;
                  const uint4* const src4 =
                      (li < 12) ? (reinterpret_cast<const uint4*>(rrow + off_q) + li)
                                : reinterpret_cast<const uint4*>(rrow + Q_BYTES_FP6 + off_sc);
                  reinterpret_cast<uint4*>(s_wbuf + pi * 208)[li] = __ldcg(src4);
                }
                __syncwarp();
                for (int pi = 0; pi < np; ++pi) {
                  const uint8_t* const pbuf = s_wbuf + pi * 208;
                  const uint8_t* const lb = pbuf + (c_lane >> 3) * 48;
                  const uint32_t lo32 = reinterpret_cast<const uint32_t*>(lb)[c_lane & 7];
                  const uint16_t hi16 = reinterpret_cast<const uint16_t*>(lb + 32)[c_lane & 7];
                  const uint16_t sc_u16 =
                      reinterpret_cast<const uint16_t*>(pbuf + 192)[c_lane >> 2];
                  const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                  dequant_fp6_e2m3_8(lo32, hi16, sc_f, s);
                }
              } else {
                const uint16_t* const us_row = s_uslot + tj * 8;
                const int off_q = chk << 8;
                const int off_sc = chk << 3;
                uint32_t w_pack = 0u;
                int np = 0;
                for (int w = 0; w < W; ++w) {
                  if (!((rem_act >> w) & 1u)) continue;
                  if constexpr (kHasGin) {
                    if (us_row[w] == 0xFFFFu) continue;
                  }
                  w_pack |= (uint32_t(w) << (np * 4));
                  ++np;
                }
                uint8_t* const s_wbuf = s_wbuf_base + c_flip * kCombBufBytes;
                c_flip ^= 1;
                const int tot_ld = np * 17;
                for (int idx = c_lane; idx < tot_ld; idx += 32) {
                  const int pi = (idx * 3856) >> 16;
                  const int li = idx - pi * 17;
                  const int w = int((w_pack >> (pi * 4)) & 0xFu);
                  uint8_t* const pbuf = s_wbuf + pi * 272;
                  const uint8_t* rbase;
                  const uint8_t* scbase;
                  if constexpr (!kHasGin) {
                    rbase = ret_in + (size_t(w) * TCAP + t) * H + off_q;
                    scbase =
                        ret_in + size_t(W) * TCAP * H + (size_t(w) * TCAP + t) * SC_BYTES + off_sc;
                  } else {
                    const uint8_t* const rrow =
                        ret_in + (size_t(w) * TCAP + int(us_row[w])) * R_RET;
                    rbase = rrow + off_q;
                    scbase = rrow + H + off_sc;
                  }
                  if (li < 16) {
                    reinterpret_cast<uint4*>(pbuf)[li] =
                        __ldcg(reinterpret_cast<const uint4*>(rbase) + li);
                  } else {
                    *reinterpret_cast<uint2*>(pbuf + 256) =
                        __ldcg(reinterpret_cast<const uint2*>(scbase));
                  }
                }
                __syncwarp();
                for (int pi = 0; pi < np; ++pi) {
                  const uint8_t* const pbuf = s_wbuf + pi * 272;
                  const uint2 q8 = reinterpret_cast<const uint2*>(pbuf)[c_lane];
                  const uint16_t sc_u16 =
                      reinterpret_cast<const uint16_t*>(pbuf + 256)[c_lane >> 3];
                  const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                  const int8_t* const qb = reinterpret_cast<const int8_t*>(&q8);
#pragma unroll
                  for (int r = 0; r < 8; ++r) s[r] += sc_f * float(qb[r]);
                }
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
            if (zero_local && has_local) {
              st_cs_u4(
                  reinterpret_cast<uint4*>(a.local_fold + (size_t(a.rank) * TCAP + t) * H + h8),
                  z4);
            }
          }
        } else {
          const int cv0 = max(v0, tbase * nvt);
          const int cv1 = min(v1, (tbase + ntk) * nvt);
          int v = cv0 + tid;
          if (v < cv1) {
            int t = v / nvt;
            int hv = v - t * nvt;
            for (; v < cv1; v += kTmaThreads) {
              const int tj = t - tbase;
              const unsigned active = s_owners[tj] & peer_mask;
              if (!(read_prev_out && active == 0u)) {
                const int h8 = hv << 3;
                __nv_bfloat16* const out_p = a.out + size_t(t) * H + h8;
                const __nv_bfloat16* const lf_p =
                    a.local_fold + (size_t(a.rank) * TCAP + t) * H + h8;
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
                  if constexpr (!kHasGin) {
                    if constexpr (kRetFp6) {
                      const int sc_col_fp6 = hv >> 2;
                      const int blk64 = hv >> 3;
                      const int sub = hv & 7;
                      for (int w = 0; w < W; ++w) {
                        if (!((rem_act >> w) & 1u)) continue;
                        const uint8_t* const rrow = ret_in + (size_t(w) * TCAP + t) * R_RET_USE;
                        const uint8_t* const rblk = rrow + blk64 * 48;
                        const uint16_t sc_u16 = __ldcg(
                            reinterpret_cast<const uint16_t*>(rrow + Q_BYTES_FP6) + sc_col_fp6);
                        const uint32_t lo32 = __ldcg(reinterpret_cast<const uint32_t*>(rblk) + sub);
                        const uint16_t hi16 =
                            __ldcg(reinterpret_cast<const uint16_t*>(rblk + 32) + sub);
                        const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                        dequant_fp6_e2m3_8(lo32, hi16, sc_f, s);
                      }
                    } else {
                      for (int w = 0; w < W; ++w) {
                        if (!((rem_act >> w) & 1u)) continue;
                        const uint8_t* const rrow = ret_in + (size_t(w) * TCAP + t) * H;
                        const uint16_t* const rsc = reinterpret_cast<const uint16_t*>(
                            ret_in + size_t(W) * TCAP * H + (size_t(w) * TCAP + t) * SC_BYTES);
                        const uint16_t sc_u16 = __ldcg(rsc + sc_col);
                        const uint2 q8 = __ldcg(reinterpret_cast<const uint2*>(rrow + h8));
                        const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                        const int8_t* const qb = reinterpret_cast<const int8_t*>(&q8);
#pragma unroll
                        for (int r = 0; r < 8; ++r) s[r] += sc_f * float(qb[r]);
                      }
                    }
                  } else if constexpr (kRetFp6) {
                    const uint16_t* const us_row = s_uslot + tj * 8;
                    const int sc_col_fp6 = hv >> 2;
                    const int blk64 = hv >> 3;
                    const int sub = hv & 7;
                    for (int w = 0; w < W; ++w) {
                      if (!((rem_act >> w) & 1u)) continue;
                      const uint16_t u_ret = us_row[w];
                      if (u_ret == 0xFFFFu) continue;
                      const uint8_t* const rrow = ret_in + (size_t(w) * TCAP + u_ret) * R_RET_USE;
                      const uint8_t* const rblk = rrow + blk64 * 48;
                      const uint16_t sc_u16 = __ldcg(
                          reinterpret_cast<const uint16_t*>(rrow + Q_BYTES_FP6) + sc_col_fp6);
                      const uint32_t lo32 = __ldcg(reinterpret_cast<const uint32_t*>(rblk) + sub);
                      const uint16_t hi16 =
                          __ldcg(reinterpret_cast<const uint16_t*>(rblk + 32) + sub);
                      const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                      dequant_fp6_e2m3_8(lo32, hi16, sc_f, s);
                    }
                  } else {
                    const uint16_t* const us_row = s_uslot + tj * 8;
                    for (int w = 0; w < W; ++w) {
                      if (!((rem_act >> w) & 1u)) continue;
                      const uint16_t u_ret = us_row[w];
                      if (u_ret == 0xFFFFu) continue;
                      const uint8_t* const rrow = ret_in + (size_t(w) * TCAP + u_ret) * R_RET;
                      const uint16_t sc_u16 =
                          __ldcg(reinterpret_cast<const uint16_t*>(rrow + H) + sc_col);
                      const uint2 q8 = __ldcg(reinterpret_cast<const uint2*>(rrow + h8));
                      const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                      const int8_t* const qb = reinterpret_cast<const int8_t*>(&q8);
#pragma unroll
                      for (int r = 0; r < 8; ++r) s[r] += sc_f * float(qb[r]);
                    }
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
                if (zero_local && has_local) {
                  st_cs_u4(
                      reinterpret_cast<uint4*>(a.local_fold + (size_t(a.rank) * TCAP + t) * H + h8),
                      z4);
                }
              }
              hv += kTmaThreads;
              while (hv >= nvt) {
                hv -= nvt;
                ++t;
              }
            }
          }
        }
        __syncthreads();
      }
    };

    unsigned done_mask = 0u;
    bool all_ok = local_ok;
    if (local_ok) {
      const uint64_t t0_comb = gtime();
      unsigned batch_mask = early_mask;
      while (done_mask != full_mask) {
        if (done_mask != 0u) {
          if (tid == 0) {
            unsigned rdy = 0u;
            int ok_loop = 1;
            const unsigned rem = full_mask & ~done_mask;
            uint64_t t_first = 0ull;
            while (true) {
              rdy = 0u;
              for (int w = 0; w < W; ++w) {
                if (!((rem >> w) & 1u)) continue;
                const int v = ((gin_mask >> w) & 1u) ? ld_acq_gpu_i32(&a.ctrl->ret_peer_ready[w])
                                                     : ld_acq_sys_i32(lsa_ret_flag + w);
                if (static_cast<int>(static_cast<unsigned>(v) - static_cast<unsigned>(epoch)) >= 0)
                  rdy |= (1u << w);
              }
              if (rdy == rem) break;
              const uint64_t now = gtime();
              if (rdy != 0u) {
                if (t_first == 0ull)
                  t_first = now;
                else if (now - t_first >= 800ull)
                  break;
              }
              if (now - t0_comb > kSpinNs) {
                ok_loop = 0;
                break;
              }
              asm volatile("nanosleep.u32 32;");
            }
            s_rem_rdy = int(rdy);
            s_rem_ok = ok_loop;
          }
          __syncthreads();
          if (s_rem_ok == 0) {
            all_ok = false;
            break;
          }
          batch_mask = static_cast<unsigned>(s_rem_rdy);
        }
        const unsigned next_done = done_mask | batch_mask;
        if (v0 < v1 && batch_mask != 0u) {
          run_combine_pass(batch_mask,
                           /*read_prev_out=*/(done_mask != 0u),
                           /*zero_local=*/((batch_mask >> a.rank) & 1u) != 0u,
                           /*keep_out_l2=*/(next_done != full_mask));
        }
        done_mask = next_done;
        __syncthreads();
      }
    }
    if (!all_ok && tid == 0) {
      atomicCAS(&a.ctrl->err_code, 0, kErrRetWait);
      atomicAdd(&a.ctrl->err_count, 1);
    }
    __syncthreads();
  }

  // ===============================================================================================
  // PHASE 6: Last CTA resets per-epoch counters + World GIN Exit Barrier
  // ===============================================================================================
  if (tid == 0) {
    fence_acq_rel_gpu();
    s_ok = (atomicAdd(&a.ctrl->exit_bar, 1) == ncta - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_ok) {
    const bool gmap_ok = (a.ctrl->gmap_ready == epoch && a.ctrl->gmap_err != epoch);
    const int act_reset = gmap_ok ? a.gmap->act_el : 0;
    const int tg_reset = (gmap_ok && act_reset > 0) ? a.gmap->grp_prefix[act_reset] : 0;
    for (int i = tid; i < tg_reset; i += kTmaThreads) a.grp_l1_done[i] = 0;
    if (tid < W) {
      a.ctrl->g_ret_head[tid] = 0;
      a.ctrl->g_ret_tail[tid] = 0;
      a.ctrl->lsa_ret_done[tid] = 0;
      a.ctrl->disp_pack_prog[tid] = 0;
      a.ctrl->p2p_peer_grant[tid] = 0;
    }
    if (tid == 0) {
      a.ctrl->queue = 0;
      a.ctrl->scat_q = 0;
      a.ctrl->scat_q1 = 0;
      a.ctrl->l2_done = 0;
      a.ctrl->exit_bar = 0;
      a.ctrl->p1d_bar[0] = 0;
      a.ctrl->p2p_active_peers = 0;
      a.ctrl->p2p_wave_done = 0;
      if (a.record_ts) a.ctrl->ts[7] = gtime();
    }
    __syncthreads();
    if (tid == 0) s_ok = (ld_acq_gpu_i32(&a.ctrl->err_count) != s_err_entry) ? 2 : 1;
    __syncthreads();
    if (W > 1 && s_ok == 1 && a.zero_barrier == 0) {
      if constexpr (kHasGin) {
        ncclGinBarrier(ncclCoopCta(), ncclGinAllContexts(*a.dev_comm), ncclTeamTagWorld(), 0,
                       cuda::memory_order_acq_rel, ncclGinFenceLevel::None);
      } else {
        if (tid == 0) {
          fence_acq_rel_sys();
          for (int w = 0; w < W; ++w) {
            if (w != a.rank) {
              st_rel_sys_i32(reinterpret_cast<int*>(a.peer_lsa[w] + a.off.lsa_exit_flag) + a.rank,
                             epoch);
            }
          }
          int* const my_ef = reinterpret_cast<int*>(a.sym_local + a.off.lsa_exit_flag);
          for (int w = 0; w < W; ++w) {
            if (w != a.rank) wait_ge_i32(my_ef + w, epoch, true);
          }
        }
        __syncthreads();
      }
    }
    if (tid == 0) {
      if (a.record_ts) a.ctrl->ts[8] = gtime();
      if constexpr (kHasGin) {
        for (int w = 0; w < W; ++w) {
          if ((gin_mask >> w) & 1u) {
            a.ctrl->gin_ep[w] += 1ull;
            a.ctrl->gin_ep_prog[w] += 1ull;
            if (c_gin >= 2) a.ctrl->gin_ep_r1[w] += 1ull;
            if (gmap_ok) a.ctrl->gin_disp_u_base[w] += uint64_t(a.gmap->expect_ret[w]);
          }
        }
      }
      a.ctrl->epoch = epoch;
      fence_acq_rel_gpu();
    }
  }
}

}  // namespace fused_ep
