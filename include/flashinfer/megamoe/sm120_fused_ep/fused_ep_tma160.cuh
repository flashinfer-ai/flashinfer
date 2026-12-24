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
// fused_ep_tma160.cuh: TileMode::kTmaX160 (9-Warp Decoupled W/X 2D-TMA M=128, R=160)
//   Unified GIN/Hybrid & Pure-LSA high-throughput kernel for SM120 mid/large-B:
//     - 9 warps (288 threads, 1 CTA/SM -> 224 regs/thread SM120 budget, 0 B spills!):
//       * Warps 0..7 (256 threads): 4x2 (M x N) Math Warps (32 W rows x up to 80 tok rows, kActP in
//       {0..5})
//                                   AND 256-thread Inline Epilogue (2.67x faster than 96-thr
//                                   tma128!)
//       * Warp  8    ( 32 threads): Dedicated Decoupled Producer Warp
//                                   (2D-TMA W + 512B cp.async sfa into W_ring || 2D-TMA X + 640B
//                                   cp.async sfb into X_ring)
//     - Decoupled SMEM rings (<= 101,376 B SM120 opt-in budget):
//       * FP8: kSW=3 W_ring (49,152 B) + kSX=2 X_ring (40,960 B, aliased with s_epi_d) -> 94,320 B
//              W_ring is 100% DISJOINT from s_epi_d: Producer preloads min(3, nst) stages of next
//              tile's cold-DRAM W + sfa DURING current tile's 256-thread Epilogue!
//       * FP4: kSW=4 W_ring (32,768 B) + kSX=2 X_ring (20,480 B) + DISJOINT s_epi_d (40,960 B) ->
//       99,072 B
//              Producer preloads both W and X continuously with zero epilogue wait!
//     - Dedicated Scatter CTAs (8 for T<256, 16 for T>=256) scatter incoming chunks in parallel
//     with GEMM,
//       then fall through directly into the 9-warp GEMM queue!
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nccl_device.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace fused_ep {

constexpr int kTma160MathWarps = 8;
constexpr int kTma160ProdWarp = 8;
constexpr int kTma160TotalWarps = 9;
constexpr int kTma160Threads = kTma160TotalWarps * 32;  // 288 threads/CTA, 1 CTA/SM -> 224 regs/thr

template <ActDtype kAct, bool kHwUnpack = false>
struct FusedEpTma160Geo {
  static constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  static constexpr bool kHwUnpackFp8 = kIsFp8 && kHwUnpack;
  static constexpr int kM = 128;
  static constexpr int kR = 160;
  static constexpr int kSW =
      kHwUnpackFp8 ? 3 : 4;      // 3-stage FP8 16U4 W, 4-stage UINT8 W (FP4 & FP8 SW-unpack)
  static constexpr int kSX = 2;  // 2-stage X (L2-resident!)
  static constexpr bool kSharedEpiX =
      kIsFp8;  // FP8 aliases 40KB s_epi_d onto X_ring; FP4 is disjoint

  static constexpr int kWRowBytes =
      kHwUnpackFp8 ? 128 : 64;               // 16U4 SW128 (HW FP8) vs UINT8 SW64 (FP4 & SW FP8)
  static constexpr int kWTxBytes = kM * 64;  // 8192 B DRAM tx for both!
  static constexpr int kXRowBytes = kIsFp8 ? 128 : 64;  // SW128 (FP8) vs SW64 (FP4)
  static constexpr int kXChunkRows = 32;  // 32-row TMA chunks (multiple of 8-row swizzle)
  static constexpr int kXChunkBytes = kXChunkRows * kXRowBytes;  // 2048 B (FP4) or 4096 B (FP8)
  static constexpr int kXTxBytes = kR * kXRowBytes;  // max 10240 B (FP4) or 20480 B (FP8)
  static constexpr int kWBytes = kM * kWRowBytes;    // 8192 B (FP4) or 16384 B (FP8)
  static constexpr int kXBytes = kR * kXRowBytes;    // 10240 B (FP4) or 20480 B (FP8)

  static constexpr int kWRingOff = 0;
  static constexpr int kWRingBytes = kSW * kWBytes;              // 32768 B (FP4) or 49152 B (FP8)
  static constexpr int kXRingOff = kWRingBytes;                  // 1024B aligned
  static constexpr int kXRingBytes = kSX * kXBytes;              // 20480 B (FP4) or 40960 B (FP8)
  static constexpr int kRingsBytes = kWRingBytes + kXRingBytes;  // 53248 B (FP4) or 90112 B (FP8)
  static constexpr int kWorkBytes = kRingsBytes;  // scratch region for Phase 1/2/3/4A/5

  static constexpr int kSfaOff = kRingsBytes;          // 53248 B (FP4) or 90112 B (FP8)
  static constexpr int kSfaBytes = kSW * 512;          // 2048 B (FP4) or 1536 B (FP8)
  static constexpr int kSfbOff = kSfaOff + kSfaBytes;  // 55296 B (FP4) or 91648 B (FP8)
  static constexpr int kSfbBytes = kSX * (kR * 4);     // 1280 B (both)

  static constexpr int kBarOff = (kSfbOff + kSfbBytes + 15) & ~15;
  static constexpr int kBarBytes = (2 * kSW + 2 * kSX + 5) * 8;  // 120 B (FP8) or 136 B (FP4)
  static constexpr int kScalOff = (kBarOff + kBarBytes + 15) & ~15;
  static constexpr int kScalBytes = 80;  // 20 ints
  static constexpr int kTaskOff = kScalOff + kScalBytes;
  static constexpr int kTaskBytes = 2 * int(sizeof(TmaTask));  // 64 B
  static constexpr int kEpiMetaOff = (kTaskOff + kTaskBytes + 15) & ~15;
  static constexpr int kEpiMetaBytes = kR * 4;  // uint32_t s_row_wt[160] = 640 B
  static constexpr int kEpiWkOff = kEpiMetaOff + kEpiMetaBytes;
  static constexpr int kEpiWkBytes = kR * 4;  // float s_row_wk[160] = 640 B
  static constexpr int kLsaListOff = kEpiWkOff + kEpiWkBytes;
  static constexpr int kLsaListBytes =
      kR * 2 + kR;  // uint16_t s_send_list[160] + uint8_t s_sc_flush[160] = 480 B
  static constexpr int kProfOff = (kLsaListOff + kLsaListBytes + 15) & ~15;
  static constexpr int kProfBytes = 22 * 8;  // uint64_t s_prof[20] + 2 scratch = 176 B

  static constexpr int kEpiDBytes = kR * 256;  // Always 1-pass 40960 B s_epi_d
  static constexpr int kEpiDOff = kSharedEpiX ? kXRingOff : ((kProfOff + kProfBytes + 127) & ~127);
  static constexpr int kSmemBytes =
      kSharedEpiX ? ((kProfOff + kProfBytes + 15) & ~15) : (kEpiDOff + kEpiDBytes);

  static_assert(kSmemBytes <= 101376, "FusedEpTma160Geo SMEM exceeds SM120 99KB opt-in budget");
  static_assert(!kSharedEpiX || kEpiDBytes <= kXRingBytes,
                "FusedEpTma160Geo aliased s_epi_d exceeds X_ring");
};

// pack_f4_e2m3 / dequant_fp6_e2m3_8 moved to fused_ep.cuh

template <bool kHasGin, ActDtype kAct, bool kRetFp6 = false, bool kHwUnpack = false>
__global__ void __launch_bounds__(kTma160Threads, 1)
    fused_ep_tma160_kernel(const __grid_constant__ FusedEpArgs a) {
  // static_assert(!kRetFp6 || kHasGin, "kRetFp6 requires kHasGin=true (pure all-GIN)");
  using G = FusedEpTma160Geo<kAct, kHwUnpack>;
  constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  extern __shared__ __align__(1024) uint8_t dyn[];
  auto get_sbase = [&]() __attribute__((always_inline)) -> uint32_t { return smem_u32(dyn); };
  constexpr uint32_t kOffWFull = uint32_t(G::kBarOff);
  constexpr uint32_t kOffWEmpty = kOffWFull + uint32_t(G::kSW * 8);
  constexpr uint32_t kOffXFull = kOffWEmpty + uint32_t(G::kSW * 8);
  constexpr uint32_t kOffXEmpty = kOffXFull + uint32_t(G::kSX * 8);
  constexpr uint32_t kOffTaskFull = kOffXEmpty + uint32_t(G::kSX * 8);
  constexpr uint32_t kOffTaskFree = kOffTaskFull + 16u;
  constexpr uint32_t kOffXEpiFree = kOffTaskFree + 16u;
  auto wfull_at = [&](uint32_t idx)
                      __attribute__((always_inline)) { return get_sbase() + kOffWFull + idx * 8u; };
  auto wempty_at = [&](uint32_t idx) __attribute__((always_inline)) {
    return get_sbase() + kOffWEmpty + idx * 8u;
  };
  auto xfull_at = [&](uint32_t idx)
                      __attribute__((always_inline)) { return get_sbase() + kOffXFull + idx * 8u; };
  auto xempty_at = [&](uint32_t idx) __attribute__((always_inline)) {
    return get_sbase() + kOffXEmpty + idx * 8u;
  };
  auto task_full_at = [&](uint32_t idx) __attribute__((always_inline)) {
    return get_sbase() + kOffTaskFull + idx * 8u;
  };
  auto task_free_at = [&](uint32_t idx) __attribute__((always_inline)) {
    return get_sbase() + kOffTaskFree + idx * 8u;
  };
  auto x_epi_free_bar = [&]() __attribute__((always_inline)) { return get_sbase() + kOffXEpiFree; };

  int* const s_scal = reinterpret_cast<int*>(dyn + G::kScalOff);
  int& s_epoch = s_scal[0];
  int& s_ok = s_scal[1];
  int& s_err_entry = s_scal[2];
  int& s_rem_rdy = s_scal[3];
  int& s_rem_ok = s_scal[4];
  int& s_total_g = s_scal[5];
  int& s_lag = s_scal[6];
  int& s_total_items = s_scal[7];
  int& s_local_fc2 = s_scal[8];
  int& s_n_gin_pack = s_scal[9];
  int& s_total_ch = s_scal[10];
  int& s_sc_id = s_scal[11];
  int& s_n_sc_flush = s_scal[12];
  int& s_has_rem_fold = s_scal[13];
  int& s_n_fold_done = s_scal[14];

  TmaTask* const s_task = reinterpret_cast<TmaTask*>(dyn + G::kTaskOff);
  uint64_t* const s_prof = reinterpret_cast<uint64_t*>(dyn + G::kProfOff);

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = int(blockIdx.x);
  auto get_ncta = [&]() __attribute__((always_inline)) {
    int v;
    asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(v));
    return v;
  };
  const int W = a.W, EL = a.EL, H = a.H, I = a.I, T = a.T, TOPK = a.TOPK, TCAP = a.TCAP;
  auto get_MS = [&]() __attribute__((always_inline)) { return meta_ints(a.EL); };
  auto get_MS_LSA = [&]() __attribute__((always_inline)) { return meta_ints_lsa(a.EL); };
  auto get_act_stride = [&]() __attribute__((always_inline)) { return kIsFp8 ? a.H : (a.H >> 1); };
  auto get_inter_stride = [&]()
                              __attribute__((always_inline)) { return kIsFp8 ? a.I : (a.I >> 1); };
  auto get_RX = [&]() __attribute__((always_inline)) {
    return int(kIsFp8 ? disp_row_bytes_fp8(a.H) : disp_row_bytes_fp4(a.H));
  };
  auto get_R_RET = [&]() __attribute__((always_inline)) { return int(ret_row_bytes(a.H)); };
  auto get_SC_BYTES = [&]() __attribute__((always_inline)) { return int(ret_scale_bytes(a.H)); };
  auto get_Q_BYTES_FP6 = [&]() __attribute__((always_inline)) { return (a.H * 3) >> 2; };
  auto get_SC_BYTES_FP6 = [&]() __attribute__((always_inline)) {
    return (((a.H >> 5) * 2) + 15) & ~15;
  };
  auto get_R_RET_FP6 = [&]() __attribute__((always_inline)) {
    return get_Q_BYTES_FP6() + get_SC_BYTES_FP6();
  };
  auto get_R_RET_GIN = [&]() __attribute__((always_inline)) {
    return kRetFp6 ? get_R_RET_FP6() : get_R_RET();
  };
  auto get_MAX_R_DST = [&]() __attribute__((always_inline)) { return a.TCAP * a.TOPK; };
  const uint32_t gin_mask = a.gin_mask;
  auto get_has_lsa_peer = [&]() __attribute__((always_inline)) {
    return ((((1u << a.W) - 1u) & ~(1u << a.rank) & ~a.gin_mask) != 0u);
  };

  if (tid == 0) {
    prefetch_tmap(&a.w1_tmap);
    prefetch_tmap(&a.w2_tmap);
    prefetch_tmap(&a.x_tmap);
    prefetch_tmap(&a.inter_tmap);
#pragma unroll
    for (int st = 0; st < G::kSW; ++st) {
      mbar_init(wfull_at(st), 1 + 32);
      mbar_init(wempty_at(st), kTma160MathWarps);
    }
#pragma unroll
    for (int st = 0; st < G::kSX; ++st) {
      mbar_init(xfull_at(st), 1 + 32);
      mbar_init(xempty_at(st), kTma160MathWarps);
    }
    mbar_init(task_full_at(0), 1);
    mbar_init(task_full_at(1), 1);
    mbar_init(task_free_at(0), kTma160MathWarps);
    mbar_init(task_free_at(1), kTma160MathWarps);
    mbar_init(x_epi_free_bar(), kTma160MathWarps);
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
    s_scal[15] = cg;
    s_scal[16] = nc;
    {
      const uint32_t all_rem_m = ((1u << W) - 1u) & ~(1u << a.rank);
      const uint32_t lsa_rem_m = all_rem_m & ~gin_mask;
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
      s_scal[17] = p2p_fl;
      s_scal[18] = nl;
      s_scal[19] = n_intra;
    }
    if (bid == 0 && a.record_ts) a.ctrl->ts[0] = gtime();
  }
  __syncthreads();
  auto get_c_gin = [&]() __attribute__((always_inline)) { return s_scal[15]; };
  auto get_n_comm_ctas = [&]() __attribute__((always_inline)) { return s_scal[16]; };
  auto get_epoch = [&]() __attribute__((always_inline)) { return s_epoch; };
  auto get_db_slot = [&]() __attribute__((always_inline)) -> size_t {
    return (a.zero_barrier != 0) ? size_t(s_epoch & 1) : 0u;
  };
  auto get_off_stab2_in = [&]() __attribute__((always_inline)) {
    return a.off.stab2_in + get_db_slot() * a.off.stab2_in_stride;
  };
  auto get_off_disp_in = [&]() __attribute__((always_inline)) {
    return a.off.disp_in + get_db_slot() * a.off.disp_in_stride;
  };
  auto get_off_ret_in = [&]() __attribute__((always_inline)) {
    return a.off.ret_in + get_db_slot() * a.off.ret_in_stride;
  };
  auto get_off_lsa_disp_prog = [&]() __attribute__((always_inline)) {
    return a.off.lsa_disp_prog + get_db_slot() * a.off.lsa_disp_prog_stride;
  };
  auto get_meta_out = [&]() __attribute__((always_inline)) {
    return reinterpret_cast<int*>(a.sym_local + a.off.meta_out);
  };
  auto get_meta_in = [&]() __attribute__((always_inline)) {
    return reinterpret_cast<int*>(a.sym_local + a.off.meta_in);
  };
  auto get_stab2_out = [&]() __attribute__((always_inline)) {
    return reinterpret_cast<uint2*>(a.sym_local + a.off.stab2_out);
  };
  auto get_stab2_in = [&]() __attribute__((always_inline)) {
    return reinterpret_cast<uint2*>(a.sym_local + get_off_stab2_in());
  };
  auto get_disp_out = [&]() __attribute__((always_inline)) { return a.sym_local + a.off.disp_out; };
  auto get_disp_in = [&]()
                         __attribute__((always_inline)) { return a.sym_local + get_off_disp_in(); };
  auto get_ret_pack_out = [&]() __attribute__((always_inline)) {
    return a.sym_local + a.off.ret_pack_out;
  };
  auto get_ret_in = [&]() __attribute__((always_inline)) { return a.sym_local + get_off_ret_in(); };
  auto get_lsa_meta_flag = [&]() __attribute__((always_inline)) {
    return reinterpret_cast<int*>(a.sym_local + a.off.lsa_meta_flag);
  };
  auto get_lsa_disp_prog = [&]() __attribute__((always_inline)) {
    return reinterpret_cast<uint64_t*>(a.sym_local + get_off_lsa_disp_prog());
  };
  auto get_lsa_ret_flag = [&]() __attribute__((always_inline)) {
    return reinterpret_cast<int*>(a.sym_local + a.off.lsa_ret_flag);
  };
  auto get_gin_mhalf = [&]() __attribute__((always_inline)) {
    return (s_epoch & 1) * W * get_MS_LSA();
  };

  // ===============================================================================================
  // PHASE 1: Zero-grid.sync W tail CTAs build meta + stab2 + u_tok_map (384 threads/CTA!)
  // ===============================================================================================
  {
    const int d = get_ncta() - 1 - bid;
    if (d >= 0 && d < W) {
      int* const s_el_cnt = reinterpret_cast<int*>(dyn);
      int* const s_u_cnt = s_el_cnt + kMaxEl;
      int* const s_el_cur = s_u_cnt + kMaxEl;
      int* const s_u_cur = s_el_cur + kMaxEl;
      int* const s_ls_cnt = s_u_cur + kMaxEl;
      int* const s_ls_cur = s_ls_cnt + kMaxEl;
      int* const s_el_rank = s_ls_cur + kMaxEl;
      int* const s_d_skew = s_el_rank + kMaxEl;
      int16_t* const s_ids = reinterpret_cast<int16_t*>(dyn + 6144);
      for (int u = tid; u < EL; u += kTma160Threads) {
        s_el_cnt[u] = s_u_cnt[u] = s_ls_cnt[u] = 0;
      }
      __syncthreads();
      constexpr int kTileT0 = 288;
      for (int tbase = 0; tbase < T; tbase += kTileT0) {
        const int ntk = min(kTileT0, T - tbase);
        const int ntot = ntk * TOPK;
        const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
        for (int u = tid; u < ntot; u += kTma160Threads) {
          const int64_t id = g_ids[u];
          s_ids[u] = static_cast<int16_t>(map_eid(a, id, int64_t(W * EL)));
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
              for (int j = 0; j < k; ++j)
                if (er[j] == e) e = -1;
            }
            er[k] = e;
          }
          int fs = EL;
          int ls = -1;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            const int e = er[k];
            if (e < 0) continue;
            const int own = e / EL;
            if (own == d) {
              const int loc = e - d * EL;
              atomic_add_smem_agg(s_el_cnt, loc);
              fs = min(fs, loc);
              ls = max(ls, loc);
            }
          }
          if (fs < EL) {
            atomic_add_smem_agg(s_u_cnt, fs);
            if constexpr (kHasGin) {
              if (d != a.rank) atomic_add_smem_agg(s_ls_cnt, ls);
            }
          }
        }
        __syncthreads();
      }
      if (warp == 0) {
        int tot_c = 0, max_c = 0, act_e = 0;
        for (int base = 0; base < EL; base += 32) {
          const int el = base + lane;
          const int c = (el < EL) ? s_el_cnt[el] : 0;
          tot_c += c;
          max_c = max(max_c, c);
          act_e += (c > 0) ? 1 : 0;
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
          tot_c += __shfl_xor_sync(0xffffffffu, tot_c, o);
          max_c = max(max_c, __shfl_xor_sync(0xffffffffu, max_c, o));
          act_e += __shfl_xor_sync(0xffffffffu, act_e, o);
        }
        if (lane == 0) {
          s_d_skew[0] =
              (d != a.rank && max_c >= 24 && (max_c * act_e > tot_c * 2 || act_e * 4 < EL * 3)) ? 1
                                                                                                : 0;
          s_d_skew[1] = act_e;
        }
      }
      __syncthreads();
      const int omode = tune_ord_mode(a);
      const bool force_id_ord = (omode != 2);
      const bool d_skew = !force_id_ord && (s_d_skew[0] != 0);
      if (d_skew) {
        const int act_e = s_d_skew[1];
        const int peak = (act_e * 3) / 8;
        for (int el = tid; el < EL; el += kTma160Threads) {
          const int ce = s_el_cnt[el];
          int rk = 0;
          for (int j = 0; j < EL; ++j) {
            const int cj = s_el_cnt[j];
            if (cj > ce || (cj == ce && j < el)) ++rk;
          }
          int pos = rk;
          if (rk < act_e) {
            pos = (rk >= act_e - peak) ? (act_e - 1 - rk) : (peak + rk);
          }
          s_el_rank[el] = pos;
          s_u_cnt[el] = 0;
          s_ls_cnt[el] = 0;
        }
        __syncthreads();
        for (int tbase = 0; tbase < T; tbase += kTileT0) {
          const int ntk = min(kTileT0, T - tbase);
          const int ntot = ntk * TOPK;
          const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
          for (int u = tid; u < ntot; u += kTma160Threads) {
            const int64_t id = g_ids[u];
            s_ids[u] = static_cast<int16_t>(map_eid(a, id, int64_t(W * EL)));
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
                for (int j = 0; j < k; ++j)
                  if (er[j] == e) e = -1;
              }
              er[k] = e;
            }
            int fs = EL;
            int ls = -1;
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              const int e = er[k];
              if (e < 0) continue;
              const int own = e / EL;
              if (own == d) {
                const int rk = s_el_rank[e - d * EL];
                fs = min(fs, rk);
                ls = max(ls, rk);
              }
            }
            if (fs < EL) {
              atomic_add_smem_agg(s_u_cnt, fs);
              if constexpr (kHasGin) {
                atomic_add_smem_agg(s_ls_cnt, ls);
              }
            }
          }
          __syncthreads();
        }
      }
      const bool d_is_gin = (d != a.rank) && (((gin_mask >> d) & 1u) != 0u);
      int* const mo = (d == a.rank)
                          ? (get_meta_in() + get_gin_mhalf() + size_t(a.rank) * get_MS())
                          : (d_is_gin ? (get_meta_out() + size_t(d) * get_MS())
                                      : (reinterpret_cast<int*>(a.peer_lsa[d] + a.off.meta_in) +
                                         get_gin_mhalf() + size_t(a.rank) * get_MS()));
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
          mo[EL + 3] = proto_sig_v10(9, 0, int(kAct), H >> 8, TOPK, EL);
          a.ctrl->g_peer_u_tot[d] = u_run;
          a.ctrl->g_peer_r_tot[d] = r_run;
        }
      }
      __syncthreads();
      uint2* const st_dst =
          (d == a.rank)
              ? (get_stab2_in() + size_t(a.rank) * get_MAX_R_DST())
              : (d_is_gin ? (get_stab2_out() + size_t(d) * get_MAX_R_DST())
                          : (reinterpret_cast<uint2*>(a.peer_lsa[d] + get_off_stab2_in()) +
                             size_t(a.rank) * get_MAX_R_DST()));
      constexpr int kTileT1 = 288;
      uint32_t* const s_w = reinterpret_cast<uint32_t*>(dyn + 12288);
      for (int tbase = 0; tbase < T; tbase += kTileT1) {
        const int ntk = min(kTileT1, T - tbase);
        const int ntot = ntk * TOPK;
        const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
        const uint32_t* const g_w =
            reinterpret_cast<const uint32_t*>(a.topk_w + size_t(tbase) * TOPK);
        for (int u = tid; u < ntot; u += kTma160Threads) {
          const int64_t id = g_ids[u];
          s_ids[u] = static_cast<int16_t>(map_eid(a, id, int64_t(W * EL)));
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
              for (int j = 0; j < k; ++j)
                if (er[j] == e) e = -1;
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
              const int rk = d_skew ? s_el_rank[loc] : loc;
              fs = min(fs, rk);
              ls = max(ls, rk);
              ++hit_cnt;
            }
          }
          uint16_t* const tok_u_slot = reinterpret_cast<uint16_t*>(a.ret_stage);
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
      if (d == a.rank) {
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
          st_rel_gpu_i32(&a.ctrl->local_meta_flag, get_epoch());
          if (a.record_ts) a.ctrl->ts[1] = gtime();
        }
      } else {
        fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) {
          if (!d_is_gin) {
            int* pf = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.lsa_meta_flag);
            st_rel_sys_i32(pf + a.rank, get_epoch());
          }
          st_rel_gpu_i32(&a.ctrl->route_ready[d], get_epoch());
        }
      }
      __syncthreads();
    }
  }

  // ===============================================================================================
  // PHASE 2 / 3 / 4: GIN Comm CTAs || Pack -> Scatter -> 12-Warp Warp-Specialized GEMM
  // ===============================================================================================
  if (kHasGin && bid < get_n_comm_ctas()) {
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
            const size_t total = size_t(u1 - u0) * get_RX();
            const size_t dst_base = get_off_disp_in() + (size_t(a.rank) * TCAP + u0) * get_RX();
            const size_t src_base = a.off.disp_out + (size_t(peer) * TCAP + u0) * get_RX();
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
          const int ret_ctx = (get_c_gin() >= 2 && a.n_gin_ctx > 1 + sub_c)
                                  ? (1 + sub_c)
                                  : ((a.n_gin_ctx > 1) ? 1 : 0);
          int ok_w = 1;
          ncclGinRequest_t req_f{};
          ncclGinRequest_t req_d_f{};
          bool disp_flush_issued = false;
          if (sub_c == 0) {
            if (!wait_ge_i32(&a.ctrl->route_ready[d], get_epoch(), false)) ok_w = 0;
            if (ok_w) {
              ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                                  NCCL_GIN_RESOURCE_SHARING_THREAD};
              const int r_tot = a.ctrl->g_peer_r_tot[d];
              if (r_tot > 0) {
                gin_d.put(wt, d, a.win,
                          a.off.meta_in +
                              (size_t(get_gin_mhalf()) + size_t(a.rank) * get_MS()) * sizeof(int),
                          a.win, a.off.meta_out + size_t(d) * get_MS() * sizeof(int),
                          size_t(get_MS()) * sizeof(int), ncclGin_None{}, ncclGin_None{},
                          ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                          cuda::thread_scope_device, ncclGinOptFlagsAggregateRequests);
                constexpr size_t kMaxStabChunk = 128u * 1024u;
                const size_t st_total = size_t(r_tot) * sizeof(uint2);
                const size_t st_dst =
                    get_off_stab2_in() + size_t(a.rank) * get_MAX_R_DST() * sizeof(uint2);
                const size_t st_src = a.off.stab2_out + size_t(d) * get_MAX_R_DST() * sizeof(uint2);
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
                          a.off.meta_in +
                              (size_t(get_gin_mhalf()) + size_t(a.rank) * get_MS()) * sizeof(int),
                          a.win, a.off.meta_out + size_t(d) * get_MS() * sizeof(int),
                          size_t(get_MS()) * sizeof(int),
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
            if (!wait_ge_i32(&a.ctrl->gmap_ready, get_epoch(), false) ||
                a.ctrl->gmap_err == get_epoch())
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
            const int c_step = max(1, get_c_gin());
            const uint32_t ep_u32 = uint32_t(get_epoch());
            const size_t r_ret_b = size_t(get_R_RET_GIN());
            const size_t dst_base_d = get_off_ret_in() + size_t(a.rank) * TCAP * r_ret_b;
            const size_t src_base_d = a.off.ret_pack_out + size_t(d) * TCAP * r_ret_b;
            const size_t max_ret_put = (rpace == 3) ? 65536u : ((rpace == 2) ? 262144u : 131072u);
            const bool do_ret_ecn = (rpace == 0 || rpace == 2 || rpace == 9 || rpace == 10 ||
                                     (rpace >= 12 && rpace <= 14))
                                        ? false
                                        : ((rpace == 4 || rpace == 5 || rpace == 6 || rpace == 7 ||
                                            rpace == 11 || rpace == 15)
                                               ? (is_skewed_ret || expect_ret >= 256)
                                               : is_skewed_ret);
            const size_t pace_bytes =
                (rpace == 3)
                    ? 65536u
                    : ((rpace == 1)
                           ? 131072u
                           : ((rpace == 5)
                                  ? 196608u
                                  : ((rpace == 6) ? 1048576u
                                                  : ((rpace == 7 || rpace == 11 || rpace == 15)
                                                         ? 524288u
                                                         : 262144u))));
            bool has_ret_pace = false;
            size_t bytes_since_flush = 0;
            ncclGinRequest_t req_ret_pace{};
            int qi = sub_c;
            while (ok_w && qi < n_chks) {
              uint64_t entry0 = 0ull;
              while (true) {
                entry0 = ld_acq_gpu_u64(ring + qi);
                if (uint32_t(entry0 >> 32) == ep_u32) break;
                if (gtime() - t0 > kSpinNs) {
                  ok_w = 0;
                  atomicCAS(&a.ctrl->err_code, 0, kErrRingWait);
                  atomicAdd(&a.ctrl->err_count, 1);
                  break;
                }
                asm volatile("nanosleep.u32 32;");
              }
              if (!ok_w) break;
              int* const chks = reinterpret_cast<int*>(dyn + warp * 32);
              chks[0] = int(entry0 & 0xFFFFu);
              int nb_batch = 1;
              int next_qi = qi + c_step;
              while (nb_batch < 8 && next_qi < n_chks) {
                const uint64_t e_n = ld_acq_gpu_u64(ring + next_qi);
                if (uint32_t(e_n >> 32) != ep_u32) break;
                chks[nb_batch++] = int(e_n & 0xFFFFu);
                next_qi += c_step;
              }
              const bool is_final_batch = (next_qi >= n_chks);
              fence_acq_rel_sys();
              int bi = 0;
              while (bi < nb_batch) {
                const int c_start = chks[bi];
                int c_end = c_start;
                ++bi;
                while (bi < nb_batch && chks[bi] == c_end + 1 &&
                       size_t((c_end + 2 - c_start) << ret_shift) * r_ret_b <= max_ret_put) {
                  c_end = chks[bi];
                  ++bi;
                }
                const int r0_c = c_start << ret_shift;
                const int r1_c = min(expect_ret, (c_end + 1) << ret_shift);
                const size_t total_b = size_t(r1_c - r0_c) * r_ret_b;
                bytes_since_flush += total_b;
                const size_t dst_off = dst_base_d + size_t(r0_c) * r_ret_b;
                const size_t src_off = src_base_d + size_t(r0_c) * r_ret_b;
                const bool is_last_put = (bi == nb_batch);
                for (size_t off = 0; off < total_b; off += max_ret_put) {
                  const size_t len = min(max_ret_put, total_b - off);
                  const bool is_last_sub = (off + len >= total_b);
                  if (is_final_batch && is_last_put && is_last_sub) {
                    gin_r.put(wt, d, a.win, dst_off + off, a.win, src_off + off, len,
                              ncclGin_StrongSignalAdd{sig_ret(a.rank, W), 1ull}, ncclGin_None{},
                              ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                              cuda::thread_scope_device);
                    sent_ret_sig = true;
                  } else if (!do_ret_ecn && (!is_last_put || !is_last_sub)) {
                    gin_r.put(wt, d, a.win, dst_off + off, a.win, src_off + off, len,
                              ncclGin_None{}, ncclGin_None{}, ncclCoopThread(), ncclGin_None{},
                              cuda::thread_scope_thread, cuda::thread_scope_device,
                              ncclGinOptFlagsAggregateRequests);
                  } else {
                    gin_r.put(wt, d, a.win, dst_off + off, a.win, src_off + off, len,
                              ncclGin_None{}, ncclGin_None{}, ncclCoopThread(), ncclGin_None{},
                              cuda::thread_scope_thread, cuda::thread_scope_device);
                  }
                }
              }
              if (do_ret_ecn && !is_final_batch && bytes_since_flush >= pace_bytes) {
                if (has_ret_pace) {
                  gin_r.wait(req_ret_pace, ncclCoopThread(), ncclGin_None{},
                             cuda::memory_order_acquire);
                }
                gin_r.flushAsync(wt, uint32_t(d), &req_ret_pace, ncclCoopThread());
                has_ret_pace = true;
                bytes_since_flush = 0;
              }
              qi = next_qi;
            }
            if (has_ret_pace) {
              gin_r.wait(req_ret_pace, ncclCoopThread(), ncclGin_None{},
                         cuda::memory_order_acquire);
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
                                 static_cast<unsigned>(get_epoch())) < 0) {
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
            if (!wait_ge_i32(get_lsa_meta_flag() + w, get_epoch(), true)) lane_ok = 0;
          }
        }
        int ok_i = __all_sync(0xffffffffu, lane_ok) ? 1 : 0;
        if (lane == 0) {
          if (ok_i) {
            if (a.record_ts) a.ctrl->ts[3] = gtime();
            st_rel_gpu_i32(&a.ctrl->disp_ready[0], get_epoch());
          } else {
            atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
            atomicAdd(&a.ctrl->err_count, 1);
            a.ctrl->gmap_err = get_epoch();
            st_rel_gpu_i32(&a.ctrl->disp_ready[0], get_epoch());
          }
        }
        ok_i = __shfl_sync(0xffffffffu, ok_i, 0);
        if (ok_i) {
          if (lane == 0) {
            if (!wait_ge_i32(&a.ctrl->gmap_ready, get_epoch(), false) ||
                a.ctrl->gmap_err == get_epoch())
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
              st_rel_gpu_u64(&a.ctrl->disp_u_ready[w], prog_val64(uint32_t(get_epoch()), 0u));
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
                st_rel_gpu_u64(&a.ctrl->disp_u_ready[w], prog_val64(uint32_t(get_epoch()), u_rdy));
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
              if (get_c_gin() >= 2) {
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
            if (lane == 0) st_rel_gpu_i32(&a.ctrl->ret_peer_ready[ready_w], get_epoch());
            ret_pending &= ~(1u << ready_w);
          }
        }
        if (ok_i && lane == 0 && a.record_ts) a.ctrl->ts[6] = gtime();
      }
      __syncthreads();
    }
  } else {
    // Progressive Pack CTAs (immediately rejoin Phase 4 when done!)
    const int p_per_want =
        (T <= 256)
            ? 1
            : (((s_scal[17] & 1) != 0) ? 2
                                       : ((EL <= 16 && (!kHasGin || get_ncta() >= 128)) ? 4 : 2));
    const int p_per_max = (W > 1) ? max(1, (get_ncta() - get_n_comm_ctas() - 1) / (W - 1)) : 1;
    const int p_per = min(p_per_want, p_per_max);
    const int n_pack_ctas = (W > 1) ? (p_per * (W - 1)) : 0;
    {
      const int pack_idx = bid - (get_n_comm_ctas() + 1);
      if (pack_idx >= 0 && pack_idx < n_pack_ctas) {
        const int d = (a.rank + 1 + (pack_idx / p_per)) % W;
        const int sub_p = pack_idx % p_per;
        const bool d_is_gin = (((gin_mask >> d) & 1u) != 0u);
        if (tid == 0) s_ok = wait_ge_i32(&a.ctrl->route_ready[d], get_epoch(), false) ? 1 : 0;
        __syncthreads();
        const bool d_is_cross = (W == 8) && ((d / 4) != (a.rank / 4));
        const bool d_is_intra = !d_is_cross;
        const bool do_7p = (!d_is_gin) && ((s_scal[17] & 1) != 0);
        const bool do_dg = (!d_is_gin) && ((s_scal[17] & 4) != 0);
        if (s_ok && do_7p) {
          if (tid == 0) {
            const int cap_p = (W >= 8) ? kMaxRankP2pPeers8G : 4;
            s_ok = p2p_peer_gate_acquire(a.ctrl, d, sub_p, get_epoch(), cap_p,
                                         (s_scal[17] & 2) != 0, s_scal[19], d_is_cross)
                       ? 1
                       : 0;
          }
          __syncthreads();
        }
        if (s_ok) {
          const int u_tot = a.ctrl->g_peer_u_tot[d];
          constexpr int kUBlk = 32;
          const int n4_act = int(get_act_stride() >> 4);
          const int n2_sf = H >> 8;
          const int pack_warps =
              d_is_gin ? kTma160TotalWarps
                       : ((2 * size_t(get_RX()) <= size_t(G::kWorkBytes))
                              ? max(1, min(kTma160TotalWarps,
                                           int(size_t(G::kWorkBytes) / (2 * size_t(get_RX())))))
                              : max(1, min(kTma160TotalWarps,
                                           int(size_t(G::kWorkBytes) / size_t(get_RX())))));
          const bool db_pack =
              (!d_is_gin) && (size_t(pack_warps) * 2 * size_t(get_RX()) <= size_t(G::kWorkBytes));
          const size_t w_base_off =
              size_t(warp) * (db_pack ? (2 * size_t(get_RX())) : size_t(get_RX()));
          const uint32_t tx_bytes =
              uint32_t((get_act_stride() + size_t(H >> 5) + 15) & ~size_t(15));
          if (!d_is_gin && u_tot == 0 && sub_p == 0 && tid == 0) {
            uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[d] + get_off_lsa_disp_prog());
            st_rel_sys_u64(pp + a.rank, prog_val64(uint32_t(get_epoch()), 0u));
          }
          for (int blk = sub_p; blk * kUBlk < u_tot; blk += p_per) {
            const int u0 = blk * kUBlk;
            const int u1 = min(u_tot, u0 + kUBlk);
            int b_slot = 0, b_fl = 0;
            if (warp < pack_warps) {
              for (int u = u0 + warp; u < u1; u += pack_warps) {
                const int t = int(a.u_tok_map[size_t(d) * TCAP + u]);
                const uint4* const src_act =
                    reinterpret_cast<const uint4*>(a.x_act + size_t(t) * get_act_stride());
                const uint2* const src_sf =
                    reinterpret_cast<const uint2*>(a.x_sf + size_t(t) * (H >> 5));
                if (d_is_gin) {
                  uint8_t* const dst_row = get_disp_out() + (size_t(d) * TCAP + u) * get_RX();
                  uint4* const dst_act = reinterpret_cast<uint4*>(dst_row);
                  for (int j = lane; j < n4_act; j += 32) dst_act[j] = __ldg(src_act + j);
                  if (lane < n2_sf)
                    reinterpret_cast<uint2*>(dst_row + get_act_stride())[lane] =
                        __ldg(src_sf + lane);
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
                  const size_t cur_off = w_base_off + (db_pack ? (size_t(b_slot) * get_RX()) : 0u);
                  uint4* const s_act = reinterpret_cast<uint4*>(dyn + cur_off);
                  for (int j = lane; j < n4_act; j += 32) s_act[j] = __ldg(src_act + j);
                  if (lane < n2_sf)
                    reinterpret_cast<uint2*>(dyn + cur_off + get_act_stride())[lane] =
                        __ldg(src_sf + lane);
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  __syncwarp();
                  if (lane == 0) {
                    uint8_t* const dst_row =
                        a.peer_lsa[d] + get_off_disp_in() + (size_t(a.rank) * TCAP + u) * get_RX();
                    bulk_s2g_1d(dst_row, get_sbase() + uint32_t(cur_off), tx_bytes);
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  }
                  b_fl = db_pack ? min(b_fl + 1, 2) : 1;
                  if (db_pack) b_slot ^= 1;
                }
              }
            }
            if (!d_is_gin) {
              if (b_fl > 0) {
                if (lane == 0) {
                  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                  asm volatile("fence.proxy.async.global;" ::: "memory");
                  fence_acq_rel_sys();
                }
                __syncwarp();
              }
            } else {
              fence_acq_rel_gpu();
            }
            __syncthreads();
            if (tid == 0) {
              bool p_ok = true;
              if (p_per > 1 && blk > 0) p_ok = wait_ge_i32(&a.ctrl->disp_pack_prog[d], u0, false);
              if (p_ok) {
                if (!d_is_gin) {
                  uint64_t* pp =
                      reinterpret_cast<uint64_t*>(a.peer_lsa[d] + get_off_lsa_disp_prog());
                  st_rel_sys_u64(pp + a.rank, prog_val64(uint32_t(get_epoch()), uint32_t(u1)));
                }
                st_rel_gpu_i32(&a.ctrl->disp_pack_prog[d], u1);
                if (u1 >= u_tot && pack_idx < p_per && a.record_ts) a.ctrl->ts[2] = gtime();
              }
            }
            __syncthreads();
          }
        }
        if ((do_7p || do_dg) && tid == 0) {
          if (atom_add_acq_rel_gpu(&a.ctrl->lsa_ret_done[d], 1) == p_per - 1) {
            if (s_ok && do_7p) p2p_peer_gate_release(a.ctrl, d_is_intra);
            if (do_dg && atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[0], 1) == s_scal[18] - 1) {
              st_rel_gpu_i32(&a.ctrl->p1d_ready, get_epoch());
            }
          }
        }
        __syncthreads();
      }
    }

    // Map Builder (bid == get_n_comm_ctas()): chunks of kR=128 rows + ch_prefix for Dedicated
    // Scatter!
    GinMap* const gmap = a.gmap;
    if (bid == get_n_comm_ctas()) {
      if (warp == 0) {
        bool ok = true;
        if constexpr (!kHasGin) {
          bool ok_lane = true;
          if (lane < W) {
            if (lane == a.rank) {
              ok_lane = wait_ge_i32(&a.ctrl->local_meta_flag, get_epoch(), false);
            } else {
              ok_lane = wait_ge_i32(get_lsa_meta_flag() + lane, get_epoch(), true);
            }
          }
          ok = (__ballot_sync(0xffffffffu, !ok_lane) == 0u);
          if (lane == 0) {
            if (!ok) {
              atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
              atomicAdd(&a.ctrl->err_count, 1);
            } else if (a.record_ts) {
              a.ctrl->ts[3] = gtime();
            }
          }
        } else {
          if (lane == 0) {
            ok = wait_ge_i32(&a.ctrl->disp_ready[0], get_epoch(), false);
            if (ok && a.ctrl->gmap_err == get_epoch()) ok = false;
          }
          ok = (__shfl_sync(0xffffffffu, ok ? 1 : 0, 0) != 0);
        }
        if (ok) {
          bool proto_bad = false;
          if (lane < W) {
            const int* mi = get_meta_in() + get_gin_mhalf() + size_t(lane) * get_MS();
            if (__ldcg(mi + EL + 3) != proto_sig_v10(9, 0, int(kAct), H >> 8, TOPK, EL) ||
                __ldcg(mi + EL) > TCAP) {
              proto_bad = true;
            }
          }
          if (__ballot_sync(0xffffffffu, proto_bad) != 0u) {
            ok = false;
            if (lane == 0) {
              atomicCAS(&a.ctrl->err_code, 0, kErrProto);
              atomicAdd(&a.ctrl->err_count, 1);
            }
          }
        }
        if (lane == 0) {
          s_ok = ok ? 1 : 0;
          if (!ok) {
            a.ctrl->gmap_err = get_epoch();
            fence_acq_rel_gpu();
            st_rel_gpu_i32(&a.ctrl->gmap_ready, get_epoch());
          }
        }
      }
      __syncthreads();
      if (s_ok) {
        int* const s_ne = reinterpret_cast<int*>(dyn);
        int* const s_cnt = s_ne + kMaxEl;
        uint8_t* const s_w_ord = reinterpret_cast<uint8_t*>(s_cnt + kMaxWorld * kMaxEl);
        uint8_t* const s_ord = s_w_ord + 16;
        int* const s_mb_skew = reinterpret_cast<int*>(s_ord + kMaxEl);
        if (warp < W) {
          const int w = warp;
          const int* const mi = get_meta_in() + get_gin_mhalf() + size_t(w) * get_MS();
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
              s_cnt[w * kMaxEl + el] = c;
            }
            rb_run += __shfl_sync(0xffffffffu, ic, 31);
          }
        }
        __syncthreads();
        for (int el = tid; el < EL; el += kTma160Threads) {
          int sum = 0;
          for (int w = 0; w < W; ++w) sum += s_cnt[w * kMaxEl + el];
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
          if (lane == 0) {
            s_mb_skew[0] = is_skewed ? 1 : 0;
            s_mb_skew[1] = act_el;
            int k = 0;
            auto add_w = [&](int w) {
              const uint8_t wu = static_cast<uint8_t>(w);
              s_w_ord[k] = wu;
              gmap->w_ord[k++] = wu;
            };
            const int raw_wm = tune_word_mode(a);
            const int wmode =
                (raw_wm == 5)
                    ? 0
                    : ((raw_wm != 0) ? raw_wm
                                     : ((kHasGin && is_skewed && (T >= 512 || EL > 16)) ? 1 : 0));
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
          }
        }
        __syncthreads();
        for (int el = tid; el < EL; el += kTma160Threads) {
          int sum = 0;
          for (int k = 0; k < W; ++k) {
            gmap->w_off[el][k] = sum;
            sum += s_cnt[int(s_w_ord[k]) * kMaxEl + el];
          }
          gmap->w_off[el][W] = sum;
        }
        {
          const int omode = tune_ord_mode(a);
          const bool force_id_ord = (omode != 2);
          const bool is_skewed_b = (s_mb_skew[0] != 0);
          if (is_skewed_b && !force_id_ord) {
            const int act_e = s_mb_skew[1];
            const int peak = (act_e * 3) / 8;
            for (int el = tid; el < EL; el += kTma160Threads) {
              const int ne_e = s_ne[el];
              if (ne_e > 0) {
                int rk = 0;
                for (int j = 0; j < EL; ++j) {
                  const int ne_j = s_ne[j];
                  if (ne_j > ne_e || (ne_j == ne_e && j < el)) ++rk;
                }
                const int pos = (rk >= act_e - peak) ? (act_e - 1 - rk) : (peak + rk);
                s_ord[pos] = static_cast<uint8_t>(el);
                gmap->ord[pos] = static_cast<unsigned char>(el);
              } else {
                gmap->nch[el] = 0;
                gmap->cs[el] = G::kR;
                gmap->cpi_p[el] = 1;
              }
            }
          } else {
            if (tid == 0) {
              int out_p = 0;
              for (int el = 0; el < EL; ++el) {
                if (s_ne[el] > 0) {
                  s_ord[out_p] = static_cast<uint8_t>(el);
                  gmap->ord[out_p] = static_cast<unsigned char>(el);
                  ++out_p;
                } else {
                  gmap->nch[el] = 0;
                  gmap->cs[el] = G::kR;
                  gmap->cpi_p[el] = 1;
                }
              }
            }
          }
        }
        __syncthreads();
        if (warp == 0) {
          const bool is_skewed = (s_mb_skew[0] != 0);
          const int act_el = s_mb_skew[1];
          const int n_comp = max(1, get_ncta() - get_n_comm_ctas());
          const int nblk1_m = (2 * I) / G::kM;
          int gsum = 0, rsum = 0, csum = 0, max_ng = 0;
          for (int base = 0; base < act_el; base += 32) {
            const int pos = base + lane;
            int ng = 0, nr = 0, nc = 0;
            if (pos < act_el) {
              const int el = int(s_ord[pos]);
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
            if (build_sched) {
              const int win_e =
                  (qmode == 3 || qmode == 8) ? max(1, act_el) : ((qmode == 4) ? 2 : 4);
              int out_i = 0;
              for (int w0 = 0; w0 < act_el; w0 += win_e) {
                const int w1 = min(act_el, w0 + win_e);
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
            } else if (lmode == 2) {
              eff_lag = max(4, min(24, wave_g));
            } else if (lmode == 3) {
              eff_lag = max(2, min(4, wave_g));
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
            st_rel_gpu_i32(&a.ctrl->gmap_ready, get_epoch());
          }
        }
      }
      __syncthreads();
    } else {
      if (tid == 0) {
        s_ok = wait_ge_i32(&a.ctrl->gmap_ready, get_epoch(), false) ? 1 : 0;
        if (s_ok && a.ctrl->gmap_err == get_epoch()) s_ok = 0;
      }
      __syncthreads();
    }

    // =============================================================================================
    if (s_ok && ((s_scal[17] & 4) != 0)) {
      if (tid == 0 && !wait_ge_i32(&a.ctrl->p1d_ready, get_epoch(), false)) s_ok = 0;
      __syncthreads();
    }
    // PHASE 4A: Dedicated Overlapped Scatter CTAs (get_disp_in() -> x_pool, 288 threads/CTA)
    //   Scatter chunks of kR=160 rows in expert order while compute CTAs start 9-warp GEMM
    //   immediately! Once all scatter chunks finish, Scatter CTAs join Phase 4B GEMM!
    // =============================================================================================
    if (s_ok) {
      auto get_nblk1 = [&]() __attribute__((always_inline)) { return (2 * a.I) / G::kM; };
      auto get_nblk2 = [&]() __attribute__((always_inline)) { return a.H / G::kM; };
      auto get_sf_row_stride = [&]() __attribute__((always_inline)) {
        const int ae = gmap->act_el;
        return (size_t((ae > 0) ? gmap->row_prefix[ae] : 0) + 163u) & ~size_t(3);
      };
      if (tid == 0) {
        const int act_el_q = gmap->act_el;
        const int tg = (act_el_q > 0) ? gmap->grp_prefix[act_el_q] : 0;
        s_total_g = tg;
        s_total_ch = (act_el_q > 0) ? gmap->ch_prefix[act_el_q] : 0;
        s_lag = (tg > 0) ? max(1, min(gmap->eff_lag, tg)) : 1;
        s_total_items = tg * (get_nblk1() + get_nblk2());
        s_local_fc2 = 0;
      }
      __syncthreads();

      if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) {
        for (int pi = 0; pi < 20; ++pi) s_prof[pi] = 0ull;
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
          min(total_ch, (smode == 1 || smode == 2) ? 16 : ((T >= 256) ? 16 : ((T >= 128) ? 8 : 4)));
      const int scat_start = get_n_comm_ctas() + 1 + n_pack_ctas;
      const int scat_end = min(get_ncta() - W, scat_start + max(0, n_scat_want - 1));
      const bool is_scat_cta = (bid == get_n_comm_ctas()) || (bid >= scat_start && bid < scat_end);
      const int scat_rank = (bid == get_n_comm_ctas()) ? 0 : (1 + (bid - scat_start));
      const bool two_pass_scat = (smode == 1) && kHasGin && (gin_mask != 0u);

      if (is_scat_cta && total_ch > 0) {
        const size_t sf_row_stride = get_sf_row_stride();
        const int n4_act = int(get_act_stride() >> 4);
        const int nst_h = H >> 7;
        uint32_t* const s_wu = reinterpret_cast<uint32_t*>(dyn);  // 160 * 4 = 640 B
        int* const s_need_u = reinterpret_cast<int*>(dyn + 640);  // [kMaxWorld]
        const int max_pass = (two_pass_scat && scat_rank < 4) ? 2 : 1;
        for (int sc_pass = 0; sc_pass < max_pass && s_ok; ++sc_pass) {
          while (true) {
            if (tid == 0) {
              s_sc_id = atomicAdd((sc_pass == 0) ? &a.ctrl->scat_q : &a.ctrl->scat_q1, 1);
            }
            __syncthreads();
            const int sc_id = s_sc_id;
            if (sc_id >= total_ch) break;

            int lo = 0, hi = gmap->act_el - 1;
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
                  __ldcg(get_stab2_in() + size_t(w) * get_MAX_R_DST() + gmap->el_r_base[w][el] + i);
              const int u_idx = int((st2.x >> 6) & 0x1FFFu);
              s_wu[tid] = (uint32_t(w) << 16) | uint32_t(u_idx);
              if (w != a.rank) atomicMax(&s_need_u[w], u_idx + 1);
              const uint32_t hc0 = st2.x & 0xFu;
              uint32_t idx_val;
              float wk_val;
              if constexpr (!kHasGin) {
                idx_val = (st2.x >> 19) & 0x1FFFu;
                wk_val = __uint_as_float(st2.y) * a.routed_scale;
              } else {
                if (w == a.rank) {
                  idx_val = (st2.x >> 19) & 0x1FFFu;
                  wk_val = __uint_as_float(st2.y) * a.routed_scale;
                } else {
                  idx_val = st2.y & 0xFFFFu;
                  wk_val = __bfloat162float(__ushort_as_bfloat16(uint16_t(st2.y >> 16))) *
                           a.routed_scale;
                }
              }
              const uint32_t wt_val = (idx_val << 7) | (hc0 << 3) | uint32_t(w);
              a.row_meta[rbase + r0 + tid] = make_uint2(wt_val, __float_as_uint(wk_val));
            }
            __syncthreads();
            uint64_t t_sc0 = 0ull;
            if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) t_sc0 = gtime();
            if (warp == 0) {
              int my_ok = 1;
              if (lane < W && lane != a.rank) {
                const int need_u = s_need_u[lane];
                if (need_u > 0) {
                  const bool w_gin = (((gin_mask >> lane) & 1u) != 0u);
                  const uint64_t* const p_prog =
                      w_gin ? &a.ctrl->disp_u_ready[lane] : (get_lsa_disp_prog() + lane);
                  if (!wait_prog_u64_scope(p_prog, uint32_t(get_epoch()), uint32_t(need_u),
                                           !w_gin)) {
                    my_ok = 0;
                  }
                }
              }
              const int all_ok = __all_sync(0xffffffffu, my_ok) ? 1 : 0;
              if (lane == 0 && !all_ok) {
                s_ok = 0;
                atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                atomicAdd(&a.ctrl->err_count, 1);
              }
            }
            if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) {
              const uint64_t t_sc1 = gtime();
              s_prof[12] += (t_sc1 - t_sc0);
              t_sc0 = t_sc1;
            }
            __syncthreads();
            if (!s_ok) break;
            for (int row = warp; row < nrow; row += kTma160TotalWarps) {
              const uint32_t wu = s_wu[row];
              const int w = int(wu >> 16);
              const int u_idx = int(wu & 0xFFFFu);
              const uint8_t* xp;
              const uint8_t* xsp;
              if (w == a.rank) {
                xp = a.x_act + size_t(u_idx) * get_act_stride();
                xsp = a.x_sf + size_t(u_idx) * (H >> 5);
              } else {
                const uint8_t* drow = get_disp_in() + (size_t(w) * TCAP + u_idx) * get_RX();
                xp = drow;
                xsp = drow + get_act_stride();
              }
              const size_t dst_r = rbase + r0 + row;
              const uint4* const src4 = reinterpret_cast<const uint4*>(xp);
              uint4* const dst4 = reinterpret_cast<uint4*>(a.x_pool + dst_r * get_act_stride());
              for (int j = lane; j < n4_act; j += 32) dst4[j] = __ldg(src4 + j);
              const uint32_t* const sf_src32 = reinterpret_cast<const uint32_t*>(xsp);
              for (int j = lane; j < nst_h; j += 32)
                a.x_sf_pool[size_t(j) * sf_row_stride + dst_r] = __ldg(sf_src32 + j);
            }
            asm volatile("fence.proxy.async.global;" ::: "memory");
            fence_acq_rel_gpu();
            __syncthreads();
            if (tid == 0) {
              st_rel_gpu_u64(&a.grp_x_done[sc_id], prog_val64(uint32_t(get_epoch()), 1u));
              if (__builtin_expect(a.record_ts != 0, 0)) {
                s_prof[13] += (gtime() - t_sc0);
                s_prof[14] += 1ull;
              }
            }
            __syncthreads();
          }
          __syncthreads();
        }
      }
      __syncthreads();

      // ===========================================================================================
      // PHASE 4B: 9-Warp Decoupled W/X 2D-TMA GEMM + W-Overlapped 256-Thread Inline Epilogue
      //   - Warp 8:     Decoupled TMA Producer (W_ring kSW=3/4 + X_ring kSX=2)
      //                 In FP8, preloads min(3, nst) stages of next tile's W+sfa DURING Epilogue!
      //   - Warps 0..7: 4x2 Math Warps (acc[2][10][4], kActP in {0..5}) + 256-thread Epilogue
      // ===========================================================================================
      if (s_ok) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();

        if (warp == kTma160ProdWarp) {
          // ---- WARP 8: DECOUPLED TMA PRODUCER ----
          const int total_g = s_total_g;
          const int lag = s_lag;
          const int total_items = s_total_items;
          const uint64_t t_prod_enter =
              (__builtin_expect(a.record_ts != 0, 0) && lane == 0) ? gtime() : 0ull;
          int cur_step = 0, cur_item_off = 0;
          uint32_t wstate = 0u;  // bits [1:0]=ws (0..kSW-1), bit 2=wph, bit 3=wwrap
          uint32_t xstate = 0u;  // bit 0=xs (0..1), bit 1=xph, bit 2=xwrap
          uint32_t x_epi_ph = 0u;
          int t_idx = 0;
          bool prod_ok = true;

          while (prod_ok) {
            int item = 0;
            if (lane == 0) item = atomicAdd(&a.ctrl->queue, 1);
            item = __shfl_sync(0xffffffffu, item, 0);
            if (item >= total_items) break;

            int is_l1 = 1, g = 0, rb = 0;
            while (cur_step < total_g + lag) {
              const int n1 = (cur_step < total_g) ? get_nblk1() : 0;
              const int p2 = cur_step - lag;
              const int n2 = (p2 >= 0 && p2 < total_g) ? get_nblk2() : 0;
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
            int pos, gi;
            if (gmap->uniform_1g != 0) {
              pos = g;
              gi = 0;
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
              gi = g - gmap->grp_prefix[pos];
            }
            const int el = int(gmap->ord[pos]);
            const int nch_e = int(gmap->nch[el]);
            const int cpi_p = int(gmap->cpi_p[el]);
            const int c0 = gi * cpi_p;
            const int c1 = min(nch_e, c0 + cpi_p);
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

            auto issue_w = [&](int st, uint64_t tma_hint) {
              const uint32_t ws = wstate & 3u;
              const uint32_t wph = (wstate >> 2) & 1u;
              if (wstate & 8u) {
                const uint64_t tw0 =
                    (__builtin_expect(a.record_ts != 0, 0) && lane == 0) ? gtime() : 0ull;
                mbar_wait_sleep(wempty_at(ws), wph ^ 1u);
                if (__builtin_expect(a.record_ts != 0, 0) && lane == 0)
                  s_prof[3] += (gtime() - tw0);
              }
              const uint32_t wb = get_sbase() + uint32_t(G::kWRingOff) + ws * uint32_t(G::kWBytes);
              const uint32_t wfb = wfull_at(ws);
              if (lane == 0) {
                mbar_expect_tx_arrive(wfb, G::kWTxBytes);
                tma_load_2d(wb, wmap, st * G::kWRowBytes, y_row, wfb, tma_hint);
              }
              if (a.scale_layout == 1) {
                const uint32_t sfa_s = get_sbase() + uint32_t(G::kSfaOff + ws * 512);
                asm volatile(
                    "cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sfa_s + uint32_t(lane * 16)),
                    "l"(sfa_base + size_t(st) * N_dim));
              }
              cpasync_mbar_arrive_noinc(wfb);
              const uint32_t nws = ws + 1u;
              wstate =
                  (nws == uint32_t(G::kSW)) ? (((wstate & ~3u) ^ 4u) | 8u) : ((wstate & ~3u) | nws);
            };

            for (int ch = c0; ch < c1; ++ch) {
              const int is_last_ch = (ch + 1 >= c1) ? 1 : 0;
              const uint64_t tma_hint =
                  (!is_last_ch || c1 < nch_e) ? kTmaEvictNormal : kTmaEvictFirst;
              const int w_pre = min(G::kSW, nst);
              for (int st = 0; st < w_pre; ++st) issue_w(st, tma_hint);

              if (!is_l1 && ch == c0) {
                int l1_ok = 1;
                if (lane == 0) {
                  const uint64_t tw0 = __builtin_expect(a.record_ts != 0, 0) ? gtime() : 0ull;
                  if (!wait_ge_i32(&a.grp_l1_done[g], get_nblk1(), false)) {
                    l1_ok = 0;
                    atomicCAS(&a.ctrl->err_code, 0, kErrL1Wait);
                    atomicAdd(&a.ctrl->err_count, 1);
                  }
                  if (__builtin_expect(a.record_ts != 0, 0)) s_prof[1] += (gtime() - tw0);
                }
                if (!__shfl_sync(0xffffffffu, l1_ok, 0)) {
                  prod_ok = false;
                  break;
                }
              }
              if (is_l1) {
                int x_ok = 1;
                if (lane == 0) {
                  const uint64_t tw0 = __builtin_expect(a.record_ts != 0, 0) ? gtime() : 0ull;
                  if (!wait_prog_u64_scope(&a.grp_x_done[ch_base + ch], uint32_t(get_epoch()), 1u,
                                           false)) {
                    x_ok = 0;
                    atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                    atomicAdd(&a.ctrl->err_count, 1);
                  }
                  if (__builtin_expect(a.record_ts != 0, 0)) s_prof[0] += (gtime() - tw0);
                }
                if (!__shfl_sync(0xffffffffu, x_ok, 0)) {
                  prod_ok = false;
                  break;
                }
              }
              const int r0 = ch * G::kR;
              const int nrow = min(G::kR, ne - r0);

              const int cur_t = t_idx;
              const int tslot = cur_t & 1;
              const uint32_t tph = uint32_t((cur_t >> 1) & 1);
              if (lane == 0) {
                if (cur_t >= 2) {
                  const uint64_t tw0 = __builtin_expect(a.record_ts != 0, 0) ? gtime() : 0ull;
                  mbar_wait_sleep(task_free_at(tslot), tph ^ 1u);
                  if (__builtin_expect(a.record_ts != 0, 0)) s_prof[3] += (gtime() - tw0);
                }
                if (__builtin_expect(a.record_ts != 0, 0)) s_prof[5] += 1ull;
                s_task[tslot].el = el;
                s_task[tslot].rb = rb;
                s_task[tslot].r0 = r0;
                s_task[tslot].nrow = nrow;
                s_task[tslot].rbase = rbase;
                s_task[tslot].is_l1 = is_l1;
                s_task[tslot].my_gid = g;
                s_task[tslot].is_last_ch = is_last_ch;
                mbar_arrive(task_full_at(tslot));
              }
              ++t_idx;

              const int x_yrow = rbase + r0;
              const int n_xchunks = (nrow + 31) >> 5;
              const uint32_t x_tx_bytes = uint32_t(n_xchunks) * uint32_t(G::kXChunkBytes);
              const int sfb_lanes = n_xchunks << 3;
              const uint32_t* const xs_base = xs_pool + size_t(x_yrow) + size_t(lane * 4);

              auto issue_x = [&](int st) {
                const uint32_t xs = xstate & 1u;
                const uint32_t xph = (xstate >> 1) & 1u;
                if (xstate & 4u) {
                  const uint64_t tw0 =
                      (__builtin_expect(a.record_ts != 0, 0) && lane == 0) ? gtime() : 0ull;
                  mbar_wait_sleep(xempty_at(xs), xph ^ 1u);
                  if (__builtin_expect(a.record_ts != 0, 0) && lane == 0)
                    s_prof[3] += (gtime() - tw0);
                }
                const uint32_t xb =
                    get_sbase() + uint32_t(G::kXRingOff) + xs * uint32_t(G::kXBytes);
                const uint32_t xfb = xfull_at(xs);
                if (lane == 0) {
                  mbar_expect_tx_arrive(xfb, x_tx_bytes);
                  for (int xc = 0; xc < n_xchunks; ++xc) {
                    tma_load_2d(xb + uint32_t(xc * G::kXChunkBytes), xmap, st * G::kXRowBytes,
                                x_yrow + xc * G::kXChunkRows, xfb, kTmaEvictNormal);
                  }
                }
                const uint32_t sfb_s = get_sbase() + uint32_t(G::kSfbOff + xs * (G::kR * 4));
                const uint32_t* const xs_st = xs_base + size_t(st) * get_sf_row_stride();
                if (lane < sfb_lanes) {
                  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(
                                   sfb_s + uint32_t(lane * 16)),
                               "l"(xs_st));
                }
                if (n_xchunks == 5 && lane < 8) {
                  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(
                                   sfb_s + 512u + uint32_t(lane * 16)),
                               "l"(xs_st + 128));
                }
                cpasync_mbar_arrive_noinc(xfb);
                xstate = (xs == 1u) ? (((xstate & ~1u) ^ 2u) | 4u) : (xstate | 1u);
              };

              if constexpr (G::kSharedEpiX) {
                if (cur_t > 0) {
                  if (lane == 0) {
                    const uint64_t tw0 = __builtin_expect(a.record_ts != 0, 0) ? gtime() : 0ull;
                    mbar_wait_sleep(x_epi_free_bar(), x_epi_ph);
                    if (__builtin_expect(a.record_ts != 0, 0)) s_prof[2] += (gtime() - tw0);
                  }
                  __syncwarp();
                  x_epi_ph ^= 1u;
                }
              }
              for (int st = 0; st < nst; ++st) {
                if (st >= w_pre) issue_w(st, tma_hint);
                issue_x(st);
              }
            }
          }
          // Send termination sentinel to Math warps
          const int tslot = t_idx & 1;
          const uint32_t tph = uint32_t((t_idx >> 1) & 1);
          if (lane == 0) {
            if (t_idx >= 2) mbar_wait_sleep(task_free_at(tslot), tph ^ 1u);
            s_task[tslot].el = -1;
            mbar_arrive(task_full_at(tslot));
            if (__builtin_expect(a.record_ts != 0, 0)) s_prof[4] += (gtime() - t_prod_enter);
          }
        } else {
          // ---- WARPS 0..7 (256 threads): 4x2 MATH WARPS + 256-THREAD INLINE EPILOGUE ----
          constexpr uint32_t kWBlkStride = 16u * G::kWRowBytes;
          constexpr uint32_t kXPairStride = 16u * G::kXRowBytes;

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
            const int32_t q0 = max(-127, min(127, __float2int_rn(f.x * inv)));
            const int32_t q1 = max(-127, min(127, __float2int_rn(f.y * inv)));
            const int32_t q2 = max(-127, min(127, __float2int_rn(f.z * inv)));
            const int32_t q3 = max(-127, min(127, __float2int_rn(f.w * inv)));
            return (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) |
                   ((uint32_t(q2) & 0xFFu) << 16) | ((uint32_t(q3) & 0xFFu) << 24);
          };

          uint32_t mstate = 0u;  // [2:0]=wstate, [4:3]=xstate, [5]=pending_s2g, [31:6]=t_idx
          if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) s_prof[11] = gtime();

          while (true) {
            const int tslot = int((mstate >> 6) & 1u);
            const uint32_t tph = (mstate >> 7) & 1u;
            if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) s_prof[19] = gtime();
            mbar_wait_sleep(task_full_at(tslot), tph);
            if (__builtin_expect(a.record_ts != 0, 0) && tid == 0)
              s_prof[6] += (gtime() - s_prof[19]);
            if (s_task[tslot].el < 0) {
              __syncwarp();
              if (lane == 0) mbar_arrive(task_free_at(tslot));
              break;
            }
            const int nst = (s_task[tslot].is_l1 ? H : I) >> 7;
            const int nrow_k = s_task[tslot].nrow;

            float acc[2][10][4];
#pragma unroll
            for (int mb = 0; mb < 2; ++mb)
#pragma unroll
              for (int h = 0; h < 10; ++h)
                acc[mb][h][0] = acc[mb][h][1] = acc[mb][h][2] = acc[mb][h][3] = 0.f;

            const int row_split_k = ((nrow_k + 15) >> 4) << 3;
            const int b_row_base_k = (warp & 1) * row_split_k;
            const int wn_rows_k = max(0, min(row_split_k, nrow_k - b_row_base_k));

            auto run_kloop = [&](auto act_h_tag) {
              constexpr int kActH = decltype(act_h_tag)::value;
              constexpr int kSteps = (kActH + 1) / 2;
              constexpr bool kHasOdd = (kActH & 1) != 0;
              const int warp_m_k = warp >> 1;
              const int g_l_k = lane >> 2;
              const int c_l_k = lane & 3;
              const int mi_l = lane >> 3;
              const int mrow = warp_m_k * 32 + g_l_k;
              const int a_row = warp_m_k * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
              const int b_row_0 = (lane & 7) + 8 * (mi_l >> 1);
              const uint32_t w_base0 =
                  get_sbase() + uint32_t(G::kWRingOff) +
                  (G::kHwUnpackFp8
                       ? (uint32_t(a_row * 128) + uint32_t(((lane >> 4) << 4) ^ ((a_row & 7) << 4)))
                       : (kIsFp8 ? (uint32_t(mrow * 64) + (uint32_t((mrow >> 1) & 3) << 4) +
                                    uint32_t(c_l_k * 2))
                                 : (uint32_t(a_row * 64) +
                                    uint32_t(((lane >> 4) << 4) ^ (((a_row >> 1) & 3) << 4)))));
              const uint32_t x_base0 =
                  get_sbase() + uint32_t(G::kXRingOff) +
                  (kIsFp8 ? (uint32_t(b_row_0 * 128) + uint32_t(((mi_l & 1) ^ (lane & 7)) << 4))
                          : (uint32_t(b_row_0 * 64) +
                             uint32_t(((mi_l & 1) << 4) ^ (((b_row_0 >> 1) & 3) << 4)))) +
                  uint32_t(b_row_base_k * G::kXRowBytes);
              const uint32_t sfb_base0 =
                  get_sbase() + uint32_t(G::kSfbOff + (b_row_base_k + g_l_k) * 4);
              for (int st = 0; st < nst; ++st) {
                const uint32_t ws = mstate & 3u;
                const uint32_t wph = (mstate >> 2) & 1u;
                const uint32_t xs = (mstate >> 3) & 1u;
                const uint32_t xph = (mstate >> 4) & 1u;
                if constexpr (kActH > 0) {
                  mbar_wait_sleep(wfull_at(ws), wph);
                  uint32_t sfa0, sfa1;
                  if (__builtin_expect(a.scale_layout == 1, 1)) {
                    const int sub0_sf = ((warp >> 1) << 2) | (lane & 1);
                    const uint32_t sfa_off0 =
                        uint32_t((g_l_k * 16 + (sub0_sf ^ ((g_l_k >> 1) * 4))) * 4);
                    const uint32_t sfa_b = get_sbase() + uint32_t(G::kSfaOff + ws * 512);
                    sfa0 = ld_shared_u32(sfa_b + sfa_off0);
                    sfa1 = ld_shared_u32(sfa_b + (sfa_off0 ^ 8u));
                  } else {
                    const int c_tslot = int((mstate >> 6) & 1u);
                    const int c_el = s_task[c_tslot].el;
                    const int c_rb = s_task[c_tslot].rb;
                    const int c_l1 = s_task[c_tslot].is_l1;
                    const uint32_t* const ws_el =
                        c_l1 ? (a.w1_sfb + size_t(c_el) * a.w1s_stride_u32)
                             : (a.w2_sfb + size_t(c_el) * a.w2s_stride_u32);
                    const int nb0 = c_rb * 8 + (warp >> 1) * 2;
                    const size_t base_off =
                        (size_t(nb0) * nst + st) * 16 + (lane >> 2) + (lane & 1) * 8;
                    sfa0 = __ldg(ws_el + base_off);
                    sfa1 = __ldg(ws_el + base_off + size_t(nst) * 16);
                  }
                  mbar_wait_sleep(xfull_at(xs), xph);
                  const uint32_t wb0 = w_base0 + ws * uint32_t(G::kWBytes);
                  const uint32_t xb0 = x_base0 + xs * uint32_t(G::kXBytes);
                  uint32_t br[2][4];
                  uint32_t af0[4], af1[4];
                  if constexpr (!kIsFp8) {
                    ldsm_b16x4(af0, wb0);
                  } else if constexpr (G::kHwUnpackFp8) {
                    ldsm_b4x16_p64(af0, wb0);
                    ldsm_b4x16_p64(af1, wb0 + kWBlkStride);
                  } else {
                    ld_fp4_quad_raw_s64(af0, wb0);
                    ld_fp4_quad_raw_s64(af1, wb0 + kWBlkStride);
                  }
                  if constexpr (kActH == 1) {
                    ldsm_b16x2(br[0][0], br[0][1], xb0);
                  } else {
                    ldsm_b16x4(br[0], xb0);
                  }
                  const uint32_t sfb_b = sfb_base0 + xs * uint32_t(G::kR * 4);
                  if constexpr (!kIsFp8) {
                    uint32_t sb[2][2];
                    sb[0][0] = ld_shared_u32(sfb_b);
                    if constexpr (kActH > 1) {
                      sb[0][1] = ld_shared_u32(sfb_b + 32u);
                    } else {
                      sb[0][1] = 0u;
                    }
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                      const uint16_t sel = uint16_t(u * 2);
                      ldsm_b16x4(af1, (wb0 + kWBlkStride) ^ uint32_t(u << 5));
                      const uint32_t xbu = xb0 ^ uint32_t(u << 5);
#pragma unroll
                      for (int pp = 0; pp < kSteps; ++pp) {
                        const int h = pp * 2;
                        const int bp = (u * kSteps + pp) & 1;
                        const int bn = bp ^ 1;
                        const uint32_t sb0 = (kSteps == 1) ? sb[0][0] : sb[bp][0];
                        const uint32_t sb1 = (kSteps == 1) ? sb[0][1] : sb[bp][1];
                        if (pp + 1 < kSteps) {
                          const int nh = (pp + 1) * 2;
                          sb[bn][0] = ld_shared_u32(sfb_b + uint32_t(nh * 32));
                          if (nh + 1 < kActH)
                            sb[bn][1] = ld_shared_u32(sfb_b + uint32_t((nh + 1) * 32));
                          if (kHasOdd && pp + 2 == kSteps) {
                            ldsm_b16x2(br[bn][0], br[bn][1],
                                       xbu + uint32_t((pp + 1) * kXPairStride));
                          } else {
                            ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                          }
                        } else if (u + 1 < 2) {
                          if constexpr (kSteps > 1) {
                            sb[bn][0] = ld_shared_u32(sfb_b);
                            if constexpr (kActH > 1) sb[bn][1] = ld_shared_u32(sfb_b + 32u);
                          }
                          if constexpr (kActH == 1) {
                            ldsm_b16x2(br[bn][0], br[bn][1], xb0 ^ uint32_t((u + 1) << 5));
                          } else {
                            ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                          }
                        }
                        mma_w4a4(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sb0, sel);
                        if (h + 1 < kActH) {
                          mma_w4a4(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sb1, sel);
                        }
                        if (pp + 1 == kSteps) {
                          if (u + 1 < 2) {
                            ldsm_b16x4(af0, wb0 ^ uint32_t((u + 1) << 5));
                          } else {
                            __syncwarp();
                            if (lane == 0) {
                              mbar_arrive(wempty_at(ws));
                              mbar_arrive(xempty_at(xs));
                            }
                          }
                        }
                        mma_w4a4(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sb0, sel);
                        if (h + 1 < kActH) {
                          mma_w4a4(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sb1, sel);
                        }
                      }
                    }
                  } else if constexpr (G::kHwUnpackFp8) {
                    af0[0] <<= 2;
                    af0[1] <<= 2;
                    af0[2] <<= 2;
                    af0[3] <<= 2;
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                      const uint16_t sel = uint16_t(u);
                      if (u > 0) {
                        ldsm_b4x16_p64(af1, (wb0 + kWBlkStride) ^ uint32_t(u << 5));
                        af0[0] <<= 2;
                        af0[1] <<= 2;
                        af0[2] <<= 2;
                        af0[3] <<= 2;
                      }
                      const uint32_t xbu = xb0 ^ uint32_t(u << 5);
#pragma unroll
                      for (int pp = 0; pp < kSteps; ++pp) {
                        const int h = pp * 2;
                        const int bp = (u * kSteps + pp) & 1;
                        const int bn = bp ^ 1;
                        const uint32_t sb0 = ld_shared_u32(sfb_b + uint32_t(h * 32));
                        const uint32_t sb1 =
                            (h + 1 < kActH) ? ld_shared_u32(sfb_b + uint32_t((h + 1) * 32)) : 0u;
                        if (pp + 1 < kSteps) {
                          if (kHasOdd && pp + 2 == kSteps) {
                            ldsm_b16x2(br[bn][0], br[bn][1],
                                       xbu + uint32_t((pp + 1) * kXPairStride));
                          } else {
                            ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                          }
                        } else if (u + 1 < 4) {
                          if constexpr (kActH == 1) {
                            ldsm_b16x2(br[bn][0], br[bn][1], xb0 ^ uint32_t((u + 1) << 5));
                          } else {
                            ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                          }
                        }
                        mma_w4a8(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sb0, sel);
                        if (h + 1 < kActH) {
                          mma_w4a8(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sb1, sel);
                        }
                        if (pp == 0) {
                          af1[0] <<= 2;
                          af1[1] <<= 2;
                          af1[2] <<= 2;
                          af1[3] <<= 2;
                        }
                        if (pp + 1 == kSteps) {
                          if (u + 1 < 4) {
                            ldsm_b4x16_p64(af0, wb0 ^ uint32_t((u + 1) << 5));
                          } else {
                            __syncwarp();
                            if (lane == 0) {
                              mbar_arrive(wempty_at(ws));
                              mbar_arrive(xempty_at(xs));
                            }
                          }
                        }
                        mma_w4a8(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sb0, sel);
                        if (h + 1 < kActH) {
                          mma_w4a8(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sb1, sel);
                        }
                      }
                    }
                  } else {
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
                      for (int pp = 0; pp < kSteps; ++pp) {
                        const int h = pp * 2;
                        const int bp = (u * kSteps + pp) & 1;
                        const int bn = bp ^ 1;
                        const uint32_t sb0 = ld_shared_u32(sfb_b + uint32_t(h * 32));
                        const uint32_t sb1 =
                            (h + 1 < kActH) ? ld_shared_u32(sfb_b + uint32_t((h + 1) * 32)) : 0u;
                        if (pp + 1 < kSteps) {
                          if (kHasOdd && pp + 2 == kSteps) {
                            ldsm_b16x2(br[bn][0], br[bn][1],
                                       xbu + uint32_t((pp + 1) * kXPairStride));
                          } else {
                            ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                          }
                        } else if (u + 1 < 4) {
                          if constexpr (kActH == 1) {
                            ldsm_b16x2(br[bn][0], br[bn][1], xb0 ^ uint32_t((u + 1) << 5));
                          } else {
                            ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                          }
                        }
                        mma_w4a8(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sb0, sel);
                        if (h + 1 < kActH) {
                          mma_w4a8(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sb1, sel);
                        }
                        if (pp == 0) {
                          unpack_fp4_quad_u8(af1, af1);
                        }
                        if (pp + 1 == kSteps) {
                          if (u + 1 < 4) {
                            ld_fp4_quad_raw_s64(af0, wb0 ^ uint32_t((u + 1) << 4));
                          } else {
                            __syncwarp();
                            if (lane == 0) {
                              mbar_arrive(wempty_at(ws));
                              mbar_arrive(xempty_at(xs));
                            }
                          }
                        }
                        mma_w4a8(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sb0, sel);
                        if (h + 1 < kActH) {
                          mma_w4a8(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sb1, sel);
                        }
                      }
                    }
                  }
                } else {
                  mbar_wait_sleep(wfull_at(ws), wph);
                  mbar_wait_sleep(xfull_at(xs), xph);
                  __syncwarp();
                  if (lane == 0) {
                    mbar_arrive(wempty_at(ws));
                    mbar_arrive(xempty_at(xs));
                  }
                }
                const uint32_t nws = ws + 1u;
                mstate = (nws == uint32_t(G::kSW)) ? ((mstate & ~3u) ^ 4u) : ((mstate & ~3u) | nws);
                mstate = (xs == 1u) ? ((mstate & ~8u) ^ 16u) : (mstate | 8u);
              }
            };
            if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) s_prof[19] = gtime();
            const int act_h = (wn_rows_k + 7) >> 3;
            switch (act_h) {
              case 0:
                run_kloop(std::integral_constant<int, 0>{});
                break;
              case 1:
                run_kloop(std::integral_constant<int, 1>{});
                break;
              case 2:
                run_kloop(std::integral_constant<int, 2>{});
                break;
              case 3:
              case 4:
                run_kloop(std::integral_constant<int, 4>{});
                break;
              case 5:
              case 6:
                run_kloop(std::integral_constant<int, 6>{});
                break;
              case 7:
              case 8:
                run_kloop(std::integral_constant<int, 8>{});
                break;
              default:
                run_kloop(std::integral_constant<int, 10>{});
                break;
            }
            if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) {
              const uint64_t t_now = gtime();
              s_prof[20] = t_now;
              s_prof[8] += (t_now - s_prof[19]);
            }

            // If s_epi_d aliases X_ring (FP8), ensure all 8 Math warps finished reading X_ring
            if constexpr (G::kSharedEpiX) {
              asm volatile("barrier.sync 14, 256;" ::: "memory");
            }
            // Drain any deferred TMA s2g reads from previous FC2 tile before overwriting s_epi_d
            if (mstate & 32u) {
              if (tid == 0) {
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              }
              asm volatile("barrier.sync 14, 256;" ::: "memory");
              mstate &= ~32u;
            }

            const int tslot_e = int((mstate >> 6) & 1u);
            const volatile TmaTask* const vtask = &s_task[tslot_e];
            const int rb = vtask->rb;
            const int r_off = vtask->rbase + vtask->r0;
            const int nrow = vtask->nrow;
            const int is_l1 = vtask->is_l1;
            const int my_gid = vtask->my_gid;
            const int is_last_ch = vtask->is_last_ch;
            __syncwarp();
            if (lane == 0) mbar_arrive(task_free_at(tslot_e));
            mstate += 64u;
            int etid;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(etid));
            const int e_warp = etid >> 5;
            const int e_lane = etid & 31;
            const int warp_m = e_warp >> 1;
            const int warp_n = e_warp & 1;
            const int g_l = e_lane >> 2;
            const int c_l = e_lane & 3;
            const int row_split = ((nrow + 15) >> 4) << 3;
            const int b_row_base = warp_n * row_split;
            const int wn_rows = max(0, min(row_split, nrow - b_row_base));
            auto get_epi_d_base = [&]() __attribute__((always_inline)) -> uint32_t {
              return get_sbase() + uint32_t(G::kEpiDOff);
            };
            bool x_epi_released = false;
            if (is_l1) {
              // FC1: SwiGLU in registers -> 1-pass 40 KB s_epi_d
              {
#pragma unroll
                for (int mb = 0; mb < 2; ++mb) {
                  const int col = (warp_m * 2 + mb) * 8 + g_l;
#pragma unroll
                  for (int th = 0; th < 10; ++th) {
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
                        const int tk_local = b_row_base + th * 8 + 2 * c_l + h;
                        const int col_sw = col ^ (((tk_local >> 1) & 3) << 3);
                        st_shared_f32(get_epi_d_base() + uint32_t((tk_local * 64 + col_sw) * 4),
                                      gate / (1.f + __expf(-gate)) * up);
                      }
                    }
                  }
                }
                asm volatile("barrier.sync 14, 256;" ::: "memory");

                // FC1 Epilogue: 256 threads quantize nrow * 2 groups of 32 F32 -> inter + inter_s
                // Conflict-free 2-pass ld_shared_u32x4 across all 4 octants
                const int ngrp = nrow * 2;
                for (int gidx = tid; gidx < ngrp; gidx += 256) {
                  const int tk_local = gidx >> 1;
                  const int gi = gidx & 1;
                  const int sw_f4 = ((tk_local >> 1) & 3) << 1;
                  const int q_perm = ((tk_local & 1) << 2) | gi;
                  const int q_xor = q_perm ^ sw_f4;
                  const uint32_t row_base = get_epi_d_base() + uint32_t(tk_local * 64 * 4);
                  const size_t r = size_t(r_off + tk_local);
                  const int grp = rb * 2 + gi;
                  float amax = 0.f;
                  bool has_nan = false;
#pragma unroll
                  for (int q = 0; q < 8; ++q) {
                    const uint4 u4 =
                        ld_shared_u32x4(row_base + uint32_t((gi * 8 + (q ^ q_xor)) << 4));
                    const float4 fv = *reinterpret_cast<const float4*>(&u4);
                    if (fv.x != fv.x || fv.y != fv.y || fv.z != fv.z || fv.w != fv.w)
                      has_nan = true;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)),
                                             fmaxf(fabsf(fv.z), fabsf(fv.w))));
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
                    uint32_t p16[8];
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                      const uint4 u4 =
                          ld_shared_u32x4(row_base + uint32_t((gi * 8 + (q ^ q_xor)) << 4));
                      const float4 fv = *reinterpret_cast<const float4*>(&u4);
                      const float f0 = mul_rn_ieee(fv.x, inv);
                      const float f1 = mul_rn_ieee(fv.y, inv);
                      const float f2 = mul_rn_ieee(fv.z, inv);
                      const float f3 = mul_rn_ieee(fv.w, inv);
                      asm volatile(
                          "{\n"
                          " .reg .b8 b0, b1;\n"
                          " .reg .b16 lo;\n"
                          " cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
                          " cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
                          " mov.b16 lo, {b0, b1};\n"
                          " cvt.u32.u16 %0, lo;\n"
                          "}\n"
                          : "=r"(p16[q])
                          : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
                    }
                    if (gi) {
                      uint32_t tmp;
                      tmp = p16[0];
                      p16[0] = p16[1];
                      p16[1] = tmp;
                      tmp = p16[2];
                      p16[2] = p16[3];
                      p16[3] = tmp;
                      tmp = p16[4];
                      p16[4] = p16[5];
                      p16[5] = tmp;
                      tmp = p16[6];
                      p16[6] = p16[7];
                      p16[7] = tmp;
                    }
                    if (tk_local & 1) {
                      uint32_t tmp;
                      tmp = p16[0];
                      p16[0] = p16[4];
                      p16[4] = tmp;
                      tmp = p16[1];
                      p16[1] = p16[5];
                      p16[5] = tmp;
                      tmp = p16[2];
                      p16[2] = p16[6];
                      p16[6] = tmp;
                      tmp = p16[3];
                      p16[3] = p16[7];
                      p16[7] = tmp;
                    }
                    *reinterpret_cast<uint4*>(a.inter + r * get_inter_stride() + grp * 16) =
                        make_uint4(p16[0] | (p16[1] << 16), p16[2] | (p16[3] << 16),
                                   p16[4] | (p16[5] << 16), p16[6] | (p16[7] << 16));
                    reinterpret_cast<uint8_t*>(a.inter_s + size_t(grp >> 2) * get_sf_row_stride() +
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
                    uint32_t pq[8];
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                      const uint4 u4 =
                          ld_shared_u32x4(row_base + uint32_t((gi * 8 + (q ^ q_xor)) << 4));
                      const float4 fv = *reinterpret_cast<const float4*>(&u4);
                      const float f0 = mul_rn_ieee(fv.x, inv);
                      const float f1 = mul_rn_ieee(fv.y, inv);
                      const float f2 = mul_rn_ieee(fv.z, inv);
                      const float f3 = mul_rn_ieee(fv.w, inv);
                      asm volatile(
                          "{\n"
                          " .reg .b16 h0, h1;\n"
                          " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
                          " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
                          " mov.b32 %0, {h0, h1};\n"
                          "}\n"
                          : "=r"(pq[q])
                          : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
                    }
                    if (gi) {
                      uint32_t tmp;
                      tmp = pq[0];
                      pq[0] = pq[1];
                      pq[1] = tmp;
                      tmp = pq[2];
                      pq[2] = pq[3];
                      pq[3] = tmp;
                      tmp = pq[4];
                      pq[4] = pq[5];
                      pq[5] = tmp;
                      tmp = pq[6];
                      pq[6] = pq[7];
                      pq[7] = tmp;
                    }
                    if (tk_local & 1) {
                      uint32_t tmp;
                      tmp = pq[0];
                      pq[0] = pq[4];
                      pq[4] = tmp;
                      tmp = pq[1];
                      pq[1] = pq[5];
                      pq[5] = tmp;
                      tmp = pq[2];
                      pq[2] = pq[6];
                      pq[6] = tmp;
                      tmp = pq[3];
                      pq[3] = pq[7];
                      pq[7] = tmp;
                    }
                    uint4* const dst_i =
                        reinterpret_cast<uint4*>(a.inter + r * get_inter_stride() + grp * 32);
                    dst_i[0] = make_uint4(pq[0], pq[1], pq[2], pq[3]);
                    dst_i[1] = make_uint4(pq[4], pq[5], pq[6], pq[7]);
                    reinterpret_cast<uint8_t*>(a.inter_s + size_t(grp >> 2) * get_sf_row_stride() +
                                               r)[grp & 3] = uint8_t(e);
                  }
                }
                if constexpr (G::kSharedEpiX) {
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  __syncwarp();
                  if (lane == 0) mbar_arrive(x_epi_free_bar());
                  x_epi_released = true;
                }
                asm volatile("barrier.sync 14, 256;" ::: "memory");
              }
              if (is_last_ch && tid == 0) {
                fence_acq_rel_gpu();
                atomicAdd(&a.grp_l1_done[my_gid], 1);
                if (a.record_ts) a.ctrl->ts[10] = gtime();
              }
            } else {
              // FC2: warp-pair bf16x2 transpose -> 1-pass 40 KB s_epi_d
              {
                uint2 my_meta = make_uint2(0u, 0u);
                if (tid < nrow) my_meta = __ldcg(a.row_meta + size_t(r_off) + tid);
                const bool odd_g = (g_l & 1) != 0;
                const int sub = g_l >> 1;  // 0..3
#pragma unroll
                for (int mb = 0; mb < 2; ++mb) {
                  const int chunk_lo = (warp_m * 2 + mb) * 2;
                  const int chunk_hi = chunk_lo + 1;
#pragma unroll
                  for (int th = 0; th < 10; ++th) {
                    if (th * 8 < wn_rows) {
                      const int row_local = b_row_base + th * 8 + 2 * c_l + (odd_g ? 1 : 0);
                      const int sw = (row_local >> 1) & 3;
                      {
                        const float a0 = acc[mb][th][0];
                        const float a1 = acc[mb][th][1];
                        const float mate = __shfl_xor_sync(0xffffffffu, odd_g ? a0 : a1, 4);
                        const __nv_bfloat162 b2 =
                            __floats2bfloat162_rn(odd_g ? mate : a0, odd_g ? a1 : mate);
                        const uint32_t off =
                            uint32_t(row_local * 256 + ((chunk_lo ^ sw) << 4) + (sub << 2));
                        st_shared_u32_tma(get_epi_d_base() + off,
                                          *reinterpret_cast<const uint32_t*>(&b2));
                      }
                      {
                        const float a0 = acc[mb][th][2];
                        const float a1 = acc[mb][th][3];
                        const float mate = __shfl_xor_sync(0xffffffffu, odd_g ? a0 : a1, 4);
                        const __nv_bfloat162 b2 =
                            __floats2bfloat162_rn(odd_g ? mate : a0, odd_g ? a1 : mate);
                        const uint32_t off =
                            uint32_t(row_local * 256 + ((chunk_hi ^ sw) << 4) + (sub << 2));
                        st_shared_u32_tma(get_epi_d_base() + off,
                                          *reinterpret_cast<const uint32_t*>(&b2));
                      }
                    }
                  }
                }
                if (tid < nrow) {
                  reinterpret_cast<uint32_t*>(dyn + G::kEpiMetaOff)[tid] = my_meta.x;
                  reinterpret_cast<float*>(dyn + G::kEpiWkOff)[tid] = __uint_as_float(my_meta.y);
                }
                if (tid == 0) {
                  s_n_sc_flush = 0;
                  s_n_gin_pack = 0;
                  s_has_rem_fold = 0;
                  s_n_fold_done = 0;
                }
                asm volatile("barrier.sync 14, 256;" ::: "memory");
                if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) {
                  const uint64_t t_now = gtime();
                  s_prof[21] = t_now;
                  s_prof[17] += (t_now - s_prof[20]);
                }
              }

              const int r_etid = etid >> 3;
              const int q_row = etid & 7;
              const unsigned half_mask = 0xFu << (e_lane & ~3);
              const unsigned grp_mask = 0xFFu << (e_lane & ~7);
              uint32_t* const s_row_wt = reinterpret_cast<uint32_t*>(dyn + G::kEpiMetaOff);
              float* const s_row_wk = reinterpret_cast<float*>(dyn + G::kEpiWkOff);
              uint16_t* const s_send_list = reinterpret_cast<uint16_t*>(dyn + G::kLsaListOff);
              uint8_t* const s_sc_flush = reinterpret_cast<uint8_t*>(s_send_list + G::kR);

              if constexpr (!kHasGin) {
                // Pure-LSA: local_fold dedup + s_epi_d 128B bulk_s2g_1d TMA BAR1 return + 7-warp
                // scale flush
                auto quant_to_smem_and_sc = [&](uint32_t smem_off, int w, int t_orig, float4 v0,
                                                float4 v1, float4 v2, float4 v3) {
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
                  *reinterpret_cast<uint4*>(dyn + G::kEpiDOff + smem_off + q_row * 16) = packed_q;
                  const uint16_t sc_u16 = __bfloat16_as_ushort(sc_b);
                  const uint16_t sc1 = uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 4));
                  if (q_row == 0) {
                    uint32_t* const rsc =
                        reinterpret_cast<uint32_t*>(a.ret_stage +
                                                    (size_t(w) * TCAP + t_orig) * get_SC_BYTES()) +
                        rb;
                    st_cg_u32(rsc, uint32_t(sc_u16) | (uint32_t(sc1) << 16));
                  }
                };

                bool my_rem_fold = false;
                bool my_sc_write = false;
                {
                  for (int tk_local = r_etid; tk_local < nrow; tk_local += 32) {
                    const int tk = tk_local;
                    const uint32_t wt = s_row_wt[tk];
                    const float wk = s_row_wk[tk];
                    const int w = int(wt & 7u);
                    const int hit_cnt = int((wt >> 3) & 15u);
                    const int t_orig = int(wt >> 7);
                    const int sw = (tk_local >> 1) & 3;
                    const uint32_t row_off = get_epi_d_base() + uint32_t(tk_local * 256);
                    const uint4 u0 = ld_shared_u32x4(row_off + uint32_t(((2 * q_row) ^ sw) << 4));
                    const uint4 u1 =
                        ld_shared_u32x4(row_off + uint32_t(((2 * q_row + 1) ^ sw) << 4));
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
                      quant_to_smem_and_sc(uint32_t(tk_local * 256), w, t_orig, v0, v1, v2, v3);
                      if (q_row == 0) {
                        my_sc_write = true;
                        s_send_list[atomicAdd(&s_n_gin_pack, 1)] = uint16_t(tk);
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
                      my_rem_fold = true;
                      if (q_row == 0) s_has_rem_fold = 1;
                    }
                  }

                  if (my_rem_fold || my_sc_write) fence_acq_rel_gpu();
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  asm volatile("barrier.sync 14, 256;" ::: "memory");
                }

                const int n_p1 = s_n_gin_pack;
                const int has_rf = s_has_rem_fold;
                if (has_rf) {
                  // Pass 1B: 1-fence transposed fcnt completion check for folded remote routes
                  // (hit_cnt > 1)
                  for (int tk = tid; tk < nrow; tk += 256) {
                    const uint32_t wt = s_row_wt[tk];
                    const int w = int(wt & 7u);
                    const int hit_cnt = int((wt >> 3) & 15u);
                    if (w != a.rank && hit_cnt > 1) {
                      const int t_orig = int(wt >> 7);
                      int* const fc = a.fcnt + (size_t(rb) * W + w) * TCAP + t_orig;
                      if (atom_add_acq_rel_gpu(fc, 1) + 1 == hit_cnt) {
                        st_cg_u32(reinterpret_cast<uint32_t*>(fc), 0u);
                        s_send_list[n_p1 + atomicAdd(&s_n_fold_done, 1)] = uint16_t(tk | 0x8000u);
                      }
                    }
                  }
                  asm volatile("barrier.sync 14, 256;" ::: "memory");
                }
                const int n_fold = has_rf ? s_n_fold_done : 0;

                if (n_fold > 0) {
                  // Pass 2: Read completed folded rows from local_fold, quantize into s_epi_d
                  // (zeroing & fsc atomics overlapped in Pass 3)
                  bool my_p2_sc = false;
                  for (int fi = r_etid; fi < n_fold; fi += 32) {
                    const int tk = int(s_send_list[n_p1 + fi] & 0x7FFFu);
                    const uint32_t wt = s_row_wt[tk];
                    const int w = int(wt & 7u);
                    const int t_orig = int(wt >> 7);
                    const uint4* const lf0 =
                        reinterpret_cast<const uint4*>(
                            a.local_fold + (size_t(w) * TCAP + t_orig) * H + rb * G::kM) +
                        q_row;
                    const uint4 r0_f = __ldcg(lf0);
                    const uint4 r1_f = __ldcg(lf0 + 8);
                    float4 v0, v1, v2, v3;
                    unpack_bf16x8_w(r0_f, 1.f, v0, v1);
                    unpack_bf16x8_w(r1_f, 1.f, v2, v3);
                    quant_to_smem_and_sc(uint32_t(tk * 256), w, t_orig, v0, v1, v2, v3);
                    if (q_row == 0) my_p2_sc = true;
                  }
                  if (my_p2_sc) fence_acq_rel_gpu();
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  asm volatile("barrier.sync 14, 256;" ::: "memory");
                }

                if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) {
                  const uint64_t t_now = gtime();
                  s_prof[18] += (t_now - s_prof[21]);
                  s_prof[21] = t_now;
                }
                // Pass 3: 128B bulk_s2g_1d TMA BAR1 return overlapped with 7-warp fsc atomics +
                // local_fold zero + winning scale flush
                const int n_p3 = n_p1 + n_fold;
                if (tid == 0) {
                  for (int si = 0; si < n_p3; ++si) {
                    const int tk = int(s_send_list[si] & 0x7FFFu);
                    const uint32_t wt = s_row_wt[tk];
                    const int dst_w = int(wt & 7u);
                    const int t_orig = int(wt >> 7);
                    uint8_t* const dst_g = a.peer_lsa[dst_w] + get_off_ret_in() +
                                           (size_t(a.rank) * TCAP + t_orig) * H + rb * G::kM;
                    bulk_s2g_1d(dst_g, get_epi_d_base() + uint32_t(tk * 256), uint32_t(G::kM));
                  }
                  if (n_p3 > 0) {
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  }
                } else if (warp >= 1) {
                  if (n_p3 > 0) {
                    const int si = etid - 32;
                    if (si < n_p3) {
                      const int tk = int(s_send_list[si] & 0x7FFFu);
                      const uint32_t wt = s_row_wt[tk];
                      const int w = int(wt & 7u);
                      const int t_orig = int(wt >> 7);
                      int* const fsc = a.fcnt_sc + size_t(w) * TCAP + t_orig;
                      if (atom_add_acq_rel_gpu(fsc, 1) == get_nblk2() - 1) {
                        st_cg_u32(reinterpret_cast<uint32_t*>(fsc), 0u);
                        s_sc_flush[atomicAdd(&s_n_sc_flush, 1)] = uint8_t(tk);
                      }
                    }
                    if (n_fold > 0) {
                      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                      const int p3_gid = (etid - 32) >> 3;
                      for (int fi = p3_gid; fi < n_fold; fi += 28) {
                        const int tk = int(s_send_list[n_p1 + fi] & 0x7FFFu);
                        const uint32_t wt = s_row_wt[tk];
                        const int w = int(wt & 7u);
                        const int t_orig = int(wt >> 7);
                        uint4* const lf0 =
                            reinterpret_cast<uint4*>(a.local_fold +
                                                     (size_t(w) * TCAP + t_orig) * H + rb * G::kM) +
                            q_row;
                        st_cs_u4(lf0, z4);
                        st_cs_u4(lf0 + 8, z4);
                      }
                    }
                    asm volatile("barrier.sync 15, 224;" ::: "memory");
                    const int n_fl = s_n_sc_flush;
                    if (n_fl > 0) {
                      const int sc_u4 = int(get_SC_BYTES() >> 4);
                      for (int fi = warp - 1; fi < n_fl; fi += 7) {
                        const int tk = int(s_sc_flush[fi]);
                        const uint32_t wt = s_row_wt[tk];
                        const int w = int(wt & 7u);
                        const int t_orig = int(wt >> 7);
                        for (int j = lane; j < sc_u4; j += 32) {
                          const uint4* const src_sc = reinterpret_cast<const uint4*>(
                              a.ret_stage + (size_t(w) * TCAP + t_orig) * get_SC_BYTES());
                          uint4* const dst_sc = reinterpret_cast<uint4*>(
                              a.peer_lsa[w] + get_off_ret_in() + size_t(W) * TCAP * H +
                              (size_t(a.rank) * TCAP + t_orig) * get_SC_BYTES());
                          st_cs_u4(dst_sc + j, __ldcg(src_sc + j));
                        }
                      }
                    }
                  }
                }
                if (n_p3 > 0) mstate |= 32u;
                asm volatile("barrier.sync 14, 256;" ::: "memory");
                if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) {
                  s_prof[16] += (gtime() - s_prof[21]);
                }
                if (is_last_ch && tid == 0) ++s_local_fc2;
              } else {
                // kHasGin V6: ls=max(loc)-ordered local_fold dedup + GIN RDMA streaming (+ optional
                // FP6 for pure all-GIN) + Hybrid LSA bulk_s2g_1d!
                auto quant_to_gin_or_lsa = [&](uint32_t smem_off, int lsa_tag, int w, int u_ret,
                                               float4 v0, float4 v1, float4 v2, float4 v3) {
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
                    const int half_leader = lane & ~3;
                    const uint32_t hi_0 = __shfl_sync(half_mask, hi_w, half_leader + 0);
                    const uint32_t hi_2 = __shfl_sync(half_mask, hi_w, half_leader + 2);
                    const uint32_t hi_3 = __shfl_sync(half_mask, hi_w, half_leader + 3);
                    const uint32_t sc_u16 = uint32_t(__bfloat16_as_ushort(sc_b));
                    const int grp_leader = e_lane & ~7;
                    const int mh = q_row >> 2;
                    const uint32_t sc1 = __shfl_sync(grp_mask, sc_u16, grp_leader + 2);
                    const uint32_t sc2 = __shfl_sync(grp_mask, sc_u16, grp_leader + 4);
                    const uint32_t sc3 = __shfl_sync(grp_mask, sc_u16, grp_leader + 6);
                    const int q4 = q_row & 3;
                    uint8_t* const rrow =
                        get_ret_pack_out() + (size_t(w) * TCAP + u_ret) * get_R_RET_FP6();
                    if (q4 != 3) {
                      const uint4 packed_q = (q4 == 1) ? make_uint4(hi_0, hi_w, hi_2, hi_3)
                                                       : make_uint4(lo_x, lo_y, lo_px, lo_py);
                      const int u4_off = mh * 3 + ((q4 == 0) ? 0 : ((q4 == 2) ? 1 : 2));
                      st_cs_u4(reinterpret_cast<uint4*>(rrow + rb * 96) + u4_off, packed_q);
                    }
                    if (q_row == 0) {
                      uint2* const rsc = reinterpret_cast<uint2*>(rrow + get_Q_BYTES_FP6()) + rb;
                      const uint32_t p0 = sc_u16 | (sc1 << 16);
                      const uint32_t p1 = sc2 | (sc3 << 16);
                      asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(rsc), "r"(p0),
                                   "r"(p1)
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
                    const bool w_gin = (((gin_mask >> w) & 1u) != 0u);
                    if (w_gin) {
                      uint8_t* const rrow =
                          get_ret_pack_out() + (size_t(w) * TCAP + u_ret) * get_R_RET();
                      st_cs_u4(reinterpret_cast<uint4*>(rrow + rb * G::kM + q_row * 16), packed_q);
                      if (q_row == 0) {
                        uint32_t* const rsc = reinterpret_cast<uint32_t*>(rrow + H) + rb;
                        asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(rsc),
                                     "r"(uint32_t(sc_u16) | (uint32_t(sc1) << 16))
                                     : "memory");
                      }
                    } else {
                      __syncwarp(grp_mask);
                      *reinterpret_cast<uint4*>(dyn + G::kEpiDOff + smem_off + q_row * 16) =
                          packed_q;
                      if (q_row == 0) {
                        uint8_t* const rrow = a.peer_lsa[w] + get_off_ret_in() +
                                              (size_t(a.rank) * TCAP + u_ret) * get_R_RET();
                        uint32_t* const rsc = reinterpret_cast<uint32_t*>(rrow + H) + rb;
                        asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(rsc),
                                     "r"(uint32_t(sc_u16) | (uint32_t(sc1) << 16))
                                     : "memory");
                        s_sc_flush[atomicAdd(&s_n_sc_flush, 1)] = uint8_t(lsa_tag);
                      }
                    }
                  }
                };

                bool my_fold_write = false;
                bool my_ret_write = false;
                {
                  for (int tk_local = r_etid; tk_local < nrow; tk_local += 32) {
                    const int tk = tk_local;
                    const uint32_t wt = s_row_wt[tk];
                    const float wk = s_row_wk[tk];
                    const int w = int(wt & 7u);
                    const int hit_cnt = int((wt >> 3) & 15u);
                    const int idx_val = int(wt >> 7);
                    const int sw = (tk_local >> 1) & 3;
                    const uint32_t row_off = get_epi_d_base() + uint32_t(tk_local * 256);
                    const uint4 u0 = ld_shared_u32x4(row_off + uint32_t(((2 * q_row) ^ sw) << 4));
                    const uint4 u1 =
                        ld_shared_u32x4(row_off + uint32_t(((2 * q_row + 1) ^ sw) << 4));
                    float4 v0, v1, v2, v3;
                    unpack_bf16x8_w(u0, wk, v0, v1);
                    unpack_bf16x8_w(u1, wk, v2, v3);
                    if (w == a.rank) {
                      const uint4 b0 = pack_bf16x8(v0, v1);
                      const uint4 b1 = pack_bf16x8(v2, v3);
                      uint4* const lf =
                          reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + idx_val) * H +
                                                   rb * G::kM + q_row * 16);
                      if (hit_cnt == 1) {
                        st_cg_u4(lf, b0);
                        st_cg_u4(lf + 1, b1);
                      } else {
                        red_add_bf16x8(lf, b0);
                        red_add_bf16x8(lf + 1, b1);
                      }
                    } else if (hit_cnt == 1) {
                      quant_to_gin_or_lsa(uint32_t(tk_local * 256), tk, w, idx_val, v0, v1, v2, v3);
                      if ((gin_mask >> w) & 1u) {
                        my_ret_write = true;
                        if (q_row == 0) {
                          s_send_list[atomicAdd(&s_n_gin_pack, 1)] = uint16_t(tk);
                        }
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
                      my_fold_write = true;
                      if (q_row == 0) s_has_rem_fold = 1;
                    }
                  }

                  if constexpr (G::kSharedEpiX && kRetFp6) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (lane == 0) mbar_arrive(x_epi_free_bar());
                    x_epi_released = true;
                  }
                  if (my_fold_write) {
                    fence_acq_rel_gpu();
                    my_ret_write = false;
                  }
                  asm volatile("barrier.sync 14, 256;" ::: "memory");
                }

                const int n_p1_gin = s_n_gin_pack;
                const int has_rf = s_has_rem_fold;
                if (has_rf) {
                  // Pass 1B: 1-fence fcnt completion check for folded remote routes
                  for (int tk = tid; tk < nrow; tk += 256) {
                    const uint32_t wt = s_row_wt[tk];
                    const int w = int(wt & 7u);
                    const int hit_cnt = int((wt >> 3) & 15u);
                    if (w != a.rank && hit_cnt > 1) {
                      const int u_ret = int(wt >> 7);
                      int* const fc = a.fcnt + (size_t(rb) * W + w) * TCAP + u_ret;
                      if (atom_add_acq_rel_gpu(fc, 1) + 1 == hit_cnt) {
                        st_cg_u32(reinterpret_cast<uint32_t*>(fc), 0u);
                        s_send_list[n_p1_gin + atomicAdd(&s_n_fold_done, 1)] =
                            uint16_t(tk | 0x8000u);
                      }
                    }
                  }
                  asm volatile("barrier.sync 14, 256;" ::: "memory");
                }
                const int n_fold = has_rf ? s_n_fold_done : 0;

                if (n_fold > 0) {
                  // Pass 2: Read completed folded rows from local_fold, quantize to
                  // get_ret_pack_out() or s_epi_d
                  for (int fi = r_etid; fi < n_fold; fi += 32) {
                    const int tk = int(s_send_list[n_p1_gin + fi] & 0x7FFFu);
                    const uint32_t wt = s_row_wt[tk];
                    const int w = int(wt & 7u);
                    const int u_ret = int(wt >> 7);
                    uint4* const lf0 =
                        reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + u_ret) * H +
                                                 rb * G::kM) +
                        q_row;
                    const uint4 r0_f = __ldcg(lf0);
                    const uint4 r1_f = __ldcg(lf0 + 8);
                    float4 v0, v1, v2, v3;
                    unpack_bf16x8_w(r0_f, 1.f, v0, v1);
                    unpack_bf16x8_w(r1_f, 1.f, v2, v3);
                    quant_to_gin_or_lsa(uint32_t(tk * 256), tk, w, u_ret, v0, v1, v2, v3);
                    if (kRetFp6 || ((gin_mask >> w) & 1u)) my_ret_write = true;
                  }
                  if (my_ret_write) fence_acq_rel_gpu();
                  if constexpr (!kRetFp6) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  }
                  asm volatile("barrier.sync 14, 256;" ::: "memory");
                } else {
                  if (my_ret_write) fence_acq_rel_gpu();
                  if constexpr (!kRetFp6) {
                    if (s_n_sc_flush > 0) {
                      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    }
                  }
                  if (n_p1_gin > 0 || (!kRetFp6 && s_n_sc_flush > 0)) {
                    asm volatile("barrier.sync 14, 256;" ::: "memory");
                  }
                }

                if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) {
                  const uint64_t t_now = gtime();
                  s_prof[18] += (t_now - s_prof[21]);
                  s_prof[21] = t_now;
                }
                // Pass 3: GIN chunk readiness (+ Warp-0 Hybrid LSA bulk_s2g_1d when !kRetFp6)
                const int n_send = n_p1_gin + n_fold;
                if constexpr (kRetFp6) {
                  const int si = etid;
                  int key = -1;
                  if (si < n_send) {
                    const int tk = int(s_send_list[si] & 0x7FFFu);
                    const uint32_t wt = s_row_wt[tk];
                    const int w = int(wt & 7u);
                    if (w != a.rank) {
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
                      const int target = chk_rows * get_nblk2();
                      int* const cc = a.fcnt_sc + size_t(w) * TCAP + chk;
                      if (atom_add_acq_rel_gpu(cc, cnt) + cnt == target) {
                        st_cg_u32(reinterpret_cast<uint32_t*>(cc), 0u);
                        const int qslot = atomicAdd(&a.ctrl->g_ret_head[w], 1);
                        st_rel_gpu_u64(a.g_ret_ring + size_t(w) * TCAP + qslot,
                                       (uint64_t(uint32_t(get_epoch())) << 32) | uint32_t(chk));
                      }
                    }
                  }
                  if (n_fold > 0) {
                    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    for (int fi = r_etid; fi < n_fold; fi += 32) {
                      const int tk = int(s_send_list[n_p1_gin + fi] & 0x7FFFu);
                      const uint32_t wt = s_row_wt[tk];
                      const int w = int(wt & 7u);
                      const int u_ret = int(wt >> 7);
                      uint4* const lf0 =
                          reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + u_ret) * H +
                                                   rb * G::kM) +
                          q_row;
                      st_cs_u4(lf0, z4);
                      st_cs_u4(lf0 + 8, z4);
                    }
                  }
                } else {
                  const int n_lsa_p3 = s_n_sc_flush;
                  if (n_lsa_p3 > 0) mstate |= 32u;
                  if (warp == 0) {
                    if (n_lsa_p3 > 0 && lane == 0) {
                      for (int li = 0; li < n_lsa_p3; ++li) {
                        const int tk = int(s_sc_flush[li]);
                        const uint32_t wt = s_row_wt[tk];
                        const int dst_w = int(wt & 7u);
                        const int u_ret = int(wt >> 7);
                        uint8_t* const dst_g = a.peer_lsa[dst_w] + get_off_ret_in() +
                                               (size_t(a.rank) * TCAP + u_ret) * get_R_RET() +
                                               rb * G::kM;
                        bulk_s2g_1d(dst_g, get_epi_d_base() + uint32_t(tk * 256), uint32_t(G::kM));
                      }
                      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                    }
                  } else {
                    const int si =
                        etid - 32;  // 0..223 covers all n_send <= 160 in 1 parallel wave!
                    int key = -1;
                    if (si < n_send) {
                      const int tk = int(s_send_list[si] & 0x7FFFu);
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
                        const int target = chk_rows * get_nblk2();
                        int* const cc = a.fcnt_sc + size_t(w) * TCAP + chk;
                        if (atom_add_acq_rel_gpu(cc, cnt) + cnt == target) {
                          st_cg_u32(reinterpret_cast<uint32_t*>(cc), 0u);
                          const int qslot = atomicAdd(&a.ctrl->g_ret_head[w], 1);
                          st_rel_gpu_u64(a.g_ret_ring + size_t(w) * TCAP + qslot,
                                         (uint64_t(uint32_t(get_epoch())) << 32) | uint32_t(chk));
                        }
                      }
                    }
                    if (n_fold > 0) {
                      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                      const int p3_gid = (etid - 32) >> 3;
                      for (int fi = p3_gid; fi < n_fold; fi += 28) {
                        const int tk = int(s_send_list[n_p1_gin + fi] & 0x7FFFu);
                        const uint32_t wt = s_row_wt[tk];
                        const int w = int(wt & 7u);
                        const int u_ret = int(wt >> 7);
                        uint4* const lf0 =
                            reinterpret_cast<uint4*>(a.local_fold + (size_t(w) * TCAP + u_ret) * H +
                                                     rb * G::kM) +
                            q_row;
                        st_cs_u4(lf0, z4);
                        st_cs_u4(lf0 + 8, z4);
                      }
                    }
                  }
                }
                asm volatile("barrier.sync 14, 256;" ::: "memory");
                if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) {
                  s_prof[16] += (gtime() - s_prof[21]);
                }
                if (is_last_ch && tid == 0) ++s_local_fc2;
              }
            }

            // Release X_ring back to Producer when s_epi_d aliases X_ring (FP8)
            if constexpr (G::kSharedEpiX) {
              if (!x_epi_released) {
                if (mstate & 32u) {
                  if (tid == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                  }
                  mstate &= ~32u;
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) mbar_arrive(x_epi_free_bar());
              }
            }

            if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) {
              const uint64_t dt = gtime() - s_prof[20];
              if (is_l1)
                s_prof[9] += dt;
              else
                s_prof[10] += dt;
            }
          }

          if (get_has_lsa_peer()) {
            if (tid == 0) {
              asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
              asm volatile("fence.proxy.async.global;" ::: "memory");
            }
          }
          if (tid == 0) {
            if (__builtin_expect(a.record_ts != 0, 0)) {
              s_prof[11] = gtime() - s_prof[11];
              s_prof[15] = 1ull;
            }
          }
        }
        __syncthreads();
        if (__builtin_expect(a.record_ts != 0, 0) && tid == 0) {
          for (int pi = 0; pi < 20; ++pi) {
            const uint64_t v = s_prof[pi];
            if (v != 0ull) atomicAdd(reinterpret_cast<unsigned long long*>(&a.ctrl->prof[pi]), v);
          }
        }

        if (tid == 0) {
          if (get_has_lsa_peer())
            fence_acq_rel_sys();
          else
            fence_acq_rel_gpu();
          const int n_fc2_total = s_total_g * get_nblk2();
          const int local_fc2_done = s_local_fc2;
          bool is_last_fc2 = false;
          if (n_fc2_total == 0) {
            is_last_fc2 = (bid == get_n_comm_ctas());
          } else if (local_fc2_done > 0) {
            is_last_fc2 =
                (atom_add_acq_rel_gpu(&a.ctrl->l2_done, local_fc2_done) + local_fc2_done ==
                 n_fc2_total);
          }
          if (is_last_fc2) {
            if (a.record_ts) a.ctrl->ts[5] = gtime();
            if (get_has_lsa_peer()) {
              fence_acq_rel_sys();
              for (int w = 0; w < W; ++w) {
                if (w == a.rank || ((gin_mask >> w) & 1u) != 0u) continue;
                int* pf = reinterpret_cast<int*>(a.peer_lsa[w] + a.off.lsa_ret_flag);
                st_rel_sys_i32(pf + a.rank, get_epoch());
              }
            }
            st_rel_gpu_i32(get_lsa_ret_flag() + a.rank, get_epoch());
          }
        }
      }
    }
  }

  // ===============================================================================================
  // PHASE 5: Progressive Flat-v Combine (288 threads/CTA!)
  // ===============================================================================================
  __syncwarp(0xffffffffu);
  __syncthreads();
  const int comb_base = kHasGin ? get_n_comm_ctas() : 0;
  if (!(kHasGin && bid < comb_base)) {
    if (tid == 0) {
      s_ok = wait_ge_i32(get_lsa_ret_flag() + a.rank, get_epoch(), false) ? 1 : 0;
      s_rem_ok = 1;
      unsigned rdy_mask = s_ok ? (1u << a.rank) : 0u;
      if (s_ok) {
        const unsigned fm0 = (1u << W) - 1u;
        const uint64_t t0_e = (T >= 512) ? gtime() : 0ull;
        while (true) {
          for (int w = 0; w < W; ++w) {
            if ((rdy_mask >> w) & 1u) continue;
            const int v = ((gin_mask >> w) & 1u) ? ld_acq_gpu_i32(&a.ctrl->ret_peer_ready[w])
                                                 : ld_acq_sys_i32(get_lsa_ret_flag() + w);
            if (static_cast<int>(static_cast<unsigned>(v) - static_cast<unsigned>(get_epoch())) >=
                0)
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
    const int n_comb = max(1, get_ncta() - comb_base);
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
        for (int j = tid; j < ntk; j += kTma160Threads) {
          const int t = tbase + j;
          const int64_t* const ids = a.topk_ids + size_t(t) * TOPK;
          const uint16_t* const us_in = tok_u_slot + size_t(t) * 8;
          unsigned om = 0u;
          for (int k = 0; k < TOPK; ++k) {
            const int64_t id = ids[k];
            const int me = map_eid(a, id, int64_t(W * EL));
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
          constexpr int kCombPeerBytes = (kHasGin && kRetFp6) ? 208 : 272;
          constexpr int kCombBufBytes = kCombMaxRem * kCombPeerBytes;
          static_assert(2560 + kTma160TotalWarps * 2 * kCombBufBytes <= G::kWorkBytes,
                        "tma160 Phase 5 double buffer exceeds G::kWorkBytes");
          uint8_t* const s_wbuf_base = dyn + 2560 + c_wid * (2 * kCombBufBytes);
          int c_flip = 0;
          int cur_t = (cwc0 + c_wid) / nwc;
          int cur_chk = (cwc0 + c_wid) - cur_t * nwc;
          for (int wc = cwc0 + c_wid; wc < cwc1; wc += kTma160TotalWarps) {
            const int t = cur_t;
            const int chk = cur_chk;
            cur_chk += kTma160TotalWarps;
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
              if constexpr (!kHasGin) {
                const int off_q = chk << 8;
                const int off_sc = chk << 3;
                uint32_t w_pack = 0u;
                int np = 0;
                for (int w = 0; w < W; ++w) {
                  if (!((rem_act >> w) & 1u)) continue;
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
                  if (li < 16) {
                    const uint8_t* const rbase = get_ret_in() + (size_t(w) * TCAP + t) * H + off_q;
                    reinterpret_cast<uint4*>(pbuf)[li] =
                        __ldcg(reinterpret_cast<const uint4*>(rbase) + li);
                  } else {
                    const uint8_t* const scbase = get_ret_in() + size_t(W) * TCAP * H +
                                                  (size_t(w) * TCAP + t) * get_SC_BYTES() + off_sc;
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
              } else if constexpr (kRetFp6) {
                const uint16_t* const us_row = s_uslot + tj * 8;
                const int off_q = chk * 192;
                const int off_sc = chk * 16;
                uint32_t w_pack = 0u;
                int np = 0;
                for (int w = 0; w < W; ++w) {
                  if (!((rem_act >> w) & 1u)) continue;
                  if (us_row[w] == 0xFFFFu) continue;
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
                  const uint8_t* const rrow =
                      get_ret_in() + (size_t(w) * TCAP + int(us_row[w])) * get_R_RET_FP6();
                  const uint4* const src4 =
                      (li < 12) ? (reinterpret_cast<const uint4*>(rrow + off_q) + li)
                                : reinterpret_cast<const uint4*>(rrow + get_Q_BYTES_FP6() + off_sc);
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
                  if (us_row[w] == 0xFFFFu) continue;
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
                  const uint8_t* const rrow =
                      get_ret_in() + (size_t(w) * TCAP + int(us_row[w])) * get_R_RET();
                  if (li < 16) {
                    reinterpret_cast<uint4*>(pbuf)[li] =
                        __ldcg(reinterpret_cast<const uint4*>(rrow + off_q) + li);
                  } else {
                    *reinterpret_cast<uint2*>(pbuf + 256) =
                        __ldcg(reinterpret_cast<const uint2*>(rrow + H + off_sc));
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
            for (; v < cv1; v += kTma160Threads) {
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
                    for (int w = 0; w < W; ++w) {
                      if (!((rem_act >> w) & 1u)) continue;
                      const uint8_t* const rrow = get_ret_in() + (size_t(w) * TCAP + t) * H;
                      const uint16_t* const rsc = reinterpret_cast<const uint16_t*>(
                          get_ret_in() + size_t(W) * TCAP * H +
                          (size_t(w) * TCAP + t) * get_SC_BYTES());
                      const uint16_t sc_u16 = __ldcg(rsc + sc_col);
                      const uint2 q8 = __ldcg(reinterpret_cast<const uint2*>(rrow + h8));
                      const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                      const int8_t* const qb = reinterpret_cast<const int8_t*>(&q8);
#pragma unroll
                      for (int r = 0; r < 8; ++r) s[r] += sc_f * float(qb[r]);
                    }
                  } else {
                    const uint16_t* const us_row = s_uslot + tj * 8;
                    if constexpr (kRetFp6) {
                      const int sc_col_fp6 = hv >> 2;
                      const int blk64 = hv >> 3;
                      const int sub = hv & 7;
                      for (int w = 0; w < W; ++w) {
                        if (!((rem_act >> w) & 1u)) continue;
                        const uint16_t u_ret = us_row[w];
                        if (u_ret == 0xFFFFu) continue;
                        const uint8_t* const rrow =
                            get_ret_in() + (size_t(w) * TCAP + u_ret) * get_R_RET_FP6();
                        const uint8_t* const rblk = rrow + blk64 * 48;
                        const uint16_t sc_u16 =
                            __ldcg(reinterpret_cast<const uint16_t*>(rrow + get_Q_BYTES_FP6()) +
                                   sc_col_fp6);
                        const uint32_t lo32 = __ldcg(reinterpret_cast<const uint32_t*>(rblk) + sub);
                        const uint16_t hi16 =
                            __ldcg(reinterpret_cast<const uint16_t*>(rblk + 32) + sub);
                        const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                        dequant_fp6_e2m3_8(lo32, hi16, sc_f, s);
                      }
                    } else {
                      for (int w = 0; w < W; ++w) {
                        if (!((rem_act >> w) & 1u)) continue;
                        const uint16_t u_ret = us_row[w];
                        if (u_ret == 0xFFFFu) continue;
                        const uint8_t* const rrow =
                            get_ret_in() + (size_t(w) * TCAP + u_ret) * get_R_RET();
                        const uint16_t sc_u16 =
                            __ldcg(reinterpret_cast<const uint16_t*>(rrow + H) + sc_col);
                        const uint2 q8 = __ldcg(reinterpret_cast<const uint2*>(rrow + h8));
                        const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                        const int8_t* const qb = reinterpret_cast<const int8_t*>(&q8);
#pragma unroll
                        for (int r = 0; r < 8; ++r) s[r] += sc_f * float(qb[r]);
                      }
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
              hv += kTma160Threads;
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
                                                     : ld_acq_sys_i32(get_lsa_ret_flag() + w);
                if (static_cast<int>(static_cast<unsigned>(v) -
                                     static_cast<unsigned>(get_epoch())) >= 0)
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
  // PHASE 6: Last CTA resets per-get_epoch() counters + World GIN Exit Barrier
  // ===============================================================================================
  if (tid == 0) {
    fence_acq_rel_gpu();
    s_ok = (atomicAdd(&a.ctrl->exit_bar, 1) == get_ncta() - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_ok) {
    const bool gmap_ok = (a.ctrl->gmap_ready == get_epoch() && a.ctrl->gmap_err != get_epoch());
    const int act_reset = gmap_ok ? a.gmap->act_el : 0;
    const int tg_reset = (gmap_ok && act_reset > 0) ? a.gmap->grp_prefix[act_reset] : 0;
    for (int i = tid; i < tg_reset; i += kTma160Threads) a.grp_l1_done[i] = 0;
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
                             get_epoch());
            }
          }
          int* const my_ef = reinterpret_cast<int*>(a.sym_local + a.off.lsa_exit_flag);
          for (int w = 0; w < W; ++w) {
            if (w != a.rank) wait_ge_i32(my_ef + w, get_epoch(), true);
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
            if (get_c_gin() >= 2) a.ctrl->gin_ep_r1[w] += 1ull;
            if (gmap_ok) a.ctrl->gin_disp_u_base[w] += uint64_t(a.gmap->expect_ret[w]);
          }
        }
      }
      a.ctrl->epoch = get_epoch();
      fence_acq_rel_gpu();
    }
  }
}

}  // namespace fused_ep
