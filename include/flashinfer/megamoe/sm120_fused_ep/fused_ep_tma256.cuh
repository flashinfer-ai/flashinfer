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
// fused_ep_tma256.cuh: TileMode::kTmaX256 (12-Warp Warp-Specialized Async-Epilogue M=256, R=64)
//   High-arithmetic-intensity unified GIN/hybrid kernel for large-B SM120:
//     - 12 warps (384 threads, 1 CTA/SM, STACK:0)
//       * Warps 0..7 (256 threads): Dedicated Math Warps (8x1 M x N grid, 32 W rows x 64 tok
//       rows/warp)
//       * Warp  8    ( 32 threads): Dedicated TMA Producer Warp (2D-TMA W box=256 + 2D-TMA X box=64
//       + cp.async SFB/SFA)
//       * Warps 9..11( 96 threads): Dedicated Async Epilogue Warps (zero-bank-conflict SwiGLU+quant
//       || FC2 fold+ret)
//     - Expert-indexed rb-outer/gi-inner Spatial L2-Multicast Work Queue + active-expert compaction
//     - Disjoint s_epi_d (32 KB FP4 / 16 KB FP8) alongside 3-stage FP4 (99,328 B) / 2-stage FP8
//     (100,096 B) K-loop ring
#pragma once

namespace fused_ep {

struct Tma256Task {
  int el;
  int rb;
  int ch;
  int r0;
  int nrow;
  int rbase;
  int is_l1;
  int my_gid;
  int is_last_ch;
  int pad[3];
};
static_assert(sizeof(Tma256Task) == 48, "Tma256Task must be 48 bytes");

template <ActDtype kAct, bool kHwUnpack = false>
struct FusedEpTma256Geo {
  static constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  static constexpr bool kHwUnpackFp8 = kIsFp8 && kHwUnpack;
  static constexpr int kM = 256;
  static constexpr int kR = 64;
  static constexpr int kStages = kHwUnpackFp8 ? 2 : 3;
  static constexpr int kWRowBytes =
      kHwUnpackFp8 ? 128 : 64;                          // 16U4 SW128 (HW-unpack FP8) vs UINT8 SW64
  static constexpr int kWTxBytes = kM * 64;             // 16384 B DRAM tx for all modes
  static constexpr int kXRowBytes = kIsFp8 ? 128 : 64;  // SW128 (FP8) vs SW64 (FP4)
  static constexpr int kXTxBytes = kR * kXRowBytes;     // 4096 B (FP4) or 8192 B (FP8)
  static constexpr int kWBytes = kM * kWRowBytes;       // 16384 B (SW64) or 32768 B (HW-unpack FP8)
  static constexpr int kXBytes = kR * kXRowBytes;       // 4096 B (FP4) or 8192 B (FP8)
  static constexpr int kStageBytes =
      kWBytes + kXBytes;  // 20480 (FP4) / 24576 (FP8-SW) / 40960 (FP8-HW)
  static constexpr int kRingsBytes =
      kStages * kStageBytes;  // 61440 (FP4) / 73728 (FP8-SW) / 81920 (FP8-HW)

  static constexpr int kSfbOff = kRingsBytes;
  static constexpr int kSfbBytes = kStages * kR * 4;  // 768 B (3-stage) or 512 B (2-stage)
  static constexpr int kSfaOff = kSfbOff + kSfbBytes;
  static constexpr int kSfaStageBytes = kM * 4;  // 1024 B (256 x uint32_t)
  static constexpr int kSfaBytes = kHwUnpackFp8 ? 0 : (kStages * kSfaStageBytes);
  static constexpr int kWorkBytes = kRingsBytes;  // scratch region for Phase 1/2/3/5

  static constexpr int kBarOff = (kSfaOff + kSfaBytes + 127) & ~127;  // 128B aligned
  static constexpr int kBarBytes = 128;                               // 16 mbarriers
  static constexpr int kScalOff = kBarOff + kBarBytes;                // 64 ints = 256 B
  static constexpr int kTaskOff = kScalOff + 256;  // 3 * Tma256Task (2 ring + 1 epi) = 144 B
  static constexpr int kEpiMaxRows = kIsFp8 ? 32 : kR;
  static constexpr int kEpiMetaOff = (kTaskOff + 3 * int(sizeof(Tma256Task)) + 15) & ~15;
  static constexpr int kEpiMetaBytes = kEpiMaxRows * 8;  // 512 B (FP4) / 256 B (FP8)
  static constexpr int kEpiDOff = (kEpiMetaOff + kEpiMetaBytes + 127) & ~127;
  static constexpr int kEpiDBytes = kIsFp8 ? 16384 : 32768;  // 32KB (FP4) / 16KB (FP8)
  static constexpr int kRetLsaOff = (kEpiDOff + kEpiDBytes + 15) & ~15;
  static constexpr int kRetLsaBytes = 6 * 256;                  // 1536 B (6 half-warp slots)
  static constexpr int kSmemBytes = kRetLsaOff + kRetLsaBytes;  // 100736 B (FP4) / 101248 B (FP8)
  static_assert(kSmemBytes <= 101376, "FusedEpTma256Geo SMEM exceeds SM120 99KB opt-in budget");
};

__device__ __forceinline__ void tma256_prof_add(uint64_t* prof, int idx, uint64_t dt) {
  atomicAdd(reinterpret_cast<unsigned long long*>(&prof[idx]), static_cast<unsigned long long>(dt));
}
__device__ __forceinline__ void tma256_prof_max_rel(uint64_t* prof, int idx, uint64_t t0) {
  const uint64_t now = gtime();
  const uint64_t rel = (now > t0) ? (now - t0) : 0ull;
  atomicMax(reinterpret_cast<unsigned long long*>(&prof[idx]),
            static_cast<unsigned long long>(rel));
}

template <bool kHasGin, ActDtype kAct, bool kUsePace = false, bool kRetFp6 = false,
          bool kHwUnpack = false>
__global__ void __launch_bounds__(kTmaThreads, 1)
    fused_ep_tma256_kernel(const __grid_constant__ FusedEpArgs a) {
  using G = FusedEpTma256Geo<kAct, kHwUnpack>;
  constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  extern __shared__ __align__(1024) uint8_t dyn[];
  const uint32_t sbase = smem_u32(dyn);
  const uint32_t wfull = sbase + G::kBarOff;
  const uint32_t wempty = wfull + 32;
  const uint32_t task_full = wfull + 64;
  const uint32_t task_free = wfull + 80;
  const uint32_t epi_full = wfull + 96;
  const uint32_t epi_free = wfull + 104;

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
  int* const s_need_u = s_scal + 24;  // [kMaxWorld]

  Tma256Task* const s_task = reinterpret_cast<Tma256Task*>(dyn + G::kTaskOff);
  Tma256Task* const s_epi_task = s_task + 2;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = int(blockIdx.x);
  const int W = a.W, EL = a.EL, H = a.H, I = a.I, T = a.T, TOPK = a.TOPK, TCAP = a.TCAP;
  const int MS = meta_ints(EL);
  const int MS_LSA = meta_ints_lsa(EL);
  const int act_stride = kIsFp8 ? H : (H >> 1);
  const int inter_stride = kIsFp8 ? I : (I >> 1);
  const int MAX_R_DST = TCAP * TOPK;
  const uint32_t gin_mask = kHasGin ? a.gin_mask : 0u;
  auto n_lsa_peers_fn = [&]() { return s_scal[49]; };
  auto n_gin_peers_fn = [&]() { return s_scal[50]; };
  auto RX_fn = [&]() { return s_scal[51]; };
  auto Q_BYTES_FP6_fn = [&]() { return (a.H * 3) >> 2; };
  auto SC_BYTES_FP6_fn = [&]() { return (((a.H >> 5) * 2) + 15) & ~15; };
  auto R_RET_fn = [&]() { return s_scal[52]; };
  auto SC_BYTES_fn = [&]() { return s_scal[53]; };
  auto has_lsa_peer_fn = [&]() { return (s_scal[48] & 1) != 0; };
  auto use_bulk_pack_fn = [&]() { return (s_scal[48] & 2) != 0; };
  auto pex_disp_gate_fn = [&]() { return kHasGin && ((s_scal[48] & 4) != 0); };
  auto pex_ret_gate_fn = [&]() { return kHasGin && ((s_scal[48] & 8) != 0); };
  auto pex_ret_sig_fn = [&]() { return kHasGin && ((s_scal[48] & (8 | 64)) != 0); };
  auto p2p_disp_gate_fn = [&]() { return ((s_scal[48] & 16) != 0); };
  auto p2p_defer_ret_fn = [&]() { return (!kHasGin) && ((s_scal[48] & 32) != 0); };
  auto p2p_stream_ret_fn = [&]() { return (s_scal[48] & 128) != 0; };
  auto p2p_7peer_fn = [&]() { return (s_scal[48] & 256) != 0; };
  auto p2p_wave_fn = [&]() { return (s_scal[48] & 512) != 0; };
  auto p2p_stage_ret_fn = [&]() { return p2p_defer_ret_fn() || p2p_stream_ret_fn(); };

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
    s_scal[15] = nc;
    {
      const uint32_t all_rem_mask = ((1u << W) - 1u) & ~(1u << a.rank);
      const uint32_t lsa_rem_mask = all_rem_mask & ~gin_mask;
      const int nl = __popc(lsa_rem_mask);
      const int ng = __popc(gin_mask);
      const uint32_t sock_mask = (W == 8) ? ((a.rank < 4) ? 0x0Fu : 0xF0u) : 0xFFu;
      const int n_intra_lsa = __popc(lsa_rem_mask & sock_mask);
      const bool use_7peer = (nl >= 1) && (a.p2p_gate == 9 || a.p2p_gate == 10 ||
                                           (a.p2p_gate == -1 && W >= 8 && nl >= 3 && T >= 256));
      const bool use_wave =
          use_7peer && (a.p2p_gate == 10) && (W == 8) && (n_intra_lsa > 0) && (n_intra_lsa < nl);
      const bool ubp =
          (nl >= 1) &&
          (use_7peer || ((T >= 512) && (a.p2p_gate == 1 || a.p2p_gate == 2 || a.p2p_gate == 8 ||
                                        (a.p2p_gate == -1 && kHasGin && nl >= 2 && T >= 1024))));
      const bool dg = ubp && (a.p2p_gate != 8);
      const bool p2p_stream_ret = (nl >= 1) && (T >= 512) && (a.p2p_gate == 6 || a.p2p_gate == 7);
      int fl = 0;
      if (nl != 0) fl |= 1;
      if (ubp) fl |= 2;
      if (kHasGin && dg) fl |= 4;
      if (kHasGin && (nl >= 1) && (T >= 1024) && (a.p2p_gate == 2 || a.p2p_gate == 3)) fl |= 8;
      if (kHasGin && (nl >= 1) && (T >= 1024) && (a.p2p_gate == 5)) fl |= 64;
      if (dg && ((!kHasGin) || use_7peer)) fl |= 16;
      if ((!kHasGin) && (nl >= 1) && (a.p2p_gate == 2 || a.p2p_gate == 3 || a.p2p_gate == 4))
        fl |= 32;
      if (p2p_stream_ret) fl |= 128;
      if (use_7peer) fl |= 256;
      if (use_wave) fl |= 512;
      s_scal[14] = nc + (p2p_stream_ret ? nl : 0);
      s_scal[48] = fl;
      s_scal[49] = nl;
      s_scal[50] = ng;
      s_scal[55] = n_intra_lsa;
      s_scal[51] = int(kIsFp8 ? disp_row_bytes_fp8(H) : disp_row_bytes_fp4(H));
      s_scal[52] = kRetFp6 ? (Q_BYTES_FP6_fn() + SC_BYTES_FP6_fn()) : int(ret_row_bytes(H));
      s_scal[53] = kRetFp6 ? SC_BYTES_FP6_fn() : int(ret_scale_bytes(H));
      s_scal[54] = int(gridDim.x);
    }
    if constexpr (kIsFp8 && kUsePace) s_scal[63] = static_cast<int>(a.fp8_pace_sched);
    if (bid == 0 && a.record_ts) a.ctrl->ts[0] = gtime();
  }
  __syncthreads();
  const int& c_gin = s_scal[13];
  const int& n_comm_ctas = s_scal[14];
  const int& n_gin_comm = s_scal[15];
  const int& ncta = s_scal[54];
  const size_t db_slot = (a.zero_barrier != 0) ? size_t(s_epoch & 1) : 0u;
  const size_t off_stab2_in = a.off.stab2_in + db_slot * a.off.stab2_in_stride;
  const size_t off_disp_in = a.off.disp_in + db_slot * a.off.disp_in_stride;
  const size_t off_ret_in = a.off.ret_in + db_slot * a.off.ret_in_stride;
  const size_t off_lsa_disp_prog = a.off.lsa_disp_prog + db_slot * a.off.lsa_disp_prog_stride;
  int* const meta_out = reinterpret_cast<int*>(a.sym_local + a.off.meta_out);
  int* const meta_in = reinterpret_cast<int*>(a.sym_local + a.off.meta_in);
  uint2* const stab2_out = reinterpret_cast<uint2*>(a.sym_local + a.off.stab2_out);
  uint2* const stab2_in = reinterpret_cast<uint2*>(a.sym_local + off_stab2_in);
  uint8_t* const disp_out = a.sym_local + a.off.disp_out;
  uint8_t* const disp_in = a.sym_local + off_disp_in;
  uint8_t* const ret_pack_out = a.sym_local + a.off.ret_pack_out;
  uint8_t* const ret_in = a.sym_local + off_ret_in;
  int* const lsa_meta_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_meta_flag);
  uint64_t* const lsa_disp_prog = reinterpret_cast<uint64_t*>(a.sym_local + off_lsa_disp_prog);
  int* const lsa_ret_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_ret_flag);
  auto my_proto_fn = [&]() { return proto_sig_v10(6, 0, int(kAct), a.H >> 8, a.TOPK, a.EL); };
  const int& epoch = s_epoch;
  auto gin_mhalf_fn = [&]() { return (s_epoch & 1) * a.W * meta_ints_lsa(a.EL); };

  // ===============================================================================================
  // PHASE 1: Parallel Multi-CTA (W * p1_P) tail CTAs build meta + stab2 + u_tok_map + ret_slot_of
  //   Skewed descending ord_rk aligns dispatch u_idx (min_rk) and return r_slot (max_rk) with
  //   gmap->ord.
  // ===============================================================================================
  {
    const int p1_P =
        (T >= 256) ? min(kP1MaxP, max(1, (ncta - n_comm_ctas - 1 - 4 * max(0, W - 1)) / max(1, W)))
                   : 1;
    const int p1_idx = ncta - 1 - bid;
    if (p1_idx >= 0 && p1_idx < W * p1_P) {
      const int d = p1_idx / p1_P;
      const int sub = p1_idx - d * p1_P;
      const int t0 = (sub * T) / p1_P;
      const int t1 = ((sub + 1) * T) / p1_P;
      const int ntk_sub = t1 - t0;
      const bool cache_tok = (ntk_sub <= 512);
      const int64_t we64 = int64_t(W * EL);
      const bool d_is_gin = (d != a.rank) && (((gin_mask >> d) & 1u) != 0u);
      int* const s_el_cnt = reinterpret_cast<int*>(dyn);
      int* const s_u_cnt = s_el_cnt + kMaxEl;
      int* const s_r_cnt = s_u_cnt + kMaxEl;
      int* const s_el_cur = s_r_cnt + kMaxEl;
      int* const s_u_cur = s_el_cur + kMaxEl;
      int* const s_r_cur = s_u_cur + kMaxEl;
      int* const s_ord_rk = s_r_cur + kMaxEl;
      int* const s_tot_el = s_ord_rk + kMaxEl;
      int16_t* const s_ids = reinterpret_cast<int16_t*>(dyn + 4096);
      uint32_t* const s_w = reinterpret_cast<uint32_t*>(dyn + (cache_tok ? 12288 : 10240));
      int* const p1_sub_el = a.p1_scratch + (size_t(d) * kP1MaxP) * kMaxEl;
      int* const p1_sub_u = a.p1_scratch + (size_t(kMaxWorld + d) * kP1MaxP) * kMaxEl;
      int* const p1_sub_r = a.p1_scratch + (size_t(2 * kMaxWorld + d) * kP1MaxP) * kMaxEl;
      int* const mo = (d == a.rank)
                          ? (meta_in + gin_mhalf_fn() + size_t(a.rank) * MS)
                          : (d_is_gin ? (meta_out + size_t(d) * MS)
                                      : (reinterpret_cast<int*>(a.peer_lsa[d] + a.off.meta_in) +
                                         gin_mhalf_fn() + size_t(a.rank) * MS));
      uint2* const st_dst =
          (d == a.rank) ? (stab2_in + size_t(a.rank) * MAX_R_DST)
                        : (d_is_gin ? (stab2_out + size_t(d) * MAX_R_DST)
                                    : (reinterpret_cast<uint2*>(a.peer_lsa[d] + off_stab2_in) +
                                       size_t(a.rank) * MAX_R_DST));

      const bool p1_fast_id = (tune_ord_mode(a) != 2);
      for (int u = tid; u < EL; u += kTmaThreads) {
        s_el_cnt[u] = s_u_cnt[u] = s_r_cnt[u] = 0;
        if (p1_fast_id) s_ord_rk[u] = u;
      }
      __syncthreads();

      // Step 1: Load slice & count per-expert hits s_el_cnt[loc] (and s_u_cnt/s_r_cnt in 1 pass
      // when p1_fast_id)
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
          int min_loc = EL;
          int max_loc = -1;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            if (k < TOPK) {
              const int e = er[k];
              if (e >= 0 && e / EL == d) {
                const int loc = e - d * EL;
                tid_p[k] = static_cast<int16_t>(loc);
                atomic_add_smem_agg(s_el_cnt, loc);
                if (p1_fast_id) {
                  min_loc = min(min_loc, loc);
                  max_loc = max(max_loc, loc);
                }
              } else {
                tid_p[k] = static_cast<int16_t>(-1);
              }
            }
          }
          if (p1_fast_id && min_loc < EL) {
            atomic_add_smem_agg(s_u_cnt, min_loc);
            if (d_is_gin) atomic_add_smem_agg(s_r_cnt, max_loc);
          }
        }
        __syncthreads();
      } else {
        constexpr int kTileT = 384;
        for (int tbase = t0; tbase < t1; tbase += kTileT) {
          const int ntk = min(kTileT, t1 - tbase);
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
            int min_loc = EL;
            int max_loc = -1;
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              const int e = er[k];
              if (e >= 0 && e / EL == d) {
                const int loc = e - d * EL;
                atomic_add_smem_agg(s_el_cnt, loc);
                if (p1_fast_id) {
                  min_loc = min(min_loc, loc);
                  max_loc = max(max_loc, loc);
                }
              }
            }
            if (p1_fast_id && min_loc < EL) {
              atomic_add_smem_agg(s_u_cnt, min_loc);
              if (d_is_gin) atomic_add_smem_agg(s_r_cnt, max_loc);
            }
          }
          __syncthreads();
        }
      }
      for (int u = tid; u < EL; u += kTmaThreads) {
        p1_sub_el[sub * kMaxEl + u] = s_el_cnt[u];
        if (p1_fast_id) {
          p1_sub_u[sub * kMaxEl + u] = s_u_cnt[u];
          if (d_is_gin) p1_sub_r[sub * kMaxEl + u] = s_r_cnt[u];
        }
      }
      if (!p1_fast_id) {
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
          s_scal[30] = (atom_add_acq_rel_gpu(&a.ctrl->p1_bar0[d], 1) == p1_P - 1) ? 1 : 0;
        }
        __syncthreads();

        // Step 2: Last CTA aggregates expert counts, writes mo[0..EL-1], computes s_ord_rk
        if (s_scal[30] != 0) {
          if (tid == 0) a.ctrl->p1_bar0[d] = 0;
          for (int e = tid; e < EL; e += kTmaThreads) {
            int tot = 0;
            for (int s = 0; s < p1_P; ++s) tot += p1_sub_el[s * kMaxEl + e];
            s_tot_el[e] = tot;
            mo[e] = tot;
          }
          __syncthreads();
          if (warp == 0) {
            int tot_c = 0, max_c = 0, act_el = 0;
            for (int base = 0; base < EL; base += 32) {
              const int e = base + lane;
              const int c = (e < EL) ? s_tot_el[e] : 0;
              tot_c += c;
              act_el += (c > 0) ? 1 : 0;
              max_c = max(max_c, c);
            }
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
              tot_c += __shfl_xor_sync(0xffffffffu, tot_c, o);
              act_el += __shfl_xor_sync(0xffffffffu, act_el, o);
              max_c = max(max_c, __shfl_xor_sync(0xffffffffu, max_c, o));
            }
            const int mean_c = (act_el > 0) ? (tot_c / act_el) : 0;
            const int eff_el_p1 = (a.el_logical > 0 && a.el_logical < EL) ? a.el_logical : EL;
            const bool p1_skew = ((act_el * 4 < eff_el_p1 * 3) || (max_c * 2 > 5 * max(1, mean_c)));
            if (lane == 0) s_scal[31] = p1_skew ? 1 : 0;
          }
          __syncthreads();
          const bool p1_skew = (s_scal[31] != 0);
          for (int e = tid; e < EL; e += kTmaThreads) {
            int rk = e;
            if (p1_skew) {
              const int ce = s_tot_el[e];
              rk = 0;
              for (int j = 0; j < EL; ++j) {
                const int cj = s_tot_el[j];
                if (cj > ce || (cj == ce && j < e)) ++rk;
              }
            }
            s_ord_rk[e] = rk;
            a.ctrl->p1_ord_rk[d][e] = rk;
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
          for (int u = tid; u < EL; u += kTmaThreads) {
            s_ord_rk[u] = a.ctrl->p1_ord_rk[d][u];
          }
          __syncthreads();
        }

        // Step 3: Count s_u_cnt[min_rk] and (when d_is_gin) s_r_cnt[max_rk]
        if (cache_tok) {
          for (int j = tid; j < ntk_sub; j += kTmaThreads) {
            const int16_t* const tid_p = s_ids + j * TOPK;
            int min_rk = EL;
            int max_rk = -1;
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              if (k < TOPK) {
                const int loc = int(tid_p[k]);
                if (loc >= 0) {
                  const int rk = s_ord_rk[loc];
                  min_rk = min(min_rk, rk);
                  max_rk = max(max_rk, rk);
                }
              }
            }
            if (min_rk < EL) {
              atomic_add_smem_agg(s_u_cnt, min_rk);
              if (d_is_gin) atomic_add_smem_agg(s_r_cnt, max_rk);
            }
          }
          __syncthreads();
        } else {
          constexpr int kTileT = 384;
          for (int tbase = t0; tbase < t1; tbase += kTileT) {
            const int ntk = min(kTileT, t1 - tbase);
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
              int min_rk = EL;
              int max_rk = -1;
#pragma unroll
              for (int k = 0; k < kMaxTopk; ++k) {
                const int e = er[k];
                if (e >= 0 && e / EL == d) {
                  const int rk = s_ord_rk[e - d * EL];
                  min_rk = min(min_rk, rk);
                  max_rk = max(max_rk, rk);
                }
              }
              if (min_rk < EL) {
                atomic_add_smem_agg(s_u_cnt, min_rk);
                if (d_is_gin) atomic_add_smem_agg(s_r_cnt, max_rk);
              }
            }
            __syncthreads();
          }
        }
        for (int u = tid; u < EL; u += kTmaThreads) {
          p1_sub_u[sub * kMaxEl + u] = s_u_cnt[u];
          if (d_is_gin) p1_sub_r[sub * kMaxEl + u] = s_r_cnt[u];
        }
      }
      fence_acq_rel_gpu();
      __syncthreads();
      if (tid == 0) {
        s_scal[30] = (atom_add_acq_rel_gpu(&a.ctrl->p1_bar1[d], 1) == p1_P - 1) ? 1 : 0;
      }
      __syncthreads();

      // Step 4: Last CTA computes exclusive prefix sums across subs & buckets, writes mo[EL..EL+3]
      if (s_scal[30] != 0) {
        if (tid == 0) a.ctrl->p1_bar1[d] = 0;
        for (int e = tid; e < EL; e += kTmaThreads) {
          int se = 0, su = 0, sr = 0;
          for (int s = 0; s < p1_P; ++s) {
            const int ce = p1_sub_el[s * kMaxEl + e];
            p1_sub_el[s * kMaxEl + e] = se;
            se += ce;
            const int cu = p1_sub_u[s * kMaxEl + e];
            p1_sub_u[s * kMaxEl + e] = su;
            su += cu;
            if (d_is_gin) {
              const int cr = p1_sub_r[s * kMaxEl + e];
              p1_sub_r[s * kMaxEl + e] = sr;
              sr += cr;
            }
          }
          s_el_cnt[e] = se;
          if (p1_fast_id) mo[e] = se;
          s_u_cnt[e] = su;
          s_r_cnt[e] = sr;
        }
        __syncthreads();
        if (warp == 0) {
          int r_run = 0, u_run = 0, rs_run = 0;
          for (int base = 0; base < EL; base += 32) {
            const int el = base + lane;
            const int c = (el < EL) ? s_el_cnt[el] : 0;
            const int u = (el < EL) ? s_u_cnt[el] : 0;
            const int r = (el < EL) ? s_r_cnt[el] : 0;
            int ic = c, iu = u, ir = r;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int yc = __shfl_up_sync(0xffffffffu, ic, o);
              const int yu = __shfl_up_sync(0xffffffffu, iu, o);
              const int yr = __shfl_up_sync(0xffffffffu, ir, o);
              if (lane >= o) {
                ic += yc;
                iu += yu;
                ir += yr;
              }
            }
            if (el < EL) {
              s_el_cur[el] = r_run + ic - c;
              s_u_cur[el] = u_run + iu - u;
              s_r_cur[el] = rs_run + ir - r;
            }
            r_run += __shfl_sync(0xffffffffu, ic, 31);
            u_run += __shfl_sync(0xffffffffu, iu, 31);
            rs_run += __shfl_sync(0xffffffffu, ir, 31);
          }
          if (lane == 0) {
            mo[EL] = u_run;
            mo[EL + 1] = r_run;
            mo[EL + 2] = T;
            mo[EL + 3] = my_proto_fn();
            a.ctrl->g_peer_u_tot[d] = u_run;
            a.ctrl->g_peer_r_tot[d] = r_run;
          }
        }
        __syncthreads();
        for (int e = tid; e < EL; e += kTmaThreads) {
          const int be = s_el_cur[e];
          const int bu = s_u_cur[e];
          const int br = s_r_cur[e];
          for (int s = 0; s < p1_P; ++s) {
            p1_sub_el[s * kMaxEl + e] += be;
            p1_sub_u[s * kMaxEl + e] += bu;
            if (d_is_gin) p1_sub_r[s * kMaxEl + e] += br;
          }
        }
        if (d == a.rank)
          fence_acq_rel_gpu();
        else
          fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) st_rel_gpu_i32(&a.ctrl->p1_step2[d], epoch);
      } else {
        if (tid == 0) wait_ge_i32(&a.ctrl->p1_step2[d], epoch, false);
        __syncthreads();
      }

      // Step 5: Scatter u_tok_map, ret_slot_of, and stab2 in parallel across p1_P CTAs
      for (int u = tid; u < EL; u += kTmaThreads) {
        s_el_cur[u] = p1_sub_el[sub * kMaxEl + u];
        s_u_cur[u] = p1_sub_u[sub * kMaxEl + u];
        if (d_is_gin) s_r_cur[u] = p1_sub_r[sub * kMaxEl + u];
      }
      __syncthreads();
      if (cache_tok) {
        for (int j = tid; j < ntk_sub; j += kTmaThreads) {
          const int t = t0 + j;
          const int16_t* const tid_p = s_ids + j * TOPK;
          const uint32_t* const tw_p = s_w + j * TOPK;
          int min_rk = EL;
          int max_rk = -1;
          int hit_cnt = 0;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            if (k < TOPK) {
              const int loc = int(tid_p[k]);
              if (loc >= 0) {
                const int rk = s_ord_rk[loc];
                min_rk = min(min_rk, rk);
                max_rk = max(max_rk, rk);
                ++hit_cnt;
              }
            }
          }
          if (hit_cnt > 0) {
            const int u_idx = atomic_inc_smem_agg(s_u_cur, min_rk);
            if (d != a.rank) a.u_tok_map[size_t(d) * TCAP + u_idx] = uint16_t(t);
            const uint32_t u_field = (d == a.rank) ? uint32_t(t) : uint32_t(u_idx);
            uint32_t r_field = uint32_t(t);
            if (d_is_gin) {
              const int r_slot = atomic_inc_smem_agg(s_r_cur, max_rk);
              a.ret_slot_of[size_t(d) * TCAP + t] = uint16_t(r_slot);
              r_field = uint32_t(r_slot);
            }
            const uint32_t meta = (r_field << 19) | (u_field << 6) | uint32_t(hit_cnt);
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              if (k < TOPK) {
                const int loc = int(tid_p[k]);
                if (loc >= 0) {
                  const int rpos = atomic_inc_smem_agg(s_el_cur, loc);
                  st_dst[rpos] = make_uint2(meta, tw_p[k]);
                }
              }
            }
          }
        }
        __syncthreads();
      } else {
        constexpr int kTileT = 384;
        for (int tbase = t0; tbase < t1; tbase += kTileT) {
          const int ntk = min(kTileT, t1 - tbase);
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
            int min_rk = EL;
            int max_rk = -1;
            int hit_cnt = 0;
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              const int e = er[k];
              if (e >= 0 && e / EL == d) {
                const int rk = s_ord_rk[e - d * EL];
                min_rk = min(min_rk, rk);
                max_rk = max(max_rk, rk);
                ++hit_cnt;
              }
            }
            if (hit_cnt > 0) {
              const int u_idx = atomic_inc_smem_agg(s_u_cur, min_rk);
              if (d != a.rank) a.u_tok_map[size_t(d) * TCAP + u_idx] = uint16_t(t);
              const uint32_t u_field = (d == a.rank) ? uint32_t(t) : uint32_t(u_idx);
              uint32_t r_field = uint32_t(t);
              if (d_is_gin) {
                const int r_slot = atomic_inc_smem_agg(s_r_cur, max_rk);
                a.ret_slot_of[size_t(d) * TCAP + t] = uint16_t(r_slot);
                r_field = uint32_t(r_slot);
              }
              const uint32_t meta = (r_field << 19) | (u_field << 6) | uint32_t(hit_cnt);
#pragma unroll
              for (int k = 0; k < kMaxTopk; ++k) {
                const int e = er[k];
                if (e >= 0 && e / EL == d) {
                  const int loc = e - d * EL;
                  const int rpos = atomic_inc_smem_agg(s_el_cur, loc);
                  st_dst[rpos] = make_uint2(meta, tw_p[k]);
                }
              }
            }
          }
          __syncthreads();
        }
      }
      if (d == a.rank)
        fence_acq_rel_gpu();
      else
        fence_acq_rel_sys();
      __syncthreads();
      if (tid == 0) {
        if (atom_add_acq_rel_gpu(&a.ctrl->p1_bar2[d], 1) == p1_P - 1) {
          a.ctrl->p1_bar2[d] = 0;
          if (d == a.rank) {
            fence_acq_rel_gpu();
            st_rel_gpu_i32(&a.ctrl->local_meta_flag, epoch);
            if (a.record_ts) a.ctrl->ts[1] = gtime();
          } else {
            fence_acq_rel_sys();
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
  if constexpr (kHasGin) {
    if (bid < n_gin_comm) {
      const bool per_peer_comm = (a.comm_per_gin == 0);
      const int n_gp_tot = n_gin_peers_fn();
      const bool compact_split_c1 =
          (!per_peer_comm) && (c_gin == 1) && (n_gp_tot <= 5) && (a.n_gin_ctx > 1);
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
      auto nth_gin_peer = [&](int idx) -> int {
        int c = 0;
        for (int dd = 0; dd < W; ++dd) {
          if (dd != a.rank && ((gin_mask >> dd) & 1u) != 0u) {
            if (c == idx) return dd;
            ++c;
          }
        }
        return -1;
      };

      int disp_d = -1;
      int ret_d = -1;
      bool is_waiter_w = false;
      if (per_peer_comm) {
        if (comm_peer_d >= 0) {
          if (a.n_gin_ctx > 1) {
            if (warp == 0) disp_d = comm_peer_d;
            if (warp == 1) ret_d = comm_peer_d;
          } else {
            if (warp == 0) {
              disp_d = comm_peer_d;
              ret_d = comm_peer_d;
            }
          }
        } else {
          is_waiter_w = (warp == 0);
        }
      } else if (c_gin >= 2) {
        if (bid == 0) {
          if (warp < W && warp != a.rank && ((gin_mask >> warp) & 1u) != 0u) disp_d = warp;
          is_waiter_w = (warp == 8);
        } else {
          if (warp < W && warp != a.rank && ((gin_mask >> warp) & 1u) != 0u) ret_d = warp;
        }
      } else if (compact_split_c1) {
        if (warp < n_gp_tot) {
          disp_d = nth_gin_peer(warp);
        } else if (warp < 2 * n_gp_tot) {
          ret_d = nth_gin_peer(warp - n_gp_tot);
        } else if (warp == 11) {
          is_waiter_w = true;
        }
      } else {
        if (warp < W && warp != a.rank && ((gin_mask >> warp) & 1u) != 0u) {
          disp_d = warp;
          ret_d = warp;
        }
        is_waiter_w = (warp == 8);
      }

      const int ret_ctx0 = (a.n_gin_ctx > 1) ? 1 : 0;

      if (disp_d >= 0 || ret_d >= 0) {
        if (lane == 0) {
          const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
          ncclGinRequest_t req_f{};
          int ok_w = 1;
          if (disp_d >= 0) {
            const int d = disp_d;
            auto put_disp_prog = [&](auto& gin_d, const ncclTeam& wt_p, int peer, int u0, int u1,
                                     ncclGinSignal_t sig, uint64_t add_u, bool attach_sig) {
              constexpr size_t kMaxChunk = 128u * 1024u;
              const size_t total = size_t(u1 - u0) * RX_fn();
              const size_t dst_base = off_disp_in + (size_t(a.rank) * TCAP + u0) * RX_fn();
              const size_t src_base = a.off.disp_out + (size_t(peer) * TCAP + u0) * RX_fn();
              for (size_t off = 0; off < total; off += kMaxChunk) {
                const size_t len = min(kMaxChunk, total - off);
                if (!attach_sig || off + len < total) {
                  gin_d.put(wt_p, peer, a.win, dst_base + off, a.win, src_base + off, len,
                            ncclGin_None{}, ncclGin_None{}, ncclCoopThread(), ncclGin_None{},
                            cuda::thread_scope_thread, cuda::thread_scope_device);
                } else {
                  gin_d.put(wt_p, peer, a.win, dst_base + off, a.win, src_base + off, len,
                            ncclGin_StrongSignalAdd{sig, add_u}, ncclGin_None{}, ncclCoopThread(),
                            ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
                }
              }
            };
            if (!wait_ge_i32(&a.ctrl->route_ready[d], epoch, false)) ok_w = 0;
            ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                                NCCL_GIN_RESOURCE_SHARING_THREAD};
            if (ok_w) {
              fence_acq_rel_sys();
              const int r_tot = a.ctrl->g_peer_r_tot[d];
              if (r_tot > 0) {
                gin_d.put(
                    wt, d, a.win,
                    a.off.meta_in + (size_t(gin_mhalf_fn()) + size_t(a.rank) * MS) * sizeof(int),
                    a.win, a.off.meta_out + size_t(d) * MS * sizeof(int), size_t(MS) * sizeof(int),
                    ncclGin_None{}, ncclGin_None{}, ncclCoopThread(), ncclGin_None{},
                    cuda::thread_scope_thread, cuda::thread_scope_device,
                    ncclGinOptFlagsAggregateRequests);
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
                gin_d.put(
                    wt, d, a.win,
                    a.off.meta_in + (size_t(gin_mhalf_fn()) + size_t(a.rank) * MS) * sizeof(int),
                    a.win, a.off.meta_out + size_t(d) * MS * sizeof(int), size_t(MS) * sizeof(int),
                    ncclGin_StrongSignalAdd{sig_meta(a.rank, W), 1ull}, ncclGin_None{},
                    ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                    cuda::thread_scope_device);
              }
              const int u_tot = a.ctrl->g_peer_u_tot[d];
              if (pex_disp_gate_fn() && u_tot > 0 && ok_w) {
                if (!wait_ge_i32(&a.ctrl->p1d_ready, epoch, false)) {
                  ok_w = 0;
                  atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                  atomicAdd(&a.ctrl->err_count, 1);
                }
              }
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
              if (ok_w) {
                gin_d.flushAsync(wt, uint32_t(d), &req_f, ncclCoopThread());
                gin_d.wait(req_f, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
              }
              if (__builtin_expect(a.record_ts != 0, 0))
                tma256_prof_max_rel(a.ctrl->prof, 13, a.ctrl->ts[0]);
            }
            if (pex_ret_sig_fn()) {
              if (atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[2], 1) == n_gin_peers_fn()) {
                st_rel_gpu_i32(&a.ctrl->p1d_sub_ready[0], epoch);
              }
            }
          }
          if (ret_d >= 0) {
            const int d = ret_d;
            if (ok_w) {
              if (!wait_ge_i32(&a.ctrl->gmap_ready, epoch, false) || a.ctrl->gmap_err == epoch)
                ok_w = 0;
            }
            ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r{*a.dev_comm, ret_ctx0,
                                                                NCCL_GIN_RESOURCE_SHARING_THREAD};
            bool sent_ret_sig = false;
            const bool use_ret_gate =
                pex_ret_gate_fn() || (kHasGin && (n_lsa_peers_fn() >= 1) && (T >= 1024) &&
                                      (a.p2p_gate == 5) && (a.gmap->is_skewed != 0));
            if (use_ret_gate && ok_w) {
              if (!wait_ge_i32(&a.ctrl->p1d_sub_ready[0], epoch, false)) {
                ok_w = 0;
                atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                atomicAdd(&a.ctrl->err_count, 1);
              }
            }
            if (ok_w) {
              const int expect_ret = a.gmap->expect_ret[d];
              const int rpace = eff_ret_pace(a, kHasGin, kIsFp8);
              const bool is_skewed_ret = (a.gmap->is_skewed != 0);
              const int ret_shift = calc_ret_shift(expect_ret, rpace, is_skewed_ret);
              const int ret_chk = 1 << ret_shift;
              const int n_chks = (expect_ret + ret_chk - 1) >> ret_shift;
              const uint64_t* const ring = a.g_ret_ring + size_t(d) * TCAP;
              const uint64_t t0 = gtime();
              const uint32_t ep_u32 = uint32_t(epoch);
              const size_t r_ret_b = size_t(R_RET_fn());
              const size_t dst_base_d = off_ret_in + size_t(a.rank) * TCAP * r_ret_b;
              const size_t src_base_d = a.off.ret_pack_out + size_t(d) * TCAP * r_ret_b;
              const size_t max_ret_put = (rpace == 3) ? 65536u : ((rpace == 2) ? 262144u : 131072u);
              const bool do_ret_ecn = (rpace == 0 || rpace == 2 || rpace == 9 || rpace == 10 ||
                                       (rpace >= 12 && rpace <= 14))
                                          ? false
                                          : ((rpace == 4 || rpace == 5 || rpace == 6 ||
                                              rpace == 7 || rpace == 11 || rpace == 15)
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
              ncclGinRequest_t req_ret_pace{};
              size_t bytes_since_flush = 0;
              int qi = 0;
              while (ok_w && qi < n_chks) {
                uint64_t entry0 = 0ull;
                const uint64_t _trw0 = __builtin_expect(a.record_ts != 0, 0) ? gtime() : 0ull;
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
                if (__builtin_expect(a.record_ts != 0, 0)) {
                  tma256_prof_add(a.ctrl->prof, 12, gtime() - _trw0);
                  if (qi == 0) tma256_prof_max_rel(a.ctrl->prof, 18, a.ctrl->ts[0]);
                }
                int* const chks = reinterpret_cast<int*>(dyn + warp * 64);
                chks[0] = int(entry0 & 0xFFFFu);
                int nb_batch = 1;
                int next_qi = qi + 1;
                while (nb_batch < 16 && next_qi < n_chks) {
                  const uint64_t e_n = ld_acq_gpu_u64(ring + next_qi);
                  if (uint32_t(e_n >> 32) != ep_u32) break;
                  chks[nb_batch++] = int(e_n & 0xFFFFu);
                  ++next_qi;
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
                  const size_t dst_off = dst_base_d + size_t(r0_c) * r_ret_b;
                  const size_t src_off = src_base_d + size_t(r0_c) * r_ret_b;
                  const bool is_last_put = (bi == nb_batch);
                  for (size_t off = 0; off < total_b; off += max_ret_put) {
                    if (__builtin_expect(a.record_ts != 0, 0))
                      tma256_prof_add(a.ctrl->prof, 11, 1ull);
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
                  bytes_since_flush += total_b;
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
              gin_r.signal(wt, d, ncclGin_StrongSignalAdd{sig_ret(a.rank, W), 1ull},
                           ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                           cuda::thread_scope_device);
            }
            gin_r.flushAsync(wt, uint32_t(d), &req_f, ncclCoopThread());
            gin_r.wait(req_f, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
            if (__builtin_expect(a.record_ts != 0, 0))
              tma256_prof_max_rel(a.ctrl->prof, 10, a.ctrl->ts[0]);
          }
        }
      } else if (is_waiter_w) {
        ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_d{*a.dev_comm, 0,
                                                            NCCL_GIN_RESOURCE_SHARING_THREAD};
        ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r0{*a.dev_comm, ret_ctx0,
                                                             NCCL_GIN_RESOURCE_SHARING_THREAD};
        const uint64_t t0 = gtime();
        int ok_i = 1;
        if (lane == 0) {
          if (!wait_ge_i32(&a.ctrl->local_meta_flag, epoch, false)) ok_i = 0;
          for (int w = 0; w < W && ok_i; ++w) {
            if (w == a.rank) continue;
            if ((gin_mask >> w) & 1u) {
              const ncclGinSignal_t sg = sig_meta(w, W);
              const uint64_t target_sig = a.ctrl->gin_ep_prog[w] + 1ull;
              while (gin_d.readSignal(sg, 64, cuda::memory_order_acquire) < target_sig) {
                if (gtime() - t0 > kSpinNs) {
                  ok_i = 0;
                  break;
                }
                asm volatile("nanosleep.u32 32;");
              }
            } else {
              if (!wait_ge_i32(lsa_meta_flag + w, epoch, true)) ok_i = 0;
            }
          }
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
        bool signaled_disp_done = false;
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
        if (lane == 0 && (!ok_i || disp_pending == 0u)) {
          if (ok_i && a.record_ts) a.ctrl->ts[4] = gtime();
          if (pex_ret_sig_fn() && !signaled_disp_done) {
            signaled_disp_done = true;
            if (atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[2], 1) == n_gin_peers_fn()) {
              st_rel_gpu_i32(&a.ctrl->p1d_sub_ready[0], epoch);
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
              const uint32_t u_rdy = uint32_t(cur64);
              if (u_rdy > last_u[w]) {
                last_u[w] = u_rdy;
                st_rel_gpu_u64(&a.ctrl->disp_u_ready[w], prog_val64(uint32_t(epoch), u_rdy));
                progressed = 1;
                if (int(u_rdy) >= expect_u[w]) {
                  disp_pending &= ~(1u << w);
                  if (disp_pending == 0u) {
                    if (a.record_ts) a.ctrl->ts[4] = gtime();
                    if (pex_ret_sig_fn() && !signaled_disp_done) {
                      signaled_disp_done = true;
                      if (atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[2], 1) == n_gin_peers_fn()) {
                        st_rel_gpu_i32(&a.ctrl->p1d_sub_ready[0], epoch);
                      }
                    }
                  }
                }
              }
            }
            for (int w = 0; w < W; ++w) {
              if (!((ret_pending >> w) & 1u)) continue;
              const uint64_t target_sig = a.ctrl->gin_ep[w] + 1ull;
              const bool done_w =
                  (gin_r0.readSignal(sig_ret(w, W), 64, cuda::memory_order_acquire) >= target_sig);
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
            fence_acq_rel_gpu();
            __syncwarp();
            if (lane == 0) st_rel_gpu_i32(&a.ctrl->ret_peer_ready[ready_w], epoch);
            ret_pending &= ~(1u << ready_w);
          }
        }
        if (lane == 0 && pex_ret_sig_fn() && !signaled_disp_done) {
          signaled_disp_done = true;
          if (atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[2], 1) == n_gin_peers_fn()) {
            st_rel_gpu_i32(&a.ctrl->p1d_sub_ready[0], epoch);
          }
        }
        if (ok_i && lane == 0 && a.record_ts) a.ctrl->ts[6] = gtime();
      }
      __syncthreads();
    }
  }
  if (p2p_stream_ret_fn() && bid >= n_gin_comm && bid < n_comm_ctas) {
    const int p_idx = bid - n_gin_comm;
    int d = -1;
    {
      int cnt_l = 0;
      for (int step = 1; step < W; ++step) {
        const int cand = (a.rank + step) % W;
        if (((gin_mask >> cand) & 1u) == 0u) {
          if (cnt_l == p_idx) {
            d = cand;
            break;
          }
          ++cnt_l;
        }
      }
    }
    if (tid == 0) {
      s_ok = (d >= 0 && wait_ge_i32(&a.ctrl->gmap_ready, epoch, false)) ? 1 : 0;
      if (s_ok && a.ctrl->gmap_err == epoch) s_ok = 0;
      if (s_ok && a.p2p_gate == 6 && pex_disp_gate_fn()) {
        s_ok = wait_ge_i32(&a.ctrl->p1d_ready, epoch, false) ? 1 : 0;
      }
      s_rem_ok = 1;
    }
    __syncthreads();
    if (s_ok) {
      const int expect_ret = a.gmap->expect_ret[d];
      if (expect_ret > 0) {
        const int n4_row = R_RET_fn() >> 4;
        const bool db_ret = (2 * size_t(R_RET_fn()) <= size_t(G::kWorkBytes));
        const int ret_warps = max(
            1, min(kTmaTotalWarps, int(size_t(G::kWorkBytes) /
                                       (db_ret ? (2 * size_t(R_RET_fn())) : size_t(R_RET_fn())))));
        const size_t w_base_off =
            size_t(warp) * (db_ret ? (2 * size_t(R_RET_fn())) : size_t(R_RET_fn()));
        const uint64_t* const ring = a.g_ret_ring + size_t(d) * TCAP;
        if (warp < ret_warps) {
          int b_slot = 0;
          int b_fl = 0;
          int w_ok = 1;
          for (int q = warp; q < expect_ret && w_ok; q += ret_warps) {
            int t_val = 0;
            if (lane == 0) {
              const uint64_t t0_w = gtime();
              while (true) {
                const uint64_t rv = ld_acq_gpu_u64(ring + q);
                if (uint32_t(rv >> 32) == uint32_t(epoch)) {
                  t_val = int(rv & 0xFFFFFFFFull);
                  break;
                }
                if (gtime() - t0_w > kSpinNs) {
                  w_ok = 0;
                  atomicCAS(&a.ctrl->err_code, 0, kErrRetWait);
                  atomicAdd(&a.ctrl->err_count, 1);
                  atomicAnd(&s_rem_ok, 0);
                  break;
                }
                asm volatile("nanosleep.u32 32;");
              }
            }
            t_val = __shfl_sync(0xffffffffu, t_val, 0);
            w_ok = __shfl_sync(0xffffffffu, w_ok, 0);
            if (!w_ok) break;
            if (b_fl == (db_ret ? 2 : 1)) {
              if (lane == 0) {
                if (db_ret)
                  asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                else
                  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              }
              __syncwarp();
            }
            const uint4* const src_row = reinterpret_cast<const uint4*>(
                a.ret_stage + (size_t(d) * TCAP + t_val) * R_RET_fn());
            const size_t cur_off = w_base_off + (db_ret ? (size_t(b_slot) * R_RET_fn()) : 0u);
            uint4* const s_row = reinterpret_cast<uint4*>(dyn + cur_off);
            for (int j = lane; j < n4_row; j += 32) s_row[j] = __ldcg(src_row + j);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) {
              if constexpr (kRetFp6 || kHasGin) {
                uint8_t* const dst_row =
                    a.peer_lsa[d] + off_ret_in + (size_t(a.rank) * TCAP + t_val) * R_RET_fn();
                bulk_s2g_1d(dst_row, sbase + uint32_t(cur_off), uint32_t(R_RET_fn()));
              } else {
                uint8_t* const dst_q =
                    a.peer_lsa[d] + off_ret_in + (size_t(a.rank) * TCAP + t_val) * H;
                uint8_t* const dst_sc = a.peer_lsa[d] + off_ret_in + size_t(W) * TCAP * H +
                                        (size_t(a.rank) * TCAP + t_val) * SC_BYTES_fn();
                bulk_s2g_1d(dst_q, sbase + uint32_t(cur_off), uint32_t(H));
                bulk_s2g_1d(dst_sc, sbase + uint32_t(cur_off + H), uint32_t(SC_BYTES_fn()));
              }
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            }
            b_fl = db_ret ? min(b_fl + 1, 2) : 1;
            if (db_ret) b_slot ^= 1;
          }
          if (b_fl > 0) {
            if (lane == 0) {
              asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
              asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            __syncwarp();
          }
        }
      }
    }
    __syncthreads();
    if (tid == 0 && s_ok) {
      if (s_rem_ok) {
        fence_acq_rel_sys();
        int* pf = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.lsa_ret_flag);
        st_rel_sys_i32(pf + a.rank, epoch);
      }
      if (atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[2], 1) == n_lsa_peers_fn()) {
        if (s_rem_ok && !kHasGin && a.record_ts) a.ctrl->ts[6] = gtime();
        st_rel_gpu_i32(lsa_ret_flag + a.rank, epoch);
      }
    }
    __syncthreads();
  }
  if (bid >= n_comm_ctas) {
    // Progressive Pack CTAs (immediately rejoin Phase 4 when done!)
    const int p_per_gin = ((ncta <= 128) ? (T >= 2048) : (T >= 1024)) ? 2 : 1;
    const int p_per_lsa_cap = (T <= 256) ? 1 : (p2p_7peer_fn() ? 2 : 4);
    const int p_per_lsa =
        use_bulk_pack_fn()
            ? min(p_per_lsa_cap,
                  max(1, (ncta - W - n_comm_ctas - 1 - p_per_gin * n_gin_peers_fn()) /
                             max(1, n_lsa_peers_fn())))
            : ((T >= 1024) ? 2 : 1);
    const int n_pack_ctas =
        (W > 1) ? (p_per_lsa * n_lsa_peers_fn() + p_per_gin * n_gin_peers_fn()) : 0;
    {
      const int pack_idx = bid - (n_comm_ctas + 1);
      if (pack_idx >= 0 && pack_idx < n_pack_ctas) {
        int d = 0, sub_p = 0, p_per_d = 1;
        int rem_p = pack_idx;
        for (int step = 0; step < W - 1; ++step) {
          const int cand_peer = (a.rank + 1 + step) % W;
          const int cnt = (((gin_mask >> cand_peer) & 1u) != 0u) ? p_per_gin : p_per_lsa;
          if (rem_p < cnt) {
            d = cand_peer;
            sub_p = rem_p;
            p_per_d = cnt;
            break;
          }
          rem_p -= cnt;
        }
        const bool d_is_gin = (((gin_mask >> d) & 1u) != 0u);
        if (tid == 0) s_ok = wait_ge_i32(&a.ctrl->route_ready[d], epoch, false) ? 1 : 0;
        __syncthreads();
        if (use_bulk_pack_fn() && !d_is_gin) {
          const bool d_is_cross = (W == 8) && ((d / 4) != (a.rank / 4));
          const bool d_is_intra = !d_is_cross;
          const bool do_7p = p2p_7peer_fn();
          if (s_ok && do_7p) {
            if (tid == 0) {
              const int cap_p = (W >= 8) ? kMaxRankP2pPeers8G : 4;
              s_ok = p2p_peer_gate_acquire(a.ctrl, d, sub_p, epoch, cap_p, p2p_wave_fn(),
                                           s_scal[55], d_is_cross)
                         ? 1
                         : 0;
            }
            __syncthreads();
          }
          const int u_tot = s_ok ? a.ctrl->g_peer_u_tot[d] : 0;
          if (s_ok) {
            const int u_start = (sub_p * u_tot) / p_per_d;
            const int u_end = ((sub_p + 1) * u_tot) / p_per_d;
            if (u_start < u_end) {
              const int n4_act = int(act_stride >> 4);
              const int n2_sf = H >> 8;
              const bool db_pack = (2 * size_t(RX_fn()) <= size_t(G::kWorkBytes));
              const int pack_warps = max(
                  1, min(kTmaTotalWarps, int(size_t(G::kWorkBytes) /
                                             (db_pack ? (2 * size_t(RX_fn())) : size_t(RX_fn())))));
              const size_t w_base_off =
                  size_t(warp) * (db_pack ? (2 * size_t(RX_fn())) : size_t(RX_fn()));
              const uint32_t tx_bytes = uint32_t((act_stride + size_t(H >> 5) + 15) & ~size_t(15));
              int b_slot = 0, b_fl = 0;
              if (warp < pack_warps) {
                for (int u = u_start + warp; u < u_end; u += pack_warps) {
                  const int t = int(a.u_tok_map[size_t(d) * TCAP + u]);
                  const uint4* const src_act =
                      reinterpret_cast<const uint4*>(a.x_act + size_t(t) * act_stride);
                  const uint2* const src_sf =
                      reinterpret_cast<const uint2*>(a.x_sf + size_t(t) * (H >> 5));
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
                  const size_t cur_off = w_base_off + (db_pack ? (size_t(b_slot) * RX_fn()) : 0u);
                  uint4* const s_act = reinterpret_cast<uint4*>(dyn + cur_off);
                  for (int j = lane; j < n4_act; j += 32) s_act[j] = __ldg(src_act + j);
                  if (lane < n2_sf)
                    reinterpret_cast<uint2*>(dyn + cur_off + act_stride)[lane] =
                        __ldg(src_sf + lane);
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  __syncwarp();
                  if (lane == 0) {
                    uint8_t* const dst_row =
                        a.peer_lsa[d] + off_disp_in + (size_t(a.rank) * TCAP + u) * RX_fn();
                    bulk_s2g_1d(dst_row, sbase + uint32_t(cur_off), tx_bytes);
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  }
                  b_fl = db_pack ? min(b_fl + 1, 2) : 1;
                  if (db_pack) b_slot ^= 1;
                }
              }
              if (b_fl > 0) {
                if (lane == 0) {
                  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                  asm volatile("fence.proxy.async.global;" ::: "memory");
                }
                __syncwarp();
              }
              fence_acq_rel_sys();
            }
          }
          __syncthreads();
          if (tid == 0) {
            if (atom_add_acq_rel_gpu(&a.ctrl->lsa_ret_done[d], 1) == p_per_d - 1) {
              if (s_ok) {
                fence_acq_rel_sys();
                uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[d] + off_lsa_disp_prog);
                st_rel_sys_u64(pp + a.rank, prog_val64(uint32_t(epoch), uint32_t(u_tot)));
                fence_acq_rel_sys();
                st_rel_gpu_i32(&a.ctrl->disp_pack_prog[d], u_tot);
                if (kHasGin && d == ((a.rank + 1) % W) && a.record_ts) a.ctrl->ts[2] = gtime();
                if (do_7p) p2p_peer_gate_release(a.ctrl, d_is_intra);
              }
              if (atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[0], 1) == n_lsa_peers_fn() - 1) {
                if (!kHasGin && a.record_ts) a.ctrl->ts[2] = gtime();
                st_rel_gpu_i32(&a.ctrl->p1d_ready, epoch);
              }
            }
          }
          __syncthreads();
        } else if (s_ok) {
          const int u_tot = a.ctrl->g_peer_u_tot[d];
          constexpr int kUBlk = 64;
          const int n4_act = int(act_stride >> 4);
          const int n2_sf = H >> 8;
          const bool db_pack = (!d_is_gin) && (2 * size_t(RX_fn()) <= size_t(G::kWorkBytes));
          const int pack_warps =
              d_is_gin ? kTmaTotalWarps
                       : max(1, min(kTmaTotalWarps,
                                    int(size_t(G::kWorkBytes) /
                                        (db_pack ? (2 * size_t(RX_fn())) : size_t(RX_fn())))));
          const size_t w_base_off =
              size_t(warp) * (db_pack ? (2 * size_t(RX_fn())) : size_t(RX_fn()));
          const uint32_t tx_bytes = uint32_t((act_stride + size_t(H >> 5) + 15) & ~size_t(15));
          if (!d_is_gin && u_tot == 0 && sub_p == 0 && tid == 0) {
            uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[d] + off_lsa_disp_prog);
            st_rel_sys_u64(pp + a.rank, prog_val64(uint32_t(epoch), 0u));
          }
          for (int blk = sub_p; blk * kUBlk < u_tot; blk += p_per_d) {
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
                  uint8_t* const dst_row = disp_out + (size_t(d) * TCAP + u) * RX_fn();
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
                  const size_t cur_off = w_base_off + (db_pack ? (size_t(b_slot) * RX_fn()) : 0u);
                  uint4* const s_act = reinterpret_cast<uint4*>(dyn + cur_off);
                  for (int j = lane; j < n4_act; j += 32) s_act[j] = __ldg(src_act + j);
                  if (lane < n2_sf)
                    reinterpret_cast<uint2*>(dyn + cur_off + act_stride)[lane] =
                        __ldg(src_sf + lane);
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  __syncwarp();
                  if (lane == 0) {
                    uint8_t* const dst_row =
                        a.peer_lsa[d] + off_disp_in + (size_t(a.rank) * TCAP + u) * RX_fn();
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
            if (!d_is_gin)
              fence_acq_rel_sys();
            else
              fence_acq_rel_gpu();
            __syncthreads();
            if (tid == 0) {
              bool p_ok = true;
              if (p_per_d > 1 && blk > 0) p_ok = wait_ge_i32(&a.ctrl->disp_pack_prog[d], u0, false);
              if (p_ok) {
                if (!d_is_gin) {
                  uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[d] + off_lsa_disp_prog);
                  st_rel_sys_u64(pp + a.rank, prog_val64(uint32_t(epoch), uint32_t(u1)));
                  if (p_per_d > 1) fence_acq_rel_sys();
                }
                st_rel_gpu_i32(&a.ctrl->disp_pack_prog[d], u1);
                if (u1 >= u_tot && d == ((a.rank + 1) % W) && a.record_ts) a.ctrl->ts[2] = gtime();
              }
            }
            __syncthreads();
          }
        }
      }
    }

    // Map Builder (bid == n_comm_ctas): chunks of kR=128 rows + ch_prefix for Dedicated Scatter!
    GinMap* const gmap = a.gmap;
    if (bid == n_comm_ctas) {
      if (tid == 0) {
        bool ok = true;
        if constexpr (kHasGin) {
          ok = wait_ge_i32(&a.ctrl->disp_ready[0], epoch, false);
          if (ok && a.ctrl->gmap_err == epoch) ok = false;
        } else {
          ok = wait_ge_i32(&a.ctrl->local_meta_flag, epoch, false);
          for (int w = 0; ok && w < W; ++w) {
            if (w != a.rank) ok = wait_ge_i32(lsa_meta_flag + w, epoch, true);
          }
          if (ok && a.record_ts) a.ctrl->ts[3] = gtime();
        }
        s_ok = ok ? 1 : 0;
      }
      __syncthreads();
      if (s_ok && warp == 0) {
        bool bad_w = false;
        if (lane < W) {
          const int* mi = meta_in + gin_mhalf_fn() + size_t(lane) * MS;
          bad_w =
              (__ldcg(mi + EL + 3) != my_proto_fn()) || (lane != a.rank && __ldcg(mi + EL) > TCAP);
        }
        if (__ballot_sync(0xffffffffu, bad_w) != 0u && lane == 0) {
          s_ok = 0;
          atomicCAS(&a.ctrl->err_code, 0, kErrProto);
          atomicAdd(&a.ctrl->err_count, 1);
        }
      }
      __syncthreads();
      if (tid == 0 && !s_ok) {
        a.ctrl->gmap_err = epoch;
        fence_acq_rel_gpu();
        st_rel_gpu_i32(&a.ctrl->gmap_ready, epoch);
      }
      __syncthreads();
      if (s_ok) {
        int* const s_ne = reinterpret_cast<int*>(dyn);
        int* const s_cnt = s_ne + kMaxEl;
        unsigned char* const s_w_ord = reinterpret_cast<unsigned char*>(s_cnt + kMaxWorld * kMaxEl);
        unsigned char* const s_ord = s_w_ord + 16;
        int* const s_gin_r0 = reinterpret_cast<int*>(dyn + 5120);
        int* const s_gin_r1 = s_gin_r0 + kMaxEl;
        int* const s_grp_prefix = s_gin_r1 + kMaxEl;
        unsigned char* const s_cpi = reinterpret_cast<unsigned char*>(s_grp_prefix + kMaxEl + 1);
        if (warp < W) {
          const int w = warp;
          const int* const mi = meta_in + gin_mhalf_fn() + size_t(w) * MS;
          if (lane == 0) {
            gmap->expect_ret[w] = __ldcg(mi + EL);
            gmap->expect_r[w] = __ldcg(mi + EL + 1);
          }
          int rb = 0;
          for (int base = 0; base < EL; base += 32) {
            const int el = base + lane;
            const int c = (el < EL) ? __ldcg(mi + el) : 0;
            int ic = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int v = __shfl_up_sync(0xffffffffu, ic, o);
              if (lane >= o) ic += v;
            }
            if (el < EL) {
              gmap->cnt[w][el] = c;
              gmap->el_r_base[w][el] = rb + ic - c;
              s_cnt[w * kMaxEl + el] = c;
            }
            rb += __shfl_sync(0xffffffffu, ic, 31);
          }
        }
        __syncthreads();
        for (int el = tid; el < EL; el += kTmaThreads) {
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
            s_scal[32] = is_skewed ? 1 : 0;
            s_scal[33] = act_el;
            const int raw_wm = tune_word_mode(a);
            const int raw_qm_w = tune_queue_mode(a);
            const bool qm_needs_w1 =
                (raw_qm_w == 6 || raw_qm_w == 7 || raw_qm_w == 8 || raw_qm_w == 11);
            const int wmode =
                (raw_wm == 5)
                    ? 0
                    : ((raw_wm != 0) ? raw_wm
                                     : ((kHasGin && (gin_mask != 0u) &&
                                         ((is_skewed && (T >= 512 || EL > 16)) || qm_needs_w1))
                                            ? 1
                                            : 0));
            s_scal[34] = wmode;
            int k = 0;
            if (wmode == 1) {
              s_w_ord[k++] = static_cast<unsigned char>(a.rank);
              for (int step = 1; step < W; ++step) {
                const int w = (a.rank + step) % W;
                if (((gin_mask >> w) & 1u) == 0u) s_w_ord[k++] = static_cast<unsigned char>(w);
              }
              for (int step = 1; step < W; ++step) {
                const int w = (a.rank + step) % W;
                if (((gin_mask >> w) & 1u) != 0u) s_w_ord[k++] = static_cast<unsigned char>(w);
              }
            } else if (wmode == 2) {
              for (int step = 1; step < W; ++step) {
                const int w = (a.rank + step) % W;
                if (((gin_mask >> w) & 1u) == 0u) s_w_ord[k++] = static_cast<unsigned char>(w);
              }
              for (int step = 1; step < W; ++step) {
                const int w = (a.rank + step) % W;
                if (((gin_mask >> w) & 1u) != 0u) s_w_ord[k++] = static_cast<unsigned char>(w);
              }
              s_w_ord[k++] = static_cast<unsigned char>(a.rank);
            } else if (wmode == 3) {
              s_w_ord[k++] = static_cast<unsigned char>(a.rank);
              for (int step = 1; step < W; ++step) {
                const int w = (a.rank + step) % W;
                if (((gin_mask >> w) & 1u) != 0u) s_w_ord[k++] = static_cast<unsigned char>(w);
              }
              for (int step = 1; step < W; ++step) {
                const int w = (a.rank + step) % W;
                if (((gin_mask >> w) & 1u) == 0u) s_w_ord[k++] = static_cast<unsigned char>(w);
              }
            } else {
              for (int step = 1; step < W; ++step) {
                const int w = (a.rank + step) % W;
                if (((gin_mask >> w) & 1u) != 0u) s_w_ord[k++] = static_cast<unsigned char>(w);
              }
              for (int step = 1; step < W; ++step) {
                const int w = (a.rank + step) % W;
                if (((gin_mask >> w) & 1u) == 0u) s_w_ord[k++] = static_cast<unsigned char>(w);
              }
              s_w_ord[k++] = static_cast<unsigned char>(a.rank);
            }
            for (int j = 0; j < W; ++j) gmap->w_ord[j] = s_w_ord[j];
          }
        }
        __syncthreads();
        const bool is_skewed_b = (s_scal[32] != 0);
        const int omode = tune_ord_mode(a);
        const bool force_id_ord = (omode != 2);
        for (int e = tid; e < EL; e += kTmaThreads) {
          int sum = 0;
          int gr0 = -1, gr1 = -1;
          for (int k = 0; k < W; ++k) {
            const int wk = int(s_w_ord[k]);
            const int ck = s_cnt[wk * kMaxEl + e];
            gmap->w_off[e][k] = sum;
            if (((gin_mask >> wk) & 1u) != 0u && ck > 0) {
              if (gr0 < 0) gr0 = sum;
              gr1 = sum + ck;
            }
            sum += ck;
          }
          gmap->w_off[e][W] = sum;
          s_gin_r0[e] = gr0;
          s_gin_r1[e] = gr1;
          const int ne_e = s_ne[e];
          if (ne_e > 0) {
            int rnk = 0;
            if (!force_id_ord && is_skewed_b) {
              for (int j = 0; j < EL; ++j) {
                const int nj = s_ne[j];
                if (nj > ne_e || (nj == ne_e && j < e)) ++rnk;
              }
            } else {
              for (int j = 0; j < e; ++j) {
                if (s_ne[j] > 0) ++rnk;
              }
            }
            s_ord[rnk] = static_cast<unsigned char>(e);
            gmap->ord[rnk] = static_cast<unsigned char>(e);
          } else {
            gmap->nch[e] = 0;
            gmap->ng_nch[e] = -1;
            gmap->ng_rows[e] = 0;
            gmap->cs[e] = G::kR;
            gmap->cpi_p[e] = 1;
            s_cpi[e] = 1;
          }
        }
        __syncthreads();
        if (warp == 0) {
          const bool is_skewed = is_skewed_b;
          const int act_el = s_scal[33];
          const int n_comp = max(1, ncta - n_comm_ctas);
          const int nblk1_m = (2 * I) / G::kM;
          int gsum = 0, rsum = 0, csum = 0, max_ng = 0;
          for (int base = 0; base < act_el; base += 32) {
            const int pos = base + lane;
            int ng = 0, nr = 0, nc = 0;
            if (pos < act_el) {
              const int el = int(s_ord[pos]);
              const int ne = s_ne[el];
              {
                const int nch_orig = (ne + G::kR - 1) / G::kR;
                int nch = nch_orig;
                int ng_nch_val = -1;
                int ng_rows_val = 0;
                int nr_val = (ne + 7) & ~7;
                if (kHasGin && (gin_mask != 0u) && (s_scal[34] == 1)) {
                  const int gr0 = s_gin_r0[el];
                  const int ng_r = (gr0 >= 0) ? gr0 : ne;
                  const int g_r = ne - ng_r;
                  const int ng_c = (ng_r + G::kR - 1) / G::kR;
                  const int g_c = (g_r + G::kR - 1) / G::kR;
                  if (ng_r == 0 || g_r == 0 || (ng_r % G::kR) == 0) {
                    ng_nch_val = ng_c;
                    ng_rows_val = ng_r;
                  } else if ((ng_c + g_c <= nch_orig) ||
                             (is_skewed && ng_r >= 32 && g_r >= 32 && nch_orig >= 3)) {
                    nch = ng_c + g_c;
                    ng_nch_val = ng_c;
                    ng_rows_val = ng_r;
                    const int ng_pad = (ng_r + 7) & ~7;
                    nr_val = (ng_pad + g_r + 7) & ~7;
                  }
                }
                const int cmode = tune_cpi_mode(a);
                const int cpi_p =
                    (cmode == 1)
                        ? 1
                        : ((cmode == 2)
                               ? ((nch >= 32) ? 2 : 1)
                               : ((cmode == 3)
                                      ? ((nch >= 64) ? 4 : ((nch >= 32) ? 2 : 1))
                                      : ((cmode == 4)
                                             ? ((nch <= 16) ? 1 : ((nch + 15) / 16))
                                             : ((kHasGin && is_skewed)
                                                    ? ((ncta > 128) ? 1 : ((nch >= 32) ? 2 : 1))
                                                    : ((nch <= (is_skewed ? 32 : 16))
                                                           ? 1
                                                           : ((nch + (is_skewed ? 31 : 15)) /
                                                              (is_skewed ? 32 : 16)))))));
                if (ng_nch_val >= 0) {
                  const int ng_g = (ng_nch_val + cpi_p - 1) / cpi_p;
                  const int g_g = ((nch - ng_nch_val) + cpi_p - 1) / cpi_p;
                  ng = ng_g + g_g;
                } else {
                  ng = (nch + cpi_p - 1) / cpi_p;
                }
                nr = nr_val;
                nc = nch;
                gmap->nch[el] = short(nch);
                gmap->ng_nch[el] = short(ng_nch_val);
                gmap->ng_rows[el] = ng_rows_val;
                gmap->cs[el] = static_cast<unsigned char>(G::kR);
                gmap->cpi_p[el] = static_cast<unsigned char>(cpi_p);
                s_cpi[el] = static_cast<unsigned char>(cpi_p);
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
              s_grp_prefix[pos + 1] = gsum + ig;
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
          const int raw_qm = tune_queue_mode(a);
          const unsigned all_rem_m = ((1u << W) - 1u) & ~(1u << a.rank);
          const bool is_all_gin_q = (gin_mask == all_rem_m);
          const int nl_q = __popc(all_rem_m & ~gin_mask);
          const int qmode =
              (raw_qm == 5)
                  ? 0
                  : ((raw_qm != 0)
                         ? raw_qm
                         : ((kHasGin && (gin_mask != 0u))
                                ? (is_skewed
                                       ? ((is_all_gin_q && T >= 1024)
                                              ? 8
                                              : ((nl_q >= 2)
                                                     ? 0
                                                     : (((kIsFp8 && T >= 512) || T >= 1024)
                                                            ? 9
                                                            : ((T >= 512 || EL > 16) ? 2 : 0))))
                                       : ((T >= 512 && nl_q <= 1) ? 10 : 0))
                                : 0));
          const int lmode = tune_lag_mode(a);
          const bool build_sched =
              kHasGin && (gin_mask != 0u) &&
              ((qmode >= 2 && qmode <= 4) || (qmode >= 6 && qmode <= 9) || qmode == 11) &&
              (gsum > 0) && (gsum <= GinMap::kMaxSchedGrp);
          if (lane == 0) {
            gmap->grp_prefix[0] = 0;
            s_grp_prefix[0] = 0;
            gmap->row_prefix[0] = 0;
            gmap->ch_prefix[0] = 0;
            gmap->act_el = act_el;
            gmap->uniform_1g = (!is_skewed && max_ng == 1 && act_el > 0) ? 1 : 0;
            gmap->is_skewed = is_skewed ? 1 : 0;
            gmap->use_grp_sched = build_sched ? 1 : 0;
          }
          __syncwarp();
          if (build_sched) {
            const bool contig_gin = (s_scal[34] == 1);
            int out_i = 0;
            if (qmode == 11) {
              const int cut_e = max(1, act_el >> 2);
              auto emit_range = [&](int p0, int p1, bool want_g) {
                for (int p = p0; p < p1; ++p) {
                  const int el_p = int(s_ord[p]);
                  const int g0 = s_grp_prefix[p];
                  const int g1 = s_grp_prefix[p + 1];
                  if (g0 >= g1) continue;
                  const int cpi_e = int(s_cpi[el_p]);
                  const int ng_nch_e = int(gmap->ng_nch[el_p]);
                  const int ng_g_e = (ng_nch_e >= 0) ? ((ng_nch_e + cpi_e - 1) / cpi_e) : -1;
                  if (ng_g_e >= 0) {
                    const int split_g = min(g1, g0 + ng_g_e);
                    const int gs = want_g ? split_g : g0;
                    const int ge = want_g ? g1 : split_g;
                    const int n_emit = ge - gs;
                    for (int j = lane; j < n_emit; j += 32) {
                      gmap->grp_sched[out_i + j] = uint16_t(gs + j);
                    }
                    out_i += n_emit;
                  } else {
                    const int ne_e = s_ne[el_p];
                    const int gr0 = s_gin_r0[el_p];
                    const int gr1 = s_gin_r1[el_p];
                    for (int base = g0; base < g1; base += 32) {
                      const int g = base + lane;
                      bool match = false;
                      if (g < g1) {
                        const int gi = g - g0;
                        const int r0 = gi * cpi_e * G::kR;
                        const int r1 = min(ne_e, (gi + 1) * cpi_e * G::kR);
                        const bool has_g = contig_gin
                                               ? ((gr0 >= 0) && (r0 < gr1) && (r1 > gr0))
                                               : chunk_has_gin_row(gmap, gin_mask, el_p, r0, r1, W);
                        match = (has_g == want_g);
                      }
                      const unsigned bm = __ballot_sync(0xffffffffu, match);
                      if (match) {
                        gmap->grp_sched[out_i + __popc(bm & ((1u << lane) - 1u))] = uint16_t(g);
                      }
                      out_i += __popc(bm);
                    }
                  }
                }
              };
              emit_range(0, min(cut_e, act_el), false);
              emit_range(0, act_el, true);
              emit_range(min(cut_e, act_el), act_el, false);
            } else {
              const int win_e = (qmode == 3 || qmode == 8)
                                    ? max(1, act_el)
                                    : ((qmode == 4) ? 2 : ((qmode == 9) ? 8 : 4));
              for (int w0 = 0; w0 < act_el; w0 += win_e) {
                const int w1 = min(act_el, w0 + win_e);
                const bool gin_first = (qmode == 6 || qmode == 8) || (qmode == 7 && w0 >= win_e);
                for (int pass = 0; pass < 2; ++pass) {
                  const bool want_g = gin_first ? (pass == 0) : (pass == 1);
                  for (int p = w0; p < w1; ++p) {
                    const int el_p = int(s_ord[p]);
                    const int g0 = s_grp_prefix[p];
                    const int g1 = s_grp_prefix[p + 1];
                    if (g0 >= g1) continue;
                    const int cpi_e = int(s_cpi[el_p]);
                    const int ng_nch_e = int(gmap->ng_nch[el_p]);
                    const int ng_g_e = (ng_nch_e >= 0) ? ((ng_nch_e + cpi_e - 1) / cpi_e) : -1;
                    if (ng_g_e >= 0) {
                      const int split_g = min(g1, g0 + ng_g_e);
                      const int gs = want_g ? split_g : g0;
                      const int ge = want_g ? g1 : split_g;
                      const int n_emit = ge - gs;
                      for (int j = lane; j < n_emit; j += 32) {
                        gmap->grp_sched[out_i + j] = uint16_t(gs + j);
                      }
                      out_i += n_emit;
                    } else {
                      const int ne_e = s_ne[el_p];
                      const int gr0 = s_gin_r0[el_p];
                      const int gr1 = s_gin_r1[el_p];
                      for (int base = g0; base < g1; base += 32) {
                        const int g = base + lane;
                        bool match = false;
                        if (g < g1) {
                          const int gi = g - g0;
                          const int r0 = gi * cpi_e * G::kR;
                          const int r1 = min(ne_e, (gi + 1) * cpi_e * G::kR);
                          const bool has_g =
                              contig_gin ? ((gr0 >= 0) && (r0 < gr1) && (r1 > gr0))
                                         : chunk_has_gin_row(gmap, gin_mask, el_p, r0, r1, W);
                          match = (has_g == want_g);
                        }
                        const unsigned bm = __ballot_sync(0xffffffffu, match);
                        if (match) {
                          gmap->grp_sched[out_i + __popc(bm & ((1u << lane) - 1u))] = uint16_t(g);
                        }
                        out_i += __popc(bm);
                      }
                    }
                  }
                }
              }
            }
          }
          __syncwarp();
          if (lane == 0) {
            int eff_lag;
            if (a.lag > 0) {
              eff_lag = a.lag;
            } else if (build_sched || (kHasGin && is_skewed && qmode < 11)) {
              const int wave_g = max(1, (n_comp + nblk1_m - 1) / nblk1_m);
              if (lmode == 2) {
                eff_lag = max(4, min(24, wave_g));
              } else if (lmode == 3) {
                eff_lag = (T <= 512) ? max(1, min(3, (wave_g + 1) >> 1)) : max(2, min(6, wave_g));
              } else {
                eff_lag = (T <= 512) ? max(2, min(12, wave_g)) : max(4, min(16, wave_g));
              }
            } else {
              const int avg_fc1_per_e = max(1, (gsum * nblk1_m) / max(1, act_el));
              const int wave_e = (n_comp + avg_fc1_per_e - 1) / avg_fc1_per_e;
              if (lmode == 2) {
                eff_lag = (act_el > 0) ? max(2, min(act_el, max(6, wave_e + 2))) : 1;
              } else if (lmode == 4) {
                eff_lag = (act_el > 0) ? max(1, min(act_el, wave_e)) : 1;
              } else {
                eff_lag =
                    (act_el > 0)
                        ? ((W >= 8 && T <= 1024 && !is_skewed)
                               ? min(act_el, 2)
                               : max(1, min(act_el, max((ncta > 128 && kIsFp8 && T >= 2048) ? 4 : 2,
                                                        wave_e))))
                        : 1;
              }
            }
            gmap->eff_lag = eff_lag;
            gmap->ret_batch_eff =
                (a.ret_batch > 0)
                    ? a.ret_batch
                    : ((ncta <= 128)
                           ? 16
                           : (is_skewed ? ((kHasGin && T >= 2048)
                                               ? 16
                                               : ((c_gin >= 2 || kIsFp8 || gsum < 120) ? 24 : 48))
                                        : ((kIsFp8 && T < 2048) ? 24 : 16)));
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
    if (s_ok && p2p_disp_gate_fn()) {
      if (tid == 0 && !wait_ge_i32(&a.ctrl->p1d_ready, epoch, false)) s_ok = 0;
      __syncthreads();
    }

    // =============================================================================================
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
          (size_t((act_el_q > 0) ? gmap->row_prefix[act_el_q] : 0) + 67u) & ~size_t(3);

      if (tid == 0) {
        const int tg = (act_el_q > 0) ? gmap->grp_prefix[act_el_q] : 0;
        s_total_g = tg;
        s_total_ch = (act_el_q > 0) ? gmap->ch_prefix[act_el_q] : 0;
        s_lag = max(1, gmap->eff_lag);
        s_total_items = tg * (nblk1 + nblk2);
        s_local_fc2 = 0;
        if constexpr (kIsFp8 && kUsePace) {
          s_scal[63] = (gmap->is_skewed != 0) ? static_cast<int>(a.fp8_pace_sched_skew)
                                              : static_cast<int>(a.fp8_pace_sched);
        }
      }
      __syncthreads();

      const int total_ch = s_total_ch;
      const int raw_sm = tune_scat_mode(a);
      const int smode =
          (raw_sm == 3)
              ? 0
              : ((raw_sm != 0) ? raw_sm
                               : ((kHasGin && (gin_mask != 0u) && (gmap->is_skewed != 0)) ? 6 : 0));
      const int n_scat_want = min(
          total_ch,
          (smode == 7 || smode == 9)
              ? 4
              : ((smode == 8 || smode == 10)
                     ? 6
                     : ((smode == 11)
                            ? 8
                            : ((smode == 4 || smode == 5)
                                   ? ((ncta <= 128) ? ((T >= 1024) ? 8 : 6) : 16)
                                   : ((smode == 6)
                                          ? ((ncta <= 128) ? 8 : 16)
                                          : ((smode == 1 || smode == 2)
                                                 ? ((ncta <= 128) ? 8 : 16)
                                                 : (kHasGin ? ((ncta <= 128 &&
                                                                (n_lsa_peers_fn() > 0 || T <= 512))
                                                                   ? 6
                                                                   : 4)
                                                            : (p2p_disp_gate_fn() ? 16 : 8))))))));
      const bool scat_use_cs = (smode == 7 || smode == 8 || smode == 11);
      const int scat_start = n_comm_ctas + 1 + n_pack_ctas;
      const int scat_end = min(ncta - W, scat_start + max(0, n_scat_want - 1));
      const bool is_scat_cta = (bid == n_comm_ctas) || (bid >= scat_start && bid < scat_end);
      const int scat_rank = (bid == n_comm_ctas) ? 0 : (1 + (bid - scat_start));
      const bool two_pass_scat = (smode == 1 || smode == 5) && kHasGin && (gin_mask != 0u);
      const int pass2_cap = (smode == 5)
                                ? ((ncta <= 128) ? ((T >= 1024) ? 8 : 6) : ((T >= 1024) ? 12 : 8))
                                : ((ncta <= 128) ? ((T >= 1024) ? 4 : 2) : ((T >= 1024) ? 8 : 4));
      const int max_pass = (two_pass_scat && scat_rank < pass2_cap) ? 2 : 1;

      if (is_scat_cta && total_ch > 0) {
        uint32_t* const s_wu = reinterpret_cast<uint32_t*>(dyn);  // 128 * 4 = 512 B
        for (int sc_pass = 0; sc_pass < max_pass && s_ok; ++sc_pass) {
          while (true) {
            if (tid == 0) {
              s_sc_id = atomicAdd((sc_pass == 0) ? &a.ctrl->scat_q : &a.ctrl->scat_q1, 1);
            }
            __syncthreads();
            const int sc_id = s_sc_id;
            if (sc_id >= total_ch) break;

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
            const int ne = gmap->ne[el];
            const int ng_nch_e = int(gmap->ng_nch[el]);
            int r0, nrow, phys_delta;
            bool has_g;
            if (ng_nch_e >= 0) {
              const int ng_r = gmap->ng_rows[el];
              if (ch < ng_nch_e) {
                r0 = ch * G::kR;
                nrow = min(G::kR, ng_r - r0);
                phys_delta = 0;
                has_g = false;
              } else {
                const int gch = ch - ng_nch_e;
                r0 = ng_r + gch * G::kR;
                nrow = min(G::kR, ne - r0);
                phys_delta = ((ng_r + 7) & ~7) - ng_r;
                has_g = true;
              }
            } else {
              r0 = ch * G::kR;
              nrow = min(G::kR, ne - r0);
              phys_delta = 0;
              has_g =
                  two_pass_scat ? chunk_has_gin_row(gmap, gin_mask, el, r0, r0 + nrow, W) : false;
            }
            if (two_pass_scat) {
              if ((sc_pass == 0 && has_g) || (sc_pass == 1 && !has_g)) {
                __syncthreads();
                continue;
              }
            }
            const size_t rbase = size_t(gmap->row_prefix[lo] + phys_delta);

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
            uint64_t _tsc0 = 0ull;
            if (tid == 0 && __builtin_expect(a.record_ts != 0, 0)) _tsc0 = gtime();
            if (tid == 0) {
              for (int w = 0; w < W; ++w) {
                if (w == a.rank) continue;
                const int need_u = s_need_u[w];
                if (need_u <= 0) continue;
                const bool w_gin = (((gin_mask >> w) & 1u) != 0u);
                const uint64_t* const p_prog =
                    w_gin ? &a.ctrl->disp_u_ready[w] : (lsa_disp_prog + w);
                if (!wait_prog_u64_scope(p_prog, uint32_t(epoch), uint32_t(need_u), !w_gin)) {
                  s_ok = 0;
                  atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                  atomicAdd(&a.ctrl->err_count, 1);
                  break;
                }
              }
              if (__builtin_expect(a.record_ts != 0, 0)) {
                const uint64_t _now = gtime();
                tma256_prof_add(a.ctrl->prof, 16, _now - _tsc0);
                _tsc0 = _now;
              }
            }
            __syncthreads();
            if (!s_ok) break;
            const bool use_smem_sf = (nst_h <= 160);
            uint32_t* const s_sf = reinterpret_cast<uint32_t*>(dyn + 512);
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
                const uint8_t* drow = disp_in + (size_t(w) * TCAP + u_idx) * RX_fn();
                xp = drow;
                xsp = drow + act_stride;
              }
              const size_t dst_r = rbase + r0 + row;
              const uint4* const src4 = reinterpret_cast<const uint4*>(xp);
              uint4* const dst4 = reinterpret_cast<uint4*>(a.x_pool + dst_r * act_stride);
              if (scat_use_cs) {
                for (int j = lane; j < n4_act; j += 32) st_cs_u4(dst4 + j, __ldg(src4 + j));
              } else {
                for (int j = lane; j < n4_act; j += 32) dst4[j] = __ldg(src4 + j);
              }
              const uint32_t* const sf_src32 = reinterpret_cast<const uint32_t*>(xsp);
              if (use_smem_sf) {
                for (int j = lane; j < nst_h; j += 32) s_sf[j * 65 + row] = __ldg(sf_src32 + j);
              } else {
                for (int j = lane; j < nst_h; j += 32)
                  a.x_sf_pool[size_t(j) * sf_row_stride + dst_r] = __ldg(sf_src32 + j);
              }
            }
            if (use_smem_sf) {
              __syncthreads();
              const size_t dst_r0 = rbase + r0;
              for (int j = warp; j < nst_h; j += kTmaTotalWarps) {
                uint32_t* const dst_sf = a.x_sf_pool + size_t(j) * sf_row_stride + dst_r0;
                const uint32_t* const src_sf = s_sf + j * 65;
                if (lane < nrow) dst_sf[lane] = src_sf[lane];
                if (lane + 32 < nrow) dst_sf[lane + 32] = src_sf[lane + 32];
              }
            }
            asm volatile("fence.proxy.async.global;" ::: "memory");
            fence_acq_rel_gpu();
            __syncthreads();
            if (tid == 0) {
              st_rel_gpu_u64(&a.grp_x_done[sc_id], prog_val64(uint32_t(epoch), 1u));
              if (__builtin_expect(a.record_ts != 0, 0))
                tma256_prof_add(a.ctrl->prof, 17, gtime() - _tsc0);
            }
          }
          __syncthreads();
        }
        if (tid == 0 && __builtin_expect(a.record_ts != 0, 0))
          tma256_prof_max_rel(a.ctrl->prof, 0, a.ctrl->ts[0]);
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
        const int lag = s_lag;
        const int total_g = s_total_g;
        const int total_items = s_total_items;
        const bool use_sched = (gmap->use_grp_sched != 0);
        const int raw_qm_c = tune_queue_mode(a);
        const int qmode =
            (raw_qm_c == 5)
                ? 0
                : ((raw_qm_c != 0) ? raw_qm_c
                                   : ((kHasGin && (gin_mask != 0u) && (gmap->is_skewed == 0) &&
                                       T >= 512 && (s_scal[49] <= 1))
                                          ? 10
                                          : 0));
        const bool skewed_grp = use_sched || (kHasGin && (gmap->is_skewed != 0) && (qmode < 11));
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();

        if (warp == kTmaProdWarp) {
          // ---- WARP 8: TMA PRODUCER ----
          int cur_e = 0, cur_item_off = 0;
          const int lag_e = lag;
          uint32_t pstate = 0u;  // bits [1:0]=ws, bit 2=wph, bit 3=wwrap
          int t_idx = 0;
          bool prod_ok = true;

          while (prod_ok) {
            int item = 0;
            if (lane == 0) item = atomicAdd(&a.ctrl->queue, 1);
            item = __shfl_sync(0xffffffffu, item, 0);
            if (item >= total_items) break;

            int is_l1 = 1, pos = 0, rb = 0, gi = 0, g = 0;
            if (skewed_grp) {
              while (cur_e < total_g + lag_e) {
                const int n1 = (cur_e < total_g) ? nblk1 : 0;
                const int p2 = cur_e - lag_e;
                const int n2 = (p2 >= 0 && p2 < total_g) ? nblk2 : 0;
                const int step_tot = n1 + n2;
                if (item < cur_item_off + step_tot) {
                  const int rem = item - cur_item_off;
                  is_l1 = (rem < n1) ? 1 : 0;
                  const int g_ord = is_l1 ? cur_e : p2;
                  g = use_sched ? int(gmap->grp_sched[g_ord]) : g_ord;
                  rb = is_l1 ? rem : (rem - n1);
                  break;
                }
                cur_item_off += step_tot;
                ++cur_e;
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
            } else if (qmode == 12 || qmode == 13) {
              const int win_e = (qmode == 12) ? min(act_el_q, 3) : 1;
              const int n_vsteps = (qmode == 12) ? (act_el_q + win_e) : (2 * act_el_q);
              auto vstep_span = [&](int v, int& p_out, int& g0_out, int& ng_out) {
                if (v < 0 || v >= n_vsteps) {
                  p_out = 0;
                  g0_out = 0;
                  ng_out = 0;
                  return;
                }
                int p = 0, phase = 2;
                if (qmode == 12) {
                  if (v < win_e) {
                    p = v;
                    phase = 0;
                  } else if (v < 2 * win_e) {
                    p = v - win_e;
                    phase = 1;
                  } else {
                    p = v - win_e;
                    phase = 2;
                  }
                } else {
                  p = v >> 1;
                  phase = v & 1;
                }
                p_out = p;
                const int ng_tot = gmap->grp_prefix[p + 1] - gmap->grp_prefix[p];
                if (ng_tot <= 0 || phase == 2) {
                  g0_out = 0;
                  ng_out = ng_tot;
                  return;
                }
                const int el_p = int(gmap->ord[p]);
                const int ng_nch_p = int(gmap->ng_nch[el_p]);
                const int cpi_e = int(gmap->cpi_p[el_p]);
                const int ng_ng =
                    (ng_nch_p >= 0) ? min(ng_tot, (ng_nch_p + cpi_e - 1) / cpi_e) : ng_tot;
                if (phase == 0) {
                  g0_out = 0;
                  ng_out = ng_ng;
                } else {
                  g0_out = ng_ng;
                  ng_out = ng_tot - ng_ng;
                }
              };
              while (cur_e < n_vsteps + lag_e) {
                int p1 = 0, g0_1 = 0, ng1 = 0;
                int p2 = 0, g0_2 = 0, ng2 = 0;
                vstep_span(cur_e, p1, g0_1, ng1);
                vstep_span(cur_e - lag_e, p2, g0_2, ng2);
                const int n1 = ng1 * nblk1;
                const int n2 = ng2 * nblk2;
                const int step_tot = n1 + n2;
                if (item < cur_item_off + step_tot) {
                  const int rem = item - cur_item_off;
                  if (rem < n1) {
                    is_l1 = 1;
                    pos = p1;
                    rb = rem / ng1;
                    gi = g0_1 + (rem - rb * ng1);
                  } else {
                    is_l1 = 0;
                    pos = p2;
                    const int r2 = rem - n1;
                    rb = r2 / ng2;
                    gi = g0_2 + (r2 - rb * ng2);
                  }
                  break;
                }
                cur_item_off += step_tot;
                ++cur_e;
              }
              g = gmap->grp_prefix[pos] + gi;
            } else {
              while (cur_e < act_el_q + lag_e) {
                const int ng1 = (cur_e < act_el_q)
                                    ? (gmap->grp_prefix[cur_e + 1] - gmap->grp_prefix[cur_e])
                                    : 0;
                const int pe2 = cur_e - lag_e;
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
                    pos = cur_e;
                    if (qmode == 1) {
                      gi = rem / nblk1;
                      rb = rem - gi * nblk1;
                    } else {
                      rb = rem / ng1;
                      gi = rem - rb * ng1;
                    }
                  } else {
                    is_l1 = 0;
                    pos = pe2;
                    const int r2 = rem - n1;
                    if (qmode == 1 || qmode == 10 || qmode == 14) {
                      gi = r2 / nblk2;
                      rb = r2 - gi * nblk2;
                    } else if (qmode == 15) {
                      constexpr int kFc2GBlk = 4;
                      int g0_b = 0;
                      int rem2 = r2;
                      while (g0_b < ng2) {
                        const int bg = min(kFc2GBlk, ng2 - g0_b);
                        const int b_tot = bg * nblk2;
                        if (rem2 < b_tot) {
                          rb = rem2 / bg;
                          gi = g0_b + (rem2 - rb * bg);
                          break;
                        }
                        rem2 -= b_tot;
                        g0_b += bg;
                      }
                    } else {
                      rb = r2 / ng2;
                      gi = r2 - rb * ng2;
                    }
                  }
                  break;
                }
                cur_item_off += step_tot;
                ++cur_e;
              }
              g = gmap->grp_prefix[pos] + gi;
            }
            const int el = int(gmap->ord[pos]);
            const int nch_e = int(gmap->nch[el]);
            const int cpi_p = int(gmap->cpi_p[el]);
            const int ng_nch_e = int(gmap->ng_nch[el]);
            int c0, c1;
            if (ng_nch_e >= 0) {
              const int ng_g = (ng_nch_e + cpi_p - 1) / cpi_p;
              if (gi < ng_g) {
                c0 = gi * cpi_p;
                c1 = min(ng_nch_e, c0 + cpi_p);
              } else {
                c0 = ng_nch_e + (gi - ng_g) * cpi_p;
                c1 = min(nch_e, c0 + cpi_p);
              }
            } else {
              c0 = gi * cpi_p;
              c1 = min(nch_e, c0 + cpi_p);
            }
            const int cstep = 1;
            const int ne = gmap->ne[el];
            const int rbase = gmap->row_prefix[pos];
            const int ch_base = gmap->ch_prefix[pos];
            const int y_row = (is_l1 ? (el * (2 * I)) : (el * H)) + rb * G::kM;
            const int K_dim = is_l1 ? H : I;
            const int nst = K_dim >> 7;
            const CUtensorMap* const wmap = is_l1 ? &a.w1_tmap : &a.w2_tmap;
            const CUtensorMap* const xmap = is_l1 ? &a.x_tmap : &a.inter_tmap;
            const uint32_t* const xs_pool = is_l1 ? a.x_sf_pool : a.inter_s;
            const int N_dim_p = is_l1 ? (2 * I) : H;
            const uint32_t* const ws_p_base = (is_l1 ? (a.w1_sfb + size_t(el) * a.w1s_stride_u32)
                                                     : (a.w2_sfb + size_t(el) * a.w2s_stride_u32)) +
                                              size_t(rb) * 256 + size_t(lane * 4);

            if (!is_l1) {
              int l1_ok = 1;
              if (lane == 0) {
                const uint64_t _tw0 = __builtin_expect(a.record_ts != 0, 0) ? gtime() : 0ull;
                if (!wait_ge_i32(&a.grp_l1_done[g], nblk1, false)) {
                  l1_ok = 0;
                  atomicCAS(&a.ctrl->err_code, 0, kErrL1Wait);
                  atomicAdd(&a.ctrl->err_count, 1);
                }
                if (__builtin_expect(a.record_ts != 0, 0))
                  tma256_prof_add(a.ctrl->prof, 2, gtime() - _tw0);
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
                  const uint64_t _tw0 = __builtin_expect(a.record_ts != 0, 0) ? gtime() : 0ull;
                  if (!wait_prog_u64_scope(&a.grp_x_done[ch_base + ch], uint32_t(epoch), 1u,
                                           false)) {
                    x_ok = 0;
                    atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                    atomicAdd(&a.ctrl->err_count, 1);
                  }
                  if (__builtin_expect(a.record_ts != 0, 0))
                    tma256_prof_add(a.ctrl->prof, 1, gtime() - _tw0);
                }
                if (!__shfl_sync(0xffffffffu, x_ok, 0)) {
                  prod_ok = false;
                  break;
                }
              }
              int r0, nrow, phys_delta;
              if (ng_nch_e >= 0) {
                const int ng_r = gmap->ng_rows[el];
                if (ch < ng_nch_e) {
                  r0 = ch * G::kR;
                  nrow = min(G::kR, ng_r - r0);
                  phys_delta = 0;
                } else {
                  const int gch = ch - ng_nch_e;
                  r0 = ng_r + gch * G::kR;
                  nrow = min(G::kR, ne - r0);
                  phys_delta = ((ng_r + 7) & ~7) - ng_r;
                }
              } else {
                r0 = ch * G::kR;
                nrow = min(G::kR, ne - r0);
                phys_delta = 0;
              }
              const int rbase_eff = rbase + phys_delta;
              const int is_last_ch = (ch + cstep >= c1) ? 1 : 0;

              const int tslot = t_idx & 1;
              const uint32_t tph = uint32_t((t_idx >> 1) & 1);
              if (t_idx >= 2) mbar_wait_sleep(task_free + tslot * 8, tph ^ 1u);
              if (lane == 0) {
                s_task[tslot].el = el;
                s_task[tslot].rb = rb;
                s_task[tslot].ch = ch;
                s_task[tslot].r0 = r0;
                s_task[tslot].nrow = nrow;
                s_task[tslot].rbase = rbase_eff;
                s_task[tslot].is_l1 = is_l1;
                s_task[tslot].my_gid = g;
                s_task[tslot].is_last_ch = is_last_ch;
                mbar_arrive(task_full + tslot * 8);
              }
              ++t_idx;

              const uint64_t tma_hint =
                  (!is_last_ch || (c1 - c0) < nch_e) ? kTmaEvictNormal : kTmaEvictFirst;
              const int x_yrow = rbase_eff + r0;
              const uint32_t* const xs_base = xs_pool + size_t(x_yrow) + size_t(lane * 4);

              for (int st = 0; st < nst; ++st) {
                const uint32_t ws = pstate & 3u;
                const uint32_t wph = (pstate >> 2) & 1u;
                if (pstate & 8u) {
                  const uint64_t _tw0 =
                      (lane == 0 && __builtin_expect(a.record_ts != 0, 0)) ? gtime() : 0ull;
                  mbar_wait_sleep(wempty + ws * 8, wph ^ 1u);
                  if (lane == 0 && __builtin_expect(a.record_ts != 0, 0))
                    tma256_prof_add(a.ctrl->prof, 3, gtime() - _tw0);
                }
                const uint32_t sb = sbase + ws * G::kStageBytes;
                const uint32_t fb = wfull + ws * 8;
                if (lane == 0) {
                  mbar_expect_tx_arrive(fb, G::kWTxBytes + G::kXTxBytes);
                  tma_load_2d(sb, wmap, st * G::kWRowBytes, y_row, fb, tma_hint);
                  tma_load_2d(sb + G::kWBytes, xmap, st * G::kXRowBytes, x_yrow, fb,
                              kTmaEvictNormal);
                }
                if (lane < 16) {
                  const uint32_t sfb_s = sbase + uint32_t(G::kSfbOff + ws * (G::kR * 4));
                  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(
                                   sfb_s + uint32_t(lane * 16)),
                               "l"(xs_base + size_t(st) * sf_row_stride));
                }
                if constexpr (!G::kHwUnpackFp8) {
                  if (__builtin_expect(a.scale_layout == 1, 1)) {
                    const uint32_t sfa_s = sbase + uint32_t(G::kSfaOff + ws * G::kSfaStageBytes);
                    const uint32_t* const ws_st = ws_p_base + size_t(st) * N_dim_p;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(
                                     sfa_s + uint32_t(lane * 16)),
                                 "l"(ws_st));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(
                                     sfa_s + 512u + uint32_t(lane * 16)),
                                 "l"(ws_st + 128));
                  }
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
          // ---- WARPS 0..7: DEDICATED MATH WARPS (8x1 M x N grid, M=256 x R=64) ----
          const int g_l = lane >> 2;   // 0..7
          const int c_l = lane & 3;    // 0..3
          const int mi_l = lane >> 3;  // 0..3
          const int mrow = warp * 32 + g_l;
          const int a_row = warp * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
          const int b_row = (lane & 7) + 8 * (mi_l >> 1);
          const uint32_t w_off0 =
              G::kHwUnpackFp8
                  ? (uint32_t(a_row * 128) + uint32_t(((lane >> 4) << 4) ^ ((a_row & 7) << 4)))
                  : (uint32_t(a_row * 64) +
                     uint32_t(((lane >> 4) << 4) ^ (((a_row >> 1) & 3) << 4)));
          const uint32_t x_off0 =
              kIsFp8 ? (uint32_t(b_row * 128) + uint32_t(((mi_l & 1) << 4) ^ ((b_row & 7) << 4)))
                     : (uint32_t(b_row * 64) +
                        uint32_t(((mi_l & 1) << 4) ^ (((b_row >> 1) & 3) << 4)));
          constexpr uint32_t kWBlkStride = 16u * G::kWRowBytes;
          constexpr uint32_t kXPairStride = 16u * G::kXRowBytes;

          uint32_t pstate = 0u;
          int t_idx = 0;
          bool first_epi = true;
          uint32_t epi_free_ph = 0u;

          while (true) {
            const int tslot = t_idx & 1;
            const uint32_t tph = uint32_t((t_idx >> 1) & 1);
            const uint64_t _tm0 =
                (tid == 0 && __builtin_expect(a.record_ts != 0, 0)) ? gtime() : 0ull;
            mbar_wait_sleep(task_full + tslot * 8, tph);
            if (tid == 0 && __builtin_expect(a.record_ts != 0, 0))
              tma256_prof_add(a.ctrl->prof, 4, gtime() - _tm0);
            const int el = s_task[tslot].el;
            const int rb = s_task[tslot].rb;
            const int nrow = s_task[tslot].nrow;
            const int is_l1 = s_task[tslot].is_l1;
            if (tid == 0) {
              s_scal[16] = s_task[tslot].r0;
              s_scal[17] = s_task[tslot].rbase;
              s_scal[18] = s_task[tslot].my_gid;
              s_scal[19] = s_task[tslot].is_last_ch;
              s_scal[20] = el;
              s_scal[21] = rb;
            }
            if (lane == 0) s_scal[40 + warp] = (nrow << 1) | is_l1;
            __syncwarp();
            if (lane == 0) mbar_arrive(task_free + tslot * 8);
            ++t_idx;
            if (el < 0) break;
            if (tid == 0 && __builtin_expect(a.record_ts != 0, 0)) {
              tma256_prof_add(a.ctrl->prof, 9, 1ull);
              if (t_idx == 1) tma256_prof_add(a.ctrl->prof, 14, 1ull);
              if (nrow <= 32) tma256_prof_add(a.ctrl->prof, 19, 1ull);
            }

            const int K_dim = is_l1 ? H : I;
            const int N_dim = is_l1 ? (2 * I) : H;
            const int nst = K_dim >> 7;
            uint32_t sp_step = 16u;
            uint32_t sp_delta = 2u;
            const uint32_t* sp_cur = nullptr;
            uint32_t sfa0_pf = 0u, sfa1_pf = 0u;
            if constexpr (G::kHwUnpackFp8) {
              const uint32_t* const ws_el = is_l1 ? (a.w1_sfb + size_t(el) * a.w1s_stride_u32)
                                                  : (a.w2_sfb + size_t(el) * a.w2s_stride_u32);
              if (__builtin_expect(a.scale_layout == 1, 1)) {
                const int subtile = ((warp & 3) << 2) | (lane & 1);
                const int nt = subtile ^ ((g_l >> 1) * 4);
                const int tile_n = rb * 2 + (warp >> 2);
                sp_step = uint32_t(N_dim);
                sp_delta = 2u;
                sp_cur = ws_el + size_t(tile_n) * 128 + (g_l * 16 + nt);
              } else {
                const int nb0 = rb * 16 + warp * 2;
                sp_step = 16u;
                sp_delta = uint32_t(nst * 16);
                sp_cur = ws_el + (size_t(nb0) * nst) * 16 + (g_l + (lane & 1) * 8);
              }
              if (nst > 0) {
                sfa0_pf = __ldg(sp_cur);
                sfa1_pf = __ldg(sp_cur + sp_delta);
              }
            }

            float acc[2][8][4];
#pragma unroll
            for (int mb = 0; mb < 2; ++mb)
#pragma unroll
              for (int h = 0; h < 8; ++h)
                acc[mb][h][0] = acc[mb][h][1] = acc[mb][h][2] = acc[mb][h][3] = 0.f;

            auto run_kloop = [&](auto act_pairs_tag) {
              constexpr int kActP = decltype(act_pairs_tag)::value;
              constexpr int kActH = kActP * 2;
              for (int st = 0; st < nst; ++st) {
                const uint32_t ws = pstate & 3u;
                const uint32_t wph = (pstate >> 2) & 1u;
                uint32_t sfa0 = 0u, sfa1 = 0u;
                if constexpr (G::kHwUnpackFp8) {
                  sfa0 = sfa0_pf;
                  sfa1 = sfa1_pf;
                }
                if (tid == 0 && __builtin_expect(a.record_ts != 0, 0)) {
                  const uint64_t _twf0 = gtime();
                  mbar_wait_sleep(wfull + ws * 8, wph);
                  tma256_prof_add(a.ctrl->prof, 5, gtime() - _twf0);
                } else {
                  mbar_wait_sleep(wfull + ws * 8, wph);
                }
                if constexpr (G::kHwUnpackFp8) {
                  if (st + 1 < nst) {
                    sp_cur += sp_step;
                    sfa0_pf = __ldg(sp_cur);
                    sfa1_pf = __ldg(sp_cur + sp_delta);
                  }
                }
                if constexpr (!G::kHwUnpackFp8) {
                  if (__builtin_expect(a.scale_layout == 1, 1)) {
                    const int sfa_subtile0 = ((warp & 3) << 2) | (lane & 1);
                    const int sfa_nt0 = sfa_subtile0 ^ ((g_l >> 1) * 4);
                    const uint32_t sfa_addr =
                        sbase +
                        uint32_t(G::kSfaOff + (warp >> 2) * 512 + (g_l * 16 + sfa_nt0) * 4) +
                        ws * uint32_t(G::kSfaStageBytes);
                    sfa0 = ld_shared_u32(sfa_addr);
                    sfa1 = ld_shared_u32(sfa_addr + 8u);
                  } else {
                    const uint32_t* const ws_el = is_l1
                                                      ? (a.w1_sfb + size_t(el) * a.w1s_stride_u32)
                                                      : (a.w2_sfb + size_t(el) * a.w2s_stride_u32);
                    const int nb0 = rb * 16 + warp * 2;
                    int sp_step_fb = 16;
                    const uint32_t* const sp0_fb =
                        ws_lane_ptr(ws_el, nb0 + 0, N_dim, nst, lane, a.scale_layout, sp_step_fb);
                    const uint32_t* const sp1_fb =
                        ws_lane_ptr(ws_el, nb0 + 1, N_dim, nst, lane, a.scale_layout, sp_step_fb);
                    sfa0 = __ldg(sp0_fb + st * sp_step_fb);
                    sfa1 = __ldg(sp1_fb + st * sp_step_fb);
                  }
                }
                const uint32_t sb = sbase + ws * G::kStageBytes;
                const uint32_t wb0 = sb + w_off0;
                const uint32_t xb0 = sb + G::kWBytes + x_off0;
                const uint32_t sfb_b = sbase + uint32_t(G::kSfbOff + ws * (G::kR * 4) + g_l * 4);
                uint32_t br[2][4];
                ldsm_b16x4(br[0], xb0);
                if constexpr (!kIsFp8) {
                  uint32_t sfb[kActH];
#pragma unroll
                  for (int h = 0; h < kActH; ++h) sfb[h] = ld_shared_u32(sfb_b + uint32_t(h * 32));
                  uint32_t af0[4], af1[4];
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
                      if (pp + 1 == kActP && u + 1 < 2) {
                        ldsm_b16x4(af0, wb0 ^ uint32_t((u + 1) << 5));
                      }
                      mma_w4a4(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sfb[h], sel);
                      mma_w4a4(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sfb[h + 1],
                               sel);
                      if (pp + 1 == kActP && u + 1 == 2) {
                        __syncwarp();
                        if (lane == 0) mbar_arrive(wempty + ws * 8);
                      }
                    }
                  }
                } else if constexpr (G::kHwUnpackFp8) {
                  uint32_t sfb[kActH];
#pragma unroll
                  for (int h = 0; h < kActH; ++h) sfb[h] = ld_shared_u32(sfb_b + uint32_t(h * 32));
                  uint32_t af0[4], af1[4];
                  ldsm_b4x16_p64(af0, wb0);
                  ldsm_b4x16_p64(af1, wb0 + kWBlkStride);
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
                    for (int pp = 0; pp < kActP; ++pp) {
                      const int h = pp * 2;
                      const int bp = (u * kActP + pp) & 1;
                      const int bn = bp ^ 1;
                      if (pp + 1 < kActP) {
                        ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                      } else if (u + 1 < 4) {
                        ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                      }
                      mma_w4a8(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sfb[h], sel);
                      mma_w4a8(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sfb[h + 1],
                               sel);
                      if (pp == 0) {
                        af1[0] <<= 2;
                        af1[1] <<= 2;
                        af1[2] <<= 2;
                        af1[3] <<= 2;
                      }
                      if (pp + 1 == kActP && u + 1 < 4) {
                        ldsm_b4x16_p64(af0, wb0 ^ uint32_t((u + 1) << 5));
                      }
                      mma_w4a8(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sfb[h], sel);
                      mma_w4a8(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sfb[h + 1],
                               sel);
                      if (pp + 1 == kActP && u + 1 == 4) {
                        __syncwarp();
                        if (lane == 0) mbar_arrive(wempty + ws * 8);
                      }
                    }
                  }
                } else {
                  const int src_lo_u = (lane & ~3) | (c_l >> 1);
                  const int src_hi_u = (lane & ~3) | ((c_l >> 1) + 2);
                  const uint32_t unpack_perm = (c_l & 1) ? 0x7362u : 0x5140u;
                  auto unpack_w = [&](uint32_t p) -> uint32_t {
                    return __byte_perm(p << 2, p >> 2, unpack_perm) & 0x3c3c3c3cu;
                  };
#pragma unroll
                  for (int up = 0; up < 2; ++up) {
                    const uint32_t wb_p = (up == 0) ? wb0 : (wb0 ^ 32u);
                    uint32_t wraw0[4], wraw1[4];
                    ldsm_b16x4(wraw0, wb_p);
                    ldsm_b16x4(wraw1, wb_p + kWBlkStride);
#pragma unroll
                    for (int u_sub = 0; u_sub < 2; ++u_sub) {
                      const int u = up * 2 + u_sub;
                      const uint16_t sel = uint16_t(u);
                      const uint32_t r0_lo = wraw0[u_sub * 2];
                      const uint32_t r0_hi = wraw0[u_sub * 2 + 1];
                      const uint32_t r1_lo = wraw1[u_sub * 2];
                      const uint32_t r1_hi = wraw1[u_sub * 2 + 1];
                      uint32_t af0[4], af1[4];
                      af0[0] = unpack_w(__shfl_sync(0xffffffffu, r0_lo, src_lo_u));
                      af0[1] = unpack_w(__shfl_sync(0xffffffffu, r0_hi, src_lo_u));
                      af0[2] = unpack_w(__shfl_sync(0xffffffffu, r0_lo, src_hi_u));
                      af0[3] = unpack_w(__shfl_sync(0xffffffffu, r0_hi, src_hi_u));
                      af1[0] = unpack_w(__shfl_sync(0xffffffffu, r1_lo, src_lo_u));
                      af1[1] = unpack_w(__shfl_sync(0xffffffffu, r1_hi, src_lo_u));
                      af1[2] = unpack_w(__shfl_sync(0xffffffffu, r1_lo, src_hi_u));
                      af1[3] = unpack_w(__shfl_sync(0xffffffffu, r1_hi, src_hi_u));
                      const uint32_t xbu = xb0 ^ uint32_t(u << 5);
#pragma unroll
                      for (int pp = 0; pp < kActP; ++pp) {
                        const int h = pp * 2;
                        const int bp = (u * kActP + pp) & 1;
                        const int bn = bp ^ 1;
                        const uint32_t sfb0 = ld_shared_u32(sfb_b + uint32_t(h * 32));
                        const uint32_t sfb1 = ld_shared_u32(sfb_b + uint32_t((h + 1) * 32));
                        if (pp + 1 < kActP) {
                          ldsm_b16x4(br[bn], xbu + uint32_t((pp + 1) * kXPairStride));
                        } else if (u + 1 < 4) {
                          ldsm_b16x4(br[bn], xb0 ^ uint32_t((u + 1) << 5));
                        } else {
                          __syncwarp();
                          if (lane == 0) mbar_arrive(wempty + ws * 8);
                        }
                        mma_w4a8(acc[0][h], af0, br[bp][0], br[bp][1], sfa0, sel, sfb0, sel);
                        mma_w4a8(acc[0][h + 1], af0, br[bp][2], br[bp][3], sfa0, sel, sfb1, sel);
                        mma_w4a8(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sfb0, sel);
                        mma_w4a8(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sfb1, sel);
                      }
                    }
                  }
                }
                if constexpr (kIsFp8 && kUsePace) {
                  asm volatile(
                      "{\n\t"
                      ".reg .u32 sc, sh;\n\t"
                      ".reg .pred p1;\n\t"
                      "and.b32 sc, %1, 4;\n\t"
                      "and.b32 sh, %1, 1;\n\t"
                      "shl.b32 sh, sh, 1;\n\t"
                      "or.b32 sh, sh, sc;\n\t"
                      "ld.shared.u8 sc, [%0 + %2];\n\t"
                      "shr.b32 sc, sc, sh;\n\t"
                      "and.b32 sc, sc, 3;\n\t"
                      "setp.ne.u32 p1, sc, 0;\n\t"
                      "@p1 shl.b32 sh, 256, sc;\n\t"
                      "@p1 nanosleep.u32 sh;\n\t"
                      "}\n\t"
                      :
                      : "r"(wempty), "r"(pstate),
                        "n"(G::kScalOff - G::kBarOff - 32 + 63 * 4 + (kActP - 1)));
                }
                const uint32_t nws = ws + 1u;
                pstate =
                    (nws == uint32_t(G::kStages)) ? ((pstate & ~3u) ^ 4u) : ((pstate & ~3u) | nws);
              }
            };
            const uint64_t _tk0 =
                (tid == 0 && __builtin_expect(a.record_ts != 0, 0)) ? gtime() : 0ull;
            if (nrow <= 16)
              run_kloop(std::integral_constant<int, 1>{});
            else if (nrow <= 32)
              run_kloop(std::integral_constant<int, 2>{});
            else if (nrow <= 48)
              run_kloop(std::integral_constant<int, 3>{});
            else
              run_kloop(std::integral_constant<int, 4>{});
            if (tid == 0 && __builtin_expect(a.record_ts != 0, 0))
              tma256_prof_add(a.ctrl->prof, 7, gtime() - _tk0);

            // Wait for Epilogue warps to finish previous tile's s_epi_d
            if (!first_epi) {
              const uint64_t _tef0 =
                  (tid == 0 && __builtin_expect(a.record_ts != 0, 0)) ? gtime() : 0ull;
              mbar_wait_sleep(epi_free, epi_free_ph);
              if (tid == 0 && __builtin_expect(a.record_ts != 0, 0))
                tma256_prof_add(a.ctrl->prof, 6, gtime() - _tef0);
              epi_free_ph ^= 1u;
            }
            first_epi = false;
            const uint64_t _tew0 =
                (tid == 0 && __builtin_expect(a.record_ts != 0, 0)) ? gtime() : 0ull;

            const int packed_ni = s_scal[40 + warp];
            const int nrow_epi = packed_ni >> 1;
            const int is_l1_epi = packed_ni & 1;
            uint32_t epi_d_base = sbase + uint32_t(G::kEpiDOff);
            int gl_e = g_l;
            int cl_e = c_l;
            asm("" : "+r"(epi_d_base), "+r"(gl_e), "+r"(cl_e));

            if (is_l1_epi) {
              // FC1: SwiGLU in registers -> F32 in s_epi_d (0 bank conflicts!):
              //   W4A4: 1-pass 64x128 F32 (32 KB)
              //   W4A8: 1-or-2-pass 32x128 F32 (16 KB) so MXFP8 quant sees exact FP32 (no BF16
              //   rounding)
              auto write_fc1_f32_pass = [&](int th_start, int th_end) {
#pragma unroll
                for (int mb = 0; mb < 2; ++mb) {
                  const int col = (warp * 2 + mb) * 8 + gl_e;
#pragma unroll
                  for (int th = th_start; th < th_end; ++th) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                      const float gate_raw = acc[mb][th][h];
                      const float up_raw = acc[mb][th][2 + h];
                      const float gate =
                          (a.swiglu_limit > 0.f) ? fminf(gate_raw, a.swiglu_limit) : gate_raw;
                      const float up = (a.swiglu_limit > 0.f)
                                           ? fminf(fmaxf(up_raw, -a.swiglu_limit), a.swiglu_limit)
                                           : up_raw;
                      const int tk = (th - th_start) * 8 + 2 * cl_e + h;
                      const int sw = (((tk >> 1) & 3) << 3) | ((tk & 1) << 2);
                      const int col_sw = col ^ sw;
                      st_shared_f32(epi_d_base + uint32_t((tk * 128 + col_sw) * 4),
                                    gate / (1.f + __expf(-gate)) * up);
                    }
                  }
                }
              };
              if constexpr (!kIsFp8) {
                write_fc1_f32_pass(0, 8);
                if (tid == 0) {
                  s_epi_task->el = s_scal[20];
                  s_epi_task->rb = s_scal[21];
                  s_epi_task->r0 = s_scal[16];
                  s_epi_task->nrow = nrow_epi;
                  s_epi_task->rbase = s_scal[17];
                  s_epi_task->is_l1 = 1;
                  s_epi_task->my_gid = s_scal[18];
                  s_epi_task->is_last_ch = s_scal[19];
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbar_arrive(epi_full);
              } else {
                write_fc1_f32_pass(0, 4);
                if (tid == 0) {
                  s_epi_task->el = s_scal[20];
                  s_epi_task->rb = s_scal[21];
                  s_epi_task->r0 = s_scal[16];
                  s_epi_task->nrow = min(32, nrow_epi);
                  s_epi_task->rbase = s_scal[17];
                  s_epi_task->is_l1 = 1;
                  s_epi_task->my_gid = s_scal[18];
                  s_epi_task->is_last_ch = (nrow_epi <= 32) ? s_scal[19] : 0;
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbar_arrive(epi_full);
                if (nrow_epi > 32) {
                  mbar_wait_sleep(epi_free, epi_free_ph);
                  epi_free_ph ^= 1u;
                  write_fc1_f32_pass(4, 8);
                  if (tid == 0) {
                    s_epi_task->el = s_scal[20];
                    s_epi_task->rb = s_scal[21];
                    s_epi_task->r0 = s_scal[16] + 32;
                    s_epi_task->nrow = nrow_epi - 32;
                    s_epi_task->rbase = s_scal[17];
                    s_epi_task->is_l1 = 1;
                    s_epi_task->my_gid = s_scal[18];
                    s_epi_task->is_last_ch = s_scal[19];
                  }
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  mbar_arrive(epi_full);
                }
              }
            } else {
              // FC2: warp-pair BF16x2 transpose -> 64x256 BF16 (32KB, 1-pass FP4) or 32x256 BF16
              // (16KB, 1-or-2-pass FP8)
              const bool odd_g = (gl_e & 1) != 0;
              const int sub = gl_e >> 1;  // 0..3
              auto write_fc2_pass = [&](int th_start, int th_end) {
#pragma unroll
                for (int mb = 0; mb < 2; ++mb) {
                  const int chunk_lo = (warp * 2 + mb) * 2;
                  const int chunk_hi = chunk_lo + 1;
#pragma unroll
                  for (int th = th_start; th < th_end; ++th) {
                    const int row_local = (th - th_start) * 8 + 2 * cl_e + (odd_g ? 1 : 0);
                    const int sw = ((row_local >> 1) & 3) | ((row_local & 1) << 2);
                    {
                      const float a0 = acc[mb][th][0];
                      const float a1 = acc[mb][th][1];
                      const float mate = __shfl_xor_sync(0xffffffffu, odd_g ? a0 : a1, 4);
                      const __nv_bfloat162 b2 =
                          __floats2bfloat162_rn(odd_g ? mate : a0, odd_g ? a1 : mate);
                      const uint32_t off =
                          uint32_t(row_local * 512 + ((chunk_lo ^ sw) << 4) + (sub << 2));
                      st_shared_u32_tma(epi_d_base + off, *reinterpret_cast<const uint32_t*>(&b2));
                    }
                    {
                      const float a0 = acc[mb][th][2];
                      const float a1 = acc[mb][th][3];
                      const float mate = __shfl_xor_sync(0xffffffffu, odd_g ? a0 : a1, 4);
                      const __nv_bfloat162 b2 =
                          __floats2bfloat162_rn(odd_g ? mate : a0, odd_g ? a1 : mate);
                      const uint32_t off =
                          uint32_t(row_local * 512 + ((chunk_hi ^ sw) << 4) + (sub << 2));
                      st_shared_u32_tma(epi_d_base + off, *reinterpret_cast<const uint32_t*>(&b2));
                    }
                  }
                }
              };
              if constexpr (G::kEpiMaxRows == G::kR) {
                write_fc2_pass(0, 8);
                if (tid == 0) {
                  s_epi_task->el = s_scal[20];
                  s_epi_task->rb = s_scal[21];
                  s_epi_task->r0 = s_scal[16];
                  s_epi_task->nrow = nrow_epi;
                  s_epi_task->rbase = s_scal[17];
                  s_epi_task->is_l1 = 0;
                  s_epi_task->my_gid = s_scal[18];
                  s_epi_task->is_last_ch = s_scal[19];
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbar_arrive(epi_full);
              } else {
                write_fc2_pass(0, 4);
                if (tid == 0) {
                  s_epi_task->el = s_scal[20];
                  s_epi_task->rb = s_scal[21];
                  s_epi_task->r0 = s_scal[16];
                  s_epi_task->nrow = min(32, nrow_epi);
                  s_epi_task->rbase = s_scal[17];
                  s_epi_task->is_l1 = 0;
                  s_epi_task->my_gid = s_scal[18];
                  s_epi_task->is_last_ch = (nrow_epi <= 32) ? s_scal[19] : 0;
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbar_arrive(epi_full);
                if (nrow_epi > 32) {
                  mbar_wait_sleep(epi_free, epi_free_ph);
                  epi_free_ph ^= 1u;
                  write_fc2_pass(4, 8);
                  if (tid == 0) {
                    s_epi_task->el = s_scal[20];
                    s_epi_task->rb = s_scal[21];
                    s_epi_task->r0 = s_scal[16] + 32;
                    s_epi_task->nrow = nrow_epi - 32;
                    s_epi_task->rbase = s_scal[17];
                    s_epi_task->is_l1 = 0;
                    s_epi_task->my_gid = s_scal[18];
                    s_epi_task->is_last_ch = s_scal[19];
                  }
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  mbar_arrive(epi_full);
                }
              }
            }
            if (tid == 0 && __builtin_expect(a.record_ts != 0, 0))
              tma256_prof_add(a.ctrl->prof, 8, gtime() - _tew0);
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
          const int r_etid = etid >> 4;  // 0..5 (6 tokens in parallel)
          const int q_row = etid & 15;   // 0..15 (16 threads/token x 16 cols = 256 cols)
          const unsigned half_mask = 0xFu << (lane & ~3);
          const unsigned grp_mask = 0xFFFFu << (lane & ~15);
          const uint32_t epi_d_base = sbase + uint32_t(G::kEpiDOff);
          uint32_t* const s_row_wt = reinterpret_cast<uint32_t*>(dyn + G::kEpiMetaOff);
          float* const s_row_wk =
              reinterpret_cast<float*>(dyn + G::kEpiMetaOff + G::kEpiMaxRows * 4);
          uint32_t* const s_tok_done_mask = reinterpret_cast<uint32_t*>(s_scal + 32);  // [4]
          int& s_n_last = s_scal[36];
          int& s_n_sc_flush_e = s_scal[37];

          uint32_t epi_full_ph = 0u;
          int local_fc2_done = 0;
          int lsa_dma_fl = 0;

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
              // FC1 Epilogue: 96 threads quantize nrow * 4 groups of 32 -> inter + inter_s (0 bank
              // conflicts, STACK:0!)
              const int ngrp = nrow * 4;
              const unsigned qmask = 0xFu << (lane & ~3);
              for (int gidx = etid; gidx < ngrp; gidx += 96) {
                const int tk = gidx >> 2;
                const int gi = gidx & 3;
                const size_t r = rbase + r0 + tk;
                const int grp = rb * 4 + gi;
                float v[32];
                float amax = 0.f;
                bool has_nan = false;
                {
                  const int sw = (((tk >> 1) & 3) << 3) | ((tk & 1) << 2);
                  const uint32_t row_base = epi_d_base + uint32_t(tk * 128 * 4);
#pragma unroll
                  for (int k = 0; k < 8; ++k) {
                    const int kk = (k + gi * 2) & 7;
                    const int col0_sw = (gi * 32 + kk * 4) ^ sw;
                    const uint4 u = ld_shared_u32x4(row_base + uint32_t(col0_sw * 4));
                    const float f0 = __uint_as_float(u.x);
                    const float f1 = __uint_as_float(u.y);
                    const float f2 = __uint_as_float(u.z);
                    const float f3 = __uint_as_float(u.w);
                    v[k * 4 + 0] = f0;
                    v[k * 4 + 1] = f1;
                    v[k * 4 + 2] = f2;
                    v[k * 4 + 3] = f3;
                    if (f0 != f0 || f1 != f1 || f2 != f2 || f3 != f3) has_nan = true;
                    amax = fmaxf(amax,
                                 fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
                  }
                }
                if constexpr (!kIsFp8) {
                  uint32_t q4[4];
                  const uint8_t sc = quant32_mxfp4(v, amax, has_nan, q4);
                  uint32_t r0w = q4[0], r1w = q4[1], r2w = q4[2], r3w = q4[3];
                  if (gi & 1) {
                    const uint32_t tmp = r3w;
                    r3w = r2w;
                    r2w = r1w;
                    r1w = r0w;
                    r0w = tmp;
                  }
                  if (gi & 2) {
                    const uint32_t t0 = r0w, t1 = r1w;
                    r0w = r2w;
                    r1w = r3w;
                    r2w = t0;
                    r3w = t1;
                  }
                  *reinterpret_cast<uint4*>(a.inter + r * inter_stride + grp * 16) =
                      make_uint4(r0w, r1w, r2w, r3w);
                  const uint32_t s0 = uint32_t(sc);
                  const uint32_t s1 = __shfl_xor_sync(qmask, s0, 1);
                  const uint32_t s2 = __shfl_xor_sync(qmask, s0, 2);
                  const uint32_t s3 = __shfl_xor_sync(qmask, s0, 3);
                  if (gi == 0) {
                    a.inter_s[size_t(rb) * sf_row_stride + r] =
                        s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                  }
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
                  auto quant8_fp8 = [&](int base_q) -> uint2 {
                    uint32_t w0, w1;
                    {
                      const float f0 = mul_rn_ieee(v[base_q + 0], inv);
                      const float f1 = mul_rn_ieee(v[base_q + 1], inv);
                      const float f2 = mul_rn_ieee(v[base_q + 2], inv);
                      const float f3 = mul_rn_ieee(v[base_q + 3], inv);
                      asm volatile(
                          "{\n"
                          " .reg .b16 h0, h1;\n"
                          " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
                          " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
                          " mov.b32 %0, {h0, h1};\n"
                          "}\n"
                          : "=r"(w0)
                          : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
                    }
                    {
                      const float f0 = mul_rn_ieee(v[base_q + 4], inv);
                      const float f1 = mul_rn_ieee(v[base_q + 5], inv);
                      const float f2 = mul_rn_ieee(v[base_q + 6], inv);
                      const float f3 = mul_rn_ieee(v[base_q + 7], inv);
                      asm volatile(
                          "{\n"
                          " .reg .b16 h0, h1;\n"
                          " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
                          " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
                          " mov.b32 %0, {h0, h1};\n"
                          "}\n"
                          : "=r"(w1)
                          : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
                    }
                    return make_uint2(w0, w1);
                  };
                  uint2 p0 = quant8_fp8(0);
                  uint2 p1 = quant8_fp8(8);
                  uint2 p2 = quant8_fp8(16);
                  uint2 p3 = quant8_fp8(24);
                  if (gi & 1) {
                    const uint2 tmp = p3;
                    p3 = p2;
                    p2 = p1;
                    p1 = p0;
                    p0 = tmp;
                  }
                  if (gi & 2) {
                    const uint2 t0 = p0, t1 = p1;
                    p0 = p2;
                    p1 = p3;
                    p2 = t0;
                    p3 = t1;
                  }
                  uint4* const dst_i =
                      reinterpret_cast<uint4*>(a.inter + r * inter_stride + grp * 32);
                  dst_i[0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
                  dst_i[1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
                  const uint32_t s0 = uint32_t(e);
                  const uint32_t s1 = __shfl_xor_sync(qmask, s0, 1);
                  const uint32_t s2 = __shfl_xor_sync(qmask, s0, 2);
                  const uint32_t s3 = __shfl_xor_sync(qmask, s0, 3);
                  if (gi == 0) {
                    a.inter_s[size_t(rb) * sf_row_stride + r] =
                        s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                  }
                }
              }
              mbar_arrive(epi_free);
              if (is_last_ch) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                asm volatile("barrier.sync 14, 96;" ::: "memory");
                if (etid == 0) {
                  fence_acq_rel_gpu();
                  atomicAdd(&a.grp_l1_done[my_gid], 1);
                  if (a.record_ts) a.ctrl->ts[10] = gtime();
                }
              }
            } else {
              // Owner-Side Folded Direct Return FC2 Epilogue (M=256, 16 threads/token, 6
              // tokens/iter)
              auto quant_and_store_ret = [&](int w, int t, float4 v0, float4 v1, float4 v2,
                                             float4 v3) {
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
                  const bool w_is_gin = kHasGin && (((gin_mask >> w) & 1u) != 0u);
                  if (w_is_gin || p2p_stage_ret_fn()) {
                    uint8_t* const rrow = (w_is_gin ? ret_pack_out : a.ret_stage) +
                                          (size_t(w) * TCAP + t) * R_RET_fn();
                    if (q4 != 3) {
                      st_cs_u4(reinterpret_cast<uint4*>(rrow + rb * 192) + u4_off, packed_q);
                    }
                    if ((q_row & 7) == 0) {
                      uint2* const rsc =
                          reinterpret_cast<uint2*>(rrow + Q_BYTES_FP6_fn()) + rb * 2 + (q_row >> 3);
                      const uint32_t p0 = sc_u16 | (sc1 << 16);
                      const uint32_t p1 = sc2 | (sc3 << 16);
                      asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(rsc), "r"(p0),
                                   "r"(p1)
                                   : "memory");
                    }
                  } else {
                    if (lsa_dma_fl > 0) {
                      if (q_row == 0) {
                        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                      }
                      __syncwarp(grp_mask);
                    }
                    const uint32_t slot_off = uint32_t(G::kRetLsaOff + r_etid * 256);
                    if (q4 != 3) {
                      reinterpret_cast<uint4*>(dyn + slot_off)[u4_off] = packed_q;
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp(grp_mask);
                    if (q_row == 0) {
                      uint8_t* const dst_q = a.peer_lsa[w] + off_ret_in +
                                             (size_t(a.rank) * TCAP + t) * R_RET_fn() + rb * 192;
                      bulk_s2g_1d(dst_q, sbase + slot_off, 192u);
                      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                    }
                    lsa_dma_fl = 1;
                    if ((q_row & 7) == 0) {
                      uint2* const rsc = reinterpret_cast<uint2*>(
                                             a.ret_stage + (size_t(w) * TCAP + t) * R_RET_fn() +
                                             Q_BYTES_FP6_fn()) +
                                         rb * 2 + (q_row >> 3);
                      const uint32_t p0 = sc_u16 | (sc1 << 16);
                      const uint32_t p1 = sc2 | (sc3 << 16);
                      asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" ::"l"(rsc), "r"(p0),
                                   "r"(p1)
                                   : "memory");
                    }
                  }
                  return;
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
                const uint4 packed_q = make_uint4(pack_f4(v0, inv), pack_f4(v1, inv),
                                                  pack_f4(v2, inv), pack_f4(v3, inv));
                const uint16_t sc_u16 = __bfloat16_as_ushort(sc_b);
                const uint16_t sc1 = uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 4));
                const uint32_t sc_pair = uint32_t(sc_u16) | (uint32_t(sc1) << 16);
                const bool w_is_gin = kHasGin && (((gin_mask >> w) & 1u) != 0u);
                if (w_is_gin || p2p_stage_ret_fn()) {
                  uint8_t* const rrow =
                      (w_is_gin ? ret_pack_out : a.ret_stage) + (size_t(w) * TCAP + t) * R_RET_fn();
                  st_cs_u4(reinterpret_cast<uint4*>(rrow + rb * G::kM + q_row * 16), packed_q);
                  if ((q_row & 7) == 0) {
                    st_cg_u32(reinterpret_cast<uint32_t*>(rrow + H) + rb * 2 + (q_row >> 3),
                              sc_pair);
                  }
                } else {
                  if (lsa_dma_fl > 0) {
                    if (q_row == 0) {
                      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    }
                    __syncwarp(grp_mask);
                  }
                  const uint32_t slot_off = uint32_t(G::kRetLsaOff + r_etid * 256);
                  reinterpret_cast<uint4*>(dyn + slot_off)[q_row] = packed_q;
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  __syncwarp(grp_mask);
                  if (q_row == 0) {
                    uint8_t* const dst_q =
                        !kHasGin ? (a.peer_lsa[w] + off_ret_in + (size_t(a.rank) * TCAP + t) * H +
                                    rb * G::kM)
                                 : (a.peer_lsa[w] + off_ret_in +
                                    (size_t(a.rank) * TCAP + t) * R_RET_fn() + rb * G::kM);
                    bulk_s2g_1d(dst_q, sbase + slot_off, 256u);
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  }
                  lsa_dma_fl = 1;
                  if ((q_row & 7) == 0) {
                    uint32_t* const rsc =
                        !kHasGin ? (reinterpret_cast<uint32_t*>(a.ret_stage) +
                                    (size_t(w) * TCAP + t) * (SC_BYTES_fn() >> 2) + rb * 2 +
                                    (q_row >> 3))
                                 : (reinterpret_cast<uint32_t*>(
                                        a.ret_stage + (size_t(w) * TCAP + t) * R_RET_fn() + H) +
                                    rb * 2 + (q_row >> 3));
                    st_cg_u32(rsc, sc_pair);
                  }
                }
              };

              const int p_flip = (q_row >> 2) & 1;
              if constexpr (G::kEpiMaxRows == 32) {
                uint4 r_u0[6], r_u1[6];
#pragma unroll
                for (int k = 0; k < 6; ++k) {
                  const int tk = r_etid + k * 6;
                  if (tk < nrow) {
                    const int sw = ((tk >> 1) & 3) | ((tk & 1) << 2);
                    const uint32_t row_off = epi_d_base + uint32_t(tk * 512);
                    const uint4 ua =
                        ld_shared_u32x4(row_off + uint32_t((((2 * q_row) ^ p_flip) ^ sw) << 4));
                    const uint4 ub =
                        ld_shared_u32x4(row_off + uint32_t((((2 * q_row + 1) ^ p_flip) ^ sw) << 4));
                    r_u0[k] = p_flip ? ub : ua;
                    r_u1[k] = p_flip ? ua : ub;
                  }
                }
                asm volatile("barrier.sync 14, 96;" ::: "memory");
                mbar_arrive(epi_free);

                if (etid < 7) s_scal[32 + etid] = 0;
                for (int tk = etid; tk < nrow; tk += 96) {
                  int w, i;
                  token_src(gmap, el, r0 + tk, W, w, i);
                  const int r_pos = gmap->el_r_base[w][el] + i;
                  const uint2 st2 = __ldcg(stab2_in + size_t(w) * MAX_R_DST + r_pos);
                  const uint32_t hc = st2.x & 0xFu;
                  const uint32_t t = (st2.x >> 19) & 0x1FFFu;
                  s_row_wt[tk] = (t << 7) | (hc << 3) | uint32_t(w);
                  s_row_wk[tk] = __uint_as_float(st2.y) * a.routed_scale;
                }
                asm volatile("barrier.sync 14, 96;" ::: "memory");

#pragma unroll
                for (int k = 0; k < 6; ++k) {
                  const int tk = r_etid + k * 6;
                  if (tk >= nrow) break;
                  const uint32_t wt = s_row_wt[tk];
                  const int w = int(wt & 7u);
                  const int hc = int((wt >> 3) & 15u);
                  const int t = int(wt >> 7);
                  const float wk = s_row_wk[tk];
                  float4 v0, v1, v2, v3;
                  unpack_bf16x8_w(r_u0[k], wk, v0, v1);
                  unpack_bf16x8_w(r_u1[k], wk, v2, v3);
                  if (w == a.rank || hc >= 2) {
                    const uint4 b0 = pack_bf16x8(v0, v1);
                    const uint4 b1 = pack_bf16x8(v2, v3);
                    uint32_t* const dst = reinterpret_cast<uint32_t*>(
                        a.local_fold + (size_t(w) * TCAP + t) * H + rb * G::kM + q_row * 16);
                    if (w == a.rank && hc == 1) {
                      st_cs_u4(reinterpret_cast<uint4*>(dst), b0);
                      st_cs_u4(reinterpret_cast<uint4*>(dst + 4), b1);
                    } else {
                      asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(dst + 0), "r"(b0.x)
                                   : "memory");
                      asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(dst + 1), "r"(b0.y)
                                   : "memory");
                      asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(dst + 2), "r"(b0.z)
                                   : "memory");
                      asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(dst + 3), "r"(b0.w)
                                   : "memory");
                      asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(dst + 4), "r"(b1.x)
                                   : "memory");
                      asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(dst + 5), "r"(b1.y)
                                   : "memory");
                      asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(dst + 6), "r"(b1.z)
                                   : "memory");
                      asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(dst + 7), "r"(b1.w)
                                   : "memory");
                    }
                  } else {
                    quant_and_store_ret(w, t, v0, v1, v2, v3);
                  }
                }
                fence_acq_rel_gpu();
                asm volatile("barrier.sync 14, 96;" ::: "memory");
              } else {
                if (etid < 7) s_scal[32 + etid] = 0;
                for (int tk = etid; tk < nrow; tk += 96) {
                  int w, i;
                  token_src(gmap, el, r0 + tk, W, w, i);
                  const int r_pos = gmap->el_r_base[w][el] + i;
                  const uint2 st2 = __ldcg(stab2_in + size_t(w) * MAX_R_DST + r_pos);
                  const uint32_t hc = st2.x & 0xFu;
                  const uint32_t t = (st2.x >> 19) & 0x1FFFu;
                  s_row_wt[tk] = (t << 7) | (hc << 3) | uint32_t(w);
                  s_row_wk[tk] = __uint_as_float(st2.y) * a.routed_scale;
                }
                asm volatile("barrier.sync 14, 96;" ::: "memory");

                // Pass 2A: in-place unswizzle + wk scale -> 32-thr TMA bulk/reduce for fold rows,
                // direct quant for remote hc==1
                uint32_t fold_flags = 0u;
                for (int tk = r_etid; tk < nrow; tk += 6) {
                  const uint32_t wt = s_row_wt[tk];
                  const int w = int(wt & 7u);
                  const int hc = int((wt >> 3) & 15u);
                  const int t = int(wt >> 7);
                  const float wk = s_row_wk[tk];
                  const int sw = ((tk >> 1) & 3) | ((tk & 1) << 2);
                  const uint32_t row_off = epi_d_base + uint32_t(tk * 512);
                  const uint4 ua =
                      ld_shared_u32x4(row_off + uint32_t((((2 * q_row) ^ p_flip) ^ sw) << 4));
                  const uint4 ub =
                      ld_shared_u32x4(row_off + uint32_t((((2 * q_row + 1) ^ p_flip) ^ sw) << 4));
                  const uint4 u0 = p_flip ? ub : ua;
                  const uint4 u1 = p_flip ? ua : ub;
                  float4 v0, v1, v2, v3;
                  unpack_bf16x8_w(u0, wk, v0, v1);
                  unpack_bf16x8_w(u1, wk, v2, v3);
                  if (w == a.rank || hc >= 2) {
                    const uint4 b0 = pack_bf16x8(v0, v1);
                    const uint4 b1 = pack_bf16x8(v2, v3);
                    __syncwarp(grp_mask);
                    st_shared_u32x4(row_off + uint32_t((2 * q_row) << 4), b0);
                    st_shared_u32x4(row_off + uint32_t((2 * q_row + 1) << 4), b1);
                    if (q_row == 0) fold_flags |= (w != a.rank) ? 3u : 1u;
                  } else {
                    quant_and_store_ret(w, t, v0, v1, v2, v3);
                  }
                }
                if (q_row == 0 && fold_flags != 0u) {
                  atomicOr(reinterpret_cast<uint32_t*>(s_scal + 38), fold_flags);
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("barrier.sync 14, 96;" ::: "memory");
                const uint32_t fflags = uint32_t(s_scal[38]);
                if (fflags & 1u) {
                  if (etid < 32) {
                    for (int tk = etid; tk < nrow; tk += 32) {
                      const uint32_t wt = s_row_wt[tk];
                      const int w = int(wt & 7u);
                      const int hc = int((wt >> 3) & 15u);
                      if (w == a.rank || hc >= 2) {
                        const int t = int(wt >> 7);
                        void* const dst = a.local_fold + (size_t(w) * TCAP + t) * H + rb * G::kM;
                        const uint32_t src = epi_d_base + uint32_t(tk * 512);
                        if (w == a.rank && hc == 1) {
                          bulk_s2g_1d(dst, src, 512u);
                        } else {
                          tma_red_add_bf16_1d(dst, src, 512u);
                        }
                      }
                    }
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  }
                  asm volatile("barrier.sync 14, 96;" ::: "memory");
                }
                mbar_arrive(epi_free);
                if (fflags & 2u) {
                  if (etid < 32) {
                    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                  }
                }
                fence_acq_rel_gpu();
                asm volatile("barrier.sync 14, 96;" ::: "memory");
              }

              // Counter Step 1: publish hit_cnt==1 GIN chunk ring / LSA sc_done and find last
              // contributors for hit_cnt>=2
              uint8_t* const s_last_idx = reinterpret_cast<uint8_t*>(s_row_wk);
              {
                int gin_key = -1;
                if (etid < nrow) {
                  const int tk = etid;
                  const uint32_t wt = s_row_wt[tk];
                  const int w = int(wt & 7u);
                  if (w != a.rank) {
                    const int hc = int((wt >> 3) & 15u);
                    const int t = int(wt >> 7);
                    if (hc == 1) {
                      if (kHasGin && (((gin_mask >> w) & 1u) != 0u)) {
                        const int exp_w = gmap->expect_ret[w];
                        const int rshift = calc_ret_shift(exp_w, eff_ret_pace(a, kHasGin, kIsFp8),
                                                          gmap->is_skewed != 0);
                        gin_key = (w << 16) | (t >> rshift);
                      } else {
                        int* const fsc = a.fcnt_sc + size_t(w) * TCAP + t;
                        if (atom_add_acq_rel_gpu(fsc, 1) == nblk2 - 1) {
                          st_cg_u32(reinterpret_cast<uint32_t*>(fsc), 0u);
                          if (p2p_stream_ret_fn()) {
                            const int slot = atomicAdd(&a.ctrl->g_ret_tail[w], 1);
                            st_rel_gpu_u64(a.g_ret_ring + size_t(w) * TCAP + slot,
                                           (uint64_t(uint32_t(epoch)) << 32) | uint32_t(t));
                          } else if (p2p_defer_ret_fn()) {
                            const int slot = atomicAdd(&a.ctrl->g_ret_tail[w], 1);
                            a.ret_slot_of[size_t(w) * TCAP + slot] = uint16_t(t);
                          } else {
                            atomicOr(&s_tok_done_mask[tk >> 5], 1u << (tk & 31));
                          }
                        }
                      }
                    } else {
                      int* const fc = a.fcnt + (size_t(w) * TCAP + t) * nblk2 + rb;
                      if (atom_add_acq_rel_gpu(fc, 1) == hc - 1) {
                        st_cg_u32(reinterpret_cast<uint32_t*>(fc), 0u);
                        s_last_idx[atomicAdd(&s_n_last, 1)] = uint8_t(tk);
                      }
                    }
                  }
                }
                if constexpr (kHasGin) {
                  const unsigned eq = __match_any_sync(0xffffffffu, gin_key);
                  if (gin_key >= 0 && lane == (__ffs(int(eq)) - 1)) {
                    const int cnt = __popc(eq);
                    const int w = gin_key >> 16;
                    const int chk = gin_key & 0xFFFF;
                    const int exp_w = gmap->expect_ret[w];
                    const int rshift = calc_ret_shift(exp_w, eff_ret_pace(a, kHasGin, kIsFp8),
                                                      gmap->is_skewed != 0);
                    const int rchk = 1 << rshift;
                    const int chk_rows = min(rchk, exp_w - (chk << rshift));
                    const int target = chk_rows * nblk2;
                    int* const cc = a.fcnt_sc + size_t(w) * TCAP + chk;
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

              // Pass 2B: last contributors read & zero local_fold, quantize, and advance fcnt_sc
              const int n_last = s_n_last;
              if (n_last > 0) {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                for (int li = r_etid; li < n_last; li += 6) {
                  const int tk = int(s_last_idx[li]);
                  const uint32_t wt = s_row_wt[tk];
                  const int w = int(wt & 7u);
                  const int t = int(wt >> 7);
                  uint4* const lf = reinterpret_cast<uint4*>(
                      a.local_fold + (size_t(w) * TCAP + t) * H + rb * G::kM + q_row * 16);
                  const uint4 r0v = __ldcg(lf);
                  const uint4 r1v = __ldcg(lf + 1);
                  st_cs_u4(lf, z4);
                  st_cs_u4(lf + 1, z4);
                  float4 v0, v1, v2, v3;
                  unpack_bf16x8(r0v, v0, v1);
                  unpack_bf16x8(r1v, v2, v3);
                  quant_and_store_ret(w, t, v0, v1, v2, v3);
                }
                fence_acq_rel_gpu();
                asm volatile("barrier.sync 14, 96;" ::: "memory");

                {
                  int gin_key = -1;
                  if (etid < n_last) {
                    const int tk = int(s_last_idx[etid]);
                    const uint32_t wt = s_row_wt[tk];
                    const int w = int(wt & 7u);
                    const int t = int(wt >> 7);
                    if (kHasGin && (((gin_mask >> w) & 1u) != 0u)) {
                      const int exp_w = gmap->expect_ret[w];
                      const int rshift = calc_ret_shift(exp_w, eff_ret_pace(a, kHasGin, kIsFp8),
                                                        gmap->is_skewed != 0);
                      gin_key = (w << 16) | (t >> rshift);
                    } else {
                      int* const fsc = a.fcnt_sc + size_t(w) * TCAP + t;
                      if (atom_add_acq_rel_gpu(fsc, 1) == nblk2 - 1) {
                        st_cg_u32(reinterpret_cast<uint32_t*>(fsc), 0u);
                        if (p2p_stream_ret_fn()) {
                          const int slot = atomicAdd(&a.ctrl->g_ret_tail[w], 1);
                          st_rel_gpu_u64(a.g_ret_ring + size_t(w) * TCAP + slot,
                                         (uint64_t(uint32_t(epoch)) << 32) | uint32_t(t));
                        } else if (p2p_defer_ret_fn()) {
                          const int slot = atomicAdd(&a.ctrl->g_ret_tail[w], 1);
                          a.ret_slot_of[size_t(w) * TCAP + slot] = uint16_t(t);
                        } else {
                          atomicOr(&s_tok_done_mask[tk >> 5], 1u << (tk & 31));
                        }
                      }
                    }
                  }
                  if constexpr (kHasGin) {
                    const unsigned eq = __match_any_sync(0xffffffffu, gin_key);
                    if (gin_key >= 0 && lane == (__ffs(int(eq)) - 1)) {
                      const int cnt = __popc(eq);
                      const int w = gin_key >> 16;
                      const int chk = gin_key & 0xFFFF;
                      const int exp_w = gmap->expect_ret[w];
                      const int rshift = calc_ret_shift(exp_w, eff_ret_pace(a, kHasGin, kIsFp8),
                                                        gmap->is_skewed != 0);
                      const int rchk = 1 << rshift;
                      const int chk_rows = min(rchk, exp_w - (chk << rshift));
                      const int target = chk_rows * nblk2;
                      int* const cc = a.fcnt_sc + size_t(w) * TCAP + chk;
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
              }

              // Pass 2C: LSA scale flush only (GIN already wrote directly to ret_pack_out +
              // g_ret_ring)
              if (has_lsa_peer_fn() && !p2p_stage_ret_fn()) {
                const uint32_t any_done = s_tok_done_mask[0] | s_tok_done_mask[1] |
                                          s_tok_done_mask[2] | s_tok_done_mask[3];
                if (any_done != 0u) {
                  uint8_t* const s_sc_tk = reinterpret_cast<uint8_t*>(s_row_wk);
                  for (int tk = etid; tk < nrow; tk += 96) {
                    if ((s_tok_done_mask[tk >> 5] >> (tk & 31)) & 1u) {
                      s_sc_tk[atomicAdd(&s_n_sc_flush_e, 1)] = uint8_t(tk);
                    }
                  }
                  asm volatile("barrier.sync 14, 96;" ::: "memory");

                  const int n_fl = s_n_sc_flush_e;
                  if (n_fl > 0) {
                    const int sc_u4 = int(SC_BYTES_fn() >> 4);
                    const bool use_bulk_sc = ((SC_BYTES_fn() & 15) == 0) && (SC_BYTES_fn() <= 256);
                    const uint32_t sc_slot_off = uint32_t(G::kRetLsaOff + (2 * ewarp) * 256);
                    for (int fi = ewarp; fi < n_fl; fi += kTmaEpiWarps) {
                      const uint32_t wt = s_row_wt[s_sc_tk[fi]];
                      const int w = int(wt & 7u);
                      const int t = int(wt >> 7);
                      const uint4* const src_sc =
                          kRetFp6
                              ? reinterpret_cast<const uint4*>(a.ret_stage +
                                                               (size_t(w) * TCAP + t) * R_RET_fn() +
                                                               Q_BYTES_FP6_fn())
                              : (!kHasGin
                                     ? reinterpret_cast<const uint4*>(
                                           a.ret_stage + (size_t(w) * TCAP + t) * SC_BYTES_fn())
                                     : reinterpret_cast<const uint4*>(
                                           a.ret_stage + (size_t(w) * TCAP + t) * R_RET_fn() + H));
                      uint8_t* const dst_sc_bytes =
                          kRetFp6 ? (a.peer_lsa[w] + off_ret_in +
                                     (size_t(a.rank) * TCAP + t) * R_RET_fn() + Q_BYTES_FP6_fn())
                                  : (!kHasGin ? (a.peer_lsa[w] + off_ret_in + size_t(W) * TCAP * H +
                                                 (size_t(a.rank) * TCAP + t) * SC_BYTES_fn())
                                              : (a.peer_lsa[w] + off_ret_in +
                                                 (size_t(a.rank) * TCAP + t) * R_RET_fn() + H));
                      if (use_bulk_sc) {
                        if (lane == 0 && lsa_dma_fl > 0) {
                          asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        }
                        __syncwarp();
                        uint4* const s_sc = reinterpret_cast<uint4*>(dyn + sc_slot_off);
                        for (int j = lane; j < sc_u4; j += 32) {
                          s_sc[j] = __ldcg(src_sc + j);
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncwarp();
                        if (lane == 0) {
                          bulk_s2g_1d(dst_sc_bytes, sbase + sc_slot_off, uint32_t(SC_BYTES_fn()));
                          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                        }
                        if (lane < 16) lsa_dma_fl = 1;
                      } else {
                        uint4* const dst_sc = reinterpret_cast<uint4*>(dst_sc_bytes);
                        for (int j = lane; j < sc_u4; j += 32) {
                          st_cs_u4(dst_sc + j, __ldcg(src_sc + j));
                        }
                      }
                    }
                    asm volatile("barrier.sync 14, 96;" ::: "memory");
                  }
                }
              }
              if (is_last_ch && etid == 0) ++local_fc2_done;
            }
          }

          if (etid < 32 ||
              (has_lsa_peer_fn() && !p2p_stage_ret_fn() && q_row == 0 && lsa_dma_fl > 0)) {
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          if (etid == 0) s_local_fc2 = local_fc2_done;
        }
        __syncthreads();

        if (tid == 0) {
          if (has_lsa_peer_fn() && !p2p_stage_ret_fn())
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
            if (p2p_defer_ret_fn()) {
              fence_acq_rel_gpu();
              st_rel_gpu_i32(&a.ctrl->p1d_bar[1], epoch);
            } else if (p2p_stream_ret_fn()) {
              fence_acq_rel_gpu();
              if (atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[2], 1) == n_lsa_peers_fn()) {
                if (!kHasGin && a.record_ts) a.ctrl->ts[6] = gtime();
                st_rel_gpu_i32(lsa_ret_flag + a.rank, epoch);
              }
            } else {
              if (has_lsa_peer_fn()) {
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

      // ===========================================================================================
      // PHASE 4C: Deferred Bulk P2P Return (zero PCIe/HBM overlap with Phase 4B GEMM!)
      // ===========================================================================================
      if (p2p_defer_ret_fn()) {
        const int r_per_lsa = min(4, max(1, ncta / max(1, n_lsa_peers_fn())));
        const int n_ret_ctas = r_per_lsa * n_lsa_peers_fn();
        if (bid < n_ret_ctas) {
          const int p_idx = bid / r_per_lsa;
          const int sub_r = bid - p_idx * r_per_lsa;
          const int d = (a.rank + 1 + p_idx) % W;
          if (tid == 0) s_ok = wait_ge_i32(&a.ctrl->p1d_bar[1], epoch, false) ? 1 : 0;
          __syncthreads();
          if (s_ok) {
            const int n_ret = ld_acq_gpu_i32(&a.ctrl->g_ret_tail[d]);
            const int i0 = (sub_r * n_ret) / r_per_lsa;
            const int i1 = ((sub_r + 1) * n_ret) / r_per_lsa;
            if (i0 < i1) {
              const int n4_row = R_RET_fn() >> 4;
              const bool db_ret = (2 * size_t(R_RET_fn()) <= size_t(G::kWorkBytes));
              const int ret_warps =
                  max(1, min(kTmaTotalWarps,
                             int(size_t(G::kWorkBytes) /
                                 (db_ret ? (2 * size_t(R_RET_fn())) : size_t(R_RET_fn())))));
              const size_t w_base_off =
                  size_t(warp) * (db_ret ? (2 * size_t(R_RET_fn())) : size_t(R_RET_fn()));
              int b_slot = 0, b_fl = 0;
              if (warp < ret_warps) {
                for (int idx = i0 + warp; idx < i1; idx += ret_warps) {
                  const int t = int(__ldcg(a.ret_slot_of + size_t(d) * TCAP + idx));
                  const uint4* const src_row = reinterpret_cast<const uint4*>(
                      a.ret_stage + (size_t(d) * TCAP + t) * R_RET_fn());
                  if (db_ret) {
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
                  const size_t cur_off = w_base_off + (db_ret ? (size_t(b_slot) * R_RET_fn()) : 0u);
                  uint4* const s_row = reinterpret_cast<uint4*>(dyn + cur_off);
                  for (int j = lane; j < n4_row; j += 32) s_row[j] = __ldcg(src_row + j);
                  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                  __syncwarp();
                  if (lane == 0) {
                    if constexpr (kRetFp6) {
                      uint8_t* const dst_row =
                          a.peer_lsa[d] + off_ret_in + (size_t(a.rank) * TCAP + t) * R_RET_fn();
                      bulk_s2g_1d(dst_row, sbase + uint32_t(cur_off), uint32_t(R_RET_fn()));
                    } else {
                      uint8_t* const dst_q =
                          a.peer_lsa[d] + off_ret_in + (size_t(a.rank) * TCAP + t) * H;
                      uint8_t* const dst_sc = a.peer_lsa[d] + off_ret_in + size_t(W) * TCAP * H +
                                              (size_t(a.rank) * TCAP + t) * SC_BYTES_fn();
                      bulk_s2g_1d(dst_q, sbase + uint32_t(cur_off), uint32_t(H));
                      bulk_s2g_1d(dst_sc, sbase + uint32_t(cur_off + H), uint32_t(SC_BYTES_fn()));
                    }
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  }
                  b_fl = db_ret ? min(b_fl + 1, 2) : 1;
                  if (db_ret) b_slot ^= 1;
                }
              }
              if (b_fl > 0) {
                if (lane == 0) {
                  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                  asm volatile("fence.proxy.async.global;" ::: "memory");
                }
                __syncwarp();
              }
              fence_acq_rel_sys();
            }
          }
          __syncthreads();
          if (tid == 0) {
            if (atom_add_acq_rel_gpu(&a.ctrl->g_ret_head[d], 1) == r_per_lsa - 1) {
              if (s_ok) {
                fence_acq_rel_sys();
                int* pf = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.lsa_ret_flag);
                st_rel_sys_i32(pf + a.rank, epoch);
              }
              if (atom_add_acq_rel_gpu(&a.ctrl->p1d_bar[2], 1) == n_lsa_peers_fn() - 1) {
                if (s_ok && a.record_ts) a.ctrl->ts[6] = gtime();
                st_rel_gpu_i32(lsa_ret_flag + a.rank, epoch);
              }
            }
          }
          __syncthreads();
        }
      }
    }
  }

  // ===============================================================================================
  // PHASE 5: Progressive Flat-v Combine (384 threads/CTA!)
  // ===============================================================================================
  __syncthreads();
  const int comb_base = kHasGin ? n_gin_comm : 0;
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
    const int wc0 = (bid - comb_base) * wpc;
    const int wc1 = min(NW, wc0 + wpc);
    const int vpc = (NV + n_comb - 1) / n_comb;
    const int v0 = use_warp_comb ? (wc0 << 5) : ((bid - comb_base) * vpc);
    const int v1 = use_warp_comb ? (wc1 << 5) : min(NV, v0 + vpc);

    auto run_combine_pass = [&](unsigned peer_mask, bool read_prev_out, bool zero_local,
                                bool keep_out_l2) {
      const int tt0 = v0 / nvt;
      const int tt1 = (v1 - 1) / nvt + 1;
      constexpr int kCombMaxTok = 128;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      auto accum_i8x4 = [&](float* dst, uint32_t word, float sc_f) {
        dst[0] += sc_f * float(static_cast<int8_t>(word & 0xFFu));
        dst[1] += sc_f * float(static_cast<int8_t>((word >> 8) & 0xFFu));
        dst[2] += sc_f * float(static_cast<int8_t>((word >> 16) & 0xFFu));
        dst[3] += sc_f * float(static_cast<int8_t>((word >> 24) & 0xFFu));
      };
      for (int tbase = tt0; tbase < tt1; tbase += kCombMaxTok) {
        const int ntk = min(kCombMaxTok, tt1 - tbase);
        unsigned* const s_owners = reinterpret_cast<unsigned*>(dyn);
        uint16_t* const s_rslot = reinterpret_cast<uint16_t*>(s_owners + kCombMaxTok);
        for (int j = tid; j < ntk; j += kTmaThreads) {
          const int t = tbase + j;
          const int64_t* const ids = a.topk_ids + size_t(t) * TOPK;
          unsigned om = 0u;
          for (int k = 0; k < TOPK; ++k) {
            const int e = map_eid(a, ids[k], int64_t(W * EL));
            if (e >= 0) om |= 1u << (e / EL);
          }
          s_owners[j] = om;
          if constexpr (kHasGin) {
            const unsigned g_act = om & peer_mask & gin_mask;
            if (g_act != 0u) {
              for (int w = 0; w < W; ++w) {
                if ((g_act >> w) & 1u) {
                  s_rslot[j * kMaxWorld + w] = __ldcg(a.ret_slot_of + size_t(w) * TCAP + t);
                }
              }
            }
          }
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
                        "tma256 Phase 5 double buffer exceeds G::kWorkBytes");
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
                const int off_q = chk * 192;
                const int off_sc = chk * 16;
                uint32_t w_pack = 0u;
                int np = 0;
                for (int w = 0; w < W; ++w) {
                  if (!((rem_act >> w) & 1u)) continue;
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
                  const int rslot =
                      (kHasGin && ((gin_mask >> w) & 1u)) ? int(s_rslot[tj * kMaxWorld + w]) : t;
                  const uint8_t* const rrow = ret_in + (size_t(w) * TCAP + rslot) * R_RET_fn();
                  const uint4* const src4 =
                      (li < 12) ? (reinterpret_cast<const uint4*>(rrow + off_q) + li)
                                : reinterpret_cast<const uint4*>(rrow + Q_BYTES_FP6_fn() + off_sc);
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
                  const uint8_t* rbase;
                  const uint8_t* scbase;
                  if constexpr (!kHasGin) {
                    rbase = ret_in + (size_t(w) * TCAP + t) * H + off_q;
                    scbase = ret_in + size_t(W) * TCAP * H +
                             (size_t(w) * TCAP + t) * SC_BYTES_fn() + off_sc;
                  } else {
                    const int rslot = ((gin_mask >> w) & 1u) ? int(s_rslot[tj * kMaxWorld + w]) : t;
                    const uint8_t* const rrow = ret_in + (size_t(w) * TCAP + rslot) * R_RET_fn();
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
                  accum_i8x4(s + 0, q8.x, sc_f);
                  accum_i8x4(s + 4, q8.y, sc_f);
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
                  if constexpr (kRetFp6) {
                    const int sc_col_fp6 = hv >> 2;
                    const int blk64 = hv >> 3;
                    const int sub = hv & 7;
                    for (int w = 0; w < W; ++w) {
                      if (!((rem_act >> w) & 1u)) continue;
                      const int rslot = (kHasGin && ((gin_mask >> w) & 1u))
                                            ? int(s_rslot[tj * kMaxWorld + w])
                                            : t;
                      const uint8_t* const rrow = ret_in + (size_t(w) * TCAP + rslot) * R_RET_fn();
                      const uint8_t* const rblk = rrow + blk64 * 48;
                      const uint16_t sc_u16 = __ldcg(
                          reinterpret_cast<const uint16_t*>(rrow + Q_BYTES_FP6_fn()) + sc_col_fp6);
                      const uint32_t lo32 = __ldcg(reinterpret_cast<const uint32_t*>(rblk) + sub);
                      const uint16_t hi16 =
                          __ldcg(reinterpret_cast<const uint16_t*>(rblk + 32) + sub);
                      const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                      dequant_fp6_e2m3_8(lo32, hi16, sc_f, s);
                    }
                  } else {
                    const int sc_col = hv >> 3;
                    for (int w = 0; w < W; ++w) {
                      if (!((rem_act >> w) & 1u)) continue;
                      uint16_t sc_u16;
                      uint2 q8;
                      if constexpr (!kHasGin) {
                        sc_u16 = __ldcg(reinterpret_cast<const uint16_t*>(
                                            ret_in + size_t(W) * TCAP * H +
                                            (size_t(w) * TCAP + t) * SC_BYTES_fn()) +
                                        sc_col);
                        q8 = __ldcg(reinterpret_cast<const uint2*>(
                            ret_in + (size_t(w) * TCAP + t) * H + h8));
                      } else {
                        const int rslot =
                            ((gin_mask >> w) & 1u) ? int(s_rslot[tj * kMaxWorld + w]) : t;
                        const uint8_t* const rrow =
                            ret_in + (size_t(w) * TCAP + rslot) * R_RET_fn();
                        sc_u16 = __ldcg(reinterpret_cast<const uint16_t*>(rrow + H) + sc_col);
                        q8 = __ldcg(reinterpret_cast<const uint2*>(rrow + h8));
                      }
                      const float sc_f = __bfloat162float(__ushort_as_bfloat16(sc_u16));
                      accum_i8x4(s + 0, q8.x, sc_f);
                      accum_i8x4(s + 4, q8.y, sc_f);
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
              const int om_c = tune_ord_mode(a);
              const uint64_t comb_coal_ns =
                  (om_c == 3)
                      ? 0ull
                      : ((om_c == 4)
                             ? 4000ull
                             : ((om_c == 5)
                                    ? 2000ull
                                    : ((T >= 1024) ? 16000ull : ((T >= 512) ? 6000ull : 2000ull))));
              if (rdy != 0u) {
                if (t_first == 0ull)
                  t_first = now;
                else if (now - t_first >= comb_coal_ns)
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
    if (tid == 0 && __builtin_expect(a.record_ts != 0, 0))
      tma256_prof_max_rel(a.ctrl->prof, 15, a.ctrl->ts[0]);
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
      a.ctrl->p1d_bar[1] = 0;
      a.ctrl->p1d_bar[2] = 0;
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
        if (tid < W && tid != a.rank) {
          int* pf = reinterpret_cast<int*>(a.peer_lsa[tid] + a.off.lsa_exit_flag);
          st_rel_sys_i32(pf + a.rank, epoch);
        }
        if (tid < W && tid != a.rank) {
          int* mf = reinterpret_cast<int*>(a.sym_local + a.off.lsa_exit_flag);
          wait_ge_i32(mf + tid, epoch, true);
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
