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
// fused_ep_fast160.cuh: TileMode::kFast160 (9-Warp 288-Thread Zero-Scatter M=128, R=160 Pure-LSA
// EP)
//   Combines kLarge256's zero-scatter direct-cp.async X + 224-reg/thr 9-warp inline-epilogue
//   architecture with M=128, R=160 (100% 1-pass zero-spillover on qwen3 B=512, glm52 B=512, qwen3
//   B=256) and 100%-coalesced 512B/stage Producer cp.async SMEM sfa.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace fused_ep {

constexpr int kFastMathWarps = 8;
constexpr int kFastProdWarp = 8;
constexpr int kFastTotalWarps = 9;
constexpr int kFastThreads = kFastTotalWarps * 32;  // 288 threads/CTA, 1 CTA/SM -> 224 regs/thr!

template <ActDtype kAct>
struct FusedEpFast160Geo {
  static constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  static constexpr int kM = 128;
  static constexpr int kR = 160;
  static constexpr int kStages = kIsFp8 ? 2 : 3;
  static constexpr int kWRowBytes = kIsFp8 ? 128 : 64;
  static constexpr int kWTxBytes = kM * 64;  // 8192 B DRAM tx
  static constexpr int kXRowBytes = kIsFp8 ? 128 : 64;
  static constexpr int kWBytes = kM * kWRowBytes;            // 16384 (FP8) / 8192 (FP4)
  static constexpr int kXBytes = kR * kXRowBytes;            // 20480 (FP8) / 10240 (FP4)
  static constexpr int kStageBytes = kWBytes + kXBytes;      // 36864 (FP8) / 18432 (FP4)
  static constexpr int kRingsBytes = kStages * kStageBytes;  // 73728 (FP8) / 55296 (FP4)

  static constexpr int kSfbOff = kRingsBytes;
  static constexpr int kSfbBytes = 2 * kR * 16;  // 5120 B (2 x 4-stage slots x 160 rows x 16B)
  static constexpr int kMetaOff = kSfbOff + kSfbBytes;
  static constexpr int kMetaBytes = kR * 16;  // 2560 B (xptr[160] + xsptr[160])
  static constexpr int kSfaOff = kMetaOff + kMetaBytes;
  static constexpr int kSfaBytes = kStages * 512;  // 1024 (FP8) / 1536 (FP4)
  static constexpr int kWorkBytes =
      ((kSfaOff + kSfaBytes) + 255) & ~255;  // 82432 (FP8) / 64512 (FP4)

  // Aliased Epilogue region inside [0, kWorkBytes):
  //   FC1: 160 x 64 F32 = 40960 B
  //   FC2: 160 x 128 BF16 = 40960 B + meta (640+640+320+320 = 1920 B) = 42880 B <= 64512 B
  static constexpr int kEpiDBytes = kR * 256;               // 40960 B
  static constexpr int kEpiMetaOff = kEpiDBytes;            // 40960 B
  static constexpr int kEpiListOff = kEpiMetaOff + kR * 8;  // 42240 B

  static constexpr int kBarOff = kWorkBytes;           // 64 B (8 mbarriers)
  static constexpr int kScalOff = kBarOff + 64;        // 192 B (48 ints)
  static constexpr int kSmemBytes = kWorkBytes + 256;  // 82688 (FP8) / 64768 (FP4)
  static_assert(kSmemBytes <= 101376, "FusedEpFast160Geo SMEM exceeds SM120 99KB opt-in budget");
  static_assert(kEpiListOff + kR * 4 <= kWorkBytes,
                "FusedEpFast160Geo epilogue exceeds kWorkBytes");
};

template <ActDtype kAct>
__global__ void __launch_bounds__(kFastThreads, 1)
    fused_ep_fast160_kernel(const __grid_constant__ FusedEpArgs a) {
  using G = FusedEpFast160Geo<kAct>;
  constexpr bool kIsFp8 = (kAct == ActDtype::kFP8);
  extern __shared__ __align__(1024) uint8_t dyn[];
  const uint32_t sbase = smem_u32(dyn);
  const uint32_t wfull = sbase + G::kBarOff;
  const uint32_t wempty = wfull + 32;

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
  int& s_item = s_scal[9];
  int& s_n_send = s_scal[10];
  int& s_n_sc_flush = s_scal[11];
  int* const s_need_u = s_scal + 16;  // [kMaxWorld]

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = int(blockIdx.x);
  const int ncta = int(gridDim.x);
  const int W = a.W, EL = a.EL, H = a.H, I = a.I, T = a.T, TOPK = a.TOPK, TCAP = a.TCAP;
  const int MS = meta_ints(EL);
  const int MS_LSA = meta_ints_lsa(EL);
  const int act_stride = kIsFp8 ? H : (H >> 1);
  const int inter_stride = kIsFp8 ? I : (I >> 1);
  const int RX = int(kIsFp8 ? disp_row_bytes_fp8(H) : disp_row_bytes_fp4(H));
  const int SC_BYTES = int(ret_scale_bytes(H));
  const int MAX_R_DST = TCAP * TOPK;
  const int isw = inter_s_words(I);

  if (tid == 0) {
    prefetch_tmap(&a.w1_tmap);
    prefetch_tmap(&a.w2_tmap);
#pragma unroll
    for (int st = 0; st < G::kStages; ++st) {
      mbar_init(wfull + st * 8, 1 + 32);
      mbar_init(wempty + st * 8, kFastMathWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    s_epoch = a.ctrl->epoch + 1;
    s_err_entry = ld_acq_gpu_i32(&a.ctrl->err_count);
    if (bid == 0 && a.record_ts) a.ctrl->ts[0] = gtime();
  }
  __syncthreads();

  int* const meta_in = reinterpret_cast<int*>(a.sym_local + a.off.meta_in);
  uint2* const stab2_in = reinterpret_cast<uint2*>(a.sym_local + a.off.stab2_in);
  uint8_t* const disp_in = a.sym_local + a.off.disp_in;
  uint8_t* const ret_in = a.sym_local + a.off.ret_in;
  int* const lsa_meta_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_meta_flag);
  uint64_t* const lsa_disp_prog = reinterpret_cast<uint64_t*>(a.sym_local + a.off.lsa_disp_prog);
  int* const lsa_ret_flag = reinterpret_cast<int*>(a.sym_local + a.off.lsa_ret_flag);
  const int my_proto = proto_sig_v10(8, 0, int(kAct), H >> 8, TOPK, EL);
  const int epoch = s_epoch;
  const int gin_mhalf = (epoch & 1) * W * MS_LSA;
  const int64_t we64 = int64_t(W * EL);

  // ===============================================================================================
  // PHASE 1: Zero-grid.sync W tail CTAs build meta + stab2 + u_tok_map (pure LSA)
  // ===============================================================================================
  {
    const int d = ncta - 1 - bid;
    if (d >= 0 && d < W) {
      int* const s_el_cnt = reinterpret_cast<int*>(dyn);
      int* const s_u_cnt = s_el_cnt + kMaxEl;
      int* const s_el_cur = s_u_cnt + kMaxEl;
      int* const s_u_cur = s_el_cur + kMaxEl;
      int16_t* const s_ids = reinterpret_cast<int16_t*>(dyn + 4096);
      for (int u = tid; u < EL; u += kFastThreads) s_el_cnt[u] = s_u_cnt[u] = 0;
      __syncthreads();
      constexpr int kTileT0 = 288;
      for (int tbase = 0; tbase < T; tbase += kTileT0) {
        const int ntk = min(kTileT0, T - tbase);
        const int ntot = ntk * TOPK;
        const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
        for (int u = tid; u < ntot; u += kFastThreads) {
          const int64_t id = g_ids[u];
          s_ids[u] = static_cast<int16_t>(map_eid(a, id, we64));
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
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            const int e = er[k];
            if (e < 0) continue;
            if (e / EL == d) {
              const int loc = e - d * EL;
              atomic_add_smem_agg(s_el_cnt, loc);
              fs = min(fs, loc);
            }
          }
          if (fs < EL) atomic_add_smem_agg(s_u_cnt, fs);
        }
        __syncthreads();
      }
      int* const mo = (d == a.rank) ? (meta_in + gin_mhalf + size_t(a.rank) * MS)
                                    : (reinterpret_cast<int*>(a.peer_lsa[d] + a.off.meta_in) +
                                       gin_mhalf + size_t(a.rank) * MS);
      if (warp == 0) {
        int r_run = 0, u_run = 0;
        for (int base = 0; base < EL; base += 32) {
          const int el = base + lane;
          const int c = (el < EL) ? s_el_cnt[el] : 0;
          const int u = (el < EL) ? s_u_cnt[el] : 0;
          int ic = c, iu = u;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            const int yc = __shfl_up_sync(0xffffffffu, ic, o);
            const int yu = __shfl_up_sync(0xffffffffu, iu, o);
            if (lane >= o) {
              ic += yc;
              iu += yu;
            }
          }
          if (el < EL) {
            mo[el] = c;
            s_el_cur[el] = r_run + ic - c;
            s_u_cur[el] = u_run + iu - u;
          }
          r_run += __shfl_sync(0xffffffffu, ic, 31);
          u_run += __shfl_sync(0xffffffffu, iu, 31);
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
      uint2* const st_dst = (d == a.rank)
                                ? (stab2_in + size_t(a.rank) * MAX_R_DST)
                                : (reinterpret_cast<uint2*>(a.peer_lsa[d] + a.off.stab2_in) +
                                   size_t(a.rank) * MAX_R_DST);
      uint32_t* const s_w = reinterpret_cast<uint32_t*>(dyn + 12288);
      for (int tbase = 0; tbase < T; tbase += kTileT0) {
        const int ntk = min(kTileT0, T - tbase);
        const int ntot = ntk * TOPK;
        const int64_t* const g_ids = a.topk_ids + size_t(tbase) * TOPK;
        const uint32_t* const g_w =
            reinterpret_cast<const uint32_t*>(a.topk_w + size_t(tbase) * TOPK);
        for (int u = tid; u < ntot; u += kFastThreads) {
          const int64_t id = g_ids[u];
          s_ids[u] = static_cast<int16_t>(map_eid(a, id, we64));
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
          int fs = EL, hit_cnt = 0;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            const int e = er[k];
            if (e >= 0 && e / EL == d) {
              fs = min(fs, e - d * EL);
              ++hit_cnt;
            }
          }
          if (hit_cnt > 0) {
            const int u_idx = atomic_inc_smem_agg(s_u_cur, fs);
            if (d != a.rank) a.u_tok_map[size_t(d) * TCAP + u_idx] = uint16_t(t);
            const uint32_t u_field = (d == a.rank) ? uint32_t(t) : uint32_t(u_idx);
            const uint32_t meta = (uint32_t(t) << 19) | (u_field << 6) | uint32_t(hit_cnt);
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k) {
              const int e = er[k];
              if (e >= 0 && e / EL == d) {
                const int rpos = atomic_inc_smem_agg(s_el_cur, e - d * EL);
                st_dst[rpos] = make_uint2(meta, tw_p[k]);
              }
            }
          }
        }
        __syncthreads();
      }
      if (d == a.rank) {
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
          st_rel_gpu_i32(&a.ctrl->local_meta_flag, epoch);
          if (a.record_ts) a.ctrl->ts[1] = gtime();
        }
      } else {
        fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) {
          int* pf = reinterpret_cast<int*>(a.peer_lsa[d] + a.off.lsa_meta_flag);
          st_rel_sys_i32(pf + a.rank, epoch);
          st_rel_gpu_i32(&a.ctrl->route_ready[d], epoch);
        }
      }
      __syncthreads();
    }
  }

  // ===============================================================================================
  // PHASE 2: LSA Dispatch Pack CTAs (bid = 1 .. n_pack_ctas) -> push directly to peer disp_in!
  // ===============================================================================================
  const int n_rem = W - 1;
  const int p_per = (W <= 1) ? 0 : ((T >= 512) ? 4 : ((T >= 256) ? 3 : 2));
  const int n_pack_ctas = min(max(0, ncta - 1 - W), n_rem * p_per);
  if (bid >= 1 && bid < 1 + n_pack_ctas) {
    const int pack_idx = bid - 1;
    const int p_slot = pack_idx / p_per;
    const int sub_p = pack_idx - p_slot * p_per;
    const int d = (a.rank + 1 + p_slot) % W;
    if (tid == 0) s_ok = wait_ge_i32(&a.ctrl->route_ready[d], epoch, false) ? 1 : 0;
    __syncthreads();
    if (s_ok) {
      const int u_tot = a.ctrl->g_peer_u_tot[d];
      const int u_blk = (T >= 256) ? 64 : 32;
      const int n_act_u4 = int(act_stride >> 4);
      const int n_sf_u4 = int((H >> 5) >> 4);
      const int n_row_u4 = n_act_u4 + n_sf_u4;
      uint8_t* const dst_base = a.peer_lsa[d] + a.off.disp_in + size_t(a.rank) * TCAP * RX;
      for (int blk = sub_p; blk * u_blk < u_tot; blk += p_per) {
        const int u0 = blk * u_blk;
        const int u1 = min(u_tot, u0 + u_blk);
        for (int u = u0 + warp; u < u1; u += kFastTotalWarps) {
          const int t = int(a.u_tok_map[size_t(d) * TCAP + u]);
          const uint4* const src_a =
              reinterpret_cast<const uint4*>(a.x_act + size_t(t) * act_stride);
          const uint4* const src_s = reinterpret_cast<const uint4*>(a.x_sf + size_t(t) * (H >> 5));
          uint4* const dst_r = reinterpret_cast<uint4*>(dst_base + size_t(u) * RX);
          for (int q = lane; q < n_row_u4; q += 32) {
            const uint4 v = (q < n_act_u4) ? __ldg(src_a + q) : __ldg(src_s + (q - n_act_u4));
            st_cs_u4(dst_r + q, v);
          }
        }
        fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) {
          bool p_ok = true;
          if (p_per > 1 && blk > 0) p_ok = wait_ge_i32(&a.ctrl->disp_pack_prog[d], u0, false);
          if (p_ok) {
            uint64_t* pp = reinterpret_cast<uint64_t*>(a.peer_lsa[d] + a.off.lsa_disp_prog);
            st_rel_sys_u64(pp + a.rank, prog_val64(uint32_t(epoch), uint32_t(u1)));
            fence_acq_rel_sys();
            st_rel_gpu_i32(&a.ctrl->disp_pack_prog[d], u1);
            if (u1 >= u_tot && pack_idx == 0 && a.record_ts) a.ctrl->ts[2] = gtime();
          }
        }
        __syncthreads();
      }
    }
  }

  // ===============================================================================================
  // PHASE 3: Warp-Per-Peer Coalesced Map Builder (bid == 0) with kR = 160!
  // ===============================================================================================
  GinMap* const gmap = a.gmap;
  if (bid == 0) {
    if (tid == 0) {
      bool ok = true;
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
      if (ok) {
        for (int w = 0; w < W; ++w) {
          const int* mi = meta_in + gin_mhalf + size_t(w) * MS;
          if (__ldcg(mi + EL + 3) != my_proto || __ldcg(mi + EL + 1) > a.ret_cap) {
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
      if (tid == 0) {
        int k = 0;
        for (int step = 1; step < W; ++step)
          gmap->w_ord[k++] = static_cast<unsigned char>((a.rank + step) % W);
        gmap->w_ord[k++] = static_cast<unsigned char>(a.rank);
      }
      __syncthreads();
      int* const s_ne = reinterpret_cast<int*>(dyn);
      for (int el = tid; el < EL; el += kFastThreads) {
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
        const bool is_skewed = (act_el * 4 < EL * 3) || (max_nch * act_el > tot_nch * 2) ||
                               (max_ne > 3 * max(1, mean_ne));
        const int nblk1_m = (2 * I) / G::kM;
        if (lane == 0) {
          for (int e = 0; e < EL; ++e) gmap->ord[e] = static_cast<unsigned char>(e);
        }
        __syncwarp();
        int gsum = 0, rsum = 0;
        for (int base = 0; base < EL; base += 32) {
          const int pos = base + lane;
          int ng = 0, nr = 0;
          if (pos < EL) {
            const int el = int(gmap->ord[pos]);
            const int ne = s_ne[el];
            if (ne == 0) {
              gmap->nch[el] = 0;
              gmap->cs[el] = G::kR;
              gmap->cpi_p[el] = 1;
            } else {
              const int nch = (ne + G::kR - 1) / G::kR;
              int cpi_p = 1;
              if (nch > 1) {
                cpi_p =
                    (!is_skewed && act_el * nblk1_m >= 2 * ncta && nch <= 8) ? nch : min(nch, 4);
              }
              ng = (nch + cpi_p - 1) / cpi_p;
              nr = (ne + 7) & ~7;
              gmap->nch[el] = short(nch);
              gmap->cs[el] = static_cast<unsigned char>(G::kR);
              gmap->cpi_p[el] = static_cast<unsigned char>(cpi_p);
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
          if (pos < EL) {
            gmap->grp_prefix[pos + 1] = gsum + ig;
            gmap->row_prefix[pos + 1] = rsum + ir;
          }
          gsum += __shfl_sync(0xffffffffu, ig, 31);
          rsum += __shfl_sync(0xffffffffu, ir, 31);
        }
        __syncwarp();
        if (lane == 0) {
          gmap->grp_prefix[0] = 0;
          gmap->row_prefix[0] = 0;
          gmap->is_skewed = is_skewed ? 1 : 0;
          const int wave_g = max(1, (ncta + nblk1_m - 1) / nblk1_m);
          gmap->eff_lag = (a.lag > 0) ? a.lag : max(1, min(4, wave_g));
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

  // ===============================================================================================
  // PHASE 4: Zero-Scatter 9-Warp Persistent GEMM (M=128, R=160, cp.async X + SMEM sfa + Inline Epi)
  // ===============================================================================================
  if (s_ok) {
    const int nblk1 = (2 * I) / G::kM;
    const int nblk2 = H / G::kM;
    if (tid == 0) {
      const int tg = gmap->grp_prefix[EL];
      s_total_g = tg;
      s_lag = (tg > 0) ? max(1, min(gmap->eff_lag, tg)) : 1;
      s_total_items = tg * (nblk1 + nblk2);
      s_local_fc2 = 0;
    }
    __syncthreads();

    const int total_g = s_total_g;
    const int lag = s_lag;
    const int total_items = s_total_items;

    const int warp_m = warp >> 1;  // 0..3
    const int warp_n = warp & 1;   // 0..1
    const int g_l = lane >> 2;     // 0..7
    const int c_l = lane & 3;      // 0..3
    const int mi_l = lane >> 3;    // 0..3
    const int a_row = warp_m * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int b_row_0 = (lane & 7) + 8 * (mi_l >> 1);
    const uint32_t w_off0 =
        kIsFp8 ? (uint32_t(a_row * 128) + uint32_t(((lane >> 4) << 4) ^ ((a_row & 7) << 4)))
               : (uint32_t(a_row * 64) + uint32_t(((lane >> 4) << 4) ^ (((a_row >> 1) & 3) << 4)));
    const uint32_t x_off_base =
        kIsFp8
            ? (uint32_t(b_row_0 * 128) + uint32_t(((mi_l & 1) ^ (lane & 7)) << 4))
            : (uint32_t(b_row_0 * 64) + uint32_t(((mi_l & 1) << 4) ^ (((b_row_0 >> 1) & 3) << 4)));
    constexpr uint32_t kWBlkStride = 16u * G::kWRowBytes;
    constexpr uint32_t kXPairStride = 16u * G::kXRowBytes;
    const int sub0_sf = (warp_m << 2) | (lane & 1);
    const uint32_t sfa_off0 = uint32_t((g_l * 16 + (sub0_sf ^ ((g_l >> 1) * 4))) * 4);
    const uint32_t s_meta_u32 = sbase + uint32_t(G::kMetaOff);

    int cur_step = 0, cur_item_off = 0;
    uint32_t pstate = 0u;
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
        int qi = max(-127, min(127, __float2int_rn(v[b] * inv)));
        wd |= uint32_t(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * b);
      }
      return wd;
    };

    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    while (true) {
      if (tid == 0) s_item = atomicAdd(&a.ctrl->queue, 1);
      __syncthreads();
      const int item = s_item;
      if (item >= total_items) break;

      int is_l1 = 1, g = 0, rb = 0;
      while (cur_step < total_g + lag) {
        const int n1 = (cur_step < total_g) ? nblk1 : 0;
        const int p2 = cur_step - lag;
        const int n2 = (p2 >= 0 && p2 < total_g) ? nblk2 : 0;
        const int step_tot = n1 + n2;
        if (item < cur_item_off + step_tot) {
          const int rem = item - cur_item_off;
          is_l1 = (rem < n1) ? 1 : 0;
          g = is_l1 ? cur_step : p2;
          rb = is_l1 ? rem : (rem - n1);
          break;
        }
        cur_item_off += step_tot;
        ++cur_step;
      }
      int lo = 0, hi = EL - 1;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (gmap->grp_prefix[mid] <= g)
          lo = mid;
        else
          hi = mid - 1;
      }
      const int pos = lo;
      const int el = int(gmap->ord[pos]);
      const int gi = g - gmap->grp_prefix[pos];
      const int nch_e = int(gmap->nch[el]);
      const int cpi_p = int(gmap->cpi_p[el]);
      const int c0 = gi * cpi_p;
      const int c1 = min(nch_e, c0 + cpi_p);
      const int ne = gmap->ne[el];
      const int rbase = gmap->row_prefix[pos];
      const int K_dim = is_l1 ? H : I;
      const int N_dim = is_l1 ? (2 * I) : H;
      const int nst = K_dim >> 7;
      const int y_row = (is_l1 ? (el * (2 * I)) : (el * H)) + rb * G::kM;

      if (!is_l1) {
        if (tid == 0) {
          if (!wait_ge_i32(&a.grp_l1_done[g], nblk1, false)) {
            s_ok = 0;
            atomicCAS(&a.ctrl->err_code, 0, kErrL1Wait);
            atomicAdd(&a.ctrl->err_count, 1);
          }
        }
        __syncthreads();
        if (!s_ok) break;
      }

      for (int ch = c0; ch < c1; ++ch) {
        const int r0 = ch * G::kR;
        const int nrow = min(G::kR, ne - r0);
        const bool is_last_ch = (ch + 1 >= c1);

        // Resolve token pointers for this chunk directly from disp_in (FC1) or inter (FC2)!
        if (is_l1) {
          if (tid < W) s_need_u[tid] = 0;
          __syncthreads();
          if (tid < G::kR) {
            const int row = (tid < nrow) ? tid : 0;
            int w, i;
            token_src(gmap, el, r0 + row, W, w, i);
            const uint2 st2 = __ldcg(stab2_in + size_t(w) * MAX_R_DST + gmap->el_r_base[w][el] + i);
            const int u_idx = int((st2.x >> 6) & 0x1FFFu);
            const uint8_t* xp;
            const uint8_t* xsp;
            if (w == a.rank) {
              xp = a.x_act + size_t(u_idx) * act_stride;
              xsp = a.x_sf + size_t(u_idx) * (H >> 5);
            } else {
              const uint8_t* drow = disp_in + (size_t(w) * TCAP + u_idx) * RX;
              xp = drow;
              xsp = drow + act_stride;
              if (tid < nrow) atomicMax(&s_need_u[w], u_idx + 1);
            }
            reinterpret_cast<uint64_t*>(dyn + G::kMetaOff)[tid] = reinterpret_cast<uint64_t>(xp);
            reinterpret_cast<uint64_t*>(dyn + G::kMetaOff)[G::kR + tid] =
                reinterpret_cast<uint64_t>(xsp);
          }
          __syncthreads();
          if (tid == 0) {
            for (int w = 0; w < W; ++w) {
              if (w == a.rank) continue;
              const int need_u = s_need_u[w];
              if (need_u <= 0) continue;
              if (!wait_prog_u64_scope(lsa_disp_prog + w, uint32_t(epoch), uint32_t(need_u),
                                       true)) {
                s_ok = 0;
                atomicCAS(&a.ctrl->err_code, 0, kErrDispWait);
                atomicAdd(&a.ctrl->err_count, 1);
                break;
              }
            }
          }
          __syncthreads();
          if (!s_ok) break;
        } else {
          if (tid < G::kR) {
            const size_t r = size_t(rbase + r0 + ((tid < nrow) ? tid : 0));
            reinterpret_cast<uint64_t*>(dyn + G::kMetaOff)[tid] =
                reinterpret_cast<uint64_t>(a.inter + r * inter_stride);
            reinterpret_cast<uint64_t*>(dyn + G::kMetaOff)[G::kR + tid] =
                reinterpret_cast<uint64_t>(a.inter_s + r * isw);
          }
          __syncthreads();
        }

        // ---------------- K=128 Pipeline: TMA W + cp.async SMEM sfa + cp.async X & sfb
        // ----------------
        float acc[2][10][4];
        if (warp == kFastProdWarp) {
          const CUtensorMap* const wmap = is_l1 ? &a.w1_tmap : &a.w2_tmap;
          const uint32_t* const ws_el_p = is_l1 ? (a.w1_sfb + size_t(el) * a.w1s_stride_u32)
                                                : (a.w2_sfb + size_t(el) * a.w2s_stride_u32);
          const uint32_t* const sfa_base = ws_el_p + size_t(rb) * 128 + size_t(lane * 4);
          const uint64_t tma_hint = (!is_last_ch || c1 < nch_e) ? kTmaEvictNormal : kTmaEvictFirst;
          constexpr int kRowsPerIter = kIsFp8 ? 4 : 8;
          constexpr int kXIterMax = G::kR / kRowsPerIter;  // 40 (FP8) or 20 (FP4)
          const int xch = kIsFp8 ? (lane & 7) : (lane & 3);
          const int r_in = kIsFp8 ? (lane >> 3) : (lane >> 2);
          const int active_xiters = (nrow + kRowsPerIter - 1) / kRowsPerIter;
          const int xch_off = xch * 16;

          for (int st = 0; st < nst; ++st) {
            const uint32_t ws = pstate & 3u;
            const uint32_t wph = (pstate >> 2) & 1u;
            if (pstate & 8u) mbar_wait_sleep(wempty + ws * 8, wph ^ 1u);
            const uint32_t sb = sbase + ws * G::kStageBytes;
            const uint32_t fb = wfull + ws * 8;
            if (lane == 0) {
              mbar_expect_tx_arrive(fb, G::kWTxBytes);
              tma_load_2d(sb, wmap, st * G::kWRowBytes, y_row, fb, tma_hint);
            }
            if (a.scale_layout == 1) {
              const uint32_t sfa_s = sbase + uint32_t(G::kSfaOff + ws * 512);
              asm volatile(
                  "cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sfa_s + uint32_t(lane * 16)),
                  "l"(sfa_base + size_t(st) * N_dim));
            }
            if ((st & 3) == 0) {
              const uint32_t sfb_slot =
                  sbase + uint32_t(G::kSfbOff + (((st >> 2) & 1) * (G::kR * 16)));
              const size_t sfoff = size_t(st) * 4;
#pragma unroll
              for (int sr = 0; sr < 5; ++sr) {
                const int rr = sr * 32 + lane;
                const uint8_t* const xsp = reinterpret_cast<const uint8_t*>(
                    ld_shared_u64(s_meta_u32 + uint32_t((G::kR + rr) * 8)));
                asm volatile(
                    "cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sfb_slot + uint32_t(rr * 16)),
                    "l"(xsp + sfoff));
              }
            }
            const size_t koff = size_t(st) * G::kXRowBytes + size_t(xch_off);
            const uint32_t xdst_base = sb + G::kWBytes;
            for (int it = 0; it < active_xiters; ++it) {
              const int row = it * kRowsPerIter + r_in;
              if (row < nrow) {
                const uint8_t* const xp =
                    reinterpret_cast<const uint8_t*>(ld_shared_u64(s_meta_u32 + uint32_t(row * 8)));
                const int sw = kIsFp8 ? (xch ^ (row & 7)) : (xch ^ ((row >> 1) & 3));
                const uint32_t dst = xdst_base + uint32_t(row * G::kXRowBytes + sw * 16);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst),
                             "l"(xp + koff));
              }
            }
            cpasync_mbar_arrive_noinc(fb);
            const uint32_t nws = ws + 1u;
            pstate = (nws == uint32_t(G::kStages)) ? (((pstate & ~3u) ^ 4u) | 8u)
                                                   : ((pstate & ~3u) | nws);
          }
        } else {
          const uint32_t* sp0 = nullptr;
          const uint32_t* sp1 = nullptr;
          int sp_step = 16;
          if (a.scale_layout != 1) {
            const uint32_t* const ws_el = is_l1 ? (a.w1_sfb + size_t(el) * a.w1s_stride_u32)
                                                : (a.w2_sfb + size_t(el) * a.w2s_stride_u32);
            const int nb0 = rb * 8 + warp_m * 2;
            sp0 = ws_lane_ptr(ws_el, nb0 + 0, N_dim, nst, lane, a.scale_layout, sp_step);
            sp1 = ws_lane_ptr(ws_el, nb0 + 1, N_dim, nst, lane, a.scale_layout, sp_step);
          }
#pragma unroll
          for (int mb = 0; mb < 2; ++mb)
#pragma unroll
            for (int h = 0; h < 10; ++h)
              acc[mb][h][0] = acc[mb][h][1] = acc[mb][h][2] = acc[mb][h][3] = 0.f;

          const int row_split =
              (nrow <= 32) ? 16
                           : ((nrow <= 64) ? 32 : ((nrow <= 96) ? 48 : ((nrow <= 128) ? 64 : 80)));
          const int b_row_base = warp_n * row_split;
          const int wn_rows = max(0, min(row_split, nrow - b_row_base));
          const uint32_t x_off0 = x_off_base + uint32_t(b_row_base * G::kXRowBytes);

          auto run_kloop = [&](auto act_pairs_tag) {
            constexpr int kActP = decltype(act_pairs_tag)::value;
            constexpr int kActH = kActP * 2;
            const bool use_smem_sfa = (a.scale_layout == 1);
            for (int st = 0; st < nst; ++st) {
              const uint32_t ws = pstate & 3u;
              const uint32_t wph = (pstate >> 2) & 1u;
              if constexpr (kActP > 0) {
                mbar_wait_sleep(wfull + ws * 8, wph);
                uint32_t sfa0, sfa1;
                if (use_smem_sfa) {
                  const uint32_t sfa_b = sbase + uint32_t(G::kSfaOff + ws * 512);
                  sfa0 = ld_shared_u32(sfa_b + sfa_off0);
                  sfa1 = ld_shared_u32(sfa_b + (sfa_off0 ^ 8u));
                } else {
                  sfa0 = __ldg(sp0 + st * sp_step);
                  sfa1 = __ldg(sp1 + st * sp_step);
                }
                const uint32_t sb = sbase + ws * G::kStageBytes;
                const uint32_t wb0 = sb + w_off0;
                const uint32_t xb0 = sb + G::kWBytes + x_off0;
                const uint32_t sfb_b =
                    sbase + uint32_t(G::kSfbOff + (((st >> 2) & 1) * (G::kR * 16)) +
                                     ((st & 3) << 2) + (b_row_base + g_l) * 16);
                uint32_t br[2][4];
                uint32_t af0[4], af1[4];
                ldsm_b16x4(br[0], xb0);
                uint32_t sfb[kActH];
#pragma unroll
                for (int h = 0; h < kActH; ++h) sfb[h] = ld_shared_u32(sfb_b + uint32_t(h * 128));
                if constexpr (!kIsFp8) {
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
                } else {
                  ldsm_b4x16_p64(af0, wb0);
#pragma unroll
                  for (int u = 0; u < 4; ++u) {
                    const uint16_t sel = uint16_t(u);
                    ldsm_b4x16_p64(af1, (wb0 + kWBlkStride) ^ uint32_t(u << 5));
                    af0[0] <<= 2;
                    af0[1] <<= 2;
                    af0[2] <<= 2;
                    af0[3] <<= 2;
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
                      if (pp + 1 == kActP) {
                        if (u + 1 < 4) {
                          ldsm_b4x16_p64(af0, wb0 ^ uint32_t((u + 1) << 5));
                        } else {
                          __syncwarp();
                          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                          if (lane == 0) mbar_arrive(wempty + ws * 8);
                        }
                      }
                      mma_w4a8(acc[1][h], af1, br[bp][0], br[bp][1], sfa1, sel, sfb[h], sel);
                      mma_w4a8(acc[1][h + 1], af1, br[bp][2], br[bp][3], sfa1, sel, sfb[h + 1],
                               sel);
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
          else if (wn_rows <= 64)
            run_kloop(std::integral_constant<int, 4>{});
          else
            run_kloop(std::integral_constant<int, 5>{});
        }
        __syncthreads();

        // ---------------- Inline Epilogue (ALL 288 threads, reusing SMEM [0, kWorkBytes))
        // ----------------
        if (is_l1) {
          if (warp < kFastMathWarps) {
            const int row_split =
                (nrow <= 32)
                    ? 16
                    : ((nrow <= 64) ? 32 : ((nrow <= 96) ? 48 : ((nrow <= 128) ? 64 : 80)));
            const int b_row_base = warp_n * row_split;
            const int wn_rows = max(0, min(row_split, nrow - b_row_base));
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
                    const int tk = b_row_base + th * 8 + 2 * c_l + h;
                    const int col_sw = col ^ (((tk >> 1) & 3) << 3);
                    st_shared_f32(sbase + uint32_t((tk * 64 + col_sw) * 4),
                                  gate / (1.f + __expf(-gate)) * up);
                  }
                }
              }
            }
          }
          __syncthreads();
          // 288 threads quantize nrow * 2 groups of 32 floats -> a.inter + a.inter_s (row-major!)
          const int ngrp = nrow * 2;
          for (int gidx = tid; gidx < ngrp; gidx += kFastThreads) {
            const int tk = gidx >> 1;
            const int gi = gidx & 1;
            const int sw = ((tk >> 1) & 3) << 3;
            const uint32_t row_base = sbase + uint32_t(tk * 64 * 4);
            const size_t r = size_t(rbase + r0 + tk);
            const int grp = rb * 2 + gi;
            float amax = 0.f;
            bool has_nan = false;
#pragma unroll
            for (int q32 = 0; q32 < 32; ++q32) {
              const float fv = ld_shared_f32(row_base + uint32_t(((gi * 32 + q32) ^ sw) * 4));
              if (fv != fv) has_nan = true;
              amax = fmaxf(amax, fabsf(fv));
            }
            if constexpr (!kIsFp8) {
              constexpr float kRcp6 = 0.1666666716337204f;
              int e = 0;
              if (has_nan)
                e = 254;
              else if (amax > 0.f) {
                const int bits = __float_as_int(mul_rn_ieee(amax, kRcp6));
                e = max(0, min(254, ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0)));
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
                      "{\n .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n mov.b32 %0, {t, "
                      "0, 0, 0};\n}\n"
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
              constexpr float kRcp448 = 0.0022321429569274187f;
              int e = 0;
              if (has_nan)
                e = 254;
              else if (amax > 0.f) {
                const int bits = __float_as_int(mul_rn_ieee(amax, kRcp448));
                e = max(0, min(254, ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0)));
              }
              const float inv = __int_as_float((254 - e) << 23);
              uint4* const dst_i = reinterpret_cast<uint4*>(a.inter + r * inter_stride + grp * 32);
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
                      "{\n .reg .b16 h0, h1;\n cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n "
                      "cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n mov.b32 %0, {h0, h1};\n}\n"
                      : "=r"(q4[ww])
                      : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
                }
                dst_i[hh] = make_uint4(q4[0], q4[1], q4[2], q4[3]);
              }
              reinterpret_cast<uint8_t*>(a.inter_s + r * isw)[grp] = uint8_t(e);
            }
          }
          __syncthreads();
          if (is_last_ch && tid == 0) {
            fence_acq_rel_gpu();
            atomicAdd(&a.grp_l1_done[g], 1);
            if (a.record_ts) a.ctrl->ts[10] = gtime();
          }
        } else {
          // FC2 Epilogue: BF16 transpose -> local_fold + in-place 128B bulk_s2g_1d TMA BAR1 return!
          uint32_t* const s_row_wt = reinterpret_cast<uint32_t*>(dyn + G::kEpiMetaOff);
          float* const s_row_wk = reinterpret_cast<float*>(dyn + G::kEpiMetaOff + G::kR * 4);
          uint16_t* const s_send_list = reinterpret_cast<uint16_t*>(dyn + G::kEpiListOff);
          uint16_t* const s_sc_flush = s_send_list + G::kR;

          if (warp < kFastMathWarps) {
            const int row_split =
                (nrow <= 32)
                    ? 16
                    : ((nrow <= 64) ? 32 : ((nrow <= 96) ? 48 : ((nrow <= 128) ? 64 : 80)));
            const int b_row_base = warp_n * row_split;
            const int wn_rows = max(0, min(row_split, nrow - b_row_base));
            const bool odd_g = (g_l & 1) != 0;
            const int sub = g_l >> 1;
#pragma unroll
            for (int mb = 0; mb < 2; ++mb) {
              const int chunk_lo = (warp_m * 2 + mb) * 2;
              const int chunk_hi = chunk_lo + 1;
#pragma unroll
              for (int th = 0; th < 10; ++th) {
                if (th * 8 < wn_rows) {
                  const int row = b_row_base + th * 8 + 2 * c_l + (odd_g ? 1 : 0);
                  const int sw = (row >> 1) & 3;
                  {
                    const float a0 = acc[mb][th][0], a1 = acc[mb][th][1];
                    const float mate = __shfl_xor_sync(0xffffffffu, odd_g ? a0 : a1, 4);
                    const __nv_bfloat162 b2 =
                        __floats2bfloat162_rn(odd_g ? mate : a0, odd_g ? a1 : mate);
                    st_shared_u32_tma(
                        sbase + uint32_t(row * 256 + ((chunk_lo ^ sw) << 4) + (sub << 2)),
                        *reinterpret_cast<const uint32_t*>(&b2));
                  }
                  {
                    const float a0 = acc[mb][th][2], a1 = acc[mb][th][3];
                    const float mate = __shfl_xor_sync(0xffffffffu, odd_g ? a0 : a1, 4);
                    const __nv_bfloat162 b2 =
                        __floats2bfloat162_rn(odd_g ? mate : a0, odd_g ? a1 : mate);
                    st_shared_u32_tma(
                        sbase + uint32_t(row * 256 + ((chunk_hi ^ sw) << 4) + (sub << 2)),
                        *reinterpret_cast<const uint32_t*>(&b2));
                  }
                }
              }
            }
          } else {
            if (lane == 0) {
              s_n_send = 0;
              s_n_sc_flush = 0;
            }
            for (int tk = lane; tk < nrow; tk += 32) {
              int w, i;
              token_src(gmap, el, r0 + tk, W, w, i);
              const uint2 st2 =
                  __ldcg(stab2_in + size_t(w) * MAX_R_DST + gmap->el_r_base[w][el] + i);
              s_row_wt[tk] = (((st2.x >> 19) & 0x1FFFu) << 7) | ((st2.x & 0xFu) << 3) | uint32_t(w);
              s_row_wk[tk] = __uint_as_float(st2.y) * a.routed_scale;
            }
          }
          __syncthreads();

          const int r_tid = tid >> 3;  // 0..35 (36 rows in parallel across 288 threads!)
          const int q_row = tid & 7;   // 0..7
          const unsigned half_mask = 0xFu << (lane & ~3);
          const unsigned grp_mask = 0xFFu << (lane & ~7);

          auto quant_to_smem_and_sc = [&](int tk, int w, int t_orig, float4 v0, float4 v1,
                                          float4 v2, float4 v3) {
            float amax = 0.f;
            amax = f4_amax(v0, amax);
            amax = f4_amax(v1, amax);
            amax = f4_amax(v2, amax);
            amax = f4_amax(v3, amax);
            amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 2));
            __nv_bfloat16 sc_b = __float2bfloat16_rn(amax * (1.f / 127.f));
            if (isfinite(amax) && __bfloat162float(sc_b) * 127.f < amax)
              sc_b = __ushort_as_bfloat16(uint16_t(__bfloat16_as_ushort(sc_b) + 1u));
            const float sc_f = __bfloat162float(sc_b);
            const float inv = (sc_f > 0.f) ? (1.f / sc_f) : 0.f;
            *reinterpret_cast<uint4*>(dyn + tk * 256 + q_row * 16) =
                make_uint4(pack_f4(v0, inv), pack_f4(v1, inv), pack_f4(v2, inv), pack_f4(v3, inv));
            const uint16_t sc_u16 = __bfloat16_as_ushort(sc_b);
            const uint16_t sc1 = uint16_t(__shfl_xor_sync(grp_mask, uint32_t(sc_u16), 4));
            if (q_row == 0) {
              uint32_t* const rsc = reinterpret_cast<uint32_t*>(
                                        a.ret_stage + (size_t(w) * TCAP + t_orig) * SC_BYTES) +
                                    rb;
              st_cg_u32(rsc, uint32_t(sc_u16) | (uint32_t(sc1) << 16));
              int* const fsc = a.fcnt_sc + size_t(w) * TCAP + t_orig;
              if (atom_add_acq_rel_gpu(fsc, 1) == nblk2 - 1) {
                st_cg_u32(reinterpret_cast<uint32_t*>(fsc), 0u);
                s_sc_flush[atomicAdd(&s_n_sc_flush, 1)] = uint16_t(tk);
              }
            }
          };

          for (int tk = r_tid; tk < nrow; tk += 36) {
            const uint32_t wt = s_row_wt[tk];
            const int w = int(wt & 7u), hit_cnt = int((wt >> 3) & 15u), t_orig = int(wt >> 7);
            const float wk = s_row_wk[tk];
            const int sw = (tk >> 1) & 3;
            const uint32_t row_off = sbase + uint32_t(tk * 256);
            const uint4 u0 = ld_shared_u32x4(row_off + uint32_t(((2 * q_row) ^ sw) << 4));
            const uint4 u1 = ld_shared_u32x4(row_off + uint32_t(((2 * q_row + 1) ^ sw) << 4));
            float4 v0, v1, v2, v3;
            unpack_bf16x8_w(u0, wk, v0, v1);
            unpack_bf16x8_w(u1, wk, v2, v3);
            if (w == a.rank) {
              const uint4 b0 = pack_bf16x8(v0, v1), b1 = pack_bf16x8(v2, v3);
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
              if (q_row == 0) s_send_list[atomicAdd(&s_n_send, 1)] = uint16_t(tk);
            } else {
              const uint4 b0 = pack_bf16x8(v0, v1), b1 = pack_bf16x8(v2, v3);
              uint4* const lf = reinterpret_cast<uint4*>(
                  a.local_fold + (size_t(w) * TCAP + t_orig) * H + rb * G::kM + q_row * 16);
              red_add_bf16x8(lf, b0);
              red_add_bf16x8(lf + 1, b1);
            }
          }
          fence_acq_rel_gpu();
          __syncthreads();

          if (tid < nrow) {
            const uint32_t wt = s_row_wt[tid];
            const int w = int(wt & 7u), hit_cnt = int((wt >> 3) & 15u);
            if (w != a.rank && hit_cnt > 1) {
              const int t_orig = int(wt >> 7);
              int* const fc = a.fcnt + (size_t(w) * TCAP + t_orig) * nblk2 + rb;
              if (atom_add_acq_rel_gpu(fc, 1) + 1 == hit_cnt) {
                st_cg_u32(reinterpret_cast<uint32_t*>(fc), 0u);
                s_send_list[atomicAdd(&s_n_send, 1)] = uint16_t(tid | 0x100u);
              }
            }
          }
          __syncthreads();

          const int n_send = s_n_send;
          for (int si = r_tid; si < n_send; si += 36) {
            const uint16_t ent = s_send_list[si];
            if (ent & 0x100u) {
              const int tk = int(ent & 0xFFu);
              const uint32_t wt = s_row_wt[tk];
              const int w = int(wt & 7u), t_orig = int(wt >> 7);
              uint4* const lf = reinterpret_cast<uint4*>(
                  a.local_fold + (size_t(w) * TCAP + t_orig) * H + rb * G::kM + q_row * 16);
              const uint4 r0_f = __ldcg(lf), r1_f = __ldcg(lf + 1);
              st_cs_u4(lf, make_uint4(0u, 0u, 0u, 0u));
              st_cs_u4(lf + 1, make_uint4(0u, 0u, 0u, 0u));
              float4 v0, v1, v2, v3;
              unpack_bf16x8_w(r0_f, 1.f, v0, v1);
              unpack_bf16x8_w(r1_f, 1.f, v2, v3);
              quant_to_smem_and_sc(tk, w, t_orig, v0, v1, v2, v3);
            }
          }
          fence_acq_rel_gpu();
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncthreads();

          if (tid == 0) {
            for (int si = 0; si < n_send; ++si) {
              const int tk = int(s_send_list[si] & 0xFFu);
              const uint32_t wt = s_row_wt[tk];
              const int dst_w = int(wt & 7u), t_orig = int(wt >> 7);
              uint8_t* const dst_g = a.peer_lsa[dst_w] + a.off.ret_in +
                                     (size_t(a.rank) * TCAP + t_orig) * H + rb * G::kM;
              bulk_s2g_1d(dst_g, sbase + uint32_t(tk * 256), uint32_t(G::kM));
            }
            if (n_send > 0) {
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else if (warp >= 1) {
            const int n_fl = s_n_sc_flush;
            const int sc_u4 = int(SC_BYTES >> 4);
            for (int fi = warp - 1; fi < n_fl; fi += kFastTotalWarps - 1) {
              const uint32_t wt = s_row_wt[s_sc_flush[fi]];
              const int w = int(wt & 7u), t_orig = int(wt >> 7);
              if (lane < sc_u4) {
                const uint4* const src_sc = reinterpret_cast<const uint4*>(
                    a.ret_stage + (size_t(w) * TCAP + t_orig) * SC_BYTES);
                uint4* const dst_sc =
                    reinterpret_cast<uint4*>(a.peer_lsa[w] + a.off.ret_in + size_t(W) * TCAP * H +
                                             (size_t(a.rank) * TCAP + t_orig) * SC_BYTES);
                st_cs_u4(dst_sc + lane, __ldcg(src_sc + lane));
              }
            }
          }
          __syncthreads();
          if (is_last_ch && tid == 0) ++local_fc2_done;
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
      }
      if (!s_ok) break;
    }

    if (tid == 0) {
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");
      s_local_fc2 = local_fc2_done;
    }
    __syncthreads();
    if (tid == 0) {
      fence_acq_rel_sys();
      const int n_fc2_total = s_total_g * nblk2;
      bool is_last_fc2 =
          (n_fc2_total == 0)
              ? (bid == 0)
              : (s_local_fc2 > 0 &&
                 atom_add_acq_rel_gpu(&a.ctrl->l2_done, s_local_fc2) + s_local_fc2 == n_fc2_total);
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

  // ===============================================================================================
  // PHASE 5: Progressive Flat-v Combine (288 threads/CTA, 1 folded row/peer!)
  // ===============================================================================================
  __syncwarp(0xffffffffu);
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
    constexpr int kCombMaxTok = 128;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int tbase = tt0; tbase < tt1; tbase += kCombMaxTok) {
      const int ntk = min(kCombMaxTok, tt1 - tbase);
      unsigned* const s_owners = reinterpret_cast<unsigned*>(dyn);
      for (int j = tid; j < ntk; j += kFastThreads) {
        const int64_t* const ids = a.topk_ids + size_t(tbase + j) * TOPK;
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
        int t = v / nvt, hv = v - t * nvt;
        for (; v < cv1; v += kFastThreads) {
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
                const uint8_t* const rrow = ret_in + (size_t(w) * TCAP + t) * H;
                const uint16_t* const rsc = reinterpret_cast<const uint16_t*>(
                    ret_in + size_t(W) * TCAP * H + (size_t(w) * TCAP + t) * SC_BYTES);
                const float sc_f = __bfloat162float(__ushort_as_bfloat16(__ldcg(rsc + sc_col)));
                const uint2 q8 = __ldcg(reinterpret_cast<const uint2*>(rrow + h8));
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
          hv += kFastThreads;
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
          int t = vz / nvt, hv = vz - t * nvt;
          for (; vz < cv1; vz += kFastThreads) {
            if ((s_owners[t - tbase] >> a.rank) & 1u)
              st_cs_u4(reinterpret_cast<uint4*>(a.local_fold + (size_t(a.rank) * TCAP + t) * H +
                                                (hv << 3)),
                       z4);
            hv += kFastThreads;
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

  if (did_early && v0 < v1) run_combine_pass(early_mask, false, true, true);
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
    if (did_early)
      run_combine_pass(full_mask & ~early_mask, true, false, false);
    else
      run_combine_pass(full_mask, false, true, false);
  }
  __syncthreads();

  // ===============================================================================================
  // PHASE 6: Reset + LSA Exit Barrier
  // ===============================================================================================
  if (tid == 0) {
    fence_acq_rel_gpu();
    s_ok = (atomicAdd(&a.ctrl->exit_bar, 1) == ncta - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_ok) {
    const bool gmap_ok = (a.ctrl->gmap_ready == epoch && a.ctrl->gmap_err != epoch);
    const int tg_reset = gmap_ok ? a.gmap->grp_prefix[EL] : 0;
    for (int i = tid; i < tg_reset; i += kFastThreads) a.grp_l1_done[i] = 0;
    if (tid < W) {
      a.ctrl->g_ret_head[tid] = 0;
      a.ctrl->g_ret_tail[tid] = 0;
      a.ctrl->lsa_ret_done[tid] = 0;
      a.ctrl->disp_pack_prog[tid] = 0;
    }
    if (tid == 0) {
      a.ctrl->queue = 0;
      a.ctrl->scat_q = 0;
      a.ctrl->l2_done = 0;
      a.ctrl->exit_bar = 0;
      if (a.record_ts) a.ctrl->ts[7] = gtime();
    }
    __syncthreads();
    if (tid == 0) s_ok = (ld_acq_gpu_i32(&a.ctrl->err_count) != s_err_entry) ? 2 : 1;
    __syncthreads();
    if (W > 1 && s_ok == 1) {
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
          if (w != a.rank && !wait_ge_i32(my_ef + w, epoch, true)) {
            atomicCAS(&a.ctrl->err_code, 0, kErrExitWait);
            atomicAdd(&a.ctrl->err_count, 1);
          }
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      a.ctrl->epoch = epoch;
      if (a.record_ts) a.ctrl->ts[8] = gtime();
      fence_acq_rel_gpu();
    }
  }
}

}  // namespace fused_ep
