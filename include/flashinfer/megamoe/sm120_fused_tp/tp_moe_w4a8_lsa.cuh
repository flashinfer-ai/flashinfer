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
// SM120 W4A8 (MXFP8 activation x MXFP4 weight) tensor-parallel (TP) MoE fast-path over PCIe P2P:
// one persistent cooperative kernel per rank.
//
// Cross-epoch safety invariant (I1):
//   Every rank synchronizes all peers at Phase 4 of every epoch: via rs_flag[rank][w] >= epoch
//   in standard RS mode (s_use_ll_rs == 0, including T == 0), or via epoch-tagged ll_rs words
//   from every peer in LL RS modes (s_use_ll_rs == 1 with 31-bit tag ep32_rs, or s_use_ll_rs == 2
//   with 16-bit tag ep16_rs). That all-to-all exchange bounds inter-rank skew to at most one epoch:
//     - rs, ll_rs, route, and ll_route are double-buffered by (epoch & 1), so epochs e and e+1 are
//     disjoint.
//     - ag (written only after the Phase 4 combine wait) and pool/list/sh_flag (consumed before
//       Phase 4 release) are safely single-buffered.
//   In DP LL route mode (T <= 32), route headers carry a 32-bit epoch tag ep32 while payload words
//   carry a non-zero 16-bit tag make_ep16(epoch) and are scrubbed to 0ull upon consumption.
//   In LL RS modes 1 and 2, every consumed local ll_rs word is scrubbed to 0ull via
//   st_relaxed_gpu_u64, preventing false tag matches across epoch wrap-around.
//
// v3 upgrades over v2/dev_64col:
//   1. replicated_input=1 fast-path (Pure TP4): zero stage() copy, zero Phase 1 (route AG),
//      zero Phase 2 (token AG); reads caller x / x_sf / topk_ids / topk_w directly, builds
//      L2-resident gmap on 1 CTA, and streams BF16 partials via 1-stage Direct Broadcast
//      All-Reduce (T <= TCAP, low-latency 1 PCIe hop) or 2-stage RS+AG All-Reduce (T > TCAP or
//      bandwidth-bound large T, 2x less PCIe bytes).
//   2. Optional Fused TP Shared Expert (MXFP4 or native SM120 block-scaled FP8 E4M3 via
//      mma.sync...m16n8k32...e4m3.e4m3.f32.ue8m0) scheduled inside the persistent work queue
//      and accumulated straight into a.acc / a.part before the single All-Reduce / RS.
//   3. DP-input (replicated_input=0) LL fence-free 64-bit epoch-tagged route exchange for
//      per-rank T <= 32 (no __threadfence_system() or separate route_flag round-trip),
//      route-push-first + token-push-first on dedicated control/worker CTAs, and warp-uniform
//      early-exit t=0 L2 prefetch that stops immediately once gmap is ready.
//   4. L2-resident global Map (lifting kMaxE = 384 -> 1024; 8 KiB read-only SMEM cache of
//      tiles_prefix/ne, plus 6 KiB SMEM cnt cache on width<=16 for W*E<=1536),
//      O(T*K) single-pass atomic slot assignment (replacing O(T^2*K) Phase 2 scan), SMEM stamps
//      s_st[16] (freeing ~32 regs/thread), and zero-spill (STACK:0 LOCAL:0) K256 item_gemm
//      schedules across all 6 (width, nb2) instantiations with in-place quad_transpose.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tpmoe {

constexpr int kWarps = 8;
constexpr int kRowsPerItem = kWarps * 16;  // FC1: 128 weight rows per work item at split 1
constexpr int kTile = 8;
constexpr int kPfBytes = 8192;
constexpr int kPfAhead = 128;
constexpr int kMaxWorld = 8;
constexpr int kMaxE = 1024;  // L2-resident global Map (0 B in SMEM)
constexpr int kMaxTopk = 8;
constexpr int kMaxTokens = 8192;  // list entries carry t * 8 + k in 16 bits
constexpr int kLlMaxT = 32;       // per-rank T threshold for LL fence-free 64-bit route exchange
constexpr int kLlXMaxT = 0;       // disabled in p0416+: route-first local-first 16B bulk token push
constexpr int kLlRsMaxT = 16;     // max_tw threshold for LL fence-free 64-bit RS exchange
constexpr uint64_t kSpinNs = 30000000000ull;
constexpr unsigned long long kEp48Mask = (1ull << 48) - 1;

// Strict lossless return codec (no FP6 in SM120 Fused-TP)
enum ReturnCodec : int {
  kLosslessBf16 = 0,
  kLosslessInt8 = 1,
};

__host__ __device__ constexpr size_t pool_row_bytes(int H) {
  return size_t(H) + ((size_t(H) / 32 + 15) & ~size_t(15));
}
__host__ __device__ constexpr int inter_s_words(int I) { return (((I + 127) / 128) + 3) & ~3; }
__host__ __device__ constexpr int ll_route_tok_words(int TOPK) { return TOPK; }
__host__ __device__ constexpr int ll_route_stride(int TCAP, int TOPK) {
  const int ll_cap = TCAP < kLlMaxT ? TCAP : kLlMaxT;
  return 1 + ll_cap * ll_route_tok_words(TOPK);
}

constexpr int kErrDispatchWait = 1, kErrL1Wait = 2, kErrCombineWait = 3, kErrRouteWait = 4,
              kErrL2Wait = 5, kErrMapWait = 6, kErrAgWait = 7, kErrShWait = 8;
constexpr int kCtrDispatch = 0, kCtrQueue = 1, kCtrL2Done = 2, kCtrErr = 3, kCtrExit = 4,
              kCtrEpoch = 5, kCtrCalls = 6, kCtrRsDone = 8, kCtrErrCount = 9, kCtrMapReady = 10,
              kCtrMapErr = 11, kCtrL1Sh = 12, kCtrRouteSent = 13, kCtrL1 = 16;
constexpr int kCtrInts = kCtrL1 + kMaxE;

// L2-resident global metadata built once per call by CTA is_ctrl (0 B in __shared__)
struct Map {
  int cnt[kMaxWorld][kMaxE];     // DP mode: tokens of source w routed to expert e
  int ne[kMaxE];                 // total tokens routed to expert e
  int tiles_prefix[kMaxE + 1];   // global tile prefix over experts 0..E
  int tok_prefix[kMaxE + 1];     // replicated mode: compact token-list prefix into rep_tok
  int tw[kMaxWorld];             // DP mode: token count T_w per source rank
  int tw_prefix[kMaxWorld + 1];  // DP mode: prefix sum of tw[w]
  int slot_cnt[kMaxE];           // O(1) atomic slot counter (zeroed by last exiting CTA)
  int max_tw;                    // DP mode: max_w(tw[w]) for collective ll_rs gating
  int min_tw;                    // DP mode: min_w(tw[w]) for collective ll_rs T=0 safety gate
};

struct Peers {
  uint8_t* pool[kMaxWorld];                 // [W][TCAP] rows of pool_row_bytes(H)
  unsigned long long* list[kMaxWorld];      // [E][W][TCAP] {ep48 << 16 | t*8 + k}
  unsigned long long* sh_flag[kMaxWorld];   // [W][TCAP] ep48 token arrival for DP fused shared exp
  int* route[kMaxWorld];                    // [2][W][1 + TCAP * (2*TOPK + 1)] bulk route buffer
  unsigned long long* ll_route[kMaxWorld];  // [2][W][ll_route_stride] LL tagged route words + hdr
  int* route_flag[kMaxWorld];               // [W] epoch (legacy slot, unused by LL/hdr protocol)
  __nv_bfloat16* rs[kMaxWorld];             // [2][W][TCAP][H] double-buffered partial rows
  int* rs_flag[kMaxWorld];                  // [W] epoch
  __nv_bfloat16* ag[kMaxWorld];             // [W*TCAP][H] all-gather buffer for 2-stage RS+AG
  int* ag_flag[kMaxWorld];                  // [W] epoch
  unsigned long long* ll_x[kMaxWorld];      // [2][W][min(TCAP,kLlXMaxT)][H/4 + H/128]
  unsigned long long* ll_rs[kMaxWorld];     // [2][W][min(TCAP,kLlRsMaxT)][H/2]
};

struct Args {
  const uint8_t* x;     // [T][H] e4m3 (staged in DP mode, or direct caller ptr in replicated)
  const uint8_t* x_sf;  // [T][H/32] ue8m0
  const __nv_bfloat16* x_bf16;  // optional direct BF16 input for zero-stage fused quant in DP mode
  const int64_t* topk_ids;      // [T][TOPK] global expert ids, -1 = masked
  const float* topk_w;          // [T][TOPK]
  __nv_bfloat16* out;           // [T][H]
  const uint8_t* l1;            // [E][2I][H/2] this rank's slice, gate/up rows interleaved per 16
  const uint8_t* l2;            // [E][H][I/2]
  const uint8_t* l1s;           // [E][2I/16][H/128][16]
  const uint8_t* l2s;           // [E][H/16][(I+127)/128][16]
  size_t l1_stride, l2_stride, l1s_stride, l2s_stride;
  // Optional fused TP shared expert weights (this rank's I_sh slice)
  const uint8_t* sh_l1;   // [2*I_sh][H/2] (fp4) or [2*I_sh][H] (fp8), gate/up interleaved per 16
  const uint8_t* sh_l2;   // [H][I_sh/2] (fp4) or [H][I_sh] (fp8)
  const uint8_t* sh_l1s;  // [2*I_sh/16][H/128][16] ue8m0
  const uint8_t* sh_l2s;  // [H/16][(I_sh+127)/128][16] ue8m0
  uint8_t* sh_inter;      // [W*TCAP][I_sh] e4m3
  uint32_t* sh_inter_s;   // [W*TCAP][inter_s_words(I_sh)]
  uint8_t* inter;         // [ROWS][I] e4m3
  uint32_t* inter_s;      // [ROWS][inter_s_words(I)]
  int4* tmeta;            // [ROWS] {wt, weight bits, valid routes (+1 if shared), k}
  float* acc;             // [W*TCAP][H] fp32, zero between calls (pusher re-zeroes chunk)
  float* part;            // deterministic mode: [W*TCAP][part_slots][H] fp32, else null
  int* tokcnt;            // [W*TCAP][H / kRows2] FC2 contributions landed per chunk (self-reset)
  Map* gmap;              // L2-resident global Map (0 B SMEM)
  int* rep_tok;           // replicated mode: [W*TCAP*TOPK] compact (t << 3 | k) by expert
  int* rep_nvalid;        // replicated mode: [W*TCAP] (n_valid | (valid_mask << 8))
  int* ctr;               // kCtrInts
  unsigned long long* stamps;  // optional [grid][16]
  long long pf_bytes;          // t = 0 L2 prefetch budget (bytes), 0 = off
  Peers peers;
  int T, H, I, E, W, TOPK, TCAP, rank;
  int split1;    // FC1 item rows 128 / split1 (1 or 2)
  int ksi;       // FC1 K split over ksi items (1, 2, 4)
  float* f1acc;  // [ksi][f1rows][2I] fp32 FC1 partials
  int* f1cnt;    // [f1rows / 8][2I / 64] K parts landed (self-resetting)
  int f1rows;
  int rbmajor;      // FC2 items ordered (row block, tile)
  int pf_fc2;       // t = 0 prefetch also covers FC2 slices
  int replicated;   // 1 = Pure TP replicated-input fast-path (skip Phase 1 & 2)
  int rep_ar_mode;  // 0 = 1-stage Direct Broadcast (T <= TCAP), 1 = 2-stage RS+AG
  int has_shared;   // 1 = fused TP shared expert enabled
  int sh_fp8;       // 0 = MXFP4 shared expert, 1 = FP8 E4M3 shared expert
  int I_sh;         // shared expert intermediate slice per rank (multiple of 64)
  int part_slots;   // deterministic slots per token: TOPK + (has_shared ? 1 : 0)
  float swiglu_limit;
  float sh_swiglu_limit;  // <= 0 means unclamped SiLU*up (standard DeepSeek shared MLP)
  int ll_rs_max_t;        // <0 auto, 0=bulk, >0 cap
};

__device__ __forceinline__ uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ int ld_acquire_sys(const int* p) {
  int v;
  asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_sys(int* p, int v) {
  asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ bool wait_ge(const int* p, int v, bool sys) {
  const uint64_t t0 = gtime();
  while (static_cast<int>(static_cast<unsigned>(sys ? ld_acquire_sys(p) : ld_acquire_gpu(p)) -
                          static_cast<unsigned>(v)) < 0)
    if (gtime() - t0 > kSpinNs) return false;
  return true;
}
__device__ __forceinline__ void st_release_sys_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void st_relaxed_sys_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void st_relaxed_gpu_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void st_relaxed_sys_v2_u64(unsigned long long* p, unsigned long long v0,
                                                      unsigned long long v1) {
  asm volatile("st.relaxed.sys.global.v2.b64 [%0], {%1, %2};" ::"l"(p), "l"(v0), "l"(v1)
               : "memory");
}
__device__ __forceinline__ void st_relaxed_gpu_v2_u64(unsigned long long* p, unsigned long long v0,
                                                      unsigned long long v1) {
  asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};" ::"l"(p), "l"(v0), "l"(v1)
               : "memory");
}
__device__ __forceinline__ unsigned long long ld_acquire_sys_u64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned long long ld_relaxed_sys_u64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned long long ld_relaxed_gpu_u64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int wait_entry(const unsigned long long* p, unsigned long long ep48) {
  const uint64_t t0 = gtime();
  while (true) {
    const unsigned long long v = ld_acquire_sys_u64(p);
    if ((v >> 16) == ep48) return int(v & 0xffffu);
    if (gtime() - t0 > kSpinNs) return -1;
  }
}
__device__ __forceinline__ bool wait_u64_eq(const unsigned long long* p,
                                            unsigned long long target) {
  const uint64_t t0 = gtime();
  while (ld_acquire_sys_u64(p) != target)
    if (gtime() - t0 > kSpinNs) return false;
  return true;
}
__device__ __forceinline__ bool wait_ll_hdr_u64(const unsigned long long* p, uint32_t ep32,
                                                unsigned long long& out) {
  const uint64_t t0 = gtime();
  while (true) {
    const unsigned long long v = ld_acquire_sys_u64(p);
    if (static_cast<uint32_t>(v >> 32) == ep32) {
      out = v;
      return true;
    }
    if (gtime() - t0 > kSpinNs) return false;
  }
}
__device__ __forceinline__ uint16_t make_ep16(int epoch) {
  return static_cast<uint16_t>(((static_cast<unsigned>(epoch) >> 1) % 65535u) + 1u);
}
__device__ __forceinline__ uint16_t make_ep16_rs(int epoch) {
  return static_cast<uint16_t>(0x8000u | (((static_cast<unsigned>(epoch) >> 1) % 32767u) + 1u));
}
__device__ __forceinline__ uint32_t make_ep32_rs(int epoch) {
  const uint32_t e = static_cast<uint32_t>(epoch) & 0x7fffffffu;
  return e ? e : 1u;
}
__device__ __forceinline__ int select_ll_rs_mode(int TCAP, int W, int E, int H, int grid_x,
                                                 int ll_rs_max_t, int min_tw, int max_tw) {
  const bool slow_p2p = (W == 8 && grid_x < 256);
  int cap;
  if (ll_rs_max_t >= 0) {
    cap = ll_rs_max_t;
  } else if (slow_p2p) {
    cap = (H <= 4096) ? 4 : kLlRsMaxT;
  } else {
    cap = (W == 8 && E <= 128) ? 2 : kLlRsMaxT;
  }
  if (cap > kLlRsMaxT) cap = kLlRsMaxT;
  if (cap > TCAP) cap = TCAP;
  if (cap <= 0 || min_tw <= 0 || max_tw > cap) return 0;
  if (slow_p2p || max_tw > 4 || (max_tw >= 4 && H >= 5120)) return 2;
  return 1;
}
__device__ __forceinline__ int atomic_add_acq_rel_gpu(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
}
__device__ __forceinline__ bool wait_ll_word_u64(const unsigned long long* p, uint32_t ep32,
                                                 unsigned long long& out) {
  const uint64_t t0 = gtime();
  while (true) {
    const unsigned long long v = ld_relaxed_sys_u64(p);
    if (static_cast<uint32_t>(v >> 32) == ep32) {
      out = v;
      return true;
    }
    if (gtime() - t0 > kSpinNs) return false;
  }
}
__device__ __forceinline__ bool wait_ll_word_gpu_u64(const unsigned long long* p, uint32_t ep32,
                                                     unsigned long long& out) {
  const uint64_t t0 = gtime();
  while (true) {
    const unsigned long long v = ld_relaxed_gpu_u64(p);
    if (static_cast<uint32_t>(v >> 32) == ep32) {
      out = v;
      return true;
    }
    if (gtime() - t0 > kSpinNs) return false;
  }
}
__device__ __forceinline__ bool wait_ll_word_u64_16(const unsigned long long* p, uint16_t ep16,
                                                    unsigned long long& out) {
  const uint64_t t0 = gtime();
  while (true) {
    const unsigned long long v = ld_relaxed_sys_u64(p);
    if (static_cast<uint16_t>(v >> 48) == ep16) {
      out = v;
      return true;
    }
    if (gtime() - t0 > kSpinNs) return false;
  }
}
__device__ __forceinline__ bool wait_ll_word_gpu_u64_16(const unsigned long long* p, uint16_t ep16,
                                                        unsigned long long& out) {
  const uint64_t t0 = gtime();
  while (true) {
    const unsigned long long v = ld_relaxed_gpu_u64(p);
    if (static_cast<uint16_t>(v >> 48) == ep16) {
      out = v;
      return true;
    }
    if (gtime() - t0 > kSpinNs) return false;
  }
}
__device__ __forceinline__ void red_add_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c),
               "f"(d)
               : "memory");
}

__device__ __forceinline__ void mma_w4a8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1, uint32_t sfa, uint16_t byte_a, uint32_t sfb,
                                         uint16_t byte_b) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3."
      "f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(byte_a),
        "h"(uint16_t{0}), "r"(sfb), "h"(byte_b), "h"(uint16_t{0}));
}
__device__ __forceinline__ void mma_w8a8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1, uint32_t sfa, uint16_t byte_a, uint32_t sfb,
                                         uint16_t byte_b) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3."
      "f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(byte_a),
        "h"(uint16_t{0}), "r"(sfb), "h"(byte_b), "h"(uint16_t{0}));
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

// W4A8 MXFP4 x MXFP8 block-scaled GEMM over K sub-range [kbeg, kbeg + K) (kbeg % 128 == 0,
// K % 64 == 0). Compact addressing and in-place quad_transpose keep peak register pressure
// <= 128 regs (0 spills across all 6 (width, nb2) instantiations):
//   - NH == 1: true K256 register double-buffering (width=8 FC1 & FC2)
//   - NH == 2 (FC1/FC2) and NH == 4, kNbPerWarp == 1 (width=32 FC1): K256 burst issuing all
//     uint4 __ldcs, scales, and in-place quad_transposes upfront before the MMA stream,
//     loading b[NH] once per step across j, with full 32-lane L2 prefetch when kNbPerWarp == 2
//   - NH == 4, kNbPerWarp == 2 (width=32 FC2): K128 burst (4 uint4 __ldcs upfront, b[4] once).
template <int NH, int kNbPerWarp = 1>
__device__ __forceinline__ void item_gemm(float (&acc)[kNbPerWarp][NH][4], const uint8_t* W,
                                          const uint32_t* WS, int nb0, int Ks, int kbeg, int K,
                                          const uint8_t* x_base, size_t x_stride,
                                          const uint8_t* xs_base, size_t xs_stride,
                                          const int (&row_idx)[NH], int lane) {
  const int g = lane / 4, c = lane % 4;
  const uint32_t kq = (uint32_t(Ks) + 127u) >> 7;
  const int k_half = K >> 1;
  const uint32_t w_row_b = uint32_t(Ks) >> 1;
  const uint32_t w_row8_b = w_row_b * 8u;
  const uint8_t* const wbase = W + size_t(nb0 * 16 + g) * w_row_b + kbeg / 2;

  const uint32_t* const sp0 = WS + size_t(nb0) * kq * 16 + (kbeg / 128) * 16 + g + (lane & 1) * 8;
  const uint32_t sp_stride = uint32_t(kq) * 16u;
  const uint8_t* const xb = x_base + kbeg + c * 8;
  const uint8_t* const xsb = xs_base + (kbeg / 128) * 4;
  constexpr bool kCacheX = (NH == 1);
  const uint2* xp[kCacheX ? NH : 1];
  const uint32_t* xsp[kCacheX ? NH : 1];
  const uint32_t x_stride32 = uint32_t(x_stride);
  const uint32_t xs_stride32 = uint32_t(xs_stride);
  if constexpr (kCacheX) {
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      xp[h] = reinterpret_cast<const uint2*>(xb + size_t(row_idx[h]) * x_stride);
      xsp[h] = reinterpret_cast<const uint32_t*>(xsb + size_t(row_idx[h]) * xs_stride);
    }
  }
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
    for (int h = 0; h < NH; ++h) acc[j][h][0] = acc[j][h][1] = acc[j][h][2] = acc[j][h][3] = 0.f;

  auto ld_w128 = [&](int j, int r, int k128) -> uint4 {
    return __ldcs(
        reinterpret_cast<const uint4*>(wbase + size_t(j * 2 + r) * w_row8_b + size_t(k128) * 64) +
        c);
  };
  auto ld_sfa = [&](int j, int k128) -> uint32_t {
    return __ldg(sp0 + size_t(j) * sp_stride + k128 * 16);
  };
  auto ld_x = [&](int h, int step) -> uint2 {
    if constexpr (kCacheX)
      return xp[h][step * 4];
    else
      return *reinterpret_cast<const uint2*>(xb + uint32_t(row_idx[h]) * x_stride32 +
                                             uint32_t(step) * 32u);
  };
  auto ld_xs = [&](int h, int k128) -> uint32_t {
    if constexpr (kCacheX)
      return xsp[h][k128];
    else
      return *reinterpret_cast<const uint32_t*>(xsb + uint32_t(row_idx[h]) * xs_stride32 +
                                                uint32_t(k128) * 4u);
  };
  auto pf_l2 = [&](int k128) {
    if (kPfAhead > 0 && lane < 16 && k128 * 64 + kPfAhead < k_half) {
      const char* const pf_p =
          reinterpret_cast<const char*>(W) + size_t(nb0 * 16 + (lane & 15)) * w_row_b + kbeg / 2;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(pf_p + size_t(k128) * 64 + kPfAhead));
    }
  };

  if constexpr (NH == 1 && kNbPerWarp == 1) {
    // True K256 register double-buffering + kPfAhead L2 prefetch for width=8 FC1
    const int k128_full = (k_half >> 6) & ~1;
    if (k128_full > 0) {
      uint32_t wq[2][2][4];
      uint4 wn[2][2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint4 t0 = ld_w128(0, 0, p), t1 = ld_w128(0, 1, p);
        wq[p][0][0] = t0.x;
        wq[p][0][1] = t0.y;
        wq[p][0][2] = t0.z;
        wq[p][0][3] = t0.w;
        wq[p][1][0] = t1.x;
        wq[p][1][1] = t1.y;
        wq[p][1][2] = t1.z;
        wq[p][1][3] = t1.w;
      }
#pragma unroll 1
      for (int k128 = 0; k128 < k128_full; k128 += 2) {
        pf_l2(k128);
        if (k128 + 2 < k128_full) {
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            wn[p][0] = ld_w128(0, 0, k128 + 2 + p);
            wn[p][1] = ld_w128(0, 1, k128 + 2 + p);
          }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const uint32_t sfa = ld_sfa(0, k128 + p);
          const uint32_t sfb = ld_xs(0, k128 + p);
          quad_transpose(wq[p][0], c);
          quad_transpose(wq[p][1], c);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const uint16_t sel = uint16_t(s);
            const int step = (k128 + p) * 4 + s;
            const uint32_t wg = wq[p][0][s], wg8 = wq[p][1][s];
            const uint32_t a[4] = {spread4(wg, 0x4140u), spread4(wg8, 0x4140u),
                                   spread4(wg, 0x4342u), spread4(wg8, 0x4342u)};
            const uint2 bh = ld_x(0, step);
            mma_w4a8(acc[0][0], a, bh.x, bh.y, sfa, sel, sfb, sel);
          }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          wq[p][0][0] = wn[p][0].x;
          wq[p][0][1] = wn[p][0].y;
          wq[p][0][2] = wn[p][0].z;
          wq[p][0][3] = wn[p][0].w;
          wq[p][1][0] = wn[p][1].x;
          wq[p][1][1] = wn[p][1].y;
          wq[p][1][2] = wn[p][1].z;
          wq[p][1][3] = wn[p][1].w;
        }
      }
    }
    if ((k_half >> 6) & 1) {
      const int k128 = (k_half >> 6) & ~1;
      const uint4 w0 = ld_w128(0, 0, k128), w8 = ld_w128(0, 1, k128);
      const uint32_t sfa = ld_sfa(0, k128), sfb = ld_xs(0, k128);
      uint32_t v0[4] = {w0.x, w0.y, w0.z, w0.w}, v8[4] = {w8.x, w8.y, w8.z, w8.w};
      quad_transpose(v0, c);
      quad_transpose(v8, c);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint16_t sel = uint16_t(s);
        const uint32_t a[4] = {spread4(v0[s], 0x4140u), spread4(v8[s], 0x4140u),
                               spread4(v0[s], 0x4342u), spread4(v8[s], 0x4342u)};
        const uint2 bh = ld_x(0, k128 * 4 + s);
        mma_w4a8(acc[0][0], a, bh.x, bh.y, sfa, sel, sfb, sel);
      }
    }
  } else if constexpr (NH == 1 && kNbPerWarp == 2) {
    // True K128 register double-buffering for width=8 & width=16 FC2
    // (32 weight regs -> STACK:0 LOCAL:0, every-K128 lane<16 L2 prefetch)
    const int n128 = k_half >> 6;
    if (n128 > 0) {
      uint32_t wq[2][2][4];
      uint4 wn[2][2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint4 t0 = ld_w128(j, 0, 0), t1 = ld_w128(j, 1, 0);
        wq[j][0][0] = t0.x;
        wq[j][0][1] = t0.y;
        wq[j][0][2] = t0.z;
        wq[j][0][3] = t0.w;
        wq[j][1][0] = t1.x;
        wq[j][1][1] = t1.y;
        wq[j][1][2] = t1.z;
        wq[j][1][3] = t1.w;
      }
#pragma unroll 1
      for (int k128 = 0; k128 < n128; ++k128) {
        if ((k128 & 1) == 0) pf_l2(k128);
        if (k128 + 1 < n128) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            wn[j][0] = ld_w128(j, 0, k128 + 1);
            wn[j][1] = ld_w128(j, 1, k128 + 1);
          }
        }
        const uint32_t sf0 = ld_sfa(0, k128), sf1 = ld_sfa(1, k128);
        uint32_t sfb[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, k128);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          quad_transpose(wq[j][0], c);
          quad_transpose(wq[j][1], c);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint16_t sel = uint16_t(s);
          const int step = k128 * 4 + s;
#pragma unroll
          for (int h = 0; h < NH; ++h) {
            const uint2 bh = ld_x(h, step);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const uint32_t wg = wq[j][0][s], wg8 = wq[j][1][s];
              const uint32_t a_j[4] = {spread4(wg, 0x4140u), spread4(wg8, 0x4140u),
                                       spread4(wg, 0x4342u), spread4(wg8, 0x4342u)};
              const uint32_t sfj = (j == 0) ? sf0 : sf1;
              mma_w4a8(acc[j][h], a_j, bh.x, bh.y, sfj, sel, sfb[h], sel);
            }
          }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          wq[j][0][0] = wn[j][0].x;
          wq[j][0][1] = wn[j][0].y;
          wq[j][0][2] = wn[j][0].z;
          wq[j][0][3] = wn[j][0].w;
          wq[j][1][0] = wn[j][1].x;
          wq[j][1][1] = wn[j][1].y;
          wq[j][1][2] = wn[j][1].z;
          wq[j][1][3] = wn[j][1].w;
        }
      }
    }
  } else if constexpr (NH <= 2 && kNbPerWarp == 1) {
    // Baseline dev_64col K256 burst schedule for width=16 FC1/FC2 and width=32 FC1:
    // issues ALL K256 uint4 __ldcs, scales, and in-place quad_transposes UPFRONT before the MMA
    // stream (exact dev_64col MLP + zero SHFL interleaving!).
    const int k128_full = (k_half >> 6) & ~1;
    if (k128_full > 0) {
#pragma unroll 1
      for (int k128 = 0; k128 < k128_full; k128 += 2) {
        pf_l2(k128);
        uint32_t wq[kNbPerWarp][2][2][4];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j) {
            const uint4 t0 = ld_w128(j, 0, k128 + p);
            const uint4 t1 = ld_w128(j, 1, k128 + p);
            wq[j][p][0][0] = t0.x;
            wq[j][p][0][1] = t0.y;
            wq[j][p][0][2] = t0.z;
            wq[j][p][0][3] = t0.w;
            wq[j][p][1][0] = t1.x;
            wq[j][p][1][1] = t1.y;
            wq[j][p][1][2] = t1.z;
            wq[j][p][1][3] = t1.w;
          }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j) {
            quad_transpose(wq[j][p][0], c);
            quad_transpose(wq[j][p][1], c);
          }
        uint32_t sfa[kNbPerWarp][2];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j) sfa[j][p] = ld_sfa(j, k128 + p);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const uint16_t sel = uint16_t(s);
            const int step = (k128 + p) * 4 + s;
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) {
              const uint32_t wg = wq[j][p][0][s], wg8 = wq[j][p][1][s];
              const uint32_t a[4] = {spread4(wg, 0x4140u), spread4(wg8, 0x4140u),
                                     spread4(wg, 0x4342u), spread4(wg8, 0x4342u)};
#pragma unroll
              for (int h = 0; h < NH; ++h) {
                const uint2 bh = ld_x(h, step);
                const uint32_t sfb_h = ld_xs(h, k128 + p);
                mma_w4a8(acc[j][h], a, bh.x, bh.y, sfa[j][p], sel, sfb_h, sel);
              }
            }
          }
        }
      }
    }
    if ((k_half >> 6) & 1) {
      const int k128 = (k_half >> 6) & ~1;
      uint32_t wq[kNbPerWarp][2][4];
      uint32_t sfa[kNbPerWarp];
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        const uint4 t0 = ld_w128(j, 0, k128);
        const uint4 t1 = ld_w128(j, 1, k128);
        wq[j][0][0] = t0.x;
        wq[j][0][1] = t0.y;
        wq[j][0][2] = t0.z;
        wq[j][0][3] = t0.w;
        wq[j][1][0] = t1.x;
        wq[j][1][1] = t1.y;
        wq[j][1][2] = t1.z;
        wq[j][1][3] = t1.w;
        sfa[j] = ld_sfa(j, k128);
      }
      uint32_t sfb[NH];
#pragma unroll
      for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, k128);
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        quad_transpose(wq[j][0], c);
        quad_transpose(wq[j][1], c);
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint16_t sel = uint16_t(s);
        const int step = k128 * 4 + s;
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) {
          const uint32_t wg = wq[j][0][s], wg8 = wq[j][1][s];
          const uint32_t a[4] = {spread4(wg, 0x4140u), spread4(wg8, 0x4140u), spread4(wg, 0x4342u),
                                 spread4(wg8, 0x4342u)};
#pragma unroll
          for (int h = 0; h < NH; ++h) {
            const uint2 bh = ld_x(h, step);
            mma_w4a8(acc[j][h], a, bh.x, bh.y, sfa[j], sel, sfb[h], sel);
          }
        }
      }
    }
  } else {
    // NH == 4, kNbPerWarp == 2 (width=32 FC2): K128 burst issuing all 4 uint4 __ldcs upfront
    // (16 weight regs -> 0 spills!), loading b[4] ONCE per step across j=0,1 with zero barriers!
    const int n128 = k_half >> 6;
    if (n128 > 0) {
#pragma unroll 1
      for (int k128 = 0; k128 < n128; ++k128) {
        if ((k128 & 1) == 0) pf_l2(k128);
        uint32_t wq[kNbPerWarp][2][4];
        uint32_t sfa[kNbPerWarp];
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) {
          const uint4 t0 = ld_w128(j, 0, k128);
          const uint4 t1 = ld_w128(j, 1, k128);
          wq[j][0][0] = t0.x;
          wq[j][0][1] = t0.y;
          wq[j][0][2] = t0.z;
          wq[j][0][3] = t0.w;
          wq[j][1][0] = t1.x;
          wq[j][1][1] = t1.y;
          wq[j][1][2] = t1.z;
          wq[j][1][3] = t1.w;
          sfa[j] = ld_sfa(j, k128);
        }
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) {
          quad_transpose(wq[j][0], c);
          quad_transpose(wq[j][1], c);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint16_t sel = uint16_t(s);
          const int step = k128 * 4 + s;
#pragma unroll
          for (int h = 0; h < NH; ++h) {
            const uint2 bh = ld_x(h, step);
            const uint32_t sfb_h = ld_xs(h, k128);
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) {
              const uint32_t wg = wq[j][0][s], wg8 = wq[j][1][s];
              const uint32_t a[4] = {spread4(wg, 0x4140u), spread4(wg8, 0x4140u),
                                     spread4(wg, 0x4342u), spread4(wg8, 0x4342u)};
              mma_w4a8(acc[j][h], a, bh.x, bh.y, sfa[j], sel, sfb_h, sel);
            }
          }
          asm volatile("" : "+f"(acc[0][0][0])::"memory");
        }
      }
    }
  }
  // Zero-overread K64 tail (at most 1 chunk when K % 128 == 64, e.g. DSV4.1 I_r = 576 / 320)
  if ((k_half >> 5) & 1) {
    const int kc = (k_half >> 5) - 1;
    const int base = lane & ~3;
    uint2 w0[kNbPerWarp], w8[kNbPerWarp];
    uint32_t sfa_j[kNbPerWarp];
#pragma unroll
    for (int j = 0; j < kNbPerWarp; ++j) {
      w0[j] = __ldcs(
          reinterpret_cast<const uint2*>(wbase + size_t(j * 2) * w_row8_b + size_t(kc) * 32) + c);
      w8[j] = __ldcs(
          reinterpret_cast<const uint2*>(wbase + size_t(j * 2 + 1) * w_row8_b + size_t(kc) * 32) +
          c);
      sfa_j[j] = ld_sfa(j, kc / 2);
    }
    uint32_t sfb[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, kc / 2);
    const uint16_t sel0 = uint16_t((kc * 2) & 3);
    const uint16_t sel1 = uint16_t((kc * 2 + 1) & 3);
    if constexpr (kNbPerWarp == 1) {
      const uint32_t w0_x0 = __shfl_sync(0xffffffffu, w0[0].x, base + (c >> 1));
      const uint32_t w0_y0 = __shfl_sync(0xffffffffu, w0[0].y, base + (c >> 1));
      const uint32_t w8_x0 = __shfl_sync(0xffffffffu, w8[0].x, base + (c >> 1));
      const uint32_t w8_y0 = __shfl_sync(0xffffffffu, w8[0].y, base + (c >> 1));
      const uint32_t wg0 = (c & 1) ? w0_y0 : w0_x0;
      const uint32_t wg8_0 = (c & 1) ? w8_y0 : w8_x0;
      const uint32_t a0[4] = {spread4(wg0, 0x4140u), spread4(wg8_0, 0x4140u), spread4(wg0, 0x4342u),
                              spread4(wg8_0, 0x4342u)};
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const uint2 bh0 = ld_x(h, kc * 2);
        mma_w4a8(acc[0][h], a0, bh0.x, bh0.y, sfa_j[0], sel0, sfb[h], sel0);
      }
      const uint32_t w0_x1 = __shfl_sync(0xffffffffu, w0[0].x, base + 2 + (c >> 1));
      const uint32_t w0_y1 = __shfl_sync(0xffffffffu, w0[0].y, base + 2 + (c >> 1));
      const uint32_t w8_x1 = __shfl_sync(0xffffffffu, w8[0].x, base + 2 + (c >> 1));
      const uint32_t w8_y1 = __shfl_sync(0xffffffffu, w8[0].y, base + 2 + (c >> 1));
      const uint32_t wg1 = (c & 1) ? w0_y1 : w0_x1;
      const uint32_t wg8_1 = (c & 1) ? w8_y1 : w8_x1;
      const uint32_t a1[4] = {spread4(wg1, 0x4140u), spread4(wg8_1, 0x4140u), spread4(wg1, 0x4342u),
                              spread4(wg8_1, 0x4342u)};
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const uint2 bh1 = ld_x(h, kc * 2 + 1);
        mma_w4a8(acc[0][h], a1, bh1.x, bh1.y, sfa_j[0], sel1, sfb[h], sel1);
      }
    } else {
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        const uint32_t w0_x0 = __shfl_sync(0xffffffffu, w0[j].x, base + (c >> 1));
        const uint32_t w0_y0 = __shfl_sync(0xffffffffu, w0[j].y, base + (c >> 1));
        const uint32_t w8_x0 = __shfl_sync(0xffffffffu, w8[j].x, base + (c >> 1));
        const uint32_t w8_y0 = __shfl_sync(0xffffffffu, w8[j].y, base + (c >> 1));
        const uint32_t wg0 = (c & 1) ? w0_y0 : w0_x0;
        const uint32_t wg8_0 = (c & 1) ? w8_y0 : w8_x0;
        const uint32_t a0[4] = {spread4(wg0, 0x4140u), spread4(wg8_0, 0x4140u),
                                spread4(wg0, 0x4342u), spread4(wg8_0, 0x4342u)};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint2 bh0 = ld_x(h, kc * 2);
          mma_w4a8(acc[j][h], a0, bh0.x, bh0.y, sfa_j[j], sel0, sfb[h], sel0);
        }
      }
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        const uint32_t w0_x1 = __shfl_sync(0xffffffffu, w0[j].x, base + 2 + (c >> 1));
        const uint32_t w0_y1 = __shfl_sync(0xffffffffu, w0[j].y, base + 2 + (c >> 1));
        const uint32_t w8_x1 = __shfl_sync(0xffffffffu, w8[j].x, base + 2 + (c >> 1));
        const uint32_t w8_y1 = __shfl_sync(0xffffffffu, w8[j].y, base + 2 + (c >> 1));
        const uint32_t wg1 = (c & 1) ? w0_y1 : w0_x1;
        const uint32_t wg8_1 = (c & 1) ? w8_y1 : w8_x1;
        const uint32_t a1[4] = {spread4(wg1, 0x4140u), spread4(wg8_1, 0x4140u),
                                spread4(wg1, 0x4342u), spread4(wg8_1, 0x4342u)};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint2 bh1 = ld_x(h, kc * 2 + 1);
          mma_w4a8(acc[j][h], a1, bh1.x, bh1.y, sfa_j[j], sel1, sfb[h], sel1);
        }
      }
    }
  }
  if ((k_half >> 4) & 1) {
    const int step = (k_half >> 4) - 1;
    const uint16_t sel = uint16_t(step & 3);
#pragma unroll
    for (int j = 0; j < kNbPerWarp; ++j) {
      const uint32_t wg = __ldcs(
          reinterpret_cast<const uint32_t*>(wbase + size_t(j * 2) * w_row8_b + size_t(step) * 16) +
          c);
      const uint32_t wg8 = __ldcs(reinterpret_cast<const uint32_t*>(
                                      wbase + size_t(j * 2 + 1) * w_row8_b + size_t(step) * 16) +
                                  c);
      const uint32_t sfa = ld_sfa(j, step >> 2);
      const uint32_t a[4] = {spread4(wg, 0x4140u), spread4(wg8, 0x4140u), spread4(wg, 0x4342u),
                             spread4(wg8, 0x4342u)};
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const uint2 bh_h = ld_x(h, step);
        const uint32_t sfb_h = ld_xs(h, step >> 2);
        mma_w4a8(acc[j][h], a, bh_h.x, bh_h.y, sfa, sel, sfb_h, sel);
      }
    }
  }
}

// W8A8 MXFP8 x MXFP8 block-scaled GEMM (for FP8 E4M3 fused shared expert; K % 64 == 0,
// kbeg % 128 == 0, same UE8M0 scale layout as item_gemm). Compact base+stride addressing and
// K32 register double-buffering with zero shuffles -> 0 spills across all (NH, kNbPerWarp).
template <int NH, int kNbPerWarp = 1>
__device__ __forceinline__ void item_gemm_fp8(float (&acc)[kNbPerWarp][NH][4], const uint8_t* W,
                                              const uint32_t* WS, int nb0, int Ks, int kbeg, int K,
                                              const uint8_t* x_base, size_t x_stride,
                                              const uint8_t* xs_base, size_t xs_stride,
                                              const int (&row_idx)[NH], int lane) {
  const int g = lane / 4, c = lane % 4;
  const int n32 = int(uint32_t(K) >> 5);
  const uint32_t kq = (uint32_t(Ks) + 127u) >> 7;
  const uint32_t w_row8_b = uint32_t(Ks) * 8u;
  const uint8_t* const wbase = W + size_t(nb0 * 16 + g) * size_t(Ks) + kbeg + c * 8;
  const uint32_t* const sp0 = WS + size_t(nb0) * kq * 16 + (kbeg / 128) * 16 + g + (lane & 1) * 8;
  const uint32_t sp_stride = uint32_t(kq) * 16u;
  const uint8_t* const xb = x_base + kbeg + c * 8;
  const uint8_t* const xsb = xs_base + (kbeg / 128) * 4;
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
    for (int h = 0; h < NH; ++h) acc[j][h][0] = acc[j][h][1] = acc[j][h][2] = acc[j][h][3] = 0.f;
  if (n32 <= 0) return;

  auto ld_w32 = [&](int j, int r, int step) -> uint2 {
    return __ldcs(
        reinterpret_cast<const uint2*>(wbase + size_t(j * 2 + r) * w_row8_b + size_t(step) * 32));
  };
  auto ld_sfa = [&](int j, int k128) -> uint32_t {
    return __ldg(sp0 + size_t(j) * sp_stride + k128 * 16);
  };
  const uint32_t x_st32 = uint32_t(x_stride);
  const uint32_t xs_st32 = uint32_t(xs_stride);
  auto ld_x = [&](int h, int step) -> uint2 {
    return *reinterpret_cast<const uint2*>(xb + uint32_t(row_idx[h]) * x_st32 +
                                           uint32_t(step) * 32u);
  };
  auto ld_xs = [&](int h, int k128) -> uint32_t {
    return *reinterpret_cast<const uint32_t*>(xsb + uint32_t(row_idx[h]) * xs_st32 +
                                              uint32_t(k128) * 4u);
  };

  if constexpr (kNbPerWarp == 2) {
    // Ping-pong j=0 / j=1 K32 register double-buffering (only 8 weight regs!)
    uint2 w0[2] = {ld_w32(0, 0, 0), ld_w32(0, 1, 0)};
    uint2 w1[2] = {ld_w32(1, 0, 0), ld_w32(1, 1, 0)};
    uint32_t sf0 = 0, sf1 = 0;
#pragma unroll 1
    for (int step = 0; step < n32; ++step) {
      if ((step & 3) == 0) {
        sf0 = ld_sfa(0, step >> 2);
        sf1 = ld_sfa(1, step >> 2);
      }
      const uint16_t sel = uint16_t(step & 3);
      {
        const uint32_t a[4] = {w0[0].x, w0[1].x, w0[0].y, w0[1].y};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint2 bh = ld_x(h, step);
          const uint32_t sfb_h = ld_xs(h, step >> 2);
          mma_w8a8(acc[0][h], a, bh.x, bh.y, sf0, sel, sfb_h, sel);
        }
        if constexpr (NH >= 2) asm volatile("" : "+f"(acc[0][0][0])::"memory");
      }
      if (step + 1 < n32) {
        w0[0] = ld_w32(0, 0, step + 1);
        w0[1] = ld_w32(0, 1, step + 1);
      }
      {
        const uint32_t a[4] = {w1[0].x, w1[1].x, w1[0].y, w1[1].y};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint2 bh = ld_x(h, step);
          const uint32_t sfb_h = ld_xs(h, step >> 2);
          mma_w8a8(acc[1][h], a, bh.x, bh.y, sf1, sel, sfb_h, sel);
        }
        if constexpr (NH >= 2) asm volatile("" : "+f"(acc[1][0][0])::"memory");
      }
      if (step + 1 < n32) {
        w1[0] = ld_w32(1, 0, step + 1);
        w1[1] = ld_w32(1, 1, step + 1);
      }
    }
  } else {
    uint2 wq[2] = {ld_w32(0, 0, 0), ld_w32(0, 1, 0)}, wn[2];
    uint32_t sfa = 0;
#pragma unroll 1
    for (int step = 0; step < n32; ++step) {
      if ((step & 3) == 0 && c == 0 && step * 32 + 256 < K) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + size_t(step) * 32 + 256));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + w_row8_b + size_t(step) * 32 + 256));
      }
      const int nstep = step + 1;
      if (nstep < n32) {
        wn[0] = ld_w32(0, 0, nstep);
        wn[1] = ld_w32(0, 1, nstep);
      }
      if ((step & 3) == 0) {
        sfa = ld_sfa(0, step >> 2);
      }
      const uint16_t sel = uint16_t(step & 3);
      const uint32_t a[4] = {wq[0].x, wq[1].x, wq[0].y, wq[1].y};
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const uint2 bh = ld_x(h, step);
        const uint32_t sfb_h = ld_xs(h, step >> 2);
        mma_w8a8(acc[0][h], a, bh.x, bh.y, sfa, sel, sfb_h, sel);
      }
      if constexpr (NH >= 2) asm volatile("" : "+f"(acc[0][0][0])::"memory");
      wq[0] = wn[0];
      wq[1] = wn[1];
    }
  }
}

__device__ __forceinline__ uint8_t quant32(const float (&v)[32], uint32_t (&q)[8]) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
  int e = amax > 0.f ? int(ceilf(log2f(amax / 448.f))) : -127;
  e = max(-127, min(127, e));
  const float inv = exp2f(float(-e));
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    uint32_t word = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const __nv_fp8_storage_t f =
          __nv_cvt_float_to_fp8(v[w * 4 + b] * inv, __NV_SATFINITE, __NV_E4M3);
      word |= uint32_t(f) << (8 * b);
    }
    q[w] = word;
  }
  return uint8_t(e + 127);
}

__device__ __forceinline__ int route_at(const Args& a, int t, int k) {
  const int64_t* ids = a.topk_ids + size_t(t) * a.TOPK;
  const int64_t id = ids[k];
  if (id < 0 || id >= int64_t(a.E)) return -1;
  for (int j = 0; j < k; ++j)
    if (ids[j] == id) return -1;
  return int(id);
}

__device__ __forceinline__ void token_src(const Map* m, int e, int j, int W, int& w, int& i) {
  w = 0;
  i = j;
  while (w < W - 1) {
    const int c = __ldcg(&m->cnt[w][e]);
    if (i < c) break;
    i -= c;
    ++w;
  }
}

__device__ __forceinline__ void token_src_smem(const int* s_cnt, int stride, int e, int j, int W,
                                               int& w, int& i) {
  w = 0;
  i = j;
  while (w < W - 1) {
    const int c = s_cnt[w * stride + e];
    if (i < c) break;
    i -= c;
    ++w;
  }
}

__device__ __forceinline__ void sh_token_src(const Map* m, int j, int W, int& w, int& t) {
  w = 0;
  while (w < W - 1 && j >= __ldcg(&m->tw_prefix[w + 1])) ++w;
  t = j - __ldcg(&m->tw_prefix[w]);
}

__device__ __forceinline__ int expert_of_tile_smem(const int* tiles_prefix, int E, int g) {
  int lo = 0, hi = E - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (tiles_prefix[mid + 1] <= g)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

#ifndef TPMOE_MIN_BLOCKS
#define TPMOE_MIN_BLOCKS 2
#endif
template <int kTileN, int kNb2>
__global__ void __launch_bounds__(kWarps * 32, TPMOE_MIN_BLOCKS) tp_moe_kernel(Args a) {
  constexpr int NH = kTileN / kTile;
  constexpr int kRows2 = kWarps * kNb2 * 16;  // FC2 rows (hidden channels) per item = chunk width
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int H = a.H, I = a.I, E = a.E, W = a.W, TOPK = a.TOPK, TCAP = a.TCAP;

  __shared__ int s_item, s_ok, s_epoch, s_ndone, s_last, s_use_ll_rs, s_cta_wrote_rs,
      s_cta_fc2_done;
  __shared__ unsigned long long s_ep48;
  __shared__ unsigned long long s_st[16];
  __shared__ int s_done[kTileN], s_meta[kTileN], s_slot[kMaxTopk];
  __shared__ float s_wk[kTileN];
  __shared__ int s_rk[kTileN];
  __shared__ __align__(16) float s_tile[kTileN][kRows2 < 256 ? 256 : kRows2];
  constexpr int kSmemCntCap = (kTileN <= 16) ? 3072 : 0;
  __shared__ int s_tiles_prefix[kMaxE + 1];
  __shared__ int s_ne[kMaxE];
  __shared__ __align__(16) int s_cnt[kSmemCntCap ? kSmemCntCap : 1];

  auto stamp_set = [&](int idx) {
    if (a.stamps && threadIdx.x == 0) s_st[idx] = gtime();
  };
  auto stamp_first = [&](int idx) {
    if (a.stamps && threadIdx.x == 0 && s_st[idx] == 0) s_st[idx] = gtime();
  };
  auto stamp_add = [&](int idx, unsigned long long v) {
    if (a.stamps && threadIdx.x == 0) s_st[idx] += v;
  };

  struct KernelCfg {
    int REC, RS, rhalf, rows1, nblk1, nblk2, grid_x;
    size_t RX, rs_half;
    const int* rb;
  };
  __shared__ KernelCfg s_kc;
  if (a.stamps && threadIdx.x < 16) s_st[threadIdx.x] = (threadIdx.x == 0) ? gtime() : 0ull;
  if (threadIdx.x == 0) {
    s_ok = 1;
    const int ep = static_cast<int>(*reinterpret_cast<volatile unsigned*>(a.ctr + kCtrEpoch) + 1u);
    s_epoch = ep;
    const unsigned long long ep_prev =
        *reinterpret_cast<volatile unsigned long long*>(a.ctr + kCtrCalls);
    const unsigned long long ep_next = (ep_prev + 1ull) & kEp48Mask;
    s_ep48 = ep_next ? ep_next : 1ull;
    const int rec = 2 * TOPK + 1;
    const int rs = 1 + TCAP * rec;
    const int rh = (ep & 1) * W * rs;
    const int r1 = kRowsPerItem / a.split1;
    s_kc = {rec,
            rs,
            rh,
            r1,
            2 * I / r1,
            H / kRows2,
            int(gridDim.x),
            pool_row_bytes(H),
            size_t(ep & 1) * W * TCAP * H,
            a.peers.route[a.rank] + rh};
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) a.ctr[kCtrErr] = 0;
  __syncthreads();

  int* const ctr = a.ctr;
  Map* const gmap = a.gmap;
  {
    const int epoch = s_epoch;
    const unsigned long long ep48 = s_ep48;
    const uint32_t ep32 = (epoch == 0) ? 1u : static_cast<uint32_t>(epoch);
    const int REC = s_kc.REC;
    const int RS = s_kc.RS;
    const int rhalf = s_kc.rhalf;
    const size_t RX = s_kc.RX;
    const size_t rs_half = s_kc.rs_half;
    const int* const rb = s_kc.rb;
    const bool is_ctrl = (blockIdx.x == 0);

    if (a.replicated) {
      // =========================================================================
      // REPLICATED-INPUT FAST-PATH: zero stage copy, zero Phase 1, zero Phase 2
      // =========================================================================
      if (threadIdx.x == 0) s_use_ll_rs = 0;
      if (is_ctrl) {
        for (int e = threadIdx.x; e < E; e += blockDim.x) gmap->ne[e] = 0;
        __syncthreads();
        // Pass 1: deduplicate topk_ids, pack (n_valid | valid_mask << 8), count hits per expert
        for (int t = threadIdx.x; t < a.T; t += blockDim.x) {
          int64_t raw[kMaxTopk];
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k)
            if (k < TOPK) raw[k] = a.topk_ids[size_t(t) * TOPK + k];
          int nv = 0, mask = 0;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k)
            if (k < TOPK) {
              bool ok = raw[k] >= 0 && raw[k] < int64_t(E);
#pragma unroll
              for (int j = 0; j < k; ++j) ok &= raw[j] != raw[k];
              if (ok) {
                atomicAdd(&gmap->ne[int(raw[k])], 1);
                ++nv;
                mask |= (1 << k);
              }
            }
          a.rep_nvalid[t] = nv | (mask << 8);
        }
        __syncthreads();
        // Warp 0 computes both tiles_prefix[0..E] and tok_prefix[0..E]
        if (warp == 0) {
          int tiles_sum = 0, tok_sum = 0;
          for (int base = 0; base < E; base += 32) {
            const int e = base + lane;
            const int n = (e < E) ? gmap->ne[e] : 0;
            int t_incl = (n + kTileN - 1) / kTileN;
            int r_incl = n;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int tv = __shfl_up_sync(0xffffffffu, t_incl, o);
              const int rv = __shfl_up_sync(0xffffffffu, r_incl, o);
              if (lane >= o) {
                t_incl += tv;
                r_incl += rv;
              }
            }
            if (e < E) {
              gmap->tiles_prefix[e + 1] = tiles_sum + t_incl;
              gmap->tok_prefix[e + 1] = tok_sum + r_incl;
            }
            tiles_sum += __shfl_sync(0xffffffffu, t_incl, 31);
            tok_sum += __shfl_sync(0xffffffffu, r_incl, 31);
          }
          if (lane == 0) {
            gmap->tiles_prefix[0] = 0;
            gmap->tok_prefix[0] = 0;
          }
        }
        __syncthreads();
        // Pass 2: scatter compact (t << 3 | k) into a.rep_tok using O(1) atomic slot_cnt
        for (int t = threadIdx.x; t < a.T; t += blockDim.x) {
          const int mask = a.rep_nvalid[t] >> 8;
          if (mask) {
            const int64_t* ids = a.topk_ids + size_t(t) * TOPK;
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k)
              if (k < TOPK && ((mask >> k) & 1)) {
                const int e = int(ids[k]);
                const int slot = atomicAdd(&gmap->slot_cnt[e], 1);
                a.rep_tok[gmap->tok_prefix[e] + slot] = (t << 3) | k;
              }
          }
        }
        if (threadIdx.x == 0) ctr[kCtrMapErr] = 0;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) st_release_gpu(ctr + kCtrMapReady, epoch);
        stamp_set(10);

        // Zero-route tokens (only possible when !has_shared): push zero BF16 partials in parallel
        if (!a.has_shared) {
          const int h8 = H / 8;
          if (a.rep_ar_mode == 0) {
            const int total_pairs = a.T * W;
            for (int idx = warp; idx < total_pairs; idx += kWarps) {
              const int t = idx / W, dst = idx % W;
              if ((a.rep_nvalid[t] & 0xff) != 0) continue;
              uint4* d = reinterpret_cast<uint4*>(a.peers.rs[dst] + rs_half +
                                                  (size_t(a.rank) * TCAP + t) * H);
              for (int v = lane; v < h8; v += 32) d[v] = make_uint4(0, 0, 0, 0);
            }
          } else {
            for (int t = warp; t < a.T; t += kWarps) {
              if ((a.rep_nvalid[t] & 0xff) != 0) continue;
              const int home = t % W, t_loc = t / W;
              uint4* d = reinterpret_cast<uint4*>(a.peers.rs[home] + rs_half +
                                                  (size_t(a.rank) * TCAP + t_loc) * H);
              for (int v = lane; v < h8; v += 32) d[v] = make_uint4(0, 0, 0, 0);
            }
          }
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
          const int ntiles_sh0 = a.has_shared ? (a.T + kTileN - 1) / kTileN : 0;
          const int total_n2 = (gmap->tiles_prefix[E] + ntiles_sh0) * s_kc.nblk2;
          if (atomic_add_acq_rel_gpu(ctr + kCtrL2Done, 1) == total_n2) {
            for (int w = 0; w < W; ++w) st_release_sys(a.peers.rs_flag[w] + a.rank, epoch);
            stamp_set(15);
          }
        }
      } else {
        if (threadIdx.x == 0) {
          s_ok = wait_ge(ctr + kCtrMapReady, epoch, false) ? 1 : 0;
          if (!s_ok) {
            atomicExch(ctr + kCtrErr, kErrMapWait);
            atomicAdd(ctr + kCtrErrCount, 1);
          }
        }
        __syncthreads();
        stamp_set(10);
        if (!s_ok) goto exit_kernel;
      }
    } else {
      // =========================================================================
      // DP-INPUT MODE: LL fence-free routes + route/token-first + early-exit pf
      // =========================================================================
      const int ll_cap = TCAP < kLlMaxT ? TCAP : kLlMaxT;
      const int tok_words = TOPK;
      const int ll_stride = 1 + ll_cap * tok_words;
      const size_t ll_half = size_t(epoch & 1) * W * ll_stride;
      const unsigned long long tag = static_cast<unsigned long long>(ep32) << 32;
      const uint16_t ep16_rt = make_ep16(epoch);
      const unsigned long long tag16_rt = static_cast<unsigned long long>(ep16_rt) << 48;

      if (is_ctrl) {
        // -------- 1a. Push this rank's routes FIRST (t = 0.0 us)
        if (a.T <= ll_cap) {
          // Compact ep16 1-u64-per-(t,k) fence-free route exchange + self-skip local L2 rb write
          int* const s_ids = reinterpret_cast<int*>(&s_tile[0][0]);
          int* const s_wb = s_ids + kLlMaxT * kMaxTopk;
          int* const rb_self = a.peers.route[a.rank] + rhalf + a.rank * RS;
          if (threadIdx.x == 0) rb_self[0] = a.T;
          for (int t = threadIdx.x; t < a.T; t += blockDim.x) {
            int64_t raw[kMaxTopk];
            int wb_loc[kMaxTopk];
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k)
              if (k < TOPK) {
                raw[k] = a.topk_ids[size_t(t) * TOPK + k];
                wb_loc[k] = __float_as_int(a.topk_w[size_t(t) * TOPK + k]);
                s_wb[t * TOPK + k] = wb_loc[k];
              }
            int nv_loc = 0;
            int* const r_loc = rb_self + 1 + t * REC;
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k)
              if (k < TOPK) {
                bool ok = raw[k] >= 0 && raw[k] < int64_t(E);
#pragma unroll
                for (int j = 0; j < k; ++j) ok &= raw[j] != raw[k];
                const int eid = ok ? int(raw[k]) : -1;
                s_ids[t * TOPK + k] = eid;
                r_loc[k] = eid;
                r_loc[TOPK + k] = wb_loc[k];
                nv_loc += ok;
              }
            r_loc[2 * TOPK] = nv_loc;
          }
          __syncthreads();
          const int n_rem = W - 1;
          const int nwords = 1 + a.T * tok_words;
          for (int u = threadIdx.x; u < n_rem * nwords; u += blockDim.x) {
            const int ri = u / nwords, j = u % nwords;
            const int dst = (ri < a.rank) ? ri : (ri + 1);
            unsigned long long val;
            if (j == 0) {
              val = tag | static_cast<unsigned long long>(uint32_t(a.T));
            } else {
              const int jj = j - 1;
              const uint16_t id16 = static_cast<uint16_t>(static_cast<int16_t>(s_ids[jj]));
              const uint32_t wb32 = static_cast<uint32_t>(s_wb[jj]);
              val = tag16_rt | static_cast<unsigned long long>(id16) |
                    (static_cast<unsigned long long>(wb32) << 16);
            }
            st_relaxed_sys_u64(a.peers.ll_route[dst] + ll_half + size_t(a.rank) * ll_stride + j,
                               val);
          }
          stamp_set(12);
          stamp_set(8);
          __syncthreads();
        } else {
          // Bulk route push for T > ll_cap (fenced, signalled via ll_hdr bit 31 to remote peers)
          for (int t = threadIdx.x; t < a.T; t += blockDim.x) {
            int64_t raw[kMaxTopk];
            int ids[kMaxTopk], wbits[kMaxTopk];
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k)
              if (k < TOPK) {
                raw[k] = a.topk_ids[size_t(t) * TOPK + k];
                wbits[k] = __float_as_int(a.topk_w[size_t(t) * TOPK + k]);
              }
            int n = 0;
#pragma unroll
            for (int k = 0; k < kMaxTopk; ++k)
              if (k < TOPK) {
                bool ok = raw[k] >= 0 && raw[k] < int64_t(E);
#pragma unroll
                for (int j = 0; j < k; ++j) ok &= raw[j] != raw[k];
                ids[k] = ok ? int(raw[k]) : -1;
                n += ok;
              }
            for (int dst = 0; dst < W; ++dst) {
              int* r = a.peers.route[dst] + rhalf + a.rank * RS + 1 + t * REC;
#pragma unroll
              for (int k = 0; k < kMaxTopk; ++k)
                if (k < TOPK) {
                  r[k] = ids[k];
                  r[TOPK + k] = wbits[k];
                }
              r[2 * TOPK] = n;
            }
          }
          if (threadIdx.x < W) a.peers.route[threadIdx.x][rhalf + a.rank * RS] = a.T;
          stamp_set(12);
          __threadfence_system();
          __syncthreads();
          if (threadIdx.x < W && int(threadIdx.x) != a.rank)
            st_release_sys_u64(
                a.peers.ll_route[threadIdx.x] + ll_half + size_t(a.rank) * ll_stride,
                tag | 0x80000000ull | static_cast<unsigned long long>(uint32_t(a.T)));
          stamp_set(8);
          __syncthreads();
        }
        if (threadIdx.x == 0) st_release_gpu(ctr + kCtrRouteSent, epoch);
      }

      // Per-(t, dst) parallel bulk16B push CTAs when T * W fits in worker CTAs (T <= 256),
      // paired with t=0 kPfCtas=128 local HBM L2 weight prefetch on idle worker CTAs.
      const int n_tok_ctas = (s_kc.grid_x > 1) ? (s_kc.grid_x - 1) : 1;
      const int worker_id = (s_kc.grid_x > 1) ? (int(blockIdx.x) - 1) : 0;
      const bool use_dst_ctas =
          (W > 1 && s_kc.grid_x > 1 && a.T > 0 && a.T * W <= n_tok_ctas && a.T <= 256);
      const int active_tok_ctas = use_dst_ctas ? (a.T * W) : (a.T < n_tok_ctas ? a.T : n_tok_ctas);
      constexpr int kPfCtas = 32;
      if (!is_ctrl && a.pf_bytes > 0 && a.T > 0 && worker_id >= active_tok_ctas &&
          worker_id < active_tok_ctas + kPfCtas) {
        const int avail_pf = n_tok_ctas - active_tok_ctas;
        const int pf_workers = (avail_pf < kPfCtas) ? avail_pf : kPfCtas;
        const int pf_id = worker_id - active_tok_ctas;
        if (W > 1) {
          if (threadIdx.x == 0) {
            s_ok = wait_ge(ctr + kCtrRouteSent, epoch, false) ? 1 : 0;
            if (!s_ok) {
              atomicExch(ctr + kCtrErr, kErrRouteWait);
              atomicAdd(ctr + kCtrErrCount, 1);
            }
          }
          __syncthreads();
          if (!s_ok) goto exit_kernel;
        }
        __shared__ unsigned long long s_known[kMaxE / 64];
        __shared__ int s_nk;
        int* const s_klist = reinterpret_cast<int*>(&s_tile[0][0]);
        if (threadIdx.x < kMaxE / 64) s_known[threadIdx.x] = 0;
        __syncthreads();
        for (int u = threadIdx.x; u < a.T * TOPK; u += blockDim.x) {
          const int e = route_at(a, u / TOPK, u % TOPK);
          if (e >= 0) atomicOr(&s_known[e / 64], 1ull << (e % 64));
        }
        __syncthreads();
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
          const unsigned long long wd = s_known[e / 64];
          if ((wd >> (e % 64)) & 1ull) {
            int pos = __popcll(wd & ((1ull << (e % 64)) - 1ull));
            for (int q = 0; q < e / 64; ++q) pos += __popcll(s_known[q]);
            s_klist[pos] = e;
          }
        }
        if (threadIdx.x == 0) {
          int n = 0;
          for (int q = 0; q < (E + 63) / 64; ++q) n += __popcll(s_known[q]);
          s_nk = n;
        }
        __syncthreads();
        const int nk = s_nk;
        if (nk > 0) {
          const size_t seg[4] = {a.l1_stride, a.l1s_stride, a.pf_fc2 ? a.l2_stride : 0,
                                 a.pf_fc2 ? a.l2s_stride : 0};
          const size_t per = (seg[0] + seg[1] + seg[2] + seg[3]) & ~size_t(127);
          const size_t total = size_t(min(static_cast<unsigned long long>(per) * nk,
                                          static_cast<unsigned long long>(a.pf_bytes))) /
                               128;
          const size_t lpe = per / 128;
          __shared__ int s_rdy;
          const size_t step_l = size_t(pf_workers) * blockDim.x;
          const size_t total_b = (total + blockDim.x - 1) & ~size_t(blockDim.x - 1);
          int pf_iter = 0;
          for (size_t l = size_t(pf_id) * blockDim.x + threadIdx.x; l < total_b;
               l += step_l, ++pf_iter) {
            if ((pf_iter & 3) == 0) {
              __syncthreads();
              if (threadIdx.x == 0)
                s_rdy =
                    (static_cast<int>(static_cast<unsigned>(ld_acquire_gpu(ctr + kCtrMapReady)) -
                                      static_cast<unsigned>(s_epoch)) >= 0)
                        ? 1
                        : 0;
              __syncthreads();
              if (s_rdy) break;
            }
            if (l < total) {
              const int e = s_klist[l / lpe];
              size_t off = (l % lpe) * 128;
              const uint8_t* p;
              if (off < seg[0]) {
                p = a.l1 + size_t(e) * a.l1_stride + off;
              } else if ((off -= seg[0]) < seg[1]) {
                p = a.l1s + size_t(e) * a.l1s_stride + off;
              } else if ((off -= seg[1]) < seg[2]) {
                p = a.l2 + size_t(e) * a.l2_stride + off;
              } else {
                off -= seg[2];
                p = a.l2s + size_t(e) * a.l2s_stride + off;
              }
              asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
            }
          }
          __syncthreads();
        }
      }

      // -------- 2. Token all-gather on worker CTAs (or CTA 0 when gridDim.x == 1)
      if (!is_ctrl || s_kc.grid_x == 1) {
        uint8_t* const s_q = reinterpret_cast<uint8_t*>(&s_tile[0][0]);
        uint8_t* const s_sc = s_q + H;
        const int per = H / 16 + H / 256;

        auto quantize_tok = [&](int t) {
          for (int q = threadIdx.x; q < H / 32; q += blockDim.x) {
            if (a.x_bf16 != nullptr) {
              const uint4* b4 = reinterpret_cast<const uint4*>(a.x_bf16 + size_t(t) * H + q * 32);
              uint4 v[4];
              v[0] = b4[0];
              v[1] = b4[1];
              v[2] = b4[2];
              v[3] = b4[3];
              float amax = 0.f;
              float2 fs[16];
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  float2 f = __bfloat1622float2(p2[j]);
                  fs[k * 4 + j] = f;
                  amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
              }
              const float raw = amax * (1.0f / 448.0f);
              int e = 0;
              if (raw > 0.f) {
                const uint32_t bits = __float_as_uint(raw);
                e = int((bits >> 23) & 0xFFu);
                if ((bits & 0x7FFFFFu) != 0u) e += 1;
                if (e > 254) e = 254;
              }
              const float inv = (e == 0) ? 0.f : __uint_as_float(uint32_t(254 - e) << 23);
              uint4* dst_q8 = reinterpret_cast<uint4*>(s_q + q * 32);
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                uint32_t q4[4];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
#pragma unroll
                  for (int p = 0; p < 2; ++p) {
                    const float2 f0 = fs[(hh * 2 + k) * 4 + p * 2 + 0];
                    const float2 f1 = fs[(hh * 2 + k) * 4 + p * 2 + 1];
                    float s0, s1, s2, s3;
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(s0) : "f"(f0.x), "f"(inv));
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(s1) : "f"(f0.y), "f"(inv));
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(s2) : "f"(f1.x), "f"(inv));
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(s3) : "f"(f1.y), "f"(inv));
                    asm volatile(
                        "{\n"
                        " .reg .b16 h0, h1;\n"
                        " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
                        " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
                        " mov.b32 %0, {h0, h1};\n"
                        "}\n"
                        : "=r"(q4[k * 2 + p])
                        : "f"(s0), "f"(s1), "f"(s2), "f"(s3));
                  }
                }
                dst_q8[hh] = make_uint4(q4[0], q4[1], q4[2], q4[3]);
              }
              s_sc[q] = uint8_t(e);
            } else {
              const uint4* s4 = reinterpret_cast<const uint4*>(a.x + size_t(t) * H + q * 32);
              uint4* d4 = reinterpret_cast<uint4*>(s_q + q * 32);
              d4[0] = s4[0];
              d4[1] = s4[1];
              s_sc[q] = a.x_sf[size_t(t) * (H / 32) + q];
            }
          }
        };

        __shared__ int s_e[kMaxTopk], s_cnt_slot[kMaxTopk];
        auto ballot_slot = [&](int t) {
          if (threadIdx.x < TOPK) {
            s_e[threadIdx.x] = route_at(a, t, threadIdx.x);
            s_cnt_slot[threadIdx.x] = 0;
          }
          __syncthreads();
          for (int j0 = 0; j0 < t; j0 += blockDim.x) {
            const int j = j0 + threadIdx.x;
            int raw[kMaxTopk];
#pragma unroll
            for (int q = 0; q < kMaxTopk; ++q) {
              const int64_t v =
                  (q < TOPK && j < t) ? a.topk_ids[size_t(j) * TOPK + q] : int64_t(-1);
              raw[q] = (v >= 0 && v < int64_t(E)) ? int(v) : -1;
            }
            for (int k = 0; k < TOPK; ++k) {
              const int e = s_e[k];
              bool hit = false;
#pragma unroll
              for (int q = 0; q < kMaxTopk; ++q) hit |= e >= 0 && raw[q] == e;
              const unsigned b = __ballot_sync(0xffffffffu, hit);
              if (lane == 0 && b) atomicAdd(&s_cnt_slot[k], __popc(b));
            }
          }
          __syncthreads();
          if (threadIdx.x < TOPK)
            s_slot[threadIdx.x] = s_e[threadIdx.x] >= 0 ? s_cnt_slot[threadIdx.x] : -1;
          __syncthreads();
        };

        if (use_dst_ctas) {
          if (worker_id < a.T * W) {
            const int t = worker_id / W;
            const int dst = worker_id % W;
            quantize_tok(t);
            ballot_slot(t);
            if (dst == a.rank) {
              for (int q = threadIdx.x; q < per; q += blockDim.x) {
                uint8_t* d = a.peers.pool[a.rank] + (size_t(a.rank) * TCAP + t) * RX;
                if (q < H / 16)
                  reinterpret_cast<uint4*>(d)[q] = reinterpret_cast<const uint4*>(s_q)[q];
                else
                  reinterpret_cast<uint2*>(d + H)[q - H / 16] =
                      reinterpret_cast<const uint2*>(s_sc)[q - H / 16];
              }
              __threadfence();
              __syncthreads();
              if (threadIdx.x < TOPK) {
                const int k = threadIdx.x;
                const int e = s_e[k];
                if (s_slot[k] >= 0)
                  st_release_gpu_u64(
                      a.peers.list[a.rank] + (size_t(e) * W + a.rank) * TCAP + s_slot[k],
                      (ep48 << 16) | static_cast<unsigned long long>(t * 8 + k));
              }
              if (a.has_shared && threadIdx.x == 0)
                st_release_gpu_u64(a.peers.sh_flag[a.rank] + size_t(a.rank) * TCAP + t, ep48);
            } else {
              if (threadIdx.x == 0) {
                s_ok = wait_ge(ctr + kCtrRouteSent, epoch, false) ? 1 : 0;
                if (!s_ok) {
                  atomicExch(ctr + kCtrErr, kErrRouteWait);
                  atomicAdd(ctr + kCtrErrCount, 1);
                }
              }
              __syncthreads();
              if (!s_ok) goto exit_kernel;
              for (int q = threadIdx.x; q < per; q += blockDim.x) {
                uint8_t* d = a.peers.pool[dst] + (size_t(a.rank) * TCAP + t) * RX;
                if (q < H / 16)
                  reinterpret_cast<uint4*>(d)[q] = reinterpret_cast<const uint4*>(s_q)[q];
                else
                  reinterpret_cast<uint2*>(d + H)[q - H / 16] =
                      reinterpret_cast<const uint2*>(s_sc)[q - H / 16];
              }
              __threadfence_system();
              __syncthreads();
              if (threadIdx.x < TOPK) {
                const int k = threadIdx.x;
                const int e = s_e[k];
                if (s_slot[k] >= 0)
                  st_release_sys_u64(
                      a.peers.list[dst] + (size_t(e) * W + a.rank) * TCAP + s_slot[k],
                      (ep48 << 16) | static_cast<unsigned long long>(t * 8 + k));
              }
              if (a.has_shared && threadIdx.x == 0)
                st_release_sys_u64(a.peers.sh_flag[dst] + size_t(a.rank) * TCAP + t, ep48);
            }
            __syncthreads();
          }
        } else {
          bool route_waited = false;
          for (int t = worker_id; t < a.T; t += n_tok_ctas) {
            quantize_tok(t);
            bool done_slot = false;
            if constexpr (kTileN <= 16) {
              if (a.T <= 512) {
                ballot_slot(t);
                done_slot = true;
              }
            }
            if (!done_slot) {
              if (threadIdx.x < TOPK) {
                const int e = route_at(a, t, threadIdx.x);
                s_slot[threadIdx.x] = (e >= 0) ? atomicAdd(&gmap->slot_cnt[e], 1) : -1;
              }
              __syncthreads();
            }
            for (int q = threadIdx.x; q < per; q += blockDim.x) {
              uint8_t* d = a.peers.pool[a.rank] + (size_t(a.rank) * TCAP + t) * RX;
              if (q < H / 16)
                reinterpret_cast<uint4*>(d)[q] = reinterpret_cast<const uint4*>(s_q)[q];
              else
                reinterpret_cast<uint2*>(d + H)[q - H / 16] =
                    reinterpret_cast<const uint2*>(s_sc)[q - H / 16];
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x < TOPK) {
              const int k = threadIdx.x;
              const int e = route_at(a, t, k);
              if (s_slot[k] >= 0)
                st_release_gpu_u64(
                    a.peers.list[a.rank] + (size_t(e) * W + a.rank) * TCAP + s_slot[k],
                    (ep48 << 16) | static_cast<unsigned long long>(t * 8 + k));
            }
            if (a.has_shared && threadIdx.x == 0)
              st_release_gpu_u64(a.peers.sh_flag[a.rank] + size_t(a.rank) * TCAP + t, ep48);
            if (W > 1) {
              if (!route_waited) {
                if (threadIdx.x == 0) {
                  s_ok = wait_ge(ctr + kCtrRouteSent, epoch, false) ? 1 : 0;
                  if (!s_ok) {
                    atomicExch(ctr + kCtrErr, kErrRouteWait);
                    atomicAdd(ctr + kCtrErrCount, 1);
                  }
                }
                __syncthreads();
                if (!s_ok) goto exit_kernel;
                route_waited = true;
              }
              const int n_rem = W - 1;
              for (int u = threadIdx.x; u < n_rem * per; u += blockDim.x) {
                const int ri = u / per, q = u % per;
                const int dst = (ri < a.rank) ? ri : (ri + 1);
                uint8_t* d = a.peers.pool[dst] + (size_t(a.rank) * TCAP + t) * RX;
                if (q < H / 16)
                  reinterpret_cast<uint4*>(d)[q] = reinterpret_cast<const uint4*>(s_q)[q];
                else
                  reinterpret_cast<uint2*>(d + H)[q - H / 16] =
                      reinterpret_cast<const uint2*>(s_sc)[q - H / 16];
              }
              __threadfence_system();
              __syncthreads();
              if (threadIdx.x < TOPK * n_rem) {
                const int k = threadIdx.x / n_rem, ri = threadIdx.x % n_rem;
                const int dst = (ri < a.rank) ? ri : (ri + 1);
                const int e = route_at(a, t, k);
                if (s_slot[k] >= 0)
                  st_release_sys_u64(
                      a.peers.list[dst] + (size_t(e) * W + a.rank) * TCAP + s_slot[k],
                      (ep48 << 16) | static_cast<unsigned long long>(t * 8 + k));
              }
              if (a.has_shared && threadIdx.x < n_rem) {
                const int dst =
                    (int(threadIdx.x) < a.rank) ? int(threadIdx.x) : (int(threadIdx.x) + 1);
                st_release_sys_u64(a.peers.sh_flag[dst] + size_t(a.rank) * TCAP + t, ep48);
              }
            }
            __syncthreads();
          }
        }
        stamp_set(1);
      }

      // -------- 1b. CTA is_ctrl receives routes & builds L2-resident gmap; worker CTAs do
      // early-exit t=0 L2 weight prefetch while waiting for kCtrMapReady.
      if (is_ctrl) {
        __shared__ int s_tw[kMaxWorld], s_bulk[kMaxWorld];
        __shared__ int s_bulk_pre[kMaxWorld + 1], s_ll_pre[kMaxWorld + 1], s_ll_tpre[kMaxWorld + 1];
        __shared__ int s_ll_nv[kMaxWorld * kLlMaxT];
        if (threadIdx.x == 0) s_ok = 1;
        __syncthreads();
        // Acquire ll_hdr from remote peers concurrently; self rank reads local rb directly
        if (threadIdx.x < W) {
          if (int(threadIdx.x) == a.rank) {
            s_tw[threadIdx.x] = a.T;
            s_bulk[threadIdx.x] = 1;
          } else {
            unsigned long long hdr = 0;
            const unsigned long long* hp =
                a.peers.ll_route[a.rank] + ll_half + size_t(threadIdx.x) * ll_stride;
            if (!wait_ll_hdr_u64(hp, ep32, hdr)) {
              atomicExch(&s_ok, 0);
              s_tw[threadIdx.x] = 0;
              s_bulk[threadIdx.x] = 0;
            } else {
              s_bulk[threadIdx.x] = int((hdr >> 31) & 1ull);
              s_tw[threadIdx.x] = int(hdr & 0x7fffffffu);
            }
          }
        }
        __syncthreads();
        if (!s_ok) {
          if (threadIdx.x == 0) {
            atomicExch(ctr + kCtrErr, kErrRouteWait);
            atomicAdd(ctr + kCtrErrCount, 1);
            ctr[kCtrMapErr] = 1;
            __threadfence();
            st_release_gpu(ctr + kCtrMapReady, epoch);
          }
          goto exit_kernel;
        }
        constexpr int kSmemTileCap = kTileN * (kRows2 < 256 ? 256 : kRows2);
        const bool use_smem_cnt_hist = (kSmemCntCap > 0) && (W * E <= kSmemCntCap);
        const bool self_in_smem = (a.T <= ll_cap) && (s_kc.grid_x > 1) && use_smem_cnt_hist;
        if (threadIdx.x == 0) {
          s_bulk_pre[0] = 0;
          s_ll_pre[0] = 0;
          s_ll_tpre[0] = 0;
          int tw_sum = 0, max_tw = 0, min_tw = (W > 0) ? s_tw[0] : 0;
          gmap->tw_prefix[0] = 0;
          for (int w = 0; w < W; ++w) {
            const int tw = s_tw[w];
            if (tw > max_tw) max_tw = tw;
            if (tw < min_tw) min_tw = tw;
            gmap->tw[w] = tw;
            tw_sum += tw;
            gmap->tw_prefix[w + 1] = tw_sum;
            const int is_ll = (s_bulk[w] == 0) ? 1 : 0;
            const int is_bulk_scan = (w == a.rank && self_in_smem) ? 0 : (1 - is_ll);
            s_bulk_pre[w + 1] = s_bulk_pre[w] + is_bulk_scan * tw * TOPK;
            s_ll_pre[w + 1] = s_ll_pre[w] + is_ll * tw * tok_words;
            s_ll_tpre[w + 1] = s_ll_tpre[w] + is_ll * tw;
          }
          gmap->max_tw = max_tw;
          gmap->min_tw = min_tw;
          s_use_ll_rs =
              select_ll_rs_mode(TCAP, W, E, H, s_kc.grid_x, a.ll_rs_max_t, min_tw, max_tw);
        }
        __syncthreads();

        // Zero histogram in SMEM (s_cnt directly for kTileN<=16, s_tile for kTileN==32) BEFORE
        // unpacking ll_route so LL peers accumulate directly from registers (0 rb L2 reads!).
        const bool use_smem_tile_hist = !use_smem_cnt_hist && (W * E <= kSmemTileCap);
        const bool use_smem_hist = use_smem_cnt_hist || use_smem_tile_hist;
        int* const s_hist = use_smem_cnt_hist ? s_cnt : reinterpret_cast<int*>(&s_tile[0][0]);
        if (use_smem_hist) {
          for (int u = threadIdx.x; u < W * E; u += blockDim.x) s_hist[u] = 0;
        } else {
          for (int w = 0; w < W; ++w)
            for (int e = threadIdx.x; e < E; e += blockDim.x) gmap->cnt[w][e] = 0;
        }
        const int ll_tok_total = s_ll_tpre[W];
        for (int u = threadIdx.x; u < ll_tok_total; u += blockDim.x) s_ll_nv[u] = 0;
        __syncthreads();
        if (self_in_smem) {
          const int* const s_ids_self = reinterpret_cast<const int*>(&s_tile[0][0]);
          const int self_n = a.T * TOPK;
          for (int u = threadIdx.x; u < self_n; u += blockDim.x) {
            const int eid = s_ids_self[u];
            if (eid >= 0 && eid < E) atomicAdd(&s_hist[a.rank * E + eid], 1);
          }
        }

        // Unpack LL-mode peers concurrently into local L2 rb AND accumulate s_hist + s_ll_nv
        int* const rb_w = a.peers.route[a.rank] + rhalf;
        if (threadIdx.x < W && s_bulk[threadIdx.x] == 0) rb_w[threadIdx.x * RS] = s_tw[threadIdx.x];
        const int ll_total = s_ll_pre[W];
        for (int u = threadIdx.x; u < ll_total; u += blockDim.x) {
          int w = 0;
          while (u >= s_ll_pre[w + 1]) ++w;
          const int j = u - s_ll_pre[w];
          unsigned long long val = 0;
          unsigned long long* wp_ll =
              a.peers.ll_route[a.rank] + ll_half + size_t(w) * ll_stride + 1 + j;
          if (!wait_ll_word_u64_16(wp_ll, ep16_rt, val)) {
            atomicExch(&s_ok, 0);
          } else {
            st_relaxed_gpu_u64(wp_ll, 0ull);
            const int t = j / TOPK, k = j % TOPK;
            const int eid = static_cast<int>(static_cast<int16_t>(val & 0xffffull));
            const uint32_t wb32 = static_cast<uint32_t>((val >> 16) & 0xffffffffull);
            rb_w[w * RS + 1 + t * REC + k] = eid;
            rb_w[w * RS + 1 + t * REC + TOPK + k] = static_cast<int>(wb32);
            if (eid >= 0 && eid < E) {
              if (use_smem_hist)
                atomicAdd(&s_hist[w * E + eid], 1);
              else
                atomicAdd(&gmap->cnt[w][eid], 1);
              atomicAdd(&s_ll_nv[s_ll_tpre[w] + t], 1);
            }
          }
        }
        __syncthreads();
        if (!s_ok) {
          if (threadIdx.x == 0) {
            atomicExch(ctr + kCtrErr, kErrRouteWait);
            atomicAdd(ctr + kCtrErrCount, 1);
            ctr[kCtrMapErr] = 1;
            __threadfence();
            st_release_gpu(ctr + kCtrMapReady, epoch);
          }
          goto exit_kernel;
        }
        for (int u = threadIdx.x; u < ll_tok_total; u += blockDim.x) {
          int w = 0;
          while (u >= s_ll_tpre[w + 1]) ++w;
          const int t = u - s_ll_tpre[w];
          rb_w[w * RS + 1 + t * REC + 2 * TOPK] = s_ll_nv[u];
        }
        stamp_set(9);

        // Only scan rb for bulk peers (completely skipped when all peers are LL, i.e., B <= 32)
        const int nbulk = s_bulk_pre[W];
        if (nbulk > 0) {
          constexpr int kBatch = 8;
          for (int u0 = threadIdx.x; u0 < nbulk; u0 += kBatch * blockDim.x) {
            int ev[kBatch], wv[kBatch];
#pragma unroll
            for (int b = 0; b < kBatch; ++b) {
              const int u = u0 + b * blockDim.x;
              ev[b] = -1;
              wv[b] = 0;
              if (u < nbulk) {
                int w = 0;
                while (u >= s_bulk_pre[w + 1]) ++w;
                const int v = u - s_bulk_pre[w];
                wv[b] = w;
                ev[b] = __ldcg(rb + w * RS + 1 + (v / TOPK) * REC + v % TOPK);
              }
            }
#pragma unroll
            for (int b = 0; b < kBatch; ++b)
              if (ev[b] >= 0 && ev[b] < E) {
                if (use_smem_hist)
                  atomicAdd(&s_hist[wv[b] * E + ev[b]], 1);
                else
                  atomicAdd(&gmap->cnt[wv[b]][ev[b]], 1);
              }
          }
          __syncthreads();
        }

        if (use_smem_hist) {
          if ((E & 3) == 0) {
            const int e4 = E >> 2;
            for (int w = 0; w < W; ++w)
              for (int c = threadIdx.x; c < e4; c += blockDim.x)
                reinterpret_cast<uint4*>(&gmap->cnt[w][0])[c] =
                    reinterpret_cast<const uint4*>(&s_hist[w * E])[c];
          } else {
            for (int w = 0; w < W; ++w)
              for (int e = threadIdx.x; e < E; e += blockDim.x) gmap->cnt[w][e] = s_hist[w * E + e];
          }
          for (int e = threadIdx.x; e < E; e += blockDim.x) {
            int n = 0;
            for (int w = 0; w < W; ++w) n += s_hist[w * E + e];
            s_ne[e] = n;
            gmap->ne[e] = n;
          }
        } else {
          for (int e = threadIdx.x; e < E; e += blockDim.x) {
            int n = 0;
            for (int w = 0; w < W; ++w) n += gmap->cnt[w][e];
            s_ne[e] = n;
            gmap->ne[e] = n;
          }
        }
        __syncthreads();
        if (warp == 0) {
          int tiles_sum = 0;
          for (int base = 0; base < E; base += 32) {
            const int e = base + lane;
            const int n = (e < E) ? s_ne[e] : 0;
            int incl = (n + kTileN - 1) / kTileN;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int v = __shfl_up_sync(0xffffffffu, incl, o);
              if (lane >= o) incl += v;
            }
            if (e < E) {
              const int tp = tiles_sum + incl;
              s_tiles_prefix[e + 1] = tp;
              gmap->tiles_prefix[e + 1] = tp;
            }
            tiles_sum += __shfl_sync(0xffffffffu, incl, 31);
          }
          if (lane == 0) {
            s_tiles_prefix[0] = 0;
            gmap->tiles_prefix[0] = 0;
          }
        }
        if (threadIdx.x == 0) ctr[kCtrMapErr] = 0;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) st_release_gpu(ctr + kCtrMapReady, epoch);
        stamp_set(10);

        // Zero-route tokens (only possible when !has_shared): push zero BF16 partials in parallel
        if (s_use_ll_rs == 1) {
          if (!a.has_shared) {
            const int ll_rs_cap = (TCAP < kLlRsMaxT) ? TCAP : kLlRsMaxT;
            const size_t ll_rs_half = size_t(epoch & 1) * W * ll_rs_cap * (H / 2);
            const unsigned long long rs_tag = static_cast<unsigned long long>(make_ep32_rs(epoch))
                                              << 32;
            const int h2 = H / 2;
            for (int w = 0; w < W; ++w) {
              const int tw = s_tw[w];
              const bool is_ll_w = (s_bulk[w] == 0);
              for (int t = warp; t < tw; t += kWarps) {
                const int nv = is_ll_w ? s_ll_nv[s_ll_tpre[w] + t]
                                       : __ldcg(rb + w * RS + 1 + t * REC + 2 * TOPK);
                if (nv != 0) continue;
                unsigned long long* dst =
                    a.peers.ll_rs[w] + ll_rs_half + (size_t(a.rank) * ll_rs_cap + t) * h2;
                const int h4 = h2 >> 1;
                if (w == a.rank) {
                  for (int q2 = lane; q2 < h4; q2 += 32)
                    st_relaxed_gpu_v2_u64(dst + q2 * 2, rs_tag, rs_tag);
                } else {
                  for (int q2 = lane; q2 < h4; q2 += 32)
                    st_relaxed_sys_v2_u64(dst + q2 * 2, rs_tag, rs_tag);
                }
              }
            }
          }
          __syncthreads();
        } else if (s_use_ll_rs == 2) {
          if (!a.has_shared) {
            const int ll_rs_cap = (TCAP < kLlRsMaxT) ? TCAP : kLlRsMaxT;
            const int ll_rs_words = (H / 8) * 3;
            const size_t ll_rs_half = size_t(epoch & 1) * W * ll_rs_cap * ll_rs_words;
            const unsigned long long tag16_rs = static_cast<unsigned long long>(make_ep16_rs(epoch))
                                                << 48;
            for (int w = 0; w < W; ++w) {
              const int tw = s_tw[w];
              const bool is_ll_w = (s_bulk[w] == 0);
              for (int t = warp; t < tw; t += kWarps) {
                const int nv = is_ll_w ? s_ll_nv[s_ll_tpre[w] + t]
                                       : __ldcg(rb + w * RS + 1 + t * REC + 2 * TOPK);
                if (nv != 0) continue;
                unsigned long long* dst =
                    a.peers.ll_rs[w] + ll_rs_half + (size_t(a.rank) * ll_rs_cap + t) * ll_rs_words;
                if (w == a.rank) {
                  for (int q = lane; q < ll_rs_words; q += 32)
                    st_relaxed_gpu_u64(dst + q, tag16_rs);
                } else {
                  for (int q = lane; q < ll_rs_words; q += 32)
                    st_relaxed_sys_u64(dst + q, tag16_rs);
                }
              }
            }
          }
          __syncthreads();
        } else {
          bool wrote_zero = false;
          if (!a.has_shared) {
            const int h8 = H / 8;
            for (int w = 0; w < W; ++w) {
              const int tw = s_tw[w];
              const bool is_ll_w = (s_bulk[w] == 0);
              for (int t = warp; t < tw; t += kWarps) {
                const int nv = is_ll_w ? s_ll_nv[s_ll_tpre[w] + t]
                                       : __ldcg(rb + w * RS + 1 + t * REC + 2 * TOPK);
                if (nv != 0) continue;
                wrote_zero = true;
                uint4* dst = reinterpret_cast<uint4*>(a.peers.rs[w] + rs_half +
                                                      (size_t(a.rank) * TCAP + t) * H);
                for (int v = lane; v < h8; v += 32) dst[v] = make_uint4(0, 0, 0, 0);
              }
            }
          }
          if (__syncthreads_or(wrote_zero)) {
            __threadfence_system();
            __syncthreads();
          }
          if (threadIdx.x == 0) {
            const int ntiles_sh0 = a.has_shared ? (gmap->tw_prefix[W] + kTileN - 1) / kTileN : 0;
            const int total_n2 = (s_tiles_prefix[E] + ntiles_sh0) * s_kc.nblk2;
            s_ndone = (atomic_add_acq_rel_gpu(ctr + kCtrL2Done, 1) == total_n2) ? 1 : 0;
          }
          __syncthreads();
          if (s_ndone) {
            if (threadIdx.x < W) {
              if (int(threadIdx.x) == a.rank)
                st_release_gpu(a.peers.rs_flag[a.rank] + a.rank, epoch);
              else
                st_release_sys(a.peers.rs_flag[threadIdx.x] + a.rank, epoch);
            }
            stamp_set(15);
          }
          __syncthreads();
        }
      } else {
        if (threadIdx.x == 0) {
          s_ok = wait_ge(ctr + kCtrMapReady, epoch, false) ? 1 : 0;
          if (!s_ok) {
            atomicExch(ctr + kCtrErr, kErrMapWait);
            atomicAdd(ctr + kCtrErrCount, 1);
          } else if (__ldcg(ctr + kCtrMapErr) != 0) {
            s_ok = 0;
          } else {
            const int max_tw = __ldcg(&gmap->max_tw);
            const int min_tw = __ldcg(&gmap->min_tw);
            s_use_ll_rs =
                select_ll_rs_mode(TCAP, W, E, H, s_kc.grid_x, a.ll_rs_max_t, min_tw, max_tw);
          }
        }
        __syncthreads();
        stamp_set(9);
        stamp_set(10);
        if (!s_ok) goto exit_kernel;
      }
    }
  }  // end Phase 1 & 2 scope (frees epoch/ep48/rb/rs_half/RX/REC/RS regs before Phase 3!)

  // ===========================================================================
  // PHASE 3: PERSISTENT WORK QUEUE (Shared FC1 -> Routed FC1 -> Shared FC2 -> Routed FC2)
  // ===========================================================================
  {
    struct P3Cfg {
      int ntiles, T_all, ntiles_sh, ksi, nk1, n1, sh_split1, sh_rows1, nblk1_sh, n1_sh, n2, n2_sh,
          total_n2, total_items;
    };
    struct ItemDesc {
      int l1, is_sh, e, tile, tile_g, rbk, kq, ne, ntok, sp1, rows1, wpb, Kp;
    };
    __shared__ P3Cfg s_p3;
    __shared__ ItemDesc s_cur;
    // DP CTA 0 already populated s_tiles_prefix, s_ne, and s_cnt in Phase 1b;
    // worker CTAs (and replicated mode) load once from L2 with vectorized uint4 s_cnt reads.
    const bool use_smem_cnt = (kSmemCntCap > 0) && (!a.replicated && W * E <= kSmemCntCap);
    if (blockIdx.x != 0 || a.replicated) {
      for (int e = threadIdx.x; e <= E; e += blockDim.x)
        s_tiles_prefix[e] = __ldcg(&gmap->tiles_prefix[e]);
      for (int e = threadIdx.x; e < E; e += blockDim.x) s_ne[e] = __ldcg(&gmap->ne[e]);
      if constexpr (kSmemCntCap > 0) {
        if (use_smem_cnt) {
          if ((E & 3) == 0) {
            const int e4 = E >> 2;
            for (int w = 0; w < W; ++w)
              for (int c = threadIdx.x; c < e4; c += blockDim.x)
                reinterpret_cast<uint4*>(&s_cnt[w * E])[c] =
                    reinterpret_cast<const uint4*>(&gmap->cnt[w][0])[c];
          } else {
            for (int w = 0; w < W; ++w)
              for (int e = threadIdx.x; e < E; e += blockDim.x)
                s_cnt[w * E + e] = __ldcg(&gmap->cnt[w][e]);
          }
        }
      }
    }
    if (threadIdx.x == 0) {
      const int ntiles = __ldcg(&gmap->tiles_prefix[E]);
      const int T_all = a.replicated ? a.T : __ldcg(&gmap->tw_prefix[W]);
      const int ntiles_sh = a.has_shared ? (T_all + kTileN - 1) / kTileN : 0;
      const int ksi = (a.ksi > 1 && ntiles * kTileN <= a.f1rows) ? a.ksi : 1;
      const int nk1 = s_kc.nblk1 * ksi;
      const int n1 = ntiles * nk1;
      const int sh_split1 = ((ntiles_sh > 0 && ntiles_sh <= 4) ||
                             (a.has_shared && ((2 * a.I_sh) % kRowsPerItem != 0)))
                                ? 2
                                : a.split1;
      const int sh_rows1 = kRowsPerItem / sh_split1;
      const int nblk1_sh = a.has_shared ? (2 * a.I_sh / sh_rows1) : 0;
      const int n1_sh = ntiles_sh * nblk1_sh;
      const int n2 = ntiles * s_kc.nblk2;
      const int n2_sh = ntiles_sh * s_kc.nblk2;
      s_p3 = {ntiles,   T_all,    ntiles_sh, ksi, nk1,   n1,         sh_split1,
              sh_rows1, nblk1_sh, n1_sh,     n2,  n2_sh, n2 + n2_sh, n1 + n1_sh + n2 + n2_sh};
      s_cta_wrote_rs = 0;
      s_cta_fc2_done = 0;
    }
    __syncthreads();

    // Static first-item L2 prefetch only in DP mode (hides wait_entry latency for remote tokens;
    // covers full Kp/2 up to 2048 B so all active local+remote experts warm W13 before FC1).
    if (!a.replicated && int(blockIdx.x) >= s_p3.n1_sh && int(blockIdx.x) < s_p3.n1_sh + s_p3.n1) {
      const int li = int(blockIdx.x) - s_p3.n1_sh;
      const int tile_g = li / s_p3.nk1, rbk = (li % s_p3.nk1) / s_p3.ksi, kq = li % s_p3.ksi;
      const int e = expert_of_tile_smem(s_tiles_prefix, E, tile_g);
      const int wpb = kWarps / a.split1;
      const int nb0 = (rbk * s_kc.rows1) / 16 + warp % wpb;
      const int kp = warp / wpb, Kp = H / (a.split1 * s_p3.ksi);
      if (lane < 16) {
        const char* base = reinterpret_cast<const char*>(a.l1 + size_t(e) * a.l1_stride +
                                                         size_t(nb0 * 16 + lane) * (H / 2) +
                                                         size_t(kq * a.split1 + kp) * Kp / 2);
        const int pf_lim = (Kp / 2 < 512) ? (Kp / 2) : 512;
        for (int off = 0; off < pf_lim; off += 128)
          asm volatile("prefetch.global.L2 [%0];" ::"l"(base + off));
      }
    }

    const int g = lane / 4, c = lane % 4;
    bool first = true;
    while (true) {
      if (threadIdx.x == 0) {
        const int item = first ? int(blockIdx.x) : s_kc.grid_x + atomicAdd(ctr + kCtrQueue, 1);
        s_item = item;
        if (item < s_p3.total_items) {
          if (a.stamps) s_st[7] += 1;
          const int l1_i = item < (s_p3.n1_sh + s_p3.n1) ? 1 : 0;
          const int sh_i = l1_i ? (item < s_p3.n1_sh ? 1 : 0)
                                : (item < s_p3.n1_sh + s_p3.n1 + s_p3.n2_sh ? 1 : 0);
          int tile_g = 0, rbk = 0, kq = 0, e = 0, tile = 0, ne = 0, ntok = 0;
          if (l1_i) {
            if (sh_i) {
              tile = item / s_p3.nblk1_sh;
              rbk = item % s_p3.nblk1_sh;
              ntok = min(kTileN, s_p3.T_all - tile * kTileN);
            } else {
              const int li = item - s_p3.n1_sh;
              tile_g = li / s_p3.nk1;
              rbk = (li % s_p3.nk1) / s_p3.ksi;
              kq = li % s_p3.ksi;
              e = expert_of_tile_smem(s_tiles_prefix, E, tile_g);
              tile = tile_g - s_tiles_prefix[e];
              ne = s_ne[e];
              ntok = min(kTileN, ne - tile * kTileN);
            }
          } else {
            if (sh_i) {
              const int li = item - (s_p3.n1_sh + s_p3.n1);
              if (a.rbmajor) {
                rbk = li / s_p3.ntiles_sh;
                tile = li % s_p3.ntiles_sh;
              } else {
                tile = li / s_kc.nblk2;
                rbk = li % s_kc.nblk2;
              }
              ntok = min(kTileN, s_p3.T_all - tile * kTileN);
            } else {
              const int li = item - (s_p3.n1_sh + s_p3.n1 + s_p3.n2_sh);
              if (a.rbmajor) {
                rbk = li / s_p3.ntiles;
                tile_g = li % s_p3.ntiles;
              } else {
                tile_g = li / s_kc.nblk2;
                rbk = li % s_kc.nblk2;
              }
              e = expert_of_tile_smem(s_tiles_prefix, E, tile_g);
              tile = tile_g - s_tiles_prefix[e];
              ne = s_ne[e];
              ntok = min(kTileN, ne - tile * kTileN);
            }
          }
          const int sp1_i = sh_i ? s_p3.sh_split1 : a.split1;
          const int ksi_i = sh_i ? 1 : s_p3.ksi;
          s_cur = {l1_i,
                   sh_i,
                   e,
                   tile,
                   tile_g,
                   rbk,
                   kq,
                   ne,
                   ntok,
                   sp1_i,
                   sh_i ? s_p3.sh_rows1 : s_kc.rows1,
                   kWarps / sp1_i,
                   H / (sp1_i * ksi_i)};
        }
      }
      first = false;
      __syncthreads();
      if (s_item >= s_p3.total_items) break;

      // ---- Item readiness wait / metadata load
      if (s_cur.l1) {
        const unsigned long long tw0 = a.stamps ? gtime() : 0ull;
        int4 tm = make_int4(0, 0, 0, 0);
        if (!s_cur.is_sh) {
          if (threadIdx.x < s_cur.ntok) {
            if (a.replicated) {
              const int meta = __ldcg(a.rep_tok + __ldcg(&gmap->tok_prefix[s_cur.e]) +
                                      s_cur.tile * kTileN + threadIdx.x);
              const int t = meta >> 3, rk = meta & 7;
              s_meta[threadIdx.x] = t;
              if (s_cur.rbk == 0 && s_cur.kq == 0) {
                const int nv = (__ldcg(a.rep_nvalid + t) & 0xff) + (a.has_shared ? 1 : 0);
                tm = make_int4(t, __float_as_int(a.topk_w[size_t(t) * TOPK + rk]), nv, rk);
              }
            } else {
              int w, i;
              if constexpr (kSmemCntCap > 0) {
                if (use_smem_cnt)
                  token_src_smem(s_cnt, E, s_cur.e, s_cur.tile * kTileN + threadIdx.x, W, w, i);
                else
                  token_src(gmap, s_cur.e, s_cur.tile * kTileN + threadIdx.x, W, w, i);
              } else {
                token_src(gmap, s_cur.e, s_cur.tile * kTileN + threadIdx.x, W, w, i);
              }
              const int meta =
                  wait_entry(a.peers.list[a.rank] + (size_t(s_cur.e) * W + w) * TCAP + i, s_ep48);
              if (meta < 0) {
                atomicExch(ctr + kCtrErr, kErrDispatchWait);
                atomicAdd(ctr + kCtrErrCount, 1);
                s_ok = 0;
              }
              const int t = meta >= 0 ? (meta >> 3) : 0;
              const int rk = meta >= 0 ? (meta & 7) : 0;
              s_meta[threadIdx.x] = w * TCAP + t;
              if (s_cur.rbk == 0 && s_cur.kq == 0 && meta >= 0) {
                const int* rec = s_kc.rb + w * s_kc.RS + 1 + t * s_kc.REC;
                const int nv = __ldcg(rec + 2 * TOPK) + (a.has_shared ? 1 : 0);
                tm = make_int4(w * TCAP + t, __ldcg(rec + TOPK + rk), nv, rk);
              }
            }
          }
          __syncthreads();
          if (a.stamps && threadIdx.x == 0) {
            s_st[6] += gtime() - tw0;
            if (!s_st[2]) s_st[2] = gtime();
          }
          if (!s_ok) goto exit_kernel;
          if (s_cur.rbk == 0 && s_cur.kq == 0 && threadIdx.x < s_cur.ntok)
            a.tmeta[size_t(s_cur.tile_g) * kTileN + threadIdx.x] = tm;
        } else {
          if (threadIdx.x < s_cur.ntok) {
            const int j = s_cur.tile * kTileN + threadIdx.x;
            if (a.replicated) {
              s_meta[threadIdx.x] = j;
            } else {
              int w, t;
              sh_token_src(gmap, j, W, w, t);
              if (!wait_u64_eq(a.peers.sh_flag[a.rank] + size_t(w) * TCAP + t, s_ep48)) {
                atomicExch(ctr + kCtrErr, kErrShWait);
                atomicAdd(ctr + kCtrErrCount, 1);
                s_ok = 0;
              }
              s_meta[threadIdx.x] = w * TCAP + t;
            }
          }
          __syncthreads();
          if (a.stamps && threadIdx.x == 0) {
            s_st[6] += gtime() - tw0;
            if (!s_st[2]) s_st[2] = gtime();
          }
          if (!s_ok) goto exit_kernel;
        }
      } else {
        const unsigned long long tw0 = a.stamps ? gtime() : 0ull;
        if (threadIdx.x == 0) {
          const int need =
              s_cur.is_sh ? s_p3.n1_sh : (((s_cur.ne + kTileN - 1) / kTileN) * s_kc.nblk1);
          const int* cptr = s_cur.is_sh ? (ctr + kCtrL1Sh) : (ctr + kCtrL1 + s_cur.e);
          if (!wait_ge(cptr, need, false)) {
            atomicExch(ctr + kCtrErr, kErrL1Wait);
            atomicAdd(ctr + kCtrErrCount, 1);
            s_ok = 0;
          }
        }
        __syncthreads();
        if (a.stamps && threadIdx.x == 0) {
          s_st[6] += gtime() - tw0;
          if (!s_st[14]) s_st[14] = gtime();
        }
        if (!s_ok) goto exit_kernel;
      }

      // ---- Compute
      if (s_cur.l1) {
        float acc[1][NH][4];
        const int wpb = s_cur.wpb;
        const int blk = warp % wpb, kp = warp / wpb;
        const int Kp = s_cur.Kp;
        const int nb0 = (s_cur.rbk * s_cur.rows1) / 16 + blk;
        int row_idx[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h)
          row_idx[h] = s_meta[(h * 8 + g < s_cur.ntok) ? (h * 8 + g) : 0];
        const uint8_t* const xb = a.replicated ? a.x : a.peers.pool[a.rank];
        const size_t xst = a.replicated ? size_t(H) : s_kc.RX;
        const uint8_t* const xsb = a.replicated ? a.x_sf : (a.peers.pool[a.rank] + H);
        const size_t xsst = a.replicated ? size_t(uint32_t(H) >> 5) : s_kc.RX;
        if (s_cur.is_sh && a.sh_fp8) {
          item_gemm_fp8<NH, 1>(acc, a.sh_l1, reinterpret_cast<const uint32_t*>(a.sh_l1s), nb0, H,
                               kp * Kp, Kp, xb, xst, xsb, xsst, row_idx, lane);
        } else {
          const uint8_t* w1_ptr = s_cur.is_sh ? a.sh_l1 : (a.l1 + size_t(s_cur.e) * a.l1_stride);
          const uint32_t* w1s_ptr = reinterpret_cast<const uint32_t*>(
              s_cur.is_sh ? a.sh_l1s : (a.l1s + size_t(s_cur.e) * a.l1s_stride));
          item_gemm<NH, 1>(acc, w1_ptr, w1s_ptr, nb0, H, (s_cur.kq * s_cur.sp1 + kp) * Kp, Kp, xb,
                           xst, xsb, xsst, row_idx, lane);
        }
        if (s_cur.sp1 > 1) {
          float* red = &s_tile[0][0];
          if (kp > 0) {
#pragma unroll
            for (int h = 0; h < NH; ++h)
#pragma unroll
              for (int q = 0; q < 4; ++q)
                red[(((kp - 1) * wpb + blk) * NH * 4 + h * 4 + q) * 32 + lane] = acc[0][h][q];
          }
          __syncthreads();
          if (kp == 0) {
            for (int p = 1; p < s_cur.sp1; ++p)
#pragma unroll
              for (int h = 0; h < NH; ++h)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                  acc[0][h][q] += red[(((p - 1) * wpb + blk) * NH * 4 + h * 4 + q) * 32 + lane];
          }
          __syncthreads();
        }
        const size_t row0 = size_t(s_cur.is_sh ? s_cur.tile : s_cur.tile_g) * kTileN;
        if (!s_cur.is_sh && s_p3.ksi > 1) {
          const size_t slot = size_t(a.f1rows) * (2 * I);
          float* f1 = a.f1acc + row0 * (2 * I) + s_cur.rbk * s_cur.rows1 + blk * 16 + g;
          if (kp == 0) {
            float* f1_kq = f1 + s_cur.kq * slot;
#pragma unroll
            for (int th = 0; th < NH; ++th)
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int tok_r = th * 8 + 2 * c + h;
                if (tok_r < s_cur.ntok) {
                  float* p0 = f1_kq + size_t(tok_r) * (2 * I);
                  __stcg(p0, acc[0][th][h]);
                  __stcg(p0 + 8, acc[0][th][2 + h]);
                }
              }
          }
          __threadfence();
          __syncthreads();
          if (threadIdx.x == 0) {
            int* cnt = a.f1cnt + s_cur.tile_g * s_kc.nblk1 + s_cur.rbk;
            s_ndone = atomicAdd(cnt, 1) == s_p3.ksi - 1;
            if (s_ndone) *cnt = 0;
          }
          __syncthreads();
          if (!s_ndone) {
            __syncthreads();
            continue;
          }
          __threadfence();
          if (kp == 0) {
#pragma unroll
            for (int th = 0; th < NH; ++th)
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int tok_r = th * 8 + 2 * c + h;
                if (tok_r < s_cur.ntok) {
                  const float* p0 = f1 + size_t(tok_r) * (2 * I);
                  float v0 = acc[0][th][h], v1 = acc[0][th][2 + h];
                  for (int z = 0; z < s_p3.ksi; ++z) {
                    if (z != s_cur.kq) {
                      v0 += __ldcg(p0 + z * slot);
                      v1 += __ldcg(p0 + 8 + z * slot);
                    }
                  }
                  acc[0][th][h] = v0;
                  acc[0][th][2 + h] = v1;
                }
              }
          }
        }
        const int kItemInter = s_cur.rows1 / 2;
        const int kGroups = kItemInter / 32;
        const float lim = s_cur.is_sh ? a.sh_swiglu_limit : a.swiglu_limit;
        if (kp == 0) {
          const int col = blk * 8 + g;
#pragma unroll
          for (int th = 0; th < NH; ++th)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              float gate = acc[0][th][h];
              float up = acc[0][th][2 + h];
              if (lim > 0.f) {
                gate = fminf(gate, lim);
                up = fminf(fmaxf(up, -lim), lim);
              }
              s_tile[th * 8 + 2 * c + h][col] = gate / (1.f + __expf(-gate)) * up;
            }
        }
        __syncthreads();
        if (threadIdx.x < kTileN * kGroups) {
          const int tk = threadIdx.x / kGroups, gi = threadIdx.x % kGroups;
          if (tk < s_cur.ntok) {
            float v[32];
#pragma unroll
            for (int u = 0; u < 32; ++u) v[u] = s_tile[tk][gi * 32 + u];
            uint32_t q8[8];
            const uint8_t sc = quant32(v, q8);
            const size_t r = row0 + tk;
            const int col0 = s_cur.rbk * kItemInter + gi * 32;
            const int I_cur = s_cur.is_sh ? a.I_sh : I;
            uint8_t* const dst_i = s_cur.is_sh ? a.sh_inter : a.inter;
            uint32_t* const dst_is = s_cur.is_sh ? a.sh_inter_s : a.inter_s;
            uint4* d4 = reinterpret_cast<uint4*>(dst_i + r * I_cur + col0);
            d4[0] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
            d4[1] = make_uint4(q8[4], q8[5], q8[6], q8[7]);
            reinterpret_cast<uint8_t*>(dst_is + r * inter_s_words(I_cur))[col0 / 32] = sc;
          }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
          atomicAdd(s_cur.is_sh ? (ctr + kCtrL1Sh) : (ctr + kCtrL1 + s_cur.e), 1);
        stamp_set(13);
      } else {
        // FC2 (routed or shared)
        const int r0_i = (s_cur.is_sh ? s_cur.tile : s_cur.tile_g) * kTileN;
        if (threadIdx.x < s_cur.ntok) {
          if (!s_cur.is_sh) {
            const int4 tm = __ldcg(a.tmeta + r0_i + threadIdx.x);
            s_meta[threadIdx.x] = tm.x;
            s_wk[threadIdx.x] = __int_as_float(tm.y);
            s_done[threadIdx.x] = tm.z;
            s_rk[threadIdx.x] = tm.w;
          } else {
            const int j = s_cur.tile * kTileN + threadIdx.x;
            int wt, nv;
            if (a.replicated) {
              wt = j;
              nv = (__ldcg(a.rep_nvalid + j) & 0xff) + 1;
            } else {
              int w, t;
              sh_token_src(gmap, j, W, w, t);
              wt = w * TCAP + t;
              nv = __ldcg(s_kc.rb + w * s_kc.RS + 1 + t * s_kc.REC + 2 * TOPK) + 1;
            }
            s_meta[threadIdx.x] = wt;
            s_wk[threadIdx.x] = 1.0f;
            s_done[threadIdx.x] = nv;
            s_rk[threadIdx.x] = TOPK;
          }
        }
        float acc[kNb2][NH][4];
        const int nb0 = (s_cur.rbk * kRows2) / 16 + warp * kNb2;
        const int I_cur = s_cur.is_sh ? a.I_sh : I;
        const size_t isw_bytes = size_t(inter_s_words(I_cur)) * 4;
        const uint8_t* const src_i = s_cur.is_sh ? a.sh_inter : a.inter;
        const uint8_t* const src_is =
            reinterpret_cast<const uint8_t*>(s_cur.is_sh ? a.sh_inter_s : a.inter_s);
        int row_idx[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h)
          row_idx[h] = r0_i + ((h * 8 + g < s_cur.ntok) ? (h * 8 + g) : 0);
        if (s_cur.is_sh && a.sh_fp8) {
          item_gemm_fp8<NH, kNb2>(acc, a.sh_l2, reinterpret_cast<const uint32_t*>(a.sh_l2s), nb0,
                                  I_cur, 0, I_cur, src_i, size_t(I_cur), src_is, isw_bytes, row_idx,
                                  lane);
        } else {
          const uint8_t* w2_ptr = s_cur.is_sh ? a.sh_l2 : (a.l2 + size_t(s_cur.e) * a.l2_stride);
          const uint32_t* w2s_ptr = reinterpret_cast<const uint32_t*>(
              s_cur.is_sh ? a.sh_l2s : (a.l2s + size_t(s_cur.e) * a.l2s_stride));
          item_gemm<NH, kNb2>(acc, w2_ptr, w2s_ptr, nb0, I_cur, 0, I_cur, src_i, size_t(I_cur),
                              src_is, isw_bytes, row_idx, lane);
        }
#pragma unroll
        for (int jb = 0; jb < kNb2; ++jb) {
          const int col = (warp * kNb2 + jb) * 16 + g;
#pragma unroll
          for (int th = 0; th < NH; ++th)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              s_tile[th * 8 + 2 * c + h][col] = acc[jb][th][h];
              s_tile[th * 8 + 2 * c + h][col + 8] = acc[jb][th][2 + h];
            }
        }
        if (threadIdx.x == 0) s_ndone = 0;
        __syncthreads();

        const int ntok = s_cur.ntok;
        const int rbk = s_cur.rbk;
        const int nblk2 = s_kc.nblk2;
        const int REC = s_kc.REC;
        const int RS = s_kc.RS;
        const int* const rb = s_kc.rb;
        const size_t rs_half = s_kc.rs_half;
        const int epoch = s_epoch;

        constexpr int kVec = kRows2 / 4;
        for (int u = threadIdx.x; u < ntok * kVec; u += blockDim.x) {
          const int tk = u / kVec, q = u % kVec;
          const float wk = s_wk[tk];
          const float* sv = &s_tile[tk][q * 4];
          if (a.part) {
            __stcg(reinterpret_cast<float4*>(a.part +
                                             (size_t(s_meta[tk]) * a.part_slots + s_rk[tk]) * H +
                                             rbk * kRows2 + q * 4),
                   make_float4(wk * sv[0], wk * sv[1], wk * sv[2], wk * sv[3]));
          } else {
            red_add_v4(a.acc + size_t(s_meta[tk]) * H + rbk * kRows2 + q * 4, wk * sv[0],
                       wk * sv[1], wk * sv[2], wk * sv[3]);
          }
        }
        __threadfence();
        __syncthreads();
        int routes_tk = 0;
        if (threadIdx.x < ntok) routes_tk = s_done[threadIdx.x];
        __syncthreads();
        if (threadIdx.x < ntok) {
          const int wt = s_meta[threadIdx.x];
          int* cnt = a.tokcnt + size_t(wt) * nblk2 + rbk;
          if (atomicAdd(cnt, 1) == routes_tk - 1) {
            *cnt = 0;
            s_done[atomicAdd(&s_ndone, 1)] = wt;
          }
        }
        __syncthreads();
        const int ndone = s_ndone;
        if (ndone) {
          __threadfence();
          constexpr int kV8 = kRows2 / 8;
          for (int u = threadIdx.x; u < ndone * kV8; u += blockDim.x) {
            const int d = u / kV8, v = u % kV8;
            const int wt = s_done[d];
            float x[8];
            if (a.part) {
#pragma unroll
              for (int z = 0; z < 8; ++z) x[z] = 0.f;
              int vmask = 0;
              const int* rec = nullptr;
              if (a.replicated) {
                vmask = __ldcg(a.rep_nvalid + wt) >> 8;
              } else {
                const int w = wt / TCAP, t = wt % TCAP;
                rec = rb + w * RS + 1 + t * REC;
              }
              for (int k = 0; k < TOPK; ++k) {
                const bool valid =
                    a.replicated ? (((vmask >> k) & 1) != 0) : (__ldcg(rec + k) >= 0);
                if (!valid) continue;
                const float4* p = reinterpret_cast<const float4*>(
                    a.part + (size_t(wt) * a.part_slots + k) * H + rbk * kRows2 + v * 8);
                const float4 x0 = __ldcg(p), x1 = __ldcg(p + 1);
                x[0] += x0.x, x[1] += x0.y, x[2] += x0.z, x[3] += x0.w;
                x[4] += x1.x, x[5] += x1.y, x[6] += x1.z, x[7] += x1.w;
              }
              if (a.has_shared) {
                const float4* p = reinterpret_cast<const float4*>(
                    a.part + (size_t(wt) * a.part_slots + TOPK) * H + rbk * kRows2 + v * 8);
                const float4 x0 = __ldcg(p), x1 = __ldcg(p + 1);
                x[0] += x0.x, x[1] += x0.y, x[2] += x0.z, x[3] += x0.w;
                x[4] += x1.x, x[5] += x1.y, x[6] += x1.z, x[7] += x1.w;
              }
            } else {
              float4* p = reinterpret_cast<float4*>(a.acc + size_t(wt) * H + rbk * kRows2 + v * 8);
              const float4 x0 = __ldcg(p), x1 = __ldcg(p + 1);
              __stcg(p, make_float4(0.f, 0.f, 0.f, 0.f));
              __stcg(p + 1, make_float4(0.f, 0.f, 0.f, 0.f));
              x[0] = x0.x, x[1] = x0.y, x[2] = x0.z, x[3] = x0.w;
              x[4] = x1.x, x[5] = x1.y, x[6] = x1.z, x[7] = x1.w;
            }
            uint32_t pk[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const __nv_bfloat162 b2 = __floats2bfloat162_rn(x[2 * r], x[2 * r + 1]);
              pk[r] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            const uint4 out4 = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            if (a.replicated) {
              if (a.rep_ar_mode == 0) {
                // 1-stage Direct Broadcast All-Reduce: push chunk to all W peers
                for (int dst = 0; dst < W; ++dst) {
                  __nv_bfloat16* dp =
                      a.peers.rs[dst] + rs_half + (size_t(a.rank) * TCAP + wt) * H + rbk * kRows2;
                  reinterpret_cast<uint4*>(dp)[v] = out4;
                }
              } else {
                // 2-stage RS+AG: Stage 1 pushes chunk only to home = wt % W
                const int home = wt % W, t_loc = wt / W;
                __nv_bfloat16* dp =
                    a.peers.rs[home] + rs_half + (size_t(a.rank) * TCAP + t_loc) * H + rbk * kRows2;
                reinterpret_cast<uint4*>(dp)[v] = out4;
              }
            } else if (s_use_ll_rs == 1) {
              const int w = wt / TCAP, t = wt % TCAP;
              const int ll_rs_cap = (TCAP < kLlRsMaxT) ? TCAP : kLlRsMaxT;
              const size_t ll_rs_half = size_t(epoch & 1) * W * ll_rs_cap * (H / 2);
              const unsigned long long rs_tag = static_cast<unsigned long long>(make_ep32_rs(epoch))
                                                << 32;
              unsigned long long* dp = a.peers.ll_rs[w] + ll_rs_half +
                                       (size_t(a.rank) * ll_rs_cap + t) * (H / 2) +
                                       (rbk * kRows2) / 2 + v * 4;
              const unsigned long long v0 = rs_tag | static_cast<unsigned long long>(pk[0]);
              const unsigned long long v1 = rs_tag | static_cast<unsigned long long>(pk[1]);
              const unsigned long long v2 = rs_tag | static_cast<unsigned long long>(pk[2]);
              const unsigned long long v3 = rs_tag | static_cast<unsigned long long>(pk[3]);
              if (w == a.rank) {
                st_relaxed_gpu_v2_u64(dp + 0, v0, v1);
                st_relaxed_gpu_v2_u64(dp + 2, v2, v3);
              } else {
                st_relaxed_sys_v2_u64(dp + 0, v0, v1);
                st_relaxed_sys_v2_u64(dp + 2, v2, v3);
              }
            } else if (s_use_ll_rs == 2) {
              const int w = wt / TCAP, t = wt % TCAP;
              const int ll_rs_cap = (TCAP < kLlRsMaxT) ? TCAP : kLlRsMaxT;
              const int ll_rs_words = (H / 8) * 3;
              const size_t ll_rs_half = size_t(epoch & 1) * W * ll_rs_cap * ll_rs_words;
              const unsigned long long tag16_rs =
                  static_cast<unsigned long long>(make_ep16_rs(epoch)) << 48;
              unsigned long long* dp = a.peers.ll_rs[w] + ll_rs_half +
                                       (size_t(a.rank) * ll_rs_cap + t) * ll_rs_words +
                                       ((rbk * kRows2) / 8 + v) * 3;
              const unsigned long long w0 =
                  tag16_rs | static_cast<unsigned long long>(pk[0]) |
                  (static_cast<unsigned long long>(pk[1] & 0xffffu) << 32);
              const unsigned long long w1 = tag16_rs |
                                            static_cast<unsigned long long>(pk[1] >> 16) |
                                            (static_cast<unsigned long long>(pk[2]) << 16);
              const unsigned long long w2 = tag16_rs | static_cast<unsigned long long>(pk[3]);
              if (w == a.rank) {
                st_relaxed_gpu_u64(dp + 0, w0);
                st_relaxed_gpu_u64(dp + 1, w1);
                st_relaxed_gpu_u64(dp + 2, w2);
              } else {
                st_relaxed_sys_u64(dp + 0, w0);
                st_relaxed_sys_u64(dp + 1, w1);
                st_relaxed_sys_u64(dp + 2, w2);
              }
            } else {
              const int w = wt / TCAP, t = wt % TCAP;
              __nv_bfloat16* dp =
                  a.peers.rs[w] + rs_half + (size_t(a.rank) * TCAP + t) * H + rbk * kRows2;
              reinterpret_cast<uint4*>(dp)[v] = out4;
            }
          }
          if (!s_use_ll_rs && threadIdx.x == 0) s_cta_wrote_rs = 1;
          stamp_set(11);
        }
        if (!s_use_ll_rs && threadIdx.x == 0) ++s_cta_fc2_done;
      }
      __syncthreads();
    }
    if (!s_use_ll_rs && s_cta_fc2_done > 0) {
      if (s_cta_wrote_rs) __threadfence_system();
      if (threadIdx.x == 0) s_ndone = 0;
      __syncthreads();
      if (threadIdx.x == 0) {
        const int old = atomic_add_acq_rel_gpu(ctr + kCtrL2Done, s_cta_fc2_done);
        if (old + s_cta_fc2_done - 1 == s_p3.total_n2) s_ndone = 1;
      }
      __syncthreads();
      if (s_ndone) {
        if (threadIdx.x < W) {
          if (int(threadIdx.x) == a.rank)
            st_release_gpu(a.peers.rs_flag[a.rank] + a.rank, s_epoch);
          else
            st_release_sys(a.peers.rs_flag[threadIdx.x] + a.rank, s_epoch);
        }
        stamp_set(15);
      }
      __syncthreads();
    }
    stamp_set(3);
  }

  // ===========================================================================
  // PHASE 4: COMBINE (DP Reduce-Scatter, Replicated 1-stage AR, or 2-stage RS+AG)
  // ===========================================================================
  {
    const int epoch = s_epoch;
    const size_t rs_half = s_kc.rs_half;
    if (s_use_ll_rs == 1) {
      stamp_set(4);
      if (a.T > 0) {
        const int ll_rs_cap = (TCAP < kLlRsMaxT) ? TCAP : kLlRsMaxT;
        const size_t ll_rs_half = size_t(epoch & 1) * W * ll_rs_cap * (H / 2);
        const uint32_t ep32_rs = make_ep32_rs(epoch);
        unsigned long long* const ll_rsb = a.peers.ll_rs[a.rank] + ll_rs_half;
        const int h2 = H / 2;
        const size_t nwords = size_t(a.T) * h2;
        if (threadIdx.x == 0) s_ok = 1;
        __syncthreads();
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < nwords;
             idx += size_t(s_kc.grid_x) * blockDim.x) {
          const size_t t = idx / h2, q = idx % h2;
          float s0 = 0.f, s1 = 0.f;
          bool ok_w = true;
          for (int w = 0; w < W; ++w) {
            unsigned long long val = 0;
            unsigned long long* wp_rs = ll_rsb + (size_t(w) * ll_rs_cap + t) * h2 + q;
            const bool ok_word = (w == a.rank) ? wait_ll_word_gpu_u64(wp_rs, ep32_rs, val)
                                               : wait_ll_word_u64(wp_rs, ep32_rs, val);
            if (!ok_word) {
              ok_w = false;
              atomicExch(&s_ok, 0);
              break;
            }
            st_relaxed_gpu_u64(wp_rs, 0ull);
            const uint32_t lo = static_cast<uint32_t>(val & 0xffffffffu);
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&lo);
            const float2 f = __bfloat1622float2(b2);
            s0 += f.x;
            s1 += f.y;
          }
          if (ok_w) {
            reinterpret_cast<__nv_bfloat162*>(a.out)[idx] = __floats2bfloat162_rn(s0, s1);
          }
        }
        __syncthreads();
        if (!s_ok && threadIdx.x == 0) {
          atomicExch(ctr + kCtrErr, kErrCombineWait);
          atomicAdd(ctr + kCtrErrCount, 1);
        }
      }
    } else if (s_use_ll_rs == 2) {
      stamp_set(4);
      if (a.T > 0) {
        const int ll_rs_cap = (TCAP < kLlRsMaxT) ? TCAP : kLlRsMaxT;
        const int h8 = H / 8;
        const int ll_rs_words = h8 * 3;
        const size_t ll_rs_half = size_t(epoch & 1) * W * ll_rs_cap * ll_rs_words;
        const uint16_t ep16_rs = make_ep16_rs(epoch);
        unsigned long long* const ll_rsb = a.peers.ll_rs[a.rank] + ll_rs_half;
        const size_t nvec = size_t(a.T) * h8;
        if (threadIdx.x == 0) s_ok = 1;
        __syncthreads();
        for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < nvec;
             idx += size_t(s_kc.grid_x) * blockDim.x) {
          const size_t t = idx / h8, v = idx % h8;
          float s[8] = {};
          bool ok_w = true;
          for (int w = 0; w < W; ++w) {
            unsigned long long* sp = ll_rsb + (size_t(w) * ll_rs_cap + t) * ll_rs_words + v * 3;
            unsigned long long w0 = 0, w1 = 0, w2 = 0;
            const bool ok_words = (w == a.rank) ? (wait_ll_word_gpu_u64_16(sp + 0, ep16_rs, w0) &&
                                                   wait_ll_word_gpu_u64_16(sp + 1, ep16_rs, w1) &&
                                                   wait_ll_word_gpu_u64_16(sp + 2, ep16_rs, w2))
                                                : (wait_ll_word_u64_16(sp + 0, ep16_rs, w0) &&
                                                   wait_ll_word_u64_16(sp + 1, ep16_rs, w1) &&
                                                   wait_ll_word_u64_16(sp + 2, ep16_rs, w2));
            if (!ok_words) {
              ok_w = false;
              atomicExch(&s_ok, 0);
              break;
            }
            st_relaxed_gpu_u64(sp + 0, 0ull);
            st_relaxed_gpu_u64(sp + 1, 0ull);
            st_relaxed_gpu_u64(sp + 2, 0ull);
            uint32_t p[4];
            p[0] = static_cast<uint32_t>(w0 & 0xffffffffull);
            p[1] = static_cast<uint32_t>((w0 >> 32) & 0xffffull) |
                   (static_cast<uint32_t>(w1 & 0xffffull) << 16);
            p[2] = static_cast<uint32_t>((w1 >> 16) & 0xffffffffull);
            p[3] = static_cast<uint32_t>(w2 & 0xffffffffull);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&p[r]);
              const float2 f = __bfloat1622float2(b2);
              s[2 * r] += f.x;
              s[2 * r + 1] += f.y;
            }
          }
          if (ok_w) {
            uint32_t pk[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * r], s[2 * r + 1]);
              pk[r] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            reinterpret_cast<uint4*>(a.out)[idx] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
          }
        }
        __syncthreads();
        if (!s_ok && threadIdx.x == 0) {
          atomicExch(ctr + kCtrErr, kErrCombineWait);
          atomicAdd(ctr + kCtrErrCount, 1);
        }
      }
    } else {
      if (threadIdx.x == 0) s_ok = 1;
      __syncthreads();
      if (threadIdx.x < W) {
        if (!wait_ge(a.peers.rs_flag[a.rank] + threadIdx.x, epoch, true)) atomicExch(&s_ok, 0);
      }
      __syncthreads();
      if (!s_ok && threadIdx.x == 0) {
        atomicExch(ctr + kCtrErr, kErrCombineWait);
        atomicAdd(ctr + kCtrErrCount, 1);
      }
      __syncthreads();
      stamp_set(4);

      if (s_ok) {
        const __nv_bfloat16* const rsb = a.peers.rs[a.rank] + rs_half;
        if (a.replicated && a.rep_ar_mode == 1) {
          // Stage 2a: reduce my home tokens (t % W == rank) -> out[t] & push to peers' ag[dst][t]
          const int my_n = (a.T > a.rank) ? ((a.T - 1 - a.rank) / W + 1) : 0;
          const int h8_cnt = H / 8;
          const size_t nvec = size_t(my_n) * h8_cnt;
          for (size_t v = size_t(blockIdx.x) * blockDim.x + threadIdx.x; v < nvec;
               v += size_t(s_kc.grid_x) * blockDim.x) {
            const size_t t_loc = v / h8_cnt, h8 = v % h8_cnt;
            const size_t t_glob = t_loc * W + a.rank;
            float s[8] = {};
            for (int w = 0; w < W; ++w) {
              const uint4 u =
                  __ldcv(reinterpret_cast<const uint4*>(rsb + (size_t(w) * TCAP + t_loc) * H) + h8);
              const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const float2 f = __bfloat1622float2(b2[r]);
                s[2 * r] += f.x;
                s[2 * r + 1] += f.y;
              }
            }
            uint32_t pk[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * r], s[2 * r + 1]);
              pk[r] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            const uint4 out4 = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            const size_t dst_v = t_glob * h8_cnt + h8;
            reinterpret_cast<uint4*>(a.out)[dst_v] = out4;
            for (int dst = 0; dst < W; ++dst)
              if (dst != a.rank) reinterpret_cast<uint4*>(a.peers.ag[dst])[dst_v] = out4;
          }
          __threadfence_system();
          __syncthreads();
          if (threadIdx.x == 0 && atomicAdd(ctr + kCtrRsDone, 1) == s_kc.grid_x - 1) {
            __threadfence_system();
            for (int w = 0; w < W; ++w) st_release_sys(a.peers.ag_flag[w] + a.rank, epoch);
          }
          if (threadIdx.x == 0) {
            s_ok = 1;
            for (int w = 0; w < W; ++w)
              if (!wait_ge(a.peers.ag_flag[a.rank] + w, epoch, true)) s_ok = 0;
            if (!s_ok) {
              atomicExch(ctr + kCtrErr, kErrAgWait);
              atomicAdd(ctr + kCtrErrCount, 1);
            }
          }
          __syncthreads();
          // Stage 2b: copy peers' tokens from local ag[rank] -> a.out
          if (s_ok && a.T > 0 && W > 1) {
            const __nv_bfloat16* const agb = a.peers.ag[a.rank];
            const size_t nvec_all = size_t(a.T) * h8_cnt;
            for (size_t v = size_t(blockIdx.x) * blockDim.x + threadIdx.x; v < nvec_all;
                 v += size_t(s_kc.grid_x) * blockDim.x) {
              const size_t t_glob = v / h8_cnt;
              if (int(t_glob % W) != a.rank) {
                reinterpret_cast<uint4*>(a.out)[v] =
                    __ldcv(reinterpret_cast<const uint4*>(agb) + v);
              }
            }
          }
        } else if (a.T > 0) {
          // DP-input home combine OR Replicated 1-stage Direct Broadcast All-Reduce combine
          const size_t nvec = size_t(a.T) * H / 8;
          for (size_t v = size_t(blockIdx.x) * blockDim.x + threadIdx.x; v < nvec;
               v += size_t(s_kc.grid_x) * blockDim.x) {
            float s[8] = {};
            for (int w = 0; w < W; ++w) {
              const uint4 u =
                  __ldcv(reinterpret_cast<const uint4*>(rsb + size_t(w) * TCAP * H) + v);
              const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const float2 f = __bfloat1622float2(b2[r]);
                s[2 * r] += f.x;
                s[2 * r + 1] += f.y;
              }
            }
            uint32_t pk[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * r], s[2 * r + 1]);
              pk[r] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            reinterpret_cast<uint4*>(a.out)[v] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
          }
        }
      }
    }
  }

exit_kernel:
  __syncthreads();
  stamp_set(5);
  if (a.stamps && threadIdx.x < 16) a.stamps[blockIdx.x * 16 + threadIdx.x] = s_st[threadIdx.x];
  if (threadIdx.x == 0) {
    __threadfence();
    s_last = (atomicAdd(ctr + kCtrExit, 1) == s_kc.grid_x - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_last) {
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
      ctr[kCtrL1 + e] = 0;
      gmap->slot_cnt[e] = 0;
    }
    if (threadIdx.x == 0) {
      ctr[kCtrEpoch] = s_epoch;
      *reinterpret_cast<unsigned long long*>(ctr + kCtrCalls) = s_ep48;
      ctr[kCtrDispatch] = 0;
      ctr[kCtrQueue] = 0;
      ctr[kCtrL2Done] = 0;
      ctr[kCtrRsDone] = 0;
      ctr[kCtrL1Sh] = 0;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) ctr[kCtrExit] = 0;
  }
}

}  // namespace tpmoe
