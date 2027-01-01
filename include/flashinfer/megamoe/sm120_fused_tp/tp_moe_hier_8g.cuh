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
// SM120 Track A 8G Hierarchical Socket-LSA + 1-Hop CX8 GDAKI GIN TP MoE v4 (tp_moe_v4_8g.cuh):
//   - Single ncclWindow_t symmetric allocator (0 cudaIpc)
//   - Intra-socket 4G BAR1/LSA (0..3 and 4..7) + 1 single cross-socket CX8 GDAKI GIN partner (r ^
//   4)
//   - Zero cross-socket BAR1 PCIe traffic -> full speed on BOTH 8x RTX PRO 5000 AND 8x RTX 6000D!
//   - Hierarchical AG: only 1*B tokens cross CX8 RDMA; Hierarchical Socket-Fold RS: only 1*B folded
//   tokens cross RDMA
//   - Native W4A4 (mxf4nvf4.m16n8k64) + Strict W4A8 (mxf8f6f4.m16n8k32) + Fused forward_bf16()
//   - 32-col TP slicing (I_real % 32 == 0, I_pad = ceil64(I_real)) -> 0% imbalance on dsv41 8G
//   (I_r=288)!
#pragma once

#ifndef _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#define _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#endif
#if defined(__CUDA_ARCH__)
#ifndef NCCL_GIN_PROXY_ENABLE
#define NCCL_GIN_PROXY_ENABLE 0
#endif
#ifndef NCCL_GIN_GPI_ENABLE
#define NCCL_GIN_GPI_ENABLE 0
#endif
#endif

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nccl_device.h>

#include <cstddef>
#include <cstdint>

namespace tpmoe_v4_8g {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;  // 256 threads/CTA, 2 CTAs/SM
constexpr int kRowsPerItem = kWarps * 16;
constexpr int kTile = 8;
constexpr int kPfAhead = 256;
constexpr int kPfBytes = 8192;
constexpr int kMaxWorld = 8;
constexpr int kSockSize = 4;
constexpr int kMaxE = 512;
constexpr int kMaxTopk = 8;
constexpr int kMaxTokens = 2048;
constexpr uint64_t kSpinNs = 20000000000ull;
constexpr unsigned long long kEp48Mask = (1ull << 48) - 1;

enum ActDtype : int {
  kMXFP4 = 0,
  kFP8 = 1,
};

// Strict lossless return codec (no FP6 in SM120 Fused-TP)
enum ReturnCodec : int {
  kLosslessBf16 = 0,
  kLosslessInt8 = 1,
};

// 3 GIN signals (monotonic counter per epoch: target = epoch)
constexpr ncclGinSignal_t kSigRoute = 0;
constexpr ncclGinSignal_t kSigTok = 1;
constexpr ncclGinSignal_t kSigRs = 2;

struct alignas(16) RouteRec {
  int16_t ids[kMaxTopk];  // 16 B
  float w[kMaxTopk];      // 32 B
  int n_valid;            // 4 B
  int pad[3];             // 12 B
};
static_assert(sizeof(RouteRec) == 64, "RouteRec must be 64 B");

__host__ __device__ constexpr size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

__host__ __device__ constexpr size_t pool_row_bytes(int H, int act_dtype) {
  const size_t x_b = (act_dtype == kMXFP4) ? size_t(H / 2) : size_t(H);
  const size_t sf_b = (size_t(H / 32) + 15) & ~size_t(15);
  return (x_b + sf_b + 15) & ~size_t(15);
}

__host__ __device__ constexpr int inter_s_words(int I_pad) {
  return (((I_pad + 127) / 128) + 3) & ~3;
}

struct SymOff8G {
  size_t route_in;      // [2][8][1 + TCAP] RouteRec (slot 0 = header {n_valid = T_w})
  size_t route_hdr;     // [2][8] uint64_t (ep32 << 32 | T_w) for intra-socket LSA peers
  size_t pool_in;       // [8][TCAP] rows of rx_max bytes
  size_t tok_flag;      // [8][TCAP] uint64_t ep48
  size_t rs_local;      // [2][4][TCAP * H] bf16 (intra-socket partials for my tokens)
  size_t rs_proxy;      // [2][4][TCAP * H] bf16 (intra-socket partials for partner's tokens)
  size_t rs_lsa_flag;   // [4] int (intra-socket barrier epoch)
  size_t rs_gin_tx;     // [2][TCAP * rs_q_row] folded partials for partner (mode 0)
  size_t rs_gin_rx;     // [2][TCAP * rs_q_row] folded partials received from partner (mode 0)
  size_t rs_direct_tx;  // [2][8][TCAP * rs_q_row] direct 1-hop GIN TX partials (mode 1)
  size_t rs_direct_rx;  // [2][8][TCAP * rs_q_row] direct 1-hop LSA+GIN RX partials (mode 1)
  size_t total_bytes;
  size_t rx_max;
  size_t rs_q_row;     // max GIN RS row bytes (= H * sizeof(bf16))
  size_t rs_int8_row;  // lossless INT8 RS row bytes (= H + align16((H/32)*2))
};

// Direct cross-socket BAR1 P2P buffer (cudaIpc with unique partner r^4, 1.0 us RTT!)
constexpr int kMaxSmallP2P = 16;

struct P2POff8G {
  size_t route_p2p;       // [2][1 + TCAP] RouteRec (replaces GIN route put!)
  size_t route_flag_p2p;  // [2] uint64_t (ep32 << 32 | T_p)
  size_t small_tok_p2p;   // [2][kMaxSmallP2P * rx_max] (T<=kMaxSmallP2P cross-socket tokens
                          // over 1.0us P2P!)
  size_t small_tok_flag;  // [2] uint64_t ep48
  size_t small_rs_p2p;    // [2][kMaxSmallP2P * H] bf16 (T<=kMaxSmallP2P folded RS over 1.0us P2P!)
  size_t small_rs_flag;   // [2] int epoch
  size_t probe_buf;       // 1 MiB scratch for BAR1 bandwidth probing in attach_partner_p2p
  size_t total_bytes;
};

constexpr int kErrRouteWait = 1, kErrMapWait = 2, kErrTokWait = 3, kErrL1Wait = 4,
              kErrRsLsaWait = 5, kErrRsGinWait = 6;
constexpr int kCtrQueueSock = 0, kCtrCtasDone = 1, kCtrErr = 2, kCtrErrCount = 3, kCtrExit = 4,
              kCtrEpoch = 5, kCtrCalls = 6, kCtrMapReady = 8, kCtrMapErr = 9, kCtrLocTokDone = 10,
              kCtrGinTokGo = 11, kCtrPartnerTRdy = 12, kCtrPartnerT = 13, kCtrFoldDone = 14,
              kCtrGinRsRdy = 15, kCtrSockMapReady = 16, kCtrQueueRem = 17, kCtrPartnerTokRdy = 18,
              kCtrGinTokSeq = 20, kCtrGinRsSeq = 22, kCtrGinPutCnt = 24, kCtrGinRouteSeq = 26,
              kCtrGinRoutePutCnt = 28, kCtrL1Sock = 32, kCtrL1Rem = 32 + kMaxE;
constexpr int kCtrInts = kCtrL1Rem + kMaxE;

struct Map {
  int n_act;
  int ntiles;
  int T_all;
  int act_e[kMaxE];
  int act_ne[kMaxE];
  int act_tiles_prefix[kMaxE + 1];
  int act_tok_prefix[kMaxE + 1];
  int tw[kMaxWorld];
  int tw_prefix[kMaxWorld + 1];
  int e_to_act[kMaxE];
  int slot_cnt[kMaxE];
};

struct Args {
  ncclDevComm* dev_comm;
  ncclWindow_t win;
  SymOff8G off;
  P2POff8G p2p_off;
  uint8_t* lsa_ptr[kSockSize];  // base ptrs of the 4 intra-socket peers (lsa_base + 0..3)
  uint8_t* p2p_local;           // local cross-socket P2P buffer
  uint8_t* p2p_partner;         // partner (r^4) direct BAR1 P2P buffer (1.0 us RTT!)
  // Direct caller pointers
  const uint8_t* x;
  const uint8_t* x_sf;
  const __nv_bfloat16* x_bf16;
  const int64_t* topk_ids;
  const float* topk_w;
  __nv_bfloat16* out;
  // Weights (I_real % 32 == 0; I_pad = ceil64(I_real))
  const uint8_t* l1;
  const uint8_t* l2;
  const uint8_t* l1s;
  const uint8_t* l2s;
  size_t l1_stride, l2_stride, l1s_stride, l2s_stride;
  // Local workspace
  uint8_t* inter;
  uint32_t* inter_s;
  int4* tmeta;
  int* exp_tok;
  float* acc;
  int* tokcnt;
  Map* gmap;  // gmap[0] = intra-socket (Wave 0), gmap[1] = remote-socket (Wave 1)
  int* ctr;
  unsigned long long* stamps;
  long long pf_bytes;
  int T, H, I_real, I_pad, E, W, TOPK, TCAP, rank;
  int lsa_ranks[kSockSize];
  int rem_ranks[kSockSize];
  int rank_to_lj[kMaxWorld];
  int rank_is_local[kMaxWorld];
  int loc_r, partner;
  // Direct 1-hop LSA+GIN fields (mode == 1, arbitrary lsa_domain_size in 1..8)
  uint8_t* peer_lsa_ptr[kMaxWorld];
  __nv_bfloat16* rs_stage;
  int peer_is_lsa[kMaxWorld];
  int lsa_peers[kMaxWorld];
  int gin_peers[kMaxWorld];
  int n_lsa_peers;
  int n_gin_peers;
  int return_codec;
  int split1, rbmajor;
  float swiglu_limit;
};

__global__ void resolve_lsa_ptrs_kernel(ncclDevComm* dev_comm, ncclWindow_t win, int W,
                                        uint64_t* out_ptrs, int* out_lsa_mask) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const ncclTeam lsa_team = ncclTeamLsa(*dev_comm);
    const ncclTeam world_team = ncclTeamWorld(*dev_comm);
    int mask = 0;
    for (int d = 0; d < W; ++d) {
      if (ncclTeamRankIsMember(lsa_team, world_team, d)) {
        out_ptrs[d] = reinterpret_cast<uint64_t>(ncclGetPeerPointer(win, 0, d));
        mask |= (1 << d);
      } else {
        out_ptrs[d] = 0ull;
      }
    }
    *out_lsa_mask = mask;
  }
}

// ---------------- PTX helpers ----------------
__device__ __forceinline__ uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ int ld_acq_sys_i32(const int* p) {
  int v;
  asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_acq_gpu_i32(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_sys_i32(int* p, int v) {
  asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_rel_gpu_i32(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned long long ld_acq_sys_u64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_sys_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* p, int v) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
}
__device__ __forceinline__ void red_add_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(a), "f"(b),
               "f"(c), "f"(d)
               : "memory");
}
__device__ __forceinline__ bool wait_ge(const int* p, int v, bool sys) {
  const uint64_t t0 = gtime();
  while (static_cast<int>(static_cast<unsigned>(sys ? ld_acq_sys_i32(p) : ld_acq_gpu_i32(p)) -
                          static_cast<unsigned>(v)) < 0)
    if (gtime() - t0 > kSpinNs) return false;
  return true;
}
__device__ __forceinline__ bool wait_u64_eq(const unsigned long long* p,
                                            unsigned long long target) {
  if (ld_acq_sys_u64(p) == target) return true;
  const uint64_t t0 = gtime();
  while (ld_acq_sys_u64(p) != target)
    if (gtime() - t0 > kSpinNs) return false;
  return true;
}
__device__ __forceinline__ bool wait_hdr_u64(const unsigned long long* p, uint32_t ep32,
                                             unsigned long long& out) {
  unsigned long long v = ld_acq_sys_u64(p);
  if (static_cast<uint32_t>(v >> 32) == ep32) {
    out = v;
    return true;
  }
  const uint64_t t0 = gtime();
  while (true) {
    v = ld_acq_sys_u64(p);
    if (static_cast<uint32_t>(v >> 32) == ep32) {
      out = v;
      return true;
    }
    if (gtime() - t0 > kSpinNs) return false;
  }
}

__device__ __forceinline__ void mma_w4a4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1, uint32_t sfa, uint16_t sid_a, uint32_t sfb,
                                         uint16_t sid_b) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1."
      "f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,0},%12,{%13,0};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(sid_a),
        "r"(sfb), "h"(sid_b));
}
__device__ __forceinline__ void mma_w4a8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1, uint32_t sfa, uint16_t sid_a, uint32_t sfb,
                                         uint16_t sid_b) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3."
      "f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,0},{%12},{%13,0};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(sid_a),
        "r"(sfb), "h"(sid_b));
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
__device__ __forceinline__ float mul_rn_ieee(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ uint8_t quant32_mxfp4(const float (&v)[32], uint32_t (&q4)[4]) {
  float amax = 0.f;
  bool has_nan = false;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const float av = fabsf(v[i]);
    has_nan |= isnan(v[i]);
    amax = fmaxf(amax, av);
  }
  constexpr float kRcp6 = 0.1666666716337204f;
  const int bits = __float_as_int(mul_rn_ieee(amax, kRcp6));
  int e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
  e = has_nan ? 254 : max(1, min(254, e));
  const float inv = __int_as_float((254 - e) << 23);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    asm volatile(
        "{\n"
        " .reg .b8 t0, t1, t2, t3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t0, %2, %1;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t1, %4, %3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t2, %6, %5;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t3, %8, %7;\n"
        " mov.b32 %0, {t0, t1, t2, t3};\n"
        "}\n"
        : "=r"(q4[w])
        : "f"(mul_rn_ieee(v[w * 8 + 0], inv)), "f"(mul_rn_ieee(v[w * 8 + 1], inv)),
          "f"(mul_rn_ieee(v[w * 8 + 2], inv)), "f"(mul_rn_ieee(v[w * 8 + 3], inv)),
          "f"(mul_rn_ieee(v[w * 8 + 4], inv)), "f"(mul_rn_ieee(v[w * 8 + 5], inv)),
          "f"(mul_rn_ieee(v[w * 8 + 6], inv)), "f"(mul_rn_ieee(v[w * 8 + 7], inv)));
  }
  return uint8_t(e);
}
__device__ __forceinline__ uint8_t quant32_mxfp8(const float (&v)[32], uint32_t (&q8)[8]) {
  float amax = 0.f;
  bool has_nan = false;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const float av = fabsf(v[i]);
    has_nan |= isnan(v[i]);
    amax = fmaxf(amax, av);
  }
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
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    asm volatile(
        "{\n"
        " .reg .b16 h0, h1;\n"
        " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
        " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
        " mov.b32 %0, {h0, h1};\n"
        "}\n"
        : "=r"(q8[w])
        : "f"(mul_rn_ieee(v[w * 4 + 0], inv)), "f"(mul_rn_ieee(v[w * 4 + 1], inv)),
          "f"(mul_rn_ieee(v[w * 4 + 2], inv)), "f"(mul_rn_ieee(v[w * 4 + 3], inv)));
  }
  return uint8_t(e);
}

// High-precision block-scaled INT8 (near-lossless) return quantization: 32 floats -> 32 int8 [-127,
// 127] + 1 BF16 scale
__device__ __forceinline__ __nv_bfloat16 quant32_int8_bf16scale(const float (&v)[32],
                                                                uint32_t (&q8)[8]) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
  const __nv_bfloat16 sc_bf16 = __float2bfloat16_rn(amax * (1.f / 127.f));
  const float sc_eff = __bfloat162float(sc_bf16);
  const float inv = (sc_eff > 0.f) ? (1.f / sc_eff) : 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    uint32_t pk = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      int iv = __float2int_rn(fminf(fmaxf(v[w * 4 + b] * inv, -127.f), 127.f));
      pk |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv))) << (b * 8));
    }
    q8[w] = pk;
  }
  return sc_bf16;
}

// Unified W4A4 / W4A8 block-scaled GEMM (exact same zero-spill engine as tp_moe_v4.cuh)
template <int kAct, int NH, int kNbPerWarp = 1>
__device__ __forceinline__ void item_gemm(float (&acc)[kNbPerWarp][NH][4], const uint8_t* W,
                                          const uint32_t* WS, int nb0, int Ks, int kbeg, int K,
                                          const uint8_t* x_base, size_t x_stride,
                                          const uint8_t* xs_base, size_t xs_stride,
                                          const int (&row_idx)[NH], int lane) {
  const int g = lane >> 2, c = lane & 3;
  const int kq = (Ks + 127) >> 7;
  const int k_half = K >> 1;
  const uint32_t w_row_b = uint32_t(Ks >> 1);
  const uint32_t w_row8_b = w_row_b * 8u;
  const uint8_t* const wbase = W + size_t(nb0 * 16 + g) * w_row_b + (kbeg >> 1);
  const char* const pf =
      reinterpret_cast<const char*>(W) + size_t(nb0 * 16 + (lane & 15)) * w_row_b + (kbeg >> 1);
  const uint32_t* const sp0 = WS + size_t(nb0) * kq * 16 + (kbeg >> 7) * 16 + g + (lane & 1) * 8;
  const uint32_t sp_stride = uint32_t(kq) * 16u;

  const uint8_t* const xb =
      (kAct == kMXFP4) ? (x_base + (kbeg >> 1) + c * 4) : (x_base + kbeg + c * 8);
  const uint8_t* const xsb = xs_base + (kbeg >> 7) * 4;
  constexpr bool kCacheX = (NH <= 2);
  const uint8_t* xp[kCacheX ? NH : 1];
  const uint32_t* xsp[kCacheX ? NH : 1];
  const uint32_t x_stride32 = uint32_t(x_stride);
  const uint32_t xs_stride32 = uint32_t(xs_stride);
  if constexpr (kCacheX) {
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      xp[h] = xb + size_t(row_idx[h]) * x_stride;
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
  auto ld_xs = [&](int h, int k128) -> uint32_t {
    if constexpr (kCacheX)
      return __ldca(xsp[h] + k128);
    else
      return __ldca(reinterpret_cast<const uint32_t*>(xsb + uint32_t(row_idx[h]) * xs_stride32 +
                                                      uint32_t(k128) * 4u));
  };
  auto ld_x_fp8 = [&](int h, int step) -> uint2 {
    if constexpr (kCacheX)
      return __ldca(reinterpret_cast<const uint2*>(xp[h] + size_t(step) * 32));
    else
      return __ldca(reinterpret_cast<const uint2*>(xb + uint32_t(row_idx[h]) * x_stride32 +
                                                   uint32_t(step) * 32u));
  };
  auto ld_x_fp4 = [&](int h, int k128, int u, int half) -> uint32_t {
    const uint32_t off = uint32_t(k128) * 64u + uint32_t(u) * 32u + uint32_t(half) * 16u;
    if constexpr (kCacheX)
      return __ldca(reinterpret_cast<const uint32_t*>(xp[h] + off));
    else
      return __ldca(
          reinterpret_cast<const uint32_t*>(xb + uint32_t(row_idx[h]) * x_stride32 + off));
  };
  auto pf_l2 = [&](int k128) {
    if (kPfAhead > 0 && lane < 16 && k128 * 64 + kPfAhead < k_half)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + size_t(k128) * 64 + kPfAhead));
  };

  auto mma_k128_step = [&](uint32_t(&w0)[4], uint32_t(&w8)[4], int j, uint32_t sfa,
                           const uint32_t(&sfb)[NH], int k128) {
    if constexpr (kAct == kMXFP4) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint16_t sel = uint16_t(u * 2);
        const uint32_t af[4] = {w0[u * 2], w8[u * 2], w0[u * 2 + 1], w8[u * 2 + 1]};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint32_t b0 = ld_x_fp4(h, k128, u, 0);
          const uint32_t b1 = ld_x_fp4(h, k128, u, 1);
          mma_w4a4(acc[j][h], af, b0, b1, sfa, sel, sfb[h], sel);
        }
      }
    } else {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint16_t sel = uint16_t(s);
        const int step = k128 * 4 + s;
        const uint32_t af[4] = {spread4(w0[s], 0x4140u), spread4(w8[s], 0x4140u),
                                spread4(w0[s], 0x4342u), spread4(w8[s], 0x4342u)};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint2 bh = ld_x_fp8(h, step);
          mma_w4a8(acc[j][h], af, bh.x, bh.y, sfa, sel, sfb[h], sel);
        }
      }
    }
  };

  const int n128 = k_half >> 6;
  if constexpr (NH <= 2 && kNbPerWarp == 2) {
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
        mma_k128_step(wq[0][0], wq[0][1], 0, sf0, sfb, k128);
        mma_k128_step(wq[1][0], wq[1][1], 1, sf1, sfb, k128);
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
  } else if constexpr (kNbPerWarp == 1 && NH <= 2) {
    const int k128_full = n128 & ~1;
    if (k128_full > 0) {
#pragma unroll 1
      for (int k128 = 0; k128 < k128_full; k128 += 2) {
        pf_l2(k128);
        uint32_t wq[2][2][4];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const uint4 t0 = ld_w128(0, 0, k128 + p), t1 = ld_w128(0, 1, k128 + p);
          wq[p][0][0] = t0.x;
          wq[p][0][1] = t0.y;
          wq[p][0][2] = t0.z;
          wq[p][0][3] = t0.w;
          wq[p][1][0] = t1.x;
          wq[p][1][1] = t1.y;
          wq[p][1][2] = t1.z;
          wq[p][1][3] = t1.w;
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          quad_transpose(wq[p][0], c);
          quad_transpose(wq[p][1], c);
        }
        const uint32_t sfa0 = ld_sfa(0, k128), sfa1 = ld_sfa(0, k128 + 1);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          uint32_t sfb[NH];
#pragma unroll
          for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, k128 + p);
          mma_k128_step(wq[p][0], wq[p][1], 0, p == 0 ? sfa0 : sfa1, sfb, k128 + p);
        }
      }
    }
    if (n128 & 1) {
      const int k128 = k128_full;
      const uint4 t0 = ld_w128(0, 0, k128), t1 = ld_w128(0, 1, k128);
      uint32_t v0[4] = {t0.x, t0.y, t0.z, t0.w}, v8[4] = {t1.x, t1.y, t1.z, t1.w};
      quad_transpose(v0, c);
      quad_transpose(v8, c);
      const uint32_t sfa = ld_sfa(0, k128);
      uint32_t sfb[NH];
#pragma unroll
      for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, k128);
      mma_k128_step(v0, v8, 0, sfa, sfb, k128);
    }
  } else {
    if (n128 > 0) {
#pragma unroll 1
      for (int k128 = 0; k128 < n128; ++k128) {
        if ((k128 & 1) == 0) pf_l2(k128);
        uint32_t sfb[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, k128);
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) {
          const uint4 t0 = ld_w128(j, 0, k128), t1 = ld_w128(j, 1, k128);
          uint32_t v0[4] = {t0.x, t0.y, t0.z, t0.w}, v8[4] = {t1.x, t1.y, t1.z, t1.w};
          const uint32_t sfa = ld_sfa(j, k128);
          quad_transpose(v0, c);
          quad_transpose(v8, c);
          mma_k128_step(v0, v8, j, sfa, sfb, k128);
        }
      }
    }
  }

  // Zero-overread K64 tail (when K % 128 == 64: qwen3 I_r=192, dsv41 I_pad=320)
  if ((k_half >> 5) & 1) {
    const int kc = (k_half >> 5) - 1;
    const int base = lane & ~3;
    uint32_t sfb[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, kc >> 1);
#pragma unroll
    for (int j = 0; j < kNbPerWarp; ++j) {
      const uint2 w0 = __ldcs(
          reinterpret_cast<const uint2*>(wbase + size_t(j * 2) * w_row8_b + size_t(kc) * 32) + c);
      const uint2 w8 = __ldcs(
          reinterpret_cast<const uint2*>(wbase + size_t(j * 2 + 1) * w_row8_b + size_t(kc) * 32) +
          c);
      const uint32_t sfa_j = ld_sfa(j, kc >> 1);
      const uint32_t w0_x0 = __shfl_sync(0xffffffffu, w0.x, base + (c >> 1));
      const uint32_t w0_y0 = __shfl_sync(0xffffffffu, w0.y, base + (c >> 1));
      const uint32_t w8_x0 = __shfl_sync(0xffffffffu, w8.x, base + (c >> 1));
      const uint32_t w8_y0 = __shfl_sync(0xffffffffu, w8.y, base + (c >> 1));
      const uint32_t wg0 = (c & 1) ? w0_y0 : w0_x0;
      const uint32_t wg8_0 = (c & 1) ? w8_y0 : w8_x0;
      const uint32_t w0_x1 = __shfl_sync(0xffffffffu, w0.x, base + 2 + (c >> 1));
      const uint32_t w0_y1 = __shfl_sync(0xffffffffu, w0.y, base + 2 + (c >> 1));
      const uint32_t w8_x1 = __shfl_sync(0xffffffffu, w8.x, base + 2 + (c >> 1));
      const uint32_t w8_y1 = __shfl_sync(0xffffffffu, w8.y, base + 2 + (c >> 1));
      const uint32_t wg1 = (c & 1) ? w0_y1 : w0_x1;
      const uint32_t wg8_1 = (c & 1) ? w8_y1 : w8_x1;
      if constexpr (kAct == kMXFP4) {
        const uint32_t af[4] = {wg0, wg8_0, wg1, wg8_1};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint32_t b0 = ld_x_fp4(h, kc >> 1, 0, 0);
          const uint32_t b1 = ld_x_fp4(h, kc >> 1, 0, 1);
          mma_w4a4(acc[j][h], af, b0, b1, sfa_j, 0, sfb[h], 0);
        }
      } else {
        const uint16_t sel0 = uint16_t((kc * 2) & 3);
        const uint16_t sel1 = uint16_t((kc * 2 + 1) & 3);
        const uint32_t a0[4] = {spread4(wg0, 0x4140u), spread4(wg8_0, 0x4140u),
                                spread4(wg0, 0x4342u), spread4(wg8_0, 0x4342u)};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint2 bh0 = ld_x_fp8(h, kc * 2);
          mma_w4a8(acc[j][h], a0, bh0.x, bh0.y, sfa_j, sel0, sfb[h], sel0);
        }
        const uint32_t a1[4] = {spread4(wg1, 0x4140u), spread4(wg8_1, 0x4140u),
                                spread4(wg1, 0x4342u), spread4(wg8_1, 0x4342u)};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint2 bh1 = ld_x_fp8(h, kc * 2 + 1);
          mma_w4a8(acc[j][h], a1, bh1.x, bh1.y, sfa_j, sel1, sfb[h], sel1);
        }
      }
    }
  }
}

__device__ __forceinline__ int act_idx_of_tile_smem(const int* tiles_prefix, int n_act, int g) {
  int lo = 0, hi = n_act - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (tiles_prefix[mid + 1] <= g)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

#ifndef TPMOE_V4_8G_MIN_BLOCKS
#define TPMOE_V4_8G_MIN_BLOCKS 2
#endif

template <int kAct, int kTileN, int kNb2>
__global__ void __launch_bounds__(kThreads, TPMOE_V4_8G_MIN_BLOCKS) tp_moe_v4_8g_kernel(Args a) {
  constexpr int NH = kTileN / kTile;
  constexpr int kRows2 = kWarps * kNb2 * 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int H = a.H, I_real = a.I_real, I_pad = a.I_pad, E = a.E, W = a.W, TOPK = a.TOPK,
            TCAP = a.TCAP;

  __shared__ int s_item, s_ok, s_epoch, s_ndone, s_last, s_wrote_lsa;
  __shared__ unsigned long long s_ep48;
  __shared__ unsigned long long s_st[16];
  __shared__ int s_done[kTileN], s_meta[kTileN];
  __shared__ float s_wk[kTileN];
  __shared__ __align__(16) float s_tile[kTileN][kRows2 < 256 ? 256 : kRows2];

  __shared__ int s_act_e[kMaxE];
  __shared__ int s_act_ne[kMaxE];
  __shared__ int s_act_tp[kMaxE + 1];
  __shared__ int s_act_tokp[kMaxE];

  auto stamp_set = [&](int idx) {
    if (a.stamps && threadIdx.x == 0) s_st[idx] = gtime();
  };

  struct KernelCfg {
    int rows1, nblk1, nblk2, grid_x, r_slot, r_half;
    size_t RX, rs_half_sock, rs_q_row, rs_half_gin;
  };
  __shared__ KernelCfg s_kc;

  if (a.stamps && threadIdx.x < 16) s_st[threadIdx.x] = (threadIdx.x == 0) ? gtime() : 0ull;
  if (threadIdx.x == 0) {
    s_ok = 1;
    s_wrote_lsa = 0;
    const int ep = static_cast<int>(*reinterpret_cast<volatile unsigned*>(a.ctr + kCtrEpoch) + 1u);
    s_epoch = ep;
    const unsigned long long ep_prev =
        *reinterpret_cast<volatile unsigned long long*>(a.ctr + kCtrCalls);
    const unsigned long long ep_next = (ep_prev + 1ull) & kEp48Mask;
    s_ep48 = ep_next ? ep_next : 1ull;
    const int r1 = kRowsPerItem / a.split1;
    const int r_slot = 1 + TCAP;
    s_kc = {r1,
            2 * I_real / r1,
            H / kRows2,
            int(gridDim.x),
            r_slot,
            (ep & 1) * W * r_slot,
            a.off.rx_max,
            size_t(ep & 1) * kSockSize * TCAP * H,
            a.off.rs_q_row,
            size_t(ep & 1) * TCAP * a.off.rs_q_row};
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) a.ctr[kCtrErr] = 0;
  __syncthreads();

  int* const ctr = a.ctr;
  auto is_ctrl_fn = []() { return blockIdx.x == 0; };
  auto is_gin_cta_fn = []() { return blockIdx.x + 1 == gridDim.x; };

  // ===========================================================================
  // PHASE 1 & 2: SOCKET-LOCAL-FIRST (t=5us) || CROSS-SOCKET 1-HOP GIN OVERLAP
  // ===========================================================================
  {
    Map* const gmap_sock = a.gmap;
    Map* const gmap_rem = a.gmap + 1;
    const int epoch = s_epoch;
    const unsigned long long ep48 = s_ep48;
    const uint32_t ep32 = (epoch == 0) ? 1u : static_cast<uint32_t>(epoch);
    const int ep_b = epoch & 1;
    const bool sock_first = (a.T <= 1);
    const int r_slot = s_kc.r_slot;
    const int r_half = s_kc.r_half;
    const int hdr_half = ep_b * W;
    const int rem_tok_base = kSockSize * TCAP * TOPK;
    uint8_t* const local_sym = a.lsa_ptr[a.loc_r];
    const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
    if (is_ctrl_fn()) {
      // CTA 0 (GIN ctx 1): Pack local routes -> 1 GIN put to a.partner + BAR1 LSA push to
      // intra-socket peers
      RouteRec* const loc_rec =
          reinterpret_cast<RouteRec*>(local_sym + a.off.route_in) + r_half + a.rank * r_slot;
      if (threadIdx.x == 0) {
        loc_rec[0].n_valid = a.T;
        loc_rec[0].pad[0] = loc_rec[0].pad[1] = loc_rec[0].pad[2] = 0;
      }
      for (int t = threadIdx.x; t < a.T; t += blockDim.x) {
        int64_t raw[kMaxTopk];
        float rw[kMaxTopk];
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          if (k < TOPK) {
            raw[k] = a.topk_ids[size_t(t) * TOPK + k];
            rw[k] = a.topk_w[size_t(t) * TOPK + k];
          } else {
            raw[k] = -1;
            rw[k] = 0.f;
          }
        }
        int nv = 0;
        RouteRec rec{};
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          bool ok = (k < TOPK) && (raw[k] >= 0) && (raw[k] < int64_t(E));
#pragma unroll
          for (int j = 0; j < k; ++j) ok &= (raw[j] != raw[k]);
          rec.ids[k] = ok ? int16_t(raw[k]) : int16_t(-1);
          rec.w[k] = ok ? rw[k] : 0.f;
          nv += ok ? 1 : 0;
        }
        rec.n_valid = nv;
        const uint4* const s4 = reinterpret_cast<const uint4*>(&rec);
        uint4* const d4 = reinterpret_cast<uint4*>(loc_rec + 1 + t);
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
      }
      __threadfence_system();
      __syncthreads();

      // Push local routes to 3 intra-socket LSA peers + cross-socket a.partner (P2P if enabled,
      // else GIN ctx 1)
      const int nq = (1 + a.T) * 4;
      const uint4* const src4 = reinterpret_cast<const uint4*>(loc_rec);
      const int push_peers = (a.p2p_partner != nullptr) ? kSockSize : (kSockSize - 1);
      for (int u = threadIdx.x; u < push_peers * nq; u += blockDim.x) {
        const int di = u / nq, q = u % nq;
        if (di < kSockSize - 1) {
          const int lj = (di < a.loc_r) ? di : (di + 1);
          uint4* const d4 =
              reinterpret_cast<uint4*>(reinterpret_cast<RouteRec*>(a.lsa_ptr[lj] + a.off.route_in) +
                                       r_half + a.rank * r_slot);
          d4[q] = src4[q];
        } else {
          uint4* const dp4 = reinterpret_cast<uint4*>(
              reinterpret_cast<RouteRec*>(a.p2p_partner + a.p2p_off.route_p2p) + ep_b * r_slot);
          dp4[q] = src4[q];
        }
      }
      __threadfence_system();
      __syncthreads();
      if (threadIdx.x < kSockSize) {
        const unsigned long long hdr_v = (static_cast<unsigned long long>(ep32) << 32) |
                                         static_cast<unsigned long long>(uint32_t(a.T));
        if (int(threadIdx.x) != a.loc_r) {
          unsigned long long* const hp =
              reinterpret_cast<unsigned long long*>(a.lsa_ptr[threadIdx.x] + a.off.route_hdr) +
              hdr_half + a.rank;
          st_rel_sys_u64(hp, hdr_v);
        } else if ((a.p2p_partner != nullptr)) {
          unsigned long long* const php =
              reinterpret_cast<unsigned long long*>(a.p2p_partner + a.p2p_off.route_flag_p2p) +
              ep_b;
          st_rel_sys_u64(php, hdr_v);
        }
      }
      if (!(a.p2p_partner != nullptr) && threadIdx.x == 0) {
        ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r{*a.dev_comm, 1,
                                                            NCCL_GIN_RESOURCE_SHARING_THREAD};
        const size_t roff = a.off.route_in + size_t(r_half + a.rank * r_slot) * sizeof(RouteRec);
        const size_t rbytes = size_t(1 + a.T) * sizeof(RouteRec);
        gin_r.put(wt, a.partner, a.win, roff, a.win, roff, rbytes,
                  ncclGin_StrongSignalAdd{kSigRoute, 1ull}, ncclGin_None{}, ncclCoopThread(),
                  ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
        ctr[kCtrGinRoutePutCnt] = ctr[kCtrGinRoutePutCnt] + 1;
      }
      stamp_set(8);  // route_push (P2P!)

      // ---- STEP 1A (FAST INTRA-SOCKET MAP, t=~4-5 us): wait ONLY for 3 intra-socket LSA peers!
      __shared__ int s_tw_s[kSockSize], s_tpre_s[kSockSize + 1];
      if (threadIdx.x < kSockSize) {
        const int lj = int(threadIdx.x);
        const int w = a.lsa_ranks[lj];
        if (lj == a.loc_r) {
          s_tw_s[lj] = a.T;
        } else {
          unsigned long long hdr = 0;
          const unsigned long long* const hp =
              reinterpret_cast<const unsigned long long*>(local_sym + a.off.route_hdr) + hdr_half +
              w;
          if (!wait_hdr_u64(hp, ep32, hdr)) {
            atomicExch(&s_ok, 0);
            s_tw_s[lj] = 0;
          } else {
            s_tw_s[lj] = int(hdr & 0xffffffffu);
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
          st_rel_gpu_i32(ctr + kCtrSockMapReady, epoch);
          st_rel_gpu_i32(ctr + kCtrMapReady, epoch);
        }
        goto exit_kernel;
      }

      auto build_map = [&](Map* gm, const int* tpre_arr, int n_ranks, const int* rank_list,
                           int exp_tok_off) {
        int* const s_hist = reinterpret_cast<int*>(&s_tile[0][0]);
        for (int e = threadIdx.x; e < E; e += blockDim.x) s_hist[e] = 0;
        __syncthreads();
        const int T_sub = tpre_arr[n_ranks];
        const RouteRec* const rb_all =
            reinterpret_cast<const RouteRec*>(local_sym + a.off.route_in) + r_half;
        for (int u = threadIdx.x; u < T_sub * TOPK; u += blockDim.x) {
          const int gtok = u / TOPK, k = u % TOPK;
          int j = 0;
          while (gtok >= tpre_arr[j + 1]) ++j;
          const int t = gtok - tpre_arr[j];
          const int w = rank_list ? rank_list[j] : j;
          const int e = int(rb_all[w * r_slot + 1 + t].ids[k]);
          if (e >= 0) atomicAdd(&s_hist[e], 1);
        }
        __syncthreads();
        if (warp == 0) {
          int act_sum = 0, tile_sum = 0, tok_sum = 0;
          for (int base = 0; base < E; base += 32) {
            const int e = base + lane;
            const int n = (e < E) ? s_hist[e] : 0;
            const int is_act = (n > 0) ? 1 : 0;
            const int nt = (n + kTileN - 1) / kTileN;
            int a_incl = is_act, t_incl = nt, r_incl = n;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int av = __shfl_up_sync(0xffffffffu, a_incl, o);
              const int tv = __shfl_up_sync(0xffffffffu, t_incl, o);
              const int rv = __shfl_up_sync(0xffffffffu, r_incl, o);
              if (lane >= o) {
                a_incl += av;
                t_incl += tv;
                r_incl += rv;
              }
            }
            if (e < E) {
              if (is_act) {
                const int ai = act_sum + a_incl - 1;
                gm->e_to_act[e] = ai;
                gm->act_e[ai] = e;
                gm->act_ne[ai] = n;
                gm->act_tiles_prefix[ai + 1] = tile_sum + t_incl;
                gm->act_tok_prefix[ai] = tok_sum + r_incl - n;
                gm->slot_cnt[ai] = 0;
              } else {
                gm->e_to_act[e] = -1;
              }
            }
            act_sum += __shfl_sync(0xffffffffu, a_incl, 31);
            tile_sum += __shfl_sync(0xffffffffu, t_incl, 31);
            tok_sum += __shfl_sync(0xffffffffu, r_incl, 31);
          }
          if (lane == 0) {
            gm->n_act = act_sum;
            gm->ntiles = tile_sum;
            gm->T_all = T_sub;
            gm->act_tiles_prefix[0] = 0;
            gm->act_tok_prefix[act_sum] = tok_sum;
          }
        }
        __syncthreads();
        // SMEM slot_cnt (reuses s_hist -> eliminates 3072 global atomics on CTA 0 at B=64!)
        const int n_act_m = gm->n_act;
        for (int i = threadIdx.x; i < n_act_m; i += blockDim.x) s_hist[i] = 0;
        __syncthreads();
        for (int u = threadIdx.x; u < T_sub * TOPK; u += blockDim.x) {
          const int gtok = u / TOPK, k = u % TOPK;
          int j = 0;
          while (gtok >= tpre_arr[j + 1]) ++j;
          const int t = gtok - tpre_arr[j];
          const int w = rank_list ? rank_list[j] : j;
          const int e = int(rb_all[w * r_slot + 1 + t].ids[k]);
          if (e >= 0) {
            const int ai = gm->e_to_act[e];
            const int slot = atomicAdd(&s_hist[ai], 1);
            a.exp_tok[exp_tok_off + gm->act_tok_prefix[ai] + slot] = (w << 16) | (t << 3) | k;
          }
        }
        const int h8 = H >> 3;
        for (int gtok = warp; gtok < T_sub; gtok += kWarps) {
          int j = 0;
          while (gtok >= tpre_arr[j + 1]) ++j;
          const int t = gtok - tpre_arr[j];
          const int w = rank_list ? rank_list[j] : j;
          if (rb_all[w * r_slot + 1 + t].n_valid != 0) continue;
          const int dst_lj = a.rank_to_lj[w];
          const size_t base_off = a.rank_is_local[w] ? a.off.rs_local : a.off.rs_proxy;
          if (lane == 0 && dst_lj != a.loc_r) s_wrote_lsa = 1;
          uint4* const dst = reinterpret_cast<uint4*>(
              reinterpret_cast<__nv_bfloat16*>(a.lsa_ptr[dst_lj] + base_off) + s_kc.rs_half_sock +
              (size_t(a.loc_r) * TCAP + t) * H);
          for (int v = lane; v < h8; v += 32) dst[v] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
      };

      if (threadIdx.x == 0) {
        int sum = 0;
        s_tpre_s[0] = 0;
        for (int j = 0; j < kSockSize; ++j) {
          sum += s_tw_s[j];
          s_tpre_s[j + 1] = sum;
        }
        ctr[kCtrMapErr] = 0;
      }
      __syncthreads();
      if (sock_first) {
        build_map(gmap_sock, s_tpre_s, kSockSize, a.lsa_ranks, 0);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) st_rel_gpu_i32(ctr + kCtrSockMapReady, epoch);
        stamp_set(12);  // sock_map_ready
      }

      // ---- STEP 1B: Receive a.partner's routes (BAR1 P2P if enabled, else Pure-GIN ctx 1) &
      // relay!
      __shared__ int s_tp;
      if (threadIdx.x == 0) {
        if ((a.p2p_partner != nullptr)) {
          unsigned long long phdr = 0;
          const unsigned long long* const php =
              reinterpret_cast<const unsigned long long*>(a.p2p_local + a.p2p_off.route_flag_p2p) +
              ep_b;
          if (!wait_hdr_u64(php, ep32, phdr)) {
            s_ok = 0;
          } else {
            const int tp = int(phdr & 0xffffffffu);
            s_tp = tp;
            ctr[kCtrPartnerT] = tp;
            __threadfence();
            st_rel_gpu_i32(ctr + kCtrPartnerTRdy, epoch);
          }
        } else {
          ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r{*a.dev_comm, 1,
                                                              NCCL_GIN_RESOURCE_SHARING_THREAD};
          unsigned long long* const seq_p =
              reinterpret_cast<unsigned long long*>(ctr + kCtrGinRouteSeq);
          const uint64_t target_sig = (*seq_p) + 1ull;
          *seq_p = target_sig;
          const uint64_t t0 = gtime();
          while (gin_r.readSignal(kSigRoute, 64, cuda::memory_order_acquire) < target_sig) {
            if (gtime() - t0 > kSpinNs) {
              s_ok = 0;
              break;
            }
          }
          if (s_ok) {
            const RouteRec* const gin_rec =
                reinterpret_cast<const RouteRec*>(local_sym + a.off.route_in) + r_half +
                a.partner * r_slot;
            const int tp = __ldcv(&gin_rec[0].n_valid);
            s_tp = tp;
            ctr[kCtrPartnerT] = tp;
            __threadfence();
            st_rel_gpu_i32(ctr + kCtrPartnerTRdy, epoch);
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
          st_rel_gpu_i32(ctr + kCtrSockMapReady, epoch);
          st_rel_gpu_i32(ctr + kCtrMapReady, epoch);
        }
        goto exit_kernel;
      }
      const int T_p = s_tp;
      const RouteRec* const p_rec =
          (a.p2p_partner != nullptr)
              ? (reinterpret_cast<const RouteRec*>(a.p2p_local + a.p2p_off.route_p2p) +
                 ep_b * r_slot)
              : (reinterpret_cast<const RouteRec*>(local_sym + a.off.route_in) + r_half +
                 a.partner * r_slot);
      const int nq_p = (1 + T_p) * 4;
      const uint4* const psrc4 = reinterpret_cast<const uint4*>(p_rec);
      if ((a.p2p_partner != nullptr)) {
        for (int u = threadIdx.x; u < kSockSize * nq_p; u += blockDim.x) {
          const int lj = u / nq_p, q = u % nq_p;
          uint4* const d4 =
              reinterpret_cast<uint4*>(reinterpret_cast<RouteRec*>(a.lsa_ptr[lj] + a.off.route_in) +
                                       r_half + a.partner * r_slot);
          d4[q] = psrc4[q];
        }
      } else {
        for (int u = threadIdx.x; u < (kSockSize - 1) * nq_p; u += blockDim.x) {
          const int di = u / nq_p, q = u % nq_p;
          const int lj = (di < a.loc_r) ? di : (di + 1);
          uint4* const d4 =
              reinterpret_cast<uint4*>(reinterpret_cast<RouteRec*>(a.lsa_ptr[lj] + a.off.route_in) +
                                       r_half + a.partner * r_slot);
          d4[q] = psrc4[q];
        }
      }
      __threadfence_system();
      __syncthreads();
      if (threadIdx.x < kSockSize && int(threadIdx.x) != a.loc_r) {
        unsigned long long* const hp =
            reinterpret_cast<unsigned long long*>(a.lsa_ptr[threadIdx.x] + a.off.route_hdr) +
            hdr_half + a.partner;
        st_rel_sys_u64(hp, (static_cast<unsigned long long>(ep32) << 32) |
                               static_cast<unsigned long long>(uint32_t(T_p)));
      }
      __shared__ int s_tw_r[kSockSize], s_tpre_r[kSockSize + 1];
      if (threadIdx.x < kSockSize) {
        const int lj = int(threadIdx.x);
        const int w = a.rem_ranks[lj];
        if (w == a.partner) {
          s_tw_r[lj] = T_p;
        } else {
          unsigned long long hdr = 0;
          const unsigned long long* const hp =
              reinterpret_cast<const unsigned long long*>(local_sym + a.off.route_hdr) + hdr_half +
              w;
          if (!wait_hdr_u64(hp, ep32, hdr)) {
            atomicExch(&s_ok, 0);
            s_tw_r[lj] = 0;
          } else {
            s_tw_r[lj] = int(hdr & 0xffffffffu);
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
          st_rel_gpu_i32(ctr + kCtrSockMapReady, epoch);
          st_rel_gpu_i32(ctr + kCtrMapReady, epoch);
        }
        goto exit_kernel;
      }
      stamp_set(9);  // rem routes ok
      if (sock_first) {
        if (threadIdx.x == 0) {
          int sum = 0;
          s_tpre_r[0] = 0;
          for (int j = 0; j < kSockSize; ++j) {
            sum += s_tw_r[j];
            s_tpre_r[j + 1] = sum;
          }
        }
        __syncthreads();
        build_map(gmap_rem, s_tpre_r, kSockSize, a.rem_ranks, rem_tok_base);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) st_rel_gpu_i32(ctr + kCtrMapReady, epoch);
      } else {
        // Single unified 8-rank wave (1x weight reads!) in gmap_sock; gmap_rem empty
        __shared__ int s_tpre_all[kMaxWorld + 1];
        if (threadIdx.x == 0) {
          int sum = 0;
          s_tpre_all[0] = 0;
          for (int w = 0; w < W; ++w) {
            const int tw = a.rank_is_local[w] ? s_tw_s[a.rank_to_lj[w]] : s_tw_r[a.rank_to_lj[w]];
            sum += tw;
            s_tpre_all[w + 1] = sum;
          }
          gmap_rem->n_act = 0;
          gmap_rem->ntiles = 0;
        }
        __syncthreads();
        build_map(gmap_sock, s_tpre_all, W, nullptr, 0);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
          st_rel_gpu_i32(ctr + kCtrSockMapReady, epoch);
          st_rel_gpu_i32(ctr + kCtrMapReady, epoch);
        }
      }
      stamp_set(10);  // map ready
    } else if (is_gin_cta_fn()) {
      // Dedicated Hybrid Cross-Socket Comm CTA:
      //   - Small tokens (T<=2): direct 1.0 us BAR1 P2P (eliminates 17us GIN RTT at B=1!)
      //   - Bulk tokens  (T>2):  46 GB/s CX8 GDAKI GIN (ctx 0)
      ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_t{*a.dev_comm, 0,
                                                          NCCL_GIN_RESOURCE_SHARING_THREAD};
      if (threadIdx.x == 0) {
        if (a.T > 0) {
          if (!wait_ge(ctr + kCtrGinTokGo, epoch, false)) s_ok = 0;
        }
      }
      __syncthreads();
      if (!s_ok) {
        if (threadIdx.x == 0) {
          atomicExch(ctr + kCtrErr, kErrTokWait);
          atomicAdd(ctr + kCtrErrCount, 1);
          st_rel_gpu_i32(ctr + kCtrPartnerTokRdy, -epoch);
        }
        goto exit_kernel;
      }

      // ---- Send local tokens to a.partner (P2P if (a.p2p_partner != nullptr) && T<=kMaxSmallP2P,
      // else CX8 GIN)
      if ((a.p2p_partner != nullptr) && a.T <= kMaxSmallP2P) {
        if (a.T > 0) {
          const int tot_u4 = a.T * int(s_kc.RX >> 4);
          const uint4* const src4 = reinterpret_cast<const uint4*>(local_sym + a.off.pool_in +
                                                                   size_t(a.rank) * TCAP * s_kc.RX);
          uint4* const dst4 = reinterpret_cast<uint4*>(a.p2p_partner + a.p2p_off.small_tok_p2p +
                                                       size_t(ep_b) * kMaxSmallP2P * s_kc.RX);
          for (int q = threadIdx.x; q < tot_u4; q += blockDim.x) dst4[q] = src4[q];
          __threadfence_system();
          __syncthreads();
        }
        if (threadIdx.x == 0) {
          unsigned long long* const tf =
              reinterpret_cast<unsigned long long*>(a.p2p_partner + a.p2p_off.small_tok_flag) +
              ep_b;
          st_rel_sys_u64(tf, ep48);
        }
      } else if (threadIdx.x == 0) {
        __threadfence_system();
        if (a.T > 0) {
          const size_t poff = a.off.pool_in + size_t(a.rank) * TCAP * s_kc.RX;
          gin_t.put(wt, a.partner, a.win, poff, a.win, poff, size_t(a.T) * s_kc.RX,
                    ncclGin_StrongSignalAdd{kSigTok, 1ull}, ncclGin_None{}, ncclCoopThread(),
                    ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
        } else {
          gin_t.signal(wt, a.partner, ncclGin_StrongSignalAdd{kSigTok, 1ull}, ncclCoopThread(),
                       ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
        }
        ctr[kCtrGinPutCnt] = ctr[kCtrGinPutCnt] + 1;
      }

      // ---- Wait for a.partner's T_p (arrives at t=~2us via P2P route!) then receive a.partner's
      // tokens
      if (threadIdx.x == 0) {
        if (!wait_ge(ctr + kCtrPartnerTRdy, epoch, false)) s_ok = 0;
      }
      __syncthreads();
      if (!s_ok) {
        if (threadIdx.x == 0) {
          atomicExch(ctr + kCtrErr, kErrTokWait);
          atomicAdd(ctr + kCtrErrCount, 1);
          st_rel_gpu_i32(ctr + kCtrPartnerTokRdy, -epoch);
        }
        goto exit_kernel;
      }
      const int T_p = __ldcg(ctr + kCtrPartnerT);
      if ((a.p2p_partner != nullptr) && T_p <= kMaxSmallP2P) {
        if (threadIdx.x == 0) {
          const unsigned long long* const tf =
              reinterpret_cast<const unsigned long long*>(a.p2p_local + a.p2p_off.small_tok_flag) +
              ep_b;
          if (!wait_u64_eq(tf, ep48)) s_ok = 0;
        }
        __syncthreads();
        if (!s_ok) {
          if (threadIdx.x == 0) {
            atomicExch(ctr + kCtrErr, kErrTokWait);
            atomicAdd(ctr + kCtrErrCount, 1);
            st_rel_gpu_i32(ctr + kCtrPartnerTokRdy, -epoch);
          }
          goto exit_kernel;
        }
        // Copy a.partner's small tokens from p2p_local -> local pool_in[a.partner] AND 3
        // intra-socket peers!
        if (T_p > 0) {
          const int tot_u4 = T_p * int(s_kc.RX >> 4);
          const uint4* const src4 = reinterpret_cast<const uint4*>(
              a.p2p_local + a.p2p_off.small_tok_p2p + size_t(ep_b) * kMaxSmallP2P * s_kc.RX);
          for (int u = threadIdx.x; u < kSockSize * tot_u4; u += blockDim.x) {
            const int lj = u / tot_u4, q = u % tot_u4;
            uint4* const d4 = reinterpret_cast<uint4*>(a.lsa_ptr[lj] + a.off.pool_in +
                                                       size_t(a.partner) * TCAP * s_kc.RX);
            d4[q] = src4[q];
          }
          __threadfence_system();
          __syncthreads();
          for (int u = threadIdx.x; u < kSockSize * T_p; u += blockDim.x) {
            const int lj = u / T_p, t = u % T_p;
            unsigned long long* const tf =
                reinterpret_cast<unsigned long long*>(a.lsa_ptr[lj] + a.off.tok_flag) +
                size_t(a.partner) * TCAP + t;
            st_rel_sys_u64(tf, ep48);
          }
        }
        __syncthreads();
        if (!sock_first && threadIdx.x == 0) st_rel_gpu_i32(ctr + kCtrPartnerTokRdy, epoch);
      } else {
        if (threadIdx.x == 0) {
          unsigned long long* const seq_p =
              reinterpret_cast<unsigned long long*>(ctr + kCtrGinTokSeq);
          const uint64_t target_sig = (*seq_p) + 1ull;
          *seq_p = target_sig;
          const uint64_t t0 = gtime();
          while (gin_t.readSignal(kSigTok, 64, cuda::memory_order_acquire) < target_sig) {
            if (gtime() - t0 > kSpinNs) {
              s_ok = 0;
              break;
            }
          }
        }
        __syncthreads();
        if (!s_ok) {
          if (threadIdx.x == 0) {
            atomicExch(ctr + kCtrErr, kErrTokWait);
            atomicAdd(ctr + kCtrErrCount, 1);
            st_rel_gpu_i32(ctr + kCtrPartnerTokRdy, -epoch);
          }
          goto exit_kernel;
        }
        for (int t = threadIdx.x; t < T_p; t += blockDim.x) {
          unsigned long long* const tf =
              reinterpret_cast<unsigned long long*>(local_sym + a.off.tok_flag) +
              size_t(a.partner) * TCAP + t;
          st_rel_sys_u64(tf, ep48);
        }
        if (!sock_first && s_kc.grid_x > 100) {
          __syncthreads();
          if (threadIdx.x == 0) st_rel_gpu_i32(ctr + kCtrPartnerTokRdy, epoch);
        } else if (T_p > 0) {
          const int tot_u4 = T_p * int(s_kc.RX >> 4);
          const uint4* const src4 = reinterpret_cast<const uint4*>(
              local_sym + a.off.pool_in + size_t(a.partner) * TCAP * s_kc.RX);
          for (int u = threadIdx.x; u < (kSockSize - 1) * tot_u4; u += blockDim.x) {
            const int di = u / tot_u4, q = u % tot_u4;
            const int lj = (di < a.loc_r) ? di : (di + 1);
            uint4* const d4 = reinterpret_cast<uint4*>(a.lsa_ptr[lj] + a.off.pool_in +
                                                       size_t(a.partner) * TCAP * s_kc.RX);
            d4[q] = src4[q];
          }
          __threadfence_system();
          __syncthreads();
          for (int u = threadIdx.x; u < (kSockSize - 1) * T_p; u += blockDim.x) {
            const int di = u / T_p, t = u % T_p;
            const int lj = (di < a.loc_r) ? di : (di + 1);
            unsigned long long* const tf =
                reinterpret_cast<unsigned long long*>(a.lsa_ptr[lj] + a.off.tok_flag) +
                size_t(a.partner) * TCAP + t;
            st_rel_sys_u64(tf, ep48);
          }
          __syncthreads();
        }
      }
      stamp_set(1);  // token relay done
    } else {
      // Worker CTAs 1..grid-2:
      //   - CTAs 1..min(T, 64): push local tokens -> local pool_in + 3 intra-socket peers
      //   - When !sock_first: CTAs 65..96 (32 CTAs!) relay a.partner's T_p tokens in parallel over
      //   BAR1!
      const int worker_id = int(blockIdx.x) - 1;
      const int max_workers = (s_kc.grid_x > 2) ? (s_kc.grid_x - 2) : 1;
      const int raw_push = (a.T < 64) ? a.T : 64;
      const int n_push_ctas = (raw_push < max_workers) ? raw_push : max_workers;
      const int n_relay_ctas = (!sock_first && s_kc.grid_x > 100) ? 32 : 0;

      if (worker_id < n_push_ctas) {
        uint8_t* const s_q = reinterpret_cast<uint8_t*>(&s_tile[0][0]);
        constexpr int kXDiv = (kAct == kMXFP4) ? 2 : 1;
        const int x_bytes = H / kXDiv;
        uint8_t* const s_sc = s_q + x_bytes;
        const int n_q16 = x_bytes / 16;
        const int n_sc8 = (H / 32) / 8;
        const int per = n_q16 + n_sc8;

        for (int t = worker_id; t < a.T; t += n_push_ctas) {
          if (a.x_bf16 != nullptr) {
            const int ng = H >> 5;
#pragma unroll 1
            for (int g_i = threadIdx.x; g_i < ng; g_i += blockDim.x) {
              const uint4* const src_b =
                  reinterpret_cast<const uint4*>(a.x_bf16 + size_t(t) * H + g_i * 32);
              float v[32];
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const uint4 u = src_b[q];
                const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  const float2 f = __bfloat1622float2(b2[r]);
                  v[q * 8 + r * 2] = f.x;
                  v[q * 8 + r * 2 + 1] = f.y;
                }
              }
              if constexpr (kAct == kMXFP4) {
                uint32_t q4[4];
                s_sc[g_i] = quant32_mxfp4(v, q4);
                reinterpret_cast<uint4*>(s_q)[g_i] = make_uint4(q4[0], q4[1], q4[2], q4[3]);
              } else {
                uint32_t q8[8];
                s_sc[g_i] = quant32_mxfp8(v, q8);
                uint4* const d4 = reinterpret_cast<uint4*>(s_q + g_i * 32);
                d4[0] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
                d4[1] = make_uint4(q8[4], q8[5], q8[6], q8[7]);
              }
            }
          } else {
            for (int q = threadIdx.x; q < n_q16; q += blockDim.x)
              reinterpret_cast<uint4*>(s_q)[q] =
                  reinterpret_cast<const uint4*>(a.x + size_t(t) * x_bytes)[q];
            for (int q = threadIdx.x; q < n_sc8; q += blockDim.x)
              reinterpret_cast<uint2*>(s_sc)[q] =
                  reinterpret_cast<const uint2*>(a.x_sf + size_t(t) * (H >> 5))[q];
          }
          __syncthreads();

          for (int u = threadIdx.x; u < kSockSize * per; u += blockDim.x) {
            const int lj = u / per, q = u % per;
            uint8_t* const d =
                a.lsa_ptr[lj] + a.off.pool_in + (size_t(a.rank) * TCAP + t) * s_kc.RX;
            if (q < n_q16)
              reinterpret_cast<uint4*>(d)[q] = reinterpret_cast<const uint4*>(s_q)[q];
            else
              reinterpret_cast<uint2*>(d + x_bytes)[q - n_q16] =
                  reinterpret_cast<const uint2*>(s_sc)[q - n_q16];
          }
          __threadfence_system();
          __syncthreads();
          if (threadIdx.x < kSockSize) {
            unsigned long long* const tf =
                reinterpret_cast<unsigned long long*>(a.lsa_ptr[threadIdx.x] + a.off.tok_flag) +
                size_t(a.rank) * TCAP + t;
            st_rel_sys_u64(tf, ep48);
          }
          __syncthreads();
        }
        if (threadIdx.x == 0) {
          if (atom_add_acq_rel_gpu(ctr + kCtrLocTokDone, 1) == n_push_ctas - 1) {
            st_rel_gpu_i32(ctr + kCtrGinTokGo, epoch);
          }
        }
      } else if (n_relay_ctas > 0 && worker_id >= n_push_ctas &&
                 worker_id < n_push_ctas + n_relay_ctas) {
        // 32 parallel CTAs relay a.partner's T_p tokens across our 3 intra-socket BAR1 peers!
        const int rel_id = worker_id - n_push_ctas;
        if (threadIdx.x == 0) {
          const uint64_t t0 = gtime();
          while (true) {
            const int v = ld_acq_gpu_i32(ctr + kCtrPartnerTokRdy);
            if (v == epoch) break;
            if (v == -epoch || gtime() - t0 > kSpinNs) {
              s_ok = 0;
              break;
            }
          }
        }
        __syncthreads();
        if (!s_ok) goto exit_kernel;
        const int T_p = __ldcg(ctr + kCtrPartnerT);
        if (T_p > 0 && !((a.p2p_partner != nullptr) && T_p <= kMaxSmallP2P)) {
          const int row_u4 = int(s_kc.RX >> 4);
          for (int t = rel_id; t < T_p; t += n_relay_ctas) {
            const uint4* const src4 = reinterpret_cast<const uint4*>(
                local_sym + a.off.pool_in + (size_t(a.partner) * TCAP + t) * s_kc.RX);
            for (int u = threadIdx.x; u < (kSockSize - 1) * row_u4; u += blockDim.x) {
              const int di = u / row_u4, q = u % row_u4;
              const int lj = (di < a.loc_r) ? di : (di + 1);
              uint4* const d4 = reinterpret_cast<uint4*>(a.lsa_ptr[lj] + a.off.pool_in +
                                                         (size_t(a.partner) * TCAP + t) * s_kc.RX);
              d4[q] = src4[q];
            }
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x < kSockSize && int(threadIdx.x) != a.loc_r) {
              unsigned long long* const tf =
                  reinterpret_cast<unsigned long long*>(a.lsa_ptr[threadIdx.x] + a.off.tok_flag) +
                  size_t(a.partner) * TCAP + t;
              st_rel_sys_u64(tf, ep48);
            }
            __syncthreads();
          }
        }
        stamp_set(1);
        __syncthreads();
      }
    }
  }  // end Phase 1 & 2 scope

  // ===========================================================================
  // PHASE 3: TWO-WAVE COMPUTE
  //   - Wave 0 (intra-socket gmap_sock): starts IMMEDIATELY at t=~5 us (while GIN AG runs!)
  //   - Wave 1 (remote-socket gmap_rem): seamless handoff once GIN routes+tokens ready!
  // ===========================================================================
  {
    struct P3Cfg {
      int n_act, ntiles, n1, n2, total_items;
    };
    struct ItemDesc {
      int l1, act_i, e, tile, tile_g, rbk, ne, ntok, sp1, rows1, wpb, Kp;
    };
    __shared__ P3Cfg s_p3;
    __shared__ ItemDesc s_cur;

    const int g = lane >> 2, c = lane & 3;
    constexpr int kXDiv = (kAct == kMXFP4) ? 2 : 1;

    for (int wave = 0; wave < 2; ++wave) {
      // Wait for this wave's Map ready (Wave 0: kCtrSockMapReady ~5us; Wave 1: kCtrMapReady)
      if (!is_ctrl_fn()) {
        if (threadIdx.x == 0) {
          const int ready_idx = (wave == 0) ? kCtrSockMapReady : kCtrMapReady;
          s_ok = wait_ge(ctr + ready_idx, s_epoch, false) ? 1 : 0;
          if (!s_ok || __ldcg(ctr + kCtrMapErr) != 0) s_ok = 0;
        }
        __syncthreads();
        if (!s_ok) goto exit_kernel;
      }
      // CTA 0 skips Wave 0 ONLY in sock_first mode (in unified mode, Wave 0 IS the whole work!)
      if (is_ctrl_fn() && (a.T <= 1) && wave == 0) continue;

      const Map* const gm = (wave == 0) ? a.gmap : (a.gmap + 1);
      const int q_idx = (wave == 0) ? kCtrQueueSock : kCtrQueueRem;
      const int l1_base = (wave == 0) ? kCtrL1Sock : kCtrL1Rem;
      const int exp_tok_off = (wave == 0) ? 0 : (kSockSize * TCAP * TOPK);
      const int tile_off = (wave == 0) ? 0 : __ldcg(&a.gmap->ntiles);

      __syncthreads();
      if (threadIdx.x == 0) {
        const int n_act = __ldcg(&gm->n_act);
        const int ntiles = __ldcg(&gm->ntiles);
        const int n1 = ntiles * s_kc.nblk1;
        const int n2 = ntiles * s_kc.nblk2;
        s_p3 = {n_act, ntiles, n1, n2, n1 + n2};
      }
      __syncthreads();
      if (s_p3.total_items == 0) {
        __syncthreads();
        continue;
      }

      const int n_act = s_p3.n_act;
      for (int i = threadIdx.x; i < n_act; i += blockDim.x) {
        s_act_e[i] = __ldcg(&gm->act_e[i]);
        s_act_ne[i] = __ldcg(&gm->act_ne[i]);
        s_act_tp[i] = __ldcg(&gm->act_tiles_prefix[i]);
        s_act_tokp[i] = __ldcg(&gm->act_tok_prefix[i]);
      }
      if (threadIdx.x == 0) s_act_tp[n_act] = s_p3.ntiles;
      __syncthreads();

      while (true) {
        if (threadIdx.x == 0) {
          const int item = atomicAdd(ctr + q_idx, 1);
          s_item = item;
          if (item < s_p3.total_items) {
            const int l1_i = (item < s_p3.n1) ? 1 : 0;
            int tile_g = 0, rbk = 0;
            if (l1_i) {
              tile_g = item / s_kc.nblk1;
              rbk = item % s_kc.nblk1;
            } else {
              const int li = item - s_p3.n1;
              if (a.rbmajor) {
                rbk = li / s_p3.ntiles;
                tile_g = li % s_p3.ntiles;
              } else {
                tile_g = li / s_kc.nblk2;
                rbk = li % s_kc.nblk2;
              }
            }
            const int ai = act_idx_of_tile_smem(s_act_tp, n_act, tile_g);
            const int tile = tile_g - s_act_tp[ai];
            const int ne = s_act_ne[ai];
            const int ntok = min(kTileN, ne - tile * kTileN);
            s_cur = {l1_i,     ai,         s_act_e[ai],       tile,        tile_g, rbk, ne, ntok,
                     a.split1, s_kc.rows1, kWarps / a.split1, H / a.split1};
          }
        }
        __syncthreads();
        if (s_item >= s_p3.total_items) break;

        if (s_cur.l1) {
          const uint8_t* const local_sym = a.lsa_ptr[a.loc_r];
          const uint8_t* const pool = local_sym + a.off.pool_in;
          const size_t x_bytes = size_t(H / kXDiv);
          const size_t inter_row_b = size_t(I_pad / kXDiv);
          int4 tm = make_int4(0, 0, 0, 0);
          if (threadIdx.x < s_cur.ntok) {
            const int packed = __ldcg(a.exp_tok + exp_tok_off + s_act_tokp[s_cur.act_i] +
                                      s_cur.tile * kTileN + threadIdx.x);
            const int w = packed >> 16;
            const int t = (packed >> 3) & 0x1fff;
            const int rk = packed & 7;
            const unsigned long long* const tflags =
                reinterpret_cast<const unsigned long long*>(local_sym + a.off.tok_flag);
            if (!wait_u64_eq(tflags + size_t(w) * TCAP + t, s_ep48)) {
              atomicExch(ctr + kCtrErr, kErrTokWait);
              atomicAdd(ctr + kCtrErrCount, 1);
              s_ok = 0;
            }
            s_meta[threadIdx.x] = w * TCAP + t;
            if (s_cur.rbk == 0) {
              const RouteRec* const rb_all =
                  reinterpret_cast<const RouteRec*>(local_sym + a.off.route_in) + s_kc.r_half;
              const RouteRec& r = rb_all[w * s_kc.r_slot + 1 + t];
              tm = make_int4(w * TCAP + t, __float_as_int(r.w[rk]), r.n_valid, rk);
            }
          }
          __syncthreads();
          if (a.stamps && threadIdx.x == 0 && !s_st[2]) s_st[2] = gtime();
          if (!s_ok) goto exit_kernel;
          if (s_cur.rbk == 0 && threadIdx.x < s_cur.ntok)
            a.tmeta[size_t(s_cur.tile_g + tile_off) * kTileN + threadIdx.x] = tm;

          float acc[1][NH][4];
          const int wpb = s_cur.wpb;
          const int blk = warp % wpb, kp = warp / wpb;
          const int Kp = s_cur.Kp;
          const int nb0 = (s_cur.rbk * s_cur.rows1) / 16 + blk;
          int row_idx[NH];
#pragma unroll
          for (int h = 0; h < NH; ++h)
            row_idx[h] = s_meta[(h * 8 + g < s_cur.ntok) ? (h * 8 + g) : 0];
          item_gemm<kAct, NH, 1>(
              acc, a.l1 + size_t(s_cur.e) * a.l1_stride,
              reinterpret_cast<const uint32_t*>(a.l1s + size_t(s_cur.e) * a.l1s_stride), nb0, H,
              kp * Kp, Kp, pool, s_kc.RX, pool + x_bytes, s_kc.RX, row_idx, lane);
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
          const int kItemInter = s_cur.rows1 >> 1;
          const int kGroups = kItemInter >> 5;
          const float lim = a.swiglu_limit;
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
              const size_t r = size_t(s_cur.tile_g + tile_off) * kTileN + tk;
              const int col0 = s_cur.rbk * kItemInter + gi * 32;
              uint8_t sc;
              if constexpr (kAct == kMXFP4) {
                uint32_t q4[4];
                sc = quant32_mxfp4(v, q4);
                *reinterpret_cast<uint4*>(a.inter + r * inter_row_b + (col0 >> 1)) =
                    make_uint4(q4[0], q4[1], q4[2], q4[3]);
              } else {
                uint32_t q8[8];
                sc = quant32_mxfp8(v, q8);
                uint4* const d4 = reinterpret_cast<uint4*>(a.inter + r * inter_row_b + col0);
                d4[0] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
                d4[1] = make_uint4(q8[4], q8[5], q8[6], q8[7]);
              }
              reinterpret_cast<uint8_t*>(a.inter_s + r * inter_s_words(I_pad))[col0 >> 5] = sc;
              if (I_pad > I_real && s_cur.rbk == s_kc.nblk1 - 1 && gi == kGroups - 1) {
                if constexpr (kAct == kMXFP4) {
                  *reinterpret_cast<uint4*>(a.inter + r * inter_row_b + (I_real >> 1)) =
                      make_uint4(0, 0, 0, 0);
                } else {
                  uint4* const p4 = reinterpret_cast<uint4*>(a.inter + r * inter_row_b + I_real);
                  p4[0] = make_uint4(0, 0, 0, 0);
                  p4[1] = make_uint4(0, 0, 0, 0);
                }
                reinterpret_cast<uint8_t*>(a.inter_s + r * inter_s_words(I_pad))[I_real >> 5] = 127;
              }
            }
          }
          __threadfence();
          __syncthreads();
          if (threadIdx.x == 0) atom_add_acq_rel_gpu(ctr + l1_base + s_cur.act_i, 1);
          stamp_set(13);
        } else {
          if (threadIdx.x == 0) {
            const int need = ((s_cur.ne + kTileN - 1) / kTileN) * s_kc.nblk1;
            if (!wait_ge(ctr + l1_base + s_cur.act_i, need, false)) {
              atomicExch(ctr + kCtrErr, kErrL1Wait);
              atomicAdd(ctr + kCtrErrCount, 1);
              s_ok = 0;
            }
          }
          __syncthreads();
          if (a.stamps && threadIdx.x == 0 && !s_st[14]) s_st[14] = gtime();
          if (!s_ok) goto exit_kernel;

          const int r0_i = (s_cur.tile_g + tile_off) * kTileN;
          if (threadIdx.x < s_cur.ntok) {
            const int4 tm = __ldcg(a.tmeta + r0_i + threadIdx.x);
            s_meta[threadIdx.x] = tm.x;
            s_wk[threadIdx.x] = __int_as_float(tm.y);
            s_done[threadIdx.x] = tm.z;
          }
          float acc[kNb2][NH][4];
          const int nb0 = (s_cur.rbk * kRows2) / 16 + warp * kNb2;
          int row_idx[NH];
#pragma unroll
          for (int h = 0; h < NH; ++h)
            row_idx[h] = r0_i + ((h * 8 + g < s_cur.ntok) ? (h * 8 + g) : 0);
          const size_t inter_row_b = size_t(I_pad / kXDiv);
          const size_t isw_bytes = size_t(inter_s_words(I_pad)) * 4;
          item_gemm<kAct, NH, kNb2>(
              acc, a.l2 + size_t(s_cur.e) * a.l2_stride,
              reinterpret_cast<const uint32_t*>(a.l2s + size_t(s_cur.e) * a.l2s_stride), nb0, I_pad,
              0, I_pad, a.inter, inter_row_b, reinterpret_cast<const uint8_t*>(a.inter_s),
              isw_bytes, row_idx, lane);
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
          constexpr int kVec = kRows2 / 4;
          for (int u = threadIdx.x; u < ntok * kVec; u += blockDim.x) {
            const int tk = u / kVec, q = u % kVec;
            const float wk = s_wk[tk];
            const float* sv = &s_tile[tk][q * 4];
            red_add_v4(a.acc + size_t(s_meta[tk]) * H + rbk * kRows2 + q * 4, wk * sv[0],
                       wk * sv[1], wk * sv[2], wk * sv[3]);
          }
          __threadfence();
          __syncthreads();
          int routes_tk = 0;
          if (threadIdx.x < ntok) routes_tk = s_done[threadIdx.x];
          __syncthreads();
          if (threadIdx.x < ntok) {
            const int wt_i = s_meta[threadIdx.x];
            int* cnt = a.tokcnt + size_t(wt_i) * nblk2 + rbk;
            if (atom_add_acq_rel_gpu(cnt, 1) == routes_tk - 1) {
              *cnt = 0;
              s_done[atomicAdd(&s_ndone, 1)] = wt_i;
            }
          }
          __syncthreads();
          const int ndone = s_ndone;
          if (ndone) {
            __threadfence();
            if (threadIdx.x == 0) {
              for (int d = 0; d < ndone; ++d)
                if (a.rank_to_lj[s_done[d] / TCAP] != a.loc_r) s_wrote_lsa = 1;
            }
            constexpr int kV8 = kRows2 / 8;
            for (int u = threadIdx.x; u < ndone * kV8; u += blockDim.x) {
              const int d = u / kV8, v = u % kV8;
              const int wt_i = s_done[d];
              float4* p =
                  reinterpret_cast<float4*>(a.acc + size_t(wt_i) * H + rbk * kRows2 + v * 8);
              const float4 x0 = __ldcg(p), x1 = __ldcg(p + 1);
              __stcg(p, make_float4(0.f, 0.f, 0.f, 0.f));
              __stcg(p + 1, make_float4(0.f, 0.f, 0.f, 0.f));
              uint32_t pk[4];
              const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0.x, x0.y);
              const __nv_bfloat162 b1 = __floats2bfloat162_rn(x0.z, x0.w);
              const __nv_bfloat162 b2 = __floats2bfloat162_rn(x1.x, x1.y);
              const __nv_bfloat162 b3 = __floats2bfloat162_rn(x1.z, x1.w);
              pk[0] = *reinterpret_cast<const uint32_t*>(&b0);
              pk[1] = *reinterpret_cast<const uint32_t*>(&b1);
              pk[2] = *reinterpret_cast<const uint32_t*>(&b2);
              pk[3] = *reinterpret_cast<const uint32_t*>(&b3);
              const int w = wt_i / TCAP, t = wt_i % TCAP;
              const int dst_lj = a.rank_to_lj[w];
              const size_t base_off = a.rank_is_local[w] ? a.off.rs_local : a.off.rs_proxy;
              __nv_bfloat16* const dp =
                  reinterpret_cast<__nv_bfloat16*>(a.lsa_ptr[dst_lj] + base_off) +
                  s_kc.rs_half_sock + (size_t(a.loc_r) * TCAP + t) * H + rbk * kRows2;
              reinterpret_cast<uint4*>(dp)[v] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            }
            stamp_set(11);
          }
          __syncthreads();
        }
        __syncthreads();
      }
    }
    stamp_set(3);  // work_e
  }

  // ===========================================================================
  // PHASE 4: HIERARCHICAL SOCKET-FOLD (4G LSA) + 1-HOP CX8 GDAKI GIN RS (NO SERIAL FLUSH!)
  // ===========================================================================
  {
    const int epoch = s_epoch;
    const int ep_b = epoch & 1;
    uint8_t* const local_sym = a.lsa_ptr[a.loc_r];
    const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
    __syncthreads();
    if (s_wrote_lsa) {
      __threadfence_system();
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      if (atom_add_acq_rel_gpu(ctr + kCtrCtasDone, 1) == s_kc.grid_x - 1) {
        for (int lj = 0; lj < kSockSize; ++lj) {
          int* const fp = reinterpret_cast<int*>(a.lsa_ptr[lj] + a.off.rs_lsa_flag) + a.loc_r;
          st_rel_sys_i32(fp, epoch);
        }
        stamp_set(15);  // rs_lsa_rel
      }
    }
    if (threadIdx.x == 0) {
      s_ok = 1;
      const int* const fp = reinterpret_cast<const int*>(local_sym + a.off.rs_lsa_flag);
      for (int lj = 0; lj < kSockSize; ++lj)
        if (!wait_ge(fp + lj, epoch, true)) s_ok = 0;
      if (!s_ok) {
        atomicExch(ctr + kCtrErr, kErrRsLsaWait);
        atomicAdd(ctr + kCtrErrCount, 1);
      }
    }
    __syncthreads();
    stamp_set(4);  // rs_lsa_wait

    if (s_ok) {
      const int T_p = __ldcg(ctr + kCtrPartnerT);
      const int h8 = H >> 3;
      const int h32 = H >> 5;
      const bool rs_send_p2p = ((a.p2p_partner != nullptr) && T_p <= kMaxSmallP2P);
      const bool rs_recv_p2p = ((a.p2p_partner != nullptr) && a.T <= kMaxSmallP2P);
      const bool rs_gin_bf16 = (a.return_codec == kLosslessBf16);
      const size_t gin_row_bytes =
          rs_gin_bf16 ? (size_t(H) * sizeof(__nv_bfloat16)) : a.off.rs_int8_row;

      // Step 4a: 4-way intra-socket fold for a.partner's T_p tokens (strict lossless BF16 or INT8)
      if (T_p > 0) {
        const __nv_bfloat16* const rsp =
            reinterpret_cast<const __nv_bfloat16*>(local_sym + a.off.rs_proxy) + s_kc.rs_half_sock;
        if (rs_send_p2p || rs_gin_bf16) {
          __nv_bfloat16* const dst_bf16 =
              rs_send_p2p
                  ? (reinterpret_cast<__nv_bfloat16*>(a.p2p_partner + a.p2p_off.small_rs_p2p) +
                     size_t(ep_b) * kMaxSmallP2P * H)
                  : reinterpret_cast<__nv_bfloat16*>(local_sym + a.off.rs_gin_tx +
                                                     s_kc.rs_half_gin);
          const size_t nvec_p = size_t(T_p) * h8;
          for (size_t v = size_t(blockIdx.x) * blockDim.x + threadIdx.x; v < nvec_p;
               v += size_t(s_kc.grid_x) * blockDim.x) {
            float s[8] = {};
#pragma unroll
            for (int lj = 0; lj < kSockSize; ++lj) {
              const uint4 u =
                  __ldcv(reinterpret_cast<const uint4*>(rsp + size_t(lj) * TCAP * H) + v);
              const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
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
            reinterpret_cast<uint4*>(dst_bf16)[v] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
          }
        } else {
          // kLosslessInt8: 32-elem INT8 + BF16 scale (46.9% cross-socket BW savings, cos >=
          // 0.99996)
          uint8_t* const tx_base = local_sym + a.off.rs_gin_tx + s_kc.rs_half_gin;
          const size_t ng_p = size_t(T_p) * h32;
          for (size_t g_idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; g_idx < ng_p;
               g_idx += size_t(s_kc.grid_x) * blockDim.x) {
            const int t = int(g_idx / h32), gi = int(g_idx % h32);
            float v32[32] = {};
#pragma unroll
            for (int lj = 0; lj < kSockSize; ++lj) {
              const uint4* const src4 =
                  reinterpret_cast<const uint4*>(rsp + (size_t(lj) * TCAP + t) * H + gi * 32);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const uint4 u = __ldcv(src4 + q);
                const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  const float2 f = __bfloat1622float2(b2[r]);
                  v32[q * 8 + r * 2] += f.x;
                  v32[q * 8 + r * 2 + 1] += f.y;
                }
              }
            }
            uint32_t q8[8];
            const __nv_bfloat16 sc_bf16 = quant32_int8_bf16scale(v32, q8);
            uint8_t* const row = tx_base + size_t(t) * a.off.rs_int8_row;
            uint4* const d4 = reinterpret_cast<uint4*>(row + gi * 32);
            d4[0] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
            d4[1] = make_uint4(q8[4], q8[5], q8[6], q8[7]);
            reinterpret_cast<__nv_bfloat16*>(row + H)[gi] = sc_bf16;
          }
        }
        __threadfence_system();
        __syncthreads();
      }
      if (threadIdx.x == 0) atom_add_acq_rel_gpu(ctr + kCtrFoldDone, 1);

      // Step 4b: Cross-socket RS handoff (P2P when enabled & T<=2, else CX8 GIN)
      if (is_gin_cta_fn()) {
        if (threadIdx.x == 0) {
          if (!wait_ge(ctr + kCtrFoldDone, s_kc.grid_x, false)) {
            s_ok = 0;
          } else {
            ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_rs{*a.dev_comm, 0,
                                                                 NCCL_GIN_RESOURCE_SHARING_THREAD};
            // Send to a.partner
            if (rs_send_p2p) {
              int* const fp =
                  reinterpret_cast<int*>(a.p2p_partner + a.p2p_off.small_rs_flag) + ep_b;
              st_rel_sys_i32(fp, epoch);
            } else {
              if (T_p > 0) {
                const size_t src_off = a.off.rs_gin_tx + s_kc.rs_half_gin;
                const size_t dst_off = a.off.rs_gin_rx + s_kc.rs_half_gin;
                gin_rs.put(wt, a.partner, a.win, dst_off, a.win, src_off,
                           size_t(T_p) * gin_row_bytes, ncclGin_StrongSignalAdd{kSigRs, 1ull},
                           ncclGin_None{}, ncclCoopThread(), ncclGin_None{},
                           cuda::thread_scope_thread, cuda::thread_scope_device);
              } else {
                gin_rs.signal(wt, a.partner, ncclGin_StrongSignalAdd{kSigRs, 1ull},
                              ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_thread,
                              cuda::thread_scope_device);
              }
              ctr[kCtrGinPutCnt] = ctr[kCtrGinPutCnt] + 1;
            }
            // Receive from a.partner
            if (rs_recv_p2p) {
              const int* const fp =
                  reinterpret_cast<const int*>(a.p2p_local + a.p2p_off.small_rs_flag) + ep_b;
              if (!wait_ge(fp, epoch, true)) s_ok = 0;
            } else {
              unsigned long long* const seq_p =
                  reinterpret_cast<unsigned long long*>(ctr + kCtrGinRsSeq);
              const uint64_t target_sig = (*seq_p) + 1ull;
              *seq_p = target_sig;
              const uint64_t t0 = gtime();
              while (gin_rs.readSignal(kSigRs, 64, cuda::memory_order_acquire) < target_sig) {
                if (gtime() - t0 > kSpinNs) {
                  s_ok = 0;
                  break;
                }
              }
            }
            if (s_ok) {
              st_rel_gpu_i32(ctr + kCtrGinRsRdy, epoch);
            } else {
              atomicExch(ctr + kCtrErr, kErrRsGinWait);
              atomicAdd(ctr + kCtrErrCount, 1);
              st_rel_gpu_i32(ctr + kCtrGinRsRdy, -epoch);
            }
          }
        }
        __syncthreads();
      } else {
        if (threadIdx.x == 0) {
          const uint64_t t0 = gtime();
          while (true) {
            const int v = ld_acq_gpu_i32(ctr + kCtrGinRsRdy);
            if (v == epoch) break;
            if (v == -epoch || gtime() - t0 > kSpinNs) {
              s_ok = 0;
              break;
            }
          }
        }
        __syncthreads();
      }

      // Step 4c: Final combine (4 intra-socket BF16 partials + a.partner folded partial -> a.out)
      if (s_ok && a.T > 0) {
        const __nv_bfloat16* const rsl =
            reinterpret_cast<const __nv_bfloat16*>(local_sym + a.off.rs_local) + s_kc.rs_half_sock;
        const size_t nvec = size_t(a.T) * h8;
        if (rs_recv_p2p || rs_gin_bf16) {
          const __nv_bfloat16* const rx =
              rs_recv_p2p
                  ? (reinterpret_cast<const __nv_bfloat16*>(a.p2p_local + a.p2p_off.small_rs_p2p) +
                     size_t(ep_b) * kMaxSmallP2P * H)
                  : reinterpret_cast<const __nv_bfloat16*>(local_sym + a.off.rs_gin_rx +
                                                           s_kc.rs_half_gin);
          for (size_t v = size_t(blockIdx.x) * blockDim.x + threadIdx.x; v < nvec;
               v += size_t(s_kc.grid_x) * blockDim.x) {
            float s[8] = {};
#pragma unroll
            for (int lj = 0; lj < kSockSize; ++lj) {
              const uint4 u =
                  __ldcv(reinterpret_cast<const uint4*>(rsl + size_t(lj) * TCAP * H) + v);
              const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const float2 f = __bfloat1622float2(b2[r]);
                s[2 * r] += f.x;
                s[2 * r + 1] += f.y;
              }
            }
            {
              const uint4 u = __ldcv(reinterpret_cast<const uint4*>(rx) + v);
              const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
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
        } else {
          const uint8_t* const rx_base = local_sym + a.off.rs_gin_rx + s_kc.rs_half_gin;
          for (size_t v = size_t(blockIdx.x) * blockDim.x + threadIdx.x; v < nvec;
               v += size_t(s_kc.grid_x) * blockDim.x) {
            float s[8] = {};
#pragma unroll
            for (int lj = 0; lj < kSockSize; ++lj) {
              const uint4 u =
                  __ldcv(reinterpret_cast<const uint4*>(rsl + size_t(lj) * TCAP * H) + v);
              const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const float2 f = __bfloat1622float2(b2[r]);
                s[2 * r] += f.x;
                s[2 * r + 1] += f.y;
              }
            }
            const int t = int(v / h8), vh = int(v % h8);
            const uint8_t* const rx_row = rx_base + size_t(t) * a.off.rs_int8_row;
            const uint2 q8 = __ldcv(reinterpret_cast<const uint2*>(rx_row + vh * 8));
            const __nv_bfloat16 sc_bf16 =
                __ldcv(reinterpret_cast<const __nv_bfloat16*>(rx_row + H) + (vh >> 2));
            const float scale = __bfloat162float(sc_bf16);
            const int8_t* const i8p = reinterpret_cast<const int8_t*>(&q8);
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += float(i8p[i]) * scale;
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

  }  // end Phase 4 scope

exit_kernel:
  // Periodic SQ reclaim on ctx 0 (tokens/RS) and ctx 1 (pure-GIN routes) every 16 puts
  if (is_gin_cta_fn() && s_ok && threadIdx.x == 0) {
    const int pc = ctr[kCtrGinPutCnt];
    if (pc >= 16) {
      const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
      ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_0{*a.dev_comm, 0,
                                                          NCCL_GIN_RESOURCE_SHARING_THREAD};
      ncclGinRequest_t req_0;
      gin_0.flushAsync(wt, uint32_t(a.partner), &req_0, ncclCoopThread());
      gin_0.wait(req_0, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
      ctr[kCtrGinPutCnt] = 0;
    }
  }
  if (is_ctrl_fn() && !(a.p2p_partner != nullptr) && s_ok && threadIdx.x == 0) {
    const int rpc = ctr[kCtrGinRoutePutCnt];
    if (rpc >= 16) {
      const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
      ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_1{*a.dev_comm, 1,
                                                          NCCL_GIN_RESOURCE_SHARING_THREAD};
      ncclGinRequest_t req_1;
      gin_1.flushAsync(wt, uint32_t(a.partner), &req_1, ncclCoopThread());
      gin_1.wait(req_1, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
      ctr[kCtrGinRoutePutCnt] = 0;
    }
  }
  __syncthreads();
  stamp_set(5);  // end
  if (a.stamps && threadIdx.x < 16) a.stamps[blockIdx.x * 16 + threadIdx.x] = s_st[threadIdx.x];
  if (threadIdx.x == 0) {
    __threadfence();
    s_last = (atom_add_acq_rel_gpu(ctr + kCtrExit, 1) == s_kc.grid_x - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_last) {
    const int n_s = __ldcg(&a.gmap->n_act);
    for (int i = threadIdx.x; i < n_s; i += blockDim.x) ctr[kCtrL1Sock + i] = 0;
    const int n_r = __ldcg(&(a.gmap + 1)->n_act);
    for (int i = threadIdx.x; i < n_r; i += blockDim.x) ctr[kCtrL1Rem + i] = 0;
    if (threadIdx.x == 0) {
      ctr[kCtrEpoch] = s_epoch;
      *reinterpret_cast<unsigned long long*>(ctr + kCtrCalls) = s_ep48;
      ctr[kCtrQueueSock] = 0;
      ctr[kCtrQueueRem] = 0;
      ctr[kCtrCtasDone] = 0;
      ctr[kCtrLocTokDone] = 0;
      ctr[kCtrFoldDone] = 0;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) ctr[kCtrExit] = 0;
  }
}

// =============================================================================
// Direct 1-Hop LSA + GDAKI GIN 8-GPU TP Kernel (mode == 1)
// Supports heterogeneous lsa_domain_size in {1, 2, 3, 4, 5, 6, 7, 8}
// (e.g. CX8aaS 2+2+2+2 with lsa_domain_size==2, pure-GIN 1+1+...+1 with lsa_domain_size==1).
// =============================================================================
template <int kAct, int kTileN, int kNb2>
__global__ void __launch_bounds__(kThreads, TPMOE_V4_8G_MIN_BLOCKS) tp_moe_gin_8g_kernel(Args a) {
  constexpr int NH = kTileN / kTile;
  constexpr int kRows2 = kWarps * kNb2 * 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int H = a.H, I_real = a.I_real, I_pad = a.I_pad, E = a.E, W = a.W, TOPK = a.TOPK,
            TCAP = a.TCAP;

  __shared__ int s_item, s_ok, s_epoch, s_ndone, s_last;
  __shared__ unsigned long long s_ep48;
  __shared__ unsigned long long s_st[16];
  __shared__ int s_done[kTileN], s_meta[kTileN];
  __shared__ float s_wk[kTileN];
  __shared__ __align__(16) float s_tile[kTileN][kRows2 < 256 ? 256 : kRows2];

  __shared__ int s_act_e[kMaxE];
  __shared__ int s_act_ne[kMaxE];
  __shared__ int s_act_tp[kMaxE + 1];
  __shared__ int s_act_tokp[kMaxE];

  auto stamp_set = [&](int idx) {
    if (a.stamps && threadIdx.x == 0) s_st[idx] = gtime();
  };

  struct KernelCfg {
    int rows1, nblk1, nblk2, grid_x, r_slot, r_half;
    size_t RX, rs_dir_half_b;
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
    const int r1 = kRowsPerItem / a.split1;
    const int r_slot = 1 + TCAP;
    s_kc = {
        r1,     2 * I_real / r1,       H / kRows2,   int(gridDim.x),
        r_slot, (ep & 1) * W * r_slot, a.off.rx_max, size_t(ep & 1) * W * TCAP * a.off.rs_q_row};
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) a.ctr[kCtrErr] = 0;
  __syncthreads();

  int* const ctr = a.ctr;
  auto is_ctrl_fn = []() { return blockIdx.x == 0; };
  auto is_gin_cta_fn = []() { return blockIdx.x + 1 == gridDim.x; };

  // ===========================================================================
  // PHASE 1 & 2: DIRECT 1-HOP LSA + GDAKI GIN ROUTE & TOKEN EXCHANGE
  // ===========================================================================
  {
    Map* const gmap = a.gmap;
    const int epoch = s_epoch;
    const unsigned long long ep48 = s_ep48;
    const uint32_t ep32 = (epoch == 0) ? 1u : static_cast<uint32_t>(epoch);
    const int ep_b = epoch & 1;
    const int r_slot = s_kc.r_slot;
    const int r_half = s_kc.r_half;
    const int hdr_half = ep_b * W;
    const size_t rs_dir_half_b = s_kc.rs_dir_half_b;
    uint8_t* const local_sym = a.peer_lsa_ptr[a.rank];
    const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
    if (is_ctrl_fn()) {
      RouteRec* const loc_rec =
          reinterpret_cast<RouteRec*>(local_sym + a.off.route_in) + r_half + a.rank * r_slot;
      if (threadIdx.x == 0) {
        loc_rec[0].n_valid = a.T;
        loc_rec[0].pad[0] = loc_rec[0].pad[1] = loc_rec[0].pad[2] = 0;
      }
      for (int t = threadIdx.x; t < a.T; t += blockDim.x) {
        int64_t raw[kMaxTopk];
        float rw[kMaxTopk];
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          if (k < TOPK) {
            raw[k] = a.topk_ids[size_t(t) * TOPK + k];
            rw[k] = a.topk_w[size_t(t) * TOPK + k];
          } else {
            raw[k] = -1;
            rw[k] = 0.f;
          }
        }
        int nv = 0;
        RouteRec rec{};
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          bool ok = (k < TOPK) && (raw[k] >= 0) && (raw[k] < int64_t(E));
#pragma unroll
          for (int j = 0; j < k; ++j) ok &= (raw[j] != raw[k]);
          rec.ids[k] = ok ? int16_t(raw[k]) : int16_t(-1);
          rec.w[k] = ok ? rw[k] : 0.f;
          nv += ok ? 1 : 0;
        }
        rec.n_valid = nv;
        const uint4* const s4 = reinterpret_cast<const uint4*>(&rec);
        uint4* const d4 = reinterpret_cast<uint4*>(loc_rec + 1 + t);
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
      }
      __threadfence_system();
      __syncthreads();

      if (a.n_lsa_peers > 0) {
        const int nq = (1 + a.T) * 4;
        const uint4* const src4 = reinterpret_cast<const uint4*>(loc_rec);
        for (int u = threadIdx.x; u < a.n_lsa_peers * nq; u += blockDim.x) {
          const int pi = u / nq, q = u % nq;
          const int dst = a.lsa_peers[pi];
          uint4* const d4 = reinterpret_cast<uint4*>(
              reinterpret_cast<RouteRec*>(a.peer_lsa_ptr[dst] + a.off.route_in) + r_half +
              a.rank * r_slot);
          d4[q] = src4[q];
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x < a.n_lsa_peers) {
          const int dst = a.lsa_peers[threadIdx.x];
          const unsigned long long hdr_v = (static_cast<unsigned long long>(ep32) << 32) |
                                           static_cast<unsigned long long>(uint32_t(a.T));
          unsigned long long* const hp =
              reinterpret_cast<unsigned long long*>(a.peer_lsa_ptr[dst] + a.off.route_hdr) +
              hdr_half + a.rank;
          st_rel_sys_u64(hp, hdr_v);
        }
      }
      if (a.n_gin_peers > 0 && threadIdx.x == 0) {
        ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r{*a.dev_comm, 1,
                                                            NCCL_GIN_RESOURCE_SHARING_THREAD};
        const size_t roff = a.off.route_in + size_t(r_half + a.rank * r_slot) * sizeof(RouteRec);
        const size_t rbytes = size_t(1 + a.T) * sizeof(RouteRec);
        for (int gi = 0; gi < a.n_gin_peers; ++gi) {
          const int dst = a.gin_peers[gi];
          gin_r.put(wt, dst, a.win, roff, a.win, roff, rbytes,
                    ncclGin_StrongSignalAdd{kSigRoute, 1ull}, ncclGin_None{}, ncclCoopThread(),
                    ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
        }
        ctr[kCtrGinRoutePutCnt] = ctr[kCtrGinRoutePutCnt] + 1;
      }
      stamp_set(8);

      __shared__ int s_tw[kMaxWorld], s_tpre[kMaxWorld + 1];
      if (threadIdx.x < W) {
        const int w = int(threadIdx.x);
        if (w == a.rank) {
          s_tw[w] = a.T;
        } else if (a.peer_is_lsa[w]) {
          unsigned long long hdr = 0;
          const unsigned long long* const hp =
              reinterpret_cast<const unsigned long long*>(local_sym + a.off.route_hdr) + hdr_half +
              w;
          if (!wait_hdr_u64(hp, ep32, hdr)) {
            atomicExch(&s_ok, 0);
            s_tw[w] = 0;
          } else {
            s_tw[w] = int(hdr & 0xffffffffu);
          }
        }
      }
      if (a.n_gin_peers > 0 && threadIdx.x == 0) {
        ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_r{*a.dev_comm, 1,
                                                            NCCL_GIN_RESOURCE_SHARING_THREAD};
        unsigned long long* const seq_p =
            reinterpret_cast<unsigned long long*>(ctr + kCtrGinRouteSeq);
        const uint64_t target_sig = (*seq_p) + uint64_t(a.n_gin_peers);
        *seq_p = target_sig;
        const uint64_t t0 = gtime();
        while (gin_r.readSignal(kSigRoute, 64, cuda::memory_order_acquire) < target_sig) {
          if (gtime() - t0 > kSpinNs) {
            atomicExch(&s_ok, 0);
            break;
          }
        }
        if (s_ok) {
          const RouteRec* const rb_all =
              reinterpret_cast<const RouteRec*>(local_sym + a.off.route_in) + r_half;
          for (int gi = 0; gi < a.n_gin_peers; ++gi) {
            const int w = a.gin_peers[gi];
            s_tw[w] = __ldcv(&rb_all[w * r_slot].n_valid);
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
          st_rel_gpu_i32(ctr + kCtrMapReady, epoch);
        }
        goto exit_kernel;
      }
      stamp_set(9);

      if (threadIdx.x == 0) {
        int sum = 0;
        s_tpre[0] = 0;
        gmap->tw_prefix[0] = 0;
        for (int w = 0; w < W; ++w) {
          const int tw = s_tw[w];
          gmap->tw[w] = tw;
          sum += tw;
          s_tpre[w + 1] = sum;
          gmap->tw_prefix[w + 1] = sum;
        }
        ctr[kCtrMapErr] = 0;
      }
      __syncthreads();

      {
        int* const s_hist = reinterpret_cast<int*>(&s_tile[0][0]);
        for (int e = threadIdx.x; e < E; e += blockDim.x) s_hist[e] = 0;
        __syncthreads();
        const int T_all = s_tpre[W];
        const RouteRec* const rb_all =
            reinterpret_cast<const RouteRec*>(local_sym + a.off.route_in) + r_half;
        for (int u = threadIdx.x; u < T_all * TOPK; u += blockDim.x) {
          const int gtok = u / TOPK, k = u % TOPK;
          int w = 0;
          while (gtok >= s_tpre[w + 1]) ++w;
          const int t = gtok - s_tpre[w];
          const int e = int(rb_all[w * r_slot + 1 + t].ids[k]);
          if (e >= 0) atomicAdd(&s_hist[e], 1);
        }
        __syncthreads();
        if (warp == 0) {
          int act_sum = 0, tile_sum = 0, tok_sum = 0;
          for (int base = 0; base < E; base += 32) {
            const int e = base + lane;
            const int n = (e < E) ? s_hist[e] : 0;
            const int is_act = (n > 0) ? 1 : 0;
            const int nt = (n + kTileN - 1) / kTileN;
            int a_incl = is_act, t_incl = nt, r_incl = n;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int av = __shfl_up_sync(0xffffffffu, a_incl, o);
              const int tv = __shfl_up_sync(0xffffffffu, t_incl, o);
              const int rv = __shfl_up_sync(0xffffffffu, r_incl, o);
              if (lane >= o) {
                a_incl += av;
                t_incl += tv;
                r_incl += rv;
              }
            }
            if (e < E) {
              if (is_act) {
                const int ai = act_sum + a_incl - 1;
                gmap->e_to_act[e] = ai;
                gmap->act_e[ai] = e;
                gmap->act_ne[ai] = n;
                gmap->act_tiles_prefix[ai + 1] = tile_sum + t_incl;
                gmap->act_tok_prefix[ai] = tok_sum + r_incl - n;
                gmap->slot_cnt[ai] = 0;
              } else {
                gmap->e_to_act[e] = -1;
              }
            }
            act_sum += __shfl_sync(0xffffffffu, a_incl, 31);
            tile_sum += __shfl_sync(0xffffffffu, t_incl, 31);
            tok_sum += __shfl_sync(0xffffffffu, r_incl, 31);
          }
          if (lane == 0) {
            gmap->n_act = act_sum;
            gmap->ntiles = tile_sum;
            gmap->T_all = T_all;
            gmap->act_tiles_prefix[0] = 0;
            gmap->act_tok_prefix[act_sum] = tok_sum;
          }
        }
        __syncthreads();
        const int n_act_m = gmap->n_act;
        for (int i = threadIdx.x; i < n_act_m; i += blockDim.x) s_hist[i] = 0;
        __syncthreads();
        for (int u = threadIdx.x; u < T_all * TOPK; u += blockDim.x) {
          const int gtok = u / TOPK, k = u % TOPK;
          int w = 0;
          while (gtok >= s_tpre[w + 1]) ++w;
          const int t = gtok - s_tpre[w];
          const int e = int(rb_all[w * r_slot + 1 + t].ids[k]);
          if (e >= 0) {
            const int ai = gmap->e_to_act[e];
            const int slot = atomicAdd(&s_hist[ai], 1);
            a.exp_tok[gmap->act_tok_prefix[ai] + slot] = (w << 16) | (t << 3) | k;
          }
        }
        const int h8 = H >> 3;
        const bool rs_bf16 = (a.return_codec == kLosslessBf16);
        for (int gtok = warp; gtok < T_all; gtok += kWarps) {
          int w = 0;
          while (gtok >= s_tpre[w + 1]) ++w;
          const int t = gtok - s_tpre[w];
          if (rb_all[w * r_slot + 1 + t].n_valid != 0) continue;
          uint4* dst;
          if (a.peer_is_lsa[w]) {
            dst = reinterpret_cast<uint4*>(a.peer_lsa_ptr[w] + a.off.rs_direct_rx + rs_dir_half_b +
                                           (size_t(a.rank) * TCAP + t) * a.off.rs_q_row);
          } else if (rs_bf16) {
            dst = reinterpret_cast<uint4*>(local_sym + a.off.rs_direct_tx + rs_dir_half_b +
                                           (size_t(w) * TCAP + t) * a.off.rs_q_row);
          } else {
            dst = reinterpret_cast<uint4*>(a.rs_stage + (size_t(w) * TCAP + t) * H);
          }
          for (int v = lane; v < h8; v += 32) dst[v] = make_uint4(0, 0, 0, 0);
        }
        __threadfence();
        __syncthreads();
      }
      if (threadIdx.x == 0) st_rel_gpu_i32(ctr + kCtrMapReady, epoch);
      stamp_set(10);
    } else if (is_gin_cta_fn()) {
      if (a.n_gin_peers > 0) {
        if (threadIdx.x == 0) {
          if (a.T > 0) {
            if (!wait_ge(ctr + kCtrGinTokGo, epoch, false)) s_ok = 0;
          }
        }
        __syncthreads();
        if (!s_ok) {
          if (threadIdx.x == 0) {
            atomicExch(ctr + kCtrErr, kErrTokWait);
            atomicAdd(ctr + kCtrErrCount, 1);
          }
          goto exit_kernel;
        }
        if (threadIdx.x == 0) {
          __threadfence_system();
          ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_t{*a.dev_comm, 0,
                                                              NCCL_GIN_RESOURCE_SHARING_THREAD};
          const size_t poff = a.off.pool_in + size_t(a.rank) * TCAP * s_kc.RX;
          for (int gi = 0; gi < a.n_gin_peers; ++gi) {
            const int dst = a.gin_peers[gi];
            if (a.T > 0) {
              gin_t.put(wt, dst, a.win, poff, a.win, poff, size_t(a.T) * s_kc.RX,
                        ncclGin_StrongSignalAdd{kSigTok, 1ull}, ncclGin_None{}, ncclCoopThread(),
                        ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
            } else {
              gin_t.signal(wt, dst, ncclGin_StrongSignalAdd{kSigTok, 1ull}, ncclCoopThread(),
                           ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
            }
          }
          ctr[kCtrGinPutCnt] = ctr[kCtrGinPutCnt] + 1;
          unsigned long long* const seq_p =
              reinterpret_cast<unsigned long long*>(ctr + kCtrGinTokSeq);
          const uint64_t target_sig = (*seq_p) + uint64_t(a.n_gin_peers);
          *seq_p = target_sig;
          const uint64_t t0 = gtime();
          while (gin_t.readSignal(kSigTok, 64, cuda::memory_order_acquire) < target_sig) {
            if (gtime() - t0 > kSpinNs) {
              s_ok = 0;
              break;
            }
          }
          if (s_ok) {
            if (!wait_ge(ctr + kCtrMapReady, epoch, false) || __ldcg(ctr + kCtrMapErr) != 0)
              s_ok = 0;
          }
        }
        __syncthreads();
        if (!s_ok) {
          if (threadIdx.x == 0) {
            atomicExch(ctr + kCtrErr, kErrTokWait);
            atomicAdd(ctr + kCtrErrCount, 1);
          }
          goto exit_kernel;
        }
        for (int gi = 0; gi < a.n_gin_peers; ++gi) {
          const int w = a.gin_peers[gi];
          const int tw = __ldcg(&gmap->tw[w]);
          for (int t = threadIdx.x; t < tw; t += blockDim.x) {
            unsigned long long* const tf =
                reinterpret_cast<unsigned long long*>(local_sym + a.off.tok_flag) +
                size_t(w) * TCAP + t;
            st_rel_sys_u64(tf, ep48);
          }
        }
        __syncthreads();
      }
      stamp_set(1);
    } else {
      const int worker_id = int(blockIdx.x) - 1;
      const int max_push = (s_kc.grid_x > 2) ? (s_kc.grid_x - 2) : 1;
      int n_push_ctas = (a.T < 64) ? a.T : 64;
      if (n_push_ctas > max_push) n_push_ctas = max_push;

      if (worker_id < n_push_ctas) {
        uint8_t* const s_q = reinterpret_cast<uint8_t*>(&s_tile[0][0]);
        constexpr int kXDiv = (kAct == kMXFP4) ? 2 : 1;
        const int x_bytes = H / kXDiv;
        uint8_t* const s_sc = s_q + x_bytes;
        const int n_q16 = x_bytes / 16;
        const int n_sc8 = (H / 32) / 8;
        const int per = n_q16 + n_sc8;
        const int n_loc_targets = 1 + a.n_lsa_peers;

        for (int t = worker_id; t < a.T; t += n_push_ctas) {
          if (a.x_bf16 != nullptr) {
            const int ng = H >> 5;
#pragma unroll 1
            for (int g_i = threadIdx.x; g_i < ng; g_i += blockDim.x) {
              const uint4* const src_b =
                  reinterpret_cast<const uint4*>(a.x_bf16 + size_t(t) * H + g_i * 32);
              float v[32];
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const uint4 u = src_b[q];
                const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  const float2 f = __bfloat1622float2(b2[r]);
                  v[q * 8 + r * 2] = f.x;
                  v[q * 8 + r * 2 + 1] = f.y;
                }
              }
              if constexpr (kAct == kMXFP4) {
                uint32_t q4[4];
                s_sc[g_i] = quant32_mxfp4(v, q4);
                reinterpret_cast<uint4*>(s_q)[g_i] = make_uint4(q4[0], q4[1], q4[2], q4[3]);
              } else {
                uint32_t q8[8];
                s_sc[g_i] = quant32_mxfp8(v, q8);
                uint4* const d4 = reinterpret_cast<uint4*>(s_q + g_i * 32);
                d4[0] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
                d4[1] = make_uint4(q8[4], q8[5], q8[6], q8[7]);
              }
            }
          } else {
            for (int q = threadIdx.x; q < n_q16; q += blockDim.x)
              reinterpret_cast<uint4*>(s_q)[q] =
                  reinterpret_cast<const uint4*>(a.x + size_t(t) * x_bytes)[q];
            for (int q = threadIdx.x; q < n_sc8; q += blockDim.x)
              reinterpret_cast<uint2*>(s_sc)[q] =
                  reinterpret_cast<const uint2*>(a.x_sf + size_t(t) * (H >> 5))[q];
          }
          __syncthreads();

          for (int u = threadIdx.x; u < n_loc_targets * per; u += blockDim.x) {
            const int ti = u / per, q = u % per;
            const int dst = (ti == 0) ? a.rank : a.lsa_peers[ti - 1];
            uint8_t* const d =
                a.peer_lsa_ptr[dst] + a.off.pool_in + (size_t(a.rank) * TCAP + t) * s_kc.RX;
            if (q < n_q16)
              reinterpret_cast<uint4*>(d)[q] = reinterpret_cast<const uint4*>(s_q)[q];
            else
              reinterpret_cast<uint2*>(d + x_bytes)[q - n_q16] =
                  reinterpret_cast<const uint2*>(s_sc)[q - n_q16];
          }
          __threadfence_system();
          __syncthreads();
          if (threadIdx.x < n_loc_targets) {
            const int dst = (threadIdx.x == 0) ? a.rank : a.lsa_peers[threadIdx.x - 1];
            unsigned long long* const tf =
                reinterpret_cast<unsigned long long*>(a.peer_lsa_ptr[dst] + a.off.tok_flag) +
                size_t(a.rank) * TCAP + t;
            st_rel_sys_u64(tf, ep48);
          }
          __syncthreads();
        }
        if (threadIdx.x == 0) {
          if (atom_add_acq_rel_gpu(ctr + kCtrLocTokDone, 1) == n_push_ctas - 1) {
            st_rel_gpu_i32(ctr + kCtrGinTokGo, epoch);
          }
        }
      }
    }
  }  // end Phase 1 & 2 scope

  // ===========================================================================
  // PHASE 3: UNIFIED 8-RANK COMPUTE (ZERO-SPILL W4A4 / W4A8 GEMM ENGINE)
  // ===========================================================================
  {
    struct P3Cfg {
      int n_act, ntiles, n1, n2, total_items;
    };
    struct ItemDesc {
      int l1, act_i, e, tile, tile_g, rbk, ne, ntok, sp1, rows1, wpb, Kp;
    };
    __shared__ P3Cfg s_p3;
    __shared__ ItemDesc s_cur;

    if (!is_ctrl_fn()) {
      if (threadIdx.x == 0) {
        s_ok = wait_ge(ctr + kCtrMapReady, s_epoch, false) ? 1 : 0;
        if (!s_ok || __ldcg(ctr + kCtrMapErr) != 0) s_ok = 0;
      }
      __syncthreads();
      if (!s_ok) goto exit_kernel;
    }

    const int g = lane >> 2, c = lane & 3;
    constexpr int kXDiv = (kAct == kMXFP4) ? 2 : 1;

    if (threadIdx.x == 0) {
      const int n_act = __ldcg(&a.gmap->n_act);
      const int ntiles = __ldcg(&a.gmap->ntiles);
      const int n1 = ntiles * s_kc.nblk1;
      const int n2 = ntiles * s_kc.nblk2;
      s_p3 = {n_act, ntiles, n1, n2, n1 + n2};
    }
    __syncthreads();

    if (s_p3.total_items > 0) {
      const int n_act = s_p3.n_act;
      for (int i = threadIdx.x; i < n_act; i += blockDim.x) {
        s_act_e[i] = __ldcg(&a.gmap->act_e[i]);
        s_act_ne[i] = __ldcg(&a.gmap->act_ne[i]);
        s_act_tp[i] = __ldcg(&a.gmap->act_tiles_prefix[i]);
        s_act_tokp[i] = __ldcg(&a.gmap->act_tok_prefix[i]);
      }
      if (threadIdx.x == 0) s_act_tp[n_act] = s_p3.ntiles;
      __syncthreads();

      while (true) {
        if (threadIdx.x == 0) {
          const int item = atomicAdd(ctr + kCtrQueueSock, 1);
          s_item = item;
          if (item < s_p3.total_items) {
            const int l1_i = (item < s_p3.n1) ? 1 : 0;
            int tile_g = 0, rbk = 0;
            if (l1_i) {
              tile_g = item / s_kc.nblk1;
              rbk = item % s_kc.nblk1;
            } else {
              const int li = item - s_p3.n1;
              if (a.rbmajor) {
                rbk = li / s_p3.ntiles;
                tile_g = li % s_p3.ntiles;
              } else {
                tile_g = li / s_kc.nblk2;
                rbk = li % s_kc.nblk2;
              }
            }
            const int ai = act_idx_of_tile_smem(s_act_tp, n_act, tile_g);
            const int tile = tile_g - s_act_tp[ai];
            const int ne = s_act_ne[ai];
            const int ntok = min(kTileN, ne - tile * kTileN);
            s_cur = {l1_i,     ai,         s_act_e[ai],       tile,        tile_g, rbk, ne, ntok,
                     a.split1, s_kc.rows1, kWarps / a.split1, H / a.split1};
          }
        }
        __syncthreads();
        if (s_item >= s_p3.total_items) break;

        if (s_cur.l1) {
          const uint8_t* const local_sym = a.peer_lsa_ptr[a.rank];
          const uint8_t* const pool = local_sym + a.off.pool_in;
          const size_t x_bytes = size_t(H / kXDiv);
          const size_t inter_row_b = size_t(I_pad / kXDiv);
          int4 tm = make_int4(0, 0, 0, 0);
          if (threadIdx.x < s_cur.ntok) {
            const int packed =
                __ldcg(a.exp_tok + s_act_tokp[s_cur.act_i] + s_cur.tile * kTileN + threadIdx.x);
            const int w = packed >> 16;
            const int t = (packed >> 3) & 0x1fff;
            const int rk = packed & 7;
            const unsigned long long* const tflags =
                reinterpret_cast<const unsigned long long*>(local_sym + a.off.tok_flag);
            if (!wait_u64_eq(tflags + size_t(w) * TCAP + t, s_ep48)) {
              atomicExch(ctr + kCtrErr, kErrTokWait);
              atomicAdd(ctr + kCtrErrCount, 1);
              s_ok = 0;
            }
            s_meta[threadIdx.x] = w * TCAP + t;
            if (s_cur.rbk == 0) {
              const RouteRec* const rb_all =
                  reinterpret_cast<const RouteRec*>(local_sym + a.off.route_in) + s_kc.r_half;
              const RouteRec& r = rb_all[w * s_kc.r_slot + 1 + t];
              tm = make_int4(w * TCAP + t, __float_as_int(r.w[rk]), r.n_valid, rk);
            }
          }
          __syncthreads();
          if (a.stamps && threadIdx.x == 0 && !s_st[2]) s_st[2] = gtime();
          if (!s_ok) goto exit_kernel;
          if (s_cur.rbk == 0 && threadIdx.x < s_cur.ntok)
            a.tmeta[size_t(s_cur.tile_g) * kTileN + threadIdx.x] = tm;

          float acc[1][NH][4];
          const int wpb = s_cur.wpb;
          const int blk = warp % wpb, kp = warp / wpb;
          const int Kp = s_cur.Kp;
          const int nb0 = (s_cur.rbk * s_cur.rows1) / 16 + blk;
          int row_idx[NH];
#pragma unroll
          for (int h = 0; h < NH; ++h)
            row_idx[h] = s_meta[(h * 8 + g < s_cur.ntok) ? (h * 8 + g) : 0];
          item_gemm<kAct, NH, 1>(
              acc, a.l1 + size_t(s_cur.e) * a.l1_stride,
              reinterpret_cast<const uint32_t*>(a.l1s + size_t(s_cur.e) * a.l1s_stride), nb0, H,
              kp * Kp, Kp, pool, s_kc.RX, pool + x_bytes, s_kc.RX, row_idx, lane);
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
          const int kItemInter = s_cur.rows1 >> 1;
          const int kGroups = kItemInter >> 5;
          const float lim = a.swiglu_limit;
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
              const size_t r = size_t(s_cur.tile_g) * kTileN + tk;
              const int col0 = s_cur.rbk * kItemInter + gi * 32;
              uint8_t sc;
              if constexpr (kAct == kMXFP4) {
                uint32_t q4[4];
                sc = quant32_mxfp4(v, q4);
                *reinterpret_cast<uint4*>(a.inter + r * inter_row_b + (col0 >> 1)) =
                    make_uint4(q4[0], q4[1], q4[2], q4[3]);
              } else {
                uint32_t q8[8];
                sc = quant32_mxfp8(v, q8);
                uint4* const d4 = reinterpret_cast<uint4*>(a.inter + r * inter_row_b + col0);
                d4[0] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
                d4[1] = make_uint4(q8[4], q8[5], q8[6], q8[7]);
              }
              reinterpret_cast<uint8_t*>(a.inter_s + r * inter_s_words(I_pad))[col0 >> 5] = sc;
              if (I_pad > I_real && s_cur.rbk == s_kc.nblk1 - 1 && gi == kGroups - 1) {
                if constexpr (kAct == kMXFP4) {
                  *reinterpret_cast<uint4*>(a.inter + r * inter_row_b + (I_real >> 1)) =
                      make_uint4(0, 0, 0, 0);
                } else {
                  uint4* const p4 = reinterpret_cast<uint4*>(a.inter + r * inter_row_b + I_real);
                  p4[0] = make_uint4(0, 0, 0, 0);
                  p4[1] = make_uint4(0, 0, 0, 0);
                }
                reinterpret_cast<uint8_t*>(a.inter_s + r * inter_s_words(I_pad))[I_real >> 5] = 127;
              }
            }
          }
          __threadfence();
          __syncthreads();
          if (threadIdx.x == 0) atom_add_acq_rel_gpu(ctr + kCtrL1Sock + s_cur.act_i, 1);
          stamp_set(13);
        } else {
          if (threadIdx.x == 0) {
            const int need = ((s_cur.ne + kTileN - 1) / kTileN) * s_kc.nblk1;
            if (!wait_ge(ctr + kCtrL1Sock + s_cur.act_i, need, false)) {
              atomicExch(ctr + kCtrErr, kErrL1Wait);
              atomicAdd(ctr + kCtrErrCount, 1);
              s_ok = 0;
            }
          }
          __syncthreads();
          if (a.stamps && threadIdx.x == 0 && !s_st[14]) s_st[14] = gtime();
          if (!s_ok) goto exit_kernel;

          const int r0_i = s_cur.tile_g * kTileN;
          if (threadIdx.x < s_cur.ntok) {
            const int4 tm = __ldcg(a.tmeta + r0_i + threadIdx.x);
            s_meta[threadIdx.x] = tm.x;
            s_wk[threadIdx.x] = __int_as_float(tm.y);
            s_done[threadIdx.x] = tm.z;
          }
          float acc[kNb2][NH][4];
          const int nb0 = (s_cur.rbk * kRows2) / 16 + warp * kNb2;
          int row_idx[NH];
#pragma unroll
          for (int h = 0; h < NH; ++h)
            row_idx[h] = r0_i + ((h * 8 + g < s_cur.ntok) ? (h * 8 + g) : 0);
          const size_t inter_row_b = size_t(I_pad / kXDiv);
          const size_t isw_bytes = size_t(inter_s_words(I_pad)) * 4;
          item_gemm<kAct, NH, kNb2>(
              acc, a.l2 + size_t(s_cur.e) * a.l2_stride,
              reinterpret_cast<const uint32_t*>(a.l2s + size_t(s_cur.e) * a.l2s_stride), nb0, I_pad,
              0, I_pad, a.inter, inter_row_b, reinterpret_cast<const uint8_t*>(a.inter_s),
              isw_bytes, row_idx, lane);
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
          constexpr int kVec = kRows2 / 4;
          for (int u = threadIdx.x; u < ntok * kVec; u += blockDim.x) {
            const int tk = u / kVec, q = u % kVec;
            const float wk = s_wk[tk];
            const float* sv = &s_tile[tk][q * 4];
            red_add_v4(a.acc + size_t(s_meta[tk]) * H + rbk * kRows2 + q * 4, wk * sv[0],
                       wk * sv[1], wk * sv[2], wk * sv[3]);
          }
          __threadfence();
          __syncthreads();
          int routes_tk = 0;
          if (threadIdx.x < ntok) routes_tk = s_done[threadIdx.x];
          __syncthreads();
          if (threadIdx.x < ntok) {
            const int wt_i = s_meta[threadIdx.x];
            int* cnt = a.tokcnt + size_t(wt_i) * nblk2 + rbk;
            if (atom_add_acq_rel_gpu(cnt, 1) == routes_tk - 1) {
              *cnt = 0;
              s_done[atomicAdd(&s_ndone, 1)] = wt_i;
            }
          }
          __syncthreads();
          const int ndone = s_ndone;
          if (ndone) {
            __threadfence();
            constexpr int kV8 = kRows2 / 8;
            const bool rs_bf16 = (a.return_codec == kLosslessBf16);
            const size_t rs_dir_half_b = s_kc.rs_dir_half_b;
            uint8_t* const local_sym = a.peer_lsa_ptr[a.rank];
            for (int u = threadIdx.x; u < ndone * kV8; u += blockDim.x) {
              const int d = u / kV8, v = u % kV8;
              const int wt_i = s_done[d];
              float4* p =
                  reinterpret_cast<float4*>(a.acc + size_t(wt_i) * H + rbk * kRows2 + v * 8);
              const float4 x0 = __ldcg(p), x1 = __ldcg(p + 1);
              __stcg(p, make_float4(0.f, 0.f, 0.f, 0.f));
              __stcg(p + 1, make_float4(0.f, 0.f, 0.f, 0.f));
              uint32_t pk[4];
              const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0.x, x0.y);
              const __nv_bfloat162 b1 = __floats2bfloat162_rn(x0.z, x0.w);
              const __nv_bfloat162 b2 = __floats2bfloat162_rn(x1.x, x1.y);
              const __nv_bfloat162 b3 = __floats2bfloat162_rn(x1.z, x1.w);
              pk[0] = *reinterpret_cast<const uint32_t*>(&b0);
              pk[1] = *reinterpret_cast<const uint32_t*>(&b1);
              pk[2] = *reinterpret_cast<const uint32_t*>(&b2);
              pk[3] = *reinterpret_cast<const uint32_t*>(&b3);
              const int w = wt_i / TCAP, t = wt_i % TCAP;
              __nv_bfloat16* dp;
              if (a.peer_is_lsa[w]) {
                dp = reinterpret_cast<__nv_bfloat16*>(
                         a.peer_lsa_ptr[w] + a.off.rs_direct_rx + rs_dir_half_b +
                         (size_t(a.rank) * TCAP + t) * a.off.rs_q_row) +
                     rbk * kRows2;
              } else if (rs_bf16) {
                dp = reinterpret_cast<__nv_bfloat16*>(local_sym + a.off.rs_direct_tx +
                                                      rs_dir_half_b +
                                                      (size_t(w) * TCAP + t) * a.off.rs_q_row) +
                     rbk * kRows2;
              } else {
                dp = a.rs_stage + (size_t(w) * TCAP + t) * H + rbk * kRows2;
              }
              reinterpret_cast<uint4*>(dp)[v] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            }
            stamp_set(11);
          }
          __syncthreads();
        }
        __syncthreads();
      }
    }
    stamp_set(3);
  }

  // ===========================================================================
  // PHASE 4: DIRECT 1-HOP LSA + GDAKI GIN COMBINE (STRICT LOSSLESS BF16 / INT8)
  // ===========================================================================
  {
    const int epoch = s_epoch;
    const size_t rs_dir_half_b = s_kc.rs_dir_half_b;
    uint8_t* const local_sym = a.peer_lsa_ptr[a.rank];
    Map* const gmap = a.gmap;
    const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      if (atom_add_acq_rel_gpu(ctr + kCtrCtasDone, 1) == s_kc.grid_x - 1) {
        for (int pi = 0; pi < a.n_lsa_peers; ++pi) {
          const int dst = a.lsa_peers[pi];
          int* const fp = reinterpret_cast<int*>(a.peer_lsa_ptr[dst] + a.off.rs_lsa_flag) + a.rank;
          st_rel_sys_i32(fp, epoch);
        }
        stamp_set(15);
      }
    }

    if (a.n_gin_peers > 0 && a.return_codec == kLosslessInt8) {
      if (threadIdx.x == 0) {
        if (!wait_ge(ctr + kCtrCtasDone, s_kc.grid_x, false)) s_ok = 0;
      }
      __syncthreads();
      if (s_ok) {
        __shared__ int s_gin_tpre[kMaxWorld + 1];
        if (threadIdx.x == 0) {
          int sum = 0;
          s_gin_tpre[0] = 0;
          for (int gi = 0; gi < a.n_gin_peers; ++gi) {
            sum += __ldcg(&gmap->tw[a.gin_peers[gi]]);
            s_gin_tpre[gi + 1] = sum;
          }
        }
        __syncthreads();
        const int tot_gin_toks = s_gin_tpre[a.n_gin_peers];
        if (tot_gin_toks > 0) {
          const int h32 = H >> 5;
          const size_t ng_all = size_t(tot_gin_toks) * h32;
          for (size_t g_idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; g_idx < ng_all;
               g_idx += size_t(s_kc.grid_x) * blockDim.x) {
            const int gtok = int(g_idx / h32), gi32 = int(g_idx % h32);
            int p_i = 0;
            while (gtok >= s_gin_tpre[p_i + 1]) ++p_i;
            const int dst = a.gin_peers[p_i];
            const int t = gtok - s_gin_tpre[p_i];
            const uint4* const src4 = reinterpret_cast<const uint4*>(
                a.rs_stage + (size_t(dst) * TCAP + t) * H + gi32 * 32);
            float v32[32];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint4 u = __ldcv(src4 + q);
              const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const float2 f = __bfloat1622float2(b2[r]);
                v32[q * 8 + r * 2] = f.x;
                v32[q * 8 + r * 2 + 1] = f.y;
              }
            }
            uint32_t q8[8];
            const __nv_bfloat16 sc_bf16 = quant32_int8_bf16scale(v32, q8);
            uint8_t* const row = local_sym + a.off.rs_direct_tx + rs_dir_half_b +
                                 size_t(dst) * TCAP * a.off.rs_q_row +
                                 size_t(t) * a.off.rs_int8_row;
            uint4* const d4 = reinterpret_cast<uint4*>(row + gi32 * 32);
            d4[0] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
            d4[1] = make_uint4(q8[4], q8[5], q8[6], q8[7]);
            reinterpret_cast<__nv_bfloat16*>(row + H)[gi32] = sc_bf16;
          }
          __threadfence_system();
          __syncthreads();
        }
      }
      if (threadIdx.x == 0) atom_add_acq_rel_gpu(ctr + kCtrFoldDone, 1);
    }

    if (a.n_gin_peers > 0) {
      if (is_gin_cta_fn()) {
        if (threadIdx.x == 0) {
          const int ready_ctr = (a.return_codec == kLosslessInt8) ? kCtrFoldDone : kCtrCtasDone;
          if (!s_ok || !wait_ge(ctr + ready_ctr, s_kc.grid_x, false)) {
            s_ok = 0;
          } else {
            ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_rs{*a.dev_comm, 0,
                                                                 NCCL_GIN_RESOURCE_SHARING_THREAD};
            const size_t gin_row_bytes =
                (a.return_codec == kLosslessBf16) ? a.off.rs_q_row : a.off.rs_int8_row;
            for (int gi = 0; gi < a.n_gin_peers; ++gi) {
              const int dst = a.gin_peers[gi];
              const int tw = __ldcg(&gmap->tw[dst]);
              if (tw > 0) {
                const size_t src_off =
                    a.off.rs_direct_tx + rs_dir_half_b + size_t(dst) * TCAP * a.off.rs_q_row;
                const size_t dst_off =
                    a.off.rs_direct_rx + rs_dir_half_b + size_t(a.rank) * TCAP * a.off.rs_q_row;
                gin_rs.put(wt, dst, a.win, dst_off, a.win, src_off, size_t(tw) * gin_row_bytes,
                           ncclGin_StrongSignalAdd{kSigRs, 1ull}, ncclGin_None{}, ncclCoopThread(),
                           ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
              } else {
                gin_rs.signal(wt, dst, ncclGin_StrongSignalAdd{kSigRs, 1ull}, ncclCoopThread(),
                              ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device);
              }
            }
            ctr[kCtrGinPutCnt] = ctr[kCtrGinPutCnt] + 1;
            unsigned long long* const seq_p =
                reinterpret_cast<unsigned long long*>(ctr + kCtrGinRsSeq);
            const uint64_t target_sig = (*seq_p) + uint64_t(a.n_gin_peers);
            *seq_p = target_sig;
            const uint64_t t0 = gtime();
            while (gin_rs.readSignal(kSigRs, 64, cuda::memory_order_acquire) < target_sig) {
              if (gtime() - t0 > kSpinNs) {
                s_ok = 0;
                break;
              }
            }
          }
          if (s_ok) {
            st_rel_gpu_i32(ctr + kCtrGinRsRdy, epoch);
          } else {
            atomicExch(ctr + kCtrErr, kErrRsGinWait);
            atomicAdd(ctr + kCtrErrCount, 1);
            st_rel_gpu_i32(ctr + kCtrGinRsRdy, -epoch);
          }
        }
        __syncthreads();
      } else {
        if (threadIdx.x == 0) {
          const uint64_t t0 = gtime();
          while (true) {
            const int v = ld_acq_gpu_i32(ctr + kCtrGinRsRdy);
            if (v == epoch) break;
            if (v == -epoch || gtime() - t0 > kSpinNs) {
              s_ok = 0;
              break;
            }
          }
        }
        __syncthreads();
      }
    }

    if (s_ok) {
      if (threadIdx.x == 0) {
        if (!wait_ge(ctr + kCtrCtasDone, s_kc.grid_x, false)) s_ok = 0;
        const int* const fp = reinterpret_cast<const int*>(local_sym + a.off.rs_lsa_flag);
        for (int pi = 0; pi < a.n_lsa_peers; ++pi) {
          if (!wait_ge(fp + a.lsa_peers[pi], epoch, true)) s_ok = 0;
        }
        if (!s_ok) {
          atomicExch(ctr + kCtrErr, kErrRsLsaWait);
          atomicAdd(ctr + kCtrErrCount, 1);
        }
      }
      __syncthreads();
    }
    stamp_set(4);

    if (s_ok && a.T > 0) {
      const int h8 = H >> 3;
      const size_t nvec = size_t(a.T) * h8;
      const uint8_t* const rx_base = local_sym + a.off.rs_direct_rx + rs_dir_half_b;
      const bool rs_bf16 = (a.return_codec == kLosslessBf16);
      for (size_t v = size_t(blockIdx.x) * blockDim.x + threadIdx.x; v < nvec;
           v += size_t(s_kc.grid_x) * blockDim.x) {
        const int t = int(v / h8), vh = int(v % h8);
        float s[8] = {};
        for (int w = 0; w < W; ++w) {
          const uint8_t* const w_base = rx_base + size_t(w) * TCAP * a.off.rs_q_row;
          if (a.peer_is_lsa[w] || rs_bf16) {
            const uint4 u = __ldcv(reinterpret_cast<const uint4*>(w_base) + v);
            const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const float2 f = __bfloat1622float2(b2[r]);
              s[2 * r] += f.x;
              s[2 * r + 1] += f.y;
            }
          } else {
            const uint8_t* const rx_row = w_base + size_t(t) * a.off.rs_int8_row;
            const uint2 q8 = __ldcv(reinterpret_cast<const uint2*>(rx_row + vh * 8));
            const __nv_bfloat16 sc_bf16 =
                __ldcv(reinterpret_cast<const __nv_bfloat16*>(rx_row + H) + (vh >> 2));
            const float scale = __bfloat162float(sc_bf16);
            const int8_t* const i8p = reinterpret_cast<const int8_t*>(&q8);
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += float(i8p[i]) * scale;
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

  }  // end Phase 4 scope

exit_kernel:
  if (is_gin_cta_fn() && a.n_gin_peers > 0 && s_ok && threadIdx.x == 0) {
    const int pc = ctr[kCtrGinPutCnt];
    if (pc >= 16) {
      const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
      ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_0{*a.dev_comm, 0,
                                                          NCCL_GIN_RESOURCE_SHARING_THREAD};
      for (int gi = 0; gi < a.n_gin_peers; ++gi) {
        ncclGinRequest_t req_0;
        gin_0.flushAsync(wt, uint32_t(a.gin_peers[gi]), &req_0, ncclCoopThread());
        gin_0.wait(req_0, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
      }
      ctr[kCtrGinPutCnt] = 0;
    }
  }
  if (is_ctrl_fn() && a.n_gin_peers > 0 && s_ok && threadIdx.x == 0) {
    const int rpc = ctr[kCtrGinRoutePutCnt];
    if (rpc >= 16) {
      const ncclTeam wt = ncclTeamWorld(*a.dev_comm);
      ncclGin_BackendOne<NCCL_NET_DEVICE_GIN_GDAKI> gin_1{*a.dev_comm, 1,
                                                          NCCL_GIN_RESOURCE_SHARING_THREAD};
      for (int gi = 0; gi < a.n_gin_peers; ++gi) {
        ncclGinRequest_t req_1;
        gin_1.flushAsync(wt, uint32_t(a.gin_peers[gi]), &req_1, ncclCoopThread());
        gin_1.wait(req_1, ncclCoopThread(), ncclGin_None{}, cuda::memory_order_acquire);
      }
      ctr[kCtrGinRoutePutCnt] = 0;
    }
  }
  __syncthreads();
  stamp_set(5);
  if (a.stamps && threadIdx.x < 16) a.stamps[blockIdx.x * 16 + threadIdx.x] = s_st[threadIdx.x];
  if (threadIdx.x == 0) {
    __threadfence();
    s_last = (atom_add_acq_rel_gpu(ctr + kCtrExit, 1) == s_kc.grid_x - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_last) {
    const int n_a = __ldcg(&a.gmap->n_act);
    for (int i = threadIdx.x; i < n_a; i += blockDim.x) ctr[kCtrL1Sock + i] = 0;
    if (threadIdx.x == 0) {
      ctr[kCtrEpoch] = s_epoch;
      *reinterpret_cast<unsigned long long*>(ctr + kCtrCalls) = s_ep48;
      ctr[kCtrQueueSock] = 0;
      ctr[kCtrCtasDone] = 0;
      ctr[kCtrLocTokDone] = 0;
      ctr[kCtrFoldDone] = 0;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) ctr[kCtrExit] = 0;
  }
}

}  // namespace tpmoe_v4_8g
