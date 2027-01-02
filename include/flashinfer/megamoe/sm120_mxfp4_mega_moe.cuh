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
// SM120 (RTX PRO 6000 / 6000D class) MXFP4 / NVFP4 MegaMoE for decode-size batches over PCIe P2P
// and NCCL GIN, one persistent cooperative kernel per rank:
//   routing exchange -> dispatch (staged MXFP8 / MXFP4 / NVFP4 rows) -> FC1 + clamped SwiGLU ->
//   FC2 -> push each (token, k) partial back to its source rank -> streaming top-k combine.
//
// Row-major shared weights: [EL, 2I, H/2] (FC1, gate/up interleaved by 8 per 16-row block) and
// [EL, H, I/2] (FC2), shared directly with the cake / cutedsl SM120 backends.
//   - NT <= 2 and W4A4 NT == 8: 16 KB XOR-swizzled SMEM weight transpose (4 STS.128, 0 SHFL).
//   - NT == 3, 4 and W4A8 NT == 8: warp-shuffle 4x4 weight transpose (`swap_pair_u4` +
//   `transpose4x4`).
//   - W4A8 activations use even/odd K256 `aperm` order paired with branchless `expand()`.
//   - Multi-stage mbarrier `cp.async` activation ring (`XRing`), conflict-free quad FC1 epilogue,
//     per-tile FC1 completion (`kCtrL1[tile_g]`), warp-packed BF16 FC2 epilogue with
//     `st.global.wt`, early-stop L2 weight prefetch, symmetric pair-context GIN, and streaming peer
//     combine.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#ifndef FLASHINFER_MEGAMOE_SM120_GIN
#define FLASHINFER_MEGAMOE_SM120_GIN 0
#endif
#if FLASHINFER_MEGAMOE_SM120_GIN
#include <cuda/atomic>
#include <cuda/std/iterator>
#endif
#if FLASHINFER_MEGAMOE_SM120_GIN && defined(__CUDA_ARCH__)
#define MEGAMOE_SM120_GIN_DEVICE 1
#ifndef NCCL_GIN_EFA_GDA_ENABLE
#define NCCL_GIN_EFA_GDA_ENABLE 0
#endif
#include <nccl_device.h>
#else
#define MEGAMOE_SM120_GIN_DEVICE 0
#endif

namespace flashinfer::megamoe::sm120 {

#define SM120_NOINLINE __device__ __noinline__

constexpr int kWarps = 8;
constexpr int kNbPerWarp = 1;                           // 16-row weight blocks per warp per item
constexpr int kRowsPerItem = kWarps * kNbPerWarp * 16;  // 128 weight rows per work item
constexpr int kTile = 8;                                // tokens per MMA (N)
constexpr int kMaxNt = 8;                               // max tile width = 64 tokens
constexpr size_t kPf0Bytes = size_t(64) << 20;          // t=0 L2 prefetch budget
constexpr size_t kFirstPfBytes = size_t(32) << 20;  // first-item L2 prefetch cap under kNicWaitPf
constexpr size_t kWaitPfBytes = size_t(80) << 20;   // wait-window L2 prefetch budget
constexpr int kUnroll = 4;                          // K64 steps per K256 block
#ifndef FLASHINFER_MEGAMOE_SM120_MAX_WORLD
#define FLASHINFER_MEGAMOE_SM120_MAX_WORLD 8
#endif
constexpr int kMaxWorld = FLASHINFER_MEGAMOE_SM120_MAX_WORLD;
static_assert(kMaxWorld >= 1 && kMaxWorld <= 32, "kMaxWorld must be in [1, 32]");
constexpr int kMaxEl = 2048 / kMaxWorld;  // Map::cnt keeps 2048 uint16 entries (4 KB)
constexpr int kMaxTokens = 256;
constexpr int kMaxTopk = 8;
constexpr int kMaxTiles = kMaxEl + kMaxWorld * kMaxTokens * kMaxTopk / kTile;
constexpr int kRtRoutes =
    kMaxTokens * kMaxTopk;  // 2048 = 8 * 256: covers all T <= 256, TOPK <= 8 in SMEM
constexpr int kDispChunks = 4;
constexpr size_t kChunkBytesW = size_t(512) * (5120 + 5120 / 32 + 16);  // 512 W4A8 rows of H=5120
constexpr size_t kChunkBytesF =
    size_t(512) * (5120 / 2 + 5120 / 32 + 16);  // 512 W4A4 rows of H=5120
constexpr uint64_t kSpinNs = 30ull * 1000 * 1000 * 1000;

// Physical NIC policy flags (computed on host from link topology & traffic volume, EP-agnostic).
constexpr uint8_t kNicMultiWarp = 1u << 0;   // nic_peers <= nctx: 1 warp per peer
constexpr uint8_t kNicGinFirst = 1u << 1;    // p2p_peers >= nic_peers: GIN peers first in dispatch
constexpr uint8_t kNicWaitPf = 1u << 2;      // !gate: prefetch during dispatch wait
constexpr uint8_t kNicFastDisp = 1u << 3;    // !gate, nic_peers <= 16: fast dispatch path
constexpr uint8_t kNicHighFanout = 1u << 4;  // gate, nic_peers > 16: pace chunked GIN puts
constexpr uint8_t kNicSingleSigComb = 1u << 5;  // gate: single strong signal per peer for combine
constexpr uint8_t kNicGateWaitPf = 1u << 6;     // gate: prefetch during chunk-0 wait window
constexpr int kNicMaxQps = 32;
constexpr int kNicHighFanoutPeers = 16;
constexpr int kNicUnchunkedMaxCommBps = 116;            // 1.16% comm/weight ceiling
constexpr int kNicSmallFanoutUnchunkedMaxCommBps = 90;  // 0.90% for W4A4 small fanout
constexpr int kNicHighFanoutW4A8MaxCommBps = 200;       // 2.00% for high-fanout W4A8
constexpr int kNicGateWaitPfMaxCommBps = 380;           // 3.80% for gated wait-window prefetch
constexpr size_t kNicWaitPfMaxBytes = 2816ull << 10;    // 2.75 MiB
constexpr size_t kNicWaitPfSmallFanoutMaxBytes = 3072ull << 10;  // 3.00 MiB
constexpr size_t kNicSingleSigMinCombBytes = 6ull << 20;         // 6 MiB

// Activation format: 0 = MXFP8 (W4A8), 1 = MXFP4 (W4A4), 2 = NVFP4 (W4A4 + UE4M3/16 + alpha)
#ifndef FLASHINFER_MEGAMOE_SM120_ACT
#define FLASHINFER_MEGAMOE_SM120_ACT 0
#endif
constexpr int kAct = FLASHINFER_MEGAMOE_SM120_ACT;
static_assert(kAct >= 0 && kAct <= 2, "FLASHINFER_MEGAMOE_SM120_ACT must be 0, 1 or 2");
constexpr bool kA4 = kAct != 0;
constexpr bool kNv = kAct == 2;
constexpr int kSfPer = kNv ? 64 : 128;        // channels per 4-byte scale word
constexpr int kXB = kA4 ? 2 : 1;              // channels per quantized value byte
constexpr int kSfVec = kNv ? 16 : 32;         // channels per activation scale byte
constexpr int kQW = kA4 ? (kNv ? 2 : 4) : 8;  // 32-bit value words per kSfVec group

// Combine partial format: 0 = BF16 (default), 2 = FP8 E4M3 (per-128-col fp32 scale).
#ifndef FLASHINFER_MEGAMOE_SM120_COMB
#define FLASHINFER_MEGAMOE_SM120_COMB 0
#endif
constexpr int kComb = FLASHINFER_MEGAMOE_SM120_COMB;
static_assert(kComb == 0 || kComb == 2,
              "FLASHINFER_MEGAMOE_SM120_COMB must be 0 (bf16) or 2 (fp8)");
using CombElem = std::conditional_t<kComb == 0, __nv_bfloat16, uint8_t>;

__host__ __device__ constexpr size_t comb_row_bytes(int H, bool align128 = true) {
  if constexpr (kComb == 0) {
    return size_t(H) * 2;
  } else {
    const size_t sc = size_t(H / kRowsPerItem) * sizeof(float);
    return align128 ? ((size_t(H) + sc + 127) & ~size_t(127))
                    : (size_t(H) + ((sc + 15) & ~size_t(15)));
  }
}

__host__ __device__ constexpr size_t act_bytes(int n) { return kA4 ? size_t(n) / 2 : size_t(n); }
__host__ __device__ constexpr size_t act_scale_bytes(int n) {
  return kNv ? size_t(n) / 16 : size_t(n) / 32;
}
__host__ __device__ constexpr size_t sf_rx(int H) {
  return (act_scale_bytes(H) + 15) & ~size_t(15);
}
__host__ __device__ constexpr size_t pool_row_bytes(int H) {
  return act_bytes(H) + sf_rx(H) + 16;  // 16B-aligned meta tail at act_bytes(H) + sf_rx(H)
}
__host__ __device__ constexpr int pool_slots(int TCAP, int TOPK, int EL) {
  return TCAP * (TOPK < EL ? TOPK : EL);
}
__host__ __device__ constexpr bool chunked(int n, int W, int chunk_rows) {
  return kDispChunks > 1 && n * W >= chunk_rows;
}
// Non-uniform 4-chunk split: chunk 0 is 9/48 (~18.75%) so first FC1 work lands sooner over RDMA.
__host__ __device__ __forceinline__ int chunk_first(int c, int EL) {
  if (EL >= 16) {
    constexpr int num[kDispChunks + 1] = {0, 9, 22, 36, 48};
    return c <= 0 ? 0 : c >= kDispChunks ? EL : (num[c] * EL + 24) / 48;
  }
  return c * EL / kDispChunks;
}
__host__ __device__ __forceinline__ int p2p_nchunks(int T, int TOPK, int EL, int I) {
  // Use 8 uniform chunks when P2P comm / weight > 0.04 (PCIe-dispatch-bound high-T/K regimes) for
  // a smaller 12.5% chunk-0 time-to-first-compute; otherwise 4 non-uniform chunks amortize PCIe
  // fence/flag overhead.
  return (!kA4 && EL >= 8 && 50ll * T * TOPK * (1 + 2 * kXB) > 3ll * kXB * EL * I) ? 8 : 4;
}
__host__ __device__ __forceinline__ int p2p_chunk_first(int g, int EL, int nc) {
  if (nc == 4) {
    constexpr int num[5] = {0, 9, 21, 34, 48};
    return g <= 0 ? 0 : g >= 4 ? EL : (num[g] * EL) / 48;
  }
  return g <= 0 ? 0 : g >= nc ? EL : (g * EL) / nc;
}

// Row-major activation ring & SMEM weight transpose configuration.
constexpr int kXRowB = kA4 ? 128 : 256;  // bytes per token of one K256 block
constexpr int kXPad = kXRowB + 16;       // 16B padded row stride (0 SMEM bank conflicts)
constexpr int kDispMinSmem = 16384;      // >= 2048*4 for route_cta / p2p_push_peer and s_q+s_sc
__host__ __device__ constexpr int xstages(int nt) { return !kA4 ? 3 : (nt >= 3 ? 4 : 0); }
__host__ __device__ constexpr int rm_wsmem_stage_kb(int nt) {
  return (nt <= 2 || (kA4 && nt == 8)) ? 16 : 0;
}
__host__ __device__ constexpr bool rm_use_shfl(int nt) {
  return (nt == 3) || (nt == 4) || (!kA4 && nt == 8);
}
__host__ __device__ constexpr size_t xring_bytes(int nt) {
  return size_t(xstages(nt)) * (nt * kTile) * kXPad;
}
__host__ __device__ constexpr size_t rm_wsmem_bytes(int nt) {
  return size_t(rm_wsmem_stage_kb(nt)) * 1024;
}

// Dynamic SMEM per CTA (overlaid across phases: route_cta, dispatch, GEMM ring+RM sw, FC1/FC2).
template <int kTileN>
__host__ __device__ constexpr size_t tile_smem_bytes() {
  constexpr int NT = kTileN / kTile;
  constexpr size_t kFc1B = size_t(kTileN) * (kRowsPerItem / 2 + 4) * sizeof(float);
  constexpr size_t kFc2B = size_t(kTileN) * (kRowsPerItem / 2 + 4) * sizeof(uint32_t);
  constexpr size_t kGemmB = xring_bytes(NT) + rm_wsmem_bytes(NT);
  constexpr size_t a = kFc1B > kFc2B ? kFc1B : kFc2B;
  constexpr size_t b = kGemmB > size_t(kDispMinSmem) ? kGemmB : size_t(kDispMinSmem);
  return a > b ? a : b;
}

// Counter block indices (MUST match workspace.py: ERROR_INDEX=3, EPOCH_INDEX=5, FLAG_INDEX=8,
// PFGO_INDEX=16, counter_ints(wide)).
enum : int {
  kCtrDispatch = 0,
  kCtrQueue = 1,
  kCtrL2Done = 2,
  kCtrErr = 3,
  kCtrExit = 4,
  kCtrEpoch = 5,
  kCtrCalls = 6,  // 64-bit call count (words 6..7, 8B aligned)
  kCtrFlag = 8,   // 3 words (8..10): kFlagRoute, kFlagRows, kFlagComb
  kCtrRdy = 11,
  kCtrRdyLock = 12,
  kCtrCombLock = 13,
  kCtrCombMask = 14,
  kCtrCombWork = 15,
  kCtrPfGo = 16,
  kCtrQuant = 17,
  kCtrGinDisp = 18,
  kMaxP2pChunks = 8,
  kCtrNcopy = 19,  // [kMaxWorld] GIN: routes sent to d; P2P: chunk count from w
  kCtrCombSent = kCtrNcopy + kMaxWorld,   // [kMaxWorld] combine rows staged for single-sig peer
  kCtrP2pSub = kCtrCombSent + kMaxWorld,  // [kMaxWorld * kMaxP2pChunks] dual sub-pusher barrier
  kCtrL1 = kCtrP2pSub + kMaxWorld * kMaxP2pChunks,  // [kMaxTiles] per-tile FC1 completion count
  kCtrTile = kCtrL1 + kMaxTiles,                    // [kMaxTiles] per-tile FC2 completion count
  kGinCounts = 3 + kDispChunks,  // 0: route, 1: dispatch, 2: combine, 3..6: chunks 0..3
  kCtrCum = ((kCtrTile + kMaxTiles) + 1) & ~1,  // 8B aligned [kGinCounts * kMaxWorld] u64
  kCtrInts = kCtrCum + 2 * kGinCounts * kMaxWorld,
};
static_assert(kCtrCalls % 2 == 0 && kCtrCum % 2 == 0, "64-bit counters must be 8B aligned");

enum : int { kFlagRoute = 0, kFlagRows = 1, kFlagComb = 2 };
enum : int {
  kErrNone = 0,
  kErrRouteWait = 1,
  kErrDispatchWait = 2,
  kErrL1Wait = 3,
  kErrCombineWait = 4,
};
enum : int {
  kSigRoute = 0,
  kSigDispatch = kMaxWorld,
  kSigComb = 2 * kMaxWorld,
  kSigChunk = 3 * kMaxWorld,
  kGinSignals = (3 + kDispChunks) * kMaxWorld,
};

struct Peers {
  uint8_t* pool[kMaxWorld];
  int* recv_flag[kMaxWorld];
  CombElem* comb[kMaxWorld];
  int* comb_flag[kMaxWorld];
  int* route[kMaxWorld];
  int* route_flag[kMaxWorld];
};

struct Gin {
  const void* comm;
  void* win;
  uint32_t mask;
  uint32_t base_mask;
  int nctx;
  int base_nctx;
  int raw_nctx;
  uint8_t flags;
  size_t off_route, off_comb_gin, off_stage_row, off_stage_comb, off_stage_route, off_pool;
  size_t comb_row;  // byte stride of one combine partial row (H*2 for bf16; aligned H+4*(H/128) for
                    // fp8)
  uint8_t* stage_row;
  CombElem *stage_comb, *comb_gin;
  float* p2p_comb_s;  // local staging for coalesced 16B P2P FP8 combine scale flushes
  int *cidx, *stage_route;
};

// High bits of route[dst][rhalf + rank * EL + 0] carry per-sender dispatch/combine metadata:
// bit 28: sender used nctx=2 (instead of raw_nctx) for dispatch & expects combine on nctx=2;
// bit 29: sender dispatched to this peer over GIN (and expects combine back over GIN);
// bit 30: sender dispatched this peer's rows in chunks (kSigChunk instead of kSigDispatch).
enum : uint32_t {
  kRouteBitNctx2 = 1u << 28,
  kRouteBitAllGin = 1u << 29,
  kRouteBitChunked = 1u << 30,
  kRouteCntMask = 0x0fffffffu,
};

struct Args {
  const __nv_bfloat16*
      x_bf16;  // non-null -> quantize in kernel; null -> repack pre-quantized x/x_sf
  const uint8_t *x, *x_sf;
  const int64_t* topk_ids;
  const float* topk_w;
  __nv_bfloat16* out;
  const uint8_t *l1, *l2, *l1s, *l2s;
  size_t l1_stride, l2_stride, l1s_stride, l2s_stride;
  const float *alpha1, *alpha2;
  float input_scale, inter_scale;
  uint8_t* inter;
  uint32_t* inter_s;
  uint8_t* qbuf;
  int2* qmeta;
  int* ctr;
  unsigned long long* stamps;
  Peers peers;
  Gin gin;
  int T, H, I, EL, W, TOPK, TCAP, rank;
  int chunk_rows;
  float swiglu_limit;
};

__device__ __forceinline__ const uint8_t* w13_of(const Args& a, int el) {
  return a.l1 + size_t(el) * a.l1_stride;
}
__device__ __forceinline__ const uint32_t* ws13_of(const Args& a, int el) {
  return reinterpret_cast<const uint32_t*>(a.l1s + size_t(el) * a.l1s_stride);
}
__device__ __forceinline__ const uint8_t* w2_of(const Args& a, int el) {
  return a.l2 + size_t(el) * a.l2_stride;
}
__device__ __forceinline__ const uint32_t* ws2_of(const Args& a, int el) {
  return reinterpret_cast<const uint32_t*>(a.l2s + size_t(el) * a.l2s_stride);
}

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
  *reinterpret_cast<volatile int*>(p) = v;
}
__device__ __forceinline__ void st_release_gpu(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int atomic_inc_acq_rel_gpu(int* p) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
  return old;
}
__device__ __forceinline__ bool epoch_ge(int v, int e) {
  return static_cast<int>(static_cast<unsigned>(v) - static_cast<unsigned>(e)) >= 0;
}
__device__ __forceinline__ bool wait_ge(const int* p, int v, bool sys) {
  const uint64_t t0 = gtime();
  while (!epoch_ge(sys ? ld_acquire_sys(p) : ld_acquire_gpu(p), v))
    if (gtime() - t0 > kSpinNs) return false;
  return true;
}
__device__ __forceinline__ uint32_t sm_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void st_smem_v4(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint32_t ld_smem_u32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint4 ld_smem_v4(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr));
  return v;
}
__device__ __forceinline__ void st_p2p_v4(uint4* dst, uint4 v, bool wt) {
  if (wt)
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w)
                 : "memory");
  else
    *dst = v;
}
__device__ __forceinline__ void st_p2p_f32(float* dst, float v, bool wt) {
  if (wt)
    asm volatile("st.global.wt.f32 [%0], %1;" ::"l"(dst), "f"(v) : "memory");
  else
    *dst = v;
}
__device__ __forceinline__ uint4 ld_w_v4_rm(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::evict_first.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ void mbar_wait(uint32_t addr, int phase) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "MBAR_WAIT_LOOP_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra MBAR_WAIT_LOOP_%=;\n\t"
      "}\n\t" ::"r"(addr),
      "r"(phase)
      : "memory");
}

__device__ __forceinline__ unsigned long long* gin_cum(int* ctr) {
  return reinterpret_cast<unsigned long long*>(ctr + kCtrCum);
}

#if MEGAMOE_SM120_GIN_DEVICE
#if defined(NCCL_GIN_GPI_ENABLE) && !NCCL_GIN_GPI_ENABLE
constexpr bool kGinGpiBuild = false;
#else
constexpr bool kGinGpiBuild = true;
#endif
#if defined(NCCL_VERSION_CODE) && defined(NCCL_VERSION) && \
    NCCL_VERSION_CODE >= NCCL_VERSION(2, 32, 0)
#define MEGAMOE_SM120_NCCL_232 1
#else
#define MEGAMOE_SM120_NCCL_232 0
#endif

__device__ __forceinline__ bool is_gin(const Args& a, int w) { return (a.gin.mask >> w) & 1u; }
__device__ __forceinline__ bool is_base_gin(const Args& a, int w) {
  return (a.gin.base_mask >> w) & 1u;
}
__device__ __forceinline__ const ncclDevComm& gin_comm(const Args& a) {
  return *static_cast<const ncclDevComm*>(a.gin.comm);
}
__device__ __forceinline__ ncclWindow_t gin_win(const Args& a) {
  return static_cast<ncclWindow_t>(a.gin.win);
}
// Symmetric pair context: sender and receiver always agree on one context for pair (rank, peer),
// so every signal poll reads a single context instead of summing over all nctx contexts.
__device__ __forceinline__ int gin_pair_ctx(const Args& a, int peer) {
  return (a.rank + peer) % a.gin.nctx;
}
__device__ __forceinline__ int gin_pair_ctx_base(const Args& a, int peer) {
  return (a.rank + peer) % a.gin.base_nctx;
}

template <bool kExclusive = false>
__device__ __forceinline__ void gin_put(const Args& a, int peer, size_t dst_off, size_t src_off,
                                        size_t bytes, int sig, uint64_t add, int ctx = -1,
                                        uint32_t opt_flags = 0) {
  const ncclDevComm& c = gin_comm(a);
  const int cidx = ctx >= 0 ? ctx : gin_pair_ctx(a, peer);
#if MEGAMOE_SM120_NCCL_232
  constexpr bool kExcl = kExclusive && !kGinGpiBuild;
  if constexpr (kGinGpiBuild && kExclusive) __threadfence_system();
  ncclGin(c, cidx, kExcl ? NCCL_GIN_RESOURCE_SHARING_THREAD : NCCL_GIN_RESOURCE_SHARING_GPU)
      .put(ncclTeamWorld(c), peer, gin_win(a), dst_off, gin_win(a), src_off, bytes,
           ncclGin_WeakSignalAdd{static_cast<ncclGinSignal_t>(sig), add}, ncclGin_None{},
           ncclCoopThread{}, ncclGin_None{},
           kExclusive ? cuda::thread_scope_system : cuda::thread_scope_thread,
           (kGinGpiBuild && kExclusive) ? cuda::thread_scope_system : cuda::thread_scope_device,
           kGinGpiBuild ? ncclGinOptFlagsDefault : opt_flags);
#else
  (void)opt_flags;
  ncclGin(c, cidx).put(ncclTeamWorld(c), peer, gin_win(a), dst_off, gin_win(a), src_off, bytes,
                       ncclGin_WeakSignalAdd{static_cast<ncclGinSignal_t>(sig), add});
#endif
}

__device__ __forceinline__ void gin_put_nosig(const Args& a, int peer, size_t dst_off,
                                              size_t src_off, size_t bytes, int ctx) {
  const ncclDevComm& c = gin_comm(a);
#if MEGAMOE_SM120_NCCL_232
  ncclGin(c, ctx).put(ncclTeamWorld(c), peer, gin_win(a), dst_off, gin_win(a), src_off, bytes,
                      ncclGin_None{}, ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                      cuda::thread_scope_system);
#else
  ncclGin(c, ctx).put(ncclTeamWorld(c), peer, gin_win(a), dst_off, gin_win(a), src_off, bytes,
                      ncclGin_None{});
#endif
}

__device__ __forceinline__ void gin_sig_strong(const Args& a, int peer, int sig, uint64_t add,
                                               int ctx) {
  const ncclDevComm& c = gin_comm(a);
#if MEGAMOE_SM120_NCCL_232
  ncclGin(c, ctx).signal(ncclTeamWorld(c), peer,
                         ncclGin_StrongSignalAdd{static_cast<ncclGinSignal_t>(sig), add},
                         ncclCoopThread{}, ncclGin_None{}, cuda::thread_scope_system);
#else
  ncclGin(c, ctx).signal(ncclTeamWorld(c), peer,
                         ncclGin_SignalAdd{static_cast<ncclGinSignal_t>(sig), add});
#endif
}

__device__ __forceinline__ bool gin_wait(const Args& a, int sig, int src, unsigned long long target,
                                         int ctx = -1) {
  const uint64_t t0 = gtime();
  ncclGin gin(gin_comm(a), ctx >= 0 ? ctx : gin_pair_ctx(a, src));
  while (true) {
    const unsigned long long v = gin.readSignal(static_cast<ncclGinSignal_t>(sig));
    if (static_cast<long long>(v - target) >= 0) return true;
    if (gtime() - t0 > kSpinNs) return false;
  }
}
#else
__device__ __forceinline__ constexpr bool is_gin(const Args&, int) { return false; }
__device__ __forceinline__ constexpr bool is_base_gin(const Args&, int) { return false; }
#endif

// ---------------- MMA, weight transpose & activation ring GEMM ----------------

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

template <bool kNvfp4>
__device__ __forceinline__ void mma_w4a4(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1,
                                         uint32_t sfa, uint32_t sfb, uint16_t bid) {
  if constexpr (kNvfp4)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1."
        "f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},"
        "{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "h"(bid),
          "h"(uint16_t{0}), "r"(sfb), "h"(bid), "h"(uint16_t{0}));
  else
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1."
        "f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},"
        "{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "h"(bid),
          "h"(uint16_t{0}), "r"(sfb), "h"(bid), "h"(uint16_t{0}));
}

// Expand 8 packed E2M1 nibbles in `w` into even nibbles (`lo`, bits 5..2) and odd nibbles (`hi`).
__device__ __forceinline__ void expand(uint32_t w, uint32_t& lo, uint32_t& hi) {
  lo = (w & 0x0F0F0F0Fu) << 2;
  hi = (w >> 2) & 0x3C3C3C3Cu;
}

__device__ __forceinline__ uint32_t cvt_e4m3x4(float a, float b, float c, float d) {
  uint16_t h0, h1;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h1) : "f"(d), "f"(c));
  return uint32_t(h0) | (uint32_t(h1) << 16);
}

__device__ __forceinline__ uint32_t cvt_e2m1x8(const float (&v)[8]) {
  uint32_t r = 0;
  asm("{\n\t"
      ".reg .b8 b0, b1, b2, b3;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
      "mov.b32 %0, {b0, b1, b2, b3};\n\t"
      "}"
      : "=r"(r)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return r;
}

// 4x4 word transpose across quad lanes c = lane % 4.
__device__ __forceinline__ uint4 transpose4x4_u32(uint4 v, int c) {
  const uint32_t x0 = __shfl_xor_sync(0xffffffffu, (c & 1) ? v.x : v.y, 1);
  if (c & 1)
    v.x = x0;
  else
    v.y = x0;
  const uint32_t x1 = __shfl_xor_sync(0xffffffffu, (c & 1) ? v.z : v.w, 1);
  if (c & 1)
    v.z = x1;
  else
    v.w = x1;
  const uint32_t y0 = __shfl_xor_sync(0xffffffffu, (c & 2) ? v.x : v.z, 2);
  if (c & 2)
    v.x = y0;
  else
    v.z = y0;
  const uint32_t y1 = __shfl_xor_sync(0xffffffffu, (c & 2) ? v.y : v.w, 2);
  if (c & 2)
    v.y = y1;
  else
    v.w = y1;
  return v;
}

// Swap one uint4 between lane pairs differing in bit 2 (8-lane coalesced row-major load -> 4-lane).
__device__ __forceinline__ void swap_pair_u4(uint4& a, uint4& b, int hi) {
  const uint32_t t0 = __shfl_xor_sync(0xffffffffu, hi ? a.x : b.x, 4);
  const uint32_t t1 = __shfl_xor_sync(0xffffffffu, hi ? a.y : b.y, 4);
  const uint32_t t2 = __shfl_xor_sync(0xffffffffu, hi ? a.z : b.z, 4);
  const uint32_t t3 = __shfl_xor_sync(0xffffffffu, hi ? a.w : b.w, 4);
  if (hi) {
    a = make_uint4(t0, t1, t2, t3);
  } else {
    b = make_uint4(t0, t1, t2, t3);
  }
}

struct XRing {
  char* st;
  uint64_t *full, *empty;
  uint32_t seq;
  int ntok;
};

// Row-major activation-ring GEMM (W4A8 all NT; W4A4 NT >= 3).
// FlashInfer w13 is already gate/up interleaved per 16-row block, so rpb=16, roff=8 for both GEMMs.
template <int NT>
__device__ __forceinline__ void item_gemm_ring(float (&acc)[kNbPerWarp][NT][4], const uint8_t* W,
                                               const uint32_t* WS, int nb0, int K,
                                               const uint32_t* const (&xrow)[NT],
                                               const uint32_t* const (&xsrow)[NT], int lane,
                                               const uint8_t* const* s_xrow, int ntok,
                                               uint32_t st_base, uint32_t mbar_base,
                                               uint32_t& s_xseq, XRing& xg) {
  constexpr int kS = xstages(NT), kT = NT * kTile;
  const int warp = threadIdx.x / 32, g = lane / 4, c = lane % 4;
  const int kch = K / 64, kw = K / kSfPer, nst = kch / kUnroll;
  constexpr bool kCoalSf = kA4 || (NT >= 4);
  constexpr bool kRmShfl = rm_use_shfl(NT);
  constexpr bool kRmShfl8 = kRmShfl && ((kA4 && NT == 2) || NT == 3 || NT == 4);
  constexpr int kRmSmem = rm_wsmem_stage_kb(NT);
  constexpr int kSw = kNv ? kUnroll : kUnroll / 2;
  constexpr int kSwL = kCoalSf ? kSw / 2 : kSw;
  constexpr bool kDb = (!kA4 && NT <= 2);
  constexpr bool kInPlace = !kDb;
  const int r = lane / 8, col = lane % 8;
  const int ws1 = K / 32;        // +1 row in uint4 units (K/2 bytes = K/32 uint4)
  const int wsr = 8 * (K / 32);  // +8 rows in uint4 units

  const uint4* wp[kNbPerWarp];
  const uint32_t* sp[kNbPerWarp];
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j) {
    if constexpr (kRmShfl && !kRmShfl8)
      wp[j] = reinterpret_cast<const uint4*>(W + ptrdiff_t((nb0 + j) * 16 + g) * (K / 2)) + c;
    else
      wp[j] = reinterpret_cast<const uint4*>(W + ptrdiff_t((nb0 + j) * 16 + 2 * r) * (K / 2)) + col;
    sp[j] = WS + size_t(nb0 + j) * kw * 16 + (kCoalSf ? lane : g + (lane & 1) * 8);
  }
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
    for (int s = 0; s < NT; ++s) acc[j][s][0] = acc[j][s][1] = acc[j][s][2] = acc[j][s][3] = 0.f;

  uint4 wv[kNbPerWarp][kUnroll];
  uint4 wn[kNbPerWarp][(kDb && kRmSmem != 16) ? kUnroll : 1];
  uint32_t sfa[kNbPerWarp][kSwL], sfn[kNbPerWarp][kSwL];
  const uint32_t sw_sm =
      (kRmSmem == 16)
          ? ((!kA4 ? sm_u32(xg.st + xring_bytes(NT)) : st_base + uint32_t(xring_bytes(NT))) +
             uint32_t(warp * (16 * 1024 / kWarps)))
          : 0u;
  const uint32_t sw_w0 =
      (kRmSmem == 16) ? sw_sm + uint32_t((2 * r) * 128 + (col ^ (2 * r)) * 16) : 0u;
  const uint32_t sw_w1 =
      (kRmSmem == 16) ? sw_sm + uint32_t((2 * r + 1) * 128 + (col ^ (2 * r + 1)) * 16) : 0u;

  auto load = [&](int k0, uint4(&w)[kNbPerWarp][kUnroll], uint32_t(&sf)[kNbPerWarp][kSwL]) {
#pragma unroll
    for (int u = 0; u < kUnroll; ++u)
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        if constexpr (kRmShfl && !kRmShfl8)
          w[j][u] = ld_w_v4_rm(wp[j] + ((u >> 1) ? wsr : 0) + k0 * 2 + (u & 1) * 4);
        else
          w[j][u] = ld_w_v4_rm(wp[j] + (u & 1) * ws1 + (u >> 1) * wsr + k0 * 2);
      }
#pragma unroll
    for (int q = 0; q < kSwL; ++q)
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        if constexpr (kCoalSf)
          sf[j][q] = __ldcs(sp[j] + (k0 * kSw / kUnroll + 2 * q) * 16);
        else if constexpr (NT <= 2)
          sf[j][q] = __ldcs(sp[j] + (k0 * kSw / kUnroll + q) * 16);
        else
          sf[j][q] = __ldg(sp[j] + (k0 * kSw / kUnroll + q) * 16);
      }
  };

  // Every warp fills its NT rows of each K256 stage via 16 B cp.async.
  constexpr int kCpr = kXRowB / 16, kM = (NT * kCpr + 31) / 32;
  static_assert(32 % kCpr == 0 && kM >= 1, "chunks per lane");
  const char* src[kM];
  uint32_t doff[kM];
  bool real[kM];
  const int ntok_eff = !kA4 ? xg.ntok : ntok;
  if constexpr (NT == 3) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const int k = (lane + 32 * m) / kCpr;
      const int row_idx = warp * NT + k;
      const bool valid = (k < NT) && (row_idx < ntok_eff);
      src[m] =
          valid ? reinterpret_cast<const char*>(s_xrow[row_idx]) + (lane % kCpr) * 16 : nullptr;
      doff[m] = uint32_t(row_idx * kXPad + (lane % kCpr) * 16);
      real[m] = valid;
    }
  } else {
    const uint32_t* xw = xrow[0];
#pragma unroll
    for (int s = 1; s < NT; ++s)
      if (s == warp * NT / kTile) xw = xrow[s];
    if constexpr (NT * kCpr < 32) {
      const int k = lane / kCpr;
      const int gq = (warp * NT) % kTile + (k < NT ? k : 0);
      src[0] = reinterpret_cast<const char*>(
                   __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(xw), gq * 4)) +
               (lane % kCpr) * 16;
      doff[0] = uint32_t((warp * NT + k) * kXPad + (lane % kCpr) * 16);
      real[0] = (lane < NT * kCpr) && ((warp * NT + k) < ntok_eff);
    } else {
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const int k = (lane + 32 * m) / kCpr, gq = (warp * NT) % kTile + k;
        src[m] = reinterpret_cast<const char*>(
                     __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(xw), gq * 4)) +
                 (lane % kCpr) * 16;
        doff[m] = uint32_t((warp * NT + k) * kXPad + (lane % kCpr) * 16);
        real[m] = (warp * NT + k) < ntok_eff;
      }
    }
  }

  const uint32_t seq = !kA4 ? xg.seq : s_xseq;
  auto issue = [&](int i) {
    const uint32_t u = seq + uint32_t(i), slot = u % kS;
    if constexpr (!kA4) {
      if (u >= uint32_t(kS)) mbar_wait(sm_u32(xg.empty + slot), (u / kS - 1) & 1);
      const uint32_t base = sm_u32(xg.st + slot * (kT * kXPad));
#pragma unroll
      for (int m = 0; m < kM; ++m)
        if (real[m])
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(base + doff[m]),
                       "l"(src[m] + size_t(i) * kXRowB)
                       : "memory");
      asm volatile(
          "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(sm_u32(xg.full + slot))
          : "memory");
    } else {
      if (u >= uint32_t(kS)) mbar_wait(mbar_base + uint32_t(kS + slot) * 8u, (u / kS - 1) & 1);
      const uint32_t base = st_base + slot * uint32_t(kT * kXPad);
#pragma unroll
      for (int m = 0; m < kM; ++m)
        if (real[m])
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(base + doff[m]),
                       "l"(src[m] + size_t(i) * kXRowB)
                       : "memory");
      asm volatile(
          "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(mbar_base + slot * 8u)
          : "memory");
    }
  };

  for (int i = 0; i < min(kS - 1, nst); ++i) issue(i);
  if constexpr (kDb || kInPlace) load(0, wv, sfa);

  constexpr int kOuterUnroll = ((kNv || !kA4) && (NT == 3 || NT == 4)) ? 1 : 2;
#pragma unroll kOuterUnroll
  for (int i = 0; i < nst; ++i) {
    const int k0 = i * kUnroll;
    const bool has_next = (i + 1 < nst);
    if constexpr (kRmSmem == 16) {
      st_smem_v4(sw_w0, wv[0][0]);
      st_smem_v4(sw_w1, wv[0][1]);
      st_smem_v4(sw_w0 + 1024u, wv[0][2]);
      st_smem_v4(sw_w1 + 1024u, wv[0][3]);
      __syncwarp();
      if (has_next) {
#pragma unroll
        for (int uw = 0; uw < kUnroll; ++uw)
          wv[0][uw] = ld_w_v4_rm(wp[0] + (uw & 1) * ws1 + (uw >> 1) * wsr + (k0 + kUnroll) * 2);
        if constexpr (kDb) {
#pragma unroll
          for (int q = 0; q < kSwL; ++q)
            sfn[0][q] =
                __ldcs(sp[0] + ((k0 + kUnroll) * kSw / kUnroll + (kCoalSf ? 2 * q : q)) * 16);
        }
      }
    } else if constexpr (kDb) {
      if (has_next) load(k0 + kUnroll, wn, sfn);
    } else if constexpr (!kInPlace) {
      load(k0, wv, sfa);
    }

    const uint32_t u = seq + uint32_t(i), slot = u % kS;
    const char* xst = nullptr;
    uint32_t xrow_off = 0;
    if constexpr (!kA4) {
      mbar_wait(sm_u32(xg.full + slot), (u / kS) & 1);
      xst = xg.st + slot * (kT * kXPad);
    } else {
      mbar_wait(mbar_base + slot * 8u, (u / kS) & 1);
      xrow_off = st_base + slot * uint32_t(kT * kXPad) + uint32_t(g * kXPad + c * 32);
    }

    uint4 av_h[kA4 ? NT : 1];
    uint32_t asf_h[kA4 ? NT : 1][kNv ? 2 : 1];
    constexpr bool kHoistSfbA8 = !kA4 && (NT >= 4);
    uint32_t sfb_a8[kHoistSfbA8 ? NT : 1];
    uint32_t sa_cur[kCoalSf ? kNbPerWarp : 1];
#pragma unroll
    for (int u4 = 0; u4 < kUnroll; ++u4) {
      const int kc = k0 + u4;
      if constexpr (kRmShfl) {
        if constexpr (kRmShfl8) {
          if (u4 == 0) {
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) {
              swap_pair_u4(wv[j][0], wv[j][1], col >> 2);
              swap_pair_u4(wv[j][2], wv[j][3], col >> 2);
            }
          }
        }
        if ((u4 & 1) == 0) {
          const int hi = u4 >> 1;
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j) {
            wv[j][hi] = transpose4x4_u32(wv[j][hi], c);
            wv[j][2 + hi] = transpose4x4_u32(wv[j][2 + hi], c);
          }
        }
      }
      if constexpr (!kA4) {
        if ((u4 & 1) == 0) {
          if constexpr (kHoistSfbA8) {
#pragma unroll
            for (int s = 0; s < NT; ++s) sfb_a8[s] = xsrow[s][kc / 2];
          }
          if constexpr (kCoalSf) {
            const int s0 = g + (lane & 1) * 8;
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j)
              sa_cur[j] = __shfl_sync(0xffffffffu, sfa[j][0], s0 | ((u4 >> 1) << 4));
          }
        }
        if constexpr (NT == 4) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int step = kc * 2 + h;
            const uint16_t sel = uint16_t(step & 3);
            uint32_t b0[NT], b1[NT];
#pragma unroll
            for (int s = 0; s < NT; ++s) {
              const uint2 x2 = *reinterpret_cast<const uint2*>(xst + (s * kTile + g) * kXPad +
                                                               (c * 16 + u4 * 4 + h * 2) * 4);
              b0[s] = x2.x;
              b1[s] = x2.y;
            }
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) {
              const uint32_t sa = kCoalSf ? sa_cur[j] : sfa[j][u4 / 2];
              uint32_t wa[4];
              const int hi = u4 >> 1;
              const uint4 w0 = wv[j][hi], w1 = wv[j][2 + hi];
              const uint32_t d0 = (u4 & 1) ? (h ? w0.w : w0.z) : (h ? w0.y : w0.x);
              const uint32_t d1 = (u4 & 1) ? (h ? w1.w : w1.z) : (h ? w1.y : w1.x);
              expand(d0, wa[0], wa[2]);
              expand(d1, wa[1], wa[3]);
#pragma unroll
              for (int s = 0; s < NT; ++s)
                mma_w4a8(acc[j][s], wa, b0[s], b1[s], sa, sel, sfb_a8[s], sel);
            }
          }
        } else {
          uint4 xv[NT];
#pragma unroll
          for (int s = 0; s < NT; ++s)
            xv[s] = *reinterpret_cast<const uint4*>(xst + (s * kTile + g) * kXPad +
                                                    (c * 16 + u4 * 4) * 4);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int step = kc * 2 + h;
            const uint16_t sel = uint16_t(step & 3);
            uint32_t b0[NT], b1[NT];
            uint32_t sfb_h[kHoistSfbA8 ? 1 : NT];
#pragma unroll
            for (int s = 0; s < NT; ++s) {
              b0[s] = h ? xv[s].z : xv[s].x;
              b1[s] = h ? xv[s].w : xv[s].y;
              if constexpr (!kHoistSfbA8) sfb_h[s] = xsrow[s][kc / 2];
            }
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) {
              const uint32_t sa = kCoalSf ? sa_cur[j] : sfa[j][u4 / 2];
              uint32_t wa[4];
              if constexpr (kRmSmem == 16) {
                const int s_k32 = 2 * u4 + h;
                const uint32_t off = sw_sm + uint32_t(g * 128 + (s_k32 ^ g) * 16 + c * 4);
                expand(ld_smem_u32(off), wa[0], wa[2]);
                expand(ld_smem_u32(off + 1024u), wa[1], wa[3]);
              } else {
                const int hi = u4 >> 1;
                const uint4 w0 = wv[j][hi], w1 = wv[j][2 + hi];
                const uint32_t d0 = (u4 & 1) ? (h ? w0.w : w0.z) : (h ? w0.y : w0.x);
                const uint32_t d1 = (u4 & 1) ? (h ? w1.w : w1.z) : (h ? w1.y : w1.x);
                expand(d0, wa[0], wa[2]);
                expand(d1, wa[1], wa[3]);
              }
#pragma unroll
              for (int s = 0; s < NT; ++s) {
                const uint32_t sfb = kHoistSfbA8 ? sfb_a8[s] : sfb_h[s];
                mma_w4a8(acc[j][s], wa, b0[s], b1[s], sa, sel, sfb, sel);
              }
            }
          }
        }
      } else {
        if ((u4 & 1) == 0) {
          const int h2 = u4 >> 1;
#pragma unroll
          for (int s = 0; s < NT; ++s) {
            av_h[s] = ld_smem_v4(xrow_off + uint32_t(s * kTile * kXPad + h2 * 16));
            if constexpr (kNv) {
              const uint2 t = *reinterpret_cast<const uint2*>(xsrow[s] + k0 + u4);
              asf_h[s][0] = t.x;
              asf_h[s][1] = t.y;
            } else {
              asf_h[s][0] = xsrow[s][k0 / 2 + h2];
            }
          }
        }
        const uint16_t bid = uint16_t(kNv ? 0 : ((u4 & 1) << 1));
        uint32_t b0[NT], b1[NT];
#pragma unroll
        for (int s = 0; s < NT; ++s) {
          b0[s] = (u4 & 1) ? av_h[s].z : av_h[s].x;
          b1[s] = (u4 & 1) ? av_h[s].w : av_h[s].y;
        }
        if constexpr (kCoalSf) {
          if constexpr (kNv) {
            const int s0 = g + (lane & 1) * 8;
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j)
              sa_cur[j] = __shfl_sync(0xffffffffu, sfa[j][u4 >> 1], s0 | ((u4 & 1) << 4));
          } else if ((u4 & 1) == 0) {
            const int s0 = g + (lane & 1) * 8;
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j)
              sa_cur[j] = __shfl_sync(0xffffffffu, sfa[j][0], s0 | ((u4 >> 1) << 4));
          }
        }
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) {
          const uint32_t sa = kCoalSf ? sa_cur[j] : sfa[j][u4 / 2];
          uint4 wa;
          if constexpr (kRmSmem == 16) {
            const uint32_t o0 = sw_sm + uint32_t(g * 128 + ((2 * u4) ^ g) * 16 + c * 4);
            const uint32_t o1 = sw_sm + uint32_t(g * 128 + ((2 * u4 + 1) ^ g) * 16 + c * 4);
            wa = make_uint4(ld_smem_u32(o0), ld_smem_u32(o0 + 1024u), ld_smem_u32(o1),
                            ld_smem_u32(o1 + 1024u));
          } else {
            const int hi = u4 >> 1;
            const uint4 w0 = wv[j][hi], w1 = wv[j][2 + hi];
            wa = (u4 & 1) ? make_uint4(w0.z, w1.z, w0.w, w1.w) : make_uint4(w0.x, w1.x, w0.y, w1.y);
          }
#pragma unroll
          for (int s = 0; s < NT; ++s)
            mma_w4a4<kNv>(acc[j][s], wa, b0[s], b1[s], sa, kNv ? asf_h[s][u4 & 1] : asf_h[s][0],
                          bid);
        }
      }
      if constexpr (kInPlace) {
        if (has_next) {
          if constexpr (kRmShfl) {
            if (u4 & 1) {
              const int hi = u4 >> 1;
#pragma unroll
              for (int j = 0; j < kNbPerWarp; ++j) {
                const uint4* p0 = kRmShfl8 ? (wp[j] + hi * ws1 + (k0 + kUnroll) * 2)
                                           : (wp[j] + (k0 + kUnroll) * 2 + hi * 4);
                wv[j][hi] = ld_w_v4_rm(p0);
                wv[j][2 + hi] = ld_w_v4_rm(p0 + wsr);
              }
            }
          }
          if constexpr (kCoalSf) {
            if constexpr (kNv) {
              if (u4 & 1) {
                const int q = u4 >> 1;
#pragma unroll
                for (int j = 0; j < kNbPerWarp; ++j)
                  sfa[j][q] = __ldcs(sp[j] + ((k0 + kUnroll) + 2 * q) * 16);
              }
            } else if (u4 == 2) {
#pragma unroll
              for (int j = 0; j < kNbPerWarp; ++j)
                sfa[j][0] = __ldcs(sp[j] + ((k0 + kUnroll) / 2) * 16);
            }
          } else if (u4 & 1) {
            const int q = u4 / 2;
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) {
              if constexpr (NT <= 2)
                sfa[j][q] = __ldcs(sp[j] + ((k0 + kUnroll) / 2 + q) * 16);
              else
                sfa[j][q] = __ldg(sp[j] + ((k0 + kUnroll) / 2 + q) * 16);
            }
          }
        }
      }
    }
    __syncwarp();
    if constexpr (!kA4) {
      if (lane == 0)
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sm_u32(xg.empty + slot))
                     : "memory");
    } else {
      if (lane == 0)
        asm volatile(
            "mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(mbar_base + uint32_t(kS + slot) * 8u)
            : "memory");
    }
    if (i + kS - 1 < nst) issue(i + kS - 1);
    if constexpr (kDb) {
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        if constexpr (kRmSmem != 16) {
#pragma unroll
          for (int u4 = 0; u4 < kUnroll; ++u4) wv[j][u4] = wn[j][u4];
        }
#pragma unroll
        for (int q = 0; q < kSwL; ++q) sfa[j][q] = sfn[j][q];
      }
    }
  }
  if constexpr (!kA4)
    xg.seq = seq + uint32_t(nst);
  else if (threadIdx.x == 0)
    s_xseq = seq + uint32_t(nst);
}

// Warp GEMM entry point: delegates to item_gemm_ring when xstages(NT) > 0, else runs direct W4A4
// NT <= 2 with 16 KB XOR-swizzled SMEM weight transpose (zero register spills, 2 CTAs/SM).
template <int NT>
__device__ __forceinline__ void item_gemm(float (&acc)[kNbPerWarp][NT][4], const uint8_t* W,
                                          const uint32_t* WS, int nb0, int K,
                                          const uint32_t* const (&xrow)[NT],
                                          const uint32_t* const (&xsrow)[NT], int lane,
                                          const uint8_t* const* s_xrow, int ntok, uint32_t st_base,
                                          uint32_t mbar_base, uint32_t& s_xseq, XRing& xg) {
  if constexpr (xstages(NT) > 0) {
    item_gemm_ring<NT>(acc, W, WS, nb0, K, xrow, xsrow, lane, s_xrow, ntok, st_base, mbar_base,
                       s_xseq, xg);
    return;
  }
  // Direct W4A4 NT <= 2 path (xstages(NT) == 0, kRmSmem == 16).
  const int warp = threadIdx.x / 32, g = lane / 4, c = lane % 4;
  const int r = lane / 8, col = lane % 8;
  const int kch = K / 64, kw = K / kSfPer;
  const int ws1 = K / 32, wsr = 8 * (K / 32);
  constexpr bool kCoalSf = kA4;
  constexpr int kSw = kNv ? kUnroll : kUnroll / 2;
  constexpr int kSwL = kCoalSf ? kSw / 2 : kSw;
  constexpr bool kDb = (NT == 1);
  constexpr bool kInPlace = (!kDb && NT == 2);
  const uint4* wp[kNbPerWarp];
  const uint32_t* sp[kNbPerWarp];
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j) {
    wp[j] = reinterpret_cast<const uint4*>(W + ptrdiff_t((nb0 + j) * 16 + 2 * r) * (K / 2)) + col;
    sp[j] = WS + size_t(nb0 + j) * kw * 16 + (kCoalSf ? lane : g + (lane & 1) * 8);
    if constexpr (!kNv && NT == 2) {
      auto pin_u64 = [lane](uintptr_t v) -> uintptr_t {
        const uint32_t lo = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v), lane);
        const uint32_t hi = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v >> 32), lane);
        return (uintptr_t(hi) << 32) | lo;
      };
      wp[j] = reinterpret_cast<const uint4*>(pin_u64(reinterpret_cast<uintptr_t>(wp[j])));
      sp[j] = reinterpret_cast<const uint32_t*>(pin_u64(reinterpret_cast<uintptr_t>(sp[j])));
    }
  }
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
    for (int s = 0; s < NT; ++s) acc[j][s][0] = acc[j][s][1] = acc[j][s][2] = acc[j][s][3] = 0.f;

  uint4 wv[kNbPerWarp][kUnroll];
  uint32_t sfa[kNbPerWarp][kSwL], sfn[kNbPerWarp][kSwL];
  const uint32_t sw_sm = st_base + uint32_t(warp * (16 * 1024 / kWarps));
  const uint32_t sw_w0 = sw_sm + uint32_t((2 * r) * 128 + (col ^ (2 * r)) * 16);
  const uint32_t sw_w1 = sw_sm + uint32_t((2 * r + 1) * 128 + (col ^ (2 * r + 1)) * 16);

  auto load = [&](int k0, uint4(&w)[kNbPerWarp][kUnroll], uint32_t(&sf)[kNbPerWarp][kSwL]) {
#pragma unroll
    for (int u = 0; u < kUnroll; ++u)
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j)
        w[j][u] = ld_w_v4_rm(wp[j] + (u & 1) * ws1 + (u >> 1) * wsr + k0 * 2);
#pragma unroll
    for (int q = 0; q < kSwL; ++q)
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j)
        sf[j][q] = __ldcs(sp[j] + (k0 * kSw / kUnroll + 2 * q) * 16);
  };

  load(0, wv, sfa);
#pragma unroll 2
  for (int k0 = 0; k0 < kch; k0 += kUnroll) {
    const bool has_next = (k0 + kUnroll < kch);
    st_smem_v4(sw_w0, wv[0][0]);
    st_smem_v4(sw_w1, wv[0][1]);
    st_smem_v4(sw_w0 + 1024u, wv[0][2]);
    st_smem_v4(sw_w1 + 1024u, wv[0][3]);
    __syncwarp();
    if (has_next) {
#pragma unroll
      for (int uw = 0; uw < kUnroll; ++uw)
        wv[0][uw] = ld_w_v4_rm(wp[0] + (uw & 1) * ws1 + (uw >> 1) * wsr + (k0 + kUnroll) * 2);
      if constexpr (kDb) {
#pragma unroll
        for (int q = 0; q < kSwL; ++q)
          sfn[0][q] = __ldcs(sp[0] + ((k0 + kUnroll) * kSw / kUnroll + 2 * q) * 16);
      }
    }

    uint4 av[NT][2];
    uint32_t asf[NT][kSw];
#pragma unroll
    for (int s = 0; s < NT; ++s) {
      const uint4* x4 = reinterpret_cast<const uint4*>(xrow[s]) + (k0 / 4) * 8 + c * 2;
      av[s][0] = x4[0];
      av[s][1] = x4[1];
      if constexpr (kNv) {
        const uint4 t = *reinterpret_cast<const uint4*>(xsrow[s] + k0);
        asf[s][0] = t.x, asf[s][1] = t.y, asf[s][2 % kSw] = t.z, asf[s][3 % kSw] = t.w;
      } else {
        const uint2 t = *reinterpret_cast<const uint2*>(xsrow[s] + k0 / 2);
        asf[s][0] = t.x, asf[s][1 % kSw] = t.y;
      }
    }

    uint32_t sa_cur[kNbPerWarp];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const uint16_t bid = uint16_t(kNv ? 0 : ((u & 1) << 1));
      uint32_t b0[NT], b1[NT];
#pragma unroll
      for (int s = 0; s < NT; ++s) {
        const uint4& q = av[s][u >> 1];
        b0[s] = (u & 1) ? q.z : q.x;
        b1[s] = (u & 1) ? q.w : q.y;
      }
      if constexpr (kNv) {
        const int s0 = g + (lane & 1) * 8;
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j)
          sa_cur[j] = __shfl_sync(0xffffffffu, sfa[j][u >> 1], s0 | ((u & 1) << 4));
      } else if ((u & 1) == 0) {
        const int s0 = g + (lane & 1) * 8;
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j)
          sa_cur[j] = __shfl_sync(0xffffffffu, sfa[j][0], s0 | ((u >> 1) << 4));
      }
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        const uint32_t o0 = sw_sm + uint32_t(g * 128 + ((2 * u) ^ g) * 16 + c * 4);
        const uint32_t o1 = sw_sm + uint32_t(g * 128 + ((2 * u + 1) ^ g) * 16 + c * 4);
        const uint4 wa = make_uint4(ld_smem_u32(o0), ld_smem_u32(o0 + 1024u), ld_smem_u32(o1),
                                    ld_smem_u32(o1 + 1024u));
#pragma unroll
        for (int s = 0; s < NT; ++s)
          mma_w4a4<kNv>(acc[j][s], wa, b0[s], b1[s], sa_cur[j],
                        kNv ? asf[s][u] : asf[s][(u >> 1) % kSw], bid);
      }
      if constexpr (kInPlace) {
        if (has_next) {
          if constexpr (kNv) {
            if (u & 1) {
              const int q = u >> 1;
#pragma unroll
              for (int j = 0; j < kNbPerWarp; ++j)
                sfa[j][q] = __ldcs(sp[j] + ((k0 + kUnroll) + 2 * q) * 16);
            }
          } else if (u == 2) {
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j)
              sfa[j][0] = __ldcs(sp[j] + ((k0 + kUnroll) / 2) * 16);
          }
        }
      }
    }
    if (has_next) __syncwarp();
    if constexpr (kDb) {
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
        for (int q = 0; q < kSwL; ++q) sfa[j][q] = sfn[j][q];
    }
  }
}

template <int kTileN>
__host__ __device__ constexpr int ctas_per_sm() {
  return kTileN >= 64 ? 1 : 2;
}

// ---------------- Routing, Quantization, Map, Queue, Prefetch, P2P-Chunked & GIN Helpers
// ----------------

constexpr int kDispGroups = kA4 ? (kNv ? 512 : 256) : 256;

struct Map {
  uint16_t cnt[kMaxWorld][kMaxEl];     // routes from source w to local expert el
  uint16_t pk_off[kMaxWorld][kMaxEl];  // packed prefix offset of (w, el) within w's pool block
  int ne[kMaxEl];                      // total tokens routed to local expert el
  int tiles_prefix[kMaxEl + 1];        // exclusive prefix sum of tiles per expert
#if MEGAMOE_SM120_GIN_DEVICE
  uint32_t rx_gin_mask;    // bit w: sender w dispatched over GIN (and expects combine over GIN)
  uint32_t ch_mask;        // bit w: sender w dispatched in chunks (kSigChunk)
  uint32_t rx_nctx2_mask;  // bit w: sender w used nctx=2 for dispatch & combine
#endif
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
  uint16_t gin_prefix[kMaxEl + 1];  // exclusive prefix sum of GIN-token tiles per expert
  uint16_t p2p_prefix[kMaxEl + 1];  // exclusive prefix sum of pure-P2P tail tiles per expert
  int defer_p2p;                    // 1: schedule all GIN tiles before pure-P2P tail tiles
#endif
  int lag;    // FC1 lead tiles before first FC2
  int drain;  // drain cadence (0 = interleaved 1:1, >0 = drain)
};

#if MEGAMOE_SM120_GIN_DEVICE
__device__ __forceinline__ uint32_t rx_gin_mask_of(const Map& m) { return m.rx_gin_mask; }
__device__ __forceinline__ uint32_t rx_nctx2_mask_of(const Map& m) { return m.rx_nctx2_mask; }
__device__ __forceinline__ bool is_rx_gin(const Map& m, int w) { return (m.rx_gin_mask >> w) & 1u; }
__device__ __forceinline__ bool is_rx_ch(const Map& m, int w) { return (m.ch_mask >> w) & 1u; }
__device__ __forceinline__ int rx_gin_ctx(const Args& a, const Map& m, int peer) {
  const int nctx = ((m.rx_nctx2_mask >> peer) & 1u) ? 2 : a.gin.raw_nctx;
  return (a.rank + peer) % nctx;
}
#else
__device__ __forceinline__ constexpr uint32_t rx_gin_mask_of(const Map&) { return 0u; }
__device__ __forceinline__ constexpr uint32_t rx_nctx2_mask_of(const Map&) { return 0u; }
__device__ __forceinline__ constexpr bool is_rx_gin(const Map&, int) { return false; }
__device__ __forceinline__ constexpr bool is_rx_ch(const Map&, int) { return false; }
#endif

__device__ __forceinline__ int route_of(const Args& a, int u) {
  const int k = u % a.TOPK;
  const int64_t* ids = a.topk_ids + (u - k);
  const int64_t id = ids[k];
  bool keep = id >= 0 && id < int64_t(a.W) * a.EL;
  for (int j = 0; j < k; ++j) keep &= ids[j] != id;
  return keep ? int(id) : -1;
}
__device__ __forceinline__ int route(const Args& a, const int16_t* rt, int u) {
  return u < kRtRoutes ? int(rt[u]) : route_of(a, u);
}
__device__ __forceinline__ bool route_in(const Args& a, const int16_t* rt, int u, int lo, int hi) {
  if (u < kRtRoutes) return rt[u] >= lo && rt[u] < hi;
  const int64_t id = a.topk_ids[u];
  return id >= lo && id < hi && route_of(a, u) >= 0;
}
__device__ __forceinline__ void load_routes(const Args& a, int16_t* rt) {
  constexpr int kPer = kRtRoutes / (kWarps * 32);
  const int n = min(a.T * a.TOPK, kRtRoutes);
  const int64_t lim = int64_t(a.W) * a.EL;
#pragma unroll
  for (int p = 0; p < kPer; ++p) {
    const int u = int(threadIdx.x) + p * kWarps * 32;
    if (u < n) {
      const int64_t id = a.topk_ids[u];
      rt[u] = (id >= 0 && id < lim) ? int16_t(id) : int16_t(-1);
    }
  }
  __syncthreads();
  const int TOPK = a.TOPK;
  bool dup[kPer];
  int any_dup = 0;
#pragma unroll
  for (int p = 0; p < kPer; ++p) {
    dup[p] = false;
    const int u = int(threadIdx.x) + p * kWarps * 32;
    if (u < n) {
      const int16_t id = rt[u];
      if (id >= 0) {
        const int k = u % TOPK;
        const int base = u - k;
        for (int j = 0; j < k; ++j) dup[p] |= (rt[base + j] == id);
        if (dup[p]) any_dup = 1;
      }
    }
  }
  if (__syncthreads_or(any_dup)) {
#pragma unroll
    for (int p = 0; p < kPer; ++p) {
      if (dup[p]) rt[int(threadIdx.x) + p * kWarps * 32] = int16_t(-1);
    }
    __syncthreads();
  }
}

// Quantize one kSfVec group of floats into kQW 32-bit words + 1 scale byte.
// W4A8 rounding matches cake_staging.py::quantize_activations_k32 bit-for-bit.
__device__ __forceinline__ void quant_group(const float (&in)[kSfVec], float ginv,
                                            uint32_t (&q)[kQW], uint8_t& sc) {
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < kSfVec; ++j) amax = fmaxf(amax, fabsf(in[j]));
  if constexpr (!kA4) {
    const int bits = __float_as_int(__fdiv_rn(amax, 448.f));
    const int exp =
        max(0, min(254, ((bits >> 23) & 0xff) + (((bits & 0x7fffff) + 0x7fffff) >> 23)));
    const float inv = __int_as_float((254 - exp) << 23);
    sc = static_cast<uint8_t>(exp);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      q[2 * p] = cvt_e4m3x4(in[8 * p] * inv, in[8 * p + 2] * inv, in[8 * p + 4] * inv,
                            in[8 * p + 6] * inv);
      q[2 * p + 1] = cvt_e4m3x4(in[8 * p + 1] * inv, in[8 * p + 3] * inv, in[8 * p + 5] * inv,
                                in[8 * p + 7] * inv);
    }
  } else if constexpr (kNv) {
    const __nv_fp8_storage_t s8 =
        __nv_cvt_float_to_fp8(amax * (ginv * (1.f / 6.f)), __NV_SATFINITE, __NV_E4M3);
    const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
    const float inv = s > 0.f ? __fdividef(ginv, s) : 0.f;
    sc = static_cast<uint8_t>(s8);
    float v[kSfVec];
#pragma unroll
    for (int j = 0; j < kSfVec; ++j) v[j] = in[j] * inv;
#pragma unroll
    for (int p = 0; p < kQW; ++p) q[p] = cvt_e2m1x8(reinterpret_cast<const float(&)[8]>(v[8 * p]));
  } else {
    const unsigned ab = static_cast<unsigned>(__float_as_int(amax));
    const int e = max(-126, min(127, int((ab + 0x3fffffu) >> 23) - 129));
    const float inv = __int_as_float((127 - e) << 23);
    sc = static_cast<uint8_t>(e + 127);
    float v[kSfVec];
#pragma unroll
    for (int j = 0; j < kSfVec; ++j) v[j] = in[j] * inv;
#pragma unroll
    for (int p = 0; p < kQW; ++p) q[p] = cvt_e2m1x8(reinterpret_cast<const float(&)[8]>(v[8 * p]));
  }
}

// Store one group's kQW quantized words in the row-major GEMM's K256 aperm/MMA layout.
__device__ __forceinline__ void store_q_perm(uint8_t* s_q, int g, const uint32_t (&q)[kQW]) {
  if constexpr (!kA4) {
    uint32_t* d = reinterpret_cast<uint32_t*>(s_q) + (g / 8) * 64 + ((g % 8) / 2) * 4 + (g % 2) * 2;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      d[p * 16] = q[2 * p];
      d[p * 16 + 1] = q[2 * p + 1];
    }
  } else if constexpr (kNv) {
    const int u = g >> 1;
    uint32_t* d = reinterpret_cast<uint32_t*>(s_q) + (u / 8) * 32 + 2 * ((u / 2) % 4) + (u % 2) +
                  (g & 1) * 16;
    d[0] = q[0];
    d[8] = q[1];
  } else {
    uint32_t* d = reinterpret_cast<uint32_t*>(s_q) + (g / 8) * 32 + 2 * ((g / 2) % 4) + (g % 2);
#pragma unroll
    for (int p = 0; p < 4; ++p) d[8 * p] = q[p];
  }
}

// Quantize BF16 token row (when a.x_bf16 != nullptr) or repack pre-quantized MXFP8/FP4 row into
// SMEM (s_q, s_sc) in K256 aperm layout.
__device__ __forceinline__ void quant_or_repack_chunk(const Args& a, int t, int g0, int ng,
                                                      float ginv, uint8_t* s_q, uint8_t* s_sc) {
  if (a.x_bf16) {
    const __nv_bfloat16* xrow = a.x_bf16 + size_t(t) * a.H + size_t(g0) * kSfVec;
    for (int g = int(threadIdx.x); g < ng; g += blockDim.x) {
      const uint4* r4 = reinterpret_cast<const uint4*>(xrow + size_t(g) * kSfVec);
      float v[kSfVec];
#pragma unroll
      for (int c = 0; c < kSfVec / 8; ++c) {
        const uint4 u = r4[c];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 f = __bfloat1622float2(b2[p]);
          v[8 * c + 2 * p] = f.x;
          v[8 * c + 2 * p + 1] = f.y;
        }
      }
      uint32_t q[kQW];
      uint8_t sc;
      quant_group(v, ginv, q, sc);
      store_q_perm(s_q, g, q);
      s_sc[g] = sc;
    }
  } else {
    if constexpr (!kA4) {
      for (int g = int(threadIdx.x); g < ng; g += blockDim.x) {
        const int gg = g0 + g;
        const uint4* s4 = reinterpret_cast<const uint4*>(a.x + size_t(t) * a.H + size_t(gg) * 32);
        const uint4 v0 = s4[0], v1 = s4[1];
        const int kb = g / 8, u4 = (g % 8) / 2, hf = g % 2;
        uint2* d = reinterpret_cast<uint2*>(s_q) + kb * 32 + u4 * 2 + hf;
        d[0] = make_uint2(__byte_perm(v0.x, v0.y, 0x6420u), __byte_perm(v0.x, v0.y, 0x7531u));
        d[8] = make_uint2(__byte_perm(v0.z, v0.w, 0x6420u), __byte_perm(v0.z, v0.w, 0x7531u));
        d[16] = make_uint2(__byte_perm(v1.x, v1.y, 0x6420u), __byte_perm(v1.x, v1.y, 0x7531u));
        d[24] = make_uint2(__byte_perm(v1.z, v1.w, 0x6420u), __byte_perm(v1.z, v1.w, 0x7531u));
        s_sc[g] = a.x_sf[size_t(t) * (a.H / 32) + gg];
      }
    } else {
      const int XB = int(act_bytes(a.H)), XS = int(act_scale_bytes(a.H));
      const int n16 = ng * kSfVec / 32;
      const int base16 = g0 * kSfVec / 32;
      for (int u = int(threadIdx.x); u < n16; u += blockDim.x) {
        const int ch = u / 2, hf = u % 2;
        const uint4 v = reinterpret_cast<const uint4*>(a.x + size_t(t) * XB)[base16 + u];
        uint32_t* d = reinterpret_cast<uint32_t*>(s_q) + (ch / 4) * 32 + 2 * (ch % 4) + hf;
        d[0] = v.x;
        d[8] = v.y;
        d[16] = v.z;
        d[24] = v.w;
      }
      for (int g = int(threadIdx.x); g < ng; g += blockDim.x)
        s_sc[g] = a.x_sf[size_t(t) * XS + g0 + g];
    }
  }
}

// Queue order over the tiles (a tile = one expert's kTileN tokens; nblk1 FC1 items, nblk2 FC2
// items): FC1 of the first `lag` tiles, `drain` steps pairing one FC1 tile with two FC2 tiles to
// shrink the backlog to steady-state depth `lag - drain`, then steady 1:1 (FC1, FC2) steps, and
// the remaining `lag - drain` FC2 tiles.
__device__ __forceinline__ void item_decode(int item, int ntiles, int nblk1, int nblk2, int lag,
                                            int drain, bool& l1, int& tile_g, int& rb) {
  const int head = lag * nblk1, dper = nblk1 + 2 * nblk2, dend = head + drain * dper;
  const int per = nblk1 + nblk2, mend = dend + (ntiles - lag - drain) * per;
  if (item < head) {
    l1 = true, tile_g = item / nblk1, rb = item % nblk1;
  } else if (item < dend) {
    const int s = (item - head) / dper, r = (item - head) % dper;
    l1 = r < nblk1;
    tile_g = l1 ? lag + s : 2 * s + (r - nblk1) / nblk2;
    rb = l1 ? r : (r - nblk1) % nblk2;
  } else if (item < mend) {
    const int t = (item - dend) / per, r = (item - dend) % per;
    l1 = r < nblk1;
    tile_g = l1 ? lag + drain + t : 2 * drain + t;
    rb = l1 ? r : r - nblk1;
  } else {
    const int j = item - mend;
    l1 = false, tile_g = ntiles - (lag - drain) + j / nblk2, rb = j % nblk2;
  }
}

__device__ __forceinline__ int first_item(unsigned block, unsigned grid) {
  return int(grid - 1 - block);
}

__device__ __forceinline__ void decode_tile(const Map& m, int EL, int tile_g, int& el, int& tile) {
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
  if (m.defer_p2p) {
    const int gin_tot = int(m.gin_prefix[EL]);
    int lo = 0, hi = EL;
    if (tile_g < gin_tot) {
      while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (int(m.gin_prefix[mid]) <= tile_g)
          lo = mid;
        else
          hi = mid;
      }
      el = lo;
      tile = tile_g - int(m.gin_prefix[lo]);
    } else {
      const int pg = tile_g - gin_tot;
      while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (int(m.p2p_prefix[mid]) <= pg)
          lo = mid;
        else
          hi = mid;
      }
      el = lo;
      tile = (int(m.gin_prefix[lo + 1]) - int(m.gin_prefix[lo])) + (pg - int(m.p2p_prefix[lo]));
    }
    return;
  }
#endif
  int lo = 0, hi = EL;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (m.tiles_prefix[mid] <= tile_g)
      lo = mid;
    else
      hi = mid;
  }
  el = lo;
  tile = tile_g - m.tiles_prefix[lo];
}

// Order an expert's tokens GIN-peers-first (so NIC combine traffic starts early and local/P2P
// tokens sit in the tail tile) and cyclically shifted by `(rank + el + 1) % W` so all ranks spread
// puts uniformly without RoCE/PCIe incast.
__device__ __forceinline__ void token_src(const Args& a, const Map& m, int el, int j, int& w,
                                          int& i) {
  const int W = a.W, r0 = (a.rank + el + 1) % W;
  const uint32_t all = (W == 32) ? 0xffffffffu : ((1u << W) - 1u);
  const uint32_t gm = rx_gin_mask_of(m) & all;
  i = j;
  w = 0;
#pragma unroll 1
  for (int p = 0; p < 4; ++p) {
    const uint32_t m0 = p < 2 ? gm : (~gm & all);
    for (uint32_t b = m0 & ((p & 1) ? ((1u << r0) - 1u) : (~0u << r0)); b; b &= b - 1) {
      const int cand = __ffs(b) - 1;
      const int c = int(m.cnt[cand][el]);
      if (i < c) {
        w = cand;
        return;
      }
      i -= c;
    }
  }
}

__device__ __forceinline__ void prefetch_fc1_line(const Args& a, unsigned long long mask,
                                                  size_t per, size_t l) {
  const size_t lpe = per / 128;
  const int ki = int(l / lpe);
  unsigned long long rest = mask;
  for (int q = 0; q < ki; ++q) rest &= rest - 1;
  const int el = __ffsll(rest) - 1;
  const char* p = reinterpret_cast<const char*>(w13_of(a, el)) + (l % lpe) * 128;
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

// Early-stop L2 prefetch of locally known (and H34 extra) experts' FC1 weights on 1 CTA/SM free SMs
// while routes / NIC RTT are in flight. Stops immediately when kFlagRoute lands.
SM120_NOINLINE void prefetch_known_fc1(const Args& a, const int16_t* s_rt, int ndisp, int nfree,
                                       int epoch) {
  const int EL = a.EL, TOPK = a.TOPK;
  if (kPf0Bytes == 0 || EL > 64 || nfree <= 0) return;
  __shared__ unsigned long long s_known;
  __shared__ int s_stop;
  if (threadIdx.x == 0) s_known = 0;
  __syncthreads();
  const int nitems = a.T * TOPK;
  for (int u = int(threadIdx.x); u < nitems; u += blockDim.x) {
    const int e = route(a, s_rt, u);
    if (e >= 0 && e / EL == a.rank) atomicOr(&s_known, 1ull << (e % EL));
  }
  __syncthreads();
  const unsigned long long known = s_known;
  const int nk = __popcll(known);
  const size_t per = a.l1_stride;
  int* ctr = a.ctr;
#if MEGAMOE_SM120_GIN_DEVICE
  const bool wait_pf = (a.gin.flags & kNicWaitPf) != 0;
  // During the free NIC RTT (kCtrPfGo -> route-ok), when expected tokens/expert e = T*TOPK/EL is
  // in [0.5, 8.0] (or T == 0), warm locally known experts first and fill the remaining kPf0Bytes
  // budget across remaining EL experts.
  const bool pf_all =
      wait_pf && EL <= 64 && (a.T == 0 || (2 * a.T * TOPK >= EL && a.T * TOPK <= 8 * EL));
  const unsigned long long all_mask = (EL >= 64) ? ~0ull : ((1ull << EL) - 1ull);
  const unsigned long long extra = pf_all ? (all_mask & ~known) : 0ull;
  const int ne = __popcll(extra);
  if (nk + ne <= 0) return;
  const size_t max_lines = kPf0Bytes / 128;
  const size_t lines0 = min(max_lines, (per * nk) / 128);
  const size_t lines1 = min(max_lines - lines0, (per * ne) / 128);
  if (wait_pf) {
    if (threadIdx.x == 0) {
      const uint64_t tw0 = gtime();
      int go = 0;
      while (true) {
        if (epoch_ge(ld_acquire_gpu(ctr + kCtrFlag + kFlagRoute), epoch) ||
            *reinterpret_cast<volatile int*>(ctr + kCtrErr) != 0 || gtime() - tw0 > kSpinNs)
          break;
        if (epoch_ge(ld_acquire_gpu(ctr + kCtrPfGo), epoch)) {
          go = 1;
          break;
        }
        __nanosleep(64);
      }
      s_stop = go ? 0 : 1;
    }
    __syncthreads();
    if (s_stop) return;
  } else {
    if (threadIdx.x == 0) s_stop = 0;
    __syncthreads();
  }
  const size_t stride = size_t(nfree) * blockDim.x;
  for (int pass = 0; pass < 2; ++pass) {
    const unsigned long long mask = pass == 0 ? known : extra;
    const size_t lines = pass == 0 ? lines0 : lines1;
    if (lines == 0) continue;
    for (size_t l0 = 0; l0 < lines; l0 += stride) {
      if (threadIdx.x == 0)
        s_stop = (epoch_ge(ld_acquire_gpu(ctr + kCtrFlag + kFlagRoute), epoch) ||
                  *reinterpret_cast<volatile int*>(ctr + kCtrErr) != 0);
      __syncthreads();
      if (s_stop) return;
      const size_t l = l0 + size_t(int(blockIdx.x) - ndisp) * blockDim.x + threadIdx.x;
      if (l < lines) prefetch_fc1_line(a, mask, per, l);
    }
  }
#else
  if (nk <= 0) return;
  const size_t lines = min(kPf0Bytes, per * nk) / 128;
  const size_t stride = size_t(nfree) * blockDim.x;
  for (size_t l0 = 0; l0 < lines; l0 += stride) {
    if (threadIdx.x == 0)
      s_stop = (epoch_ge(ld_acquire_gpu(ctr + kCtrFlag + kFlagRoute), epoch) ||
                *reinterpret_cast<volatile int*>(ctr + kCtrErr) != 0);
    __syncthreads();
    if (s_stop) break;
    const size_t l = l0 + size_t(int(blockIdx.x) - ndisp) * blockDim.x + threadIdx.x;
    if (l < lines) prefetch_fc1_line(a, known, per, l);
  }
#endif
}

// Prefetch this CTA's static first work item's weights & scales into L2 right after map build.
template <int NT>
SM120_NOINLINE void prefetch_first_item(const Args& a, const Map& m, int epoch, bool p2p_ch,
                                        int npush, int nqcta) {
  if (blockIdx.x == gridDim.x - 1) return;
  const int H = a.H, I = a.I, EL = a.EL;
  const int nblk1 = 2 * I / kRowsPerItem, nblk2 = H / kRowsPerItem;
  const int ntiles = m.tiles_prefix[EL];
  const int item = first_item(blockIdx.x, gridDim.x);
  const int pf_cap = int(kFirstPfBytes / (size_t(kRowsPerItem) * H / 2));
  const int p2p_pf_cap = int((size_t(48) << 20) / (size_t(kRowsPerItem) * H / 2));
  const int p2p_nc = p2p_nchunks(a.T, a.TOPK, EL, I);
  const bool p2p_wb = p2p_ch && (80ll * a.T * a.TOPK * (1 + 2 * kXB) <= 3ll * kXB * EL * I);
  const bool p2p_pf_break = true;
  if (p2p_ch && (int(blockIdx.x) < npush || (NT >= 8 && !p2p_wb))) return;
  if (item >= ntiles * (nblk1 + nblk2)) return;
  if (p2p_ch && item >= p2p_pf_cap) return;
  if ((a.gin.flags & kNicWaitPf) && item >= pf_cap) return;
  bool l1;
  int tile_g, rb;
  item_decode(item, ntiles, nblk1, nblk2, m.lag, m.drain, l1, tile_g, rb);
  int el, tile_unused;
  decode_tile(m, EL, tile_g, el, tile_unused);
  if (p2p_ch && (!l1 || el >= p2p_chunk_first(1, EL, p2p_nc))) return;
  if (p2p_ch) {
    if (threadIdx.x == 0) {
      const uint64_t t0 = gtime();
      while (ld_acquire_gpu(a.ctr + kCtrQuant) < nqcta && gtime() - t0 < kSpinNs) __nanosleep(32);
    }
    __syncthreads();
  }
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int K = l1 ? H : I;
  const int nb0 = (rb * kRowsPerItem) / 16 + warp * kNbPerWarp;
  const char* wb =
      reinterpret_cast<const char*>(l1 ? w13_of(a, el) : w2_of(a, el)) + size_t(nb0) * 16 * (K / 2);
  const char* sb = reinterpret_cast<const char*>((l1 ? ws13_of(a, el) : ws2_of(a, el)) +
                                                 size_t(nb0) * (K / kSfPer) * 16);
  const bool pf_break = p2p_ch && p2p_pf_break;
  for (int off = lane * 128; off < kNbPerWarp * 16 * (K / 2); off += 32 * 128) {
    if (pf_break && epoch_ge(ld_acquire_gpu(a.ctr + kCtrFlag + kFlagRows), epoch)) break;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(wb + off));
  }
  for (int off = lane * 128; off < kNbPerWarp * (K / kSfPer) * 64; off += 32 * 128) {
    if (pf_break && epoch_ge(ld_acquire_gpu(a.ctr + kCtrFlag + kFlagRows), epoch)) break;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(sb + off));
  }
}

template <bool kWaitRdy>
__device__ __forceinline__ void prefetch_wait_pass(const void* wptr, size_t per, int EL,
                                                   const int* ne, int* ctr, int epoch, int pf_id,
                                                   size_t stride, size_t budget_lines,
                                                   size_t& done_lines, bool& stop, int& s_stop,
                                                   bool wait_rdy) {
  const size_t per_lines = per / 128;
  for (int el = 0; el < EL && !stop && done_lines < budget_lines; ++el) {
    if (ne[el] <= 0) continue;
    const char* base = reinterpret_cast<const char*>(wptr) + size_t(el) * per;
    const size_t lim = min(per_lines, budget_lines - done_lines);
    for (size_t l0 = 0; l0 < lim; l0 += stride) {
      if (threadIdx.x == 0) {
        const bool rows_done = epoch_ge(ld_acquire_gpu(ctr + kCtrFlag + kFlagRows), epoch);
        const bool rdy_done = !kWaitRdy || !wait_rdy || ld_acquire_gpu(ctr + kCtrRdy) >= 1;
        s_stop = ((rows_done && rdy_done) || *reinterpret_cast<volatile int*>(ctr + kCtrErr) != 0);
      }
      __syncthreads();
      if (s_stop) {
        stop = true;
        break;
      }
      const size_t l = l0 + size_t(pf_id) * blockDim.x + threadIdx.x;
      if (l < lim) asm volatile("prefetch.global.L2 [%0];" ::"l"(base + l * 128));
    }
    done_lines += lim;
  }
}

// Wait-window early-stop L2 prefetch on the top `nsm_pf` non-poller CTAs while the poller waits on
// GIN/P2P dispatch rows (capped to kWaitPfBytes and chunk-0 experts under gated GIN).
SM120_NOINLINE void prefetch_wait_fc1(const Args& a, const Map& m, int epoch, int nsm_pf,
                                      bool pf_w2, bool gate_gin) {
  __shared__ int s_stop;
  int* ctr = a.ctr;
  const int pf_id = int(gridDim.x) - 2 - int(blockIdx.x);
  const size_t per1 = a.l1_stride;
  const size_t per2 = a.l2_stride;
  const size_t budget_lines = kWaitPfBytes / 128;
  const size_t stride = size_t(nsm_pf) * blockDim.x;
  size_t done_lines = 0;
  bool stop = false;
#if MEGAMOE_SM120_GIN_DEVICE
  const bool wait_rdy = gate_gin && m.tiles_prefix[a.EL] > 0 && (m.ch_mask != 0u);
  const int el_lim = wait_rdy ? chunk_first(1, a.EL) : a.EL;
  prefetch_wait_pass<true>(a.l1, per1, el_lim, m.ne, ctr, epoch, pf_id, stride, budget_lines,
                           done_lines, stop, s_stop, wait_rdy);
  if (pf_w2 && !stop && done_lines < budget_lines)
    prefetch_wait_pass<true>(a.l2, per2, el_lim, m.ne, ctr, epoch, pf_id, stride, budget_lines,
                             done_lines, stop, s_stop, wait_rdy);
#else
  (void)pf_w2;
  (void)gate_gin;
  prefetch_wait_pass<false>(a.l1, per1, a.EL, m.ne, ctr, epoch, pf_id, stride, budget_lines,
                            done_lines, stop, s_stop, false);
  if (!stop && done_lines < budget_lines)
    prefetch_wait_pass<false>(a.l2, per2, a.EL, m.ne, ctr, epoch, pf_id, stride, budget_lines,
                              done_lines, stop, s_stop, false);
#endif
}

// Single-poller peer wait: last CTA polls all peers in warp 0 (one lane per rank) and publishes
// `epoch` on `ctr[kCtrFlag + kind]`. Uses symmetric pair context for GIN peers (1 read per peer).
template <class Target>
__device__ __forceinline__ bool wait_peers(const Args& a, const int* flags, int epoch, int kind,
                                           int sig, int err, uint32_t gin_mask, uint32_t nctx2_mask,
                                           int default_nctx, Target target, bool pre_ok = true) {
  int* local = a.ctr + kCtrFlag + kind;
  if (blockIdx.x != gridDim.x - 1) {
    if (threadIdx.x != 0) return true;
    return wait_ge(local, epoch, false) && ld_acquire_gpu(a.ctr + kCtrErr) == 0;
  }
  if (threadIdx.x >= 32) return true;
  const int w = threadIdx.x;
  bool ok = pre_ok;
  if (ok && w < a.W) {
#if MEGAMOE_SM120_GIN_DEVICE
    if ((gin_mask >> w) & 1u) {
      const int nctx = ((nctx2_mask >> w) & 1u) ? 2 : default_nctx;
      ok = gin_wait(a, sig + w, w, target(w), (a.rank + w) % nctx);
    } else
#else
    (void)gin_mask;
    (void)nctx2_mask;
    (void)default_nctx;
#endif
      ok = wait_ge(flags + w, epoch, true);
  }
  ok = __all_sync(0xffffffffu, ok);
  __syncwarp();
  if (threadIdx.x == 0) {
    if (!ok) atomicExch(a.ctr + kCtrErr, err);
    st_release_gpu(local, epoch);
  }
  return ok;
}

#if !FLASHINFER_MEGAMOE_SM120_GIN
// Pure-P2P chunked dispatch helpers: CTAs W..W+nqcta-1 quantize/repack local tokens into qbuf;
// CTAs 0..W-1 push 256B-aligned coalesced PCIe bursts to each peer in p2p_nchunks chunks.
SM120_NOINLINE void p2p_quant_tokens(const Args& a, float ginv1, int q_id, int nqcta, uint8_t* s_q,
                                     uint8_t* s_sc) {
  const int H = a.H, XB = int(act_bytes(H));
  const int ng = H / kSfVec;
  const size_t rx = pool_row_bytes(H);
  for (int t = q_id; t < a.T; t += nqcta) {
    for (int g0 = 0; g0 < ng; g0 += kDispGroups) {
      const int cg = min(kDispGroups, ng - g0);
      quant_or_repack_chunk(a, t, g0, cg, ginv1, s_q, s_sc);
      __syncthreads();
      const int nq = cg * kSfVec / kXB / 16, nsc = (cg + 15) / 16, per = nq + nsc;
      const int oq = g0 * kSfVec / kXB / 16, os = g0 / 16;
      uint8_t* qb = a.qbuf + size_t(t) * rx;
      uint8_t* qbs = qb + XB;
      for (int q = int(threadIdx.x); q < per; q += blockDim.x) {
        if (q < nq)
          reinterpret_cast<uint4*>(qb)[oq + q] = reinterpret_cast<const uint4*>(s_q)[q];
        else
          reinterpret_cast<uint4*>(qbs)[os + q - nq] = reinterpret_cast<const uint4*>(s_sc)[q - nq];
      }
      __syncthreads();
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomic_inc_acq_rel_gpu(a.ctr + kCtrQuant);
}

// Static helpers for p2p_push_peer (avoid [&] lambdas capturing const Args& a -> 0 stack bloat).
// Aligns remote st.global.wt.v4 writes to 256 B (16 uint4s = PCIe MPS) so half-warps never
// straddle 128/256 B TLP boundaries when RX % 128 != 0 or chunk offsets are unaligned.
__device__ __forceinline__ void p2p_emit_batch(uint8_t* pool_d, const uint8_t* qbuf, size_t rx,
                                               int row_q4, int nq4, bool rem, int p0, int n,
                                               const uint16_t* src_ptr) {
  uint4* dst_base = reinterpret_cast<uint4*>(pool_d + size_t(p0) * rx);
  const int total_q = n * row_q4;
  const int dj = int(blockDim.x) / row_q4;
  const int dq = int(blockDim.x) - dj * row_q4;
  const int align_q = rem ? int((reinterpret_cast<uintptr_t>(dst_base) >> 4) & 15) : 0;
  const int i0 = int(threadIdx.x) - align_q;
  const int i_init = i0 >= 0 ? i0 : (i0 + int(blockDim.x));
  int j = i_init / row_q4;
  int q = i_init - j * row_q4;
  for (int i = i0; i < total_q; i += blockDim.x) {
    if (i >= 0) {
      const int tk = int(src_ptr[j]);
      uint4 v;
      if (q < nq4) {
        v = reinterpret_cast<const uint4*>(qbuf + size_t(tk >> 3) * rx)[q];
      } else {
        v = make_uint4(static_cast<uint32_t>(tk), 0u, 0u, 0u);
      }
      st_p2p_v4(dst_base + i, v, rem);
      j += dj;
      q += dq;
      if (q >= row_q4) {
        q -= row_q4;
        ++j;
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void p2p_stream_range(const Args& a, const int16_t* s_rt,
                                                 uint8_t* pool_d, const int* s_pk, int* s_cur,
                                                 uint16_t* s_src, int kBatch, bool all_in_smem,
                                                 int e_lo, int ntot, int pk0, int pk1, int el0,
                                                 int el1, size_t rx, int row_q4, int nq4,
                                                 bool rem) {
  if (all_in_smem) {
    p2p_emit_batch(pool_d, a.qbuf, rx, row_q4, nq4, rem, pk0, pk1 - pk0, s_src + pk0);
    return;
  }
  const int TOPK = a.TOPK;
  int eb0 = el0;
  while (eb0 < el1) {
    if (s_pk[eb0 + 1] == s_pk[eb0]) {
      ++eb0;
      continue;
    }
    if (s_pk[eb0 + 1] - s_pk[eb0] > kBatch) {
      int cur_pk = s_pk[eb0];
      const int target_e = e_lo + eb0;
      for (int u0 = 0; u0 < ntot; u0 += kBatch) {
        if (threadIdx.x == 0) s_cur[0] = 0;
        __syncthreads();
        const int u1 = min(ntot, u0 + kBatch);
        for (int u = u0 + int(threadIdx.x); u < u1; u += blockDim.x) {
          if (route(a, s_rt, u) == target_e) {
            const int idx = atomicAdd(&s_cur[0], 1);
            s_src[idx] = static_cast<uint16_t>(((u / TOPK) << 3) | (u % TOPK));
          }
        }
        __syncthreads();
        const int cnt = s_cur[0];
        if (cnt > 0) {
          p2p_emit_batch(pool_d, a.qbuf, rx, row_q4, nq4, rem, cur_pk, cnt, s_src);
          cur_pk += cnt;
        }
      }
      ++eb0;
      continue;
    }
    int eb1 = eb0 + 1;
    while (eb1 < el1 && s_pk[eb1 + 1] - s_pk[eb0] <= kBatch) ++eb1;
    const int p0 = s_pk[eb0], p1 = s_pk[eb1];
    if (p1 > p0) {
      for (int e = eb0 + int(threadIdx.x); e < eb1; e += blockDim.x) s_cur[e] = s_pk[e];
      __syncthreads();
      for (int u = int(threadIdx.x); u < ntot; u += blockDim.x) {
        const int e = route(a, s_rt, u);
        if (e >= e_lo + eb0 && e < e_lo + eb1) {
          const int pk = atomicAdd(&s_cur[e - e_lo], 1);
          s_src[pk - p0] = static_cast<uint16_t>(((u / TOPK) << 3) | (u % TOPK));
        }
      }
      __syncthreads();
      p2p_emit_batch(pool_d, a.qbuf, rx, row_q4, nq4, rem, p0, p1 - p0, s_src);
    }
    eb0 = eb1;
  }
}

SM120_NOINLINE void p2p_push_peer(const Args& a, const int16_t* s_rt, int d, int sub, int nsub,
                                  int nqcta, int epoch, float* s_dyn) {
  if (d == a.rank && sub != 0) return;
  const int W = a.W, H = a.H, EL = a.EL, TOPK = a.TOPK, TCAP = a.TCAP;
  const int PS = pool_slots(TCAP, TOPK, EL);
  const int XB = int(act_bytes(H));
  const size_t rx = pool_row_bytes(H);
  const int row_q4 = int(rx / 16);
  const int nq4 = (XB + int(sf_rx(H))) / 16;  // == row_q4 - 1
  const int ntot = a.T * TOPK, e_lo = d * EL, e_hi = e_lo + EL;
  int* s_pk = reinterpret_cast<int*>(s_dyn);                      // [EL + 1] <= 257 ints = 1028 B
  int* s_cur = s_pk + (kMaxEl + 4);                               // [EL] <= 256 ints = 1024 B
  uint16_t* s_src = reinterpret_cast<uint16_t*>(s_cur + kMaxEl);  // 5120 uint16 = 10 KB (< 16 KB)
  constexpr int kBatch = 5120;
  for (int e = int(threadIdx.x); e <= EL; e += blockDim.x) s_pk[e] = 0;
  __syncthreads();
  for (int u = int(threadIdx.x); u < ntot; u += blockDim.x) {
    const int e = route(a, s_rt, u);
    if (e >= e_lo && e < e_hi) atomicAdd(&s_pk[e - e_lo + 1], 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int sum = 0;
    for (int e = 1; e <= EL; ++e) {
      sum += s_pk[e];
      s_pk[e] = sum;
    }
  }
  __syncthreads();
  const int total_rows = s_pk[EL];
  const bool all_in_smem = (total_rows <= kBatch);
  if (all_in_smem && total_rows > 0) {
    for (int e = int(threadIdx.x); e < EL; e += blockDim.x) s_cur[e] = s_pk[e];
    __syncthreads();
    for (int u = int(threadIdx.x); u < ntot; u += blockDim.x) {
      const int e = route(a, s_rt, u);
      if (e >= e_lo && e < e_hi) {
        const int pk = atomicAdd(&s_cur[e - e_lo], 1);
        s_src[pk] = static_cast<uint16_t>(((u / TOPK) << 3) | (u % TOPK));
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const uint64_t t0 = gtime();
    while (ld_acquire_gpu(a.ctr + kCtrQuant) < nqcta && gtime() - t0 < kSpinNs) __nanosleep(32);
  }
  __syncthreads();
  const bool rem = (d != a.rank);
  uint8_t* pool_d = a.peers.pool[d] + size_t(a.rank) * PS * rx;
  const int nc = p2p_nchunks(a.T, TOPK, EL, a.I);
  if (!rem) {
    const int el1 = p2p_chunk_first(1, EL, nc);
    const int pk1 = s_pk[el1];
    if (pk1 > 0) {
      p2p_stream_range(a, s_rt, pool_d, s_pk, s_cur, s_src, kBatch, all_in_smem, e_lo, ntot, 0, pk1,
                       0, el1, rx, row_q4, nq4, false);
      __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) st_release_gpu(a.peers.recv_flag[d] + a.rank, epoch);
    if (total_rows > pk1) {
      p2p_stream_range(a, s_rt, pool_d, s_pk, s_cur, s_src, kBatch, all_in_smem, e_lo, ntot, pk1,
                       total_rows, el1, EL, rx, row_q4, nq4, false);
      __threadfence();
    }
    __syncthreads();
    if (int(threadIdx.x) >= 1 && int(threadIdx.x) < nc)
      st_release_gpu(a.peers.recv_flag[d] + int(threadIdx.x) * W + a.rank, epoch);
    return;
  }
  for (int c = 0; c < nc; ++c) {
    const int el0 = p2p_chunk_first(c, EL, nc), el1 = p2p_chunk_first(c + 1, EL, nc);
    int e0 = el0, e1 = el1;
    if (nsub > 1) {
      const int e_mid = (el0 + el1) >> 1;
      e0 = sub == 0 ? el0 : e_mid;
      e1 = sub == 0 ? e_mid : el1;
    }
    const int pk0 = s_pk[e0], pk1 = s_pk[e1];
    if (pk1 > pk0) {
      p2p_stream_range(a, s_rt, pool_d, s_pk, s_cur, s_src, kBatch, all_in_smem, e_lo, ntot, pk0,
                       pk1, e0, e1, rx, row_q4, nq4, true);
      __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int* sub_ctr = a.ctr + kCtrP2pSub + d * kMaxP2pChunks + c;
      if (nsub == 1 || atomicAdd(sub_ctr, 1) == nsub - 1) {
        if (nsub > 1) *sub_ctr = 0;
        st_release_sys(a.peers.recv_flag[d] + c * W + a.rank, epoch);
      }
    }
  }
}

// Wait until all peers have landed chunk covering expert `el` (uneven-T safe via per-sender nc).
SM120_NOINLINE int wait_p2p_chunk(const Args& a, const int* s_nc, int target_el, int epoch,
                                  int lane) {
  int* ctr = a.ctr;
  const int W = a.W, EL = a.EL;
  const uint64_t t0 = gtime();
  const int my_nc = lane < W ? s_nc[lane] : 1;
  int req_c = 0;
  if (lane < W && my_nc > 1) {
    while (req_c + 1 < my_nc && p2p_chunk_first(req_c + 1, EL, my_nc) <= target_el) ++req_c;
  }
  while (true) {
    const int r = __shfl_sync(0xffffffffu, lane == 0 ? ld_acquire_gpu(ctr + kCtrRdy) : 0, 0);
    if (r > target_el) return r;
    if (__shfl_sync(0xffffffffu, lane == 0 ? ld_acquire_gpu(ctr + kCtrErr) : 0, 0) != 0 ||
        gtime() - t0 > kSpinNs)
      return -1;
    if (!__shfl_sync(0xffffffffu, lane == 0 ? atomicCAS(ctr + kCtrRdyLock, 0, 1) == 0 : 0, 0)) {
      __nanosleep(64);
      continue;
    }
    int covered = EL;
    if (lane < W && my_nc > 1) {
      int c_ok = 1;  // chunk 0 already landed via kFlagRows
      while (c_ok < my_nc &&
             epoch_ge(ld_acquire_sys(a.peers.recv_flag[a.rank] + c_ok * W + lane), epoch))
        ++c_ok;
      covered = p2p_chunk_first(c_ok, EL, my_nc);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) covered = min(covered, __shfl_xor_sync(0xffffffffu, covered, o));
    __threadfence();
    if (lane == 0) {
      if (covered > r) {
        __threadfence();
        atomicMax(ctr + kCtrRdy, covered);
      }
      atomicExch(ctr + kCtrRdyLock, 0);
    }
    if (covered > target_el) return covered;
    __nanosleep(32);
  }
  (void)req_c;
}
#endif

// Route exchange CTA: counts this rank's routes per (dst, el), publishes to P2P peers'
// double-buffered route region or stages into double-buffered `a.gin.stage_route`, stores per-dst
// total routes in `a.ctr[kCtrNcopy + d]`, and signals peers.
SM120_NOINLINE void route_cta(const Args& a, const int16_t* s_rt, float* s_dyn, int rhalf,
                              int epoch, int my_nc) {
  const int W = a.W, EL = a.EL, TOPK = a.TOPK;
  int* rcnt = reinterpret_cast<int*>(s_dyn);  // [W * EL] <= 2048 ints = 8 KB
  for (int u = int(threadIdx.x); u < W * EL; u += blockDim.x) rcnt[u] = 0;
  __syncthreads();
  const int nitems = a.T * TOPK;
  for (int u = int(threadIdx.x); u < nitems; u += blockDim.x) {
    const int e = route(a, s_rt, u);
    if (e < 0) continue;
    atomicAdd(&rcnt[(e / EL) * EL + (e % EL)], 1);
  }
  __syncthreads();
  if (int(threadIdx.x) < W) {
    const int d = int(threadIdx.x);
    int n = 0;
    for (int el = 0; el < EL; ++el) n += rcnt[d * EL + el];
    a.ctr[kCtrNcopy + d] = n;
#if MEGAMOE_SM120_GIN_DEVICE
    if (is_gin(a, d)) {
      uint32_t bits = kRouteBitAllGin;
      if (n > 0 && chunked(n, W, a.chunk_rows)) bits |= kRouteBitChunked;
      if (a.gin.nctx == 2) bits |= kRouteBitNctx2;
      rcnt[d * EL] |= static_cast<int>(bits);
    }
#endif
  }
#if MEGAMOE_SM120_GIN_DEVICE
  __syncthreads();
#endif
  if ((EL & 3) == 0 && (rhalf & 3) == 0) {
    const int el4 = EL >> 2;
    for (int u = int(threadIdx.x); u < W * el4; u += blockDim.x) {
      const int dst = u / el4, e0 = (u % el4) << 2;
      const uint4 v = make_uint4(static_cast<uint32_t>(rcnt[dst * EL + e0]),
                                 static_cast<uint32_t>(rcnt[dst * EL + e0 + 1]),
                                 static_cast<uint32_t>(rcnt[dst * EL + e0 + 2]),
                                 static_cast<uint32_t>(rcnt[dst * EL + e0 + 3]));
#if MEGAMOE_SM120_GIN_DEVICE
      if (is_gin(a, dst)) *reinterpret_cast<uint4*>(a.gin.stage_route + rhalf + dst * EL + e0) = v;
      if (is_base_gin(a, dst)) continue;
#endif
      *reinterpret_cast<uint4*>(a.peers.route[dst] + rhalf + a.rank * EL + e0) = v;
    }
  } else {
    for (int u = int(threadIdx.x); u < W * EL; u += blockDim.x) {
      const int dst = u / EL, el = u % EL;
      const int val = rcnt[u];
#if MEGAMOE_SM120_GIN_DEVICE
      if (is_gin(a, dst)) a.gin.stage_route[rhalf + u] = val;
      if (is_base_gin(a, dst)) continue;
#endif
      a.peers.route[dst][rhalf + a.rank * EL + el] = val;
    }
  }
#if !FLASHINFER_MEGAMOE_SM120_GIN
  if (int(threadIdx.x) < W) a.peers.route[threadIdx.x][rhalf + W * EL + a.rank] = my_nc;
#else
  (void)my_nc;
#endif
  __threadfence_system();
  __syncthreads();
#if MEGAMOE_SM120_GIN_DEVICE
  const bool mw = (a.gin.base_mask != 0) && (__popc(a.gin.base_mask) <= a.gin.base_nctx);
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  if (mw ? (lane == 0) : (int(threadIdx.x) < W)) {
    const int start = mw ? warp : int(threadIdx.x);
    const int step = mw ? kWarps : W;
#pragma unroll 1
    for (int idx = start; idx < W; idx += step) {
      const int dst = (a.rank + 1 + idx) % W;
      if (is_base_gin(a, dst))
        gin_put<false>(a, dst, a.gin.off_route + size_t(rhalf + a.rank * EL) * sizeof(int),
                       a.gin.off_stage_route + size_t(rhalf + dst * EL) * sizeof(int),
                       size_t(EL) * sizeof(int), kSigRoute + a.rank, 1, gin_pair_ctx_base(a, dst));
      else
        st_release_sys(a.peers.route_flag[dst] + a.rank, epoch);
    }
  }
  if (mw) __syncthreads();
#else
  if (int(threadIdx.x) < W) {
    const int dst = (a.rank + 1 + int(threadIdx.x)) % W;
    st_release_sys(a.peers.route_flag[dst] + a.rank, epoch);
  }
#endif
}

#if MEGAMOE_SM120_GIN_DEVICE
__device__ __forceinline__ int gin_chunk_rows_stage(const Args& a, int rhalf, int d, int c) {
  const int* sr = a.gin.stage_route + rhalf + d * a.EL;
  int rows = 0;
  for (int el = chunk_first(c, a.EL); el < chunk_first(c + 1, a.EL); ++el)
    rows += (__ldcg(sr + el) & static_cast<int>(kRouteCntMask));
  return rows;
}

// Multi-warp GIN dispatch sender (1 warp per peer when nic_peers <= nctx).
// Unified tight packed pool: both unchunked and chunked puts land directly in peer's `pool`.
SM120_NOINLINE void send_gin_rows_mw(const Args& a, int rhalf) {
  const int W = a.W, H = a.H, EL = a.EL, TOPK = a.TOPK, TCAP = a.TCAP;
  const size_t RX = pool_row_bytes(H);
  const int PS = pool_slots(TCAP, TOPK, EL);
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  if (lane != 0) return;
  constexpr int kMaxPerWarp = (kMaxWorld + kWarps - 1) / kWarps;
  int p_off[kMaxPerWarp];
  bool any_ch = false;
  for (int k = 0; warp + k * kWarps < W; ++k) {
    p_off[k] = 0;
    const int d = (a.rank + 1 + warp + k * kWarps) % W;
    if (!is_gin(a, d)) continue;
    const int nd = __ldcv(a.ctr + kCtrNcopy + d);
    if (nd <= 0) continue;
    if (!chunked(nd, W, a.chunk_rows)) {
      gin_put<false>(a, d, a.gin.off_pool + size_t(a.rank) * PS * RX,
                     a.gin.off_stage_row + size_t(d) * PS * RX, size_t(nd) * RX,
                     kSigDispatch + a.rank, uint64_t(nd));
    } else {
      any_ch = true;
    }
  }
  if (!any_ch) return;
  for (int c = 0; c < kDispChunks; ++c) {
    for (int k = 0; warp + k * kWarps < W; ++k) {
      const int d = (a.rank + 1 + warp + k * kWarps) % W;
      if (!is_gin(a, d)) continue;
      const int nd = __ldcv(a.ctr + kCtrNcopy + d);
      if (nd <= 0 || !chunked(nd, W, a.chunk_rows)) continue;
      const int rows = gin_chunk_rows_stage(a, rhalf, d, c);
      if (rows > 0)
        gin_put<false>(a, d, a.gin.off_pool + (size_t(a.rank) * PS + p_off[k]) * RX,
                       a.gin.off_stage_row + (size_t(d) * PS + p_off[k]) * RX, size_t(rows) * RX,
                       kSigChunk + c * kMaxWorld + a.rank, uint64_t(rows));
      p_off[k] += rows;
    }
  }
}

// Warp-0 GIN dispatch sender (1 lane per peer, with optional high-fanout chunk pacing).
SM120_NOINLINE void send_gin_rows_warp(const Args& a, int rhalf, bool pace_chunks) {
  if (threadIdx.x >= 32) return;
  const int W = a.W, H = a.H, EL = a.EL, TOPK = a.TOPK, TCAP = a.TCAP;
  const size_t RX = pool_row_bytes(H);
  const int PS = pool_slots(TCAP, TOPK, EL);
  const int lane = int(threadIdx.x);
  const int d = lane < W ? (a.rank + 1 + lane) % W : 0;
  const int nd = (lane < W && is_gin(a, d)) ? __ldcv(a.ctr + kCtrNcopy + d) : 0;
  const bool ch = nd > 0 && chunked(nd, W, a.chunk_rows);
  if (nd > 0 && !ch) {
    gin_put<false>(a, d, a.gin.off_pool + size_t(a.rank) * PS * RX,
                   a.gin.off_stage_row + size_t(d) * PS * RX, size_t(nd) * RX,
                   kSigDispatch + a.rank, uint64_t(nd));
  }
  if (!__any_sync(0xffffffffu, ch)) return;
  int p = 0;
  for (int c = 0; c < kDispChunks; ++c) {
    const uint64_t tp0 = pace_chunks ? gtime() : 0;
    int rows = 0;
    if (ch) {
      rows = gin_chunk_rows_stage(a, rhalf, d, c);
      if (rows > 0)
        gin_put<false>(a, d, a.gin.off_pool + (size_t(a.rank) * PS + p) * RX,
                       a.gin.off_stage_row + (size_t(d) * PS + p) * RX, size_t(rows) * RX,
                       kSigChunk + c * kMaxWorld + a.rank, uint64_t(rows));
      p += rows;
    }
    if (pace_chunks && c + 1 < kDispChunks) {
      unsigned int b = static_cast<unsigned int>(rows * int(RX));
#pragma unroll
      for (int o = 16; o; o >>= 1) b += __shfl_xor_sync(0xffffffffu, b, o);
      const uint64_t pace_ns = min(H >= 5120 ? 12000u : 18000u, b / (H >= 5120 ? 72u : 54u));
      while (gtime() - tp0 < pace_ns) __nanosleep(64);
    }
  }
}

// GIN-first two-phase dispatch: stage GIN peer rows first so RDMA puts fire immediately while
// P2P rows are written second from SMEM / L2 qbuf.
SM120_NOINLINE void gin_first_quant_gin_ni(const Args& a, const int16_t* s_rt, uint8_t* s_q,
                                           uint8_t* s_sc, int* s_rowk, int* s_dstk, int* s_pk,
                                           float ginv1, int disp_ctas) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int H = a.H, EL = a.EL, TOPK = a.TOPK, TCAP = a.TCAP;
  const int XB = int(act_bytes(H)), PS = pool_slots(TCAP, TOPK, EL);
  const int ng = H / kSfVec;
  const int nq = XB / 16, nsc = int(sf_rx(H)) / 16, per = nq + nsc;
  const size_t rx = pool_row_bytes(H);
  const int d_id = int(blockIdx.x);
  const int nitems = a.T * TOPK;
  for (int pass = 0; pass < 2; ++pass) {
    const int t0 = (pass == 0) ? d_id + disp_ctas : d_id;
    const int t1 = (pass == 0) ? a.T : d_id + 1;
    const int tstep = (pass == 0) ? disp_ctas : 1;
    for (int t = t0; t < t1; t += tstep) {
      if (warp < TOPK) {
        const int e = route(a, s_rt, t * TOPK + warp);
        int slot = 0;
        if (e >= 0)
          for (int u = lane; u < t * TOPK; u += 32) slot += route_in(a, s_rt, u, e, e + 1);
        int pre = 0;
        if (e >= 0) {
          const int e_base = (e / EL) * EL;
          for (int u = lane; u < nitems; u += 32) pre += route_in(a, s_rt, u, e_base, e);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
          slot += __shfl_xor_sync(0xffffffffu, slot, o);
          pre += __shfl_xor_sync(0xffffffffu, pre, o);
        }
        if (lane == 0) {
          if (e < 0) {
            s_rowk[warp] = -1;
            if (pass == 0) a.qmeta[t * TOPK + warp] = make_int2(-1, 0);
          } else {
            const int dst = e / EL;
            const int pk = pre + slot;
            s_pk[warp] = pk;
            s_rowk[warp] = pk;
            s_dstk[warp] = dst;
            if (pass == 0) a.qmeta[t * TOPK + warp] = make_int2(pk, dst);
            if (is_gin(a, dst)) {
              a.gin.cidx[t * TOPK + warp] = pk;
              uint8_t* rec = a.gin.stage_row + (size_t(dst) * PS + pk) * rx;
              *reinterpret_cast<int*>(rec + XB + sf_rx(H)) = t * 8 + warp;
            }
          }
        }
      }
      quant_or_repack_chunk(a, t, 0, ng, ginv1, s_q, s_sc);
      __syncthreads();
      if (pass == 0) {
        uint8_t* qb = a.qbuf + size_t(t) * rx;
        uint8_t* qbs = qb + XB;
        for (int q = int(threadIdx.x); q < per; q += blockDim.x) {
          if (q < nq)
            reinterpret_cast<uint4*>(qb)[q] = reinterpret_cast<const uint4*>(s_q)[q];
          else
            reinterpret_cast<uint4*>(qbs)[q - nq] = reinterpret_cast<const uint4*>(s_sc)[q - nq];
        }
      }
      for (int u = int(threadIdx.x); u < TOPK * per; u += blockDim.x) {
        const int k = u / per, q = u % per;
        if (s_rowk[k] < 0 || !is_gin(a, s_dstk[k])) continue;
        uint8_t* dx = a.gin.stage_row + (size_t(s_dstk[k]) * PS + s_pk[k]) * rx;
        uint8_t* ds = dx + XB;
        if (q < nq)
          reinterpret_cast<uint4*>(dx)[q] = reinterpret_cast<const uint4*>(s_q)[q];
        else
          reinterpret_cast<uint4*>(ds)[q - nq] = reinterpret_cast<const uint4*>(s_sc)[q - nq];
      }
      __syncthreads();
    }
  }
}

SM120_NOINLINE void gin_first_p2p_ni(const Args& a, const uint8_t* s_q, const uint8_t* s_sc,
                                     const int* s_rowk, const int* s_dstk, int disp_ctas) {
  const int H = a.H, TOPK = a.TOPK, TCAP = a.TCAP, EL = a.EL;
  const int XB = int(act_bytes(H)), PS = pool_slots(TCAP, TOPK, EL);
  const int nq = XB / 16, nsc = int(sf_rx(H)) / 16, per = nq + nsc;
  const size_t rx = pool_row_bytes(H), sender_off = size_t(a.rank) * PS;
  const int d_id = int(blockIdx.x);
  if (d_id < a.T) {
    if (int(threadIdx.x) < TOPK) {
      const int k = int(threadIdx.x);
      if (s_rowk[k] >= 0 && !is_gin(a, s_dstk[k])) {
        uint8_t* rec = a.peers.pool[s_dstk[k]] + (sender_off + size_t(s_rowk[k])) * rx;
        *reinterpret_cast<int*>(rec + XB + sf_rx(H)) = d_id * 8 + k;
      }
    }
    for (int u = int(threadIdx.x); u < TOPK * per; u += blockDim.x) {
      const int k = u / per, q = u % per;
      if (s_rowk[k] < 0 || is_gin(a, s_dstk[k])) continue;
      const int dst = s_dstk[k];
      uint8_t* dx = a.peers.pool[dst] + (sender_off + size_t(s_rowk[k])) * rx;
      uint8_t* ds = dx + XB;
      const bool wt = kA4 && (dst != a.rank);
      if (q < nq)
        st_p2p_v4(reinterpret_cast<uint4*>(dx) + q, reinterpret_cast<const uint4*>(s_q)[q], wt);
      else
        st_p2p_v4(reinterpret_cast<uint4*>(ds) + (q - nq),
                  reinterpret_cast<const uint4*>(s_sc)[q - nq], wt);
    }
  }
  for (int t = d_id + disp_ctas; t < a.T; t += disp_ctas) {
    const uint8_t* qb = a.qbuf + size_t(t) * rx;
    const uint8_t* qbs = qb + XB;
    if (int(threadIdx.x) < TOPK) {
      const int k = int(threadIdx.x);
      const int2 md = a.qmeta[t * TOPK + k];
      if (md.x >= 0 && !is_gin(a, md.y)) {
        uint8_t* rec = a.peers.pool[md.y] + (sender_off + size_t(md.x)) * rx;
        *reinterpret_cast<int*>(rec + XB + sf_rx(H)) = t * 8 + k;
      }
    }
    for (int u = int(threadIdx.x); u < TOPK * per; u += blockDim.x) {
      const int k = u / per, q = u % per;
      const int2 md = a.qmeta[t * TOPK + k];
      if (md.x < 0 || is_gin(a, md.y)) continue;
      uint8_t* dx = a.peers.pool[md.y] + (sender_off + size_t(md.x)) * rx;
      uint8_t* ds = dx + XB;
      const bool wt = kA4 && (md.y != a.rank);
      if (q < nq)
        st_p2p_v4(reinterpret_cast<uint4*>(dx) + q, reinterpret_cast<const uint4*>(qb)[q], wt);
      else
        st_p2p_v4(reinterpret_cast<uint4*>(ds) + (q - nq),
                  reinterpret_cast<const uint4*>(qbs)[q - nq], wt);
    }
  }
}

// Per-tile GIN combine sender: puts contiguous runs of a peer's finished FC2 rows.
// Under kNicMultiWarp, assigns 1 warp per peer using __ballot_sync/__ffs/__popc (O(1) per warp).
// Under NCCL >= 2.32 with kNicSingleSigComb, uses nosig puts + one strong signal per peer.
template <int kT, bool kAllowSingleSig = true>
__device__ __forceinline__ void send_tile_combine_impl(const Args& a, const Map& m, const int* s_tw,
                                                       const int* s_tp, int ntok) {
  const int H = a.H, TCAP = a.TCAP, TOPK = a.TOPK, EL = a.EL;
  const size_t cr = (kComb == 0) ? size_t(H) * 2 : a.gin.comb_row;
  if (a.gin.flags & kNicMultiWarp) {
    const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) & 31, W = a.W;
    for (int idx = warp; idx < W; idx += kWarps) {
      const int w = (a.rank + 1 + idx) % W;
      if (!is_rx_gin(m, w)) continue;
      const uint32_t b0 = __ballot_sync(0xffffffffu, lane < ntok && s_tw[lane] == w);
      const uint32_t b1 =
          kT > 32 ? __ballot_sync(0xffffffffu, lane + 32 < ntok && s_tw[lane + 32] == w) : 0u;
      if ((b0 | b1) && lane == 0) {
        const int i0 = b0 ? (__ffs(b0) - 1) : (32 + __ffs(b1) - 1);
        const int n = __popc(b0) + __popc(b1);
        const size_t r = size_t(s_tp[i0]);
        const size_t dst_off = a.gin.off_comb_gin + (size_t(a.rank) * TCAP * TOPK + r) * cr;
        const size_t src_off = a.gin.off_stage_comb + (size_t(w) * TCAP * TOPK + r) * cr;
        const size_t bytes = size_t(n) * cr;
        gin_put<false>(a, w, dst_off, src_off, bytes, kSigComb + a.rank, uint64_t(n),
                       rx_gin_ctx(a, m, w));
      }
    }
    return;
  }
  const int tid = int(threadIdx.x);
  if (tid >= ntok) return;
  const int w = s_tw[tid];
  if (!is_rx_gin(m, w) || (tid > 0 && s_tw[tid - 1] == w)) return;
  int n = 1;
  while (tid + n < ntok && s_tw[tid + n] == w) ++n;
  const size_t r = size_t(s_tp[tid]);
  const size_t dst_off = a.gin.off_comb_gin + (size_t(a.rank) * TCAP * TOPK + r) * cr;
  const size_t src_off = a.gin.off_stage_comb + (size_t(w) * TCAP * TOPK + r) * cr;
  const size_t bytes = size_t(n) * cr;
  const int ctx = rx_gin_ctx(a, m, w);
#if MEGAMOE_SM120_NCCL_232
  if constexpr (kAllowSingleSig) {
    if (a.gin.flags & kNicSingleSigComb) {
      const int total_w = int(m.pk_off[w][EL - 1]) + int(m.cnt[w][EL - 1]);
      if (n == total_w) {
        gin_put<false>(a, w, dst_off, src_off, bytes, kSigComb + a.rank, uint64_t(n), ctx);
      } else {
        gin_put_nosig(a, w, dst_off, src_off, bytes, ctx);
        if (atomicAdd(a.ctr + kCtrCombSent + w, n) + n == total_w)
          gin_sig_strong(a, w, kSigComb + a.rank, uint64_t(total_w), ctx);
      }
      return;
    }
  }
#endif
  gin_put<false>(a, w, dst_off, src_off, bytes, kSigComb + a.rank, uint64_t(n), ctx);
}

template <int kT>
SM120_NOINLINE void send_tile_combine_ni(const Args& a, const Map& m, const int* s_tw,
                                         const int* s_tp, int ntok) {
  send_tile_combine_impl<kT, true>(a, m, s_tw, s_tp, ntok);
}

// Keep kGate (tight 128-reg budget at NT<=4) out-of-line so item_gemm never spills registers,
// while keeping !kGate inline to avoid cold-call latency on small batches.
template <int kT, bool kNoInline>
__device__ __forceinline__ void send_tile_combine(const Args& a, const Map& m, const int* s_tw,
                                                  const int* s_tp, int ntok) {
  if constexpr (kNoInline)
    send_tile_combine_ni<kT>(a, m, s_tw, s_tp, ntok);
  else
    send_tile_combine_impl<kT, false>(a, m, s_tw, s_tp, ntok);
}

SM120_NOINLINE int wait_chunk(const Args& a, const Map& m, int c, int lane) {
  int* ctr = a.ctr;
  const uint64_t t0 = gtime();
  for (int spin = 0;; ++spin) {
    const int r = __shfl_sync(0xffffffffu, lane == 0 ? ld_acquire_gpu(ctr + kCtrRdy) : 0, 0);
    if (r > c) return r;
    if ((spin & 63) == 63 &&
        (__shfl_sync(0xffffffffu, lane == 0 ? ld_acquire_gpu(ctr + kCtrErr) : 0, 0) != 0 ||
         gtime() - t0 > kSpinNs))
      return -1;
    if (!__shfl_sync(0xffffffffu, lane == 0 ? atomicCAS(ctr + kCtrRdyLock, 0, 1) == 0 : 0, 0)) {
      __nanosleep(256);
      continue;
    }
    uint32_t landed = ~0u;
    if (lane < a.W && is_rx_gin(m, lane) && is_rx_ch(m, lane)) {
      const int n = int(m.pk_off[lane][a.EL - 1]) + int(m.cnt[lane][a.EL - 1]);
      landed = 0;
      ncclGin gin(gin_comm(a), rx_gin_ctx(a, m, lane));
#pragma unroll
      for (int g = 0; g < kDispChunks; ++g) {
        if (g < r) {
          landed |= 1u << g;
          continue;
        }
        const int e0 = chunk_first(g, a.EL), e1 = chunk_first(g + 1, a.EL);
        const int rows = (e1 < a.EL ? int(m.pk_off[lane][e1]) : n) - int(m.pk_off[lane][e0]);
        const unsigned long long v =
            gin.readSignal(static_cast<ncclGinSignal_t>(kSigChunk + g * kMaxWorld + lane), 64,
                           cuda::memory_order_relaxed);
        if (static_cast<long long>(v - gin_cum(ctr)[(3 + g) * kMaxWorld + lane] - rows) >= 0)
          landed |= 1u << g;
      }
    }
    __threadfence();
    int nr = r;
    while (nr < kDispChunks && __all_sync(0xffffffffu, (landed >> nr) & 1u)) ++nr;
    __syncwarp();
    if (lane == 0) {
      if (nr > r) {
        __threadfence();
        atomicMax(ctr + kCtrRdy, nr);
      }
      atomicExch(ctr + kCtrRdyLock, 0);
    }
  }
}

SM120_NOINLINE int gate_item(const Args& a, const Map& m, int item, int nblk1, int nblk2, int rdy,
                             int lane) {
  bool l1;
  int tile_g, rb;
  item_decode(item, m.tiles_prefix[a.EL], nblk1, nblk2, m.lag, m.drain, l1, tile_g, rb);
  if (!l1) return rdy;
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
  if (m.defer_p2p && tile_g >= int(m.gin_prefix[a.EL])) return rdy;
#endif
  int el, tile_unused;
  decode_tile(m, a.EL, tile_g, el, tile_unused);
  int c = 0;
  while (c + 1 < kDispChunks && chunk_first(c + 1, a.EL) <= el) ++c;
  return c < rdy ? rdy : wait_chunk(a, m, c, lane);
}
#endif

// Quantize 128-col FC2 float row (`s_row`) to FP8 E4M3 + 1 fp32 scale (`amax / 448`).
// Invoked by 8 contiguous lanes (q = 0..7) per token row; each lane packs 16 cols into uint4.
__device__ __forceinline__ void store_fc2_fp8_vec16(uint8_t* row, int H, int rb, int q, int lane,
                                                    const float* s_row, bool wt,
                                                    float* scale_dst = nullptr) {
  float v[16];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = s_row[q * 16 + i];
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const uint32_t gmask = 0xffu << (lane & 24);
  amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1, 8));
  amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2, 8));
  amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 4, 8));
  const float scale = amax * (1.f / 448.f);
  const float inv = (amax > 0.f) ? (448.f / amax) : 0.f;
  const uint32_t w0 = cvt_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
  const uint32_t w1 = cvt_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
  const uint32_t w2 = cvt_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
  const uint32_t w3 = cvt_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
  st_p2p_v4(reinterpret_cast<uint4*>(row + rb * kRowsPerItem + q * 16), make_uint4(w0, w1, w2, w3),
            wt);
  if (q == 0) {
    if (scale_dst)
      *scale_dst = scale;
    else
      st_p2p_f32(reinterpret_cast<float*>(row + H) + rb, scale, wt);
  }
}

// Coalesced 16B P2P scale flush: after all FC2 blocks of a tile complete, flush staged per-128-col
// fp32 combine scales to remote P2P peers as aligned 16B write-through stores instead of 4B PCIe
// writes per block.
SM120_NOINLINE void flush_p2p_comb_scales_ni(const Args& a, const Map& m, const int* s_tw,
                                             const int* s_tp, int ntok, int sc_stride) {
  if constexpr (kComb == 0) return;
  const int sc_v4 = sc_stride >> 2;
  const size_t comb_r = a.gin.comb_row;
  const size_t row_cap = size_t(a.TCAP) * a.TOPK;
  for (int u = int(threadIdx.x); u < ntok * sc_v4; u += blockDim.x) {
    const int tk = u / sc_v4, q = u % sc_v4;
    const int w = s_tw[tk];
    if (w == a.rank || is_rx_gin(m, w)) continue;
    const size_t p = size_t(s_tp[tk]);
    const uint4 sv =
        reinterpret_cast<const uint4*>(a.gin.p2p_comb_s + (size_t(w) * row_cap + p) * sc_stride)[q];
    uint8_t* dst = reinterpret_cast<uint8_t*>(a.peers.comb[w]) + p * comb_r + a.H;
    st_p2p_v4(reinterpret_cast<uint4*>(dst) + q, sv, true);
  }
}

// Streaming peer-ready combine poller: runs on warp 0 of the single CTA that claims kCtrCombLock,
// publishing peer readiness bits into ctr[kCtrCombMask] as P2P flags / GIN signals land.
__device__ __forceinline__ bool poll_combine_peers_impl(const Args& a, const int* s_rows,
                                                        int epoch) {
  int* ctr = a.ctr;
  const int W = a.W;
  const uint32_t all_mask = (W == 32) ? ~0u : ((1u << W) - 1u);
  const int lane = threadIdx.x & 31;
#if MEGAMOE_SM120_GIN_DEVICE
  const int n_gin = (lane < W && is_gin(a, lane)) ? __ldcv(s_rows + lane) : 0;
#endif
  uint32_t known = 0;
  const uint64_t t0 = gtime();
  while (true) {
    uint32_t bit = 0;
    if (lane < W) {
      if ((known >> lane) & 1u) {
        bit = 1u << lane;
      } else {
#if MEGAMOE_SM120_GIN_DEVICE
        if (is_gin(a, lane)) {
          if (n_gin == 0) {
            bit = 1u << lane;
          } else {
            const unsigned long long target =
                gin_cum(ctr)[2 * kMaxWorld + lane] + static_cast<unsigned long long>(n_gin);
            const unsigned long long v =
                ncclGin(gin_comm(a), gin_pair_ctx(a, lane))
                    .readSignal(static_cast<ncclGinSignal_t>(kSigComb + lane), 64,
                                cuda::memory_order_acquire);
            if (static_cast<long long>(v - target) >= 0) bit = 1u << lane;
          }
        } else
#endif
        {
          if (epoch_ge(ld_acquire_sys(a.peers.comb_flag[a.rank] + lane), epoch)) bit = 1u << lane;
        }
      }
    }
    const uint32_t now = __ballot_sync(0xffffffffu, bit != 0) & all_mask;
    if (now & ~known) {
      known |= now;
      if (lane == 0) st_release_gpu(ctr + kCtrCombMask, static_cast<int>(known));
    }
    if ((known & all_mask) == all_mask) return ld_acquire_gpu(ctr + kCtrErr) == 0;
    if (*reinterpret_cast<volatile int*>(ctr + kCtrErr) != 0) return false;
    if (gtime() - t0 > kSpinNs) {
      if (lane == 0) atomicExch(ctr + kCtrErr, kErrCombineWait);
      return false;
    }
    __nanosleep(64);
  }
}

SM120_NOINLINE bool poll_combine_peers_ni(const Args& a, const int* s_rows, int epoch) {
  return poll_combine_peers_impl(a, s_rows, epoch);
}

template <bool kNoInline>
__device__ __forceinline__ bool poll_combine_peers(const Args& a, const int* s_rows, int epoch) {
  if constexpr (kNoInline)
    return poll_combine_peers_ni(a, s_rows, epoch);
  else
    return poll_combine_peers_impl(a, s_rows, epoch);
}

__device__ __forceinline__ void accum_bf16_vec8(float (&s)[8], const __nv_bfloat16* p, float wk) {
  const uint4 u = __ldcs(reinterpret_cast<const uint4*>(p));
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float2 f = __bfloat1622float2(b2[r]);
    s[2 * r] += wk * f.x;
    s[2 * r + 1] += wk * f.y;
  }
}

__device__ __forceinline__ void accum_fp8_vec8(float (&s)[8], const uint8_t* row, int H, int h8,
                                               float wk) {
  const uint2 u = __ldcs(reinterpret_cast<const uint2*>(row + h8));
  const float w = wk * reinterpret_cast<const float*>(row + H)[h8 / kRowsPerItem];
  const uint32_t words[2] = {u.x, u.y};
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const uint16_t two = static_cast<uint16_t>((words[r >> 1] >> ((r & 1) * 16)) & 0xffffu);
    const __half2 h2 = __nv_cvt_fp8x2_to_halfraw2(two, __NV_E4M3);
    const float2 f = __half22float2(h2);
    s[2 * r] += w * f.x;
    s[2 * r + 1] += w * f.y;
  }
}

// Wait until peer `dk` has its bit set in `ctr[kCtrCombMask]`. Keeps strict k = 0..TOPK-1
// accumulation order for 100% bitwise-deterministic CUDA graph replay and quantize_input parity,
// while opportunistically prefetching already-ready later peers (k2 > k) into L2 during the slow
// wait path so HBM combine reads overlap with in-flight RDMA puts.
template <int kMaxB>
__device__ __forceinline__ bool wait_comb_peer_pf(int* ctr, int dk, int k, int TOPK,
                                                  const CombElem* my_src, int my_d, int H, int h0,
                                                  int nb, int lane, uint32_t& rmask,
                                                  uint32_t& pf_done, int* s_ok) {
  if ((rmask >> dk) & 1u) return true;
  const uint64_t tw0 = lane == 0 ? gtime() : 0;
  while (!((rmask >> dk) & 1u)) {
    for (int k2 = k + 1; k2 < TOPK; ++k2) {
      if (pf_done & (1u << k2)) continue;
      const int d2 = __shfl_sync(0xffffffffu, my_d, k2);
      if (d2 < 0 || !((rmask >> d2) & 1u)) continue;
      pf_done |= (1u << k2);
      const unsigned long long p2 =
          __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(my_src), k2);
      if constexpr (kComb == 0) {
        if (p2 && (lane & 7) == 0) {
          const __nv_bfloat16* src2 = reinterpret_cast<const __nv_bfloat16*>(p2) + h0;
#pragma unroll
          for (int b = 0; b < kMaxB; ++b) {
            if (b < nb) asm volatile("prefetch.global.L2 [%0];" ::"l"(src2 + b * 256));
          }
        }
      } else {
        if (p2 && (lane & 15) == 0) {
          const uint8_t* row2 = reinterpret_cast<const uint8_t*>(p2);
#pragma unroll
          for (int b = 0; b < kMaxB; ++b) {
            if (b < nb) asm volatile("prefetch.global.L2 [%0];" ::"l"(row2 + h0 + b * 256));
          }
          if (lane == 0) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(row2 + H + (h0 / kRowsPerItem) * 4));
          }
        }
      }
    }
    rmask = __shfl_sync(
        0xffffffffu, lane == 0 ? static_cast<uint32_t>(ld_acquire_gpu(ctr + kCtrCombMask)) : 0u, 0);
    if ((rmask >> dk) & 1u) return true;
    int err = 0;
    if (lane == 0 &&
        (*reinterpret_cast<volatile int*>(ctr + kCtrErr) != 0 || gtime() - tw0 > kSpinNs)) {
      atomicExch(ctr + kCtrErr, kErrCombineWait);
      *s_ok = 0;
      err = 1;
    }
    if (__shfl_sync(0xffffffffu, err, 0)) return false;
    __nanosleep(64);
  }
  return true;
}

// Dynamic multi-block combine worker (each warp reduces `step` contiguous 256-col combine blocks).
template <int kMaxB>
SM120_NOINLINE void stream_combine_workers_dyn_ni(const Args& a, const int16_t* s_rt, int* s_ok,
                                                  int step) {
  const int lane = int(threadIdx.x) & 31;
  const int H = a.H, EL = a.EL, TOPK = a.TOPK, TCAP = a.TCAP;
  const size_t comb_r = (kComb == 0) ? size_t(H) : a.gin.comb_row;
  int* ctr = a.ctr;
  const CombElem* comb = a.peers.comb[a.rank];
  const int hw = H / 256;
  const int ng_per_t = (hw + step - 1) / step;
  const int ngrp = a.T * ng_per_t;
  uint32_t rmask = __shfl_sync(
      0xffffffffu, lane == 0 ? static_cast<uint32_t>(ld_acquire_gpu(ctr + kCtrCombMask)) : 0u, 0);
  bool timed_out = false;
  while (!timed_out) {
    const int grp = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(ctr + kCtrCombWork, 1) : 0, 0);
    if (grp >= ngrp) break;
    const int t = grp / ng_per_t;
    const int b0 = (grp % ng_per_t) * step;
    const int nb = min(step, hw - b0);
    const int h0 = b0 * 256 + lane * 8;
    const CombElem* my_src = nullptr;
    float my_w = 0.f;
    int my_d = -1;
    if (lane < TOPK) {
      const int eid = route(a, s_rt, t * TOPK + lane);
      if (eid >= 0) {
        my_w = a.topk_w[t * TOPK + lane];
        const int d = eid / EL;
        my_d = d;
#if MEGAMOE_SM120_GIN_DEVICE
        my_src = is_gin(a, d) ? a.gin.comb_gin +
                                    (size_t(d) * TCAP * TOPK + a.gin.cidx[t * TOPK + lane]) * comb_r
                              : comb + (size_t(t) * TOPK + lane) * comb_r;
#else
        my_src = comb + (size_t(t) * TOPK + lane) * comb_r;
#endif
      }
    }
    float s[kMaxB][8] = {};
    uint32_t pf_done = 0u;
    for (int k = 0; k < TOPK; ++k) {
      const unsigned long long p =
          __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(my_src), k);
      if (!p) continue;
      const int dk = __shfl_sync(0xffffffffu, my_d, k);
      if (!wait_comb_peer_pf<kMaxB>(ctr, dk, k, TOPK, my_src, my_d, H, h0, nb, lane, rmask, pf_done,
                                    s_ok)) {
        timed_out = true;
        break;
      }
      const float wk = __shfl_sync(0xffffffffu, my_w, k);
      if constexpr (kComb == 0) {
        const __nv_bfloat16* src_k = reinterpret_cast<const __nv_bfloat16*>(p) + h0;
#pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
          if (b < nb) accum_bf16_vec8(s[b], src_k + b * 256, wk);
        }
      } else {
        const uint8_t* row_k = reinterpret_cast<const uint8_t*>(p);
#pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
          if (b < nb) accum_fp8_vec8(s[b], row_k, H, h0 + b * 256, wk);
        }
      }
    }
    if (timed_out) break;
    __nv_bfloat16* out_base = a.out + size_t(t) * H + h0;
#pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
      if (b < nb) {
        uint32_t pk[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[b][2 * r], s[b][2 * r + 1]);
          pk[r] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint4*>(out_base + b * 256) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
    }
  }
}

// Warp-parallel streaming combine worker (overlapped with poll_combine_peers on warp 0 of the
// poller CTA, and on all warps of every other CTA).
template <int NT, bool kAllowDyn = (NT >= 4)>
__device__ __forceinline__ void stream_combine_workers_impl(const Args& a, const int16_t* s_rt,
                                                            int* s_ok) {
  const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) & 31;
  const int H = a.H, EL = a.EL, TOPK = a.TOPK, TCAP = a.TCAP;
  const size_t comb_r = (kComb == 0) ? size_t(H) : a.gin.comb_row;
  int* ctr = a.ctr;
  const CombElem* comb = a.peers.comb[a.rank];
  const int hw = H / 256, nwarp = a.T * hw;
  const bool dyn = nwarp > int(gridDim.x) * (kWarps - 1);
  if constexpr (kAllowDyn) {
    if (dyn) {
      const int nworkers = int(gridDim.x) * kWarps - 1;
      const bool async_nic_comb = a.gin.mask && !(a.gin.flags & kNicMultiWarp);
      const int max_w0_groups = nworkers + (nworkers >> 4);
      const int single_wave_cap = async_nic_comb ? max_w0_groups : (2 * nworkers - 1);
      if (nwarp > single_wave_cap) {
        constexpr int kHiB = NT >= 8 ? 8 : 4;
        int step =
            min(kHiB, min(hw, max(2, (nwarp + (async_nic_comb ? nworkers - 1 : 0)) / nworkers)));
        if (async_nic_comb) {
          while (step < kHiB && step < hw && a.T * ((hw + step - 1) / step) > max_w0_groups) ++step;
        }
        while (step > 2 && a.T * ((hw + step - 1) / step) < nworkers &&
               a.T * ((hw + step - 2) / (step - 1)) <= max_w0_groups)
          --step;
        if (step <= 2) {
          stream_combine_workers_dyn_ni<2>(a, s_rt, s_ok, step);
        } else if (step <= 4) {
          stream_combine_workers_dyn_ni<4>(a, s_rt, s_ok, step);
        } else if constexpr (kHiB > 4) {
          stream_combine_workers_dyn_ni<8>(a, s_rt, s_ok, step);
        } else {
          stream_combine_workers_dyn_ni<4>(a, s_rt, s_ok, step);
        }
        return;
      }
    }
  }
  if (!dyn && warp == 0) return;
  uint32_t rmask = __shfl_sync(
      0xffffffffu, lane == 0 ? static_cast<uint32_t>(ld_acquire_gpu(ctr + kCtrCombMask)) : 0u, 0);
  bool timed_out = false;
  for (int iter = 0; !timed_out; ++iter) {
    int vw;
    if (dyn) {
      vw = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(ctr + kCtrCombWork, 1) : 0, 0);
    } else {
      if (iter > 0) break;
      vw = int(blockIdx.x) * (kWarps - 1) + (warp - 1);
    }
    if (vw >= nwarp) break;
    const int t = vw / hw, h8 = (vw % hw) * 256 + lane * 8;
    const CombElem* my_src = nullptr;
    float my_w = 0.f;
    int my_d = -1;
    if (lane < TOPK) {
      const int eid = route(a, s_rt, t * TOPK + lane);
      if (eid >= 0) {
        my_w = a.topk_w[t * TOPK + lane];
        const int d = eid / EL;
        my_d = d;
#if MEGAMOE_SM120_GIN_DEVICE
        my_src = is_gin(a, d) ? a.gin.comb_gin +
                                    (size_t(d) * TCAP * TOPK + a.gin.cidx[t * TOPK + lane]) * comb_r
                              : comb + (size_t(t) * TOPK + lane) * comb_r;
#else
        my_src = comb + (size_t(t) * TOPK + lane) * comb_r;
#endif
      }
    }
    float s[8] = {};
    uint32_t pf_done = 0u;
    for (int k = 0; k < TOPK; ++k) {
      const unsigned long long p =
          __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(my_src), k);
      if (!p) continue;
      const int dk = __shfl_sync(0xffffffffu, my_d, k);
      if (!wait_comb_peer_pf<1>(ctr, dk, k, TOPK, my_src, my_d, H, h8, 1, lane, rmask, pf_done,
                                s_ok)) {
        timed_out = true;
        break;
      }
      const float wk = __shfl_sync(0xffffffffu, my_w, k);
      if constexpr (kComb == 0) {
        accum_bf16_vec8(s, reinterpret_cast<const __nv_bfloat16*>(p) + h8, wk);
      } else {
        accum_fp8_vec8(s, reinterpret_cast<const uint8_t*>(p), H, h8, wk);
      }
    }
    if (timed_out) break;
    uint32_t pk[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * r], s[2 * r + 1]);
      pk[r] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    *reinterpret_cast<uint4*>(a.out + size_t(t) * H + h8) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
  }
}

template <int NT>
SM120_NOINLINE void stream_combine_workers_ni(const Args& a, const int16_t* s_rt, int* s_ok) {
  stream_combine_workers_impl<NT>(a, s_rt, s_ok);
}

template <int NT, bool kNoInline>
__device__ __forceinline__ void stream_combine_workers(const Args& a, const int16_t* s_rt,
                                                       int* s_ok) {
  if constexpr (kNoInline)
    stream_combine_workers_ni<NT>(a, s_rt, s_ok);
  else
    stream_combine_workers_impl<NT>(a, s_rt, s_ok);
}

// Bit-level UE8M0 scale & inverse for MXFP8 (qmax=448) and MXFP4 (qmax=6).
__device__ __forceinline__ float ue8m0_inv(float amax, float qmax, uint8_t& sc) {
  if (!(amax > 0.f)) {
    sc = 0;
    return 0.f;
  }
  const float ratio = amax * ((qmax == 448.f) ? (1.f / 448.f) : (1.f / 6.f));
  const uint32_t bits = __float_as_uint(ratio);
  int e = int((bits + 0x007FFFFFu) >> 23) - 127;
  e = max(-127, min(127, e));
  sc = uint8_t(e + 127);
  return (e == 127) ? __uint_as_float(0x00400000u) : __uint_as_float(uint32_t(127 - e) << 23);
}

// Persistent cooperative SM120 MegaMoE kernel.
// kTileN: tokens per work item (8, 16, 24, 32, 64).
// kGate: on-demand chunk gating for GIN sources that send in chunks.
template <int kTileN, bool kGate = false>
__global__ void __launch_bounds__(kWarps * 32, ctas_per_sm<kTileN>())
    sm120_mega_moe_kernel(Args a) {
  constexpr int NT = kTileN / kTile;
  constexpr int kS = xstages(NT);
  constexpr bool kPackFc2 = (kComb == 0) && (kA4 || NT >= 4);
  constexpr bool kPackFc2Fp8 = (kComb != 0) && (kA4 || NT >= 4);
  constexpr bool kSplitFc2 = (kA4 || NT >= 4) && (kGate || NT >= 2);
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int H = a.H, I = a.I, EL = a.EL, W = a.W, TOPK = a.TOPK, TCAP = a.TCAP;
  __shared__ Map m;
  __shared__ int s_item, s_ok, s_epoch, s_ntiles, s_rdy, s_last, s_comb_poller;
  extern __shared__ __align__(16) float s_dyn[];
  __shared__ union {
    const uint8_t* xrow[kTileN];
    struct {
      int w[kTileN], p[kTileN];
    } c;
  } s_tok;
  __shared__ const uint8_t* s_fc2_xrow[(NT == 3) ? kTileN : 1];
  __shared__ __align__(8) uint64_t s_xmbar[kS > 0 ? 2 * kS : 1];
  __shared__ uint32_t s_xseq;
  __shared__ unsigned long long s_st[16];
  if (__builtin_expect(a.stamps != nullptr, 0) && threadIdx.x < 16)
    s_st[threadIdx.x] = (threadIdx.x == 0) ? gtime() : 0ull;
#define SM120_STAMP(idx)                                                                   \
  do {                                                                                     \
    if (__builtin_expect(a.stamps != nullptr, 0) && threadIdx.x == 0) s_st[idx] = gtime(); \
  } while (0)

  XRing xg{reinterpret_cast<char*>(s_dyn), s_xmbar, s_xmbar + (kS > 0 ? kS : 0), 0u, 0};
  const uint32_t st_base = sm_u32(s_dyn);
  const uint32_t mbar_base = sm_u32(s_xmbar);

  if (threadIdx.x == 0) {
    s_ntiles = 0;
    s_ok = 1;
    s_rdy = 0;
    s_xseq = 0u;
#if MEGAMOE_SM120_GIN_DEVICE
    m.rx_gin_mask = 0u;
    m.ch_mask = 0u;
    m.rx_nctx2_mask = 0u;
#endif
    s_epoch = static_cast<int>(*reinterpret_cast<volatile unsigned*>(a.ctr + kCtrEpoch) + 1u);
    if constexpr (kS > 0) {
#pragma unroll
      for (int b = 0; b < kS; ++b) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sm_u32(&s_xmbar[b])),
                     "r"(kWarps * 32));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sm_u32(&s_xmbar[kS + b])),
                     "r"(kWarps));
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) a.ctr[kCtrErr] = 0;
  __syncthreads();
  const int epoch = s_epoch;
  int* ctr = a.ctr;

  __shared__ int16_t s_rt[kRtRoutes];
  const int nitems = a.T * TOPK;

  const float ginv1 = kNv ? a.input_scale : 1.f;
  const float ginv2 = kNv ? a.inter_scale : 1.f;
#if !FLASHINFER_MEGAMOE_SM120_GIN
  const bool p2p_ch = kGate && !a.gin.mask;
  const int rhalf = (epoch & 1) * W * (EL + 1);
  const int my_nc = p2p_ch ? p2p_nchunks(a.T, TOPK, EL, I) : 1;
  __shared__ int s_nc[kMaxWorld];
#else
  constexpr bool p2p_ch = false;
  const int rhalf = (epoch & 1) * W * EL;
  constexpr int my_nc = 1;
#endif
  const size_t RX = pool_row_bytes(H);
  const int XB = int(act_bytes(H));
  const int PS = pool_slots(TCAP, TOPK, EL);

  const int disp_ctas = min(a.T, int(gridDim.x) - 2);
  const int ndisp = disp_ctas + 1;  // CTAs 0..disp_ctas-1 dispatch tokens, CTA disp_ctas is route
  const int p2p_nsub =
      (p2p_ch && int(gridDim.x) > 2 * W + 16 && 100ll * a.T * TOPK >= 1ll * EL * I) ? 2 : 1;
  const int npush = W * p2p_nsub;
  const int nqcta = min(a.T, max(0, int(gridDim.x) - 2 - npush));
  const int route_block = p2p_ch ? int(gridDim.x) - 2 : disp_ctas;
  const bool poller = blockIdx.x == gridDim.x - 1;
  const int nsm = NT >= 8 ? int(gridDim.x) : int(gridDim.x) / 2;

  const int nfree_pf = nsm - ndisp;
  const bool do_pf0 = !p2p_ch && kPf0Bytes > 0 && EL <= 64 && nfree_pf > 0 &&
                      ((!a.gin.mask && a.T <= 16) ||
                       (a.gin.mask && (a.T <= 16 || ((a.gin.flags & kNicWaitPf) && a.T <= 128)))) &&
                      int(blockIdx.x) >= ndisp && int(blockIdx.x) < nsm && !poller;
  const bool need_rt_early =
      int(blockIdx.x) == route_block || do_pf0 ||
      (p2p_ch ? (int(blockIdx.x) < npush ||
                 (int(blockIdx.x) >= npush + nqcta && int(blockIdx.x) < route_block && EL <= 64 &&
                  (route_block - (npush + nqcta)) >= 16))
              : int(blockIdx.x) < disp_ctas);
  bool rt_loaded = false;
  if (need_rt_early) {
    load_routes(a, s_rt);
    rt_loaded = true;
  }

  // ---------------- Phase 1: Route exchange CTA + t=0 early-stop FC1 prefetch (1 CTA/SM)
  if (int(blockIdx.x) == route_block) {
    route_cta(a, s_rt, s_dyn, rhalf, epoch, my_nc);
    SM120_STAMP(8);
  }
  if (do_pf0) {
    prefetch_known_fc1(a, s_rt, ndisp, nfree_pf, epoch);
  }
  __syncthreads();

  // ---------------- Phase 2: Dispatch (in-kernel quant or repack -> unified tight P2P / GIN pool)
#if !FLASHINFER_MEGAMOE_SM120_GIN
  if (p2p_ch) {
    if (int(blockIdx.x) < npush) {
      const int d = (a.rank + 1 + int(blockIdx.x) / p2p_nsub) % W;
      const int sub = int(blockIdx.x) % p2p_nsub;
      p2p_push_peer(a, s_rt, d, sub, p2p_nsub, nqcta, epoch, s_dyn);
      SM120_STAMP(1);
    } else if (int(blockIdx.x) < npush + nqcta) {
      uint8_t* s_q = reinterpret_cast<uint8_t*>(s_dyn);
      uint8_t* s_sc = s_q + kDispGroups * kSfVec / kXB;
      p2p_quant_tokens(a, ginv1, int(blockIdx.x) - npush, nqcta, s_q, s_sc);
      SM120_STAMP(1);
    } else if (int(blockIdx.x) < route_block && EL <= 64 && (route_block - (npush + nqcta)) >= 16) {
      __shared__ unsigned long long s_kn;
      __shared__ int s_stop;
      if (threadIdx.x == 0) s_kn = 0;
      __syncthreads();
      for (int u = int(threadIdx.x); u < nitems; u += blockDim.x) {
        const int e = route(a, s_rt, u);
        if (e >= 0 && e / EL == a.rank) atomicOr(&s_kn, 1ull << (e % EL));
      }
      __syncthreads();
      const unsigned long long kn = s_kn;
      const int nk = __popcll(kn);
      const int nf = route_block - (npush + nqcta);
      const int pid = int(blockIdx.x) - (npush + nqcta);
      if (nk > 0 && nf > 0) {
        const size_t per = a.l1_stride;
        const size_t lpe = per / 128;
        const size_t lines = min(size_t(24) << 20, per * nk) / 128;
        const size_t stride = size_t(nf) * blockDim.x;
        for (size_t l0 = 0; l0 < lines; l0 += stride) {
          if (threadIdx.x == 0)
            s_stop = (epoch_ge(ld_acquire_gpu(ctr + kCtrFlag + kFlagRoute), epoch) ||
                      *reinterpret_cast<volatile int*>(ctr + kCtrErr) != 0);
          __syncthreads();
          if (s_stop) break;
          const size_t l = l0 + size_t(pid) * blockDim.x + threadIdx.x;
          if (l < lines) {
            const int ki = int(l / lpe);
            unsigned long long rest = kn;
            for (int q = 0; q < ki; ++q) rest &= rest - 1;
            const int el = __ffsll(rest) - 1;
            const char* p = reinterpret_cast<const char*>(w13_of(a, el)) + (l % lpe) * 128;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
          }
        }
      }
    }
  } else
#endif
  {
    uint8_t* s_q = reinterpret_cast<uint8_t*>(s_dyn);
    uint8_t* s_sc = s_q + kDispGroups * kSfVec / kXB;
    __shared__ int s_rowk[8], s_dstk[8], s_pk[8];
    bool did_gin_first = false;
#if MEGAMOE_SM120_GIN_DEVICE
    if constexpr (kA4 || kGate) {
      const bool gin_first = (a.gin.flags & kNicGinFirst) && (kGate || a.T >= 64) && a.T > 0 &&
                             H / kSfVec <= kDispGroups &&
                             (kA4 || (a.W <= 16 && (NT >= 8 || 50ll * a.T * TOPK <= 1ll * EL * I)));
      if (gin_first) {
        did_gin_first = true;
        if (int(blockIdx.x) < disp_ctas)
          gin_first_quant_gin_ni(a, s_rt, s_q, s_sc, s_rowk, s_dstk, s_pk, ginv1, disp_ctas);
        if (int(blockIdx.x) < ndisp) {
          if (threadIdx.x == 0) s_item = (atomic_inc_acq_rel_gpu(ctr + kCtrGinDisp) == ndisp - 1);
          __syncthreads();
          if (s_item) {
            __threadfence_system();
            if (a.gin.flags & kNicMultiWarp)
              send_gin_rows_mw(a, rhalf);
            else
              send_gin_rows_warp(a, rhalf, kGate && (a.gin.flags & kNicHighFanout) != 0);
            SM120_STAMP(12);
          }
          __syncthreads();
        }
        if (int(blockIdx.x) < disp_ctas) gin_first_p2p_ni(a, s_q, s_sc, s_rowk, s_dstk, disp_ctas);
      }
    }
#endif
    if (!did_gin_first && int(blockIdx.x) < disp_ctas) {
      const size_t sender_off = size_t(a.rank) * PS;
      for (int t = int(blockIdx.x); t < a.T; t += disp_ctas) {
        if (warp < TOPK) {
          const int e = route(a, s_rt, t * TOPK + warp);
          int slot = 0;
          if (e >= 0)
            for (int u = lane; u < t * TOPK; u += 32) slot += route_in(a, s_rt, u, e, e + 1);
          int pre = 0;
          if (e >= 0) {
            const int lo = (e / EL) * EL;
            for (int u = lane; u < nitems; u += 32) pre += route_in(a, s_rt, u, lo, e);
          }
#pragma unroll
          for (int o = 16; o; o >>= 1) {
            slot += __shfl_xor_sync(0xffffffffu, slot, o);
            pre += __shfl_xor_sync(0xffffffffu, pre, o);
          }
          if (lane == 0) {
            if (e < 0) {
              s_rowk[warp] = -1;
            } else {
              const int dst = e / EL;
              const int pk = pre + slot;
              s_pk[warp] = pk;
              s_rowk[warp] = pk;
              s_dstk[warp] = dst;
#if MEGAMOE_SM120_GIN_DEVICE
              if (is_gin(a, dst)) a.gin.cidx[t * TOPK + warp] = pk;
              uint8_t* rec = is_gin(a, dst) ? a.gin.stage_row + (size_t(dst) * PS + pk) * RX
                                            : a.peers.pool[dst] + (sender_off + size_t(pk)) * RX;
#else
              uint8_t* rec = a.peers.pool[dst] + (sender_off + size_t(pk)) * RX;
#endif
              *reinterpret_cast<int*>(rec + XB + sf_rx(H)) = t * 8 + warp;
            }
          }
        }
        for (int g0 = 0; g0 < H / kSfVec; g0 += kDispGroups) {
          const int cg = min(kDispGroups, H / kSfVec - g0);
          quant_or_repack_chunk(a, t, g0, cg, ginv1, s_q, s_sc);
          __syncthreads();
          const int nq = cg * kSfVec / kXB / 16, nsc = (cg + 15) / 16, per = nq + nsc;
          const int oq = g0 * kSfVec / kXB / 16, os = g0 / 16;
          for (int u = int(threadIdx.x); u < TOPK * per; u += blockDim.x) {
            const int k = u / per, q = u % per;
            if (s_rowk[k] < 0) continue;
            const int dst = s_dstk[k];
#if MEGAMOE_SM120_GIN_DEVICE
            const bool gdst = is_gin(a, dst);
            uint8_t* dx = gdst ? a.gin.stage_row + (size_t(dst) * PS + s_pk[k]) * RX
                               : a.peers.pool[dst] + (sender_off + size_t(s_rowk[k])) * RX;
            const bool wt = kA4 && !gdst && (dst != a.rank);
#else
            uint8_t* dx = a.peers.pool[dst] + (sender_off + size_t(s_rowk[k])) * RX;
            const bool wt = kA4 && (dst != a.rank);
#endif
            uint8_t* ds = dx + XB;
            if (q < nq)
              st_p2p_v4(reinterpret_cast<uint4*>(dx) + oq + q,
                        reinterpret_cast<const uint4*>(s_q)[q], wt);
            else
              st_p2p_v4(reinterpret_cast<uint4*>(ds) + os + (q - nq),
                        reinterpret_cast<const uint4*>(s_sc)[q - nq], wt);
          }
          __syncthreads();
        }
      }
    }
    if (int(blockIdx.x) < ndisp) {
      if (int(blockIdx.x) != route_block) __threadfence_system();
      __syncthreads();
      SM120_STAMP(1);
      if (threadIdx.x == 0) s_item = (atomic_inc_acq_rel_gpu(ctr + kCtrDispatch) == ndisp - 1);
      __syncthreads();
      if (s_item) {
        if (int(threadIdx.x) < W) {
          const int d = (a.rank + 1 + int(threadIdx.x)) % W;
          if (!is_gin(a, d)) st_release_sys(a.peers.recv_flag[d] + a.rank, epoch);
        }
#if MEGAMOE_SM120_GIN_DEVICE
        if (a.gin.mask && !did_gin_first) {
          if (a.gin.flags & kNicMultiWarp)
            send_gin_rows_mw(a, rhalf);
          else
            send_gin_rows_warp(a, rhalf, kGate && (a.gin.flags & kNicHighFanout) != 0);
        }
#endif
        if (threadIdx.x == 0) {
          if constexpr (!kGate) {
            if (a.gin.flags & kNicWaitPf) st_release_gpu(ctr + kCtrPfGo, epoch);
          }
          if (!did_gin_first) SM120_STAMP(12);
        }
      }
      __syncthreads();
    }
  }

  // ---------------- Phase 3: Wait for routing & build compact per-expert map
  {
    const bool ok = wait_peers(a, a.peers.route_flag[a.rank], epoch, kFlagRoute, kSigRoute,
                               kErrRouteWait, a.gin.base_mask, 0u, a.gin.base_nctx,
                               [ctr](int w) { return gin_cum(ctr)[w] + 1ull; });
    if (threadIdx.x == 0) s_ok = ok;
  }
  __syncthreads();
  SM120_STAMP(9);
  if (!s_ok) goto exit_kernel;

  {
    const int* rsrc = a.peers.route[a.rank] + rhalf;
    if ((EL & 3) == 0 && (rhalf & 3) == 0) {
      const int el4 = EL >> 2;
      for (int u = int(threadIdx.x); u < W * el4; u += blockDim.x) {
        const int w = u / el4, e0 = (u % el4) << 2;
        const uint4 v = __ldcv(reinterpret_cast<const uint4*>(rsrc + w * EL + e0));
#if MEGAMOE_SM120_GIN_DEVICE
        if (e0 == 0) {
          if (v.x & kRouteBitAllGin) atomicOr(&m.rx_gin_mask, 1u << w);
          if (v.x & kRouteBitChunked) atomicOr(&m.ch_mask, 1u << w);
          if (v.x & kRouteBitNctx2) atomicOr(&m.rx_nctx2_mask, 1u << w);
        }
        m.cnt[w][e0] = static_cast<uint16_t>(v.x & kRouteCntMask);
#else
        m.cnt[w][e0] = static_cast<uint16_t>(v.x);
#endif
        m.cnt[w][e0 + 1] = static_cast<uint16_t>(v.y);
        m.cnt[w][e0 + 2] = static_cast<uint16_t>(v.z);
        m.cnt[w][e0 + 3] = static_cast<uint16_t>(v.w);
      }
    } else {
      for (int u = int(threadIdx.x); u < W * EL; u += blockDim.x) {
        const int w = u / EL, el = u % EL;
        const uint32_t raw = static_cast<uint32_t>(__ldcv(rsrc + u));
#if MEGAMOE_SM120_GIN_DEVICE
        if (el == 0) {
          if (raw & kRouteBitAllGin) atomicOr(&m.rx_gin_mask, 1u << w);
          if (raw & kRouteBitChunked) atomicOr(&m.ch_mask, 1u << w);
          if (raw & kRouteBitNctx2) atomicOr(&m.rx_nctx2_mask, 1u << w);
        }
        m.cnt[w][el] = static_cast<uint16_t>(raw & kRouteCntMask);
#else
        m.cnt[w][el] = static_cast<uint16_t>(raw);
#endif
      }
    }
#if !FLASHINFER_MEGAMOE_SM120_GIN
    if (int(threadIdx.x) < W) s_nc[threadIdx.x] = __ldcv(rsrc + W * EL + threadIdx.x);
#endif
  }
  __syncthreads();

  // Warp 0 builds m.ne / m.tiles_prefix / (defer_p2p) / m.lag / m.drain; warp 1 builds m.pk_off.
  if (warp == 1 && lane < W) {
    uint16_t acc = 0;
    for (int el = 0; el < EL; ++el) {
      m.pk_off[lane][el] = acc;
      acc = static_cast<uint16_t>(acc + m.cnt[lane][el]);
    }
  }
  if (warp == 0) {
    int tiles_sum = 0;
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
    int gin_sum = 0, p2p_sum = 0;
    const bool defer = rx_gin_mask_of(m) && W > 16 && NT >= 4 && I >= 2048 &&
                       size_t(EL) * 3 * H * I / 2 <= (size_t(112) << 20);
#endif
    for (int base = 0; base < EL; base += 32) {
      const int el = base + lane;
      int n = 0;
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
      int ng = 0;
#endif
      if (el < EL) {
        for (int w = 0; w < W; ++w) {
          const int c = int(m.cnt[w][el]);
          n += c;
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
          if (is_rx_gin(m, w)) ng += c;
#endif
        }
      }
      int incl = (n + kTileN - 1) / kTileN;
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
      int gin_incl = (ng + kTileN - 1) / kTileN;
      int p2p_incl = incl - gin_incl;
#endif
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
        const int vg = __shfl_up_sync(0xffffffffu, gin_incl, o);
        const int vp = __shfl_up_sync(0xffffffffu, p2p_incl, o);
        if (lane >= o) {
          gin_incl += vg;
          p2p_incl += vp;
        }
#endif
      }
      if (el < EL) {
        m.ne[el] = n;
        m.tiles_prefix[el + 1] = tiles_sum + incl;
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
        m.gin_prefix[el + 1] = static_cast<uint16_t>(gin_sum + gin_incl);
        m.p2p_prefix[el + 1] = static_cast<uint16_t>(p2p_sum + p2p_incl);
#endif
      }
      tiles_sum += __shfl_sync(0xffffffffu, incl, 31);
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
      gin_sum += __shfl_sync(0xffffffffu, gin_incl, 31);
      p2p_sum += __shfl_sync(0xffffffffu, p2p_incl, 31);
#endif
    }
    if (lane == 0) {
      const int nblk1 = 2 * I / kRowsPerItem, nblk2 = H / kRowsPerItem;
      const int lag0 = min(tiles_sum, (int(gridDim.x) + nblk1 - 1) / nblk1);
      const bool p2p_lag = p2p_ch && (45ll * a.T * TOPK * (1 + 2 * kXB) <= 3ll * kXB * EL * I);
      const int lag1 =
          min(lag0, max(1, max(p2p_lag ? (int(gridDim.x) + nblk1 + nblk2 - 1) / (nblk1 + nblk2) + 1
                                       : int(gridDim.x) / (nblk1 + nblk2),
                               int(gridDim.x) / (2 * nblk2))));
      m.tiles_prefix[0] = 0;
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
      m.gin_prefix[0] = 0;
      m.p2p_prefix[0] = 0;
      m.defer_p2p = (defer && p2p_sum > 0 && tiles_sum >= 8 * EL) ? 1 : 0;
#endif
      int eff_lag = lag0;
      bool p2p_nodrain = false;
      if (p2p_ch && !a.gin.mask && tiles_sum >= 2 * lag0) {
        if constexpr (kComb != 0) {
          eff_lag = min(tiles_sum, max(lag0 * 2, (tiles_sum + 1) / 2));
          p2p_nodrain = true;
        } else if (size_t(a.T) * TOPK * H * 2 >= (12ull << 20)) {
          eff_lag = lag1;
          p2p_nodrain = true;
        }
      }
      if (a.gin.mask) {
        if constexpr (kGate) {
          const int c0 =
#if FLASHINFER_MEGAMOE_SM120_MAX_WORLD > 16
              m.defer_p2p ? int(m.gin_prefix[chunk_first(1, EL)]) :
#endif
                          m.tiles_prefix[chunk_first(1, EL)];
          if (c0 < lag0) eff_lag = min(lag0, max(1, c0));
        } else if (__popc(a.gin.mask) > kNicHighFanoutPeers && nblk2 > nblk1 &&
                   tiles_sum >= 2 * lag1 && a.T * TOPK >= 6 * W) {
          const int el_cand = min(lag0, max(lag1, tiles_sum / 4));
          if (int(gridDim.x) - el_cand * nblk1 >= 2 * nblk2) eff_lag = el_cand;
        }
      }
      m.lag = eff_lag;
      m.drain = p2p_nodrain ? 0 : max(0, min(eff_lag - lag1, tiles_sum - eff_lag));
      s_ntiles = tiles_sum;
    }
  }
  __syncthreads();
  SM120_STAMP(10);

  // Prefetch this CTA's static first work item while rows are in flight.
  prefetch_first_item<NT>(a, m, epoch, p2p_ch, npush, nqcta);
  SM120_STAMP(11);

  // ---------------- Phase 4: Wait for dispatch rows (with optional wait-window prefetch)
  {
    const int nsm_pf = max(1, nsm / 4);
#if MEGAMOE_SM120_GIN_DEVICE
    if (!poller &&
        ((a.gin.flags & (kNicWaitPf | kNicGateWaitPf)) || (!p2p_ch && !a.gin.mask && a.T >= 2)) &&
        int(blockIdx.x) >= int(gridDim.x) - 1 - nsm_pf) {
      prefetch_wait_fc1(a, m, epoch, nsm_pf, !a.gin.mask || (!kGate && (a.gin.flags & kNicWaitPf)),
                        kGate && (a.gin.flags & kNicGateWaitPf) != 0);
    }
#else
    if (!poller && !p2p_ch && a.T >= 2 && int(blockIdx.x) >= int(gridDim.x) - 1 - nsm_pf) {
      prefetch_wait_fc1(a, m, epoch, nsm_pf, true, false);
    }
#endif
  }
  {
    bool chunk_ok = true;
    if (!kGate && poller && int(threadIdx.x) < W) {
      const int w = int(threadIdx.x);
#if MEGAMOE_SM120_GIN_DEVICE
      if (is_rx_gin(m, w) && is_rx_ch(m, w)) {
        const int n = int(m.pk_off[w][EL - 1]) + int(m.cnt[w][EL - 1]);
        const int ctx = rx_gin_ctx(a, m, w);
        for (int c = 0; c < kDispChunks; ++c) {
          const int e0 = chunk_first(c, EL), e1 = chunk_first(c + 1, EL);
          const int rows = (e1 < EL ? int(m.pk_off[w][e1]) : n) - int(m.pk_off[w][e0]);
          if (rows > 0 && !gin_wait(a, kSigChunk + c * kMaxWorld + w, w,
                                    gin_cum(ctr)[(3 + c) * kMaxWorld + w] + rows, ctx)) {
            chunk_ok = false;
            break;
          }
        }
      }
#elif !FLASHINFER_MEGAMOE_SM120_GIN
      const int nc_w = s_nc[w];
      if (nc_w > 1) {
        for (int c = 1; c < nc_w; ++c) {
          if (!wait_ge(a.peers.recv_flag[a.rank] + c * W + w, epoch, true)) {
            chunk_ok = false;
            break;
          }
        }
      }
#endif
    }
    const bool ok = wait_peers(
        a, a.peers.recv_flag[a.rank], epoch, kFlagRows, kSigDispatch, kErrDispatchWait,
        rx_gin_mask_of(m), rx_nctx2_mask_of(m), a.gin.raw_nctx,
        [ctr, EL](int w) {
#if MEGAMOE_SM120_GIN_DEVICE
          const int n = int(m.pk_off[w][EL - 1]) + int(m.cnt[w][EL - 1]);
          return gin_cum(ctr)[kMaxWorld + w] + (is_rx_ch(m, w) ? 0ull : (unsigned long long)n);
#else
          (void)ctr;
          (void)m;
          (void)EL;
          (void)w;
          return 0ull;
#endif
        },
        chunk_ok);
    if (threadIdx.x == 0) s_ok = ok;
  }
  __syncthreads();
#if !FLASHINFER_MEGAMOE_SM120_GIN
  if (p2p_ch && warp == 0) {
    int el1 = EL;
    const int nc_l = lane < W ? s_nc[lane] : 1;
    if (nc_l > 1) el1 = p2p_chunk_first(1, EL, nc_l);
#pragma unroll
    for (int o = 16; o; o >>= 1) el1 = min(el1, __shfl_xor_sync(0xffffffffu, el1, o));
    if (lane == 0) s_rdy = el1;
    __syncwarp();
  }
  __syncthreads();
#endif
  SM120_STAMP(2);
  if (!s_ok) goto exit_kernel;

  // ---------------- Phase 5: Persistent FC1 + FC2 work queue
  {
    const int nblk1 = 2 * I / kRowsPerItem, nblk2 = H / kRowsPerItem;
    const int ntiles = m.tiles_prefix[EL];
    const int n1 = ntiles * nblk1, n2 = ntiles * nblk2;
    const uint8_t* pool = a.peers.pool[a.rank];
    const int g = lane / 4, c = lane % 4;
    const int qbase = p2p_ch ? int(gridDim.x) - npush : int(gridDim.x);
    bool first = !(p2p_ch && int(blockIdx.x) < npush);
    bool did_p2p_comb = false;
#if MEGAMOE_SM120_GIN_DEVICE
    bool chunks = false;
    if (kGate && !p2p_ch && warp == 0) {
      chunks = (m.ch_mask != 0u);
    }
#endif
    while (true) {
      if (!kGate) {
        if (threadIdx.x == 0)
          s_item = first ? first_item(blockIdx.x, gridDim.x)
                         : int(gridDim.x) + atomicAdd(ctr + kCtrQueue, 1);
      } else if (warp == 0) {
        int it = __shfl_sync(0xffffffffu,
                             lane == 0 ? (first ? first_item(blockIdx.x, gridDim.x)
                                                : qbase + atomicAdd(ctr + kCtrQueue, 1))
                                       : 0,
                             0);
#if !FLASHINFER_MEGAMOE_SM120_GIN
        if (p2p_ch && it < n1 + n2) {
          bool l1_g;
          int tg_g, rb_g;
          item_decode(it, ntiles, nblk1, nblk2, m.lag, m.drain, l1_g, tg_g, rb_g);
          if (l1_g) {
            int el_g, tile_g_unused;
            decode_tile(m, EL, tg_g, el_g, tile_g_unused);
            if (el_g >= s_rdy) {
              const int r = wait_p2p_chunk(a, s_nc, el_g, epoch, lane);
              if (lane == 0) {
                if (r < 0) {
                  atomicExch(ctr + kCtrErr, kErrDispatchWait);
                  s_ok = 0;
                  it = n1 + n2;
                } else {
                  s_rdy = r;
                }
              }
            }
          }
        }
#elif MEGAMOE_SM120_GIN_DEVICE
        if (chunks && it < n1 + n2) {
          const int r = gate_item(a, m, it, nblk1, nblk2, s_rdy, lane);
          if (lane == 0) {
            if (r < 0) {
              atomicExch(ctr + kCtrErr, kErrDispatchWait);
              s_ok = 0;
              it = n1 + n2;
            } else {
              s_rdy = r;
            }
          }
        }
#endif
        if (lane == 0) s_item = it;
      }
      first = false;
      __syncthreads();
      const int item = s_item;
      if (item >= n1 + n2) break;
      if (__builtin_expect(a.stamps != nullptr, 0) && threadIdx.x == 0) s_st[7] += 1;

      bool l1;
      int tile_g, rb;
      item_decode(item, ntiles, nblk1, nblk2, m.lag, m.drain, l1, tile_g, rb);
      int el, tile;
      decode_tile(m, EL, tile_g, el, tile);
      const int ntok = min(kTileN, m.ne[el] - tile * kTileN);
      if constexpr (!kA4) xg.ntok = ntok;

      if (!l1) {
        const unsigned long long tw0 =
            (__builtin_expect(a.stamps != nullptr, 0) && threadIdx.x == 0) ? gtime() : 0ull;
        if (threadIdx.x == 0) {
          if (!wait_ge(ctr + kCtrL1 + tile_g, nblk1, false)) {
            atomicExch(ctr + kCtrErr, kErrL1Wait);
            s_ok = 0;
          }
        }
        const bool meta_ready = !p2p_ch || (el < s_rdy);
        const int tk = int(threadIdx.x) - 32;
        if (tk >= 0 && tk < ntok) {
          int w, i;
          token_src(a, m, el, tile * kTileN + tk, w, i);
          s_tok.c.w[tk] = w;
          const int pk = int(m.pk_off[w][el]) + i;
#if MEGAMOE_SM120_GIN_DEVICE
          if (is_rx_gin(m, w)) {
            s_tok.c.p[tk] = pk;
          } else
#endif
              if (meta_ready) {
            const int meta =
                *reinterpret_cast<const int*>(pool + (size_t(w) * PS + pk) * RX + XB + sf_rx(H));
            s_tok.c.p[tk] = (meta / 8) * TOPK + (meta % 8);
          } else {
            s_tok.c.p[tk] = pk;
          }
        }
        __syncthreads();
        if (__builtin_expect(a.stamps != nullptr, 0) && threadIdx.x == 0) {
          const unsigned long long now = gtime();
          s_st[6] += now - tw0;
          if (!s_st[14]) s_st[14] = now;
        }
        if (!s_ok) goto exit_kernel;
        if (!meta_ready && tk >= 0 && tk < ntok) {
          const int w = s_tok.c.w[tk];
          const int pk = s_tok.c.p[tk];
          const int meta = ld_acquire_gpu(
              reinterpret_cast<const int*>(pool + (size_t(w) * PS + pk) * RX + XB + sf_rx(H)));
          s_tok.c.p[tk] = (meta / 8) * TOPK + (meta % 8);
        }
      }

      float acc[kNbPerWarp][NT][4];
      const int nb0 = (rb * kRowsPerItem) / 16 + warp * kNbPerWarp;

      if (l1) {
        if (int(threadIdx.x) < kTileN) {
          const int tk = int(threadIdx.x) < ntok ? int(threadIdx.x) : 0;
          int w, i;
          token_src(a, m, el, tile * kTileN + tk, w, i);
          s_tok.xrow[threadIdx.x] = pool + (size_t(w) * PS + int(m.pk_off[w][el]) + i) * RX;
        }
        __syncthreads();
        const uint32_t* xr[NT];
        const uint32_t* xs[NT];
#pragma unroll
        for (int s = 0; s < NT; ++s) {
          const uint8_t* row = s_tok.xrow[s * kTile + g];
          xr[s] = reinterpret_cast<const uint32_t*>(row);
          xs[s] = reinterpret_cast<const uint32_t*>(row + XB);
        }
        item_gemm<NT>(acc, w13_of(a, el), ws13_of(a, el), nb0, H, xr, xs, lane, s_tok.xrow, ntok,
                      st_base, mbar_base, s_xseq, xg);
        __syncthreads();

        // FC1 SwiGLU -> conflict-free float s_fc1[kTileN][68] -> 4 threads/token quad quant.
        float(*s_fc1)[68] = reinterpret_cast<float(*)[68]>(s_dyn);
        const float alpha1 = kNv ? a.alpha1[el] : 1.f;
#pragma unroll
        for (int jb = 0; jb < kNbPerWarp; ++jb) {
          const int col = (warp * kNbPerWarp + jb) * 8 + g;
#pragma unroll
          for (int th = 0; th < NT; ++th) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float gate = fminf(acc[jb][th][h] * alpha1, a.swiglu_limit);
              const float up =
                  fminf(fmaxf(acc[jb][th][2 + h] * alpha1, -a.swiglu_limit), a.swiglu_limit);
              s_fc1[th * 8 + 2 * c + h][col] = gate / (1.f + __expf(-gate)) * up;
            }
          }
        }
        __syncthreads();

        // 4 threads (q = 0..3) per token quantize all 64 inter channels of this FC1 item.
        if (int(threadIdx.x) < ntok * 4) {
          const int tk = int(threadIdx.x) >> 2, q = int(threadIdx.x) & 3;
          const uint32_t qmask = 0xfu << (lane & ~3);
          const size_t r = size_t(m.tiles_prefix[el]) * kTileN + size_t(tile) * kTileN + tk;
          const float4* f4_0 = reinterpret_cast<const float4*>(&s_fc1[tk][q * 8]);
          const float4* f4_1 = reinterpret_cast<const float4*>(&s_fc1[tk][32 + q * 8]);
          const float4 a00 = f4_0[0], a01 = f4_0[1];
          const float4 a10 = f4_1[0], a11 = f4_1[1];
          float v0[8] = {a00.x, a00.y, a00.z, a00.w, a01.x, a01.y, a01.z, a01.w};
          float v1[8] = {a10.x, a10.y, a10.z, a10.w, a11.x, a11.y, a11.z, a11.w};
          float am0 = 0.f, am1 = 0.f;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            am0 = fmaxf(am0, fabsf(v0[u]));
            am1 = fmaxf(am1, fabsf(v1[u]));
          }
          am0 = fmaxf(am0, __shfl_xor_sync(qmask, am0, 1));
          am1 = fmaxf(am1, __shfl_xor_sync(qmask, am1, 1));
          if constexpr (!kNv) {
            am0 = fmaxf(am0, __shfl_xor_sync(qmask, am0, 2));
            am1 = fmaxf(am1, __shfl_xor_sync(qmask, am1, 2));
          }
          if constexpr (!kA4) {
            uint8_t sc0, sc1;
            const float inv0 = ue8m0_inv(am0, 448.f, sc0);
            const float inv1 = ue8m0_inv(am1, 448.f, sc1);
            const uint32_t e0 = cvt_e4m3x4(v0[0] * inv0, v0[2] * inv0, v0[4] * inv0, v0[6] * inv0);
            const uint32_t o0 = cvt_e4m3x4(v0[1] * inv0, v0[3] * inv0, v0[5] * inv0, v0[7] * inv0);
            const uint32_t e1 = cvt_e4m3x4(v1[0] * inv1, v1[2] * inv1, v1[4] * inv1, v1[6] * inv1);
            const uint32_t o1 = cvt_e4m3x4(v1[1] * inv1, v1[3] * inv1, v1[5] * inv1, v1[7] * inv1);
            uint32_t* d = reinterpret_cast<uint32_t*>(a.inter + r * size_t(I)) + (rb & ~3) * 16 +
                          q * 16 + (rb & 3) * 4;
            *reinterpret_cast<uint4*>(d) = make_uint4(e0, o0, e1, o1);
            if (q == 0)
              reinterpret_cast<uint16_t*>(a.inter_s + r * (I / 128))[rb] =
                  uint16_t(sc0) | (uint16_t(sc1) << 8);
          } else {
            uint8_t sc0, sc1;
            float inv0, inv1;
            if constexpr (kNv) {
              const __nv_fp8_storage_t f0 =
                  __nv_cvt_float_to_fp8(am0 * (ginv2 * (1.f / 6.f)), __NV_SATFINITE, __NV_E4M3);
              const __nv_fp8_storage_t f1 =
                  __nv_cvt_float_to_fp8(am1 * (ginv2 * (1.f / 6.f)), __NV_SATFINITE, __NV_E4M3);
              const float s0 = __half2float(__half(__nv_cvt_fp8_to_halfraw(f0, __NV_E4M3)));
              const float s1 = __half2float(__half(__nv_cvt_fp8_to_halfraw(f1, __NV_E4M3)));
              inv0 = s0 > 0.f ? __fdividef(ginv2, s0) : 0.f;
              inv1 = s1 > 0.f ? __fdividef(ginv2, s1) : 0.f;
              sc0 = uint8_t(f0);
              sc1 = uint8_t(f1);
            } else {
              inv0 = ue8m0_inv(am0, 6.f, sc0);
              inv1 = ue8m0_inv(am1, 6.f, sc1);
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
              v0[u] *= inv0;
              v1[u] *= inv1;
            }
            const uint32_t w0 = cvt_e2m1x8(v0), w1 = cvt_e2m1x8(v1);
            uint32_t* d = reinterpret_cast<uint32_t*>(a.inter + r * (size_t(I) / 2)) +
                          (rb / 4) * 32 + q * 8 + (rb % 4) * 2;
            *reinterpret_cast<uint2*>(d) = make_uint2(w0, w1);
            if constexpr (kNv) {
              const uint32_t sc0_hi = __shfl_xor_sync(qmask, uint32_t(sc0), 2);
              const uint32_t sc1_hi = __shfl_xor_sync(qmask, uint32_t(sc1), 2);
              if (q == 0)
                a.inter_s[r * (I / 64) + rb] =
                    uint32_t(sc0) | (sc0_hi << 8) | (uint32_t(sc1) << 16) | (sc1_hi << 24);
            } else {
              if (q == 0)
                reinterpret_cast<uint16_t*>(a.inter_s + r * (I / 128))[rb] =
                    uint16_t(sc0) | (uint16_t(sc1) << 8);
            }
          }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(ctr + kCtrL1 + tile_g, 1);
        SM120_STAMP(13);
      } else {
        const uint32_t* xr[NT];
        const uint32_t* xs[NT];
#pragma unroll
        for (int s = 0; s < NT; ++s) {
          const int jt = tile * kTileN + (s * 8 + g < ntok ? s * 8 + g : 0);
          const size_t r = size_t(m.tiles_prefix[el]) * kTileN + jt;
          xr[s] = reinterpret_cast<const uint32_t*>(a.inter + r * act_bytes(I));
          xs[s] = a.inter_s + r * (I / kSfPer);
        }
        if constexpr (NT == 3) {
          if (int(threadIdx.x) < kTileN) {
            const size_t r = size_t(m.tiles_prefix[el]) * kTileN + size_t(tile) * kTileN +
                             (int(threadIdx.x) < ntok ? int(threadIdx.x) : 0);
            s_fc2_xrow[threadIdx.x] = a.inter + r * act_bytes(I);
          }
          __syncthreads();
        }
        item_gemm<NT>(acc, w2_of(a, el), ws2_of(a, el), nb0, I, xr, xs, lane, s_fc2_xrow, ntok,
                      st_base, mbar_base, s_xseq, xg);
        __syncthreads();

        // FC2 epilogue: warp-packed BF16 (kComb==0) or warp-packed FP8 E4M3 + fp32 scale
        // (kComb!=0) on W4A4 and W4A8 NT>=4; float s_tile fallback on W4A8 NT<=3 (keeps 128-reg
        // store schedule spill-free).
        constexpr int kFc2Fp8Words = kRowsPerItem / 4;  // 32 u32 = 128 FP8 bytes
        constexpr int kFc2Fp8Stride =
            kFc2Fp8Words + 4;                        // [0..31] fp8, [32] f32 scale, [33..35] pad
        constexpr int kFc2WamaxStride = kWarps + 4;  // 12 floats/token (bank-conflict-free)
        static_assert(
            kTileN * (kFc2Fp8Stride * sizeof(uint32_t) + kFc2WamaxStride * sizeof(float)) <=
                tile_smem_bytes<kTileN>(),
            "s_fc2_fp8 + s_wamax exceeds tile_smem_bytes");
        uint32_t(*s_fc2)[68] = reinterpret_cast<uint32_t(*)[68]>(s_dyn);
        uint32_t(*s_fc2_fp8)[kFc2Fp8Stride] = reinterpret_cast<uint32_t(*)[kFc2Fp8Stride]>(s_dyn);
        float(*s_wamax)[kFc2WamaxStride] =
            reinterpret_cast<float(*)[kFc2WamaxStride]>(s_fc2_fp8 + kTileN);
        float(*s_tile)[kRowsPerItem] = reinterpret_cast<float(*)[kRowsPerItem]>(s_dyn);
        const float alpha2 = kNv ? a.alpha2[el] : 1.f;
        if constexpr (kPackFc2) {
          const bool odd = (g & 1) != 0;
          const int col_pair = warp * 8 + (odd ? 4 : 0) + (g >> 1);
#pragma unroll
          for (int th = 0; th < NT; ++th) {
            const float v00 = acc[0][th][0] * alpha2, v01 = acc[0][th][1] * alpha2;
            const float v10 = acc[0][th][2] * alpha2, v11 = acc[0][th][3] * alpha2;
            const float p0 = __shfl_xor_sync(0xffffffffu, odd ? v00 : v10, 4);
            const float p1 = __shfl_xor_sync(0xffffffffu, odd ? v01 : v11, 4);
            const __nv_bfloat162 b0 =
                odd ? __floats2bfloat162_rn(p0, v10) : __floats2bfloat162_rn(v00, p0);
            const __nv_bfloat162 b1 =
                odd ? __floats2bfloat162_rn(p1, v11) : __floats2bfloat162_rn(v01, p1);
            s_fc2[th * 8 + 2 * c][col_pair] = *reinterpret_cast<const uint32_t*>(&b0);
            s_fc2[th * 8 + 2 * c + 1][col_pair] = *reinterpret_cast<const uint32_t*>(&b1);
          }
        } else if constexpr (kPackFc2Fp8) {
#pragma unroll
          for (int th = 0; th < NT; ++th) {
            const float v00 = acc[0][th][0] * alpha2, v01 = acc[0][th][1] * alpha2;
            const float v10 = acc[0][th][2] * alpha2, v11 = acc[0][th][3] * alpha2;
            float m0 = fmaxf(fabsf(v00), fabsf(v10));
            float m1 = fmaxf(fabsf(v01), fabsf(v11));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
            if (g == 0) {
              s_wamax[th * 8 + 2 * c][warp] = m0;
              s_wamax[th * 8 + 2 * c + 1][warp] = m1;
            }
          }
          __syncthreads();
          const int odd = g & 1;
          const int hi = (g >> 1) & 1;
          const int col_quad = warp * 4 + (g >> 2) + hi * 2;
#pragma unroll
          for (int th = 0; th < NT; ++th) {
            const int t0 = th * 8 + 2 * c;
            float amax0 = s_wamax[t0][g];
            float amax1 = s_wamax[t0 + 1][g];
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 4));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 4));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 8));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 8));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 16));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 16));
            if (warp == 0 && g == 0) {
              s_fc2_fp8[t0][kFc2Fp8Words] = __float_as_uint(amax0 * (1.f / 448.f));
              s_fc2_fp8[t0 + 1][kFc2Fp8Words] = __float_as_uint(amax1 * (1.f / 448.f));
            }
            const float inv0 = (amax0 > 0.f) ? (448.f / amax0) : 0.f;
            const float inv1 = (amax1 > 0.f) ? (448.f / amax1) : 0.f;
            const uint32_t b =
                cvt_e4m3x4(acc[0][th][0] * alpha2 * inv0, acc[0][th][1] * alpha2 * inv1,
                           acc[0][th][2] * alpha2 * inv0, acc[0][th][3] * alpha2 * inv1);
            const uint32_t p = __shfl_xor_sync(0xffffffffu, b, 4);
            const uint32_t h = odd ? __byte_perm(p, b, 0x7351) : __byte_perm(b, p, 0x6240);
            const uint32_t q = __shfl_xor_sync(0xffffffffu, h, 8);
            const uint32_t word = hi ? __byte_perm(q, h, 0x7632) : __byte_perm(h, q, 0x5410);
            s_fc2_fp8[t0 + odd][col_quad] = word;
          }
        } else {
#pragma unroll
          for (int jb = 0; jb < kNbPerWarp; ++jb) {
            const int col = (warp * kNbPerWarp + jb) * 16 + g;
#pragma unroll
            for (int th = 0; th < NT; ++th) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                s_tile[th * 8 + 2 * c + h][col] = acc[jb][th][h] * alpha2;
                s_tile[th * 8 + 2 * c + h][col + 8] = acc[jb][th][2 + h] * alpha2;
              }
            }
          }
        }
        __syncthreads();

        constexpr int kVec = (kComb == 0) ? (kRowsPerItem / 8) : (kRowsPerItem / 16);
        constexpr bool kStageP2pS = (kComb != 0) && (NT >= 2);
        const int sc_stride = (nblk2 + 3) & ~3;
        const size_t comb_r = (kComb == 0) ? size_t(H) : a.gin.comb_row;
        const uint32_t rmask_rx = rx_gin_mask_of(m);
        const bool has_p2p_peers = (W > 1) && (!rmask_rx || __popc(rmask_rx) < W - 1);
        const bool stage_p2p_s = kStageP2pS && has_p2p_peers && (a.gin.p2p_comb_s != nullptr) &&
                                 (size_t(a.T) * TOPK * nblk2 >= 16384ull);
        if constexpr (kSplitFc2) {
          if (rmask_rx) {
#if MEGAMOE_SM120_GIN_DEVICE
            if constexpr (kComb == 0) {
              for (int u = int(threadIdx.x); u < ntok * kVec; u += blockDim.x) {
                const int tk = u / kVec, q = u % kVec;
                const int w = s_tok.c.w[tk];
                if (!is_rx_gin(m, w)) continue;
                const uint4 out4 = reinterpret_cast<const uint4*>(&s_fc2[tk][0])[q];
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(a.gin.stage_comb) +
                                     (size_t(w) * TCAP * TOPK + s_tok.c.p[tk]) * H;
                st_p2p_v4(reinterpret_cast<uint4*>(dst + rb * kRowsPerItem + q * 8), out4, true);
              }
            } else {
              for (int u = int(threadIdx.x); u < ntok * kVec; u += blockDim.x) {
                const int tk = u / kVec, q = u % kVec;
                const int w = s_tok.c.w[tk];
                if (!is_rx_gin(m, w)) {
                  if (stage_p2p_s && w != a.rank && q == 0) {
                    a.gin.p2p_comb_s[(size_t(w) * TCAP * TOPK + s_tok.c.p[tk]) * sc_stride + rb] =
                        __uint_as_float(s_fc2_fp8[tk][kFc2Fp8Words]);
                  }
                  continue;
                }
                const uint4 out4 = reinterpret_cast<const uint4*>(&s_fc2_fp8[tk][0])[q];
                uint8_t* dst = reinterpret_cast<uint8_t*>(a.gin.stage_comb) +
                               (size_t(w) * TCAP * TOPK + s_tok.c.p[tk]) * comb_r;
                st_p2p_v4(reinterpret_cast<uint4*>(dst + rb * kRowsPerItem + q * 16), out4, true);
                if (q == 0) {
                  st_p2p_f32(reinterpret_cast<float*>(dst + H) + rb,
                             __uint_as_float(s_fc2_fp8[tk][kFc2Fp8Words]), true);
                }
              }
            }
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0) s_last = (atomicAdd(ctr + kCtrTile + tile_g, 1) == nblk2 - 1);
            __syncthreads();
            if (s_last) send_tile_combine<kTileN, kGate>(a, m, s_tok.c.w, s_tok.c.p, ntok);
#endif
            if constexpr (kComb == 0) {
              for (int u = int(threadIdx.x); u < ntok * kVec; u += blockDim.x) {
                const int tk = u / kVec, q = u % kVec;
                const int w = s_tok.c.w[tk];
                if (is_rx_gin(m, w)) continue;
                const uint4 out4 = reinterpret_cast<const uint4*>(&s_fc2[tk][0])[q];
                __nv_bfloat16* dst =
                    reinterpret_cast<__nv_bfloat16*>(a.peers.comb[w]) + size_t(s_tok.c.p[tk]) * H;
                st_p2p_v4(reinterpret_cast<uint4*>(dst + rb * kRowsPerItem + q * 8), out4,
                          w != a.rank);
              }
            } else {
              for (int u = int(threadIdx.x); u < ntok * kVec; u += blockDim.x) {
                const int tk = u / kVec, q = u % kVec;
                const int w = s_tok.c.w[tk];
                if (is_rx_gin(m, w)) continue;
                const uint4 out4 = reinterpret_cast<const uint4*>(&s_fc2_fp8[tk][0])[q];
                uint8_t* dst =
                    reinterpret_cast<uint8_t*>(a.peers.comb[w]) + size_t(s_tok.c.p[tk]) * comb_r;
                st_p2p_v4(reinterpret_cast<uint4*>(dst + rb * kRowsPerItem + q * 16), out4,
                          w != a.rank);
                if (q == 0 && !(stage_p2p_s && w != a.rank)) {
                  st_p2p_f32(reinterpret_cast<float*>(dst + H) + rb,
                             __uint_as_float(s_fc2_fp8[tk][kFc2Fp8Words]), w != a.rank);
                }
              }
              if (stage_p2p_s && s_last) {
                flush_p2p_comb_scales_ni(a, m, s_tok.c.w, s_tok.c.p, ntok, sc_stride);
              }
            }
            did_p2p_comb = true;
          } else {
            if constexpr (kComb == 0) {
              for (int u = int(threadIdx.x); u < ntok * kVec; u += blockDim.x) {
                const int tk = u / kVec, q = u % kVec;
                const int w = s_tok.c.w[tk];
                const uint4 out4 = reinterpret_cast<const uint4*>(&s_fc2[tk][0])[q];
                __nv_bfloat16* dst =
                    reinterpret_cast<__nv_bfloat16*>(a.peers.comb[w]) + size_t(s_tok.c.p[tk]) * H;
                st_p2p_v4(reinterpret_cast<uint4*>(dst + rb * kRowsPerItem + q * 8), out4,
                          w != a.rank);
              }
            } else {
              for (int u = int(threadIdx.x); u < ntok * kVec; u += blockDim.x) {
                const int tk = u / kVec, q = u % kVec;
                const int w = s_tok.c.w[tk];
                const uint4 out4 = reinterpret_cast<const uint4*>(&s_fc2_fp8[tk][0])[q];
                uint8_t* dst =
                    reinterpret_cast<uint8_t*>(a.peers.comb[w]) + size_t(s_tok.c.p[tk]) * comb_r;
                st_p2p_v4(reinterpret_cast<uint4*>(dst + rb * kRowsPerItem + q * 16), out4,
                          w != a.rank);
                if (q == 0) {
                  if (stage_p2p_s && w != a.rank) {
                    a.gin.p2p_comb_s[(size_t(w) * TCAP * TOPK + s_tok.c.p[tk]) * sc_stride + rb] =
                        __uint_as_float(s_fc2_fp8[tk][kFc2Fp8Words]);
                  } else {
                    st_p2p_f32(reinterpret_cast<float*>(dst + H) + rb,
                               __uint_as_float(s_fc2_fp8[tk][kFc2Fp8Words]), w != a.rank);
                  }
                }
              }
              if (stage_p2p_s) {
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) s_last = (atomicAdd(ctr + kCtrTile + tile_g, 1) == nblk2 - 1);
                __syncthreads();
                if (s_last) flush_p2p_comb_scales_ni(a, m, s_tok.c.w, s_tok.c.p, ntok, sc_stride);
              }
            }
            did_p2p_comb = true;
          }
        } else {
          if constexpr (kComb == 0) {
            for (int u = int(threadIdx.x); u < ntok * kVec; u += blockDim.x) {
              const int tk = u / kVec, q = u % kVec;
              const int w = s_tok.c.w[tk];
              uint4 out4;
              if constexpr (kPackFc2) {
                out4 = reinterpret_cast<const uint4*>(&s_fc2[tk][0])[q];
              } else {
                uint32_t pk[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                  const __nv_bfloat162 b2 = __floats2bfloat162_rn(s_tile[tk][q * 8 + 2 * p],
                                                                  s_tile[tk][q * 8 + 2 * p + 1]);
                  pk[p] = *reinterpret_cast<const uint32_t*>(&b2);
                }
                out4 = make_uint4(pk[0], pk[1], pk[2], pk[3]);
              }
              __nv_bfloat16* dst =
#if MEGAMOE_SM120_GIN_DEVICE
                  is_rx_gin(m, w)
                      ? reinterpret_cast<__nv_bfloat16*>(a.gin.stage_comb) +
                            (size_t(w) * TCAP * TOPK + s_tok.c.p[tk]) * H
                      :
#endif
                      reinterpret_cast<__nv_bfloat16*>(a.peers.comb[w]) + size_t(s_tok.c.p[tk]) * H;
              st_p2p_v4(reinterpret_cast<uint4*>(dst + rb * kRowsPerItem + q * 8), out4,
                        w != a.rank);
            }
          } else {
            for (int u = int(threadIdx.x); u < ntok * kVec; u += blockDim.x) {
              const int tk = u / kVec, q = u % kVec;
              const int w = s_tok.c.w[tk];
              const bool rx_gin = is_rx_gin(m, w);
              uint8_t* dst =
#if MEGAMOE_SM120_GIN_DEVICE
                  rx_gin
                      ? reinterpret_cast<uint8_t*>(a.gin.stage_comb) +
                            (size_t(w) * TCAP * TOPK + s_tok.c.p[tk]) * comb_r
                      :
#endif
                      reinterpret_cast<uint8_t*>(a.peers.comb[w]) + size_t(s_tok.c.p[tk]) * comb_r;
              float* sc_dst = (stage_p2p_s && !rx_gin && w != a.rank)
                                  ? (a.gin.p2p_comb_s +
                                     (size_t(w) * TCAP * TOPK + s_tok.c.p[tk]) * sc_stride + rb)
                                  : nullptr;
              if constexpr (kPackFc2Fp8) {
                const uint4 out4 = reinterpret_cast<const uint4*>(&s_fc2_fp8[tk][0])[q];
                st_p2p_v4(reinterpret_cast<uint4*>(dst + rb * kRowsPerItem + q * 16), out4,
                          w != a.rank);
                if (q == 0) {
                  const float sc = __uint_as_float(s_fc2_fp8[tk][kFc2Fp8Words]);
                  if (sc_dst)
                    *sc_dst = sc;
                  else
                    st_p2p_f32(reinterpret_cast<float*>(dst + H) + rb, sc, w != a.rank);
                }
              } else {
                store_fc2_fp8_vec16(dst, H, rb, q, lane, s_tile[tk], w != a.rank, sc_dst);
              }
            }
          }
          if (!rmask_rx) {
            if constexpr (kStageP2pS) {
              if (stage_p2p_s) {
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) s_last = (atomicAdd(ctr + kCtrTile + tile_g, 1) == nblk2 - 1);
                __syncthreads();
                if (s_last) flush_p2p_comb_scales_ni(a, m, s_tok.c.w, s_tok.c.p, ntok, sc_stride);
              }
            }
            did_p2p_comb = true;
          } else {
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0) s_last = (atomicAdd(ctr + kCtrTile + tile_g, 1) == nblk2 - 1);
            __syncthreads();
            if (s_last) {
#if MEGAMOE_SM120_GIN_DEVICE
              send_tile_combine<kTileN, kGate>(a, m, s_tok.c.w, s_tok.c.p, ntok);
#endif
              if constexpr (kStageP2pS) {
                if (stage_p2p_s) {
                  flush_p2p_comb_scales_ni(a, m, s_tok.c.w, s_tok.c.p, ntok, sc_stride);
                  __threadfence_system();
                  __syncthreads();
                }
              }
            }
            if (threadIdx.x == 0) s_item = (atomicAdd(ctr + kCtrL2Done, 1) == n2 - 1);
            __syncthreads();
            if (s_item && int(threadIdx.x) < W && !is_rx_gin(m, int(threadIdx.x))) {
              st_release_sys(a.peers.comb_flag[threadIdx.x] + a.rank, epoch);
              SM120_STAMP(15);
            }
          }
        }
      }
      __syncthreads();
    }
    if (!s_ok) goto exit_kernel;
    if (kSplitFc2 || !rx_gin_mask_of(m)) {
      if (did_p2p_comb) __threadfence_system();
      __syncthreads();
      if (threadIdx.x == 0) s_item = (atomicAdd(ctr + kCtrL2Done, 1) == int(gridDim.x) - 1);
      __syncthreads();
      if (s_item && int(threadIdx.x) < W) {
        const int d = (a.rank + 1 + int(threadIdx.x)) % W;
        if (!is_rx_gin(m, d)) {
          st_release_sys(a.peers.comb_flag[d] + a.rank, epoch);
          SM120_STAMP(15);
        }
      }
    } else if (rx_gin_mask_of(m) && n2 == 0 && blockIdx.x == 0 && int(threadIdx.x) < W) {
      const int w = int(threadIdx.x);
      __threadfence_system();
      if (!is_rx_gin(m, w)) st_release_sys(a.peers.comb_flag[w] + a.rank, epoch);
    }
    SM120_STAMP(3);
  }

  // ---------------- Phase 6: True streaming combine (overlapped poller + warp workers)
  {
    const int n2_total = m.tiles_prefix[EL] * (H / kRowsPerItem);
    const int l2_target = (kSplitFc2 || !rx_gin_mask_of(m)) ? int(gridDim.x) : n2_total;
    const uint32_t all_mask = (W == 32) ? 0xffffffffu : ((1u << W) - 1u);
    if (!rt_loaded) load_routes(a, s_rt);
    if (threadIdx.x == 0) s_comb_poller = (atomicCAS(ctr + kCtrCombLock, 0, 1) == 0);
    __syncthreads();
    const bool comb_poller_cta = (s_comb_poller != 0);
    if (comb_poller_cta && warp == 0) {
      const bool ok = poll_combine_peers<kGate>(a, ctr + kCtrNcopy, epoch);
      if (lane == 0 && !ok) s_ok = 0;
      SM120_STAMP(4);
    } else if (s_ok) {
      if (!comb_poller_cta) {
        if (threadIdx.x == 0 && l2_target > 0 && ld_acquire_gpu(ctr + kCtrL2Done) < l2_target) {
          const uint64_t tw0 = gtime();
          while (ld_acquire_gpu(ctr + kCtrL2Done) < l2_target) {
            if (*reinterpret_cast<volatile int*>(ctr + kCtrErr) != 0 || gtime() - tw0 > kSpinNs) {
              atomicExch(ctr + kCtrErr, kErrCombineWait);
              s_ok = 0;
              break;
            }
            __nanosleep(64);
          }
        }
        __syncthreads();
      }
      if (s_ok && (!comb_poller_cta || warp > 0)) stream_combine_workers<NT, kGate>(a, s_rt, &s_ok);
    }
    if (s_ok && !(comb_poller_cta && warp == 0) && threadIdx.x == 0) {
      if ((static_cast<uint32_t>(ld_acquire_gpu(ctr + kCtrCombMask)) & all_mask) != all_mask) {
        const uint64_t tw0 = gtime();
        while ((static_cast<uint32_t>(ld_acquire_gpu(ctr + kCtrCombMask)) & all_mask) != all_mask) {
          if (*reinterpret_cast<volatile int*>(ctr + kCtrErr) != 0 || gtime() - tw0 > kSpinNs) {
            atomicExch(ctr + kCtrErr, kErrCombineWait);
            s_ok = 0;
            break;
          }
          __nanosleep(64);
        }
      }
      if (__builtin_expect(a.stamps != nullptr, 0) && !s_st[4]) s_st[4] = gtime();
    }
  }

exit_kernel:
  __syncthreads();
  SM120_STAMP(5);
  if (__builtin_expect(a.stamps != nullptr, 0) && threadIdx.x == 0) {
    for (int u = 0; u < 16; ++u) a.stamps[blockIdx.x * 16 + u] = s_st[u];
  }
#undef SM120_STAMP
  if (threadIdx.x == 0) {
    __threadfence();
    const int done = atomicAdd(ctr + kCtrExit, 1);
    if (done == int(gridDim.x) - 1) {
      ctr[kCtrEpoch] = epoch;
      *reinterpret_cast<unsigned long long*>(ctr + kCtrCalls) += 1;
      ctr[kCtrDispatch] = 0;
      ctr[kCtrQueue] = 0;
      ctr[kCtrL2Done] = 0;
      ctr[kCtrRdy] = 0;
      ctr[kCtrRdyLock] = 0;
      ctr[kCtrCombLock] = 0;
      ctr[kCtrCombMask] = 0;
      ctr[kCtrCombWork] = 0;
      ctr[kCtrPfGo] = 0;
      ctr[kCtrQuant] = 0;
      ctr[kCtrGinDisp] = 0;
      s_item = 1;
    } else {
      s_item = 0;
    }
  }
  __syncthreads();
  if (s_item) {
    const bool clean = (ld_acquire_gpu(ctr + kCtrErr) == 0);
    for (int i = int(threadIdx.x); i < s_ntiles; i += blockDim.x) {
      ctr[kCtrL1 + i] = 0;
      ctr[kCtrTile + i] = 0;
    }
#if MEGAMOE_SM120_GIN_DEVICE
    if ((a.gin.base_mask | a.gin.mask | rx_gin_mask_of(m)) && clean && int(threadIdx.x) < W) {
      const int w = int(threadIdx.x);
      if (is_base_gin(a, w)) gin_cum(ctr)[w] += 1ull;
      if (is_rx_gin(m, w)) {
        const int n = int(m.pk_off[w][EL - 1]) + int(m.cnt[w][EL - 1]);
        const bool ch = is_rx_ch(m, w);
        gin_cum(ctr)[kMaxWorld + w] += ch ? 0ull : (unsigned long long)n;
        if (ch) {
          for (int c = 0; c < kDispChunks; ++c) {
            const int e0 = chunk_first(c, EL), e1 = chunk_first(c + 1, EL);
            const int rows = (e1 < EL ? int(m.pk_off[w][e1]) : n) - int(m.pk_off[w][e0]);
            gin_cum(ctr)[(3 + c) * kMaxWorld + w] += (unsigned long long)rows;
          }
        }
      }
      if (is_gin(a, w)) {
        gin_cum(ctr)[2 * kMaxWorld + w] += (unsigned long long)__ldcv(ctr + kCtrNcopy + w);
      }
    }
#else
    (void)clean;
#endif
    __syncthreads();
    if (int(threadIdx.x) < W) {
      ctr[kCtrNcopy + threadIdx.x] = 0;
      ctr[kCtrCombSent + threadIdx.x] = 0;
    }
    for (int i = int(threadIdx.x); i < W * kMaxP2pChunks; i += blockDim.x) ctr[kCtrP2pSub + i] = 0;
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      ctr[kCtrExit] = 0;
    }
  }
}

}  // namespace flashinfer::megamoe::sm120
