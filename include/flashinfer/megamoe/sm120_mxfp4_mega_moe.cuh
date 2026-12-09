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
// SM120 (RTX PRO 6000 / 6000D class) MXFP4 MegaMoE for decode-size batches over PCIe P2P, one
// persistent kernel per rank: routing exchange -> dispatch (the staged MXFP8 rows, 16 B P2P stores
// into the destination expert pool) -> FC1 + clamped SwiGLU (swap-AB W4A8 mma.sync) -> FC2 -> P2P
// push of each (token, k) partial back to its source rank -> top-k combine. No cross-rank barrier:
// every source writes an epoch-tagged flag into the consumer's memory (st.release.sys) after its
// data, the consumer polls its own memory (ld.acquire.sys); there are no remote atomics.
//
// Compute core: mma.sync.aligned.m16n8k32.kind::mxf8f6f4.block_scale (E2M1 weights as A, E4M3
// activations as B, UE8M0 scales per 32 on both): 16 weight rows x 8 tokens per MMA, weights loaded
// global -> registers from the row-major packed E2M1 layout the sibling moe_ep SM120 backends
// (cake, cutedsl) use, so a layer can share one weight copy with them: [rows][K/2] bytes, element
// 2i in the low nibble of byte i, FC1 rows interleaved per 16-row block (gate rows 8b..8b+7, then
// up rows 8b..8b+7) so each SwiGLU pair lands in one thread. Within each 32-wide scale block the K
// order is permuted (MMA k = 16p + 4c + j reads element 8c + 4p + j, for both operands), so lane c
// needs weight bytes 4c..4c+3 of each row and block and activation bytes 8c..8c+7. Each lane loads
// 16 contiguous bytes (one block) of a row per K128, coalesced, and the four lanes of a quad
// exchange words with a 4x4 shuffle transpose. The UE8M0 weight scales are a separate per-expert
// array (mxfp4_mxfp8_bf16_nosync/weights.py). The kernel's activation rows (the expert pool, which
// the dispatch fills from the staged input, and the FC1 output) store each K64 chunk in lane
// order: lane c's bytes 8c..8c+7 of the chunk's two 32-blocks at 16c and 16c + 8, so a lane reads
// a chunk with one 16 B load instead of two 8 B ones; the staged input is in element order.
//
// Every spin wait times out and records an error code in the counter block instead of hanging the
// GPU; the last CTA to exit resets the per-call counters and advances the epoch (CUDA-graph replay
// safe). The epoch is a wrapping 32-bit call number compared modulo 2^32 (wait_ge), so a flag one
// call old reads as behind after the wrap too; the GIN routing signal, a 64-bit count of calls,
// is compared with a 64-bit call count (kCtrCalls).
//
// NIC transport (built with FLASHINFER_MEGAMOE_SM120_GIN=1, NCCL Device API): ranks in Gin::mask
// are reached with NCCL GIN puts instead of P2P stores, for hosts where a pair's PCIe peer path is
// slow (e.g. across CPU sockets). The buffer is then one symmetric NCCL window; a GIN payload is
// first written to a local staging region of the window, then put to the peer's receive region.
// A token's MXFP8 row goes once to a GIN rank's inbox however many of that rank's experts it routes
// to: the rows for one GIN rank are staged packed (the source's tokens routed there, in token
// order) and put once after the dispatch (one put per token was bound by the NIC's message rate
// with many GIN ranks), with a table mapping the rank's pool slots (packed in (local expert, slot)
// order) to the packed rows. The table ends where the rows start (gin_block), so one put carries
// both. Partials come back one put per run of finished rows of an FC2 tile, packed in the same
// order, so a tile's rows are contiguous. The receiver counts GIN signals per source instead of
// polling a flag: the routing put adds 1, the rows put its token rows + 1, each pushed-back
// partial row 1 and a final per-call "done" 1. Signal values are cumulative; the expected totals
// per source live in the counter block and advance at exit.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#ifndef FLASHINFER_MEGAMOE_SM120_GIN
#define FLASHINFER_MEGAMOE_SM120_GIN 0
#endif
// GIN code is device-pass only: NCCL's device headers do not compile in nvcc's host pass, and the
// kernel's signature carries no NCCL type
#if FLASHINFER_MEGAMOE_SM120_GIN
// the proxy backend's device code names cuda:: types that the host stub pass also sees
#include <cuda/atomic>
#endif
#if FLASHINFER_MEGAMOE_SM120_GIN && defined(__CUDA_ARCH__)
#define MEGAMOE_SM120_GIN_DEVICE 1
#include <nccl_device.h>
#else
#define MEGAMOE_SM120_GIN_DEVICE 0
#endif

namespace flashinfer::megamoe::sm120 {

constexpr int kWarps = 8;
constexpr int kNbPerWarp = 1;                           // 16-row weight blocks per warp per item
constexpr int kRowsPerItem = kWarps * kNbPerWarp * 16;  // 128 weight rows per work item
constexpr int kTile = 8;  // tokens per MMA (N); a work item covers kTileN = 8, 16, 24 or 32 tokens
// row-major weights: each warp also prefetches its 16 rows this many bytes ahead of its loads, so
// DRAM sees longer runs per row than 16 interleaved 64-byte reads (RTX 6000D, cold L2: 128 B ahead
// was best of 0 / 128 / 256 / 512 / 1024 B; without it the shared layout was 25-30% slower)
constexpr int kPfAhead = 128;
constexpr size_t kPf0Bytes = size_t(64)
                             << 20;  // t=0 L2 prefetch budget over the locally known experts
constexpr int kUnroll = 4;           // K64 steps in flight per warp
// ranks: the default build takes one PCIe host (8 GPUs); groups across hosts load a build with
// FLASHINFER_MEGAMOE_SM120_MAX_WORLD=32 (jit/megamoe.py). Map::cnt keeps 2048 entries either way
// (the static shared memory next to s_tile), so a 32-rank build takes 64 local experts per rank.
#ifndef FLASHINFER_MEGAMOE_SM120_MAX_WORLD
#define FLASHINFER_MEGAMOE_SM120_MAX_WORLD 8
#endif
constexpr int kMaxWorld = FLASHINFER_MEGAMOE_SM120_MAX_WORLD;
static_assert(kMaxWorld == 8 || kMaxWorld == 32, "builds for up to 8 and up to 32 ranks");
constexpr int kMaxEl = 2048 / kMaxWorld;  // local experts per rank: 256, or 64 in the 32-rank build
constexpr int kMaxTopk = 8;               // routes per token (pool metadata packs token * 8 + k)
#ifndef FLASHINFER_MEGAMOE_SM120_MAX_TOKENS
#define FLASHINFER_MEGAMOE_SM120_MAX_TOKENS 224
#endif
constexpr int kMaxTokens = FLASHINFER_MEGAMOE_SM120_MAX_TOKENS;  // tokens per rank (capacity)
constexpr int kRtRoutes = 128 * kMaxTopk;  // routes every CTA keeps in shared memory (the first)
constexpr uint64_t kSpinNs =
    30000000000ull;  // spin timeout: startup warm-ups can skew ranks by seconds

// Activation format of this build (one JIT module per format, jit/megamoe.py): 0 MXFP8 (E4M3, UE8M0
// per 32 channels; mma k32), 1 MXFP4 (E2M1, UE8M0 per 32; mma k64) or 2 NVFP4 (E2M1, UE4M3 per 16
// plus a per-tensor scale; mma k64). The weights are E2M1 in all three. The FP4 formats feed both
// operands of the MMA as packed nibbles: no K permutation (a lane's word is 8 consecutive
// elements), and the staged activation rows and the FC1 output are quantized to FP4.
#ifndef FLASHINFER_MEGAMOE_SM120_ACT
#define FLASHINFER_MEGAMOE_SM120_ACT 0
#endif
constexpr int kAct = FLASHINFER_MEGAMOE_SM120_ACT;
static_assert(kAct >= 0 && kAct <= 2, "activation format: 0 MXFP8, 1 MXFP4, 2 NVFP4");
constexpr bool kA4 = kAct != 0;
constexpr bool kNv = kAct == 2;
// value bytes / scale bytes of n activation channels
__host__ __device__ constexpr size_t act_bytes(size_t n) { return kA4 ? n / 2 : n; }
__host__ __device__ constexpr size_t act_scale_bytes(size_t n) { return kNv ? n / 16 : n / 32; }

// an expert-pool row: the quantized token (act_bytes(H) bytes), its scales (act_scale_bytes(H)
// bytes) and the source's (token * 8 + k), padded to 16 bytes, so a dispatched copy is one
// contiguous store / put
__host__ __device__ constexpr size_t pool_row_bytes(int H) {
  return act_bytes(H) + ((act_scale_bytes(H) + sizeof(int) + 15) & ~size_t(15));
}
// GIN block per rank of stage_row / inbox: the slot table ([TCAP*TOPK] ints, 16-byte aligned),
// then TCAP token rows. A call's table of n entries is the slot_words(n) ints right before the rows
__host__ __device__ constexpr size_t gin_slot_bytes(int TCAP, int TOPK) {
  return (size_t(TCAP) * TOPK * sizeof(int) + 15) & ~size_t(15);
}
__host__ __device__ constexpr size_t gin_block(int TCAP, int TOPK, int H) {
  return gin_slot_bytes(TCAP, TOPK) + size_t(TCAP) * pool_row_bytes(H);
}
__host__ __device__ constexpr int slot_words(int n) { return n > 4 ? (n + 3) & ~3 : 4; }

// error codes (counter kCtrErr)
constexpr int kErrDispatchWait = 1, kErrL1Wait = 2, kErrCombineWait = 3, kErrRouteWait = 4;

// counters (local, reset by the last CTA to exit; the epoch and the call count persist)
constexpr int kCtrDispatch = 0, kCtrQueue = 1, kCtrL2Done = 2, kCtrErr = 3, kCtrExit = 4,
              kCtrEpoch = 5, kCtrCalls = 6, kCtrFlag = 8, kCtrRdy = 11, kCtrRdyLock = 12,
              kCtrL1 = 14;
// kCtrRdy: the leading GIN row chunks landed from every GIN source that sends in chunks (reset per
// call); kCtrRdyLock: held by the warp that polls their signals
// kCtrFlag + kind: the epoch of the last call whose routing / rows / partials from every rank
// arrived (one CTA polls the peers and republishes here; the others wait on this local word)
constexpr int kFlagRoute = 0, kFlagRows = 1, kFlagComb = 2;
static_assert(kCtrCalls % 2 == 0, "the u64 call count must be 8-byte aligned");
// GIN rows in chunks: from a source with n routes here, n * W >= Args::chunk_rows (the rows of
// kChunkBytes: 512 MXFP8 rows of H 5120, DeepSeek-V4.1-Flash ~86 tokens per rank at top-6
// balanced, FP4 rows twice that), the rows come as every routed copy in (local expert, slot) order
// straight into this rank's pool, in kDispChunks puts: chunk c holds the local experts
// [chunk_first(c), chunk_first(c + 1)) and has its own signal, so an FC1 item waits for its
// expert's chunk instead of for every row and the FC1s start while the rows still stream in.
// Fewer rows go as one put of the token rows (once per token) with the slot table, as the chunk
// waits would cost more than they overlap.
constexpr int kDispChunks = 4;
constexpr long long kChunkBytes = 512ll * (5120 + 5120 / 32 + 16);
__host__ __device__ __forceinline__ int chunk_first(int c, int EL) { return c * EL / kDispChunks; }
__host__ __device__ __forceinline__ bool chunked(int n, int W, int chunk_rows) {
  return n * W >= chunk_rows;
}
// GIN transport state: per-tile FC2 completion counts, this call's expected GIN signal counts per
// source (dispatch, combine, then the kDispChunks row chunks) and the cumulative totals (u64,
// persistent across calls)
constexpr int kGinCounts = 2 + kDispChunks;
constexpr int kMaxTiles =
    kMaxEl + kMaxWorld * kMaxTokens * kMaxTopk / 8;  // sum_el ceil(n_el / kTile)
constexpr int kCtrTile = kCtrL1 + kMaxEl, kCtrCnt = kCtrTile + kMaxTiles,
              kCtrCum = kCtrCnt + kGinCounts * kMaxWorld;
constexpr int kCtrInts = kCtrCum + 2 * kGinCounts * kMaxWorld;
static_assert(kCtrCum % 2 == 0, "cumulative GIN totals must be 8-byte aligned");
// GIN signal ids at the receiver, per source rank (chunk c: kSigChunk + c * kMaxWorld)
constexpr int kSigRoute = 0, kSigDispatch = kMaxWorld, kSigComb = 2 * kMaxWorld,
              kSigChunk = 3 * kMaxWorld, kGinSignals = (3 + kDispChunks) * kMaxWorld;

// Expert-pool rows per source rank: its routes to this rank, packed in (local expert, slot) order
// (a source's token reaches each expert at most once, so at most min(TOPK, EL) routes per token);
// the FC1 output holds an expert's tiles after the lower experts' tiles (inter_rows: every
// source's routes plus each expert's last partial tile at the widest item)
__host__ __device__ constexpr int pool_slots(int TCAP, int TOPK, int EL) {
  return TCAP * (TOPK < EL ? TOPK : EL);
}
__host__ __device__ constexpr size_t inter_rows(int W, int TCAP, int TOPK, int EL) {
  return size_t(W) * pool_slots(TCAP, TOPK, EL) + size_t(EL) * 64;
}
// GIN staging block per rank: the slot table and token rows, or the routed copies of a call in
// chunks (pool_slots rows), whichever is larger
__host__ __device__ constexpr size_t gin_stage_block(int TCAP, int TOPK, int EL, int H) {
  return gin_block(TCAP, TOPK, H) > size_t(pool_slots(TCAP, TOPK, EL)) * pool_row_bytes(H)
             ? gin_block(TCAP, TOPK, H)
             : size_t(pool_slots(TCAP, TOPK, EL)) * pool_row_bytes(H);
}

struct Peers {
  uint8_t* pool[kMaxWorld];        // [W][pool_slots] rows of pool_row_bytes(H)  (dest-owned)
  int* recv_cnt[kMaxWorld];        // [W][EL]
  int* recv_flag[kMaxWorld];       // [W] epoch
  __nv_bfloat16* comb[kMaxWorld];  // [TCAP][TOPK][H]                    (src-owned)
  int* comb_flag[kMaxWorld];       // [W] epoch
  int* route[kMaxWorld];       // [2][W][EL + 1]: the source's routes to each local expert, then its
                               // tokens routed here, by epoch parity
                               // (dest-owned)
  int* route_flag[kMaxWorld];  // [W] epoch
};

// NIC transport: window offsets of the receive regions (identical on every rank) and of this rank's
// staging regions, plus their local pointers. mask == 0 (always in the P2P build): no GIN pair.
struct Gin {
  const void* comm;  // ncclDevComm const*, device memory
  void* win;         // ncclWindow_t of the whole buffer
  uint32_t mask;     // bit w: rank w is reached over GIN
  int nctx;          // GIN contexts: CTA b posts on context b % nctx; a signal is the sum over them
  size_t off_route, off_inbox, off_comb_gin, off_stage_row, off_stage_comb, off_stage_route,
      off_pool;
  uint8_t* stage_row;  // [W] gin_stage_block: per GIN rank, its slot table, then the tokens routed
                       // there, or its routed copies in (local expert, slot) order (chunks)
  uint8_t* inbox;      // [W] gin_block: the same, received from each GIN source
  __nv_bfloat16* stage_comb;  // [W][TCAP*TOPK][H]: partials per GIN source, packed (el, slot)
  __nv_bfloat16* comb_gin;    // [W][TCAP*TOPK][H]: partials from each GIN expert rank, packed
  int* cidx;                  // [TCAP*TOPK]: packed row of (token, k) sent to a GIN rank
  int* stage_route;           // [W][EL + 1]: the routing counts sent to each GIN rank
};

struct Args {
  const uint8_t* x;         // [T][act_bytes(H)] quantized activations, staged by the caller
  const uint8_t* x_sf;      // [T][act_scale_bytes(H)] their scales (UE8M0 per 32 / UE4M3 per 16)
  const int64_t* topk_ids;  // [T][TOPK] global expert ids, -1 = masked route
  const float* topk_w;      // [T][TOPK]
  __nv_bfloat16* out;       // [T][H]
  const uint8_t* l1;        // [EL][2I][H/2] packed E2M1 W13, row-major, gate/up rows interleaved
  const uint8_t* l2;        // [EL][H][I/2] packed E2M1 W2, row-major
  const uint8_t* l1s;       // [EL][2I/16][H/128][16] UE8M0 x4 words of W13 (NVFP4: [H/64] UE4M3 x4)
  const uint8_t* l2s;       // [EL][H/16][I/128][16] UE8M0 x4 words of W2 (NVFP4: [I/64] UE4M3 x4)
  const float* alpha1;      // NVFP4: [EL] FC1 dequantization 1 / (x_scale * w13_scale)
  const float* alpha2;      // NVFP4: [EL] FC2 dequantization 1 / (inter_scale * w2_scale)
  float inter_scale;        // NVFP4: the per-tensor scale of the FC1 output (inter_s block scales)
  size_t l1_stride, l2_stride, l1s_stride, l2s_stride;  // bytes per expert
  uint8_t* inter;  // [inter_rows][act_bytes(I)], an expert's tiles after the lower experts' (local)
  uint32_t* inter_s;           // [inter_rows][I/128] words (NVFP4: I/64)
  int* ctr;                    // kCtrInts
  unsigned long long* stamps;  // optional [grid][16] globaltimer stamps (debug)
  Peers peers;
  Gin gin;
  int T, H, I, EL, W, TOPK, TCAP, rank;
  int chunk_rows;  // n W routes from which a GIN source's rows come in chunks (INT_MAX: never)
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
// a peer's flag: the data it publishes may be written by other threads of the CTA (handed over by a
// barrier), so the flag is a release store by the publishing thread itself
__device__ __forceinline__ void st_release_sys(int* p, int v) {
  asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// thread 0 spins until *p >= v modulo 2^32 (the difference read as signed, so it holds across the
// epoch's wrap; counts within a call are far below 2^31), sys or gpu scope; false on timeout
__device__ __forceinline__ bool wait_ge(const int* p, int v, bool sys) {
  const uint64_t t0 = gtime();
  while (static_cast<int>(static_cast<unsigned>(sys ? ld_acquire_sys(p) : ld_acquire_gpu(p)) -
                          static_cast<unsigned>(v)) < 0)
    if (gtime() - t0 > kSpinNs) return false;
  return true;
}

__device__ __forceinline__ unsigned long long* gin_cum(int* ctr) {  // [2][kMaxWorld]
  return reinterpret_cast<unsigned long long*>(ctr + kCtrCum);
}

#if MEGAMOE_SM120_GIN_DEVICE
__device__ __forceinline__ bool is_gin(const Args& a, int w) { return (a.gin.mask >> w) & 1u; }
__device__ __forceinline__ const ncclDevComm& gin_comm(const Args& a) {
  return *static_cast<const ncclDevComm*>(a.gin.comm);
}
__device__ __forceinline__ ncclWindow_t gin_win(const Args& a) {
  return static_cast<ncclWindow_t>(a.gin.win);
}
// a CTA posts every put to one peer on one context (its puts to that peer stay ordered, so a strong
// signal settles the earlier puts of the same thread); CTAs and peers spread over the contexts'
// queue pairs, so the puts one CTA posts to several peers at once go out in parallel
__device__ __forceinline__ int gin_ctx(const Args& a, int peer) {
  return (int(blockIdx.x) + peer) % a.gin.nctx;
}
template <typename Action>
__device__ __forceinline__ void gin_put(const Args& a, int peer, size_t dst_off, size_t src_off,
                                        size_t bytes, Action action, int ctx = -1) {
  const ncclDevComm& c = gin_comm(a);
  ncclGin g(c, ctx >= 0 ? ctx : gin_ctx(a, peer));
  g.put(ncclTeamWorld(c), peer, gin_win(a), dst_off, gin_win(a), src_off, bytes, action);
}
template <typename Action>
__device__ __forceinline__ void gin_signal(const Args& a, int peer, Action action) {
  const ncclDevComm& c = gin_comm(a);
  ncclGin g(c, gin_ctx(a, peer));
  g.signal(ncclTeamWorld(c), peer, action);
}
// thread 0 spins until GIN signal sig, summed over the contexts (or on one explicit context ctx),
// reaches target (rolling 64-bit compare); false on timeout
__device__ __forceinline__ bool gin_wait(const Args& a, int sig, unsigned long long target,
                                         int ctx = -1) {
  const uint64_t t0 = gtime();
  const ncclDevComm& c = gin_comm(a);
  while (true) {
    unsigned long long v = 0;
    if (ctx >= 0) {
      v = ncclGin(c, ctx).readSignal(static_cast<ncclGinSignal_t>(sig));
    } else {
      for (int x = 0; x < a.gin.nctx; ++x)
        v += ncclGin(c, x).readSignal(static_cast<ncclGinSignal_t>(sig));
    }
    if (static_cast<long long>(v - target) >= 0) return true;
    if (gtime() - t0 > kSpinNs) return false;
  }
}
#else
__device__ __forceinline__ constexpr bool is_gin(const Args&, int) { return false; }
#endif

// Wait until every rank w's flag flags[w] (written over PCIe) reaches epoch, or a GIN rank's
// signal sig + w reaches target(w). One CTA (the last) polls them, a lane of its warp 0 per rank,
// and republishes on the local word ctr[kCtrFlag + kind]; the other CTAs wait on that word: with
// every CTA polling, the loads delay the flags' and signals' arrival. A failed wait records err
// first. Every thread calls it; the result is thread 0's.
template <class Target>
__device__ __forceinline__ bool wait_peers(const Args& a, const int* flags, int epoch, int kind,
                                           int sig, int err, Target target) {
  int* local = a.ctr + kCtrFlag + kind;
  if (blockIdx.x != gridDim.x - 1) {
    if (threadIdx.x != 0) return true;
    return wait_ge(local, epoch, false) && ld_acquire_gpu(a.ctr + kCtrErr) == 0;
  }
  if (threadIdx.x >= 32) return true;  // warp 0 polls, a lane per rank (W <= 32)
  const int w = threadIdx.x;
  bool ok = true;
  if (w < a.W) {
#if MEGAMOE_SM120_GIN_DEVICE
    if (is_gin(a, w))
      ok = gin_wait(a, sig + w, target(w));
    else
#endif
      ok = wait_ge(flags + w, epoch, true);
  }
  ok = __all_sync(0xffffffffu, ok);
  __syncwarp();  // orders every lane's acquire before lane 0's release (the vote does not)
  if (threadIdx.x == 0) {  // the release orders the error word before the local flag
    if (!ok) atomicExch(a.ctr + kCtrErr, err);
    st_release_gpu(local, epoch);
  }
  return ok;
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
// FP4 x FP4 MMA, k64: the E2M1 words feed both operands as they are. a: rows g (a0, a2) and g + 8
// (a1, a3), k = 8c..8c+7 of the first / second 32-block; b: token g, the same k. MXFP4: two UE8M0
// scales per operand (byte_a / byte_b picks the pair of bytes of the scale word); NVFP4: four UE4M3
// scales (K16 each), the whole word.
template <bool kNvfp4>
__device__ __forceinline__ void mma_w4a4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1, uint32_t sfa, uint16_t byte_a, uint32_t sfb,
                                         uint16_t byte_b) {
  if constexpr (kNvfp4)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1."
        "f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},"
        "{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(byte_a),
          "h"(uint16_t{0}), "r"(sfb), "h"(byte_b), "h"(uint16_t{0}));
  else
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1."
        "f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},"
        "{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(byte_a),
          "h"(uint16_t{0}), "r"(sfb), "h"(byte_b), "h"(uint16_t{0}));
}
// 4x4 word transpose across the lanes of a quad: v[q] of lane c becomes v[c] of lane q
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

// 4 consecutive E2M1 nibbles (one 16-bit half of w, low nibble first) -> 4 bytes, each holding its
// value in bits 5..2 as the mxf8f6f4 E2M1 operand expects
__device__ __forceinline__ uint32_t spread4(uint32_t w, uint32_t half_selector) {
  const uint32_t t = __byte_perm(w, 0u, half_selector);  // 0x00 b1 0x00 b0 of the chosen half
  return ((t & 0x000F000Fu) << 2) | ((t & 0x00F000F0u) << 6);
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(uint32_t(__cvta_generic_to_shared(dst))),
      "l"(src)
      : "memory");
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(uint32_t(__cvta_generic_to_shared(dst))),
      "l"(src)
      : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}"
        : "=r"(ok)
        : "r"(smem_u32(bar)), "r"(parity)
        : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// arrives on bar once this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar))
               : "memory");
}

// Activation ring of the widest items (32 / 64 tokens): their staged K steps go
// through kS buffers, each with a full barrier (every thread arrives once its cp.async copies of
// the step landed) and an empty barrier (every warp arrives once its MMAs are done with it), so a
// buffer is refilled as soon as all 8 warps have read it and a warp may run up to kS - 2 steps
// ahead of the slowest, instead of the whole CTA meeting twice per step (__syncthreads around a
// double buffer). seq: the buffer uses so far, the same in every thread (the barriers' phases).
// 16- and 24-token items keep the double buffer.
struct XRing {
  uint64_t* full;
  uint64_t* empty;
  uint32_t seq;
};
constexpr int kMaxRing = 4;
template <int NH>
__host__ __device__ constexpr int ring_stages() {
  return NH >= 8 ? (kA4 ? 4 : 3) : NH >= 4 ? 3 : 0;
}
template <int NH>
__host__ __device__ constexpr int stage_bufs() {
  return ring_stages<NH>() > 0 ? ring_stages<NH>() : 2;
}
static_assert(ring_stages<8>() <= kMaxRing, "ring barriers");

// elements per UE8M0 x4 / UE4M3 x4 scale word of the weights and the intermediate activations
constexpr int kSfPer = kNv ? 64 : 128;
// activation staging of items wider than 8 tokens: per K step (kUnroll K64 chunks) a token's
// kStageB value bytes, rows kStageRow apart (16 B reads: the pad puts the two token rows of a
// quarter warp on disjoint banks), and its kStageW scale words
constexpr int kStageB = kUnroll * 64, kStageRow = kStageB + 64, kStageW = kUnroll / 2;
template <int kTileN>
constexpr int stage_bytes() {
  return stage_bufs<kTileN / kTile>() * kTileN * (kStageRow + kStageW * 4);
}

// warp GEMM over one item: acc[j][h] = rows (nb0+j)*16 + {g, g+8}, cols = tokens 8h + 2c,
// 8h + 2c + 1. W: row-major packed E2M1 [rows][K/2]; WS: UE8M0 x4 words per 16-row block and K128.
// xrow[h]: this lane's token 8h + g (e4m3, K bytes), xsrow[h]: its ue8m0 x4 words (K/128). The NH
// token groups share every weight load. Lane c loads block c of each K128 of rows g and g + 8 and
// the quad transposes, so lane c holds weight bytes 4c..4c+3 (elements 8c..8c+7) of every block,
// and reads activation bytes 8c..8c+7: the same K permutation on both operands (file comment).
// [kc_begin, kc_end) restricts K to a range of K64 chunks (split-K); both multiples of kUnroll.
// nsub: token groups of 8 that hold tokens (an expert's last tile is partly empty); the others
// take no activation loads and no MMAs (their accumulators stay 0).
// Items wider than 8 tokens: the item's tokens are the same for its 8 warps, so the whole CTA
// stages their activations (sxr / sxs: token tk's value row / scale words, the live groups only)
// one K step ahead with cp.async into sx / ss ([2][8 NH] rows, double buffered), and every warp
// reads them from shared memory instead of each loading them from global memory; every thread of
// the CTA calls it then.
template <int NH>
__device__ __forceinline__ void item_gemm(float (&acc)[kNbPerWarp][NH][4], const uint8_t* W,
                                          const uint32_t* WS, int nblocks, int nb0, int K,
                                          const uint8_t* const (&xrow)[NH],
                                          const uint32_t* const (&xsrow)[NH], int lane, int nsub,
                                          const uint8_t* const* sxr = nullptr,
                                          const uint32_t* const* sxs = nullptr,
                                          uint8_t* sx = nullptr, uint32_t* ss = nullptr,
                                          XRing* xg = nullptr, int kc_begin = 0, int kc_end = -1) {
  const int g = lane / 4, c = lane % 4;
  const int kch = K / 64, kq = K / 128;
  const uint4* wp[kNbPerWarp][2];  // rows g, g + 8 of block nb0 + j, at this lane's 16 bytes
  const uint32_t* sp[kNbPerWarp];
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
      wp[j][r] =
          reinterpret_cast<const uint4*>(W + size_t((nb0 + j) * 16 + g + 8 * r) * (K / 2)) + c;
    sp[j] = WS + size_t(nb0 + j) * kq * 16 + g + (lane & 1) * 8;
  }
  const uint4* xp[NH];  // lane c's 16 B of each K64 chunk (lane order)
#pragma unroll
  for (int h = 0; h < NH; ++h) xp[h] = reinterpret_cast<const uint4*>(xrow[h]) + c;
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
    for (int h = 0; h < NH; ++h) acc[j][h][0] = acc[j][h][1] = acc[j][h][2] = acc[j][h][3] = 0.f;
  if (kc_end < 0) kc_end = kch;
  // lanes 0..15 prefetch row lane of the block kPfAhead bytes ahead, one 128-byte line (an
  // iteration's K256) per iteration
  const char* pf = reinterpret_cast<const char*>(W) + size_t(nb0 * 16 + (lane & 15)) * (K / 2);
  // 8-token items (one MMA per weight fragment) leave the loop waiting on DRAM: the next step's
  // weights and scales are loaded into a second buffer while this step's MMAs run (both builds:
  // with the single-poller waits the GIN build is faster with it too, RTX 6000D cold L2,
  // DeepSeek-V4.1-Flash balanced: EP8 1 token per rank 228 -> 200 us, EP16 271 -> 240 us).
  if constexpr (NH == 1) {
    uint4 wq[kNbPerWarp][kUnroll / 2][2], wn[kNbPerWarp][kUnroll / 2][2];
    uint32_t sfa[kNbPerWarp][(kUnroll + 1) / 2], sfn[kNbPerWarp][(kUnroll + 1) / 2];
    auto load = [&](int k0, uint4(&q)[kNbPerWarp][kUnroll / 2][2],
                    uint32_t(&sf)[kNbPerWarp][(kUnroll + 1) / 2]) {
#pragma unroll
      for (int p = 0; p < kUnroll / 2; ++p)
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
          for (int r = 0; r < 2; ++r) q[j][p][r] = __ldcs(wp[j][r] + (k0 / 2 + p) * 4);
#pragma unroll
      for (int s = 0; s < (kUnroll + 1) / 2; ++s)
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) sf[j][s] = __ldg(sp[j] + (k0 / 2 + s) * 16);
    };
    if (kc_begin < kc_end) load(kc_begin, wq, sfa);
    for (int k0 = kc_begin; k0 < kc_end; k0 += kUnroll) {
      if (kPfAhead > 0 && lane < 16 && k0 * 32 + kPfAhead < K / 2)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + k0 * 32 + kPfAhead));
      if (k0 + kUnroll < kc_end) load(k0 + kUnroll, wn, sfn);
      uint32_t wv[kNbPerWarp][kUnroll][2][2];
#pragma unroll
      for (int p = 0; p < kUnroll / 2; ++p)
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            uint32_t v[4] = {wq[j][p][r].x, wq[j][p][r].y, wq[j][p][r].z, wq[j][p][r].w};
            quad_transpose(v, c);
#pragma unroll
            for (int b = 0; b < 4; ++b) wv[j][p * 2 + b / 2][b % 2][r] = v[b];
          }
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int kc = k0 + u;
        const uint32_t sfb = xsrow[0][kc / 2];
        const uint4 xv = xp[0][kc * 4];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int step = kc * 2 + s;
          const uint16_t sel = uint16_t(step & 3);
          const uint2 b = s ? make_uint2(xv.z, xv.w) : make_uint2(xv.x, xv.y);
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j) {
            const uint32_t wg = wv[j][u][s][0], wg8 = wv[j][u][s][1];
            const uint32_t a[4] = {spread4(wg, 0x4140u), spread4(wg8, 0x4140u),
                                   spread4(wg, 0x4342u), spread4(wg8, 0x4342u)};
            mma_w4a8(acc[j][0], a, b.x, b.y, sfa[j][u / 2], sel, sfb, sel);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
#pragma unroll
        for (int p = 0; p < kUnroll / 2; ++p) wq[j][p][0] = wn[j][p][0], wq[j][p][1] = wn[j][p][1];
#pragma unroll
        for (int s = 0; s < (kUnroll + 1) / 2; ++s) sfa[j][s] = sfn[j][s];
      }
    }
    return;
  }
  if constexpr (NH > 1) {
    constexpr int kT = kTile * NH;
    const int ntk = nsub * kTile;
    constexpr int kS = ring_stages<NH>();
    const int nst = (kc_end - kc_begin) / kUnroll;
    const uint32_t seq = kS > 0 ? xg->seq : 0u;
    auto stage = [&](int k0, int b) {
      for (int u = threadIdx.x; u < ntk * (kStageB / 16); u += blockDim.x) {
        const int tk = u / (kStageB / 16), q = u % (kStageB / 16);
        cp_async16(sx + (b * kT + tk) * kStageRow + q * 16, sxr[tk] + k0 * 64 + q * 16);
      }
      for (int tk = threadIdx.x; tk < ntk; tk += blockDim.x)
        cp_async8(ss + (b * kT + tk) * kStageW, sxs[tk] + k0 / 2);
    };
    auto issue = [&](int i) {  // K step i into its buffer
      if constexpr (kS > 0) {
        const uint32_t u = seq + uint32_t(i), slot = u % kS;
        if (u >= uint32_t(kS)) mbar_wait(xg->empty + slot, (u / kS - 1) & 1);
        stage(kc_begin + i * kUnroll, int(slot));
        cp_async_arrive(xg->full + slot);
      } else {
        stage(kc_begin + i * kUnroll, i & 1);
        cp_async_commit();
      }
    };
    for (int i = 0; i < (kS > 0 ? kS - 1 : 1) && i < nst; ++i) issue(i);
    for (int i = 0; i < nst; ++i) {
      const int k0 = kc_begin + i * kUnroll;
      const int buf = kS > 0 ? int((seq + uint32_t(i)) % kS) : i & 1;
      if constexpr (kS == 0) {
        if (i + 1 < nst) {
          issue(i + 1);
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
      }
      if (kPfAhead > 0 && lane < 16 && k0 * 32 + kPfAhead < K / 2)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + k0 * 32 + kPfAhead));
      uint32_t wv[kNbPerWarp][kUnroll][2][2];
      {
        uint4 wq[kNbPerWarp][kUnroll / 2][2];
#pragma unroll
        for (int p = 0; p < kUnroll / 2; ++p)
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
            for (int r = 0; r < 2; ++r) wq[j][p][r] = __ldcs(wp[j][r] + (k0 / 2 + p) * 4);
#pragma unroll
        for (int p = 0; p < kUnroll / 2; ++p)
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              uint32_t v[4] = {wq[j][p][r].x, wq[j][p][r].y, wq[j][p][r].z, wq[j][p][r].w};
              quad_transpose(v, c);
#pragma unroll
              for (int b = 0; b < 4; ++b) wv[j][p * 2 + b / 2][b % 2][r] = v[b];
            }
      }
      uint32_t sfa[kNbPerWarp][(kUnroll + 1) / 2];
#pragma unroll
      for (int q = 0; q < (kUnroll + 1) / 2; ++q)
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) sfa[j][q] = __ldg(sp[j] + (k0 / 2 + q) * 16);
      if constexpr (kS > 0)
        mbar_wait(xg->full + buf, ((seq + uint32_t(i)) / kS) & 1);
      else
        __syncthreads();  // this step's activations, staged by every thread
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int kc = k0 + u;
        uint32_t sfb[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h)
          sfb[h] = h < nsub ? ss[(buf * kT + h * kTile + g) * kStageW + u / 2] : 0u;
        uint4 xv[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h)
          xv[h] = h < nsub ? reinterpret_cast<const uint4*>(sx + (buf * kT + h * kTile + g) *
                                                                     kStageRow)[u * 4 + c]
                           : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int step = kc * 2 + s;
          const uint16_t sel = uint16_t(step & 3);
          uint2 b[NH];
#pragma unroll
          for (int h = 0; h < NH; ++h)
            b[h] = s ? make_uint2(xv[h].z, xv[h].w) : make_uint2(xv[h].x, xv[h].y);
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j) {
            const uint32_t wg = wv[j][u][s][0], wg8 = wv[j][u][s][1];
            const uint32_t a[4] = {spread4(wg, 0x4140u), spread4(wg8, 0x4140u),
                                   spread4(wg, 0x4342u), spread4(wg8, 0x4342u)};
#pragma unroll
            for (int h = 0; h < NH; ++h)
              if (h < nsub) mma_w4a8(acc[j][h], a, b[h].x, b[h].y, sfa[j][u / 2], sel, sfb[h], sel);
          }
        }
      }
      if constexpr (kS > 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(xg->empty + buf);
        if (i + kS - 1 < nst) issue(i + kS - 1);
      } else {
        __syncthreads();  // every warp is done with this buffer before the next step stages into it
      }
    }
    if constexpr (kS > 0) xg->seq = seq + uint32_t(nst);
    return;
  }
  for (int k0 = kc_begin; k0 < kc_end; k0 += kUnroll) {
    if (kPfAhead > 0 && lane < 16 && k0 * 32 + kPfAhead < K / 2)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + k0 * 32 + kPfAhead));
    uint32_t wv[kNbPerWarp][kUnroll][2][2];  // [block][K64 chunk][step][row g / g + 8]
    {
      uint4 wq[kNbPerWarp][kUnroll / 2][2];  // [block][K128 chunk][row]: this lane's 32-block
#pragma unroll
      for (int p = 0; p < kUnroll / 2; ++p)
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
          for (int r = 0; r < 2; ++r) wq[j][p][r] = __ldcs(wp[j][r] + (k0 / 2 + p) * 4);
#pragma unroll
      for (int p = 0; p < kUnroll / 2; ++p)
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            uint32_t v[4] = {wq[j][p][r].x, wq[j][p][r].y, wq[j][p][r].z, wq[j][p][r].w};
            quad_transpose(v, c);  // v[b]: bytes 4c..4c+3 of 32-block b of this K128
#pragma unroll
            for (int b = 0; b < 4; ++b) wv[j][p * 2 + b / 2][b % 2][r] = v[b];
          }
    }
    uint32_t sfa[kNbPerWarp][(kUnroll + 1) / 2];
#pragma unroll
    for (int q = 0; q < (kUnroll + 1) / 2; ++q)
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) sfa[j][q] = __ldg(sp[j] + (k0 / 2 + q) * 16);
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int kc = k0 + u;
      uint32_t sfb[NH];
#pragma unroll
      for (int h = 0; h < NH; ++h) sfb[h] = h < nsub ? xsrow[h][kc / 2] : 0u;
      uint4 xv[NH];
#pragma unroll
      for (int h = 0; h < NH; ++h) xv[h] = h < nsub ? xp[h][kc * 4] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int step = kc * 2 + s;
        const uint16_t sel = uint16_t(step & 3);
        uint2 b[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h)
          b[h] = s ? make_uint2(xv[h].z, xv[h].w) : make_uint2(xv[h].x, xv[h].y);
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) {
          const uint32_t wg = wv[j][u][s][0], wg8 = wv[j][u][s][1];
          const uint32_t a[4] = {spread4(wg, 0x4140u), spread4(wg8, 0x4140u), spread4(wg, 0x4342u),
                                 spread4(wg8, 0x4342u)};
#pragma unroll
          for (int h = 0; h < NH; ++h)
            if (h < nsub) mma_w4a8(acc[j][h], a, b[h].x, b[h].y, sfa[j][u / 2], sel, sfb[h], sel);
        }
      }
    }
  }
}

// FP4 activation rows (the expert pool and the FC1 output) store each K256 block in lane order:
// lane c's words c and c + 4 (elements 8c..8c+7 of the two 32-blocks) of the block's K64 chunk u at
// bytes 32c + 8u, so a lane reads a K step's (kUnroll K64 chunks) activations with two 16 B loads.
// act_lane_word(chunk, wc): the word index in a row of element-order word wc (0..7) of a K64 chunk.
static_assert(kUnroll == 4, "a K step is one K256 block of the FP4 activation rows");
__device__ __forceinline__ int act_lane_word(int chunk, int wc) {
  return (chunk / 4) * 32 + (wc % 4) * 8 + (chunk % 4) * 2 + wc / 4;
}
// FP4-activation staging per K step: a token's kStageB4 value bytes (its K256 block), rows
// kStageRow4 apart (144 B: the two token rows of a quarter warp's 16 B reads land on disjoint
// banks), and its kStageW4 scale words (MXFP4: one per K128, NVFP4: one per K64)
constexpr int kStageB4 = kUnroll * 32, kStageRow4 = kStageB4 + 16,
              kStageW4 = kNv ? kUnroll : kUnroll / 2;
template <int kTileN>
constexpr int stage_bytes4() {
  return stage_bufs<kTileN / kTile>() * kTileN * (kStageRow4 + kStageW4 * 4);
}

// item_gemm for the FP4 activations (see item_gemm). Per K64 chunk one k64 MMA: the weights are
// the lane's words of the quad transpose (rows g and g + 8, its 8 elements of each 32-block, no K
// permutation), the activations its two words of the chunk (lane order). W: [rows][K/2]; WS:
// MXFP4 one UE8M0 x4 word per 16-row block, K128 and row, NVFP4 one UE4M3 x4 word per 16-row
// block, K64 and row; xrow / xsrow: the token's packed values (K/2 bytes, lane order) and scale
// words (K/128, NVFP4 K/64). A scale word covers two chunks (MXFP4: the chunk's half, shifted to
// the low bytes) or one (NVFP4).
template <int NH>
__device__ __forceinline__ void item_gemm4(float (&acc)[kNbPerWarp][NH][4], const uint8_t* W,
                                           const uint32_t* WS, int nb0, int K,
                                           const uint8_t* const (&xrow)[NH],
                                           const uint32_t* const (&xsrow)[NH], int lane, int nsub,
                                           const uint8_t* const* sxr, const uint32_t* const* sxs,
                                           uint8_t* sx, uint32_t* ss, XRing* xg) {
  constexpr int kSfW = kStageW4;        // scale words per K step
  constexpr int kSfStep = kNv ? 1 : 2;  // K64 chunks per scale word
  const int g = lane / 4, c = lane % 4;
  const int kch = K / 64;
  const uint4* wp[kNbPerWarp][2];  // rows g, g + 8 of block nb0 + j, at this lane's 16 bytes
  const uint32_t* sp[kNbPerWarp];
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
      wp[j][r] =
          reinterpret_cast<const uint4*>(W + size_t((nb0 + j) * 16 + g + 8 * r) * (K / 2)) + c;
    sp[j] = WS + size_t(nb0 + j) * (kch / kSfStep) * 16 + g + (lane & 1) * 8;
  }
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
    for (int h = 0; h < NH; ++h) acc[j][h][0] = acc[j][h][1] = acc[j][h][2] = acc[j][h][3] = 0.f;
  const char* pf = reinterpret_cast<const char*>(W) + size_t(nb0 * 16 + (lane & 15)) * (K / 2);
  auto load_w = [&](int k0, uint4(&q)[kNbPerWarp][kUnroll / 2][2]) {
#pragma unroll
    for (int p = 0; p < kUnroll / 2; ++p)
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) q[j][p][r] = __ldcs(wp[j][r] + (k0 / 2 + p) * 4);
  };
  auto load_s = [&](int k0, uint32_t(&sf)[kNbPerWarp][kSfW]) {
#pragma unroll
    for (int s = 0; s < kSfW; ++s)
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) sf[j][s] = __ldg(sp[j] + (k0 / kSfStep + s) * 16);
  };
  // wv[j][u][b][r]: 32-block b of chunk u, row g / g + 8
  auto unpack = [&](const uint4(&q)[kNbPerWarp][kUnroll / 2][2],
                    uint32_t(&wv)[kNbPerWarp][kUnroll][2][2]) {
#pragma unroll
    for (int p = 0; p < kUnroll / 2; ++p)
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          uint32_t v[4] = {q[j][p][r].x, q[j][p][r].y, q[j][p][r].z, q[j][p][r].w};
          quad_transpose(v, c);
#pragma unroll
          for (int b = 0; b < 4; ++b) wv[j][p * 2 + b / 2][b % 2][r] = v[b];
        }
  };
  auto scale = [&](uint32_t w, int u) { return kNv ? w : w >> ((u & 1) * 16); };
  // one step's MMAs: av[h]: token h's two 16 B of the K256 block, asf[h]: its scale words
  auto step = [&](const uint32_t(&wv)[kNbPerWarp][kUnroll][2][2],
                  const uint32_t(&sfa)[kNbPerWarp][kSfW], const uint4(&av)[NH][2],
                  const uint32_t(&asf)[NH][kSfW]) {
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        const uint32_t a[4] = {wv[j][u][0][0], wv[j][u][0][1], wv[j][u][1][0], wv[j][u][1][1]};
        const uint32_t sa = scale(sfa[j][u / kSfStep], u);
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          if (h >= nsub) continue;
          const uint4& x = av[h][u / 2];
          mma_w4a4<kNv>(acc[j][h], a, u & 1 ? x.z : x.x, u & 1 ? x.w : x.y, sa, 0,
                        scale(asf[h][u / kSfStep], u), 0);
        }
      }
    }
  };
  if constexpr (NH == 1) {
    // the next step's weights and scales load into a second buffer while this step's MMAs run
    const uint4* xp = reinterpret_cast<const uint4*>(xrow[0]) + 2 * c;
    uint4 wq[kNbPerWarp][kUnroll / 2][2], wn[kNbPerWarp][kUnroll / 2][2];
    uint32_t sfa[kNbPerWarp][kSfW], sfn[kNbPerWarp][kSfW];
    load_w(0, wq);
    load_s(0, sfa);
    for (int k0 = 0; k0 < kch; k0 += kUnroll) {
      if (kPfAhead > 0 && lane < 16 && k0 * 32 + kPfAhead < K / 2)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + k0 * 32 + kPfAhead));
      if (k0 + kUnroll < kch) {
        load_w(k0 + kUnroll, wn);
        load_s(k0 + kUnroll, sfn);
      }
      uint4 av[1][2] = {{xp[k0 * 2], xp[k0 * 2 + 1]}};
      uint32_t asf[1][kSfW];
      if constexpr (kNv) {
        const uint4 t = *reinterpret_cast<const uint4*>(xsrow[0] + k0);
        asf[0][0] = t.x, asf[0][1] = t.y, asf[0][2] = t.z, asf[0][3] = t.w;
      } else {
        const uint2 t = *reinterpret_cast<const uint2*>(xsrow[0] + k0 / 2);
        asf[0][0] = t.x, asf[0][1] = t.y;
      }
      uint32_t wv[kNbPerWarp][kUnroll][2][2];
      unpack(wq, wv);
      step(wv, sfa, av, asf);
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
#pragma unroll
        for (int p = 0; p < kUnroll / 2; ++p) wq[j][p][0] = wn[j][p][0], wq[j][p][1] = wn[j][p][1];
#pragma unroll
        for (int s = 0; s < kSfW; ++s) sfa[j][s] = sfn[j][s];
      }
    }
  } else {
    // wider items: the CTA stages the tokens' activations one K step ahead (see item_gemm)
    constexpr int kT = kTile * NH;
    const int ntk = nsub * kTile;
    constexpr int kS = ring_stages<NH>();
    const int nst = kch / kUnroll;
    const uint32_t seq = kS > 0 ? xg->seq : 0u;
    auto stage = [&](int k0, int b) {
      for (int u = threadIdx.x; u < ntk * (kStageB4 / 16); u += blockDim.x) {
        const int tk = u / (kStageB4 / 16), q = u % (kStageB4 / 16);
        cp_async16(sx + (b * kT + tk) * kStageRow4 + q * 16, sxr[tk] + k0 * 32 + q * 16);
      }
      for (int tk = threadIdx.x; tk < ntk; tk += blockDim.x) {
        if constexpr (kNv)
          cp_async16(ss + (b * kT + tk) * kStageW4, sxs[tk] + k0);
        else
          cp_async8(ss + (b * kT + tk) * kStageW4, sxs[tk] + k0 / 2);
      }
    };
    auto issue = [&](int i) {  // K step i into its buffer (the ring: see item_gemm)
      if constexpr (kS > 0) {
        const uint32_t u = seq + uint32_t(i), slot = u % kS;
        if (u >= uint32_t(kS)) mbar_wait(xg->empty + slot, (u / kS - 1) & 1);
        stage(i * kUnroll, int(slot));
        cp_async_arrive(xg->full + slot);
      } else {
        stage(i * kUnroll, i & 1);
        cp_async_commit();
      }
    };
    for (int i = 0; i < (kS > 0 ? kS - 1 : 1) && i < nst; ++i) issue(i);
    for (int i = 0; i < nst; ++i) {
      const int k0 = i * kUnroll;
      const int buf = kS > 0 ? int((seq + uint32_t(i)) % kS) : i & 1;
      if constexpr (kS == 0) {
        if (i + 1 < nst) {
          issue(i + 1);
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
      }
      if (kPfAhead > 0 && lane < 16 && k0 * 32 + kPfAhead < K / 2)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + k0 * 32 + kPfAhead));
      uint32_t wv[kNbPerWarp][kUnroll][2][2];
      {
        uint4 wq[kNbPerWarp][kUnroll / 2][2];
        load_w(k0, wq);
        unpack(wq, wv);
      }
      uint32_t sfa[kNbPerWarp][kSfW];
      load_s(k0, sfa);
      if constexpr (kS > 0)
        mbar_wait(xg->full + buf, ((seq + uint32_t(i)) / kS) & 1);
      else
        __syncthreads();  // this step's activations, staged by every thread
      // the MMAs read each chunk's activations and scale word from the staged buffer as they go:
      // holding the whole step's for every token group spills the 128-register builds
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) {
          const uint32_t a4[4] = {wv[j][u][0][0], wv[j][u][0][1], wv[j][u][1][0], wv[j][u][1][1]};
          const uint32_t sa = scale(sfa[j][u / kSfStep], u);
#pragma unroll
          for (int h = 0; h < NH; ++h) {
            if (h >= nsub) continue;
            const int row = buf * kT + h * kTile + g;
            const uint2 x = reinterpret_cast<const uint2*>(sx + row * kStageRow4)[4 * c + u];
            mma_w4a4<kNv>(acc[j][h], a4, x.x, x.y, sa, 0,
                          scale(ss[row * kStageW4 + u / kSfStep], u), 0);
          }
        }
      }
      if constexpr (kS > 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(xg->empty + buf);
        if (i + kS - 1 < nst) issue(i + kS - 1);
      } else {
        __syncthreads();  // every warp is done with this buffer before the next step stages into it
      }
    }
    if constexpr (kS > 0) xg->seq = seq + uint32_t(nst);
  }
}

// quantize 32 (MXFP4) or 16 (NVFP4) fp32 values to packed E2M1; returns the scale byte. MXFP4: the
// UE8M0 power of two >= amax / 6. NVFP4: the UE4M3 value nearest amax / 6 * scale (the per-tensor
// scale), the codes then divide by the rounded block scale.
__device__ __forceinline__ uint32_t cvt_e2m1x8(const float* v) {  // 8 values, element 0 lowest
  uint32_t r;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "  mov.b32 %0, {b0, b1, b2, b3}; }"
      : "=r"(r)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return r;
}
template <int N>
__device__ __forceinline__ uint8_t quant_fp4(const float (&v)[N], uint32_t (&q)[N / 8],
                                             float tensor_scale) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) amax = fmaxf(amax, fabsf(v[i]));
  float inv;
  uint8_t sc;
  if constexpr (kNv) {
    const __nv_fp8_storage_t f =
        __nv_cvt_float_to_fp8(amax / 6.f * tensor_scale, __NV_SATFINITE, __NV_E4M3);
    const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(f, __NV_E4M3)));
    inv = s > 0.f ? tensor_scale / s : 0.f;
    sc = uint8_t(f);
  } else {
    int e = amax > 0.f ? int(ceilf(log2f(amax / 6.f))) : -127;
    e = max(-127, min(127, e));
    inv = exp2f(float(-e));
    sc = uint8_t(e + 127);
  }
  float t[N];
#pragma unroll
  for (int i = 0; i < N; ++i) t[i] = v[i] * inv;
#pragma unroll
  for (int w = 0; w < N / 8; ++w) q[w] = cvt_e2m1x8(t + 8 * w);
  return sc;
}

// quantize 32 consecutive fp32 values (in registers) to e4m3 with one ue8m0 scale; returns packed
// bytes + scale byte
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

struct Map {  // per-expert token bookkeeping, built identically by every CTA after the dispatch
              // flags
  int cnt[kMaxWorld][kMaxEl];
  int ne[kMaxEl];
  int tiles_prefix[kMaxEl + 1];
  int lag;  // queue order (item_decode): tiles whose FC1 items precede the first FC2 item
};

// This rank's top-k ids as every phase reads them, into rt[t * TOPK + k]: -1 for a masked route,
// an id outside [0, W * EL), or a repeat of an earlier slot of the same token, so a token reaches
// each expert at most once and its dispatch slot stays below TCAP. A thread per route reads its id
// and the token's earlier ones (one cache line, loads in flight together): the int64 ids cost one
// memory latency, not TOPK in a row. Only the first kRtRoutes routes: route() reads the later ones
// from the ids (a call that large is not bound by these latencies, and the copy would cost the
// two-CTA builds their occupancy). Every thread of the CTA calls it.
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
// route u reaches an expert in [lo, hi) (lo >= 0): the dispatch's counting scans test every
// earlier route, so past the shared copy only the routes in range pay the repeat check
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
      const int k = u % a.TOPK;
      const int64_t* ids = a.topk_ids + (u - k);
      const int64_t id = ids[k];
      bool keep = id >= 0 && id < lim;
      for (int j = 0; j < k; ++j) keep &= ids[j] != id;
      rt[u] = keep ? int16_t(id) : int16_t(-1);
    }
  }
  __syncthreads();
}

// Queue order over the tiles (a tile = one expert's kTileN tokens; nblk1 FC1 items, nblk2 FC2
// items): FC1 of the first `lag` tiles, then FC1 of tile t + lag followed by FC2 of tile t, then
// the last FC2s. The partials leave during the whole weight stream instead of after the last FC1,
// and an expert's FC1 has finished (or nearly) when its FC2 is claimed.
__device__ __forceinline__ void item_decode(int item, int ntiles, int nblk1, int nblk2, int lag,
                                            bool& l1, int& tile_g, int& rb) {
  const int head = lag * nblk1, per = nblk1 + nblk2, mid = (ntiles - lag) * per;
  if (item < head) {
    l1 = true, tile_g = item / nblk1, rb = item % nblk1;
  } else if (item < head + mid) {
    const int t = (item - head) / per, r = (item - head) % per;
    l1 = r < nblk1;
    tile_g = l1 ? t + lag : t;
    rb = l1 ? r : r - nblk1;
  } else {
    const int j = item - head - mid;
    l1 = false, tile_g = ntiles - lag + j / nblk2, rb = j % nblk2;
  }
}

// A CTA's first item is static. The first CTAs dispatch this rank's tokens (and send the routing)
// and reach the queue last, so the head of the queue goes to the last CTAs.
__device__ __forceinline__ int first_item(unsigned block, unsigned grid) {
  return int(grid - 1 - block);
}

__device__ __forceinline__ void token_src(const Map& m, int el, int j, int W, int& w, int& i) {
  w = 0;
  i = j;
  while (w < W - 1 && i >= m.cnt[w][el]) {
    i -= m.cnt[w][el];
    ++w;
  }
}

#if MEGAMOE_SM120_GIN_DEVICE
// warp: wait until GIN row chunk c has landed from every source in chk (the sources that send in
// chunks); returns the leading chunks landed (> c), -1 on timeout. The warp that takes the lock
// reads the signals (lane w: source w) and publishes the leading chunks landed from all of them on
// kCtrRdy; the others wait on that word.
__device__ __noinline__ int wait_chunk(const Args& a, const Map& m, unsigned chk, int c, int lane) {
  int* ctr = a.ctr;
  const uint64_t t0 = gtime();
  while (true) {
    const int r = __shfl_sync(0xffffffffu, lane == 0 ? ld_acquire_gpu(ctr + kCtrRdy) : 0, 0);
    if (r > c) return r;
    if (gtime() - t0 > kSpinNs) return -1;
    if (!__shfl_sync(0xffffffffu, lane == 0 ? atomicCAS(ctr + kCtrRdyLock, 0, 1) == 0 : 0, 0)) {
      __nanosleep(256);
      continue;
    }
    uint32_t landed = ~0u;  // bit g: chunk g has landed from this lane's source
    if (lane < a.W && ((chk >> lane) & 1u)) {
      landed = 0;
      ncclGin gin(gin_comm(a), (lane + a.rank) % a.gin.nctx);
#pragma unroll
      for (int g = 0; g < kDispChunks; ++g) {
        if (g < r) {
          landed |= 1u << g;
          continue;
        }
        int rows = 0;
        for (int el = chunk_first(g, a.EL); el < chunk_first(g + 1, a.EL); ++el)
          rows += m.cnt[lane][el];
        const unsigned long long v =
            gin.readSignal(static_cast<ncclGinSignal_t>(kSigChunk + g * kMaxWorld + lane), 64,
                           cuda::memory_order_relaxed);
        if (static_cast<long long>(v - gin_cum(ctr)[(2 + g) * kMaxWorld + lane] - rows) >= 0)
          landed |= 1u << g;
      }
    }
    __threadfence_system();  // the rows of the chunks seen landed are read after this
    int nr = r;
    while (nr < kDispChunks && __all_sync(0xffffffffu, (landed >> nr) & 1u)) ++nr;
    __syncwarp();  // orders every lane's acquire before lane 0's publish (the vote does not)
    if (lane == 0) {
      if (nr > r) {
        __threadfence();  // release the chunk rows before the ready count
        atomicMax(ctr + kCtrRdy, nr);
      }
      atomicExch(ctr + kCtrRdyLock, 0);
    }
  }
}
// warp: an FC1 item of an expert in row chunk c >= rdy (the chunks this CTA knows landed) waits
// for that chunk; returns the chunks known landed, -1 on timeout
__device__ __noinline__ int gate_item(const Args& a, const Map& m, unsigned chk, int item,
                                      int nblk1, int nblk2, int rdy, int lane) {
  bool l1;
  int tile_g, rb;
  item_decode(item, m.tiles_prefix[a.EL], nblk1, nblk2, m.lag, l1, tile_g, rb);
  if (!l1) return rdy;
  int el = 0;
  while (m.tiles_prefix[el + 1] <= tile_g) ++el;
  int c = 0;
  while (c + 1 < kDispChunks && chunk_first(c + 1, a.EL) <= el) ++c;
  return c < rdy ? rdy : wait_chunk(a, m, chk, c, lane);
}
#endif

// s_tile's row (floats) and bytes: dynamic shared memory, so 64-token items fit
constexpr int kTileRow = kRowsPerItem < 256 ? 256 : kRowsPerItem;
template <int kTileN>
__host__ __device__ constexpr int tile_smem_bytes() {
  return kTileN * kTileRow * int(sizeof(float));
}
// CTAs per SM a build is compiled for: two (128 registers, which the unrolled weight loop uses to
// keep loads in flight), one for 64-token items (at 128 registers their accumulators and the
// step's activations spill; with 64 KB of s_tile two would not fit anyway)
template <int kTileN>
__host__ __device__ constexpr int ctas_per_sm() {
  return kTileN >= 64 ? 1 : 2;
}

// kTileN tokens per work item (a multiple of 8): the kTileN / 8 MMAs of a step share each weight
// fragment, so larger items cut the weight traffic when the experts hold many rows each, smaller
// ones keep more of the grid busy when they hold few. Two CTAs per SM (the grid is sized from the
// occupancy): with one, 8-token items fill only one wave of the SMs' load slots
// kGate (GIN, this rank's own routes reach the chunk threshold, so its sources' likely do too): an
// FC1 item waits at its claim for its expert's row chunk from the GIN sources that send in chunks.
// Without, the poller waits for all of their chunks before the queue (the gate's call in the claim
// loop would cost the small batches its registers).
template <int kTileN, bool kGate = false>
__global__ void __launch_bounds__(kWarps * 32, ctas_per_sm<kTileN>())
    sm120_mega_moe_kernel(Args a) {
  constexpr int NH = kTileN / kTile;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int H = a.H, I = a.I, EL = a.EL, W = a.W, TOPK = a.TOPK, TCAP = a.TCAP;
  __shared__ Map m;
  __shared__ int s_item, s_ok, s_epoch;
  __shared__ int s_ntiles;  // this call's tiles once the map is built (the exit's reset bound)
  if (threadIdx.x == 0) s_ntiles = kMaxTiles;
  // L1: [tok][kRowsPerItem/2 inter] / L2: [tok][kRowsPerItem hidden] / dispatch: one MXFP8 token
  // row (H + H/32 bytes); tile_smem_bytes<kTileN>() of dynamic shared memory at launch
  extern __shared__ __align__(16) float s_dyn[];
  float(*s_tile)[kTileRow] = reinterpret_cast<float(*)[kTileRow]>(s_dyn);
  // items wider than 8 tokens stage their activations in s_tile's bytes while their GEMM runs (the
  // epilogues use s_tile only after it): the item's token rows (values / scale words)
  static_assert(tile_smem_bytes<kTileN>() >= (kA4 ? stage_bytes4<kTileN>() : stage_bytes<kTileN>()),
                "activation staging fits s_tile");
  __shared__ const uint8_t* s_xr[kTileN];
  __shared__ const uint32_t* s_xs[kTileN];
  uint8_t* const s_sx = reinterpret_cast<uint8_t*>(&s_tile[0][0]);
  uint32_t* const s_ss = reinterpret_cast<uint32_t*>(s_sx + stage_bufs<NH>() * kTileN *
                                                                (kA4 ? kStageRow4 : kStageRow));
  __shared__ __align__(8) uint64_t s_xfull[kMaxRing], s_xempty[kMaxRing];
  XRing xg{s_xfull, s_xempty, 0u};

  // Phase stamps for Args::stamps (debug). Kept even with stamps null: without them nvcc 13
  // allocates the 8-token loop 128 registers with spills instead of 168 (RTX 6000D, cold L2:
  // 2-11% slower at 1-128 tokens per rank).
  unsigned long long st_[16] = {
      gtime()};  // +8 route-push 9 route-ok 10 map 11 pf 12 flag-sent 13 last FC1 end 14 first FC2
                 // start 15 comb-flag release  // 0 start 1 pushed 2 flags 3 work end 4 comb flags
                 // 5 end 6 L1-wait ns 7 items
  if (threadIdx.x == 0) {  // wraps modulo 2^32 (unsigned: no signed overflow)
    s_epoch = static_cast<int>(*reinterpret_cast<volatile unsigned*>(a.ctr + kCtrEpoch) + 1u);
    if constexpr (ring_stages<NH>() > 0) {
      for (int b = 0; b < ring_stages<NH>(); ++b) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(&s_xfull[b])),
                     "r"(kWarps * 32));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(&s_xempty[b])),
                     "r"(kWarps));
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  // the error word reports this call only (a wait records one no earlier than kSpinNs from now)
  if (blockIdx.x == 0 && threadIdx.x == 0) a.ctr[kCtrErr] = 0;
  __syncthreads();
  const int epoch = s_epoch;
  int* ctr = a.ctr;
  // the rank's routes, read once: the routing counts, the dispatch slots, the prefetch and the
  // combine all scan them
  __shared__ int16_t s_rt[kRtRoutes];
  const int nitems = a.T * TOPK;
  load_routes(a, s_rt);

  // ---------------- routing exchange first (tiny): every rank learns its experts' load from each
  // source before the rows land: per destination rank, this rank's routes to each of its local
  // experts and the number of its tokens routed there (one inbox row each over GIN)
  const int RS = EL + 1;
  // the routes go to the half of the peer's route region this call's epoch parity picks: a peer
  // whose done arrived may still have CTAs that have not read this call's routes when this rank
  // posts the next call's (it cannot get two calls ahead: each call waits for every rank's routes)
  const int rhalf = (epoch & 1) * W * RS;
  const size_t RX = pool_row_bytes(H);
  const int XB = int(act_bytes(H)), XS = int(act_scale_bytes(H));  // a row's values, scales
  const size_t SB = gin_slot_bytes(TCAP, TOPK), GB = gin_block(TCAP, TOPK, H);
  const size_t GBS = gin_stage_block(TCAP, TOPK, EL, H);
  const int PS = pool_slots(TCAP, TOPK, EL);
  if (blockIdx.x == (a.T < int(gridDim.x) ? a.T : int(gridDim.x) - 1)) {
    __shared__ int s_ntok[kMaxWorld];  // this rank's tokens routed to each rank
    for (int u = threadIdx.x; u < W * EL; u += blockDim.x) m.cnt[u / EL][u % EL] = 0;
    if (threadIdx.x < W) s_ntok[threadIdx.x] = 0;
    __syncthreads();
    for (int t = threadIdx.x; t < a.T; t += blockDim.x) {  // m.cnt as scratch: [dst][el]
      unsigned to = 0;
      for (int k = 0; k < TOPK; ++k) {
        const int e = route(a, s_rt, t * TOPK + k);
        if (e < 0) continue;
        atomicAdd(&m.cnt[e / EL][e % EL], 1);
        to |= 1u << (e / EL);
      }
      for (; to; to &= to - 1) atomicAdd(&s_ntok[__ffs(to) - 1], 1);
    }
    __syncthreads();
    for (int u = threadIdx.x; u < W * RS; u += blockDim.x) {
      const int dst = u / RS, v = u % RS;
      const int val = v < EL ? m.cnt[dst][v] : s_ntok[dst];
#if MEGAMOE_SM120_GIN_DEVICE
      if (is_gin(a, dst)) {
        a.gin.stage_route[u] = val;
        continue;
      }
#endif
      a.peers.route[dst][rhalf + a.rank * RS + v] = val;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < W) {  // a thread per rank
      const int dst = threadIdx.x;
#if MEGAMOE_SM120_GIN_DEVICE
      if (is_gin(a, dst))
        gin_put(a, dst, a.gin.off_route + size_t(rhalf + a.rank * RS) * sizeof(int),
                a.gin.off_stage_route + size_t(dst) * RS * sizeof(int), size_t(RS) * sizeof(int),
                ncclGin_WeakSignalAdd{ncclGinSignal_t(kSigRoute + a.rank), 1});
      else
#endif
        st_release_sys(a.peers.route_flag[dst] + a.rank, epoch);
    }
    st_[8] = gtime();
  }

  // ---------------- t=0: this rank's own tokens already tell which local experts are active; pull
  // the head of their FC1 weights into L2 while the rows and the other ranks' routing are in
  // flight, on the CTAs that neither dispatch nor send the routing: the rows must not wait for it
  const int ndisp = min(a.T + 1, int(gridDim.x));
  if (kPf0Bytes > 0 && EL <= 64 && int(blockIdx.x) >= ndisp) {
    __shared__ unsigned long long s_known;
    if (threadIdx.x == 0) s_known = 0;
    __syncthreads();
    for (int u = threadIdx.x; u < nitems; u += blockDim.x) {
      const int e = route(a, s_rt, u);
      if (e >= 0 && e / EL == a.rank) atomicOr(&s_known, 1ull << (e % EL));
    }
    __syncthreads();
    const unsigned long long known = s_known;
    const int nk = __popcll(known);
    if (nk > 0) {
      const size_t per = min(a.l1_stride, kPf0Bytes / nk) & ~size_t(127);
      const size_t lines = per / 128 * nk;
      for (size_t l = size_t(int(blockIdx.x) - ndisp) * blockDim.x + threadIdx.x; l < lines;
           l += size_t(int(gridDim.x) - ndisp) * blockDim.x) {
        const int ki = int(l / (per / 128));
        unsigned long long rest = known;
        for (int q = 0; q < ki; ++q) rest &= rest - 1;
        const int el = __ffsll(rest) - 1;
        const char* p = reinterpret_cast<const char*>(w13_of(a, el)) + (l % (per / 128)) * 128;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
      }
    }
  }

  // ---------------- dispatch: one CTA per token: the staged MXFP8 row into smem, push TOPK copies
  // with every thread
  {
    uint8_t* s_q = reinterpret_cast<uint8_t*>(
        &s_tile[0][0]);  // [XB] quantized values, then [XS] scales (XB + XS <= smem)
    uint8_t* s_sc = s_q + XB;
    __shared__ int s_rowk[8], s_dstk[8], s_posk[8];
    for (int t = blockIdx.x; t < a.T; t += gridDim.x) {
      if constexpr (kA4) {
        if (threadIdx.x < H / 32) {  // one thread per 32-block (16 B): into lane order (K256
                                     // blocks, act_lane_word), the block's words 8c..8c+7 -> lanes
          const int ch = threadIdx.x / 2, hf = threadIdx.x % 2;  // K64 chunk, its 32-block
          const uint4 v = reinterpret_cast<const uint4*>(a.x + size_t(t) * XB)[threadIdx.x];
          uint32_t* d = reinterpret_cast<uint32_t*>(s_q) + (ch / 4) * 32 + 2 * (ch % 4) + hf;
          d[0] = v.x;
          d[8] = v.y;
          d[16] = v.z;
          d[24] = v.w;
        }
        for (int u = threadIdx.x; u < XS; u += blockDim.x)  // the scales, element order
          s_sc[u] = a.x_sf[size_t(t) * XS + u];
      } else {
        if (threadIdx.x < H / 32) {  // one thread per K32 group: the staged codes and their scale
          const uint4* s4 = reinterpret_cast<const uint4*>(a.x + size_t(t) * H + threadIdx.x * 32);
          const uint4 v0 = s4[0], v1 = s4[1];
          // into lane order: block threadIdx.x % 2 of K64 chunk threadIdx.x / 2, lane c at 16c
          uint2* d = reinterpret_cast<uint2*>(s_q + (threadIdx.x / 2) * 64 + (threadIdx.x % 2) * 8);
          d[0] = make_uint2(v0.x, v0.y);
          d[2] = make_uint2(v0.z, v0.w);
          d[4] = make_uint2(v1.x, v1.y);
          d[6] = make_uint2(v1.z, v1.w);
          s_sc[threadIdx.x] = a.x_sf[size_t(t) * (H / 32) + threadIdx.x];
        }
      }
      if (warp < TOPK) {  // warp k: destination row of copy k (slot = tokens t' < t routed to the
                          // same expert)
        const int e = route(a, s_rt, t * TOPK + warp);  // < 0: masked route, nothing to send
        int slot = 0;
        if (e >= 0)
          for (int u = lane; u < t * TOPK; u += 32) slot += route_in(a, s_rt, u, e, e + 1);
        int pre = 0, nd = 0;  // this rank's routes to lower experts of e's rank / to that rank
        if (e >= 0) {
          const int lo = e / EL * EL;
          for (int u = lane; u < nitems; u += 32) {
            const bool to = route_in(a, s_rt, u, lo, lo + EL);
            nd += to;
            pre += to && route(a, s_rt, u) < e;
          }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
          slot += __shfl_xor_sync(0xffffffffu, slot, o);
          pre += __shfl_xor_sync(0xffffffffu, pre, o);
          nd += __shfl_xor_sync(0xffffffffu, nd, o);
        }
#if MEGAMOE_SM120_GIN_DEVICE
        if (e >= 0 && is_gin(a, e / EL) && chunked(nd, W, a.chunk_rows)) {
          // rows in chunks: the copy goes to its packed (el, slot) row, no slot table
          if (lane == 0) {
            a.gin.cidx[t * TOPK + warp] = pre + slot;
            s_posk[warp] = -1;
          }
        } else if (e >= 0 && is_gin(a, e / EL)) {  // slot table entry: packed (el, slot) -> row
          const int d = e / EL;
          int pos = 0;  // the token's row among this rank's tokens t' < t routed to rank d
          for (int u = lane; u < t; u += 32) {
            bool to = false;
            for (int k = 0; k < TOPK; ++k)
              to |= route_in(a, s_rt, u * TOPK + k, d * EL, d * EL + EL);
            pos += to;
          }
#pragma unroll
          for (int o = 16; o; o >>= 1) pos += __shfl_xor_sync(0xffffffffu, pos, o);
          if (lane == 0) {  // the same packed index places this copy's partial on the way back
            reinterpret_cast<int*>(a.gin.stage_row + d * GBS + SB)[pre + slot - slot_words(nd)] =
                pos;
            a.gin.cidx[t * TOPK + warp] = pre + slot;
            s_posk[warp] = pos;
          }
        }
#endif
        if (lane == 0) {
          if (e < 0) {
            s_rowk[warp] = -1;
          } else {
            const int dst = e / EL;  // packed: this rank's block at dst, (local expert, slot) order
            const int row = a.rank * pool_slots(TCAP, TOPK, EL) + pre + slot;
            s_rowk[warp] = row;
            s_dstk[warp] = dst;
          }
        }
      }
      __syncthreads();
      // per copy: XB / 16 uint4 of data, the XS scale bytes as XS / 8 uint2 (a scale row is only
      // 8-byte aligned when XS % 8 == 0), then the int metadata. A copy to a GIN rank
      // goes to that rank's packed staging rows instead (no metadata), only for the token's first
      // copy there: GIN ranks get the token once, into their inbox, whatever number of their
      // experts it routes to.
      const int per = XB / 16 + XS / 8 + 1;
      for (int u = threadIdx.x; u < TOPK * per; u += blockDim.x) {
        const int k = u / per, q = u % per;
        if (s_rowk[k] < 0) continue;
        uint8_t* dst;
        if (is_gin(a, s_dstk[k]) && s_posk[k] < 0) {  // rows in chunks: every copy, packed
          dst = a.gin.stage_row + s_dstk[k] * GBS + size_t(s_rowk[k] - a.rank * PS) * RX;
        } else if (is_gin(a, s_dstk[k])) {
          bool first = q != per - 1;
          for (int k2 = 0; k2 < k; ++k2) first &= !(s_rowk[k2] >= 0 && s_dstk[k2] == s_dstk[k]);
          if (!first) continue;
          dst = a.gin.stage_row + s_dstk[k] * GBS + SB + s_posk[k] * RX;
        } else {
          dst = a.peers.pool[s_dstk[k]] + size_t(s_rowk[k]) * RX;
        }
        if (q < XB / 16)
          reinterpret_cast<uint4*>(dst)[q] = reinterpret_cast<const uint4*>(s_q)[q];
        else if (q < XB / 16 + XS / 8)
          reinterpret_cast<uint2*>(dst + XB)[q - XB / 16] =
              reinterpret_cast<const uint2*>(s_sc)[q - XB / 16];
        else
          *reinterpret_cast<int*>(dst + XB + XS) = t * 8 + k;
      }
      __syncthreads();
    }
  }
  __threadfence_system();
  __syncthreads();
  st_[1] = gtime();
  if (threadIdx.x == 0) s_item = (atomicAdd(ctr + kCtrDispatch, 1) == int(gridDim.x) - 1);
  __syncthreads();
  if (s_item) {  // last CTA out of the dispatch: every row of this rank is visible -> a thread per
                 // P2P rank flags it, then a thread per GIN rank puts its slot table and rows
    if (threadIdx.x < W && !is_gin(a, threadIdx.x))
      st_release_sys(a.peers.recv_flag[threadIdx.x] + a.rank, epoch);
#if MEGAMOE_SM120_GIN_DEVICE
    if (a.gin.mask) {
      // the routing counts staged for each GIN rank: this rank's routes there (its slot table
      // length) and its tokens there (its packed rows)
      __shared__ int s_nd[kMaxWorld];
      if (threadIdx.x < W) s_nd[threadIdx.x] = 0;
      __syncthreads();
      for (int u = threadIdx.x; u < W * RS; u += blockDim.x)
        if (u % RS < EL && is_gin(a, u / RS))
          atomicAdd(&s_nd[u / RS], __ldcg(a.gin.stage_route + u));
      __syncthreads();
      if (threadIdx.x < W && is_gin(a, threadIdx.x) &&
          chunked(s_nd[threadIdx.x], W, a.chunk_rows)) {
        // the copies in chunks of local experts, into the rank's pool block of this rank
        const int d = threadIdx.x;
        int p = 0;
        for (int c = 0; c < kDispChunks; ++c) {
          int rows = 0;
          for (int el = chunk_first(c, EL); el < chunk_first(c + 1, EL); ++el)
            rows += __ldcg(a.gin.stage_route + d * RS + el);
          if (rows > 0)
            gin_put(a, d, a.gin.off_pool + (size_t(a.rank) * PS + p) * RX,
                    a.gin.off_stage_row + d * GBS + size_t(p) * RX, size_t(rows) * RX,
                    ncclGin_WeakSignalAdd{ncclGinSignal_t(kSigChunk + c * kMaxWorld + a.rank),
                                          uint64_t(rows)},
                    (a.rank + d) % a.gin.nctx);
          p += rows;
        }
      } else if (threadIdx.x < W && is_gin(a, threadIdx.x)) {  // one put from the table's start
                                                               // through the last row
        const int d = threadIdx.x, nt = __ldcg(a.gin.stage_route + d * RS + EL);
        const size_t head = SB - size_t(slot_words(s_nd[d])) * sizeof(int);
        gin_put(a, d, a.gin.off_inbox + a.rank * GB + head, a.gin.off_stage_row + d * GBS + head,
                SB - head + size_t(nt) * RX,
                ncclGin_WeakSignalAdd{ncclGinSignal_t(kSigDispatch + a.rank), uint64_t(nt) + 1});
      }
    }
#endif
    st_[12] = gtime();
  }
  __syncthreads();

  // ---------------- per-expert map from the exchanged routing (same slot order as the dispatch)
  {  // one routing put per call from a GIN rank: the signal counts calls (64-bit)
    const unsigned long long calls =
        *reinterpret_cast<volatile unsigned long long*>(ctr + kCtrCalls);
    const bool ok = wait_peers(a, a.peers.route_flag[a.rank], epoch, kFlagRoute, kSigRoute,
                               kErrRouteWait, [&](int) { return calls + 1; });
    if (threadIdx.x == 0) s_ok = ok;
  }
  __syncthreads();
  st_[9] = gtime();
  if (!s_ok) goto exit_kernel;
#if MEGAMOE_SM120_GIN_DEVICE
  __shared__ int s_dn[kMaxWorld];  // GIN source w: tokens it sends here (one inbox row each)
#endif
  {  // every source's counts for this rank's experts, read in one parallel pass
    const int* rb = a.peers.route[a.rank] + rhalf;
    __syncthreads();  // the routing CTA's scratch use of m.cnt is over
    for (int u = threadIdx.x; u < W * EL; u += blockDim.x)
      m.cnt[u / EL][u % EL] = __ldcv(rb + (u / EL) * RS + u % EL);
#if MEGAMOE_SM120_GIN_DEVICE
    if (threadIdx.x < W) s_dn[threadIdx.x] = __ldcv(rb + threadIdx.x * RS + EL);
#endif
  }
  __syncthreads();
#if MEGAMOE_SM120_GIN_DEVICE
  __shared__ unsigned s_chk;  // bit w: GIN source w sends its rows in chunks
  if (warp == 0) {
    int n = 0;
    for (int el = 0; el < EL && lane < W; ++el) n += m.cnt[lane][el];
    const unsigned chk =
        __ballot_sync(0xffffffffu, lane < W && is_gin(a, lane) && chunked(n, W, a.chunk_rows));
    if (lane == 0) s_chk = chk;
  }
  __syncthreads();
#endif
  if (warp == 0) {
    int tiles_sum = 0, tiles_max = 0;
    for (int base = 0; base < EL; base += 32) {
      const int el = base + lane;
      int n = 0;
      if (el < EL)
        for (int w = 0; w < W; ++w) n += m.cnt[w][el];
      int incl = (n + kTileN - 1) / kTileN;
      tiles_max = max(tiles_max, incl);
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
      }
      if (el < EL) {
        m.ne[el] = n;
        m.tiles_prefix[el + 1] = tiles_sum + incl;
      }
      tiles_sum += __shfl_sync(0xffffffffu, incl, 31);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1)
      tiles_max = max(tiles_max, __shfl_xor_sync(0xffffffffu, tiles_max, o));
    if (lane == 0) {  // lag: one wave of CTAs (their static first items are FC1) + an expert's own
                      // later tiles (FC2 waits for every FC1 item of its expert, so keeping
                      // tiles_max avoids starving FC1 behind FC2 on hot experts)
      m.tiles_prefix[0] = 0;
      const int nblk1 = 2 * I / kRowsPerItem;
      m.lag = min(tiles_sum, (int(gridDim.x) + nblk1 - 1) / nblk1 + tiles_max);
      s_ntiles = tiles_sum;
    }
  }
  __syncthreads();
  st_[10] = gtime();
  {  // this CTA's first item is static: pull this warp's share of its weights and scales into L2
     // now. The item is FC1 while the queue head lasts; with few tokens the later CTAs start on
     // FC2 items, whose weights then arrive while FC1 runs. At any tile count: with 1 token per
     // rank the weights arrive between the expert map and the rows
    const int nblk1 = 2 * I / kRowsPerItem, nblk2 = H / kRowsPerItem;
    const int ntiles = m.tiles_prefix[EL];
    const int item = first_item(blockIdx.x, gridDim.x);
    if (item < ntiles * (nblk1 + nblk2)) {
      bool l1;
      int tile_g, rb;
      item_decode(item, ntiles, nblk1, nblk2, m.lag, l1, tile_g, rb);
      int el = 0;
      while (m.tiles_prefix[el + 1] <= tile_g) ++el;
      const int K = l1 ? H : I;
      const int nb0 = (rb * kRowsPerItem) / 16 + warp * kNbPerWarp;
      const char* wb = reinterpret_cast<const char*>(l1 ? w13_of(a, el) : w2_of(a, el)) +
                       size_t(nb0) * 16 * (K / 2);
      const char* sb = reinterpret_cast<const char*>((l1 ? ws13_of(a, el) : ws2_of(a, el)) +
                                                     size_t(nb0) * (K / kSfPer) * 16);
      for (int off = lane * 128; off < kNbPerWarp * 16 * (K / 2); off += 32 * 128)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(wb + off));
      for (int off = lane * 128; off < kNbPerWarp * (K / kSfPer) * 64; off += 32 * 128)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(sb + off));
    }
  }
  st_[11] = gtime();

  // ---------------- wait for every source rank, build the per-expert map
  {  // GIN rank w: one signal per token it sends here, plus its slot table
    bool chunk_ok = true;
#if MEGAMOE_SM120_GIN_DEVICE
    if (blockIdx.x == gridDim.x - 1 && threadIdx.x < 32) {
      const int w = threadIdx.x;
      if (w < W && is_gin(a, w)) {
        const bool ch = (s_chk >> w) & 1u;
        ctr[kCtrCnt + w] = ch ? 0 : s_dn[w] + 1;
        for (int c = 0; c < kDispChunks && ch; ++c) {
          int rows = 0;
          for (int el = chunk_first(c, EL); el < chunk_first(c + 1, EL); ++el) rows += m.cnt[w][el];
          ctr[kCtrCnt + (2 + c) * kMaxWorld + w] = rows;
          // without the gate the poller waits for every chunk before the queue
          if (!kGate && chunk_ok &&
              !gin_wait(a, kSigChunk + c * kMaxWorld + w,
                        gin_cum(ctr)[(2 + c) * kMaxWorld + w] + rows, (w + a.rank) % a.gin.nctx)) {
            chunk_ok = false;
          }
        }
      }
      chunk_ok = __all_sync(0xffffffffu, chunk_ok);
      if (w == 0 && !chunk_ok) atomicExch(ctr + kCtrErr, kErrDispatchWait);
    }
#endif
    const bool ok = wait_peers(
        a, a.peers.recv_flag[a.rank], epoch, kFlagRows, kSigDispatch, kErrDispatchWait, [&](int w) {
#if MEGAMOE_SM120_GIN_DEVICE
          return gin_cum(ctr)[w] + ((s_chk >> w) & 1u ? 0ull : (unsigned long long)s_dn[w] + 1);
#else
          return 0ull;
#endif
        });
    if (threadIdx.x == 0) s_ok = ok && chunk_ok;  // a chunk wait above may have failed
  }
  __syncthreads();
  st_[2] = gtime();
  if (!s_ok) goto exit_kernel;
  {
    const int nblk1 = 2 * I / kRowsPerItem, nblk2 = H / kRowsPerItem;
    const int ntiles = m.tiles_prefix[EL];
    const int n1 = ntiles * nblk1, n2 = ntiles * nblk2;
    const uint8_t* pool = a.peers.pool[a.rank];
    const int g = lane / 4, c = lane % 4;

    bool first = true;
#if MEGAMOE_SM120_GIN_DEVICE
    __shared__ int s_rdy;  // GIN row chunks this CTA has seen land (kGate)
    if (threadIdx.x == 0) s_rdy = 0;
#endif
    while (true) {
      if (!kGate) {
        if (threadIdx.x == 0)
          s_item = first ? first_item(blockIdx.x, gridDim.x)
                         : int(gridDim.x) + atomicAdd(ctr + kCtrQueue, 1);
      } else if (warp == 0) {
        int it = __shfl_sync(0xffffffffu,
                             lane == 0 ? (first ? first_item(blockIdx.x, gridDim.x)
                                                : int(gridDim.x) + atomicAdd(ctr + kCtrQueue, 1))
                                       : 0,
                             0);
#if MEGAMOE_SM120_GIN_DEVICE
        // an FC1 item waits here, at its claim, for its expert's chunk from the GIN sources that
        // send in chunks
        if (s_chk && it < n1 + n2) {
          const int r = gate_item(a, m, s_chk, it, nblk1, nblk2, s_rdy, lane);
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
      st_[7] += 1;
      bool l1;
      int tile_g, rb;
      item_decode(item, ntiles, nblk1, nblk2, m.lag, l1, tile_g, rb);
      int el = 0;
      while (m.tiles_prefix[el + 1] <= tile_g) ++el;
      const int tile = tile_g - m.tiles_prefix[el];
      const int ntok = min(kTileN, m.ne[el] - tile * kTileN);
      int jt[NH];  // this lane's tokens (B column g of each group of 8; a padding lane repeats one)
#pragma unroll
      for (int h = 0; h < NH; ++h) jt[h] = tile * kTileN + (h * 8 + g < ntok ? h * 8 + g : 0);
      // source w: its packed index of (el, slot 0), in its pool block here and in its GIN slot
      // table
      __shared__ int s_pw[kMaxWorld];
#if MEGAMOE_SM120_GIN_DEVICE
      __shared__ const int* s_tab[kMaxWorld];  // GIN source w: that entry in its inbox block
#endif
      if (threadIdx.x < W) {
        const int w = threadIdx.x;
        int p = 0, n = 0;
        for (int e2 = 0; e2 < EL; ++e2) {
          p += e2 < el ? m.cnt[w][e2] : 0;
          n += m.cnt[w][e2];
        }
        s_pw[w] = p;
#if MEGAMOE_SM120_GIN_DEVICE
        if (is_gin(a, w) && !((s_chk >> w) & 1u))
          s_tab[w] = reinterpret_cast<const int*>(a.gin.inbox + w * GB + SB) - slot_words(n) + p;
#endif
      }
      __syncthreads();

      if (!l1) {  // FC2 needs every FC1 item of this expert
        const unsigned long long tw0 = gtime();
        if (threadIdx.x == 0) {
          const int need = ((m.ne[el] + kTileN - 1) / kTileN) * nblk1;
          if (!wait_ge(ctr + kCtrL1 + el, need, false)) {
            atomicExch(ctr + kCtrErr, kErrL1Wait);
            s_ok = 0;
          }
        }
        __syncthreads();
        st_[6] += gtime() - tw0;
        if (!st_[14]) st_[14] = gtime();
        if (!s_ok) goto exit_kernel;
      }

      float acc[kNbPerWarp][NH][4];
      const int nb0 = (rb * kRowsPerItem) / 16 + warp * kNbPerWarp;
      if (l1) {
        const uint8_t* xr[NH];
        const uint32_t* xs[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          int w, i;
          token_src(m, el, jt[h], W, w, i);
          xr[h] = pool + (size_t(w) * PS + s_pw[w] + i) * RX;
#if MEGAMOE_SM120_GIN_DEVICE
          if (is_gin(a, w) && !((s_chk >> w) & 1u))
            xr[h] = a.gin.inbox + w * GB + SB + s_tab[w][i] * RX;
#endif
          xs[h] = reinterpret_cast<const uint32_t*>(xr[h] + XB);
        }
        if constexpr (NH > 1) {
          if (threadIdx.x < kTileN) {  // token tk's row (past the tile's tokens: its first token)
            const int tk = int(threadIdx.x) < ntok ? int(threadIdx.x) : 0;
            int w, i;
            token_src(m, el, tile * kTileN + tk, W, w, i);
            const uint8_t* row = pool + (size_t(w) * PS + s_pw[w] + i) * RX;
#if MEGAMOE_SM120_GIN_DEVICE
            if (is_gin(a, w) && !((s_chk >> w) & 1u))
              row = a.gin.inbox + w * GB + SB + s_tab[w][i] * RX;
#endif
            s_xr[threadIdx.x] = row;
            s_xs[threadIdx.x] = reinterpret_cast<const uint32_t*>(row + XB);
          }
          __syncthreads();
        }
        if constexpr (kA4)
          item_gemm4<NH>(acc, w13_of(a, el), ws13_of(a, el), nb0, H, xr, xs, lane,
                         (ntok + kTile - 1) / kTile, s_xr, s_xs, s_sx, s_ss, &xg);
        else
          item_gemm<NH>(acc, w13_of(a, el), ws13_of(a, el), 2 * I / 16, nb0, H, xr, xs, lane,
                        (ntok + kTile - 1) / kTile, s_xr, s_xs, s_sx, s_ss, &xg);
        if constexpr (ring_stages<NH>() > 0) __syncthreads();  // the ring overlays s_tile
        // SwiGLU: acc rows g (gate) / g+8 (up) of block nb -> inter col nb*8+g; tokens 2c, 2c+1
        constexpr int kItemInter = kRowsPerItem / 2;  // inter cols per item (multiple of 32)
        constexpr int kQ = kNv ? 16 : 32;             // channels per scale
        constexpr int kGroups = kItemInter / kQ;
        static_assert(kItemInter == 64, "an item's FC1 output is one K64 chunk (lane order)");
        const float alpha1 = kNv ? a.alpha1[el] : 1.f;
#pragma unroll
        for (int jb = 0; jb < kNbPerWarp; ++jb) {
          const int col = (warp * kNbPerWarp + jb) * 8 + g;  // 0..kItemInter-1 within the item
#pragma unroll
          for (int th = 0; th < NH; ++th)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float gate = fminf(acc[jb][th][h] * alpha1, a.swiglu_limit);
              const float up =
                  fminf(fmaxf(acc[jb][th][2 + h] * alpha1, -a.swiglu_limit), a.swiglu_limit);
              s_tile[th * 8 + 2 * c + h][col] = gate / (1.f + __expf(-gate)) * up;
            }
        }
        __syncthreads();
        if (threadIdx.x < kTileN * kGroups) {  // one thread per (token, scale group)
          const int tk = threadIdx.x / kGroups, gi = threadIdx.x % kGroups;
          const size_t r = size_t(m.tiles_prefix[el]) * kTileN + tile * kTileN + tk;
          const int col0 = rb * kItemInter + gi * kQ;
          if constexpr (kA4) {
            float v[kQ];
#pragma unroll
            for (int u = 0; u < kQ; ++u) v[u] = s_tile[tk][gi * kQ + u];
            uint32_t q4[kQ / 8];
            const uint8_t sc = quant_fp4<kQ>(v, q4, a.inter_scale);
            if (tk < ntok) {
              // lane order: word gi * kQ / 8 + w of the item's K64 chunk rb (act_lane_word)
              uint32_t* d = reinterpret_cast<uint32_t*>(a.inter + r * act_bytes(I));
#pragma unroll
              for (int w = 0; w < kQ / 8; ++w) d[act_lane_word(rb, gi * (kQ / 8) + w)] = q4[w];
              reinterpret_cast<uint8_t*>(a.inter_s + r * (I / kSfPer))[col0 / kQ] = sc;
            }
          } else {
            float v[32];
#pragma unroll
            for (int u = 0; u < 32; ++u) v[u] = s_tile[tk][gi * 32 + u];
            uint32_t q8[8];
            const uint8_t sc = quant32(v, q8);
            if (tk < ntok) {
              // lane order: block gi of the item's K64 chunk (kItemInter == 64), lane c at 16c
              uint2* d = reinterpret_cast<uint2*>(a.inter + r * I + rb * kItemInter + gi * 8);
#pragma unroll
              for (int c2 = 0; c2 < 4; ++c2) d[2 * c2] = make_uint2(q8[2 * c2], q8[2 * c2 + 1]);
              reinterpret_cast<uint8_t*>(a.inter_s + r * (I / 128))[col0 / 32] = sc;
            }
          }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(ctr + kCtrL1 + el, 1);
        st_[13] = gtime();
      } else {
        const uint8_t* xr[NH];
        const uint32_t* xs[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const size_t r = size_t(m.tiles_prefix[el]) * kTileN + jt[h];
          xr[h] = a.inter + r * act_bytes(I);
          xs[h] = a.inter_s + r * (I / kSfPer);
        }
        if constexpr (NH > 1) {
          if (threadIdx.x < kTileN) {
            const size_t r = size_t(m.tiles_prefix[el]) * kTileN + tile * kTileN +
                             (int(threadIdx.x) < ntok ? int(threadIdx.x) : 0);
            s_xr[threadIdx.x] = a.inter + r * act_bytes(I);
            s_xs[threadIdx.x] = a.inter_s + r * (I / kSfPer);
          }
          __syncthreads();
        }
        if constexpr (kA4)
          item_gemm4<NH>(acc, w2_of(a, el), ws2_of(a, el), nb0, I, xr, xs, lane,
                         (ntok + kTile - 1) / kTile, s_xr, s_xs, s_sx, s_ss, &xg);
        else
          item_gemm<NH>(acc, w2_of(a, el), ws2_of(a, el), H / 16, nb0, I, xr, xs, lane,
                        (ntok + kTile - 1) / kTile, s_xr, s_xs, s_sx, s_ss, &xg);
        if constexpr (ring_stages<NH>() > 0) __syncthreads();  // the ring overlays s_tile
        const float alpha2 = kNv ? a.alpha2[el] : 1.f;
#pragma unroll
        for (int jb = 0; jb < kNbPerWarp; ++jb) {
          const int col = (warp * kNbPerWarp + jb) * 16 + g;  // 0..kRowsPerItem-1 within the item
#pragma unroll
          for (int th = 0; th < NH; ++th)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              s_tile[th * 8 + 2 * c + h][col] = acc[jb][th][h] * alpha2;
              s_tile[th * 8 + 2 * c + h][col + 8] = acc[jb][th][2 + h] * alpha2;
            }
        }
        // the tile's tokens: source rank and slot there, in (source, slot) order
        __shared__ int s_tw[kTileN], s_ti[kTileN];
        if (threadIdx.x < ntok)
          token_src(m, el, tile * kTileN + threadIdx.x, W, s_tw[threadIdx.x], s_ti[threadIdx.x]);
        __syncthreads();
        // push: token tk of this tile -> its source rank's combine slot, kRowsPerItem bf16 in 16 B
        // stores
        constexpr int kVec = kRowsPerItem / 8;
        for (int u = threadIdx.x; u < ntok * kVec; u += blockDim.x) {
          const int tk = u / kVec, q = u % kVec;
          const int w = s_tw[tk], i = s_ti[tk];
          uint32_t pk[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const __nv_bfloat162 b2 =
                __floats2bfloat162_rn(s_tile[tk][q * 8 + 2 * p], s_tile[tk][q * 8 + 2 * p + 1]);
            pk[p] = *reinterpret_cast<const uint32_t*>(&b2);
          }
          __nv_bfloat16* dst;
#if MEGAMOE_SM120_GIN_DEVICE
          if (is_gin(a, w))  // staged in the source's packed (el, slot) order
            dst = a.gin.stage_comb + (size_t(w) * TCAP * TOPK + s_pw[w] + i) * H;
          else
#endif
          {
            const int meta =
                *reinterpret_cast<const int*>(pool + (size_t(w) * PS + s_pw[w] + i) * RX + XB + XS);
            dst = a.peers.comb[w] + (size_t(meta / 8) * TOPK + meta % 8) * H;
          }
          *reinterpret_cast<uint4*>(dst + rb * kRowsPerItem + q * 8) =
              make_uint4(pk[0], pk[1], pk[2], pk[3]);
        }
        __threadfence_system();
        __syncthreads();
#if MEGAMOE_SM120_GIN_DEVICE
        if (a.gin.mask) {  // the tile's last FC2 item puts its finished rows to GIN sources, one
                           // put per run of a GIN source
          __shared__ int s_last;
          if (threadIdx.x == 0) {  // the fence acquires the slices other CTAs wrote (H > 128)
            s_last = atomicAdd(ctr + kCtrTile + tile_g, 1) == nblk2 - 1;
            if (s_last) __threadfence();
          }
          __syncthreads();
          if (s_last && threadIdx.x < ntok && is_gin(a, s_tw[threadIdx.x]) &&
              (threadIdx.x == 0 || s_tw[threadIdx.x - 1] != s_tw[threadIdx.x])) {
            const int w = s_tw[threadIdx.x];
            int n = 1;
            while (threadIdx.x + n < ntok && s_tw[threadIdx.x + n] == w) ++n;
            const size_t r = size_t(s_pw[w] + s_ti[threadIdx.x]);  // packed row, same both sides
            gin_put(a, w, a.gin.off_comb_gin + (size_t(a.rank) * TCAP * TOPK + r) * H * 2,
                    a.gin.off_stage_comb + (size_t(w) * TCAP * TOPK + r) * H * 2, size_t(n) * H * 2,
                    ncclGin_WeakSignalAdd{ncclGinSignal_t(kSigComb + a.rank), uint64_t(n)});
          }
        }
#endif
        if (threadIdx.x == 0) {
          s_item = atomicAdd(ctr + kCtrL2Done, 1) == n2 - 1;
          if (s_item) __threadfence_system();
        }
        __syncthreads();
        if (s_item && threadIdx.x < W) {  // this rank's last FC2 item: tell every source rank, a
                                          // thread per rank
          const int w = threadIdx.x;
#if MEGAMOE_SM120_GIN_DEVICE
          if (is_gin(a, w))  // "done": the source counts it after the rows
            gin_signal(a, w, ncclGin_WeakSignalAdd{ncclGinSignal_t(kSigComb + a.rank), 1});
          else
#endif
            st_release_sys(a.peers.comb_flag[w] + a.rank, epoch);
          st_[15] = gtime();
        }
      }
      __syncthreads();
    }
    if (kGate && !s_ok) goto exit_kernel;  // a chunk wait timed out
    st_[3] = gtime();
    if (n2 == 0 && blockIdx.x == 0 && threadIdx.x < W) {  // no local work: still release every
                                                          // source, a thread per rank
      const int w = threadIdx.x;
      __threadfence_system();
#if MEGAMOE_SM120_GIN_DEVICE
      if (is_gin(a, w))
        gin_signal(a, w, ncclGin_WeakSignalAdd{ncclGinSignal_t(kSigComb + a.rank), 1});
      else
#endif
        st_release_sys(a.peers.comb_flag[w] + a.rank, epoch);
    }
  }

  // ---------------- combine: wait for every expert rank, out[t] = sum_k w[t][k] * partial[t][k]
#if MEGAMOE_SM120_GIN_DEVICE
  __shared__ int s_rows[kMaxWorld];  // this rank's routes per expert rank: GIN rows to expect
  if (a.gin.mask) {
    if (threadIdx.x < W) s_rows[threadIdx.x] = 0;
    __syncthreads();
    for (int u = threadIdx.x; u < nitems; u += blockDim.x) {
      const int e = route(a, s_rt, u);
      if (e >= 0) atomicAdd(&s_rows[e / EL], 1);
    }
    __syncthreads();
  }
#endif
  {  // GIN rank w: one signal per pushed-back row, plus its "done"
#if MEGAMOE_SM120_GIN_DEVICE
    if (blockIdx.x == gridDim.x - 1 && threadIdx.x < W && is_gin(a, threadIdx.x))
      ctr[kCtrCnt + kMaxWorld + threadIdx.x] = s_rows[threadIdx.x] + 1;
#endif
    bool ok = wait_peers(a, a.peers.comb_flag[a.rank], epoch, kFlagComb, kSigComb, kErrCombineWait,
                         [&](int w) {
#if MEGAMOE_SM120_GIN_DEVICE
                           return gin_cum(ctr)[kMaxWorld + w] + s_rows[w] + 1;
#else
                           return 0ull;
#endif
                         });
#if MEGAMOE_SM120_GIN_DEVICE
    // the packed rows (cidx) were written by every CTA's dispatch
    if (threadIdx.x == 0 && a.gin.mask && !wait_ge(ctr + kCtrDispatch, int(gridDim.x), false)) {
      atomicExch(ctr + kCtrErr, kErrCombineWait);
      ok = false;
    }
#endif
    if (threadIdx.x == 0) s_ok = ok;
  }
  __syncthreads();
  st_[4] = gtime();
  if (s_ok) {
    const __nv_bfloat16* comb = a.peers.comb[a.rank];
    const int nvec = a.T * H / 8;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < nvec; v += gridDim.x * blockDim.x) {
      const int t = v / (H / 8), h8 = (v % (H / 8)) * 8;
      float s[8] = {};
      for (int k = 0; k < TOPK; ++k) {
        const int e = route(a, s_rt, t * TOPK + k);
        if (e < 0) continue;  // masked route: never dispatched
        const float wk = a.topk_w[t * TOPK + k];
        const __nv_bfloat16* row = comb + (size_t(t) * TOPK + k) * H;
#if MEGAMOE_SM120_GIN_DEVICE
        if (is_gin(a, e / EL))
          row = a.gin.comb_gin + (size_t(e / EL) * TCAP * TOPK + a.gin.cidx[t * TOPK + k]) * H;
#endif
        const uint4 u = *reinterpret_cast<const uint4*>(row + h8);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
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

exit_kernel:
  __syncthreads();
  st_[5] = gtime();
  if (a.stamps && threadIdx.x == 0)
    for (int u = 0; u < 16; ++u) a.stamps[blockIdx.x * 16 + u] = st_[u];
  if (threadIdx.x == 0) {
    __threadfence();
    const int done = atomicAdd(ctr + kCtrExit, 1);
    if (done ==
        int(gridDim.x) - 1) {  // last CTA out: advance the epoch, reset the per-call counters
      ctr[kCtrEpoch] = epoch;
      *reinterpret_cast<unsigned long long*>(ctr + kCtrCalls) += 1;
      ctr[kCtrDispatch] = 0;
      ctr[kCtrQueue] = 0;
      ctr[kCtrL2Done] = 0;
      for (int el = 0; el < EL; ++el) ctr[kCtrL1 + el] = 0;
      ctr[kCtrRdy] = 0;
      s_item = 1;
    } else {
      s_item = 0;
    }
  }
  __syncthreads();
  if (s_item) {  // last CTA out: its threads reset this call's FC2 tile counters (GIN) and
                 // advance the expected GIN totals by this call's counts (a thread per entry: a
                 // serial loop costs the call microseconds), then exit
    if (a.gin.mask) {
      for (int i = threadIdx.x; i < s_ntiles; i += blockDim.x) ctr[kCtrTile + i] = 0;
      for (int u = threadIdx.x; u < kGinCounts * W; u += blockDim.x) {
        const int i = (u / W) * kMaxWorld + u % W;
        gin_cum(ctr)[i] += ctr[kCtrCnt + i];
        ctr[kCtrCnt + i] = 0;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      ctr[kCtrExit] = 0;
    }
  }
}

}  // namespace flashinfer::megamoe::sm120
