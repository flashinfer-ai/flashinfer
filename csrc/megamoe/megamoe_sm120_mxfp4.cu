// SM120 MXFP4 / NVFP4 MegaMoE launch/binding. The symmetric buffer layout is computed by the nosync
// backend's workspace.py (buffer_layout); `offsets` and `dims` carry it here. Built twice per
// activation format (FLASHINFER_MEGAMOE_SM120_ACT: MXFP8 / MXFP4 / NVFP4): the P2P module, and with
// FLASHINFER_MEGAMOE_SM120_GIN=1 (NCCL Device API) for buffers with NIC (GIN) pairs, whose NCCL
// window and device communicator come from megamoe_sm120_gin_session.cu; each of those again with
// FLASHINFER_MEGAMOE_SM120_MAX_WORLD=32 for groups of more than 8 ranks.
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <flashinfer/megamoe/sm120_mxfp4_mega_moe.cuh>

#include "tvm_ffi_utils.h"

namespace flashinfer::megamoe {
namespace s = sm120;

// offsets: byte offsets into the symmetric buffer, in Sm120Offset order (index 0: total bytes)
enum Sm120Offset : int {
  kOffTotal = 0,
  kOffX,
  kOffXSf,
  kOffTopkIdx,
  kOffTopkWeights,
  kOffPool,
  kOffRecvFlag,
  kOffComb,
  kOffCombFlag,
  kOffRoute,
  kOffRouteFlag,
  kOffInter,
  kOffInterS,
  kOffCtr,
  kOffQbuf,
  kOffQmeta,
  kOffStageRow,
  kOffStageComb,
  kOffCombGin,
  kOffCidx,
  kOffStageRoute,
  kOffP2pCombS,
  kNumSm120Offsets
};

// Compute the per-call physical NIC policy (active GIN context count + kNic* flags) from link
// topology and batch volume, decoupled from EP / world size.
static uint8_t compute_nic_policy(int nic_peers, int max_nic_peers, int p2p_peers,
                                  size_t disp_bytes, size_t nic_disp_bytes, size_t nic_comb_bytes,
                                  size_t weight_bytes, int raw_nctx, bool gate, int& nctx) {
  nctx = (max_nic_peers * raw_nctx > s::kNicMaxQps && raw_nctx > 2) ? 2 : raw_nctx;
  uint8_t flags = 0;
  if (nic_peers <= nctx) flags |= s::kNicMultiWarp;
  if (p2p_peers >= nic_peers) flags |= s::kNicGinFirst;
  if (!gate) {
    const size_t wait_pf_cap =
        (s::kA4 && nic_peers <= s::kWarps &&
         disp_bytes * 10000ull <= weight_bytes * size_t(s::kNicSmallFanoutUnchunkedMaxCommBps))
            ? s::kNicWaitPfSmallFanoutMaxBytes
            : s::kNicWaitPfMaxBytes;
    if (nic_disp_bytes <= wait_pf_cap) flags |= s::kNicWaitPf;
    if (nic_peers <= s::kNicHighFanoutPeers) flags |= s::kNicFastDisp;
  } else {
    if (nic_disp_bytes <= s::kNicSingleSigMinCombBytes ||
        disp_bytes * 10000ull <= weight_bytes * size_t(s::kNicGateWaitPfMaxCommBps))
      flags |= s::kNicGateWaitPf;
    if (nic_peers > s::kNicHighFanoutPeers)
      flags |= s::kNicHighFanout | s::kNicSingleSigComb;
    else if (nic_peers > s::kWarps && nic_comb_bytes >= s::kNicSingleSigMinCombBytes)
      flags |= s::kNicSingleSigComb;
  }
  return flags;
}

// Empirical tile width NT (tokens per item = NT * 8) from expected tokens per local expert
// e = T * TOPK / EL. Matches mm_nic_opt ae85b4e (-rm row-major weights, bf16 combine) across
// EP8 P2P, EP8 NIC, EP16 and EP32 for MXFP8 (W4A8), MXFP4 and NVFP4.
static int select_auto_nt(int W, int H, int I, bool has_gin, float e) {
  if constexpr (!s::kA4) {
    if (W <= 8) {
      if (has_gin) return e <= 8.f ? 1 : e <= 16.f ? 2 : e <= 32.f ? 4 : 8;
      if (I >= 2048)
        return e <= 8.f ? 1 : e <= 16.f ? 2 : (e > 32.f && e < 48.f) ? 8 : e < 96.f ? 4 : 8;
      return e <= 8.f ? 1 : e <= 16.f ? 2 : e < 48.f ? 4 : 8;
    }
    if (W <= 16) {
      if (I >= 2048) {
        if (H >= 5120) return e <= 8.f ? 1 : e <= 16.f ? 2 : e <= 32.f ? 4 : 8;
        return e <= 8.f ? 1 : e <= 16.f ? 2 : ((e > 36.f && e <= 64.f) || e >= 104.f) ? 8 : 4;
      }
      return e <= 8.f ? 1 : e <= 32.f ? 2 : ((e >= 40.f && e <= 56.f) || e >= 80.f) ? 8 : 4;
    }
    if (I >= 2048) {
      if (H >= 5120) return e <= 8.f ? 1 : e <= 16.f ? 2 : e < 48.f ? 4 : 8;
      return e <= 16.f ? 1 : e <= 48.f ? 2 : (e <= 64.f || (e >= 184.f && e <= 200.f)) ? 8 : 4;
    }
    return e <= 12.f ? 1 : e <= 64.f ? 2 : (e >= 128.f && e <= 160.f) ? 8 : 4;
  } else {
    if (W <= 8) {
      if (!has_gin) {
        if (H >= 5120) return e <= 4.f ? 1 : e < 16.f ? 2 : e <= 32.f ? 4 : 8;
        if (I >= 2048) return e <= 8.f ? 1 : e <= 16.f ? 2 : (e > 32.f && e < 60.f) ? 8 : 4;
        return e <= 4.f ? 1 : e <= 16.f ? 2 : (e >= 24.f && e < 40.f) ? 8 : 4;
      }
      return H >= 5120 ? (e <= 8.f    ? 1
                          : e < 16.f  ? 2
                          : e <= 32.f ? 4
                                      : 8)
                       : (e <= 4.f    ? 1
                          : e <= 16.f ? 2
                          : e <= 32.f ? 4
                                      : 8);
    }
    if (W <= 16) {
      if (I >= 2048) {
        if (H >= 5120) return e <= 8.f ? 1 : e <= 16.f ? 2 : e <= 32.f ? 4 : 8;
        return e < 8.f                                        ? 1
               : e <= 16.f                                    ? 2
               : e < 24.f                                     ? 4
               : (e <= 64.f || e >= (s::kNv ? 120.f : 110.f)) ? 8
                                                              : 4;
      }
      return e < 5.f ? 1 : e < 60.f ? 2 : e < (s::kNv ? 80.f : 70.f) ? 4 : 8;
    }
    if (I >= 2048) {
      if (H >= 5120)
        return e < 8.f ? 1 : e < 16.f ? 2 : (!s::kNv || e <= 96.f || e >= 120.f) ? 8 : 4;
      return e <= 16.f ? 1 : e <= 64.f ? 2 : (e <= 104.f || e >= (s::kNv ? 240.f : 220.f)) ? 8 : 4;
    }
    if constexpr (s::kComb != 0) return e <= 12.f ? 1 : e < 72.f ? 2 : e <= 160.f ? 4 : 8;
    return e <= 12.f ? 1 : (e <= (s::kNv ? 140.f : 160.f) ? 2 : 8);
  }
}

// Every CTA of the grid must be resident at once (CTAs wait on each other's flags), so the grid is
// the device's full occupancy and the launch is cooperative.
template <int kTileN, bool kGate>
static int sm120_grid_size(int dev) {
  static int grids[64] = {};
  TVM_FFI_ICHECK(dev >= 0 && dev < 64);
  if (grids[dev] > 0) return grids[dev];
  int sms = 0, occ = 0, coop = 0;
  TVM_FFI_ICHECK_EQ(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev), cudaSuccess);
  TVM_FFI_ICHECK(coop) << "SM120 MegaMoE needs cooperative launch support";
  TVM_FFI_ICHECK_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), cudaSuccess);
  TVM_FFI_ICHECK_EQ(cudaFuncSetAttribute(s::sm120_mega_moe_kernel<kTileN, kGate>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         s::tile_smem_bytes<kTileN>()),
                    cudaSuccess);
  TVM_FFI_ICHECK_EQ(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, s::sm120_mega_moe_kernel<kTileN, kGate>,
                                                    s::kWarps * 32, s::tile_smem_bytes<kTileN>()),
      cudaSuccess);
  return grids[dev] = occ * sms;
}

template <int kTileN, bool kGate = false>
static void sm120_launch(s::Args& a, int dev, cudaStream_t stream) {
  s::sm120_mega_moe_kernel<kTileN, kGate><<<sm120_grid_size<kTileN, kGate>(dev), s::kWarps * 32,
                                            s::tile_smem_bytes<kTileN>(), stream>>>(a);
  TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess);
}

// Both GIN and pure-P2P builds support kGate=true: GIN builds gate FC1 items on their GIN row
// chunk, while pure-P2P builds use kGate=true for chunked peer-push dispatch (p2p_ch).
template <int kTileN>
static void sm120_launch_gated(s::Args& a, int dev, cudaStream_t stream, bool gin_gate,
                               bool want_p2p_ch) {
  bool gate = gin_gate;
#if !FLASHINFER_MEGAMOE_SM120_GIN
  if (want_p2p_ch && sm120_grid_size<kTileN, true>(dev) > a.W + 3) gate = true;
#else
  (void)want_p2p_ch;
#endif
  if (gate) {
    sm120_launch<kTileN, true>(a, dev, stream);
  } else {
    sm120_launch<kTileN, false>(a, dev, stream);
  }
}

void megamoe_sm120_mxfp4_fused(
    tvm::ffi::TensorView y, tvm::ffi::TensorView x_bf16, tvm::ffi::TensorView x_q,
    tvm::ffi::TensorView x_sf, tvm::ffi::TensorView topk_ids, tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView symm_buffer, tvm::ffi::Array<int64_t> symm_buffer_ptrs, int64_t rank_idx,
    tvm::ffi::TensorView l1_weights, tvm::ffi::TensorView l2_weights,
    tvm::ffi::TensorView l1_scales, tvm::ffi::TensorView l2_scales, tvm::ffi::TensorView l1_alpha,
    tvm::ffi::TensorView l2_alpha, double input_scale, double inter_scale,
    tvm::ffi::Array<int64_t> offsets, tvm::ffi::Array<int64_t> dims, int64_t num_tokens,
    int64_t uniform_t, double activation_clamp, tvm::ffi::Array<int64_t> gin,
    int64_t tokens_per_item, bool force_all_gin) {
  TVM_FFI_ICHECK_EQ(offsets.size(), kNumSm120Offsets);
  TVM_FFI_ICHECK_EQ(dims.size(), 5);
  const int world = static_cast<int>(symm_buffer_ptrs.size());
  const int experts = static_cast<int>(dims[0]), topk = static_cast<int>(dims[1]);
  const int hidden = static_cast<int>(dims[2]), inter = static_cast<int>(dims[3]);
  const int capacity = static_cast<int>(dims[4]);
  TVM_FFI_ICHECK(world >= 1 && world <= s::kMaxWorld)
      << world << " ranks on a module built for at most " << s::kMaxWorld;
  TVM_FFI_ICHECK(rank_idx >= 0 && rank_idx < world);
  TVM_FFI_ICHECK(num_tokens >= 0 && num_tokens <= capacity);
  TVM_FFI_ICHECK(capacity <= s::kMaxTokens && topk <= s::kMaxTopk)
      << "capacity " << capacity << " / top-k " << topk << " over the kernel's " << s::kMaxTokens
      << " / " << s::kMaxTopk;
  TVM_FFI_ICHECK_EQ(experts % world, 0);
  TVM_FFI_ICHECK_GE(offsets[kOffCtr + 1] - offsets[kOffCtr], int64_t(s::kCtrInts) * 4)
      << "the buffer layout's counter block is smaller than this build's";
  TVM_FFI_ICHECK(experts / world <= s::kMaxEl)
      << experts / world << " local experts on a module built for at most " << s::kMaxEl;

  s::Args a{};
  char* local = static_cast<char*>(symm_buffer.data_ptr());
  a.x_bf16 = x_bf16.numel() > 0 ? static_cast<const __nv_bfloat16*>(x_bf16.data_ptr()) : nullptr;
  a.x = static_cast<const uint8_t*>(x_q.data_ptr());
  a.x_sf = static_cast<const uint8_t*>(x_sf.data_ptr());
  a.topk_ids = static_cast<const int64_t*>(topk_ids.data_ptr());
  a.topk_w = static_cast<const float*>(topk_weights.data_ptr());
  a.out = static_cast<__nv_bfloat16*>(y.data_ptr());
  a.l1 = static_cast<const uint8_t*>(l1_weights.data_ptr());
  a.l2 = static_cast<const uint8_t*>(l2_weights.data_ptr());
  a.l1s = static_cast<const uint8_t*>(l1_scales.data_ptr());
  a.l2s = static_cast<const uint8_t*>(l2_scales.data_ptr());
  a.l1_stride = static_cast<size_t>(2 * inter) * hidden / 2;
  a.l2_stride = static_cast<size_t>(hidden) * inter / 2;
  a.l1s_stride = a.l1_stride / (s::kNv ? 8 : 16);
  a.l2s_stride = a.l2_stride / (s::kNv ? 8 : 16);
  TVM_FFI_ICHECK_EQ(l1_weights.numel(), int64_t(experts / world) * int64_t(a.l1_stride));
  TVM_FFI_ICHECK_EQ(l2_weights.numel(), int64_t(experts / world) * int64_t(a.l2_stride));
  TVM_FFI_ICHECK_EQ(l1_scales.numel(), int64_t(experts / world) * int64_t(a.l1s_stride));
  TVM_FFI_ICHECK_EQ(l2_scales.numel(), int64_t(experts / world) * int64_t(a.l2s_stride));
  if (s::kNv) {
    TVM_FFI_ICHECK_EQ(l1_alpha.numel(), int64_t(experts / world));
    TVM_FFI_ICHECK_EQ(l2_alpha.numel(), int64_t(experts / world));
    a.alpha1 = static_cast<const float*>(l1_alpha.data_ptr());
    a.alpha2 = static_cast<const float*>(l2_alpha.data_ptr());
    a.input_scale = static_cast<float>(input_scale);
    a.inter_scale = static_cast<float>(inter_scale);
  }
  a.stamps = nullptr;
  a.inter = reinterpret_cast<uint8_t*>(local + offsets[kOffInter]);
  a.inter_s = reinterpret_cast<uint32_t*>(local + offsets[kOffInterS]);
  a.qbuf = reinterpret_cast<uint8_t*>(local + offsets[kOffQbuf]);
  a.qmeta = reinterpret_cast<int2*>(local + offsets[kOffQmeta]);
  a.ctr = reinterpret_cast<int*>(local + offsets[kOffCtr]);

  int raw_nctx = 0;
  int max_nic_peers = 0;
  uint32_t base_gin_mask = 0;
  uint32_t eff_gin_mask = 0;
  int eff_max_nic_peers = 0;
  if (gin.size() > 0) {
#if FLASHINFER_MEGAMOE_SM120_GIN
    TVM_FFI_ICHECK(gin.size() == 4 || gin.size() == 5);
    a.gin.comm = reinterpret_cast<const void*>(gin[0]);
    a.gin.win = reinterpret_cast<void*>(gin[1]);
    base_gin_mask = static_cast<uint32_t>(gin[2]);
    raw_nctx = static_cast<int>(gin[3]);
    TVM_FFI_ICHECK(raw_nctx >= 1);
    const int local_nic_peers = __builtin_popcount(base_gin_mask);
    max_nic_peers = (gin.size() >= 5 && gin[4] > 0) ? static_cast<int>(gin[4]) : local_nic_peers;
    TVM_FFI_ICHECK(max_nic_peers >= local_nic_peers);
    TVM_FFI_ICHECK(!((base_gin_mask >> rank_idx) & 1u)) << "a rank cannot reach itself over GIN";
    const uint32_t all_gin_mask = ((world == 32 ? ~0u : ((1u << world) - 1u)) ^ (1u << rank_idx));
    const bool use_all_gin =
        force_all_gin && (max_nic_peers != 0) && (a.gin.comm != nullptr) && (raw_nctx > 0);
    eff_gin_mask = use_all_gin ? all_gin_mask : base_gin_mask;
    eff_max_nic_peers = use_all_gin ? (world - 1) : max_nic_peers;
    a.gin.base_mask = base_gin_mask;
    a.gin.mask = eff_gin_mask;
    a.gin.raw_nctx = raw_nctx;
    a.gin.base_nctx = (max_nic_peers * raw_nctx > s::kNicMaxQps && raw_nctx > 2) ? 2 : raw_nctx;
    a.gin.nctx = a.gin.base_nctx;
    a.gin.off_route = offsets[kOffRoute];
    a.gin.off_comb_gin = offsets[kOffCombGin];
    a.gin.off_stage_row = offsets[kOffStageRow];
    a.gin.off_stage_comb = offsets[kOffStageComb];
    a.gin.stage_row = reinterpret_cast<uint8_t*>(local + offsets[kOffStageRow]);
    a.gin.stage_comb = reinterpret_cast<s::CombElem*>(local + offsets[kOffStageComb]);
    a.gin.comb_gin = reinterpret_cast<s::CombElem*>(local + offsets[kOffCombGin]);
    a.gin.cidx = reinterpret_cast<int*>(local + offsets[kOffCidx]);
    a.gin.off_stage_route = offsets[kOffStageRoute];
    a.gin.off_pool = offsets[kOffPool];
    a.gin.stage_route = reinterpret_cast<int*>(local + offsets[kOffStageRoute]);
#else
    (void)force_all_gin;
    TVM_FFI_ICHECK(false) << "GIN pairs need the FLASHINFER_MEGAMOE_SM120_GIN module";
#endif
  } else {
    (void)force_all_gin;
  }
  a.gin.comb_row = s::comb_row_bytes(hidden, eff_gin_mask == 0);
  if constexpr (s::kComb != 0) {
    a.gin.p2p_comb_s = reinterpret_cast<float*>(local + offsets[kOffP2pCombS]);
  }
  for (int w = 0; w < world; ++w) {
    char* b = reinterpret_cast<char*>(symm_buffer_ptrs[w]);
    if (b == nullptr || ((base_gin_mask >> w) & 1u))
      continue;  // base GIN peer: no load/store mapping
    a.peers.pool[w] = reinterpret_cast<uint8_t*>(b + offsets[kOffPool]);
    a.peers.recv_flag[w] = reinterpret_cast<int*>(b + offsets[kOffRecvFlag]);
    a.peers.comb[w] = reinterpret_cast<s::CombElem*>(b + offsets[kOffComb]);
    a.peers.comb_flag[w] = reinterpret_cast<int*>(b + offsets[kOffCombFlag]);
    a.peers.route[w] = reinterpret_cast<int*>(b + offsets[kOffRoute]);
    a.peers.route_flag[w] = reinterpret_cast<int*>(b + offsets[kOffRouteFlag]);
  }
  a.T = static_cast<int>(num_tokens);
  a.H = hidden, a.I = inter, a.EL = experts / world, a.W = world, a.TOPK = topk, a.TCAP = capacity;
  a.rank = static_cast<int>(rank_idx);
  a.swiglu_limit = static_cast<float>(activation_clamp);

  // Rank-uniform batch size for host-side tile width, chunk threshold, and NIC policy decisions.
  const int nt_t = static_cast<int>(uniform_t >= 0 ? uniform_t : num_tokens);
  const int width = tokens_per_item ? static_cast<int>(tokens_per_item)
                                    : select_auto_nt(world, hidden, inter, eff_gin_mask != 0,
                                                     static_cast<float>(nt_t) * a.TOPK / a.EL) *
                                          s::kTile;
  const int nt = width / s::kTile;

  // Dynamic chunk threshold + physical NIC policy (all ranks agree via eff_max_nic_peers & nt_t).
  size_t chunk_bytes = static_cast<size_t>(!s::kA4 ? s::kChunkBytesW : s::kChunkBytesF);
  const size_t weight_bytes =
      static_cast<size_t>(a.EL) * 3 * static_cast<size_t>(hidden) * static_cast<size_t>(inter) / 2;
  if (eff_gin_mask) {
    if (!s::kA4 && nt != 4 && eff_max_nic_peers > s::kNicHighFanoutPeers) {
      const size_t max_by_weight = (weight_bytes * size_t(s::kNicHighFanoutW4A8MaxCommBps)) / 10000;
      if (max_by_weight < chunk_bytes) chunk_bytes = max_by_weight;
    } else if (s::kA4 || eff_max_nic_peers <= raw_nctx) {
      const size_t max_by_weight = (weight_bytes * size_t(s::kNicUnchunkedMaxCommBps)) / 10000;
      const size_t max_by_nic = (s::kNicWaitPfMaxBytes * size_t(world)) / size_t(eff_max_nic_peers);
      size_t dyn_bytes = std::min(max_by_weight, max_by_nic);
      if (s::kA4 && eff_max_nic_peers <= s::kWarps) {
        const size_t sf_weight =
            (weight_bytes * size_t(s::kNicSmallFanoutUnchunkedMaxCommBps)) / 10000;
        const size_t sf_nic =
            (s::kNicWaitPfSmallFanoutMaxBytes * size_t(world)) / size_t(eff_max_nic_peers);
        dyn_bytes = std::max(dyn_bytes, std::min(sf_weight, sf_nic));
      }
      if (dyn_bytes > chunk_bytes) chunk_bytes = dyn_bytes;
    }
  }
  const size_t rx = s::pool_row_bytes(hidden);
  a.chunk_rows = s::kDispChunks > 1 ? static_cast<int>((chunk_bytes + rx - 1) / rx) : INT_MAX;
  const bool gin_gate = eff_gin_mask && s::chunked(nt_t * a.TOPK, 1, a.chunk_rows);
  if (eff_gin_mask) {
    const int nic_peers = __builtin_popcount(eff_gin_mask);
    const int p2p_peers = world - nic_peers;
    const size_t disp_bytes = static_cast<size_t>(nt_t) * a.TOPK * rx;
    const size_t nic_disp_bytes = (disp_bytes * size_t(nic_peers)) / size_t(world);
    const size_t comb_rb = s::comb_row_bytes(hidden, false);
    const size_t nic_comb_bytes =
        (static_cast<size_t>(nt_t) * a.TOPK * size_t(nic_peers) * comb_rb) / size_t(world);
    int eff_nctx = raw_nctx;
    a.gin.flags =
        compute_nic_policy(nic_peers, eff_max_nic_peers, p2p_peers, disp_bytes, nic_disp_bytes,
                           nic_comb_bytes, weight_bytes, raw_nctx, gin_gate, eff_nctx);
    a.gin.nctx = eff_nctx;
  }
  const bool want_p2p_ch = (eff_gin_mask == 0) && (max_nic_peers == 0) &&
                           a.EL >= s::p2p_nchunks(a.T, a.TOPK, a.EL, a.I) && a.T >= 8;

  ffi::CUDADeviceGuard device_guard(y.device().device_id);
  const int dev = y.device().device_id;
  cudaStream_t stream = get_stream(y.device());
  switch (width) {
    case 8:
      sm120_launch_gated<8>(a, dev, stream, gin_gate, want_p2p_ch);
      break;
    case 16:
      sm120_launch_gated<16>(a, dev, stream, gin_gate, want_p2p_ch);
      break;
    case 24:
      sm120_launch<24, false>(a, dev, stream);
      break;
    case 32:
      sm120_launch_gated<32>(a, dev, stream, gin_gate, want_p2p_ch);
      break;
    case 64:
      sm120_launch_gated<64>(a, dev, stream, gin_gate, want_p2p_ch);
      break;
    default:
      TVM_FFI_ICHECK(false) << "tokens_per_item must be 8, 16, 24, 32 or 64, got " << width;
  }
}

}  // namespace flashinfer::megamoe

TVM_FFI_DLL_EXPORT_TYPED_FUNC(megamoe_sm120_mxfp4_fused,
                              flashinfer::megamoe::megamoe_sm120_mxfp4_fused);
