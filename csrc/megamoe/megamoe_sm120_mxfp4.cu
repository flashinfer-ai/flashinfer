// SM120 MXFP4 MegaMoE launch/binding. The symmetric buffer layout is computed by the nosync
// backend's workspace.py (buffer_layout); `offsets` and `dims` carry it here. Built twice per
// activation format (FLASHINFER_MEGAMOE_SM120_ACT: MXFP8 / MXFP4 / NVFP4): the P2P module, and with
// FLASHINFER_MEGAMOE_SM120_GIN=1 (NCCL Device API) for buffers with NIC (GIN) pairs, whose NCCL
// window and device communicator come from megamoe_sm120_gin_session.cu; each of those again with
// FLASHINFER_MEGAMOE_SM120_MAX_WORLD=32 for groups of more than 8 ranks.
#include <cuda_runtime.h>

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
  kOffRecvCnt,
  kOffRecvFlag,
  kOffComb,
  kOffCombFlag,
  kOffRoute,
  kOffRouteFlag,
  kOffInter,
  kOffInterS,
  kOffCtr,
  kOffStageRow,
  kOffInbox,
  kOffStageComb,
  kOffCombGin,
  kOffCidx,
  kOffStageRoute,
  kNumSm120Offsets
};

// Default work-item width from the routed rows each local expert averages, e = T * TOPK / EL:
// 32 from e 16, else 16; beyond 8 ranks, for experts of H < 5120, 32 only above e 32 (up to 16
// ranks) or from e 48 (W4A8) / 80 (W4A4) beyond 16 ranks (their second pass of the weights costs
// less than the wider item's longer FC2 tail over the NIC). An empirical default, not the
// optimum: forced 8 / 16 / 32 / 64 sweeps on RTX 6000D (CX8 hosts, EP8 / EP16 / EP32), cold L2,
// balanced routing, DeepSeek-V4-Flash, DeepSeek-V4.1-Flash and GLM-5.3-Flash, 1-224 tokens per
// rank, every activation format. With row-major weights 8 was never faster than 16, and 64
// (1 CTA/SM) was slower than 32 (2 CTAs/SM) up to 224 tokens per rank. Re-sweep
// (tokens_per_item) for the model, EP size, network and routing you deploy.
__host__ __device__ constexpr bool wide_items(int T, int TOPK, int EL, int W, int H) {
  if (W > 16 && H < 5120) return T * TOPK >= (s::kA4 ? 80 : 48) * EL;
  return W > 8 && H < 5120 ? T * TOPK > 32 * EL : T * TOPK >= 16 * EL;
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
  void* params[] = {&a};
  TVM_FFI_ICHECK_EQ(cudaLaunchCooperativeKernel(
                        reinterpret_cast<const void*>(s::sm120_mega_moe_kernel<kTileN, kGate>),
                        dim3(sm120_grid_size<kTileN, kGate>(dev)), dim3(s::kWarps * 32), params,
                        s::tile_smem_bytes<kTileN>(), stream),
                    cudaSuccess);
}

// the build with GIN pairs also has the variant that gates FC1 items on their GIN row chunk
template <int kTileN>
static void sm120_launch_gated(s::Args& a, int dev, cudaStream_t stream, bool gate) {
#if FLASHINFER_MEGAMOE_SM120_GIN
  if (gate) return sm120_launch<kTileN, true>(a, dev, stream);
#endif
  sm120_launch<kTileN>(a, dev, stream);
}

void megamoe_sm120_mxfp4_fused(tvm::ffi::TensorView y, tvm::ffi::TensorView symm_buffer,
                               tvm::ffi::Array<int64_t> symm_buffer_ptrs, int64_t rank_idx,
                               tvm::ffi::TensorView l1_weights, tvm::ffi::TensorView l2_weights,
                               tvm::ffi::TensorView l1_scales, tvm::ffi::TensorView l2_scales,
                               tvm::ffi::TensorView l1_alpha, tvm::ffi::TensorView l2_alpha,
                               double inter_scale, tvm::ffi::Array<int64_t> offsets,
                               tvm::ffi::Array<int64_t> dims, int64_t num_tokens,
                               double activation_clamp, tvm::ffi::Array<int64_t> gin,
                               int64_t tokens_per_item) {
  // dims: [num_experts, num_topk, hidden, intermediate_hidden, num_max_tokens_per_rank]
  // l1/l2_weights: row-major packed E2M1 [EL][2I][H/2] / [EL][H][I/2] (the cake / cutedsl layout);
  // l1/l2_scales: [EL][bytes] UE8M0 words per 16-row block and K128 (NVFP4 build: UE4M3 words per
  // 16-row block and K64)
  // l1/l2_alpha: NVFP4 build: [EL] float32 dequantization of the two GEMMs; inter_scale: its FC1
  // output's per-tensor scale (both unused, may be empty, in the other builds)
  // gin: [] (every pair P2P) or [device ncclDevComm*, ncclWindow_t, GIN rank mask, GIN contexts]
  TVM_FFI_ICHECK_EQ(offsets.size(), kNumSm120Offsets);
  TVM_FFI_ICHECK_EQ(dims.size(), 5);
  const int world = static_cast<int>(symm_buffer_ptrs.size());
  const int experts = static_cast<int>(dims[0]), topk = static_cast<int>(dims[1]);
  const int hidden = static_cast<int>(dims[2]), inter = static_cast<int>(dims[3]);
  const int capacity = static_cast<int>(dims[4]);
  TVM_FFI_ICHECK(world >= 1 && world <= s::kMaxWorld)
      << world << " ranks on a module built for at most " << s::kMaxWorld;
  TVM_FFI_ICHECK(rank_idx >= 0 && rank_idx < world);
  TVM_FFI_ICHECK(num_tokens >= 1 && num_tokens <= capacity);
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
  a.x = reinterpret_cast<const uint8_t*>(local + offsets[kOffX]);
  a.x_sf = reinterpret_cast<const uint8_t*>(local + offsets[kOffXSf]);
  a.topk_ids = reinterpret_cast<const int64_t*>(local + offsets[kOffTopkIdx]);
  a.topk_w = reinterpret_cast<const float*>(local + offsets[kOffTopkWeights]);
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
    a.inter_scale = static_cast<float>(inter_scale);
  }
  a.stamps = nullptr;
  a.inter = reinterpret_cast<uint8_t*>(local + offsets[kOffInter]);
  a.inter_s = reinterpret_cast<uint32_t*>(local + offsets[kOffInterS]);
  a.ctr = reinterpret_cast<int*>(local + offsets[kOffCtr]);
  if (gin.size() > 0) {
#if FLASHINFER_MEGAMOE_SM120_GIN
    TVM_FFI_ICHECK_EQ(gin.size(), 4);
    a.gin.comm = reinterpret_cast<const void*>(gin[0]);
    a.gin.win = reinterpret_cast<void*>(gin[1]);
    a.gin.mask = static_cast<uint32_t>(gin[2]);
    a.gin.nctx = static_cast<int>(gin[3]);
    TVM_FFI_ICHECK(a.gin.nctx >= 1);
    // A buffer of at most 256 tokens per rank posts on and polls only the first 2 contexts
    // (halving per-poll signal loads); every rank has the same capacity, so both ends agree.
    if (capacity <= 256 && a.gin.nctx > 2) a.gin.nctx = 2;
    TVM_FFI_ICHECK(!((a.gin.mask >> rank_idx) & 1u)) << "a rank cannot reach itself over GIN";
    a.gin.off_route = offsets[kOffRoute];
    a.gin.off_inbox = offsets[kOffInbox];
    a.gin.off_comb_gin = offsets[kOffCombGin];
    a.gin.off_stage_row = offsets[kOffStageRow];
    a.gin.off_stage_comb = offsets[kOffStageComb];
    a.gin.stage_row = reinterpret_cast<uint8_t*>(local + offsets[kOffStageRow]);
    a.gin.inbox = reinterpret_cast<uint8_t*>(local + offsets[kOffInbox]);
    a.gin.stage_comb = reinterpret_cast<__nv_bfloat16*>(local + offsets[kOffStageComb]);
    a.gin.comb_gin = reinterpret_cast<__nv_bfloat16*>(local + offsets[kOffCombGin]);
    a.gin.cidx = reinterpret_cast<int*>(local + offsets[kOffCidx]);
    a.gin.off_stage_route = offsets[kOffStageRoute];
    a.gin.off_pool = offsets[kOffPool];
    a.gin.stage_route = reinterpret_cast<int*>(local + offsets[kOffStageRoute]);
#else
    TVM_FFI_ICHECK(false) << "GIN pairs need the FLASHINFER_MEGAMOE_SM120_GIN module";
#endif
  }
  for (int w = 0; w < world; ++w) {
    char* b = reinterpret_cast<char*>(symm_buffer_ptrs[w]);
    if (b == nullptr) continue;  // GIN peer: no load/store mapping
    a.peers.pool[w] = reinterpret_cast<uint8_t*>(b + offsets[kOffPool]);
    a.peers.recv_cnt[w] = reinterpret_cast<int*>(b + offsets[kOffRecvCnt]);
    a.peers.recv_flag[w] = reinterpret_cast<int*>(b + offsets[kOffRecvFlag]);
    a.peers.comb[w] = reinterpret_cast<__nv_bfloat16*>(b + offsets[kOffComb]);
    a.peers.comb_flag[w] = reinterpret_cast<int*>(b + offsets[kOffCombFlag]);
    a.peers.route[w] = reinterpret_cast<int*>(b + offsets[kOffRoute]);
    a.peers.route_flag[w] = reinterpret_cast<int*>(b + offsets[kOffRouteFlag]);
  }
  a.T = static_cast<int>(num_tokens);
  a.H = hidden, a.I = inter, a.EL = experts / world, a.W = world, a.TOPK = topk, a.TCAP = capacity;
  a.rank = static_cast<int>(rank_idx);
  a.swiglu_limit = static_cast<float>(activation_clamp);
  a.chunk_rows = static_cast<int>((s::kChunkBytes + s::pool_row_bytes(hidden) - 1) /
                                  s::pool_row_bytes(hidden));

  ffi::CUDADeviceGuard device_guard(y.device().device_id);
  const int dev = y.device().device_id;
  cudaStream_t stream = get_stream(y.device());
  // Work-item width (tokens_per_item: 8, 16, 24, 32 or 64; 0 = the default above). Items
  // wider than 8 stage their activations once per CTA and skip their empty groups of 8, so a wider
  // item cuts the weight passes of experts with many rows.
  const int width = tokens_per_item ? static_cast<int>(tokens_per_item)
                    : wide_items(a.T, a.TOPK, a.EL, world, hidden) ? 32
                                                                   : 16;
  // GIN row chunks gated per FC1 item when this rank's own routes reach the chunk threshold (its
  // sources' likely do too); the 8- and 24-token builds keep the poller's wait for every chunk
  const bool gate = a.gin.mask && s::chunked(a.T * a.TOPK, 1, a.chunk_rows);
  switch (width) {
    case 8:
      sm120_launch<8>(a, dev, stream);
      break;
    case 16:
      sm120_launch_gated<16>(a, dev, stream, gate);
      break;
    case 24:
      sm120_launch<24>(a, dev, stream);
      break;
    case 32:
      sm120_launch_gated<32>(a, dev, stream, gate);
      break;
    case 64:
      sm120_launch_gated<64>(a, dev, stream, gate);
      break;
    default:
      TVM_FFI_ICHECK(false) << "tokens_per_item must be 8, 16, 24, 32 or 64, got " << width;
  }
}

}  // namespace flashinfer::megamoe

TVM_FFI_DLL_EXPORT_TYPED_FUNC(megamoe_sm120_mxfp4_fused,
                              flashinfer::megamoe::megamoe_sm120_mxfp4_fused);
