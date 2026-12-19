// MXFP4 fused launch/binding. Weights use contiguous chunk-major decode tiles;
// activation descriptors, buffer ABI and communication primitives are shared.
// Built with `kInKernelWeightCopy`, the kernel also copies the changed redundant
// expert slots of a replica plan from their resident ranks' weight arenas.
#include "megamoe_sm90_common.cuh"
#include "megamoe_sm90_eplb_common.cuh"
#include "megamoe_sm90_mxfp4_config.inc"

namespace flashinfer::megamoe {
namespace cfg = config;

namespace {

void launch(tvm::ffi::TensorView y, tvm::ffi::TensorView symm_buffer,
            tvm::ffi::Array<int64_t> symm_buffer_ptrs, int64_t rank_idx,
            tvm::ffi::TensorView l1_weights, tvm::ffi::TensorView l2_weights,
            tvm::ffi::Array<int64_t> offsets, int64_t num_tokens,
            tvm::ffi::Optional<tvm::ffi::TensorView> cumulative_local_expert_recv_stats,
            tvm::ffi::Optional<tvm::ffi::TensorView> l1_global_scales,
            tvm::ffi::Optional<tvm::ffi::TensorView> l2_global_scales,
            tvm::ffi::Array<int64_t> input_block_ptrs, tvm::ffi::Array<int64_t> combine_block_ptrs,
            tvm::ffi::Array<int64_t> link_ranks, tvm::ffi::Array<int64_t> link_nodes_at_mirror,
            tvm::ffi::Array<int64_t> link_lsa_offsets, int64_t dev_comm_ptr, int64_t window_handle,
            int64_t window_base, int64_t gin_context,
            const eplb::InKernelCopy<cfg::kNumRanks>& in_kernel_copy) {
  TVM_FFI_ICHECK_EQ(symm_buffer_ptrs.size(), cfg::kNumRanks);
  TVM_FFI_ICHECK_GE(rank_idx, 0);
  TVM_FFI_ICHECK_LT(rank_idx, cfg::kNumRanks);
  TVM_FFI_ICHECK_GE(num_tokens, 1);
  TVM_FFI_ICHECK_LE(num_tokens, cfg::kNumMaxTokensPerRank);
  if constexpr (cfg::kHpcTpPartials) {
    TVM_FFI_ICHECK_EQ(y.ndim(), 3);
    TVM_FFI_ICHECK_EQ(y.size(0), cfg::kNumRanks / cfg::kNumNodes);
    TVM_FFI_ICHECK_EQ(y.size(1), num_tokens);
    TVM_FFI_ICHECK_EQ(y.size(2), cfg::kHidden);
    TVM_FFI_ICHECK_EQ(offsets[16], static_cast<int64_t>(cfg::kNumMaxTokensPerRank) * cfg::kHidden *
                                       sizeof(nv_bfloat16) * (cfg::kNumRanks / cfg::kNumNodes));
  }
  if constexpr (cfg::kHpcRmsClip) {
    const int64_t scratch_base = (offsets[0] + 127) & ~int64_t{127};
    const int64_t scratch_bytes = static_cast<int64_t>(cfg::kNumMaxPoolTokens) *
                                  cfg::kIntermediateHidden * sizeof(nv_bfloat16);
    TVM_FFI_ICHECK_GE(symm_buffer.numel(), scratch_base + scratch_bytes)
        << "HPC RMSClip needs a BF16 activation scratch buffer";
  }
  TVM_FFI_ICHECK_EQ(l1_weights.ndim(), 3);
  TVM_FFI_ICHECK_EQ(l2_weights.ndim(), 3);
  TVM_FFI_ICHECK_EQ(l1_weights.size(2), cfg::kWeightTileBytes);
  TVM_FFI_ICHECK_EQ(l2_weights.size(2), cfg::kWeightTileBytes);
  CHECK_CUDA(l1_weights);
  CHECK_CUDA(l2_weights);
  CHECK_CONTIGUOUS(l1_weights);
  CHECK_CONTIGUOUS(l2_weights);
  const DLDataType u8{kDLUInt, 8, 1};
  TVM_FFI_ICHECK_EQ(l1_weights.dtype(), u8);
  TVM_FFI_ICHECK_EQ(l2_weights.dtype(), u8);
  TVM_FFI_ICHECK_EQ(l1_weights.device().device_id, y.device().device_id);
  TVM_FFI_ICHECK_EQ(l2_weights.device().device_id, y.device().device_id);
  TVM_FFI_ICHECK_EQ(l1_weights.size(0), cfg::kNumExperts / cfg::kNumRanks);
  TVM_FFI_ICHECK_EQ(l2_weights.size(0), cfg::kNumExperts / cfg::kNumRanks);
  constexpr uint32_t kWeightHidden = cfg::kHpcLogicalHidden ? cfg::kHpcLogicalHidden : cfg::kHidden;
  TVM_FFI_ICHECK_EQ(l1_weights.size(1),
                    (cfg::kIntermediateHidden * 2 / 128) * (kWeightHidden / 128));
  TVM_FFI_ICHECK_EQ(l2_weights.size(1), (kWeightHidden / 128) * (cfg::kIntermediateHidden / 128));
  if constexpr (cfg::kWeightTileBytes == 8448 || cfg::kWeightTileBytes == 16384) {
    TVM_FFI_ICHECK(num_tokens == 1 || num_tokens == 4 || num_tokens == 8 || num_tokens == 16 ||
                   num_tokens == 32 || num_tokens == 64 ||
                   (cfg::kWeightTileBytes == 8448 && (num_tokens == 128 || num_tokens == 256)) ||
                   (cfg::kNumRanks == 8 &&
                    (num_tokens == 2 || (cfg::kWeightTileBytes == 16384 && num_tokens == 128))))
        << "unsupported token count for the prepared weight format";
  }
  const DLDataType fp8{kDLFloat8_e4m3fn, 8, 1}, f32{kDLFloat, 32, 1};
  using detail::make_tma_2d_desc;
  using detail::make_tma_sf_desc;
  using detail::offset_ptr;

  auto tm_l1 = make_tma_2d_desc(offset_ptr(symm_buffer, offsets[5]), fp8, cfg::kHidden,
                                cfg::kNumMaxPoolTokens, 128, cfg::kBlockM, cfg::kHidden, 128);
  auto tm_l1_sf = make_tma_sf_desc(offset_ptr(symm_buffer, offsets[6]), f32,
                                   cfg::kNumPaddedSFPoolTokens, cfg::kHidden, cfg::kBlockM, 128);
  auto tm_out = make_tma_2d_desc(offset_ptr(symm_buffer, offsets[7]), fp8, cfg::kIntermediateHidden,
                                 cfg::kNumMaxPoolTokens, cfg::kBlockN / 2, cfg::kBlockM,
                                 cfg::kIntermediateHidden, 0);
  auto tm_l2 =
      make_tma_2d_desc(offset_ptr(symm_buffer, offsets[7]), fp8, cfg::kIntermediateHidden,
                       cfg::kNumMaxPoolTokens, 128, cfg::kBlockM, cfg::kIntermediateHidden, 128);
  auto tm_l2_sf =
      make_tma_sf_desc(offset_ptr(symm_buffer, offsets[8]), f32, cfg::kNumPaddedSFPoolTokens,
                       cfg::kIntermediateHidden, cfg::kBlockM, cfg::kBlockN / 2);
  const std::vector<int64_t> ptrs(symm_buffer_ptrs.begin(), symm_buffer_ptrs.end());
  layout::SymBuffer<cfg::kNumRanks> sym_buffer(ptrs, static_cast<uint32_t>(rank_idx));
  // Where each peer's input block and combine block are addressed: the peer's
  // own buffer inside this NVLink domain, its mirror's inbox / outbox otherwise.
  TVM_FFI_ICHECK_EQ(input_block_ptrs.size(), cfg::kNumRanks);
  TVM_FFI_ICHECK_EQ(combine_block_ptrs.size(), cfg::kNumRanks);
  const std::vector<int64_t> input_blocks(input_block_ptrs.begin(), input_block_ptrs.end());
  const std::vector<int64_t> combine_blocks(combine_block_ptrs.begin(), combine_block_ptrs.end());
  layout::SymRegions<cfg::kNumRanks> sym_regions(input_blocks, combine_blocks,
                                                 input_blocks[rank_idx], combine_blocks[rank_idx]);
  constexpr int64_t kNumRemoteNodes = cfg::kNumNodes - 1;
  TVM_FFI_ICHECK_EQ(link_ranks.size(), kNumRemoteNodes);
  TVM_FFI_ICHECK_EQ(link_nodes_at_mirror.size(), kNumRemoteNodes);
  TVM_FFI_ICHECK_EQ(link_lsa_offsets.size(), kNumRemoteNodes);
  comm::RemoteLinks<cfg::kNumNodes - 1> remote_links{};
  for (int64_t j = 0; j < kNumRemoteNodes; ++j) {
    TVM_FFI_ICHECK(link_ranks[j] >= 0 and link_ranks[j] < cfg::kNumRanks)
        << "mirror rank out of range";
    TVM_FFI_ICHECK(link_lsa_offsets[j] != 0 or (dev_comm_ptr != 0 and window_handle != 0))
        << "a mirror rank on another host needs the GIN device communicator and window";
    remote_links.peers[j] = {static_cast<uint32_t>(link_ranks[j]),
                             static_cast<uint32_t>(link_nodes_at_mirror[j]), link_lsa_offsets[j]};
  }
  remote_links.dev_comm = reinterpret_cast<const void*>(dev_comm_ptr);
  remote_links.window = reinterpret_cast<void*>(window_handle);
  remote_links.window_base = window_base;
  remote_links.gin_context = static_cast<uint32_t>(gin_context);
  void* output = y.data_ptr();
  auto* stats = detail::optional_tensor_ptr<int>(cumulative_local_expert_recv_stats);
  const auto* w1 = static_cast<const uint8_t*>(l1_weights.data_ptr());
  const auto* w2 = static_cast<const uint8_t*>(l2_weights.data_ptr());
  const float* gs1 = detail::optional_tensor_ptr<const float>(l1_global_scales);
  const float* gs2 = detail::optional_tensor_ptr<const float>(l2_global_scales);
  uint32_t tokens = static_cast<uint32_t>(num_tokens);
  const uint8_t* zero_weight_record = nullptr;
  if constexpr (cfg::kHpcLogicalHidden != 0) {
    TVM_FFI_ICHECK_EQ(offsets.size(), 19);
    int64_t tail_begin = offsets[0];
    if constexpr (cfg::kHpcRmsClip) {
      tail_begin =
          ((tail_begin + 127) & ~int64_t{127}) + static_cast<int64_t>(cfg::kNumMaxPoolTokens) *
                                                     cfg::kIntermediateHidden * sizeof(nv_bfloat16);
    }
    TVM_FFI_ICHECK_GE(offsets[18], tail_begin);
    TVM_FFI_ICHECK_EQ(offsets[18] % 128, 0);
    TVM_FFI_ICHECK_LE(offsets[18], symm_buffer.numel() - cfg::kWeightTileBytes);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(w1) % 16, 0);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(w2) % 16, 0);
    zero_weight_record = static_cast<const uint8_t*>(offset_ptr(symm_buffer, offsets[18]));
  }
  // CUDA copies only argument slots described by the selected entry point.
  // Ordinary specializations do not have the trailing zero-record pointer.
  void* args[] = {&output,
                  &stats,
                  &tokens,
                  &sym_buffer,
                  &sym_regions,
                  &remote_links,
                  &tm_l1,
                  &tm_l1_sf,
                  &tm_out,
                  &tm_l2,
                  &tm_l2_sf,
                  &w1,
                  &w2,
                  &gs1,
                  &gs2,
                  const_cast<eplb::InKernelCopy<cfg::kNumRanks>*>(&in_kernel_copy),
                  &zero_weight_record};
  auto* kernel = reinterpret_cast<void*>(cfg::kKernel);
  TVM_FFI_ICHECK_EQ(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, cfg::kSmemSize),
      cudaSuccess);
  TVM_FFI_ICHECK_EQ(cudaLaunchKernel(kernel, dim3(cfg::kNumSMs), dim3(cfg::kNumThreads), args,
                                     cfg::kSmemSize, get_stream(y.device())),
                    cudaSuccess);
}

}  // namespace

void megamoe_sm90_mxfp4_fused(
    tvm::ffi::TensorView y, tvm::ffi::TensorView symm_buffer,
    tvm::ffi::Array<int64_t> symm_buffer_ptrs, int64_t rank_idx, tvm::ffi::TensorView l1_weights,
    tvm::ffi::TensorView l2_weights, tvm::ffi::Array<int64_t> offsets, int64_t num_tokens,
    tvm::ffi::Optional<tvm::ffi::TensorView> cumulative_local_expert_recv_stats,
    tvm::ffi::Optional<tvm::ffi::TensorView> l1_global_scales,
    tvm::ffi::Optional<tvm::ffi::TensorView> l2_global_scales,
    tvm::ffi::Array<int64_t> input_block_ptrs, tvm::ffi::Array<int64_t> combine_block_ptrs,
    tvm::ffi::Array<int64_t> link_ranks, tvm::ffi::Array<int64_t> link_nodes_at_mirror,
    tvm::ffi::Array<int64_t> link_lsa_offsets, int64_t dev_comm_ptr, int64_t window_handle,
    int64_t window_base, int64_t gin_context) {
  TVM_FFI_ICHECK(!cfg::kInKernelWeightCopy)
      << "this module carries the in-kernel weight copy; call "
         "megamoe_sm90_mxfp4_fused_in_kernel_copy";
  launch(y, symm_buffer, symm_buffer_ptrs, rank_idx, l1_weights, l2_weights, offsets, num_tokens,
         cumulative_local_expert_recv_stats, l1_global_scales, l2_global_scales, input_block_ptrs,
         combine_block_ptrs, link_ranks, link_nodes_at_mirror, link_lsa_offsets, dev_comm_ptr,
         window_handle, window_base, gin_context, eplb::InKernelCopy<cfg::kNumRanks>{});
}

// Same launch with the in-kernel weight copy: the redundant expert slots listed
// in `eplb_workspace` are copied from the resident ranks' arenas
// (`arena_ptrs`) by the kernel itself. The weights and global scales are views
// of this rank's arena; `l1_planes` / `l2_planes` are (byte offset, bytes per
// slot) pairs of the arena planes each GEMM reads.
void megamoe_sm90_mxfp4_fused_in_kernel_copy(
    tvm::ffi::TensorView y, tvm::ffi::TensorView symm_buffer,
    tvm::ffi::Array<int64_t> symm_buffer_ptrs, int64_t rank_idx, tvm::ffi::TensorView l1_weights,
    tvm::ffi::TensorView l2_weights, tvm::ffi::Array<int64_t> offsets, int64_t num_tokens,
    tvm::ffi::Optional<tvm::ffi::TensorView> cumulative_local_expert_recv_stats,
    tvm::ffi::Optional<tvm::ffi::TensorView> l1_global_scales,
    tvm::ffi::Optional<tvm::ffi::TensorView> l2_global_scales,
    tvm::ffi::Array<int64_t> input_block_ptrs, tvm::ffi::Array<int64_t> combine_block_ptrs,
    tvm::ffi::Array<int64_t> link_ranks, tvm::ffi::Array<int64_t> link_nodes_at_mirror,
    tvm::ffi::Array<int64_t> link_lsa_offsets, int64_t dev_comm_ptr, int64_t window_handle,
    int64_t window_base, int64_t gin_context, tvm::ffi::TensorView eplb_workspace,
    tvm::ffi::TensorView arena, tvm::ffi::Array<int64_t> arena_ptrs, int64_t num_resident_experts,
    tvm::ffi::Array<int64_t> l1_planes, tvm::ffi::Array<int64_t> l2_planes,
    int64_t arena_window_handle, int64_t arena_window_base, int64_t arena_remote_done_offset) {
  TVM_FFI_ICHECK(cfg::kWeightTileBytes == 8704 || cfg::kWeightTileBytes == 16512)
      << "in-kernel expert copies require canonical MXFP4 or FP8-block weights";
  TVM_FFI_ICHECK(cfg::kInKernelWeightCopy)
      << "this module has no in-kernel weight copy; call megamoe_sm90_mxfp4_fused";
  constexpr int64_t kNumExpertsPerRank = cfg::kNumExperts / cfg::kNumRanks;
  // The kernel's experts per rank are the resident experts plus the redundant slots.
  const int64_t num_redundant_slots = kNumExpertsPerRank - num_resident_experts;
  TVM_FFI_ICHECK(num_resident_experts > 0 and num_redundant_slots > 0 and
                 num_redundant_slots <= eplb::Workspace::kMaxRedundantSlots)
      << "resident experts must leave 1 to " << eplb::Workspace::kMaxRedundantSlots
      << " redundant slots of the kernel's " << kNumExpertsPerRank << " experts per rank";
  const eplb::Workspace layout(cfg::kNumRanks, num_resident_experts * cfg::kNumRanks,
                               num_redundant_slots);
  auto* ws = detail::eplb_workspace_ptr(eplb_workspace, layout);
  eplb::InKernelCopy<cfg::kNumRanks> in_kernel_copy{};
  in_kernel_copy.arena = detail::eplb_sym_buffer<cfg::kNumRanks>(arena, arena_ptrs, rank_idx);
  const int64_t arena_bytes = arena.numel() * get_element_size(arena);
  detail::eplb_append_planes(in_kernel_copy.planes, l1_planes, arena_bytes, kNumExpertsPerRank);
  in_kernel_copy.num_l1_planes = in_kernel_copy.planes.num_planes;
  detail::eplb_append_planes(in_kernel_copy.planes, l2_planes, arena_bytes, kNumExpertsPerRank);
  TVM_FFI_ICHECK(in_kernel_copy.num_l1_planes > 0 and
                 in_kernel_copy.planes.num_planes > in_kernel_copy.num_l1_planes)
      << "each GEMM needs at least one weight plane";
  in_kernel_copy.copy_list = reinterpret_cast<const int2*>(ws + layout.copy_list_offset());
  in_kernel_copy.copy_count = reinterpret_cast<int32_t*>(ws + layout.copy_count_offset());
  in_kernel_copy.copy_done = ws + layout.copy_done_offset();
  in_kernel_copy.num_resident_experts = static_cast<uint32_t>(num_resident_experts);
  in_kernel_copy.num_redundant_slots = static_cast<uint32_t>(num_redundant_slots);
  if constexpr (cfg::kNumNodes > 1) {
    TVM_FFI_ICHECK(dev_comm_ptr != 0 and arena_window_handle != 0)
        << "cross-node in-kernel copy requires NCCL GIN device communicator and arena window";
    TVM_FFI_ICHECK(arena_remote_done_offset >= 0 and
                   arena_remote_done_offset + num_redundant_slots * 16 <= arena_bytes)
        << "arena_remote_done_offset out of bounds";
    in_kernel_copy.dev_comm = reinterpret_cast<const void*>(dev_comm_ptr);
    in_kernel_copy.arena_window = reinterpret_cast<void*>(arena_window_handle);
    in_kernel_copy.arena_window_base = arena_window_base;
    in_kernel_copy.gin_context = static_cast<uint32_t>(gin_context);
    in_kernel_copy.num_local_ranks = cfg::kNumRanks / cfg::kNumNodes;
    in_kernel_copy.arena_remote_done_offset = static_cast<uint64_t>(arena_remote_done_offset);
    in_kernel_copy.remote_send_list =
        reinterpret_cast<const int4*>(ws + layout.remote_send_list_offset());
    in_kernel_copy.remote_send_count =
        reinterpret_cast<int32_t*>(ws + layout.remote_send_count_offset());
    in_kernel_copy.remote_copy_expected =
        reinterpret_cast<const uint64_t*>(ws + layout.remote_copy_expected_offset());
  }
  launch(y, symm_buffer, symm_buffer_ptrs, rank_idx, l1_weights, l2_weights, offsets, num_tokens,
         cumulative_local_expert_recv_stats, l1_global_scales, l2_global_scales, input_block_ptrs,
         combine_block_ptrs, link_ranks, link_nodes_at_mirror, link_lsa_offsets, dev_comm_ptr,
         window_handle, window_base, gin_context, in_kernel_copy);
}

}  // namespace flashinfer::megamoe

TVM_FFI_DLL_EXPORT_TYPED_FUNC(megamoe_sm90_mxfp4_fused,
                              flashinfer::megamoe::megamoe_sm90_mxfp4_fused);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(megamoe_sm90_mxfp4_fused_in_kernel_copy,
                              flashinfer::megamoe::megamoe_sm90_mxfp4_fused_in_kernel_copy);
