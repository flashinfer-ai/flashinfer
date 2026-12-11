// SM90 MXFP4 MegaMoE fused kernel body.
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) or \
    defined(__CLION_IDE__)
using Barrier = cutlass::arch::ClusterTransactionBarrier;
constexpr bool kDirectFP8Weights = (kWeightTileBytes == 16384 || kWeightTileBytes == 16512);
constexpr bool kBlockScaledFP8Weights = (kWeightTileBytes == 16512);
FI_MEGAMOE_STATIC_ASSERT(kWeightTileBytes == 8704 || kWeightTileBytes == 8448 ||
                             kWeightTileBytes == 16384 || kWeightTileBytes == 16512,
                         "Unsupported weight record size");
FI_MEGAMOE_STATIC_ASSERT(kWeightTileBytes != 8448 || kUseRSOperand,
                         "Compact weights require register-source MMA");
FI_MEGAMOE_STATIC_ASSERT(!kDirectFP8Weights || !kUseRSOperand,
                         "FP8 weights require shared-source MMA");
FI_MEGAMOE_STATIC_ASSERT(
    kWeightTileBytes == 8704 || kWeightTileBytes == 16512 ||
        (kNumSMs == 78 && (kNumRanks == 8 || kNumRanks == 16) && kHidden % 256 == 0 &&
         kIntermediateHidden % 128 == 0 && kHidden >= 2 * kIntermediateHidden &&
         kIntermediateHidden <= 8192 && (kHidden <= 4096 || kHidden % 512 == 0) &&
         (kWeightTileBytes != 8448 || kNumMaxTokensPerRank > 2 || kHidden % 2048 == 0) &&
         BLOCK_N == 256 && kSwapABRequested && !kInKernelWeightCopy),
    "Prepared weight formats require legal H20 swap-AB geometry");

// =====================================================================
// Template checks
// =====================================================================
FI_MEGAMOE_STATIC_ASSERT(BLOCK_M == 8 || BLOCK_M == 16 || BLOCK_M == 24 || BLOCK_M == 32 ||
                             BLOCK_M == 64 || BLOCK_M == 128,
                         "H200 fused kernel requires BM8/BM16/BM24/BM32/BM64/BM128");
// The shared-memory layout below bounds pipeline depth; every pipeline needs
// at least two stages.
FI_MEGAMOE_STATIC_ASSERT(kNumStages >= 2, "Pipelining needs at least two stages");
FI_MEGAMOE_STATIC_ASSERT(BLOCK_M != 128 || kNumStages == 6,
                         "BM128 split-M is only validated at stage depth 6");
FI_MEGAMOE_STATIC_ASSERT((BLOCK_M == 128) == (BLOCK_N == 128),
                         "BM128 is paired with the BN128 split-M topology");
// FP8MMASelector takes N=32, and the N_SWAP ladder below has a BM32 arm.
FI_MEGAMOE_STATIC_ASSERT(!kSwapABRequested || BLOCK_M <= 32,
                         "swap-AB packs tokens into the WGMMA N dimension");
// The early inter-node return relies on the interleaved scheduler's block
// order (blocks with rows from other nodes first) and its task flag.
FI_MEGAMOE_STATIC_ASSERT(kNumRemoteNodes == 0 || kUseInterleavedScheduler,
                         "Inter-node layers need the interleaved scheduler");
// Local segments contain whole M blocks; only each expert's remote segment
// can be partial. The pool padding allowance holds the final partial block.
FI_MEGAMOE_STATIC_ASSERT(kNumRemoteNodes == 0 || BLOCK_M - 1 <= layout::kMaxCandidateBlockM - 1,
                         "The pool padding allowance must hold the final partial block");

// =====================================================================
// Thread / warp identification
// =====================================================================
const uint32_t sm_idx = blockIdx.x;
const uint32_t thread_idx = threadIdx.x;
const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
const uint32_t lane_idx = ptx::get_lane_idx();

if (warp_idx == 0 and cute::elect_one_sync()) {
  cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
  cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
  cute::prefetch_tma_descriptor(&tensor_map_l1_output);
  cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
  cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
}

// =====================================================================
// Workspaces and symmetric buffer slicing. The framework reserves
// per-64 SF capacity; this per-128 path uses its first half
// as a dense per-128 layout so no framework allocation change is needed.
// =====================================================================
#define FI_MEGAMOE_BUFFERS_WITH_REMOTE_NODES 1
#include <flashinfer/megamoe/detail/buffers.inl>
#undef FI_MEGAMOE_BUFFERS_WITH_REMOTE_NODES
const auto map_combine = [&](const auto& ptr, const uint32_t& dst_rank_idx) {
  return sym_regions.map_combine(ptr, dst_rank_idx);
};
#include <flashinfer/megamoe/detail/remote_common.inl>

// =====================================================================
// GEMM data types and shape constants
// =====================================================================
using a_dtype_t = cutlass::float_e4m3_t;
using b_dtype_t = cutlass::float_e4m3_t;
using task_info_t = sched::TaskInfo;
using interleaved_scheduler_t =
    sched::InterleavedMegaMoEScheduler<BLOCK_M, BLOCK_N, BLOCK_K, L1_SHAPE_N, L1_SHAPE_K,
                                       L2_SHAPE_N, L2_SHAPE_K, kNumExpertsPerRank, kNumSMs,
                                       kNumRanks, kNumLocalRanks>;
constexpr uint32_t kNumRoutedL1BlockNs = L1_SHAPE_N / BLOCK_N;
constexpr uint32_t kNumRoutedL2BlockNs = L2_SHAPE_N / BLOCK_N;
#if defined(FI_MEGAMOE_HPC_RMS_CLIP)
FI_MEGAMOE_STATIC_ASSERT(kBlockScaledFP8Weights&& BLOCK_N == 256 && kIntermediateHidden <= 1024 &&
                             kNumRoutedL1BlockNs < 63,
                         "HPC RMSClip needs block FP8 and a complete intermediate row");
constexpr uint64_t kL1TilesWrittenMask = (1ull << kNumRoutedL1BlockNs) - 1ull;
constexpr uint64_t kRmsClipReadyBit = 1ull << 63;
auto* hpc_clip_intermediate = reinterpret_cast<nv_bfloat16*>(
    math::align<uint64_t>(reinterpret_cast<uint64_t>(buffers.remote.get_end_ptr()), 128));
#endif
constexpr bool kSplitMDecodedWeightReuse =
    BLOCK_M == 128 && BLOCK_N == 128 && kNumEpilogueWarpgroups == 2;
constexpr uint32_t WG_BLOCK_M = kSplitMDecodedWeightReuse ? BLOCK_M / 2 : BLOCK_M;
constexpr uint32_t WG_BLOCK_N = kSplitMDecodedWeightReuse ? BLOCK_N : BLOCK_N / 2;
constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;        // post-SwiGLU tile N
constexpr uint32_t WG_L1_OUT_BLOCK_N = WG_BLOCK_N / 2;  // post-SwiGLU per-WG N
constexpr uint32_t kSwapABTokenChunks = BLOCK_M / 8;
constexpr uint32_t kSwapABWeightHalves = WG_BLOCK_N / 64;
constexpr uint32_t kSwapABHalfAccumPerThread = 64 * 64 / 128;
FI_MEGAMOE_STATIC_ASSERT(!kSwapABRequested || WG_L1_OUT_BLOCK_N == 64,
                         "swapAB requires BN256 split-N tiles");
// Both dispatch warps participate in CTA-wide barriers. Selected plans may
// use one warp for routing and token pulls, leaving the other warp's send
// buffer available for an additional GEMM stage.
constexpr uint32_t kNumActiveDispatchWarps = kSingleActiveDispatchWarp ? 1u : kNumDispatchWarps;
constexpr uint32_t kNumActiveDispatchThreads = kNumActiveDispatchWarps * 32;
constexpr bool kQuadDequantIlp = BLOCK_M == 8 && kNumStages == 4;
using L1WGMMA = typename mma::sm90::FP8MMASelector<WG_BLOCK_N>::type;
static_assert(L1WGMMA::M == 64 and L1WGMMA::N == WG_BLOCK_N and L1WGMMA::K == 32,
              "Unexpected WGMMA shape");
// A and B are CTA-local in the fixed cluster-size-one plan.
constexpr uint32_t LOAD_BLOCK_M = BLOCK_M;
constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
constexpr uint32_t kSwizzleAMode = BLOCK_K * sizeof(a_dtype_t);  // 128
constexpr uint32_t kL2ActsSFGranK = kSplitMDecodedWeightReuse ? 64u : 128u;
FI_MEGAMOE_STATIC_ASSERT(kSplitMDecodedWeightReuse || WG_L1_OUT_BLOCK_N <= kL2ActsSFGranK,
                         "split-N warpgroups must share one L2 activation scale");

// =====================================================================
// Shared memory layout
// =====================================================================
constexpr uint32_t kSharedMemoryAlignment = 1024;
extern __shared__ __align__(kSharedMemoryAlignment)
uint8_t smem_buffer[];

constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
    math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
constexpr uint32_t SMEM_SEND_BUFFER_SIZE = math::constexpr_align(
    fp8_token_layout.get_num_bytes() * kNumActiveDispatchWarps, kSharedMemoryAlignment);
// Scaled-magnitude tables for all 256 E8M0 codes; see kScaledLutSize.
constexpr uint32_t SMEM_MXFP4_LUT_SIZE =
    kWeightTileBytes == 8704
        ? math::constexpr_align<uint32_t>(mxfp4::kScaledLutSize * sizeof(mxfp4::ScaledLut),
                                          kSharedMemoryAlignment)
        : 0u;
constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
// Canonical packed weights may require shared decode slots; prepared weights do not.
FI_MEGAMOE_STATIC_ASSERT(!kUseRSOperand || kSwapABRequested,
                         "The register-source A path is swapAB-only");
// Double-buffered decoded B for canonical non-swap-AB BM64: overlaps K+1 MXFP4
// dequant on CUDA cores with WGMMA(K) on Tensor Cores at zero extra registers.
constexpr bool kDoubleDecodedB = (kWeightTileBytes == 8704) && !kSwapABRequested &&
                                 !kSplitMDecodedWeightReuse && !kSplitDecodeWarps &&
                                 !kInKernelWeightCopy;
constexpr uint32_t kNumDecodedBStages =
    kWeightTileBytes == 8704 ? ((kSplitMDecodedWeightReuse || kSplitDecodeWarps || kDoubleDecodedB)
                                    ? 2u
                                    : (kUseRSOperand ? 0u : 1u))
                             : 0u;
// Only the split hands decoded tiles between warps, so only it needs the
// ring's barriers; every other plan decodes and consumes in one warp.
constexpr uint32_t kNumBRingStages = kSplitDecodeWarps ? 2u : 0u;
// Tile geometry (chunk-major, unpadded) lives with the decoders that read
// it; the loader only needs the tile size and a fixed row count, so the
// layout does not depend on the selected BLOCK_N.
// Local copies: `tma_load_1d` takes its byte count by reference, which
// odr-uses the operand, and a namespace-scope constant is host-side.
constexpr uint32_t kBTileRows = mxfp4::kBTileRows;
constexpr uint32_t kBTileBytes = kWeightTileBytes;
// Block-scaled FP8 (16512 B in HBM) loads only the 16384 B swizzled weight
// payload into SMEM so every stage/tile stays 1024 B aligned for SM90 SWIZZLE_128B;
// the 8 B FP32 block scales at +16384 are read directly via cached global loads.
constexpr uint32_t kSmemBTileBytes = kBlockScaledFP8Weights ? 16384u : kBTileBytes;
constexpr uint32_t SMEM_PACKED_B_SIZE_PER_STAGE =
    (LOAD_BLOCK_N / kBTileRows) * kSmemBTileBytes * sizeof(b_dtype_t);
FI_MEGAMOE_STATIC_ASSERT(LOAD_BLOCK_N % kBTileRows == 0,
                         "BLOCK_N must be a whole number of weight tiles");
FI_MEGAMOE_STATIC_ASSERT(L1_SHAPE_N % kBTileRows == 0 && L2_SHAPE_N % kBTileRows == 0,
                         "Weight N must be a whole number of weight tiles");
#if defined(FI_MEGAMOE_HPC_LOGICAL_HIDDEN)
constexpr uint32_t kLogicalWeightHidden = FI_MEGAMOE_HPC_LOGICAL_HIDDEN;
FI_MEGAMOE_STATIC_ASSERT(kBlockScaledFP8Weights && !kInKernelWeightCopy && kNumNodes == 2 &&
                             kNumRanks == 16 && BLOCK_M == 64 && BLOCK_N == 256 &&
                             !kSwapABRequested,
                         "logical-H weights require block-FP8 EP16 BM64");
FI_MEGAMOE_STATIC_ASSERT(kLogicalWeightHidden > 0 && kLogicalWeightHidden < kHidden &&
                             kLogicalWeightHidden % BLOCK_N == 0,
                         "logical-H weights require whole output blocks");
// TMA and the independent scale load must resolve the same physical record.
const auto fp8_weight_record = [&]<bool IsL2>(uint32_t expert, uint32_t n_tile,
                                              uint32_t k_tile) -> const uint8_t* {
  constexpr uint32_t kStoredN = (IsL2 ? kLogicalWeightHidden : L1_SHAPE_N) / kBTileRows;
  constexpr uint32_t kStoredK = (IsL2 ? L2_SHAPE_K : kLogicalWeightHidden) / BLOCK_K;
  if (IsL2 ? n_tile >= kStoredN : k_tile >= kStoredK) return zero_weight_record;
  const uint64_t tile = (static_cast<uint64_t>(expert) * kStoredN + n_tile) * kStoredK + k_tile;
  return (IsL2 ? l2_weights : l1_weights) + tile * kBTileBytes;
};
#endif
// L1 and L2 each consume one per-128 activation scale per row and K tile.
constexpr uint32_t kL2SFAHalfStride =
    math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
constexpr uint32_t kNumL2SFAGroups = kSplitMDecodedWeightReuse ? 2u : 1u;
constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = kNumL2SFAGroups * kL2SFAHalfStride * sizeof(float);
// CD output: max of L1 FP8 (BLOCK_M * (BLOCK_N/2) * 1 byte * num_wg) and
// L2 BF16 (BLOCK_M * BLOCK_N * 2 bytes * num_wg).
constexpr uint32_t SMEM_CD_L1_SIZE =
    kNumEpilogueWarpgroups * WG_BLOCK_M * WG_L1_OUT_BLOCK_N * sizeof(cutlass::float_e4m3_t);
constexpr uint32_t SMEM_CD_L2_SIZE =
    kSwapABRequested ? BLOCK_M * BLOCK_N * sizeof(nv_bfloat16) : 0u;
constexpr uint32_t SMEM_CD_OUTPUT_BASE_SIZE =
    SMEM_CD_L1_SIZE > SMEM_CD_L2_SIZE ? SMEM_CD_L1_SIZE : SMEM_CD_L2_SIZE;
constexpr uint32_t SMEM_CD_L1_SHARED_SF_SLOTS = kNumEpilogueWarpgroups * BLOCK_M;
constexpr uint32_t SMEM_CD_L1_SWAP_AMAX_SLOTS = kSwapABRequested ? BLOCK_M * kNumEpilogueWarps : 0u;
constexpr uint32_t SMEM_CD_L1_EXTRA_FLOAT_SLOTS =
    SMEM_CD_L1_SHARED_SF_SLOTS > SMEM_CD_L1_SWAP_AMAX_SLOTS ? SMEM_CD_L1_SHARED_SF_SLOTS
                                                            : SMEM_CD_L1_SWAP_AMAX_SLOTS;
constexpr uint32_t SMEM_CD_L1_SHARED_SF_SIZE = SMEM_CD_L1_EXTRA_FLOAT_SLOTS * sizeof(float);
constexpr uint32_t SMEM_CD_OUTPUT_UNALIGNED_SIZE =
    SMEM_CD_OUTPUT_BASE_SIZE + SMEM_CD_L1_SHARED_SF_SIZE;
constexpr uint32_t SMEM_CD_SIZE =
    math::constexpr_align(SMEM_CD_OUTPUT_UNALIGNED_SIZE, kSharedMemoryAlignment);

constexpr uint32_t SMEM_GEMM_END_SIZE =
    SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE + SMEM_MXFP4_LUT_SIZE + SMEM_CD_SIZE +
    kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_PACKED_B_SIZE_PER_STAGE) +
    kNumDecodedBStages * SMEM_B_SIZE_PER_STAGE + kNumStages * SMEM_SFA_SIZE_PER_STAGE;
// The combine phase reuses this whole region as its own ring, so it sets a
// floor on it that has nothing to do with the GEMM. Deriving the chunk
// count from kHidden alone keeps that floor non-circular; the static
// assertion further down re-derives it from the final region size and
// would fire if the two ever disagreed.
constexpr uint32_t kCombineNumChunks = kHidden <= 4096 ? 1u : 2u;
constexpr uint32_t SMEM_COMBINE_MIN_SIZE =
    3u * kNumEpilogueWarps * kHidden * sizeof(nv_bfloat16) / kCombineNumChunks;
constexpr uint32_t SMEM_BEFORE_BARRIER_SIZE =
    SMEM_GEMM_END_SIZE > SMEM_COMBINE_MIN_SIZE ? SMEM_GEMM_END_SIZE : SMEM_COMBINE_MIN_SIZE;

// SMEM pointers
auto smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
const auto smem_send_buffers =
    layout::Buffer(fp8_token_layout, kNumActiveDispatchWarps, 1,
                   math::advance_ptr(smem_buffer, SMEM_EXPERT_COUNT_SIZE));
auto smem_mxfp4_lut = reinterpret_cast<mxfp4::ScaledLut*>(
    math::advance_ptr<uint8_t>(smem_buffer, SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE));
auto smem_gemm_base = math::advance_ptr(
    smem_buffer, SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE + SMEM_MXFP4_LUT_SIZE);

auto smem_cd_base = smem_gemm_base;
// CD output is shared by L1 (FP8) and L2 (BF16); reinterpret-cast as needed.
auto smem_cd_l1 = reinterpret_cast<cutlass::float_e4m3_t*>(smem_cd_base);
auto smem_cd_l1_shared_sf = math::advance_ptr<float>(smem_cd_base, SMEM_CD_OUTPUT_BASE_SIZE);
auto smem_cd_l2 = reinterpret_cast<nv_bfloat16*>(smem_cd_base);

auto smem_a = utils::PatternVisitor([=](const uint32_t& i) {
  return math::advance_ptr<a_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + i * SMEM_A_SIZE_PER_STAGE);
});
auto smem_packed_b = utils::PatternVisitor([=](const uint32_t& i) {
  return math::advance_ptr<b_dtype_t>(smem_gemm_base,
                                      SMEM_CD_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE +
                                          kNumDecodedBStages * SMEM_B_SIZE_PER_STAGE +
                                          i * SMEM_PACKED_B_SIZE_PER_STAGE);
});
// TMA writes directly into the ring consumed by WGMMA.
auto smem_b = utils::PatternVisitor([=](const uint32_t& i) {
  if constexpr (kDirectFP8Weights) return smem_packed_b[i];
  const uint32_t decoded_stage = kSplitMDecodedWeightReuse
                                     ? (i & 1u)
                                     : (kNumDecodedBStages <= 1u ? 0u : (i % kNumDecodedBStages));
  return math::advance_ptr<b_dtype_t>(
      smem_gemm_base,
      SMEM_CD_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + decoded_stage * SMEM_B_SIZE_PER_STAGE);
});
auto sf_start_ptr = math::advance_ptr<uint8_t>(
    smem_gemm_base, SMEM_CD_SIZE +
                        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_PACKED_B_SIZE_PER_STAGE) +
                        kNumDecodedBStages * SMEM_B_SIZE_PER_STAGE);
auto smem_sfa = utils::PatternVisitor([=](const uint32_t& i) {
  return reinterpret_cast<float*>(sf_start_ptr + i * SMEM_SFA_SIZE_PER_STAGE);
});
// Barriers live after SF.
auto barrier_start_ptr = reinterpret_cast<Barrier*>(smem_buffer + SMEM_BEFORE_BARRIER_SIZE);
auto dispatch_barriers =
    utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + i; });
auto full_barriers = utils::PatternVisitor(
    [=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + i; });
auto empty_barriers = utils::PatternVisitor(
    [=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + kNumStages + i; });
auto combine_barriers = utils::PatternVisitor(
    [=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + kNumStages * 2 + i; });
// The decoded-B ring is a two-stage pipeline in its own right, so it gets
// the same barrier pair the stage pipeline uses.
constexpr uint32_t kNumRingBarriers = kNumDispatchWarps + kNumStages * 2 + kNumEpilogueWarps * 2;
auto decoded_full_barriers = utils::PatternVisitor(
    [=](const uint32_t& i) { return barrier_start_ptr + kNumRingBarriers + i; });
auto decoded_empty_barriers = utils::PatternVisitor(
    [=](const uint32_t& i) { return barrier_start_ptr + kNumRingBarriers + kNumBRingStages + i; });
constexpr uint32_t kNumBaseBarriers = kNumRingBarriers + kNumBRingStages * 2;
auto task_info_full_barriers = barrier_start_ptr + kNumBaseBarriers;
auto task_info_empty_barriers =
    task_info_full_barriers + interleaved_scheduler_t::kNumScheduleStages;
auto task_infos = reinterpret_cast<task_info_t*>(task_info_empty_barriers +
                                                 interleaved_scheduler_t::kNumScheduleStages);
constexpr uint32_t kInterleavedSchedulerSMEMBytes =
    2 * interleaved_scheduler_t::kNumScheduleStages * sizeof(Barrier) +
    interleaved_scheduler_t::kNumScheduleStages * sizeof(task_info_t);
FI_MEGAMOE_STATIC_ASSERT(kInterleavedSchedulerSMEMBytes ==
                             layout::kSM90InterleavedSchedulerSMEMBytes,
                         "Host and device scheduler shared-memory layouts disagree");
constexpr uint32_t kInterleavedSMEMEnd =
    SMEM_BEFORE_BARRIER_SIZE + kNumBaseBarriers * sizeof(Barrier) + kInterleavedSchedulerSMEMBytes;
FI_MEGAMOE_STATIC_ASSERT(!kUseInterleavedScheduler || kInterleavedSMEMEnd <= 232448,
                         "Interleaved scheduler exceeds the SM90 shared-memory capacity");

// =====================================================================
// Initialization
// =====================================================================
if constexpr (kWeightTileBytes == 8704)
  mxfp4::init_scaled_lut(smem_mxfp4_lut, thread_idx, kNumThreads);

if (warp_idx == 0) {
// Clean expert-count shared memory
#pragma unroll
  for (uint32_t i = lane_idx; i < kNumExperts; i += 32) ptx::st_shared(smem_expert_count + i, 0u);
} else if (warp_idx == 1) {
// Init dispatch m-barriers
#pragma unroll
  for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32) dispatch_barriers[i]->init(1);
  cutlass::arch::fence_barrier_init();
} else if (warp_idx == 2) {
  // Init GEMM full/empty barriers and combine barriers
  if (cute::elect_one_sync()) {
#pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i) {
      // Producer arrivals: A(+SFA) + B(TMA+SFB). SFB is copied with
      // cp.async.bulk and counted as B-loader transaction bytes, so
      // it does not need a separate producer arrival.
      full_barriers[i]->init(2);
      // A stage holds both the packed weights and the activations.
      // With split decode the two are read by different warps and
      // both must release it, or the A loader refills the stage
      // under a running WGMMA.
      empty_barriers[i]->init(kNumEpilogueWarps + (kSplitDecodeWarps ? kNumDecodeWarps : 0u));
    }
#pragma unroll
    for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++i) combine_barriers[i]->init(1);
#pragma unroll
    for (uint32_t i = 0; i < kNumBRingStages; ++i) {
      // One arrival per warp on each side: the tile is not readable
      // until every decode warp has written its rows.
      decoded_full_barriers[i]->init(kNumDecodeWarps);
      decoded_empty_barriers[i]->init(kNumEpilogueWarps);
    }
    if constexpr (kUseInterleavedScheduler) {
#pragma unroll
      for (uint32_t i = 0; i < interleaved_scheduler_t::kNumScheduleStages; ++i) {
        task_info_full_barriers[i].init(1);
        task_info_empty_barriers[i].init(kNumEpilogueWarps +
                                         (kSplitDecodeWarps ? kNumDecodeWarps : 0u));
      }
    }
  }
  cutlass::arch::fence_barrier_init();
}
__syncthreads();

// =====================================================================
// Scheduler (cluster=1)
// =====================================================================
auto scheduler = sched::MegaMoEScheduler<BLOCK_M, BLOCK_N, BLOCK_K, L1_SHAPE_N, L1_SHAPE_K,
                                         L2_SHAPE_N, L2_SHAPE_K, kNumExpertsPerRank,
                                         kNumExpertsPerWave, kNumSMs, kNumRanks, 1>(workspace);
auto interleaved_scheduler = interleaved_scheduler_t(workspace, task_info_full_barriers,
                                                     task_info_empty_barriers, task_infos);

// Pipeline state shared by TMA loaders and math warpgroups
uint32_t stage_idx = 0, phase = 0;
// The ring advances with the stage pipeline and, like it, runs continuously
// across blocks: its barriers carry state, so resetting the slot per block
// would leave the producer a slot ahead of its consumer.
uint32_t b_ring_idx = 0, b_ring_phase = 0;
auto advance_pipeline = [&](uint32_t& k_block_idx) {
  ++k_block_idx;
  stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
  phase ^= stage_idx == 0;
  if constexpr (kSplitDecodeWarps) {
    b_ring_idx = b_ring_idx == kNumBRingStages - 1 ? 0 : b_ring_idx + 1;
    b_ring_phase ^= b_ring_idx == 0;
  }
};
// Intra-SM barrier indices
constexpr uint32_t kDispatchBarrierIdx = 0;
constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
constexpr uint32_t kEpilogueFullBarrierIdx = 2;
constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;
constexpr uint32_t kSplitMDecodeBarrierIdx = 8;

// Cross-rank NVLink barrier tags
constexpr uint32_t kBeforeDispatchPullBarrierTag = 1;
constexpr uint32_t kBeforeCombineReduceBarrierTag = 2;
constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 3;

// Register reconfiguration counts (chosen to fit in 64512 reg budget).
// Prepared weights do not need a separate decode warpgroup.
constexpr bool kPreparedWeightRegisterLadder =
    kWeightTileBytes != 8704 && kSwapABRequested && !kInKernelWeightCopy && !kSplitDecodeWarps &&
    (BLOCK_M == 8 || BLOCK_M == 16 || BLOCK_M == 24 || BLOCK_M == 32);
constexpr uint32_t kNumDispatchRegisters =
    kPreparedWeightRegisterLadder ? (BLOCK_M == 32 ? 128u : 160u) : 80u;
constexpr uint32_t kNumNonEpilogueRegisters = kUseInterleavedScheduler ? 64 : 40;
constexpr uint32_t kNumDecodeRegisters = 48;
// The decode warps take their share out of the epilogue's budget, so the
// split runs the math warps leaner.
constexpr uint32_t kNumEpilogueRegisters =
    kSplitDecodeWarps ? 152u
                      : (kPreparedWeightRegisterLadder ? (BLOCK_M == 32 ? 176u : 160u) : 208u);
// The register file is handed out per warp in 256-register granules, so
// what setmaxnreg can redistribute is not 64K but what the launch could
// actually reserve at this width -- 64512 at 384 threads, 61440 at 640.
constexpr uint32_t kNumWarps = kNumThreads / 32;
constexpr uint32_t kRegisterBudget = 65536 / kNumWarps / 256 * 256 * kNumWarps;
// setmaxnreg acts per warpgroup, so the budget has to be counted that way:
// dispatch and the two loaders share one warpgroup, which is held at the
// larger of their two requests. Counting per role instead understates the
// total, and an over-subscribed warpgroup_reg_alloc does not fail -- it
// blocks, so the kernel hangs rather than refusing to launch.
constexpr uint32_t kNumLoaderWarpgroupRegisters = kNumDispatchRegisters > kNumNonEpilogueRegisters
                                                      ? kNumDispatchRegisters
                                                      : kNumNonEpilogueRegisters;
FI_MEGAMOE_STATIC_ASSERT(kNumLoaderWarpgroupRegisters * 128 +
                                 kNumDecodeRegisters * kNumDecodeThreads +
                                 kNumEpilogueRegisters * kNumEpilogueThreads <=
                             kRegisterBudget,
                         "Too many registers");

constexpr uint32_t kDispatchGridSyncIndex = 0;
constexpr uint32_t kEpilogueGridSyncIndex = 1;

// Counter-based push dispatch (single-node NVLink, no in-kernel weight copy).
constexpr bool kPushDispatch = kPushDispatchRequested && kUseInterleavedScheduler &&
                               (kNumRemoteNodes == 0) && !kInKernelWeightCopy;
constexpr bool kNoCleanBarrier = kNoCleanBarrierRequested && kPushDispatch;
constexpr uint32_t kNumPoolParitySlots = kNoCleanBarrier ? 2u : 1u;
constexpr uint32_t kNumPoolBlocksTotal = kNumMaxPoolTokens / BLOCK_M;
constexpr uint32_t kPushBlocksPerExpert =
    kPushDispatch ? kNumPoolBlocksTotal / (kNumExpertsPerRank * kNumPoolParitySlots) : 0u;
FI_MEGAMOE_STATIC_ASSERT(!kPushDispatch || kPushBlocksPerExpert > 0,
                         "Push dispatch: empty pool stride");
FI_MEGAMOE_STATIC_ASSERT(!kPushDispatch || kNumPoolParitySlots * kNumExpertsPerRank *
                                                   kPushBlocksPerExpert * BLOCK_M <=
                                               kNumMaxPoolTokens,
                         "Push dispatch: strided pool must fit the token pool");
const auto read_push_epoch = [&]() {
  return kPushDispatch ? ptx::ld_volatile(workspace.get_push_epoch_ptr()) : 0u;
};
const auto epoch_pool_parity = [&](const uint32_t& epoch) {
  return kNoCleanBarrier ? (epoch & 1u) : 0u;
};
const auto epoch_done_target = [&](const uint32_t& epoch) {
  return static_cast<int>(kNumRanks * (epoch + 1u));
};
const auto strided_pool_block_p = [&](const uint32_t& parity, const uint32_t& local_expert_idx,
                                      const uint32_t& m_block_idx) {
  return (parity * kNumExpertsPerRank + local_expert_idx) * kPushBlocksPerExpert + m_block_idx;
};
const auto recv_count_sum_ptr_p = [&](const uint32_t& parity, const uint32_t& local_expert_idx) {
  return kNoCleanBarrier ? workspace.get_expert_recv_count_sum_ptr(local_expert_idx, parity)
                         : workspace.get_expert_recv_count_sum_ptr(local_expert_idx);
};

const auto for_each_static_selected_block = [&](auto&& func) {
  scheduler.template fetch_expert_recv_count<(kNumRemoteNodes > 0)>();
  scheduler.set_expert_idx(0);
  while (true) {
    CUTE_TIE_DECL(scheduler.get_next_block(), block_phase, local_expert_idx, m_block_idx,
                  n_block_idx);
    if (block_phase == sched::BlockPhase::None) break;
    if (block_phase == sched::BlockPhase::Linear1) {
      func(std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear1>{},
           local_expert_idx, L1_SHAPE_K / BLOCK_K, m_block_idx, n_block_idx,
           scheduler.get_current_pool_block_offset() + m_block_idx,
           scheduler.template get_valid_m<false>(), false);
    } else {
      func(std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear2>{},
           local_expert_idx, L2_SHAPE_K / BLOCK_K, m_block_idx, n_block_idx,
           scheduler.get_current_pool_block_offset() + m_block_idx,
           scheduler.template get_valid_m<false>(), false);
    }
  }
};

uint32_t task_pool_parity = 0u;
bool task_pool_parity_read = !kNoCleanBarrier;
const auto invoke_interleaved_task = [&](const task_info_t& task_info, auto&& func) {
  if constexpr (kNoCleanBarrier) {
    if (!task_pool_parity_read) {
      task_pool_parity = epoch_pool_parity(read_push_epoch());
      task_pool_parity_read = true;
    }
  }
  const uint32_t pool_block_idx =
      kPushDispatch ? strided_pool_block_p(task_pool_parity, task_info.local_expert_idx,
                                           task_info.m_block_idx)
                    : task_info.pool_block_idx;
  if (task_info.block_phase == sched::BlockPhase::Linear1) {
    func(std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear1>{},
         task_info.local_expert_idx, L1_SHAPE_K / BLOCK_K, task_info.m_block_idx,
         task_info.n_block_idx, pool_block_idx, task_info.valid_m,
         task_info.remote_dependent != 0u);
  } else {
    func(std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear2>{},
         task_info.local_expert_idx, L2_SHAPE_K / BLOCK_K, task_info.m_block_idx,
         task_info.n_block_idx, pool_block_idx, task_info.valid_m,
         task_info.remote_dependent != 0u);
  }
};

const auto for_each_published_block = [&](auto&& func) {
  task_info_t task_info;
  while (interleaved_scheduler.get_published_task(task_info))
    invoke_interleaved_task(task_info, func);
};

const auto produce_interleaved_blocks = [&](auto&& func) {
  if constexpr (kPushDispatch) {
    const uint32_t epoch = read_push_epoch();
    task_pool_parity = epoch_pool_parity(epoch);
    task_pool_parity_read = true;
    interleaved_scheduler.fetch_expert_recv_count(workspace.get_push_done_count_ptr(),
                                                  epoch_done_target(epoch), task_pool_parity);
  } else {
    // Acquire local publications without waiting for the remote input. The
    // bootstrap FC1 queue closes when dispatch acquires the remote layout.
    interleaved_scheduler.template fetch_expert_recv_count<(kNumRemoteNodes > 0)>();
  }
  while (true) {
    interleaved_scheduler.wait_task_slot_empty();
    const auto task_info = interleaved_scheduler.claim_next_task();
    interleaved_scheduler.publish_task(task_info);
    if (!task_info.is_valid()) break;
    invoke_interleaved_task(task_info, func);
  }
};

uint32_t dispatch_epoch = 0u, dispatch_parity = 0u;
const auto cleanup_workspace = [&]() {
  FI_MEGAMOE_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
  if (sm_idx == 0) {
    if constexpr (!kPushDispatch) {
#pragma unroll
      for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
        *workspace.get_expert_send_count_ptr(i) = 0;
    }
    if constexpr (kNumRemoteNodes > 0) {
      if (thread_idx < kNumRemoteNodes) *remote.packed_token_count(thread_idx) = 0;
      if (thread_idx == 0) {
        *workspace.get_remote_l2_done_ptr() = 0;
        *workspace.get_remote_rows_ready_ptr() = 0;
      }
    }
    if constexpr (kUseInterleavedScheduler) {
      if (thread_idx == 0) {
        *workspace.get_l1_task_count_ptr() = 0;
        *workspace.get_l2_task_count_ptr() = 0;
        *workspace.get_bootstrap_l1_count_ptr() = 0;
      }
    }
    if constexpr (kPushDispatch) {
      if (thread_idx == 0) *workspace.get_push_epoch_ptr() = dispatch_epoch + 1u;
    }
  } else {
    for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
      // Pool blocks of the expert: one range on one node, the local and the
      // remote segment with remote nodes (both waves were fetched by every
      // dispatch warp).
      uint32_t num_recv_tokens, segment_offsets[2] = {0u, 0u}, segment_blocks[2] = {0u, 0u};
      if constexpr (kNumRemoteNodes > 0) {
        const uint32_t num_local = interleaved_scheduler.get_num_tokens(i);
        const uint32_t num_pulled = interleaved_scheduler.get_num_local_pulled(i);
        const uint32_t num_remote = interleaved_scheduler.get_num_remote_tokens(i);
        num_recv_tokens = num_local + num_remote;
        segment_offsets[0] = interleaved_scheduler.get_segment_block_offset(i, false);
        segment_blocks[0] = math::ceil_div(num_pulled, BLOCK_M);
        segment_offsets[1] = interleaved_scheduler.get_segment_block_offset(i, true);
        segment_blocks[1] = math::ceil_div(num_local - num_pulled + num_remote, BLOCK_M);
      } else {
        num_recv_tokens = static_cast<uint32_t>(*recv_count_sum_ptr_p(dispatch_parity, i));
        segment_offsets[0] = kPushDispatch ? strided_pool_block_p(dispatch_parity, i, 0)
                                           : scheduler.get_pool_block_offset(i);
        segment_blocks[0] = math::ceil_div(num_recv_tokens, BLOCK_M);
      }
      ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

      FI_MEGAMOE_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
      if (warp_idx == 0) {
        *recv_count_sum_ptr_p(dispatch_parity, i) = 0;
        if constexpr (kNumRemoteNodes > 0) *workspace.get_expert_recv_count_remote_sum_ptr(i) = 0;
      } else if (warp_idx == 1) {
        if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
          ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
        __syncwarp();
      }

      if constexpr (!kPushDispatch) {
        for (uint32_t j = thread_idx; j < kNumRanks; j += kNumDispatchThreads)
          *workspace.get_expert_recv_count_ptr(j, i) = 0;
      }
      __syncwarp();

#pragma unroll
      for (uint32_t segment = 0; segment < 2; ++segment) {
        for (uint32_t j = thread_idx; j < segment_blocks[segment]; j += kNumDispatchThreads) {
          *workspace.get_l1_arrival_count_ptr(segment_offsets[segment] + j) = 0;
          *workspace.get_l2_arrival_mask_ptr(segment_offsets[segment] + j) = 0;
        }
      }
      __syncwarp();
    }
  }
};

#include <flashinfer/megamoe/detail/remote_dispatch.inl>

// =====================================================================
// ROLE 1: DISPATCH WARPS
// Per-128 FP32 scales are stored in the local L1 SF buffer in MN-major layout:
// `local_sf[k_chunk * num_padded_sf_pool_tokens + token_idx]`. The SF token index
// is the linear row index within each pool block.
// =====================================================================
// Local experts below this index are resident experts, never the target of an
// in-kernel weight copy; with the copy compiled out every slot is resident.
const uint32_t eplb_num_resident_experts =
    kInKernelWeightCopy ? in_kernel_copy.num_resident_experts : kNumExpertsPerRank;

// setmaxnreg must execute collectively at one PC for the whole warpgroup.
FI_MEGAMOE_STATIC_ASSERT(kFirstDecodeWarp == 4u,
                         "Register handoff requires one complete loader warpgroup");
if (warp_idx < kFirstDecodeWarp) {
  cutlass::arch::warpgroup_reg_dealloc<kNumLoaderWarpgroupRegisters>();

  if (warp_idx < kNumDispatchWarps) {
    if constexpr (kPushDispatch) {
      dispatch_epoch = read_push_epoch();
      dispatch_parity = epoch_pool_parity(dispatch_epoch);
    }
    FI_MEGAMOE_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
    constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
    const auto read_topk_idx = [&](const auto& process) {
      if (warp_idx < kNumActiveDispatchWarps) {
#pragma unroll
        for (uint32_t i = (sm_idx * kNumActiveDispatchWarps + warp_idx) * kNumTokensPerWarp;
             i < num_tokens; i += kNumSMs * kNumActiveDispatchWarps * kNumTokensPerWarp) {
          int expert_idx = -1;
          if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
            expert_idx = static_cast<int>(
                __ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + i * kNumTopk + lane_idx));
            if (expert_idx >= 0) process(i * kNumTopk + lane_idx, expert_idx);
          }
          __syncwarp();
        }
      }
    };

    if constexpr (kPushDispatch) {
      if (warp_idx < kNumActiveDispatchWarps) {
        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumActiveDispatchWarps;
        comm::push_dispatch_rows<kHidden, kNumTopk, kNumExpertsPerRank, kNumPaddedSFPoolTokens,
                                 BLOCK_M, kPushBlocksPerExpert, kNumGlobalWarps, kNumRanks, false>(
            sym_buffer,
            smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0).get_base_ptr(),
            dispatch_barriers[warp_idx], input_topk_idx_buffer.get_base_ptr<int64_t>(),
            input_token_buffer.get_base_ptr<uint8_t>(), input_sf_buffer.get_base_ptr<float>(),
            input_topk_weights_buffer.get_base_ptr<float>(),
            l1_token_buffer.get_base_ptr<uint8_t>(), l1_sf_buffer.get_base_ptr<float>(),
            l1_topk_weights_buffer.get_base_ptr<float>(), workspace.get_token_src_metadata_ptr(0),
            recv_count_sum_ptr_p(dispatch_parity, 0),
            dispatch_parity * kNumExpertsPerRank * kPushBlocksPerExpert, num_tokens,
            sm_idx * kNumActiveDispatchWarps + warp_idx, lane_idx);
      }

      ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
      if (warp_idx == 0) {
        FI_MEGAMOE_STATIC_ASSERT(kNumRanks <= 32, "Too many ranks for one signalling warp");
        uint32_t arrived = 0;
        if (lane_idx == 0)
          arrived = ptx::atomic_add_acq_rel(workspace.get_push_cta_arrival_ptr(), 1u);
        arrived = __shfl_sync(0xffffffff, arrived, 0);
        if (arrived == kNumSMs - 1) {
          if (lane_idx == 0) *workspace.get_push_cta_arrival_ptr() = 0;
          if (lane_idx < kNumRanks)
            ptx::red_add_rel_sys(sym_buffer.map(workspace.get_push_done_count_ptr(), lane_idx), 1);
        }
        __syncwarp();
      }

      // Release math warps (loaders wait on DONE / l1_arrival_count)
      ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads,
                          kDispatchWithEpilogueBarrierIdx);

      if (warp_idx == 0 and sm_idx < kNumExpertsPerRank) {
        const int push_done_target = epoch_done_target(dispatch_epoch);
        if (lane_idx == 0) {
          auto* spin_dbg = workspace.get_spin_debug_ptr();
          FI_MEGAMOE_SPIN_WHILE_DEBUG(
              ptx::ld_volatile(workspace.get_push_done_count_ptr()) - push_done_target < 0, 1094,
              spin_dbg, ptx::ld_volatile(workspace.get_push_done_count_ptr()), push_done_target);
          FI_MEGAMOE_SPIN_WHILE_DEBUG(
              ptx::ld_acq_sys(workspace.get_push_done_count_ptr()) - push_done_target < 0, 1095,
              spin_dbg, ptx::ld_acq_sys(workspace.get_push_done_count_ptr()), push_done_target);
        }
        __syncwarp();
        const uint32_t num_recv_tokens =
            static_cast<uint32_t>(ptx::ld_volatile(recv_count_sum_ptr_p(dispatch_parity, sm_idx)));
        const uint32_t num_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
        for (uint32_t b = lane_idx; b < num_blocks; b += 32)
          ptx::red_add_rel(
              workspace.get_l1_arrival_count_ptr(strided_pool_block_p(dispatch_parity, sm_idx, b)),
              cute::min(num_recv_tokens - b * BLOCK_M, BLOCK_M));
        __syncwarp();
      }
    } else {
      // Count tokens per expert
      read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
        atomicAdd_block(smem_expert_count + expert_idx, 1);
      });
      ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

      // Stake out per-expert SM offsets via global atomic (fold empty source SMs into SM 0)
      const uint32_t num_source_sms = cute::max(
          1u, cute::min(kNumSMs,
                        math::ceil_div(num_tokens, kNumActiveDispatchWarps * kNumTokensPerWarp)));
      if (sm_idx < num_source_sms) {
        const uint64_t source_sm_credit =
            static_cast<uint64_t>(sm_idx == 0 ? kNumSMs - num_source_sms + 1u : 1u) << 32;
#pragma unroll
        for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
          const uint64_t send_value =
              source_sm_credit | static_cast<uint64_t>(smem_expert_count[i]);
          smem_expert_count[i] = static_cast<uint32_t>(
              ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
        }
      }
      ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

      // Inter-node: the math warps packed the tokens that have an expert on another
      // node (slot map and outbound copies) while the counts were staked out; the
      // index pass below writes their packed index.
      if constexpr (kNumRemoteNodes > 0)
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads,
                            kDispatchWithEpilogueBarrierIdx);

      // Write source token-topk indices to remote ranks
      read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
        const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
        const auto dst_slot_idx = atomicAdd_block(smem_expert_count + expert_idx, 1);
        if constexpr (kNumRemoteNodes > 0) {
          if (dst_rank_idx / kNumLocalRanks != my_node) {
            remote_list_entry(token_topk_idx, static_cast<uint32_t>(expert_idx), dst_slot_idx);
            return;
          }
        }
        const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
            expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
        *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
      });

      comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(workspace, sm_idx, thread_idx, [=]() {
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
      });

      // Inter-node: every SM's packed rows and list entries are complete, so this
      // rank's tokens leave now; their wire time overlaps the count publication.
      remote_send();

      if (sm_idx == 0 and thread_idx < kNumActiveDispatchThreads) {
#pragma unroll
        for (uint32_t i = thread_idx; i < kNumExperts; i += kNumActiveDispatchThreads) {
          const auto dst_rank_idx = i / kNumExpertsPerRank;
          const auto dst_local_expert_idx = i % kNumExpertsPerRank;
          if constexpr (kNumRemoteNodes > 0) {
            // Owners on other nodes get this rank's counts from its mirror.
            if (dst_rank_idx / kNumLocalRanks != my_node) continue;
          }
          const auto expert_status = *workspace.get_expert_send_count_ptr(i);
          *sym_buffer.map(
              workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
              dst_rank_idx) = expert_status & 0xffffffff;
          if constexpr (kNumRemoteNodes > 0) {
            ptx::red_add_rel_sys(
                sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx),
                               dst_rank_idx),
                expert_status);
          } else {
            ptx::atomic_add_sys(
                sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx),
                               dst_rank_idx),
                expert_status);
          }
        }
      }
      ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

      // Cross-node consumers acquire completed expert publications below. The
      // remaining combine/cleanup barriers keep their shared counter sequence.
      // Preserve the inherited dispatch barrier on the single-node path.
      if constexpr (kNumRemoteNodes == 0) {
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads, kDispatchGridSyncIndex,
                             kBeforeDispatchPullBarrierTag, kNumLocalRanks>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            kNumRemoteNodes > 0, true);
      }

      // Sync with epilogue warps before pulling tokens
      ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads,
                          kDispatchWithEpilogueBarrierIdx);

      // Token / SF pull. `pull_row` fetches one (source rank, k) row of a local
      // expert into pool row `pool_token_idx` and counts it in `arrival_block_idx`.
      const uint32_t pull_warp = warp_idx < kNumActiveDispatchWarps ? warp_idx : 0u;
      uint32_t pull_mbarrier_phase = 0;
      const auto pull_buffer = smem_send_buffers.get_rank_buffer(pull_warp).get_data_buffer(0);
      const auto pull_mbarrier = dispatch_barriers[pull_warp];
      constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
      constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumActiveDispatchWarps;
      const auto rank_is_remote = [&](const uint32_t& rank_idx) {
        return kNumRemoteNodes > 0 and rank_idx / kNumLocalRanks != my_node;
      };
      const auto load_rank_counts = [&](const uint32_t& expert_idx,
                                        uint32_t(&counts)[kNumRanksPerLane]) {
#pragma unroll
        for (uint32_t i = 0; i < kNumRanksPerLane; ++i) {
          const uint32_t j = i * 32 + lane_idx;
          counts[i] =
              j < kNumRanks and (kNumRemoteNodes == 0 or interleaved_scheduler.remote_fetched or
                                 not rank_is_remote(j))
                  ? static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, expert_idx))
                  : 0u;
        }
      };
      const auto pull_row = [&](const uint32_t& expert_idx, const uint32_t& src_rank_idx,
                                const uint32_t& token_idx_in_rank, const uint32_t& pool_token_idx,
                                const uint32_t& arrival_block_idx) {
        const uint32_t src_token_topk_idx =
            *workspace.get_src_token_topk_idx_ptr(expert_idx, src_rank_idx, token_idx_in_rank);
        const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
        const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;

        // TMA pull token data into SMEM
        if (cute::elect_one_sync()) {
          ptx::tma_load_1d(
              pull_buffer.get_base_ptr(),
              sym_regions.map_input(
                  input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), src_rank_idx),
              pull_mbarrier, kHidden);
        }
        __syncwarp();

        // Copy SF: per-128 K floats, written linearly (no UTCCP transpose).
        constexpr uint32_t kNumSFFloats = kHidden / 128;
        FI_MEGAMOE_STATIC_ASSERT(kNumSFFloats > 0 and kHidden % 128 == 0, "Invalid SF");
        const bool compact_remote_src =
            (kNumRemoteNodes > 0) && use_compact_remote_put && rank_is_remote(src_rank_idx);
        const auto* remote_sf_ptr =
            compact_remote_src
                ? reinterpret_cast<const float*>(
                      static_cast<const uint8_t*>(
                          sym_regions.map_input(input_token_buffer.get_base_ptr(), src_rank_idx)) +
                      remote_sf_offset + static_cast<uint64_t>(src_token_idx) * kSFBytes)
                : sym_regions.map_input(
                      input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>(),
                      src_rank_idx);
        const auto local_sf_ptr = l1_sf_buffer.get_base_ptr<float>();
#pragma unroll
        for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFFloats, 32u); ++i) {
          const uint32_t j = i * 32 + lane_idx;
          if (j < kNumSFFloats)
            local_sf_ptr[j * kNumPaddedSFPoolTokens + pool_token_idx] = remote_sf_ptr[j];
        }
        __syncwarp();

        if (cute::elect_one_sync()) {
          const auto weight =
              compact_remote_src
                  ? reinterpret_cast<const float*>(
                        static_cast<const uint8_t*>(sym_regions.map_input(
                            input_token_buffer.get_base_ptr(), src_rank_idx)) +
                        remote_weights_offset)[src_token_topk_idx]
                  : *sym_regions.map_input(
                        input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                        src_rank_idx);
          *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() = weight;

          ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kHidden);
          ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);

          ptx::tma_store_1d(l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr(),
                            pull_buffer.get_base_ptr(), pull_buffer.get_num_bytes());

          *workspace.get_token_src_metadata_ptr(pool_token_idx) = {src_rank_idx, src_token_idx,
                                                                   src_topk_idx};

          cute::tma_store_arrive();
          ptx::tma_store_wait<0>();
          ptx::red_add_rel(workspace.get_l1_arrival_count_ptr(arrival_block_idx), 1u);
        }
        __syncwarp();
      };

      if constexpr (kNumRemoteNodes == 0) {
        if (warp_idx < kNumActiveDispatchWarps) {
          scheduler.fetch_expert_recv_count();
          int current_expert_idx = -1;
          uint32_t stored_rank_count[kNumRanksPerLane] = {};
          uint32_t expert_start_idx = 0, expert_end_idx = 0;
          uint32_t expert_pool_block_offset = 0;
          constexpr uint32_t remote_rows = 0;
          for (uint32_t token_idx = sm_idx * kNumActiveDispatchWarps + warp_idx;;
               token_idx += kNumGlobalWarps) {
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
              if (++current_expert_idx >= kNumExpertsPerRank) break;
              expert_pool_block_offset +=
                  math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);
              expert_start_idx = expert_end_idx;
              expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }
            if (current_expert_idx >= kNumExpertsPerRank) break;
            if (old_expert_idx != current_expert_idx)
              load_rank_counts(current_expert_idx, stored_rank_count);

            // Round-robin rank selection
#include <flashinfer/megamoe/detail/dispatch_rank_selection.inl>
            pull_row(current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank,
                     expert_pool_block_offset * BLOCK_M + token_idx_in_expert,
                     expert_pool_block_offset + token_idx_in_expert / BLOCK_M);
          }
        }
        // `cleanup_workspace` derives each expert's pool block offset from the calling warp's
        // cached expert counts; dispatch warps that skipped the pull loop never fetched them.
        if (warp_idx >= kNumActiveDispatchWarps) scheduler.fetch_expert_recv_count();
      } else {
        // Two waves. The local wave (rows from this node's ranks, laid out from the
        // local count sums) is pulled right after the barrier above so that the
        // owners start on it while the inter-node rows are in flight; then every SM
        // waits for its inbox and publishes the mirrored sources; then the remote
        // wave (the remote rows and the leftover local rows of every expert, laid
        // out once the remote count sums are complete) is pulled into the remote
        // segments. Every dispatch warp fetches both layouts: the cleanup and the
        // early return use them.
        interleaved_scheduler.template fetch_expert_recv_count<(kNumRemoteNodes > 0)>();
        const auto pull_pass = [&](const bool& remote_pass) {
          int current_expert_idx = -1;
          uint32_t stored_rank_count[kNumRanksPerLane] = {};
          uint32_t segment_start = 0, segment_end = 0;
          uint32_t block_offset = remote_pass ? interleaved_scheduler.num_local_m_blocks : 0u;
          uint32_t num_local = 0, num_pulled = 0, num_remote = 0;
          for (uint32_t row = sm_idx * kNumActiveDispatchWarps + warp_idx;;
               row += kNumGlobalWarps) {
            int old_expert_idx = current_expert_idx;
            while (row >= segment_end) {
              if (++current_expert_idx >= kNumExpertsPerRank) break;
              block_offset += math::ceil_div(segment_end - segment_start, BLOCK_M);
              segment_start = segment_end;
              num_local = interleaved_scheduler.get_num_tokens(current_expert_idx);
              num_pulled = interleaved_scheduler.get_num_local_pulled(current_expert_idx);
              num_remote = remote_pass
                               ? interleaved_scheduler.get_num_remote_tokens(current_expert_idx)
                               : 0u;
              segment_end += remote_pass ? num_local - num_pulled + num_remote : num_pulled;
            }
            if (current_expert_idx >= kNumExpertsPerRank) break;
            if (old_expert_idx != current_expert_idx)
              load_rank_counts(current_expert_idx, stored_rank_count);

            // Remote rows first: any last block beyond ceil(R / BM) contains
            // only local leftovers and belongs behind every remote-dependent task.
            const uint32_t segment_row = row - segment_start;
            const uint32_t remote_rows = remote_pass ? num_remote : 0u;
            const uint32_t token_idx =
                remote_pass ? (segment_row < remote_rows ? segment_row : num_pulled + segment_row)
                            : segment_row;
            const uint32_t expert_start_idx = 0;
#include <flashinfer/megamoe/detail/dispatch_rank_selection.inl>
            pull_row(current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank,
                     block_offset * BLOCK_M + segment_row, block_offset + segment_row / BLOCK_M);
          }
        };
        asm volatile("fence.proxy.async.global;" ::: "memory");
        if (warp_idx < kNumActiveDispatchWarps) pull_pass(false);
        remote_publish_by_proxy();
        interleaved_scheduler.fetch_remote_rows();
        asm volatile("fence.proxy.async.global;" ::: "memory");

        if (warp_idx < kNumActiveDispatchWarps) pull_pass(true);
      }
    }  // !kPushDispatch

    // In-kernel weight copy: the dispatch warps are idle from the end of the token
    // pull until the combine, the whole GEMM phase, so they copy the changed
    // redundant expert slots now. The scheduler visits local experts in index
    // order and the redundant slots are the last ones, so their tasks follow every
    // resident expert's and the weight loader rarely waits.
    if constexpr (kInKernelWeightCopy) {
      eplb::in_kernel_copy_share<kNumRanks, kNumDispatchThreads, kNumNodes>(
          in_kernel_copy, sm_idx, kNumSMs, thread_idx,
          [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); });
    }

    // Inter-node: the mirror duty of the combine, while the GEMM still runs the
    // blocks that need no return (after the weight copy: the loader waits on it).
    remote_early_return();

    // Cleanup workspace, overlapping with combine
    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

    if constexpr (kNoCleanBarrier) {
      comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(workspace, sm_idx, thread_idx, [=]() {
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
      });
      cleanup_workspace();
    } else {
      cleanup_workspace();
      const bool clean_is_last =
          comm::nvlink_tail_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                                    kAfterWorkspaceCleanBarrierTag, kNumLocalRanks, false>(
              workspace.get_clean_cta_arrival_ptr(), workspace.get_clean_epoch_ptr(),
              workspace.get_clean_signal_ptr(), sym_buffer, thread_idx,
              [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); });
      if (clean_is_last and thread_idx == 0) {
        if constexpr (kNumRemoteNodes > 0) *remote.launch_epoch() = launch_epoch + 1;
        if constexpr (kInKernelWeightCopy) {
          *in_kernel_copy.copy_count = 0;
          if constexpr (kNumNodes > 1) *in_kernel_copy.remote_send_count = 0;
        }
      }
    }
  } else if (warp_idx == kNumDispatchWarps) {
    // =====================================================================
    // ROLE 2: GEMM TMA LOAD warps (load A+SFA, B+SFB)
    //   The two warps inside `kNumNonEpilogueThreads` load A + SFA and
    //   B + SFB, respectively.
    // =====================================================================

    const auto load_a_task = [&](const auto& block_phase, const uint32_t& local_expert_idx,
                                 const uint32_t& num_k_blocks, const uint32_t& m_block_idx,
                                 const uint32_t& n_block_idx, const uint32_t& pool_block_idx,
                                 const uint32_t& valid_m, const bool& remote_dependent) {
      using BlockPhaseTag = std::remove_cv_t<std::remove_reference_t<decltype(block_phase)>>;
      constexpr bool kBlockIsL2 = BlockPhaseTag::value == sched::BlockPhase::Linear2;
      const auto tensor_map_a_ptr = kBlockIsL2 ? &tensor_map_l2_acts : &tensor_map_l1_acts;
      const auto tensor_map_sfa_ptr = kBlockIsL2 ? &tensor_map_l2_acts_sf : &tensor_map_l1_acts_sf;

      const bool has_valid_m = valid_m > 0;

      // Wait for the pool to be ready.
      if (has_valid_m) {
        if constexpr (!kBlockIsL2) {
          const auto ptr = workspace.get_l1_arrival_count_ptr(pool_block_idx);
          while (ptx::ld_acq(ptr) != valid_m) {
          }
        } else {
          const auto ptr = workspace.get_l2_arrival_mask_ptr(pool_block_idx);
#if defined(FI_MEGAMOE_HPC_RMS_CLIP)
          constexpr uint64_t expected = kL1TilesWrittenMask | kRmsClipReadyBit;
#else
          constexpr uint64_t expected =
              (kNumRoutedL1BlockNs >= 64) ? ~0ull : ((1ull << kNumRoutedL1BlockNs) - 1ull);
#endif
          while (ptx::ld_acq_gpu(ptr) != expected) {
          }
        }
      }
#if defined(FI_MEGAMOE_HPC_RMS_CLIP)
      if (has_valid_m) asm volatile("fence.proxy.async.global;" ::: "memory");
#else
      if constexpr (kNumRemoteNodes > 0) {
        if (has_valid_m) asm volatile("fence.proxy.async.global;" ::: "memory");
      }
#endif
      for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
        empty_barriers[stage_idx]->wait(phase ^ 1);

        if (cute::elect_one_sync()) {
          if (has_valid_m) {
            const uint32_t m_idx = pool_block_idx * BLOCK_M;
            const uint32_t k_idx = k_block_idx * BLOCK_K;

            // TMA load A
            tma::copy<BLOCK_K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                tensor_map_a_ptr, full_barriers[stage_idx], smem_a[stage_idx], k_idx, m_idx, 1);

            if constexpr (!kBlockIsL2 || !kSplitMDecodedWeightReuse) {
              tma::copy<BLOCK_M, 1, 0, float>(tensor_map_sfa_ptr, full_barriers[stage_idx],
                                              smem_sfa[stage_idx], m_idx, k_block_idx, 1);
              full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE +
                                                             BLOCK_M * sizeof(float));
            } else {
              // BN128 L1 produces per-64 activation scales. L2
              // consumes both scale groups for each BK128 tile.
              tma::copy<BLOCK_M, 1, 0, float>(tensor_map_sfa_ptr, full_barriers[stage_idx],
                                              smem_sfa[stage_idx], m_idx, k_block_idx * 2, 1);
              tma::copy<BLOCK_M, 1, 0, float>(tensor_map_sfa_ptr, full_barriers[stage_idx],
                                              smem_sfa[stage_idx] + kL2SFAHalfStride, m_idx,
                                              k_block_idx * 2 + 1, 1);
              full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE +
                                                             2 * BLOCK_M * sizeof(float));
            }
          } else {
            full_barriers[stage_idx]->arrive();
          }
        }
        __syncwarp();
      }
    };
    if constexpr (kUseInterleavedScheduler)
      for_each_published_block(load_a_task);
    else
      for_each_static_selected_block(load_a_task);

  } else if (warp_idx == kNumDispatchWarps + 1) {
    // In-kernel weight copy: redundant expert slots still being written in this
    // launch, one mask per plane group (L1, L2), held in two scalar registers (an
    // indexed array would go to local memory, and this warp runs inside the
    // loader register budget). A bit is cleared once the slot's group has been
    // seen complete; a zero mask is the common case and costs one predicated
    // branch per task.
    uint32_t eplb_pending_l1 = 0u, eplb_pending_l2 = 0u;
    uint32_t eplb_remote_mask = 0u;
    if constexpr (kInKernelWeightCopy) {
      eplb_pending_l1 = eplb::in_kernel_copy_pending_mask(in_kernel_copy);
      eplb_pending_l2 = eplb_pending_l1;
      if constexpr (kNumNodes > 1) {
        eplb_remote_mask = eplb::in_kernel_copy_pending_remote_mask(in_kernel_copy);
      }
    }

    const auto load_b_task = [&](const auto& block_phase, const uint32_t& local_expert_idx,
                                 const uint32_t& num_k_blocks, const uint32_t& m_block_idx,
                                 const uint32_t& n_block_idx, const uint32_t& pool_block_idx,
                                 const uint32_t& valid_m, const bool& remote_dependent) {
      using BlockPhaseTag = std::remove_cv_t<std::remove_reference_t<decltype(block_phase)>>;
      constexpr bool kBlockIsL2 = BlockPhaseTag::value == sched::BlockPhase::Linear2;
#if !defined(FI_MEGAMOE_HPC_LOGICAL_HIDDEN)
      const uint8_t* b_base = kBlockIsL2 ? l2_weights : l1_weights;
      constexpr uint32_t shape_n = kBlockIsL2 ? L2_SHAPE_N : L1_SHAPE_N;
      constexpr uint32_t kNumNTiles = shape_n / kBTileRows;
#endif
      // One tile is `kBTileRows` fused rows laid out contiguously, so a
      // stage is `BLOCK_N / kBTileRows` bulk copies of adjacent tiles.
      constexpr uint32_t kNumTileLoads = LOAD_BLOCK_N / kBTileRows;

      if constexpr (kInKernelWeightCopy) {
        constexpr uint32_t group = kBlockIsL2 ? 1u : 0u;
        uint32_t& pending = kBlockIsL2 ? eplb_pending_l2 : eplb_pending_l1;
        if (pending != 0u and local_expert_idx >= eplb_num_resident_experts) {
          const uint32_t slot = local_expert_idx - eplb_num_resident_experts;
          if ((pending >> slot) & 1u) {
            // Every lane acquires, so whichever lane is elected to issue the bulk
            // copies is ordered after the copy.
            if constexpr (kNumNodes > 1) {
              if ((eplb_remote_mask >> slot) & 1u) {
                eplb::in_kernel_copy_wait_slot_remote(in_kernel_copy, slot, group);
              } else {
                eplb::in_kernel_copy_wait_slot(in_kernel_copy.copy_done + slot * 2 + group,
                                               kNumSMs);
              }
            } else {
              eplb::in_kernel_copy_wait_slot(in_kernel_copy.copy_done + slot * 2 + group, kNumSMs);
            }
            __syncwarp();
            pending &= ~(1u << slot);
          }
        }
      }

      for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
        empty_barriers[stage_idx]->wait(phase ^ 1);

        if (cute::elect_one_sync()) {
#pragma unroll
          for (uint32_t i = 0; i < kNumTileLoads; ++i) {
            constexpr auto cache_hint =
                (kWeightTileBytes == 8704 || (kBlockScaledFP8Weights && !kSwapABRequested))
                    ? cute::TMA::CacheHintSm90::EVICT_NORMAL
                    : ((kWeightTileBytes == 8448 && kNumRanks == 16 && kNumMaxTokensPerRank == 2 &&
                        kBlockIsL2)
                           ? cute::TMA::CacheHintSm90::EVICT_LAST
                           : cute::TMA::CacheHintSm90::EVICT_FIRST);
#if defined(FI_MEGAMOE_HPC_LOGICAL_HIDDEN)
            const auto* record = fp8_weight_record.template operator()<kBlockIsL2>(
                local_expert_idx, n_block_idx * kNumTileLoads + i, k_block_idx);
#else
            const uint64_t n_tile_idx = static_cast<uint64_t>(local_expert_idx) * kNumNTiles +
                                        n_block_idx * kNumTileLoads + i;
            const uint64_t tile_idx = n_tile_idx * num_k_blocks + k_block_idx;
            const auto* record = b_base + tile_idx * kBTileBytes;
#endif
            ptx::tma_load_1d(smem_packed_b[stage_idx] + i * kSmemBTileBytes, record,
                             full_barriers[stage_idx], kSmemBTileBytes, cache_hint);
          }
          full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_PACKED_B_SIZE_PER_STAGE);
        }
        __syncwarp();
      }
    };
    if constexpr (kUseInterleavedScheduler)
      produce_interleaved_blocks(load_b_task);
    else
      for_each_static_selected_block(load_b_task);
  }
} else if (kSplitDecodeWarps and warp_idx < kFirstMathWarp) {
  // =====================================================================
  // ROLE 3a: DECODE WARPS (FP4 -> FP8 into the decoded ring)
  // =====================================================================
  cutlass::arch::warpgroup_reg_dealloc<kNumDecodeRegisters>();
  const uint32_t decode_thread_idx = (warp_idx - kFirstDecodeWarp) * 32 + lane_idx;

  const auto run_decode_task = [&](const auto& block_phase, const uint32_t& local_expert_idx,
                                   const uint32_t& num_k_blocks, const uint32_t& m_block_idx,
                                   const uint32_t& n_block_idx, const uint32_t& pool_block_idx,
                                   const uint32_t& valid_m, const bool& remote_dependent) {
    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
      full_barriers[stage_idx]->wait(phase);
      if constexpr (kUseInterleavedScheduler) {
        if (k_block_idx == 0) interleaved_scheduler.release_task_info(lane_idx);
      }
      decoded_empty_barriers[b_ring_idx]->wait(b_ring_phase ^ 1);
      flashinfer::megamoe::mxfp4::dequant_smem_b_from_packed_mode2_nibble<kQuadDequantIlp>(
          reinterpret_cast<uint8_t*>(smem_b[b_ring_idx]),
          reinterpret_cast<const uint8_t*>(smem_packed_b[stage_idx]), decode_thread_idx,
          smem_mxfp4_lut);
      cutlass::arch::fence_view_async_shared();
      if (lane_idx == 0) {
        // Publishing does not block, so this warp runs on into the
        // other slot while the math warps consume this one.
        decoded_full_barriers[b_ring_idx]->arrive();
        // The packed stage is ours to release once it is decoded.
        empty_barriers[stage_idx]->arrive();
      }
    }
  };
  if constexpr (kUseInterleavedScheduler)
    for_each_published_block(run_decode_task);
  else
    for_each_static_selected_block(run_decode_task);

} else {
  // =====================================================================
  // ROLE 3: MATH WARPGROUPS (WGMMA + epilogue + combine)
  // =====================================================================
  cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

  const uint32_t epilogue_warp_idx = warp_idx - kFirstMathWarp;
  const uint32_t epilogue_wg_idx = epilogue_warp_idx / 4;
  const uint32_t epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
  const uint32_t warp_idx_in_wg = epilogue_warp_idx % 4;

  const auto arrive_empty_barrier = [&](const uint32_t& s) {
    if (lane_idx == 0) {
      // Hand the decoded slot back, then release the stage itself:
      // its activations were read by these warps.
      if constexpr (kSplitDecodeWarps) decoded_empty_barriers[b_ring_idx]->arrive();
      empty_barriers[s]->arrive();
    }
  };

  const auto notify_l1_ready = [&](const uint32_t& ready_pool_block_idx,
                                   const uint32_t& ready_n_block_idx) {
    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
      ptx::red_or_rel_gpu(workspace.get_l2_arrival_mask_ptr(ready_pool_block_idx),
                          1ull << ready_n_block_idx);
    }
    __syncwarp();
  };

  // WGMMA-output register layout helpers
  const uint32_t row_idx = lane_idx / 4;
  const uint32_t col_idx = lane_idx % 4;
  const uint32_t r_0 = warp_idx_in_wg * 16 + row_idx;
  const uint32_t r_1 = r_0 + 8;

  FI_MEGAMOE_STATIC_ASSERT(
      kSwapABRequested || (WG_BLOCK_M == L1WGMMA::M and WG_BLOCK_N == L1WGMMA::N),
      "Split-N WGs must each run one M64N128 WGMMA per K-block");

  // Inter-node packing pass: these warps are idle until the dispatch barrier,
  // so they copy the tokens that have an expert on another node into the
  // outbound staging (slot map, row, scales, ids, weights) while the dispatch
  // warps count and stake out. Each math warp takes the token chunks of one
  // dispatch warp of this SM, so the index pass reads a slot map its own SM
  // wrote; the barrier hands it over.
  if constexpr (kNumRemoteNodes > 0) {
    FI_MEGAMOE_STATIC_ASSERT(kNumEpilogueWarps % kNumActiveDispatchWarps == 0,
                             "The packing pass splits each dispatch warp's chunks evenly");
    constexpr uint32_t kChunkStride = kNumSMs * kNumActiveDispatchWarps;
    constexpr uint32_t kWarpsPerDispatchWarp = kNumEpilogueWarps / kNumActiveDispatchWarps;
    const uint32_t first_chunk = sm_idx * kNumActiveDispatchWarps +
                                 epilogue_warp_idx % kNumActiveDispatchWarps +
                                 (epilogue_warp_idx / kNumActiveDispatchWarps) * kChunkStride;
    remote_pack_tokens(first_chunk * kNumTokensPerWarp,
                       kWarpsPerDispatchWarp * kChunkStride * kNumTokensPerWarp);
    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
  }

  // Sync with dispatch
  ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

  const auto run_math_task = [&](const auto& block_phase, const uint32_t& local_expert_idx,
                                 const uint32_t& num_k_blocks, const uint32_t& m_block_idx,
                                 const uint32_t& n_block_idx, const uint32_t& pool_block_idx,
                                 const uint32_t& valid_m, const bool& remote_dependent) {
    const uint32_t m_idx = pool_block_idx * BLOCK_M;
    const uint32_t wg_n_idx = kSplitMDecodedWeightReuse ? 0u : epilogue_wg_idx * WG_BLOCK_N;
    const uint32_t wg_l1_out_n_idx =
        kSplitMDecodedWeightReuse ? 0u : epilogue_wg_idx * WG_L1_OUT_BLOCK_N;
    const uint32_t n_idx = n_block_idx * BLOCK_N + wg_n_idx;
    const uint32_t row_block_offset = kSplitMDecodedWeightReuse ? epilogue_wg_idx * WG_BLOCK_M : 0u;
    const uint32_t row_offset_r0 = row_block_offset + r_0;
    const uint32_t row_offset_r1 = row_block_offset + r_1;
    using BlockPhaseTag = std::remove_cv_t<std::remove_reference_t<decltype(block_phase)>>;
    constexpr bool kBlockIsL2 = BlockPhaseTag::value == sched::BlockPhase::Linear2;
    // With the in-kernel weight copy a redundant expert slot's scales are
    // written by the dispatch warps during this launch, so they must come
    // through the coherent path and must be read only after the GEMM main loop:
    // the weight loader waits for the slot's copy before its first weight fetch
    // and the main loop consumes those weights, so by the epilogue the copy has
    // landed. A read at task start raced the copy and could apply the slot's
    // previous scale. Resident slots are never written by a copy, so their
    // scale is read through the non-coherent path at task start, as in the
    // kernel without the copy, and the load hides behind the main loop.
    const bool scale_after_loop =
        kInKernelWeightCopy and local_expert_idx >= eplb_num_resident_experts;
    const auto load_global_scale = [&](const float* scales) -> float {
      if (scales == nullptr) return 1.0f;
      if (scale_after_loop) {
        return kNumNodes > 1 ? __ldcv(scales + local_expert_idx)
                             : __ldcg(scales + local_expert_idx);
      }
      return __ldg(scales + local_expert_idx);
    };
    float task_global_scale = 1.0f;
    if (not scale_after_loop)
      task_global_scale = load_global_scale(kBlockIsL2 ? l2_global_scales : l1_global_scales);
    float l2_global_scale = 1.0f;
    const auto cast_l2_scaled_bf16_pair = [&](float x, float y) -> uint32_t {
      x *= l2_global_scale;
      y *= l2_global_scale;
      return math::cast_into_bf16_and_pack(x, y);
    };

    // ---------------- GEMM ----------------
    using WGMMA = L1WGMMA;
    constexpr uint32_t kAccumPerThread = WGMMA::kNumAccum;  // 64 for M=64,N=128
    float final_accum[kAccumPerThread] = {};
    const auto decode_b_stage = [&](const uint32_t& packed_stage, const uint32_t& decoded_slot) {
      if constexpr (kWeightTileBytes == 8704) {
        if constexpr (kSplitMDecodedWeightReuse) {
          // Both M64 consumers share the same decoded N128 tile.
          // The two physical decoded slots remove the overwrite
          // hazard; the trailing pair barrier publishes K+1 before
          // either consumer issues its WGMMA.
          FI_MEGAMOE_STATIC_ASSERT(kUseMode2RowDecoder,
                                   "BM128 split-M uses the cooperative Mode2 decoder");
          flashinfer::megamoe::mxfp4::dequant_smem_b_from_packed_mode2_nibble_split_m(
              reinterpret_cast<uint8_t*>(smem_b[decoded_slot]),
              reinterpret_cast<const uint8_t*>(smem_packed_b[packed_stage]), epilogue_thread_idx,
              smem_mxfp4_lut);
          cutlass::arch::fence_view_async_shared();
          asm volatile("bar.sync %0, %1;" : : "n"(kSplitMDecodeBarrierIdx), "n"(256) : "memory");
        } else {
          flashinfer::megamoe::mxfp4::dequant_smem_b_from_packed_mode2_nibble<kQuadDequantIlp>(
              reinterpret_cast<uint8_t*>(smem_b[decoded_slot]),
              reinterpret_cast<const uint8_t*>(smem_packed_b[packed_stage]), epilogue_thread_idx,
              smem_mxfp4_lut);
          cutlass::arch::fence_view_async_shared();
          ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
        }
      }
    };

    // Register-source decode: one lane pair owns one weight row of the
    // half-tile, and each slice of four A registers is produced from two
    // packed words plus one shuffle. Nothing lands in shared memory, so
    // this path allocates no decoded-B tile at all.
    const auto decode_rs_half = [&](const uint32_t& rs_stage, const uint32_t& half,
                                    uint32_t(&a_frag)[4][4]) {
      // Register decode adapted from GC-MoE; see LICENSE.GC-MoE.
      if constexpr (kWeightTileBytes == 8448) {
        const uint8_t* record =
            reinterpret_cast<const uint8_t*>(smem_packed_b[rs_stage]) + (wg_n_idx / 128u) * 8448u;
        const uint8_t* words = record + half * 4096u + warp_idx_in_wg * 1024u + lane_idx * 16u;
        const uint8_t* sfptr =
            record + 8192u + half * 128u + warp_idx_in_wg * 32u + (lane_idx / 4u) * 4u;
        uint32_t packed[8], sf;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                     : "=r"(packed[0]), "=r"(packed[1]), "=r"(packed[2]), "=r"(packed[3])
                     : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(words)))
                     : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                     : "=r"(packed[4]), "=r"(packed[5]), "=r"(packed[6]), "=r"(packed[7])
                     : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(words + 512u)))
                     : "memory");
        sf = ptx::ld_shared(reinterpret_cast<const uint32_t*>(sfptr));
#pragma unroll
        for (uint32_t group = 0; group < 4; ++group) {
#pragma unroll
          for (uint32_t row_pair = 0; row_pair < 2; ++row_pair) {
            const uint32_t exponent = (sf >> (4u * group + 16u * row_pair)) & 15u;
            const uint32_t lo = exponent * 0x08080800u + 0x0c080000u;
            const uint32_t hi = exponent * 0x08080808u + 0x1c181410u;
            const uint32_t word = packed[group * 2u + row_pair];
            const uint32_t magnitude = word & 0x77777777u;
            uint32_t first, second;
            asm("prmt.b32 %0,%1,%2,%3;" : "=r"(first) : "r"(lo), "r"(hi), "r"(magnitude));
            asm("prmt.b32 %0,%1,%2,%3;" : "=r"(second) : "r"(lo), "r"(hi), "r"(magnitude >> 16u));
            asm("lop3.b32 %0,%1,0x80808080,%2,0xea;"
                : "=r"(a_frag[group][row_pair])
                : "r"(word << 4u), "r"(first));
            asm("lop3.b32 %0,%1,0x80808080,%2,0xea;"
                : "=r"(a_frag[group][row_pair + 2u])
                : "r"(word), "r"(second));
          }
#pragma unroll
          for (uint32_t i = 0; i < 4; ++i) mma::sm90::warpgroup_fence_operand(a_frag[group][i]);
        }

      } else {
        const uint32_t frag_row0 = wg_n_idx + half * 64u + warp_idx_in_wg * 16u + row_idx;
        const uint32_t decode_row = frag_row0 + ((lane_idx & 1u) << 3);
        const uint32_t word_sel = (lane_idx >> 1) & 1u;
        const bool keep_hi = (lane_idx & 1u) == 0;
        const auto src = mxfp4::decode_tile_row(
            reinterpret_cast<const uint8_t*>(smem_packed_b[rs_stage]), decode_row);
        const uint32_t scale_word = ptx::ld_shared(reinterpret_cast<const uint32_t*>(src.scale));

#pragma unroll
        for (uint32_t slice = 0; slice < 4; ++slice) {
          const auto* __restrict__ chunk =
              src.chunk + slice * mxfp4::kBChunkStride + word_sel * sizeof(uint32_t);
          const uint32_t w_lo = ptx::ld_shared(reinterpret_cast<const uint32_t*>(chunk));
          const uint32_t w_hi = ptx::ld_shared(reinterpret_cast<const uint32_t*>(chunk + 8u));
          const auto lut =
              mxfp4::load_scaled_lut(smem_mxfp4_lut, (scale_word >> (slice * 8u)) & 0xffu);
          mxfp4::dequant_rs_word_pair(w_lo, w_hi, lut, keep_hi, a_frag[slice]);
#pragma unroll
          for (uint32_t i = 0; i < 4; ++i) mma::sm90::warpgroup_fence_operand(a_frag[slice][i]);
        }
      }
    };
    if constexpr (kDoubleDecodedB) {
      float accum[kAccumPerThread];
      auto issue_wgmma = [&](const uint32_t s_idx, const uint32_t dec_slot) {
#pragma unroll
        for (uint32_t i = 0; i < kAccumPerThread; ++i) ptx::warpgroup_fence_operand(accum[i]);
        ptx::warpgroup_arrive();
#pragma unroll
        for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++k) {
          auto desc_a = mma::sm90::make_smem_desc(
              smem_a[s_idx] + row_block_offset * BLOCK_K + k * WGMMA::K, 1);
          auto desc_b =
              mma::sm90::make_smem_desc(smem_b[dec_slot] + wg_n_idx * BLOCK_K + k * WGMMA::K, 1);
          WGMMA::wgmma(desc_a, desc_b, accum, k);
        }
        ptx::warpgroup_commit_batch();
#pragma unroll
        for (uint32_t i = 0; i < kAccumPerThread; ++i) ptx::warpgroup_fence_operand(accum[i]);
      };
      auto promote_accum = [&](const float s0, const float s1) {
#pragma unroll
        for (uint32_t i = 0; i < kAccumPerThread / 4; ++i) {
          final_accum[i * 4 + 0] += s0 * accum[i * 4 + 0];
          final_accum[i * 4 + 1] += s0 * accum[i * 4 + 1];
          final_accum[i * 4 + 2] += s1 * accum[i * 4 + 2];
          final_accum[i * 4 + 3] += s1 * accum[i * 4 + 3];
        }
      };

      // Prologue: K = 0
      uint32_t k_block_idx = 0;
      full_barriers[stage_idx]->wait(phase);
      if constexpr (kUseInterleavedScheduler) interleaved_scheduler.release_task_info(lane_idx);
      decode_b_stage(stage_idx, 0u);
      float prev_s0 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
      float prev_s1 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
      uint32_t prev_stage = stage_idx;
      issue_wgmma(prev_stage, 0u);
      advance_pipeline(k_block_idx);

      // Mainloop: overlap decode(K) into smem_b[K & 1] with flying WGMMA(K - 1)
      for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
        const uint32_t cur_slot = k_block_idx & 1u;
        full_barriers[stage_idx]->wait(phase);
        decode_b_stage(stage_idx, cur_slot);
        const float cur_s0 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
        const float cur_s1 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);

        ptx::warpgroup_wait<0>();
        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
        arrive_empty_barrier(prev_stage);
        promote_accum(prev_s0, prev_s1);

        issue_wgmma(stage_idx, cur_slot);
        prev_stage = stage_idx;
        prev_s0 = cur_s0;
        prev_s1 = cur_s1;
      }

      // Epilogue: drain final WGMMA
      ptx::warpgroup_wait<0>();
      ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
      arrive_empty_barrier(prev_stage);
      promote_accum(prev_s0, prev_s1);
    } else
      for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
        // BM128 split-M alternates two decoded slots keyed by the
        // pipeline stage, because its paired warpgroups share the same
        // N range and one must not overwrite a tile the other is still
        // reading. Every other plan decodes and consumes inside one
        // iteration and has a single slot.
        const uint32_t b_slot =
            kDirectFP8Weights
                ? stage_idx
                : (kSplitDecodeWarps ? b_ring_idx : (kSplitMDecodedWeightReuse ? stage_idx : 0u));
        {
          if constexpr (kSplitDecodeWarps) {
            // The decode warps own the packed stage and its release,
            // so wait on the decoded tile rather than the TMA.
            decoded_full_barriers[b_ring_idx]->wait(b_ring_phase);
          } else {
            full_barriers[stage_idx]->wait(phase);
          }
        }
        if constexpr (kUseInterleavedScheduler) {
          if (k_block_idx == 0) interleaved_scheduler.release_task_info(lane_idx);
        }
        if constexpr (!kUseRSOperand and !kSplitDecodeWarps) decode_b_stage(stage_idx, b_slot);

        const auto smem_b_wg_ptr = [&]() { return smem_b[b_slot] + wg_n_idx * BLOCK_K; };

        // Read SF (must precede warpgroup_arrive)
        float sfb_gate = 1.0f, sfb_up = 1.0f;
        if constexpr (kBlockScaledFP8Weights) {
          constexpr uint32_t kNumTileLoads = LOAD_BLOCK_N / kBTileRows;
#if defined(FI_MEGAMOE_HPC_LOGICAL_HIDDEN)
          const auto* record = fp8_weight_record.template operator()<kBlockIsL2>(
              local_expert_idx, n_block_idx * kNumTileLoads + wg_n_idx / kBTileRows, k_block_idx);
#else
          constexpr uint32_t kShapeN = kBlockIsL2 ? L2_SHAPE_N : L1_SHAPE_N;
          constexpr uint32_t kNumNTiles = kShapeN / kBTileRows;
          const uint64_t b_tile_idx =
              (static_cast<uint64_t>(local_expert_idx) * kNumNTiles +
               static_cast<uint64_t>(n_block_idx) * kNumTileLoads + wg_n_idx / kBTileRows) *
                  num_k_blocks +
              k_block_idx;
          const auto* record = (kBlockIsL2 ? l2_weights : l1_weights) + b_tile_idx * kBTileBytes;
#endif
          const auto* sfb_ptr = reinterpret_cast<const float*>(record + 16384u);
          if (scale_after_loop) {
            sfb_gate = kNumNodes > 1 ? __ldcv(sfb_ptr) : __ldcg(sfb_ptr);
            sfb_up = kNumNodes > 1 ? __ldcv(sfb_ptr + 1u) : __ldcg(sfb_ptr + 1u);
          } else {
            const float2 sfb2 = __ldg(reinterpret_cast<const float2*>(sfb_ptr));
            sfb_gate = sfb2.x;
            sfb_up = sfb2.y;
          }
        }
        const float scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
        const float scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
        float scale_a_0_hi = 0.0f;
        float scale_a_1_hi = 0.0f;
        if constexpr (kBlockIsL2 && kSplitMDecodedWeightReuse) {
          scale_a_0_hi = ptx::ld_shared(smem_sfa[stage_idx] + kL2SFAHalfStride + row_offset_r0);
          scale_a_1_hi = ptx::ld_shared(smem_sfa[stage_idx] + kL2SFAHalfStride + row_offset_r1);
        }

        if constexpr (!kBlockIsL2) {
          if constexpr (kSwapABRequested) {
            auto run_swap_ab_l1 = [&]<uint32_t N_SWAP>() {
              using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
              constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
              FI_MEGAMOE_STATIC_ASSERT(kSwapABWeightHalves == 2,
                                       "BN256 swapAB splits the weight tile into two halves");
              float swap_accum[2][kSwapAccum];

              using RSWGMMA = typename mma::sm90::FP8RSMMASelector<N_SWAP>::type;
              uint32_t a_frags[kUseRSOperand ? 2 : 1][4][4];
              const auto issue_half = [&](const uint32_t half) {
                auto& a_frag = a_frags[kUseRSOperand ? half : 0];
                if constexpr (kUseRSOperand) decode_rs_half(stage_idx, half, a_frag);
#pragma unroll
                for (uint32_t i = 0; i < kSwapAccum; ++i)
                  ptx::warpgroup_fence_operand(swap_accum[half][i]);
                ptx::warpgroup_arrive();
#pragma unroll
                for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++k) {
                  if constexpr (kUseRSOperand) {
                    auto desc_b = mma::sm90::make_smem_desc(smem_a[stage_idx] + k * RSWGMMA::K, 1);
                    RSWGMMA::wgmma(a_frag[k], desc_b, swap_accum[half], k);
                  } else {
                    auto desc_a = mma::sm90::make_smem_desc(
                        smem_b_wg_ptr() + half * 64u * BLOCK_K + k * SwapWGMMA::K, 1);
                    auto desc_b =
                        mma::sm90::make_smem_desc(smem_a[stage_idx] + k * SwapWGMMA::K, 1);
                    SwapWGMMA::wgmma(desc_a, desc_b, swap_accum[half], k);
                  }
                }
                ptx::warpgroup_commit_batch();
#pragma unroll
                for (uint32_t i = 0; i < kSwapAccum; ++i)
                  ptx::warpgroup_fence_operand(swap_accum[half][i]);
              };
              const auto fence_frags = [&](const uint32_t half) {
                if constexpr (kUseRSOperand) {
                  auto& a_frag = a_frags[half];
#pragma unroll
                  for (uint32_t slice = 0; slice < 4; ++slice)
#pragma unroll
                    for (uint32_t i = 0; i < 4; ++i)
                      mma::sm90::warpgroup_fence_operand(a_frag[slice][i]);
                }
              };
              const auto accumulate_half = [&](const uint32_t half) {
#pragma unroll
                for (uint32_t i = 0; i < kSwapAccum / 4; ++i) {
                  const uint32_t accum_offset = half * kSwapABHalfAccumPerThread + i * 4;
                  const uint32_t token_0 = i * 8 + col_idx * 2;
                  const uint32_t token_1 = token_0 + 1;
                  if (token_0 < valid_m) {
                    const float scale_0 = ptx::ld_shared(smem_sfa[stage_idx] + token_0);
                    if constexpr (kBlockScaledFP8Weights) {
                      final_accum[accum_offset + 0] +=
                          (scale_0 * sfb_gate) * swap_accum[half][i * 4 + 0];
                      final_accum[accum_offset + 2] +=
                          (scale_0 * sfb_up) * swap_accum[half][i * 4 + 2];
                    } else {
                      final_accum[accum_offset + 0] += scale_0 * swap_accum[half][i * 4 + 0];
                      final_accum[accum_offset + 2] += scale_0 * swap_accum[half][i * 4 + 2];
                    }
                  }
                  if (token_1 < valid_m) {
                    const float scale_1 = ptx::ld_shared(smem_sfa[stage_idx] + token_1);
                    if constexpr (kBlockScaledFP8Weights) {
                      final_accum[accum_offset + 1] +=
                          (scale_1 * sfb_gate) * swap_accum[half][i * 4 + 1];
                      final_accum[accum_offset + 3] +=
                          (scale_1 * sfb_up) * swap_accum[half][i * 4 + 3];
                    } else {
                      final_accum[accum_offset + 1] += scale_1 * swap_accum[half][i * 4 + 1];
                      final_accum[accum_offset + 3] += scale_1 * swap_accum[half][i * 4 + 3];
                    }
                  }
                }
              };

              if constexpr (kUseRSOperand || kDirectFP8Weights || kSplitDecodeWarps) {
                issue_half(0);
                issue_half(1);  // decodes under half 0's MMA
                ptx::warpgroup_wait<1>();
                fence_frags(0);
                accumulate_half(0);
                ptx::warpgroup_wait<0>();
                fence_frags(1);
                accumulate_half(1);
              } else {
                issue_half(0);
                ptx::warpgroup_wait<0>();
                accumulate_half(0);
                issue_half(1);
                ptx::warpgroup_wait<0>();
                accumulate_half(1);
              }

              arrive_empty_barrier(stage_idx);
            };

            if constexpr (BLOCK_M == 8) {
              run_swap_ab_l1.template operator()<8>();
            } else if constexpr (BLOCK_M == 16) {
              const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
              if (n_swap <= 8) {
                run_swap_ab_l1.template operator()<8>();
              } else {
                run_swap_ab_l1.template operator()<16>();
              }
            } else if constexpr (BLOCK_M == 24) {
              const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
              if (n_swap <= 8) {
                run_swap_ab_l1.template operator()<8>();
              } else if (n_swap <= 16) {
                run_swap_ab_l1.template operator()<16>();
              } else {
                run_swap_ab_l1.template operator()<24>();
              }
            } else if constexpr (BLOCK_M == 32) {
              const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
              if (n_swap <= 8) {
                run_swap_ab_l1.template operator()<8>();
              } else if (n_swap <= 16) {
                run_swap_ab_l1.template operator()<16>();
              } else if (n_swap <= 24) {
                run_swap_ab_l1.template operator()<24>();
              } else {
                run_swap_ab_l1.template operator()<32>();
              }
            } else {
              FI_MEGAMOE_STATIC_ASSERT(
                  BLOCK_M == 8 || BLOCK_M == 16 || BLOCK_M == 24 || BLOCK_M == 32,
                  "swapAB tile has no N_SWAP arm");
            }
          } else {
            float accum[kAccumPerThread];
// Single per-128 K-block WGMMA group
#pragma unroll
            for (uint32_t i = 0; i < kAccumPerThread; ++i) ptx::warpgroup_fence_operand(accum[i]);
            ptx::warpgroup_arrive();
#pragma unroll
            for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++k) {
              auto desc_a = mma::sm90::make_smem_desc(
                  smem_a[stage_idx] + row_block_offset * BLOCK_K + k * WGMMA::K, 1);
              auto desc_b = mma::sm90::make_smem_desc(smem_b_wg_ptr() + k * WGMMA::K, 1);
              WGMMA::wgmma(desc_a, desc_b, accum, k);
            }
            ptx::warpgroup_commit_batch();
#pragma unroll
            for (uint32_t i = 0; i < kAccumPerThread; ++i) ptx::warpgroup_fence_operand(accum[i]);
            ptx::warpgroup_wait<0>();

            arrive_empty_barrier(stage_idx);

// L1: gate/up alternate at gran=8 along N; each `i` block
// of 8 cols belongs entirely to one of {gate, up}, so .x
// and .y share the same scalar.
#pragma unroll
            for (uint32_t i = 0; i < kAccumPerThread / 4; ++i) {
              const float sb = kBlockScaledFP8Weights ? ((i & 1u) ? sfb_up : sfb_gate) : 1.0f;
              const float s0 = scale_a_0_lo * sb;
              const float s1 = scale_a_1_lo * sb;
              final_accum[i * 4 + 0] += s0 * accum[i * 4 + 0];
              final_accum[i * 4 + 1] += s0 * accum[i * 4 + 1];
              final_accum[i * 4 + 2] += s1 * accum[i * 4 + 2];
              final_accum[i * 4 + 3] += s1 * accum[i * 4 + 3];
            }
          }
        } else {
          if constexpr (kSwapABRequested) {
            FI_MEGAMOE_STATIC_ASSERT(kL2ActsSFGranK == 128,
                                     "L2 swap-AB requires per-128 activation scales");
            auto run_swap_ab_l2 = [&]<uint32_t N_SWAP>() {
              using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
              constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
              FI_MEGAMOE_STATIC_ASSERT(kSwapABWeightHalves == 2,
                                       "BN256 swapAB splits the weight tile into two halves");
              float swap_accum[2][kSwapAccum];

              using RSWGMMA = typename mma::sm90::FP8RSMMASelector<N_SWAP>::type;
              uint32_t a_frags[kUseRSOperand ? 2 : 1][4][4];
              const auto issue_half = [&](const uint32_t half) {
                auto& a_frag = a_frags[kUseRSOperand ? half : 0];
                if constexpr (kUseRSOperand) decode_rs_half(stage_idx, half, a_frag);
#pragma unroll
                for (uint32_t i = 0; i < kSwapAccum; ++i)
                  ptx::warpgroup_fence_operand(swap_accum[half][i]);
                ptx::warpgroup_arrive();
#pragma unroll
                for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++k) {
                  if constexpr (kUseRSOperand) {
                    auto desc_b = mma::sm90::make_smem_desc(smem_a[stage_idx] + k * RSWGMMA::K, 1);
                    RSWGMMA::wgmma(a_frag[k], desc_b, swap_accum[half], k);
                  } else {
                    auto desc_a = mma::sm90::make_smem_desc(
                        smem_b_wg_ptr() + half * 64u * BLOCK_K + k * SwapWGMMA::K, 1);
                    auto desc_b =
                        mma::sm90::make_smem_desc(smem_a[stage_idx] + k * SwapWGMMA::K, 1);
                    SwapWGMMA::wgmma(desc_a, desc_b, swap_accum[half], k);
                  }
                }
                ptx::warpgroup_commit_batch();
#pragma unroll
                for (uint32_t i = 0; i < kSwapAccum; ++i)
                  ptx::warpgroup_fence_operand(swap_accum[half][i]);
              };
              const auto fence_frags = [&](const uint32_t half) {
                if constexpr (kUseRSOperand) {
                  auto& a_frag = a_frags[half];
#pragma unroll
                  for (uint32_t slice = 0; slice < 4; ++slice)
#pragma unroll
                    for (uint32_t i = 0; i < 4; ++i)
                      mma::sm90::warpgroup_fence_operand(a_frag[slice][i]);
                }
              };
              const auto accumulate_half = [&](const uint32_t half) {
#pragma unroll
                for (uint32_t i = 0; i < kSwapAccum / 4; ++i) {
                  const uint32_t accum_offset = half * kSwapABHalfAccumPerThread + i * 4;
                  const uint32_t token_0 = i * 8 + col_idx * 2;
                  const uint32_t token_1 = token_0 + 1;
                  if (token_0 < valid_m) {
                    const float scale_0 = ptx::ld_shared(smem_sfa[stage_idx] + token_0) * sfb_gate;
                    final_accum[accum_offset + 0] += scale_0 * swap_accum[half][i * 4 + 0];
                    final_accum[accum_offset + 2] += scale_0 * swap_accum[half][i * 4 + 2];
                  }
                  if (token_1 < valid_m) {
                    const float scale_1 = ptx::ld_shared(smem_sfa[stage_idx] + token_1) * sfb_gate;
                    final_accum[accum_offset + 1] += scale_1 * swap_accum[half][i * 4 + 1];
                    final_accum[accum_offset + 3] += scale_1 * swap_accum[half][i * 4 + 3];
                  }
                }
              };

              if constexpr (kUseRSOperand || kDirectFP8Weights || kSplitDecodeWarps) {
                issue_half(0);
                issue_half(1);  // decodes under half 0's MMA
                ptx::warpgroup_wait<1>();
                fence_frags(0);
                accumulate_half(0);
                ptx::warpgroup_wait<0>();
                fence_frags(1);
                accumulate_half(1);
              } else {
                issue_half(0);
                ptx::warpgroup_wait<0>();
                accumulate_half(0);
                issue_half(1);
                ptx::warpgroup_wait<0>();
                accumulate_half(1);
              }

              arrive_empty_barrier(stage_idx);
            };

            if constexpr (BLOCK_M == 8) {
              run_swap_ab_l2.template operator()<8>();
            } else if constexpr (BLOCK_M == 16) {
              const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
              if (n_swap <= 8) {
                run_swap_ab_l2.template operator()<8>();
              } else {
                run_swap_ab_l2.template operator()<16>();
              }
            } else if constexpr (BLOCK_M == 24) {
              const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
              if (n_swap <= 8) {
                run_swap_ab_l2.template operator()<8>();
              } else if (n_swap <= 16) {
                run_swap_ab_l2.template operator()<16>();
              } else {
                run_swap_ab_l2.template operator()<24>();
              }
            } else if constexpr (BLOCK_M == 32) {
              const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
              if (n_swap <= 8) {
                run_swap_ab_l2.template operator()<8>();
              } else if (n_swap <= 16) {
                run_swap_ab_l2.template operator()<16>();
              } else if (n_swap <= 24) {
                run_swap_ab_l2.template operator()<24>();
              } else {
                run_swap_ab_l2.template operator()<32>();
              }
            } else {
              FI_MEGAMOE_STATIC_ASSERT(
                  BLOCK_M == 8 || BLOCK_M == 16 || BLOCK_M == 24 || BLOCK_M == 32,
                  "swapAB tile has no N_SWAP arm");
            }
          } else {
            float accum[kAccumPerThread];
            const auto promote_l2_accum = [&](const float& scale_r0, const float& scale_r1) {
#pragma unroll
              for (uint32_t i = 0; i < kAccumPerThread / 4; ++i) {
                final_accum[i * 4 + 0] += scale_r0 * accum[i * 4 + 0];
                final_accum[i * 4 + 1] += scale_r0 * accum[i * 4 + 1];
                final_accum[i * 4 + 2] += scale_r1 * accum[i * 4 + 2];
                final_accum[i * 4 + 3] += scale_r1 * accum[i * 4 + 3];
              }
            };
            if constexpr (kSplitMDecodedWeightReuse) {
#pragma unroll
              for (uint32_t sf_group = 0; sf_group < 2; ++sf_group) {
#pragma unroll
                for (uint32_t i = 0; i < kAccumPerThread; ++i)
                  ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_arrive();
#pragma unroll
                for (uint32_t k = 0; k < (BLOCK_K / 2) / WGMMA::K; ++k) {
                  const uint32_t k_off = sf_group * (BLOCK_K / 2) + k * WGMMA::K;
                  auto desc_a = mma::sm90::make_smem_desc(
                      smem_a[stage_idx] + row_block_offset * BLOCK_K + k_off, 1);
                  auto desc_b = mma::sm90::make_smem_desc(smem_b_wg_ptr() + k_off, 1);
                  WGMMA::wgmma(desc_a, desc_b, accum, k);
                }
                ptx::warpgroup_commit_batch();
#pragma unroll
                for (uint32_t i = 0; i < kAccumPerThread; ++i)
                  ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_wait<0>();
                if (sf_group == 0)
                  promote_l2_accum(scale_a_0_lo * sfb_gate, scale_a_1_lo * sfb_gate);
                else
                  promote_l2_accum(scale_a_0_hi * sfb_gate, scale_a_1_hi * sfb_gate);
              }
              arrive_empty_barrier(stage_idx);
            } else {
// One per-128 scale permits a single four-instruction
// WGMMA group and one accumulator promotion per K tile.
#pragma unroll
              for (uint32_t i = 0; i < kAccumPerThread; ++i) ptx::warpgroup_fence_operand(accum[i]);
              ptx::warpgroup_arrive();
#pragma unroll
              for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++k) {
                auto desc_a = mma::sm90::make_smem_desc(
                    smem_a[stage_idx] + row_block_offset * BLOCK_K + k * WGMMA::K, 1);
                auto desc_b = mma::sm90::make_smem_desc(smem_b_wg_ptr() + k * WGMMA::K, 1);
                WGMMA::wgmma(desc_a, desc_b, accum, k);
              }
              ptx::warpgroup_commit_batch();
#pragma unroll
              for (uint32_t i = 0; i < kAccumPerThread; ++i) ptx::warpgroup_fence_operand(accum[i]);
              ptx::warpgroup_wait<0>();
              if constexpr (!kDirectFP8Weights) {
                // All four warps must finish reading decoded B before the next K tile overwrites
                // it.
                ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
              }
              arrive_empty_barrier(stage_idx);
              promote_l2_accum(scale_a_0_lo * sfb_gate, scale_a_1_lo * sfb_gate);
            }
          }
        }
      }

    // The main loop is done: a redundant expert slot's planes, scales included,
    // are in place (see `load_global_scale`).
    if (scale_after_loop)
      task_global_scale = load_global_scale(kBlockIsL2 ? l2_global_scales : l1_global_scales);
    if constexpr (kBlockIsL2) l2_global_scale = task_global_scale;

    // Skip epilogue when block is past valid M (the GEMM loop already
    // released its pipeline stages). Drain any prior L1 async store.
    if (valid_m == 0) {
      ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
      return;
    }

#include <flashinfer/megamoe/detail/fused_epilogue.inl>

    // Early inter-node return: an FC2 task of a block with rows from other
    // nodes reports its completion once its rows are stored (the epilogue ends
    // with a CTA barrier, so the release covers every thread's stores).
    if constexpr (kBlockIsL2 and kNumRemoteNodes > 0) {
      if (remote_dependent and epilogue_thread_idx == 0)
        ptx::red_add_rel(workspace.get_remote_l2_done_ptr(), 1u);
    }
  };
  if constexpr (kUseInterleavedScheduler)
    for_each_published_block(run_math_task);
  else
    for_each_static_selected_block(run_math_task);

  // ---------------- COMBINE ----------------
  // Last-CTA TailSignal NVLink barrier: single atomic arrival + sys-scope wait.
  comm::nvlink_tail_barrier<kNumRanks, kNumSMs, kNumEpilogueThreads, kBeforeCombineReduceBarrierTag,
                            kNumLocalRanks, true>(
      workspace.get_tail_cta_arrival_ptr(), workspace.get_tail_epoch_ptr(),
      workspace.get_tail_signal_ptr(), sym_buffer, epilogue_thread_idx,
      [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); });

  // Sync with dispatch (paired with dispatch's pre-cleanup sync) so that
  // dispatch may now safely clean workspace state.
  ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
  // Order peer generic NVLink scatter stores (observed through the combine
  // barrier) before the async-proxy combine TMA loads.
  asm volatile("fence.proxy.async.global;" ::: "memory");

  // Keep each first-pass output and its return consumer in the same CTA.
  constexpr bool kM4M8Stripe8ReturnLocalJoin =
      kWeightTileBytes == 8448 && kNumSMs == 78 && kNumRanks == 16 && kNumNodes == 2 &&
      kNumLocalRanks == 8 && kNumRemoteNodes == 1 && kNumExperts == 256 && kHidden == 4096 &&
      kIntermediateHidden == 2048 && kNumTopk == 6 &&
      (kNumMaxTokensPerRank == 4 || kNumMaxTokensPerRank == 8) && BLOCK_M == 8 && BLOCK_N == 256 &&
      BLOCK_K == 128 && kNumStages == 6 && kNumExpertsPerWave == 16 && kNumThreads == 384 &&
      kNumDispatchThreads == 64 && kNumEpilogueThreads == 256 && kNumEpilogueWarps == 8 &&
      kNumDecodeThreads == 0 && kSwapABRequested && kUseRSOperand && kSingleActiveDispatchWarp &&
      kUseMode2RowDecoder && kUseInterleavedScheduler && !kInKernelWeightCopy &&
      kActivationClamp == 10.0f && kFastMath;
  constexpr bool kLocalCombineStripe8 =
      (kWeightTileBytes == 8448 && kNumMaxTokensPerRank <= 2) || kM4M8Stripe8ReturnLocalJoin;
  // Generalize single-CTA token ownership to all small-batch cross-node shapes
  // (M <= kNumSMs): spreads combine across M SMs and eliminates the 78-SM
  // grid_sync inside `remote_wait_return`.
  constexpr bool kCtaPerTokenCombine =
      kLocalCombineStripe8 || (kNumRemoteNodes > 0 && kNumMaxTokensPerRank <= kNumSMs);

#if defined(FI_MEGAMOE_HPC_TP_PARTIALS)
  FI_MEGAMOE_STATIC_ASSERT(kNumRanks == 16 && kNumNodes == 2 && kNumLocalRanks == 8,
                           "TP partials need two DP nodes of eight TP ranks");
#include <flashinfer/megamoe/detail/hpc_tp_combine.inl>
#else
#include <flashinfer/megamoe/detail/remote_combine.inl>
  // This node's slots first, then the rows that came back (the mirror duty ran
  // on the dispatch warps during the GEMM).

// These are function fragments: sizing declarations must precede the combine body.
// clang-format off
#define FI_MEGAMOE_COMBINE_WITH_REMOTE_NODES 1
#define FI_MEGAMOE_COMBINE_CTA_PER_TOKEN 1
#include <flashinfer/megamoe/detail/combine_config.inl>
#include <flashinfer/megamoe/detail/combine.inl>
#undef FI_MEGAMOE_COMBINE_CTA_PER_TOKEN
#undef FI_MEGAMOE_COMBINE_WITH_REMOTE_NODES
  // clang-format on
  remote_wait_return();
  remote_add_returns();
#endif
}
#else
if (blockIdx.x == 0 and threadIdx.x == 0)
  FI_MEGAMOE_DEVICE_ASSERT(false and "This kernel only supports sm_90");
#endif
