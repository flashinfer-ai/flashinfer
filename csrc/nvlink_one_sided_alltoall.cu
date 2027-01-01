/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// TVM-FFI bindings of the NVLink one-sided MoE all-to-all used by
// flashinfer.moe_ep.NVLinkOneSidedAlltoAll. Collective steps (workspace
// barriers and the CFT logical-endpoint exchange) are driven from Python over
// the EP group's communicator; these ops only touch local state. Dispatch and
// combine run the fence kernels or the sentinel kernels
// (flashinfer/comm/moe_alltoall_sentinel.cuh). The moe_a2a_cft_* ops bind CFT
// logical endpoints to the workspace.

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tuple.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

#include "flashinfer/comm/moe_alltoall_sentinel.cuh"
#include "flashinfer/comm/moe_alltoall_sentinel_fused.cuh"
#include "tensorrt_llm/common/tllmDataType.h"
#include "tensorrt_llm/kernels/moe/communication/moeAlltoAllCftManager.h"
#include "tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.h"
#include "tensorrt_llm/thop/moe/communication/moeAlltoAllMeta.h"
#include "tvm_ffi_utils.h"

using tvm::ffi::Array;
using tvm::ffi::Optional;
using tvm::ffi::String;
using tvm::ffi::Tensor;
using tvm::ffi::TensorView;
using tvm::ffi::Tuple;

namespace {

namespace tl = tensorrt_llm::kernels::moe_comm;
namespace meta = tensorrt_llm::torch_ext::moe_comm;
namespace sentinel = flashinfer::moe_alltoall_sentinel;

constexpr size_t kCachelineAlignment = 128;
constexpr int64_t kMaxTimeoutSec = 24 * 60 * 60;

inline size_t alignOffset(size_t offset, size_t alignment) {
  return (offset + alignment - 1) & ~(alignment - 1);
}

int64_t timeoutCycles(int64_t timeoutSec) {
  TVM_FFI_ICHECK(timeoutSec > 0 && timeoutSec <= kMaxTimeoutSec)
      << "MoE all-to-all timeout must be in 1.." << kMaxTimeoutSec << " seconds";
  return timeoutSec * tl::kAssumedClockHz;
}

meta::MoeA2AWorkspaceLayout readWorkspaceLayout(TensorView metainfo) {
  CHECK_CPU(metainfo);
  CHECK_CONTIGUOUS(metainfo);
  CHECK_INPUT_TYPE(metainfo, dl_int64);
  TVM_FFI_ICHECK(metainfo.ndim() == 1 && metainfo.size(0) == meta::NUM_METAINFO_FIELDS)
      << "metainfo must contain the complete MoE A2A workspace layout";
  meta::MoeA2AWorkspaceLayout layout{};
  auto const* src = static_cast<int64_t const*>(metainfo.data_ptr());
  std::copy(src, src + meta::NUM_METAINFO_FIELDS, layout.begin());
  return layout;
}

uint8_t* rankWorkspacePtr(TensorView workspace, int64_t epRank) {
  return static_cast<uint8_t*>(workspace.data_ptr()) + epRank * workspace.stride(0);
}

inline bool hasActiveRankMask(Optional<TensorView> const& maskTensor) {
  return maskTensor.has_value();
}

// Resolve a provided rank-mask tensor into a fixed-width uint64 array. On failure
// (wrong dtype / device / shape), throw at the Python op boundary rather than launch.
inline void resolveActiveRankMask(Optional<TensorView> const& maskTensor, int64_t epRank,
                                  uint64_t (&out)[tl::kRankMaskWords]) {
  TVM_FFI_ICHECK(epRank >= 0 && epRank < tl::kMaxRanks)
      << "epRank must be in the range [0, " << tl::kMaxRanks << ") for active_rank_mask";
  TVM_FFI_ICHECK(hasActiveRankMask(maskTensor)) << "active_rank_mask must be defined";
  TensorView const& t = maskTensor.value();
  CHECK_CPU(t);
  CHECK_CONTIGUOUS(t);
  CHECK_INPUT_TYPE(t, dl_uint64);
  TVM_FFI_ICHECK_EQ(t.ndim(), 1) << "active_rank_mask must be a 1D tensor";
  TVM_FFI_ICHECK_EQ(t.size(0), tl::kRankMaskWords)
      << "active_rank_mask must have exactly " << tl::kRankMaskWords << " uint64 elements";
  auto const* src = static_cast<uint64_t const*>(t.data_ptr());
  for (int w = 0; w < tl::kRankMaskWords; ++w) {
    out[w] = src[w];
  }
  // Local rank's bit must be set; otherwise the kernel would be running on a "dead" rank.
  TVM_FFI_ICHECK((out[epRank >> 6] >> (epRank & 63)) & 1ULL)
      << "active_rank_mask must mark the local ep_rank (" << epRank << ") as active";
}

void resolveRankMask(bool enableRankMask, Optional<TensorView> const& activeRankMask,
                     int64_t epRank, bool& enabledOut, uint64_t (&maskOut)[tl::kRankMaskWords]) {
  enabledOut = enableRankMask;
  if (enableRankMask) {
    resolveActiveRankMask(activeRankMask, epRank, maskOut);
  } else {
    TVM_FFI_ICHECK(!hasActiveRankMask(activeRankMask))
        << "active_rank_mask requires enable_rank_mask=True";
  }
}

// ============================================================================
// Workspace layout
// ============================================================================

// Bytes of one row of a sentinel payload format: the payload (landing and receive rows), its
// scales as received, and its scales on the wire (MXFP8 scale bytes travel as 16-bit lanes).
struct SentinelRowBytes {
  int64_t payload;
  int64_t scale;
  int64_t wireScale;
};

SentinelRowBytes sentinelRowBytes(int64_t payloadFormat, int64_t hiddenSize) {
  // Row bytes are kernel ints: hidden sizes beyond this bound are rejected, not wrapped.
  TVM_FFI_ICHECK(hiddenSize > 0 && hiddenSize <= (1 << 24))
      << "Invalid sentinel hidden size " << hiddenSize;
  switch (payloadFormat) {
    case sentinel::kBf16:
      TVM_FFI_ICHECK(hiddenSize % 8 == 0)
          << "Sentinel BF16 rows need hidden_size % 8 == 0, got " << hiddenSize;
      return {2 * hiddenSize, 0, 0};
    case sentinel::kMxfp8:
      TVM_FFI_ICHECK(hiddenSize % 256 == 0)
          << "Sentinel MXFP8 rows need hidden_size % 256 == 0, got " << hiddenSize;
      return {hiddenSize, hiddenSize / 32, hiddenSize / 16};
    case sentinel::kFp8Block128:
      TVM_FFI_ICHECK(hiddenSize % 512 == 0)
          << "Sentinel FP8 block-128 rows need hidden_size % 512 == 0, got " << hiddenSize;
      return {hiddenSize, hiddenSize / 32, hiddenSize / 32};
    case sentinel::kNvfp4:
      TVM_FFI_ICHECK(hiddenSize % 256 == 0)
          << "Sentinel NVFP4 rows need hidden_size % 256 == 0, got " << hiddenSize;
      return {hiddenSize / 2, hiddenSize / 16, hiddenSize / 16};
    default:
      TVM_FFI_LOG_AND_THROW(ValueError) << "Unknown sentinel payload format " << payloadFormat;
  }
  return {};
}

// Dispatch blocks per token slot: one per kNumThreads 16-byte vectors of the wire row.
int64_t sentinelDispatchBlocksPerToken(SentinelRowBytes const& row) {
  int64_t const vectors = (row.payload + row.wireScale) / 16;
  return (vectors + sentinel::kNumThreads - 1) / sentinel::kNumThreads;
}

// Sentinel workspace bytes per (source rank, token) row, alignment padding aside: what the
// sentinel token capacity multiplies. Landing rows of the payload, the wire scales, the weights
// and two expert-id sets, a combine landing row, and the payload, scale, expert-id and weight
// receive rows.
int64_t sentinelBytesPerRow(int64_t topK, SentinelRowBytes const& row, int64_t hiddenSize) {
  int64_t const topkRowBytes = 16 * sentinel::topk_row_vectors(topK);
  int64_t const landing = row.payload + row.wireScale + 3 * topkRowBytes;
  int64_t const recv = row.payload + row.scale + 2 * topK * static_cast<int64_t>(sizeof(int32_t));
  return landing + 2 * hiddenSize + recv;
}

// The sentinel round state: int32 words (RoundStateWord) on their own cache line, then the uint64
// receive-source mask of every token slot.
constexpr int64_t kSentinelSourceMaskOffset = kCachelineAlignment;

// The layout of one rank's workspace slice. Fence regions come first, in the order of the
// metainfo indices; the sentinel regions follow when sentinelMaxNumTokens > 0, each on a
// kWorkspaceAlignment boundary. Payload capacities are padded so the following regions stay
// aligned.
meta::MoeA2AWorkspaceLayout calculateWorkspaceLayout(
    int64_t epSize, int64_t maxNumTokens, int64_t topK, int64_t dispatchBytes,
    int64_t combineInputBytes, int64_t eplbStatsNumExperts, int64_t sentinelMaxNumTokens,
    int64_t sentinelPayloadFormat, int64_t sentinelHiddenSize) {
  using namespace meta;
  TVM_FFI_ICHECK(epSize > 0 && epSize <= tl::kMaxRanks) << "Invalid EP size: " << epSize;
  TVM_FFI_ICHECK(maxNumTokens > 0 && maxNumTokens <= std::numeric_limits<int32_t>::max())
      << "Invalid allocation-time token capacity: " << maxNumTokens;
  TVM_FFI_ICHECK(topK > 0 && topK <= tl::kMaxTopK) << "Invalid top_k: " << topK;
  TVM_FFI_ICHECK(eplbStatsNumExperts >= 0 &&
                 eplbStatsNumExperts <= std::numeric_limits<int32_t>::max())
      << "Invalid EPLB expert capacity: " << eplbStatsNumExperts;
  TVM_FFI_ICHECK(dispatchBytes > 0 && combineInputBytes > 0)
      << "Dispatch and combine input payload capacities must be positive";
  TVM_FFI_ICHECK(sentinelMaxNumTokens >= 0 && sentinelMaxNumTokens <= maxNumTokens)
      << "Sentinel token capacity must be in [0, max_num_tokens], got " << sentinelMaxNumTokens;

  auto aligned = [](int64_t bytes) {
    TVM_FFI_ICHECK(bytes >= 0 && bytes <= std::numeric_limits<int64_t>::max() - kWorkspaceAlignment)
        << "Invalid workspace region capacity: " << bytes;
    return static_cast<int64_t>(alignOffset(bytes, kWorkspaceAlignment));
  };
  MoeA2AWorkspaceLayout layout{};
  int64_t offset = 0;
  auto reserve = [&](MoeA2AMetaInfoIndex index, int64_t bytes,
                     int64_t alignment = sizeof(int32_t)) {
    TVM_FFI_ICHECK(offset <= std::numeric_limits<int64_t>::max() - alignment)
        << "Workspace layout alignment overflows int64";
    offset = static_cast<int64_t>(alignOffset(offset, alignment));
    TVM_FFI_ICHECK(bytes >= 0 && bytes <= std::numeric_limits<int64_t>::max() - offset)
        << "Workspace layout size overflows int64";
    layout[index] = offset;
    offset += bytes;
  };
  int64_t const rankCountsBytes = epSize * sizeof(int32_t);

  // Fence protocol. Dispatch writes the counters and routes; combine reuses the completed routes
  // and pulls from the peers' combine input.
  reserve(FLAG_VAL_OFFSET_INDEX, sizeof(uint32_t));
  reserve(LOCAL_TOKEN_COUNTER_OFFSET_INDEX, sizeof(int32_t));
  reserve(SEND_COUNTERS_OFFSET_INDEX, rankCountsBytes);
  reserve(RECV_COUNTERS_OFFSET_INDEX, 2 * rankCountsBytes);
  reserve(DISPATCH_COMPLETION_FLAGS_OFFSET_INDEX, rankCountsBytes, kCachelineAlignment);
  reserve(TOPK_TARGET_RANKS_OFFSET_INDEX, maxNumTokens * topK * sizeof(int32_t),
          kCachelineAlignment);
  reserve(TOPK_TARGET_INDICES_OFFSET_INDEX, maxNumTokens * topK * sizeof(int32_t),
          kCachelineAlignment);
  reserve(EPLB_GATHERED_STATS_OFFSET_INDEX, epSize * eplbStatsNumExperts * sizeof(int32_t),
          kCachelineAlignment);
  layout[DISPATCH_PAYLOAD_SIZE_INDEX] = aligned(dispatchBytes);
  reserve(DISPATCH_PAYLOAD_OFFSET_INDEX, layout[DISPATCH_PAYLOAD_SIZE_INDEX], kWorkspaceAlignment);
  reserve(COMBINE_COMPLETION_FLAGS_OFFSET_INDEX, rankCountsBytes, kCachelineAlignment);
  layout[COMBINE_INPUT_SIZE_INDEX] = aligned(combineInputBytes);
  reserve(COMBINE_INPUT_OFFSET_INDEX, layout[COMBINE_INPUT_SIZE_INDEX], kWorkspaceAlignment);

  // Sentinel protocol: every row group holds sentinelMaxNumTokens * epSize rows (source rank,
  // token). The landing row groups follow one another from the payload rows to the combine rows;
  // initSentinelRegions fills the ranges between their offsets.
  if (sentinelMaxNumTokens > 0) {
    TVM_FFI_ICHECK(epSize <= sentinel::kMaxRanks)
        << "The sentinel protocol supports at most " << sentinel::kMaxRanks << " EP ranks";
    TVM_FFI_ICHECK(topK <= sentinel::kMaxTopK)
        << "The sentinel protocol supports top_k <= " << sentinel::kMaxTopK;
    auto const row = sentinelRowBytes(sentinelPayloadFormat, sentinelHiddenSize);
    int64_t const rows = epSize * sentinelMaxNumTokens;
    int64_t const topkRowBytes = 16 * sentinel::topk_row_vectors(topK);
    reserve(SENTINEL_STATE_OFFSET_INDEX,
            kSentinelSourceMaskOffset + sentinelMaxNumTokens * sizeof(uint64_t),
            kWorkspaceAlignment);
    reserve(SENTINEL_PAYLOAD_ROWS_OFFSET_INDEX, aligned(rows * row.payload), kWorkspaceAlignment);
    reserve(SENTINEL_SCALE_ROWS_OFFSET_INDEX, aligned(rows * row.wireScale), kWorkspaceAlignment);
    reserve(SENTINEL_WEIGHT_ROWS_OFFSET_INDEX, aligned(rows * topkRowBytes), kWorkspaceAlignment);
    layout[SENTINEL_ID_ROW_SET_SIZE_INDEX] = aligned(rows * topkRowBytes);
    reserve(SENTINEL_ID_ROWS_OFFSET_INDEX, 2 * layout[SENTINEL_ID_ROW_SET_SIZE_INDEX],
            kWorkspaceAlignment);
    reserve(SENTINEL_COMBINE_ROWS_OFFSET_INDEX, aligned(rows * 2 * sentinelHiddenSize),
            kWorkspaceAlignment);
    reserve(SENTINEL_RECV_PAYLOAD_OFFSET_INDEX, rows * row.payload, kWorkspaceAlignment);
    reserve(SENTINEL_RECV_SCALE_OFFSET_INDEX, rows * row.scale, kCachelineAlignment);
    reserve(SENTINEL_RECV_IDS_OFFSET_INDEX, rows * topK * sizeof(int32_t), kCachelineAlignment);
    reserve(SENTINEL_RECV_WEIGHTS_OFFSET_INDEX, rows * topK * sizeof(uint32_t),
            kCachelineAlignment);
    layout[SENTINEL_MAX_NUM_TOKENS_INDEX] = sentinelMaxNumTokens;
    layout[SENTINEL_PAYLOAD_FORMAT_INDEX] = sentinelPayloadFormat;
    layout[SENTINEL_HIDDEN_SIZE_INDEX] = sentinelHiddenSize;
  }

  layout[EP_SIZE_INDEX] = epSize;
  layout[MAX_NUM_TOKENS_INDEX] = maxNumTokens;
  layout[TOP_K_INDEX] = topK;
  layout[EPLB_STATS_NUM_EXPERTS_INDEX] = eplbStatsNumExperts;
  layout[WORKSPACE_SIZE_INDEX] = static_cast<int64_t>(alignOffset(offset, kWorkspaceAlignment));
  return layout;
}

// The layout `layout`'s configuration fields give: a metainfo tensor is valid only if it equals it.
meta::MoeA2AWorkspaceLayout recalculateWorkspaceLayout(meta::MoeA2AWorkspaceLayout const& layout) {
  using namespace meta;
  return calculateWorkspaceLayout(
      layout[EP_SIZE_INDEX], layout[MAX_NUM_TOKENS_INDEX], layout[TOP_K_INDEX],
      layout[DISPATCH_PAYLOAD_SIZE_INDEX], layout[COMBINE_INPUT_SIZE_INDEX],
      layout[EPLB_STATS_NUM_EXPERTS_INDEX], layout[SENTINEL_MAX_NUM_TOKENS_INDEX],
      layout[SENTINEL_PAYLOAD_FORMAT_INDEX], layout[SENTINEL_HIDDEN_SIZE_INDEX]);
}

// Write the workspace layout into metainfo, a CPU int64 tensor of NUM_METAINFO_FIELDS: sentinel
// regions for steps of at most sentinelMaxNumTokens tokens per rank (none when 0) in
// sentinelPayloadFormat (moe_alltoall_sentinel::PayloadFormat) at sentinelHiddenSize.
void moeA2AGetWorkspaceLayoutOp(int64_t epSize, int64_t maxNumTokens, int64_t topK,
                                int64_t dispatchBytes, int64_t combineInputBytes,
                                int64_t eplbStatsNumExperts, int64_t sentinelMaxNumTokens,
                                int64_t sentinelPayloadFormat, int64_t sentinelHiddenSize,
                                TensorView metainfo) {
  CHECK_CPU(metainfo);
  CHECK_CONTIGUOUS(metainfo);
  CHECK_INPUT_TYPE(metainfo, dl_int64);
  TVM_FFI_ICHECK(metainfo.ndim() == 1 && metainfo.size(0) == meta::NUM_METAINFO_FIELDS)
      << "metainfo must have NUM_METAINFO_FIELDS elements";
  auto const layout = calculateWorkspaceLayout(
      epSize, maxNumTokens, topK, dispatchBytes, combineInputBytes, eplbStatsNumExperts,
      sentinelMaxNumTokens, sentinelPayloadFormat, sentinelHiddenSize);
  std::copy(layout.begin(), layout.end(), static_cast<int64_t*>(metainfo.data_ptr()));
}

// Landing rows of a layout with sentinel regions, as the kernels address them.
sentinel::LandingLayout sentinelLandingLayout(meta::MoeA2AWorkspaceLayout const& layout) {
  using namespace meta;
  sentinel::LandingLayout landing{};
  landing.payload_offset = layout[SENTINEL_PAYLOAD_ROWS_OFFSET_INDEX];
  landing.scale_offset = layout[SENTINEL_SCALE_ROWS_OFFSET_INDEX];
  landing.weights_offset = layout[SENTINEL_WEIGHT_ROWS_OFFSET_INDEX];
  landing.ids_offset = layout[SENTINEL_ID_ROWS_OFFSET_INDEX];
  landing.ids_set_bytes = layout[SENTINEL_ID_ROW_SET_SIZE_INDEX];
  landing.combine_offset = layout[SENTINEL_COMBINE_ROWS_OFFSET_INDEX];
  return landing;
}

// Init sentinel: fill this rank's landing rows with their sentinels, the expert-id rows with
// kIdsSentinel bytes, the others with kDataSentinel bytes. The round state is zero.
void initSentinelRegions(uint8_t* rankWorkspace, meta::MoeA2AWorkspaceLayout const& layout,
                         cudaStream_t stream) {
  using namespace meta;
  auto memset = [&](MoeA2AMetaInfoIndex begin, int value, MoeA2AMetaInfoIndex end) {
    TVM_FFI_ICHECK(cudaMemsetAsync(rankWorkspace + layout[begin], value,
                                   layout[end] - layout[begin], stream) == cudaSuccess)
        << "cudaMemsetAsync failed";
  };
  // Payload, scale and weight rows.
  memset(SENTINEL_PAYLOAD_ROWS_OFFSET_INDEX, 0xFF, SENTINEL_ID_ROWS_OFFSET_INDEX);
  memset(SENTINEL_ID_ROWS_OFFSET_INDEX, 0x88, SENTINEL_COMBINE_ROWS_OFFSET_INDEX);
  memset(SENTINEL_COMBINE_ROWS_OFFSET_INDEX, 0xFF, SENTINEL_RECV_PAYLOAD_OFFSET_INDEX);
}

// Workspace slices with a sentinel dispatch not combined yet. A sentinel combine reads routing
// state only a sentinel dispatch writes, and a sentinel round must end before the next dispatch.
// The ops run on the host in stream order, also while a CUDA graph is captured.
std::mutex g_open_sentinel_rounds_mutex;
std::unordered_set<uint8_t const*> g_open_sentinel_rounds;

void setSentinelRoundOpen(uint8_t const* rankWorkspace, bool open) {
  std::lock_guard<std::mutex> lock(g_open_sentinel_rounds_mutex);
  if (open) {
    g_open_sentinel_rounds.insert(rankWorkspace);
  } else {
    g_open_sentinel_rounds.erase(rankWorkspace);
  }
}

bool isSentinelRoundOpen(uint8_t const* rankWorkspace) {
  std::lock_guard<std::mutex> lock(g_open_sentinel_rounds_mutex);
  return g_open_sentinel_rounds.count(rankWorkspace) != 0;
}

// Row geometry of a sentinel payload format at hiddenSize: (hidden-state row bytes, scale row
// bytes, dispatch blocks per token slot, workspace bytes per (source rank, token) row). Raises for
// an unsupported hidden size.
Array<int64_t> moeA2ASentinelRowBytesOp(int64_t payloadFormat, int64_t hiddenSize, int64_t topK) {
  auto const row = sentinelRowBytes(payloadFormat, hiddenSize);
  Array<int64_t> geometry;
  for (int64_t value : {row.payload, row.scale, sentinelDispatchBlocksPerToken(row),
                        sentinelBytesPerRow(topK, row, hiddenSize)}) {
    geometry.push_back(value);
  }
  return geometry;
}

// Whether this module carries the sentinel kernels for the current device.
bool moeA2ASentinelAvailableOp() { return sentinel::moe_a2a_sentinel_kernels_available(); }

// Reset this rank's control state after allocation and fill its sentinel regions with their
// sentinels. The caller must barrier the EP group before any peer launches against the workspace.
void moeA2AInitializeOp(TensorView workspace, TensorView metainfo, int64_t epRank, int64_t epSize) {
  using namespace meta;
  CHECK_CUDA(workspace);
  CHECK_INPUT_TYPE(workspace, dl_uint8);
  TVM_FFI_ICHECK(workspace.ndim() == 2 && workspace.size(0) == epSize && workspace.stride(1) == 1)
      << "workspace must have shape [ep_size, bytes_per_rank] with contiguous rank slices";
  TVM_FFI_ICHECK(epRank >= 0 && epRank < epSize) << "Invalid EP rank";
  auto const layout = readWorkspaceLayout(metainfo);
  TVM_FFI_ICHECK_EQ(layout[EP_SIZE_INDEX], epSize) << "Workspace layout EP size mismatch";
  TVM_FFI_ICHECK(layout == recalculateWorkspaceLayout(layout))
      << "metainfo must be a layout from moe_a2a_get_workspace_layout";
  TVM_FFI_ICHECK(workspace.size(1) >= layout[WORKSPACE_SIZE_INDEX])
      << "Workspace needs " << layout[WORKSPACE_SIZE_INDEX] << " bytes per rank, got "
      << workspace.size(1);

  auto stream = get_current_stream();
  uint8_t* rankWorkspace = rankWorkspacePtr(workspace, epRank);
  TVM_FFI_ICHECK(cudaMemsetAsync(rankWorkspace, 0, layout[WORKSPACE_SIZE_INDEX], stream) ==
                 cudaSuccess)
      << "cudaMemsetAsync failed";
  TVM_FFI_ICHECK(cudaMemsetAsync(rankWorkspace + layout[RECV_COUNTERS_OFFSET_INDEX], 0xFF,
                                 2 * static_cast<size_t>(epSize) * sizeof(int32_t),
                                 stream) == cudaSuccess)
      << "cudaMemsetAsync failed";
  if (layout[SENTINEL_MAX_NUM_TOKENS_INDEX] > 0) {
    initSentinelRegions(rankWorkspace, layout, stream);
  }
  setSentinelRoundOpen(rankWorkspace, false);
  auto err = cudaStreamSynchronize(stream);
  TVM_FFI_ICHECK(err == cudaSuccess) << "cudaStreamSynchronize failed: " << cudaGetErrorString(err);
}

// ============================================================================
// CFT logical endpoints
// ============================================================================

// One CFT binding per process, released before its backing workspace is freed.
std::unique_ptr<tl::CftLeManager> g_cft_manager;

int64_t moeA2ACftHandleBytesOp() { return static_cast<int64_t>(tl::CftLeManager::handleBytes()); }

// Create this rank's logical endpoint bound to its workspace slice and export it
// into handleOut. Returns false when the driver or device cannot provide one; the
// EP group must then agree to fall back before exchanging endpoints. After
// moe_a2a_cft_release_endpoints, it recreates the endpoints under their previous IDs.
//
// Args:
//   workspaceMemHandle: CUmemGenericAllocationHandle (as int64) backing this rank's slice
//   workspaceSizePerRank: size of the workspace per rank in bytes
//   handleOut: CPU uint8 tensor of moe_a2a_cft_handle_bytes() bytes
bool moeA2ACftCreateEndpointOp(TensorView workspace, int64_t workspaceMemHandle,
                               int64_t workspaceSizePerRank, int64_t epRank, int64_t epSize,
                               TensorView handleOut) {
  CHECK_CUDA(workspace);
  CHECK_INPUT_TYPE(workspace, dl_uint8);
  TVM_FFI_ICHECK_EQ(workspace.ndim(), 2)
      << "workspace must be a 2D tensor of shape [epSize, sizePerRank]";
  TVM_FFI_ICHECK_EQ(workspace.size(0), epSize) << "workspace first dimension must equal epSize";
  TVM_FFI_ICHECK(epSize > 0 && epSize <= tl::kMaxRanks)
      << "epSize must be in the range (0, " << tl::kMaxRanks << "]";
  TVM_FFI_ICHECK(epRank >= 0 && epRank < epSize) << "epRank must be in the range [0, epSize)";
  TVM_FFI_ICHECK(workspaceSizePerRank > 0 && workspaceSizePerRank <= workspace.stride(0))
      << "workspaceSizePerRank must be in the range (0, workspace.stride(0)]";
  CHECK_CPU(handleOut);
  CHECK_CONTIGUOUS(handleOut);
  CHECK_INPUT_TYPE(handleOut, dl_uint8);
  TVM_FFI_ICHECK_EQ(handleOut.numel(), static_cast<int64_t>(tl::CftLeManager::handleBytes()))
      << "handle_out must hold exactly one exported endpoint handle";
  std::unique_ptr<tl::CftLeManager> manager;
  if (g_cft_manager) {
    TVM_FFI_ICHECK(g_cft_manager->getLocalBackingPtr() == 0)
        << "CFT logical endpoints are already bound to a workspace. Only one workspace per "
           "process may bind them.";
    manager = std::move(g_cft_manager);
  } else {
    manager = std::make_unique<tl::CftLeManager>();
    if (!manager->loadApis()) {
      return false;
    }
  }
  int localDevIdx = -1;
  TVM_FFI_ICHECK(cudaGetDevice(&localDevIdx) == cudaSuccess)
      << "cudaGetDevice failed during CFT initialization";
  auto const workspaceRankPtr = reinterpret_cast<CUdeviceptr>(rankWorkspacePtr(workspace, epRank));
  // Keep the manager, and any reserved ID block, for moe_a2a_cft_destroy even when
  // creation fails.
  g_cft_manager = std::move(manager);
  return g_cft_manager->createEndpointExternal(
             localDevIdx, static_cast<CUmemGenericAllocationHandle>(workspaceMemHandle),
             workspaceRankPtr, static_cast<size_t>(workspaceSizePerRank), static_cast<int>(epRank),
             static_cast<int>(epSize)) &&
         g_cft_manager->exportEndpoint(handleOut.data_ptr());
}

// Import every rank's exported endpoint (allHandles: CPU uint8 [epSize, handle bytes],
// ordered by rank). Returns false when an import fails or the endpoints never become ready.
bool moeA2ACftImportEndpointsOp(TensorView workspace, int64_t epRank, TensorView allHandles) {
  CHECK_CPU(allHandles);
  CHECK_CONTIGUOUS(allHandles);
  CHECK_INPUT_TYPE(allHandles, dl_uint8);
  TVM_FFI_ICHECK(g_cft_manager) << "moe_a2a_cft_create_endpoint must succeed first";
  TVM_FFI_ICHECK(g_cft_manager->getLocalBackingPtr() ==
                 reinterpret_cast<CUdeviceptr>(rankWorkspacePtr(workspace, epRank)))
      << "CFT endpoints were created for a different workspace";
  TVM_FFI_ICHECK_EQ(allHandles.numel(),
                    workspace.size(0) * static_cast<int64_t>(tl::CftLeManager::handleBytes()))
      << "all_handles must hold one exported endpoint handle per rank";
  if (!g_cft_manager->importEndpoints(allHandles.data_ptr())) {
    return false;
  }
  auto err = cudaDeviceSynchronize();
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "cudaDeviceSynchronize after CFT initialization failed: " << cudaGetErrorString(err);
  return true;
}

// Fail if the endpoints are bound to another workspace; released endpoints match any.
void checkCftWorkspace(TensorView workspace, int64_t epRank) {
  auto const backingPtr = g_cft_manager->getLocalBackingPtr();
  TVM_FFI_ICHECK(backingPtr == 0 ||
                 backingPtr == reinterpret_cast<CUdeviceptr>(rankWorkspacePtr(workspace, epRank)))
      << "CFT endpoints are bound to a different workspace";
}

// Destroy the endpoints and release their ID block. All ranks must finish using the
// workspace before releasing their local binding.
void moeA2ACftDestroyOp(TensorView workspace, int64_t epRank) {
  if (!g_cft_manager) {
    return;
  }
  checkCftWorkspace(workspace, epRank);
  TVM_FFI_ICHECK(cudaDeviceSynchronize() == cudaSuccess)
      << "CUDA synchronization failed before CFT endpoint release";
  g_cft_manager.reset();
}

// Destroy the endpoints and unbind the workspace memory, keeping the ID block reserved
// so that moe_a2a_cft_create_endpoint recreates the endpoints under the same IDs, e.g.
// after the workspace memory has been released and remapped. All ranks must finish
// using the workspace first.
void moeA2ACftReleaseEndpointsOp(TensorView workspace, int64_t epRank) {
  TVM_FFI_ICHECK(g_cft_manager) << "CFT endpoints are not initialized";
  checkCftWorkspace(workspace, epRank);
  TVM_FFI_ICHECK(cudaDeviceSynchronize() == cudaSuccess)
      << "CUDA synchronization failed before CFT endpoint release";
  g_cft_manager->releaseEndpoints();
}

// Write the logical-endpoint ID of each rank's workspace slice into idsOut (CPU int64
// [epSize]). Kernels that take these IDs as parameters bake them into captured CUDA graphs,
// which stay valid only while the IDs are unchanged.
void moeA2ACftEndpointIdsOp(TensorView workspace, int64_t epRank, TensorView idsOut) {
  CHECK_CPU(idsOut);
  CHECK_CONTIGUOUS(idsOut);
  CHECK_INPUT_TYPE(idsOut, dl_int64);
  TVM_FFI_ICHECK(g_cft_manager && g_cft_manager->isInitialized())
      << "CFT endpoints are not initialized";
  TVM_FFI_ICHECK(g_cft_manager->getLocalBackingPtr() ==
                 reinterpret_cast<CUdeviceptr>(rankWorkspacePtr(workspace, epRank)))
      << "CFT endpoints are bound to a different workspace";
  TVM_FFI_ICHECK_EQ(idsOut.numel(), workspace.size(0))
      << "ids_out must hold one endpoint ID per rank";
  auto const* leIds = g_cft_manager->getAllLeIds();
  auto* out = static_cast<int64_t*>(idsOut.data_ptr());
  for (int64_t r = 0; r < idsOut.numel(); ++r) {
    out[r] = static_cast<int64_t>(leIds[r]);
  }
}

// ============================================================================
// Sentinel protocol: dispatch and combine
// ============================================================================

// Fills every rank's workspace slice and the round state of a sentinel step's kernels; returns
// this rank's slice.
template <typename Params>
uint8_t* setSentinelWorkspace(Params& params, TensorView workspace,
                              meta::MoeA2AWorkspaceLayout const& layout, int64_t epRank,
                              int64_t epSize) {
  using namespace meta;
  TVM_FFI_ICHECK(layout[SENTINEL_MAX_NUM_TOKENS_INDEX] > 0)
      << "Workspace was allocated without sentinel regions";
  uint8_t* rankWorkspace = rankWorkspacePtr(workspace, epRank);
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(rankWorkspace) % kCachelineAlignment == 0)
      << "rankWorkSpacePtr must be " << kCachelineAlignment << "-byte aligned";
  for (int rank = 0; rank < epSize; ++rank) {
    params.rank_workspaces[rank] = rankWorkspacePtr(workspace, rank);
  }
  params.landing = sentinelLandingLayout(layout);
  int64_t const state = layout[SENTINEL_STATE_OFFSET_INDEX];
  params.round_state = reinterpret_cast<int32_t*>(rankWorkspace + state);
  params.recv_source_mask =
      reinterpret_cast<uint64_t*>(rankWorkspace + state + kSentinelSourceMaskOffset);
  // The fence path's routing table: a sentinel round fills and reads it like a fence round.
  params.topk_target_ranks =
      reinterpret_cast<int32_t*>(rankWorkspace + layout[TOPK_TARGET_RANKS_OFFSET_INDEX]);
  params.ep_size = static_cast<int>(epSize);
  params.ep_rank = static_cast<int>(epRank);
  return rankWorkspace;
}

// The active-rank mask of a sentinel step: one word, since it has at most 64 ranks.
uint64_t sentinelActiveRankMask(bool enableRankMask, Optional<TensorView> const& activeRankMask,
                                int64_t epRank) {
  bool enabled = false;
  uint64_t mask[tl::kRankMaskWords] = {~uint64_t{0}, ~uint64_t{0}, ~uint64_t{0}, ~uint64_t{0}};
  resolveRankMask(enableRankMask, activeRankMask, epRank, enabled, mask);
  return mask[0];
}

// A sentinel dispatch. inputPayloads = hidden states, [scales,] expert ids, [weights] (the expert
// ids at expertIdPayloadIndex). Returns their receive buffers, the sentinel receive buffers of the
// layout, as offsets from this rank's workspace slice.
Array<int64_t> sentinelDispatch(TensorView tokenSelectedExperts, Array<Tensor> const& inputPayloads,
                                int64_t expertIdPayloadIndex, TensorView workspace,
                                meta::MoeA2AWorkspaceLayout const& layout,
                                int64_t runtimeMaxTokensPerRank, int64_t epRank, int64_t epSize,
                                int64_t topK, int64_t numExperts, int64_t invalidExpertId,
                                bool enableRankMask, Optional<TensorView> const& activeRankMask,
                                int64_t timeoutSec, bool enablePdl) {
  using namespace meta;
  sentinel::DispatchParams params{};
  uint8_t* rankWorkspace = setSentinelWorkspace(params, workspace, layout, epRank, epSize);
  TVM_FFI_ICHECK(runtimeMaxTokensPerRank <= layout[SENTINEL_MAX_NUM_TOKENS_INDEX])
      << "A sentinel step takes at most " << layout[SENTINEL_MAX_NUM_TOKENS_INDEX]
      << " tokens per rank, got " << runtimeMaxTokensPerRank;
  int64_t const payloadFormat = layout[SENTINEL_PAYLOAD_FORMAT_INDEX];
  auto const row = sentinelRowBytes(payloadFormat, layout[SENTINEL_HIDDEN_SIZE_INDEX]);
  int const numPayloads = static_cast<int>(inputPayloads.size());
  bool const hasScale = payloadFormat != sentinel::kBf16;
  TVM_FFI_ICHECK(expertIdPayloadIndex == (hasScale ? 2 : 1) &&
                 numPayloads >= expertIdPayloadIndex + 1 && numPayloads <= expertIdPayloadIndex + 2)
      << "A sentinel dispatch carries hidden states, " << (hasScale ? "their scales, " : "")
      << "expert ids and optional weights, in this order";
  auto rowBytes = [](Tensor const& t) { return t.size(1) * get_element_size(t); };
  TVM_FFI_ICHECK_EQ(rowBytes(inputPayloads[0]), row.payload)
      << "Hidden states do not match the workspace's sentinel payload format";
  if (hasScale) {
    TVM_FFI_ICHECK_EQ(rowBytes(inputPayloads[1]), row.scale)
        << "Hidden-state scales do not match the workspace's sentinel payload format";
  }
  Tensor const& expertIds = inputPayloads[expertIdPayloadIndex];
  TVM_FFI_ICHECK(expertIds.data_ptr() == tokenSelectedExperts.data_ptr())
      << "The expert-id payload must be token_selected_experts";
  bool const hasWeights = numPayloads == expertIdPayloadIndex + 2;
  if (hasWeights) {
    Tensor const& weights = inputPayloads[expertIdPayloadIndex + 1];
    TVM_FFI_ICHECK(get_element_size(weights) == 4 && weights.size(1) == topK)
        << "Sentinel routing weights must be 4-byte [local_num_tokens, top_k]";
  }
  TVM_FFI_ICHECK(numExperts % epSize == 0)
      << "The sentinel protocol needs num_experts divisible by ep_size";
  TVM_FFI_ICHECK(static_cast<uint32_t>(invalidExpertId) != sentinel::kIdsSentinel)
      << "invalid_expert_id must differ from the expert-id sentinel";

  params.hidden_states = static_cast<uint8_t const*>(inputPayloads[0].data_ptr());
  params.hidden_states_scale =
      hasScale ? static_cast<uint8_t const*>(inputPayloads[1].data_ptr()) : nullptr;
  params.token_selected_experts = static_cast<int32_t const*>(tokenSelectedExperts.data_ptr());
  params.topk_weights =
      hasWeights ? static_cast<uint32_t const*>(inputPayloads[expertIdPayloadIndex + 1].data_ptr())
                 : nullptr;
  Array<int64_t> recvOffsets;
  recvOffsets.push_back(layout[SENTINEL_RECV_PAYLOAD_OFFSET_INDEX]);
  if (hasScale) recvOffsets.push_back(layout[SENTINEL_RECV_SCALE_OFFSET_INDEX]);
  recvOffsets.push_back(layout[SENTINEL_RECV_IDS_OFFSET_INDEX]);
  if (hasWeights) recvOffsets.push_back(layout[SENTINEL_RECV_WEIGHTS_OFFSET_INDEX]);
  params.recv_hidden_states = rankWorkspace + layout[SENTINEL_RECV_PAYLOAD_OFFSET_INDEX];
  params.recv_hidden_states_scale =
      hasScale ? rankWorkspace + layout[SENTINEL_RECV_SCALE_OFFSET_INDEX] : nullptr;
  params.recv_topk_ids =
      reinterpret_cast<int32_t*>(rankWorkspace + layout[SENTINEL_RECV_IDS_OFFSET_INDEX]);
  params.recv_topk_weights =
      hasWeights
          ? reinterpret_cast<uint32_t*>(rankWorkspace + layout[SENTINEL_RECV_WEIGHTS_OFFSET_INDEX])
          : nullptr;
  params.num_experts = static_cast<int>(numExperts);
  params.experts_per_rank = static_cast<int>(numExperts / epSize);
  params.top_k = static_cast<int>(topK);
  params.local_num_tokens = static_cast<int>(tokenSelectedExperts.size(0));
  params.max_tokens_per_rank = static_cast<int>(runtimeMaxTokensPerRank);
  params.has_topk_weights = hasWeights;
  params.mx_scales = payloadFormat == sentinel::kMxfp8;
  params.payload_row_bytes = static_cast<int>(row.payload);
  params.scale_row_bytes = static_cast<int>(row.scale);
  params.wire_scale_row_bytes = static_cast<int>(row.wireScale);
  params.payload_vectors = static_cast<int>(row.payload / 16);
  params.wire_scale_vectors = static_cast<int>(row.wireScale / 16);
  params.blocks_per_token = static_cast<int>(sentinelDispatchBlocksPerToken(row));
  params.invalid_expert_id = static_cast<int32_t>(invalidExpertId);
  params.active_rank_mask = sentinelActiveRankMask(enableRankMask, activeRankMask, epRank);
  params.timeout_cycles = timeoutCycles(timeoutSec);

  int const payloadKind = payloadFormat == sentinel::kBf16    ? sentinel::kKindBf16
                          : payloadFormat == sentinel::kNvfp4 ? sentinel::kKindNvfp4
                                                              : sentinel::kKindFp8;
  sentinel::moe_a2a_sentinel_dispatch_launch(payloadKind, params, enableRankMask, enablePdl,
                                             get_current_stream());
  return recvOffsets;
}

// A sentinel combine of payload [ep_size, runtimeMaxTokensPerRank, hidden_size] bf16 into output.
void sentinelCombine(TensorView payload, int64_t localNumTokens, TensorView workspace,
                     meta::MoeA2AWorkspaceLayout const& layout, int64_t runtimeMaxTokensPerRank,
                     int64_t epRank, int64_t epSize, int64_t topK, bool enableRankMask,
                     Optional<TensorView> const& activeRankMask, TensorView output,
                     int64_t timeoutSec, bool enablePdl) {
  using namespace meta;
  sentinel::CombineParams params{};
  setSentinelWorkspace(params, workspace, layout, epRank, epSize);
  int64_t const hiddenSize = layout[SENTINEL_HIDDEN_SIZE_INDEX];
  TVM_FFI_ICHECK(runtimeMaxTokensPerRank <= layout[SENTINEL_MAX_NUM_TOKENS_INDEX])
      << "A sentinel step takes at most " << layout[SENTINEL_MAX_NUM_TOKENS_INDEX]
      << " tokens per rank";
  TVM_FFI_ICHECK(payload.dtype() == dl_bfloat16) << "A sentinel combine takes bf16 expert outputs";
  TVM_FFI_ICHECK_EQ(payload.size(2), hiddenSize)
      << "A sentinel combine takes rows of the workspace's hidden size";

  params.expert_output = static_cast<uint8_t const*>(payload.data_ptr());
  params.output = static_cast<uint8_t*>(output.data_ptr());
  params.top_k = static_cast<int>(topK);
  params.local_num_tokens = static_cast<int>(localNumTokens);
  params.max_tokens_per_rank = static_cast<int>(runtimeMaxTokensPerRank);
  params.hidden_size = static_cast<int>(hiddenSize);
  params.row_vectors = static_cast<int>(hiddenSize / 8);
  params.blocks_per_token =
      (params.row_vectors + sentinel::kNumThreads - 1) / sentinel::kNumThreads;
  params.active_rank_mask = sentinelActiveRankMask(enableRankMask, activeRankMask, epRank);
  params.timeout_cycles = timeoutCycles(timeoutSec);

  sentinel::moe_a2a_sentinel_combine_launch(params, enableRankMask, enablePdl,
                                            get_current_stream());
}

// MoE All-to-All Dispatch Operation
// Dispatches tokens and their payloads to the ranks that own their experts.
//
// Inputs:
//   - tokenSelectedExperts: [local_num_tokens, top_k] int32 expert indices
//   - inputPayloads: tensors of shape [local_num_tokens, elements_per_token] to dispatch
//   - workspace: [ep_size, size_per_rank] uint8 symmetric workspace
//   - metainfo: CPU int64 workspace layout from moe_a2a_get_workspace_layout
//   - runtimeMaxTokensPerRank: maximum local batch over the EP group for this round
//   - expertIdPayloadIndex: index of the int32 expert-id payload whose padding rows the sentinel
//     path fills with invalidTokenExpertId, or -1; the fence path leaves sanitization to the
//     caller (moe_a2a_sanitize_expert_ids)
//   - useSentinel: run the sentinel protocol; the payloads must be the hidden states, their
//     scales (quantized formats), the expert ids and optionally the weights, in the workspace's
//     sentinel payload format. Received rows are then (source rank, token), not compacted, in
//     the layout's sentinel receive buffers.
//
// Returns (recv_offsets, combine_payload_offset, eplb_gathered_stats_offset), all byte
// offsets from this rank's workspace base. recv_offsets[i] addresses payload i's
// [ep_size, runtimeMaxTokensPerRank, elements_per_token] receive buffer;
// eplb_gathered_stats_offset is -1 when eplbLocalStats is not given.
//
// Note: token_selected_experts is used for routing but is NOT automatically included as a
// payload. To dispatch it, include it explicitly in inputPayloads.
Tuple<Array<int64_t>, int64_t, int64_t> moeA2ADispatchOp(
    TensorView tokenSelectedExperts, Array<Tensor> inputPayloads, TensorView workspace,
    TensorView metainfo, int64_t runtimeMaxTokensPerRank, int64_t epRank, int64_t epSize,
    int64_t topK, int64_t numExperts, Optional<TensorView> eplbLocalStats,
    int64_t expertIdPayloadIndex, int64_t invalidTokenExpertId, bool useSentinel,
    bool enableRankMask, Optional<TensorView> activeRankMask, int64_t timeoutSec, bool enablePdl) {
  using namespace meta;

  // Validate inputs
  CHECK_INPUT(tokenSelectedExperts);
  CHECK_INPUT_TYPE(tokenSelectedExperts, dl_int32);
  TVM_FFI_ICHECK_EQ(tokenSelectedExperts.ndim(), 2) << "tokenSelectedExperts must be a 2D tensor";
  TVM_FFI_ICHECK_EQ(tokenSelectedExperts.size(1), topK)
      << "tokenSelectedExperts must have topK columns";

  auto const offsets = readWorkspaceLayout(metainfo);
  TVM_FFI_ICHECK(!useSentinel || offsets[SENTINEL_MAX_NUM_TOKENS_INDEX] > 0)
      << "Workspace was allocated without sentinel regions";
  TVM_FFI_ICHECK(!isSentinelRoundOpen(rankWorkspacePtr(workspace, epRank)))
      << "A sentinel dispatch must be followed by its sentinel combine before the next dispatch";

  int64_t const localNumTokens = tokenSelectedExperts.size(0);
  int const numPayloads = static_cast<int>(inputPayloads.size());
  TVM_FFI_ICHECK(runtimeMaxTokensPerRank > 0) << "runtimeMaxTokensPerRank must be positive";
  TVM_FFI_ICHECK(runtimeMaxTokensPerRank <= offsets[MAX_NUM_TOKENS_INDEX])
      << "runtimeMaxTokensPerRank exceeds the allocation-time token capacity";
  TVM_FFI_ICHECK(epSize > 0 && epSize <= tl::kMaxRanks)
      << "epSize must be in the range (0, " << tl::kMaxRanks << "]";
  TVM_FFI_ICHECK(epRank >= 0 && epRank < epSize) << "epRank must be in the range [0, epSize)";
  TVM_FFI_ICHECK(topK > 0 && topK <= tl::kMaxTopK) << "topK must be in the range (0, kMaxTopK]";
  TVM_FFI_ICHECK(numPayloads > 0) << "inputPayloads must not be empty";
  TVM_FFI_ICHECK(numPayloads <= tl::kMaxPayloads) << "Too many input payloads";
  TVM_FFI_ICHECK(numExperts >= epSize) << "numExperts must be greater than or equal to epSize";
  // numExperts does not need to be divisible by epSize: the kernel performs
  // ceil/floor contiguous partitioning so ranks [0, numExperts % epSize)
  // own (numExperts / epSize + 1) experts and the rest own (numExperts / epSize).

  bool const enableEplb = eplbLocalStats.has_value();
  int64_t eplbStatsNumExperts = 0;
  if (enableEplb) {
    TensorView const& stats = eplbLocalStats.value();
    CHECK_INPUT(stats);
    CHECK_INPUT_TYPE(stats, dl_int32);
    TVM_FFI_ICHECK_EQ(stats.ndim(), 1) << "eplb_local_stats must be a 1D tensor";
    eplbStatsNumExperts = stats.size(0);
    TVM_FFI_ICHECK(eplbStatsNumExperts > 0) << "eplb_local_stats must not be empty";
    TVM_FFI_ICHECK(eplbStatsNumExperts <= numExperts)
        << "eplb_local_stats size must be <= numExperts (slots)";
  }

  // Record the cacheline aligned start offset for each payload's recv buffer.
  // 1. We assume the base workspace ptr of each rank is aligned (checked in this OP)
  // 2. offsets[DISPATCH_PAYLOAD_OFFSET_INDEX] is aligned (fixed by the workspace layout)
  // 3. We align the currentOffset during update.
  // In this way, it is guaranteed that the recv buffer is (over-)aligned, sufficient for 128bit
  // vectorized ld/st.
  // A sentinel step receives into the sentinel receive buffers instead (see sentinelDispatch).
  std::vector<int> payloadElementSizes;
  std::vector<int> payloadElementsPerToken;
  std::vector<size_t> payloadRecvBufferOffsets;
  int64_t const recvRegionOffset = offsets[DISPATCH_PAYLOAD_OFFSET_INDEX];
  int64_t const recvRegionSize = offsets[DISPATCH_PAYLOAD_SIZE_INDEX];
  size_t currentOffset = static_cast<size_t>(recvRegionOffset);
  for (Tensor const& payload : inputPayloads) {
    CHECK_INPUT(payload);
    CHECK_DEVICE(payload, tokenSelectedExperts);
    TVM_FFI_ICHECK_EQ(payload.ndim(), 2) << "payload must be a 2D tensor";
    TVM_FFI_ICHECK_EQ(payload.size(0), localNumTokens)
        << "payload must have the same first dimension as tokenSelectedExperts";
    // Unlike recv buffer for payloads, payload itself is not allocated by us and we cannot
    // control its alignment. We only make sure the payload start offset is 16-byte aligned,
    // while the actual vectorized ld/st width is dynamically determined based on bytes per
    // token of this payload.
    TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(payload.data_ptr()) % 16 == 0)
        << "payload must be 16-byte aligned";

    int const elementsPerToken = static_cast<int>(payload.size(1));
    int const elementSize = static_cast<int>(get_element_size(payload));
    // Each payload buffer stores data from ALL ranks
    int64_t const bytesPerPayload =
        epSize * runtimeMaxTokensPerRank * elementsPerToken * elementSize;

    payloadElementSizes.push_back(elementSize);
    payloadElementsPerToken.push_back(elementsPerToken);
    payloadRecvBufferOffsets.push_back(currentOffset);

    // Update offset and align to cacheline boundary for the next payload recv buffer.
    currentOffset = alignOffset(currentOffset + bytesPerPayload, kCachelineAlignment);
  }

  bool const sanitizeExpertIds = expertIdPayloadIndex >= 0;
  if (sanitizeExpertIds) {
    TVM_FFI_ICHECK(expertIdPayloadIndex < numPayloads) << "expert_id_payload_index out of range";
    Tensor const& expertIdPayload = inputPayloads[expertIdPayloadIndex];
    CHECK_INPUT_TYPE(expertIdPayload, dl_int32);
    TVM_FFI_ICHECK_EQ(expertIdPayload.size(1), topK) << "expert-id payload must have topK columns";
  }

  CHECK_CUDA(workspace);
  CHECK_INPUT_TYPE(workspace, dl_uint8);
  // Don't check contiguous - MnnvlMemory creates strided tensors for multi-GPU
  TVM_FFI_ICHECK_EQ(workspace.ndim(), 2)
      << "workspace must be a 2D tensor of shape [epSize, sizePerRank]";
  TVM_FFI_ICHECK_EQ(workspace.size(0), epSize) << "workspace first dimension must equal epSize";
  TVM_FFI_ICHECK(epSize == offsets[EP_SIZE_INDEX] && topK == offsets[TOP_K_INDEX])
      << "Dispatch EP size/top_k differs from its workspace layout";
  TVM_FFI_ICHECK(localNumTokens <= runtimeMaxTokensPerRank)
      << "Local token count exceeds the runtime capacity";
  TVM_FFI_ICHECK(eplbStatsNumExperts <= offsets[EPLB_STATS_NUM_EXPERTS_INDEX])
      << "EPLB statistics exceed their workspace capacity";
  TVM_FFI_ICHECK(workspace.size(1) >= offsets[WORKSPACE_SIZE_INDEX])
      << "Workspace is smaller than its layout";

  if (useSentinel) {
    TVM_FFI_ICHECK(!enableEplb) << "A sentinel dispatch takes no EPLB statistics";
    Array<int64_t> recvOffsets = sentinelDispatch(
        tokenSelectedExperts, inputPayloads, expertIdPayloadIndex, workspace, offsets,
        runtimeMaxTokensPerRank, epRank, epSize, topK, numExperts, invalidTokenExpertId,
        enableRankMask, activeRankMask, timeoutSec, enablePdl);
    setSentinelRoundOpen(rankWorkspacePtr(workspace, epRank), true);
    return Tuple(recvOffsets, static_cast<int64_t>(offsets[COMBINE_INPUT_OFFSET_INDEX]),
                 static_cast<int64_t>(-1));
  }

  TVM_FFI_ICHECK(currentOffset <= static_cast<size_t>(recvRegionOffset + recvRegionSize))
      << "Dispatch payload exceeds its workspace capacity: need "
      << currentOffset - recvRegionOffset << " bytes, capacity " << recvRegionSize;

  // Get base workspace pointer
  uint8_t* workspacePtr = static_cast<uint8_t*>(workspace.data_ptr());
  uint8_t* rankWorkSpacePtr = rankWorkspacePtr(workspace, epRank);
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(rankWorkSpacePtr) % kCachelineAlignment == 0)
      << "rankWorkSpacePtr must be " << kCachelineAlignment << "-byte aligned";

  // Setup dispatch parameters
  tl::MoeA2ADispatchParams params{};
  params.ep_size = static_cast<int>(epSize);
  params.ep_rank = static_cast<int>(epRank);
  params.num_experts = static_cast<int>(numExperts);
  params.local_num_tokens = static_cast<int>(localNumTokens);
  params.max_tokens_per_rank = static_cast<int>(runtimeMaxTokensPerRank);
  params.top_k = static_cast<int>(topK);
  params.enable_eplb = enableEplb;
  params.eplb_stats_num_experts = static_cast<int>(eplbStatsNumExperts);

  params.token_selected_experts = static_cast<int32_t const*>(tokenSelectedExperts.data_ptr());

  params.num_payloads = numPayloads;
  for (int i = 0; i < numPayloads; i++) {
    params.payloads[i].src_data = inputPayloads[i].data_ptr();
    params.payloads[i].element_size = payloadElementSizes[i];
    params.payloads[i].elements_per_token = payloadElementsPerToken[i];
  }

  params.flag_val = reinterpret_cast<uint32_t*>(rankWorkSpacePtr + offsets[FLAG_VAL_OFFSET_INDEX]);
  params.local_token_counter =
      reinterpret_cast<int*>(rankWorkSpacePtr + offsets[LOCAL_TOKEN_COUNTER_OFFSET_INDEX]);
  params.send_counters =
      reinterpret_cast<int*>(rankWorkSpacePtr + offsets[SEND_COUNTERS_OFFSET_INDEX]);
  params.topk_target_ranks =
      reinterpret_cast<int*>(rankWorkSpacePtr + offsets[TOPK_TARGET_RANKS_OFFSET_INDEX]);
  params.topk_target_indices =
      reinterpret_cast<int*>(rankWorkSpacePtr + offsets[TOPK_TARGET_INDICES_OFFSET_INDEX]);

  for (int targetRank = 0; targetRank < epSize; targetRank++) {
    uint8_t* targetWorkSpacePtr = workspacePtr + targetRank * workspace.stride(0);

    params.recv_counters[targetRank] =
        reinterpret_cast<int*>(targetWorkSpacePtr + offsets[RECV_COUNTERS_OFFSET_INDEX]);
    params.completion_flags[targetRank] = reinterpret_cast<uint32_t*>(
        targetWorkSpacePtr + offsets[DISPATCH_COMPLETION_FLAGS_OFFSET_INDEX]);
    params.eplb_gathered_stats[targetRank] =
        enableEplb
            ? reinterpret_cast<int*>(targetWorkSpacePtr + offsets[EPLB_GATHERED_STATS_OFFSET_INDEX])
            : nullptr;

    for (int payloadIdx = 0; payloadIdx < numPayloads; payloadIdx++) {
      // Store pointer for current payload using pre-calculated aligned offset
      params.recv_buffers[targetRank][payloadIdx] =
          targetWorkSpacePtr + payloadRecvBufferOffsets[payloadIdx];
    }
  }

  params.eplb_local_stats =
      enableEplb ? static_cast<int32_t const*>(eplbLocalStats.value().data_ptr()) : nullptr;

  // Resolve the optional active-rank mask. Default (no mask) = all bits set, which
  // exactly reproduces the pre-fault-tolerance kernel behavior.
  resolveRankMask(enableRankMask, activeRankMask, epRank, params.enable_rank_mask,
                  params.active_rank_mask);

  params.stream = get_current_stream();
  params.timeout_cycles = timeoutCycles(timeoutSec);
  params.enable_pdl = enablePdl;

  // Prepare for dispatch (zero counters/indices and increment flag_val)
  tl::moe_a2a_prepare_dispatch_launch(params);

  // Launch the dispatch kernel
  tl::moe_a2a_dispatch_launch(params);

  cudaError_t result = cudaGetLastError();
  TVM_FFI_ICHECK(result == cudaSuccess)
      << "moe_a2a_dispatch kernel launch failed: " << cudaGetErrorString(result);

  Array<int64_t> recvOffsets;
  for (size_t offset : payloadRecvBufferOffsets) {
    recvOffsets.push_back(static_cast<int64_t>(offset));
  }
  int64_t const eplbGatheredStatsOffset =
      enableEplb ? offsets[EPLB_GATHERED_STATS_OFFSET_INDEX] : -1;
  return Tuple(recvOffsets, static_cast<int64_t>(offsets[COMBINE_INPUT_OFFSET_INDEX]),
               eplbGatheredStatsOffset);
}

tensorrt_llm::DataType toTllmDataType(DLDataType dtype) {
  if (dtype == dl_float16) {
    return tensorrt_llm::DataType::kHALF;
  }
  if (dtype == dl_bfloat16) {
    return tensorrt_llm::DataType::kBF16;
  }
  if (dtype == dl_float32) {
    return tensorrt_llm::DataType::kFLOAT;
  }
  TVM_FFI_LOG_AND_THROW(TypeError) << "Unsupported data type for payload";
  return tensorrt_llm::DataType::kFLOAT;
}

// MoE All-to-All Combine Operation
// Combine the per-rank expert outputs into the originating tokens' buffers on the local rank.
//
// The payload may be external or a view of the combine input region. Recognize the input
// region by its address; payloadInWorkspace=true additionally requires that zero-copy path.
// Other sources, including dispatch payload views, are staged when needed.
// Fence combine reads from 'combinePayloadOffset'. A sentinel combine (useSentinel, after a
// sentinel dispatch) reads the payload where it is and pushes it.
// output: [local_num_tokens, elements_per_token] in the payload dtype.
void moeA2ACombineOp(TensorView payload, int64_t localNumTokens, TensorView workspace,
                     TensorView metainfo, int64_t runtimeMaxTokensPerRank, int64_t epRank,
                     int64_t epSize, int64_t topK, int64_t combinePayloadOffset,
                     bool payloadInWorkspace, bool useLowPrecision, bool enableRankMask,
                     Optional<TensorView> activeRankMask, TensorView output, int64_t timeoutSec,
                     bool enablePdl, bool useSentinel) {
  using namespace meta;

  // Validate inputs
  CHECK_INPUT(payload);
  TVM_FFI_ICHECK_EQ(payload.ndim(), 3)
      << "payload must be a 3D tensor [ep_size, runtime_max_tokens_per_rank, elements_per_token]";
  TVM_FFI_ICHECK_EQ(payload.size(0), epSize) << "payload first dimension must equal epSize";
  TVM_FFI_ICHECK(runtimeMaxTokensPerRank > 0) << "runtimeMaxTokensPerRank must be positive";
  TVM_FFI_ICHECK_EQ(payload.size(1), runtimeMaxTokensPerRank)
      << "payload second dimension must equal runtimeMaxTokensPerRank";
  // We only make sure the payload start offset is 16-byte aligned, while the actual vectorized
  // ld/st width is dynamically determined based on bytes per token of this payload.
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(payload.data_ptr()) % 16 == 0)
      << "payload must be 16-byte aligned";
  int64_t const elementsPerToken = payload.size(2);
  TVM_FFI_ICHECK(elementsPerToken > 0) << "elementsPerToken must be positive";
  TVM_FFI_ICHECK(epSize > 0 && epSize <= tl::kMaxRanks)
      << "epSize must be in the range (0, " << tl::kMaxRanks << "]";
  TVM_FFI_ICHECK(epRank >= 0 && epRank < epSize) << "epRank must be in the range [0, epSize)";
  TVM_FFI_ICHECK(topK > 0 && topK <= tl::kMaxTopK) << "topK must be in the range (0, kMaxTopK]";
  TVM_FFI_ICHECK(localNumTokens >= 0) << "localNumTokens must be non-negative";

  tensorrt_llm::DataType const nvDtype = toTllmDataType(payload.dtype());
  int64_t const elementSize = get_element_size(payload);

  // Output dtype always matches the payload dtype: low-precision accumulates FP8 back to it.
  CHECK_INPUT(output);
  CHECK_DEVICE(payload, output);
  TVM_FFI_ICHECK(output.dtype() == payload.dtype()) << "output dtype must match the payload dtype";
  TVM_FFI_ICHECK(output.ndim() == 2 && output.size(0) == localNumTokens &&
                 output.size(1) == elementsPerToken)
      << "output must be a [local_num_tokens, elements_per_token] tensor";

  auto const offsets = readWorkspaceLayout(metainfo);

  // Validate workspace and set synchronization pointers
  CHECK_CUDA(workspace);
  CHECK_INPUT_TYPE(workspace, dl_uint8);
  TVM_FFI_ICHECK(workspace.ndim() == 2 && workspace.size(0) == epSize)
      << "workspace must be [ep_size, size_per_rank]";
  uint8_t* workspacePtr = static_cast<uint8_t*>(workspace.data_ptr());
  int64_t const sizePerRank = workspace.size(1);
  uint8_t* rankWorkSpacePtr = rankWorkspacePtr(workspace, epRank);
  TVM_FFI_ICHECK(epSize == offsets[EP_SIZE_INDEX] && topK == offsets[TOP_K_INDEX])
      << "Combine EP size/top_k differs from its workspace layout";
  TVM_FFI_ICHECK(sizePerRank >= offsets[WORKSPACE_SIZE_INDEX])
      << "Workspace is smaller than its layout";
  TVM_FFI_ICHECK(runtimeMaxTokensPerRank <= offsets[MAX_NUM_TOKENS_INDEX])
      << "runtimeMaxTokensPerRank exceeds the allocation-time token capacity";
  TVM_FFI_ICHECK(useSentinel == isSentinelRoundOpen(rankWorkSpacePtr))
      << (useSentinel ? "A sentinel combine needs a sentinel dispatch before it"
                      : "A sentinel dispatch must be followed by a sentinel combine");
  if (useSentinel) {
    TVM_FFI_ICHECK(!useLowPrecision) << "A sentinel combine does not use the FP8 wire format";
    sentinelCombine(payload, localNumTokens, workspace, offsets, runtimeMaxTokensPerRank, epRank,
                    epSize, topK, enableRankMask, activeRankMask, output, timeoutSec, enablePdl);
    setSentinelRoundOpen(rankWorkSpacePtr, false);
    return;
  }
  int64_t const regionSize = offsets[COMBINE_INPUT_SIZE_INDEX];
  TVM_FFI_ICHECK_EQ(combinePayloadOffset, offsets[COMBINE_INPUT_OFFSET_INDEX])
      << "combinePayloadOffset must address the fixed combine source region";
  uint8_t* combinePayloadPtr = rankWorkSpacePtr + combinePayloadOffset;
  // If the caller claims the payload is in the workspace, ensure it really is: a mismatch would
  // otherwise silently fall back to staging and lose the zero-copy path the caller asked for.
  bool const inputIsWorkspace = payload.data_ptr() == combinePayloadPtr;
  TVM_FFI_ICHECK(!payloadInWorkspace || inputIsWorkspace)
      << "payload_in_workspace is true but payload does not address the combine input region";
  int64_t const payloadSize = payload.numel() * elementSize;
  TVM_FFI_ICHECK(payloadSize <= regionSize)
      << "Combine payload exceeds its fixed workspace region: need " << payloadSize
      << " bytes, capacity " << regionSize;

  // Setup combine parameters
  tl::MoeA2ACombineParams params{};
  params.ep_size = static_cast<int>(epSize);
  params.ep_rank = static_cast<int>(epRank);
  params.local_num_tokens = static_cast<int>(localNumTokens);
  params.max_tokens_per_rank = static_cast<int>(runtimeMaxTokensPerRank);
  params.top_k = static_cast<int>(topK);
  params.source_payload = payload.data_ptr();
  params.output_data = output.data_ptr();
  params.elements_per_token = static_cast<int>(elementsPerToken);
  params.dtype = nvDtype;
  params.use_low_precision = useLowPrecision;
  params.source_stride_per_token = static_cast<int>(elementsPerToken * elementSize);
  params.wire_bytes_per_token =
      static_cast<int>(elementsPerToken) * (useLowPrecision ? 1 : static_cast<int>(elementSize));
  params.workspace_stride_per_token = useLowPrecision && !inputIsWorkspace
                                          ? params.wire_bytes_per_token
                                          : params.source_stride_per_token;

  params.flag_val = reinterpret_cast<uint32_t*>(rankWorkSpacePtr + offsets[FLAG_VAL_OFFSET_INDEX]);
  params.topk_target_ranks =
      reinterpret_cast<int*>(rankWorkSpacePtr + offsets[TOPK_TARGET_RANKS_OFFSET_INDEX]);
  params.topk_target_indices =
      reinterpret_cast<int*>(rankWorkSpacePtr + offsets[TOPK_TARGET_INDICES_OFFSET_INDEX]);
  params.recv_counters =
      reinterpret_cast<int*>(rankWorkSpacePtr + offsets[RECV_COUNTERS_OFFSET_INDEX]);

  for (int targetRank = 0; targetRank < epSize; targetRank++) {
    uint8_t* targetWorkspacePtr = workspacePtr + targetRank * workspace.stride(0);
    params.completion_flags[targetRank] = reinterpret_cast<uint32_t*>(
        targetWorkspacePtr + offsets[COMBINE_COMPLETION_FLAGS_OFFSET_INDEX]);
    params.combine_input_buffers[targetRank] = targetWorkspacePtr + combinePayloadOffset;
  }

  // Resolve the optional active-rank mask. Default (no mask) = all bits set.
  resolveRankMask(enableRankMask, activeRankMask, epRank, params.enable_rank_mask,
                  params.active_rank_mask);

  // Resolve the complete payload plan once. Prepare always launches at least one block to
  // advance flag_val, but prepare_num_tokens=0 performs no payload work.
  params.prepare_first_token = 0;
  if (params.use_low_precision) {
    params.prepare_num_tokens = params.ep_size * params.max_tokens_per_rank;
  } else {
    params.prepare_num_tokens = inputIsWorkspace ? 0 : params.ep_size * params.max_tokens_per_rank;
  }
  params.reduce_stride_per_token = params.workspace_stride_per_token;

  params.stream = get_current_stream();
  params.timeout_cycles = timeoutCycles(timeoutSec);
  params.enable_pdl = enablePdl;

  tl::moe_a2a_prepare_combine_launch(params);

  // Launch the combine kernel.
  tl::moe_a2a_combine_launch(params);
  cudaError_t result = cudaGetLastError();
  TVM_FFI_ICHECK(result == cudaSuccess)
      << "moe_a2a_combine kernel launch failed: " << cudaGetErrorString(result);
}

// Fill the expert ids of received padding rows (beyond each source rank's token count)
// with invalidExpertId. expertIds: [ep_size, runtime_max_tokens_per_rank, top_k] int32.
void moeA2ASanitizeExpertIdsOp(TensorView expertIds, TensorView workspace, TensorView metainfo,
                               int64_t epRank, int64_t invalidExpertId, bool enablePdl) {
  using namespace meta;
  CHECK_INPUT(expertIds);
  CHECK_INPUT_TYPE(expertIds, dl_int32);
  TVM_FFI_ICHECK_EQ(expertIds.ndim(), 3)
      << "expert_ids must be [ep_size, runtime_max_tokens_per_rank, top_k]";

  int const epSize = static_cast<int>(expertIds.size(0));
  int const runtimeMaxTokensPerRank = static_cast<int>(expertIds.size(1));
  int const topK = static_cast<int>(expertIds.size(2));

  auto const offsets = readWorkspaceLayout(metainfo);
  CHECK_INPUT_TYPE(workspace, dl_uint8);
  TVM_FFI_ICHECK_EQ(workspace.ndim(), 2);
  uint8_t* rankWorkSpacePtr = rankWorkspacePtr(workspace, epRank);
  auto* recvCounters =
      reinterpret_cast<int*>(rankWorkSpacePtr + offsets[RECV_COUNTERS_OFFSET_INDEX]);
  auto* flagVal = reinterpret_cast<uint32_t*>(rankWorkSpacePtr + offsets[FLAG_VAL_OFFSET_INDEX]);

  tl::moe_a2a_sanitize_expert_ids_launch(static_cast<int32_t*>(expertIds.data_ptr()), recvCounters,
                                         flagVal, static_cast<int32_t>(invalidExpertId), epSize,
                                         runtimeMaxTokensPerRank, topK, get_current_stream(),
                                         enablePdl);
  auto err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "moe_a2a_sanitize_expert_ids launch failed: " << cudaGetErrorString(err);
}

// ============================================================================
// Sentinel protocol: fused direct-land NVFP4 dispatch + fused finalize/combine
// ============================================================================

int64_t tensorNumel(TensorView t) {
  int64_t n = 1;
  for (int i = 0; i < t.ndim(); ++i) n *= t.size(i);
  return n;
}

int64_t moeA2ASentinelFusedDispatchOp(
    TensorView hs, TensorView hsScale, TensorView idsIn, TensorView wIn, TensorView workspace,
    TensorView metainfo, TensorView landingWorkspace, int64_t payOffset, int64_t scaleOffset,
    TensorView recvIds, TensorView recvW, TensorView rearmMask, TensorView scratch,
    Optional<TensorView> sTotal, Optional<TensorView> sE2p, Optional<TensorView> sP2t,
    Optional<TensorView> sW, Optional<TensorView> sNtpe, Optional<TensorView> sCtaBatch,
    Optional<TensorView> sCtaMn, Optional<TensorView> sNne, Optional<TensorView> sList,
    int64_t tileN, int64_t epRank, int64_t tokensPerRank, int64_t numExperts, int64_t localOffset,
    int64_t numLocal, int64_t invalidId, int64_t timeoutSec, bool enablePdl, int64_t routeCtas,
    int64_t threads) {
  using namespace meta;
  auto const layout = readWorkspaceLayout(metainfo);
  TVM_FFI_ICHECK(layout[SENTINEL_MAX_NUM_TOKENS_INDEX] > 0)
      << "Workspace was allocated without sentinel regions";
  TVM_FFI_ICHECK_EQ(layout[SENTINEL_PAYLOAD_FORMAT_INDEX], sentinel::kNvfp4)
      << "Fused NVFP4 sentinel dispatch requires NVFP4 sentinel workspace format";
  TVM_FFI_ICHECK(tokensPerRank > 0 && tokensPerRank <= layout[SENTINEL_MAX_NUM_TOKENS_INDEX])
      << "tokens_per_rank out of sentinel workspace range: " << tokensPerRank;
  TVM_FFI_ICHECK(workspace.ndim() == 2 && landingWorkspace.ndim() == 2 &&
                 workspace.size(0) == landingWorkspace.size(0))
      << "workspace and landing_workspace must be 2D with matching ep_size";
  int64_t const ep = workspace.size(0);
  int64_t const n = idsIn.size(0);
  int64_t const topk = idsIn.size(1);
  int const thr = (threads == 256) ? 256 : 128;
  TVM_FFI_ICHECK(ep == layout[EP_SIZE_INDEX] && topk == layout[TOP_K_INDEX])
      << "Fused dispatch ep_size/top_k differs from workspace layout";
  TVM_FFI_ICHECK(ep > 0 && ep <= sentinel::kMaxRanks && epRank >= 0 && epRank < ep);
  TVM_FFI_ICHECK(topk == 8 || topk == 6 || topk == 4)
      << "Fused NVFP4 sentinel dispatch supports top_k in {4, 6, 8}, got " << topk;
  TVM_FFI_ICHECK(ep * sentinel::topk_row_vectors(static_cast<int>(topk)) <= thr)
      << "ep_size * topk_row_vectors exceeds threads per CTA";
  TVM_FFI_ICHECK(n <= tokensPerRank);
  TVM_FFI_ICHECK(numLocal > 0 && numLocal <= sentinel::kFusedMaxLocalExperts)
      << "num_local_experts=" << numLocal << " exceeds max " << sentinel::kFusedMaxLocalExperts;
  TVM_FFI_ICHECK(tensorNumel(scratch) >= sentinel::kFusedScratchWords &&
                 scratch.dtype() == dl_int32);
  TVM_FFI_ICHECK(routeCtas >= 1 && ep % routeCtas == 0)
      << "route_ctas=" << routeCtas << " must divide ep_size=" << ep;

  uint8_t* const rankWorkspace = rankWorkspacePtr(workspace, epRank);
  TVM_FFI_ICHECK(!isSentinelRoundOpen(rankWorkspace))
      << "A sentinel dispatch must be followed by its combine before the next dispatch";

  int64_t const payloadRowBytes = hs.size(1);
  int64_t const scaleRowBytes = hsScale.size(1);
  TVM_FFI_ICHECK(payloadRowBytes % 16 == 0 && scaleRowBytes % 16 == 0);

  auto const landing = sentinelLandingLayout(layout);
  int64_t const stateOffset = layout[SENTINEL_STATE_OFFSET_INDEX];

  sentinel::FusedDispatchParams p{};
  p.fi_ws0 = static_cast<uint8_t*>(workspace.data_ptr());
  p.fi_stride = workspace.stride(0);
  p.ids_offset = landing.ids_offset;
  p.ids_set_bytes = landing.ids_set_bytes;
  p.weights_offset = landing.weights_offset;
  p.round_state = reinterpret_cast<int32_t*>(rankWorkspace + stateOffset);
  p.recv_source_mask =
      reinterpret_cast<uint64_t*>(rankWorkspace + stateOffset + kSentinelSourceMaskOffset);
  p.topk_target_ranks =
      reinterpret_cast<int32_t*>(rankWorkspace + layout[TOPK_TARGET_RANKS_OFFSET_INDEX]);
  p.fr_ws0 = static_cast<uint8_t*>(landingWorkspace.data_ptr());
  p.fr_stride = landingWorkspace.stride(0);
  p.pay_offset = payOffset;
  p.scale_offset = scaleOffset;
  p.hs = static_cast<uint8_t const*>(hs.data_ptr());
  p.hs_scale = static_cast<uint8_t const*>(hsScale.data_ptr());
  p.ids_in = static_cast<int32_t const*>(idsIn.data_ptr());
  p.w_in = static_cast<uint32_t const*>(wIn.data_ptr());
  p.recv_ids = static_cast<int32_t*>(recvIds.data_ptr());
  p.recv_w = static_cast<uint32_t*>(recvW.data_ptr());
  p.rearm_mask = static_cast<uint64_t*>(rearmMask.data_ptr());
  p.scratch = static_cast<int32_t*>(scratch.data_ptr());

  bool const hasSlot = sTotal.has_value();
  p.has_slot = hasSlot ? 1 : 0;
  p.route_ctas = hasSlot ? static_cast<int>(routeCtas) : 0;
  if (hasSlot) {
    TVM_FFI_ICHECK(sE2p.has_value() && sP2t.has_value() && sW.has_value() && sNtpe.has_value() &&
                   sCtaBatch.has_value() && sCtaMn.has_value() && sNne.has_value() &&
                   sList.has_value());
    TVM_FFI_ICHECK(tileN > 0 && (tileN & (tileN - 1)) == 0)
        << "tile_size must be a power of two, got " << tileN;
    TVM_FFI_ICHECK(tensorNumel(sList.value()) >= 2 * ep * tokensPerRank * topk);
    p.s_total = static_cast<int32_t*>(sTotal.value().data_ptr());
    p.s_e2p = static_cast<int32_t*>(sE2p.value().data_ptr());
    p.s_p2t = static_cast<int32_t*>(sP2t.value().data_ptr());
    p.s_w = static_cast<uint32_t*>(sW.value().data_ptr());
    p.s_ntpe = static_cast<int32_t*>(sNtpe.value().data_ptr());
    p.s_cta_batch = static_cast<int32_t*>(sCtaBatch.value().data_ptr());
    p.s_cta_mn = static_cast<int32_t*>(sCtaMn.value().data_ptr());
    p.s_nne = static_cast<int32_t*>(sNne.value().data_ptr());
    p.s_list = static_cast<int32_t*>(sList.value().data_ptr());
    p.s_p2t_cap = tensorNumel(sP2t.value());
    p.s_cta_cap = std::min(tensorNumel(sCtaBatch.value()), tensorNumel(sCtaMn.value()));
    int tileLog2 = 0;
    while ((int64_t{1} << tileLog2) < tileN) ++tileLog2;
    p.tile_log2 = tileLog2;
    p.p2_expanded = 1;
  }

  p.ep_size = static_cast<int>(ep);
  p.ep_rank = static_cast<int>(epRank);
  p.T = static_cast<int>(tokensPerRank);
  p.n_local_tokens = static_cast<int>(n);
  p.num_experts = static_cast<int>(numExperts);
  p.experts_per_rank = static_cast<int>(numExperts / ep);
  p.local_offset = static_cast<int>(localOffset);
  p.num_local = static_cast<int>(numLocal);
  p.invalid_id = static_cast<int32_t>(invalidId);
  p.payload_row_bytes = static_cast<int>(payloadRowBytes);
  p.scale_row_bytes = static_cast<int>(scaleRowBytes);
  p.payload_vectors = static_cast<int>(payloadRowBytes / 16);
  p.scale_vectors = static_cast<int>(scaleRowBytes / 16);
  p.blocks_per_token = (p.payload_vectors + p.scale_vectors + thr - 1) / thr;
  p.timeout_cycles = timeoutCycles(timeoutSec);

  sentinel::moe_a2a_sentinel_fused_dispatch_launch(p, static_cast<int>(topk), thr, enablePdl,
                                                   get_current_stream());
  setSentinelRoundOpen(rankWorkspace, true);
  return static_cast<int64_t>(layout[COMBINE_INPUT_OFFSET_INDEX]);
}

void moeA2ASentinelFusedDispatchCloseOp(TensorView workspace, TensorView metainfo,
                                        TensorView landingWorkspace, int64_t payOffset,
                                        int64_t scaleOffset, TensorView rearmMask, int64_t epRank,
                                        int64_t tokensPerRank, int64_t topK,
                                        int64_t payloadRowBytes, int64_t scaleRowBytes,
                                        bool rearmOnly, bool enablePdl, int64_t threads) {
  using namespace meta;
  auto const layout = readWorkspaceLayout(metainfo);
  TVM_FFI_ICHECK(layout[SENTINEL_MAX_NUM_TOKENS_INDEX] > 0)
      << "Workspace was allocated without sentinel regions";
  uint8_t* const rankWorkspace = rankWorkspacePtr(workspace, epRank);
  if (!rearmOnly) {
    TVM_FFI_ICHECK(isSentinelRoundOpen(rankWorkspace))
        << "Fused dispatch close requires an open sentinel round";
  }
  auto const landing = sentinelLandingLayout(layout);
  int const thr = (threads == 256) ? 256 : 128;

  sentinel::FusedDispatchCloseParams p{};
  p.fi_ws0 = static_cast<uint8_t*>(workspace.data_ptr());
  p.fi_stride = workspace.stride(0);
  p.ids_offset = landing.ids_offset;
  p.ids_set_bytes = landing.ids_set_bytes;
  p.round_state = reinterpret_cast<int32_t*>(rankWorkspace + layout[SENTINEL_STATE_OFFSET_INDEX]);
  p.fr_ws0 = static_cast<uint8_t*>(landingWorkspace.data_ptr());
  p.fr_stride = landingWorkspace.stride(0);
  p.pay_offset = payOffset;
  p.scale_offset = scaleOffset;
  p.rearm_mask = static_cast<uint64_t const*>(rearmMask.data_ptr());
  p.ep_size = static_cast<int>(workspace.size(0));
  p.ep_rank = static_cast<int>(epRank);
  p.T = static_cast<int>(tokensPerRank);
  p.payload_row_bytes = static_cast<int>(payloadRowBytes);
  p.scale_row_bytes = static_cast<int>(scaleRowBytes);
  p.payload_vectors = static_cast<int>(payloadRowBytes / 16);
  p.scale_vectors = static_cast<int>(scaleRowBytes / 16);

  sentinel::moe_a2a_sentinel_fused_dispatch_close_launch(p, static_cast<int>(topK), thr, rearmOnly,
                                                         enablePdl, get_current_stream());
  if (!rearmOnly) {
    setSentinelRoundOpen(rankWorkspace, false);
  }
}

void moeA2ASentinelFusedFinalizeCombineOp(TensorView rows, TensorView weights, TensorView idx,
                                          TensorView ownOut, TensorView workspace,
                                          TensorView metainfo, TensorView counters,
                                          TensorView output, Optional<TensorView> residual,
                                          int64_t epRank, int64_t epSize, int64_t tokensPerRank,
                                          int64_t localNumTokens, int64_t timeoutSec,
                                          bool enablePdl, int64_t sourceLanes) {
  using namespace meta;
  CHECK_CUDA(rows);
  CHECK_INPUT(idx);
  CHECK_INPUT(weights);
  CHECK_INPUT(ownOut);
  CHECK_INPUT(counters);
  CHECK_INPUT(output);
  TVM_FFI_ICHECK(rows.dtype() == dl_bfloat16 && ownOut.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK(idx.dtype() == dl_int32 && counters.dtype() == dl_int32);
  TVM_FFI_ICHECK(weights.dtype() == dl_float32 || weights.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK(rows.stride(1) == 1) << "permuted_input must be row-major";
  TVM_FFI_ICHECK(sourceLanes == 1 || sourceLanes == 2 || sourceLanes == 4)
      << "source_lanes must be 1, 2, or 4";

  auto const layout = readWorkspaceLayout(metainfo);
  TVM_FFI_ICHECK(layout[SENTINEL_MAX_NUM_TOKENS_INDEX] > 0)
      << "Workspace was allocated without sentinel regions";
  TVM_FFI_ICHECK(workspace.ndim() == 2 && workspace.size(0) == epSize);
  uint8_t* const rankWorkspace = rankWorkspacePtr(workspace, epRank);
  TVM_FFI_ICHECK(isSentinelRoundOpen(rankWorkspace))
      << "Fused sentinel finalize+combine requires an open sentinel round";

  int64_t const H = ownOut.size(1);
  int64_t const topk = idx.size(1);
  TVM_FFI_ICHECK(H == layout[SENTINEL_HIDDEN_SIZE_INDEX] && H % 1024 == 0 && rows.size(1) >= H);
  TVM_FFI_ICHECK(epSize == layout[EP_SIZE_INDEX] && topk == layout[TOP_K_INDEX]);
  TVM_FFI_ICHECK(epSize > 0 && epSize <= sentinel::kMaxRanks && epRank >= 0 && epRank < epSize);
  TVM_FFI_ICHECK(tokensPerRank > 0 && tokensPerRank <= layout[SENTINEL_MAX_NUM_TOKENS_INDEX]);
  TVM_FFI_ICHECK(idx.size(0) == epSize * tokensPerRank && ownOut.size(0) == idx.size(0));
  TVM_FFI_ICHECK(counters.size(0) >= tokensPerRank);
  TVM_FFI_ICHECK(output.dtype() == dl_bfloat16 && output.ndim() == 2 &&
                 output.size(0) == localNumTokens && output.size(1) == H && output.stride(1) == 1 &&
                 output.stride(0) == H)
      << "output must be contiguous [local_num_tokens, hidden_size] bf16";
  TVM_FFI_ICHECK(localNumTokens >= 0 && localNumTokens <= tokensPerRank);

  auto const landing = sentinelLandingLayout(layout);
  int64_t const stateOffset = layout[SENTINEL_STATE_OFFSET_INDEX];

  sentinel::FusedFinalizeCombineParams p{};
  p.rows = static_cast<uint8_t const*>(rows.data_ptr());
  p.row_stride_bytes = rows.stride(0) * 2;
  p.weights = weights.data_ptr();
  p.weights_fp32 = weights.dtype() == dl_float32 ? 1 : 0;
  p.idx = static_cast<int32_t const*>(idx.data_ptr());
  p.own_out = static_cast<uint8_t*>(ownOut.data_ptr());
  p.ws0 = static_cast<uint8_t*>(workspace.data_ptr());
  p.ws_stride = workspace.stride(0);
  p.combine_offset = landing.combine_offset;
  p.recv_source_mask =
      reinterpret_cast<uint64_t*>(rankWorkspace + stateOffset + kSentinelSourceMaskOffset);
  p.counters = static_cast<int32_t*>(counters.data_ptr());
  p.output = static_cast<uint8_t*>(output.data_ptr());
  p.residual = nullptr;
  p.residual_stride_bytes = 0;
  if (residual.has_value()) {
    TensorView const& res = residual.value();
    TVM_FFI_ICHECK(res.dtype() == dl_bfloat16 && res.ndim() == 2 && res.size(0) >= localNumTokens &&
                   res.size(1) == H && res.stride(1) == 1)
        << "residual must be [>= local_num_tokens, hidden_size] bf16 row-major";
    p.residual = static_cast<uint8_t const*>(res.data_ptr());
    p.residual_stride_bytes = res.stride(0) * 2;
  }
  p.my_combine_landing = rankWorkspace + landing.combine_offset;
  p.topk_target_ranks =
      reinterpret_cast<int32_t const*>(rankWorkspace + layout[TOPK_TARGET_RANKS_OFFSET_INDEX]);
  p.round_state = reinterpret_cast<int32_t*>(rankWorkspace + stateOffset);
  p.ep_size = static_cast<int>(epSize);
  p.ep_rank = static_cast<int>(epRank);
  p.T = static_cast<int>(tokensPerRank);
  p.local_num_tokens = static_cast<int>(localNumTokens);
  p.H = static_cast<int>(H);
  p.topk = static_cast<int>(topk);
  p.blocks_per_token = static_cast<int>(H / 1024);
  p.timeout_cycles = timeoutCycles(timeoutSec);

  sentinel::moe_a2a_sentinel_fused_finalize_combine_launch(p, static_cast<int>(sourceLanes),
                                                           enablePdl, get_current_stream());
}

// Expose metainfo indices and kernel limits as (names, values).
Tuple<Array<String>, Array<int64_t>> getMoeA2AMetaInfoIndexPairsOp() {
  Array<String> names;
  Array<int64_t> values;
  for (auto const& pair : meta::getMoeA2AMetaInfoIndexPairs()) {
    names.push_back(pair.first);
    values.push_back(pair.second);
  }
  // Limits of the sentinel protocol and its payload formats.
  std::pair<char const*, int64_t> const sentinelConstants[] = {
      {"MOE_A2A_SENTINEL_MAX_RANKS", sentinel::kMaxRanks},
      {"MOE_A2A_SENTINEL_MAX_TOP_K", sentinel::kMaxTopK},
      {"MOE_A2A_SENTINEL_ID_ROW_SENTINEL", static_cast<int32_t>(sentinel::kIdsSentinel)},
      {"MOE_A2A_SENTINEL_FORMAT_BF16", sentinel::kBf16},
      {"MOE_A2A_SENTINEL_FORMAT_MXFP8", sentinel::kMxfp8},
      {"MOE_A2A_SENTINEL_FORMAT_FP8_BLOCK128", sentinel::kFp8Block128},
      {"MOE_A2A_SENTINEL_FORMAT_NVFP4", sentinel::kNvfp4},
      {"MOE_A2A_SENTINEL_FUSED_MAX_LOCAL_EXPERTS", sentinel::kFusedMaxLocalExperts},
      {"MOE_A2A_SENTINEL_FUSED_SCRATCH_WORDS", sentinel::kFusedScratchWords},
  };
  for (auto const& pair : sentinelConstants) {
    names.push_back(pair.first);
    values.push_back(pair.second);
  }
  return Tuple{names, values};
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_get_workspace_layout, moeA2AGetWorkspaceLayoutOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_sentinel_row_bytes, moeA2ASentinelRowBytesOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_sentinel_available, moeA2ASentinelAvailableOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_initialize, moeA2AInitializeOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_cft_handle_bytes, moeA2ACftHandleBytesOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_cft_create_endpoint, moeA2ACftCreateEndpointOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_cft_import_endpoints, moeA2ACftImportEndpointsOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_cft_destroy, moeA2ACftDestroyOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_cft_release_endpoints, moeA2ACftReleaseEndpointsOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_cft_endpoint_ids, moeA2ACftEndpointIdsOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_dispatch, moeA2ADispatchOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_combine, moeA2ACombineOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_sanitize_expert_ids, moeA2ASanitizeExpertIdsOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_sentinel_fused_dispatch, moeA2ASentinelFusedDispatchOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_sentinel_fused_dispatch_close,
                              moeA2ASentinelFusedDispatchCloseOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_sentinel_fused_finalize_combine,
                              moeA2ASentinelFusedFinalizeCombineOp);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_a2a_get_metainfo_index_pairs, getMoeA2AMetaInfoIndexPairsOp);
