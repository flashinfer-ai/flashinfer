/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <flashinfer/exception.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "flashinfer/fused_moe/da_moe.cuh"
#include "flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/GemmGatedActOptions.h"
#include "flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/trtllm/gen/DtypeDecl.h"
#include "flashinfer/trtllm/fused_moe/DevKernel.h"
#include "flashinfer/trtllm/fused_moe/RoutingKernel.h"
#include "flashinfer/trtllm/fused_moe/runner.h"
#include "nv_internal/tensorrt_llm/kernels/quantization.h"
#include "nv_internal/tensorrt_llm/thop/utils.h"
#include "tvm_ffi_utils.h"

namespace flashinfer {

namespace btg = batchedGemm::trtllm::gen;

using RoutingRunner = tensorrt_llm::kernels::trtllmgen_moe::Routing::Runner;
using tensorrt_llm::kernels::trtllmgen_moe::MoE::ActivationType;
using tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs;
using tensorrt_llm::kernels::trtllmgen_moe::Routing::RoutingMethodType;
using tvm::ffi::Array;
using tvm::ffi::Optional;

enum class RoutingInputMode {
  FromLogits,          // Mode 1: Compute routing from logits
  PackedPrecomputed,   // Mode 2: Pre-computed with packed (score << 16 | id) format
  UnpackedPrecomputed  // Mode 3: Pre-computed with separate topk_ids and topk_weights
};

constexpr int32_t kTrtllmMoeOutputHiddenAlignment = 128;

int32_t round_up_int32(int32_t value, int32_t alignment) {
  auto const rounded = ((static_cast<int64_t>(value) + alignment - 1) / alignment) * alignment;
  TVM_FFI_ICHECK(rounded <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
      << "rounded dimension is too large for int32: " << rounded;
  return static_cast<int32_t>(rounded);
}

int32_t checked_valid_dim(Optional<int64_t> dim, int32_t padded_dim, char const* name) {
  auto const value = dim.value();
  TVM_FFI_ICHECK(value > 0) << name << " must be positive, got " << value;
  TVM_FFI_ICHECK(value <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
      << name << " is too large for int32: " << value;
  TVM_FFI_ICHECK(value <= padded_dim)
      << name << "=" << value << " must be <= padded dimension " << padded_dim;
  return static_cast<int32_t>(value);
}

// Resolves args.hidden_size_output, i.e. GEMM2's N, matching TensorRT-LLM's
// `args.output_hidden_size` (mxFp4BlockScaleMoe.cpp / fp4BlockScaleMoe.cpp):
//
//   output_hidden_size = valid_hidden_size ? roundUp(valid_hidden_size, 128) : hidden_size
//
// With valid dims the FC2 weights are laid out at roundUp(valid_hidden_size, 128), so GEMM2 must be
// that wide no matter how narrow the caller-visible output is; finalize then writes only the first
// valid_hidden_size of those columns into the caller's buffer. Deriving this from
// valid_hidden_size rather than from the output width is what lets the output be exactly
// valid_hidden_size wide (TRT-LLM's contract) instead of the rounded-up width.
//
// Without valid dims this keeps FlashInfer's pre-existing narrow-output behaviour:
// hidden_size_output is the caller output width and finalize truncates the full-width GEMM2 result
// down to it (see gemm2_output_hidden_size(), which keeps GEMM2's N at hidden_size in that case).
//
// `output_hidden_width` is output.size(1); it is 0 for the zero-width placeholder handed down with
// do_finalize=false, in which case there is no finalized output and we fall back to the padded
// hidden size.
int32_t moe_hidden_size_output(int64_t output_hidden_width, int32_t hidden_size,
                               Optional<int64_t> valid_hidden_size) {
  if (valid_hidden_size.has_value()) {
    auto const valid_hidden =
        checked_valid_dim(valid_hidden_size, hidden_size, "valid_hidden_size");
    return round_up_int32(valid_hidden, kTrtllmMoeOutputHiddenAlignment);
  }
  return output_hidden_width > 0 ? static_cast<int32_t>(output_hidden_width) : hidden_size;
}

// Validates the caller's valid_* dims and records them on `args`.
//
// Must run after args.hidden_size / args.intermediate_size are set. It does NOT read or write
// args.hidden_size_output: that is resolved independently by moe_hidden_size_output() from the same
// valid_hidden_size, so the two are order-independent.
//
// The contract matches TensorRT-LLM's (mxFp4BlockScaleMoe.cpp:454, :461): the caller-visible output
// is exactly valid_hidden_size wide while GEMM2 computes roundUp(valid_hidden_size, 128) columns
// into the internal gemm2_output buffer. Because the caller's buffer is only valid_hidden_size
// wide, finalize fills all of it and the columns [valid_hidden_size, roundUp(valid_hidden_size,
// 128)) stay inside the internal buffer -- they can never surface as uninitialized memory to the
// caller.
//
// `output_hidden_width` is output.size(1), or 0 for the do_finalize=false placeholder, which has no
// finalized width to check.
void set_valid_moe_dims(MoERunnerArgs& args, int64_t output_hidden_width,
                        Optional<int64_t> valid_hidden_size,
                        Optional<int64_t> valid_intermediate_size) {
  if (valid_hidden_size.has_value()) {
    auto const valid_hidden =
        checked_valid_dim(valid_hidden_size, args.hidden_size, "valid_hidden_size");
    auto const gemm2_n = round_up_int32(valid_hidden, kTrtllmMoeOutputHiddenAlignment);
    TVM_FFI_ICHECK(gemm2_n <= args.hidden_size)
        << "roundUp(valid_hidden_size, " << kTrtllmMoeOutputHiddenAlignment << ")=" << gemm2_n
        << " must be <= padded hidden_size " << args.hidden_size;
    // Only the finalized output has the valid_hidden_size width. With do_finalize=false the caller
    // receives GEMM2's unfinalized rows, whose width is GEMM2's N -- so constraining the buffer to
    // valid_hidden_size there would reject calls the Python layer deliberately accepts.
    if (args.do_finalize && output_hidden_width > 0) {
      TVM_FFI_ICHECK_EQ(output_hidden_width, static_cast<int64_t>(valid_hidden))
          << "output hidden dimension must equal valid_hidden_size when it is provided, got "
          << output_hidden_width << " vs " << valid_hidden;
    }
    args.valid_hidden_size = valid_hidden;
  }
  if (valid_intermediate_size.has_value()) {
    args.valid_intermediate_size = checked_valid_dim(
        valid_intermediate_size, args.intermediate_size, "valid_intermediate_size");
  }
}

/** Typed storage for one tile of graph-stable routing metadata. */
struct RoutingMetadataBuffers {
  // Stable FFI width.
  // Sync with flashinfer/fused_moe/core.py:TrtllmMoERoutingMetadataSlot.tensors.
  static constexpr int64_t kNumTensors = 9;
  // FFI[0] live padded size.
  // Sync with flashinfer/fused_moe/core.py:TrtllmMoERoutingMetadataSlot.total_num_padded_tokens.
  Tensor total_num_padded_tokens;
  // FFI[1] expanded-to-permuted map.
  // Sync with
  // flashinfer/fused_moe/core.py:TrtllmMoERoutingMetadataSlot.expanded_idx_to_permuted_idx.
  Tensor expanded_idx_to_permuted_idx;
  // FFI[2] permuted-to-token map.
  // Sync with flashinfer/fused_moe/core.py:TrtllmMoERoutingMetadataSlot.permuted_idx_to_token_idx.
  Tensor permuted_idx_to_token_idx;
  // FFI[3] routing weights.
  // Sync with flashinfer/fused_moe/core.py:TrtllmMoERoutingMetadataSlot.expert_weights.
  Tensor expert_weights;
  // FFI[4] histogram scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmMoERoutingMetadataSlot.expert_count_histogram.
  Tensor expert_count_histogram;
  // FFI[5] expert counts.
  // Sync with flashinfer/fused_moe/core.py:TrtllmMoERoutingMetadataSlot.num_tokens_per_expert.
  Tensor num_tokens_per_expert;
  // FFI[6] CTA batch map.
  // Sync with flashinfer/fused_moe/core.py:TrtllmMoERoutingMetadataSlot.cta_idx_xy_to_batch_idx.
  Tensor cta_idx_xy_to_batch_idx;
  // FFI[7] CTA limits.
  // Sync with flashinfer/fused_moe/core.py:TrtllmMoERoutingMetadataSlot.cta_idx_xy_to_mn_limit.
  Tensor cta_idx_xy_to_mn_limit;
  // FFI[8] live CTA count.
  // Sync with flashinfer/fused_moe/core.py:TrtllmMoERoutingMetadataSlot.num_non_exiting_ctas.
  Tensor num_non_exiting_ctas;

  /** Decode one exact stable nine-tensor routing ABI. */
  static RoutingMetadataBuffers from_ffi(Array<Tensor> const& tensors) {
    TVM_FFI_ICHECK_EQ(tensors.size(), kNumTensors)
        << "Routing metadata requires exactly nine tensors.";
    return from_flat_ffi(tensors, 0);
  }

  /** Decode one routing record from a flattened multi-tile FFI array. */
  static RoutingMetadataBuffers from_flat_ffi(Array<Tensor> const& tensors, int64_t offset) {
    TVM_FFI_ICHECK_GE(offset, 0) << "Routing metadata offset must be nonnegative.";
    TVM_FFI_ICHECK_GE(tensors.size(), offset + kNumTensors)
        << "Routing metadata requires nine tensors at the requested offset.";
    return {tensors[offset],     tensors[offset + 1], tensors[offset + 2],
            tensors[offset + 3], tensors[offset + 4], tensors[offset + 5],
            tensors[offset + 6], tensors[offset + 7], tensors[offset + 8]};
  }

  /** Encode one typed routing record in the existing public FFI order. */
  Array<Tensor> to_ffi() const {
    return {total_num_padded_tokens, expanded_idx_to_permuted_idx, permuted_idx_to_token_idx,
            expert_weights,          expert_count_histogram,       num_tokens_per_expert,
            cta_idx_xy_to_batch_idx, cta_idx_xy_to_mn_limit,       num_non_exiting_ctas};
  }

  /** Bind this routing record to a concrete MoE workspace and tile geometry. */
  template <typename Workspace>
  void bind(Workspace& workspace, int64_t tile_tokens_dim) const {
    workspace.total_num_padded_tokens = static_cast<int32_t*>(total_num_padded_tokens.data_ptr());
    workspace.permuted_idx_size = workspace.total_num_padded_tokens;
    workspace.total_max_padded_tokens = static_cast<int32_t>(permuted_idx_to_token_idx.size(0) - 1);
    workspace.ProjUpTileN = static_cast<int32_t>(tile_tokens_dim);
    workspace.expanded_idx_to_permuted_idx =
        static_cast<int32_t*>(expanded_idx_to_permuted_idx.data_ptr());
    workspace.permuted_idx_to_token_idx =
        static_cast<int32_t*>(permuted_idx_to_token_idx.data_ptr());
    workspace.permuted_idx_to_expanded_idx = nullptr;
    workspace.expert_weights = expert_weights.data_ptr();
    workspace.cta_idx_xy_to_batch_idx = static_cast<int32_t*>(cta_idx_xy_to_batch_idx.data_ptr());
    workspace.cta_idx_xy_to_mn_limit = static_cast<int32_t*>(cta_idx_xy_to_mn_limit.data_ptr());
    workspace.num_non_exiting_ctas = static_cast<int32_t*>(num_non_exiting_ctas.data_ptr());
  }
};

/** Typed storage used to canonicalize live routing logits. */
struct CanonicalRoutingBuffers {
  // Stable FFI width.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.tensors.
  static constexpr int64_t kNumTensors = 11;
  // FFI[0] native int16 replay IDs produced by the ordinary router.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.routing_replay_ids.
  Tensor routing_replay_ids;
  // FFI[1] canonical weights.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.expert_weights.
  Tensor expert_weights;
  // FFI[2] conventional packed scratch required by the ordinary router ABI.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.packed_router_scratch.
  Tensor packed_scratch;
  // FFI[3] expert counts.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.scratch.
  Tensor num_tokens_per_expert;
  // FFI[4] padded size.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.scratch.
  Tensor total_num_padded_tokens;
  // FFI[5] expanded-to-permuted map.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.scratch.
  Tensor expanded_idx_to_permuted_idx;
  // FFI[6] permuted-to-token map.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.scratch.
  Tensor permuted_idx_to_token_idx;
  // FFI[7] histogram scratch.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.scratch.
  Tensor expert_count_histogram;
  // FFI[8] CTA batch map.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.scratch.
  Tensor cta_idx_xy_to_batch_idx;
  // FFI[9] CTA limits.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.scratch.
  Tensor cta_idx_xy_to_mn_limit;
  // FFI[10] live CTA count.
  // Sync with flashinfer/fused_moe/core.py:TRTLLMCanonicalRouting.scratch.
  Tensor num_non_exiting_ctas;

  /** Decode the stable canonical-routing FFI tensor order. */
  static CanonicalRoutingBuffers from_ffi(Array<Tensor> const& tensors) {
    TVM_FFI_ICHECK_EQ(tensors.size(), kNumTensors)
        << "Canonical routing requires eleven stable tensors.";
    return {tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5],
            tensors[6], tensors[7], tensors[8], tensors[9], tensors[10]};
  }

  /** Encode canonical-routing storage in its existing public FFI order. */
  Array<Tensor> to_ffi() const {
    return {routing_replay_ids,        expert_weights,          packed_scratch,
            num_tokens_per_expert,     total_num_padded_tokens, expanded_idx_to_permuted_idx,
            permuted_idx_to_token_idx, expert_count_histogram,  cta_idx_xy_to_batch_idx,
            cta_idx_xy_to_mn_limit,    num_non_exiting_ctas};
  }
};

/** Typed graph-stable buffers for the BF16 body ABI. */
struct BF16DABodyBuffers {
  // Stable BF16 FFI width.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  static constexpr int64_t kNumTensors = 4;
  // FFI[0] FC1 output. SiTU owns a 3*I-wide slab: raw FC1 (2*I), then activation (I).
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm1_output;
  // FFI[1] FC2 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm2_output;
  // FFI[2] FC1 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc1;
  // FFI[3] FC2 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc2;

  /** Decode a BF16 body from the public FFI order. */
  static BF16DABodyBuffers from_ffi(Array<Tensor> const& tensors) {
    TVM_FFI_ICHECK_EQ(tensors.size(), kNumTensors)
        << "A BF16 DA body requires four prepared tensors.";
    return {tensors[0], tensors[1], tensors[2], tensors[3]};
  }

  /** Encode a BF16 body in the public FFI order. */
  Array<Tensor> to_ffi() const {
    return {gemm1_output, gemm2_output, workspace_fc1, workspace_fc2};
  }

  static void* activation_ptr(Tensor const& buffer, int32_t intermediateSize) {
    return intermediateSize > 0
               ? static_cast<void*>(static_cast<char*>(buffer.data_ptr()) +
                                    buffer.size(0) * 2 * intermediateSize * sizeof(uint16_t))
               : nullptr;
  }

  /** Bind BF16 body buffers to the BF16 runner workspace ABI. */
  template <typename Workspace>
  void bind(Workspace& workspace, int32_t intermediateSize = 0) const {
    workspace.hidden_states_scale_linear = nullptr;
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = nullptr;
    workspace.activation_output = activation_ptr(gemm1_output, intermediateSize);
    workspace.activation_output_scale = nullptr;
    workspace.permuted_hidden_states =
        intermediateSize > 0
            ? static_cast<void*>(static_cast<char*>(gemm1_output.data_ptr()) +
                                 gemm1_output.size(0) * 3 * intermediateSize * sizeof(uint16_t))
            : nullptr;
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
    workspace.bmm1_workspace = workspace_fc1.data_ptr();
    workspace.bmm2_workspace = workspace_fc2.data_ptr();
  }
};

/** Typed graph-stable buffers for the FP8 per-tensor body ABI. */
struct FP8PerTensorDABodyBuffers {
  // Stable FP8-per-tensor FFI width.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  static constexpr int64_t kNumTensors = 5;
  // FFI[0] FC1 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm1_output;
  // FFI[1] FC1 scale.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm1_output_scale;
  // FFI[2] FC2 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm2_output;
  // FFI[3] FC1 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc1;
  // FFI[4] FC2 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc2;

  /** Decode an FP8 per-tensor body from the public FFI order. */
  static FP8PerTensorDABodyBuffers from_ffi(Array<Tensor> const& tensors) {
    TVM_FFI_ICHECK_EQ(tensors.size(), kNumTensors)
        << "An FP8 per-tensor DA body requires five prepared tensors.";
    return {tensors[0], tensors[1], tensors[2], tensors[3], tensors[4]};
  }

  /** Encode an FP8 per-tensor body in the public FFI order. */
  Array<Tensor> to_ffi() const {
    return {gemm1_output, gemm1_output_scale, gemm2_output, workspace_fc1, workspace_fc2};
  }

  /** Bind FP8 per-tensor buffers to their concrete runner workspace ABI. */
  template <typename Workspace>
  void bind(Workspace& workspace) const {
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = static_cast<float*>(gemm1_output_scale.data_ptr());
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.bmm1_workspace = workspace_fc1.data_ptr();
    workspace.bmm2_workspace = workspace_fc2.data_ptr();
  }
};

/** Typed graph-stable buffers for the DeepSeek FP8 block-scale body ABI. */
struct DeepSeekFP8DABodyBuffers {
  // Stable DeepSeek-FP8 FFI width.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  static constexpr int64_t kNumTensors = 7;
  // FFI[0] FC1 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm1_output;
  // FFI[1] FC1 scale.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm1_output_scale;
  // FFI[2] activation output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor activation_output;
  // FFI[3] activation scale.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor activation_output_scale;
  // FFI[4] FC2 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm2_output;
  // FFI[5] FC1 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc1;
  // FFI[6] FC2 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc2;

  /** Decode a DeepSeek FP8 body from the public FFI order. */
  static DeepSeekFP8DABodyBuffers from_ffi(Array<Tensor> const& tensors) {
    TVM_FFI_ICHECK_EQ(tensors.size(), kNumTensors)
        << "A DeepSeek FP8 DA body requires seven prepared tensors.";
    return {tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5], tensors[6]};
  }

  /** Encode a DeepSeek FP8 body in the public FFI order. */
  Array<Tensor> to_ffi() const {
    return {gemm1_output, gemm1_output_scale, activation_output, activation_output_scale,
            gemm2_output, workspace_fc1,      workspace_fc2};
  }

  /** Bind DeepSeek FP8 buffers to the DeepSeek block-scale runner ABI. */
  template <typename Workspace>
  void bind(Workspace& workspace) const {
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = static_cast<float*>(gemm1_output_scale.data_ptr());
    workspace.activation_output = activation_output.data_ptr();
    workspace.activation_output_scale = static_cast<float*>(activation_output_scale.data_ptr());
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.bmm1_workspace = workspace_fc1.data_ptr();
    workspace.bmm2_workspace = workspace_fc2.data_ptr();
  }
};

/** Typed graph-stable buffers for the MXFP8 block-scale body ABI. */
struct MXFP8DABodyBuffers {
  // Stable MXFP8 FFI width.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  static constexpr int64_t kNumTensors = 5;
  // FFI[0] FC1 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm1_output;
  // FFI[1] FC1 scale.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm1_output_scale;
  // FFI[2] FC2 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm2_output;
  // FFI[3] FC1 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc1;
  // FFI[4] FC2 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc2;

  /** Decode an MXFP8 body from the public FFI order. */
  static MXFP8DABodyBuffers from_ffi(Array<Tensor> const& tensors) {
    TVM_FFI_ICHECK_EQ(tensors.size(), kNumTensors)
        << "An MXFP8 DA body requires five prepared tensors.";
    return {tensors[0], tensors[1], tensors[2], tensors[3], tensors[4]};
  }

  /** Encode an MXFP8 body in the public FFI order. */
  Array<Tensor> to_ffi() const {
    return {gemm1_output, gemm1_output_scale, gemm2_output, workspace_fc1, workspace_fc2};
  }

  /** Bind MXFP8 buffers to the MXFP8 block-scale runner ABI. */
  template <typename Workspace>
  void bind(Workspace& workspace) const {
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = static_cast<float*>(gemm1_output_scale.data_ptr());
    workspace.activation_output = nullptr;
    workspace.activation_output_scale = nullptr;
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.bmm1_workspace = workspace_fc1.data_ptr();
    workspace.bmm2_workspace = workspace_fc2.data_ptr();
  }
};

/** Typed graph-stable buffers for the FP4 body ABI. */
struct FP4DABodyBuffers {
  // Stable FP4 FFI width.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  static constexpr int64_t kNumTensors = 7;
  // FFI[0] FC1 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm1_output;
  // FFI[1] FC1 scale.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm1_output_scale;
  // FFI[2] activation output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor activation_output;
  // FFI[3] FC2 token scales.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor per_token_scales_fc2;
  // FFI[4] FC2 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm2_output;
  // FFI[5] FC1 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc1;
  // FFI[6] FC2 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc2;

  /** Decode an FP4 body from the public FFI order. */
  static FP4DABodyBuffers from_ffi(Array<Tensor> const& tensors) {
    TVM_FFI_ICHECK_EQ(tensors.size(), kNumTensors)
        << "An FP4 DA body requires seven prepared tensors.";
    return {tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5], tensors[6]};
  }

  /** Encode an FP4 body in the public FFI order. */
  Array<Tensor> to_ffi() const {
    return {gemm1_output, gemm1_output_scale, activation_output, per_token_scales_fc2,
            gemm2_output, workspace_fc1,      workspace_fc2};
  }

  /** Bind FP4 buffers and optional live token scales to the FP4 runner ABI. */
  template <typename Workspace>
  void bind(Workspace& workspace, Optional<TensorView> const& per_token_scales) const {
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = gemm1_output_scale.numel() == 0
                                       ? nullptr
                                       : static_cast<float*>(gemm1_output_scale.data_ptr());
    workspace.activation_output =
        activation_output.numel() == 0 ? nullptr : activation_output.data_ptr();
    workspace.activation_output_scale = workspace.gemm1_output_scale;
    workspace.token_scales =
        per_token_scales.has_value() ? per_token_scales.value().data_ptr() : nullptr;
    workspace.token_scales_fc2 =
        per_token_scales_fc2.numel() == 0 ? nullptr : per_token_scales_fc2.data_ptr();
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
    workspace.hidden_states_scale_linear = nullptr;
    workspace.bmm1_workspace = workspace_fc1.data_ptr();
    workspace.bmm2_workspace = workspace_fc2.data_ptr();
  }
};

/** Typed graph-stable buffers for the MXINT4 body ABI. */
struct MXINT4DABodyBuffers {
  // Stable MXINT4 FFI width.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  static constexpr int64_t kNumTensors = 4;
  // FFI[0] FC1 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm1_output;
  // FFI[1] FC2 output.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor gemm2_output;
  // FFI[2] FC1 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc1;
  // FFI[3] FC2 scratch.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaBodyWorkspace.tensors.
  Tensor workspace_fc2;

  /** Decode an MXINT4 body from the public FFI order. */
  static MXINT4DABodyBuffers from_ffi(Array<Tensor> const& tensors) {
    TVM_FFI_ICHECK_EQ(tensors.size(), kNumTensors)
        << "An MXINT4 DA body requires four prepared tensors.";
    return {tensors[0], tensors[1], tensors[2], tensors[3]};
  }

  /** Encode an MXINT4 body in the public FFI order. */
  Array<Tensor> to_ffi() const {
    return {gemm1_output, gemm2_output, workspace_fc1, workspace_fc2};
  }

  /** Bind MXINT4 buffers to the MXINT4 runner workspace ABI. */
  template <typename Workspace>
  void bind(Workspace& workspace) const {
    workspace.hidden_states_scale_linear = nullptr;
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = nullptr;
    workspace.activation_output = nullptr;
    workspace.activation_output_scale = nullptr;
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
    workspace.bmm1_workspace = workspace_fc1.data_ptr();
    workspace.bmm2_workspace = workspace_fc2.data_ptr();
  }
};

/** Typed result of one ordinary MoE launch before TVM-FFI result encoding. */
struct MoeRunResultBuffers {
  // FFI[0] final or FC2 output.
  // Sync with flashinfer/fused_moe/core.py:_unpack_trtllm_moe_output.
  Optional<Tensor> primary_output;
  // FFI[1] routing weights; an absent tensor preserves the borrowed-buffer slot.
  // Sync with flashinfer/fused_moe/core.py:_unpack_trtllm_moe_output.
  Optional<Tensor> expert_weights;
  // Optional next FFI item, layout map.
  // Sync with flashinfer/fused_moe/core.py:_unpack_trtllm_moe_output.
  Optional<Tensor> expanded_to_permuted_indices;
  // Optional activation output.
  // Sync with flashinfer/fused_moe/core.py:_unpack_trtllm_moe_output.
  Optional<Tensor> activation_output;
  // Whether FFI[0] is finalized output rather than an unfinalized FC2 buffer.
  // Sync with flashinfer/fused_moe/core.py:_unpack_trtllm_moe_output.
  bool is_finalized{true};

  /** Construct a result whose stable FFI layout is fixed by its output mode. */
  MoeRunResultBuffers(bool finalized, Optional<Tensor> primary)
      : primary_output(std::move(primary)), is_finalized(finalized) {}

  /** Encode the typed launch result in the existing public FFI tensor order. */
  Array<Optional<Tensor>> to_ffi() const {
    Array<Optional<Tensor>> tensors{primary_output};
    // Unfinalized calls always reserve FFI[1] for expert weights. Some launchers borrow the
    // caller's buffer, so the absent tensor is intentional and Python substitutes its input.
    if (!is_finalized) {
      tensors.push_back(expert_weights);
    }
    if (expanded_to_permuted_indices.has_value()) {
      tensors.push_back(expanded_to_permuted_indices.value());
    }
    if (activation_output.has_value()) {
      tensors.push_back(activation_output.value());
    }
    return tensors;
  }
};

/** Typed CUDA-owned state carried across the two TVM-FFI SWITCH capture calls. */
struct DASwitchCaptureState {
  // Native FFI capture-ID slot.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.native.
  static constexpr int64_t kCaptureIdIndex = 0;
  // Native FFI SWITCH-node slot.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.native.
  static constexpr int64_t kConditionalNodeIndex = 1;
  // Native FFI preamble-node slot.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.native.
  static constexpr int64_t kParallelWorkNodeIndex = 2;
  // Native FFI selector-node slot.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.native.
  static constexpr int64_t kSelectorNodeIndex = 3;
  // Native FFI body-count slot.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.BODY_COUNT_INDEX.
  static constexpr int64_t kBodyCountIndex = 4;
  // Native FFI fixed header width.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.HEADER_SIZE.
  static constexpr int64_t kHeaderSize = 5;
  // Minimum SWITCH fanout.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.MINIMUM_BODY_COUNT.
  static constexpr int64_t kMinimumBodyCount = 2;

  // Native FFI[0] capture generation.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.native.
  unsigned long long capture_id;
  // Native FFI[1] installed SWITCH node.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.native.
  cudaGraphNode_t conditional_node;
  // Native FFI[2] live preamble node.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.native.
  cudaGraphNode_t parallel_work_node;
  // Native FFI[3] device selector node.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.native.
  cudaGraphNode_t selector_node;
  // Native FFI[5:] child graphs.
  // Sync with flashinfer/fused_moe/core.py:TrtllmDaSwitchCaptureState.body_graph_handles.
  std::vector<cudaGraph_t> body_graphs;

  /** Decode and validate the stable integer-handle FFI representation. */
  static DASwitchCaptureState from_ffi(Array<int64_t> const& state) {
    TVM_FFI_ICHECK_GE(state.size(), kHeaderSize + kMinimumBodyCount)
        << "DA SWITCH capture state is incomplete.";
    int64_t const body_count = state[kBodyCountIndex];
    TVM_FFI_ICHECK_GE(body_count, kMinimumBodyCount)
        << "DA SWITCH capture state requires at least two body graphs.";
    TVM_FFI_ICHECK_LE(body_count, da_moe::kDAMaxBodies)
        << "DA SWITCH capture state exceeds immutable body capacity.";
    TVM_FFI_ICHECK_EQ(state.size(), body_count + kHeaderSize)
        << "DA SWITCH body graph state has an invalid length.";

    std::vector<cudaGraph_t> body_graphs;
    body_graphs.reserve(body_count);
    for (int64_t body_index = 0; body_index < body_count; ++body_index) {
      body_graphs.push_back(reinterpret_cast<cudaGraph_t>(state[kHeaderSize + body_index]));
    }
    return {static_cast<unsigned long long>(state[kCaptureIdIndex]),
            reinterpret_cast<cudaGraphNode_t>(state[kConditionalNodeIndex]),
            reinterpret_cast<cudaGraphNode_t>(state[kParallelWorkNodeIndex]),
            reinterpret_cast<cudaGraphNode_t>(state[kSelectorNodeIndex]), std::move(body_graphs)};
  }

  /** Encode named CUDA graph handles in the stable public FFI order. */
  Array<int64_t> to_ffi() const {
    Array<int64_t> state{
        static_cast<int64_t>(capture_id), reinterpret_cast<int64_t>(conditional_node),
        reinterpret_cast<int64_t>(parallel_work_node), reinterpret_cast<int64_t>(selector_node),
        static_cast<int64_t>(body_graphs.size())};
    for (auto body_graph : body_graphs) {
      state.push_back(reinterpret_cast<int64_t>(body_graph));
    }
    return state;
  }
};

/// Return log2(value) for powers of two and -1 for arbitrary positive tile sizes.
inline int32_t computeRoutingLog2(int64_t value) {
  int64_t n = value;
  int32_t out = 0;
  while (n >>= 1) {
    ++out;
  }
  return (int64_t{1} << out) == value ? out : -1;
}

/// Validate the public, graph-stable input contract shared by allocation and population.
template <typename OptionalWeights>
inline RoutingInputMode validateMultiTileRoutingInputs(
    TensorView const& topk_ids, int64_t num_experts, int64_t top_k, int64_t local_expert_offset,
    int64_t local_num_experts, Array<int64_t> const& tile_tokens_dims, int64_t routing_input_mode,
    OptionalWeights const& topk_weights) {
  // First constrain immutable tile capacity and the caller-visible routing tensor geometry.
  TVM_FFI_ICHECK_GT(tile_tokens_dims.size(), 0) << "tile_tokens_dims must be non-empty.";
  TVM_FFI_ICHECK_LE(tile_tokens_dims.size(),
                    moe::dev::routing::routingPrecomputed::kMaxRoutingMetadataTiles)
      << "tile_tokens_dims exceeds the compiled fused routing capacity.";
  for (int64_t tile_tokens_dim : tile_tokens_dims) {
    TVM_FFI_ICHECK_GT(tile_tokens_dim, 0) << "tile_tokens_dims entries must be positive.";
  }
  TVM_FFI_ICHECK_EQ(topk_ids.device().device_type, kDLCUDA) << "topk_ids must be a CUDA tensor.";
  TVM_FFI_ICHECK_EQ(topk_ids.ndim(), 2) << "topk_ids must be 2D.";
  TVM_FFI_ICHECK(topk_ids.IsContiguous()) << "topk_ids must be contiguous.";
  TVM_FFI_ICHECK_GT(topk_ids.size(0), 0) << "topk_ids must contain at least one token.";
  TVM_FFI_ICHECK_EQ(topk_ids.size(1), top_k) << "topk_ids dim1 must match top_k.";
  TVM_FFI_ICHECK_GT(top_k, 0) << "top_k must be positive.";
  TVM_FFI_ICHECK_LE(top_k, 8) << "fused multi-tile routing supports top_k <= 8.";
  TVM_FFI_ICHECK_GE(num_experts, top_k) << "num_experts must be at least top_k.";
  TVM_FFI_ICHECK_LE(num_experts, da_moe::kDAMaxExperts)
      << "fused multi-tile routing supports num_experts <= " << da_moe::kDAMaxExperts << ".";
  TVM_FFI_ICHECK(local_num_experts > 0 && local_num_experts <= num_experts)
      << "local_num_experts must be between 1 and num_experts.";
  TVM_FFI_ICHECK(local_expert_offset >= 0 && local_expert_offset + local_num_experts <= num_experts)
      << "the local expert range must lie within num_experts.";
  TVM_FFI_ICHECK_LE(topk_ids.size(0),
                    moe::dev::routing::routingPrecomputed::maxTokensMultiTileCluster(num_experts))
      << "the token count exceeds the fused multi-tile cluster topology.";

  // Decode the routing representation once, then validate only the corresponding weight ABI.
  auto const input_mode = static_cast<RoutingInputMode>(routing_input_mode);
  TVM_FFI_ICHECK(input_mode == RoutingInputMode::PackedPrecomputed ||
                 input_mode == RoutingInputMode::UnpackedPrecomputed)
      << "multi-tile routing requires packed or unpacked precomputed routing.";
  if (input_mode == RoutingInputMode::UnpackedPrecomputed) {
    TVM_FFI_ICHECK(topk_ids.dtype() == dl_int16 || topk_ids.dtype() == dl_int32)
        << "unpacked topk_ids must be int16 or int32.";
    TVM_FFI_ICHECK(topk_weights.has_value())
        << "unpacked precomputed routing requires topk_weights.";
    auto const& weights = topk_weights.value();
    TVM_FFI_ICHECK(weights.dtype() == dl_bfloat16 || weights.dtype() == dl_float32)
        << "topk_weights must be bfloat16 or float32.";
    TVM_FFI_ICHECK_EQ(weights.ndim(), 2) << "topk_weights must be 2D.";
    TVM_FFI_ICHECK_EQ(weights.size(0), topk_ids.size(0))
        << "topk_weights dim0 must match topk_ids.";
    TVM_FFI_ICHECK_EQ(weights.size(1), top_k) << "topk_weights dim1 must match top_k.";
    TVM_FFI_ICHECK(weights.IsContiguous()) << "topk_weights must be contiguous.";
    TVM_FFI_ICHECK_EQ(weights.device().device_type, kDLCUDA)
        << "topk_weights must be a CUDA tensor.";
    TVM_FFI_ICHECK_EQ(weights.device().device_id, topk_ids.device().device_id)
        << "topk_weights and topk_ids must be on the same device.";
  } else {
    TVM_FFI_ICHECK_EQ(topk_ids.dtype(), dl_int32) << "packed topk_ids must be int32.";
    TVM_FFI_ICHECK(!topk_weights.has_value())
        << "packed precomputed routing carries weights inside topk_ids.";
  }

  // The clustered preamble is admitted only on the architecture family it was compiled for.
  int major = 0;
  int minor = 0;
  CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                          topk_ids.device().device_id));
  CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                                          topk_ids.device().device_id));
  TVM_FFI_ICHECK_EQ(major, 10) << "fused multi-tile routing requires SM10.x; got SM" << major
                               << minor << ".";
  return input_mode;
}

/// Validate one tile's metadata storage against its exact routing geometry.
inline void validateRoutingMetadata(RoutingMetadataBuffers const& metadata, int64_t num_tokens,
                                    int64_t top_k, int64_t num_experts, int64_t tile_tokens_dim,
                                    DLDevice device, DLDataType expert_weights_dtype) {
  // Recompute exact extent bounds from the body tile so a mismatched FFI record fails early.
  int32_t const max_num_padded_tokens =
      tensorrt_llm::kernels::trtllmgen_moe::Routing::getMaxPermutedPaddedCount(
          num_tokens, top_k, num_experts, tile_tokens_dim);
  int32_t const max_num_ctas =
      tensorrt_llm::kernels::trtllmgen_moe::Routing::getMaxNumCtasInBatchDim(
          num_tokens, top_k, num_experts, tile_tokens_dim);
  int64_t const histogram_size = std::max<int64_t>(num_experts * 2, 256 * 2);

  auto check_1d = [device](Tensor const& tensor, DLDataType dtype, int64_t min_size,
                           char const* name) {
    TVM_FFI_ICHECK_EQ(tensor.ndim(), 1) << name << " must be 1D.";
    TVM_FFI_ICHECK_GE(tensor.size(0), min_size) << name << " is too small.";
    TVM_FFI_ICHECK_EQ(tensor.dtype(), dtype) << name << " has incorrect dtype.";
    TVM_FFI_ICHECK_EQ(tensor.device().device_type, device.device_type)
        << name << " is on the wrong device type.";
    TVM_FFI_ICHECK_EQ(tensor.device().device_id, device.device_id)
        << name << " is on the wrong device.";
    TVM_FFI_ICHECK(tensor.IsContiguous()) << name << " must be contiguous.";
  };
  check_1d(metadata.total_num_padded_tokens, dl_int32, 1, "total_num_padded_tokens");
  check_1d(metadata.expanded_idx_to_permuted_idx, dl_int32, num_tokens * top_k,
           "expanded_idx_to_permuted_idx");
  check_1d(metadata.permuted_idx_to_token_idx, dl_int32, max_num_padded_tokens + 1,
           "permuted_idx_to_token_idx");
  check_1d(metadata.expert_count_histogram, dl_int32, histogram_size, "expert_count_histogram");
  check_1d(metadata.num_tokens_per_expert, dl_int32, num_experts, "num_tokens_per_expert");
  check_1d(metadata.cta_idx_xy_to_batch_idx, dl_int32, max_num_ctas, "cta_idx_xy_to_batch_idx");
  check_1d(metadata.cta_idx_xy_to_mn_limit, dl_int32, max_num_ctas, "cta_idx_xy_to_mn_limit");
  check_1d(metadata.num_non_exiting_ctas, dl_int32, 1, "num_non_exiting_ctas");

  // Weight storage is the only two-dimensional field and preserves the caller's numeric dtype.
  Tensor const& expert_weights = metadata.expert_weights;
  TVM_FFI_ICHECK_EQ(expert_weights.ndim(), 2) << "expert_weights must be 2D.";
  TVM_FFI_ICHECK_EQ(expert_weights.size(0), num_tokens)
      << "expert_weights dim0 must match num_tokens.";
  TVM_FFI_ICHECK_EQ(expert_weights.size(1), top_k) << "expert_weights dim1 must match top_k.";
  TVM_FFI_ICHECK_EQ(expert_weights.dtype(), expert_weights_dtype)
      << "expert_weights has incorrect dtype.";
  TVM_FFI_ICHECK_EQ(expert_weights.device().device_type, device.device_type)
      << "expert_weights is on the wrong device type.";
  TVM_FFI_ICHECK_EQ(expert_weights.device().device_id, device.device_id)
      << "expert_weights is on the wrong device.";
  TVM_FFI_ICHECK(expert_weights.IsContiguous()) << "expert_weights must be contiguous.";
}

/// Build the framework-independent descriptor consumed by the fused routing kernel.
inline moe::dev::routing::routingPrecomputed::Data makePrecomputedRoutingData(
    TensorView const& topk_ids, RoutingInputMode input_mode, int64_t num_experts, int64_t top_k,
    int64_t local_expert_offset, int64_t local_num_experts, int64_t tile_tokens_dim,
    RoutingMetadataBuffers const& metadata) {
  // Bind the representation-specific input pointer while keeping every output tile-local.
  moe::dev::routing::routingPrecomputed::Data data;
  data.mDtypeOutput =
      metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;
  data.mUsePdl = false;
  data.mPtrTopKPacked = input_mode == RoutingInputMode::PackedPrecomputed
                            ? const_cast<void*>(topk_ids.data_ptr())
                            : nullptr;
  data.mPtrTopKIds = nullptr;
  data.mPtrPrecomputedExpertIds =
      input_mode == RoutingInputMode::UnpackedPrecomputed ? topk_ids.data_ptr() : nullptr;
  data.mExpertIdType = input_mode == RoutingInputMode::PackedPrecomputed
                           ? moe::dev::routing::routingPrecomputed::ExpertIdType::Packed
                       : topk_ids.dtype() == dl_int16
                           ? moe::dev::routing::routingPrecomputed::ExpertIdType::Int16
                           : moe::dev::routing::routingPrecomputed::ExpertIdType::Int32;
  data.mPtrExpertCounts = static_cast<int32_t*>(metadata.expert_count_histogram.data_ptr());
  data.mPtrPermutedIdxSize = static_cast<int32_t*>(metadata.total_num_padded_tokens.data_ptr());
  data.mPtrExpandedIdxToPermutedIdx =
      static_cast<int32_t*>(metadata.expanded_idx_to_permuted_idx.data_ptr());
  data.mPtrPermutedIdxToExpandedIdx = nullptr;
  data.mPtrPermutedIdxToTokenIdx =
      static_cast<int32_t*>(metadata.permuted_idx_to_token_idx.data_ptr());
  data.mPtrTopKWeights = metadata.expert_weights.data_ptr();
  data.mPtrCtaIdxXyToBatchIdx = static_cast<int32_t*>(metadata.cta_idx_xy_to_batch_idx.data_ptr());
  data.mPtrCtaIdxXyToMnLimit = static_cast<int32_t*>(metadata.cta_idx_xy_to_mn_limit.data_ptr());
  data.mPtrNumNonExitingCtas = static_cast<int32_t*>(metadata.num_non_exiting_ctas.data_ptr());
  data.mPtrNumTokensPerExpert = static_cast<int32_t*>(metadata.num_tokens_per_expert.data_ptr());
  data.mPtrScores = nullptr;
  // Copy shape and expert-partition values that must agree across all fused tile descriptors.
  data.mNumTokens = topk_ids.size(0);
  data.mNumExperts = num_experts;
  data.mNumFusedSharedExperts = 0;
  data.mTopK = top_k;
  data.mTotalExpertsPerToken = top_k;
  data.mPaddingLog2 = computeRoutingLog2(tile_tokens_dim);
  data.mTileTokensDim = tile_tokens_dim;
  data.mLocalExpertsStartIdx = local_expert_offset;
  data.mLocalExpertsStrideLog2 = 0;
  data.mNumLocalExperts = local_num_experts;
  return data;
}

/** Decode the flattened public multi-tile routing ABI into typed records once. */
inline std::vector<RoutingMetadataBuffers> routingMetadataFromFfi(
    Array<Tensor> const& flat_routing_metadata, int64_t num_tiles) {
  TVM_FFI_ICHECK_EQ(flat_routing_metadata.size(), num_tiles * RoutingMetadataBuffers::kNumTensors)
      << "Flat routing metadata must contain nine tensors per tile.";
  std::vector<RoutingMetadataBuffers> records;
  records.reserve(num_tiles);
  for (int64_t tile_index = 0; tile_index < num_tiles; ++tile_index) {
    records.push_back(RoutingMetadataBuffers::from_flat_ffi(
        flat_routing_metadata, tile_index * RoutingMetadataBuffers::kNumTensors));
  }
  return records;
}

/** Encode typed multi-tile routing records into the existing flattened FFI ABI. */
inline Array<Tensor> routingMetadataToFfi(
    std::vector<RoutingMetadataBuffers> const& routing_metadata) {
  Array<Tensor> flat;
  for (RoutingMetadataBuffers const& record : routing_metadata) {
    for (Tensor const& tensor : record.to_ffi()) {
      flat.push_back(tensor);
    }
  }
  return flat;
}

/// Validate and materialize host launch descriptors for all prepared routing tiles.
inline std::vector<moe::dev::routing::routingPrecomputed::Data> makeMultiTileRoutingData(
    TensorView topk_ids, int64_t num_experts, int64_t top_k, int64_t local_expert_offset,
    int64_t local_num_experts, Array<int64_t> const& tile_tokens_dims,
    std::vector<RoutingMetadataBuffers> const& routing_metadata, RoutingInputMode input_mode,
    Optional<TensorView> const& topk_weights, cudaStream_t stream) {
  TVM_FFI_ICHECK_EQ(routing_metadata.size(), tile_tokens_dims.size())
      << "Routing metadata must contain one typed record per tile.";
  int64_t const num_tokens = topk_ids.size(0);
  DLDataType const expert_weights_dtype = input_mode == RoutingInputMode::UnpackedPrecomputed
                                              ? topk_weights.value().dtype()
                                              : dl_bfloat16;

  // Validate and bind each typed record independently because output extents depend on tile-N.
  std::vector<moe::dev::routing::routingPrecomputed::Data> routing_data;
  routing_data.reserve(tile_tokens_dims.size());
  for (int64_t tile_index = 0; tile_index < tile_tokens_dims.size(); ++tile_index) {
    int64_t const tile_tokens_dim = tile_tokens_dims[tile_index];
    RoutingMetadataBuffers const& metadata = routing_metadata[tile_index];
    validateRoutingMetadata(metadata, num_tokens, top_k, num_experts, tile_tokens_dim,
                            topk_ids.device(), expert_weights_dtype);

    // Preserve stable metadata addresses while refreshing caller-owned unpacked weights in place.
    if (input_mode == RoutingInputMode::UnpackedPrecomputed &&
        metadata.expert_weights.data_ptr() != topk_weights.value().data_ptr()) {
      auto const& weights = topk_weights.value();
      size_t const num_bytes = static_cast<size_t>(weights.numel()) * weights.dtype().bits / 8;
      CHECK_CUDA_ERROR(cudaMemcpyAsync(metadata.expert_weights.data_ptr(), weights.data_ptr(),
                                       num_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    routing_data.push_back(makePrecomputedRoutingData(topk_ids, input_mode, num_experts, top_k,
                                                      local_expert_offset, local_num_experts,
                                                      tile_tokens_dim, metadata));
  }
  return routing_data;
}
namespace {

__global__ void cast_fp32_to_bf16_kernel(__nv_bfloat16* output, float const* input,
                                         int64_t num_elements) {
  int64_t const index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < num_elements) {
    output[index] = __float2bfloat16_rn(input[index]);
  }
}

void cast_fp32_to_bf16(void* output, void const* input, int64_t num_elements, cudaStream_t stream) {
  constexpr int32_t block_size = 256;
  int32_t const grid_size = static_cast<int32_t>((num_elements + block_size - 1) / block_size);
  cast_fp32_to_bf16_kernel<<<grid_size, block_size, 0, stream>>>(
      static_cast<__nv_bfloat16*>(output), static_cast<float const*>(input), num_elements);
  TVM_FFI_ICHECK(cudaGetLastError() == cudaSuccess) << "Failed to convert routing scales to BF16.";
}

}  // namespace

// Validate routing_replay_out tensor properties.
// dim0 is only bounded from below: the routing kernels write one replay row
// per token unconditionally (DeepSeek launches numBlocks == num_tokens and
// writes row blockIdx.x; the custom and llama4 kernels write row tokenIdx),
// so a buffer with fewer rows than tokens is written past its end. Oversized
// buffers stay legal: with CUDA graphs the buffer is pre-allocated at
// maximum batch size and reused across steps with varying num_tokens.
// dim1 is the routed top_k even when fused shared experts are enabled; those
// extra slots are not written.
static void validate_routing_replay_out(TensorView const& replay, TensorView const& hidden_states,
                                        int64_t top_k) {
  TVM_FFI_ICHECK(replay.device().device_type == kDLCUDA)
      << "routing_replay_out must be a CUDA tensor";
  TVM_FFI_ICHECK(replay.device().device_id == hidden_states.device().device_id)
      << "routing_replay_out must be on the same device as hidden_states";
  TVM_FFI_ICHECK(replay.ndim() == 2) << "routing_replay_out must be 2D [num_tokens, top_k]";
  TVM_FFI_ICHECK(replay.size(1) == top_k) << "routing_replay_out dim1 must equal top_k";
  TVM_FFI_ICHECK(replay.size(0) >= hidden_states.size(0))
      << "routing_replay_out dim0 must be >= num_tokens (" << hidden_states.size(0) << "), got "
      << replay.size(0) << "; the routing kernel writes one replay row per token";
  TVM_FFI_ICHECK((replay.dtype() == DLDataType{kDLInt, 16, 1}))
      << "routing_replay_out must be int16 dtype";
  TVM_FFI_ICHECK(replay.IsContiguous())
      << "routing_replay_out must be contiguous (packed row-major)";
}

// Validate the optional device count of leading live tokens and return its address, or null when
// it is absent. The kernels load the count on device, so only its type, size and placement are
// checked here: its value is never read on the host.
static int32_t const* validate_num_active_tokens(Optional<TensorView> const& num_active_tokens,
                                                 TensorView const& hidden_states) {
  if (!num_active_tokens.has_value()) {
    return nullptr;
  }
  TensorView const& count = num_active_tokens.value();
  TVM_FFI_ICHECK_EQ(count.dtype(), dl_int32) << "num_active_tokens must be int32.";
  TVM_FFI_ICHECK_EQ(count.numel(), 1) << "num_active_tokens must hold a single count.";
  TVM_FFI_ICHECK(count.device().device_type == kDLCUDA)
      << "num_active_tokens must be a CUDA tensor.";
  TVM_FFI_ICHECK_EQ(count.device().device_id, hidden_states.device().device_id)
      << "num_active_tokens must live on the hidden_states device.";
  return static_cast<int32_t const*>(count.data_ptr());
}

// Finalize output type for the caller's output tensor. A float32 output is produced by the
// finalize converting on store; GEMM2 still runs bf16, which Void keeps as the output type.
static btg::Dtype finalize_out_dtype_for(TensorView const& output) {
  TVM_FFI_ICHECK(output.dtype() == dl_bfloat16 || output.dtype() == dl_float32)
      << "output must be bfloat16 or float32.";
  return output.dtype() == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Void;
}

// Validate fc2_input_out = [codes, block_scales, token_scales] (see MoERunnerArgs). As for
// routing_replay_out, dim0 is only bounded from below so that a buffer allocated for the
// maximum batch can be reused under CUDA graphs.
static void validate_fc2_input_out(Array<Tensor> const& out, TensorView const& hidden_states,
                                   int64_t top_k, int64_t intermediate_size) {
  TVM_FFI_ICHECK_EQ(out.size(), 3) << "fc2_input_out must be [codes, block_scales, token_scales]";
  TVM_FFI_ICHECK_EQ(intermediate_size % 16, 0) << "fc2_input_out needs intermediate_size % 16 == 0";
  int64_t const num_tokens = hidden_states.size(0);
  for (Tensor const& t : out) {
    TVM_FFI_ICHECK(t.device().device_type == kDLCUDA &&
                   t.device().device_id == hidden_states.device().device_id)
        << "fc2_input_out tensors must be on the device of hidden_states";
    TVM_FFI_ICHECK(t.IsContiguous()) << "fc2_input_out tensors must be contiguous";
    TVM_FFI_ICHECK(t.ndim() >= 2 && t.size(0) >= num_tokens && t.size(1) == top_k)
        << "fc2_input_out tensors must be [>= num_tokens, top_k, ...]";
  }
  Tensor const& codes = out[0];
  Tensor const& scales = out[1];
  Tensor const& token_scales = out[2];
  TVM_FFI_ICHECK(codes.ndim() == 3 && codes.size(2) == intermediate_size / 2 &&
                 codes.dtype() == dl_uint8)
      << "fc2_input_out codes must be uint8 [>= num_tokens, top_k, intermediate_size / 2]";
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(codes.data_ptr()) % 8, 0)
      << "fc2_input_out codes must be 8-byte aligned";
  TVM_FFI_ICHECK(scales.ndim() == 3 && scales.size(2) == intermediate_size / 16 &&
                 (scales.dtype() == dl_uint8 || scales.dtype() == dl_float8_e4m3fn))
      << "fc2_input_out block_scales must be float8_e4m3fn (or uint8) "
         "[>= num_tokens, top_k, intermediate_size / 16]";
  TVM_FFI_ICHECK(token_scales.ndim() == 2 && token_scales.dtype() == dl_float32)
      << "fc2_input_out token_scales must be float32 [>= num_tokens, top_k]";
}

enum class Fp8QuantizationType {
  NoneFp8,
  DeepSeekFp8,
  MxFp8,
  PerTensorFp8,
  PerChannelFp8,
};

inline std::string fp8QuantizationTypeToString(Fp8QuantizationType quantization_type) {
  switch (quantization_type) {
    default:
    case Fp8QuantizationType::NoneFp8:
      return "NoneFp8";
    case Fp8QuantizationType::DeepSeekFp8:
      return "DeepSeekFp8";
    case Fp8QuantizationType::MxFp8:
      return "MxFp8";
    case Fp8QuantizationType::PerTensorFp8:
      return "PerTensorFp8";
    case Fp8QuantizationType::PerChannelFp8:
      return "PerChannelFp8";
  }
}

inline ActivationType validateAndCastActivationType(int64_t act_type) {
  if (act_type == static_cast<int64_t>(ActivationType::ClampedRelu2)) {
    return ActivationType::ClampedRelu2;
  }
  TVM_FFI_ICHECK(act_type >= 0 && act_type < static_cast<int64_t>(ActivationType::InvalidType))
      << "Invalid activation type: " << act_type;
  return static_cast<ActivationType>(act_type);
}

inline bool hasOptionalGemm1ActivationParams(Optional<TensorView> const& gemm1_alpha,
                                             Optional<TensorView> const& gemm1_beta,
                                             Optional<TensorView> const& gemm1_clamp_limit) {
  return gemm1_alpha.has_value() || gemm1_beta.has_value() || gemm1_clamp_limit.has_value();
}

inline void validateStepGemm1ActivationParams(Optional<TensorView> const& gemm1_alpha,
                                              Optional<TensorView> const& gemm1_beta,
                                              ActivationType activation_type) {
  if (activation_type == ActivationType::SwigluStep) {
    TVM_FFI_ICHECK(!gemm1_alpha.has_value() && !gemm1_beta.has_value())
        << "SwigluStep accepts gemm1_clamp_limit only; gemm1_alpha and gemm1_beta must be absent.";
  }
}

// MxFp8 applies these in the fused FC1 epilogue of the trtllm-gen cubins; DeepSeekFp8 has no
// fused activation and applies them in the separate gated-activation kernel
// (moe::dev::activation::run). Both consume the values as-is: FP8 block scaling carries no
// scalar dequant factor, so no host-side rescaling of the limit is needed.
inline void validateFp8BlockScaleGemm1ActivationParams(
    Optional<TensorView> const& gemm1_alpha, Optional<TensorView> const& gemm1_beta,
    Optional<TensorView> const& gemm1_clamp_limit, Fp8QuantizationType quantization_type,
    ActivationType activation_type) {
  if (activation_type == ActivationType::ClampedRelu2) {
    TVM_FFI_ICHECK(quantization_type == Fp8QuantizationType::MxFp8)
        << "TRTLLM ClampedRelu2 requires MXFP8.";
    TVM_FFI_ICHECK(gemm1_clamp_limit.has_value()) << "ClampedRelu2 requires gemm1_clamp_limit.";
    TVM_FFI_ICHECK(!gemm1_alpha.has_value() && !gemm1_beta.has_value())
        << "ClampedRelu2 accepts gemm1_clamp_limit only.";
    return;
  }
  validateStepGemm1ActivationParams(gemm1_alpha, gemm1_beta, activation_type);
  TVM_FFI_ICHECK(activation_type != ActivationType::SwigluStep ||
                 quantization_type == Fp8QuantizationType::MxFp8)
      << "SwigluStep requires the fused MxFp8 GEMM1 epilogue.";
  if (!hasOptionalGemm1ActivationParams(gemm1_alpha, gemm1_beta, gemm1_clamp_limit)) {
    return;
  }
  TVM_FFI_ICHECK(quantization_type == Fp8QuantizationType::MxFp8 ||
                 quantization_type == Fp8QuantizationType::DeepSeekFp8)
      << "gemm1_alpha, gemm1_beta, and gemm1_clamp_limit are only supported for "
         "Fp8QuantizationType::MxFp8 and Fp8QuantizationType::DeepSeekFp8 in FP8 block scale "
         "MoE, got "
      << fp8QuantizationTypeToString(quantization_type) << ".";
  TVM_FFI_ICHECK(activation_type == ActivationType::Swiglu ||
                 activation_type == ActivationType::Situ ||
                 (activation_type == ActivationType::SwigluStep &&
                  quantization_type == Fp8QuantizationType::MxFp8))
      << "gemm1_alpha, gemm1_beta, and gemm1_clamp_limit are only supported for "
         "ActivationType::Swiglu and ActivationType::Situ, or gemm1_clamp_limit alone for "
         "ActivationType::SwigluStep with MxFp8.";
}

// Tile_N candidates around the tile covering num_tokens * top_k / num_local_experts. Under expert
// parallelism a caller may pass every row it received, with global expert ids, so when
// num_experts > num_local_experts the tile covering num_tokens * top_k / num_experts is also
// offered if it is below every candidate: at most one extra, smaller tile.
std::set<int32_t> computeSelectedTileN(std::vector<int32_t> const& ascending_supported_tile_sizes,
                                       int64_t const num_tokens, int64_t const top_k,
                                       int64_t const num_local_experts, int64_t const num_experts,
                                       int const num_smaller_tile_candidates = 2) {
  TVM_FFI_ICHECK(!ascending_supported_tile_sizes.empty())
      << "ascending_supported_tile_sizes must not be empty.";
  TVM_FFI_ICHECK(num_tokens >= 0) << "num_tokens must be non-negative.";
  TVM_FFI_ICHECK(top_k > 0) << "top_k must be positive.";
  TVM_FFI_ICHECK(num_local_experts > 0) << "num_local_experts must be positive.";
  TVM_FFI_ICHECK(
      std::is_sorted(ascending_supported_tile_sizes.begin(), ascending_supported_tile_sizes.end()))
      << "ascending_supported_tile_sizes must be sorted.";
  TVM_FFI_ICHECK(ascending_supported_tile_sizes.front() > 0)
      << "ascending_supported_tile_sizes must contain only positive values.";
  double const avg_tokens_per_expert =
      static_cast<double>(num_tokens) * static_cast<double>(top_k) / num_local_experts;
  // NOTE: This differs from Python AutoTuner bucketing:
  // - AutoTuner maps raw num_tokens with last_positive_power_of_2 (round-down).
  // - Here we map derived avg_tokens_per_expert to the first supported tile that covers it.
  // Because they bucket different quantities, cache bucket and runtime tile candidates can
  // diverge; launcher-side tactic resolution handles that mismatch.
  auto const tile_below = [](int32_t tile, double average) {
    return static_cast<double>(tile) < average;
  };
  auto it =
      std::lower_bound(ascending_supported_tile_sizes.begin(), ascending_supported_tile_sizes.end(),
                       avg_tokens_per_expert, tile_below);
  if (it == ascending_supported_tile_sizes.end()) {
    it = std::prev(ascending_supported_tile_sizes.end());
  }

  // Candidate tile set centered on the heuristic tile.
  // This function returns nearby candidates (not a single final tile):
  //   center, +1, +2, and up to num_smaller_tile_candidates smaller neighbors when available.
  // Final tile choice is made later (autotuner-provided tile if valid, otherwise fallback policy).
  std::set<int32_t> selected_tile_nums;
  selected_tile_nums.insert(*it);
  if (std::next(it) != ascending_supported_tile_sizes.end()) {
    selected_tile_nums.insert(*std::next(it));
    if (std::next(std::next(it)) != ascending_supported_tile_sizes.end()) {
      selected_tile_nums.insert(*std::next(std::next(it)));
    }
  }
  // Walk down the ascending tile ladder (checked sorted above) to add up to
  // num_smaller_tile_candidates tiles below the covering tile. The tuner receives two so that
  // adding a tile to the ladder (e.g. 192) does not push the best smaller tile out of its window;
  // the default-tactic path keeps one.
  auto down = it;
  for (int i = 0; i < num_smaller_tile_candidates && down != ascending_supported_tile_sizes.begin();
       ++i) {
    down = std::prev(down);
    selected_tile_nums.insert(*down);
  }

  if (num_experts > num_local_experts) {
    double const global_avg_tokens_per_expert =
        static_cast<double>(num_tokens) * static_cast<double>(top_k) / num_experts;
    // The global estimate is at most the local one, so its covering tile is at or below *it.
    int32_t const global_tile = *std::lower_bound(ascending_supported_tile_sizes.begin(), it,
                                                  global_avg_tokens_per_expert, tile_below);
    if (global_tile < *selected_tile_nums.begin()) {
      selected_tile_nums.insert(global_tile);
    }
  }
  return selected_tile_nums;
}

int64_t selectDefaultTileN(std::vector<int32_t> const& ascending_supported_tile_sizes,
                           int64_t const num_tokens, int64_t const top_k,
                           int64_t const num_local_experts) {
  auto selected = computeSelectedTileN(ascending_supported_tile_sizes, num_tokens, top_k,
                                       num_local_experts, /*num_experts=*/num_local_experts, 1);
  TVM_FFI_ICHECK(!selected.empty()) << "No selected tile_N candidates for current MoE input.";
  return *selected.begin();
}

// Resolve the (tile_N, config) pair passed from Python side, applying fallback logic
// when tile_N is -1.
std::pair<int64_t, int64_t> resolveMoeTileAndConfig(
    Array<int64_t> const& config_index, std::vector<int32_t> const& ascending_supported_tile_sizes,
    int64_t const num_tokens, int64_t const top_k, int64_t const num_local_experts) {
  // Python side convention: tactic is [tile_N, config]
  TVM_FFI_ICHECK(config_index.size() == 2)
      << "Invalid tactic, expected to be [tile_N, config], but got array of size "
      << config_index.size();
  const int64_t tile_N = config_index[0];
  const int64_t config = config_index[1];

  if (tile_N == -1) {
    // Use fallback tactic
    auto const default_tile_N =
        selectDefaultTileN(ascending_supported_tile_sizes, num_tokens, top_k, num_local_experts);
    return {default_tile_N, -1};
  }

  // Preserve an explicit tile even when its default configuration is requested.
  return {tile_N, config};
}

/**
 * Reports a tile_N fallback once per (device, tile) pair on stderr; token-by-token inference
 * would otherwise print the same line on every launch.
 *
 * @param device The device of the launch's tensors. It keys the report: the caller reports
 *        after the launcher's device guard has unwound, so the current device would be the
 *        caller's, not the one whose kernels failed to load.
 * @param tile_N The tile the heuristic chose, which has no kernel that loads on this driver.
 * @param chosen The next tile tried instead.
 */
inline void reportTileFallbackOnce(int device, int64_t tile_N, int64_t chosen) {
  static std::mutex reported_mutex;
  static std::set<std::pair<int, int64_t>> reported;
  {
    std::lock_guard<std::mutex> lock(reported_mutex);
    if (!reported.insert({device, tile_N}).second) {
      return;
    }
  }
  std::fprintf(stderr,
               "[FlashInfer] tile_N %lld has no trtllm-gen kernel that loads on this driver; "
               "trying tile_N %lld (GitHub #5322)\n",
               static_cast<long long>(tile_N), static_cast<long long>(chosen));
}

/**
 * Tiles to try for a default-tactic launch, in order: the heuristic tile itself, then larger
 * tiles ascending (they hold the two-CTA kernels), then smaller tiles descending. A launch moves
 * to the next entry only when the batched-GEMM runner reports that none of the current tile's
 * kernels loads on this driver (NoLoadableKernelError, GitHub #5322); where every cubin loads
 * the first entry succeeds and the rest is never consulted.
 *
 * @param tile_N The tile resolved from the heuristic.
 * @param launchers The per-tile launchers of this MoE entry.
 * @return The tiles to try, starting with tile_N.
 */
template <typename LauncherMap>
std::vector<int64_t> tileFallbackOrder(int64_t tile_N, LauncherMap const& launchers) {
  std::vector<int64_t> tiles;
  for (auto const& entry : launchers) {
    tiles.push_back(entry.first);
  }
  std::sort(tiles.begin(), tiles.end());
  std::vector<int64_t> order{tile_N};
  for (auto t : tiles) {
    if (t > tile_N) {
      order.push_back(t);
    }
  }
  for (auto it = tiles.rbegin(); it != tiles.rend(); ++it) {
    if (*it < tile_N) {
      order.push_back(*it);
    }
  }
  return order;
}

// Validate the FC1 bias tensor against the selected BiasType. Currently only
// BiasType::None and BiasType::Mn are exercised from the flashinfer MoE path
inline void check_gemm1_bias_mn(Optional<TensorView> const& gemm1_bias,
                                batchedGemm::gemm::BiasType bias_type, int32_t num_tokens,
                                int32_t top_k, int32_t intermediate_size,
                                bool allow_bias_with_none_type = false) {
  if (bias_type == batchedGemm::gemm::BiasType::None) {
    TVM_FFI_ICHECK(allow_bias_with_none_type || !gemm1_bias.has_value())
        << "gemm1_bias must not be provided when gemm1_bias_type is None.";
    return;
  }
  TVM_FFI_ICHECK(bias_type == batchedGemm::gemm::BiasType::Mn)
      << "flashinfer MoE only supports gemm1_bias_type in {None, Mn}; got "
      << static_cast<int64_t>(bias_type);
  TVM_FFI_ICHECK(gemm1_bias.has_value())
      << "gemm1_bias must be provided when gemm1_bias_type is Mn";
  auto const& bias = gemm1_bias.value();
  TVM_FFI_ICHECK_EQ(bias.dtype(), dl_bfloat16) << "gemm1_bias must be bfloat16.";
  TVM_FFI_ICHECK_EQ(bias.ndim(), 3)
      << "gemm1_bias must have shape [num_tokens, top_k, 2 * intermediate_size].";
  TVM_FFI_ICHECK_EQ(bias.size(0), num_tokens)
      << "gemm1_bias must have shape [num_tokens, top_k, 2 * intermediate_size].";
  TVM_FFI_ICHECK_EQ(bias.size(1), top_k)
      << "gemm1_bias must have shape [num_tokens, top_k, 2 * intermediate_size].";
  TVM_FFI_ICHECK_EQ(bias.size(2), 2 * intermediate_size)
      << "gemm1_bias must have shape [num_tokens, top_k, 2 * intermediate_size].";
}

class FusedMoeLauncher {
 protected:
  /**
   * Bump allocator for the internal scratch tensors of one ordinary MoE launch.
   *
   * kAlloc keeps the historical per-call allocation. kMeasure only sums the bytes a launch would
   * carve; its tensors carry a null data pointer and must never reach a kernel. kCarve returns
   * non-owning views into a caller-owned workspace_buffer, so the caller must keep that buffer
   * alive and stream-ordered across the launch; a tensor that no longer fits is allocated per
   * call instead. Measure and carve walk the same allocation code, which is what keeps
   * trtllm_fused_moe_workspace_size() in sync with the launch. While measuring(), the prepare_*
   * code must only allocate: any device work on a measured tensor would dereference null.
   */
  class TensorAllocator {
   public:
    // Every carve starts on a 256-byte boundary: TMA descriptors need 16 B and the batched GEMM
    // workspaces were sized against the caching allocator's (>= 512 B) block alignment.
    static constexpr int64_t kAlignment = 256;

    void begin_measure() { reset(Mode::kMeasure, nullptr, 0); }
    void begin_carve(void* base, int64_t capacity) { reset(Mode::kCarve, base, capacity); }
    void end() { reset(Mode::kAlloc, nullptr, 0); }
    int64_t used() const { return used_; }
    bool measuring() const { return mode_ == Mode::kMeasure; }

    Tensor alloc(tvm::ffi::Shape shape, DLDataType dtype, DLDevice device) {
      if (mode_ == Mode::kAlloc) {
        return alloc_tensor(shape, dtype, device);
      }
      int64_t numel = 1;
      for (size_t i = 0; i < shape.size(); ++i) {
        numel *= shape[i];
      }
      int64_t const nbytes = (numel * dtype.bits * dtype.lanes + 7) / 8;
      int64_t const offset = (used_ + kAlignment - 1) / kAlignment * kAlignment;
      if (mode_ == Mode::kCarve && offset + nbytes > capacity_) {
        // A launch above the token count the buffer was sized for (such as a larger autotuning
        // bucket) allocates what does not fit; the views carved so far stay valid.
        return alloc_tensor(shape, dtype, device);
      }
      used_ = offset + nbytes;
      void* data = mode_ == Mode::kCarve ? static_cast<char*>(base_) + offset : nullptr;
      return Tensor::FromNDAlloc(ViewAlloc{data}, shape, dtype, device);
    }

   private:
    enum class Mode { kAlloc, kMeasure, kCarve };

    /** NDAllocator that aliases existing storage and never frees it. */
    struct ViewAlloc {
      void* data;
      void AllocData(DLTensor* tensor) { tensor->data = data; }
      void FreeData(DLTensor* /*tensor*/) {}
    };

    void reset(Mode mode, void* base, int64_t capacity) {
      mode_ = mode;
      base_ = base;
      capacity_ = capacity;
      used_ = 0;
    }

    Mode mode_{Mode::kAlloc};
    void* base_{nullptr};
    int64_t capacity_{0};
    int64_t used_{0};
  };

  Optional<TensorView> routing_logits;
  Optional<TensorView> routing_bias;
  TensorView hidden_states;
  Optional<TensorView> gemm1_weights;
  Optional<TensorView> gemm1_bias;
  Optional<TensorView> output1_scales_scalar;
  Optional<TensorView> output1_scales_gate_scalar;
  Optional<TensorView> gemm2_weights;
  Optional<TensorView> output2_scales_scalar;
  Optional<TensorView> per_token_scales;
  Tensor per_token_scales_fc2;
  bool use_per_channel_scaling_gemm1{false};
  bool use_per_channel_scaling_gemm2{false};

  int64_t tile_tokens_dim{};
  int64_t routing_method_type{};
  bool use_shuffled_weight{};
  batchedGemm::gemm::MatrixLayout weight_layout{batchedGemm::gemm::MatrixLayout::MajorK};
  batchedGemm::gemm::BiasType gemm1_bias_type{batchedGemm::gemm::BiasType::None};

  std::tuple<int, int> device_version;
  std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs> args;
  tensorrt_llm::kernels::trtllmgen_moe::MoE::MoEWorkspace workspace;

  btg::Dtype mDtypeAct{btg::Dtype::Bfloat16};
  btg::Dtype mDtypeWeights{btg::Dtype::Bfloat16};
  btg::Dtype mRoutingBiasDtype{
      btg::Dtype::Bfloat16};  // Dtype for expert weights in routing, based on routing bias
  btg::Dtype mRoutingLogitsDtype{btg::Dtype::Bfloat16};
  bool norm_topk_prob{true};
  ActivationType activation_type{ActivationType::Swiglu};

  // Optional routing replay output: [num_tokens, top_k] int16 tensor
  Optional<TensorView> routing_replay_out;

  int64_t intermediate_size_factor{2};

  // Internal scratch allocator and the optional caller-owned buffer it carves from.
  TensorAllocator scratch_;
  Optional<TensorView> workspace_buffer_;

  /** Allocate one internal scratch tensor; see TensorAllocator for the per-call modes. */
  Tensor _alloc_tensor(tvm::ffi::Shape shape, DLDataType dtype, DLDevice device) {
    return scratch_.alloc(shape, dtype, device);
  }

 public:
  // Constructor that initializes all TensorView members
  FusedMoeLauncher(const Optional<TensorView>& routing_logits,
                   const Optional<TensorView>& routing_bias, const TensorView& hidden_states,
                   const Optional<TensorView>& gemm1_weights,
                   const Optional<TensorView>& gemm1_bias,
                   const Optional<TensorView>& output1_scales_scalar,
                   const Optional<TensorView>& output1_scales_gate_scalar,
                   const Optional<TensorView>& gemm2_weights,
                   const Optional<TensorView>& output2_scales_scalar,
                   const Optional<TensorView>& per_token_scales,
                   RoutingInputMode routing_input_mode = RoutingInputMode::FromLogits)
      : routing_input_mode_(routing_input_mode),
        routing_logits(routing_logits),
        routing_bias(routing_bias),
        hidden_states(hidden_states),
        gemm1_weights(gemm1_weights),
        gemm1_bias(gemm1_bias),
        output1_scales_scalar(output1_scales_scalar),
        output1_scales_gate_scalar(output1_scales_gate_scalar),
        gemm2_weights(gemm2_weights),
        output2_scales_scalar(output2_scales_scalar),
        per_token_scales(per_token_scales),
        tile_tokens_dim{},
        routing_method_type{},
        use_shuffled_weight{},
        weight_layout{batchedGemm::gemm::MatrixLayout::MajorK},
        mDtypeAct{btg::Dtype::Bfloat16},
        mDtypeWeights{btg::Dtype::Bfloat16},
        activation_type{ActivationType::Swiglu},
        intermediate_size_factor{2} {}

 public:
  void set_routing_replay_out(const Optional<TensorView>& replay_out) {
    routing_replay_out = replay_out;
  }

  /** Carve the scratch of the next ordinary run() from a caller-owned 1-D byte buffer. */
  void set_workspace_buffer(Optional<TensorView> const& buffer) { workspace_buffer_ = buffer; }

  /**
   * Scratch footprint of an ordinary run() of this tile, measured by the allocation code itself.
   * With tactic=-1, use the tile's default configuration and return 0 for unsupported tiles.
   * An explicit tactic measures that configuration, returning 0 if it cannot run.
   * Every shipped batched-GEMM config needs a zero-byte workspace, so the default
   * configuration currently represents all configurations of a tile.
   */
  int64_t measure_workspace_size(int64_t tactic = -1) {
    scratch_.begin_measure();
    // Routing initializes mode flags (including DeepSeek FP8) used to select the runner.
    // Match run()'s ordering, while counting routing scratch without device work.
    prepare_routing();
    try {
      prepare_moe_runner(tactic);
    } catch (std::exception const&) {
      // Some advertised tiles have no kernels, or no valid tactic, for this problem; run()
      // would reject them the same way.
      scratch_.end();
      return 0;
    }
    prepare_moe(tactic);
    int64_t const bytes = scratch_.used();
    scratch_.end();
    return bytes;
  }

 protected:
  // Initialize common data necessary for later.
  // May throw exception from TVM_FFI_ICHECK.
  void init_common(std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>&& args,
                   int64_t tile_tokens_dim, int64_t routing_method_type, bool use_shuffled_weight,
                   int64_t weight_layout, ActivationType activation_type, int64_t gemm1_bias_type,
                   bool norm_topk_prob = true);

  // Routing logits [num_tokens, num_experts]
  void check_routing_logits() const {
    if (routing_logits.has_value()) {
      // Check shape
      TVM_FFI_ICHECK_EQ(routing_logits.value().ndim(), 2) << "routing_logits must be 2D.";
      TVM_FFI_ICHECK_EQ(routing_logits.value().size(0), hidden_states.size(0))
          << "routing_logits and hidden_states must have the same number of tokens.";
      TVM_FFI_ICHECK_EQ(routing_logits.value().size(1), args->num_experts)
          << "routing_logits dim1 must match num_experts.";

      // Check dtype
      TVM_FFI_ICHECK(routing_logits.value().dtype() == dl_float32 ||
                     routing_logits.value().dtype() == dl_bfloat16)
          << "routing_logits must be float or bfloat16.";
    }
  }

  // Empty placeholder tensors may still carry a non-null data_ptr.
  static bool has_precomputed(TensorView const& tensor) {
    return tensor.ndim() == 2 && tensor.size(0) > 0;
  }

  static btg::Dtype expert_weights_dtype(TensorView const& weights) {
    return weights.dtype() == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;
  }

  bool is_unpacked_routing() const {
    return routing_input_mode_ == RoutingInputMode::UnpackedPrecomputed;
  }

  int32_t* unpacked_expert_ids(TensorView const& indices) const {
    return is_unpacked_routing() ? static_cast<int32_t*>(const_cast<void*>(indices.data_ptr()))
                                 : nullptr;
  }

  virtual int32_t* precomputed_expert_ids() const { return nullptr; }

  RoutingInputMode routing_input_mode_;

  // Routing bias [num_experts]
  void check_routing_bias_shape() const {
    if (routing_bias.has_value()) {
      TVM_FFI_ICHECK(routing_bias.value().dtype() == dl_bfloat16 ||
                     routing_bias.value().dtype() == dl_float32)
          << "routing_bias must be bfloat16 or float.";
      TVM_FFI_ICHECK_EQ(routing_bias.value().ndim(), 1) << "routing_bias must be 1D.";
      TVM_FFI_ICHECK_EQ(routing_bias.value().size(0), args->num_experts)
          << "routing_bias has incorrect shape.";
    }
  }

  // Hidden states [num_tokens, hidden_size]
  void check_hidden_states_shape() const {
    TVM_FFI_ICHECK_EQ(hidden_states.ndim(), 2) << "hidden_states must be 2D.";
    TVM_FFI_ICHECK_EQ(hidden_states.size(1), args->intermediate_size)
        << "hidden_states has incorrect shape.";
  }

  // GEMM2's N, mirroring getGemm2OutputHiddenSize() in trtllm_fused_moe_runner.cu:
  // hidden_size_output narrows the GEMM only when the caller also supplied valid dims. Without
  // them a caller may hand in an `output` narrower than hidden_size (the pre-existing NVFP4
  // contract) while the FC2 weights still describe the full padded hidden_size, so GEMM2 keeps
  // the full N there and finalize truncates instead. Tactic selection must use the same value.
  //
  // With valid dims this is roundUp(valid_hidden_size, 128) -- see moe_hidden_size_output() -- and
  // is deliberately WIDER than the caller-visible output (valid_hidden_size). GPT-OSS: 2944 here,
  // 2880 output width.
  int32_t gemm2_output_hidden_size() const {
    return args->valid_hidden_size.has_value()
               ? args->hidden_size_output.value_or(args->hidden_size)
               : args->hidden_size;
  }

  // GEMM1 or GEMM2 weights [num_experts, M, K] or [num_experts, K/block_k, M, block_k]
  //
  // Only called for the launchers whose gemm2 weights actually follow `weight_layout`. That
  // member describes GEMM1; on the FP4 / MXINT4 routed paths GEMM2's weights do not share it
  // (they arrive 3-D where weight_layout says BlockMajorK), so calling this for their gemm2
  // would reject valid inputs. See the PR discussion for why the reviewer-requested extension
  // to those launchers needs a per-GEMM layout first.
  void check_weights_shape(std::string which_weights) const {
    if (which_weights != "gemm1" && which_weights != "gemm2") {
      TVM_FFI_LOG_AND_THROW(InternalError) << "Internal error: which_weights = " << which_weights;
    }
    auto const& optional_weights = (which_weights == "gemm1") ? gemm1_weights : gemm2_weights;
    TVM_FFI_ICHECK(optional_weights.has_value())
        << which_weights << " weights are required for the fused MoE path.";
    TensorView weights = optional_weights.value();

    int64_t Mn = 0, K = 0;
    if (weight_layout == batchedGemm::gemm::MatrixLayout::MajorK) {
      // MajorK [num_experts, M, K]
      TVM_FFI_ICHECK_EQ(weights.ndim(), 3) << which_weights << " weights must be [experts, M, K].";
      Mn = weights.size(1);
      K = weights.size(2);
    } else if (weight_layout == batchedGemm::gemm::MatrixLayout::BlockMajorK) {
      // BlockMajorK [num_experts, K/block_k, M, block_k]
      TVM_FFI_ICHECK_EQ(weights.ndim(), 4)
          << which_weights << " weights must be [experts, K/block_k, M, block_k].";
      Mn = weights.size(2);
      int64_t block_k = weights.size(3);
      K = weights.size(1) * block_k;
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError)
          << "Unsupported weight_layout: " << (int)weight_layout;
    }
    if (which_weights == "gemm1") {
      // Gated MoE activations (e.g. Swiglu/Geglu) pack gate+up projections in GEMM1,
      // so Mn = 2 * intermediate_size and must be even.
      if (intermediate_size_factor == 2) {
        TVM_FFI_ICHECK_EQ(Mn % 2, 0) << which_weights << " weights Mn dimension must be even.";
      }
      // Non-gated activations (e.g. Relu2) use a single projection in GEMM1,
      // so Mn = intermediate_size. This check covers both gated and non-gated cases.
      TVM_FFI_ICHECK_EQ(args->intermediate_size * intermediate_size_factor, Mn)
          << "intermediate_size has incorrect shape.";
      TVM_FFI_ICHECK_EQ(K, hidden_states.size(1))
          << which_weights << " weights K dimension must be equal to hidden_size.";
    } else if (which_weights == "gemm2") {
      // The FC2 weights are laid out for GEMM2's N -- roundUp(valid_hidden_size, 128) when valid
      // dims are given -- NOT for the (narrower) caller output width; see
      // gemm2_output_hidden_size(). Comparing against the output width instead would reject
      // correctly shaped GPT-OSS weights (2944 vs 2880).
      TVM_FFI_ICHECK_EQ(Mn, gemm2_output_hidden_size())
          << which_weights << " weights M dimension must be equal to GEMM2's output hidden size.";
      // GEMM2 always consumes the post-activation hidden of size intermediate_size.
      TVM_FFI_ICHECK_EQ(K, args->intermediate_size)
          << which_weights << " weights K dimension must be equal to intermediate_size.";
    }
    if (args->num_fused_shared_experts > 0) {
      TVM_FFI_ICHECK_EQ(weights.size(0), args->local_num_experts + args->num_fused_shared_experts)
          << which_weights
          << " weights dim 0 must be local_num_experts + num_fused_shared_experts.";
    }
  }

  void check_optional_per_expert_float_tensor(Optional<TensorView> const& tensor,
                                              std::string const& tensor_name) const {
    if (!tensor.has_value()) {
      return;
    }
    auto const& value = tensor.value();
    TVM_FFI_ICHECK(value.device().device_type == kDLCUDA)
        << tensor_name << " must be a CUDA tensor.";
    TVM_FFI_ICHECK(value.device().device_id == hidden_states.device().device_id)
        << tensor_name << " must be on the same device as hidden_states.";
    TVM_FFI_ICHECK_EQ(value.dtype(), dl_float32) << tensor_name << " must be float32.";
    TVM_FFI_ICHECK_EQ(value.ndim(), 1) << tensor_name << " must be 1D.";
    // The batched GEMM indexes per-expert tensors by local batch entry, and fused
    // shared experts occupy the rows after the routed local experts, so the tensor
    // must cover local_num_experts + num_fused_shared_experts rows.
    TVM_FFI_ICHECK_EQ(value.size(0), args->local_num_experts + args->num_fused_shared_experts)
        << tensor_name << " must have shape [local_num_experts + num_fused_shared_experts].";
    TVM_FFI_ICHECK(value.IsContiguous()) << tensor_name << " must be contiguous.";
  }

  void check_routing_common() const {
    TVM_FFI_ICHECK(args->top_k > 0 && args->top_k <= args->num_experts)
        << "top_k must be between 1 and num_experts";
    TVM_FFI_ICHECK(args->local_num_experts > 0 && args->local_num_experts <= args->num_experts)
        << "local_num_experts must be between 1 and num_experts";
    TVM_FFI_ICHECK(args->local_expert_offset >= 0 &&
                   args->local_expert_offset + args->local_num_experts <= args->num_experts)
        << "expert offset and count must be within valid range";

    check_routing_logits();

    if (routing_bias.has_value()) {
      check_routing_bias_shape();
    }
  }

  // Routing phase workspace tensors (allocated in prepare_routing() or prepare_routing_common())
  Tensor num_tokens_per_expert;
  Tensor total_num_padded_tokens;
  Tensor expanded_idx_to_permuted_idx;
  Tensor permuted_idx_to_token_idx;
  Optional<Tensor> permuted_idx_to_expanded_idx;
  // Launcher-owned routing weights, returned by run() on the do_finalize=false
  // rows. Stays absent when a derived launcher borrows a caller-supplied buffer
  // instead, in which case only workspace.expert_weights points at it and the
  // caller must substitute its own buffer for that slot.
  Optional<Tensor> expert_weights;
  Tensor expert_indexes;
  Tensor expert_count_histogram;
  Tensor cta_idx_xy_to_batch_idx;
  Tensor cta_idx_xy_to_mn_limit;
  Tensor num_non_exiting_ctas;

  void* permuted_idx_to_expanded_idx_ptr() const {
    return permuted_idx_to_expanded_idx.has_value()
               ? permuted_idx_to_expanded_idx.value().data_ptr()
               : nullptr;
  }

  void prepare_routing_common() {
    int32_t const totalExpertsPerToken = args->top_k + args->num_fused_shared_experts;
    int32_t const totalNumExperts = args->num_experts + args->num_fused_shared_experts;

    // Allocate routing phase workspace tensors
    num_tokens_per_expert = _alloc_tensor({totalNumExperts}, dl_int32, hidden_states.device());
    int32_t max_num_padded_tokens =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::getMaxPermutedPaddedCount(
            args->num_tokens, totalExpertsPerToken, totalNumExperts, tile_tokens_dim);

    total_num_padded_tokens = _alloc_tensor({1}, dl_int32, hidden_states.device());

    expanded_idx_to_permuted_idx =
        _alloc_tensor({args->num_tokens * totalExpertsPerToken}, dl_int32, hidden_states.device());

    // WAR: the routed batched-GEMM kernels read one int32 past the end of the route map.
    // TODO: drop the +1 once the fixed kernel cubins land.
    permuted_idx_to_token_idx =
        _alloc_tensor({max_num_padded_tokens + 1}, dl_int32, hidden_states.device());

    if (gemm1_bias_type == batchedGemm::gemm::BiasType::Mn) {
      permuted_idx_to_expanded_idx =
          _alloc_tensor({max_num_padded_tokens}, dl_int32, hidden_states.device());
    }

    expert_indexes =
        _alloc_tensor({args->num_tokens, totalExpertsPerToken}, dl_int32, hidden_states.device());

    // expert_weights allocation should be done by derived class since data type could vary

    int64_t const size_of_expert_count_histogram = std::max(totalNumExperts * 2, 256 * 2);
    expert_count_histogram = _alloc_tensor({size_of_expert_count_histogram},
                                           dl_int32,  // 256 is the max number of threads per block
                                                      // and max number of experts
                                           hidden_states.device());

    int32_t max_num_ctas = tensorrt_llm::kernels::trtllmgen_moe::Routing::getMaxNumCtasInBatchDim(
        args->num_tokens, totalExpertsPerToken, totalNumExperts, tile_tokens_dim);

    cta_idx_xy_to_batch_idx = _alloc_tensor({max_num_ctas}, dl_int32, hidden_states.device());

    cta_idx_xy_to_mn_limit = _alloc_tensor({max_num_ctas}, dl_int32, hidden_states.device());

    num_non_exiting_ctas = _alloc_tensor({1}, dl_int32, hidden_states.device());

    workspace.total_num_padded_tokens = static_cast<int*>(total_num_padded_tokens.data_ptr());
    workspace.total_max_padded_tokens = max_num_padded_tokens;
    workspace.ProjUpTileN = tile_tokens_dim;
    workspace.routing_expert_indexes = static_cast<int*>(expert_indexes.data_ptr());
    workspace.permuted_idx_size = static_cast<int*>(total_num_padded_tokens.data_ptr());
    workspace.expanded_idx_to_permuted_idx =
        static_cast<int*>(expanded_idx_to_permuted_idx.data_ptr());
    workspace.permuted_idx_to_token_idx = static_cast<int*>(permuted_idx_to_token_idx.data_ptr());
    workspace.permuted_idx_to_expanded_idx = static_cast<int*>(permuted_idx_to_expanded_idx_ptr());
    // workspace.expert_weights will be set by derived class after expert_weights allocation
    workspace.cta_idx_xy_to_batch_idx = static_cast<int*>(cta_idx_xy_to_batch_idx.data_ptr());
    workspace.cta_idx_xy_to_mn_limit = static_cast<int*>(cta_idx_xy_to_mn_limit.data_ptr());
    workspace.num_non_exiting_ctas = static_cast<int*>(num_non_exiting_ctas.data_ptr());
  }

  void check_moe_common(bool allow_bias_with_none_type = false) const {
    TVM_FFI_ICHECK(
        activation_type != ActivationType::ClampedRelu2 ||
        (((mDtypeAct == btg::Dtype::MxE4m3 && mDtypeWeights == btg::Dtype::MxE4m3) ||
          (mDtypeAct == btg::Dtype::Bfloat16 && mDtypeWeights == btg::Dtype::Bfloat16)) &&
         !args->mUseDeepSeekFp8))
        << "TRTLLM ClampedRelu2 requires BF16 or MXFP8.";
    // Hidden states [num_tokens, hidden_size]
    TVM_FFI_ICHECK_EQ(hidden_states.ndim(), 2) << "hidden_states must be 2D.";
    check_gemm1_bias_mn(gemm1_bias, gemm1_bias_type, args->num_tokens, args->top_k,
                        args->intermediate_size, allow_bias_with_none_type);
  }

  // MoE computation phase workspace tensors (allocated in prepare_moe() or prepare_moe_common())
  Tensor gemm1_output;
  Tensor activation_output;
  Tensor gemm2_output;
  Tensor workspace_fc1;
  Tensor workspace_fc2;
  Optional<Tensor> output;
  int64_t moe_tactic{-1};
  // SMs per locality domain when the GEMMs run localized across the GPU's domains; 0 otherwise.
  int32_t localized_sm_count_{0};
  // Non-owning; points into the thread-local runner cache in prepare_moe_common().
  tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner* moe_runner{nullptr};

  /** Resolve and retain the typed MoE runner for one complete tactic. */
  void prepare_moe_runner(int64_t& moe_tactic) {
    using RunnerType = tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner;
    bool usePerTokenScalingGemm1 = per_token_scales.has_value() || args->mUseRoutingScalesOnInput;
    bool usePerTokenScalingGemm2 = per_token_scales.has_value() &&
                                   (mDtypeAct == btg::Dtype::E2m1 || use_per_channel_scaling_gemm2);
    // For FP8 block-scale (E4m3 activations, E4m3 weights) with DeepSeek FP8 and no
    // gemm1 bias, use the weights-only Runner constructor to match the original kernel
    // path and numerics. DSFp8 + biasMn routes through the unified constructor below
    // (which accepts gemm1_bias_type).
    bool const useWeightsOnlyConstructor =
        this->mDtypeAct == btg::Dtype::E4m3 && this->mDtypeWeights == btg::Dtype::E4m3 &&
        args->mUseDeepSeekFp8 && args->gemm1_bias_type == batchedGemm::gemm::BiasType::None;
    bool const usePerChannelScalingGemm1 = use_per_channel_scaling_gemm1;
    bool const usePerChannelScalingGemm2 = use_per_channel_scaling_gemm2;

    // A Runner contains only constructor-derived kernel metadata and config indices. Reuse it on
    // the same host thread instead of rebuilding and filtering the global config table per call.
    std::tuple const runnerKey{static_cast<int64_t>(this->mDtypeAct),
                               static_cast<int64_t>(this->mDtypeWeights),
                               args->mUseDeepSeekFp8,
                               static_cast<int32_t>(tile_tokens_dim),
                               static_cast<int64_t>(this->activation_type),
                               this->use_shuffled_weight,
                               static_cast<int64_t>(this->weight_layout),
                               static_cast<int64_t>(args->gemm1_bias_type),
                               usePerTokenScalingGemm1,
                               usePerTokenScalingGemm2,
                               usePerChannelScalingGemm1,
                               usePerChannelScalingGemm2,
                               useWeightsOnlyConstructor,
                               std::get<0>(device_version),
                               std::get<1>(device_version),
                               hidden_states.device().device_id};
    using RunnerCacheKey = std::remove_const_t<decltype(runnerKey)>;
    static thread_local std::map<RunnerCacheKey, RunnerType> runnerCache;

    auto runnerIt = runnerCache.find(runnerKey);
    if (runnerIt == runnerCache.end()) {
      if (useWeightsOnlyConstructor) {
        runnerIt =
            runnerCache
                .try_emplace(runnerKey, this->mDtypeWeights, args->mUseDeepSeekFp8,
                             static_cast<int32_t>(tile_tokens_dim), this->use_shuffled_weight,
                             this->weight_layout, usePerTokenScalingGemm1, usePerTokenScalingGemm2,
                             usePerChannelScalingGemm1, usePerChannelScalingGemm2)
                .first;
      } else {
        runnerIt =
            runnerCache
                .try_emplace(runnerKey, this->mDtypeAct, this->mDtypeWeights, args->mUseDeepSeekFp8,
                             static_cast<int32_t>(tile_tokens_dim), this->activation_type,
                             this->use_shuffled_weight, this->weight_layout, args->gemm1_bias_type,
                             usePerTokenScalingGemm1, usePerTokenScalingGemm2,
                             usePerChannelScalingGemm1, usePerChannelScalingGemm2)
                .first;
      }
    }
    moe_runner = &runnerIt->second;

    int32_t const effectiveTopK = args->top_k + args->num_fused_shared_experts;
    int32_t const effectiveLocalExperts = args->local_num_experts + args->num_fused_shared_experts;

    // Tactic validity is keyed on GEMM2's N, so this must be the same width the runner will
    // launch GEMM2 with, not the raw hidden_size_output. See gemm2_output_hidden_size().
    auto const hidden_size_output = gemm2_output_hidden_size();
    if (localized_sm_count_ > 0) {
      // A localized launch runs each GEMM at its per-domain half shape, so the tactic is chosen
      // and checked against those shapes rather than the full ones.
      if (moe_tactic == -1) {
        auto const valid = moe_runner->getValidLocalizedConfigIndices(
            effectiveTopK, args->hidden_size, args->intermediate_size, effectiveLocalExperts,
            args->num_tokens, localized_sm_count_);
        FLASHINFER_CHECK(!valid.empty(), "No MoE tactic for tile_N=", tile_tokens_dim,
                         " can run localized on ", localized_sm_count_, " SMs per domain.");
        moe_tactic = valid.front();
      }
      FLASHINFER_CHECK(moe_runner->isValidLocalizedConfigIndex(
                           moe_tactic, effectiveTopK, args->hidden_size, args->intermediate_size,
                           effectiveLocalExperts, args->num_tokens, localized_sm_count_),
                       "MoE tactic ", moe_tactic, " for tile_N=", tile_tokens_dim,
                       " cannot run localized. This often indicates a tactic tuned for the "
                       "non-localized path.");
      this->moe_tactic = moe_tactic;
      return;
    }
    if (moe_tactic == -1) {
      moe_tactic = moe_runner->getDefaultValidConfigIndex(
          effectiveTopK, args->hidden_size, args->intermediate_size, effectiveLocalExperts,
          args->num_tokens, hidden_size_output);
    }
    FLASHINFER_CHECK(moe_runner->isValidConfigIndex(moe_tactic, effectiveTopK, args->hidden_size,
                                                    args->intermediate_size, effectiveLocalExperts,
                                                    args->num_tokens, hidden_size_output),
                     "Invalid MoE tactic ", moe_tactic, " for tile_N=", tile_tokens_dim,
                     ". This often indicates a stale or mismatched autotuner cache entry.");
    this->moe_tactic = moe_tactic;
  }

  /** Allocate the FC workspaces required by the resolved complete tactic. */
  void prepare_moe_common(int64_t& moe_tactic) {
    prepare_moe_runner(moe_tactic);
    auto workspace_sizes = moe_runner->getWorkspaceSizeInBytes(*args, moe_tactic);
    workspace_fc1 = _alloc_tensor({std::get<0>(workspace_sizes)}, dl_int8, hidden_states.device());
    workspace_fc2 = _alloc_tensor({std::get<1>(workspace_sizes)}, dl_int8, hidden_states.device());
    workspace.bmm1_workspace = workspace_fc1.data_ptr();
    workspace.bmm2_workspace = workspace_fc2.data_ptr();
  }

  /** Carve this launch's scratch from the caller-owned workspace_buffer, if one is attached. */
  void bind_workspace_buffer(bool return_activation_output) {
    if (!workspace_buffer_.has_value()) {
      return;
    }
    // Intermediates returned to the caller would alias the next launch that shares the buffer.
    TVM_FFI_ICHECK(args->do_finalize && !return_activation_output)
        << "workspace_buffer requires do_finalize=True and is incompatible with "
           "gemm1_lora_delta, because returned intermediates cannot live in a shared workspace.";
    auto const& buffer = workspace_buffer_.value();
    TVM_FFI_ICHECK(buffer.dtype() == dl_uint8 || buffer.dtype() == dl_int8)
        << "workspace_buffer dtype must be uint8 or int8, got " << buffer.dtype();
    TVM_FFI_ICHECK_EQ(buffer.ndim(), 1)
        << "workspace_buffer must be 1-D, got ndim=" << buffer.ndim();
    TVM_FFI_ICHECK(buffer.IsContiguous()) << "workspace_buffer must be contiguous.";
    TVM_FFI_ICHECK(buffer.device().device_type == kDLCUDA &&
                   buffer.device().device_id == hidden_states.device().device_id)
        << "workspace_buffer must be on the same CUDA device as hidden_states.";
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(buffer.data_ptr()) % TensorAllocator::kAlignment,
                      0)
        << "workspace_buffer must be " << TensorAllocator::kAlignment
        << "-byte aligned (torch.empty on CUDA satisfies this).";
    scratch_.begin_carve(buffer.data_ptr(), buffer.size(0));
  }

  /** Bind one tile's graph-stable routing metadata to the common MoE workspace. */
  void bind_routing_metadata(RoutingMetadataBuffers const& metadata) {
    metadata.bind(workspace, tile_tokens_dim);
  }

 public:
  virtual void check_routing() const = 0;
  virtual void prepare_routing() = 0;
  virtual void check_moe() const = 0;
  virtual void prepare_moe(int64_t& moe_tactic) = 0;

  // Main entry point for all the executions.
  // Do initializations prior to calling this as the initializations are different for bf16, fp8 and
  // fp4. The executions are non-blocking by default.
  //
  // Return-array layout depending on (do_finalize, return_activation_output):
  //
  // | do_finalize | return_activation_output | Returned tensors                                  |
  // |-------------|--------------------------|---------------------------------------------------|
  // | true  | false | [output]                                                                   |
  // | true  | true  | [output, expanded_idx_to_permuted_idx, gemm1_output]                       |
  // | false | false | [gemm2_output, expert_weights, expanded_idx_to_permuted_idx]               |
  // | false | true  | [gemm2_output, expert_weights, expanded_idx_to_permuted_idx, gemm1_output] |
  //
  // The `gemm1_output` slot carries the post-activation FC1 output with shape
  // [num_padded_tokens, intermediate_size].
  //
  // `expanded_idx_to_permuted_idx` is appended whenever a permuted-layout
  // tensor (`gemm2_output` or `gemm1_output`) is returned, so the caller can
  // always unpermute back to (token, slot) order.
  virtual MoeRunResultBuffers run(int64_t moe_tactic, bool enable_pdl = true,
                                  bool use_routing_scales_on_input = false,
                                  bool use_deep_seek_fp8 = false,
                                  bool return_activation_output = false) {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    check_routing();
    bind_workspace_buffer(return_activation_output);
    prepare_routing();

    // Execute routing
    RoutingRunner routing_runner(tile_tokens_dim);
    cudaStream_t routing_stream = get_stream(hidden_states.device());

    int32_t* expert_ids_param = precomputed_expert_ids();

    int16_t* replay_ptr = nullptr;
    if (routing_replay_out.has_value()) {
      replay_ptr = reinterpret_cast<int16_t*>(routing_replay_out.value().data_ptr());
    }

    routing_runner.run(
        args->routing_logits, args->routing_bias, args->num_tokens, args->num_experts, args->top_k,
        args->num_fused_shared_experts, args->n_group, args->topk_group, args->local_expert_offset,
        args->local_num_experts, args->routed_scaling_factor, workspace.routing_expert_indexes,
        static_cast<int*>(expert_count_histogram.data_ptr()),
        static_cast<int*>(total_num_padded_tokens.data_ptr()),
        static_cast<int*>(expanded_idx_to_permuted_idx.data_ptr()),
        workspace.permuted_idx_to_expanded_idx,
        static_cast<int*>(permuted_idx_to_token_idx.data_ptr()), expert_ids_param,
        workspace.expert_weights, static_cast<int*>(num_tokens_per_expert.data_ptr()),
        static_cast<int*>(cta_idx_xy_to_batch_idx.data_ptr()),
        static_cast<int*>(cta_idx_xy_to_mn_limit.data_ptr()),
        static_cast<int*>(num_non_exiting_ctas.data_ptr()), args->mDtypeElt, mRoutingBiasDtype,
        use_routing_scales_on_input, use_deep_seek_fp8,
        static_cast<RoutingMethodType>(routing_method_type), routing_stream, mRoutingLogitsDtype,
        norm_topk_prob, replay_ptr, enable_pdl, args->num_active_tokens_ptr);

    check_moe();
    prepare_moe(moe_tactic);

    cudaStream_t moe_stream = get_stream(hidden_states.device());
    moe_runner->run(*args, workspace, hidden_states.device().device_id, moe_stream, moe_tactic,
                    enable_pdl);

    MoeRunResultBuffers result(args->do_finalize,
                               args->do_finalize ? output : Optional<Tensor>(gemm2_output));
    if (!args->do_finalize) {
      result.expert_weights = FusedMoeLauncher::expert_weights;
    }
    // Always surface the permutation map when the caller gets any
    // permuted-layout buffer back, so gemm1/gemm2 outputs can be reordered.
    if (!args->do_finalize || return_activation_output) {
      result.expanded_to_permuted_indices = expanded_idx_to_permuted_idx;
    }
    if (return_activation_output) {
      result.activation_output = gemm1_output;
    }
    return result;
  }
};

void FusedMoeLauncher::init_common(
    std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>&& args,
    int64_t tile_tokens_dim, int64_t routing_method_type, bool use_shuffled_weight,
    int64_t weight_layout, ActivationType activation_type, int64_t gemm1_bias_type,
    bool norm_topk_prob) {
  // Check devicearchitecture: Blackwell (SM 10.x) required
  auto device = hidden_states.device().device_id;
  int major = 0, minor = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
  TVM_FFI_ICHECK(major == 10 || major == 12)
      << "MoE kernel requires SM 10.x or SM 12.x architecture. Current device has SM " << major
      << minor;
  this->device_version = std::make_tuple(major, minor);

  args->routing_logits = routing_logits.has_value() ? routing_logits.value().data_ptr() : nullptr;
  args->routing_bias = routing_bias.has_value() ? routing_bias.value().data_ptr() : nullptr;
  args->hidden_states = hidden_states.data_ptr();
  args->gemm1_weights = gemm1_weights.has_value() ? gemm1_weights.value().data_ptr() : nullptr;
  args->gemm2_weights = gemm2_weights.has_value() ? gemm2_weights.value().data_ptr() : nullptr;
  args->gemm1_bias = gemm1_bias.has_value() ? gemm1_bias.value().data_ptr() : nullptr;
  auto bias_type_enum = static_cast<batchedGemm::gemm::BiasType>(gemm1_bias_type);
  args->gemm1_bias_type = bias_type_enum;

  // Fused shared experts do not yet support expert parallelism (EP).
  //
  // The routing kernel assigns each fused shared expert the global id
  // (num_experts + k) and the permutation pipeline maps a global expert id to a
  // weight-tensor row as (global_id - local_expert_offset) (see
  // include/flashinfer/trtllm/fused_moe/RoutingKernel.cuh). A shared expert
  // therefore lands at its intended local row (local_num_experts + k) only when
  // local_expert_offset + local_num_experts == num_experts, i.e. when every
  // routed expert is local to this rank. Under EP (local_expert_offset > 0, or
  // local_num_experts < num_experts) this silently produces wrong results, so
  // reject it explicitly until the kernel learns to map the shared-expert id
  // range independently of the routed-expert window.
  TVM_FFI_ICHECK(args->num_fused_shared_experts == 0 ||
                 (args->local_expert_offset == 0 && args->local_num_experts == args->num_experts))
      << "Fused shared experts (num_fused_shared_experts > 0) are currently only supported "
         "without expert parallelism, i.e. local_expert_offset == 0 and "
         "local_num_experts == num_experts. Got num_fused_shared_experts="
      << args->num_fused_shared_experts << ", local_expert_offset=" << args->local_expert_offset
      << ", local_num_experts=" << args->local_num_experts << ", num_experts=" << args->num_experts
      << ".";

  this->args = std::move(args);
  this->tile_tokens_dim = tile_tokens_dim;
  this->routing_method_type = routing_method_type;
  this->use_shuffled_weight = use_shuffled_weight;
  TVM_FFI_ICHECK(0 <= weight_layout && weight_layout <= 2)
      << "the value of weight_layout is not recognized";
  this->weight_layout = static_cast<batchedGemm::gemm::MatrixLayout>(weight_layout);
  this->activation_type = activation_type;
  this->args->activation_type = activation_type;
  this->intermediate_size_factor = isGatedActivation(activation_type) ? 2 : 1;
  this->norm_topk_prob = norm_topk_prob;
  this->gemm1_bias_type = bias_type_enum;
}

class Bf16MoeLauncher : public FusedMoeLauncher {
 public:
  static constexpr std::array<int32_t, 5> mSupportedTileNums = {8, 16, 32, 64, 128};

  Bf16MoeLauncher(Optional<TensorView> const& routing_logits,
                  Optional<TensorView> const& routing_bias, TensorView const& expert_indices,
                  TensorView const& expert_weights, TensorView const& hidden_states,
                  TensorView const& gemm1_weights, TensorView const& gemm2_weights,
                  Optional<TensorView> const& gemm1_bias, Optional<TensorView> const& gemm1_alpha,
                  Optional<TensorView> const& gemm1_beta,
                  Optional<TensorView> const& gemm1_clamp_limit,
                  RoutingInputMode routing_input_mode)
      : FusedMoeLauncher(routing_logits, routing_bias, hidden_states, gemm1_weights, gemm1_bias,
                         Optional<TensorView>(), Optional<TensorView>(), gemm2_weights,
                         Optional<TensorView>(), Optional<TensorView>(), routing_input_mode),
        expert_indices(expert_indices),
        expert_weights(expert_weights),
        gemm1_alpha(gemm1_alpha),
        gemm1_beta(gemm1_beta),
        gemm1_clamp_limit(gemm1_clamp_limit) {}

  void init(std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>&& args,
            int64_t tile_tokens_dim, int64_t routing_method_type, bool use_shuffled_weight,
            int64_t weight_layout, ActivationType activation_type, int64_t gemm1_bias_type,
            bool norm_topk_prob = true) {
    FusedMoeLauncher::init_common(std::move(args), tile_tokens_dim, routing_method_type,
                                  use_shuffled_weight, weight_layout, activation_type,
                                  gemm1_bias_type, norm_topk_prob);
  }

  void check_routing() const override {
    FusedMoeLauncher::check_routing_common();
    if (has_precomputed(expert_indices)) {
      TVM_FFI_ICHECK_EQ(expert_indices.ndim(), 2) << "expert_indices must be 2D.";
      TVM_FFI_ICHECK_EQ(expert_indices.size(0), hidden_states.size(0))
          << "expert_indices and hidden_states must have same number of tokens.";
      TVM_FFI_ICHECK_EQ(expert_indices.size(1), args->top_k)
          << "expert_indices dim1 must match top_k.";
      TVM_FFI_ICHECK_EQ(expert_indices.dtype(), dl_int32) << "expert_indices must be int32.";
    }
    if (is_unpacked_routing()) {
      TVM_FFI_ICHECK(has_precomputed(expert_indices))
          << "expert_indices must be a 2D [num_tokens, top_k] tensor for unpacked precomputed "
             "routing.";
      TVM_FFI_ICHECK(expert_weights.dtype() == dl_bfloat16 || expert_weights.dtype() == dl_float32)
          << "expert_weights must be bfloat16 or float32 for unpacked precomputed routing.";
      TVM_FFI_ICHECK_EQ(expert_weights.ndim(), 2) << "expert_weights must be 2D.";
      TVM_FFI_ICHECK_EQ(expert_weights.size(0), hidden_states.size(0))
          << "expert_weights and hidden_states must have same number of tokens.";
      TVM_FFI_ICHECK_EQ(expert_weights.size(1), args->top_k)
          << "expert_weights dim1 must match top_k.";
    }

    // TODO n_group, topk_group validation?
  }

  void prepare_routing() override {
    FusedMoeLauncher::prepare_routing_common();

    args->mDtypeElt = btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = false;

    // Set expert weights dtype based on routing bias
    auto const routing_bias_dtype =
        routing_bias.has_value() ? routing_bias.value().dtype() : dl_bfloat16;
    mRoutingBiasDtype = routing_bias_dtype == dl_bfloat16 ? btg::Dtype::Bfloat16 : btg::Dtype::Fp32;

    auto const routing_logits_dtype =
        routing_logits.has_value() ? routing_logits.value().dtype() : dl_bfloat16;
    mRoutingLogitsDtype =
        routing_logits_dtype == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;

    bool has_precomputed_indices = has_precomputed(expert_indices);
    if (has_precomputed_indices) {
      // Use expert_indices directly
      workspace.routing_expert_indexes =
          static_cast<int*>(const_cast<void*>(expert_indices.data_ptr()));
    }
    bool has_precomputed_weights = has_precomputed(expert_weights);
    if (has_precomputed_weights) {
      if (is_unpacked_routing()) {
        args->mDtypeExpW = expert_weights_dtype(expert_weights);
      }
      workspace.expert_weights = const_cast<void*>(expert_weights.data_ptr());
    } else {
      // Allocate the routing-output buffer as bf16 to match the kernel's output
      // (mDtypeOutput is always Bfloat16 in trtllm_fused_moe_runner.cu, never the
      // logits dtype); a fp32 alloc would mislabel bf16 data when this buffer is
      // surfaced to the caller verbatim on do_finalize=false. See #3595.
      FusedMoeLauncher::expert_weights =
          _alloc_tensor({args->num_tokens, args->top_k}, dl_bfloat16, hidden_states.device());
      workspace.expert_weights = FusedMoeLauncher::expert_weights.value().data_ptr();
    }
  }

  int32_t* precomputed_expert_ids() const override { return unpacked_expert_ids(expert_indices); }

  void check_moe() const override {
    FusedMoeLauncher::check_moe_common();

    TVM_FFI_ICHECK(weight_layout == batchedGemm::gemm::MatrixLayout::BlockMajorK)
        << "BF16 Moe: weight_layout must be BlockMajorK";
    check_weights_shape("gemm1");
    check_weights_shape("gemm2");
    check_optional_per_expert_float_tensor(gemm1_alpha, "gemm1_alpha");
    check_optional_per_expert_float_tensor(gemm1_beta, "gemm1_beta");
    check_optional_per_expert_float_tensor(gemm1_clamp_limit, "gemm1_clamp_limit");
    validateStepGemm1ActivationParams(gemm1_alpha, gemm1_beta, activation_type);
    if (activation_type == ActivationType::ClampedRelu2) {
      TVM_FFI_ICHECK(gemm1_clamp_limit.has_value()) << "ClampedRelu2 requires gemm1_clamp_limit.";
      TVM_FFI_ICHECK(!gemm1_alpha.has_value() && !gemm1_beta.has_value())
          << "ClampedRelu2 accepts gemm1_clamp_limit only.";
    } else if (gemm1_alpha.has_value() || gemm1_beta.has_value() || gemm1_clamp_limit.has_value()) {
      TVM_FFI_ICHECK(activation_type == ActivationType::Swiglu ||
                     activation_type == ActivationType::Situ ||
                     activation_type == ActivationType::SwigluStep)
          << "gemm1_alpha, gemm1_beta, and gemm1_clamp_limit are only supported for "
             "ActivationType::Swiglu and ActivationType::Situ, or gemm1_clamp_limit alone for "
             "ActivationType::SwigluStep.";
    }

    TVM_FFI_ICHECK_EQ(args->intermediate_size % 128, 0)
        << "the second dimension of weights must be a multiple of 128.";
  }

  /** Allocate and bind one ordinary BF16 MoE body workspace. */
  void prepare_moe(int64_t& moe_tactic) override {
    FusedMoeLauncher::prepare_moe_common(moe_tactic);

    // Blackwell TMA may select BASE_128KB address generation from the logical tensor-map shape.
    // Keep at least 128 KiB mapped from each activation base, as the quantized launchers do below.
    int32_t max_num_padded_tokens = workspace.total_max_padded_tokens;
    int32_t max_num_padded_tokens_gemm1 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            max_num_padded_tokens,
            activation_type == ActivationType::Situ
                ? std::min(args->intermediate_size, args->hidden_size)
                : args->intermediate_size,
            btg::dtypeGetNumBits(btg::Dtype::Bfloat16));
    // gemm2_output is GEMM2's destination and finalize reads it at the GEMM2 stride, so it must
    // be sized by GEMM2's N, not by the (possibly narrower) caller output width.
    auto const hidden_size_output = gemm2_output_hidden_size();
    int32_t max_num_padded_tokens_gemm2 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            max_num_padded_tokens, hidden_size_output, btg::dtypeGetNumBits(btg::Dtype::Bfloat16));
    bool const unfused = activation_type == ActivationType::Situ;
    gemm1_output = _alloc_tensor(
        {max_num_padded_tokens_gemm1,
         (unfused ? 3 * args->intermediate_size + args->hidden_size : args->intermediate_size)},
        dl_bfloat16, hidden_states.device());
    gemm2_output = _alloc_tensor({max_num_padded_tokens_gemm2, hidden_size_output}, dl_bfloat16,
                                 hidden_states.device());

    workspace.hidden_states_scale_linear = nullptr;
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = nullptr;
    workspace.activation_output =
        BF16DABodyBuffers::activation_ptr(gemm1_output, unfused ? args->intermediate_size : 0);
    workspace.permuted_hidden_states =
        unfused ? static_cast<void*>(static_cast<char*>(gemm1_output.data_ptr()) +
                                     gemm1_output.size(0) * 3 * args->intermediate_size *
                                         sizeof(uint16_t))
                : nullptr;
    workspace.activation_output_scale = nullptr;
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;

    // Only the finalize step writes `output`; when do_finalize is false the
    // result is taken from gemm2_output instead, so skip this allocation.
    if (args->do_finalize && args->output == nullptr) {
      output =
          alloc_tensor({args->num_tokens, args->hidden_size_output.value_or(args->hidden_size)},
                       dl_bfloat16, hidden_states.device());
      args->output = output.value().data_ptr();
    }
    args->output_scale = nullptr;
    args->gemm1_alpha =
        gemm1_alpha.has_value() ? static_cast<float*>(gemm1_alpha.value().data_ptr()) : nullptr;
    args->gemm1_beta =
        gemm1_beta.has_value() ? static_cast<float*>(gemm1_beta.value().data_ptr()) : nullptr;
    args->gemm1_clamp_limit = gemm1_clamp_limit.has_value()
                                  ? static_cast<float*>(gemm1_clamp_limit.value().data_ptr())
                                  : nullptr;
  }

  /** Allocate graph-stable BF16 body buffers without launching routing or GEMMs. */
  BF16DABodyBuffers prepare_da_body(RoutingMetadataBuffers const& routing_metadata,
                                    int64_t moe_tactic) {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    TVM_FFI_ICHECK(args->do_finalize) << "BF16 DA bodies require finalized output.";
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = routing_metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
    check_moe();
    prepare_moe(moe_tactic);
    return {gemm1_output, gemm2_output, workspace_fc1, workspace_fc2};
  }

  /** Launch one BF16 body from prepared routing metadata and exact ABI buffers. */
  void run_da_body(RoutingMetadataBuffers const& routing_metadata,
                   BF16DABodyBuffers const& prepared, int64_t moe_tactic, bool enable_pdl) {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    TVM_FFI_ICHECK(args->do_finalize) << "BF16 DA bodies require finalized output.";
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = routing_metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
    prepare_moe_runner(moe_tactic);
    prepared.bind(workspace, activation_type == ActivationType::Situ ? args->intermediate_size : 0);
    args->gemm1_alpha =
        gemm1_alpha.has_value() ? static_cast<float*>(gemm1_alpha.value().data_ptr()) : nullptr;
    args->gemm1_beta =
        gemm1_beta.has_value() ? static_cast<float*>(gemm1_beta.value().data_ptr()) : nullptr;
    args->gemm1_clamp_limit = gemm1_clamp_limit.has_value()
                                  ? static_cast<float*>(gemm1_clamp_limit.value().data_ptr())
                                  : nullptr;
    cudaStream_t stream = get_stream(hidden_states.device());
    moe_runner->run(*args, workspace, hidden_states.device().device_id, stream, moe_tactic,
                    enable_pdl);
  }

  static Array<Array<int64_t>> getValidConfigs(int64_t top_k, int64_t hidden_size,
                                               int64_t hidden_size_output,
                                               int64_t intermediate_size, int64_t num_local_experts,
                                               int64_t num_experts, int64_t num_tokens,
                                               int64_t act_type, bool use_shuffled_weight,
                                               int64_t weight_layout,
                                               batchedGemm::gemm::BiasType gemm1_bias_type) {
    Array<Array<int64_t>> valid_configs;
    hidden_size_output = hidden_size_output > 0 ? hidden_size_output : hidden_size;

    std::vector<int32_t> supported_tile_nums(mSupportedTileNums.begin(), mSupportedTileNums.end());
    std::set<int32_t> selected_tile_nums = computeSelectedTileN(
        supported_tile_nums, num_tokens, top_k, num_local_experts, num_experts);

    for (int32_t tile_N : selected_tile_nums) {
      auto moe_runner = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner>(
          btg::Dtype::Bfloat16,  // dtype_act
          btg::Dtype::Bfloat16,  // dtype_weights
          false,                 // useDeepSeekFp8
          tile_N, static_cast<ActivationType>(act_type), use_shuffled_weight,
          static_cast<batchedGemm::gemm::MatrixLayout>(weight_layout), gemm1_bias_type);

      auto cfgs = moe_runner->getValidConfigIndices(
          top_k, hidden_size, intermediate_size, num_local_experts, num_tokens, hidden_size_output);

      for (auto cfg : cfgs) {
        valid_configs.push_back({tile_N, cfg});
      }
    }

    return valid_configs;
  }

 private:
  TensorView expert_weights;
  TensorView expert_indices;
  Optional<TensorView> gemm1_alpha;
  Optional<TensorView> gemm1_beta;
  Optional<TensorView> gemm1_clamp_limit;
};

// Staged MoE: routing + external GEMM workspace + finalize (no cubin BMM).
// Dtype-specific behavior is provided by subclasses (e.g. Bf16StagedMoeLauncher).
class StagedMoeLauncher : public FusedMoeLauncher {
 public:
  StagedMoeLauncher(Optional<TensorView> const& routing_logits,
                    Optional<TensorView> const& routing_bias, TensorView const& expert_indices,
                    TensorView const& expert_weights, TensorView const& hidden_states,
                    Optional<TensorView> const& gemm1_weights,
                    Optional<TensorView> const& gemm2_weights)
      : FusedMoeLauncher(routing_logits, routing_bias, hidden_states, gemm1_weights,
                         Optional<TensorView>(), Optional<TensorView>(), Optional<TensorView>(),
                         gemm2_weights, Optional<TensorView>(), Optional<TensorView>()),
        expert_indices(expert_indices),
        expert_weights(expert_weights) {}

  void init(std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>&& args,
            int64_t tile_tokens_dim, int64_t routing_method_type, bool use_shuffled_weight,
            int64_t weight_layout, ActivationType activation_type, int64_t gemm1_bias_type,
            bool norm_topk_prob = true) {
    TVM_FFI_ICHECK(activation_type != ActivationType::ClampedRelu2)
        << "Staged MoE does not support ClampedRelu2: no gemm1_clamp_limit input.";
    FusedMoeLauncher::init_common(std::move(args), tile_tokens_dim, routing_method_type,
                                  use_shuffled_weight, weight_layout, activation_type,
                                  gemm1_bias_type, norm_topk_prob);
  }

  virtual DLDataType gemm_buffer_dtype() const = 0;
  virtual void configure_routing_dtypes() = 0;
  virtual bool routing_use_deep_seek_fp8() const { return false; }
  virtual std::vector<int32_t> supported_tile_nums() const { return {8, 16, 32, 64, 128}; }
  virtual void prepare_external_gemm_buffers() {
    int32_t max_num_padded_tokens = workspace.total_max_padded_tokens;
    auto const buf_dtype = gemm_buffer_dtype();
    gemm1_output = alloc_tensor({max_num_padded_tokens, args->intermediate_size}, buf_dtype,
                                hidden_states.device());
    gemm2_output =
        alloc_tensor({max_num_padded_tokens, args->hidden_size}, buf_dtype, hidden_states.device());
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm2_output = gemm2_output.data_ptr();
  }

  void check_routing() const override {
    FusedMoeLauncher::check_routing_common();
    if (expert_indices.ndim() == 2 && expert_indices.size(0) > 0) {
      TVM_FFI_ICHECK_EQ(expert_indices.ndim(), 2) << "expert_indices must be 2D.";
      TVM_FFI_ICHECK_EQ(expert_indices.size(0), hidden_states.size(0))
          << "expert_indices and hidden_states must have same number of tokens.";
      TVM_FFI_ICHECK_EQ(expert_indices.size(1), args->top_k)
          << "expert_indices dim1 must match top_k.";
      TVM_FFI_ICHECK_EQ(expert_indices.dtype(), dl_int32) << "expert_indices must be int32.";
    }
  }

  void prepare_routing() override {
    FusedMoeLauncher::prepare_routing_common();
    configure_routing_dtypes();

    bool has_precomputed_indices = expert_indices.ndim() == 2 && expert_indices.size(0) > 0;
    if (has_precomputed_indices) {
      workspace.routing_expert_indexes =
          static_cast<int*>(const_cast<void*>(expert_indices.data_ptr()));
    }
    bool has_precomputed_weights = expert_weights.ndim() == 2 && expert_weights.size(0) > 0;
    if (has_precomputed_weights) {
      // Caller-owned precomputed weights are consumed directly by the routing kernel.
      // Slot 0 in collect_routing_outputs() is intentionally absent in this
      // mode; Python substitutes the caller tensor for downstream use.
      workspace.expert_weights = const_cast<void*>(expert_weights.data_ptr());
    } else {
      // Routing output weights have their own fixed ABI and do not inherit the
      // logits dtype. In particular, DeepSeekV3 accepts FP32 logits but emits
      // BF16 weights; allocating this buffer as FP32 mislabels packed BF16 data
      // and makes the staged finalize path consume the wrong values.
      FusedMoeLauncher::expert_weights = alloc_tensor(
          {args->num_tokens, args->top_k}, expert_weight_storage_dtype(), hidden_states.device());
      workspace.expert_weights = FusedMoeLauncher::expert_weights.value().data_ptr();
    }
  }

  void check_moe() const override {
    FusedMoeLauncher::check_moe_common();
    TVM_FFI_ICHECK(weight_layout == batchedGemm::gemm::MatrixLayout::MajorK ||
                   weight_layout == batchedGemm::gemm::MatrixLayout::BlockMajorK)
        << "Staged MoE: weight_layout must be MajorK or BlockMajorK";
    // Partitioned callers own localized weight shards and validate them in Python.
    if (gemm1_weights.has_value()) {
      check_weights_shape("gemm1");
    }
    if (gemm2_weights.has_value()) {
      check_weights_shape("gemm2");
    }
    TVM_FFI_ICHECK_EQ(args->intermediate_size % 128, 0)
        << "the second dimension of weights must be a multiple of 128.";
  }

  // Staged path allocates GEMM buffers directly; cubin BMM workspace is unused.
  void prepare_moe(int64_t& /*moe_tactic*/) override {}

  void run_routing_kernel(bool enable_pdl, bool use_routing_scales_on_input = false) {
    RoutingRunner routing_runner(tile_tokens_dim);
    cudaStream_t routing_stream = get_stream(hidden_states.device());
    bool const has_precomputed_indices = expert_indices.ndim() == 2 && expert_indices.size(0) > 0;
    bool const has_precomputed_weights = expert_weights.ndim() == 2 && expert_weights.size(0) > 0;
    int32_t* expert_ids_param =
        has_precomputed_indices && has_precomputed_weights
            ? static_cast<int32_t*>(const_cast<void*>(expert_indices.data_ptr()))
            : nullptr;
    void* routing_logits_ptr = has_precomputed_indices ? nullptr : args->routing_logits;
    int16_t* replay_ptr = nullptr;
    if (routing_replay_out.has_value()) {
      replay_ptr = reinterpret_cast<int16_t*>(routing_replay_out.value().data_ptr());
    }
    routing_runner.run(
        routing_logits_ptr, args->routing_bias, args->num_tokens, args->num_experts, args->top_k,
        args->num_fused_shared_experts, args->n_group, args->topk_group, args->local_expert_offset,
        args->local_num_experts, args->routed_scaling_factor, workspace.routing_expert_indexes,
        static_cast<int*>(expert_count_histogram.data_ptr()),
        static_cast<int*>(total_num_padded_tokens.data_ptr()),
        static_cast<int*>(expanded_idx_to_permuted_idx.data_ptr()),
        workspace.permuted_idx_to_expanded_idx,
        static_cast<int*>(permuted_idx_to_token_idx.data_ptr()), expert_ids_param,
        workspace.expert_weights, static_cast<int*>(num_tokens_per_expert.data_ptr()),
        static_cast<int*>(cta_idx_xy_to_batch_idx.data_ptr()),
        static_cast<int*>(cta_idx_xy_to_mn_limit.data_ptr()),
        static_cast<int*>(num_non_exiting_ctas.data_ptr()), args->mDtypeElt, mRoutingBiasDtype,
        use_routing_scales_on_input, routing_use_deep_seek_fp8(),
        static_cast<RoutingMethodType>(routing_method_type), routing_stream, mRoutingLogitsDtype,
        norm_topk_prob, replay_ptr, enable_pdl, args->num_active_tokens_ptr);
  }

  /** Take the routing outputs from caller-built metadata instead of running routing. */
  void use_routing_metadata(RoutingMetadataBuffers const& metadata) {
    configure_routing_dtypes();
    total_num_padded_tokens = metadata.total_num_padded_tokens;
    expanded_idx_to_permuted_idx = metadata.expanded_idx_to_permuted_idx;
    permuted_idx_to_token_idx = metadata.permuted_idx_to_token_idx;
    FusedMoeLauncher::expert_weights = metadata.expert_weights;
    cta_idx_xy_to_batch_idx = metadata.cta_idx_xy_to_batch_idx;
    cta_idx_xy_to_mn_limit = metadata.cta_idx_xy_to_mn_limit;
    num_non_exiting_ctas = metadata.num_non_exiting_ctas;
    bind_routing_metadata(metadata);
  }

  Optional<Tensor> expert_weights_tensor() const { return FusedMoeLauncher::expert_weights; }

  Array<Optional<Tensor>> collect_routing_outputs() const {
    Array<Optional<Tensor>> result;
    result.push_back(expert_weights_tensor());
    result.push_back(expanded_idx_to_permuted_idx);
    result.push_back(permuted_idx_to_token_idx);
    result.push_back(cta_idx_xy_to_batch_idx);
    result.push_back(cta_idx_xy_to_mn_limit);
    result.push_back(num_non_exiting_ctas);
    result.push_back(total_num_padded_tokens);
    result.push_back(gemm1_output);
    result.push_back(gemm2_output);
    return result;
  }

 protected:
  virtual DLDataType expert_weight_storage_dtype() const { return gemm_buffer_dtype(); }

 private:
  TensorView expert_indices;
  TensorView expert_weights;
};

class Bf16StagedMoeLauncher : public StagedMoeLauncher {
 public:
  using StagedMoeLauncher::StagedMoeLauncher;

  DLDataType gemm_buffer_dtype() const override { return dl_bfloat16; }

  void configure_routing_dtypes() override {
    args->mDtypeElt = btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = false;
    mDtypeAct = btg::Dtype::Bfloat16;
    mDtypeWeights = btg::Dtype::Bfloat16;

    auto const routing_bias_dtype =
        routing_bias.has_value() ? routing_bias.value().dtype() : dl_bfloat16;
    mRoutingBiasDtype = routing_bias_dtype == dl_bfloat16 ? btg::Dtype::Bfloat16 : btg::Dtype::Fp32;

    auto const routing_logits_dtype =
        routing_logits.has_value() ? routing_logits.value().dtype() : dl_bfloat16;
    mRoutingLogitsDtype =
        routing_logits_dtype == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;
  }
};

class Fp4Nvfp4StagedMoeLauncher : public StagedMoeLauncher {
 public:
  Fp4Nvfp4StagedMoeLauncher(
      Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
      TensorView const& expert_indices, TensorView const& expert_weights,
      TensorView const& hidden_states, Optional<TensorView> const& gemm1_weights,
      Optional<TensorView> const& gemm2_weights, Optional<TensorView> const& hidden_states_scale,
      Optional<TensorView> const& gemm1_weights_scale,
      Optional<TensorView> const& gemm2_weights_scale, TensorView const& output1_scale_scalar,
      TensorView const& output1_scale_gate_scalar, TensorView const& output2_scale_scalar,
      btg::Dtype dtype_act, btg::Dtype dtype_weights, DLDataType hidden_states_storage_dtype,
      DLDataType gemm1_output_storage_dtype, int32_t output_sf_vec_size)
      : StagedMoeLauncher(routing_logits, routing_bias, expert_indices, expert_weights,
                          hidden_states, gemm1_weights, gemm2_weights),
        hidden_states_scale(hidden_states_scale),
        gemm1_weights_scale(gemm1_weights_scale),
        gemm2_weights_scale(gemm2_weights_scale),
        output1_scale_scalar(output1_scale_scalar),
        output1_scale_gate_scalar(output1_scale_gate_scalar),
        output2_scale_scalar(output2_scale_scalar),
        dtype_act(dtype_act),
        dtype_weights(dtype_weights),
        hidden_states_storage_dtype(hidden_states_storage_dtype),
        gemm1_output_storage_dtype(gemm1_output_storage_dtype),
        output_sf_vec_size(output_sf_vec_size) {}

  DLDataType gemm_buffer_dtype() const override { return gemm1_output_storage_dtype; }

  static std::vector<int32_t> getSupportedTileNums(btg::Dtype dtype_act) {
    if (dtype_act == btg::Dtype::Bfloat16) {
      return {8, 16, 32, 64, 128};
    }
#ifdef TLLM_RUBIN_FEATURES
    if (dtype_act == btg::Dtype::E2m1) {
      return {8, 16, 32, 64, 128, 256, 512, 1024};
    }
#endif
    return {8, 16, 32, 64, 128, 256};
  }

  std::vector<int32_t> supported_tile_nums() const override {
    return getSupportedTileNums(dtype_act);
  }

  void configure_routing_dtypes() override {
    args->mDtypeElt = dtype_act;
    args->mDtypeOut = btg::Dtype::Bfloat16;
    args->mDtypeExpW = btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = false;
    mDtypeAct = dtype_act;
    mDtypeWeights = dtype_weights;

    auto const routing_bias_dtype =
        routing_bias.has_value() ? routing_bias.value().dtype() : dl_bfloat16;
    mRoutingBiasDtype = routing_bias_dtype == dl_bfloat16 ? btg::Dtype::Bfloat16 : btg::Dtype::Fp32;

    auto const routing_logits_dtype =
        routing_logits.has_value() ? routing_logits.value().dtype() : dl_bfloat16;
    mRoutingLogitsDtype =
        routing_logits_dtype == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;
  }

  void check_moe() const override {
    FusedMoeLauncher::check_moe_common();
    TVM_FFI_ICHECK_EQ(hidden_states.dtype(), hidden_states_storage_dtype)
        << "Staged FP4 MoE: hidden_states storage dtype is incorrect.";
    if (hidden_states_scale.has_value()) {
      TVM_FFI_ICHECK_EQ(hidden_states_scale.value().dtype(), dl_float8_e4m3fn)
          << "Staged FP4 MoE: hidden_states_scale must be float8_e4m3fn.";
    } else {
      TVM_FFI_ICHECK_EQ(output_sf_vec_size, 0)
          << "Staged FP4 MoE: hidden_states_scale is required for quantized activations.";
    }
    // Partitioned callers own localized weight shards and validate them in Python.
    if (gemm1_weights.has_value()) {
      TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_uint8)
          << "Staged FP4 MoE: gemm1_weights must be packed fp4 uint8.";
    }
    if (gemm2_weights.has_value()) {
      TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_uint8)
          << "Staged FP4 MoE: gemm2_weights must be packed fp4 uint8.";
    }
    if (gemm1_weights_scale.has_value()) {
      TVM_FFI_ICHECK_EQ(gemm1_weights_scale.value().dtype(), dl_float8_e4m3fn)
          << "Staged FP4 MoE: gemm1_weights_scale must be float8_e4m3fn.";
    }
    if (gemm2_weights_scale.has_value()) {
      TVM_FFI_ICHECK_EQ(gemm2_weights_scale.value().dtype(), dl_float8_e4m3fn)
          << "Staged FP4 MoE: gemm2_weights_scale must be float8_e4m3fn.";
    }
    TVM_FFI_ICHECK_EQ(output1_scale_scalar.dtype(), dl_float32)
        << "Staged FP4 MoE: output1_scale_scalar must be float32.";
    TVM_FFI_ICHECK_EQ(output1_scale_gate_scalar.dtype(), dl_float32)
        << "Staged FP4 MoE: output1_scale_gate_scalar must be float32.";
    TVM_FFI_ICHECK_EQ(output2_scale_scalar.dtype(), dl_float32)
        << "Staged FP4 MoE: output2_scale_scalar must be float32.";
    TVM_FFI_ICHECK(weight_layout == batchedGemm::gemm::MatrixLayout::MajorK ||
                   weight_layout == batchedGemm::gemm::MatrixLayout::BlockMajorK)
        << "Staged FP4 MoE: weight_layout must be MajorK or BlockMajorK.";
    check_packed_fp4_weights_shape("gemm1");
    check_packed_fp4_weights_shape("gemm2");
    TVM_FFI_ICHECK_EQ(args->intermediate_size % 128, 0)
        << "the second dimension of weights must be a multiple of 128.";
  }

  void prepare_external_gemm_buffers() override { prepare_external_gemm_buffers(true); }

  void prepare_fused_finalize_routing() {
    // The router already knows the top-k slot while assigning each routed row.
    // Retain it so FC2 can read the caller's coefficients without a permutation pass.
    if (!permuted_idx_to_expanded_idx.has_value()) {
      permuted_idx_to_expanded_idx =
          alloc_tensor({workspace.total_max_padded_tokens}, dl_int32, hidden_states.device());
    }
    workspace.permuted_idx_to_expanded_idx = static_cast<int*>(permuted_idx_to_expanded_idx_ptr());
  }

  void prepare_external_gemm_buffers(bool allocate_gemm2_output) {
    auto const max_num_padded_tokens_gemm1 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, args->intermediate_size,
            btg::dtypeGetNumBits(mDtypeAct));
    auto const max_num_padded_tokens_gemm2 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, args->hidden_size,
            btg::dtypeGetNumBits(btg::Dtype::Bfloat16));

    auto const gemm1_output_hidden =
        mDtypeAct == btg::Dtype::E2m1 ? args->intermediate_size / 2 : args->intermediate_size;
    gemm1_output = alloc_tensor({max_num_padded_tokens_gemm1, gemm1_output_hidden},
                                gemm1_output_storage_dtype, hidden_states.device());
    if (output_sf_vec_size > 0) {
      auto const gemm1_sf_size = tensorrt_llm::computeSwizzledLayoutSFSize(
          max_num_padded_tokens_gemm1, args->intermediate_size / output_sf_vec_size);
      gemm1_output_scale = alloc_tensor({gemm1_sf_size}, dl_uint8, hidden_states.device());
    }
    // Fused FC2 writes the caller's token output directly. Keep an empty
    // tensor in the staged return tuple without retaining expanded BF16 storage.
    gemm2_output =
        alloc_tensor({allocate_gemm2_output ? max_num_padded_tokens_gemm2 : 0, args->hidden_size},
                     dl_bfloat16, hidden_states.device());

    workspace.hidden_states_scale_linear = nullptr;
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = gemm1_output_scale.has_value()
                                       ? static_cast<float*>(gemm1_output_scale.value().data_ptr())
                                       : nullptr;
    workspace.activation_output = nullptr;
    workspace.activation_output_scale = nullptr;
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
  }

  Array<Optional<Tensor>> collect_routing_outputs(bool fused_finalize = false) const {
    Array<Optional<Tensor>> result;
    result.push_back(expert_weights_tensor());
    result.push_back(expanded_idx_to_permuted_idx);
    result.push_back(permuted_idx_to_token_idx);
    result.push_back(cta_idx_xy_to_batch_idx);
    result.push_back(cta_idx_xy_to_mn_limit);
    result.push_back(num_non_exiting_ctas);
    result.push_back(total_num_padded_tokens);
    result.push_back(gemm1_output);
    if (gemm1_output_scale.has_value()) {
      result.push_back(gemm1_output_scale.value());
    }
    result.push_back(gemm2_output);
    if (fused_finalize) {
      result.push_back(permuted_idx_to_expanded_idx);
    }
    return result;
  }

 private:
  void check_packed_fp4_weights_shape(std::string which_weights) const {
    if (which_weights != "gemm1" && which_weights != "gemm2") {
      TVM_FFI_LOG_AND_THROW(InternalError) << "Internal error: which_weights = " << which_weights;
    }
    auto const& optional_weights = (which_weights == "gemm1") ? gemm1_weights : gemm2_weights;
    if (!optional_weights.has_value()) {
      return;
    }
    TensorView weights = optional_weights.value();

    TVM_FFI_ICHECK_EQ(args->hidden_size % 2, 0)
        << "Staged FP4 MoE: hidden_size must be even for packed FP4 weights.";
    TVM_FFI_ICHECK_EQ(args->intermediate_size % 2, 0)
        << "Staged FP4 MoE: intermediate_size must be even for packed FP4 weights.";

    int64_t Mn = 0;
    int64_t packed_k_bytes = 0;
    if (weight_layout == batchedGemm::gemm::MatrixLayout::MajorK) {
      TVM_FFI_ICHECK_EQ(weights.ndim(), 3)
          << "Staged FP4 MoE: " << which_weights << " weights must be [experts, M, K/2].";
      Mn = weights.size(1);
      packed_k_bytes = weights.size(2);
    } else if (weight_layout == batchedGemm::gemm::MatrixLayout::BlockMajorK) {
      TVM_FFI_ICHECK_EQ(weights.ndim(), 4)
          << "Staged FP4 MoE: BlockMajorK " << which_weights
          << " weights must be [experts, K_bytes/block_k_bytes, M, block_k_bytes].";
      int64_t const block_k_bytes = weights.size(3);
      TVM_FFI_ICHECK(is_supported_block_major_k_bytes(block_k_bytes))
          << "Staged FP4 MoE: BlockMajorK " << which_weights << " weights dim3 must be "
          << supported_block_major_k_bytes_message() << " packed bytes, got " << block_k_bytes
          << ".";
      Mn = weights.size(2);
      packed_k_bytes = weights.size(1) * weights.size(3);
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError)
          << "Unsupported FP4 weight_layout: " << static_cast<int>(weight_layout);
    }

    if (which_weights == "gemm1") {
      TVM_FFI_ICHECK_EQ(Mn, args->intermediate_size * intermediate_size_factor)
          << "Staged FP4 MoE: gemm1_weights M dimension must be intermediate_size * "
             "activation_factor.";
      TVM_FFI_ICHECK_EQ(packed_k_bytes, args->hidden_size / 2)
          << "Staged FP4 MoE: gemm1_weights packed K dimension must be hidden_size / 2.";
    } else {
      TVM_FFI_ICHECK_EQ(Mn, args->hidden_size)
          << "Staged FP4 MoE: gemm2_weights M dimension must be hidden_size.";
      TVM_FFI_ICHECK_EQ(packed_k_bytes, args->intermediate_size / 2)
          << "Staged FP4 MoE: gemm2_weights packed K dimension must be intermediate_size / 2.";
    }
  }

  bool is_supported_block_major_k_bytes(int64_t block_k_bytes) const {
    if (block_k_bytes == 128) {
      return true;
    }
    return block_k_bytes == 64 && dtype_weights == btg::Dtype::MxE2m1;
  }

  char const* supported_block_major_k_bytes_message() const {
    if (dtype_weights == btg::Dtype::MxE2m1) {
      return "64 or 128";
    }
    return "128";
  }

  Optional<TensorView> hidden_states_scale;
  Optional<TensorView> gemm1_weights_scale;
  Optional<TensorView> gemm2_weights_scale;
  TensorView output1_scale_scalar;
  TensorView output1_scale_gate_scalar;
  TensorView output2_scale_scalar;
  btg::Dtype dtype_act;
  btg::Dtype dtype_weights;
  DLDataType hidden_states_storage_dtype;
  DLDataType gemm1_output_storage_dtype;
  int32_t output_sf_vec_size;
  Optional<Tensor> gemm1_output_scale;

 protected:
  DLDataType expert_weight_storage_dtype() const override { return dl_bfloat16; }
};

class Fp8PerTensorStagedMoeLauncher : public StagedMoeLauncher {
 public:
  Fp8PerTensorStagedMoeLauncher(
      Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
      TensorView const& expert_indices, TensorView const& expert_weights,
      TensorView const& hidden_states, Optional<TensorView> const& gemm1_weights,
      TensorView const& output1_scale_scalar, TensorView const& output1_scale_gate_scalar,
      Optional<TensorView> const& gemm2_weights, TensorView const& output2_scale_scalar)
      : StagedMoeLauncher(routing_logits, routing_bias, expert_indices, expert_weights,
                          hidden_states, gemm1_weights, gemm2_weights),
        output1_scale_scalar(output1_scale_scalar),
        output1_scale_gate_scalar(output1_scale_gate_scalar),
        output2_scale_scalar(output2_scale_scalar) {}

  DLDataType gemm_buffer_dtype() const override { return dl_uint8; }

  void configure_routing_dtypes() override {
    args->mDtypeElt = btg::Dtype::E4m3;
    args->mDtypeOut = btg::Dtype::Bfloat16;
    args->mDtypeExpW = btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = false;
    mDtypeAct = btg::Dtype::E4m3;
    mDtypeWeights = btg::Dtype::E4m3;

    auto const routing_bias_dtype =
        routing_bias.has_value() ? routing_bias.value().dtype() : dl_bfloat16;
    mRoutingBiasDtype = routing_bias_dtype == dl_bfloat16 ? btg::Dtype::Bfloat16 : btg::Dtype::Fp32;

    auto const routing_logits_dtype =
        routing_logits.has_value() ? routing_logits.value().dtype() : dl_bfloat16;
    mRoutingLogitsDtype =
        routing_logits_dtype == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;
  }

  void check_moe() const override {
    FusedMoeLauncher::check_moe_common();
    TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_float8_e4m3fn)
        << "Staged FP8 MoE: hidden_states must be float8_e4m3fn.";
    // Partitioned callers own localized weight shards and validate them in Python.
    if (gemm1_weights.has_value()) {
      TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_float8_e4m3fn)
          << "Staged FP8 MoE: gemm1_weights must be float8_e4m3fn.";
    }
    if (gemm2_weights.has_value()) {
      TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_float8_e4m3fn)
          << "Staged FP8 MoE: gemm2_weights must be float8_e4m3fn.";
    }
    TVM_FFI_ICHECK_EQ(output1_scale_scalar.dtype(), dl_float32)
        << "Staged FP8 MoE: output1_scale_scalar must be float32.";
    TVM_FFI_ICHECK_EQ(output1_scale_gate_scalar.dtype(), dl_float32)
        << "Staged FP8 MoE: output1_scale_gate_scalar must be float32.";
    TVM_FFI_ICHECK_EQ(output2_scale_scalar.dtype(), dl_float32)
        << "Staged FP8 MoE: output2_scale_scalar must be float32.";
    TVM_FFI_ICHECK_EQ(output1_scale_scalar.ndim(), 1)
        << "Staged FP8 MoE: output1_scale_scalar must be 1D.";
    TVM_FFI_ICHECK_EQ(output1_scale_gate_scalar.ndim(), 1)
        << "Staged FP8 MoE: output1_scale_gate_scalar must be 1D.";
    TVM_FFI_ICHECK_EQ(output2_scale_scalar.ndim(), 1)
        << "Staged FP8 MoE: output2_scale_scalar must be 1D.";
    TVM_FFI_ICHECK_EQ(output1_scale_scalar.size(0), args->local_num_experts)
        << "Staged FP8 MoE: output1_scale_scalar has incorrect dim 0.";
    TVM_FFI_ICHECK_EQ(output1_scale_gate_scalar.size(0), args->local_num_experts)
        << "Staged FP8 MoE: output1_scale_gate_scalar has incorrect dim 0.";
    TVM_FFI_ICHECK_EQ(output2_scale_scalar.size(0), args->local_num_experts)
        << "Staged FP8 MoE: output2_scale_scalar has incorrect dim 0.";
    TVM_FFI_ICHECK(weight_layout == batchedGemm::gemm::MatrixLayout::MajorK ||
                   weight_layout == batchedGemm::gemm::MatrixLayout::BlockMajorK)
        << "Staged FP8 MoE: weight_layout must be MajorK or BlockMajorK.";
    if (gemm1_weights.has_value()) {
      check_weights_shape("gemm1");
    }
    if (gemm2_weights.has_value()) {
      check_weights_shape("gemm2");
    }
    TVM_FFI_ICHECK_EQ(args->hidden_size % 128, 0)
        << "Staged FP8 MoE: hidden_size must be a multiple of 128.";
    TVM_FFI_ICHECK_EQ(args->intermediate_size % 128, 0)
        << "Staged FP8 MoE: intermediate_size must be a multiple of 128.";
  }

  void prepare_external_gemm_buffers() override {
    auto const max_num_padded_tokens_gemm1 = workspace.total_max_padded_tokens + args->num_experts;
    auto const max_num_padded_tokens_gemm2 = workspace.total_max_padded_tokens;

    gemm1_output = alloc_tensor({max_num_padded_tokens_gemm1, args->intermediate_size}, dl_uint8,
                                hidden_states.device());
    gemm2_output = alloc_tensor({max_num_padded_tokens_gemm2, args->hidden_size}, dl_bfloat16,
                                hidden_states.device());

    workspace.hidden_states_scale_linear = nullptr;
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = nullptr;
    workspace.activation_output = nullptr;
    workspace.activation_output_scale = nullptr;
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
  }

  Array<Optional<Tensor>> collect_routing_outputs() const {
    Array<Optional<Tensor>> result;
    result.push_back(expert_weights_tensor());
    result.push_back(expanded_idx_to_permuted_idx);
    result.push_back(permuted_idx_to_token_idx);
    result.push_back(cta_idx_xy_to_batch_idx);
    result.push_back(cta_idx_xy_to_mn_limit);
    result.push_back(num_non_exiting_ctas);
    result.push_back(total_num_padded_tokens);
    result.push_back(gemm1_output);
    result.push_back(gemm2_output);
    return result;
  }

 private:
  TensorView output1_scale_scalar;
  TensorView output1_scale_gate_scalar;
  TensorView output2_scale_scalar;

 protected:
  DLDataType expert_weight_storage_dtype() const override { return dl_bfloat16; }
};

class Fp8BlockScaleStagedMoeLauncher : public StagedMoeLauncher {
 public:
  Fp8BlockScaleStagedMoeLauncher(
      Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
      TensorView const& expert_indices, TensorView const& expert_weights,
      TensorView const& hidden_states, TensorView const& hidden_states_scale,
      Optional<TensorView> const& gemm1_weights, Optional<TensorView> const& gemm1_weights_scale,
      Optional<TensorView> const& gemm2_weights, Optional<TensorView> const& gemm2_weights_scale,
      Fp8QuantizationType quantization_type)
      : StagedMoeLauncher(routing_logits, routing_bias, expert_indices, expert_weights,
                          hidden_states, gemm1_weights, gemm2_weights),
        hidden_states_scale(hidden_states_scale),
        gemm1_weights_scale(gemm1_weights_scale),
        gemm2_weights_scale(gemm2_weights_scale),
        quantization_type(quantization_type) {}

  DLDataType gemm_buffer_dtype() const override { return dl_uint8; }

  bool routing_use_deep_seek_fp8() const override {
    return quantization_type == Fp8QuantizationType::DeepSeekFp8;
  }

  std::vector<int32_t> supported_tile_nums() const override {
    if (quantization_type == Fp8QuantizationType::MxFp8) {
      return {8, 16, 32, 64, 128, 256};
    }
    return {8, 16, 32, 64, 128};
  }

  void configure_routing_dtypes() override {
    args->mDtypeElt = btg::Dtype::E4m3;
    args->mDtypeOut = btg::Dtype::Bfloat16;
    args->mDtypeExpW = btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = quantization_type == Fp8QuantizationType::DeepSeekFp8;
    mDtypeAct = args->mUseDeepSeekFp8 ? btg::Dtype::E4m3 : btg::Dtype::MxE4m3;
    mDtypeWeights = args->mUseDeepSeekFp8 ? btg::Dtype::E4m3 : btg::Dtype::MxE4m3;

    auto const routing_bias_dtype =
        routing_bias.has_value() ? routing_bias.value().dtype() : dl_bfloat16;
    mRoutingBiasDtype = routing_bias_dtype == dl_bfloat16 ? btg::Dtype::Bfloat16 : btg::Dtype::Fp32;

    auto const routing_logits_dtype =
        routing_logits.has_value() ? routing_logits.value().dtype() : dl_bfloat16;
    mRoutingLogitsDtype =
        routing_logits_dtype == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;
  }

  // DeepSeek FP8 scale block implied by hidden_states_scale [hidden_size / block, num_tokens]:
  // 128 (checkpoint layout) or 32 (vLLM's re-blocked TP shards). check_moe() rejects anything
  // else; MxFp8 keeps the 128-element divisibility rule.
  int64_t deepseek_sf_block_size() const {
    if (quantization_type != Fp8QuantizationType::DeepSeekFp8 || hidden_states_scale.ndim() != 2 ||
        hidden_states_scale.size(0) == 0 || args->hidden_size % hidden_states_scale.size(0) != 0) {
      return 128;
    }
    return args->hidden_size / hidden_states_scale.size(0);
  }

  void check_moe() const override {
    FusedMoeLauncher::check_moe_common();
    TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_float8_e4m3fn)
        << "Staged FP8 block-scale MoE: hidden_states must be float8_e4m3fn.";
    // Partitioned callers own localized weight shards and validate them in Python.
    if (gemm1_weights.has_value()) {
      TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_float8_e4m3fn)
          << "Staged FP8 block-scale MoE: gemm1_weights must be float8_e4m3fn.";
    }
    if (gemm2_weights.has_value()) {
      TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_float8_e4m3fn)
          << "Staged FP8 block-scale MoE: gemm2_weights must be float8_e4m3fn.";
    }
    TVM_FFI_ICHECK(weight_layout == batchedGemm::gemm::MatrixLayout::MajorK ||
                   weight_layout == batchedGemm::gemm::MatrixLayout::BlockMajorK)
        << "Staged FP8 block-scale MoE: weight_layout must be MajorK or BlockMajorK.";
    int64_t const sf_block = deepseek_sf_block_size();
    TVM_FFI_ICHECK_EQ(args->hidden_size % sf_block, 0)
        << "Staged FP8 block-scale MoE: hidden_size must be a multiple of " << sf_block << ".";
    TVM_FFI_ICHECK_EQ(args->intermediate_size % sf_block, 0)
        << "Staged FP8 block-scale MoE: intermediate_size must be a multiple of " << sf_block
        << ".";
    if (gemm1_weights.has_value() && gemm2_weights.has_value()) {
      TensorView const gemm1 = gemm1_weights.value();
      TensorView const gemm2 = gemm2_weights.value();
      if (weight_layout == batchedGemm::gemm::MatrixLayout::MajorK) {
        TVM_FFI_ICHECK_EQ(gemm1.ndim(), 3)
            << "Staged FP8 block-scale MoE: gemm1_weights must be [experts, M, H].";
        TVM_FFI_ICHECK_EQ(gemm2.ndim(), 3)
            << "Staged FP8 block-scale MoE: gemm2_weights must be [experts, H, I].";
        TVM_FFI_ICHECK_EQ(gemm1.size(1), args->intermediate_size * intermediate_size_factor)
            << "Staged FP8 block-scale MoE: gemm1_weights dim1 must match activation factor.";
        TVM_FFI_ICHECK_EQ(gemm1.size(2), args->hidden_size)
            << "Staged FP8 block-scale MoE: gemm1_weights dim2 must match hidden_size.";
        TVM_FFI_ICHECK_EQ(gemm2.size(1), args->hidden_size)
            << "Staged FP8 block-scale MoE: gemm2_weights dim1 must match hidden_size.";
        TVM_FFI_ICHECK_EQ(gemm2.size(2), args->intermediate_size)
            << "Staged FP8 block-scale MoE: gemm2_weights dim2 must match intermediate_size.";
      } else {
        TVM_FFI_ICHECK_EQ(gemm1.ndim(), 4)
            << "Staged FP8 block-scale MoE: BlockMajorK gemm1_weights must be "
               "[experts, H / 128, M, 128].";
        TVM_FFI_ICHECK_EQ(gemm2.ndim(), 4)
            << "Staged FP8 block-scale MoE: BlockMajorK gemm2_weights must be "
               "[experts, I / 128, H, 128].";
        TVM_FFI_ICHECK_EQ(gemm1.size(1), args->hidden_size / 128)
            << "Staged FP8 block-scale MoE: BlockMajorK gemm1_weights dim1 must be "
               "hidden_size / 128.";
        TVM_FFI_ICHECK_EQ(gemm1.size(2), args->intermediate_size * intermediate_size_factor)
            << "Staged FP8 block-scale MoE: BlockMajorK gemm1_weights dim2 must match "
               "activation factor.";
        TVM_FFI_ICHECK_EQ(gemm1.size(3), 128)
            << "Staged FP8 block-scale MoE: BlockMajorK gemm1_weights dim3 must be 128.";
        TVM_FFI_ICHECK_EQ(gemm2.size(1), args->intermediate_size / 128)
            << "Staged FP8 block-scale MoE: BlockMajorK gemm2_weights dim1 must be "
               "intermediate_size / 128.";
        TVM_FFI_ICHECK_EQ(gemm2.size(2), args->hidden_size)
            << "Staged FP8 block-scale MoE: BlockMajorK gemm2_weights dim2 must match "
               "hidden_size.";
        TVM_FFI_ICHECK_EQ(gemm2.size(3), 128)
            << "Staged FP8 block-scale MoE: BlockMajorK gemm2_weights dim3 must be 128.";
      }
    }

    int64_t const totalLocalExperts = args->local_num_experts + args->num_fused_shared_experts;
    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      TVM_FFI_ICHECK_EQ(hidden_states_scale.dtype(), dl_float32)
          << "Staged DeepSeek FP8 MoE: hidden_states_scale must be float32.";
      TVM_FFI_ICHECK_EQ(hidden_states_scale.ndim(), 2)
          << "Staged DeepSeek FP8 MoE: hidden_states_scale must be 2D.";
      TVM_FFI_ICHECK((sf_block == 128 || sf_block == 32) &&
                     hidden_states_scale.size(0) * sf_block == args->hidden_size)
          << "Staged DeepSeek FP8 MoE: hidden_states_scale dim0 must be hidden_size / 128 or "
             "hidden_size / 32, got "
          << hidden_states_scale.size(0) << " for hidden_size " << args->hidden_size << ".";
      TVM_FFI_ICHECK_EQ(hidden_states_scale.size(1), args->num_tokens)
          << "Staged DeepSeek FP8 MoE: hidden_states_scale dim1 must be num_tokens.";
      if (gemm1_weights_scale.has_value() && gemm2_weights_scale.has_value()) {
        TensorView const gemm1_scale = gemm1_weights_scale.value();
        TensorView const gemm2_scale = gemm2_weights_scale.value();
        TVM_FFI_ICHECK_EQ(gemm1_scale.dtype(), dl_float32)
            << "Staged DeepSeek FP8 MoE: gemm1_weights_scale must be float32.";
        TVM_FFI_ICHECK_EQ(gemm2_scale.dtype(), dl_float32)
            << "Staged DeepSeek FP8 MoE: gemm2_weights_scale must be float32.";
        TVM_FFI_ICHECK_EQ(gemm1_scale.ndim(), 3)
            << "Staged DeepSeek FP8 MoE: gemm1_weights_scale must be 3D.";
        TVM_FFI_ICHECK_EQ(gemm2_scale.ndim(), 3)
            << "Staged DeepSeek FP8 MoE: gemm2_weights_scale must be 3D.";
        TVM_FFI_ICHECK_EQ(gemm1_scale.size(0), totalLocalExperts)
            << "Staged DeepSeek FP8 MoE: gemm1_weights_scale dim0 is incorrect.";
        TVM_FFI_ICHECK_EQ(gemm2_scale.size(0), totalLocalExperts)
            << "Staged DeepSeek FP8 MoE: gemm2_weights_scale dim0 is incorrect.";
        TVM_FFI_ICHECK_EQ(gemm1_scale.size(1),
                          intermediate_size_factor * args->intermediate_size / sf_block)
            << "Staged DeepSeek FP8 MoE: gemm1_weights_scale dim1 is incorrect.";
        TVM_FFI_ICHECK_EQ(gemm1_scale.size(2), args->hidden_size / sf_block)
            << "Staged DeepSeek FP8 MoE: gemm1_weights_scale dim2 is incorrect.";
        TVM_FFI_ICHECK_EQ(gemm2_scale.size(1), args->hidden_size / sf_block)
            << "Staged DeepSeek FP8 MoE: gemm2_weights_scale dim1 is incorrect.";
        TVM_FFI_ICHECK_EQ(gemm2_scale.size(2), args->intermediate_size / sf_block)
            << "Staged DeepSeek FP8 MoE: gemm2_weights_scale dim2 is incorrect.";
      }
    } else if (quantization_type == Fp8QuantizationType::MxFp8) {
      TVM_FFI_ICHECK_EQ(hidden_states_scale.dtype(), dl_uint8)
          << "Staged MXFP8 MoE: hidden_states_scale must be uint8.";
      if (gemm1_weights_scale.has_value()) {
        TVM_FFI_ICHECK_EQ(gemm1_weights_scale.value().dtype(), dl_uint8)
            << "Staged MXFP8 MoE: gemm1_weights_scale must be uint8.";
      }
      if (gemm2_weights_scale.has_value()) {
        TVM_FFI_ICHECK_EQ(gemm2_weights_scale.value().dtype(), dl_uint8)
            << "Staged MXFP8 MoE: gemm2_weights_scale must be uint8.";
      }
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError)
          << "Staged FP8 block-scale MoE only supports DeepSeekFp8 and MxFp8.";
    }
  }

  void prepare_external_gemm_buffers() override {
    auto const max_num_padded_tokens_gemm1 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, args->intermediate_size,
            btg::dtypeGetNumBits(args->mDtypeElt));
    auto const max_num_padded_tokens_gemm2 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, args->hidden_size,
            btg::dtypeGetNumBits(btg::Dtype::Bfloat16));

    auto const gemm1_output_hidden = quantization_type == Fp8QuantizationType::DeepSeekFp8
                                         ? intermediate_size_factor * args->intermediate_size
                                         : args->intermediate_size;
    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      // Prims-TS derives each GEMM's token extent from the corresponding FP32 scale
      // stride. Keep every staged buffer on one token-axis extent so that FC2 cannot
      // inherit the wider FC1 minimum and write past gemm2_output.
      auto const staged_padded_tokens =
          std::max(max_num_padded_tokens_gemm1, max_num_padded_tokens_gemm2);
      int64_t const sf_block = deepseek_sf_block_size();
      gemm1_output = alloc_tensor({staged_padded_tokens, gemm1_output_hidden}, dl_uint8,
                                  hidden_states.device());
      gemm1_output_scale = alloc_tensor({gemm1_output_hidden / sf_block, staged_padded_tokens},
                                        dl_float32, hidden_states.device());
      activation_output = alloc_tensor({staged_padded_tokens, args->intermediate_size}, dl_uint8,
                                       hidden_states.device());
      activation_output_scale =
          alloc_tensor({args->intermediate_size / sf_block, staged_padded_tokens}, dl_float32,
                       hidden_states.device());
      gemm2_output = alloc_tensor({staged_padded_tokens, args->hidden_size}, dl_bfloat16,
                                  hidden_states.device());
    } else {
      gemm1_output = alloc_tensor({max_num_padded_tokens_gemm1, gemm1_output_hidden}, dl_uint8,
                                  hidden_states.device());
      int64_t sf_size = tensorrt_llm::computeSwizzledLayoutSFSize(max_num_padded_tokens_gemm1,
                                                                  args->intermediate_size / 32);
      gemm1_output_scale = alloc_tensor({sf_size}, dl_uint8, hidden_states.device());
      gemm2_output = alloc_tensor({max_num_padded_tokens_gemm2, args->hidden_size}, dl_bfloat16,
                                  hidden_states.device());
    }

    workspace.hidden_states_scale_linear = nullptr;
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = quantization_type == Fp8QuantizationType::DeepSeekFp8
                                       ? static_cast<float*>(gemm1_output_scale.data_ptr())
                                       : reinterpret_cast<float*>(gemm1_output_scale.data_ptr());
    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      workspace.activation_output = activation_output.data_ptr();
      workspace.activation_output_scale = static_cast<float*>(activation_output_scale.data_ptr());
    } else {
      workspace.activation_output = gemm1_output.data_ptr();
      workspace.activation_output_scale = reinterpret_cast<float*>(gemm1_output_scale.data_ptr());
    }
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
  }

  Array<Optional<Tensor>> collect_routing_outputs() const {
    Array<Optional<Tensor>> result;
    result.push_back(expert_weights_tensor());
    result.push_back(expanded_idx_to_permuted_idx);
    result.push_back(permuted_idx_to_token_idx);
    result.push_back(cta_idx_xy_to_batch_idx);
    result.push_back(cta_idx_xy_to_mn_limit);
    result.push_back(num_non_exiting_ctas);
    result.push_back(total_num_padded_tokens);
    result.push_back(gemm1_output);
    result.push_back(gemm1_output_scale);
    result.push_back(quantization_type == Fp8QuantizationType::DeepSeekFp8 ? activation_output
                                                                           : gemm1_output);
    result.push_back(quantization_type == Fp8QuantizationType::DeepSeekFp8 ? activation_output_scale
                                                                           : gemm1_output_scale);
    result.push_back(gemm2_output);
    return result;
  }

 private:
  TensorView hidden_states_scale;
  Optional<TensorView> gemm1_weights_scale;
  Optional<TensorView> gemm2_weights_scale;
  Tensor gemm1_output_scale;
  Tensor activation_output_scale;
  Fp8QuantizationType quantization_type;

 protected:
  DLDataType expert_weight_storage_dtype() const override { return dl_bfloat16; }
};

namespace {

void run_staged_moe_finalize(
    btg::Dtype dtype_elt, btg::Dtype dtype_exp_w, bool use_deep_seek_fp8, TensorView gemm2_output,
    TensorView output, Optional<TensorView> const& expert_weights,
    TensorView expanded_idx_to_permuted_idx, TensorView total_num_padded_tokens, int64_t num_tokens,
    int64_t num_experts, int64_t top_k, bool enable_pdl, bool use_routing_scales_on_input,
    Optional<TensorView> const& gemm2_output2, bool zero_rows_without_local_expert,
    bool single_expert_tokens_done = false) {
  moe::dev::finalize::Data finalizeData;
  finalizeData.mDtypeElt = dtype_elt;
  finalizeData.mDtypeExpW = dtype_exp_w;
  finalizeData.mUsePdl = enable_pdl;
  finalizeData.mUseDeepSeekFp8 = use_deep_seek_fp8;
  finalizeData.mSingleExpertTokensDone = single_expert_tokens_done;
  finalizeData.mZeroRowsWithoutLocalExpert = zero_rows_without_local_expert;
  finalizeData.inPtr = const_cast<void*>(gemm2_output.data_ptr());
  finalizeData.inPtr2 =
      gemm2_output2.has_value() ? const_cast<void*>(gemm2_output2.value().data_ptr()) : nullptr;
  finalizeData.outPtr = output.data_ptr();
  finalizeData.inDqSfsPtr = nullptr;
  finalizeData.outDqSfsPtr = nullptr;
  finalizeData.expertWeightsPtr = use_routing_scales_on_input || !expert_weights.has_value()
                                      ? nullptr
                                      : const_cast<void*>(expert_weights.value().data_ptr());
  finalizeData.expandedIdxToPermutedIdx =
      static_cast<int32_t*>(const_cast<void*>(expanded_idx_to_permuted_idx.data_ptr()));
  finalizeData.numTokens = static_cast<int32_t>(num_tokens);
  finalizeData.numExperts = static_cast<int32_t>(num_experts);
  finalizeData.topK = static_cast<int32_t>(top_k);
  finalizeData.hiddenDim = static_cast<int32_t>(output.size(1));
  finalizeData.hiddenDimPadded = static_cast<int32_t>(gemm2_output.size(1));
  finalizeData.totalNumPaddedTokens =
      static_cast<int32_t*>(const_cast<void*>(total_num_padded_tokens.data_ptr()));

  cudaStream_t stream = get_stream(output.device());
  moe::dev::finalize::run(finalizeData, stream);
  sync_check_cuda_error(stream);
}

btg::Dtype expert_weights_dtype(Optional<TensorView> const& expert_weights) {
  if (!expert_weights.has_value()) {
    return btg::Dtype::Bfloat16;
  }
  if (expert_weights.value().dtype() == dl_float32) {
    return btg::Dtype::Fp32;
  }
  TVM_FFI_ICHECK_EQ(expert_weights.value().dtype(), dl_bfloat16)
      << "Staged MoE finalize: expert_weights must be bfloat16 or float32.";
  return btg::Dtype::Bfloat16;
}

std::unique_ptr<StagedMoeLauncher> make_bf16_staged_launcher(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, Optional<TensorView> const& gemm1_weights,
    Optional<TensorView> const& gemm2_weights, int64_t num_experts, int64_t top_k,
    Optional<int64_t> n_group, Optional<int64_t> topk_group, int64_t intermediate_size,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    int64_t routing_method_type, bool use_shuffled_weight, int64_t weight_layout,
    int64_t tile_tokens_dim, int64_t activation_type, bool norm_topk_prob,
    Optional<TensorView> routing_replay_out) {
  auto const num_tokens = hidden_states.size(0);
  auto const hidden_size = hidden_states.size(1);
  auto const activation = validateAndCastActivationType(activation_type);

  auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
  args->num_tokens = num_tokens;
  args->num_experts = num_experts;
  args->hidden_size = hidden_size;
  args->hidden_size_output = hidden_size;
  args->top_k = top_k;
  args->n_group = n_group.value_or(0);
  args->topk_group = topk_group.value_or(0);
  args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
  args->local_expert_offset = local_expert_offset;
  args->local_num_experts = local_num_experts;
  args->intermediate_size = intermediate_size;
  args->do_finalize = true;
  args->output = nullptr;
  args->output_scale = nullptr;
  args->mDtypeOut = btg::Dtype::Bfloat16;
  args->mDtypeExpW = btg::Dtype::Bfloat16;

  auto launcher = std::make_unique<Bf16StagedMoeLauncher>(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states, gemm1_weights,
      gemm2_weights);
  launcher->init(std::move(args), tile_tokens_dim, routing_method_type, use_shuffled_weight,
                 weight_layout, activation, static_cast<int64_t>(batchedGemm::gemm::BiasType::None),
                 norm_topk_prob);
  launcher->set_routing_replay_out(routing_replay_out);
  return launcher;
}

std::unique_ptr<Fp4Nvfp4StagedMoeLauncher> make_fp4_nvfp4_staged_launcher(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, TensorView const& hidden_states_scale,
    Optional<TensorView> const& gemm1_weights, Optional<TensorView> const& gemm1_weights_scale,
    Optional<TensorView> const& gemm2_weights, Optional<TensorView> const& gemm2_weights_scale,
    TensorView const& output1_scale_scalar, TensorView const& output1_scale_gate_scalar,
    TensorView const& output2_scale_scalar, int64_t num_experts, int64_t top_k,
    Optional<int64_t> n_group, Optional<int64_t> topk_group, int64_t intermediate_size,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    int64_t routing_method_type, int64_t tile_tokens_dim, int64_t weight_layout,
    int64_t activation_type, bool norm_topk_prob, Optional<TensorView> routing_replay_out) {
  auto const num_tokens = hidden_states.size(0);
  auto hidden_size = hidden_states.size(1);
  hidden_size *= 2;
  auto const activation = validateAndCastActivationType(activation_type);

  auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
  args->num_tokens = num_tokens;
  args->num_experts = num_experts;
  args->hidden_size = hidden_size;
  args->hidden_size_output = hidden_size;
  args->top_k = top_k;
  args->n_group = n_group.value_or(0);
  args->topk_group = topk_group.value_or(0);
  args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
  args->local_expert_offset = local_expert_offset;
  args->local_num_experts = local_num_experts;
  args->intermediate_size = intermediate_size;
  args->do_finalize = true;
  args->output = nullptr;
  args->output_scale = nullptr;
  args->mDtypeOut = btg::Dtype::Bfloat16;
  args->mDtypeExpW = btg::Dtype::Bfloat16;

  auto launcher = std::make_unique<Fp4Nvfp4StagedMoeLauncher>(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states, gemm1_weights,
      gemm2_weights, Optional<TensorView>(hidden_states_scale), gemm1_weights_scale,
      gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
      btg::Dtype::E2m1, btg::Dtype::E2m1, dl_uint8, dl_uint8, 16);
  launcher->init(std::move(args), tile_tokens_dim, routing_method_type,
                 /*use_shuffled_weight=*/true, weight_layout, activation,
                 static_cast<int64_t>(batchedGemm::gemm::BiasType::None), norm_topk_prob);
  launcher->set_routing_replay_out(routing_replay_out);
  return launcher;
}

std::unique_ptr<Fp4Nvfp4StagedMoeLauncher> make_fp4_mxfp4_mxfp8_staged_launcher(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, TensorView const& hidden_states_scale,
    Optional<TensorView> const& gemm1_weights, Optional<TensorView> const& gemm1_weights_scale,
    Optional<TensorView> const& gemm2_weights, Optional<TensorView> const& gemm2_weights_scale,
    TensorView const& output1_scale_scalar, TensorView const& output1_scale_gate_scalar,
    TensorView const& output2_scale_scalar, int64_t num_experts, int64_t top_k,
    Optional<int64_t> n_group, Optional<int64_t> topk_group, int64_t intermediate_size,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    int64_t routing_method_type, int64_t tile_tokens_dim, int64_t weight_layout,
    int64_t activation_type, bool norm_topk_prob, Optional<TensorView> routing_replay_out) {
  auto const num_tokens = hidden_states.size(0);
  auto const hidden_size = hidden_states.size(1);
  auto const activation = validateAndCastActivationType(activation_type);

  auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
  args->num_tokens = num_tokens;
  args->num_experts = num_experts;
  args->hidden_size = hidden_size;
  args->hidden_size_output = hidden_size;
  args->top_k = top_k;
  args->n_group = n_group.value_or(0);
  args->topk_group = topk_group.value_or(0);
  args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
  args->local_expert_offset = local_expert_offset;
  args->local_num_experts = local_num_experts;
  args->intermediate_size = intermediate_size;
  args->do_finalize = true;
  args->output = nullptr;
  args->output_scale = nullptr;
  args->mDtypeOut = btg::Dtype::Bfloat16;
  args->mDtypeExpW = btg::Dtype::Bfloat16;

  auto launcher = std::make_unique<Fp4Nvfp4StagedMoeLauncher>(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states, gemm1_weights,
      gemm2_weights, Optional<TensorView>(hidden_states_scale), gemm1_weights_scale,
      gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
      btg::Dtype::MxE4m3, btg::Dtype::MxE2m1, dl_float8_e4m3fn, dl_uint8, 32);
  launcher->init(std::move(args), tile_tokens_dim, routing_method_type,
                 /*use_shuffled_weight=*/true, weight_layout, activation,
                 static_cast<int64_t>(batchedGemm::gemm::BiasType::None), norm_topk_prob);
  launcher->set_routing_replay_out(routing_replay_out);
  return launcher;
}

std::unique_ptr<Fp4Nvfp4StagedMoeLauncher> make_fp4_mxfp4_bf16_staged_launcher(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, Optional<TensorView> const& gemm1_weights,
    Optional<TensorView> const& gemm1_weights_scale, Optional<TensorView> const& gemm2_weights,
    Optional<TensorView> const& gemm2_weights_scale, TensorView const& output1_scale_scalar,
    TensorView const& output1_scale_gate_scalar, TensorView const& output2_scale_scalar,
    int64_t num_experts, int64_t top_k, Optional<int64_t> n_group, Optional<int64_t> topk_group,
    int64_t intermediate_size, int64_t local_expert_offset, int64_t local_num_experts,
    Optional<double> routed_scaling_factor, int64_t routing_method_type, int64_t tile_tokens_dim,
    int64_t weight_layout, int64_t activation_type, bool norm_topk_prob,
    Optional<TensorView> routing_replay_out) {
  auto const num_tokens = hidden_states.size(0);
  auto const hidden_size = hidden_states.size(1);
  auto const activation = validateAndCastActivationType(activation_type);

  auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
  args->num_tokens = num_tokens;
  args->num_experts = num_experts;
  args->hidden_size = hidden_size;
  args->hidden_size_output = hidden_size;
  args->top_k = top_k;
  args->n_group = n_group.value_or(0);
  args->topk_group = topk_group.value_or(0);
  args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
  args->local_expert_offset = local_expert_offset;
  args->local_num_experts = local_num_experts;
  args->intermediate_size = intermediate_size;
  args->do_finalize = true;
  args->output = nullptr;
  args->output_scale = nullptr;
  args->mDtypeOut = btg::Dtype::Bfloat16;
  args->mDtypeExpW = btg::Dtype::Bfloat16;

  auto launcher = std::make_unique<Fp4Nvfp4StagedMoeLauncher>(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states, gemm1_weights,
      gemm2_weights, Optional<TensorView>(), gemm1_weights_scale, gemm2_weights_scale,
      output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar, btg::Dtype::Bfloat16,
      btg::Dtype::MxE2m1, dl_bfloat16, dl_bfloat16, 0);
  launcher->init(std::move(args), tile_tokens_dim, routing_method_type,
                 /*use_shuffled_weight=*/true, weight_layout, activation,
                 static_cast<int64_t>(batchedGemm::gemm::BiasType::None), norm_topk_prob);
  launcher->set_routing_replay_out(routing_replay_out);
  return launcher;
}

std::unique_ptr<Fp8PerTensorStagedMoeLauncher> make_fp8_per_tensor_staged_launcher(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, Optional<TensorView> const& gemm1_weights,
    TensorView const& output1_scale_scalar, TensorView const& output1_scale_gate_scalar,
    Optional<TensorView> const& gemm2_weights, TensorView const& output2_scale_scalar,
    int64_t num_experts, int64_t top_k, Optional<int64_t> n_group, Optional<int64_t> topk_group,
    int64_t intermediate_size, int64_t local_expert_offset, int64_t local_num_experts,
    Optional<double> routed_scaling_factor, int64_t routing_method_type, int64_t tile_tokens_dim,
    int64_t weight_layout, int64_t activation_type, bool norm_topk_prob,
    Optional<TensorView> routing_replay_out) {
  auto const num_tokens = hidden_states.size(0);
  auto const hidden_size = hidden_states.size(1);
  auto const activation = validateAndCastActivationType(activation_type);

  auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
  args->num_tokens = num_tokens;
  args->num_experts = num_experts;
  args->hidden_size = hidden_size;
  args->hidden_size_output = hidden_size;
  args->top_k = top_k;
  args->n_group = n_group.value_or(0);
  args->topk_group = topk_group.value_or(0);
  args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
  args->local_expert_offset = local_expert_offset;
  args->local_num_experts = local_num_experts;
  args->intermediate_size = intermediate_size;
  args->do_finalize = true;
  args->output = nullptr;
  args->output_scale = nullptr;
  args->mDtypeOut = btg::Dtype::Bfloat16;
  args->mDtypeExpW = btg::Dtype::Bfloat16;

  auto launcher = std::make_unique<Fp8PerTensorStagedMoeLauncher>(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states, gemm1_weights,
      output1_scale_scalar, output1_scale_gate_scalar, gemm2_weights, output2_scale_scalar);
  launcher->init(std::move(args), tile_tokens_dim, routing_method_type,
                 /*use_shuffled_weight=*/true, weight_layout, activation,
                 static_cast<int64_t>(batchedGemm::gemm::BiasType::None), norm_topk_prob);
  launcher->set_routing_replay_out(routing_replay_out);
  return launcher;
}

std::unique_ptr<Fp8BlockScaleStagedMoeLauncher> make_fp8_block_scale_staged_launcher(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, TensorView const& hidden_states_scale,
    Optional<TensorView> const& gemm1_weights, Optional<TensorView> const& gemm1_weights_scale,
    Optional<TensorView> const& gemm2_weights, Optional<TensorView> const& gemm2_weights_scale,
    int64_t num_experts, int64_t top_k, Optional<int64_t> n_group, Optional<int64_t> topk_group,
    int64_t intermediate_size, int64_t local_expert_offset, int64_t local_num_experts,
    Optional<double> routed_scaling_factor, int64_t routing_method_type, int64_t tile_tokens_dim,
    int64_t weight_layout, int64_t activation_type, Fp8QuantizationType quantization_type,
    bool norm_topk_prob, Optional<TensorView> routing_replay_out) {
  auto const num_tokens = hidden_states.size(0);
  auto const hidden_size = hidden_states.size(1);
  auto const activation = validateAndCastActivationType(activation_type);

  auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
  args->num_tokens = num_tokens;
  args->num_experts = num_experts;
  args->hidden_size = hidden_size;
  args->hidden_size_output = hidden_size;
  args->top_k = top_k;
  args->n_group = n_group.value_or(0);
  args->topk_group = topk_group.value_or(0);
  args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
  args->local_expert_offset = local_expert_offset;
  args->local_num_experts = local_num_experts;
  args->intermediate_size = intermediate_size;
  args->do_finalize = true;
  args->output = nullptr;
  args->output_scale = nullptr;
  args->mDtypeOut = btg::Dtype::Bfloat16;
  args->mDtypeExpW = btg::Dtype::Bfloat16;

  auto launcher = std::make_unique<Fp8BlockScaleStagedMoeLauncher>(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states,
      hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale,
      quantization_type);
  launcher->init(std::move(args), tile_tokens_dim, routing_method_type,
                 /*use_shuffled_weight=*/true, weight_layout, activation,
                 static_cast<int64_t>(batchedGemm::gemm::BiasType::None), norm_topk_prob);
  launcher->set_routing_replay_out(routing_replay_out);
  return launcher;
}

}  // namespace

Array<Optional<Tensor>> trtllm_moe_run_routing(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, Optional<TensorView> const& gemm1_weights,
    Optional<TensorView> const& gemm2_weights, int64_t num_experts, int64_t top_k,
    Optional<int64_t> n_group, Optional<int64_t> topk_group, int64_t intermediate_size,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    int64_t routing_method_type, bool use_shuffled_weight, int64_t weight_layout, bool enable_pdl,
    Array<int64_t> moe_tactic, int64_t activation_type, bool norm_topk_prob,
    Optional<TensorView> routing_replay_out) {
  TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_bfloat16)
      << "Staged MoE routing (BF16): hidden_states must be bfloat16.";
  if (gemm1_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_bfloat16)
        << "Staged MoE routing (BF16): gemm1_weights must be bfloat16.";
  }
  if (gemm2_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_bfloat16)
        << "Staged MoE routing (BF16): gemm2_weights must be bfloat16.";
  }

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  auto const num_tokens = hidden_states.size(0);
  std::vector<int32_t> supported_tile_nums{8, 16, 32, 64, 128, 192, 256};
  auto const [tile_N, config] = resolveMoeTileAndConfig(moe_tactic, supported_tile_nums, num_tokens,
                                                        top_k, local_num_experts);
  (void)config;

  auto launcher = make_bf16_staged_launcher(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states, gemm1_weights,
      gemm2_weights, num_experts, top_k, n_group, topk_group, intermediate_size,
      local_expert_offset, local_num_experts, routed_scaling_factor, routing_method_type,
      use_shuffled_weight, weight_layout, tile_N, activation_type, norm_topk_prob,
      routing_replay_out);

  launcher->check_routing();
  launcher->prepare_routing();
  launcher->run_routing_kernel(enable_pdl);
  launcher->check_moe();
  launcher->prepare_external_gemm_buffers();

  return launcher->collect_routing_outputs();
}

// Checks the tensors and extents of a BF16 staged finalize; false when there is no token to
// finalize.
static bool check_staged_moe_finalize_args(TensorView gemm2_output, TensorView output,
                                           Optional<TensorView> const& expert_weights,
                                           TensorView expanded_idx_to_permuted_idx,
                                           TensorView total_num_padded_tokens, int64_t num_tokens,
                                           int64_t num_experts, int64_t top_k, int64_t hidden_size,
                                           Optional<TensorView> const& gemm2_output2) {
  TVM_FFI_ICHECK_GE(num_tokens, 0) << "Staged MoE finalize: num_tokens must be non-negative.";
  TVM_FFI_ICHECK_GT(num_experts, 0) << "Staged MoE finalize: num_experts must be positive.";
  TVM_FFI_ICHECK_GT(top_k, 0) << "Staged MoE finalize: top_k must be positive.";
  TVM_FFI_ICHECK_GT(hidden_size, 0) << "Staged MoE finalize: hidden_size must be positive.";
  TVM_FFI_ICHECK_LE(num_tokens, std::numeric_limits<int32_t>::max())
      << "Staged MoE finalize: num_tokens is too large for int32.";
  TVM_FFI_ICHECK_LE(num_experts, std::numeric_limits<int32_t>::max())
      << "Staged MoE finalize: num_experts is too large for int32.";
  TVM_FFI_ICHECK_LE(top_k, std::numeric_limits<int32_t>::max())
      << "Staged MoE finalize: top_k is too large for int32.";
  TVM_FFI_ICHECK_LE(hidden_size, std::numeric_limits<int32_t>::max())
      << "Staged MoE finalize: hidden_size is too large for int32.";
  int64_t const expanded_count = num_tokens * top_k;
  TVM_FFI_ICHECK_LE(expanded_count, std::numeric_limits<int32_t>::max())
      << "Staged MoE finalize: num_tokens * top_k is too large for int32 indexing.";

  TVM_FFI_ICHECK_EQ(output.dtype(), dl_bfloat16)
      << "Staged MoE finalize (BF16): output must be bfloat16.";
  TVM_FFI_ICHECK_EQ(output.ndim(), 2) << "Staged MoE finalize: output must be 2D.";
  TVM_FFI_ICHECK(output.IsContiguous()) << "Staged MoE finalize: output must be contiguous.";
  TVM_FFI_ICHECK_EQ(output.device().device_type, kDLCUDA)
      << "Staged MoE finalize: output must be a CUDA tensor.";
  TVM_FFI_ICHECK_EQ(output.size(0), num_tokens)
      << "Staged MoE finalize: output dim0 must match num_tokens.";
  TVM_FFI_ICHECK_EQ(output.size(1), hidden_size)
      << "Staged MoE finalize: output dim1 must match hidden_size.";

  auto const check_device = [&](TensorView const& tensor, char const* name) {
    TVM_FFI_ICHECK_EQ(tensor.device().device_type, output.device().device_type)
        << "Staged MoE finalize: " << name << " is on the wrong device type.";
    TVM_FFI_ICHECK_EQ(tensor.device().device_id, output.device().device_id)
        << "Staged MoE finalize: " << name << " must be on the same device as output.";
  };
  auto const check_gemm2_output = [&](TensorView const& tensor, char const* name) {
    TVM_FFI_ICHECK_EQ(tensor.dtype(), dl_bfloat16)
        << "Staged MoE finalize (BF16): " << name << " must be bfloat16.";
    TVM_FFI_ICHECK_EQ(tensor.ndim(), 2) << "Staged MoE finalize: " << name << " must be 2D.";
    TVM_FFI_ICHECK(tensor.IsContiguous())
        << "Staged MoE finalize: " << name << " must be contiguous.";
    check_device(tensor, name);
    TVM_FFI_ICHECK_GE(tensor.size(0), expanded_count)
        << "Staged MoE finalize: " << name << " dim0 must have capacity for num_tokens * top_k.";
    TVM_FFI_ICHECK_GE(tensor.size(1), output.size(1))
        << "Staged MoE finalize: " << name << " cannot be narrower than output.";
    TVM_FFI_ICHECK_LE(tensor.size(1), std::numeric_limits<int32_t>::max())
        << "Staged MoE finalize: " << name << " dim1 is too large for int32.";
  };
  check_gemm2_output(gemm2_output, "gemm2_output");

  if (gemm2_output2.has_value()) {
    check_gemm2_output(gemm2_output2.value(), "gemm2_output2");
    TVM_FFI_ICHECK_EQ(gemm2_output2.value().size(0), gemm2_output.size(0))
        << "Staged MoE finalize: both inputs must have the same token capacity.";
    TVM_FFI_ICHECK_EQ(gemm2_output2.value().size(1), gemm2_output.size(1))
        << "Staged MoE finalize: both inputs must have the same padded hidden size.";
  }
  if (num_tokens == 0) {
    return false;
  }

  TVM_FFI_ICHECK_EQ(expanded_idx_to_permuted_idx.dtype(), dl_int32)
      << "Staged MoE finalize: expanded_idx_to_permuted_idx must be int32.";
  TVM_FFI_ICHECK_EQ(expanded_idx_to_permuted_idx.ndim(), 1)
      << "Staged MoE finalize: expanded_idx_to_permuted_idx must be 1D.";
  TVM_FFI_ICHECK(expanded_idx_to_permuted_idx.IsContiguous())
      << "Staged MoE finalize: expanded_idx_to_permuted_idx must be contiguous.";
  check_device(expanded_idx_to_permuted_idx, "expanded_idx_to_permuted_idx");
  TVM_FFI_ICHECK_EQ(expanded_idx_to_permuted_idx.size(0), expanded_count)
      << "Staged MoE finalize: expanded_idx_to_permuted_idx must have num_tokens * top_k entries.";

  TVM_FFI_ICHECK_EQ(total_num_padded_tokens.dtype(), dl_int32)
      << "Staged MoE finalize: total_num_padded_tokens must be int32.";
  TVM_FFI_ICHECK_EQ(total_num_padded_tokens.ndim(), 1)
      << "Staged MoE finalize: total_num_padded_tokens must be 1D.";
  TVM_FFI_ICHECK(total_num_padded_tokens.IsContiguous())
      << "Staged MoE finalize: total_num_padded_tokens must be contiguous.";
  check_device(total_num_padded_tokens, "total_num_padded_tokens");
  TVM_FFI_ICHECK_GE(total_num_padded_tokens.size(0), 1)
      << "Staged MoE finalize: total_num_padded_tokens must contain at least one entry.";

  if (expert_weights.has_value()) {
    auto const& weights = expert_weights.value();
    TVM_FFI_ICHECK(weights.dtype() == dl_bfloat16 || weights.dtype() == dl_float32)
        << "Staged MoE finalize: expert_weights must be bfloat16 or float32.";
    // The kernel indexes expert_weights flat as [num_tokens * top_k].
    TVM_FFI_ICHECK(weights.IsContiguous())
        << "Staged MoE finalize: expert_weights must be contiguous.";
    check_device(weights, "expert_weights");
    TVM_FFI_ICHECK_EQ(weights.numel(), expanded_count)
        << "Staged MoE finalize: expert_weights must have num_tokens * top_k entries.";
  }
  return true;
}

// Reduces each token's expert rows into its `output` row. Tokens without a local expert get a zero
// row, or keep theirs as it is without zero_rows_without_local_expert.
void trtllm_moe_run_finalize(TensorView gemm2_output, TensorView output,
                             Optional<TensorView> const& expert_weights,
                             TensorView expanded_idx_to_permuted_idx,
                             TensorView total_num_padded_tokens, int64_t num_tokens,
                             int64_t num_experts, int64_t top_k, int64_t hidden_size,
                             bool enable_pdl, bool use_routing_scales_on_input,
                             Optional<TensorView> const& gemm2_output2,
                             bool zero_rows_without_local_expert) {
  if (!check_staged_moe_finalize_args(gemm2_output, output, expert_weights,
                                      expanded_idx_to_permuted_idx, total_num_padded_tokens,
                                      num_tokens, num_experts, top_k, hidden_size, gemm2_output2)) {
    return;
  }
  run_staged_moe_finalize(btg::Dtype::Bfloat16, expert_weights_dtype(expert_weights),
                          /*use_deep_seek_fp8=*/false, gemm2_output, output, expert_weights,
                          expanded_idx_to_permuted_idx, total_num_padded_tokens, num_tokens,
                          num_experts, top_k, enable_pdl, use_routing_scales_on_input,
                          gemm2_output2, zero_rows_without_local_expert);
}

// Finalize after an FC2 whose epilogue already stored each token with exactly one local expert
// in `output`, scaled by its expert weight: zero rows for tokens without a local expert (with
// zero_rows_without_local_expert) and the weighted sum of `gemm2_output` rows for tokens with
// several.
void trtllm_moe_run_finalize_multi_expert_tokens(
    TensorView gemm2_output, TensorView output, TensorView expert_weights,
    TensorView expanded_idx_to_permuted_idx, TensorView total_num_padded_tokens, int64_t num_tokens,
    int64_t num_experts, int64_t top_k, int64_t hidden_size, bool enable_pdl,
    bool zero_rows_without_local_expert) {
  if (!check_staged_moe_finalize_args(gemm2_output, output, expert_weights,
                                      expanded_idx_to_permuted_idx, total_num_padded_tokens,
                                      num_tokens, num_experts, top_k, hidden_size,
                                      /*gemm2_output2=*/Optional<TensorView>())) {
    return;
  }
  run_staged_moe_finalize(btg::Dtype::Bfloat16, expert_weights_dtype(expert_weights),
                          /*use_deep_seek_fp8=*/false, gemm2_output, output, expert_weights,
                          expanded_idx_to_permuted_idx, total_num_padded_tokens, num_tokens,
                          num_experts, top_k, enable_pdl,
                          /*use_routing_scales_on_input=*/false,
                          /*gemm2_output2=*/Optional<TensorView>(), zero_rows_without_local_expert,
                          /*single_expert_tokens_done=*/true);
}

void trtllm_moe_run_deepseek_fp8_activation(
    TensorView gemm1_output, TensorView gemm1_output_scale, TensorView activation_output,
    TensorView activation_output_scale, TensorView expanded_idx_to_permuted_idx,
    TensorView total_num_padded_tokens, TensorView cta_idx_xy_to_batch_idx,
    Optional<TensorView> gemm1_alpha, Optional<TensorView> gemm1_beta,
    Optional<TensorView> gemm1_clamp_limit, int64_t num_tokens, int64_t top_k,
    int64_t intermediate_size, int64_t local_num_experts, int64_t tile_tokens_dim,
    int64_t activation_type, bool enable_pdl, int64_t sf_block_size) {
  TVM_FFI_ICHECK(activation_type != static_cast<int64_t>(ActivationType::ClampedRelu2))
      << "Standalone DeepSeek FP8 activation does not support ClampedRelu2.";
  TVM_FFI_ICHECK(sf_block_size == 128 || sf_block_size == 32)
      << "DeepSeek FP8 activation: sf_block_size must be 128 or 32.";
  TVM_FFI_ICHECK_EQ(intermediate_size % sf_block_size, 0)
      << "DeepSeek FP8 activation: intermediate_size must be a multiple of sf_block_size.";
  TVM_FFI_ICHECK_EQ(gemm1_output.dtype(), dl_uint8)
      << "DeepSeek FP8 activation: gemm1_output must be uint8 FP8 storage.";
  TVM_FFI_ICHECK_EQ(gemm1_output_scale.dtype(), dl_float32)
      << "DeepSeek FP8 activation: gemm1_output_scale must be float32.";
  TVM_FFI_ICHECK_EQ(activation_output.dtype(), dl_uint8)
      << "DeepSeek FP8 activation: activation_output must be uint8 FP8 storage.";
  TVM_FFI_ICHECK_EQ(activation_output_scale.dtype(), dl_float32)
      << "DeepSeek FP8 activation: activation_output_scale must be float32.";
  TVM_FFI_ICHECK_EQ(expanded_idx_to_permuted_idx.dtype(), dl_int32)
      << "DeepSeek FP8 activation: expanded_idx_to_permuted_idx must be int32.";
  TVM_FFI_ICHECK_EQ(total_num_padded_tokens.dtype(), dl_int32)
      << "DeepSeek FP8 activation: total_num_padded_tokens must be int32.";
  TVM_FFI_ICHECK_EQ(cta_idx_xy_to_batch_idx.dtype(), dl_int32)
      << "DeepSeek FP8 activation: cta_idx_xy_to_batch_idx must be int32.";
  TVM_FFI_ICHECK_EQ(cta_idx_xy_to_batch_idx.ndim(), 1)
      << "DeepSeek FP8 activation: cta_idx_xy_to_batch_idx must be 1D.";
  TVM_FFI_ICHECK(cta_idx_xy_to_batch_idx.IsContiguous())
      << "DeepSeek FP8 activation: cta_idx_xy_to_batch_idx must be contiguous.";
  TVM_FFI_ICHECK_EQ(cta_idx_xy_to_batch_idx.device().device_type, kDLCUDA)
      << "DeepSeek FP8 activation: cta_idx_xy_to_batch_idx must be a CUDA tensor.";
  TVM_FFI_ICHECK_EQ(cta_idx_xy_to_batch_idx.device().device_id,
                    activation_output.device().device_id)
      << "DeepSeek FP8 activation: cta_idx_xy_to_batch_idx must be on the output device.";
  TVM_FFI_ICHECK(tile_tokens_dim > 0)
      << "DeepSeek FP8 activation: tile_tokens_dim must be positive.";
  TVM_FFI_ICHECK(local_num_experts > 0)
      << "DeepSeek FP8 activation: local_num_experts must be positive.";

  auto const activation = validateAndCastActivationType(activation_type);
  // Both scale buffers are [row_blocks, padded_tokens] and the kernel indexes them by
  // sf_block_size, so their leading dims must match the block the caller named.
  int64_t const gemm1_cols = intermediate_size * (isGatedActivation(activation) ? 2 : 1);
  TVM_FFI_ICHECK(gemm1_output_scale.ndim() == 2 &&
                 gemm1_output_scale.size(0) == gemm1_cols / sf_block_size)
      << "DeepSeek FP8 activation: gemm1_output_scale must be [" << gemm1_cols / sf_block_size
      << ", padded_tokens] for sf_block_size " << sf_block_size << ".";
  TVM_FFI_ICHECK(activation_output_scale.ndim() == 2 &&
                 activation_output_scale.size(0) == intermediate_size / sf_block_size &&
                 activation_output_scale.size(1) == gemm1_output_scale.size(1))
      << "DeepSeek FP8 activation: activation_output_scale must be ["
      << intermediate_size / sf_block_size << ", " << gemm1_output_scale.size(1) << "].";
  TVM_FFI_ICHECK(activation == ActivationType::Swiglu || activation == ActivationType::Situ)
      << "DeepSeek FP8 activation only supports Swiglu and Situ, got " << activation_type << ".";
  auto check_optional_param = [&](Optional<TensorView> const& tensor, char const* name) {
    if (!tensor.has_value()) {
      return;
    }
    auto const& value = tensor.value();
    TVM_FFI_ICHECK_EQ(value.dtype(), dl_float32) << name << " must be float32.";
    TVM_FFI_ICHECK_EQ(value.ndim(), 1) << name << " must be 1D.";
    TVM_FFI_ICHECK(value.size(0) >= local_num_experts)
        << name << " must have at least local_num_experts elements.";
    TVM_FFI_ICHECK(value.IsContiguous()) << name << " must be contiguous.";
    TVM_FFI_ICHECK_EQ(value.device().device_type, kDLCUDA) << name << " must be a CUDA tensor.";
    TVM_FFI_ICHECK_EQ(value.device().device_id, activation_output.device().device_id)
        << name << " must be on the output device.";
  };
  check_optional_param(gemm1_alpha, "gemm1_alpha");
  check_optional_param(gemm1_beta, "gemm1_beta");
  check_optional_param(gemm1_clamp_limit, "gemm1_clamp_limit");

  moe::dev::activation::Data activationData;
  activationData.mDtypeElt = btg::Dtype::E4m3;
  activationData.mUsePdl = enable_pdl;
  activationData.mUseDeepSeekFp8 = true;
  activationData.mDeepSeekSfBlockSize = static_cast<int32_t>(sf_block_size);
  activationData.mUseSitu = activation == ActivationType::Situ;
  activationData.inPtr = const_cast<void*>(gemm1_output.data_ptr());
  activationData.outPtr = activation_output.data_ptr();
  activationData.inDqSfsPtr = static_cast<float*>(const_cast<void*>(gemm1_output_scale.data_ptr()));
  activationData.outDqSfsPtr = static_cast<float*>(activation_output_scale.data_ptr());
  activationData.innerDim =
      static_cast<int32_t>(intermediate_size * (isGatedActivation(activation) ? 2 : 1));
  activationData.topK = static_cast<int32_t>(top_k);
  activationData.numTokens = static_cast<int32_t>(num_tokens);
  activationData.expandedIdxToPermutedIdx =
      static_cast<int32_t*>(const_cast<void*>(expanded_idx_to_permuted_idx.data_ptr()));
  activationData.totalNumPaddedTokens =
      static_cast<int32_t*>(const_cast<void*>(total_num_padded_tokens.data_ptr()));
  activationData.gatedActAlphaPtr =
      gemm1_alpha.has_value() ? static_cast<float*>(gemm1_alpha.value().data_ptr()) : nullptr;
  activationData.gatedActBetaPtr =
      gemm1_beta.has_value() ? static_cast<float*>(gemm1_beta.value().data_ptr()) : nullptr;
  activationData.gatedActClampLimitPtr =
      gemm1_clamp_limit.has_value() ? static_cast<float*>(gemm1_clamp_limit.value().data_ptr())
                                    : nullptr;
  activationData.ctaIdxXyToBatchIdx =
      static_cast<int32_t*>(const_cast<void*>(cta_idx_xy_to_batch_idx.data_ptr()));
  activationData.tileTokensDim = static_cast<int32_t>(tile_tokens_dim);

  cudaStream_t stream = get_stream(activation_output.device());
  moe::dev::activation::run(activationData, stream);
  sync_check_cuda_error(stream);
}

template <bool FusedFinalize>
Array<Optional<Tensor>> trtllm_moe_run_routing_fp4_nvfp4(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, TensorView const& hidden_states_scale,
    Optional<TensorView> const& gemm1_weights, Optional<TensorView> const& gemm1_weights_scale,
    Optional<TensorView> const& gemm2_weights, Optional<TensorView> const& gemm2_weights_scale,
    TensorView const& output1_scale_scalar, TensorView const& output1_scale_gate_scalar,
    TensorView const& output2_scale_scalar, int64_t num_experts, int64_t top_k,
    Optional<int64_t> n_group, Optional<int64_t> topk_group, int64_t intermediate_size,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    int64_t routing_method_type, bool enable_pdl, Array<int64_t> moe_tactic, int64_t weight_layout,
    int64_t activation_type, bool norm_topk_prob, Array<Tensor> routing_metadata,
    Optional<TensorView> routing_replay_out) {
  TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_uint8)
      << "Staged FP4 MoE routing: hidden_states must be packed fp4 uint8.";
  TVM_FFI_ICHECK_EQ(hidden_states_scale.dtype(), dl_float8_e4m3fn)
      << "Staged FP4 MoE routing: hidden_states_scale must be float8_e4m3fn.";
  if (gemm1_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_uint8)
        << "Staged FP4 MoE routing: gemm1_weights must be packed fp4 uint8.";
  }
  if (gemm2_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_uint8)
        << "Staged FP4 MoE routing: gemm2_weights must be packed fp4 uint8.";
  }

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  auto const num_tokens = hidden_states.size(0);
  auto const supported_tile_nums =
      Fp4Nvfp4StagedMoeLauncher::getSupportedTileNums(btg::Dtype::E2m1);
  auto const [tile_N, config] = resolveMoeTileAndConfig(moe_tactic, supported_tile_nums, num_tokens,
                                                        top_k, local_num_experts);
  (void)config;

  auto launcher = make_fp4_nvfp4_staged_launcher(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states,
      hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale,
      output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar, num_experts, top_k,
      n_group, topk_group, intermediate_size, local_expert_offset, local_num_experts,
      routed_scaling_factor, routing_method_type, tile_N, weight_layout, activation_type,
      norm_topk_prob, routing_replay_out);

  launcher->check_routing();
  if (routing_metadata.empty()) {
    launcher->prepare_routing();
    if constexpr (FusedFinalize) {
      launcher->prepare_fused_finalize_routing();
    }
    launcher->run_routing_kernel(enable_pdl);
  } else {
    // Fused finalize needs the permuted-to-expanded map the routing kernel writes.
    TVM_FFI_ICHECK(!FusedFinalize)
        << "Staged FP4 MoE routing: fused finalize is not supported with routing metadata.";
    // Routing was built earlier into the caller's metadata for this tile: skip the routing kernel.
    auto const metadata = RoutingMetadataBuffers::from_ffi(routing_metadata);
    validateRoutingMetadata(metadata, num_tokens, top_k, num_experts, tile_N,
                            hidden_states.device(), metadata.expert_weights.dtype());
    launcher->use_routing_metadata(metadata);
  }
  launcher->check_moe();
  launcher->prepare_external_gemm_buffers(!FusedFinalize);

  return launcher->collect_routing_outputs(FusedFinalize);
}

Array<Optional<Tensor>> trtllm_moe_run_routing_fp4_mxfp4_mxfp8(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, TensorView const& hidden_states_scale,
    Optional<TensorView> const& gemm1_weights, Optional<TensorView> const& gemm1_weights_scale,
    Optional<TensorView> const& gemm2_weights, Optional<TensorView> const& gemm2_weights_scale,
    TensorView const& output1_scale_scalar, TensorView const& output1_scale_gate_scalar,
    TensorView const& output2_scale_scalar, int64_t num_experts, int64_t top_k,
    Optional<int64_t> n_group, Optional<int64_t> topk_group, int64_t intermediate_size,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    int64_t routing_method_type, bool enable_pdl, Array<int64_t> moe_tactic, int64_t weight_layout,
    int64_t activation_type, bool norm_topk_prob, Optional<TensorView> routing_replay_out) {
  TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_float8_e4m3fn)
      << "Staged MXFP4xMXFP8 MoE routing: hidden_states must be float8_e4m3fn.";
  TVM_FFI_ICHECK_EQ(hidden_states_scale.dtype(), dl_float8_e4m3fn)
      << "Staged MXFP4xMXFP8 MoE routing: hidden_states_scale must be float8_e4m3fn.";
  if (gemm1_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_uint8)
        << "Staged MXFP4xMXFP8 MoE routing: gemm1_weights must be packed fp4 uint8.";
  }
  if (gemm2_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_uint8)
        << "Staged MXFP4xMXFP8 MoE routing: gemm2_weights must be packed fp4 uint8.";
  }
  if (gemm1_weights_scale.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm1_weights_scale.value().dtype(), dl_float8_e4m3fn)
        << "Staged MXFP4xMXFP8 MoE routing: gemm1_weights_scale must be float8_e4m3fn.";
  }
  if (gemm2_weights_scale.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm2_weights_scale.value().dtype(), dl_float8_e4m3fn)
        << "Staged MXFP4xMXFP8 MoE routing: gemm2_weights_scale must be float8_e4m3fn.";
  }

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  auto const num_tokens = hidden_states.size(0);
  auto const supported_tile_nums =
      Fp4Nvfp4StagedMoeLauncher::getSupportedTileNums(btg::Dtype::MxE4m3);
  auto const [tile_N, config] = resolveMoeTileAndConfig(moe_tactic, supported_tile_nums, num_tokens,
                                                        top_k, local_num_experts);
  (void)config;

  auto launcher = make_fp4_mxfp4_mxfp8_staged_launcher(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states,
      hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale,
      output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar, num_experts, top_k,
      n_group, topk_group, intermediate_size, local_expert_offset, local_num_experts,
      routed_scaling_factor, routing_method_type, tile_N, weight_layout, activation_type,
      norm_topk_prob, routing_replay_out);

  launcher->check_routing();
  launcher->prepare_routing();
  launcher->run_routing_kernel(enable_pdl);
  launcher->check_moe();
  launcher->prepare_external_gemm_buffers();

  return launcher->collect_routing_outputs();
}

Array<Optional<Tensor>> trtllm_moe_run_routing_fp4_mxfp4_bf16(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, Optional<TensorView> const& gemm1_weights,
    Optional<TensorView> const& gemm1_weights_scale, Optional<TensorView> const& gemm2_weights,
    Optional<TensorView> const& gemm2_weights_scale, TensorView const& output1_scale_scalar,
    TensorView const& output1_scale_gate_scalar, TensorView const& output2_scale_scalar,
    int64_t num_experts, int64_t top_k, Optional<int64_t> n_group, Optional<int64_t> topk_group,
    int64_t intermediate_size, int64_t local_expert_offset, int64_t local_num_experts,
    Optional<double> routed_scaling_factor, int64_t routing_method_type, bool enable_pdl,
    Array<int64_t> moe_tactic, int64_t weight_layout, int64_t activation_type, bool norm_topk_prob,
    Optional<TensorView> routing_replay_out) {
  TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_bfloat16)
      << "Staged MXFP4xBF16 MoE routing: hidden_states must be bfloat16.";
  if (gemm1_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_uint8)
        << "Staged MXFP4xBF16 MoE routing: gemm1_weights must be packed fp4 uint8.";
  }
  if (gemm2_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_uint8)
        << "Staged MXFP4xBF16 MoE routing: gemm2_weights must be packed fp4 uint8.";
  }
  if (gemm1_weights_scale.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm1_weights_scale.value().dtype(), dl_float8_e4m3fn)
        << "Staged MXFP4xBF16 MoE routing: gemm1_weights_scale must be float8_e4m3fn.";
  }
  if (gemm2_weights_scale.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm2_weights_scale.value().dtype(), dl_float8_e4m3fn)
        << "Staged MXFP4xBF16 MoE routing: gemm2_weights_scale must be float8_e4m3fn.";
  }

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  auto const num_tokens = hidden_states.size(0);
  auto const supported_tile_nums =
      Fp4Nvfp4StagedMoeLauncher::getSupportedTileNums(btg::Dtype::Bfloat16);
  auto const [tile_N, config] = resolveMoeTileAndConfig(moe_tactic, supported_tile_nums, num_tokens,
                                                        top_k, local_num_experts);
  (void)config;

  auto launcher = make_fp4_mxfp4_bf16_staged_launcher(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states, gemm1_weights,
      gemm1_weights_scale, gemm2_weights, gemm2_weights_scale, output1_scale_scalar,
      output1_scale_gate_scalar, output2_scale_scalar, num_experts, top_k, n_group, topk_group,
      intermediate_size, local_expert_offset, local_num_experts, routed_scaling_factor,
      routing_method_type, tile_N, weight_layout, activation_type, norm_topk_prob,
      routing_replay_out);

  launcher->check_routing();
  launcher->prepare_routing();
  launcher->run_routing_kernel(enable_pdl);
  launcher->check_moe();
  launcher->prepare_external_gemm_buffers();

  return launcher->collect_routing_outputs();
}

Array<Optional<Tensor>> trtllm_moe_run_routing_fp8_per_tensor(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, Optional<TensorView> const& gemm1_weights,
    TensorView const& output1_scale_scalar, TensorView const& output1_scale_gate_scalar,
    Optional<TensorView> const& gemm2_weights, TensorView const& output2_scale_scalar,
    int64_t num_experts, int64_t top_k, Optional<int64_t> n_group, Optional<int64_t> topk_group,
    int64_t intermediate_size, int64_t local_expert_offset, int64_t local_num_experts,
    Optional<double> routed_scaling_factor, int64_t routing_method_type,
    bool use_routing_scales_on_input, bool enable_pdl, Array<int64_t> moe_tactic,
    int64_t weight_layout, int64_t activation_type, bool norm_topk_prob,
    Optional<TensorView> routing_replay_out) {
  TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_float8_e4m3fn)
      << "Staged FP8 MoE routing: hidden_states must be float8_e4m3fn.";
  if (gemm1_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_float8_e4m3fn)
        << "Staged FP8 MoE routing: gemm1_weights must be float8_e4m3fn.";
  }
  if (gemm2_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_float8_e4m3fn)
        << "Staged FP8 MoE routing: gemm2_weights must be float8_e4m3fn.";
  }

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  auto const num_tokens = hidden_states.size(0);
  std::vector<int32_t> supported_tile_nums{8, 16, 32, 64, 128, 256};
  auto const [tile_N, config] = resolveMoeTileAndConfig(moe_tactic, supported_tile_nums, num_tokens,
                                                        top_k, local_num_experts);
  (void)config;

  auto launcher = make_fp8_per_tensor_staged_launcher(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states, gemm1_weights,
      output1_scale_scalar, output1_scale_gate_scalar, gemm2_weights, output2_scale_scalar,
      num_experts, top_k, n_group, topk_group, intermediate_size, local_expert_offset,
      local_num_experts, routed_scaling_factor, routing_method_type, tile_N, weight_layout,
      activation_type, norm_topk_prob, routing_replay_out);

  launcher->check_routing();
  launcher->prepare_routing();
  launcher->run_routing_kernel(enable_pdl, use_routing_scales_on_input);
  launcher->check_moe();
  launcher->prepare_external_gemm_buffers();

  return launcher->collect_routing_outputs();
}

Array<Optional<Tensor>> trtllm_moe_run_routing_fp8_block_scale(
    Optional<TensorView> const& routing_logits, Optional<TensorView> const& routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights,
    TensorView const& hidden_states, TensorView const& hidden_states_scale,
    Optional<TensorView> const& gemm1_weights, Optional<TensorView> const& gemm1_weights_scale,
    Optional<TensorView> const& gemm2_weights, Optional<TensorView> const& gemm2_weights_scale,
    int64_t num_experts, int64_t top_k, Optional<int64_t> n_group, Optional<int64_t> topk_group,
    int64_t intermediate_size, int64_t local_expert_offset, int64_t local_num_experts,
    Optional<double> routed_scaling_factor, int64_t routing_method_type, bool enable_pdl,
    Array<int64_t> moe_tactic, int64_t weight_layout, int64_t activation_type,
    int64_t fp8_quantization_type, bool norm_topk_prob, Optional<TensorView> routing_replay_out) {
  auto const quantization_type = static_cast<Fp8QuantizationType>(fp8_quantization_type);
  TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_float8_e4m3fn)
      << "Staged FP8 block-scale MoE routing: hidden_states must be float8_e4m3fn.";
  if (gemm1_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_float8_e4m3fn)
        << "Staged FP8 block-scale MoE routing: gemm1_weights must be float8_e4m3fn.";
  }
  if (gemm2_weights.has_value()) {
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_float8_e4m3fn)
        << "Staged FP8 block-scale MoE routing: gemm2_weights must be float8_e4m3fn.";
  }

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  auto const num_tokens = hidden_states.size(0);
  std::vector<int32_t> supported_tile_nums{8, 16, 32, 64, 128};
  if (quantization_type == Fp8QuantizationType::MxFp8) {
    supported_tile_nums.push_back(256);
  }
  auto const [tile_N, config] = resolveMoeTileAndConfig(moe_tactic, supported_tile_nums, num_tokens,
                                                        top_k, local_num_experts);
  (void)config;

  auto launcher = make_fp8_block_scale_staged_launcher(
      routing_logits, routing_bias, expert_indices, expert_weights, hidden_states,
      hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale,
      num_experts, top_k, n_group, topk_group, intermediate_size, local_expert_offset,
      local_num_experts, routed_scaling_factor, routing_method_type, tile_N, weight_layout,
      activation_type, quantization_type, norm_topk_prob, routing_replay_out);

  launcher->check_routing();
  launcher->prepare_routing();
  launcher->run_routing_kernel(enable_pdl);
  launcher->check_moe();
  launcher->prepare_external_gemm_buffers();

  return launcher->collect_routing_outputs();
}

class Fp8PerTensorLauncher : public FusedMoeLauncher {
 public:
  static constexpr std::array<int32_t, 5> mSupportedTileNums = {8, 16, 32, 64, 128};

  Fp8PerTensorLauncher(Optional<TensorView> const& routing_logits,
                       Optional<TensorView> const& routing_bias, TensorView const& hidden_states,
                       TensorView const& gemm1_weights, TensorView const& output1_scales_scalar,
                       TensorView const& output1_scales_gate_scalar,
                       TensorView const& gemm2_weights, TensorView const& output2_scales_scalar,
                       Optional<TensorView> const& gemm1_clamp_limit,
                       Optional<TensorView> const& expert_indices = Optional<TensorView>(),
                       Optional<TensorView> const& expert_weights = Optional<TensorView>(),
                       RoutingInputMode routing_input_mode = RoutingInputMode::FromLogits)
      : FusedMoeLauncher(routing_logits, routing_bias, hidden_states, gemm1_weights,
                         Optional<TensorView>(), Optional<TensorView>(output1_scales_scalar),
                         Optional<TensorView>(output1_scales_gate_scalar), gemm2_weights,
                         Optional<TensorView>(output2_scales_scalar), Optional<TensorView>(),
                         routing_input_mode),
        expert_indices(expert_indices),
        expert_weights(expert_weights),
        gemm1_clamp_limit(gemm1_clamp_limit),
        use_routing_scales_on_input(false) {}

  bool has_precomputed_routing() const {
    return expert_indices.has_value() && expert_indices.value().ndim() == 2 &&
           expert_indices.value().size(0) > 0;
  }

  void init(std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>&& args,
            int64_t tile_tokens_dim, int64_t routing_method_type, bool use_shuffled_weight,
            int64_t weight_layout, bool use_routing_scales_on_input_param,
            ActivationType activation_type, bool norm_topk_prob = true) {
    this->use_routing_scales_on_input = use_routing_scales_on_input_param;
    args->mUseRoutingScalesOnInput = use_routing_scales_on_input_param;

    auto dtype = hidden_states.dtype();
    if (dtype == dl_float16) {
      mDtypeAct = btg::Dtype::Fp16;
    } else if (dtype == dl_bfloat16) {
      mDtypeAct = btg::Dtype::Bfloat16;
    } else if (dtype == dl_float8_e4m3fn) {
      mDtypeAct = btg::Dtype::E4m3;
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError) << "Unsupported input dtype for FP8 MoE.";
    }
    mDtypeWeights = btg::Dtype::E4m3;

    FusedMoeLauncher::init_common(
        std::move(args), tile_tokens_dim, routing_method_type, use_shuffled_weight, weight_layout,
        activation_type, static_cast<int64_t>(batchedGemm::gemm::BiasType::None), norm_topk_prob);
  }

  void check_routing() const override {
    FusedMoeLauncher::check_routing_common();
    if (has_precomputed_routing()) {
      TVM_FFI_ICHECK_EQ(expert_indices.value().size(0), hidden_states.size(0))
          << "expert_indices and hidden_states must have same number of tokens.";
      TVM_FFI_ICHECK_EQ(expert_indices.value().size(1), args->top_k)
          << "expert_indices dim1 must match top_k.";
      TVM_FFI_ICHECK_EQ(expert_indices.value().dtype(), dl_int32)
          << "expert_indices must be int32.";
    }
    if (is_unpacked_routing()) {
      TVM_FFI_ICHECK(has_precomputed_routing())
          << "expert_indices must be a 2D [num_tokens, top_k] tensor for unpacked precomputed "
             "routing.";
      TVM_FFI_ICHECK(expert_weights.has_value())
          << "expert_weights is required for unpacked precomputed routing.";
      auto const& weights = expert_weights.value();
      TVM_FFI_ICHECK(weights.dtype() == dl_bfloat16 || weights.dtype() == dl_float32)
          << "expert_weights must be bfloat16 or float32 for unpacked precomputed routing.";
      TVM_FFI_ICHECK_EQ(weights.ndim(), 2) << "expert_weights must be 2D.";
      TVM_FFI_ICHECK_EQ(weights.size(0), hidden_states.size(0))
          << "expert_weights and hidden_states must have same number of tokens.";
      TVM_FFI_ICHECK_EQ(weights.size(1), args->top_k) << "expert_weights dim1 must match top_k.";
    }
  }

  void prepare_routing() override {
    FusedMoeLauncher::prepare_routing_common();

    if (has_precomputed_routing()) {
      workspace.routing_expert_indexes =
          static_cast<int*>(const_cast<void*>(expert_indices.value().data_ptr()));
    }

    auto dtype = hidden_states.dtype();
    if (dtype == dl_float16) {
      args->mDtypeElt = btg::Dtype::Fp16;
    } else if (dtype == dl_bfloat16) {
      args->mDtypeElt = btg::Dtype::Bfloat16;
    } else if (dtype == dl_float8_e4m3fn) {
      args->mDtypeElt = btg::Dtype::E4m3;
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError) << "Unsupported input dtype for MoE.";
    }

    args->mDtypeOut = btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = false;

    auto const routing_bias_dtype =
        routing_bias.has_value() ? routing_bias.value().dtype() : dl_bfloat16;
    mRoutingBiasDtype = routing_bias_dtype == dl_bfloat16 ? btg::Dtype::Bfloat16 : btg::Dtype::Fp32;

    auto const routing_logits_dtype =
        routing_logits.has_value() ? routing_logits.value().dtype() : dl_bfloat16;
    mRoutingLogitsDtype =
        routing_logits_dtype == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;

    if (is_unpacked_routing()) {
      auto const& weights = expert_weights.value();
      args->mDtypeExpW = expert_weights_dtype(weights);
      workspace.expert_weights = const_cast<void*>(weights.data_ptr());
    } else {
      FusedMoeLauncher::expert_weights =
          _alloc_tensor({args->num_tokens, args->top_k}, dl_bfloat16, hidden_states.device());
      workspace.expert_weights = FusedMoeLauncher::expert_weights.value().data_ptr();
    }
    if (static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::Llama4) {
      if (is_unpacked_routing() && expert_weights.value().dtype() == dl_float32) {
        auto const& weights = expert_weights.value();
        routing_scales =
            _alloc_tensor({args->num_tokens, args->top_k}, dl_bfloat16, hidden_states.device());
        // A size query only counts routing_scales; it has no storage to cast into.
        if (!scratch_.measuring()) {
          cast_fp32_to_bf16(routing_scales.data_ptr(), weights.data_ptr(), weights.numel(),
                            get_stream(hidden_states.device()));
        }
        workspace.token_scales = routing_scales.data_ptr();
      } else {
        workspace.token_scales = workspace.expert_weights;
      }
    }
  }

  int32_t* precomputed_expert_ids() const override {
    return expert_indices.has_value() ? unpacked_expert_ids(expert_indices.value()) : nullptr;
  }

  void check_moe() const override {
    FusedMoeLauncher::check_moe_common();

    check_optional_per_expert_float_tensor(gemm1_clamp_limit, "gemm1_clamp_limit");
    TVM_FFI_ICHECK(!gemm1_clamp_limit.has_value() || activation_type == ActivationType::SwigluStep)
        << "FP8 per-tensor gemm1_clamp_limit is supported for SwigluStep only.";

    TVM_FFI_ICHECK(output1_scales_scalar.has_value())
        << "output1_scales_scalar is required for FP8 MoE";
    TVM_FFI_ICHECK_EQ(output1_scales_scalar.value().dtype(), dl_float32)
        << "output1_scales_scalar must be float.";
    TVM_FFI_ICHECK_EQ(output1_scales_scalar.value().ndim(), 1)
        << "output1_scales_scalar must be 1D.";
    TVM_FFI_ICHECK_EQ(output1_scales_scalar.value().size(0), args->local_num_experts)
        << "output1_scales_scalar has incorrect dim 0.";

    TVM_FFI_ICHECK(output1_scales_gate_scalar.has_value())
        << "output1_scales_gate_scalar is required for FP8 MoE";
    TVM_FFI_ICHECK_EQ(output1_scales_gate_scalar.value().dtype(), dl_float32)
        << "output1_scales_gate_scalar must be float.";
    TVM_FFI_ICHECK_EQ(output1_scales_gate_scalar.value().ndim(), 1)
        << "output1_scales_gate_scalar must be 1D.";
    TVM_FFI_ICHECK_EQ(output1_scales_gate_scalar.value().size(0), args->local_num_experts)
        << "output1_scales_gate_scalar has incorrect dim 0.";

    TVM_FFI_ICHECK(output2_scales_scalar.has_value())
        << "output2_scales_scalar is required for FP8 MoE";
    TVM_FFI_ICHECK_EQ(output2_scales_scalar.value().dtype(), dl_float32)
        << "output2_scales_scalar must be float.";
    TVM_FFI_ICHECK_EQ(output2_scales_scalar.value().ndim(), 1)
        << "output2_scales_scalar must be 1D.";
    TVM_FFI_ICHECK_EQ(output2_scales_scalar.value().size(0), args->local_num_experts)
        << "output2_scales_scalar has incorrect dim 0.";

    TVM_FFI_ICHECK(hidden_states.dtype() == dl_float8_e4m3fn ||
                   hidden_states.dtype() == dl_float16 || hidden_states.dtype() == dl_bfloat16)
        << "FP8 MoE: hidden_states must be float8_e4m3fn, float16, or bfloat16.";
    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_float8_e4m3fn)
        << "FP8 MoE: gemm1_weights must be float8_e4m3fn.";
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_float8_e4m3fn)
        << "FP8 MoE: gemm2_weights must be float8_e4m3fn.";
  }

  /** Allocate and bind one ordinary FP8 per-tensor MoE body workspace. */
  void prepare_moe(int64_t& moe_tactic) override {
    FusedMoeLauncher::prepare_moe_common(moe_tactic);

    int32_t max_num_padded_tokens_gemm1 = workspace.total_max_padded_tokens + args->num_experts;
    int32_t max_num_padded_tokens_gemm2 = workspace.total_max_padded_tokens;

    gemm1_output = _alloc_tensor({max_num_padded_tokens_gemm1, 2 * args->intermediate_size},
                                 dl_uint8, hidden_states.device());
    gemm1_output_scale =
        _alloc_tensor({2 * args->intermediate_size / 128, max_num_padded_tokens_gemm1}, dl_float32,
                      hidden_states.device());

    // gemm2_output is GEMM2's destination and finalize reads it at the GEMM2 stride, so it must
    // be sized by GEMM2's N, not by the (possibly narrower) caller output width.
    auto const hidden_size_output = gemm2_output_hidden_size();
    gemm2_output = _alloc_tensor({max_num_padded_tokens_gemm2, hidden_size_output}, dl_bfloat16,
                                 hidden_states.device());

    workspace.hidden_states_scale_linear = nullptr;
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = static_cast<float*>(gemm1_output_scale.data_ptr());
    workspace.activation_output = nullptr;
    workspace.activation_output_scale = nullptr;
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;

    // Only the finalize step writes `output`; when do_finalize is false the
    // result is taken from gemm2_output instead, so skip this allocation.
    if (args->do_finalize && args->output == nullptr) {
      output =
          alloc_tensor({args->num_tokens, args->hidden_size_output.value_or(args->hidden_size)},
                       dl_bfloat16, hidden_states.device());
      args->output = output.value().data_ptr();
    }
    args->output_scale = nullptr;

    // Set scale pointers
    TVM_FFI_ICHECK(output1_scales_scalar.has_value());
    TVM_FFI_ICHECK(output1_scales_gate_scalar.has_value());
    TVM_FFI_ICHECK(output2_scales_scalar.has_value());

    args->output1_scales_scalar = static_cast<float*>(output1_scales_scalar.value().data_ptr());
    args->output1_scales_gate_scalar =
        static_cast<float*>(output1_scales_gate_scalar.value().data_ptr());
    args->output2_scales_scalar = static_cast<float*>(output2_scales_scalar.value().data_ptr());
    args->gemm1_clamp_limit = gemm1_clamp_limit.has_value()
                                  ? static_cast<float*>(gemm1_clamp_limit.value().data_ptr())
                                  : nullptr;
  }

  /** Allocate graph-stable FP8 per-tensor buffers for one exact routed body. */
  FP8PerTensorDABodyBuffers prepare_da_body(RoutingMetadataBuffers const& routing_metadata,
                                            int64_t moe_tactic) {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    TVM_FFI_ICHECK(args->do_finalize) << "FP8 per-tensor DA bodies require finalized output.";
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = expert_weights_dtype(routing_metadata.expert_weights);
    check_moe();
    prepare_moe(moe_tactic);
    return {gemm1_output, gemm1_output_scale, gemm2_output, workspace_fc1, workspace_fc2};
  }

  /** Launch one exact FP8 per-tensor body from prepared routing metadata. */
  void run_da_body(RoutingMetadataBuffers const& routing_metadata,
                   FP8PerTensorDABodyBuffers const& prepared, int64_t moe_tactic, bool enable_pdl) {
    // Rebind the selected tile's routing record before resolving the complete body tactic.
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    TVM_FFI_ICHECK(args->do_finalize) << "FP8 per-tensor DA bodies require finalized output.";
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = expert_weights_dtype(routing_metadata.expert_weights);
    prepare_moe_runner(moe_tactic);
    workspace.hidden_states_scale_linear = nullptr;
    workspace.activation_output = nullptr;
    workspace.activation_output_scale = nullptr;
    workspace.gemm2_output_scale = nullptr;
    prepared.bind(workspace);
    TVM_FFI_ICHECK(output1_scales_scalar.has_value());
    TVM_FFI_ICHECK(output1_scales_gate_scalar.has_value());
    TVM_FFI_ICHECK(output2_scales_scalar.has_value());
    args->output1_scales_scalar = static_cast<float*>(output1_scales_scalar.value().data_ptr());
    args->output1_scales_gate_scalar =
        static_cast<float*>(output1_scales_gate_scalar.value().data_ptr());
    args->output2_scales_scalar = static_cast<float*>(output2_scales_scalar.value().data_ptr());
    args->gemm1_clamp_limit = gemm1_clamp_limit.has_value()
                                  ? static_cast<float*>(gemm1_clamp_limit.value().data_ptr())
                                  : nullptr;
    // Preserve Llama4's routing-scale convention while launching through the typed FP8 ABI.
    if (static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::Llama4) {
      workspace.token_scales = workspace.expert_weights;
    }
    cudaStream_t stream = get_stream(hidden_states.device());
    moe_runner->run(*args, workspace, hidden_states.device().device_id, stream, moe_tactic,
                    enable_pdl);
  }

 private:
  Optional<TensorView> expert_indices;
  Optional<TensorView> expert_weights;
  Optional<TensorView> gemm1_clamp_limit;
  bool use_routing_scales_on_input;
  Tensor gemm1_output_scale;
  Tensor activation_output_scale;
  Tensor routing_scales;

 public:
  static Array<Array<int64_t>> getValidConfigs(
      int64_t top_k, int64_t hidden_size, int64_t hidden_size_output, int64_t intermediate_size,
      int64_t num_local_experts, int64_t num_experts, int64_t num_tokens, int64_t act_type,
      bool use_shuffled_weight, int64_t weight_layout, btg::Dtype dtype_act,
      btg::Dtype dtype_weights, bool use_routing_scales_on_input) {
    Array<Array<int64_t>> valid_configs;
    hidden_size_output = hidden_size_output > 0 ? hidden_size_output : hidden_size;

    std::vector<int32_t> supported_tile_nums(mSupportedTileNums.begin(), mSupportedTileNums.end());
    std::set<int32_t> selected_tile_nums = computeSelectedTileN(
        supported_tile_nums, num_tokens, top_k, num_local_experts, num_experts);

    for (int32_t tile_N : selected_tile_nums) {
      auto moe_runner = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner>(
          dtype_act, dtype_weights,
          false,  // useDeepSeekFp8
          tile_N, static_cast<ActivationType>(act_type), use_shuffled_weight,
          static_cast<batchedGemm::gemm::MatrixLayout>(weight_layout),
          // FP8 per-tensor doesn't use Mn-bias (LoRA) cubins.
          /*gemm1BiasType*/ batchedGemm::gemm::BiasType::None,
          /*usePerTokenScalingGemm1*/ use_routing_scales_on_input,
          /*usePerTokenScalingGemm2*/ false, false, false);

      auto cfgs = moe_runner->getValidConfigIndices(
          top_k, hidden_size, intermediate_size, num_local_experts, num_tokens, hidden_size_output);

      for (auto cfg : cfgs) {
        valid_configs.push_back({tile_N, cfg});
      }
    }

    return valid_configs;
  }
};

class Fp8PerChannelLauncher : public FusedMoeLauncher {
 public:
  static constexpr std::array<int32_t, 5> mSupportedTileNums = {8, 16, 32, 64, 128};

  Fp8PerChannelLauncher(Optional<TensorView> const& routing_logits,
                        Optional<TensorView> const& routing_bias, TensorView const& hidden_states,
                        TensorView const& hidden_states_scale, TensorView const& gemm1_weights,
                        TensorView const& gemm1_per_channel_weight_scale,
                        TensorView const& output1_scales_scalar,
                        TensorView const& output1_scales_gate_scalar,
                        TensorView const& gemm2_weights,
                        TensorView const& gemm2_per_channel_weight_scale,
                        TensorView const& output2_scales_scalar, TensorView const& expert_indices,
                        TensorView const& expert_weights)
      : FusedMoeLauncher(routing_logits, routing_bias, hidden_states, gemm1_weights,
                         Optional<TensorView>(), Optional<TensorView>(output1_scales_scalar),
                         Optional<TensorView>(output1_scales_gate_scalar), gemm2_weights,
                         Optional<TensorView>(output2_scales_scalar),
                         Optional<TensorView>(hidden_states_scale)),
        hidden_states_scale_(hidden_states_scale),
        gemm1_per_channel_weight_scale_(gemm1_per_channel_weight_scale),
        gemm2_per_channel_weight_scale_(gemm2_per_channel_weight_scale),
        expert_indices_(expert_indices),
        expert_weights_(expert_weights) {
    use_per_channel_scaling_gemm1 = true;
    use_per_channel_scaling_gemm2 = true;
  }

  void init(std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>&& args,
            int64_t tile_tokens_dim, int64_t routing_method_type, bool use_shuffled_weight,
            int64_t weight_layout, bool use_routing_scales_on_input, ActivationType activation_type,
            bool norm_topk_prob = true) {
    args->mUseRoutingScalesOnInput = use_routing_scales_on_input;

    auto dtype = hidden_states.dtype();
    if (dtype == dl_float8_e4m3fn) {
      mDtypeAct = btg::Dtype::E4m3;
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError)
          << "FP8 per-channel MoE requires float8_e4m3fn hidden_states.";
    }
    mDtypeWeights = btg::Dtype::E4m3;

    FusedMoeLauncher::init_common(
        std::move(args), tile_tokens_dim, routing_method_type, use_shuffled_weight, weight_layout,
        activation_type, static_cast<int64_t>(batchedGemm::gemm::BiasType::None), norm_topk_prob);
  }

  void check_routing() const override {
    FusedMoeLauncher::check_routing_common();
    TVM_FFI_ICHECK(routing_logits.has_value() || has_precomputed(expert_indices_))
        << "Either routing_logits or expert_indices must be provided.";
    if (args->mUseRoutingScalesOnInput && routing_logits.has_value()) {
      TVM_FFI_ICHECK_EQ(routing_logits.value().dtype(), dl_bfloat16)
          << "routing_logits must be bfloat16 when routing scales are applied on input.";
    }
    if (has_precomputed(expert_indices_)) {
      TVM_FFI_ICHECK_EQ(expert_indices_.size(0), hidden_states.size(0))
          << "expert_indices and hidden_states must have same number of tokens.";
      TVM_FFI_ICHECK_EQ(expert_indices_.size(1), args->top_k)
          << "expert_indices dim1 must match top_k.";
      TVM_FFI_ICHECK_EQ(expert_indices_.dtype(), dl_int32) << "expert_indices must be int32.";
    }
  }

  void prepare_routing() override {
    FusedMoeLauncher::prepare_routing_common();

    args->mDtypeElt = mDtypeAct;
    args->mDtypeOut = btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = false;

    auto const routing_bias_dtype =
        routing_bias.has_value() ? routing_bias.value().dtype() : dl_bfloat16;
    mRoutingBiasDtype = routing_bias_dtype == dl_bfloat16 ? btg::Dtype::Bfloat16 : btg::Dtype::Fp32;

    auto const routing_logits_dtype =
        routing_logits.has_value() ? routing_logits.value().dtype() : dl_bfloat16;
    mRoutingLogitsDtype =
        routing_logits_dtype == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;

    if (has_precomputed(expert_indices_)) {
      workspace.routing_expert_indexes =
          static_cast<int*>(const_cast<void*>(expert_indices_.data_ptr()));
    }

    if (has_precomputed(expert_weights_)) {
      if (is_unpacked_routing()) {
        args->mDtypeExpW = expert_weights_dtype(expert_weights_);
      }
      workspace.expert_weights = const_cast<void*>(expert_weights_.data_ptr());
    } else {
      FusedMoeLauncher::expert_weights =
          _alloc_tensor({args->num_tokens, args->top_k}, dl_bfloat16, hidden_states.device());
      workspace.expert_weights = FusedMoeLauncher::expert_weights.value().data_ptr();
    }

    if (static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::Llama4) {
      workspace.token_scales = workspace.expert_weights;
    }
  }

  void check_moe() const override {
    FusedMoeLauncher::check_moe_common();

    auto gemm1_scale_dim1 = intermediate_size_factor * args->intermediate_size;

    TVM_FFI_ICHECK_EQ(hidden_states_scale_.dtype(), dl_float32)
        << "hidden_states_scale must be float32.";
    TVM_FFI_ICHECK_EQ(hidden_states_scale_.ndim(), 2)
        << "hidden_states_scale must be 2D [num_tokens, 1].";
    TVM_FFI_ICHECK_EQ(hidden_states_scale_.size(0), args->num_tokens)
        << "hidden_states_scale dim 0 must match num_tokens.";
    TVM_FFI_ICHECK_EQ(hidden_states_scale_.size(1), 1) << "hidden_states_scale dim 1 must be 1.";
    TVM_FFI_ICHECK(hidden_states_scale_.IsContiguous())
        << "hidden_states_scale must be contiguous.";

    TVM_FFI_ICHECK_EQ(gemm1_per_channel_weight_scale_.dtype(), dl_float32)
        << "gemm1_per_channel_weight_scale must be float32.";
    TVM_FFI_ICHECK_EQ(gemm1_per_channel_weight_scale_.ndim(), 2)
        << "gemm1_per_channel_weight_scale must be 2D [local_num_experts, "
           "intermediate_size_factor*intermediate_size].";
    TVM_FFI_ICHECK_EQ(gemm1_per_channel_weight_scale_.size(0), args->local_num_experts)
        << "gemm1_per_channel_weight_scale dim 0 must match local_num_experts.";
    TVM_FFI_ICHECK_EQ(gemm1_per_channel_weight_scale_.size(1), gemm1_scale_dim1)
        << "gemm1_per_channel_weight_scale dim 1 must be " << intermediate_size_factor
        << "*intermediate_size=" << gemm1_scale_dim1 << ".";

    TVM_FFI_ICHECK_EQ(output1_scales_scalar.value().dtype(), dl_float32)
        << "output1_scales_scalar must be float32.";
    TVM_FFI_ICHECK_EQ(output1_scales_scalar.value().ndim(), 1)
        << "output1_scales_scalar must be 1D [local_num_experts].";
    TVM_FFI_ICHECK_EQ(output1_scales_scalar.value().size(0), args->local_num_experts)
        << "output1_scales_scalar dim 0 must match local_num_experts.";

    TVM_FFI_ICHECK_EQ(output1_scales_gate_scalar.value().dtype(), dl_float32)
        << "output1_scales_gate_scalar must be float32.";
    TVM_FFI_ICHECK_EQ(output1_scales_gate_scalar.value().ndim(), 1)
        << "output1_scales_gate_scalar must be 1D [local_num_experts].";
    TVM_FFI_ICHECK_EQ(output1_scales_gate_scalar.value().size(0), args->local_num_experts)
        << "output1_scales_gate_scalar dim 0 must match local_num_experts.";

    TVM_FFI_ICHECK_EQ(output2_scales_scalar.value().dtype(), dl_float32)
        << "output2_scales_scalar must be float32.";
    TVM_FFI_ICHECK_EQ(output2_scales_scalar.value().ndim(), 1)
        << "output2_scales_scalar must be 1D [local_num_experts].";
    TVM_FFI_ICHECK_EQ(output2_scales_scalar.value().size(0), args->local_num_experts)
        << "output2_scales_scalar dim 0 must match local_num_experts.";

    TVM_FFI_ICHECK_EQ(gemm2_per_channel_weight_scale_.dtype(), dl_float32)
        << "gemm2_per_channel_weight_scale must be float32.";
    TVM_FFI_ICHECK_EQ(gemm2_per_channel_weight_scale_.ndim(), 2)
        << "gemm2_per_channel_weight_scale must be 2D [local_num_experts, hidden_size].";
    TVM_FFI_ICHECK_EQ(gemm2_per_channel_weight_scale_.size(0), args->local_num_experts)
        << "gemm2_per_channel_weight_scale dim 0 must match local_num_experts.";
    TVM_FFI_ICHECK_EQ(gemm2_per_channel_weight_scale_.size(1), args->hidden_size)
        << "gemm2_per_channel_weight_scale dim 1 must match hidden_size.";

    TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_float8_e4m3fn)
        << "FP8 per-channel MoE: hidden_states must be float8_e4m3fn.";
    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_float8_e4m3fn)
        << "FP8 per-channel MoE: gemm1_weights must be float8_e4m3fn.";
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_float8_e4m3fn)
        << "FP8 per-channel MoE: gemm2_weights must be float8_e4m3fn.";
  }

  void prepare_moe(int64_t& moe_tactic) override {
    FusedMoeLauncher::prepare_moe_common(moe_tactic);

    // The batched-GEMM TMA loads can touch the first 128 KiB of an operand regardless of how many
    // of its rows are valid, so each buffer spans maybeGetMinTokenCount() rows of its own element
    // width. The FP8 FC2 operand thus needs twice the rows of the BF16 FC1 output it is quantized
    // from.
    int32_t const max_num_padded_tokens_gemm1 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, args->intermediate_size,
            btg::dtypeGetNumBits(btg::Dtype::Bfloat16));
    int32_t const max_num_padded_tokens_activation =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, args->intermediate_size,
            btg::dtypeGetNumBits(btg::Dtype::E4m3));
    int32_t const max_num_padded_tokens_gemm2 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, args->hidden_size,
            btg::dtypeGetNumBits(btg::Dtype::Bfloat16));

    gemm1_output = _alloc_tensor({max_num_padded_tokens_gemm1, args->intermediate_size},
                                 dl_bfloat16, hidden_states.device());
    activation_output = _alloc_tensor({max_num_padded_tokens_activation, args->intermediate_size},
                                      dl_uint8, hidden_states.device());
    activation_output_scale =
        _alloc_tensor({max_num_padded_tokens_activation}, dl_float32, hidden_states.device());

    gemm2_output = _alloc_tensor({max_num_padded_tokens_gemm2, args->hidden_size}, dl_bfloat16,
                                 hidden_states.device());

    workspace.hidden_states_scale_linear = nullptr;
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = nullptr;
    workspace.activation_output = activation_output.data_ptr();
    workspace.activation_output_scale = static_cast<float*>(activation_output_scale.data_ptr());
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;

    if (args->do_finalize && args->output == nullptr) {
      output =
          alloc_tensor({args->num_tokens, args->hidden_size}, dl_bfloat16, hidden_states.device());
      args->output = output.value().data_ptr();
    }
    args->output_scale = nullptr;

    args->output1_scales_scalar = static_cast<float*>(output1_scales_scalar.value().data_ptr());
    args->output1_scales_gate_scalar =
        static_cast<float*>(output1_scales_gate_scalar.value().data_ptr());
    args->output2_scales_scalar = static_cast<float*>(output2_scales_scalar.value().data_ptr());

    args->hidden_states_scale = const_cast<void*>(hidden_states_scale_.data_ptr());
    args->gemm1_per_channel_weight_scale =
        static_cast<float*>(gemm1_per_channel_weight_scale_.data_ptr());
    args->gemm2_per_channel_weight_scale =
        static_cast<float*>(gemm2_per_channel_weight_scale_.data_ptr());
  }

 private:
  TensorView hidden_states_scale_;
  TensorView gemm1_per_channel_weight_scale_;
  TensorView gemm2_per_channel_weight_scale_;
  TensorView expert_indices_;
  TensorView expert_weights_;
  Tensor activation_output_scale;

 public:
  static Array<Array<int64_t>> getValidConfigs(int64_t top_k, int64_t hidden_size,
                                               int64_t hidden_size_output,
                                               int64_t intermediate_size, int64_t num_local_experts,
                                               int64_t num_experts, int64_t num_tokens,
                                               int64_t act_type, bool use_shuffled_weight,
                                               int64_t weight_layout, btg::Dtype dtype_act,
                                               btg::Dtype dtype_weights) {
    Array<Array<int64_t>> valid_configs;
    hidden_size_output = hidden_size_output > 0 ? hidden_size_output : hidden_size;

    std::vector<int32_t> supported_tile_nums(mSupportedTileNums.begin(), mSupportedTileNums.end());
    std::set<int32_t> selected_tile_nums = computeSelectedTileN(
        supported_tile_nums, num_tokens, top_k, num_local_experts, num_experts);

    for (int32_t tile_N : selected_tile_nums) {
      auto moe_runner = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner>(
          dtype_act, dtype_weights,
          false,  // useDeepSeekFp8
          tile_N, static_cast<ActivationType>(act_type), use_shuffled_weight,
          static_cast<batchedGemm::gemm::MatrixLayout>(weight_layout),
          /*gemm1BiasType*/ batchedGemm::gemm::BiasType::None,
          /*usePerTokenScalingGemm1*/ true,
          /*usePerTokenScalingGemm2*/ true,
          /*usePerChannelScalingGemm1*/ true,
          /*usePerChannelScalingGemm2*/ true);

      auto cfgs = moe_runner->getValidConfigIndices(
          top_k, hidden_size, intermediate_size, num_local_experts, num_tokens, hidden_size_output);

      for (auto cfg : cfgs) {
        valid_configs.push_back({tile_N, cfg});
      }
    }

    return valid_configs;
  }
};

class Fp8BlockScaleLauncher : public FusedMoeLauncher {
 public:
  static constexpr std::array<int32_t, 5> mBaseSupportedTileNums = {8, 16, 32, 64, 128};

  static std::vector<int32_t> getSupportedTileNums(Fp8QuantizationType quantization_type) {
    std::vector<int32_t> tiles(mBaseSupportedTileNums.begin(), mBaseSupportedTileNums.end());
    if (quantization_type == Fp8QuantizationType::MxFp8) {
      tiles.push_back(256);
    }
    return tiles;
  }

  Fp8BlockScaleLauncher(Optional<TensorView> const& routing_logits,
                        Optional<TensorView> const& routing_bias, TensorView const& hidden_states,
                        TensorView const& hidden_states_scale, TensorView const& gemm1_weights,
                        TensorView const& gemm1_weights_scale,
                        Optional<TensorView> const& gemm1_bias,
                        Optional<TensorView> const& gemm1_alpha,
                        Optional<TensorView> const& gemm1_beta,
                        Optional<TensorView> const& gemm1_clamp_limit,
                        TensorView const& gemm2_weights, TensorView const& gemm2_weights_scale,
                        Optional<TensorView> const& gemm2_bias, TensorView const& expert_indices,
                        TensorView const& expert_weights, Fp8QuantizationType quantization_type,
                        RoutingInputMode routing_input_mode)
      : FusedMoeLauncher(routing_logits, routing_bias, hidden_states, gemm1_weights, gemm1_bias,
                         Optional<TensorView>(), Optional<TensorView>(), gemm2_weights,
                         Optional<TensorView>(), Optional<TensorView>(), routing_input_mode),
        hidden_states_scale(hidden_states_scale),
        gemm1_weights_scale(gemm1_weights_scale),
        gemm1_alpha(gemm1_alpha),
        gemm1_beta(gemm1_beta),
        gemm1_clamp_limit(gemm1_clamp_limit),
        gemm2_weights_scale(gemm2_weights_scale),
        gemm2_bias(gemm2_bias),
        expert_indices(expert_indices),
        expert_weights(expert_weights),
        quantization_type(quantization_type) {}

  void init(std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>&& args,
            int64_t tile_tokens_dim, int64_t routing_method_type, bool use_shuffled_weight,
            int64_t weight_layout, ActivationType activation_type, int64_t gemm1_bias_type,
            bool norm_topk_prob = true) {
    if (quantization_type == Fp8QuantizationType::MxFp8) {
      mDtypeAct = btg::Dtype::MxE4m3;
      mDtypeWeights = btg::Dtype::MxE4m3;
    } else {
      mDtypeAct = btg::Dtype::E4m3;
      mDtypeWeights = btg::Dtype::E4m3;
    }

    auto dtype = hidden_states.dtype();
    if (dtype == dl_float16) {
      args->mDtypeElt = btg::Dtype::Fp16;
    } else if (dtype == dl_bfloat16) {
      args->mDtypeElt = btg::Dtype::Bfloat16;
    } else if (dtype == dl_float8_e4m3fn) {
      args->mDtypeElt = btg::Dtype::E4m3;
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError) << "Unsupported input dtype for MoE.";
    }

    // Output is always bfloat16 for FP8 block scale
    args->mDtypeOut = btg::Dtype::Bfloat16;

    FusedMoeLauncher::init_common(std::move(args), tile_tokens_dim, routing_method_type,
                                  use_shuffled_weight, weight_layout, activation_type,
                                  gemm1_bias_type, norm_topk_prob);
  }

  void check_routing() const override {
    if (has_precomputed(expert_indices)) {
      TVM_FFI_ICHECK_EQ(expert_indices.ndim(), 2) << "expert_indices must be 2D.";
      TVM_FFI_ICHECK_EQ(expert_indices.size(0), hidden_states.size(0))
          << "expert_indices and hidden_states must have same number of tokens.";
      TVM_FFI_ICHECK_EQ(expert_indices.size(1), args->top_k)
          << "expert_indices dim1 must match top_k.";
      TVM_FFI_ICHECK_EQ(expert_indices.dtype(), dl_int32) << "expert_indices must be int32.";
    }
    if (is_unpacked_routing()) {
      TVM_FFI_ICHECK(has_precomputed(expert_indices))
          << "expert_indices must be a 2D [num_tokens, top_k] tensor for unpacked precomputed "
             "routing.";
      TVM_FFI_ICHECK(expert_weights.dtype() == dl_bfloat16 || expert_weights.dtype() == dl_float32)
          << "expert_weights must be bfloat16 or float32 for unpacked precomputed routing.";
      TVM_FFI_ICHECK_EQ(expert_weights.ndim(), 2) << "expert_weights must be 2D.";
      TVM_FFI_ICHECK_EQ(expert_weights.size(0), hidden_states.size(0))
          << "expert_weights and hidden_states must have same number of tokens.";
      TVM_FFI_ICHECK_EQ(expert_weights.size(1), args->top_k)
          << "expert_weights dim1 must match top_k.";
    }

    FusedMoeLauncher::check_routing_common();

    if (static_cast<RoutingMethodType>(routing_method_type) != RoutingMethodType::DeepSeekV3) {
      TVM_FFI_ICHECK(args->n_group <= 1)
          << "Current routing kernel (no groups) only supports n_group <= 1";
      TVM_FFI_ICHECK(args->topk_group <= 1)
          << "Current routing kernel (no groups) only supports topk_group <= 1";
    }

    if (static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::DeepSeekV3) {
      TVM_FFI_ICHECK(args->n_group != 0) << "n_group should not be zero for DeepSeekV3 routing";
      TVM_FFI_ICHECK(args->topk_group != 0) << "if n_group is given, topk_group must be given";
      TVM_FFI_ICHECK_EQ(args->num_experts % args->n_group, 0)
          << "num_experts must be divisible by n_group";
      // DeepSeekV3 routing supports top_k up to:
      // - 8  when num_experts <= 384 (NumKimiK2Experts)
      // - 22 when num_experts > 384 (NumNemotronExperts path)
      // Keep this in sync with LAUNCH_ROUTING_DEEPSEEK in trtllm_fused_moe_routing_deepseek.cu.
      constexpr int32_t kNumKimiK2Experts = 384;  // same as in trtllm_fused_moe_routing_deepseek.cu
      int32_t max_supported_top_k = args->num_experts <= kNumKimiK2Experts ? 8 : 22;
      TVM_FFI_ICHECK(args->top_k <= max_supported_top_k && args->top_k > 0)
          << "Current routing kernel (with groups) only supports top_k<=" << max_supported_top_k
          << " && top_k>0 for num_experts=" << args->num_experts << ".";
      TVM_FFI_ICHECK(args->topk_group <= 4 && args->topk_group > 0)
          << "Current routing kernel only (with groups) supports topk_group<=4 && topk_group > 0.";
      TVM_FFI_ICHECK_LE(args->topk_group, args->n_group)
          << "n_group must not be smaller than topk_group.";
      TVM_FFI_ICHECK_LT(args->top_k, (args->topk_group * args->num_experts / args->n_group))
          << "top_k must be less than total number of experts in selected groups";
    } else if (static_cast<RoutingMethodType>(routing_method_type) ==
                   RoutingMethodType::Renormalize ||
               static_cast<RoutingMethodType>(routing_method_type) ==
                   RoutingMethodType::RenormalizeNaive ||
               static_cast<RoutingMethodType>(routing_method_type) ==
                   RoutingMethodType::SigmoidRenorm ||
               static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::Sigmoid ||
               static_cast<RoutingMethodType>(routing_method_type) ==
                   RoutingMethodType::TopKSigmoid ||
               static_cast<RoutingMethodType>(routing_method_type) ==
                   RoutingMethodType::LogitBiasSigmoidRenorm ||
               static_cast<RoutingMethodType>(routing_method_type) ==
                   RoutingMethodType::LogitBiasSigmoid) {
      TVM_FFI_ICHECK(args->top_k <= 32 && args->top_k > 0)
          << "Current routing kernel (no groups) only supports top_k<=32 && top_k>0.";
    } else if (static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::Llama4) {
      TVM_FFI_ICHECK_EQ(args->top_k, 1)
          << "Current routing kernel (no groups, Llama4) only supports top_k=1.";
    }

    TVM_FFI_ICHECK_EQ(args->num_experts % 4, 0)
        << "Routing kernel expects that num_experts must be divisible by 4";
    TVM_FFI_ICHECK_GT(args->num_experts, args->top_k) << "num_experts must be greater than top_k";
    TVM_FFI_ICHECK_LE(args->local_num_experts + args->local_expert_offset, args->num_experts)
        << "num_experts must be greater or equal to local_num_experts + local_expert_offset";
  }

  void prepare_routing() override {
    FusedMoeLauncher::prepare_routing_common();

    auto dtype = hidden_states.dtype();
    if (dtype == dl_float16) {
      args->mDtypeElt = btg::Dtype::Fp16;
    } else if (dtype == dl_bfloat16) {
      args->mDtypeElt = btg::Dtype::Bfloat16;
    } else if (dtype == dl_float8_e4m3fn) {
      args->mDtypeElt = btg::Dtype::E4m3;
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError) << "Unsupported input dtype for MoE.";
    }

    args->mUseDeepSeekFp8 = quantization_type == Fp8QuantizationType::DeepSeekFp8;
    bool has_precomputed_indices = has_precomputed(expert_indices);
    if (has_precomputed_indices) {
      // Use expert_indices directly
      workspace.routing_expert_indexes =
          static_cast<int*>(const_cast<void*>(expert_indices.data_ptr()));
    } else {
      // Use routing_logits directly
      args->routing_logits = static_cast<float*>(routing_logits.value().data_ptr());
    }
    // Set expert weights dtype based on routing bias
    auto const routing_bias_dtype =
        routing_bias.has_value() ? routing_bias.value().dtype() : dl_bfloat16;
    mRoutingBiasDtype = routing_bias_dtype == dl_bfloat16 ? btg::Dtype::Bfloat16 : btg::Dtype::Fp32;
    int32_t const totalExpertsPerToken = args->top_k + args->num_fused_shared_experts;

    auto const routing_logits_dtype =
        routing_logits.has_value() ? routing_logits.value().dtype() : dl_bfloat16;
    mRoutingLogitsDtype =
        routing_logits_dtype == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;

    bool has_precomputed_weights = has_precomputed(expert_weights);
    if (!has_precomputed_weights) {
      // Allocate the routing-output buffer as bf16 to match the kernel's output
      // (always Bfloat16, never the logits dtype); a fp32 alloc would mislabel
      // bf16 data when this buffer is surfaced to the caller verbatim on
      // do_finalize=false. See #3595.
      FusedMoeLauncher::expert_weights = _alloc_tensor({args->num_tokens, totalExpertsPerToken},
                                                       dl_bfloat16, hidden_states.device());
      workspace.expert_weights = FusedMoeLauncher::expert_weights.value().data_ptr();
    } else {
      if (is_unpacked_routing()) {
        args->mDtypeExpW = expert_weights_dtype(expert_weights);
      }
      workspace.expert_weights = const_cast<void*>(expert_weights.data_ptr());
    }
  }

  int32_t* precomputed_expert_ids() const override { return unpacked_expert_ids(expert_indices); }

  void check_moe() const override {
    FusedMoeLauncher::check_moe_common(/*allow_bias_with_none_type=*/true);

    TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_float8_e4m3fn) << "hidden_states must be fp8.";
    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      TVM_FFI_ICHECK_EQ(hidden_states_scale.dtype(), dl_float32)
          << "hidden_states_scale must be float.";
      TVM_FFI_ICHECK_EQ(hidden_states_scale.ndim(), 2) << "hidden_states_scale must be 2D.";
      TVM_FFI_ICHECK_EQ(hidden_states_scale.size(0), hidden_states.size(1) / 128)
          << "hidden_states_scale dim0 must match hidden_states dim1 / 128.";
      TVM_FFI_ICHECK_EQ(hidden_states_scale.size(1), args->num_tokens)
          << "hidden_states_scale dim1 must match num_tokens.";
    } else if (quantization_type == Fp8QuantizationType::MxFp8) {
      TVM_FFI_CHECK(weight_layout == batchedGemm::gemm::MatrixLayout::MajorK,
                    "weight_layout must be MajorK for MxFp8.");
      TVM_FFI_ICHECK_EQ(hidden_states_scale.dtype(), dl_uint8);
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError)
          << "trtllm_fp8_block_scale_moe only supports DeepSeekFp8 or MxFp8.";
    }

    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_float8_e4m3fn)
        << "gemm1_weights must be fp8.";
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_float8_e4m3fn)
        << "gemm2_weights must be fp8.";
    check_optional_per_expert_float_tensor(gemm1_alpha, "gemm1_alpha");
    check_optional_per_expert_float_tensor(gemm1_beta, "gemm1_beta");
    check_optional_per_expert_float_tensor(gemm1_clamp_limit, "gemm1_clamp_limit");

    int64_t const totalLocalExperts = args->local_num_experts + args->num_fused_shared_experts;
    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      TVM_FFI_ICHECK_EQ(gemm1_weights_scale.dtype(), dl_float32)
          << "gemm1_weights_scale must be float.";
      TVM_FFI_ICHECK_EQ(gemm1_weights_scale.ndim(), 3) << "gemm1_weights_scale must be 3D.";
      TVM_FFI_ICHECK_EQ(gemm1_weights_scale.size(0), totalLocalExperts)
          << "gemm1_weights_scale has incorrect dim 0.";
      TVM_FFI_ICHECK_EQ(args->intermediate_size % 128, 0)
          << "intermediate_size must be a multiple of 128.";
      TVM_FFI_ICHECK_EQ(gemm1_weights_scale.size(1),
                        intermediate_size_factor * args->intermediate_size / 128)
          << "gemm1_weights_scale has incorrect shape.";
      TVM_FFI_ICHECK_EQ(gemm1_weights_scale.size(2), args->hidden_size / 128)
          << "gemm1_weights_scale has incorrect shape.";
    } else if (quantization_type == Fp8QuantizationType::MxFp8) {
      TVM_FFI_ICHECK_EQ(gemm1_weights_scale.dtype(), dl_uint8)
          << "gemm1_weights_scale must be uint8.";
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError)
          << "trtllm_fp8_block_scale_moe only supports DeepSeekFp8 or MxFp8.";
    }

    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      TVM_FFI_ICHECK_EQ(gemm2_weights_scale.dtype(), dl_float32)
          << "gemm2_weights_scale must be float.";
      TVM_FFI_ICHECK_EQ(gemm2_weights_scale.ndim(), 3) << "gemm2_weights_scale must be 3D.";
      TVM_FFI_ICHECK_EQ(gemm2_weights_scale.size(0), totalLocalExperts)
          << "gemm2_weights_scale has incorrect dim 0.";
      TVM_FFI_ICHECK_EQ(gemm2_weights_scale.size(1), gemm2_output_hidden_size() / 128)
          << "gemm2_weights_scale has incorrect shape.";
      TVM_FFI_ICHECK_EQ(gemm2_weights_scale.size(2), args->intermediate_size / 128)
          << "gemm2_weights_scale has incorrect shape.";
    } else if (quantization_type == Fp8QuantizationType::MxFp8) {
      TVM_FFI_ICHECK_EQ(gemm2_weights_scale.dtype(), dl_uint8)
          << "gemm2_weights_scale must be uint8.";
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError)
          << "trtllm_fp8_block_scale_moe only supports DeepSeekFp8 or MxFp8.";
    }

    check_weights_shape("gemm1");
    check_weights_shape("gemm2");

    if (gemm1_bias.has_value() && args->gemm1_bias_type == batchedGemm::gemm::BiasType::None) {
      auto const& bias = gemm1_bias.value();
      TVM_FFI_ICHECK_EQ(bias.dtype(), dl_float32) << "gemm1_bias must be float32.";
      TVM_FFI_ICHECK_EQ(bias.ndim(), 2)
          << "gemm1_bias must have shape [local_num_experts, GEMM1_M].";
      TVM_FFI_ICHECK_EQ(bias.size(0), totalLocalExperts)
          << "gemm1_bias must have shape [local_num_experts, GEMM1_M].";
      TVM_FFI_ICHECK_EQ(bias.size(1), intermediate_size_factor * args->intermediate_size)
          << "gemm1_bias must have shape [local_num_experts, GEMM1_M].";
    }
    if (gemm2_bias.has_value()) {
      auto const& bias = gemm2_bias.value();
      TVM_FFI_ICHECK_EQ(bias.dtype(), dl_float32) << "gemm2_bias must be float32.";
      TVM_FFI_ICHECK_EQ(bias.ndim(), 2)
          << "gemm2_bias must have shape [local_num_experts, hidden_size].";
      TVM_FFI_ICHECK_EQ(bias.size(0), totalLocalExperts)
          << "gemm2_bias must have shape [local_num_experts, hidden_size].";
      TVM_FFI_ICHECK_EQ(bias.size(1), args->hidden_size)
          << "gemm2_bias must have shape [local_num_experts, hidden_size].";
    }

    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      TVM_FFI_ICHECK_EQ(args->intermediate_size % 128, 0)
          << "intermediate_size must be a multiple of 128.";
    }
  }

  void prepare_moe(int64_t& moe_tactic) override {
    FusedMoeLauncher::prepare_moe_common(moe_tactic);

    // Calculate max_num_padded_tokens for gemm1 and gemm2 using maybeGetMinTokenCount
    int32_t max_num_padded_tokens_gemm1 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, args->intermediate_size,
            btg::dtypeGetNumBits(args->mDtypeElt));
    int32_t max_num_padded_tokens_gemm2 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, gemm2_output_hidden_size(),
            btg::dtypeGetNumBits(args->mDtypeOut));

    // DeepSeek has unfused activation function so it must allocate using intermediate_size_factor
    auto const gemm1_output_hidden = quantization_type == Fp8QuantizationType::DeepSeekFp8
                                         ? intermediate_size_factor * args->intermediate_size
                                         : args->intermediate_size;
    gemm1_output = _alloc_tensor({max_num_padded_tokens_gemm1, gemm1_output_hidden}, dl_uint8,
                                 hidden_states.device());

    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      gemm1_output_scale = _alloc_tensor({intermediate_size_factor * args->intermediate_size / 128,
                                          workspace.total_max_padded_tokens},
                                         dl_float32, hidden_states.device());
    } else if (quantization_type == Fp8QuantizationType::MxFp8) {
      // MxFP8 fuses the activation so no need for intermediate_size_factor
      int64_t sf_size = tensorrt_llm::computeSwizzledLayoutSFSize(max_num_padded_tokens_gemm1,
                                                                  args->intermediate_size / 32);
      gemm1_output_scale = _alloc_tensor({sf_size}, dl_uint8, hidden_states.device());
    }

    // DeepSeek FP8 doesn't fuse the activation
    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      activation_output = _alloc_tensor({max_num_padded_tokens_gemm1, args->intermediate_size},
                                        dl_uint8, hidden_states.device());
      activation_output_scale =
          _alloc_tensor({args->intermediate_size / 128, max_num_padded_tokens_gemm1}, dl_float32,
                        hidden_states.device());
    }

    // gemm2_output is GEMM2's destination and finalize reads it at the GEMM2 stride, so it must
    // be sized by GEMM2's N, not by the (possibly narrower) caller output width.
    auto const hidden_size_output = gemm2_output_hidden_size();
    gemm2_output = _alloc_tensor({max_num_padded_tokens_gemm2, hidden_size_output}, dl_bfloat16,
                                 hidden_states.device());

    workspace.hidden_states_scale_linear = nullptr;
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = static_cast<float*>(gemm1_output_scale.data_ptr());
    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      workspace.activation_output = activation_output.data_ptr();
      workspace.activation_output_scale = static_cast<float*>(activation_output_scale.data_ptr());
    }
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;

    // Only the finalize step writes `output`; when do_finalize is false the
    // result is taken from gemm2_output instead, so skip this allocation.
    if (args->do_finalize && args->output == nullptr) {
      output =
          alloc_tensor({args->num_tokens, args->hidden_size}, dl_bfloat16, hidden_states.device());
      args->output = output.value().data_ptr();
    }
    args->output_scale = nullptr;

    args->hidden_states_scale = static_cast<float*>(hidden_states_scale.data_ptr());
    args->gemm1_weights_scale = static_cast<float*>(gemm1_weights_scale.data_ptr());
    args->gemm1_alpha =
        gemm1_alpha.has_value() ? static_cast<float*>(gemm1_alpha.value().data_ptr()) : nullptr;
    args->gemm1_beta =
        gemm1_beta.has_value() ? static_cast<float*>(gemm1_beta.value().data_ptr()) : nullptr;
    args->gemm1_clamp_limit = gemm1_clamp_limit.has_value()
                                  ? static_cast<float*>(gemm1_clamp_limit.value().data_ptr())
                                  : nullptr;
    args->gemm2_weights_scale = static_cast<float*>(gemm2_weights_scale.data_ptr());
    args->gemm2_bias =
        gemm2_bias.has_value() ? static_cast<float*>(gemm2_bias.value().data_ptr()) : nullptr;
  }

  /** Allocate graph-stable buffers for one exact DeepSeek FP8 body. */
  DeepSeekFP8DABodyBuffers prepare_deepseek_da_body(RoutingMetadataBuffers const& routing_metadata,
                                                    int64_t moe_tactic) {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    TVM_FFI_ICHECK(quantization_type == Fp8QuantizationType::DeepSeekFp8);
    TVM_FFI_ICHECK(args->do_finalize) << "DeepSeek FP8 DA bodies require finalized output.";
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = routing_metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = true;
    check_moe();
    prepare_moe(moe_tactic);
    return {gemm1_output, gemm1_output_scale, activation_output, activation_output_scale,
            gemm2_output, workspace_fc1,      workspace_fc2};
  }

  /** Allocate graph-stable buffers for one exact MXFP8 body. */
  MXFP8DABodyBuffers prepare_mxfp8_da_body(RoutingMetadataBuffers const& routing_metadata,
                                           int64_t moe_tactic) {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    TVM_FFI_ICHECK(quantization_type == Fp8QuantizationType::MxFp8);
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = routing_metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = false;
    check_moe();
    prepare_moe(moe_tactic);
    return {gemm1_output, gemm1_output_scale, gemm2_output, workspace_fc1, workspace_fc2};
  }

  /** Launch one exact DeepSeek FP8 body from its typed prepared buffers. */
  void run_deepseek_da_body(RoutingMetadataBuffers const& routing_metadata,
                            DeepSeekFP8DABodyBuffers const& prepared, int64_t moe_tactic,
                            bool enable_pdl) {
    // Resolve the DeepSeek routing-weight ABI before binding the lane-owned maximum workspace.
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    TVM_FFI_ICHECK(quantization_type == Fp8QuantizationType::DeepSeekFp8);
    TVM_FFI_ICHECK(args->do_finalize) << "DeepSeek FP8 DA bodies require finalized output.";
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = routing_metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = true;
    prepare_moe_runner(moe_tactic);
    workspace.hidden_states_scale_linear = nullptr;
    prepared.bind(workspace);
    workspace.gemm2_output_scale = nullptr;
    args->hidden_states_scale = static_cast<float*>(hidden_states_scale.data_ptr());
    args->gemm1_weights_scale = static_cast<float*>(gemm1_weights_scale.data_ptr());
    args->gemm1_alpha =
        gemm1_alpha.has_value() ? static_cast<float*>(gemm1_alpha.value().data_ptr()) : nullptr;
    args->gemm1_beta =
        gemm1_beta.has_value() ? static_cast<float*>(gemm1_beta.value().data_ptr()) : nullptr;
    args->gemm1_clamp_limit = gemm1_clamp_limit.has_value()
                                  ? static_cast<float*>(gemm1_clamp_limit.value().data_ptr())
                                  : nullptr;
    args->gemm2_weights_scale = static_cast<float*>(gemm2_weights_scale.data_ptr());
    // Launch the complete body after every dtype-specific scale pointer is bound.
    cudaStream_t stream = get_stream(hidden_states.device());
    moe_runner->run(*args, workspace, hidden_states.device().device_id, stream, moe_tactic,
                    enable_pdl);
  }

  /** Launch one exact MXFP8 body from its typed prepared buffers. */
  void run_mxfp8_da_body(RoutingMetadataBuffers const& routing_metadata,
                         MXFP8DABodyBuffers const& prepared, int64_t moe_tactic, bool enable_pdl) {
    // Resolve the MXFP8 routing-weight ABI before binding the lane-owned maximum workspace.
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    TVM_FFI_ICHECK(quantization_type == Fp8QuantizationType::MxFp8);
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = routing_metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
    args->mUseDeepSeekFp8 = false;
    prepare_moe_runner(moe_tactic);
    workspace.hidden_states_scale_linear = nullptr;
    prepared.bind(workspace);
    workspace.gemm2_output_scale = nullptr;
    args->hidden_states_scale = static_cast<float*>(hidden_states_scale.data_ptr());
    args->gemm1_weights_scale = static_cast<float*>(gemm1_weights_scale.data_ptr());
    args->gemm1_alpha =
        gemm1_alpha.has_value() ? static_cast<float*>(gemm1_alpha.value().data_ptr()) : nullptr;
    args->gemm1_beta =
        gemm1_beta.has_value() ? static_cast<float*>(gemm1_beta.value().data_ptr()) : nullptr;
    args->gemm1_clamp_limit = gemm1_clamp_limit.has_value()
                                  ? static_cast<float*>(gemm1_clamp_limit.value().data_ptr())
                                  : nullptr;
    args->gemm2_weights_scale = static_cast<float*>(gemm2_weights_scale.data_ptr());
    args->gemm2_bias =
        gemm2_bias.has_value() ? static_cast<float*>(gemm2_bias.value().data_ptr()) : nullptr;
    // Launch the complete body after every dtype-specific scale pointer is bound.
    cudaStream_t stream = get_stream(hidden_states.device());
    moe_runner->run(*args, workspace, hidden_states.device().device_id, stream, moe_tactic,
                    enable_pdl);
  }

 private:
  TensorView hidden_states_scale;
  TensorView gemm1_weights_scale;
  Optional<TensorView> gemm1_alpha;
  Optional<TensorView> gemm1_beta;
  Optional<TensorView> gemm1_clamp_limit;
  TensorView gemm2_weights_scale;
  Optional<TensorView> gemm2_bias;
  Tensor gemm1_output_scale;
  Tensor activation_output_scale;
  TensorView expert_indices;
  TensorView expert_weights;
  Fp8QuantizationType quantization_type;

 public:
  // Override to handle pre-computed routing.
  MoeRunResultBuffers run(int64_t moe_tactic, bool enable_pdl = true,
                          bool use_routing_scales_on_input = false, bool use_deep_seek_fp8 = false,
                          bool return_activation_output = false) override {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    check_routing();
    bind_workspace_buffer(return_activation_output);
    prepare_routing();

    cudaStream_t routing_stream = get_stream(hidden_states.device());
    RoutingRunner routing_runner(tile_tokens_dim);

    bool use_precomputed = has_precomputed(expert_indices);
    // When using pre-computed routing, pass nullptr as routing_logits to tell the
    // routing runner to use the pre-computed expert indices from workspace.routing_expert_indexes
    int16_t* replay_ptr = nullptr;
    if (routing_replay_out.has_value()) {
      replay_ptr = reinterpret_cast<int16_t*>(routing_replay_out.value().data_ptr());
    }

    routing_runner.run(
        use_precomputed ? nullptr : args->routing_logits, args->routing_bias, args->num_tokens,
        args->num_experts, args->top_k, args->num_fused_shared_experts, args->n_group,
        args->topk_group, args->local_expert_offset, args->local_num_experts,
        args->routed_scaling_factor, workspace.routing_expert_indexes,
        static_cast<int*>(expert_count_histogram.data_ptr()),
        static_cast<int*>(total_num_padded_tokens.data_ptr()),
        static_cast<int*>(expanded_idx_to_permuted_idx.data_ptr()),
        workspace.permuted_idx_to_expanded_idx,
        static_cast<int*>(permuted_idx_to_token_idx.data_ptr()), precomputed_expert_ids(),
        workspace.expert_weights, static_cast<int*>(num_tokens_per_expert.data_ptr()),
        static_cast<int*>(cta_idx_xy_to_batch_idx.data_ptr()),
        static_cast<int*>(cta_idx_xy_to_mn_limit.data_ptr()),
        static_cast<int*>(num_non_exiting_ctas.data_ptr()), args->mDtypeElt, mRoutingBiasDtype,
        use_routing_scales_on_input, use_deep_seek_fp8,
        static_cast<RoutingMethodType>(routing_method_type), routing_stream, mRoutingLogitsDtype,
        norm_topk_prob, replay_ptr, enable_pdl, args->num_active_tokens_ptr);

    check_moe();
    prepare_moe(moe_tactic);

    cudaStream_t moe_stream = get_stream(hidden_states.device());
    moe_runner->run(*args, workspace, hidden_states.device().device_id, moe_stream, moe_tactic,
                    enable_pdl);

    MoeRunResultBuffers result(args->do_finalize,
                               args->do_finalize ? output : Optional<Tensor>(gemm2_output));
    if (!args->do_finalize) {
      result.expert_weights = FusedMoeLauncher::expert_weights;
    }
    if (!args->do_finalize || return_activation_output) {
      result.expanded_to_permuted_indices = expanded_idx_to_permuted_idx;
    }
    if (return_activation_output) {
      // For DSFp8, gemm1_output is the pre-activation FC1 output (shape [M, 2*I])
      // and the post-activation tensor lives in activation_output (shape [M, I]).
      // MxFp8 fuses SwiGLU into FC1 so gemm1_output IS already post-activation.
      result.activation_output =
          quantization_type == Fp8QuantizationType::DeepSeekFp8 ? activation_output : gemm1_output;
    }
    return result;
  }

  static Array<Array<int64_t>> getValidConfigs(
      int64_t top_k, int64_t hidden_size, int64_t hidden_size_output, int64_t intermediate_size,
      int64_t num_local_experts, int64_t num_experts, int64_t num_tokens, bool use_shuffled_weight,
      int64_t weight_layout, btg::Dtype dtype_act, btg::Dtype dtype_weights,
      Fp8QuantizationType quantization_type, int64_t act_type,
      batchedGemm::gemm::BiasType gemm1_bias_type) {
    Array<Array<int64_t>> valid_configs;
    hidden_size_output = hidden_size_output > 0 ? hidden_size_output : hidden_size;
    auto activation_type = validateAndCastActivationType(act_type);

    auto supported_tile_nums = getSupportedTileNums(quantization_type);
    std::set<int32_t> selected_tile_nums = computeSelectedTileN(
        supported_tile_nums, num_tokens, top_k, num_local_experts, num_experts);

    for (int32_t tile_N : selected_tile_nums) {
      std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner> moe_runner;
      // Keep getValidConfigs constructor path aligned with runtime prepare_moe_common().
      // DSFp8 without bias uses the weights-only constructor;
      // DSFp8 + biasMn routes through the unified constructor below.
      if (quantization_type == Fp8QuantizationType::DeepSeekFp8 && dtype_act == btg::Dtype::E4m3 &&
          dtype_weights == btg::Dtype::E4m3 &&
          gemm1_bias_type == batchedGemm::gemm::BiasType::None) {
        TVM_FFI_ICHECK(activation_type == ActivationType::Swiglu ||
                       activation_type == ActivationType::Situ)
            << "DeepSeekFp8 only supports ActivationType::Swiglu and ActivationType::Situ, got "
            << static_cast<int>(activation_type) << ".";
        moe_runner = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner>(
            dtype_weights, true /* useDeepSeekFp8 */, tile_N, use_shuffled_weight,
            static_cast<batchedGemm::gemm::MatrixLayout>(weight_layout));
      } else {
        // Under current trtllm_get_valid_moe_configs() dispatch rules, this else-path is
        // reached by FP8 block-scale MXFP8 (dtype_act=dtype_weights=MxE4m3) and by
        // DeepSeek FP8 with a gemm1 bias (BiasType::Mn).
        moe_runner = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner>(
            dtype_act,                                              // dtypeAct
            dtype_weights,                                          // dtypeWeights
            quantization_type == Fp8QuantizationType::DeepSeekFp8,  // useDeepSeekFp8
            tile_N, activation_type, use_shuffled_weight,
            static_cast<batchedGemm::gemm::MatrixLayout>(weight_layout), gemm1_bias_type);
      }

      auto cfgs = moe_runner->getValidConfigIndices(
          top_k, hidden_size, intermediate_size, num_local_experts, num_tokens, hidden_size_output);

      for (auto cfg : cfgs) {
        valid_configs.push_back({tile_N, cfg});
      }
    }

    return valid_configs;
  }
};

class MxInt4BlockScaleLauncher : public FusedMoeLauncher {
 public:
  static constexpr std::array<int32_t, 5> mSupportedTileNums = {8, 16, 32, 64, 128};

  MxInt4BlockScaleLauncher(Optional<TensorView> const& routing_logits,
                           Optional<TensorView> const& routing_bias,
                           TensorView const& expert_indices, TensorView const& expert_weights,
                           TensorView const& hidden_states, TensorView const& gemm1_weights,
                           TensorView const& gemm1_weights_scale,
                           Optional<TensorView> const& gemm1_alpha,
                           Optional<TensorView> const& gemm1_beta,
                           Optional<TensorView> const& gemm1_clamp_limit,
                           Optional<TensorView> const& gemm1_bias, TensorView const& gemm2_weights,
                           TensorView const& gemm2_weights_scale)
      : FusedMoeLauncher(routing_logits, routing_bias, hidden_states, gemm1_weights, gemm1_bias,
                         Optional<TensorView>(), Optional<TensorView>(), gemm2_weights,
                         Optional<TensorView>(), Optional<TensorView>()),
        gemm1_alpha(gemm1_alpha),
        gemm1_beta(gemm1_beta),
        gemm1_clamp_limit(gemm1_clamp_limit),
        gemm1_weights_scale(gemm1_weights_scale),
        gemm2_weights_scale(gemm2_weights_scale),
        expert_indices(expert_indices),
        expert_weights(expert_weights) {}

  void init(std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>&& args,
            int64_t tile_tokens_dim, int64_t routing_method_type, int64_t gemm1_bias_type,
            bool norm_topk_prob = true) {
    // currently only support mxint4 x bf16
    auto dtype = hidden_states.dtype();
    if (dtype == dl_bfloat16) {
      args->mDtypeElt = btg::Dtype::Bfloat16;
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError) << "Unsupported input dtype for MoE.";
    }
    args->mDtypeOut = btg::Dtype::Bfloat16;

    mDtypeAct = btg::Dtype::Bfloat16;
    mDtypeWeights = btg::Dtype::MxInt4;

    FusedMoeLauncher::init_common(
        std::move(args), tile_tokens_dim, routing_method_type,
        /*use_shuffled_weight=*/true,
        static_cast<int64_t>(batchedGemm::gemm::MatrixLayout::BlockMajorK), ActivationType::Swiglu,
        gemm1_bias_type, norm_topk_prob);
  }

  void check_routing() const override {
    FusedMoeLauncher::check_routing_common();
    if (expert_indices.ndim() == 2 && expert_indices.size(0) > 0) {
      TVM_FFI_ICHECK_EQ(expert_indices.ndim(), 2) << "expert_indices must be 2D.";
      TVM_FFI_ICHECK_EQ(expert_indices.size(0), hidden_states.size(0))
          << "expert_indices and hidden_states must have same number of tokens.";
      TVM_FFI_ICHECK_EQ(expert_indices.size(1), args->top_k)
          << "expert_indices dim1 must match top_k.";
      TVM_FFI_ICHECK_EQ(expert_indices.dtype(), dl_int32) << "expert_indices must be int32.";
    }
  }

  void prepare_routing() override {
    FusedMoeLauncher::prepare_routing_common();

    args->mDtypeElt = mDtypeAct;
    args->mUseDeepSeekFp8 = false;
    // Set expert weights dtype based on routing bias
    auto const routing_bias_dtype =
        routing_bias.has_value() ? routing_bias.value().dtype() : dl_bfloat16;
    mRoutingBiasDtype = routing_bias_dtype == dl_bfloat16 ? btg::Dtype::Bfloat16 : btg::Dtype::Fp32;

    auto const routing_logits_dtype =
        routing_logits.has_value() ? routing_logits.value().dtype() : dl_bfloat16;
    mRoutingLogitsDtype =
        routing_logits_dtype == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;

    bool has_precomputed_indices = expert_indices.ndim() == 2 && expert_indices.size(0) > 0;
    if (has_precomputed_indices) {
      workspace.routing_expert_indexes =
          static_cast<int*>(const_cast<void*>(expert_indices.data_ptr()));
    }
    bool has_precomputed_weights = expert_weights.ndim() == 2 && expert_weights.size(0) > 0;
    if (has_precomputed_weights) {
      workspace.expert_weights = const_cast<void*>(expert_weights.data_ptr());
    } else {
      // Allocate the routing-output buffer as bf16 to match the kernel's output
      // (always Bfloat16, never the logits dtype); a fp32 alloc would mislabel
      // bf16 data when this buffer is surfaced to the caller verbatim on
      // do_finalize=false. See #3595.
      FusedMoeLauncher::expert_weights =
          _alloc_tensor({args->num_tokens, args->top_k}, dl_bfloat16, hidden_states.device());
      workspace.expert_weights = FusedMoeLauncher::expert_weights.value().data_ptr();
    }
  }

  void check_moe() const override {
    FusedMoeLauncher::check_moe_common();

    TVM_FFI_ICHECK(mDtypeAct == btg::Dtype::Bfloat16)
        << "Only Bfloat16 is supported by MxInt4 block scale MoE";

    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_uint8) << "gemm1_weights must be uint8.";
    TVM_FFI_ICHECK_EQ(gemm1_weights_scale.dtype(), dl_bfloat16)
        << "gemm1_weights_scale must be bf16.";
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_uint8) << "gemm2_weights must be uint8.";
    TVM_FFI_ICHECK_EQ(gemm2_weights_scale.dtype(), dl_bfloat16)
        << "gemm2_weights_scale must be bf16.";
    // MXINT4 packs two 4-bit weights per byte along K, so only the M extent is checked.
  }

  void prepare_moe(int64_t& moe_tactic) override {
    args->hidden_states = hidden_states.data_ptr();
    args->hidden_states_scale = nullptr;
    args->gemm1_weights = gemm1_weights.value().data_ptr();
    args->gemm1_weights_scale = gemm1_weights_scale.data_ptr();
    args->gemm1_alpha =
        gemm1_alpha.has_value() ? static_cast<float*>(gemm1_alpha.value().data_ptr()) : nullptr;
    args->gemm1_beta =
        gemm1_beta.has_value() ? static_cast<float*>(gemm1_beta.value().data_ptr()) : nullptr;
    args->gemm1_clamp_limit = gemm1_clamp_limit.has_value()
                                  ? static_cast<float*>(gemm1_clamp_limit.value().data_ptr())
                                  : nullptr;
    args->gemm2_weights = gemm2_weights.value().data_ptr();
    args->gemm2_weights_scale = gemm2_weights_scale.data_ptr();
    args->output1_scales_scalar = nullptr;
    args->output1_scales_gate_scalar = nullptr;
    args->output2_scales_scalar = nullptr;

    FusedMoeLauncher::prepare_moe_common(moe_tactic);

    max_num_padded_tokens_gemm1 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, args->intermediate_size,
            btg::dtypeGetNumBits(mDtypeAct));
    max_num_padded_tokens_gemm2 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, gemm2_output_hidden_size(),
            btg::dtypeGetNumBits(btg::Dtype::Bfloat16));  // Output is always BF16

    auto const gemm1_output_hidden = args->intermediate_size;
    gemm1_output = _alloc_tensor({max_num_padded_tokens_gemm1, gemm1_output_hidden}, dl_bfloat16,
                                 hidden_states.device());

    // Allocate gemm2_output
    // gemm2_output is GEMM2's destination and finalize reads it at the GEMM2 stride, so it must
    // be sized by GEMM2's N, not by the (possibly narrower) caller output width.
    auto const hidden_size_output = gemm2_output_hidden_size();
    gemm2_output = _alloc_tensor({max_num_padded_tokens_gemm2, hidden_size_output}, dl_bfloat16,
                                 hidden_states.device());

    // Setup workspace pointers
    workspace.hidden_states_scale_linear = nullptr;  // MxInt4 doesn't use linear scale
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = nullptr;
    // Note: activation_output and activation_output_scale are set by the base class
    // prepare_moe_common() when gated activation is used
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
  }

  /** Allocate graph-stable MXINT4 buffers for one exact routed body. */
  MXINT4DABodyBuffers prepare_da_body(RoutingMetadataBuffers const& routing_metadata,
                                      int64_t moe_tactic) {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    TVM_FFI_ICHECK(args->do_finalize) << "MXINT4 DA bodies require finalized output.";
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = routing_metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
    check_moe();
    prepare_moe(moe_tactic);
    return {gemm1_output, gemm2_output, workspace_fc1, workspace_fc2};
  }

  /** Launch one exact MXINT4 body from prepared routing metadata. */
  void run_da_body(RoutingMetadataBuffers const& routing_metadata,
                   MXINT4DABodyBuffers const& prepared, int64_t moe_tactic, bool enable_pdl) {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    TVM_FFI_ICHECK(args->do_finalize) << "MXINT4 DA bodies require finalized output.";
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = routing_metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
    prepare_moe_runner(moe_tactic);
    prepared.bind(workspace);
    args->hidden_states_scale = nullptr;
    args->gemm1_weights_scale = gemm1_weights_scale.data_ptr();
    args->gemm1_alpha = nullptr;
    args->gemm1_beta = nullptr;
    args->gemm1_clamp_limit = nullptr;
    args->gemm2_weights_scale = gemm2_weights_scale.data_ptr();
    cudaStream_t stream = get_stream(hidden_states.device());
    moe_runner->run(*args, workspace, hidden_states.device().device_id, stream, moe_tactic,
                    enable_pdl);
  }

 private:
  Optional<TensorView> gemm1_alpha;
  Optional<TensorView> gemm1_beta;
  Optional<TensorView> gemm1_clamp_limit;
  TensorView gemm1_weights_scale;
  TensorView gemm2_weights_scale;
  TensorView expert_indices;
  TensorView expert_weights;
  int32_t max_num_padded_tokens_gemm1{};
  int32_t max_num_padded_tokens_gemm2{};

 public:
  static Array<Array<int64_t>> getValidConfigs(int64_t top_k, int64_t hidden_size,
                                               int64_t hidden_size_output,
                                               int64_t intermediate_size, int64_t num_local_experts,
                                               int64_t num_experts, int64_t num_tokens,
                                               batchedGemm::gemm::BiasType gemm1_bias_type) {
    Array<Array<int64_t>> valid_configs;
    hidden_size_output = hidden_size_output > 0 ? hidden_size_output : hidden_size;

    std::vector<int32_t> tile_sizes(mSupportedTileNums.begin(), mSupportedTileNums.end());
    std::set<int32_t> selected_tile_nums =
        computeSelectedTileN(tile_sizes, num_tokens, top_k, num_local_experts, num_experts);

    for (int32_t tile_N : selected_tile_nums) {
      auto moe_runner = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner>(
          btg::Dtype::Bfloat16, btg::Dtype::MxInt4,
          false,  // useDeepSeekFp8
          tile_N, ActivationType::Swiglu, /*useShuffledMatrix*/ true,
          batchedGemm::gemm::MatrixLayout::BlockMajorK, gemm1_bias_type);

      auto cfgs = moe_runner->getValidConfigIndices(
          top_k, hidden_size, intermediate_size, num_local_experts, num_tokens, hidden_size_output);

      for (auto cfg : cfgs) {
        valid_configs.push_back({tile_N, cfg});
      }
    }

    return valid_configs;
  }
};

class FP4BlockScaleLauncher : public FusedMoeLauncher {
 public:
  static constexpr std::array<int32_t, 4> mBaseSupportedTileNums = {8, 16, 32, 64};

  static std::vector<int32_t> getSupportedTileNums(btg::Dtype dtype_act, btg::Dtype dtype_weights,
                                                   batchedGemm::gemm::BiasType gemm1_bias_type) {
    std::vector<int32_t> tiles(mBaseSupportedTileNums.begin(), mBaseSupportedTileNums.end());
    if (dtype_act != btg::Dtype::Bfloat16) {
      tiles.push_back(128);
      // NVFP4 and MXFP4 x MXFP8 have no tile-192 MN-bias export.
      if ((dtype_weights == btg::Dtype::E2m1 && dtype_act == btg::Dtype::E2m1 &&
           gemm1_bias_type != batchedGemm::gemm::BiasType::Mn) ||
          (dtype_weights == btg::Dtype::MxE2m1 && dtype_act == btg::Dtype::MxE4m3 &&
           gemm1_bias_type != batchedGemm::gemm::BiasType::Mn)) {
        tiles.push_back(192);
      }
      tiles.push_back(256);
    }
    return tiles;
  }

  FP4BlockScaleLauncher(
      RoutingInputMode routing_input_mode, Optional<TensorView> const& routing_logits,
      Optional<TensorView> const& routing_bias, TensorView const& hidden_states,
      Optional<TensorView> const& hidden_states_scale, TensorView const& gemm1_weights,
      TensorView const& gemm1_weights_scale, Optional<TensorView> const& gemm1_bias,
      Optional<TensorView> const& gemm1_alpha, Optional<TensorView> const& gemm1_beta,
      Optional<TensorView> const& gemm1_clamp_limit, TensorView const& gemm2_weights,
      TensorView const& gemm2_weights_scale, Optional<TensorView> const& gemm2_bias,
      Optional<TensorView> const& output1_scales_scalar,
      Optional<TensorView> const& output1_scales_gate_scalar,
      Optional<TensorView> const& output2_scales_scalar,
      Optional<TensorView> const& per_token_scales, TensorView const& topk_ids,
      TensorView const& topk_weights)
      : FusedMoeLauncher(routing_logits, routing_bias, hidden_states, gemm1_weights, gemm1_bias,
                         output1_scales_scalar, output1_scales_gate_scalar, gemm2_weights,
                         output2_scales_scalar, per_token_scales, routing_input_mode),
        hidden_states_scale(hidden_states_scale),
        gemm1_weights_scale(gemm1_weights_scale),
        gemm1_alpha(gemm1_alpha),
        gemm1_beta(gemm1_beta),
        gemm1_clamp_limit(gemm1_clamp_limit),
        gemm2_weights_scale(gemm2_weights_scale),
        gemm2_bias(gemm2_bias),
        topk_ids(topk_ids),
        topk_weights(topk_weights) {}

  void init(std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>&& args,
            int64_t tile_tokens_dim, int64_t routing_method_type, bool use_shuffled_weight,
            int64_t weight_layout, ActivationType activation_type, btg::Dtype dtype_act,
            btg::Dtype dtype_weights, int64_t gemm1_bias_type, bool norm_topk_prob = true) {
    // Set data types
    args->mDtypeElt = dtype_act;
    args->mDtypeOut = btg::Dtype::Bfloat16;  // Output is always BF16 for FP4
    args->mUseDeepSeekFp8 = false;           // FP4 doesn't use DeepSeek FP8

    mDtypeAct = dtype_act;
    mDtypeWeights = dtype_weights;

    FusedMoeLauncher::init_common(std::move(args), tile_tokens_dim, routing_method_type,
                                  use_shuffled_weight, weight_layout, activation_type,
                                  gemm1_bias_type, norm_topk_prob);
  }

  void check_routing() const override {
    // First call base class common routing checks
    FusedMoeLauncher::check_routing_common();

    if (routing_input_mode_ == RoutingInputMode::UnpackedPrecomputed) {
      TVM_FFI_ICHECK_EQ(topk_ids.dtype(), dl_int32)
          << "topk_ids must be int32 for unpacked precomputed routing.";
      TVM_FFI_ICHECK(topk_weights.dtype() == dl_bfloat16 || topk_weights.dtype() == dl_float32)
          << "topk_weights must be bfloat16 or float32 for unpacked precomputed routing.";
    }

    if (args->num_fused_shared_experts > 0) {
      int64_t const totalExpertsPerToken = args->top_k + args->num_fused_shared_experts;
      TVM_FFI_ICHECK_EQ(topk_ids.numel(),
                        static_cast<int64_t>(args->num_tokens) * totalExpertsPerToken)
          << "topk_ids must have num_tokens * (top_k + num_fused_shared_experts) elements";
      TVM_FFI_ICHECK_EQ(topk_weights.numel(),
                        static_cast<int64_t>(args->num_tokens) * totalExpertsPerToken)
          << "topk_weights must have num_tokens * (top_k + num_fused_shared_experts) elements";
    }
  }

  void prepare_routing() override {
    FusedMoeLauncher::prepare_routing_common();

    workspace.routing_expert_indexes = static_cast<int*>(const_cast<void*>(topk_ids.data_ptr()));
    workspace.expert_weights = const_cast<void*>(topk_weights.data_ptr());

    args->mDtypeElt = mDtypeAct;
    auto routing_bias_dtype = routing_bias.has_value() ? routing_bias.value().dtype() : dl_bfloat16;
    mRoutingBiasDtype = routing_bias_dtype == dl_bfloat16 ? btg::Dtype::Bfloat16 : btg::Dtype::Fp32;

    auto const routing_logits_dtype =
        routing_logits.has_value() ? routing_logits.value().dtype() : dl_bfloat16;
    mRoutingLogitsDtype =
        routing_logits_dtype == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;

    if (routing_input_mode_ == RoutingInputMode::UnpackedPrecomputed) {
      args->mDtypeExpW =
          topk_weights.dtype() == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;
    }
  }

  void check_moe() const override {
    validateStepGemm1ActivationParams(gemm1_alpha, gemm1_beta, activation_type);
    TVM_FFI_ICHECK(activation_type != ActivationType::SwigluStep ||
                   (mDtypeAct == btg::Dtype::E2m1 && mDtypeWeights == btg::Dtype::E2m1))
        << "FP4 SwigluStep requires NVFP4 activations and weights.";
    TVM_FFI_ICHECK(mDtypeAct == btg::Dtype::E2m1 || mDtypeAct == btg::Dtype::Bfloat16 ||
                   mDtypeAct == btg::Dtype::E4m3 || mDtypeAct == btg::Dtype::MxE4m3)
        << "Only E2m1, Bfloat16, MxE4m3 and E4m3 are supported by Fp4 block scale MoE";

    if (mDtypeAct == btg::Dtype::E2m1) {
      TVM_FFI_ICHECK(mDtypeWeights == btg::Dtype::E2m1)
          << "Only E2m1 and MxE2m1 are supported by block scale MoE with E2m1 activation";
      TVM_FFI_ICHECK(hidden_states_scale.has_value())
          << "hidden_states_scale is required for E2m1 activation";
      TVM_FFI_ICHECK(output1_scales_scalar.has_value())
          << "output1_scales_scalar is required for E2m1 activation";
      TVM_FFI_ICHECK(output1_scales_gate_scalar.has_value())
          << "output1_scales_gate_scalar is required for E2m1 activation";
      TVM_FFI_ICHECK(output2_scales_scalar.has_value())
          << "output2_scales_scalar is required for E2m1 activation";
    } else if (mDtypeAct == btg::Dtype::Bfloat16 || mDtypeAct == btg::Dtype::E4m3 ||
               mDtypeAct == btg::Dtype::MxE4m3) {
      TVM_FFI_ICHECK(mDtypeWeights == btg::Dtype::MxE2m1)
          << "Only MxE2m1 weights are supported by block scale MoE with Bfloat16, E4m3 or "
             "MxE4m3 activation";
    }

    if (mDtypeAct == btg::Dtype::E4m3) {
      TVM_FFI_ICHECK(output1_scales_scalar.has_value())
          << "output1_scales_scalar is required for E4m3 activation";
      TVM_FFI_ICHECK(output1_scales_gate_scalar.has_value())
          << "output1_scales_gate_scalar is required for E4m3 activation";
      TVM_FFI_ICHECK(output2_scales_scalar.has_value())
          << "output2_scales_scalar is required for E4m3 activation";
    }

    TVM_FFI_ICHECK_EQ(gemm1_weights.value().dtype(), dl_uint8) << "gemm1_weights must be byte.";
    TVM_FFI_ICHECK_EQ(gemm1_weights_scale.dtype(), dl_float8_e4m3fn)
        << "gemm1_weights_scale must be fp8.";
    TVM_FFI_ICHECK_EQ(gemm2_weights.value().dtype(), dl_uint8) << "gemm2_weights must be byte.";
    TVM_FFI_ICHECK_EQ(gemm2_weights_scale.dtype(), dl_float8_e4m3fn)
        << "gemm2_weights_scale must be fp8.";
    // FP4 packs two 4-bit weights per byte along K, so only the M extent is checked.

    if (activation_type == ActivationType::SwigluStep) {
      check_optional_per_expert_float_tensor(gemm1_clamp_limit, "gemm1_clamp_limit");
    }

    if (args->num_fused_shared_experts > 0) {
      int64_t const totalLocalExperts = args->local_num_experts + args->num_fused_shared_experts;
      TVM_FFI_ICHECK_EQ(gemm1_weights.value().size(0), totalLocalExperts)
          << "gemm1 weights dim 0 must be local_num_experts + num_fused_shared_experts.";
      TVM_FFI_ICHECK_EQ(gemm2_weights.value().size(0), totalLocalExperts)
          << "gemm2 weights dim 0 must be local_num_experts + num_fused_shared_experts.";

      auto check_expert_major = [&](Optional<TensorView> const& tensor, char const* name,
                                    int32_t expected_ndim) {
        if (!tensor.has_value()) {
          return;
        }
        TVM_FFI_ICHECK_EQ(tensor.value().ndim(), expected_ndim)
            << name << " must be " << expected_ndim << "D.";
        TVM_FFI_ICHECK_EQ(tensor.value().size(0), totalLocalExperts)
            << name << " dim 0 must be local_num_experts + num_fused_shared_experts.";
      };
      check_expert_major(output1_scales_scalar, "output1_scales_scalar", 1);
      check_expert_major(output1_scales_gate_scalar, "output1_scales_gate_scalar", 1);
      check_expert_major(output2_scales_scalar, "output2_scales_scalar", 1);
      check_expert_major(gemm1_bias, "gemm1_bias", 2);
      check_expert_major(gemm2_bias, "gemm2_bias", 2);

      check_optional_per_expert_float_tensor(gemm1_alpha, "gemm1_alpha");
      check_optional_per_expert_float_tensor(gemm1_beta, "gemm1_beta");
      check_optional_per_expert_float_tensor(gemm1_clamp_limit, "gemm1_clamp_limit");
    }
  }

  /** Bind the exact FP4 launcher inputs to the common typed runner arguments. */
  void configure_moe_args() {
    args->hidden_states = hidden_states.data_ptr();
    args->hidden_states_scale =
        hidden_states_scale.has_value() ? hidden_states_scale.value().data_ptr() : nullptr;
    args->gemm1_weights = gemm1_weights.value().data_ptr();
    args->gemm1_weights_scale = gemm1_weights_scale.data_ptr();
    args->gemm1_alpha =
        gemm1_alpha.has_value() ? static_cast<float*>(gemm1_alpha.value().data_ptr()) : nullptr;
    args->gemm1_beta =
        gemm1_beta.has_value() ? static_cast<float*>(gemm1_beta.value().data_ptr()) : nullptr;
    args->gemm1_clamp_limit = gemm1_clamp_limit.has_value()
                                  ? static_cast<float*>(gemm1_clamp_limit.value().data_ptr())
                                  : nullptr;
    args->gemm2_weights = gemm2_weights.value().data_ptr();
    args->gemm2_weights_scale = gemm2_weights_scale.data_ptr();
    args->gemm1_bias =
        gemm1_bias.has_value() ? static_cast<float*>(gemm1_bias.value().data_ptr()) : nullptr;
    args->gemm2_bias =
        gemm2_bias.has_value() ? static_cast<float*>(gemm2_bias.value().data_ptr()) : nullptr;
    args->output1_scales_scalar =
        output1_scales_scalar.has_value()
            ? static_cast<float*>(output1_scales_scalar.value().data_ptr())
            : nullptr;
    args->output1_scales_gate_scalar =
        output1_scales_gate_scalar.has_value()
            ? static_cast<float*>(output1_scales_gate_scalar.value().data_ptr())
            : nullptr;
    args->output2_scales_scalar =
        output2_scales_scalar.has_value()
            ? static_cast<float*>(output2_scales_scalar.value().data_ptr())
            : nullptr;
  }

  /** Allocate and bind one ordinary FP4 MoE body workspace. */
  void prepare_moe(int64_t& moe_tactic) override {
    configure_moe_args();

    FusedMoeLauncher::prepare_moe_common(moe_tactic);

    auto const sf_vec_size = mDtypeWeights == btg::Dtype::MxE2m1 ? 32 : 16;

    max_num_padded_tokens_gemm1 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, args->intermediate_size,
            btg::dtypeGetNumBits(mDtypeAct));
    max_num_padded_tokens_gemm2 =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::maybeGetMinTokenCount(
            workspace.total_max_padded_tokens, gemm2_output_hidden_size(),
            btg::dtypeGetNumBits(btg::Dtype::Bfloat16));  // Output is always BF16

    auto const gemm1_output_hidden =
        mDtypeAct == btg::Dtype::E2m1 ? args->intermediate_size / 2 : args->intermediate_size;
    if (mDtypeAct == btg::Dtype::E2m1 || mDtypeAct == btg::Dtype::MxE4m3) {
      int64_t sf_size = tensorrt_llm::computeSwizzledLayoutSFSize(
          max_num_padded_tokens_gemm1, args->intermediate_size / sf_vec_size);
      gemm1_output_scale = _alloc_tensor({sf_size}, dl_uint8, hidden_states.device());
    }
    if (!per_token_scales.has_value()) {
      gemm1_output = _alloc_tensor({max_num_padded_tokens_gemm1, gemm1_output_hidden},
                                   mDtypeAct == btg::Dtype::Bfloat16 ? dl_bfloat16 : dl_uint8,
                                   hidden_states.device());
    } else {  // FC1 output is Bfloat16
      TVM_FFI_ICHECK(mDtypeAct == btg::Dtype::E2m1)
          << "NvFP4 MoE: currently only support NvFP4 x NvFP4 when using per-token scaling.";
      // When per-token scales are used, the FC1 output is always BF16 and will be quantized
      gemm1_output = _alloc_tensor({max_num_padded_tokens_gemm1, args->intermediate_size},
                                   dl_bfloat16, hidden_states.device());
      // The per-token NvFP4 quant needs to stage the output for running the explicit quant kernel
      activation_output = _alloc_tensor({max_num_padded_tokens_gemm1, gemm1_output_hidden},
                                        dl_uint8, hidden_states.device());
      per_token_scales_fc2 =
          _alloc_tensor({max_num_padded_tokens_gemm1}, dl_float32, hidden_states.device());
    }

    // Allocate gemm2_output
    // gemm2_output is GEMM2's destination and finalize reads it at the GEMM2 stride, so it must
    // be sized by GEMM2's N, not by the (possibly narrower) caller output width.
    auto const hidden_size_output = gemm2_output_hidden_size();
    gemm2_output = _alloc_tensor({max_num_padded_tokens_gemm2, hidden_size_output}, dl_bfloat16,
                                 hidden_states.device());

    // Setup workspace pointers
    workspace.hidden_states_scale_linear = nullptr;  // FP4 doesn't use linear scale
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = gemm1_output_scale.has_value()
                                       ? static_cast<float*>(gemm1_output_scale.value().data_ptr())
                                       : nullptr;
    if (per_token_scales.has_value()) {
      workspace.token_scales = per_token_scales.value().data_ptr();
      workspace.activation_output = activation_output.data_ptr();
      workspace.activation_output_scale = workspace.gemm1_output_scale;
      workspace.token_scales_fc2 = per_token_scales_fc2.data_ptr();
    }
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
  }

  /** Allocate the graph-stable buffers for one FP4 body without launching it. */
  FP4DABodyBuffers prepare_da_body(RoutingMetadataBuffers const& routing_metadata,
                                   int64_t moe_tactic) {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = routing_metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
    check_moe();
    prepare_moe(moe_tactic);

    Tensor empty = alloc_tensor({0}, dl_uint8, hidden_states.device());
    return {gemm1_output,
            gemm1_output_scale.has_value() ? gemm1_output_scale.value() : empty,
            activation_output.defined() ? activation_output : empty,
            per_token_scales_fc2.defined() ? per_token_scales_fc2 : empty,
            gemm2_output,
            workspace_fc1,
            workspace_fc2};
  }

  /** Launch one FP4 body from precomputed routing metadata and prepared buffers. */
  void run_da_body(RoutingMetadataBuffers const& routing_metadata, FP4DABodyBuffers const& prepared,
                   int64_t moe_tactic, bool enable_pdl) {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    configure_moe_args();
    bind_routing_metadata(routing_metadata);
    args->mDtypeExpW = routing_metadata.expert_weights.dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
    prepare_moe_runner(moe_tactic);
    prepared.bind(workspace, per_token_scales);

    cudaStream_t stream = get_stream(hidden_states.device());
    if (localized_sm_count_ > 0) {
      // Both domains read the same routing metadata; the other domains' scratch matches these.
      workspace_fc1 = prepared.workspace_fc1;
      workspace_fc2 = prepared.workspace_fc2;
      run_localized(stream, enable_pdl);
    } else {
      moe_runner->run(*args, workspace, hidden_states.device().device_id, stream, moe_tactic,
                      enable_pdl);
    }
  }

  /** Return the launcher-owned finalized output handle used by the existing DA result ABI. */
  Optional<Tensor> finalized_da_output() const { return output; }

  /**
   * Split both GEMMs across the GPU's two locality domains (uGPU localization). weights holds,
   * per domain in order, the shuffled FC1 weights [E, I, H/2] and scales, then the FC2 weights
   * [E, H/2, I/2] and scales; streams holds one stream handle per domain, each limited to that
   * domain's sm_count SMs. The full-width weights stay bound for validation only.
   */
  void set_localized(Array<Tensor> const& weights, Array<int64_t> const& streams,
                     int64_t sm_count) {
    constexpr int kDomains = tensorrt_llm::kernels::trtllmgen_moe::MoE::LocalizedMoE::kNumDomains;
    TVM_FFI_ICHECK_EQ(weights.size(), 4 * kDomains)
        << "localized_weights must hold FC1 weights, FC1 scales, FC2 weights and FC2 scales for "
           "each of the "
        << kDomains << " locality domains.";
    TVM_FFI_ICHECK_EQ(streams.size(), kDomains)
        << "localized_streams must hold one stream per locality domain.";
    TVM_FFI_ICHECK(sm_count > 0) << "localized_sm_count must be positive.";
    localized_weights_ = weights;
    localized_streams_ = streams;
    localized_sm_count_ = static_cast<int32_t>(sm_count);
  }

 private:
  /** Check one domain's weight shard against the full-width layout it was cut from. */
  void check_localized_shard(Tensor const& shard, DLDataType dtype, int64_t rows, int64_t numel,
                             char const* name, int domain) const {
    TVM_FFI_ICHECK(shard.dtype() == dtype)
        << name << " shard " << domain << " has the wrong dtype.";
    TVM_FFI_ICHECK(shard.IsContiguous()) << name << " shard " << domain << " must be contiguous.";
    TVM_FFI_ICHECK(shard.device().device_type == kDLCUDA &&
                   shard.device().device_id == hidden_states.device().device_id)
        << name << " shard " << domain << " must be on the device of hidden_states.";
    TVM_FFI_ICHECK_EQ(shard.ndim(), 3) << name << " shard " << domain << " must be 3D.";
    TVM_FFI_ICHECK_EQ(shard.size(0), args->local_num_experts)
        << name << " shard " << domain << " dim 0 must be local_num_experts.";
    TVM_FFI_ICHECK_EQ(shard.size(1), rows) << name << " shard " << domain << " dim 1 must be "
                                           << rows << " (half of the full-width rows).";
    TVM_FFI_ICHECK_EQ(shard.numel(), numel)
        << name << " shard " << domain << " must have " << numel << " elements.";
  }

  void run_localized(cudaStream_t stream, bool enable_pdl) {
    using tensorrt_llm::kernels::trtllmgen_moe::MoE::LocalizedMoE;
    constexpr int kDomains = LocalizedMoE::kNumDomains;
    int64_t const experts = args->local_num_experts;
    int64_t const hidden = args->hidden_size;
    int64_t const inter = args->intermediate_size;

    LocalizedMoE localized;
    localized.smCount = localized_sm_count_;
    // Domain 0 reuses the launch's BMM scratch; the other domains get their own of the same size.
    std::array<Tensor, kDomains> scratch1;
    std::array<Tensor, kDomains> scratch2;
    for (int d = 0; d < kDomains; ++d) {
      Tensor const& w1 = localized_weights_[4 * d + 0];
      Tensor const& sf1 = localized_weights_[4 * d + 1];
      Tensor const& w2 = localized_weights_[4 * d + 2];
      Tensor const& sf2 = localized_weights_[4 * d + 3];
      // NVFP4 packs two values per byte and carries one scale per 16 values along K.
      check_localized_shard(w1, dl_uint8, inter, experts * inter * hidden / 2, "gemm1_weights", d);
      check_localized_shard(sf1, dl_float8_e4m3fn, inter, experts * inter * hidden / 16,
                            "gemm1_weights_scale", d);
      check_localized_shard(w2, dl_uint8, hidden / kDomains,
                            experts * (hidden / kDomains) * inter / 2, "gemm2_weights", d);
      check_localized_shard(sf2, dl_float8_e4m3fn, hidden / kDomains,
                            experts * (hidden / kDomains) * inter / 16, "gemm2_weights_scale", d);
      localized.gemm1Weights[d] = w1.data_ptr();
      localized.gemm1WeightsScale[d] = sf1.data_ptr();
      localized.gemm2Weights[d] = w2.data_ptr();
      localized.gemm2WeightsScale[d] = sf2.data_ptr();
      localized.streams[d] = reinterpret_cast<cudaStream_t>(localized_streams_[d]);
      if (d == 0) {
        localized.bmm1Workspaces[d] = workspace.bmm1_workspace;
        localized.bmm2Workspaces[d] = workspace.bmm2_workspace;
      } else {
        // A config without split-K needs no scratch, and its workspace stays empty.
        if (workspace_fc1.size(0) > 0) {
          scratch1[d] = _alloc_tensor({workspace_fc1.size(0)}, dl_int8, hidden_states.device());
          localized.bmm1Workspaces[d] = scratch1[d].data_ptr();
        }
        if (workspace_fc2.size(0) > 0) {
          scratch2[d] = _alloc_tensor({workspace_fc2.size(0)}, dl_int8, hidden_states.device());
          localized.bmm2Workspaces[d] = scratch2[d].data_ptr();
        }
      }
    }
    // The caller's stream waits for both domains before this returns, so the scratch freed
    // here is only reused by work ordered after them.
    moe_runner->runLocalized(*args, workspace, localized, hidden_states.device().device_id, stream,
                             moe_tactic, enable_pdl);
  }

  Array<Tensor> localized_weights_;
  Array<int64_t> localized_streams_;
  Optional<TensorView> hidden_states_scale;
  TensorView gemm1_weights_scale;
  Optional<TensorView> gemm1_alpha;
  Optional<TensorView> gemm1_beta;
  Optional<TensorView> gemm1_clamp_limit;
  TensorView gemm2_weights_scale;
  Optional<TensorView> gemm2_bias;
  int32_t max_num_padded_tokens_gemm1{};
  int32_t max_num_padded_tokens_gemm2{};
  Optional<Tensor> gemm1_output_scale;
  TensorView topk_ids;      // [num_tokens, top_k] - pre-computed or output top-k expert indices
  TensorView topk_weights;  // [num_tokens, top_k] - pre-computed or output top-k routing weights

 public:
  MoeRunResultBuffers run(int64_t moe_tactic, bool enable_pdl = true,
                          bool use_routing_scales_on_input = false, bool use_deep_seek_fp8 = false,
                          bool return_activation_output = false) override {
    ffi::CUDADeviceGuard device_guard(hidden_states.device().device_id);
    check_routing();
    bind_workspace_buffer(return_activation_output);
    prepare_routing();

    // Execute routing
    RoutingRunner routing_runner(tile_tokens_dim);
    cudaStream_t routing_stream = get_stream(hidden_states.device());

    // Set routing kernel parameters based on mode (see RoutingInputMode enum for documentation)
    int32_t* expert_ids_param = nullptr;   // INPUT: pre-computed expert IDs (Mode 3 only)
    void* expert_weights_param = nullptr;  // INPUT or OUTPUT depending on mode

    switch (routing_input_mode_) {
      case RoutingInputMode::FromLogits:
        // Mode 1: Kernel computes routing, writes weights to expert_weights_param (OUTPUT)
        expert_ids_param = nullptr;
        expert_weights_param = topk_weights.data_ptr();
        break;

      case RoutingInputMode::PackedPrecomputed:
        // Mode 2: Kernel unpacks from topk_ids, writes weights to expert_weights_param (OUTPUT)
        expert_ids_param = nullptr;
        expert_weights_param = topk_weights.data_ptr();
        break;

      case RoutingInputMode::UnpackedPrecomputed:
        // Mode 3: Both are INPUTS, kernel uses them directly
        expert_ids_param = static_cast<int32_t*>(topk_ids.data_ptr());
        expert_weights_param = topk_weights.data_ptr();
        break;
    }

    int16_t* replay_ptr = nullptr;
    if (routing_replay_out.has_value()) {
      replay_ptr = reinterpret_cast<int16_t*>(routing_replay_out.value().data_ptr());
    }

    routing_runner.run(
        args->routing_logits, args->routing_bias, args->num_tokens, args->num_experts, args->top_k,
        args->num_fused_shared_experts, args->n_group, args->topk_group, args->local_expert_offset,
        args->local_num_experts, args->routed_scaling_factor,
        static_cast<int*>(topk_ids.data_ptr()),
        static_cast<int*>(expert_count_histogram.data_ptr()),
        static_cast<int*>(total_num_padded_tokens.data_ptr()),
        static_cast<int*>(expanded_idx_to_permuted_idx.data_ptr()),
        static_cast<int*>(permuted_idx_to_expanded_idx_ptr()),
        static_cast<int*>(permuted_idx_to_token_idx.data_ptr()), expert_ids_param,
        expert_weights_param, static_cast<int*>(num_tokens_per_expert.data_ptr()),
        static_cast<int*>(cta_idx_xy_to_batch_idx.data_ptr()),
        static_cast<int*>(cta_idx_xy_to_mn_limit.data_ptr()),
        static_cast<int*>(num_non_exiting_ctas.data_ptr()), args->mDtypeElt, mRoutingBiasDtype,
        use_routing_scales_on_input, use_deep_seek_fp8,
        static_cast<RoutingMethodType>(routing_method_type), routing_stream, mRoutingLogitsDtype,
        norm_topk_prob, replay_ptr, enable_pdl, args->num_active_tokens_ptr);

    check_moe();
    prepare_moe(moe_tactic);

    cudaStream_t moe_stream = get_stream(hidden_states.device());
    if (localized_sm_count_ > 0) {
      run_localized(moe_stream, enable_pdl);
    } else {
      moe_runner->run(*args, workspace, hidden_states.device().device_id, moe_stream, moe_tactic,
                      enable_pdl);
    }

    MoeRunResultBuffers result(args->do_finalize,
                               args->do_finalize ? output : Optional<Tensor>(gemm2_output));
    if (!args->do_finalize) {
      result.expert_weights = FusedMoeLauncher::expert_weights;
    }
    if (!args->do_finalize || return_activation_output) {
      result.expanded_to_permuted_indices = expanded_idx_to_permuted_idx;
    }
    if (return_activation_output) {
      result.activation_output = gemm1_output;
    }
    return result;
  }

  static Array<Array<int64_t>> getValidConfigs(int64_t top_k, int64_t hidden_size,
                                               int64_t hidden_size_output,
                                               int64_t intermediate_size, int64_t num_local_experts,
                                               int64_t num_experts, int64_t num_tokens,
                                               int64_t act_type, btg::Dtype dtype_act,
                                               btg::Dtype dtype_weights, bool use_per_token_scaling,
                                               batchedGemm::gemm::BiasType gemm1_bias_type) {
    Array<Array<int64_t>> valid_configs;
    hidden_size_output = hidden_size_output > 0 ? hidden_size_output : hidden_size;

    std::vector<int32_t> tile_sizes =
        getSupportedTileNums(dtype_act, dtype_weights, gemm1_bias_type);
    std::set<int32_t> selected_tile_nums =
        computeSelectedTileN(tile_sizes, num_tokens, top_k, num_local_experts, num_experts);

    for (int32_t tile_N : selected_tile_nums) {
      auto moe_runner = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner>(
          dtype_act, dtype_weights,
          false,  // useDeepSeekFp8
          tile_N, static_cast<ActivationType>(act_type),
          /*useShuffledMatrix*/ true,
          /*weight_layout*/ batchedGemm::gemm::MatrixLayout::MajorK,
          /*gemm1BiasType*/ gemm1_bias_type,
          /*usePerTokenScalingGemm1*/ use_per_token_scaling,
          // Match prepare_moe_common(): only NVFP4 uses the explicit
          // per-token scale operand for FC2.
          /*usePerTokenScalingGemm2*/
          use_per_token_scaling && dtype_act == btg::Dtype::E2m1, false, false);

      auto cfgs = moe_runner->getValidConfigIndices(
          top_k, hidden_size, intermediate_size, num_local_experts, num_tokens, hidden_size_output);

      for (auto cfg : cfgs) {
        valid_configs.push_back({tile_N, cfg});
      }
    }

    return valid_configs;
  }

  /** Complete [tile_N, config] tactics that can run localized (see set_localized). */
  static Array<Array<int64_t>> getValidLocalizedConfigs(int64_t top_k, int64_t hidden_size,
                                                        int64_t intermediate_size,
                                                        int64_t num_local_experts,
                                                        int64_t num_experts, int64_t num_tokens,
                                                        int64_t act_type, int64_t sm_count) {
    Array<Array<int64_t>> valid_configs;
    auto const gemm1_bias_type = batchedGemm::gemm::BiasType::None;
    std::vector<int32_t> tile_sizes =
        getSupportedTileNums(btg::Dtype::E2m1, btg::Dtype::E2m1, gemm1_bias_type);
    std::set<int32_t> selected_tile_nums =
        computeSelectedTileN(tile_sizes, num_tokens, top_k, num_local_experts, num_experts);
    for (int32_t tile_N : selected_tile_nums) {
      tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner moe_runner(
          btg::Dtype::E2m1, btg::Dtype::E2m1, /*useDeepSeekFp8=*/false, tile_N,
          static_cast<ActivationType>(act_type), /*useShuffledMatrix=*/true,
          batchedGemm::gemm::MatrixLayout::MajorK, gemm1_bias_type);
      for (auto cfg : moe_runner.getValidLocalizedConfigIndices(
               top_k, hidden_size, intermediate_size, num_local_experts, num_tokens,
               static_cast<int32_t>(sm_count))) {
        valid_configs.push_back({tile_N, cfg});
      }
    }
    return valid_configs;
  }
};

/** Return a workspace-size query result as a one-element CPU int64 tensor. */
Array<Optional<Tensor>> moe_workspace_size_result(int64_t bytes) {
  Tensor result = alloc_tensor({1}, dl_int64, DLDevice{kDLCPU, 0});
  static_cast<int64_t*>(result.data_ptr())[0] = bytes;
  return {result};
}

/**
 * Apply the workspace arguments shared by the ordinary MoE entry points. A size query returns
 * the selected configuration's footprint when explicit, otherwise the maximum over tiles.
 * Otherwise the caller-owned buffer, if any, is attached to the selected launcher.
 */
template <typename Launcher>
Optional<Array<Optional<Tensor>>> apply_moe_workspace_args(
    std::unordered_map<int32_t, std::unique_ptr<Launcher>> const& launchers, Launcher& selected,
    Optional<TensorView> const& workspace_buffer, int64_t config, bool explicit_tile,
    bool query_workspace_size, bool is_da_launch) {
  if (query_workspace_size) {
    if (explicit_tile) {
      return moe_workspace_size_result(selected.measure_workspace_size(config));
    }
    int64_t bytes = 0;
    for (auto const& entry : launchers) {
      bytes = std::max(bytes, entry.second->measure_workspace_size());
    }
    return moe_workspace_size_result(bytes);
  }
  // DA bodies own graph-stable typed workspaces of their own.
  TVM_FFI_ICHECK(!workspace_buffer.has_value() || !is_da_launch)
      << "workspace_buffer is not supported by distribution-aware MoE launches.";
  selected.set_workspace_buffer(workspace_buffer);
  return std::nullopt;
}

Array<Optional<Tensor>> trtllm_bf16_moe(
    int64_t routing_input_mode, Optional<TensorView> const& routing_logits,
    Optional<TensorView> const& routing_bias, TensorView const& expert_indices,
    TensorView const& expert_weights, TensorView const& hidden_states,
    TensorView const& gemm1_weights, TensorView const& gemm2_weights,
    Optional<TensorView> const& gemm1_lora_delta, Optional<TensorView> const& gemm1_alpha,
    Optional<TensorView> const& gemm1_beta, Optional<TensorView> const& gemm1_clamp_limit,
    TensorView output, int64_t num_experts, int64_t top_k, Optional<int64_t> n_group,
    Optional<int64_t> topk_group, int64_t intermediate_size, int64_t local_expert_offset,
    int64_t local_num_experts, Optional<double> routed_scaling_factor, int64_t routing_method_type,
    bool use_shuffled_weight, int64_t weight_layout, bool do_finalize, bool enable_pdl,
    Array<int64_t> moe_tactic, int64_t activation_type, bool norm_topk_prob,
    Optional<TensorView> routing_replay_out, Array<Tensor> da_routing_metadata,
    Array<Tensor> da_body_workspace, bool is_da_body_preparation,
    Optional<TensorView> workspace_buffer, bool query_workspace_size,
    Optional<TensorView> num_active_tokens) {
  // Just some basic type validation first and leave more checks to the launcher
  if (routing_logits.has_value()) {
    TVM_FFI_ICHECK(routing_logits.value().dtype() == dl_float32 ||
                   routing_logits.value().dtype() == dl_bfloat16)
        << "BF16 MoE: routing_logits must be bfloat16 or float.";
  }
  TVM_FFI_ICHECK_EQ(hidden_states.dtype(), dl_bfloat16)
      << "BF16 MoE: hidden_states must be bfloat16.";
  TVM_FFI_ICHECK_EQ(gemm1_weights.dtype(), dl_bfloat16)
      << "BF16 MoE: gemm1_weights must be bfloat16.";
  TVM_FFI_ICHECK_EQ(gemm2_weights.dtype(), dl_bfloat16)
      << "BF16 MoE: gemm2_weights must be bfloat16.";

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  auto const num_tokens = hidden_states.size(0);
  auto const hidden_size = hidden_states.size(1);
  auto const activation = validateAndCastActivationType(activation_type);
  int32_t const* const num_active_tokens_ptr =
      validate_num_active_tokens(num_active_tokens, hidden_states);
  btg::Dtype const finalize_out_dtype = finalize_out_dtype_for(output);

  auto const gemm1_bias_type_enum = gemm1_lora_delta.has_value()
                                        ? batchedGemm::gemm::BiasType::Mn
                                        : batchedGemm::gemm::BiasType::None;

  // Calculate supported tile sizes
  std::vector<int32_t> mSupportedTileN(Bf16MoeLauncher::mSupportedTileNums.begin(),
                                       Bf16MoeLauncher::mSupportedTileNums.end());
  // Build launchers for ALL supported tiles (not just the computeSelectedTileN subset)
  // so that autotuner-cached tactics always find their tile_N in the map.
  // Launcher creation is cheap (no GPU allocation until run()), so this is safe.

  // Create a map of launchers for each tile size
  std::unordered_map<int32_t, std::unique_ptr<Bf16MoeLauncher>> launchers_map;

  for (int32_t curr_tile_N : mSupportedTileN) {
    // Create MoE arguments for this launcher
    auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
    args->num_tokens = num_tokens;
    args->num_experts = num_experts;
    args->hidden_size = hidden_size;
    // With do_finalize=false the caller hands down a zero-width placeholder output, so fall
    // back to the padded hidden size (same guard as trtllm_fp4_block_scale_moe).
    args->hidden_size_output = output.size(1) > 0 ? output.size(1) : args->hidden_size;
    args->top_k = top_k;
    args->n_group = n_group.value_or(0);
    args->topk_group = topk_group.value_or(0);
    args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
    args->local_expert_offset = local_expert_offset;
    args->local_num_experts = local_num_experts;
    args->intermediate_size = intermediate_size;
    args->do_finalize = do_finalize;
    args->output = output.data_ptr();
    args->output_scale = nullptr;
    args->num_active_tokens_ptr = num_active_tokens_ptr;
    args->mDtypeFinalizeOut = finalize_out_dtype;

    // Create and initialize launcher for this tile size
    auto launcher = std::make_unique<Bf16MoeLauncher>(
        routing_logits, routing_bias, expert_indices, expert_weights, hidden_states, gemm1_weights,
        gemm2_weights, gemm1_lora_delta, gemm1_alpha, gemm1_beta, gemm1_clamp_limit,
        static_cast<RoutingInputMode>(routing_input_mode));
    launcher->init(std::move(args), curr_tile_N, routing_method_type, use_shuffled_weight,
                   weight_layout, activation, static_cast<int64_t>(gemm1_bias_type_enum),
                   norm_topk_prob);
    launcher->set_routing_replay_out(routing_replay_out);

    launchers_map[curr_tile_N] = std::move(launcher);
  }

  auto const [tile_N, config] =
      resolveMoeTileAndConfig(moe_tactic, mSupportedTileN, num_tokens, top_k, local_num_experts);

  // Get the launcher for the selected tile_N
  auto launcher_it = launchers_map.find(static_cast<int32_t>(tile_N));
  FLASHINFER_CHECK(launcher_it != launchers_map.end(),
                   "Internal error: missing BF16 MoE launcher for tile_N=", tile_N);
  auto& selected_launcher = launcher_it->second;
  if (auto size = apply_moe_workspace_args(launchers_map, *selected_launcher, workspace_buffer,
                                           config, moe_tactic[0] != -1, query_workspace_size,
                                           is_da_body_preparation || !da_routing_metadata.empty());
      size.has_value()) {
    return size.value();
  }

  if (is_da_body_preparation) {
    TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
        << "DA preparation cannot consume an existing body workspace.";
    auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
    auto tensors = selected_launcher->prepare_da_body(routing, config).to_ffi();
    return Array<Optional<Tensor>>(tensors.begin(), tensors.end());
  }
  if (!da_routing_metadata.empty()) {
    auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
    auto const body = BF16DABodyBuffers::from_ffi(da_body_workspace);
    selected_launcher->run_da_body(routing, body, config, enable_pdl);
    return {};
  }
  TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
      << "Ordinary BF16 MoE cannot consume a DA body workspace.";

  // Run the launcher - it will create its own runner internally
  return selected_launcher
      ->run(config, enable_pdl,
            /*use_routing_scales_on_input=*/false,
            /*use_deep_seek_fp8=*/false, gemm1_lora_delta.has_value())
      .to_ffi();
}

Array<Optional<Tensor>> trtllm_fp8_per_tensor_scale_moe(
    TensorView routing_logits, Optional<TensorView> routing_bias, TensorView hidden_states,
    TensorView gemm1_weights, TensorView output1_scales_scalar,
    TensorView output1_scales_gate_scalar, TensorView gemm2_weights,
    TensorView output2_scales_scalar, TensorView output, int64_t num_experts, int64_t top_k,
    Optional<int64_t> n_group, Optional<int64_t> topk_group, int64_t intermediate_size,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    bool use_routing_scales_on_input, int64_t routing_method_type, bool do_finalize,
    bool enable_pdl, Array<int64_t> config_index, int64_t activation_type, bool norm_topk_prob,
    Optional<TensorView> routing_replay_out, Array<Tensor> da_routing_metadata,
    Array<Tensor> da_body_workspace, bool is_da_body_preparation,
    Optional<TensorView> gemm1_clamp_limit, Optional<TensorView> workspace_buffer,
    bool query_workspace_size) {
  // Basic type validation
  auto dtype = hidden_states.dtype();
  auto activation = validateAndCastActivationType(activation_type);

  TVM_FFI_ICHECK(dtype == dl_float8_e4m3fn || dtype == dl_float16 || dtype == dl_bfloat16)
      << "FP8 MoE: hidden_states must be float8_e4m3fn, float16, or bfloat16.";
  TVM_FFI_ICHECK_EQ(gemm1_weights.dtype(), dl_float8_e4m3fn)
      << "FP8 MoE: gemm1_weights must be float8_e4m3fn.";
  TVM_FFI_ICHECK_EQ(gemm2_weights.dtype(), dl_float8_e4m3fn)
      << "FP8 MoE: gemm2_weights must be float8_e4m3fn.";
  TVM_FFI_ICHECK_EQ(output1_scales_scalar.dtype(), dl_float32)
      << "FP8 MoE: output1_scales_scalar must be float32.";
  TVM_FFI_ICHECK_EQ(output1_scales_gate_scalar.dtype(), dl_float32)
      << "FP8 MoE: output1_scales_gate_scalar must be float32.";
  TVM_FFI_ICHECK_EQ(output2_scales_scalar.dtype(), dl_float32)
      << "FP8 MoE: output2_scales_scalar must be float32.";

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  auto const num_tokens = hidden_states.size(0);
  auto const hidden_size = hidden_states.size(1);

  // Use default values that match the original function behavior
  bool use_shuffled_weight = true;  // Original uses /*useShuffledMatrix*/ true
  int64_t weight_layout = 0;        // Default to MajorK

  // Calculate supported tile sizes
  std::vector<int32_t> mSupportedTileN(Fp8PerTensorLauncher::mSupportedTileNums.begin(),
                                       Fp8PerTensorLauncher::mSupportedTileNums.end());
  // Build launchers for ALL supported tiles so autotuner-cached tactics always find their tile_N.

  // Create a map of launchers for each tile size
  std::unordered_map<int32_t, std::unique_ptr<Fp8PerTensorLauncher>> launchers_map;

  for (int32_t curr_tile_N : mSupportedTileN) {
    // Create MoE arguments for this launcher
    auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
    args->num_tokens = num_tokens;
    args->num_experts = num_experts;
    args->hidden_size = hidden_size;
    // With do_finalize=false the caller hands down a zero-width placeholder output, so fall
    // back to the padded hidden size (same guard as trtllm_fp4_block_scale_moe).
    args->hidden_size_output = output.size(1) > 0 ? output.size(1) : args->hidden_size;
    args->top_k = top_k;
    args->n_group = n_group.value_or(0);
    args->topk_group = topk_group.value_or(0);
    args->local_expert_offset = local_expert_offset;
    args->local_num_experts = local_num_experts;
    args->intermediate_size = intermediate_size;
    args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
    args->do_finalize = do_finalize;
    args->output = output.data_ptr();
    args->output_scale = nullptr;

    // Create and initialize launcher for this tile size
    auto launcher = std::make_unique<Fp8PerTensorLauncher>(
        Optional<TensorView>(routing_logits), routing_bias, hidden_states, gemm1_weights,
        output1_scales_scalar, output1_scales_gate_scalar, gemm2_weights, output2_scales_scalar,
        gemm1_clamp_limit);
    launcher->init(std::move(args), curr_tile_N, routing_method_type, use_shuffled_weight,
                   weight_layout, use_routing_scales_on_input, activation, norm_topk_prob);
    launcher->set_routing_replay_out(routing_replay_out);

    launchers_map[curr_tile_N] = std::move(launcher);
  }

  auto const [tile_N, config] =
      resolveMoeTileAndConfig(config_index, mSupportedTileN, num_tokens, top_k, local_num_experts);

  // Get the launcher for the selected tile_N
  auto launcher_it = launchers_map.find(static_cast<int32_t>(tile_N));
  FLASHINFER_CHECK(launcher_it != launchers_map.end(),
                   "Internal error: missing FP8 per-tensor MoE launcher for tile_N=", tile_N);
  auto& selected_launcher = launcher_it->second;
  if (auto size = apply_moe_workspace_args(launchers_map, *selected_launcher, workspace_buffer,
                                           config, config_index[0] != -1, query_workspace_size,
                                           is_da_body_preparation || !da_routing_metadata.empty());
      size.has_value()) {
    return size.value();
  }

  if (is_da_body_preparation) {
    TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
        << "DA preparation cannot consume an existing body workspace.";
    auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
    auto tensors = selected_launcher->prepare_da_body(routing, config).to_ffi();
    return Array<Optional<Tensor>>(tensors.begin(), tensors.end());
  }
  if (!da_routing_metadata.empty()) {
    auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
    auto const body = FP8PerTensorDABodyBuffers::from_ffi(da_body_workspace);
    selected_launcher->run_da_body(routing, body, config, enable_pdl);
    return {};
  }
  TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
      << "Ordinary FP8 per-tensor MoE cannot consume a DA body workspace.";

  // Run the launcher - it will create its own runner internally
  return selected_launcher->run(config, enable_pdl, use_routing_scales_on_input).to_ffi();
}

Array<Optional<Tensor>> trtllm_fp8_per_tensor_scale_routed_moe(
    int64_t routing_input_mode, TensorView expert_indices, TensorView expert_weights,
    Optional<TensorView> routing_bias, TensorView hidden_states, TensorView gemm1_weights,
    TensorView output1_scales_scalar, TensorView output1_scales_gate_scalar,
    TensorView gemm2_weights, TensorView output2_scales_scalar, TensorView output,
    int64_t num_experts, int64_t top_k, Optional<int64_t> n_group, Optional<int64_t> topk_group,
    int64_t intermediate_size, int64_t local_expert_offset, int64_t local_num_experts,
    Optional<double> routed_scaling_factor, bool use_routing_scales_on_input,
    int64_t routing_method_type, bool do_finalize, bool enable_pdl, Array<int64_t> config_index,
    int64_t activation_type, bool norm_topk_prob, Optional<TensorView> routing_replay_out,
    Array<Tensor> da_routing_metadata, Array<Tensor> da_body_workspace, bool is_da_body_preparation,
    Optional<TensorView> gemm1_clamp_limit, Optional<TensorView> workspace_buffer,
    bool query_workspace_size) {
  // Basic type validation
  auto const dtype = hidden_states.dtype();
  auto const activation = validateAndCastActivationType(activation_type);

  TVM_FFI_ICHECK_EQ(expert_indices.dtype(), dl_int32) << "FP8 MoE: expert_indices must be int32.";
  TVM_FFI_ICHECK(expert_indices.device().device_type == kDLCUDA)
      << "FP8 MoE: expert_indices must be a CUDA tensor.";
  TVM_FFI_ICHECK(expert_indices.device().device_id == hidden_states.device().device_id)
      << "FP8 MoE: expert_indices must be on the same device as hidden_states.";
  TVM_FFI_ICHECK_EQ(expert_indices.ndim(), 2)
      << "FP8 MoE: expert_indices must be 2D [num_tokens, top_k].";
  TVM_FFI_ICHECK_EQ(expert_indices.size(0), hidden_states.size(0))
      << "FP8 MoE: expert_indices and hidden_states must have the same number of tokens.";
  TVM_FFI_ICHECK_EQ(expert_indices.size(1), top_k)
      << "FP8 MoE: expert_indices dim1 must match top_k.";
  TVM_FFI_ICHECK(expert_indices.IsContiguous()) << "FP8 MoE: expert_indices must be contiguous.";
  TVM_FFI_ICHECK(dtype == dl_float8_e4m3fn || dtype == dl_float16 || dtype == dl_bfloat16)
      << "FP8 MoE: hidden_states must be float8_e4m3fn, float16, or bfloat16.";
  TVM_FFI_ICHECK_EQ(gemm1_weights.dtype(), dl_float8_e4m3fn)
      << "FP8 MoE: gemm1_weights must be float8_e4m3fn.";
  TVM_FFI_ICHECK_EQ(gemm2_weights.dtype(), dl_float8_e4m3fn)
      << "FP8 MoE: gemm2_weights must be float8_e4m3fn.";
  TVM_FFI_ICHECK_EQ(output1_scales_scalar.dtype(), dl_float32)
      << "FP8 MoE: output1_scales_scalar must be float32.";
  TVM_FFI_ICHECK_EQ(output1_scales_gate_scalar.dtype(), dl_float32)
      << "FP8 MoE: output1_scales_gate_scalar must be float32.";
  TVM_FFI_ICHECK_EQ(output2_scales_scalar.dtype(), dl_float32)
      << "FP8 MoE: output2_scales_scalar must be float32.";

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  auto const num_tokens = hidden_states.size(0);
  auto const hidden_size = hidden_states.size(1);

  // Use default values that match the original function behavior
  bool const use_shuffled_weight = true;  // Original uses /*useShuffledMatrix*/ true
  int64_t const weight_layout = 0;        // Default to MajorK

  // Calculate supported tile sizes
  std::vector<int32_t> mSupportedTileN(Fp8PerTensorLauncher::mSupportedTileNums.begin(),
                                       Fp8PerTensorLauncher::mSupportedTileNums.end());
  // Build launchers for ALL supported tiles so autotuner-cached tactics always find their tile_N.

  // Create a map of launchers for each tile size
  std::unordered_map<int32_t, std::unique_ptr<Fp8PerTensorLauncher>> launchers_map;

  for (int32_t curr_tile_N : mSupportedTileN) {
    // Create MoE arguments for this launcher
    auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
    args->num_tokens = num_tokens;
    args->num_experts = num_experts;
    args->hidden_size = hidden_size;
    args->hidden_size_output = args->hidden_size;
    args->top_k = top_k;
    args->n_group = n_group.value_or(0);
    args->topk_group = topk_group.value_or(0);
    args->local_expert_offset = local_expert_offset;
    args->local_num_experts = local_num_experts;
    args->intermediate_size = intermediate_size;
    args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
    args->do_finalize = do_finalize;
    args->output = output.data_ptr();
    args->output_scale = nullptr;

    auto launcher = std::make_unique<Fp8PerTensorLauncher>(
        Optional<TensorView>(), routing_bias, hidden_states, gemm1_weights, output1_scales_scalar,
        output1_scales_gate_scalar, gemm2_weights, output2_scales_scalar, gemm1_clamp_limit,
        Optional<TensorView>(expert_indices), Optional<TensorView>(expert_weights),
        static_cast<RoutingInputMode>(routing_input_mode));
    launcher->init(std::move(args), curr_tile_N, routing_method_type, use_shuffled_weight,
                   weight_layout, use_routing_scales_on_input, activation, norm_topk_prob);
    launcher->set_routing_replay_out(routing_replay_out);

    launchers_map[curr_tile_N] = std::move(launcher);
  }

  auto const [tile_N, config] =
      resolveMoeTileAndConfig(config_index, mSupportedTileN, num_tokens, top_k, local_num_experts);

  // Get the launcher for the selected tile_N
  auto launcher_it = launchers_map.find(static_cast<int32_t>(tile_N));
  FLASHINFER_CHECK(launcher_it != launchers_map.end(),
                   "Internal error: missing FP8 per-tensor MoE launcher for tile_N=", tile_N);
  auto& selected_launcher = launcher_it->second;
  if (auto size = apply_moe_workspace_args(launchers_map, *selected_launcher, workspace_buffer,
                                           config, config_index[0] != -1, query_workspace_size,
                                           is_da_body_preparation || !da_routing_metadata.empty());
      size.has_value()) {
    return size.value();
  }

  if (is_da_body_preparation) {
    TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
        << "DA preparation cannot consume an existing body workspace.";
    auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
    auto tensors = selected_launcher->prepare_da_body(routing, config).to_ffi();
    return Array<Optional<Tensor>>(tensors.begin(), tensors.end());
  }
  if (!da_routing_metadata.empty()) {
    auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
    auto const body = FP8PerTensorDABodyBuffers::from_ffi(da_body_workspace);
    selected_launcher->run_da_body(routing, body, config, enable_pdl);
    return {};
  }
  TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
      << "Ordinary routed FP8 per-tensor MoE cannot consume a DA body workspace.";

  // Run the launcher - it will create its own runner internally
  return selected_launcher->run(config, enable_pdl, use_routing_scales_on_input).to_ffi();
}

Array<Optional<Tensor>> trtllm_fp8_per_channel_scale_moe(
    Optional<TensorView> routing_logits, TensorView expert_indices, TensorView expert_weights,
    Optional<TensorView> routing_bias, TensorView hidden_states, TensorView hidden_states_scale,
    TensorView gemm1_weights, TensorView gemm1_per_channel_weight_scale,
    TensorView output1_scales_scalar, TensorView output1_scales_gate_scalar,
    TensorView gemm2_weights, TensorView gemm2_per_channel_weight_scale,
    TensorView output2_scales_scalar, TensorView output, int64_t num_experts, int64_t top_k,
    Optional<int64_t> n_group, Optional<int64_t> topk_group, int64_t intermediate_size,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    bool use_routing_scales_on_input, int64_t routing_method_type, bool do_finalize,
    bool enable_pdl, Array<int64_t> config_index, int64_t activation_type, bool norm_topk_prob,
    Optional<TensorView> workspace_buffer, bool query_workspace_size) {
  auto const activation = validateAndCastActivationType(activation_type);
  auto const num_tokens = hidden_states.size(0);
  auto const hidden_size = hidden_states.size(1);
  bool constexpr use_shuffled_weight = true;
  int64_t constexpr weight_layout = 0;

  std::vector<int32_t> supported_tile_nums(Fp8PerChannelLauncher::mSupportedTileNums.begin(),
                                           Fp8PerChannelLauncher::mSupportedTileNums.end());

  auto make_launcher = [&](int32_t tile) {
    auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
    args->num_tokens = num_tokens;
    args->num_experts = num_experts;
    args->hidden_size = hidden_size;
    args->hidden_size_output = hidden_size;
    args->top_k = top_k;
    args->n_group = n_group.value_or(0);
    args->topk_group = topk_group.value_or(0);
    args->local_expert_offset = local_expert_offset;
    args->local_num_experts = local_num_experts;
    args->intermediate_size = intermediate_size;
    args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
    args->do_finalize = do_finalize;
    args->output = output.data_ptr();

    auto launcher = std::make_unique<Fp8PerChannelLauncher>(
        routing_logits, routing_bias, hidden_states, hidden_states_scale, gemm1_weights,
        gemm1_per_channel_weight_scale, output1_scales_scalar, output1_scales_gate_scalar,
        gemm2_weights, gemm2_per_channel_weight_scale, output2_scales_scalar, expert_indices,
        expert_weights);
    launcher->init(std::move(args), tile, routing_method_type, use_shuffled_weight, weight_layout,
                   use_routing_scales_on_input, activation, norm_topk_prob);
    return launcher;
  };

  auto const [tile_N, config] = resolveMoeTileAndConfig(config_index, supported_tile_nums,
                                                        num_tokens, top_k, local_num_experts);
  if (query_workspace_size) {
    if (config_index[0] != -1) {
      TVM_FFI_ICHECK(std::find(supported_tile_nums.begin(), supported_tile_nums.end(), tile_N) !=
                     supported_tile_nums.end())
          << "Unsupported MoE tile_N=" << tile_N;
      return moe_workspace_size_result(
          make_launcher(static_cast<int32_t>(tile_N))->measure_workspace_size(config));
    }
    // Same bound as apply_moe_workspace_args(): the largest footprint over every tile.
    int64_t bytes = 0;
    for (int32_t tile : supported_tile_nums) {
      bytes = std::max(bytes, make_launcher(tile)->measure_workspace_size());
    }
    return moe_workspace_size_result(bytes);
  }

  auto launcher = make_launcher(static_cast<int32_t>(tile_N));
  launcher->set_workspace_buffer(workspace_buffer);
  return launcher->run(config, enable_pdl, use_routing_scales_on_input).to_ffi();
}

Array<Optional<Tensor>> trtllm_fp8_block_scale_moe(
    int64_t routing_input_mode, Optional<TensorView> routing_logits, TensorView expert_indices,
    TensorView expert_weights, Optional<TensorView> routing_bias, TensorView hidden_states,
    TensorView hidden_states_scale, TensorView gemm1_weights, TensorView gemm1_weights_scale,
    Optional<TensorView> gemm1_lora_delta, Optional<TensorView> gemm1_bias,
    Optional<TensorView> gemm1_alpha, Optional<TensorView> gemm1_beta,
    Optional<TensorView> gemm1_clamp_limit, TensorView gemm2_weights,
    TensorView gemm2_weights_scale, Optional<TensorView> gemm2_bias, TensorView output,
    int64_t num_experts, int64_t top_k, Optional<int64_t> num_fused_shared_experts,
    Optional<int64_t> n_group, Optional<int64_t> topk_group, int64_t intermediate_size,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    int64_t routing_method_type, bool use_shuffled_weight, int64_t weight_layout, bool do_finalize,
    bool enable_pdl, Array<int64_t> config_index, Fp8QuantizationType quantization_type,
    int64_t act_type, bool norm_topk_prob, Optional<TensorView> routing_replay_out,
    Array<Tensor> da_routing_metadata, Array<Tensor> da_body_workspace, bool is_da_body_preparation,
    Optional<int64_t> valid_hidden_size, Optional<int64_t> valid_intermediate_size,
    Optional<TensorView> workspace_buffer, bool query_workspace_size,
    Optional<TensorView> num_active_tokens) {
  auto activation_type = validateAndCastActivationType(act_type);
  validateFp8BlockScaleGemm1ActivationParams(gemm1_alpha, gemm1_beta, gemm1_clamp_limit,
                                             quantization_type, activation_type);
  if (quantization_type == Fp8QuantizationType::DeepSeekFp8 &&
      activation_type != ActivationType::Swiglu && activation_type != ActivationType::Situ) {
    TVM_FFI_LOG_AND_THROW(NotImplementedError)
        << "DeepSeekFp8 only supports ActivationType::Swiglu and ActivationType::Situ in this "
           "runner path. "
        << "Received activation_type=" << static_cast<int>(activation_type);
  }

  // Basic type validation
  auto dtype = hidden_states.dtype();

  // Either routing_logits or expert_indices must be provided
  // expert_indices is a packed tensor: (expert_id << 16) | (weight_bf16.view(int16))
  bool use_routing_logits = routing_logits.has_value();
  // Check ndim==2 and size>0 because empty placeholder tensors may have non-null data_ptr
  bool use_precomputed_routing = expert_indices.ndim() == 2 && expert_indices.size(0) > 0;

  TVM_FFI_ICHECK(use_routing_logits || use_precomputed_routing)
      << "Either routing_logits or expert_indices must be provided.";

  (void)use_routing_logits;
  TVM_FFI_ICHECK(dtype == dl_float16 || dtype == dl_bfloat16 || dtype == dl_float8_e4m3fn)
      << "FP8 block scale MoE: hidden_states must be fp16, bf16, or fp8.";
  if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
    TVM_FFI_ICHECK_EQ(hidden_states_scale.dtype(), dl_float32)
        << "FP8 block scale MoE: hidden_states_scale must be float32.";
  } else if (quantization_type == Fp8QuantizationType::MxFp8) {
    TVM_FFI_ICHECK_EQ(hidden_states_scale.dtype(), dl_uint8)
        << "FP8 block scale MoE: hidden_states_scale must be uint8.";
  } else {
    TVM_FFI_LOG_AND_THROW(NotImplementedError)
        << "trtllm_fp8_block_scale_moe only supports DeepSeekFp8 or MxFp8.";
  }
  TVM_FFI_ICHECK_EQ(gemm1_weights.dtype(), dl_float8_e4m3fn)
      << "FP8 block scale MoE: gemm1_weights must be fp8.";
  TVM_FFI_ICHECK_EQ(gemm2_weights.dtype(), dl_float8_e4m3fn)
      << "FP8 block scale MoE: gemm2_weights must be fp8.";
  if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
    TVM_FFI_ICHECK_EQ(gemm1_weights_scale.dtype(), dl_float32)
        << "FP8 block scale MoE: gemm1_weights_scale must be float32.";
    TVM_FFI_ICHECK_EQ(gemm2_weights_scale.dtype(), dl_float32)
        << "FP8 block scale MoE: gemm2_weights_scale must be float32.";
  } else if (quantization_type == Fp8QuantizationType::MxFp8) {
    TVM_FFI_ICHECK_EQ(gemm1_weights_scale.dtype(), dl_uint8)
        << "FP8 block scale MoE: gemm1_weights_scale must be uint8.";
    TVM_FFI_ICHECK_EQ(gemm2_weights_scale.dtype(), dl_uint8)
        << "FP8 block scale MoE: gemm2_weights_scale must be uint8.";
  } else {
    TVM_FFI_LOG_AND_THROW(NotImplementedError)
        << "trtllm_fp8_block_scale_moe only supports DeepSeekFp8 or MxFp8.";
  }

  if (quantization_type == Fp8QuantizationType::MxFp8) {
    TVM_FFI_ICHECK(use_shuffled_weight) << "use_shuffled_weight must be true for MxFp8.";
    TVM_FFI_ICHECK(weight_layout == 0) << "weight_layout must be 0 for MxFp8.";
  }

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  auto const num_tokens = hidden_states.size(0);
  auto const hidden_size = hidden_states.size(1);
  int32_t const* const num_active_tokens_ptr =
      validate_num_active_tokens(num_active_tokens, hidden_states);
  btg::Dtype const finalize_out_dtype = finalize_out_dtype_for(output);
  TVM_FFI_ICHECK(!(gemm1_lora_delta.has_value() && gemm1_bias.has_value()))
      << "gemm1_lora_delta and per-expert gemm1_bias cannot both be provided.";
  auto const gemm1_bias_type_enum = gemm1_lora_delta.has_value()
                                        ? batchedGemm::gemm::BiasType::Mn
                                        : batchedGemm::gemm::BiasType::None;
  Optional<TensorView> selected_gemm1_bias =
      gemm1_lora_delta.has_value() ? gemm1_lora_delta : gemm1_bias;
  auto const dtype_act =
      quantization_type == Fp8QuantizationType::DeepSeekFp8 ? btg::Dtype::E4m3 : btg::Dtype::MxE4m3;
  auto const dtype_weights =
      quantization_type == Fp8QuantizationType::DeepSeekFp8 ? btg::Dtype::E4m3 : btg::Dtype::MxE4m3;

  int64_t const nFusedShared = num_fused_shared_experts.value_or(0);
  int64_t const totalExpertsPerToken = top_k + nFusedShared;
  int64_t const totalLocalExperts = local_num_experts + nFusedShared;

  auto supported_tile_nums = Fp8BlockScaleLauncher::getSupportedTileNums(quantization_type);
  // Build launchers for ALL supported tiles so autotuner-cached tactics always find their tile_N.

  // Create a map of launchers for each tile size
  std::unordered_map<int32_t, std::unique_ptr<Fp8BlockScaleLauncher>> launchers_map;

  for (int32_t curr_tile_N : supported_tile_nums) {
    // Create MoE arguments for this launcher
    auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
    args->num_tokens = num_tokens;
    args->num_experts = num_experts;
    args->num_fused_shared_experts = nFusedShared;
    args->hidden_size = hidden_size;
    // GEMM2's N: roundUp(valid_hidden_size, 128) when valid dims are given (the caller-visible
    // output is narrower), otherwise the caller output width, falling back to the padded hidden
    // size for the zero-width do_finalize=false placeholder. See moe_hidden_size_output().
    args->hidden_size_output =
        moe_hidden_size_output(output.size(1), args->hidden_size, valid_hidden_size);
    args->top_k = top_k;
    args->n_group = n_group.value_or(0);
    args->topk_group = topk_group.value_or(0);
    args->local_expert_offset = local_expert_offset;
    args->local_num_experts = local_num_experts;
    args->intermediate_size = intermediate_size;
    args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
    args->do_finalize = do_finalize;
    args->output = output.data_ptr();
    args->output_scale = nullptr;
    args->num_active_tokens_ptr = num_active_tokens_ptr;
    args->mDtypeFinalizeOut = finalize_out_dtype;
    set_valid_moe_dims(*args, output.size(1), valid_hidden_size, valid_intermediate_size);

    // Create and initialize launcher for this tile size
    auto launcher = std::make_unique<Fp8BlockScaleLauncher>(
        routing_logits, routing_bias, hidden_states, hidden_states_scale, gemm1_weights,
        gemm1_weights_scale, selected_gemm1_bias, gemm1_alpha, gemm1_beta, gemm1_clamp_limit,
        gemm2_weights, gemm2_weights_scale, gemm2_bias, expert_indices, expert_weights,
        quantization_type, static_cast<RoutingInputMode>(routing_input_mode));
    launcher->init(std::move(args), curr_tile_N, routing_method_type, use_shuffled_weight,
                   weight_layout, activation_type, static_cast<int64_t>(gemm1_bias_type_enum),
                   norm_topk_prob);
    launcher->set_routing_replay_out(routing_replay_out);

    launchers_map[curr_tile_N] = std::move(launcher);
  }

  // Use the fused totals (routed + shared experts) so the fallback tile/config
  // selection matches prepare_moe(), which validates the chosen tactic against
  // effectiveTopK / effectiveLocalExperts.
  auto const [tile_N, config] = resolveMoeTileAndConfig(
      config_index, supported_tile_nums, num_tokens, totalExpertsPerToken, totalLocalExperts);

  // Get the launcher for the selected tile_N
  auto launcher_it = launchers_map.find(static_cast<int32_t>(tile_N));
  FLASHINFER_CHECK(launcher_it != launchers_map.end(),
                   "Internal error: missing FP8 block-scale MoE launcher for tile_N=", tile_N);
  auto& selected_launcher = launcher_it->second;
  if (auto size = apply_moe_workspace_args(launchers_map, *selected_launcher, workspace_buffer,
                                           config, config_index[0] != -1, query_workspace_size,
                                           is_da_body_preparation || !da_routing_metadata.empty());
      size.has_value()) {
    return size.value();
  }

  if (is_da_body_preparation) {
    TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
        << "DA preparation cannot consume an existing body workspace.";
    auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      auto tensors = selected_launcher->prepare_deepseek_da_body(routing, config).to_ffi();
      return Array<Optional<Tensor>>(tensors.begin(), tensors.end());
    }
    auto tensors = selected_launcher->prepare_mxfp8_da_body(routing, config).to_ffi();
    return Array<Optional<Tensor>>(tensors.begin(), tensors.end());
  }
  if (!da_routing_metadata.empty()) {
    auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
    if (quantization_type == Fp8QuantizationType::DeepSeekFp8) {
      auto const body = DeepSeekFP8DABodyBuffers::from_ffi(da_body_workspace);
      selected_launcher->run_deepseek_da_body(routing, body, config, enable_pdl);
      return {};
    }
    auto const body = MXFP8DABodyBuffers::from_ffi(da_body_workspace);
    selected_launcher->run_mxfp8_da_body(routing, body, config, enable_pdl);
    if (!do_finalize) {
      return {body.gemm2_output, routing.expert_weights, routing.expanded_idx_to_permuted_idx};
    }
    return {};
  }
  TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
      << "Ordinary FP8 block-scale MoE cannot consume a DA body workspace.";

  // Run the launcher with DeepSeek FP8 enabled - it will create its own runner internally
  return selected_launcher
      ->run(config, enable_pdl, false /* use_routing_scales_on_input */,
            quantization_type == Fp8QuantizationType::DeepSeekFp8 /* use_deep_seek_fp8 */,
            gemm1_lora_delta.has_value())
      .to_ffi();
}

Array<Optional<Tensor>> trtllm_fp4_block_scale_moe(
    int64_t routing_input_mode, Optional<TensorView> routing_logits, TensorView topk_ids,
    TensorView topk_weights, Optional<TensorView> routing_bias, TensorView hidden_states,
    Optional<TensorView> hidden_states_scale, TensorView gemm1_weights,
    TensorView gemm1_weights_scale, Optional<TensorView> gemm1_bias,
    Optional<TensorView> gemm1_lora_delta, Optional<TensorView> gemm1_alpha,
    Optional<TensorView> gemm1_beta, Optional<TensorView> gemm1_clamp_limit,
    TensorView gemm2_weights, TensorView gemm2_weights_scale, Optional<TensorView> gemm2_bias,
    Optional<TensorView> output1_scales_scalar, Optional<TensorView> output1_scales_gate_scalar,
    Optional<TensorView> output2_scales_scalar, Optional<TensorView> per_token_scales,
    int64_t num_experts, int64_t top_k, Optional<int64_t> num_fused_shared_experts,
    Optional<int64_t> n_group, Optional<int64_t> topk_group, int64_t intermediate_size,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    int64_t routing_method_type, bool do_finalize, bool enable_pdl, int64_t act_type,
    TensorView output, Array<int64_t> config_index, bool norm_topk_prob,
    Optional<TensorView> routing_replay_out, Array<Tensor> da_routing_metadata,
    Array<Tensor> da_body_workspace, bool is_da_body_preparation,
    Optional<int64_t> valid_hidden_size, Optional<int64_t> valid_intermediate_size,
    Optional<TensorView> workspace_buffer, bool query_workspace_size, int64_t nvfp4_4over6_code,
    Array<Tensor> localized_weights, Array<int64_t> localized_streams, int64_t localized_sm_count,
    Array<Tensor> fc2_input_out) {
  auto const gemm1_bias_type_enum = gemm1_lora_delta.has_value()
                                        ? batchedGemm::gemm::BiasType::Mn
                                        : batchedGemm::gemm::BiasType::None;
  // Determine data types based on input format
  int const num_tokens = hidden_states.size(0);
  int hidden_size = hidden_states.size(1);
  if (hidden_states.dtype() == dl_uint8) hidden_size *= 2;

  int64_t const nFusedShared = num_fused_shared_experts.value_or(0);
  int64_t const totalExpertsPerToken = top_k + nFusedShared;
  int64_t const totalLocalExperts = local_num_experts + nFusedShared;

  int64_t hidden_states_scale_vec_size = -1;
  if (hidden_states_scale.has_value()) {
    hidden_states_scale_vec_size =
        (static_cast<int64_t>(num_tokens) * hidden_size) / hidden_states_scale.value().numel();
  }
  int64_t intermediate_size_factor =
      isGatedActivation(static_cast<ActivationType>(act_type)) ? 2 : 1;
  int64_t logical_scale_count =
      totalLocalExperts * intermediate_size * intermediate_size_factor * hidden_size;
  int64_t weight_scale_vec_size_raw = logical_scale_count / gemm1_weights_scale.numel();

  // Snap to nearest valid sf_vec_size (16 or 32).
  // The raw value may be slightly smaller than the true vec_size because
  // block_scale_interleave pads scale columns to a multiple of 4, inflating numel().
  int64_t weight_scale_vec_size = weight_scale_vec_size_raw > 16 ? 32 : 16;

  // Round-trip validation: the unpadded scale count must not exceed actual numel
  // (padding only adds elements, never removes them).
  int64_t expected_unpadded = logical_scale_count / weight_scale_vec_size;
  TVM_FFI_ICHECK(gemm1_weights_scale.numel() >= expected_unpadded)
      << "weight scale tensor too small: numel=" << gemm1_weights_scale.numel()
      << " but expected at least " << expected_unpadded
      << " for sf_vec_size=" << weight_scale_vec_size;

  auto mDtypeWeights = weight_scale_vec_size == 16 ? btg::Dtype::E2m1 : btg::Dtype::MxE2m1;

  if (routing_bias.has_value()) {
    TVM_FFI_ICHECK(routing_bias.value().dtype() == dl_bfloat16 ||
                   routing_bias.value().dtype() == dl_float32)
        << "routing_bias must be bfloat16 or float.";

    TVM_FFI_ICHECK_EQ(routing_bias.value().ndim(), 1) << "routing_bias must be 1D.";
    TVM_FFI_ICHECK_EQ(routing_bias.value().size(0), num_experts)
        << "routing_bias has incorrect shape.";
  }

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }
  if (!fc2_input_out.empty()) {
    // Only the per-token NvFP4 path quantizes the GEMM2 input in a separate kernel.
    TVM_FFI_ICHECK(per_token_scales.has_value())
        << "fc2_input_out requires per_token_scale (per-token NvFP4)";
    TVM_FFI_ICHECK_EQ(nFusedShared, 0) << "fc2_input_out does not support fused shared experts";
    TVM_FFI_ICHECK(!is_da_body_preparation && da_routing_metadata.empty())
        << "fc2_input_out is not supported with precomputed routing metadata";
    validate_fc2_input_out(fc2_input_out, hidden_states, top_k, intermediate_size);
  }

  // Determine activation type
  TVM_FFI_ICHECK(gemm1_weights.dtype() == dl_uint8 && gemm2_weights.dtype() == dl_uint8)
      << "weights must be fp4 packed in uint8.";
  TVM_FFI_ICHECK(hidden_states.dtype() == dl_uint8 || hidden_states.dtype() == dl_bfloat16 ||
                 hidden_states.dtype() == dl_float8_e4m3fn)
      << "hidden_states must be bf16, fp8 or uint8 (packed fp4).";

  auto mDtypeAct = btg::Dtype::Bfloat16;
  if (hidden_states.dtype() == dl_uint8) {
    TVM_FFI_ICHECK(hidden_states_scale.has_value() &&
                   hidden_states_scale.value().dtype() == dl_float8_e4m3fn)
        << "hidden_states_scale must be provided for fp4 activation.";
    if (hidden_states_scale_vec_size == 16) {
      mDtypeAct = btg::Dtype::E2m1;
    } else if (hidden_states_scale_vec_size == 32) {
      mDtypeAct = btg::Dtype::MxE2m1;
    } else {
      TVM_FFI_LOG_AND_THROW(NotImplementedError) << "Unsupported hidden state scale shape.";
    }
  } else if (hidden_states.dtype() == dl_float8_e4m3fn) {
    if (hidden_states_scale.has_value()) {
      if (hidden_states_scale_vec_size == 32) {
        mDtypeAct = btg::Dtype::MxE4m3;
      } else {
        TVM_FFI_LOG_AND_THROW(NotImplementedError) << "Unsupported hidden state scale shape.";
      }
    } else {
      mDtypeAct = btg::Dtype::E4m3;
    }
  }

  bool const localized = !localized_weights.empty();
  if (localized) {
    // uGPU localization covers the plain NVFP4 gated path; see MoE::Runner::runLocalized.
    TVM_FFI_ICHECK(mDtypeAct == btg::Dtype::E2m1 && mDtypeWeights == btg::Dtype::E2m1)
        << "Localized MoE supports NVFP4 activations and weights only.";
    TVM_FFI_ICHECK(isGatedActivation(static_cast<ActivationType>(act_type)))
        << "Localized MoE requires a gated activation.";
    TVM_FFI_ICHECK(!per_token_scales.has_value() && !gemm1_lora_delta.has_value() &&
                   !gemm1_bias.has_value() && !gemm2_bias.has_value())
        << "Localized MoE supports neither per-token scales, LoRA deltas nor GEMM biases.";
    TVM_FFI_ICHECK_EQ(nFusedShared, 0) << "Localized MoE does not support fused shared experts.";
    TVM_FFI_ICHECK(!valid_hidden_size.has_value() && !valid_intermediate_size.has_value())
        << "Localized MoE does not support padded (valid) dimensions.";
    TVM_FFI_ICHECK(!workspace_buffer.has_value() && !query_workspace_size)
        << "Localized MoE does not support workspace_buffer.";
  }

  // Determine supported tile sizes
  std::vector<int32_t> mSupportedTileN =
      FP4BlockScaleLauncher::getSupportedTileNums(mDtypeAct, mDtypeWeights, gemm1_bias_type_enum);
  // Build launchers for ALL supported tiles so autotuner-cached tactics always find their tile_N.

  // Create a map of launchers for each tile size
  std::unordered_map<int32_t, std::unique_ptr<FP4BlockScaleLauncher>> launchers_map;

  for (int32_t curr_tile_N : mSupportedTileN) {
    // Create MoE arguments for this launcher
    auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
    args->num_tokens = num_tokens;
    args->num_experts = num_experts;
    // For E2m1, hidden_size is already multiplied by 2 above, so use it directly
    args->hidden_size = hidden_size;
    // GEMM2's N: roundUp(valid_hidden_size, 128) when valid dims are given (the caller-visible
    // output is narrower), otherwise the caller output width, falling back to the padded hidden
    // size for the zero-width do_finalize=false placeholder. The output is bf16 (never fp4-packed),
    // so that fallback must not be halved. See moe_hidden_size_output().
    args->hidden_size_output =
        moe_hidden_size_output(output.size(1), args->hidden_size, valid_hidden_size);
    args->top_k = top_k;
    args->num_fused_shared_experts = nFusedShared;
    args->n_group = n_group.value_or(0);
    args->topk_group = topk_group.value_or(0);
    args->local_expert_offset = local_expert_offset;
    args->local_num_experts = local_num_experts;
    args->intermediate_size = intermediate_size;
    args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
    args->do_finalize = do_finalize;
    args->nvfp4_4over6_code = nvfp4_4over6_code;
    args->output = output.data_ptr();
    args->output_scale = nullptr;
    set_valid_moe_dims(*args, output.size(1), valid_hidden_size, valid_intermediate_size);
    if (!fc2_input_out.empty()) {
      args->fc2_input_out = static_cast<uint8_t*>(fc2_input_out[0].data_ptr());
      args->fc2_input_scale_out = static_cast<uint8_t*>(fc2_input_out[1].data_ptr());
      args->fc2_input_token_scale_out = static_cast<float*>(fc2_input_out[2].data_ptr());
    }

    // gemm1_bias and gemm1_lora_delta are mutually exclusive
    auto const& gemm1_bias_effective = gemm1_lora_delta.has_value() ? gemm1_lora_delta : gemm1_bias;

    // Create and initialize launcher for this tile size
    auto launcher = std::make_unique<FP4BlockScaleLauncher>(
        static_cast<RoutingInputMode>(routing_input_mode), routing_logits, routing_bias,
        hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale,
        gemm1_bias_effective, gemm1_alpha, gemm1_beta, gemm1_clamp_limit, gemm2_weights,
        gemm2_weights_scale, gemm2_bias, output1_scales_scalar, output1_scales_gate_scalar,
        output2_scales_scalar, per_token_scales, topk_ids, topk_weights);
    launcher->init(std::move(args), curr_tile_N, routing_method_type, /*use_shuffled_weight=*/true,
                   /*weight_layout=*/0, static_cast<ActivationType>(act_type), mDtypeAct,
                   mDtypeWeights, static_cast<int64_t>(gemm1_bias_type_enum), norm_topk_prob);
    launcher->set_routing_replay_out(routing_replay_out);

    launchers_map[curr_tile_N] = std::move(launcher);
  }

  auto [resolved_tile_N, config] = resolveMoeTileAndConfig(
      config_index, mSupportedTileN, num_tokens, totalExpertsPerToken, totalLocalExperts);
  bool const is_da_launch = is_da_body_preparation || !da_routing_metadata.empty();
  if (localized && config_index[0] == -1) {
    // The default tile may have no tactic that can run localized: take the default tile's first
    // localized tactic when it has one, otherwise the first localized tactic of any tile.
    auto const candidates = FP4BlockScaleLauncher::getValidLocalizedConfigs(
        top_k, hidden_size, intermediate_size, local_num_experts, num_experts, num_tokens, act_type,
        localized_sm_count);
    TVM_FFI_ICHECK(!candidates.empty())
        << "No MoE tactic can run localized for this problem shape.";
    auto chosen = candidates[0];
    for (auto const& candidate : candidates) {
      if (candidate[0] == resolved_tile_N) {
        chosen = candidate;
        break;
      }
    }
    resolved_tile_N = chosen[0];
    config = chosen[1];
  }
  // A default-tactic launch moves to another tile when none of its tile's kernels loads on this
  // driver (GitHub #5322). An explicit tactic names its tile, also one whose config is the tile's
  // default ([tile, -1]), and a DA launch's routing metadata was prepared for its tile, so both
  // keep it. A localized launch has already resolved a config that belongs to its tile.
  std::vector<int64_t> const tile_order = (config_index[0] == -1 && !is_da_launch && !localized)
                                              ? tileFallbackOrder(resolved_tile_N, launchers_map)
                                              : std::vector<int64_t>{resolved_tile_N};
  for (size_t attempt = 0; attempt < tile_order.size(); ++attempt) {
    int64_t const tile_N = tile_order[attempt];

    // Get the launcher for the selected tile_N
    auto launcher_it = launchers_map.find(static_cast<int32_t>(tile_N));
    FLASHINFER_CHECK(launcher_it != launchers_map.end(),
                     "Internal error: missing FP4 block-scale MoE launcher for tile_N=", tile_N);
    auto& selected_launcher = launcher_it->second;
    if (localized) {
      selected_launcher->set_localized(localized_weights, localized_streams, localized_sm_count);
    }
    if (auto size =
            apply_moe_workspace_args(launchers_map, *selected_launcher, workspace_buffer, config,
                                     config_index[0] != -1, query_workspace_size, is_da_launch);
        size.has_value()) {
      return size.value();
    }

    if (is_da_body_preparation) {
      TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
          << "DA body preparation does not accept an existing body workspace.";
      auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
      auto tensors = selected_launcher->prepare_da_body(routing, config).to_ffi();
      return Array<Optional<Tensor>>(tensors.begin(), tensors.end());
    }
    if (!da_routing_metadata.empty()) {
      auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
      auto const body = FP4DABodyBuffers::from_ffi(da_body_workspace);
      selected_launcher->run_da_body(routing, body, config, enable_pdl);
      if (do_finalize) {
        return {selected_launcher->finalized_da_output()};
      }
      return {body.gemm2_output, routing.expert_weights, routing.expanded_idx_to_permuted_idx};
    }
    TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
        << "A DA body workspace requires routing metadata.";

    // Run the launcher - it will create its own runner internally. The tactic is resolved after
    // routing and before either GEMM, so a tile whose kernels do not load fails before the GEMMs
    // and the next launcher reruns routing for its own tile.
    try {
      return selected_launcher
          ->run(config, enable_pdl,
                /*use_routing_scales_on_input=*/false,
                /*use_deep_seek_fp8=*/false, gemm1_lora_delta.has_value())
          .to_ffi();
    } catch (tensorrt_llm::kernels::NoLoadableKernelError const&) {
      if (attempt + 1 == tile_order.size()) {
        throw;
      }
      reportTileFallbackOnce(hidden_states.device().device_id, resolved_tile_N,
                             tile_order[attempt + 1]);
    } catch (tensorrt_llm::kernels::NoValidConfigError const&) {
      // No config of this tile fits the problem shape: try the next tile, as for unloadable cubins.
      if (attempt + 1 == tile_order.size()) {
        throw;
      }
      reportTileFallbackOnce(hidden_states.device().device_id, resolved_tile_N,
                             tile_order[attempt + 1]);
    }
  }
  // Unreachable: the loop returns or rethrows. Added to suppress compiler warning.
  return Array<Optional<Tensor>>();
}

Array<Optional<Tensor>> trtllm_mxint4_block_scale_moe(
    Optional<TensorView> const& routing_logits, Optional<TensorView> routing_bias,
    TensorView const& expert_indices, TensorView const& expert_weights, TensorView hidden_states,
    TensorView gemm1_weights, TensorView gemm1_weights_scale, Optional<TensorView> gemm1_alpha,
    Optional<TensorView> gemm1_beta, Optional<TensorView> gemm1_clamp_limit,
    Optional<TensorView> gemm1_lora_delta, TensorView gemm2_weights, TensorView gemm2_weights_scale,
    int64_t num_experts, int64_t top_k, Optional<int64_t> n_group, Optional<int64_t> topk_group,
    int64_t intermediate_size, int64_t local_expert_offset, int64_t local_num_experts,
    Optional<double> routed_scaling_factor, int64_t routing_method_type, bool do_finalize,
    bool enable_pdl, TensorView output, Array<int64_t> config_index, bool norm_topk_prob,
    Optional<TensorView> routing_replay_out, Array<Tensor> da_routing_metadata,
    Array<Tensor> da_body_workspace, bool is_da_body_preparation,
    Optional<int64_t> valid_hidden_size, Optional<int64_t> valid_intermediate_size,
    Optional<TensorView> workspace_buffer, bool query_workspace_size) {
  // Determine data types based on input format
  int const num_tokens = hidden_states.size(0);
  int hidden_size = hidden_states.size(1);

  auto gemm1_bias_type_enum = gemm1_lora_delta.has_value() ? batchedGemm::gemm::BiasType::Mn
                                                           : batchedGemm::gemm::BiasType::None;

  // Just some basic type validation first and leave more checks to the launcher

  int weight_scale_vec_size =
      (local_num_experts * intermediate_size * 2 * hidden_size) / gemm1_weights_scale.numel();

  TVM_FFI_ICHECK(weight_scale_vec_size == 32) << "unsupported weight_scale_vec_size.";

  if (routing_logits.has_value()) {
    TVM_FFI_ICHECK(routing_logits.value().dtype() == dl_float32 ||
                   routing_logits.value().dtype() == dl_bfloat16)
        << "routing_logits must be float or bfloat16.";
    TVM_FFI_ICHECK_EQ(routing_logits.value().ndim(), 2) << "routing_logits must be 2D.";
    TVM_FFI_ICHECK_EQ(routing_logits.value().size(1), num_experts)
        << "routing_logits has incorrect shape.";
  }
  if (routing_bias.has_value()) {
    TVM_FFI_ICHECK(routing_bias.value().dtype() == dl_bfloat16 ||
                   routing_bias.value().dtype() == dl_float32)
        << "routing_bias must be bfloat16 or float.";
    TVM_FFI_ICHECK_EQ(routing_bias.value().ndim(), 1) << "routing_bias must be 1D.";
    TVM_FFI_ICHECK_EQ(routing_bias.value().size(0), num_experts)
        << "routing_bias has incorrect shape.";
  }

  if (routing_replay_out.has_value()) {
    validate_routing_replay_out(routing_replay_out.value(), hidden_states, top_k);
  }

  // Determine activation type
  TVM_FFI_ICHECK(gemm1_weights.dtype() == dl_uint8 && gemm2_weights.dtype() == dl_uint8)
      << "weights must be int4 packed in uint8.";
  TVM_FFI_ICHECK(hidden_states.dtype() == dl_bfloat16) << "hidden_states must be bf16.";

  // Determine supported tile sizes
  std::vector<int32_t> mSupportedTileN(MxInt4BlockScaleLauncher::mSupportedTileNums.begin(),
                                       MxInt4BlockScaleLauncher::mSupportedTileNums.end());
  // Build launchers for ALL supported tiles so autotuner-cached tactics always find their tile_N.

  // Create a map of launchers for each tile size
  std::unordered_map<int32_t, std::unique_ptr<MxInt4BlockScaleLauncher>> launchers_map;

  for (int32_t curr_tile_N : mSupportedTileN) {
    // Create MoE arguments for this launcher
    auto args = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::MoERunnerArgs>();
    args->num_tokens = num_tokens;
    args->num_experts = num_experts;
    // For E2m1, hidden_size is already multiplied by 2 above, so use it directly
    args->hidden_size = hidden_size;
    // GEMM2's N: roundUp(valid_hidden_size, 128) when valid dims are given (the caller-visible
    // output is narrower), otherwise the caller output width, falling back to the padded hidden
    // size for the zero-width do_finalize=false placeholder. See moe_hidden_size_output().
    args->hidden_size_output =
        moe_hidden_size_output(output.size(1), args->hidden_size, valid_hidden_size);
    args->top_k = top_k;
    args->n_group = n_group.value_or(0);
    args->topk_group = topk_group.value_or(0);
    args->local_expert_offset = local_expert_offset;
    args->local_num_experts = local_num_experts;
    args->intermediate_size = intermediate_size;
    args->routed_scaling_factor = routed_scaling_factor.value_or(1.0);
    args->do_finalize = do_finalize;
    args->output = output.data_ptr();
    args->output_scale = nullptr;
    set_valid_moe_dims(*args, output.size(1), valid_hidden_size, valid_intermediate_size);

    // Create and initialize launcher for this tile size
    auto launcher = std::make_unique<MxInt4BlockScaleLauncher>(
        routing_logits, routing_bias, expert_indices, expert_weights, hidden_states, gemm1_weights,
        gemm1_weights_scale, gemm1_alpha, gemm1_beta, gemm1_clamp_limit, gemm1_lora_delta,
        gemm2_weights, gemm2_weights_scale);
    launcher->init(std::move(args), curr_tile_N, routing_method_type,
                   static_cast<int64_t>(gemm1_bias_type_enum), norm_topk_prob);
    launcher->set_routing_replay_out(routing_replay_out);

    launchers_map[curr_tile_N] = std::move(launcher);
  }

  auto const [tile_N, config] =
      resolveMoeTileAndConfig(config_index, mSupportedTileN, num_tokens, top_k, local_num_experts);

  // Get the launcher for the selected tile_N
  auto launcher_it = launchers_map.find(static_cast<int32_t>(tile_N));
  FLASHINFER_CHECK(launcher_it != launchers_map.end(),
                   "Internal error: missing MXINT4 block-scale MoE launcher for tile_N=", tile_N);
  auto& selected_launcher = launcher_it->second;
  if (auto size = apply_moe_workspace_args(launchers_map, *selected_launcher, workspace_buffer,
                                           config, config_index[0] != -1, query_workspace_size,
                                           is_da_body_preparation || !da_routing_metadata.empty());
      size.has_value()) {
    return size.value();
  }

  if (is_da_body_preparation) {
    TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
        << "DA preparation cannot consume an existing body workspace.";
    auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
    auto tensors = selected_launcher->prepare_da_body(routing, config).to_ffi();
    return Array<Optional<Tensor>>(tensors.begin(), tensors.end());
  }
  if (!da_routing_metadata.empty()) {
    auto const routing = RoutingMetadataBuffers::from_ffi(da_routing_metadata);
    auto const body = MXINT4DABodyBuffers::from_ffi(da_body_workspace);
    selected_launcher->run_da_body(routing, body, config, enable_pdl);
    return {};
  }
  TVM_FFI_ICHECK_EQ(da_body_workspace.size(), 0)
      << "Ordinary MXINT4 MoE cannot consume a DA body workspace.";

  // Run the launcher - it will create its own runner internally
  return selected_launcher
      ->run(config, enable_pdl,
            /*use_routing_scales_on_input=*/false,
            /*use_deep_seek_fp8=*/false, gemm1_lora_delta.has_value())
      .to_ffi();
}

// The tile_N the FP4 block-scale MoE runs without a tuned tactic: the first tile of
// tileFallbackOrder() whose default config is valid and loads, as trtllm_fp4_block_scale_moe
// retries. -1 when no tile can run. Call it on the launch's device (cubin loads are per context).
int64_t trtllm_fp4_moe_default_tile_n(int64_t const dtype_act_, int64_t const dtype_weights_,
                                      int64_t const num_tokens, int64_t const top_k,
                                      int64_t const hidden_size, int64_t const hidden_size_output,
                                      int64_t const intermediate_size,
                                      int64_t const num_local_experts, int64_t const act_type,
                                      bool const use_per_token_scaling) {
  using RunnerType = tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner;
  auto const dtype_act = static_cast<btg::Dtype>(dtype_act_);
  auto const dtype_weights = static_cast<btg::Dtype>(dtype_weights_);
  auto const bias_type = batchedGemm::gemm::BiasType::None;
  auto const tile_ns =
      FP4BlockScaleLauncher::getSupportedTileNums(dtype_act, dtype_weights, bias_type);
  std::map<int32_t, bool> tiles;  // tileFallbackOrder() reads the keys only.
  for (auto const tile_N : tile_ns) {
    tiles[tile_N] = true;
  }
  // The runner filters its configs for the current GPU: key the cache by device and arch, as the
  // launcher's runner cache does.
  int device = -1, major = 0, minor = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
  static thread_local std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, bool, int, int, int>,
                               RunnerType>
      runners;
  for (int64_t const tile_N : tileFallbackOrder(
           selectDefaultTileN(tile_ns, num_tokens, top_k, num_local_experts), tiles)) {
    std::tuple const key{dtype_act_, dtype_weights_, tile_N, act_type, use_per_token_scaling,
                         major,      minor,          device};
    auto it = runners.find(key);
    if (it == runners.end()) {
      // The runner prepare_moe_runner() builds for an FP4 launch (see getValidConfigs).
      it = runners
               .try_emplace(key, dtype_act, dtype_weights, /*useDeepSeekFp8=*/false,
                            static_cast<int32_t>(tile_N), static_cast<ActivationType>(act_type),
                            /*useShuffledMatrix=*/true, batchedGemm::gemm::MatrixLayout::MajorK,
                            bias_type, use_per_token_scaling,
                            use_per_token_scaling && dtype_act == btg::Dtype::E2m1)
               .first;
    }
    try {
      (void)it->second.getDefaultValidConfigIndex(
          top_k, hidden_size, intermediate_size, num_local_experts, num_tokens, hidden_size_output);
      return tile_N;
    } catch (tensorrt_llm::kernels::NoLoadableKernelError const&) {
    } catch (tensorrt_llm::kernels::NoValidConfigError const&) {
    }
  }
  return -1;
}

Array<Array<int64_t>> trtllm_get_valid_moe_configs(
    int64_t const dtype_act_, int64_t const dtype_weights_,
    Fp8QuantizationType fp8_quantization_type, int64_t const top_k, int64_t const hidden_size,
    int64_t const hidden_size_output, int64_t const intermediate_size,
    int64_t const num_local_experts, int64_t const num_experts, int64_t const act_type,
    bool const use_shuffled_weight, int64_t const weight_layout, bool const use_per_token_scaling,
    int64_t const num_tokens, bool has_gemm1_lora_delta) {
  auto activation_type = validateAndCastActivationType(act_type);
  auto dtype_act = static_cast<btg::Dtype>(dtype_act_);
  auto dtype_weights = static_cast<btg::Dtype>(dtype_weights_);
  auto gemm1_bias_type_enum =
      has_gemm1_lora_delta ? batchedGemm::gemm::BiasType::Mn : batchedGemm::gemm::BiasType::None;

  if (dtype_act == btg::Dtype::Bfloat16 && dtype_weights == btg::Dtype::MxInt4) {
    // MxInt4 MoE
    return MxInt4BlockScaleLauncher::getValidConfigs(top_k, hidden_size, hidden_size_output,
                                                     intermediate_size, num_local_experts,
                                                     num_experts, num_tokens, gemm1_bias_type_enum);
  }
  if (dtype_act == btg::Dtype::Bfloat16 && dtype_weights == btg::Dtype::Bfloat16) {
    // BF16 MoE
    return Bf16MoeLauncher::getValidConfigs(
        top_k, hidden_size, hidden_size_output, intermediate_size, num_local_experts, num_experts,
        num_tokens, act_type, use_shuffled_weight, weight_layout, gemm1_bias_type_enum);

  } else if (fp8_quantization_type == Fp8QuantizationType::DeepSeekFp8 &&
             dtype_act == btg::Dtype::E4m3 && dtype_weights == btg::Dtype::E4m3) {
    if (activation_type != ActivationType::Swiglu && activation_type != ActivationType::Situ) {
      TVM_FFI_LOG_AND_THROW(NotImplementedError)
          << "DeepSeekFp8 only supports ActivationType::Swiglu and ActivationType::Situ, "
          << "got act_type=" << act_type << ".";
    }
    // FP8 block scale (DeepSeek)
    return Fp8BlockScaleLauncher::getValidConfigs(
        top_k, hidden_size, hidden_size_output, intermediate_size, num_local_experts, num_experts,
        num_tokens, use_shuffled_weight, weight_layout, dtype_act, dtype_weights,
        fp8_quantization_type, act_type, gemm1_bias_type_enum);
  } else if (fp8_quantization_type == Fp8QuantizationType::PerChannelFp8 &&
             dtype_act == btg::Dtype::E4m3 && dtype_weights == btg::Dtype::E4m3) {
    // FP8 per-channel scale
    return Fp8PerChannelLauncher::getValidConfigs(
        top_k, hidden_size, hidden_size_output, intermediate_size, num_local_experts, num_experts,
        num_tokens, act_type, use_shuffled_weight, weight_layout, dtype_act, dtype_weights);
  } else if (fp8_quantization_type == Fp8QuantizationType::MxFp8 &&
             dtype_act == btg::Dtype::MxE4m3 && dtype_weights == btg::Dtype::MxE4m3) {
    // FP8 block scale (MxFp8)
    return Fp8BlockScaleLauncher::getValidConfigs(
        top_k, hidden_size, hidden_size_output, intermediate_size, num_local_experts, num_experts,
        num_tokens, use_shuffled_weight, weight_layout, dtype_act, dtype_weights,
        fp8_quantization_type, act_type, gemm1_bias_type_enum);
  } else if ((fp8_quantization_type == Fp8QuantizationType::PerTensorFp8 ||
              fp8_quantization_type == Fp8QuantizationType::NoneFp8) &&
             dtype_weights == btg::Dtype::E4m3) {
    if (has_gemm1_lora_delta) {
      TVM_FFI_LOG_AND_THROW(NotImplementedError)
          << "FP8 per-tensor MoE does not support lora delta";
    }
    if (!isGatedActivation(activation_type)) {
      TVM_FFI_LOG_AND_THROW(NotImplementedError)
          << "FP8 per-tensor currently supports gated activations only, "
          << "got act_type=" << act_type << ".";
    }
    return Fp8PerTensorLauncher::getValidConfigs(
        top_k, hidden_size, hidden_size_output, intermediate_size, num_local_experts, num_experts,
        num_tokens, act_type, use_shuffled_weight, weight_layout, dtype_act, dtype_weights,
        use_per_token_scaling);
  } else if (dtype_weights == btg::Dtype::E2m1 || dtype_weights == btg::Dtype::MxE2m1) {
    // FP4 block scale
    return FP4BlockScaleLauncher::getValidConfigs(top_k, hidden_size, hidden_size_output,
                                                  intermediate_size, num_local_experts, num_experts,
                                                  num_tokens, act_type, dtype_act, dtype_weights,
                                                  use_per_token_scaling, gemm1_bias_type_enum);
  }

  TVM_FFI_LOG_AND_THROW(NotImplementedError)
      << "Unsupported data type combination for getValidConfigs: "
      << "dtype_act=" << static_cast<int>(dtype_act)
      << ", dtype_weights=" << static_cast<int>(dtype_weights)
      << ", fp8_quantization_type=" << fp8QuantizationTypeToString(fp8_quantization_type);

  // Unreachable code - added to suppress compiler warning
  return Array<Array<int64_t>>();
}

/// Return the complete NVFP4 tactics that can run localized across two locality domains with
/// sm_count SMs each (see trtllm_fp4_block_scale_moe's localized_* arguments).
Array<Array<int64_t>> trtllm_get_valid_localized_moe_configs(
    int64_t const top_k, int64_t const hidden_size, int64_t const intermediate_size,
    int64_t const num_local_experts, int64_t const num_experts, int64_t const num_tokens,
    int64_t const act_type, int64_t const sm_count) {
  auto const activation_type = validateAndCastActivationType(act_type);
  TVM_FFI_ICHECK(isGatedActivation(activation_type))
      << "Localized MoE requires a gated activation.";
  TVM_FFI_ICHECK(sm_count > 0) << "sm_count must be positive.";
  return FP4BlockScaleLauncher::getValidLocalizedConfigs(top_k, hidden_size, intermediate_size,
                                                         num_local_experts, num_experts, num_tokens,
                                                         act_type, sm_count);
}

/// Return valid complete tactics decomposed into tile-N, FC1, FC2, and anchor coordinates.
Array<Array<int64_t>> trtllm_get_valid_moe_factorizations(
    int64_t const dtype_act_, int64_t const dtype_weights_,
    Fp8QuantizationType fp8_quantization_type, int64_t const top_k, int64_t const hidden_size,
    int64_t const hidden_size_output, int64_t const intermediate_size,
    int64_t const num_local_experts, int64_t const num_experts, int64_t const act_type,
    bool const use_shuffled_weight, int64_t const weight_layout, bool const use_per_token_scaling,
    int64_t const num_tokens, bool has_gemm1_lora_delta) {
  // Start from complete valid tactics so every factorized coordinate remains executable.
  auto const completeTactics = trtllm_get_valid_moe_configs(
      dtype_act_, dtype_weights_, fp8_quantization_type, top_k, hidden_size, hidden_size_output,
      intermediate_size, num_local_experts, num_experts, act_type, use_shuffled_weight,
      weight_layout, use_per_token_scaling, num_tokens, has_gemm1_lora_delta);
  auto const dtypeAct = static_cast<btg::Dtype>(dtype_act_);
  auto const dtypeWeights = static_cast<btg::Dtype>(dtype_weights_);
  auto const activationType = validateAndCastActivationType(act_type);
  auto const matrixLayout = static_cast<batchedGemm::gemm::MatrixLayout>(weight_layout);
  auto const gemm1BiasType =
      has_gemm1_lora_delta ? batchedGemm::gemm::BiasType::Mn : batchedGemm::gemm::BiasType::None;
  bool const useDeepSeekFp8 = fp8_quantization_type == Fp8QuantizationType::DeepSeekFp8;
  bool const useFp8PerChannelScaling =
      fp8_quantization_type == Fp8QuantizationType::PerChannelFp8 && dtypeAct == btg::Dtype::E4m3 &&
      dtypeWeights == btg::Dtype::E4m3;
  bool const usePerTokenScalingGemm1 = use_per_token_scaling || useFp8PerChannelScaling;
  bool const usePerTokenScalingGemm2 =
      (use_per_token_scaling && dtypeAct == btg::Dtype::E2m1) || useFp8PerChannelScaling;
  bool const useWeightsOnlyConstructor = dtypeAct == btg::Dtype::E4m3 &&
                                         dtypeWeights == btg::Dtype::E4m3 && useDeepSeekFp8 &&
                                         gemm1BiasType == batchedGemm::gemm::BiasType::None;

  // Reuse one dtype-correct runner per tile while decomposing tactics into FC coordinates.
  std::map<int64_t, std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner>> runners;
  Array<Array<int64_t>> result;
  for (auto const& completeTactic : completeTactics) {
    TVM_FFI_ICHECK_EQ(completeTactic.size(), 2);
    int64_t const tileN = completeTactic[0];
    int64_t const configIndex = completeTactic[1];
    auto runnerIt = runners.find(tileN);
    if (runnerIt == runners.end()) {
      std::unique_ptr<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner> runner;
      if (useWeightsOnlyConstructor) {
        runner = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner>(
            dtypeWeights, useDeepSeekFp8, static_cast<int>(tileN), use_shuffled_weight,
            matrixLayout, usePerTokenScalingGemm1, usePerTokenScalingGemm2, useFp8PerChannelScaling,
            useFp8PerChannelScaling);
      } else {
        runner = std::make_unique<tensorrt_llm::kernels::trtllmgen_moe::MoE::Runner>(
            dtypeAct, dtypeWeights, useDeepSeekFp8, static_cast<int>(tileN), activationType,
            use_shuffled_weight, matrixLayout, gemm1BiasType, usePerTokenScalingGemm1,
            usePerTokenScalingGemm2, useFp8PerChannelScaling, useFp8PerChannelScaling);
      }
      runnerIt = runners.emplace(tileN, std::move(runner)).first;
    }
    auto const components = runnerIt->second->getConfigComponents(configIndex);
    int64_t anchorIndex = -1;
    try {
      anchorIndex = runnerIt->second->getDefaultValidConfigIndex(
          top_k, hidden_size, intermediate_size, num_local_experts, num_tokens,
          hidden_size_output > 0 ? hidden_size_output : hidden_size);
    } catch (tensorrt_llm::kernels::NoLoadableKernelError const&) {
      // No kernel of this tile loads on this driver (GitHub #5322): the tile has no anchor, so its
      // rows are left out and the factorized tactic space never sees the tile; the launch falls
      // back to another tile through tileFallbackOrder().
      continue;
    } catch (tensorrt_llm::kernels::NoValidConfigError const&) {
      // No config of this tile fits the problem shape: the tile has no anchor either.
      continue;
    }
    result.push_back({tileN, configIndex, components.gemm1Config, components.gemm2Config,
                      configIndex == anchorIndex ? 1 : 0});
  }
  return result;
}

/** Allocate stable native replay outputs and scratch for one live-logits router launch. */
Array<Tensor> trtllm_moe_allocate_canonical_routing(TensorView routing_logits, int64_t top_k,
                                                    int64_t tile_tokens_dim) {
  // Validate the public router geometry before deriving any graph-stable allocation extents.
  ffi::CUDADeviceGuard device_guard(routing_logits.device().device_id);
  TVM_FFI_ICHECK_EQ(routing_logits.ndim(), 2) << "routing_logits must be two-dimensional.";
  TVM_FFI_ICHECK(routing_logits.dtype() == dl_bfloat16 || routing_logits.dtype() == dl_float32)
      << "routing_logits must be bfloat16 or float32.";
  int64_t const num_tokens = routing_logits.size(0);
  int64_t const num_experts = routing_logits.size(1);
  TVM_FFI_ICHECK(top_k > 0 && top_k <= num_experts) << "top_k must be between one and num_experts.";
  TVM_FFI_ICHECK_GT(tile_tokens_dim, 0) << "tile_tokens_dim must be positive.";
  int32_t const max_num_padded_tokens =
      tensorrt_llm::kernels::trtllmgen_moe::Routing::getMaxPermutedPaddedCount(
          num_tokens, top_k, num_experts, tile_tokens_dim);
  int32_t const max_num_ctas =
      tensorrt_llm::kernels::trtllmgen_moe::Routing::getMaxNumCtasInBatchDim(
          num_tokens, top_k, num_experts, tile_tokens_dim);
  int64_t const histogram_size = std::max<int64_t>(num_experts * 2, 256 * 2);
  // Allocate the complete typed record once so later capture only mutates tensor contents.
  CanonicalRoutingBuffers buffers{
      alloc_tensor({num_tokens, top_k}, dl_int16, routing_logits.device()),
      alloc_tensor({num_tokens, top_k}, dl_bfloat16, routing_logits.device()),
      alloc_tensor({num_tokens, top_k}, dl_int32, routing_logits.device()),
      alloc_tensor({num_experts}, dl_int32, routing_logits.device()),
      alloc_tensor({1}, dl_int32, routing_logits.device()),
      alloc_tensor({num_tokens * top_k}, dl_int32, routing_logits.device()),
      alloc_tensor({max_num_padded_tokens + 1}, dl_int32, routing_logits.device()),
      alloc_tensor({histogram_size}, dl_int32, routing_logits.device()),
      alloc_tensor({max_num_ctas}, dl_int32, routing_logits.device()),
      alloc_tensor({max_num_ctas}, dl_int32, routing_logits.device()),
      alloc_tensor({1}, dl_int32, routing_logits.device())};
  return buffers.to_ffi();
}

/** Launch the real TRTLLM router once and retain both conventional and replay outputs. */
void trtllm_moe_canonicalize_routing(
    TensorView routing_logits, Optional<TensorView> routing_bias, TensorView hidden_states,
    Array<Tensor> canonical, int64_t top_k, Optional<int64_t> n_group, Optional<int64_t> topk_group,
    int64_t local_expert_offset, int64_t local_num_experts, Optional<double> routed_scaling_factor,
    int64_t routing_method_type, bool use_routing_scales_on_input, bool use_deep_seek_fp8,
    bool norm_topk_prob, bool enable_pdl, int64_t tile_tokens_dim) {
  // Decode the public tensor array once and retain named fields through routing.
  ffi::CUDADeviceGuard device_guard(routing_logits.device().device_id);
  CanonicalRoutingBuffers const buffers = CanonicalRoutingBuffers::from_ffi(canonical);
  int64_t const num_tokens = routing_logits.size(0);
  int64_t const num_experts = routing_logits.size(1);
  TVM_FFI_ICHECK_EQ(hidden_states.size(0), num_tokens)
      << "hidden_states and routing_logits must have the same token count.";
  TVM_FFI_ICHECK(local_num_experts > 0 && local_expert_offset + local_num_experts <= num_experts)
      << "the local expert range must lie within routing_logits.";

  btg::Dtype dtype_elt;
  if (hidden_states.dtype() == dl_float16) {
    dtype_elt = btg::Dtype::Fp16;
  } else if (hidden_states.dtype() == dl_bfloat16) {
    dtype_elt = btg::Dtype::Bfloat16;
  } else if (hidden_states.dtype() == dl_float8_e4m3fn) {
    dtype_elt = btg::Dtype::E4m3;
  } else {
    TVM_FFI_LOG_AND_THROW(NotImplementedError)
        << "Unsupported activation dtype for canonical routing.";
  }
  btg::Dtype const routing_bias_dtype =
      routing_bias.has_value() && routing_bias.value().dtype() == dl_float32 ? btg::Dtype::Fp32
                                                                             : btg::Dtype::Bfloat16;
  btg::Dtype const routing_logits_dtype =
      routing_logits.dtype() == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;

  // Run the production router into graph-stable storage, including its native int16 replay IDs.
  RoutingRunner routing_runner(tile_tokens_dim);
  cudaStream_t stream = get_stream(routing_logits.device());
  routing_runner.run(
      const_cast<void*>(routing_logits.data_ptr()),
      routing_bias.has_value() ? const_cast<void*>(routing_bias.value().data_ptr()) : nullptr,
      num_tokens, num_experts, top_k, 0, n_group.value_or(0), topk_group.value_or(0),
      local_expert_offset, local_num_experts, routed_scaling_factor.value_or(1.0),
      static_cast<int*>(buffers.packed_scratch.data_ptr()),
      static_cast<int*>(buffers.expert_count_histogram.data_ptr()),
      static_cast<int*>(buffers.total_num_padded_tokens.data_ptr()),
      static_cast<int*>(buffers.expanded_idx_to_permuted_idx.data_ptr()), nullptr,
      static_cast<int*>(buffers.permuted_idx_to_token_idx.data_ptr()), nullptr,
      buffers.expert_weights.data_ptr(),
      static_cast<int*>(buffers.num_tokens_per_expert.data_ptr()),
      static_cast<int*>(buffers.cta_idx_xy_to_batch_idx.data_ptr()),
      static_cast<int*>(buffers.cta_idx_xy_to_mn_limit.data_ptr()),
      static_cast<int*>(buffers.num_non_exiting_ctas.data_ptr()), dtype_elt, routing_bias_dtype,
      use_routing_scales_on_input, use_deep_seek_fp8,
      static_cast<RoutingMethodType>(routing_method_type), stream, routing_logits_dtype,
      norm_topk_prob, static_cast<int16_t*>(buffers.routing_replay_ids.data_ptr()), enable_pdl);
}

/// Allocate graph-stable routing metadata storage for each requested tile without launching work.
Array<Tensor> trtllm_moe_allocate_routing_metadata_multi_tile(
    TensorView topk_ids, int64_t num_experts, int64_t top_k, int64_t local_expert_offset,
    int64_t local_num_experts, Array<int64_t> tile_tokens_dims, int64_t routing_input_mode,
    Optional<Tensor> topk_weights) {
  // Validate shared routing inputs once before allocating tile-dependent output records.
  ffi::CUDADeviceGuard device_guard(topk_ids.device().device_id);
  auto const input_mode = validateMultiTileRoutingInputs(
      topk_ids, num_experts, top_k, local_expert_offset, local_num_experts, tile_tokens_dims,
      routing_input_mode, topk_weights);
  int64_t const num_tokens = topk_ids.size(0);
  int64_t const histogram_size = std::max<int64_t>(num_experts * 2, 256 * 2);
  DLDataType const expert_weights_dtype = input_mode == RoutingInputMode::UnpackedPrecomputed
                                              ? topk_weights.value().dtype()
                                              : dl_bfloat16;

  // Allocate one typed record per tile while preserving borrowed unpacked routing weights.
  std::vector<RoutingMetadataBuffers> routing_metadata;
  routing_metadata.reserve(tile_tokens_dims.size());
  for (int64_t tile_tokens_dim : tile_tokens_dims) {
    int32_t const max_num_padded_tokens =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::getMaxPermutedPaddedCount(
            num_tokens, top_k, num_experts, tile_tokens_dim);
    int32_t const max_num_ctas =
        tensorrt_llm::kernels::trtllmgen_moe::Routing::getMaxNumCtasInBatchDim(
            num_tokens, top_k, num_experts, tile_tokens_dim);

    RoutingMetadataBuffers metadata{
        alloc_tensor({1}, dl_int32, topk_ids.device()),
        alloc_tensor({num_tokens * top_k}, dl_int32, topk_ids.device()),
        alloc_tensor({max_num_padded_tokens + 1}, dl_int32, topk_ids.device()),
        input_mode == RoutingInputMode::UnpackedPrecomputed
            ? topk_weights.value()
            : alloc_tensor({num_tokens, top_k}, dl_bfloat16, topk_ids.device()),
        alloc_tensor({histogram_size}, dl_int32, topk_ids.device()),
        alloc_tensor({num_experts}, dl_int32, topk_ids.device()),
        alloc_tensor({max_num_ctas}, dl_int32, topk_ids.device()),
        alloc_tensor({max_num_ctas}, dl_int32, topk_ids.device()),
        alloc_tensor({1}, dl_int32, topk_ids.device())};
    validateRoutingMetadata(metadata, num_tokens, top_k, num_experts, tile_tokens_dim,
                            topk_ids.device(), expert_weights_dtype);
    routing_metadata.push_back(std::move(metadata));
  }
  return routingMetadataToFfi(routing_metadata);
}

/// Return the exact native token bound for the fused multi-tile DA preamble.
int64_t trtllm_moe_max_da_multi_tile_tokens(int64_t num_experts) {
  TVM_FFI_ICHECK_GT(num_experts, 0) << "num_experts must be positive.";
  TVM_FFI_ICHECK_LE(num_experts, da_moe::kDAMaxExperts)
      << "num_experts exceeds the compiled DA capacity.";
  return moe::dev::routing::routingPrecomputed::maxTokensMultiTileCluster(num_experts);
}

/// Populate all preallocated tile metadata with one routing-method-neutral CUDA kernel launch.
void trtllm_moe_populate_routing_metadata_multi_tile(
    TensorView topk_ids, int64_t num_experts, int64_t top_k, int64_t local_expert_offset,
    int64_t local_num_experts, Array<int64_t> tile_tokens_dims, Array<Tensor> flat_routing_metadata,
    int64_t routing_input_mode, Optional<TensorView> topk_weights) {
  ffi::CUDADeviceGuard device_guard(topk_ids.device().device_id);
  auto const input_mode = validateMultiTileRoutingInputs(
      topk_ids, num_experts, top_k, local_expert_offset, local_num_experts, tile_tokens_dims,
      routing_input_mode, topk_weights);
  cudaStream_t stream = get_stream(topk_ids.device());
  auto const routing_metadata =
      routingMetadataFromFfi(flat_routing_metadata, tile_tokens_dims.size());
  auto routing_data = makeMultiTileRoutingData(topk_ids, num_experts, top_k, local_expert_offset,
                                               local_num_experts, tile_tokens_dims,
                                               routing_metadata, input_mode, topk_weights, stream);

  moe::dev::routing::routingPrecomputed::runMultiTileCluster(
      routing_data.data(), static_cast<int32_t>(routing_data.size()), stream);
}

/// Inspect whether the active outer capture may safely reuse one workspace lane.
Array<int64_t> trtllm_moe_inspect_da_workspace_lane(TensorView device_anchor,
                                                    int64_t expected_capture_id,
                                                    int64_t previous_conditional_node_handle) {
  ffi::CUDADeviceGuard device_guard(device_anchor.device().device_id);
  cudaStream_t stream = get_stream(device_anchor.device());
  da_moe::ActiveCaptureContext context{};
  CHECK_CUDA_ERROR(da_moe::GetActiveCaptureContext(stream, &context));
  TVM_FFI_ICHECK(context.status == cudaStreamCaptureStatusActive && context.graph != nullptr)
      << "DA workspace-lane inspection requires an active outer CUDA Graph capture.";
  bool is_serialized = false;
  CHECK_CUDA_ERROR(da_moe::ValidateWorkspaceLaneSequence(
      context, static_cast<unsigned long long>(expected_capture_id),
      reinterpret_cast<cudaGraphNode_t>(previous_conditional_node_handle), &is_serialized));
  return {static_cast<int64_t>(context.capture_id), static_cast<int64_t>(is_serialized)};
}

/// Inject parallel multi-tile routing, selector, and an empty SWITCH into an outer capture.
Array<int64_t> trtllm_moe_begin_da_switch_capture(
    TensorView topk_ids, int64_t num_experts, int64_t top_k, int64_t local_expert_offset,
    int64_t local_num_experts, Array<int64_t> tile_tokens_dims, Array<Tensor> flat_routing_metadata,
    int64_t routing_input_mode, Optional<TensorView> topk_weights, TensorView exemplar_spectra,
    TensorView exemplar_body_indices, int64_t num_selector_exemplars, TensorView selected_body,
    int64_t num_bodies, int64_t expected_capture_id, int64_t previous_conditional_node_handle) {
  // Reject invalid plan capacity before mutating the caller's active outer graph.
  ffi::CUDADeviceGuard device_guard(topk_ids.device().device_id);
  TVM_FFI_ICHECK_GT(num_bodies, 1) << "A DA SWITCH requires at least two bodies.";
  TVM_FFI_ICHECK_LE(num_bodies, da_moe::kDAMaxBodies)
      << "DA body count exceeds immutable SWITCH capacity.";
  TVM_FFI_ICHECK_GT(num_selector_exemplars, 0) << "A DA selector requires at least one exemplar.";
  TVM_FFI_ICHECK_LE(num_selector_exemplars, da_moe::kDAMaxExemplars)
      << "DA selector exemplar count exceeds immutable capacity.";

  auto const input_mode = validateMultiTileRoutingInputs(
      topk_ids, num_experts, top_k, local_expert_offset, local_num_experts, tile_tokens_dims,
      routing_input_mode, topk_weights);
  cudaStream_t stream = get_stream(topk_ids.device());
  da_moe::ActiveCaptureContext original{};
  CHECK_CUDA_ERROR(da_moe::GetActiveCaptureContext(stream, &original));
  TVM_FFI_ICHECK(original.status == cudaStreamCaptureStatusActive && original.graph != nullptr)
      << "DA SWITCH injection requires an active outer CUDA Graph capture.";
  bool is_workspace_lane_serialized = false;
  CHECK_CUDA_ERROR(da_moe::ValidateWorkspaceLaneSequence(
      original, static_cast<unsigned long long>(expected_capture_id),
      reinterpret_cast<cudaGraphNode_t>(previous_conditional_node_handle),
      &is_workspace_lane_serialized));
  TVM_FFI_ICHECK(is_workspace_lane_serialized)
      << "DA workspace lane is not ordered after its previous invocation.";

  // Dispatch the fused preamble first, then rewind the capture frontier to create a sibling root.
  auto const routing_metadata =
      routingMetadataFromFfi(flat_routing_metadata, tile_tokens_dims.size());
  auto routing_data = makeMultiTileRoutingData(topk_ids, num_experts, top_k, local_expert_offset,
                                               local_num_experts, tile_tokens_dims,
                                               routing_metadata, input_mode, topk_weights, stream);
  moe::dev::routing::routingPrecomputed::runMultiTileCluster(
      routing_data.data(), static_cast<int32_t>(routing_data.size()), stream);
  da_moe::ActiveCaptureContext after_parallel_work{};
  CHECK_CUDA_ERROR(da_moe::GetActiveCaptureContext(stream, &after_parallel_work));
  CHECK_CUDA_ERROR(da_moe::SetCaptureDependencies(stream, original.dependencies.data(),
                                                  original.dependencies.size()));

  // Dispatch the device selector from the original frontier using the routing representation ABI.
  cudaGraphConditionalHandle conditional_handle = 0;
  CHECK_CUDA_ERROR(cudaGraphConditionalHandleCreate(&conditional_handle, original.graph, 0,
                                                    cudaGraphCondAssignDefault));
  int64_t const assignment_numel = topk_ids.numel();
  bool const packed_ids = input_mode == RoutingInputMode::PackedPrecomputed;
  if (packed_ids) {
    da_moe::DASelectorKernel<da_moe::kDAMaxExperts, da_moe::kDAMaxExemplars, true>
        <<<1, da_moe::kDASelectorBlockThreads, 0, stream>>>(
            static_cast<int32_t const*>(topk_ids.data_ptr()), assignment_numel, num_experts,
            static_cast<float const*>(exemplar_spectra.data_ptr()),
            static_cast<int32_t const*>(exemplar_body_indices.data_ptr()),
            static_cast<int>(num_selector_exemplars), conditional_handle,
            static_cast<int32_t*>(selected_body.data_ptr()));
  } else if (topk_ids.dtype() == dl_int16) {
    da_moe::DASelectorKernel<da_moe::kDAMaxExperts, da_moe::kDAMaxExemplars, false, int16_t>
        <<<1, da_moe::kDASelectorBlockThreads, 0, stream>>>(
            static_cast<int16_t const*>(topk_ids.data_ptr()), assignment_numel, num_experts,
            static_cast<float const*>(exemplar_spectra.data_ptr()),
            static_cast<int32_t const*>(exemplar_body_indices.data_ptr()),
            static_cast<int>(num_selector_exemplars), conditional_handle,
            static_cast<int32_t*>(selected_body.data_ptr()));
  } else {
    da_moe::DASelectorKernel<da_moe::kDAMaxExperts, da_moe::kDAMaxExemplars, false>
        <<<1, da_moe::kDASelectorBlockThreads, 0, stream>>>(
            static_cast<int32_t const*>(topk_ids.data_ptr()), assignment_numel, num_experts,
            static_cast<float const*>(exemplar_spectra.data_ptr()),
            static_cast<int32_t const*>(exemplar_body_indices.data_ptr()),
            static_cast<int>(num_selector_exemplars), conditional_handle,
            static_cast<int32_t*>(selected_body.data_ptr()));
  }
  CHECK_CUDA_ERROR(cudaPeekAtLastError());
  da_moe::ActiveCaptureContext after_selector{};
  CHECK_CUDA_ERROR(da_moe::GetActiveCaptureContext(stream, &after_selector));

  // Join both independent roots at one conditional node whose child graphs are populated later.
  std::vector<cudaGraphNode_t> switch_dependencies = after_parallel_work.dependencies;
  switch_dependencies.insert(switch_dependencies.end(), after_selector.dependencies.begin(),
                             after_selector.dependencies.end());
  cudaGraphNodeParams conditional_params{};
  conditional_params.type = cudaGraphNodeTypeConditional;
  conditional_params.conditional.handle = conditional_handle;
  conditional_params.conditional.type = cudaGraphCondTypeSwitch;
  conditional_params.conditional.size = static_cast<unsigned int>(num_bodies);
  cudaGraphNode_t conditional_node = nullptr;
  CHECK_CUDA_ERROR(da_moe::AddGraphNode(&conditional_node, original.graph,
                                        switch_dependencies.data(), switch_dependencies.size(),
                                        &conditional_params));

  DASwitchCaptureState state{original.capture_id,
                             conditional_node,
                             after_parallel_work.dependencies.back(),
                             after_selector.dependencies.back(),
                             {}};
  state.body_graphs.reserve(num_bodies);
  for (int64_t body_index = 0; body_index < num_bodies; ++body_index) {
    state.body_graphs.push_back(conditional_params.conditional.phGraph_out[body_index]);
  }
  return state.to_ffi();
}

/// Begin direct stream capture into one CUDA-owned conditional body graph.
void trtllm_moe_begin_da_body_capture(int64_t device_id, int64_t auxiliary_stream_handle,
                                      int64_t body_graph_handle) {
  ffi::CUDADeviceGuard device_guard(device_id);
  auto stream = reinterpret_cast<cudaStream_t>(auxiliary_stream_handle);
  auto graph = reinterpret_cast<cudaGraph_t>(body_graph_handle);
  CHECK_CUDA_ERROR(cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeRelaxed));
}

/// Create one private nonblocking stream for direct conditional-body capture.
int64_t trtllm_moe_create_da_body_capture_stream(int64_t device_id) {
  ffi::CUDADeviceGuard device_guard(device_id);
  cudaStream_t stream = nullptr;
  CHECK_CUDA_ERROR(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  return reinterpret_cast<int64_t>(stream);
}

/// Destroy one private conditional-body capture stream after its Python owner expires.
void trtllm_moe_destroy_da_body_capture_stream(int64_t device_id, int64_t stream_handle) {
  ffi::CUDADeviceGuard device_guard(device_id);
  auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
  CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
}

/// End direct stream capture and require CUDA to return the requested body graph.
void trtllm_moe_end_da_body_capture(int64_t device_id, int64_t auxiliary_stream_handle,
                                    int64_t body_graph_handle) {
  ffi::CUDADeviceGuard device_guard(device_id);
  auto stream = reinterpret_cast<cudaStream_t>(auxiliary_stream_handle);
  auto expected_graph = reinterpret_cast<cudaGraph_t>(body_graph_handle);
  cudaGraph_t captured_graph = nullptr;
  CHECK_CUDA_ERROR(cudaStreamEndCapture(stream, &captured_graph));
  TVM_FFI_ICHECK_EQ(captured_graph, expected_graph)
      << "CUDA returned a different DA conditional body graph.";
}

/// Join the populated SWITCH to the outer capture and return inspected topology facts.
Array<int64_t> trtllm_moe_finish_da_switch_capture(TensorView device_anchor, Array<int64_t> state) {
  // Rehydrate the named CUDA handles and prove this is still the same active capture generation.
  ffi::CUDADeviceGuard device_guard(device_anchor.device().device_id);
  auto const capture_state = DASwitchCaptureState::from_ffi(state);
  int64_t const body_count = capture_state.body_graphs.size();
  cudaStream_t stream = get_stream(device_anchor.device());
  da_moe::ActiveCaptureContext context{};
  CHECK_CUDA_ERROR(da_moe::GetActiveCaptureContext(stream, &context));
  TVM_FFI_ICHECK_EQ(context.capture_id, capture_state.capture_id)
      << "DA SWITCH capture generation changed before body completion.";
  auto conditional_node = capture_state.conditional_node;
  CHECK_CUDA_ERROR(da_moe::SetCaptureDependencies(stream, &conditional_node, 1));

  // Inspect the completed outer topology only after joining the SWITCH into the stream frontier.
  size_t outer_node_count = 0;
  size_t outer_edge_count = 0;
  CHECK_CUDA_ERROR(cudaGraphGetNodes(context.graph, nullptr, &outer_node_count));
  CHECK_CUDA_ERROR(da_moe::GetGraphEdgeCount(context.graph, &outer_edge_count));
  auto parallel_node = capture_state.parallel_work_node;
  auto selector_node = capture_state.selector_node;
  std::vector<cudaGraphNode_t> parallel_dependencies;
  std::vector<cudaGraphNode_t> selector_dependencies;
  CHECK_CUDA_ERROR(da_moe::GetGraphNodeDependencies(parallel_node, &parallel_dependencies));
  CHECK_CUDA_ERROR(da_moe::GetGraphNodeDependencies(selector_node, &selector_dependencies));

  // Encode the stable inspection ABI, followed by one node count per conditional child body.
  Array<int64_t> topology;
  topology.push_back(static_cast<int64_t>(capture_state.capture_id));
  topology.push_back(static_cast<int64_t>(outer_node_count));
  topology.push_back(static_cast<int64_t>(outer_edge_count));
  topology.push_back(1);
  topology.push_back(body_count);
  topology.push_back(static_cast<int64_t>(selector_dependencies.size()));
  topology.push_back(static_cast<int64_t>(parallel_dependencies.size()));
  topology.push_back(
      da_moe::HaveSameGraphDependencies(selector_dependencies, parallel_dependencies) ? 1 : 0);
  // Native preflight proved this invocation is ordered after the lane's prior conditional.
  topology.push_back(1);
  // This finish call contributes exactly one serial invocation to the cumulative topology.
  topology.push_back(1);
  for (int64_t body_index = 0; body_index < body_count; ++body_index) {
    size_t node_count = 0;
    auto body_graph = capture_state.body_graphs[body_index];
    CHECK_CUDA_ERROR(cudaGraphGetNodes(body_graph, nullptr, &node_count));
    topology.push_back(static_cast<int64_t>(node_count));
  }
  return topology;
}

namespace trtllm_cubin_loader {
#include <flashinfer/cubin_loader.h>
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_bf16_moe, trtllm_bf16_moe);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_run_routing, trtllm_moe_run_routing);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_run_routing_fp4_nvfp4,
                              trtllm_moe_run_routing_fp4_nvfp4<false>);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_run_routing_fp4_nvfp4_fused_finalize,
                              trtllm_moe_run_routing_fp4_nvfp4<true>);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_run_routing_fp4_mxfp4_mxfp8,
                              trtllm_moe_run_routing_fp4_mxfp4_mxfp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_run_routing_fp4_mxfp4_bf16,
                              trtllm_moe_run_routing_fp4_mxfp4_bf16);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_run_routing_fp8_per_tensor,
                              trtllm_moe_run_routing_fp8_per_tensor);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_run_routing_fp8_block_scale,
                              trtllm_moe_run_routing_fp8_block_scale);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_run_deepseek_fp8_activation,
                              trtllm_moe_run_deepseek_fp8_activation);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_run_finalize, trtllm_moe_run_finalize);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_run_finalize_multi_expert_tokens,
                              trtllm_moe_run_finalize_multi_expert_tokens);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_fp8_per_tensor_scale_moe, trtllm_fp8_per_tensor_scale_moe);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_fp8_per_tensor_scale_routed_moe,
                              trtllm_fp8_per_tensor_scale_routed_moe);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_fp8_per_channel_scale_moe, trtllm_fp8_per_channel_scale_moe);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_fp8_block_scale_moe, trtllm_fp8_block_scale_moe);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_fp4_block_scale_moe, trtllm_fp4_block_scale_moe);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_mxint4_block_scale_moe, trtllm_mxint4_block_scale_moe);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_get_valid_moe_configs, trtllm_get_valid_moe_configs);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_fp4_moe_default_tile_n, trtllm_fp4_moe_default_tile_n);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_get_valid_localized_moe_configs,
                              trtllm_get_valid_localized_moe_configs);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_get_valid_moe_factorizations,
                              trtllm_get_valid_moe_factorizations);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_allocate_canonical_routing,
                              trtllm_moe_allocate_canonical_routing);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_canonicalize_routing, trtllm_moe_canonicalize_routing);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_allocate_routing_metadata_multi_tile,
                              trtllm_moe_allocate_routing_metadata_multi_tile);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_max_da_multi_tile_tokens,
                              trtllm_moe_max_da_multi_tile_tokens);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_populate_routing_metadata_multi_tile,
                              trtllm_moe_populate_routing_metadata_multi_tile);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_begin_da_switch_capture,
                              trtllm_moe_begin_da_switch_capture);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_inspect_da_workspace_lane,
                              trtllm_moe_inspect_da_workspace_lane);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_create_da_body_capture_stream,
                              trtllm_moe_create_da_body_capture_stream);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_destroy_da_body_capture_stream,
                              trtllm_moe_destroy_da_body_capture_stream);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_begin_da_body_capture, trtllm_moe_begin_da_body_capture);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_end_da_body_capture, trtllm_moe_end_da_body_capture);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_finish_da_switch_capture,
                              trtllm_moe_finish_da_switch_capture);

}  // namespace flashinfer
