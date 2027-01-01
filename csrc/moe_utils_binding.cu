/*
 * Copyright (c) 2025 by FlashInfer team.
 *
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
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/optional.h>
#ifdef ENABLE_FP8
#include <cuda_fp8.h>
#endif
#ifdef ENABLE_FP4
#include <cuda_fp4.h>
#endif

#include <limits>

#include "flashinfer/trtllm/fused_moe/RoutingCustomPolicy.cuh"
#include "tensorrt_llm/kernels/cuteDslKernels/moeUtils.h"
#include "tvm_ffi_utils.h"

using namespace tensorrt_llm::kernels::cute_dsl;

namespace {
__global__ void read_num_sm_ids_kernel(int* output) {
  asm volatile("mov.u32 %0, %%nsmid;" : "=r"(*output));
}

// Helper function to compute log2 of a value (returns -1 if not power of 2)
inline int32_t computeLog2(int32_t val) {
  int32_t n = val;
  int32_t out = 0;
  while (n >>= 1) {
    ++out;
  }
  if ((1 << out) != val) {
    out = -1;
  }
  return out;
}
}  // namespace

void read_num_sm_ids(int64_t output_ptr, int64_t stream_ptr) {
  read_num_sm_ids_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
      reinterpret_cast<int*>(output_ptr));
  auto status = cudaGetLastError();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(read_num_sm_ids, read_num_sm_ids);

// ============================ moePermute bindings ============================

void moe_permute_fp16(int64_t input_ptr, int64_t permuted_output_ptr, int64_t input_sf_ptr,
                      int64_t permuted_sf_ptr, int64_t tile_idx_to_mn_limit_ptr,
                      int64_t permuted_idx_to_expanded_idx_ptr, int64_t num_non_exiting_tiles_ptr,
                      int32_t max_num_permuted_tokens, int32_t hidden_size, int32_t top_k,
                      int32_t tile_size, bool enable_pdl, int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moePermute<half, uint8_t>(
      reinterpret_cast<half const*>(input_ptr), reinterpret_cast<half*>(permuted_output_ptr),
      reinterpret_cast<uint8_t const*>(input_sf_ptr), reinterpret_cast<uint8_t*>(permuted_sf_ptr),
      reinterpret_cast<int32_t const*>(tile_idx_to_mn_limit_ptr),
      reinterpret_cast<int32_t const*>(permuted_idx_to_expanded_idx_ptr),
      reinterpret_cast<int32_t const*>(num_non_exiting_tiles_ptr), max_num_permuted_tokens,
      hidden_size, top_k, tile_size, enable_pdl, stream);
}

#ifdef ENABLE_BF16
void moe_permute_bf16(int64_t input_ptr, int64_t permuted_output_ptr, int64_t input_sf_ptr,
                      int64_t permuted_sf_ptr, int64_t tile_idx_to_mn_limit_ptr,
                      int64_t permuted_idx_to_expanded_idx_ptr, int64_t num_non_exiting_tiles_ptr,
                      int32_t max_num_permuted_tokens, int32_t hidden_size, int32_t top_k,
                      int32_t tile_size, bool enable_pdl, int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moePermute<__nv_bfloat16, uint8_t>(
      reinterpret_cast<__nv_bfloat16 const*>(input_ptr),
      reinterpret_cast<__nv_bfloat16*>(permuted_output_ptr),
      reinterpret_cast<uint8_t const*>(input_sf_ptr), reinterpret_cast<uint8_t*>(permuted_sf_ptr),
      reinterpret_cast<int32_t const*>(tile_idx_to_mn_limit_ptr),
      reinterpret_cast<int32_t const*>(permuted_idx_to_expanded_idx_ptr),
      reinterpret_cast<int32_t const*>(num_non_exiting_tiles_ptr), max_num_permuted_tokens,
      hidden_size, top_k, tile_size, enable_pdl, stream);
}
#endif

#ifdef ENABLE_FP8
void moe_permute_fp8(int64_t input_ptr, int64_t permuted_output_ptr, int64_t input_sf_ptr,
                     int64_t permuted_sf_ptr, int64_t tile_idx_to_mn_limit_ptr,
                     int64_t permuted_idx_to_expanded_idx_ptr, int64_t num_non_exiting_tiles_ptr,
                     int32_t max_num_permuted_tokens, int32_t hidden_size, int32_t top_k,
                     int32_t tile_size, bool enable_pdl, int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moePermute<__nv_fp8_e4m3, uint8_t>(
      reinterpret_cast<__nv_fp8_e4m3 const*>(input_ptr),
      reinterpret_cast<__nv_fp8_e4m3*>(permuted_output_ptr),
      reinterpret_cast<uint8_t const*>(input_sf_ptr), reinterpret_cast<uint8_t*>(permuted_sf_ptr),
      reinterpret_cast<int32_t const*>(tile_idx_to_mn_limit_ptr),
      reinterpret_cast<int32_t const*>(permuted_idx_to_expanded_idx_ptr),
      reinterpret_cast<int32_t const*>(num_non_exiting_tiles_ptr), max_num_permuted_tokens,
      hidden_size, top_k, tile_size, enable_pdl, stream);
}
#endif

#ifdef ENABLE_FP4
void moe_permute_fp4(int64_t input_ptr, int64_t permuted_output_ptr, int64_t input_sf_ptr,
                     int64_t permuted_sf_ptr, int64_t tile_idx_to_mn_limit_ptr,
                     int64_t permuted_idx_to_expanded_idx_ptr, int64_t num_non_exiting_tiles_ptr,
                     int32_t max_num_permuted_tokens, int32_t hidden_size, int32_t top_k,
                     int32_t tile_size, bool enable_pdl, int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moePermute<__nv_fp4_e2m1, uint8_t>(
      reinterpret_cast<__nv_fp4_e2m1 const*>(input_ptr),
      reinterpret_cast<__nv_fp4_e2m1*>(permuted_output_ptr),
      reinterpret_cast<uint8_t const*>(input_sf_ptr), reinterpret_cast<uint8_t*>(permuted_sf_ptr),
      reinterpret_cast<int32_t const*>(tile_idx_to_mn_limit_ptr),
      reinterpret_cast<int32_t const*>(permuted_idx_to_expanded_idx_ptr),
      reinterpret_cast<int32_t const*>(num_non_exiting_tiles_ptr), max_num_permuted_tokens,
      hidden_size, top_k, tile_size, enable_pdl, stream);
}
#endif

// ============================ moeUnpermute bindings ============================

void moe_unpermute_fp16_float_scale(int64_t permuted_input_ptr, int64_t output_ptr,
                                    int64_t expanded_idx_to_permuted_idx_ptr,
                                    int64_t topk_scales_ptr, int32_t num_tokens,
                                    int32_t hidden_size, int32_t top_k, bool input_is_expanded,
                                    bool enable_pdl, int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moeUnpermute<half, float>(reinterpret_cast<half const*>(permuted_input_ptr),
                            reinterpret_cast<half*>(output_ptr),
                            reinterpret_cast<int32_t const*>(expanded_idx_to_permuted_idx_ptr),
                            reinterpret_cast<float const*>(topk_scales_ptr), num_tokens,
                            hidden_size, top_k, input_is_expanded, enable_pdl, stream);
}

void moe_unpermute_fp16_half_scale(int64_t permuted_input_ptr, int64_t output_ptr,
                                   int64_t expanded_idx_to_permuted_idx_ptr,
                                   int64_t topk_scales_ptr, int32_t num_tokens, int32_t hidden_size,
                                   int32_t top_k, bool input_is_expanded, bool enable_pdl,
                                   int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moeUnpermute<half, half>(reinterpret_cast<half const*>(permuted_input_ptr),
                           reinterpret_cast<half*>(output_ptr),
                           reinterpret_cast<int32_t const*>(expanded_idx_to_permuted_idx_ptr),
                           reinterpret_cast<half const*>(topk_scales_ptr), num_tokens, hidden_size,
                           top_k, input_is_expanded, enable_pdl, stream);
}

#ifdef ENABLE_BF16
void moe_unpermute_bf16_float_scale(int64_t permuted_input_ptr, int64_t output_ptr,
                                    int64_t expanded_idx_to_permuted_idx_ptr,
                                    int64_t topk_scales_ptr, int32_t num_tokens,
                                    int32_t hidden_size, int32_t top_k, bool input_is_expanded,
                                    bool enable_pdl, int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moeUnpermute<__nv_bfloat16, float>(
      reinterpret_cast<__nv_bfloat16 const*>(permuted_input_ptr),
      reinterpret_cast<__nv_bfloat16*>(output_ptr),
      reinterpret_cast<int32_t const*>(expanded_idx_to_permuted_idx_ptr),
      reinterpret_cast<float const*>(topk_scales_ptr), num_tokens, hidden_size, top_k,
      input_is_expanded, enable_pdl, stream);
}

void moe_unpermute_bf16_bf16_scale(int64_t permuted_input_ptr, int64_t output_ptr,
                                   int64_t expanded_idx_to_permuted_idx_ptr,
                                   int64_t topk_scales_ptr, int32_t num_tokens, int32_t hidden_size,
                                   int32_t top_k, bool input_is_expanded, bool enable_pdl,
                                   int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moeUnpermute<__nv_bfloat16, __nv_bfloat16>(
      reinterpret_cast<__nv_bfloat16 const*>(permuted_input_ptr),
      reinterpret_cast<__nv_bfloat16*>(output_ptr),
      reinterpret_cast<int32_t const*>(expanded_idx_to_permuted_idx_ptr),
      reinterpret_cast<__nv_bfloat16 const*>(topk_scales_ptr), num_tokens, hidden_size, top_k,
      input_is_expanded, enable_pdl, stream);
}
#endif

// ============================ moeOutputMemset bindings ============================

void moe_output_memset_fp16(int64_t input_ptr, int64_t tile_idx_to_mn_limit_ptr,
                            int64_t expanded_idx_to_permuted_idx_ptr,
                            int64_t permuted_idx_to_expanded_idx_ptr,
                            int64_t num_non_exiting_tiles_ptr, int32_t max_num_permuted_tokens,
                            int32_t hidden_size, int32_t top_k, int32_t tile_size,
                            bool enable_pdl) {
  moeOutputMemset<half>(reinterpret_cast<half*>(input_ptr),
                        reinterpret_cast<int32_t const*>(tile_idx_to_mn_limit_ptr),
                        reinterpret_cast<int32_t const*>(expanded_idx_to_permuted_idx_ptr),
                        reinterpret_cast<int32_t const*>(permuted_idx_to_expanded_idx_ptr),
                        reinterpret_cast<int32_t const*>(num_non_exiting_tiles_ptr),
                        max_num_permuted_tokens, hidden_size, top_k, tile_size, enable_pdl,
                        get_current_stream());
}

#ifdef ENABLE_BF16
void moe_output_memset_bf16(int64_t input_ptr, int64_t tile_idx_to_mn_limit_ptr,
                            int64_t expanded_idx_to_permuted_idx_ptr,
                            int64_t permuted_idx_to_expanded_idx_ptr,
                            int64_t num_non_exiting_tiles_ptr, int32_t max_num_permuted_tokens,
                            int32_t hidden_size, int32_t top_k, int32_t tile_size,
                            bool enable_pdl) {
  moeOutputMemset<__nv_bfloat16>(reinterpret_cast<__nv_bfloat16*>(input_ptr),
                                 reinterpret_cast<int32_t const*>(tile_idx_to_mn_limit_ptr),
                                 reinterpret_cast<int32_t const*>(expanded_idx_to_permuted_idx_ptr),
                                 reinterpret_cast<int32_t const*>(permuted_idx_to_expanded_idx_ptr),
                                 reinterpret_cast<int32_t const*>(num_non_exiting_tiles_ptr),
                                 max_num_permuted_tokens, hidden_size, top_k, tile_size, enable_pdl,
                                 get_current_stream());
}
#endif

// ============================ moeOutputMemsetInplace (dense Path A) bindings
// ============================
//
// Dense-only port of TRT-LLM's `moe_output_memset_inplace` Path A
// (cuteDslMoeUtilsOp.cpp:moe_output_memset_inplace at the
// `!enable_alltoall || ep_size <= top_k` branch — just cudaMemsetAsync).
//
// This entry point exposes only Path A. Current callers of the
// monolithic CuteDSL MoE API handle all-to-all outside this function,
// so TRT-LLM's internal-alltoall Path B (the sparse `moeOutputMemset`
// kernel) is not part of this API. The existing sparse moeOutputMemset
// bindings above remain available if a future internal-alltoall
// integration needs them.
//
// The signature accepts an explicit `cuda_stream_ptr` (PyTorch's current
// CUDA stream). `get_current_stream()` here resolves through
// `TVMFFIEnvGetStream`, which does NOT track PyTorch's
// `torch.cuda.stream(...)` context — so without the explicit pointer
// the memset would queue on TVM's env stream and would not overlap
// aux-stream memset with surrounding GEMM work. Mirrors the
// `moe_sort`/`flashinfer_moe_sort` pattern in this file (the binding
// resolves to `cuda_stream_ptr != 0 ? <ptr> : get_current_stream()`).

void moe_output_memset_inplace_fp16(int64_t input_ptr, int64_t num_tokens, int64_t hidden_size,
                                    // Explicit PyTorch stream; 0 falls back to TVM FFI env.
                                    int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  cudaMemsetAsync(reinterpret_cast<void*>(input_ptr), 0x0,
                  sizeof(half) * static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size),
                  stream);
}

#ifdef ENABLE_BF16
void moe_output_memset_inplace_bf16(int64_t input_ptr, int64_t num_tokens, int64_t hidden_size,
                                    // Explicit PyTorch stream; 0 falls back to TVM FFI env.
                                    int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  cudaMemsetAsync(
      reinterpret_cast<void*>(input_ptr), 0x0,
      sizeof(__nv_bfloat16) * static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size),
      stream);
}
#endif

// ============================ moeActivation bindings ============================

void moe_activation_fp16(int64_t input_ptr, int64_t output_ptr, int64_t tile_idx_to_mn_limit_ptr,
                         int64_t num_non_exiting_tiles_ptr, int32_t activation_type,
                         int32_t max_num_permuted_tokens, int32_t interm_size, int32_t tile_size,
                         bool enable_pdl, int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moeActivation<half>(reinterpret_cast<half const*>(input_ptr), reinterpret_cast<half*>(output_ptr),
                      reinterpret_cast<int32_t const*>(tile_idx_to_mn_limit_ptr),
                      reinterpret_cast<int32_t const*>(num_non_exiting_tiles_ptr),
                      static_cast<MoeActivationType>(activation_type), max_num_permuted_tokens,
                      interm_size, tile_size, enable_pdl, stream);
}

#ifdef ENABLE_BF16
void moe_activation_bf16(int64_t input_ptr, int64_t output_ptr, int64_t tile_idx_to_mn_limit_ptr,
                         int64_t num_non_exiting_tiles_ptr, int32_t activation_type,
                         int32_t max_num_permuted_tokens, int32_t interm_size, int32_t tile_size,
                         bool enable_pdl, int64_t cuda_stream_ptr) {
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moeActivation<__nv_bfloat16>(reinterpret_cast<__nv_bfloat16 const*>(input_ptr),
                               reinterpret_cast<__nv_bfloat16*>(output_ptr),
                               reinterpret_cast<int32_t const*>(tile_idx_to_mn_limit_ptr),
                               reinterpret_cast<int32_t const*>(num_non_exiting_tiles_ptr),
                               static_cast<MoeActivationType>(activation_type),
                               max_num_permuted_tokens, interm_size, tile_size, enable_pdl, stream);
}
#endif

// ============================ TVM FFI Registration ============================

TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_permute_fp16, moe_permute_fp16);
#ifdef ENABLE_BF16
TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_permute_bf16, moe_permute_bf16);
#endif
#ifdef ENABLE_FP8
TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_permute_fp8, moe_permute_fp8);
#endif
#ifdef ENABLE_FP4
TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_permute_fp4, moe_permute_fp4);
#endif

TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_unpermute_fp16_float_scale,
                              moe_unpermute_fp16_float_scale);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_unpermute_fp16_half_scale,
                              moe_unpermute_fp16_half_scale);
#ifdef ENABLE_BF16
TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_unpermute_bf16_float_scale,
                              moe_unpermute_bf16_float_scale);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_unpermute_bf16_bf16_scale,
                              moe_unpermute_bf16_bf16_scale);
#endif

TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_output_memset_fp16, moe_output_memset_fp16);
#ifdef ENABLE_BF16
TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_output_memset_bf16, moe_output_memset_bf16);
#endif

TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_output_memset_inplace_fp16,
                              moe_output_memset_inplace_fp16);
#ifdef ENABLE_BF16
TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_output_memset_inplace_bf16,
                              moe_output_memset_inplace_bf16);
#endif

TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_activation_fp16, moe_activation_fp16);
#ifdef ENABLE_BF16
TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_activation_bf16, moe_activation_bf16);
#endif

// ============================ moeSort bindings ============================
// moe_sort - Sort tokens by expert assignment and generate mapping tensors
// This uses DeepSeekV3 routing method with pre-computed expert selections
//
// Returns via output pointers:
// - tile_idx_to_expert_idx: [max_num_tiles], mapping from tile to local expert index
// - tile_idx_to_mn_limit: [max_num_tiles], M/N limit for each tile
// - expanded_idx_to_permuted_idx: [num_tokens, top_k], mapping from expanded to permuted index
// - permuted_idx_to_expanded_idx: [max_num_permuted_tokens], mapping from permuted to expanded
// - total_num_padded_tokens: [1], total number of padded tokens
// - num_non_exiting_tiles: [1], number of non-exiting tiles

// Batch size from which the cooperative routing kernel switches to contiguous
// per-CTA route windows (see DataBase::mUseContiguousRouteWindows). The gather
// locality it buys only pays off once a grouped-GEMM tile's slice of the
// activation tensor outgrows the uTLB: measured on B200 it is neutral at or
// below 32K tokens, roughly break-even at 64K, and worth 1.15-1.17x end to end
// on the fused MoE pipeline at 128K.
static constexpr int32_t kContiguousRouteWindowMinTokens = 65536;

void moe_sort(
    // Inputs
    int64_t token_selected_experts_ptr,  // [num_tokens, top_k], int32
    int64_t token_final_scales_ptr,      // [num_tokens, top_k], float32 or bf16
    int32_t num_tokens, int32_t num_experts, int32_t top_k, int32_t local_expert_offset,
    int32_t num_local_experts, int32_t tile_tokens_dim, bool use_pdl,
    // Outputs (pre-allocated buffers)
    int64_t tile_idx_to_expert_idx_ptr, int64_t tile_idx_to_mn_limit_ptr,
    int64_t expanded_idx_to_permuted_idx_ptr, int64_t permuted_idx_to_expanded_idx_ptr,
    int64_t total_num_padded_tokens_ptr, int64_t num_non_exiting_tiles_ptr,
    // Optional: expert counts buffer for the cooperative and multi-kernel routing paths
    // Should be size 2 * num_experts, int32
    int64_t expert_counts_ptr,
    // Optional: explicit CUDA stream pointer for CUDA graph compatibility
    // If 0, uses TVM FFI's current stream
    int64_t cuda_stream_ptr, ffi::Optional<int64_t> padding) {
  // Set up the routing data structure
  moe::dev::routing::routingDeepSeek::Data routingData;

  // Configure dtypes
  routingData.mDtypeOutput = batchedGemm::trtllm::gen::Dtype::Bfloat16;
  routingData.mUsePdl = use_pdl;
  routingData.mFillExpandedIdxPadding = padding.has_value();
  if (padding.has_value()) {
    auto const value = padding.value();
    TVM_FFI_ICHECK(value >= std::numeric_limits<int32_t>::min() &&
                   value <= std::numeric_limits<int32_t>::max())
        << "padding must fit in int32";
    routingData.mExpandedIdxPadding = static_cast<int32_t>(value);
  }
  routingData.mUseContiguousRouteWindows = num_tokens >= kContiguousRouteWindowMinTokens;

  // Input tensors (pre-computed expert selections)
  routingData.mPtrTopKIds = reinterpret_cast<int32_t*>(token_selected_experts_ptr);
  routingData.mPtrTopKWeights = reinterpret_cast<void*>(token_final_scales_ptr);
  routingData.mPtrScores = nullptr;       // Not using routing logits
  routingData.mPtrRoutingBias = nullptr;  // Not using bias

  // Output tensors
  routingData.mPtrCtaIdxXyToBatchIdx = reinterpret_cast<int32_t*>(tile_idx_to_expert_idx_ptr);
  routingData.mPtrCtaIdxXyToMnLimit = reinterpret_cast<int32_t*>(tile_idx_to_mn_limit_ptr);
  routingData.mPtrExpandedIdxToPermutedIdx =
      reinterpret_cast<int32_t*>(expanded_idx_to_permuted_idx_ptr);
  routingData.mPtrPermutedIdxToExpandedIdx =
      reinterpret_cast<int32_t*>(permuted_idx_to_expanded_idx_ptr);
  routingData.mPtrPermutedIdxToTokenIdx = nullptr;
  routingData.mPtrPermutedIdxSize = reinterpret_cast<int32_t*>(total_num_padded_tokens_ptr);
  routingData.mPtrNumNonExitingCtas = reinterpret_cast<int32_t*>(num_non_exiting_tiles_ptr);

  // Not using packed format since we have explicit TopK IDs
  routingData.mPtrTopKPacked = nullptr;

  // Expert counts buffer: required by the cooperative and multi-kernel routing paths;
  // 0 (nullptr) when the caller's token count takes neither path.
  routingData.mPtrExpertCounts = reinterpret_cast<int32_t*>(expert_counts_ptr);

  // Metadata
  routingData.mNumTokens = num_tokens;
  routingData.mNumExperts = num_experts;
  routingData.mTopK = top_k;
  routingData.mPaddingLog2 = computeLog2(tile_tokens_dim);
  routingData.mTileTokensDim = tile_tokens_dim;
  routingData.mLocalExpertsStartIdx = local_expert_offset;
  routingData.mLocalExpertsStrideLog2 = 0;
  routingData.mNumLocalExperts = num_local_experts;

  // Fused shared expert fields — unused in cute DSL moe_sort path, but must be zero-initialized
  // because the routing kernel reads mNumFusedSharedExperts unconditionally (adds it to numExperts
  // and topK at lines 576-577 of trtllm_fused_moe_routing_deepseek.cu).
  routingData.mNumFusedSharedExperts = 0;
  routingData.mSharedExpertTokenOffset = 0;
  routingData.mSharedExpertNumTokens = 0;
  routingData.mTotalExpertsPerToken = top_k;

  // DeepSeekV3 specific parameters
  // For moe_sort, we use n_group=1, topk_group=1 since experts are already selected
  routingData.mNumExpertGroups = 1;
  routingData.mNumLimitedGroups = 1;
  routingData.mRouteScale = 1.0f;
  routingData.mSumEpsilon = 1e-20f;
  routingData.mUseRoutingSoftmax = false;

  // Run the routing kernel
  // Use explicit stream if provided (for CUDA graph compatibility), otherwise fall back to TVM FFI
  // stream
  cudaStream_t stream =
      cuda_stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream_ptr) : get_current_stream();
  moe::dev::routing::routingDeepSeek::run(routingData, stream);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_sort, moe_sort);

// Renormalized top-k and the padded expanded-token map consumed by Colonels.
// The ordinary TRT-LLM finalizer uses a different inverse map.
void moe_sort_from_logits(TensorView logits, TensorView weights, TensorView packed,
                          ffi::Optional<TensorView> ids, TensorView histogram, TensorView sorted,
                          TensorView experts, TensorView limits, TensorView padded_count,
                          TensorView tile_count, int64_t tile_size, int64_t stream_ptr,
                          ffi::Optional<TensorView> routing_bias, double route_scale,
                          ffi::Optional<bool> enable_pdl) {
  using namespace moe::dev::routing;
  using Dtype = batchedGemm::trtllm::gen::Dtype;
  CHECK_INPUT(logits);
  CHECK_INPUT(weights);
  TVM_FFI_ICHECK_EQ(logits.ndim(), 2);
  TVM_FFI_ICHECK_EQ(weights.ndim(), 2);
  TVM_FFI_ICHECK(logits.dtype() == dl_bfloat16 || logits.dtype() == dl_float32);
  TVM_FFI_ICHECK_EQ(weights.dtype(), dl_bfloat16);
  TVM_FFI_ICHECK_EQ(weights.device().device_id, logits.device().device_id);
  for (auto buffer : {packed, histogram, sorted, experts, limits, padded_count, tile_count}) {
    CHECK_INPUT(buffer);
    TVM_FFI_ICHECK_EQ(buffer.dtype(), dl_int32);
    TVM_FFI_ICHECK_EQ(buffer.device().device_id, logits.device().device_id);
  }
  auto const m = logits.size(0), e = logits.size(1), k = weights.size(1);
  TVM_FFI_ICHECK(m > 0 && m <= INT32_MAX && e > 0 && e <= 2048);
  TVM_FFI_ICHECK(k > 0 && k <= 32 && k <= e && weights.size(0) == m);
  TVM_FFI_ICHECK(tile_size > 0 && tile_size <= 256 && (tile_size & (tile_size - 1)) == 0);
  auto const tiles = std::min(m * k, (m * k + (tile_size - 1) * e) / tile_size);
  TVM_FFI_ICHECK_LE(tiles * tile_size, INT32_MAX);
  TVM_FFI_ICHECK_GE(sorted.numel(), tiles * tile_size);
  TVM_FFI_ICHECK_GE(experts.numel(), tiles);
  TVM_FFI_ICHECK_GE(limits.numel(), tiles);
  TVM_FFI_ICHECK_GE(packed.numel(), m * k);
  TVM_FFI_ICHECK_GE(histogram.numel(), std::max<int64_t>(512, 2 * e));
  TVM_FFI_ICHECK_EQ(padded_count.numel(), 1);
  TVM_FFI_ICHECK_EQ(tile_count.numel(), 1);

  routingCustom::Data data{};
  data.mDtypeInput = logits.dtype() == dl_float32 ? Dtype::Fp32 : Dtype::Bfloat16;
  data.mDtypeOutput = Dtype::Bfloat16;
  if (routing_bias.has_value()) {
    // Single-group DeepSeekV3 ranks with the bias but weights the unbiased sigmoid.
    auto bias = routing_bias.value();
    CHECK_INPUT(bias);
    TVM_FFI_ICHECK_EQ(bias.device().device_id, logits.device().device_id);
    TVM_FFI_ICHECK_EQ(bias.ndim(), 1);
    TVM_FFI_ICHECK_EQ(bias.size(0), e);
    TVM_FFI_ICHECK(bias.dtype() == dl_bfloat16 || bias.dtype() == dl_float32);
    data.mPreprocessType = RoutingPreprocessType::SigmoidBias;
    data.mPostprocessType = RoutingPostprocessType::ScaledSumNormalize;
    data.mPtrRoutingBias = bias.data_ptr();
    data.mDtypeBias = bias.dtype() == dl_float32 ? Dtype::Fp32 : Dtype::Bfloat16;
    data.mRouteScale = route_scale;
    data.mSumEpsilon = 1e-20f;
  } else {
    data.mPreprocessType = RoutingPreprocessType::None;
    data.mPostprocessType = RoutingPostprocessType::Softmax;
  }
  if (ids.has_value()) {
    auto replay = ids.value();
    CHECK_INPUT(replay);
    TVM_FFI_ICHECK_EQ(replay.device().device_id, logits.device().device_id);
    TVM_FFI_ICHECK_EQ(replay.dtype(), dl_int16);
    TVM_FFI_ICHECK_EQ(replay.numel(), m * k);
    data.mPtrRoutingReplayOut = static_cast<int16_t*>(replay.data_ptr());
  }
  // Overlap the router prologue with the gate GEMM. Larger batches use a
  // multi-kernel routing pipeline where PDL can slow down prefill.
  data.mUsePdl = enable_pdl.value_or(m <= routingCustom::MaxNumTokensSingleClusterScores);
  data.mPtrScores = logits.data_ptr();
  data.mPtrTopKWeights = weights.data_ptr();
  data.mPtrTopKPacked = packed.data_ptr();
  data.mPtrExpertCounts = static_cast<int32_t*>(histogram.data_ptr());
  if (!ids.has_value()) {
    data.mPtrPermutedIdxToExpandedIdx = static_cast<int32_t*>(sorted.data_ptr());
    data.mFillExpandedIdxPadding = true;
    data.mExpandedIdxPadding = m * k;
  }
  data.mPtrCtaIdxXyToBatchIdx = static_cast<int32_t*>(experts.data_ptr());
  data.mPtrCtaIdxXyToMnLimit = static_cast<int32_t*>(limits.data_ptr());
  data.mPtrPermutedIdxSize = static_cast<int32_t*>(padded_count.data_ptr());
  data.mPtrNumNonExitingCtas = static_cast<int32_t*>(tile_count.data_ptr());
  data.mNumTokens = m;
  data.mNumExperts = data.mNumLocalExperts = e;
  data.mTopK = data.mTotalExpertsPerToken = k;
  data.mTileTokensDim = tile_size;
  data.mPaddingLog2 = computeLog2(tile_size);
  routingCustom::run(data, reinterpret_cast<cudaStream_t>(stream_ptr));
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(flashinfer_moe_sort_from_logits, moe_sort_from_logits);
