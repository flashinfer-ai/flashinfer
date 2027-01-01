/*
 * Copyright (c) 2026 by FlashInfer team.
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
#include <algorithm>
#include <cstdint>
#include <cub/block/block_scan.cuh>
#include <type_traits>

#include "flashinfer/trtllm/fused_moe/runner.h"
#include "tvm_ffi_utils.h"

namespace flashinfer::trtllm_gen_routing {

namespace btg = batchedGemm::trtllm::gen;
namespace Routing = tensorrt_llm::kernels::trtllmgen_moe::Routing;
using RoutingMethodType = Routing::RoutingMethodType;
using tvm::ffi::Optional;
using tvm::ffi::TensorView;

// Unpack global expert IDs from the permuted slot map directly into the
// runner's topk_packed scratch buffer. Non-local assignments stay -1.
__global__ void unpackExpertIds(int const* __restrict__ slots, int const* __restrict__ experts,
                                int* __restrict__ ids, int routes, int tile_shift, int offset) {
  int const i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < routes) {
    int const slot = slots[i];
    ids[i] = slot < 0 ? -1 : experts[slot >> tile_shift] + offset;
  }
}

// Each active expert owns a contiguous run of tiles in cta_idx_xy_to_batch_idx.
// Rank its routes in flattened token-major (then top-k) order without changing
// tile boundaries, tile counts, or inter-expert padding.
template <int ExpertsPerBlock>
__global__ void orderExpertSlots(int const* __restrict__ ids, int const* __restrict__ experts,
                                 int const* __restrict__ num_tiles_ptr, int* __restrict__ slots,
                                 int* __restrict__ tokens, int routes, int top_k,
                                 int num_local_experts, int tile_shift, int offset) {
  static_assert(ExpertsPerBlock == 1 || ExpertsPerBlock == 4);
  int const expert_base = static_cast<int>(blockIdx.x) * ExpertsPerBlock;
  int const num_tiles = *num_tiles_ptr;

  int base[ExpertsPerBlock];
  bool any_active = false;
#pragma unroll
  for (int k = 0; k < ExpertsPerBlock; ++k) {
    int const expert = expert_base + k;
    if (expert >= num_local_experts) {
      base[k] = -1;
      continue;
    }
    int first = 0;
    int last = num_tiles;
    while (first < last) {
      int const mid = (first + last) >> 1;
      if (experts[mid] < expert) {
        first = mid + 1;
      } else {
        last = mid;
      }
    }
    if (first < num_tiles && experts[first] == expert) {
      base[k] = first << tile_shift;
      any_active = true;
    } else {
      base[k] = -1;
    }
  }
  if (!any_active) return;

  constexpr int kBlockSize = 256;
  constexpr int kItems = 16;
  // Each chunk spans at most kBlockSize * kItems = 4096 routes (< 2^16), so four
  // independent 16-bit prefix sums pack without carry into one uint64_t scan.
  using ScanType = std::conditional_t<ExpertsPerBlock == 1, int, uint64_t>;
  using Scan = cub::BlockScan<ScanType, kBlockSize>;
  __shared__ typename Scan::TempStorage temp;

  bool const aligned_ids = (reinterpret_cast<uintptr_t>(ids) & 15u) == 0;
  int const target_base = expert_base + offset;
  for (int chunk = 0; chunk < routes; chunk += kBlockSize * kItems) {
    int const start = chunk + static_cast<int>(threadIdx.x) * kItems;
    int vals[kItems];
    if (aligned_ids && start + kItems <= routes) {
#pragma unroll
      for (int j = 0; j < kItems; j += 4) {
        int4 const v = *reinterpret_cast<int4 const*>(ids + start + j);
        vals[j] = v.x;
        vals[j + 1] = v.y;
        vals[j + 2] = v.z;
        vals[j + 3] = v.w;
      }
    } else {
#pragma unroll
      for (int j = 0; j < kItems; ++j) {
        vals[j] = (start + j < routes) ? ids[start + j] : -1;
      }
    }

    unsigned masks[ExpertsPerBlock] = {};
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      if constexpr (ExpertsPerBlock == 1) {
        if (vals[j] == target_base) masks[0] |= 1u << j;
      } else {
        unsigned const rel = static_cast<unsigned>(vals[j] - target_base);
        if (rel < static_cast<unsigned>(ExpertsPerBlock)) {
          masks[rel] |= 1u << j;
        }
      }
    }

    ScanType thread_count = 0;
#pragma unroll
    for (int k = 0; k < ExpertsPerBlock; ++k) {
      if constexpr (ExpertsPerBlock == 1) {
        thread_count = __popc(masks[0]);
      } else {
        thread_count |= static_cast<uint64_t>(__popc(masks[k])) << (16 * k);
      }
    }

    ScanType block_rank = 0;
    ScanType block_total = 0;
    Scan(temp).ExclusiveSum(thread_count, block_rank, block_total);

#pragma unroll
    for (int k = 0; k < ExpertsPerBlock; ++k) {
      if (base[k] < 0) continue;
      int rank = (ExpertsPerBlock == 1) ? static_cast<int>(block_rank)
                                        : static_cast<int>((block_rank >> (16 * k)) & 0xFFFFu);
      int const count = (ExpertsPerBlock == 1)
                            ? static_cast<int>(block_total)
                            : static_cast<int>((block_total >> (16 * k)) & 0xFFFFu);
      unsigned mask = masks[k];
      while (mask) {
        int const i = start + __ffs(mask) - 1;
        int const dst = base[k] + rank;
        slots[i] = dst;
        tokens[dst] = i / top_k;
        ++rank;
        mask &= mask - 1;
      }
      base[k] += count;
    }
    __syncthreads();
  }
}

/*!
 * \brief Standalone TVM-FFI entry point for the trtllm-gen MoE routing stage.
 *
 * Runs the same Routing::Runner dispatcher that the fused MoE launchers invoke
 * before their GEMMs, but surfaces the routing outputs to the caller instead of
 * feeding them into a GEMM workspace. All output tensors are caller-allocated;
 * see flashinfer/fused_moe/trtllm_gen_routing.py for the expected shapes.
 *
 *   routing_logits              : [num_tokens, num_experts] float32 or bfloat16
 *   routing_bias                : [num_experts] float32 or bfloat16 (optional)
 *   topk_packed                 : [num_tokens, top_k + num_fused_shared_experts] int32
 * (scratch/out) Used as PackedScoreIdx pipeline scratch during routing, then overwritten in-place
 * with unpacked global expert IDs (-1 for experts outside the local shard). topk_weights :
 * [num_tokens, top_k + num_fused_shared_experts] bfloat16 (output) expert_count_histogram      :
 * [>= max(2 * total_num_experts, 512)] int32 (scratch/output) total_num_padded_tokens     : [1]
 * int32 (output) expanded_idx_to_permuted_idx: [num_tokens, top_k + num_fused_shared_experts] int32
 * (output) permuted_idx_to_token_idx   : [>= max_num_padded_tokens] int32 (output)
 *   cta_idx_xy_to_batch_idx     : [>= max_num_ctas] int32 (output)
 *   cta_idx_xy_to_mn_limit      : [>= max_num_ctas] int32 (output)
 *   num_non_exiting_ctas        : [1] int32 (output)
 *
 * When deterministic is true, per-expert slot indices in
 * expanded_idx_to_permuted_idx and permuted_idx_to_token_idx are assigned in
 * deterministic token-major (then top-k) order without changing expert
 * selection or tile padding.
 *
 * The expert-weight output dtype is always bfloat16: Routing::Runner hard-codes
 * mDtypeOutput = Bfloat16 for every routing method (see
 * csrc/fused_moe/trtllm_backend/trtllm_fused_moe_routing_runner.cu).
 */
void trtllm_gen_routing(TensorView routing_logits, Optional<TensorView> routing_bias,
                        TensorView topk_packed, TensorView topk_weights,
                        TensorView expert_count_histogram, TensorView total_num_padded_tokens,
                        TensorView expanded_idx_to_permuted_idx,
                        TensorView permuted_idx_to_token_idx, TensorView cta_idx_xy_to_batch_idx,
                        TensorView cta_idx_xy_to_mn_limit, TensorView num_non_exiting_ctas,
                        int64_t top_k, int64_t num_fused_shared_experts, int64_t n_group,
                        int64_t topk_group, int64_t local_expert_offset, int64_t local_num_experts,
                        double routed_scaling_factor, int64_t tile_tokens_dim,
                        int64_t routing_method_type, bool norm_topk_prob, bool enable_pdl,
                        bool deterministic) {
  CHECK_INPUT(routing_logits);
  CHECK_DIM(2, routing_logits);
  TVM_FFI_ICHECK(routing_logits.dtype() == dl_float32 || routing_logits.dtype() == dl_bfloat16)
      << "routing_logits must be float32 or bfloat16";

  int64_t const num_tokens = routing_logits.sizes()[0];
  int64_t const num_experts = routing_logits.sizes()[1];
  int64_t const total_experts_per_token = top_k + num_fused_shared_experts;
  int64_t const total_num_experts = num_experts + num_fused_shared_experts;

  TVM_FFI_ICHECK(num_tokens >= 1) << "num_tokens must be >= 1";
  TVM_FFI_ICHECK(top_k >= 1 && top_k <= num_experts) << "top_k must be between 1 and num_experts";
  TVM_FFI_ICHECK(num_fused_shared_experts >= 0) << "num_fused_shared_experts must be non-negative";
  TVM_FFI_ICHECK(local_num_experts >= 1 && local_num_experts <= num_experts)
      << "local_num_experts must be between 1 and num_experts";
  TVM_FFI_ICHECK(local_expert_offset >= 0 && local_expert_offset + local_num_experts <= num_experts)
      << "expert offset and count must be within valid range";
  TVM_FFI_ICHECK(tile_tokens_dim >= 1 && (tile_tokens_dim & (tile_tokens_dim - 1)) == 0)
      << "tile_tokens_dim must be a positive power of two, got " << tile_tokens_dim;
  TVM_FFI_ICHECK(routing_method_type >= 0 &&
                 routing_method_type <= static_cast<int64_t>(RoutingMethodType::LogitBiasSigmoid) &&
                 routing_method_type != static_cast<int64_t>(RoutingMethodType::Unspecified))
      << "invalid routing_method_type " << routing_method_type;

  // Expert-group validation. This is a public FFI entry point, so mirror the
  // checks FusedMoeLauncher::check_routing() applies before it reaches the same
  // Routing::Runner dispatcher (csrc/trtllm_fused_moe_kernel_launcher.cu). The
  // dispatcher itself only guards top_k <= 22 and topk_group <= 4, so without
  // these a bad group combination is a device-side fault rather than an error.
  if (static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::DeepSeekV3) {
    TVM_FFI_ICHECK(n_group != 0) << "n_group should not be zero for DeepSeekV3 routing";
    TVM_FFI_ICHECK(topk_group != 0) << "if n_group is given, topk_group must be given";
    TVM_FFI_ICHECK_EQ(num_experts % n_group, 0) << "num_experts must be divisible by n_group";
    // DeepSeekV3 routing supports top_k up to:
    // - 8  when num_experts <= 384 (NumKimiK2Experts)
    // - 22 when num_experts > 384 (NumNemotronExperts path)
    // Keep this in sync with LAUNCH_ROUTING_DEEPSEEK in trtllm_fused_moe_routing_deepseek.cu.
    constexpr int64_t kNumKimiK2Experts = 384;
    int64_t const max_supported_top_k = num_experts <= kNumKimiK2Experts ? 8 : 22;
    TVM_FFI_ICHECK(top_k <= max_supported_top_k)
        << "Current routing kernel (with groups) only supports top_k<=" << max_supported_top_k
        << " for num_experts=" << num_experts << ".";
    TVM_FFI_ICHECK(topk_group > 0 && topk_group <= 4)
        << "Current routing kernel (with groups) only supports 0 < topk_group <= 4.";
    TVM_FFI_ICHECK_LE(topk_group, n_group) << "n_group must not be smaller than topk_group.";
    TVM_FFI_ICHECK_LT(top_k, topk_group * num_experts / n_group)
        << "top_k must be less than total number of experts in selected groups";
  } else {
    TVM_FFI_ICHECK(n_group <= 1) << "Current routing kernel (no groups) only supports n_group <= 1";
    TVM_FFI_ICHECK(topk_group <= 1)
        << "Current routing kernel (no groups) only supports topk_group <= 1";
  }

  btg::Dtype const dtype_logits =
      routing_logits.dtype() == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;
  btg::Dtype dtype_bias = btg::Dtype::Bfloat16;
  void* routing_bias_ptr = nullptr;
  if (routing_bias.has_value()) {
    auto const& bias = routing_bias.value();
    CHECK_INPUT(bias);
    CHECK_DEVICE(bias, routing_logits);
    TVM_FFI_ICHECK(bias.dtype() == dl_float32 || bias.dtype() == dl_bfloat16)
        << "routing_bias must be float32 or bfloat16";
    TVM_FFI_ICHECK(bias.numel() == num_experts) << "routing_bias must have num_experts elements";
    dtype_bias = bias.dtype() == dl_float32 ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;
    routing_bias_ptr = const_cast<void*>(bias.data_ptr());
  }

  // Output buffer validation. Sizes mirror FusedMoeLauncher::prepare_routing_common().
  int32_t const max_num_ctas = Routing::getMaxNumCtasInBatchDim(num_tokens, total_experts_per_token,
                                                                total_num_experts, tile_tokens_dim);
  int32_t const max_num_padded_tokens = Routing::getMaxPermutedPaddedCount(
      num_tokens, total_experts_per_token, total_num_experts, tile_tokens_dim);
  int64_t const histogram_size = std::max<int64_t>(total_num_experts * 2, 256 * 2);

  auto check_i32_output = [&](TensorView const& t, char const* name, int64_t min_numel) {
    CHECK_INPUT_AND_TYPE(t, dl_int32);
    CHECK_DEVICE(t, routing_logits);
    TVM_FFI_ICHECK(t.numel() >= min_numel)
        << name << " must have at least " << min_numel << " elements, got " << t.numel();
  };
  check_i32_output(topk_packed, "topk_packed", num_tokens * total_experts_per_token);
  check_i32_output(expert_count_histogram, "expert_count_histogram", histogram_size);
  check_i32_output(total_num_padded_tokens, "total_num_padded_tokens", 1);
  check_i32_output(expanded_idx_to_permuted_idx, "expanded_idx_to_permuted_idx",
                   num_tokens * total_experts_per_token);
  check_i32_output(permuted_idx_to_token_idx, "permuted_idx_to_token_idx", max_num_padded_tokens);
  check_i32_output(cta_idx_xy_to_batch_idx, "cta_idx_xy_to_batch_idx", max_num_ctas);
  check_i32_output(cta_idx_xy_to_mn_limit, "cta_idx_xy_to_mn_limit", max_num_ctas);
  check_i32_output(num_non_exiting_ctas, "num_non_exiting_ctas", 1);

  CHECK_INPUT_AND_TYPE(topk_weights, dl_bfloat16);
  CHECK_DEVICE(topk_weights, routing_logits);
  TVM_FFI_ICHECK(topk_weights.numel() >= num_tokens * total_experts_per_token)
      << "topk_weights must have at least num_tokens * (top_k + num_fused_shared_experts) "
         "elements";

  auto stream = get_stream(routing_logits.device());
  Routing::Runner routing_runner(tile_tokens_dim);

  // FromLogits mode only: expert_ids == nullptr makes the dispatcher read
  // routing_logits. dtypeElt / useRoutingScalesOnInput / useDeepSeekFp8 /
  // numTokensPerExpert are unused by the routing dispatcher (they exist for
  // signature parity with the fused launcher) — pass benign values.
  routing_runner.run(
      const_cast<void*>(routing_logits.data_ptr()), routing_bias_ptr, num_tokens, num_experts,
      top_k, num_fused_shared_experts, n_group, topk_group, local_expert_offset, local_num_experts,
      static_cast<float>(routed_scaling_factor), static_cast<int32_t*>(topk_packed.data_ptr()),
      static_cast<int32_t*>(expert_count_histogram.data_ptr()),
      static_cast<int32_t*>(total_num_padded_tokens.data_ptr()),
      static_cast<int32_t*>(expanded_idx_to_permuted_idx.data_ptr()),
      /*permutedIdxToExpandedIdx=*/nullptr,
      static_cast<int32_t*>(permuted_idx_to_token_idx.data_ptr()),
      /*expertIds=*/nullptr, topk_weights.data_ptr(),
      /*numTokensPerExpert=*/nullptr, static_cast<int32_t*>(cta_idx_xy_to_batch_idx.data_ptr()),
      static_cast<int32_t*>(cta_idx_xy_to_mn_limit.data_ptr()),
      static_cast<int32_t*>(num_non_exiting_ctas.data_ptr()),
      /*dtypeElt=*/btg::Dtype::Bfloat16, dtype_bias,
      /*useRoutingScalesOnInput=*/false, /*useDeepSeekFp8=*/false,
      static_cast<RoutingMethodType>(routing_method_type), stream, dtype_logits, norm_topk_prob,
      /*routing_replay_out=*/nullptr, enable_pdl);

  auto* ids = static_cast<int*>(topk_packed.data_ptr());
  auto* slots = static_cast<int*>(expanded_idx_to_permuted_idx.data_ptr());
  auto* experts = static_cast<int*>(cta_idx_xy_to_batch_idx.data_ptr());
  int const routes = static_cast<int>(num_tokens * total_experts_per_token);
  int const shift = __builtin_ctzll(static_cast<unsigned long long>(tile_tokens_dim));
  unpackExpertIds<<<(routes + 255) / 256, 256, 0, stream>>>(slots, experts, ids, routes, shift,
                                                            static_cast<int>(local_expert_offset));
  if (deterministic) {
    int const num_local = static_cast<int>(local_num_experts + num_fused_shared_experts);
    auto* num_tiles = static_cast<int const*>(num_non_exiting_ctas.data_ptr());
    auto* tokens = static_cast<int*>(permuted_idx_to_token_idx.data_ptr());
    if (num_local >= 256) {
      orderExpertSlots<4><<<(num_local + 3) / 4, 256, 0, stream>>>(
          ids, experts, num_tiles, slots, tokens, routes, static_cast<int>(total_experts_per_token),
          num_local, shift, static_cast<int>(local_expert_offset));
    } else {
      orderExpertSlots<1><<<num_local, 256, 0, stream>>>(
          ids, experts, num_tiles, slots, tokens, routes, static_cast<int>(total_experts_per_token),
          num_local, shift, static_cast<int>(local_expert_offset));
    }
  }
  TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess) << "Failed to assemble routing maps";
}

}  // namespace flashinfer::trtllm_gen_routing

TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_gen_routing,
                              flashinfer::trtllm_gen_routing::trtllm_gen_routing);
