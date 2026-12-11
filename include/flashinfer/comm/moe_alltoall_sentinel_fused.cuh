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

// Fused direct-land NVFP4 sentinel dispatch + cooperative multi-CTA routing and
// fused permuted MoE finalize + sentinel BF16 combine kernels.
//
// Builds on flashinfer/comm/moe_alltoall_sentinel.cuh and shares its round state
// (epoch, recv_source_mask, topk_target_ranks, ids/weights/combine landing layout).

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "flashinfer/comm/moe_alltoall_sentinel.cuh"

namespace flashinfer {
namespace moe_alltoall_sentinel {

// Direct-land NVFP4 payload sentinel: canonicalize_fp4x8 rewrites every -0 nibble (0x8)
// to +0 (0x0), so 0x88888888u never occurs in canonical NVFP4 data and requires no wire XOR.
constexpr uint32_t kFusedNvfp4DataSentinel = 0x88888888u;

// Cooperative multi-CTA routing limits and scratch layout (int32 words, zero-initialized once).
constexpr int kFusedMaxLocalExperts = 128;
constexpr int kFusedScratchCountOffset = 0;    // [128] atomic per-local-expert counts
constexpr int kFusedScratchDoneOffset = 128;   // [1]   finished-counting CTA counter
constexpr int kFusedScratchReadyOffset = 129;  // [1]   published epoch + 1 tag
constexpr int kFusedScratchOffOffset = 160;    // [128] per-local-expert starting permuted row
constexpr int kFusedScratchWords = 320;

struct FusedDispatchParams {
  // Sentinel workspace slices (ids, weights, round state, routing tables).
  uint8_t* fi_ws0;
  int64_t fi_stride;
  int64_t ids_offset;
  int64_t ids_set_bytes;
  int64_t weights_offset;
  int32_t* round_state;
  uint64_t* recv_source_mask;
  int32_t* topk_target_ranks;
  // Direct-land NVFP4 payload + scale MNNVL workspace (rotated buffer slice).
  uint8_t* fr_ws0;
  int64_t fr_stride;
  int64_t pay_offset;
  int64_t scale_offset;
  // Local token inputs.
  uint8_t const* hs;
  uint8_t const* hs_scale;
  int32_t const* ids_in;
  uint32_t const* w_in;
  // Receive metadata outputs & per-token re-arm mask for buffer close.
  int32_t* recv_ids;
  uint32_t* recv_w;
  uint64_t* rearm_mask;
  // Cooperative routing scratch [kFusedScratchWords] and optional precomputed routing outputs.
  int32_t* scratch;
  int32_t* s_total;
  int32_t* s_e2p;
  int32_t* s_p2t;
  uint32_t* s_w;
  int32_t* s_ntpe;
  int32_t* s_cta_batch;
  int32_t* s_cta_mn;
  int32_t* s_nne;
  int64_t s_p2t_cap;
  int64_t s_cta_cap;
  int has_slot;
  int tile_log2;
  int p2_expanded;
  int route_ctas;   // R >= 1 (must divide ep_size)
  int32_t* s_list;  // [2 * ep_size * T * top_k], partitioned into R disjoint slices
  int ep_size;
  int ep_rank;
  int T;
  int n_local_tokens;
  int num_experts;
  int experts_per_rank;
  int local_offset;
  int num_local;
  int32_t invalid_id;
  int payload_vectors;
  int scale_vectors;
  int payload_row_bytes;
  int scale_row_bytes;
  int blocks_per_token;
  int64_t timeout_cycles;
};

struct FusedDispatchCloseParams {
  uint8_t* fi_ws0;
  int64_t fi_stride;
  int64_t ids_offset;
  int64_t ids_set_bytes;
  int32_t* round_state;
  uint8_t* fr_ws0;
  int64_t fr_stride;
  int64_t pay_offset;
  int64_t scale_offset;
  uint64_t const* rearm_mask;
  int ep_size;
  int ep_rank;
  int T;
  int payload_vectors;
  int scale_vectors;
  int payload_row_bytes;
  int scale_row_bytes;
};

struct FusedFinalizeCombineParams {
  // Permuted GEMM2 outputs and routing metadata.
  uint8_t const* rows;
  int64_t row_stride_bytes;
  void const* weights;
  int weights_fp32;
  int32_t const* idx;
  // Combine input buffer (holds this rank's finalized partial rows) and workspace.
  uint8_t* own_out;
  uint8_t* ws0;
  int64_t ws_stride;
  int64_t combine_offset;
  uint64_t* recv_source_mask;
  int32_t* counters;  // [>= T], zero between launches
  // Final output and optional BF16 residual folded in before rounding.
  uint8_t* output;
  uint8_t const* residual;
  int64_t residual_stride_bytes;
  // Sentinel combine landing and routing metadata for this rank.
  uint8_t* my_combine_landing;
  int32_t const* topk_target_ranks;
  int32_t* round_state;
  int ep_size;
  int ep_rank;
  int T;
  int local_num_tokens;
  int H;
  int topk;
  int blocks_per_token;
  int64_t timeout_cycles;
};

// Defined in csrc/nvlink_one_sided_fused_dispatch_finalize.cu.
void moe_a2a_sentinel_fused_dispatch_launch(FusedDispatchParams const& params, int top_k,
                                            int threads, bool enable_pdl, cudaStream_t stream);
void moe_a2a_sentinel_fused_dispatch_close_launch(FusedDispatchCloseParams const& params, int top_k,
                                                  int threads, bool rearm_only, bool enable_pdl,
                                                  cudaStream_t stream);
void moe_a2a_sentinel_fused_finalize_combine_launch(FusedFinalizeCombineParams const& params,
                                                    int source_lanes, bool enable_pdl,
                                                    cudaStream_t stream);

}  // namespace moe_alltoall_sentinel
}  // namespace flashinfer
