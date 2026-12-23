// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../kernels/cute_prefill/prefill_nvfp4.cuh"
#include "../kernels/dsv4_nvfp4/decode.cuh"
#include "../kernels/dsv4_nvfp4/grouped_attention.cuh"
#include "attention_params.cuh"
#include "attention_plan.h"
#include "merge.cuh"

namespace flashinfer::sparse_mla_sm120::nvfp4 {

template <int NUM_HEADS, int TOPK, int PAGE_SIZE, bool DUAL_CACHE>
cudaError_t launch_decode(const Dsv4Nvfp4AttentionParams& params,
                          const execution::ExecutionPlan& plan, cudaStream_t stream) {
  const auto& [q, cache, indices, mid_out, mid_lse, output, out_lse, topk_length, attn_sink,
               extra_cache, extra_indices, extra_topk_length, extra_topk, extra_page_size,
               extra_page_stride_bytes, num_tokens, sm_scale, page_size, page_stride_bytes,
               lse_scale, mega] = params;
  constexpr bool CAN_GROUP_HEADS = NUM_HEADS >= STREAMING_HEADS_PER_CTA;
  constexpr int GROUPED_H_BLOCKS =
      (NUM_HEADS + STREAMING_HEADS_PER_CTA - 1) / STREAMING_HEADS_PER_CTA;
  constexpr int UNGROUPED_H_BLOCKS = (NUM_HEADS + HPB - 1) / HPB;
  const bool use_grouped = plan.implementation == execution::Implementation::Dsv4Nvfp4GroupedDecode;
  const int chunks_per_block = plan.cpb;
  const int active_splits = plan.active_splits;
  const bool stage1_only = plan.merge == execution::Merge::Stage1;
  const bool write_direct = plan.merge == execution::Merge::Direct;
  if constexpr (CAN_GROUP_HEADS) {
    if (use_grouped) {
      constexpr size_t DYN_SMEM_BYTES = StreamingNVFP4Smem::SIZE;
      auto kernel = sparse_mla_streaming_dsv4_nvfp4_kernel<NUM_HEADS, TOPK, PAGE_SIZE, DUAL_CACHE>;
      if constexpr (NUM_HEADS == 64 && TOPK == 128 && PAGE_SIZE == execution::FixedPageSize &&
                    DUAL_CACHE) {
        // Overlap a second KV tile only when there is enough work per block.
        // Keep the planner's split boundaries, including short final tiles.
        if (extra_topk == 512 && extra_page_size == 64 && chunks_per_block >= 4 && !stage1_only &&
            !write_direct && !mega.positions && !mega.output) {
          kernel =
              sparse_mla_streaming_dsv4_nvfp4_kernel<NUM_HEADS, TOPK, PAGE_SIZE, DUAL_CACHE, true>;
        }
      }
      auto status =
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN_SMEM_BYTES);
      if (status != cudaSuccess) return status;
      kernel<<<dim3(num_tokens, GROUPED_H_BLOCKS, active_splits), dim3(STREAMING_BLOCK_THREADS),
               DYN_SMEM_BYTES, stream>>>(
          q, cache, indices, output, out_lse, mid_out, mid_lse, attn_sink, topk_length, extra_cache,
          extra_indices, extra_topk_length, extra_topk, extra_page_size, extra_page_stride_bytes,
          num_tokens, active_splits, chunks_per_block, sm_scale, page_size, page_stride_bytes,
          write_direct, lse_scale, mega);
    }
  }
  if (!use_grouped) {
    constexpr size_t DYN_SMEM_BYTES = DecodeNVFP4Smem<ModelType::DSV4>::SIZE;
    auto kernel = sparse_mla_decode_dsv4_nvfp4_kernel<ModelType::DSV4, NUM_HEADS, TOPK, PAGE_SIZE,
                                                      DUAL_CACHE>;
    auto status =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN_SMEM_BYTES);
    if (status != cudaSuccess) return status;
    kernel<<<dim3(num_tokens, UNGROUPED_H_BLOCKS, active_splits), dim3(DECODE_BLOCK_THREADS),
             DYN_SMEM_BYTES, stream>>>(
        q, cache, indices, mid_out, mid_lse, output, out_lse, attn_sink, topk_length, extra_cache,
        extra_indices, extra_topk_length, extra_topk, extra_page_size, extra_page_stride_bytes,
        num_tokens, active_splits, chunks_per_block, sm_scale, page_size, page_stride_bytes,
        write_direct, lse_scale, mega);
  }
  auto status = cudaGetLastError();
  if (status != cudaSuccess || stage1_only || write_direct) return status;
  if (plan.merge == execution::Merge::Merge2) {
    constexpr int MERGE_H_BLOCKS = (NUM_HEADS + HPB - 1) / HPB;
    auto kernel = sparse_mla_decode_dsv4_nvfp4_merge2_kernel<NUM_HEADS>;
    kernel<<<dim3(num_tokens, MERGE_H_BLOCKS), dim3(DECODE_MERGE2_THREADS), 0, stream>>>(
        mid_out, mid_lse, output, out_lse, attn_sink, num_tokens, lse_scale, mega);
    return cudaGetLastError();
  }
  constexpr int MERGE_THREADS = 64;
  constexpr int DIMS_PER_THREAD = 512 / MERGE_THREADS;
  auto kernel = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, 512, MERGE_THREADS, DIMS_PER_THREAD>;
  size_t merge_smem = static_cast<size_t>(active_splits) * sizeof(float);
  if constexpr (NUM_HEADS == 64 && TOPK == 128 && DUAL_CACHE &&
                PAGE_SIZE == execution::FixedPageSize) {
    // The existing plan owns the reduction order and scratch stride. Specialize
    // only its merge, keeping fused output and other layouts on the generic path.
    if (!mega.output && !mega.positions && extra_topk == 512 && extra_page_size == 64) {
      switch (active_splits) {
        case 3:
          kernel = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, 512, MERGE_THREADS,
                                                       DIMS_PER_THREAD, false, 3>;
          merge_smem = 0;
          break;
        case 4:
          kernel = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, 512, MERGE_THREADS,
                                                       DIMS_PER_THREAD, false, 4>;
          merge_smem = 0;
          break;
        case 5:
          kernel = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, 512, MERGE_THREADS,
                                                       DIMS_PER_THREAD, false, 5>;
          merge_smem = 0;
          break;
        case 10:
          kernel = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, 512, MERGE_THREADS,
                                                       DIMS_PER_THREAD, false, 10>;
          merge_smem = 0;
          break;
      }
    }
  }
  kernel<<<dim3(num_tokens, NUM_HEADS), dim3(MERGE_THREADS), merge_smem, stream>>>(
      mid_out, mid_lse, output, out_lse, attn_sink, num_tokens, active_splits, NUM_HEADS, NUM_HEADS,
      NUM_HEADS, lse_scale, mega);
  return cudaGetLastError();
}

template <int NUM_HEADS, int TOPK, int PAGE_SIZE, bool DUAL_CACHE>
cudaError_t launch_prefill(const Dsv4Nvfp4AttentionParams& params,
                           const execution::ExecutionPlan& plan, cudaStream_t stream) {
  const auto& [q, cache, indices, mid_out, mid_lse, output, out_lse, topk_length, attn_sink,
               extra_cache, extra_indices, extra_topk_length, extra_topk, extra_page_size,
               extra_page_stride_bytes, num_tokens, sm_scale, page_size, page_stride_bytes,
               lse_scale, mega] = params;
  const int HEAD_BLOCKS = plan.head_blocks;
  constexpr size_t DYN_SMEM_BYTES = StreamingNVFP4Smem::SIZE;
  auto launch = [&](auto fused) {
    constexpr bool Mega = decltype(fused)::value;
    auto kernel =
        sparse_mla_prefill_dsv4_nvfp4_kernel<NUM_HEADS, TOPK, PAGE_SIZE, DUAL_CACHE, Mega>;
    auto status =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN_SMEM_BYTES);
    if (status != cudaSuccess) return status;
    kernel<<<dim3(num_tokens, HEAD_BLOCKS), dim3(STREAMING_BLOCK_THREADS), DYN_SMEM_BYTES,
             stream>>>(q, cache, indices, output, out_lse, attn_sink, topk_length, extra_cache,
                       extra_indices, extra_topk_length, extra_topk, extra_page_size,
                       extra_page_stride_bytes, num_tokens, sm_scale, page_size, page_stride_bytes,
                       lse_scale, mega);
    return cudaGetLastError();
  };
  return mega.output ? launch(std::true_type{}) : launch(std::false_type{});
}

}  // namespace flashinfer::sparse_mla_sm120::nvfp4
