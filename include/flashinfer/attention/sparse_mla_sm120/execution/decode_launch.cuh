// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "../kernels/dsv41_bf16/decode.cuh"
#include "../kernels/dsv41_fp8/decode_schedule.cuh"
#include "../kernels/fp8_decode/decode.cuh"
#include "attention_params.cuh"
#include "attention_plan.h"
#include "launch_validation.cuh"
#include "merge.cuh"

namespace flashinfer::sparse_mla_sm120::execution {

template <ModelType MT, int NUM_HEADS>
cudaError_t launch_decode(const AttentionParams& p, const ExecutionPlan& plan,
                          cudaStream_t stream) {
  using KV = KVCacheTraits<MT>;
  const int h_blocks = plan.head_blocks;
  const int q_heads = (NUM_HEADS == 0) ? p.num_heads : NUM_HEADS;
  const int smem_bytes = plan.shared_bytes;
  const int block_threads = plan.block_threads;
  auto kernel = [&]() {
    if constexpr (is_dsv41(MT)) {
      return p.mega.output
                 ? sparse_mla_decode_dsv4_kernel<MT, NUM_HEADS, Dsv41MixedCacheDecodeSchedule<MT>,
                                                 true>
                 : sparse_mla_decode_dsv4_kernel<MT, NUM_HEADS, Dsv41MixedCacheDecodeSchedule<MT>>;
    } else if constexpr (MT == ModelType::DSV4) {
      return p.mega.output
                 ? sparse_mla_decode_dsv4_kernel<MT, NUM_HEADS, Fp8DecodeGatherSchedule, true>
                 : sparse_mla_decode_dsv4_kernel<MT, NUM_HEADS>;
    } else {
      return sparse_mla_decode_dsv4_kernel<MT, NUM_HEADS>;
    }
  }();
  // Inline-scale rows are addressed flat: the stride arguments carry the main
  // and extra row pitches.
  size_t main_stride = p.page_stride_bytes, extra_stride = p.extra_page_stride_bytes;
  if constexpr (KV::SCALE_INLINE && is_dsv41(MT)) {
    main_stride = size_t(plan.metadata.row_stride_bytes);
    extra_stride = plan.metadata.extra_row_stride_bytes;
  }
  if constexpr (is_dsv41(MT)) {
    if (plan.implementation == Implementation::MixedCache) {
      kernel =
          p.mega.output
              ? sparse_mla_decode_dsv4_kernel<MT, NUM_HEADS, Dsv41MixedCacheDecodeSchedule<MT>,
                                              true>
              : sparse_mla_decode_dsv4_kernel<MT, NUM_HEADS, Dsv41MixedCacheDecodeSchedule<MT>>;
      cudaError_t result = validate_mixed_smem(kernel, smem_bytes);
      if (result != cudaSuccess) return result;
    }
    if (plan.implementation == Implementation::FullBF16) {
      kernel = plan.metadata.extra_fp4 ? sparse_mla_decode_dsv41_bf16_kernel<NUM_HEADS, true, MT>
                                       : sparse_mla_decode_dsv41_bf16_kernel<NUM_HEADS, false, MT>;
    }
  }
  cudaError_t result =
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  if (result != cudaSuccess) return result;
  const int cpb = plan.cpb;
  const auto pages = [&]() {
    if constexpr (MT == ModelType::DSV4)
      return Dsv4PageDivisors{flashinfer::uint_fastdiv(uint32_t(p.page_size)),
                              flashinfer::uint_fastdiv(uint32_t(p.extra_page_size))};
    else if constexpr (MT == ModelType::DOTS3_SWA)
      return flashinfer::uint_fastdiv(uint32_t(p.page_size));
    else
      return p.page_size;
  }();
  const int active_splits = plan.active_splits;
  kernel<<<dim3(p.num_tokens, h_blocks, active_splits), dim3(block_threads), smem_bytes,
           stream>>>(p.q, p.kv, p.indices, p.mid_out, p.mid_lse, p.topk_length, p.extra_kv,
                     p.extra_indices, p.extra_topk_length, p.extra_topk, p.extra_page_size,
                     extra_stride, p.num_tokens, q_heads, p.topk, active_splits, cpb,
                     p.sm_scale, main_stride, p.indices_stride_elems, p.extra_indices_stride_elems,
                     pages, p.mega);
  result = cudaGetLastError();
  if (result != cudaSuccess) return result;
  constexpr int MERGE_THREADS = 64;
  auto merge = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, KV::D_V, MERGE_THREADS,
                                                   KV::D_V / MERGE_THREADS>;
  size_t merge_smem = size_t(active_splits) * sizeof(float);
  if (p.mega.output && active_splits <= 32) {
    merge = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, KV::D_V, MERGE_THREADS,
                                                KV::D_V / MERGE_THREADS, true>;
    merge_smem = 0;
  }
  merge<<<dim3(p.num_tokens, q_heads), dim3(MERGE_THREADS), merge_smem, stream>>>(
      p.mid_out, p.mid_lse, p.output, p.out_lse, p.attn_sink, p.num_tokens, active_splits,
      q_heads, h_blocks * HPB, p.out_lse_stride_elems, p.lse_scale, p.mega);
  return cudaGetLastError();
}

}  // namespace flashinfer::sparse_mla_sm120::execution
