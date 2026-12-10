// L1 epilogue for a complete HPC BF16 SiTU + RMSClip row. Each FC1 N tile
// owns disjoint columns. The last completed tile quantizes the whole row;
// other CTAs continue immediately so no unscheduled L1 tile can be starved.
auto write_intermediate = [&](uint32_t row, uint32_t col, float value) {
  auto* target = hpc_clip_intermediate + static_cast<uint64_t>(m_idx + row) * kIntermediateHidden;
  target[n_block_idx * L1_OUT_BLOCK_N + col] = __float2bfloat16_rn(value);
};

if constexpr (kSwapABRequested) {
#pragma unroll
  for (uint32_t chunk = 0; chunk < kSwapABTokenChunks; ++chunk) {
    const uint32_t row0 = chunk * 8 + col_idx * 2;
    const uint32_t row1 = row0 + 1;
#pragma unroll
    for (uint32_t half = 0; half < kSwapABWeightHalves; ++half) {
      const uint32_t a = half * kSwapABHalfAccumPerThread + chunk * 4;
      const uint32_t col = wg_l1_out_n_idx + half * 32 + warp_idx_in_wg * 8 + row_idx;
      if (row0 < valid_m)
        write_intermediate(row0, col,
                           situ(final_accum[a] * l1_global_scale,
                                final_accum[a + 2] * l1_global_scale));
      if (row1 < valid_m)
        write_intermediate(row1, col,
                           situ(final_accum[a + 1] * l1_global_scale,
                                final_accum[a + 3] * l1_global_scale));
    }
  }
} else {
#pragma unroll
  for (uint32_t p = 0; p < kAccumPerThread / 8; ++p) {
    const uint32_t gate = p * 8;
    const uint32_t up = gate + 4;
    const uint32_t col = wg_l1_out_n_idx + p * 8 + col_idx * 2;
    if (row_offset_r0 < valid_m) {
      write_intermediate(row_offset_r0, col,
                         situ(final_accum[gate] * l1_global_scale,
                              final_accum[up] * l1_global_scale));
      write_intermediate(row_offset_r0, col + 1,
                         situ(final_accum[gate + 1] * l1_global_scale,
                              final_accum[up + 1] * l1_global_scale));
    }
    if (row_offset_r1 < valid_m) {
      write_intermediate(row_offset_r1, col,
                         situ(final_accum[gate + 2] * l1_global_scale,
                              final_accum[up + 2] * l1_global_scale));
      write_intermediate(row_offset_r1, col + 1,
                         situ(final_accum[gate + 3] * l1_global_scale,
                              final_accum[up + 3] * l1_global_scale));
    }
  }
}

auto* tile_mask = workspace.get_l2_arrival_mask_ptr(pool_block_idx);
auto* is_last_l1_tile = reinterpret_cast<uint32_t*>(smem_cd_l1_shared_sf);
ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
if (epilogue_thread_idx == 0) {
  const uint64_t this_tile = 1ull << n_block_idx;
  const uint64_t prior = ptx::atomic_or_acq_rel_gpu(tile_mask, this_tile);
  *is_last_l1_tile = (prior | this_tile) == kL1TilesWrittenMask;
}
ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
const bool quantize_rows = *is_last_l1_tile != 0;
ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);

if (quantize_rows) {
  // Acquire the release sequence on every quantizing thread before loading
  // intermediate values written by other SMs.
  ptx::ld_acq_gpu(tile_mask);
  constexpr uint32_t kValuesPerLane = kIntermediateHidden / 32;
  constexpr uint32_t kFp8Block = 128;
  constexpr uint32_t kValuesPerScalePerLane = kFp8Block / 32;
  constexpr float threshold = FI_MEGAMOE_HPC_RMS_CLIP;
  auto* quant = l2_token_buffer.get_base_ptr<__nv_fp8_e4m3>();
  auto* scales = l2_sf_buffer.get_base_ptr<float>();

  for (uint32_t row = epilogue_warp_idx; row < valid_m; row += kNumEpilogueWarps) {
    const uint32_t token = m_idx + row;
    const uint64_t row_offset = static_cast<uint64_t>(token) * kIntermediateHidden;
    float values[kValuesPerLane];
#if defined(FI_MEGAMOE_HPC_RMS_TREE)
    // Match HPC's 128-thread CTA with 8 consecutive values per thread. A
    // single warp emulates its four warp reductions in left-to-right order.
    float sums[4] = {};
#pragma unroll
    for (uint32_t part = 0; part < 4; ++part) {
      const uint32_t col = (part * 32 + lane_idx) * 8;
      float subtotal = 0.0f;
      if (col < kIntermediateHidden) {
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
          const float value = __bfloat162float(hpc_clip_intermediate[row_offset + col + i]);
          subtotal = __fmaf_rn(value, value, subtotal);
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2)
        subtotal += __shfl_down_sync(0xffffffffu, subtotal, offset);
      sums[part] = __shfl_sync(0xffffffffu, subtotal, 0);
    }
    const float square_sum = ((sums[0] + sums[1]) + sums[2]) + sums[3];
#pragma unroll
    for (uint32_t i = 0; i < kValuesPerLane; ++i)
      values[i] = __bfloat162float(hpc_clip_intermediate[row_offset + i * 32 + lane_idx]);
#else
    float square_sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kValuesPerLane; ++i) {
      values[i] = __bfloat162float(hpc_clip_intermediate[row_offset + i * 32 + lane_idx]);
      square_sum = fmaf(values[i], values[i], square_sum);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
      square_sum += __shfl_down_sync(0xffffffffu, square_sum, offset);
    square_sum = __shfl_sync(0xffffffffu, square_sum, 0);
#endif
    const float rms = sqrtf(square_sum / kIntermediateHidden);
    const float clip =
        __bfloat162float(__float2bfloat16_rn(threshold / fmaxf(rms, threshold)));

#pragma unroll
    for (uint32_t group = 0; group < kIntermediateHidden / kFp8Block; ++group) {
      float local_max = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < kValuesPerScalePerLane; ++i) {
        auto& value = values[group * kValuesPerScalePerLane + i];
        value = __bfloat162float(__float2bfloat16_rn(value * clip));
        local_max = fmaxf(local_max, fabsf(value));
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2)
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
      const float scale = __shfl_sync(0xffffffffu, local_max, 0) / 448.0f;
      const float inv_scale = 1.0f / (scale + 1e-8f);
#pragma unroll
      for (uint32_t i = 0; i < kValuesPerScalePerLane; ++i) {
        const uint32_t index = group * kValuesPerScalePerLane + i;
        quant[row_offset + index * 32 + lane_idx] = __nv_fp8_e4m3(values[index] * inv_scale);
      }
      if (lane_idx == 0) scales[group * kNumPaddedSFPoolTokens + token] = scale;
    }
  }
  ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
  if (epilogue_thread_idx == 0) ptx::red_or_rel_gpu(tile_mask, kRmsClipReadyBit);
}
