#pragma once

#include <cuda_bf16.h>

namespace flashinfer::megamoe {

// One source-node TP column's ascending-top-k sum, with HPC's BF16 store.
template <class LoadPairVectors>
CUTLASS_DEVICE uint4 hpc_tp_subtotal(uint32_t slot_mask, float lane_weight,
                                     const LoadPairVectors& load) {
  float2 total[4] = {};
  while (slot_mask != 0) {
    const uint32_t slot = __ffs(slot_mask) - 1;
    slot_mask ^= (1u << slot);
    const float weight = __shfl_sync(0xffffffffu, lane_weight, slot);
    const uint4 packed = load(slot);
    const auto* pairs = reinterpret_cast<const nv_bfloat162*>(&packed);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const float2 val = __bfloat1622float2(pairs[j]);
      total[j].x = fmaf(val.x, weight, total[j].x);
      total[j].y = fmaf(val.y, weight, total[j].y);
    }
  }
  uint4 result;
  auto* pairs = reinterpret_cast<nv_bfloat162*>(&result);
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) pairs[j] = __float22bfloat162_rn(total[j]);
  return result;
}

CUTLASS_DEVICE uint4 hpc_tp_add(const uint4 local, const uint4 remote) {
  uint4 result;
  auto* result_pairs = reinterpret_cast<nv_bfloat162*>(&result);
  const auto* a_pairs = reinterpret_cast<const nv_bfloat162*>(&local);
  const auto* b_pairs = reinterpret_cast<const nv_bfloat162*>(&remote);
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const float2 a = __bfloat1622float2(a_pairs[j]);
    const float2 b = __bfloat1622float2(b_pairs[j]);
    result_pairs[j] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
  }
  return result;
}

}  // namespace flashinfer::megamoe
