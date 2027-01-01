// SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

namespace flashinfer::fp8bs_decodem {

__device__ __forceinline__ float activation_inv_scale(float amax) {
  if (amax == 0.0f) return 1.0f;
  // For BF16 maxima up to 448 / 2^128, the division overflows and 0 * inf
  // produces NaN. 2^120 maps the smallest normal BF16 to the smallest normal
  // E4M3 (2^-6) and keeps the reciprocal normal after a weight scale of 1/64.
  if (amax <= 0x1.cp-120f) return 0x1p120f;
  return __fdiv_rn(448.0f, amax);
}

}  // namespace flashinfer::fp8bs_decodem
