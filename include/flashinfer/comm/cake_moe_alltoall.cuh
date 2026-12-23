/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

namespace flashinfer::cake_moe_alltoall {

static __global__ void publishCombineWithoutWait(uint8_t* workspace, uint64_t stride,
                                                 uint64_t flag_offset, uint64_t completion_offset,
                                                 int rank, int size, uint64_t active_ranks) {
  int const target = threadIdx.x;
  if (target < size && ((active_ranks >> target) & 1)) {
    auto const* generation =
        reinterpret_cast<uint32_t const*>(workspace + rank * stride + flag_offset);
    auto* completion = reinterpret_cast<uint32_t*>(workspace + target * stride + completion_offset);
    asm volatile("st.release.sys.u32 [%0], %1;"
                 :
                 : "l"(completion + rank), "r"(*generation)
                 : "memory");
  }
}

}  // namespace flashinfer::cake_moe_alltoall
