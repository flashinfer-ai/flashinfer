// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

__global__ void deco_gqa_group_order(int* order, unsigned units, unsigned q_tiles, unsigned group) {
  const unsigned slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot < units) {
    const unsigned head_in_group = slot % group;
    const unsigned tile_and_group = slot / group;
    const unsigned tile = tile_and_group % q_tiles;
    const unsigned head = tile_and_group / q_tiles * group + head_in_group;
    order[slot] = head * q_tiles + tile;
  }
}
