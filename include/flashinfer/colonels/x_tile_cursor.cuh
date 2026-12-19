#pragma once

#include <cuda_runtime.h>

template <int STAGES>
struct x_tile_cursor {
  int stage = 0;
  bool reversed = false;

  __device__ __forceinline__ void advance() {
    stage += reversed ? -1 : 1;
    if (stage == STAGES)
      stage = 0;
    else if (stage == -1)
      stage = STAGES - 1;
  }

  __device__ __forceinline__ void reuse(int k_tiles, int first_stage) {
    // A short sweep still fits in the ring in its original order. For a longer
    // sweep, start at the last tile so the resident operands are consumed first.
    if (k_tiles < STAGES)
      stage = first_stage;
    else
      reverse();
  }

  __device__ __forceinline__ void reverse() {
    reversed = !reversed;
    // The next sweep starts at the tile consumed last.
    advance();
  }
};
