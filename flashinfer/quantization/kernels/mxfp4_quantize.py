"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

MXFP4 Quantization using CuTe-DSL
=================================

MXFP4 quantization kernel using CuTe-DSL.
Supports multiple scale factor layouts: swizzled 128x4, swizzled 8x4, and linear.

Dual-path optimization following the MXFP8 pattern:
- Linear layout: flat SF-block iteration for 100% thread utilization
  - Adaptive 1T/4T per SF block dispatch based on GPU SM count:
    - High-SM GPUs (>80 SMs): 1T/SF — sufficient outstanding memory requests
    - Low-SM GPUs (<=80 SMs): 4T/SF — coalesced 128-bit loads for bandwidth
- Swizzled layout: row-based iteration with multi-row / column-loop paths
"""

import functools
from typing import Callable, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8

from ...cute_dsl.fp4_common import (
    get_ptr_as_int64,
    ld_global_v4_u32,
    rcp_approx_ftz,
    st_global_u32,
    st_global_u64,
)
from ...cute_dsl.utils import get_num_sm
from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from ..quantization_cute_dsl_utils import (
    # MXFP4 Constants
    MXFP4_SF_VEC_SIZE,
    WARP_SIZE,
    ROW_TILE_SIZE,
    # Low-level intrinsics
    hmax_reduce_to_f32,
    bfloat2_hmax_reduce_to_f32,
    half2_max_abs_4,
    bfloat2_max_abs_4,
    reduce_max_4threads,
    float_to_ue8m0_fast,
    ue8m0_to_inv_scale_fast,
    half2_to_float2_scaled,
    bfloat2_to_float2_scaled,
    cvt_e2m1x8_f32,
    compute_sf_index_swizzled_128x4_gpu,
    compute_sf_index_swizzled_8x4_gpu,
    compute_sf_index_linear_gpu,
    # High-level helpers (MXFP4)
    process_mxfp4_block_half,
    process_mxfp4_block_bfloat,
)

SF_LAYOUT_128x4 = 0
SF_LAYOUT_8x4 = 1
SF_LAYOUT_LINEAR = 2


# Blocks per SM for occupancy target
_BLOCKS_PER_SM = 4

# Maximum threads per block
_MAX_THREADS_PER_BLOCK = 1024

# Thread count bounds for swizzled kernel
_MIN_THREADS = 128
_MAX_THREADS = 512

# Linear kernel: fixed 16 warps (512 threads), 1 SF block per thread
_LINEAR_WARPS_PER_BLOCK = 16
_LINEAR_SF_BLOCKS_PER_TB = _LINEAR_WARPS_PER_BLOCK * WARP_SIZE  # 512

# 4T/SF configuration for low-SM-count GPUs
_4T_THREADS_PER_SF = 4
_4T_SF_PER_WARP = WARP_SIZE // _4T_THREADS_PER_SF  # 8
_4T_SF_BLOCKS_PER_TB = _LINEAR_WARPS_PER_BLOCK * _4T_SF_PER_WARP  # 128

# SM count threshold: use 4T/SF when num_sm <= this value
_LOW_SM_THRESHOLD = 80


def _mxfp4_scale_output_shape(
    m: int,
    k: int,
    sf_layout: int,
) -> tuple[int, int]:
    """Return the physical ``(rows, columns)`` of an MXFP4 scale buffer."""
    num_sf_blocks_per_row = k // MXFP4_SF_VEC_SIZE
    if sf_layout == SF_LAYOUT_LINEAR:
        return m, num_sf_blocks_per_row
    row_tile_size = 8 if sf_layout == SF_LAYOUT_8x4 else ROW_TILE_SIZE
    return (
        ((m + row_tile_size - 1) // row_tile_size) * row_tile_size,
        ((num_sf_blocks_per_row + 3) // 4) * 4,
    )


def _compute_optimal_threads(K: int, threads_per_sf: int = 1) -> int:
    """
    Compute optimal thread count for 100% utilization in the swizzled kernel.

    For MXFP4:
        threads_per_row = (K / 32) * threads_per_sf

    We want num_threads to be a multiple of threads_per_row so that
    rows_per_block = num_threads / threads_per_row is an integer.

    We prefer LARGER thread counts (up to _MAX_THREADS) for better occupancy.

    If threads_per_row > _MAX_THREADS, we use _MAX_THREADS with a column loop.

    Args:
        K: Number of columns (must be divisible by 32)
        threads_per_sf: Threads per SF block (1 for 1T/SF, 4 for 4T/SF)

    Returns:
        Optimal number of threads per block
    """
    threads_per_row = (K // MXFP4_SF_VEC_SIZE) * threads_per_sf

    if threads_per_row > _MAX_THREADS:
        # Column loop mode: use maximum threads
        return _MAX_THREADS

    # Find largest multiple of threads_per_row in [_MIN_THREADS, _MAX_THREADS]
    largest = (_MAX_THREADS // threads_per_row) * threads_per_row
    if largest >= _MIN_THREADS:
        return largest

    # If largest multiple is below _MIN_THREADS, use smallest valid one
    candidate = threads_per_row
    while candidate < _MIN_THREADS:
        candidate += threads_per_row
    if candidate <= _MAX_THREADS:
        return candidate

    # Fallback (shouldn't happen for reasonable K)
    return _MAX_THREADS


# =============================================================================
# CuTe-DSL Kernel Class for Linear Layout — Flat SF-Block Iteration
# =============================================================================


class MXFP4QuantizeLinearKernel:
    """
    MXFP4 quantization kernel optimized for LINEAR layout.

    Uses flat SF-block iteration for efficient memory access. Row and
    column indices are derived from the flat SF index via integer division.

    No padding passes are needed since for linear layout:
    - padded_m == m (no row padding)
    - padded_sf_cols == num_sf_blocks_per_row (no column padding)

    Adaptive thread configuration (compile-time selected via use_4t_per_sf):
    - 1T/SF (high-SM GPUs): 1 thread per SF block, 32 elements per thread,
      no shuffle reduction, 512 SF blocks per TB
    - 4T/SF (low-SM GPUs): 4 threads per SF block, 8 elements per thread,
      2 shuffle reductions, 128 SF blocks per TB — better memory coalescing
      when fewer SMs can't generate enough outstanding memory requests

    This kernel is M-agnostic: compiled once per (K, dtype, pdl, use_4t)
    combination.
    """

    WARPS_PER_BLOCK = _LINEAR_WARPS_PER_BLOCK

    def __init__(
        self,
        dtype: cutlass.Numeric,
        K: int,
        enable_pdl: bool = False,
        use_4t_per_sf: bool = False,
    ):
        self.dtype = dtype
        self.K = K
        self.is_bfloat16 = dtype == cutlass.BFloat16
        self.enable_pdl = enable_pdl
        self.use_4t_per_sf = use_4t_per_sf

        if use_4t_per_sf:
            self.SF_BLOCKS_PER_TB = _4T_SF_BLOCKS_PER_TB  # 128
        else:
            self.SF_BLOCKS_PER_TB = _LINEAR_SF_BLOCKS_PER_TB  # 512

        assert K % MXFP4_SF_VEC_SIZE == 0
        self.num_sf_blocks_per_row = K // MXFP4_SF_VEC_SIZE

    @cute.jit
    def __call__(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        total_sf_blocks: Int32,
        num_blocks: Int32,
        stream,
    ):
        threads_per_block = self.WARPS_PER_BLOCK * WARP_SIZE

        self.kernel(mInput, mOutput, mScales, M, total_sf_blocks).launch(
            grid=[num_blocks, 1, 1],
            block=[threads_per_block, 1, 1],
            max_number_threads=[_MAX_THREADS_PER_BLOCK, 1, 1],
            min_blocks_per_mp=_BLOCKS_PER_SM,
            smem=0,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        total_sf_blocks: Int32,
    ):
        """
        MXFP4 quantization with flat SF-block iteration for linear layout.

        Compile-time branching selects 1T/SF or 4T/SF path:
        - 1T/SF: Each thread handles one SF block (32 elements).
        - 4T/SF: 4 threads cooperate per SF block (8 elements each),
          with coalesced 128-bit loads and 32-bit stores.
        Row and column indices are derived from the flat SF index.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        num_sf_blocks_per_row = self.num_sf_blocks_per_row
        sf_blocks_per_tb = self.SF_BLOCKS_PER_TB

        if cutlass.const_expr(self.use_4t_per_sf):
            # =============================================================
            # 4T/SF path: 4 threads cooperate per SF block
            # Each thread loads 8 elements (1x128-bit) -- coalesced
            # 2-shuffle reduction for cross-thread max
            # Each thread converts 8 elements and stores 4 bytes (u32)
            # =============================================================
            warp_idx = tidx // WARP_SIZE
            lane_idx = tidx % WARP_SIZE
            sf_in_warp = lane_idx // Int32(_4T_THREADS_PER_SF)  # 0..7
            thread_in_sf = lane_idx % Int32(_4T_THREADS_PER_SF)  # 0..3

            sf_per_warp = Int32(_4T_SF_PER_WARP)
            sf_idx = bidx * sf_blocks_per_tb + warp_idx * sf_per_warp + sf_in_warp
            stride = grid_dim_x * sf_blocks_per_tb

            while sf_idx < total_sf_blocks:
                row_idx = sf_idx // num_sf_blocks_per_row
                col_idx = sf_idx % num_sf_blocks_per_row

                # Each thread loads 8 elements (1x128-bit load)
                # thread_in_sf 0: [0..7], 1: [8..15], 2: [16..23], 3: [24..31]
                # Adjacent threads load adjacent 16-byte chunks → COALESCED
                elem_base = col_idx * MXFP4_SF_VEC_SIZE + thread_in_sf * Int32(8)
                row_input = mInput[row_idx, None]
                h0, h1, h2, h3 = ld_global_v4_u32(
                    get_ptr_as_int64(row_input, elem_base)
                )

                # Max-abs of 8 elements (within this thread)
                if cutlass.const_expr(self.is_bfloat16):
                    local_max_h2 = bfloat2_max_abs_4(h0, h1, h2, h3)
                    local_max = bfloat2_hmax_reduce_to_f32(local_max_h2)
                else:
                    local_max_h2 = half2_max_abs_4(h0, h1, h2, h3)
                    local_max = hmax_reduce_to_f32(local_max_h2)

                # 4-thread reduction (2 shuffles)
                global_max = reduce_max_4threads(local_max)

                # UE8M0 scale
                ue = float_to_ue8m0_fast(global_max * rcp_approx_ftz(Float32(6.0)))
                inv = ue8m0_to_inv_scale_fast(ue)

                # Scale and convert 8 elements to E2M1
                if cutlass.const_expr(self.is_bfloat16):
                    s0, s1 = bfloat2_to_float2_scaled(h0, inv)
                    s2, s3 = bfloat2_to_float2_scaled(h1, inv)
                    s4, s5 = bfloat2_to_float2_scaled(h2, inv)
                    s6, s7 = bfloat2_to_float2_scaled(h3, inv)
                else:
                    s0, s1 = half2_to_float2_scaled(h0, inv)
                    s2, s3 = half2_to_float2_scaled(h1, inv)
                    s4, s5 = half2_to_float2_scaled(h2, inv)
                    s6, s7 = half2_to_float2_scaled(h3, inv)
                packed_u32 = cvt_e2m1x8_f32(s0, s1, s2, s3, s4, s5, s6, s7)

                # Each thread stores 4 bytes at its position (coalesced)
                row_output = mOutput[row_idx, None]
                out_base = col_idx * (MXFP4_SF_VEC_SIZE // 2) + thread_in_sf * Int32(4)
                st_global_u32(get_ptr_as_int64(row_output, out_base), packed_u32)

                # SF: only thread 0 of the 4-thread group writes the scale
                if thread_in_sf == Int32(0):
                    sf_offset = compute_sf_index_linear_gpu(
                        row_idx, col_idx, num_sf_blocks_per_row
                    )
                    mScales[sf_offset] = ue.to(Uint8)

                sf_idx = sf_idx + stride
        else:
            # =============================================================
            # 1T/SF path: 1 thread per SF block (original path)
            # Each thread loads 32 elements (4x128-bit) independently
            # =============================================================
            stride = grid_dim_x * sf_blocks_per_tb

            # Flat SF-block iteration
            sf_idx = bidx * sf_blocks_per_tb + tidx

            while sf_idx < total_sf_blocks:
                row_idx = sf_idx // num_sf_blocks_per_row
                col_idx = sf_idx % num_sf_blocks_per_row

                elem_base = col_idx * MXFP4_SF_VEC_SIZE
                row_input = mInput[row_idx, None]

                # Process block: load, compute scale, convert to E2M1
                if cutlass.const_expr(self.is_bfloat16):
                    (
                        _,
                        scale_ue8m0,
                        packed64_0,
                        packed64_1,
                    ) = process_mxfp4_block_bfloat(row_input, elem_base)
                else:
                    (
                        _,
                        scale_ue8m0,
                        packed64_0,
                        packed64_1,
                    ) = process_mxfp4_block_half(row_input, elem_base)

                # Write scale factor using linear indexing
                sf_offset = compute_sf_index_linear_gpu(
                    row_idx, col_idx, num_sf_blocks_per_row
                )
                mScales[sf_offset] = scale_ue8m0

                # Store 16 bytes (32 FP4 values = 2 x st.global.u64)
                row_output = mOutput[row_idx, None]
                out_base = col_idx * (MXFP4_SF_VEC_SIZE // 2)
                out_ptr0 = get_ptr_as_int64(row_output, out_base)
                out_ptr1 = get_ptr_as_int64(row_output, out_base + Int32(8))
                st_global_u64(out_ptr0, packed64_0)
                st_global_u64(out_ptr1, packed64_1)

                sf_idx = sf_idx + stride

        # PDL: Signal that dependent kernels can start early
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# CuTe-DSL Kernel Class for Swizzled Layout — Row-Based Iteration
# =============================================================================


class MXFP4QuantizeSwizzledKernel:
    """
    MXFP4 quantization kernel optimized for SWIZZLED (128x4 or 8x4) layout.

    Key optimizations:
    - Multi-row processing: threads process multiple rows per block when K is small
    - Row-based iteration with grid-stride loop
    - Padding row fast path - only zero out scale factors

    Thread utilization optimization:
    - Dynamic thread count based on K for 100% thread utilization
    - For small K: Multiple rows processed per block iteration
    - For large K: Single row with column loop

    Adaptive thread configuration (compile-time selected via use_4t_per_sf):
    - 1T/SF (high-SM GPUs): 1 thread per SF block, 4 loads per thread
    - 4T/SF (low-SM GPUs): 4 threads per SF block, 1 load per thread,
      coalesced access for better memory utilization on few-SM devices

    This kernel is M-agnostic: compiled once per (K, dtype, pdl, use_4t)
    combination. M-dependent values (M, padded_M) are passed at runtime.
    """

    def __init__(
        self,
        dtype: cutlass.Numeric,
        K: int,
        enable_pdl: bool = False,
        use_4t_per_sf: bool = False,
        sf_layout: int = SF_LAYOUT_128x4,
    ):
        self.dtype = dtype
        self.K = K
        self.is_bfloat16 = dtype == cutlass.BFloat16
        self.enable_pdl = enable_pdl
        self.use_4t_per_sf = use_4t_per_sf
        self.sf_layout = sf_layout
        self.sf_is_128x4 = sf_layout == SF_LAYOUT_128x4
        self.sf_is_8x4 = sf_layout == SF_LAYOUT_8x4

        assert K % MXFP4_SF_VEC_SIZE == 0
        self.num_sf_blocks_per_row = K // MXFP4_SF_VEC_SIZE
        self.padded_sf_cols = ((self.num_sf_blocks_per_row + 3) // 4) * 4

        # threads_per_sf: 4 for 4T/SF, 1 for 1T/SF
        self._threads_per_sf = _4T_THREADS_PER_SF if use_4t_per_sf else 1

        # Compute optimal thread count for 100% utilization
        self.num_threads = _compute_optimal_threads(K, self._threads_per_sf)
        self.threads_per_row = self.num_sf_blocks_per_row * self._threads_per_sf

        # Multi-row processing constants (compile-time)
        if self.threads_per_row <= self.num_threads:
            self.rows_per_block = self.num_threads // self.threads_per_row
            self.needs_col_loop = False
        else:
            self.rows_per_block = 1
            self.needs_col_loop = True

    @cute.jit
    def _compute_sf_offset(
        self, row_idx: Int32, col_idx: Int32, padded_cols: Int32
    ) -> Int64:
        """Compute scale factor offset based on layout (compile-time dispatch)."""
        if cutlass.const_expr(self.sf_is_128x4):
            return compute_sf_index_swizzled_128x4_gpu(row_idx, col_idx, padded_cols)
        else:
            return compute_sf_index_swizzled_8x4_gpu(row_idx, col_idx, padded_cols)

    @cute.jit
    def __call__(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        padded_M: Int32,
        num_blocks: Int32,
        stream,
    ):
        self.kernel(mInput, mOutput, mScales, M, padded_M).launch(
            grid=[num_blocks, 1, 1],
            block=[self.num_threads, 1, 1],
            max_number_threads=[_MAX_THREADS_PER_BLOCK, 1, 1],
            min_blocks_per_mp=_BLOCKS_PER_SM,
            smem=0,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        padded_M: Int32,
    ):
        """
        Row-based kernel for swizzled layout.

        When K is small: each block processes multiple rows simultaneously.
        When K is large: each block processes one row with column loop.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        # Compile-time constants
        num_sf_blocks_per_row = self.num_sf_blocks_per_row
        padded_sf_cols = self.padded_sf_cols
        threads_per_row = self.threads_per_row
        rows_per_block = self.rows_per_block

        _threads_per_sf = self._threads_per_sf

        if cutlass.const_expr(self.needs_col_loop):
            # Large K path: single row per block iteration with column loop
            num_threads = self.num_threads

            if cutlass.const_expr(self.use_4t_per_sf):
                # 4T/SF: 4 threads per SF, stride over SF columns
                col_unit_idx = tidx // _threads_per_sf
                thread_in_sf = tidx % _threads_per_sf
                col_units_per_block = num_threads // _threads_per_sf
            else:
                col_unit_idx = tidx
                col_units_per_block = num_threads

            row_idx = bidx
            while row_idx < padded_M:
                is_padding_row = row_idx >= M

                if is_padding_row:
                    # Fast path: padding row - only zero out scale factors
                    if cutlass.const_expr(self.use_4t_per_sf):
                        sf_col_idx = col_unit_idx
                        while sf_col_idx < padded_sf_cols:
                            if thread_in_sf == Int32(0):
                                sf_offset = self._compute_sf_offset(
                                    row_idx, sf_col_idx, padded_sf_cols
                                )
                                mScales[sf_offset] = Uint8(0)
                            sf_col_idx = sf_col_idx + col_units_per_block
                    else:
                        sf_col_idx = tidx
                        while sf_col_idx < padded_sf_cols:
                            sf_offset = self._compute_sf_offset(
                                row_idx, sf_col_idx, padded_sf_cols
                            )
                            mScales[sf_offset] = Uint8(0)
                            sf_col_idx = sf_col_idx + num_threads
                else:
                    if cutlass.const_expr(self.use_4t_per_sf):
                        # 4T/SF: each 4-thread group processes one SF block
                        sf_col_idx = col_unit_idx
                        while sf_col_idx < num_sf_blocks_per_row:
                            elem_base = (
                                sf_col_idx * MXFP4_SF_VEC_SIZE + thread_in_sf * Int32(8)
                            )
                            row_input = mInput[row_idx, None]
                            h0, h1, h2, h3 = ld_global_v4_u32(
                                get_ptr_as_int64(row_input, elem_base)
                            )
                            if cutlass.const_expr(self.is_bfloat16):
                                local_max = bfloat2_hmax_reduce_to_f32(
                                    bfloat2_max_abs_4(h0, h1, h2, h3)
                                )
                            else:
                                local_max = hmax_reduce_to_f32(
                                    half2_max_abs_4(h0, h1, h2, h3)
                                )
                            global_max = reduce_max_4threads(local_max)
                            ue = float_to_ue8m0_fast(
                                global_max * rcp_approx_ftz(Float32(6.0))
                            )
                            inv = ue8m0_to_inv_scale_fast(ue)
                            if cutlass.const_expr(self.is_bfloat16):
                                s0, s1 = bfloat2_to_float2_scaled(h0, inv)
                                s2, s3 = bfloat2_to_float2_scaled(h1, inv)
                                s4, s5 = bfloat2_to_float2_scaled(h2, inv)
                                s6, s7 = bfloat2_to_float2_scaled(h3, inv)
                            else:
                                s0, s1 = half2_to_float2_scaled(h0, inv)
                                s2, s3 = half2_to_float2_scaled(h1, inv)
                                s4, s5 = half2_to_float2_scaled(h2, inv)
                                s6, s7 = half2_to_float2_scaled(h3, inv)
                            packed_u32 = cvt_e2m1x8_f32(s0, s1, s2, s3, s4, s5, s6, s7)
                            row_output = mOutput[row_idx, None]
                            out_base = sf_col_idx * (
                                MXFP4_SF_VEC_SIZE // 2
                            ) + thread_in_sf * Int32(4)
                            st_global_u32(
                                get_ptr_as_int64(row_output, out_base), packed_u32
                            )
                            if thread_in_sf == Int32(0):
                                sf_offset = self._compute_sf_offset(
                                    row_idx, sf_col_idx, padded_sf_cols
                                )
                                mScales[sf_offset] = ue.to(Uint8)
                            sf_col_idx = sf_col_idx + col_units_per_block

                        # Handle padding columns
                        sf_col_idx = num_sf_blocks_per_row + col_unit_idx
                        while sf_col_idx < padded_sf_cols:
                            if thread_in_sf == Int32(0):
                                sf_offset = self._compute_sf_offset(
                                    row_idx, sf_col_idx, padded_sf_cols
                                )
                                mScales[sf_offset] = Uint8(0)
                            sf_col_idx = sf_col_idx + col_units_per_block
                    else:
                        # 1T/SF: each thread processes one full SF block
                        sf_col_idx = tidx
                        while sf_col_idx < num_sf_blocks_per_row:
                            elem_base = sf_col_idx * MXFP4_SF_VEC_SIZE
                            row_input = mInput[row_idx, None]
                            if cutlass.const_expr(self.is_bfloat16):
                                (
                                    _,
                                    scale_ue8m0,
                                    packed64_0,
                                    packed64_1,
                                ) = process_mxfp4_block_bfloat(row_input, elem_base)
                            else:
                                (
                                    _,
                                    scale_ue8m0,
                                    packed64_0,
                                    packed64_1,
                                ) = process_mxfp4_block_half(row_input, elem_base)
                            sf_offset = self._compute_sf_offset(
                                row_idx, sf_col_idx, padded_sf_cols
                            )
                            mScales[sf_offset] = scale_ue8m0
                            row_output = mOutput[row_idx, None]
                            out_base = sf_col_idx * (MXFP4_SF_VEC_SIZE // 2)
                            out_ptr0 = get_ptr_as_int64(row_output, out_base)
                            out_ptr1 = get_ptr_as_int64(row_output, out_base + Int32(8))
                            st_global_u64(out_ptr0, packed64_0)
                            st_global_u64(out_ptr1, packed64_1)
                            sf_col_idx = sf_col_idx + num_threads

                        # Handle padding columns
                        sf_col_idx = num_sf_blocks_per_row + tidx
                        while sf_col_idx < padded_sf_cols:
                            sf_offset = self._compute_sf_offset(
                                row_idx, sf_col_idx, padded_sf_cols
                            )
                            mScales[sf_offset] = Uint8(0)
                            sf_col_idx = sf_col_idx + num_threads

                row_idx = row_idx + grid_dim_x
        else:
            # Small K path: multi-row processing
            # Thread mapping: tidx -> (row_in_block, local_tidx)
            row_in_block = tidx // threads_per_row
            local_tidx = tidx % threads_per_row

            if cutlass.const_expr(self.use_4t_per_sf):
                sf_idx_in_row = local_tidx // _threads_per_sf
                thread_in_sf = local_tidx % _threads_per_sf
            else:
                sf_idx_in_row = local_tidx
                thread_in_sf = Int32(0)

            # Grid-stride loop over row batches
            row_batch_idx = bidx
            row_idx = row_batch_idx * rows_per_block + row_in_block
            while row_batch_idx * rows_per_block < padded_M:
                if row_idx < padded_M:
                    is_padding_row = row_idx >= M

                    if is_padding_row:
                        # Fast path: padding row - zero ALL padded_sf_cols
                        # Thread-stride loop for padding
                        if cutlass.const_expr(self.use_4t_per_sf):
                            if thread_in_sf == Int32(0):
                                local_sf = sf_idx_in_row
                                while local_sf < padded_sf_cols:
                                    sf_offset = self._compute_sf_offset(
                                        row_idx, local_sf, padded_sf_cols
                                    )
                                    mScales[sf_offset] = Uint8(0)
                                    local_sf = local_sf + num_sf_blocks_per_row
                        else:
                            local_sf_idx = sf_idx_in_row
                            while local_sf_idx < padded_sf_cols:
                                sf_offset = self._compute_sf_offset(
                                    row_idx, local_sf_idx, padded_sf_cols
                                )
                                mScales[sf_offset] = Uint8(0)
                                local_sf_idx = local_sf_idx + threads_per_row
                    else:
                        if cutlass.const_expr(self.use_4t_per_sf):
                            # 4T/SF: process data
                            if sf_idx_in_row < num_sf_blocks_per_row:
                                elem_base = (
                                    sf_idx_in_row * MXFP4_SF_VEC_SIZE
                                    + thread_in_sf * Int32(8)
                                )
                                row_input = mInput[row_idx, None]
                                h0, h1, h2, h3 = ld_global_v4_u32(
                                    get_ptr_as_int64(row_input, elem_base)
                                )
                                if cutlass.const_expr(self.is_bfloat16):
                                    local_max = bfloat2_hmax_reduce_to_f32(
                                        bfloat2_max_abs_4(h0, h1, h2, h3)
                                    )
                                else:
                                    local_max = hmax_reduce_to_f32(
                                        half2_max_abs_4(h0, h1, h2, h3)
                                    )
                                global_max = reduce_max_4threads(local_max)
                                ue = float_to_ue8m0_fast(
                                    global_max * rcp_approx_ftz(Float32(6.0))
                                )
                                inv = ue8m0_to_inv_scale_fast(ue)
                                if cutlass.const_expr(self.is_bfloat16):
                                    s0, s1 = bfloat2_to_float2_scaled(h0, inv)
                                    s2, s3 = bfloat2_to_float2_scaled(h1, inv)
                                    s4, s5 = bfloat2_to_float2_scaled(h2, inv)
                                    s6, s7 = bfloat2_to_float2_scaled(h3, inv)
                                else:
                                    s0, s1 = half2_to_float2_scaled(h0, inv)
                                    s2, s3 = half2_to_float2_scaled(h1, inv)
                                    s4, s5 = half2_to_float2_scaled(h2, inv)
                                    s6, s7 = half2_to_float2_scaled(h3, inv)
                                packed_u32 = cvt_e2m1x8_f32(
                                    s0, s1, s2, s3, s4, s5, s6, s7
                                )
                                row_output = mOutput[row_idx, None]
                                out_base = sf_idx_in_row * (
                                    MXFP4_SF_VEC_SIZE // 2
                                ) + thread_in_sf * Int32(4)
                                st_global_u32(
                                    get_ptr_as_int64(row_output, out_base),
                                    packed_u32,
                                )
                                if thread_in_sf == Int32(0):
                                    sf_offset = self._compute_sf_offset(
                                        row_idx,
                                        sf_idx_in_row,
                                        padded_sf_cols,
                                    )
                                    mScales[sf_offset] = ue.to(Uint8)

                            # Padding columns (4T)
                            if cutlass.const_expr(
                                self.num_sf_blocks_per_row != self.padded_sf_cols
                            ):
                                if thread_in_sf == Int32(0):
                                    pad_col = num_sf_blocks_per_row + sf_idx_in_row
                                    while pad_col < padded_sf_cols:
                                        sf_offset = self._compute_sf_offset(
                                            row_idx, pad_col, padded_sf_cols
                                        )
                                        mScales[sf_offset] = Uint8(0)
                                        pad_col = pad_col + (num_sf_blocks_per_row)
                        else:
                            # 1T/SF: process data
                            if sf_idx_in_row < num_sf_blocks_per_row:
                                elem_base = sf_idx_in_row * MXFP4_SF_VEC_SIZE
                                row_input = mInput[row_idx, None]
                                if cutlass.const_expr(self.is_bfloat16):
                                    (
                                        _,
                                        scale_ue8m0,
                                        packed64_0,
                                        packed64_1,
                                    ) = process_mxfp4_block_bfloat(row_input, elem_base)
                                else:
                                    (
                                        _,
                                        scale_ue8m0,
                                        packed64_0,
                                        packed64_1,
                                    ) = process_mxfp4_block_half(row_input, elem_base)
                                sf_offset = self._compute_sf_offset(
                                    row_idx, sf_idx_in_row, padded_sf_cols
                                )
                                mScales[sf_offset] = scale_ue8m0
                                row_output = mOutput[row_idx, None]
                                out_base = sf_idx_in_row * (MXFP4_SF_VEC_SIZE // 2)
                                out_ptr0 = get_ptr_as_int64(row_output, out_base)
                                out_ptr1 = get_ptr_as_int64(
                                    row_output, out_base + Int32(8)
                                )
                                st_global_u64(out_ptr0, packed64_0)
                                st_global_u64(out_ptr1, packed64_1)

                            # Padding columns (1T)
                            if cutlass.const_expr(
                                self.num_sf_blocks_per_row != self.padded_sf_cols
                            ):
                                pad_col = num_sf_blocks_per_row + sf_idx_in_row
                                while pad_col < padded_sf_cols:
                                    sf_offset = self._compute_sf_offset(
                                        row_idx, pad_col, padded_sf_cols
                                    )
                                    mScales[sf_offset] = Uint8(0)
                                    pad_col = pad_col + threads_per_row

                row_batch_idx = row_batch_idx + grid_dim_x
                row_idx = row_batch_idx * rows_per_block + row_in_block

        # PDL: Signal that dependent kernels can start early
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# PyTorch Integration with TVM-FFI
# =============================================================================


# =============================================================================
# CuTe-DSL Kernel Class for the 128x4 Swizzled Layout — Tile Iteration (SM107)
# =============================================================================

# One 4-column group per tile, threads per CTA, persistent CTAs per SM.
_TILE128X4_COL_GROUPS = 1
_TILE128X4_THREADS = 256
_TILE128X4_BLOCKS_PER_SM = 4


def _use_sm107_tile128x4(m: int, k: int, elt_bytes: int) -> bool:
    """Route SM107 128x4 inputs to the tile kernel.

    Cold-L2 sweeps across input dtypes: the tile kernel wins (1.04-1.38x) once
    a row is at least 8 KiB and the input at least 16 MiB, or a 4 KiB row and a
    64 MiB input; below that the row kernel's full-row streaming has better
    DRAM locality than 256 B row segments (e.g. FP8 4096x4096 or BF16
    8192x2048 lose ~5%). K must also span at least 64 SF columns of tiles
    (K >= 2048 elements): FP32 16384x1024 meets the byte thresholds but loses.
    """
    if m < 1024 or k < 2048:
        return False
    row_bytes = k * elt_bytes
    total = m * row_bytes
    if row_bytes >= 8 << 10:
        return total >= 16 << 20
    return row_bytes >= 4 << 10 and total >= 64 << 20


class MXFP4QuantizeTile128x4Kernel:
    """
    MXFP4 quantization for the 128x4 scale layout, one 128-row x (4*G)-SF-column
    tile per CTA iteration; see MXFP8QuantizeTile128x4Kernel for the rationale.
    One lane per 32-element SF block (64 B of FP16/BF16 input, 16 B of FP4
    output); the tile's contiguous 512*G B of scales are staged in shared
    memory and written back with full-line stores. Loads are clamped rather
    than predicated; only stores are predicated.
    """

    def __init__(
        self,
        dtype: cutlass.Numeric,
        K: int,
        enable_pdl: bool = False,
        col_groups: int = 1,
    ):
        self.is_bfloat16 = dtype == cutlass.BFloat16
        self.enable_pdl = enable_pdl
        self.K = K
        assert K % MXFP4_SF_VEC_SIZE == 0
        self.num_sf_blocks_per_row = K // MXFP4_SF_VEC_SIZE
        self.padded_sf_cols = ((self.num_sf_blocks_per_row + 3) // 4) * 4
        self.sf_cols_per_tile = 4 * col_groups
        self.lanes_per_row = self.sf_cols_per_tile  # one lane per SF block
        assert WARP_SIZE % self.lanes_per_row == 0
        self.rows_per_warp = WARP_SIZE // self.lanes_per_row
        self.threads = _TILE128X4_THREADS
        self.rows_per_pass = (self.threads // WARP_SIZE) * self.rows_per_warp
        assert ROW_TILE_SIZE % self.rows_per_pass == 0
        self.passes = ROW_TILE_SIZE // self.rows_per_pass
        self.scale_tile_bytes = ROW_TILE_SIZE * self.sf_cols_per_tile
        self.col_tiles = (
            self.num_sf_blocks_per_row + self.sf_cols_per_tile - 1
        ) // self.sf_cols_per_tile

    @cute.jit
    def __call__(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        padded_M: Int32,
        num_blocks: Int32,
        stream,
    ):
        self.kernel(mInput, mOutput, mScales, M, padded_M).launch(
            grid=[num_blocks, 1, 1],
            block=[self.threads, 1, 1],
            max_number_threads=[self.threads, 1, 1],
            min_blocks_per_mp=_TILE128X4_BLOCKS_PER_SM,
            smem=self.scale_tile_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        padded_M: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()
        s_scales = smem.allocate_tensor(
            Uint8, cute.make_layout((self.scale_tile_bytes,)), byte_alignment=16
        )

        num_sf_blocks_per_row = Int32(self.num_sf_blocks_per_row)
        padded_sf_cols = Int32(self.padded_sf_cols)
        sf_cols_per_tile = self.sf_cols_per_tile
        lanes_per_row = self.lanes_per_row
        rows_per_warp = self.rows_per_warp
        rows_per_pass = self.rows_per_pass
        col_tiles = Int32(self.col_tiles)

        warp = tidx // WARP_SIZE
        lane = tidx % WARP_SIZE
        row_in_pass = warp * rows_per_warp + lane // lanes_per_row
        sf_col_in_tile = lane % lanes_per_row
        col_smem_off = (sf_col_in_tile % 4) + (sf_col_in_tile // 4) * 512

        num_tiles = (padded_M // ROW_TILE_SIZE) * col_tiles
        tile = bidx
        while tile < num_tiles:
            row_tile = tile // col_tiles
            col_tile = tile % col_tiles
            row0 = row_tile * ROW_TILE_SIZE
            sf_col0 = col_tile * sf_cols_per_tile
            sf_col = sf_col0 + sf_col_in_tile
            col_valid = sf_col < num_sf_blocks_per_row
            sf_col_load = cutlass.min(sf_col, num_sf_blocks_per_row - 1)
            elem_base = sf_col_load * MXFP4_SF_VEC_SIZE

            p = Int32(0)
            while p < self.passes:
                local_r = p * rows_per_pass + row_in_pass
                r = row0 + local_r
                row_valid = r < M
                r_load = cutlass.min(r, M - 1)
                row_input = mInput[r_load, None]
                if cutlass.const_expr(self.is_bfloat16):
                    _, scale_ue8m0, packed64_0, packed64_1 = process_mxfp4_block_bfloat(
                        row_input, elem_base
                    )
                else:
                    _, scale_ue8m0, packed64_0, packed64_1 = process_mxfp4_block_half(
                        row_input, elem_base
                    )
                if row_valid and col_valid:
                    row_output = mOutput[r, None]
                    out_base = sf_col_load * (MXFP4_SF_VEC_SIZE // 2)
                    st_global_u64(get_ptr_as_int64(row_output, out_base), packed64_0)
                    st_global_u64(
                        get_ptr_as_int64(row_output, out_base + Int32(8)), packed64_1
                    )
                else:
                    scale_ue8m0 = Uint8(0)
                s_off = (local_r % 32) * 16 + (local_r // 32) * 4 + col_smem_off
                s_scales[s_off] = scale_ue8m0
                p = p + 1

            cute.arch.barrier()
            base = compute_sf_index_swizzled_128x4_gpu(row0, sf_col0, padded_sf_cols)
            b = tidx
            while b < self.scale_tile_bytes:
                group_col0 = sf_col0 + (b // 512) * 4
                if group_col0 < padded_sf_cols:
                    mScales[base + b] = s_scales[b]
                b = b + self.threads
            cute.arch.barrier()
            tile = tile + grid_dim_x

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


_CUTE_DSL_MODULE = "mxfp4_quantize"


def _kernel_source_files() -> Tuple[str, ...]:
    """Source files whose content invalidates the on-disk kernel cache."""
    from ...cute_dsl import fp4_common
    from .. import quantization_cute_dsl_utils

    return (__file__, fp4_common.__file__, quantization_cute_dsl_utils.__file__)


@functools.cache
def _get_compiled_kernel_mxfp4_tile128x4(
    is_bfloat16: bool,
    K: int,
    enable_pdl: bool = False,
    col_groups: int = 1,
) -> Tuple[Callable, int]:
    """Get or compile the SM107 128x4 tile kernel. Returns (kernel, col_tiles)."""
    cutlass_dtype = cutlass.BFloat16 if is_bfloat16 else cutlass.Float16
    kernel_obj = MXFP4QuantizeTile128x4Kernel(
        cutlass_dtype, K, enable_pdl, col_groups=col_groups
    )
    sym_m = cute.sym_int()
    sym_scale_size = cute.sym_int()
    input_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype, (sym_m, K), stride_order=(1, 0), assumed_align=16
    )
    output_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_m, K // 2), stride_order=(1, 0), assumed_align=16
    )
    scales_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_scale_size,), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled_kernel = build_and_load_cute_dsl_kernel(
        _CUTE_DSL_MODULE,
        f"tile128x4g{col_groups}_bf16{int(is_bfloat16)}_k{K}_pdl{int(enable_pdl)}",
        lambda: cute.compile(
            kernel_obj,
            input_fake,
            output_fake,
            scales_fake,
            Int32(1),  # Dummy M
            Int32(128),  # Dummy padded_M
            Int32(1),  # Dummy num_blocks
            stream_fake,
            options="--enable-tvm-ffi",
        ),
        extra_key_files=_kernel_source_files(),
    )
    return compiled_kernel, kernel_obj.col_tiles


@functools.cache
def _get_compiled_kernel_mxfp4(
    is_bfloat16: bool,
    K: int,
    sf_layout: int = SF_LAYOUT_128x4,
    enable_pdl: bool = False,
    use_4t_per_sf: bool = False,
) -> Tuple[Callable, int]:
    """
    Get or compile MXFP4 kernel with TVM-FFI.

    Cached by (K, dtype, sf_layout, pdl, use_4t_per_sf) - M-agnostic,
    device-independent compilation.

    Returns:
        For linear layout: (compiled_kernel, sf_blocks_per_tb)
        For swizzled layout: (compiled_kernel, rows_per_block)
    """
    cutlass_dtype = cutlass.BFloat16 if is_bfloat16 else cutlass.Float16

    # Use symbolic M for dynamic batch sizes
    sym_m = cute.sym_int()
    sym_scale_size = cute.sym_int()

    # Common fake tensors
    input_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype, (sym_m, K), stride_order=(1, 0), assumed_align=16
    )
    output_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_m, K // 2), stride_order=(1, 0), assumed_align=16
    )
    scales_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_scale_size,), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    if sf_layout == SF_LAYOUT_LINEAR:
        linear_obj = MXFP4QuantizeLinearKernel(
            cutlass_dtype, K, enable_pdl, use_4t_per_sf
        )

        compiled_kernel = build_and_load_cute_dsl_kernel(
            _CUTE_DSL_MODULE,
            f"linear_bf16{int(is_bfloat16)}_k{K}_pdl{int(enable_pdl)}_4t{int(use_4t_per_sf)}",
            lambda: cute.compile(
                linear_obj,
                input_fake,
                output_fake,
                scales_fake,
                Int32(1),  # Dummy M
                Int32(1),  # Dummy total_sf_blocks
                Int32(1),  # Dummy num_blocks
                stream_fake,
                options="--enable-tvm-ffi",
            ),
            extra_key_files=_kernel_source_files(),
        )

        return compiled_kernel, linear_obj.SF_BLOCKS_PER_TB
    else:
        swizzled_obj = MXFP4QuantizeSwizzledKernel(
            cutlass_dtype, K, enable_pdl, use_4t_per_sf, sf_layout=sf_layout
        )

        compiled_kernel = build_and_load_cute_dsl_kernel(
            _CUTE_DSL_MODULE,
            f"swizzled_bf16{int(is_bfloat16)}_k{K}_sf{sf_layout}"
            f"_pdl{int(enable_pdl)}_4t{int(use_4t_per_sf)}",
            lambda: cute.compile(
                swizzled_obj,
                input_fake,
                output_fake,
                scales_fake,
                Int32(1),  # Dummy M
                Int32(128),  # Dummy padded_M
                Int32(1),  # Dummy num_blocks
                stream_fake,
                options="--enable-tvm-ffi",
            ),
            extra_key_files=_kernel_source_files(),
        )

        return compiled_kernel, swizzled_obj.rows_per_block


def mxfp4_quantize_cute_dsl(
    input: torch.Tensor,
    sf_layout: int = SF_LAYOUT_128x4,
    enable_pdl: bool | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Quantize input tensor to MXFP4 format using the CuTe-DSL kernel.

    GPU implementation with dual-path optimization:

    - **LINEAR layout**: flat SF-block iteration with adaptive 1T/4T per
      SF block.  4T/SF is used on low-SM GPUs (<=80 SMs) for coalesced
      memory access; 1T/SF on high-SM GPUs where enough SMs generate
      sufficient outstanding memory requests.
    - **SWIZZLED layout**: row-based iteration with a padding fast path.

    The kernel is compiled once per ``(K, dtype, sf_layout, pdl, use_4t)``
    tuple and handles varying ``M`` (batch size) at runtime without
    recompilation.

    Parameters
    ----------
    input : torch.Tensor
        Input tensor of shape ``[M, K]`` with dtype fp16/bf16.
    sf_layout : int
        Scale-factor layout (``0=128x4``, ``1=8x4``, ``2=linear``).
    enable_pdl : bool, optional
        Whether to enable Programmatic Dependent Launch.  Auto-detected
        from device capability (SM >= 9.0) when ``None``.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(fp4_tensor, scale_tensor)`` where ``fp4_tensor`` is the
        quantized tensor of shape ``[M, K/2]`` with dtype ``uint8`` and
        ``scale_tensor`` are the UE8M0 scale factors (``uint8``). Linear
        output has shape ``[M, K/32]``; swizzled output has shape
        ``[padded_rows, padded_scale_columns]``.
    """
    from ...utils import device_support_pdl, get_compute_capability

    _valid_sf_layouts = (SF_LAYOUT_128x4, SF_LAYOUT_8x4, SF_LAYOUT_LINEAR)
    assert sf_layout in _valid_sf_layouts, (
        f"sf_layout must be one of {_valid_sf_layouts}, got {sf_layout}"
    )
    assert input.dtype in (torch.float16, torch.bfloat16), (
        f"Input dtype must be float16 or bfloat16, got {input.dtype}"
    )
    assert input.is_cuda, "Input must be on CUDA device"

    enable_pdl = device_support_pdl(input.device) if enable_pdl is not False else False

    if input.dim() > 2:
        m = input.numel() // input.shape[-1]
        k = input.shape[-1]
        input = input.reshape(m, k)
    else:
        m, k = input.shape

    assert k % MXFP4_SF_VEC_SIZE == 0, (
        f"K ({k}) must be divisible by MXFP4_SF_VEC_SIZE={MXFP4_SF_VEC_SIZE}"
    )

    input = input.contiguous()
    is_bfloat16 = input.dtype == torch.bfloat16

    num_sm = get_num_sm(input.device)
    is_sm107 = get_compute_capability(input.device) == (10, 7)
    blocks_per_sm = _BLOCKS_PER_SM
    # Two persistent CTAs per SM pay off only from 32M elements up (1-4%);
    # at 16M it costs ~3% and below that it is noise, so keep the default there.
    if input.dtype in (torch.float16, torch.bfloat16) and m * k >= 1 << 25 and is_sm107:
        # Rubin cold-L2 sweeps favor fewer persistent CTAs; keep the original
        # launch bounds and the small-input/other-architecture policies.
        blocks_per_sm = 2
    target_grid = num_sm * blocks_per_sm

    num_sf_blocks_per_row = k // MXFP4_SF_VEC_SIZE
    padded_m, padded_sf_cols = _mxfp4_scale_output_shape(m, k, sf_layout)

    # Use 4T/SF on low-SM-count GPUs for better memory coalescing.
    # On GPUs with many SMs (B200, RTX 5090), 1T/SF is faster because
    # enough SMs generate sufficient outstanding memory requests.
    # On GPUs with few SMs (DGX Spark), 4T/SF's coalesced access is needed.
    use_4t = num_sm <= _LOW_SM_THRESHOLD

    with torch.cuda.device(input.device):
        kernel_fn, block_unit = _get_compiled_kernel_mxfp4(
            is_bfloat16, k, sf_layout, enable_pdl, use_4t
        )

        if sf_layout == SF_LAYOUT_LINEAR:
            total_sf_blocks = m * num_sf_blocks_per_row
            scale_output_size = total_sf_blocks

            sf_blocks_per_tb = block_unit
            num_blocks = min(
                (total_sf_blocks + sf_blocks_per_tb - 1) // sf_blocks_per_tb,
                target_grid,
            )

            fp4_output = torch.empty(m, k // 2, dtype=torch.uint8, device=input.device)
            scale_output = torch.empty(
                scale_output_size, dtype=torch.uint8, device=input.device
            )

            kernel_fn(input, fp4_output, scale_output, m, total_sf_blocks, num_blocks)
        else:
            scale_output_size = padded_m * padded_sf_cols

            use_tile = (
                is_sm107
                and sf_layout == SF_LAYOUT_128x4
                and _use_sm107_tile128x4(m, k, input.element_size())
            )
            if use_tile:
                # SM107 only: 128-row tiles with shared-memory-staged scales.
                kernel_fn, col_tiles = _get_compiled_kernel_mxfp4_tile128x4(
                    is_bfloat16, k, enable_pdl, _TILE128X4_COL_GROUPS
                )
                num_blocks = min(
                    (padded_m // ROW_TILE_SIZE) * col_tiles,
                    num_sm * _TILE128X4_BLOCKS_PER_SM,
                )
            else:
                rows_per_block = block_unit
                num_blocks = min(
                    (padded_m + rows_per_block - 1) // rows_per_block,
                    target_grid,
                )

            fp4_output = torch.empty(m, k // 2, dtype=torch.uint8, device=input.device)
            scale_output = torch.empty(
                scale_output_size, dtype=torch.uint8, device=input.device
            )

            kernel_fn(input, fp4_output, scale_output, m, padded_m, num_blocks)

    scale_output = scale_output.reshape(padded_m, padded_sf_cols)

    return fp4_output, scale_output


__all__ = [
    "SF_LAYOUT_128x4",
    "SF_LAYOUT_8x4",
    "SF_LAYOUT_LINEAR",
    "MXFP4QuantizeLinearKernel",
    "MXFP4QuantizeSwizzledKernel",
    "mxfp4_quantize_cute_dsl",
    "_get_compiled_kernel_mxfp4",
]
