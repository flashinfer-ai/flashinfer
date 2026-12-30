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

NVFP4 Quantization using CuTe-DSL
=================================

NVFP4 quantization kernel using CuTe-DSL.
Supports multiple scale factor layouts: swizzled 128x4, swizzled 8x4, and linear.

Dual-path optimization following the MXFP4 pattern:
- Linear layout: flat SF-block iteration for 100% thread utilization
- Swizzled layout: row-based iteration with multi-row / column-loop paths

Key differences from MXFP4:
- sf_vec_size=16 (vs 32 for MXFP4)
- E4M3 scale factors (vs UE8M0 for MXFP4)
- User-provided global_scale (vs auto-computed for MXFP4)
- 3 layouts: 128x4, 8x4, linear (vs 128x4, linear for MXFP4)
"""

import functools
import os
from typing import Callable, Optional, Tuple, Union, cast

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from ...cute_dsl.fp4_common import (
    block_reduce,
    fdiv_rn,
    fmax_f32,
    fmin_f32,
    bfloat2_hmax2,
    cvt_e2m1x8_f32,
    get_ptr_as_int64,
    get_smem_ptr_as_int32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    rcp_approx_ftz,
    st_global_u32,
    st_global_u64,
    st_global_v4_u32,
    st_shared_u8,
    warp_reduce,
)
from ...utils import get_device_sm_count
from ..nvfp4_quantization_utils import (
    nvfp4_4over6_cache_key,
    _UNSET,
    NVFP44Over6Config,
    nvfp4_4over6_fp8_input_error,
    resolve_nvfp4_4over6,
    env_flag_enabled as _env_flag_enabled,
)
from ..quantization_cute_dsl_utils import (
    FLOAT32_MAX,
    NVFP4_SF_VEC_SIZE,
    WARP_SIZE,
    ROW_TILE_SIZE,
    compute_sf_index_swizzled_128x4_gpu,
    compute_sf_index_swizzled_8x4_gpu,
    compute_sf_index_linear_gpu,
    half2_max_abs_8 as half2_max_abs_8_fn,
    bfloat2_max_abs_8 as bfloat2_max_abs_8_fn,
    hmax_reduce_to_f32,
    bfloat2_hmax_reduce_to_f32,
    half2x8_to_e2m1x16_packed,
    bfloat2x8_to_e2m1x16_packed,
    process_nvfp4_block_half,
    process_nvfp4_block_bfloat,
    _quantize_nvfp4_from_h2x8_bfloat,
    _quantize_nvfp4_from_h2x8_half,
    process_nvfp4_block_bfloat_smooth,
    process_nvfp4_block_fp8,
    process_nvfp4_silu_block_half,
    process_nvfp4_silu_block_bfloat,
    _nvfp4_standard_quant_from_amax,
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


def _nvfp4_sf_blocks_per_thread(is_fp8: bool, K: int) -> int:
    """SF blocks each thread quantizes per step in the vector kernels.

    FP16/BF16 blocks are 32 B (two 16 B loads per thread). FP8 blocks are 16 B,
    so pairing two adjacent blocks restores the same bytes in flight per
    thread. Pairing needs an even number of SF blocks per row so a pair never
    straddles a row. Enabled only on SM107 (``pair_fp8_blocks``); other
    architectures keep one block per thread.
    """
    return 2 if (is_fp8 and K % (2 * NVFP4_SF_VEC_SIZE) == 0) else 1


def _compute_optimal_threads(K: int) -> int:
    """
    Compute optimal thread count for 100% utilization in the swizzled kernel.

    For NVFP4, each thread processes 1 SF block (16 elements), so:
        threads_per_row = K / 16

    We want num_threads to be a multiple of threads_per_row so that
    rows_per_block = num_threads / threads_per_row is an integer.

    We prefer LARGER thread counts (up to _MAX_THREADS) for better occupancy.

    If threads_per_row > _MAX_THREADS, we use _MAX_THREADS with a column loop.

    Args:
        K: Number of columns (must be divisible by 16)

    Returns:
        Optimal number of threads per block
    """
    threads_per_row = K // NVFP4_SF_VEC_SIZE  # K / 16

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


@cute.jit
def _dispatch_process_nvfp4_block(
    row_input,
    elem_base: Int32,
    global_scale: Float32,
    row_amax: Float32,
    K: int,
    is_bfloat16: bool,
    is_fp8: bool,
    silu_and_mul: bool,
    disable_fp4_quant_fast_math: bool,
    nvfp4_4over6_config: NVFP44Over6Config | None,
):
    """Dispatch one NVFP4 block by dtype and optional SwiGLU fusion."""
    if cutlass.const_expr(silu_and_mul):
        if cutlass.const_expr(is_bfloat16):
            return process_nvfp4_silu_block_bfloat(
                row_input,
                elem_base,
                Int32(K),
                global_scale,
                disable_fp4_quant_fast_math,
                nvfp4_4over6_config,
                row_amax,
            )
        else:
            return process_nvfp4_silu_block_half(
                row_input,
                elem_base,
                Int32(K),
                global_scale,
                disable_fp4_quant_fast_math,
                nvfp4_4over6_config,
                row_amax,
            )
    else:
        if cutlass.const_expr(is_fp8):
            return process_nvfp4_block_fp8(
                row_input, elem_base, global_scale, disable_fp4_quant_fast_math
            )
        elif cutlass.const_expr(is_bfloat16):
            return process_nvfp4_block_bfloat(
                row_input,
                elem_base,
                global_scale,
                disable_fp4_quant_fast_math,
                nvfp4_4over6_config,
                row_amax,
            )
        else:
            return process_nvfp4_block_half(
                row_input,
                elem_base,
                global_scale,
                disable_fp4_quant_fast_math,
                nvfp4_4over6_config,
                row_amax,
            )


# =============================================================================
# CuTe-DSL Kernel Class for Linear Layout — Flat SF-Block Iteration
# =============================================================================


class NVFP4QuantizeLinearKernel:
    """
    NVFP4 quantization kernel optimized for LINEAR layout.

    Uses flat SF-block iteration for efficient memory access. Row and
    column indices are derived from the flat SF index via integer division.

    No padding passes are needed since for linear layout:
    - padded_m == m (no row padding)
    - padded_sf_cols == num_sf_blocks_per_row (no column padding)

    This kernel is M-agnostic: M-dependent values are passed at runtime.
    Each thread handles one SF block (16 elements) per step for FP16/BF16 and
    two strided blocks for FP8 (see ``_nvfp4_sf_blocks_per_thread``).
    """

    WARPS_PER_BLOCK = _LINEAR_WARPS_PER_BLOCK
    SF_BLOCKS_PER_TB = _LINEAR_SF_BLOCKS_PER_TB

    def __init__(
        self,
        dtype: cutlass.Numeric,
        K: int,
        enable_pdl: bool = False,
        disable_fp4_quant_fast_math: bool = False,
        nvfp4_4over6_config: NVFP44Over6Config | None = None,
        silu_and_mul: bool = False,
        pair_fp8_blocks: bool = False,
    ):
        self.dtype = dtype
        self.K = K
        self.is_bfloat16 = dtype == cutlass.BFloat16
        self.is_fp8 = dtype == cutlass.Float8E4M3FN
        self.enable_pdl = enable_pdl
        self.disable_fp4_quant_fast_math = disable_fp4_quant_fast_math
        self.nvfp4_4over6_config = nvfp4_4over6_config
        # SwiGLU uses a 2*K-wide input and does not support FP8.
        self.silu_and_mul = silu_and_mul
        assert not (silu_and_mul and self.is_fp8), (
            "SwiGLU fusion does not support fp8 input"
        )

        assert K % NVFP4_SF_VEC_SIZE == 0
        self.num_sf_blocks_per_row = K // NVFP4_SF_VEC_SIZE
        # FP8 input is one byte per element, so a 16-element SF block is a
        # single 16 B load; pair two adjacent blocks per thread so each thread
        # keeps two independent loads in flight (see _nvfp4_sf_blocks_per_thread).
        self.sf_blocks_per_thread = _nvfp4_sf_blocks_per_thread(
            self.is_fp8 and pair_fp8_blocks, K
        )
        self.sf_blocks_per_tb = self.SF_BLOCKS_PER_TB * self.sf_blocks_per_thread

    @cute.jit
    def _store_block(
        self,
        mScales: cute.Tensor,
        row_output,
        row_idx: Int32,
        col_idx: Int32,
        num_sf_blocks_per_row: Int32,
        scale_fp8,
        packed64,
    ):
        sf_offset = compute_sf_index_linear_gpu(row_idx, col_idx, num_sf_blocks_per_row)
        mScales[sf_offset] = scale_fp8
        # Store 8 bytes (16 FP4 values = 1 x st.global.u64)
        out_base = col_idx * (NVFP4_SF_VEC_SIZE // 2)
        out_ptr = get_ptr_as_int64(row_output, out_base)
        st_global_u64(out_ptr, packed64)

    @cute.jit
    def _process_block(
        self, row_input, elem_base: Int32, global_scale: Float32, row_amax: Float32
    ):
        """Quantize one 16-element block, optionally fusing silu(gate) * up.

        For the SwiGLU path the up block sits self.K columns after the gate
        block in the same (2*K-wide) input row.
        """
        return _dispatch_process_nvfp4_block(
            row_input,
            elem_base,
            global_scale,
            row_amax,
            self.K,
            self.is_bfloat16,
            self.is_fp8,
            self.silu_and_mul,
            self.disable_fp4_quant_fast_math,
            self.nvfp4_4over6_config,
        )

    @cute.jit
    def __call__(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        total_sf_blocks: Int32,
        num_blocks: Int32,
        global_scale: Union[Float32, cute.Tensor],
        stream,
    ):
        threads_per_block = self.WARPS_PER_BLOCK * WARP_SIZE

        self.kernel(mInput, mOutput, mScales, M, total_sf_blocks, global_scale).launch(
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
        global_scale: Union[Float32, cute.Tensor],
    ):
        """
        NVFP4 quantization with flat SF-block iteration for linear layout.

        Each thread handles one SF block (16 elements). Row and column
        indices are derived from the flat SF index.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        # Device scales stay pointer-loaded; host scales arrive as launch arguments.
        if cutlass.const_expr(isinstance(global_scale, cute.Tensor)):
            global_scale_value = Float32(global_scale[Int32(0)])
        else:
            global_scale_value = global_scale
        row_amax = Float32(0.0)

        num_sf_blocks_per_row = self.num_sf_blocks_per_row
        bpt = self.sf_blocks_per_thread
        units_per_tb = self.SF_BLOCKS_PER_TB
        stride = grid_dim_x * units_per_tb * bpt

        # Each TB covers bpt * SF_BLOCKS_PER_TB blocks per step; a thread takes
        # blocks tidx and tidx + SF_BLOCKS_PER_TB of that group. Striding (rather
        # than adjacent blocks) keeps consecutive threads on consecutive
        # columns, so both the FP4 and the scale stores stay coalesced.
        sf_idx = bidx * units_per_tb * bpt + tidx

        while sf_idx < total_sf_blocks:
            row_idx = sf_idx // num_sf_blocks_per_row
            col_idx = sf_idx % num_sf_blocks_per_row
            row_input = mInput[row_idx, None]
            row_output = mOutput[row_idx, None]

            if cutlass.const_expr(bpt == 2):
                sf_idx1 = sf_idx + units_per_tb
                do_second = sf_idx1 < total_sf_blocks
                # Clamp so the second load is always in bounds; its store is
                # predicated on do_second.
                sf_idx1c = cutlass.min(sf_idx1, total_sf_blocks - 1)
                row_idx1 = sf_idx1c // num_sf_blocks_per_row
                col_idx1 = sf_idx1c % num_sf_blocks_per_row
                row_input1 = mInput[row_idx1, None]
                # Issue both loads before either store so they overlap.
                scale0, packed0 = self._process_block(
                    row_input, col_idx * NVFP4_SF_VEC_SIZE, global_scale_value, row_amax
                )
                scale1, packed1 = self._process_block(
                    row_input1,
                    col_idx1 * NVFP4_SF_VEC_SIZE,
                    global_scale_value,
                    row_amax,
                )
                self._store_block(
                    mScales,
                    row_output,
                    row_idx,
                    col_idx,
                    num_sf_blocks_per_row,
                    scale0,
                    packed0,
                )
                if do_second:
                    row_output1 = mOutput[row_idx1, None]
                    self._store_block(
                        mScales,
                        row_output1,
                        row_idx1,
                        col_idx1,
                        num_sf_blocks_per_row,
                        scale1,
                        packed1,
                    )
            else:
                scale_fp8, packed64 = self._process_block(
                    row_input, col_idx * NVFP4_SF_VEC_SIZE, global_scale_value, row_amax
                )
                self._store_block(
                    mScales,
                    row_output,
                    row_idx,
                    col_idx,
                    num_sf_blocks_per_row,
                    scale_fp8,
                    packed64,
                )

            sf_idx = sf_idx + stride

        # PDL: Signal that dependent kernels can start early
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# CuTe-DSL Kernel Class for Swizzled Layout — Row-Based Iteration
# =============================================================================


class NVFP4QuantizeSwizzledKernel:
    """
    NVFP4 quantization kernel optimized for SWIZZLED (128x4 or 8x4) layout.

    Key optimizations:
    - Multi-row processing: threads process multiple rows per block when K is small
    - Row-based iteration with grid-stride loop
    - Padding row fast path - only zero out scale factors

    Thread utilization optimization:
    - Dynamic thread count based on K for 100% thread utilization
    - For small K: Multiple rows processed per block iteration
    - For large K: Single row with column loop

    For NVFP4, each thread processes 1 SF block (16 elements) independently,
    so threads_per_row = num_sf_blocks_per_row = K/16. FP8 input pairs two
    strided blocks per thread (threads_per_row = K/32) so each thread keeps
    two 16 B loads in flight; see ``_nvfp4_sf_blocks_per_thread``.

    This kernel is M-agnostic: M-dependent values (M, padded_M) are passed
    at runtime.
    """

    def __init__(
        self,
        dtype: cutlass.Numeric,
        K: int,
        sf_layout: int = SF_LAYOUT_128x4,
        enable_pdl: bool = False,
        disable_fp4_quant_fast_math: bool = False,
        nvfp4_4over6_config: NVFP44Over6Config | None = None,
        silu_and_mul: bool = False,
        smooth_quant: bool = False,
        pair_fp8_blocks: bool = False,
    ):
        self.dtype = dtype
        self.K = K
        self.is_bfloat16 = dtype == cutlass.BFloat16
        self.is_fp8 = dtype == cutlass.Float8E4M3FN
        self.enable_pdl = enable_pdl
        self.disable_fp4_quant_fast_math = disable_fp4_quant_fast_math
        self.nvfp4_4over6_config = nvfp4_4over6_config
        self.sf_layout = sf_layout
        self.sf_is_128x4 = sf_layout == SF_LAYOUT_128x4
        self.sf_is_8x4 = sf_layout == SF_LAYOUT_8x4
        # SwiGLU uses a 2*K-wide input and does not support FP8.
        self.silu_and_mul = silu_and_mul
        self.smooth_quant = smooth_quant
        assert not (silu_and_mul and self.is_fp8), (
            "SwiGLU fusion does not support fp8 input"
        )
        assert not (smooth_quant and (not self.is_bfloat16 or silu_and_mul)), (
            "smooth quantization requires plain BF16 input"
        )

        assert K % NVFP4_SF_VEC_SIZE == 0
        self.num_sf_blocks_per_row = K // NVFP4_SF_VEC_SIZE
        self.padded_sf_cols = ((self.num_sf_blocks_per_row + 3) // 4) * 4

        # Compute optimal thread count for 100% utilization
        # FP8 pairs two adjacent SF blocks per thread (see
        # _nvfp4_sf_blocks_per_thread); FP16/BF16 keep one block per thread.
        self.sf_blocks_per_thread = _nvfp4_sf_blocks_per_thread(
            self.is_fp8 and pair_fp8_blocks, K
        )
        self.threads_per_row = self.num_sf_blocks_per_row // self.sf_blocks_per_thread
        self.num_threads = _compute_optimal_threads(K // self.sf_blocks_per_thread)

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
    ) -> Int32:
        """Compute scale factor offset based on layout (compile-time dispatch)."""
        if cutlass.const_expr(self.sf_is_128x4):
            return compute_sf_index_swizzled_128x4_gpu(row_idx, col_idx, padded_cols)
        else:
            return compute_sf_index_swizzled_8x4_gpu(row_idx, col_idx, padded_cols)

    @cute.jit
    def _store_block(
        self,
        mScales: cute.Tensor,
        row_output,
        row_idx: Int32,
        col_idx: Int32,
        padded_sf_cols: Int32,
        scale_fp8,
        packed64,
    ):
        sf_offset = self._compute_sf_offset(row_idx, col_idx, padded_sf_cols)
        mScales[sf_offset] = scale_fp8
        # Store 8 bytes (16 FP4 values = 1 x st.global.u64)
        out_base = col_idx * (NVFP4_SF_VEC_SIZE // 2)
        out_ptr = get_ptr_as_int64(row_output, out_base)
        st_global_u64(out_ptr, packed64)

    @cute.jit
    def _quantize_blocks(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        pre_quant_scale,
        row_idx: Int32,
        col0: Int32,
        col1: Int32,
        do_second,
        padded_sf_cols: Int32,
        global_scale: Float32,
        row_amax: Float32,
    ):
        """Quantize block col0 and, when pairing, block col1 (stored iff do_second).

        col1 must be in bounds even when do_second is false (callers clamp it),
        so both loads can be issued unconditionally and overlap.
        """
        row_input = mInput[row_idx, None]
        row_output = mOutput[row_idx, None]
        if cutlass.const_expr(self.sf_blocks_per_thread == 2):
            scale0, packed0 = self._process_block(
                row_input,
                pre_quant_scale,
                col0 * NVFP4_SF_VEC_SIZE,
                global_scale,
                row_amax,
            )
            scale1, packed1 = self._process_block(
                row_input,
                pre_quant_scale,
                col1 * NVFP4_SF_VEC_SIZE,
                global_scale,
                row_amax,
            )
            self._store_block(
                mScales, row_output, row_idx, col0, padded_sf_cols, scale0, packed0
            )
            if do_second:
                self._store_block(
                    mScales, row_output, row_idx, col1, padded_sf_cols, scale1, packed1
                )
        else:
            scale_fp8, packed64 = self._process_block(
                row_input,
                pre_quant_scale,
                col0 * NVFP4_SF_VEC_SIZE,
                global_scale,
                row_amax,
            )
            self._store_block(
                mScales, row_output, row_idx, col0, padded_sf_cols, scale_fp8, packed64
            )

    @cute.jit
    def _process_block(
        self,
        row_input,
        pre_quant_scale,
        elem_base: Int32,
        global_scale: Float32,
        row_amax: Float32,
    ):
        """Quantize one 16-element block, optionally fusing silu(gate) * up.

        For the SwiGLU path the up block sits self.K columns after the gate
        block in the same (2*K-wide) input row.
        """
        if cutlass.const_expr(self.smooth_quant):
            return process_nvfp4_block_bfloat_smooth(
                row_input,
                pre_quant_scale,
                elem_base,
                global_scale,
                self.disable_fp4_quant_fast_math,
                self.nvfp4_4over6_config,
                row_amax,
            )
        return _dispatch_process_nvfp4_block(
            row_input,
            elem_base,
            global_scale,
            row_amax,
            self.K,
            self.is_bfloat16,
            self.is_fp8,
            self.silu_and_mul,
            self.disable_fp4_quant_fast_math,
            self.nvfp4_4over6_config,
        )

    @cute.jit
    def __call__(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        padded_M: Int32,
        num_blocks: Int32,
        global_scale: Union[Float32, cute.Tensor],
        pre_quant_scale: cute.Tensor,
        stream,
    ):
        self.kernel(
            mInput,
            mOutput,
            mScales,
            M,
            padded_M,
            global_scale,
            pre_quant_scale,
        ).launch(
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
        global_scale: Union[Float32, cute.Tensor],
        pre_quant_scale: cute.Tensor,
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

        # Device scales stay pointer-loaded; host scales arrive as launch arguments.
        if cutlass.const_expr(isinstance(global_scale, cute.Tensor)):
            global_scale_value = Float32(global_scale[Int32(0)])
        else:
            global_scale_value = global_scale
        row_amax = Float32(0.0)

        # Compile-time constants
        num_sf_blocks_per_row = self.num_sf_blocks_per_row
        padded_sf_cols = self.padded_sf_cols
        threads_per_row = self.threads_per_row
        rows_per_block = self.rows_per_block
        bpt = self.sf_blocks_per_thread

        if cutlass.const_expr(self.needs_col_loop):
            # Large K path: single row per block iteration with column loop
            # Each thread maps to one SF block; threads stride over columns
            num_threads = self.num_threads

            row_idx = bidx
            while row_idx < padded_M:
                is_padding_row = row_idx >= M

                if is_padding_row:
                    # Fast path: padding row - only zero out scale factors
                    sf_col_idx = tidx
                    while sf_col_idx < padded_sf_cols:
                        sf_offset = self._compute_sf_offset(
                            row_idx, sf_col_idx, padded_sf_cols
                        )
                        mScales[sf_offset] = Uint8(0)
                        sf_col_idx = sf_col_idx + num_threads
                else:
                    # Normal path: process actual data row with column loop.
                    # A thread takes columns tidx and tidx + num_threads per
                    # step (strided, to keep stores coalesced across the warp).
                    sf_col_idx = tidx
                    while sf_col_idx < num_sf_blocks_per_row:
                        col1 = sf_col_idx + num_threads
                        do_second = col1 < num_sf_blocks_per_row
                        col1c = cutlass.min(col1, num_sf_blocks_per_row - 1)
                        self._quantize_blocks(
                            mInput,
                            mOutput,
                            mScales,
                            pre_quant_scale,
                            row_idx,
                            sf_col_idx,
                            col1c,
                            do_second,
                            padded_sf_cols,
                            global_scale_value,
                            row_amax,
                        )
                        sf_col_idx = sf_col_idx + num_threads * bpt

                    # Handle padding columns for this row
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
            # Thread mapping: tidx -> (row_in_block, sf_idx_in_row)
            row_in_block = tidx // threads_per_row
            lane_in_row = tidx % threads_per_row
            # This thread's SF blocks: lane and (when pairing) lane + threads_per_row.
            sf_idx_in_row = lane_in_row

            # Grid-stride loop over row batches
            row_batch_idx = bidx
            # Initialize row_idx before while loop (CuTe DSL requires variables
            # modified in while loops to be defined before the loop)
            row_idx = row_batch_idx * rows_per_block + row_in_block
            while row_batch_idx * rows_per_block < padded_M:
                if row_idx < padded_M:
                    is_padding_row = row_idx >= M

                    if is_padding_row:
                        # Fast path: padding row - zero out ALL padded_sf_cols
                        # Thread-stride loop since padded_sf_cols may exceed
                        # threads_per_row (e.g. K=32: threads_per_row=2,
                        # padded_sf_cols=4)
                        local_sf_idx = lane_in_row
                        while local_sf_idx < padded_sf_cols:
                            sf_offset = self._compute_sf_offset(
                                row_idx, local_sf_idx, padded_sf_cols
                            )
                            mScales[sf_offset] = Uint8(0)
                            local_sf_idx = local_sf_idx + threads_per_row
                    else:
                        # Normal path: process actual data
                        if sf_idx_in_row < num_sf_blocks_per_row:
                            self._quantize_blocks(
                                mInput,
                                mOutput,
                                mScales,
                                pre_quant_scale,
                                row_idx,
                                sf_idx_in_row,
                                sf_idx_in_row + threads_per_row,
                                sf_idx_in_row + threads_per_row < num_sf_blocks_per_row,
                                padded_sf_cols,
                                global_scale_value,
                                row_amax,
                            )

                        # Handle padding SF columns for this row
                        # Thread-stride loop starting from first padding column
                        if cutlass.const_expr(
                            self.num_sf_blocks_per_row != self.padded_sf_cols
                        ):
                            pad_col = num_sf_blocks_per_row + lane_in_row
                            while pad_col < padded_sf_cols:
                                sf_offset = self._compute_sf_offset(
                                    row_idx, pad_col, padded_sf_cols
                                )
                                mScales[sf_offset] = Uint8(0)
                                pad_col = pad_col + threads_per_row

                row_batch_idx = row_batch_idx + grid_dim_x
                # Update row_idx for next iteration
                row_idx = row_batch_idx * rows_per_block + row_in_block

        # PDL: Signal that dependent kernels can start early
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# CuTe-DSL Kernel Class for Per-Token Activation Quantization
# =============================================================================


_PER_TOKEN_THREADS = 128
_PER_TOKEN_MAX_THREADS = 512
# 8 x 32-bit words per 16-element block kept in registers between the amax
# pass and the quantisation pass; 8 blocks = 64 registers of row data.
_PER_TOKEN_MAX_REG_BLOCKS = 8
# Up to _PER_TOKEN_LATENCY_MAX_M rows the launch is latency-bound (<= ~2 CTAs
# per SM) and a wide CTA that streams the whole row in one pass wins. Between
# _PER_TOKEN_LATENCY_MAX_M and _PER_TOKEN_WIDE_MAX_M a mid-width CTA balances
# per-row latency and SM occupancy; above _PER_TOKEN_WIDE_MAX_M narrow CTAs
# (starting at 64 threads, up to 5 register blocks/thread) maximize throughput.
_PER_TOKEN_LATENCY_MAX_M = 256
_PER_TOKEN_WIDE_MAX_M = 1024
_PER_TOKEN_SUBWARP_WIDE_MIN_M = 4096
_PER_TOKEN_THROUGHPUT_BLOCKS = 5
# 4over6 with >= 3 register-resident blocks/thread needs ~75-80 registers;
# capping occupancy at 768 threads/SM avoids 64-reg spills on Blackwell (except
# partial multi-warp rows with <= 4 blocks/thread, where 1024 threads/SM wins).
_PER_TOKEN_4OVER6_SPILL_FREE_THREADS_PER_SM = 768


def _per_token_target_threads_per_sm(
    num_sf_blocks_per_row: int,
    threads_per_row: int,
    nvfp4_4over6_config: NVFP44Over6Config | None,
) -> int:
    """Select the SM thread budget (64 vs 80 regs/thread) for per-token quantization."""
    blocks_per_thread = (num_sf_blocks_per_row + threads_per_row - 1) // threads_per_row
    if (
        nvfp4_4over6_config is not None
        and 3 <= blocks_per_thread <= _PER_TOKEN_MAX_REG_BLOCKS
        and not (
            threads_per_row > WARP_SIZE
            and blocks_per_thread <= 4
            and num_sf_blocks_per_row % threads_per_row != 0
        )
    ):
        return _PER_TOKEN_4OVER6_SPILL_FREE_THREADS_PER_SM
    return _MAX_THREADS_PER_BLOCK


def _per_token_cta_config(
    k: int, m: int, strict_4over6: bool = False
) -> Tuple[int, int]:
    """Return ``(threads, threads_per_row)`` for per-token quantization."""
    if "FLASHINFER_NVFP4_PER_TOKEN_THREADS" in os.environ:
        threads = int(os.environ["FLASHINFER_NVFP4_PER_TOKEN_THREADS"])
        return threads, threads
    return _per_token_cta_config_default(k, m, strict_4over6)


@functools.lru_cache(maxsize=None)
def _per_token_cta_config_default(
    k: int, m: int, strict_4over6: bool = False
) -> Tuple[int, int]:
    num_blocks = k // NVFP4_SF_VEC_SIZE
    row_warp_threads = max(1, (num_blocks + WARP_SIZE - 1) // WARP_SIZE) * WARP_SIZE
    if m <= _PER_TOKEN_LATENCY_MAX_M:
        threads = min(_PER_TOKEN_THREADS, row_warp_threads)
        while threads < _PER_TOKEN_MAX_THREADS and threads < num_blocks:
            threads *= 2
        return threads, threads
    if m <= _PER_TOKEN_WIDE_MAX_M:
        max_mid = 128 if (m > 512 and num_blocks <= 320) else 256
        threads = min(_PER_TOKEN_THREADS, row_warp_threads)
        while threads < max_mid and threads < num_blocks:
            threads *= 2
        return threads, threads
    # Throughput-bound: choose the narrowest power-of-two threads_per_row
    # (starting at 8) whose register-resident block count fits within the
    # per-thread register budget (1 block for strict 4over6 at M <= 4096 or
    # K <= 2048, up to 2 blocks for wide large-M strict 4over6, and up to
    # _PER_TOKEN_THROUGHPUT_BLOCKS otherwise). Narrow rows pack multiple
    # independent rows per warp/CTA with sub-warp reductions and no SMEM
    # barriers.
    max_blocks = (
        (1 if m <= 4096 or num_blocks <= 128 else 2)
        if strict_4over6
        else _PER_TOKEN_THROUGHPUT_BLOCKS
    )
    tpr = 8
    while tpr < _PER_TOKEN_MAX_THREADS and (num_blocks + tpr - 1) // tpr > max_blocks:
        tpr *= 2
    if m < _PER_TOKEN_SUBWARP_WIDE_MIN_M and tpr == 8 and num_blocks > 16:
        # At ~1K-4K rows, 8 rows/CTA (64 threads / 8) under-saturates SM count;
        # 4 rows/CTA (64 / 16) keeps all SMs busy without multi-warp barriers.
        tpr = 16
    if tpr <= WARP_SIZE:
        threads = 128 if m >= _PER_TOKEN_SUBWARP_WIDE_MIN_M else 64
        return threads, tpr
    return tpr, tpr


@cute.jit
def _subwarp_max_reduce(
    val: Float32, width: cutlass.Constexpr[int], lane_id: Int32
) -> Float32:
    """Butterfly max-reduction scoped to one ``width``-lane sub-warp."""
    subwarp_base = (lane_id // Int32(width)) * Int32(width)
    mask = Uint32((1 << width) - 1) << Uint32(subwarp_base)
    offset = width // 2
    for _ in cutlass.range_constexpr(width.bit_length() - 1):
        val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=offset, mask=mask))
        offset //= 2
    return val


@dsl_user_op
def _mbar_init(addr: Int32, cnt: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(cnt).ir_value(loc=loc, ip=ip)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _mbar_expect_tx(addr: Int32, nbytes: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _bulk_g2s(dst: Int32, src: Int64, nbytes: Int32, bar: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(dst).ir_value(loc=loc, ip=ip),
            Int64(src).ir_value(loc=loc, ip=ip),
            Int32(nbytes).ir_value(loc=loc, ip=ip),
            Int32(bar).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _bf16x8_scaled_f32x16(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
    scale: Float32,
    *,
    loc=None,
    ip=None,
):
    """16 bf16 -> 16 f32, each multiplied by scale (rn, bit-identical to bfloat2_to_float2_scaled): lo = shl 16, hi = and 0xFFFF0000, packed mul.rn.f32x2 (sm_100+)."""
    ins = [
        Uint32(h).ir_value(loc=loc, ip=ip) for h in (h0, h1, h2, h3, h4, h5, h6, h7)
    ] + [Float32(scale).ir_value(loc=loc, ip=ip)]
    body = []
    body.append(".reg .b32 lo, hi; .reg .b64 a, sc, r;")
    body.append("mov.b64 sc, {$24, $24};")
    for i in range(8):
        body.append(
            f"shl.b32 lo, ${16 + i}, 16; and.b32 hi, ${16 + i}, 0xFFFF0000; mov.b64 a, {{lo, hi}}; mul.rn.f32x2 r, a, sc; mov.b64 {{${2 * i}, ${2 * i + 1}}}, r;"
        )
    asm = "{\n" + "\n".join(body) + "\n}"
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        ins,
        asm,
        ",".join(["=f"] * 16 + ["r"] * 8 + ["f"]),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(16)
    )


@cute.jit
def _bf16x8_to_e2m1x16(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
    inv_scale: Float32,
):
    f = _bf16x8_scaled_f32x16(h0, h1, h2, h3, h4, h5, h6, h7, inv_scale)
    lo = cvt_e2m1x8_f32(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7])
    hi = cvt_e2m1x8_f32(f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15])
    return (cutlass.Uint64(hi) << cutlass.Uint64(32)) | cutlass.Uint64(lo)


@dsl_user_op
def _bf16x2_abs(x: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            "abs.bf16x2 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def _amax8_bf16(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
):
    """max |x| over 16 bf16 (abs.bf16x2 + max.bf16x2 tree), same value as bfloat2_max_abs_8 + bfloat2_hmax_reduce_to_f32."""
    a0 = _bf16x2_abs(h0)
    a1 = _bf16x2_abs(h1)
    a2 = _bf16x2_abs(h2)
    a3 = _bf16x2_abs(h3)
    a4 = _bf16x2_abs(h4)
    a5 = _bf16x2_abs(h5)
    a6 = _bf16x2_abs(h6)
    a7 = _bf16x2_abs(h7)
    m = bfloat2_hmax2(
        bfloat2_hmax2(bfloat2_hmax2(a0, a1), bfloat2_hmax2(a2, a3)),
        bfloat2_hmax2(bfloat2_hmax2(a4, a5), bfloat2_hmax2(a6, a7)),
    )
    return bfloat2_hmax_reduce_to_f32(m)


# Mid-activation quantizer, unit mode (sf_unit=2): TMA-bulk row staging in smem (2 rows in flight per warp) and SF bytes written as full 128-byte
# chunks. A warp owns 8 consecutive rows of one 32-row group of a 128-row tile; the 4 warps of a CTA together fill the 28 chunks of 128 B that
# the 128x4 swizzle puts at (tile, row%32 in [8m, 8m+8)), so L2 sees full sectors (partial-sector SF byte stores cost ~15 us at 16k rows).
_SSTRIDE = 144  # smem bytes per 128-byte SF chunk (padded so the 28 chunks of a unit hit distinct banks)
_UNIT_MODE_STAGES = 2


def _unit_mode_smem_bytes(k: int, itemsize: int = 2) -> int:
    """Upper bound of the unit-mode CTA's shared memory for row width ``k``: the 4-warp row
    ring, its barriers, the 128x4 scale-factor staging, the reduction scalar and alignment."""
    ncg = (((k // NVFP4_SF_VEC_SIZE) + 3) // 4 * 4) // 4
    ring = 4 * _UNIT_MODE_STAGES * k * itemsize
    return ring + 4 * _UNIT_MODE_STAGES * 8 + 2 * ncg * _SSTRIDE + 4 + 3 * 128


# Widest row the unit-mode kernel is supported for. It was timed and tested up to K=2560
# (K=2752 launches cleanly). On Rubin it faults (CUDA_ERROR_LAUNCH_FAILED) at K=2816 to
# 5120, 5760, 6144 and 7168 although these widths fit in shared memory, and it is slower
# than the default kernel from K=8192. Wider rows use the default kernel.
_UNIT_MODE_MAX_K = 2752


def _unit_mode_fits(k: int, device: torch.device) -> bool:
    """Whether the unit-mode kernel supports row width ``k``: no wider than
    ``_UNIT_MODE_MAX_K`` and the CTA fits in the device's opt-in per-block shared memory
    (1 KiB is reserved by the driver)."""
    if k > _UNIT_MODE_MAX_K:
        return False
    smem = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    return _unit_mode_smem_bytes(k) <= smem - 1024


@dsl_user_op
def _st_shared_v4_u32(
    addr: Int32, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class NVFP4QuantizePerTokenKernel:
    """
    Each CTA quantizes one or more independent token rows (``rows_per_cta =
    threads // threads_per_row``) in a bounded grid-stride loop. Every thread
    owns a fixed set of 16-element blocks (``blocks_per_thread`` of them,
    chosen from ``K`` and ``threads_per_row`` at trace time) and keeps their 8
    packed 32-bit words in registers: the row is read from global memory once,
    and both the amax reduction and quantization pass work on the register
    copy. Narrow throughput rows pack multiple rows per warp/CTA with sub-warp
    reductions and no SMEM barriers; wider latency rows use up to 512 threads
    per row. Rows needing more than ``_PER_TOKEN_MAX_REG_BLOCKS`` blocks per
    thread fall back to the two-pass variant that re-reads the row.
    """

    def __init__(
        self,
        dtype: cutlass.Numeric,
        K: int,
        sf_layout: int = SF_LAYOUT_128x4,
        enable_pdl: bool = False,
        disable_fp4_quant_fast_math: bool = False,
        nvfp4_4over6_config: NVFP44Over6Config | None = None,
        fold_out_scale: bool = False,
        threads: int | None = None,
        rows_per_group: int = 0,
        sf_rows_per_group: int = 0,
        threads_per_row: int | None = None,
        sf_zero_alignment: int = 0,
        sf_unit: int = 0,
    ):
        self.dtype = dtype
        self.K = K
        self.is_bfloat16 = dtype == cutlass.BFloat16
        self.enable_pdl = enable_pdl
        self.fold_out_scale = fold_out_scale
        self.disable_fp4_quant_fast_math = disable_fp4_quant_fast_math
        self.nvfp4_4over6_config = nvfp4_4over6_config
        self.sf_layout = sf_layout
        self.rows_per_group = rows_per_group
        self.sf_rows_per_group = sf_rows_per_group
        assert sf_zero_alignment == 0 or (
            sf_zero_alignment > 0 and (sf_zero_alignment & (sf_zero_alignment - 1)) == 0
        ), (
            f"sf_zero_alignment must be 0 or a positive power of two, got {sf_zero_alignment}"
        )
        # Opt-in alignment for internal callers (e.g. routed MoE workspaces
        # consumed by 16-row-aligned dynamic-N MMAs) that do not read inactive
        # scale rows past the aligned boundary.
        self.sf_zero_alignment = (
            sf_zero_alignment
            if (
                sf_zero_alignment > 0
                and sf_rows_per_group
                and rows_per_group > 0
                and rows_per_group % sf_zero_alignment == 0
            )
            else 0
        )
        self.sf_is_128x4 = sf_layout == SF_LAYOUT_128x4
        self.sf_is_8x4 = sf_layout == SF_LAYOUT_8x4

        assert dtype != cutlass.Float8E4M3FN, (
            "per-token NVFP4 does not support FP8 input"
        )
        assert K % NVFP4_SF_VEC_SIZE == 0
        self.num_sf_blocks_per_row = K // NVFP4_SF_VEC_SIZE
        if sf_layout == SF_LAYOUT_LINEAR:
            self.padded_sf_cols = self.num_sf_blocks_per_row
        else:
            self.padded_sf_cols = ((self.num_sf_blocks_per_row + 3) // 4) * 4
        # CTA width (32..512) and threads_per_row (4..512): chosen by the host
        # from K and M, see _per_token_cta_config.
        if threads is None:
            threads, default_tpr = _per_token_cta_config(K, 1)
            if threads_per_row is None:
                threads_per_row = default_tpr
        elif threads_per_row is None:
            threads_per_row = threads
        assert (
            WARP_SIZE <= threads <= _PER_TOKEN_MAX_THREADS and threads % WARP_SIZE == 0
        ), threads
        assert (
            4 <= threads_per_row <= WARP_SIZE
            and (threads_per_row & (threads_per_row - 1)) == 0
            and threads % threads_per_row == 0
        ) or threads_per_row == threads, (threads, threads_per_row)
        self.threads = threads
        self.threads_per_row = threads_per_row
        self.rows_per_cta = threads // threads_per_row
        self.warps_per_row = max(1, threads_per_row // WARP_SIZE)
        self.blocks_per_thread = (
            self.num_sf_blocks_per_row + threads_per_row - 1
        ) // threads_per_row
        self.register_resident = self.blocks_per_thread <= _PER_TOKEN_MAX_REG_BLOCKS
        target_threads_per_sm = _per_token_target_threads_per_sm(
            self.num_sf_blocks_per_row, threads_per_row, nvfp4_4over6_config
        )
        self.min_blocks_per_mp = max(1, target_threads_per_sm // threads)
        # sf_unit = stages of the per-warp TMA row ring (2). Needs 4 warps per CTA with one
        # row per warp, bf16, 128x4 SF with 128-row groups, whole 16 B rows and the plain
        # (non-4over6, fast-math, unfolded) quantization; otherwise it is ignored.
        self.sf_unit = (
            int(sf_unit)
            if (
                sf_unit
                and threads == 4 * WARP_SIZE
                and threads_per_row == WARP_SIZE
                and self.is_bfloat16
                and self.sf_is_128x4
                and rows_per_group == 128
                and sf_rows_per_group == 128
                and self.padded_sf_cols % 4 == 0
                and (K * 2) % 16 == 0
                and nvfp4_4over6_config is None
                and not disable_fp4_quant_fast_math
                and not fold_out_scale
            )
            else 0
        )
        if self.sf_unit:
            # CTA count is set by the host (4 per SM); smem ring + SF staging bound occupancy.
            self.min_blocks_per_mp = 4

    @cute.jit
    def _compute_sf_offset(
        self, row_idx: Int32, col_idx: Int32, padded_cols: Int32
    ) -> Int32:
        if cutlass.const_expr(self.sf_rows_per_group):
            row_idx = (
                row_idx // self.rows_per_group * self.sf_rows_per_group
                + row_idx % self.rows_per_group
            )
        if cutlass.const_expr(self.sf_is_128x4):
            return compute_sf_index_swizzled_128x4_gpu(row_idx, col_idx, padded_cols)
        else:
            if cutlass.const_expr(self.sf_is_8x4):
                return compute_sf_index_swizzled_8x4_gpu(row_idx, col_idx, padded_cols)
            else:
                return compute_sf_index_linear_gpu(row_idx, col_idx, padded_cols)

    @cute.jit
    def _row_scales(
        self, row_amax: Float32, global_scale_inv: Float32
    ) -> Tuple[Float32, Float32]:
        global_encode_scale = Float32(0.0)
        per_token_scale = Float32(0.0)
        if cutlass.const_expr(self.disable_fp4_quant_fast_math):
            global_scale = fdiv_rn(Float32(1.0), global_scale_inv)
            if row_amax == Float32(0.0):
                per_token_scale = Float32(0.0)
                if cutlass.const_expr(self.nvfp4_4over6_config is not None):
                    global_encode_scale = Float32(0.0)
                else:
                    global_encode_scale = Float32(FLOAT32_MAX)
            else:
                row_encode_scale = fmin_f32(
                    fdiv_rn(global_scale, row_amax), Float32(FLOAT32_MAX)
                )
                if row_encode_scale != Float32(0.0):
                    global_encode_scale = row_encode_scale
                else:
                    global_encode_scale = Float32(1.0)
                per_token_scale = fdiv_rn(Float32(1.0), global_encode_scale)
        else:
            if row_amax == Float32(0.0):
                per_token_scale = Float32(0.0)
                if cutlass.const_expr(self.nvfp4_4over6_config is not None):
                    global_encode_scale = Float32(0.0)
                else:
                    global_encode_scale = Float32(FLOAT32_MAX)
            else:
                per_token_scale = row_amax * global_scale_inv
                global_encode_scale = rcp_approx_ftz(per_token_scale)
        return global_encode_scale, per_token_scale

    @cute.jit
    def _reduce_row_max(
        self, local_amax: Float32, reduction_buffer: cute.Tensor
    ) -> Float32:
        if cutlass.const_expr(self.threads_per_row < WARP_SIZE):
            return _subwarp_max_reduce(
                local_amax, self.threads_per_row, cute.arch.lane_idx()
            )
        row_amax = warp_reduce(local_amax, fmax_f32)
        if cutlass.const_expr(self.warps_per_row > 1):
            row_amax = block_reduce(row_amax, fmax_f32, reduction_buffer, Float32(0.0))
        return row_amax

    @cute.jit
    def __call__(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        mPerTokenScale: cute.Tensor,
        M: Int32,
        padded_M: Int32,
        mGlobalScaleInv: cute.Tensor,
        mOutScale: cute.Tensor,
        stream,
        num_blocks: Optional[Int32] = None,
        mValidRows: Optional[cute.Tensor] = None,
        mRowLimits: Optional[cute.Tensor] = None,
    ):
        if cutlass.const_expr(num_blocks is None):
            num_blocks = cute.ceil_div(padded_M, Int32(self.rows_per_cta))
        self.kernel(
            mInput,
            mOutput,
            mScales,
            mPerTokenScale,
            M,
            padded_M,
            mGlobalScaleInv,
            mOutScale,
            mValidRows,
            mRowLimits,
        ).launch(
            grid=[num_blocks, 1, 1],
            block=[self.threads, 1, 1],
            max_number_threads=[self.threads, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        mPerTokenScale: cute.Tensor,
        M: Int32,
        padded_M: Int32,
        mGlobalScaleInv: cute.Tensor,
        mOutScale: cute.Tensor,
        mValidRows: Optional[cute.Tensor] = None,
        mRowLimits: Optional[cute.Tensor] = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            # One CTA republishes completed ancestors before the grid's startup
            # signal. The dependent wait still protects our quantized output.
            if tidx < 32:
                if bidx == 0:
                    cute.arch.fence_acq_rel_gpu()
                cute.arch.griddepcontrol_launch_dependents()

        smem = cutlass.utils.SmemAllocator()
        reduction_buffer = smem.allocate_tensor(
            Float32,
            cute.make_layout((1, self.warps_per_row)),
            byte_alignment=4,
        )

        if cutlass.const_expr(mValidRows is not None):
            # The count is produced on device, so read it after the dependency
            # wait. Only complete SF atoms containing live rows need padding.
            M = cutlass.max(Int32(0), cutlass.min(M, mValidRows[0]))
            if cutlass.const_expr(self.sf_rows_per_group):
                padded_M = cute.ceil_div(M, self.rows_per_group) * self.rows_per_group
            elif cutlass.const_expr(self.sf_is_128x4):
                padded_M = cute.ceil_div(M, 128) * 128
            elif cutlass.const_expr(self.sf_is_8x4):
                padded_M = cute.ceil_div(M, 8) * 8
            else:
                padded_M = M
        num_sf_blocks_per_row = self.num_sf_blocks_per_row
        padded_sf_cols = self.padded_sf_cols
        threads_per_row = Int32(self.threads_per_row)
        if cutlass.const_expr(self.rows_per_cta > 1):
            row_in_cta = tidx // threads_per_row
            lane_in_row = tidx % threads_per_row
        else:
            row_in_cta = Int32(0)
            lane_in_row = tidx
        grid_stride, _, _ = cute.arch.grid_dim()
        start_row = bidx * Int32(self.rows_per_cta) + row_in_cta
        row_step = grid_stride * Int32(self.rows_per_cta)
        if cutlass.const_expr(self.sf_unit):
            ST = self.sf_unit
            RB = self.K * (mInput.element_type.width // 8)
            NCG = self.padded_sf_cols // 4
            wid = row_in_cta
            tid_cta = lane_in_row + wid * Int32(WARP_SIZE)
            sData = smem.allocate_tensor(
                Uint8, cute.make_layout((4 * ST * RB,)), byte_alignment=128
            )
            sBar = smem.allocate_tensor(
                cutlass.Int64, cute.make_layout((4 * ST,)), byte_alignment=8
            )
            sSF = smem.allocate_tensor(
                Uint8, cute.make_layout((2 * NCG * _SSTRIDE,)), byte_alignment=128
            )
            if tid_cta == Int32(0):
                for i in cutlass.range_constexpr(4 * ST):
                    _mbar_init(get_smem_ptr_as_int32(sBar, Int32(i)), Int32(1))
            zp = tid_cta
            while zp < Int32(2 * NCG * _SSTRIDE // 16):
                _st_shared_v4_u32(
                    get_smem_ptr_as_int32(sSF, zp * Int32(16)),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                zp = zp + Int32(4 * WARP_SIZE)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            gsi = Float32(mGlobalScaleInv[Int32(0)])
            gdim = grid_stride
            n_units = (padded_M // Int32(128)) * Int32(4)
            my_n = Int32(0)
            if bidx < n_units:
                my_n = (n_units - bidx + gdim - Int32(1)) // gdim
            total = my_n * Int32(8)
            for st0 in cutlass.range_constexpr(ST):
                r0 = self._unit_row(Int32(st0), bidx, gdim, wid)
                lim0 = Int32(0)
                if Int32(st0) < total:
                    lim0 = mRowLimits[r0 // Int32(128)]
                self._bulk_issue(
                    mInput,
                    sData,
                    sBar,
                    wid,
                    Int32(st0),
                    r0,
                    M,
                    lim0,
                    lane_in_row,
                    Int32(st0) < total,
                )
            for sq in cutlass.range(Int32(0), total, Int32(1)):
                stg = sq % Int32(ST)
                ph = (sq // Int32(ST)) & Int32(1)
                row = self._unit_row(sq, bidx, gdim, wid)
                sn = sq + Int32(ST)
                rn = self._unit_row(sn, bidx, gdim, wid)
                limn = Int32(0)
                if sn < total:
                    limn = mRowLimits[rn // Int32(128)]
                cute.arch.mbarrier_wait(sBar.iterator + (wid * Int32(ST) + stg), ph)
                v_i = (row < M) & (row < mRowLimits[row // Int32(128)])
                data_base = get_smem_ptr_as_int32(
                    sData, (wid * Int32(ST) + stg) * Int32(RB)
                )
                words = []
                bmaxes = []
                local_amax = Float32(0.0)
                for j in cutlass.range_constexpr(self.blocks_per_thread):
                    sf_col_idx = lane_in_row + Int32(j * WARP_SIZE)
                    sf_col_ld = cutlass.min(
                        sf_col_idx, Int32(self.num_sf_blocks_per_row) - Int32(1)
                    )
                    off = data_base + sf_col_ld * Int32(
                        NVFP4_SF_VEC_SIZE * (mInput.element_type.width // 8)
                    )
                    h0, h1, h2, h3 = ld_shared_v4_u32(off)
                    h4, h5, h6, h7 = ld_shared_v4_u32(off + Int32(16))
                    words.append((h0, h1, h2, h3, h4, h5, h6, h7))
                    if cutlass.const_expr(self.is_bfloat16):
                        block_max = _amax8_bf16(h0, h1, h2, h3, h4, h5, h6, h7)
                    else:
                        block_max_h2 = half2_max_abs_8_fn(
                            h0, h1, h2, h3, h4, h5, h6, h7
                        )
                        block_max = hmax_reduce_to_f32(block_max_h2)
                    bmaxes.append(block_max)
                    local_amax = fmax_f32(local_amax, block_max)
                cute.arch.sync_warp()
                self._bulk_issue(
                    mInput, sData, sBar, wid, stg, rn, M, limn, lane_in_row, sn < total
                )
                i_in = sq % Int32(8)
                unit_l = sq // Int32(8)
                buf = unit_l % Int32(2)
                if v_i:
                    self._finish_sfu(
                        words,
                        local_amax,
                        bmaxes,
                        mOutput,
                        mPerTokenScale,
                        gsi,
                        row,
                        lane_in_row,
                        sSF,
                        buf,
                        i_in,
                        wid,
                    )
                if i_in == Int32(7):
                    cute.arch.sync_threads()
                    unit = bidx + unit_l * gdim
                    t_tile = unit // Int32(4)
                    m_sub = unit % Int32(4)
                    fp = tid_cta
                    while fp < Int32(NCG * 8):
                        cg = fp // Int32(8)
                        seg = fp % Int32(8)
                        sa = get_smem_ptr_as_int32(
                            sSF,
                            (buf * Int32(NCG) + cg) * Int32(_SSTRIDE) + seg * Int32(16),
                        )
                        v0, v1, v2, v3 = ld_shared_v4_u32(sa)
                        goff = self._compute_sf_offset(
                            t_tile * Int32(128) + m_sub * Int32(8),
                            cg * Int32(4),
                            padded_sf_cols,
                        ) + seg * Int32(16)
                        st_global_v4_u32(
                            get_ptr_as_int64(mScales, goff), v0, v1, v2, v3
                        )
                        _st_shared_v4_u32(
                            sa, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                        fp = fp + Int32(4 * WARP_SIZE)
        loop_end = padded_M
        if cutlass.const_expr(self.sf_unit):
            loop_end = start_row
        for row_idx in cutlass.range(start_row, loop_end, row_step):
            row_is_valid = cutlass.Boolean(False)
            needs_sf_zero = cutlass.Boolean(True)
            if cutlass.const_expr(mRowLimits is not None):
                group_idx = row_idx // self.rows_per_group
                group_start = group_idx * self.rows_per_group
                if group_start < M:
                    group_limit = cutlass.min(mRowLimits[group_idx], M)
                    row_is_valid = row_idx < group_limit
                    if cutlass.const_expr(self.sf_zero_alignment > 0):
                        # Only zero inactive rows up to the rounded MMA N
                        # boundary within each group; trailing rows are unread.
                        valid_in_group = cutlass.max(
                            Int32(0), group_limit - group_start
                        )
                        zero_limit = group_start + (
                            (valid_in_group + Int32(self.sf_zero_alignment - 1))
                            & Int32(-self.sf_zero_alignment)
                        )
                        needs_sf_zero = row_idx < zero_limit
                else:
                    if cutlass.const_expr(self.sf_zero_alignment > 0):
                        needs_sf_zero = cutlass.Boolean(False)
            else:
                row_is_valid = row_idx < M
            if not row_is_valid:
                # Inactive rows can be inside the live prefix. Define their
                # SF slots in every layout; rounded MMA lanes may read them.
                if needs_sf_zero:
                    if cutlass.const_expr(self.sf_is_128x4):
                        # In 128x4 layout, each 4-column group for a row is 4
                        # contiguous, 4-byte-aligned bytes.
                        col_group = lane_in_row
                        num_col_groups = Int32(padded_sf_cols // 4)
                        while col_group < num_col_groups:
                            sf_offset = self._compute_sf_offset(
                                row_idx, col_group * Int32(4), padded_sf_cols
                            )
                            st_global_u32(
                                get_ptr_as_int64(mScales, sf_offset), Uint32(0)
                            )
                            col_group = col_group + threads_per_row
                    else:
                        sf_col_idx = lane_in_row
                        while sf_col_idx < padded_sf_cols:
                            sf_offset = self._compute_sf_offset(
                                row_idx, sf_col_idx, padded_sf_cols
                            )
                            mScales[sf_offset] = Uint8(0)
                            sf_col_idx = sf_col_idx + threads_per_row
            elif cutlass.const_expr(self.register_resident):
                self._quantize_row_register_resident(
                    mInput,
                    mOutput,
                    mScales,
                    mPerTokenScale,
                    mGlobalScaleInv,
                    mOutScale,
                    reduction_buffer,
                    row_idx,
                    lane_in_row,
                )
                # A subsequent active row reuses the CTA-wide reduction buffer.
                if cutlass.const_expr(self.warps_per_row > 1):
                    cute.arch.barrier()
            else:
                # Build the row views from 64-bit byte addresses. Slicing with
                # mInput[row_idx, None] computes the row offset row_idx * K in
                # Int32, which wraps once row_idx * K exceeds 2**31 - 1 (reached by
                # the MoE per-token intermediate, e.g. M=851456 x K=2688) and makes
                # the loads fault.
                input_row_addr = get_ptr_as_int64(mInput, Int32(0)) + Int64(
                    row_idx
                ) * Int64(self.K * (mInput.element_type.width // 8))
                row_input = cute.make_tensor(
                    cute.make_ptr(
                        mInput.element_type,
                        input_row_addr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((self.K,)),
                )
                output_row_addr = get_ptr_as_int64(mOutput, Int32(0)) + Int64(
                    row_idx
                ) * Int64(self.K // 2)
                row_output = cute.make_tensor(
                    cute.make_ptr(
                        mOutput.element_type,
                        output_row_addr,
                        cute.AddressSpace.gmem,
                        assumed_align=8,
                    ),
                    cute.make_layout((self.K // 2,)),
                )

                local_amax = Float32(0.0)
                sf_col_idx = lane_in_row
                while sf_col_idx < num_sf_blocks_per_row:
                    elem_base = sf_col_idx * NVFP4_SF_VEC_SIZE
                    ptr0 = get_ptr_as_int64(row_input, elem_base)
                    ptr1 = get_ptr_as_int64(row_input, elem_base + Int32(8))
                    h0, h1, h2, h3 = ld_global_v4_u32(ptr0)
                    h4, h5, h6, h7 = ld_global_v4_u32(ptr1)
                    if cutlass.const_expr(self.is_bfloat16):
                        block_max_h2 = bfloat2_max_abs_8_fn(
                            h0, h1, h2, h3, h4, h5, h6, h7
                        )
                        block_max = bfloat2_hmax_reduce_to_f32(block_max_h2)
                    else:
                        block_max_h2 = half2_max_abs_8_fn(
                            h0, h1, h2, h3, h4, h5, h6, h7
                        )
                        block_max = hmax_reduce_to_f32(block_max_h2)
                    local_amax = fmax_f32(local_amax, block_max)
                    sf_col_idx = sf_col_idx + threads_per_row

                row_amax = self._reduce_row_max(local_amax, reduction_buffer)
                global_scale_inv = Float32(mGlobalScaleInv[Int32(0)])
                global_encode_scale, per_token_scale = self._row_scales(
                    row_amax, global_scale_inv
                )
                if cutlass.const_expr(self.fold_out_scale):
                    per_token_scale = per_token_scale * Float32(mOutScale[Int32(0)])
                if lane_in_row == Int32(0):
                    mPerTokenScale[row_idx] = per_token_scale

                sf_col_idx = lane_in_row
                while sf_col_idx < num_sf_blocks_per_row:
                    elem_base = sf_col_idx * NVFP4_SF_VEC_SIZE
                    if cutlass.const_expr(self.is_bfloat16):
                        scale_fp8, packed64 = process_nvfp4_block_bfloat(
                            row_input,
                            elem_base,
                            global_encode_scale,
                            self.disable_fp4_quant_fast_math,
                            self.nvfp4_4over6_config,
                            row_amax,
                        )
                    else:
                        scale_fp8, packed64 = process_nvfp4_block_half(
                            row_input,
                            elem_base,
                            global_encode_scale,
                            self.disable_fp4_quant_fast_math,
                            self.nvfp4_4over6_config,
                            row_amax,
                        )

                    sf_offset = self._compute_sf_offset(
                        row_idx, sf_col_idx, padded_sf_cols
                    )
                    mScales[sf_offset] = scale_fp8

                    out_base = sf_col_idx * Int32(NVFP4_SF_VEC_SIZE // 2)
                    out_ptr = get_ptr_as_int64(row_output, out_base)
                    st_global_u64(out_ptr, packed64)

                    sf_col_idx = sf_col_idx + threads_per_row

                if cutlass.const_expr(self.sf_layout != SF_LAYOUT_LINEAR):
                    sf_col_idx = num_sf_blocks_per_row + lane_in_row
                    while sf_col_idx < padded_sf_cols:
                        sf_offset = self._compute_sf_offset(
                            row_idx, sf_col_idx, padded_sf_cols
                        )
                        mScales[sf_offset] = Uint8(0)
                        sf_col_idx = sf_col_idx + threads_per_row
                # A subsequent active row reuses the CTA-wide reduction buffer.
                if cutlass.const_expr(self.warps_per_row > 1):
                    cute.arch.barrier()

    @cute.jit
    def _bulk_issue(self, mInput, sData, sBar, wid, stg, row, M, lim, tidx, do_it):
        if do_it:
            if tidx == Int32(0):
                RB = self.K * (mInput.element_type.width // 8)
                # Padding rows (not live) are never read back: stage 16 bytes only, so they cost
                # no L2/HBM bandwidth (small M has ~6 padding rows per live row).
                src_row = Int32(0)
                nbytes = Int32(16)
                if (row < M) & (row < lim):
                    src_row = row
                    nbytes = Int32(RB)
                addr = get_ptr_as_int64(mInput, Int32(0)) + Int64(src_row) * Int64(RB)
                bar = get_smem_ptr_as_int32(sBar, wid * Int32(self.sf_unit) + stg)
                dst = get_smem_ptr_as_int32(
                    sData, (wid * Int32(self.sf_unit) + stg) * Int32(RB)
                )
                _mbar_expect_tx(bar, nbytes)
                _bulk_g2s(dst, addr, nbytes, bar)

    @cute.jit
    def _unit_row(self, sq, bidx, gdim, wid):
        unit_l = sq // Int32(8)
        i_in = sq % Int32(8)
        unit = bidx + unit_l * gdim
        t_tile = unit // Int32(4)
        m_sub = unit % Int32(4)
        return t_tile * Int32(128) + wid * Int32(32) + m_sub * Int32(8) + i_in

    @cute.jit
    def _finish_sfu(
        self,
        words,
        local_amax,
        bmaxes,
        mOutput,
        mPerTokenScale,
        gsi,
        row_idx,
        tidx,
        sSF,
        buf,
        i_in,
        wid,
    ):
        num_sf_blocks_per_row = Int32(self.num_sf_blocks_per_row)
        output_row_addr = get_ptr_as_int64(mOutput, Int32(0)) + Int64(row_idx) * Int64(
            self.K // 2
        )
        row_amax = warp_reduce(local_amax, fmax_f32)
        global_encode_scale, per_token_scale = self._row_scales(row_amax, gsi)
        if tidx == Int32(0):
            mPerTokenScale[row_idx] = per_token_scale
        for j in cutlass.range_constexpr(self.blocks_per_thread):
            sf_col_idx = tidx + Int32(j * WARP_SIZE)
            if sf_col_idx < num_sf_blocks_per_row:
                h0, h1, h2, h3, h4, h5, h6, h7 = words[j]
                scale_fp8, output_scale = _nvfp4_standard_quant_from_amax(
                    bmaxes[j], global_encode_scale, False
                )
                packed64 = _bf16x8_to_e2m1x16(
                    h0, h1, h2, h3, h4, h5, h6, h7, output_scale
                )
                cg = sf_col_idx // Int32(4)
                sa = get_smem_ptr_as_int32(
                    sSF,
                    (buf * Int32(self.padded_sf_cols // 4) + cg) * Int32(_SSTRIDE)
                    + i_in * Int32(16)
                    + wid * Int32(4)
                    + (sf_col_idx % Int32(4)),
                )
                st_shared_u8(sa, scale_fp8)
                st_global_u64(
                    output_row_addr + Int64(sf_col_idx * Int32(NVFP4_SF_VEC_SIZE // 2)),
                    packed64,
                )

    @cute.jit
    def _quantize_row_register_resident(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        mPerTokenScale: cute.Tensor,
        mGlobalScaleInv: cute.Tensor,
        mOutScale: cute.Tensor,
        reduction_buffer: cute.Tensor,
        row_idx: Int32,
        lane_in_row: Int32,
    ):
        """Single gmem read of the row: blocks stay in registers between the
        amax pass and the quantisation pass."""
        num_sf_blocks_per_row = Int32(self.num_sf_blocks_per_row)
        padded_sf_cols = Int32(self.padded_sf_cols)
        threads = Int32(self.threads_per_row)
        # 64-bit row bases (row_idx * K overflows Int32 for MoE-sized M, see
        # the two-pass variant).
        input_row_addr = get_ptr_as_int64(mInput, Int32(0)) + Int64(row_idx) * Int64(
            self.K * (mInput.element_type.width // 8)
        )
        row_input = cute.make_tensor(
            cute.make_ptr(
                mInput.element_type,
                input_row_addr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            cute.make_layout((self.K,)),
        )
        output_row_addr = get_ptr_as_int64(mOutput, Int32(0)) + Int64(row_idx) * Int64(
            self.K // 2
        )
        row_output = cute.make_tensor(
            cute.make_ptr(
                mOutput.element_type,
                output_row_addr,
                cute.AddressSpace.gmem,
                assumed_align=8,
            ),
            cute.make_layout((self.K // 2,)),
        )

        # Pass 1: load every owned block once; a thread past the row's last
        # block re-reads the last block (a real block of this row, so it does
        # not perturb the amax) and is masked at store time.
        words = []
        block_maxes = []
        local_amax = Float32(0.0)
        for j in cutlass.range_constexpr(self.blocks_per_thread):
            sf_col_idx = lane_in_row + Int32(j * self.threads_per_row)
            if cutlass.const_expr(
                (j + 1) * self.threads_per_row <= self.num_sf_blocks_per_row
            ):
                sf_col_ld = sf_col_idx
            else:
                sf_col_ld = cutlass.min(sf_col_idx, num_sf_blocks_per_row - Int32(1))
            elem_base = sf_col_ld * NVFP4_SF_VEC_SIZE
            ptr0 = get_ptr_as_int64(row_input, elem_base)
            ptr1 = get_ptr_as_int64(row_input, elem_base + Int32(8))
            h0, h1, h2, h3 = ld_global_v4_u32(ptr0)
            h4, h5, h6, h7 = ld_global_v4_u32(ptr1)
            words.append((h0, h1, h2, h3, h4, h5, h6, h7))
            if cutlass.const_expr(self.is_bfloat16):
                block_max_h2 = bfloat2_max_abs_8_fn(h0, h1, h2, h3, h4, h5, h6, h7)
                block_max = bfloat2_hmax_reduce_to_f32(block_max_h2)
            else:
                block_max_h2 = half2_max_abs_8_fn(h0, h1, h2, h3, h4, h5, h6, h7)
                block_max = hmax_reduce_to_f32(block_max_h2)
            block_maxes.append(block_max)
            local_amax = fmax_f32(local_amax, block_max)

        row_amax = self._reduce_row_max(local_amax, reduction_buffer)
        global_scale_inv = Float32(mGlobalScaleInv[Int32(0)])
        global_encode_scale, raw_per_token_scale = self._row_scales(
            row_amax, global_scale_inv
        )
        # Hoist row-invariant 1 / global_encode_scale once per row; in strict
        # math mode _row_scales already computed fdiv_rn(1.0, global_encode_scale).
        if cutlass.const_expr(self.disable_fp4_quant_fast_math):
            global_decode_scale = raw_per_token_scale
        else:
            global_decode_scale = rcp_approx_ftz(global_encode_scale)
        per_token_scale = raw_per_token_scale
        if cutlass.const_expr(self.fold_out_scale):
            per_token_scale = per_token_scale * Float32(mOutScale[Int32(0)])
        if lane_in_row == Int32(0):
            mPerTokenScale[row_idx] = per_token_scale

        # Pass 2: quantise the register copy.
        for j in cutlass.range_constexpr(self.blocks_per_thread):
            sf_col_idx = lane_in_row + Int32(j * self.threads_per_row)
            if (
                cutlass.const_expr(
                    (j + 1) * self.threads_per_row <= self.num_sf_blocks_per_row
                )
                or sf_col_idx < num_sf_blocks_per_row
            ):
                h0, h1, h2, h3, h4, h5, h6, h7 = words[j]
                if cutlass.const_expr(self.is_bfloat16):
                    scale_fp8, packed64 = _quantize_nvfp4_from_h2x8_bfloat(
                        h0,
                        h1,
                        h2,
                        h3,
                        h4,
                        h5,
                        h6,
                        h7,
                        global_encode_scale,
                        self.disable_fp4_quant_fast_math,
                        self.nvfp4_4over6_config,
                        row_amax,
                        global_decode_scale=global_decode_scale,
                        block_max_in=block_maxes[j],
                    )
                else:
                    scale_fp8, packed64 = _quantize_nvfp4_from_h2x8_half(
                        h0,
                        h1,
                        h2,
                        h3,
                        h4,
                        h5,
                        h6,
                        h7,
                        global_encode_scale,
                        self.disable_fp4_quant_fast_math,
                        self.nvfp4_4over6_config,
                        row_amax,
                        global_decode_scale=global_decode_scale,
                        block_max_in=block_maxes[j],
                    )
                sf_offset = self._compute_sf_offset(row_idx, sf_col_idx, padded_sf_cols)
                mScales[sf_offset] = scale_fp8
                out_base = sf_col_idx * Int32(NVFP4_SF_VEC_SIZE // 2)
                out_ptr = get_ptr_as_int64(row_output, out_base)
                st_global_u64(out_ptr, packed64)

        if cutlass.const_expr(self.sf_layout != SF_LAYOUT_LINEAR):
            sf_col_idx = num_sf_blocks_per_row + lane_in_row
            while sf_col_idx < padded_sf_cols:
                pad_sf_offset = self._compute_sf_offset(
                    row_idx, sf_col_idx, padded_sf_cols
                )
                mScales[pad_sf_offset] = Uint8(0)
                sf_col_idx = sf_col_idx + threads


# =============================================================================
# CuTe-DSL TMA Kernel Class for NVFP4
# =============================================================================

_TMA_ROW_TILE = 16
_TMA_COL_TILE = 64  # Per-warp column tile
_TMA_NUM_CONSUMER_WARPS = 8
_TMA_NUM_STAGES = 4
_TMA_COLS_PER_STAGE = _TMA_NUM_CONSUMER_WARPS * _TMA_COL_TILE  # 512


def _round_up(x: int, d: int) -> int:
    return ((x + d - 1) // d) * d


class NVFP4QuantizeTMAKernel:
    """
    TMA-based NVFP4 quantization kernel with pipelined producer-consumer
    warp specialization, matching the CUDA TMA kernel architecture.

    Architecture (matches csrc/nv_internal/.../quantization.cuh):
    - 1 producer warp (warp 0) issues TMA G2S loads into staged SMEM buffers
    - 8 consumer warps (warps 1-8) read from SMEM, quantize, write to GMEM
    - PipelineTmaAsync manages multi-stage buffering (4 stages)
    - Each TMA tile: [16, 512] = 16 rows x 8 warps x 64 cols per warp
    - Each consumer warp: 4 threads/row x 8 rows/warp, 2 row iterations
    - Each thread: 16 elements (1 SF block) via 2 x ld.shared.v4.u32
    - Grid-stride loop over row tiles, inner loop over K/512 col chunks

    Effective when M >= 1024 and K is a multiple of 512.
    """

    def __init__(
        self,
        dtype: cutlass.Numeric,
        K: int,
        sf_layout: int = SF_LAYOUT_128x4,
        enable_pdl: bool = False,
        disable_fp4_quant_fast_math: bool = False,
    ):
        self.dtype = dtype
        self.K = K
        self.is_bfloat16 = dtype == cutlass.BFloat16
        self.is_fp8 = dtype == cutlass.Float8E4M3FN
        self.enable_pdl = enable_pdl
        self.disable_fp4_quant_fast_math = disable_fp4_quant_fast_math
        self.sf_layout = sf_layout
        self.sf_is_128x4 = sf_layout == SF_LAYOUT_128x4
        self.sf_is_8x4 = sf_layout == SF_LAYOUT_8x4

        assert not self.is_fp8, "FP8 input not yet supported for TMA kernel"
        assert K % _TMA_COLS_PER_STAGE == 0, (
            f"K ({K}) must be a multiple of {_TMA_COLS_PER_STAGE} for TMA kernel"
        )

        self.num_sf_blocks_per_row = K // NVFP4_SF_VEC_SIZE
        self.num_col_chunks = K // _TMA_COLS_PER_STAGE

        if sf_layout == SF_LAYOUT_LINEAR:
            self.padded_sf_cols = self.num_sf_blocks_per_row
        elif sf_layout == SF_LAYOUT_8x4:
            self.padded_sf_cols = ((self.num_sf_blocks_per_row + 3) // 4) * 4
        else:
            self.padded_sf_cols = ((self.num_sf_blocks_per_row + 3) // 4) * 4

        self.num_consumer_warps = _TMA_NUM_CONSUMER_WARPS  # 8
        self.num_stages = _TMA_NUM_STAGES
        self.producer_warp_id = 0  # Warp 0 is producer (matches CUDA kernel)
        self.threads_per_cta = 32 * (self.num_consumer_warps + 1)  # 288
        self.rows_per_block = _TMA_ROW_TILE
        self.buffer_align_bytes = 1024
        self.cluster_shape_mn = (1, 1)
        self.elems_per_stage = _TMA_ROW_TILE * _TMA_COLS_PER_STAGE  # 8192

        # Thread indexing constants (matches CUDA TmaKernelTraitsTwoBytes)
        self.THREADS_PER_ROW = 4  # laneIdx % 4
        self.ROWS_PER_WARP = 8  # 32 / 4
        self.ELTS_PER_THREAD = NVFP4_SF_VEC_SIZE  # 16

    @cute.jit
    def _compute_sf_offset(
        self, row_idx: Int32, col_idx: Int32, padded_cols: Int32
    ) -> Int32:
        if cutlass.const_expr(self.sf_is_128x4):
            return compute_sf_index_swizzled_128x4_gpu(row_idx, col_idx, padded_cols)
        else:
            if cutlass.const_expr(self.sf_is_8x4):
                return compute_sf_index_swizzled_8x4_gpu(row_idx, col_idx, padded_cols)
            else:
                return compute_sf_index_linear_gpu(row_idx, col_idx, padded_cols)

    @cute.jit
    def _quantize_sf_block(
        self,
        h0: cutlass.Uint32,
        h1: cutlass.Uint32,
        h2: cutlass.Uint32,
        h3: cutlass.Uint32,
        h4: cutlass.Uint32,
        h5: cutlass.Uint32,
        h6: cutlass.Uint32,
        h7: cutlass.Uint32,
        global_row: Int32,
        sf_col: Int32,
        global_scale: Float32,
        M: Int32,
        padded_M: Int32,
        padded_sf_cols: Int32,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
    ):
        """Quantize one 16-element SF block and write results to GMEM."""
        from ...cute_dsl.fp4_common import (
            cvt_f32_to_e4m3,
            nvfp4_compute_output_scale,
            nvfp4_compute_output_scale_rn,
            nvfp4_scale_from_amax_rn,
            rcp_approx_ftz,
        )

        if global_row < padded_M:
            is_padding_row = global_row >= M

            if is_padding_row:
                sf_offset = self._compute_sf_offset(global_row, sf_col, padded_sf_cols)
                mScales[sf_offset] = Uint8(0)
            else:
                if cutlass.const_expr(self.is_bfloat16):
                    block_max_h2 = bfloat2_max_abs_8_fn(h0, h1, h2, h3, h4, h5, h6, h7)
                    block_max = bfloat2_hmax_reduce_to_f32(block_max_h2)
                else:
                    block_max_h2 = half2_max_abs_8_fn(h0, h1, h2, h3, h4, h5, h6, h7)
                    block_max = hmax_reduce_to_f32(block_max_h2)

                if cutlass.const_expr(self.disable_fp4_quant_fast_math):
                    scale_float = nvfp4_scale_from_amax_rn(block_max, global_scale)
                else:
                    fp4_max_rcp = rcp_approx_ftz(Float32(6.0))
                    scale_float = global_scale * (block_max * fp4_max_rcp)
                scale_fp8_u32 = cvt_f32_to_e4m3(scale_float)
                scale_fp8 = Uint8(scale_fp8_u32 & cutlass.Uint32(0xFF))

                if cutlass.const_expr(self.disable_fp4_quant_fast_math):
                    output_scale = nvfp4_compute_output_scale_rn(
                        scale_fp8_u32, global_scale, block_max
                    )
                else:
                    output_scale = nvfp4_compute_output_scale(
                        scale_fp8_u32, global_scale
                    )

                if cutlass.const_expr(self.is_bfloat16):
                    packed64 = bfloat2x8_to_e2m1x16_packed(
                        h0, h1, h2, h3, h4, h5, h6, h7, output_scale
                    )
                else:
                    packed64 = half2x8_to_e2m1x16_packed(
                        h0, h1, h2, h3, h4, h5, h6, h7, output_scale
                    )

                sf_offset = self._compute_sf_offset(global_row, sf_col, padded_sf_cols)
                mScales[sf_offset] = scale_fp8

                row_output = mOutput[global_row, None]
                out_base = sf_col * Int32(NVFP4_SF_VEC_SIZE // 2)
                out_ptr = get_ptr_as_int64(row_output, out_base)
                st_global_u64(out_ptr, packed64)

    @cute.jit
    def __call__(
        self,
        mInput: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        padded_M: Int32,
        num_blocks: Int32,
        global_scale: Union[Float32, cute.Tensor],
        stream,
    ):
        # TMA zero-fills rows beyond the physical input extent while the kernel
        # visits padded_M rows required by the scale layout.
        gInput = cute.make_tensor(
            mInput.iterator,
            cute.make_layout(
                (M, self.K // _TMA_COL_TILE, _TMA_COL_TILE),
                stride=(self.K, _TMA_COL_TILE, 1),
            ),
        )

        # SMEM layout per stage: [rows=16, warps=8, cols_per_warp=64]
        # with SWIZZLE_128B applied.  Within each warp's [16, 64] tile the
        # row stride is 64 elems = 128 bytes, putting row bits in the S=3
        # range of the swizzle so different rows map to different banks.
        smem_swizzle = cute.make_swizzle(3, 4, 3)  # SWIZZLE_128B for 2B types
        smem_outer_single = cute.make_layout(
            (_TMA_ROW_TILE, _TMA_NUM_CONSUMER_WARPS, _TMA_COL_TILE),
            stride=(_TMA_COL_TILE, _TMA_ROW_TILE * _TMA_COL_TILE, 1),
        )
        smem_single_composed = cute.make_composed_layout(
            smem_swizzle, 0, smem_outer_single
        )

        cta_tiler = (_TMA_ROW_TILE, _TMA_NUM_CONSUMER_WARPS, _TMA_COL_TILE)
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            gInput,
            smem_single_composed,
            cta_tiler,
        )

        total_smem_elems = self.elems_per_stage * self.num_stages
        # Staged outer layout (no swizzle — swizzle passed separately)
        smem_outer_staged = cute.make_layout(
            (_TMA_ROW_TILE, _TMA_NUM_CONSUMER_WARPS, _TMA_COL_TILE, self.num_stages),
            stride=(
                _TMA_COL_TILE,
                _TMA_ROW_TILE * _TMA_COL_TILE,
                1,
                self.elems_per_stage,
            ),
        )
        # Flat layout for manual-swizzle consumer reads
        smem_layout_flat = cute.make_layout((total_smem_elems,))

        self.num_tma_load_bytes = cute.size_in_bytes(self.dtype, smem_outer_single)

        @cute.struct
        class SharedStorage:
            load_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_stages]
            load_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_stages]
            smem_data: cute.struct.Align[
                cute.struct.MemRange[self.dtype, total_smem_elems],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tma_atom,
            tma_tensor,
            mOutput,
            mScales,
            M,
            padded_M,
            global_scale,
            smem_outer_staged,
            smem_swizzle,
            smem_layout_flat,
        ).launch(
            grid=[num_blocks, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            max_number_threads=[
                self.threads_per_cta,
                1,
                1,
            ],  # __launch_bounds__(288, 2)
            min_blocks_per_mp=2,
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom: cute.CopyAtom,
        gInput_tma: cute.Tensor,
        mOutput: cute.Tensor,
        mScales: cute.Tensor,
        M: Int32,
        padded_M: Int32,
        global_scale: Union[Float32, cute.Tensor],
        smem_outer_staged: cute.Layout,
        smem_swizzle: cute.Swizzle,
        smem_layout_flat: cute.Layout,
    ):
        from ...cute_dsl.fp4_common import (
            get_smem_ptr_as_int32,
            ld_shared_v4_u32,
        )

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        lane_idx = tidx % 32

        # Device scales stay pointer-loaded; host scales arrive as launch arguments.
        if cutlass.const_expr(isinstance(global_scale, cute.Tensor)):
            global_scale_value = Float32(global_scale[Int32(0)])
        else:
            global_scale_value = global_scale
        padded_sf_cols = self.padded_sf_cols
        num_sf_blocks_per_row = self.num_sf_blocks_per_row
        num_col_chunks = self.num_col_chunks
        elems_per_stage = self.elems_per_stage

        # ---- SMEM allocation ----
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        load_mbar_ptr = storage.load_full_mbar.data_ptr()
        # Swizzled tensor for TMA partition (address-space-correct writes)
        sData_staged = storage.smem_data.get_tensor(
            smem_outer_staged, swizzle=smem_swizzle
        )
        # Flat tensor for manual-swizzle consumer reads
        sData_flat = storage.smem_data.get_tensor(smem_layout_flat)

        # ---- Pipeline setup ----
        load_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=load_mbar_ptr,
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_consumer_warps
            ),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)), (1,)
            ),
            defer_sync=True,
        )

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        # ---- TMA partition (3D: rows x warps x cols_per_warp) ----
        gSrc_tiled = cute.local_tile(
            gInput_tma,
            (_TMA_ROW_TILE, _TMA_NUM_CONSUMER_WARPS, _TMA_COL_TILE),
            (None, None, None),
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sData_staged, 0, 3),  # Group 3 tile modes
            cute.group_modes(gSrc_tiled, 0, 3),
        )

        num_row_tiles = cute.ceil_div(padded_M, _TMA_ROW_TILE)

        # ---- Consumer thread indexing (matches CUDA TmaKernelTraitsTwoBytes) ----
        # 4 threads per row, 8 rows per warp, 2 row iterations per stage
        col_idx_local = lane_idx % Int32(self.THREADS_PER_ROW)
        row_idx_local = lane_idx // Int32(self.THREADS_PER_ROW)

        # ======== Producer warp (warp 0) ========
        if warp_idx == self.producer_warp_id:
            producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_stages
            )

            row_tile_idx = bidx
            while row_tile_idx < num_row_tiles:
                col_chunk = Int32(0)
                while col_chunk < num_col_chunks:
                    load_pipeline.producer_acquire(producer_state)

                    cute.copy(
                        tma_atom,
                        tAgA[(None, row_tile_idx, col_chunk, 0)],
                        tAsA[(None, producer_state.index)],
                        tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                    )

                    producer_state.advance()
                    col_chunk = col_chunk + Int32(1)

                row_tile_idx = row_tile_idx + grid_dim_x

            load_pipeline.producer_tail(producer_state)

        # ======== Consumer warps (warps 1-8) ========
        if warp_idx > 0:
            consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_stages
            )

            # 0-indexed consumer warp id
            consumer_warp_idx = warp_idx - Int32(1)

            # Pre-compute warp tile base offset (constant per warp)
            # SMEM 3D layout: [rows=16, warps=8, cols=64] per stage
            # stride: [64, 1024, 1] → warp tile base = warp * 1024
            warp_tile_elems = _TMA_ROW_TILE * _TMA_COL_TILE  # 1024
            warp_tile_base = consumer_warp_idx * Int32(warp_tile_elems)

            # Float4 base position for this thread (0, 2, 4, 6)
            f4_base = col_idx_local * Int32(2)

            # Global column offset for SF index: warp's column within K
            base_col_in_stage = consumer_warp_idx * Int32(
                _TMA_COL_TILE
            ) + col_idx_local * Int32(self.ELTS_PER_THREAD)

            row_tile_idx = bidx
            while row_tile_idx < num_row_tiles:
                base_row = row_tile_idx * Int32(_TMA_ROW_TILE)

                col_chunk = Int32(0)
                while col_chunk < num_col_chunks:
                    load_pipeline.consumer_wait(consumer_state)
                    stage = consumer_state.index

                    # ---- Read ALL SMEM data with SWIZZLE_128B addressing ----
                    # Within each warp's [16,64] tile, the XOR pattern matches
                    # CUDA's load_input_vec: float4_idx ^= row & 7
                    # Physical elem offset in warp tile for (row, float4 f):
                    #   row * 64 + (f ^ (row & 7)) * 8
                    stage_base = stage * Int32(elems_per_stage)

                    # Row iteration 0 (row_idx_local = 0..7)
                    r0_xor = row_idx_local & Int32(7)
                    r0_f4_0 = f4_base ^ r0_xor
                    r0_f4_1 = (f4_base + Int32(1)) ^ r0_xor
                    r0_row_base = (
                        stage_base
                        + warp_tile_base
                        + row_idx_local * Int32(_TMA_COL_TILE)
                    )
                    r0_addr_0 = get_smem_ptr_as_int32(
                        sData_flat, r0_row_base + r0_f4_0 * Int32(8)
                    )
                    r0_addr_1 = get_smem_ptr_as_int32(
                        sData_flat, r0_row_base + r0_f4_1 * Int32(8)
                    )
                    r0_h0, r0_h1, r0_h2, r0_h3 = ld_shared_v4_u32(r0_addr_0)
                    r0_h4, r0_h5, r0_h6, r0_h7 = ld_shared_v4_u32(r0_addr_1)

                    # Row iteration 1 (row = row_idx_local + 8)
                    r1_row = row_idx_local + Int32(self.ROWS_PER_WARP)
                    r1_xor = r1_row & Int32(7)
                    r1_f4_0 = f4_base ^ r1_xor
                    r1_f4_1 = (f4_base + Int32(1)) ^ r1_xor
                    r1_row_base = (
                        stage_base + warp_tile_base + r1_row * Int32(_TMA_COL_TILE)
                    )
                    r1_addr_0 = get_smem_ptr_as_int32(
                        sData_flat, r1_row_base + r1_f4_0 * Int32(8)
                    )
                    r1_addr_1 = get_smem_ptr_as_int32(
                        sData_flat, r1_row_base + r1_f4_1 * Int32(8)
                    )
                    r1_h0, r1_h1, r1_h2, r1_h3 = ld_shared_v4_u32(r1_addr_0)
                    r1_h4, r1_h5, r1_h6, r1_h7 = ld_shared_v4_u32(r1_addr_1)

                    # ---- Quantize and write: both row iterations ----
                    # Global column base for SF index computation
                    global_col_base = col_chunk * Int32(_TMA_COLS_PER_STAGE)
                    sf_col = (global_col_base + base_col_in_stage) // Int32(
                        NVFP4_SF_VEC_SIZE
                    )

                    # Row iteration 0
                    global_row_0 = base_row + row_idx_local
                    self._quantize_sf_block(
                        r0_h0,
                        r0_h1,
                        r0_h2,
                        r0_h3,
                        r0_h4,
                        r0_h5,
                        r0_h6,
                        r0_h7,
                        global_row_0,
                        sf_col,
                        global_scale_value,
                        M,
                        padded_M,
                        padded_sf_cols,
                        mOutput,
                        mScales,
                    )

                    # Row iteration 1
                    global_row_1 = base_row + row_idx_local + Int32(self.ROWS_PER_WARP)
                    self._quantize_sf_block(
                        r1_h0,
                        r1_h1,
                        r1_h2,
                        r1_h3,
                        r1_h4,
                        r1_h5,
                        r1_h6,
                        r1_h7,
                        global_row_1,
                        sf_col,
                        global_scale_value,
                        M,
                        padded_M,
                        padded_sf_cols,
                        mOutput,
                        mScales,
                    )

                    # ---- Release pipeline after all work (matches CUDA pattern) ----
                    load_pipeline.consumer_release(consumer_state)
                    consumer_state.advance()

                    col_chunk = col_chunk + Int32(1)

                # Zero padding SF columns for swizzled layouts
                if cutlass.const_expr(self.sf_layout != SF_LAYOUT_LINEAR):
                    consumer_tid = (warp_idx - Int32(1)) * Int32(32) + lane_idx
                    if consumer_tid < _TMA_ROW_TILE:
                        pad_row_idx = base_row + consumer_tid
                        if pad_row_idx < padded_M:
                            padding_sf = Int32(num_sf_blocks_per_row)
                            while padding_sf < padded_sf_cols:
                                sf_offset = self._compute_sf_offset(
                                    pad_row_idx, padding_sf, padded_sf_cols
                                )
                                mScales[sf_offset] = Uint8(0)
                                padding_sf = padding_sf + Int32(1)

                row_tile_idx = row_tile_idx + grid_dim_x

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# PyTorch Integration with TVM-FFI
# =============================================================================


def _kernel_source_files() -> Tuple[str, ...]:
    """Source files whose content invalidates the on-disk kernel cache."""
    from ...cute_dsl import fp4_common, narrow_cvt
    from .. import quantization_cute_dsl_utils

    # narrow_cvt rewrites the helpers' inline PTX on SM8x.
    return (
        __file__,
        fp4_common.__file__,
        narrow_cvt.__file__,
        quantization_cute_dsl_utils.__file__,
    )


_CUTE_DSL_MODULE = "nvfp4_quantize"


def _nvfp4_kernel_name(
    variant: str,
    dtype_key: str,
    K: int,
    sf_layout: int,
    enable_pdl: bool,
    disable_fp4_quant_fast_math: bool,
    silu_and_mul: bool,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    global_scale_is_tensor: bool = True,
    smooth_quant: bool = False,
    pair_fp8_blocks: bool = False,
    fold_out_scale: bool = False,
    threads: int | None = None,
    has_valid_rows: bool = False,
    rows_per_group: int = 0,
    sf_rows_per_group: int = 0,
    threads_per_row: int | None = None,
    sf_zero_alignment: int = 0,
    sf_unit: int = 0,
) -> str:
    """Specialization name within the nvfp4_quantize module, encoding every
    parameter that affects codegen.
    """
    if has_valid_rows:
        variant += "_validrows"
    if rows_per_group:
        variant += f"_rowlimits{rows_per_group}"
    if sf_rows_per_group:
        variant += f"_sfrows{sf_rows_per_group}"
    if sf_zero_alignment:
        variant += f"_sfz{sf_zero_alignment}"
    name = f"{variant}_{dtype_key}_k{K}_sf{sf_layout}_pdl{int(enable_pdl)}"
    if not global_scale_is_tensor:
        name += "_host_sf"
    if silu_and_mul:
        name += "_silu"
    if smooth_quant:
        name += "_smooth"
    if pair_fp8_blocks:
        name += "_fp8pair"
    if disable_fp4_quant_fast_math:
        name += "_nofastmath"
    if nvfp4_4over6_config is not None:
        # The same token keys the MoE autotuner cache, so the two cannot drift.
        name += f"_{nvfp4_4over6_cache_key(nvfp4_4over6_config)}"
    if fold_out_scale:
        name += "_folded"
    if threads is not None:
        name += f"_t{threads}"
    if threads_per_row is not None and threads_per_row != threads:
        name += f"_tpr{threads_per_row}"
    if sf_unit:
        name += f"_sfu{sf_unit}"
    return name


# =============================================================================
# CuTe-DSL Kernel Class for the 128x4 Swizzled Layout — Tile Iteration (SM107)
# =============================================================================

# 4-column groups per tile, threads per CTA, persistent CTAs per SM.
_TILE128X4_COL_GROUPS = 2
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


class NVFP4QuantizeTile128x4Kernel:
    """
    NVFP4 quantization for the 128x4 scale layout, one 128-row x (4*G)-SF-column
    tile per CTA iteration; see MXFP8QuantizeTile128x4Kernel in
    mxfp8_quantize.py for the rationale. One lane per 16-element SF block
    (16 B of FP8 or 32 B of FP16/BF16 input, 8 B of FP4 output); the tile's
    contiguous 512*G B of scales are staged in shared memory and written back
    with full-line stores. Loads are clamped rather than predicated; only
    stores are predicated. Plain quantization only (no SwiGLU / smoothing).
    """

    def __init__(
        self,
        dtype: cutlass.Numeric,
        K: int,
        enable_pdl: bool = False,
        disable_fp4_quant_fast_math: bool = False,
        nvfp4_4over6_config: NVFP44Over6Config | None = None,
        col_groups: int = 2,
    ):
        self.dtype = dtype
        self.K = K
        self.is_bfloat16 = dtype == cutlass.BFloat16
        self.is_fp8 = dtype == cutlass.Float8E4M3FN
        self.enable_pdl = enable_pdl
        self.disable_fp4_quant_fast_math = disable_fp4_quant_fast_math
        self.nvfp4_4over6_config = nvfp4_4over6_config
        assert K % NVFP4_SF_VEC_SIZE == 0
        self.num_sf_blocks_per_row = K // NVFP4_SF_VEC_SIZE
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
        global_scale: Union[Float32, cute.Tensor],
        stream,
    ):
        self.kernel(mInput, mOutput, mScales, M, padded_M, global_scale).launch(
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
        global_scale: Union[Float32, cute.Tensor],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(isinstance(global_scale, cute.Tensor)):
            global_scale_value = Float32(global_scale[Int32(0)])
        else:
            global_scale_value = global_scale
        row_amax = Float32(0.0)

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
            elem_base = sf_col_load * NVFP4_SF_VEC_SIZE

            p = Int32(0)
            while p < self.passes:
                local_r = p * rows_per_pass + row_in_pass
                r = row0 + local_r
                row_valid = r < M
                r_load = cutlass.min(r, M - 1)
                row_input = mInput[r_load, None]
                scale_fp8, packed64 = _dispatch_process_nvfp4_block(
                    row_input,
                    elem_base,
                    global_scale_value,
                    row_amax,
                    self.K,
                    self.is_bfloat16,
                    self.is_fp8,
                    False,
                    self.disable_fp4_quant_fast_math,
                    self.nvfp4_4over6_config,
                )
                if row_valid and col_valid:
                    row_output = mOutput[r, None]
                    out_base = sf_col_load * (NVFP4_SF_VEC_SIZE // 2)
                    st_global_u64(get_ptr_as_int64(row_output, out_base), packed64)
                else:
                    scale_fp8 = Uint8(0)
                s_off = (local_r % 32) * 16 + (local_r // 32) * 4 + col_smem_off
                s_scales[s_off] = scale_fp8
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


@functools.cache
def _get_compiled_kernel_nvfp4_tile128x4(
    dtype_key: str,
    K: int,
    enable_pdl: bool = False,
    disable_fp4_quant_fast_math: bool = False,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    global_scale_is_tensor: bool = True,
    col_groups: int = 2,
) -> Tuple[Callable, int]:
    """Get or compile the SM107 128x4 tile kernel. Returns (kernel, col_tiles)."""
    _dtype_map = {
        "float16": cutlass.Float16,
        "bfloat16": cutlass.BFloat16,
        "float8_e4m3fn": cutlass.Float8E4M3FN,
    }
    cutlass_dtype = _dtype_map[dtype_key]
    kernel_obj = NVFP4QuantizeTile128x4Kernel(
        cutlass_dtype,
        K,
        enable_pdl,
        disable_fp4_quant_fast_math,
        nvfp4_4over6_config,
        col_groups=col_groups,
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
    global_scale_fake = (
        cute.runtime.make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4)
        if global_scale_is_tensor
        else Float32(1.0)
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled_kernel = build_and_load_cute_dsl_kernel(
        _CUTE_DSL_MODULE,
        _nvfp4_kernel_name(
            f"tile128x4g{col_groups}",
            dtype_key,
            K,
            SF_LAYOUT_128x4,
            enable_pdl,
            disable_fp4_quant_fast_math,
            False,
            nvfp4_4over6_config,
            global_scale_is_tensor,
        ),
        lambda: cute.compile(
            kernel_obj,
            input_fake,
            output_fake,
            scales_fake,
            Int32(1),  # Dummy M
            Int32(128),  # Dummy padded_M
            Int32(1),  # Dummy num_blocks
            global_scale_fake,
            stream_fake,
            options="--enable-tvm-ffi",
        ),
        extra_key_files=_kernel_source_files(),
    )
    return compiled_kernel, kernel_obj.col_tiles


@functools.cache
def _get_compiled_kernel_nvfp4(
    dtype_key: str,
    K: int,
    sf_layout: int = SF_LAYOUT_128x4,
    enable_pdl: bool = False,
    disable_fp4_quant_fast_math: bool = False,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    silu_and_mul: bool = False,
    global_scale_is_tensor: bool = True,
    smooth_quant: bool = False,
    pair_fp8_blocks: bool = False,
) -> Tuple[Callable, int]:
    """
    Get or compile NVFP4 kernel with TVM-FFI.

    Cached by (K, dtype_key, sf_layout, pdl, silu_and_mul,
    global_scale_is_tensor) - M-agnostic, device-independent compilation.

    Args:
        dtype_key: One of "float16", "bfloat16", "float8_e4m3fn".
        silu_and_mul: When True, fuse silu(gate) * up; the input row is 2 * K
            wide (gate then up concatenated) while the output stays K wide.
        global_scale_is_tensor: Whether the global scale is passed as a device
            tensor or a host-side scalar kernel argument.

    Returns:
        For linear layout: (compiled_kernel, sf_blocks_per_tb)
        For swizzled layout: (compiled_kernel, rows_per_block)
    """
    _dtype_map = {
        "float16": cutlass.Float16,
        "bfloat16": cutlass.BFloat16,
        "float8_e4m3fn": cutlass.Float8E4M3FN,
    }
    cutlass_dtype = _dtype_map[dtype_key]
    # Pairing only changes codegen for FP8 input; drop it otherwise so the
    # cache key (and the compiled artifact) is shared with the unpaired kernel.
    pair_fp8_blocks = pair_fp8_blocks and dtype_key == "float8_e4m3fn"
    if smooth_quant and (dtype_key != "bfloat16" or sf_layout == SF_LAYOUT_LINEAR):
        raise ValueError("smooth quantization requires BF16 and a swizzled SF layout")

    # Use symbolic M for dynamic batch sizes
    sym_m = cute.sym_int()
    sym_scale_size = cute.sym_int()

    # Fused inputs have 2*K columns; outputs remain K-wide.
    input_cols = 2 * K if silu_and_mul else K

    # Common fake tensors
    input_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype, (sym_m, input_cols), stride_order=(1, 0), assumed_align=16
    )
    output_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_m, K // 2), stride_order=(1, 0), assumed_align=16
    )
    scales_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_scale_size,), assumed_align=16
    )
    global_scale_fake = (
        cute.runtime.make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4)
        if global_scale_is_tensor
        else Float32(1.0)
    )
    pre_quant_scale_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype, (K,), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    if sf_layout == SF_LAYOUT_LINEAR:
        linear_obj = NVFP4QuantizeLinearKernel(
            cutlass_dtype,
            K,
            enable_pdl,
            disable_fp4_quant_fast_math,
            nvfp4_4over6_config,
            silu_and_mul=silu_and_mul,
            pair_fp8_blocks=pair_fp8_blocks,
        )

        compiled_kernel = build_and_load_cute_dsl_kernel(
            _CUTE_DSL_MODULE,
            _nvfp4_kernel_name(
                "linear",
                dtype_key,
                K,
                sf_layout,
                enable_pdl,
                disable_fp4_quant_fast_math,
                silu_and_mul,
                nvfp4_4over6_config,
                global_scale_is_tensor,
                pair_fp8_blocks=pair_fp8_blocks,
            ),
            lambda: cute.compile(
                linear_obj,
                input_fake,
                output_fake,
                scales_fake,
                Int32(1),  # Dummy M
                Int32(1),  # Dummy total_sf_blocks
                Int32(1),  # Dummy num_blocks
                global_scale_fake,
                stream_fake,
                options="--enable-tvm-ffi",
            ),
            extra_key_files=_kernel_source_files(),
        )

        return compiled_kernel, linear_obj.sf_blocks_per_tb
    else:
        swizzled_obj = NVFP4QuantizeSwizzledKernel(
            cutlass_dtype,
            K,
            sf_layout=sf_layout,
            enable_pdl=enable_pdl,
            disable_fp4_quant_fast_math=disable_fp4_quant_fast_math,
            nvfp4_4over6_config=nvfp4_4over6_config,
            silu_and_mul=silu_and_mul,
            smooth_quant=smooth_quant,
            pair_fp8_blocks=pair_fp8_blocks,
        )

        compiled_kernel = build_and_load_cute_dsl_kernel(
            _CUTE_DSL_MODULE,
            _nvfp4_kernel_name(
                "swizzled",
                dtype_key,
                K,
                sf_layout,
                enable_pdl,
                disable_fp4_quant_fast_math,
                silu_and_mul,
                nvfp4_4over6_config,
                global_scale_is_tensor,
                smooth_quant,
                pair_fp8_blocks=pair_fp8_blocks,
            ),
            lambda: cute.compile(
                swizzled_obj,
                input_fake,
                output_fake,
                scales_fake,
                Int32(1),  # Dummy M
                Int32(128),  # Dummy padded_M
                Int32(1),  # Dummy num_blocks
                global_scale_fake,
                pre_quant_scale_fake,
                stream_fake,
                options="--enable-tvm-ffi",
            ),
            extra_key_files=_kernel_source_files(),
        )

        return compiled_kernel, swizzled_obj.rows_per_block


@functools.cache
def _get_compiled_kernel_nvfp4_per_token(
    dtype_key: str,
    K: int,
    sf_layout: int = SF_LAYOUT_128x4,
    enable_pdl: bool = False,
    disable_fp4_quant_fast_math: bool = False,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    fold_out_scale: bool = False,
    threads: int | None = None,
    has_valid_rows: bool = False,
    rows_per_group: int = 0,
    sf_rows_per_group: int = 0,
    threads_per_row: int | None = None,
    sf_zero_alignment: int = 0,
    sf_unit: int = 0,
) -> Callable:
    _dtype_map = {
        "float16": cutlass.Float16,
        "bfloat16": cutlass.BFloat16,
    }
    cutlass_dtype = _dtype_map[dtype_key]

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
    per_token_scale_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (sym_m,), assumed_align=4
    )
    global_scale_inv_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (1,), assumed_align=4
    )
    out_scale_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (1,), assumed_align=4
    )
    valid_rows_fake = (
        cute.runtime.make_fake_compact_tensor(cutlass.Int32, (1,), assumed_align=4)
        if has_valid_rows
        else None
    )
    if rows_per_group:
        row_limits_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (cute.sym_int(),), assumed_align=4
        )
    else:
        row_limits_fake = None
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    kernel_obj = NVFP4QuantizePerTokenKernel(
        cutlass_dtype,
        K,
        sf_layout=sf_layout,
        enable_pdl=enable_pdl,
        disable_fp4_quant_fast_math=disable_fp4_quant_fast_math,
        nvfp4_4over6_config=nvfp4_4over6_config,
        fold_out_scale=fold_out_scale,
        threads=threads,
        threads_per_row=threads_per_row,
        rows_per_group=rows_per_group,
        sf_rows_per_group=sf_rows_per_group,
        sf_zero_alignment=sf_zero_alignment,
        sf_unit=sf_unit,
    )

    return build_and_load_cute_dsl_kernel(
        _CUTE_DSL_MODULE,
        _nvfp4_kernel_name(
            "per_token",
            dtype_key,
            K,
            sf_layout,
            enable_pdl,
            disable_fp4_quant_fast_math,
            silu_and_mul=False,
            nvfp4_4over6_config=nvfp4_4over6_config,
            fold_out_scale=fold_out_scale,
            threads=kernel_obj.threads,
            has_valid_rows=has_valid_rows,
            rows_per_group=rows_per_group,
            sf_rows_per_group=sf_rows_per_group,
            threads_per_row=kernel_obj.threads_per_row,
            sf_zero_alignment=kernel_obj.sf_zero_alignment,
            sf_unit=kernel_obj.sf_unit,
        ),
        lambda: cute.compile(
            kernel_obj,
            input_fake,
            output_fake,
            scales_fake,
            per_token_scale_fake,
            Int32(1),
            Int32(1),
            global_scale_inv_fake,
            out_scale_fake,
            stream_fake,
            Int32(1),
            valid_rows_fake,
            row_limits_fake,
            options="--enable-tvm-ffi",
        ),
        extra_key_files=_kernel_source_files(),
    )


_TMA_MIN_M = 1024
_TMA_LOG2_MK_THRESHOLD = 25


def _should_use_tma(
    m: int,
    k: int,
    dtype: torch.dtype,
    *,
    is_sm107: bool = False,
    sf_layout: int = SF_LAYOUT_128x4,
) -> bool:
    """Choose the measured SM107 crossover, preserving the explicit override."""
    override = "FLASHINFER_NVFP4_QUANTIZE_USE_TMA"
    if override in os.environ:
        if not _env_flag_enabled(override):
            return False
    elif not (is_sm107 and dtype in (torch.float16, torch.bfloat16)):
        return False
    if dtype == torch.float8_e4m3fn:
        return False
    if k % _TMA_COLS_PER_STAGE != 0:
        return False
    if m < _TMA_MIN_M:
        return False
    if override not in os.environ:
        # Cold-L2 sweeps place the 128x4 crossover earlier: the vector path's
        # scattered scale stores cost more than for 8x4/linear. Require enough
        # rows to amortize the TMA pipeline as well as enough total work; a
        # product threshold avoids floor-log discontinuities at irregular sizes.
        if sf_layout == SF_LAYOUT_128x4:
            # Reserve a row budget for per-column pipeline setup. A plain
            # M*K cutoff selects TMA too early near 1536x4096.
            return m >= 1536 and (m - 1024) * k >= 1 << 22
        min_rows = 3072 if sf_layout == SF_LAYOUT_8x4 else 4096
        return k >= 1024 and m >= min_rows and m * k >= 1 << 24
    # Use log2(M) + log2(K) threshold for the crossover point
    return m.bit_length() - 1 + k.bit_length() - 1 >= _TMA_LOG2_MK_THRESHOLD


@functools.cache
def _get_compiled_kernel_nvfp4_tma(
    dtype_key: str,
    K: int,
    sf_layout: int = SF_LAYOUT_128x4,
    enable_pdl: bool = False,
    disable_fp4_quant_fast_math: bool = False,
    global_scale_is_tensor: bool = True,
) -> Tuple[Callable, int]:
    """
    Get or compile TMA-based NVFP4 kernel with TVM-FFI.

    Cached by (K, dtype_key, sf_layout, pdl, global_scale_is_tensor).
    """
    _dtype_map = {
        "float16": cutlass.Float16,
        "bfloat16": cutlass.BFloat16,
    }
    cutlass_dtype = _dtype_map[dtype_key]
    kernel_obj = NVFP4QuantizeTMAKernel(
        cutlass_dtype,
        K,
        sf_layout=sf_layout,
        enable_pdl=enable_pdl,
        disable_fp4_quant_fast_math=disable_fp4_quant_fast_math,
    )

    sym_m = cute.sym_int()

    input_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype, (sym_m, K), stride_order=(1, 0), assumed_align=16
    )
    output_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_m, K // 2), stride_order=(1, 0), assumed_align=16
    )
    sym_scale_size = cute.sym_int()
    scales_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_scale_size,), assumed_align=16
    )
    global_scale_fake = (
        cute.runtime.make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4)
        if global_scale_is_tensor
        else Float32(1.0)
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    compiled_kernel = build_and_load_cute_dsl_kernel(
        _CUTE_DSL_MODULE,
        _nvfp4_kernel_name(
            "tma",
            dtype_key,
            K,
            sf_layout,
            enable_pdl,
            disable_fp4_quant_fast_math,
            silu_and_mul=False,
            global_scale_is_tensor=global_scale_is_tensor,
        ),
        lambda: cute.compile(
            kernel_obj,
            input_fake,
            output_fake,
            scales_fake,
            Int32(1),  # Dummy M
            Int32(1024),  # Dummy padded_M
            Int32(1),  # Dummy num_blocks
            global_scale_fake,
            stream_fake,
            options="--enable-tvm-ffi",
        ),
        extra_key_files=_kernel_source_files(),
    )

    return compiled_kernel, kernel_obj.rows_per_block


def _nvfp4_outputs(
    out: Optional[Tuple[torch.Tensor, torch.Tensor]],
    m: int,
    k: int,
    scale_output_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fresh ``(fp4 [m, k/2], flat scale [scale_output_size])`` buffers, or views of the
    caller-owned ``out`` destinations (validated: dtype, contiguity, device, size)."""
    if out is None:
        return (
            torch.empty(m, k // 2, dtype=torch.uint8, device=device),
            torch.empty(scale_output_size, dtype=torch.uint8, device=device),
        )
    fp4_out, sf_out = out
    for name, t in (("fp4_out", fp4_out), ("sf_out", sf_out)):
        if t.dtype != torch.uint8 or not t.is_contiguous() or t.device != device:
            raise ValueError(
                f"nvfp4_quantize_cute_dsl out={name} must be a contiguous uint8 "
                f"tensor on {device}"
            )
    if tuple(fp4_out.shape) != (m, k // 2):
        raise ValueError(
            f"nvfp4_quantize_cute_dsl out fp4 shape {tuple(fp4_out.shape)} != {(m, k // 2)}"
        )
    flat = sf_out.view(-1)
    if flat.numel() < scale_output_size:
        raise ValueError(
            f"nvfp4_quantize_cute_dsl out scale buffer holds {flat.numel()} bytes, "
            f"the selected kernel writes {scale_output_size}"
        )
    return fp4_out, flat[:scale_output_size]


def nvfp4_quantize_cute_dsl(
    input: torch.Tensor,
    global_scale: float | torch.Tensor,
    sf_layout: int = SF_LAYOUT_128x4,
    enable_pdl: bool | None = None,
    # Appended last so existing positional construction keeps working.
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
    out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Quantize input tensor to NVFP4 format using the CuTe-DSL kernel.

    GPU implementation matching :func:`flashinfer.quantization.nvfp4_quantize`:

    - E4M3 scale factors (FP8)
    - E2M1 output format (4-bit, 2 values per byte)
    - Supports 128x4, 8x4, and linear scale-factor layouts
    - ``sf_vec_size = 16``

    The kernel is compiled separately for host-scalar and device-tensor
    global scales and handles varying ``M`` (batch size) at runtime without
    recompilation.

    Parameters
    ----------
    input : torch.Tensor
        Input tensor of shape ``[M, K]`` with dtype
        fp16/bf16/float8_e4m3fn.
    global_scale : float or torch.Tensor
        Host-side NVFP4 global scale factor. A single-element tensor is also
        accepted for backward compatibility.
    sf_layout : int
        Scale-factor layout (``0=128x4``, ``1=8x4``, ``2=linear``).
    enable_pdl : bool, optional
        Whether to enable Programmatic Dependent Launch.  Auto-detected
        from device capability (SM >= 9.0) when ``None``.
    nvfp4_4over6 : NVFP44Over6Config or None
        NVFP4 "4over6" scale-candidate search. Requires fp16 / bf16 input.

        - omitted (the default): read the legacy ``FLASHINFER_NVFP4_4OVER6*``
          environment variables.
        - ``None``: 4over6 off. The environment is ignored.
        - :class:`NVFP44Over6Config`: on with exactly that recipe. The
          environment is ignored.

    out : (torch.Tensor, torch.Tensor), optional
        Caller-owned destinations ``(fp4_out, sf_out)``: ``fp4_out`` a contiguous
        ``uint8 [M, K/2]`` view, ``sf_out`` a contiguous ``uint8`` buffer whose
        flat prefix receives the scale factors (it must hold at least the padded
        scale size of the selected path; with the linear layout and M below the
        TMA crossover that is exactly ``M * K/16``). The kernels write straight
        into them (no extra copy); the returned tensors are views of them.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(fp4_tensor, scale_tensor)`` where ``fp4_tensor`` is the
        quantized tensor of shape ``[M, K/2]`` with dtype ``uint8`` and
        ``scale_tensor`` holds the E4M3 scale factors (``uint8``) reshaped
        to ``[padded_rows, K/16]``.
    """
    from ...utils import device_support_pdl, get_compute_capability

    _valid_sf_layouts = (SF_LAYOUT_128x4, SF_LAYOUT_8x4, SF_LAYOUT_LINEAR)
    assert sf_layout in _valid_sf_layouts, (
        f"sf_layout must be one of {_valid_sf_layouts}, got {sf_layout}"
    )
    _supported_dtypes = (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
    assert input.dtype in _supported_dtypes, (
        f"Input dtype must be one of {_supported_dtypes}, got {input.dtype}"
    )
    assert input.is_cuda, "Input must be on CUDA device"

    enable_pdl = device_support_pdl(input.device) if enable_pdl is not False else False

    if input.dim() > 2:
        m = input.numel() // input.shape[-1]
        k = input.shape[-1]
        input = input.reshape(m, k)
    else:
        m, k = input.shape

    assert k % NVFP4_SF_VEC_SIZE == 0, (
        f"K ({k}) must be divisible by NVFP4_SF_VEC_SIZE={NVFP4_SF_VEC_SIZE}"
    )

    # Resolve before the empty-input return so an invalid or fp8-incompatible
    # recipe is rejected (and the environment shim warns) regardless of shape.
    nvfp4_4over6_config = resolve_nvfp4_4over6(nvfp4_4over6)
    if nvfp4_4over6_config is not None and input.dtype == torch.float8_e4m3fn:
        raise nvfp4_4over6_fp8_input_error(input.dtype)

    # Return explicit empty shapes before compiling or launching. In
    # particular, K == 0 would make _compute_optimal_threads divide by zero.
    if m == 0 or k == 0:
        num_sf_blocks_per_row = k // NVFP4_SF_VEC_SIZE
        if sf_layout == SF_LAYOUT_LINEAR:
            padded_sf_cols = num_sf_blocks_per_row
        else:
            padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4
        if out is not None:
            # Same contract as a launch: validated views of the caller's buffers.
            fp4_output, scale_output = _nvfp4_outputs(
                out, m, k, m * padded_sf_cols, input.device
            )
            return fp4_output, scale_output.view(m, padded_sf_cols)
        return (
            torch.empty((m, k // 2), dtype=torch.uint8, device=input.device),
            torch.empty((m, padded_sf_cols), dtype=torch.uint8, device=input.device),
        )

    input = input.contiguous()

    _torch_to_dtype_key = {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float8_e4m3fn: "float8_e4m3fn",
    }
    dtype_key = _torch_to_dtype_key[input.dtype]

    # Never call .item() on a device scale: that would synchronize the stream
    # and make this path illegal during CUDA graph capture.
    global_scale_is_tensor = isinstance(global_scale, torch.Tensor)
    if global_scale_is_tensor:
        global_scale_arg = (
            cast(torch.Tensor, global_scale)
            .float()
            .reshape(1)
            .contiguous()
            .to(input.device)
        )
    else:
        global_scale_arg = float(global_scale)

    num_sm = get_device_sm_count(input.device)

    num_sf_blocks_per_row = k // NVFP4_SF_VEC_SIZE

    disable_fp4_quant_fast_math = _env_flag_enabled(
        "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"
    )
    # The TMA kernel has no recipe parameter, so it is only eligible for
    # standard NVFP4.
    is_sm107 = get_compute_capability(input.device) == (10, 7)
    use_tma = (
        _should_use_tma(
            m,
            k,
            input.dtype,
            is_sm107=is_sm107,
            sf_layout=sf_layout,
        )
        and nvfp4_4over6_config is None
    )

    if use_tma:
        tma_row_tile = _TMA_ROW_TILE
        if sf_layout == SF_LAYOUT_LINEAR:
            padded_m = _round_up(m, tma_row_tile)
            padded_sf_cols = num_sf_blocks_per_row
        elif sf_layout == SF_LAYOUT_8x4:
            # The TMA tile is 16 rows, but the public scale layout pads to 8.
            # The kernel predicates scale stores against padded_M, so the
            # final half-tile does not need an extra eight output rows.
            padded_m = _round_up(m, 8)
            padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4
        else:
            padded_m = _round_up(m, max(tma_row_tile, ROW_TILE_SIZE))
            padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4

        scale_output_size = padded_m * padded_sf_cols

        with torch.cuda.device(input.device):
            kernel_fn, rows_per_block = _get_compiled_kernel_nvfp4_tma(
                dtype_key,
                k,
                sf_layout,
                enable_pdl,
                disable_fp4_quant_fast_math,
                global_scale_is_tensor,
            )

            # Match CUDA TMA kernel: grid = min(row_tiles, SM_count * 2)
            tma_target_grid = num_sm * 2
            num_blocks = min(
                (padded_m + rows_per_block - 1) // rows_per_block, tma_target_grid
            )

            fp4_output, scale_output = _nvfp4_outputs(
                out, m, k, scale_output_size, input.device
            )

            kernel_fn(
                input,
                fp4_output,
                scale_output,
                m,
                padded_m,
                num_blocks,
                global_scale_arg,
            )

        if sf_layout == SF_LAYOUT_LINEAR:
            scale_output = scale_output[: m * num_sf_blocks_per_row]

        # Reshape using padded_sf_cols for swizzled layouts (the buffer is
        # physically padded and stores data in swizzled order).  For linear
        # layout the padding is already trimmed above.
        scale_output = scale_output.reshape(-1, padded_sf_cols)

        return fp4_output, scale_output

    # Non-TMA path: dual-path dispatch
    with torch.cuda.device(input.device):
        kernel_fn, block_unit = _get_compiled_kernel_nvfp4(
            dtype_key,
            k,
            sf_layout,
            enable_pdl,
            disable_fp4_quant_fast_math,
            nvfp4_4over6_config,
            global_scale_is_tensor=global_scale_is_tensor,
            # SM107 only: FP8 input keeps two strided SF blocks per thread. Gated on
            # the dtype here so FP16/BF16 do not compile a duplicate (identical)
            # kernel under the "_fp8pair" cache name.
            pair_fp8_blocks=is_sm107 and input.dtype == torch.float8_e4m3fn,
        )

        blocks_per_sm = _BLOCKS_PER_SM
        if m * k >= 1 << 20 and is_sm107:
            # Rubin cold-L2 sweeps: two persistent CTAs per SM beat four for the
            # vector kernels at every layout and input dtype (up to 8% for FP8
            # input); one is clearly worse. Small inputs keep the default.
            blocks_per_sm = 2
        target_grid = num_sm * blocks_per_sm

        if sf_layout == SF_LAYOUT_LINEAR:
            padded_m = m
            padded_sf_cols = num_sf_blocks_per_row
            total_sf_blocks = m * num_sf_blocks_per_row
            scale_output_size = total_sf_blocks

            sf_blocks_per_tb = block_unit
            num_blocks = min(
                (total_sf_blocks + sf_blocks_per_tb - 1) // sf_blocks_per_tb,
                target_grid,
            )

            fp4_output, scale_output = _nvfp4_outputs(
                out, m, k, scale_output_size, input.device
            )

            kernel_fn(
                input,
                fp4_output,
                scale_output,
                m,
                total_sf_blocks,
                num_blocks,
                global_scale_arg,
            )
        else:
            if sf_layout == SF_LAYOUT_8x4:
                row_tile_size = 8
            else:
                row_tile_size = ROW_TILE_SIZE  # 128
            padded_m = ((m + row_tile_size - 1) // row_tile_size) * row_tile_size
            padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4
            scale_output_size = padded_m * padded_sf_cols

            fp4_output, scale_output = _nvfp4_outputs(
                out, m, k, scale_output_size, input.device
            )

            use_tile = (
                is_sm107
                and sf_layout == SF_LAYOUT_128x4
                and _use_sm107_tile128x4(m, k, input.element_size())
            )
            if use_tile:
                # SM107 only: 128-row tiles with shared-memory-staged scales on the
                # vector path (TMA, when eligible, was chosen above).
                tile_fn, col_tiles = _get_compiled_kernel_nvfp4_tile128x4(
                    dtype_key,
                    k,
                    enable_pdl,
                    disable_fp4_quant_fast_math,
                    nvfp4_4over6_config,
                    global_scale_is_tensor,
                    _TILE128X4_COL_GROUPS,
                )
                num_blocks = min(
                    (padded_m // ROW_TILE_SIZE) * col_tiles,
                    num_sm * _TILE128X4_BLOCKS_PER_SM,
                )
                tile_fn(
                    input,
                    fp4_output,
                    scale_output,
                    m,
                    padded_m,
                    num_blocks,
                    global_scale_arg,
                )
            else:
                rows_per_block = block_unit
                num_blocks = min(
                    (padded_m + rows_per_block - 1) // rows_per_block,
                    target_grid,
                )
                kernel_fn(
                    input,
                    fp4_output,
                    scale_output,
                    m,
                    padded_m,
                    num_blocks,
                    global_scale_arg,
                    input[0],
                )

    # Reshape using padded_sf_cols: for swizzled layouts the buffer includes
    # column padding; for linear layout padded_sf_cols == num_sf_blocks_per_row.
    scale_output = scale_output.reshape(-1, padded_sf_cols)

    return fp4_output, scale_output


def nvfp4_quantize_smooth_cute_dsl(
    input: torch.Tensor,
    pre_quant_scale: torch.Tensor,
    global_scale: torch.Tensor,
    enable_pdl: bool | None = None,
    # Appended last so existing positional construction keeps working.
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse BF16 channel smoothing into the 128x4 NVFP4 quantizer.

    ``nvfp4_4over6`` follows the same three-state contract as
    :func:`nvfp4_quantize_cute_dsl`.
    """
    from ...utils import device_support_pdl

    if input.ndim != 2 or input.dtype != torch.bfloat16 or not input.is_cuda:
        raise ValueError("input must be a 2-D CUDA BF16 tensor")
    m, k = input.shape
    if k % NVFP4_SF_VEC_SIZE != 0:
        raise ValueError(f"K ({k}) must be divisible by {NVFP4_SF_VEC_SIZE}")
    if (
        pre_quant_scale.dtype != torch.bfloat16
        or not pre_quant_scale.is_cuda
        or pre_quant_scale.numel() != k
    ):
        raise ValueError("pre_quant_scale must be a CUDA BF16 tensor with K elements")

    input = input.contiguous()
    pre_quant_scale = pre_quant_scale.reshape(k).contiguous()
    # Vectorized BF16 loads require physical alignment; contiguous
    # storage-offset views can still have a misaligned data pointer.
    if input.data_ptr() % 16 != 0:
        input = input.clone()
    if pre_quant_scale.data_ptr() % 16 != 0:
        pre_quant_scale = pre_quant_scale.clone()
    global_scale_arg = global_scale.float().reshape(1).contiguous().to(input.device)
    enable_pdl = device_support_pdl(input.device) if enable_pdl is not False else False
    # Resolved before the empty-input return, see nvfp4_quantize_cute_dsl.
    nvfp4_4over6_config = resolve_nvfp4_4over6(nvfp4_4over6)

    num_sf_blocks_per_row = k // NVFP4_SF_VEC_SIZE
    padded_m = _round_up(m, ROW_TILE_SIZE)
    padded_sf_cols = _round_up(num_sf_blocks_per_row, 4)
    scale_output_size = padded_m * padded_sf_cols

    fp4_output = torch.empty(m, k // 2, dtype=torch.uint8, device=input.device)
    scale_output = torch.empty(
        scale_output_size, dtype=torch.uint8, device=input.device
    )
    if m == 0 or k == 0:
        return fp4_output, scale_output.reshape(m, padded_sf_cols)

    kernel_fn, rows_per_block = _get_compiled_kernel_nvfp4(
        "bfloat16",
        k,
        SF_LAYOUT_128x4,
        enable_pdl,
        _env_flag_enabled("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"),
        nvfp4_4over6_config,
        global_scale_is_tensor=True,
        smooth_quant=True,
    )
    num_blocks = min(
        (padded_m + rows_per_block - 1) // rows_per_block,
        get_device_sm_count(input.device) * _BLOCKS_PER_SM,
    )
    kernel_fn(
        input,
        fp4_output,
        scale_output,
        m,
        padded_m,
        num_blocks,
        global_scale_arg,
        pre_quant_scale,
    )
    return fp4_output, scale_output.reshape(-1, padded_sf_cols)


def silu_and_mul_nvfp4_quantize_cute_dsl(
    input: torch.Tensor,
    global_scale: torch.Tensor,
    sf_layout: int = SF_LAYOUT_128x4,
    enable_pdl: bool | None = None,
    # Appended last so existing positional construction keeps working.
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Apply SwiGLU and NVFP4 quantization using CuTe-DSL.

    Computes ``silu(input[..., :K]) * input[..., K:]`` before quantization.

    Parameters
    ----------
    input : torch.Tensor
        FP16/BF16 tensor of shape ``[..., 2K]``. Leading dimensions are
        flattened into M.
    global_scale : torch.Tensor
        Float32 scale of shape ``[1]``.
    sf_layout : int
        Scale layout: 0 for 128x4, 1 for 8x4, or 2 for linear.
    enable_pdl : bool, optional
        Enable Programmatic Dependent Launch. Auto-detected when None.
    nvfp4_4over6 : NVFP44Over6Config or None
        NVFP4 "4over6" scale-candidate search. Requires fp16 / bf16 input.

        - omitted (the default): read the legacy ``FLASHINFER_NVFP4_4OVER6*``
          environment variables.
        - ``None``: 4over6 off. The environment is ignored.
        - :class:`NVFP44Over6Config`: on with exactly that recipe. The
          environment is ignored.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        Packed FP4 values of shape ``[M, K/2]`` and their uint8 E4M3 scales.
    """
    from ...utils import device_support_pdl

    _valid_sf_layouts = (SF_LAYOUT_128x4, SF_LAYOUT_8x4, SF_LAYOUT_LINEAR)
    assert sf_layout in _valid_sf_layouts, (
        f"sf_layout must be one of {_valid_sf_layouts}, got {sf_layout}"
    )
    _supported_dtypes = (torch.float16, torch.bfloat16)
    assert input.dtype in _supported_dtypes, (
        f"SwiGLU NVFP4 input dtype must be one of {_supported_dtypes}, "
        f"got {input.dtype}"
    )
    assert input.is_cuda, "Input must be on CUDA device"

    enable_pdl = device_support_pdl(input.device) if enable_pdl is not False else False

    # Flatten leading dimensions into M.
    input_cols = input.shape[-1]
    assert input_cols % 2 == 0, (
        "the last dimension must be even (gate and up concatenated)"
    )
    k = input_cols // 2
    assert k % NVFP4_SF_VEC_SIZE == 0, (
        f"K ({k}) must be divisible by NVFP4_SF_VEC_SIZE={NVFP4_SF_VEC_SIZE}"
    )
    # Multiply leading dimensions so zero-width inputs remain valid.
    m = 1
    for dim in input.shape[:-1]:
        m *= int(dim)
    # Resolved before the empty-input return, see nvfp4_quantize_cute_dsl.
    nvfp4_4over6_config = resolve_nvfp4_4over6(nvfp4_4over6)

    # Return empty outputs without compiling or launching.
    if m == 0 or k == 0:
        num_sf_blocks_per_row = k // NVFP4_SF_VEC_SIZE
        if sf_layout == SF_LAYOUT_LINEAR:
            padded_sf_cols = num_sf_blocks_per_row
        else:
            padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4
        return (
            torch.empty((m, k // 2), dtype=torch.uint8, device=input.device),
            torch.empty((m, padded_sf_cols), dtype=torch.uint8, device=input.device),
        )

    input = input.reshape(m, input_cols)
    input = input.contiguous()
    # Clone storage-offset views that violate the kernel's 16-byte alignment.
    if input.data_ptr() % 16 != 0:
        input = input.clone()

    _torch_to_dtype_key = {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
    }
    dtype_key = _torch_to_dtype_key[input.dtype]

    if isinstance(global_scale, torch.Tensor):
        global_scale_tensor = (
            global_scale.float().reshape(1).contiguous().to(input.device)
        )
    else:
        global_scale_tensor = torch.tensor(
            [float(global_scale)], dtype=torch.float32, device=input.device
        )

    num_sm = get_device_sm_count(input.device)
    num_sf_blocks_per_row = k // NVFP4_SF_VEC_SIZE

    disable_fp4_quant_fast_math = _env_flag_enabled(
        "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"
    )

    # SwiGLU fusion uses the non-TMA vectorized-load kernels only.
    kernel_fn, block_unit = _get_compiled_kernel_nvfp4(
        dtype_key,
        k,
        sf_layout,
        enable_pdl,
        disable_fp4_quant_fast_math,
        nvfp4_4over6_config,
        silu_and_mul=True,
    )

    target_grid = num_sm * _BLOCKS_PER_SM

    if sf_layout == SF_LAYOUT_LINEAR:
        padded_sf_cols = num_sf_blocks_per_row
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

        kernel_fn(
            input,
            fp4_output,
            scale_output,
            m,
            total_sf_blocks,
            num_blocks,
            global_scale_tensor,
        )
    else:
        if sf_layout == SF_LAYOUT_8x4:
            row_tile_size = 8
        else:
            row_tile_size = ROW_TILE_SIZE  # 128
        padded_m = ((m + row_tile_size - 1) // row_tile_size) * row_tile_size
        padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4
        scale_output_size = padded_m * padded_sf_cols

        rows_per_block = block_unit
        num_blocks = min(
            (padded_m + rows_per_block - 1) // rows_per_block,
            target_grid,
        )

        fp4_output = torch.empty(m, k // 2, dtype=torch.uint8, device=input.device)
        scale_output = torch.empty(
            scale_output_size, dtype=torch.uint8, device=input.device
        )

        kernel_fn(
            input,
            fp4_output,
            scale_output,
            m,
            padded_m,
            num_blocks,
            global_scale_tensor,
            input[0, :k],
        )

    # Return scales in their layout-specific 2D shape.
    scale_output = scale_output.reshape(-1, padded_sf_cols)

    return fp4_output, scale_output


def nvfp4_quantize_per_token_cute_dsl(
    input: torch.Tensor,
    global_scale_inv: torch.Tensor,
    sf_layout: int = SF_LAYOUT_128x4,
    enable_pdl: bool | None = None,
    out_scale: torch.Tensor | None = None,
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
    valid_rows: torch.Tensor | None = None,
    row_limits: torch.Tensor | None = None,
    rows_per_group: int | None = None,
    sf_rows_per_group: int | None = None,
    expected_rows: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Per-token NVFP4 activation quantization using the CuTe-DSL kernel.

    Unlike :func:`nvfp4_quantize_cute_dsl`, which applies a single global
    scale, this variant computes one quantization scale **per row (token)** of
    the activation. Each row is scaled independently so that its largest
    magnitude maps to the NVFP4 dynamic range, and the resulting per-token
    scale is returned alongside the packed FP4 output and the E4M3 block
    scale factors.

    - E4M3 block scale factors (FP8), ``sf_vec_size = 16``
    - E2M1 output format (4-bit, 2 values per byte)
    - Supports 128x4, 8x4, and linear scale-factor layouts

    The kernel is compiled per specialization ``(K, dtype, sf_layout,
    enable_pdl, nvfp4_4over6, fast_math, out_scale is not None,
    valid_rows is not None, rows_per_group, sf_rows_per_group, threads,
    threads_per_row)`` and reuses the compiled kernel across varying ``M``
    values that select the same CTA geometry ``(threads, threads_per_row)``;
    crossing into a different CTA geometry bucket selects or compiles another
    specialization.

    Parameters
    ----------
    input : torch.Tensor
        2-D activation tensor of shape ``[M, K]`` with dtype fp16/bf16. ``K``
        must be divisible by ``NVFP4_SF_VEC_SIZE`` (16).
    global_scale_inv : torch.Tensor
        Scalar tensor (``float32``) holding the inverse global scale applied on
        top of the per-token scale. A Python ``float`` is also accepted and
        wrapped into a tensor internally.
    sf_layout : int
        Scale-factor layout (``0=128x4``, ``1=8x4``, ``2=linear``).
    enable_pdl : bool, optional
        Whether to enable Programmatic Dependent Launch. Auto-detected from
        device capability (SM >= 9.0) when ``None``; pass ``False`` to force it
        off.
    out_scale : torch.Tensor, optional
        Scalar tensor (``float32``, same device) the returned
        ``per_token_scale`` is multiplied by, folded in by the kernel so a
        downstream output scalar needs no separate pass. Does not change
        ``fp4_output`` or ``scale_output``.
    nvfp4_4over6 : NVFP44Over6Config or None
        NVFP4 "4over6" scale-candidate search. Requires fp16 / bf16 input.

        - omitted (the default): read the legacy ``FLASHINFER_NVFP4_4OVER6*``
          environment variables.
        - ``None``: 4over6 off. The environment is ignored.
        - :class:`NVFP44Over6Config`: on with exactly that recipe. The
          environment is ignored.

    valid_rows : torch.Tensor, optional
        Contiguous CUDA int32 tensor of shape ``[1]`` on the input device,
        containing the live prefix length in ``[0, M]``. The count may change
        between CUDA graph replays. Only that prefix is quantized; scale-factor
        padding through its final layout tile is zeroed. Values and scales
        beyond that prefix and its scale padding are unspecified. Omit to
        quantize all rows. Output allocation shapes remain unchanged.
    row_limits : torch.Tensor, optional
        Contiguous CUDA int32 vector on the input device with one absolute
        exclusive row limit per consecutive group of ``rows_per_group`` rows.
        Only rows below their group's limit and inside ``valid_rows`` are
        quantized. Inactive rows have zero block scales; their packed values
        and per-token scales are unspecified. Limits may change during graph
        replay and are read after the PDL wait. The vector must cover the
        input allocation; each limit must lie within its group's row interval.
    rows_per_group : int, optional
        Positive compile-time group size, required exactly when ``row_limits``
        is supplied. Omit both arguments to quantize every row in the prefix.
    sf_rows_per_group : int, optional
        Physical SF row pitch for each logical row group, for routed MoE
        workspaces. Requires ``row_limits`` and the 128x4 SF layout; must be a
        multiple of 128 at least as large as ``rows_per_group``. Physical scale
        rows beyond each logical group are unspecified. Omit to retain the
        contiguous SF row layout.
    expected_rows : int, optional
        Positive launch-geometry hint for the expected number of active rows
        when ``input`` is over-allocated (e.g. routed MoE workspaces with
        ``valid_rows``). Does not limit which rows are processed (use
        ``valid_rows`` / ``row_limits`` for masking), but changing it to a
        value that selects a different ``(threads, threads_per_row)`` CTA
        geometry can select or trigger compilation of another kernel
        specialization. Omit to size CTA geometry from ``input.shape[0]``.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``(fp4_output, scale_output, per_token_scale)`` where:

        - ``fp4_output`` is the packed quantized tensor of shape ``[M, K/2]``
          with dtype ``uint8`` (two E2M1 values per byte).
        - ``scale_output`` holds the E4M3 block scale factors (``uint8``)
          reshaped to ``[padded_rows, padded_sf_cols]``. The padding depends on
          ``sf_layout``: ``linear`` keeps ``M`` rows, while ``128x4`` / ``8x4``
          pad rows and columns up to the layout tile.
        - ``per_token_scale`` is the per-row quantization scale of shape
          ``[M]`` with dtype ``float32``, multiplied by ``out_scale`` when one
          is given.
    """
    return _nvfp4_quantize_per_token_cute_dsl(
        input,
        global_scale_inv,
        sf_layout=sf_layout,
        enable_pdl=enable_pdl,
        out_scale=out_scale,
        nvfp4_4over6=nvfp4_4over6,
        valid_rows=valid_rows,
        row_limits=row_limits,
        rows_per_group=rows_per_group,
        sf_rows_per_group=sf_rows_per_group,
        expected_rows=expected_rows,
        sf_zero_alignment=0,
    )


def _nvfp4_quantize_per_token_cute_dsl(
    input: torch.Tensor,
    global_scale_inv: torch.Tensor,
    sf_layout: int = SF_LAYOUT_128x4,
    enable_pdl: bool | None = None,
    out_scale: torch.Tensor | None = None,
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
    valid_rows: torch.Tensor | None = None,
    row_limits: torch.Tensor | None = None,
    rows_per_group: int | None = None,
    sf_rows_per_group: int | None = None,
    expected_rows: int | None = None,
    sf_zero_alignment: int = 0,
    sf_unit: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal implementation with opt-in ``sf_zero_alignment`` and ``sf_unit`` for MoE callers.

    ``sf_unit`` (2) selects the unit-mode kernel for routed MoE activations: bf16 input,
    128x4 scale factors with ``rows_per_group == sf_rows_per_group == 128`` and the plain
    quantization recipe. Rows are staged with TMA bulk copies (not-live rows stage 16 bytes)
    and the scale-factor bytes leave as whole 128-byte chunks. Output is bit-identical to the
    default kernel. For any other call the argument is ignored.
    """
    from ...utils import device_support_pdl

    _valid_sf_layouts = (SF_LAYOUT_128x4, SF_LAYOUT_8x4, SF_LAYOUT_LINEAR)
    assert sf_layout in _valid_sf_layouts, (
        f"sf_layout must be one of {_valid_sf_layouts}, got {sf_layout}"
    )
    _supported_dtypes = (torch.float16, torch.bfloat16)
    assert input.dtype in _supported_dtypes, (
        f"Per-token NVFP4 input dtype must be one of {_supported_dtypes}, got {input.dtype}"
    )
    assert input.is_cuda, "Input must be on CUDA device"
    assert input.dim() == 2, "Per-token NVFP4 quantization expects a 2D input"

    enable_pdl = device_support_pdl(input.device) if enable_pdl is not False else False
    input = input.contiguous()
    if valid_rows is not None:
        if (
            valid_rows.dtype != torch.int32
            or valid_rows.shape != (1,)
            or valid_rows.device != input.device
            or not valid_rows.is_contiguous()
        ):
            raise ValueError(
                "valid_rows must be a contiguous int32 tensor of shape [1] "
                "on the input device"
            )
    m, k = input.shape
    if row_limits is None:
        if rows_per_group is not None:
            raise ValueError("rows_per_group requires row_limits")
        group_rows = 0
    else:
        if type(rows_per_group) is not int or rows_per_group <= 0:
            raise ValueError("row_limits requires a positive integer rows_per_group")
        group_rows = rows_per_group
        if (
            row_limits.dtype != torch.int32
            or row_limits.ndim != 1
            or row_limits.numel() < (m + group_rows - 1) // group_rows
            or row_limits.device != input.device
            or not row_limits.is_contiguous()
        ):
            raise ValueError(
                "row_limits must be a contiguous int32 vector on the input "
                "device with one entry per row group"
            )
    scale_group_rows = 0
    if sf_rows_per_group is not None:
        if (
            not group_rows
            or sf_layout != SF_LAYOUT_128x4
            or type(sf_rows_per_group) is not int
            or sf_rows_per_group < group_rows
            or sf_rows_per_group % 128
        ):
            raise ValueError(
                "sf_rows_per_group requires row_limits, 128x4 SF layout, and "
                "a multiple of 128 at least as large as rows_per_group"
            )
        scale_group_rows = sf_rows_per_group
    if sf_zero_alignment:
        if (
            type(sf_zero_alignment) is not int
            or sf_zero_alignment <= 0
            or (sf_zero_alignment & (sf_zero_alignment - 1)) != 0
            or not scale_group_rows
            or group_rows % sf_zero_alignment != 0
        ):
            raise ValueError(
                "sf_zero_alignment must be 0 or a positive power of two "
                "dividing rows_per_group when sf_rows_per_group is set"
            )
    assert k % NVFP4_SF_VEC_SIZE == 0, (
        f"K ({k}) must be divisible by NVFP4_SF_VEC_SIZE={NVFP4_SF_VEC_SIZE}"
    )

    _torch_to_dtype_key = {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
    }
    dtype_key = _torch_to_dtype_key[input.dtype]

    def _as_contiguous_f32_scalar(
        t: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        if (
            t.dtype == torch.float32
            and t.shape == (1,)
            and t.is_contiguous()
            and t.device == device
        ):
            return t
        return t.float().reshape(1).contiguous().to(device)

    if isinstance(global_scale_inv, torch.Tensor):
        global_scale_inv_tensor = _as_contiguous_f32_scalar(
            global_scale_inv, input.device
        )
    else:
        global_scale_inv_tensor = torch.tensor(
            [float(global_scale_inv)], dtype=torch.float32, device=input.device
        )

    num_sf_blocks_per_row = k // NVFP4_SF_VEC_SIZE
    if sf_layout == SF_LAYOUT_LINEAR:
        padded_m = m
        padded_sf_cols = num_sf_blocks_per_row
    elif sf_layout == SF_LAYOUT_8x4:
        padded_m = _round_up(m, 8)
        padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4
    else:
        padded_m = _round_up(m, ROW_TILE_SIZE)
        padded_sf_cols = ((num_sf_blocks_per_row + 3) // 4) * 4
    scale_rows = padded_m
    if scale_group_rows:
        padded_m = _round_up(m, group_rows)
        scale_rows = padded_m // group_rows * scale_group_rows

    disable_fp4_quant_fast_math = _env_flag_enabled(
        "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"
    )
    nvfp4_4over6_config = resolve_nvfp4_4over6(nvfp4_4over6)

    fold_out_scale = out_scale is not None
    if fold_out_scale:
        # Same contract as global_scale_inv: the compiled entry takes a
        # contiguous float32 (1,) tensor on the input's device.
        out_scale = _as_contiguous_f32_scalar(out_scale, input.device)
    if expected_rows is not None and (
        type(expected_rows) is not int or expected_rows <= 0
    ):
        raise ValueError("expected_rows must be a positive integer")
    rows_for_cta = m if expected_rows is None else min(m, expected_rows)
    strict_4over6 = (
        nvfp4_4over6_config is not None and not nvfp4_4over6_config.err_use_fast_math
    )
    threads, threads_per_row = _per_token_cta_config(
        k, rows_for_cta, strict_4over6=strict_4over6
    )
    if sf_unit and not (
        input.dtype == torch.bfloat16
        and sf_layout == SF_LAYOUT_128x4
        and group_rows == 128
        and scale_group_rows == 128
        and k % 8 == 0
        and nvfp4_4over6_config is None
        and not disable_fp4_quant_fast_math
        and not fold_out_scale
        and _unit_mode_fits(k, input.device)
    ):
        # Same conditions as the kernel's own gate, plus the shared-memory budget.
        sf_unit = 0
    if sf_unit:
        # One row per warp, 4 warps per CTA, 4 CTAs per SM.
        threads, threads_per_row = 4 * WARP_SIZE, WARP_SIZE
    rows_per_cta = threads // threads_per_row
    target_threads_per_sm = _per_token_target_threads_per_sm(
        num_sf_blocks_per_row, threads_per_row, nvfp4_4over6_config
    )
    if sf_unit:
        target_threads_per_sm = 4 * threads
    # Match the compiled minimum-occupancy budget instead of launching a CTA
    # for every row in the worst-case allocation.
    num_blocks = min(
        (padded_m + rows_per_cta - 1) // rows_per_cta,
        get_device_sm_count(input.device) * max(1, target_threads_per_sm // threads),
    )
    fp4_output = torch.empty(m, k // 2, dtype=torch.uint8, device=input.device)
    scale_output = torch.empty(
        scale_rows * padded_sf_cols, dtype=torch.uint8, device=input.device
    )
    per_token_scale = torch.empty(m, dtype=torch.float32, device=input.device)

    with torch.cuda.device(input.device):
        kernel_fn = _get_compiled_kernel_nvfp4_per_token(
            dtype_key,
            k,
            sf_layout,
            enable_pdl,
            disable_fp4_quant_fast_math,
            nvfp4_4over6_config,
            fold_out_scale,
            threads=threads,
            has_valid_rows=valid_rows is not None,
            rows_per_group=group_rows,
            sf_rows_per_group=scale_group_rows,
            threads_per_row=threads_per_row,
            sf_zero_alignment=sf_zero_alignment,
            sf_unit=sf_unit,
        )
        kernel_fn(
            input,
            fp4_output,
            scale_output,
            per_token_scale,
            m,
            padded_m,
            global_scale_inv_tensor,
            out_scale if fold_out_scale else global_scale_inv_tensor,
            num_blocks,
            valid_rows,
            row_limits,
        )

    scale_output = scale_output.reshape(-1, padded_sf_cols)
    return fp4_output, scale_output, per_token_scale


__all__ = [
    "SF_LAYOUT_128x4",
    "SF_LAYOUT_8x4",
    "SF_LAYOUT_LINEAR",
    "NVFP4QuantizeLinearKernel",
    "NVFP4QuantizeSwizzledKernel",
    "NVFP4QuantizePerTokenKernel",
    "NVFP4QuantizeTMAKernel",
    "nvfp4_quantize_cute_dsl",
    "silu_and_mul_nvfp4_quantize_cute_dsl",
    "nvfp4_quantize_per_token_cute_dsl",
    "_get_compiled_kernel_nvfp4",
    "_get_compiled_kernel_nvfp4_per_token",
    "_get_compiled_kernel_nvfp4_tma",
]
