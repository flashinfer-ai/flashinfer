# SPDX-License-Identifier: Apache-2.0
"""HC adapter for FlashInfer's persistent SM100 mixed-input pipeline."""

import functools
import hashlib
from pathlib import Path
from typing import Any, Optional

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.mixed_input_helpers as mixed_input_utils
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
import cuda.bindings.driver as cuda
import torch

from flashinfer.gemm.kernels.cute_dsl import (
    w8a16_fp8_gemm_sm100,
    w8a16_fp8_gemm_sm100_utils,
)
from flashinfer.gemm.w8a16_fp8_dispatch import (
    _addresses,
    _compile_pointers,
    _max_active_clusters,
    _raw_stream,
)
from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from flashinfer.utils import get_compute_capability


@dsl_user_op
def _prefetch_l2(addr: cutlass.Int64, *, loc=None, ip=None) -> None:
    """prefetch.global.L2 of the 128 B line holding ``addr``."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class HCFp8Gemm(w8a16_fp8_gemm_sm100.Sm100W8A16Fp8GemmKernel):
    """FP8 E4M3FN weights, FP32 row scales and independent HC branch planes.

    The scheduler plane denotes a branch and K partition. Weight branches are
    stacked along rows, activation branches along K, and output planes along tokens.
    This keeps the TensorMaps two-dimensional without copying residuals.
    """

    _warp_role_order = (
        "weight",
        "activation",
        "transform",
        "mma",
        "epilogue",
        "scheduler",
    )

    def __init__(self, tile, *, batches, logical_k, two_sm, swizzle=1, k_splits=1):
        if type(k_splits) is not int or k_splits < 1:
            raise ValueError("K partitions must be a positive integer")
        super().__init__(
            mma_tiler_mnk=tile,
            use_2cta_instrs=two_sm,
            cluster_shape_mn=(2, 1) if two_sm else (1, 1),
            has_bias=False,
            swizzle_size=swizzle,
            raster_along_m=True,
            transform_fragment_size=32,
            enable_pdl=False,
        )
        if logical_k % k_splits or (
            batches * k_splits > 1 and (logical_k // k_splits) % tile[2]
        ):
            raise ValueError("interleaved branches must end at a K tile boundary")
        self.batches = batches
        self.logical_k = logical_k // k_splits
        self.weight_k_splits = k_splits

    @cute.jit
    def wrapper(
        self,
        weight_ptr: cute.Pointer,
        activation_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        n: cutlass.Int64,
        m: cutlass.Int64,
        weight_k: cutlass.Int64,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        self.splits = self.batches * self.weight_k_splits
        activation_k = self.splits * self.logical_k if self.batches > 1 else weight_k
        weight = cute.make_tensor(
            weight_ptr,
            cute.make_ordered_layout((n * self.batches, weight_k, 1), order=(1, 0, 2)),
        )
        activation = cute.make_tensor(
            activation_ptr,
            cute.make_ordered_layout((m, activation_k, 1), order=(1, 0, 2)),
        )
        output = cute.make_tensor(
            output_ptr,
            cute.make_ordered_layout((n, m * self.splits, 1), order=(0, 1, 2)),
        )
        scale = cute.make_tensor(scale_ptr, cute.make_layout((n * self.batches,)))
        return self(
            weight, activation, scale, scale, output, max_active_clusters, stream
        )

    def _kernel_context(self, a):
        return a

    @cute.jit
    def _kernel_prologue(
        self,
        context: cute.Tensor,
        tensor_c: cute.Tensor,
        cta_m_in_cluster: cutlass.Int32,
        act_in_cluster: cutlass.Int32,
        fd_total: cutlass.Int64,
        fd_major: cutlass.Int64,
        tidx: cutlass.Int32,
        warp_idx: cutlass.Int32,
    ):
        values = self._first_work_tile_values(
            tensor_c, cta_m_in_cluster, act_in_cluster, fd_total, fd_major
        )
        if cutlass.const_expr(self.a_major_mode == cute.nvgpu.OperandMajorMode.K):
            if warp_idx >= self.transform_warp_id[0]:
                work_tile = mixed_input_utils.ContiguousGroupWorkTileInfo(
                    1, values[0], values[1], values[2], values[3]
                )
                self._prefetch_first_weight_tile(
                    context,
                    tensor_c,
                    work_tile,
                    values[4],
                    tidx - 32 * self.transform_warp_id[0],
                )
        return values

    @cute.jit
    def _k_tile_count(self, gA_mkl: cute.Tensor):
        return cutlass.Int32(cute.ceil_div(self.logical_k, self.mma_tiler[2]))

    @cute.jit
    def _weight_tma_warp(
        self,
        a_full_mcast_mask: Optional[cutlass.Int16],
        a_load2trans_pipeline: pipeline.PipelineTmaAsync,
        act_in_cluster: cutlass.Int32,
        cta_m_in_cluster: cutlass.Int32,
        fd_major: cutlass.Int64,
        fd_total: cutlass.Int64,
        k_tile_cnt: cutlass.Int32,
        sTile_info: cute.Tensor,
        tAgA: cute.Tensor,
        tAsA: cute.Tensor,
        tensor_c: cute.Tensor,
        tile_info_pipeline: pipeline.PipelineAsync,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
    ):
        """Weight TMA warp."""
        cute.arch.setmaxregister_decrease(self.num_regs_generic_warps)
        tile_info_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_tile_info_stage
        )
        work_tile, tile_l = self._first_work_tile(
            tensor_c, cta_m_in_cluster, act_in_cluster, fd_total, fd_major
        )
        a_load2trans_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_load2trans_stage
        )
        while work_tile.is_valid_tile:
            tAgA_slice = tAgA[
                (
                    None,
                    work_tile.cta_coord_m // cute.size(tiled_mma.thr_id.shape),
                    None,
                    0,
                )
            ]
            row_offset = (tile_l // self.weight_k_splits) * cutlass.Int32(
                cute.size(tensor_c.shape[0])
            )
            tAgA_slice = cute.make_tensor(
                (tAgA_slice.iterator[0], tAgA_slice.iterator[1] + row_offset),
                tAgA_slice.layout,
            )
            k_tile_base = (tile_l % self.weight_k_splits) * k_tile_cnt
            a_load2trans_producer_state.reset_count()
            peek_load2trans_empty_status = cutlass.Boolean(1)
            if a_load2trans_producer_state.count < k_tile_cnt:
                peek_load2trans_empty_status = (
                    a_load2trans_pipeline.producer_try_acquire(
                        a_load2trans_producer_state
                    )
                )
            for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                while not peek_load2trans_empty_status:
                    peek_load2trans_empty_status = (
                        a_load2trans_pipeline.producer_try_acquire(
                            a_load2trans_producer_state
                        )
                    )
                a_load2trans_pipeline.producer_acquire(
                    a_load2trans_producer_state, peek_load2trans_empty_status
                )
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k_tile_base + a_load2trans_producer_state.count)],
                    tAsA[(None, a_load2trans_producer_state.index)],
                    tma_bar_ptr=a_load2trans_pipeline.producer_get_barrier(
                        a_load2trans_producer_state
                    ),
                    mcast_mask=a_full_mcast_mask,
                )
                a_load2trans_pipeline.producer_commit(a_load2trans_producer_state)
                a_load2trans_producer_state.advance()
                if a_load2trans_producer_state.count < k_tile_cnt:
                    peek_load2trans_empty_status = (
                        a_load2trans_pipeline.producer_try_acquire(
                            a_load2trans_producer_state
                        )
                    )
            work_tile, tile_info_consumer_state, tile_l = self._next_work_tile(
                tile_info_pipeline, tile_info_consumer_state, sTile_info
            )
        a_load2trans_pipeline.producer_tail(a_load2trans_producer_state)

    @cute.jit
    def _prefetch_first_weight_tile(
        self,
        mA_raw: cute.Tensor,
        tensor_c: cute.Tensor,
        work_tile: mixed_input_utils.ContiguousGroupWorkTileInfo,
        tile_l: cutlass.Int32,
        thread: cutlass.Int32,
    ):
        """Warm the first weight TMA stages while the CTA builds its pipelines."""
        threads = 32 * self.num_transform_warps
        tile_k = self.mma_tiler[2]
        elem_bytes = self.a_dtype.width // 8
        weight_k = cutlass.Int64(cute.size(mA_raw.shape[1]))
        row_bytes = weight_k * elem_bytes
        k_tile_cnt = cutlass.Int32(cute.ceil_div(self.logical_k, tile_k))
        n_rows = cutlass.Int32(cute.size(tensor_c.shape[0]))
        row_offset = (tile_l // self.weight_k_splits) * n_rows
        k_tile_base = (tile_l % self.weight_k_splits) * k_tile_cnt
        k_tiles = k_tile_cnt
        if k_tiles > self.num_load2trans_stage:
            k_tiles = cutlass.Int32(self.num_load2trans_stage)
        k_start = cutlass.Int64(k_tile_base) * tile_k
        k_len = cutlass.Int64(k_tiles) * tile_k
        if k_start + k_len > weight_k:
            k_len = weight_k - k_start
        seg_bytes = k_len * elem_bytes
        row0 = work_tile.cta_coord_m * self.cta_tile_shape_mnk[0]
        rows = cutlass.Int64(n_rows - row0)
        if rows > self.cta_tile_shape_mnk[0]:
            rows = cutlass.Int64(self.cta_tile_shape_mnk[0])
        if work_tile.is_valid_tile and rows > 0 and seg_bytes > 0:
            start = (
                cutlass.Int64(mA_raw.iterator.toint())
                + cutlass.Int64(row_offset + row0) * row_bytes
                + k_start * elem_bytes
            )
            # A line every 128 B plus one at the last byte cover every line of a
            # run whatever its alignment.
            if seg_bytes == row_bytes:
                # Whole rows: the tile is one contiguous run.
                run_bytes = rows * row_bytes
                lines = cutlass.Int32((run_bytes + 127) // 128 + 1)
                for u in cutlass.range(thread, lines, threads, unroll=1):
                    off = cutlass.Int64(u) * 128
                    if off >= run_bytes:
                        off = run_bytes - 1
                    _prefetch_l2(start + off)
            else:
                lines = cutlass.Int32((seg_bytes + 127) // 128 + 1)
                for r in cutlass.range(thread, cutlass.Int32(rows), threads, unroll=1):
                    row_start = start + cutlass.Int64(r) * row_bytes
                    for u in cutlass.range(0, lines, 1, unroll=1):
                        off = cutlass.Int64(u) * 128
                        if off >= seg_bytes:
                            off = seg_bytes - 1
                        _prefetch_l2(row_start + off)

    @cute.jit
    def _first_work_tile_values(
        self,
        tensor_c: cute.Tensor,
        cta_m_in_cluster: cutlass.Int32,
        act_in_cluster: cutlass.Int32,
        fd_total: cutlass.Int64,
        fd_major: cutlass.Int64,
    ):
        """(cta_coord_m, activation offset, group, rows to the activation end, K-slice)
        of the CTA's first work item, from its cluster index."""
        _, _, bidz = cute.arch.block_idx()
        lin = cutlass.Int32(bidz)
        (
            act_rows,
            _,
            major_clusters,
            minor_clusters,
            total_clusters,
            total_work,
        ) = self._grid_dims(tensor_c)
        cta_coord_m, act_start, distance_to_boundary, tile_l = self._tile_at(
            lin,
            act_rows,
            major_clusters,
            minor_clusters,
            total_clusters,
            cta_m_in_cluster,
            act_in_cluster,
            fd_total,
            fd_major,
        )
        group_idx = cutlass.Int32(1)  # 1 = no work (group_count is 1)
        if lin < total_work:
            group_idx = cutlass.Int32(0)
        return cta_coord_m, act_start, group_idx, distance_to_boundary, tile_l

    @cute.jit
    def _first_work_tile(
        self,
        tensor_c: cute.Tensor,
        cta_m_in_cluster: cutlass.Int32,
        act_in_cluster: cutlass.Int32,
        fd_total: cutlass.Int64,
        fd_major: cutlass.Int64,
    ):
        values = self._kernel_state
        work_tile = mixed_input_utils.ContiguousGroupWorkTileInfo(
            1, values[0], values[1], values[2], values[3]
        )
        return work_tile, values[4]

    @cute.jit
    def _epilogue_tile(
        self,
        work_tile: mixed_input_utils.ContiguousGroupWorkTileInfo,
        tile_l: cutlass.Int32,
        epi_tile_count: cutlass.Int32,
        num_prev_subtiles: cutlass.Int32,
        epi_tidx: cutlass.Int32,
        warp_idx: cutlass.Int32,
        weight_rows: cutlass.Int32,
        act_rows: cutlass.Int32,
        acc_pipeline: pipeline.PipelineUmmaAsync,
        acc_consumer_state: pipeline.PipelineState,
        c_pipeline: pipeline.PipelineTmaStore,
        tiled_mma: cute.TiledMma,
        tiled_copy_t2r: cute.TiledCopy,
        tiled_copy_r2s: cute.TiledCopy,
        tma_atom_c: cute.CopyAtom,
        simt_atom: cute.CopyAtom,
        tensor_c: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        sBias: cute.Tensor,
        bSG_sC: cute.Tensor,
        bSG_gC_partitioned: cute.Tensor,
        tTR_gC_partitioned: cute.Tensor,
        tTR_tAcc_base: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        tTR_rC: cute.Tensor,
        tRS_rC: cute.Tensor,
        tRS_sC: cute.Tensor,
        m_thr_offset: cute.Tensor,
    ):
        """Stage per-output scales before the wait, then scale and store one tile."""
        m_base = work_tile.cta_coord_m * self.cta_tile_shape_mnk[0]
        # The tile's activation offset within C: its K-slice's rows follow
        # the previous slices' (split-K partials).
        coord_n = work_tile.coord_n + tile_l * act_rows
        bSG_gC = bSG_gC_partitioned[
            (
                None,
                None,
                None,
                work_tile.cta_coord_m // cute.size(tiled_mma.thr_id.shape),
                0,
                0,
            )
        ]
        tma_store_offset_coord = (
            (coord_n, 0)
            if cutlass.const_expr(self.c_layout.is_n_major_c())
            else (0, coord_n)
        )
        bSG_gC = cute.make_tensor(
            (
                tma_store_offset_coord[0] + bSG_gC.iterator[0],
                tma_store_offset_coord[1] + bSG_gC.iterator[1],
            ),
            bSG_gC.layout,
        )
        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
        tTR_gC = tTR_gC_partitioned[
            (
                None,
                None,
                None,
                None,
                None,
                work_tile.cta_coord_m // cute.size(tiled_mma.thr_id.shape),
                0,
                0,
            )
        ]
        tTR_gC = cute.make_tensor(
            tTR_gC.iterator + (coord_n * tensor_c.layout.stride[1]),
            tTR_gC.layout,
        )
        tTR_gC = cute.group_modes(tTR_gC, 3, cute.rank(tTR_gC))
        tTR_tAcc = tTR_tAcc_base[
            (None, None, None, None, None, acc_consumer_state.index)
        ]
        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

        # Scales are immutable prepared weights, so load them before waiting
        # for the accumulator to overlap their latency with the mainloop.
        scale_buf = epi_tile_count % 2
        scale_row = m_base + epi_tidx
        scale_val = cutlass.Float32(0.0)
        if scale_row < weight_rows:
            scale_val = cutlass.Float32(
                scale[(tile_l // self.weight_k_splits) * weight_rows + scale_row]
            )
        sBias[(epi_tidx, scale_buf)] = scale_val
        self.epilog_sync_barrier.arrive_and_wait()
        acc_pipeline.consumer_wait(acc_consumer_state)
        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
        # Unrolled (the count is static); the accumulator load is not pipelined
        # across subtiles: a subtile's cost is the smem write, the two named
        # barriers and the TMA store issue, not the TMEM load.
        for subtile_idx in cutlass.range_constexpr(subtile_cnt):
            cute.copy(
                tiled_copy_t2r,
                tTR_tAcc[(None, None, None, subtile_idx)],
                tTR_rAcc,
            )
            if cutlass.const_expr(subtile_idx == subtile_cnt - 1):
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()
            m_thr_slice = m_thr_offset[(None, None, None, subtile_idx)]
            for i in cutlass.range(cute.size(tTR_rAcc), unroll_full=True):
                tTR_rAcc[i] = tTR_rAcc[i] * sBias[(m_thr_slice[(i)][0], scale_buf)]
            # A partial last activation tile goes through the TMA store as well
            # when the output is the final one: the TMA clips the rows past the
            # tensor's extent.  Only split-K partials, whose slices abut in
            # memory, need the predicated SIMT store (a clipped TMA store would
            # run into the next slice).  The SIMT path is much slower per tile, so
            # it is kept to that case.
            tma_store_ok = work_tile.distance_to_boundary >= self.cta_tile_shape_mnk[1]
            if cutlass.const_expr(self.splits == 1):
                tma_store_ok = cutlass.Boolean(True)
            if tma_store_ok:
                acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                tRS_rC.store(acc_vec.to(self.c_dtype))
                num_prev_subtiles += 1
                c_buffer = num_prev_subtiles % self.num_c_stage
                cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                cute.arch.fence_proxy("async.shared", space="cta")
                # One CTA barrier per subtile: the storing warp first waits for
                # the previous TMA store to finish reading its buffer (the one
                # the next subtile writes); after the barrier everyone may write
                # it and this subtile's store is issued.
                if warp_idx == self.epilog_warp_id[0]:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                self.epilog_sync_barrier.arrive_and_wait()
                if warp_idx == self.epilog_warp_id[0]:
                    cute.copy(
                        tma_atom_c,
                        bSG_sC[(None, c_buffer)],
                        bSG_gC[(None, subtile_idx)],
                    )
                    c_pipeline.producer_commit()
            else:
                # Partial last activation tile: predicated SIMT store.
                tTR_rC.store(tTR_rAcc.load().to(self.c_dtype))
                tCpC = cute.make_rmem_tensor(
                    cute.make_layout(tTR_rC.shape), cutlass.Boolean
                )
                for i in cutlass.range(cute.size(tCpC), unroll_full=True):
                    tCpC[i] = (m_thr_slice[(i)][0] + m_base < weight_rows) and (
                        m_thr_slice[(i)][1] < work_tile.distance_to_boundary
                    )
                cute.copy(
                    simt_atom,
                    cute.flatten(tTR_rC),
                    cute.flatten(tTR_gC[(None, None, None, subtile_idx)]),
                    pred=cute.flatten(tCpC),
                )
        return num_prev_subtiles, acc_consumer_state


_KERNELS: dict[tuple, Any] = {}


def _source_files():
    return (
        __file__,
        w8a16_fp8_gemm_sm100.__file__,
        w8a16_fp8_gemm_sm100_utils.__file__,
    )


@functools.cache
def _module_name():
    digest = hashlib.sha256()
    for name in _source_files():
        digest.update(Path(name).read_bytes())
    # Keep each source revision's exported artifacts available for comparison.
    return "hc_sum_fp8_premma_" + digest.hexdigest()[:16]


def launch_gemm(
    activation, weight, scale, output, *, batches, logical_k, tile, k_splits=1
):
    """Launch one branch-batched or ordinary GEMM on the current stream."""
    if (
        type(batches) is not int
        or batches < 1
        or type(logical_k) is not int
        or logical_k < 1
        or type(k_splits) is not int
        or k_splits < 1
    ):
        raise ValueError(
            "HC pre-MMA requires positive batch count, logical K and partitions"
        )
    if logical_k % k_splits or (
        batches * k_splits > 1 and (logical_k // k_splits) % tile[2]
    ):
        raise ValueError("HC pre-MMA partitions must end at a K tile boundary")
    if activation.ndim != 2 or weight.ndim < 2 or scale.numel() % batches:
        raise ValueError("invalid HC pre-MMA tensor dimensions")
    device = activation.device
    rows = activation.shape[0]
    if (
        device.type != "cuda"
        or activation.dtype != torch.bfloat16
        or weight.dtype != torch.uint8
        or scale.dtype != torch.float32
        or output.dtype not in (torch.float32, torch.bfloat16)
        or any(
            t.device != device or not t.is_contiguous()
            for t in (activation, weight, scale, output)
        )
    ):
        raise ValueError("HC pre-MMA requires contiguous same-device CUDA operands")
    if (
        any(t.data_ptr() % 16 for t in (activation, weight, output))
        or scale.data_ptr() % 4
    ):
        raise ValueError("misaligned HC pre-MMA operand")
    if rows == 0:
        return
    n = scale.numel() // batches
    weight_k = weight.shape[-1]
    activation_k = batches * logical_k if batches > 1 else weight_k
    if (
        n < 1
        or weight_k < logical_k
        or weight_k % 16
        or activation.shape[1] != activation_k
        or weight.numel() != batches * n * weight_k
        or output.numel() != batches * k_splits * rows * n
        or n % (16 // output.element_size())
    ):
        raise ValueError("inconsistent HC pre-MMA logical/physical shape")
    target = get_compute_capability(device)
    if target not in ((10, 0), (10, 3)):
        raise ValueError("HC pre-MMA GEMM requires SM100/SM103")
    two_sm = tile[0] == 256
    if rows * batches * k_splits >= 2**31 - tile[1] or n * batches >= 2**31 - tile[0]:
        raise ValueError("HC pre-MMA coordinates exceed int32 bounds")
    work_tiles = (
        batches
        * k_splits
        * ((rows + tile[1] - 1) // tile[1])
        * ((n + tile[0] - 1) // tile[0])
    )
    if work_tiles >= 2**31:
        raise ValueError("HC pre-MMA tile grid exceeds int32 bounds")
    cluster_size = 2 if two_sm else 1
    max_clusters = _max_active_clusters(device.index, cluster_size)
    output_type = cutlass.Float32 if output.dtype == torch.float32 else cutlass.BFloat16
    pointer_specs = (
        (cutlass.Uint8, weight.data_ptr(), 16),
        (cutlass.BFloat16, activation.data_ptr(), 16),
        (cutlass.Float32, scale.data_ptr(), 4),
        (output_type, output.data_ptr(), 16),
    )
    stream = _raw_stream(device)
    key = (target, tile, batches, logical_k, k_splits, output.dtype, max_clusters)
    compiled = _KERNELS.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm HC pre-MMA GEMMs before CUDA Graph capture")
        kernel = HCFp8Gemm(
            tile, batches=batches, logical_k=logical_k, two_sm=two_sm, k_splits=k_splits
        )
        suffix = "f32" if output.dtype == torch.float32 else "bf16"
        name = (
            f"sm{target[0]}{target[1]}_b{batches}_k{logical_k}_s{k_splits}"
            f"_m{tile[0]}n{tile[1]}k{tile[2]}_{suffix}_c{max_clusters}"
        )
        compiled = build_and_load_cute_dsl_kernel(
            _module_name(),
            name,
            lambda: cute.compile(
                kernel.wrapper,
                *_compile_pointers(pointer_specs),
                n,
                rows,
                weight_k,
                max_active_clusters=max_clusters,
                stream=stream,
                options="--opt-level 2 --enable-tvm-ffi",
            ),
            extra_key_files=_source_files(),
        )
        _KERNELS[key] = compiled
    compiled(*_addresses(pointer_specs), n, rows, weight_k, stream)
