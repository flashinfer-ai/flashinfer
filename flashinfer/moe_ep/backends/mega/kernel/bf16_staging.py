# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""FlashInfer-owned BF16 quantization and routing launcher.

The load schedules are adapted from MegaMoE ``comm/inputs_process.py``.
Quantization arithmetic is shared through ``flashinfer.quantization``; routing,
checks and capacity masking are FlashInfer policies. Only offline NVFP4
normalization is exposed by this launcher.
"""

from functools import cache
from typing import Optional, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import cf
from cutlass.cutlass_dsl import dsl_user_op

from flashinfer.quantization._block_scaled import (
    block_absmax,
    mxfp_scale,
    nvfp4_scale,
    scale_values,
)
from flashinfer.moe_ep.batch_invariant.nvfp4_device import ScalarF32 as BiScalarF32
from flashinfer.moe_ep.batch_invariant.nvfp4_spec import input_quantize_block_precast
from flashinfer.moe_ep.batch_invariant.mxfp4_device import ScalarF32 as BiMxScalar
from flashinfer.moe_ep.batch_invariant.mxfp4_spec import (
    combine_half_amax,
    input_half_amax,
    quantize_amax_precast,
)
from flashinfer.moe_ep.batch_invariant.mxfp8_device import ScalarF32 as BiMx8Scalar
from flashinfer.moe_ep.batch_invariant.mxfp8_spec import (
    input_quantize_amax_precast as mxfp8_input_quantize_amax_precast,
)
from flashinfer.moe_ep.backends.mega.kernel.eplb_routing import _eplb_mapper

_MAX_FUSED_TAIL_ELEMENTS_PER_THREAD = 16


class Bf16Stager:
    """Quantize one BF16 row per CTA and stage its routes in the same launch."""

    _threads_per_cta = 128

    def __init__(
        self,
        topk: int,
        hidden: int,
        quant_type: str,
    ) -> None:
        self.topk = int(topk)
        # The routing repack assigns one lane per topk slot, so topk cannot
        # exceed the CTA width.
        if self.topk > self._threads_per_cta:
            raise ValueError(
                f"topk ({self.topk}) must be <= threads_per_cta "
                f"({self._threads_per_cta}); the routing repack uses one lane "
                "per topk slot."
            )
        # Compile-time: the quant kernel stages the whole row into (static) smem.
        self.hidden = int(hidden)
        self.quant_type = quant_type
        self.is_nvfp4 = quant_type == "nvfp4"
        if quant_type == "nvfp4":
            self.sf_vec = 16
            self.quant_dtype = cutlass.Float4E2M1FN
            self.sf_dtype = cutlass.Float8E4M3FN
        elif quant_type == "mxfp8_e4m3":
            self.sf_vec = 32
            self.quant_dtype = cutlass.Float8E4M3FN
            self.sf_dtype = cutlass.Float8E8M0FNU
            self._mxfp8_data_rcp_limit = 1.0 / 448.0  # 1 / 448
        elif quant_type == "mxfp8_e5m2":
            self.sf_vec = 32
            self.quant_dtype = cutlass.Float8E5M2
            self.sf_dtype = cutlass.Float8E8M0FNU
            self._mxfp8_data_rcp_limit = 1.0 / 57344.0  # 1 / 57344
        else:
            raise ValueError(f"Unsupported quant_type: {quant_type!r}")

        output_alignment_elements = 32 if self.is_nvfp4 else 16
        if self.hidden % output_alignment_elements != 0:
            raise ValueError(
                f"hidden ({self.hidden}) must make each quantized row 16-byte aligned; "
                f"{quant_type} requires a multiple of {output_alignment_elements} elements."
            )

    @cute.jit
    def __call__(
        self,
        activation_bf16: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        token_padding_info: Optional[Union[cute.Tensor, tuple]],
        activation_quant: cute.Tensor,
        activation_sf: cute.Tensor,
        topk_idx_output: cute.Tensor,
        topk_weights_output: cute.Tensor,
        cuda_stream: cuda.CUstream,
        offline_norm_const: Optional[Float32] = None,
        offline_scale_multiplier: Optional[Float32] = None,
    ) -> None:
        grid = [activation_bf16.shape[0], 1, 1]
        block = [self._threads_per_cta, 1, 1]
        activation_sf = cute.make_tensor(
            activation_sf.iterator,
            cute.make_layout(
                (activation_sf.shape[0], (self.sf_vec, activation_sf.shape[1])),
                stride=(activation_sf.stride[0], (0, activation_sf.stride[1])),
            ),
        )
        if cutlass.const_expr(self.is_nvfp4):
            self.nvfp4_quant_and_process_impl(
                activation_bf16,
                topk_idx,
                topk_weights,
                token_padding_info,
                activation_quant,
                activation_sf,
                topk_idx_output,
                topk_weights_output,
                offline_norm_const,
                offline_scale_multiplier,
            ).launch(grid=grid, block=block, stream=cuda_stream, min_blocks_per_mp=1)
        else:
            self.mxfp8_quant_and_process_impl(
                activation_bf16,
                topk_idx,
                topk_weights,
                token_padding_info,
                activation_quant,
                activation_sf,
                topk_idx_output,
                topk_weights_output,
            ).launch(grid=grid, block=block, stream=cuda_stream, min_blocks_per_mp=1)

    @cute.jit
    def _mark_alignment(self, tensor: cute.Tensor, align_bytes: int) -> cute.Tensor:
        # Re-tag a tensor's pointer with a stronger alignment so vectorized
        # copies are legal (mirrors topk_reduce._mark_alignment).
        p = tensor.iterator
        return cute.make_tensor(
            cute.make_ptr(p.dtype, p.toint(), p.memspace, assumed_align=align_bytes),
            tensor.layout,
        )

    @cute.jit
    def _repack_routing(
        self,
        token_idx,
        tid,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        token_padding_info: Optional[cute.Tensor],
        topk_idx_output: cute.Tensor,
        topk_weights_output: cute.Tensor,
    ) -> None:
        # Preserve the destination's integer route type; padding tokens are
        # masked to (-1, 0).
        topk: cutlass.Constexpr[int] = self.topk
        if tid < Int32(topk):
            is_padding = False
            if cutlass.const_expr(token_padding_info is not None):
                is_padding = token_padding_info[token_idx] != Int32(0)
            idx = Int64(-1) if is_padding else Int64(topk_idx[token_idx, tid])
            weight = (
                Float32(0.0) if is_padding else Float32(topk_weights[token_idx, tid])
            )
            topk_idx_output[token_idx, tid] = idx.to(topk_idx_output.element_type)
            topk_weights_output[token_idx, tid] = weight

    @cute.kernel
    def nvfp4_quant_and_process_impl(
        self,
        activation_bf16: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        token_padding_info: Optional[Union[cute.Tensor, tuple]],
        activation_quant: cute.Tensor,
        activation_sf: cute.Tensor,
        topk_idx_output: cute.Tensor,
        topk_weights_output: cute.Tensor,
        norm_const: Float32,
        scale_multiplier: Optional[cutlass.Float32] = None,
    ) -> None:
        threads: cutlass.Constexpr[int] = self._threads_per_cta
        sf_vec: cutlass.Constexpr[int] = self.sf_vec
        hidden: cutlass.Constexpr[int] = self.hidden
        load_vec: cutlass.Constexpr[int] = 8  # 8 bf16 = 16 B per cp.async
        num_blocks: cutlass.Constexpr[int] = hidden // sf_vec
        num_chunks: cutlass.Constexpr[int] = hidden // load_vec
        chunks_per_thread: cutlass.Constexpr[int] = (
            num_chunks + threads - 1
        ) // threads
        blocks_per_thread: cutlass.Constexpr[int] = (
            num_blocks + threads - 1
        ) // threads
        token_idx = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]

        nc = norm_const

        # Stage the whole bf16 row into swizzled smem via cp.async (LDGSTS):
        # coalesced 16 B loads (8 bf16/lane), all issued up front, no mbarrier.
        # The swizzle makes the later per-block LDS.128 bank-conflict free.
        smem = cutlass.utils.SmemAllocator()
        smem_row = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout(hidden),
            1024,
            swizzle=cute.make_swizzle(1, 4, 3),
        )
        g_chunks = cute.zipped_divide(activation_bf16[token_idx, None], (load_vec,))
        s_chunks = cute.zipped_divide(smem_row, (load_vec,))
        g2s_atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(),
            cutlass.BFloat16,
            num_bits_per_copy=load_vec * 16,
        )
        # Issue every cp.async up front, committing a group every 2 load rounds
        # (= one quant round's worth of blocks). num_groups == blocks_per_thread
        # (nested ceil-div identity), so group j feeds quant round j 1:1.
        num_groups: cutlass.Constexpr[int] = (chunks_per_thread + 1) // 2
        for i in cutlass.range_constexpr(chunks_per_thread):
            c = tid + Int32(i * threads)
            if c < Int32(num_chunks):
                cute.copy(
                    g2s_atom,
                    self._mark_alignment(g_chunks[(None,), (c,)], 16),
                    s_chunks[(None,), (c,)],
                )
            if cutlass.const_expr(i % 2 == 1 or i == chunks_per_thread - 1):
                cute.arch.cp_async_commit_group()

        # Quantize each 16-block from smem; block amax is register-local, so no
        # cross-thread reduce. Read via LDS.128 to benefit from the swizzle.
        s_blk = cute.zipped_divide(smem_row, (sf_vec,))
        q_blk = cute.zipped_divide(activation_quant[token_idx, None], (sf_vec,))
        lds_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        store_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float4E2M1FN,
            num_bits_per_copy=sf_vec * 4,
        )
        for j in cutlass.range_constexpr(blocks_per_thread):
            # A dummy commit each round keeps the target group a fixed depth from
            # the tail, so the wait arg stays the constant `num_groups` (waits for
            # exactly group j; later groups keep loading underneath). Barrier
            # makes the cooperatively loaded smem region visible to all threads.
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(num_groups)
            cute.arch.sync_threads()
            b = tid + Int32(j * threads)
            if b < Int32(num_blocks):
                block_bf16 = cute.make_rmem_tensor((sf_vec,), cutlass.BFloat16)
                cute.copy(lds_atom, s_blk[(None,), (b,)], block_bf16)
                vals = cute.make_rmem_tensor((sf_vec,), Float32)
                vals.store(block_bf16.load().to(Float32))

                if cutlass.const_expr(getattr(self, "batch_invariant", False)):
                    scaled_values, sfc_e4m3 = input_quantize_block_precast(
                        BiScalarF32, tuple(vals[i] for i in range(16)), norm=nc
                    )
                    scaled = cute.make_rmem_tensor((sf_vec,), Float32)
                    for i in cutlass.range_constexpr(sf_vec):
                        scaled[i] = scaled_values[i]
                    fp4 = cute.make_rmem_tensor((sf_vec,), cutlass.Float4E2M1FN)
                    fp4.store(scaled.load().to(cutlass.Float4E2M1FN))
                    cute.copy(
                        store_atom, fp4, self._mark_alignment(q_blk[(None,), (b,)], 8)
                    )
                    activation_sf[token_idx, (0, b)] = sfc_e4m3

                else:
                    sfc_e4m3, acc_scale = nvfp4_scale(
                        block_absmax(vals), nc, scale_multiplier
                    )
                    scaled = scale_values(vals, acc_scale)
                    fp4 = cute.make_rmem_tensor((sf_vec,), cutlass.Float4E2M1FN)
                    fp4.store(scaled.load().to(cutlass.Float4E2M1FN))

                    cute.copy(
                        store_atom,
                        fp4,
                        self._mark_alignment(q_blk[(None,), (b,)], sf_vec // 2),
                    )
                    activation_sf[token_idx, (0, b)] = sfc_e4m3

        self._repack_routing(
            token_idx,
            tid,
            topk_idx,
            topk_weights,
            token_padding_info,
            topk_idx_output,
            topk_weights_output,
        )

    @cute.kernel
    def mxfp8_quant_and_process_impl(
        self,
        activation_bf16: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        token_padding_info: Optional[Union[cute.Tensor, tuple]],
        activation_quant: cute.Tensor,
        activation_sf: cute.Tensor,
        topk_idx_output: cute.Tensor,
        topk_weights_output: cute.Tensor,
    ) -> None:
        # Adjacent lanes jointly quantize one 32-element scale block. Each lane
        # owns one contiguous 16-byte output vector, so every STG.128 is
        # coalesced across the warp. The final scale block may contain only the
        # even lane's 16 elements.
        threads: cutlass.Constexpr[int] = self._threads_per_cta
        hidden: cutlass.Constexpr[int] = self.hidden
        load_vec: cutlass.Constexpr[int] = 8  # 8 bf16 = 16 B per cp.async
        quant_vec: cutlass.Constexpr[int] = 16  # one coalesced 16 B fp8 store per lane
        quant_subrounds_per_stage: cutlass.Constexpr[int] = 2
        load_rounds_per_stage: cutlass.Constexpr[int] = (
            quant_subrounds_per_stage * quant_vec // load_vec
        )
        num_chunks: cutlass.Constexpr[int] = hidden // load_vec
        num_quant_chunks: cutlass.Constexpr[int] = hidden // quant_vec
        chunks_per_thread: cutlass.Constexpr[int] = (
            num_chunks + threads - 1
        ) // threads
        full_quant_rounds: cutlass.Constexpr[int] = num_quant_chunks // threads
        tail_quant_chunks: cutlass.Constexpr[int] = num_quant_chunks % threads
        num_stages: cutlass.Constexpr[int] = (
            num_quant_chunks + quant_subrounds_per_stage * threads - 1
        ) // (quant_subrounds_per_stage * threads)
        num_groups: cutlass.Constexpr[int] = (
            chunks_per_thread + load_rounds_per_stage - 1
        ) // load_rounds_per_stage
        token_idx = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]

        data_rcp_limit = Float32(self._mxfp8_data_rcp_limit)

        smem = cutlass.utils.SmemAllocator()
        smem_row = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout(hidden),
            1024,
            swizzle=cute.make_swizzle(1, 4, 3),
        )
        g_chunks = cute.zipped_divide(activation_bf16[token_idx, None], (load_vec,))
        s_chunks = cute.zipped_divide(smem_row, (load_vec,))
        g2s_atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(),
            cutlass.BFloat16,
            num_bits_per_copy=load_vec * 16,
        )
        # Preserve the original 32-element-per-thread batch: each group feeds
        # two 16-element quant subrounds.
        for i in cutlass.range_constexpr(chunks_per_thread):
            c = tid + Int32(i * threads)
            if c < Int32(num_chunks):
                cute.copy(
                    g2s_atom,
                    self._mark_alignment(g_chunks[(None,), (c,)], 16),
                    s_chunks[(None,), (c,)],
                )
            if cutlass.const_expr(
                (i + 1) % load_rounds_per_stage == 0 or i == chunks_per_thread - 1
            ):
                cute.arch.cp_async_commit_group()

        s_quant_chunk = cute.zipped_divide(smem_row, (quant_vec,))
        q_quant_chunk = cute.zipped_divide(
            activation_quant[token_idx, None], (quant_vec,)
        )
        lds_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        store_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.quant_dtype, num_bits_per_copy=128
        )
        # A stage waits once, then consumes two adjacent 16-element subrounds.
        # Compile-time subround selection keeps every complete subround
        # straight-line; only the final partial subround is predicated.
        for stage in cutlass.range_constexpr(num_stages):
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(num_groups)
            cute.arch.sync_threads()

            for subround in cutlass.range_constexpr(quant_subrounds_per_stage):
                quant_round = stage * quant_subrounds_per_stage + subround
                quant_chunk_idx = tid + Int32(quant_round * threads)

                if cutlass.const_expr(quant_round < full_quant_rounds):
                    quant_chunk_bf16 = cute.make_rmem_tensor(
                        (quant_vec,), cutlass.BFloat16
                    )
                    cute.copy(
                        lds_atom,
                        s_quant_chunk[(None,), (quant_chunk_idx,)],
                        quant_chunk_bf16,
                    )
                    values = cute.make_rmem_tensor((quant_vec,), Float32)
                    values.store(quant_chunk_bf16.load().to(Float32))

                    local_absmax = block_absmax(values)
                    paired_absmax = Float32(
                        cute.arch.shuffle_sync_bfly(local_absmax, offset=1)
                    )
                    amax = cute.arch.fmax(local_absmax, paired_absmax)

                    sf_e8m0, acc_scale = mxfp_scale(amax, data_rcp_limit)
                    scaled = scale_values(values, acc_scale)
                    data = cute.make_rmem_tensor((quant_vec,), self.quant_dtype)
                    data.store(scaled.load().to(self.quant_dtype))

                    cute.copy(
                        store_atom,
                        data,
                        self._mark_alignment(
                            q_quant_chunk[(None,), (quant_chunk_idx,)], quant_vec
                        ),
                    )
                    activation_sf[token_idx, (0, quant_chunk_idx // Int32(2))] = sf_e8m0

                elif cutlass.const_expr(
                    quant_round == full_quant_rounds and tail_quant_chunks != 0
                ):
                    # Separate locals avoid type joins with the full subround in CuTe DSL 4.6.
                    tail_values = cute.make_rmem_tensor((quant_vec,), Float32)
                    tail_local_absmax = Float32(0.0)
                    if tid < Int32(tail_quant_chunks):
                        tail_quant_chunk_bf16 = cute.make_rmem_tensor(
                            (quant_vec,), cutlass.BFloat16
                        )
                        cute.copy(
                            lds_atom,
                            s_quant_chunk[(None,), (quant_chunk_idx,)],
                            tail_quant_chunk_bf16,
                        )
                        tail_values.store(tail_quant_chunk_bf16.load().to(Float32))
                        tail_local_absmax = block_absmax(tail_values)

                    tail_paired_absmax = Float32(
                        cute.arch.shuffle_sync_bfly(tail_local_absmax, offset=1)
                    )
                    tail_block_absmax = cute.arch.fmax(
                        tail_local_absmax, tail_paired_absmax
                    )
                    if tid < Int32(tail_quant_chunks):
                        tail_sf_e8m0, tail_acc_scale = mxfp_scale(
                            tail_block_absmax, data_rcp_limit
                        )
                        tail_scaled = scale_values(tail_values, tail_acc_scale)
                        tail_data = cute.make_rmem_tensor(
                            (quant_vec,), self.quant_dtype
                        )
                        tail_data.store(tail_scaled.load().to(self.quant_dtype))

                        cute.copy(
                            store_atom,
                            tail_data,
                            self._mark_alignment(
                                q_quant_chunk[(None,), (quant_chunk_idx,)], quant_vec
                            ),
                        )
                        activation_sf[token_idx, (0, quant_chunk_idx // Int32(2))] = (
                            tail_sf_e8m0
                        )

        self._repack_routing(
            token_idx,
            tid,
            topk_idx,
            topk_weights,
            token_padding_info,
            topk_idx_output,
            topk_weights_output,
        )


@cache
def _int32_routing_stager_class(
    mxfp8_normal_scales: bool = False,
    num_experts: Optional[int] = None,
    fuse_tail_mask: bool = False,
    zero_masked_scores: bool = True,
    fuse_eplb: bool = False,
):
    """Adapt routing and optionally apply the normal-FP32 MXFP8 scale floor."""
    map_and_record = _eplb_mapper() if fuse_eplb else None

    @dsl_user_op
    def assert_valid_route(valid, *, loc=None, ip=None):
        cf.assert_(
            valid.ir_value(),
            "MegaMoE routes require unique expert IDs in [0, E), or -1, "
            "and finite scores for valid routes",
            loc=loc,
            ip=ip,
        )

    class Int32RoutingBf16Stager(Bf16Stager):
        @cute.jit
        def _repack_routing(
            self,
            token_idx,
            tid,
            topk_idx,
            topk_weights,
            token_padding_info,
            topk_idx_output,
            topk_weights_output,
        ):
            """Store routes and scores under the selected masking policy.

            Optional checks reject invalid routes before narrowing IDs. When
            enabled, live CTAs also mask tails within the per-thread work limit.
            """
            if tid < cutlass.Int32(self.topk):
                is_padding = False
                if cutlass.const_expr(not fuse_eplb and token_padding_info is not None):
                    is_padding = token_padding_info[token_idx] != cutlass.Int32(0)
                if cutlass.const_expr(num_experts is not None):
                    if not is_padding:
                        # Check before narrowing: an invalid int64 ID must not
                        # wrap into an apparently valid int32 route.
                        expert = cutlass.Int64(topk_idx[token_idx, tid])
                        score = cutlass.Float32(topk_weights[token_idx, tid])
                        valid = (expert >= -1) & (expert < num_experts)
                        finite = (
                            (score == score)
                            & (score < float("inf"))
                            & (score > -float("inf"))
                        )
                        valid = valid & ((expert == -1) | finite)
                        for other in cutlass.range_constexpr(self.topk):
                            if other < tid:
                                valid = valid & ~(
                                    (expert >= 0)
                                    & (
                                        expert
                                        == cutlass.Int64(topk_idx[token_idx, other])
                                    )
                                )
                        assert_valid_route(valid)
                idx = (
                    cutlass.Int32(-1)
                    if is_padding
                    else cutlass.Int32(topk_idx[token_idx, tid])
                )
                if cutlass.const_expr(fuse_eplb):
                    table, counts, loads, record, live = token_padding_info
                    idx = map_and_record(
                        topk_idx[token_idx, tid],
                        token_idx,
                        table,
                        counts,
                        loads,
                        record,
                        live,
                    )
                weight = cutlass.Float32(topk_weights[token_idx, tid])
                if cutlass.const_expr(zero_masked_scores):
                    if idx == -1:
                        weight = cutlass.Float32(0.0)
                topk_idx_output[token_idx, tid] = idx
                topk_weights_output[token_idx, tid] = weight

            if cutlass.const_expr(fuse_tail_mask):
                # Share the tail among the live-row CTAs. No activation or
                # score is read for padding, and every captured call masks the
                # full tail even after a graph with a larger live batch.
                live = cutlass.Int64(topk_idx.shape[0])
                workers = live * self._threads_per_cta
                worker = cutlass.Int64(
                    token_idx
                ) * self._threads_per_cta + cutlass.Int64(tid)
                tail_elements = (
                    cutlass.Int64(topk_idx_output.shape[0]) - live
                ) * self.topk
                offset = worker
                # Tiny live batches in a large workspace use the parallel
                # standalone fill instead of serializing a long tail here.
                if tail_elements <= workers * _MAX_FUSED_TAIL_ELEMENTS_PER_THREAD:
                    while offset < tail_elements:
                        row = Int32(live + offset // self.topk)
                        col = Int32(offset % self.topk)
                        topk_idx_output[row, col] = Int32(-1)
                        offset += workers

    if not mxfp8_normal_scales:
        return Int32RoutingBf16Stager

    class NormalScaleMxBf16Stager(Int32RoutingBf16Stager):
        def __init__(self, topk, hidden, quant_type):
            # MXFP4 shares the per-32 E8M0 launch layout with MXFP8.
            super().__init__(
                topk, hidden, "mxfp8_e4m3" if quant_type == "mxfp4" else quant_type
            )
            self.quant_type = quant_type
            if quant_type == "mxfp4":
                self.quant_dtype = cutlass.Float4E2M1FN
                self._mxfp8_data_rcp_limit = 1.0 / 6.0

        @cute.kernel
        def mxfp8_quant_and_process_impl(
            self,
            activation_bf16,
            topk_idx,
            topk_weights,
            token_padding_info,
            activation_quant,
            activation_sf,
            topk_idx_output,
            topk_weights_output,
        ):
            # Each lane stores 16 bytes: a full MXFP4 scale block or half an
            # MXFP8 block. Only MXFP8 needs a reduction between adjacent lanes.
            threads: cutlass.Constexpr[int] = self._threads_per_cta
            hidden: cutlass.Constexpr[int] = self.hidden
            load_vec: cutlass.Constexpr[int] = 8  # 8 bf16 = 16 B per cp.async
            quant_vec: cutlass.Constexpr[int] = 128 // self.quant_dtype.width
            chunks_per_scale: cutlass.Constexpr[int] = 32 // quant_vec
            load_rounds_per_quant_round: cutlass.Constexpr[int] = quant_vec // load_vec
            num_chunks: cutlass.Constexpr[int] = hidden // load_vec
            num_quant_chunks: cutlass.Constexpr[int] = hidden // quant_vec
            chunks_per_thread: cutlass.Constexpr[int] = (
                num_chunks + threads - 1
            ) // threads
            quant_chunks_per_thread: cutlass.Constexpr[int] = (
                num_quant_chunks + threads - 1
            ) // threads
            num_groups: cutlass.Constexpr[int] = (
                chunks_per_thread + load_rounds_per_quant_round - 1
            ) // load_rounds_per_quant_round
            token_idx = cute.arch.block_idx()[0]
            tid = cute.arch.thread_idx()[0]

            data_rcp_limit = Float32(self._mxfp8_data_rcp_limit)

            smem = cutlass.utils.SmemAllocator()
            smem_row = smem.allocate_tensor(
                cutlass.BFloat16,
                cute.make_layout(hidden),
                1024,
                swizzle=cute.make_swizzle(1, 4, 3),
            )
            g_chunks = cute.zipped_divide(activation_bf16[token_idx, None], (load_vec,))
            s_chunks = cute.zipped_divide(smem_row, (load_vec,))
            g2s_atom = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                cutlass.BFloat16,
                num_bits_per_copy=load_vec * 16,
            )
            # Commit the loads for each output vector as one group.
            for i in cutlass.range_constexpr(chunks_per_thread):
                c = tid + Int32(i * threads)
                if c < Int32(num_chunks):
                    cute.copy(
                        g2s_atom,
                        self._mark_alignment(g_chunks[(None,), (c,)], 16),
                        s_chunks[(None,), (c,)],
                    )
                if cutlass.const_expr(
                    (i + 1) % load_rounds_per_quant_round == 0
                    or i == chunks_per_thread - 1
                ):
                    cute.arch.cp_async_commit_group()

            s_quant_chunk = cute.zipped_divide(smem_row, (quant_vec,))
            q_quant_chunk = cute.zipped_divide(
                activation_quant[token_idx, None], (quant_vec,)
            )
            lds_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
            )
            store_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.quant_dtype, num_bits_per_copy=128
            )
            for j in cutlass.range_constexpr(quant_chunks_per_thread):
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(num_groups)
                cute.arch.sync_threads()
                quant_chunk_idx = tid + Int32(j * threads)
                values = cute.make_rmem_tensor((quant_vec,), Float32)
                local_absmax = Float32(0.0)
                if quant_chunk_idx < Int32(num_quant_chunks):
                    quant_chunk_bf16 = cute.make_rmem_tensor(
                        (quant_vec,), cutlass.BFloat16
                    )
                    cute.copy(
                        lds_atom,
                        s_quant_chunk[(None,), (quant_chunk_idx,)],
                        quant_chunk_bf16,
                    )
                    values.store(quant_chunk_bf16.load().to(Float32))
                    if cutlass.const_expr(getattr(self, "batch_invariant", False)):
                        local_absmax = input_half_amax(
                            BiMxScalar, tuple(values[i] for i in range(quant_vec))
                        )
                    else:
                        local_absmax = block_absmax(values)

                amax = local_absmax
                if cutlass.const_expr(chunks_per_scale == 2):
                    paired_absmax = Float32(
                        cute.arch.shuffle_sync_bfly(local_absmax, offset=1)
                    )
                    if cutlass.const_expr(getattr(self, "batch_invariant", False)):
                        low_amax, high_amax = local_absmax, paired_absmax
                        if quant_chunk_idx % Int32(2) != Int32(0):
                            low_amax, high_amax = paired_absmax, local_absmax
                        amax = combine_half_amax(BiMxScalar, low_amax, high_amax)
                    else:
                        amax = cute.arch.fmax(local_absmax, paired_absmax)
                if quant_chunk_idx < Int32(num_quant_chunks):
                    # Per-32 E8M0 (power-of-2) scale, rounded up (cvt.rp) so the block
                    # fits the quantized range; rcp is exact for a power of two.
                    # The Rubin Torch quantizer clamps to normal FP32 scales.
                    scaled = cute.make_rmem_tensor((quant_vec,), Float32)
                    if cutlass.const_expr(getattr(self, "batch_invariant", False)):
                        if cutlass.const_expr(
                            getattr(self, "batch_invariant_quant_kind", None)
                            in ("mxfp8_e4m3", "mxfp8_e5m2")
                        ):
                            scaled_values, sf_e8m0 = mxfp8_input_quantize_amax_precast(
                                BiMx8Scalar,
                                tuple(values[i] for i in range(quant_vec)),
                                amax,
                                self.batch_invariant_quant_kind,
                            )
                        else:
                            quant_kind = (
                                "mxfp4" if self.quant_type == "mxfp4" else "mxfp4_mxfp8"
                            )
                            scaled_values, sf_e8m0 = quantize_amax_precast(
                                BiMxScalar,
                                tuple(values[i] for i in range(quant_vec)),
                                amax,
                                quant_kind,
                                staging=True,
                            )
                        for i in cutlass.range_constexpr(quant_vec):
                            scaled[i] = scaled_values[i]
                    else:
                        sf_e8m0, acc_scale = mxfp_scale(
                            amax, data_rcp_limit, normal_scales=True
                        )
                        scaled = scale_values(values, acc_scale)
                    data = cute.make_rmem_tensor((quant_vec,), self.quant_dtype)
                    data.store(scaled.load().to(self.quant_dtype))

                    cute.copy(
                        store_atom,
                        data,
                        self._mark_alignment(
                            q_quant_chunk[(None,), (quant_chunk_idx,)], 16
                        ),
                    )
                    if quant_chunk_idx % Int32(chunks_per_scale) == Int32(0):
                        activation_sf[
                            token_idx, (0, quant_chunk_idx // Int32(chunks_per_scale))
                        ] = sf_e8m0

            self._repack_routing(
                token_idx,
                tid,
                topk_idx,
                topk_weights,
                token_padding_info,
                topk_idx_output,
                topk_weights_output,
            )

    return NormalScaleMxBf16Stager
