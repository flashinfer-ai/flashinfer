# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Autonomous SM90 WGMMA epilogue for the fused fc1+fc2 MegaMoE kernel."""

from typing import Optional, Tuple, Type, Union

import cutlass
import cutlass.cute as cute

try:
    from cutlass.cute import iket  # type: ignore
except ImportError:  # pragma: no cover -- fallback for wheels without cute.iket
    from ..comm.iket_compat import iket
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as sm90_utils

from cutlass.cutlass_dsl import Int64

from ..comm.flag_batch import GpuReleaseFlagBatchTracker
from ..comm.ptx_helpers import red_add_release_gpu_s32
from cutlass.cute.typing import AddressSpace as _OffloadAddressSpace
from ..moe_nvfp4_swapab.moe_utils import _nanosleep as _offload_nanosleep
from ..comm.ptx_helpers import red_add_relaxed_sys_v2_bf16x2
from ..moe_nvfp4_swapab.fc1_fc2_fuse_sched import BlockPhase
from ..common.megamoe_constants import Fp8E4M3RcpLimit, Fp8Fc2ActivationScaleK, fp8_fc2_activation_scale_k, Fp8GateUpInterleave

from ..common.moe_utils import fmax
from cutlass.cute.typing import Float32
from .epilogue_fp8_common import (
    Fc2OutputDest,
    bfly_transpose4_u32,
    clamp_and_swiglu_sm90,
    consume_initial_pingpong_work,
    consume_next_pingpong_work,
    lds_stg_128b,
    opaque_copy_b32,
    pack_f32x2_to_bf16x2,
    stg_128b_bf16x8,
    stg_128b_bf16x8_at,
    stg_fc1_block_scale_row,
    stmatrix_x4_trans_b16,
    tma_store_fc1_output,
    tma_store_fc2_output,
    transpose_token_group_bf16x8,
)

from ..common.megamoe_constants import Log2E
from ..common.moe_utils import fmin

Fc1EpilogueOutputTileN = 128
Fc1EpilogueStoreTileN = 64
# Supported values: 8, 16, 32, 64.
Fc1SubtileN = 32
Fc1GroupsPerSubtile = Fc1SubtileN // Fp8GateUpInterleave
Fc1SubtileRegs = Fc1GroupsPerSubtile * 4
Fc1BlockwiseSubtileN = Fc1EpilogueStoreTileN
Fc1BlockwiseSubtileRegs = (
    Fc1BlockwiseSubtileN // Fp8GateUpInterleave
) * 4
Fc2SubtileN = 32
Fc1SubtilesPerHalf = Fc1EpilogueStoreTileN // Fc1SubtileN
WarpThreadCount = 32
EpiWarpCount = 4
# M=128 is implemented and functionally correct, but remains disabled because
# it causes severe register spilling, especially in Mega/blockwise kernels.
NonSwapTileMChoices = (64,)
NonSwapTileNChoices = (128, 256)

# =============================================================================
# Fp8GluEpilogue
# =============================================================================


class Fp8GluEpilogue:
    # The FC1 output (h) scale block is formed from the 64-channel slices of
    # the epilogue warpgroups of one task tile; the backward dGLU epilogue
    # overrides this (its grad_y1 block lies inside one warpgroup's slice).
    _h_scale_block_spans_wgs = True

    def __init__(
        self,
        *,
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        use_2cta_instrs: bool,
        sf_vec_size: int,
        fc1_output_dtype: Type[cutlass.Numeric],
        fc1_output_layout: utils.LayoutEnum,
        acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
        sf_dtype: Type[cutlass.Numeric] = cutlass.Float8E8M0FNU,
        fp8_scale_mode: str = "per_tensor",
        fp8_output_rcp_limit: float = Fp8E4M3RcpLimit,
        glu_clamp: Optional[float] = None,
        epilog_sync_bar_id: int = 1,
        fc1_store_sync_bar_id: int = 2,
        fc1_amax_sync_bar_id: int = 4,
        epilogue_warp_ids: Tuple[int, ...] = (0, 1, 2, 3),
        static_expert_shape: Optional[Tuple[int, int, int]] = None,
        fc2_in_kernel_topk_reduce: bool = False,
        apply_topk_in_fc1: bool = False,
        token_back_by_dispatch: bool = False,
        use_fc2_tma_store: bool = False,
        fc1_store_pipeline_stages: int = 1,
        fc2_store_pipeline_stages: int = 1,
        fc1_store_offload: bool = False,
        fc1_early_done_publish: bool = False,
        seg1_done_signals: int = 0,
        epi_flag_batch: Union[int, Tuple[int, int]] = 1,
        pingpong: bool = False,
        generate_c: bool = False,
        c_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        fc2_activation_scale_k: int = Fp8Fc2ActivationScaleK,
        m_warpgroups: int = 1,
        inline_legacy_h=False,
        inline_h_beta=1.0,
        inline_h_live_rows=0,
        dual_swapab_widths: Tuple[int, ...] = (),
    ) -> None:
        if fc2_activation_scale_k not in (64, 128):
            raise ValueError("fc2_activation_scale_k must be 64 or 128")
        self.fc2_activation_scale_k = fc2_activation_scale_k
        self.inline_legacy_h = inline_legacy_h
        self.inline_h_beta = inline_h_beta
        self.inline_h_live_rows = inline_h_live_rows
        self._dual_swapab_widths = tuple(int(w) for w in dual_swapab_widths)
        self.fc1_output_dtype = fc1_output_dtype
        self.fc1_output_layout = fc1_output_layout
        self.acc_dtype = acc_dtype
        self.sf_dtype = sf_dtype
        if fp8_scale_mode not in ("per_tensor", "blockwise"):
            raise ValueError(
                f"fp8_scale_mode must be 'per_tensor' or 'blockwise', "
                f"got {fp8_scale_mode!r}."
            )
        self.fp8_scale_mode = fp8_scale_mode
        self.fp8_output_rcp_limit = cutlass.Float32(fp8_output_rcp_limit)
        self._sf_vec_size = sf_vec_size
        self._epilog_sync_bar_id = epilog_sync_bar_id
        self._fc1_store_sync_bar_id = fc1_store_sync_bar_id
        self._fc1_amax_sync_bar_id = fc1_amax_sync_bar_id
        self._epilogue_warp_ids = epilogue_warp_ids
        self._pingpong = pingpong
        self._generate_c = generate_c
        self._c_dtype = c_dtype
        self._pingpong_order = pingpong
        self._use_2cta_instrs = use_2cta_instrs
        self._cluster_m = cluster_shape_mn[0]
        self._atom_thr_size = 2 if use_2cta_instrs else 1
        self._cta_tile_m = mma_tiler_mnk[0] // self._atom_thr_size
        self._m_warpgroups = int(m_warpgroups)
        if self._m_warpgroups not in (1, 2) or (
            self._m_warpgroups == 2 and (self._cta_tile_m != 128 or pingpong)
        ):
            raise ValueError("M-split epilogue requires an M128 CTA without ping-pong")
        self._wg_tile_m = self._cta_tile_m // self._m_warpgroups
        self._cta_tile_n = mma_tiler_mnk[1]
        self._mma_tiler_k = mma_tiler_mnk[2]
        self._cta_tile_n_sfb = ((mma_tiler_mnk[1] + 127) // 128) * 128
        self._static_expert_shape = static_expert_shape
        if (
            static_expert_shape is not None
            and static_expert_shape[2]
            % (self._cta_tile_n * cluster_shape_mn[1])
            == 0
        ):
            self._fc2_stg_needs_predicate: bool = False
        else:
            self._fc2_stg_needs_predicate: bool = True
        self._fc1_token_tile_m = self._wg_tile_m // EpiWarpCount
        if self._fc1_token_tile_m not in (16, 32):
            raise ValueError(
                "Hopper FP8 epilogue expects each epilogue warp to own 16 or "
                f"32 tokens, got cta_tile_m={self._cta_tile_m}, "
                f"epilogue_warps={EpiWarpCount}."
            )
        self._accum_fragment_tile_m = 64
        self._m64_fragment_count = (
            self._wg_tile_m // self._accum_fragment_tile_m
        )
        self._accum_regs_per_m64 = (
            Fc1EpilogueOutputTileN // 2  # n // 8 * 4 = n // 2
        )
        if len(self._epilogue_warp_ids) % EpiWarpCount != 0:
            raise ValueError(
                "Hopper FP8 epilogue warp count must be a multiple of "
                f"{EpiWarpCount}, got {len(self._epilogue_warp_ids)}."
            )
        self._epilogue_warpgroup_count = (
            len(self._epilogue_warp_ids) // EpiWarpCount
        )
        self._fc1_output_tile_n = self._cta_tile_n // 2
        if self._fc1_output_tile_n % Fc1EpilogueStoreTileN != 0:
            raise ValueError(
                "Hopper FP8 FC1 output tile must be divisible by the per-WG "
                f"store tile N={Fc1EpilogueStoreTileN}; got "
                f"fc1_output_tile_n={self._fc1_output_tile_n}."
            )
        self._fc1_store_n_splits = self._fc1_output_tile_n // Fc1EpilogueStoreTileN
        self._fc1_scale_block_wgs = 1
        if self.fp8_scale_mode == "blockwise" and self._h_scale_block_spans_wgs:
            if self._fc1_output_tile_n % self.fc2_activation_scale_k != 0:
                raise ValueError(
                    "blockwise FP8 FC1 epilogue needs the task tile's output "
                    f"channels ({self._fc1_output_tile_n}) divisible by the h "
                    f"scale block {self.fc2_activation_scale_k} (tile N=256)."
                )
            self._fc1_scale_block_wgs = (
                self.fc2_activation_scale_k // Fc1EpilogueStoreTileN
            )
        if self._fc1_store_n_splits not in (1, 2):
            raise ValueError(
                "Hopper FP8 split-N FC1 store expects one or two WG-local "
                f"N slices, got {self._fc1_store_n_splits}."
            )
        expected_warpgroup_count = (
            2 if self._pingpong else self._m_warpgroups * self._fc1_store_n_splits
        )
        if expected_warpgroup_count != self._epilogue_warpgroup_count:
            raise ValueError(
                "Hopper FP8 epilogue warpgroup count does not match the "
                f"selected scheduling mode; got {self._epilogue_warpgroup_count}, "
                f"expected {expected_warpgroup_count}."
            )
        self._epi_tile = (self._wg_tile_m, Fc1EpilogueStoreTileN)
        self._fc2_epi_tile = (self._accum_fragment_tile_m, Fc2SubtileN)
        self._subtile_cnt = self._epilogue_warpgroup_count
        self._num_acc_stage = 1
        self._num_acc_pipeline_stages = 1
        self._iter_acc_early_release = 0
        self._fc2_in_kernel_topk_reduce = fc2_in_kernel_topk_reduce
        self._apply_topk_in_fc1 = apply_topk_in_fc1
        self._token_back_by_dispatch = token_back_by_dispatch
        self._use_fc2_tma_store = use_fc2_tma_store
        for name, stages in (
            ("fc1", fc1_store_pipeline_stages),
            ("fc2", fc2_store_pipeline_stages),
        ):
            if stages not in (1, 2):
                raise ValueError(
                    f"Hopper FP8 {name} store pipeline supports one or two "
                    f"stages, got {stages}."
                )
        self._fc1_store_pipeline_stages = fc1_store_pipeline_stages
        self._fc2_store_pipeline_stages = fc2_store_pipeline_stages
        self._fc1_store_offload = fc1_store_offload
        self._early_fc1_pub = fc1_early_done_publish
        # Internode early return (deferred local FC2): every epilogue warp
        # counts itself in ``gin_seg1_done`` once per return phase, as soon
        # as all FC2 rows it stored for the segments of that phase (the
        # remote origins' rows among them) are system-visible.
        if not 0 <= seg1_done_signals <= 2:
            raise ValueError(
                f"seg1_done_signals must be 0, 1 or 2, got {seg1_done_signals}."
            )
        self._seg1_done_signals = int(seg1_done_signals)
        self._store_buffer_stages = max(
            fc1_store_pipeline_stages, fc2_store_pipeline_stages,
        )
        if isinstance(epi_flag_batch, tuple):
            self._epi_fc1_batch = max(1, epi_flag_batch[0])
            self._epi_fc2_batch = max(1, epi_flag_batch[1])
        else:
            self._epi_fc1_batch = max(1, epi_flag_batch)
            self._epi_fc2_batch = max(1, epi_flag_batch)
        self.glu_clamp = (
            cutlass.Float32(glu_clamp) if glu_clamp is not None else None
        )

    # -- Codegen-time queries  --

    @property
    def epi_tile(self) -> Tuple[int, int]:
        return self._epi_tile

    @property
    def num_acc_pipeline_stages(self) -> int:
        return self._num_acc_pipeline_stages

    @property
    def num_acc_stage(self) -> int:
        return self._num_acc_stage

    @property
    def iter_acc_early_release(self) -> int:
        return self._iter_acc_early_release

    @property
    def store_buffer_stages(self) -> int:
        return self._store_buffer_stages

    @property
    def subtile_cnt(self) -> int:
        return self._subtile_cnt

    @property
    def cta_tile_n(self) -> int:
        return self._cta_tile_n

    def staged_smem_layout(
        self,
        n_stages: int,
    ) -> Union[cute.Layout, cute.ComposedLayout]:
        return sm90_utils.make_smem_layout_epi(
            self.fc1_output_dtype,
            self.fc1_output_layout,
            self._epi_tile,
            n_stages,
        )

    @property
    def smem_layout_one_stage(self) -> Union[cute.Layout, cute.ComposedLayout]:
        staged = self.staged_smem_layout(1)
        return cute.select(staged, mode=[0, 1])

    @property
    def bytes_per_stage(self) -> int:
        return cute.size_in_bytes(self.fc1_output_dtype, self.smem_layout_one_stage)

    @property
    def fc2_epi_tile(self) -> Tuple[int, int]:
        return self._fc2_epi_tile

    def fc2_staged_smem_layout(
        self,
        n_stages: int,
    ) -> Union[cute.Layout, cute.ComposedLayout]:
        return sm90_utils.make_smem_layout_epi(
            cutlass.BFloat16,
            utils.LayoutEnum.ROW_MAJOR,
            self._fc2_epi_tile,
            n_stages,
        )

    @property
    def fc2_smem_layout_one_stage(
        self,
    ) -> Union[cute.Layout, cute.ComposedLayout]:
        staged = self.fc2_staged_smem_layout(1)
        return cute.select(staged, mode=[0, 1])

    @property
    def fc2_bytes_per_stage(self) -> int:
        return cute.size_in_bytes(
            cutlass.BFloat16, self.fc2_smem_layout_one_stage,
        )

    # -- FC1 epilogue consuming SM90 WGMMA accumulators --
    @cute.jit
    def _run_fc1_epilogue(
        self,
        work_tile_info,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        smem_fc1_output_buffer: cute.Tensor,
        smem_fc1_amax: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        gmem_fc1_output_sf: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        local_warp_idx: int,
        tidx,
        _iket_active,
        fc1_act_weight_dequant_scale,
        fc2_act_dequant_scale,
        norm_const,
        store_stage_idx,
        gmem_fc1_c,
    ) -> None:
        """Dispatch the FC1 epilogue for one completed WGMMA task tile."""
        if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
            self._run_fc1_epilogue_blockwise(
                work_tile_info=work_tile_info,
                accumulators=accumulators,
                n_half=n_half,
                smem_fc1_output_buffer=smem_fc1_output_buffer,
                smem_fc1_amax=smem_fc1_amax,
                tma_atom_fc1_output=tma_atom_fc1_output,
                sched_ext=sched_ext,
                gmem_fc1_output=gmem_fc1_output,
                gmem_fc1_output_sf=gmem_fc1_output_sf,
                gmem_topk_scores=gmem_topk_scores,
                local_warp_idx=local_warp_idx,
                tidx=tidx,
                _iket_active=_iket_active,
                store_stage_idx=store_stage_idx,
                gmem_fc1_c=gmem_fc1_c,
            )
        else:
            self._run_fc1_epilogue_per_tensor(
                work_tile_info=work_tile_info,
                accumulators=accumulators,
                n_half=n_half,
                smem_fc1_output_buffer=smem_fc1_output_buffer,
                tma_atom_fc1_output=tma_atom_fc1_output,
                sched_ext=sched_ext,
                gmem_fc1_output=gmem_fc1_output,
                gmem_fc1_output_sf=gmem_fc1_output_sf,
                gmem_topk_scores=gmem_topk_scores,
                local_warp_idx=local_warp_idx,
                tidx=tidx,
                _iket_active=_iket_active,
                fc1_act_weight_dequant_scale=fc1_act_weight_dequant_scale,
                fc2_act_dequant_scale=fc2_act_dequant_scale,
                norm_const=norm_const,
                store_stage_idx=store_stage_idx,
                gmem_fc1_c=gmem_fc1_c,
            )

    @cute.jit
    def _run_fc1_epilogue_per_tensor(
        self,
        work_tile_info,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        smem_fc1_output_buffer: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        gmem_fc1_output_sf: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        local_warp_idx: int,
        tidx,
        _iket_active,
        fc1_act_weight_dequant_scale,
        fc2_act_dequant_scale,
        norm_const,
        store_stage_idx,
        gmem_fc1_c,
    ) -> None:
        """FC1 per-tensor epilogue: scalar scale + FP8 store."""
        real_fc1_output, _    = sched_ext.get_gmem_tensor("d",    gmem_fc1_output,    work_tile_info)
        real_topk_scores, _ = sched_ext.get_gmem_tensor(
            "topk", gmem_topk_scores, work_tile_info,
        )
        if cutlass.const_expr(self._generate_c):
            real_fc1_c, _ = sched_ext.get_gmem_tensor(
                "c", gmem_fc1_c, work_tile_info,
            )

        # Inner epilogue IKET range for non-swap-AB, FP8 per-tensor FC1.
        # WGMMA has already finished before entry. This range covers reading
        # its accumulators, gate/up fold, scalar dequantization, SwiGLU,
        # per-tensor requantization, and RMEM-to-SMEM stores for this n_half
        # epilogue WG. The final SMEM-to-GMEM TMA store issue is outside this
        # range but remains inside the enclosing nswap_fc1_task_* range;
        # its later async completion wait is outside the task-tile range.
        if _iket_active:
            iket.range_push("nswap_fc1_epi_m64n64_pt")

        # Each call writes one FP8 pair from one M64 accumulator fragment.
        r2s_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.fc1_output_dtype,
            num_bits_per_copy=16,
        )

        subtile_begin = n_half * Fc1SubtilesPerHalf
        subtile_end = subtile_begin + Fc1SubtilesPerHalf
        token_tile_base = work_tile_info.tile_m_idx * cutlass.Int32(
            self._cta_tile_m
        )
        for m_sub in cutlass.range_constexpr(self._m64_fragment_count):
            thread_in_warp = tidx % WarpThreadCount
            lane_group = thread_in_warp // 4
            token_row0 = cutlass.Int32(
                m_sub * self._accum_fragment_tile_m + local_warp_idx * 16
            ) + lane_group
            token_row1 = token_row0 + cutlass.Int32(8)
            topk_score0 = Float32(1.0)
            topk_score1 = Float32(1.0)
            if cutlass.const_expr(self._apply_topk_in_fc1):
                topk_score0 = Float32(
                    real_topk_scores[token_tile_base + token_row0]
                )
                topk_score1 = Float32(
                    real_topk_scores[token_tile_base + token_row1]
                )
            if cutlass.const_expr(self._generate_c):
                if _iket_active:
                    iket.range_push("nswap_fc1_c_store")
                self._store_fc1_c_m64_half(
                    work_tile_info=work_tile_info,
                    accumulators=accumulators,
                    n_half=n_half,
                    m_sub=m_sub,
                    real_fc1_c=real_fc1_c,
                    token_tile_base=token_tile_base,
                    token_row0=token_row0,
                    token_row1=token_row1,
                    tidx=tidx,
                    c_scale=fc1_act_weight_dequant_scale,
                )
                if _iket_active:
                    iket.range_pop()
            for subtile_idx in cutlass.range_constexpr(
                subtile_begin, subtile_end, 1
            ):
                self._run_fc1_epilogue_subtile_m64_per_tensor(
                    subtile_idx=subtile_idx,
                    n_half=n_half,
                    m_sub=m_sub,
                    accumulators=accumulators,
                    smem_fc1_output_buffer=smem_fc1_output_buffer,
                    r2s_copy_atom=r2s_copy_atom,
                    local_warp_idx=local_warp_idx,
                    tidx=tidx,
                    _iket_active=_iket_active,
                    fc1_act_weight_dequant_scale=fc1_act_weight_dequant_scale,
                    fc2_act_dequant_scale=fc2_act_dequant_scale,
                    topk_score0=topk_score0,
                    topk_score1=topk_score1,
                    store_stage_idx=store_stage_idx,
                )

        # FP8 per-tensor WGMMA path does not consume per-row E8M0 scales.
        # Leave the legacy SF workspace at its zero-initialized placeholder;
        # SM90 does not support the SM100-only f32->e8m0 pack intrinsic.

        if _iket_active:
            iket.range_pop()  # nswap_fc1_epi_m64n64_pt

    @cute.jit
    def _store_fc1_c_m64_half(
        self,
        work_tile_info,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        m_sub: cutlass.Constexpr,
        real_fc1_c: cute.Tensor,
        token_tile_base,
        token_row0,
        token_row1,
        tidx,
        c_scale: Float32,
    ) -> None:
        """Store pre-clamp, pre-SwiGLU, unweighted FC1 output as BF16.

        Preserve the kernel's gate/up-interleaved column order.
        c_scale is the per-tensor dequantization factor, or 1.0 for blockwise.
        """
        lane_mod = (tidx % WarpThreadCount) % 4
        q_hi_set = (lane_mod & cutlass.Int32(2)) != cutlass.Int32(0)
        q_lo_set = (lane_mod & cutlass.Int32(1)) != cutlass.Int32(0)
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        valid_gateup_n = cutlass.Int32(real_fc1_c.shape[1])
        g_c = cute.slice_(real_fc1_c, (None, None, 0))
        col_wg_base = (
            work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
            + cutlass.Int32(n_half * 2 * Fc1EpilogueStoreTileN)
        )
        accum_fragment_base = m_sub * self._accum_regs_per_m64
        for output_group_pair_idx in cutlass.range_constexpr(
            Fc1SubtilesPerHalf * Fc1GroupsPerSubtile // 2
        ):
            first_output_group = 2 * output_group_pair_idx
            # Each output group uses 4 gate and 4 up accumulator registers.
            first_group_accum_base = accum_fragment_base + first_output_group * 8
            second_group_accum_base = first_group_accum_base + 8
            # Each lane stores 8 raw columns from this pair of output groups.
            col = (
                col_wg_base
                + cutlass.Int32(first_output_group * 2 * Fp8GateUpInterleave)
                + lane_mod * cutlass.Int32(Fp8GateUpInterleave)
            )
            for row in cutlass.range_constexpr(2):
                row_reg_offset = 2 * row
                # Pack gate/up pairs for the first group, then the second.
                w0 = pack_f32x2_to_bf16x2(
                    accumulators[first_group_accum_base + row_reg_offset] * c_scale,
                    accumulators[first_group_accum_base + row_reg_offset + 1] * c_scale,
                )
                w1 = pack_f32x2_to_bf16x2(
                    accumulators[first_group_accum_base + 4 + row_reg_offset] * c_scale,
                    accumulators[first_group_accum_base + 5 + row_reg_offset] * c_scale,
                )
                w2 = pack_f32x2_to_bf16x2(
                    accumulators[second_group_accum_base + row_reg_offset] * c_scale,
                    accumulators[second_group_accum_base + row_reg_offset + 1] * c_scale,
                )
                w3 = pack_f32x2_to_bf16x2(
                    accumulators[second_group_accum_base + 4 + row_reg_offset] * c_scale,
                    accumulators[second_group_accum_base + 5 + row_reg_offset] * c_scale,
                )
                o0, o1, o2, o3 = bfly_transpose4_u32(
                    w0, w1, w2, w3, q_hi_set, q_lo_set, 2, 1,
                )
                token_row = token_row0
                if cutlass.const_expr(row == 1):
                    token_row = token_row1
                if token_row < valid_tokens and col < valid_gateup_n:
                    stg_128b_bf16x8(
                        g_c, o0, o1, o2, o3, token_tile_base + token_row, col,
                    )

    def set_dual_swapab_widths(self, widths: Tuple[int, ...]) -> None:
        self._dual_swapab_widths = tuple(int(w) for w in widths)

    @property
    def fc1_amax_smem_layout(self) -> cute.Layout:
        """Per-row amax exchange between the two epilogue warpgroups of a
        two-WG h scale block: [WG, M64 fragment, token row] (or widened to
        [2, 4, max_w] when dual-orientation W=32/48 is enabled)."""
        if self.fp8_scale_mode == "blockwise" and self._fc1_scale_block_wgs == 2:
            if 48 in self._dual_swapab_widths:
                return cute.make_layout(
                    (2, EpiWarpCount, 48),
                    stride=(EpiWarpCount * 48, 48, 1),
                )
            if 32 in self._dual_swapab_widths:
                return cute.make_layout(
                    (2, EpiWarpCount, 32),
                    stride=(EpiWarpCount * 32, 32, 1),
                )
            return cute.make_layout(
                (2, self._m64_fragment_count, 64),
                stride=(self._m64_fragment_count * 64, 64, 1),
            )
        return cute.make_layout(1)

    @property
    def fc1_amax_smem_bytes(self) -> int:
        return cute.size_in_bytes(cutlass.Float32, self.fc1_amax_smem_layout)

    @cute.jit
    def _quad_reduce_max(self, val: Float32) -> Float32:
        val = fmax(val, cute.arch.shuffle_sync_bfly(val, offset=1))
        val = fmax(val, cute.arch.shuffle_sync_bfly(val, offset=2))
        return val

    @cute.jit
    def _fill_fc1_swiglu_subtile_m64_blockwise(
        self,
        subtile_idx: cutlass.Constexpr,
        n_half: cutlass.Constexpr,
        m_sub: cutlass.Constexpr,
        accumulators: cute.Tensor,
        swiglu: cute.Tensor,
    ) -> None:
        local_subtile_idx = subtile_idx - n_half * Fc1SubtilesPerHalf
        output_group_base = local_subtile_idx * Fc1GroupsPerSubtile
        r_layout = cute.make_layout(
            (((Fc1SubtileRegs,), 1),), stride=(((1,), 0),)
        )
        r_gate = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        r_up = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        accum_fragment_base = m_sub * self._accum_regs_per_m64
        for rep in cutlass.range_constexpr(Fc1GroupsPerSubtile):
            output_group = output_group_base + rep
            gate_reg_base = accum_fragment_base + output_group * 8
            up_reg_base = gate_reg_base + 4
            for j in cutlass.range_constexpr(4):
                r_gate[rep * 4 + j] = accumulators[gate_reg_base + j]
                r_up[rep * 4 + j] = accumulators[up_reg_base + j]

        clamp_and_swiglu_sm90(
            swiglu, r_up, r_gate, self.glu_clamp, Float32(1.0)
        )

    @cute.jit
    def _accum_fc1_swiglu_absmax_blockwise(
        self,
        swiglu: cute.Tensor,
        row0_absmax: Float32,
        row1_absmax: Float32,
    ):
        for rep in cutlass.range_constexpr(cute.size(swiglu) // 4):
            base = rep * 4
            row0_absmax = fmax(
                row0_absmax,
                fmax(
                    fmax(swiglu[base + 0], -swiglu[base + 0]),
                    fmax(swiglu[base + 1], -swiglu[base + 1]),
                ),
            )
            row1_absmax = fmax(
                row1_absmax,
                fmax(
                    fmax(swiglu[base + 2], -swiglu[base + 2]),
                    fmax(swiglu[base + 3], -swiglu[base + 3]),
                ),
            )
        return row0_absmax, row1_absmax

    @cute.jit
    def _scale_fc1_swiglu_for_fp8_blockwise(
        self,
        swiglu: cute.Tensor,
        row0_scale: Float32,
        row1_scale: Float32,
    ) -> None:
        row0_rcp = Float32(1.0) / row0_scale
        row1_rcp = Float32(1.0) / row1_scale
        for rep in cutlass.range_constexpr(cute.size(swiglu) // 4):
            base = rep * 4
            swiglu[base + 0] = swiglu[base + 0] * row0_rcp
            swiglu[base + 1] = swiglu[base + 1] * row0_rcp
            swiglu[base + 2] = swiglu[base + 2] * row1_rcp
            swiglu[base + 3] = swiglu[base + 3] * row1_rcp

    @cute.jit
    def _apply_fc1_topk_nonswap(
        self,
        swiglu: cute.Tensor,
        topk_score0: Float32,
        topk_score1: Float32,
    ) -> None:
        """Scale the two token rows represented by each WGMMA register quad."""
        if cutlass.const_expr(self._apply_topk_in_fc1):
            for rep in cutlass.range_constexpr(cute.size(swiglu) // 4):
                base = rep * 4
                swiglu[base + 0] = swiglu[base + 0] * topk_score0
                swiglu[base + 1] = swiglu[base + 1] * topk_score0
                swiglu[base + 2] = swiglu[base + 2] * topk_score1
                swiglu[base + 3] = swiglu[base + 3] * topk_score1

    @cute.jit
    def _store_fc1_swiglu_subtile_m64(
        self,
        subtile_idx: cutlass.Constexpr,
        n_half: cutlass.Constexpr,
        m_sub: cutlass.Constexpr,
        swiglu: cute.Tensor,
        smem_fc1_output_buffer: cute.Tensor,
        r2s_copy_atom: cute.CopyAtom,
        local_warp_idx: int,
        tidx,
        store_stage_idx,
    ) -> None:
        c = cute.make_rmem_tensor(swiglu.layout.shape, self.fc1_output_dtype)
        c.store(swiglu.load().to(self.fc1_output_dtype))

        thread_in_warp = tidx % WarpThreadCount
        lane_group = thread_in_warp // 4
        lane_mod = thread_in_warp % 4
        local_subtile_idx = subtile_idx - n_half * Fc1SubtilesPerHalf
        sC_stage = cute.slice_(smem_fc1_output_buffer, (None, None, store_stage_idx))
        row_base = cutlass.Int32(
            m_sub * self._accum_fragment_tile_m + local_warp_idx * 16
        )

        for rep in cutlass.range_constexpr(Fc1GroupsPerSubtile):
            output_group = local_subtile_idx * Fc1GroupsPerSubtile + rep
            col_pair = (
                cutlass.Int32(output_group * Fp8GateUpInterleave)
                + lane_mod * cutlass.Int32(2)
            )
            col_pair_tile = col_pair // cutlass.Int32(2)
            row0_regs = cute.make_tensor(
                c.iterator + rep * 4,
                cute.make_layout(2),
            )
            row1_regs = cute.make_tensor(
                c.iterator + rep * 4 + 2,
                cute.make_layout(2),
            )
            s_row0 = cute.local_tile(
                sC_stage, (1, 2), (row_base + lane_group, col_pair_tile)
            )
            s_row1 = cute.local_tile(
                sC_stage,
                (1, 2),
                (row_base + lane_group + cutlass.Int32(8), col_pair_tile),
            )
            cute.copy(r2s_copy_atom, cute.coalesce(row0_regs), cute.coalesce(s_row0))
            cute.copy(r2s_copy_atom, cute.coalesce(row1_regs), cute.coalesce(s_row1))

    @cute.jit
    def _run_fc1_epilogue_blockwise(
        self,
        work_tile_info,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        smem_fc1_output_buffer: cute.Tensor,
        smem_fc1_amax: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        gmem_fc1_output_sf: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        local_warp_idx: int,
        tidx,
        _iket_active,
        store_stage_idx,
        gmem_fc1_c,
    ) -> None:
        """FC1 blockwise epilogue: one fp32 scale per token row and
        Fp8Fc2ActivationScaleK output channels + FP8 store.  A block wider
        than this WG's 64 channels takes its amax from both warpgroups of the
        cooperative tile (SMEM exchange, named barrier)."""
        if _iket_active:
            iket.range_push("nswap_fc1_epi_m64n64_bw")
        real_topk_scores, _ = sched_ext.get_gmem_tensor(
            "topk", gmem_topk_scores, work_tile_info,
        )
        if cutlass.const_expr(self._generate_c):
            real_fc1_c, _ = sched_ext.get_gmem_tensor(
                "c", gmem_fc1_c, work_tile_info,
            )
        r_layout = cute.make_layout(
            (((Fc1BlockwiseSubtileRegs,), 1),), stride=(((1,), 0),)
        )
        subtile_r_layout = cute.make_layout(
            (((Fc1SubtileRegs,), 1),), stride=(((1,), 0),)
        )
        subtile_begin = n_half * Fc1SubtilesPerHalf
        subtile_end = subtile_begin + Fc1SubtilesPerHalf
        scale_epsilon = Float32(1.0e-30)
        thread_in_warp = tidx % WarpThreadCount
        lane_group = thread_in_warp // 4
        lane_mod = thread_in_warp % 4
        scale_col_idx = (
            (
                work_tile_info.tile_n_idx * cutlass.Int32(self._fc1_store_n_splits)
                + cutlass.Int32(n_half)
            )
            * cutlass.Int32(Fc1EpilogueStoreTileN)
            // cutlass.Int32(self.fc2_activation_scale_k)
        )
        if cutlass.const_expr(self._fc1_scale_block_wgs == 2):
            amax_bar = pipeline.NamedBarrier(
                barrier_id=self._fc1_amax_sync_bar_id,
                num_threads=2 * EpiWarpCount * WarpThreadCount,
            )
        global_token_base = (
            work_tile_info.cumulative_data_physical_row
            + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
        )
        token_tile_base = work_tile_info.tile_m_idx * cutlass.Int32(
            self._cta_tile_m
        )
        r2s_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.fc1_output_dtype,
            num_bits_per_copy=16,
        )
        for m_sub in cutlass.range_constexpr(self._m64_fragment_count):
            token_row0 = (
                cutlass.Int32(
                    m_sub * self._accum_fragment_tile_m + local_warp_idx * 16
                )
                + lane_group
            )
            token_row1 = token_row0 + cutlass.Int32(8)
            topk_score0 = Float32(1.0)
            topk_score1 = Float32(1.0)
            if cutlass.const_expr(self._apply_topk_in_fc1):
                topk_score0 = Float32(
                    real_topk_scores[token_tile_base + token_row0]
                )
                topk_score1 = Float32(
                    real_topk_scores[token_tile_base + token_row1]
                )
            if cutlass.const_expr(self._generate_c):
                if _iket_active:
                    iket.range_push("nswap_fc1_c_store")
                self._store_fc1_c_m64_half(
                    work_tile_info=work_tile_info,
                    accumulators=accumulators,
                    n_half=n_half,
                    m_sub=m_sub,
                    real_fc1_c=real_fc1_c,
                    token_tile_base=token_tile_base,
                    token_row0=token_row0,
                    token_row1=token_row1,
                    tidx=tidx,
                    c_scale=Float32(1.0),
                )
                if _iket_active:
                    iket.range_pop()
            swiglu = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
            for subtile_idx in cutlass.range_constexpr(subtile_begin, subtile_end, 1):
                local_subtile_idx = subtile_idx - subtile_begin
                swiglu_subtile = cute.make_tensor(
                    swiglu.iterator + local_subtile_idx * Fc1SubtileRegs,
                    subtile_r_layout,
                )
                self._fill_fc1_swiglu_subtile_m64_blockwise(
                    subtile_idx=subtile_idx,
                    n_half=n_half,
                    m_sub=m_sub,
                    accumulators=accumulators,
                    swiglu=swiglu_subtile,
                )
                if cutlass.const_expr(self.inline_legacy_h):
                    self._store_inline_legacy_h(
                        work_tile_info,
                        accumulators,
                        n_half,
                        m_sub,
                        subtile_idx,
                        real_fc1_c,
                        token_tile_base,
                        token_row0,
                        token_row1,
                        tidx,
                        topk_score0,
                        topk_score1,
                    )
            self._apply_fc1_topk_nonswap(
                swiglu, topk_score0, topk_score1,
            )
            row0_absmax = Float32(0.0)
            row1_absmax = Float32(0.0)
            row0_absmax, row1_absmax = self._accum_fc1_swiglu_absmax_blockwise(
                swiglu, row0_absmax, row1_absmax
            )
            row0_absmax = self._quad_reduce_max(row0_absmax)
            row1_absmax = self._quad_reduce_max(row1_absmax)
            if cutlass.const_expr(self._fc1_scale_block_wgs == 2):
                dense_amax = (
                    cute.make_tensor(
                        smem_fc1_amax.iterator,
                        cute.make_layout(
                            (2, self._m64_fragment_count, 64),
                            stride=(self._m64_fragment_count * 64, 64, 1),
                        ),
                    )
                    if cutlass.const_expr(
                        32 in self._dual_swapab_widths
                        or 48 in self._dual_swapab_widths
                    )
                    else smem_fc1_amax
                )
                # The block spans both warpgroups' 64-channel halves: publish
                # this half's per-row amax, meet the other WG, fold its value.
                # Rows are disjoint per quad, so lane 0 of each quad writes.
                if lane_mod == cutlass.Int32(0):
                    dense_amax[n_half, m_sub, token_row0] = row0_absmax
                    dense_amax[n_half, m_sub, token_row1] = row1_absmax
                amax_bar.arrive_and_wait()
                row0_absmax = fmax(
                    row0_absmax, dense_amax[1 - n_half, m_sub, token_row0]
                )
                row1_absmax = fmax(
                    row1_absmax, dense_amax[1 - n_half, m_sub, token_row1]
                )
            row0_scale = fmax(
                row0_absmax * self.fp8_output_rcp_limit, scale_epsilon
            )
            row1_scale = fmax(
                row1_absmax * self.fp8_output_rcp_limit, scale_epsilon
            )
            if cutlass.const_expr(self._fc1_scale_block_wgs == 1 or n_half == 0):
                if lane_mod == cutlass.Int32(0):
                    if token_row0 < work_tile_info.valid_tokens_in_cta_tile:
                        stg_fc1_block_scale_row(
                            gmem_fc1_output_sf,
                            scale_col_idx,
                            global_token_base + token_row0,
                            row0_scale,
                        )
                    if token_row1 < work_tile_info.valid_tokens_in_cta_tile:
                        stg_fc1_block_scale_row(
                            gmem_fc1_output_sf,
                            scale_col_idx,
                            global_token_base + token_row1,
                            row1_scale,
                        )
            self._scale_fc1_swiglu_for_fp8_blockwise(
                swiglu, row0_scale, row1_scale
            )
            for subtile_idx in cutlass.range_constexpr(
                subtile_begin, subtile_end, 1
            ):
                local_subtile_idx = subtile_idx - subtile_begin
                swiglu_subtile = cute.make_tensor(
                    swiglu.iterator + local_subtile_idx * Fc1SubtileRegs,
                    subtile_r_layout,
                )
                self._store_fc1_swiglu_subtile_m64(
                    subtile_idx=subtile_idx,
                    n_half=n_half,
                    m_sub=m_sub,
                    swiglu=swiglu_subtile,
                    smem_fc1_output_buffer=smem_fc1_output_buffer,
                    r2s_copy_atom=r2s_copy_atom,
                    local_warp_idx=local_warp_idx,
                    tidx=tidx,
                    store_stage_idx=store_stage_idx,
                )
        if _iket_active:
            iket.range_pop()  # nswap_fc1_epi_m64n64_bw

    @cute.jit
    def _store_fc1_task_tile(
        self,
        work_tile_info,
        smem_fc1_output_buffer: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        fc1_store_pipeline,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        local_warp_idx: int,
        n_half: cutlass.Constexpr,
        store_group_idx,
        store_stage_idx,
        _iket_active,
        gmem_fc1_done_counter=None,
        fc1_offload_full_mbar_ptr=None,
        fc1_offload_mbox=None,
    ) -> None:
        real_fc1_output, _ = sched_ext.get_gmem_tensor(
            "d", gmem_fc1_output, work_tile_info,
        )

        # ── TMA store: one WG-local N=64 output slice, one CTA-M store ──
        output_n_tile = (
            work_tile_info.tile_n_idx * cutlass.Int32(self._fc1_store_n_splits)
            + cutlass.Int32(n_half)
        )

        if cutlass.const_expr(self._fc1_store_offload):
            # Hand off to the empty-warp store server: make the R2S bytes
            # visible to the async proxy, publish the destination in the
            # mailbox, then a 128-count full-mbar arrive.  Lane 0's mailbox
            # writes precede its own arrive, so full-completion implies the
            # server sees them.
            cute.arch.fence_proxy("async.shared", space="cta")
            if local_warp_idx == cutlass.Int32(0):
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    base = store_stage_idx * cutlass.Int32(5)
                    fc1_offload_mbox[base + 0] = Int64(
                        work_tile_info.cumulative_data_physical_row
                    )
                    fc1_offload_mbox[base + 1] = Int64(
                        work_tile_info.tile_m_idx
                    )
                    fc1_offload_mbox[base + 2] = Int64(output_n_tile)
                    fc1_offload_mbox[base + 3] = Int64(
                        work_tile_info.valid_tokens_in_cta_tile
                    )
                    # fc1_done contract: each WG sends ONE message per fc1
                    # task tile, and every message publishes +1 after its
                    # store lands.  The kernel scales the fc2 spin
                    # threshold by the WG count, so the count completes
                    # exactly when every WG-half's store landed.
                    fc1_counter_slot = (
                        cutlass.Int32(self._cluster_m)
                        * work_tile_info.cumulative_token_block_count
                        + work_tile_info.tile_m_idx
                    )
                    fc1_offload_mbox[base + 4] = Int64(
                        (
                            gmem_fc1_done_counter.iterator + fc1_counter_slot
                        ).toint()
                    )
            cute.arch.mbarrier_arrive(
                fc1_offload_full_mbar_ptr + store_stage_idx
            )
            return

        cute.arch.fence_proxy("async.shared", space="cta")
        fc1_store_bar = pipeline.NamedBarrier(
            barrier_id=self._fc1_store_sync_bar_id + store_group_idx,
            num_threads=EpiWarpCount * WarpThreadCount,
        )
        if _iket_active:
            iket.range_push("nswap_fc1_store_smem_barrier")
        fc1_store_bar.arrive_and_wait()
        if _iket_active:
            iket.range_pop()

        if local_warp_idx == cutlass.Int32(0):
            g_fc1_output_wg_view = cute.local_tile(
                real_fc1_output,
                (self._cta_tile_m, Fc1EpilogueStoreTileN, 1),
                (work_tile_info.tile_m_idx, output_n_tile, 0),
            )
            if _iket_active:
                iket.range_push("nswap_fc1_tma_store_issue")
            tma_store_fc1_output(
                smem_fc1_output_buffer,
                store_stage_idx,
                tma_atom_fc1_output,
                g_fc1_output_wg_view,
                work_tile_info.valid_tokens_in_cta_tile,
            )
            fc1_store_pipeline.producer_commit()
            fc1_store_pipeline.producer_acquire()
            if _iket_active:
                iket.range_pop()

    @cute.jit
    def _run_fc1_epilogue_subtile_m64_per_tensor(
        self,
        subtile_idx: cutlass.Constexpr,
        n_half: cutlass.Constexpr,
        m_sub: cutlass.Constexpr,
        accumulators: cute.Tensor,
        smem_fc1_output_buffer: cute.Tensor,
        r2s_copy_atom: cute.CopyAtom,
        local_warp_idx: int,
        tidx,
        _iket_active,
        fc1_act_weight_dequant_scale,
        fc2_act_dequant_scale,
        topk_score0: Float32,
        topk_score1: Float32,
        store_stage_idx,
    ) -> None:
        """M=64 FC1 subtile consuming SM90 WGMMA RMEM accumulator fragment."""
        # Nested IKET range: one non-swap-AB, per-tensor M64xN32 FC1 subtile.
        # It isolates accumulator read, gate/up fold, SwiGLU, scalar
        # requantization, and the final RMEM-to-SMEM copy.
        if _iket_active:
            iket.range_push("nswap_fc1_epi_m64n32_pt")

        r_layout = cute.make_layout(
            (((Fc1SubtileRegs,), 1),), stride=(((1,), 0),)
        )
        r_gate = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        r_up = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)

        local_subtile_idx = subtile_idx - n_half * Fc1SubtilesPerHalf
        output_group_base = local_subtile_idx * Fc1GroupsPerSubtile
        accum_fragment_base = m_sub * self._accum_regs_per_m64
        for rep in cutlass.range_constexpr(Fc1GroupsPerSubtile):
            output_group = output_group_base + rep
            gate_reg_base = accum_fragment_base + output_group * 8
            up_reg_base = gate_reg_base + 4
            for j in cutlass.range_constexpr(4):
                r_gate[rep * 4 + j] = accumulators[gate_reg_base + j]
                r_up[rep * 4 + j] = accumulators[up_reg_base + j]

        for i in cutlass.range_constexpr(cute.size(r_up)):
            r_gate[i] = r_gate[i] * fc1_act_weight_dequant_scale
            r_up[i] = r_up[i] * fc1_act_weight_dequant_scale

        swiglu = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        clamp_and_swiglu_sm90(
            swiglu, r_up, r_gate, self.glu_clamp, Float32(1.0)
        )
        self._apply_fc1_topk_nonswap(
            swiglu, topk_score0, topk_score1,
        )

        fc1_output_rcp = Float32(1.0) / fc2_act_dequant_scale
        for i in cutlass.range_constexpr(cute.size(swiglu)):
            swiglu[i] = swiglu[i] * fc1_output_rcp

        self._store_fc1_swiglu_subtile_m64(
            subtile_idx=subtile_idx,
            n_half=n_half,
            m_sub=m_sub,
            swiglu=swiglu,
            smem_fc1_output_buffer=smem_fc1_output_buffer,
            r2s_copy_atom=r2s_copy_atom,
            local_warp_idx=local_warp_idx,
            tidx=tidx,
            store_stage_idx=store_stage_idx,
        )

        if _iket_active:
            iket.range_pop()  # nswap_fc1_epi_m64n32_pt

    @cute.jit
    def _run_fc2_epilogue_subtile_m64(
        self,
        subtile_idx: cutlass.Constexpr,
        n_half: cutlass.Constexpr,
        m_sub: cutlass.Constexpr,
        accumulators: cute.Tensor,
        real_fc2_output: cute.Tensor,
        smem_fc2_output_buffer: cute.Tensor,
        work_tile_info,
        valid_hidden,
        local_warp_idx: int,
        tidx,
        _iket_active,
        token_comm_args=None,
        fc2_act_weight_dequant_scale=Float32(1.0),
        store_stage_idx=cutlass.Int32(0),
    ) -> None:
        """M=64 FC2 subtile consuming SM90 WGMMA RMEM accumulator fragment."""
        # Nested IKET range: non-swap-AB M64xN32 FC2 conversion/store. It is
        # shared by per-tensor and blockwise modes; blockwise scaling was
        # already applied during WGMMA, so this covers conversion and store.
        if _iket_active:
            iket.range_push("nswap_fc2_epi_m64n32")

        fc2_subtile_cnt = self._cta_tile_n // Fc2SubtileN  # = 8
        hidden_group = (
            work_tile_info.tile_n_idx * cutlass.Int32(fc2_subtile_cnt)
            + cutlass.Int32(subtile_idx)
        )
        hidden_col_start = (
            work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
            + cutlass.Int32(subtile_idx * Fc2SubtileN)
        )
        r_acc_layout = cute.make_layout((((16,), 1),), stride=(((1,), 0),))
        r_acc = cute.make_rmem_tensor(r_acc_layout.shape, self.acc_dtype)

        local_subtile_idx = subtile_idx - n_half * 4
        group_base = local_subtile_idx * (Fc2SubtileN // 8)
        accum_fragment_base = m_sub * self._accum_regs_per_m64
        for rep in cutlass.range_constexpr(Fc2SubtileN // 8):
            acc_reg_base = accum_fragment_base + (group_base + rep) * 4
            for j in cutlass.range_constexpr(4):
                r_acc[rep * 4 + j] = accumulators[acc_reg_base + j]

        for i in cutlass.range_constexpr(cute.size(r_acc)):
            r_acc[i] = r_acc[i] * fc2_act_weight_dequant_scale
        r_bf16 = cute.make_rmem_tensor(r_acc_layout.shape, cutlass.BFloat16)
        r_bf16.store(r_acc.load().to(cutlass.BFloat16))

        thread_in_warp = tidx % WarpThreadCount
        lane_group = thread_in_warp // 4
        lane_mod = thread_in_warp % 4
        token_row0 = (
            cutlass.Int32(
                m_sub * self._accum_fragment_tile_m + local_warp_idx * 16
            )
            + lane_group
        )
        if cutlass.const_expr(self._m_warpgroups > 1):
            token_row0 += (tidx // cutlass.Int32(128)) * cutlass.Int32(64)
        token_row1 = token_row0 + cutlass.Int32(8)
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        stg_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=32,
        )

        use_mega_dest = cutlass.const_expr(
            token_comm_args is not None and (not self._token_back_by_dispatch
                                             or getattr(token_comm_args, "rank_row_addresses", None) is not None)
        )
        # Quad lane transpose (lane xor 2 / 1): lane q gets hidden columns [8q, 8q+8)
        # of one row, so each row is one 16-byte STG and one destination lookup.
        q_hi_set = (lane_mod & cutlass.Int32(2)) != cutlass.Int32(0)
        q_lo_set = (lane_mod & cutlass.Int32(1)) != cutlass.Int32(0)
        vec_col = lane_mod * cutlass.Int32(8)
        vec_hidden = hidden_col_start + vec_col
        if cutlass.const_expr(use_mega_dest and self._fc2_in_kernel_topk_reduce):
            metadata_u32 = cute.recast_tensor(
                token_comm_args.token_src_metadata, cutlass.Uint32,
            )
            fc2_output_dest = Fc2OutputDest(
                tensor=token_comm_args.combine_output,
                metadata=metadata_u32,
                peer_rank_ptr_mapper=token_comm_args.peer_rank_ptr_mapper,
                reduce_topk_in_kernel=True,
            )
            r_bf16_u32 = cute.recast_tensor(r_bf16, cutlass.Uint32)
            for rep in cutlass.range_constexpr(Fc2SubtileN // 8):
                col_pair = cutlass.Int32(rep * 8) + lane_mod * cutlass.Int32(2)
                hidden_off = hidden_col_start + col_pair
                row0_packed = cutlass.Uint32(r_bf16_u32[rep * 2])
                row1_packed = cutlass.Uint32(r_bf16_u32[rep * 2 + 1])
                row0_next = cute.arch.shuffle_sync(
                    row0_packed, thread_in_warp + cutlass.Int32(1),
                )
                row1_next = cute.arch.shuffle_sync(
                    row1_packed, thread_in_warp + cutlass.Int32(1),
                )
                if token_row0 < valid_tokens and hidden_off < valid_hidden:
                    pool_token0 = (
                        work_tile_info.cumulative_data_physical_row
                        + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                        + token_row0
                    )
                    dest_row0 = fc2_output_dest.resolve_token_row(pool_token0)
                    dest_ptr0 = cute.make_ptr(
                        cutlass.BFloat16,
                        dest_row0.iterator.toint() + hidden_off * cutlass.Int64(2),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                    if lane_mod % cutlass.Int32(2) == cutlass.Int32(0):
                        red_add_relaxed_sys_v2_bf16x2(
                            dest_ptr0, row0_packed, row0_next,
                        )
                if token_row1 < valid_tokens and hidden_off < valid_hidden:
                    pool_token1 = (
                        work_tile_info.cumulative_data_physical_row
                        + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                        + token_row1
                    )
                    dest_row1 = fc2_output_dest.resolve_token_row(pool_token1)
                    dest_ptr1 = cute.make_ptr(
                        cutlass.BFloat16,
                        dest_row1.iterator.toint() + hidden_off * cutlass.Int64(2),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                    if lane_mod % cutlass.Int32(2) == cutlass.Int32(0):
                        red_add_relaxed_sys_v2_bf16x2(
                            dest_ptr1, row1_packed, row1_next,
                        )
        elif cutlass.const_expr(use_mega_dest):
            metadata_u32 = cute.recast_tensor(
                token_comm_args.token_src_metadata, cutlass.Uint32,
            )
            fc2_output_dest = Fc2OutputDest(
                tensor=token_comm_args.combine_output,
                metadata=metadata_u32,
                peer_rank_ptr_mapper=token_comm_args.peer_rank_ptr_mapper,
                reduce_topk_in_kernel=False,
                row_addresses=getattr(token_comm_args, "rank_row_addresses", None),
            )
            r_bf16_u32 = cute.recast_tensor(r_bf16, cutlass.Uint32)
            for row in cutlass.range_constexpr(2):
                w0 = cutlass.Uint32(r_bf16_u32[0 * 2 + row])
                w1 = cutlass.Uint32(r_bf16_u32[1 * 2 + row])
                w2 = cutlass.Uint32(r_bf16_u32[2 * 2 + row])
                w3 = cutlass.Uint32(r_bf16_u32[3 * 2 + row])
                o0, o1, o2, o3 = bfly_transpose4_u32(
                    w0, w1, w2, w3, q_hi_set, q_lo_set, 2, 1,
                )
                token_row = token_row0
                if cutlass.const_expr(row == 1):
                    token_row = token_row1
                if token_row < valid_tokens and vec_hidden < valid_hidden:
                    pool_token = (
                        work_tile_info.cumulative_data_physical_row
                        + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                        + token_row
                    )
                    dest_row = fc2_output_dest.resolve_token_row(pool_token)
                    stg_128b_bf16x8_at(
                        dest_row.iterator.toint() + vec_hidden * cutlass.Int64(2),
                        o0, o1, o2, o3,
                    )
        else:
            if cutlass.const_expr(self._use_fc2_tma_store):
                sD_stage = cute.slice_(
                    smem_fc2_output_buffer, (None, None, store_stage_idx),
                )
                for rep in cutlass.range_constexpr(Fc2SubtileN // 8):
                    col_pair = (
                        cutlass.Int32(rep * 8)
                        + lane_mod * cutlass.Int32(2)
                    )
                    col_pair_tile = col_pair // cutlass.Int32(2)
                    row0_regs = cute.make_tensor(
                        r_bf16.iterator + rep * 4,
                        cute.make_layout(2),
                    )
                    row1_regs = cute.make_tensor(
                        r_bf16.iterator + rep * 4 + 2,
                        cute.make_layout(2),
                    )
                    s_row0 = cute.local_tile(
                        sD_stage, (1, 2), (token_row0, col_pair_tile),
                    )
                    s_row1 = cute.local_tile(
                        sD_stage, (1, 2), (token_row1, col_pair_tile),
                    )
                    cute.copy(stg_atom, row0_regs, cute.coalesce(s_row0))
                    cute.copy(stg_atom, row1_regs, cute.coalesce(s_row1))
            else:
                g_fc2_output_tile = cute.local_tile(
                    real_fc2_output,
                    (self._cta_tile_m, Fc2SubtileN, 1),
                    (work_tile_info.tile_m_idx, hidden_group, 0),
                )
                g_fc2_slice = cute.slice_(
                    g_fc2_output_tile, (None, None, 0),
                )
                r_bf16_u32 = cute.recast_tensor(r_bf16, cutlass.Uint32)
                for row in cutlass.range_constexpr(2):
                    w0 = cutlass.Uint32(r_bf16_u32[0 * 2 + row])
                    w1 = cutlass.Uint32(r_bf16_u32[1 * 2 + row])
                    w2 = cutlass.Uint32(r_bf16_u32[2 * 2 + row])
                    w3 = cutlass.Uint32(r_bf16_u32[3 * 2 + row])
                    o0, o1, o2, o3 = bfly_transpose4_u32(
                        w0, w1, w2, w3, q_hi_set, q_lo_set, 2, 1,
                    )
                    token_row = token_row0
                    if cutlass.const_expr(row == 1):
                        token_row = token_row1
                    if token_row < valid_tokens and vec_hidden < valid_hidden:
                        stg_128b_bf16x8(
                            g_fc2_slice, o0, o1, o2, o3, token_row, vec_col,
                        )

        if _iket_active:
            iket.range_pop()  # nswap_fc2_epi_m64n32

    @cute.jit
    def _run_fc2_epilogue(
        self,
        work_tile_info,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        sched_ext,
        gmem_fc2_output: cute.Tensor,
        smem_fc2_output_buffer: cute.Tensor,
        tma_atom_fc2_output: cute.CopyAtom,
        fc2_store_pipeline,
        valid_hidden,
        local_warp_idx: int,
        tidx,
        _iket_active,
        fc2_act_weight_dequant_scale,
        store_group_idx,
        token_comm_args=None,
    ):
        """Run the FC2 epilogue for one completed WGMMA task tile."""
        real_fc2_output, _ = sched_ext.get_gmem_tensor(
            "d", gmem_fc2_output, work_tile_info,
        )
        # Inner epilogue IKET range for non-swap-AB FC2. WGMMA has already
        # finished. This common per-tensor/blockwise path converts accumulator
        # fragments to BF16 and stores them through either staged TMA or the
        # token-major direct path; nested M=64 ranges isolate each output
        # subtile in this n_half work item.
        if _iket_active:
            iket.range_push("nswap_fc2_epi_m64n128")

        fc2_store_stage_idx = cutlass.Int32(0)
        subtile_begin = n_half * 4
        subtile_end = subtile_begin + 4
        for m_sub in cutlass.range_constexpr(self._m64_fragment_count):
            for subtile_idx in cutlass.range_constexpr(
                subtile_begin, subtile_end, 1
            ):
                physical_store_stage = (
                    cutlass.Int32(store_group_idx * self._store_buffer_stages)
                    + fc2_store_stage_idx
                )
                self._run_fc2_epilogue_subtile_m64(
                    subtile_idx=subtile_idx,
                    n_half=n_half,
                    m_sub=m_sub,
                    accumulators=accumulators,
                    real_fc2_output=(
                        smem_fc2_output_buffer
                        if cutlass.const_expr(self._use_fc2_tma_store)
                        else real_fc2_output
                    ),
                    smem_fc2_output_buffer=smem_fc2_output_buffer,
                    work_tile_info=work_tile_info,
                    valid_hidden=valid_hidden,
                    local_warp_idx=local_warp_idx,
                    tidx=tidx,
                    _iket_active=_iket_active,
                    token_comm_args=token_comm_args,
                    fc2_act_weight_dequant_scale=fc2_act_weight_dequant_scale,
                    store_stage_idx=physical_store_stage,
                )
                if cutlass.const_expr(self._use_fc2_tma_store):
                    cute.arch.fence_proxy("async.shared", space="cta")
                    fc2_store_bar = pipeline.NamedBarrier(
                        barrier_id=self._fc1_store_sync_bar_id + store_group_idx,
                        num_threads=EpiWarpCount * WarpThreadCount,
                    )
                    fc2_store_bar.arrive_and_wait()
                    if local_warp_idx == cutlass.Int32(0):
                        hidden_group = (
                            work_tile_info.tile_n_idx
                            * cutlass.Int32(self._cta_tile_n // Fc2SubtileN)
                            + cutlass.Int32(subtile_idx)
                        )
                        g_fc2_output_tile = cute.local_tile(
                            real_fc2_output,
                            (self._accum_fragment_tile_m, Fc2SubtileN, 1),
                            (
                                work_tile_info.tile_m_idx
                                * cutlass.Int32(self._m64_fragment_count)
                                + cutlass.Int32(m_sub),
                                hidden_group,
                                0,
                            ),
                        )
                        tma_store_fc2_output(
                            smem_fc2_output_buffer,
                            physical_store_stage,
                            tma_atom_fc2_output,
                            g_fc2_output_tile,
                            work_tile_info.valid_tokens_in_cta_tile,
                        )
                        fc2_store_pipeline.producer_commit()
                        fc2_store_pipeline.producer_acquire()
                    fc2_store_bar.arrive_and_wait()
                    fc2_store_stage_idx = (
                        fc2_store_stage_idx + cutlass.Int32(1)
                    ) % cutlass.Int32(self._fc2_store_pipeline_stages)

        if _iket_active:
            iket.range_pop()  # nswap_fc2_epi_m64n128


    @cute.jit
    def _run_fc1_epilogue_dual_swapab(
        self,
        width: cutlass.Constexpr,
        work_tile_info,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        n_half: cutlass.Constexpr,
        smem_fc1_output_buffer: cute.Tensor,
        smem_fc1_amax: cute.Tensor,
        sched_ext,
        gmem_fc1_output_sf: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        local_warp_idx: int,
        tidx,
        store_stage_idx,
    ) -> None:
        """Blockwise Swap-AB narrow FC1 epilogue inside Native (64, 256, 128)."""
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        if valid_tokens > cutlass.Int32(0):
            real_topk_scores, _ = sched_ext.get_gmem_tensor(
                "topk", gmem_topk_scores, work_tile_info,
            )
            token_group_count = width // 8
            accum_regs_per_m64 = width // 2
            folded_values_per_m64 = 2 * token_group_count
            value_layout = cute.make_layout(2 * folded_values_per_m64)
            scale_layout = cute.make_layout(2 * token_group_count)

            narrow_acc = cute.make_tensor(
                accumulators.iterator, cute.make_layout(width)
            )
            # Alias dead accum_temp registers for SwiGLU values + reciprocal scales.
            r_swiglu = cute.make_tensor(accum_temp.iterator, value_layout)
            r_scale = cute.make_tensor(
                accum_temp.iterator + cute.size(value_layout), scale_layout
            )

            thread_in_warp = tidx % WarpThreadCount
            lane_group = thread_in_warp // 4
            lane_mod = thread_in_warp % 4
            token_tile_base = work_tile_info.tile_m_idx * cutlass.Int32(
                self._cta_tile_m
            )
            global_token_base = (
                work_tile_info.cumulative_data_physical_row + token_tile_base
            )
            scale_col_idx = (
                (
                    work_tile_info.tile_n_idx
                    * cutlass.Int32(self._fc1_store_n_splits)
                    + cutlass.Int32(n_half)
                )
                * cutlass.Int32(Fc1EpilogueStoreTileN)
                // cutlass.Int32(self.fc2_activation_scale_k)
            )
            scale_epsilon = Float32(1.0e-30)
            dual_amax = cute.make_tensor(
                smem_fc1_amax.iterator,
                cute.make_layout(
                    (2, EpiWarpCount, width),
                    stride=(EpiWarpCount * width, width, 1),
                ),
            )
            amax_bar = pipeline.NamedBarrier(
                barrier_id=self._fc1_amax_sync_bar_id,
                num_threads=2 * EpiWarpCount * WarpThreadCount,
            )

            # (1) SwiGLU + topk score + per-warp amax publish (skip padding groups).
            for g in cutlass.range_constexpr(token_group_count):
                run_group = cutlass.Boolean(True)
                if cutlass.const_expr(g > 0):
                    run_group = cutlass.Int32(g * 8) < valid_tokens
                if run_group:
                    token0 = cutlass.Int32(g * 8) + lane_mod * cutlass.Int32(2)
                    token1 = token0 + cutlass.Int32(1)
                    r_gate = cute.make_rmem_tensor((4,), self.acc_dtype)
                    r_up = cute.make_rmem_tensor((4,), self.acc_dtype)
                    for m_sub in cutlass.range_constexpr(2):
                        src = m_sub * accum_regs_per_m64 + g * 4
                        dst = m_sub * 2
                        r_gate[dst + 0] = narrow_acc[src + 0]
                        r_gate[dst + 1] = narrow_acc[src + 1]
                        r_up[dst + 0] = narrow_acc[src + 2]
                        r_up[dst + 1] = narrow_acc[src + 3]
                    r_out = cute.make_rmem_tensor((4,), self.acc_dtype)
                    clamp_and_swiglu_sm90(
                        r_out, r_up, r_gate, self.glu_clamp, Float32(1.0)
                    )
                    if cutlass.const_expr(self._apply_topk_in_fc1):
                        s0 = Float32(real_topk_scores[token_tile_base + token0])
                        s1 = Float32(real_topk_scores[token_tile_base + token1])
                        r_out[0] = r_out[0] * s0
                        r_out[1] = r_out[1] * s1
                        r_out[2] = r_out[2] * s0
                        r_out[3] = r_out[3] * s1
                    idx0 = g * 2
                    idx1 = idx0 + 1
                    r_swiglu[idx0] = r_out[0]
                    r_swiglu[idx1] = r_out[1]
                    r_swiglu[folded_values_per_m64 + idx0] = r_out[2]
                    r_swiglu[folded_values_per_m64 + idx1] = r_out[3]

                    t0_max = fmax(
                        fmax(r_out[0], -r_out[0]), fmax(r_out[2], -r_out[2])
                    )
                    t1_max = fmax(
                        fmax(r_out[1], -r_out[1]), fmax(r_out[3], -r_out[3])
                    )
                    for delta in (4, 8, 16):
                        t0_max = fmax(
                            t0_max, cute.arch.shuffle_sync_bfly(t0_max, offset=delta)
                        )
                        t1_max = fmax(
                            t1_max, cute.arch.shuffle_sync_bfly(t1_max, offset=delta)
                        )
                    if lane_group == cutlass.Int32(0):
                        dual_amax[n_half, local_warp_idx, token0] = t0_max
                        dual_amax[n_half, local_warp_idx, token1] = t1_max

            amax_bar.arrive_and_wait()

            # (2) Warp-cooperative scale reduction across 2 WGs x 4 warps (<= 8 groups).
            my_rscale0 = Float32(0.0)
            my_rscale1 = Float32(0.0)
            my_active = (lane_group < cutlass.Int32(token_group_count)) & (
                (lane_group == cutlass.Int32(0))
                | (lane_group * cutlass.Int32(8) < valid_tokens)
            )
            if my_active:
                tok0 = lane_group * cutlass.Int32(8) + lane_mod * cutlass.Int32(2)
                tok1 = tok0 + cutlass.Int32(1)
                t0_max = fmax(
                    fmax(dual_amax[0, 0, tok0], dual_amax[0, 1, tok0]),
                    fmax(dual_amax[0, 2, tok0], dual_amax[0, 3, tok0]),
                )
                t1_max = fmax(
                    fmax(dual_amax[0, 0, tok1], dual_amax[0, 1, tok1]),
                    fmax(dual_amax[0, 2, tok1], dual_amax[0, 3, tok1]),
                )
                t0_max = fmax(
                    t0_max,
                    fmax(
                        fmax(dual_amax[1, 0, tok0], dual_amax[1, 1, tok0]),
                        fmax(dual_amax[1, 2, tok0], dual_amax[1, 3, tok0]),
                    ),
                )
                t1_max = fmax(
                    t1_max,
                    fmax(
                        fmax(dual_amax[1, 0, tok1], dual_amax[1, 1, tok1]),
                        fmax(dual_amax[1, 2, tok1], dual_amax[1, 3, tok1]),
                    ),
                )
                scale0 = fmax(t0_max * self.fp8_output_rcp_limit, scale_epsilon)
                scale1 = fmax(t1_max * self.fp8_output_rcp_limit, scale_epsilon)
                my_rscale0 = Float32(1.0) / scale0
                my_rscale1 = Float32(1.0) / scale1
                if cutlass.const_expr(n_half == 0):
                    if local_warp_idx == cutlass.Int32(0):
                        if tok0 < valid_tokens:
                            stg_fc1_block_scale_row(
                                gmem_fc1_output_sf,
                                scale_col_idx,
                                global_token_base + tok0,
                                scale0,
                            )
                        if tok1 < valid_tokens:
                            stg_fc1_block_scale_row(
                                gmem_fc1_output_sf,
                                scale_col_idx,
                                global_token_base + tok1,
                                scale1,
                            )

            for g in cutlass.range_constexpr(token_group_count):
                src_lane = cutlass.Int32(g * 4) + lane_mod
                r_scale[g * 2 + 0] = cute.arch.shuffle_sync(my_rscale0, src_lane)
                r_scale[g * 2 + 1] = cute.arch.shuffle_sync(my_rscale1, src_lane)

            # (3) Quantize and store FP8 directly into Native sC_stage (64, 64).
            sC_stage = cute.slice_(
                smem_fc1_output_buffer, (None, None, store_stage_idx)
            )
            col0 = cutlass.Int32(local_warp_idx * 8) + lane_group
            col1 = cutlass.Int32(32) + col0
            for g in cutlass.range_constexpr(token_group_count):
                run_group = cutlass.Boolean(True)
                if cutlass.const_expr(g > 0):
                    run_group = cutlass.Int32(g * 8) < valid_tokens
                if run_group:
                    token0 = cutlass.Int32(g * 8) + lane_mod * cutlass.Int32(2)
                    token1 = token0 + cutlass.Int32(1)
                    rcp0 = r_scale[g * 2 + 0]
                    rcp1 = r_scale[g * 2 + 1]
                    r_quant = cute.make_rmem_tensor((4,), self.acc_dtype)
                    r_quant[0] = r_swiglu[g * 2 + 0] * rcp0
                    r_quant[1] = r_swiglu[g * 2 + 1] * rcp1
                    r_quant[2] = r_swiglu[folded_values_per_m64 + g * 2 + 0] * rcp0
                    r_quant[3] = r_swiglu[folded_values_per_m64 + g * 2 + 1] * rcp1
                    r_fp8 = cute.make_rmem_tensor((4,), self.fc1_output_dtype)
                    r_fp8.store(r_quant.load().to(self.fc1_output_dtype))
                    sC_stage[token0, col0] = r_fp8[0]
                    sC_stage[token1, col0] = r_fp8[1]
                    sC_stage[token0, col1] = r_fp8[2]
                    sC_stage[token1, col1] = r_fp8[3]

    @cute.jit
    def _run_fc2_epilogue_dual_swapab(
        self,
        width: cutlass.Constexpr,
        work_tile_info,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        sched_ext,
        gmem_fc2_output: cute.Tensor,
        smem_fc1_output_buffer: cute.Tensor,
        valid_hidden,
        local_warp_idx: int,
        tidx,
        store_group_idx,
        token_comm_args=None,
    ) -> None:
        """Swap-AB narrow FC2 epilogue inside Native (64, 256, 128)."""
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        if valid_tokens > cutlass.Int32(0):
            token_group_count = width // 8
            accum_regs_per_m64 = width // 2
            narrow_acc = cute.make_tensor(
                accumulators.iterator, cute.make_layout(width)
            )
            lane = tidx % WarpThreadCount
            lane_group = lane // 4
            lane_mod = lane % 4
            hidden_base = (
                work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
                + cutlass.Int32(n_half * 128)
            )
            token_tile_base = work_tile_info.tile_m_idx * cutlass.Int32(
                self._cta_tile_m
            )
            pool_token_base = (
                work_tile_info.cumulative_data_physical_row + token_tile_base
            )
            use_mega_dest = cutlass.const_expr(
                token_comm_args is not None
                and (
                    not self._token_back_by_dispatch
                    or getattr(token_comm_args, "rank_row_addresses", None)
                    is not None
                )
            )

            if cutlass.const_expr(use_mega_dest):
                # Reuse this WG's 4096 B sC stage (2048 B needed per 8-token pass)
                # with stmatrix.x4.trans + 128B coalesced NVLink/L2 writes.
                stage_addr = opaque_copy_b32(
                    cutlass.Int32(
                        smem_fc1_output_buffer.iterator.toint()
                        + store_group_idx
                        * self._store_buffer_stages
                        * self.bytes_per_stage
                    )
                )
                row_bar = pipeline.NamedBarrier(
                    barrier_id=self._fc1_store_sync_bar_id + store_group_idx,
                    num_threads=EpiWarpCount * WarpThreadCount,
                )
                if cutlass.const_expr(self._fc1_store_pipeline_stages > 1):
                    if local_warp_idx == cutlass.Int32(0):
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    row_bar.arrive_and_wait()
                ld_row = cutlass.Int32(local_warp_idx * 2) + (
                    lane >> cutlass.Int32(4)
                )
                ld_chunk = lane & cutlass.Int32(15)
                hidden = hidden_base + ld_chunk * cutlass.Int32(8)
                lane_lo3 = lane & cutlass.Int32(7)
                st_chunk = (
                    (lane >> cutlass.Int32(4)) * cutlass.Int32(8)
                    + cutlass.Int32(local_warp_idx * 2)
                    + ((lane >> cutlass.Int32(3)) & cutlass.Int32(1))
                )
                st_addr = (
                    stage_addr
                    + lane_lo3 * cutlass.Int32(256)
                    + (
                        (st_chunk & cutlass.Int32(8))
                        | ((st_chunk ^ lane_lo3) & cutlass.Int32(7))
                    )
                    * cutlass.Int32(16)
                )
                ld_addr = (
                    stage_addr
                    + ld_row * cutlass.Int32(256)
                    + (
                        (ld_chunk & cutlass.Int32(8))
                        | ((ld_chunk ^ ld_row) & cutlass.Int32(7))
                    )
                    * cutlass.Int32(16)
                )
                leader_lane = (lane >> cutlass.Int32(4)) << cutlass.Int32(4)
                for g in cutlass.range_constexpr(token_group_count):
                    run_group = cutlass.Boolean(True)
                    if cutlass.const_expr(g > 0):
                        run_group = cutlass.Int32(g * 8) < valid_tokens
                    if run_group:
                        token = cutlass.Int32(g * 8) + ld_row
                        row_lo = cutlass.Uint32(0)
                        row_hi = cutlass.Uint32(0)
                        if token < valid_tokens and ld_chunk == cutlass.Int32(0):
                            metadata_u32 = cute.recast_tensor(
                                token_comm_args.token_src_metadata, cutlass.Uint32,
                            )
                            fc2_output_dest = Fc2OutputDest(
                                tensor=token_comm_args.combine_output,
                                metadata=metadata_u32,
                                peer_rank_ptr_mapper=token_comm_args.peer_rank_ptr_mapper,
                                reduce_topk_in_kernel=False,
                                row_addresses=getattr(
                                    token_comm_args, "rank_row_addresses", None
                                ),
                            )
                            dest_row = fc2_output_dest.resolve_token_row(
                                pool_token_base + token
                            )
                            row_base_i64 = dest_row.iterator.toint()
                            row_lo = cutlass.Uint32(
                                row_base_i64 & cutlass.Int64(0xFFFFFFFF)
                            )
                            row_hi = cutlass.Uint32(
                                (row_base_i64 >> cutlass.Int64(32))
                                & cutlass.Int64(0xFFFFFFFF)
                            )
                        words = cute.make_rmem_tensor(4, cutlass.Uint32)
                        for m_sub in cutlass.range_constexpr(2):
                            accum_base = m_sub * accum_regs_per_m64 + g * 4
                            r_fp32 = cute.make_rmem_tensor(4, self.acc_dtype)
                            for i in cutlass.range_constexpr(4):
                                r_fp32[i] = narrow_acc[accum_base + i]
                            r_bf16 = cute.make_rmem_tensor(4, cutlass.BFloat16)
                            r_bf16.store(r_fp32.load().to(cutlass.BFloat16))
                            r_u32 = cute.recast_tensor(r_bf16, cutlass.Uint32)
                            words[2 * m_sub] = r_u32[0]
                            words[2 * m_sub + 1] = r_u32[1]
                        stmatrix_x4_trans_b16(
                            st_addr,
                            cutlass.Uint32(words[0]),
                            cutlass.Uint32(words[1]),
                            cutlass.Uint32(words[2]),
                            cutlass.Uint32(words[3]),
                        )
                        row_bar.arrive_and_wait()
                        row_lo = cute.arch.shuffle_sync(row_lo, leader_lane)
                        row_hi = cute.arch.shuffle_sync(row_hi, leader_lane)
                        dest_addr = (
                            ((cutlass.Int64(row_hi) << cutlass.Int64(32))
                             | (cutlass.Int64(row_lo) & cutlass.Int64(0xFFFFFFFF)))
                            + cutlass.Int64(hidden) * cutlass.Int64(2)
                        )
                        if token < valid_tokens:
                            if hidden + cutlass.Int32(7) < valid_hidden:
                                lds_stg_128b(ld_addr, dest_addr)
                        if cutlass.const_expr(g + 1 < token_group_count):
                            row_bar.arrive_and_wait()
            else:
                real_fc2_output, _ = sched_ext.get_gmem_tensor(
                    "d", gmem_fc2_output, work_tile_info,
                )
                g_out = cute.slice_(real_fc2_output, (None, None, 0))
                lg_b2 = (lane_group >> cutlass.Int32(2)) & cutlass.Int32(1)
                lg_b1 = (lane_group >> cutlass.Int32(1)) & cutlass.Int32(1)
                lg_b0 = lane_group & cutlass.Int32(1)
                hidden = (
                    hidden_base
                    + lg_b2 * cutlass.Int32(64)
                    + cutlass.Int32(local_warp_idx * 16)
                    + lg_b0 * cutlass.Int32(8)
                )
                for g in cutlass.range_constexpr(token_group_count):
                    run_group = cutlass.Boolean(True)
                    if cutlass.const_expr(g > 0):
                        run_group = cutlass.Int32(g * 8) < valid_tokens
                    if run_group:
                        token0 = cutlass.Int32(g * 8) + lane_mod * cutlass.Int32(2)
                        r_fp32 = cute.make_rmem_tensor(8, self.acc_dtype)
                        for m_sub in cutlass.range_constexpr(2):
                            accum_base = m_sub * accum_regs_per_m64 + g * 4
                            for token_sel in cutlass.range_constexpr(2):
                                v_idx = 2 * m_sub + token_sel
                                r_fp32[2 * v_idx] = narrow_acc[
                                    accum_base + token_sel
                                ]
                                r_fp32[2 * v_idx + 1] = narrow_acc[
                                    accum_base + 2 + token_sel
                                ]
                        r_pack = cute.make_rmem_tensor(8, cutlass.BFloat16)
                        r_pack.store(r_fp32.load().to(cutlass.BFloat16))
                        o0, o1, o2, o3 = transpose_token_group_bf16x8(
                            r_pack, lane_group
                        )
                        token = token0 + lg_b1
                        if token < valid_tokens and hidden < valid_hidden:
                            stg_128b_bf16x8(
                                g_out, o0, o1, o2, o3, token_tile_base + token, hidden,
                            )

    @cute.jit
    def _run_fc1_dual_swapab_half(
        self,
        width: cutlass.Constexpr,
        work_tile_info,
        local_warp_idx: int,
        sA,
        sB,
        accumulators,
        accum_temp,
        n_half: cutlass.Constexpr,
        ab_pipeline,
        weight_sf_pipeline,
        ab_consumer_state,
        smem_activation_sf,
        smem_weight_sf,
        k_tile_cnt_fc1,
        k_tile_cnt_fc2,
        _iket_active,
        tidx,
        smem_fc1_output_buffer,
        smem_fc1_amax,
        sched_ext,
        gmem_fc1_output_sf,
        gmem_topk_scores,
        store_stage_idx,
        run_dual_swapab_wgmma_task_tile,
    ):
        ab_consumer_state = run_dual_swapab_wgmma_task_tile(
            width=width,
            work_tile_info=work_tile_info,
            local_warp_idx=local_warp_idx,
            sA=sA,
            sB=sB,
            accumulators=accumulators,
            accum_temp=accum_temp,
            n_half=n_half,
            ab_pipeline=ab_pipeline,
            weight_sf_pipeline=weight_sf_pipeline,
            ab_consumer_state=ab_consumer_state,
            smem_activation_sf=smem_activation_sf,
            smem_weight_sf=smem_weight_sf,
            k_tile_cnt_fc1=k_tile_cnt_fc1,
            k_tile_cnt_fc2=k_tile_cnt_fc2,
            _iket_active=_iket_active,
            tidx=tidx,
        )
        self._run_fc1_epilogue_dual_swapab(
            width=width,
            work_tile_info=work_tile_info,
            accumulators=accumulators,
            accum_temp=accum_temp,
            n_half=n_half,
            smem_fc1_output_buffer=smem_fc1_output_buffer,
            smem_fc1_amax=smem_fc1_amax,
            sched_ext=sched_ext,
            gmem_fc1_output_sf=gmem_fc1_output_sf,
            gmem_topk_scores=gmem_topk_scores,
            local_warp_idx=local_warp_idx,
            tidx=tidx,
            store_stage_idx=store_stage_idx,
        )
        return ab_consumer_state

    @cute.jit
    def _run_fc2_dual_swapab_half(
        self,
        width: cutlass.Constexpr,
        work_tile_info,
        local_warp_idx: int,
        sA,
        sB,
        accumulators,
        accum_temp,
        n_half: cutlass.Constexpr,
        ab_pipeline,
        weight_sf_pipeline,
        ab_consumer_state,
        smem_activation_sf,
        smem_weight_sf,
        k_tile_cnt_fc1,
        k_tile_cnt_fc2,
        _iket_active,
        tidx,
        sched_ext,
        gmem_fc2_output,
        smem_fc1_output_buffer,
        valid_hidden,
        store_group_idx,
        token_comm_args,
        run_dual_swapab_wgmma_task_tile,
    ):
        ab_consumer_state = run_dual_swapab_wgmma_task_tile(
            width=width,
            work_tile_info=work_tile_info,
            local_warp_idx=local_warp_idx,
            sA=sA,
            sB=sB,
            accumulators=accumulators,
            accum_temp=accum_temp,
            n_half=n_half,
            ab_pipeline=ab_pipeline,
            weight_sf_pipeline=weight_sf_pipeline,
            ab_consumer_state=ab_consumer_state,
            smem_activation_sf=smem_activation_sf,
            smem_weight_sf=smem_weight_sf,
            k_tile_cnt_fc1=k_tile_cnt_fc1,
            k_tile_cnt_fc2=k_tile_cnt_fc2,
            _iket_active=_iket_active,
            tidx=tidx,
        )
        self._run_fc2_epilogue_dual_swapab(
            width=width,
            work_tile_info=work_tile_info,
            accumulators=accumulators,
            n_half=n_half,
            sched_ext=sched_ext,
            gmem_fc2_output=gmem_fc2_output,
            smem_fc1_output_buffer=smem_fc1_output_buffer,
            valid_hidden=valid_hidden,
            local_warp_idx=local_warp_idx,
            tidx=tidx,
            store_group_idx=store_group_idx,
            token_comm_args=token_comm_args,
        )
        return ab_consumer_state

    @cute.jit
    def _run_fc1_half_tile(
        self,
        work_tile_info,
        local_warp_idx: int,
        tiled_mma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        n_half: cutlass.Constexpr,
        ab_pipeline,
        weight_sf_pipeline,
        ab_consumer_state,
        k_tile_cnt_fc1,
        k_tile_cnt_fc2,
        _iket_active,
        run_wgmma_task_tile: cutlass.Constexpr,
        smem_fc1_output_buffer: cute.Tensor,
        smem_fc1_amax: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        gmem_fc1_output_sf: cute.Tensor,
        smem_activation_sf: cute.Tensor,
        smem_weight_sf: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        tidx,
        fc1_act_weight_dequant_scale,
        fc2_act_dequant_scale,
        norm_const,
        store_stage_idx,
        math_wg_order_barrier,
        math_wg_order_state,
        epi_wg_order_barrier,
        epi_wg_order_state,
        gmem_fc1_c,
        sA=None,
        sB=None,
        run_dual_swapab_wgmma_task_tile=None,
    ):
        if cutlass.const_expr(
            len(self._dual_swapab_widths) > 0
            and run_dual_swapab_wgmma_task_tile is not None
        ):
            w_max = self._dual_swapab_widths[-1]
            # Place the full M=64 hot path first so dense prefill falls straight
            # through without branching over the narrow-N code blocks.
            if work_tile_info.valid_tokens_in_cta_tile > cutlass.Int32(w_max):
                ab_consumer_state = run_wgmma_task_tile(
                    work_tile_info=work_tile_info,
                    local_warp_idx=local_warp_idx,
                    tiled_mma=tiled_mma,
                    tCrA=tCrA,
                    tCrB=tCrB,
                    accumulators=accumulators,
                    accum_temp=accum_temp,
                    n_half=n_half,
                    ab_pipeline=ab_pipeline,
                    weight_sf_pipeline=weight_sf_pipeline,
                    ab_consumer_state=ab_consumer_state,
                    smem_activation_sf=smem_activation_sf,
                    smem_weight_sf=smem_weight_sf,
                    k_tile_cnt_fc1=k_tile_cnt_fc1,
                    k_tile_cnt_fc2=k_tile_cnt_fc2,
                    _iket_active=_iket_active,
                    tidx=tidx,
                )
                self._run_fc1_epilogue(
                    work_tile_info=work_tile_info,
                    accumulators=accumulators,
                    n_half=n_half,
                    smem_fc1_output_buffer=smem_fc1_output_buffer,
                    smem_fc1_amax=smem_fc1_amax,
                    tma_atom_fc1_output=tma_atom_fc1_output,
                    sched_ext=sched_ext,
                    gmem_fc1_output=gmem_fc1_output,
                    gmem_fc1_output_sf=gmem_fc1_output_sf,
                    gmem_topk_scores=gmem_topk_scores,
                    local_warp_idx=local_warp_idx,
                    tidx=tidx,
                    _iket_active=_iket_active,
                    fc1_act_weight_dequant_scale=fc1_act_weight_dequant_scale,
                    fc2_act_dequant_scale=fc2_act_dequant_scale,
                    norm_const=norm_const,
                    store_stage_idx=store_stage_idx,
                    gmem_fc1_c=gmem_fc1_c,
                )
            else:
                if cutlass.const_expr(len(self._dual_swapab_widths) == 3):
                    w0, w1, w2 = self._dual_swapab_widths
                    if work_tile_info.valid_tokens_in_cta_tile <= cutlass.Int32(w0):
                        ab_consumer_state = self._run_fc1_dual_swapab_half(
                            w0, work_tile_info, local_warp_idx, sA, sB,
                            accumulators, accum_temp, n_half, ab_pipeline,
                            weight_sf_pipeline, ab_consumer_state,
                            smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                            k_tile_cnt_fc2, _iket_active, tidx,
                            smem_fc1_output_buffer, smem_fc1_amax, sched_ext,
                            gmem_fc1_output_sf, gmem_topk_scores,
                            store_stage_idx, run_dual_swapab_wgmma_task_tile,
                        )
                    elif work_tile_info.valid_tokens_in_cta_tile <= cutlass.Int32(w1):
                        ab_consumer_state = self._run_fc1_dual_swapab_half(
                            w1, work_tile_info, local_warp_idx, sA, sB,
                            accumulators, accum_temp, n_half, ab_pipeline,
                            weight_sf_pipeline, ab_consumer_state,
                            smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                            k_tile_cnt_fc2, _iket_active, tidx,
                            smem_fc1_output_buffer, smem_fc1_amax, sched_ext,
                            gmem_fc1_output_sf, gmem_topk_scores,
                            store_stage_idx, run_dual_swapab_wgmma_task_tile,
                        )
                    else:
                        ab_consumer_state = self._run_fc1_dual_swapab_half(
                            w2, work_tile_info, local_warp_idx, sA, sB,
                            accumulators, accum_temp, n_half, ab_pipeline,
                            weight_sf_pipeline, ab_consumer_state,
                            smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                            k_tile_cnt_fc2, _iket_active, tidx,
                            smem_fc1_output_buffer, smem_fc1_amax, sched_ext,
                            gmem_fc1_output_sf, gmem_topk_scores,
                            store_stage_idx, run_dual_swapab_wgmma_task_tile,
                        )
                elif cutlass.const_expr(len(self._dual_swapab_widths) == 2):
                    w0, w1 = self._dual_swapab_widths
                    if work_tile_info.valid_tokens_in_cta_tile <= cutlass.Int32(w0):
                        ab_consumer_state = self._run_fc1_dual_swapab_half(
                            w0, work_tile_info, local_warp_idx, sA, sB,
                            accumulators, accum_temp, n_half, ab_pipeline,
                            weight_sf_pipeline, ab_consumer_state,
                            smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                            k_tile_cnt_fc2, _iket_active, tidx,
                            smem_fc1_output_buffer, smem_fc1_amax, sched_ext,
                            gmem_fc1_output_sf, gmem_topk_scores,
                            store_stage_idx, run_dual_swapab_wgmma_task_tile,
                        )
                    else:
                        ab_consumer_state = self._run_fc1_dual_swapab_half(
                            w1, work_tile_info, local_warp_idx, sA, sB,
                            accumulators, accum_temp, n_half, ab_pipeline,
                            weight_sf_pipeline, ab_consumer_state,
                            smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                            k_tile_cnt_fc2, _iket_active, tidx,
                            smem_fc1_output_buffer, smem_fc1_amax, sched_ext,
                            gmem_fc1_output_sf, gmem_topk_scores,
                            store_stage_idx, run_dual_swapab_wgmma_task_tile,
                        )
                else:
                    w0 = self._dual_swapab_widths[0]
                    ab_consumer_state = self._run_fc1_dual_swapab_half(
                        w0, work_tile_info, local_warp_idx, sA, sB,
                        accumulators, accum_temp, n_half, ab_pipeline,
                        weight_sf_pipeline, ab_consumer_state,
                        smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                        k_tile_cnt_fc2, _iket_active, tidx,
                        smem_fc1_output_buffer, smem_fc1_amax, sched_ext,
                        gmem_fc1_output_sf, gmem_topk_scores,
                        store_stage_idx, run_dual_swapab_wgmma_task_tile,
                    )
        else:
            if cutlass.const_expr(self._pingpong_order):
                if _iket_active:
                    iket.range_push("pp_nswap_fc1_math_wait")
                math_wg_order_barrier.wait(math_wg_order_state)
                if _iket_active:
                    iket.range_pop()
                    iket.range_push("pp_nswap_fc1_wgmma")
            ab_consumer_state = run_wgmma_task_tile(
                work_tile_info=work_tile_info,
                local_warp_idx=local_warp_idx,
                tiled_mma=tiled_mma,
                tCrA=tCrA,
                tCrB=tCrB,
                accumulators=accumulators,
                accum_temp=accum_temp,
                n_half=n_half,
                ab_pipeline=ab_pipeline,
                weight_sf_pipeline=weight_sf_pipeline,
                ab_consumer_state=ab_consumer_state,
                smem_activation_sf=smem_activation_sf,
                smem_weight_sf=smem_weight_sf,
                k_tile_cnt_fc1=k_tile_cnt_fc1,
                k_tile_cnt_fc2=k_tile_cnt_fc2,
                _iket_active=_iket_active,
                tidx=tidx,
            )
            if cutlass.const_expr(self._pingpong_order):
                if _iket_active:
                    iket.range_pop()
                    iket.range_push("pp_nswap_fc1_math_handoff")
                math_wg_order_state = math_wg_order_barrier.arrive(
                    math_wg_order_state
                )
                if _iket_active:
                    iket.range_pop()
                    iket.range_push("pp_nswap_fc1_epi_wait")
                epi_wg_order_barrier.wait(epi_wg_order_state)
                if _iket_active:
                    iket.range_pop()
            self._run_fc1_epilogue(
                work_tile_info=work_tile_info,
                accumulators=accumulators,
                n_half=n_half,
                smem_fc1_output_buffer=smem_fc1_output_buffer,
                smem_fc1_amax=smem_fc1_amax,
                tma_atom_fc1_output=tma_atom_fc1_output,
                sched_ext=sched_ext,
                gmem_fc1_output=gmem_fc1_output,
                gmem_fc1_output_sf=gmem_fc1_output_sf,
                gmem_topk_scores=gmem_topk_scores,
                local_warp_idx=local_warp_idx,
                tidx=tidx,
                _iket_active=_iket_active,
                fc1_act_weight_dequant_scale=fc1_act_weight_dequant_scale,
                fc2_act_dequant_scale=fc2_act_dequant_scale,
                norm_const=norm_const,
                store_stage_idx=store_stage_idx,
                gmem_fc1_c=gmem_fc1_c,
            )
        return ab_consumer_state, math_wg_order_state, epi_wg_order_state

    @cute.jit
    def _run_fc2_half_tile(
        self,
        work_tile_info,
        local_warp_idx: int,
        tiled_mma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        n_half: cutlass.Constexpr,
        ab_pipeline,
        weight_sf_pipeline,
        ab_consumer_state,
        k_tile_cnt_fc1,
        k_tile_cnt_fc2,
        _iket_active,
        run_wgmma_task_tile: cutlass.Constexpr,
        sched_ext,
        gmem_fc2_output: cute.Tensor,
        smem_fc2_output_buffer: cute.Tensor,
        tma_atom_fc2_output: cute.CopyAtom,
        fc2_store_pipeline,
        smem_activation_sf: cute.Tensor,
        smem_weight_sf: cute.Tensor,
        valid_hidden,
        tidx,
        fc2_act_weight_dequant_scale,
        store_group_idx,
        math_wg_order_barrier,
        math_wg_order_state,
        epi_wg_order_barrier,
        epi_wg_order_state,
        token_comm_args=None,
        sA=None,
        sB=None,
        smem_fc1_output_buffer=None,
        run_dual_swapab_wgmma_task_tile=None,
    ):
        if cutlass.const_expr(
            len(self._dual_swapab_widths) > 0
            and run_dual_swapab_wgmma_task_tile is not None
        ):
            w_max = self._dual_swapab_widths[-1]
            # Place the full M=64 hot path first so dense prefill falls straight
            # through without branching over the narrow-N code blocks.
            if work_tile_info.valid_tokens_in_cta_tile > cutlass.Int32(w_max):
                ab_consumer_state = run_wgmma_task_tile(
                    work_tile_info=work_tile_info,
                    local_warp_idx=local_warp_idx,
                    tiled_mma=tiled_mma,
                    tCrA=tCrA,
                    tCrB=tCrB,
                    accumulators=accumulators,
                    accum_temp=accum_temp,
                    n_half=n_half,
                    ab_pipeline=ab_pipeline,
                    weight_sf_pipeline=weight_sf_pipeline,
                    ab_consumer_state=ab_consumer_state,
                    smem_activation_sf=smem_activation_sf,
                    smem_weight_sf=smem_weight_sf,
                    k_tile_cnt_fc1=k_tile_cnt_fc1,
                    k_tile_cnt_fc2=k_tile_cnt_fc2,
                    _iket_active=_iket_active,
                    tidx=tidx,
                )
                self._run_fc2_epilogue(
                    work_tile_info=work_tile_info,
                    accumulators=accumulators,
                    n_half=n_half,
                    sched_ext=sched_ext,
                    gmem_fc2_output=gmem_fc2_output,
                    smem_fc2_output_buffer=smem_fc2_output_buffer,
                    tma_atom_fc2_output=tma_atom_fc2_output,
                    fc2_store_pipeline=fc2_store_pipeline,
                    valid_hidden=valid_hidden,
                    local_warp_idx=local_warp_idx,
                    tidx=tidx,
                    _iket_active=_iket_active,
                    fc2_act_weight_dequant_scale=fc2_act_weight_dequant_scale,
                    store_group_idx=store_group_idx,
                    token_comm_args=token_comm_args,
                )
            else:
                if cutlass.const_expr(len(self._dual_swapab_widths) == 3):
                    w0, w1, w2 = self._dual_swapab_widths
                    if work_tile_info.valid_tokens_in_cta_tile <= cutlass.Int32(w0):
                        ab_consumer_state = self._run_fc2_dual_swapab_half(
                            w0, work_tile_info, local_warp_idx, sA, sB,
                            accumulators, accum_temp, n_half, ab_pipeline,
                            weight_sf_pipeline, ab_consumer_state,
                            smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                            k_tile_cnt_fc2, _iket_active, tidx, sched_ext,
                            gmem_fc2_output, smem_fc1_output_buffer,
                            valid_hidden, store_group_idx, token_comm_args,
                            run_dual_swapab_wgmma_task_tile,
                        )
                    elif work_tile_info.valid_tokens_in_cta_tile <= cutlass.Int32(w1):
                        ab_consumer_state = self._run_fc2_dual_swapab_half(
                            w1, work_tile_info, local_warp_idx, sA, sB,
                            accumulators, accum_temp, n_half, ab_pipeline,
                            weight_sf_pipeline, ab_consumer_state,
                            smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                            k_tile_cnt_fc2, _iket_active, tidx, sched_ext,
                            gmem_fc2_output, smem_fc1_output_buffer,
                            valid_hidden, store_group_idx, token_comm_args,
                            run_dual_swapab_wgmma_task_tile,
                        )
                    else:
                        ab_consumer_state = self._run_fc2_dual_swapab_half(
                            w2, work_tile_info, local_warp_idx, sA, sB,
                            accumulators, accum_temp, n_half, ab_pipeline,
                            weight_sf_pipeline, ab_consumer_state,
                            smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                            k_tile_cnt_fc2, _iket_active, tidx, sched_ext,
                            gmem_fc2_output, smem_fc1_output_buffer,
                            valid_hidden, store_group_idx, token_comm_args,
                            run_dual_swapab_wgmma_task_tile,
                        )
                elif cutlass.const_expr(len(self._dual_swapab_widths) == 2):
                    w0, w1 = self._dual_swapab_widths
                    if work_tile_info.valid_tokens_in_cta_tile <= cutlass.Int32(w0):
                        ab_consumer_state = self._run_fc2_dual_swapab_half(
                            w0, work_tile_info, local_warp_idx, sA, sB,
                            accumulators, accum_temp, n_half, ab_pipeline,
                            weight_sf_pipeline, ab_consumer_state,
                            smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                            k_tile_cnt_fc2, _iket_active, tidx, sched_ext,
                            gmem_fc2_output, smem_fc1_output_buffer,
                            valid_hidden, store_group_idx, token_comm_args,
                            run_dual_swapab_wgmma_task_tile,
                        )
                    else:
                        ab_consumer_state = self._run_fc2_dual_swapab_half(
                            w1, work_tile_info, local_warp_idx, sA, sB,
                            accumulators, accum_temp, n_half, ab_pipeline,
                            weight_sf_pipeline, ab_consumer_state,
                            smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                            k_tile_cnt_fc2, _iket_active, tidx, sched_ext,
                            gmem_fc2_output, smem_fc1_output_buffer,
                            valid_hidden, store_group_idx, token_comm_args,
                            run_dual_swapab_wgmma_task_tile,
                        )
                else:
                    w0 = self._dual_swapab_widths[0]
                    ab_consumer_state = self._run_fc2_dual_swapab_half(
                        w0, work_tile_info, local_warp_idx, sA, sB,
                        accumulators, accum_temp, n_half, ab_pipeline,
                        weight_sf_pipeline, ab_consumer_state,
                        smem_activation_sf, smem_weight_sf, k_tile_cnt_fc1,
                        k_tile_cnt_fc2, _iket_active, tidx, sched_ext,
                        gmem_fc2_output, smem_fc1_output_buffer,
                        valid_hidden, store_group_idx, token_comm_args,
                        run_dual_swapab_wgmma_task_tile,
                    )
        else:
            if cutlass.const_expr(self._pingpong_order):
                if _iket_active:
                    iket.range_push("pp_nswap_fc2_math_wait")
                math_wg_order_barrier.wait(math_wg_order_state)
                if _iket_active:
                    iket.range_pop()
                    iket.range_push("pp_nswap_fc2_wgmma")
            ab_consumer_state = run_wgmma_task_tile(
                work_tile_info=work_tile_info,
                local_warp_idx=local_warp_idx,
                tiled_mma=tiled_mma,
                tCrA=tCrA,
                tCrB=tCrB,
                accumulators=accumulators,
                accum_temp=accum_temp,
                n_half=n_half,
                ab_pipeline=ab_pipeline,
                weight_sf_pipeline=weight_sf_pipeline,
                ab_consumer_state=ab_consumer_state,
                smem_activation_sf=smem_activation_sf,
                smem_weight_sf=smem_weight_sf,
                k_tile_cnt_fc1=k_tile_cnt_fc1,
                k_tile_cnt_fc2=k_tile_cnt_fc2,
                _iket_active=_iket_active,
                tidx=tidx,
            )
            if cutlass.const_expr(self._pingpong_order):
                if _iket_active:
                    iket.range_pop()
                    iket.range_push("pp_nswap_fc2_math_handoff")
                math_wg_order_state = math_wg_order_barrier.arrive(
                    math_wg_order_state
                )
                if _iket_active:
                    iket.range_pop()
                    iket.range_push("pp_nswap_fc2_epi_wait")
                epi_wg_order_barrier.wait(epi_wg_order_state)
                if _iket_active:
                    iket.range_pop()
            self._run_fc2_epilogue(
                work_tile_info=work_tile_info,
                accumulators=accumulators,
                n_half=n_half,
                sched_ext=sched_ext,
                gmem_fc2_output=gmem_fc2_output,
                smem_fc2_output_buffer=smem_fc2_output_buffer,
                tma_atom_fc2_output=tma_atom_fc2_output,
                fc2_store_pipeline=fc2_store_pipeline,
                valid_hidden=valid_hidden,
                local_warp_idx=local_warp_idx,
                tidx=tidx,
                _iket_active=_iket_active,
                fc2_act_weight_dequant_scale=fc2_act_weight_dequant_scale,
                store_group_idx=store_group_idx,
                token_comm_args=token_comm_args,
            )
        return ab_consumer_state, math_wg_order_state, epi_wg_order_state

    @cute.jit
    def _fc1_offload_serve_slot(
        self,
        sC: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        gmem_fc1_output: cute.Tensor,
        fc1_offload_mbox: cute.Tensor,
        slot,
    ):
        """Serve one full mailbox slot; returns 1 for a WG sentinel."""
        base = slot * cutlass.Int32(5)
        valid_tokens = cutlass.Int32(fc1_offload_mbox[base + 3])
        is_sentinel = cutlass.Int32(0)
        if valid_tokens == cutlass.Int32(-1):
            is_sentinel = cutlass.Int32(1)
        else:
            token_off = cutlass.Int32(fc1_offload_mbox[base + 0])
            tile_m_idx = cutlass.Int32(fc1_offload_mbox[base + 1])
            n_tile = cutlass.Int32(fc1_offload_mbox[base + 2])
            flag_addr = Int64(fc1_offload_mbox[base + 4])
            real_fc1_output = cute.domain_offset(
                (token_off, 0, 0), gmem_fc1_output
            )
            g_view = cute.local_tile(
                real_fc1_output,
                (self._cta_tile_m, Fc1EpilogueStoreTileN, 1),
                (tile_m_idx, n_tile, 0),
            )
            tma_store_fc1_output(
                sC,
                slot,
                tma_atom_fc1_output,
                g_view,
                valid_tokens,
            )
            cute.arch.cp_async_bulk_commit_group()
            # Full completion (writes landed), NOT .read: the release
            # below publishes data visibility.
            cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.sync_warp()
            if flag_addr != Int64(0):
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    flag_ptr = cute.make_ptr(
                        cutlass.Int32,
                        flag_addr,
                        _OffloadAddressSpace.gmem,
                        assumed_align=4,
                    )
                    red_add_release_gpu_s32(flag_ptr, cutlass.Int32(1))
        return is_sentinel

    @cute.jit
    def fc1_store_offload_server(
        self,
        sC: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        gmem_fc1_output: cute.Tensor,
        fc1_offload_full_mbar_ptr,
        fc1_offload_empty_mbar_ptr,
        fc1_offload_mbox,
        *,
        num_slots: cutlass.Constexpr,
        num_wgs: cutlass.Constexpr,
    ) -> None:
        """Empty-warp FC1 store server.

        Polls every mailbox slot (one pair of full/empty mbarriers per
        physical smem stage); on a full slot it rebuilds the destination
        view from the mailbox scalars, issues the TMA store, waits FULL
        bulk completion (non-``.read`` -- the canonical form before a
        visibility publish), release-adds the tile's fc1_done counter,
        and frees the slot.  Exits after one ``valid_tokens == -1``
        sentinel per epilogue warpgroup.
        """
        # One FIFO per epilogue WG: WG w owns slots
        # [w*stages, (w+1)*stages) and fills them in ring order, so
        # per-FIFO in-order service preserves each WG's store order.
        # 1 WG: block-wait the single expected slot (cheapest).
        # 2 WGs: poll both FIFO heads (blocking on one would starve the
        # other); nanosleep backoff when neither head is ready.
        stages: cutlass.Constexpr[int] = num_slots // num_wgs
        done_wgs = cutlass.Int32(0)
        phases = cutlass.Int32(0)
        if cutlass.const_expr(num_wgs == 1):
            slot = cutlass.Int32(0)
            while done_wgs < cutlass.Int32(num_wgs):
                cute.arch.mbarrier_wait(
                    fc1_offload_full_mbar_ptr + slot,
                    (phases >> slot) & cutlass.Int32(1),
                )
                done_wgs = done_wgs + self._fc1_offload_serve_slot(
                    sC,
                    tma_atom_fc1_output,
                    gmem_fc1_output,
                    fc1_offload_mbox,
                    slot,
                )
                phases = phases ^ (cutlass.Int32(1) << slot)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(
                        fc1_offload_empty_mbar_ptr + slot
                    )
                cute.arch.sync_warp()
                slot = (slot + cutlass.Int32(1)) % cutlass.Int32(num_slots)
        else:
            head0 = cutlass.Int32(0)
            head1 = cutlass.Int32(0)
            while done_wgs < cutlass.Int32(num_wgs):
                served = cutlass.Int32(0)
                ready0 = cute.arch.mbarrier_try_wait(
                    fc1_offload_full_mbar_ptr + head0,
                    (phases >> head0) & cutlass.Int32(1),
                )
                if ready0:
                    done_wgs = done_wgs + self._fc1_offload_serve_slot(
                        sC,
                        tma_atom_fc1_output,
                        gmem_fc1_output,
                        fc1_offload_mbox,
                        head0,
                    )
                    phases = phases ^ (cutlass.Int32(1) << head0)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(
                            fc1_offload_empty_mbar_ptr + head0
                        )
                    cute.arch.sync_warp()
                    head0 = (head0 + cutlass.Int32(1)) % cutlass.Int32(
                        stages
                    )
                    served = cutlass.Int32(1)
                slot1 = cutlass.Int32(stages) + head1
                ready1 = cute.arch.mbarrier_try_wait(
                    fc1_offload_full_mbar_ptr + slot1,
                    (phases >> slot1) & cutlass.Int32(1),
                )
                if ready1:
                    done_wgs = done_wgs + self._fc1_offload_serve_slot(
                        sC,
                        tma_atom_fc1_output,
                        gmem_fc1_output,
                        fc1_offload_mbox,
                        slot1,
                    )
                    phases = phases ^ (cutlass.Int32(1) << slot1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(
                            fc1_offload_empty_mbar_ptr + slot1
                        )
                    cute.arch.sync_warp()
                    head1 = (head1 + cutlass.Int32(1)) % cutlass.Int32(
                        stages
                    )
                    served = cutlass.Int32(1)
                if served == cutlass.Int32(0):
                    _offload_nanosleep(200)

    @cute.jit
    def run(
        self,
        sched_consumer,
        sched_ext,
        smem_fc1_output_buffer: cute.Tensor,
        smem_fc1_amax: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        smem_fc2_output_buffer: cute.Tensor,
        tma_atom_fc2_output: cute.CopyAtom,
        gmem_fc1_output: cute.Tensor,
        gmem_fc1_output_sf: cute.Tensor,
        smem_activation_sf: cute.Tensor,
        smem_weight_sf: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        gmem_fc2_output: cute.Tensor,
        valid_hidden,
        gmem_fc1_done_counter: cute.Tensor,
        local_warp_idx: int,
        tidx,
        fc1_activation_dequant_scale: cute.Tensor,
        fc1_weight_dequant_scale: cute.Tensor,
        fc2_activation_dequant_scale: cute.Tensor,
        fc2_weight_dequant_scale: cute.Tensor,
        norm_const,
        tiled_mma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        run_wgmma_task_tile: cutlass.Constexpr,
        ab_pipeline,
        weight_sf_pipeline,
        ab_consumer_state,
        k_tile_cnt_fc1,
        k_tile_cnt_fc2,
        _iket_active,
        n_half,
        warpgroup_idx,
        math_wg_order_barrier,
        epi_wg_order_barrier,
        fc1_offload_full_mbar_ptr=None,
        fc1_offload_empty_mbar_ptr=None,
        fc1_offload_mbox=None,
        token_comm_args=None,
        gmem_fc1_c=None,
        sA=None,
        sB=None,
        run_dual_swapab_wgmma_task_tile=None,
    ) -> None:
        """
        Run the full FP8 fc1+fc2 fused MMA+epilogue task-tile loop.

        ``token_comm_args`` (MegaMoE path) is forwarded to the fc2 task tile so
        the fc2 STG is routed to the source rank's combine output.
        """
        task_tile_boundary_bar = pipeline.NamedBarrier(
            barrier_id=(
                self._epilog_sync_bar_id + warpgroup_idx
                if cutlass.const_expr(self._pingpong)
                else self._epilog_sync_bar_id
            ),
            num_threads=(
                EpiWarpCount * WarpThreadCount
                if cutlass.const_expr(self._pingpong)
                else WarpThreadCount * len(self._epilogue_warp_ids)
            ),
        )
        fc1_store_pipeline = pipeline.PipelineTmaStore.create(
            num_stages=self._fc1_store_pipeline_stages,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, EpiWarpCount * WarpThreadCount,
            ),
        )
        fc2_store_pipeline = pipeline.PipelineTmaStore.create(
            num_stages=self._fc2_store_pipeline_stages,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, EpiWarpCount * WarpThreadCount,
            ),
        )

        if _iket_active:
            iket.range_push("nswap_sched_consume_initial")
        if cutlass.const_expr(self._pingpong):
            (
                sched_consumer,
                work_tile_info,
                ab_consumer_state,
            ) = consume_initial_pingpong_work(
                sched_consumer,
                warpgroup_idx,
                ab_consumer_state,
                k_tile_cnt_fc1,
                k_tile_cnt_fc2,
            )
        else:
            work_tile_info = sched_consumer.consume_work()
        if _iket_active:
            iket.range_pop()

        flag_tracker = GpuReleaseFlagBatchTracker(
            flag_addr=Int64(0),
            cumulated_flags=cutlass.Int32(0),
            phase=cutlass.Int32(work_tile_info.phase),
            tid=tidx % (
                EpiWarpCount * WarpThreadCount
                if self._pingpong
                else len(self._epilogue_warp_ids) * WarpThreadCount
            ),
        )
        fc1_store_stage_idx = cutlass.Int32(0)
        # Offload: ring depth is the WG's full smem share, and each thread
        # tracks one empty-mbar parity bit per local slot.
        fc1_ring_mod: cutlass.Constexpr = (
            self._store_buffer_stages
            if self._fc1_store_offload
            else self._fc1_store_pipeline_stages
        )
        fc1_offload_empty_phase = cutlass.Int32(0)
        fc1_offload_outstanding = cutlass.Int32(0)
        pending_fc1_flag_addr = Int64(0)
        if cutlass.const_expr(self._pingpong):
            math_wg_order_state = math_wg_order_barrier.state.clone()
            epi_wg_order_state = epi_wg_order_barrier.state.clone()
        else:
            math_wg_order_state = ab_consumer_state.clone()
            epi_wg_order_state = ab_consumer_state.clone()
        seg1_signaled = cutlass.Int32(0)

        while work_tile_info.is_valid_tile:
            if cutlass.const_expr(self._seg1_done_signals > 0):
                # Tiles arrive in schedule order: before the first tile of
                # signal level L, every tile of a lower level is done.
                level = work_tile_info.segment_level
                if level > seg1_signaled:
                    self._signal_seg1_done(token_comm_args, seg1_signaled, level)
                    seg1_signaled = level
            # Outer task-tile range, emitted by local warp 0 of each epilogue
            # warpgroup. It starts
            # before expert-scale setup and contains the representative WGMMA
            # child range plus that warp's representative epilogue child
            # ranges. FC1 also includes final TMA STG issue; async drain,
            # task-boundary synchronization, and next-tile scheduling follow
            # after the matching pop below.
            if _iket_active:
                if work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1):
                    if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                        iket.range_push("nswap_fc1_task_bw")
                    else:
                        iket.range_push("nswap_fc1_task_pt")
                else:
                    if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                        iket.range_push("nswap_fc2_task_bw")
                    else:
                        iket.range_push("nswap_fc2_task_pt")

            expert_idx = work_tile_info.expert_idx
            if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                fc1_act_weight_dequant_scale = Float32(1.0)
                fc2_act_dequant_scale = Float32(1.0)
                fc2_act_weight_dequant_scale = Float32(1.0)
            else:
                fc1_act_weight_dequant_scale = (
                    Float32(fc1_activation_dequant_scale[0])
                    * Float32(fc1_weight_dequant_scale[expert_idx])
                )
                fc2_act_dequant_scale = Float32(
                    fc2_activation_dequant_scale[0]
                )
                fc2_act_weight_dequant_scale = (
                    fc2_act_dequant_scale
                    * Float32(fc2_weight_dequant_scale[expert_idx])
                )

            if work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1):
                fc1_physical_store_stage = (
                    cutlass.Int32(warpgroup_idx * self._store_buffer_stages)
                    + fc1_store_stage_idx
                )
                if cutlass.const_expr(self._fc1_store_offload):
                    # Producer acquire: wait only when this slot still has a
                    # handed-off message the server hasn't freed.
                    if (
                        (fc1_offload_outstanding >> fc1_store_stage_idx)
                        & cutlass.Int32(1)
                    ) != cutlass.Int32(0):
                        cute.arch.mbarrier_wait(
                            fc1_offload_empty_mbar_ptr
                            + fc1_physical_store_stage,
                            (fc1_offload_empty_phase >> fc1_store_stage_idx)
                            & cutlass.Int32(1),
                        )
                        fc1_offload_empty_phase = fc1_offload_empty_phase ^ (
                            cutlass.Int32(1) << fc1_store_stage_idx
                        )
                        fc1_offload_outstanding = (
                            fc1_offload_outstanding
                            & ~(cutlass.Int32(1) << fc1_store_stage_idx)
                        )
                if n_half == cutlass.Int32(0):
                    (
                        ab_consumer_state,
                        math_wg_order_state,
                        epi_wg_order_state,
                    ) = self._run_fc1_half_tile(
                        work_tile_info=work_tile_info,
                        local_warp_idx=local_warp_idx,
                        tiled_mma=tiled_mma,
                        tCrA=tCrA,
                        tCrB=tCrB,
                        accumulators=accumulators,
                        accum_temp=accum_temp,
                        n_half=0,
                        ab_pipeline=ab_pipeline,
                        weight_sf_pipeline=weight_sf_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt_fc1=k_tile_cnt_fc1,
                        k_tile_cnt_fc2=k_tile_cnt_fc2,
                        _iket_active=_iket_active,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        smem_fc1_amax=smem_fc1_amax,
                        tma_atom_fc1_output=tma_atom_fc1_output,
                        sched_ext=sched_ext,
                        gmem_fc1_output=gmem_fc1_output,
                        gmem_fc1_output_sf=gmem_fc1_output_sf,
                        smem_activation_sf=smem_activation_sf,
                        smem_weight_sf=smem_weight_sf,
                        gmem_topk_scores=gmem_topk_scores,
                        tidx=tidx,
                        fc1_act_weight_dequant_scale=fc1_act_weight_dequant_scale,
                        fc2_act_dequant_scale=fc2_act_dequant_scale,
                        norm_const=norm_const,
                        run_wgmma_task_tile=run_wgmma_task_tile,
                        store_stage_idx=fc1_physical_store_stage,
                        math_wg_order_barrier=math_wg_order_barrier,
                        math_wg_order_state=math_wg_order_state,
                        epi_wg_order_barrier=epi_wg_order_barrier,
                        epi_wg_order_state=epi_wg_order_state,
                        gmem_fc1_c=gmem_fc1_c,
                        sA=sA,
                        sB=sB,
                        run_dual_swapab_wgmma_task_tile=run_dual_swapab_wgmma_task_tile,
                    )
                    self._store_fc1_task_tile(
                        work_tile_info=work_tile_info,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        tma_atom_fc1_output=tma_atom_fc1_output,
                        fc1_store_pipeline=fc1_store_pipeline,
                        sched_ext=sched_ext,
                        gmem_fc1_output=gmem_fc1_output,
                        local_warp_idx=local_warp_idx,
                        n_half=0,
                        store_group_idx=warpgroup_idx,
                        store_stage_idx=fc1_physical_store_stage,
                        _iket_active=_iket_active,
                        gmem_fc1_done_counter=gmem_fc1_done_counter,
                        fc1_offload_full_mbar_ptr=fc1_offload_full_mbar_ptr,
                        fc1_offload_mbox=fc1_offload_mbox,
                    )
                else:
                    (
                        ab_consumer_state,
                        math_wg_order_state,
                        epi_wg_order_state,
                    ) = self._run_fc1_half_tile(
                        work_tile_info=work_tile_info,
                        local_warp_idx=local_warp_idx,
                        tiled_mma=tiled_mma,
                        tCrA=tCrA,
                        tCrB=tCrB,
                        accumulators=accumulators,
                        accum_temp=accum_temp,
                        n_half=1,
                        ab_pipeline=ab_pipeline,
                        weight_sf_pipeline=weight_sf_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt_fc1=k_tile_cnt_fc1,
                        k_tile_cnt_fc2=k_tile_cnt_fc2,
                        _iket_active=_iket_active,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        smem_fc1_amax=smem_fc1_amax,
                        tma_atom_fc1_output=tma_atom_fc1_output,
                        sched_ext=sched_ext,
                        gmem_fc1_output=gmem_fc1_output,
                        gmem_fc1_output_sf=gmem_fc1_output_sf,
                        smem_activation_sf=smem_activation_sf,
                        smem_weight_sf=smem_weight_sf,
                        gmem_topk_scores=gmem_topk_scores,
                        tidx=tidx,
                        fc1_act_weight_dequant_scale=fc1_act_weight_dequant_scale,
                        fc2_act_dequant_scale=fc2_act_dequant_scale,
                        norm_const=norm_const,
                        run_wgmma_task_tile=run_wgmma_task_tile,
                        store_stage_idx=fc1_physical_store_stage,
                        math_wg_order_barrier=math_wg_order_barrier,
                        math_wg_order_state=math_wg_order_state,
                        epi_wg_order_barrier=epi_wg_order_barrier,
                        epi_wg_order_state=epi_wg_order_state,
                        gmem_fc1_c=gmem_fc1_c,
                        sA=sA,
                        sB=sB,
                        run_dual_swapab_wgmma_task_tile=run_dual_swapab_wgmma_task_tile,
                    )
                    self._store_fc1_task_tile(
                        work_tile_info=work_tile_info,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        tma_atom_fc1_output=tma_atom_fc1_output,
                        fc1_store_pipeline=fc1_store_pipeline,
                        sched_ext=sched_ext,
                        gmem_fc1_output=gmem_fc1_output,
                        local_warp_idx=local_warp_idx,
                        n_half=1,
                        store_group_idx=warpgroup_idx,
                        store_stage_idx=fc1_physical_store_stage,
                        _iket_active=_iket_active,
                        gmem_fc1_done_counter=gmem_fc1_done_counter,
                        fc1_offload_full_mbar_ptr=fc1_offload_full_mbar_ptr,
                        fc1_offload_mbox=fc1_offload_mbox,
                    )
                if cutlass.const_expr(self._fc1_store_offload):
                    fc1_offload_outstanding = fc1_offload_outstanding | (
                        cutlass.Int32(1) << fc1_store_stage_idx
                    )
                if cutlass.const_expr(
                    self._early_fc1_pub and not self._fc1_store_offload
                ):
                    # Store (1-stage acquire) has landed; publish now,
                    # ahead of consume_next and the boundary barrier.
                    cute.arch.fence_acq_rel_gpu()
                    if local_warp_idx == cutlass.Int32(0):
                        if cute.arch.lane_idx() == cutlass.Int32(0):
                            early_slot = (
                                cutlass.Int32(self._cluster_m)
                                * work_tile_info.cumulative_token_block_count
                                + work_tile_info.tile_m_idx
                            )
                            early_ptr = (
                                gmem_fc1_done_counter.iterator + early_slot
                            )
                            red_add_release_gpu_s32(
                                early_ptr, cutlass.Int32(1)
                            )
                fc1_store_stage_idx = (
                    fc1_store_stage_idx + cutlass.Int32(1)
                ) % cutlass.Int32(fc1_ring_mod)
            else:
                if n_half == cutlass.Int32(0):
                    (
                        ab_consumer_state,
                        math_wg_order_state,
                        epi_wg_order_state,
                    ) = self._run_fc2_half_tile(
                        work_tile_info=work_tile_info,
                        local_warp_idx=local_warp_idx,
                        tiled_mma=tiled_mma,
                        tCrA=tCrA,
                        tCrB=tCrB,
                        accumulators=accumulators,
                        accum_temp=accum_temp,
                        n_half=0,
                        ab_pipeline=ab_pipeline,
                        weight_sf_pipeline=weight_sf_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt_fc1=k_tile_cnt_fc1,
                        k_tile_cnt_fc2=k_tile_cnt_fc2,
                        _iket_active=_iket_active,
                        sched_ext=sched_ext,
                        gmem_fc2_output=gmem_fc2_output,
                        smem_fc2_output_buffer=smem_fc2_output_buffer,
                        tma_atom_fc2_output=tma_atom_fc2_output,
                        fc2_store_pipeline=fc2_store_pipeline,
                        smem_activation_sf=smem_activation_sf,
                        smem_weight_sf=smem_weight_sf,
                        valid_hidden=valid_hidden,
                        tidx=tidx,
                        run_wgmma_task_tile=run_wgmma_task_tile,
                        fc2_act_weight_dequant_scale=(
                            fc2_act_weight_dequant_scale
                        ),
                        store_group_idx=warpgroup_idx,
                        math_wg_order_barrier=math_wg_order_barrier,
                        math_wg_order_state=math_wg_order_state,
                        epi_wg_order_barrier=epi_wg_order_barrier,
                        epi_wg_order_state=epi_wg_order_state,
                        token_comm_args=token_comm_args,
                        sA=sA,
                        sB=sB,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        run_dual_swapab_wgmma_task_tile=run_dual_swapab_wgmma_task_tile,
                    )
                else:
                    (
                        ab_consumer_state,
                        math_wg_order_state,
                        epi_wg_order_state,
                    ) = self._run_fc2_half_tile(
                        work_tile_info=work_tile_info,
                        local_warp_idx=local_warp_idx,
                        tiled_mma=tiled_mma,
                        tCrA=tCrA,
                        tCrB=tCrB,
                        accumulators=accumulators,
                        accum_temp=accum_temp,
                        n_half=1,
                        ab_pipeline=ab_pipeline,
                        weight_sf_pipeline=weight_sf_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt_fc1=k_tile_cnt_fc1,
                        k_tile_cnt_fc2=k_tile_cnt_fc2,
                        _iket_active=_iket_active,
                        sched_ext=sched_ext,
                        gmem_fc2_output=gmem_fc2_output,
                        smem_fc2_output_buffer=smem_fc2_output_buffer,
                        tma_atom_fc2_output=tma_atom_fc2_output,
                        fc2_store_pipeline=fc2_store_pipeline,
                        smem_activation_sf=smem_activation_sf,
                        smem_weight_sf=smem_weight_sf,
                        valid_hidden=valid_hidden,
                        tidx=tidx,
                        run_wgmma_task_tile=run_wgmma_task_tile,
                        fc2_act_weight_dequant_scale=(
                            fc2_act_weight_dequant_scale
                        ),
                        store_group_idx=warpgroup_idx,
                        math_wg_order_barrier=math_wg_order_barrier,
                        math_wg_order_state=math_wg_order_state,
                        epi_wg_order_barrier=epi_wg_order_barrier,
                        epi_wg_order_state=epi_wg_order_state,
                        token_comm_args=token_comm_args,
                        sA=sA,
                        sB=sB,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        run_dual_swapab_wgmma_task_tile=run_dual_swapab_wgmma_task_tile,
                    )
            # Matches the selected nswap_fc1/fc2_task_* range above.
            if _iket_active:
                iket.range_pop()

            cur_was_linear1 = work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
            # Hopper clusters use independent WGMMA CTAs. Keep one FC1-done
            # slot per CTA token tile so FC2 only waits for its matching FC1
            # workspace rows, rather than an unrelated peer CTA in the cluster.
            cur_fc1_counter_slot = (
                cutlass.Int32(self._cluster_m)
                * work_tile_info.cumulative_token_block_count
                + work_tile_info.tile_m_idx
            )
            cur_fc1_flag_addr = (
                gmem_fc1_done_counter.iterator + cur_fc1_counter_slot
            ).toint()
            cur_fc2_expert_idx = work_tile_info.expert_idx

            if cutlass.const_expr(self._pingpong_order):
                # Match CUTLASS ping-pong ordering: retire this task's async
                # stores and hand epilogue ownership to the peer WG before
                # waiting for the descriptor two scheduler positions ahead.
                if _iket_active:
                    if cur_was_linear1:
                        iket.range_push("pp_nswap_fc1_retire_handoff")
                    else:
                        iket.range_push("pp_nswap_fc2_retire_handoff")
                if cur_was_linear1:
                    if local_warp_idx == cutlass.Int32(0):
                        fc1_store_pipeline.producer_tail()
                    cute.arch.fence_acq_rel_gpu()
                    if cutlass.const_expr(not self._early_fc1_pub):
                        flag_tracker = flag_tracker.accumulate(
                            work_tile_info.phase,
                            1,
                            cur_fc1_flag_addr,
                        )
                else:
                    if cutlass.const_expr(self._use_fc2_tma_store):
                        if local_warp_idx == cutlass.Int32(0):
                            if cutlass.const_expr(self._token_back_by_dispatch):
                                # Ready publication requires GMEM writes, not
                                # just the SMEM reads waited on by producer_tail.
                                cute.arch.cp_async_bulk_wait_group(0)
                            else:
                                fc2_store_pipeline.producer_tail()
                    if cutlass.const_expr(self._token_back_by_dispatch):
                        # Join this WG's issuing warp before publishing ready.
                        task_tile_boundary_bar.arrive_and_wait()
                        cute.arch.fence_acq_rel_gpu()
                        fc2_flag_addr = (
                            token_comm_args.fc2_done_counter.iterator
                            + cur_fc2_expert_idx
                        ).toint()
                    else:
                        fc2_flag_addr = Int64(0)
                    flag_tracker = flag_tracker.accumulate(
                        work_tile_info.phase,
                        1,
                        fc2_flag_addr,
                        not self._token_back_by_dispatch,
                    )
                epi_wg_order_state = epi_wg_order_barrier.arrive(
                    epi_wg_order_state
                )
                if _iket_active:
                    iket.range_pop()

            if _iket_active:
                iket.range_push("nswap_sched_consume_next")
            if cutlass.const_expr(self._pingpong):
                (
                    sched_consumer,
                    work_tile_info,
                    ab_consumer_state,
                ) = consume_next_pingpong_work(
                    sched_consumer,
                    ab_consumer_state,
                    k_tile_cnt_fc1,
                    k_tile_cnt_fc2,
                )
            else:
                work_tile_info = sched_consumer.consume_work()
            if _iket_active:
                iket.range_pop()

            # The acquire paired with this task's commit has retired the
            # previous FC1 store group in steady state. Drain the current group
            # only at an FC1 phase boundary or kernel tail; otherwise retain it
            # in flight while the next task computes into the other ring stage.
            drain_fc1_store = cutlass.Boolean(0)
            if cur_was_linear1 and cutlass.const_expr(
                not self._pingpong_order
            ):
                drain_fc1_store = (
                    not work_tile_info.is_valid_tile
                    or work_tile_info.phase
                    != cutlass.Int32(BlockPhase.Linear1)
                )
                if drain_fc1_store:
                    if _iket_active:
                        iket.range_push("nswap_fc1_store_drain")
                    if local_warp_idx == cutlass.Int32(0):
                        fc1_store_pipeline.producer_tail()
                    if cutlass.const_expr(self._fc1_store_offload):
                        # FC2 shares these physical slots when it TMA-stores
                        # (reuse token-back): retire every pending fc1
                        # handoff before the phase hands the ring to FC2.
                        for _ds in cutlass.range_constexpr(
                            self._store_buffer_stages
                        ):
                            if (
                                (fc1_offload_outstanding >> cutlass.Int32(_ds))
                                & cutlass.Int32(1)
                            ) != cutlass.Int32(0):
                                cute.arch.mbarrier_wait(
                                    fc1_offload_empty_mbar_ptr
                                    + cutlass.Int32(
                                        warpgroup_idx
                                        * self._store_buffer_stages
                                    )
                                    + cutlass.Int32(_ds),
                                    (fc1_offload_empty_phase >> cutlass.Int32(_ds))
                                    & cutlass.Int32(1),
                                )
                                fc1_offload_empty_phase = (
                                    fc1_offload_empty_phase
                                    ^ (cutlass.Int32(1) << cutlass.Int32(_ds))
                                )
                                fc1_offload_outstanding = (
                                    fc1_offload_outstanding
                                    & ~(cutlass.Int32(1) << cutlass.Int32(_ds))
                                )
                    if _iket_active:
                        iket.range_pop()

                # The done counter uses release semantics after every WG has
                # crossed the task boundary below. This fence makes the retired
                # TMA store group visible to the FC2 acquire-side polling path.
                cute.arch.fence_acq_rel_gpu()

            # A token-back completion flag or a phase change makes the FC2
            # output externally visible. Drain the final store group before
            # the CTA-wide task boundary; steady-state FC2 tasks retain one
            # group in flight so the next R2S can overlap its S2G.
            if cutlass.const_expr(self._use_fc2_tma_store):
                if (
                    not cur_was_linear1
                    and cutlass.const_expr(not self._pingpong_order)
                ):
                    drain_fc2_store = (
                        not work_tile_info.is_valid_tile
                        or work_tile_info.phase
                        == cutlass.Int32(BlockPhase.Linear1)
                    )
                    if cutlass.const_expr(self._token_back_by_dispatch):
                        drain_fc2_store = cutlass.Boolean(1)
                    if drain_fc2_store:
                        if local_warp_idx == cutlass.Int32(0):
                            if cutlass.const_expr(self._token_back_by_dispatch):
                                # The task barrier below joins all store issuers
                                # before the leader publishes FC2 completion.
                                cute.arch.cp_async_bulk_wait_group(0)
                            else:
                                fc2_store_pipeline.producer_tail()

            if _iket_active:
                iket.range_push("nswap_task_boundary_barrier")
            if cutlass.const_expr(not self._pingpong):
                task_tile_boundary_bar.arrive_and_wait()
            if _iket_active:
                iket.range_pop()

            if cur_was_linear1 and cutlass.const_expr(
                not self._pingpong_order
            ):
                if _iket_active:
                    iket.range_push("nswap_fc1_done_flag_accumulate")
                if cutlass.const_expr(
                    self._fc1_store_offload or self._early_fc1_pub
                ):
                    # Offload: the store server publishes fc1_done.
                    # Early-pub probe: already published after the store.
                    pass
                elif cutlass.const_expr(self._fc1_store_pipeline_stages == 1):
                    # A one-stage acquire waits for the current store, matching
                    # the original synchronous done-publication behavior.
                    flag_tracker = flag_tracker.accumulate(
                        work_tile_info.phase,
                        self._epi_fc1_batch,
                        cur_fc1_flag_addr,
                    )
                else:
                    # A two-stage acquire retires the previous store group. The
                    # current task is publishable only after an explicit drain;
                    # otherwise carry its address as completion metadata.
                    if pending_fc1_flag_addr != Int64(0):
                        flag_tracker = flag_tracker.accumulate(
                            cutlass.Int32(BlockPhase.Linear1),
                            self._epi_fc1_batch,
                            pending_fc1_flag_addr,
                        )
                    if drain_fc1_store:
                        flag_tracker = flag_tracker.accumulate(
                            work_tile_info.phase,
                            self._epi_fc1_batch,
                            cur_fc1_flag_addr,
                        )
                        pending_fc1_flag_addr = Int64(0)
                    else:
                        pending_fc1_flag_addr = cur_fc1_flag_addr
                if _iket_active:
                    iket.range_pop()
            elif cutlass.const_expr(not self._pingpong_order):
                if cutlass.const_expr(self._token_back_by_dispatch):
                    # Fence before (deferred) counter release: make the fc2
                    # pool-output STG writes device-visible.  The release
                    # atomic in flag_tracker.fire() then signals completion.
                    cute.arch.fence_acq_rel_gpu()
                    fc2_flag_addr = (
                        token_comm_args.fc2_done_counter.iterator + cur_fc2_expert_idx
                    ).toint()
                else:
                    fc2_flag_addr = Int64(0)
                no_fire: cutlass.Constexpr = not self._token_back_by_dispatch
                if _iket_active:
                    iket.range_push("nswap_fc2_done_flag_accumulate")
                flag_tracker = flag_tracker.accumulate(
                    work_tile_info.phase,
                    self._epi_fc2_batch,
                    fc2_flag_addr,
                    no_fire,
                )
                if _iket_active:
                    iket.range_pop()

        if cutlass.const_expr(self._fc1_store_offload):
            # Retire this WG's mailbox: acquire the current slot and send a
            # valid_tokens=-1 sentinel so the server counts one finished WG.
            fc1_sentinel_stage = (
                cutlass.Int32(warpgroup_idx * self._store_buffer_stages)
                + fc1_store_stage_idx
            )
            if (
                (fc1_offload_outstanding >> fc1_store_stage_idx)
                & cutlass.Int32(1)
            ) != cutlass.Int32(0):
                cute.arch.mbarrier_wait(
                    fc1_offload_empty_mbar_ptr + fc1_sentinel_stage,
                    (fc1_offload_empty_phase >> fc1_store_stage_idx)
                    & cutlass.Int32(1),
                )
            if local_warp_idx == cutlass.Int32(0):
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    fc1_offload_mbox[
                        fc1_sentinel_stage * cutlass.Int32(5) + 3
                    ] = Int64(-1)
            cute.arch.mbarrier_arrive(
                fc1_offload_full_mbar_ptr + fc1_sentinel_stage
            )

        if local_warp_idx == cutlass.Int32(0):
            fc1_store_pipeline.producer_tail()
            if cutlass.const_expr(self._use_fc2_tma_store):
                fc2_store_pipeline.producer_tail()

        if _iket_active:
            iket.range_push("nswap_done_flag_fire_tail")
        flag_tracker.fire()
        if _iket_active:
            iket.range_pop()
        if cutlass.const_expr(self._seg1_done_signals > 0):
            # The phases whose later-level tiles never reached this warp.
            if seg1_signaled < cutlass.Int32(self._seg1_done_signals):
                self._signal_seg1_done(
                    token_comm_args,
                    seg1_signaled,
                    cutlass.Int32(self._seg1_done_signals),
                )

    @cute.jit
    def _signal_seg1_done(self, token_comm_args, from_level, to_level):
        """Count this warp as past return phases ``[from_level, to_level)`` in
        ``gin_seg1_done`` after its stores are system-visible.

        ``gin_seg1_done`` keeps one 16-bit count per return phase (phase p in
        bits 16p..16p+15; ``_gin_early_return`` waits on each field), so a
        warp that skips a level still counts in every phase it passed.  With
        at most two phases, ``x + (x >> 1) * 0xFFFF`` sets fields ``[0, x)``.
        """
        cute.arch.fence_acq_rel_sys()
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == cutlass.Int32(0):
            delta = (
                to_level + (to_level >> cutlass.Int32(1)) * cutlass.Int32(0xFFFF)
            ) - (
                from_level + (from_level >> cutlass.Int32(1)) * cutlass.Int32(0xFFFF)
            )
            cute.arch.atomic_add(
                token_comm_args.gin_seg1_done.iterator,
                delta,
                sem="relaxed",
                scope="gpu",
            )

    @cute.jit
    def _store_inline_legacy_h(
        self,
        work_tile_info,
        accumulators,
        n_half: cutlass.Constexpr,
        m_sub: cutlass.Constexpr,
        subtile_idx: cutlass.Constexpr,
        real_fc1_c,
        token_tile_base,
        token_row0,
        token_row1,
        tidx,
        prob0,
        prob1,
    ):
        local_subtile = subtile_idx - n_half * Fc1SubtilesPerHalf
        h = cute.make_rmem_tensor((Fc1SubtileRegs,), cutlass.BFloat16)
        for rep in cutlass.range_constexpr(Fc1GroupsPerSubtile):
            group = local_subtile * Fc1GroupsPerSubtile + rep
            base = m_sub * self._accum_regs_per_m64 + group * 8
            for j in cutlass.range_constexpr(4):
                gate = Float32(cutlass.BFloat16(accumulators[base + j])) * Float32(
                    self.inline_h_beta
                )
                up = Float32(cutlass.BFloat16(accumulators[base + 4 + j])) * Float32(
                    self.inline_h_beta
                )
                if cutlass.const_expr(self.glu_clamp is not None):
                    gate = fmin(gate, self.glu_clamp)
                    up = fmax(fmin(up, self.glu_clamp), -self.glu_clamp)
                sig = cute.arch.rcp_approx(
                    cute.math.exp2(gate * -Log2E, fastmath=True) + Float32(1.0)
                )
                swish = gate * sig
                if cutlass.const_expr(j & 2 == 0):
                    h[rep * 4 + j] = cutlass.BFloat16(swish * up * prob0)
                else:
                    h[rep * 4 + j] = cutlass.BFloat16(swish * up * prob1)
        hu = cute.recast_tensor(h, cutlass.Uint32)
        inter = real_fc1_c.shape[1] // 2
        if cutlass.const_expr(self.inline_h_live_rows > 0):
            # The live H rows follow the full C pool. The C iterator is already
            # offset by this expert's base row, so account for its wider stride.
            expert_base = work_tile_info.cumulative_data_physical_row
            offset = Int64(real_fc1_c.shape[0]) * Int64(real_fc1_c.shape[1]) - Int64(expert_base) * Int64(inter)
            gh = cute.make_tensor(
                real_fc1_c.iterator + offset,
                cute.make_layout((cutlass.Int32(self.inline_h_live_rows) - expert_base, inter), stride=(inter, 1)),
            )
        else:
            gh = cute.make_tensor(
                real_fc1_c.iterator + real_fc1_c.shape[1],
                cute.make_layout(
                    (real_fc1_c.shape[0], inter), stride=(real_fc1_c.stride[0], real_fc1_c.stride[1])
                ),
            )
        lm = tidx % cutlass.Int32(32) % cutlass.Int32(4)
        col = (
            work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n // 2)
            + cutlass.Int32(n_half * Fc1EpilogueStoreTileN + local_subtile * Fc1SubtileN)
            + lm * cutlass.Int32(8)
        )
        for row in cutlass.range_constexpr(2):
            o0, o1, o2, o3 = bfly_transpose4_u32(
                cutlass.Uint32(hu[row]),
                cutlass.Uint32(hu[2 + row]),
                cutlass.Uint32(hu[4 + row]),
                cutlass.Uint32(hu[6 + row]),
                lm & cutlass.Int32(2) != cutlass.Int32(0),
                lm & cutlass.Int32(1) != cutlass.Int32(0),
                2,
                1,
            )
            tr = token_row0
            if cutlass.const_expr(row == 1):
                tr = token_row1
            if tr < work_tile_info.valid_tokens_in_cta_tile and col < cutlass.Int32(inter):
                stg_128b_bf16x8(gh, o0, o1, o2, o3, token_tile_base + tr, col)
