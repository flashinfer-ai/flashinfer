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

from cutlass.cutlass_dsl import Int32, Int64, T, dsl_user_op
from cutlass._mlir.dialects import llvm

from ..comm.flag_batch import GpuReleaseFlagBatchTracker
from ..comm.ptx_helpers import red_add_relaxed_sys_v2_bf16x2
from ..comm.ptx_helpers import red_add_release_gpu_s32
from ..moe_nvfp4_swapab.fc1_fc2_fuse_sched import BlockPhase

from cutlass.cute.typing import Float32
from .epilogue_bf16_common import (
    Fc2OutputDest,
    consume_initial_pingpong_work,
    consume_next_pingpong_work,
    clamp_and_swiglu_sm90,
    tma_store_fc1_output,
    bfly_transpose4_u32,
    stg_128b_bf16x8,
)

# Swap-AB folds each WG's raw M=128 weight-channel slice to 64 BF16 output
# channels stored as one (token_tile_n x 64) tile.  Unlike the non-swap
# epilogue there is no FC2 SMEM staging to share this ring with, so the tile
# keeps its natural width and simply doubles in bytes under BF16.
Fc1EpilogueStoreTileN = 64
SwapABTileMChoices = (128, 256)
# 8 is experimental (wgmma m64n8k16): every n-derived epilogue count (token
# groups n//8, accumulator registers n//2) divides, and the C stage shrinks
# to (8, 64) BF16; AB stage counts are identical to n=16.
SwapABTokenTileNChoices = (8, 16, 32, 64, 128)
WarpThreadCount = 32
EpiWarpCount = 4
Fc2RowSubtileTokens = 16
Fc2RowLineBytes = 128
Fc2RowBankGroupBytes = 16
Fc2RowGroupTokens = 8
Fc2RowGroupRowBytes = 256
Fc2RowStageBusyBit = 1 << 30


@dsl_user_op
def stmatrix_x4_trans_b16(smem_addr, r0, r1, r2, r3, *, loc=None, ip=None) -> None:
    """``stmatrix.x4.trans`` of four 8x8 b16 matrices (all lanes of the warp)."""
    llvm.inline_asm(
        None,
        [
            smem_addr.ir_value(loc=loc, ip=ip),
            r0.ir_value(loc=loc, ip=ip),
            r1.ir_value(loc=loc, ip=ip),
            r2.ir_value(loc=loc, ip=ip),
            r3.ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def opaque_copy_b32(value: Int32, *, loc=None, ip=None) -> Int32:
    """``value`` behind a ``mov`` kept inside the task loop."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [value.ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def lds_stg_128b(smem_addr, gmem_addr, *, loc=None, ip=None) -> None:
    """Copy 16 bytes between 16-byte aligned shared and global addresses."""
    llvm.inline_asm(
        None,
        [
            smem_addr.ir_value(loc=loc, ip=ip),
            gmem_addr.ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 q0, q1, q2, q3;\n"
        "  ld.shared.v4.b32 {q0, q1, q2, q3}, [$0];\n"
        "  st.global.v4.b32 [$1], {q0, q1, q2, q3};\n"
        "}",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )

# =============================================================================
# SwapABBf16GluEpilogue
# =============================================================================


@cute.jit
def transpose_token_group_bf16x8(r_pack: cute.Tensor, lane_group):
    """Redistribute one swap-AB token group so every lane holds 8 consecutive
    output columns of one row.

    ``r_pack[2*v + b]`` is value ``v = 2*m_sub + token_sel`` at column
    ``lane_group + 8*b``.  After two 32-bit butterfly levels (lane xor 16 / 8)
    and a 16-bit exchange (xor 4) the lane holds columns ``[bit0*8, bit0*8+8)``
    of value ``v = 2*bit2 + bit1`` (lane_group bits), low half first, for one
    16-byte store at column ``bit2*64 + local_warp*16 + bit0*8`` of token
    ``token0 + bit1``.  All 32 lanes must execute this."""
    w_u32 = cute.recast_tensor(r_pack, cutlass.Uint32)
    w0 = cutlass.Uint32(w_u32[0])
    w1 = cutlass.Uint32(w_u32[1])
    w2 = cutlass.Uint32(w_u32[2])
    w3 = cutlass.Uint32(w_u32[3])

    lane_group_bit2_set = (lane_group & cutlass.Int32(4)) != cutlass.Int32(0)
    lane_group_bit1_set = (lane_group & cutlass.Int32(2)) != cutlass.Int32(0)
    lane_group_bit0_set = (lane_group & cutlass.Int32(1)) != cutlass.Int32(0)

    # 32-bit levels on lane_group bits 2 / 1 (lane xor 16 / 8): the lane then
    # holds the (b=0, b=1) column pairs of the four lane groups sharing bit 0.
    y0, y1, y2, y3 = bfly_transpose4_u32(
        w0, w1, w2, w3, lane_group_bit2_set, lane_group_bit1_set, 16, 8,
    )

    # 16-bit level on lane_group bit 0 (xor 4): even groups keep the low halves,
    # odd groups the high halves.  prmt selectors (nibble i = source byte of
    # {b,a}): 0x5410 (a.lo,b.lo) 0x7632 (a.hi,b.hi) 0x7610 (a.lo,b.hi)
    # 0x3254 (b.lo,a.hi) 0x3276 (b.hi,a.hi).
    sel_send = (
        cutlass.Uint32(0x5410) if lane_group_bit0_set else cutlass.Uint32(0x7632)
    )
    v0 = cutlass.Uint32(cute.arch.prmt(y0, y1, sel_send))
    v1 = cutlass.Uint32(cute.arch.prmt(y2, y3, sel_send))
    p0 = cute.arch.shuffle_sync_bfly(v0, 4)
    p1 = cute.arch.shuffle_sync_bfly(v1, 4)
    # Word j = (column 2j, 2j+1): even groups (mine, partner), odd (partner, mine).
    sel_a = (
        cutlass.Uint32(0x3254) if lane_group_bit0_set else cutlass.Uint32(0x5410)
    )
    sel_b = (
        cutlass.Uint32(0x3276) if lane_group_bit0_set else cutlass.Uint32(0x7610)
    )
    o0 = cutlass.Uint32(cute.arch.prmt(y0, p0, sel_a))
    o1 = cutlass.Uint32(cute.arch.prmt(y1, p0, sel_b))
    o2 = cutlass.Uint32(cute.arch.prmt(y2, p1, sel_a))
    o3 = cutlass.Uint32(cute.arch.prmt(y3, p1, sel_b))
    return o0, o1, o2, o3


class SwapABBf16GluEpilogue:

    def __init__(
        self,
        *,
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        use_2cta_instrs: bool,
        fc1_output_dtype: Type[cutlass.Numeric],
        fc1_output_layout: utils.LayoutEnum,
        acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
        glu_clamp: Optional[float] = None,
        epilog_sync_bar_id: int = 1,
        fc1_store_sync_bar_id: int = 2,
        epilogue_warp_ids: Tuple[int, ...] = (0, 1, 2, 3),
        static_expert_shape: Optional[Tuple[int, int, int]] = None,
        fc2_in_kernel_topk_reduce: bool = False,
        apply_topk_in_fc1: bool = False,
        token_back_by_dispatch: bool = False,
        fc1_early_done_publish: bool = False,
        fc1_store_offload: bool = False,
        epi_flag_batch: Union[int, Tuple[int, int]] = 1,
        pingpong: bool = False,
        generate_c: bool = False,
    ) -> None:
        self.fc1_output_dtype = fc1_output_dtype
        self.fc1_output_layout = fc1_output_layout
        self.acc_dtype = acc_dtype
        self._epilog_sync_bar_id = epilog_sync_bar_id
        self._fc1_store_sync_bar_id = fc1_store_sync_bar_id
        self._epilogue_warp_ids = epilogue_warp_ids
        # Training forward: also write the raw pre-SwiGLU FC1 accumulator
        # (gate+up) to ``fc1_c``.  All device effects are const_expr-gated.
        self._generate_c = generate_c
        self._pingpong = pingpong
        self._pingpong_order = pingpong
        self._use_2cta_instrs = use_2cta_instrs
        self._cluster_n = cluster_shape_mn[1]

        self._atom_thr_size = 1
        self._raw_cta_tile_m = mma_tiler_mnk[0]
        self._token_tile_n = mma_tiler_mnk[1]
        if len(epilogue_warp_ids) % EpiWarpCount != 0:
            raise ValueError(
                "Swap-AB epilogue warp count must be a multiple of one "
                f"warpgroup ({EpiWarpCount}), got {len(epilogue_warp_ids)}."
            )
        self._epilogue_warpgroup_count = (
            len(epilogue_warp_ids) // EpiWarpCount
        )
        self._wgmma_fragment_count = self._raw_cta_tile_m // 128
        expected_warpgroup_count = (
            2 if self._pingpong else self._wgmma_fragment_count
        )
        if self._epilogue_warpgroup_count != expected_warpgroup_count:
            raise ValueError(
                "Swap-AB epilogue warpgroup count does not match the selected "
                f"scheduling mode; got {self._epilogue_warpgroup_count}, "
                f"expected {expected_warpgroup_count}."
            )
        self._wg_raw_tile_m = 128
        self._wg_output_tile_m = self._wg_raw_tile_m // 2
        self._mma_tiler_k = mma_tiler_mnk[2]
        self._token_group_count = self._token_tile_n // 8
        self._accum_regs_per_m64 = self._token_tile_n // 2 # n // 8 * 4 = n // 2
        self._static_expert_shape = static_expert_shape
        if (
            static_expert_shape is not None
            and static_expert_shape[2]
            % (self._raw_cta_tile_m * cluster_shape_mn[0])
            == 0
        ):
            self._fc2_stg_needs_predicate: bool = False
        else:
            self._fc2_stg_needs_predicate: bool = True

        if self._raw_cta_tile_m not in SwapABTileMChoices:
            raise ValueError(
                "Swap-AB Hopper BF16 epilogue requires CTA tile M in "
                f"{SwapABTileMChoices}, "
                f"got {self._raw_cta_tile_m}."
            )
        if self._wg_raw_tile_m != 128:
            raise ValueError(
                "Each swap-AB epilogue warpgroup must own raw M=128; "
                f"got CTA M={self._raw_cta_tile_m} split across "
                f"{self._epilogue_warpgroup_count} warpgroup(s)."
            )
        if self._token_tile_n not in SwapABTokenTileNChoices:
            raise ValueError(
                "Swap-AB Hopper BF16 epilogue requires token N in "
                f"{SwapABTokenTileNChoices}, got {self._token_tile_n}."
            )
        self._epi_tile = (self._token_tile_n, self._wg_output_tile_m)
        self._subtile_cnt = self._epilogue_warpgroup_count
        self._iket_fc1_epilogue_pt_range = (
            f"swapab_fc1_epi_m{self._token_tile_n}n64_bf16"
        )
        self._iket_fc2_epilogue_range = (
            f"swapab_fc2_epi_m{self._token_tile_n}n128"
        )

        self._fc2_in_kernel_topk_reduce = fc2_in_kernel_topk_reduce
        self._apply_topk_in_fc1 = apply_topk_in_fc1
        self._token_back_by_dispatch = token_back_by_dispatch
        # Early fc1_done publication (non-pp only, gated kernel-side):
        # drain this WG's FC1 bulk stores and release the tile flag right
        # after the tile's store issues, ahead of consume_next / the
        # boundary barrier / the tracker's batch deferral.
        self._early_fc1_pub = fc1_early_done_publish
        # Set by the ctor param; when True the empty warp runs the store
        # server and the epilogue only R2S-stages + hands off (keeps the
        # drain/consume overlap while hoisting publication).
        self._fc1_store_offload = fc1_store_offload
        self._fc2_row_stores = False
        self._fc2_row_group8 = False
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
    def _fc2_row_group_passes(self) -> int:
        if not self._fc2_row_group8:
            return 0
        return self._token_tile_n // Fc2RowGroupTokens

    @property
    def _fc2_row_subtile_passes(self) -> int:
        if self._fc2_row_group8:
            return 0
        return self._token_tile_n // Fc2RowSubtileTokens

    @property
    def subtile_cnt(self) -> int:
        return self._subtile_cnt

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

    # -- FC1 epilogue consuming SM90 WGMMA accumulators --
    @cute.jit
    def _run_fc1_epilogue(
        self,
        work_tile_info,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        smem_fc1_output_buffer: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        local_warp_idx: int,
        tidx,
        _iket_active,
        norm_const,
        storage_group_idx,
        gmem_fc1_c=None,
    ) -> None:
        """Dispatch the FC1 epilogue for one completed WGMMA task tile."""
        self._run_fc1_epilogue_bf16(
            gmem_fc1_c=gmem_fc1_c,
            work_tile_info=work_tile_info,
            accumulators=accumulators,
            n_half=n_half,
            smem_fc1_output_buffer=smem_fc1_output_buffer,
            tma_atom_fc1_output=tma_atom_fc1_output,
            sched_ext=sched_ext,
            gmem_fc1_output=gmem_fc1_output,
            gmem_topk_scores=gmem_topk_scores,
            local_warp_idx=local_warp_idx,
            tidx=tidx,
            _iket_active=_iket_active,
            norm_const=norm_const,
            storage_group_idx=storage_group_idx,
        )


    @cute.jit
    def _store_fc1_pair_swapab(
        self,
        values: cute.Tensor,
        sC_stage: cute.Tensor,
        token0,
        token1,
        local_warp_idx: int,
        lane_group,
    ) -> None:
        r_out = cute.make_rmem_tensor(
            values.layout.shape, self.fc1_output_dtype
        )
        r_out.store(values.load().to(self.fc1_output_dtype))
        for m_sub in cutlass.range_constexpr(2):
            src = m_sub * 2
            output_col = (
                cutlass.Int32(m_sub * 32)
                + cutlass.Int32(local_warp_idx * 8)
                + lane_group
            )
            sC_stage[token0, output_col] = r_out[src + 0]
            sC_stage[token1, output_col] = r_out[src + 1]

    @cute.jit
    def _store_fc1_c_token_group_swapab(
        self,
        r_gate: cute.Tensor,
        r_up: cute.Tensor,
        gmem_fc1_c: cute.Tensor,
        local_warp_idx: int,
        lane_group,
        token0,
        token1,
        c_row_base,
        c_col_base,
        valid_tokens,
        valid_gateup_n,
    ) -> None:
        """Store pre-clamp, pre-SwiGLU, unweighted FC1 output as BF16.

        Preserve the kernel's gate/up-interleaved column order.
        """
        # Pack one gate/up pair per token value in each M64 fragment.
        r_pack = cute.make_rmem_tensor(8, cutlass.BFloat16)
        for token_fragment_value_idx in cutlass.range_constexpr(4):
            r_pack[2 * token_fragment_value_idx] = (
                r_gate[token_fragment_value_idx].to(cutlass.BFloat16)
            )
            r_pack[2 * token_fragment_value_idx + 1] = (
                r_up[token_fragment_value_idx].to(cutlass.BFloat16)
            )
        o0, o1, o2, o3 = transpose_token_group_bf16x8(r_pack, lane_group)

        # Lane-group bits select the M64 fragment, token row, and gate/up block.
        lane_group_bit2 = (lane_group >> cutlass.Int32(2)) & cutlass.Int32(1)
        lane_group_bit1 = (lane_group >> cutlass.Int32(1)) & cutlass.Int32(1)
        lane_group_bit0 = lane_group & cutlass.Int32(1)
        token = token0 + lane_group_bit1
        col = (
            c_col_base
            + lane_group_bit2 * cutlass.Int32(64)
            + cutlass.Int32(local_warp_idx * 16)
            + lane_group_bit0 * cutlass.Int32(8)
        )
        g_c = cute.slice_(gmem_fc1_c, (None, None, 0))
        if token < valid_tokens and col < valid_gateup_n:
            stg_128b_bf16x8(g_c, o0, o1, o2, o3, c_row_base + token, col)

    @cute.jit
    def _run_fc1_token_group_swapab_bf16(
        self,
        token_group: cutlass.Constexpr,
        accumulators: cute.Tensor,
        sC_stage: cute.Tensor,
        local_warp_idx: int,
        tidx,
        real_topk_scores: cute.Tensor,
        token_tile_base,
        gmem_fc1_c=None,
        c_col_base=None,
        valid_tokens=None,
        valid_gateup_n=None,
    ) -> None:
        thread_in_warp = tidx % WarpThreadCount
        lane_group = thread_in_warp // 4
        lane_mod = thread_in_warp % 4
        token0 = cutlass.Int32(token_group * 8) + lane_mod * cutlass.Int32(2)
        token1 = token0 + cutlass.Int32(1)
        group_layout = cute.make_layout(4)
        r_gate = cute.make_rmem_tensor(group_layout.shape, self.acc_dtype)
        r_up = cute.make_rmem_tensor(group_layout.shape, self.acc_dtype)
        for m_sub in cutlass.range_constexpr(2):
            accum_base = m_sub * self._accum_regs_per_m64
            src = accum_base + token_group * 4
            dst = m_sub * 2
            r_gate[dst + 0] = accumulators[src + 0]
            r_gate[dst + 1] = accumulators[src + 1]
            r_up[dst + 0] = accumulators[src + 2]
            r_up[dst + 1] = accumulators[src + 3]


        # ── generate_c: raw gate+up snapshot, before clamp and SwiGLU and
        # before any topk scaling. ──
        if cutlass.const_expr(self._generate_c):
            self._store_fc1_c_token_group_swapab(
                r_gate=r_gate,
                r_up=r_up,
                gmem_fc1_c=gmem_fc1_c,
                local_warp_idx=local_warp_idx,
                lane_group=lane_group,
                token0=token0,
                token1=token1,
                c_row_base=token_tile_base,
                c_col_base=c_col_base,
                valid_tokens=valid_tokens,
                valid_gateup_n=valid_gateup_n,
            )

        r_swiglu = cute.make_rmem_tensor(group_layout.shape, self.acc_dtype)
        clamp_and_swiglu_sm90(
            r_swiglu, r_up, r_gate, self.glu_clamp, Float32(1.0)
        )
        self._apply_fc1_topk_swapab(
            r_swiglu=r_swiglu,
            real_topk_scores=real_topk_scores,
            token_tile_base=token_tile_base,
            token0=token0,
            token1=token1,
        )

        self._store_fc1_pair_swapab(
            values=r_swiglu,
            sC_stage=sC_stage,
            token0=token0,
            token1=token1,
            local_warp_idx=local_warp_idx,
            lane_group=lane_group,
        )

    @cute.jit
    def _run_fc1_epilogue_bf16(
        self,
        work_tile_info,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        smem_fc1_output_buffer: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        local_warp_idx: int,
        tidx,
        _iket_active,
        norm_const,
        storage_group_idx,
        gmem_fc1_c=None,
    ) -> None:
        """Fold two M64 fragments into one WG-private Nx64 BF16 tile."""
        # Inner epilogue IKET range for swap-AB BF16 FC1. WGMMA has already
        # finished. This covers both M=64 accumulator fragments, gate/up
        # fold, SwiGLU, and RMEM-to-SMEM stores. Final TMA store issue
        # remains in the enclosing swapab_fc1_task_pt range; its later async
        # completion wait is outside the task-tile range.
        if _iket_active:
            iket.range_push(self._iket_fc1_epilogue_pt_range)
        real_topk_scores, _ = sched_ext.get_gmem_tensor(
            "topk", gmem_topk_scores, work_tile_info,
        )
        sC_stage = cute.slice_(
            smem_fc1_output_buffer,
            (None, None, cutlass.Int32(storage_group_idx)),
        )
        token_tile_base = work_tile_info.tile_n_idx * cutlass.Int32(
            self._token_tile_n
        )

        # ``generate_c`` pool-row view: role "c" applies the same
        # ``cumulative_data_physical_row`` shift the FC1 output store uses, so
        # row r of this view is the same pool token as row r of the FC1 output
        # workspace; only the column count differs (intermediate_gateup).
        c_kwargs = {}
        if cutlass.const_expr(self._generate_c):
            real_fc1_c, _ = sched_ext.get_gmem_tensor(
                "c", gmem_fc1_c, work_tile_info,
            )
            c_kwargs["gmem_fc1_c"] = real_fc1_c
            c_kwargs["valid_gateup_n"] = cutlass.Int32(real_fc1_c.shape[1])
            c_kwargs["valid_tokens"] = work_tile_info.valid_tokens_in_cta_tile
            # Raw gate+up base of this warpgroup's M=128 weight slice.
            c_kwargs["c_col_base"] = (
                work_tile_info.tile_m_idx
                * cutlass.Int32(self._raw_cta_tile_m)
                + cutlass.Int32(n_half * 128)
            )

        for token_group in cutlass.range_constexpr(self._token_group_count):
            self._run_fc1_token_group_swapab_bf16(
                token_group=token_group,
                accumulators=accumulators,
                sC_stage=sC_stage,
                local_warp_idx=local_warp_idx,
                tidx=tidx,
                real_topk_scores=real_topk_scores,
                token_tile_base=token_tile_base,
                **c_kwargs,
            )
        if _iket_active:
            iket.range_pop()  # swapab_fc1_epi_m{token_tile_n}n64_bf16

    @cute.jit
    def _apply_fc1_topk_swapab(
        self,
        r_swiglu: cute.Tensor,
        real_topk_scores: cute.Tensor,
        token_tile_base,
        token0,
        token1,
    ) -> None:
        """Scale token0/token1 values across both M64 register fragments."""
        if cutlass.const_expr(self._apply_topk_in_fc1):
            topk_score = Float32(
                real_topk_scores[token_tile_base + token0]
            )
            for m_sub in cutlass.range_constexpr(2):
                base = m_sub * 2
                r_swiglu[base + 0] = r_swiglu[base + 0] * topk_score
            topk_score = Float32(
                real_topk_scores[token_tile_base + token1]
            )
            for m_sub in cutlass.range_constexpr(2):
                base = m_sub * 2
                r_swiglu[base + 1] = r_swiglu[base + 1] * topk_score

    @cute.jit
    def _store_fc1_task_tile(
        self,
        work_tile_info,
        smem_fc1_output_buffer: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        local_warp_idx: int,
        n_half: cutlass.Constexpr,
        storage_group_idx,
        _iket_active,
        gmem_fc1_done_counter=None,
        fc1_offload_full_mbar_ptr=None,
        fc1_offload_mbox=None,
    ) -> None:
        real_fc1_output, _ = sched_ext.get_gmem_tensor(
            "c", gmem_fc1_output, work_tile_info,
        )

        # Each M=128 WG folds to one contiguous output-channel block of 64.
        output_n_tile = (
            work_tile_info.tile_m_idx
            * cutlass.Int32(self._wgmma_fragment_count)
            + cutlass.Int32(n_half)
        )

        cute.arch.fence_proxy("async.shared", space="cta")
        fc1_store_bar = pipeline.NamedBarrier(
            barrier_id=self._fc1_store_sync_bar_id + storage_group_idx,
            num_threads=EpiWarpCount * WarpThreadCount,
        )
        if _iket_active:
            iket.range_push("swapab_fc1_store_smem_barrier")
        fc1_store_bar.arrive_and_wait()
        if _iket_active:
            iket.range_pop()

        if cutlass.const_expr(self._fc1_store_offload):
            # Hand off to the empty-warp server: the WG barrier above
            # ordered every thread's R2S; lane 0 publishes the destination
            # scalars, then all 128 threads arrive the full mbar.  The
            # server drains while the epilogue moves into consume_next
            # (overlap preserved).
            _slot = cutlass.Int32(storage_group_idx)
            _base = _slot * cutlass.Int32(5)
            if local_warp_idx == cutlass.Int32(0):
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    fc1_offload_mbox[_base + 0] = Int64(
                        work_tile_info.cumulative_data_physical_row
                    )
                    fc1_offload_mbox[_base + 1] = Int64(
                        work_tile_info.tile_n_idx
                    )
                    fc1_offload_mbox[_base + 2] = Int64(output_n_tile)
                    fc1_offload_mbox[_base + 3] = Int64(
                        work_tile_info.valid_tokens_in_cta_tile
                    )
                    _slot_id = (
                        cutlass.Int32(self._cluster_n)
                        * work_tile_info.cumulative_token_block_count
                        + work_tile_info.tile_n_idx
                    )
                    fc1_offload_mbox[_base + 4] = Int64(
                        (
                            gmem_fc1_done_counter.iterator + _slot_id
                        ).toint()
                    )
            cute.arch.mbarrier_arrive(fc1_offload_full_mbar_ptr + _slot)
            return

        if local_warp_idx == cutlass.Int32(0):
            stage_idx = cutlass.Int32(storage_group_idx)
            g_fc1_output_wg_view = cute.local_tile(
                real_fc1_output,
                (self._token_tile_n, Fc1EpilogueStoreTileN, 1),
                (work_tile_info.tile_n_idx, output_n_tile, 0),
            )
            if _iket_active:
                iket.range_push("swapab_fc1_tma_store_issue")
            tma_store_fc1_output(
                smem_fc1_output_buffer,
                stage_idx,
                tma_atom_fc1_output,
                g_fc1_output_wg_view,
                work_tile_info.valid_tokens_in_cta_tile,
            )
            if _iket_active:
                iket.range_pop()

    @cute.jit
    def _run_fc2_token_group_swapab(
        self,
        work_tile_info,
        token_group: cutlass.Constexpr,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        real_fc2_output: cute.Tensor,
        valid_hidden,
        token_tile_base,
        pool_token_base,
        local_warp_idx: int,
        tidx,
        token_comm_args=None,
    ) -> None:
        thread_in_warp = tidx % WarpThreadCount
        lane_group = thread_in_warp // 4
        lane_mod = thread_in_warp % 4
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        token0 = cutlass.Int32(token_group * 8) + lane_mod * cutlass.Int32(2)
        token1 = token0 + cutlass.Int32(1)
        hidden_base = (
            work_tile_info.tile_m_idx * cutlass.Int32(self._raw_cta_tile_m)
            + cutlass.Int32(n_half * self._wg_raw_tile_m)
        )
        use_mega_dest = cutlass.const_expr(
            token_comm_args is not None and not self._token_back_by_dispatch
        )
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
            pair_layout = cute.make_layout(4)
            for m_sub in cutlass.range_constexpr(2):
                accum_base = m_sub * self._accum_regs_per_m64 + token_group * 4
                r_fp32 = cute.make_rmem_tensor(pair_layout.shape, self.acc_dtype)
                for i in cutlass.range_constexpr(4):
                    r_fp32[i] = accumulators[accum_base + i]
                r_bf16 = cute.make_rmem_tensor(pair_layout.shape, cutlass.BFloat16)
                r_bf16.store(r_fp32.load().to(cutlass.BFloat16))
                hidden0 = (
                    hidden_base
                    + cutlass.Int32(m_sub * 64)
                    + cutlass.Int32(local_warp_idx * 16)
                    + lane_group
                )
                hidden1 = hidden0 + cutlass.Int32(8)
                # Four lane-groups own four adjacent hidden cells for the
                # same token. Gather them into two packed bf16x2 registers
                # so one vector REDG covers the full 8-byte segment.
                r_bf16_u16 = cute.recast_tensor(r_bf16, cutlass.Uint16)
                source_lane_base = (
                    (lane_group // cutlass.Int32(4)) * cutlass.Int32(16)
                    + lane_mod
                )
                for value_idx in cutlass.range_constexpr(4):
                    raw = cutlass.Uint32(r_bf16_u16[value_idx])
                    value0 = cute.arch.shuffle_sync(raw, source_lane_base)
                    value1 = cute.arch.shuffle_sync(
                        raw, source_lane_base + cutlass.Int32(4),
                    )
                    value2 = cute.arch.shuffle_sync(
                        raw, source_lane_base + cutlass.Int32(8),
                    )
                    value3 = cute.arch.shuffle_sync(
                        raw, source_lane_base + cutlass.Int32(12),
                    )
                    packed0 = value0 | (value1 << cutlass.Uint32(16))
                    packed1 = value2 | (value3 << cutlass.Uint32(16))
                    token = token0
                    hidden = hidden0
                    if cutlass.const_expr(value_idx % 2 == 1):
                        token = token1
                    if cutlass.const_expr(value_idx >= 2):
                        hidden = hidden1
                    if (
                        lane_group % cutlass.Int32(4) == cutlass.Int32(0)
                        and token < valid_tokens
                        and hidden < valid_hidden
                    ):
                        dest_row = fc2_output_dest.resolve_token_row(
                            pool_token_base + token
                        )
                        dest_ptr = cute.make_ptr(
                            cutlass.BFloat16,
                            dest_row.iterator.toint()
                            + hidden * cutlass.Int64(2),
                            cute.AddressSpace.gmem,
                            assumed_align=8,
                        )
                        red_add_relaxed_sys_v2_bf16x2(
                            dest_ptr, packed0, packed1,
                        )
        elif cutlass.const_expr(use_mega_dest):
            # Cross-rank epi_warps write-back keeps scalar stores: the 16-byte variant
            # was neutral at 2048-8192 and 1.5-2x slower on N16 / N8 token tiles.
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
            pair_layout = cute.make_layout(4)
            for m_sub in cutlass.range_constexpr(2):
                accum_base = m_sub * self._accum_regs_per_m64 + token_group * 4
                r_fp32 = cute.make_rmem_tensor(pair_layout.shape, self.acc_dtype)
                for i in cutlass.range_constexpr(4):
                    r_fp32[i] = accumulators[accum_base + i]
                r_bf16 = cute.make_rmem_tensor(pair_layout.shape, cutlass.BFloat16)
                r_bf16.store(r_fp32.load().to(cutlass.BFloat16))
                hidden0 = (
                    hidden_base
                    + cutlass.Int32(m_sub * 64)
                    + cutlass.Int32(local_warp_idx * 16)
                    + lane_group
                )
                hidden1 = hidden0 + cutlass.Int32(8)
                if token0 < valid_tokens:
                    dest_row0 = fc2_output_dest.resolve_token_row(
                        pool_token_base + token0
                    )
                    if hidden0 < valid_hidden:
                        dest_row0[hidden0] = r_bf16[0]
                    if hidden1 < valid_hidden:
                        dest_row0[hidden1] = r_bf16[2]
                if token1 < valid_tokens:
                    dest_row1 = fc2_output_dest.resolve_token_row(
                        pool_token_base + token1
                    )
                    if hidden0 < valid_hidden:
                        dest_row1[hidden0] = r_bf16[1]
                    if hidden1 < valid_hidden:
                        dest_row1[hidden1] = r_bf16[3]
        else:
            # Local fc2 output: the lane's 8 values (v = 2*m_sub + token_sel at columns
            # lane_group and lane_group + 8) become 8 consecutive hidden columns of one
            # token, i.e. one 16-byte store instead of eight 2-byte stores.
            r_pack = cute.make_rmem_tensor(8, cutlass.BFloat16)
            for m_sub in cutlass.range_constexpr(2):
                accum_base = m_sub * self._accum_regs_per_m64 + token_group * 4
                for token_sel in cutlass.range_constexpr(2):
                    value_idx = 2 * m_sub + token_sel
                    r_pack[2 * value_idx] = (
                        accumulators[accum_base + token_sel].to(cutlass.BFloat16)
                    )
                    r_pack[2 * value_idx + 1] = (
                        accumulators[accum_base + 2 + token_sel].to(
                            cutlass.BFloat16
                        )
                    )
            o0, o1, o2, o3 = transpose_token_group_bf16x8(r_pack, lane_group)

            # Lane-group bits: M64 fragment, token row, 8-column half.
            lane_group_bit2 = (lane_group >> cutlass.Int32(2)) & cutlass.Int32(1)
            lane_group_bit1 = (lane_group >> cutlass.Int32(1)) & cutlass.Int32(1)
            lane_group_bit0 = lane_group & cutlass.Int32(1)
            token = token0 + lane_group_bit1
            hidden = (
                hidden_base
                + lane_group_bit2 * cutlass.Int32(64)
                + cutlass.Int32(local_warp_idx * 16)
                + lane_group_bit0 * cutlass.Int32(8)
            )
            g_out = cute.slice_(real_fc2_output, (None, None, 0))
            if token < valid_tokens and hidden < valid_hidden:
                stg_128b_bf16x8(
                    g_out, o0, o1, o2, o3, token_tile_base + token, hidden,
                )

    @cute.jit
    def _run_fc2_row_subtile_swapab(
        self,
        work_tile_info,
        subtile: cutlass.Constexpr,
        accumulators: cute.Tensor,
        n_half,
        valid_hidden,
        pool_token_base,
        local_warp_idx: int,
        lane,
        token_comm_args,
        stage_addr,
        row_bar,
    ) -> None:
        """FC2 row store: 16 tokens x 128 hidden columns of this warpgroup."""
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        hidden_base = (
            work_tile_info.tile_m_idx * cutlass.Int32(self._raw_cta_tile_m)
            + cutlass.Int32(n_half * self._wg_raw_tile_m)
        )
        tile_bytes = Fc2RowSubtileTokens * Fc2RowLineBytes

        lane_lo3 = lane & cutlass.Int32(7)
        st_row = (lane >> cutlass.Int32(4)) * cutlass.Int32(8) + lane_lo3
        st_col = (
            cutlass.Int32(local_warp_idx * 2)
            + ((lane >> cutlass.Int32(3)) & cutlass.Int32(1))
        )
        st_addr = (
            stage_addr
            + st_row * cutlass.Int32(Fc2RowLineBytes)
            + ((st_col ^ lane_lo3) & cutlass.Int32(7))
            * cutlass.Int32(Fc2RowBankGroupBytes)
        )
        pair_layout = cute.make_layout(4)
        for m_sub in cutlass.range_constexpr(2):
            words = cute.make_rmem_tensor(4, cutlass.Uint32)
            for group_sel in cutlass.range_constexpr(2):
                accum_base = (
                    m_sub * self._accum_regs_per_m64
                    + (2 * subtile + group_sel) * 4
                )
                r_fp32 = cute.make_rmem_tensor(pair_layout.shape, self.acc_dtype)
                for i in cutlass.range_constexpr(4):
                    r_fp32[i] = accumulators[accum_base + i]
                r_bf16 = cute.make_rmem_tensor(pair_layout.shape, cutlass.BFloat16)
                r_bf16.store(r_fp32.load().to(cutlass.BFloat16))
                r_u32 = cute.recast_tensor(r_bf16, cutlass.Uint32)
                words[2 * group_sel] = r_u32[0]
                words[2 * group_sel + 1] = r_u32[1]
            stmatrix_x4_trans_b16(
                st_addr + cutlass.Int32(m_sub * tile_bytes),
                cutlass.Uint32(words[0]),
                cutlass.Uint32(words[1]),
                cutlass.Uint32(words[2]),
                cutlass.Uint32(words[3]),
            )

        row_bar.arrive_and_wait()

        ld_row = (
            cutlass.Int32(local_warp_idx * 4) + (lane >> cutlass.Int32(3))
        )
        ld_chunk = lane_lo3
        token = cutlass.Int32(subtile * Fc2RowSubtileTokens) + ld_row
        hidden = hidden_base + ld_chunk * cutlass.Int32(8)
        ld_addr = (
            stage_addr
            + ld_row * cutlass.Int32(Fc2RowLineBytes)
            + ((ld_chunk ^ ld_row) & cutlass.Int32(7))
            * cutlass.Int32(Fc2RowBankGroupBytes)
        )
        if token < valid_tokens:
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
            dest_row = fc2_output_dest.resolve_token_row(
                pool_token_base + token
            )
            dest_addr = (
                dest_row.iterator.toint()
                + cutlass.Int64(hidden) * cutlass.Int64(2)
            )
            for m_sub in cutlass.range_constexpr(2):
                if hidden + cutlass.Int32(m_sub * 64 + 7) < valid_hidden:
                    lds_stg_128b(
                        ld_addr + cutlass.Int32(m_sub * tile_bytes),
                        dest_addr + cutlass.Int64(m_sub * Fc2RowLineBytes),
                    )

    @cute.jit
    def _run_fc2_row_group_swapab(
        self,
        work_tile_info,
        group: cutlass.Constexpr,
        accumulators: cute.Tensor,
        n_half,
        valid_hidden,
        pool_token_base,
        local_warp_idx: int,
        lane,
        token_comm_args,
        stage_addr,
        row_bar,
    ) -> None:
        """FC2 row store at 2048-byte stage: 8 tokens x 128 hidden columns."""
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        hidden_base = (
            work_tile_info.tile_m_idx * cutlass.Int32(self._raw_cta_tile_m)
            + cutlass.Int32(n_half * self._wg_raw_tile_m)
        )
        ld_row = (
            cutlass.Int32(local_warp_idx * 2) + (lane >> cutlass.Int32(4))
        )
        ld_chunk = lane & cutlass.Int32(15)
        token = cutlass.Int32(group * Fc2RowGroupTokens) + ld_row
        hidden = hidden_base + ld_chunk * cutlass.Int32(8)
        dest_addr = cutlass.Int64(0)
        if token < valid_tokens:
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
            dest_row = fc2_output_dest.resolve_token_row(
                pool_token_base + token
            )
            dest_addr = (
                dest_row.iterator.toint()
                + cutlass.Int64(hidden) * cutlass.Int64(2)
            )

        lane_lo3 = lane & cutlass.Int32(7)
        st_chunk = (
            (lane >> cutlass.Int32(4)) * cutlass.Int32(8)
            + cutlass.Int32(local_warp_idx * 2)
            + ((lane >> cutlass.Int32(3)) & cutlass.Int32(1))
        )
        st_addr = (
            stage_addr
            + lane_lo3 * cutlass.Int32(Fc2RowGroupRowBytes)
            + (
                (st_chunk & cutlass.Int32(8))
                | ((st_chunk ^ lane_lo3) & cutlass.Int32(7))
            )
            * cutlass.Int32(Fc2RowBankGroupBytes)
        )
        pair_layout = cute.make_layout(4)
        words = cute.make_rmem_tensor(4, cutlass.Uint32)
        for m_sub in cutlass.range_constexpr(2):
            accum_base = m_sub * self._accum_regs_per_m64 + group * 4
            r_fp32 = cute.make_rmem_tensor(pair_layout.shape, self.acc_dtype)
            for i in cutlass.range_constexpr(4):
                r_fp32[i] = accumulators[accum_base + i]
            r_bf16 = cute.make_rmem_tensor(pair_layout.shape, cutlass.BFloat16)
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

        ld_addr = (
            stage_addr
            + ld_row * cutlass.Int32(Fc2RowGroupRowBytes)
            + (
                (ld_chunk & cutlass.Int32(8))
                | ((ld_chunk ^ ld_row) & cutlass.Int32(7))
            )
            * cutlass.Int32(Fc2RowBankGroupBytes)
        )
        if token < valid_tokens:
            if hidden + cutlass.Int32(7) < valid_hidden:
                lds_stg_128b(ld_addr, dest_addr)

    @cute.jit
    def _run_fc2_epilogue(
        self,
        work_tile_info,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        sched_ext,
        gmem_fc2_output: cute.Tensor,
        valid_hidden,
        local_warp_idx: int,
        tidx,
        _iket_active,
        token_comm_args=None,
        fc2_row_stage_buffer=None,
        fc2_row_empty_mbar_ptr=None,
        fc2_row_phase_word=None,
    ) -> None:
        """Run the FC2 epilogue and store one swap-AB accumulator tile."""
        real_fc2_output, _ = sched_ext.get_gmem_tensor(
            "c", gmem_fc2_output, work_tile_info,
        )
        # Inner epilogue IKET range for swap-AB FC2. WGMMA has already
        # finished. This path converts all token-group fragments to BF16 and
        # performs token-major GMEM STG.
        if _iket_active:
            iket.range_push(self._iket_fc2_epilogue_range)

        token_tile_base = work_tile_info.tile_n_idx * cutlass.Int32(
            self._token_tile_n
        )
        pool_token_base = (
            work_tile_info.cumulative_data_physical_row + token_tile_base
        )

        fc2_token_groups = self._token_group_count
        if cutlass.const_expr(self._fc2_row_stores):
            fc2_token_groups = 0
            if cutlass.const_expr(fc2_row_phase_word is not None):
                if (
                    fc2_row_phase_word & cutlass.Int32(Fc2RowStageBusyBit)
                ) != cutlass.Int32(0):
                    cute.arch.mbarrier_wait(
                        fc2_row_empty_mbar_ptr,
                        fc2_row_phase_word & cutlass.Int32(1),
                    )
            stage_addr = (
                fc2_row_stage_buffer.iterator.toint()
                + cutlass.Int32(n_half) * cutlass.Int32(self.bytes_per_stage)
            )
            row_bar = pipeline.NamedBarrier(
                barrier_id=self._fc1_store_sync_bar_id + n_half,
                num_threads=EpiWarpCount * WarpThreadCount,
            )
            row_args = dict(
                work_tile_info=work_tile_info,
                accumulators=accumulators,
                n_half=n_half,
                valid_hidden=valid_hidden,
                pool_token_base=pool_token_base,
                local_warp_idx=local_warp_idx,
                lane=(
                    opaque_copy_b32(cutlass.Int32(tidx))
                    & cutlass.Int32(WarpThreadCount - 1)
                ),
                token_comm_args=token_comm_args,
                stage_addr=stage_addr,
                row_bar=row_bar,
            )
            for group in cutlass.range_constexpr(self._fc2_row_group_passes):
                if cutlass.const_expr(group == 0):
                    self._run_fc2_row_group_swapab(group=group, **row_args)
                else:
                    if (
                        cutlass.Int32(group * Fc2RowGroupTokens)
                        < work_tile_info.valid_tokens_in_cta_tile
                    ):
                        row_bar.arrive_and_wait()
                        self._run_fc2_row_group_swapab(group=group, **row_args)
            for subtile in cutlass.range_constexpr(self._fc2_row_subtile_passes):
                if cutlass.const_expr(subtile == 0):
                    self._run_fc2_row_subtile_swapab(subtile=subtile, **row_args)
                else:
                    if (
                        cutlass.Int32(subtile * Fc2RowSubtileTokens)
                        < work_tile_info.valid_tokens_in_cta_tile
                    ):
                        row_bar.arrive_and_wait()
                        self._run_fc2_row_subtile_swapab(subtile=subtile, **row_args)

        for token_group in cutlass.range_constexpr(fc2_token_groups):
            self._run_fc2_token_group_swapab(
                work_tile_info=work_tile_info,
                token_group=token_group,
                accumulators=accumulators,
                n_half=n_half,
                real_fc2_output=real_fc2_output,
                valid_hidden=valid_hidden,
                token_tile_base=token_tile_base,
                pool_token_base=pool_token_base,
                local_warp_idx=local_warp_idx,
                tidx=tidx,
                token_comm_args=token_comm_args,
            )

        if _iket_active:
            iket.range_pop()  # swapab_fc2_epi_m{token_tile_n}n128


    @cute.jit
    def _run_fc1_half_tile(
        self,
        work_tile_info,
        local_warp_idx: int,
        tiled_mma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        accumulators: cute.Tensor,
        n_half: cutlass.Constexpr,
        ab_pipeline,
        ab_consumer_state,
        k_tile_cnt_fc1,
        k_tile_cnt_fc2,
        _iket_active,
        run_wgmma_task_tile: cutlass.Constexpr,
        smem_fc1_output_buffer: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        tidx,
        norm_const,
        storage_group_idx,
        math_wg_order_barrier,
        math_wg_order_state,
        epi_wg_order_barrier,
        epi_wg_order_state,
        gmem_fc1_c=None,
    ):
        if cutlass.const_expr(self._pingpong_order):
            if _iket_active:
                iket.range_push("pp_swap_fc1_math_wait")
            math_wg_order_barrier.wait(math_wg_order_state)
            if _iket_active:
                iket.range_pop()
                iket.range_push("pp_swap_fc1_wgmma")
        ab_consumer_state = run_wgmma_task_tile(
            work_tile_info=work_tile_info,
            local_warp_idx=local_warp_idx,
            tiled_mma=tiled_mma,
            tCrA=tCrA,
            tCrB=tCrB,
            accumulators=accumulators,
            ab_pipeline=ab_pipeline,
            ab_consumer_state=ab_consumer_state,
            k_tile_cnt_fc1=k_tile_cnt_fc1,
            k_tile_cnt_fc2=k_tile_cnt_fc2,
            _iket_active=_iket_active,
        )
        if cutlass.const_expr(self._pingpong_order):
            if _iket_active:
                iket.range_pop()
                iket.range_push("pp_swap_fc1_math_handoff")
            math_wg_order_state = math_wg_order_barrier.arrive(
                math_wg_order_state
            )
            if _iket_active:
                iket.range_pop()
                iket.range_push("pp_swap_fc1_epi_wait")
            epi_wg_order_barrier.wait(epi_wg_order_state)
            if _iket_active:
                iket.range_pop()
        self._run_fc1_epilogue(
            work_tile_info=work_tile_info,
            accumulators=accumulators,
            n_half=n_half,
            smem_fc1_output_buffer=smem_fc1_output_buffer,
            tma_atom_fc1_output=tma_atom_fc1_output,
            sched_ext=sched_ext,
            gmem_fc1_output=gmem_fc1_output,
            gmem_topk_scores=gmem_topk_scores,
            local_warp_idx=local_warp_idx,
            tidx=tidx,
            _iket_active=_iket_active,
            norm_const=norm_const,
            storage_group_idx=storage_group_idx,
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
        n_half: cutlass.Constexpr,
        ab_pipeline,
        ab_consumer_state,
        k_tile_cnt_fc1,
        k_tile_cnt_fc2,
        _iket_active,
        run_wgmma_task_tile: cutlass.Constexpr,
        sched_ext,
        gmem_fc2_output: cute.Tensor,
        valid_hidden,
        tidx,
        math_wg_order_barrier,
        math_wg_order_state,
        epi_wg_order_barrier,
        epi_wg_order_state,
        token_comm_args=None,
        fc2_row_stage_buffer=None,
        fc2_row_empty_mbar_ptr=None,
        fc2_row_phase_word=None,
    ):
        if cutlass.const_expr(self._pingpong_order):
            if _iket_active:
                iket.range_push("pp_swap_fc2_math_wait")
            math_wg_order_barrier.wait(math_wg_order_state)
            if _iket_active:
                iket.range_pop()
                iket.range_push("pp_swap_fc2_wgmma")
        ab_consumer_state = run_wgmma_task_tile(
            work_tile_info=work_tile_info,
            local_warp_idx=local_warp_idx,
            tiled_mma=tiled_mma,
            tCrA=tCrA,
            tCrB=tCrB,
            accumulators=accumulators,
            ab_pipeline=ab_pipeline,
            ab_consumer_state=ab_consumer_state,
            k_tile_cnt_fc1=k_tile_cnt_fc1,
            k_tile_cnt_fc2=k_tile_cnt_fc2,
            _iket_active=_iket_active,
        )
        if cutlass.const_expr(self._pingpong_order):
            if _iket_active:
                iket.range_pop()
                iket.range_push("pp_swap_fc2_math_handoff")
            math_wg_order_state = math_wg_order_barrier.arrive(
                math_wg_order_state
            )
            if _iket_active:
                iket.range_pop()
                iket.range_push("pp_swap_fc2_epi_wait")
            epi_wg_order_barrier.wait(epi_wg_order_state)
            if _iket_active:
                iket.range_pop()
        self._run_fc2_epilogue(
            work_tile_info=work_tile_info,
            accumulators=accumulators,
            n_half=n_half,
            sched_ext=sched_ext,
            gmem_fc2_output=gmem_fc2_output,
            valid_hidden=valid_hidden,
            local_warp_idx=local_warp_idx,
            tidx=tidx,
            _iket_active=_iket_active,
            token_comm_args=token_comm_args,
            fc2_row_stage_buffer=fc2_row_stage_buffer,
            fc2_row_empty_mbar_ptr=fc2_row_empty_mbar_ptr,
            fc2_row_phase_word=fc2_row_phase_word,
        )
        return ab_consumer_state, math_wg_order_state, epi_wg_order_state

    @cute.jit
    def fc1_store_offload_server_swapab(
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
        """Empty-warp FC1 store server (swap-AB).

        One slot per epilogue WG (depth 1).  Blocks on each slot in
        round-robin: rebuilds the destination from the mailbox, issues the
        TMA store, waits FULL completion, release-publishes fc1_done, and
        frees the slot.  Exits after one valid_tokens == -1 sentinel per
        WG.  Because the epilogue only R2S-stages and hands off (never
        waits the store), its consume_next overlaps this drain.
        """
        done_wgs = cutlass.Int32(0)
        slot = cutlass.Int32(0)
        phases = cutlass.Int32(0)
        while done_wgs < cutlass.Int32(num_wgs):
            cute.arch.mbarrier_wait(
                fc1_offload_full_mbar_ptr + slot,
                (phases >> slot) & cutlass.Int32(1),
            )
            base = slot * cutlass.Int32(5)
            valid_tokens = cutlass.Int32(fc1_offload_mbox[base + 3])
            if valid_tokens == cutlass.Int32(-1):
                done_wgs = done_wgs + cutlass.Int32(1)
            else:
                token_off = cutlass.Int32(fc1_offload_mbox[base + 0])
                tile_n_idx = cutlass.Int32(fc1_offload_mbox[base + 1])
                output_n_tile = cutlass.Int32(fc1_offload_mbox[base + 2])
                flag_addr = Int64(fc1_offload_mbox[base + 4])
                real_fc1_output = cute.domain_offset(
                    (token_off, 0, 0), gmem_fc1_output
                )
                g_view = cute.local_tile(
                    real_fc1_output,
                    (self._token_tile_n, Fc1EpilogueStoreTileN, 1),
                    (tile_n_idx, output_n_tile, 0),
                )
                tma_store_fc1_output(
                    sC,
                    slot,
                    tma_atom_fc1_output,
                    g_view,
                    valid_tokens,
                )
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0)
                cute.arch.sync_warp()
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    flag_ptr = cute.make_ptr(
                        cutlass.Int32,
                        flag_addr,
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                    red_add_release_gpu_s32(flag_ptr, cutlass.Int32(1))
            phases = phases ^ (cutlass.Int32(1) << slot)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(fc1_offload_empty_mbar_ptr + slot)
            cute.arch.sync_warp()
            slot = (slot + cutlass.Int32(1)) % cutlass.Int32(num_slots)

    @cute.jit
    def run(
        self,
        sched_consumer,
        sched_ext,
        smem_fc1_output_buffer: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        gmem_fc1_output: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        gmem_fc2_output: cute.Tensor,
        gmem_fc1_done_counter: cute.Tensor,
        local_warp_idx: int,
        tidx,
        norm_const,
        tiled_mma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        accumulators: cute.Tensor,
        run_wgmma_task_tile: cutlass.Constexpr,
        ab_pipeline,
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
    ) -> None:
        """
        Run the full BF16 fc1+fc2 fused MMA+epilogue task-tile loop.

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

        valid_hidden = cutlass.Int32(gmem_fc2_output.shape[1])
        if _iket_active:
            iket.range_push("swapab_sched_consume_initial")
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
        if cutlass.const_expr(self._pingpong):
            math_wg_order_state = math_wg_order_barrier.state.clone()
            epi_wg_order_state = epi_wg_order_barrier.state.clone()
        else:
            math_wg_order_state = ab_consumer_state.clone()
            epi_wg_order_state = ab_consumer_state.clone()

        # Offload: one empty-mbar phase bit per warp (its WG's slot).
        fc1_off_phase = cutlass.Int32(0)
        while work_tile_info.is_valid_tile:
            # Outer task-tile range, emitted by local warp 0 of each epilogue
            # warpgroup. It starts
            # before expert-scale setup and contains the representative WGMMA
            # child range plus that warp's representative epilogue child
            # ranges. FC1 also includes final TMA STG issue; async drain,
            # task-boundary synchronization, and next-tile scheduling follow
            # after the matching pop below.
            if _iket_active:
                if work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1):
                    iket.range_push("swapab_fc1_task_pt")
                else:
                    iket.range_push("swapab_fc2_task_pt")


            if work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1):
                if cutlass.const_expr(self._fc1_store_offload):
                    # Acquire this WG's store slot from the server before
                    # the R2S reuses it (pre-armed once at init).
                    cute.arch.mbarrier_wait(
                        fc1_offload_empty_mbar_ptr + warpgroup_idx,
                        fc1_off_phase & cutlass.Int32(1),
                    )
                    fc1_off_phase = fc1_off_phase + cutlass.Int32(1)
                if cutlass.const_expr(self._wgmma_fragment_count == 1):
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
                        n_half=0,
                        ab_pipeline=ab_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt_fc1=k_tile_cnt_fc1,
                        k_tile_cnt_fc2=k_tile_cnt_fc2,
                        _iket_active=_iket_active,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        tma_atom_fc1_output=tma_atom_fc1_output,
                        sched_ext=sched_ext,
                        gmem_fc1_output=gmem_fc1_output,
                        gmem_topk_scores=gmem_topk_scores,
                        tidx=tidx,
                        norm_const=norm_const,
                        run_wgmma_task_tile=run_wgmma_task_tile,
                        storage_group_idx=(
                            warpgroup_idx if self._pingpong else 0
                        ),
                        math_wg_order_barrier=math_wg_order_barrier,
                        math_wg_order_state=math_wg_order_state,
                        epi_wg_order_barrier=epi_wg_order_barrier,
                        epi_wg_order_state=epi_wg_order_state,
                        gmem_fc1_c=gmem_fc1_c,
                    )
                    self._store_fc1_task_tile(
                        work_tile_info=work_tile_info,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        tma_atom_fc1_output=tma_atom_fc1_output,
                        sched_ext=sched_ext,
                        gmem_fc1_output=gmem_fc1_output,
                        local_warp_idx=local_warp_idx,
                        n_half=0,
                        storage_group_idx=(
                            warpgroup_idx if self._pingpong else 0
                        ),
                        _iket_active=_iket_active,

                        gmem_fc1_done_counter=gmem_fc1_done_counter,
                        fc1_offload_full_mbar_ptr=fc1_offload_full_mbar_ptr,
                        fc1_offload_mbox=fc1_offload_mbox,
                    )
                elif n_half == cutlass.Int32(0):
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
                        n_half=0,
                        ab_pipeline=ab_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt_fc1=k_tile_cnt_fc1,
                        k_tile_cnt_fc2=k_tile_cnt_fc2,
                        _iket_active=_iket_active,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        tma_atom_fc1_output=tma_atom_fc1_output,
                        sched_ext=sched_ext,
                        gmem_fc1_output=gmem_fc1_output,
                        gmem_topk_scores=gmem_topk_scores,
                        tidx=tidx,
                        norm_const=norm_const,
                        run_wgmma_task_tile=run_wgmma_task_tile,
                        storage_group_idx=(
                            warpgroup_idx if self._pingpong else 0
                        ),
                        math_wg_order_barrier=math_wg_order_barrier,
                        math_wg_order_state=math_wg_order_state,
                        epi_wg_order_barrier=epi_wg_order_barrier,
                        epi_wg_order_state=epi_wg_order_state,
                        gmem_fc1_c=gmem_fc1_c,
                    )
                    self._store_fc1_task_tile(
                        work_tile_info=work_tile_info,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        tma_atom_fc1_output=tma_atom_fc1_output,
                        sched_ext=sched_ext,
                        gmem_fc1_output=gmem_fc1_output,
                        local_warp_idx=local_warp_idx,
                        n_half=0,
                        storage_group_idx=(
                            warpgroup_idx if self._pingpong else 0
                        ),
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
                        n_half=1,
                        ab_pipeline=ab_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt_fc1=k_tile_cnt_fc1,
                        k_tile_cnt_fc2=k_tile_cnt_fc2,
                        _iket_active=_iket_active,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        tma_atom_fc1_output=tma_atom_fc1_output,
                        sched_ext=sched_ext,
                        gmem_fc1_output=gmem_fc1_output,
                        gmem_topk_scores=gmem_topk_scores,
                        tidx=tidx,
                        norm_const=norm_const,
                        run_wgmma_task_tile=run_wgmma_task_tile,
                        storage_group_idx=(
                            warpgroup_idx if self._pingpong else 1
                        ),
                        math_wg_order_barrier=math_wg_order_barrier,
                        math_wg_order_state=math_wg_order_state,
                        epi_wg_order_barrier=epi_wg_order_barrier,
                        epi_wg_order_state=epi_wg_order_state,
                        gmem_fc1_c=gmem_fc1_c,
                    )
                    self._store_fc1_task_tile(
                        work_tile_info=work_tile_info,
                        smem_fc1_output_buffer=smem_fc1_output_buffer,
                        tma_atom_fc1_output=tma_atom_fc1_output,
                        sched_ext=sched_ext,
                        gmem_fc1_output=gmem_fc1_output,
                        local_warp_idx=local_warp_idx,
                        n_half=1,
                        storage_group_idx=(
                            warpgroup_idx if self._pingpong else 1
                        ),
                        _iket_active=_iket_active,

                        gmem_fc1_done_counter=gmem_fc1_done_counter,
                        fc1_offload_full_mbar_ptr=fc1_offload_full_mbar_ptr,
                        fc1_offload_mbox=fc1_offload_mbox,
                    )
                if cutlass.const_expr(self._fc2_row_stores and self._fc1_store_offload):
                    fc1_off_phase = fc1_off_phase | cutlass.Int32(Fc2RowStageBusyBit)
            else:
                fc2_row_kw = {}
                if cutlass.const_expr(self._fc2_row_stores):
                    fc2_row_kw["fc2_row_stage_buffer"] = smem_fc1_output_buffer
                    if cutlass.const_expr(self._fc1_store_offload):
                        fc2_row_kw["fc2_row_empty_mbar_ptr"] = (
                            fc1_offload_empty_mbar_ptr + warpgroup_idx
                        )
                        fc2_row_kw["fc2_row_phase_word"] = fc1_off_phase
                if cutlass.const_expr(self._wgmma_fragment_count == 1):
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
                        n_half=0,
                        ab_pipeline=ab_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt_fc1=k_tile_cnt_fc1,
                        k_tile_cnt_fc2=k_tile_cnt_fc2,
                        _iket_active=_iket_active,
                        sched_ext=sched_ext,
                        gmem_fc2_output=gmem_fc2_output,
                        valid_hidden=valid_hidden,
                        tidx=tidx,
                        token_comm_args=token_comm_args,
                        run_wgmma_task_tile=run_wgmma_task_tile,
                        math_wg_order_barrier=math_wg_order_barrier,
                        math_wg_order_state=math_wg_order_state,
                        epi_wg_order_barrier=epi_wg_order_barrier,
                        epi_wg_order_state=epi_wg_order_state,
                        **fc2_row_kw,
                    )
                elif n_half == cutlass.Int32(0):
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
                        n_half=0,
                        ab_pipeline=ab_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt_fc1=k_tile_cnt_fc1,
                        k_tile_cnt_fc2=k_tile_cnt_fc2,
                        _iket_active=_iket_active,
                        sched_ext=sched_ext,
                        gmem_fc2_output=gmem_fc2_output,
                        valid_hidden=valid_hidden,
                        tidx=tidx,
                        token_comm_args=token_comm_args,
                        run_wgmma_task_tile=run_wgmma_task_tile,
                        math_wg_order_barrier=math_wg_order_barrier,
                        math_wg_order_state=math_wg_order_state,
                        epi_wg_order_barrier=epi_wg_order_barrier,
                        epi_wg_order_state=epi_wg_order_state,
                        **fc2_row_kw,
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
                        n_half=1,
                        ab_pipeline=ab_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt_fc1=k_tile_cnt_fc1,
                        k_tile_cnt_fc2=k_tile_cnt_fc2,
                        _iket_active=_iket_active,
                        sched_ext=sched_ext,
                        gmem_fc2_output=gmem_fc2_output,
                        valid_hidden=valid_hidden,
                        tidx=tidx,
                        token_comm_args=token_comm_args,
                        run_wgmma_task_tile=run_wgmma_task_tile,
                        math_wg_order_barrier=math_wg_order_barrier,
                        math_wg_order_state=math_wg_order_state,
                        epi_wg_order_barrier=epi_wg_order_barrier,
                        epi_wg_order_state=epi_wg_order_state,
                        **fc2_row_kw,
                    )
                if cutlass.const_expr(self._fc2_row_stores and self._fc1_store_offload):
                    fc1_off_phase = fc1_off_phase & cutlass.Int32(Fc2RowStageBusyBit - 1)
            # Matches the selected swapab_fc1/fc2_task_* range above.
            if _iket_active:
                iket.range_pop()

            cur_was_linear1 = work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
            # The swap-AB token axis is GEMM N. Keep one FC1-done slot per CTA
            # token tile because cluster peers produce independent workspace
            # rows and do not form a cooperative two-CTA MMA.
            cur_fc1_counter_slot = (
                cutlass.Int32(self._cluster_n)
                * work_tile_info.cumulative_token_block_count
                + work_tile_info.tile_n_idx
            )
            cur_fc2_expert_idx = work_tile_info.expert_idx

            if cutlass.const_expr(self._early_fc1_pub):
                if cur_was_linear1:
                    # Drain this WG's FC1 bulk stores and publish the tile
                    # flag now -- the pre-consume hoist.  The per-WG +1 is
                    # matched by the kernel's x2 fc2 spin threshold.
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.fence_acq_rel_gpu()
                    if local_warp_idx == cutlass.Int32(0):
                        if cute.arch.lane_idx() == cutlass.Int32(0):
                            _early_ptr = (
                                gmem_fc1_done_counter.iterator
                                + cur_fc1_counter_slot
                            )
                            red_add_release_gpu_s32(
                                _early_ptr, cutlass.Int32(1)
                            )

            if cutlass.const_expr(self._pingpong_order):
                # Match CUTLASS ping-pong ordering: retire the current FC1
                # bulk-store group and hand epilogue ownership to the peer WG
                # before waiting for the descriptor two positions ahead.
                if _iket_active:
                    if cur_was_linear1:
                        iket.range_push("pp_swap_fc1_retire_handoff")
                    else:
                        iket.range_push("pp_swap_fc2_retire_handoff")
                if cur_was_linear1:
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.fence_acq_rel_gpu()
                    flag_tracker = flag_tracker.accumulate(
                        work_tile_info.phase,
                        1,
                        (
                            gmem_fc1_done_counter.iterator
                            + cur_fc1_counter_slot
                        ).toint(),
                    )
                else:
                    if cutlass.const_expr(self._token_back_by_dispatch):
                        # All four warps must finish STG before the leader
                        # publishes this task's FC2 completion counter.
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
                iket.range_push("swapab_sched_consume_next")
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

            # Drain fc1 TMA/STG stores before publishing the fc1-done counter.
            # Offload: the empty-warp server owns the drain + publish, so the
            # epilogue neither drains nor accumulates here.
            if cur_was_linear1 and cutlass.const_expr(
                not self._pingpong_order and not self._fc1_store_offload
            ):
                if _iket_active:
                    iket.range_push("swapab_fc1_store_drain")
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                cute.arch.fence_acq_rel_gpu()
                if _iket_active:
                    iket.range_pop()

            if _iket_active:
                iket.range_push("swapab_task_boundary_barrier")
            if cutlass.const_expr(not self._pingpong):
                task_tile_boundary_bar.arrive_and_wait()
            if _iket_active:
                iket.range_pop()

            if cur_was_linear1 and cutlass.const_expr(
                not self._pingpong_order
            ):
                if _iket_active:
                    iket.range_push("swapab_fc1_done_flag_accumulate")
                if cutlass.const_expr(
                    not self._early_fc1_pub and not self._fc1_store_offload
                ):
                    flag_tracker = flag_tracker.accumulate(
                        work_tile_info.phase,
                        self._epi_fc1_batch,
                        (
                            gmem_fc1_done_counter.iterator
                            + cur_fc1_counter_slot
                        ).toint(),
                    )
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
                    iket.range_push("swapab_fc2_done_flag_accumulate")
                flag_tracker = flag_tracker.accumulate(
                    work_tile_info.phase,
                    self._epi_fc2_batch,
                    fc2_flag_addr,
                    no_fire,
                )
                if _iket_active:
                    iket.range_pop()

        if cutlass.const_expr(self._fc1_store_offload):
            # Retire this WG's slot and send a sentinel so the server counts
            # one finished WG (valid_tokens = -1).
            cute.arch.mbarrier_wait(
                fc1_offload_empty_mbar_ptr + warpgroup_idx,
                fc1_off_phase & cutlass.Int32(1),
            )
            if local_warp_idx == cutlass.Int32(0):
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    fc1_offload_mbox[
                        warpgroup_idx * cutlass.Int32(5) + 3
                    ] = Int64(-1)
            cute.arch.mbarrier_arrive(
                fc1_offload_full_mbar_ptr + warpgroup_idx
            )

        if _iket_active:
            iket.range_push("swapab_done_flag_fire_tail")
        flag_tracker.fire()
        if _iket_active:
            iket.range_pop()
