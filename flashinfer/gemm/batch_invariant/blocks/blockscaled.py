# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Block-scaled operand plans and MMA mainloop shared by the grouped MoE kernels."""

from __future__ import annotations

from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blockscaled_layout as bs_layout
import cutlass.utils.rubin_helpers as rubin
from cutlass import Int32
from cutlass.cute.nvgpu import tcgen05

from ..generator import BREUSE_FMTS, Knobs, MainloopBlock
from ..spec import SF_ATOM_KBLOCKS, SF_ATOM_ROWS, SF_VEC
from .operands import MBAR_RESERVE_BYTES, NUM_C_STAGE_MIN, OCCUPANCY, TMEM_ARCH

E8M0_DTYPE = cutlass.Float8E8M0FNU  # the MX block scale
E4M3_DTYPE = cutlass.Float8E4M3FN  # the NVFP4 block scale (and the MXFP8 element)
FP4_DTYPE = (
    cutlass.Float4E2M1FN
)  # the 4-bit element, two per byte in the operands the API hands over
SF_ATOM_BYTES = (
    SF_ATOM_ROWS * SF_ATOM_KBLOCKS
)  # one scale-factor atom: 128 rows x 4 K-blocks
TMEM_COLS = 512  # the sm_100 TMEM budget
TMEM_COLS_SM107 = 576  # the sm_107 TMEM (cute.arch.get_max_tmem_alloc_cols("sm_107"))
#: The A operand ring ends below 256 KB (a placement bound: the stage count it caps is not a numeric parameter). It is
#: empirical: on SM107 (327 KB of shared memory) the narrow tiles, whose B stage is 1-2 KB so the budget admits 16-17 stages
#: of the 16 KB A tile, gave wrong bits once the A ring crossed 256 KB, and are bit-identical to the wide tiles at or below
#: it. The 14-bit start address of the shared-memory descriptors (16-byte units: a 256 KB window) would be a mechanism, but
#: it does not fit the rest of the evidence: the B and scale-factor rings are allocated after A and, for the 128-row 64-wide
#: records at 12 stages, end near 301 KB, and those records are bit-exact in the suite (`tests/gemm/test_batch_invariant_mm_mxfp8.py`,
#: configuration agreement and the split implementations), so the window does not bind the B ring or the `tcgen05.cp`
#: source. The bound therefore covers the A ring, the one buffer the evidence implicates. FlashInfer's own block-scaled
#: kernels plan against the sm_100 budget of 228 KB and never reach it.
A_RING_MAX_BYTES = 1 << 18


def _pow2ceil(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


class BlockScaledPlan:
    """Host-side plan of the block-scaled body: tiled MMAs, tilers, cluster layouts, stages, smem layouts (A, B, SFA,
    SFB, C) and the TMEM budget. Placements only; the instruction variant is the A2 surface. The class attributes are
    the hooks the sm_107 plan overrides; the base is the sm_100 / sm_103 MXFP8 instruction (``kind::mxf8f6f4``, K = 32,
    one UE8M0 scale per row and step)."""

    IN_FMT = "mxfp8"  # the format key: the step (MMA_K_OF), the op name and the lowering's inner radix
    A_DT = cutlass.Float8E4M3FN
    B_DT = cutlass.Float8E4M3FN
    SF_DT = E8M0_DTYPE
    SF_VEC = SF_VEC["mxfp8"]  # elements per block scale
    INST_K = 32  # the instruction's K
    TMEM_COLS = TMEM_COLS  # the TMEM budget planned against
    #: the sm_100 instructions' shared-memory descriptors address the first 256 KB of the CTA's shared memory: every operand
    #: ring a UMMA reads ends below it (the grouped bodies' plan rule; the sm_107 plan lifts it)
    UMMA_SMEM_ADDR_MAX: Optional[int] = 1 << 18
    TMEM_ALLOC_ARCH = TMEM_ARCH  # the allocator's architecture: "sm_100" allows powers of two to 512, "sm_107" also the whole 576
    S2T_BROADCAST = False  # the smem -> TMEM scale-factor copy's source partition (see s2t_copy_and_partition)
    #: The smem container of each operand (None: the operand's own dtype, packed). The sm_100 / sm_103 ``kind::mxf8f6f4``
    #: instruction reads a sub-byte operand from an 8-bit container per element (CUTLASS's `float_e2m1_unpacksmem_t`): the
    #: TMA unpacks the packed global values into it (``*_TMA_INTERNAL``: the 8-bit internal type that selects the unpacking
    #: tensor-map format).
    A_SMEM_DT = None
    B_SMEM_DT = None
    A_TMA_INTERNAL = None
    B_TMA_INTERNAL = None

    def make_tiled_mma(
        self, cta_group, tile_mn, breuse: bool = False, b_collector=None
    ):
        """The instruction (the A2 surface, ``Knobs.instruction(IN_FMT)``): the sm_100 block-scaled op the library selects
        for the plan's operand / scale formats (``kind::mxf8f6f4`` K = 32 for e4m3 with 32-wide UE8M0 scales). ``breuse`` /
        ``b_collector`` (the B-reuse record: two instructions of half the tile's M per K step through the collector
        buffer) exist on the sm_107 instruction only (:class:`BlockScaledPlanK64`)."""
        assert not breuse and b_collector is None, (
            "B-reuse needs the sm_107 instruction's collector buffer"
        )
        kmaj = cute.nvgpu.OperandMajorMode.K
        return utils.sm100.make_blockscaled_trivial_tiled_mma(
            self.A_DT,
            self.B_DT,
            kmaj,
            kmaj,
            self.SF_DT,
            self.SF_VEC,
            cta_group,
            tile_mn,
        )

    def epilogue_tile(self):
        return utils.sm100.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, self.use_2cta_instrs, self.c_layout, self.c_dtype
        )

    def sf_tmem_cols(self):
        """TMEM columns of one stage of SFA and of SFB, from the TMEM layouts: a TMEM address is ``row << 16 | col``, so the
        cosize of the layout recast to 32-bit columns, masked to its low 16 bits, is the column extent of one stage of
        scale factors (one 128-row x 4-block scale-factor atom = 4 columns of 32 rows x 4 bytes; a stage holds
        ``inner * step / (4 * SF_VEC)`` atoms per 128 rows: one for MXFP8 at either instruction)."""
        sfa = (
            cute.cosize(cute.recast_layout(32, self.SF_DT.width, self.tCtSFA_layout))
            & 0xFFFF
        )
        sfb = (
            cute.cosize(cute.recast_layout(32, self.SF_DT.width, self.tCtSFB_layout))
            & 0xFFFF
        )
        return sfa, sfb

    def tmem_alloc_cols(self, need: int) -> int:
        return max(32, _pow2ceil(need))

    def __init__(
        self,
        knobs: Knobs,
        c_dtype,
        c_layout,
        cta_chunks: bool = False,
        k_blocks: Optional[int] = None,
    ):
        """``cta_chunks``: the in-CTA chunk fold (the CTA folds every chunk of its tile; the count is a runtime value of
        the kernel, the operands' batch extent) -- the TMEM holds the running sum next to the accumulator stages
        (``sum_stage``). ``k_blocks``: the instruction K steps per smem stage (the lowering's inner radix; default the
        format's one 128-byte atom of K) -- a placement of the same fold (the grouped swapped decode body stages two
        atoms)."""
        assert knobs.well_formed(self.IN_FMT) and knobs.use_tma_store, knobs
        assert not cta_chunks or knobs.cta_chunks, knobs
        self.knobs = knobs
        self.cta_chunks = cta_chunks
        self.block = MainloopBlock(
            self.IN_FMT, k_block_override=knobs.k_block, inner_steps=k_blocks
        )  # the record's k-block (the lowering's inner radix) unless ``k_blocks`` names the steps per stage; the block's
        # overrides are named, never positional
        self.a_dtype, self.b_dtype = self.A_DT, self.B_DT
        # the smem containers (the hooks above): the operand's own dtype unless the instruction reads an unpacked one
        self.a_smem_dtype = self.A_SMEM_DT or self.A_DT
        self.b_smem_dtype = self.B_SMEM_DT or self.B_DT
        self.sf_dtype, self.sf_vec = self.SF_DT, self.SF_VEC
        self.c_dtype, self.c_layout = c_dtype, c_layout
        self.use_2cta_instrs = knobs.use_2cta_instrs
        self.cluster_shape_mn = knobs.cluster_shape_mn
        self.cluster_k = knobs.cluster_k
        self.cta_group = (
            tcgen05.CtaGroup.TWO if knobs.use_2cta_instrs else tcgen05.CtaGroup.ONE
        )
        # the B-reuse record (tile M = 2 x the instruction's M, the sm_107 class): two instructions per K step on the two
        # halves of the tile sharing one B fragment through the collector buffer (`tiled_mma_bkeep` FILL, `tiled_mma_breuse`
        # LASTUSE); the base tiled MMA (collector ops DISCARD) partitions the operands and the accumulator
        self.breuse = knobs.b_reuse
        assert not self.breuse or self.IN_FMT in BREUSE_FMTS, (self.IN_FMT, knobs)
        # the instruction variant (A2 surface): kind::mxf8f6f4.block_scale, K = 32 (sm_100 op) or 64 (sm_107 op), SF UE8M0 / 32,
        # cta_group 1/2, tile MxN
        self.tiled_mma = self.make_tiled_mma(
            self.cta_group, knobs.mma_tiler_mn, self.breuse
        )
        self.tiled_mma_bkeep = self.tiled_mma_breuse = None
        if self.breuse:
            self.tiled_mma_bkeep = self.make_tiled_mma(
                self.cta_group, knobs.mma_tiler_mn, True, tcgen05.CollectorOp.FILL
            )
            self.tiled_mma_breuse = self.make_tiled_mma(
                self.cta_group, knobs.mma_tiler_mn, True, tcgen05.CollectorOp.LASTUSE
            )
        inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        assert inst_k == self.block.step, (inst_k, self.block.step)
        self.atom_thr_size = cute.size(self.tiled_mma.thr_id.shape)
        self.mma_tiler = (
            knobs.mma_tiler_mn[0],
            knobs.mma_tiler_mn[1],
            self.block.k_block,
        )  # inst_k x the lowering's inner radix
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // self.atom_thr_size,
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        cta_m, tn = self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1]
        # SFB is loaded in whole scale-factor atoms (128 rows of N) through a 1-CTA tiled MMA of that width (and of the
        # instruction's per-CTA M: 128 rows, half of a 2-CTA instruction, whatever the tile's M)
        self.sfb_tile_n = -(-tn // SF_ATOM_ROWS) * SF_ATOM_ROWS
        sfb_m = knobs.inst_m // self.atom_thr_size
        self.tiled_mma_sfb = self.make_tiled_mma(
            tcgen05.CtaGroup.ONE, (sfb_m, self.sfb_tile_n)
        )
        self.mma_tiler_sfb = (sfb_m, self.sfb_tile_n, self.mma_tiler[2])
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*knobs.cluster_shape_mn, 1)),
            (self.tiled_mma.thr_id.shape,),
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*knobs.cluster_shape_mn, 1)),
            (self.tiled_mma_sfb.thr_id.shape,),
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.num_mcast_ctas_sfb = cute.size(self.cluster_layout_sfb_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.is_sfb_mcast = self.num_mcast_ctas_sfb > 1
        self.epi_tile = self.epilogue_tile()
        self.smem_capacity = cutlass.memory.get_smem_capacity_in_bytes()
        # the in-cluster split's mailbox: (cluster_k - 1) fp32 tiles (one slot per peer) and one mbarrier per epilogue subtile
        self.subtile_elems = cute.size(self.epi_tile[0]) * cute.size(self.epi_tile[1])
        self.num_subtiles = cta_m * tn // self.subtile_elems
        self.mailbox_elems = (
            (self.cluster_k - 1) * cta_m * tn if self.cluster_k > 1 else 0
        )
        self.reduce_bytes = self.mailbox_elems * 4 + (
            self.num_subtiles * 8 if self.cluster_k > 1 else 0
        )
        # the TMEM layouts of one stage of scale factors (the instruction reads SFA / SFB from TMEM), from the one-stage smem
        # layouts; the stage count does not enter them
        sfa_one = bs_layout.make_smem_layout_sfa(
            self.tiled_mma, self.mma_tiler, self.sf_vec, 1
        )
        sfb_one = bs_layout.make_smem_layout_sfb(
            self.tiled_mma, self.mma_tiler, self.sf_vec, 1
        )
        self.tCtSFA_layout = bs_layout.make_tmem_layout_sfa(
            self.tiled_mma,
            self.mma_tiler,
            self.sf_vec,
            cute.slice_(sfa_one, (None, None, None, 0)),
        )
        self.tCtSFB_layout = bs_layout.make_tmem_layout_sfb(
            self.tiled_mma,
            self.mma_tiler,
            self.sf_vec,
            cute.slice_(sfb_one, (None, None, None, 0)),
        )
        # TMEM budget: accumulator stages x tile N columns + the scale-factor columns; where 2 x tile N + scale factors (+ the
        # running sum) exceed the budget the accumulator gets one stage
        self.num_sfa_tmem_cols, self.num_sfb_tmem_cols = self.sf_tmem_cols()
        # one accumulator stage = tile N columns (two tile-N blocks for the B-reuse record: one accumulator per 256-row half);
        # the in-CTA chunk fold adds one more accumulator-shaped buffer, the running sum (stage index `sum_stage`)
        acc_cols = tn * (2 if self.breuse else 1)
        n_sum = 1 if self.cta_chunks else 0
        self.num_acc_stage = (
            1
            if acc_cols * (2 + n_sum) + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
            > self.TMEM_COLS
            else 2
        )
        self.sum_stage = self.num_acc_stage if n_sum else None
        self.num_tmem_stages = self.num_acc_stage + n_sum
        self.num_acc_tmem_cols = acc_cols * self.num_tmem_stages
        self.num_tmem_alloc_cols = self.tmem_alloc_cols(
            self.num_acc_tmem_cols + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        )
        assert self.num_tmem_alloc_cols <= self.TMEM_COLS, (
            knobs,
            self.num_tmem_alloc_cols,
        )
        self.num_ab_stage, self.num_c_stage = self._stages()
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, self.a_smem_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, self.b_smem_dtype, self.num_ab_stage
        )
        self.sfa_smem_layout_staged = bs_layout.make_smem_layout_sfa(
            self.tiled_mma, self.mma_tiler, self.sf_vec, self.num_ab_stage
        )
        self.sfb_smem_layout_staged = bs_layout.make_smem_layout_sfb(
            self.tiled_mma, self.mma_tiler, self.sf_vec, self.num_ab_stage
        )
        self.c_smem_layout_staged = utils.sm100.make_smem_layout_epi(
            c_dtype, c_layout, self.epi_tile, self.num_c_stage
        )

    def _stages(self) -> Tuple[int, int]:
        """A/B/SFA/SFB ring depth from the smem budget after the barriers (and the in-cluster split's mailbox) and two C
        stages; the leftover becomes extra C stages (the dense rule with the scale factors in the stage); the A ring
        below ``A_RING_MAX_BYTES``."""
        a_one = utils.sm100.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, self.a_smem_dtype, 1
        )
        b_one = utils.sm100.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, self.b_smem_dtype, 1
        )
        sfa_one = bs_layout.make_smem_layout_sfa(
            self.tiled_mma, self.mma_tiler, self.sf_vec, 1
        )
        sfb_one = bs_layout.make_smem_layout_sfb(
            self.tiled_mma, self.mma_tiler, self.sf_vec, 1
        )
        c_one = utils.sm100.make_smem_layout_epi(
            self.c_dtype, self.c_layout, self.epi_tile, 1
        )
        a_bytes = cute.size_in_bytes(self.a_smem_dtype, a_one)
        ab_bytes = (
            a_bytes
            + cute.size_in_bytes(self.b_smem_dtype, b_one)
            + cute.size_in_bytes(self.sf_dtype, sfa_one)
            + cute.size_in_bytes(self.sf_dtype, sfb_one)
        )
        c_bytes_per_stage = cute.size_in_bytes(self.c_dtype, c_one)
        c_bytes = c_bytes_per_stage * NUM_C_STAGE_MIN
        reserve = MBAR_RESERVE_BYTES + self.reduce_bytes
        num_ab = (self.smem_capacity // OCCUPANCY - (reserve + c_bytes)) // ab_bytes
        num_ab = min(num_ab, (A_RING_MAX_BYTES - 1) // a_bytes)
        assert num_ab >= 2, (self.knobs, num_ab)
        num_c = NUM_C_STAGE_MIN + (
            self.smem_capacity
            - OCCUPANCY * ab_bytes * num_ab
            - OCCUPANCY * (reserve + c_bytes)
        ) // (OCCUPANCY * c_bytes_per_stage)
        return num_ab, num_c


class BlockScaledPlanSM107(BlockScaledPlan):
    """The plan on the sm_107 block-scaled instructions (``kind::mxf8f6f4.block_scale`` with K = 64 e4m3 elements per step,
    two UE8M0 scales per row and step, for ``gemm.mxfp8.kfold64``; ``kind::mxf4nvf4.block_scale`` with K = 128 e2m1
    elements per step for ``gemm.nvfp4.kfold128`` and ``gemm.mxfp4.kfold128``). A wider step folds more products before
    the accumulator is updated, so it is a different per-element fold from the sm_100 step: a new consistency class, not
    a placement. What differs from the base plan, all host-side and all placements but the instruction itself: the tiled
    MMAs from ``rubin_helpers`` at the instruction shape ``(inst_m, tn, INST_K)`` with the collector ops of the B-reuse
    record; two instructions per 128-byte stage (the lowering's inner radix 2); the sm_107 TMEM (576 columns: two
    accumulator stages fit next to the scale factors at every tile N) and the allocation of the whole 576 when the need
    exceeds 512; the epilogue tile of the Rubin block-scaled example; the smem -> TMEM scale-factor copy partitioned on
    the MN-broadcast view (``S2T_BROADCAST``). The format hooks name the class."""

    IN_FMT = "mxfp8_k64"
    INST_K = 64
    UMMA_SMEM_ADDR_MAX = (
        None  # the sm_107 instructions address the part's whole shared memory
    )
    TMEM_COLS = TMEM_COLS_SM107
    TMEM_ALLOC_ARCH = (
        "sm_107"  # the allocator accepts the non-power-of-two 576 on sm_107 only
    )
    S2T_BROADCAST = True

    def make_tiled_mma(
        self, cta_group, tile_mn, breuse: bool = False, b_collector=None
    ):
        """The Rubin block-scaled tiled MMA at the instruction shape ``(inst_m, tn, INST_K)``. B-reuse (``breuse``: the tile's
        M is 2 x ``inst_m``, two instructions per K step): the tiled MMA spans the whole tile with ``MMA_M = 2``, permuted so
        that each CTA of the 2-CTA pair owns a contiguous half of the tile's rows (CTA 0 rows 0 .. 255, CTA 1 rows 256 ..
        511: one TMA box and one epilogue block per CTA; the permutation ``(inst_m / 2, 2, 2) : (1, inst_m, inst_m / 2)`` of
        NVIDIA's and FlashInfer's Rubin kernels); ``b_collector`` FILL / LASTUSE for the two instructions of a step, DISCARD
        (default) for the partitioning MMA and the plain records."""
        kmaj = cute.nvgpu.OperandMajorMode.K
        inst_m = tile_mn[0] // 2 if breuse else tile_mn[0]
        perm = None
        if breuse and cta_group == tcgen05.CtaGroup.TWO:
            perm = (
                cute.make_layout((inst_m // 2, 2, 2), stride=(1, inst_m, inst_m // 2)),
                tile_mn[1],
                self.INST_K,
            )
        return rubin.make_blockscaled_trivial_tiled_mma(
            self.A_DT,
            self.B_DT,
            kmaj,
            kmaj,
            self.SF_DT,
            self.SF_VEC,
            cta_group,
            (inst_m, tile_mn[1], self.INST_K),
            a_collector_op=tcgen05.CollectorOp.DISCARD,
            b_collector_op=tcgen05.CollectorOp.DISCARD
            if b_collector is None
            else b_collector,
            permutation_mnk=perm,
        )

    def epilogue_tile(self):
        return rubin.compute_epilogue_tile_shape(
            self.tiled_mma.op,
            self.cta_tile_shape_mnk,
            self.use_2cta_instrs,
            self.c_layout,
            self.c_dtype,
        )

    def tmem_alloc_cols(self, need: int) -> int:
        """Powers of two up to 512; beyond that the whole sm_107 TMEM (576 columns, what NVIDIA's Rubin example allocates)."""
        cols = max(32, _pow2ceil(need))
        return cols if cols <= 512 else TMEM_COLS_SM107


BlockScaledPlanK64 = (
    BlockScaledPlanSM107  # the sm_107 MXFP8 plan: its format hooks are the base's
)


class BlockScaledPlanNVFP4(BlockScaledPlan):
    """e2m1 x e2m1 with e4m3 block scales per 16 elements: the sm_100 / sm_103 ``kind::mxf4nvf4`` instruction, K = 64."""

    IN_FMT = "nvfp4"
    A_DT = FP4_DTYPE
    B_DT = FP4_DTYPE
    SF_DT = E4M3_DTYPE
    SF_VEC = SF_VEC["nvfp4"]
    INST_K = 64


class BlockScaledPlanNVFP4K128(BlockScaledPlanSM107):
    """e2m1 x e2m1 with e4m3 block scales per 16: the sm_107 ``kind::mxf4nvf4`` instruction, K = 128 (eight scales per
    row and step)."""

    IN_FMT = "nvfp4_k128"
    A_DT = FP4_DTYPE
    B_DT = FP4_DTYPE
    SF_DT = E4M3_DTYPE
    SF_VEC = SF_VEC["nvfp4_k128"]
    INST_K = 128


class BlockScaledPlanMXFP4(BlockScaledPlan):
    """e2m1 x e2m1 with UE8M0 block scales per 32 elements: the sm_100 / sm_103 ``kind::mxf4`` instruction, K = 64."""

    IN_FMT = "mxfp4"
    A_DT = FP4_DTYPE
    B_DT = FP4_DTYPE
    SF_DT = E8M0_DTYPE
    SF_VEC = SF_VEC["mxfp4"]
    INST_K = 64


class BlockScaledPlanMXFP4K128(BlockScaledPlanSM107):
    """e2m1 x e2m1 with UE8M0 block scales per 32: the sm_107 ``kind::mxf4nvf4`` instruction at that scale, K = 128 (four
    scales per row and step)."""

    IN_FMT = "mxfp4_k128"
    A_DT = FP4_DTYPE
    B_DT = FP4_DTYPE
    SF_DT = E8M0_DTYPE
    SF_VEC = SF_VEC["mxfp4_k128"]
    INST_K = 128


PLANS = {
    "mxfp8": BlockScaledPlan,
    "mxfp8_k64": BlockScaledPlanK64,
    "nvfp4": BlockScaledPlanNVFP4,
    "nvfp4_k128": BlockScaledPlanNVFP4K128,
    "mxfp4": BlockScaledPlanMXFP4,
    "mxfp4_k128": BlockScaledPlanMXFP4K128,
}


def fp4_view(t: cute.Tensor) -> cute.Tensor:
    """The byte-packed ``(rows, K / 2, L)`` uint8 operand (two e2m1 values per byte, K contiguous) as the ``(rows, K, L)`` fp4
    tensor the block-scaled TMA reads: the same bytes, the row and batch strides counted in elements (a view, no data moves)."""
    s0, _, s2 = t.layout.stride
    ptr = cute.recast_ptr(t.iterator, dtype=FP4_DTYPE)
    return cute.make_tensor(
        ptr,
        cute.make_layout(
            (t.shape[0], t.shape[1] * 2, t.shape[2]), stride=(s0 * 2, 1, s2 * 2)
        ),
    )


def sf_view(sf: cute.Tensor, rows, k, l, vec: int, sf_dtype=E8M0_DTYPE):
    """The flat scale-factor buffer (uint8 bytes of UE8M0) as the (rows, k, l) scale tensor the block-scaled TMA reads: the
    128x4 swizzled layout, i.e. tiles of 128 rows x 4 K-blocks (512 B; row r, block j inside a tile at byte
    ``(r % 32) * 16 + (r // 32) * 4 + j``), K-tiles consecutive, row-tiles strided by the K-tiles of the *whole* K. The
    ``l`` mode is the K chunk of the split class (``k`` elements each, a whole number of ``4 * vec``-element K-tiles):
    chunk ``c`` starts ``c * k / (4 vec)`` K-tiles in. ``vec`` consecutive elements share one scale (stride 0)."""
    mt = cute.ceil_div(rows, SF_ATOM_ROWS)
    kt = cute.ceil_div(k, vec * SF_ATOM_KBLOCKS)
    ptr = cute.recast_ptr(sf.iterator, dtype=sf_dtype)
    layout = cute.make_layout(
        (((32, 4), mt), ((vec, SF_ATOM_KBLOCKS), kt), l),
        stride=(
            ((16, 4), SF_ATOM_BYTES * kt * l),
            ((0, 1), SF_ATOM_BYTES),
            SF_ATOM_BYTES * kt,
        ),
    )
    return cute.make_tensor(ptr, layout)


def _append_mn_broadcast_mode(smem_layout: cute.Layout) -> cute.Layout:
    """The compact one-stage scale-factor smem layout ``(((AtomMN, RestMN), (AtomK, RestK)), MMA_MN, MMA_K, STAGE)`` with a
    stride-0 mode of 4 appended to its MN atom. The ``4x32x128b`` copy atom has no broadcast mode of its own, so for the
    wider K step the source partition is formed on this broadcast view (NVIDIA's Rubin block-scaled example does the
    same); a layout manipulation, no data moves."""
    mn = cute.get(smem_layout, mode=[0, 0])
    mn = cute.append(mn, cute.make_layout((4), stride=(0)))
    layout = cute.append(cute.group_modes(mn, 0), cute.get(smem_layout, mode=[0, 1]))
    layout = cute.append(cute.group_modes(layout, 0), cute.get(smem_layout, mode=[1]))
    layout = cute.append(layout, cute.get(smem_layout, mode=[2]))
    return cute.append(layout, cute.get(smem_layout, mode=[3]))


@cute.jit
def s2t_copy_and_partition(
    sSF: cute.Tensor,
    tSF: cute.Tensor,
    cta_group: cutlass.Constexpr,
    broadcast: cutlass.Constexpr = False,
):
    """The smem -> TMEM copy of one stage of scale factors (``tcgen05.cp 4x32x128b``): the tiled copy, the smem descriptor
    partition (all stages) and the TMEM partition. ``broadcast``: the sm_107 plan's source partition on the MN-broadcast
    view of the smem tensor (``_append_mn_broadcast_mode``)."""
    tCsSF = cute.filter_zeros(sSF)
    tCtSF = cute.filter_zeros(tSF)
    atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(cta_group), sSF.element_type)
    tiled_copy = tcgen05.make_s2t_copy(atom, tCtSF)
    thr = tiled_copy.get_slice(0)
    src = tCsSF
    if cutlass.const_expr(broadcast):
        src = cute.make_tensor(tCsSF.iterator, _append_mn_broadcast_mode(tCsSF.layout))
    tCsSF_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy, thr.partition_S(src))
    tCtSF_s2t = thr.partition_D(tCtSF)
    return tiled_copy, tCsSF_s2t, tCtSF_s2t


@cute.jit
def blockscaled_mma_fold(
    lowering,
    st,
    k_tile_cnt: Int32,
    is_leader_cta,
    n_tile: Int32,
    tiled_mma: cute.TiledMma,
    ab_consumer,
    acc_pipeline,
    acc_state,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCtAcc_base: cute.Tensor,
    acc_tmem_ptr,
    tCtSFA: cute.Tensor,
    tCtSFB: cute.Tensor,
    tiled_copy_sfa,
    tCsSFA_s2t,
    tCtSFA_s2t,
    tiled_copy_sfb,
    tCsSFB_s2t,
    tCtSFB_s2t,
    tiled_mma_bkeep=None,
    tiled_mma_breuse=None,
):
    """One ``kstep`` fold (a tile, or one chunk of a tile) of the block-scaled body into the accumulator stage ``acc_state``
    points at (``blockscaled_mma_loop`` for the issue order), then the stage's commit to the epilogue. Returns the
    participants it advanced."""
    tn = st.cta_tile_shape_mnk[1]
    sfb_col0 = st.num_acc_tmem_cols + st.num_sfa_tmem_cols
    tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
    tCtSFB_mma = tCtSFB
    if cutlass.const_expr(tn == 192):
        offset = (
            Int32(2) if n_tile % 2 == 1 else Int32(0)
        )  # odd tile: skip the atom's first 64 rows
        tCtSFB_mma = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + sfb_col0 + offset, dtype=st.sf_dtype),
            tCtSFB.layout,
        )
    elif cutlass.const_expr(tn == 64):
        offset = Int32((n_tile % 2) * 2)  # second half of the shared atom
        tCtSFB_mma = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + sfb_col0 + offset, dtype=st.sf_dtype),
            tCtSFB.layout,
        )
    # tn < 64 (the swapped decode records): a single N tile (acceptance: all tokens fit it), so its scale factors are the
    # atom's first rows and the TMEM window needs no shift
    ab_consumer.reset()
    peek_full = cutlass.Boolean(1)
    if is_leader_cta:
        peek_full = ab_consumer.try_wait()
    if is_leader_cta:
        acc_pipeline.producer_acquire(
            acc_state
        )  # the epilogue has drained this TMEM buffer
    for k_tile in range(k_tile_cnt):  # blocks ascending (the lowering's outer loop)
        if is_leader_cta:
            handle = ab_consumer.wait_and_advance(peek_full)
            stage = (None, None, None, None, handle.index)
            cute.copy(
                tiled_copy_sfa, tCsSFA_s2t[stage], tCtSFA_s2t
            )  # this block's scale factors -> TMEM
            cute.copy(tiled_copy_sfb, tCsSFB_s2t[stage], tCtSFB_s2t)
            for (
                j
            ) in lowering.inner_steps():  # the lowering's issue order inside a block
                acc_on = lowering.accumulate(
                    k_tile, j
                )  # off on the fold's first step only
                if cutlass.const_expr(st.breuse):
                    for h, mma_h in (
                        (0, tiled_mma_bkeep),
                        (1, tiled_mma_breuse),
                    ):  # the two 256-row halves, one B fragment
                        mma_h.set(tcgen05.Field.ACCUMULATE, acc_on)
                        mma_h.set(tcgen05.Field.SFA, tCtSFA[(None, h, j)].iterator)
                        mma_h.set(tcgen05.Field.SFB, tCtSFB_mma[(None, 0, j)].iterator)
                        cute.gemm(
                            mma_h,
                            tCtAcc[(None, h, 0)],
                            tCrA[(None, h, j, handle.index)],
                            tCrB[(None, 0, j, handle.index)],
                            tCtAcc[(None, h, 0)],
                        )  # one fold step of half the tile's rows
                else:
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, acc_on)
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, j)].iterator)
                    tiled_mma.set(
                        tcgen05.Field.SFB, tCtSFB_mma[(None, None, j)].iterator
                    )
                    crd = (None, None, j, handle.index)
                    cute.gemm(
                        tiled_mma, tCtAcc, tCrA[crd], tCrB[crd], tCtAcc
                    )  # one fold step: MMA(D, A, SFA, B, SFB)
            handle.release()
            peek_full = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_full = ab_consumer.try_wait()
    if is_leader_cta:
        acc_pipeline.producer_commit(
            acc_state
        )  # accumulator complete: hand to the epilogue
    acc_state.advance()
    return ab_consumer, acc_state


@cute.jit
def blockscaled_mma_loop(
    lowering,
    st,
    k_tile_cnt: Int32,
    is_leader_cta,
    tile_sched,
    tiled_mma: cute.TiledMma,
    ab_consumer,
    acc_pipeline,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCtAcc_base: cute.Tensor,
    acc_tmem_ptr,
    tCtSFA: cute.Tensor,
    tCtSFB: cute.Tensor,
    sSFA: cute.Tensor,
    sSFB: cute.Tensor,
    tiled_mma_bkeep=None,
    tiled_mma_breuse=None,
    chunks=1,
    cc: cutlass.Constexpr = False,
):
    """The ``kstep`` fold issued by ``MainloopBlock.lowering()`` (``canon.BlockedFold``): blocks (= smem stages, k-tiles
    ascending) of ``inner`` block-scaled instructions ascending, ``ACCUMULATE`` off on the fold's first step only
    (``D_0 = +0``). Before a block's instructions its scale factors are copied smem -> TMEM (``tcgen05.cp``, in the tcgen05
    issue order, so the instructions of the previous block have consumed the previous copy); each instruction gets the
    SFA / SFB TMEM slices of its K step. One ``cute.gemm`` is one opaque step of the spec, scale factors included. The 64-
    and 192-wide N tiles read their scale factors from a window of the loaded SFB atom(s): a TMEM column shift of 2 per 64
    rows (placement, decided per tile). The B-reuse record (``st.breuse``) issues two instructions per step, one per
    256-row half of the tile (``tCrA`` / ``tCtSFA`` / ``tCtAcc`` mode 1), on the same B fragment: the first keeps B in
    the collector buffer (``tiled_mma_bkeep``, FILL), the second consumes it (``tiled_mma_breuse``, LASTUSE); each half is
    its own accumulator with the same K order from +0, so every output element's fold is unchanged. ``cc`` (the in-CTA
    chunk fold, ``Knobs.cta_chunks``, static) with ``chunks`` its runtime count: ``k_tile_cnt`` is the k-tiles of ONE chunk
    and the fold is issued once per chunk, chunks ascending, each from +0 into the next accumulator stage and committed to
    the epilogue, which folds the chunk partials in order (``blocks/epilogue.py``)."""
    assert cute.size(tCrA, mode=[2]) == lowering.inner, (
        "one smem stage must hold exactly the lowering's inner steps"
    )
    assert cute.size(tCrA, mode=[1]) == (2 if st.breuse else 1), (
        "two instructions along M for the B-reuse record only"
    )
    tiled_copy_sfa, tCsSFA_s2t, tCtSFA_s2t = s2t_copy_and_partition(
        sSFA, tCtSFA, st.cta_group, st.S2T_BROADCAST
    )
    tiled_copy_sfb, tCsSFB_s2t, tCtSFB_s2t = s2t_copy_and_partition(
        sSFB, tCtSFB, st.cta_group, st.S2T_BROADCAST
    )
    acc_state = pipeline.make_pipeline_state(
        pipeline.PipelineUserType.Producer, st.num_acc_stage
    )
    work_tile = tile_sched.initial_work_tile_info()
    while work_tile.is_valid_tile:
        n_tile = work_tile.tile_idx[1]
        if cutlass.const_expr(not cc):
            ab_consumer, acc_state = blockscaled_mma_fold(
                lowering,
                st,
                k_tile_cnt,
                is_leader_cta,
                n_tile,
                tiled_mma,
                ab_consumer,
                acc_pipeline,
                acc_state,
                tCrA,
                tCrB,
                tCtAcc_base,
                acc_tmem_ptr,
                tCtSFA,
                tCtSFB,
                tiled_copy_sfa,
                tCsSFA_s2t,
                tCtSFA_s2t,
                tiled_copy_sfb,
                tCsSFB_s2t,
                tCtSFB_s2t,
                tiled_mma_bkeep,
                tiled_mma_breuse,
            )
        else:
            for _c in cutlass.range(
                0, chunks, 1, unroll=1
            ):  # chunks ascending, each a fold from +0 into the next stage
                ab_consumer, acc_state = blockscaled_mma_fold(
                    lowering,
                    st,
                    k_tile_cnt,
                    is_leader_cta,
                    n_tile,
                    tiled_mma,
                    ab_consumer,
                    acc_pipeline,
                    acc_state,
                    tCrA,
                    tCrB,
                    tCtAcc_base,
                    acc_tmem_ptr,
                    tCtSFA,
                    tCtSFB,
                    tiled_copy_sfa,
                    tCsSFA_s2t,
                    tCtSFA_s2t,
                    tiled_copy_sfb,
                    tCsSFB_s2t,
                    tCtSFB_s2t,
                    tiled_mma_bkeep,
                    tiled_mma_breuse,
                )
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()
    acc_pipeline.producer_tail(acc_state)
