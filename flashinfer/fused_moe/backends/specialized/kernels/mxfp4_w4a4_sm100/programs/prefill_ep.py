# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# mypy: ignore-errors
# (CuTe DSL kernel bodies: DSL scalar types such as Int32 annotate traced parameters.)

"""Blocked pipeline for large expert-parallel calls.

MXFP4 x MXFP4 (W4A4) routed MoE (SwiGLU) for SM100/SM103 in CuTe DSL.

Pipeline (one @cute.jit host function, six launches):
  1. route_quant : per token: MXFP4-quantise the BF16 row (required contract rule) into a compact
                   buffer; DeepSeek-V3 routing (mode 0) or read precomputed ids (mode 2); per local
                   assignment take a slot in its expert with an atomic counter.
  2. scan        : per-expert 128-row padded segments, tile -> expert map, counter reset.
  3. scatter     : copy each token's packed row + scales to its expert-sorted rows (scales written in
                   the tcgen05 SF atom layout).
  4. gemm1       : grouped block-scaled tcgen05 GEMM (kind::mxf4, UE8M0 / 32), W13 rows interleaved
                   [64 up | 64 gate] per 128-wide N tile; epilogue = SwiGLU + MXFP4 re-quantisation.
  5. gemm2       : grouped block-scaled GEMM with W2, BF16 per-assignment rows.
  6. finalize    : per token, fp32 routing-weighted sum of its K rows -> BF16 output.
"""

import functools

import torch

from ._plan import Plan
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu import OperandMajorMode
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

F32 = cutlass.Float32
I32 = cutlass.Int32
U32 = cutlass.Uint32
U8 = cutlass.Uint8
BF16 = cutlass.BFloat16
FP4 = cutlass.Float4E2M1FN
SF_T = cutlass.Float8E8M0FNU

INV6_BITS = 0x3E2AAAAB  # float32(1/6)
LOG2E = 1.4426950408889634
BIG_TILE_MIN_ASSIGN = 65536  # T * top_k at/above which 128x256 GEMM tiles are used
USE_PDL = True
G2_EARLY_B = (
    True  # GEMM2: first tile's W2/SFB TMA loads issued before the dependency wait
)
PARTIAL_A_ROWS = (
    32  # 0 disables; otherwise load only valid A rows in this many-row TMA boxes
)
USE_FUSED = False
SMALL_T = 4  # T at/below which routing+scan+quant run as one single-CTA kernel
C2_L2_KEEP = True
C2_DISCARD_SKIP_MIN_BYTES = 40 << 20
C2_DISCARD_SKIP_MAX_BYTES = 128 << 20
A1_L2_KEEP = True


# ----------------------------------------------------------------------------------------------
# small PTX helpers
# ----------------------------------------------------------------------------------------------
@dsl_user_op
def i32_as_f32(x, *, loc=None, ip=None):
    return F32(
        llvm.inline_asm(
            T.f32(),
            [I32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def f32_as_i32(x, *, loc=None, ip=None):
    return I32(
        llvm.inline_asm(
            T.i32(),
            [F32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def cvt_e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
    """8 fp32 -> 8 E2M1 codes packed in a u32 (element 0 in the lowest nibble), RNE + satfinite."""
    args = [F32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3, v4, v5, v6, v7)]
    return I32(
        llvm.inline_asm(
            T.i32(),
            args,
            "{\n"
            ".reg .b8 b0, b1, b2, b3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;\n"
            "mov.b32 $0, {b0, b1, b2, b3};\n"
            "}",
            "=r,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def ld_acquire_gpu_i32(ptr, *, loc=None, ip=None):
    """ld.acquire.gpu.global.b32 (plain acquire load; no RMW traffic while polling)."""
    return I32(
        llvm.inline_asm(
            T.i32(),
            [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def st_global_v4_evict_last(ptr, a, b, c, d, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)]
        + [I32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "{\n"
        ".reg .b64 pol;\n"
        "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
        "st.global.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, pol;\n"
        "}",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def discard_l2_line(ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "discard.global.L2 [$0], 128;",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def mx_scale_exp(amax: F32):
    """UE8M0 exponent of the pinned rule: ceil(log2(amax * f32(1/6))) clamped to [-127, 127]."""
    sf = amax * i32_as_f32(I32(INV6_BITS))
    b = f32_as_i32(sf)
    ex = (b >> 23) & 0xFF
    man = b & 0x7FFFFF
    e = ex - 126
    if man == 0:
        e = ex - 127
    if ex == 0:
        e = I32(-127)
        if man > 0x400000:
            e = I32(-126)
    if e > 127:
        e = I32(127)
    return e


@cute.jit
def pow2_neg(e: I32):
    """2^-e as fp32 (exact) for e in [-127, 127]."""
    bits = (127 - e) << 23
    if e == 127:
        bits = I32(0x400000)
    return i32_as_f32(bits)


@cute.jit
def sf_atom_offset(row: I32, col: I32, num_k_atoms: cutlass.Constexpr):
    """Byte offset of scale (row, col) in the tcgen05 SF atom layout (128 rows x 4 cols / 512 B)."""
    return (
        (row >> 7) * (num_k_atoms * 512)
        + (col >> 2) * 512
        + (row & 31) * 16
        + ((row >> 5) & 3) * 4
        + (col & 3)
    )


# ----------------------------------------------------------------------------------------------
# Grouped block-scaled GEMM (A: expert-sorted rows, padded per expert to 128; B: [EL, N, K]).
# Persistent: each CTA walks tiles bid, bid + grid, ... over (valid m tile, n tile); TMA warp,
# MMA warp and 4 epilogue warps run decoupled through an AB smem ring and a 2-deep TMEM
# accumulator ring, so one tile's epilogue overlaps the next tile's loads/MMAs.
# ----------------------------------------------------------------------------------------------
@dsl_user_op
def ld_acquire_i32_lb(ptr, *, loc=None, ip=None):
    """ld.acquire.gpu.global.b32: coherent read of the prologue's tile map before the PDL wait."""
    return I32(
        llvm.inline_asm(
            T.i32(),
            [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


class GroupedMxf4Gemm:
    def __init__(self, N, K, EL, swiglu, tile_n=128, partial_a=False, pa_rows=32):
        self.N = N
        self.K = K
        self.EL = EL
        self.swiglu = swiglu
        self.tile_m = 128
        self.partial_a = partial_a
        self.pa_rows = pa_rows
        assert not partial_a or (
            pa_rows >= 8
            and pa_rows <= self.tile_m
            and pa_rows % 8 == 0
            and self.tile_m % pa_rows == 0
        )
        self.tile_n = tile_n
        self.epi_n = 128
        self.n_epi = tile_n // self.epi_n
        self.tile_k = 256 if K % 256 == 0 else 128
        self.mma_inst_tile_k = self.tile_k // 64
        stage_bytes = (
            self.tile_m * self.tile_k // 2
            + self.tile_n * self.tile_k // 2
            + self.tile_m * self.tile_k // 32
            + max(self.tile_n, 128) * self.tile_k // 32
        )
        smem_cap = 232448 - 4096
        self.c_stage_bytes = 0 if swiglu else self.tile_m * self.epi_n * 2
        self.num_ab_stage = max(
            2, min(10, (smem_cap - self.c_stage_bytes) // stage_bytes)
        )
        self.epi_warps = (0, 1, 2, 3)
        self.mma_warp = 4
        self.tma_warp = 5
        self.threads = 192
        self.num_tmem_cols = 512
        self.num_sfa_cols = (self.tile_m // 32) * self.mma_inst_tile_k
        self.num_sfb_cols = (max(self.tile_n, 128) // 32) * self.mma_inst_tile_k
        self.num_sf_cols = self.num_sfa_cols + self.num_sfb_cols
        # N=256: two logical accumulators at columns 0 and 256 - sf_cols overlap by sf_cols columns
        # (SF lives in the last sf_cols columns); the epilogue reads the overlapped half first and
        # releases the accumulator before reading the other half.
        self.overlap = tile_n == 256
        self.num_acc_stage = 1 if self.overlap else 2
        self.acc_stride_cols = (256 - self.num_sf_cols) if self.overlap else self.tile_n
        self.num_acc_cols = (
            (512 - self.num_sf_cols) if self.overlap else 2 * self.tile_n
        )
        self.n_tiles = N // self.tile_n
        self.discard_a = False
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=self.threads
        )

    def launch(
        self,
        a_u8,
        sfa_u8,
        b_u8,
        sfb_u8,
        tile_expert,
        ntiles,
        ecnt,
        ebase,
        o0,
        o1,
        grid_x,
        stream,
    ):
        """Called while tracing the outer @cute.jit function."""
        M_pad = a_u8.shape[0]
        N, K, EL = self.N, self.K, self.EL
        a_ptr = cute.recast_ptr(a_u8.iterator, dtype=FP4)
        b_ptr = cute.recast_ptr(b_u8.iterator, dtype=FP4)
        sfa_ptr = cute.recast_ptr(sfa_u8.iterator, dtype=SF_T)
        sfb_ptr = cute.recast_ptr(sfb_u8.iterator, dtype=SF_T)
        a_tensor = cute.make_tensor(
            a_ptr,
            cute.make_ordered_layout((cute.assume(M_pad, 128), K, 1), order=(1, 0, 2)),
        )
        # weights pre-blocked in setup: (128-row block, k-step) chunks are contiguous
        KT = K // self.tile_k
        b_tensor = cute.make_tensor(
            b_ptr,
            cute.make_layout(
                (N, (self.tile_k, KT), EL),
                stride=(self.tile_k, (1, N * self.tile_k), N * K),
            ),
        )
        sfa_tensor = cute.make_tensor(
            sfa_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, 32)
        )
        sfb_tensor = cute.make_tensor(
            sfb_ptr, blockscaled_utils.tile_atom_to_shape_SF((N, K, EL), 32)
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            FP4,
            FP4,
            OperandMajorMode.K,
            OperandMajorMode.K,
            SF_T,
            32,
            tcgen05.CtaGroup.ONE,
            (self.tile_m, self.tile_n),
        )
        self.mma_tiler = (self.tile_m, self.tile_n, self.tile_k)
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, FP4, self.num_ab_stage
        )
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, FP4, self.num_ab_stage
        )
        sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, 32, self.num_ab_stage
        )
        sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, 32, self.num_ab_stage
        )
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))
        sfb_smem_layout = cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))

        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), tiled_mma.thr_id)
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB((1, 1), tiled_mma.thr_id)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a_tensor,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_tensor,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa_tensor,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.num_tma_load_bytes = (
            cute.size_in_bytes(FP4, a_smem_layout)
            + cute.size_in_bytes(FP4, b_smem_layout)
            + cute.size_in_bytes(SF_T, sfa_smem_layout)
            + cute.size_in_bytes(SF_T, sfb_smem_layout)
        )
        # Partial A uses smaller row boxes over the same swizzled stage. The base transaction
        # count excludes A; the exact number of A-box bytes is added per work tile.
        PR = self.pa_rows
        a_partial_layout = cute.make_composed_layout(
            a_smem_layout_staged.inner,
            0,
            cute.make_layout((PR, self.tile_k), stride=(self.tile_k, 1)),
        )
        tma_atom_a_partial, tma_tensor_a_partial = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            a_tensor,
            a_partial_layout,
            (PR, self.tile_k),
        )
        self.a_chunk_bytes = PR * self.tile_k // 2
        if self.partial_a:
            self.num_tma_load_bytes -= cute.size_in_bytes(FP4, a_smem_layout)

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(a_smem_layout_staged.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(b_smem_layout_staged.outer)], 1024
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfa_smem_layout_staged)], 1024
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfb_smem_layout_staged)], 1024
            ]

        @cute.struct
        class SharedStorageC:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(a_smem_layout_staged.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(b_smem_layout_staged.outer)], 1024
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfa_smem_layout_staged)], 1024
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfb_smem_layout_staged)], 1024
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[U32, self.tile_m * self.epi_n // 2], 1024
            ]

        self.shared_storage = SharedStorage if self.swiglu else SharedStorageC

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
            tile_expert,
            ntiles,
            ecnt,
            ebase,
            o0,
            o1,
            tma_atom_a_partial,
            tma_tensor_a_partial,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tile_expert: cute.Tensor,
        ntiles: cute.Tensor,
        ecnt: cute.Tensor,
        ebase: cute.Tensor,
        o0: cute.Tensor,
        o1: cute.Tensor,
        tma_atom_a_partial: cute.CopyAtom,
        mA_partial: cute.Tensor,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        # with G2_EARLY_B, GEMM1 releases GEMM2 only after its own dependency wait, so GEMM2's
        # pre-wait reads of the tile map see the completed prologue
        if cutlass.const_expr(not (self.swiglu and G2_EARLY_B)):
            cute.arch.griddepcontrol_launch_dependents()

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )

        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epi_warps[0],
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sC = None
        if cutlass.const_expr(not self.swiglu):
            sC = storage.sC.get_tensor(
                cute.make_layout(
                    (self.tile_m, self.epi_n // 2), stride=(self.epi_n // 2, 1)
                )
            )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gSFB_nkl = cute.local_tile(
            mSFB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma.partition_B(gSFB_nkl)

        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)
        # Partial-row TMA partitions over the same swizzled A stage. The chunk coordinate is
        # folded into the GMEM M-tile index and kept explicit in the SMEM stage view.
        sA_partial = cute.make_tensor(
            sA.iterator,
            cute.make_layout(
                (
                    self.pa_rows,
                    self.tile_k,
                    self.tile_m // self.pa_rows,
                    self.num_ab_stage,
                ),
                stride=(
                    self.tile_k,
                    1,
                    self.pa_rows * self.tile_k,
                    self.tile_m * self.tile_k,
                ),
            ),
        )
        gA_partial = cute.local_tile(
            mA_partial, (self.pa_rows, self.tile_k), (None, None, None)
        )
        tAsA_partial, tAgA_partial = cpasync.tma_partition(
            tma_atom_a_partial,
            0,
            cute.make_layout(1),
            cute.group_modes(sA_partial, 0, 2),
            cute.group_modes(gA_partial, 0, 2),
        )

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        if cutlass.const_expr(self.overlap):
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        self.acc_stride_cols * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )

        pipeline_init_wait(cluster_shape_mn=(1, 1))

        # TMEM: warp 0 allocates, every thread of the CTA syncs on the same barrier instruction
        tmem.allocate(self.num_tmem_cols)
        tmem.wait_for_alloc()
        acc_tmem_ptr = tmem.retrieve_ptr(F32)
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

        n_pre = min(self.K // self.tile_k, self.num_ab_stage)
        if cutlass.const_expr((not self.swiglu) and G2_EARLY_B):
            # W2 / SFB are setup constants and the tile map was completed before GEMM1 released
            # this grid: issue the first tile's B loads now; A2 / SFA2 follow after the wait on
            # the same stage barriers (each stage still expects all of its bytes)
            if warp_idx == self.tma_warp:
                ntl0 = ld_acquire_i32_lb(ntiles.iterator)
                if bidx < ntl0 * self.n_tiles:
                    m0 = bidx // self.n_tiles
                    n0 = bidx - m0 * self.n_tiles
                    ex0 = ld_acquire_i32_lb(tile_expert.iterator + m0) & 0xFFFF
                    pre_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_ab_stage
                    )
                    tBgB_0 = tBgB[(None, n0, None, ex0)]
                    tBgSFB_0 = tBgSFB[(None, n0, None, ex0)]
                    for kp in cutlass.range_constexpr(n_pre):
                        ab_pipeline.producer_acquire(pre_state)
                        bar0 = ab_pipeline.producer_get_barrier(pre_state)
                        cute.copy(
                            tma_atom_b,
                            tBgB_0[(None, kp)],
                            tBsB[(None, pre_state.index)],
                            tma_bar_ptr=bar0,
                        )
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB_0[(None, kp)],
                            tBsSFB[(None, pre_state.index)],
                            tma_bar_ptr=bar0,
                        )
                        pre_state.advance()
        # PDL: everything above overlapped the previous kernel; its outputs are read below
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.swiglu and G2_EARLY_B):
            cute.arch.griddepcontrol_launch_dependents()
        total_tiles = ntiles[0] * self.n_tiles
        if cutlass.const_expr(self.discard_a):
            if warp_idx < self.mma_warp:
                lines = ntiles[0] * self.tile_m * (o1.shape[1] // 128)
                for li in cutlass.range(bidx * 128 + tidx, lines, nblk * 128, unroll=1):
                    discard_l2_line(o1.iterator + cutlass.Int64(li) * 128)

        # ---------------- TMA producer warp ----------------
        if warp_idx == self.tma_warp:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            info_next = I32(0)
            if bidx < total_tiles:
                info_next = tile_expert[bidx // self.n_tiles]
            for tile in cutlass.range(bidx, total_tiles, nblk, unroll=1):
                m_tile = tile // self.n_tiles
                n_tile = tile - m_tile * self.n_tiles
                info = info_next
                if tile + nblk < total_tiles:
                    info_next = tile_expert[(tile + nblk) // self.n_tiles]
                expert = info & 0xFFFF
                tAgA_s = tAgA[(None, m_tile, None, 0)]
                tBgB_s = tBgB[(None, n_tile, None, expert)]
                tAgSFA_s = tAgSFA[(None, m_tile, None, 0)]
                tBgSFB_s = tBgSFB[(None, n_tile, None, expert)]
                n_a_boxes = ((info >> 16) + (self.pa_rows - 1)) // self.pa_rows
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    full_k = cutlass.Boolean(
                        True
                    )  # False: stage acquired + B/SFB issued pre-wait
                    if cutlass.const_expr((not self.swiglu) and G2_EARLY_B):
                        full_k = (tile != bidx) | (k_tile >= n_pre)
                    if full_k:
                        ab_pipeline.producer_acquire(ab_producer_state)
                    bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    if cutlass.const_expr(self.partial_a):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_expect_tx(
                                bar, n_a_boxes * self.a_chunk_bytes
                            )
                        for c in cutlass.range(n_a_boxes, unroll=1):
                            cute.copy(
                                tma_atom_a_partial,
                                tAgA_partial[
                                    (
                                        None,
                                        m_tile * (self.tile_m // self.pa_rows) + c,
                                        k_tile,
                                        0,
                                    )
                                ],
                                tAsA_partial[(None, c, ab_producer_state.index)],
                                tma_bar_ptr=bar,
                            )
                    else:
                        cute.copy(
                            tma_atom_a,
                            tAgA_s[(None, k_tile)],
                            tAsA[(None, ab_producer_state.index)],
                            tma_bar_ptr=bar,
                        )
                    if full_k:
                        cute.copy(
                            tma_atom_b,
                            tBgB_s[(None, k_tile)],
                            tBsB[(None, ab_producer_state.index)],
                            tma_bar_ptr=bar,
                        )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_s[(None, k_tile)],
                        tAsSFA[(None, ab_producer_state.index)],
                        tma_bar_ptr=bar,
                    )
                    if full_k:
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB_s[(None, k_tile)],
                            tBsSFB[(None, ab_producer_state.index)],
                            tma_bar_ptr=bar,
                        )
                    ab_producer_state.advance()
            ab_pipeline.producer_tail(ab_producer_state)

        # ---------------- MMA warp ----------------
        if warp_idx == self.mma_warp:
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.num_acc_cols, dtype=SF_T)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                32,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_acc_cols + self.num_sfa_cols, dtype=SF_T
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                32,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

            copy_atom_s2t = cute.make_copy_atom(
                tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), SF_T
            )
            tCsSFA_compact = cute.filter_zeros(sSFA)
            tCtSFA_compact = cute.filter_zeros(tCtSFA)
            tiled_copy_s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_compact)
            thr_copy_s2t_sfa = tiled_copy_s2t_sfa.get_slice(0)
            tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(
                tiled_copy_s2t_sfa, thr_copy_s2t_sfa.partition_S(tCsSFA_compact)
            )
            tCtSFA_s2t = thr_copy_s2t_sfa.partition_D(tCtSFA_compact)

            tCsSFB_compact = cute.filter_zeros(sSFB)
            tCtSFB_compact = cute.filter_zeros(tCtSFB)
            tiled_copy_s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_compact)
            thr_copy_s2t_sfb = tiled_copy_s2t_sfb.get_slice(0)
            tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(
                tiled_copy_s2t_sfb, thr_copy_s2t_sfb.partition_S(tCsSFB_compact)
            )
            tCtSFB_s2t = thr_copy_s2t_sfb.partition_D(tCtSFB_compact)

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            for tile in cutlass.range(bidx, total_tiles, nblk, unroll=1):  # noqa: B007
                acc_pipeline.producer_acquire(acc_producer_state)
                acc_buf = acc_producer_state.index
                if cutlass.const_expr(self.overlap):
                    acc_buf = acc_producer_state.phase ^ 1
                tCtAcc = tCtAcc_base[(None, None, None, acc_buf)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):  # noqa: B007
                    ab_pipeline.consumer_wait(ab_consumer_state)
                    s2t_coord = (None, None, None, None, ab_consumer_state.index)
                    cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_coord], tCtSFA_s2t)
                    cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[s2t_coord], tCtSFB_s2t)
                    tile_crd = (None, None, None, ab_consumer_state.index)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        [tCrA[tile_crd], tCtSFA],
                        [tCrB[tile_crd], tCtSFB],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        # ---------------- epilogue warps ----------------
        if warp_idx < self.mma_warp:
            copy_atom_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x128, tcgen05.Pack.NONE), F32
            )
            # 128x128 fp32 accumulator view (lane = row, column = col) at a TMEM column offset
            tiled_mma_epi = sm100_utils.make_blockscaled_trivial_tiled_mma(
                FP4,
                FP4,
                OperandMajorMode.K,
                OperandMajorMode.K,
                SF_T,
                32,
                tcgen05.CtaGroup.ONE,
                (self.tile_m, self.epi_n),
            )
            epi_acc_layout = tiled_mma_epi.make_fragment_C(
                tiled_mma_epi.partition_shape_C((self.tile_m, self.epi_n))
            ).layout
            tiled_copy_t2r = tcgen05.make_tmem_copy(
                copy_atom_t2r, cute.make_tensor(acc_tmem_ptr, epi_acc_layout)
            )
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            cC = cute.make_identity_tensor((self.tile_m, self.epi_n))
            tTR_cC = thr_copy_t2r.partition_D(
                tiled_mma_epi.get_slice(0).partition_C(cC)
            )
            tTR_rAcc = cute.make_rmem_tensor(tTR_cC.shape, F32)
            acc = cute.make_tensor(tTR_rAcc.iterator, cute.make_layout(self.epi_n))

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            info_next = I32(0)
            if bidx < total_tiles:
                info_next = tile_expert[bidx // self.n_tiles]
            for tile in cutlass.range(bidx, total_tiles, nblk, unroll=1):
                m_tile = tile // self.n_tiles
                n_tile = tile - m_tile * self.n_tiles
                info = info_next
                if tile + nblk < total_tiles:
                    info_next = tile_expert[(tile + nblk) // self.n_tiles]
                valid_rows = info >> 16
                acc_pipeline.consumer_wait(acc_consumer_state)
                if cutlass.const_expr(self.overlap):
                    buf = acc_consumer_state.phase
                    first = 1 - buf
                    t_src = thr_copy_t2r.partition_S(
                        cute.make_tensor(
                            acc_tmem_ptr
                            + (buf * self.acc_stride_cols + first * self.epi_n),
                            epi_acc_layout,
                        )
                    )
                    cute.copy(tiled_copy_t2r, t_src, tTR_rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    self.epilogue_block(
                        acc, tidx, m_tile, n_tile * 2 + first, valid_rows, o0, o1, sC
                    )
                    t_src2 = thr_copy_t2r.partition_S(
                        cute.make_tensor(
                            acc_tmem_ptr
                            + (buf * self.acc_stride_cols + buf * self.epi_n),
                            epi_acc_layout,
                        )
                    )
                    cute.copy(tiled_copy_t2r, t_src2, tTR_rAcc)
                    self.epilogue_block(
                        acc, tidx, m_tile, n_tile * 2 + buf, valid_rows, o0, o1, sC
                    )
                else:
                    t_src = thr_copy_t2r.partition_S(
                        cute.make_tensor(
                            acc_tmem_ptr
                            + acc_consumer_state.index * self.acc_stride_cols,
                            epi_acc_layout,
                        )
                    )
                    cute.copy(tiled_copy_t2r, t_src, tTR_rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    self.epilogue_block(
                        acc, tidx, m_tile, n_tile, valid_rows, o0, o1, sC
                    )

        # all roles done (MMA warp's producer_tail waited for the last accumulator release)
        cute.arch.barrier()
        if warp_idx == self.epi_warps[0]:
            tmem.relinquish_alloc_permit()
            tmem.free(acc_tmem_ptr)

    @cute.jit
    def epilogue_block(
        self,
        acc: cute.Tensor,
        tidx: I32,
        m_tile: I32,
        nb: I32,
        valid_rows: I32,
        o0: cute.Tensor,
        o1: cute.Tensor,
        sC,
    ):
        # nb = index of the 128-wide output column block held in acc
        if cutlass.const_expr(self.swiglu):
            if tidx < valid_rows:
                self.epilogue_swiglu_quant(acc, m_tile * self.tile_m + tidx, nb, o0, o1)
        else:
            self.epilogue_store_bf16_staged(acc, tidx, m_tile, nb, valid_rows, o0, sC)

    @cute.jit
    def epilogue_swiglu_quant(
        self,
        acc: cute.Tensor,
        row: I32,
        n_tile: I32,
        a2: cute.Tensor,
        sfa2: cute.Tensor,
    ):
        # acc[0:64] = up rows, acc[64:128] = gate rows of intermediate cols [64*n_tile, 64*n_tile+64)
        half = self.epi_n // 2
        act = cute.make_rmem_tensor((half,), F32)
        for c in cutlass.range_constexpr(half):
            g = acc[half + c]
            u = acc[c]
            act[c] = (
                g * cute.arch.rcp_approx(F32(1.0) + cute.arch.exp2(g * F32(-LOG2E))) * u
            )
        I_half = a2.shape[1]  # bytes per row = I / 2
        words_per_row = I_half // 4
        a2_u32 = cute.make_tensor(
            cute.recast_ptr(a2.iterator, dtype=U32),
            cute.make_layout((a2.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        sf_flat = cute.make_tensor(
            sfa2.iterator, cute.make_layout(sfa2.shape[0] * sfa2.shape[1])
        )
        num_k_atoms = (self.N // 2) // 128  # I/32 scale cols per row / 4
        for gi in cutlass.range_constexpr(half // 32):
            amax = F32(0.0)
            for i in cutlass.range_constexpr(32):
                v = act[gi * 32 + i]
                amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
            e = mx_scale_exp(amax)
            inv = pow2_neg(e)
            words = cute.make_rmem_tensor((4,), U32)
            for w in cutlass.range_constexpr(4):
                base = gi * 32 + w * 8
                words[w] = U32(
                    cvt_e2m1x8(
                        act[base + 0] * inv,
                        act[base + 1] * inv,
                        act[base + 2] * inv,
                        act[base + 3] * inv,
                        act[base + 4] * inv,
                        act[base + 5] * inv,
                        act[base + 6] * inv,
                        act[base + 7] * inv,
                    )
                )
            col_chunk = n_tile * (half // 32) + gi
            off = cutlass.Int64(row) * words_per_row + col_chunk * 4
            st_global_v4_evict_last(
                a2_u32.iterator + off, words[0], words[1], words[2], words[3]
            )
            sf_flat[sf_atom_offset(row, col_chunk, num_k_atoms)] = U8(e + 127)

    @cute.jit
    def epilogue_store_bf16_staged(
        self,
        acc: cute.Tensor,
        tidx: I32,
        m_tile: I32,
        n_tile: I32,
        valid_rows: I32,
        c2: cute.Tensor,
        sC: cute.Tensor,
    ):
        # thread tidx owns tile row tidx: stage it (bf16) in smem with a 16B-chunk XOR swizzle, then
        # each warp writes its own 32 rows back two rows per instruction (full 128B lines).
        nchunk = self.epi_n // 8  # 16B chunks per row
        outv = cute.make_rmem_tensor((self.epi_n,), BF16)
        outv.store(acc.load().to(BF16))
        outw = cute.recast_tensor(outv, U32)
        srow = sC[(tidx, None)]
        for j in cutlass.range_constexpr(nchunk):
            cute.autovec_copy(
                cute.local_tile(outw, (4,), (j,)),
                cute.local_tile(srow, (4,), (j ^ (tidx & (nchunk - 1)),)),
            )
        cute.arch.sync_warp()
        lane = tidx % 32
        warp = tidx // 32
        words_per_row = c2.shape[1] // 2
        c2_u32 = cute.make_tensor(
            cute.recast_ptr(c2.iterator, dtype=U32),
            cute.make_layout((c2.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        rows_per_it = 32 // nchunk
        chunk = lane % nchunk
        for it in cutlass.range_constexpr(32 // rows_per_it):
            rl = warp * 32 + it * rows_per_it + lane // nchunk
            if rl < valid_rows:
                buf = cute.make_rmem_tensor((4,), U32)
                cute.autovec_copy(
                    cute.local_tile(
                        sC[(rl, None)], (4,), (chunk ^ (rl & (nchunk - 1)),)
                    ),
                    buf,
                )
                off = (
                    cutlass.Int64(m_tile * self.tile_m + rl) * words_per_row
                    + (n_tile * nchunk + chunk) * 4
                )
                st_global_v4_evict_last(
                    c2_u32.iterator + off, buf[0], buf[1], buf[2], buf[3]
                )
        cute.arch.sync_warp()


# ----------------------------------------------------------------------------------------------
# Fused GEMM1 + GEMM2 persistent kernel (128x128x256 tiles for both GEMMs).
# Work list: all GEMM1 tiles (m-major), then all GEMM2 tiles. A GEMM2 tile of m-tile m starts
# once every GEMM1 epilogue thread of m-tile m has published its SwiGLU/MXFP4 rows (dep[m]
# counter, release/acquire + async-proxy fence before the TMA reads them). Every CTA finishes its
# GEMM1 tiles before any of its GEMM2 tiles, so the wait cannot deadlock; it removes the GEMM1
# tail imbalance and the kernel boundary between the two GEMMs.
# ----------------------------------------------------------------------------------------------
class FusedMoEGemm(GroupedMxf4Gemm):
    def __init__(self, H, I, EL):
        super().__init__(H, I, EL, swiglu=False, tile_n=128)
        assert H % 256 == 0 and I % 256 == 0
        self.H, self.I = H, I
        self.k1 = H // 256
        self.k2 = I // 256
        self.nt1 = (2 * I) // 128
        self.nt2 = H // 128
        self.N = (
            2 * I
        )  # GEMM1 output width (used by the swiglu epilogue for the SF layout)

    def _make_ab(
        self,
        a_u8,
        sfa_u8,
        b_u8,
        sfb_u8,
        N,
        K,
        tiled_mma,
        cluster_layout_vmnk,
        a_smem_layout,
        b_smem_layout,
        sfa_smem_layout,
        sfb_smem_layout,
    ):
        M_pad = a_u8.shape[0]
        a_tensor = cute.make_tensor(
            cute.recast_ptr(a_u8.iterator, dtype=FP4),
            cute.make_ordered_layout((cute.assume(M_pad, 128), K, 1), order=(1, 0, 2)),
        )
        b_tensor = cute.make_tensor(
            cute.recast_ptr(b_u8.iterator, dtype=FP4),
            cute.make_ordered_layout((N, K, self.EL), order=(1, 0, 2)),
        )
        sfa_tensor = cute.make_tensor(
            cute.recast_ptr(sfa_u8.iterator, dtype=SF_T),
            blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, 32),
        )
        sfb_tensor = cute.make_tensor(
            cute.recast_ptr(sfb_u8.iterator, dtype=SF_T),
            blockscaled_utils.tile_atom_to_shape_SF(b_tensor.shape, 32),
        )
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), tiled_mma.thr_id)
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB((1, 1), tiled_mma.thr_id)
        ta = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a_tensor,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tb = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_tensor,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tsa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa_tensor,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tsb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        return ta, tb, tsa, tsb

    def launch_fused(
        self,
        a1,
        sfa1,
        w1,
        sf1,
        a2,
        sfa2,
        w2,
        sf2,
        tile_info,
        ntiles,
        dep,
        c2,
        grid_x,
        stream,
    ):
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            FP4,
            FP4,
            OperandMajorMode.K,
            OperandMajorMode.K,
            SF_T,
            32,
            tcgen05.CtaGroup.ONE,
            (self.tile_m, self.tile_n),
        )
        self.mma_tiler = (self.tile_m, self.tile_n, self.tile_k)
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        a_sl = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, FP4, self.num_ab_stage
        )
        b_sl = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, FP4, self.num_ab_stage
        )
        sfa_sl = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, 32, self.num_ab_stage
        )
        sfb_sl = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, 32, self.num_ab_stage
        )
        a1s = cute.slice_(a_sl, (None, None, None, 0))
        b1s = cute.slice_(b_sl, (None, None, None, 0))
        sfa1s = cute.slice_(sfa_sl, (None, None, None, 0))
        sfb1s = cute.slice_(sfb_sl, (None, None, None, 0))
        g1 = self._make_ab(
            a1,
            sfa1,
            w1,
            sf1,
            2 * self.I,
            self.H,
            tiled_mma,
            cluster_layout_vmnk,
            a1s,
            b1s,
            sfa1s,
            sfb1s,
        )
        g2 = self._make_ab(
            a2,
            sfa2,
            w2,
            sf2,
            self.H,
            self.I,
            tiled_mma,
            cluster_layout_vmnk,
            a1s,
            b1s,
            sfa1s,
            sfb1s,
        )
        self.num_tma_load_bytes = (
            cute.size_in_bytes(FP4, a1s)
            + cute.size_in_bytes(FP4, b1s)
            + cute.size_in_bytes(SF_T, sfa1s)
            + cute.size_in_bytes(SF_T, sfb1s)
        )

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(a_sl.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(b_sl.outer)], 1024
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfa_sl)], 1024
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfb_sl)], 1024
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[U32, self.tile_m * self.epi_n // 2], 1024
            ]

        self.shared_storage = SharedStorage
        self.fused_kernel(
            tiled_mma,
            g1[0][0],
            g1[0][1],
            g1[1][0],
            g1[1][1],
            g1[2][0],
            g1[2][1],
            g1[3][0],
            g1[3][1],
            g2[0][0],
            g2[0][1],
            g2[1][0],
            g2[1][1],
            g2[2][0],
            g2[2][1],
            g2[3][0],
            g2[3][1],
            a_sl,
            b_sl,
            sfa_sl,
            sfb_sl,
            tile_info,
            ntiles,
            dep,
            a2,
            sfa2,
            c2,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
        )

    @cute.kernel
    def fused_kernel(
        self,
        tiled_mma: cute.TiledMma,
        ta1: cute.CopyAtom,
        mA1: cute.Tensor,
        tb1: cute.CopyAtom,
        mB1: cute.Tensor,
        tsa1: cute.CopyAtom,
        mSFA1: cute.Tensor,
        tsb1: cute.CopyAtom,
        mSFB1: cute.Tensor,
        ta2: cute.CopyAtom,
        mA2: cute.Tensor,
        tb2: cute.CopyAtom,
        mB2: cute.Tensor,
        tsa2: cute.CopyAtom,
        mSFA2: cute.Tensor,
        tsb2: cute.CopyAtom,
        mSFB2: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tile_info: cute.Tensor,
        ntiles: cute.Tensor,
        dep: cute.Tensor,
        a2_out: cute.Tensor,
        sfa2_out: cute.Tensor,
        c2: cute.Tensor,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        cute.arch.griddepcontrol_launch_dependents()
        nt1 = self.nt1
        nt2 = self.nt2

        if warp_idx == self.tma_warp:
            for atom in (ta1, tb1, tsa1, tsb1, ta2, tb2, tsa2, tsb2):
                cpasync.prefetch_descriptor(atom)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epi_warps[0],
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sC = storage.sC.get_tensor(
            cute.make_layout(
                (self.tile_m, self.epi_n // 2), stride=(self.epi_n // 2, 1)
            )
        )
        thr_mma = tiled_mma.get_slice(0)

        def partition(ta, mA, tb, mB, tsa, mSFA, tsb, mSFB):
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gB = cute.local_tile(
                mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            gSFA = cute.local_tile(
                mSFA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gSFB = cute.local_tile(
                mSFB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            tAsA, tAgA = cpasync.tma_partition(
                ta,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(thr_mma.partition_A(gA), 0, 3),
            )
            tBsB, tBgB = cpasync.tma_partition(
                tb,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gB), 0, 3),
            )
            tAsSFA, tAgSFA = cpasync.tma_partition(
                tsa,
                0,
                cute.make_layout(1),
                cute.group_modes(sSFA, 0, 3),
                cute.group_modes(thr_mma.partition_A(gSFA), 0, 3),
            )
            tBsSFB, tBgSFB = cpasync.tma_partition(
                tsb,
                0,
                cute.make_layout(1),
                cute.group_modes(sSFB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gSFB), 0, 3),
            )
            return (
                tAsA,
                tAgA,
                tBsB,
                tBgB,
                cute.filter_zeros(tAsSFA),
                cute.filter_zeros(tAgSFA),
                cute.filter_zeros(tBsSFB),
                cute.filter_zeros(tBgSFB),
            )

        p1 = partition(ta1, mA1, tb1, mB1, tsa1, mSFA1, tsb1, mSFB1)
        p2 = partition(ta2, mA2, tb2, mB2, tsa2, mSFA2, tsb2, mSFB2)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))

        pipeline_init_wait(cluster_shape_mn=(1, 1))
        tmem.allocate(self.num_tmem_cols)
        tmem.wait_for_alloc()
        acc_tmem_ptr = tmem.retrieve_ptr(F32)
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

        cute.arch.griddepcontrol_wait()
        m_cnt = ntiles[0]
        T1 = m_cnt * nt1
        total_tiles = T1 + m_cnt * nt2
        dep_target = 4 * nt1  # one arrival per epilogue warp per GEMM1 n-tile

        # ---------------- TMA producer warp ----------------
        if warp_idx == self.tma_warp:
            lane_p = tidx % 32
            st = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            for tile in cutlass.range(bidx, total_tiles, nblk, unroll=1):
                m_tile = tile // nt1
                n_tile = tile - m_tile * nt1
                kc = I32(self.k1)
                is_g1 = tile < T1
                if tile >= T1:
                    t2 = tile - T1
                    m_tile = t2 // nt2
                    n_tile = t2 - m_tile * nt2
                    kc = I32(self.k2)
                    if lane_p == 0:
                        spins = I32(0)
                        while ld_acquire_gpu_i32(dep.iterator + m_tile) < dep_target:
                            spins = spins + 1
                    cute.arch.sync_warp()
                    cute.arch.fence_proxy("async.global")
                expert = tile_info[m_tile] & 0xFFFF
                a1g = p1[1][(None, m_tile, None, 0)]
                b1g = p1[3][(None, n_tile, None, expert)]
                sa1g = p1[5][(None, m_tile, None, 0)]
                sb1g = p1[7][(None, n_tile, None, expert)]
                a2g = p2[1][(None, m_tile, None, 0)]
                b2g = p2[3][(None, n_tile, None, expert)]
                sa2g = p2[5][(None, m_tile, None, 0)]
                sb2g = p2[7][(None, n_tile, None, expert)]
                for k_tile in cutlass.range(0, kc, 1, unroll=1):
                    ab_pipeline.producer_acquire(st)
                    bar = ab_pipeline.producer_get_barrier(st)
                    si = st.index
                    if is_g1:
                        cute.copy(
                            ta1, a1g[(None, k_tile)], p1[0][(None, si)], tma_bar_ptr=bar
                        )
                        cute.copy(
                            tb1, b1g[(None, k_tile)], p1[2][(None, si)], tma_bar_ptr=bar
                        )
                        cute.copy(
                            tsa1,
                            sa1g[(None, k_tile)],
                            p1[4][(None, si)],
                            tma_bar_ptr=bar,
                        )
                        cute.copy(
                            tsb1,
                            sb1g[(None, k_tile)],
                            p1[6][(None, si)],
                            tma_bar_ptr=bar,
                        )
                    else:
                        cute.copy(
                            ta2, a2g[(None, k_tile)], p2[0][(None, si)], tma_bar_ptr=bar
                        )
                        cute.copy(
                            tb2, b2g[(None, k_tile)], p2[2][(None, si)], tma_bar_ptr=bar
                        )
                        cute.copy(
                            tsa2,
                            sa2g[(None, k_tile)],
                            p2[4][(None, si)],
                            tma_bar_ptr=bar,
                        )
                        cute.copy(
                            tsb2,
                            sb2g[(None, k_tile)],
                            p2[6][(None, si)],
                            tma_bar_ptr=bar,
                        )
                    st.advance()
            ab_pipeline.producer_tail(st)

        # ---------------- MMA warp ----------------
        if warp_idx == self.mma_warp:
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.num_acc_cols, dtype=SF_T)
            tCtSFA = cute.make_tensor(
                sfa_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma,
                    self.mma_tiler,
                    32,
                    cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
                ),
            )
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_acc_cols + self.num_sfa_cols, dtype=SF_T
            )
            tCtSFB = cute.make_tensor(
                sfb_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma,
                    self.mma_tiler,
                    32,
                    cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
                ),
            )
            copy_atom_s2t = cute.make_copy_atom(
                tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), SF_T
            )
            tCsSFA_c = cute.filter_zeros(sSFA)
            tCtSFA_c = cute.filter_zeros(tCtSFA)
            cp_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_c)
            thr_sfa = cp_sfa.get_slice(0)
            tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(
                cp_sfa, thr_sfa.partition_S(tCsSFA_c)
            )
            tCtSFA_s2t = thr_sfa.partition_D(tCtSFA_c)
            tCsSFB_c = cute.filter_zeros(sSFB)
            tCtSFB_c = cute.filter_zeros(tCtSFB)
            cp_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_c)
            thr_sfb = cp_sfb.get_slice(0)
            tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(
                cp_sfb, thr_sfb.partition_S(tCsSFB_c)
            )
            tCtSFB_s2t = thr_sfb.partition_D(tCtSFB_c)

            cs = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            ps = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            for tile in cutlass.range(bidx, total_tiles, nblk, unroll=1):
                kc = I32(self.k1)
                if tile >= T1:
                    kc = I32(self.k2)
                acc_pipeline.producer_acquire(ps)
                tCtAcc = tCtAcc_base[(None, None, None, ps.index)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in cutlass.range(0, kc, 1, unroll=1):  # noqa: B007
                    ab_pipeline.consumer_wait(cs)
                    s2t_coord = (None, None, None, None, cs.index)
                    cute.copy(cp_sfa, tCsSFA_s2t[s2t_coord], tCtSFA_s2t)
                    cute.copy(cp_sfb, tCsSFB_s2t[s2t_coord], tCtSFB_s2t)
                    tile_crd = (None, None, None, cs.index)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        [tCrA[tile_crd], tCtSFA],
                        [tCrB[tile_crd], tCtSFB],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab_pipeline.consumer_release(cs)
                    cs.advance()
                acc_pipeline.producer_commit(ps)
                ps.advance()
            acc_pipeline.producer_tail(ps)

        # ---------------- epilogue warps ----------------
        if warp_idx < self.mma_warp:
            copy_atom_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x128, tcgen05.Pack.NONE), F32
            )
            epi_acc_layout = tiled_mma.make_fragment_C(
                tiled_mma.partition_shape_C((self.tile_m, self.epi_n))
            ).layout
            tiled_copy_t2r = tcgen05.make_tmem_copy(
                copy_atom_t2r, cute.make_tensor(acc_tmem_ptr, epi_acc_layout)
            )
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            cC = cute.make_identity_tensor((self.tile_m, self.epi_n))
            tTR_cC = thr_copy_t2r.partition_D(thr_mma.partition_C(cC))
            tTR_rAcc = cute.make_rmem_tensor(tTR_cC.shape, F32)
            acc = cute.make_tensor(tTR_rAcc.iterator, cute.make_layout(self.epi_n))
            cst = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            for tile in cutlass.range(bidx, total_tiles, nblk, unroll=1):
                m_tile = tile // nt1
                n_tile = tile - m_tile * nt1
                if tile >= T1:
                    t2 = tile - T1
                    m_tile = t2 // nt2
                    n_tile = t2 - m_tile * nt2
                valid_rows = tile_info[m_tile] >> 16
                acc_pipeline.consumer_wait(cst)
                t_src = thr_copy_t2r.partition_S(
                    cute.make_tensor(
                        acc_tmem_ptr + cst.index * self.acc_stride_cols, epi_acc_layout
                    )
                )
                cute.copy(tiled_copy_t2r, t_src, tTR_rAcc)
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(cst)
                cst.advance()
                if tile < T1:
                    if tidx < valid_rows:
                        self.epilogue_swiglu_quant(
                            acc, m_tile * self.tile_m + tidx, n_tile, a2_out, sfa2_out
                        )
                    # publish this warp's rows of (m_tile, n_tile) to the GEMM2 producers
                    cute.arch.fence_proxy("async.global")
                    cute.arch.sync_warp()
                    if tidx % 32 == 0:
                        cute.arch.fence_acq_rel_gpu()
                        cute.arch.atomic_add(
                            dep.iterator + m_tile, I32(1), sem="release", scope="gpu"
                        )
                else:
                    self.epilogue_store_bf16_staged(
                        acc, tidx, m_tile, n_tile, valid_rows, c2, sC
                    )

        cute.arch.barrier()
        if warp_idx == self.epi_warps[0]:
            tmem.relinquish_alloc_permit()
            tmem.free(acc_tmem_ptr)


# ----------------------------------------------------------------------------------------------
# The whole MoE forward
# ----------------------------------------------------------------------------------------------
class MoEForward:
    def __init__(
        self,
        H,
        I,
        E,
        EL,
        K,
        tn1=128,
        tn2=128,
        small=False,
        fused=False,
        fin_threads=128,
        c2_discard=C2_L2_KEEP,
    ):
        self.H, self.I, self.E, self.EL, self.K = H, I, E, EL, K
        self.small = small
        self.fused = fused
        if fused:
            self.fgemm = FusedMoEGemm(H, I, EL)
        self.route_warps = 8
        self.nj = (E + 31) // 32
        self.small_t = SMALL_T
        self.sp_threads = 512
        self.sp_ept = (EL + self.sp_threads - 1) // self.sp_threads
        self.qs_threads = 128
        self.fin_threads = fin_threads
        self.c2_discard = c2_discard
        self.scan_threads = min(1024, max(32, ((EL + 31) // 32) * 32))
        assert EL <= 1024
        partial_a = PARTIAL_A_ROWS > 0
        pa_rows = max(8, PARTIAL_A_ROWS)
        self.gemm1 = GroupedMxf4Gemm(
            2 * I,
            H,
            EL,
            swiglu=True,
            tile_n=tn1,
            partial_a=partial_a,
            pa_rows=pa_rows,
        )
        self.gemm2 = GroupedMxf4Gemm(
            H,
            I,
            EL,
            swiglu=False,
            tile_n=tn2,
            partial_a=False,
            pa_rows=pa_rows,
        )
        self.gemm2.discard_a = A1_L2_KEEP

    # ------------------------------------------------------------------ routing (warp per token)
    @cute.jit
    def route_token(
        self,
        t: I32,
        lane: I32,
        wslot: I32,
        logits: cute.Tensor,
        bias: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        s_vals: cute.Tensor,
        s_grp: cute.Tensor,
        n_group: I32,
        topk_group: I32,
        rsf: F32,
        rmode: I32,
        ids: cute.Tensor,
        wts: cute.Tensor,
    ):
        """One warp routes token t: ids[k] (global expert id), wts[k] (final weight), all lanes."""
        E, K = self.E, self.K
        NJ = self.nj
        neg_inf = F32(-float("inf"))
        if rmode == 0:
            sig = cute.make_rmem_tensor((NJ,), F32)
            sel = cute.make_rmem_tensor((NJ,), F32)
            ex = lane
            if cutlass.const_expr(E % 32 == 0):
                # every lane slot is a real expert: unconditional loads, all in flight at once
                lgs = cute.make_rmem_tensor((NJ,), F32)
                bs = cute.make_rmem_tensor((NJ,), F32)
                for j in cutlass.range_constexpr(NJ):
                    lgs[j] = logits[(t, lane + 32 * j)]
                    bs[j] = bias[lane + 32 * j]
                for j in cutlass.range_constexpr(NJ):
                    s = F32(1.0) / (F32(1.0) + cute.math.exp(-lgs[j]))
                    sig[j] = s
                    sel[j] = s + bs[j]
            else:
                for j in cutlass.range_constexpr(NJ):
                    ex = lane + 32 * j
                    sig[j] = F32(0.0)
                    sel[j] = neg_inf
                    if ex < E:
                        lg = logits[(t, ex)]
                        s = F32(1.0) / (F32(1.0) + cute.math.exp(-lg))
                        sig[j] = s
                        sel[j] = s + bias[ex]
            if n_group > 1:
                gsz = E // n_group
                for j in cutlass.range_constexpr(NJ):
                    ex = lane + 32 * j
                    if ex < E:
                        s_vals[wslot * E + ex] = sel[j]
                cute.arch.sync_warp()
                for g in cutlass.range(lane, n_group, 32, unroll=1):
                    b1 = neg_inf
                    b2 = neg_inf
                    for i in cutlass.range(gsz, unroll=1):
                        v = s_vals[wslot * E + g * gsz + i]
                        if v > b1:
                            b2 = b1
                            b1 = v
                        else:
                            if v > b2:
                                b2 = v
                    s_grp[wslot * E + g] = b1 + b2
                cute.arch.sync_warp()
                for j in cutlass.range_constexpr(NJ):
                    ex = lane + 32 * j
                    if ex < E:
                        gg = ex // gsz
                        my = s_grp[wslot * E + gg]
                        rank = I32(0)
                        for h in cutlass.range(n_group, unroll=1):
                            o = s_grp[wslot * E + h]
                            if o > my:
                                rank = rank + 1
                            else:
                                if o == my:
                                    if h < gg:
                                        rank = rank + 1
                        if rank >= topk_group:
                            sel[j] = neg_inf
            ssum = F32(0.0)
            for k in cutlass.range_constexpr(K):
                bv = neg_inf
                bj = I32(0)
                for j in cutlass.range_constexpr(NJ):
                    if sel[j] > bv:
                        bv = sel[j]
                        bj = I32(j)
                bi = lane + 32 * bj
                mv = cute.arch.warp_redux_sync(bv, "fmax")
                cand = I32(0x7FFFFFFF)
                if bv == mv:
                    cand = bi
                bi = cute.arch.warp_redux_sync(cand, "min")
                wj = bi >> 5
                wl = bi & 31
                sv = F32(0.0)
                for j in cutlass.range_constexpr(NJ):
                    if wj == j:
                        sv = sig[j]
                        if lane == wl:
                            sel[j] = neg_inf
                sv = cute.arch.shuffle_sync(sv, wl)
                ids[k] = bi
                wts[k] = sv
                ssum = ssum + sv
            scale = rsf / (ssum + F32(1e-20))
            for k in cutlass.range_constexpr(K):
                wts[k] = wts[k] * scale
        else:
            for k in cutlass.range_constexpr(K):
                ids[k] = topk_ids[(t, k)]
                wts[k] = topk_w[(t, k)]

    @cute.kernel
    def route_kernel(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        counts: cute.Tensor,
        pair_eid: cute.Tensor,
        pair_rank: cute.Tensor,
        pair_w: cute.Tensor,
        local_off: I32,
        n_group: I32,
        topk_group: I32,
        rsf: F32,
        rmode: I32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        E, K, EL = self.E, self.K, self.EL
        NJ = self.nj  # noqa: F841
        WPB = self.route_warps
        lane = tidx % 32
        warp = tidx // 32
        t = bidx * WPB + warp
        Tn = pair_eid.shape[0]
        neg_inf = F32(-float("inf"))  # noqa: F841
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        smem = utils.SmemAllocator()
        s_vals = smem.allocate_tensor(F32, cute.make_layout(WPB * E), byte_alignment=16)
        s_grp = smem.allocate_tensor(F32, cute.make_layout(WPB * E), byte_alignment=16)

        if t < Tn:
            ids = cute.make_rmem_tensor((K,), I32)
            wts = cute.make_rmem_tensor((K,), F32)
            self.route_token(
                t,
                lane,
                warp,
                logits,
                bias,
                topk_ids,
                topk_w,
                s_vals,
                s_grp,
                n_group,
                topk_group,
                rsf,
                rmode,
                ids,
                wts,
            )
            myid = I32(0)
            myw = F32(0.0)
            for k in cutlass.range_constexpr(K):
                if lane == k:
                    myid = ids[k]
                    myw = wts[k]
            if lane < K:
                loc = myid - local_off
                if loc < 0:
                    loc = loc + I32(1 << 30)
                if loc < EL:
                    r = cute.arch.atomic_add(counts.iterator + loc, I32(1))
                    pair_eid[(t, lane)] = loc
                    pair_rank[(t, lane)] = r
                    pair_w[(t, lane)] = myw
                else:
                    pair_eid[(t, lane)] = I32(-1)
                    pair_rank[(t, lane)] = I32(0)
                    pair_w[(t, lane)] = F32(0.0)

    @cute.jit
    def quant_group32(self, hrow: cute.Tensor, g: I32, words: cute.Tensor):
        """MXFP4-quantise elements [32g, 32g+32) of a BF16 row: packed codes -> words[0:4], returns
        the UE8M0 scale byte (pinned rule)."""
        xb = cute.make_rmem_tensor((32,), BF16)
        cute.autovec_copy(cute.local_tile(hrow, (32,), (g,)), xb)
        xf = cute.make_rmem_tensor((32,), F32)
        xf.store(xb.load().to(F32))
        amax = F32(0.0)
        for i in cutlass.range_constexpr(32):
            v = xf[i]
            amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
        e = mx_scale_exp(amax)
        inv = pow2_neg(e)
        for w in cutlass.range_constexpr(4):
            b = w * 8
            words[w] = U32(
                cvt_e2m1x8(
                    xf[b + 0] * inv,
                    xf[b + 1] * inv,
                    xf[b + 2] * inv,
                    xf[b + 3] * inv,
                    xf[b + 4] * inv,
                    xf[b + 5] * inv,
                    xf[b + 6] * inv,
                    xf[b + 7] * inv,
                )
            )
        return U8(e + 127)

    # ------------------------------------------------------------------ small-T fused prologue
    @cute.kernel
    def small_prologue_kernel(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        hidden: cute.Tensor,
        pair_row: cute.Tensor,
        pair_w: cute.Tensor,
        tile_info: cute.Tensor,
        ntiles: cute.Tensor,
        dep: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
        local_off: I32,
        n_group: I32,
        topk_group: I32,
        rsf: F32,
        rmode: I32,
    ):
        """One CTA does routing (smem expert counters), the per-expert scan and the MXFP4
        quantise + permute for all T (small) tokens."""
        tidx, _, _ = cute.arch.thread_idx()
        H, E, K, EL = self.H, self.E, self.K, self.EL
        NT = self.sp_threads
        RW = self.route_warps
        lane = tidx % 32
        warp = tidx // 32
        Tn = hidden.shape[0]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        smem = utils.SmemAllocator()
        s_vals = smem.allocate_tensor(F32, cute.make_layout(RW * E), byte_alignment=16)
        s_grp = smem.allocate_tensor(F32, cute.make_layout(RW * E), byte_alignment=16)
        s_cnt = smem.allocate_tensor(I32, cute.make_layout(EL), byte_alignment=16)
        s_base = smem.allocate_tensor(I32, cute.make_layout(EL), byte_alignment=16)
        s_eid = smem.allocate_tensor(
            I32, cute.make_layout(self.small_t * K), byte_alignment=16
        )
        s_rank = smem.allocate_tensor(
            I32, cute.make_layout(self.small_t * K), byte_alignment=16
        )
        s_tot = smem.allocate_tensor(I32, cute.make_layout(32), byte_alignment=16)

        for e in cutlass.range(tidx, EL, NT, unroll=1):
            s_cnt[e] = I32(0)
        cute.arch.barrier()

        # ---- routing: warps < RW, one token per warp at a time
        if warp < RW:
            for t in cutlass.range(warp, Tn, RW, unroll=1):
                ids = cute.make_rmem_tensor((K,), I32)
                wts = cute.make_rmem_tensor((K,), F32)
                self.route_token(
                    t,
                    lane,
                    warp,
                    logits,
                    bias,
                    topk_ids,
                    topk_w,
                    s_vals,
                    s_grp,
                    n_group,
                    topk_group,
                    rsf,
                    rmode,
                    ids,
                    wts,
                )
                myid = I32(0)
                myw = F32(0.0)
                for k in cutlass.range_constexpr(K):
                    if lane == k:
                        myid = ids[k]
                        myw = wts[k]
                if lane < K:
                    loc = myid - local_off
                    if loc < 0:
                        loc = loc + I32(1 << 30)
                    if loc < EL:
                        r = cute.arch.atomic_add(s_cnt.iterator + loc, I32(1))
                        s_eid[t * K + lane] = loc
                        s_rank[t * K + lane] = r
                        pair_w[(t, lane)] = myw
                    else:
                        s_eid[t * K + lane] = I32(-1)
                        s_rank[t * K + lane] = I32(0)
                        pair_w[(t, lane)] = F32(0.0)
        cute.arch.barrier()

        # ---- scan over experts: thread handles experts [EPT*tidx, EPT*tidx + EPT)
        EPT = self.sp_ept
        ntl = I32(0)
        for q in cutlass.range_constexpr(EPT):
            e = tidx * EPT + q
            if e < EL:
                ntl = ntl + ((s_cnt[e] + 127) >> 7)
        x = ntl
        for sh in cutlass.range_constexpr(5):
            off = 1 << sh
            y = cute.arch.shuffle_sync_up(x, off)
            if lane >= off:
                x = x + y
        if lane == 31:
            s_tot[warp] = x
        cute.arch.barrier()
        if warp == 0:
            v = I32(0)
            if lane < NT // 32:
                v = s_tot[lane]
            z = v
            for sh in cutlass.range_constexpr(5):
                off = 1 << sh
                y = cute.arch.shuffle_sync_up(z, off)
                if lane >= off:
                    z = z + y
            if lane < NT // 32:
                s_tot[lane] = z - v
        cute.arch.barrier()
        incl = x + s_tot[warp]
        tbase = incl - ntl
        for q in cutlass.range_constexpr(EPT):
            e = tidx * EPT + q
            if e < EL:
                c = s_cnt[e]
                nt = (c + 127) >> 7
                s_base[e] = tbase * 128
                for i in cutlass.range(nt, unroll=1):
                    vr = c - i * 128
                    if vr > 128:
                        vr = I32(128)
                    tile_info[tbase + i] = e | (vr << 16)
                tbase = tbase + nt
        if tidx == NT - 1:
            ntiles[0] = incl
        for i in cutlass.range(tidx, dep.shape[0], NT, unroll=1):
            dep[i] = I32(0)
        cute.arch.barrier()

        # ---- quantise + permute
        words_per_row = H // 8
        a1_u32 = cute.make_tensor(
            cute.recast_ptr(a1.iterator, dtype=U32),
            cute.make_layout((a1.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        sf_flat = cute.make_tensor(
            sfa1.iterator, cute.make_layout(sfa1.shape[0] * sfa1.shape[1])
        )
        num_k_atoms = H // 128
        for i in cutlass.range(tidx, Tn * K, NT, unroll=1):
            eid = s_eid[i]
            r = I32(-1)
            if eid >= 0:
                r = s_base[eid] + s_rank[i]
            pair_row[(i // K, i - (i // K) * K)] = r
        G = H // 32
        for item in cutlass.range(tidx, Tn * G, NT, unroll=1):
            t = item // G
            g = item - t * G
            words = cute.make_rmem_tensor((4,), U32)
            sfb = self.quant_group32(hidden[(t, None)], g, words)
            for k in cutlass.range_constexpr(K):
                eid = s_eid[t * K + k]
                if eid >= 0:
                    r = s_base[eid] + s_rank[t * K + k]
                    if cutlass.const_expr(A1_L2_KEEP):
                        st_global_v4_evict_last(
                            a1_u32.iterator
                            + (cutlass.Int64(r) * words_per_row + g * 4),
                            words[0],
                            words[1],
                            words[2],
                            words[3],
                        )
                    else:
                        cute.autovec_copy(
                            words, cute.local_tile(a1_u32[(r, None)], (4,), (g,))
                        )
                    sf_flat[sf_atom_offset(r, g, num_k_atoms)] = sfb

    # ------------------------------------------------------------------ quantise + permute
    @cute.kernel
    def quant_scatter_kernel(
        self,
        hidden: cute.Tensor,
        pair_eid: cute.Tensor,
        pair_rank: cute.Tensor,
        pair_row: cute.Tensor,
        ebase: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        t, _, _ = cute.arch.block_idx()
        H, K = self.H, self.K
        NT = self.qs_threads
        words_per_row = H // 8
        a1_u32 = cute.make_tensor(
            cute.recast_ptr(a1.iterator, dtype=U32),
            cute.make_layout((a1.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        sf_flat = cute.make_tensor(
            sfa1.iterator, cute.make_layout(sfa1.shape[0] * sfa1.shape[1])
        )
        num_k_atoms = H // 128
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        # unconditional loads of all K assignments first (one round trip instead of K)
        eids = cute.make_rmem_tensor((K,), I32)
        rks = cute.make_rmem_tensor((K,), I32)
        for k in cutlass.range_constexpr(K):
            eids[k] = pair_eid[(t, k)]
            rks[k] = pair_rank[(t, k)]
        rows = cute.make_rmem_tensor((K,), I32)
        for k in cutlass.range_constexpr(K):
            eid = eids[k]
            r = I32(-1)
            if eid >= 0:
                r = ebase[eid] + rks[k]
            rows[k] = r
            if tidx == k:
                pair_row[(t, k)] = r
        if cutlass.const_expr(self.EL == self.E):
            hrow = hidden[(t, None)]
            for g in cutlass.range(tidx, H // 32, NT, unroll=1):
                words = cute.make_rmem_tensor((4,), U32)
                sfb = self.quant_group32(hrow, g, words)
                for k in cutlass.range_constexpr(K):
                    r = rows[k]
                    if r >= 0:
                        if cutlass.const_expr(A1_L2_KEEP):
                            st_global_v4_evict_last(
                                a1_u32.iterator
                                + (cutlass.Int64(r) * words_per_row + g * 4),
                                words[0],
                                words[1],
                                words[2],
                                words[3],
                            )
                        else:
                            cute.autovec_copy(
                                words, cute.local_tile(a1_u32[(r, None)], (4,), (g,))
                            )
                        sf_flat[sf_atom_offset(r, g, num_k_atoms)] = sfb
        else:
            has_local = I32(0)
            for k in cutlass.range_constexpr(K):
                if rows[k] >= 0:
                    has_local = I32(1)
            if has_local != 0:
                hrow = hidden[(t, None)]
                for g in cutlass.range(tidx, H // 32, NT, unroll=1):
                    words = cute.make_rmem_tensor((4,), U32)
                    sfb = self.quant_group32(hrow, g, words)
                    for k in cutlass.range_constexpr(K):
                        r = rows[k]
                        if r >= 0:
                            if cutlass.const_expr(A1_L2_KEEP):
                                st_global_v4_evict_last(
                                    a1_u32.iterator
                                    + (cutlass.Int64(r) * words_per_row + g * 4),
                                    words[0],
                                    words[1],
                                    words[2],
                                    words[3],
                                )
                            else:
                                cute.autovec_copy(
                                    words,
                                    cute.local_tile(a1_u32[(r, None)], (4,), (g,)),
                                )
                            sf_flat[sf_atom_offset(r, g, num_k_atoms)] = sfb

    @cute.kernel
    def qscan_kernel(
        self,
        hidden: cute.Tensor,
        pair_eid: cute.Tensor,
        pair_rank: cute.Tensor,
        pair_row: cute.Tensor,
        counts: cute.Tensor,
        ecnt: cute.Tensor,
        ebase: cute.Tensor,
        ntiles: cute.Tensor,
        tile_expert: cute.Tensor,
        dep: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
    ):
        """Quantise four tokens per CTA while folding in the expert prefix scan."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        H, K, EL = self.H, self.K, self.EL
        NT = self.qs_threads
        TPC = 4
        Tn = hidden.shape[0]
        t0 = bidx * TPC
        PER = (EL + NT - 1) // NT
        words_per_row = H // 8
        a1_u32 = cute.make_tensor(
            cute.recast_ptr(a1.iterator, dtype=U32),
            cute.make_layout((a1.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        sf_flat = cute.make_tensor(
            sfa1.iterator, cute.make_layout(sfa1.shape[0] * sfa1.shape[1])
        )
        num_k_atoms = H // 128
        G = H // 32
        NJ = (TPC * G + NT - 1) // NT
        lane = tidx % 32
        warp = tidx // 32
        nw = (NT + 31) // 32
        smem = utils.SmemAllocator()
        s_base = smem.allocate_tensor(I32, cute.make_layout(EL), byte_alignment=16)
        s_tot = smem.allocate_tensor(I32, cute.make_layout(32), byte_alignment=16)
        s_rows = smem.allocate_tensor(I32, cute.make_layout(TPC * K), byte_alignment=16)

        # Hidden states are ready before routing. Quantise while the routing kernel runs.
        words_pre = [cute.make_rmem_tensor((4,), U32) for _ in range(NJ)]
        sf_pre = [U8(0) for _ in range(NJ)]
        for j in cutlass.range_constexpr(NJ):
            item = tidx + j * NT
            itemc = item
            if itemc > TPC * G - 1:
                itemc = TPC * G - 1
            tl = itemc // G
            g = itemc - tl * G
            t = t0 + tl
            if t > Tn - 1:
                t = Tn - 1
            sf_pre[j] = self.quant_group32(hidden[(t, None)], g, words_pre[j])
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()

        NA = (TPC * K + NT - 1) // NT
        eids_pre = cute.make_rmem_tensor((NA,), I32)
        ranks_pre = cute.make_rmem_tensor((NA,), I32)
        for j in cutlass.range_constexpr(NA):
            item = tidx + j * NT
            eids_pre[j] = I32(-1)
            ranks_pre[j] = I32(0)
            if item < TPC * K:
                tl = item // K
                k = item - tl * K
                t = t0 + tl
                if t < Tn:
                    eids_pre[j] = pair_eid[(t, k)]
                    ranks_pre[j] = pair_rank[(t, k)]

        # Exclusive prefix in 128-row tiles of the expert counts.
        e0 = tidx * PER
        loc = I32(0)
        for i in cutlass.range_constexpr(PER):
            if e0 + i < EL:
                loc = loc + ((counts[e0 + i] + 127) >> 7)
        x = loc
        for sh in cutlass.range_constexpr(5):
            off = 1 << sh
            y = cute.arch.shuffle_sync_up(x, off)
            if lane >= off:
                x = x + y
        if lane == 31:
            s_tot[warp] = x
        cute.arch.barrier()
        if warp == 0:
            v = I32(0)
            if lane < nw:
                v = s_tot[lane]
            z = v
            for sh in cutlass.range_constexpr(5):
                off = 1 << sh
                y = cute.arch.shuffle_sync_up(z, off)
                if lane >= off:
                    z = z + y
            if lane < nw:
                s_tot[lane] = z - v
        cute.arch.barrier()
        run = x - loc + s_tot[warp]
        for i in cutlass.range_constexpr(PER):
            e = e0 + i
            if e < EL:
                c = counts[e]
                ntl = (c + 127) >> 7
                s_base[e] = run * 128
                if bidx == 0:
                    ebase[e] = run * 128
                    ecnt[e] = c
                    for q in cutlass.range(ntl, unroll=1):
                        vr = c - q * 128
                        if vr > 128:
                            vr = I32(128)
                        tile_expert[run + q] = e | (vr << 16)
                    if e == EL - 1:
                        ntiles[0] = run + ntl
                run = run + ntl
        if bidx == 0:
            for i in cutlass.range(tidx, dep.shape[0], NT, unroll=1):
                dep[i] = I32(0)
        cute.arch.barrier()

        for j in cutlass.range_constexpr(NA):
            item = tidx + j * NT
            if item < TPC * K:
                tl = item // K
                k = item - tl * K
                t = t0 + tl
                r = I32(-1)
                if t < Tn:
                    eid = eids_pre[j]
                    if eid >= 0:
                        r = s_base[eid] + ranks_pre[j]
                    pair_row[(t, k)] = r
                s_rows[item] = r
        cute.arch.barrier()

        for j in cutlass.range_constexpr(NJ):
            item = tidx + j * NT
            if item < TPC * G:
                tl = item // G
                g = item - tl * G
                t = t0 + tl
                if t < Tn:
                    words = words_pre[j]
                    sfb = sf_pre[j]
                    for k in cutlass.range_constexpr(K):
                        r = s_rows[tl * K + k]
                        if r >= 0:
                            if cutlass.const_expr(A1_L2_KEEP):
                                st_global_v4_evict_last(
                                    a1_u32.iterator
                                    + (cutlass.Int64(r) * words_per_row + g * 4),
                                    words[0],
                                    words[1],
                                    words[2],
                                    words[3],
                                )
                            else:
                                cute.autovec_copy(
                                    words,
                                    cute.local_tile(a1_u32[(r, None)], (4,), (g,)),
                                )
                            sf_flat[sf_atom_offset(r, g, num_k_atoms)] = sfb

    # ------------------------------------------------------------------ weighted combine
    @cute.kernel
    def finalize_kernel(
        self,
        c2: cute.Tensor,
        pair_row: cute.Tensor,
        pair_w: cute.Tensor,
        out: cute.Tensor,
        fin_split: I32,
        counts: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        t, hb, _ = cute.arch.block_idx()
        H, K = self.H, self.K
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        if t == 0 and hb == 0:
            for e in cutlass.range(tidx, self.EL, self.fin_threads, unroll=1):
                counts[e] = I32(0)
        rows = cute.make_rmem_tensor((K,), I32)
        wts = cute.make_rmem_tensor((K,), F32)
        for k in cutlass.range_constexpr(K):
            rows[k] = pair_row[(t, k)]
            wts[k] = pair_w[(t, k)]
        orow = out[(t, None)]
        for c in cutlass.range(
            hb * self.fin_threads + tidx, H // 8, self.fin_threads * fin_split, unroll=1
        ):
            accv = cute.make_rmem_tensor((8,), F32)
            accv.fill(0.0)
            for k in cutlass.range_constexpr(K):
                r = rows[k]
                if r >= 0:
                    vb = cute.make_rmem_tensor((8,), BF16)
                    cute.autovec_copy(cute.local_tile(c2[(r, None)], (8,), (c,)), vb)
                    accv.store(accv.load() + vb.load().to(F32) * wts[k])
            ob = cute.make_rmem_tensor((8,), BF16)
            ob.store(accv.load().to(BF16))
            cute.autovec_copy(ob, cute.local_tile(orow, (8,), (c,)))
            if cutlass.const_expr(self.c2_discard and H % 256 == 0):
                cute.arch.sync_warp()
                if c % 8 == 0:
                    for k in cutlass.range_constexpr(K):
                        r = rows[k]
                        if r >= 0:
                            discard_l2_line(
                                c2.iterator + (cutlass.Int64(r) * H + c * 8)
                            )

    # ------------------------------------------------------------------ per-expert offsets
    @cute.kernel
    def scan_kernel(
        self,
        counts: cute.Tensor,
        ecnt: cute.Tensor,
        ebase: cute.Tensor,
        ntiles: cute.Tensor,
        tile_expert: cute.Tensor,
        dep: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        EL = self.EL
        nw = self.scan_threads // 32
        smem = utils.SmemAllocator()
        s_tot = smem.allocate_tensor(I32, cute.make_layout(32), byte_alignment=16)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        c = I32(0)
        if tidx < EL:
            c = counts[tidx]
        nt = (c + 127) >> 7
        x = nt
        for sh in cutlass.range_constexpr(5):
            off = 1 << sh
            y = cute.arch.shuffle_sync_up(x, off)
            if lane >= off:
                x = x + y
        if lane == 31:
            s_tot[warp] = x
        cute.arch.barrier()
        if warp == 0:
            v = I32(0)
            if lane < nw:
                v = s_tot[lane]
            z = v
            for sh in cutlass.range_constexpr(5):
                off = 1 << sh
                y = cute.arch.shuffle_sync_up(z, off)
                if lane >= off:
                    z = z + y
            if lane < nw:
                s_tot[lane] = z - v
        cute.arch.barrier()
        incl = x + s_tot[warp]
        excl = incl - nt
        if tidx < EL:
            ebase[tidx] = excl * 128
            ecnt[tidx] = c
            counts[tidx] = I32(0)
            for i in cutlass.range(nt, unroll=1):
                vr = c - i * 128
                if vr > 128:
                    vr = I32(128)
                tile_expert[excl + i] = tidx | (vr << 16)
        if tidx == EL - 1:
            ntiles[0] = incl
        for i in cutlass.range(tidx, dep.shape[0], self.scan_threads, unroll=1):
            dep[i] = I32(0)

    # ------------------------------------------------------------------ host
    def large_prologue(
        self,
        logits,
        bias,
        topk_ids,
        topk_w,
        hidden,
        counts,
        ecnt,
        ebase,
        ntiles,
        tile_expert,
        dep,
        pair_eid,
        pair_rank,
        pair_row,
        pair_w,
        a1,
        sfa1,
        local_off,
        n_group,
        topk_group,
        rsf,
        rmode,
        Tn,
        stream,
    ):
        smem_route = 2 * self.route_warps * self.E * 4 + 64
        self.route_kernel(
            logits,
            bias,
            topk_ids,
            topk_w,
            counts,
            pair_eid,
            pair_rank,
            pair_w,
            local_off,
            n_group,
            topk_group,
            rsf,
            rmode,
        ).launch(
            grid=((Tn + self.route_warps - 1) // self.route_warps, 1, 1),
            block=(self.route_warps * 32, 1, 1),
            smem=smem_route,
            stream=stream,
            use_pdl=USE_PDL,
        )
        self.qscan_kernel(
            hidden,
            pair_eid,
            pair_rank,
            pair_row,
            counts,
            ecnt,
            ebase,
            ntiles,
            tile_expert,
            dep,
            a1,
            sfa1,
        ).launch(
            grid=((Tn + 3) // 4, 1, 1),
            block=(self.qs_threads, 1, 1),
            smem=(self.EL + 32 + 4 * self.K) * 4 + 64,
            stream=stream,
            use_pdl=USE_PDL,
        )

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        hidden: cute.Tensor,
        w1: cute.Tensor,
        sf1: cute.Tensor,
        w2: cute.Tensor,
        sf2: cute.Tensor,
        counts: cute.Tensor,
        ecnt: cute.Tensor,
        ebase: cute.Tensor,
        ntiles: cute.Tensor,
        tile_expert: cute.Tensor,
        dep: cute.Tensor,
        pair_eid: cute.Tensor,
        pair_rank: cute.Tensor,
        pair_row: cute.Tensor,
        pair_w: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
        a2: cute.Tensor,
        sfa2: cute.Tensor,
        c2: cute.Tensor,
        out: cute.Tensor,
        local_off: I32,
        n_group: I32,
        topk_group: I32,
        rsf: F32,
        rmode: I32,
        grid1: I32,
        grid2: I32,
        fin_split: I32,
        stream: cuda.CUstream,
    ):
        Tn = hidden.shape[0]
        if cutlass.const_expr(self.small):
            smem_sp = (
                2 * self.route_warps * self.E * 4
                + 2 * self.EL * 4
                + 2 * self.small_t * self.K * 4
                + 128
                + 7 * 16
            )
            self.small_prologue_kernel(
                logits,
                bias,
                topk_ids,
                topk_w,
                hidden,
                pair_row,
                pair_w,
                tile_expert,
                ntiles,
                dep,
                a1,
                sfa1,
                local_off,
                n_group,
                topk_group,
                rsf,
                rmode,
            ).launch(
                grid=(1, 1, 1),
                block=(self.sp_threads, 1, 1),
                smem=smem_sp,
                stream=stream,
                use_pdl=USE_PDL,
            )
        else:
            self.large_prologue(
                logits,
                bias,
                topk_ids,
                topk_w,
                hidden,
                counts,
                ecnt,
                ebase,
                ntiles,
                tile_expert,
                dep,
                pair_eid,
                pair_rank,
                pair_row,
                pair_w,
                a1,
                sfa1,
                local_off,
                n_group,
                topk_group,
                rsf,
                rmode,
                Tn,
                stream,
            )

        if cutlass.const_expr(self.fused):
            self.fgemm.launch_fused(
                a1,
                sfa1,
                w1,
                sf1,
                a2,
                sfa2,
                w2,
                sf2,
                tile_expert,
                ntiles,
                dep,
                c2,
                grid1,
                stream,
            )
        else:
            self.gemm1.launch(
                a1,
                sfa1,
                w1,
                sf1,
                tile_expert,
                ntiles,
                ecnt,
                ebase,
                a2,
                sfa2,
                grid1,
                stream,
            )
            self.gemm2.launch(
                a2,
                sfa2,
                w2,
                sf2,
                tile_expert,
                ntiles,
                ecnt,
                ebase,
                c2,
                a1,
                grid2,
                stream,
            )
        self.finalize_kernel(c2, pair_row, pair_w, out, fin_split, counts).launch(
            grid=(Tn, fin_split, 1),
            block=(self.fin_threads, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
        )


# ----------------------------------------------------------------------------------------------
# host glue
# ----------------------------------------------------------------------------------------------
_COMPILED = {}


def _compile(
    H,
    I,
    E,
    EL,
    K,
    tn1=128,
    tn2=128,
    small=False,
    fused=False,
    fin_threads=128,
    c2d=C2_L2_KEEP,
):
    key = (H, I, E, EL, K, tn1, tn2, small, fused, fin_threads, c2d)
    if key in _COMPILED:
        return _COMPILED[key]
    fwd = MoEForward(H, I, E, EL, K, tn1, tn2, small, fused, fin_threads, c2d)
    Ts = cute.sym_int()
    MTs = cute.sym_int()
    MPs = cute.sym_int(divisibility=128)
    rm = (1, 0)
    args = [
        make_fake_compact_tensor(
            F32, (Ts, E), stride_order=rm, assumed_align=16
        ),  # logits
        make_fake_compact_tensor(F32, (E,), assumed_align=16),  # bias
        make_fake_compact_tensor(
            I32, (Ts, K), stride_order=rm, assumed_align=4
        ),  # topk_ids
        make_fake_compact_tensor(
            F32, (Ts, K), stride_order=rm, assumed_align=4
        ),  # topk_w
        make_fake_compact_tensor(
            BF16, (Ts, H), stride_order=rm, assumed_align=16
        ),  # hidden
        make_fake_compact_tensor(
            U8, (EL, 2 * I, H // 2), stride_order=(2, 1, 0), assumed_align=128
        ),
        make_fake_compact_tensor(
            U8, (EL, 2 * I, H // 32), stride_order=(2, 1, 0), assumed_align=128
        ),
        make_fake_compact_tensor(
            U8, (EL, H, I // 2), stride_order=(2, 1, 0), assumed_align=128
        ),
        make_fake_compact_tensor(
            U8, (EL, H, I // 32), stride_order=(2, 1, 0), assumed_align=128
        ),
        make_fake_compact_tensor(I32, (EL,), assumed_align=16),  # counts
        make_fake_compact_tensor(I32, (EL,), assumed_align=16),  # ecnt
        make_fake_compact_tensor(I32, (EL,), assumed_align=16),  # ebase
        make_fake_compact_tensor(I32, (4,), assumed_align=16),  # ntiles
        make_fake_compact_tensor(I32, (MTs,), assumed_align=16),  # tile_expert
        make_fake_compact_tensor(I32, (MTs,), assumed_align=16),  # dep
        make_fake_compact_tensor(
            I32, (Ts, K), stride_order=rm, assumed_align=16
        ),  # pair_eid
        make_fake_compact_tensor(
            I32, (Ts, K), stride_order=rm, assumed_align=16
        ),  # pair_rank
        make_fake_compact_tensor(
            I32, (Ts, K), stride_order=rm, assumed_align=16
        ),  # pair_row
        make_fake_compact_tensor(
            F32, (Ts, K), stride_order=rm, assumed_align=16
        ),  # pair_w
        make_fake_compact_tensor(
            U8, (MPs, H // 2), stride_order=rm, assumed_align=128
        ),  # a1
        make_fake_compact_tensor(
            U8, (MPs, H // 32), stride_order=rm, assumed_align=128
        ),  # sfa1
        make_fake_compact_tensor(
            U8, (MPs, I // 2), stride_order=rm, assumed_align=128
        ),  # a2
        make_fake_compact_tensor(
            U8, (MPs, I // 32), stride_order=rm, assumed_align=128
        ),  # sfa2
        make_fake_compact_tensor(
            BF16, (MPs, H), stride_order=rm, assumed_align=128
        ),  # c2
        make_fake_compact_tensor(
            BF16, (Ts, H), stride_order=rm, assumed_align=16
        ),  # out
        I32(0),
        I32(1),
        I32(1),
        F32(1.0),
        I32(0),
        I32(1),
        I32(1),
        I32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
    ]
    compiled = cute.compile(fwd, *args, options="--enable-tvm-ffi")
    _COMPILED[key] = compiled
    return compiled


def _max_mtiles(T, K, EL):
    tk = T * K
    return (tk + 127 * min(EL, tk)) // 128 + 1


def _workspace(T, K, H, I, EL):
    mp = _max_mtiles(T, K, EL) * 128
    u8, i32, f32 = torch.uint8, torch.int32, torch.float32
    return {
        "counts": ((EL,), i32, 0),
        "ecnt": ((EL,), i32, 0),
        "ebase": ((EL,), i32, 0),
        "ntiles": ((4,), i32, 0),
        "tile_expert": ((mp // 128,), i32, 0),
        "dep": ((mp // 128,), i32, 0),
        "pair_eid": ((T, K), i32, 0),
        "pair_rank": ((T, K), i32, 0),
        "pair_row": ((T, K), i32, 0),
        "pair_w": ((T, K), f32, 0),
        "a1": ((mp, H // 2), u8, 0),
        "sfa1": ((mp, H // 32), u8, 0),
        "a2": ((mp, I // 2), u8, 0),
        "sfa2": ((mp, I // 32), u8, 0),
        "c2": ((mp, H), torch.bfloat16, 0),
    }


def plan(T, E, K, H, I, EL, num_sms):
    """Launch plan of a ``T``-token call (see ``_plan.Plan``)."""
    # Mid-size batches launch one finalize CTA per token.  Give each CTA eight
    # warps so the 6144-wide row exposes enough memory-level parallelism while
    # the grid is still below the large-prefill regime.
    fin_threads = 256 if 512 <= T <= 4099 else 128
    mt = _max_mtiles(T, K, EL)
    big = T * K >= BIG_TILE_MIN_ASSIGN
    tn1 = 256 if big else 128
    tn2 = 256 if (big and H % 256 == 0) else 128
    fused = USE_FUSED and (not big) and H % 256 == 0 and I % 256 == 0
    grid1 = max(1, min(num_sms, mt * (2 * I // tn1)))
    grid2 = max(1, min(num_sms, mt * (H // tn2)))
    if fused:
        grid1 = max(1, min(num_sms, mt * (2 * I // 128 + H // 128)))
    hchunks = (H // 8 + fin_threads - 1) // fin_threads
    fin_split = max(1, min(hchunks, (4 * num_sms + T - 1) // T))
    c2_bytes = T * K * H * 2 * EL // E
    c2d = C2_L2_KEEP and not (
        C2_DISCARD_SKIP_MIN_BYTES <= c2_bytes <= C2_DISCARD_SKIP_MAX_BYTES
    )
    key = (H, I, E, EL, K, tn1, tn2, T <= SMALL_T, fused, fin_threads, c2d)
    params = {"grid1": grid1, "grid2": grid2, "fin_split": fin_split}
    return Plan(
        key, functools.partial(_build, *key), _workspace(T, K, H, I, EL), params
    )


def _build(H, I, E, EL, K, tn1, tn2, small, fused, fin_threads, c2d):
    return _compile(H, I, E, EL, K, tn1, tn2, small, fused, fin_threads, c2d=c2d)


def launch(
    fn,
    ws,
    p,
    routing_logits,
    routing_bias,
    topk_ids,
    topk_weights,
    hidden_states,
    w13,
    sf13,
    w2,
    sf2,
    local_expert_offset,
    n_group,
    topk_group,
    routed_scaling_factor,
    routing_mode,
    output,
):
    """Launch one call planned by :func:`plan` (``fn``: its built program, ``ws``: its
    workspace views, ``p``: its launch parameters) into ``output``."""
    fn(
        routing_logits,
        routing_bias,
        topk_ids,
        topk_weights,
        hidden_states,
        w13,
        sf13,
        w2,
        sf2,
        ws["counts"],
        ws["ecnt"],
        ws["ebase"],
        ws["ntiles"],
        ws["tile_expert"],
        ws["dep"],
        ws["pair_eid"],
        ws["pair_rank"],
        ws["pair_row"],
        ws["pair_w"],
        ws["a1"],
        ws["sfa1"],
        ws["a2"],
        ws["sfa2"],
        ws["c2"],
        output,
        local_expert_offset,
        n_group,
        topk_group,
        routed_scaling_factor,
        routing_mode,
        p["grid1"],
        p["grid2"],
        p["fin_split"],
    )
