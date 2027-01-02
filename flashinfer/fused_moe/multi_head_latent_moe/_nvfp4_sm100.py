# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100 (Blackwell B200) CuTeDSL NVFP4 multi-head latent MoE backend.

Dispatches both production shapes ((D=256, I=1280, E=256, top_k=6) and (D=512,
I=2048, E=256, top_k=8)) through a unified 2-CTA 3-in-1 router+encode+peak
kernel and a unified 2-CTA fused FC1+SwiGLU+quant+FC2 MLP consuming
32-column gate/up grouped W1/SF1 weights, while retaining the 1-CTA/2-CTA
2-GEMM FC1/FC2 path for explicit ``cta_group=1`` parity and fallback shapes.
"""

import functools
import math
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from . import _combine_cute, _nvfp4, _plan_cute

__all__ = [
    "BLOCK_M",
    "CuteDslSm100Nvfp4FC1Config",
    "CuteDslSm100Nvfp4FC2Config",
    "CuteDslSm100Nvfp4RouterConfig",
    "prepare_weights",
    "run_experts_nvfp4_sm100",
    "run_fused",
    "run_route_encode_nvfp4_sm100",
    "select_nvfp4_sm100_configs",
]

BLOCK_M = 128


def _ceil_div(numerator: int, denominator: int) -> int:
    """Return ceiling integer division for tile and block coverage counts."""
    return (numerator + denominator - 1) // denominator


D_DIM = 512
I_DIM = 2048


def prepare_weights(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor):
    """Pack NVFP4 expert weights for SM100 with 32-column gate/up grouped W1/SF1."""
    return _nvfp4.prepare_weights(gate, up, down, interleave_group=32)


SF_VEC_SIZE = 16
_RESERVED_SMEM = 2048
_I32_MIN = -(1 << 31)

# NVFP4 power-of-two prescaling contract shared with _nvfp4.py:
# inputs are scaled by 2^5 (32) and weights by 2^10 (1024) to stay above the
# E4M3 subnormal floor, so raw FP32 MMA accumulators carry 2^15 (32768) units.
_ACT_SCALE = 32.0
_INV_ACT_SCALE = 1.0 / _ACT_SCALE  # 2^-5 = 0.03125
_WEIGHT_SCALE = 1024.0
_ACC_UNIT = _ACT_SCALE * _WEIGHT_SCALE  # 2^15 = 32768.0
_E2M1_MAX = 6.0

# MAGI-2 SwiGLU constants in FC1 accumulator units; sigmoid(a*g) = 0.5*(1 + tanh(0.5*a*g))
# folds the 0.5 factor into the downstream hidden quantization scale.
_ALPHA = 1.702
_LIMIT = 7.0
_CAP_ACC = _LIMIT * _ACC_UNIT
_UP_BIAS = _ACC_UNIT
_HALF_ALPHA_INV32K = 0.5 * _ALPHA / _ACC_UNIT
# Undo two 2^15 factors from gate * (up + 1) while keeping 2^5 for FC2 activations (2^-25).
_HIDDEN_GAIN = _ACT_SCALE / (_ACC_UNIT * _ACC_UNIT)
_HIDDEN_GAIN_DIV6 = _HIDDEN_GAIN / _E2M1_MAX
# Undo FC2's single 2^15 accumulator factor (2^-15).
_FC2_SCALE = 1.0 / _ACC_UNIT


class CuteDslSm100Nvfp4RouterConfig:
    """KernelConfig deriving SM100 3-in-1 router+encode+peak CuTe components, layouts, and SMEM/TMEM buffers."""

    SBIAS_HEADS = 4

    def __init__(
        self,
        dim: int = D_DIM,
        experts: int = 256,
        top_k: int = 8,
        bm: int = 128,
        bk: int = 64,
        epi_n: int = 32,
        normalize: bool = True,
        rank: bool = True,
        use_sbias: bool = True,
    ) -> None:
        if bm != 128 or bk != 64 or epi_n != 32:
            raise ValueError(f"unsupported router tile: bm={bm} bk={bk} epi_n={epi_n}")
        if dim not in (256, 512) or experts <= 0 or experts > 256:
            raise ValueError(f"unsupported router shape: D={dim} E={experts}")
        if top_k <= 0 or top_k > min(experts, 32):
            raise ValueError(f"unsupported router top_k: E={experts} K={top_k}")

        self.dim = dim
        self.experts = experts
        self.top_k = top_k
        self.bm = bm
        self.bk = bk
        self.epi_n = epi_n
        self.sbias_heads = self.SBIAS_HEADS
        self.use_sbias = bool(use_sbias)
        self.normalize = bool(normalize)
        self.rank = bool(rank)
        self.a_dtype = cutlass.BFloat16
        self.acc_dtype = cutlass.Float32

        self.ep = _ceil_div(experts, epi_n) * epi_n
        self.chunks = dim // bk
        self.mma_tiler = (bm, self.ep, bk)
        self.epi_wgs = 2 if (self.ep // epi_n) % 2 == 0 else 1
        self.n_sub = self.ep // epi_n // self.epi_wgs
        self.nlist = max(1, self.epi_wgs - 1)
        self.vec_bias = experts == self.ep and experts % 4 == 0

        self.a_stages = min(self.chunks, 4)
        if self.a_stages & (self.a_stages - 1) != 0:
            raise ValueError(
                f"router a_stages must be power of two, got {self.a_stages}"
            )
        self.a_stages_shift = self.a_stages.bit_length() - 1
        self.a_stages_mask = self.a_stages - 1

        a_bytes = self.a_stages * bm * bk * 2
        b_stage_bytes = self.ep * bk * 2
        bias_bytes = (self.sbias_heads * self.ep * 4 if self.use_sbias else 4) + 16
        lists_bytes = (
            self.nlist * bm * (3 * top_k + 1) * 4
            + 16
            + epi_n * bm * self.epi_wgs * 4
            + 16
            + bias_bytes
        )
        smem_cap = utils.get_smem_capacity_in_bytes("sm_100")
        self.b_stages = min(
            8, (smem_cap - _RESERVED_SMEM - lists_bytes - a_bytes) // b_stage_bytes
        )
        if self.b_stages < 2:
            raise ValueError(
                f"router tile for E={experts} does not fit SMEM (b_stages={self.b_stages})"
            )

        self.acc_stages = 2
        self.tmem_cols = (
            512
            if self.acc_stages * self.ep > 256
            else (256 if self.acc_stages * self.ep > 128 else 128)
        )
        if self.tmem_cols > 512:
            raise ValueError(f"router TMEM budget exceeded: {self.tmem_cols} > 512")

        self.mma_warp = 4 * self.epi_wgs
        self.tma_warp = self.mma_warp + 1
        self.enc_warp0 = self.tma_warp + 1
        self.enc_warps = 4
        self.threads = 32 * (self.enc_warp0 + self.enc_warps)

    @property
    def key(self) -> Tuple[int, ...]:
        return (
            self.dim,
            self.experts,
            self.top_k,
            self.bm,
            self.bk,
            self.epi_n,
            int(self.normalize),
            int(self.rank),
            int(self.use_sbias),
        )

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, CuteDslSm100Nvfp4RouterConfig) and self.key == other.key
        )

    def __hash__(self) -> int:
        return hash(self.key)

    def make_tiled_mma(self):
        mma_op = tcgen05.MmaF16BF16Op(
            self.a_dtype,
            self.acc_dtype,
            (self.bm, self.ep, 16),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(mma_op)
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id,)
        )
        return tiled_mma, cta_layout_vmnk

    def make_smem_layouts(self, tiled_mma):
        a_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.a_stages
        )
        b_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.a_dtype, self.b_stages
        )
        return a_smem_layout, b_smem_layout

    @cute.jit
    def make_tma_atoms(
        self,
        tiled_mma,
        cta_layout_vmnk,
        a_smem_layout,
        b_smem_layout,
        mX,
        mW,
        tokens,
        heads,
    ):
        mX3 = cute.make_tensor(
            mX.iterator,
            cute.make_layout(
                (tokens, self.dim, heads),
                stride=(cute.assume(heads * self.dim, divby=self.bk), 1, self.dim),
            ),
        )
        mW3 = cute.make_tensor(
            mW.iterator,
            cute.make_layout(
                (self.experts, self.dim, 3 * heads),
                stride=(self.dim, 1, self.experts * self.dim),
            ),
        )
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op,
            mX3,
            cute.slice_(a_smem_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cta_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            mW3,
            cute.slice_(b_smem_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cta_layout_vmnk.shape,
        )
        return tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b

    def make_t2r_copy_atom(self):
        return cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(self.epi_n), tcgen05.Pack.NONE),
            self.acc_dtype,
        )

    def make_shared_storage(self):
        cfg = self

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, cfg.a_stages * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, cfg.b_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, cfg.acc_stages * 2]
            enc_done_mbar: cute.struct.MemRange[cutlass.Int64, cfg.a_stages]
            enc_peak: cute.struct.MemRange[cutlass.Float32, 4]
            tmem_holding_buffer: cutlass.Int32
            lists: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Int32, cfg.nlist * cfg.bm * (3 * cfg.top_k + 1)
                ],
                16,
            ]
            qbuf: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, cfg.epi_n * cfg.bm * cfg.epi_wgs],
                16,
            ]
            bias: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float32,
                    (cfg.sbias_heads * cfg.ep) if cfg.use_sbias else 1,
                ],
                16,
            ]

        return SharedStorage


class CuteDslSm100Nvfp4FC1Config:
    """KernelConfig deriving SM100 1-CTA/2-CTA NVFP4 FC1 gather+SwiGLU+quant CuTe components, layouts, and buffers."""

    def __init__(
        self,
        k_dim: int = D_DIM,
        n_dim: int = 2 * I_DIM,
        bm: int = 128,
        bn: int = 128,
        bk: int = 256,
        cta_group: int = 2,
        epi_wgs: int = 3,
        h_epi_stages: int = 2,
        b_stages: int = 0,
        epi_regs: int = 136,
        prod_regs: int = 64,
        tail_split: bool = True,
        pdl: bool = True,
    ) -> None:
        if cta_group not in (1, 2):
            raise ValueError(f"fc1 cta_group must be 1 or 2, got {cta_group}")
        if bm != 128 or bn != 128 or bk != 256:
            raise ValueError(f"unsupported FC1 tile: bm={bm} bn={bn} bk={bk}")
        if k_dim != D_DIM or n_dim <= 0 or n_dim % bn != 0:
            raise ValueError(f"unsupported FC1 shape: K={k_dim} N={n_dim} (bn={bn})")
        n_tiles = n_dim // bn
        if tail_split and (n_tiles < 8 or (n_tiles & (n_tiles - 1)) != 0):
            raise ValueError(
                f"fc1 tail_split requires power-of-two n_tiles >= 8, got {n_tiles}"
            )
        if epi_wgs != 3 or h_epi_stages != 2:
            raise ValueError(
                f"unsupported FC1 epilogue config: epi_wgs={epi_wgs} h_epi_stages={h_epi_stages}"
            )
        if (
            epi_regs < 24
            or epi_regs > 256
            or epi_regs % 8 != 0
            or prod_regs < 24
            or prod_regs > 256
            or prod_regs % 8 != 0
        ):
            raise ValueError(
                f"invalid setmaxnreg counts: epi_regs={epi_regs} prod_regs={prod_regs}"
            )
        if 128 * epi_wgs * epi_regs + 128 * prod_regs > 65536:
            raise ValueError(f"FC1 RF budget exceeded: epi={epi_regs} prod={prod_regs}")

        self.k_dim = k_dim
        self.n_dim = n_dim
        self.bm = bm
        self.bn = bn
        self.bk = bk
        self.cta_group = cta_group
        self.num_k_tiles = k_dim // bk
        self.n_tiles = n_dim // bn
        self.epi_wgs = epi_wgs
        self.h_epi_stages = h_epi_stages
        self.epi_regs = epi_regs
        self.prod_regs = prod_regs
        self.h_cols_bytes = bn // 4
        self.hs_cols_per_tile = bn // (2 * SF_VEC_SIZE)
        self.a_bufs = 2
        self.tail_split = bool(tail_split)
        self.pdl = bool(pdl)

        self.a_dtype = cutlass.Float4E2M1FN
        self.b_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E4M3FN
        self.acc_dtype = cutlass.Float32
        self.cluster_shape_mn = (cta_group, 1)
        self.mma_tiler = (cta_group * bm, bn, bk)
        self.mma_tiler_sfb = (bm, bn, bk)
        self.epi_tile = (bm, 16)

        a_bytes = self.a_bufs * self.num_k_tiles * bm * (bk // 2)
        sfa_bytes = self.a_bufs * self.num_k_tiles * bm * (bk // SF_VEC_SIZE)
        h_bytes = epi_wgs * h_epi_stages * bm * self.h_cols_bytes
        hs_bytes = epi_wgs * bm * self.hs_cols_per_tile
        b_stage_bytes = (bn // cta_group) * (bk // 2) + bn * (bk // SF_VEC_SIZE)
        smem_cap = utils.get_smem_capacity_in_bytes("sm_100")
        max_b_stages = (
            smem_cap - a_bytes - sfa_bytes - h_bytes - hs_bytes - 8192
        ) // b_stage_bytes
        self.b_stages = min(8, max_b_stages) if b_stages == 0 else b_stages
        if self.b_stages < 2 or self.b_stages > min(8, max_b_stages):
            raise ValueError(
                f"fc1 b_stages={self.b_stages} out of SMEM budget [2, {min(8, max_b_stages)}]"
            )

        self.num_acc_stage = epi_wgs
        self.num_acc_tmem_cols = self.num_acc_stage * bn
        self.num_sfa_tmem_cols = 4 * (bk // 64)
        self.num_sfb_tmem_cols = 4 * (bk // 64)
        if (
            self.num_acc_tmem_cols
            + self.num_k_tiles * self.num_sfa_tmem_cols
            + self.num_sfb_tmem_cols
            > 512
        ):
            raise ValueError("fc1 TMEM budget exceeds 512 columns")
        self.num_tmem_alloc_cols = 512

        self.mma_warp = 4 * epi_wgs
        self.tma_warp = self.mma_warp + 1
        self.gather_warp0 = self.tma_warp + 1
        self.gather_warps = 2
        self.threads = 32 * (self.gather_warp0 + self.gather_warps)

    @property
    def key(self) -> Tuple[int, ...]:
        return (
            self.k_dim,
            self.n_dim,
            self.bm,
            self.bn,
            self.bk,
            self.cta_group,
            self.epi_wgs,
            self.h_epi_stages,
            self.b_stages,
            self.epi_regs,
            self.prod_regs,
            int(self.tail_split),
            int(self.pdl),
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CuteDslSm100Nvfp4FC1Config) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def make_tiled_mma(self):
        cta_grp = tcgen05.CtaGroup.TWO if self.cta_group == 2 else tcgen05.CtaGroup.ONE
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC_SIZE,
            cta_grp,
            (self.cta_group * self.bm, self.bn),
        )
        tiled_mma_cta1 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC_SIZE,
            tcgen05.CtaGroup.ONE,
            (self.bm, self.bn),
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_cta1.thr_id.shape,),
        )
        return tiled_mma, tiled_mma_cta1, cluster_layout_vmnk, cluster_layout_sfb_vmnk

    def make_smem_layouts(self, tiled_mma):
        a_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.a_bufs * self.num_k_tiles
        )
        sfa_smem_layout = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, SF_VEC_SIZE, self.a_bufs * self.num_k_tiles
        )
        b_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.b_stages
        )
        sfb_smem_layout = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC_SIZE, self.b_stages
        )
        h_swizzle = cute.make_swizzle(1, 4, 3)
        h_smem_1 = cute.make_composed_layout(
            h_swizzle,
            0,
            cute.make_layout(
                (self.bm, self.h_cols_bytes), stride=(self.h_cols_bytes, 1)
            ),
        )
        h_smem_staged = cute.make_composed_layout(
            h_swizzle,
            0,
            cute.make_layout(
                (self.bm, self.h_cols_bytes, self.epi_wgs * self.h_epi_stages),
                stride=(self.h_cols_bytes, 1, self.bm * self.h_cols_bytes),
            ),
        )
        return (
            a_smem_layout,
            sfa_smem_layout,
            b_smem_layout,
            sfb_smem_layout,
            h_smem_1,
            h_smem_staged,
        )

    @cute.jit
    def make_tma_atoms(
        self,
        tiled_mma,
        tiled_mma_cta1,
        cluster_layout_vmnk,
        cluster_layout_sfb_vmnk,
        b_smem_layout,
        sfb_smem_layout,
        h_smem_1,
        mB_u8,
        mSFB_raw,
        mH_u8,
        chunk_tiles,
    ):
        b_ptr = cute.recast_ptr(mB_u8.iterator, dtype=self.b_dtype)
        groups = cute.size(mB_u8, mode=[0]) // self.n_dim
        b_tensor = cute.make_tensor(
            b_ptr,
            cute.make_ordered_layout((self.n_dim, self.k_dim, groups), order=(1, 0, 2)),
        )
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
            (self.n_dim, self.k_dim, groups), SF_VEC_SIZE
        )
        sfb_tensor = cute.make_tensor(mSFB_raw.iterator, sfb_layout)
        h_tensor = cute.make_tensor(
            mH_u8.iterator,
            cute.make_ordered_layout(
                (self.bm, self.n_dim // 4, chunk_tiles), order=(1, 0, 2)
            ),
        )
        b_smem_1 = cute.slice_(b_smem_layout, (None, None, None, 0))
        sfb_smem_1 = cute.slice_(sfb_smem_layout, (None, None, None, 0))
        b_op = (
            sm100_utils.cluster_shape_to_tma_atom_B(
                self.cluster_shape_mn, tiled_mma.thr_id
            )
            if self.cta_group == 2
            else cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_tensor,
            b_smem_1,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        sfb_op = (
            sm100_utils.cluster_shape_to_tma_atom_SFB(
                self.cluster_shape_mn, tiled_mma.thr_id
            )
            if self.cta_group == 2
            else cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        )
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_1,
            self.mma_tiler_sfb,
            tiled_mma_cta1,
            cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_atom_h, tma_tensor_h = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            h_tensor,
            h_smem_1,
            (self.bm, self.h_cols_bytes),
        )
        b_tx_bytes = (
            cute.size_in_bytes(self.b_dtype, b_smem_1)
            + cute.size_in_bytes(self.sf_dtype, sfb_smem_1)
        ) * self.cta_group
        return (
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_h,
            tma_tensor_h,
            b_tx_bytes,
        )

    def make_t2r_copy_atom(self):
        return cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(self.epi_tile[1]), tcgen05.Pack.NONE),
            self.acc_dtype,
        )

    def make_shared_storage(
        self,
        a_smem_layout,
        sfa_smem_layout,
        b_smem_layout,
        sfb_smem_layout,
        h_smem_staged,
    ):
        cfg = self

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, cfg.a_bufs * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, cfg.b_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, cfg.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sH: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, cute.cosize(h_smem_staged.outer)],
                1024,
            ]
            sHS: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, cfg.epi_wgs * cfg.bm * cfg.hs_cols_per_tile
                ],
                128,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[cfg.a_dtype, cute.cosize(a_smem_layout.outer)],
                1024,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cfg.sf_dtype, cute.cosize(sfa_smem_layout)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cfg.b_dtype, cute.cosize(b_smem_layout.outer)],
                1024,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cfg.sf_dtype, cute.cosize(sfb_smem_layout)], 1024
            ]

        return SharedStorage


class CuteDslSm100Nvfp4FC2Config:
    """KernelConfig deriving SM100 1-CTA/2-CTA NVFP4 FC2 CuTe components, layouts, and SMEM/TMEM buffers."""

    def __init__(
        self,
        k_dim: int = I_DIM,
        n_dim: int = D_DIM,
        bm: int = 128,
        bn: int = 256,
        bk: int = 256,
        cta_group: int = 2,
        epi_n: int = 64,
        epi_stages: int = 2,
        ab_stages: int = 0,
        overlapping_accum: bool = True,
        pdl: bool = True,
    ) -> None:
        if cta_group not in (1, 2):
            raise ValueError(f"fc2 cta_group must be 1 or 2, got {cta_group}")
        if bm != 128 or bn != 256 or bk != 256 or epi_n not in (32, 64):
            raise ValueError(
                f"unsupported FC2 tile: bm={bm} bn={bn} bk={bk} epi_n={epi_n}"
            )
        if k_dim <= 0 or k_dim % bk != 0 or n_dim <= 0 or n_dim % bn != 0:
            raise ValueError(
                f"unsupported FC2 shape: K={k_dim} N={n_dim} (bk={bk} bn={bn})"
            )
        if epi_stages < 2:
            raise ValueError(
                f"fc2 epi_stages must be >= 2 for wait_group safety, got {epi_stages}"
            )
        if not overlapping_accum:
            raise ValueError("fc2 BN=256 requires overlapping_accum=True on SM100 TMEM")

        self.k_dim = k_dim
        self.n_dim = n_dim
        self.bm = bm
        self.bn = bn
        self.bk = bk
        self.cta_group = cta_group
        self.epi_n = epi_n
        self.epi_stages = epi_stages
        self.wait_group_n = epi_stages - 2
        self.overlapping_accum = True
        self.pdl = bool(pdl)

        self.num_k_tiles = k_dim // bk
        self.n_tiles = n_dim // bn
        self.num_subtiles = bn // epi_n
        self.a_dtype = cutlass.Float4E2M1FN
        self.b_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E4M3FN
        self.acc_dtype = cutlass.Float32
        self.c_dtype = cutlass.BFloat16
        self.cluster_shape_mn = (cta_group, 1)
        self.mma_tiler = (cta_group * bm, bn, bk)
        self.mma_tiler_a_cta1 = (bm, bn, bk)
        self.mma_tiler_sfb = (bm, bn, bk)
        self.epi_tile = (bm, epi_n)

        ab_stage_bytes = (
            bm * (bk // 2)
            + (bn // cta_group) * (bk // 2)
            + bm * (bk // SF_VEC_SIZE)
            + bn * (bk // SF_VEC_SIZE)
        )
        c_bytes = epi_stages * bm * epi_n * 2
        smem_cap = utils.get_smem_capacity_in_bytes("sm_100")
        max_ab_stages = (smem_cap - c_bytes - 4096) // ab_stage_bytes
        self.num_ab_stage = min(8, max_ab_stages) if ab_stages == 0 else ab_stages
        if self.num_ab_stage < 2 or self.num_ab_stage > max_ab_stages:
            raise ValueError(
                f"fc2 num_ab_stage={self.num_ab_stage} out of SMEM budget [2, {max_ab_stages}]"
            )

        self.num_acc_stage = 1
        self.num_sfa_tmem_cols = 4 * (bk // 64)
        self.num_sfb_tmem_cols = (bn // 128) * 4 * (bk // 64)
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_acc_tmem_cols = 512 - self.num_sf_tmem_cols
        self.acc_overlap_stride = self.num_acc_tmem_cols - bn
        if (
            self.acc_overlap_stride <= 0
            or self.acc_overlap_stride + bn > self.num_acc_tmem_cols
        ):
            raise ValueError("fc2 overlapping_accum does not fit SM100 512-col TMEM")
        self.iter_acc_early_release = _ceil_div(self.num_sf_tmem_cols, epi_n) - 1
        self.num_tmem_alloc_cols = 512

        self.mma_warp = 4
        self.tma_warp = 5
        self.threads = 32 * 6

    @property
    def key(self) -> Tuple[int, ...]:
        return (
            self.k_dim,
            self.n_dim,
            self.bm,
            self.bn,
            self.bk,
            self.cta_group,
            self.epi_n,
            self.epi_stages,
            self.num_ab_stage,
            int(self.overlapping_accum),
            int(self.pdl),
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CuteDslSm100Nvfp4FC2Config) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def make_tiled_mma(self):
        cta_grp = tcgen05.CtaGroup.TWO if self.cta_group == 2 else tcgen05.CtaGroup.ONE
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC_SIZE,
            cta_grp,
            (self.cta_group * self.bm, self.bn),
        )
        tiled_mma_cta1 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC_SIZE,
            tcgen05.CtaGroup.ONE,
            (self.bm, self.bn),
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_cta1.thr_id.shape,),
        )
        return tiled_mma, tiled_mma_cta1, cluster_layout_vmnk, cluster_layout_sfb_vmnk

    def make_smem_layouts(self, tiled_mma):
        a_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        b_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        sfa_smem_layout = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, SF_VEC_SIZE, self.num_ab_stage
        )
        sfb_smem_layout = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC_SIZE, self.num_ab_stage
        )
        c_smem_layout = sm100_utils.make_smem_layout_epi(
            self.c_dtype, utils.LayoutEnum.ROW_MAJOR, self.epi_tile, self.epi_stages
        )
        return (
            a_smem_layout,
            b_smem_layout,
            sfa_smem_layout,
            sfb_smem_layout,
            c_smem_layout,
        )

    @cute.jit
    def make_tma_atoms(
        self,
        tiled_mma,
        tiled_mma_cta1,
        cluster_layout_vmnk,
        cluster_layout_sfb_vmnk,
        a_smem_layout,
        b_smem_layout,
        sfa_smem_layout,
        sfb_smem_layout,
        c_smem_layout,
        mA_u8,
        mSFA_raw,
        mB_u8,
        mSFB_raw,
        mC_2d,
        chunk_tiles,
    ):
        a_ptr = cute.recast_ptr(mA_u8.iterator, dtype=self.a_dtype)
        b_ptr = cute.recast_ptr(mB_u8.iterator, dtype=self.b_dtype)
        groups = cute.size(mB_u8, mode=[0]) // self.n_dim
        total_tiles = cute.size(mC_2d, mode=[0]) // self.bm
        a_tensor = cute.make_tensor(
            a_ptr,
            cute.make_ordered_layout(
                (self.bm, self.k_dim, chunk_tiles), order=(1, 0, 2)
            ),
        )
        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
            (self.bm, self.k_dim, chunk_tiles), SF_VEC_SIZE
        )
        sfa_tensor = cute.make_tensor(mSFA_raw.iterator, sfa_layout)
        b_tensor = cute.make_tensor(
            b_ptr,
            cute.make_ordered_layout((self.n_dim, self.k_dim, groups), order=(1, 0, 2)),
        )
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
            (self.n_dim, self.k_dim, groups), SF_VEC_SIZE
        )
        sfb_tensor = cute.make_tensor(mSFB_raw.iterator, sfb_layout)
        c_tensor = cute.make_tensor(
            mC_2d.iterator,
            cute.make_ordered_layout(
                (self.bm, self.n_dim, total_tiles), order=(1, 0, 2)
            ),
        )
        a_smem_1 = cute.slice_(a_smem_layout, (None, None, None, 0))
        b_smem_1 = cute.slice_(b_smem_layout, (None, None, None, 0))
        sfa_smem_1 = cute.slice_(sfa_smem_layout, (None, None, None, 0))
        sfb_smem_1 = cute.slice_(sfb_smem_layout, (None, None, None, 0))
        c_smem_1 = cute.slice_(c_smem_layout, (None, None, 0))
        cta_grp = tcgen05.CtaGroup.TWO if self.cta_group == 2 else tcgen05.CtaGroup.ONE
        a_op = cpasync.CopyBulkTensorTileG2SOp(cta_grp)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a_tensor,
            a_smem_1,
            self.mma_tiler_a_cta1,
            tiled_mma_cta1,
            (1, 1, 1, 1),
        )
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa_tensor,
            sfa_smem_1,
            self.mma_tiler_a_cta1,
            tiled_mma_cta1,
            (1, 1, 1, 1),
            internal_type=cutlass.Int16,
        )
        b_op = (
            sm100_utils.cluster_shape_to_tma_atom_B(
                self.cluster_shape_mn, tiled_mma.thr_id
            )
            if self.cta_group == 2
            else cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_tensor,
            b_smem_1,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        sfb_op = (
            sm100_utils.cluster_shape_to_tma_atom_SFB(
                self.cluster_shape_mn, tiled_mma.thr_id
            )
            if self.cta_group == 2
            else cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        )
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_1,
            self.mma_tiler_sfb,
            tiled_mma_cta1,
            cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), c_tensor, c_smem_1, self.epi_tile
        )
        num_tma_load_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_1)
            + cute.size_in_bytes(self.b_dtype, b_smem_1)
            + cute.size_in_bytes(self.sf_dtype, sfa_smem_1)
            + cute.size_in_bytes(self.sf_dtype, sfb_smem_1)
        ) * self.cta_group
        return (
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            num_tma_load_bytes,
        )

    def make_t2r_copy_atom(self):
        return cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(self.epi_n), tcgen05.Pack.NONE),
            self.acc_dtype,
        )

    def make_r2s_copy_atom(self, tiled_t2r):
        return sm100_utils.get_smem_store_op(
            utils.LayoutEnum.ROW_MAJOR, self.c_dtype, self.acc_dtype, tiled_t2r
        )

    def make_shared_storage(
        self,
        a_smem_layout,
        b_smem_layout,
        sfa_smem_layout,
        sfb_smem_layout,
        c_smem_layout,
    ):
        cfg = self

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, cfg.num_ab_stage * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, cfg.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sC: cute.struct.Align[
                cute.struct.MemRange[cfg.c_dtype, cute.cosize(c_smem_layout.outer)],
                1024,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[cfg.a_dtype, cute.cosize(a_smem_layout.outer)],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cfg.b_dtype, cute.cosize(b_smem_layout.outer)],
                1024,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cfg.sf_dtype, cute.cosize(sfa_smem_layout)], 1024
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cfg.sf_dtype, cute.cosize(sfb_smem_layout)], 1024
            ]

        return SharedStorage


def _smem_to_tmem_sf_partition(sSF: cute.Tensor, tSF: cute.Tensor, cta_group: int = 2):
    """Build SMEM-to-TMEM scale-factor copy atom and partitioned descriptors for 1-CTA or 2-CTA."""
    tCsSF = cute.filter_zeros(sSF)
    tCtSF = cute.filter_zeros(tSF)
    grp = tcgen05.CtaGroup.TWO if cta_group == 2 else tcgen05.CtaGroup.ONE
    atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(grp), cutlass.Float8E4M3FN)
    tiled = tcgen05.make_s2t_copy(atom, tCtSF)
    thr = tiled.get_slice(0)
    tCs = tcgen05.get_s2t_smem_desc_tensor(tiled, thr.partition_S(tCsSF))
    tCt = thr.partition_D(tCtSF)
    return tiled, tCs, tCt


def _check_sm100(dev_idx: int) -> Tuple[int, int]:
    """Validate target device is SM100/SM103 (cc 10.0 / 10.3) and return (major, minor)."""
    major, minor = torch.cuda.get_device_capability(dev_idx)
    if (major, minor) not in ((10, 0), (10, 3)):
        raise ValueError(
            f"_nvfp4_sm100 requires SM100/SM103 (cc 10.0 or 10.3), got cc ({major}, {minor})"
        )
    return major, minor


@dsl_user_op
def _asm(code: str, constraints: str, *args, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [arg.ir_value(loc=loc, ip=ip) for arg in args],
        code,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_fence_before(*, loc=None, ip=None):
    _asm("tcgen05.fence::before_thread_sync;", "", loc=loc, ip=ip)


@dsl_user_op
def _tcgen05_fence_after(*, loc=None, ip=None):
    _asm("tcgen05.fence::after_thread_sync;", "", loc=loc, ip=ip)


@dsl_user_op
def _asm_f32(args, asm, constraints, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            args,
            asm,
            constraints,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ex2_ftz(val, *, loc=None, ip=None):
    return _asm_f32(
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _div_full(lhs, rhs, *, loc=None, ip=None):
    return _asm_f32(
        [
            cutlass.Float32(lhs).ir_value(loc=loc, ip=ip),
            cutlass.Float32(rhs).ir_value(loc=loc, ip=ip),
        ],
        "div.full.f32 $0, $1, $2;",
        "=f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _rcp_approx_ftz(val, *, loc=None, ip=None):
    return _asm_f32(
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32_bits(val, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.bitcast(
            T.i32(), cutlass.Float32(val).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
        )
    )


@dsl_user_op
def _bits_f32(bits, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.bitcast(
            T.f32(), cutlass.Int32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
        )
    )


@dsl_user_op
def _fmax_nan(lhs, rhs, *, loc=None, ip=None):
    """NaN-propagating float32 max."""
    return _asm_f32(
        [
            cutlass.Float32(lhs).ir_value(loc=loc, ip=ip),
            cutlass.Float32(rhs).ir_value(loc=loc, ip=ip),
        ],
        "max.NaN.f32 $0, $1, $2;",
        "=f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _smem_addr_u32(ptr, *, loc=None, ip=None):
    return cutlass.Int32(llvm.ptrtoint(T.i32(), ptr.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _smem_to_rmem_v4(addr, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [idx], loc=loc, ip=ip))
        for idx in range(4)
    )


@dsl_user_op
def _rmem_to_smem_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Uint32(val).ir_value(loc=loc, ip=ip) for val in (w0, w1, w2, w3)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _rmem_to_smem_u32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.b32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _gmem_to_rmem_v4(addr, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [idx], loc=loc, ip=ip))
        for idx in range(4)
    )


@dsl_user_op
def _rmem_to_gmem_v2(addr, w0, w1, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _rmem_to_gmem_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Uint32(val).ir_value(loc=loc, ip=ip) for val in (w0, w1, w2, w3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _pack_quad_u8(sc_u8: cutlass.Uint32, lane_in_quad: cutlass.Int32) -> cutlass.Uint32:
    """Pack 4 low-byte scales from each 4-lane quad into one uint32 across all 4 lanes."""
    peer1 = cute.arch.shuffle_sync_bfly(sc_u8, 1)
    pair16 = cutlass.select_(
        (lane_in_quad & 1) == 0,
        sc_u8 | (peer1 << cutlass.Uint32(8)),
        peer1 | (sc_u8 << cutlass.Uint32(8)),
    )
    peer2 = cute.arch.shuffle_sync_bfly(pair16, 2)
    return cutlass.select_(
        (lane_in_quad & 2) == 0,
        pair16 | (peer2 << cutlass.Uint32(16)),
        peer2 | (pair16 << cutlass.Uint32(16)),
    )


@dsl_user_op
def _rmem_to_gmem_cs_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Uint32(val).ir_value(loc=loc, ip=ip) for val in (w0, w1, w2, w3)],
        "st.global.cs.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_max_u32_gmem(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "atom.global.relaxed.gpu.max.u32 $0, [$1], $2;",
        "=r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _quant_bf16x16_to_nvfp4_peak(
    u0, u1, u2, u3, u4, u5, u6, u7, scale32, *, loc=None, ip=None
):
    """Quantize 16 bf16 values scaled by scale32 into (w0, w1, e4m3_u32, peak_nan_f32)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.f32()]),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip)
            for val in (u0, u1, u2, u3, u4, u5, u6, u7)
        ]
        + [cutlass.Float32(scale32).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 b0, b1, f16_pair;\n"
        "  .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15;\n"
        "  .reg .f32 a0, a1, m0, m1, m2, m3, m4, m5, m6, m7, pk, sc_raw, sc_q, inv;\n"
        "  .reg .b64 SC, V0, V1, V2, V3, V4, V5, V6, V7, INV, N0, N1, N2, N3;\n"
        "  .reg .b16 sc_pair, h0, h1;\n"
        "  .reg .b8 q0, q1, q2, q3;\n"
        "  mov.b64 SC, {$12, $12};\n"
        "  shl.b32 b0, $4, 16;  and.b32 b1, $4, 0xFFFF0000;  mov.b32 f0, b0;  mov.b32 f1, b1;\n"
        "  mov.b64 V0, {f0, f1};  mul.rn.f32x2 V0, V0, SC;  mov.b64 {f0, f1}, V0;\n"
        "  abs.f32 a0, f0;  abs.f32 a1, f1;  max.NaN.f32 m0, a0, a1;\n"
        "  shl.b32 b0, $5, 16;  and.b32 b1, $5, 0xFFFF0000;  mov.b32 f2, b0;  mov.b32 f3, b1;\n"
        "  mov.b64 V1, {f2, f3};  mul.rn.f32x2 V1, V1, SC;  mov.b64 {f2, f3}, V1;\n"
        "  abs.f32 a0, f2;  abs.f32 a1, f3;  max.NaN.f32 m1, a0, a1;\n"
        "  shl.b32 b0, $6, 16;  and.b32 b1, $6, 0xFFFF0000;  mov.b32 f4, b0;  mov.b32 f5, b1;\n"
        "  mov.b64 V2, {f4, f5};  mul.rn.f32x2 V2, V2, SC;  mov.b64 {f4, f5}, V2;\n"
        "  abs.f32 a0, f4;  abs.f32 a1, f5;  max.NaN.f32 m2, a0, a1;\n"
        "  shl.b32 b0, $7, 16;  and.b32 b1, $7, 0xFFFF0000;  mov.b32 f6, b0;  mov.b32 f7, b1;\n"
        "  mov.b64 V3, {f6, f7};  mul.rn.f32x2 V3, V3, SC;  mov.b64 {f6, f7}, V3;\n"
        "  abs.f32 a0, f6;  abs.f32 a1, f7;  max.NaN.f32 m3, a0, a1;\n"
        "  shl.b32 b0, $8, 16;  and.b32 b1, $8, 0xFFFF0000;  mov.b32 f8, b0;  mov.b32 f9, b1;\n"
        "  mov.b64 V4, {f8, f9};  mul.rn.f32x2 V4, V4, SC;  mov.b64 {f8, f9}, V4;\n"
        "  abs.f32 a0, f8;  abs.f32 a1, f9;  max.NaN.f32 m4, a0, a1;\n"
        "  shl.b32 b0, $9, 16;  and.b32 b1, $9, 0xFFFF0000;  mov.b32 f10, b0;  mov.b32 f11, b1;\n"
        "  mov.b64 V5, {f10, f11};  mul.rn.f32x2 V5, V5, SC;  mov.b64 {f10, f11}, V5;\n"
        "  abs.f32 a0, f10;  abs.f32 a1, f11;  max.NaN.f32 m5, a0, a1;\n"
        "  shl.b32 b0, $10, 16;  and.b32 b1, $10, 0xFFFF0000;  mov.b32 f12, b0;  mov.b32 f13, b1;\n"
        "  mov.b64 V6, {f12, f13};  mul.rn.f32x2 V6, V6, SC;  mov.b64 {f12, f13}, V6;\n"
        "  abs.f32 a0, f12;  abs.f32 a1, f13;  max.NaN.f32 m6, a0, a1;\n"
        "  shl.b32 b0, $11, 16;  and.b32 b1, $11, 0xFFFF0000;  mov.b32 f14, b0;  mov.b32 f15, b1;\n"
        "  mov.b64 V7, {f14, f15};  mul.rn.f32x2 V7, V7, SC;  mov.b64 {f14, f15}, V7;\n"
        "  abs.f32 a0, f14;  abs.f32 a1, f15;  max.NaN.f32 m7, a0, a1;\n"
        "  max.NaN.f32 m0, m0, m1;  max.NaN.f32 m2, m2, m3;\n"
        "  max.NaN.f32 m4, m4, m5;  max.NaN.f32 m6, m6, m7;\n"
        "  max.NaN.f32 m0, m0, m2;  max.NaN.f32 m4, m4, m6;  max.NaN.f32 pk, m0, m4;\n"
        "  mov.f32 $3, pk;\n"
        "  mul.rn.f32 sc_raw, pk, 0f3E2AAAAB;\n"
        "  max.f32 sc_raw, sc_raw, 0f3C800000;\n"
        "  min.f32 sc_raw, sc_raw, 0f43E00000;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 sc_pair, 0f00000000, sc_raw;\n"
        "  cvt.u32.u16 $2, sc_pair;\n"
        "  and.b32 $2, $2, 0xFF;\n"
        "  cvt.rn.f16x2.e4m3x2 f16_pair, sc_pair;\n"
        "  mov.b32 {h0, h1}, f16_pair;\n"
        "  cvt.f32.f16 sc_q, h0;\n"
        "  rcp.rn.f32 inv, sc_q;\n"
        "  mov.b64 INV, {inv, inv};\n"
        "  mul.rn.f32x2 N0, V0, INV;  mul.rn.f32x2 N1, V1, INV;\n"
        "  mul.rn.f32x2 N2, V2, INV;  mul.rn.f32x2 N3, V3, INV;\n"
        "  mov.b64 {f0, f1}, N0;  cvt.rn.satfinite.e2m1x2.f32 q0, f1, f0;\n"
        "  mov.b64 {f2, f3}, N1;  cvt.rn.satfinite.e2m1x2.f32 q1, f3, f2;\n"
        "  mov.b64 {f4, f5}, N2;  cvt.rn.satfinite.e2m1x2.f32 q2, f5, f4;\n"
        "  mov.b64 {f6, f7}, N3;  cvt.rn.satfinite.e2m1x2.f32 q3, f7, f6;\n"
        "  mov.b32 $0, {q0, q1, q2, q3};\n"
        "  mul.rn.f32x2 N0, V4, INV;  mul.rn.f32x2 N1, V5, INV;\n"
        "  mul.rn.f32x2 N2, V6, INV;  mul.rn.f32x2 N3, V7, INV;\n"
        "  mov.b64 {f8, f9}, N0;  cvt.rn.satfinite.e2m1x2.f32 q0, f9, f8;\n"
        "  mov.b64 {f10, f11}, N1;  cvt.rn.satfinite.e2m1x2.f32 q1, f11, f10;\n"
        "  mov.b64 {f12, f13}, N2;  cvt.rn.satfinite.e2m1x2.f32 q2, f13, f12;\n"
        "  mov.b64 {f14, f15}, N3;  cvt.rn.satfinite.e2m1x2.f32 q3, f15, f14;\n"
        "  mov.b32 $1, {q0, q1, q2, q3};\n"
        "}",
        "=r,=r,=r,=f,r,r,r,r,r,r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _swiglu_8pairs_packed(
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    r12,
    r13,
    r14,
    r15,
    cap_b,
    half_alpha_r,
    up_bias_b,
    *,
    loc=None,
    ip=None,
):
    """Compute 8 clamped 2x-scaled SwiGLU outputs into 4 packed .b64 f32x2 pairs plus abs-max peak."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i64(), T.i64(), T.i64(), T.i64(), T.f32()]),
        [
            cutlass.Float32(val).ir_value(loc=loc, ip=ip)
            for val in (
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                r6,
                r7,
                r8,
                r9,
                r10,
                r11,
                r12,
                r13,
                r14,
                r15,
                cap_b,
                half_alpha_r,
                up_bias_b,
            )
        ],
        "{\n"
        "  .reg .f32 g0, g1, u0, u1, z0, z1, t0, t1, h0, h1, a0, a1, m0;\n"
        "  .reg .b64 HA, UB, G, U, Z, TT, GS2, U1;\n"
        "  mov.b64 HA, {$22, $22};\n"
        "  mov.b64 UB, {$23, $23};\n"
        "  min.f32 g0, $5, $21;  min.f32 g1, $7, $21;\n"
        "  min.xorsign.abs.f32 u0, $6, $21;  min.xorsign.abs.f32 u1, $8, $21;\n"
        "  mov.b64 G, {g0, g1};  mov.b64 U, {u0, u1};\n"
        "  mul.rn.f32x2 Z, HA, G;  mov.b64 {z0, z1}, Z;\n"
        "  tanh.approx.f32 t0, z0;  tanh.approx.f32 t1, z1;\n"
        "  mov.b64 TT, {t0, t1};  fma.rn.f32x2 GS2, G, TT, G;\n"
        "  add.rn.f32x2 U1, U, UB;  mul.rn.f32x2 $0, GS2, U1;\n"
        "  mov.b64 {h0, h1}, $0;  abs.f32 a0, h0;  abs.f32 a1, h1;  max.f32 m0, a0, a1;\n"
        "  min.f32 g0, $9, $21;  min.f32 g1, $11, $21;\n"
        "  min.xorsign.abs.f32 u0, $10, $21;  min.xorsign.abs.f32 u1, $12, $21;\n"
        "  mov.b64 G, {g0, g1};  mov.b64 U, {u0, u1};\n"
        "  mul.rn.f32x2 Z, HA, G;  mov.b64 {z0, z1}, Z;\n"
        "  tanh.approx.f32 t0, z0;  tanh.approx.f32 t1, z1;\n"
        "  mov.b64 TT, {t0, t1};  fma.rn.f32x2 GS2, G, TT, G;\n"
        "  add.rn.f32x2 U1, U, UB;  mul.rn.f32x2 $1, GS2, U1;\n"
        "  mov.b64 {h0, h1}, $1;  abs.f32 a0, h0;  abs.f32 a1, h1;  max.f32 m0, m0, a0;  max.f32 m0, m0, a1;\n"
        "  min.f32 g0, $13, $21;  min.f32 g1, $15, $21;\n"
        "  min.xorsign.abs.f32 u0, $14, $21;  min.xorsign.abs.f32 u1, $16, $21;\n"
        "  mov.b64 G, {g0, g1};  mov.b64 U, {u0, u1};\n"
        "  mul.rn.f32x2 Z, HA, G;  mov.b64 {z0, z1}, Z;\n"
        "  tanh.approx.f32 t0, z0;  tanh.approx.f32 t1, z1;\n"
        "  mov.b64 TT, {t0, t1};  fma.rn.f32x2 GS2, G, TT, G;\n"
        "  add.rn.f32x2 U1, U, UB;  mul.rn.f32x2 $2, GS2, U1;\n"
        "  mov.b64 {h0, h1}, $2;  abs.f32 a0, h0;  abs.f32 a1, h1;  max.f32 m0, m0, a0;  max.f32 m0, m0, a1;\n"
        "  min.f32 g0, $17, $21;  min.f32 g1, $19, $21;\n"
        "  min.xorsign.abs.f32 u0, $18, $21;  min.xorsign.abs.f32 u1, $20, $21;\n"
        "  mov.b64 G, {g0, g1};  mov.b64 U, {u0, u1};\n"
        "  mul.rn.f32x2 Z, HA, G;  mov.b64 {z0, z1}, Z;\n"
        "  tanh.approx.f32 t0, z0;  tanh.approx.f32 t1, z1;\n"
        "  mov.b64 TT, {t0, t1};  fma.rn.f32x2 GS2, G, TT, G;\n"
        "  add.rn.f32x2 U1, U, UB;  mul.rn.f32x2 $3, GS2, U1;\n"
        "  mov.b64 {h0, h1}, $3;  abs.f32 a0, h0;  abs.f32 a1, h1;  max.f32 m0, m0, a0;  max.f32 $4, m0, a1;\n"
        "}",
        "=&l,=&l,=&l,=l,=f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int64(llvm.extractvalue(T.i64(), res, [0], loc=loc, ip=ip)),
        cutlass.Int64(llvm.extractvalue(T.i64(), res, [1], loc=loc, ip=ip)),
        cutlass.Int64(llvm.extractvalue(T.i64(), res, [2], loc=loc, ip=ip)),
        cutlass.Int64(llvm.extractvalue(T.i64(), res, [3], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [4], loc=loc, ip=ip)),
    )


@dsl_user_op
def _quant_pack_e2m1x8_packed(
    pair0, pair1, pair2, pair3, inv_unit, *, loc=None, ip=None
):
    """Scale 4 packed .b64 f32x2 pairs by inv_unit and pack into 4 E2M1x2 bytes."""
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int64(pair0).ir_value(loc=loc, ip=ip),
                cutlass.Int64(pair1).ir_value(loc=loc, ip=ip),
                cutlass.Int64(pair2).ir_value(loc=loc, ip=ip),
                cutlass.Int64(pair3).ir_value(loc=loc, ip=ip),
                cutlass.Float32(inv_unit).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .b64 INV, N0, N1, N2, N3;\n"
            "  .reg .f32 n0, n1, n2, n3, n4, n5, n6, n7;\n"
            "  .reg .b8 v0, v1, v2, v3;\n"
            "  mov.b64 INV, {$5, $5};\n"
            "  mul.rn.f32x2 N0, $1, INV;\n"
            "  mul.rn.f32x2 N1, $2, INV;\n"
            "  mul.rn.f32x2 N2, $3, INV;\n"
            "  mul.rn.f32x2 N3, $4, INV;\n"
            "  mov.b64 {n0, n1}, N0;  cvt.rn.satfinite.e2m1x2.f32 v0, n1, n0;\n"
            "  mov.b64 {n2, n3}, N1;  cvt.rn.satfinite.e2m1x2.f32 v1, n3, n2;\n"
            "  mov.b64 {n4, n5}, N2;  cvt.rn.satfinite.e2m1x2.f32 v2, n5, n4;\n"
            "  mov.b64 {n6, n7}, N3;  cvt.rn.satfinite.e2m1x2.f32 v3, n7, n6;\n"
            "  mov.b32 $0, {v0, v1, v2, v3};\n"
            "}",
            "=r,l,l,l,l,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _router_insert(best_key, best_exp, best_score, key_val, exp_id, score, top_k, lex):
    greater = []
    for pos in range(top_k):
        if lex:
            greater.append(
                cutlass.select_(
                    key_val == best_key[pos],
                    exp_id < best_exp[pos],
                    key_val > best_key[pos],
                )
            )
        else:
            greater.append(key_val > best_key[pos])
    exp_i32 = cutlass.Int32(exp_id)
    for pos in range(top_k - 1, 0, -1):
        best_key[pos] = cutlass.select_(
            greater[pos - 1],
            best_key[pos - 1],
            cutlass.select_(greater[pos], key_val, best_key[pos]),
        )
        best_exp[pos] = cutlass.select_(
            greater[pos - 1],
            best_exp[pos - 1],
            cutlass.select_(greater[pos], exp_i32, best_exp[pos]),
        )
        best_score[pos] = cutlass.select_(
            greater[pos - 1],
            best_score[pos - 1],
            cutlass.select_(greater[pos], score, best_score[pos]),
        )
    best_score[0] = cutlass.select_(greater[0], score, best_score[0])
    best_key[0] = cutlass.select_(greater[0], key_val, best_key[0])
    best_exp[0] = cutlass.select_(greater[0], exp_i32, best_exp[0])


def _router_score(acc_val):
    return _div_full(1.0, 1.0 + _ex2_ftz(acc_val * -1.4426950408889634))


def _router_key(score, bias):
    bits = _f32_bits(score + bias)
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


def _router_key_insert_all(
    best_key,
    best_exp,
    best_score,
    acc_rmem,
    bias_rmem,
    col_base,
    experts,
    ep,
    top_k,
    epi_n,
):
    for col_off in range(epi_n):
        col_idx = col_base + col_off
        score = _router_score(acc_rmem[col_off])
        key_val = _router_key(score, bias_rmem[col_off])
        if ep != experts:
            key_val = cutlass.select_(
                col_idx < experts, key_val, cutlass.Int32(_I32_MIN)
            )
        _router_insert(
            best_key, best_exp, best_score, key_val, col_idx, score, top_k, False
        )


class CuteDslSm100Nvfp4RouterEncodePeak:
    """3-in-1 SM100 tcgen05 router fused with speculative boost=1 NVFP4 encode and peak reduction."""

    def __init__(self, cfg: CuteDslSm100Nvfp4RouterConfig):
        self.cfg = cfg

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mW: cute.Tensor,
        mBias: cute.Tensor,
        mIdx: cute.Tensor,
        mProb: cute.Tensor,
        mCnt: cute.Tensor,
        mRank: cute.Tensor,
        mAQ: cute.Tensor,
        mAS: cute.Tensor,
        mPeak: cute.Tensor,
        tokens: cutlass.Int32,
        heads: cutlass.Int32,
        route_scale: cutlass.Float32,
        norm_eps: cutlass.Float32,
        num_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        cfg = self.cfg
        tiled_mma, cta_layout_vmnk = cfg.make_tiled_mma()
        a_smem_layout, b_smem_layout = cfg.make_smem_layouts(tiled_mma)
        tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = cfg.make_tma_atoms(
            tiled_mma,
            cta_layout_vmnk,
            a_smem_layout,
            b_smem_layout,
            mX,
            mW,
            tokens,
            heads,
        )
        self.shared_storage = cfg.make_shared_storage()
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            mBias,
            mIdx,
            mProb,
            mCnt,
            mRank,
            mAQ,
            mAS,
            mPeak,
            tokens,
            heads,
            route_scale,
            norm_eps,
            a_smem_layout,
            b_smem_layout,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(cfg.threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _run_encode_warps(
        self,
        tidx,
        bidx,
        grid_ctas,
        num_tiles,
        tokens,
        heads,
        sA,
        sPeak,
        mAQ,
        mAS,
        mPeak,
        a_pipe,
        enc_done_ptr,
        enc_bar,
    ):
        cfg = self.cfg
        enc_tid = tidx - cfg.enc_warp0 * 32
        enc_warp = enc_tid >> 5
        enc_lane = enc_tid & 31
        row_local = enc_tid >> 2
        blk_local = enc_tid & 3
        sA_smem = _smem_addr_u32(sA.iterator)
        aq_base = mAQ.iterator.toint()
        as_base = mAS.iterator.toint()
        scale32 = cutlass.Float32(_ACT_SCALE)
        thr_peak = cutlass.Float32(0.0)
        enc_step = cutlass.Int32(0)

        sc_s0 = cute.make_rmem_tensor((4,), cutlass.Uint32)
        sc_s1 = cute.make_rmem_tensor((4,), cutlass.Uint32)
        chunk_lo = blk_local << 1
        chunk_hi = chunk_lo | 1

        tile_idx = bidx
        while tile_idx < num_tiles:
            token_blk = tile_idx // heads
            head_idx = tile_idx - token_blk * heads
            for d_chunk in cutlass.range(cfg.chunks, unroll=1):
                a_idx = enc_step & cfg.a_stages_mask
                a_phase = (enc_step >> cfg.a_stages_shift) & 1
                enc_a_state = pipeline.PipelineState(
                    cfg.a_stages, enc_step, a_idx, a_phase
                )
                a_pipe.consumer_wait(enc_a_state)
                stage_a = sA_smem + a_idx * (cfg.bm * cfg.bk * 2)
                for pass_idx in cutlass.range_constexpr(4):
                    row_idx = row_local + pass_idx * 32
                    token_idx = token_blk * cfg.bm + row_idx
                    sc_u8 = cutlass.Uint32(0)
                    if token_idx < tokens:
                        row_sw = row_idx & 7
                        smem_row = stage_a + row_idx * (cfg.bk * 2)
                        u0, u1, u2, u3 = _smem_to_rmem_v4(
                            smem_row + (((2 * blk_local) ^ row_sw) * 16)
                        )
                        u4, u5, u6, u7 = _smem_to_rmem_v4(
                            smem_row + (((2 * blk_local + 1) ^ row_sw) * 16)
                        )
                        w0, w1, sc_u8, blk_peak = _quant_bf16x16_to_nvfp4_peak(
                            u0, u1, u2, u3, u4, u5, u6, u7, scale32
                        )
                        thr_peak = _fmax_nan(thr_peak, blk_peak)
                        global_row = cutlass.Int64(token_idx) * heads + head_idx
                        _rmem_to_gmem_v2(
                            aq_base
                            + global_row * (cfg.dim >> 1)
                            + d_chunk * 32
                            + blk_local * 8,
                            w0,
                            w1,
                        )
                    w_chunk = _pack_quad_u8(sc_u8, blk_local)
                    if cutlass.const_expr(cfg.dim == 256):
                        sc_s0[pass_idx] = cutlass.select_(
                            d_chunk == blk_local, w_chunk, sc_s0[pass_idx]
                        )
                    else:
                        sc_s0[pass_idx] = cutlass.select_(
                            d_chunk == chunk_lo, w_chunk, sc_s0[pass_idx]
                        )
                        sc_s1[pass_idx] = cutlass.select_(
                            d_chunk == chunk_hi, w_chunk, sc_s1[pass_idx]
                        )
                enc_bar.arrive_and_wait()
                if enc_tid == 0:
                    cute.arch.mbarrier_arrive(enc_done_ptr + a_idx)
                enc_step = enc_step + cutlass.Int32(1)
            if cutlass.const_expr(cfg.dim == 256):
                quad_base = enc_lane & ~3
                for pass_idx in cutlass.range_constexpr(4):
                    v0 = cute.arch.shuffle_sync(sc_s0[pass_idx], quad_base)
                    v1 = cute.arch.shuffle_sync(sc_s0[pass_idx], quad_base | 1)
                    v2 = cute.arch.shuffle_sync(sc_s0[pass_idx], quad_base | 2)
                    v3 = cute.arch.shuffle_sync(sc_s0[pass_idx], quad_base | 3)
                    row_idx = row_local + pass_idx * 32
                    token_idx = token_blk * cfg.bm + row_idx
                    if blk_local == 0 and token_idx < tokens:
                        global_row = cutlass.Int64(token_idx) * heads + head_idx
                        _rmem_to_gmem_v4(as_base + global_row * 16, v0, v1, v2, v3)
            else:
                for pass_idx in cutlass.range_constexpr(4):
                    row_idx = row_local + pass_idx * 32
                    token_idx = token_blk * cfg.bm + row_idx
                    if token_idx < tokens:
                        global_row = cutlass.Int64(token_idx) * heads + head_idx
                        _rmem_to_gmem_v2(
                            as_base + global_row * (cfg.dim >> 4) + blk_local * 8,
                            sc_s0[pass_idx],
                            sc_s1[pass_idx],
                        )
            tile_idx += grid_ctas

        for off in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_bfly(thr_peak, 1 << off)
            thr_peak = _fmax_nan(thr_peak, other)
        if enc_lane == 0:
            sPeak[enc_warp] = thr_peak
        enc_bar.arrive_and_wait()
        if enc_tid == 0:
            cta_peak = _fmax_nan(
                _fmax_nan(sPeak[0], sPeak[1]), _fmax_nan(sPeak[2], sPeak[3])
            )
            true_peak = cta_peak * cutlass.Float32(_INV_ACT_SCALE)
            peak_bits = cutlass.select_(
                true_peak != true_peak, cutlass.Int32(0x7F800000), _f32_bits(true_peak)
            )
            _atomic_max_u32_gmem(mPeak.iterator.toint(), cutlass.Uint32(peak_bits))

    @cute.jit
    def _run_tma_warp(
        self,
        bidx,
        grid_ctas,
        num_tiles,
        heads,
        tiled_mma,
        tma_atom_a,
        mA,
        tma_atom_b,
        mB,
        sA,
        sB,
        a_producer,
        b_producer,
        enc_done_ptr,
    ):
        cfg = self.cfg
        thr_mma = tiled_mma.get_slice(0)
        gA = cute.local_tile(
            mA, cute.slice_(cfg.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB = cute.local_tile(
            mB, cute.slice_(cfg.mma_tiler, (0, None, None)), (None, None, None)
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA), 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
        )
        tma_step = cutlass.Int32(0)
        tile_idx = bidx
        while tile_idx < num_tiles:
            token_blk = tile_idx // heads
            head_idx = tile_idx - token_blk * heads
            for d_chunk in cutlass.range(cfg.chunks, unroll=1):
                if tma_step >= cfg.a_stages:
                    cute.arch.mbarrier_wait(
                        enc_done_ptr + (tma_step & cfg.a_stages_mask),
                        ((tma_step >> cfg.a_stages_shift) - 1) & 1,
                    )
                a_handle = a_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, token_blk, d_chunk, head_idx)],
                    tAsA[(None, a_handle.index)],
                    tma_bar_ptr=a_handle.barrier,
                )
                tma_step = tma_step + cutlass.Int32(1)
                for term_idx in cutlass.range_constexpr(3):
                    b_handle = b_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, 0, d_chunk, term_idx * heads + head_idx)],
                        tBsB[(None, b_handle.index)],
                        tma_bar_ptr=b_handle.barrier,
                    )
            tile_idx += grid_ctas
        a_producer.tail()
        b_producer.tail()

    @cute.jit
    def _run_mma_warp(
        self,
        bidx,
        grid_ctas,
        num_tiles,
        tiled_mma,
        sA,
        sB,
        tCtAcc_fake,
        tmem,
        a_consumer,
        b_consumer,
        acc_producer,
    ):
        cfg = self.cfg
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        num_kphases = cute.size(tCrA, mode=[2])
        tile_idx = bidx
        while tile_idx < num_tiles:
            acc_empty = acc_producer.acquire_and_advance()
            tCtAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for _d_chunk in cutlass.range(cfg.chunks, unroll=1):
                a_handle = a_consumer.wait_and_advance()
                for _term in cutlass.range_constexpr(3):
                    b_handle = b_consumer.wait_and_advance()
                    for k_phase in cutlass.range_constexpr(num_kphases):
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, k_phase, a_handle.index)],
                            tCrB[(None, None, k_phase, b_handle.index)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    b_handle.release()
                a_handle.release()
            acc_empty.commit()
            tile_idx += grid_ctas
        acc_producer.tail()

    @cute.jit
    def _run_epilogue_warps(
        self,
        warp_idx,
        tidx,
        bidx,
        grid_ctas,
        num_tiles,
        tokens,
        heads,
        route_scale,
        norm_eps,
        sBias,
        mBias,
        mIdx,
        mProb,
        mCnt,
        mRank,
        sList,
        sQ,
        tCtAcc_fake,
        tmem,
        acc_consumer,
        epi_bar,
        list_full_bar,
        list_empty_bar,
    ):
        cfg = self.cfg
        experts, top_k = cfg.experts, cfg.top_k
        wg_idx = warp_idx >> 2
        epi_tid = tidx & 127
        tmem.allocate(cfg.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(cfg.acc_dtype)
        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        t2r_atom = cfg.make_t2r_copy_atom()
        tAcc_div = cute.flat_divide(
            tCtAcc_base[((None, None), 0, 0, None)], (cfg.bm, cfg.epi_n)
        )
        tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_div[(None, None, 0, 0, 0)])
        thr_t2r = tiled_t2r.get_slice(epi_tid)
        tTR_tAcc = thr_t2r.partition_S(tAcc_div)
        tTR_rAcc = cute.make_rmem_tensor(
            thr_t2r.partition_D(cute.make_identity_tensor((cfg.bm, cfg.epi_n))).shape,
            cfg.acc_dtype,
        )
        rBias = cute.make_rmem_tensor((cfg.epi_n,), cfg.acc_dtype)
        best_key = cute.make_rmem_tensor((top_k,), cutlass.Int32)
        best_exp = cute.make_rmem_tensor((top_k,), cutlass.Int32)
        best_score = cute.make_rmem_tensor((top_k,), cfg.acc_dtype)
        sL = cute.make_tensor(
            sList.iterator,
            cute.make_layout(
                (cfg.bm, 3 * top_k, cfg.nlist),
                stride=(3 * top_k + 1, 1, cfg.bm * (3 * top_k + 1)),
            ),
        )
        pend_rank = cute.make_rmem_tensor((top_k,), cutlass.Int32)
        pend_row = cute.make_rmem_tensor((1,), cutlass.Int64)
        pend_row[0] = cutlass.Int64(-1)
        tile_idx = bidx
        while tile_idx < num_tiles:
            token_blk = tile_idx // heads
            head_idx = tile_idx - token_blk * heads
            head_exp_base = head_idx * experts
            acc_full = acc_consumer.wait_and_advance()
            for top_idx in cutlass.range_constexpr(top_k):
                best_key[top_idx] = cutlass.Int32(_I32_MIN)
                best_exp[top_idx] = cutlass.Int32(1 << 30)
                best_score[top_idx] = 0.0
            for sub_iter in cutlass.range(cfg.n_sub, unroll=1):
                subtile = sub_iter * cfg.epi_wgs + wg_idx
                cute.copy(
                    tiled_t2r,
                    tTR_tAcc[(None, None, None, 0, subtile, acc_full.index)],
                    tTR_rAcc,
                )
                cute.arch.fence_view_async_tmem_load()
                if sub_iter == cfg.n_sub - 1:
                    with cute.arch.elect_one():
                        acc_full.release()
                col_base = subtile * cfg.epi_n
                if cutlass.const_expr(cfg.use_sbias):
                    gBias = cute.make_tensor(
                        sBias.iterator
                        + cute.assume(head_idx * cfg.ep + col_base, divby=4),
                        cute.make_layout(cfg.epi_n),
                    )
                    cute.autovec_copy(gBias, rBias)
                elif cutlass.const_expr(cfg.vec_bias):
                    gBias = cute.make_tensor(
                        mBias.iterator + cute.assume(head_exp_base + col_base, divby=4),
                        cute.make_layout(cfg.epi_n),
                    )
                    cute.autovec_copy(gBias, rBias)
                else:
                    for col_off in cutlass.range_constexpr(cfg.epi_n):
                        rBias[col_off] = 0.0
                        if col_base + col_off < experts:
                            rBias[col_off] = mBias[head_exp_base + col_base + col_off]
                if sub_iter == 0:
                    _router_key_insert_all(
                        best_key,
                        best_exp,
                        best_score,
                        tTR_rAcc,
                        rBias,
                        col_base,
                        experts,
                        cfg.ep,
                        top_k,
                        cfg.epi_n,
                    )
                else:
                    thresh = best_key[top_k - 1]
                    cand_mask = cutlass.Int32(0)
                    for col_off in cutlass.range_constexpr(cfg.epi_n):
                        score = _router_score(tTR_rAcc[col_off])
                        key_val = _router_key(score, rBias[col_off])
                        if cutlass.const_expr(cfg.ep != experts):
                            key_val = cutlass.select_(
                                col_base + col_off < experts,
                                key_val,
                                cutlass.Int32(_I32_MIN),
                            )
                        if key_val > thresh:
                            sQ[col_off, tidx] = _f32_bits(score)
                            cand_mask = cand_mask | cutlass.Int32(
                                1 << col_off if col_off < 31 else _I32_MIN
                            )
                    while cute.arch.vote_any_sync(cand_mask != 0):
                        low_bit = cand_mask & (cutlass.Int32(0) - cand_mask)
                        cand_mask = cand_mask ^ low_bit
                        cand_col = cute.arch.popc(low_bit - 1) & (cfg.epi_n - 1)
                        score = _bits_f32(sQ[cand_col, tidx])
                        bias_val = cutlass.Float32(0.0)
                        if low_bit != 0:
                            if cutlass.const_expr(cfg.use_sbias):
                                bias_val = sBias[
                                    head_idx * cfg.ep + col_base + cand_col
                                ]
                            else:
                                bias_val = mBias[head_exp_base + col_base + cand_col]
                        cand_key = cutlass.select_(
                            low_bit != 0,
                            _router_key(score, bias_val),
                            cutlass.Int32(_I32_MIN),
                        )
                        _router_insert(
                            best_key,
                            best_exp,
                            best_score,
                            cand_key,
                            col_base + cand_col,
                            score,
                            top_k,
                            False,
                        )
            if cutlass.const_expr(cfg.epi_wgs > 1):
                if wg_idx > 0:
                    for top_idx in cutlass.range_constexpr(top_k):
                        sL[epi_tid, top_idx, wg_idx - 1] = best_key[top_idx]
                        sL[epi_tid, top_k + top_idx, wg_idx - 1] = best_exp[top_idx]
                        sL[epi_tid, 2 * top_k + top_idx, wg_idx - 1] = _f32_bits(
                            best_score[top_idx]
                        )
                    list_full_bar.arrive()
                    list_empty_bar.arrive_and_wait()
                else:
                    list_full_bar.arrive_and_wait()
                    for peer_wg in cutlass.range_constexpr(cfg.epi_wgs - 1):
                        for top_idx in cutlass.range_constexpr(top_k):
                            _router_insert(
                                best_key,
                                best_exp,
                                best_score,
                                sL[epi_tid, top_idx, peer_wg],
                                sL[epi_tid, top_k + top_idx, peer_wg],
                                _bits_f32(sL[epi_tid, 2 * top_k + top_idx, peer_wg]),
                                top_k,
                                True,
                            )
                    list_empty_bar.arrive()
            token_idx = token_blk * cfg.bm + epi_tid
            if cutlass.const_expr(cfg.rank):
                if wg_idx == 0 and pend_row[0] >= 0:
                    for top_idx in cutlass.range_constexpr(top_k):
                        mRank[pend_row[0] * top_k + top_idx] = pend_rank[top_idx]
                pend_row[0] = cutlass.Int64(-1)
            if wg_idx == 0 and token_idx < tokens:
                total_score = best_score[0]
                for top_idx in cutlass.range_constexpr(1, top_k):
                    total_score = total_score + best_score[top_idx]
                denom = cute.arch.fmax(total_score, norm_eps)
                global_row = cutlass.Int64(token_idx) * heads + head_idx
                for top_idx in cutlass.range_constexpr(top_k):
                    e_sel = best_exp[top_idx]
                    score = best_score[top_idx]
                    prob = (
                        _div_full(score, denom)
                        if cutlass.const_expr(cfg.normalize)
                        else score
                    )
                    mIdx[global_row * top_k + top_idx] = e_sel
                    mProb[global_row * top_k + top_idx] = prob * route_scale
                    if cutlass.const_expr(cfg.rank):
                        pend_rank[top_idx] = cute.arch.atomic_add(
                            mCnt.iterator + (head_exp_base + e_sel),
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="gpu",
                        )
                if cutlass.const_expr(cfg.rank):
                    pend_row[0] = global_row
            tile_idx += grid_ctas
        if cutlass.const_expr(cfg.rank):
            if wg_idx == 0 and pend_row[0] >= 0:
                for top_idx in cutlass.range_constexpr(top_k):
                    mRank[pend_row[0] * top_k + top_idx] = pend_rank[top_idx]
        epi_bar.arrive_and_wait()
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        mBias: cute.Tensor,
        mIdx: cute.Tensor,
        mProb: cute.Tensor,
        mCnt: cute.Tensor,
        mRank: cute.Tensor,
        mAQ: cute.Tensor,
        mAS: cute.Tensor,
        mPeak: cute.Tensor,
        tokens: cutlass.Int32,
        heads: cutlass.Int32,
        route_scale: cutlass.Float32,
        norm_eps: cutlass.Float32,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
    ):
        cfg = self.cfg
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_ctas, _, _ = cute.arch.grid_dim()
        if warp_idx == cfg.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sList = storage.lists.get_tensor(
            cute.make_layout(cfg.nlist * cfg.bm * (3 * cfg.top_k + 1))
        )
        sQ = storage.qbuf.get_tensor(
            cute.make_layout(
                (cfg.epi_n, cfg.bm * cfg.epi_wgs), stride=(cfg.bm * cfg.epi_wgs, 1)
            )
        )
        sBias = storage.bias.get_tensor(
            cute.make_layout((cfg.sbias_heads * cfg.ep) if cfg.use_sbias else 1)
        )
        sPeak = storage.enc_peak.get_tensor(cute.make_layout(4))
        if cutlass.const_expr(cfg.use_sbias):
            bias_idx = tidx
            while bias_idx < heads * cfg.ep:
                head_b = bias_idx // cfg.ep
                exp_b = bias_idx - head_b * cfg.ep
                sBias[bias_idx] = (
                    mBias[head_b * cfg.experts + exp_b]
                    if exp_b < cfg.experts
                    else cutlass.Float32(0.0)
                )
                bias_idx += cfg.threads
        tmem_bar = pipeline.NamedBarrier(
            barrier_id=1, num_threads=32 * (1 + 4 * cfg.epi_wgs)
        )
        epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 4 * cfg.epi_wgs)
        list_full_bar = pipeline.NamedBarrier(
            barrier_id=3, num_threads=128 * cfg.epi_wgs
        )
        list_empty_bar = pipeline.NamedBarrier(
            barrier_id=4, num_threads=128 * cfg.epi_wgs
        )
        enc_bar = pipeline.NamedBarrier(barrier_id=5, num_threads=32 * cfg.enc_warps)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buffer.ptr,
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=0,
        )
        cta_layout_vmnk = cute.make_layout((1, 1, 1, 1))
        a_bytes = cute.size_in_bytes(
            cutlass.BFloat16, cute.select(a_smem_layout, mode=[0, 1, 2])
        )
        b_bytes = cute.size_in_bytes(
            cutlass.BFloat16, cute.select(b_smem_layout, mode=[0, 1, 2])
        )
        a_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=cfg.a_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=a_bytes,
            cta_layout_vmnk=cta_layout_vmnk,
        )
        a_producer, a_consumer = a_pipe.make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=cfg.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=b_bytes,
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=cfg.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=4 * cfg.epi_wgs
            ),
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()

        enc_done_ptr = storage.enc_done_mbar.data_ptr()
        if tidx == 0:
            for stage_idx in cutlass.range_constexpr(cfg.a_stages):
                cute.arch.mbarrier_init(enc_done_ptr + stage_idx, 1)
            cute.arch.mbarrier_init_fence()
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sA = smem.allocate_tensor(
            cutlass.BFloat16,
            a_smem_layout.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout.inner,
        )
        sB = smem.allocate_tensor(
            cutlass.BFloat16,
            b_smem_layout.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout.inner,
        )
        acc_shape = tiled_mma.partition_shape_C(cfg.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, cfg.acc_stages))
        pipeline_init_wait(cluster_shape_mn=(1, 1))
        cute.arch.sync_threads()

        num_tiles = heads * ((tokens + cfg.bm - 1) >> 7)
        if warp_idx >= cfg.enc_warp0:
            self._run_encode_warps(
                tidx,
                bidx,
                grid_ctas,
                num_tiles,
                tokens,
                heads,
                sA,
                sPeak,
                mAQ,
                mAS,
                mPeak,
                a_pipe,
                enc_done_ptr,
                enc_bar,
            )
        elif warp_idx == cfg.tma_warp:
            self._run_tma_warp(
                bidx,
                grid_ctas,
                num_tiles,
                heads,
                tiled_mma,
                tma_atom_a,
                mA,
                tma_atom_b,
                mB,
                sA,
                sB,
                a_producer,
                b_producer,
                enc_done_ptr,
            )
        elif warp_idx == cfg.mma_warp:
            self._run_mma_warp(
                bidx,
                grid_ctas,
                num_tiles,
                tiled_mma,
                sA,
                sB,
                tCtAcc_fake,
                tmem,
                a_consumer,
                b_consumer,
                acc_producer,
            )
        elif warp_idx < cfg.mma_warp:
            self._run_epilogue_warps(
                warp_idx,
                tidx,
                bidx,
                grid_ctas,
                num_tiles,
                tokens,
                heads,
                route_scale,
                norm_eps,
                sBias,
                mBias,
                mIdx,
                mProb,
                mCnt,
                mRank,
                sList,
                sQ,
                tCtAcc_fake,
                tmem,
                acc_consumer,
                epi_bar,
                list_full_bar,
                list_empty_bar,
            )


class CuteDslSm100Nvfp4GainReencode:
    """Finalize device gain from router peak and conditionally re-encode aq/scales when boost > 1."""

    def __init__(self, warps_per_cta: int = 8, dim: int = D_DIM):
        if dim not in (256, 512):
            raise ValueError(
                f"unsupported gain reencode dim={dim}, expected 256 or 512"
            )
        self.warps_per_cta = warps_per_cta
        self.dim = dim
        self.threads = 32 * warps_per_cta

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mAQ: cute.Tensor,
        mAS: cute.Tensor,
        mPeak: cute.Tensor,
        mBound: cute.Tensor,
        mGain: cute.Tensor,
        rows: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(mX, mAQ, mAS, mPeak, mBound, mGain, rows).launch(
            grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mAQ: cute.Tensor,
        mAS: cute.Tensor,
        mPeak: cute.Tensor,
        mBound: cute.Tensor,
        mGain: cute.Tensor,
        rows: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_ctas, _, _ = cute.arch.grid_dim()

        peak_val = _bits_f32(mPeak[0])
        scaled_peak = peak_val * cute.arch.fmax(mBound[0], cutlass.Float32(1.0))
        peak_exp = _f32_bits(scaled_peak) >> 23
        gain_shift = cutlass.select_(
            scaled_peak <= cutlass.Float32(0.25),
            cutlass.min(cutlass.Int32(24), cutlass.Int32(126) - peak_exp),
            cutlass.Int32(0),
        )
        boost = _bits_f32((cutlass.Int32(127) + gain_shift) << 23)
        restore = _bits_f32((cutlass.Int32(127) - gain_shift) << 23)
        if bidx == 0 and tidx == 0:
            mGain[0] = boost
            mGain[1] = restore
        if gain_shift > cutlass.Int32(0):
            warp_idx = tidx >> 5
            lane_idx = tidx & 31
            scale32 = cutlass.Float32(_ACT_SCALE) * boost
            x_base = mX.iterator.toint()
            q_base = mAQ.iterator.toint()
            s_base = mAS.iterator.toint()
            if cutlass.const_expr(self.dim == 256):
                half_w = lane_idx >> 4
                lane16 = lane_idx & 15
                row_step = grid_ctas * (self.warps_per_cta * 2)
                warp_row0 = bidx * (self.warps_per_cta * 2) + warp_idx * 2
                while warp_row0 < rows:
                    row_idx = warp_row0 + half_w
                    sc_u8 = cutlass.Uint32(0)
                    if row_idx < rows:
                        row_x = (
                            x_base
                            + cutlass.Int64(row_idx) * 512
                            + cutlass.Int64(lane16) * 32
                        )
                        u0, u1, u2, u3 = _gmem_to_rmem_v4(row_x)
                        u4, u5, u6, u7 = _gmem_to_rmem_v4(row_x + 16)
                        w0, w1, sc_u8, _ = _quant_bf16x16_to_nvfp4_peak(
                            u0, u1, u2, u3, u4, u5, u6, u7, scale32
                        )
                        _rmem_to_gmem_v2(
                            q_base
                            + cutlass.Int64(row_idx) * 128
                            + cutlass.Int64(lane16) * 8,
                            w0,
                            w1,
                        )
                    w_q = _pack_quad_u8(sc_u8, lane_idx & 3)
                    half_base = half_w << 4
                    s0 = cute.arch.shuffle_sync(w_q, half_base)
                    s1 = cute.arch.shuffle_sync(w_q, half_base | 4)
                    s2 = cute.arch.shuffle_sync(w_q, half_base | 8)
                    s3 = cute.arch.shuffle_sync(w_q, half_base | 12)
                    if lane16 == 0 and row_idx < rows:
                        _rmem_to_gmem_v4(
                            s_base + cutlass.Int64(row_idx) * 16, s0, s1, s2, s3
                        )
                    warp_row0 += row_step
            else:
                row_step = grid_ctas * self.warps_per_cta
                row_idx = bidx * self.warps_per_cta + warp_idx
                while row_idx < rows:
                    row_x = (
                        x_base
                        + cutlass.Int64(row_idx) * 1024
                        + cutlass.Int64(lane_idx) * 32
                    )
                    u0, u1, u2, u3 = _gmem_to_rmem_v4(row_x)
                    u4, u5, u6, u7 = _gmem_to_rmem_v4(row_x + 16)
                    w0, w1, sc_u8, _ = _quant_bf16x16_to_nvfp4_peak(
                        u0, u1, u2, u3, u4, u5, u6, u7, scale32
                    )
                    _rmem_to_gmem_v2(
                        q_base
                        + cutlass.Int64(row_idx) * 256
                        + cutlass.Int64(lane_idx) * 8,
                        w0,
                        w1,
                    )
                    sc_w0 = _pack_quad_u8(sc_u8, lane_idx & 3)
                    sc_w1 = cute.arch.shuffle_sync_bfly(sc_w0, 4)
                    if (lane_idx & 7) == 0:
                        _rmem_to_gmem_v2(
                            s_base
                            + cutlass.Int64(row_idx) * 32
                            + cutlass.Int64(lane_idx),
                            sc_w0,
                            sc_w1,
                        )
                    row_idx += row_step


class CuteDslSm100Nvfp4ChunkPairUnits:
    """Pair adjacent same-expert 128-row blocks across all chunks in one batched launch (<=4096 blocks/chunk)."""

    def __init__(self, pdl: bool = True):
        self.pdl = bool(pdl)

    @cute.jit
    def __call__(
        self,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        chunk_tiles: cutlass.Int32,
        total_tiles: cutlass.Int32,
        num_chunks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mBlkExpert, mNumBlocks, mUnits, mNumUnits, chunk_tiles, total_tiles
        ).launch(
            grid=(num_chunks, 1, 1), block=(1024, 1, 1), stream=stream, use_pdl=self.pdl
        )

    @cute.kernel
    def kernel(
        self,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        chunk_tiles: cutlass.Int32,
        total_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        chunk_idx, _, _ = cute.arch.block_idx()
        warp_idx = tidx >> 5
        lane_idx = tidx & 31
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        smem = utils.SmemAllocator()
        sSum = smem.allocate_tensor(cutlass.Int32, cute.make_layout(32))
        sBnd = smem.allocate_tensor(cutlass.Int32, cute.make_layout(32))

        start = chunk_idx * chunk_tiles
        this_chunk_tiles = cutlass.min(chunk_tiles, total_tiles - start)
        local_blocks = cutlass.max(
            cutlass.Int32(0), cutlass.min(mNumBlocks[0] - start, this_chunk_tiles)
        )
        blk_base = tidx * 4

        exp0 = (
            mBlkExpert[start + blk_base]
            if blk_base < local_blocks
            else cutlass.Int32(-1)
        )
        exp1 = (
            mBlkExpert[start + blk_base + 1]
            if blk_base + 1 < local_blocks
            else cutlass.Int32(-1)
        )
        exp2 = (
            mBlkExpert[start + blk_base + 2]
            if blk_base + 2 < local_blocks
            else cutlass.Int32(-1)
        )
        exp3 = (
            mBlkExpert[start + blk_base + 3]
            if blk_base + 3 < local_blocks
            else cutlass.Int32(-1)
        )
        exp_prev = (
            mBlkExpert[start + blk_base - 1]
            if (blk_base > 0 and blk_base < local_blocks)
            else cutlass.Int32(-2)
        )

        bnd0 = cutlass.select_(
            blk_base < local_blocks and (blk_base == 0 or exp0 != exp_prev),
            blk_base,
            cutlass.Int32(-1),
        )
        bnd1 = cutlass.select_(
            blk_base + 1 < local_blocks and exp1 != exp0, blk_base + 1, bnd0
        )
        bnd2 = cutlass.select_(
            blk_base + 2 < local_blocks and exp2 != exp1, blk_base + 2, bnd1
        )
        bnd3 = cutlass.select_(
            blk_base + 3 < local_blocks and exp3 != exp2, blk_base + 3, bnd2
        )

        warp_bnd = bnd3
        for off in cutlass.range_constexpr(5):
            peer_val = cute.arch.shuffle_sync_up(warp_bnd, 1 << off)
            if lane_idx >= (1 << off):
                warp_bnd = cutlass.max(warp_bnd, peer_val)
        if lane_idx == 31:
            sBnd[warp_idx] = warp_bnd
        cute.arch.sync_threads()

        if warp_idx == 0:
            warp_scan = sBnd[lane_idx]
            for off in cutlass.range_constexpr(5):
                peer_val = cute.arch.shuffle_sync_up(warp_scan, 1 << off)
                if lane_idx >= (1 << off):
                    warp_scan = cutlass.max(warp_scan, peer_val)
            sBnd[lane_idx] = warp_scan
        cute.arch.sync_threads()

        prev_bnd = cute.arch.shuffle_sync_up(warp_bnd, 1)
        carry = cutlass.Int32(0)
        if warp_idx > 0:
            carry = cutlass.max(carry, sBnd[warp_idx - 1])
        if lane_idx > 0:
            carry = cutlass.max(carry, prev_bnd)

        run0 = cutlass.max(carry, bnd0)
        run1 = cutlass.max(run0, bnd1)
        run2 = cutlass.max(run1, bnd2)
        run3 = cutlass.max(run2, bnd3)

        flag0 = cutlass.select_(
            blk_base < local_blocks and ((blk_base - run0) & 1) == 0,
            cutlass.Int32(1),
            cutlass.Int32(0),
        )
        flag1 = cutlass.select_(
            blk_base + 1 < local_blocks and ((blk_base + 1 - run1) & 1) == 0,
            cutlass.Int32(1),
            cutlass.Int32(0),
        )
        flag2 = cutlass.select_(
            blk_base + 2 < local_blocks and ((blk_base + 2 - run2) & 1) == 0,
            cutlass.Int32(1),
            cutlass.Int32(0),
        )
        flag3 = cutlass.select_(
            blk_base + 3 < local_blocks and ((blk_base + 3 - run3) & 1) == 0,
            cutlass.Int32(1),
            cutlass.Int32(0),
        )

        thr_sum = flag0 + flag1 + flag2 + flag3
        prefix = thr_sum
        for off in cutlass.range_constexpr(5):
            peer_val = cute.arch.shuffle_sync_up(prefix, 1 << off)
            if lane_idx >= (1 << off):
                prefix = prefix + peer_val
        if lane_idx == 31:
            sSum[warp_idx] = prefix
        cute.arch.sync_threads()

        if warp_idx == 0:
            warp_scan = sSum[lane_idx]
            for off in cutlass.range_constexpr(5):
                peer_val = cute.arch.shuffle_sync_up(warp_scan, 1 << off)
                if lane_idx >= (1 << off):
                    warp_scan = warp_scan + peer_val
            sSum[lane_idx] = warp_scan
        cute.arch.sync_threads()

        out_base = prefix - thr_sum
        if warp_idx > 0:
            out_base = out_base + sSum[warp_idx - 1]
        units_off = chunk_idx * chunk_tiles
        if flag0 != 0:
            mUnits[units_off + out_base] = blk_base
        if flag1 != 0:
            mUnits[units_off + out_base + flag0] = blk_base + 1
        if flag2 != 0:
            mUnits[units_off + out_base + flag0 + flag1] = blk_base + 2
        if flag3 != 0:
            mUnits[units_off + out_base + flag0 + flag1 + flag2] = blk_base + 3
        if tidx == 1023:
            mNumUnits[chunk_idx] = sSum[31]


class CuteDslSm100Nvfp4MoeFC1:
    """1-CTA/2-CTA tcgen05 NVFP4 FC1 with 2-warp in-kernel A/SFA gather and 3-WG SW32 SwiGLU+quant."""

    def __init__(self, cfg: CuteDslSm100Nvfp4FC1Config):
        self.cfg = cfg

    @cute.jit
    def __call__(
        self,
        mAQ_u8: cute.Tensor,
        mAS_u8: cute.Tensor,
        mSrc: cute.Tensor,
        mB_u8: cute.Tensor,
        mSFB_raw: cute.Tensor,
        mH_u8: cute.Tensor,
        mHS_raw: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        mGain: cute.Tensor,
        start: cutlass.Int32,
        chunk_tiles: cutlass.Int32,
        num_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        cfg = self.cfg
        tiled_mma, tiled_mma_cta1, cluster_layout_vmnk, cluster_layout_sfb_vmnk = (
            cfg.make_tiled_mma()
        )
        (
            a_smem_layout_staged,
            sfa_smem_layout_staged,
            b_smem_layout_staged,
            sfb_smem_layout_staged,
            h_smem_1,
            h_smem_staged,
        ) = cfg.make_smem_layouts(tiled_mma)
        (
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_h,
            tma_tensor_h,
            b_tx_bytes,
        ) = cfg.make_tma_atoms(
            tiled_mma,
            tiled_mma_cta1,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            b_smem_layout_staged,
            sfb_smem_layout_staged,
            h_smem_1,
            mB_u8,
            mSFB_raw,
            mH_u8,
            chunk_tiles,
        )
        self.shared_storage = cfg.make_shared_storage(
            a_smem_layout_staged,
            sfa_smem_layout_staged,
            b_smem_layout_staged,
            sfb_smem_layout_staged,
            h_smem_staged,
        )
        self.kernel(
            tiled_mma,
            tiled_mma_cta1,
            mAQ_u8,
            mAS_u8,
            mSrc,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_h,
            tma_tensor_h,
            mHS_raw,
            mBlkExpert,
            mNumBlocks,
            mUnits,
            mNumUnits,
            mGain,
            start,
            chunk_tiles,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            a_smem_layout_staged,
            sfa_smem_layout_staged,
            b_smem_layout_staged,
            sfb_smem_layout_staged,
            h_smem_staged,
            b_tx_bytes,
        ).launch(
            grid=(cfg.cta_group * num_clusters, 1, 1),
            block=(cfg.threads, 1, 1),
            cluster=(cfg.cta_group, 1, 1),
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=cfg.pdl,
        )

    @cute.jit
    def _run_gather_warps(
        self,
        tidx,
        cta_rank,
        cluster_id,
        num_clusters,
        num_units,
        tail,
        tail_block,
        local_blocks,
        start,
        mAQ_u8,
        mAS_u8,
        mSrc,
        mBlkExpert,
        mUnits,
        sA,
        sSFA,
        a_producer,
        gather_bar,
    ):
        cfg = self.cfg
        cute.arch.setmaxregister_decrease(cfg.prod_regs)
        gather_tid = tidx - cfg.gather_warp0 * 32
        aq_base = mAQ_u8.iterator.toint()
        as_base = mAS_u8.iterator.toint()
        sA_smem = _smem_addr_u32(sA.iterator)
        sSFA_smem = _smem_addr_u32(sSFA.iterator)

        unit_idx = cluster_id
        while unit_idx < num_units:
            unit_id = (
                cutlass.select_(unit_idx >= tail, tail_block, unit_idx)
                if cutlass.const_expr(cfg.tail_split)
                else unit_idx
            )
            if cutlass.const_expr(cfg.cta_group == 2):
                local_b0 = mUnits[unit_id]
                expert_id = mBlkExpert[start + local_b0]
                my_local = local_b0
                if local_b0 + 1 < local_blocks:
                    if mBlkExpert[start + local_b0 + 1] == expert_id:
                        my_local = local_b0 + cta_rank
            else:
                my_local = unit_id
            global_blk = start + my_local

            a_handle = a_producer.acquire_and_advance()
            slot_a = sA_smem + a_handle.index * (2 * cfg.bm * 128)
            slot_sfa = sSFA_smem + a_handle.index * (2 * cfg.bm * 16)

            for row_half in cutlass.range_constexpr(2):
                row_idx = gather_tid + row_half * 64
                src_row = cutlass.max(
                    mSrc[global_blk * 128 + row_idx], cutlass.Int32(0)
                )
                aq_row = aq_base + cutlass.Int64(src_row) * 256
                as_row = as_base + cutlass.Int64(src_row) * 32
                row_sw = row_idx & 7
                sfa_row = (row_idx & 31) * 16 + (row_idx >> 5) * 4
                for k_tile in cutlass.range_constexpr(2):
                    dst_a = slot_a + k_tile * (cfg.bm * 128) + row_idx * 128
                    for chunk_q in cutlass.range_constexpr(8):
                        v0, v1, v2, v3 = _gmem_to_rmem_v4(
                            aq_row + k_tile * 128 + chunk_q * 16
                        )
                        _rmem_to_smem_v4(
                            dst_a + ((chunk_q ^ row_sw) * 16), v0, v1, v2, v3
                        )
                    sc0, sc1, sc2, sc3 = _gmem_to_rmem_v4(as_row + k_tile * 16)
                    dst_sfa = slot_sfa + k_tile * (cfg.bm * 16) + sfa_row
                    _rmem_to_smem_u32(dst_sfa, sc0)
                    _rmem_to_smem_u32(dst_sfa + 512, sc1)
                    _rmem_to_smem_u32(dst_sfa + 1024, sc2)
                    _rmem_to_smem_u32(dst_sfa + 1536, sc3)

            cute.arch.fence_view_async_shared()
            gather_bar.arrive_and_wait()
            if gather_tid == 0:
                a_handle.commit()
            unit_idx += num_clusters
        gather_bar.arrive_and_wait()
        if gather_tid == 0:
            a_producer.tail()

    @cute.jit
    def _run_tma_warp(
        self,
        cta_rank,
        cluster_id,
        num_clusters,
        num_units,
        tail,
        tail_block,
        tail_width,
        tail_n,
        start,
        tiled_mma,
        tiled_mma_cta1,
        cluster_layout_vmnk,
        cluster_layout_sfb_vmnk,
        tma_atom_b,
        mB,
        tma_atom_sfb,
        mSFB,
        sB,
        sSFB,
        mBlkExpert,
        mUnits,
        b_producer,
    ):
        cfg = self.cfg
        cute.arch.setmaxregister_decrease(cfg.prod_regs)
        coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank)
        coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank)
        if cutlass.const_expr(cfg.cta_group == 2):
            sfb_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, coord_sfb_vmnk, mcast_mode=1
            )
        else:
            sfb_mcast_mask = None
        gB = cute.local_tile(
            mB, cute.slice_(cfg.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFB = cute.local_tile(
            mSFB, cute.slice_(cfg.mma_tiler_sfb, (0, None, None)), (None, None, None)
        )
        tCgB = tiled_mma.get_slice(cta_rank).partition_B(gB)
        tCgSFB = tiled_mma_cta1.get_slice(0).partition_B(gSFB)
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb,
            coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        unit_idx = cluster_id
        while unit_idx < num_units:
            unit_id = unit_idx
            width = cutlass.Int32(cfg.n_tiles)
            first_n = cutlass.Int32(0)
            if cutlass.const_expr(cfg.tail_split):
                unit_id = cutlass.select_(unit_idx >= tail, tail_block, unit_idx)
                width = cutlass.select_(unit_idx >= tail, tail_width, width)
                first_n = cutlass.select_(unit_idx >= tail, tail_n, first_n)
            expert_id = mBlkExpert[
                start
                + (
                    mUnits[unit_id]
                    if cutlass.const_expr(cfg.cta_group == 2)
                    else unit_id
                )
            ]
            for n_off in cutlass.range(width, unroll=1):
                n_tile = first_n + n_off
                for k_tile in cutlass.range_constexpr(2):
                    b_handle = b_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, n_tile, k_tile, expert_id)],
                        tBsB[(None, b_handle.index)],
                        tma_bar_ptr=b_handle.barrier,
                    )
                    if cutlass.const_expr(cfg.cta_group == 2):
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB[(None, n_tile, k_tile, expert_id)],
                            tBsSFB[(None, b_handle.index)],
                            tma_bar_ptr=b_handle.barrier,
                            mcast_mask=sfb_mcast_mask,
                        )
                    else:
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB[(None, n_tile, k_tile, expert_id)],
                            tBsSFB[(None, b_handle.index)],
                            tma_bar_ptr=b_handle.barrier,
                        )
            unit_idx += num_clusters
        b_producer.tail()

    @cute.jit
    def _run_mma_warp(
        self,
        is_leader,
        cluster_id,
        num_clusters,
        num_units,
        tail,
        tail_width,
        tiled_mma,
        sA,
        sB,
        sSFA,
        sSFB,
        sfa_smem_layout_staged,
        sfb_smem_layout_staged,
        tCtAcc_fake,
        tmem,
        a_consumer,
        b_consumer,
        acc_producer,
    ):
        cfg = self.cfg
        cute.arch.setmaxregister_decrease(cfg.prod_regs)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tmem.wait_for_alloc()
        acc_tmem_ptr = tmem.retrieve_ptr(cfg.acc_dtype)
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            cfg.mma_tiler,
            SF_VEC_SIZE,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA_0 = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + cfg.num_acc_tmem_cols, dtype=cfg.sf_dtype),
            tCtSFA_layout,
        )
        tCtSFA_1 = cute.make_tensor(
            cute.recast_ptr(
                acc_tmem_ptr + cfg.num_acc_tmem_cols + cfg.num_sfa_tmem_cols,
                dtype=cfg.sf_dtype,
            ),
            tCtSFA_layout,
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            cfg.mma_tiler,
            SF_VEC_SIZE,
            cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(
                acc_tmem_ptr + cfg.num_acc_tmem_cols + 2 * cfg.num_sfa_tmem_cols,
                dtype=cfg.sf_dtype,
            ),
            tCtSFB_layout,
        )

        tiled_s2t_a0, tCsSFA_s2t, tCtSFA_0_s2t = _smem_to_tmem_sf_partition(
            sSFA, tCtSFA_0, cfg.cta_group
        )
        tiled_s2t_a1, _, tCtSFA_1_s2t = _smem_to_tmem_sf_partition(
            sSFA, tCtSFA_1, cfg.cta_group
        )
        tiled_s2t_b, tCsSFB_s2t, tCtSFB_s2t = _smem_to_tmem_sf_partition(
            sSFB, tCtSFB, cfg.cta_group
        )
        num_kphases = cute.size(tCrA, mode=[2])

        if is_leader:
            unit_idx = cluster_id
            while unit_idx < num_units:
                width = (
                    cutlass.select_(
                        unit_idx >= tail, tail_width, cutlass.Int32(cfg.n_tiles)
                    )
                    if cutlass.const_expr(cfg.tail_split)
                    else cutlass.Int32(cfg.n_tiles)
                )
                a_handle = a_consumer.wait_and_advance()
                a_slot_base = a_handle.index * 2
                cute.copy(
                    tiled_s2t_a0,
                    tCsSFA_s2t[(None, None, None, None, a_slot_base)],
                    tCtSFA_0_s2t,
                )
                cute.copy(
                    tiled_s2t_a1,
                    tCsSFA_s2t[(None, None, None, None, a_slot_base + 1)],
                    tCtSFA_1_s2t,
                )

                for _n_off in cutlass.range(width, unroll=1):
                    acc_empty = acc_producer.acquire_and_advance()
                    tCtAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    b_h0 = b_consumer.wait_and_advance()
                    cute.copy(
                        tiled_s2t_b,
                        tCsSFB_s2t[(None, None, None, None, b_h0.index)],
                        tCtSFB_s2t,
                    )
                    for k_phase in cutlass.range_constexpr(num_kphases):
                        tiled_mma.set(
                            tcgen05.Field.SFA, tCtSFA_0[(None, None, k_phase)].iterator
                        )
                        tiled_mma.set(
                            tcgen05.Field.SFB, tCtSFB[(None, None, k_phase)].iterator
                        )
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, k_phase, a_slot_base)],
                            tCrB[(None, None, k_phase, b_h0.index)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    b_h0.release()
                    b_h1 = b_consumer.wait_and_advance()
                    cute.copy(
                        tiled_s2t_b,
                        tCsSFB_s2t[(None, None, None, None, b_h1.index)],
                        tCtSFB_s2t,
                    )
                    for k_phase in cutlass.range_constexpr(num_kphases):
                        tiled_mma.set(
                            tcgen05.Field.SFA, tCtSFA_1[(None, None, k_phase)].iterator
                        )
                        tiled_mma.set(
                            tcgen05.Field.SFB, tCtSFB[(None, None, k_phase)].iterator
                        )
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, k_phase, a_slot_base + 1)],
                            tCrB[(None, None, k_phase, b_h1.index)],
                            tCtAcc,
                        )
                    b_h1.release()
                    acc_empty.commit()
                a_handle.release()
                unit_idx += num_clusters
            acc_producer.tail()

    @cute.jit
    def _apply_swiglu_half(
        self, rGate, rUp, off: cutlass.Constexpr, cap_b, half_alpha_r, up_bias_b
    ):
        return _swiglu_8pairs_packed(
            rGate[off + 0],
            rUp[off + 0],
            rGate[off + 1],
            rUp[off + 1],
            rGate[off + 2],
            rUp[off + 2],
            rGate[off + 3],
            rUp[off + 3],
            rGate[off + 4],
            rUp[off + 4],
            rGate[off + 5],
            rUp[off + 5],
            rGate[off + 6],
            rUp[off + 6],
            rGate[off + 7],
            rUp[off + 7],
            cap_b,
            half_alpha_r,
            up_bias_b,
        )

    @cute.jit
    def _apply_quant_block16(
        self,
        h0,
        h1,
        h2,
        h3,
        pk0,
        h4,
        h5,
        h6,
        h7,
        pk1,
        h_gain_r,
        h_gain_r_div6,
        sf_min_v,
        sf_max_v,
    ):
        peak_val = cute.arch.fmax(pk0, pk1)
        sc_raw = cute.arch.fmin(
            cute.arch.fmax(peak_val * h_gain_r_div6, sf_min_v), sf_max_v
        )
        sc_e4m3 = cutlass.Float8E4M3FN(sc_raw)
        inv_unit = _rcp_approx_ftz(cutlass.Float32(sc_e4m3)) * h_gain_r
        w0 = _quant_pack_e2m1x8_packed(h0, h1, h2, h3, inv_unit)
        w1 = _quant_pack_e2m1x8_packed(h4, h5, h6, h7, inv_unit)
        return w0, w1, sc_e4m3

    @cute.jit
    def _store_fc1_tile(
        self,
        wg_idx,
        epi_buf,
        epi_tid,
        store_flag,
        n_tile,
        my_local,
        tma_atom_h,
        tHsH,
        tHgH,
        sHS_u32,
        hs_base_addr,
    ):
        cfg = self.cfg
        if store_flag:
            tma_buf = wg_idx * cfg.h_epi_stages + epi_buf
            cute.copy(tma_atom_h, tHsH[(None, tma_buf)], tHgH[(None, n_tile, my_local)])
            lane_idx = epi_tid
            sw_col = (lane_idx >> 3) & 3
            hs_tile_addr = (
                hs_base_addr
                + (cutlass.Int64(my_local) * cfg.n_tiles + n_tile) * 512
                + lane_idx * 16
            )
            _rmem_to_gmem_cs_v4(
                hs_tile_addr,
                sHS_u32[(lane_idx, 0 ^ sw_col)],
                sHS_u32[(lane_idx, 1 ^ sw_col)],
                sHS_u32[(lane_idx, 2 ^ sw_col)],
                sHS_u32[(lane_idx, 3 ^ sw_col)],
            )
        cute.arch.cp_async_bulk_commit_group()

    @cute.jit
    def _run_epilogue_warps(
        self,
        warp_idx,
        tidx,
        cta_rank,
        cluster_id,
        num_clusters,
        num_units,
        tail,
        tail_block,
        tail_width,
        tail_n,
        local_blocks,
        start,
        tma_atom_h,
        mH,
        mHS_raw,
        mBlkExpert,
        mUnits,
        mGain,
        sH,
        sHS,
        tCtAcc_fake,
        tmem,
        acc_pipe,
        epi_all_bar,
    ):
        cfg = self.cfg
        cute.arch.setmaxregister_increase(cfg.epi_regs)
        wg_idx = warp_idx >> 2
        epi_tid = tidx & 127
        epi_warp = warp_idx & 3
        wg0_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128)
        wg1_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
        wg2_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)

        gH = cute.local_tile(mH, (cfg.bm, 32), (0, None, None))
        tHsH, tHgH = cpasync.tma_partition(
            tma_atom_h,
            0,
            cute.make_layout(1),
            cute.group_modes(sH, 0, 2),
            cute.group_modes(gH, 0, 2),
        )

        tmem.allocate(cfg.num_tmem_alloc_cols)
        tmem.wait_for_alloc()
        acc_tmem_ptr = tmem.retrieve_ptr(cfg.acc_dtype)
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

        t2r_atom = cfg.make_t2r_copy_atom()
        tAcc_wg = tCtAcc_base[((None, None), 0, 0, wg_idx)]
        tAcc_epi = cute.flat_divide(tAcc_wg, cfg.epi_tile)
        tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0)])
        thr_t2r = tiled_t2r.get_slice(epi_tid)
        tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
        rAcc_shape = thr_t2r.partition_D(cute.make_identity_tensor(cfg.epi_tile)).shape
        rAccA = cute.make_rmem_tensor(rAcc_shape, cutlass.Float32)
        rAccB = cute.make_rmem_tensor(rAcc_shape, cutlass.Float32)

        h_base_smem = (
            _smem_addr_u32(sH.iterator)
            + wg_idx * (cfg.h_epi_stages * cfg.bm * 32)
            + epi_tid * 32
        )
        h_sw0 = ((epi_tid >> 2) & 1) * 16
        h_sw1 = cutlass.Int32(16) - h_sw0
        sHS_wg = sHS[(wg_idx, None)]
        sHS_u32 = cute.make_tensor(
            cute.recast_ptr(sHS_wg.iterator, dtype=cutlass.Uint32),
            cute.make_layout((32, 4), stride=(4, 1)),
        )
        hs_byte_off = (epi_tid & 31) * 16 + (
            ((epi_tid >> 5) ^ ((epi_tid >> 3) & 3)) * 4
        )
        hs_base_addr = mHS_raw.iterator.toint()

        boost = mGain[0]
        restore = mGain[1]
        cap_b = cutlass.Float32(_CAP_ACC) * boost
        up_bias_b = cutlass.Float32(_UP_BIAS) * boost
        half_alpha_r = cutlass.Float32(_HALF_ALPHA_INV32K) * restore
        h_gain_r = cutlass.Float32(0.5 * _HIDDEN_GAIN) * restore
        h_gain_r_div6 = cutlass.Float32(0.5 * _HIDDEN_GAIN_DIV6) * restore
        sf_min_v = cutlass.Float32(0.015625)
        sf_max_v = cutlass.Float32(448.0)

        acc_phase = cutlass.Int32(0)
        tma_slot_iter = cutlass.Int32(0)
        global_tile_base = cutlass.Int32(0)

        unit_idx = cluster_id
        while unit_idx < num_units:
            unit_id = unit_idx
            width = cutlass.Int32(cfg.n_tiles)
            first_n = cutlass.Int32(0)
            if cutlass.const_expr(cfg.tail_split):
                unit_id = cutlass.select_(unit_idx >= tail, tail_block, unit_idx)
                width = cutlass.select_(unit_idx >= tail, tail_width, width)
                first_n = cutlass.select_(unit_idx >= tail, tail_n, first_n)
            if cutlass.const_expr(cfg.cta_group == 2):
                local_b0 = mUnits[unit_id]
                expert_id = mBlkExpert[start + local_b0]
                my_local = local_b0
                store_flag = cta_rank == 0
                if local_b0 + 1 < local_blocks:
                    if mBlkExpert[start + local_b0 + 1] == expert_id:
                        my_local = local_b0 + cta_rank
                        store_flag = True
            else:
                my_local = unit_id
                store_flag = True

            rem3 = global_tile_base % cutlass.Int32(3)
            n_off = wg_idx - rem3
            if n_off < cutlass.Int32(0):
                n_off = n_off + cutlass.Int32(3)
            while n_off < width:
                n_tile = first_n + n_off
                acc_state = pipeline.PipelineState(
                    cfg.num_acc_stage,
                    cutlass.Int32(0),
                    cutlass.Int32(wg_idx),
                    acc_phase,
                )
                acc_pipe.consumer_wait(acc_state)

                epi_buf = tma_slot_iter & 1
                h_dst = h_base_smem + epi_buf * (cfg.bm * 32)
                if epi_warp == 0:
                    cute.arch.cp_async_bulk_wait_group(cfg.h_epi_stages - 1, read=True)
                if wg_idx == 0:
                    wg0_bar.arrive_and_wait()
                elif wg_idx == 1:
                    wg1_bar.arrive_and_wait()
                else:
                    wg2_bar.arrive_and_wait()

                prev_w0 = cutlass.Uint32(0)
                prev_w1 = cutlass.Uint32(0)
                for subtile in cutlass.range_constexpr(4):
                    g_sub = (subtile & 2) * 2 + (subtile & 1)
                    u_sub = g_sub + 2
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, g_sub)], rAccA)
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, u_sub)], rAccB)
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(subtile == 3):
                        with cute.arch.elect_one():
                            acc_pipe.consumer_release(acc_state)
                    h0, h1, h2, h3, pk0 = self._apply_swiglu_half(
                        rAccA, rAccB, 0, cap_b, half_alpha_r, up_bias_b
                    )
                    h4, h5, h6, h7, pk1 = self._apply_swiglu_half(
                        rAccA, rAccB, 8, cap_b, half_alpha_r, up_bias_b
                    )
                    w0, w1, sc_e4m3 = self._apply_quant_block16(
                        h0,
                        h1,
                        h2,
                        h3,
                        pk0,
                        h4,
                        h5,
                        h6,
                        h7,
                        pk1,
                        h_gain_r,
                        h_gain_r_div6,
                        sf_min_v,
                        sf_max_v,
                    )
                    sHS_wg[hs_byte_off + subtile] = sc_e4m3
                    if cutlass.const_expr((subtile & 1) == 0):
                        prev_w0 = w0
                        prev_w1 = w1
                    elif cutlass.const_expr(subtile == 1):
                        _rmem_to_smem_v4(h_dst + h_sw0, prev_w0, prev_w1, w0, w1)
                    else:
                        _rmem_to_smem_v4(h_dst + h_sw1, prev_w0, prev_w1, w0, w1)

                cute.arch.fence_view_async_shared()
                if wg_idx == 0:
                    wg0_bar.arrive_and_wait()
                elif wg_idx == 1:
                    wg1_bar.arrive_and_wait()
                else:
                    wg2_bar.arrive_and_wait()

                if epi_warp == 0:
                    self._store_fc1_tile(
                        wg_idx,
                        epi_buf,
                        epi_tid,
                        store_flag,
                        n_tile,
                        my_local,
                        tma_atom_h,
                        tHsH,
                        tHgH,
                        sHS_u32,
                        hs_base_addr,
                    )

                acc_phase = acc_phase ^ cutlass.Int32(1)
                tma_slot_iter = tma_slot_iter + cutlass.Int32(1)
                n_off = n_off + cutlass.Int32(3)
            global_tile_base = global_tile_base + width
            unit_idx += num_clusters

        if epi_warp == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=False)
        epi_all_bar.arrive_and_wait()
        tmem.relinquish_alloc_permit()
        tmem.free(acc_tmem_ptr)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_cta1: cute.TiledMma,
        mAQ_u8: cute.Tensor,
        mAS_u8: cute.Tensor,
        mSrc: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB: cute.Tensor,
        tma_atom_h: cute.CopyAtom,
        mH: cute.Tensor,
        mHS_raw: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        mGain: cute.Tensor,
        start: cutlass.Int32,
        chunk_tiles: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfb_smem_layout_staged: cute.Layout,
        h_smem_staged: cute.ComposedLayout,
        b_tx_bytes: cutlass.Constexpr,
    ):
        cfg = self.cfg
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_ctas, _, _ = cute.arch.grid_dim()
        cta_rank = (
            cute.arch.block_idx_in_cluster()
            if cutlass.const_expr(cfg.cta_group == 2)
            else cutlass.Int32(0)
        )
        is_leader = (cta_rank == 0) if cutlass.const_expr(cfg.cta_group == 2) else True
        cluster_id = (bidx >> 1) if cutlass.const_expr(cfg.cta_group == 2) else bidx
        num_clusters = (
            (grid_ctas >> 1) if cutlass.const_expr(cfg.cta_group == 2) else grid_ctas
        )

        if warp_idx == cfg.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_h)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tmem_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=32 * 13)
        epi_all_bar = pipeline.NamedBarrier(barrier_id=5, num_threads=32 * 12)
        gather_bar = pipeline.NamedBarrier(
            barrier_id=6, num_threads=32 * cfg.gather_warps
        )
        if cutlass.const_expr(cfg.cta_group == 2):
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=0,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )
        else:
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=0,
            )

        a_producer, a_consumer = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=cfg.a_bufs,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=cfg.cta_group
            ),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=cfg.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=b_tx_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=cfg.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=cfg.cta_group * 4
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        acc_producer = acc_pipe.make_participants()[0]
        pipeline_init_arrive(cluster_shape_mn=cfg.cluster_shape_mn, is_relaxed=True)

        sH = storage.sH.get_tensor(h_smem_staged.outer, swizzle=h_smem_staged.inner)
        sHS = storage.sHS.get_tensor(
            cute.make_layout((cfg.epi_wgs, 512), stride=(512, 1))
        )
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        acc_shape = tiled_mma.partition_shape_C(cfg.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, cfg.num_acc_stage)
        )

        pipeline_init_wait(cluster_shape_mn=cfg.cluster_shape_mn)
        if cutlass.const_expr(cfg.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        local_blocks = cutlass.max(
            cutlass.Int32(0), cutlass.min(mNumBlocks[0] - start, chunk_tiles)
        )
        num_units = (
            mNumUnits[0] if cutlass.const_expr(cfg.cta_group == 2) else local_blocks
        )
        tail = num_units
        tail_block = cutlass.Int32(0)
        tail_width = cutlass.Int32(cfg.n_tiles)
        tail_n = cutlass.Int32(0)
        if cutlass.const_expr(cfg.tail_split):
            rem = num_units % num_clusters
            tail = num_units - rem
            split_shift = cutlass.select_(
                2 * rem <= num_clusters, cutlass.Int32(1), cutlass.Int32(0)
            )
            split_shift = cutlass.select_(
                4 * rem <= num_clusters, cutlass.Int32(2), split_shift
            )
            split_shift = cutlass.select_(
                8 * rem <= num_clusters, cutlass.Int32(3), split_shift
            )
            num_units = tail + (rem << split_shift)
            tail_block = tail + (cluster_id >> split_shift)
            tail_width = cutlass.Int32(cfg.n_tiles) >> split_shift
            tail_n = (cluster_id * tail_width) & (cfg.n_tiles - 1)

        if warp_idx >= cfg.gather_warp0:
            self._run_gather_warps(
                tidx,
                cta_rank,
                cluster_id,
                num_clusters,
                num_units,
                tail,
                tail_block,
                local_blocks,
                start,
                mAQ_u8,
                mAS_u8,
                mSrc,
                mBlkExpert,
                mUnits,
                sA,
                sSFA,
                a_producer,
                gather_bar,
            )
        elif warp_idx == cfg.tma_warp:
            self._run_tma_warp(
                cta_rank,
                cluster_id,
                num_clusters,
                num_units,
                tail,
                tail_block,
                tail_width,
                tail_n,
                start,
                tiled_mma,
                tiled_mma_cta1,
                cluster_layout_vmnk,
                cluster_layout_sfb_vmnk,
                tma_atom_b,
                mB,
                tma_atom_sfb,
                mSFB,
                sB,
                sSFB,
                mBlkExpert,
                mUnits,
                b_producer,
            )
        elif warp_idx == cfg.mma_warp:
            self._run_mma_warp(
                is_leader,
                cluster_id,
                num_clusters,
                num_units,
                tail,
                tail_width,
                tiled_mma,
                sA,
                sB,
                sSFA,
                sSFB,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                tCtAcc_fake,
                tmem,
                a_consumer,
                b_consumer,
                acc_producer,
            )
        elif warp_idx < cfg.mma_warp:
            self._run_epilogue_warps(
                warp_idx,
                tidx,
                cta_rank,
                cluster_id,
                num_clusters,
                num_units,
                tail,
                tail_block,
                tail_width,
                tail_n,
                local_blocks,
                start,
                tma_atom_h,
                mH,
                mHS_raw,
                mBlkExpert,
                mUnits,
                mGain,
                sH,
                sHS,
                tCtAcc_fake,
                tmem,
                acc_pipe,
                epi_all_bar,
            )


class CuteDslSm100Nvfp4MoeFC2:
    """Persistent 1-CTA/2-CTA tcgen05 NVFP4 FC2 with BN=256, overlapping_accum, and SW128 epi_n=64 TMA store."""

    def __init__(self, cfg: CuteDslSm100Nvfp4FC2Config):
        self.cfg = cfg

    @cute.jit
    def __call__(
        self,
        mA_u8: cute.Tensor,
        mSFA_raw: cute.Tensor,
        mB_u8: cute.Tensor,
        mSFB_raw: cute.Tensor,
        mC_2d: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        mGain: cute.Tensor,
        start: cutlass.Int32,
        chunk_tiles: cutlass.Int32,
        num_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        cfg = self.cfg
        tiled_mma, tiled_mma_cta1, cluster_layout_vmnk, cluster_layout_sfb_vmnk = (
            cfg.make_tiled_mma()
        )
        (
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
            c_smem_layout_staged,
        ) = cfg.make_smem_layouts(tiled_mma)
        (
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            num_tma_load_bytes,
        ) = cfg.make_tma_atoms(
            tiled_mma,
            tiled_mma_cta1,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
            c_smem_layout_staged,
            mA_u8,
            mSFA_raw,
            mB_u8,
            mSFB_raw,
            mC_2d,
            chunk_tiles,
        )
        self.shared_storage = cfg.make_shared_storage(
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
            c_smem_layout_staged,
        )
        self.kernel(
            tiled_mma,
            tiled_mma_cta1,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            mBlkExpert,
            mNumBlocks,
            mUnits,
            mNumUnits,
            mGain,
            start,
            chunk_tiles,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
            c_smem_layout_staged,
            num_tma_load_bytes,
        ).launch(
            grid=(cfg.cta_group * num_clusters, 1, 1),
            block=(cfg.threads, 1, 1),
            cluster=(cfg.cta_group, 1, 1),
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=cfg.pdl,
        )

    @cute.jit
    def _run_tma_warp(
        self,
        cta_rank,
        cluster_id,
        num_clusters,
        num_units,
        local_blocks,
        start,
        tiled_mma,
        tiled_mma_cta1,
        cluster_layout_vmnk,
        cluster_layout_sfb_vmnk,
        tma_atom_a,
        mA,
        tma_atom_sfa,
        mSFA,
        tma_atom_b,
        mB,
        tma_atom_sfb,
        mSFB,
        sA,
        sSFA,
        sB,
        sSFB,
        mBlkExpert,
        mUnits,
        ab_producer,
    ):
        cfg = self.cfg
        coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank)
        coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank)
        if cutlass.const_expr(cfg.cta_group == 2):
            sfb_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, coord_sfb_vmnk, mcast_mode=1
            )
        else:
            sfb_mcast_mask = None

        gA = cute.local_tile(
            mA, cute.slice_(cfg.mma_tiler_a_cta1, (None, 0, None)), (None, None, None)
        )
        gSFA = cute.local_tile(
            mSFA, cute.slice_(cfg.mma_tiler_a_cta1, (None, 0, None)), (None, None, None)
        )
        gB = cute.local_tile(
            mB, cute.slice_(cfg.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFB = cute.local_tile(
            mSFB, cute.slice_(cfg.mma_tiler_sfb, (0, None, None)), (None, None, None)
        )

        thr_mma = tiled_mma.get_slice(cta_rank)
        thr_mma_cta1 = tiled_mma_cta1.get_slice(0)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma_cta1.partition_A(gA), 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma_cta1.partition_A(gSFA), 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
        )
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb,
            coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(thr_mma_cta1.partition_B(gSFB), 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        unit_idx = cluster_id
        while unit_idx < num_units:
            if cutlass.const_expr(cfg.cta_group == 2):
                local_b0 = mUnits[unit_idx]
                expert_id = mBlkExpert[start + local_b0]
                my_local = local_b0
                if local_b0 + 1 < local_blocks:
                    if mBlkExpert[start + local_b0 + 1] == expert_id:
                        my_local = local_b0 + cta_rank
            else:
                my_local = unit_idx
                expert_id = mBlkExpert[start + my_local]
            for n_tile in cutlass.range(cfg.n_tiles, unroll=1):
                for k_tile in cutlass.range(cfg.num_k_tiles, unroll=1):
                    ab_handle = ab_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, 0, k_tile, my_local)],
                        tAsA[(None, ab_handle.index)],
                        tma_bar_ptr=ab_handle.barrier,
                    )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA[(None, 0, k_tile, my_local)],
                        tAsSFA[(None, ab_handle.index)],
                        tma_bar_ptr=ab_handle.barrier,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, n_tile, k_tile, expert_id)],
                        tBsB[(None, ab_handle.index)],
                        tma_bar_ptr=ab_handle.barrier,
                    )
                    if cutlass.const_expr(cfg.cta_group == 2):
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB[(None, n_tile, k_tile, expert_id)],
                            tBsSFB[(None, ab_handle.index)],
                            tma_bar_ptr=ab_handle.barrier,
                            mcast_mask=sfb_mcast_mask,
                        )
                    else:
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB[(None, n_tile, k_tile, expert_id)],
                            tBsSFB[(None, ab_handle.index)],
                            tma_bar_ptr=ab_handle.barrier,
                        )
            unit_idx += num_clusters
        ab_producer.tail()

    @cute.jit
    def _run_mma_warp(
        self,
        is_leader,
        cluster_id,
        num_clusters,
        num_units,
        tiled_mma,
        sA,
        sB,
        sSFA,
        sSFB,
        sfa_smem_layout_staged,
        sfb_smem_layout_staged,
        tCtAcc_fake,
        tmem,
        ab_consumer,
        acc_pipe,
    ):
        cfg = self.cfg
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tmem.wait_for_alloc()
        acc_tmem_ptr = tmem.retrieve_ptr(cfg.acc_dtype)
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            cfg.mma_tiler,
            SF_VEC_SIZE,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + cfg.num_acc_tmem_cols, dtype=cfg.sf_dtype),
            tCtSFA_layout,
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            cfg.mma_tiler,
            SF_VEC_SIZE,
            cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(
                acc_tmem_ptr + cfg.num_acc_tmem_cols + cfg.num_sfa_tmem_cols,
                dtype=cfg.sf_dtype,
            ),
            tCtSFB_layout,
        )

        tiled_s2t_a, tCsSFA_s2t, tCtSFA_s2t = _smem_to_tmem_sf_partition(
            sSFA, tCtSFA, cfg.cta_group
        )
        tiled_s2t_b, tCsSFB_s2t, tCtSFB_s2t = _smem_to_tmem_sf_partition(
            sSFB, tCtSFB, cfg.cta_group
        )
        num_kphases = cute.size(tCrA, mode=[2])

        acc_prod_step = cutlass.Int32(0)
        if is_leader:
            unit_idx = cluster_id
            while unit_idx < num_units:
                for _n_tile in cutlass.range(cfg.n_tiles, unroll=1):
                    prod_phase = (acc_prod_step & 1) ^ 1
                    acc_stage_index = acc_prod_step & 1
                    acc_pstate = pipeline.PipelineState(
                        cfg.num_acc_stage, acc_prod_step, cutlass.Int32(0), prod_phase
                    )
                    acc_pipe.producer_acquire(acc_pstate)
                    tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _k_tile in cutlass.range(cfg.num_k_tiles, unroll=1):
                        ab_handle = ab_consumer.wait_and_advance()
                        cute.copy(
                            tiled_s2t_a,
                            tCsSFA_s2t[(None, None, None, None, ab_handle.index)],
                            tCtSFA_s2t,
                        )
                        cute.copy(
                            tiled_s2t_b,
                            tCsSFB_s2t[(None, None, None, None, ab_handle.index)],
                            tCtSFB_s2t,
                        )
                        for k_phase in cutlass.range_constexpr(num_kphases):
                            tiled_mma.set(
                                tcgen05.Field.SFA,
                                tCtSFA[(None, None, k_phase)].iterator,
                            )
                            tiled_mma.set(
                                tcgen05.Field.SFB,
                                tCtSFB[(None, None, k_phase)].iterator,
                            )
                            k_coord = (None, None, k_phase, ab_handle.index)
                            cute.gemm(
                                tiled_mma, tCtAcc, tCrA[k_coord], tCrB[k_coord], tCtAcc
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_handle.release()
                    acc_pipe.producer_commit(acc_pstate)
                    acc_prod_step = acc_prod_step + cutlass.Int32(1)
                unit_idx += num_clusters
            tail_pstate = pipeline.PipelineState(
                cfg.num_acc_stage,
                acc_prod_step,
                cutlass.Int32(0),
                (acc_prod_step & 1) ^ 1,
            )
            acc_pipe.producer_tail(tail_pstate)

    @cute.jit
    def _apply_scale_bf16(self, tTR_rAcc, tRS_rC, scale):
        tTR_rAcc.store(tTR_rAcc.load() * scale)
        tRS_rC.store(tTR_rAcc.load().to(self.cfg.c_dtype))

    @cute.jit
    def _store_fc2_subtile(
        self,
        warp_idx,
        store_flag,
        epi_buf,
        real_subtile,
        n_tile,
        global_blk,
        tiled_r2s,
        tRS_rC,
        tRS_sC,
        tma_atom_c,
        tCsC,
        tCgC,
        epi_bar,
    ):
        cute.copy(tiled_r2s, tRS_rC, tRS_sC[(None, None, None, epi_buf)])
        cute.arch.fence_view_async_shared()
        if warp_idx == 0:
            cute.arch.cp_async_bulk_wait_group(self.cfg.wait_group_n, read=True)
        epi_bar.arrive_and_wait()
        if warp_idx == 0:
            if store_flag:
                cute.copy(
                    tma_atom_c,
                    tCsC[(None, epi_buf)],
                    tCgC[(None, 0, real_subtile, n_tile, global_blk)],
                )
            cute.arch.cp_async_bulk_commit_group()

    @cute.jit
    def _run_epilogue_warps(
        self,
        warp_idx,
        tidx,
        cta_rank,
        cluster_id,
        num_clusters,
        num_units,
        local_blocks,
        start,
        tma_atom_c,
        mC,
        mBlkExpert,
        mUnits,
        mGain,
        sC,
        tCtAcc_fake,
        tmem,
        acc_pipe,
        epi_bar,
    ):
        cfg = self.cfg
        gC = cute.local_tile(mC, (cfg.bm, cfg.bn), (0, None, None))
        gC_epi = cute.flat_divide(gC, cfg.epi_tile)
        tCsC, tCgC = cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            cute.group_modes(sC, 0, 2),
            cute.group_modes(gC_epi, 0, 2),
        )

        tmem.allocate(cfg.num_tmem_alloc_cols)
        tmem.wait_for_alloc()
        acc_tmem_ptr = tmem.retrieve_ptr(cfg.acc_dtype)
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

        t2r_atom = cfg.make_t2r_copy_atom()
        tAcc0 = tCtAcc_base[((None, None), 0, 0, 0)]
        tAcc0_epi = cute.flat_divide(tAcc0, cfg.epi_tile)
        tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc0_epi[(None, None, 0, 0)])
        thr_t2r = tiled_t2r.get_slice(tidx)
        tTR_rAcc = cute.make_rmem_tensor(
            thr_t2r.partition_D(cute.make_identity_tensor(cfg.epi_tile)).shape,
            cfg.acc_dtype,
        )
        r2s_atom = cfg.make_r2s_copy_atom(tiled_t2r)
        tiled_r2s = cute.make_tiled_copy_D(r2s_atom, tiled_t2r)
        thr_r2s = tiled_r2s.get_slice(tidx)
        tRS_sC = thr_r2s.partition_D(sC)
        tRS_rC = cute.make_rmem_tensor(tiled_r2s.retile(tTR_rAcc).shape, cfg.c_dtype)

        scale = mGain[1] * cutlass.Float32(_FC2_SCALE)
        num_subtiles = cfg.num_subtiles
        acc_cons_step = cutlass.Int32(0)
        epi_buf = cutlass.Int32(0)

        unit_idx = cluster_id
        while unit_idx < num_units:
            if cutlass.const_expr(cfg.cta_group == 2):
                local_b0 = mUnits[unit_idx]
                expert_id = mBlkExpert[start + local_b0]
                my_local = local_b0
                store_flag = cta_rank == 0
                if local_b0 + 1 < local_blocks:
                    if mBlkExpert[start + local_b0 + 1] == expert_id:
                        my_local = local_b0 + cta_rank
                        store_flag = True
            else:
                my_local = unit_idx
                store_flag = True
            global_blk = start + my_local
            for n_tile in cutlass.range(cfg.n_tiles, unroll=1):
                acc_stage_index = acc_cons_step & 1
                reverse_subtile = acc_stage_index == 0
                acc_cstate = pipeline.PipelineState(
                    cfg.num_acc_stage, acc_cons_step, cutlass.Int32(0), acc_stage_index
                )
                acc_pipe.consumer_wait(acc_cstate)
                tAcc = tCtAcc_base[((None, None), 0, 0, acc_stage_index)]
                tTR_tAcc = thr_t2r.partition_S(cute.flat_divide(tAcc, cfg.epi_tile))
                for subtile in cutlass.range_constexpr(num_subtiles):
                    real_subtile = cutlass.select_(
                        reverse_subtile,
                        cutlass.Int32(num_subtiles - 1 - subtile),
                        cutlass.Int32(subtile),
                    )
                    cute.copy(
                        tiled_t2r,
                        tTR_tAcc[(None, None, None, 0, real_subtile)],
                        tTR_rAcc,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(subtile == cfg.iter_acc_early_release):
                        with cute.arch.elect_one():
                            acc_pipe.consumer_release(acc_cstate)
                    self._apply_scale_bf16(tTR_rAcc, tRS_rC, scale)
                    self._store_fc2_subtile(
                        warp_idx,
                        store_flag,
                        epi_buf,
                        real_subtile,
                        n_tile,
                        global_blk,
                        tiled_r2s,
                        tRS_rC,
                        tRS_sC,
                        tma_atom_c,
                        tCsC,
                        tCgC,
                        epi_bar,
                    )
                    epi_buf = cutlass.select_(
                        epi_buf == cutlass.Int32(cfg.epi_stages - 1),
                        cutlass.Int32(0),
                        epi_buf + cutlass.Int32(1),
                    )
                acc_cons_step = acc_cons_step + cutlass.Int32(1)
            unit_idx += num_clusters
        if warp_idx == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=False)
        epi_bar.arrive_and_wait()
        tmem.relinquish_alloc_permit()
        tmem.free(acc_tmem_ptr)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_cta1: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        mGain: cute.Tensor,
        start: cutlass.Int32,
        chunk_tiles: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: cute.ComposedLayout,
        num_tma_load_bytes: cutlass.Constexpr,
    ):
        cfg = self.cfg
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_ctas, _, _ = cute.arch.grid_dim()
        cta_rank = (
            cute.arch.block_idx_in_cluster()
            if cutlass.const_expr(cfg.cta_group == 2)
            else cutlass.Int32(0)
        )
        is_leader = (cta_rank == 0) if cutlass.const_expr(cfg.cta_group == 2) else True
        cluster_id = (bidx >> 1) if cutlass.const_expr(cfg.cta_group == 2) else bidx
        num_clusters = (
            (grid_ctas >> 1) if cutlass.const_expr(cfg.cta_group == 2) else grid_ctas
        )

        if warp_idx == cfg.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tmem_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 5)
        epi_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 4)
        if cutlass.const_expr(cfg.cta_group == 2):
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=0,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )
        else:
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=0,
            )

        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=cfg.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=cfg.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=cfg.cta_group * 4
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_init_arrive(cluster_shape_mn=cfg.cluster_shape_mn, is_relaxed=True)

        sC = storage.sC.get_tensor(
            c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner
        )
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        acc_shape = tiled_mma.partition_shape_C(cfg.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        tCtAcc_fake = cute.make_tensor(
            tCtAcc_fake.iterator,
            cute.make_layout(
                tCtAcc_fake.shape,
                stride=(
                    tCtAcc_fake.stride[0],
                    tCtAcc_fake.stride[1],
                    tCtAcc_fake.stride[2],
                    cfg.acc_overlap_stride * tCtAcc_fake.stride[0][1],
                ),
            ),
        )

        pipeline_init_wait(cluster_shape_mn=cfg.cluster_shape_mn)
        if cutlass.const_expr(cfg.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        local_blocks = cutlass.max(
            cutlass.Int32(0), cutlass.min(mNumBlocks[0] - start, chunk_tiles)
        )
        num_units = (
            mNumUnits[0] if cutlass.const_expr(cfg.cta_group == 2) else local_blocks
        )

        if warp_idx == cfg.tma_warp:
            self._run_tma_warp(
                cta_rank,
                cluster_id,
                num_clusters,
                num_units,
                local_blocks,
                start,
                tiled_mma,
                tiled_mma_cta1,
                cluster_layout_vmnk,
                cluster_layout_sfb_vmnk,
                tma_atom_a,
                mA,
                tma_atom_sfa,
                mSFA,
                tma_atom_b,
                mB,
                tma_atom_sfb,
                mSFB,
                sA,
                sSFA,
                sB,
                sSFB,
                mBlkExpert,
                mUnits,
                ab_producer,
            )
        elif warp_idx == cfg.mma_warp:
            self._run_mma_warp(
                is_leader,
                cluster_id,
                num_clusters,
                num_units,
                tiled_mma,
                sA,
                sB,
                sSFA,
                sSFB,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                tCtAcc_fake,
                tmem,
                ab_consumer,
                acc_pipe,
            )
        elif warp_idx < cfg.mma_warp:
            self._run_epilogue_warps(
                warp_idx,
                tidx,
                cta_rank,
                cluster_id,
                num_clusters,
                num_units,
                local_blocks,
                start,
                tma_atom_c,
                mC,
                mBlkExpert,
                mUnits,
                mGain,
                sC,
                tCtAcc_fake,
                tmem,
                acc_pipe,
                epi_bar,
            )


def _fake_2d(dtype, cols):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int(), cols), stride=(cols, 1), assumed_align=16
    )


def _fake_vec(dtype, align: int = 4):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int(),), stride=(1,), assumed_align=align
    )


@functools.cache
def _compiled_route_encode_peak(cfg: CuteDslSm100Nvfp4RouterConfig, dev_idx: int):
    bf16, u8, i32, f32 = cutlass.BFloat16, cutlass.Uint8, cutlass.Int32, cutlass.Float32
    major, minor = _check_sm100(dev_idx)
    return cute.compile(
        CuteDslSm100Nvfp4RouterEncodePeak(cfg),
        _fake_2d(bf16, cfg.dim),
        _fake_2d(bf16, cfg.dim),
        _fake_vec(f32),
        _fake_vec(i32),
        _fake_vec(f32),
        _fake_vec(i32),
        _fake_vec(i32),
        _fake_2d(u8, cfg.dim // 2),
        _fake_2d(u8, cfg.dim // 16),
        _fake_vec(i32),
        i32(1),
        i32(1),
        f32(1.0),
        f32(1e-12),
        i32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )


@functools.cache
def _compiled_gain_reencode(dev_idx: int, dim: int = D_DIM):
    bf16, u8, i32, f32 = cutlass.BFloat16, cutlass.Uint8, cutlass.Int32, cutlass.Float32
    major, minor = _check_sm100(dev_idx)
    return cute.compile(
        CuteDslSm100Nvfp4GainReencode(warps_per_cta=8, dim=dim),
        _fake_2d(bf16, dim),
        _fake_2d(u8, dim // 2),
        _fake_2d(u8, dim // 16),
        _fake_vec(i32),
        _fake_vec(f32),
        _fake_vec(f32),
        i32(1),
        i32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )


@functools.cache
def _compiled_chunk_pair(dev_idx: int):
    i32 = cutlass.Int32
    major, minor = _check_sm100(dev_idx)
    return cute.compile(
        CuteDslSm100Nvfp4ChunkPairUnits(pdl=True),
        _fake_vec(i32),
        _fake_vec(i32),
        _fake_vec(i32),
        _fake_vec(i32),
        i32(4096),
        i32(4096),
        i32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )


@functools.cache
def _compiled_fc1(cfg: CuteDslSm100Nvfp4FC1Config, dev_idx: int):
    u8, f8, i32, f32 = (
        cutlass.Uint8,
        cutlass.Float8E4M3FN,
        cutlass.Int32,
        cutlass.Float32,
    )
    sfb_k_blocks = cfg.k_dim // (SF_VEC_SIZE * 4)
    f_sfb = cute.runtime.make_fake_tensor(
        f8,
        (cute.sym_int(), sfb_k_blocks, 32, 4, 4),
        stride=(sfb_k_blocks * 512, 512, 16, 4, 1),
        assumed_align=16,
    )
    major, minor = _check_sm100(dev_idx)
    return cute.compile(
        CuteDslSm100Nvfp4MoeFC1(cfg),
        _fake_2d(u8, cfg.k_dim // 2),
        _fake_2d(f8, cfg.k_dim // SF_VEC_SIZE),
        _fake_vec(i32),
        _fake_2d(u8, cfg.k_dim // 2),
        f_sfb,
        _fake_2d(u8, cfg.n_dim // 4),
        _fake_2d(f8, cfg.n_dim // (2 * SF_VEC_SIZE)),
        _fake_vec(i32),
        _fake_vec(i32),
        _fake_vec(i32),
        _fake_vec(i32),
        _fake_vec(f32),
        i32(0),
        i32(4096),
        i32(74),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )


@functools.cache
def _compiled_fc2(cfg: CuteDslSm100Nvfp4FC2Config, dev_idx: int):
    u8, f8, bf16, i32, f32 = (
        cutlass.Uint8,
        cutlass.Float8E4M3FN,
        cutlass.BFloat16,
        cutlass.Int32,
        cutlass.Float32,
    )
    sfb_k_blocks = cfg.k_dim // (SF_VEC_SIZE * 4)
    f_sfb = cute.runtime.make_fake_tensor(
        f8,
        (cute.sym_int(), sfb_k_blocks, 32, 4, 4),
        stride=(sfb_k_blocks * 512, 512, 16, 4, 1),
        assumed_align=16,
    )
    major, minor = _check_sm100(dev_idx)
    return cute.compile(
        CuteDslSm100Nvfp4MoeFC2(cfg),
        _fake_2d(u8, cfg.k_dim // 2),
        _fake_2d(f8, cfg.k_dim // SF_VEC_SIZE),
        _fake_2d(u8, cfg.k_dim // 2),
        f_sfb,
        _fake_2d(bf16, cfg.n_dim),
        _fake_vec(i32),
        _fake_vec(i32),
        _fake_vec(i32),
        _fake_vec(i32),
        _fake_vec(f32),
        i32(0),
        i32(4096),
        i32(74),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )


def select_nvfp4_sm100_configs(
    tokens: int,
    heads: int,
    experts: int,
    top_k: int,
    dim: int = D_DIM,
    inter: int = I_DIM,
    *,
    chunk_cap: int = 524288,
    cta_group: Optional[int] = None,
) -> Tuple[
    CuteDslSm100Nvfp4RouterConfig,
    CuteDslSm100Nvfp4FC1Config,
    CuteDslSm100Nvfp4FC2Config,
    int,
]:
    """Select validated SM100 NVFP4 KernelConfigs (1-CTA for small T, 2-CTA for large T) and chunk_cap."""
    if cta_group is None:
        # 2-CTA pairs M-tiles within each (h, e) expert independently; average odd-tile dummy-CTA
        # waste is ~64 / avg_rows_per_expert. Measured B200 crossover (H=2, E=256, K=8) is between
        # avg=256 r/e (1-CTA +9.8%) and avg=790.5 r/e (2-CTA +0.8%), matching avg < 512 r/e.
        cta_group = (
            1
            if (tokens * top_k < experts * 512 or tokens * heads * top_k < 131072)
            else 2
        )
    router_cfg = CuteDslSm100Nvfp4RouterConfig(
        dim=dim,
        experts=experts,
        top_k=top_k,
        normalize=True,
        rank=True,
        use_sbias=(heads <= CuteDslSm100Nvfp4RouterConfig.SBIAS_HEADS),
    )
    n_tiles = (2 * inter) // 128
    fc1_cfg = CuteDslSm100Nvfp4FC1Config(
        k_dim=dim,
        n_dim=2 * inter,
        cta_group=cta_group,
        tail_split=(n_tiles >= 8 and (n_tiles & (n_tiles - 1)) == 0),
    )
    fc2_cfg = CuteDslSm100Nvfp4FC2Config(k_dim=inter, n_dim=dim, cta_group=cta_group)
    return router_cfg, fc1_cfg, fc2_cfg, chunk_cap


def _validate_route_encode_inputs(
    x: torch.Tensor,
    router3: torch.Tensor,
    expert_bias: torch.Tensor,
    fc1_bound: torch.Tensor,
    top_k: int,
    route_scale: float,
    counts: torch.Tensor,
    ranks: torch.Tensor,
    idx: torch.Tensor,
    probs: torch.Tensor,
    norm_eps: float,
) -> Tuple[int, int, int, int, int]:
    """Validate common SM100 route+encode inputs and return (tokens, heads, dim, experts, dev)."""
    if x.ndim != 3 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError(
            f"x must be a 3D bfloat16 CUDA tensor, got shape={tuple(x.shape)} dtype={x.dtype}"
        )
    if not math.isfinite(route_scale) or not (
        math.isfinite(norm_eps) and norm_eps > 0.0
    ):
        raise ValueError(
            f"route_scale ({route_scale}) must be finite and norm_eps ({norm_eps}) must be finite and > 0"
        )
    tokens, heads, dim = x.shape
    target_device = x.device
    if heads <= 0 or dim not in (256, 512):
        raise ValueError(
            f"SM100 NVFP4 kernel requires heads > 0 and D in (256, 512), got heads={heads} D={dim}"
        )
    if (
        router3.ndim != 4
        or router3.shape[0] != 3
        or router3.shape[1] != heads
        or router3.shape[3] != dim
    ):
        raise ValueError(
            f"router3 must have shape (3, {heads}, E, {dim}), got {tuple(router3.shape)}"
        )
    if router3.device != target_device or router3.dtype != torch.bfloat16:
        raise ValueError(
            f"router3 must be bfloat16 on {target_device}, got device={router3.device} dtype={router3.dtype}"
        )
    experts = router3.shape[2]
    if (
        expert_bias.device != target_device
        or expert_bias.dtype != torch.float32
        or expert_bias.numel() != heads * experts
    ):
        raise ValueError(
            f"expert_bias must be float32 on {target_device} with {heads * experts} elements, got {expert_bias.dtype} ({expert_bias.numel()})"
        )
    if (
        fc1_bound.device != target_device
        or fc1_bound.dtype != torch.float32
        or not fc1_bound.is_contiguous()
        or fc1_bound.numel() != 1
    ):
        raise ValueError(
            f"fc1_bound must be a contiguous 1-element float32 tensor on {target_device}, got {fc1_bound.dtype} ({fc1_bound.numel()})"
        )
    rows = tokens * heads
    if (
        counts.device != target_device
        or counts.dtype != torch.int32
        or not counts.is_contiguous()
        or counts.numel() < heads * experts
    ):
        raise ValueError(
            f"counts must be contiguous int32 on {target_device} with >= {heads * experts} elements"
        )
    for name, buf, expected_dtype in (
        ("ranks", ranks, torch.int32),
        ("idx", idx, torch.int32),
        ("probs", probs, torch.float32),
    ):
        if (
            buf.device != target_device
            or buf.dtype != expected_dtype
            or not buf.is_contiguous()
            or buf.numel() < rows * top_k
        ):
            raise ValueError(
                f"{name} must be contiguous {expected_dtype} on {target_device} with >= {rows * top_k} elements"
            )
    dev = (
        target_device.index
        if target_device.index is not None
        else torch.cuda.current_device()
    )
    _check_sm100(dev)
    return tokens, heads, dim, experts, dev


def run_route_encode_nvfp4_sm100(
    x: torch.Tensor,
    router3: torch.Tensor,
    expert_bias: torch.Tensor,
    fc1_bound: torch.Tensor,
    top_k: int,
    route_scale: float,
    counts: torch.Tensor,
    ranks: torch.Tensor,
    idx: torch.Tensor,
    probs: torch.Tensor,
    *,
    norm_eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """3-in-1 SM100 router + NVFP4 input encode + gain (single DRAM pass over x on normal inputs)."""
    tokens, heads, dim, experts, dev = _validate_route_encode_inputs(
        x,
        router3,
        expert_bias,
        fc1_bound,
        top_k,
        route_scale,
        counts,
        ranks,
        idx,
        probs,
        norm_eps,
    )
    router_cfg = CuteDslSm100Nvfp4RouterConfig(
        dim=dim,
        experts=experts,
        top_k=top_k,
        normalize=True,
        rank=True,
        use_sbias=(heads <= CuteDslSm100Nvfp4RouterConfig.SBIAS_HEADS),
    )
    target_device = x.device
    rows = tokens * heads
    aq = torch.empty((rows, dim // 2), dtype=torch.uint8, device=target_device)
    s_u8 = torch.empty((rows, dim // 16), dtype=torch.uint8, device=target_device)
    gain = torch.empty((2,), dtype=torch.float32, device=target_device)
    if tokens == 0:
        gain.fill_(1.0)
        return aq, s_u8.view(torch.float8_e4m3fn), gain

    flat = x.contiguous()
    if flat.data_ptr() % 16:
        flat = flat.clone()
    flat = flat.view(rows, dim)
    router_flat = router3.contiguous()
    if router_flat.data_ptr() % 16:
        router_flat = router_flat.clone()
    peak = torch.empty((1,), dtype=torch.int32, device=target_device)
    _plan_cute._memset0(peak)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    tiles = heads * _ceil_div(tokens, router_cfg.bm)
    _compiled_route_encode_peak(router_cfg, dev)(
        flat,
        router_flat.view(-1, dim),
        expert_bias.contiguous().reshape(-1),
        idx,
        probs,
        counts,
        ranks,
        aq,
        s_u8,
        peak,
        int(tokens),
        int(heads),
        float(route_scale),
        float(norm_eps),
        int(min(sms, tiles)),
    )
    rows_per_cta = 16 if dim == 256 else 8
    grid_re = max(1, min(_ceil_div(rows, rows_per_cta), sms * 8))
    _compiled_gain_reencode(dev, dim)(
        flat, aq, s_u8, peak, fc1_bound.reshape(1), gain, int(rows), int(grid_re)
    )
    return aq, s_u8.view(torch.float8_e4m3fn), gain


def run_experts_nvfp4_sm100(
    aq: torch.Tensor,
    scales: torch.Tensor,
    gain: torch.Tensor,
    src: torch.Tensor,
    blk_expert: torch.Tensor,
    num_blocks: torch.Tensor,
    weights: Tuple[torch.Tensor, ...],
    capacity: int,
    *,
    fc1_cfg: Optional[CuteDslSm100Nvfp4FC1Config] = None,
    fc2_cfg: Optional[CuteDslSm100Nvfp4FC2Config] = None,
    chunk_cap: int = 524288,
) -> torch.Tensor:
    """Chunked SM100 1-CTA/2-CTA NVFP4 expert MLP: [chunk_pair] -> FC1(gather+SwiGLU+quant) -> FC2."""
    fc1_cfg = CuteDslSm100Nvfp4FC1Config() if fc1_cfg is None else fc1_cfg
    fc2_cfg = CuteDslSm100Nvfp4FC2Config() if fc2_cfg is None else fc2_cfg
    bm = fc1_cfg.bm
    if fc2_cfg.bm != bm:
        raise ValueError(f"fc1_cfg.bm ({bm}) must match fc2_cfg.bm ({fc2_cfg.bm})")
    inter = fc2_cfg.k_dim
    if (
        fc1_cfg.k_dim != D_DIM
        or fc2_cfg.n_dim != D_DIM
        or inter < 256
        or inter % 256 != 0
        or fc1_cfg.n_dim != 2 * inter
    ):
        raise ValueError(
            f"fc1_cfg/fc2_cfg shapes ({fc1_cfg.k_dim}, {fc1_cfg.n_dim}) / ({fc2_cfg.k_dim}, {fc2_cfg.n_dim}) "
            f"must match D={D_DIM} and consistent inter % 256 == 0"
        )
    if chunk_cap <= 0 or chunk_cap > 4096 * bm or chunk_cap % bm != 0:
        raise ValueError(
            f"chunk_cap must be in (0, {4096 * bm}] and divisible by {bm}, got {chunk_cap}"
        )
    if (
        not aq.is_cuda
        or aq.ndim != 2
        or aq.shape[1] != D_DIM // 2
        or aq.dtype != torch.uint8
    ):
        raise ValueError(
            f"aq must be CUDA [rows, {D_DIM // 2}] uint8, got {tuple(aq.shape)} {aq.dtype}"
        )
    if not aq.is_contiguous() or aq.data_ptr() % 16 != 0:
        raise ValueError("aq must be contiguous and 16-byte aligned")
    target_device = aq.device
    if capacity < 0 or capacity % bm != 0:
        raise ValueError(
            f"capacity must be non-negative and divisible by {bm}, got {capacity}"
        )
    if len(weights) < 4:
        raise ValueError(f"weights must contain at least 4 tensors, got {len(weights)}")
    if (
        scales.device != target_device
        or scales.shape != (aq.shape[0], D_DIM // SF_VEC_SIZE)
        or scales.dtype != torch.float8_e4m3fn
    ):
        raise ValueError(
            f"scales must be [{aq.shape[0]}, {D_DIM // SF_VEC_SIZE}] float8_e4m3fn on {target_device}, got {tuple(scales.shape)} {scales.dtype}"
        )
    if not scales.is_contiguous() or scales.data_ptr() % 16 != 0:
        raise ValueError("scales must be contiguous and 16-byte aligned")
    if (
        gain.device != target_device
        or gain.dtype != torch.float32
        or not gain.is_contiguous()
        or gain.numel() < 2
    ):
        raise ValueError(
            f"gain must be contiguous float32 on {target_device} with >= 2 elements, got {gain.dtype} ({gain.numel()})"
        )
    for name, buf, min_elems in (
        ("src", src, capacity),
        ("blk_expert", blk_expert, capacity // bm),
        ("num_blocks", num_blocks, 1),
    ):
        if (
            buf.device != target_device
            or buf.dtype != torch.int32
            or not buf.is_contiguous()
            or buf.numel() < min_elems
        ):
            raise ValueError(
                f"{name} must be contiguous int32 on {target_device} with >= {min_elems} elements, got {buf.device} {buf.dtype} ({buf.numel()})"
            )
    w_fc1, w_fc1_scales, w_fc2, w_fc2_scales = weights[:4]
    if (
        w_fc1.device != target_device
        or w_fc1.dtype != torch.uint8
        or not w_fc1.is_contiguous()
        or w_fc1.data_ptr() % 16 != 0
    ):
        raise ValueError(
            f"w_fc1 must be contiguous 16-byte aligned uint8 on {target_device}"
        )
    if (
        w_fc2.device != target_device
        or w_fc2.dtype != torch.uint8
        or not w_fc2.is_contiguous()
        or w_fc2.data_ptr() % 16 != 0
    ):
        raise ValueError(
            f"w_fc2 must be contiguous 16-byte aligned uint8 on {target_device}"
        )
    if (
        w_fc1.ndim != 2
        or w_fc1.shape[1] != D_DIM // 2
        or w_fc1.shape[0] % (2 * inter) != 0
    ):
        raise ValueError(
            f"w_fc1 must be [G*{2 * inter}, {D_DIM // 2}], got {tuple(w_fc1.shape)}"
        )
    if w_fc2.ndim != 2 or w_fc2.shape[1] != inter // 2 or w_fc2.shape[0] % D_DIM != 0:
        raise ValueError(
            f"w_fc2 must be [G*{D_DIM}, {inter // 2}], got {tuple(w_fc2.shape)}"
        )
    groups_fc1 = w_fc1.shape[0] // (2 * inter)
    groups_fc2 = w_fc2.shape[0] // D_DIM
    if groups_fc1 <= 0 or groups_fc1 != groups_fc2:
        raise ValueError(
            f"expert group count mismatch: w_fc1 has {groups_fc1}, w_fc2 has {groups_fc2}"
        )
    expected_sfb1 = (groups_fc1 * (2 * inter // 128), D_DIM // 64, 32, 4, 4)
    if (
        w_fc1_scales.device != target_device
        or w_fc1_scales.dtype != torch.float8_e4m3fn
        or not w_fc1_scales.is_contiguous()
        or w_fc1_scales.data_ptr() % 16 != 0
        or tuple(w_fc1_scales.shape) != expected_sfb1
    ):
        raise ValueError(
            f"w_fc1_scales must be contiguous 16B-aligned {expected_sfb1} float8_e4m3fn on {target_device}, got {tuple(w_fc1_scales.shape)} {w_fc1_scales.dtype}"
        )
    expected_sfb2 = (groups_fc2 * (D_DIM // 128), inter // 64, 32, 4, 4)
    if (
        w_fc2_scales.device != target_device
        or w_fc2_scales.dtype != torch.float8_e4m3fn
        or not w_fc2_scales.is_contiguous()
        or w_fc2_scales.data_ptr() % 16 != 0
        or tuple(w_fc2_scales.shape) != expected_sfb2
    ):
        raise ValueError(
            f"w_fc2_scales must be contiguous 16B-aligned {expected_sfb2} float8_e4m3fn on {target_device}, got {tuple(w_fc2_scales.shape)} {w_fc2_scales.dtype}"
        )
    dev = (
        aq.device.index if aq.device.index is not None else torch.cuda.current_device()
    )
    _check_sm100(dev)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    slots = torch.empty((capacity, D_DIM), dtype=torch.bfloat16, device=aq.device)
    if capacity == 0:
        return slots
    chunk = min(capacity, chunk_cap)
    chunk_tiles = chunk // bm
    total_tiles = capacity // bm
    num_chunks = _ceil_div(total_tiles, chunk_tiles)
    if chunk_tiles > 4096:
        raise ValueError(
            f"chunk pairing supports at most 4096 tiles per chunk, got {chunk_tiles}"
        )
    hidden = aq.new_empty((chunk, inter // 2))
    hidden_scales = scales.new_empty((chunk, inter // SF_VEC_SIZE))

    fn_fc1 = _compiled_fc1(fc1_cfg, dev)
    fn_fc2 = _compiled_fc2(fc2_cfg, dev)
    needs_pair = fc1_cfg.cta_group == 2 or fc2_cfg.cta_group == 2
    if needs_pair:
        units_all = torch.empty(
            (num_chunks, chunk_tiles), dtype=torch.int32, device=aq.device
        )
        num_units_all = torch.empty((num_chunks,), dtype=torch.int32, device=aq.device)
        # Batch-pair all chunks in one parallel launch so FC1(i) -> FC2(i) -> FC1(i+1) keeps a continuous PDL chain.
        _compiled_chunk_pair(dev)(
            blk_expert,
            num_blocks,
            units_all.view(-1),
            num_units_all,
            int(chunk_tiles),
            int(total_tiles),
            int(num_chunks),
        )
    else:
        units_all = None
        num_units_all = None

    for chunk_idx in range(num_chunks):
        start = chunk_idx * chunk_tiles
        tiles = min(chunk_tiles, total_tiles - start)
        fc1_clusters = max(1, min(sms // fc1_cfg.cta_group, tiles))
        fc2_clusters = max(1, min(sms // fc2_cfg.cta_group, tiles))
        units = units_all[chunk_idx] if units_all is not None else num_blocks
        num_units = (
            num_units_all[chunk_idx : chunk_idx + 1]
            if num_units_all is not None
            else num_blocks
        )
        fn_fc1(
            aq,
            scales,
            src,
            w_fc1,
            w_fc1_scales,
            hidden,
            hidden_scales,
            blk_expert,
            num_blocks,
            units,
            num_units,
            gain,
            int(start),
            int(tiles),
            int(fc1_clusters),
        )
        fn_fc2(
            hidden,
            hidden_scales,
            w_fc2,
            w_fc2_scales,
            slots,
            blk_expert,
            num_blocks,
            units,
            num_units,
            gain,
            int(start),
            int(tiles),
            int(fc2_clusters),
        )
    return slots


def run_fused(
    x: torch.Tensor,
    router3: torch.Tensor,
    expert_bias: torch.Tensor,
    expert_weights: Tuple[torch.Tensor, ...],
    *,
    top_k: int,
    route_scale: float,
    norm_eps: float = 1e-12,
    chunk_cap: int = 524288,
    cta_group: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full SM100 NVFP4 MHL-MoE path: unified 2-CTA route+encode -> plan -> unified fused MLP (or 2-GEMM fallback) -> combine."""
    tokens, heads, dim = x.shape
    experts = router3.shape[2]
    n_slots = tokens * heads * top_k
    groups = heads * experts
    if dim == 256:
        if cta_group not in (None, 2):
            raise ValueError(
                f"SM100 NVFP4 fused backend only supports cta_group=2, got {cta_group}"
            )
        if len(expert_weights) < 5 or expert_weights[2].ndim != 2:
            raise ValueError(
                "SM100 NVFP4 fused backend expects 5 packed expert tensors (w1, sf1, w2, sf2, fc1_bound)"
            )
    inter = (
        expert_weights[2].shape[1] * 2
        if len(expert_weights) >= 5 and expert_weights[2].ndim == 2
        else I_DIM
    )
    use_fused = cta_group in (None, 2) and (
        (
            dim == 256
            and inter >= 512
            and inter % 256 == 0
            and experts == 256
            and top_k == 6
        )
        or (
            dim == D_DIM
            and inter >= 512
            and inter % 256 == 0
            and experts == 256
            and top_k == 8
        )
    )
    if use_fused:
        from . import _nvfp4_sm100_fused, _nvfp4_sm100_router2cta

        if _nvfp4_sm100_fused.CuteDslSm100Nvfp4Fused._max_b_ring(dim, inter) < 2:
            use_fused = False
    if not use_fused:
        _, fc1_cfg, fc2_cfg, eff_chunk = select_nvfp4_sm100_configs(
            tokens,
            heads,
            experts,
            top_k,
            dim,
            inter,
            chunk_cap=chunk_cap,
            cta_group=cta_group,
        )

    m_max = _plan_cute.max_sorted_rows(n_slots, groups, BLOCK_M)
    ws = _plan_cute.Workspace(
        n_slots,
        groups,
        BLOCK_M,
        m_max,
        x.device,
        units=use_fused,
        work_cnt=use_fused,
    )
    if use_fused:
        aq, scales, gain = _nvfp4_sm100_router2cta.run_route_encode_2cta_nvfp4_sm100(
            x,
            router3,
            expert_bias,
            expert_weights[-1],
            top_k,
            route_scale,
            ws.counts,
            ws.ranks,
            ws.idx,
            ws.probs,
            norm_eps=norm_eps,
        )
    else:
        aq, scales, gain = run_route_encode_nvfp4_sm100(
            x,
            router3,
            expert_bias,
            expert_weights[-1],
            top_k,
            route_scale,
            ws.counts,
            ws.ranks,
            ws.idx,
            ws.probs,
            norm_eps=norm_eps,
        )
    _plan_cute.plan_into(ws, top_k, heads, experts, BLOCK_M)
    if use_fused:
        max_units = (m_max // BLOCK_M + groups) // 2
        slots = _nvfp4_sm100_fused.run_experts_fused_nvfp4_sm100(
            aq,
            scales,
            gain,
            ws.src,
            ws.blk_e,
            ws.nvb,
            ws.units,
            expert_weights,
            m_max,
            max_units=max_units,
            work_cnt=ws.work_cnt,
        )
    else:
        slots = run_experts_nvfp4_sm100(
            aq,
            scales,
            gain,
            ws.src,
            ws.blk_e,
            ws.nvb,
            expert_weights,
            m_max,
            fc1_cfg=fc1_cfg,
            fc2_cfg=fc2_cfg,
            chunk_cap=eff_chunk,
        )
    out = torch.empty((tokens * heads, dim), dtype=torch.bfloat16, device=x.device)
    _combine_cute.combine(slots, ws.pos, ws.probs.view(-1, top_k), out)
    return out.view(tokens, heads, dim), ws.idx, ws.probs
