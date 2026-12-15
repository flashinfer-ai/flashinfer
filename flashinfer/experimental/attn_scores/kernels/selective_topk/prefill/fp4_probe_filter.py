# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Decoupled Two-Pass SMEM-Compact K2 (MXFP4) — Pass 1: Zero-Atomic SM100 tcgen05 kind::mxf4 Probe Filter.

Supports H=32 MXFP4 with probe widths S in (16, 20, 24), num_neg_dirs in (1, 2), splits in (1, 2, 3),
and TMEM-safe macro tile geometry (num_groups=1, num_umma_stages=2, block_kv=128, staged SFA):
  - S=16: block_q_macro=12 (3x4q), N=192, N_padded=256, acc=384, SFA=2*8=16, SFB=16 -> 416 <= 512 cols, 12 math warps
  - S=20: block_q_macro=12 (3x4q), N=240, N_padded=256, acc=480, SFA=2*8=16, SFB=16 -> 512 <= 512 cols, 12 math warps
  - S=24: block_q_macro=8  (2x4q), N=192, N_padded=256, acc=384, SFA=2*8=16, SFB=16 -> 416 <= 512 cols,  8 math warps

Block scales (4x UE8M0 per token) are baked natively into SM100 tcgen05 kind::mxf4 MMA;
KV scales (`prepared_sfk`) arrive pre-transposed into UTCCP layout from RatchetSetupKernel
(`remove_online_sf_transpose=True`), while `sf_q_probe` ([N_padded, num_macro_blocks] int32)
is transposed in SMEM by the UMMA warp via `utccp_required_smem_warp_transpose` on 2 atoms.
"""

import functools
import math
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float4E2M1FN, Float8E8M0FNU
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import get_max_tmem_alloc_cols
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import BaseDSL, dsl_user_op

from .. import memory as indexer_memory
from .. import tensor_utils as indexer_tensor_utils
from ..packed import add_packed_f32x2 as indexer_add_packed_f32x2
from ..packed import fma_packed_f32x2 as indexer_fma_packed_f32x2
from ..pdl import pdl_prologue
from .fp4_safe_filter import utccp_required_smem_warp_transpose
from .fp8_safe_filter import _within_length
from .native_lowp_math import (
    native_add,
    native_fma,
    native_hi,
    native_lo,
    native_pack,
    native_pack_relu,
)
from .subset_barrier import subset_barrier

_RND_RN = "rn"


@dsl_user_op
def _weighted_hilo(hi, w_hi, lo, w_lo, *, loc=None, ip=None):
    """Compute hi * w_hi + lo * w_lo with exact IEEE RN rounding."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [v.ir_value(loc=loc, ip=ip) for v in (hi, w_hi, lo, w_lo)],
            "{ .reg .f32 p; mul.rn.f32 p, $1, $2; fma.rn.f32 $0, $3, $4, p; }",
            "=f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax_nan(a, b, *, loc=None, ip=None):
    """NaN-propagating FP32 max (max.NaN.f32) so any NaN negative dot forces survival."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
            "max.NaN.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _subview(tensor, offset, count):
    return cute.make_tensor(tensor.iterator + offset, cute.make_layout(count)).load()


def mxfp4_probe_macro_geometry(probe_slots: int):
    """Return SM100 2-CTA/SM TMEM-safe (block_q_macro, num_subgroups, N, N_padded, num_math_warps).

    With num_umma_stages=1, all three widths fit in <=256 TMEM cols/CTA (2 CTAs/SM = 512/512 cols,
    16 math warps/SM, 2 TMA_KV/SM, 2 UMMA/SM — matching Dense fp4_safe_filter SM concurrency!).
    """
    if probe_slots == 16:
        return 8, 2, 128, 128, 8
    if probe_slots == 20:
        return 8, 2, 160, 256, 8
    if probe_slots == 24:
        return 8, 2, 192, 256, 8
    raise ValueError(f"Unsupported MXFP4 probe width {probe_slots}; expected one of (16, 20, 24)")


class FP4ProbeFilterKernel:
    """Pass-1 Zero-Atomic SM100 tcgen05 kind::mxf4 Streaming Probe Filter (H=32, S in {16, 20, 24})."""

    def __init__(
        self,
        probe_slots: int = 20,
        num_neg_dirs: int = 2,
        head_dim: int = 128,
        num_sms: int = 148,
        splits: int = 3,
        use_relu_trick: bool = True,
        remove_online_sf_transpose: bool = True,
        ratchet_max_smem_tiles: int = 1024,
        ratchet_tile_mult: int = 1,
        pdl: bool = True,
        num_heads: int = 32,
    ):
        assert num_heads == 32, f"MXFP4 probe filter requires num_heads=32; got {num_heads}"
        assert probe_slots in (16, 20, 24), f"Unsupported MXFP4 probe width {probe_slots}"
        assert num_neg_dirs in (1, 2), f"num_neg_dirs must be 1 or 2; got {num_neg_dirs}"
        assert head_dim == 128, "MXFP4 probe filter requires head_dim=128"
        assert ratchet_tile_mult in (1, 8), f"ratchet_tile_mult must be 1 or 8; got {ratchet_tile_mult}"
        assert splits in (1, 2, 3), f"splits must be in (1, 2, 3); got {splits}"
        assert ratchet_max_smem_tiles > 0

        self.num_heads = int(num_heads)
        self.probe_slots = int(probe_slots)
        self.num_neg_dirs = int(num_neg_dirs)
        self.head_dim = int(head_dim)
        self.block_kv = 128

        (
            self.block_q_macro,
            self.num_subgroups,
            self.N,
            self.N_padded,
            self.num_math_warps,
        ) = mxfp4_probe_macro_geometry(self.probe_slots)
        self.rows_per_wg = 4
        # S=16 (2x32) and S=24 (3x32, with 384B sW_f16 in SMEM -> ~56<=80 regs, 0 spills!) use wide tcgen05.ld.x32!
        # S=20 (5x16, 32 w_f16 regs -> 0 spills!) uses tcgen05.ld.x16.
        self.epi_sub_cols = 32 if self.probe_slots in (16, 24) else 16

        # 2 CTAs/SM budget: 256 math * 104 + 128 helper * 32 = 30,720 <= 32,768 regs/CTA (61,440 <= 65,536/SM)!
        self.math_registers = 104
        self.store_registers = 32
        self.pos_cache_per_q = 0

        self.num_sms = int(num_sms)
        self.splits = int(splits)
        self.num_surv_banks = 4 * self.splits
        self.use_relu_trick = bool(use_relu_trick)
        self.remove_online_sf_transpose = bool(remove_online_sf_transpose)
        self.pdl = bool(pdl)

        self.ratchet_max_smem_tiles = int(ratchet_max_smem_tiles)
        self.ratchet_tile_mult = int(ratchet_tile_mult)
        self.ratchet_kv_per_tile = 2 * self.ratchet_tile_mult
        self.ratchet_kv_shift = 4 if self.ratchet_tile_mult == 8 else 1
        self.ratchet_kv_mask = self.ratchet_kv_per_tile - 1

        self.w_stage_stride = ((self.N * 4 + 127) // 128 * 128) // 4

        # 2-CTA/SM SMEM + TMEM budget:
        #   4 KV stages (32 KiB) + SF_KV (2 KiB) + 1 Q stage (<=12 KiB) + SF_Q (1 KiB)
        #   + W (1 KiB) + sTiles (<=4 KiB) + sSurvBuf (2 KiB) ~= 56 KiB/CTA (112 KiB for 2 CTAs << 228 KiB)!
        #   TMEM (num_umma_stages=1): acc (<=192) + SFA (8) + SFB (<=16) <= 216 -> 256 cols/CTA (2 CTAs = 512/512)!
        self.num_kv_stages = 4
        self.num_kv_mask = self.num_kv_stages - 1
        self.num_kv_shift = 2
        self.num_knorm_stages = 8
        self.num_knorm_mask = self.num_knorm_stages - 1
        self.num_q_stages = 1
        self.num_umma_stages = 1
        self.num_groups = 1

        self.num_math_threads = self.num_math_warps * 32
        self.threads_per_cta = self.num_math_threads + 128

        self.input_dtype = Float4E2M1FN
        self.acc_dtype = cutlass.Float32
        self.sf_dtype = Float8E8M0FNU
        self.sf_vec_size = 32
        self.umma_inst_k = 64
        self.cta_group = tcgen05.CtaGroup.ONE
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler_mn = (self.block_kv, self.N)

    def _setup_mma(self, a_dtype, b_dtype, a_major, b_major):
        self.a_dtype = a_dtype
        self.b_dtype = b_dtype
        self.a_major = a_major
        self.b_major = b_major
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            a_dtype,
            b_dtype,
            a_major,
            b_major,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])  # 64 for MXF4
        mma_inst_tile_k = self.head_dim // mma_inst_shape_k  # 2
        full_k = mma_inst_shape_k * mma_inst_tile_k  # 128
        self.mma_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], full_k)
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        self.epi_tile = self.cta_tile_shape_mnk[:2]

        # KV & Q_probe SMEM layouts (SWIZZLE_64B for K-major packed FP4)
        self.a_smem_layout_kv = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, a_dtype, self.num_kv_stages
        )
        self.b_smem_layout_qp = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, b_dtype, self.num_q_stages
        )

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        self.num_tmem_alloc_cols = indexer_memory.get_num_tmem_alloc_cols(
            tCtAcc_fake, rounding=False
        )

        sfa_chunk_smem_for_inference = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        sfb_chunk_smem_for_inference = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        _tmem_sfa_rank3 = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfa_chunk_smem_for_inference, (None, None, None, 0)),
        )
        _tmem_sfb_rank3 = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfb_chunk_smem_for_inference, (None, None, None, 0)),
        )
        self.tmem_sfa_layout = cute.append(
            _tmem_sfa_rank3, cute.make_layout(1, stride=0)
        )
        self.tmem_sfb_layout = cute.append(
            _tmem_sfb_rank3, cute.make_layout(1, stride=0)
        )
        _sf_kmode_size = cute.size(_tmem_sfa_rank3, mode=[2])
        _mma_inst_tile_k_for_sf = self.head_dim // self.umma_inst_k  # 2
        assert _sf_kmode_size % _mma_inst_tile_k_for_sf == 0
        self.sf_k_step = _sf_kmode_size // _mma_inst_tile_k_for_sf

        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (
            self.cta_tile_shape_mnk[0] // sf_atom_mn
        ) * mma_inst_tile_k  # 8
        self.num_sfb_tmem_cols = (
            self.N_padded // sf_atom_mn
        ) * mma_inst_tile_k  # 16

        # Double-buffer SFA alongside 2 UMMA stages to eliminate any SFA overwrite hazard!
        # S=16/24 (N=192): 384 + 16 + 16 = 416 <= 512
        # S=20    (N=240): 480 + 16 + 16 = 512 <= 512
        raw_total = (
            self.num_tmem_alloc_cols * self.num_umma_stages
            + self.num_sfa_tmem_cols * self.num_umma_stages
            + self.num_sfb_tmem_cols
        )
        arch = BaseDSL._get_dsl().get_arch_enum()
        self.arch_str = f"sm_{arch.major}{arch.minor}"
        max_tmem_cols = get_max_tmem_alloc_cols(self.arch_str)
        assert raw_total <= 512, (
            f"FP4 Probe TMEM raw={raw_total} exceeds SM100 512-col limit "
            f"(N={self.N}, acc={self.num_tmem_alloc_cols * self.num_umma_stages}, "
            f"sfa={self.num_sfa_tmem_cols * self.num_umma_stages}, sfb={self.num_sfb_tmem_cols})"
        )
        self.num_tmem_alloc_cols_total = max(
            1 << math.ceil(math.log2(raw_total)), 32
        )
        assert self.num_tmem_alloc_cols_total <= max_tmem_cols

        self.sfa_chunk_smem_layout = sfa_chunk_smem_for_inference
        self.sfb_chunk_smem_layout = sfb_chunk_smem_for_inference
        self.copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group),
            self.sf_dtype,
        )
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,              # [N_keys, 64] uint8 (packed E2M1)
        prepared_sfk: cute.Tensor,    # [N_keys] int32 (UTCCP-transposed UE8M0 when remove_online_sf_transpose=True)
        k_norm: cute.Tensor,          # [N_keys] float32 (||C* k||_2)
        q_probe: cute.Tensor,         # [M * S, 64] uint8 (packed E2M1)
        sf_q_probe: cute.Tensor,      # [N_padded, num_macro_blocks] int32, stride=(1, N_padded)
        w_probe: cute.Tensor,         # [M * S] float32
        guard: cute.Tensor,           # [M, 2] float32 (c_guard, eta)
        starts: cute.Tensor,          # [M] int32
        ends: cute.Tensor,            # [M] int32
        thresholds: cute.Tensor,      # [>= M] float32
        wave_tiles: cute.Tensor,      # [1, num_wave_tiles] int32
        surv_ids: cute.Tensor,        # [num_sg, num_surv_banks * bank_cap] int32
        surv_cnt: cute.Tensor,        # [num_sg, 12] int32 (zeroed before launch!)
        d_gate_mode: cute.Tensor,     # [1] int32
        m_val: cutlass.Int32,
        n_val: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kv_fp4 = cute.recast_tensor(kv, self.input_dtype)
        qp_fp4 = cute.recast_tensor(q_probe, self.input_dtype)

        num_kv_blocks = n_val // self.block_kv
        kv_layout = cute.make_layout(
            (self.block_kv, self.head_dim, num_kv_blocks),
            stride=(self.head_dim, 1, self.block_kv * self.head_dim),
        )
        a = cute.make_tensor(kv_fp4.iterator, kv_layout)

        sf_kv_layout = cute.make_layout(
            (self.block_kv, num_kv_blocks),
            stride=(1, self.block_kv),
        )
        sf_kv = cute.make_tensor(prepared_sfk.iterator, sf_kv_layout)

        a_dtype = a.element_type
        b_dtype = qp_fp4.element_type
        a_major = indexer_tensor_utils.LayoutEnum.from_tensor(a).mma_major_mode()
        b_major = indexer_tensor_utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = self._setup_mma(a_dtype, b_dtype, a_major, b_major)

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()

        self.a_tma_smem_layout = sm100_utils.make_smem_layout(
            cute.nvgpu.OperandMajorMode.K,
            (self.block_kv, self.head_dim),
            a_dtype,
            self.num_kv_stages,
        )
        a_smem_per_stage = cute.slice_(self.a_tma_smem_layout, (None, None, 0))
        tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            tma_load_op, a, a_smem_per_stage, (self.block_kv, self.head_dim)
        )

        self.sf_kv_smem_layout_staged = cute.make_layout(
            (self.block_kv, self.num_kv_stages), stride=(1, self.block_kv)
        )
        sf_kv_smem_per_block = cute.make_layout((self.block_kv,))
        tma_atom_sf_kv, tma_tensor_sf_kv = cpasync.make_tiled_tma_atom(
            tma_load_op, sf_kv, sf_kv_smem_per_block, (self.block_kv,)
        )

        # 8-stage TMA ring for k_norm (4 KiB SMEM -> zero global-memory loads in math warps, race-free since 5 < 8!)
        knorm_gmem_layout = cute.make_layout(
            (self.block_kv, num_kv_blocks),
            stride=(1, self.block_kv),
        )
        knorm_2d = cute.make_tensor(k_norm.iterator, knorm_gmem_layout)
        self.knorm_smem_layout_staged = cute.make_layout(
            (self.block_kv, self.num_knorm_stages), stride=(1, self.block_kv)
        )
        knorm_smem_per_block = cute.make_layout((self.block_kv,))
        tma_atom_knorm, tma_tensor_knorm = cpasync.make_tiled_tma_atom(
            tma_load_op, knorm_2d, knorm_smem_per_block, (self.block_kv,)
        )

        b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_qp, (None, None, None, 0))
        tma_atom_qp, tma_tensor_qp = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, qp_fp4, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )

        sf_q_stage_bytes = self.N_padded * 4
        sf_q_stage_stride_int32 = ((sf_q_stage_bytes + 127) // 128 * 128) // 4
        self.sf_q_smem_layout_staged = cute.make_layout(
            (self.N_padded, self.num_q_stages),
            stride=(1, sf_q_stage_stride_int32),
        )
        sf_q_smem_per_stage = cute.select(self.sf_q_smem_layout_staged, mode=[0])
        tma_atom_sf_q, tma_tensor_sf_q = cpasync.make_tiled_tma_atom(
            tma_load_op, sf_q_probe, sf_q_smem_per_stage, (self.N_padded,)
        )

        self.w_smem_layout_qp = cute.make_layout(
            (self.N, self.num_q_stages), stride=(1, self.w_stage_stride)
        )
        w_smem_per_stage = cute.select(self.w_smem_layout_qp, mode=[0])
        tma_atom_wp, tma_tensor_wp = cpasync.make_tiled_tma_atom(
            tma_load_op, w_probe, w_smem_per_stage, self.w_smem_layout_qp.shape[:1]
        )

        half_head_dim = self.head_dim // 2
        self.kv_tx_bytes = (
            self.block_kv * half_head_dim
            + self.block_kv * 4
            + self.block_kv * 4
        )
        self.qw_tx_bytes = (
            cute.size_in_bytes(b_dtype, b_smem_layout)
            + self.N_padded * 4
            + self.N * 4
        )

        num_macro_blocks = (m_val + self.block_q_macro - 1) // self.block_q_macro
        total_tasks = num_macro_blocks * self.splits
        grid = (1, 1, min(total_tasks, self.num_sms * 2))

        entries = wave_tiles.shape[1]
        num_kv_total = entries * self.ratchet_kv_per_tile
        kv_c1 = (entries // self.splits) * self.ratchet_kv_per_tile
        kv_c2 = (
            ((2 * entries) // 3) * self.ratchet_kv_per_tile
            if self.splits == 3
            else num_kv_total
        )

        @cute.struct
        class SharedStorage:
            kv_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            kv_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            q_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_q_stages]
            q_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_q_stages]
            umma_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_umma_stages]
            umma_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_umma_stages]
            sfb_war_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: cutlass.Int32

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_sf_kv,
            tma_tensor_sf_kv,
            tma_atom_knorm,
            tma_tensor_knorm,
            tma_atom_qp,
            tma_tensor_qp,
            tma_atom_sf_q,
            tma_tensor_sf_q,
            tma_atom_wp,
            tma_tensor_wp,
            guard,
            starts,
            ends,
            thresholds,
            wave_tiles,
            surv_ids,
            surv_cnt,
            d_gate_mode,
            m_val,
            total_tasks,
            kv_c1,
            kv_c2,
            num_kv_total,
            n_val,
            self.cluster_layout_vmnk,
            self.a_smem_layout_kv,
            self.a_tma_smem_layout,
            self.b_smem_layout_qp,
            self.w_smem_layout_qp,
            self.sf_kv_smem_layout_staged,
            self.knorm_smem_layout_staged,
            self.sf_q_smem_layout_staged,
            self.tmem_sfa_layout,
            self.tmem_sfb_layout,
            self.sfa_chunk_smem_layout,
            self.sfb_chunk_smem_layout,
            self.copy_atom_s2t,
            self.epi_tile,
            SharedStorage,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_sf_kv: cute.CopyAtom,
        mSF_KV_tma: cute.Tensor,
        tma_atom_knorm: cute.CopyAtom,
        mKNorm_tma: cute.Tensor,
        tma_atom_qp: cute.CopyAtom,
        mB_qp: cute.Tensor,
        tma_atom_sf_q: cute.CopyAtom,
        mSF_Q_tma: cute.Tensor,
        tma_atom_wp: cute.CopyAtom,
        mW_qp: cute.Tensor,
        mGuard: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_cnt: cute.Tensor,
        d_gate_mode: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        total_tasks: cutlass.Int32,
        kv_c1: cutlass.Int32,
        kv_c2: cutlass.Int32,
        num_kv_total: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        a_tma_smem_layout: cute.ComposedLayout,
        b_smem_layout_qp: cute.ComposedLayout,
        w_smem_layout_qp: cute.Layout,
        sf_kv_smem_layout_staged: cute.Layout,
        knorm_smem_layout_staged: cute.Layout,
        sf_q_smem_layout_staged: cute.Layout,
        tmem_sfa_layout: cute.Layout,
        tmem_sfb_layout: cute.Layout,
        sfa_chunk_smem_layout: cute.Layout,
        sfb_chunk_smem_layout: cute.Layout,
        copy_atom_s2t: cute.CopyAtom,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        pdl_prologue(self.pdl)
        if d_gate_mode[0] != 0:
            self._probe_body(
                tiled_mma,
                tma_atom_a,
                mA_mkl,
                tma_atom_sf_kv,
                mSF_KV_tma,
                tma_atom_knorm,
                mKNorm_tma,
                tma_atom_qp,
                mB_qp,
                tma_atom_sf_q,
                mSF_Q_tma,
                tma_atom_wp,
                mW_qp,
                mGuard,
                mStarts,
                mEnds,
                thresholds,
                wave_tiles,
                surv_ids,
                surv_cnt,
                num_q_tokens,
                total_tasks,
                kv_c1,
                kv_c2,
                num_kv_total,
                num_kv_tokens,
                cluster_layout_vmnk,
                a_smem_layout_kv,
                a_tma_smem_layout,
                b_smem_layout_qp,
                w_smem_layout_qp,
                sf_kv_smem_layout_staged,
                knorm_smem_layout_staged,
                sf_q_smem_layout_staged,
                tmem_sfa_layout,
                tmem_sfb_layout,
                sfa_chunk_smem_layout,
                sfb_chunk_smem_layout,
                copy_atom_s2t,
                epi_tile,
                SharedStorage,
            )

    @cute.jit
    def _split_range(self, part, kv_c1, kv_c2, num_kv_total):
        """Return contiguous even (t_lo, t_hi) range for split index `part` in 0..splits-1."""
        t_lo = cutlass.Int32(0)
        t_hi = num_kv_total
        if cutlass.const_expr(self.splits == 2):
            if part == 0:
                t_hi = kv_c1
            else:
                t_lo = kv_c1
        elif cutlass.const_expr(self.splits == 3):
            if part == 0:
                t_hi = kv_c1
            elif part == 1:
                t_lo = kv_c1
                t_hi = kv_c2
            else:
                t_lo = kv_c2
        return t_lo, t_hi

    @cute.jit
    def _issue_mxf4_tile(
        self,
        tiled_mma,
        sSF_KV,
        sfa_chunk_smem_layout,
        copy_atom_s2t,
        tCtSFA_cur,
        tCtSFB,
        acc_cur,
        tCrA_kv,
        tCrB_qp,
        kv_st,
        q_st,
        num_k_blocks: cutlass.Constexpr,
    ):
        """Transpose (if raw) + UTCCP S2T copy KV scales -> SFA + issue 2x kind::mxf4 UMMA."""
        if cutlass.const_expr(not self.remove_online_sf_transpose):
            stage_offset = kv_st * sSF_KV.layout.stride[1]
            utccp_required_smem_warp_transpose(sSF_KV.iterator + stage_offset)
            cute.arch.fence_view_async_shared()

        sSF_KV_ue8m0 = cute.recast_tensor(sSF_KV, Float8E8M0FNU)
        stage_off_kv_ue8m0 = kv_st * sSF_KV_ue8m0.layout.stride[1]
        sSF_KV_chunk = cute.make_tensor(
            sSF_KV_ue8m0.iterator + stage_off_kv_ue8m0,
            sfa_chunk_smem_layout,
        )
        tCsSFA_compact = cute.filter_zeros(sSF_KV_chunk)
        tCtSFA_compact = cute.filter_zeros(tCtSFA_cur)
        tiled_copy_s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_compact)
        thr_copy_s2t_sfa = tiled_copy_s2t_sfa.get_slice(0)
        tCsSFA_s2t_ = thr_copy_s2t_sfa.partition_S(tCsSFA_compact)
        tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t_sfa, tCsSFA_s2t_)
        tCtSFA_s2t = thr_copy_s2t_sfa.partition_D(tCtSFA_compact)
        cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t)

        # Fresh block-local TiledMma avoids mutating an outer SSA descriptor across sibling if/while regions!
        local_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major,
            self.b_major,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_tiler_mn,
        )
        local_mma.set(tcgen05.Field.ACCUMULATE, False)
        for kb in cutlass.range_constexpr(num_k_blocks):
            tCtSFA_k = cute.slice_(tCtSFA_cur, (None, None, kb * self.sf_k_step, None))
            tCtSFB_k = cute.slice_(tCtSFB, (None, None, kb * self.sf_k_step, None))
            local_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
            local_mma.set(tcgen05.Field.SFB, tCtSFB_k.iterator)
            cute.gemm(
                local_mma,
                acc_cur,
                tCrA_kv[None, None, kb, kv_st],
                tCrB_qp[None, None, kb, q_st],
                acc_cur,
            )
            local_mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def _pos_block4_reg(
        self,
        tTR_rAcc,
        frag_off: cutlass.Constexpr,
        w_cache,
        w_off: cutlass.Constexpr,
        p_acc,
        zero4,
    ):
        x4 = _subview(tTR_rAcc, frag_off, 4)
        if cutlass.const_expr(self.use_relu_trick):
            a4 = indexer_add_packed_f32x2(x4, abs(x4), rnd=_RND_RN)
        else:
            a4 = cute.max(x4, zero4, propagate_nan=True)
        w4 = _subview(w_cache, w_off, 4)
        return indexer_fma_packed_f32x2(a4, w4, p_acc, rnd=_RND_RN)

    @cute.jit
    def _pos_block4_f16_reg(
        self,
        tTR_rAcc,
        frag_off: cutlass.Constexpr,
        w_f16,
        wp_off: cutlass.Constexpr,
        p01,
        p23,
    ):
        """FP16x2 HFMA2 4-slot positive reduction (2x SM100 FMA throughput, 0 SMEM weight loads!)."""
        x4 = _subview(tTR_rAcc, frag_off, 4)
        a01 = native_pack_relu(cutlass.Float16, x4[0], x4[1])
        a23 = native_pack_relu(cutlass.Float16, x4[2], x4[3])
        p01 = native_fma(cutlass.Float16, a01, w_f16[wp_off + 0], p01)
        p23 = native_fma(cutlass.Float16, a23, w_f16[wp_off + 1], p23)
        return p01, p23

    @cute.jit
    def _pos_block4_f16_smem(
        self,
        tTR_rAcc,
        frag_off: cutlass.Constexpr,
        sW_f16,
        wp_off,
        p01,
        p23,
    ):
        """FP16x2 HFMA2 4-slot positive reduction reading pre-packed FP16x2 uint32 pairs from 384B SMEM."""
        x4 = _subview(tTR_rAcc, frag_off, 4)
        a01 = native_pack_relu(cutlass.Float16, x4[0], x4[1])
        a23 = native_pack_relu(cutlass.Float16, x4[2], x4[3])
        p01 = native_fma(cutlass.Float16, a01, sW_f16[wp_off + 0], p01)
        p23 = native_fma(cutlass.Float16, a23, sW_f16[wp_off + 1], p23)
        return p01, p23

    @cute.jit
    def _finish_query_ub_f16(
        self,
        p01,
        p23,
        tTR_rAcc,
        neg_frag_off: cutlass.Constexpr,
        sW_1d,
        neg_w_off,
        w_f16_tail_q,
        tau,
        cguard,
        eta,
        ks_q,
        kl_q,
        kv_pos,
        knorm_val,
    ):
        neg4 = _subview(tTR_rAcc, neg_frag_off, 4)
        wn4 = _subview(sW_1d, neg_w_off, 4)
        neg_ded = cutlass.Float32(0.0)
        if cutlass.const_expr(self.num_neg_dirs == 1):
            # Slots (S-4, S-3) are positive (accumulated in FP16x2); slots (S-2, S-1) are exact FP32 neg_0 (hi, lo)
            a_ex = native_pack_relu(cutlass.Float16, neg4[0], neg4[1])
            p01 = native_fma(cutlass.Float16, a_ex, w_f16_tail_q, p01)
            neg0 = _weighted_hilo(neg4[2], wn4[2], neg4[3], wn4[3])
            neg_ded = _fmax_nan(cutlass.Float32(0.0), neg0)
        else:
            # L=2: slots (S-4, S-3) = neg_0 (hi, lo), slots (S-2, S-1) = neg_1 (hi, lo) in exact FP32
            neg0 = _weighted_hilo(neg4[0], wn4[0], neg4[1], wn4[1])
            neg1 = _weighted_hilo(neg4[2], wn4[2], neg4[3], wn4[3])
            neg_ded = _fmax_nan(cutlass.Float32(0.0), _fmax_nan(neg0, neg1))

        # Certified 0.0-ULP FP16->FP32 positive upper bound:
        #   - All positive weights rounded UP (* 1.0005)
        #   - Max FMA depth <= 7 -> (1 + 2^-11)^8 < 1.0040 < 1.007; subnormal bound 22 * 2^-14 < 0.002
        #   - Any FP16 overflow produces +inf (or NaN with 0) -> ~(ub < tau) is True (100% safe survivor!)
        p_sum = native_add(cutlass.Float16, p01, p23)
        pos_sum = (
            native_lo(cutlass.Float16, p_sum) + native_hi(cutlass.Float16, p_sum)
        ) * cutlass.Float32(1.007) + cutlass.Float32(0.002)

        # No external k_scale: UE8M0 block scales are already baked into kind::mxf4 MMA!
        ub = pos_sum - neg_ded + cguard * knorm_val + eta
        # Strict NaN-safe survivor test: NaN or +inf upper bound forces survival!
        keep = (~(ub < tau)) & _within_length(kv_pos, ks_q, kl_q)
        return keep

    @cute.jit
    def _probe_body(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_sf_kv: cute.CopyAtom,
        mSF_KV_tma: cute.Tensor,
        tma_atom_knorm: cute.CopyAtom,
        mKNorm_tma: cute.Tensor,
        tma_atom_qp: cute.CopyAtom,
        mB_qp: cute.Tensor,
        tma_atom_sf_q: cute.CopyAtom,
        mSF_Q_tma: cute.Tensor,
        tma_atom_wp: cute.CopyAtom,
        mW_qp: cute.Tensor,
        mGuard: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_cnt: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        total_tasks: cutlass.Int32,
        kv_c1: cutlass.Int32,
        kv_c2: cutlass.Int32,
        num_kv_total: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        a_tma_smem_layout: cute.ComposedLayout,
        b_smem_layout_qp: cute.ComposedLayout,
        w_smem_layout_qp: cute.Layout,
        sf_kv_smem_layout_staged: cute.Layout,
        knorm_smem_layout_staged: cute.Layout,
        sf_q_smem_layout_staged: cute.Layout,
        tmem_sfa_layout: cute.Layout,
        tmem_sfb_layout: cute.Layout,
        sfa_chunk_smem_layout: cute.Layout,
        sfb_chunk_smem_layout: cute.Layout,
        copy_atom_s2t: cute.CopyAtom,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        smem = indexer_memory.SmemAllocator()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()

        is_math_warp = warp_idx < self.num_math_warps
        is_tma_kv_warp = warp_idx == self.num_math_warps
        is_tma_q_warp = warp_idx == self.num_math_warps + 1
        is_umma_warp = warp_idx == self.num_math_warps + 2

        storage = smem.allocate(SharedStorage)

        sKV = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_kv.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_kv.inner,
        )
        sSF_KV = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=sf_kv_smem_layout_staged,
            byte_alignment=512,
        )
        sKNorm = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=knorm_smem_layout_staged,
            byte_alignment=512,
        )
        sQ_probe = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_qp.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_qp.inner,
        )
        sSF_Q = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=sf_q_smem_layout_staged,
            byte_alignment=512,
        )
        sW_probe = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=w_smem_layout_qp,
            byte_alignment=128,
        )
        sW_probe_1d = cute.make_tensor(
            sW_probe.iterator,
            cute.make_layout((self.w_stage_stride * self.num_q_stages,)),
        )
        sQMeta_f32 = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((self.num_q_stages * self.block_q_macro, 4), stride=(4, 1)),
            byte_alignment=16,
        )
        sQMeta_i32 = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_q_stages * self.block_q_macro, 2), stride=(2, 1)),
            byte_alignment=16,
        )
        sTiles = smem.allocate_tensor(
            element_type=cutlass.Uint16,
            layout=cute.make_layout(self.ratchet_max_smem_tiles),
            byte_alignment=128,
        )
        sSurvBuf = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_math_warps, 64), stride=(64, 1)),
            byte_alignment=128,
        )
        # Compact 384B SMEM cache of pre-packed FP16x2 positive weights for S=24 (saves 44 regs -> 0 spills with x32!)
        sW_f16 = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((self.N // 2,)),
            byte_alignment=128,
        )

        n_wave_entries = wave_tiles.shape[1]
        for _ti in cutlass.range(tidx, n_wave_entries, self.threads_per_cta):
            sTiles[_ti] = cutlass.Uint16(cutlass.Uint32(wave_tiles[0, _ti]))

        if is_tma_kv_warp:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.num_kv_stages):
                    cute.arch.mbarrier_init(storage.kv_full_mbar.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(storage.kv_empty_mbar.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(self.num_q_stages):
                    cute.arch.mbarrier_init(storage.q_full_mbar.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(
                        storage.q_empty_mbar.data_ptr() + i,
                        self.num_math_threads + 1,
                    )
                for i in cutlass.range_constexpr(self.num_umma_stages):
                    cute.arch.mbarrier_init(storage.umma_full_mbar.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(
                        storage.umma_empty_mbar.data_ptr() + i, self.num_math_threads
                    )
                cute.arch.mbarrier_init(storage.sfb_war_mbar.data_ptr(), 1)

        if is_tma_kv_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sf_kv)
            cpasync.prefetch_descriptor(tma_atom_knorm)
        elif is_tma_q_warp:
            cpasync.prefetch_descriptor(tma_atom_qp)
            cpasync.prefetch_descriptor(tma_atom_sf_q)
            cpasync.prefetch_descriptor(tma_atom_wp)

        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=14, number_of_threads=self.threads_per_cta)

        a_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, (0, 0, 0, 0), mcast_mode=2
        )
        b_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, (0, 0, 0, 0), mcast_mode=1
        )
        thr_mma = tiled_mma.get_slice(0)

        gA = cute.local_tile(
            mA_mkl, (self.block_kv, self.head_dim), coord=(None, None, None)
        )
        sKV_tma = cute.make_tensor(
            sKV.iterator, cute.group_modes(a_tma_smem_layout.outer, 0, 2)
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1), sKV_tma, cute.group_modes(gA, 0, 2)
        )

        gSF_KV = cute.local_tile(mSF_KV_tma, (self.block_kv,), coord=(None, None))
        sSF_KV_for_tma = cute.make_tensor(sSF_KV.iterator, sf_kv_smem_layout_staged)
        tSsSF_KV, tSgSF_KV = cpasync.tma_partition(
            tma_atom_sf_kv, 0, cute.make_layout(1), sSF_KV_for_tma, gSF_KV
        )

        gKNorm = cute.local_tile(mKNorm_tma, (self.block_kv,), coord=(None, None))
        sKNorm_for_tma = cute.make_tensor(sKNorm.iterator, knorm_smem_layout_staged)
        tSsKNorm, tSgKNorm = cpasync.tma_partition(
            tma_atom_knorm, 0, cute.make_layout(1), sKNorm_for_tma, gKNorm
        )

        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        gB_qp = cute.local_tile(
            mB_qp, cute.slice_(self.mma_tiler, (0, None, None)), (None, None)
        )
        tCgB_qp = thr_mma.partition_B(gB_qp)
        tBsB_qp, tBgB_qp = cpasync.tma_partition(
            tma_atom_qp,
            0,
            b_cta_layout,
            cute.group_modes(sQ_probe, 0, 3),
            cute.group_modes(tCgB_qp, 0, 3),
        )
        tBgB_qp = tBgB_qp[(None, None, 0)]

        tSF_Q_sSF_Q, tSF_Q_gSF_Q = cpasync.tma_partition(
            tma_atom_sf_q,
            0,
            cute.make_layout((1,)),
            cute.group_modes(sSF_Q, 0, 1),
            cute.group_modes(mSF_Q_tma, 0, 1),
        )

        gW_qp = cute.local_tile(mW_qp, (self.N,), coord=(None,))
        tWsW_qp, tWgW_qp = cpasync.tma_partition(
            tma_atom_wp,
            0,
            cute.make_layout((1,)),
            cute.group_modes(sW_probe, 0, 1),
            cute.group_modes(gW_qp, 0, 1),
        )

        tCrA_kv = tiled_mma.make_fragment_A(sKV)
        tCrB_qp = tiled_mma.make_fragment_B(sQ_probe)

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_shape_staged = cute.append(acc_shape, self.num_umma_stages)
        tCtAcc_fake_staged = tiled_mma.make_fragment_C(acc_shape_staged)

        epi_sub_mn = (epi_tile[0], self.epi_sub_cols)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            indexer_tensor_utils.LayoutEnum.ROW_MAJOR,
            self.acc_dtype,
            self.acc_dtype,
            epi_sub_mn,
            False,
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.num_math_threads + 32
        )
        tmem = indexer_memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=False,
            arch=self.arch_str,
        )

        grid_z = cute.arch.grid_dim()[2]
        start_task = total_tasks - 1 - bidz
        bank_cap = surv_ids.shape[1] // self.num_surv_banks

        if not is_math_warp:
            cute.arch.warpgroup_reg_dealloc(self.store_registers)

        # =====================================================================
        # TMA_KV WARP (8-stage ring for packed FP4 KV + pre-transposed SF_KV)
        # =====================================================================
        if is_tma_kv_warp:
            kv_ring = cutlass.Int32(0)
            task_id = start_task
            while task_id >= 0:
                part = task_id % self.splits
                t_lo, t_hi = self._split_range(part, kv_c1, kv_c2, num_kv_total)
                t = t_lo
                while (
                    (t + self.num_kv_stages <= t_hi)
                    & ((kv_ring & self.num_kv_mask) == 0)
                    & (kv_ring >= self.num_kv_stages)
                ):
                    kv_empty_ph = (
                        (kv_ring - self.num_kv_stages) >> self.num_kv_shift
                    ) & 1
                    kn_base = kv_ring & 4
                    for gj in cutlass.range_constexpr(self.num_kv_stages):
                        cute.arch.mbarrier_wait(
                            storage.kv_empty_mbar.data_ptr() + gj, kv_empty_ph
                        )
                        t_g = t + gj
                        phys_blk = (
                            cutlass.Int32(
                                cutlass.Uint32(sTiles[t_g >> self.ratchet_kv_shift])
                            )
                            * self.ratchet_kv_per_tile
                            + (t_g & self.ratchet_kv_mask)
                        )
                        bar_ptr = storage.kv_full_mbar.data_ptr() + gj
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                bar_ptr, self.kv_tx_bytes
                            )
                        cute.copy(
                            tma_atom_a,
                            tAgA[(None, 0, 0, phys_blk)],
                            tAsA[(None, gj)],
                            tma_bar_ptr=bar_ptr,
                            mcast_mask=a_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_sf_kv,
                            tSgSF_KV[(None, 0, phys_blk)],
                            tSsSF_KV[(None, gj)],
                            tma_bar_ptr=bar_ptr,
                        )
                        cute.copy(
                            tma_atom_knorm,
                            tSgKNorm[(None, 0, phys_blk)],
                            tSsKNorm[(None, kn_base + gj)],
                            tma_bar_ptr=bar_ptr,
                        )
                    kv_ring = kv_ring + self.num_kv_stages
                    t = t + self.num_kv_stages

                while t < t_hi:
                    kv_st = kv_ring & self.num_kv_mask
                    kn_st = kv_ring & self.num_knorm_mask
                    if kv_ring >= self.num_kv_stages:
                        kv_empty_ph = (
                            (kv_ring - self.num_kv_stages) >> self.num_kv_shift
                        ) & 1
                        cute.arch.mbarrier_wait(
                            storage.kv_empty_mbar.data_ptr() + kv_st, kv_empty_ph
                        )
                    phys_blk = (
                        cutlass.Int32(
                            cutlass.Uint32(sTiles[t >> self.ratchet_kv_shift])
                        )
                        * self.ratchet_kv_per_tile
                        + (t & self.ratchet_kv_mask)
                    )
                    bar_ptr = storage.kv_full_mbar.data_ptr() + kv_st
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_ptr, self.kv_tx_bytes
                        )
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, 0, 0, phys_blk)],
                        tAsA[(None, kv_st)],
                        tma_bar_ptr=bar_ptr,
                        mcast_mask=a_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sf_kv,
                        tSgSF_KV[(None, 0, phys_blk)],
                        tSsSF_KV[(None, kv_st)],
                        tma_bar_ptr=bar_ptr,
                    )
                    cute.copy(
                        tma_atom_knorm,
                        tSgKNorm[(None, 0, phys_blk)],
                        tSsKNorm[(None, kn_st)],
                        tma_bar_ptr=bar_ptr,
                    )
                    kv_ring = kv_ring + 1
                    t = t + 1
                task_id = task_id - grid_z

        # =====================================================================
        # TMA_Q WARP (1-stage Q_probe + SF_Q_probe + W_probe + sQMeta for 2 CTAs/SM)
        # =====================================================================
        elif is_tma_q_warp:
            lane_q = cute.arch.lane_idx()
            q_ring = cutlass.Int32(0)
            task_id = start_task
            while task_id >= 0:
                macro_idx = task_id // self.splits
                if q_ring >= 1:
                    q_empty_ph = (q_ring - 1) & 1
                    cute.arch.mbarrier_wait(
                        storage.q_empty_mbar.data_ptr(), q_empty_ph
                    )

                if lane_q < self.block_q_macro:
                    q_abs = macro_idx * self.block_q_macro + lane_q
                    q_row = min(q_abs, num_q_tokens - 1)
                    tau_q = thresholds[q_row]
                    if tau_q != tau_q:
                        tau_q = cutlass.Float32(float("-inf"))
                    ks_q = mStarts[q_row]
                    ke_q = mEnds[q_row]
                    kl_q = max(cutlass.Int32(0), ke_q - ks_q)
                    if q_abs >= num_q_tokens:
                        kl_q = cutlass.Int32(0)
                    sQMeta_f32[lane_q, 0] = tau_q
                    sQMeta_f32[lane_q, 1] = mGuard[q_row, 0]
                    sQMeta_f32[lane_q, 2] = mGuard[q_row, 1]
                    sQMeta_i32[lane_q, 0] = ks_q
                    sQMeta_i32[lane_q, 1] = kl_q
                cute.arch.sync_warp()

                bar_ptr = storage.q_full_mbar.data_ptr()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_ptr, self.qw_tx_bytes
                    )
                cute.copy(
                    tma_atom_qp,
                    tBgB_qp[(None, macro_idx)],
                    tBsB_qp[(None, 0)],
                    tma_bar_ptr=bar_ptr,
                    mcast_mask=b_mcast_mask,
                )
                cute.copy(
                    tma_atom_sf_q,
                    tSF_Q_gSF_Q[(None, macro_idx)],
                    tSF_Q_sSF_Q[(None, 0)],
                    tma_bar_ptr=bar_ptr,
                )
                cute.copy(
                    tma_atom_wp,
                    tWgW_qp[(None, macro_idx)],
                    tWsW_qp[(None, 0)],
                    tma_bar_ptr=bar_ptr,
                )
                q_ring = q_ring + 1
                task_id = task_id - grid_z

        # =====================================================================
        # UMMA WARP (1-stage 256-col TMEM for 2 CTAs/SM -> 2 concurrent UMMAs/SM!)
        # =====================================================================
        elif is_umma_warp:
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 32)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)
            acc_0 = tCtAcc_base[(None, None, None, 0)]

            sf_base_offset = self.num_tmem_alloc_cols
            sfa_tmem_ptr_0 = cute.recast_ptr(
                tmem_ptr + sf_base_offset, dtype=self.sf_dtype
            )
            sfb_tmem_ptr = cute.recast_ptr(
                tmem_ptr + sf_base_offset + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFA_0 = cute.make_tensor(sfa_tmem_ptr_0, tmem_sfa_layout)
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tmem_sfb_layout)

            num_k_blocks = cute.size(tCrA_kv.shape[2])

            kv_ring = cutlass.Int32(0)
            q_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)

            task_id = start_task
            while task_id >= 0:
                part = task_id % self.splits
                q_ph = q_ring & 1
                cute.arch.mbarrier_wait(storage.q_full_mbar.data_ptr(), q_ph)

                for atom_idx in cutlass.range_constexpr(self.N_padded // 128):
                    utccp_required_smem_warp_transpose(sSF_Q.iterator + atom_idx * 128)
                cute.arch.fence_view_async_shared()

                if q_ring > 0:
                    cute.arch.mbarrier_wait(
                        storage.sfb_war_mbar.data_ptr(), (q_ring - 1) & 1
                    )

                sSF_Q_ue8m0 = cute.recast_tensor(sSF_Q, Float8E8M0FNU)
                sSF_Q_chunk = cute.make_tensor(
                    sSF_Q_ue8m0.iterator,
                    sfb_chunk_smem_layout,
                )
                tCsSFB_compact = cute.filter_zeros(sSF_Q_chunk)
                tCtSFB_compact = cute.filter_zeros(tCtSFB)
                tiled_copy_s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_compact)
                thr_copy_s2t_sfb = tiled_copy_s2t_sfb.get_slice(0)
                tCsSFB_s2t_ = thr_copy_s2t_sfb.partition_S(tCsSFB_compact)
                tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(
                    tiled_copy_s2t_sfb, tCsSFB_s2t_
                )
                tCtSFB_s2t = thr_copy_s2t_sfb.partition_D(tCtSFB_compact)
                cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t)
                cute.arch.fence_view_async_tmem_store()

                t_lo, t_hi = self._split_range(part, kv_c1, kv_c2, num_kv_total)
                t = t_lo
                while (
                    (t + self.num_kv_stages <= t_hi)
                    & ((kv_ring & self.num_kv_mask) == 0)
                    & (umma_ring >= 1)
                ):
                    kv_ph = (kv_ring >> self.num_kv_shift) & 1
                    u_base_ph = umma_ring - 1
                    for gj in cutlass.range_constexpr(self.num_kv_stages):
                        cute.arch.mbarrier_wait(
                            storage.kv_full_mbar.data_ptr() + gj, kv_ph
                        )
                        cute.arch.mbarrier_wait(
                            storage.umma_empty_mbar.data_ptr(),
                            (u_base_ph + gj) & 1,
                        )
                        self._issue_mxf4_tile(
                            tiled_mma,
                            sSF_KV,
                            sfa_chunk_smem_layout,
                            copy_atom_s2t,
                            tCtSFA_0,
                            tCtSFB,
                            acc_0,
                            tCrA_kv,
                            tCrB_qp,
                            gj,
                            0,
                            num_k_blocks,
                        )
                        with cute.arch.elect_one():
                            tcgen05.commit(
                                storage.kv_empty_mbar.data_ptr() + gj,
                                None,
                                self.cta_group,
                            )
                            tcgen05.commit(
                                storage.umma_full_mbar.data_ptr(),
                                None,
                                self.cta_group,
                            )
                    kv_ring = kv_ring + self.num_kv_stages
                    umma_ring = umma_ring + self.num_kv_stages
                    t = t + self.num_kv_stages

                while t < t_hi:
                    kv_st = kv_ring & self.num_kv_mask
                    kv_ph = (kv_ring >> self.num_kv_shift) & 1
                    cute.arch.mbarrier_wait(
                        storage.kv_full_mbar.data_ptr() + kv_st, kv_ph
                    )
                    if umma_ring >= 1:
                        cute.arch.mbarrier_wait(
                            storage.umma_empty_mbar.data_ptr(), (umma_ring - 1) & 1
                        )
                    self._issue_mxf4_tile(
                        tiled_mma,
                        sSF_KV,
                        sfa_chunk_smem_layout,
                        copy_atom_s2t,
                        tCtSFA_0,
                        tCtSFB,
                        acc_0,
                        tCrA_kv,
                        tCrB_qp,
                        kv_st,
                        0,
                        num_k_blocks,
                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(
                            storage.kv_empty_mbar.data_ptr() + kv_st,
                            None,
                            self.cta_group,
                        )
                        tcgen05.commit(
                            storage.umma_full_mbar.data_ptr(),
                            None,
                            self.cta_group,
                        )
                    kv_ring = kv_ring + 1
                    umma_ring = umma_ring + 1
                    t = t + 1

                with cute.arch.elect_one():
                    tcgen05.commit(
                        storage.q_empty_mbar.data_ptr(), None, self.cta_group
                    )
                    tcgen05.commit(
                        storage.sfb_war_mbar.data_ptr(), None, self.cta_group
                    )
                q_ring = q_ring + 1
                task_id = task_id - grid_z

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 32)

        # =====================================================================
        # MATH WARP-GROUPS (2 CTAs/SM -> 16 math warps/SM, tcgen05.ld.x32!)
        # =====================================================================
        elif is_math_warp:
            cute.arch.warpgroup_reg_alloc(self.math_registers)
            tmem.allocate(self.num_tmem_alloc_cols_total)
            # Release TMEM alloc permit immediately so the 2nd CTA on this SM can allocate the other 256 cols!
            tmem.relinquish_alloc_permit()
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 32)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)

            wg = warp_idx // 4
            local_tidx = tidx % 128
            local_warp = local_tidx // 32
            lane = cute.arch.lane_idx()

            cC = cute.make_identity_tensor(epi_sub_mn)
            tAcc_0 = tCtAcc_base[(None, None, None, 0)][((None, None), 0, 0)]
            tAcc_0_epi = cute.flat_divide(tAcc_0, epi_sub_mn)
            tiled_copy_ref = tcgen05.make_tmem_copy(
                copy_atom_t2r, tAcc_0_epi[(None, None, 0, 0)]
            )
            thr_copy_ref = tiled_copy_ref.get_slice(local_tidx)
            tTR_cC = thr_copy_ref.partition_D(cC)
            m_coord = tTR_cC[0][0]
            tTR_rAcc = cute.make_fragment_like(tTR_cC, self.acc_dtype)
            tTR_slot0 = thr_copy_ref.partition_S(tAcc_0_epi)
            pos_pairs_per_q = (self.probe_slots - 4) // 2
            w_f16 = (
                cute.make_rmem_tensor((self.rows_per_wg * pos_pairs_per_q,), cutlass.Uint32)
                if cutlass.const_expr(self.probe_slots <= 20)
                else cute.make_rmem_tensor((1,), cutlass.Uint32)
            )
            w_f16_tail = (
                cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Uint32)
                if cutlass.const_expr(self.probe_slots <= 20)
                else cute.make_rmem_tensor((1,), cutlass.Uint32)
            )
            z_u32 = cutlass.Uint32(0)
            w_up_scale = cutlass.Float32(2.001) if cutlass.const_expr(self.use_relu_trick) else cutlass.Float32(1.0005)

            wg_cols = self.probe_slots * self.rows_per_wg
            wg_pairs = wg_cols // 2
            max_sg_rows = surv_cnt.shape[0]

            q_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)

            task_id = start_task
            while task_id >= 0:
                macro_idx = task_id // self.splits
                part = task_id % self.splits
                q_ph = q_ring & 1
                cute.arch.mbarrier_wait(storage.q_full_mbar.data_ptr(), q_ph)

                sg_id = macro_idx * self.num_subgroups + wg
                w_base_wg = wg * wg_cols
                wp_base_wg = wg * wg_pairs
                qm_base = wg * self.rows_per_wg

                # Pack positive weights once per Q-block into FP16x2 uint32 (regs for S<=20; 384B sW_f16 SMEM for S=24 -> 0 spills!)
                if cutlass.const_expr(self.probe_slots <= 20):
                    for q_off in cutlass.range_constexpr(self.rows_per_wg):
                        wq_base = w_base_wg + q_off * self.probe_slots
                        for pp in cutlass.range_constexpr(pos_pairs_per_q):
                            w_f16[q_off * pos_pairs_per_q + pp] = native_pack(
                                cutlass.Float16,
                                sW_probe_1d[wq_base + pp * 2 + 0] * w_up_scale,
                                sW_probe_1d[wq_base + pp * 2 + 1] * w_up_scale,
                            )
                        if cutlass.const_expr(self.num_neg_dirs == 1):
                            w_f16_tail[q_off] = native_pack(
                                cutlass.Float16,
                                sW_probe_1d[wq_base + self.probe_slots - 4] * w_up_scale,
                                sW_probe_1d[wq_base + self.probe_slots - 3] * w_up_scale,
                            )
                else:
                    if local_tidx < wg_pairs:
                        sW_f16[wp_base_wg + local_tidx] = native_pack(
                            cutlass.Float16,
                            sW_probe_1d[w_base_wg + local_tidx * 2 + 0] * w_up_scale,
                            sW_probe_1d[w_base_wg + local_tidx * 2 + 1] * w_up_scale,
                        )
                    subset_barrier(barrier_id=2, number_of_threads=self.num_math_threads)

                bank_id = part * 4 + local_warp
                bank_base = bank_id * bank_cap
                buf_head = cutlass.Int32(0)
                buf_tail = cutlass.Int32(0)

                t_lo, t_hi = self._split_range(part, kv_c1, kv_c2, num_kv_total)

                t = t_lo
                while t < t_hi:
                    for step in cutlass.range_constexpr(2):
                        t_cur = t + step
                        u_ph = umma_ring & 1

                        kv_pos = (
                            cutlass.Int32(
                                cutlass.Uint32(sTiles[t_cur >> self.ratchet_kv_shift])
                            )
                            * self.ratchet_kv_per_tile
                            + (t_cur & self.ratchet_kv_mask)
                        ) * 128 + m_coord

                        cute.arch.mbarrier_wait(
                            storage.umma_full_mbar.data_ptr(), u_ph
                        )
                        # Bank-conflict-free SMEM k_norm read from 8-stage TMA ring (depth 5 < 8!)
                        knorm_val = sKNorm[m_coord, umma_ring & self.num_knorm_mask]

                        surv_g = cutlass.Boolean(False)
                        if cutlass.const_expr(self.probe_slots == 16):
                            # S=16: 4*16 = 64 cols = 2 wide tcgen05.ld.x32 loads per WG + FP16x2 HFMA2!
                            for sub in cutlass.range_constexpr(2):
                                cute.copy(
                                    tiled_copy_ref,
                                    tTR_slot0[(None, None, None, 0, wg * 2 + sub)],
                                    tTR_rAcc,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                if cutlass.const_expr(sub == 1):
                                    cute.arch.mbarrier_arrive(
                                        storage.umma_empty_mbar.data_ptr()
                                    )
                                for q_in_sub in cutlass.range_constexpr(2):
                                    q_off = sub * 2 + q_in_sub
                                    f_base = q_in_sub * 16
                                    wp_q = q_off * pos_pairs_per_q
                                    p01, p23 = self._pos_block4_f16_reg(
                                        tTR_rAcc, f_base + 0, w_f16, wp_q + 0, z_u32, z_u32
                                    )
                                    p01, p23 = self._pos_block4_f16_reg(
                                        tTR_rAcc, f_base + 4, w_f16, wp_q + 2, p01, p23
                                    )
                                    p01, p23 = self._pos_block4_f16_reg(
                                        tTR_rAcc, f_base + 8, w_f16, wp_q + 4, p01, p23
                                    )
                                    surv_g = surv_g | self._finish_query_ub_f16(
                                        p01, p23, tTR_rAcc, f_base + 12, sW_probe_1d,
                                        w_base_wg + q_off * 16 + 12, w_f16_tail[q_off],
                                        sQMeta_f32[qm_base + q_off, 0],
                                        sQMeta_f32[qm_base + q_off, 1],
                                        sQMeta_f32[qm_base + q_off, 2],
                                        sQMeta_i32[qm_base + q_off, 0],
                                        sQMeta_i32[qm_base + q_off, 1],
                                        kv_pos, knorm_val,
                                    )
                        elif cutlass.const_expr(self.probe_slots == 20):
                            # S=20: 4*20 = 80 cols = 5 subtiles of 16 cols per WG + FP16x2 HFMA2!
                            p01 = z_u32
                            p23 = z_u32
                            for sub in cutlass.range_constexpr(5):
                                cute.copy(
                                    tiled_copy_ref,
                                    tTR_slot0[(None, None, None, 0, wg * 5 + sub)],
                                    tTR_rAcc,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                if cutlass.const_expr(sub == 4):
                                    cute.arch.mbarrier_arrive(
                                        storage.umma_empty_mbar.data_ptr()
                                    )
                                for off in cutlass.range_constexpr(0, 16, 4):
                                    col_abs = sub * 16 + off
                                    q_off = col_abs // 20
                                    slot = col_abs % 20
                                    if cutlass.const_expr(slot == 0):
                                        p01, p23 = self._pos_block4_f16_reg(
                                            tTR_rAcc, off, w_f16, q_off * pos_pairs_per_q, z_u32, z_u32
                                        )
                                    elif cutlass.const_expr(slot < 16):
                                        p01, p23 = self._pos_block4_f16_reg(
                                            tTR_rAcc, off, w_f16, q_off * pos_pairs_per_q + (slot // 2), p01, p23
                                        )
                                    else:
                                        surv_g = surv_g | self._finish_query_ub_f16(
                                            p01, p23, tTR_rAcc, off, sW_probe_1d,
                                            w_base_wg + q_off * 20 + slot, w_f16_tail[q_off],
                                            sQMeta_f32[qm_base + q_off, 0],
                                            sQMeta_f32[qm_base + q_off, 1],
                                            sQMeta_f32[qm_base + q_off, 2],
                                            sQMeta_i32[qm_base + q_off, 0],
                                            sQMeta_i32[qm_base + q_off, 1],
                                            kv_pos, knorm_val,
                                        )
                        else:
                            # S=24: 4*24 = 96 cols = ONLY 3 wide tcgen05.ld.x32 loads per WG + FP16x2 HFMA2 + 384B sW_f16 (0 spills!)
                            p01 = z_u32
                            p23 = z_u32
                            for sub in cutlass.range_constexpr(3):
                                cute.copy(
                                    tiled_copy_ref,
                                    tTR_slot0[(None, None, None, 0, wg * 3 + sub)],
                                    tTR_rAcc,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                if cutlass.const_expr(sub == 2):
                                    cute.arch.mbarrier_arrive(
                                        storage.umma_empty_mbar.data_ptr()
                                    )
                                for off in cutlass.range_constexpr(0, 32, 4):
                                    col_abs = sub * 32 + off
                                    q_off = col_abs // 24
                                    slot = col_abs % 24
                                    if cutlass.const_expr(slot == 0):
                                        p01, p23 = self._pos_block4_f16_smem(
                                            tTR_rAcc, off, sW_f16, wp_base_wg + q_off * 12, z_u32, z_u32
                                        )
                                    elif cutlass.const_expr(slot < 20):
                                        p01, p23 = self._pos_block4_f16_smem(
                                            tTR_rAcc, off, sW_f16, wp_base_wg + q_off * 12 + (slot // 2), p01, p23
                                        )
                                    else:
                                        surv_g = surv_g | self._finish_query_ub_f16(
                                            p01, p23, tTR_rAcc, off, sW_probe_1d,
                                            w_base_wg + q_off * 24 + slot,
                                            sW_f16[wp_base_wg + q_off * 12 + 10],
                                            sQMeta_f32[qm_base + q_off, 0],
                                            sQMeta_f32[qm_base + q_off, 1],
                                            sQMeta_f32[qm_base + q_off, 2],
                                            sQMeta_i32[qm_base + q_off, 0],
                                            sQMeta_i32[qm_base + q_off, 1],
                                            kv_pos, knorm_val,
                                        )

                        w_mask = cute.arch.vote_ballot_sync(surv_g)
                        if w_mask != 0:
                            w_cnt = cutlass.Int32(cute.arch.popc(w_mask))
                            lane_off = cutlass.Int32(
                                cute.arch.popc(
                                    w_mask & ((cutlass.Uint32(1) << lane) - 1)
                                )
                            )
                            if surv_g:
                                sSurvBuf[warp_idx, (buf_tail + lane_off) & 63] = kv_pos
                            buf_tail = buf_tail + w_cnt
                            if buf_tail - buf_head >= 32:
                                cute.arch.sync_warp()
                                g_slot = buf_head + lane
                                if (sg_id < max_sg_rows) & (g_slot < bank_cap):
                                    surv_ids[sg_id, bank_base + g_slot] = sSurvBuf[
                                        warp_idx, g_slot & 63
                                    ]
                                buf_head = buf_head + 32

                        umma_ring = umma_ring + 1
                    t = t + 2

                # Flush final < 32 staged survivors once per task
                rem = buf_tail - buf_head
                if rem > 0:
                    cute.arch.sync_warp()
                    if lane < rem:
                        g_slot = buf_head + lane
                        if (sg_id < max_sg_rows) & (g_slot < bank_cap):
                            surv_ids[sg_id, bank_base + g_slot] = sSurvBuf[
                                warp_idx, g_slot & 63
                            ]

                if (lane == 0) & (sg_id < max_sg_rows):
                    surv_cnt[sg_id, bank_id] = buf_tail

                cute.arch.mbarrier_arrive(storage.q_empty_mbar.data_ptr())
                q_ring = q_ring + 1
                task_id = task_id - grid_z

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 32)
            tmem.free(tmem_ptr)


@functools.lru_cache(maxsize=64)
def compile_fp4_probe_filter(
    *,
    probe_slots: int,
    max_smem_tiles: int,
    sms: int,
    num_neg_dirs: int = 2,
    splits: int = 3,
    use_relu_trick: bool = True,
    remove_online_sf_transpose: bool = True,
    pdl: bool = True,
    tile_mult: int = 1,
    maxrregcount: int = 0,
    num_heads: int = 32,
):
    """Compile and cache Pass-1 Zero-Atomic MXFP4 Streaming Probe Filter via TVM-FFI."""
    kernel_obj = FP4ProbeFilterKernel(
        probe_slots=probe_slots,
        num_neg_dirs=num_neg_dirs,
        head_dim=128,
        num_sms=sms,
        splits=splits,
        use_relu_trick=use_relu_trick,
        remove_online_sf_transpose=remove_online_sf_transpose,
        ratchet_max_smem_tiles=max_smem_tiles,
        ratchet_tile_mult=tile_mult,
        pdl=pdl,
        num_heads=num_heads,
    )

    kv_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 64), stride_order=(1, 0), assumed_align=16
    )
    sfk_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    knorm_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    qp_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 64), stride_order=(1, 0), assumed_align=16
    )
    sfq_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (kernel_obj.N_padded, cute.sym_int()),
        stride_order=(0, 1),
        assumed_align=16,
    )
    wp_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    guard_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(), 2), stride_order=(1, 0), assumed_align=16
    )
    starts_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    ends_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    thresh_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    tiles_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (1, cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    surv_ids_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    surv_cnt_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), 12), stride_order=(1, 0), assumed_align=16
    )
    gate_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (1,), stride_order=(0,), assumed_align=16
    )

    compile_opts = "--enable-tvm-ffi"
    if maxrregcount > 0:
        compile_opts += f" --ptxas-options=--maxrregcount={maxrregcount}"
    if os.environ.get("FLASHINFER_RATCHET_PTXAS_V", "0") == "1":
        compile_opts += " --ptxas-options=-v"
    return cute.compile(
        kernel_obj,
        kv_t,
        sfk_t,
        knorm_t,
        qp_t,
        sfq_t,
        wp_t,
        guard_t,
        starts_t,
        ends_t,
        thresh_t,
        tiles_t,
        surv_ids_t,
        surv_cnt_t,
        gate_t,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=compile_opts,
    )
