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
"""Decoupled Two-Pass SMEM-Compact K2 (MXFP4) — Pass 2: Dynamic Work-Stealing Compact Gather Filter.

Architecture (Blackwell SM100 tcgen05 kind::mxf4, H=32, block_q=4, N=128, block_kv=128):
  - Geometry: num_groups=1, num_umma_stages=2, 1 math WG (4 warps = 128 math threads) +
    4 specialized warps (warp 4: atomic work-stealing scheduler + TMA_Q/SF_Q/W; warp 5: UMMA +
    online UTCCP SF_KV/SF_Q transpose; warps 6..7: 64-thread coalesced cp.async.cg gather) ->
    256 threads/CTA, ~95 KiB SMEM!
  - TMEM: acc = 2*128 = 256, staged SFA = 2*8 = 16, SFB = 8 -> 280 <= 512 cols (zero SFA overwrite hazard!).
  - CRITICAL: Takes raw UN-transposed `sfk_raw` ([N_keys] int32), NEVER `prepared_sfk`, because
    gathered key IDs are scattered. Gathers 64 bytes/key via 4x 16B `cp.async.cg` directly into
    `sKV`'s exact CuTe SWIZZLE_64B layout (`sm100_utils.make_smem_layout_a` for Float4E2M1FN) and
    128 `int32` raw scales into `sSF_KV[row, kv_st]` in parallel. UMMA runs online
    `utccp_required_smem_warp_transpose` + `fence_view_async_shared` + UTCCP S2T copy -> 2x gemm.
  - Epilogue: bit-identical 4-chain FP32 score reduction (`relu_fast` / `relu_strict`) and
    8-bank (`init_cursor=64`, `strict_gt=True`, `resume_cursor`) candidate publication matching
    Dense MXFP4 `RatchetTopK` (`fp4_safe_filter.py`).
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
from .fp4_safe_filter import publish_bank, utccp_required_smem_warp_transpose
from .subset_barrier import subset_barrier

_RND_RN = "rn"


@dsl_user_op
def _fence_proxy_async_shared(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.shared::cta;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


def _subview(tensor, offset, count):
    return cute.make_tensor(tensor.iterator + offset, cute.make_layout(count)).load()


class FP4CompactGatherMQALogitsKernel:
    """Pass-2 Dynamic-Balanced SM100 tcgen05 kind::mxf4 Compact Gather Exact FP32 Scorer (H=32)."""

    def __init__(
        self,
        num_heads: int = 32,
        head_dim: int = 128,
        num_sms: int = 148,
        num_surv_banks: int = 12,
        use_relu_trick: bool = True,
        weights_prepared: bool = True,
        ratchet_max_smem_tiles: int = 1024,
        ratchet_init_cursor: int = 64,
        ratchet_strict_gt: bool = True,
        ratchet_tile_mult: int = 1,
        ratchet_resume_cursor: bool = False,
        capacity: int = 8200,
        pdl: bool = True,
        num_banks: int = 8,
        output_splits: int = 1,
    ):
        assert num_heads == 32, f"MXFP4 compact gather requires num_heads=32; got {num_heads}"
        assert head_dim == 128, "MXFP4 compact gather requires head_dim=128"
        assert num_surv_banks in (4, 8, 12), f"num_surv_banks must be 4, 8, or 12; got {num_surv_banks}"
        assert ratchet_tile_mult in (1, 8), f"ratchet_tile_mult must be 1 or 8; got {ratchet_tile_mult}"
        assert ratchet_max_smem_tiles > 0
        assert num_banks in (4, 8), f"num_banks must be 4 or 8; got {num_banks}"
        assert output_splits in (1, 2), f"output_splits must be 1 or 2; got {output_splits}"
        assert 4 * output_splits <= num_banks

        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.block_kv = 128
        self.block_q = 4
        self.N = self.block_q * self.num_heads  # 128
        self.N_padded = 128
        self.num_sms = int(num_sms)
        self.num_surv_banks = int(num_surv_banks)
        self.use_relu_trick = bool(use_relu_trick)
        self.weights_prepared = bool(weights_prepared)
        self.pdl = bool(pdl)
        self.capacity = int(capacity)
        self.num_banks = int(num_banks)
        self.output_splits = int(output_splits)

        self.ratchet_max_smem_tiles = int(ratchet_max_smem_tiles)
        self.ratchet_init_cursor = int(ratchet_init_cursor)
        self.ratchet_strict_gt = bool(ratchet_strict_gt)
        self.ratchet_tile_mult = int(ratchet_tile_mult)
        self.ratchet_kv_per_tile = 2 * self.ratchet_tile_mult
        self.ratchet_kv_shift = 4 if self.ratchet_tile_mult == 8 else 1
        self.ratchet_kv_mask = self.ratchet_kv_per_tile - 1
        self.ratchet_resume_cursor = bool(ratchet_resume_cursor)

        # 2-CTA/SM budget: 4 KV stages (32 KiB) + 4 SF_KV (2 KiB) + 2 Q (16 KiB) + 2 SF_Q (1 KiB)
        # + 2 W (1 KiB) + sMeta_id (2 KiB) + sTiles (<= 4 KiB) ~= 60 KiB/CTA (2 CTAs = 120 KiB << 228 KiB)!
        # TMEM (num_umma_stages=1): acc (128) + SFA (8) + SFB (8) = 144 -> 256 cols/CTA (2 CTAs = 512/512)!
        self.num_kv_stages = 4
        self.num_kv_mask = self.num_kv_stages - 1
        self.num_kv_shift = 2
        self.num_q_stages = 2
        self.num_umma_stages = 1
        self.num_groups = 1
        self.num_qb_ring = 4

        self.num_math_warps = 4
        self.num_math_threads = 128
        self.num_gather_threads = 64
        self.threads_per_cta = self.num_math_threads + 128  # 256 threads/CTA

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

        # Exact SM100 SWIZZLE_64B SMEM layouts for packed FP4
        self.a_smem_layout_kv = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, a_dtype, self.num_kv_stages
        )
        self.b_smem_layout_qf = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, b_dtype, self.num_q_stages
        )

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        self.num_tmem_alloc_cols = indexer_memory.get_num_tmem_alloc_cols(
            tCtAcc_fake, rounding=False
        )  # 128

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
        ) * mma_inst_tile_k  # 8

        # Double-buffered Acc (256) + Double-buffered SFA (16) + SFB (8) = 280 <= 512 cols!
        raw_total = (
            self.num_tmem_alloc_cols * self.num_umma_stages
            + self.num_sfa_tmem_cols * self.num_umma_stages
            + self.num_sfb_tmem_cols
        )
        arch = BaseDSL._get_dsl().get_arch_enum()
        self.arch_str = f"sm_{arch.major}{arch.minor}"
        max_tmem_cols = get_max_tmem_alloc_cols(self.arch_str)
        assert raw_total <= 512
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
        sfk_raw: cute.Tensor,         # [N_keys] int32 (RAW UN-transposed UE8M0 scales!)
        q_full: cute.Tensor,          # [M * 32, 64] uint8 (packed E2M1)
        sf_q: cute.Tensor,            # [M * 32] int32 (raw 4x UE8M0 per head)
        w_full: cute.Tensor,          # [M * 32] float32 (pre-halved if use_relu_trick & weights_prepared)
        starts: cute.Tensor,          # [M] int32
        ends: cute.Tensor,            # [M] int32
        thresholds: cute.Tensor,      # [>= M] float32
        counts: cute.Tensor,          # [M] int32
        candidates: cute.Tensor,      # [M, cols_filt] int64
        wave_tiles: cute.Tensor,      # [1, num_wave_tiles] int32
        surv_ids: cute.Tensor,        # [num_q_blocks, num_surv_banks * bank_cap] int32
        surv_bank_cnt: cute.Tensor,   # [num_q_blocks, 12] int32
        d_next_qb: cute.Tensor,       # [1] int32 (zeroed before launch!)
        d_gate_mode: cute.Tensor,     # [1] int32
        num_q_tokens: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kv_fp4 = cute.recast_tensor(kv, self.input_dtype)
        qf_fp4 = cute.recast_tensor(q_full, self.input_dtype)

        a_dtype = kv_fp4.element_type
        b_dtype = qf_fp4.element_type
        a_major = indexer_tensor_utils.LayoutEnum.from_tensor(kv_fp4).mma_major_mode()
        b_major = indexer_tensor_utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = self._setup_mma(a_dtype, b_dtype, a_major, b_major)

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()

        b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_qf, (None, None, None, 0))
        tma_atom_qf, tma_tensor_qf = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, qf_fp4, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )

        self.sf_q_smem_layout_qf = cute.make_layout(
            (self.N, self.num_q_stages), stride=(1, self.N)
        )
        sf_q_smem_per_stage = cute.select(self.sf_q_smem_layout_qf, mode=[0])
        tma_atom_sf_q, tma_tensor_sf_q = cpasync.make_tiled_tma_atom(
            tma_load_op, sf_q, sf_q_smem_per_stage, (self.N,)
        )

        self.w_smem_layout_qf = cute.make_layout(
            (self.N, self.num_q_stages), stride=(1, self.N)
        )
        w_smem_per_stage = cute.select(self.w_smem_layout_qf, mode=[0])
        tma_atom_wf, tma_tensor_wf = cpasync.make_tiled_tma_atom(
            tma_load_op, w_full, w_smem_per_stage, (self.N,)
        )

        self.sf_kv_smem_layout_staged = cute.make_layout(
            (self.block_kv, self.num_kv_stages), stride=(1, self.block_kv)
        )
        self.qw_tx_bytes = (
            cute.size_in_bytes(b_dtype, b_smem_layout) + self.N * 4 + self.N * 4
        )

        num_q_blocks = (num_q_tokens + self.block_q - 1) // self.block_q
        num_ctas = min(num_q_blocks * self.output_splits, self.num_sms * 2)

        @cute.struct
        class SharedStorage:
            kv_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            kv_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            q_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_q_stages]
            q_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_q_stages]
            umma_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_umma_stages]
            umma_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_umma_stages]
            sfb_war_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            qb_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_qb_ring]
            qb_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_qb_ring]
            tmem_holding_buf: cutlass.Int32

        self.kernel(
            tiled_mma,
            tma_atom_qf,
            tma_tensor_qf,
            tma_atom_sf_q,
            tma_tensor_sf_q,
            tma_atom_wf,
            tma_tensor_wf,
            kv,
            sfk_raw,
            starts,
            ends,
            thresholds,
            counts,
            candidates,
            wave_tiles,
            surv_ids,
            surv_bank_cnt,
            d_next_qb,
            d_gate_mode,
            num_q_tokens,
            num_q_blocks,
            num_kv_tokens,
            self.cluster_layout_vmnk,
            self.a_smem_layout_kv,
            self.b_smem_layout_qf,
            self.sf_q_smem_layout_qf,
            self.w_smem_layout_qf,
            self.sf_kv_smem_layout_staged,
            self.tmem_sfa_layout,
            self.tmem_sfb_layout,
            self.sfa_chunk_smem_layout,
            self.sfb_chunk_smem_layout,
            self.copy_atom_s2t,
            self.epi_tile,
            SharedStorage,
        ).launch(
            grid=(1, 1, num_ctas),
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
        tma_atom_qf: cute.CopyAtom,
        mB_qf: cute.Tensor,
        tma_atom_sf_q: cute.CopyAtom,
        mSF_Q_tma: cute.Tensor,
        tma_atom_wf: cute.CopyAtom,
        mW_qf: cute.Tensor,
        mKV_raw: cute.Tensor,
        mSFK_raw: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        counts: cute.Tensor,
        candidates: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_bank_cnt: cute.Tensor,
        d_next_qb: cute.Tensor,
        d_gate_mode: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        num_q_blocks: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        b_smem_layout_qf: cute.ComposedLayout,
        sf_q_smem_layout_qf: cute.Layout,
        w_smem_layout_qf: cute.Layout,
        sf_kv_smem_layout_staged: cute.Layout,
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
            self._gather_body(
                tiled_mma,
                tma_atom_qf,
                mB_qf,
                tma_atom_sf_q,
                mSF_Q_tma,
                tma_atom_wf,
                mW_qf,
                mKV_raw,
                mSFK_raw,
                mStarts,
                mEnds,
                thresholds,
                counts,
                candidates,
                wave_tiles,
                surv_ids,
                surv_bank_cnt,
                d_next_qb,
                num_q_tokens,
                num_q_blocks,
                num_kv_tokens,
                cluster_layout_vmnk,
                a_smem_layout_kv,
                b_smem_layout_qf,
                sf_q_smem_layout_qf,
                w_smem_layout_qf,
                sf_kv_smem_layout_staged,
                tmem_sfa_layout,
                tmem_sfb_layout,
                sfa_chunk_smem_layout,
                sfb_chunk_smem_layout,
                copy_atom_s2t,
                epi_tile,
                SharedStorage,
            )

    @cute.jit
    def _load_qb_bank_summary(self, surv_bank_cnt, qb, bank_cap, wave_num_kv):
        """Read up to 12 bank counts -> (raw_cnt, overflow, n_tiles_qb, p1..p11)."""
        c0 = surv_bank_cnt[qb, 0]
        c1 = surv_bank_cnt[qb, 1]
        c2 = surv_bank_cnt[qb, 2]
        c3 = surv_bank_cnt[qb, 3]
        c4 = surv_bank_cnt[qb, 4]
        c5 = surv_bank_cnt[qb, 5]
        c6 = surv_bank_cnt[qb, 6]
        c7 = surv_bank_cnt[qb, 7]
        c8 = surv_bank_cnt[qb, 8]
        c9 = surv_bank_cnt[qb, 9]
        c10 = surv_bank_cnt[qb, 10]
        c11 = surv_bank_cnt[qb, 11]
        ps1 = c0
        ps2 = ps1 + c1
        ps3 = ps2 + c2
        ps4 = ps3 + c3
        ps5 = ps4 + c4
        ps6 = ps5 + c5
        ps7 = ps6 + c6
        ps8 = ps7 + c7
        ps9 = ps8 + c8
        ps10 = ps9 + c9
        ps11 = ps10 + c10
        raw_cnt = ps11 + c11
        overflow = (
            (c0 > bank_cap)
            | (c1 > bank_cap)
            | (c2 > bank_cap)
            | (c3 > bank_cap)
            | (c4 > bank_cap)
            | (c5 > bank_cap)
            | (c6 > bank_cap)
            | (c7 > bank_cap)
            | (c8 > bank_cap)
            | (c9 > bank_cap)
            | (c10 > bank_cap)
            | (c11 > bank_cap)
        )
        n_tiles_qb = (raw_cnt + cutlass.Int32(127)) >> 7
        if overflow:
            n_tiles_qb = wave_num_kv
        return (
            raw_cnt,
            overflow,
            n_tiles_qb,
            ps1,
            ps2,
            ps3,
            ps4,
            ps5,
            ps6,
            ps7,
            ps8,
            ps9,
            ps10,
            ps11,
        )

    @cute.jit
    def _lookup_banked_id(
        self,
        surv_ids,
        qb,
        idx,
        bank_cap,
        ps1,
        ps2,
        ps3,
        ps4,
        ps5,
        ps6,
        ps7,
        ps8,
        ps9,
        ps10,
        ps11,
    ):
        b = cutlass.Int32(0)
        p_base = cutlass.Int32(0)
        if idx >= ps1:
            b = cutlass.Int32(1)
            p_base = ps1
        if idx >= ps2:
            b = cutlass.Int32(2)
            p_base = ps2
        if idx >= ps3:
            b = cutlass.Int32(3)
            p_base = ps3
        if cutlass.const_expr(self.num_surv_banks >= 8):
            if idx >= ps4:
                b = cutlass.Int32(4)
                p_base = ps4
            if idx >= ps5:
                b = cutlass.Int32(5)
                p_base = ps5
            if idx >= ps6:
                b = cutlass.Int32(6)
                p_base = ps6
            if idx >= ps7:
                b = cutlass.Int32(7)
                p_base = ps7
        if cutlass.const_expr(self.num_surv_banks == 12):
            if idx >= ps8:
                b = cutlass.Int32(8)
                p_base = ps8
            if idx >= ps9:
                b = cutlass.Int32(9)
                p_base = ps9
            if idx >= ps10:
                b = cutlass.Int32(10)
                p_base = ps10
            if idx >= ps11:
                b = cutlass.Int32(11)
                p_base = ps11
        return surv_ids[qb, b * bank_cap + (idx - p_base)]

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
        tCrB_qf,
        kv_st,
        q_st,
        num_k_blocks: cutlass.Constexpr,
    ):
        """Online UTCCP transpose of gathered raw SF_KV + S2T copy -> 2x kind::mxf4 UMMA."""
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
                tCrB_qf[None, None, kb, q_st],
                acc_cur,
            )
            local_mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def _gather_body(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_qf: cute.CopyAtom,
        mB_qf: cute.Tensor,
        tma_atom_sf_q: cute.CopyAtom,
        mSF_Q_tma: cute.Tensor,
        tma_atom_wf: cute.CopyAtom,
        mW_qf: cute.Tensor,
        mKV_raw: cute.Tensor,
        mSFK_raw: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        counts: cute.Tensor,
        candidates: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_bank_cnt: cute.Tensor,
        d_next_qb: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        num_q_blocks: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        b_smem_layout_qf: cute.ComposedLayout,
        sf_q_smem_layout_qf: cute.Layout,
        w_smem_layout_qf: cute.Layout,
        sf_kv_smem_layout_staged: cute.Layout,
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

        is_math_warp = warp_idx < self.num_math_warps       # Warps 0..3 (128 threads)
        is_tma_q_warp = warp_idx == self.num_math_warps     # Warp 4
        is_umma_warp = warp_idx == self.num_math_warps + 1  # Warp 5
        is_gather_warp = warp_idx >= self.num_math_warps + 2  # Warps 6..7 (64 threads)

        storage = smem.allocate(SharedStorage)

        # Allocate sKV directly with exact SWIZZLE_64B CuTe layout from make_smem_layout_a!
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
        sQ_full = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_qf.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_qf.inner,
        )
        sSF_Q = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=sf_q_smem_layout_qf,
            byte_alignment=512,
        )
        sW_full = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=w_smem_layout_qf,
            byte_alignment=128,
        )
        sW_full_1d = cute.make_tensor(
            sW_full.iterator, cute.make_layout((self.N * self.num_q_stages,))
        )
        sMeta_id = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_kv_stages, 128), stride=(128, 1)),
            byte_alignment=128,
        )
        sQbRing = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(self.num_qb_ring),
            byte_alignment=16,
        )
        sTiles = smem.allocate_tensor(
            element_type=cutlass.Uint16,
            layout=cute.make_layout(self.ratchet_max_smem_tiles),
            byte_alignment=128,
        )

        n_wave_entries = wave_tiles.shape[1]
        for _ti in cutlass.range(tidx, n_wave_entries, self.threads_per_cta):
            sTiles[_ti] = cutlass.Uint16(cutlass.Uint32(wave_tiles[0, _ti]))

        if is_tma_q_warp:
            with cute.arch.elect_one():
                # 64 gather threads each issue 1 cp_async_mbarrier_arrive_noinc + 1 mbarrier_arrive
                kv_full_cnt = 2 * self.num_gather_threads
                for i in cutlass.range_constexpr(self.num_kv_stages):
                    cute.arch.mbarrier_init(
                        storage.kv_full_mbar.data_ptr() + i, kv_full_cnt
                    )
                    cute.arch.mbarrier_init(
                        storage.kv_empty_mbar.data_ptr() + i, self.num_math_threads
                    )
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
                for i in cutlass.range_constexpr(self.num_qb_ring):
                    cute.arch.mbarrier_init(storage.qb_full_mbar.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(
                        storage.qb_empty_mbar.data_ptr() + i,
                        self.num_math_threads + 32 + self.num_gather_threads,
                    )
            cpasync.prefetch_descriptor(tma_atom_qf)
            cpasync.prefetch_descriptor(tma_atom_sf_q)
            cpasync.prefetch_descriptor(tma_atom_wf)

        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=14, number_of_threads=self.threads_per_cta)

        b_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, (0, 0, 0, 0), mcast_mode=1
        )
        thr_mma = tiled_mma.get_slice(0)
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        gB_qf = cute.local_tile(
            mB_qf, cute.slice_(self.mma_tiler, (0, None, None)), (None, None)
        )
        tCgB_qf = thr_mma.partition_B(gB_qf)
        tBsB_qf, tBgB_qf = cpasync.tma_partition(
            tma_atom_qf,
            0,
            b_cta_layout,
            cute.group_modes(sQ_full, 0, 3),
            cute.group_modes(tCgB_qf, 0, 3),
        )
        tBgB_qf = tBgB_qf[(None, None, 0)]

        gSF_Q = cute.local_tile(mSF_Q_tma, (self.N,), coord=(None,))
        tSF_Q_sSF_Q, tSF_Q_gSF_Q = cpasync.tma_partition(
            tma_atom_sf_q,
            0,
            cute.make_layout((1,)),
            cute.group_modes(sSF_Q, 0, 1),
            cute.group_modes(gSF_Q, 0, 1),
        )

        gW_qf = cute.local_tile(mW_qf, (self.N,), coord=(None,))
        tWsW_qf, tWgW_qf = cpasync.tma_partition(
            tma_atom_wf,
            0,
            cute.make_layout((1,)),
            cute.group_modes(sW_full, 0, 1),
            cute.group_modes(gW_qf, 0, 1),
        )

        tCrA_kv = tiled_mma.make_fragment_A(sKV)
        tCrB_qf = tiled_mma.make_fragment_B(sQ_full)

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_shape_staged = cute.append(acc_shape, self.num_umma_stages)
        tCtAcc_fake_staged = tiled_mma.make_fragment_C(acc_shape_staged)

        epi_sub_mn = (epi_tile[0], 32)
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

        wave_num_kv = n_wave_entries * cutlass.Int32(self.ratchet_kv_per_tile)
        bank_cap = surv_ids.shape[1] // self.num_surv_banks

        # =====================================================================
        # WARP 4: DYNAMIC WORK-STEALING SCHEDULER + TMA_Q / SF_Q / W PRODUCER
        # =====================================================================
        if is_tma_q_warp:
            lane_q = cute.arch.lane_idx()
            qb_seq = cutlass.Int32(0)
            q_ring = cutlass.Int32(0)
            running = cutlass.Boolean(True)
            while running:
                qb_slot = qb_seq & 3
                if qb_seq >= 4:
                    qb_emp_ph = ((qb_seq - 4) >> 2) & 1
                    cute.arch.mbarrier_wait(
                        storage.qb_empty_mbar.data_ptr() + qb_slot, qb_emp_ph
                    )
                claimed = cutlass.Int32(0)
                if lane_q == 0:
                    claimed = cute.arch.atomic_add(
                        d_next_qb.iterator.llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="gpu",
                    )
                claimed = cute.arch.shuffle_sync(claimed, 0)
                task = num_q_blocks * self.output_splits - 1 - claimed
                with cute.arch.elect_one():
                    sQbRing[qb_slot] = task
                    cute.arch.mbarrier_arrive(storage.qb_full_mbar.data_ptr() + qb_slot)
                qb_seq = qb_seq + 1

                if task < 0:
                    running = cutlass.Boolean(False)
                else:
                    qb = task // self.output_splits
                    raw_cnt, _, _, _, _, _, _, _, _, _, _, _, _, _ = (
                        self._load_qb_bank_summary(
                            surv_bank_cnt, qb, bank_cap, wave_num_kv
                        )
                    )
                    if raw_cnt > 0:
                        q_st = q_ring & 1
                        if q_ring >= self.num_q_stages:
                            q_empty_ph = ((q_ring - self.num_q_stages) >> 1) & 1
                            cute.arch.mbarrier_wait(
                                storage.q_empty_mbar.data_ptr() + q_st, q_empty_ph
                            )
                        bar_ptr = storage.q_full_mbar.data_ptr() + q_st
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                bar_ptr, self.qw_tx_bytes
                            )
                        cute.copy(
                            tma_atom_qf,
                            tBgB_qf[(None, qb)],
                            tBsB_qf[(None, q_st)],
                            tma_bar_ptr=bar_ptr,
                            mcast_mask=b_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_sf_q,
                            tSF_Q_gSF_Q[(None, qb)],
                            tSF_Q_sSF_Q[(None, q_st)],
                            tma_bar_ptr=bar_ptr,
                        )
                        cute.copy(
                            tma_atom_wf,
                            tWgW_qf[(None, qb)],
                            tWsW_qf[(None, q_st)],
                            tma_bar_ptr=bar_ptr,
                        )
                        q_ring = q_ring + 1

        # =====================================================================
        # WARP 5: UMMA (Online UTCCP SF_Q + SF_KV Transpose & 2x kind::mxf4 GEMM)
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

            qb_seq = cutlass.Int32(0)
            kv_ring = cutlass.Int32(0)
            q_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)
            running = cutlass.Boolean(True)

            while running:
                qb_slot = qb_seq & 3
                qb_ph = (qb_seq >> 2) & 1
                cute.arch.mbarrier_wait(
                    storage.qb_full_mbar.data_ptr() + qb_slot, qb_ph
                )
                task = sQbRing[qb_slot]
                cute.arch.mbarrier_arrive(storage.qb_empty_mbar.data_ptr() + qb_slot)
                qb_seq = qb_seq + 1

                if task < 0:
                    running = cutlass.Boolean(False)
                else:
                    qb = task // self.output_splits
                    raw_cnt, _, n_tiles_qb, _, _, _, _, _, _, _, _, _, _, _ = (
                        self._load_qb_bank_summary(
                            surv_bank_cnt, qb, bank_cap, wave_num_kv
                        )
                    )
                    if raw_cnt > 0:
                        q_st = q_ring & 1
                        q_ph = (q_ring >> 1) & 1
                        cute.arch.mbarrier_wait(
                            storage.q_full_mbar.data_ptr() + q_st, q_ph
                        )

                        # Transpose 128-word SF_Q stage in SMEM, drain prior SFB reads, S2T -> tCtSFB
                        utccp_required_smem_warp_transpose(
                            sSF_Q.iterator + q_st * sSF_Q.layout.stride[1]
                        )
                        cute.arch.fence_view_async_shared()
                        if q_ring > 0:
                            cute.arch.mbarrier_wait(
                                storage.sfb_war_mbar.data_ptr(), (q_ring - 1) & 1
                            )
                        sSF_Q_ue8m0 = cute.recast_tensor(sSF_Q, Float8E8M0FNU)
                        stage_off_q_ue8m0 = q_st * sSF_Q_ue8m0.layout.stride[1]
                        sSF_Q_chunk = cute.make_tensor(
                            sSF_Q_ue8m0.iterator + stage_off_q_ue8m0,
                            sfb_chunk_smem_layout,
                        )
                        tCsSFB_compact = cute.filter_zeros(sSF_Q_chunk)
                        tCtSFB_compact = cute.filter_zeros(tCtSFB)
                        tiled_copy_s2t_sfb = tcgen05.make_s2t_copy(
                            copy_atom_s2t, tCtSFB_compact
                        )
                        thr_copy_s2t_sfb = tiled_copy_s2t_sfb.get_slice(0)
                        tCsSFB_s2t_ = thr_copy_s2t_sfb.partition_S(tCsSFB_compact)
                        tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(
                            tiled_copy_s2t_sfb, tCsSFB_s2t_
                        )
                        tCtSFB_s2t = thr_copy_s2t_sfb.partition_D(tCtSFB_compact)
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t)
                        cute.arch.fence_view_async_tmem_store()

                        t = task % self.output_splits
                        tile_end = n_tiles_qb
                        while t < tile_end:
                            kv_st = kv_ring & self.num_kv_mask
                            kv_ph = (kv_ring >> self.num_kv_shift) & 1

                            cute.arch.mbarrier_wait(
                                storage.kv_full_mbar.data_ptr() + kv_st, kv_ph
                            )
                            _fence_proxy_async_shared()
                            if umma_ring >= 1:
                                cute.arch.mbarrier_wait(
                                    storage.umma_empty_mbar.data_ptr(),
                                    (umma_ring - 1) & 1,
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
                                tCrB_qf,
                                kv_st,
                                q_st,
                                num_k_blocks,
                            )
                            with cute.arch.elect_one():
                                tcgen05.commit(
                                    storage.umma_full_mbar.data_ptr(),
                                    None,
                                    self.cta_group,
                                )

                            kv_ring = kv_ring + 1
                            umma_ring = umma_ring + 1
                            t = t + self.output_splits

                        with cute.arch.elect_one():
                            tcgen05.commit(
                                storage.q_empty_mbar.data_ptr() + q_st,
                                None,
                                self.cta_group,
                            )
                            tcgen05.commit(
                                storage.sfb_war_mbar.data_ptr(),
                                None,
                                self.cta_group,
                            )
                        q_ring = q_ring + 1

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 32)

        # =====================================================================
        # WARPS 6..7 (64 threads): COALESCED SWIZZLE_64B cp.async.cg GATHER + sfk_raw
        # =====================================================================
        elif is_gather_warp:
            g_warp = warp_idx - self.num_math_warps - 2  # 0 or 1
            lane_g = cute.arch.lane_idx()
            meta_a = g_warp * 64 + lane_g
            meta_b = meta_a + 32
            ch_c = lane_g & 3

            data_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
                self.input_dtype,
                num_bits_per_copy=128,
            )
            source_fp4 = cute.recast_tensor(mKV_raw, self.input_dtype)

            qb_seq = cutlass.Int32(0)
            kv_ring = cutlass.Int32(0)
            running = cutlass.Boolean(True)

            while running:
                qb_slot = qb_seq & 3
                qb_ph = (qb_seq >> 2) & 1
                cute.arch.mbarrier_wait(
                    storage.qb_full_mbar.data_ptr() + qb_slot, qb_ph
                )
                task = sQbRing[qb_slot]
                cute.arch.mbarrier_arrive(storage.qb_empty_mbar.data_ptr() + qb_slot)
                qb_seq = qb_seq + 1

                if task < 0:
                    running = cutlass.Boolean(False)
                else:
                    qb = task // self.output_splits
                    (
                        raw_cnt,
                        overflow,
                        n_tiles_qb,
                        ps1,
                        ps2,
                        ps3,
                        ps4,
                        ps5,
                        ps6,
                        ps7,
                        ps8,
                        ps9,
                        ps10,
                        ps11,
                    ) = self._load_qb_bank_summary(
                        surv_bank_cnt, qb, bank_cap, wave_num_kv
                    )
                    if raw_cnt > 0:
                        t = task % self.output_splits
                        tile_end = n_tiles_qb
                        while t < tile_end:
                            kv_st = kv_ring & self.num_kv_mask
                            if kv_ring >= self.num_kv_stages:
                                kv_empty_ph = (
                                    (kv_ring - self.num_kv_stages) >> self.num_kv_shift
                                ) & 1
                                cute.arch.mbarrier_wait(
                                    storage.kv_empty_mbar.data_ptr() + kv_st,
                                    kv_empty_ph,
                                )

                            id_a = cutlass.Int32(-1)
                            id_b = cutlass.Int32(-1)
                            if overflow:
                                phys_base = (
                                    cutlass.Int32(
                                        cutlass.Uint32(
                                            sTiles[t >> self.ratchet_kv_shift]
                                        )
                                    )
                                    * self.ratchet_kv_per_tile
                                    + (t & self.ratchet_kv_mask)
                                ) * 128
                                r_a = phys_base + meta_a
                                r_b = phys_base + meta_b
                                if r_a < num_kv_tokens:
                                    id_a = r_a
                                if r_b < num_kv_tokens:
                                    id_b = r_b
                            else:
                                tile_base = t * 128
                                idx_a = tile_base + meta_a
                                idx_b = tile_base + meta_b
                                if idx_a < raw_cnt:
                                    id_a = self._lookup_banked_id(
                                        surv_ids,
                                        qb,
                                        idx_a,
                                        bank_cap,
                                        ps1,
                                        ps2,
                                        ps3,
                                        ps4,
                                        ps5,
                                        ps6,
                                        ps7,
                                        ps8,
                                        ps9,
                                        ps10,
                                        ps11,
                                    )
                                if idx_b < raw_cnt:
                                    id_b = self._lookup_banked_id(
                                        surv_ids,
                                        qb,
                                        idx_b,
                                        bank_cap,
                                        ps1,
                                        ps2,
                                        ps3,
                                        ps4,
                                        ps5,
                                        ps6,
                                        ps7,
                                        ps8,
                                        ps9,
                                        ps10,
                                        ps11,
                                    )

                            sMeta_id[kv_st, meta_a] = id_a
                            sMeta_id[kv_st, meta_b] = id_b

                            bar_ptr = storage.kv_full_mbar.data_ptr() + kv_st

                            # 1. Coalesced 64B-per-key (4 adjacent lanes x 16B cp.async.cg) into exact SWIZZLE_64B sKV!
                            for chunk in cutlass.range_constexpr(8):
                                row_in_warp = chunk * 8 + (lane_g >> 2)
                                local_row = g_warp * 64 + row_in_warp
                                src_lane = (chunk & 3) * 8 + (lane_g >> 2)
                                if cutlass.const_expr(chunk < 4):
                                    kid_c = cute.arch.shuffle_sync(id_a, src_lane)
                                else:
                                    kid_c = cute.arch.shuffle_sync(id_b, src_lane)
                                physical = max(
                                    cutlass.Int32(0), min(kid_c, num_kv_tokens - 1)
                                )
                                src = cute.local_tile(
                                    source_fp4[physical, None], (32,), (ch_c,)
                                )
                                row_view = cute.slice_(
                                    sKV, ((local_row, None), 0, ch_c >> 1, kv_st)
                                )
                                dst = cute.local_tile(row_view, (32,), (ch_c & 1,))
                                cute.copy(data_atom, src, dst)

                            cute.arch.cp_async_mbarrier_arrive_noinc(bar_ptr)

                            # 2. Overlapped raw UN-transposed sfk_raw load while cp.async fetches 8 KiB of K!
                            sf_a = cutlass.Int32(0)
                            if (id_a >= 0) & (id_a < num_kv_tokens):
                                sf_a = mSFK_raw[id_a]
                            sf_b = cutlass.Int32(0)
                            if (id_b >= 0) & (id_b < num_kv_tokens):
                                sf_b = mSFK_raw[id_b]
                            sSF_KV[meta_a, kv_st] = sf_a
                            sSF_KV[meta_b, kv_st] = sf_b

                            cute.arch.mbarrier_arrive(bar_ptr)

                            kv_ring = kv_ring + 1
                            t = t + self.output_splits

        # =====================================================================
        # WARPS 0..3: 1 MATH WARP-GROUP (Bit-Identical 4-Chain FP32 + 8-Bank Publish)
        # =====================================================================
        elif is_math_warp:
            tmem.allocate(self.num_tmem_alloc_cols_total)
            # Release TMEM permit immediately so 2nd resident CTA on the same SM allocates the other 256 cols!
            tmem.relinquish_alloc_permit()
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 32)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)

            local_tidx = tidx
            local_warp = warp_idx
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

            zero4 = cute.full((4,), 0.0, dtype=cutlass.Float32)
            half4 = cute.full((4,), 0.5, dtype=cutlass.Float32)

            bank_span = (candidates.shape[1] - 8) // self.num_banks
            qb_seq = cutlass.Int32(0)
            kv_ring = cutlass.Int32(0)
            q_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)
            running = cutlass.Boolean(True)

            while running:
                qb_slot = qb_seq & 3
                qb_ph = (qb_seq >> 2) & 1
                cute.arch.mbarrier_wait(
                    storage.qb_full_mbar.data_ptr() + qb_slot, qb_ph
                )
                task = sQbRing[qb_slot]
                cute.arch.mbarrier_arrive(storage.qb_empty_mbar.data_ptr() + qb_slot)
                qb_seq = qb_seq + 1

                if task < 0:
                    running = cutlass.Boolean(False)
                else:
                    qb = task // self.output_splits
                    bank_id = (task % self.output_splits) * 4 + local_warp
                    stripe_8banks = (self.output_splits == 1 and self.num_banks == 8)
                    cursors = cute.make_rmem_tensor((4,), cutlass.Int32)
                    initial = cute.make_rmem_tensor((4,), cutlass.Int32)
                    cursors_hi = cute.make_rmem_tensor((4,), cutlass.Int32)
                    initial_hi = cute.make_rmem_tensor((4,), cutlass.Int32)
                    for qr in cutlass.range_constexpr(4):
                        tok = min(qb * 4 + qr, num_q_tokens - 1)
                        initial[qr] = (
                            cutlass.Int32(candidates[tok, bank_id])
                            if cutlass.const_expr(self.ratchet_resume_cursor)
                            else cutlass.Int32(self.ratchet_init_cursor)
                        )
                        cursors[qr] = initial[qr]
                        if cutlass.const_expr(stripe_8banks):
                            initial_hi[qr] = (
                                cutlass.Int32(candidates[tok, local_warp + 4])
                                if cutlass.const_expr(self.ratchet_resume_cursor)
                                else cutlass.Int32(self.ratchet_init_cursor)
                            )
                            cursors_hi[qr] = initial_hi[qr]

                    raw_cnt, _, n_tiles_qb, _, _, _, _, _, _, _, _, _, _, _ = (
                        self._load_qb_bank_summary(
                            surv_bank_cnt, qb, bank_cap, wave_num_kv
                        )
                    )
                    if raw_cnt > 0:
                        q_st = q_ring & 1
                        q_ph = (q_ring >> 1) & 1
                        cute.arch.mbarrier_wait(
                            storage.q_full_mbar.data_ptr() + q_st, q_ph
                        )

                        tau_reg = cute.make_rmem_tensor((4,), cutlass.Float32)
                        kstart = cute.make_rmem_tensor((4,), cutlass.Int32)
                        kend = cute.make_rmem_tensor((4,), cutlass.Int32)
                        for qr in cutlass.range_constexpr(4):
                            tok = min(qb * 4 + qr, num_q_tokens - 1)
                            tau = thresholds[tok]
                            if tau != tau:
                                tau = cutlass.Float32(float("-inf"))
                            tau_reg[qr] = tau
                            kstart[qr] = mStarts[tok]
                            kend[qr] = mEnds[tok]

                        t = task % self.output_splits
                        tile_end = n_tiles_qb
                        while t < tile_end:
                            kv_st = kv_ring & self.num_kv_mask
                            u_ph = umma_ring & 1

                            cute.arch.mbarrier_wait(
                                storage.umma_full_mbar.data_ptr(), u_ph
                            )
                            kv_pos = sMeta_id[kv_st, m_coord]
                            cute.arch.mbarrier_arrive(
                                storage.kv_empty_mbar.data_ptr() + kv_st
                            )

                            for qr in cutlass.range_constexpr(4):
                                cute.copy(
                                    tiled_copy_ref,
                                    tTR_slot0[(None, None, None, 0, qr)],
                                    tTR_rAcc,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                if cutlass.const_expr(qr == 3):
                                    cute.arch.mbarrier_arrive(
                                        storage.umma_empty_mbar.data_ptr()
                                    )

                                # Bit-identical 4-chain FP32 head reduction matching fp4_safe_filter.py!
                                s_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                                for h_off in cutlass.range_constexpr(0, 32, 4):
                                    x4 = _subview(tTR_rAcc, h_off, 4)
                                    if cutlass.const_expr(self.use_relu_trick):
                                        a4 = indexer_add_packed_f32x2(
                                            x4, abs(x4), rnd=_RND_RN
                                        )
                                    else:
                                        a4 = cute.max(
                                            x4, zero4, propagate_nan=True
                                        )
                                    w4 = _subview(
                                        sW_full_1d,
                                        q_st * self.N + qr * 32 + h_off,
                                        4,
                                    )
                                    if cutlass.const_expr(
                                        self.use_relu_trick
                                        and not self.weights_prepared
                                    ):
                                        w4 = w4 * half4
                                    s_acc = indexer_fma_packed_f32x2(
                                        a4, w4, s_acc, rnd=_RND_RN
                                    )

                                score = s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3]
                                outrow = qb * 4 + qr
                                if outrow < num_q_tokens:
                                    valid = (
                                        (kv_pos >= 0)
                                        & (kv_pos >= kstart[qr])
                                        & (kv_pos < kend[qr])
                                    )
                                    if cutlass.const_expr(stripe_8banks):
                                        use_hi = (t & 1) != 0
                                        cur_bank = (local_warp + 4) if use_hi else local_warp
                                        bank_rows = cute.make_tensor(
                                            candidates.iterator
                                            + cutlass.Int64(outrow) * candidates.stride[0]
                                            + 8
                                            + cur_bank * bank_span,
                                            cute.make_layout(
                                                (1, bank_span), stride=(bank_span, 1)
                                            ),
                                        )
                                        cur_c = cursors_hi[qr] if use_hi else cursors[qr]
                                        new_c = publish_bank(
                                            score,
                                            valid,
                                            tau_reg[qr],
                                            0,
                                            kv_pos,
                                            cur_c,
                                            bank_rows,
                                            cutlass.Float32,
                                            strict_gt=self.ratchet_strict_gt,
                                        )
                                        if use_hi:
                                            cursors_hi[qr] = new_c
                                        else:
                                            cursors[qr] = new_c
                                    else:
                                        bank_rows = cute.make_tensor(
                                            candidates.iterator
                                            + cutlass.Int64(outrow) * candidates.stride[0]
                                            + 8
                                            + bank_id * bank_span,
                                            cute.make_layout(
                                                (1, bank_span), stride=(bank_span, 1)
                                            ),
                                        )
                                        cursors[qr] = publish_bank(
                                            score,
                                            valid,
                                            tau_reg[qr],
                                            0,
                                            kv_pos,
                                            cursors[qr],
                                            bank_rows,
                                            cutlass.Float32,
                                            strict_gt=self.ratchet_strict_gt,
                                        )

                            kv_ring = kv_ring + 1
                            umma_ring = umma_ring + 1
                            t = t + self.output_splits

                        cute.arch.mbarrier_arrive(
                            storage.q_empty_mbar.data_ptr() + q_st
                        )
                        q_ring = q_ring + 1

                    for qr in cutlass.range_constexpr(4):
                        outrow = qb * 4 + qr
                        if (lane == 0) & (outrow < num_q_tokens):
                            cur = cursors[qr]
                            if ((cur & 1) != 0) & (cur < bank_span):
                                candidates[
                                    outrow, 8 + bank_id * bank_span + cur
                                ] = candidates.element_type(0)
                            candidates[outrow, bank_id] = candidates.element_type(cur)
                            if cutlass.const_expr(stripe_8banks):
                                cur_hi = cursors_hi[qr]
                                bank_hi = local_warp + 4
                                if ((cur_hi & 1) != 0) & (cur_hi < bank_span):
                                    candidates[
                                        outrow, 8 + bank_hi * bank_span + cur_hi
                                    ] = candidates.element_type(0)
                                candidates[outrow, bank_hi] = candidates.element_type(cur_hi)
                                delta_cnt = (
                                    (cur - initial[qr])
                                    + (cur_hi - initial_hi[qr])
                                    - (
                                        cutlass.Int32(cur > bank_span)
                                        + cutlass.Int32(cur_hi > bank_span)
                                    )
                                    * 16777216
                                )
                            else:
                                delta_cnt = (
                                    (cur - initial[qr])
                                    - cutlass.Int32(cur > bank_span) * 16777216
                                )
                            cute.arch.atomic_add(
                                (counts.iterator + outrow).llvm_ptr,
                                delta_cnt,
                                sem="relaxed",
                                scope="gpu",
                            )

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 32)
            tmem.free(tmem_ptr)


@functools.lru_cache(maxsize=64)
def compile_fp4_compact_gather_filter(
    *,
    init_cursor: int = 64,
    strict_gt: bool = True,
    max_smem_tiles: int = 1024,
    cand_cols: int = 8200,
    sms: int = 148,
    num_surv_banks: int = 12,
    use_relu_trick: bool = True,
    weights_prepared: bool = True,
    pdl: bool = True,
    tile_mult: int = 1,
    resume_cursor: bool = False,
    maxrregcount: int = 96,
    num_heads: int = 32,
    num_banks: int = 8,
    output_splits: int = 1,
):
    """Compile and cache Pass-2 Dynamic-Balanced MXFP4 Compact Gather Exact FP32 Scorer."""
    kernel_obj = FP4CompactGatherMQALogitsKernel(
        num_heads=num_heads,
        head_dim=128,
        num_sms=sms,
        num_surv_banks=num_surv_banks,
        use_relu_trick=use_relu_trick,
        weights_prepared=weights_prepared,
        ratchet_max_smem_tiles=max_smem_tiles,
        ratchet_init_cursor=init_cursor,
        ratchet_strict_gt=strict_gt,
        ratchet_tile_mult=tile_mult,
        ratchet_resume_cursor=resume_cursor,
        capacity=cand_cols,
        pdl=pdl,
        num_banks=num_banks,
        output_splits=output_splits,
    )

    kv_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 64), stride_order=(1, 0), assumed_align=16
    )
    sfk_raw_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    qf_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 64), stride_order=(1, 0), assumed_align=16
    )
    sfq_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    wf_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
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
    counts_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    cands_t = cute.runtime.make_fake_tensor(
        cutlass.Int64,
        (cute.sym_int(), cand_cols),
        stride=(cand_cols, 1),
        assumed_align=16,
    )
    tiles_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (1, cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    surv_ids_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    surv_bank_cnt_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), 12), stride_order=(1, 0), assumed_align=16
    )
    next_qb_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (1,), stride_order=(0,), assumed_align=16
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
        sfk_raw_t,
        qf_t,
        sfq_t,
        wf_t,
        starts_t,
        ends_t,
        thresh_t,
        counts_t,
        cands_t,
        tiles_t,
        surv_ids_t,
        surv_bank_cnt_t,
        next_qb_t,
        gate_t,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=compile_opts,
    )
