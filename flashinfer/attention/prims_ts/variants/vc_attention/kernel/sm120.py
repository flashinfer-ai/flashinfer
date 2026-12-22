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

"""VC-Attention dense fixed-length context kernel for SM120."""

import math
from typing import Any

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8
from cutlass.cute.nvgpu import cpasync
from cutlass.experimental import primitives as prims

from ....common.scales import fake_scale
from ....compile_cache import build_and_load_attention_kernel
from ....device.packing import pack_float2_to_bf16, pack_float2_to_fp16
from ...context.geometry import context_cutlass_dtype, make_context_value_fake
from ...context.kernel.device.expcast import (
    E4M3_CODES_PER_OCTAVE,
    VC_EXPCAST_CODE_BIAS,
    expcast_e4m3_quad_relu,
    split_bf16_hi_lo_word,
)
from ...context.validation import fixed_kv_rows
from .. import VC_HEAD_DIM, VC_K_BLOCK_SIZE, VC_MEAN_GROUP_TILES, vc_scale_shapes

COMPILE_OPTIONS = "--enable-tvm-ffi --opt-level 3"
LOG2E = math.log2(math.e)

QT = 128
KT = VC_K_BLOCK_SIZE  # 128
HEAD_DIM = VC_HEAD_DIM  # 128
NUM_WARPS = 8
THREADS = NUM_WARPS * 32  # 256
V_STAGE_BYTES = KT * HEAD_DIM  # 16 KiB
MU_OPERAND_BYTES = 4096  # one bf16 [128 x 16] mean operand (8 K/V tiles)
EP_ROW_STRIDE_BYTES = 272  # 128 * 2B + 16B padding to avoid SMEM bank conflicts


# ---------------------------------------------------------------------------
# Inline PTX MMA, ldmatrix, reduction and mbarrier helpers
# ---------------------------------------------------------------------------
@cute.jit
def ptx_mma_bf16_m16n8k16(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
) -> tuple[Float32, Float32, Float32, Float32]:
    return cute.arch.inline_ptx(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
        " {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        write_only_types=[Float32, Float32, Float32, Float32],
        read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
    )


@cute.jit
def ptx_mma_e4m3_m16n8k32(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
) -> tuple[Float32, Float32, Float32, Float32]:
    return cute.arch.inline_ptx(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
        " {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        write_only_types=[Float32, Float32, Float32, Float32],
        read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
    )


@cute.jit
def ptx_mma_int8_m16n8k32(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Int32,
    c1: Int32,
    c2: Int32,
    c3: Int32,
) -> tuple[Int32, Int32, Int32, Int32]:
    return cute.arch.inline_ptx(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
        " {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
    )


@cute.jit
def ptx_ldmatrix_x4_b16(smem_addr: Int32) -> tuple[Int32, Int32, Int32, Int32]:
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3}, [$4];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[smem_addr],
    )


@cute.jit
def ptx_ldmatrix_m16n16_x2_trans_b8(
    smem_addr: Int32,
) -> tuple[Int32, Int32, Int32, Int32]:
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {$0,$1,$2,$3}, [$4];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[smem_addr],
    )


@cute.jit
def f16x2_sum2(a0: Int32, a1: Int32) -> Float32:
    """FP32 sum of the four FP16 halves held in two f16x2 registers."""
    h0 = cutlass.Vector.from_elements((a0,), Int32).bitcast(Float16)
    h1 = cutlass.Vector.from_elements((a1,), Int32).bitcast(Float16)
    return (h0[0].to(Float32) + h0[1].to(Float32)) + (
        h1[0].to(Float32) + h1[1].to(Float32)
    )


@cute.jit
def quad_max(val: Float32) -> Float32:
    val = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, 2))
    val = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, 1))
    return val


@cute.jit
def quad_sum(val: Float32) -> Float32:
    val = val + cute.arch.shuffle_sync_bfly(val, 2)
    val = val + cute.arch.shuffle_sync_bfly(val, 1)
    return val


@cute.jit
def sptr(dtype, addr: Int32, align: cutlass.Constexpr[int | None] = None):
    return cute.make_ptr(dtype, addr, cute.AddressSpace.smem, assumed_align=align)


@cute.jit
def mbar_wait(bar_addr: Int32, parity: Int32) -> None:
    ptr = sptr(Int64, bar_addr)
    done = cutlass.Boolean(False)
    while not done:
        done = cute.arch.mbarrier_try_wait(ptr, parity)


# ---------------------------------------------------------------------------
# SM120 VC-Attention kernel
# ---------------------------------------------------------------------------
class Sm120VcAttentionKernel:
    """Warp-MMA + TMA VC-Attention kernel for SM120 (RTX PRO 6000)."""

    def __init__(
        self,
        *,
        qk_kind: str,  # "bf16" | "e4m3" | "int8"
        out_is_bf16: bool,
        demean: bool,
        repair_tiles: int,
        num_heads: int,
        seq_len_q: int,
        seq_len_kv: int,
        enable_pdl: bool,
    ) -> None:
        self.qk_kind = qk_kind
        self.is_bf16_qk = qk_kind == "bf16"
        self.is_int8_qk = qk_kind == "int8"
        self.is_qk8 = qk_kind in ("e4m3", "int8")
        self.out_is_bf16 = out_is_bf16
        self.demean = demean
        self.repair_tiles = repair_tiles
        self.num_heads = num_heads
        self.seq_len_q = seq_len_q
        self.seq_len_kv = seq_len_kv
        self.enable_pdl = enable_pdl

        self.kv_rows = (
            ((seq_len_kv + KT - 1) // KT + repair_tiles) * KT
            if repair_tiles > 0
            else seq_len_kv
        )
        self.num_whole = seq_len_kv // KT
        self.tail_len = seq_len_kv % KT
        self.has_tail = self.tail_len > 0
        self.num_total_tiles = (
            self.num_whole + repair_tiles + (1 if self.has_tail else 0)
        )
        self.num_q_tiles = (seq_len_q + QT - 1) // QT
        self.num_mu_groups = (
            (self.num_total_tiles + VC_MEAN_GROUP_TILES - 1) // VC_MEAN_GROUP_TILES
            if demean
            else 0
        )

        self.k_elem_bytes = 2 if self.is_bf16_qk else 1
        self.k_stage_bytes = KT * HEAD_DIM * self.k_elem_bytes
        self.k_stages = 2
        self.v_stages = 1 if self.is_bf16_qk else 2
        self.mu_bytes = MU_OPERAND_BYTES if demean else 0

        self.k_off = 0
        self.v_off = self.k_stages * self.k_stage_bytes
        self.mu_off = self.v_off + self.v_stages * V_STAGE_BYTES
        self.k_bar_off = self.mu_off + self.mu_bytes
        self.v_bar_off = self.k_bar_off + self.k_stages * 8
        self.smem_bytes = max(
            (self.v_bar_off + self.v_stages * 8 + 15) // 16 * 16,
            QT * EP_ROW_STRIDE_BYTES,
        )

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        softmax_scale: Float32 | cute.Tensor,
        output_scale: cute.Tensor,
        vc_mu: cute.Tensor | None,
        vc_q_scale: cute.Tensor | None,
        vc_k_scale: cute.Tensor | None,
        stream,
    ) -> None:
        batch_size = q.shape[0]
        kv_rows = Int32(self.kv_rows)
        num_heads = Int32(self.num_heads)

        # Build byte-level TMA atoms for K and V so 128-byte swizzle works
        # identically for 8-bit (E4M3/INT8) and 16-bit (BF16) operands.
        k_byte_ptr = cute.recast_ptr(k.iterator, dtype=Uint8)
        v_byte_ptr = cute.recast_ptr(v.iterator, dtype=Uint8)

        if cutlass.const_expr(self.is_bf16_qk):
            k_row_stride = Int64(self.num_heads * HEAD_DIM * 2)
            k_batch_stride = Int64(self.kv_rows) * k_row_stride
            lay_k = cute.make_layout(
                (128, kv_rows, 2, num_heads, batch_size),
                stride=(1, k_row_stride, 128, HEAD_DIM * 2, k_batch_stride),
            )
            smem_k_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((128, KT, 2), stride=(1, 128, 16384)),
            )
            tma_atom_k, tma_k = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                cute.make_tensor(k_byte_ptr, lay_k),
                smem_k_layout,
                (128, KT, 2),
            )
        else:
            k_row_stride = Int64(self.num_heads * HEAD_DIM)
            k_batch_stride = Int64(self.kv_rows) * k_row_stride
            lay_k = cute.make_layout(
                (128, kv_rows, num_heads, batch_size),
                stride=(1, k_row_stride, HEAD_DIM, k_batch_stride),
            )
            smem_k_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((128, KT), stride=(1, 128)),
            )
            tma_atom_k, tma_k = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                cute.make_tensor(k_byte_ptr, lay_k),
                smem_k_layout,
                (128, KT),
            )

        # Read live V strides to support padded token and batch layouts.
        v_batch_stride = Int64(v.stride[0])
        v_row_stride = Int64(v.stride[1])
        v_head_stride = Int64(v.stride[2])
        lay_v = cute.make_layout(
            (128, kv_rows, num_heads, batch_size),
            stride=(1, v_row_stride, v_head_stride, v_batch_stride),
        )
        smem_v_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((128, KT), stride=(1, 128)),
        )
        tma_atom_v, tma_v = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            cute.make_tensor(v_byte_ptr, lay_v),
            smem_v_layout,
            (128, KT),
        )

        # Convert scalar softmax_scale to log2 units on host.
        # Tensor scales are read inside the kernel for CUDA graphs.
        if cutlass.const_expr(isinstance(softmax_scale, cute.Tensor)):
            scale_arg = softmax_scale
        else:
            scale_arg = Float32(softmax_scale) * Float32(LOG2E)

        total_ctas = Int32(self.num_q_tiles * self.num_heads) * Int32(batch_size)
        self.kernel(
            q,
            out,
            scale_arg,
            output_scale,
            vc_mu,
            vc_q_scale,
            vc_k_scale,
            tma_atom_k,
            tma_k,
            tma_atom_v,
            tma_v,
        ).launch(
            grid=[total_ctas, 1, 1],
            block=[THREADS, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        out: cute.Tensor,
        softmax_scale: Float32 | cute.Tensor,
        output_scale: cute.Tensor,
        vc_mu: cute.Tensor | None,
        vc_q_scale: cute.Tensor | None,
        vc_k_scale: cute.Tensor | None,
        tma_atom_k: cute.CopyAtom,
        tma_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_v: cute.Tensor,
    ) -> None:
        if cutlass.const_expr(self.enable_pdl):
            prims.griddepcontrol(kind=prims.GridDepAction.WAIT)

        tidx, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()

        num_q_tiles = Int32(self.num_q_tiles)
        num_heads = Int32(self.num_heads)
        qt = cta_idx % num_q_tiles
        bh = cta_idx // num_q_tiles
        hh = bh % num_heads
        bb = bh // num_heads

        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        g = lane >> Int32(2)
        qlane = lane & Int32(3)
        m_ld = lane >> Int32(3)
        r_ld = lane & Int32(7)

        sp = cute.arch.get_dyn_smem(Uint8, alignment=1024)
        smem_base = Int32(sp.toint())
        sK_base = smem_base + Int32(self.k_off)
        sV_base = smem_base + Int32(self.v_off)
        sMu_base = smem_base + Int32(self.mu_off)
        k_bar_base = smem_base + Int32(self.k_bar_off)
        v_bar_base = smem_base + Int32(self.v_bar_off)

        # Partition TMA shared/global views for this (batch, head).
        if cutlass.const_expr(self.is_bf16_qk):
            sK_view = cute.make_tensor(
                sp + self.k_off,
                cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3),
                    0,
                    cute.make_layout(
                        (128, KT, 2, self.k_stages),
                        stride=(1, 128, 16384, self.k_stage_bytes),
                    ),
                ),
            )
            gK_view = cute.local_tile(
                tma_k[None, None, None, hh, bb], (128, KT, 2), (0, None, 0)
            )
            tKsK, tKgK = cpasync.tma_partition(
                tma_atom_k,
                0,
                cute.make_layout(1),
                cute.group_modes(sK_view, 0, 3),
                cute.group_modes(gK_view, 0, 3),
            )
        else:
            sK_view = cute.make_tensor(
                sp + self.k_off,
                cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3),
                    0,
                    cute.make_layout(
                        (128, KT, self.k_stages),
                        stride=(1, 128, self.k_stage_bytes),
                    ),
                ),
            )
            gK_view = cute.local_tile(tma_k[None, None, hh, bb], (128, KT), (0, None))
            tKsK, tKgK = cpasync.tma_partition(
                tma_atom_k,
                0,
                cute.make_layout(1),
                cute.group_modes(sK_view, 0, 2),
                cute.group_modes(gK_view, 0, 2),
            )

        sV_view = cute.make_tensor(
            sp + self.v_off,
            cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout(
                    (128, KT, self.v_stages),
                    stride=(1, 128, V_STAGE_BYTES),
                ),
            ),
        )
        gV_view = cute.local_tile(tma_v[None, None, hh, bb], (128, KT), (0, None))
        tVsV, tVgV = cpasync.tma_partition(
            tma_atom_v,
            0,
            cute.make_layout(1),
            cute.group_modes(sV_view, 0, 2),
            cute.group_modes(gV_view, 0, 2),
        )

        k_bar_ptr = cute.recast_ptr(sp + self.k_bar_off, dtype=Int64)
        v_bar_ptr = cute.recast_ptr(sp + self.v_bar_off, dtype=Int64)

        # Initialize mbarriers and prefetch initial K and V stages.
        if tidx == Int32(0):
            for st in cutlass.range_constexpr(self.k_stages):
                cute.arch.mbarrier_init(sptr(Int64, k_bar_base + Int32(st * 8)), 1)
            for st in cutlass.range_constexpr(self.v_stages):
                cute.arch.mbarrier_init(sptr(Int64, v_bar_base + Int32(st * 8)), 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if warp == Int32(0):
            for st in cutlass.range_constexpr(self.k_stages):
                if cutlass.const_expr(st < self.num_total_tiles):
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            sptr(Int64, k_bar_base + Int32(st * 8)),
                            self.k_stage_bytes,
                        )
                    cute.copy(
                        tma_atom_k,
                        tKgK[(None, Int32(st))],
                        tKsK[(None, st)],
                        tma_bar_ptr=k_bar_ptr + st,
                    )
            for st in cutlass.range_constexpr(self.v_stages):
                if cutlass.const_expr(st < self.num_total_tiles):
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            sptr(Int64, v_bar_base + Int32(st * 8)),
                            V_STAGE_BYTES,
                        )
                    cute.copy(
                        tma_atom_v,
                        tVgV[(None, Int32(st))],
                        tVsV[(None, st)],
                        tma_bar_ptr=v_bar_ptr + st,
                    )

        # Load Q fragments once into registers while K[0]/V[0] stream in.
        # Both QK8 (4 k-steps x 32B) and QK16 (8 k-steps x 32B) share the exact
        # same byte layout per 32-byte k-step.
        qk_k_steps = 8 if self.is_bf16_qk else 4
        q_frags = cute.make_rmem_tensor(cute.make_layout(qk_k_steps * 4), Int32)
        q_base_ptr = Int64(q.iterator.toint())
        q_row_stride_bytes = Int64(self.num_heads * HEAD_DIM * self.k_elem_bytes)
        q_batch_stride_bytes = Int64(self.seq_len_q) * q_row_stride_bytes
        q_head_off_bytes = Int64(hh) * Int64(HEAD_DIM * self.k_elem_bytes)
        q_row0 = qt * Int32(QT) + warp * Int32(16) + g
        q_row1 = q_row0 + Int32(8)
        q_row0_valid = q_row0 < Int32(self.seq_len_q)
        q_row1_valid = q_row1 < Int32(self.seq_len_q)
        q_addr0 = (
            q_base_ptr
            + Int64(bb) * q_batch_stride_bytes
            + Int64(q_row0) * q_row_stride_bytes
            + q_head_off_bytes
        )
        q_addr1 = (
            q_base_ptr
            + Int64(bb) * q_batch_stride_bytes
            + Int64(q_row1) * q_row_stride_bytes
            + q_head_off_bytes
        )
        for ks in cutlass.range_constexpr(qk_k_steps):
            c_lo = Int64(ks * 32) + Int64(qlane * 4)
            c_hi = c_lo + Int64(16)
            a0 = Int32(0)
            a2 = Int32(0)
            if q_row0_valid:
                a0 = cutlass.inttoptr(q_addr0 + c_lo, mem_space=1, dtype=Int32).load(
                    is_invariant=True
                )
                a2 = cutlass.inttoptr(q_addr0 + c_hi, mem_space=1, dtype=Int32).load(
                    is_invariant=True
                )
            a1 = Int32(0)
            a3 = Int32(0)
            if q_row1_valid:
                a1 = cutlass.inttoptr(q_addr1 + c_lo, mem_space=1, dtype=Int32).load(
                    is_invariant=True
                )
                a3 = cutlass.inttoptr(q_addr1 + c_hi, mem_space=1, dtype=Int32).load(
                    is_invariant=True
                )
            q_frags[ks * 4 + 0] = a0
            q_frags[ks * 4 + 1] = a1
            q_frags[ks * 4 + 2] = a2
            q_frags[ks * 4 + 3] = a3

        # Resolve per-CTA score scale in log2 units (every query row in a
        # 128-row CTA shares the same QK8 Q-block index ``qt``).
        if cutlass.const_expr(isinstance(softmax_scale, cute.Tensor)):
            scale_log2 = Float32(softmax_scale[Int32(0)]) * Float32(LOG2E)
        else:
            scale_log2 = Float32(softmax_scale)

        row_scale = scale_log2
        if cutlass.const_expr(self.is_qk8):
            q_slot = bb * num_q_tiles + qt
            row_scale = row_scale * Float32(vc_q_scale[(hh, q_slot)])

        k_scale_base = bb * Int32(self.num_total_tiles)

        # Precompute lane-invariant V row permutation inside a 32-key quarter
        # for zero-shuffle ldmatrix.m16n16.x2.trans.b8.
        v_k16 = lane & Int32(15)
        v_row_in_32 = (
            (lane & Int32(16))
            + ((v_k16 >> Int32(2)) << Int32(1))
            + (v_k16 & Int32(1))
            + (((v_k16 & Int32(3)) >> Int32(1)) << Int32(3))
        )
        v_swz_bits = (v_row_in_32 & Int32(7)) << Int32(4)

        # Output accumulators O[d_frag * 4 + 0..3] (16 N=8 tiles covering D=128)
        o_regs = cute.make_rmem_tensor(cute.make_layout(64), Float32)
        o_regs.fill(0.0)

        m0 = Float32(-math.inf)
        m1 = Float32(-math.inf)
        row_sum0 = Float32(0.0)
        row_sum1 = Float32(0.0)

        # Tile-mean running row sums for this lane's two slots (q and 4 + q)
        # inside the current 8-tile mean operand.
        ms0_lo = Float32(0.0)
        ms1_lo = Float32(0.0)
        ms0_hi = Float32(0.0)
        ms1_hi = Float32(0.0)

        # -------------------------------------------------------------------
        # Main K/V tile loop
        # -------------------------------------------------------------------
        for tile_idx in cutlass.range(0, self.num_total_tiles, unroll=1):
            ks_idx = tile_idx % Int32(self.k_stages)
            kp = (tile_idx // Int32(self.k_stages)) & Int32(1)
            vs_idx = tile_idx % Int32(self.v_stages)
            vp = (tile_idx // Int32(self.v_stages)) & Int32(1)

            # 1. Wait for K[tile_idx] and compute S = Q @ K[tile_idx]^T
            mbar_wait(k_bar_base + ks_idx * Int32(8), kp)
            sK_stage = sK_base + ks_idx * Int32(self.k_stage_bytes)

            s_f32 = cute.make_rmem_tensor(cute.make_layout(64), Float32)
            if cutlass.const_expr(self.is_int8_qk):
                s_i32 = cute.make_rmem_tensor(cute.make_layout(64), Int32)
                s_i32.fill(0)
                for ks in cutlass.range_constexpr(4):
                    a0 = q_frags[ks * 4 + 0]
                    a1 = q_frags[ks * 4 + 1]
                    a2 = q_frags[ks * 4 + 2]
                    a3 = q_frags[ks * 4 + 3]
                    col = (Int32(ks * 32) + ((m_ld & Int32(1)) << Int32(4))) ^ (
                        r_ld << Int32(4)
                    )
                    for k_pair in cutlass.range_constexpr(8):
                        row = (
                            Int32(k_pair * 16) + ((m_ld >> Int32(1)) << Int32(3)) + r_ld
                        )
                        b0_lo, b0_hi, b1_lo, b1_hi = ptx_ldmatrix_x4_b16(
                            sK_stage + row * Int32(128) + col
                        )
                        n0 = k_pair * 8
                        d0, d1, d2, d3 = ptx_mma_int8_m16n8k32(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0_lo,
                            b0_hi,
                            s_i32[n0 + 0],
                            s_i32[n0 + 1],
                            s_i32[n0 + 2],
                            s_i32[n0 + 3],
                        )
                        s_i32[n0 + 0] = d0
                        s_i32[n0 + 1] = d1
                        s_i32[n0 + 2] = d2
                        s_i32[n0 + 3] = d3
                        n1 = n0 + 4
                        d4, d5, d6, d7 = ptx_mma_int8_m16n8k32(
                            a0,
                            a1,
                            a2,
                            a3,
                            b1_lo,
                            b1_hi,
                            s_i32[n1 + 0],
                            s_i32[n1 + 1],
                            s_i32[n1 + 2],
                            s_i32[n1 + 3],
                        )
                        s_i32[n1 + 0] = d4
                        s_i32[n1 + 1] = d5
                        s_i32[n1 + 2] = d6
                        s_i32[n1 + 3] = d7
                for idx in cutlass.range(64, unroll_full=True):
                    s_f32[idx] = Float32(s_i32[idx])
            elif cutlass.const_expr(self.is_bf16_qk):
                s_f32.fill(0.0)
                for ks in cutlass.range_constexpr(8):
                    a0 = q_frags[ks * 4 + 0]
                    a1 = q_frags[ks * 4 + 1]
                    a2 = q_frags[ks * 4 + 2]
                    a3 = q_frags[ks * 4 + 3]
                    col_half = ks >> 2
                    col_base = (ks & 3) * 32
                    half_off = Int32(col_half * 16384)
                    col = (Int32(col_base) + ((m_ld & Int32(1)) << Int32(4))) ^ (
                        r_ld << Int32(4)
                    )
                    for k_pair in cutlass.range_constexpr(8):
                        row = (
                            Int32(k_pair * 16) + ((m_ld >> Int32(1)) << Int32(3)) + r_ld
                        )
                        b0_lo, b0_hi, b1_lo, b1_hi = ptx_ldmatrix_x4_b16(
                            sK_stage + half_off + row * Int32(128) + col
                        )
                        n0 = k_pair * 8
                        d0, d1, d2, d3 = ptx_mma_bf16_m16n8k16(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0_lo,
                            b0_hi,
                            s_f32[n0 + 0],
                            s_f32[n0 + 1],
                            s_f32[n0 + 2],
                            s_f32[n0 + 3],
                        )
                        s_f32[n0 + 0] = d0
                        s_f32[n0 + 1] = d1
                        s_f32[n0 + 2] = d2
                        s_f32[n0 + 3] = d3
                        n1 = n0 + 4
                        d4, d5, d6, d7 = ptx_mma_bf16_m16n8k16(
                            a0,
                            a1,
                            a2,
                            a3,
                            b1_lo,
                            b1_hi,
                            s_f32[n1 + 0],
                            s_f32[n1 + 1],
                            s_f32[n1 + 2],
                            s_f32[n1 + 3],
                        )
                        s_f32[n1 + 0] = d4
                        s_f32[n1 + 1] = d5
                        s_f32[n1 + 2] = d6
                        s_f32[n1 + 3] = d7
            else:
                # E4M3 QK
                s_f32.fill(0.0)
                for ks in cutlass.range_constexpr(4):
                    a0 = q_frags[ks * 4 + 0]
                    a1 = q_frags[ks * 4 + 1]
                    a2 = q_frags[ks * 4 + 2]
                    a3 = q_frags[ks * 4 + 3]
                    col = (Int32(ks * 32) + ((m_ld & Int32(1)) << Int32(4))) ^ (
                        r_ld << Int32(4)
                    )
                    for k_pair in cutlass.range_constexpr(8):
                        row = (
                            Int32(k_pair * 16) + ((m_ld >> Int32(1)) << Int32(3)) + r_ld
                        )
                        b0_lo, b0_hi, b1_lo, b1_hi = ptx_ldmatrix_x4_b16(
                            sK_stage + row * Int32(128) + col
                        )
                        n0 = k_pair * 8
                        d0, d1, d2, d3 = ptx_mma_e4m3_m16n8k32(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0_lo,
                            b0_hi,
                            s_f32[n0 + 0],
                            s_f32[n0 + 1],
                            s_f32[n0 + 2],
                            s_f32[n0 + 3],
                        )
                        s_f32[n0 + 0] = d0
                        s_f32[n0 + 1] = d1
                        s_f32[n0 + 2] = d2
                        s_f32[n0 + 3] = d3
                        n1 = n0 + 4
                        d4, d5, d6, d7 = ptx_mma_e4m3_m16n8k32(
                            a0,
                            a1,
                            a2,
                            a3,
                            b1_lo,
                            b1_hi,
                            s_f32[n1 + 0],
                            s_f32[n1 + 1],
                            s_f32[n1 + 2],
                            s_f32[n1 + 3],
                        )
                        s_f32[n1 + 0] = d4
                        s_f32[n1 + 1] = d5
                        s_f32[n1 + 2] = d6
                        s_f32[n1 + 3] = d7

            # 2. Release sK[ks_idx] and prefetch K[tile_idx + k_stages]
            cute.arch.sync_threads()
            next_k = tile_idx + Int32(self.k_stages)
            if next_k < Int32(self.num_total_tiles):
                if warp == Int32(0):
                    cute.arch.fence_proxy("async.shared", space="cta")
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            sptr(Int64, k_bar_base + ks_idx * Int32(8)),
                            self.k_stage_bytes,
                        )
                    cute.copy(
                        tma_atom_k,
                        tKgK[(None, next_k)],
                        tKsK[(None, ks_idx)],
                        tma_bar_ptr=k_bar_ptr + ks_idx,
                    )

            # 3. Mask out-of-bounds keys on the partial last K/V tile
            if cutlass.const_expr(self.has_tail):
                if tile_idx == Int32(self.num_total_tiles - 1):
                    for nt in cutlass.range_constexpr(16):
                        k_even = Int32(nt * 8) + (qlane << Int32(1))
                        if k_even >= Int32(self.tail_len):
                            s_f32[nt * 4 + 0] = Float32(-math.inf)
                            s_f32[nt * 4 + 2] = Float32(-math.inf)
                        if k_even + Int32(1) >= Int32(self.tail_len):
                            s_f32[nt * 4 + 1] = Float32(-math.inf)
                            s_f32[nt * 4 + 3] = Float32(-math.inf)

            # 4. Online softmax max & rescaling in log2 units
            tile_scale = row_scale
            if cutlass.const_expr(self.is_qk8):
                tile_scale = row_scale * Float32(
                    vc_k_scale[(hh, k_scale_base + tile_idx)]
                )

            lm0 = cute.arch.fmax(s_f32[0], s_f32[1])
            lm1 = cute.arch.fmax(s_f32[2], s_f32[3])
            for nt in cutlass.range_constexpr(1, 16):
                lm0 = cute.arch.fmax(
                    lm0, cute.arch.fmax(s_f32[nt * 4 + 0], s_f32[nt * 4 + 1])
                )
                lm1 = cute.arch.fmax(
                    lm1, cute.arch.fmax(s_f32[nt * 4 + 2], s_f32[nt * 4 + 3])
                )
            tm0 = quad_max(lm0) * tile_scale
            tm1 = quad_max(lm1) * tile_scale

            if tile_idx == Int32(0):
                m0 = tm0
                m1 = tm1
            else:
                new_m0 = cute.arch.fmax(m0, tm0)
                new_m1 = cute.arch.fmax(m1, tm1)
                acc_scale0 = cute.math.exp2(m0 - new_m0, fastmath=True)
                acc_scale1 = cute.math.exp2(m1 - new_m1, fastmath=True)
                for df in cutlass.range_constexpr(16):
                    o_regs[df * 4 + 0] = o_regs[df * 4 + 0] * acc_scale0
                    o_regs[df * 4 + 1] = o_regs[df * 4 + 1] * acc_scale0
                    o_regs[df * 4 + 2] = o_regs[df * 4 + 2] * acc_scale1
                    o_regs[df * 4 + 3] = o_regs[df * 4 + 3] * acc_scale1
                row_sum0 = row_sum0 * acc_scale0
                row_sum1 = row_sum1 * acc_scale1
                if cutlass.const_expr(self.demean):
                    ms0_lo = ms0_lo * acc_scale0
                    ms0_hi = ms0_hi * acc_scale0
                    ms1_lo = ms1_lo * acc_scale1
                    ms1_hi = ms1_hi * acc_scale1
                m0 = new_m0
                m1 = new_m1

            # 5. ExpCast-FP8 into register P fragments + quantized tile row sums
            code_scale = tile_scale * Float32(E4M3_CODES_PER_OCTAVE)
            code_bias0 = (Float32(0.0) - m0) * Float32(E4M3_CODES_PER_OCTAVE) + Float32(
                VC_EXPCAST_CODE_BIAS
            )
            code_bias1 = (Float32(0.0) - m1) * Float32(E4M3_CODES_PER_OCTAVE) + Float32(
                VC_EXPCAST_CODE_BIAS
            )

            p_regs = cute.make_rmem_tensor(cute.make_layout(16), Int32)
            s0_acc0 = Int32(0)
            s0_acc1 = Int32(0)
            s1_acc0 = Int32(0)
            s1_acc1 = Int32(0)

            for vf in cutlass.range_constexpr(4):
                for half in cutlass.range_constexpr(2):
                    nt0 = vf * 4 + half * 2
                    nt1 = nt0 + 1
                    is_init = (vf == 0) and (half == 0)

                    # Row g
                    c0, c1 = cute.arch.fma_packed_f32x2(
                        (s_f32[nt0 * 4 + 0], s_f32[nt0 * 4 + 1]),
                        (code_scale, code_scale),
                        (code_bias0, code_bias0),
                    )
                    c2, c3 = cute.arch.fma_packed_f32x2(
                        (s_f32[nt1 * 4 + 0], s_f32[nt1 * 4 + 1]),
                        (code_scale, code_scale),
                        (code_bias0, code_bias0),
                    )
                    w0, s0_acc0, s0_acc1 = expcast_e4m3_quad_relu(
                        c0, c1, c2, c3, s0_acc0, s0_acc1, is_init
                    )
                    p_regs[vf * 4 + half * 2 + 0] = w0

                    # Row g + 8
                    d0, d1 = cute.arch.fma_packed_f32x2(
                        (s_f32[nt0 * 4 + 2], s_f32[nt0 * 4 + 3]),
                        (code_scale, code_scale),
                        (code_bias1, code_bias1),
                    )
                    d2, d3 = cute.arch.fma_packed_f32x2(
                        (s_f32[nt1 * 4 + 2], s_f32[nt1 * 4 + 3]),
                        (code_scale, code_scale),
                        (code_bias1, code_bias1),
                    )
                    w1, s1_acc0, s1_acc1 = expcast_e4m3_quad_relu(
                        d0, d1, d2, d3, s1_acc0, s1_acc1, is_init
                    )
                    p_regs[vf * 4 + half * 2 + 1] = w1

            tile_sum0 = quad_sum(f16x2_sum2(s0_acc0, s0_acc1))
            tile_sum1 = quad_sum(f16x2_sum2(s1_acc0, s1_acc1))

            if cutlass.const_expr(self.repair_tiles > 0):
                # Repair tiles occupy [num_whole, num_whole + repair_tiles).
                # They contribute to O and stay out of the normalizing row sum.
                is_repair = (tile_idx >= Int32(self.num_whole)) & (
                    tile_idx < Int32(self.num_whole + self.repair_tiles)
                )
                if not is_repair:
                    row_sum0 = row_sum0 + tile_sum0
                    row_sum1 = row_sum1 + tile_sum1
            else:
                row_sum0 = row_sum0 + tile_sum0
                row_sum1 = row_sum1 + tile_sum1

            if cutlass.const_expr(self.demean):
                slot_in_8 = tile_idx & Int32(7)
                if slot_in_8 == qlane:
                    ms0_lo = tile_sum0
                    ms1_lo = tile_sum1
                if slot_in_8 == qlane + Int32(4):
                    ms0_hi = tile_sum0
                    ms1_hi = tile_sum1

            # 6. Wait for V[tile_idx] and compute O += P @ V[tile_idx]
            mbar_wait(v_bar_base + vs_idx * Int32(8), vp)
            sV_stage = sV_base + vs_idx * Int32(V_STAGE_BYTES)

            for vf in cutlass.range_constexpr(4):
                p0 = p_regs[vf * 4 + 0]
                p1 = p_regs[vf * 4 + 1]
                p2 = p_regs[vf * 4 + 2]
                p3 = p_regs[vf * 4 + 3]
                v_row_addr = sV_stage + (Int32(vf * 32) + v_row_in_32) * Int32(128)
                for d_pair in cutlass.range_constexpr(8):
                    v_col_swz = Int32(d_pair * 16) ^ v_swz_bits
                    v0, v1, v2, v3 = ptx_ldmatrix_m16n16_x2_trans_b8(
                        v_row_addr + v_col_swz
                    )
                    o0 = d_pair * 8
                    r0, r1, r2, r3 = ptx_mma_e4m3_m16n8k32(
                        p0,
                        p1,
                        p2,
                        p3,
                        v0,
                        v2,
                        o_regs[o0 + 0],
                        o_regs[o0 + 1],
                        o_regs[o0 + 2],
                        o_regs[o0 + 3],
                    )
                    o_regs[o0 + 0] = r0
                    o_regs[o0 + 1] = r1
                    o_regs[o0 + 2] = r2
                    o_regs[o0 + 3] = r3
                    o1 = o0 + 4
                    r4, r5, r6, r7 = ptx_mma_e4m3_m16n8k32(
                        p0,
                        p1,
                        p2,
                        p3,
                        v1,
                        v3,
                        o_regs[o1 + 0],
                        o_regs[o1 + 1],
                        o_regs[o1 + 2],
                        o_regs[o1 + 3],
                    )
                    o_regs[o1 + 0] = r4
                    o_regs[o1 + 1] = r5
                    o_regs[o1 + 2] = r6
                    o_regs[o1 + 3] = r7

            # 7. Release sV[vs_idx] and prefetch V[tile_idx + v_stages]
            cute.arch.sync_threads()
            next_v = tile_idx + Int32(self.v_stages)
            if next_v < Int32(self.num_total_tiles):
                if warp == Int32(0):
                    cute.arch.fence_proxy("async.shared", space="cta")
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            sptr(Int64, v_bar_base + vs_idx * Int32(8)),
                            V_STAGE_BYTES,
                        )
                    cute.copy(
                        tma_atom_v,
                        tVgV[(None, next_v)],
                        tVsV[(None, vs_idx)],
                        tma_bar_ptr=v_bar_ptr + vs_idx,
                    )

            # 8. Tile-mean restoration once every 8 tiles and at the final tile
            if cutlass.const_expr(self.demean):
                is_mean_step = ((tile_idx & Int32(7)) == Int32(7)) | (
                    tile_idx == Int32(self.num_total_tiles - 1)
                )
                if is_mean_step:
                    op_idx = tile_idx >> Int32(3)
                    mu_group = op_idx >> Int32(1)
                    mu_op = op_idx & Int32(1)
                    mu_base = (
                        Int64(vc_mu.iterator.toint())
                        + (
                            (Int64(bb) * Int64(self.num_heads) + Int64(hh))
                            * Int64(self.num_mu_groups)
                            + Int64(mu_group)
                        )
                        * Int64(2 * MU_OPERAND_BYTES)
                        + Int64(mu_op * MU_OPERAND_BYTES)
                    )
                    mu_vec = cutlass.inttoptr(
                        mu_base + Int64(tidx * 16), mem_space=1, dtype=Int32
                    ).load(count=4, alignment=16, is_invariant=True)
                    cutlass.inttoptr(
                        sMu_base + tidx * Int32(16), mem_space=3, dtype=Int32
                    ).store(mu_vec, alignment=16)
                    cute.arch.sync_threads()

                    ma0 = split_bf16_hi_lo_word(ms0_lo)
                    ma1 = split_bf16_hi_lo_word(ms1_lo)
                    ma2 = split_bf16_hi_lo_word(ms0_hi)
                    ma3 = split_bf16_hi_lo_word(ms1_hi)

                    mu_lane_off = (
                        ((m_ld >> Int32(1)) << Int32(8))
                        + ((m_ld & Int32(1)) << Int32(7))
                        + (r_ld << Int32(4))
                    )
                    for d_pair in cutlass.range_constexpr(8):
                        b0_lo, b0_hi, b1_lo, b1_hi = ptx_ldmatrix_x4_b16(
                            sMu_base + Int32(d_pair * 512) + mu_lane_off
                        )
                        o0 = d_pair * 8
                        r0, r1, r2, r3 = ptx_mma_bf16_m16n8k16(
                            ma0,
                            ma1,
                            ma2,
                            ma3,
                            b0_lo,
                            b0_hi,
                            o_regs[o0 + 0],
                            o_regs[o0 + 1],
                            o_regs[o0 + 2],
                            o_regs[o0 + 3],
                        )
                        o_regs[o0 + 0] = r0
                        o_regs[o0 + 1] = r1
                        o_regs[o0 + 2] = r2
                        o_regs[o0 + 3] = r3
                        o1 = o0 + 4
                        r4, r5, r6, r7 = ptx_mma_bf16_m16n8k16(
                            ma0,
                            ma1,
                            ma2,
                            ma3,
                            b1_lo,
                            b1_hi,
                            o_regs[o1 + 0],
                            o_regs[o1 + 1],
                            o_regs[o1 + 2],
                            o_regs[o1 + 3],
                        )
                        o_regs[o1 + 0] = r4
                        o_regs[o1 + 1] = r5
                        o_regs[o1 + 2] = r6
                        o_regs[o1 + 3] = r7

                    ms0_lo = Float32(0.0)
                    ms1_lo = Float32(0.0)
                    ms0_hi = Float32(0.0)
                    ms1_hi = Float32(0.0)
                    if tile_idx + Int32(1) < Int32(self.num_total_tiles):
                        cute.arch.sync_threads()

        # -------------------------------------------------------------------
        # Epilogue: O = (O / row_sum) * output_scale[b, h, d], staged via SMEM
        # -------------------------------------------------------------------
        cute.arch.sync_threads()

        inv_l0 = Float32(1.0) / row_sum0
        inv_l1 = Float32(1.0) / row_sum1
        ep_warp_base = smem_base + warp * Int32(16 * EP_ROW_STRIDE_BYTES)
        ep_row0 = ep_warp_base + g * Int32(EP_ROW_STRIDE_BYTES)
        ep_row1 = ep_warp_base + (g + Int32(8)) * Int32(EP_ROW_STRIDE_BYTES)

        for df in cutlass.range_constexpr(16):
            ch0 = Int32(df * 8) + (qlane << Int32(1))
            ch1 = ch0 + Int32(1)
            vs0 = Float32(output_scale[(bb, hh, ch0)])
            vs1 = Float32(output_scale[(bb, hh, ch1)])
            v00 = (o_regs[df * 4 + 0] * inv_l0) * vs0
            v01 = (o_regs[df * 4 + 1] * inv_l0) * vs1
            v10 = (o_regs[df * 4 + 2] * inv_l1) * vs0
            v11 = (o_regs[df * 4 + 3] * inv_l1) * vs1
            if cutlass.const_expr(self.out_is_bf16):
                w0 = pack_float2_to_bf16(v00, v01)
                w1 = pack_float2_to_bf16(v10, v11)
            else:
                w0 = pack_float2_to_fp16(v00, v01)
                w1 = pack_float2_to_fp16(v10, v11)
            col_byte = ch0 << Int32(1)
            cutlass.inttoptr(ep_row0 + col_byte, mem_space=3, dtype=Int32).store(
                w0, alignment=4
            )
            cutlass.inttoptr(ep_row1 + col_byte, mem_space=3, dtype=Int32).store(
                w1, alignment=4
            )

        cute.arch.sync_warp()

        # Coalesced 16-byte global stores (16 lanes x 16B = 256B = 1 row)
        out_base_ptr = Int64(out.iterator.toint())
        out_row_stride_bytes = Int64(self.num_heads * HEAD_DIM * 2)
        out_batch_stride_bytes = Int64(self.seq_len_q) * out_row_stride_bytes
        out_head_off_bytes = Int64(hh) * Int64(HEAD_DIM * 2)
        c16 = lane & Int32(15)
        half_lane = lane >> Int32(4)
        for it in cutlass.range_constexpr(8):
            r_in_warp = Int32(2 * it) + half_lane
            oq = qt * Int32(QT) + warp * Int32(16) + r_in_warp
            if oq < Int32(self.seq_len_q):
                vals = cutlass.inttoptr(
                    ep_warp_base
                    + r_in_warp * Int32(EP_ROW_STRIDE_BYTES)
                    + (c16 << Int32(4)),
                    mem_space=3,
                    dtype=Int32,
                ).load(count=4, alignment=16)
                dst = (
                    out_base_ptr
                    + Int64(bb) * out_batch_stride_bytes
                    + Int64(oq) * out_row_stride_bytes
                    + out_head_off_bytes
                    + Int64(c16 << Int32(4))
                )
                cutlass.inttoptr(dst, mem_space=1, dtype=Int32).store(
                    vals, alignment=16
                )

        if cutlass.const_expr(self.enable_pdl):
            prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)


# ---------------------------------------------------------------------------
# Validation and ContextCompileSpec adapter for SM120
# ---------------------------------------------------------------------------
def _validate_sm120_vc_spec(compile_spec: Any) -> str:
    """Validate a VC-Attention context compile spec for SM120 and return qk_kind."""
    if compile_spec.vc is None:
        raise ValueError("SM120 VC context compiler requires vc_config")
    if (
        compile_spec.mask_type != "dense"
        or compile_spec.packed_query
        or compile_spec.head_paired
        or compile_spec.num_qo_heads != compile_spec.num_kv_heads
    ):
        raise ValueError(
            "VC-Attention requires the dense contiguous query-paired context "
            "kernel with equal Q and K/V head counts"
        )
    if compile_spec.head_dim != HEAD_DIM or (
        compile_spec.head_dim_vo not in (None, HEAD_DIM)
    ):
        raise ValueError("VC-Attention requires head_dim 128")
    if compile_spec.v_dtype != torch.float8_e4m3fn or compile_spec.qk_dtype not in (
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.int8,
    ):
        raise ValueError("VC-Attention requires 16-bit or E4M3 Q/K and E4M3 V")
    if compile_spec.out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("VC-Attention requires a 16-bit output")
    return {
        torch.bfloat16: "bf16",
        torch.float8_e4m3fn: "e4m3",
        torch.int8: "int8",
    }[compile_spec.qk_dtype]


def compile_sm120_vc_context(compile_spec: Any):
    """Compile one SM120 VC-Attention specialization matching ``BatchPrefillTSWrapper``."""
    qk_kind = _validate_sm120_vc_spec(compile_spec)
    device_index = compile_spec.device_index
    max_q_len = compile_spec.max_q_len
    max_seq_len_k = compile_spec.max_seq_len_k
    num_heads = compile_spec.num_qo_heads
    vc_cfg = compile_spec.vc
    vc_qk8 = qk_kind in ("e4m3", "int8")

    qk_cutlass_dtype = context_cutlass_dtype(compile_spec.q_data_dtype)
    v_cutlass_dtype = context_cutlass_dtype(compile_spec.v_dtype)
    out_cutlass_dtype = context_cutlass_dtype(compile_spec.out_dtype)

    kernel = Sm120VcAttentionKernel(
        qk_kind=qk_kind,
        out_is_bf16=compile_spec.out_dtype == torch.bfloat16,
        demean=vc_cfg.demean,
        repair_tiles=vc_cfg.repair_tiles,
        num_heads=num_heads,
        seq_len_q=max_q_len,
        seq_len_kv=max_seq_len_k,
        enable_pdl=compile_spec.enable_pdl,
    )

    @cute.jit
    def tensor_adapter(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        out_scale: cute.Tensor | None,
        lse: cute.Tensor | None,
        attention_sinks: cute.Tensor | None,
        softmax_scale: Float32 | cute.Tensor,
        output_scale: cute.Tensor,
        qo_indptr: cute.Tensor,
        kv_indptr: cute.Tensor,
        q_scales: cute.Tensor | None,
        k_scales: cute.Tensor | None,
        v_scales: cute.Tensor | None,
        variable_window_token_starts: cute.Tensor,
        variable_window_token_ends: cute.Tensor,
        variable_window_cta_starts: cute.Tensor,
        vc_mu: cute.Tensor | None,
        vc_q_scale: cute.Tensor | None,
        vc_k_scale: cute.Tensor | None,
        sage_scales: cute.Tensor | None,
        stream: cuda_drv.CUstream,
        max_q_len_rt: Int32,
        runtime_max_seq_len_k: Int32,
    ) -> None:
        _ = (
            out_scale,
            lse,
            attention_sinks,
            qo_indptr,
            kv_indptr,
            q_scales,
            k_scales,
            v_scales,
            variable_window_token_starts,
            variable_window_token_ends,
            variable_window_cta_starts,
            sage_scales,
            max_q_len_rt,
            runtime_max_seq_len_k,
        )
        kernel(
            q,
            k,
            v,
            out,
            softmax_scale,
            output_scale,
            vc_mu,
            vc_q_scale,
            vc_k_scale,
            stream,
        )

    def fake_compact(dtype, shape, assumed_align):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=assumed_align,
        )

    batch_size = cute.sym_int()
    kv_rows = fixed_kv_rows(max_seq_len_k, vc_cfg)
    q_shape = (batch_size, max_q_len, num_heads, HEAD_DIM)
    kv_shape = (batch_size, kv_rows, num_heads, HEAD_DIM)

    q_fake = fake_compact(qk_cutlass_dtype, q_shape, 16)
    k_fake = fake_compact(qk_cutlass_dtype, kv_shape, 16)
    v_fake = make_context_value_fake(v_cutlass_dtype, kv_shape)
    out_fake = fake_compact(out_cutlass_dtype, q_shape, 16)
    scale_fake = fake_scale(compile_spec.scale_types[0])
    output_scale_fake = fake_compact(Float32, (batch_size, num_heads, HEAD_DIM), 64)
    dummy_i32 = fake_compact(Int32, (1,), 4)

    vc_shapes = vc_scale_shapes(
        vc_cfg,
        batch_size=batch_size,
        seq_len_kv=max_seq_len_k,
        num_kv_heads=num_heads,
        head_dim=HEAD_DIM,
        seq_len_q=max_q_len,
        num_qo_heads=num_heads,
        qk_quant=vc_qk8,
    )
    vc_mu_fake = (
        fake_compact(BFloat16, vc_shapes["tile_means"], 16) if vc_cfg.demean else None
    )
    vc_q_scale_fake = (
        fake_compact(Float32, (num_heads, batch_size * vc_shapes["q_scale"][2]), 16)
        if vc_qk8
        else None
    )
    vc_k_scale_fake = (
        fake_compact(Float32, (num_heads, batch_size * vc_shapes["k_scale"][2]), 16)
        if vc_qk8
        else None
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device_index):
        compiled = build_and_load_attention_kernel(
            "vc_sm120",
            qk_kind,
            compile_spec,
            COMPILE_OPTIONS,
            lambda: cute.compile(
                tensor_adapter,
                q_fake,
                k_fake,
                v_fake,
                out_fake,
                None,
                None,
                None,
                scale_fake,
                output_scale_fake,
                dummy_i32,
                dummy_i32,
                None,
                None,
                None,
                dummy_i32,
                dummy_i32,
                dummy_i32,
                vc_mu_fake,
                vc_q_scale_fake,
                vc_k_scale_fake,
                None,
                stream_fake,
                Int32(0),
                Int32(0),
                options=COMPILE_OPTIONS,
            ),
        )

    policy = (
        ("scheduler", "nonpersistent"),
        ("pairing", "query"),
        ("uniform_packed_lengths", False),
        ("causal_single_kv_tile", False),
        ("packed_dense_k_mask", False),
        ("vc_attention", True),
        ("cluster_ctas", 1),
    )
    return compiled, policy


__all__ = ["Sm120VcAttentionKernel", "compile_sm120_vc_context"]
