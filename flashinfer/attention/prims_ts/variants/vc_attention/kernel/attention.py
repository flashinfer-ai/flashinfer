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

"""VC-Attention dense fixed-length context kernels for SM90 and SM120."""

import math
from typing import Any

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass.cute.nvgpu import cpasync
from cutlass.experimental import primitives as prims

from ....common.hardware import get_max_active_clusters
from ....common.scales import fake_scale
from ....compile_cache import build_and_load_attention_kernel
from ...context.geometry import context_cutlass_dtype, make_context_value_fake
from ...context.kernel.device.expcast import (
    E4M3_CODES_PER_OCTAVE,
    VC_EXPCAST_CODE_BIAS,
    ceil_eighth,
    e4m3x4_rowsum_f32,
    f32x2_fma_clamp128,
    f32x2_shift_fma_clamp128,
    split_bf16_hi_lo_word,
    tail_pair_mask,
)
from ...context.validation import fixed_kv_rows
from .. import vc_scale_shapes
from ..ops import (
    COMPILE_OPTIONS,
    EP_ROW_STRIDE_BYTES,
    HEAD_DIM,
    KT,
    LOG2E,
    MU_OPERAND_BYTES,
    QT,
    V_STAGE_BYTES,
    WARP_MMA_THREADS,
    WGMMA_O_ACC_BYTES,
    WGMMA_O_FLUSH_PERIOD,
    WGMMA_THREADS,
    SmemLayout,
    VcProblem,
    atom_add_smem_lane0,
    bar_arrive_64,
    bar_sync_64,
    dual_f32_group4_max,
    dual_i32_group4_max,
    ld_smem_f32x4,
    make_kv_tma_atoms,
    make_wgmma_desc,
    mbar_arrive,
    mbar_wait,
    mma_mean_l1_branch,
    ptx_ldmatrix,
    ptx_mma_sync,
    ptx_wgmma_rs,
    rescale_o_branch,
    st_smem_f32x4,
    store_epilogue_rows,
    transpose_v_tile_smem_128,
    wgmma_rs_pv_asm,
    wgmma_ss_ksteps_asm,
)


# ---------------------------------------------------------------------------
# SM90 Warp-Specialized WGMMA + TMA VC-Attention Kernel
# ---------------------------------------------------------------------------
# Above this |m|, -8*m + VC_EXPCAST_CODE_BIAS loses sub-code FP32 precision.
_LARGE_M_THRESHOLD = 65536.0


@cute.jit
def _pack_expcast_pairs(
    s_acc,
    rm0: Float32,
    rm1: Float32,
    new_m0: Float32,
    new_m1: Float32,
    tile_scale: Float32,
):
    """Pack 64 scores into two 16-word magic-128 bf16x2 ExpCast arrays."""
    code_scale = tile_scale * Float32(E4M3_CODES_PER_OCTAVE)
    y0 = cute.make_rmem_tensor((16,), Int32)
    y1 = cute.make_rmem_tensor((16,), Int32)
    large_m = cute.arch.vote_any_sync(
        (cute.arch.fmax(new_m0, Float32(0.0) - new_m0) > Float32(_LARGE_M_THRESHOLD))
        | (cute.arch.fmax(new_m1, Float32(0.0) - new_m1) > Float32(_LARGE_M_THRESHOLD))
    ) != Int32(0)
    if large_m:
        shift0 = (rm0 * tile_scale - new_m0) * Float32(E4M3_CODES_PER_OCTAVE) + Float32(
            VC_EXPCAST_CODE_BIAS
        )
        shift1 = (rm1 * tile_scale - new_m1) * Float32(E4M3_CODES_PER_OCTAVE) + Float32(
            VC_EXPCAST_CODE_BIAS
        )
        for nt in cutlass.range_constexpr(16):
            y0[nt] = f32x2_shift_fma_clamp128(
                Float32(s_acc[nt * 4 + 0]),
                Float32(s_acc[nt * 4 + 1]),
                rm0,
                code_scale,
                shift0,
            )
            y1[nt] = f32x2_shift_fma_clamp128(
                Float32(s_acc[nt * 4 + 2]),
                Float32(s_acc[nt * 4 + 3]),
                rm1,
                code_scale,
                shift1,
            )
    else:
        code_bias0 = (Float32(0.0) - new_m0) * Float32(E4M3_CODES_PER_OCTAVE) + Float32(
            VC_EXPCAST_CODE_BIAS
        )
        code_bias1 = (Float32(0.0) - new_m1) * Float32(E4M3_CODES_PER_OCTAVE) + Float32(
            VC_EXPCAST_CODE_BIAS
        )
        for nt in cutlass.range_constexpr(16):
            y0[nt] = f32x2_fma_clamp128(
                Float32(s_acc[nt * 4 + 0]),
                Float32(s_acc[nt * 4 + 1]),
                code_scale,
                code_bias0,
            )
            y1[nt] = f32x2_fma_clamp128(
                Float32(s_acc[nt * 4 + 2]),
                Float32(s_acc[nt * 4 + 3]),
                code_scale,
                code_bias1,
            )
    return [y0[nt] for nt in range(16)], [y1[nt] for nt in range(16)]


class VcWgmmaAttention:
    """Warp-specialized 3-WG WGMMA + TMA VC-Attention kernel for SM90."""

    def __init__(
        self,
        *,
        qk_kind: str,
        out_is_bf16: bool,
        demean: bool,
        repair_tokens: int,
        num_heads: int,
        seq_len_q: int,
        seq_len_kv: int,
        is_persistent: bool,
        max_active_clusters: int,
        enable_pdl: bool,
    ) -> None:
        self.cfg = VcProblem(
            qk_kind=qk_kind,
            out_is_bf16=out_is_bf16,
            demean=demean,
            repair_tokens=repair_tokens,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            is_persistent=is_persistent,
            max_active_clusters=max_active_clusters,
            enable_pdl=enable_pdl,
        )
        self.smem = SmemLayout.pack(
            [
                ("q", self.cfg.k_stage_bytes, 16),
                ("k", self.k_stages * self.cfg.k_stage_bytes, 16),
                ("v", self.v_stages * V_STAGE_BYTES, 16),
                ("vt", self.k_stages * V_STAGE_BYTES, 16),
                ("mu", self.mu_stages * MU_OPERAND_BYTES, 16),
                ("o_acc", WGMMA_O_ACC_BYTES if self.use_o_acc else 0, 16),
                ("m_acc", 256 * 8 if self.use_o_acc else 0, 8),
                ("q_bar", 8, 8),
                ("q_empty", 8, 8),
                ("k_full", self.k_stages * 8, 8),
                ("k_empty", self.k_stages * 8, 8),
                ("v_full", self.v_stages * 8, 8),
                ("vt_full", self.k_stages * 8, 8),
                ("vt_empty", self.k_stages * 8, 8),
                ("mu_full", self.mu_stages * 8, 8),
                ("mu_empty", self.mu_stages * 8, 8),
                ("ones", 256, 16),
            ],
            min_bytes=QT * EP_ROW_STRIDE_BYTES,
        )

    @property
    def loop_unroll(self) -> int:
        return 2 if self.cfg.num_total_tiles > 32 else 1

    @property
    def use_o_acc(self) -> bool:
        return self.cfg.num_total_tiles > max(32, WGMMA_O_FLUSH_PERIOD + 1)

    @property
    def k_stages(self) -> int:
        if not self.cfg.is_bf16_qk and not self.use_o_acc:
            return 4
        if self.cfg.is_bf16_qk and self.use_o_acc:
            return 2
        return 3

    @property
    def v_stages(self) -> int:
        return 1 if (self.cfg.is_bf16_qk and self.use_o_acc) else 2

    @property
    def mu_stages(self) -> int:
        return 2 if self.cfg.demean else 0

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
        kv_rows = Int32(self.cfg.kv_rows)
        q_rows = Int32(self.cfg.seq_len_q)
        num_heads = Int32(self.cfg.num_heads)

        q_byte_ptr = cute.recast_ptr(q.iterator, dtype=Uint8)
        if cutlass.const_expr(self.cfg.is_bf16_qk):
            q_row_stride = Int64(self.cfg.num_heads * HEAD_DIM * 2)
            q_batch_stride = Int64(self.cfg.seq_len_q) * q_row_stride
            lay_q = cute.make_layout(
                (128, q_rows, 2, num_heads, batch_size),
                stride=(1, q_row_stride, 128, HEAD_DIM * 2, q_batch_stride),
            )
            smem_q_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((128, QT, 2), stride=(1, 128, 16384)),
            )
            tma_atom_q, tma_q = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                cute.make_tensor(q_byte_ptr, lay_q),
                smem_q_layout,
                (128, QT, 2),
            )
        else:
            q_row_stride = Int64(self.cfg.num_heads * HEAD_DIM)
            q_batch_stride = Int64(self.cfg.seq_len_q) * q_row_stride
            lay_q = cute.make_layout(
                (128, q_rows, num_heads, batch_size),
                stride=(1, q_row_stride, HEAD_DIM, q_batch_stride),
            )
            smem_q_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((128, QT), stride=(1, 128)),
            )
            tma_atom_q, tma_q = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                cute.make_tensor(q_byte_ptr, lay_q),
                smem_q_layout,
                (128, QT),
            )

        tma_atom_k, tma_k, tma_atom_v, tma_v = make_kv_tma_atoms(
            k,
            v,
            is_bf16_qk=self.cfg.is_bf16_qk,
            kv_rows=kv_rows,
            num_heads=num_heads,
            batch_size=batch_size,
        )

        if cutlass.const_expr(isinstance(softmax_scale, cute.Tensor)):
            scale_arg = softmax_scale
        else:
            scale_arg = Float32(softmax_scale) * Float32(LOG2E)

        total_tiles = Int32(self.cfg.num_q_tiles * self.cfg.num_heads) * Int32(
            batch_size
        )
        if cutlass.const_expr(self.cfg.is_persistent):
            grid_ctas = cute.math.min(total_tiles, Int32(self.cfg.max_active_clusters))
        else:
            grid_ctas = total_tiles

        self.kernel(
            out,
            scale_arg,
            output_scale,
            vc_mu,
            vc_q_scale,
            vc_k_scale,
            tma_atom_q,
            tma_q,
            tma_atom_k,
            tma_k,
            tma_atom_v,
            tma_v,
            total_tiles,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[WGMMA_THREADS, 1, 1],
            smem=self.smem.total_bytes,
            stream=stream,
            use_pdl=self.cfg.enable_pdl,
        )

    @cute.jit
    def _issue_qk(self, s_acc, desc_q0: Int64, desc_q1: Int64, sK_stage: Int32) -> None:
        qk_k_steps = 8 if self.cfg.is_bf16_qk else 4
        desc_k0 = make_wgmma_desc(sK_stage, 16, 1024, 1)
        desc_k1 = make_wgmma_desc(sK_stage + Int32(16384), 16, 1024, 1)
        da_list = [
            desc_q0 + Int64(ks * 2) if ks < 4 else desc_q1 + Int64((ks - 4) * 2)
            for ks in range(qk_k_steps)
        ]
        db_list = [
            desc_k0 + Int64(ks * 2) if ks < 4 else desc_k1 + Int64((ks - 4) * 2)
            for ks in range(qk_k_steps)
        ]
        acc_dtype = Int32 if self.cfg.is_int8_qk else Float32
        res = wgmma_ss_ksteps_asm(
            [s_acc[i] for i in range(64)],
            da_list,
            db_list,
            acc_dtype=acc_dtype,
            kind=self.cfg.qk_kind,
        )
        for i in cutlass.range_constexpr(64):
            s_acc[i] = res[i]

    @cute.jit
    def _issue_pv(
        self,
        o_regs,
        p_regs,
        sVt_stage: Int32,
        desc_ones: Int64,
        is_first_pv: cutlass.Constexpr[bool],
    ) -> tuple[Float32, Float32]:
        desc_vt = make_wgmma_desc(sVt_stage, 16, 1024, 1)
        db_list = [desc_vt + Int64(vf * 2) for vf in range(4)]
        res, rsum0, rsum1 = wgmma_rs_pv_asm(
            [o_regs[i] for i in range(64)],
            [p_regs[i] for i in range(16)],
            db_list,
            desc_ones,
            init_zero=is_first_pv,
        )
        for i in cutlass.range_constexpr(64):
            o_regs[i] = res[i]
        return rsum0, rsum1

    @cute.jit
    def _softmax_stage1(
        self,
        s_acc,
        m0: Float32,
        m1: Float32,
        tile_scale: Float32,
        qlane: Int32,
        is_first: cutlass.Constexpr[bool],
        mask_len: cutlass.Constexpr[int],
    ):
        """Compute row max and clamped bf16x2 codes y0[16], y1[16] without touching p_regs."""
        if cutlass.const_expr(self.cfg.is_int8_qk):
            if cutlass.const_expr(mask_len > 0):
                for nt in cutlass.range_constexpr(16):
                    k_even = Int32(nt * 8) + (qlane << Int32(1))
                    if k_even >= Int32(mask_len):
                        s_acc[nt * 4 + 0] = Int32(-2147483648)
                        s_acc[nt * 4 + 2] = Int32(-2147483648)
                    if k_even + Int32(1) >= Int32(mask_len):
                        s_acc[nt * 4 + 1] = Int32(-2147483648)
                        s_acc[nt * 4 + 3] = Int32(-2147483648)

            row0 = [s_acc[nt * 4 + c] for nt in range(16) for c in (0, 1)]
            row1 = [s_acc[nt * 4 + c] for nt in range(16) for c in (2, 3)]
            # 3-way max tree lets ptxas emit 3-input VIMNMX3 on SM90 (16 ops/row).
            t0 = [max(max(row0[i], row0[i + 1]), row0[i + 2]) for i in range(0, 30, 3)]
            t0 = t0 + [row0[30], row0[31]]
            u0 = [max(max(t0[i], t0[i + 1]), t0[i + 2]) for i in range(0, 12, 3)]
            lm0_i = max(max(max(u0[0], u0[1]), u0[2]), u0[3])
            t1 = [max(max(row1[i], row1[i + 1]), row1[i + 2]) for i in range(0, 30, 3)]
            t1 = t1 + [row1[30], row1[31]]
            u1 = [max(max(t1[i], t1[i + 1]), t1[i + 2]) for i in range(0, 12, 3)]
            lm1_i = max(max(max(u1[0], u1[1]), u1[2]), u1[3])
            rm0_i, rm1_i = dual_i32_group4_max(lm0_i, lm1_i)
            tm0 = ceil_eighth(Float32(rm0_i) * tile_scale)
            tm1 = ceil_eighth(Float32(rm1_i) * tile_scale)
            if cutlass.const_expr(is_first):
                new_m0 = tm0
                new_m1 = tm1
            else:
                new_m0 = cute.arch.fmax(m0, tm0)
                new_m1 = cute.arch.fmax(m1, tm1)

            y0, y1 = _pack_expcast_pairs(
                s_acc, Float32(rm0_i), Float32(rm1_i), new_m0, new_m1, tile_scale
            )
            if cutlass.const_expr(mask_len > 0):
                tm = [
                    tail_pair_mask(Int32(nt * 8) + (qlane << Int32(1)), Int32(mask_len))
                    for nt in range(16)
                ]
                y0 = [y0[nt] & tm[nt] for nt in range(16)]
                y1 = [y1[nt] & tm[nt] for nt in range(16)]
            return y0, y1, new_m0, new_m1
        else:
            if cutlass.const_expr(mask_len > 0):
                for nt in cutlass.range_constexpr(16):
                    k_even = Int32(nt * 8) + (qlane << Int32(1))
                    if k_even >= Int32(mask_len):
                        s_acc[nt * 4 + 0] = Float32(-math.inf)
                        s_acc[nt * 4 + 2] = Float32(-math.inf)
                    if k_even + Int32(1) >= Int32(mask_len):
                        s_acc[nt * 4 + 1] = Float32(-math.inf)
                        s_acc[nt * 4 + 3] = Float32(-math.inf)

            r0 = [
                cute.arch.fmax(
                    cute.arch.fmax(s_acc[b * 16 + 0], s_acc[b * 16 + 1]),
                    cute.arch.fmax(s_acc[b * 16 + 4], s_acc[b * 16 + 5]),
                )
                for b in range(4)
            ]
            r0_b = [
                cute.arch.fmax(
                    cute.arch.fmax(s_acc[b * 16 + 8], s_acc[b * 16 + 9]),
                    cute.arch.fmax(s_acc[b * 16 + 12], s_acc[b * 16 + 13]),
                )
                for b in range(4)
            ]
            lm0 = cute.arch.fmax(
                cute.arch.fmax(
                    cute.arch.fmax(r0[0], r0_b[0]), cute.arch.fmax(r0[1], r0_b[1])
                ),
                cute.arch.fmax(
                    cute.arch.fmax(r0[2], r0_b[2]), cute.arch.fmax(r0[3], r0_b[3])
                ),
            )
            r1 = [
                cute.arch.fmax(
                    cute.arch.fmax(s_acc[b * 16 + 2], s_acc[b * 16 + 3]),
                    cute.arch.fmax(s_acc[b * 16 + 6], s_acc[b * 16 + 7]),
                )
                for b in range(4)
            ]
            r1_b = [
                cute.arch.fmax(
                    cute.arch.fmax(s_acc[b * 16 + 10], s_acc[b * 16 + 11]),
                    cute.arch.fmax(s_acc[b * 16 + 14], s_acc[b * 16 + 15]),
                )
                for b in range(4)
            ]
            lm1 = cute.arch.fmax(
                cute.arch.fmax(
                    cute.arch.fmax(r1[0], r1_b[0]), cute.arch.fmax(r1[1], r1_b[1])
                ),
                cute.arch.fmax(
                    cute.arch.fmax(r1[2], r1_b[2]), cute.arch.fmax(r1[3], r1_b[3])
                ),
            )
            rm0, rm1 = dual_f32_group4_max(lm0, lm1)
            tm0 = ceil_eighth(rm0 * tile_scale)
            tm1 = ceil_eighth(rm1 * tile_scale)
            if cutlass.const_expr(is_first):
                new_m0 = tm0
                new_m1 = tm1
            else:
                new_m0 = cute.arch.fmax(m0, tm0)
                new_m1 = cute.arch.fmax(m1, tm1)

            y0, y1 = _pack_expcast_pairs(s_acc, rm0, rm1, new_m0, new_m1, tile_scale)
            if cutlass.const_expr(mask_len > 0):
                tm = [
                    tail_pair_mask(Int32(nt * 8) + (qlane << Int32(1)), Int32(mask_len))
                    for nt in range(16)
                ]
                y0 = [y0[nt] & tm[nt] for nt in range(16)]
                y1 = [y1[nt] & tm[nt] for nt in range(16)]
            return y0, y1, new_m0, new_m1

    @cute.jit
    def _softmax_expcast(
        self,
        s_acc,
        p_out,
        m0: Float32,
        m1: Float32,
        tile_scale: Float32,
        qlane: Int32,
        is_first: cutlass.Constexpr[bool],
        mask_len: cutlass.Constexpr[int],
    ) -> tuple[Float32, Float32]:
        y0, y1, new_m0, new_m1 = self._softmax_stage1(
            s_acc, m0, m1, tile_scale, qlane, is_first, mask_len
        )
        for vf in cutlass.range_constexpr(4):
            for half in cutlass.range_constexpr(2):
                nt0 = vf * 4 + half * 2
                nt1 = nt0 + 1
                p_out[vf * 4 + half * 2 + 0] = cute.arch.prmt(
                    y0[nt0], y0[nt1], Int32(0x6420)
                )
                p_out[vf * 4 + half * 2 + 1] = cute.arch.prmt(
                    y1[nt0], y1[nt1], Int32(0x6420)
                )
        return new_m0, new_m1

    @cute.jit
    def _load_mu_tile(
        self,
        vc_mu: cute.Tensor,
        smem_base: Int32,
        t: Int32,
        g_mu_base: Int32,
        bb: Int32,
        hh: Int32,
    ) -> None:
        is_mean = ((t & Int32(7)) == Int32(7)) | (
            t == Int32(self.cfg.num_total_tiles - 1)
        )
        if is_mean:
            op_idx = t >> Int32(3)
            g_mu = g_mu_base + op_idx
            ms = g_mu & Int32(1)
            mu_ep = ((g_mu >> Int32(1)) ^ Int32(1)) & Int32(1)
            if g_mu >= Int32(2):
                mbar_wait(
                    smem_base + Int32(self.smem["mu_empty"]) + ms * Int32(8), mu_ep
                )
            mu_group = op_idx >> Int32(1)
            mu_op = op_idx & Int32(1)
            mu_base = (
                Int64(vc_mu.iterator.toint())
                + (
                    (Int64(bb) * Int64(self.cfg.num_heads) + Int64(hh))
                    * Int64(self.cfg.num_mu_groups)
                    + Int64(mu_group)
                )
                * Int64(2 * MU_OPERAND_BYTES)
                + Int64(mu_op * MU_OPERAND_BYTES)
            )
            dst_mu = smem_base + Int32(self.smem["mu"]) + ms * Int32(MU_OPERAND_BYTES)
            mbar_mu = smem_base + Int32(self.smem["mu_full"]) + ms * Int32(8)
            cute.arch.mbarrier_arrive_and_expect_tx(
                cute.make_ptr(Int64, mbar_mu, cutlass.AddressSpace.smem),
                MU_OPERAND_BYTES,
            )
            cute.arch.inline_ptx(
                "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], 4096, [{$r2}];",
                read_only_args=[dst_mu, mu_base, mbar_mu],
            )

    @cute.jit
    def _run_producer_tile(
        self,
        cta_tile: Int32,
        tile_iter: Int32,
        tidx: Int32,
        sp,
        smem_base: Int32,
        vc_mu: cute.Tensor | None,
        tma_atom_q: cute.CopyAtom,
        tma_q: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        tma_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_v: cute.Tensor,
    ) -> None:
        num_q_tiles = Int32(self.cfg.num_q_tiles)
        num_heads = Int32(self.cfg.num_heads)
        qt = cta_tile % num_q_tiles
        bh = cta_tile // num_q_tiles
        hh = bh % num_heads
        bb = bh // num_heads

        warp_p = tidx >> Int32(5)
        lane_p = tidx & Int32(31)

        sV_base = smem_base + Int32(self.smem["v"])
        sVt_base = smem_base + Int32(self.smem["vt"])
        q_bar = smem_base + Int32(self.smem["q_bar"])
        q_empty = smem_base + Int32(self.smem["q_empty"])
        k_full = smem_base + Int32(self.smem["k_full"])
        k_empty = smem_base + Int32(self.smem["k_empty"])
        v_full = smem_base + Int32(self.smem["v_full"])
        vt_full = smem_base + Int32(self.smem["vt_full"])
        vt_empty = smem_base + Int32(self.smem["vt_empty"])

        if tile_iter > Int32(0):
            mbar_wait(q_empty, (tile_iter - Int32(1)) & Int32(1))

        if cutlass.const_expr(self.cfg.is_bf16_qk):
            sQ_view = cute.make_tensor(
                sp + self.smem["q"],
                cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3),
                    0,
                    cute.make_layout((128, QT, 2), stride=(1, 128, 16384)),
                ),
            )
            gQ_view = cute.local_tile(
                tma_q[None, None, None, hh, bb], (128, QT, 2), (0, qt, 0)
            )
            tQsQ, tQgQ = cpasync.tma_partition(
                tma_atom_q,
                0,
                cute.make_layout(1),
                cute.group_modes(sQ_view, 0, 3),
                cute.group_modes(gQ_view, 0, 3),
            )
            sK_view = cute.make_tensor(
                sp + self.smem["k"],
                cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3),
                    0,
                    cute.make_layout(
                        (128, KT, 2, self.k_stages),
                        stride=(1, 128, 16384, self.cfg.k_stage_bytes),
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
            sQ_view = cute.make_tensor(
                sp + self.smem["q"],
                cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3),
                    0,
                    cute.make_layout((128, QT), stride=(1, 128)),
                ),
            )
            gQ_view = cute.local_tile(tma_q[None, None, hh, bb], (128, QT), (0, qt))
            tQsQ, tQgQ = cpasync.tma_partition(
                tma_atom_q,
                0,
                cute.make_layout(1),
                cute.group_modes(sQ_view, 0, 2),
                cute.group_modes(gQ_view, 0, 2),
            )
            sK_view = cute.make_tensor(
                sp + self.smem["k"],
                cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3),
                    0,
                    cute.make_layout(
                        (128, KT, self.k_stages),
                        stride=(1, 128, self.cfg.k_stage_bytes),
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
            sp + self.smem["v"],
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

        q_bar_ptr = cute.recast_ptr(sp + self.smem["q_bar"], dtype=Int64)
        k_full_ptr = cute.recast_ptr(sp + self.smem["k_full"], dtype=Int64)
        v_full_ptr = cute.recast_ptr(sp + self.smem["v_full"], dtype=Int64)

        if warp_p == Int32(0):
            if lane_p == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(
                    cute.make_ptr(Int64, q_bar, cutlass.AddressSpace.smem),
                    self.cfg.k_stage_bytes,
                )
            cute.copy(tma_atom_q, tQgQ, tQsQ, tma_bar_ptr=q_bar_ptr)

        g_t_base = tile_iter * Int32(self.cfg.num_total_tiles)
        g_mu_base = tile_iter * Int32(self.cfg.num_mu_ops)
        n_stages = Int32(self.k_stages)

        if cutlass.const_expr(self.v_stages == 2):
            # Prefetch K(0) and V(0) alongside Q so TMA overlaps with V(0) transpose.
            if warp_p == Int32(0):
                ks0 = Int32(Uint32(g_t_base) % Uint32(self.k_stages))
                kpar0 = Int32(
                    (Uint32(g_t_base) // Uint32(self.k_stages)) ^ Uint32(1)
                ) & Int32(1)
                vs0 = g_t_base & Int32(1)
                if g_t_base >= n_stages:
                    mbar_wait(k_empty + ks0 * Int32(8), kpar0)
                if lane_p == Int32(0):
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        cute.make_ptr(
                            Int64,
                            k_full + ks0 * Int32(8),
                            cutlass.AddressSpace.smem,
                        ),
                        self.cfg.k_stage_bytes,
                    )
                cute.copy(
                    tma_atom_k,
                    tKgK[(None, Int32(0))],
                    tKsK[(None, ks0)],
                    tma_bar_ptr=k_full_ptr + ks0,
                )
                if lane_p == Int32(0):
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        cute.make_ptr(
                            Int64,
                            v_full + vs0 * Int32(8),
                            cutlass.AddressSpace.smem,
                        ),
                        V_STAGE_BYTES,
                    )
                cute.copy(
                    tma_atom_v,
                    tVgV[(None, Int32(0))],
                    tVsV[(None, vs0)],
                    tma_bar_ptr=v_full_ptr + vs0,
                )

            vts = Int32(Uint32(g_t_base) % Uint32(self.k_stages))
            vt_empty_par = Int32(
                (Uint32(g_t_base) // Uint32(self.k_stages)) ^ Uint32(1)
            ) & Int32(1)
            vts_prev = vts
            vt_prev_par = vt_empty_par ^ Int32(1)
            ks_n = vts + Int32(1)
            kpar_n = vt_empty_par
            if ks_n == n_stages:
                ks_n = Int32(0)
                kpar_n = kpar_n ^ Int32(1)

            for t in cutlass.range(
                0, self.cfg.num_total_tiles, unroll=self.loop_unroll
            ):
                g_t = g_t_base + t
                vs = g_t & Int32(1)
                v_par = (g_t >> Int32(1)) & Int32(1)

                # Issue K(t + 1) and V(t + 1) before waiting on V(t) so GMEM fetch
                # overlaps with transposing V(t) -> Vt(t).
                t_next = t + Int32(1)
                if warp_p == Int32(0):
                    if t_next < Int32(self.cfg.num_total_tiles):
                        g_n = g_t + Int32(1)
                        vs_n = g_n & Int32(1)
                        if g_n >= n_stages:
                            mbar_wait(k_empty + ks_n * Int32(8), kpar_n)
                        if lane_p == Int32(0):
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                cute.make_ptr(
                                    Int64,
                                    k_full + ks_n * Int32(8),
                                    cutlass.AddressSpace.smem,
                                ),
                                self.cfg.k_stage_bytes,
                            )
                        cute.copy(
                            tma_atom_k,
                            tKgK[(None, t_next)],
                            tKsK[(None, ks_n)],
                            tma_bar_ptr=k_full_ptr + ks_n,
                        )
                        if t >= Int32(1):
                            mbar_wait(vt_full + vts_prev * Int32(8), vt_prev_par)
                        if lane_p == Int32(0):
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                cute.make_ptr(
                                    Int64,
                                    v_full + vs_n * Int32(8),
                                    cutlass.AddressSpace.smem,
                                ),
                                V_STAGE_BYTES,
                            )
                        cute.copy(
                            tma_atom_v,
                            tVgV[(None, t_next)],
                            tVsV[(None, vs_n)],
                            tma_bar_ptr=v_full_ptr + vs_n,
                        )

                mbar_wait(v_full + vs * Int32(8), v_par)
                if g_t >= n_stages:
                    mbar_wait(vt_empty + vts * Int32(8), vt_empty_par)
                transpose_v_tile_smem_128(
                    sV_base + vs * Int32(V_STAGE_BYTES),
                    sVt_base + vts * Int32(V_STAGE_BYTES),
                    tidx,
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                if lane_p == Int32(0):
                    mbar_arrive(vt_full + vts * Int32(8))
                if tidx == Int32(0):
                    if cutlass.const_expr(self.cfg.demean):
                        self._load_mu_tile(
                            vc_mu,
                            smem_base,
                            t,
                            g_mu_base,
                            bb,
                            hh,
                        )

                vts_prev = vts
                vt_prev_par = vt_empty_par ^ Int32(1)
                vts = ks_n
                vt_empty_par = kpar_n
                ks_n = ks_n + Int32(1)
                if ks_n == n_stages:
                    ks_n = Int32(0)
                    kpar_n = kpar_n ^ Int32(1)
            cute.arch.inline_ptx("bar.sync 1, 128;")
        else:
            # Single sV buffer (BF16 QK with sO_acc): finish sV transpose before
            # launching the next V TMA into sV[0].
            for t in cutlass.range(0, self.cfg.num_total_tiles, unroll=1):
                g_t = g_t_base + t
                ks = g_t & Int32(1)
                v_par = g_t & Int32(1)
                vts = g_t & Int32(1)
                empty_par = ((g_t >> Int32(1)) ^ Int32(1)) & Int32(1)
                if warp_p == Int32(0):
                    if g_t >= Int32(2):
                        mbar_wait(k_empty + ks * Int32(8), empty_par)
                    if lane_p == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            cute.make_ptr(
                                Int64,
                                k_full + ks * Int32(8),
                                cutlass.AddressSpace.smem,
                            ),
                            self.cfg.k_stage_bytes,
                        )
                    cute.copy(
                        tma_atom_k,
                        tKgK[(None, t)],
                        tKsK[(None, ks)],
                        tma_bar_ptr=k_full_ptr + ks,
                    )
                    if lane_p == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            cute.make_ptr(Int64, v_full, cutlass.AddressSpace.smem),
                            V_STAGE_BYTES,
                        )
                    cute.copy(
                        tma_atom_v,
                        tVgV[(None, t)],
                        tVsV[(None, Int32(0))],
                        tma_bar_ptr=v_full_ptr,
                    )
                mbar_wait(v_full, v_par)
                if g_t >= Int32(2):
                    mbar_wait(vt_empty + vts * Int32(8), empty_par)
                transpose_v_tile_smem_128(
                    sV_base, sVt_base + vts * Int32(V_STAGE_BYTES), tidx
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.inline_ptx("bar.sync 1, 128;")
                if tidx == Int32(0):
                    mbar_arrive(vt_full + vts * Int32(8))
                    if cutlass.const_expr(self.cfg.demean):
                        self._load_mu_tile(
                            vc_mu,
                            smem_base,
                            t,
                            g_mu_base,
                            bb,
                            hh,
                        )

    @cute.jit
    def _step_consumer_tile(
        self,
        t: Int32,
        ks: Int32,
        k_par: Int32,
        vts: Int32,
        vt_par: Int32,
        g_mu_base: Int32,
        hh: Int32,
        k_scale_ptr: Int64,
        row_scale: Float32,
        vc_k_scale: cute.Tensor | None,
        s_acc,
        o_regs,
        p_regs,
        desc_q0: Int64,
        desc_q1: Int64,
        desc_ones: Int64,
        smem_base: Int32,
        tidx_c: Int32,
        lane_in_wg: Int32,
        qlane: Int32,
        m0: Float32,
        m1: Float32,
        row_sum0: Float32,
        row_sum1: Float32,
        ms0_lo: Float32,
        ms1_lo: Float32,
        ms0_hi: Float32,
        ms1_hi: Float32,
        mask_len: cutlass.Constexpr[int],
    ) -> tuple[
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
    ]:
        tm1 = t - Int32(1)
        tile_scale = row_scale
        if cutlass.const_expr(self.cfg.is_qk8):
            tile_scale = row_scale * cutlass.inttoptr(
                k_scale_ptr + Int64(t) * Int64(4), mem_space=1, dtype=Float32
            ).load(alignment=4, is_invariant=True)

        mbar_wait(smem_base + Int32(self.smem["k_full"]) + ks * Int32(8), k_par)
        mbar_wait(smem_base + Int32(self.smem["vt_full"]) + vts * Int32(8), vt_par)
        sK_cur = smem_base + Int32(self.smem["k"]) + ks * Int32(self.cfg.k_stage_bytes)
        sVt_cur = smem_base + Int32(self.smem["vt"]) + vts * Int32(V_STAGE_BYTES)

        # Commit 1: QK(t), Commit 2: PV(t-1) + RowSum(t-1) with precomputed descriptors.
        desc_vt = make_wgmma_desc(sVt_cur, 16, 1024, 1)
        db_vt = [desc_vt + Int64(vf * 2) for vf in range(4)]
        self._issue_qk(s_acc, desc_q0, desc_q1, sK_cur)
        o_vals, rsum0, rsum1 = wgmma_rs_pv_asm(
            [o_regs[i] for i in range(64)],
            [p_regs[i] for i in range(16)],
            db_vt,
            desc_ones,
            init_zero=False,
        )
        for i in cutlass.range_constexpr(64):
            o_regs[i] = o_vals[i]

        cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 1;")
        if lane_in_wg == Int32(0):
            mbar_arrive(smem_base + Int32(self.smem["k_empty"]) + ks * Int32(8))

        y0, y1, new_m0, new_m1 = self._softmax_stage1(
            s_acc, m0, m1, tile_scale, qlane, False, mask_len
        )
        cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 0;")
        if lane_in_wg == Int32(0):
            mbar_arrive(smem_base + Int32(self.smem["vt_empty"]) + vts * Int32(8))
        for vf in cutlass.range_constexpr(4):
            for half in cutlass.range_constexpr(2):
                nt0 = vf * 4 + half * 2
                nt1 = nt0 + 1
                p_regs[vf * 4 + half * 2 + 0] = cute.arch.prmt(
                    y0[nt0], y0[nt1], Int32(0x6420)
                )
                p_regs[vf * 4 + half * 2 + 1] = cute.arch.prmt(
                    y1[nt0], y1[nt1], Int32(0x6420)
                )

        if cutlass.const_expr(self.cfg.demean):
            if (tm1 >= Int32(8)) & ((tm1 & Int32(7)) == Int32(0)):
                g_mu = g_mu_base + ((tm1 >> Int32(3)) - Int32(1))
                mu_ms = g_mu & Int32(1)
                mu_par = (g_mu >> Int32(1)) & Int32(1)
                mbar_wait(
                    smem_base + Int32(self.smem["mu_full"]) + mu_ms * Int32(8), mu_par
                )
                ma0 = split_bf16_hi_lo_word(ms0_lo)
                ma1 = split_bf16_hi_lo_word(ms1_lo)
                ma2 = split_bf16_hi_lo_word(ms0_hi)
                ma3 = split_bf16_hi_lo_word(ms1_hi)
                desc_mu = make_wgmma_desc(
                    smem_base
                    + Int32(self.smem["mu"])
                    + mu_ms * Int32(MU_OPERAND_BYTES),
                    128,
                    256,
                    0,
                )
                ptx_wgmma_rs(o_regs, ma0, ma1, ma2, ma3, desc_mu, "bf16", 1)
                cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 0;")
                if lane_in_wg == Int32(0):
                    mbar_arrive(
                        smem_base + Int32(self.smem["mu_empty"]) + mu_ms * Int32(8)
                    )
                ms0_lo = Float32(0.0)
                ms1_lo = Float32(0.0)
                ms0_hi = Float32(0.0)
                ms1_hi = Float32(0.0)
            slot_in_8 = tm1 & Int32(7)
            if slot_in_8 == qlane:
                ms0_lo = rsum0
                ms1_lo = rsum1
            if slot_in_8 == qlane + Int32(4):
                ms0_hi = rsum0
                ms1_hi = rsum1

        if cutlass.const_expr(self.cfg.repair_tiles > 0):
            is_repair = (tm1 >= Int32(self.cfg.num_whole)) & (
                tm1 < Int32(self.cfg.num_whole + self.cfg.repair_tiles)
            )
            if not is_repair:
                row_sum0 = row_sum0 + rsum0
                row_sum1 = row_sum1 + rsum1
        else:
            row_sum0 = row_sum0 + rsum0
            row_sum1 = row_sum1 + rsum1

        if cutlass.const_expr(self.use_o_acc):
            if (tm1 > Int32(0)) & ((tm1 & Int32(WGMMA_O_FLUSH_PERIOD - 1)) == Int32(0)):
                o_acc_t = (
                    smem_base
                    + Int32(self.smem["o_acc"])
                    + ((tidx_c >> Int32(5)) << Int32(13))
                    + ((tidx_c & Int32(31)) << Int32(4))
                )
                m_acc_ptr = smem_base + Int32(self.smem["m_acc"]) + (tidx_c << Int32(3))
                if tm1 == Int32(WGMMA_O_FLUSH_PERIOD):
                    for df in cutlass.range_constexpr(16):
                        st_smem_f32x4(
                            o_acc_t + Int32(df * 512),
                            o_regs[df * 4 + 0],
                            o_regs[df * 4 + 1],
                            o_regs[df * 4 + 2],
                            o_regs[df * 4 + 3],
                        )
                else:
                    m0_acc = cutlass.inttoptr(
                        m_acc_ptr, mem_space=3, dtype=Float32
                    ).load(alignment=4)
                    m1_acc = cutlass.inttoptr(
                        m_acc_ptr + Int32(4), mem_space=3, dtype=Float32
                    ).load(alignment=4)
                    fs0 = cute.math.exp2(m0_acc - m0, fastmath=True)
                    fs1 = cute.math.exp2(m1_acc - m1, fastmath=True)
                    for df in cutlass.range_constexpr(16):
                        addr = o_acc_t + Int32(df * 512)
                        p0, p1, p2, p3 = ld_smem_f32x4(addr)
                        st_smem_f32x4(
                            addr,
                            p0 * fs0 + o_regs[df * 4 + 0],
                            p1 * fs0 + o_regs[df * 4 + 1],
                            p2 * fs1 + o_regs[df * 4 + 2],
                            p3 * fs1 + o_regs[df * 4 + 3],
                        )
                cutlass.inttoptr(m_acc_ptr, mem_space=3, dtype=Float32).store(
                    m0, alignment=4
                )
                cutlass.inttoptr(
                    m_acc_ptr + Int32(4), mem_space=3, dtype=Float32
                ).store(m1, alignment=4)
                o_regs.fill(0.0)

        if cute.arch.vote_any_sync((new_m0 != m0) | (new_m1 != m1)):
            acc_scale0 = cute.math.exp2(m0 - new_m0, fastmath=True)
            acc_scale1 = cute.math.exp2(m1 - new_m1, fastmath=True)
            for df in cutlass.range_constexpr(16):
                o_regs[df * 4 + 0] = o_regs[df * 4 + 0] * acc_scale0
                o_regs[df * 4 + 1] = o_regs[df * 4 + 1] * acc_scale0
                o_regs[df * 4 + 2] = o_regs[df * 4 + 2] * acc_scale1
                o_regs[df * 4 + 3] = o_regs[df * 4 + 3] * acc_scale1
            row_sum0 = row_sum0 * acc_scale0
            row_sum1 = row_sum1 * acc_scale1
            if cutlass.const_expr(self.cfg.demean):
                ms0_lo = ms0_lo * acc_scale0
                ms0_hi = ms0_hi * acc_scale0
                ms1_lo = ms1_lo * acc_scale1
                ms1_hi = ms1_hi * acc_scale1

        return (
            new_m0,
            new_m1,
            row_sum0,
            row_sum1,
            ms0_lo,
            ms1_lo,
            ms0_hi,
            ms1_hi,
        )

    @cute.jit
    def _run_consumer_tile(
        self,
        cta_tile: Int32,
        tile_iter: Int32,
        tidx: Int32,
        wg_idx: Int32,
        smem_base: Int32,
        out: cute.Tensor,
        scale_log2: Float32,
        output_scale: cute.Tensor,
        vc_q_scale: cute.Tensor | None,
        vc_k_scale: cute.Tensor | None,
    ) -> None:
        num_q_tiles = Int32(self.cfg.num_q_tiles)
        num_heads = Int32(self.cfg.num_heads)
        qt = cta_tile % num_q_tiles
        bh = cta_tile // num_q_tiles
        hh = bh % num_heads
        bb = bh // num_heads

        tidx_c = tidx - Int32(128)
        wg_c = wg_idx - Int32(1)
        warp_c = tidx_c >> Int32(5)
        lane = tidx_c & Int32(31)
        lane_in_wg = tidx_c & Int32(127)
        g = lane >> Int32(2)
        qlane = lane & Int32(3)

        sQ_base = smem_base + Int32(self.smem["q"])
        sK_base = smem_base + Int32(self.smem["k"])
        sVt_base = smem_base + Int32(self.smem["vt"])
        sMu_base = smem_base + Int32(self.smem["mu"])
        q_bar = smem_base + Int32(self.smem["q_bar"])
        q_empty = smem_base + Int32(self.smem["q_empty"])
        k_full = smem_base + Int32(self.smem["k_full"])
        k_empty = smem_base + Int32(self.smem["k_empty"])
        vt_full = smem_base + Int32(self.smem["vt_full"])
        vt_empty = smem_base + Int32(self.smem["vt_empty"])
        mu_full = smem_base + Int32(self.smem["mu_full"])
        mu_empty = smem_base + Int32(self.smem["mu_empty"])

        row_scale = scale_log2
        if cutlass.const_expr(self.cfg.is_qk8):
            q_slot = bb * num_q_tiles + qt
            row_scale = row_scale * Float32(vc_q_scale[(hh, q_slot)])
        k_scale_base = bb * Int32(self.cfg.num_total_tiles)
        k_scale_ptr = Int64(0)
        if cutlass.const_expr(self.cfg.is_qk8):
            k_scale_ptr = Int64(vc_k_scale.iterator.toint()) + Int64(
                hh * vc_k_scale.shape[1] + k_scale_base
            ) * Int64(4)

        q_wg_off = wg_c * Int32(8192)
        desc_q0 = make_wgmma_desc(sQ_base + q_wg_off, 16, 1024, 1)
        desc_q1 = make_wgmma_desc(sQ_base + Int32(16384) + q_wg_off, 16, 1024, 1)
        desc_ones = make_wgmma_desc(smem_base + Int32(self.smem["ones"]), 16, 256, 0)

        o_regs = cute.make_rmem_tensor(cute.make_layout(64), Float32)
        o_regs.fill(0.0)
        p_regs = cute.make_rmem_tensor(cute.make_layout(16), Int32)
        if cutlass.const_expr(self.cfg.is_int8_qk):
            s_acc = cute.make_rmem_tensor(cute.make_layout(64), Int32)
        else:
            s_acc = cute.make_rmem_tensor(cute.make_layout(64), Float32)

        m0 = Float32(-math.inf)
        m1 = Float32(-math.inf)
        row_sum0 = Float32(0.0)
        row_sum1 = Float32(0.0)
        ms0_lo = Float32(0.0)
        ms1_lo = Float32(0.0)
        ms0_hi = Float32(0.0)
        ms1_hi = Float32(0.0)

        g_t_base = tile_iter * Int32(self.cfg.num_total_tiles)
        g_mu_base = tile_iter * Int32(self.cfg.num_mu_ops)
        n_stages = Int32(self.k_stages)

        # Prologue: QK(0) + ExpCast(0).
        mbar_wait(q_bar, tile_iter & Int32(1))
        ks0 = Int32(Uint32(g_t_base) % Uint32(self.k_stages))
        k_par0 = Int32(Uint32(g_t_base) // Uint32(self.k_stages)) & Int32(1)
        mbar_wait(k_full + ks0 * Int32(8), k_par0)

        self._issue_qk(
            s_acc, desc_q0, desc_q1, sK_base + ks0 * Int32(self.cfg.k_stage_bytes)
        )
        cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 0;")
        if lane_in_wg == Int32(0):
            mbar_arrive(k_empty + ks0 * Int32(8))

        ts0 = row_scale
        if cutlass.const_expr(self.cfg.is_qk8):
            ts0 = row_scale * Float32(vc_k_scale[(hh, k_scale_base)])
        tile0_mask_len = (
            self.cfg.repair_tail_len
            if (self.cfg.has_repair_tail and self.cfg.repair_tail_tile == 0)
            else (
                self.cfg.tail_len
                if (self.cfg.has_tail and self.cfg.num_total_tiles == 1)
                else 0
            )
        )
        m0, m1 = self._softmax_expcast(
            s_acc,
            p_regs,
            m0,
            m1,
            ts0,
            qlane,
            True,
            tile0_mask_len,
        )

        # Main loop (partial repair / KV tail tiles peeled out so mainloop has no mask).
        vts = ks0
        vt_par = k_par0
        ks = ks0 + Int32(1)
        k_par = k_par0
        if ks == n_stages:
            ks = Int32(0)
            k_par = k_par ^ Int32(1)

        peel_repair_tail = (
            self.cfg.has_repair_tail
            and self.cfg.has_tail
            and self.cfg.repair_tail_tile > 0
        )
        peel_last = (
            self.cfg.has_tail or self.cfg.has_repair_tail
        ) and self.cfg.num_total_tiles > 1
        last_mask_len = (
            self.cfg.tail_len if self.cfg.has_tail else self.cfg.repair_tail_len
        )
        num_body_tiles = (
            self.cfg.num_total_tiles
            - (1 if peel_last else 0)
            - (1 if peel_repair_tail else 0)
        )

        for t in cutlass.range(1, num_body_tiles, unroll=self.loop_unroll):
            (
                m0,
                m1,
                row_sum0,
                row_sum1,
                ms0_lo,
                ms1_lo,
                ms0_hi,
                ms1_hi,
            ) = self._step_consumer_tile(
                t,
                ks,
                k_par,
                vts,
                vt_par,
                g_mu_base,
                hh,
                k_scale_ptr,
                row_scale,
                vc_k_scale,
                s_acc,
                o_regs,
                p_regs,
                desc_q0,
                desc_q1,
                desc_ones,
                smem_base,
                tidx_c,
                lane_in_wg,
                qlane,
                m0,
                m1,
                row_sum0,
                row_sum1,
                ms0_lo,
                ms1_lo,
                ms0_hi,
                ms1_hi,
                0,
            )
            vts = ks
            vt_par = k_par
            ks = ks + Int32(1)
            if ks == n_stages:
                ks = Int32(0)
                k_par = k_par ^ Int32(1)

        # Peeled partial repair tile (t = N - 2) when both repair tail and KV tail exist.
        if cutlass.const_expr(peel_repair_tail):
            (
                m0,
                m1,
                row_sum0,
                row_sum1,
                ms0_lo,
                ms1_lo,
                ms0_hi,
                ms1_hi,
            ) = self._step_consumer_tile(
                Int32(self.cfg.num_total_tiles - 2),
                ks,
                k_par,
                vts,
                vt_par,
                g_mu_base,
                hh,
                k_scale_ptr,
                row_scale,
                vc_k_scale,
                s_acc,
                o_regs,
                p_regs,
                desc_q0,
                desc_q1,
                desc_ones,
                smem_base,
                tidx_c,
                lane_in_wg,
                qlane,
                m0,
                m1,
                row_sum0,
                row_sum1,
                ms0_lo,
                ms1_lo,
                ms0_hi,
                ms1_hi,
                self.cfg.repair_tail_len,
            )
            vts = ks
            vt_par = k_par
            ks = ks + Int32(1)
            if ks == n_stages:
                ks = Int32(0)
                k_par = k_par ^ Int32(1)

        # Peeled final tile (t = N - 1) for partial KV tail or partial repair tail.
        if cutlass.const_expr(peel_last):
            (
                m0,
                m1,
                row_sum0,
                row_sum1,
                ms0_lo,
                ms1_lo,
                ms0_hi,
                ms1_hi,
            ) = self._step_consumer_tile(
                Int32(self.cfg.num_total_tiles - 1),
                ks,
                k_par,
                vts,
                vt_par,
                g_mu_base,
                hh,
                k_scale_ptr,
                row_scale,
                vc_k_scale,
                s_acc,
                o_regs,
                p_regs,
                desc_q0,
                desc_q1,
                desc_ones,
                smem_base,
                tidx_c,
                lane_in_wg,
                qlane,
                m0,
                m1,
                row_sum0,
                row_sum1,
                ms0_lo,
                ms1_lo,
                ms0_hi,
                ms1_hi,
                last_mask_len,
            )
            vts = ks
            vt_par = k_par

        # Tail: PV(N - 1), final row-sum, and tile-mean restoration.
        vts_last = vts
        vt_par_last = vt_par
        mbar_wait(vt_full + vts_last * Int32(8), vt_par_last)
        rsum0_last, rsum1_last = self._issue_pv(
            o_regs,
            p_regs,
            sVt_base + vts_last * Int32(V_STAGE_BYTES),
            desc_ones,
            False,
        )
        cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 0;")
        if lane_in_wg == Int32(0):
            mbar_arrive(vt_empty + vts_last * Int32(8))

        tm1_last = Int32(self.cfg.num_total_tiles - 1)
        if cutlass.const_expr(self.cfg.repair_tiles > 0):
            is_repair_last = (tm1_last >= Int32(self.cfg.num_whole)) & (
                tm1_last < Int32(self.cfg.num_whole + self.cfg.repair_tiles)
            )
            if not is_repair_last:
                row_sum0 = row_sum0 + rsum0_last
                row_sum1 = row_sum1 + rsum1_last
        else:
            row_sum0 = row_sum0 + rsum0_last
            row_sum1 = row_sum1 + rsum1_last

        if cutlass.const_expr(self.cfg.demean):
            if cutlass.const_expr(
                self.cfg.num_total_tiles >= 9
                and ((self.cfg.num_total_tiles - 1) & 7) == 0
            ):
                g_mu_prev = g_mu_base + Int32(((self.cfg.num_total_tiles - 1) >> 3) - 1)
                ms_prev = g_mu_prev & Int32(1)
                mu_par_prev = (g_mu_prev >> Int32(1)) & Int32(1)
                mbar_wait(mu_full + ms_prev * Int32(8), mu_par_prev)
                ma0 = split_bf16_hi_lo_word(ms0_lo)
                ma1 = split_bf16_hi_lo_word(ms1_lo)
                ma2 = split_bf16_hi_lo_word(ms0_hi)
                ma3 = split_bf16_hi_lo_word(ms1_hi)
                desc_mu = make_wgmma_desc(
                    sMu_base + ms_prev * Int32(MU_OPERAND_BYTES), 128, 256, 0
                )
                ptx_wgmma_rs(o_regs, ma0, ma1, ma2, ma3, desc_mu, "bf16", 1)
                cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 0;")
                if lane_in_wg == Int32(0):
                    mbar_arrive(mu_empty + ms_prev * Int32(8))
                ms0_lo = Float32(0.0)
                ms1_lo = Float32(0.0)
                ms0_hi = Float32(0.0)
                ms1_hi = Float32(0.0)

            slot_last = tm1_last & Int32(7)
            if slot_last == qlane:
                ms0_lo = rsum0_last
                ms1_lo = rsum1_last
            if slot_last == qlane + Int32(4):
                ms0_hi = rsum0_last
                ms1_hi = rsum1_last

            g_mu_last = g_mu_base + Int32((self.cfg.num_total_tiles - 1) >> 3)
            ms_last = g_mu_last & Int32(1)
            mu_par_last = (g_mu_last >> Int32(1)) & Int32(1)
            mbar_wait(mu_full + ms_last * Int32(8), mu_par_last)
            ma0 = split_bf16_hi_lo_word(ms0_lo)
            ma1 = split_bf16_hi_lo_word(ms1_lo)
            ma2 = split_bf16_hi_lo_word(ms0_hi)
            ma3 = split_bf16_hi_lo_word(ms1_hi)
            desc_mu = make_wgmma_desc(
                sMu_base + ms_last * Int32(MU_OPERAND_BYTES), 128, 256, 0
            )
            ptx_wgmma_rs(o_regs, ma0, ma1, ma2, ma3, desc_mu, "bf16", 1)
            cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 0;")
            if lane_in_wg == Int32(0):
                mbar_arrive(mu_empty + ms_last * Int32(8))

        if cutlass.const_expr(self.use_o_acc):
            o_acc_t = (
                smem_base
                + Int32(self.smem["o_acc"])
                + ((tidx_c >> Int32(5)) << Int32(13))
                + ((tidx_c & Int32(31)) << Int32(4))
            )
            m_acc_ptr = smem_base + Int32(self.smem["m_acc"]) + (tidx_c << Int32(3))
            m0_acc = cutlass.inttoptr(m_acc_ptr, mem_space=3, dtype=Float32).load(
                alignment=4
            )
            m1_acc = cutlass.inttoptr(
                m_acc_ptr + Int32(4), mem_space=3, dtype=Float32
            ).load(alignment=4)
            fs0 = cute.math.exp2(m0_acc - m0, fastmath=True)
            fs1 = cute.math.exp2(m1_acc - m1, fastmath=True)
            for df in cutlass.range_constexpr(16):
                p0, p1, p2, p3 = ld_smem_f32x4(o_acc_t + Int32(df * 512))
                o_regs[df * 4 + 0] = p0 * fs0 + o_regs[df * 4 + 0]
                o_regs[df * 4 + 1] = p1 * fs0 + o_regs[df * 4 + 1]
                o_regs[df * 4 + 2] = p2 * fs1 + o_regs[df * 4 + 2]
                o_regs[df * 4 + 3] = p3 * fs1 + o_regs[df * 4 + 3]

        # Synchronize consumers around SMEM epilogue staging, then release q_empty.
        cute.arch.inline_ptx("bar.sync 2, 256;")
        store_epilogue_rows(
            o_regs,
            row_sum0,
            row_sum1,
            output_scale,
            out,
            smem_base,
            warp_c,
            lane,
            g,
            qlane,
            qt,
            hh,
            bb,
            num_heads=self.cfg.num_heads,
            seq_len_q=self.cfg.seq_len_q,
            out_is_bf16=self.cfg.out_is_bf16,
        )
        cute.arch.inline_ptx("bar.sync 2, 256;")
        if lane_in_wg == Int32(0):
            mbar_arrive(q_empty)

    @cute.kernel
    def kernel(
        self,
        out: cute.Tensor,
        softmax_scale: Float32 | cute.Tensor,
        output_scale: cute.Tensor,
        vc_mu: cute.Tensor | None,
        vc_q_scale: cute.Tensor | None,
        vc_k_scale: cute.Tensor | None,
        tma_atom_q: cute.CopyAtom,
        tma_q: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        tma_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_v: cute.Tensor,
        total_tiles: Int32,
    ) -> None:
        if cutlass.const_expr(self.cfg.enable_pdl):
            prims.griddepcontrol(kind=prims.GridDepAction.WAIT)

        tidx, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()
        wg_idx = tidx >> Int32(7)

        sp = cute.arch.get_dyn_smem(Uint8, alignment=1024)
        smem_base = Int32(sp.toint())

        # Initialize all mbarriers once before splitting into producer/consumer roles.
        if tidx == Int32(0):
            cute.arch.mbarrier_init(
                cute.make_ptr(
                    Int64,
                    smem_base + Int32(self.smem["q_bar"]),
                    cutlass.AddressSpace.smem,
                ),
                1,
            )
            cute.arch.mbarrier_init(
                cute.make_ptr(
                    Int64,
                    smem_base + Int32(self.smem["q_empty"]),
                    cutlass.AddressSpace.smem,
                ),
                2,
            )
            for st in cutlass.range_constexpr(self.k_stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.smem["k_full"] + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    1,
                )
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.smem["k_empty"] + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    2,
                )
            for st in cutlass.range_constexpr(self.v_stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.smem["v_full"] + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    1,
                )
            for st in cutlass.range_constexpr(self.k_stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.smem["vt_full"] + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    4 if self.v_stages == 2 else 1,
                )
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.smem["vt_empty"] + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    2,
                )
            for st in cutlass.range_constexpr(self.mu_stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.smem["mu_full"] + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    1,
                )
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.smem["mu_empty"] + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    2,
                )
            cute.arch.mbarrier_init_fence()
        if tidx < Int32(64):
            cutlass.inttoptr(
                smem_base + Int32(self.smem["ones"]) + (tidx << Int32(2)),
                mem_space=3,
                dtype=Int32,
            ).store(Int32(0x38383838), alignment=4)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        # Disjoint producer/consumer branches so ptxas honors setmaxnreg.
        if wg_idx == Int32(0):
            cute.arch.inline_ptx("setmaxnreg.dec.sync.aligned.u32 72;")
            if cutlass.const_expr(self.cfg.is_persistent):
                grid_x, _, _ = cute.arch.grid_dim()
                cta_tile = cta_idx
                tile_iter = Int32(0)
                while cta_tile < total_tiles:
                    self._run_producer_tile(
                        cta_tile,
                        tile_iter,
                        tidx,
                        sp,
                        smem_base,
                        vc_mu,
                        tma_atom_q,
                        tma_q,
                        tma_atom_k,
                        tma_k,
                        tma_atom_v,
                        tma_v,
                    )
                    cta_tile = cta_tile + grid_x
                    tile_iter = tile_iter + Int32(1)
            else:
                self._run_producer_tile(
                    cta_idx,
                    Int32(0),
                    tidx,
                    sp,
                    smem_base,
                    vc_mu,
                    tma_atom_q,
                    tma_q,
                    tma_atom_k,
                    tma_k,
                    tma_atom_v,
                    tma_v,
                )
        else:
            cute.arch.inline_ptx("setmaxnreg.inc.sync.aligned.u32 200;")
            if cutlass.const_expr(isinstance(softmax_scale, cute.Tensor)):
                scale_log2 = Float32(softmax_scale[Int32(0)]) * Float32(LOG2E)
            else:
                scale_log2 = Float32(softmax_scale)
            if cutlass.const_expr(self.cfg.is_persistent):
                grid_x, _, _ = cute.arch.grid_dim()
                cta_tile = cta_idx
                tile_iter = Int32(0)
                while cta_tile < total_tiles:
                    self._run_consumer_tile(
                        cta_tile,
                        tile_iter,
                        tidx,
                        wg_idx,
                        smem_base,
                        out,
                        scale_log2,
                        output_scale,
                        vc_q_scale,
                        vc_k_scale,
                    )
                    cta_tile = cta_tile + grid_x
                    tile_iter = tile_iter + Int32(1)
            else:
                self._run_consumer_tile(
                    cta_idx,
                    Int32(0),
                    tidx,
                    wg_idx,
                    smem_base,
                    out,
                    scale_log2,
                    output_scale,
                    vc_q_scale,
                    vc_k_scale,
                )

        if cutlass.const_expr(self.cfg.enable_pdl):
            prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)


# ---------------------------------------------------------------------------
# SM120 Warp-MMA + TMA VC-Attention Kernel
# ---------------------------------------------------------------------------
class VcWarpMmaAttention:
    """Paired-warp ping-pong mma.sync + TMA VC-Attention kernel for SM120."""

    def __init__(
        self,
        *,
        qk_kind: str,
        out_is_bf16: bool,
        demean: bool,
        repair_tokens: int,
        num_heads: int,
        seq_len_q: int,
        seq_len_kv: int,
        is_persistent: bool,
        max_active_clusters: int,
        enable_pdl: bool,
    ) -> None:
        self.cfg = VcProblem(
            qk_kind=qk_kind,
            out_is_bf16=out_is_bf16,
            demean=demean,
            repair_tokens=repair_tokens,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            is_persistent=is_persistent,
            max_active_clusters=max_active_clusters,
            enable_pdl=enable_pdl,
        )
        self.smem = SmemLayout.pack(
            [
                ("kv", self.stages * self.stage_bytes, 1024),
                ("fbar", self.stages * 8, 8),
                ("cnt", self.stages * 4, 4),
            ],
            min_bytes=QT * EP_ROW_STRIDE_BYTES,
        )

    @property
    def stages(self) -> int:
        return 3 if self.cfg.is_qk8 else 2

    @property
    def stage_bytes(self) -> int:
        return self.cfg.k_stage_bytes + V_STAGE_BYTES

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
        tma_atom_k, tma_k, tma_atom_v, tma_v = make_kv_tma_atoms(
            k,
            v,
            is_bf16_qk=self.cfg.is_bf16_qk,
            kv_rows=Int32(self.cfg.kv_rows),
            num_heads=Int32(self.cfg.num_heads),
            batch_size=batch_size,
        )

        if cutlass.const_expr(isinstance(softmax_scale, cute.Tensor)):
            scale_arg = softmax_scale
        else:
            scale_arg = Float32(softmax_scale) * Float32(LOG2E)

        total_tiles = Int32(self.cfg.num_q_tiles * self.cfg.num_heads) * Int32(
            batch_size
        )
        if cutlass.const_expr(self.cfg.is_persistent):
            grid_ctas = cute.math.min(total_tiles, Int32(self.cfg.max_active_clusters))
        else:
            grid_ctas = total_tiles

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
            total_tiles,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[WARP_MMA_THREADS, 1, 1],
            smem=self.smem.total_bytes,
            stream=stream,
            use_pdl=self.cfg.enable_pdl,
        )

    @cute.jit
    def _issue_stage(
        self,
        stage: Int32,
        phase: Int32,
        lane: Int32,
        fbar_base: Int32,
        fbar_ptr,
        tma_atom_k: cute.CopyAtom,
        tKgK: cute.Tensor,
        tKsK: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tVgV: cute.Tensor,
        tVsV: cute.Tensor,
    ) -> None:
        """Issue TMA loads for MMA phase ``phase`` into ring slot ``stage``."""
        has_k = Int32(phase < Int32(self.cfg.num_total_tiles))
        has_v = Int32(phase >= Int32(1))
        if lane == Int32(0):
            tx_bytes = has_k * Int32(self.cfg.k_stage_bytes) + has_v * Int32(
                V_STAGE_BYTES
            )
            cute.arch.mbarrier_arrive_and_expect_tx(
                cute.make_ptr(
                    Int64, fbar_base + stage * Int32(8), cutlass.AddressSpace.smem
                ),
                tx_bytes,
            )
        if has_k != Int32(0):
            cute.copy(
                tma_atom_k,
                tKgK[(None, phase)],
                tKsK[(None, stage)],
                tma_bar_ptr=fbar_ptr + stage,
            )
        if has_v != Int32(0):
            cute.copy(
                tma_atom_v,
                tVgV[(None, phase - Int32(1))],
                tVsV[(None, stage)],
                tma_bar_ptr=fbar_ptr + stage,
            )

    @cute.jit
    def _run_mean_l1(
        self,
        o_regs,
        mu_head_base: Int64,
        op_idx: Int32,
        mu_g_off: Int64,
        ms0_lo: Float32,
        ms1_lo: Float32,
        ms0_hi: Float32,
        ms1_hi: Float32,
        do_mean: Int32,
    ) -> None:
        """Accumulate one 8-tile BF16 mean MMA from L1-cached ``vc_mu`` behind a uniform branch."""
        ma0 = split_bf16_hi_lo_word(ms0_lo)
        ma1 = split_bf16_hi_lo_word(ms1_lo)
        ma2 = split_bf16_hi_lo_word(ms0_hi)
        ma3 = split_bf16_hi_lo_word(ms1_hi)
        mu_op_base = mu_head_base + Int64(op_idx) * Int64(MU_OPERAND_BYTES) + mu_g_off
        o_out = mma_mean_l1_branch(
            [o_regs[i] for i in range(64)],
            mu_op_base,
            ma0,
            ma1,
            ma2,
            ma3,
            do_mean,
        )
        for i in cutlass.range_constexpr(64):
            o_regs[i] = o_out[i]

    @cute.jit
    def _run_mma_phase(
        self,
        q_frags,
        o_regs,
        p_regs,
        s_acc,
        stage_base: Int32,
        fbar_addr: Int32,
        ph: Int32,
        bid_wait: Int32,
        bid_pass: Int32,
        k_row_in_16: Int32,
        k_col_sub: Int32,
        r_k_swz: Int32,
        v_row_in_32: Int32,
        v_swz_bits: Int32,
        *,
        do_pv: cutlass.Constexpr[bool],
        do_qk: cutlass.Constexpr[bool],
        pass_on_turn: Int32,
    ) -> None:
        """Run pipelined [PV, QK] MMA phase with 2-step ldmatrix lookahead and early turn handoff."""
        qk_k_steps = 8 if self.cfg.is_bf16_qk else 4
        steps = (
            [(0, vf, dp) for vf in range(4) for dp in range(8)] if do_pv else []
        ) + (
            [(1, ks, kp_i) for ks in range(qk_k_steps) for kp_i in range(8)]
            if do_qk
            else []
        )

        sK_stage = stage_base
        sV_stage = stage_base + Int32(self.cfg.k_stage_bytes)
        ld_dist = 2
        early = 4

        def load_step(step):
            if cutlass.const_expr(step[0] == 0):
                vf, dp = step[1], step[2]
                return ptx_ldmatrix(
                    sV_stage
                    + (Int32(vf * 32) + v_row_in_32) * Int32(128)
                    + (Int32(dp * 16) ^ v_swz_bits),
                    True,
                )
            ks, kp_i = step[1], step[2]
            col = (Int32((ks & 3) * 32) + k_col_sub) ^ r_k_swz
            return ptx_ldmatrix(
                sK_stage
                + Int32((ks >> 2) * 16384)
                + (Int32(kp_i * 16) + k_row_in_16) * Int32(128)
                + col,
                False,
            )

        if cutlass.const_expr(do_qk):
            if cutlass.const_expr(self.cfg.is_int8_qk):
                s_acc.fill(0)
            else:
                s_acc.fill(0.0)

        mbar_wait(fbar_addr, ph)
        frags = [None] * len(steps)
        for idx in cutlass.range_constexpr(ld_dist):
            frags[idx] = load_step(steps[idx])

        bar_sync_64(bid_wait)
        for idx in cutlass.range_constexpr(len(steps)):
            if cutlass.const_expr(idx == len(steps) - early):
                if pass_on_turn != Int32(0):
                    bar_arrive_64(bid_pass)
            if cutlass.const_expr(idx + ld_dist < len(steps)):
                frags[idx + ld_dist] = load_step(steps[idx + ld_dist])
            f0, f1, f2, f3 = frags[idx]
            frags[idx] = None
            step = steps[idx]
            if cutlass.const_expr(step[0] == 0):
                vf, d_pair = step[1], step[2]
                p0 = p_regs[vf * 4 + 0]
                p1 = p_regs[vf * 4 + 1]
                p2 = p_regs[vf * 4 + 2]
                p3 = p_regs[vf * 4 + 3]
                o0 = d_pair * 8
                r0, r1, r2, r3 = ptx_mma_sync(
                    p0,
                    p1,
                    p2,
                    p3,
                    f0,
                    f2,
                    o_regs[o0 + 0],
                    o_regs[o0 + 1],
                    o_regs[o0 + 2],
                    o_regs[o0 + 3],
                    "e4m3",
                )
                o_regs[o0 + 0] = r0
                o_regs[o0 + 1] = r1
                o_regs[o0 + 2] = r2
                o_regs[o0 + 3] = r3
                o1 = o0 + 4
                r4, r5, r6, r7 = ptx_mma_sync(
                    p0,
                    p1,
                    p2,
                    p3,
                    f1,
                    f3,
                    o_regs[o1 + 0],
                    o_regs[o1 + 1],
                    o_regs[o1 + 2],
                    o_regs[o1 + 3],
                    "e4m3",
                )
                o_regs[o1 + 0] = r4
                o_regs[o1 + 1] = r5
                o_regs[o1 + 2] = r6
                o_regs[o1 + 3] = r7
            else:
                ks, k_pair = step[1], step[2]
                a0 = q_frags[ks * 4 + 0]
                a1 = q_frags[ks * 4 + 1]
                a2 = q_frags[ks * 4 + 2]
                a3 = q_frags[ks * 4 + 3]
                n0 = k_pair * 8
                d0, d1, d2, d3 = ptx_mma_sync(
                    a0,
                    a1,
                    a2,
                    a3,
                    f0,
                    f1,
                    s_acc[n0 + 0],
                    s_acc[n0 + 1],
                    s_acc[n0 + 2],
                    s_acc[n0 + 3],
                    self.cfg.qk_kind,
                )
                s_acc[n0 + 0] = d0
                s_acc[n0 + 1] = d1
                s_acc[n0 + 2] = d2
                s_acc[n0 + 3] = d3
                n1 = n0 + 4
                d4, d5, d6, d7 = ptx_mma_sync(
                    a0,
                    a1,
                    a2,
                    a3,
                    f2,
                    f3,
                    s_acc[n1 + 0],
                    s_acc[n1 + 1],
                    s_acc[n1 + 2],
                    s_acc[n1 + 3],
                    self.cfg.qk_kind,
                )
                s_acc[n1 + 0] = d4
                s_acc[n1 + 1] = d5
                s_acc[n1 + 2] = d6
                s_acc[n1 + 3] = d7

    @cute.jit
    def _run_softmax(
        self,
        s_acc,
        o_regs,
        p_regs,
        tile_idx: Int32,
        tile_scale: Float32,
        qlane: Int32,
        m0: Float32,
        m1: Float32,
        row_sum0: Float32,
        row_sum1: Float32,
        ms0_lo: Float32,
        ms1_lo: Float32,
        ms0_hi: Float32,
        ms1_hi: Float32,
        *,
        is_first: cutlass.Constexpr[bool],
        mask_len: cutlass.Constexpr[int],
    ) -> tuple[
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
    ]:
        """Run online softmax, FP32 ExpCast, SIMT FP16x2 row sum, and guarded O rescale."""
        if cutlass.const_expr(self.cfg.is_int8_qk):
            if cutlass.const_expr(mask_len > 0):
                for nt in cutlass.range_constexpr(16):
                    k_even = Int32(nt * 8) + ((qlane << Int32(1)) ^ Int32((nt & 1) * 4))
                    if k_even >= Int32(mask_len):
                        s_acc[nt * 4 + 0] = Int32(-2147483648)
                        s_acc[nt * 4 + 2] = Int32(-2147483648)
                    if k_even + Int32(1) >= Int32(mask_len):
                        s_acc[nt * 4 + 1] = Int32(-2147483648)
                        s_acc[nt * 4 + 3] = Int32(-2147483648)
            r0 = [
                max(
                    max(s_acc[b * 16 + 0], s_acc[b * 16 + 1]),
                    max(s_acc[b * 16 + 4], s_acc[b * 16 + 5]),
                )
                for b in range(4)
            ]
            r0_b = [
                max(
                    max(s_acc[b * 16 + 8], s_acc[b * 16 + 9]),
                    max(s_acc[b * 16 + 12], s_acc[b * 16 + 13]),
                )
                for b in range(4)
            ]
            lm0_i = max(
                max(max(r0[0], r0_b[0]), max(r0[1], r0_b[1])),
                max(max(r0[2], r0_b[2]), max(r0[3], r0_b[3])),
            )
            r1 = [
                max(
                    max(s_acc[b * 16 + 2], s_acc[b * 16 + 3]),
                    max(s_acc[b * 16 + 6], s_acc[b * 16 + 7]),
                )
                for b in range(4)
            ]
            r1_b = [
                max(
                    max(s_acc[b * 16 + 10], s_acc[b * 16 + 11]),
                    max(s_acc[b * 16 + 14], s_acc[b * 16 + 15]),
                )
                for b in range(4)
            ]
            lm1_i = max(
                max(max(r1[0], r1_b[0]), max(r1[1], r1_b[1])),
                max(max(r1[2], r1_b[2]), max(r1[3], r1_b[3])),
            )
            rm0_i, rm1_i = dual_i32_group4_max(lm0_i, lm1_i)
            rm0 = Float32(rm0_i)
            rm1 = Float32(rm1_i)
            tm0 = ceil_eighth(rm0 * tile_scale)
            tm1 = ceil_eighth(rm1 * tile_scale)
        else:
            if cutlass.const_expr(mask_len > 0):
                for nt in cutlass.range_constexpr(16):
                    k_even = Int32(nt * 8) + ((qlane << Int32(1)) ^ Int32((nt & 1) * 4))
                    if k_even >= Int32(mask_len):
                        s_acc[nt * 4 + 0] = Float32(-math.inf)
                        s_acc[nt * 4 + 2] = Float32(-math.inf)
                    if k_even + Int32(1) >= Int32(mask_len):
                        s_acc[nt * 4 + 1] = Float32(-math.inf)
                        s_acc[nt * 4 + 3] = Float32(-math.inf)
            r0 = [
                cute.arch.fmax(
                    cute.arch.fmax(s_acc[b * 16 + 0], s_acc[b * 16 + 1]),
                    cute.arch.fmax(s_acc[b * 16 + 4], s_acc[b * 16 + 5]),
                )
                for b in range(4)
            ]
            r0_b = [
                cute.arch.fmax(
                    cute.arch.fmax(s_acc[b * 16 + 8], s_acc[b * 16 + 9]),
                    cute.arch.fmax(s_acc[b * 16 + 12], s_acc[b * 16 + 13]),
                )
                for b in range(4)
            ]
            lm0 = cute.arch.fmax(
                cute.arch.fmax(
                    cute.arch.fmax(r0[0], r0_b[0]), cute.arch.fmax(r0[1], r0_b[1])
                ),
                cute.arch.fmax(
                    cute.arch.fmax(r0[2], r0_b[2]), cute.arch.fmax(r0[3], r0_b[3])
                ),
            )
            r1 = [
                cute.arch.fmax(
                    cute.arch.fmax(s_acc[b * 16 + 2], s_acc[b * 16 + 3]),
                    cute.arch.fmax(s_acc[b * 16 + 6], s_acc[b * 16 + 7]),
                )
                for b in range(4)
            ]
            r1_b = [
                cute.arch.fmax(
                    cute.arch.fmax(s_acc[b * 16 + 10], s_acc[b * 16 + 11]),
                    cute.arch.fmax(s_acc[b * 16 + 14], s_acc[b * 16 + 15]),
                )
                for b in range(4)
            ]
            lm1 = cute.arch.fmax(
                cute.arch.fmax(
                    cute.arch.fmax(r1[0], r1_b[0]), cute.arch.fmax(r1[1], r1_b[1])
                ),
                cute.arch.fmax(
                    cute.arch.fmax(r1[2], r1_b[2]), cute.arch.fmax(r1[3], r1_b[3])
                ),
            )
            rm0, rm1 = dual_f32_group4_max(lm0, lm1)
            tm0 = ceil_eighth(rm0 * tile_scale)
            tm1 = ceil_eighth(rm1 * tile_scale)

        if cutlass.const_expr(is_first):
            new_m0 = tm0
            new_m1 = tm1
        else:
            new_m0 = cute.arch.fmax(m0, tm0)
            new_m1 = cute.arch.fmax(m1, tm1)

        # Pack FP32 ExpCast directly into p_regs before rescaling O so s_acc dies first.
        code_scale = tile_scale * Float32(E4M3_CODES_PER_OCTAVE)
        large_m = cute.arch.vote_any_sync(
            (
                cute.arch.fmax(new_m0, Float32(0.0) - new_m0)
                > Float32(_LARGE_M_THRESHOLD)
            )
            | (
                cute.arch.fmax(new_m1, Float32(0.0) - new_m1)
                > Float32(_LARGE_M_THRESHOLD)
            )
        ) != Int32(0)
        if large_m:
            shift0 = (rm0 * tile_scale - new_m0) * Float32(
                E4M3_CODES_PER_OCTAVE
            ) + Float32(VC_EXPCAST_CODE_BIAS)
            shift1 = (rm1 * tile_scale - new_m1) * Float32(
                E4M3_CODES_PER_OCTAVE
            ) + Float32(VC_EXPCAST_CODE_BIAS)
            for vf in cutlass.range_constexpr(4):
                for half in cutlass.range_constexpr(2):
                    nt0 = vf * 4 + half * 2
                    nt1 = nt0 + 1
                    a0 = f32x2_shift_fma_clamp128(
                        Float32(s_acc[nt0 * 4 + 0]),
                        Float32(s_acc[nt0 * 4 + 1]),
                        rm0,
                        code_scale,
                        shift0,
                    )
                    a1 = f32x2_shift_fma_clamp128(
                        Float32(s_acc[nt1 * 4 + 0]),
                        Float32(s_acc[nt1 * 4 + 1]),
                        rm0,
                        code_scale,
                        shift0,
                    )
                    b0 = f32x2_shift_fma_clamp128(
                        Float32(s_acc[nt0 * 4 + 2]),
                        Float32(s_acc[nt0 * 4 + 3]),
                        rm1,
                        code_scale,
                        shift1,
                    )
                    b1 = f32x2_shift_fma_clamp128(
                        Float32(s_acc[nt1 * 4 + 2]),
                        Float32(s_acc[nt1 * 4 + 3]),
                        rm1,
                        code_scale,
                        shift1,
                    )
                    if cutlass.const_expr(mask_len > 0):
                        m_a = tail_pair_mask(
                            Int32(nt0 * 8)
                            + ((qlane << Int32(1)) ^ Int32((nt0 & 1) * 4)),
                            Int32(mask_len),
                        )
                        m_b = tail_pair_mask(
                            Int32(nt1 * 8)
                            + ((qlane << Int32(1)) ^ Int32((nt1 & 1) * 4)),
                            Int32(mask_len),
                        )
                        a0, a1, b0, b1 = a0 & m_a, a1 & m_b, b0 & m_a, b1 & m_b
                    p_regs[nt0] = cute.arch.prmt(a0, a1, Int32(0x6420))
                    p_regs[nt1] = cute.arch.prmt(b0, b1, Int32(0x6420))
        else:
            code_bias0 = (Float32(0.0) - new_m0) * Float32(
                E4M3_CODES_PER_OCTAVE
            ) + Float32(VC_EXPCAST_CODE_BIAS)
            code_bias1 = (Float32(0.0) - new_m1) * Float32(
                E4M3_CODES_PER_OCTAVE
            ) + Float32(VC_EXPCAST_CODE_BIAS)
            for vf in cutlass.range_constexpr(4):
                for half in cutlass.range_constexpr(2):
                    nt0 = vf * 4 + half * 2
                    nt1 = nt0 + 1
                    a0 = f32x2_fma_clamp128(
                        Float32(s_acc[nt0 * 4 + 0]),
                        Float32(s_acc[nt0 * 4 + 1]),
                        code_scale,
                        code_bias0,
                    )
                    a1 = f32x2_fma_clamp128(
                        Float32(s_acc[nt1 * 4 + 0]),
                        Float32(s_acc[nt1 * 4 + 1]),
                        code_scale,
                        code_bias0,
                    )
                    b0 = f32x2_fma_clamp128(
                        Float32(s_acc[nt0 * 4 + 2]),
                        Float32(s_acc[nt0 * 4 + 3]),
                        code_scale,
                        code_bias1,
                    )
                    b1 = f32x2_fma_clamp128(
                        Float32(s_acc[nt1 * 4 + 2]),
                        Float32(s_acc[nt1 * 4 + 3]),
                        code_scale,
                        code_bias1,
                    )
                    if cutlass.const_expr(mask_len > 0):
                        m_a = tail_pair_mask(
                            Int32(nt0 * 8)
                            + ((qlane << Int32(1)) ^ Int32((nt0 & 1) * 4)),
                            Int32(mask_len),
                        )
                        m_b = tail_pair_mask(
                            Int32(nt1 * 8)
                            + ((qlane << Int32(1)) ^ Int32((nt1 & 1) * 4)),
                            Int32(mask_len),
                        )
                        a0, a1, b0, b1 = a0 & m_a, a1 & m_b, b0 & m_a, b1 & m_b
                    p_regs[nt0] = cute.arch.prmt(a0, a1, Int32(0x6420))
                    p_regs[nt1] = cute.arch.prmt(b0, b1, Int32(0x6420))

        if cutlass.const_expr(not is_first):
            do_rescale = Int32(
                cute.arch.vote_any_sync((new_m0 != m0) | (new_m1 != m1)) != Int32(0)
            )
            o_out, acc_scale0, acc_scale1 = rescale_o_branch(
                [o_regs[i] for i in range(64)],
                m0 - new_m0,
                m1 - new_m1,
                do_rescale,
            )
            for i in cutlass.range_constexpr(64):
                o_regs[i] = o_out[i]
            row_sum0 = row_sum0 * acc_scale0
            row_sum1 = row_sum1 * acc_scale1
            if cutlass.const_expr(self.cfg.demean):
                ms0_lo = ms0_lo * acc_scale0
                ms0_hi = ms0_hi * acc_scale0
                ms1_lo = ms1_lo * acc_scale1
                ms1_hi = ms1_hi * acc_scale1

        tile_sum0 = e4m3x4_rowsum_f32(
            p_regs[0],
            p_regs[2],
            p_regs[4],
            p_regs[6],
            p_regs[8],
            p_regs[10],
            p_regs[12],
            p_regs[14],
        )
        tile_sum1 = e4m3x4_rowsum_f32(
            p_regs[1],
            p_regs[3],
            p_regs[5],
            p_regs[7],
            p_regs[9],
            p_regs[11],
            p_regs[13],
            p_regs[15],
        )

        if cutlass.const_expr(self.cfg.repair_tiles > 0):
            is_repair = (tile_idx >= Int32(self.cfg.num_whole)) & (
                tile_idx < Int32(self.cfg.num_whole + self.cfg.repair_tiles)
            )
            if not is_repair:
                row_sum0 = row_sum0 + tile_sum0
                row_sum1 = row_sum1 + tile_sum1
        else:
            row_sum0 = row_sum0 + tile_sum0
            row_sum1 = row_sum1 + tile_sum1

        if cutlass.const_expr(self.cfg.demean):
            slot_in_8 = tile_idx & Int32(7)
            if slot_in_8 == qlane:
                ms0_lo = tile_sum0
                ms1_lo = tile_sum1
            if slot_in_8 == qlane + Int32(4):
                ms0_hi = tile_sum0
                ms1_hi = tile_sum1

        return (
            new_m0,
            new_m1,
            row_sum0,
            row_sum1,
            ms0_lo,
            ms1_lo,
            ms0_hi,
            ms1_hi,
        )

    @cute.jit
    def _run_work_tile(
        self,
        cta_tile: Int32,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        qlane: Int32,
        sp,
        smem_base: Int32,
        q: cute.Tensor,
        out: cute.Tensor,
        scale_log2: Float32,
        output_scale: cute.Tensor,
        vc_mu: cute.Tensor | None,
        vc_q_scale: cute.Tensor | None,
        vc_k_scale: cute.Tensor | None,
        tma_atom_k: cute.CopyAtom,
        tma_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_v: cute.Tensor,
    ) -> None:
        num_q_tiles = Int32(self.cfg.num_q_tiles)
        num_heads = Int32(self.cfg.num_heads)
        qt = cta_tile % num_q_tiles
        bh = cta_tile // num_q_tiles
        hh = bh % num_heads
        bb = bh // num_heads

        grp = warp >> Int32(2)
        pair = warp & Int32(3)
        bid_wait = Int32(1) + pair + (grp << Int32(2))
        bid_pass = Int32(5) + pair - (grp << Int32(2))
        m_ld = lane >> Int32(3)
        r_ld = lane & Int32(7)

        kv_base = smem_base + Int32(self.smem["kv"])
        fbar_base = smem_base + Int32(self.smem["fbar"])
        cnt_base = smem_base + Int32(self.smem["cnt"])

        if cutlass.const_expr(self.cfg.is_bf16_qk):
            sK_view = cute.make_tensor(
                sp + self.smem["kv"],
                cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3),
                    0,
                    cute.make_layout(
                        (128, KT, 2, self.stages),
                        stride=(1, 128, 16384, self.stage_bytes),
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
                sp + self.smem["kv"],
                cute.make_composed_layout(
                    cute.make_swizzle(3, 4, 3),
                    0,
                    cute.make_layout(
                        (128, KT, self.stages),
                        stride=(1, 128, self.stage_bytes),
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
            sp + self.smem["kv"] + self.cfg.k_stage_bytes,
            cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout(
                    (128, KT, self.stages),
                    stride=(1, 128, self.stage_bytes),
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
        fbar_ptr = cute.recast_ptr(sp + self.smem["fbar"], dtype=Int64)

        if tidx == Int32(0):
            for st in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64, fbar_base + Int32(st * 8), cutlass.AddressSpace.smem
                    ),
                    1,
                )
                cutlass.inttoptr(
                    cnt_base + Int32(st * 4), mem_space=3, dtype=Int32
                ).store(Int32(0), alignment=4)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        # Issue initial ring stages on warp 4 while all warps load Q fragments.
        if warp == Int32(4):
            for st in cutlass.range_constexpr(self.stages):
                if cutlass.const_expr(st <= self.cfg.num_total_tiles):
                    self._issue_stage(
                        Int32(st),
                        Int32(st),
                        lane,
                        fbar_base,
                        fbar_ptr,
                        tma_atom_k,
                        tKgK,
                        tKsK,
                        tma_atom_v,
                        tVgV,
                        tVsV,
                    )

        qk_k_steps = 8 if self.cfg.is_bf16_qk else 4
        q_frags = cute.make_rmem_tensor(cute.make_layout(qk_k_steps * 4), Int32)
        q_base_ptr = Int64(q.iterator.toint())
        q_row_stride_bytes = Int64(
            self.cfg.num_heads * HEAD_DIM * self.cfg.k_elem_bytes
        )
        q_batch_stride_bytes = Int64(self.cfg.seq_len_q) * q_row_stride_bytes
        q_head_off_bytes = Int64(hh) * Int64(HEAD_DIM * self.cfg.k_elem_bytes)
        q_row0 = qt * Int32(QT) + warp * Int32(16) + g
        q_row1 = q_row0 + Int32(8)
        q_row0_valid = q_row0 < Int32(self.cfg.seq_len_q)
        q_row1_valid = q_row1 < Int32(self.cfg.seq_len_q)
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

        row_scale = scale_log2
        if cutlass.const_expr(self.cfg.is_qk8):
            q_slot = bb * num_q_tiles + qt
            row_scale = row_scale * Float32(vc_q_scale[(hh, q_slot)])

        k_scale_base = bb * Int32(self.cfg.num_total_tiles)
        k_scale_ptr = Int64(0)
        if cutlass.const_expr(self.cfg.is_qk8):
            k_scale_ptr = Int64(vc_k_scale.iterator.toint()) + Int64(
                hh * vc_k_scale.shape[1] + k_scale_base
            ) * Int64(4)

        mu_head_base = Int64(0)
        if cutlass.const_expr(self.cfg.demean):
            mu_head_base = Int64(vc_mu.iterator.toint()) + (
                (Int64(bb) * Int64(self.cfg.num_heads) + Int64(hh))
                * Int64(self.cfg.num_mu_groups)
            ) * Int64(2 * MU_OPERAND_BYTES)
        mu_g_off = Int64((g << Int32(4)) + (qlane << Int32(2)))

        # Apply k -> k ^ ((k & 8) >> 1) to both sK and sV for 0 SMEM bank conflicts.
        r_k = r_ld ^ ((m_ld & Int32(2)) << Int32(1))
        r_k_swz = r_k << Int32(4)
        k_row_in_16 = ((m_ld >> Int32(1)) << Int32(3)) + r_k
        k_col_sub = (m_ld & Int32(1)) << Int32(4)

        v_k16 = lane & Int32(15)
        v_row_log = (
            (lane & Int32(16))
            + ((v_k16 >> Int32(2)) << Int32(1))
            + (v_k16 & Int32(1))
            + (((v_k16 & Int32(3)) >> Int32(1)) << Int32(3))
        )
        v_row_in_32 = v_row_log ^ ((v_row_log & Int32(8)) >> Int32(1))
        v_swz_bits = (v_row_in_32 & Int32(7)) << Int32(4)

        o_regs = cute.make_rmem_tensor(cute.make_layout(64), Float32)
        o_regs.fill(0.0)
        p_regs = cute.make_rmem_tensor(cute.make_layout(16), Int32)
        if cutlass.const_expr(self.cfg.is_int8_qk):
            s_acc = cute.make_rmem_tensor(cute.make_layout(64), Int32)
        else:
            s_acc = cute.make_rmem_tensor(cute.make_layout(64), Float32)

        m0 = Float32(-math.inf)
        m1 = Float32(-math.inf)
        row_sum0 = Float32(0.0)
        row_sum1 = Float32(0.0)
        ms0_lo = Float32(0.0)
        ms1_lo = Float32(0.0)
        ms0_hi = Float32(0.0)
        ms1_hi = Float32(0.0)

        # Grant initial MMA turn to warps 0..3.
        if grp != Int32(0):
            bar_arrive_64(bid_pass)

        # Phase 0: QK(0) + Softmax(0).
        self._run_mma_phase(
            q_frags,
            o_regs,
            p_regs,
            s_acc,
            kv_base,
            fbar_base,
            Int32(0),
            bid_wait,
            bid_pass,
            k_row_in_16,
            k_col_sub,
            r_k_swz,
            v_row_in_32,
            v_swz_bits,
            do_pv=False,
            do_qk=True,
            pass_on_turn=Int32(1),
        )
        old0 = atom_add_smem_lane0(cnt_base, lane)
        ts0 = row_scale
        if cutlass.const_expr(self.cfg.is_qk8):
            ts0 = row_scale * cutlass.inttoptr(
                k_scale_ptr, mem_space=1, dtype=Float32
            ).load(alignment=4, is_invariant=True)
        tile0_mask_len = (
            self.cfg.repair_tail_len
            if (self.cfg.has_repair_tail and self.cfg.repair_tail_tile == 0)
            else (
                self.cfg.tail_len
                if (self.cfg.has_tail and self.cfg.num_total_tiles == 1)
                else 0
            )
        )
        m0, m1, row_sum0, row_sum1, ms0_lo, ms1_lo, ms0_hi, ms1_hi = self._run_softmax(
            s_acc,
            o_regs,
            p_regs,
            Int32(0),
            ts0,
            qlane,
            m0,
            m1,
            row_sum0,
            row_sum1,
            ms0_lo,
            ms1_lo,
            ms0_hi,
            ms1_hi,
            is_first=True,
            mask_len=tile0_mask_len,
        )
        if cutlass.const_expr(self.stages <= self.cfg.num_total_tiles):
            if (old0 & Int32(7)) == Int32(7):
                cute.arch.fence_proxy("async.shared", space="cta")
                self._issue_stage(
                    Int32(0),
                    Int32(self.stages),
                    lane,
                    fbar_base,
                    fbar_ptr,
                    tma_atom_k,
                    tKgK,
                    tKsK,
                    tma_atom_v,
                    tVgV,
                    tVsV,
                )

        # Phases 1 .. num_body_tiles - 1 (partial repair / KV tail tiles peeled out).
        stage = Int32(1)
        ph = Int32(0)
        peel_repair_tail = (
            self.cfg.has_repair_tail
            and self.cfg.has_tail
            and self.cfg.repair_tail_tile > 0
        )
        peel_last = (
            self.cfg.has_tail or self.cfg.has_repair_tail
        ) and self.cfg.num_total_tiles > 1
        last_mask_len = (
            self.cfg.tail_len if self.cfg.has_tail else self.cfg.repair_tail_len
        )
        num_body_tiles = (
            self.cfg.num_total_tiles
            - (1 if peel_last else 0)
            - (1 if peel_repair_tail else 0)
        )
        n_stages = Int32(self.stages)

        for k in cutlass.range(1, num_body_tiles, unroll=1):
            self._run_mma_phase(
                q_frags,
                o_regs,
                p_regs,
                s_acc,
                kv_base + stage * Int32(self.stage_bytes),
                fbar_base + stage * Int32(8),
                ph,
                bid_wait,
                bid_pass,
                k_row_in_16,
                k_col_sub,
                r_k_swz,
                v_row_in_32,
                v_swz_bits,
                do_pv=True,
                do_qk=True,
                pass_on_turn=Int32(1),
            )
            old_c = atom_add_smem_lane0(cnt_base + stage * Int32(4), lane)
            if cutlass.const_expr(self.cfg.demean):
                do_mean = Int32((k & Int32(7)) == Int32(0))
                self._run_mean_l1(
                    o_regs,
                    mu_head_base,
                    (k >> Int32(3)) - Int32(1),
                    mu_g_off,
                    ms0_lo,
                    ms1_lo,
                    ms0_hi,
                    ms1_hi,
                    do_mean,
                )
                if do_mean != Int32(0):
                    ms0_lo = Float32(0.0)
                    ms1_lo = Float32(0.0)
                    ms0_hi = Float32(0.0)
                    ms1_hi = Float32(0.0)
            tile_scale = row_scale
            if cutlass.const_expr(self.cfg.is_qk8):
                tile_scale = row_scale * cutlass.inttoptr(
                    k_scale_ptr + Int64(k) * Int64(4), mem_space=1, dtype=Float32
                ).load(alignment=4, is_invariant=True)
            m0, m1, row_sum0, row_sum1, ms0_lo, ms1_lo, ms0_hi, ms1_hi = (
                self._run_softmax(
                    s_acc,
                    o_regs,
                    p_regs,
                    k,
                    tile_scale,
                    qlane,
                    m0,
                    m1,
                    row_sum0,
                    row_sum1,
                    ms0_lo,
                    ms1_lo,
                    ms0_hi,
                    ms1_hi,
                    is_first=False,
                    mask_len=0,
                )
            )
            if (old_c & Int32(7)) == Int32(7):
                next_phase = k + n_stages
                if next_phase <= Int32(self.cfg.num_total_tiles):
                    cute.arch.fence_proxy("async.shared", space="cta")
                    self._issue_stage(
                        stage,
                        next_phase,
                        lane,
                        fbar_base,
                        fbar_ptr,
                        tma_atom_k,
                        tKgK,
                        tKsK,
                        tma_atom_v,
                        tVgV,
                        tVsV,
                    )
            stage = stage + Int32(1)
            if stage == n_stages:
                stage = Int32(0)
                ph = ph ^ Int32(1)

        # Peeled partial repair phase k = N - 2 when both repair tail and KV tail exist.
        if cutlass.const_expr(peel_repair_tail):
            k_rep = Int32(self.cfg.num_total_tiles - 2)
            self._run_mma_phase(
                q_frags,
                o_regs,
                p_regs,
                s_acc,
                kv_base + stage * Int32(self.stage_bytes),
                fbar_base + stage * Int32(8),
                ph,
                bid_wait,
                bid_pass,
                k_row_in_16,
                k_col_sub,
                r_k_swz,
                v_row_in_32,
                v_swz_bits,
                do_pv=True,
                do_qk=True,
                pass_on_turn=Int32(1),
            )
            old_r = atom_add_smem_lane0(cnt_base + stage * Int32(4), lane)
            ts_rep = row_scale
            if cutlass.const_expr(self.cfg.is_qk8):
                ts_rep = row_scale * cutlass.inttoptr(
                    k_scale_ptr + Int64(k_rep) * Int64(4), mem_space=1, dtype=Float32
                ).load(alignment=4, is_invariant=True)
            m0, m1, row_sum0, row_sum1, ms0_lo, ms1_lo, ms0_hi, ms1_hi = (
                self._run_softmax(
                    s_acc,
                    o_regs,
                    p_regs,
                    k_rep,
                    ts_rep,
                    qlane,
                    m0,
                    m1,
                    row_sum0,
                    row_sum1,
                    ms0_lo,
                    ms1_lo,
                    ms0_hi,
                    ms1_hi,
                    is_first=False,
                    mask_len=self.cfg.repair_tail_len,
                )
            )
            if (old_r & Int32(7)) == Int32(7):
                next_phase = k_rep + n_stages
                if next_phase <= Int32(self.cfg.num_total_tiles):
                    cute.arch.fence_proxy("async.shared", space="cta")
                    self._issue_stage(
                        stage,
                        next_phase,
                        lane,
                        fbar_base,
                        fbar_ptr,
                        tma_atom_k,
                        tKgK,
                        tKsK,
                        tma_atom_v,
                        tVgV,
                        tVsV,
                    )
            stage = stage + Int32(1)
            if stage == n_stages:
                stage = Int32(0)
                ph = ph ^ Int32(1)

        # Peeled final phase k = N - 1 for partial KV tail or partial repair tail.
        if cutlass.const_expr(peel_last):
            k_tail = Int32(self.cfg.num_total_tiles - 1)
            self._run_mma_phase(
                q_frags,
                o_regs,
                p_regs,
                s_acc,
                kv_base + stage * Int32(self.stage_bytes),
                fbar_base + stage * Int32(8),
                ph,
                bid_wait,
                bid_pass,
                k_row_in_16,
                k_col_sub,
                r_k_swz,
                v_row_in_32,
                v_swz_bits,
                do_pv=True,
                do_qk=True,
                pass_on_turn=Int32(1),
            )
            old_t = atom_add_smem_lane0(cnt_base + stage * Int32(4), lane)
            if cutlass.const_expr(
                self.cfg.demean and ((self.cfg.num_total_tiles - 1) & 7) == 0
            ):
                self._run_mean_l1(
                    o_regs,
                    mu_head_base,
                    Int32(((self.cfg.num_total_tiles - 1) >> 3) - 1),
                    mu_g_off,
                    ms0_lo,
                    ms1_lo,
                    ms0_hi,
                    ms1_hi,
                    Int32(1),
                )
                ms0_lo = Float32(0.0)
                ms1_lo = Float32(0.0)
                ms0_hi = Float32(0.0)
                ms1_hi = Float32(0.0)
            ts_tail = row_scale
            if cutlass.const_expr(self.cfg.is_qk8):
                ts_tail = row_scale * cutlass.inttoptr(
                    k_scale_ptr + Int64(k_tail) * Int64(4), mem_space=1, dtype=Float32
                ).load(alignment=4, is_invariant=True)
            m0, m1, row_sum0, row_sum1, ms0_lo, ms1_lo, ms0_hi, ms1_hi = (
                self._run_softmax(
                    s_acc,
                    o_regs,
                    p_regs,
                    k_tail,
                    ts_tail,
                    qlane,
                    m0,
                    m1,
                    row_sum0,
                    row_sum1,
                    ms0_lo,
                    ms1_lo,
                    ms0_hi,
                    ms1_hi,
                    is_first=False,
                    mask_len=last_mask_len,
                )
            )
            if (old_t & Int32(7)) == Int32(7):
                next_phase = k_tail + n_stages
                if next_phase <= Int32(self.cfg.num_total_tiles):
                    cute.arch.fence_proxy("async.shared", space="cta")
                    self._issue_stage(
                        stage,
                        next_phase,
                        lane,
                        fbar_base,
                        fbar_ptr,
                        tma_atom_k,
                        tKgK,
                        tKsK,
                        tma_atom_v,
                        tVgV,
                        tVsV,
                    )
            stage = stage + Int32(1)
            if stage == n_stages:
                stage = Int32(0)
                ph = ph ^ Int32(1)

        # Final phase k = N: PV(N - 1) and final mean step. Only grp 0 passes turn.
        self._run_mma_phase(
            q_frags,
            o_regs,
            p_regs,
            s_acc,
            kv_base + stage * Int32(self.stage_bytes),
            fbar_base + stage * Int32(8),
            ph,
            bid_wait,
            bid_pass,
            k_row_in_16,
            k_col_sub,
            r_k_swz,
            v_row_in_32,
            v_swz_bits,
            do_pv=True,
            do_qk=False,
            pass_on_turn=Int32(grp == Int32(0)),
        )
        if cutlass.const_expr(self.cfg.demean):
            self._run_mean_l1(
                o_regs,
                mu_head_base,
                Int32((self.cfg.num_total_tiles - 1) >> 3),
                mu_g_off,
                ms0_lo,
                ms1_lo,
                ms0_hi,
                ms1_hi,
                Int32(1),
            )

        cute.arch.sync_threads()
        store_epilogue_rows(
            o_regs,
            row_sum0,
            row_sum1,
            output_scale,
            out,
            smem_base,
            warp,
            lane,
            g,
            qlane,
            qt,
            hh,
            bb,
            num_heads=self.cfg.num_heads,
            seq_len_q=self.cfg.seq_len_q,
            out_is_bf16=self.cfg.out_is_bf16,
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
        total_tiles: Int32,
    ) -> None:
        if cutlass.const_expr(self.cfg.enable_pdl):
            prims.griddepcontrol(kind=prims.GridDepAction.WAIT)

        tidx, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        g = lane >> Int32(2)
        qlane = lane & Int32(3)

        sp = cute.arch.get_dyn_smem(Uint8, alignment=1024)
        smem_base = Int32(sp.toint())

        if cutlass.const_expr(isinstance(softmax_scale, cute.Tensor)):
            scale_log2 = Float32(softmax_scale[Int32(0)]) * Float32(LOG2E)
        else:
            scale_log2 = Float32(softmax_scale)

        if cutlass.const_expr(self.cfg.is_persistent):
            grid_x, _, _ = cute.arch.grid_dim()
            cta_tile = cta_idx
            while cta_tile < total_tiles:
                self._run_work_tile(
                    cta_tile,
                    tidx,
                    warp,
                    lane,
                    g,
                    qlane,
                    sp,
                    smem_base,
                    q,
                    out,
                    scale_log2,
                    output_scale,
                    vc_mu,
                    vc_q_scale,
                    vc_k_scale,
                    tma_atom_k,
                    tma_k,
                    tma_atom_v,
                    tma_v,
                )
                cute.arch.sync_threads()
                cta_tile = cta_tile + grid_x
        else:
            self._run_work_tile(
                cta_idx,
                tidx,
                warp,
                lane,
                g,
                qlane,
                sp,
                smem_base,
                q,
                out,
                scale_log2,
                output_scale,
                vc_mu,
                vc_q_scale,
                vc_k_scale,
                tma_atom_k,
                tma_k,
                tma_atom_v,
                tma_v,
            )

        if cutlass.const_expr(self.cfg.enable_pdl):
            prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)


# ---------------------------------------------------------------------------
# Validation and ContextCompileSpec adapter
# ---------------------------------------------------------------------------
def _validate_vc_spec(compile_spec: Any) -> str:
    """Validate a VC-Attention context compile spec and return qk_kind."""
    if compile_spec.vc is None:
        raise ValueError("VC context compiler requires vc_config")
    if compile_spec.sage_scale_layout is not None:
        raise ValueError("vc_config cannot be combined with sage")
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


def compile_vc_context(compile_spec: Any):
    """Compile one SM90 or SM120 VC-Attention specialization."""
    qk_kind = _validate_vc_spec(compile_spec)
    device_index = compile_spec.device_index
    is_sm90 = torch.cuda.get_device_capability(device_index) == (9, 0)
    max_q_len = compile_spec.max_q_len
    max_seq_len_k = compile_spec.max_seq_len_k
    num_heads = compile_spec.num_qo_heads
    vc_cfg = compile_spec.vc
    vc_qk8 = qk_kind in ("e4m3", "int8")
    is_persistent = compile_spec.scheduler != "nonpersistent"

    with torch.cuda.device(device_index):
        max_active_clusters = get_max_active_clusters(1)

    qk_cutlass_dtype = context_cutlass_dtype(compile_spec.q_data_dtype)
    v_cutlass_dtype = context_cutlass_dtype(compile_spec.v_dtype)
    out_cutlass_dtype = context_cutlass_dtype(compile_spec.out_dtype)

    kernel_cls = VcWgmmaAttention if is_sm90 else VcWarpMmaAttention
    kernel = kernel_cls(
        qk_kind=qk_kind,
        out_is_bf16=compile_spec.out_dtype == torch.bfloat16,
        demean=vc_cfg.demean,
        repair_tokens=vc_cfg.repair_tokens,
        num_heads=num_heads,
        seq_len_q=max_q_len,
        seq_len_kv=max_seq_len_k,
        is_persistent=is_persistent,
        max_active_clusters=max_active_clusters,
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
            "context",
            f"vc_{qk_kind}",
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
            extra=(max_active_clusters,),
        )

    policy = (
        ("scheduler", compile_spec.scheduler),
        ("pairing", "query"),
        ("uniform_packed_lengths", False),
        ("causal_single_kv_tile", False),
        ("packed_dense_k_mask", False),
        ("vc_attention", True),
        ("cluster_ctas", 1),
    )
    return compiled, policy


__all__ = ["VcWgmmaAttention", "VcWarpMmaAttention", "compile_vc_context"]
