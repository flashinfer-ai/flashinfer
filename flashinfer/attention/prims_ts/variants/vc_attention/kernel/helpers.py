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

"""Shared constants, layout packers, and PTX/TMA/epilogue helpers for SM90 and SM120 VC-Attention."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op

from ....device.packing import pack_float2_to_bf16, pack_float2_to_fp16
from .. import VC_HEAD_DIM, VC_K_BLOCK_SIZE, VC_MEAN_GROUP_TILES

COMPILE_OPTIONS = "--enable-tvm-ffi --opt-level 3"
LOG2E = math.log2(math.e)

QT = 128
KT = VC_K_BLOCK_SIZE
HEAD_DIM = VC_HEAD_DIM
WARP_MMA_THREADS = 256
WGMMA_THREADS = 384  # 1 producer WG (128) + 2 compute WGs (256)
V_STAGE_BYTES = KT * HEAD_DIM
MU_OPERAND_BYTES = 4096
EP_ROW_STRIDE_BYTES = 272
WGMMA_O_ACC_BYTES = 256 * 64 * 4  # 64 KiB periodic FP32 promotion buffer for long KV
WGMMA_O_FLUSH_PERIOD = 8

_WGMMA_D_OPS = ",".join(f"${i}" for i in range(64))


@dataclass(frozen=True)
class VcProblem:
    """Compile-time problem shape and recipe shared by SM90 and SM120 VC kernels."""

    qk_kind: str
    out_is_bf16: bool
    demean: bool
    repair_tiles: int
    num_heads: int
    seq_len_q: int
    seq_len_kv: int
    is_persistent: bool
    max_active_clusters: int
    enable_pdl: bool

    @property
    def is_bf16_qk(self) -> bool:
        return self.qk_kind == "bf16"

    @property
    def is_int8_qk(self) -> bool:
        return self.qk_kind == "int8"

    @property
    def is_qk8(self) -> bool:
        return self.qk_kind in ("e4m3", "int8")

    @property
    def k_elem_bytes(self) -> int:
        return 2 if self.is_bf16_qk else 1

    @property
    def k_stage_bytes(self) -> int:
        return KT * HEAD_DIM * self.k_elem_bytes

    @property
    def kv_rows(self) -> int:
        if self.repair_tiles > 0:
            return ((self.seq_len_kv + KT - 1) // KT + self.repair_tiles) * KT
        return self.seq_len_kv

    @property
    def num_whole(self) -> int:
        return self.seq_len_kv // KT

    @property
    def tail_len(self) -> int:
        return self.seq_len_kv % KT

    @property
    def has_tail(self) -> bool:
        return self.tail_len > 0

    @property
    def num_total_tiles(self) -> int:
        return self.num_whole + self.repair_tiles + (1 if self.has_tail else 0)

    @property
    def num_q_tiles(self) -> int:
        return (self.seq_len_q + QT - 1) // QT

    @property
    def num_mu_ops(self) -> int:
        return (self.num_total_tiles + 7) // 8 if self.demean else 0

    @property
    def num_mu_groups(self) -> int:
        if not self.demean:
            return 0
        return (self.num_total_tiles + VC_MEAN_GROUP_TILES - 1) // VC_MEAN_GROUP_TILES


@dataclass(frozen=True)
class SmemLayout:
    """Packed dynamic SMEM byte offsets and total allocation size."""

    offsets: dict[str, int]
    total_bytes: int

    def __getitem__(self, key: str) -> int:
        return self.offsets[key]

    @classmethod
    def pack(cls, regions: list[tuple[str, int, int]], *, min_bytes: int) -> SmemLayout:
        offsets: dict[str, int] = {}
        cursor = 0
        for name, size, align in regions:
            if align > 1:
                cursor = (cursor + align - 1) // align * align
            offsets[name] = cursor
            cursor += size
        total = max((cursor + 15) // 16 * 16, min_bytes)
        return cls(offsets=offsets, total_bytes=total)


# ---------------------------------------------------------------------------
# SM90 WGMMA and bf16x2 softmax PTX helpers
# ---------------------------------------------------------------------------
@dsl_user_op
def wgmma_rs_asm(
    acc_vals,
    a0,
    a1,
    a2,
    a3,
    desc_b,
    *,
    acc_dtype,
    ptx_inst: str,
    loc=None,
    ip=None,
):
    """Emit a register-shared WGMMA step over a 64-register accumulator."""
    reg_cls = "f" if acc_dtype is Float32 else "r"
    elem_ty = T.f32() if acc_dtype is Float32 else T.i32()
    ret = ir.Type.parse("!llvm.struct<(" + ",".join([str(elem_ty)] * 64) + ")>")
    constraints = ",".join(
        [f"={reg_cls}"] * 64 + ["r", "r", "r", "r", "l"] + [str(i) for i in range(64)]
    )
    operands = [
        Int32(a0).ir_value(loc=loc, ip=ip),
        Int32(a1).ir_value(loc=loc, ip=ip),
        Int32(a2).ir_value(loc=loc, ip=ip),
        Int32(a3).ir_value(loc=loc, ip=ip),
        Int64(desc_b).ir_value(loc=loc, ip=ip),
    ] + [acc_dtype(x).ir_value(loc=loc, ip=ip) for x in acc_vals]
    struct_val = llvm.inline_asm(
        ret,
        operands,
        ptx_inst,
        constraints,
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        acc_dtype(llvm.extractvalue(elem_ty, struct_val, [i], loc=loc, ip=ip))
        for i in range(64)
    ]


@dsl_user_op
def wgmma_ss_ksteps_asm(
    acc_vals,
    desc_a_list,
    desc_b_list,
    *,
    acc_dtype,
    kind: str,
    loc=None,
    ip=None,
):
    """Emit all K-steps of an SS WGMMA in one asm block so ptxas pipelines them."""
    n_steps = len(desc_a_list)
    reg_cls = "f" if acc_dtype is Float32 else "r"
    elem_ty = T.f32() if acc_dtype is Float32 else T.i32()
    ret = ir.Type.parse("!llvm.struct<(" + ",".join([str(elem_ty)] * 64) + ")>")
    constraints = ",".join([f"={reg_cls}"] * 64 + ["l"] * (2 * n_steps))
    operands = [Int64(d).ir_value(loc=loc, ip=ip) for d in desc_a_list] + [
        Int64(d).ir_value(loc=loc, ip=ip) for d in desc_b_list
    ]
    lines = ["wgmma.fence.sync.aligned;"]
    for ks in range(n_steps):
        da_idx = 64 + ks
        db_idx = 64 + n_steps + ks
        scale_d = 0 if ks == 0 else 1
        if kind == "bf16":
            lines.append(
                f"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
                f"{{{_WGMMA_D_OPS}}}, ${da_idx}, ${db_idx}, {scale_d}, 1, 1, 0, 0;"
            )
        elif kind == "e4m3":
            lines.append(
                f"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
                f"{{{_WGMMA_D_OPS}}}, ${da_idx}, ${db_idx}, {scale_d}, 1, 1;"
            )
        else:
            lines.append(
                f"wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
                f"{{{_WGMMA_D_OPS}}}, ${da_idx}, ${db_idx}, {scale_d};"
            )
    lines.append("wgmma.commit_group.sync.aligned;")
    struct_val = llvm.inline_asm(
        ret,
        operands,
        "\n".join(lines),
        constraints,
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        acc_dtype(llvm.extractvalue(elem_ty, struct_val, [i], loc=loc, ip=ip))
        for i in range(64)
    ]


@dsl_user_op
def wgmma_rs_pv_asm(
    acc_vals,
    p_vals,
    desc_b_list,
    desc_ones,
    *,
    init_zero: bool,
    loc=None,
    ip=None,
):
    """Emit all 4 K-steps of E4M3 PV RS WGMMA and m64n8k32 row-sum back-to-back."""
    elem_ty = T.f32()
    ret = ir.Type.parse("!llvm.struct<(" + ",".join([str(elem_ty)] * 68) + ")>")
    constraints = ",".join(
        ["=f"] * 68 + ["r"] * 16 + ["l"] * 5 + [str(i) for i in range(64)]
    )
    operands = (
        [Int32(p).ir_value(loc=loc, ip=ip) for p in p_vals]
        + [Int64(d).ir_value(loc=loc, ip=ip) for d in desc_b_list]
        + [Int64(desc_ones).ir_value(loc=loc, ip=ip)]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in acc_vals]
    )
    r_ops = "$64,$65,$66,$67"
    p_base = 68
    b_base = 84
    ones_op = 88
    lines = ["wgmma.fence.sync.aligned;"]
    for vf in range(4):
        p0, p1, p2, p3 = (
            p_base + vf * 4,
            p_base + vf * 4 + 1,
            p_base + vf * 4 + 2,
            p_base + vf * 4 + 3,
        )
        db = b_base + vf
        scale_d = 0 if (init_zero and vf == 0) else 1
        lines.append(
            f"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
            f"{{{_WGMMA_D_OPS}}}, {{${p0},${p1},${p2},${p3}}}, ${db}, {scale_d}, 1, 1;"
        )
    for vf in range(4):
        p0, p1, p2, p3 = (
            p_base + vf * 4,
            p_base + vf * 4 + 1,
            p_base + vf * 4 + 2,
            p_base + vf * 4 + 3,
        )
        sd_r = 0 if vf == 0 else 1
        lines.append(
            f"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
            f"{{{r_ops}}}, {{${p0},${p1},${p2},${p3}}}, ${ones_op}, {sd_r}, 1, 1;"
        )
    lines.append("wgmma.commit_group.sync.aligned;")
    struct_val = llvm.inline_asm(
        ret,
        operands,
        "\n".join(lines),
        constraints,
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    out_o = [
        Float32(llvm.extractvalue(elem_ty, struct_val, [i], loc=loc, ip=ip))
        for i in range(64)
    ]
    rsum0 = Float32(llvm.extractvalue(elem_ty, struct_val, [64], loc=loc, ip=ip))
    rsum1 = Float32(llvm.extractvalue(elem_ty, struct_val, [66], loc=loc, ip=ip))
    return out_o, rsum0, rsum1


@cute.jit
def make_wgmma_desc(
    smem_addr: Int32,
    lbo: cutlass.Constexpr[int],
    sbo: cutlass.Constexpr[int],
    layout_type: cutlass.Constexpr[int],
) -> Int64:
    """Build a 64-bit Hopper WGMMA shared-memory matrix descriptor."""
    addr_field = Int64((smem_addr & Int32(0x3FFFF)) >> Int32(4))
    hi_const = (
        (((lbo & 0x3FFFF) >> 4) << 16)
        | (((sbo & 0x3FFFF) >> 4) << 32)
        | (layout_type << 62)
    )
    return addr_field | Int64(hi_const)


@cute.jit
def ptx_wgmma_rs(
    acc,
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    desc_b: Int64,
    kind: cutlass.Constexpr[str],
    scale_d: cutlass.Constexpr[int],
) -> None:
    """Issue one BF16 m64n128k16 register-shared WGMMA step into ``acc``."""
    ptx = (
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{" + _WGMMA_D_OPS + "}, {$64,$65,$66,$67}, $68, "
        f"{scale_d}, 1, 1, 0;\n"
        "wgmma.commit_group.sync.aligned;"
    )
    res = wgmma_rs_asm(
        [acc[i] for i in range(64)],
        a0,
        a1,
        a2,
        a3,
        desc_b,
        acc_dtype=Float32,
        ptx_inst=ptx,
    )
    for i in cutlass.range_constexpr(64):
        acc[i] = res[i]


@cute.jit
def ceil_eighth(x: Float32) -> Float32:
    """Round ``x`` up to the next multiple of 1/8 so ``-8*x + bias`` is exact in BF16."""
    return cute.arch.inline_ptx(
        """
        {
            .reg .f32 t;
            mul.f32 t, {$r0}, 0f41000000;
            cvt.rpi.f32.f32 t, t;
            mul.f32 {$w0}, t, 0f3E000000;
        }""",
        write_only_types=[Float32],
        read_only_args=[x],
    )


@cute.jit
def f32x2_to_bf16x2(a: Float32, b: Float32) -> Int32:
    """Pack two fp32 values into one bf16x2 word, ``a`` in the low half."""
    return cute.arch.inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[a, b],
    )


@cute.jit
def max_bf16x2(a: Int32, b: Int32) -> Int32:
    """Elementwise max of two packed bf16x2 words."""
    return cute.arch.inline_ptx(
        "max.bf16x2 {$w0}, {$r0}, {$r1};",
        write_only_types=[Int32],
        read_only_args=[a, b],
    )


@cute.jit
def dual_bf16x2_group4_max_f32(lm0_b: Int32, lm1_b: Int32) -> tuple[Float32, Float32]:
    """Interleaved 4-lane butterfly max on two bf16x2 words, unpacked to fp32."""
    return cute.arch.inline_ptx(
        """
        {
            .reg .b32 a0, a1, t0, t1;
            .reg .b16 l0, h0, l1, h1;
            shfl.sync.bfly.b32 t0, {$r0}, 1, 0x1f, 0xffffffff;
            shfl.sync.bfly.b32 t1, {$r1}, 1, 0x1f, 0xffffffff;
            max.bf16x2 a0, {$r0}, t0;
            max.bf16x2 a1, {$r1}, t1;
            shfl.sync.bfly.b32 t0, a0, 2, 0x1f, 0xffffffff;
            shfl.sync.bfly.b32 t1, a1, 2, 0x1f, 0xffffffff;
            max.bf16x2 a0, a0, t0;
            max.bf16x2 a1, a1, t1;
            shr.b32 t0, a0, 16;
            shr.b32 t1, a1, 16;
            max.bf16x2 a0, a0, t0;
            max.bf16x2 a1, a1, t1;
            mov.b32 {l0, h0}, a0;
            mov.b32 {l1, h1}, a1;
            cvt.f32.bf16 {$w0}, l0;
            cvt.f32.bf16 {$w1}, l1;
        }""",
        write_only_types=[Float32, Float32],
        read_only_args=[lm0_b, lm1_b],
    )


@cute.jit
def dual_i32_group4_max(lm0: Int32, lm1: Int32) -> tuple[Int32, Int32]:
    """Interleaved 4-lane butterfly max on two int32 accumulators."""
    return cute.arch.inline_ptx(
        """
        {
            .reg .s32 a0, a1, t0, t1;
            shfl.sync.bfly.b32 t0, {$r0}, 1, 0x1f, 0xffffffff;
            shfl.sync.bfly.b32 t1, {$r1}, 1, 0x1f, 0xffffffff;
            max.s32 a0, {$r0}, t0;
            max.s32 a1, {$r1}, t1;
            shfl.sync.bfly.b32 t0, a0, 2, 0x1f, 0xffffffff;
            shfl.sync.bfly.b32 t1, a1, 2, 0x1f, 0xffffffff;
            max.s32 {$w0}, a0, t0;
            max.s32 {$w1}, a1, t1;
        }""",
        write_only_types=[Int32, Int32],
        read_only_args=[lm0, lm1],
    )


@cute.jit
def bf16x2_fma_clamp128(b01: Int32, scale_b2: Int32, bias_b2: Int32) -> Int32:
    """Affine-scale, relu-clamp at 0, and magic-128 round on the FMA pipe."""
    return cute.arch.inline_ptx(
        """
        {
            .reg .b32 y, k128;
            mov.b32 k128, 0x43004300;
            fma.rn.relu.bf16x2 y, {$r0}, {$r1}, {$r2};
            add.rn.bf16x2 {$w0}, y, k128;
        }""",
        write_only_types=[Int32],
        read_only_args=[b01, scale_b2, bias_b2],
    )


# ---------------------------------------------------------------------------
# SM120 warp-MMA, ldmatrix, and SM90 V-transpose / mbarrier helpers
# ---------------------------------------------------------------------------
@cute.jit
def ptx_mma_sync(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0,
    c1,
    c2,
    c3,
    kind: cutlass.Constexpr[str],
):
    """Issue one warp-level m16n8k16 (bf16) or m16n8k32 (e4m3/int8) MMA."""
    if cutlass.const_expr(kind == "bf16"):
        inst = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
        out_ty = Float32
    elif cutlass.const_expr(kind == "e4m3"):
        inst = "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
        out_ty = Float32
    else:
        inst = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
        out_ty = Int32
    return cute.arch.inline_ptx(
        f"{inst} {{$0,$1,$2,$3}}, {{$4,$5,$6,$7}}, {{$8,$9}}, {{$10,$11,$12,$13}};",
        write_only_types=[out_ty, out_ty, out_ty, out_ty],
        read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
    )


@cute.jit
def ptx_ldmatrix(
    smem_addr: Int32, trans_b8: cutlass.Constexpr[bool]
) -> tuple[Int32, Int32, Int32, Int32]:
    """Load four 32-bit matrix operand registers from SMEM via ldmatrix."""
    inst = (
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8"
        if trans_b8
        else "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
    )
    return cute.arch.inline_ptx(
        f"{inst} {{$0,$1,$2,$3}}, [$4];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[smem_addr],
    )


@cute.jit
def ptx_ldmatrix_x4_trans(smem_addr: Int32) -> tuple[Int32, Int32, Int32, Int32]:
    """Load transposed 4x 8x8 b16 tiles from SMEM."""
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0,$1,$2,$3}, [$4];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[smem_addr],
    )


@cute.jit
def ptx_stmatrix_x4(
    smem_addr: Int32, r0: Int32, r1: Int32, r2: Int32, r3: Int32
) -> None:
    """Store 4x 8x8 b16 tiles to SMEM."""
    cute.arch.inline_ptx(
        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1,$2,$3,$4};",
        read_only_args=[smem_addr, r0, r1, r2, r3],
    )


@cute.jit
def transpose_v_tile_smem_128(
    sV_raw_stage: Int32, sV_t_stage: Int32, tidx: Int32
) -> None:
    """Transpose [128 keys, 128 ch] SW128 V into slot-permuted [128 ch, 128 slots]
    SW128 via 4x-pipelined ldmatrix.x4.trans, prmt, and zero-conflict stmatrix.x4."""
    warp = tidx >> Int32(5)
    lane = tidx & Int32(31)
    sub = lane >> Int32(3)
    r8 = lane & Int32(7)
    sub_lo = sub & Int32(1)
    sub_hi = sub >> Int32(1)
    g_hi = (lane >> Int32(4)) & Int32(1)
    r8_hi = r8 >> Int32(2)
    # Swap even/odd channels for g=4..7 so each 8-row stmatrix phase hits all
    # 8 values of (ch & 7) across 32 SMEM banks with 0 bank conflicts.
    sel_e = Int32(0x7531) if g_hi != Int32(0) else Int32(0x6420)
    sel_o = Int32(0x6420) if g_hi != Int32(0) else Int32(0x7531)
    ch_base = (sub_hi << Int32(4)) + (r8 << Int32(1)) + (sub_lo ^ r8_hi)
    src_col_base = (sub_hi << Int32(4)) ^ (r8 << Int32(4))
    ch_xor = (ch_base & Int32(7)) << Int32(4)

    for k_it in cutlass.range_constexpr(2):
        k0 = ((warp << Int32(1)) + Int32(k_it)) << Int32(4)
        k_row = k0 + (sub_lo << Int32(3)) + r8
        src_row_base = sV_raw_stage + (k_row << Int32(7))
        dst_col = k0 ^ ch_xor
        a0, a1, a2, a3 = ptx_ldmatrix_x4_trans(src_row_base + src_col_base)
        b0, b1, b2, b3 = ptx_ldmatrix_x4_trans(
            src_row_base + (src_col_base ^ Int32(32))
        )
        c0, c1, c2, c3 = ptx_ldmatrix_x4_trans(
            src_row_base + (src_col_base ^ Int32(64))
        )
        d0, d1, d2, d3 = ptx_ldmatrix_x4_trans(
            src_row_base + (src_col_base ^ Int32(96))
        )
        ptx_stmatrix_x4(
            sV_t_stage + (ch_base << Int32(7)) + dst_col,
            cute.arch.prmt(a0, a1, sel_e),
            cute.arch.prmt(a0, a1, sel_o),
            cute.arch.prmt(a2, a3, sel_e),
            cute.arch.prmt(a2, a3, sel_o),
        )
        ptx_stmatrix_x4(
            sV_t_stage + ((ch_base + Int32(32)) << Int32(7)) + dst_col,
            cute.arch.prmt(b0, b1, sel_e),
            cute.arch.prmt(b0, b1, sel_o),
            cute.arch.prmt(b2, b3, sel_e),
            cute.arch.prmt(b2, b3, sel_o),
        )
        ptx_stmatrix_x4(
            sV_t_stage + ((ch_base + Int32(64)) << Int32(7)) + dst_col,
            cute.arch.prmt(c0, c1, sel_e),
            cute.arch.prmt(c0, c1, sel_o),
            cute.arch.prmt(c2, c3, sel_e),
            cute.arch.prmt(c2, c3, sel_o),
        )
        ptx_stmatrix_x4(
            sV_t_stage + ((ch_base + Int32(96)) << Int32(7)) + dst_col,
            cute.arch.prmt(d0, d1, sel_e),
            cute.arch.prmt(d0, d1, sel_o),
            cute.arch.prmt(d2, d3, sel_e),
            cute.arch.prmt(d2, d3, sel_o),
        )


@cute.jit
def mbar_wait(bar_addr: Int32, parity: Int32) -> None:
    """Wait on shared-memory mbarrier at byte address ``bar_addr``."""
    cute.arch.mbarrier_wait(
        cute.make_ptr(Int64, bar_addr, cutlass.AddressSpace.smem), parity
    )


@cute.jit
def st_smem_f32x4(
    addr: Int32, v0: Float32, v1: Float32, v2: Float32, v3: Float32
) -> None:
    """Store 4 FP32 values to a 16-byte aligned shared-memory address."""
    cute.arch.inline_ptx(
        "st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, v0, v1, v2, v3],
    )


@cute.jit
def ld_smem_f32x4(addr: Int32) -> tuple[Float32, Float32, Float32, Float32]:
    """Load 4 FP32 values from a 16-byte aligned shared-memory address."""
    return cute.arch.inline_ptx(
        "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32, Float32, Float32, Float32],
        read_only_args=[addr],
    )


@dsl_user_op
def mma_mean_l1_branch(
    o_vals,
    mu_op_base,
    ma0,
    ma1,
    ma2,
    ma3,
    do_mean,
    *,
    loc=None,
    ip=None,
):
    """Run one 8-tile BF16 mean MMA from L1-cached ``vc_mu`` behind a uniform branch."""
    elem_ty = T.f32()
    ret = ir.Type.parse("!llvm.struct<(" + ",".join([str(elem_ty)] * 64) + ")>")
    constraints = ",".join(
        ["=&f"] * 64 + ["l", "r", "r", "r", "r", "r"] + [str(i) for i in range(64)]
    )
    operands = [
        Int64(mu_op_base).ir_value(loc=loc, ip=ip),
        Int32(ma0).ir_value(loc=loc, ip=ip),
        Int32(ma1).ir_value(loc=loc, ip=ip),
        Int32(ma2).ir_value(loc=loc, ip=ip),
        Int32(ma3).ir_value(loc=loc, ip=ip),
        Int32(do_mean).ir_value(loc=loc, ip=ip),
    ] + [Float32(x).ir_value(loc=loc, ip=ip) for x in o_vals]
    lines = [
        "{",
        ".reg .b32 b<32>;",
        "MF_T: .branchtargets MF_SKIP, MF_DO;",
        "brx.idx.uni $69, MF_T;",
        "MF_DO:",
    ]
    for dp in range(8):
        off = dp * 512
        lines.append(f"ld.global.nc.b32 b{dp * 4 + 0}, [$64+{off + 0}];")
        lines.append(f"ld.global.nc.b32 b{dp * 4 + 1}, [$64+{off + 128}];")
        lines.append(f"ld.global.nc.b32 b{dp * 4 + 2}, [$64+{off + 256}];")
        lines.append(f"ld.global.nc.b32 b{dp * 4 + 3}, [$64+{off + 384}];")
    for dp in range(8):
        o0 = dp * 8
        o1 = o0 + 4
        lines.append(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            f"{{${o0},${o0 + 1},${o0 + 2},${o0 + 3}}}, "
            "{$65,$66,$67,$68}, "
            f"{{b{dp * 4 + 0},b{dp * 4 + 1}}}, "
            f"{{${o0},${o0 + 1},${o0 + 2},${o0 + 3}}};"
        )
        lines.append(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            f"{{${o1},${o1 + 1},${o1 + 2},${o1 + 3}}}, "
            "{$65,$66,$67,$68}, "
            f"{{b{dp * 4 + 2},b{dp * 4 + 3}}}, "
            f"{{${o1},${o1 + 1},${o1 + 2},${o1 + 3}}};"
        )
    lines += ["MF_SKIP:", "}"]
    struct_val = llvm.inline_asm(
        ret,
        operands,
        "\n".join(lines),
        constraints,
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        Float32(llvm.extractvalue(elem_ty, struct_val, [i], loc=loc, ip=ip))
        for i in range(64)
    ]


@dsl_user_op
def rescale_o_branch(
    o_vals,
    d0,
    d1,
    do_rescale,
    *,
    loc=None,
    ip=None,
):
    """Rescale 64 O accumulators by ``2^d0`` / ``2^d1`` behind a uniform branch."""
    elem_ty = T.f32()
    ret = ir.Type.parse("!llvm.struct<(" + ",".join([str(elem_ty)] * 66) + ")>")
    constraints = ",".join(["=&f"] * 66 + ["f", "f", "r"] + [str(i) for i in range(64)])
    operands = [
        Float32(d0).ir_value(loc=loc, ip=ip),
        Float32(d1).ir_value(loc=loc, ip=ip),
        Int32(do_rescale).ir_value(loc=loc, ip=ip),
    ] + [Float32(x).ir_value(loc=loc, ip=ip) for x in o_vals]
    lines = [
        "{",
        "mov.f32 $64, 0f3F800000;",
        "mov.f32 $65, 0f3F800000;",
        "RS_T: .branchtargets RS_SKIP, RS_DO;",
        "brx.idx.uni $68, RS_T;",
        "RS_DO:",
        "ex2.approx.ftz.f32 $64, $66;",
        "ex2.approx.ftz.f32 $65, $67;",
    ]
    for df in range(16):
        b = df * 4
        lines.append(f"mul.rn.f32 ${b + 0}, ${b + 0}, $64;")
        lines.append(f"mul.rn.f32 ${b + 1}, ${b + 1}, $64;")
        lines.append(f"mul.rn.f32 ${b + 2}, ${b + 2}, $65;")
        lines.append(f"mul.rn.f32 ${b + 3}, ${b + 3}, $65;")
    lines += ["RS_SKIP:", "}"]
    struct_val = llvm.inline_asm(
        ret,
        operands,
        "\n".join(lines),
        constraints,
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    o_out = [
        Float32(llvm.extractvalue(elem_ty, struct_val, [i], loc=loc, ip=ip))
        for i in range(64)
    ]
    s0 = Float32(llvm.extractvalue(elem_ty, struct_val, [64], loc=loc, ip=ip))
    s1 = Float32(llvm.extractvalue(elem_ty, struct_val, [65], loc=loc, ip=ip))
    return o_out, s0, s1


@cute.jit
def mbar_arrive(bar_addr: Int32) -> None:
    """Arrive on shared-memory mbarrier at byte address ``bar_addr``."""
    cute.arch.mbarrier_arrive(cute.make_ptr(Int64, bar_addr, cutlass.AddressSpace.smem))


@cute.jit
def bar_sync_64(bid: Int32) -> None:
    """Synchronize a 64-thread warp pair on named barrier ``bid``."""
    cute.arch.inline_ptx("bar.sync {$r0}, 64;", read_only_args=[bid])


@cute.jit
def bar_arrive_64(bid: Int32) -> None:
    """Signal a 64-thread warp pair named barrier ``bid`` without blocking."""
    cute.arch.inline_ptx("bar.arrive {$r0}, 64;", read_only_args=[bid])


@cute.jit
def atom_add_smem_lane0(addr: Int32, lane: Int32) -> Int32:
    """Increment shared-memory uint32 at ``addr`` on lane 0 and broadcast old value."""
    cute.arch.sync_warp()
    return cute.arch.inline_ptx(
        """
        {
            .reg .pred p;
            .reg .u32 old;
            mov.u32 old, 0;
            setp.eq.u32 p, {$r1}, 0;
            @p atom.shared.add.u32 old, [{$r0}], 1;
            shfl.sync.idx.b32 {$w0}, old, 0, 0x1f, 0xffffffff;
        }""",
        write_only_types=[Int32],
        read_only_args=[addr, lane],
    )


@cute.jit
def e4m3x4_rowsum_f32(
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    w4: Int32,
    w5: Int32,
    w6: Int32,
    w7: Int32,
) -> Float32:
    """Sum 32 E4M3 probabilities packed in 8 u32 words across a 4-lane quad."""
    return cute.arch.inline_ptx(
        """
        {
            .reg .b16 lo, hi;
            .reg .b32 a0, a1, h0, h1;
            .reg .f32 f0, f1, s, t;
            mov.b32 {lo, hi}, {$r0};
            cvt.rn.f16x2.e4m3x2 a0, lo;
            cvt.rn.f16x2.e4m3x2 a1, hi;
            mov.b32 {lo, hi}, {$r1};
            cvt.rn.f16x2.e4m3x2 h0, lo;
            cvt.rn.f16x2.e4m3x2 h1, hi;
            add.f16x2 a0, a0, h0;
            add.f16x2 a1, a1, h1;
            mov.b32 {lo, hi}, {$r2};
            cvt.rn.f16x2.e4m3x2 h0, lo;
            cvt.rn.f16x2.e4m3x2 h1, hi;
            add.f16x2 a0, a0, h0;
            add.f16x2 a1, a1, h1;
            mov.b32 {lo, hi}, {$r3};
            cvt.rn.f16x2.e4m3x2 h0, lo;
            cvt.rn.f16x2.e4m3x2 h1, hi;
            add.f16x2 a0, a0, h0;
            add.f16x2 a1, a1, h1;
            mov.b32 {lo, hi}, {$r4};
            cvt.rn.f16x2.e4m3x2 h0, lo;
            cvt.rn.f16x2.e4m3x2 h1, hi;
            add.f16x2 a0, a0, h0;
            add.f16x2 a1, a1, h1;
            mov.b32 {lo, hi}, {$r5};
            cvt.rn.f16x2.e4m3x2 h0, lo;
            cvt.rn.f16x2.e4m3x2 h1, hi;
            add.f16x2 a0, a0, h0;
            add.f16x2 a1, a1, h1;
            mov.b32 {lo, hi}, {$r6};
            cvt.rn.f16x2.e4m3x2 h0, lo;
            cvt.rn.f16x2.e4m3x2 h1, hi;
            add.f16x2 a0, a0, h0;
            add.f16x2 a1, a1, h1;
            mov.b32 {lo, hi}, {$r7};
            cvt.rn.f16x2.e4m3x2 h0, lo;
            cvt.rn.f16x2.e4m3x2 h1, hi;
            add.f16x2 a0, a0, h0;
            add.f16x2 a1, a1, h1;
            add.f16x2 a0, a0, a1;
            mov.b32 {lo, hi}, a0;
            cvt.f32.f16 f0, lo;
            cvt.f32.f16 f1, hi;
            add.f32 s, f0, f1;
            shfl.sync.bfly.b32 t, s, 1, 0x1f, 0xffffffff;
            add.f32 s, s, t;
            shfl.sync.bfly.b32 t, s, 2, 0x1f, 0xffffffff;
            add.f32 {$w0}, s, t;
        }""",
        write_only_types=[Float32],
        read_only_args=[w0, w1, w2, w3, w4, w5, w6, w7],
    )


# ---------------------------------------------------------------------------
# Shared TMA layout construction and epilogue helpers
# ---------------------------------------------------------------------------
@cute.jit
def make_kv_tma_atoms(
    k: cute.Tensor,
    v: cute.Tensor,
    *,
    is_bf16_qk: cutlass.Constexpr[bool],
    kv_rows: Int32,
    num_heads: Int32,
    batch_size: Int32,
):
    """Build SW128 TMA copy atoms and tensors for K and V stages."""
    k_byte_ptr = cute.recast_ptr(k.iterator, dtype=Uint8)
    v_byte_ptr = cute.recast_ptr(v.iterator, dtype=Uint8)

    if cutlass.const_expr(is_bf16_qk):
        k_row_stride = Int64(num_heads) * Int64(HEAD_DIM * 2)
        k_batch_stride = Int64(kv_rows) * k_row_stride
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
        k_row_stride = Int64(num_heads) * Int64(HEAD_DIM)
        k_batch_stride = Int64(kv_rows) * k_row_stride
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
    return tma_atom_k, tma_k, tma_atom_v, tma_v


@cute.jit
def store_epilogue_rows(
    o_regs,
    row_sum0: Float32,
    row_sum1: Float32,
    output_scale: cute.Tensor,
    out: cute.Tensor,
    smem_base: Int32,
    warp_c: Int32,
    lane: Int32,
    g: Int32,
    qlane: Int32,
    qt: Int32,
    hh: Int32,
    bb: Int32,
    *,
    num_heads: cutlass.Constexpr[int],
    seq_len_q: cutlass.Constexpr[int],
    out_is_bf16: cutlass.Constexpr[bool],
) -> None:
    """Normalize O, apply per-channel output_scale, stage in SMEM, and store coalesced."""
    inv_l0 = Float32(1.0) / row_sum0
    inv_l1 = Float32(1.0) / row_sum1
    ep_warp_base = smem_base + warp_c * Int32(16 * EP_ROW_STRIDE_BYTES)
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
        if cutlass.const_expr(out_is_bf16):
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

    out_base_ptr = Int64(out.iterator.toint())
    out_row_stride_bytes = Int64(num_heads * HEAD_DIM * 2)
    out_batch_stride_bytes = Int64(seq_len_q) * out_row_stride_bytes
    out_head_off_bytes = Int64(hh) * Int64(HEAD_DIM * 2)
    c16 = lane & Int32(15)
    half_lane = lane >> Int32(4)
    for it in cutlass.range_constexpr(8):
        r_in_warp = Int32(2 * it) + half_lane
        oq = qt * Int32(QT) + warp_c * Int32(16) + r_in_warp
        if oq < Int32(seq_len_q):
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
            cutlass.inttoptr(dst, mem_space=1, dtype=Int32).store(vals, alignment=16)


__all__ = [
    "COMPILE_OPTIONS",
    "EP_ROW_STRIDE_BYTES",
    "HEAD_DIM",
    "KT",
    "LOG2E",
    "MU_OPERAND_BYTES",
    "QT",
    "SmemLayout",
    "V_STAGE_BYTES",
    "VcProblem",
    "WARP_MMA_THREADS",
    "WGMMA_O_ACC_BYTES",
    "WGMMA_O_FLUSH_PERIOD",
    "WGMMA_THREADS",
    "atom_add_smem_lane0",
    "bar_arrive_64",
    "bar_sync_64",
    "bf16x2_fma_clamp128",
    "ceil_eighth",
    "dual_bf16x2_group4_max_f32",
    "dual_i32_group4_max",
    "e4m3x4_rowsum_f32",
    "f32x2_to_bf16x2",
    "ld_smem_f32x4",
    "make_kv_tma_atoms",
    "make_wgmma_desc",
    "max_bf16x2",
    "mbar_arrive",
    "mbar_wait",
    "mma_mean_l1_branch",
    "ptx_ldmatrix",
    "ptx_ldmatrix_x4_trans",
    "ptx_mma_sync",
    "ptx_stmatrix_x4",
    "ptx_wgmma_rs",
    "rescale_o_branch",
    "st_smem_f32x4",
    "store_epilogue_rows",
    "transpose_v_tile_smem_128",
    "wgmma_rs_asm",
    "wgmma_rs_pv_asm",
    "wgmma_ss_ksteps_asm",
]
