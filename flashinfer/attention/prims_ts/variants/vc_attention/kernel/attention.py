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
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from ....common.hardware import get_max_active_clusters
from ....common.scales import fake_scale
from ....compile_cache import build_and_load_attention_kernel
from ....device.packing import pack_float2_to_bf16, pack_float2_to_fp16
from ...context.geometry import context_cutlass_dtype, make_context_value_fake
from ...context.kernel.device.expcast import (
    E4M3_CODES_PER_OCTAVE,
    VC_EXPCAST_CODE_BIAS,
    expcast_e4m3_quad_relu,
    f16x2_to_f32x2,
    split_bf16_hi_lo_word,
)
from ...context.validation import fixed_kv_rows
from .. import VC_HEAD_DIM, VC_K_BLOCK_SIZE, VC_MEAN_GROUP_TILES, vc_scale_shapes

COMPILE_OPTIONS = "--enable-tvm-ffi --opt-level 3"
LOG2E = math.log2(math.e)

QT = 128
KT = VC_K_BLOCK_SIZE
HEAD_DIM = VC_HEAD_DIM
SM120_THREADS = 256
SM90_THREADS = 384  # 1 producer WG (128) + 2 compute WGs (256)
V_STAGE_BYTES = KT * HEAD_DIM
MU_OPERAND_BYTES = 4096
EP_ROW_STRIDE_BYTES = 272
SM90_O_ACC_BYTES = 256 * 64 * 4  # 64 KiB periodic FP32 promotion buffer for long KV
SM90_O_FLUSH_PERIOD = 128

# Key offsets within a 16-key group for SM90 slot-permuted V^T (add 4 for upper half).
_SLOT_KEY_HALF0 = (0, 1, 8, 9, 2, 3, 10, 11)
_WGMMA_D_OPS = ",".join(f"${i}" for i in range(64))


# ---------------------------------------------------------------------------
# Architecture-specific MMA, transpose, and barrier helpers
# ---------------------------------------------------------------------------
@dsl_user_op
def _wgmma_rs_asm(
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
def _wgmma_ss_ksteps_asm(
    acc_vals,
    desc_a_list,
    desc_b_list,
    *,
    acc_dtype,
    kind: str,
    loc=None,
    ip=None,
):
    """Emit all K-steps of an SS WGMMA back-to-back in one asm block so ptxas
    never serializes wgmma.mma_async (avoids C7513)."""
    n_steps = len(desc_a_list)
    reg_cls = "f" if acc_dtype is Float32 else "r"
    elem_ty = T.f32() if acc_dtype is Float32 else T.i32()
    ret = ir.Type.parse("!llvm.struct<(" + ",".join([str(elem_ty)] * 64) + ")>")
    constraints = ",".join(
        [f"={reg_cls}"] * 64 + ["l"] * (2 * n_steps) + [str(i) for i in range(64)]
    )
    operands = (
        [Int64(d).ir_value(loc=loc, ip=ip) for d in desc_a_list]
        + [Int64(d).ir_value(loc=loc, ip=ip) for d in desc_b_list]
        + [acc_dtype(x).ir_value(loc=loc, ip=ip) for x in acc_vals]
    )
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
def _wgmma_qk_pv_asm(
    s_vals,
    o_vals,
    desc_a_list,
    desc_b_list,
    p_vals,
    desc_vt_list,
    *,
    s_dtype,
    qk_kind: str,
    loc=None,
    ip=None,
):
    """Emit QK (SS) and PV (RS) WGMMAs back-to-back in one asm block with zero
    intervening instructions so ptxas keeps the WGMMA pipeline fully overlapping."""
    n_qk = len(desc_a_list)
    s_cls = "f" if s_dtype is Float32 else "r"
    s_ty = T.f32() if s_dtype is Float32 else T.i32()
    o_ty = T.f32()
    ret = ir.Type.parse(
        "!llvm.struct<(" + ",".join([str(s_ty)] * 64 + [str(o_ty)] * 64) + ")>"
    )
    constraints = ",".join(
        [f"={s_cls}"] * 64
        + ["=f"] * 64
        + ["l"] * (2 * n_qk)
        + ["r"] * 16
        + ["l"] * 4
        + [str(i) for i in range(128)]
    )
    operands = (
        [Int64(d).ir_value(loc=loc, ip=ip) for d in desc_a_list]
        + [Int64(d).ir_value(loc=loc, ip=ip) for d in desc_b_list]
        + [Int32(p).ir_value(loc=loc, ip=ip) for p in p_vals]
        + [Int64(d).ir_value(loc=loc, ip=ip) for d in desc_vt_list]
        + [s_dtype(x).ir_value(loc=loc, ip=ip) for x in s_vals]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in o_vals]
    )
    s_ops = ",".join(f"${i}" for i in range(64))
    o_ops = ",".join(f"${i}" for i in range(64, 128))
    p_base = 128 + 2 * n_qk
    vt_base = p_base + 16
    lines = ["wgmma.fence.sync.aligned;"]
    for ks in range(n_qk):
        da = 128 + ks
        db = 128 + n_qk + ks
        sd = 0 if ks == 0 else 1
        if qk_kind == "bf16":
            lines.append(
                f"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
                f"{{{s_ops}}}, ${da}, ${db}, {sd}, 1, 1, 0, 0;"
            )
        elif qk_kind == "e4m3":
            lines.append(
                f"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
                f"{{{s_ops}}}, ${da}, ${db}, {sd}, 1, 1;"
            )
        else:
            lines.append(
                f"wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
                f"{{{s_ops}}}, ${da}, ${db}, {sd};"
            )
    lines.append("wgmma.commit_group.sync.aligned;")
    for vf in range(4):
        p0, p1, p2, p3 = (
            p_base + vf * 4,
            p_base + vf * 4 + 1,
            p_base + vf * 4 + 2,
            p_base + vf * 4 + 3,
        )
        db = vt_base + vf
        lines.append(
            f"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
            f"{{{o_ops}}}, {{${p0},${p1},${p2},${p3}}}, ${db}, 1, 1, 1;"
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
    out_s = [
        s_dtype(llvm.extractvalue(s_ty, struct_val, [i], loc=loc, ip=ip))
        for i in range(64)
    ]
    out_o = [
        Float32(llvm.extractvalue(o_ty, struct_val, [64 + i], loc=loc, ip=ip))
        for i in range(64)
    ]
    return out_s, out_o


@dsl_user_op
def _wgmma_wait_group_0_keep(p_vals, *, loc=None, ip=None):
    """Emit wgmma.wait_group 0 while keeping RS operand A registers live across
    overlapped softmax so LLVM cannot coalesce p_next onto in-flight p_regs."""
    operands = [Int32(p).ir_value(loc=loc, ip=ip) for p in p_vals]
    constraints = ",".join(["r"] * len(operands))
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        operands,
        "wgmma.wait_group.sync.aligned 0;",
        constraints,
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _wgmma_rs_pv_asm(
    acc_vals,
    p_vals,
    desc_b_list,
    *,
    init_zero: bool,
    loc=None,
    ip=None,
):
    """Emit all 4 K-steps of E4M3 PV RS WGMMA back-to-back in one asm block."""
    elem_ty = T.f32()
    ret = ir.Type.parse("!llvm.struct<(" + ",".join([str(elem_ty)] * 64) + ")>")
    constraints = ",".join(
        ["=f"] * 64 + ["r"] * 16 + ["l"] * 4 + [str(i) for i in range(64)]
    )
    operands = (
        [Int32(p).ir_value(loc=loc, ip=ip) for p in p_vals]
        + [Int64(d).ir_value(loc=loc, ip=ip) for d in desc_b_list]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in acc_vals]
    )
    lines = ["wgmma.fence.sync.aligned;"]
    for vf in range(4):
        p0, p1, p2, p3 = 64 + vf * 4, 65 + vf * 4, 66 + vf * 4, 67 + vf * 4
        db = 80 + vf
        scale_d = 0 if (init_zero and vf == 0) else 1
        lines.append(
            f"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
            f"{{{_WGMMA_D_OPS}}}, {{${p0},${p1},${p2},${p3}}}, ${db}, {scale_d}, 1, 1;"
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
        Float32(llvm.extractvalue(elem_ty, struct_val, [i], loc=loc, ip=ip))
        for i in range(64)
    ]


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
    ptx = (
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{" + _WGMMA_D_OPS + "}, {$64,$65,$66,$67}, $68, "
        f"{scale_d}, 1, 1, 0;\n"
        "wgmma.commit_group.sync.aligned;"
    )
    res = _wgmma_rs_asm(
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
def transpose_4x4_bytes(
    r0: Int32, r1: Int32, r2: Int32, r3: Int32
) -> tuple[Int32, Int32, Int32, Int32]:
    """Transpose four 4-byte rows into four 4-byte columns using prmt.b32."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b32 t0, t1, t2, t3;\n"
        "  prmt.b32 t0, {$r0}, {$r1}, 0x5140;\n"
        "  prmt.b32 t1, {$r2}, {$r3}, 0x5140;\n"
        "  prmt.b32 t2, {$r0}, {$r1}, 0x7362;\n"
        "  prmt.b32 t3, {$r2}, {$r3}, 0x7362;\n"
        "  prmt.b32 {$w0}, t0, t1, 0x5410;\n"
        "  prmt.b32 {$w1}, t0, t1, 0x7632;\n"
        "  prmt.b32 {$w2}, t2, t3, 0x5410;\n"
        "  prmt.b32 {$w3}, t2, t3, 0x7632;\n"
        "}",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[r0, r1, r2, r3],
    )


@cute.jit
def transpose_v_tile_smem_128(
    sV_raw_stage: Int32, sV_t_stage: Int32, tidx: Int32
) -> None:
    """Transpose [128 keys, 128 ch] SW128 V into slot-permuted [128 ch, 128 slots] SW128
    with zero load and zero store SMEM bank conflicts via diagonal half-warp mapping."""
    hw = tidx >> Int32(4)
    h = tidx & Int32(15)
    u = h & Int32(7)
    v = h >> Int32(3)
    cb = (((hw + u) & Int32(7)) << Int32(1)) + v
    ch_base = cb << Int32(3)
    ch_16 = (cb >> Int32(1)) << Int32(4)
    ch_sub8 = v << Int32(3)
    slot_16 = u << Int32(4)

    for blk in cutlass.range_constexpr(2):
        kb_lo = v ^ Int32(blk)
        slot_sub8 = kb_lo << Int32(3)
        k_group_base = (u << Int32(4)) + (kb_lo << Int32(2))

        w_lo = cute.make_rmem_tensor(cute.make_layout(8), Int32)
        w_hi = cute.make_rmem_tensor(cute.make_layout(8), Int32)
        for i in cutlass.range_constexpr(8):
            k_row = k_group_base + Int32(_SLOT_KEY_HALF0[i])
            src_col = (ch_16 ^ ((k_row & Int32(7)) << Int32(4))) + ch_sub8
            vec = cutlass.inttoptr(
                sV_raw_stage + (k_row << Int32(7)) + src_col,
                mem_space=3,
                dtype=Int32,
            ).load(count=2, alignment=8)
            w_lo[i] = vec[0]
            w_hi[i] = vec[1]

        c0_lo, c1_lo, c2_lo, c3_lo = transpose_4x4_bytes(
            w_lo[0], w_lo[1], w_lo[2], w_lo[3]
        )
        c0_hi, c1_hi, c2_hi, c3_hi = transpose_4x4_bytes(
            w_lo[4], w_lo[5], w_lo[6], w_lo[7]
        )
        cols0_lo = (c0_lo, c1_lo, c2_lo, c3_lo)
        cols0_hi = (c0_hi, c1_hi, c2_hi, c3_hi)
        for r in cutlass.range_constexpr(4):
            ch = ch_base + Int32(r)
            dst_col = (slot_16 ^ ((ch & Int32(7)) << Int32(4))) + slot_sub8
            out_vec = cutlass.Vector.from_elements((cols0_lo[r], cols0_hi[r]), Int32)
            cutlass.inttoptr(
                sV_t_stage + (ch << Int32(7)) + dst_col, mem_space=3, dtype=Int32
            ).store(out_vec, alignment=8)

        d0_lo, d1_lo, d2_lo, d3_lo = transpose_4x4_bytes(
            w_hi[0], w_hi[1], w_hi[2], w_hi[3]
        )
        d0_hi, d1_hi, d2_hi, d3_hi = transpose_4x4_bytes(
            w_hi[4], w_hi[5], w_hi[6], w_hi[7]
        )
        cols1_lo = (d0_lo, d1_lo, d2_lo, d3_lo)
        cols1_hi = (d0_hi, d1_hi, d2_hi, d3_hi)
        for r in cutlass.range_constexpr(4):
            ch = ch_base + Int32(4 + r)
            dst_col = (slot_16 ^ ((ch & Int32(7)) << Int32(4))) + slot_sub8
            out_vec = cutlass.Vector.from_elements((cols1_lo[r], cols1_hi[r]), Int32)
            cutlass.inttoptr(
                sV_t_stage + (ch << Int32(7)) + dst_col, mem_space=3, dtype=Int32
            ).store(out_vec, alignment=8)


@cute.jit
def mbar_wait(bar_addr: Int32, parity: Int32) -> None:
    cute.arch.mbarrier_wait(
        cute.make_ptr(Int64, bar_addr, cutlass.AddressSpace.smem), parity
    )


@cute.jit
def mbar_arrive(bar_addr: Int32) -> None:
    cute.arch.mbarrier_arrive(cute.make_ptr(Int64, bar_addr, cutlass.AddressSpace.smem))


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


# ---------------------------------------------------------------------------
# SM90 Warp-Specialized Ping-Pong WGMMA + TMA VC-Attention Kernel
# ---------------------------------------------------------------------------
class Sm90VcAttentionKernel:
    """Warp-specialized 3-WG ping-pong WGMMA + TMA VC-Attention kernel for SM90."""

    def __init__(
        self,
        *,
        qk_kind: str,
        out_is_bf16: bool,
        demean: bool,
        repair_tiles: int,
        num_heads: int,
        seq_len_q: int,
        seq_len_kv: int,
        is_persistent: bool,
        max_active_clusters: int,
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
        self.is_persistent = is_persistent
        self.max_active_clusters = max_active_clusters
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
        self.num_mu_ops = (self.num_total_tiles + 7) // 8 if demean else 0
        self.num_mu_groups = (
            (self.num_total_tiles + VC_MEAN_GROUP_TILES - 1) // VC_MEAN_GROUP_TILES
            if demean
            else 0
        )
        self.use_o_acc = self.num_total_tiles > 256

        self.k_elem_bytes = 2 if self.is_bf16_qk else 1
        self.q_bytes = QT * HEAD_DIM * self.k_elem_bytes
        self.k_stage_bytes = KT * HEAD_DIM * self.k_elem_bytes
        if not self.is_bf16_qk and not self.use_o_acc:
            self.k_stages = 4
            self.v_stages = 2
        elif self.is_bf16_qk and self.use_o_acc:
            self.k_stages = 2
            self.v_stages = 1
        else:
            self.k_stages = 3
            self.v_stages = 2
        self.vt_stages = self.k_stages
        self.mu_stages = 2 if demean else 0

        self.q_off = 0
        self.k_off = self.q_off + self.q_bytes
        self.v_off = self.k_off + self.k_stages * self.k_stage_bytes
        self.vt_off = self.v_off + self.v_stages * V_STAGE_BYTES
        self.mu_off = self.vt_off + self.vt_stages * V_STAGE_BYTES
        self.o_acc_off = self.mu_off + self.mu_stages * MU_OPERAND_BYTES
        bar_start = self.o_acc_off + (SM90_O_ACC_BYTES if self.use_o_acc else 0)

        self.q_bar_off = bar_start
        self.q_empty_off = self.q_bar_off + 8
        self.k_full_off = self.q_empty_off + 8
        self.k_empty_off = self.k_full_off + self.k_stages * 8
        self.v_full_off = self.k_empty_off + self.k_stages * 8
        self.vt_full_off = self.v_full_off + self.v_stages * 8
        self.vt_empty_off = self.vt_full_off + self.vt_stages * 8
        self.mu_full_off = self.vt_empty_off + self.vt_stages * 8
        self.mu_empty_off = self.mu_full_off + self.mu_stages * 8
        self.smem_bytes = max(
            (self.mu_empty_off + self.mu_stages * 8 + 15) // 16 * 16,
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
        q_rows = Int32(self.seq_len_q)
        num_heads = Int32(self.num_heads)

        q_byte_ptr = cute.recast_ptr(q.iterator, dtype=Uint8)
        if cutlass.const_expr(self.is_bf16_qk):
            q_row_stride = Int64(self.num_heads * HEAD_DIM * 2)
            q_batch_stride = Int64(self.seq_len_q) * q_row_stride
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
            q_row_stride = Int64(self.num_heads * HEAD_DIM)
            q_batch_stride = Int64(self.seq_len_q) * q_row_stride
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
            is_bf16_qk=self.is_bf16_qk,
            kv_rows=kv_rows,
            num_heads=num_heads,
            batch_size=batch_size,
        )

        if cutlass.const_expr(isinstance(softmax_scale, cute.Tensor)):
            scale_arg = softmax_scale
        else:
            scale_arg = Float32(softmax_scale) * Float32(LOG2E)

        total_tiles = Int32(self.num_q_tiles * self.num_heads) * Int32(batch_size)
        if cutlass.const_expr(self.is_persistent):
            grid_ctas = cute.math.min(total_tiles, Int32(self.max_active_clusters))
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
            block=[SM90_THREADS, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _issue_qk(self, s_acc, desc_q0: Int64, desc_q1: Int64, sK_stage: Int32) -> None:
        qk_k_steps = 8 if self.is_bf16_qk else 4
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
        acc_dtype = Int32 if self.is_int8_qk else Float32
        res = _wgmma_ss_ksteps_asm(
            [s_acc[i] for i in range(64)],
            da_list,
            db_list,
            acc_dtype=acc_dtype,
            kind=self.qk_kind,
        )
        for i in cutlass.range_constexpr(64):
            s_acc[i] = res[i]

    @cute.jit
    def _issue_qk_and_pv(
        self,
        s_acc,
        o_regs,
        p_regs,
        desc_q0: Int64,
        desc_q1: Int64,
        sK_stage: Int32,
        sVt_stage: Int32,
    ) -> None:
        qk_k_steps = 8 if self.is_bf16_qk else 4
        desc_k0 = make_wgmma_desc(sK_stage, 16, 1024, 1)
        desc_k1 = make_wgmma_desc(sK_stage + Int32(16384), 16, 1024, 1)
        desc_vt = make_wgmma_desc(sVt_stage, 16, 1024, 1)
        da_list = [
            desc_q0 + Int64(ks * 2) if ks < 4 else desc_q1 + Int64((ks - 4) * 2)
            for ks in range(qk_k_steps)
        ]
        db_list = [
            desc_k0 + Int64(ks * 2) if ks < 4 else desc_k1 + Int64((ks - 4) * 2)
            for ks in range(qk_k_steps)
        ]
        vt_list = [desc_vt + Int64(vf * 2) for vf in range(4)]
        s_dtype = Int32 if self.is_int8_qk else Float32
        out_s, out_o = _wgmma_qk_pv_asm(
            [s_acc[i] for i in range(64)],
            [o_regs[i] for i in range(64)],
            da_list,
            db_list,
            [p_regs[i] for i in range(16)],
            vt_list,
            s_dtype=s_dtype,
            qk_kind=self.qk_kind,
        )
        for i in cutlass.range_constexpr(64):
            s_acc[i] = out_s[i]
            o_regs[i] = out_o[i]

    @cute.jit
    def _issue_pv(
        self, o_regs, p_regs, sVt_stage: Int32, is_first_pv: cutlass.Constexpr[bool]
    ) -> None:
        desc_vt = make_wgmma_desc(sVt_stage, 16, 1024, 1)
        db_list = [desc_vt + Int64(vf * 2) for vf in range(4)]
        res = _wgmma_rs_pv_asm(
            [o_regs[i] for i in range(64)],
            [p_regs[i] for i in range(16)],
            db_list,
            init_zero=is_first_pv,
        )
        for i in cutlass.range_constexpr(64):
            o_regs[i] = res[i]

    @cute.jit
    def _softmax_expcast(
        self,
        s_f32,
        p_out,
        m0: Float32,
        m1: Float32,
        tile_scale: Float32,
        tile_idx: Int32,
        qlane: Int32,
        is_first: cutlass.Constexpr[bool],
    ) -> tuple[Float32, Float32, Float32, Float32, Float32, Float32]:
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

        lm0 = cute.arch.fmax(s_f32[0], s_f32[1])
        lm1 = cute.arch.fmax(s_f32[2], s_f32[3])
        for nt in cutlass.range_constexpr(1, 16):
            lm0 = cute.arch.fmax(
                lm0, cute.arch.fmax(s_f32[nt * 4 + 0], s_f32[nt * 4 + 1])
            )
            lm1 = cute.arch.fmax(
                lm1, cute.arch.fmax(s_f32[nt * 4 + 2], s_f32[nt * 4 + 3])
            )
        tm0 = cute.arch.warp_reduction_max(lm0, threads_in_group=4) * tile_scale
        tm1 = cute.arch.warp_reduction_max(lm1, threads_in_group=4) * tile_scale

        if cutlass.const_expr(is_first):
            new_m0 = tm0
            new_m1 = tm1
            acc_scale0 = Float32(1.0)
            acc_scale1 = Float32(1.0)
        else:
            new_m0 = cute.arch.fmax(m0, tm0)
            new_m1 = cute.arch.fmax(m1, tm1)
            acc_scale0 = cute.math.exp2(m0 - new_m0, fastmath=True)
            acc_scale1 = cute.math.exp2(m1 - new_m1, fastmath=True)

        code_scale = tile_scale * Float32(E4M3_CODES_PER_OCTAVE)
        code_bias0 = (Float32(0.0) - new_m0) * Float32(E4M3_CODES_PER_OCTAVE) + Float32(
            VC_EXPCAST_CODE_BIAS
        )
        code_bias1 = (Float32(0.0) - new_m1) * Float32(E4M3_CODES_PER_OCTAVE) + Float32(
            VC_EXPCAST_CODE_BIAS
        )

        s0_acc0 = Int32(0)
        s0_acc1 = Int32(0)
        s1_acc0 = Int32(0)
        s1_acc1 = Int32(0)
        for vf in cutlass.range_constexpr(4):
            for half in cutlass.range_constexpr(2):
                nt0 = vf * 4 + half * 2
                nt1 = nt0 + 1
                is_init = (vf == 0) and (half == 0)
                c0 = s_f32[nt0 * 4 + 0] * code_scale + code_bias0
                c1 = s_f32[nt0 * 4 + 1] * code_scale + code_bias0
                c2 = s_f32[nt1 * 4 + 0] * code_scale + code_bias0
                c3 = s_f32[nt1 * 4 + 1] * code_scale + code_bias0
                w0, s0_acc0, s0_acc1 = expcast_e4m3_quad_relu(
                    c0, c1, c2, c3, s0_acc0, s0_acc1, is_init
                )
                p_out[vf * 4 + half * 2 + 0] = w0
                d0 = s_f32[nt0 * 4 + 2] * code_scale + code_bias1
                d1 = s_f32[nt0 * 4 + 3] * code_scale + code_bias1
                d2 = s_f32[nt1 * 4 + 2] * code_scale + code_bias1
                d3 = s_f32[nt1 * 4 + 3] * code_scale + code_bias1
                w1, s1_acc0, s1_acc1 = expcast_e4m3_quad_relu(
                    d0, d1, d2, d3, s1_acc0, s1_acc1, is_init
                )
                p_out[vf * 4 + half * 2 + 1] = w1

        s0_a, s0_b = f16x2_to_f32x2(s0_acc0)
        s0_c, s0_d = f16x2_to_f32x2(s0_acc1)
        s1_a, s1_b = f16x2_to_f32x2(s1_acc0)
        s1_c, s1_d = f16x2_to_f32x2(s1_acc1)
        tile_sum0 = cute.arch.warp_reduction_sum(
            (s0_a + s0_b) + (s0_c + s0_d), threads_in_group=4
        )
        tile_sum1 = cute.arch.warp_reduction_sum(
            (s1_a + s1_b) + (s1_c + s1_d), threads_in_group=4
        )
        return new_m0, new_m1, acc_scale0, acc_scale1, tile_sum0, tile_sum1

    @cute.jit
    def _load_mu_tile(
        self,
        vc_mu: cute.Tensor,
        sMu_base: Int32,
        mu_full: Int32,
        mu_empty: Int32,
        t: Int32,
        g_mu_base: Int32,
        bb: Int32,
        hh: Int32,
        tidx: Int32,
    ) -> None:
        is_mean = ((t & Int32(7)) == Int32(7)) | (t == Int32(self.num_total_tiles - 1))
        if is_mean:
            op_idx = t >> Int32(3)
            g_mu = g_mu_base + op_idx
            ms = g_mu & Int32(1)
            mu_ep = ((g_mu >> Int32(1)) ^ Int32(1)) & Int32(1)
            if g_mu >= Int32(2):
                mbar_wait(mu_empty + ms * Int32(8), mu_ep)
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
            dst_mu = sMu_base + ms * Int32(MU_OPERAND_BYTES)
            for p in cutlass.range_constexpr(2):
                off = (tidx * Int32(2) + Int32(p)) * Int32(16)
                mv = cutlass.inttoptr(
                    mu_base + Int64(off), mem_space=1, dtype=Int32
                ).load(count=4, alignment=16, is_invariant=True)
                cutlass.inttoptr(dst_mu + off, mem_space=3, dtype=Int32).store(
                    mv, alignment=16
                )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.inline_ptx("bar.sync 1, 128;")
            if tidx == Int32(0):
                mbar_arrive(mu_full + ms * Int32(8))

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
        num_q_tiles = Int32(self.num_q_tiles)
        num_heads = Int32(self.num_heads)
        qt = cta_tile % num_q_tiles
        bh = cta_tile // num_q_tiles
        hh = bh % num_heads
        bb = bh // num_heads

        warp_p = tidx >> Int32(5)
        lane_p = tidx & Int32(31)

        sV_base = smem_base + Int32(self.v_off)
        sVt_base = smem_base + Int32(self.vt_off)
        sMu_base = smem_base + Int32(self.mu_off)
        q_bar = smem_base + Int32(self.q_bar_off)
        q_empty = smem_base + Int32(self.q_empty_off)
        k_full = smem_base + Int32(self.k_full_off)
        k_empty = smem_base + Int32(self.k_empty_off)
        v_full = smem_base + Int32(self.v_full_off)
        vt_full = smem_base + Int32(self.vt_full_off)
        vt_empty = smem_base + Int32(self.vt_empty_off)
        mu_full = smem_base + Int32(self.mu_full_off)
        mu_empty = smem_base + Int32(self.mu_empty_off)

        if tile_iter > Int32(0):
            mbar_wait(q_empty, (tile_iter - Int32(1)) & Int32(1))

        if cutlass.const_expr(self.is_bf16_qk):
            sQ_view = cute.make_tensor(
                sp + self.q_off,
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
            sQ_view = cute.make_tensor(
                sp + self.q_off,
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

        q_bar_ptr = cute.recast_ptr(sp + self.q_bar_off, dtype=Int64)
        k_full_ptr = cute.recast_ptr(sp + self.k_full_off, dtype=Int64)
        v_full_ptr = cute.recast_ptr(sp + self.v_full_off, dtype=Int64)

        if warp_p == Int32(0):
            if lane_p == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(
                    cute.make_ptr(Int64, q_bar, cutlass.AddressSpace.smem),
                    self.q_bytes,
                )
            cute.copy(tma_atom_q, tQgQ, tQsQ, tma_bar_ptr=q_bar_ptr)

        g_t_base = tile_iter * Int32(self.num_total_tiles)
        g_mu_base = tile_iter * Int32(self.num_mu_ops)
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
                        self.k_stage_bytes,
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
            ks_n = vts + Int32(1)
            kpar_n = vt_empty_par
            if ks_n == n_stages:
                ks_n = Int32(0)
                kpar_n = kpar_n ^ Int32(1)

            for t in cutlass.range(0, self.num_total_tiles, unroll=1):
                g_t = g_t_base + t
                vs = g_t & Int32(1)
                v_par = (g_t >> Int32(1)) & Int32(1)

                # Issue K(t + 1) and V(t + 1) before waiting on V(t) so GMEM fetch
                # overlaps with transposing V(t) -> Vt(t).
                t_next = t + Int32(1)
                if warp_p == Int32(0):
                    if t_next < Int32(self.num_total_tiles):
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
                                self.k_stage_bytes,
                            )
                        cute.copy(
                            tma_atom_k,
                            tKgK[(None, t_next)],
                            tKsK[(None, ks_n)],
                            tma_bar_ptr=k_full_ptr + ks_n,
                        )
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
                cute.arch.inline_ptx("bar.sync 1, 128;")
                if tidx == Int32(0):
                    mbar_arrive(vt_full + vts * Int32(8))

                if cutlass.const_expr(self.demean):
                    self._load_mu_tile(
                        vc_mu, sMu_base, mu_full, mu_empty, t, g_mu_base, bb, hh, tidx
                    )

                vts = ks_n
                vt_empty_par = kpar_n
                ks_n = ks_n + Int32(1)
                if ks_n == n_stages:
                    ks_n = Int32(0)
                    kpar_n = kpar_n ^ Int32(1)
        else:
            # Single sV buffer (BF16 QK with sO_acc): finish sV transpose before
            # launching the next V TMA into sV[0].
            for t in cutlass.range(0, self.num_total_tiles, unroll=1):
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
                            self.k_stage_bytes,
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

                if cutlass.const_expr(self.demean):
                    self._load_mu_tile(
                        vc_mu, sMu_base, mu_full, mu_empty, t, g_mu_base, bb, hh, tidx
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
        num_q_tiles = Int32(self.num_q_tiles)
        num_heads = Int32(self.num_heads)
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

        sQ_base = smem_base + Int32(self.q_off)
        sK_base = smem_base + Int32(self.k_off)
        sVt_base = smem_base + Int32(self.vt_off)
        sMu_base = smem_base + Int32(self.mu_off)
        sO_acc_base = smem_base + Int32(self.o_acc_off)
        q_bar = smem_base + Int32(self.q_bar_off)
        q_empty = smem_base + Int32(self.q_empty_off)
        k_full = smem_base + Int32(self.k_full_off)
        k_empty = smem_base + Int32(self.k_empty_off)
        vt_full = smem_base + Int32(self.vt_full_off)
        vt_empty = smem_base + Int32(self.vt_empty_off)
        mu_full = smem_base + Int32(self.mu_full_off)
        mu_empty = smem_base + Int32(self.mu_empty_off)

        row_scale = scale_log2
        if cutlass.const_expr(self.is_qk8):
            q_slot = bb * num_q_tiles + qt
            row_scale = row_scale * Float32(vc_q_scale[(hh, q_slot)])
        k_scale_base = bb * Int32(self.num_total_tiles)

        q_wg_off = wg_c * Int32(8192)
        desc_q0 = make_wgmma_desc(sQ_base + q_wg_off, 16, 1024, 1)
        desc_q1 = make_wgmma_desc(sQ_base + Int32(16384) + q_wg_off, 16, 1024, 1)

        o_regs = cute.make_rmem_tensor(cute.make_layout(64), Float32)
        o_regs.fill(0.0)
        p_regs = cute.make_rmem_tensor(cute.make_layout(16), Int32)
        p_next = cute.make_rmem_tensor(cute.make_layout(16), Int32)
        s_f32 = cute.make_rmem_tensor(cute.make_layout(64), Float32)
        if cutlass.const_expr(self.is_int8_qk):
            s_i32 = cute.make_rmem_tensor(cute.make_layout(64), Int32)

        m0 = Float32(-math.inf)
        m1 = Float32(-math.inf)
        m0_acc = Float32(-math.inf)
        m1_acc = Float32(-math.inf)
        row_sum0 = Float32(0.0)
        row_sum1 = Float32(0.0)
        ms0_lo = Float32(0.0)
        ms1_lo = Float32(0.0)
        ms0_hi = Float32(0.0)
        ms1_hi = Float32(0.0)

        g_t_base = tile_iter * Int32(self.num_total_tiles)
        g_mu_base = tile_iter * Int32(self.num_mu_ops)
        n_stages = Int32(self.k_stages)

        # Prologue: QK(0) + Softmax(0).
        mbar_wait(q_bar, tile_iter & Int32(1))
        ks0 = Int32(Uint32(g_t_base) % Uint32(self.k_stages))
        k_par0 = Int32(Uint32(g_t_base) // Uint32(self.k_stages)) & Int32(1)
        mbar_wait(k_full + ks0 * Int32(8), k_par0)

        if wg_c == Int32(1):
            cute.arch.inline_ptx("bar.sync 4, 256;")
        if cutlass.const_expr(self.is_int8_qk):
            self._issue_qk(
                s_i32, desc_q0, desc_q1, sK_base + ks0 * Int32(self.k_stage_bytes)
            )
        else:
            self._issue_qk(
                s_f32, desc_q0, desc_q1, sK_base + ks0 * Int32(self.k_stage_bytes)
            )
        if wg_c == Int32(0):
            cute.arch.inline_ptx("bar.arrive 4, 256;")
        else:
            cute.arch.inline_ptx("bar.arrive 3, 256;")

        cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 0;")
        if lane_in_wg == Int32(0):
            mbar_arrive(k_empty + ks0 * Int32(8))

        if cutlass.const_expr(self.is_int8_qk):
            for idx in cutlass.range(64, unroll_full=True):
                s_f32[idx] = Float32(s_i32[idx])

        ts0 = row_scale
        if cutlass.const_expr(self.is_qk8):
            ts0 = row_scale * Float32(vc_k_scale[(hh, k_scale_base)])
        m0, m1, _, _, tsum0, tsum1 = self._softmax_expcast(
            s_f32, p_regs, m0, m1, ts0, Int32(0), qlane, True
        )

        if cutlass.const_expr(self.repair_tiles > 0):
            if Int32(self.num_whole) > Int32(0):
                row_sum0 = tsum0
                row_sum1 = tsum1
        else:
            row_sum0 = tsum0
            row_sum1 = tsum1

        if cutlass.const_expr(self.demean):
            if qlane == Int32(0):
                ms0_lo = tsum0
                ms1_lo = tsum1

        # Main ping-pong loop: wait K(t) and Vt(t-1) before taking the turn,
        # then issue QK(t) and PV(t-1) back-to-back with zero intervening waits.
        vts = ks0
        vt_par = k_par0
        ks = ks0 + Int32(1)
        k_par = k_par0
        if ks == n_stages:
            ks = Int32(0)
            k_par = k_par ^ Int32(1)

        for t in cutlass.range(1, self.num_total_tiles, unroll=1):
            tm1 = t - Int32(1)

            tile_scale = row_scale
            if cutlass.const_expr(self.is_qk8):
                tile_scale = row_scale * Float32(vc_k_scale[(hh, k_scale_base + t)])

            mbar_wait(k_full + ks * Int32(8), k_par)
            mbar_wait(vt_full + vts * Int32(8), vt_par)
            sK_cur = sK_base + ks * Int32(self.k_stage_bytes)
            sVt_cur = sVt_base + vts * Int32(V_STAGE_BYTES)

            if wg_c == Int32(0):
                cute.arch.inline_ptx("bar.sync 3, 256;")
            else:
                cute.arch.inline_ptx("bar.sync 4, 256;")

            if cutlass.const_expr(self.is_int8_qk):
                self._issue_qk_and_pv(
                    s_i32, o_regs, p_regs, desc_q0, desc_q1, sK_cur, sVt_cur
                )
            else:
                self._issue_qk_and_pv(
                    s_f32, o_regs, p_regs, desc_q0, desc_q1, sK_cur, sVt_cur
                )

            if wg_c == Int32(0):
                cute.arch.inline_ptx("bar.arrive 4, 256;")
            else:
                cute.arch.inline_ptx("bar.arrive 3, 256;")

            # Wait for QK(t) only while PV(t-1) runs on Tensor Cores.
            cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 1;")
            if lane_in_wg == Int32(0):
                mbar_arrive(k_empty + ks * Int32(8))

            if cutlass.const_expr(self.is_int8_qk):
                for idx in cutlass.range(64, unroll_full=True):
                    s_f32[idx] = Float32(s_i32[idx])

            new_m0, new_m1, acc_scale0, acc_scale1, tsum0, tsum1 = (
                self._softmax_expcast(
                    s_f32, p_next, m0, m1, tile_scale, t, qlane, False
                )
            )

            _wgmma_wait_group_0_keep([p_regs[i] for i in range(16)])
            if lane_in_wg == Int32(0):
                mbar_arrive(vt_empty + vts * Int32(8))

            if cutlass.const_expr(self.demean):
                if (tm1 & Int32(7)) == Int32(7):
                    g_mu = g_mu_base + (tm1 >> Int32(3))
                    ms = g_mu & Int32(1)
                    mu_par = (g_mu >> Int32(1)) & Int32(1)
                    mbar_wait(mu_full + ms * Int32(8), mu_par)
                    ma0 = split_bf16_hi_lo_word(ms0_lo)
                    ma1 = split_bf16_hi_lo_word(ms1_lo)
                    ma2 = split_bf16_hi_lo_word(ms0_hi)
                    ma3 = split_bf16_hi_lo_word(ms1_hi)
                    desc_mu = make_wgmma_desc(
                        sMu_base + ms * Int32(MU_OPERAND_BYTES), 128, 256, 0
                    )
                    ptx_wgmma_rs(o_regs, ma0, ma1, ma2, ma3, desc_mu, "bf16", 1)
                    cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 0;")
                    if lane_in_wg == Int32(0):
                        mbar_arrive(mu_empty + ms * Int32(8))
                    ms0_lo = Float32(0.0)
                    ms1_lo = Float32(0.0)
                    ms0_hi = Float32(0.0)
                    ms1_hi = Float32(0.0)

            if cutlass.const_expr(self.use_o_acc):
                if (tm1 & Int32(SM90_O_FLUSH_PERIOD - 1)) == Int32(
                    SM90_O_FLUSH_PERIOD - 1
                ):
                    if tm1 == Int32(SM90_O_FLUSH_PERIOD - 1):
                        for idx in cutlass.range(64, unroll_full=True):
                            cutlass.inttoptr(
                                sO_acc_base
                                + (Int32(idx) * Int32(256) + tidx_c) * Int32(4),
                                mem_space=3,
                                dtype=Float32,
                            ).store(o_regs[idx], alignment=4)
                    else:
                        fs0 = cute.math.exp2(m0_acc - m0, fastmath=True)
                        fs1 = cute.math.exp2(m1_acc - m1, fastmath=True)
                        for df in cutlass.range_constexpr(16):
                            for e in cutlass.range_constexpr(4):
                                idx = df * 4 + e
                                addr = sO_acc_base + (
                                    Int32(idx) * Int32(256) + tidx_c
                                ) * Int32(4)
                                prev = cutlass.inttoptr(
                                    addr, mem_space=3, dtype=Float32
                                ).load(alignment=4)
                                fs = fs0 if e < 2 else fs1
                                cutlass.inttoptr(
                                    addr, mem_space=3, dtype=Float32
                                ).store(prev * fs + o_regs[idx], alignment=4)
                    m0_acc = m0
                    m1_acc = m1
                    o_regs.fill(0.0)

            if cute.arch.vote_any_sync((new_m0 != m0) | (new_m1 != m1)):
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

            if cutlass.const_expr(self.repair_tiles > 0):
                is_repair = (t >= Int32(self.num_whole)) & (
                    t < Int32(self.num_whole + self.repair_tiles)
                )
                if not is_repair:
                    row_sum0 = row_sum0 + tsum0
                    row_sum1 = row_sum1 + tsum1
            else:
                row_sum0 = row_sum0 + tsum0
                row_sum1 = row_sum1 + tsum1

            if cutlass.const_expr(self.demean):
                slot_in_8 = t & Int32(7)
                if slot_in_8 == qlane:
                    ms0_lo = tsum0
                    ms1_lo = tsum1
                if slot_in_8 == qlane + Int32(4):
                    ms0_hi = tsum0
                    ms1_hi = tsum1

            m0 = new_m0
            m1 = new_m1
            for idx in cutlass.range_constexpr(16):
                p_regs[idx] = p_next[idx]

            vts = ks
            vt_par = k_par
            ks = ks + Int32(1)
            if ks == n_stages:
                ks = Int32(0)
                k_par = k_par ^ Int32(1)

        # Tail: PV(N - 1) and final tile-mean restoration.
        vts_last = vts
        vt_par_last = vt_par
        mbar_wait(vt_full + vts_last * Int32(8), vt_par_last)
        if wg_c == Int32(0):
            cute.arch.inline_ptx("bar.sync 3, 256;")
        else:
            cute.arch.inline_ptx("bar.sync 4, 256;")
        self._issue_pv(
            o_regs, p_regs, sVt_base + vts_last * Int32(V_STAGE_BYTES), False
        )
        if wg_c == Int32(0):
            cute.arch.inline_ptx("bar.arrive 4, 256;")
        cute.arch.inline_ptx("wgmma.wait_group.sync.aligned 0;")
        if lane_in_wg == Int32(0):
            mbar_arrive(vt_empty + vts_last * Int32(8))

        if cutlass.const_expr(self.demean):
            g_mu_last = g_mu_base + Int32((self.num_total_tiles - 1) >> 3)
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
            fs0 = cute.math.exp2(m0_acc - m0, fastmath=True)
            fs1 = cute.math.exp2(m1_acc - m1, fastmath=True)
            for df in cutlass.range_constexpr(16):
                for e in cutlass.range_constexpr(4):
                    idx = df * 4 + e
                    addr = sO_acc_base + (Int32(idx) * Int32(256) + tidx_c) * Int32(4)
                    prev = cutlass.inttoptr(addr, mem_space=3, dtype=Float32).load(
                        alignment=4
                    )
                    fs = fs0 if e < 2 else fs1
                    o_regs[idx] = prev * fs + o_regs[idx]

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
            num_heads=self.num_heads,
            seq_len_q=self.seq_len_q,
            out_is_bf16=self.out_is_bf16,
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
        if cutlass.const_expr(self.enable_pdl):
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
                    Int64, smem_base + Int32(self.q_bar_off), cutlass.AddressSpace.smem
                ),
                1,
            )
            cute.arch.mbarrier_init(
                cute.make_ptr(
                    Int64,
                    smem_base + Int32(self.q_empty_off),
                    cutlass.AddressSpace.smem,
                ),
                2,
            )
            for st in cutlass.range_constexpr(self.k_stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.k_full_off + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    1,
                )
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.k_empty_off + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    2,
                )
            for st in cutlass.range_constexpr(self.v_stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.v_full_off + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    1,
                )
            for st in cutlass.range_constexpr(self.vt_stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.vt_full_off + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    1,
                )
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.vt_empty_off + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    2,
                )
            for st in cutlass.range_constexpr(self.mu_stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.mu_full_off + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    1,
                )
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64,
                        smem_base + Int32(self.mu_empty_off + st * 8),
                        cutlass.AddressSpace.smem,
                    ),
                    2,
                )
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        # Disjoint producer/consumer branches so ptxas honors setmaxnreg.
        if wg_idx == Int32(0):
            cute.arch.inline_ptx("setmaxnreg.dec.sync.aligned.u32 64;")
            if cutlass.const_expr(self.is_persistent):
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
            cute.arch.inline_ptx("setmaxnreg.inc.sync.aligned.u32 216;")
            if cutlass.const_expr(isinstance(softmax_scale, cute.Tensor)):
                scale_log2 = Float32(softmax_scale[Int32(0)]) * Float32(LOG2E)
            else:
                scale_log2 = Float32(softmax_scale)
            if cutlass.const_expr(self.is_persistent):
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

        if cutlass.const_expr(self.enable_pdl):
            prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)


# ---------------------------------------------------------------------------
# SM120 Warp-MMA + TMA VC-Attention Kernel
# ---------------------------------------------------------------------------
class Sm120VcAttentionKernel:
    """Warp mma.sync + TMA VC-Attention kernel for SM120."""

    def __init__(
        self,
        *,
        qk_kind: str,
        out_is_bf16: bool,
        demean: bool,
        repair_tiles: int,
        num_heads: int,
        seq_len_q: int,
        seq_len_kv: int,
        is_persistent: bool,
        max_active_clusters: int,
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
        self.is_persistent = is_persistent
        self.max_active_clusters = max_active_clusters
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
        self.v_stages = 2 if self.is_qk8 else 1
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
        tma_atom_k, tma_k, tma_atom_v, tma_v = make_kv_tma_atoms(
            k,
            v,
            is_bf16_qk=self.is_bf16_qk,
            kv_rows=Int32(self.kv_rows),
            num_heads=Int32(self.num_heads),
            batch_size=batch_size,
        )

        if cutlass.const_expr(isinstance(softmax_scale, cute.Tensor)):
            scale_arg = softmax_scale
        else:
            scale_arg = Float32(softmax_scale) * Float32(LOG2E)

        total_tiles = Int32(self.num_q_tiles * self.num_heads) * Int32(batch_size)
        if cutlass.const_expr(self.is_persistent):
            grid_ctas = cute.math.min(total_tiles, Int32(self.max_active_clusters))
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
            block=[SM120_THREADS, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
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
        num_q_tiles = Int32(self.num_q_tiles)
        num_heads = Int32(self.num_heads)
        qt = cta_tile % num_q_tiles
        bh = cta_tile // num_q_tiles
        hh = bh % num_heads
        bb = bh // num_heads

        m_ld = lane >> Int32(3)
        r_ld = lane & Int32(7)

        sK_base = smem_base + Int32(self.k_off)
        sV_base = smem_base + Int32(self.v_off)
        sMu_base = smem_base + Int32(self.mu_off)
        k_bar_base = smem_base + Int32(self.k_bar_off)
        v_bar_base = smem_base + Int32(self.v_bar_off)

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

        if tidx == Int32(0):
            for st in cutlass.range_constexpr(self.k_stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64, k_bar_base + Int32(st * 8), cutlass.AddressSpace.smem
                    ),
                    1,
                )
            for st in cutlass.range_constexpr(self.v_stages):
                cute.arch.mbarrier_init(
                    cute.make_ptr(
                        Int64, v_bar_base + Int32(st * 8), cutlass.AddressSpace.smem
                    ),
                    1,
                )
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if warp == Int32(0):
            for st in cutlass.range_constexpr(self.k_stages):
                if cutlass.const_expr(st < self.num_total_tiles):
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            cute.make_ptr(
                                Int64,
                                k_bar_base + Int32(st * 8),
                                cutlass.AddressSpace.smem,
                            ),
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
                            cute.make_ptr(
                                Int64,
                                v_bar_base + Int32(st * 8),
                                cutlass.AddressSpace.smem,
                            ),
                            V_STAGE_BYTES,
                        )
                    cute.copy(
                        tma_atom_v,
                        tVgV[(None, Int32(st))],
                        tVsV[(None, st)],
                        tma_bar_ptr=v_bar_ptr + st,
                    )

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

        row_scale = scale_log2
        if cutlass.const_expr(self.is_qk8):
            q_slot = bb * num_q_tiles + qt
            row_scale = row_scale * Float32(vc_q_scale[(hh, q_slot)])

        k_scale_base = bb * Int32(self.num_total_tiles)
        v_k16 = lane & Int32(15)
        v_row_in_32 = (
            (lane & Int32(16))
            + ((v_k16 >> Int32(2)) << Int32(1))
            + (v_k16 & Int32(1))
            + (((v_k16 & Int32(3)) >> Int32(1)) << Int32(3))
        )
        v_swz_bits = (v_row_in_32 & Int32(7)) << Int32(4)

        o_regs = cute.make_rmem_tensor(cute.make_layout(64), Float32)
        o_regs.fill(0.0)
        m0 = Float32(-math.inf)
        m1 = Float32(-math.inf)
        row_sum0 = Float32(0.0)
        row_sum1 = Float32(0.0)
        ms0_lo = Float32(0.0)
        ms1_lo = Float32(0.0)
        ms0_hi = Float32(0.0)
        ms1_hi = Float32(0.0)

        for tile_idx in cutlass.range(0, self.num_total_tiles, unroll=1):
            ks_idx = tile_idx % Int32(self.k_stages)
            kp = (tile_idx // Int32(self.k_stages)) & Int32(1)
            vs_idx = tile_idx % Int32(self.v_stages)
            vp = (tile_idx // Int32(self.v_stages)) & Int32(1)

            mbar_wait(k_bar_base + ks_idx * Int32(8), kp)
            sK_stage = sK_base + ks_idx * Int32(self.k_stage_bytes)

            s_f32 = cute.make_rmem_tensor(cute.make_layout(64), Float32)
            if cutlass.const_expr(self.is_int8_qk):
                s_acc = cute.make_rmem_tensor(cute.make_layout(64), Int32)
                s_acc.fill(0)
            else:
                s_acc = s_f32
                s_acc.fill(0.0)
            for ks in cutlass.range_constexpr(qk_k_steps):
                a0 = q_frags[ks * 4 + 0]
                a1 = q_frags[ks * 4 + 1]
                a2 = q_frags[ks * 4 + 2]
                a3 = q_frags[ks * 4 + 3]
                half_off = Int32((ks >> 2) * 16384)
                col = (Int32((ks & 3) * 32) + ((m_ld & Int32(1)) << Int32(4))) ^ (
                    r_ld << Int32(4)
                )
                for k_pair in cutlass.range_constexpr(8):
                    row = Int32(k_pair * 16) + ((m_ld >> Int32(1)) << Int32(3)) + r_ld
                    b0_lo, b0_hi, b1_lo, b1_hi = ptx_ldmatrix(
                        sK_stage + half_off + row * Int32(128) + col, False
                    )
                    n0 = k_pair * 8
                    d0, d1, d2, d3 = ptx_mma_sync(
                        a0,
                        a1,
                        a2,
                        a3,
                        b0_lo,
                        b0_hi,
                        s_acc[n0 + 0],
                        s_acc[n0 + 1],
                        s_acc[n0 + 2],
                        s_acc[n0 + 3],
                        self.qk_kind,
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
                        b1_lo,
                        b1_hi,
                        s_acc[n1 + 0],
                        s_acc[n1 + 1],
                        s_acc[n1 + 2],
                        s_acc[n1 + 3],
                        self.qk_kind,
                    )
                    s_acc[n1 + 0] = d4
                    s_acc[n1 + 1] = d5
                    s_acc[n1 + 2] = d6
                    s_acc[n1 + 3] = d7
            if cutlass.const_expr(self.is_int8_qk):
                for idx in cutlass.range(64, unroll_full=True):
                    s_f32[idx] = Float32(s_acc[idx])

            cute.arch.sync_threads()
            next_k = tile_idx + Int32(self.k_stages)
            if next_k < Int32(self.num_total_tiles):
                if warp == Int32(0):
                    cute.arch.fence_proxy("async.shared", space="cta")
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            cute.make_ptr(
                                Int64,
                                k_bar_base + ks_idx * Int32(8),
                                cutlass.AddressSpace.smem,
                            ),
                            self.k_stage_bytes,
                        )
                    cute.copy(
                        tma_atom_k,
                        tKgK[(None, next_k)],
                        tKsK[(None, ks_idx)],
                        tma_bar_ptr=k_bar_ptr + ks_idx,
                    )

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
            tm0 = cute.arch.warp_reduction_max(lm0, threads_in_group=4) * tile_scale
            tm1 = cute.arch.warp_reduction_max(lm1, threads_in_group=4) * tile_scale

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

            s0_a, s0_b = f16x2_to_f32x2(s0_acc0)
            s0_c, s0_d = f16x2_to_f32x2(s0_acc1)
            s1_a, s1_b = f16x2_to_f32x2(s1_acc0)
            s1_c, s1_d = f16x2_to_f32x2(s1_acc1)
            tile_sum0 = cute.arch.warp_reduction_sum(
                (s0_a + s0_b) + (s0_c + s0_d), threads_in_group=4
            )
            tile_sum1 = cute.arch.warp_reduction_sum(
                (s1_a + s1_b) + (s1_c + s1_d), threads_in_group=4
            )

            if cutlass.const_expr(self.repair_tiles > 0):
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
                    v0, v1, v2, v3 = ptx_ldmatrix(v_row_addr + v_col_swz, True)
                    o0 = d_pair * 8
                    r0, r1, r2, r3 = ptx_mma_sync(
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
                        v1,
                        v3,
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

            cute.arch.sync_threads()
            next_v = tile_idx + Int32(self.v_stages)
            if next_v < Int32(self.num_total_tiles):
                if warp == Int32(0):
                    cute.arch.fence_proxy("async.shared", space="cta")
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            cute.make_ptr(
                                Int64,
                                v_bar_base + vs_idx * Int32(8),
                                cutlass.AddressSpace.smem,
                            ),
                            V_STAGE_BYTES,
                        )
                    cute.copy(
                        tma_atom_v,
                        tVgV[(None, next_v)],
                        tVsV[(None, vs_idx)],
                        tma_bar_ptr=v_bar_ptr + vs_idx,
                    )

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
                        b0_lo, b0_hi, b1_lo, b1_hi = ptx_ldmatrix(
                            sMu_base + Int32(d_pair * 512) + mu_lane_off, False
                        )
                        o0 = d_pair * 8
                        r0, r1, r2, r3 = ptx_mma_sync(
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
                            "bf16",
                        )
                        o_regs[o0 + 0] = r0
                        o_regs[o0 + 1] = r1
                        o_regs[o0 + 2] = r2
                        o_regs[o0 + 3] = r3
                        o1 = o0 + 4
                        r4, r5, r6, r7 = ptx_mma_sync(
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
                            "bf16",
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
            num_heads=self.num_heads,
            seq_len_q=self.seq_len_q,
            out_is_bf16=self.out_is_bf16,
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
        if cutlass.const_expr(self.enable_pdl):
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

        if cutlass.const_expr(self.is_persistent):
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

        if cutlass.const_expr(self.enable_pdl):
            prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)


# ---------------------------------------------------------------------------
# Validation and ContextCompileSpec adapter
# ---------------------------------------------------------------------------
def _validate_vc_spec(compile_spec: Any) -> str:
    """Validate a VC-Attention context compile spec and return qk_kind."""
    if compile_spec.vc is None:
        raise ValueError("VC context compiler requires vc_config")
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

    kernel_cls = Sm90VcAttentionKernel if is_sm90 else Sm120VcAttentionKernel
    kernel = kernel_cls(
        qk_kind=qk_kind,
        out_is_bf16=compile_spec.out_dtype == torch.bfloat16,
        demean=vc_cfg.demean,
        repair_tiles=vc_cfg.repair_tiles,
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


__all__ = ["Sm90VcAttentionKernel", "Sm120VcAttentionKernel", "compile_vc_context"]
