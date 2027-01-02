# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100/SM103 CuTeDSL unified 2-CTA Fused NVFP4 MLP kernel (D in {256, 512}, I >= 512, I % 256 == 0).

Zero-spill (94-96 regs), 608-thread (19-warp) 2-CTA (256x256x64) fused FC1+SwiGLU+quant+FC2 MLP:
- Consumes 32-column gate/up grouped W1/SF1 directly via 2D TMA with zero weight repack;
- In-kernel branchless ``cp.async.cg`` hardware zero-fill gather (zero external fanout / padding memset);
- Hybrid TMEM (up to 5 strips, all 5 strips for I<=1280 -> 0 z_smem) + SMEM Z staging feeding TS MMA;
- Dynamic cluster work-stealing via ``work_cnt`` (pre-zeroed by ``_plan_cute.Workspace``).
"""

import functools
import struct
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32, Uint64
from cutlass._mlir.dialects import cute as cute_ir
from cutlass._mlir.dialects import cute_nvgpu, llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from . import _nvfp4_sm100, _plan_cute

__all__ = [
    "BLOCK_M",
    "CuteDslSm100Nvfp4Fused",
    "run_experts_fused_nvfp4_sm100",
]

BLOCK_M = _nvfp4_sm100.BLOCK_M
SF_VEC_SIZE = _nvfp4_sm100.SF_VEC_SIZE

_CAP_ACC = _nvfp4_sm100._CAP_ACC
_UP_BIAS = _nvfp4_sm100._UP_BIAS
_HALF_ALPHA_INV32K = _nvfp4_sm100._HALF_ALPHA_INV32K
_HIDDEN_GAIN = _nvfp4_sm100._HIDDEN_GAIN
_HIDDEN_GAIN_DIV6 = _nvfp4_sm100._HIDDEN_GAIN_DIV6
_FC2_SCALE = _nvfp4_sm100._FC2_SCALE

_M = 128
_N = 256
_HALF_N = 128
_K_BYTES = 128
_A_BYTES = _M * _K_BYTES  # 16 KiB
_B_BYTES = _HALF_N * _K_BYTES  # 16 KiB per CTA
_SF_BYTES = 512
_BS_BYTES = 4096  # 2 sides x 4 atoms x 512B

_SW128_DESC = (2 << 61) | (1 << 46) | (64 << 32)
_SF_DESC = (1 << 46) | (8 << 32)
_EVICT_LAST = 0x14F0000000000000
# tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 (M=256, N=256, K=64)
_MMA_IDESC_N256 = (1 << 28) | ((_N // 8) << 17) | (1 << 7) | (1 << 10)

# Exact 512-col TMEM map for 2-CTA fused MLP
_SFA_COL = 256
_SFB_COL = 288
_Z_TMEM_COL = 352
_Z_TMEM_STRIPS = 5

# SwiGLU + NVFP4 bit-exact hex literals (shared constants from _nvfp4_sm100)
_CAP_BITS = struct.unpack("<I", struct.pack("<f", _CAP_ACC))[0]
_UB_BITS = struct.unpack("<I", struct.pack("<f", _UP_BIAS))[0]
_HA_BITS = struct.unpack("<I", struct.pack("<f", _HALF_ALPHA_INV32K))[0]
_HG_BITS = struct.unpack("<I", struct.pack("<f", 0.5 * _HIDDEN_GAIN))[0]
_HGD6_BITS = struct.unpack("<I", struct.pack("<f", 0.5 * _HIDDEN_GAIN_DIV6))[0]
_HA_X2_HEX = f"0x{_HA_BITS:08x}{_HA_BITS:08x}"
_UB_X2_HEX = f"0x{_UB_BITS:08x}{_UB_BITS:08x}"


@dsl_user_op
def _tma_desc(atom, *, loc=None, ip=None):
    ptr = cute_ir.PtrType.get(Uint64.mlir_type, cute_ir.AddressSpace.generic, 64)
    op = cute_nvgpu.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    return cute_nvgpu.get_tma_desc_addr(ptr, op, loc=loc, ip=ip).toint(loc=loc, ip=ip)


@dsl_user_op
def _tma_transfer(dst, desc, coords, barrier, mask, policy, *, loc=None, ip=None):
    arity = len(coords)
    group = ".multicast::cluster" if mask is not None else ""
    idx = ", ".join("$" + str(i + 4) for i in range(arity))
    extra = ", $" + str(arity + 4) if mask is not None else ""
    ptx = (
        f"cp.async.bulk.tensor.{arity}d.cta_group::2.shared::cluster.global."
        f"mbarrier::complete_tx::bytes{group}.L2::cache_hint "
        "[$0], [$1, {" + idx + "}], [$2]" + extra + ", $3;"
    )
    params = [
        Int32(dst),
        Int64(desc),
        Int32(barrier),
        Int64(policy),
        *(Int32(x) for x in coords),
    ]
    if mask is not None:
        params.append(Uint16(mask))
    _nvfp4_sm100._asm(
        ptx,
        "r,l,r,l" + ",r" * arity + (",h" if mask is not None else ""),
        *params,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_cg_16(smem_u32, gmem_i64, src_bytes, *, loc=None, ip=None):
    _nvfp4_sm100._asm(
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        Int32(smem_u32),
        Int64(gmem_i64),
        Int32(src_bytes),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _gmem_to_rmem_v4_pred(addr, valid_i32, *, loc=None, ip=None):
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty, ty, ty, ty]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(valid_i32).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ne.s32 p, $5, 0;"
        " @p ld.global.v4.b32 {$0, $1, $2, $3}, [$4];"
        " @!p mov.b32 $0, 0; @!p mov.b32 $1, 0; @!p mov.b32 $2, 0; @!p mov.b32 $3, 0; }",
        "=r,=r,=r,=r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _cp_async_commit_wait0(*, loc=None, ip=None):
    _nvfp4_sm100._asm(
        "cp.async.commit_group; cp.async.wait_group 0;", "", loc=loc, ip=ip
    )


@dsl_user_op
def _ld_s32_v4_smem(addr, *, loc=None, ip=None):
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty, ty, ty, ty]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.s32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _st_s32_v4_smem(addr, a, b, c, d, *, loc=None, ip=None):
    _nvfp4_sm100._asm(
        "st.shared.v4.s32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        Int32(addr),
        Int32(a),
        Int32(b),
        Int32(c),
        Int32(d),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_add_u32(addr_i64, val, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [Int64(addr_i64).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "atom.relaxed.gpu.add.u32 $0, [$1], $2;",
        "=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _ld_u32_smem(addr, *, loc=None, ip=None) -> Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.b32 $0, [$1];",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@cute.jit
def _dsmem_bar_addr(bar, target):
    return _nvfp4_sm100._smem_addr_u32(cute.arch.map_dsmem_ptr(bar, target))


@cute.jit
def _wait_relaxed(bar, phase):
    _nvfp4_sm100._asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        _nvfp4_sm100._smem_addr_u32(bar),
        Int32(phase),
    )


@cute.jit
def _wait_cta_acq(bar, phase):
    _nvfp4_sm100._asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        _nvfp4_sm100._smem_addr_u32(bar),
        Int32(phase),
    )


@cute.jit
def _wait_cluster_acq(bar, phase):
    _nvfp4_sm100._asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        _nvfp4_sm100._smem_addr_u32(bar),
        Int32(phase),
    )


@cute.jit
def _arrive_cluster(bar, target):
    _nvfp4_sm100._asm(
        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [$0];",
        "r",
        _dsmem_bar_addr(bar, target),
    )


@cute.jit
def _arrive_cta(bar):
    _nvfp4_sm100._asm(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [$0];",
        "r",
        _nvfp4_sm100._smem_addr_u32(bar),
    )


@cute.jit
def _commit_mma(bar, mask):
    tcgen05.commit(bar, mask, tcgen05.CtaGroup.TWO)


@cute.jit
def _copy_sf_desc(dst, desc):
    _nvfp4_sm100._asm(
        "tcgen05.cp.cta_group::2.32x128b.warpx4 [$0], $1;",
        "r,l",
        Int32(dst),
        Int64(desc),
    )


@dsl_user_op
def _mma_n256(acc, a, b, sa, sb, accumulate, *, ts: bool = False, loc=None, ip=None):
    source = "[$1]" if ts else "$1"
    _nvfp4_sm100._asm(
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; "
        f"tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [$0], {source}, $2, $6, [$3], [$4], p; }}",
        "r,r,l,r,r,r,r" if ts else "r,l,l,r,r,r,r",
        Int32(acc),
        Int32(a) if ts else Int64(a),
        Int64(b),
        Int32(sa),
        Int32(sb),
        Int32(accumulate),
        Int32(_MMA_IDESC_N256),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _release_smem(*, loc=None, ip=None):
    _nvfp4_sm100._asm(
        "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;",
        "",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _acquire_smem(*, loc=None, ip=None):
    _nvfp4_sm100._asm(
        "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;",
        "",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tmem_wait_st(*, loc=None, ip=None):
    _nvfp4_sm100._asm("tcgen05.wait::st.sync.aligned;", "", loc=loc, ip=ip)


def _uniform_f32(x: Float32) -> Float32:
    """Bit-preserving warp-uniform Float32 via Int32 reinterpret."""
    return _nvfp4_sm100._bits_f32(
        cute.arch.make_warp_uniform(_nvfp4_sm100._f32_bits(x))
    )


@dsl_user_op
def _swiglu_quant_x64(
    tm_addr,
    z_dst,
    zs_dst,
    boost,
    restore,
    acc_free_bar,
    *,
    z_in_tmem: bool,
    tag: int = 0,
    loc=None,
    ip=None,
):
    """Zero-spill x64 TMEM load + immediate acc_free release + zero-copy f32x2 SwiGLU + NVFP4 pack.

    Consumes 32-column gate/up grouped W1 ([g0..g31, u0..u31]) so (g_{2p}, g_{2p+1})
    and (u_{2p}, u_{2p+1}) land in adjacent {R_even, R_odd} registers for zero-copy f32x2.
    """
    all64 = ",".join([f"g{i}" for i in range(32)] + [f"u{i}" for i in range(32)])
    lbl_s = f"L_sw_s_{tag}"
    code = [
        "{ .reg .f32 g<32>, u<32>, aa, ab, ta, tb;",
        ".reg .b64 c_ha, c_ub, c_rest, fac2, gx2, ux2, ax2;",
        ".reg .b32 bits, w<4>, sf<2>;",
        ".reg .b16 hw0;",
        ".reg .b8 nb<4>;",
        ".reg .pred is_unit;",
        "setp.eq.f32 is_unit, $4, 0f3f800000;",
        f"mov.b64 c_ha, {_HA_X2_HEX};",
        f"mov.b64 c_ub, {_UB_X2_HEX};",
        f"tcgen05.ld.sync.aligned.32x32b.x64.b32 {{{all64}}}, [$0];",
        "tcgen05.wait::ld.sync.aligned;",
        "{ .reg .pred ep; tcgen05.fence::before_thread_sync; "
        "elect.sync _|ep, 0xffffffff; "
        "@ep mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [$5]; }",
        f"@is_unit bra.uni {lbl_s};",
        "mov.b64 c_rest, {$4, $4};",
    ]
    for i in range(0, 32, 2):
        code.append(
            f"mov.b64 gx2, {{g{i}, g{i + 1}}}; mul.rn.f32x2 gx2, gx2, c_rest; mov.b64 {{g{i}, g{i + 1}}}, gx2;"
            f" mov.b64 ux2, {{u{i}, u{i + 1}}}; mul.rn.f32x2 ux2, ux2, c_rest; mov.b64 {{u{i}, u{i + 1}}}, ux2;"
        )
    code.append(f"{lbl_s}:")

    def start_tanh(i: int) -> str:
        j = i + 1
        return (
            f"min.f32 g{i}, g{i}, 0f{_CAP_BITS:08x}; min.f32 g{j}, g{j}, 0f{_CAP_BITS:08x};"
            f" mov.b64 gx2, {{g{i}, g{j}}}; mul.rn.f32x2 ax2, gx2, c_ha;"
            f" mov.b64 {{ta, tb}}, ax2; tanh.approx.f32 ta, ta; tanh.approx.f32 tb, tb;"
            f" min.xorsign.abs.f32 u{i}, u{i}, 0f{_CAP_BITS:08x}; min.xorsign.abs.f32 u{j}, u{j}, 0f{_CAP_BITS:08x};"
            f" mov.b64 ux2, {{u{i}, u{j}}}; add.rn.f32x2 ux2, ux2, c_ub; mov.b64 {{u{i}, u{j}}}, ux2;"
        )

    def finish_inplace(i: int) -> str:
        j = i + 1
        return (
            "mov.b64 ax2, {ta, tb};"
            f" mov.b64 gx2, {{g{i}, g{j}}}; fma.rn.f32x2 gx2, gx2, ax2, gx2;"
            f" mov.b64 ux2, {{u{i}, u{j}}}; mul.rn.f32x2 gx2, gx2, ux2;"
            f" mov.b64 {{g{i}, g{j}}}, gx2;"
        )

    def emit_tree_and_scale(base: int, sf_u: str) -> None:
        cur = [f"g{base + k}" for k in range(16)]
        t_idx = 0
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 3):
                grp = cur[i : i + 3]
                if len(grp) == 1:
                    nxt.append(grp[0])
                    continue
                if len(grp) == 2:
                    grp.append("0f00000000")
                dst = f"u{t_idx}"
                t_idx += 1
                code.append(f"max.abs.f32 {dst}, " + ", ".join(grp) + ";")
                nxt.append(dst)
            cur = nxt
        peak = cur[0]
        code.append(
            f"mul.rn.f32 aa, {peak}, 0f{_HGD6_BITS:08x};"
            f" @!is_unit mul.rn.f32 aa, aa, $3;"
            f" max.f32 aa, aa, 0f3c800000; min.f32 aa, aa, 0f43e00000;"
            f" cvt.rn.satfinite.e4m3x2.f32 hw0, 0f00000000, aa;"
            f" cvt.u32.u16 {sf_u}, hw0;"
            f" shl.b32 bits, {sf_u}, 20; add.u32 bits, bits, 0x3c000000; mov.b32 aa, bits;"
            f" rcp.approx.ftz.f32 aa, aa; mul.rn.f32 aa, aa, 0f{_HG_BITS:08x};"
            f" @!is_unit mul.rn.f32 aa, aa, $3;"
            f" mov.b64 fac2, {{aa, aa}};"
        )

    code.append(start_tanh(0))
    for p in range(8):
        code.append(finish_inplace(2 * p))
        nxt = 2 * p + 2 if p < 7 else 16
        code.append(start_tanh(nxt))

    emit_tree_and_scale(0, "sf0")

    for p in range(8):
        i = 2 * p
        code.append(
            f"mov.b64 ax2, {{g{i}, g{i + 1}}}; mul.rn.f32x2 ax2, ax2, fac2;"
            f" mov.b64 {{aa, ab}}, ax2;"
            f" cvt.rn.satfinite.e2m1x2.f32 nb{p & 3}, ab, aa;"
        )
        if p == 3:
            code.append("mov.b32 w0, {nb0, nb1, nb2, nb3};")
        elif p == 7:
            code.append("mov.b32 w1, {nb0, nb1, nb2, nb3};")
        code.append(finish_inplace(16 + i))
        if p < 7:
            code.append(start_tanh(16 + i + 2))

    emit_tree_and_scale(16, "sf1")
    for p in range(8):
        i = 16 + 2 * p
        code.append(
            f"mov.b64 ax2, {{g{i}, g{i + 1}}}; mul.rn.f32x2 ax2, ax2, fac2;"
            f" mov.b64 {{aa, ab}}, ax2;"
            f" cvt.rn.satfinite.e2m1x2.f32 nb{p & 3}, ab, aa;"
        )
        if p == 3:
            code.append("mov.b32 w2, {nb0, nb1, nb2, nb3};")
        elif p == 7:
            code.append("mov.b32 w3, {nb0, nb1, nb2, nb3};")

    code.append(
        "shl.b32 bits, sf1, 8; or.b32 bits, bits, sf0; cvt.u16.u32 hw0, bits;"
        " st.shared.u16 [$2], hw0;"
    )
    if z_in_tmem:
        code.append("tcgen05.st.sync.aligned.32x32b.x4.b32 [$1], {w0, w1, w2, w3}; }")
    else:
        code.append("st.shared.v4.b32 [$1], {w0, w1, w2, w3}; }")

    _nvfp4_sm100._asm(
        " ".join(code),
        "r,r,r,f,f,r",
        Int32(tm_addr),
        Int32(z_dst),
        Int32(zs_dst),
        Float32(boost),
        Float32(restore),
        Int32(acc_free_bar),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_fc2_acc(addr, *, loc=None, ip=None):
    """Read 32x64 FP32 FC2 accumulator via 4 x 16x32bx2.x16."""
    ty = T.f32()
    code = []
    for part in range(4):
        regs = ",".join("$" + str(16 * part + j) for j in range(16))
        base = 64 + (part >> 1)
        code.append(
            f"tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {{{regs}}}, [${base}+{32 * (part & 1)}], 16;"
        )
    code.append("tcgen05.wait::ld.sync.aligned;")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 64),
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Int32(addr + (16 << 16)).ir_value(loc=loc, ip=ip),
        ],
        " ".join(code),
        "=f," * 64 + "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(64)
    )


@dsl_user_op
def _store_fc2_bf16_v8(
    values,
    scale_f32,
    gmem_addr,
    store_out,
    *,
    row_stride_bytes: int = 1024,
    panel_id: int = 0,
    loc=None,
    ip=None,
):
    """Coalesced 4 x 256-bit BF16 streaming stores matching 16x32bx2 layout for D in {256, 512}."""
    lbl = f"L_fc2_skip_{panel_id}"
    row_blk_stride = 16 * int(row_stride_bytes)
    code = [
        "{ .reg .f32 fa, fb; .reg .b64 sc2, p; .reg .b32 o<8>; .reg .pred skip;",
        f"setp.eq.s32 skip, $2, 0; @skip bra.uni {lbl};",
        "mov.b64 sc2, {$0, $0};",
    ]
    for row_blk in range(2):
        for z in range(2):
            base_idx = 16 * row_blk + 8 * z
            for i in range(8):
                idx = base_idx + i
                code.append(
                    f"mov.b64 p, {{${3 + 2 * idx}, ${4 + 2 * idx}}}; mul.rn.f32x2 p, p, sc2; "
                    f"mov.b64 {{fa, fb}}, p; cvt.rn.bf16x2.f32 o{i}, fb, fa;"
                )
            byte_off = row_blk * row_blk_stride + z * 64
            code.append(
                f"st.global.L1::no_allocate.v8.b32 [$1+{byte_off}], {{o0, o1, o2, o3, o4, o5, o6, o7}};"
            )
    code.append(f"{lbl}: }}")
    _nvfp4_sm100._asm(
        " ".join(code),
        "f,l,r" + ",f" * 64,
        Float32(scale_f32),
        Int64(gmem_addr),
        Int32(store_out),
        *values,
        loc=loc,
        ip=ip,
    )


class CuteDslSm100Nvfp4Fused:
    """Unified zero-spill 608-thread 2-CTA Fused NVFP4 MLP (D in {256, 512}, I >= 512, I % 256 == 0)."""

    @staticmethod
    def _max_b_ring(dim: int, inter: int) -> int:
        if dim not in (256, 512) or inter < 512 or inter % 256 != 0:
            return 0
        xt = dim // 256
        zt = inter // 256
        z_smem = max(0, zt - _Z_TMEM_STRIPS)
        fixed = xt * _A_BYTES + z_smem * _A_BYTES + (xt + zt) * 4 * _SF_BYTES
        smem_cap = (
            utils.get_smem_capacity_in_bytes("sm_100") - _nvfp4_sm100._RESERVED_SMEM
        )
        if fixed >= smem_cap:
            return 0
        return (smem_cap - fixed) // (_B_BYTES + _BS_BYTES)

    def __init__(
        self,
        dim: int = _nvfp4_sm100.D_DIM,
        inter: int = _nvfp4_sm100.I_DIM,
    ) -> None:
        max_ring = self._max_b_ring(dim, inter)
        if max_ring < 2:
            raise ValueError(
                f"SM100 fused NVFP4 requires dim in (256, 512) and inter >= 512 (inter % 256 == 0) fitting in SM100 SMEM, got dim={dim} inter={inter}"
            )
        self.dim = dim
        self.inter = inter
        self.xt = dim // 256  # 1 (D=256) or 2 (D=512)
        self.zt = inter // 256  # 5 (I=1280) or 8 (I=2048)
        self.fc1_steps = (2 * inter) // 256  # 10 (I=1280) or 16 (I=2048)
        self.fc2_steps = dim // 256  # 1 (D=256) or 2 (D=512)
        self.z_tmem = min(self.zt, _Z_TMEM_STRIPS)
        self.z_smem = self.zt - self.z_tmem
        self.b_ring = min(8 if dim == 256 else 6, max_ring)
        self.meta_slots = 4

        self.weight_warp = 16
        self.mma_warp = 17
        self.work_warp = 18
        self.threads = 19 * 32

        self.x_base = 0
        self.z_base = self.xt * _A_BYTES
        self.b_base = self.z_base + self.z_smem * _A_BYTES
        self.xs_base = self.b_base + self.b_ring * _B_BYTES
        self.zs_base = self.xs_base + self.xt * 4 * _SF_BYTES
        self.bs_base = self.zs_base + self.zt * 4 * _SF_BYTES
        self.storage = self.bs_base + self.b_ring * _BS_BYTES

        arrivals: list[int] = []

        def reserve(*counts: int) -> int:
            off = len(arrivals)
            arrivals.extend(counts)
            return off

        self.b_ready = reserve(*([2] * self.b_ring))
        self.b_free = reserve(*([1] * self.b_ring))
        self.p_ready = reserve(2)
        self.p_free = reserve(1)
        self.z_ready = reserve(32, 32)
        self.z_free = reserve(1)
        self.acc_ready = reserve(1, 1)
        self.acc_free = reserve(32)
        self.q_ready = reserve(*([1] * self.meta_slots))
        self.q_free = reserve(*([18] * self.meta_slots))
        self.claim_ready = reserve(1)
        self.claim_free = reserve(1)
        self.counts = tuple(arrivals)

    @cute.jit
    def __call__(
        self,
        mAQ_u8: cute.Tensor,
        mAS_u8: cute.Tensor,
        mSrc: cute.Tensor,
        mW1_u8: cute.Tensor,
        mSF1_u8: cute.Tensor,
        mW2_u8: cute.Tensor,
        mSF2_u8: cute.Tensor,
        mOut: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        mGain: cute.Tensor,
        mCounter: cute.Tensor,
        grid_clusters: Int32,
        stream: cuda.CUstream,
    ):
        op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)

        w1_row_bytes = self.dim // 2
        w1_rows = Int32(cute.size(mW1_u8) // w1_row_bytes)
        w1_view = cute.make_tensor(
            cute.recast_ptr(mW1_u8.iterator, dtype=Uint8),
            cute.make_layout((w1_row_bytes, w1_rows)),
        )
        b_dest = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((_K_BYTES, _HALF_N))
        )
        tma_w1, _ = cpasync.make_tiled_tma_atom(
            op, w1_view, b_dest, (_K_BYTES, _HALF_N)
        )

        w2_row_bytes = self.inter // 2
        w2_rows = Int32(cute.size(mW2_u8) // w2_row_bytes)
        w2_view = cute.make_tensor(
            cute.recast_ptr(mW2_u8.iterator, dtype=Uint8),
            cute.make_layout((w2_row_bytes, w2_rows)),
        )
        tma_w2, _ = cpasync.make_tiled_tma_atom(
            op, w2_view, b_dest, (_K_BYTES, _HALF_N)
        )

        sf1_chunks = Int32(cute.size(mSF1_u8) // 128)
        sf1_view = cute.make_tensor(
            cute.recast_ptr(mSF1_u8.iterator, dtype=Uint8),
            cute.make_layout((128, sf1_chunks)),
        )
        sf_box = (128, 16)
        tma_sf1, _ = cpasync.make_tiled_tma_atom(
            op, sf1_view, cute.make_layout(sf_box), sf_box
        )

        sf2_chunks = Int32(cute.size(mSF2_u8) // 128)
        sf2_view = cute.make_tensor(
            cute.recast_ptr(mSF2_u8.iterator, dtype=Uint8),
            cute.make_layout((128, sf2_chunks)),
        )
        tma_sf2, _ = cpasync.make_tiled_tma_atom(
            op, sf2_view, cute.make_layout(sf_box), sf_box
        )

        self.kernel(
            tma_w1,
            tma_sf1,
            tma_w2,
            tma_sf2,
            mAQ_u8,
            mAS_u8,
            mSrc,
            mOut,
            mBlkExpert,
            mNumBlocks,
            mUnits,
            mNumUnits,
            mGain,
            mCounter,
            grid_clusters,
        ).launch(
            grid=(grid_clusters * 2, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def _read_meta_1lane(self, bar, meta_addr, seq):
        slot = seq & (self.meta_slots - 1)
        ph = (seq >> 2) & 1
        _wait_cta_acq(bar + self.q_ready + slot, ph)
        m_blk, e_id, store_out, valid = _ld_s32_v4_smem(meta_addr + slot * 16)
        _arrive_cta(bar + self.q_free + slot)
        return m_blk, e_id, store_out, valid

    @cute.jit
    def _stage_b_sf(self, sf_bs_desc, tbase, bar, slot, ph, bank_id: cutlass.Constexpr):
        _wait_relaxed(bar + self.b_ready + slot, ph)
        _nvfp4_sm100._tcgen05_fence_after()
        slot_desc = sf_bs_desc + Int64(slot * (_BS_BYTES >> 4))
        bank = bank_id * 4
        for i in cutlass.range_constexpr(4):
            atom_slot = bank + i
            _copy_sf_desc(
                tbase + _SFB_COL + 8 * atom_slot,
                slot_desc + Int64(i * (_SF_BYTES >> 4)),
            )
            _copy_sf_desc(
                tbase + _SFB_COL + 8 * atom_slot + 4,
                slot_desc + Int64((4 + i) * (_SF_BYTES >> 4)),
            )

    @cute.jit
    def _stage_fc2(
        self,
        sf_zs_desc,
        sf_bs_desc,
        tbase,
        bar,
        slot,
        ph,
        seq,
        panel,
        strip: cutlass.Constexpr,
    ):
        if panel == 0:
            if cutlass.const_expr(strip == 0):
                _wait_relaxed(bar + self.z_ready, seq & 1)
                _acquire_smem()
                _nvfp4_sm100._tcgen05_fence_after()
            elif cutlass.const_expr(strip == self.zt - 1):
                _wait_relaxed(bar + self.z_ready + 1, seq & 1)
                _acquire_smem()
                _nvfp4_sm100._tcgen05_fence_after()
        bank = (strip & 1) * 4
        zs_strip = sf_zs_desc + Int64(strip * 4 * (_SF_BYTES >> 4))
        for i in cutlass.range_constexpr(4):
            _copy_sf_desc(
                tbase + _SFA_COL + 4 * (bank + i),
                zs_strip + Int64(i * (_SF_BYTES >> 4)),
            )
        self._stage_b_sf(sf_bs_desc, tbase, bar, slot, ph, strip & 1)

    @cute.kernel
    def kernel(
        self,
        tma_w1,
        tma_sf1,
        tma_w2,
        tma_sf2,
        mAQ_u8: cute.Tensor,
        mAS_u8: cute.Tensor,
        mSrc: cute.Tensor,
        mOut: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        mGain: cute.Tensor,
        mCounter: cute.Tensor,
        grid_clusters: Int32,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        bidx, _, _ = cute.arch.block_idx()
        cluster_id = cute.arch.make_warp_uniform(bidx >> 1)

        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.storage,)), byte_alignment=1024
        )
        base = cute.arch.make_warp_uniform(_nvfp4_sm100._smem_addr_u32(buf.iterator))
        bar = smem.allocate_tensor(
            Int64, cute.make_layout((len(self.counts),)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((self.meta_slots * 4 + 2,)), byte_alignment=16
        ).iterator
        meta_addr = cute.arch.make_warp_uniform(_nvfp4_sm100._smem_addr_u32(meta))
        tmem_hold_addr = cute.arch.make_warp_uniform(
            _nvfp4_sm100._smem_addr_u32(meta + self.meta_slots * 4)
        )

        if warp == 0:
            cpasync.prefetch_descriptor(tma_w1)
            cpasync.prefetch_descriptor(tma_sf1)
            cpasync.prefetch_descriptor(tma_w2)
            cpasync.prefetch_descriptor(tma_sf2)
        if warp == self.weight_warp:
            with cute.arch.elect_one():
                for idx in cutlass.range_constexpr(len(self.counts)):
                    cute.arch.mbarrier_init(bar + idx, Int32(self.counts[idx]))
                cute.arch.mbarrier_init_fence()
        if warp == self.mma_warp:
            _nvfp4_sm100._asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                tmem_hold_addr,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()

        tbase = cute.arch.make_warp_uniform(Int32(_ld_u32_smem(tmem_hold_addr)))

        # ---- WARP 18: Dynamic Work-Stealing Persistent Scheduler + Branchless Zero-Fill Gather ----
        if warp == self.work_warp:
            num_blocks = mNumBlocks[0]
            num_units = mNumUnits[0]
            aq_base = mAQ_u8.iterator.toint()
            as_base = mAS_u8.iterator.toint()
            counter_addr = mCounter.iterator.toint()
            sX_u32 = base + self.x_base
            sXS_u32 = base + self.xs_base
            ticket_peer_addr = _dsmem_bar_addr(meta + self.meta_slots * 4 + 1, Int32(1))
            ticket_local_addr = _nvfp4_sm100._smem_addr_u32(
                meta + self.meta_slots * 4 + 1
            )

            seq = Int32(0)
            u_idx = cluster_id
            while u_idx < num_units:
                slot = seq & (self.meta_slots - 1)
                ph = (seq >> 2) & 1
                _wait_cta_acq(bar + self.q_free + slot, ph ^ 1)

                b0 = mUnits[u_idx]
                e_id = mBlkExpert[b0]
                m_blk = b0
                store_out = Int32(1) if rank == 0 else Int32(0)
                if b0 + 1 < num_blocks:
                    if mBlkExpert[b0 + 1] == e_id:
                        m_blk = b0 + rank
                        store_out = Int32(1)
                with cute.arch.elect_one():
                    _st_s32_v4_smem(
                        meta_addr + slot * 16, m_blk, e_id, store_out, Int32(1)
                    )
                    _arrive_cta(bar + self.q_ready + slot)

                _wait_cluster_acq(bar + self.p_free, (seq & 1) ^ 1)

                m_base = m_blk * 128 + lane
                raw0 = mSrc[m_base]
                raw1 = mSrc[m_base + 32]
                raw2 = mSrc[m_base + 64]
                raw3 = mSrc[m_base + 96]
                v0 = cutlass.select_((store_out != 0) & (raw0 >= 0), Int32(1), Int32(0))
                v1 = cutlass.select_((store_out != 0) & (raw1 >= 0), Int32(1), Int32(0))
                v2 = cutlass.select_((store_out != 0) & (raw2 >= 0), Int32(1), Int32(0))
                v3 = cutlass.select_((store_out != 0) & (raw3 >= 0), Int32(1), Int32(0))
                src0 = cutlass.max(raw0, Int32(0))
                src1 = cutlass.max(raw1, Int32(0))
                src2 = cutlass.max(raw2, Int32(0))
                src3 = cutlass.max(raw3, Int32(0))
                srcs = (src0, src1, src2, src3)
                vals = (v0, v1, v2, v3)
                aq_row_bytes = self.dim // 2
                for rp in cutlass.range_constexpr(4):
                    r = lane + rp * 32
                    sb = vals[rp] << 4
                    aq_r = aq_base + Int64(srcs[rp]) * aq_row_bytes
                    row_sw = r & 7
                    for kt in cutlass.range_constexpr(self.xt):
                        for seg in cutlass.range_constexpr(8):
                            _cp_async_cg_16(
                                sX_u32
                                + kt * _A_BYTES
                                + r * 128
                                + ((seg ^ row_sw) * 16),
                                aq_r + kt * 128 + seg * 16,
                                sb,
                            )
                sfa_lane = lane * 16
                as_stride = self.dim // 16
                as0 = as_base + Int64(src0) * as_stride
                as1 = as_base + Int64(src1) * as_stride
                as2 = as_base + Int64(src2) * as_stride
                as3 = as_base + Int64(src3) * as_stride
                a00, a01, a02, a03 = _gmem_to_rmem_v4_pred(as0, v0)
                a10, a11, a12, a13 = _gmem_to_rmem_v4_pred(as1, v1)
                a20, a21, a22, a23 = _gmem_to_rmem_v4_pred(as2, v2)
                a30, a31, a32, a33 = _gmem_to_rmem_v4_pred(as3, v3)
                _nvfp4_sm100._rmem_to_smem_v4(sXS_u32 + sfa_lane, a00, a10, a20, a30)
                _nvfp4_sm100._rmem_to_smem_v4(
                    sXS_u32 + 512 + sfa_lane, a01, a11, a21, a31
                )
                _nvfp4_sm100._rmem_to_smem_v4(
                    sXS_u32 + 1024 + sfa_lane, a02, a12, a22, a32
                )
                _nvfp4_sm100._rmem_to_smem_v4(
                    sXS_u32 + 1536 + sfa_lane, a03, a13, a23, a33
                )
                if cutlass.const_expr(self.xt == 2):
                    b00, b01, b02, b03 = _gmem_to_rmem_v4_pred(as0 + 16, v0)
                    b10, b11, b12, b13 = _gmem_to_rmem_v4_pred(as1 + 16, v1)
                    b20, b21, b22, b23 = _gmem_to_rmem_v4_pred(as2 + 16, v2)
                    b30, b31, b32, b33 = _gmem_to_rmem_v4_pred(as3 + 16, v3)
                    _nvfp4_sm100._rmem_to_smem_v4(
                        sXS_u32 + 2048 + sfa_lane, b00, b10, b20, b30
                    )
                    _nvfp4_sm100._rmem_to_smem_v4(
                        sXS_u32 + 2560 + sfa_lane, b01, b11, b21, b31
                    )
                    _nvfp4_sm100._rmem_to_smem_v4(
                        sXS_u32 + 3072 + sfa_lane, b02, b12, b22, b32
                    )
                    _nvfp4_sm100._rmem_to_smem_v4(
                        sXS_u32 + 3584 + sfa_lane, b03, b13, b23, b33
                    )
                _cp_async_commit_wait0()
                _release_smem()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    _arrive_cluster(bar + self.p_ready, Int32(0))

                ticket = Int32(0)
                if lane == 0:
                    if rank == 0:
                        _wait_cluster_acq(bar + self.claim_free, (seq & 1) ^ 1)
                        ticket = _atomic_add_u32(counter_addr, Int32(1))
                        ack = _dsmem_bar_addr(bar + self.claim_ready, Int32(1))
                        _nvfp4_sm100._asm(
                            "st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [$0], $1, [$2];",
                            "r,r,r",
                            ticket_peer_addr,
                            ticket,
                            ack,
                        )
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar + self.claim_ready, 4
                        )
                        _wait_cluster_acq(bar + self.claim_ready, seq & 1)
                        ticket = Int32(_ld_u32_smem(ticket_local_addr))
                        _arrive_cluster(bar + self.claim_free, Int32(0))
                u_idx = grid_clusters + cute.arch.shuffle_sync(ticket, offset=0)
                seq = seq + 1

            slot = seq & (self.meta_slots - 1)
            ph = (seq >> 2) & 1
            _wait_cta_acq(bar + self.q_free + slot, ph ^ 1)
            with cute.arch.elect_one():
                _st_s32_v4_smem(
                    meta_addr + slot * 16, Int32(0), Int32(0), Int32(0), Int32(0)
                )
                _arrive_cta(bar + self.q_ready + slot)

        # ---- WARP 16: Multi-Stage W1 + W2 2D TMA Producer ----
        elif warp == self.weight_warp:
            with cute.arch.elect_one():
                d_w1 = _tma_desc(tma_w1)
                d_sf1 = _tma_desc(tma_sf1)
                d_w2 = _tma_desc(tma_w2)
                d_sf2 = _tma_desc(tma_sf2)
                expected = Int32(_B_BYTES) + Int32(rank == 0) * Int32(2 * _BS_BYTES)

                w1_rows_per_e = 2 * self.inter
                sf1_tiles_per_e = 2 * self.inter // 128
                sf1_tile_chunks = self.xt * 16
                w2_rows_per_e = self.dim
                sf2_tiles_per_e = self.dim // 128
                sf2_tile_chunks = self.zt * 16

                seq = Int32(0)
                slot = Int32(0)
                ph = Int32(0)
                _m_blk, e_id, _so, valid = self._read_meta_1lane(bar, meta_addr, seq)
                while valid != 0:
                    e_w1_base = e_id * w1_rows_per_e + rank * 128
                    e_sf1_base = e_id * sf1_tiles_per_e
                    for panel in cutlass.range(self.fc1_steps, unroll=1):
                        w1_row = e_w1_base + panel * 256
                        sf1_c0 = (e_sf1_base + panel * 2) * sf1_tile_chunks
                        for k_t in cutlass.range_constexpr(self.xt):
                            _wait_relaxed(bar + self.b_free + slot, ph ^ 1)
                            ready = _dsmem_bar_addr(bar + self.b_ready + slot, Int32(0))
                            dst_b = base + self.b_base + slot * _B_BYTES
                            if rank == 0:
                                dst_sf = base + self.bs_base + slot * _BS_BYTES
                                c_s0 = sf1_c0 + k_t * 16
                                _tma_transfer(
                                    dst_sf, d_sf1, (0, c_s0), ready, 3, _EVICT_LAST
                                )
                                _tma_transfer(
                                    dst_sf + 2048,
                                    d_sf1,
                                    (0, c_s0 + sf1_tile_chunks),
                                    ready,
                                    3,
                                    _EVICT_LAST,
                                )
                            _tma_transfer(
                                dst_b,
                                d_w1,
                                (k_t * 128, w1_row),
                                ready,
                                None,
                                _EVICT_LAST,
                            )
                            _nvfp4_sm100._asm(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                "r,r",
                                ready,
                                expected,
                            )
                            slot = slot + 1
                            if slot == self.b_ring:
                                slot = Int32(0)
                                ph = ph ^ 1

                    e_w2_base = e_id * w2_rows_per_e + rank * 128
                    e_sf2_base = e_id * sf2_tiles_per_e
                    for panel in cutlass.range(self.fc2_steps, unroll=1):
                        w2_row = e_w2_base + panel * 256
                        sf2_c0 = (e_sf2_base + panel * 2) * sf2_tile_chunks
                        for strip in cutlass.range(self.zt, unroll=1):
                            _wait_relaxed(bar + self.b_free + slot, ph ^ 1)
                            ready = _dsmem_bar_addr(bar + self.b_ready + slot, Int32(0))
                            dst_b = base + self.b_base + slot * _B_BYTES
                            if rank == 0:
                                dst_sf = base + self.bs_base + slot * _BS_BYTES
                                c_s0 = sf2_c0 + strip * 16
                                _tma_transfer(
                                    dst_sf, d_sf2, (0, c_s0), ready, 3, _EVICT_LAST
                                )
                                _tma_transfer(
                                    dst_sf + 2048,
                                    d_sf2,
                                    (0, c_s0 + sf2_tile_chunks),
                                    ready,
                                    3,
                                    _EVICT_LAST,
                                )
                            _tma_transfer(
                                dst_b,
                                d_w2,
                                (strip * 128, w2_row),
                                ready,
                                None,
                                _EVICT_LAST,
                            )
                            _nvfp4_sm100._asm(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                "r,r",
                                ready,
                                expected,
                            )
                            slot = slot + 1
                            if slot == self.b_ring:
                                slot = Int32(0)
                                ph = ph ^ 1

                    seq = seq + 1
                    _m_blk, e_id, _so, valid = self._read_meta_1lane(
                        bar, meta_addr, seq
                    )

        # ---- WARP 17: Leader 2-CTA MMA Consumer ----
        elif warp == self.mma_warp:
            if rank == 0:
                with cute.arch.elect_one():
                    ad0 = Int64(((base + self.x_base) >> 4) & 0x3FFF) | Int64(
                        _SW128_DESC
                    )
                    ad1 = Int64(
                        ((base + self.x_base + _A_BYTES) >> 4) & 0x3FFF
                    ) | Int64(_SW128_DESC)
                    bd_base = Int64(((base + self.b_base) >> 4) & 0x3FFF) | Int64(
                        _SW128_DESC
                    )
                    sf_xs_desc = Int64(((base + self.xs_base) >> 4) & 0x3FFF) | Int64(
                        _SF_DESC
                    )
                    sf_zs_desc = Int64(((base + self.zs_base) >> 4) & 0x3FFF) | Int64(
                        _SF_DESC
                    )
                    sf_bs_desc = Int64(((base + self.bs_base) >> 4) & 0x3FFF) | Int64(
                        _SF_DESC
                    )
                    mask = Int32(3)

                    seq = Int32(0)
                    s_cur = Int32(0)
                    ph_cur = Int32(0)
                    acc_f_ph = Int32(0)
                    _m_blk, _e_id, _so, valid = self._read_meta_1lane(
                        bar, meta_addr, seq
                    )
                    while valid != 0:
                        _wait_relaxed(bar + self.p_ready, seq & 1)
                        _acquire_smem()
                        _nvfp4_sm100._tcgen05_fence_after()
                        for j in cutlass.range_constexpr(4 * self.xt):
                            _copy_sf_desc(
                                tbase + _SFA_COL + 4 * j,
                                sf_xs_desc + Int64(j * (_SF_BYTES >> 4)),
                            )

                        for panel in cutlass.range(self.fc1_steps, unroll=2):
                            if cutlass.const_expr(self.xt == 1):
                                self._stage_b_sf(
                                    sf_bs_desc, tbase, bar, s_cur, ph_cur, 0
                                )
                                bd0 = bd_base + Int64(s_cur * (_B_BYTES >> 4))
                                _wait_relaxed(bar + self.acc_free, acc_f_ph ^ 1)
                                acc_f_ph = acc_f_ph ^ 1
                                _nvfp4_sm100._tcgen05_fence_after()
                                for ks in cutlass.range_constexpr(4):
                                    _mma_n256(
                                        tbase,
                                        ad0 + Int64(ks * 2),
                                        bd0 + Int64(ks * 2),
                                        tbase + _SFA_COL + 4 * ks,
                                        tbase + _SFB_COL + 8 * ks,
                                        ks,
                                    )
                                _commit_mma(bar + self.b_free + s_cur, mask)
                                _commit_mma(bar + self.acc_ready + (panel & 1), mask)
                                s_cur = s_cur + 1
                                if s_cur == self.b_ring:
                                    s_cur = Int32(0)
                                    ph_cur = ph_cur ^ 1
                            else:
                                s0, ph0 = s_cur, ph_cur
                                s1 = s0 + 1
                                ph1 = ph0
                                if s1 == self.b_ring:
                                    s1 = Int32(0)
                                    ph1 = ph0 ^ 1
                                self._stage_b_sf(sf_bs_desc, tbase, bar, s0, ph0, 0)
                                self._stage_b_sf(sf_bs_desc, tbase, bar, s1, ph1, 1)
                                bd0 = bd_base + Int64(s0 * (_B_BYTES >> 4))
                                bd1 = bd_base + Int64(s1 * (_B_BYTES >> 4))

                                _wait_relaxed(bar + self.acc_free, acc_f_ph ^ 1)
                                acc_f_ph = acc_f_ph ^ 1
                                _nvfp4_sm100._tcgen05_fence_after()
                                for ks in cutlass.range_constexpr(4):
                                    _mma_n256(
                                        tbase,
                                        ad0 + Int64(ks * 2),
                                        bd0 + Int64(ks * 2),
                                        tbase + _SFA_COL + 4 * ks,
                                        tbase + _SFB_COL + 8 * ks,
                                        ks,
                                    )
                                _commit_mma(bar + self.b_free + s0, mask)
                                for ks in cutlass.range_constexpr(4):
                                    _mma_n256(
                                        tbase,
                                        ad1 + Int64(ks * 2),
                                        bd1 + Int64(ks * 2),
                                        tbase + _SFA_COL + 4 * (4 + ks),
                                        tbase + _SFB_COL + 8 * (4 + ks),
                                        4 + ks,
                                    )
                                _commit_mma(bar + self.b_free + s1, mask)
                                _commit_mma(bar + self.acc_ready + (panel & 1), mask)
                                s_cur = s1 + 1
                                ph_cur = ph1
                                if s_cur == self.b_ring:
                                    s_cur = Int32(0)
                                    ph_cur = ph_cur ^ 1

                        _commit_mma(bar + self.p_free, mask)

                        for panel in cutlass.range(self.fc2_steps, unroll=1):
                            sl0, ph0 = s_cur, ph_cur
                            sl1 = sl0 + 1
                            ph1 = ph0
                            if sl1 == self.b_ring:
                                sl1 = Int32(0)
                                ph1 = ph0 ^ 1
                            self._stage_fc2(
                                sf_zs_desc,
                                sf_bs_desc,
                                tbase,
                                bar,
                                sl0,
                                ph0,
                                seq,
                                panel,
                                0,
                            )
                            self._stage_fc2(
                                sf_zs_desc,
                                sf_bs_desc,
                                tbase,
                                bar,
                                sl1,
                                ph1,
                                seq,
                                panel,
                                1,
                            )
                            bd_pre0 = bd_base + Int64(sl0 * (_B_BYTES >> 4))
                            bd_pre1 = bd_base + Int64(sl1 * (_B_BYTES >> 4))

                            _wait_relaxed(bar + self.acc_free, acc_f_ph ^ 1)
                            acc_f_ph = acc_f_ph ^ 1
                            _nvfp4_sm100._tcgen05_fence_after()

                            sl_run, ph_run = sl0, ph0
                            for strip in cutlass.range_constexpr(self.zt):
                                bank = (strip & 1) * 4
                                bd_c = bd_pre0
                                if cutlass.const_expr(strip == 1):
                                    bd_c = bd_pre1
                                elif cutlass.const_expr(strip >= 2):
                                    self._stage_fc2(
                                        sf_zs_desc,
                                        sf_bs_desc,
                                        tbase,
                                        bar,
                                        sl_run,
                                        ph_run,
                                        seq,
                                        panel,
                                        strip,
                                    )
                                    bd_c = bd_base + Int64(sl_run * (_B_BYTES >> 4))

                                for ks in cutlass.range_constexpr(4):
                                    j = strip * 4 + ks
                                    sa = tbase + _SFA_COL + 4 * (bank + ks)
                                    sb = tbase + _SFB_COL + 8 * (bank + ks)
                                    if cutlass.const_expr(strip < self.z_tmem):
                                        ad_tm = (
                                            tbase + _Z_TMEM_COL + strip * 32 + ks * 8
                                        )
                                        _mma_n256(
                                            tbase,
                                            ad_tm,
                                            bd_c + Int64(ks * 2),
                                            sa,
                                            sb,
                                            j,
                                            ts=True,
                                        )
                                    else:
                                        lo = (
                                            base
                                            + self.z_base
                                            + (strip - self.z_tmem) * _A_BYTES
                                        )
                                        ad_sm = Int64(
                                            ((lo >> 4) & 0x3FFF) + ks * 2
                                        ) | Int64(_SW128_DESC)
                                        _mma_n256(
                                            tbase,
                                            ad_sm,
                                            bd_c + Int64(ks * 2),
                                            sa,
                                            sb,
                                            j,
                                            ts=False,
                                        )
                                _commit_mma(bar + self.b_free + sl_run, mask)
                                sl_run = sl_run + 1
                                if sl_run == self.b_ring:
                                    sl_run = Int32(0)
                                    ph_run = ph_run ^ 1
                            _commit_mma(bar + self.acc_ready + (panel & 1), mask)
                            s_cur, ph_cur = sl_run, ph_run

                        _commit_mma(bar + self.z_free, mask)
                        seq = seq + 1
                        _m_blk, _e_id, _so, valid = self._read_meta_1lane(
                            bar, meta_addr, seq
                        )
            else:
                with cute.arch.elect_one():
                    seq = Int32(0)
                    _m_blk, _e_id, _so, valid = self._read_meta_1lane(
                        bar, meta_addr, seq
                    )
                    while valid != 0:
                        seq = seq + 1
                        _m_blk, _e_id, _so, valid = self._read_meta_1lane(
                            bar, meta_addr, seq
                        )

        # ---- WARPS 0..15: 4 Epilogue WGs (64 cols each, zero-copy f32x2 SwiGLU) ----
        else:
            wg = warp >> 2
            row0 = (warp & 3) * 32
            tm_acc = cute.arch.make_warp_uniform(tbase + (row0 << 16) + wg * 64)
            free_addr = cute.arch.make_warp_uniform(
                _dsmem_bar_addr(bar + self.acc_free, Int32(0))
            )
            tm_z_even = cute.arch.make_warp_uniform(
                tbase + (row0 << 16) + _Z_TMEM_COL + wg * 4
            )
            zs_base_row = (
                base
                + self.zs_base
                + ((row0 + lane) & 31) * 16
                + (((row0 + lane) >> 5) & 3) * 4
                + (wg & 1) * 2
                + (wg >> 1) * _SF_BYTES
            )

            boost = _uniform_f32(mGain[0].to(Float32))
            restore = _uniform_f32(mGain[1].to(Float32))

            seq = Int32(0)
            ar0_ph = Int32(0)
            ar1_ph = Int32(0)
            slot_m = seq & (self.meta_slots - 1)
            _wait_cta_acq(bar + self.q_ready + slot_m, (seq >> 2) & 1)
            _, _, _, valid_raw = _ld_s32_v4_smem(meta_addr + slot_m * 16)
            valid = cute.arch.make_warp_uniform(valid_raw)
            while valid != 0:
                _wait_cluster_acq(bar + self.z_free, (seq & 1) ^ 1)

                for strip in cutlass.range(self.z_tmem, unroll=1):
                    _wait_relaxed(bar + self.acc_ready, ar0_ph)
                    ar0_ph = ar0_ph ^ 1
                    _nvfp4_sm100._tcgen05_fence_after()
                    sc0 = zs_base_row + strip * (4 * _SF_BYTES)
                    tz0 = tm_z_even + strip * 32
                    _swiglu_quant_x64(
                        tm_acc,
                        tz0,
                        sc0,
                        boost,
                        restore,
                        free_addr,
                        z_in_tmem=True,
                        tag=0,
                    )
                    _wait_relaxed(bar + self.acc_ready + 1, ar1_ph)
                    ar1_ph = ar1_ph ^ 1
                    _nvfp4_sm100._tcgen05_fence_after()
                    _swiglu_quant_x64(
                        tm_acc,
                        tz0 + 16,
                        sc0 + 2 * _SF_BYTES,
                        boost,
                        restore,
                        free_addr,
                        z_in_tmem=True,
                        tag=1,
                    )
                    if cutlass.const_expr(self.z_smem == 0):
                        if strip == self.z_tmem - 2:
                            _tmem_wait_st()
                            _release_smem()
                            _nvfp4_sm100._tcgen05_fence_before()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                _arrive_cluster(bar + self.z_ready, Int32(0))
                        elif strip == self.z_tmem - 1:
                            _tmem_wait_st()
                            _release_smem()
                            _nvfp4_sm100._tcgen05_fence_before()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                _arrive_cluster(bar + self.z_ready + 1, Int32(0))
                    elif cutlass.const_expr(self.z_smem == 1):
                        if strip == self.z_tmem - 1:
                            _tmem_wait_st()
                            _release_smem()
                            _nvfp4_sm100._tcgen05_fence_before()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                _arrive_cluster(bar + self.z_ready, Int32(0))

                if cutlass.const_expr(self.z_smem > 0):
                    row_cur = row0 + cute.arch.lane_idx()
                    sm_z_even = (
                        base + self.z_base + row_cur * 128 + ((wg ^ (row_cur & 7)) * 16)
                    )
                    for sm_s in cutlass.range(self.z_smem, unroll=1):
                        strip = self.z_tmem + sm_s
                        _wait_relaxed(bar + self.acc_ready, ar0_ph)
                        ar0_ph = ar0_ph ^ 1
                        _nvfp4_sm100._tcgen05_fence_after()
                        sc0 = zs_base_row + strip * (4 * _SF_BYTES)
                        sm0 = sm_z_even + sm_s * _A_BYTES
                        _swiglu_quant_x64(
                            tm_acc,
                            sm0,
                            sc0,
                            boost,
                            restore,
                            free_addr,
                            z_in_tmem=False,
                            tag=2,
                        )
                        _wait_relaxed(bar + self.acc_ready + 1, ar1_ph)
                        ar1_ph = ar1_ph ^ 1
                        _nvfp4_sm100._tcgen05_fence_after()
                        _swiglu_quant_x64(
                            tm_acc,
                            sm0 ^ 64,
                            sc0 + 2 * _SF_BYTES,
                            boost,
                            restore,
                            free_addr,
                            z_in_tmem=False,
                            tag=3,
                        )
                        if sm_s == self.z_smem - 2:
                            _tmem_wait_st()
                            _release_smem()
                            _nvfp4_sm100._tcgen05_fence_before()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                _arrive_cluster(bar + self.z_ready, Int32(0))
                        elif sm_s == self.z_smem - 1:
                            _release_smem()
                            _nvfp4_sm100._tcgen05_fence_before()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                _arrive_cluster(bar + self.z_ready + 1, Int32(0))

                m_blk_raw, _, store_out_raw, _ = _ld_s32_v4_smem(
                    meta_addr + slot_m * 16
                )
                m_blk = cute.arch.make_warp_uniform(m_blk_raw)
                store_out = cute.arch.make_warp_uniform(store_out_raw)
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    _arrive_cta(bar + self.q_free + slot_m)

                fc2_scale = restore * Float32(_FC2_SCALE)
                ln = cute.arch.lane_idx()
                first_row = row0 + (ln & 15)
                col0 = wg * 64 + (ln >> 4) * 16
                row_stride_bytes = self.dim * 2
                dst_lo = (
                    mOut.iterator.toint()
                    + (Int64(m_blk) * 128 + Int64(first_row)) * row_stride_bytes
                    + Int64(col0 * 2)
                )

                _wait_relaxed(bar + self.acc_ready, ar0_ph)
                ar0_ph = ar0_ph ^ 1
                _nvfp4_sm100._tcgen05_fence_after()
                v0 = _load_fc2_acc(tm_acc)
                _nvfp4_sm100._tcgen05_fence_before()
                with cute.arch.elect_one():
                    _arrive_cluster(bar + self.acc_free, Int32(0))
                _store_fc2_bf16_v8(
                    v0,
                    fc2_scale,
                    dst_lo,
                    store_out,
                    row_stride_bytes=row_stride_bytes,
                    panel_id=0,
                )

                if cutlass.const_expr(self.fc2_steps == 2):
                    _wait_relaxed(bar + self.acc_ready + 1, ar1_ph)
                    ar1_ph = ar1_ph ^ 1
                    _nvfp4_sm100._tcgen05_fence_after()
                    v1 = _load_fc2_acc(tm_acc)
                    _nvfp4_sm100._tcgen05_fence_before()
                    with cute.arch.elect_one():
                        _arrive_cluster(bar + self.acc_free, Int32(0))
                    _store_fc2_bf16_v8(
                        v1,
                        fc2_scale,
                        dst_lo + 512,
                        store_out,
                        row_stride_bytes=row_stride_bytes,
                        panel_id=1,
                    )

                seq = seq + 1
                slot_m = seq & (self.meta_slots - 1)
                _wait_cta_acq(bar + self.q_ready + slot_m, (seq >> 2) & 1)
                _, _, _, valid_raw = _ld_s32_v4_smem(meta_addr + slot_m * 16)
                valid = cute.arch.make_warp_uniform(valid_raw)

            cute.arch.sync_warp()
            with cute.arch.elect_one():
                _arrive_cta(bar + self.q_free + slot_m)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _nvfp4_sm100._asm(
                "tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase
            )


@functools.cache
def _compiled_fused(dim: int, inter: int, dev: int):
    maj, mn = _nvfp4_sm100._check_sm100(dev)

    def _fake_u8_16(div: int):
        return cute.runtime.make_fake_tensor(
            Uint8, (cute.sym_int64(divisibility=div),), stride=(1,), assumed_align=16
        )

    return cute.compile(
        CuteDslSm100Nvfp4Fused(dim, inter),
        _nvfp4_sm100._fake_2d(Uint8, dim // 2),
        _nvfp4_sm100._fake_2d(Uint8, dim // 16),
        _nvfp4_sm100._fake_vec(Int32),
        _fake_u8_16(dim // 2),
        _fake_u8_16(128),
        _fake_u8_16(inter // 2),
        _fake_u8_16(128),
        _nvfp4_sm100._fake_2d(cutlass.BFloat16, dim),
        _nvfp4_sm100._fake_vec(Int32),
        _nvfp4_sm100._fake_vec(Int32),
        _nvfp4_sm100._fake_vec(Int32),
        _nvfp4_sm100._fake_vec(Int32),
        _nvfp4_sm100._fake_vec(Float32),
        _nvfp4_sm100._fake_vec(Int32),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{maj}{mn}a",
    )


def run_experts_fused_nvfp4_sm100(
    aq: torch.Tensor,
    scales: torch.Tensor,
    gain: torch.Tensor,
    src: torch.Tensor,
    blk_e: torch.Tensor,
    nvb: torch.Tensor,
    units: Tuple[torch.Tensor, torch.Tensor],
    weights: Tuple[torch.Tensor, ...],
    capacity: int,
    *,
    max_units: Optional[int] = None,
    work_cnt: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run unified 2-CTA SM100 Fused NVFP4 MLP (D in {256, 512}, I >= 512, I % 256 == 0, 0 spill).

    ``work_cnt``: optional pre-zeroed contiguous int32[>=1] work-stealing counter (e.g. from
    ``_plan_cute.Workspace(..., work_cnt=True)``).
    """
    target_device = aq.device
    if (
        not aq.is_cuda
        or aq.ndim != 2
        or aq.dtype != torch.uint8
        or not aq.is_contiguous()
        or aq.data_ptr() % 16
    ):
        raise ValueError(
            f"aq must be contiguous 16B-aligned 2D uint8 on CUDA, got {tuple(aq.shape)} {aq.dtype}"
        )
    dim = aq.shape[1] * 2
    if dim not in (256, 512):
        raise ValueError(f"SM100 fused NVFP4 requires dim in (256, 512), got dim={dim}")
    if len(weights) < 4:
        raise ValueError(
            f"weights must contain at least 4 tensors (w1, sf1, w2, sf2), got {len(weights)}"
        )
    w1, sf1, w2, sf2 = weights[:4]
    if w2.ndim != 2:
        raise ValueError(f"invalid w2 tensor: {tuple(w2.shape)} {w2.dtype}")
    inter = w2.shape[1] * 2
    if CuteDslSm100Nvfp4Fused._max_b_ring(dim, inter) < 2:
        raise ValueError(
            f"SM100 fused NVFP4 requires dim in (256, 512) and inter >= 512 (inter % 256 == 0) fitting in SM100 SMEM, got dim={dim} inter={inter}"
        )
    if (
        scales.device != target_device
        or scales.shape != (aq.shape[0], dim // SF_VEC_SIZE)
        or scales.dtype != torch.float8_e4m3fn
        or not scales.is_contiguous()
        or scales.data_ptr() % 16
    ):
        raise ValueError(
            f"scales must be contiguous 16B-aligned float8_e4m3fn [{aq.shape[0]}, {dim // SF_VEC_SIZE}] on {target_device}"
        )
    if (
        gain.device != target_device
        or gain.dtype != torch.float32
        or gain.numel() < 2
        or not gain.is_contiguous()
    ):
        raise ValueError(f"gain must be contiguous float32 [2] on {target_device}")
    if capacity < 0 or capacity % BLOCK_M != 0:
        raise ValueError(
            f"capacity must be a non-negative multiple of {BLOCK_M}, got {capacity}"
        )
    if (
        w1.device != target_device
        or w1.dtype != torch.uint8
        or w1.ndim != 2
        or w1.shape[1] != dim // 2
        or w1.shape[0] % (2 * inter) != 0
        or not w1.is_contiguous()
        or w1.data_ptr() % 16
    ):
        raise ValueError(f"invalid w1 tensor: {tuple(w1.shape)} {w1.dtype}")
    if (
        w2.device != target_device
        or w2.dtype != torch.uint8
        or w2.shape[0] % dim != 0
        or not w2.is_contiguous()
        or w2.data_ptr() % 16
    ):
        raise ValueError(f"invalid w2 tensor: {tuple(w2.shape)} {w2.dtype}")
    groups_fc1 = w1.shape[0] // (2 * inter)
    groups_fc2 = w2.shape[0] // dim
    if groups_fc1 <= 0 or groups_fc1 != groups_fc2:
        raise ValueError(
            f"expert group count mismatch: w1 has {groups_fc1}, w2 has {groups_fc2}"
        )
    expected_sf1 = (groups_fc1 * (2 * inter // 128), dim // 64, 32, 4, 4)
    expected_sf2 = (groups_fc2 * (dim // 128), inter // 64, 32, 4, 4)
    if (
        sf1.device != target_device
        or sf1.dtype != torch.float8_e4m3fn
        or tuple(sf1.shape) != expected_sf1
        or not sf1.is_contiguous()
        or sf1.data_ptr() % 16
    ):
        raise ValueError(
            f"sf1 must be contiguous 16B-aligned {expected_sf1} float8_e4m3fn"
        )
    if (
        sf2.device != target_device
        or sf2.dtype != torch.float8_e4m3fn
        or tuple(sf2.shape) != expected_sf2
        or not sf2.is_contiguous()
        or sf2.data_ptr() % 16
    ):
        raise ValueError(
            f"sf2 must be contiguous 16B-aligned {expected_sf2} float8_e4m3fn"
        )
    u_buf, n_u = units
    total_tiles = capacity // BLOCK_M
    for name, t, min_n in (
        ("src", src, capacity),
        ("blk_e", blk_e, total_tiles),
        ("nvb", nvb, 1),
        ("units", u_buf, total_tiles),
        ("num_units", n_u, 1),
    ):
        if (
            t.device != target_device
            or t.dtype != torch.int32
            or not t.is_contiguous()
            or t.numel() < min_n
        ):
            raise ValueError(
                f"{name} must be contiguous int32 with numel >= {min_n} on {target_device}"
            )
    if work_cnt is not None and (
        work_cnt.device != target_device
        or work_cnt.dtype != torch.int32
        or not work_cnt.is_contiguous()
        or work_cnt.numel() < 1
    ):
        raise ValueError(f"work_cnt must be contiguous int32 [>=1] on {target_device}")

    dev = (
        target_device.index
        if target_device.index is not None
        else torch.cuda.current_device()
    )
    _nvfp4_sm100._check_sm100(dev)
    slots = torch.empty((capacity, dim), dtype=torch.bfloat16, device=target_device)
    if capacity == 0:
        return slots
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    max_clusters = sm_count // 2
    ub = total_tiles if max_units is None else min(total_tiles, int(max_units))
    grid_clusters = max(1, min(max_clusters, ub))
    if work_cnt is None:
        work_cnt = torch.empty((1,), dtype=torch.int32, device=target_device)
        _plan_cute._memset0(work_cnt)
    _compiled_fused(dim, inter, dev)(
        aq,
        scales.view(torch.uint8),
        src,
        w1.view(torch.uint8).reshape(-1),
        sf1.view(torch.uint8).reshape(-1),
        w2.view(torch.uint8).reshape(-1),
        sf2.view(torch.uint8).reshape(-1),
        slots,
        blk_e,
        nvb,
        u_buf,
        n_u,
        gain,
        work_cnt,
        int(grid_clusters),
    )
    return slots
