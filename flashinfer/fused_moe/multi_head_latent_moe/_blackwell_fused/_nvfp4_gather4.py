# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact SM103 1-pass linear NVFP4 global-gain quantize + 2-CTA SW128 TMA tile::gather4."""

from __future__ import annotations

import ctypes
import logging
import struct
from functools import lru_cache
from time import perf_counter

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute  # noqa: PLR0402 - Repository CuTe import convention.
import torch
from cutlass import Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op

from ._dispatch import (
    _EXPERTS,
    _LANES,
    _TOP_K,
    _WARPS,
    _ld_v4x2_noalloc,
    _ld_v8_noalloc,
    _st_u32_noalloc,
    _st_v2_noalloc,
)
from ._nvfp4_k96_tanh import GroupedNvfp4K96Tanh, _spin_then_cluster_acquire
from ._nvfp4_swiglu_pipe import _swiglu_oai_x64_tanh_opt, _tree_max_floor
from ._primitives import (
    _A_BYTES,
    _EVICT_NORMAL,
    _K_BYTES,
    _M,
    _SF_BYTES,
    _asm,
    _bar_address,
    _descriptor,
    _ld_shared_v4_s32,
    _load_words,
    _release_smem,
    ld_shared_u32,
    shared_address,
    st_shared_v4_u32,
)

_LOG = logging.getLogger(__name__)
_DIM = 512
_ROW_BYTES = 256  # D=512 NVFP4 elements = 256 bytes/row
_SF_ROW_BYTES = 32  # D/16 = 32 E4M3 scale bytes/row
_QG4_X_EF_MAX_ROWS = 1_000_000  # SM103 ISO + co-resident L2::evict_first crossover
_GATHER4_GROUPS = _M // 4  # 32 groups of 4 rows per 128-row CTA tile
_GATHER4_BYTES = 4 * _K_BYTES  # 512 B per tile::gather4 op
# SM103 228-warp BF16 combine-overlap dispatch thresholds (pure hardware tanh, 0-bit exact):
# - T < 46,968: single-launch avoids split drain at the cold-weight HBM floor.
# - 46,968 <= T < 93,800 (or H % 4 != 0): 2-stage split hides ~45% of BF16 combine.
# - T >= 93,800 and H % 4 == 0: 4-stage split hides ~67.5% of BF16 combine.
_COMBINE_OVERLAP_MIN_TOKENS = 46_968
_COMBINE_OVERLAP_4STAGE_MIN_TOKENS = 93_800
_COMBINE_OVERLAP_FRAC = 0.90
_COMBINE_OVERLAP_MAX_STAGES = 4
_BF16_COMP_EVICT_MAX_ROWS = 200_000
_QG4_FLOOR_F32 = "0f3dc00000"  # 0.09375f * (1/6) == 2^-6 (0x3c800000)
_E4M3_INV_PRECON = (
    0x43000000,
    0x42E38E39,
    0x42CCCCCD,
    0x42BA2E8C,
    0x42AAAAAB,
    0x429D89D9,
    0x42924925,
    0x42888889,
)

_TENSORMAP_BYTES = 128
_TENSORMAP_WORDS = 16


def _tensormap_to_bytes(tmap) -> bytes:
    """Extract all 128 raw bytes of a CUDA CUtensorMap across cuda-python binding versions."""
    get_ptr = getattr(tmap, "getPtr", None)
    if get_ptr is not None:
        return ctypes.string_at(int(get_ptr()), _TENSORMAP_BYTES)
    opaque = getattr(tmap, "opaque", None)
    if opaque is not None:
        if len(opaque) == _TENSORMAP_WORDS:
            return struct.pack("<16Q", *(int(w) for w in opaque))
        raw = bytes(opaque)
        if len(raw) == _TENSORMAP_BYTES:
            return raw
    raw = bytes(memoryview(tmap))
    if len(raw) != _TENSORMAP_BYTES:
        raise RuntimeError(
            f"Expected {_TENSORMAP_BYTES}-byte CUtensorMap, got {len(raw)} bytes"
        )
    return raw


def encode_nvfp4_gather4_tma_bytes(data_ptr: int, n_rows: int) -> bytes:
    """Encode an SM103 2D SWIZZLE_128B box=(128,1) 128-byte CUtensorMap for NVFP4 tile::gather4."""
    if data_ptr % 16 != 0:
        raise ValueError(
            f"q_src base pointer must be 16-byte aligned, got 0x{data_ptr:x}"
        )
    if n_rows < 1:
        raise ValueError(f"n_rows must be >= 1 for TMA tensor map, got {n_rows}")
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        int(data_ptr),
        [cuda.cuuint64_t(_ROW_BYTES), cuda.cuuint64_t(int(n_rows))],
        [cuda.cuuint64_t(_ROW_BYTES)],
        [cuda.cuuint32_t(_K_BYTES), cuda.cuuint32_t(1)],
        [cuda.cuuint32_t(1), cuda.cuuint32_t(1)],
        cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed with {err}")
    return _tensormap_to_bytes(tmap)


@dsl_user_op
def acquire_tensormap_global(desc_addr, *, loc=None, ip=None):
    """Establish system-scope tensormap-proxy visibility for a 128-byte global CUtensorMap."""
    _asm(
        "fence.proxy.tensormap::generic.acquire.sys [$0], 128;",
        "l",
        Int64(desc_addr),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def prefetch_tensormap_global(desc_addr, *, loc=None, ip=None):
    """Prefetch a 64B-aligned global CUtensorMap into the SM TMA descriptor cache."""
    _asm("prefetch.tensormap [$0];", "l", Int64(desc_addr), loc=loc, ip=ip)


@dsl_user_op
def transfer_gather4_2cta(
    dst,
    desc_addr,
    col,
    r0,
    r1,
    r2,
    r3,
    barrier,
    policy,
    *,
    loc=None,
    ip=None,
):
    """Issue a 2-CTA SM103 2D SWIZZLE_128B TMA tile::gather4 (4 rows x 128 B = 512 B)."""
    ptx = (
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4."
        "mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint "
        "[$0], [$1, {$3, $4, $5, $6, $7}], [$2], $8;"
    )
    _asm(
        ptx,
        "r,l,r,r,r,r,r,r,l",
        Int32(dst),
        Int64(desc_addr),
        Int32(barrier),
        Int32(col),
        Int32(r0),
        Int32(r1),
        Int32(r2),
        Int32(r3),
        Int64(policy),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_v8_cached(addr, *, loc=None, ip=None):
    """256-bit L2-cached global load for 32B/row linear mQScales."""
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@cute.jit
def load_x_gather4_nvfp4(
    x_desc_addr,
    mSrc,
    mQScales,
    x_smem_base,
    xs_smem_base,
    s_src_addr,
    p_ready_bar,
    p_free_bar,
    lane,
    first,
    valid,
    seq,
    x_hint: cutlass.Constexpr = _EVICT_NORMAL,
):
    """LDS.128-fed unrolled 2-CTA TMA tile::gather4 loader for NVFP4 X + L2-cached mQScales."""
    _spin_then_cluster_acquire(p_free_bar, (seq & 1) ^ 1)

    i0 = Int32(0)
    i1 = Int32(0)
    i2 = Int32(0)
    i3 = Int32(0)
    if valid == _M:
        w0, w1, w2, w3 = _load_words(
            mSrc.iterator.toint() + Int64(first + lane * 4) * 4,
            4,
        )
        i0 = Int32(w0)
        i1 = Int32(w1)
        i2 = Int32(w2)
        i3 = Int32(w3)
    else:
        r_base = lane * 4
        if r_base < valid:
            i0 = Int32(mSrc[first + r_base])
        if r_base + 1 < valid:
            i1 = Int32(mSrc[first + r_base + 1])
        if r_base + 2 < valid:
            i2 = Int32(mSrc[first + r_base + 2])
        if r_base + 3 < valid:
            i3 = Int32(mSrc[first + r_base + 3])

    st_shared_v4_u32(
        s_src_addr + lane * 16, Uint32(i0), Uint32(i1), Uint32(i2), Uint32(i3)
    )
    cute.arch.sync_warp()

    ready = _bar_address(p_ready_bar, Int32(0))
    with cute.arch.elect_one():
        for g in cutlass.range(_GATHER4_GROUPS, unroll=16):
            r0, r1, r2, r3 = _ld_shared_v4_s32(s_src_addr + g * 16)
            transfer_gather4_2cta(
                x_smem_base + g * _GATHER4_BYTES,
                x_desc_addr,
                Int32(0),
                r0,
                r1,
                r2,
                r3,
                ready,
                x_hint,
            )
            transfer_gather4_2cta(
                x_smem_base + _A_BYTES + g * _GATHER4_BYTES,
                x_desc_addr,
                Int32(_K_BYTES),
                r0,
                r1,
                r2,
                r3,
                ready,
                x_hint,
            )

    qsf_base = mQScales.iterator.toint()
    vals = []
    for i in cutlass.range_constexpr(4):
        tok_i = Int32(ld_shared_u32(s_src_addr + (lane + i * 32) * 4))
        vals.append(_ld_v8_cached(qsf_base + Int64(tok_i) * _SF_ROW_BYTES))

    for w in cutlass.range_constexpr(8):
        st_shared_v4_u32(
            xs_smem_base + w * _SF_BYTES + lane * 16,
            vals[0][w],
            vals[1][w],
            vals[2][w],
            vals[3][w],
        )

    _release_smem()
    cute.arch.sync_warp()
    with cute.arch.elect_one():
        _asm(
            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
            "r,r",
            ready,
            Int32(2 * _A_BYTES),
        )


@dsl_user_op
def _st_u8_noalloc(addr, val, *, loc=None, ip=None):
    """Coalesced 1-byte L1-bypass global store."""
    _asm(
        "{ .reg .u16 b16; cvt.u16.u32 b16, $1; st.global.L1::no_allocate.u8 [$0], b16; }",
        "l,r",
        Int64(addr),
        Int32(val),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _encode_nvfp4_block_intrcp(words, gain, *, loc=None, ip=None):
    """0-B SMEM, 0-DIV bit-exact NVFP4 block-16 encoder using 8-mantissa E4M3FN integer reciprocal."""
    code = [
        "{ .reg .f32 h<16>, peak<16>, fac, inv, c32g;",
        ".reg .u32 exp_sh, man_u, r_bits;",
        ".reg .pred p_m0, p_m1, p_m2, p_m3, p_m4, p_m5, p_m6;",
        ".reg .b16 halfw; .reg .b8 n<4>; .reg .b64 factor, pair;",
        "mul.rn.f32 c32g, $11, 0f42000000;",
        "mov.b64 factor, {c32g, c32g};",
    ]
    for i in range(8):
        code.append(
            f"shl.b32 h{2 * i}, ${3 + i}, 16; and.b32 h{2 * i + 1}, ${3 + i}, 0xffff0000;"
        )
    for i in range(0, 16, 2):
        pair = f"{{h{i},h{i + 1}}}"
        code.append(
            f"mov.b64 pair, {pair}; mul.rn.f32x2 pair, pair, factor; mov.b64 {pair}, pair;"
        )
    ops, peak = _tree_max_floor([f"h{i}" for i in range(16)], _QG4_FLOOR_F32)
    code.extend(ops)
    code.extend(
        [
            f"mul.rn.f32 fac, {peak}, 0f3e2aaaab;",
            "min.f32 fac, fac, 0f43e00000;",
            "cvt.rn.satfinite.e4m3x2.f32 halfw, 0f00000000, fac;",
            "cvt.u32.u16 $2, halfw;",
            "and.b32 exp_sh, $2, 0x78; shl.b32 exp_sh, exp_sh, 20;",
            "and.b32 man_u, $2, 7;",
            "setp.eq.u32 p_m0, man_u, 0;",
            "setp.eq.u32 p_m1, man_u, 1;",
            "setp.eq.u32 p_m2, man_u, 2;",
            "setp.eq.u32 p_m3, man_u, 3;",
            "setp.eq.u32 p_m4, man_u, 4;",
            "setp.eq.u32 p_m5, man_u, 5;",
            "setp.eq.u32 p_m6, man_u, 6;",
            f"mov.u32 r_bits, 0x{_E4M3_INV_PRECON[7]:08x};",
            f"selp.u32 r_bits, 0x{_E4M3_INV_PRECON[6]:08x}, r_bits, p_m6;",
            f"selp.u32 r_bits, 0x{_E4M3_INV_PRECON[5]:08x}, r_bits, p_m5;",
            f"selp.u32 r_bits, 0x{_E4M3_INV_PRECON[4]:08x}, r_bits, p_m4;",
            f"selp.u32 r_bits, 0x{_E4M3_INV_PRECON[3]:08x}, r_bits, p_m3;",
            f"selp.u32 r_bits, 0x{_E4M3_INV_PRECON[2]:08x}, r_bits, p_m2;",
            f"selp.u32 r_bits, 0x{_E4M3_INV_PRECON[1]:08x}, r_bits, p_m1;",
            f"selp.u32 r_bits, 0x{_E4M3_INV_PRECON[0]:08x}, r_bits, p_m0;",
            "sub.u32 r_bits, r_bits, exp_sh; mov.b32 inv, r_bits;",
            "mov.b64 factor, {inv, inv};",
        ]
    )
    for i in range(0, 16, 2):
        pair = f"{{h{i},h{i + 1}}}"
        code.append(
            f"mov.b64 pair, {pair}; mul.rn.f32x2 pair, pair, factor; mov.b64 {pair}, pair;"
        )
        code.append(f"cvt.rn.satfinite.e2m1x2.f32 n{(i // 2) % 4}, h{i + 1}, h{i};")
        if i == 6:
            code.append("mov.b32 $0, {n0,n1,n2,n3};")
        elif i == 14:
            code.append("mov.b32 $1, {n0,n1,n2,n3};")
    code.append("}")
    ty = T.i32()
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 3),
        [w.ir_value(loc=loc, ip=ip) for w in words] + [gain.ir_value(loc=loc, ip=ip)],
        " ".join(code),
        "=r,=r,=r," + ",".join(["r"] * 8) + ",f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip))
        for i in range(3)
    )


@dsl_user_op
def _ld_v8_noalloc_ef(addr, *, loc=None, ip=None):
    """256-bit L1-bypass + L2 evict-first global load for one-shot BF16 mX rows (SM103 32B aligned)."""
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _init_e4m3_inv_lut_lane(lane, *, loc=None, ip=None):
    """Hoisted 1-register 8-lane warp LUT holding unscaled ``_E4M3_INV_PRECON[lane & 7]``."""
    c = _E4M3_INV_PRECON
    code = (
        "{ .reg .u32 m, t0, t1, t2, c01, c23, c45, c67, c03, c47; "
        ".reg .pred p0, p1, p2; "
        "and.b32 m, $1, 7; "
        "and.b32 t0, m, 1; setp.ne.u32 p0, t0, 0; "
        "and.b32 t1, m, 2; setp.ne.u32 p1, t1, 0; "
        "and.b32 t2, m, 4; setp.ne.u32 p2, t2, 0; "
        f"selp.u32 c01, 0x{c[1]:08x}, 0x{c[0]:08x}, p0; "
        f"selp.u32 c23, 0x{c[3]:08x}, 0x{c[2]:08x}, p0; "
        f"selp.u32 c45, 0x{c[5]:08x}, 0x{c[4]:08x}, p0; "
        f"selp.u32 c67, 0x{c[7]:08x}, 0x{c[6]:08x}, p0; "
        "selp.u32 c03, c23, c01, p1; "
        "selp.u32 c47, c67, c45, p1; "
        "selp.u32 $0, c47, c03, p2; }"
    )
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(lane).ir_value(loc=loc, ip=ip)],
            code,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _encode_nvfp4_block_shfl(words, gain, lut_reg, *, loc=None, ip=None):
    """0-B SMEM, 0-DIV bit-exact NVFP4 block-16 encoder using 8-lane warp-shuffle E4M3 reciprocal.

    Requires warp-convergent execution (guaranteed under warp-uniform ``row < n_rows``) and valid
    power-of-two ``gain`` in ``[1, 2^24]``. Writes scale code to temporary ``sf_tmp`` before
    consuming ``lut_reg`` (``$12``) so output ``$2`` never aliases input registers.
    """
    code = [
        "{ .reg .f32 h<16>, peak<16>, fac, inv, c32g;",
        ".reg .u32 exp_sh, r_bits, sf_tmp;",
        ".reg .b16 halfw; .reg .b8 n<4>; .reg .b64 factor, pair;",
        "mul.rn.f32 c32g, $11, 0f42000000;",
        "mov.b64 factor, {c32g, c32g};",
    ]
    for i in range(8):
        code.append(
            f"shl.b32 h{2 * i}, ${3 + i}, 16; and.b32 h{2 * i + 1}, ${3 + i}, 0xffff0000;"
        )
    for i in range(0, 16, 2):
        pair = f"{{h{i},h{i + 1}}}"
        code.append(
            f"mov.b64 pair, {pair}; mul.rn.f32x2 pair, pair, factor; mov.b64 {pair}, pair;"
        )
    ops, peak = _tree_max_floor([f"h{i}" for i in range(16)], _QG4_FLOOR_F32)
    code.extend(ops)
    code.extend(
        [
            f"mul.rn.f32 fac, {peak}, 0f3e2aaaab;",
            "min.f32 fac, fac, 0f43e00000;",
            "cvt.rn.satfinite.e4m3x2.f32 halfw, 0f00000000, fac;",
            "cvt.u32.u16 sf_tmp, halfw;",
            "and.b32 exp_sh, sf_tmp, 0x78; shl.b32 exp_sh, exp_sh, 20;",
            "shfl.sync.idx.b32 r_bits, $12, sf_tmp, 0x1f, 0xffffffff;",
            "mov.u32 $2, sf_tmp;",
            "sub.u32 r_bits, r_bits, exp_sh; mov.b32 inv, r_bits;",
            "mov.b64 factor, {inv, inv};",
        ]
    )
    for i in range(0, 16, 2):
        pair = f"{{h{i},h{i + 1}}}"
        code.append(
            f"mov.b64 pair, {pair}; mul.rn.f32x2 pair, pair, factor; mov.b64 {pair}, pair;"
        )
        code.append(f"cvt.rn.satfinite.e2m1x2.f32 n{(i // 2) % 4}, h{i + 1}, h{i};")
        if i == 6:
            code.append("mov.b32 $0, {n0,n1,n2,n3};")
        elif i == 14:
            code.append("mov.b32 $1, {n0,n1,n2,n3};")
    code.append("}")
    ty = T.i32()
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 3),
        [w.ir_value(loc=loc, ip=ip) for w in words]
        + [gain.ir_value(loc=loc, ip=ip), lut_reg.ir_value(loc=loc, ip=ip)],
        " ".join(code),
        "=r,=r,=r," + ",".join(["r"] * 8) + ",f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip))
        for i in range(3)
    )


class FastQuantizeGather4Nvfp4:
    """1-pass linear NVFP4 global-gain quantize + mPos + compact 4B mSrc inverse scatter."""

    def __init__(
        self,
        heads: int,
        *,
        wide_ld: bool = True,
        warps: int = _WARPS,
        use_shfl_rcp: bool = True,
        hoist_mx: bool = True,
        x_ef: bool = False,
        rows_per_warp: int | None = None,
    ):
        if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
            raise ValueError(f"heads must be a positive int >= 1, got {heads!r}")
        if isinstance(warps, bool) or not isinstance(warps, int) or warps not in (4, 8):
            raise ValueError("warps must be 4 or 8")
        if (
            not isinstance(wide_ld, bool)
            or not isinstance(use_shfl_rcp, bool)
            or not isinstance(hoist_mx, bool)
            or not isinstance(x_ef, bool)
        ):
            raise ValueError("wide_ld, use_shfl_rcp, hoist_mx, and x_ef must be bools")
        if x_ef and not wide_ld:
            raise ValueError("x_ef=True requires wide_ld=True (32-byte aligned mX)")
        if rows_per_warp is None:
            rows_per_warp = 2 if (use_shfl_rcp and hoist_mx) else 1
        elif (
            isinstance(rows_per_warp, bool)
            or not isinstance(rows_per_warp, int)
            or rows_per_warp not in (1, 2)
        ):
            raise ValueError("rows_per_warp must be 1, 2, or None")
        if rows_per_warp == 2 and not (use_shfl_rcp and hoist_mx):
            raise ValueError(
                "rows_per_warp=2 requires use_shfl_rcp=True and hoist_mx=True"
            )
        self.heads = heads
        self.wide_ld = wide_ld
        self.warps = warps
        self.use_shfl_rcp = use_shfl_rcp
        self.hoist_mx = hoist_mx
        self.x_ef = x_ef
        self.rows_per_warp = rows_per_warp

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mGain: cute.Tensor,
        mIdx: cute.Tensor,
        mRank: cute.Tensor,
        mOffs: cute.Tensor,
        mPos: cute.Tensor,
        mSrc: cute.Tensor,
        mQSrc: cute.Tensor,
        mQScales: cute.Tensor,
        n_rows: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        rows_per_blk = self.warps * self.rows_per_warp
        blocks = (n_rows + rows_per_blk - 1) // rows_per_blk
        self.kernel(
            mX,
            mGain,
            mIdx,
            mRank,
            mOffs,
            mPos,
            mSrc,
            mQSrc,
            mQScales,
            n_rows,
        ).launch(
            grid=[blocks, 1, 1],
            block=[_LANES, self.warps, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mGain: cute.Tensor,
        mIdx: cute.Tensor,
        mRank: cute.Tensor,
        mOffs: cute.Tensor,
        mPos: cute.Tensor,
        mSrc: cute.Tensor,
        mQSrc: cute.Tensor,
        mQScales: cute.Tensor,
        n_rows: cutlass.Int32,
    ):
        bidx, _, _ = cute.arch.block_idx()
        lane, warp, _ = cute.arch.thread_idx()
        lut_reg = (
            _init_e4m3_inv_lut_lane(lane)
            if cutlass.const_expr(self.use_shfl_rcp)
            else Int32(0)
        )
        if cutlass.const_expr(self.rows_per_warp == 2):
            row0 = (bidx * self.warps + warp) * 2
            row1 = row0 + 1
            if row1 < n_rows:
                gain = mGain[0]
                x_base = mX.iterator.toint()
                x0_addr = x_base + (Int64(row0) * _LANES + lane) * 32
                x1_addr = x_base + (Int64(row1) * _LANES + lane) * 32
                if cutlass.const_expr(self.x_ef):
                    w0 = _ld_v8_noalloc_ef(x0_addr)
                elif cutlass.const_expr(self.wide_ld):
                    w0 = _ld_v8_noalloc(x0_addr)
                else:
                    w0 = _ld_v4x2_noalloc(x0_addr)

                # Fuse both rows' top-8 metadata scatter across 16 contiguous lanes.
                if lane < 16:
                    r_m = row0 + (lane >> 3)
                    s_m = Int64(row0) * _TOP_K + lane
                    e_m = mIdx[s_m]
                    rk_m = mRank[s_m]
                    if cutlass.const_expr(self.heads == 1):
                        h_m = cutlass.Int32(0)
                    elif cutlass.const_expr((self.heads & (self.heads - 1)) == 0):
                        h_m = r_m & (self.heads - 1)
                    else:
                        h_m = r_m % self.heads
                    slot_m = mOffs[h_m * _EXPERTS + e_m] + rk_m
                    _st_u32_noalloc(mPos.iterator.toint() + s_m * 4, slot_m)
                    _st_u32_noalloc(mSrc.iterator.toint() + Int64(slot_m) * 4, r_m)

                # Overlap row1 load with row0 quantization while keeping REG <= 32.
                if cutlass.const_expr(self.x_ef):
                    w1 = _ld_v8_noalloc_ef(x1_addr)
                elif cutlass.const_expr(self.wide_ld):
                    w1 = _ld_v8_noalloc(x1_addr)
                else:
                    w1 = _ld_v4x2_noalloc(x1_addr)

                p0a, p1a, sfa = _encode_nvfp4_block_shfl(w0, gain, lut_reg)
                r0_64 = Int64(row0)
                _st_v2_noalloc(
                    mQSrc.iterator.toint() + r0_64 * _ROW_BYTES + Int64(lane) * 8,
                    p0a,
                    p1a,
                )
                _st_u8_noalloc(
                    mQScales.iterator.toint() + r0_64 * _SF_ROW_BYTES + Int64(lane),
                    sfa,
                )

                p0b, p1b, sfb = _encode_nvfp4_block_shfl(w1, gain, lut_reg)
                r1_64 = Int64(row1)
                _st_v2_noalloc(
                    mQSrc.iterator.toint() + r1_64 * _ROW_BYTES + Int64(lane) * 8,
                    p0b,
                    p1b,
                )
                _st_u8_noalloc(
                    mQScales.iterator.toint() + r1_64 * _SF_ROW_BYTES + Int64(lane),
                    sfb,
                )
            elif row0 < n_rows:
                gain = mGain[0]
                x0_addr = mX.iterator.toint() + (Int64(row0) * _LANES + lane) * 32
                if cutlass.const_expr(self.x_ef):
                    w0 = _ld_v8_noalloc_ef(x0_addr)
                elif cutlass.const_expr(self.wide_ld):
                    w0 = _ld_v8_noalloc(x0_addr)
                else:
                    w0 = _ld_v4x2_noalloc(x0_addr)
                if lane < _TOP_K:
                    s0 = Int64(row0) * _TOP_K + lane
                    e0 = mIdx[s0]
                    rk0 = mRank[s0]
                    if cutlass.const_expr(self.heads == 1):
                        h0 = cutlass.Int32(0)
                    elif cutlass.const_expr((self.heads & (self.heads - 1)) == 0):
                        h0 = row0 & (self.heads - 1)
                    else:
                        h0 = row0 % self.heads
                    slot0 = mOffs[h0 * _EXPERTS + e0] + rk0
                    _st_u32_noalloc(mPos.iterator.toint() + s0 * 4, slot0)
                    _st_u32_noalloc(mSrc.iterator.toint() + Int64(slot0) * 4, row0)
                p0a, p1a, sfa = _encode_nvfp4_block_shfl(w0, gain, lut_reg)
                r0_64 = Int64(row0)
                _st_v2_noalloc(
                    mQSrc.iterator.toint() + r0_64 * _ROW_BYTES + Int64(lane) * 8,
                    p0a,
                    p1a,
                )
                _st_u8_noalloc(
                    mQScales.iterator.toint() + r0_64 * _SF_ROW_BYTES + Int64(lane),
                    sfa,
                )
        else:
            row = bidx * self.warps + warp
            if row < n_rows:
                gain = mGain[0]
                if cutlass.const_expr(self.hoist_mx):
                    x_addr = mX.iterator.toint() + (Int64(row) * _LANES + lane) * 32
                    if cutlass.const_expr(self.x_ef):
                        words = _ld_v8_noalloc_ef(x_addr)
                    elif cutlass.const_expr(self.wide_ld):
                        words = _ld_v8_noalloc(x_addr)
                    else:
                        words = _ld_v4x2_noalloc(x_addr)
                if lane < _TOP_K:
                    s_idx = Int64(row) * _TOP_K + lane
                    e = mIdx[s_idx]
                    rk = mRank[s_idx]
                    if cutlass.const_expr(self.heads == 1):
                        h = cutlass.Int32(0)
                    elif cutlass.const_expr((self.heads & (self.heads - 1)) == 0):
                        h = row & (self.heads - 1)
                    else:
                        h = row % self.heads
                    slot = mOffs[h * _EXPERTS + e] + rk
                    _st_u32_noalloc(mPos.iterator.toint() + s_idx * 4, slot)
                    _st_u32_noalloc(mSrc.iterator.toint() + Int64(slot) * 4, row)

                if cutlass.const_expr(not self.hoist_mx):
                    x_addr = mX.iterator.toint() + (Int64(row) * _LANES + lane) * 32
                    if cutlass.const_expr(self.x_ef):
                        words = _ld_v8_noalloc_ef(x_addr)
                    elif cutlass.const_expr(self.wide_ld):
                        words = _ld_v8_noalloc(x_addr)
                    else:
                        words = _ld_v4x2_noalloc(x_addr)
                if cutlass.const_expr(self.use_shfl_rcp):
                    p0, p1, sf_byte = _encode_nvfp4_block_shfl(words, gain, lut_reg)
                else:
                    p0, p1, sf_byte = _encode_nvfp4_block_intrcp(words, gain)

                row64 = Int64(row)
                _st_v2_noalloc(
                    mQSrc.iterator.toint() + row64 * _ROW_BYTES + Int64(lane) * 8,
                    p0,
                    p1,
                )
                _st_u8_noalloc(
                    mQScales.iterator.toint() + row64 * _SF_ROW_BYTES + Int64(lane),
                    sf_byte,
                )


class GroupedNvfp4K96TanhPipeGather4(GroupedNvfp4K96Tanh):
    """SM103 mixed K=96/K=64 NVFP4 grouped expert with TMA tile::gather4 and tcgen05.ld.red SwiGLU-OAI."""

    def __init__(
        self,
        dim: int = 512,
        hidden: int = 2048,
        *,
        out_int8: bool = False,
        emu_tanh: bool = False,
    ):
        super().__init__(dim, hidden, out_int8=out_int8)
        if not isinstance(emu_tanh, bool):
            raise ValueError("emu_tanh must be a bool")
        self.emu_tanh = emu_tanh
        self.use_shfl_rcp = not emu_tanh
        self.ool_cold = not emu_tanh
        self.collapse_tree14 = self.ool_cold
        self.split_tmem_st = self.ool_cold
        self.early_sf_store = self.ool_cold
        self.x_hint = _EVICT_NORMAL

    @cute.jit
    def __call__(
        self,
        mXDesc: cute.Tensor,
        mSrc: cute.Tensor,
        mQScales: cute.Tensor,
        mGain: cute.Tensor,
        mB1: cute.Tensor,
        mS1: cute.Tensor,
        mB2: cute.Tensor,
        mS2: cute.Tensor,
        mEnd: cute.Tensor,
        mCnt: cute.Tensor,
        mCounter: cute.Tensor,
        mOut: cute.Tensor,
        sms: Int32,
        stream: cuda.CUstream,
    ):
        b1, s1 = self._weights(mB1, mS1)
        b2, s2 = self._weights(mB2, mS2)
        self.kernel(
            mXDesc,
            mSrc,
            mQScales,
            mGain,
            b1,
            s1,
            b2,
            s2,
            mEnd,
            mCnt,
            mCounter,
            mOut,
        ).launch(
            grid=(sms, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mXDesc,
        mSrc,
        mQScales,
        mGain,
        b1,
        s1,
        b2,
        s2,
        mEnd,
        mCnt,
        mCounter,
        mOut,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.storage,)), byte_alignment=1024
        )
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(
            Int64, cute.make_layout((len(self.counts),)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((self.meta_words + 2,)), byte_alignment=16
        )
        s_src = smem.allocate_tensor(Int32, cute.make_layout((_M,)), byte_alignment=16)
        s_src_addr = shared_address(s_src.iterator)
        holder = shared_address(meta.iterator + self.meta_words + 1)
        x_desc_addr = mXDesc.iterator.toint()
        if warp == 0:
            with cute.arch.elect_one():
                acquire_tensormap_global(x_desc_addr)
                prefetch_tensormap_global(x_desc_addr)
            cpasync.prefetch_descriptor(b1)
            cpasync.prefetch_descriptor(s1)
            cpasync.prefetch_descriptor(b2)
            cpasync.prefetch_descriptor(s2)
        if warp == self.weight_warp:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(len(self.counts)):
                    cute.arch.mbarrier_init(bar + i, Int32(self.counts[i]))
                cute.arch.mbarrier_init_fence()
        if warp == self.mma_warp:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder))
        if warp == self.work_warp:
            acquire_tensormap_global(x_desc_addr)
            cute.arch.sync_warp()
            self._schedule_gather4(
                x_desc_addr,
                mSrc,
                mQScales,
                mEnd,
                mCnt,
                mCounter,
                base,
                s_src_addr,
                bar,
                meta,
                rank,
                lane,
            )
        elif warp == self.weight_warp:
            with cute.arch.elect_one():
                self._load_weights(
                    _descriptor(b1),
                    _descriptor(s1),
                    _descriptor(b2),
                    _descriptor(s2),
                    base,
                    bar,
                    meta,
                    rank,
                )
        elif warp == self.mma_warp:
            if rank == 0:
                with cute.arch.elect_one():
                    self._compute(base, tbase, bar, meta, Int32(3))
        else:
            self._epilogue(mGain, mOut, base, tbase, bar, meta, warp, lane)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)

    @cute.jit
    def _schedule_gather4(
        self,
        x_desc_addr,
        mSrc,
        mQScales,
        mEnd,
        mCnt,
        mCounter,
        base,
        s_src_addr,
        bar,
        meta,
        rank,
        lane,
    ):
        width = _M * 2
        total = cute.size(mEnd)
        seq = Int32(0)
        epoch = Int32(0)
        expert = Int32(-1)
        last = Int32(0)
        first = Int32(0)
        real_end = Int32(0)
        boundary = Int32(0)
        previous = Int32(0)
        done = Int32(0)
        while done == 0:
            start = cute.arch.block_idx()[0] // 2
            if epoch != 0:
                prefix = cute.arch.grid_dim()[0] // 2
                ticket = self._claim(
                    mCounter, bar, meta, rank, lane, epoch - 1, Int32(1)
                )
                start = prefix + ticket
            tile = start
            while (tile >= boundary) & (expert + 1 < total):
                expert += 1
                first = last
                last = mEnd[expert]
                real_end = first + mCnt[expert]
                previous = boundary
                length = last - first
                boundary += length // width + Int32(length % width != 0)
            if tile < boundary:
                origin = first + (tile - previous) * width
                begin = origin + cutlass.min(rank * _M, last - origin)
                valid_real = cutlass.max(
                    cutlass.min(Int32(_M), real_end - begin), Int32(0)
                )
                self._publish(bar, meta, seq, expert, begin, valid_real)
                load_x_gather4_nvfp4(
                    x_desc_addr,
                    mSrc,
                    mQScales,
                    base + self.x_base,
                    base + self.xs_base,
                    s_src_addr,
                    bar + self.p_ready,
                    bar + self.p_free,
                    lane,
                    begin,
                    valid_real,
                    seq,
                    x_hint=self.x_hint,
                )
                seq += 1
            else:
                done = Int32(1)
            epoch += 1
        if seq > 0:
            _spin_then_cluster_acquire(bar + self.p_free, (seq - 1) & 1)
        self._publish(bar, meta, seq, Int32(-1), Int32(0), Int32(0))

    @cute.jit
    def _epilogue_swiglu_lut(
        self, tm, dst, sc, gain, restore, free_addr, lut_reg, in_tmem: cutlass.Constexpr
    ):
        _swiglu_oai_x64_tanh_opt(
            tm,
            dst,
            sc,
            gain,
            restore,
            free_addr,
            static_z_in_tmem=in_tmem,
            emu_tanh=self.emu_tanh,
            defer_tmem_st_wait=self.defer_tmem_st_wait and in_tmem,
            use_shfl_rcp=self.use_shfl_rcp,
            lut_reg=lut_reg if cutlass.const_expr(self.use_shfl_rcp) else None,
            ool_cold=self.ool_cold,
            collapse_tree14=self.collapse_tree14,
            split_tmem_st=self.split_tmem_st,
            early_sf_store=self.early_sf_store,
        )


def _resolve_nvfp4_qg4_x_ef(
    wide_ld: bool, n_rows: int, rows_per_warp: int, x_ef: bool | None
) -> bool:
    """Resolve SM103 L2::evict_first policy for NVFP4 gather4 mX loads."""
    if x_ef is not None:
        if x_ef and not wide_ld:
            raise ValueError("x_ef=True requires 32-byte aligned wide_ld=True")
        return x_ef
    if rows_per_warp == 2:
        return wide_ld
    return wide_ld and n_rows <= _QG4_X_EF_MAX_ROWS


@lru_cache(maxsize=None, typed=True)
def _compile_quantize_gather4_nvfp4(
    arch: tuple[int, int],
    heads: int,
    wide_ld: bool,
    warps: int,
    use_shfl_rcp: bool = True,
    hoist_mx: bool = True,
    x_ef: bool = False,
    rows_per_warp: int | None = None,
):
    if rows_per_warp is None:
        rows_per_warp = 2 if (use_shfl_rcp and hoist_mx) else 1
    if x_ef and arch != (10, 3):
        raise ValueError(
            f"x_ef=True requires SM103 (B300/GB300), got sm{arch[0]}{arch[1]}"
        )
    x_align = 32 if wide_ld else 16
    mX = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=x_align
    )
    mGain = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (2,), assumed_align=4
    )
    i32_64 = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=4
    )
    mOffs = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), assumed_align=4
    )
    mQSrc = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    mQScales = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=32
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        FastQuantizeGather4Nvfp4(
            heads,
            wide_ld=wide_ld,
            warps=warps,
            use_shfl_rcp=use_shfl_rcp,
            hoist_mx=hoist_mx,
            x_ef=x_ef,
            rows_per_warp=rows_per_warp,
        ),
        mX,
        mGain,
        i32_64(),
        i32_64(),
        mOffs,
        i32_64(),
        i32_64(),
        mQSrc,
        mQScales,
        cutlass.Int32(1),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fast_quantize_gather4_nvfp4 heads=%s wide_ld=%s warps=%s rpw=%s shfl=%s hoist=%s x_ef=%s sm%s%s %.3f s",
        heads,
        wide_ld,
        warps,
        rows_per_warp,
        use_shfl_rcp,
        hoist_mx,
        x_ef,
        *arch,
        perf_counter() - start,
    )
    return fn


def fast_quantize_gather4_nvfp4(
    flat_x: torch.Tensor,
    gain: torch.Tensor,
    idx: torch.Tensor,
    ranks: torch.Tensor,
    offs: torch.Tensor,
    pos: torch.Tensor,
    src: torch.Tensor,
    q_src: torch.Tensor,
    q_scales: torch.Tensor,
    *,
    heads: int,
    warps: int = _WARPS,
    wide_ld: bool | None = None,
    use_shfl_rcp: bool = True,
    hoist_mx: bool = True,
    x_ef: bool | None = None,
    rows_per_warp: int | None = None,
) -> None:
    """Compute pos/src and 1-pass linear NVFP4 quantize into q_src [n_rows, 256] and q_scales [n_rows, 32]."""
    if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
        raise ValueError(f"heads must be a positive int >= 1, got {heads!r}")
    if isinstance(warps, bool) or not isinstance(warps, int) or warps not in (4, 8):
        raise ValueError("warps must be 4 or 8")
    if not isinstance(use_shfl_rcp, bool) or not isinstance(hoist_mx, bool):
        raise ValueError("use_shfl_rcp and hoist_mx must be bools")
    if wide_ld is not None and not isinstance(wide_ld, bool):
        raise ValueError("wide_ld must be a bool or None")
    if x_ef is not None and not isinstance(x_ef, bool):
        raise ValueError("x_ef must be a bool or None")
    if rows_per_warp is None:
        resolved_rpw = 2 if (use_shfl_rcp and hoist_mx) else 1
    elif (
        isinstance(rows_per_warp, bool)
        or not isinstance(rows_per_warp, int)
        or rows_per_warp not in (1, 2)
    ):
        raise ValueError("rows_per_warp must be 1, 2, or None")
    else:
        resolved_rpw = rows_per_warp
    if resolved_rpw == 2 and not (use_shfl_rcp and hoist_mx):
        raise ValueError("rows_per_warp=2 requires use_shfl_rcp=True and hoist_mx=True")
    if (
        flat_x.ndim != 2
        or flat_x.size(1) != _DIM
        or flat_x.dtype != torch.bfloat16
        or not flat_x.is_contiguous()
    ):
        raise ValueError(
            f"Expected contiguous BF16 flat_x [n_rows, {_DIM}], got {flat_x.dtype} {tuple(flat_x.shape)}"
        )
    n_rows = int(flat_x.size(0))
    if n_rows == 0:
        return
    device = flat_x.device
    if not flat_x.is_cuda or device.index != torch.cuda.current_device():
        raise ValueError("Expected flat_x on the current CUDA device")
    arch = torch.cuda.get_device_capability(device)
    if arch != (10, 3):
        raise ValueError(f"Expected SM103 device, got {arch}")
    groups = heads * _EXPERTS
    n_slots = n_rows * _TOP_K
    max_padded_slots = ((n_slots + min(n_slots, groups) * (_M - 1)) // _M) * _M
    if n_rows >= 2**31 or max_padded_slots >= 2**31:
        raise ValueError(
            f"Row/slot count overflows int32: n_rows={n_rows}, max_padded_slots={max_padded_slots}"
        )
    if (
        gain.device != device
        or gain.dtype != torch.float32
        or not gain.is_contiguous()
        or gain.numel() != 2
    ):
        raise ValueError(
            f"Expected contiguous float32 gain with 2 elements on {device}"
        )
    for name, buf, expected in (
        ("idx", idx, n_slots),
        ("ranks", ranks, n_slots),
        ("offs", offs, groups),
        ("pos", pos, n_slots),
    ):
        if (
            buf.device != device
            or buf.dtype != torch.int32
            or not buf.is_contiguous()
            or buf.numel() != expected
        ):
            raise ValueError(
                f"Invalid {name} buffer: expected contiguous int32[{expected}] on {device}"
            )
    if (
        src.device != device
        or src.dtype != torch.int32
        or not src.is_contiguous()
        or src.ndim != 1
        or src.numel() < max_padded_slots
    ):
        raise ValueError(
            f"Invalid src buffer: expected contiguous 1D int32[>={max_padded_slots}] on {device}"
        )
    if (
        q_src.device != device
        or q_src.dtype != torch.uint8
        or not q_src.is_contiguous()
        or q_src.shape != (n_rows, _ROW_BYTES)
    ):
        raise ValueError(
            f"Expected contiguous uint8 [{n_rows}, {_ROW_BYTES}] q_src on {device}"
        )
    if (
        q_scales.device != device
        or q_scales.dtype != torch.uint8
        or not q_scales.is_contiguous()
        or q_scales.shape != (n_rows, _SF_ROW_BYTES)
    ):
        raise ValueError(
            f"Expected contiguous uint8 [{n_rows}, {_SF_ROW_BYTES}] q_scales on {device}"
        )
    if flat_x.data_ptr() % 16 != 0:
        raise ValueError(
            f"flat_x must be at least 16-byte aligned, got 0x{flat_x.data_ptr():x}"
        )
    if src.data_ptr() % 16 != 0 or q_src.data_ptr() % 16 != 0:
        raise ValueError("src and q_src must be 16-byte aligned")
    if q_scales.data_ptr() % 32 != 0:
        raise ValueError(
            f"q_scales must be 32-byte aligned for 256-bit vector loads, got 0x{q_scales.data_ptr():x}"
        )
    if wide_ld is None:
        resolved_wide_ld = (flat_x.data_ptr() % 32) == 0
    else:
        if wide_ld and (flat_x.data_ptr() % 32) != 0:
            raise ValueError(
                f"wide_ld=True requires 32-byte aligned flat_x, got 0x{flat_x.data_ptr():x}"
            )
        resolved_wide_ld = wide_ld
    resolved_x_ef = _resolve_nvfp4_qg4_x_ef(
        resolved_wide_ld, n_rows, resolved_rpw, x_ef
    )
    _compile_quantize_gather4_nvfp4(
        arch,
        heads,
        resolved_wide_ld,
        warps,
        use_shfl_rcp,
        hoist_mx,
        resolved_x_ef,
        resolved_rpw,
    )(
        flat_x.view(torch.int32).view(-1),
        gain.view(-1),
        idx.view(-1),
        ranks.view(-1),
        offs.view(-1),
        pos.view(-1),
        src.view(-1),
        q_src.view(torch.int32).view(-1),
        q_scales.view(torch.int32).view(-1),
        n_rows,
    )


def resolve_bf16_combine_overlap_plan(
    tokens: int, heads: int
) -> tuple[int, int] | None:
    """Return ``(stages, comb_tokens)`` for SM103 228-warp BF16 combine overlap, or ``None``.

    Returns ``None`` when ``heads < 2`` or ``tokens < 46,968``. For ``heads % 4 == 0`` and
    ``tokens >= 93,800`` selects a 4-stage head split (hiding ``~67.5%`` of BF16 combine);
    otherwise selects a 2-stage split (hiding ``~45%`` of BF16 combine).
    """
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError(f"tokens must be a non-negative int, got {tokens!r}")
    if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
        raise ValueError(f"heads must be a positive int, got {heads!r}")
    if heads < 2 or tokens < _COMBINE_OVERLAP_MIN_TOKENS:
        return None
    comb_tokens = int(tokens * _COMBINE_OVERLAP_FRAC)
    if comb_tokens <= 0:
        return None
    stages = (
        4 if (heads % 4 == 0 and tokens >= _COMBINE_OVERLAP_4STAGE_MIN_TOKENS) else 2
    )
    return stages, comb_tokens


@dsl_user_op
def _combine_bf16_lowreg_k8(
    y_base,
    out_addr,
    pks,
    weights,
    *,
    prefetch: int = 6,
    ld_hint: str = "evict",
    st_ef: bool = True,
    loc=None,
    ip=None,
):
    """Low-register 0-bit-exact BF16 top-8 combine (8x i32 row indices, REG<=96 zero spills)."""
    if prefetch not in (4, 6, 8):
        raise ValueError(f"prefetch must be 4, 6, or 8, got {prefetch!r}")
    if ld_hint not in ("noalloc", "evict"):
        raise ValueError(f"Unsupported ld_hint: {ld_hint!r}")
    qual = {
        "noalloc": ".L1::no_allocate",
        "evict": ".L1::no_allocate.L2::evict_first",
    }[ld_hint]
    bufs = prefetch
    code = [
        "{ .reg .b64 acc<8>, wp, pair;",
        ".reg .u64 addr;",
        ".reg .f32 f0, f1;",
        ".reg .b32 o<8>;",
    ]
    for b in range(bufs):
        code.append(f".reg .b32 r{b}_<8>;")
    for i in range(8):
        code.append(f"mov.b64 acc{i}, 0x0000000000000000;")

    def emit_load(slot_idx: int, k_idx: int) -> None:
        p_op = 2 + k_idx
        regs = ",".join(f"r{slot_idx}_{i}" for i in range(8))
        code.append(
            f"mad.wide.s32 addr, ${p_op}, 1024, $0; "
            f"ld.global{qual}.v8.b32 {{{regs}}}, [addr];"
        )

    def emit_fma(slot_idx: int, k_idx: int) -> None:
        w_op = 10 + k_idx
        code.append(f"mov.b64 wp, {{${w_op}, ${w_op}}};")
        for i in range(8):
            wreg = f"r{slot_idx}_{i}"
            code.append(
                f"shl.b32 f0, {wreg}, 16; and.b32 f1, {wreg}, 0xffff0000; "
                f"mov.b64 pair, {{f0, f1}}; fma.rn.f32x2 acc{i}, wp, pair, acc{i};"
            )

    for k in range(bufs):
        emit_load(k, k)
    for k in range(_TOP_K):
        b = k % bufs
        emit_fma(b, k)
        if bufs < _TOP_K and k + bufs < _TOP_K:
            emit_load(b, k + bufs)

    for i in range(8):
        code.append(f"mov.b64 {{f0, f1}}, acc{i}; cvt.rn.bf16x2.f32 o{i}, f1, f0;")
    st_qual = ".L1::no_allocate.L2::evict_first" if st_ef else ".L1::no_allocate"
    code.append(f"st.global{st_qual}.v8.b32 [$1], {{o0,o1,o2,o3,o4,o5,o6,o7}};")
    code.append("}")
    _asm(
        " ".join(code),
        "l,l," + "r," * 8 + "f," * 7 + "f",
        y_base,
        out_addr,
        *pks,
        *weights,
        loc=loc,
        ip=ip,
    )


class GroupedNvfp4K96TanhPipeGather4Range(GroupedNvfp4K96TanhPipeGather4):
    """19-warp SM103 pure-TANH NVFP4 gather4 kernel restricted to experts ``[expert_begin, expert_end)``."""

    @cute.jit
    def __call__(
        self,
        mXDesc: cute.Tensor,
        mSrc: cute.Tensor,
        mQScales: cute.Tensor,
        mGain: cute.Tensor,
        mB1: cute.Tensor,
        mS1: cute.Tensor,
        mB2: cute.Tensor,
        mS2: cute.Tensor,
        mEnd: cute.Tensor,
        mCnt: cute.Tensor,
        mCounter: cute.Tensor,
        mOut: cute.Tensor,
        expert_begin: Int32,
        expert_end: Int32,
        sms: Int32,
        stream: cuda.CUstream,
    ):
        b1, s1 = self._weights(mB1, mS1)
        b2, s2 = self._weights(mB2, mS2)
        self.kernel_range(
            mXDesc,
            mSrc,
            mQScales,
            mGain,
            b1,
            s1,
            b2,
            s2,
            mEnd,
            mCnt,
            mCounter,
            mOut,
            expert_begin,
            expert_end,
        ).launch(
            grid=(sms, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel_range(
        self,
        mXDesc,
        mSrc,
        mQScales,
        mGain,
        b1,
        s1,
        b2,
        s2,
        mEnd,
        mCnt,
        mCounter,
        mOut,
        expert_begin,
        expert_end,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.storage,)), byte_alignment=1024
        )
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(
            Int64, cute.make_layout((len(self.counts),)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((self.meta_words + 2,)), byte_alignment=16
        )
        s_src = smem.allocate_tensor(Int32, cute.make_layout((_M,)), byte_alignment=16)
        s_src_addr = shared_address(s_src.iterator)
        holder = shared_address(meta.iterator + self.meta_words + 1)
        x_desc_addr = mXDesc.iterator.toint()
        if warp == 0:
            with cute.arch.elect_one():
                acquire_tensormap_global(x_desc_addr)
                prefetch_tensormap_global(x_desc_addr)
            cpasync.prefetch_descriptor(b1)
            cpasync.prefetch_descriptor(s1)
            cpasync.prefetch_descriptor(b2)
            cpasync.prefetch_descriptor(s2)
        if warp == self.weight_warp:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(len(self.counts)):
                    cute.arch.mbarrier_init(bar + i, Int32(self.counts[i]))
                cute.arch.mbarrier_init_fence()
        if warp == self.mma_warp:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder))
        if warp == self.work_warp:
            acquire_tensormap_global(x_desc_addr)
            cute.arch.sync_warp()
            self._schedule_gather4_range(
                x_desc_addr,
                mSrc,
                mQScales,
                mEnd,
                mCnt,
                mCounter,
                base,
                s_src_addr,
                bar,
                meta,
                rank,
                lane,
                expert_begin,
                expert_end,
            )
        elif warp == self.weight_warp:
            with cute.arch.elect_one():
                self._load_weights(
                    _descriptor(b1),
                    _descriptor(s1),
                    _descriptor(b2),
                    _descriptor(s2),
                    base,
                    bar,
                    meta,
                    rank,
                )
        elif warp == self.mma_warp:
            if rank == 0:
                with cute.arch.elect_one():
                    self._compute(base, tbase, bar, meta, Int32(3))
        else:
            self._epilogue(mGain, mOut, base, tbase, bar, meta, warp, lane)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)

    @cute.jit
    def _schedule_gather4_range(
        self,
        x_desc_addr,
        mSrc,
        mQScales,
        mEnd,
        mCnt,
        mCounter,
        base,
        s_src_addr,
        bar,
        meta,
        rank,
        lane,
        expert_begin,
        expert_end,
    ):
        width = _M * 2
        seq = Int32(0)
        epoch = Int32(0)
        expert = expert_begin - Int32(1)
        last = Int32(0)
        if expert_begin > Int32(0):
            last = mEnd[expert_begin - Int32(1)]
        first = Int32(0)
        real_end = Int32(0)
        boundary = Int32(0)
        previous = Int32(0)
        done = Int32(0)
        while done == 0:
            start = cute.arch.block_idx()[0] // 2
            if epoch != 0:
                prefix = cute.arch.grid_dim()[0] // 2
                ticket = self._claim(
                    mCounter, bar, meta, rank, lane, epoch - 1, Int32(1)
                )
                start = prefix + ticket
            tile = start
            while (tile >= boundary) & (expert + 1 < expert_end):
                expert += 1
                first = last
                last = mEnd[expert]
                real_end = first + mCnt[expert]
                previous = boundary
                length = last - first
                boundary += length // width + Int32(length % width != 0)
            if tile < boundary:
                origin = first + (tile - previous) * width
                begin = origin + cutlass.min(rank * _M, last - origin)
                valid_real = cutlass.max(
                    cutlass.min(Int32(_M), real_end - begin), Int32(0)
                )
                self._publish(bar, meta, seq, expert, begin, valid_real)
                load_x_gather4_nvfp4(
                    x_desc_addr,
                    mSrc,
                    mQScales,
                    base + self.x_base,
                    base + self.xs_base,
                    s_src_addr,
                    bar + self.p_ready,
                    bar + self.p_free,
                    lane,
                    begin,
                    valid_real,
                    seq,
                    x_hint=self.x_hint,
                )
                seq += 1
            else:
                done = Int32(1)
            epoch += 1
        if seq > 0:
            _spin_then_cluster_acquire(bar + self.p_free, (seq - 1) & 1)
        self._publish(bar, meta, seq, Int32(-1), Int32(0), Int32(0))


class GroupedNvfp4K96TanhPipeGather4W228(GroupedNvfp4K96TanhPipeGather4Range):
    """20-warp (5+5+5+5 warps/SMSP, REG=96, 0 spills) SM103 BF16 expert + 228-warp combine overlap.

    Reuses the idle 20th warp slot on SMSP 3 (both cluster ranks) plus the idle rank-1 ``mma_warp``
    on SMSP 1 (3 combine warps per 2-CTA cluster) through one unified call site to combine
    already-completed prior head groups strictly 0-bit exact while Warps 0..18 execute
    ``[expert_begin, expert_end)``.
    """

    def __init__(
        self,
        dim: int = 512,
        hidden: int = 2048,
        *,
        out_int8: bool = False,
        emu_tanh: bool = False,
        comb_prefetch: int = 6,
        comb_ld_ef: bool = True,
        comb_st_ef: bool = True,
    ):
        if out_int8:
            raise ValueError(
                "GroupedNvfp4K96TanhPipeGather4W228 targets BF16 output (out_int8=False)"
            )
        if emu_tanh:
            raise ValueError(
                "GroupedNvfp4K96TanhPipeGather4W228 requires hardware tanh (emu_tanh=False)"
            )
        if (
            isinstance(comb_prefetch, bool)
            or not isinstance(comb_prefetch, int)
            or comb_prefetch not in (4, 6, 8)
        ):
            raise ValueError(f"comb_prefetch must be 4, 6, or 8, got {comb_prefetch!r}")
        if not isinstance(comb_ld_ef, bool) or not isinstance(comb_st_ef, bool):
            raise ValueError("comb_ld_ef and comb_st_ef must be bools")
        super().__init__(dim, hidden, out_int8=False, emu_tanh=False)
        self.combine_warp = 19
        self.threads = 20 * 32
        self.comb_prefetch = comb_prefetch
        self.comb_ld_ef = comb_ld_ef
        self.comb_st_ef = comb_st_ef

    @cute.jit
    def __call__(
        self,
        mXDesc: cute.Tensor,
        mSrc: cute.Tensor,
        mQScales: cute.Tensor,
        mGain: cute.Tensor,
        mB1: cute.Tensor,
        mS1: cute.Tensor,
        mB2: cute.Tensor,
        mS2: cute.Tensor,
        mEnd: cute.Tensor,
        mCnt: cute.Tensor,
        mCounter: cute.Tensor,
        mOut: cute.Tensor,
        mPos: cute.Tensor,
        mProbs: cute.Tensor,
        mFinalOut: cute.Tensor,
        expert_begin: Int32,
        expert_end: Int32,
        comb_tokens: Int32,
        heads: Int32,
        comb_h_lo: Int32,
        comb_nh: Int32,
        sms: Int32,
        stream: cuda.CUstream,
    ):
        b1, s1 = self._weights(mB1, mS1)
        b2, s2 = self._weights(mB2, mS2)
        self.kernel_w228(
            mXDesc,
            mSrc,
            mQScales,
            mGain,
            b1,
            s1,
            b2,
            s2,
            mEnd,
            mCnt,
            mCounter,
            mOut,
            mPos,
            mProbs,
            mFinalOut,
            expert_begin,
            expert_end,
            comb_tokens,
            heads,
            comb_h_lo,
            comb_nh,
        ).launch(
            grid=(sms, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel_w228(
        self,
        mXDesc,
        mSrc,
        mQScales,
        mGain,
        b1,
        s1,
        b2,
        s2,
        mEnd,
        mCnt,
        mCounter,
        mOut,
        mPos,
        mProbs,
        mFinalOut,
        expert_begin,
        expert_end,
        comb_tokens,
        heads,
        comb_h_lo,
        comb_nh,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.storage,)), byte_alignment=1024
        )
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(
            Int64, cute.make_layout((len(self.counts),)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((self.meta_words + 2,)), byte_alignment=16
        )
        s_src = smem.allocate_tensor(Int32, cute.make_layout((_M,)), byte_alignment=16)
        s_src_addr = shared_address(s_src.iterator)
        holder = shared_address(meta.iterator + self.meta_words + 1)
        x_desc_addr = mXDesc.iterator.toint()
        if warp == 0:
            with cute.arch.elect_one():
                acquire_tensormap_global(x_desc_addr)
                prefetch_tensormap_global(x_desc_addr)
            cpasync.prefetch_descriptor(b1)
            cpasync.prefetch_descriptor(s1)
            cpasync.prefetch_descriptor(b2)
            cpasync.prefetch_descriptor(s2)
        if warp == self.weight_warp:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(len(self.counts)):
                    cute.arch.mbarrier_init(bar + i, Int32(self.counts[i]))
                cute.arch.mbarrier_init_fence()
        if warp == self.mma_warp:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder))
        if warp == self.work_warp:
            acquire_tensormap_global(x_desc_addr)
            cute.arch.sync_warp()
            self._schedule_gather4_range(
                x_desc_addr,
                mSrc,
                mQScales,
                mEnd,
                mCnt,
                mCounter,
                base,
                s_src_addr,
                bar,
                meta,
                rank,
                lane,
                expert_begin,
                expert_end,
            )
        elif warp == self.weight_warp:
            with cute.arch.elect_one():
                self._load_weights(
                    _descriptor(b1),
                    _descriptor(s1),
                    _descriptor(b2),
                    _descriptor(s2),
                    base,
                    bar,
                    meta,
                    rank,
                )
        elif (warp == self.mma_warp) & (rank == 0):
            with cute.arch.elect_one():
                self._compute(base, tbase, bar, meta, Int32(3))
        elif (warp == self.combine_warp) | (warp == self.mma_warp):
            cluster_id = cute.arch.block_idx()[0] // 2
            n_workers = (cute.arch.grid_dim()[0] // 2) * Int32(3)
            w_sub = Int32(2) if warp == self.mma_warp else rank
            worker_id = cluster_id * Int32(3) + w_sub
            n_comb = comb_tokens * comb_nh
            if n_comb > Int32(0):
                col_bytes = Int64(lane) * 32
                y_base = mOut.iterator.toint() + col_bytes
                out_base = mFinalOut.iterator.toint() + col_bytes
                ld_hint = "evict" if self.comb_ld_ef else "noalloc"
                idx = worker_id
                while idx < n_comb:
                    t = idx // comb_nh
                    h = comb_h_lo + (idx - t * comb_nh)
                    row = t * heads + h
                    p_lane = Int32(0)
                    w_lane = cutlass.Float32(0.0)
                    if lane < _TOP_K:
                        slot = Int64(row) * _TOP_K + lane
                        p_lane = mPos[slot]
                        w_lane = mProbs[slot]
                    pks = []
                    weights = []
                    for k in cutlass.range_constexpr(_TOP_K):
                        pks.append(cute.arch.shuffle_sync(p_lane, offset=k))
                        weights.append(cute.arch.shuffle_sync(w_lane, offset=k))
                    out_addr = out_base + Int64(row) * (_DIM * 2)
                    _combine_bf16_lowreg_k8(
                        y_base,
                        out_addr,
                        pks,
                        weights,
                        prefetch=self.comb_prefetch,
                        ld_hint=ld_hint,
                        st_ef=self.comb_st_ef,
                    )
                    idx += n_workers
        else:
            self._epilogue(mGain, mOut, base, tbase, bar, meta, warp, lane)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)


class ComplementCombineBf16:
    """Standalone BF16 combine for all rows NOT covered by ``[0, comb_tokens) x [0, h_split)``."""

    def __init__(self, *, ld_hint: str = "noalloc", st_ef: bool = False):
        if ld_hint not in ("noalloc", "evict"):
            raise ValueError(f"Unsupported ld_hint: {ld_hint!r}")
        if not isinstance(st_ef, bool):
            raise ValueError("st_ef must be a bool")
        self.ld_hint = ld_hint
        self.st_ef = st_ef

    @cute.jit
    def __call__(
        self,
        mY: cute.Tensor,
        mPos: cute.Tensor,
        mProbs: cute.Tensor,
        mOut: cute.Tensor,
        tokens: Int32,
        heads: Int32,
        h_split: Int32,
        comb_tokens: Int32,
        stream: cuda.CUstream,
    ):
        n_a_rem = (tokens - comb_tokens) * h_split
        n_b = tokens * (heads - h_split)
        n_total = n_a_rem + n_b
        self.kernel(
            mY, mPos, mProbs, mOut, heads, h_split, comb_tokens, n_a_rem, n_total
        ).launch(
            grid=[n_total, 1, 1],
            block=[32, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self, mY, mPos, mProbs, mOut, heads, h_split, comb_tokens, n_a_rem, n_total
    ):
        idx, _, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        if idx < n_total:
            row = Int32(0)
            if idx < n_a_rem:
                t = comb_tokens + idx // h_split
                h = idx - (t - comb_tokens) * h_split
                row = t * heads + h
            else:
                j = idx - n_a_rem
                h_b = heads - h_split
                t = j // h_b
                h = h_split + (j - t * h_b)
                row = t * heads + h
            col_bytes = Int64(lane) * 32
            p_lane = Int32(0)
            w_lane = cutlass.Float32(0.0)
            if lane < _TOP_K:
                slot = Int64(row) * _TOP_K + lane
                p_lane = mPos[slot]
                w_lane = mProbs[slot]
            pks = []
            weights = []
            for k in cutlass.range_constexpr(_TOP_K):
                pks.append(cute.arch.shuffle_sync(p_lane, offset=k))
                weights.append(cute.arch.shuffle_sync(w_lane, offset=k))
            y_base = mY.iterator.toint() + col_bytes
            out_addr = mOut.iterator.toint() + Int64(row) * (_DIM * 2) + col_bytes
            _combine_bf16_lowreg_k8(
                y_base,
                out_addr,
                pks,
                weights,
                prefetch=6,
                ld_hint=self.ld_hint,
                st_ef=self.st_ef,
            )


@lru_cache(maxsize=None, typed=True)
def _compile_grouped_k96_gather4_range(
    arch: tuple[int, int],
    dim: int,
    hidden: int,
):
    if arch != (10, 3):
        raise ValueError(
            f"gather4 K=96 NVFP4 range requires SM103 (B300/GB300), got sm{arch[0]}{arch[1]}"
        )
    desc_t = cute.runtime.make_fake_compact_tensor(
        Int64, (_TENSORMAP_WORDS,), assumed_align=64
    )
    i32_64 = lambda: cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(),), assumed_align=16
    )
    mQScales_t = cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(),), assumed_align=32
    )
    i32_vec = lambda: cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int(),), assumed_align=4
    )
    mGain = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (2,), assumed_align=4
    )
    mOut = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(),), assumed_align=32
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    kernel = GroupedNvfp4K96TanhPipeGather4Range(
        dim,
        hidden,
        out_int8=False,
        emu_tanh=False,
    )
    fn = cute.compile(
        kernel,
        desc_t,
        i32_64(),
        mQScales_t,
        mGain,
        i32_64(),
        i32_64(),
        i32_64(),
        i32_64(),
        i32_vec(),
        i32_vec(),
        i32_vec(),
        mOut,
        Int32(0),
        Int32(256),
        Int32(2),
        stream,
        options="--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_103a",
    )
    _LOG.info(
        "compile grouped_nvfp4_k96_gather4_range dim=%s hidden=%s sm%s%s %.3f s",
        dim,
        hidden,
        *arch,
        perf_counter() - start,
    )
    return fn


@lru_cache(maxsize=None, typed=True)
def _compile_grouped_k96_gather4_w228(
    arch: tuple[int, int],
    dim: int,
    hidden: int,
):
    if arch != (10, 3):
        raise ValueError(
            f"gather4 K=96 NVFP4 W228 requires SM103 (B300/GB300), got sm{arch[0]}{arch[1]}"
        )
    desc_t = cute.runtime.make_fake_compact_tensor(
        Int64, (_TENSORMAP_WORDS,), assumed_align=64
    )
    i32_64 = lambda: cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(),), assumed_align=16
    )
    mQScales_t = cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(),), assumed_align=32
    )
    i32_vec = lambda: cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int(),), assumed_align=4
    )
    mGain = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (2,), assumed_align=4
    )
    mOut = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(),), assumed_align=32
    )
    mPos = cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(divisibility=_TOP_K),), assumed_align=4
    )
    mProbs = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int64(divisibility=_TOP_K),), assumed_align=4
    )
    mFinal = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=16),), assumed_align=32
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    kernel = GroupedNvfp4K96TanhPipeGather4W228(
        dim,
        hidden,
        out_int8=False,
        emu_tanh=False,
        comb_prefetch=6,
        comb_ld_ef=True,
        comb_st_ef=True,
    )
    fn = cute.compile(
        kernel,
        desc_t,
        i32_64(),
        mQScales_t,
        mGain,
        i32_64(),
        i32_64(),
        i32_64(),
        i32_64(),
        i32_vec(),
        i32_vec(),
        i32_vec(),
        mOut,
        mPos,
        mProbs,
        mFinal,
        Int32(256),
        Int32(512),
        Int32(1024),
        Int32(2),
        Int32(0),
        Int32(1),
        Int32(2),
        stream,
        options="--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_103a",
    )
    _LOG.info(
        "compile grouped_nvfp4_k96_gather4_w228 dim=%s hidden=%s sm%s%s %.3f s",
        dim,
        hidden,
        *arch,
        perf_counter() - start,
    )
    return fn


@lru_cache(maxsize=None, typed=True)
def _compile_complement_combine_bf16(arch: tuple[int, int], ld_hint: str, st_ef: bool):
    if arch != (10, 3):
        raise ValueError(
            f"ComplementCombineBf16 requires SM103 (B300/GB300), got sm{arch[0]}{arch[1]}"
        )
    mY = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=16),), assumed_align=32
    )
    mPos = cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(divisibility=_TOP_K),), assumed_align=4
    )
    mProbs = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int64(divisibility=_TOP_K),), assumed_align=4
    )
    mOut = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=16),), assumed_align=32
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        ComplementCombineBf16(ld_hint=ld_hint, st_ef=st_ef),
        mY,
        mPos,
        mProbs,
        mOut,
        Int32(1),
        Int32(2),
        Int32(1),
        Int32(1),
        stream,
        options="--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_103a",
    )
    _LOG.info(
        "compile complement_combine_bf16 hint=%s st_ef=%s sm%s%s %.3f s",
        ld_hint,
        st_ef,
        *arch,
        perf_counter() - start,
    )
    return fn


def run_nvfp4_gather4_bf16_combine_overlap(
    x_desc: torch.Tensor,
    src: torch.Tensor,
    q_scales: torch.Tensor,
    gain: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ends: torch.Tensor,
    counts: torch.Tensor,
    counters: torch.Tensor,
    y_buf: torch.Tensor,
    pos: torch.Tensor,
    probs: torch.Tensor,
    out_rows: torch.Tensor,
    *,
    tokens: int,
    heads: int,
    sms: int,
    dim: int = 512,
    hidden: int = 2048,
    prezeroed: bool = False,
    stages: int | None = None,
    comb_tokens: int | None = None,
    q_src: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute SM103 228-warp head-split BF16 NVFP4 gather4 experts overlapped with exact combine."""
    if (
        isinstance(dim, bool)
        or not isinstance(dim, int)
        or dim != _DIM
        or isinstance(hidden, bool)
        or not isinstance(hidden, int)
        or hidden != 2048
    ):
        raise ValueError(
            f"Expected integer dim=512, hidden=2048, got dim={dim!r}, hidden={hidden!r}"
        )
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError(f"tokens must be a non-negative int, got {tokens!r}")
    if isinstance(heads, bool) or not isinstance(heads, int) or heads < 2:
        raise ValueError(f"Combine overlap requires integer heads >= 2, got {heads!r}")
    if (
        isinstance(sms, bool)
        or not isinstance(sms, int)
        or sms < 2
        or sms >= 2**31
        or sms % 2 != 0
    ):
        raise ValueError(
            f"Expected positive even signed int32 SM count for 2-CTA clusters, got {sms!r}"
        )
    if not isinstance(prezeroed, bool):
        raise ValueError(f"prezeroed must be a bool, got {prezeroed!r}")
    if stages is None or comb_tokens is None:
        plan = resolve_bf16_combine_overlap_plan(tokens, heads)
        if plan is None:
            raise ValueError(
                f"Combine overlap unsupported for tokens={tokens}, heads={heads}"
            )
        plan_stages, plan_comb_tokens = plan
        stages = plan_stages if stages is None else stages
        comb_tokens = plan_comb_tokens if comb_tokens is None else comb_tokens
    if isinstance(stages, bool) or not isinstance(stages, int) or stages not in (2, 4):
        raise ValueError(f"Expected stages in (2, 4), got {stages!r}")
    if stages == 4 and heads % 4 != 0:
        raise ValueError(
            f"4-stage overlap requires heads divisible by 4, got heads={heads}"
        )
    if (
        isinstance(comb_tokens, bool)
        or not isinstance(comb_tokens, int)
        or not (0 <= comb_tokens <= tokens)
    ):
        raise ValueError(f"Expected 0 <= comb_tokens <= {tokens}, got {comb_tokens!r}")
    n_rows = tokens * heads
    groups = heads * _EXPERTS
    n_slots = n_rows * _TOP_K
    max_padded_slots = ((n_slots + min(n_slots, groups) * (_M - 1)) // _M) * _M
    if n_rows >= 2**31 or max_padded_slots >= 2**31:
        raise ValueError(
            f"Row/slot count overflows signed int32: n_rows={n_rows}, max_padded_slots={max_padded_slots}"
        )
    if not isinstance(weights, tuple) or len(weights) != 4:
        raise ValueError("Expected weights to be a 4-tuple (b1, s1, b2, s2)")
    if (
        x_desc.dtype != torch.int64
        or x_desc.shape != (_TENSORMAP_WORDS,)
        or not x_desc.is_contiguous()
        or x_desc.data_ptr() % 64 != 0
    ):
        raise ValueError(
            f"Expected 64-byte aligned contiguous int64[{_TENSORMAP_WORDS}] x_desc"
        )
    if (
        src.dtype != torch.int32
        or src.ndim != 1
        or not src.is_contiguous()
        or src.data_ptr() % 16 != 0
        or src.numel() < max_padded_slots
        or src.numel() >= 2**31
    ):
        raise ValueError(
            f"Expected 16-byte aligned contiguous 1D int32 src[>={max_padded_slots}] (< 2^31)"
        )
    output_rows = int(src.numel())
    if (
        q_scales.dtype != torch.uint8
        or q_scales.shape != (n_rows, _SF_ROW_BYTES)
        or not q_scales.is_contiguous()
        or q_scales.data_ptr() % 32 != 0
    ):
        raise ValueError(
            f"Expected 32-byte aligned contiguous uint8 q_scales[{n_rows}, {_SF_ROW_BYTES}]"
        )
    if (
        gain.dtype != torch.float32
        or gain.shape != (2,)
        or not gain.is_contiguous()
        or gain.data_ptr() % 4 != 0
    ):
        raise ValueError("Expected 4-byte aligned contiguous float32 gain[2]")
    if (
        ends.dtype != torch.int32
        or ends.shape != (groups,)
        or not ends.is_contiguous()
        or ends.data_ptr() % 4 != 0
    ):
        raise ValueError(f"Expected 4-byte aligned contiguous int32 ends[{groups}]")
    if (
        counts.dtype != torch.int32
        or counts.shape != (groups,)
        or not counts.is_contiguous()
        or counts.data_ptr() % 4 != 0
    ):
        raise ValueError(f"Expected 4-byte aligned contiguous int32 counts[{groups}]")
    if (
        counters.dtype != torch.int32
        or counters.ndim != 1
        or not counters.is_contiguous()
        or counters.data_ptr() % 4 != 0
        or counters.numel() < stages
    ):
        raise ValueError(
            f"Expected 4-byte aligned contiguous 1D int32 counters[>={stages}]"
        )
    if (
        y_buf.dtype != torch.bfloat16
        or y_buf.shape != (output_rows, _DIM)
        or not y_buf.is_contiguous()
        or y_buf.data_ptr() % 32 != 0
    ):
        raise ValueError(
            f"Expected 32-byte aligned contiguous BF16 y_buf[{output_rows}, {_DIM}]"
        )
    if (
        out_rows.dtype != torch.bfloat16
        or out_rows.shape != (n_rows, _DIM)
        or not out_rows.is_contiguous()
        or out_rows.data_ptr() % 32 != 0
    ):
        raise ValueError(
            f"Expected 32-byte aligned contiguous BF16 out_rows[{n_rows}, {_DIM}]"
        )
    if (
        pos.dtype != torch.int32
        or pos.shape not in ((n_slots,), (n_rows, _TOP_K))
        or not pos.is_contiguous()
        or pos.data_ptr() % 4 != 0
    ):
        raise ValueError(
            f"Expected 4-byte aligned contiguous int32 pos[{n_rows}, {_TOP_K}] or [{n_slots}]"
        )
    if (
        probs.dtype != torch.float32
        or probs.shape != (n_rows, _TOP_K)
        or not probs.is_contiguous()
        or probs.data_ptr() % 4 != 0
    ):
        raise ValueError(
            f"Expected 4-byte aligned contiguous float32 probs[{n_rows}, {_TOP_K}]"
        )
    dev = out_rows.device
    if not out_rows.is_cuda or dev.index != torch.cuda.current_device():
        raise ValueError("Expected out_rows on the current CUDA device")
    expected_weight_bytes = (
        groups * (2 * hidden) * (dim // 2),
        groups * (2 * hidden) * (dim // 16),
        groups * dim * (hidden // 2),
        groups * dim * (hidden // 16),
    )
    for wi, (w, exp_bytes) in enumerate(
        zip(weights, expected_weight_bytes, strict=True)
    ):
        if (
            not isinstance(w, torch.Tensor)
            or w.device != dev
            or w.dtype not in (torch.uint8, torch.int32, torch.float8_e4m3fn)
            or not w.is_contiguous()
            or w.numel() * w.element_size() != exp_bytes
            or w.data_ptr() % 16 != 0
        ):
            raise ValueError(
                f"Invalid packed weight tensor weights[{wi}]: expected 16B-aligned contiguous uint8/int32/float8_e4m3fn of {exp_bytes} bytes"
            )
    if (
        not isinstance(q_src, torch.Tensor)
        or q_src.device != dev
        or q_src.dtype != torch.uint8
        or q_src.shape != (n_rows, _ROW_BYTES)
        or not q_src.is_contiguous()
        or q_src.data_ptr() % 16 != 0
    ):
        raise ValueError(
            f"Expected 16-byte aligned contiguous uint8 q_src[{n_rows}, {_ROW_BYTES}] on {dev}"
        )
    for name, tensor in (
        ("x_desc", x_desc),
        ("src", src),
        ("q_scales", q_scales),
        ("gain", gain),
        ("ends", ends),
        ("counts", counts),
        ("counters", counters),
        ("y_buf", y_buf),
        ("pos", pos),
        ("probs", probs),
    ):
        if tensor.device != dev:
            raise ValueError(f"Expected {name} on {dev}, got {tensor.device}")

    def _span(t: torch.Tensor) -> tuple[int, int]:
        lo = t.data_ptr()
        return lo, lo + t.numel() * t.element_size()

    def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return a[0] < b[1] and b[0] < a[1]

    writable = (
        ("y_buf", _span(y_buf)),
        ("out_rows", _span(out_rows)),
        ("counters", _span(counters)),
    )
    inputs = (
        ("x_desc", _span(x_desc)),
        ("q_src", _span(q_src)),
        ("src", _span(src)),
        ("q_scales", _span(q_scales)),
        ("gain", _span(gain)),
        ("ends", _span(ends)),
        ("counts", _span(counts)),
        ("pos", _span(pos)),
        ("probs", _span(probs)),
        *((f"weights[{wi}]", _span(w)) for wi, w in enumerate(weights)),
    )
    for i in range(len(writable)):
        na, sa = writable[i]
        for j in range(i + 1, len(writable)):
            nb, sb = writable[j]
            if _overlaps(sa, sb):
                raise ValueError(
                    f"Writable buffers {na} and {nb} must not alias or overlap"
                )
        for ni, si in inputs:
            if _overlaps(sa, si):
                raise ValueError(
                    f"Writable buffer {na} must not alias or overlap input {ni}"
                )

    arch = torch.cuda.get_device_capability(dev)
    if arch != (10, 3):
        raise ValueError(
            f"NVFP4 BF16 combine overlap requires SM103, got sm{arch[0]}{arch[1]}"
        )
    max_sms = torch.cuda.get_device_properties(dev).multi_processor_count // 2 * 2
    if sms > max_sms:
        raise ValueError(
            f"SM count {sms} exceeds resident 2-CTA cluster limit ({max_sms}) on {dev}"
        )

    if n_rows == 0:
        return out_rows

    qsf_i32 = q_scales.reshape(-1).view(torch.int32)
    w_i32 = tuple(
        (w if w.dtype == torch.int32 else w.view(torch.uint8))
        .reshape(-1)
        .view(torch.int32)
        for w in weights
    )
    y_flat = y_buf.reshape(-1)
    pos_flat = pos.reshape(-1)
    probs_flat = probs.reshape(-1)
    out_flat = out_rows.reshape(-1)
    x_desc_flat = x_desc.reshape(-1)
    src_flat = src.reshape(-1)
    gain_flat = gain.reshape(-1)
    ends_flat = ends.reshape(-1)
    counts_flat = counts.reshape(-1)

    fn_range = _compile_grouped_k96_gather4_range(arch, dim, hidden)
    fn_w228 = _compile_grouped_k96_gather4_w228(arch, dim, hidden)
    small = n_rows <= _BF16_COMP_EVICT_MAX_ROWS
    fn_comp = _compile_complement_combine_bf16(
        arch, "evict" if small else "noalloc", small
    )

    if not prezeroed:
        counters[:stages].zero_()

    head_ranges: tuple[tuple[int, int], ...]
    if stages == 2:
        h_split = heads // 2
        head_ranges = ((0, h_split), (h_split, heads))
    else:
        step = heads // 4
        h_split = 3 * step
        head_ranges = tuple((st * step, (st + 1) * step) for st in range(4))

    h0_lo, h0_hi = head_ranges[0]
    fn_range(
        x_desc_flat,
        src_flat,
        qsf_i32,
        gain_flat,
        *w_i32,
        ends_flat,
        counts_flat,
        counters[0:1],
        y_flat,
        h0_lo * _EXPERTS,
        h0_hi * _EXPERTS,
        sms,
    )
    for st in range(1, stages):
        h_lo, h_hi = head_ranges[st]
        prev_lo, prev_hi = head_ranges[st - 1]
        fn_w228(
            x_desc_flat,
            src_flat,
            qsf_i32,
            gain_flat,
            *w_i32,
            ends_flat,
            counts_flat,
            counters[st : st + 1],
            y_flat,
            pos_flat,
            probs_flat,
            out_flat,
            h_lo * _EXPERTS,
            h_hi * _EXPERTS,
            comb_tokens,
            heads,
            prev_lo,
            prev_hi - prev_lo,
            sms,
        )
    fn_comp(y_flat, pos_flat, probs_flat, out_flat, tokens, heads, h_split, comb_tokens)
    return out_rows
