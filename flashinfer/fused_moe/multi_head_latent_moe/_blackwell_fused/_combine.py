# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact SM103 streaming combine for multi-head latent MoE (NVFP4 & MXFP8).

Computes ``out[r] = bf16(sum_{k=0}^{K-1} fma(probs[r, k], f32(y[pos[r * K + k]]), acc))``
in exact fixed order ``k = 0..K-1`` with round-to-nearest-even BF16 conversion,
matching FlashInfer ``_combine_cute.combine`` to 0-bit diff (``abs_max == 0``).

Supports both:
- ``vec=8`` (128-bit ``v4.b32``, 2 warps/row, ~44 regs/thread high occupancy for large T),
- ``vec=16`` (256-bit ``v8.b32``, 1 warp/row, 32x fewer metadata loads for small/medium T).
"""

from __future__ import annotations

import logging
from functools import cache
from time import perf_counter

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute  # noqa: PLR0402 - Repository CuTe import convention.
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ._primitives import _tree_max
from ._primitives import _asm

_LOG = logging.getLogger(__name__)
_TOP_K = 8
_DIM = 512
_INT8_SCALE_BLK = 64
_INT8_SCALES_PER_ROW = _DIM // _INT8_SCALE_BLK  # 8 BF16 scales = 16 bytes/row
INT8_OUT_ROW_BYTES = (
    _DIM + _INT8_SCALES_PER_ROW * 2
)  # 528 bytes/row (-48.4% vs 1024B BF16)

_LD_QUALIFIERS = {
    "default": "",
    "noalloc": ".L1::no_allocate",
    "evict": ".L1::no_allocate.L2::evict_first",
    "evict256": ".L1::no_allocate.L2::evict_first.L2::256B",
    "l1evict": ".L1::evict_first",
}


@dsl_user_op
def _combine_row_k8(
    addrs,
    weights,
    out_addr,
    *,
    words: int = 8,
    wide_ld: bool = True,
    wide_st: bool = True,
    prefetch: int = 6,
    ld_hint: str = "noalloc",
    st_ef: bool = False,
    loc=None,
    ip=None,
):
    """Load 8 routed BF16 slices, accumulate in exact k=0..7 order via fma.rn.f32x2, store BF16."""
    bufs = prefetch
    qual = _LD_QUALIFIERS[ld_hint]
    code = [
        f"{{ .reg .b64 acc<{words}>, wp, pair;",
        ".reg .f32 f0, f1;",
        f".reg .b32 o<{words}>;",
    ]
    for b in range(bufs):
        code.append(f".reg .b32 r{b}_<{words}>;")
    for i in range(words):
        code.append(f"mov.b64 acc{i}, 0x0000000000000000;")

    def emit_load(slot_idx: int, addr_op: int) -> None:
        if words == 8 and wide_ld:
            regs = ",".join(f"r{slot_idx}_{i}" for i in range(8))
            code.append(f"ld.global{qual}.v8.b32 {{{regs}}}, [${addr_op}];")
        elif words == 8:
            # sm_103a requires .v8.b32/.v4.b64 for .L2::evict_first; strip it on 128-bit v4.b32.
            q4 = qual.replace(".L2::evict_first", "")
            lo = ",".join(f"r{slot_idx}_{i}" for i in range(4))
            hi = ",".join(f"r{slot_idx}_{i}" for i in range(4, 8))
            code.append(f"ld.global{q4}.v4.b32 {{{lo}}}, [${addr_op}];")
            code.append(f"ld.global{q4}.v4.b32 {{{hi}}}, [${addr_op}+16];")
        else:
            q4 = qual.replace(".L2::evict_first", "")
            regs = ",".join(f"r{slot_idx}_{i}" for i in range(4))
            code.append(f"ld.global{q4}.v4.b32 {{{regs}}}, [${addr_op}];")

    def emit_fma(slot_idx: int, w_op: int) -> None:
        code.append(f"mov.b64 wp, {{${w_op}, ${w_op}}};")
        for i in range(words):
            wreg = f"r{slot_idx}_{i}"
            code.append(
                f"shl.b32 f0, {wreg}, 16; and.b32 f1, {wreg}, 0xffff0000; "
                f"mov.b64 pair, {{f0, f1}}; fma.rn.f32x2 acc{i}, wp, pair, acc{i};"
            )

    for k in range(bufs):
        emit_load(k, k)
    for k in range(_TOP_K):
        b = k % bufs
        emit_fma(b, 8 + k)
        if bufs < _TOP_K and k + bufs < _TOP_K:
            emit_load(b, k + bufs)

    for i in range(words):
        code.append(f"mov.b64 {{f0, f1}}, acc{i}; cvt.rn.bf16x2.f32 o{i}, f1, f0;")

    if words == 8 and wide_st:
        st_qual = ".L1::no_allocate.L2::evict_first" if st_ef else ".L1::no_allocate"
        code.append(f"st.global{st_qual}.v8.b32 [$16], {{o0,o1,o2,o3,o4,o5,o6,o7}};")
    elif words == 8:
        code.append("st.global.L1::no_allocate.v4.b32 [$16], {o0,o1,o2,o3};")
        code.append("st.global.L1::no_allocate.v4.b32 [$16+16], {o4,o5,o6,o7};")
    else:
        code.append("st.global.L1::no_allocate.v4.b32 [$16], {o0,o1,o2,o3};")
    code.append("}")

    _asm(
        " ".join(code),
        "l,l,l,l,l,l,l,l,f,f,f,f,f,f,f,f,l",
        *addrs,
        *weights,
        out_addr,
        loc=loc,
        ip=ip,
    )


_BF16_COMBINE_EVICT_MAX_ROWS = 200_000


class FastCombineSm103:
    """Streaming warp-broadcast combine for D=512, top_k=8."""

    def __init__(
        self,
        *,
        vec: int = 8,
        wide_ld: bool = True,
        wide_st: bool = True,
        prefetch: int = 8,
        warps: int = 4,
        ld_hint: str = "noalloc",
        st_ef: bool = False,
    ):
        if vec not in (8, 16):
            raise ValueError("vec must be 8 or 16")
        if prefetch not in (4, 6, 8):
            raise ValueError("prefetch must be 4, 6, or 8")
        if warps not in (1, 2, 4, 8):
            raise ValueError("warps must be 1, 2, 4, or 8")
        if ld_hint not in _LD_QUALIFIERS:
            raise ValueError(f"Unknown ld_hint: {ld_hint}")
        if not isinstance(st_ef, bool):
            raise ValueError(f"st_ef must be a bool, got {st_ef!r}")
        self.vec = vec
        self.words = vec // 2
        self.warps_per_row = (_DIM // vec) // 32  # 2 for vec=8, 1 for vec=16
        if warps % self.warps_per_row != 0:
            raise ValueError(
                f"warps={warps} must be divisible by warps_per_row={self.warps_per_row}"
            )
        self.rows_per_cta = warps // self.warps_per_row
        self.wide_ld = wide_ld and vec == 16
        self.wide_st = wide_st and vec == 16
        self.prefetch = prefetch
        self.warps = warps
        self.ld_hint = ld_hint
        self.st_ef = st_ef and self.wide_st

    @cute.jit
    def __call__(
        self,
        mY: cute.Tensor,
        mPos: cute.Tensor,
        mProbs: cute.Tensor,
        mOut: cute.Tensor,
        n_rows: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        blocks = (n_rows + self.rows_per_cta - 1) // self.rows_per_cta
        self.kernel(mY, mPos, mProbs, mOut, n_rows).launch(
            grid=[blocks, 1, 1],
            block=[32, self.warps, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mY: cute.Tensor,
        mPos: cute.Tensor,
        mProbs: cute.Tensor,
        mOut: cute.Tensor,
        n_rows: cutlass.Int32,
    ):
        bidx, _, _ = cute.arch.block_idx()
        lane, warp, _ = cute.arch.thread_idx()
        row = bidx * self.rows_per_cta + (warp // self.warps_per_row)
        sub_warp = warp % self.warps_per_row
        col_bytes = cutlass.Int64(sub_warp * 32 + lane) * (self.vec * 2)
        if row < n_rows:
            p_lane = cutlass.Int32(0)
            w_lane = cutlass.Float32(0.0)
            if lane < _TOP_K:
                slot = cutlass.Int64(row) * _TOP_K + lane
                p_lane = mPos[slot]
                w_lane = mProbs[slot]
            y_base = mY.iterator.toint() + col_bytes
            addrs = []
            weights = []
            for k in cutlass.range_constexpr(_TOP_K):
                pk = cute.arch.shuffle_sync(p_lane, offset=k)
                wk = cute.arch.shuffle_sync(w_lane, offset=k)
                addrs.append(y_base + cutlass.Int64(pk) * (_DIM * 2))
                weights.append(wk)
            out_addr = (
                mOut.iterator.toint() + cutlass.Int64(row) * (_DIM * 2) + col_bytes
            )
            _combine_row_k8(
                addrs,
                weights,
                out_addr,
                words=self.words,
                wide_ld=self.wide_ld,
                wide_st=self.wide_st,
                prefetch=self.prefetch,
                ld_hint=self.ld_hint,
                st_ef=self.st_ef,
            )


@cache
def _compile_combine(
    arch,
    vec: int,
    wide_ld: bool,
    wide_st: bool,
    prefetch: int,
    warps: int,
    ld_hint: str,
    st_ef: bool = False,
):
    y_align = 32 if (vec == 16 and wide_ld) else 16
    out_align = 32 if (vec == 16 and wide_st) else 16
    mY = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=vec),), assumed_align=y_align
    )
    mPos = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(divisibility=_TOP_K),), assumed_align=4
    )
    mProbs = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int64(divisibility=_TOP_K),), assumed_align=4
    )
    mOut = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=vec),), assumed_align=out_align
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    opts = "--enable-tvm-ffi --opt-level 3"
    if st_ef or ld_hint in ("evict", "evict256"):
        opts += f" --gpu-arch=sm_{arch[0]}{arch[1]}a"
    start = perf_counter()
    fn = cute.compile(
        FastCombineSm103(
            vec=vec,
            wide_ld=wide_ld,
            wide_st=wide_st,
            prefetch=prefetch,
            warps=warps,
            ld_hint=ld_hint,
            st_ef=st_ef,
        ),
        mY,
        mPos,
        mProbs,
        mOut,
        cutlass.Int32(1),
        stream,
        options=opts,
    )
    _LOG.info(
        "compile fast_combine vec=%s wide=(%s,%s) prefetch=%s warps=%s hint=%s st_ef=%s sm%s%s %.3f s",
        vec,
        wide_ld,
        wide_st,
        prefetch,
        warps,
        ld_hint,
        st_ef,
        *arch,
        perf_counter() - start,
    )
    return fn


def fast_combine(
    y: torch.Tensor,
    pos: torch.Tensor,
    probs: torch.Tensor,
    out_rows: torch.Tensor,
    *,
    vec: int = 16,
    prefetch: int | None = None,
    warps: int | None = None,
    ld_hint: str | None = None,
    st_ef: bool | None = None,
) -> torch.Tensor:
    """Drop-in bit-exact replacement for ``_combine_cute.combine`` (D=512, top_k=8)."""
    if out_rows.ndim != 2 or out_rows.size(1) != _DIM:
        raise ValueError(f"Expected out_rows [R, {_DIM}], got {tuple(out_rows.shape)}")
    n_rows = out_rows.size(0)
    if (
        y.dtype != torch.bfloat16
        or y.ndim != 2
        or y.size(1) != _DIM
        or not y.is_contiguous()
        or y.data_ptr() % 16
    ):
        raise ValueError(f"Expected 16-byte aligned contiguous BF16 y [M, {_DIM}]")
    if (
        out_rows.dtype != torch.bfloat16
        or not out_rows.is_contiguous()
        or out_rows.data_ptr() % 16
    ):
        raise ValueError("Expected 16-byte aligned contiguous BF16 out_rows [R, 512]")
    if (
        probs.dtype != torch.float32
        or probs.shape != (n_rows, _TOP_K)
        or not probs.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous FP32 probs [{n_rows}, {_TOP_K}]")
    if (
        pos.dtype != torch.int32
        or pos.numel() != n_rows * _TOP_K
        or not pos.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous INT32 pos of length {n_rows * _TOP_K}")
    if n_rows == 0:
        return out_rows
    if not out_rows.is_cuda or out_rows.device.index != torch.cuda.current_device():
        raise ValueError("Expected tensors on the current CUDA device")
    arch = torch.cuda.get_device_capability(out_rows.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    wide_ld = vec == 16 and y.data_ptr() % 32 == 0
    wide_st = vec == 16 and out_rows.data_ptr() % 32 == 0
    resolved_prefetch = (6 if vec == 16 else 8) if prefetch is None else prefetch
    resolved_warps = (1 if vec == 16 else 4) if warps is None else warps
    small_sm103 = (
        arch == (10, 3)
        and wide_ld
        and wide_st
        and n_rows <= _BF16_COMBINE_EVICT_MAX_ROWS
    )
    if ld_hint is None:
        resolved_ld_hint = "evict" if small_sm103 else "noalloc"
    elif ld_hint in ("evict", "evict256") and arch != (10, 3):
        resolved_ld_hint = "noalloc"
    else:
        resolved_ld_hint = ld_hint
    if st_ef is None:
        resolved_st_ef = small_sm103
    elif isinstance(st_ef, bool):
        resolved_st_ef = st_ef and wide_st and arch == (10, 3)
    else:
        raise ValueError(f"st_ef must be a bool or None, got {st_ef!r}")
    _compile_combine(
        arch,
        vec,
        wide_ld,
        wide_st,
        resolved_prefetch,
        resolved_warps,
        resolved_ld_hint,
        resolved_st_ef,
    )(y.view(-1), pos.view(-1), probs.view(-1), out_rows.view(-1), n_rows)
    return out_rows


@dsl_user_op
def write_pair_oai_int8_b64_bf16(
    values, prob, out_q, out_sf, rows, width, lane, *, loc=None, ip=None
):
    """Streamed SM103 FC2 epilogue: 2x32 FP32 (16x32bx2) -> per-64-col BF16 scale + 256-bit INT8 stores.

    Caller contract:
    - All 32 lanes of the warp enter together (warp-uniform ``row0 < valid``), so
      ``shfl.sync.bfly.b32(..., 16)`` pairs ``lane`` and ``lane ^ 16`` across the same row's
      64 contiguous columns (``first_row = row0 + (lane & 15)``, ``half_col = lane >> 4``).
    - ``out_q`` points to ``[M, width]`` int8 at ``(first + first_row, panel_col + col0)``
      (16B aligned; 32B-aligned bases automatically use single 256-bit ``L2::evict_first.v8.b32``
      stores with an automatic 16B ``v4.b32`` fallback).
    - ``out_sf`` points to ``[M, 8]`` bfloat16 at ``(first + first_row, panel_blk + wg)`` (2B aligned).
    - Uses 3-input ``max.abs.f32`` (``FMNMX3``) abs-max reduction, BF16 scales (``[2^-126, 2^+127]``)
      divided by ``126.0`` (``0x3c020821``), guards ``sc_f >= 2^-126`` and finite ``eff_inv``, and
      batches the 4-word butterfly exchange to emit one 256-bit streaming store per row.
    """
    if int(width) % 16 != 0:
        raise ValueError(f"Expected 16B-aligned row width, got {width}")
    code = [
        "{ .reg .f32 amax, p_amax, sc_f, eff_inv, p_abs, t0, t1;",
        ".reg .f32 peak<20>;",
        ".reg .b64 xy, einv2, c_magic;",
        ".reg .b32 i0, i1, i2, i3, q<4>, r<4>, s<4>, sc_b;",
        ".reg .b16 sc_h;",
        ".reg .u64 q_addr;",
        ".reg .pred alive, nz, fin_ok, is_lo16, st_sf, is_32b;",
        "mov.b64 c_magic, 0x4b4000004b400000;",  # 12582912.0f = 1.5 * 2^23
        "abs.f32 p_abs, $0;",
        "setp.lt.u32 is_lo16, $4, 16;",
        # Caller passes out_q = out_base + r_idx*width + wg*64 + (lane>>4)*16.
        # Adding (lane>>4)*16 maps lo16 to +0 ([0..31]) and hi16 to +32 ([32..63]).
        "{ .reg .u32 half_off; .reg .u64 half_off64, align_rem; "
        "shr.u32 half_off, $4, 4; shl.b32 half_off, half_off, 4; "
        "cvt.u64.u32 half_off64, half_off; add.u64 q_addr, $1, half_off64; "
        "and.b64 align_rem, q_addr, 31; setp.eq.u64 is_32b, align_rem, 0; }",
    ]
    for row in range(2):
        code.append(f"setp.gt.s32 alive, $3, {16 * row};")
        base_op = 5 + 32 * row
        row_byte_off = 16 * row * width
        ops, peak_reg = _tree_max([f"${base_op + k}" for k in range(32)])
        code.extend(ops)
        code.append(
            f"shfl.sync.bfly.b32 p_amax, {peak_reg}, 16, 0x1f, 0xffffffff;"
            f" max.f32 amax, {peak_reg}, p_amax;"
            " mul.rn.f32 t0, amax, p_abs;"
            " mul.rn.f32 sc_f, t0, 0f3c020821;"  # exact FP32 1.0 / 126.0
            " min.f32 sc_f, sc_f, 0f7f000000;"  # clamp below +inf
            " cvt.rn.bf16.f32 sc_h, sc_f;"
            " mov.b32 sc_b, {sc_h, sc_h}; and.b32 sc_b, sc_b, 0xffff0000; mov.b32 sc_f, sc_b;"
            " setp.ge.f32 nz, sc_f, 0f00800000;"  # include smallest normal BF16 scale 2^-126
            " rcp.approx.ftz.f32 t1, sc_f; mul.rn.f32 eff_inv, $0, t1;"
            " abs.f32 t0, eff_inv; setp.lt.f32 fin_ok, t0, 0f7f800000;"  # guard eff_inv overflow
            " and.pred nz, nz, fin_ok;"
            " selp.f32 eff_inv, eff_inv, 0f00000000, nz;"
            " selp.b16 sc_h, sc_h, 0, nz;"  # keep stored scale consistent when zeroed
            " mov.b64 einv2, {eff_inv, eff_inv};"
            " and.pred st_sf, alive, is_lo16;"
            f" @st_sf st.global.L1::no_allocate.b16 [$2+{16 * row * 16}], sc_h;"
        )
        for z, dst_p in ((0, "q"), (1, "r")):
            z_op = base_op + 16 * z
            for q in range(4):
                o = z_op + 4 * q
                code.append(
                    f"mov.b64 xy, {{${o},${o + 1}}}; fma.rn.f32x2 xy, xy, einv2, c_magic; mov.b64 {{i0,i1}}, xy;"
                    f" mov.b64 xy, {{${o + 2},${o + 3}}}; fma.rn.f32x2 xy, xy, einv2, c_magic; mov.b64 {{i2,i3}}, xy;"
                    f" prmt.b32 i0, i0, i1, 0x0040; prmt.b32 i2, i2, i3, 0x0040; prmt.b32 {dst_p}{q}, i0, i2, 0x5410;"
                )
        # Batched 4-word butterfly exchange: lo16 gets [0..31], hi16 gets [32..63].
        for q in range(4):
            code.append(f"selp.b32 s{q}, r{q}, q{q}, is_lo16;")
        for q in range(4):
            code.append(f"shfl.sync.bfly.b32 s{q}, s{q}, 16, 0x1f, 0xffffffff;")
        for q in range(4):
            code.append(
                f"selp.b32 q{q}, q{q}, s{q}, is_lo16; selp.b32 r{q}, s{q}, r{q}, is_lo16;"
            )
        code.append(
            f"@!is_32b bra L_fb_{row};"
            f" @alive st.global.L1::no_allocate.L2::evict_first.v8.b32 [q_addr+{row_byte_off}], {{q0,q1,q2,q3,r0,r1,r2,r3}};"
            f" bra L_dn_{row};"
            f" L_fb_{row}:"
            f" @alive st.global.L1::no_allocate.v4.b32 [q_addr+{row_byte_off}], {{q0,q1,q2,q3}};"
            f" @alive st.global.L1::no_allocate.v4.b32 [q_addr+{row_byte_off + 16}], {{r0,r1,r2,r3}};"
            f" L_dn_{row}:"
        )
    code.append("}")
    _asm(
        " ".join(code),
        "f,l,l,r,r" + ",f" * 64,
        prob,
        out_q,
        out_sf,
        rows,
        lane,
        *values,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def read_16rows_maxabs_sm103(addr, *, loc=None, ip=None):
    """SM103 native TMEM load-reduction: 2x ``tcgen05.ld.red.16x32bx2.x32.max.abs.f32`` (offset 32).

    Each lane receives 2 contiguous 32-column FP32 halves (lanes 0..15 own columns ``[0..31]``,
    lanes 16..31 own columns ``[32..63]`` for rows ``first_row`` and ``first_row + 16``) plus the
    exact hardware-computed ``max.abs.f32`` reduction ``(red0, red1)`` for each 32-column half.
    Requires ``sm_103a`` / ``sm_103f`` (PTX ISA >= 8.8).
    """
    ty = T.f32()
    r_lo = ",".join(f"${j}" for j in range(32))
    r_hi = ",".join(f"${32 + j}" for j in range(32))
    code = (
        f"tcgen05.ld.red.sync.aligned.16x32bx2.x32.max.abs.f32 {{{r_lo}}}, $64, [$66], 32; "
        f"tcgen05.ld.red.sync.aligned.16x32bx2.x32.max.abs.f32 {{{r_hi}}}, $65, [$67], 32; "
        "tcgen05.wait::ld.sync.aligned;"
    )
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 66),
        [v.ir_value(loc=loc, ip=ip) for v in (addr, addr + (16 << 16))],
        code,
        "=f," * 66 + "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    vals = tuple(
        cutlass.Float32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip))
        for i in range(64)
    )
    red0 = cutlass.Float32(llvm.extractvalue(ty, result, [64], loc=loc, ip=ip))
    red1 = cutlass.Float32(llvm.extractvalue(ty, result, [65], loc=loc, ip=ip))
    return vals, red0, red1


@dsl_user_op
def write_pair_oai_int8_b64_bf16_sm103(
    values, red0, red1, prob, out_q, out_sf, rows, width, lane, *, loc=None, ip=None
):
    """SM103 hardware-reduced contiguous-32-col FC2 INT8 epilogue (0-bit exact to v2).

    Consumes ``(values, red0, red1)`` from ``read_16rows_maxabs_sm103``, eliminating all 32
    software ``FMNMX3`` tree-max instructions and all 24 ``SELP`` + 8 ``SHFL.BFLY`` payload
    butterfly instructions per FC2 panel while preserving strict 0-bit parity, exact BF16 scale
    rounding/overflow guards, and automatic 32B ``STG.256`` / 16B ``v4.b32`` alignment fallback.

    Caller contract:
    - All 32 lanes enter together (warp-uniform ``row0 < valid``).
    - ``out_q`` points to ``[M, width]`` int8 at ``(first + first_row, panel_col + wg * 64 + (lane >> 4) * 32)``
      (16B aligned; 32B-aligned bases emit single 256-bit ``L2::evict_first.v8.b32`` stores).
    - ``out_sf`` points to ``[M, 8]`` bfloat16 at ``(first + first_row, panel_blk + wg)`` (2B aligned).
    """
    if int(width) % 16 != 0:
        raise ValueError(f"Expected 16B-aligned row width, got {width}")
    code = [
        "{ .reg .f32 amax, p_amax, sc_f, eff_inv, p_abs, t0, t1;",
        ".reg .b64 xy, einv2, c_magic;",
        ".reg .b32 i0, i1, i2, i3, q<4>, r<4>, sc_b;",
        ".reg .b16 sc_h;",
        ".reg .u64 align_rem;",
        ".reg .pred alive, nz, fin_ok, is_lo16, st_sf, is_32b;",
        "mov.b64 c_magic, 0x4b4000004b400000;",  # 12582912.0f = 1.5 * 2^23
        "abs.f32 p_abs, $0;",
        "setp.lt.u32 is_lo16, $4, 16;",
        "and.b64 align_rem, $1, 31; setp.eq.u64 is_32b, align_rem, 0;",
    ]
    for row in range(2):
        code.append(f"setp.gt.s32 alive, $3, {16 * row};")
        base_op = 5 + 32 * row
        peak_reg = f"${69 + row}"
        row_byte_off = 16 * row * width
        code.append(
            f"shfl.sync.bfly.b32 p_amax, {peak_reg}, 16, 0x1f, 0xffffffff;"
            f" max.f32 amax, {peak_reg}, p_amax;"
            " mul.rn.f32 t0, amax, p_abs;"
            " mul.rn.f32 sc_f, t0, 0f3c020821;"  # exact FP32 1.0 / 126.0
            " min.f32 sc_f, sc_f, 0f7f000000;"  # clamp below +inf
            " cvt.rn.bf16.f32 sc_h, sc_f;"
            " mov.b32 sc_b, {sc_h, sc_h}; and.b32 sc_b, sc_b, 0xffff0000; mov.b32 sc_f, sc_b;"
            " setp.ge.f32 nz, sc_f, 0f00800000;"  # include smallest normal BF16 scale 2^-126
            " rcp.approx.ftz.f32 t1, sc_f; mul.rn.f32 eff_inv, $0, t1;"
            " abs.f32 t0, eff_inv; setp.lt.f32 fin_ok, t0, 0f7f800000;"  # guard eff_inv overflow
            " and.pred nz, nz, fin_ok;"
            " selp.f32 eff_inv, eff_inv, 0f00000000, nz;"
            " selp.b16 sc_h, sc_h, 0, nz;"  # keep stored scale consistent when zeroed
            " mov.b64 einv2, {eff_inv, eff_inv};"
            " and.pred st_sf, alive, is_lo16;"
            f" @st_sf st.global.L1::no_allocate.b16 [$2+{16 * row * 16}], sc_h;"
        )
        for z, dst_p in ((0, "q"), (1, "r")):
            z_op = base_op + 16 * z
            for q in range(4):
                o = z_op + 4 * q
                code.append(
                    f"mov.b64 xy, {{${o},${o + 1}}}; fma.rn.f32x2 xy, xy, einv2, c_magic; mov.b64 {{i0,i1}}, xy;"
                    f" mov.b64 xy, {{${o + 2},${o + 3}}}; fma.rn.f32x2 xy, xy, einv2, c_magic; mov.b64 {{i2,i3}}, xy;"
                    f" prmt.b32 i0, i0, i1, 0x0040; prmt.b32 i2, i2, i3, 0x0040; prmt.b32 {dst_p}{q}, i0, i2, 0x5410;"
                )
        code.append(
            f"@!is_32b bra L_fb_{row};"
            f" @alive st.global.L1::no_allocate.L2::evict_first.v8.b32 [$1+{row_byte_off}], {{q0,q1,q2,q3,r0,r1,r2,r3}};"
            f" bra L_dn_{row};"
            f" L_fb_{row}:"
            f" @alive st.global.L1::no_allocate.v4.b32 [$1+{row_byte_off}], {{q0,q1,q2,q3}};"
            f" @alive st.global.L1::no_allocate.v4.b32 [$1+{row_byte_off + 16}], {{r0,r1,r2,r3}};"
            f" L_dn_{row}:"
        )
    code.append("}")
    _asm(
        " ".join(code),
        "f,l,l,r,r" + ",f" * 64 + ",f,f",
        prob,
        out_q,
        out_sf,
        rows,
        lane,
        *values,
        red0,
        red1,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _combine_int8_b64_bf16_v32(
    addrs,
    weights,
    sf_addr,
    out_addr,
    half,
    sub_lane,
    is_live,
    *,
    wide_st: bool = True,
    ld_ef: bool = False,
    bufs: int = 6,
    loc=None,
    ip=None,
):
    """vec=32 (16 lanes/row, 2 rows/warp): 512B-aligned 256-bit global load int8 + parallel 16-lane v2 BF16 scales.

    - Issues the first ``bufs`` 256-bit global ``mY`` loads before the coalesced 16-lane ``ld.global.v2.b32``
      ``mSf`` load so scale and payload DRAM latencies overlap (eliminating serial ``mPos->mSf->mY`` wait).
    - Converts signed ``int8`` via 0-bit-exact IEEE-754 magic-bias ``FADD2``
      (``(x ^ 0x80) | 0x4b000000 + (-8388736.0) == float32(x)`` for all ``x in [-128, 127]``),
      eliminating 256 scalar ``I2F`` instructions per thread.
    - All 32 lanes enter together so ``shfl.sync.idx.b32(..., 0xffffffff)`` is always warp-convergent;
      ``is_live`` (``row < n_rows``) predicates only the final global store on odd ``n_rows`` tails.
    """
    ld_mod = "L1::no_allocate.L2::evict_first" if ld_ef else "L1::no_allocate"
    code = [
        "{ .reg .b64 acc<16>, wp, pair, c_nbias;",
        ".reg .f32 f0, f1, scf, ew;",
        ".reg .b32 o<16>, sw, sw_lo, sw_hi, i0, i1, i2, i3, u4, blk, pair_idx, wsel, hsel, hbase, src, t0, t1, sc_bits;",
        ".reg .pred p_wsel, p_hi, p_live;",
        "shl.b32 hbase, $18, 4;",
        "shr.u32 blk, $19, 1;",
        "shr.u32 pair_idx, blk, 2;",
        "shr.u32 wsel, blk, 1; and.b32 wsel, wsel, 1;",
        "and.b32 hsel, blk, 1;",
        "setp.ne.u32 p_wsel, wsel, 0;",
        "setp.ne.u32 p_hi, hsel, 0;",
        "setp.ne.u32 p_live, $20, 0;",
        "add.u32 hbase, hbase, pair_idx;",
        "mov.b64 c_nbias, 0xcb000080cb000080;",  # {-8388736.0f, -8388736.0f}
    ]
    for b in range(bufs):
        code.append(f".reg .b32 r{b}_<8>;")
    for i in range(16):
        code.append(f"mov.b64 acc{i}, 0x0000000000000000;")

    def emit_load(slot_idx: int, k_idx: int) -> None:
        regs = ",".join(f"r{slot_idx}_{i}" for i in range(8))
        code.append(f"ld.global.{ld_mod}.v8.b32 {{{regs}}}, [${k_idx}];")

    for k in range(bufs):
        emit_load(k, k)
    code.append("ld.global.v2.b32 {sw_lo, sw_hi}, [$16];")

    def emit_fma(slot_idx: int, k_idx: int) -> None:
        w_op = 8 + k_idx
        code.append(
            f"add.u32 src, hbase, {2 * k_idx};"
            f" shfl.sync.idx.b32 t0, sw_lo, src, 0x1f, 0xffffffff;"
            f" shfl.sync.idx.b32 t1, sw_hi, src, 0x1f, 0xffffffff;"
            f" selp.b32 sw, t1, t0, p_wsel;"
            f" shl.b32 t0, sw, 16; and.b32 t1, sw, 0xffff0000; selp.b32 sc_bits, t1, t0, p_hi;"
            f" mov.b32 scf, sc_bits; mul.rn.f32 ew, ${w_op}, scf; mov.b64 wp, {{ew, ew}};"
        )
        for i in range(8):
            wreg = f"r{slot_idx}_{i}"
            code.append(
                f"xor.b32 u4, {wreg}, 0x80808080;"
                f" prmt.b32 i0, u4, 0x4b000000, 0x7650; prmt.b32 i1, u4, 0x4b000000, 0x7651;"
                f" mov.b64 pair, {{i0, i1}}; add.rn.f32x2 pair, pair, c_nbias;"
                f" fma.rn.f32x2 acc{2 * i}, wp, pair, acc{2 * i};"
                f" prmt.b32 i2, u4, 0x4b000000, 0x7652; prmt.b32 i3, u4, 0x4b000000, 0x7653;"
                f" mov.b64 pair, {{i2, i3}}; add.rn.f32x2 pair, pair, c_nbias;"
                f" fma.rn.f32x2 acc{2 * i + 1}, wp, pair, acc{2 * i + 1};"
            )

    for k in range(_TOP_K):
        b = k % bufs
        emit_fma(b, k)
        if k + bufs < _TOP_K:
            emit_load(b, k + bufs)

    for i in range(16):
        code.append(f"mov.b64 {{f0, f1}}, acc{i}; cvt.rn.bf16x2.f32 o{i}, f1, f0;")
    if wide_st:
        code.append(
            "@p_live st.global.L1::no_allocate.v8.b32 [$17], {o0,o1,o2,o3,o4,o5,o6,o7};"
            " @p_live st.global.L1::no_allocate.v8.b32 [$17+32], {o8,o9,o10,o11,o12,o13,o14,o15};"
        )
    else:
        code.append(
            "@p_live st.global.L1::no_allocate.v4.b32 [$17], {o0,o1,o2,o3};"
            " @p_live st.global.L1::no_allocate.v4.b32 [$17+16], {o4,o5,o6,o7};"
            " @p_live st.global.L1::no_allocate.v4.b32 [$17+32], {o8,o9,o10,o11};"
            " @p_live st.global.L1::no_allocate.v4.b32 [$17+48], {o12,o13,o14,o15};"
        )
    code.append("}")
    _asm(
        " ".join(code),
        "l," * 8 + "f," * 8 + "l,l,r,r,r",
        *addrs,
        *weights,
        sf_addr,
        out_addr,
        half,
        sub_lane,
        is_live,
        loc=loc,
        ip=ip,
    )


class FastCombineInt8B64Bf16Sm103:
    """0-B SMEM deterministic SM103 combine reading per-64-col BF16-scaled INT8 routed outputs."""

    def __init__(
        self,
        *,
        warps: int = 1,
        wide_st: bool = True,
        ld_ef: bool = False,
        bufs: int = 6,
    ):
        if warps not in (1, 2, 4, 8):
            raise ValueError("warps must be 1, 2, 4, or 8")
        if bufs not in (4, 6, 8):
            raise ValueError("bufs must be 4, 6, or 8")
        self.warps = warps
        self.wide_st = wide_st
        self.ld_ef = ld_ef
        self.bufs = bufs
        self.rows_per_cta = warps * 2

    @cute.jit
    def __call__(
        self,
        mY: cute.Tensor,
        mSf: cute.Tensor,
        mPos: cute.Tensor,
        mProbs: cute.Tensor,
        mOut: cute.Tensor,
        n_rows: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        blocks = (n_rows + self.rows_per_cta - 1) // self.rows_per_cta
        self.kernel(mY, mSf, mPos, mProbs, mOut, n_rows).launch(
            grid=[blocks, 1, 1],
            block=[32, self.warps, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mY: cute.Tensor,
        mSf: cute.Tensor,
        mPos: cute.Tensor,
        mProbs: cute.Tensor,
        mOut: cute.Tensor,
        n_rows: cutlass.Int32,
    ):
        bidx, _, _ = cute.arch.block_idx()
        lane, warp, _ = cute.arch.thread_idx()
        half = lane >> 4
        sub_lane = lane & 15
        base_row = bidx * self.rows_per_cta + warp * 2
        row = base_row + half
        if base_row < n_rows:
            safe_row = cutlass.min(row, n_rows - 1)
            is_live = cutlass.Int32(row < n_rows)
            p_lane = cutlass.Int32(0)
            w_lane = cutlass.Float32(0.0)
            if sub_lane < _TOP_K:
                slot = cutlass.Int64(safe_row) * _TOP_K + sub_lane
                p_lane = mPos[slot]
                w_lane = mProbs[slot]
            p_sf = cute.arch.shuffle_sync(p_lane, offset=half * 16 + (sub_lane >> 1))
            sf_addr = (
                mSf.iterator.toint()
                + cutlass.Int64(p_sf) * 16
                + cutlass.Int64((sub_lane & 1) * 8)
            )
            y_base = mY.iterator.toint() + cutlass.Int64(sub_lane) * 32
            addrs = []
            weights = []
            for k in cutlass.range_constexpr(_TOP_K):
                src = half * 16 + k
                pk = cute.arch.shuffle_sync(p_lane, offset=src)
                wk = cute.arch.shuffle_sync(w_lane, offset=src)
                addrs.append(y_base + cutlass.Int64(pk) * _DIM)
                weights.append(wk)
            out_addr = (
                mOut.iterator.toint()
                + cutlass.Int64(safe_row) * (_DIM * 2)
                + cutlass.Int64(sub_lane) * 64
            )
            _combine_int8_b64_bf16_v32(
                addrs,
                weights,
                sf_addr,
                out_addr,
                half,
                sub_lane,
                is_live,
                wide_st=self.wide_st,
                ld_ef=self.ld_ef,
                bufs=self.bufs,
            )


@cache
def _compile_combine_int8_b64(arch, warps: int, wide_st: bool, ld_ef: bool):
    out_align = 32 if wide_st else 16
    mY = cute.runtime.make_fake_compact_tensor(
        cutlass.Int8, (cute.sym_int64(divisibility=32),), assumed_align=32
    )
    mSf = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=8),), assumed_align=16
    )
    mPos = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(divisibility=_TOP_K),), assumed_align=4
    )
    mProbs = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int64(divisibility=_TOP_K),), assumed_align=4
    )
    mOut = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=16),), assumed_align=out_align
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        FastCombineInt8B64Bf16Sm103(warps=warps, wide_st=wide_st, ld_ef=ld_ef),
        mY,
        mSf,
        mPos,
        mProbs,
        mOut,
        cutlass.Int32(1),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fast_combine_int8_b64 warps=%s wide_st=%s ld_ef=%s sm%s%s %.3f s",
        warps,
        wide_st,
        ld_ef,
        *arch,
        perf_counter() - start,
    )
    return fn


def fast_combine_int8_b64(
    y_packed_or_q: torch.Tensor,
    pos: torch.Tensor,
    probs: torch.Tensor,
    out_rows: torch.Tensor,
    *,
    scales: torch.Tensor | None = None,
    warps: int = 1,
    ld_ef: bool | None = None,
) -> torch.Tensor:
    """Deterministic SM103 combine from per-64-col BF16-scaled INT8 routed outputs (528 B/row).

    Accepts either:
    - a single flat packed ``uint8`` tensor of length ``M * 528`` where ``[:M*512]`` is
      ``[M, 512]`` int8 payload (32B aligned) and ``[M*512:]`` is ``[M, 8]`` bfloat16 scales
      (16B aligned), with ``scales=None``; OR
    - an explicit ``(y_int8 [M, 512], scales [M, 8] bfloat16)`` pair.
    """
    if out_rows.ndim != 2 or out_rows.size(1) != _DIM:
        raise ValueError(f"Expected out_rows [R, {_DIM}], got {tuple(out_rows.shape)}")
    n_rows = out_rows.size(0)
    if (
        out_rows.dtype != torch.bfloat16
        or not out_rows.is_contiguous()
        or out_rows.data_ptr() % 16
    ):
        raise ValueError("Expected 16-byte aligned contiguous BF16 out_rows [R, 512]")
    if (
        probs.dtype != torch.float32
        or probs.shape != (n_rows, _TOP_K)
        or not probs.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous FP32 probs [{n_rows}, {_TOP_K}]")
    if (
        pos.dtype != torch.int32
        or pos.numel() != n_rows * _TOP_K
        or not pos.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous INT32 pos of length {n_rows * _TOP_K}")

    if scales is None:
        if (
            y_packed_or_q.dtype != torch.uint8
            or y_packed_or_q.ndim != 1
            or y_packed_or_q.numel() % INT8_OUT_ROW_BYTES != 0
            or not y_packed_or_q.is_contiguous()
            or y_packed_or_q.data_ptr() % 32
        ):
            raise ValueError(
                f"Expected 32-byte aligned contiguous 1D uint8 packed buffer of length M*{INT8_OUT_ROW_BYTES}"
            )
        m_rows = y_packed_or_q.numel() // INT8_OUT_ROW_BYTES
        y_q = y_packed_or_q[: m_rows * _DIM].view(torch.int8)
        y_sf = y_packed_or_q[m_rows * _DIM :].view(torch.bfloat16)
        if y_sf.data_ptr() % 16:
            raise ValueError("Packed scale region must be 16-byte aligned")
    else:
        if (
            y_packed_or_q.dtype != torch.int8
            or y_packed_or_q.ndim != 2
            or y_packed_or_q.size(1) != _DIM
            or not y_packed_or_q.is_contiguous()
            or y_packed_or_q.data_ptr() % 32
        ):
            raise ValueError(f"Expected 32-byte aligned contiguous int8 y [M, {_DIM}]")
        m_rows = y_packed_or_q.size(0)
        if (
            scales.dtype != torch.bfloat16
            or scales.shape != (m_rows, _INT8_SCALES_PER_ROW)
            or not scales.is_contiguous()
            or scales.data_ptr() % 16
        ):
            raise ValueError(
                f"Expected 16-byte aligned contiguous BF16 scales [{m_rows}, {_INT8_SCALES_PER_ROW}]"
            )
        y_q = y_packed_or_q.view(-1)
        y_sf = scales.view(-1)

    if n_rows == 0:
        return out_rows
    if m_rows == 0:
        raise ValueError(
            "Cannot combine non-empty out_rows from empty expert output buffer (M=0)"
        )
    if not out_rows.is_cuda or out_rows.device.index != torch.cuda.current_device():
        raise ValueError("Expected tensors on the current CUDA device")
    dev = out_rows.device
    for t_name, tensor in (
        ("y_q", y_q),
        ("y_sf", y_sf),
        ("pos", pos),
        ("probs", probs),
    ):
        if tensor.device != dev:
            raise ValueError(f"Expected {t_name} on {dev}, got {tensor.device}")
    arch = torch.cuda.get_device_capability(dev)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    wide_st = out_rows.data_ptr() % 32 == 0
    if ld_ef is None:
        # Protect mSf (128 B/out_row) in per-die 64 MiB L2 when mSf fits; drop evict_first
        # above 524,288 rows to preserve intra-tile mY L2 sector hits.
        ld_ef = n_rows <= 524288
    _compile_combine_int8_b64(arch, warps, wide_st, bool(ld_ef))(
        y_q, y_sf, pos.view(-1), probs.view(-1), out_rows.view(-1), n_rows
    )
    return out_rows
