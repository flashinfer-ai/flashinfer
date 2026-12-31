# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PTX-level ops used by the conv, the GDP and the fused kernel, where CuTe has no op with the needed semantics or
rounding (named in each docstring). Each is a `dsl_user_op` that takes and returns DSL scalars, so call sites read like
`cute.arch` calls.

Most are NVVM dialect ops or LLVM NVVM intrinsics. This is the only module with inline assembly, which remains for:
  - fma_bf16: LLVM's fpext + fma form is not always selected as one BF16-operand FMA with high / low half operand
    selects;
  - prefetch_l2, store_hint: the NVVM forms (cp.async.bulk.prefetch, store.ext) are equivalent but give LLVM / ptxas
    more freedom, and the conv compiles to different code (register allocation, scheduling) with them;
  - tanh_approx: the llvm.nvvm.tanh.approx.f intrinsic is semantically equivalent, but LLVM schedules the code around
    it differently; inline asm keeps the codegen the dispatch tables were tuned on;
  - l2_policy, l2_discard, l2_demote: createpolicy / discard / applypriority have no NVVM op or intrinsic;
  - the gate math (log_alpha_of, sigmoid_of and their BF16-word forms): a fixed-rounding sequence kept as one block,
    since as separate ops LLVM folds and reorders parts of it (e.g. a BF16 widen + add into one BF16 add); log1p_of
    gives the fused kernel the same compensated log, so both gate paths round identically;
  - tid_x_opaque, opaque: they exist to be opaque to LLVM;
  - max_abs3: the three-input max.abs.f32 has no NVVM op;
  - prmt: a byte permute with a constant selector (one PRMT), used to move E4M3 code bytes between 16-bit lanes;
  - pack_e4m3_rowpair_rn, stmatrix_x4_trans: the E4M3 U rows' row-pair store path (see their docstrings);
  - lds_volatile, mbar_wait_bit (FP8 separate GDP option fp8_phase_remat): a shared read and an mbarrier parity wait
    that ptxas may not merge with another's, so a re-derived parity is not kept live across the item.
"""
from __future__ import annotations

from cutlass import BFloat16, Boolean, Float16, Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith, llvm, nvvm, vector
from cutlass.cutlass_dsl import T as IRT, dsl_user_op


def nvvm_intrinsic(result, name, args, loc, ip):
    """A call to the LLVM NVVM intrinsic `name` on DSL scalars."""
    return llvm.call_intrinsic(result, name, [a.ir_value(loc=loc, ip=ip) for a in args], [], [], loc=loc, ip=ip)


# ----------------------------------------------------------------------------------------------------- conv arithmetic
@dsl_user_op
def fma_bf16(a: Uint32, ah: int, b: Uint32, bh: int, c: Float32, *, loc=None, ip=None) -> Float32:
    """fma.rn.f32.bf16: half `ah` of the BF16x2 word a times half `bh` of word b, plus FP32 c (exact product, one
    rounding). One BF16-operand FMA with high / low half operand selects."""
    r = llvm.inline_asm(
        IRT.f32(),
        [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip), Float32(c).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 a0, a1, b0, b1; mov.b32 {a0, a1}, $1; mov.b32 {b0, b1}, $2; "
        f"fma.rn.f32.bf16 $0, a{ah}, b{bh}, $3; }}",
        "=f,r,r,f", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Float32(r)


def _pack(convert, element, lo, hi, rbits, loc, ip):
    """nvvm.convert_f32x2_to_{f16,bf16}x2 of (hi, lo) as one 32-bit word: lo in bits 0..15, hi in bits 16..31; RN, or
    RS with rbits (lo rounded with rbits[15:0] (FP16: [12:0]), hi with rbits[31:16] (FP16: [28:16]))."""
    vec = ir.VectorType.get([2], element.mlir_type, loc=loc)
    extra = dict(rnd=nvvm.FPRoundingMode.RN) if rbits is None else \
        dict(rnd=nvvm.FPRoundingMode.RS, random_bits=Uint32(rbits).ir_value(loc=loc, ip=ip))
    word = convert(vec, Float32(hi).ir_value(loc=loc, ip=ip), Float32(lo).ir_value(loc=loc, ip=ip), **extra,
                   loc=loc, ip=ip)
    return Uint32(llvm.bitcast(IRT.i32(), word, loc=loc, ip=ip))


@dsl_user_op
def pack_f16x2_rs(lo: Float32, hi: Float32, rbits: Uint32, *, loc=None, ip=None) -> Uint32:
    """cvt.rs.f16x2.f32 (stochastic rounding, sm_100a / sm_103a): lo rounded with rbits[12:0], hi with rbits[28:16]."""
    return _pack(nvvm.convert_f32x2_to_f16x2, Float16, lo, hi, rbits, loc, ip)


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """cvt.rn.bf16x2.f32: lo in bits 0..15, hi in bits 16..31."""
    return _pack(nvvm.convert_f32x2_to_bf16x2, BFloat16, lo, hi, None, loc, ip)


@dsl_user_op
def pack_bf16x2_rs(lo: Float32, hi: Float32, rbits: Uint32, *, loc=None, ip=None) -> Uint32:
    """cvt.rs.bf16x2.f32 (stochastic rounding, sm_100a / sm_103a): lo rounded with rbits[15:0], hi with rbits[31:16]
    (16 dropped mantissa bits per value)."""
    return _pack(nvvm.convert_f32x2_to_bf16x2, BFloat16, lo, hi, rbits, loc, ip)


# ------------------------------------------------------------------------------------------------------------ E4M3
# The FP8 (E4M3, "FN") state's conversions. Operand orders and rounding are the B200 behaviour pinned bit-exactly by a
# numpy model of the E4M3 conversions. Keys are in address order: key k0 is byte 0 of
# the little-endian code word.
@dsl_user_op
def pack_e4m3x4_rs(k0: Float32, k1: Float32, k2: Float32, k3: Float32, rbits: Uint32, *, loc=None,
                   ip=None) -> Uint32:
    """cvt.rs.satfinite.e4m3x4.f32 d, {a, b, e, f}, rbits with (a, b, e, f) = (k3, k2, k1, k0): k0 in byte 0 .. k3 in
    byte 3. Stochastic rounding with 16 noise bits per value: k0 rbits[15:0], k1 bitrev16(rbits[15:0]), k2
    rbits[31:16], k3 bitrev16(rbits[31:16]); the bits below the noise window are truncated; |x| > 448 gives 448."""
    src = vector.from_elements(ir.VectorType.get([4], IRT.f32()),
                               [Float32(v).ir_value(loc=loc, ip=ip) for v in (k3, k2, k1, k0)], loc=loc, ip=ip)
    d = nvvm.convert_f32x4_to_f8x4(ir.VectorType.get([4], IRT.i8()), src, Uint32(rbits).ir_value(loc=loc, ip=ip),
                                   ir.Float8E4M3FNType.get(), loc=loc, ip=ip)
    return Uint32(llvm.bitcast(IRT.i32(), d, loc=loc, ip=ip))


@dsl_user_op
def pack_e4m3x2_rn(k0: Float32, k1: Float32, *, loc=None, ip=None) -> Uint32:
    """cvt.rn.satfinite.e4m3x2.f32 d, a, b with (a, b) = (k1, k0): k0 in bits 0..7, k1 in bits 8..15 (16-bit result,
    zero-extended). Round to nearest even; |x| > 448 gives 448."""
    h = nvvm.convert_f32x2_to_f8x2(IRT.i16(), Float32(k1).ir_value(loc=loc, ip=ip),
                                   Float32(k0).ir_value(loc=loc, ip=ip), ir.Float8E4M3FNType.get(),
                                   rnd=nvvm.FPRoundingMode.RN, sat=nvvm.SaturationMode.SATFINITE, loc=loc, ip=ip)
    return Uint32(arith.extui(IRT.i32(), h, loc=loc, ip=ip))


@dsl_user_op
def max_abs3(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    """max.abs.f32 d, a, b, c (PTX 8.8, sm_100+: one FMNMX3): max(|a|, |b|, |c|) with max_num NaN handling (a NaN
    input is ignored unless all are NaN). The result is >= 0. Inline assembly: the three-input form has no NVVM op."""
    r = llvm.inline_asm(
        IRT.f32(),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip), Float32(c).ir_value(loc=loc, ip=ip)],
        "max.abs.f32 $0, $1, $2, $3;", "=f,f,f,f", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Float32(r)


@dsl_user_op
def pack_e4m3_rowpair_rn(a0: Float32, a1: Float32, b0: Float32, b1: Float32, *, loc=None, ip=None) -> Uint32:
    """Two cvt.rn.satfinite.e4m3x2.f32 into one word: bytes (a0, a1, b0, b1) from bit 0 up (RNE, |x| > 448 gives 448).
    Inline assembly: the two 16-bit results are joined by mov.b32 {lo, hi}, which ptxas folds into the second
    conversion (F2FP ... MERGE_C) instead of the zero-extend + PRMT of two separate pack_e4m3x2_rn."""
    r = llvm.inline_asm(
        IRT.i32(),
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, b0, b1)],
        "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; "
        "mov.b32 $0, {lo, hi}; }",
        "=r,f,f,f,f", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Uint32(r)


@dsl_user_op
def stmatrix_x4_trans(address: Int32, r0: Uint32, r1: Uint32, r2: Uint32, r3: Uint32, *, loc=None, ip=None) -> None:
    """stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [address], {r0, r1, r2, r3} (address: this lane's 16-B row of
    matrix lane // 8, a 32-bit shared-window address). Inline assembly: a raw row address without a CuTe layout."""
    llvm.inline_asm(None, [Int32(address).ir_value(loc=loc, ip=ip)] + [Uint32(r).ir_value(loc=loc, ip=ip)
                                                                       for r in (r0, r1, r2, r3)],
                    "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r",
                    has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)


@dsl_user_op
def prmt(a: Uint32, b: Uint32, selector: int, *, loc=None, ip=None) -> Uint32:
    """prmt.b32 d, a, b, selector: byte i of d = byte (selector >> 4 i) & 7 of {b, a} (a = bytes 0..3, b = 4..7);
    selector a compile-time constant (no sign-replicate modes used)."""
    r = llvm.inline_asm(
        IRT.i32(), [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
        f"prmt.b32 $0, $1, $2, {int(selector):#x};", "=r,r,r", has_side_effects=False, is_align_stack=False,
        loc=loc, ip=ip)
    return Uint32(r)


@dsl_user_op
def unpack_e4m3x2_f16x2(word: Uint32, half: int, *, loc=None, ip=None) -> Uint32:
    """cvt.rn.f16x2.e4m3x2 of the code pair in bits 16 half .. 16 half + 15 of `word`: the lower-address key (bits 16
    half .. + 7) to the f16x2 word's bits 0..15, the other to bits 16..31. Exact (every finite E4M3 value is an FP16
    value)."""
    w = Uint32(word) >> Uint32(16) if half else Uint32(word)
    h = arith.trunci(IRT.i16(), w.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    src = llvm.bitcast(ir.VectorType.get([2], IRT.i8()), h, loc=loc, ip=ip)
    d = nvvm.convert_f8x2_to_f16x2(ir.VectorType.get([2], IRT.f16()), src, ir.Float8E4M3FNType.get(), loc=loc, ip=ip)
    return Uint32(llvm.bitcast(IRT.i32(), d, loc=loc, ip=ip))


@dsl_user_op
def f16x2_half_f32(word: Uint32, half: int, *, loc=None, ip=None) -> Float32:
    """The FP16 value in bits 16 half .. + 15 of `word`, widened to FP32 (cvt.f32.f16, exact)."""
    w = Uint32(word) >> Uint32(16) if half else Uint32(word)
    h = llvm.bitcast(IRT.f16(), arith.trunci(IRT.i16(), w.ir_value(loc=loc, ip=ip), loc=loc, ip=ip), loc=loc, ip=ip)
    return Float32(arith.extf(IRT.f32(), h, loc=loc, ip=ip))


@dsl_user_op
def sq_acc_f16(word: Uint32, half: int, acc: Float32, *, loc=None, ip=None) -> Float32:
    """fma.rn.f32.f16 d, h, h, acc (PTX 8.6 mixed precision, sm_100+) of the FP16 value h in bits 16 half .. + 15 of
    `word`: acc + h^2 with one rounding (h^2 is exact in FP32), the same value as fma.rn.f32 on the FP32 widening of
    h, without the widening."""
    part = "hi" if half else "lo"
    r = llvm.inline_asm(
        IRT.f32(), [Uint32(word).ir_value(loc=loc, ip=ip), Float32(acc).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; fma.rn.f32.f16 $0, " + part + ", " + part + ", $2; }",
        "=f,r,f", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Float32(r)


def _fma(a, b, c, loc, ip):
    """fma.rn.f32 a * b + c (one rounding)."""
    return Float32(nvvm_intrinsic(IRT.f32(), "llvm.fma.f32", [Float32(a), Float32(b), Float32(c)], loc, ip))


@dsl_user_op
def warp_max_nonneg(a: Float32, *, loc=None, ip=None) -> Float32:
    """Max of the non-negative FP32 `a` over the full warp by redux.sync.max.u32 on the bit patterns (the ordering of
    non-negative FP32 is that of their bits; exact). per-item U scale (GdpStages.fp8_u_item_scale)."""
    bits = Uint32(llvm.bitcast(IRT.i32(), Float32(a).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))
    bits = Uint32(llvm.inline_asm(IRT.i32(), [bits.ir_value(loc=loc, ip=ip)], "redux.sync.max.u32 $0, $1, 0xffffffff;",
                                  "=r,r", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip))
    return Float32(llvm.bitcast(IRT.f32(), bits.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def sqrt_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    """sqrt.approx.ftz.f32 (MUFU.SQRT). the FP8 kernels' relaxed state-scale norm correction."""
    return Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.sqrt.approx.ftz.f", [Float32(x)], loc, ip))


@dsl_user_op
def div_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """a / b correctly rounded (as div.rn.f32) by the FMA-corrected reciprocal sequence that ptxas emits as div.rn's
    fast path (rcp.approx.ftz, one Newton step, quotient + one residual correction), without its slow-path call (the
    call's ABI forces register spills in the FP8 flush). Domain: a, b, |a / b| and |1 / b| normal FP32 (|b| < 2^126),
    no overflow; the FP8 quantizer's uses stay inside it (verified on the GPU against div.rn: every finite FP32
    den >= 448 x 2^-117 for r = 112 / (den / 4) = 448 / den, the quantizer's form, and for den / 448).
    Outside the domain the result is unspecified (448 / den with den >= 2^126 returns 0: rcp.approx.ftz flushes)."""
    y = Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.rcp.approx.ftz.f", [Float32(b)], loc, ip))
    e = _fma(Float32(0.0) - Float32(b), y, Float32(1.0), loc, ip)
    y = _fma(y, e, y, loc, ip)
    q = Float32(a) * y
    r = _fma(Float32(0.0) - Float32(b), q, a, loc, ip)
    return _fma(r, y, q, loc, ip)


@dsl_user_op
def sqrt_rn(a: Float32, *, loc=None, ip=None) -> Float32:
    """sqrt(a) correctly rounded (as sqrt.rn.f32) by the FMA-corrected rsqrt sequence of sqrt.rn's fast path
    (rsqrt.approx.ftz, s = a y, residual a - s^2, s += residual y / 2), without the slow-path call. Domain: a a
    positive normal FP32 (verified on the GPU against sqrt.rn for every FP32 in [2^-64, 2^64)); otherwise
    unspecified."""
    y = Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.rsqrt.approx.ftz.f", [Float32(a)], loc, ip))
    s = Float32(a) * y
    h = y * Float32(0.5)
    e = _fma(Float32(0.0) - s, s, a, loc, ip)
    return _fma(e, h, s, loc, ip)


@dsl_user_op
def bf16x2_lo_f32(w: Uint32, *, loc=None, ip=None) -> Float32:
    """The BF16 in bits 0..15 of w as FP32 (its bits shifted up)."""
    return Float32(llvm.bitcast(IRT.f32(), (Uint32(w) << Uint32(16)).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def bf16x2_hi_f32(w: Uint32, *, loc=None, ip=None) -> Float32:
    """The BF16 in bits 16..31 of w as FP32 (its bits, low half cleared)."""
    return Float32(llvm.bitcast(IRT.f32(), (Uint32(w) & Uint32(0xFFFF0000)).ir_value(loc=loc, ip=ip), loc=loc,
                                ip=ip))


@dsl_user_op
def tanh_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    """tanh.approx.f32 (one special-function tanh; max relative error ~2^-11, PTX ISA)."""
    r = llvm.inline_asm(IRT.f32(), [Float32(a).ir_value(loc=loc, ip=ip)], "tanh.approx.f32 $0, $1;", "=f,f",
                        has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Float32(r)


# ------------------------------------------------------------------------------------------- L2 hints and prefetches
@dsl_user_op
def prefetch_line_l2(address: Int64, *, loc=None, ip=None) -> None:
    """prefetch.global.L2 [address]: one cache line into L2 (the LSU path; norm_z_l2)."""
    llvm.inline_asm(None, [Int64(address).ir_value(loc=loc, ip=ip)], "prefetch.global.L2 [$0];", "l",
                    has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)


@dsl_user_op
def prefetch_l2(address: Int64, nbytes: int, *, loc=None, ip=None) -> None:
    """cp.async.bulk.prefetch.L2.global [address], nbytes (16-B aligned, multiple of 16)."""
    llvm.inline_asm(None, [Int64(address).ir_value(loc=loc, ip=ip)],
                    f"cp.async.bulk.prefetch.L2.global [$0], {nbytes};", "l",
                    has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)


@dsl_user_op
def l2_policy(kind: str, *, loc=None, ip=None) -> Int64:
    """createpolicy.fractional.L2::<kind>.b64 (fraction 1.0): a 64-bit L2 cache-eviction policy for cache_hint ops."""
    r = llvm.inline_asm(IRT.i64(), [], f"createpolicy.fractional.L2::{kind}.b64 $0, 1.0;", "=l",
                        has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Int64(r)


@dsl_user_op
def cp_async4(smem_address, address, *, loc=None, ip=None) -> None:
    """cp.async.ca.shared.global [s], [g], 4: one 4-B word global -> shared (non-bulk cp.async, generic proxy;
    completion tracked by cp.async.mbarrier.arrive / wait_group). (fused_fp8_gate_in_ahead.)"""
    llvm.inline_asm(None, [Int32(smem_address).ir_value(loc=loc, ip=ip), Int64(address).ir_value(loc=loc, ip=ip)],
                    "cp.async.ca.shared.global [$0], [$1], 4;", "r,l", has_side_effects=True, is_align_stack=False,
                    loc=loc, ip=ip)


@dsl_user_op
def l2_discard(address, *, loc=None, ip=None) -> None:
    """discard.global.L2 [a], 128: drop the 128-B L2 line at `address` without write-back; its memory contents become
    undefined. Only for dead scratch lines whose readers have all completed."""
    llvm.inline_asm(None, [Int64(address).ir_value(loc=loc, ip=ip)], "discard.global.L2 [$0], 128;",
                    "l", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)


@dsl_user_op
def l2_demote(address, *, loc=None, ip=None) -> None:
    """applypriority.global.L2::evict_normal [a], 128: the 128-B L2 line at `address` back to normal eviction priority
    (an evict_last line stays protected until an evict_normal access, this, or a discard; an evict_first or plain
    access leaves it protected). No data effect."""
    llvm.inline_asm(None, [Int64(address).ir_value(loc=loc, ip=ip)], "applypriority.global.L2::evict_normal [$0], 128;",
                    "l", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)


@dsl_user_op
def store_hint(address, words, policy, *, loc=None, ip=None) -> None:
    """st.global.L2::cache_hint.v{2,4}.b32: an 8/16-B vector store with an L2 eviction policy (one word: the 4-B
    scalar form, the FP8 conv's vec-4 code store)."""
    n = len(words)
    regs = ", ".join(f"${i + 1}" for i in range(n))
    form = f"st.global.L2::cache_hint.v{n}.b32 [$0], {{{regs}}}, ${n + 1};" if n > 1 else \
        "st.global.L2::cache_hint.b32 [$0], $1, $2;"
    llvm.inline_asm(None, [Int64(address).ir_value(loc=loc, ip=ip)] + [Uint32(w).ir_value(loc=loc, ip=ip)
                                                                        for w in words]
                    + [Int64(policy).ir_value(loc=loc, ip=ip)],
                    form, "l," + ",".join("r" * n) + ",l",
                    has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)


# -------------------------------------------------------------------------------------------------------- gate math
# Gate math with fixed roundings: exp(v) as `mul.f32 v, log2e; ex2.approx.f32`, 1/x as div.full.f32, and the
# softplus's log(1 + e) as a compensated log1p(e): the libdevice __nv_logf polynomial on s = 1 + e with the rounding
# residual of s included in its linear term (below). CuTe's math library has no ops with exactly these roundings. The
# conv spells the whole sequence out (log_alpha_of / sigmoid_of and their BF16-word forms). The fused kernel computes
# the log1p with log1p_of and builds the rest of log_alpha and beta from one-instruction ops (ex2_approx, div_full)
# inside CuTe expressions (gdp_stages.gate_log_alpha / gate_beta). Both gate paths use the same sequence, so their
# gates round identically: the package's gate-prep and contract tests check log_alpha / beta bit for bit.
#
# log1p(e): rounding s = 1 + e to FP32 loses up to 2^-24 / log1p(e) relative (everything once e < 2^-25, where s = 1).
# For e < 1 the residual c = e - (s - 1) is exact (s - 1 is exact, then Sterbenz; _LOG1P_PRE), and log1p(e) =
# log(s) + log(1 + c / s) is approximated by log(s) + c (|c| <= 2^-24, s <= 2). For e >= 1, c is dropped (<= 2^-24 /
# log(2) relative). __nv_logf writes s = 2^k (1 + u), log(s) = k ln2 + (u + u^2 P(u)); c joins the u term: u + c is
# formed alongside the polynomial and its last FMA adds it (_LOG_POLY), so the residual adds no op to the dependent
# chain (while k = 0, i.e. s < 4/3, u + c is e exactly). The two final FMAs must not flush denormals: a denormal e then
# gives log1p(e) = e. For every FP32 e the softplus reaches (0 to 2^29) the result is within 2 ulp of the correctly
# rounded log1p (relative error <= 1.32e-7). Four FP32 ops besides the log, no MUFU, no branch.
_LOG1P_PRE = ("sub.rn.f32 d, s, 0f3F800000; sub.rn.f32 c, e, d; setp.lt.f32 p7, e, 0f3F800000; "
              "selp.f32 c, c, 0f00000000, p7; ")
# __nv_logf's polynomial on u, with the log1p residual c folded into its u term; k: the exponent as FP32
_LOG_POLY = (
    "fma.rn.ftz.f32 p, 0fBE055027, u, 0f3E1039F6; fma.rn.ftz.f32 p, p, u, 0fBDF8CDCC; "
    "fma.rn.ftz.f32 p, p, u, 0f3E0F2955; fma.rn.ftz.f32 p, p, u, 0fBE2AD8B9; fma.rn.ftz.f32 p, p, u, 0f3E4CED0B; "
    "fma.rn.ftz.f32 p, p, u, 0fBE7FFF22; fma.rn.ftz.f32 p, p, u, 0f3EAAAA78; fma.rn.ftz.f32 p, p, u, 0fBF000000; "
    "mul.rn.f32 p, u, p; add.rn.f32 d, u, c; fma.rn.f32 p, p, u, d; fma.rn.f32 lg, k, 0f3F317218, p; ")
# log(s) + c for any FP32 s (after _LOG1P_PRE): denormal s scaled by 2^23, inf / NaN / negative s via the last select
_LOGF = (
    "setp.lt.f32 p2, s, 0f00800000; mul.rn.f32 t, s, 0f4B000000; selp.f32 s, t, s, p2; "
    "selp.f32 k, 0fC1B80000, 0f00000000, p2; add.s32 i, s, -1059760811; and.b32 i, i, -8388608; sub.s32 u, s, i; "
    "cvt.rn.f32.s32 t, i; fma.rn.ftz.f32 k, t, 0f34000000, k; add.rn.f32 u, u, 0fBF800000; " + _LOG_POLY +
    "setp.lt.u32 p3, s, 2139095040; fma.rn.ftz.f32 t, s, 0f7F800000, 0f7F800000; selp.f32 lg, lg, t, p3; ")


def f32_imm(value):
    """A PTX FP32 immediate (0fXXXXXXXX) of `value` rounded to FP32."""
    import struct
    return "0f%08X" % struct.unpack(">I", struct.pack(">f", float(value)))[0]


@dsl_user_op
def log_alpha_of(a: Float32, dt_bias: Float32, a_log: Float32, clamp=None, *, loc=None, ip=None) -> Float32:
    """-exp(A_log) * softplus(a + dt_bias), softplus(z) = z if z > 20 else log1p(exp(min(z, 20))) (log1p as
    _LOG1P_PRE / _LOGF); clamp (a compile-time float c > 0, or None): then max(., -c) in FP32
    (gdp_conv_replay's g_clamp; one max.f32)."""
    r = llvm.inline_asm(
        IRT.f32(),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(dt_bias).ir_value(loc=loc, ip=ip),
         Float32(a_log).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 z, m, e, s, t, k, i, u, p, lg, sp, d, c; .reg .pred p2, p3, p5, p6, p7; "
        "add.rn.f32 z, $1, $2; min.f32 m, z, 0f41A00000; mul.rn.f32 m, m, 0f3FB8AA3B; ex2.approx.f32 e, m; "
        "add.rn.f32 s, e, 0f3F800000; " + _LOG1P_PRE + _LOGF +
        "setp.gt.f32 p5, z, 0f41A00000; setp.eq.f32 p6, s, 0f00000000; selp.f32 lg, 0fFF800000, lg, p6; "
        "selp.f32 sp, z, lg, p5; mul.rn.f32 e, $3, 0f3FB8AA3B; ex2.approx.f32 e, e; sub.rn.f32 e, 0f00000000, e; "
        + ("mul.rn.f32 $0, e, sp; }" if clamp is None
           else f"mul.rn.f32 e, e, sp; max.f32 $0, e, {f32_imm(-clamp)}; }}"),
        "=f,f,f,f", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Float32(r)


@dsl_user_op
def log1p_of(e: Float32, *, loc=None, ip=None) -> Float32:
    """log1p(e) for the softplus's e = exp(min(z, 20)) in [0, 2^29] (the fused gate): s = 1 + e, _LOG1P_PRE, then
    _LOGF without its branches for s outside [1, 2^29] (denormal, inf / NaN / negative s), which no such e reaches
    (a NaN z gives min(z, 20) = 20). Bit-identical to log_alpha_of's softplus below its threshold."""
    r = llvm.inline_asm(
        IRT.f32(), [Float32(e).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 e, s, d, c, i, u, t, k, p, lg; .reg .pred p7; mov.b32 e, $1; add.rn.f32 s, e, 0f3F800000; "
        + _LOG1P_PRE +
        "add.s32 i, s, -1059760811; and.b32 i, i, -8388608; sub.s32 u, s, i; cvt.rn.f32.s32 t, i; "
        "mul.rn.f32 k, t, 0f34000000; add.rn.f32 u, u, 0fBF800000; " + _LOG_POLY + "mov.b32 $0, lg; }",
        "=f,f", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Float32(r)


@dsl_user_op
def sigmoid_of(b: Float32, *, loc=None, ip=None) -> Float32:
    """1 / (1 + exp(-b))."""
    r = llvm.inline_asm(
        IRT.f32(), [Float32(b).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 t, o; sub.rn.f32 t, 0f00000000, $1; mul.rn.f32 t, t, 0f3FB8AA3B; ex2.approx.f32 t, t; "
        "add.rn.f32 t, t, 0f3F800000; mov.b32 o, 0f3F800000; div.full.f32 $0, o, t; }",
        "=f,f", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Float32(r)


# _LOGF with typed f32 / b32 registers (the BF16-word forms keep the BF16 halves in .b16 registers)
_LOGF_TYPED = (
    "setp.lt.f32 p2, s, 0f00800000; mul.rn.f32 t, s, 0f4B000000; selp.f32 s, t, s, p2; "
    "selp.f32 k, 0fC1B80000, 0f00000000, p2; mov.b32 si, s; add.s32 i, si, -1059760811; and.b32 i, i, -8388608; "
    "sub.s32 ui, si, i; cvt.rn.f32.s32 t, i; fma.rn.ftz.f32 k, t, 0f34000000, k; mov.b32 u, ui; "
    "add.rn.f32 u, u, 0fBF800000; " + _LOG_POLY +
    "setp.lt.u32 p3, si, 2139095040; fma.rn.ftz.f32 t, s, 0f7F800000, 0f7F800000; selp.f32 lg, lg, t, p3; ")


@dsl_user_op
def log_alpha_bf16_half(word: Uint32, half: int, dt_bias: Uint32, a_log: Uint32, clamp=None, *, loc=None,
                        ip=None) -> Uint32:
    """log_alpha_of on half `half` of a BF16x2 word, FP32 dt_bias / A_log given as bits; returns the FP32 bits.
    clamp: as log_alpha_of's."""
    r = llvm.inline_asm(
        IRT.i32(),
        [Uint32(word).ir_value(loc=loc, ip=ip), Uint32(dt_bias).ir_value(loc=loc, ip=ip),
         Uint32(a_log).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h0, h1; .reg .f32 z, m, e, s, t, k, u, p, lg, sp, d, c; .reg .b32 i, si, ui; "
        ".reg .pred p2, p3, p5, p6, p7; mov.b32 {h0, h1}, $1; "
        f"cvt.f32.bf16 z, h{half}; " +
        "add.rn.f32 z, z, $2; min.f32 m, z, 0f41A00000; mul.rn.f32 m, m, 0f3FB8AA3B; ex2.approx.f32 e, m; "
        "add.rn.f32 s, e, 0f3F800000; " + _LOG1P_PRE + _LOGF_TYPED +
        "setp.gt.f32 p5, z, 0f41A00000; setp.eq.f32 p6, s, 0f00000000; selp.f32 lg, 0fFF800000, lg, p6; "
        "selp.f32 sp, z, lg, p5; mul.rn.f32 e, $3, 0f3FB8AA3B; ex2.approx.f32 e, e; sub.rn.f32 e, 0f00000000, e; "
        "mul.rn.f32 e, e, sp; " + ("" if clamp is None else f"max.f32 e, e, {f32_imm(-clamp)}; ") + "mov.b32 $0, e; }",
        "=r,r,r,r", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Uint32(r)


@dsl_user_op
def sigmoid_bf16_half(word: Uint32, half: int, *, loc=None, ip=None) -> Uint32:
    """sigmoid_of on half `half` of a BF16x2 word; returns the FP32 bits."""
    r = llvm.inline_asm(
        IRT.i32(), [Uint32(word).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h0, h1; .reg .f32 t, o; mov.b32 {h0, h1}, $1; "
        f"cvt.f32.bf16 t, h{half}; " +
        "sub.rn.f32 t, 0f00000000, t; mul.rn.f32 t, t, 0f3FB8AA3B; ex2.approx.f32 t, t; "
        "add.rn.f32 t, t, 0f3F800000; mov.f32 o, 0f3F800000; div.full.f32 t, o, t; mov.b32 $0, t; }",
        "=r,r", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip)
    return Uint32(r)


@dsl_user_op
def ex2_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    """ex2.approx.f32 without .ftz (cute.math.exp2(fastmath=True) adds .ftz)."""
    return Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.ex2.approx.f32", [Float32(x)], loc, ip))


@dsl_user_op
def rcp_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    """rcp.approx.ftz.f32 (one special-function reciprocal; max error 1 ulp; a subnormal result flushes to +0)."""
    return Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.rcp.approx.ftz.f", [Float32(x)], loc, ip))


@dsl_user_op
def div_full(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """div.full.f32 (FP32 `/` lowers to div.rn)."""
    return Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.div.full", [Float32(a), Float32(b)], loc, ip))


@dsl_user_op
def tid_x_opaque(*, loc=None, ip=None) -> Int32:
    """%tid.x read through side-effecting inline asm, so every call is a fresh read. A plain %tid.x is loop-invariant,
    so LLVM hoists it, and the lane address math built on it, out of the persistent item loop; those values then stay
    live across the whole loop and push the kernel past its register budget into spills. Re-reading it per item keeps
    that math inside the loop. LLVM no longer knows the result is small and non-negative, so callers mask it (& 255)."""
    return Int32(llvm.inline_asm(IRT.i32(), [], "mov.u32 $0, %tid.x;", "=r",
        has_side_effects=True, is_align_stack=False, loc=loc, ip=ip))


@dsl_user_op
def opaque(x: Int32, *, loc=None, ip=None) -> Int32:
    """x passed through a side-effecting mov, so LLVM cannot see where it came from. For a loop such as
    `range(3, opaque(sel(flush, 6, 3)), unroll=1)`, LLVM would otherwise know the trip count is 0 or 3 and unroll the
    body (or if-convert it into straight-line predicated code), duplicating it and making the common zero-trip path
    step through the flush-only work. With the count opaque the loop stays rolled behind a single branch."""
    return Int32(llvm.inline_asm(IRT.i32(), [Int32(x).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,r",
        has_side_effects=True, is_align_stack=False, loc=loc, ip=ip))


@dsl_user_op
def lds_volatile(address: Int32, *, loc=None, ip=None) -> Int32:
    """ld.volatile.shared.u32 of the 32-bit SMEM address `address`, in side-effecting inline asm: neither LLVM nor ptxas
    merges two of these reads or keeps one's result live in place of the next (fp8_phase_remat "lds": a known-zero
    word that keeps a re-derived mbarrier parity from being shared across the item)."""
    return Int32(llvm.inline_asm(IRT.i32(), [Int32(address).ir_value(loc=loc, ip=ip)], "ld.volatile.shared.u32 $0, [$1];",
        "=r,r", has_side_effects=True, is_align_stack=False, loc=loc, ip=ip))


@dsl_user_op
def mbar_wait_bit(mbar_address: Int32, word: Int32, bit: int, flip: int = 0, zero_address=None, *, loc=None,
                  ip=None) -> None:
    """Wait for the parity ((word >> bit) & 1) ^ flip of the mbarrier at the 32-bit SMEM address `mbar_address`:
    mbarrier.try_wait.parity.shared::cta.b64 in a retry loop, with the parity bit extracted inside the same asm block
    (fp8_phase_remat "asm" / "asmz"). zero_address (form "asmz"): a known-zero SMEM word XORed into `word` by an
    ld.volatile.shared inside the block, so ptxas cannot share the parity with another wait's. Same semantics as
    cute.arch.mbarrier_wait (acquire, CTA scope), without its suspend-time hint."""
    pre = ""
    args = [Int32(mbar_address).ir_value(loc=loc, ip=ip), Int32(word).ir_value(loc=loc, ip=ip)]
    cons = "r,r"
    if zero_address is not None:
        pre = "ld.volatile.shared.u32 z, [$2];\n\txor.b32 b, $1, z;\n\t"
        src = "b"
        args.append(Int32(zero_address).ir_value(loc=loc, ip=ip))
        cons += ",r"
    else:
        src = "$1"
    body = ("{\n\t.reg .pred p;\n\t.reg .b32 b, z;\n\t" + pre
            + f"shr.u32 b, {src}, {bit};\n\tand.b32 b, b, 1;\n\t"
            + (f"xor.b32 b, b, {flip};\n\t" if flip else "")
            + "W:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [$0], b;\n\t@!p bra W;\n\t}")
    llvm.inline_asm(None, args, body, cons, has_side_effects=True, is_align_stack=False, loc=loc, ip=ip)


@dsl_user_op
def named_barrier_sync(barrier_id: int, count: int, *, loc=None, ip=None) -> None:
    """barrier.cta.sync barrier_id, count without .aligned (the roles reach it from different instructions)."""
    nvvm.barrier_cta_sync(Int32(barrier_id).ir_value(loc=loc, ip=ip),
                          thread_count=Int32(count).ir_value(loc=loc, ip=ip), aligned=False, loc=loc, ip=ip)


@dsl_user_op
def named_barrier_arrive(barrier_id: int, count: int, *, loc=None, ip=None) -> None:
    """barrier.cta.arrive barrier_id, count without .aligned (non-blocking; release)."""
    nvvm.barrier_cta_arrive(Int32(barrier_id).ir_value(loc=loc, ip=ip),
                            thread_count=Int32(count).ir_value(loc=loc, ip=ip), aligned=False, loc=loc, ip=ip)


@dsl_user_op
def ld_u32_if(address, offset: int, live, *, loc=None, ip=None) -> Int32:
    """The 32-bit word at global address `address` + `offset` (a compile-time byte offset) if `live`, else 0: one
    predicated ld.global.b32 (setp, mov 0, @p ld). The path-order builds' hist_len loads for a capacity past the
    run-time B: the address is the chunk base plus an immediate, with no clamp or 64-bit address per chunk."""
    body = ("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $2, 0;\n\tmov.b32 $0, 0;\n\t"
            f"@p ld.global.b32 $0, [$1+{int(offset)}];\n\t}}")
    return Int32(llvm.inline_asm(IRT.i32(), [Int64(address).ir_value(loc=loc, ip=ip),
                                             Int32(live).ir_value(loc=loc, ip=ip)],
                                 body, "=r,l,r", has_side_effects=False, is_align_stack=False, loc=loc, ip=ip))


@dsl_user_op
def load_hint(address, n: int, policy, *, loc=None, ip=None):
    """ld.global.L2::cache_hint.v{n}.b32 (nvvm.load_ext with an L2 cache hint): an 8/16-B vector load with an L2
    eviction policy (CuTe's autovec copy has no cache-hint form); returns n Uint32. A real load of a global pointer, so
    LLVM keeps it ordered with stores that may alias it (the conv-state tap rows are overwritten in the same kernel when
    R_c == T + 2)."""
    pointer = llvm.inttoptr(llvm.PointerType.get(1), Int64(address).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    words = nvvm.load_ext(ir.VectorType.get([n], IRT.i32(), loc=loc), pointer,
                          l2_cache_hint=Int64(policy).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    return [Uint32(vector.extract(words, [], [i], loc=loc, ip=ip)) for i in range(n)]


# ------------------------------------------------------------------------------------------------ tcgen05 kind::f8f6f4
@dsl_user_op
def umma_ss_f8(d_tmem, a_desc, b_desc, idesc, accumulate, *, loc=None, ip=None) -> None:
    """tcgen05.mma.cta_group::1.kind::f8f6f4 with A and B from SMEM descriptors (the FP8 path's R = S [K; Q]^T; the
    FlashInfer helper U.umma_ss is kind::f16 only). idesc: an f8f6f4 instruction descriptor (f8_idesc). One K32 slice
    per instruction: K-major SW128 8-bit operands advance +32 B (+2 in the descriptor's start field) per slice. Keep
    the kind and the idesc together: a kind::f16 MMA on FP8 bytes is silent garbage."""
    import cutlass.cute as cute
    from ._umma import U
    with cute.arch.elect_one():
        nvvm.tcgen05_mma(nvvm.Tcgen05MMAKind.F8F6F4, U._CTA1, U._tmem_ptr(d_tmem, loc=loc, ip=ip),
                         Uint64(a_desc).ir_value(loc=loc, ip=ip), Uint64(b_desc).ir_value(loc=loc, ip=ip),
                         Int32(idesc).ir_value(loc=loc, ip=ip), Boolean(accumulate).ir_value(loc=loc, ip=ip),
                         loc=loc, ip=ip)


def f8_idesc(m: int, n: int, a_mn_major: bool = False, b_mn_major: bool = False):
    """kind::f8f6f4 instruction descriptor for E4M3 x E4M3 -> FP32 (format code E4M3 = 0 in A [7, 10) / B [10, 13)):
    bit-identical to the kind::f16 descriptor of the same shape; only the MMA's kind differs."""
    from ._umma import U
    return U.f16_idesc(m, n, a_mn_major=a_mn_major, b_mn_major=b_mn_major)


@dsl_user_op
def mul_f16x2(word: Uint32, factor: float, *, loc=None, ip=None) -> Uint32:
    """Both FP16 halves of `word` times the compile-time FP16 constant `factor` (mul.rn.f16x2, one HMUL2). Exact when
    factor is a power of two and the products are FP16 numbers (the FP8 fold's Kt = code x 2^-8)."""
    vec = ir.VectorType.get([2], ir.F16Type.get(), loc=loc)
    a = llvm.bitcast(vec, Uint32(word).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    c = arith.constant(vec, ir.DenseElementsAttr.get_splat(vec, ir.FloatAttr.get(ir.F16Type.get(), float(factor))),
                       loc=loc, ip=ip)
    return Uint32(llvm.bitcast(IRT.i32(), arith.mulf(a, c, loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def mul_f16x2_vv(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    """Halfwise product of two f16x2 words (mul.rn.f16x2, one HMUL2). the FP8 fold's D = fl16(c16 u)."""
    vec = ir.VectorType.get([2], ir.F16Type.get(), loc=loc)
    x = llvm.bitcast(vec, Uint32(a).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    y = llvm.bitcast(vec, Uint32(b).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    return Uint32(llvm.bitcast(IRT.i32(), arith.mulf(x, y, loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def layout_pad(n: int, *, loc=None, ip=None) -> None:
    """Bench-only code-placement knob (the cp_layout_pad diagnostic): n executed
    no-op instructions (bar.warp.sync -1, all lanes converged) at the call site, so every later SASS instruction moves
    by 16 n bytes. Timing a candidate and its reference at several placements (a paired benchmark's placement option) separates
    a real effect from an instruction-placement (i-cache / fetch alignment) effect. n = 0 emits nothing."""
    if n:
        llvm.inline_asm(None, [], "\n".join(["bar.warp.sync -1;"] * n), "", has_side_effects=True,
                        is_align_stack=False, loc=loc, ip=ip)
