# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100/SM103 2-CTA fused dense MLP kernels for multi-head latent MoE layers.

Provides precision-agnostic (NVFP4 & MXFP8, HP4 & HP8), deterministic
Blackwell ``tcgen05.mma.cta_group::2.kind::f16`` kernels for ``dense.shared``
and ``dense.specific``:

1. ``FusedGateUpSwiGLU7Sm103`` / ``MultiModGateUpSwiGLU7Sm103``:
   Fuses ``up = x @ w_up.T`` (``[M, 6144] x [6144, 4096]``) and in-register FP32
   ``tanh.approx.f32`` ``SwiGLU7(up)`` directly into ``act`` (``[M, 2048]``) with
   zero weight repacking (CTA 0 loads Gate tiles ``0..15``, CTA 1 loads Up tiles
   ``16..31`` into the same 256-col TMEM accumulator), eliminating the ``up`` HBM
   buffer and separate activation launch.

2. ``FusedDownAddSm103`` / ``MultiModDownAddSm103``:
   Computes ``out = x @ w_down.T`` (``[M, 2048] x [2048, 6144]``) with optional
   bit-exact BF16 residual add (``out = residual + x @ w_down.T``, supporting
   coherent in-place ``out is residual`` so ``specific`` adds directly into ``shared``).

3. ``add_two``:
   256-bit streaming BF16 binary add ``a + b`` matching ``torch.add`` bitwise.
"""

from __future__ import annotations

import logging  # noqa: I001
import math
import struct
from functools import cache
from time import perf_counter

import cutlass
import cutlass.cute as cute  # noqa: PLR0402
from cutlass.cute.nvgpu import cpasync, tcgen05
import cuda.bindings.driver as cuda
from cutlass import Float32, Int32, Int64, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from ._primitives import (
    _bar_address,
    _descriptor,
    _done,
    _notify,
    _take,
    _transfer,
    _asm,
    ld_shared_u32,
    shared_address,
    tcgen05_fence_after,
    tcgen05_fence_before,
)

_LOG = logging.getLogger(__name__)

_THREADS_V8 = 256
_THREADS_V16 = 128
# Below this local row count, Video does not saturate all SM103 waves, so running
# tiny Audio/Text runs concurrently on a side stream hides Rank-(W-1) launch tail.
_AUX_STREAM_MAX_ROWS = 12000


def _validate_swiglu7_params(alpha: float, limit: float) -> tuple[float, float]:
    """Validate SwiGLU7 scalar parameters as finite FP32 and return ``(0.5 * alpha, +limit)``."""
    a = float(alpha)
    lim = float(limit)
    if not math.isfinite(a) or a <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {alpha}")
    if not math.isfinite(lim) or lim < 0.0:
        raise ValueError(f"limit must be finite and >= 0, got {limit}")
    try:
        a_f32 = struct.unpack("<f", struct.pack("<f", a))[0]
        ha = struct.unpack("<f", struct.pack("<f", 0.5 * a_f32))[0]
        lim_f32 = struct.unpack("<f", struct.pack("<f", lim if lim > 0.0 else 0.0))[0]
    except OverflowError as exc:
        raise ValueError(
            f"alpha/limit overflow FP32: alpha={alpha}, limit={limit}"
        ) from exc
    if not math.isfinite(a_f32) or a_f32 <= 0.0 or not math.isfinite(ha) or ha <= 0.0:
        raise ValueError(
            f"alpha and 0.5 * alpha must be positive finite FP32, got {alpha}"
        )
    if not math.isfinite(lim_f32) or lim_f32 < 0.0 or (lim > 0.0 and lim_f32 == 0.0):
        raise ValueError(
            f"limit must be representable non-negative FP32 without underflow to 0, got {limit}"
        )
    return ha, (lim_f32 if lim_f32 > 0.0 else 0.0)


@dsl_user_op
def _ld_v4_noalloc(ptr, *, loc=None, ip=None):
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 4),
        [ptr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _st_v4_noalloc(ptr, words, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [ptr.ir_value(loc=loc, ip=ip)] + [w.ir_value(loc=loc, ip=ip) for w in words],
        "st.global.L1::no_allocate.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_v8_noalloc(ptr, *, loc=None, ip=None):
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 8),
        [ptr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _st_v8_noalloc(ptr, words, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [ptr.ir_value(loc=loc, ip=ip)] + [w.ir_value(loc=loc, ip=ip) for w in words],
        "st.global.L1::no_allocate.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l,r,r,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _swiglu7_vec_tanh(g_words, u_words, half_alpha, limit, *, loc=None, ip=None):
    """Apply native in-register tanh.approx.f32 SwiGLU7 to 2*N BF16 pairs."""
    n_words = len(g_words)
    n_elems = 2 * n_words
    ha_arg = 3 * n_words
    lim_arg = ha_arg + 1
    code = [
        f"{{ .reg .f32 g<{n_elems}>, u<{n_elems}>, t<{n_elems}>, hi, one, half, halpha, aa, ab;",
        ".reg .b64 gx2, ux2, ax2, sx2, px2, onepair, halfpair, halphapair;",
        f"mov.f32 halpha, ${ha_arg}; mov.f32 hi, ${lim_arg};",
        "mov.f32 one, 0f3f800000; mov.f32 half, 0f3f000000;",
        "mov.b64 onepair, {one, one}; mov.b64 halfpair, {half, half};",
        "mov.b64 halphapair, {halpha, halpha};",
    ]
    for i in range(n_words):
        gw = n_words + i
        uw = 2 * n_words + i
        code.append(
            f"shl.b32 g{2 * i}, ${gw}, 16; and.b32 g{2 * i + 1}, ${gw}, 0xffff0000; "
            f"min.NaN.f32 g{2 * i}, g{2 * i}, hi; min.NaN.f32 g{2 * i + 1}, g{2 * i + 1}, hi; "
            f"mov.b64 gx2, {{g{2 * i}, g{2 * i + 1}}}; "
            f"mul.rn.f32x2 ax2, gx2, halphapair; "
            f"mov.b64 {{aa, ab}}, ax2; "
            f"tanh.approx.f32 t{2 * i}, aa; tanh.approx.f32 t{2 * i + 1}, ab; "
            f"shl.b32 u{2 * i}, ${uw}, 16; and.b32 u{2 * i + 1}, ${uw}, 0xffff0000; "
            f"min.NaN.xorsign.abs.f32 u{2 * i}, u{2 * i}, hi; min.NaN.xorsign.abs.f32 u{2 * i + 1}, u{2 * i + 1}, hi; "
            f"mov.b64 ux2, {{u{2 * i}, u{2 * i + 1}}}; "
            f"add.rn.f32x2 ux2, ux2, onepair; "
            f"mov.b64 {{u{2 * i}, u{2 * i + 1}}}, ux2;"
        )
    for i in range(n_words):
        code.append(
            f"mov.b64 ax2, {{t{2 * i}, t{2 * i + 1}}}; "
            f"fma.rn.f32x2 sx2, ax2, halfpair, halfpair; "
            f"mov.b64 gx2, {{g{2 * i}, g{2 * i + 1}}}; "
            f"mul.rn.f32x2 px2, gx2, sx2; "
            f"mov.b64 ux2, {{u{2 * i}, u{2 * i + 1}}}; "
            f"mul.rn.f32x2 ux2, px2, ux2; "
            f"mov.b64 {{aa, ab}}, ux2; "
            f"cvt.rn.bf16x2.f32 ${i}, ab, aa;"
        )
    code.append("}")
    ty = T.i32()
    constraints = (
        ",".join(["=&r"] * n_words) + "," + ",".join(["r"] * (2 * n_words)) + ",f,f"
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * n_words),
        [w.ir_value(loc=loc, ip=ip) for w in (*g_words, *u_words)]
        + [half_alpha.ir_value(loc=loc, ip=ip), limit.ir_value(loc=loc, ip=ip)],
        " ".join(code),
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip))
        for i in range(n_words)
    )


class FastSwiGLU7:
    """Streaming vectorized tanh.approx.f32 SwiGLU7 for contiguous halves [rows, 2*F], F=2048."""

    def __init__(self, half_dim: int = 2048, vec_bf16: int = 16):
        if vec_bf16 not in (8, 16):
            raise ValueError("vec_bf16 must be 8 or 16")
        self.vec_bf16 = vec_bf16
        self.threads = _THREADS_V8 if vec_bf16 == 8 else _THREADS_V16
        if half_dim <= 0 or half_dim % (self.threads * vec_bf16) != 0:
            raise ValueError(
                f"Expected half_dim divisible by {self.threads * vec_bf16}, got {half_dim}"
            )
        self.half_dim = half_dim
        self.tiles_per_row = half_dim // (self.threads * vec_bf16)

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mOut: cute.Tensor,
        half_alpha: cutlass.Float32,
        limit: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        rows = cutlass.Int32(cute.size(mOut) // (self.half_dim // 2))
        self.kernel(mX, mOut, half_alpha, limit).launch(
            grid=[rows, self.tiles_per_row, 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mOut: cute.Tensor,
        half_alpha: cutlass.Float32,
        limit: cutlass.Float32,
    ):
        row, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        row64 = cutlass.Int64(row)
        elem_bytes = 2 * self.vec_bf16
        col_bytes = cutlass.Int64(tile * self.threads + tid) * elem_bytes
        half_bytes = cutlass.Int64(self.half_dim) * 2

        x_base = cutlass.Int64(mX.iterator.toint())
        out_base = cutlass.Int64(mOut.iterator.toint())

        g_ptr = x_base + row64 * (2 * half_bytes) + col_bytes
        u_ptr = g_ptr + half_bytes
        o_ptr = out_base + row64 * half_bytes + col_bytes

        if cutlass.const_expr(self.vec_bf16 == 8):
            g_words = _ld_v4_noalloc(g_ptr)
            u_words = _ld_v4_noalloc(u_ptr)
            o_words = _swiglu7_vec_tanh(g_words, u_words, half_alpha, limit)
            _st_v4_noalloc(o_ptr, o_words)
        else:
            g_words = _ld_v8_noalloc(g_ptr)
            u_words = _ld_v8_noalloc(u_ptr)
            o_words = _swiglu7_vec_tanh(g_words, u_words, half_alpha, limit)
            _st_v8_noalloc(o_ptr, o_words)


@cache
def _compile_swiglu7(arch: tuple[int, int], half_dim: int, vec_bf16: int = 16):
    align = 32 if vec_bf16 == 16 else 16
    div = 8 if vec_bf16 == 16 else 4

    def i32_tensor(sym):
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (sym,), assumed_align=align
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        FastSwiGLU7(half_dim, vec_bf16),
        i32_tensor(cute.sym_int64(divisibility=div)),
        i32_tensor(cute.sym_int64(divisibility=div)),
        cutlass.Float32(0.851),
        cutlass.Float32(7.0),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fast_swiglu7 half=%s vec=%s sm%s%s %.3f s",
        half_dim,
        vec_bf16,
        *arch,
        perf_counter() - start,
    )
    return fn


def fast_swiglu7(
    x: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
    vec_bf16: int = 16,
) -> torch.Tensor:
    """Deterministic SM100/SM103 native tanh.approx.f32 replacement for SwiGLU7."""
    half_alpha, lim = _validate_swiglu7_params(alpha, limit)
    if not x.is_cuda or x.device.index != torch.cuda.current_device():
        raise ValueError("Expected input on the current CUDA device")
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise ValueError("Expected a 16-byte aligned contiguous BF16 tensor")
    if vec_bf16 == 16 and x.data_ptr() % 32:
        vec_bf16 = 8
    if x.ndim < 2 or x.shape[-1] % 2 != 0:
        raise ValueError(
            f"Expected >=2D tensor with even last dim, got {tuple(x.shape)}"
        )
    half = x.shape[-1] // 2
    if half % 2048 != 0:
        raise ValueError(f"Expected half dim divisible by 2048, got {half}")
    arch = torch.cuda.get_device_capability(x.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    out = torch.empty((*x.shape[:-1], half), dtype=x.dtype, device=x.device)
    if out.numel() == 0:
        return out
    _compile_swiglu7(arch, half, vec_bf16)(
        x.view(torch.int32).view(-1),
        out.view(torch.int32).view(-1),
        half_alpha,
        lim,
    )
    return out


# Tile geometry: 2-CTA cluster computes 256x256x64 (128 rows/CTA, 128 B-cols/CTA, K=64 BF16 = 128 B).
_M_CTA = 128
_M_PAIR = 256
_N_CTA = 128
_N_PAIR = 256
_K_TILE = 64
_K_BYTES = _K_TILE * 2  # 128 bytes (exact SW128 swizzle atom)
_A_BYTES = _M_CTA * _K_BYTES  # 16,384 bytes
_B_BYTES = _N_CTA * _K_BYTES  # 16,384 bytes
_STAGE_BYTES = _A_BYTES + _B_BYTES  # 32,768 bytes
_ACC_SLOTS = 2  # 2 * 256 = 512 TMEM columns (full double-buffered epilogue overlap)
_META_SLOTS = 16  # Ring depth >> max TMA-to-epilogue lead (<= 3 tiles)
_SMEM_CAPACITY = 227 * 1024
_SW128_DESC = (2 << 61) | (1 << 46) | (64 << 32)
# tcgen05.mma.cta_group::2.kind::f16: D=F32 (1<<4), A=BF16 (1<<7), B=BF16 (1<<10), N=256, M=256.
_BF16_IDESC = (
    (1 << 4) | (1 << 7) | (1 << 10) | ((_N_PAIR // 8) << 17) | ((_M_PAIR // 16) << 24)
)
_EVICT_NORMAL = 0x1000000000000000
_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000

_TMA_WARP = 4
_MMA_WARP = 5
_THREADS = 192  # Warps 0..3: epilogue warpgroup (128 threads); Warp 4: TMA; Warp 5: MMA

_DEFAULT_COUNTERS: dict[int, torch.Tensor] = {}


def make_counter(device: torch.device | int | None = None) -> torch.Tensor:
    """Allocate a private 8-byte self-resetting atomic work-queue counter."""
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return torch.zeros(2, dtype=torch.int32, device=device)


def _resolve_counter(
    device: torch.device, counter: torch.Tensor | None
) -> torch.Tensor:
    if counter is not None:
        if (
            counter.device != device
            or counter.dtype != torch.int32
            or counter.shape != (2,)
            or not counter.is_contiguous()
            or counter.data_ptr() % 8
        ):
            raise ValueError(
                "Expected contiguous 8-byte aligned int32[2] counter on the same device"
            )
        return counter
    idx = device.index
    buf = _DEFAULT_COUNTERS.get(idx)
    if buf is None:
        buf = make_counter(device)
        _DEFAULT_COUNTERS[idx] = buf
    return buf


@cute.jit
def _wait_relaxed(bar, phase):
    """Relaxed cluster mbarrier wait avoiding CCTL.IVALL in the K-loop."""
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _wait_meta(bar, phase):
    """Acquire cluster mbarrier wait for per-tile queue metadata."""
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@dsl_user_op
def _st_dsmem_s32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.shared::cluster.s32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _take_acq_rel(ptr, count, *, loc=None, ip=None):
    """GPU-scoped acquire-release atomic add ordering prior queue claims before counter reset."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptr.ir_value(loc=loc, ip=ip), count.ir_value(loc=loc, ip=ip)],
            "atom.global.acq_rel.gpu.add.s32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _reset_counter(ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [ptr.ir_value(loc=loc, ip=ip)],
        "st.release.gpu.global.u64 [$0], 0;",
        "l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_bf16(acc, a_desc, b_desc, accumulate, *, loc=None, ip=None):
    _asm(
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; "
        "tcgen05.mma.cta_group::2.kind::f16 [$0], $1, $2, $4, p; }",
        "r,l,l,r,r",
        acc,
        a_desc,
        b_desc,
        Int32(accumulate),
        Int32(_BF16_IDESC),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _read_16rows(addr, *, loc=None, ip=None):
    """Read 32x64 FP32 TMEM tile via 16x32bx2 (2 coalesced rows x 32 cols per lane)."""
    ty = T.f32()
    code = []
    for part in range(4):
        regs = ",".join("$" + str(16 * part + j) for j in range(16))
        base = 64 + part // 2
        code.append(
            f"tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {{{regs}}}, [${base}+{32 * (part % 2)}], 16;"
        )
    code.append("tcgen05.wait::ld.sync.aligned;")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 64),
        [v.ir_value(loc=loc, ip=ip) for v in (addr, addr + (16 << 16))],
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
def _read_16rows_gate_up(addr, *, loc=None, ip=None):
    """Read paired Gate (col+0..31) and Up (col+128..159) 32x32 FP32 TMEM tiles via 16x32bx2.

    Returns 64 FP32 values: [g_row0(16), u_row0(16), g_row1(16), u_row1(16)].
    """
    ty = T.f32()
    code = [
        "tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {"
        + ",".join(f"${j}" for j in range(16))
        + "}, [$64], 16;",
        "tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {"
        + ",".join(f"${16 + j}" for j in range(16))
        + "}, [$64+128], 16;",
        "tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {"
        + ",".join(f"${32 + j}" for j in range(16))
        + "}, [$65], 16;",
        "tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {"
        + ",".join(f"${48 + j}" for j in range(16))
        + "}, [$65+128], 16;",
        "tcgen05.wait::ld.sync.aligned;",
    ]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 64),
        [v.ir_value(loc=loc, ip=ip) for v in (addr, addr + (16 << 16))],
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
def _store_swiglu7_pair_cs(
    values,
    out_ptr,
    half_alpha,
    limit,
    rows_left,
    row_stride_elems,
    *,
    loc=None,
    ip=None,
):
    """Apply native FP32 tanh.approx.f32 SwiGLU7 to 2x16 paired (Gate, Up) vals & stream 32B stores."""
    # Inputs: $0=out_ptr, $1=half_alpha, $2=limit, $3=rows_left, $4..$67=values
    # values = [g_row0(16), u_row0(16), g_row1(16), u_row1(16)]
    code = [
        "{ .reg .pred alive; .reg .b32 ow<8>;",
        ".reg .f32 g<16>, u<16>, t<16>, hi, one, half, halpha, aa, ab;",
        ".reg .b64 gx2, ux2, ax2, sx2, px2, onepair, halfpair, halphapair;",
        "mov.f32 halpha, $1; mov.f32 hi, $2;",
        "mov.f32 one, 0f3f800000; mov.f32 half, 0f3f000000;",
        "mov.b64 onepair, {one, one}; mov.b64 halfpair, {half, half};",
        "mov.b64 halphapair, {halpha, halpha};",
    ]
    for row in range(2):
        g_off = 4 + 32 * row
        u_off = g_off + 16
        code.append(f"setp.gt.s32 alive, $3, {16 * row};")
        # Issue all 16 MUFU tanh.approx.f32 ops and Up clamps upfront to hide MUFU latency.
        for i in range(8):
            code.append(
                f"min.NaN.f32 g{2 * i}, ${g_off + 2 * i}, hi; "
                f"min.NaN.f32 g{2 * i + 1}, ${g_off + 2 * i + 1}, hi; "
                f"min.NaN.xorsign.abs.f32 u{2 * i}, ${u_off + 2 * i}, hi; "
                f"min.NaN.xorsign.abs.f32 u{2 * i + 1}, ${u_off + 2 * i + 1}, hi; "
                f"mov.b64 gx2, {{g{2 * i}, g{2 * i + 1}}}; "
                f"mul.rn.f32x2 ax2, gx2, halphapair; "
                f"mov.b64 {{aa, ab}}, ax2; "
                f"tanh.approx.f32 t{2 * i}, aa; tanh.approx.f32 t{2 * i + 1}, ab; "
                f"mov.b64 ux2, {{u{2 * i}, u{2 * i + 1}}}; "
                f"add.rn.f32x2 ux2, ux2, onepair; "
                f"mov.b64 {{u{2 * i}, u{2 * i + 1}}}, ux2;"
            )
        for i in range(8):
            code.append(
                f"mov.b64 ax2, {{t{2 * i}, t{2 * i + 1}}}; "
                f"fma.rn.f32x2 sx2, ax2, halfpair, halfpair; "
                f"mov.b64 gx2, {{g{2 * i}, g{2 * i + 1}}}; "
                f"mul.rn.f32x2 px2, gx2, sx2; "
                f"mov.b64 ux2, {{u{2 * i}, u{2 * i + 1}}}; "
                f"mul.rn.f32x2 ux2, px2, ux2; "
                f"mov.b64 {{aa, ab}}, ux2; "
                f"cvt.rn.bf16x2.f32 ow{i}, ab, aa;"
            )
        regs = ",".join(f"ow{i}" for i in range(8))
        offset_bytes = 32 * row * row_stride_elems
        code.append(f"@alive st.global.cs.v8.b32 [$0+{offset_bytes}], {{{regs}}};")
    code.append("}")
    llvm.inline_asm(
        None,
        [
            out_ptr.ir_value(loc=loc, ip=ip),
            half_alpha.ir_value(loc=loc, ip=ip),
            limit.ir_value(loc=loc, ip=ip),
            rows_left.ir_value(loc=loc, ip=ip),
            *[v.ir_value(loc=loc, ip=ip) for v in values],
        ],
        " ".join(code),
        "l,f,f,r" + ",f" * 64 + ",~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_bf16_pair_cs(
    values, out_ptr, rows_left, row_stride_elems, *, loc=None, ip=None
):
    """Convert 2x32 FP32 accumulator values to BF16 and issue L2-preserving streaming 32B stores."""
    code = ["{ .reg .pred alive; .reg .b32 v<32>;"]
    for i in range(32):
        code.append(f"cvt.rn.bf16x2.f32 v{i}, ${3 + 2 * i + 1}, ${3 + 2 * i};")
    for row in range(2):
        code.append(f"setp.gt.s32 alive, $1, {16 * row};")
        for z in range(2):
            regs = ",".join(f"v{16 * row + 8 * z + h}" for h in range(8))
            offset_bytes = 32 * row * row_stride_elems + 64 * z
            code.append(f"@alive st.global.cs.v8.b32 [$0+{offset_bytes}], {{{regs}}};")
    code.append("}")
    llvm.inline_asm(
        None,
        [
            out_ptr.ir_value(loc=loc, ip=ip),
            rows_left.ir_value(loc=loc, ip=ip),
            Int32(row_stride_elems).ir_value(loc=loc, ip=ip),
            *[v.ir_value(loc=loc, ip=ip) for v in values],
        ],
        " ".join(code),
        "l,r,r" + ",f" * 64 + ",~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_bf16_pair_add_one_cs(
    values, out_ptr, res_ptr, rows_left, row_stride_elems, *, loc=None, ip=None
):
    """Compute exact BF16(res + bf16(acc)) with pipelined coherent streaming I/O (in-place safe)."""
    # Convert 64 FP32 -> 32 bf16x2 first, then issue all 4 coherent ld.global.cs.v8.b32 upfront
    # to maximize HBM MLP before add + st.global.cs.v8.b32 (strictly coherent for out_ptr == res_ptr).
    code = ["{ .reg .pred alive0, alive1; .reg .b32 v<32>, r<32>;"]
    for i in range(32):
        code.append(f"cvt.rn.bf16x2.f32 v{i}, ${4 + 2 * i + 1}, ${4 + 2 * i};")
    code.append("setp.gt.s32 alive0, $2, 0; setp.gt.s32 alive1, $2, 16;")
    for row in range(2):
        pred = f"alive{row}"
        for z in range(2):
            offset_bytes = 32 * row * row_stride_elems + 64 * z
            r_regs = ",".join(f"r{16 * row + 8 * z + h}" for h in range(8))
            code.append(
                f"@{pred} ld.global.cs.v8.b32 {{{r_regs}}}, [$1+{offset_bytes}];"
            )
    for row in range(2):
        pred = f"alive{row}"
        for z in range(2):
            offset_bytes = 32 * row * row_stride_elems + 64 * z
            for h in range(8):
                vi = 16 * row + 8 * z + h
                code.append(f"@{pred} add.rn.bf16x2 v{vi}, r{vi}, v{vi};")
            v_regs = ",".join(f"v{16 * row + 8 * z + h}" for h in range(8))
            code.append(
                f"@{pred} st.global.cs.v8.b32 [$0+{offset_bytes}], {{{v_regs}}};"
            )
    code.append("}")
    llvm.inline_asm(
        None,
        [
            out_ptr.ir_value(loc=loc, ip=ip),
            res_ptr.ir_value(loc=loc, ip=ip),
            rows_left.ir_value(loc=loc, ip=ip),
            Int32(row_stride_elems).ir_value(loc=loc, ip=ip),
            *[v.ir_value(loc=loc, ip=ip) for v in values],
        ],
        " ".join(code),
        "l,l,r,r" + ",f" * 64 + ",~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _decode_tile_nstrip(tile_idx, m_tiles, n_tiles, group_n: cutlass.Constexpr):
    """L2-optimal vertical N-strip swizzle with serpentine M traversal."""
    if cutlass.const_expr(group_n >= n_tiles):
        m_tile = tile_idx // n_tiles
        n_tile = tile_idx - m_tile * n_tiles
        return m_tile, n_tile
    strip_tiles = m_tiles * group_n
    strip_id = tile_idx // strip_tiles
    first_n = strip_id * group_n
    rem_n = n_tiles - first_n
    actual_gn = group_n if rem_n >= group_n else rem_n
    in_strip = tile_idx - strip_id * strip_tiles
    m_local = in_strip // actual_gn
    n_local = in_strip - m_local * actual_gn
    m_tile = (m_tiles - 1 - m_local) if ((strip_id & 1) != 0) else m_local
    n_tile = first_n + n_local
    return m_tile, n_tile


@cute.jit
def _publish_pair_unit(bar_meta, meta_ptr, seq, unit):
    slot = seq & (_META_SLOTS - 1)
    for r in cutlass.range_constexpr(2):
        _st_dsmem_s32(_bar_address(meta_ptr + slot, Int32(r)), unit)
        _asm(
            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [$0];",
            "r",
            _bar_address(bar_meta + slot, Int32(r)),
        )


@cute.jit
def _read_unit(bar_meta, meta_ptr, seq):
    slot = seq & (_META_SLOTS - 1)
    phase = (seq >> 4) & 1
    _wait_meta(bar_meta + slot, phase)
    return Int32(ld_shared_u32(shared_address(meta_ptr + slot)))


class FusedGateUpSwiGLU7Sm103:
    """SM103 2-CTA ``gate_up_proj + tanh.approx.f32 SwiGLU7`` (raw tcgen05, zero weight repack)."""

    def __init__(
        self,
        k_dim: int = 6144,
        half_dim: int = 2048,
        *,
        stages: int = 6,
        group_n: int = 16,
        a_evict_first: bool = True,
        b_evict_last: bool = True,
    ):
        if k_dim <= 0 or k_dim % _K_TILE != 0:
            raise ValueError(
                f"k_dim must be positive multiple of {_K_TILE}, got {k_dim}"
            )
        if half_dim <= 0 or half_dim % _N_CTA != 0:
            raise ValueError(
                f"half_dim must be positive multiple of {_N_CTA}, got {half_dim}"
            )
        if group_n <= 0:
            raise ValueError(f"group_n must be positive, got {group_n}")
        if stages < 3 or stages > 7:
            raise ValueError(f"stages must be in 3..7, got {stages}")
        if stages * _STAGE_BYTES + 1024 > _SMEM_CAPACITY:
            raise ValueError(f"SMEM overflow for stages={stages}")
        k_tiles = k_dim // _K_TILE
        if k_tiles < stages:
            raise ValueError(
                f"k_tiles ({k_tiles}) must be >= stages ({stages}) for queue safety"
            )
        self.k_dim = k_dim
        self.half_dim = half_dim
        self.b_rows = 2 * half_dim
        self.k_tiles = k_tiles
        self.n_units = half_dim // _N_CTA
        self.stages = stages
        self.group_n = group_n
        self.a_policy = _EVICT_FIRST if a_evict_first else _EVICT_NORMAL
        self.b_policy = _EVICT_LAST if b_evict_last else _EVICT_NORMAL
        self.storage = stages * _STAGE_BYTES
        self.full_off = 0
        self.empty_off = stages
        self.acc_ready_off = 2 * stages
        self.acc_free_off = 2 * stages + _ACC_SLOTS
        self.meta_ready_off = 2 * stages + 2 * _ACC_SLOTS
        self.num_bars = 2 * stages + 2 * _ACC_SLOTS + _META_SLOTS
        self.tmem_cols = 512

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        half_alpha: Float32,
        limit: Float32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a_mat = cute.make_tensor(
            cute.recast_ptr(mA.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, rows)),
        )
        b_mat = cute.make_tensor(
            cute.recast_ptr(mB.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, self.b_rows)),
        )
        a_tile = (_K_BYTES, _M_CTA)
        b_tile = (_K_BYTES, _N_CTA)
        a_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(a_tile)
        )
        b_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(b_tile)
        )
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), a_mat, a_smem, a_tile
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), b_mat, b_smem, b_tile
        )
        self.kernel(
            a_atom, b_atom, mOut, mCounter, rows, half_alpha, limit, grid_ctas
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom,
        b_atom,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        half_alpha: Float32,
        limit: Float32,
        grid_ctas: Int32,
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
            Int64, cute.make_layout((self.num_bars,)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((_META_SLOTS + 1,)), byte_alignment=16
        )
        meta_ptr = meta.iterator
        holder_addr = shared_address(meta_ptr + _META_SLOTS)

        if warp == 0:
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
        if warp == _TMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(bar + self.full_off + i, 2)
                    cute.arch.mbarrier_init(bar + self.empty_off + i, 1)
                for i in cutlass.range_constexpr(_ACC_SLOTS):
                    cute.arch.mbarrier_init(bar + self.acc_ready_off + i, 1)
                    cute.arch.mbarrier_init(bar + self.acc_free_off + i, 8)
                for i in cutlass.range_constexpr(_META_SLOTS):
                    cute.arch.mbarrier_init(bar + self.meta_ready_off + i, 1)
                cute.arch.mbarrier_init_fence()
        if warp == _MMA_WARP:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder_addr,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder_addr))

        m_tiles = (rows + (_M_PAIR - 1)) // _M_PAIR
        total_units = m_tiles * self.n_units
        bar_meta = bar + self.meta_ready_off
        cnt_ptr = mCounter.iterator.toint()
        out_base = Int64(mOut.iterator.toint())

        if warp == _TMA_WARP:
            a_desc = _descriptor(a_atom)
            b_desc = _descriptor(b_atom)
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                primed = Int32(0)
                seq = Int32(0)
                if rank == 0:
                    raw0 = _take(cnt_ptr, Int32(1))
                    u0 = raw0
                    if raw0 >= total_units:
                        u0 = Int32(-1)
                    _publish_pair_unit(bar_meta, meta_ptr, seq, u0)
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                while unit_idx >= 0:
                    m_tile, n_tile = _decode_tile_nstrip(
                        unit_idx, m_tiles, self.n_units, self.group_n
                    )
                    m_cta = m_tile * _M_PAIR + rank * _M_CTA
                    # CTA 0 loads Gate [n_tile*128..+128]; CTA 1 loads Up [half_dim + n_tile*128..+128].
                    n_cta = n_tile * _N_CTA + rank * self.half_dim
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        if primed != 0:
                            _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                        full_addr = _bar_address(bar + self.full_off + slot, Int32(0))
                        a_dst = base + slot * _STAGE_BYTES
                        b_dst = a_dst + _A_BYTES
                        k_bytes = k * _K_BYTES
                        _transfer(
                            a_dst,
                            a_desc,
                            (k_bytes, m_cta),
                            full_addr,
                            None,
                            self.a_policy,
                        )
                        _transfer(
                            b_dst,
                            b_desc,
                            (k_bytes, n_cta),
                            full_addr,
                            None,
                            self.b_policy,
                        )
                        _asm(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                            "r,r",
                            full_addr,
                            Int32(_STAGE_BYTES),
                        )
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                            primed = Int32(1)
                    seq += 1
                    if rank == 0:
                        raw = _take(cnt_ptr, Int32(1))
                        u_next = raw
                        if raw >= total_units:
                            u_next = Int32(-1)
                        _publish_pair_unit(bar_meta, meta_ptr, seq, u_next)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        elif warp == _MMA_WARP:
            if rank == 0:
                with cute.arch.elect_one():
                    slot = Int32(0)
                    phase = Int32(0)
                    local_tile = Int32(0)
                    seq = Int32(0)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                    while unit_idx >= 0:
                        acc_slot = local_tile & 1
                        acc_phase = (local_tile >> 1) & 1
                        if local_tile >= _ACC_SLOTS:
                            _wait_relaxed(
                                bar + self.acc_free_off + acc_slot, acc_phase ^ 1
                            )
                            tcgen05_fence_after()
                        acc = tbase + acc_slot * _N_PAIR
                        # Peel k=0 so inner loop has zero accumulate branch.
                        _wait_relaxed(bar + self.full_off + slot, phase)
                        tcgen05_fence_after()
                        a_smem0 = base + slot * _STAGE_BYTES
                        b_smem0 = a_smem0 + _A_BYTES
                        a_d0 = Int64((a_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        b_d0 = Int64((b_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        _mma_bf16(acc, a_d0, b_d0, 0)
                        for ks in cutlass.range_constexpr(1, 4):
                            _mma_bf16(
                                acc, a_d0 + Int64(ks * 2), b_d0 + Int64(ks * 2), 1
                            )
                        _done(bar + self.empty_off + slot, Int32(3))
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                        for _k in cutlass.range(1, self.k_tiles, unroll=1):
                            _wait_relaxed(bar + self.full_off + slot, phase)
                            tcgen05_fence_after()
                            a_smem = base + slot * _STAGE_BYTES
                            b_smem = a_smem + _A_BYTES
                            a_d = Int64((a_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            b_d = Int64((b_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            for ks in cutlass.range_constexpr(4):
                                _mma_bf16(
                                    acc, a_d + Int64(ks * 2), b_d + Int64(ks * 2), 1
                                )
                            _done(bar + self.empty_off + slot, Int32(3))
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                        _done(bar + self.acc_ready_off + acc_slot, Int32(3))
                        local_tile += 1
                        seq += 1
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        else:
            row0 = warp * 32
            first_row = row0 + (lane & 15)
            col_lane = (lane >> 4) * 16
            local_tile = Int32(0)
            seq = Int32(0)
            unit_idx = _read_unit(bar_meta, meta_ptr, seq)
            while unit_idx >= 0:
                acc_slot = local_tile & 1
                acc_phase = (local_tile >> 1) & 1
                m_tile, n_tile = _decode_tile_nstrip(
                    unit_idx, m_tiles, self.n_units, self.group_n
                )
                m_cta = m_tile * _M_PAIR + rank * _M_CTA
                out_col_base = n_tile * _N_CTA

                _wait_relaxed(bar + self.acc_ready_off + acc_slot, acc_phase)
                tcgen05_fence_after()
                tm = tbase + (row0 << 16) + acc_slot * _N_PAIR

                valid = rows - m_cta
                row_elem_base = Int64(m_cta + first_row) * Int64(self.half_dim)

                for s in cutlass.range_constexpr(4):
                    v = _read_16rows_gate_up(tm + s * 32)
                    if cutlass.const_expr(s == 3):
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            _notify(bar + self.acc_free_off + acc_slot, Int32(0))
                    if row0 < valid:
                        col = out_col_base + s * 32 + col_lane
                        out_ptr = out_base + (row_elem_base + Int64(col)) * Int64(2)
                        _store_swiglu7_pair_cs(
                            v,
                            out_ptr,
                            half_alpha,
                            limit,
                            valid - first_row,
                            self.half_dim,
                        )

                local_tile += 1
                seq += 1
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == _MMA_WARP:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)
        if (warp == _TMA_WARP) & (lane == 0):
            done_ctas = _take_acq_rel(cnt_ptr + Int64(4), Int32(1))
            if done_ctas == grid_ctas - 1:
                _reset_counter(cnt_ptr)


class FusedDownAddSm103:
    """Bit-exact SM103 2-CTA ``down_proj`` with optional coherent in-place residual add."""

    def __init__(
        self,
        k_dim: int = 2048,
        n_dim: int = 6144,
        *,
        add_residual: bool = False,
        stages: int = 7,
        epi_wgs: int = 2,
        group_n: int = 24,
        a_evict_first: bool = False,
        b_evict_last: bool = True,
    ):
        if k_dim <= 0 or k_dim % _K_TILE != 0:
            raise ValueError(
                f"k_dim must be positive multiple of {_K_TILE}, got {k_dim}"
            )
        if n_dim <= 0 or n_dim % _N_PAIR != 0:
            raise ValueError(
                f"n_dim must be positive multiple of {_N_PAIR}, got {n_dim}"
            )
        if epi_wgs not in (1, 2):
            raise ValueError(f"epi_wgs must be 1 or 2, got {epi_wgs}")
        if group_n <= 0:
            raise ValueError(f"group_n must be positive, got {group_n}")
        if stages < 3 or stages > 7:
            raise ValueError(f"stages must be in 3..7, got {stages}")
        if stages * _STAGE_BYTES + 1024 > _SMEM_CAPACITY:
            raise ValueError(f"SMEM overflow for stages={stages}")
        k_tiles = k_dim // _K_TILE
        if k_tiles < stages:
            raise ValueError(
                f"k_tiles ({k_tiles}) must be >= stages ({stages}) for queue safety"
            )
        self.k_dim = k_dim
        self.n_dim = n_dim
        self.add_residual = add_residual
        self.k_tiles = k_tiles
        self.n_units = n_dim // _N_PAIR
        self.stages = stages
        self.epi_wgs = epi_wgs
        self.tma_warp = 4 * epi_wgs
        self.mma_warp = self.tma_warp + 1
        self.threads = 32 * (self.mma_warp + 1)
        self.acc_free_count = 8 * epi_wgs
        self.epi_iters = 4 // epi_wgs
        self.group_n = group_n
        self.a_policy = _EVICT_FIRST if a_evict_first else _EVICT_NORMAL
        self.b_policy = _EVICT_LAST if b_evict_last else _EVICT_NORMAL
        self.storage = stages * _STAGE_BYTES
        self.full_off = 0
        self.empty_off = stages
        self.acc_ready_off = 2 * stages
        self.acc_free_off = 2 * stages + _ACC_SLOTS
        self.meta_ready_off = 2 * stages + 2 * _ACC_SLOTS
        self.num_bars = 2 * stages + 2 * _ACC_SLOTS + _META_SLOTS
        self.tmem_cols = 512

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mRes: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a_mat = cute.make_tensor(
            cute.recast_ptr(mA.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, rows)),
        )
        b_mat = cute.make_tensor(
            cute.recast_ptr(mB.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, self.n_dim)),
        )
        a_tile = (_K_BYTES, _M_CTA)
        b_tile = (_K_BYTES, _N_CTA)
        a_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(a_tile)
        )
        b_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(b_tile)
        )
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), a_mat, a_smem, a_tile
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), b_mat, b_smem, b_tile
        )
        self.kernel(a_atom, b_atom, mRes, mOut, mCounter, rows, grid_ctas).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom,
        b_atom,
        mRes: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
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
            Int64, cute.make_layout((self.num_bars,)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((_META_SLOTS + 1,)), byte_alignment=16
        )
        meta_ptr = meta.iterator
        holder_addr = shared_address(meta_ptr + _META_SLOTS)

        if warp == 0:
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
        if warp == self.tma_warp:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(bar + self.full_off + i, 2)
                    cute.arch.mbarrier_init(bar + self.empty_off + i, 1)
                for i in cutlass.range_constexpr(_ACC_SLOTS):
                    cute.arch.mbarrier_init(bar + self.acc_ready_off + i, 1)
                    cute.arch.mbarrier_init(
                        bar + self.acc_free_off + i, self.acc_free_count
                    )
                for i in cutlass.range_constexpr(_META_SLOTS):
                    cute.arch.mbarrier_init(bar + self.meta_ready_off + i, 1)
                cute.arch.mbarrier_init_fence()
        if warp == self.mma_warp:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder_addr,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder_addr))

        m_tiles = (rows + (_M_PAIR - 1)) // _M_PAIR
        total_units = m_tiles * self.n_units
        bar_meta = bar + self.meta_ready_off
        cnt_ptr = mCounter.iterator.toint()
        res_base = Int64(mRes.iterator.toint())
        out_base = Int64(mOut.iterator.toint())

        if warp == self.tma_warp:
            a_desc = _descriptor(a_atom)
            b_desc = _descriptor(b_atom)
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                primed = Int32(0)
                seq = Int32(0)
                if rank == 0:
                    raw0 = _take(cnt_ptr, Int32(1))
                    u0 = raw0
                    if raw0 >= total_units:
                        u0 = Int32(-1)
                    _publish_pair_unit(bar_meta, meta_ptr, seq, u0)
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                while unit_idx >= 0:
                    m_tile, n_tile = _decode_tile_nstrip(
                        unit_idx, m_tiles, self.n_units, self.group_n
                    )
                    m_cta = m_tile * _M_PAIR + rank * _M_CTA
                    n_cta = n_tile * _N_PAIR + rank * _N_CTA
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        if primed != 0:
                            _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                        full_addr = _bar_address(bar + self.full_off + slot, Int32(0))
                        a_dst = base + slot * _STAGE_BYTES
                        b_dst = a_dst + _A_BYTES
                        k_bytes = k * _K_BYTES
                        _transfer(
                            a_dst,
                            a_desc,
                            (k_bytes, m_cta),
                            full_addr,
                            None,
                            self.a_policy,
                        )
                        _transfer(
                            b_dst,
                            b_desc,
                            (k_bytes, n_cta),
                            full_addr,
                            None,
                            self.b_policy,
                        )
                        _asm(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                            "r,r",
                            full_addr,
                            Int32(_STAGE_BYTES),
                        )
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                            primed = Int32(1)
                    seq += 1
                    if rank == 0:
                        raw = _take(cnt_ptr, Int32(1))
                        u_next = raw
                        if raw >= total_units:
                            u_next = Int32(-1)
                        _publish_pair_unit(bar_meta, meta_ptr, seq, u_next)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        elif warp == self.mma_warp:
            if rank == 0:
                with cute.arch.elect_one():
                    slot = Int32(0)
                    phase = Int32(0)
                    local_tile = Int32(0)
                    seq = Int32(0)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                    while unit_idx >= 0:
                        acc_slot = local_tile & 1
                        acc_phase = (local_tile >> 1) & 1
                        if local_tile >= _ACC_SLOTS:
                            _wait_relaxed(
                                bar + self.acc_free_off + acc_slot, acc_phase ^ 1
                            )
                            tcgen05_fence_after()
                        acc = tbase + acc_slot * _N_PAIR
                        _wait_relaxed(bar + self.full_off + slot, phase)
                        tcgen05_fence_after()
                        a_smem0 = base + slot * _STAGE_BYTES
                        b_smem0 = a_smem0 + _A_BYTES
                        a_d0 = Int64((a_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        b_d0 = Int64((b_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        _mma_bf16(acc, a_d0, b_d0, 0)
                        for ks in cutlass.range_constexpr(1, 4):
                            _mma_bf16(
                                acc, a_d0 + Int64(ks * 2), b_d0 + Int64(ks * 2), 1
                            )
                        _done(bar + self.empty_off + slot, Int32(3))
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                        for _k in cutlass.range(1, self.k_tiles, unroll=1):
                            _wait_relaxed(bar + self.full_off + slot, phase)
                            tcgen05_fence_after()
                            a_smem = base + slot * _STAGE_BYTES
                            b_smem = a_smem + _A_BYTES
                            a_d = Int64((a_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            b_d = Int64((b_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            for ks in cutlass.range_constexpr(4):
                                _mma_bf16(
                                    acc, a_d + Int64(ks * 2), b_d + Int64(ks * 2), 1
                                )
                            _done(bar + self.empty_off + slot, Int32(3))
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                        _done(bar + self.acc_ready_off + acc_slot, Int32(3))
                        local_tile += 1
                        seq += 1
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        else:
            wg = warp >> 2
            row0 = (warp & 3) * 32
            first_row = row0 + (lane & 15)
            col_lane = (lane >> 4) * 16
            local_tile = Int32(0)
            seq = Int32(0)
            unit_idx = _read_unit(bar_meta, meta_ptr, seq)
            while unit_idx >= 0:
                acc_slot = local_tile & 1
                acc_phase = (local_tile >> 1) & 1
                m_tile, n_tile = _decode_tile_nstrip(
                    unit_idx, m_tiles, self.n_units, self.group_n
                )
                m_cta = m_tile * _M_PAIR + rank * _M_CTA
                out_col_base = n_tile * _N_PAIR

                _wait_relaxed(bar + self.acc_ready_off + acc_slot, acc_phase)
                tcgen05_fence_after()
                tm = tbase + (row0 << 16) + acc_slot * _N_PAIR

                valid = rows - m_cta
                row_elem_base = Int64(m_cta + first_row) * Int64(self.n_dim)

                for s in cutlass.range_constexpr(self.epi_iters):
                    c = s * self.epi_wgs + wg
                    v = _read_16rows(tm + c * 64)
                    if cutlass.const_expr(s == self.epi_iters - 1):
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            _notify(bar + self.acc_free_off + acc_slot, Int32(0))
                    if row0 < valid:
                        col = out_col_base + c * 64 + col_lane
                        byte_off = (row_elem_base + Int64(col)) * Int64(2)
                        if cutlass.const_expr(self.add_residual):
                            _store_bf16_pair_add_one_cs(
                                v,
                                out_base + byte_off,
                                res_base + byte_off,
                                valid - first_row,
                                self.n_dim,
                            )
                        else:
                            _store_bf16_pair_cs(
                                v, out_base + byte_off, valid - first_row, self.n_dim
                            )

                local_tile += 1
                seq += 1
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)
        if (warp == self.tma_warp) & (lane == 0):
            done_ctas = _take_acq_rel(cnt_ptr + Int64(4), Int32(1))
            if done_ctas == grid_ctas - 1:
                _reset_counter(cnt_ptr)


class MultiModGateUpSwiGLU7Sm103:
    """Single-launch SM103 2-CTA ``gate_up_proj + tanh.approx.f32 SwiGLU7`` across up to 3 runs."""

    def __init__(
        self,
        k_dim: int = 6144,
        half_dim: int = 2048,
        num_modalities: int = 3,
        *,
        stages: int = 7,
        a_evict_first: bool = True,
        b_evict_last: bool = True,
    ):
        if k_dim <= 0 or k_dim % _K_TILE != 0:
            raise ValueError(
                f"k_dim must be positive multiple of {_K_TILE}, got {k_dim}"
            )
        if half_dim <= 0 or half_dim % _N_CTA != 0:
            raise ValueError(
                f"half_dim must be positive multiple of {_N_CTA}, got {half_dim}"
            )
        if num_modalities <= 0:
            raise ValueError(f"num_modalities must be positive, got {num_modalities}")
        if stages < 3 or stages > 7:
            raise ValueError(f"stages must be in 3..7, got {stages}")
        if stages * _STAGE_BYTES + 1024 > _SMEM_CAPACITY:
            raise ValueError(f"SMEM overflow for stages={stages}")
        k_tiles = k_dim // _K_TILE
        if k_tiles < stages:
            raise ValueError(
                f"k_tiles ({k_tiles}) must be >= stages ({stages}) for queue safety"
            )
        self.k_dim = k_dim
        self.half_dim = half_dim
        self.num_modalities = num_modalities
        self.b_rows = num_modalities * 2 * half_dim
        self.k_tiles = k_tiles
        self.n_units = half_dim // _N_CTA
        self.stages = stages
        self.a_policy = _EVICT_FIRST if a_evict_first else _EVICT_NORMAL
        self.b_policy = _EVICT_LAST if b_evict_last else _EVICT_NORMAL
        self.storage = stages * _STAGE_BYTES
        self.full_off = 0
        self.empty_off = stages
        self.acc_ready_off = 2 * stages
        self.acc_free_off = 2 * stages + _ACC_SLOTS
        self.meta_ready_off = 2 * stages + 2 * _ACC_SLOTS
        self.num_bars = 2 * stages + 2 * _ACC_SLOTS + _META_SLOTS
        self.tmem_cols = 512

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB3: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        total_rows: Int32,
        s0: Int32,
        c0: Int32,
        m0: Int32,
        mt0: Int32,
        s1: Int32,
        c1: Int32,
        m1: Int32,
        mt1: Int32,
        s2: Int32,
        c2: Int32,
        m2: Int32,
        mt2: Int32,
        half_alpha: Float32,
        limit: Float32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a_mat = cute.make_tensor(
            cute.recast_ptr(mA.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, total_rows)),
        )
        b_mat = cute.make_tensor(
            cute.recast_ptr(mB3.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, self.b_rows)),
        )
        a_tile = (_K_BYTES, _M_CTA)
        b_tile = (_K_BYTES, _N_CTA)
        a_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(a_tile)
        )
        b_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(b_tile)
        )
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), a_mat, a_smem, a_tile
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), b_mat, b_smem, b_tile
        )
        self.kernel(
            a_atom,
            b_atom,
            mOut,
            mCounter,
            s0,
            c0,
            m0,
            mt0,
            s1,
            c1,
            m1,
            mt1,
            s2,
            c2,
            m2,
            mt2,
            half_alpha,
            limit,
            grid_ctas,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom,
        b_atom,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        s0: Int32,
        c0: Int32,
        m0: Int32,
        mt0: Int32,
        s1: Int32,
        c1: Int32,
        m1: Int32,
        mt1: Int32,
        s2: Int32,
        c2: Int32,
        m2: Int32,
        mt2: Int32,
        half_alpha: Float32,
        limit: Float32,
        grid_ctas: Int32,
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
            Int64, cute.make_layout((self.num_bars,)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((_META_SLOTS + 1,)), byte_alignment=16
        )
        meta_ptr = meta.iterator
        holder_addr = shared_address(meta_ptr + _META_SLOTS)

        if warp == 0:
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
        if warp == _TMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(bar + self.full_off + i, 2)
                    cute.arch.mbarrier_init(bar + self.empty_off + i, 1)
                for i in cutlass.range_constexpr(_ACC_SLOTS):
                    cute.arch.mbarrier_init(bar + self.acc_ready_off + i, 1)
                    cute.arch.mbarrier_init(bar + self.acc_free_off + i, 8)
                for i in cutlass.range_constexpr(_META_SLOTS):
                    cute.arch.mbarrier_init(bar + self.meta_ready_off + i, 1)
                cute.arch.mbarrier_init_fence()
        if warp == _MMA_WARP:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder_addr,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder_addr))

        mt01 = mt0 + mt1
        total_mt = mt01 + mt2
        total_units = total_mt * self.n_units
        bar_meta = bar + self.meta_ready_off
        cnt_ptr = mCounter.iterator.toint()
        out_base = Int64(mOut.iterator.toint())

        if warp == _TMA_WARP:
            a_desc = _descriptor(a_atom)
            b_desc = _descriptor(b_atom)
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                primed = Int32(0)
                seq = Int32(0)
                if rank == 0:
                    raw0 = _take(cnt_ptr, Int32(1))
                    u0 = raw0
                    if raw0 >= total_units:
                        u0 = Int32(-1)
                    _publish_pair_unit(bar_meta, meta_ptr, seq, u0)
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                while unit_idx >= 0:
                    g_mt = unit_idx // self.n_units
                    n_tile = unit_idx - g_mt * self.n_units
                    r_start = s0
                    r_mod = m0
                    l_mt = g_mt
                    if g_mt >= mt01:
                        r_start = s2
                        r_mod = m2
                        l_mt = g_mt - mt01
                    elif g_mt >= mt0:
                        r_start = s1
                        r_mod = m1
                        l_mt = g_mt - mt0
                    m_cta = r_start + l_mt * _M_PAIR + rank * _M_CTA
                    n_cta = (
                        r_mod * (2 * self.half_dim)
                        + n_tile * _N_CTA
                        + rank * self.half_dim
                    )
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        if primed != 0:
                            _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                        full_addr = _bar_address(bar + self.full_off + slot, Int32(0))
                        a_dst = base + slot * _STAGE_BYTES
                        b_dst = a_dst + _A_BYTES
                        k_bytes = k * _K_BYTES
                        _transfer(
                            a_dst,
                            a_desc,
                            (k_bytes, m_cta),
                            full_addr,
                            None,
                            self.a_policy,
                        )
                        _transfer(
                            b_dst,
                            b_desc,
                            (k_bytes, n_cta),
                            full_addr,
                            None,
                            self.b_policy,
                        )
                        _asm(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                            "r,r",
                            full_addr,
                            Int32(_STAGE_BYTES),
                        )
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                            primed = Int32(1)
                    seq += 1
                    if rank == 0:
                        raw = _take(cnt_ptr, Int32(1))
                        u_next = raw
                        if raw >= total_units:
                            u_next = Int32(-1)
                        _publish_pair_unit(bar_meta, meta_ptr, seq, u_next)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        elif warp == _MMA_WARP:
            if rank == 0:
                with cute.arch.elect_one():
                    slot = Int32(0)
                    phase = Int32(0)
                    local_tile = Int32(0)
                    seq = Int32(0)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                    while unit_idx >= 0:
                        acc_slot = local_tile & 1
                        acc_phase = (local_tile >> 1) & 1
                        if local_tile >= _ACC_SLOTS:
                            _wait_relaxed(
                                bar + self.acc_free_off + acc_slot, acc_phase ^ 1
                            )
                            tcgen05_fence_after()
                        acc = tbase + acc_slot * _N_PAIR
                        _wait_relaxed(bar + self.full_off + slot, phase)
                        tcgen05_fence_after()
                        a_smem0 = base + slot * _STAGE_BYTES
                        b_smem0 = a_smem0 + _A_BYTES
                        a_d0 = Int64((a_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        b_d0 = Int64((b_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        _mma_bf16(acc, a_d0, b_d0, 0)
                        for ks in cutlass.range_constexpr(1, 4):
                            _mma_bf16(
                                acc, a_d0 + Int64(ks * 2), b_d0 + Int64(ks * 2), 1
                            )
                        _done(bar + self.empty_off + slot, Int32(3))
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                        for _k in cutlass.range(1, self.k_tiles, unroll=1):
                            _wait_relaxed(bar + self.full_off + slot, phase)
                            tcgen05_fence_after()
                            a_smem = base + slot * _STAGE_BYTES
                            b_smem = a_smem + _A_BYTES
                            a_d = Int64((a_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            b_d = Int64((b_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            for ks in cutlass.range_constexpr(4):
                                _mma_bf16(
                                    acc, a_d + Int64(ks * 2), b_d + Int64(ks * 2), 1
                                )
                            _done(bar + self.empty_off + slot, Int32(3))
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                        _done(bar + self.acc_ready_off + acc_slot, Int32(3))
                        local_tile += 1
                        seq += 1
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        else:
            row0 = warp * 32
            first_row = row0 + (lane & 15)
            col_lane = (lane >> 4) * 16
            local_tile = Int32(0)
            seq = Int32(0)
            unit_idx = _read_unit(bar_meta, meta_ptr, seq)
            while unit_idx >= 0:
                acc_slot = local_tile & 1
                acc_phase = (local_tile >> 1) & 1
                g_mt = unit_idx // self.n_units
                n_tile = unit_idx - g_mt * self.n_units
                r_start = s0
                r_count = c0
                l_mt = g_mt
                if g_mt >= mt01:
                    r_start = s2
                    r_count = c2
                    l_mt = g_mt - mt01
                elif g_mt >= mt0:
                    r_start = s1
                    r_count = c1
                    l_mt = g_mt - mt0
                local_row_cta = l_mt * _M_PAIR + rank * _M_CTA
                m_cta = r_start + local_row_cta
                out_col_base = n_tile * _N_CTA

                _wait_relaxed(bar + self.acc_ready_off + acc_slot, acc_phase)
                tcgen05_fence_after()
                tm = tbase + (row0 << 16) + acc_slot * _N_PAIR

                valid = r_count - local_row_cta
                row_elem_base = Int64(m_cta + first_row) * Int64(self.half_dim)

                for s in cutlass.range_constexpr(4):
                    v = _read_16rows_gate_up(tm + s * 32)
                    if cutlass.const_expr(s == 3):
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            _notify(bar + self.acc_free_off + acc_slot, Int32(0))
                    if row0 < valid:
                        col = out_col_base + s * 32 + col_lane
                        out_ptr = out_base + (row_elem_base + Int64(col)) * Int64(2)
                        _store_swiglu7_pair_cs(
                            v,
                            out_ptr,
                            half_alpha,
                            limit,
                            valid - first_row,
                            self.half_dim,
                        )

                local_tile += 1
                seq += 1
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == _MMA_WARP:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)
        if (warp == _TMA_WARP) & (lane == 0):
            done_ctas = _take_acq_rel(cnt_ptr + Int64(4), Int32(1))
            if done_ctas == grid_ctas - 1:
                _reset_counter(cnt_ptr)


class MultiModDownAddSm103:
    """Single-launch bit-exact SM103 2-CTA ``down_proj`` (+ optional residual) across up to 3 runs."""

    def __init__(
        self,
        k_dim: int = 2048,
        n_dim: int = 6144,
        num_modalities: int = 3,
        *,
        add_residual: bool = False,
        stages: int = 7,
        a_evict_first: bool = False,
        b_evict_last: bool = True,
    ):
        if k_dim <= 0 or k_dim % _K_TILE != 0:
            raise ValueError(
                f"k_dim must be positive multiple of {_K_TILE}, got {k_dim}"
            )
        if n_dim <= 0 or n_dim % _N_PAIR != 0:
            raise ValueError(
                f"n_dim must be positive multiple of {_N_PAIR}, got {n_dim}"
            )
        if num_modalities <= 0:
            raise ValueError(f"num_modalities must be positive, got {num_modalities}")
        if stages < 3 or stages > 7:
            raise ValueError(f"stages must be in 3..7, got {stages}")
        if stages * _STAGE_BYTES + 1024 > _SMEM_CAPACITY:
            raise ValueError(f"SMEM overflow for stages={stages}")
        k_tiles = k_dim // _K_TILE
        if k_tiles < stages:
            raise ValueError(
                f"k_tiles ({k_tiles}) must be >= stages ({stages}) for queue safety"
            )
        self.k_dim = k_dim
        self.n_dim = n_dim
        self.num_modalities = num_modalities
        self.b_rows = num_modalities * n_dim
        self.add_residual = add_residual
        self.k_tiles = k_tiles
        self.n_units = n_dim // _N_PAIR
        self.stages = stages
        self.a_policy = _EVICT_FIRST if a_evict_first else _EVICT_NORMAL
        self.b_policy = _EVICT_LAST if b_evict_last else _EVICT_NORMAL
        self.storage = stages * _STAGE_BYTES
        self.full_off = 0
        self.empty_off = stages
        self.acc_ready_off = 2 * stages
        self.acc_free_off = 2 * stages + _ACC_SLOTS
        self.meta_ready_off = 2 * stages + 2 * _ACC_SLOTS
        self.num_bars = 2 * stages + 2 * _ACC_SLOTS + _META_SLOTS
        self.tmem_cols = 512

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB3: cute.Tensor,
        mRes: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        total_rows: Int32,
        s0: Int32,
        c0: Int32,
        m0: Int32,
        mt0: Int32,
        s1: Int32,
        c1: Int32,
        m1: Int32,
        mt1: Int32,
        s2: Int32,
        c2: Int32,
        m2: Int32,
        mt2: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a_mat = cute.make_tensor(
            cute.recast_ptr(mA.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, total_rows)),
        )
        b_mat = cute.make_tensor(
            cute.recast_ptr(mB3.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, self.b_rows)),
        )
        a_tile = (_K_BYTES, _M_CTA)
        b_tile = (_K_BYTES, _N_CTA)
        a_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(a_tile)
        )
        b_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(b_tile)
        )
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), a_mat, a_smem, a_tile
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), b_mat, b_smem, b_tile
        )
        self.kernel(
            a_atom,
            b_atom,
            mRes,
            mOut,
            mCounter,
            s0,
            c0,
            m0,
            mt0,
            s1,
            c1,
            m1,
            mt1,
            s2,
            c2,
            m2,
            mt2,
            grid_ctas,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom,
        b_atom,
        mRes: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        s0: Int32,
        c0: Int32,
        m0: Int32,
        mt0: Int32,
        s1: Int32,
        c1: Int32,
        m1: Int32,
        mt1: Int32,
        s2: Int32,
        c2: Int32,
        m2: Int32,
        mt2: Int32,
        grid_ctas: Int32,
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
            Int64, cute.make_layout((self.num_bars,)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((_META_SLOTS + 1,)), byte_alignment=16
        )
        meta_ptr = meta.iterator
        holder_addr = shared_address(meta_ptr + _META_SLOTS)

        if warp == 0:
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
        if warp == _TMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(bar + self.full_off + i, 2)
                    cute.arch.mbarrier_init(bar + self.empty_off + i, 1)
                for i in cutlass.range_constexpr(_ACC_SLOTS):
                    cute.arch.mbarrier_init(bar + self.acc_ready_off + i, 1)
                    cute.arch.mbarrier_init(bar + self.acc_free_off + i, 8)
                for i in cutlass.range_constexpr(_META_SLOTS):
                    cute.arch.mbarrier_init(bar + self.meta_ready_off + i, 1)
                cute.arch.mbarrier_init_fence()
        if warp == _MMA_WARP:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder_addr,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder_addr))

        mt01 = mt0 + mt1
        total_mt = mt01 + mt2
        total_units = total_mt * self.n_units
        bar_meta = bar + self.meta_ready_off
        cnt_ptr = mCounter.iterator.toint()
        res_base = Int64(mRes.iterator.toint())
        out_base = Int64(mOut.iterator.toint())

        if warp == _TMA_WARP:
            a_desc = _descriptor(a_atom)
            b_desc = _descriptor(b_atom)
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                primed = Int32(0)
                seq = Int32(0)
                if rank == 0:
                    raw0 = _take(cnt_ptr, Int32(1))
                    u0 = raw0
                    if raw0 >= total_units:
                        u0 = Int32(-1)
                    _publish_pair_unit(bar_meta, meta_ptr, seq, u0)
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                while unit_idx >= 0:
                    g_mt = unit_idx // self.n_units
                    n_tile = unit_idx - g_mt * self.n_units
                    r_start = s0
                    r_mod = m0
                    l_mt = g_mt
                    if g_mt >= mt01:
                        r_start = s2
                        r_mod = m2
                        l_mt = g_mt - mt01
                    elif g_mt >= mt0:
                        r_start = s1
                        r_mod = m1
                        l_mt = g_mt - mt0
                    m_cta = r_start + l_mt * _M_PAIR + rank * _M_CTA
                    n_cta = r_mod * self.n_dim + n_tile * _N_PAIR + rank * _N_CTA
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        if primed != 0:
                            _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                        full_addr = _bar_address(bar + self.full_off + slot, Int32(0))
                        a_dst = base + slot * _STAGE_BYTES
                        b_dst = a_dst + _A_BYTES
                        k_bytes = k * _K_BYTES
                        _transfer(
                            a_dst,
                            a_desc,
                            (k_bytes, m_cta),
                            full_addr,
                            None,
                            self.a_policy,
                        )
                        _transfer(
                            b_dst,
                            b_desc,
                            (k_bytes, n_cta),
                            full_addr,
                            None,
                            self.b_policy,
                        )
                        _asm(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                            "r,r",
                            full_addr,
                            Int32(_STAGE_BYTES),
                        )
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                            primed = Int32(1)
                    seq += 1
                    if rank == 0:
                        raw = _take(cnt_ptr, Int32(1))
                        u_next = raw
                        if raw >= total_units:
                            u_next = Int32(-1)
                        _publish_pair_unit(bar_meta, meta_ptr, seq, u_next)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        elif warp == _MMA_WARP:
            if rank == 0:
                with cute.arch.elect_one():
                    slot = Int32(0)
                    phase = Int32(0)
                    local_tile = Int32(0)
                    seq = Int32(0)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                    while unit_idx >= 0:
                        acc_slot = local_tile & 1
                        acc_phase = (local_tile >> 1) & 1
                        if local_tile >= _ACC_SLOTS:
                            _wait_relaxed(
                                bar + self.acc_free_off + acc_slot, acc_phase ^ 1
                            )
                            tcgen05_fence_after()
                        acc = tbase + acc_slot * _N_PAIR
                        _wait_relaxed(bar + self.full_off + slot, phase)
                        tcgen05_fence_after()
                        a_smem0 = base + slot * _STAGE_BYTES
                        b_smem0 = a_smem0 + _A_BYTES
                        a_d0 = Int64((a_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        b_d0 = Int64((b_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        _mma_bf16(acc, a_d0, b_d0, 0)
                        for ks in cutlass.range_constexpr(1, 4):
                            _mma_bf16(
                                acc, a_d0 + Int64(ks * 2), b_d0 + Int64(ks * 2), 1
                            )
                        _done(bar + self.empty_off + slot, Int32(3))
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                        for _k in cutlass.range(1, self.k_tiles, unroll=1):
                            _wait_relaxed(bar + self.full_off + slot, phase)
                            tcgen05_fence_after()
                            a_smem = base + slot * _STAGE_BYTES
                            b_smem = a_smem + _A_BYTES
                            a_d = Int64((a_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            b_d = Int64((b_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            for ks in cutlass.range_constexpr(4):
                                _mma_bf16(
                                    acc, a_d + Int64(ks * 2), b_d + Int64(ks * 2), 1
                                )
                            _done(bar + self.empty_off + slot, Int32(3))
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                        _done(bar + self.acc_ready_off + acc_slot, Int32(3))
                        local_tile += 1
                        seq += 1
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        else:
            row0 = warp * 32
            first_row = row0 + (lane & 15)
            col_lane = (lane >> 4) * 16
            local_tile = Int32(0)
            seq = Int32(0)
            unit_idx = _read_unit(bar_meta, meta_ptr, seq)
            while unit_idx >= 0:
                acc_slot = local_tile & 1
                acc_phase = (local_tile >> 1) & 1
                g_mt = unit_idx // self.n_units
                n_tile = unit_idx - g_mt * self.n_units
                r_start = s0
                r_count = c0
                l_mt = g_mt
                if g_mt >= mt01:
                    r_start = s2
                    r_count = c2
                    l_mt = g_mt - mt01
                elif g_mt >= mt0:
                    r_start = s1
                    r_count = c1
                    l_mt = g_mt - mt0
                local_row_cta = l_mt * _M_PAIR + rank * _M_CTA
                m_cta = r_start + local_row_cta
                out_col_base = n_tile * _N_PAIR

                _wait_relaxed(bar + self.acc_ready_off + acc_slot, acc_phase)
                tcgen05_fence_after()
                tm = tbase + (row0 << 16) + acc_slot * _N_PAIR

                valid = r_count - local_row_cta
                row_elem_base = Int64(m_cta + first_row) * Int64(self.n_dim)

                for c in cutlass.range_constexpr(4):
                    v = _read_16rows(tm + c * 64)
                    if cutlass.const_expr(c == 3):
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            _notify(bar + self.acc_free_off + acc_slot, Int32(0))
                    if row0 < valid:
                        col = out_col_base + c * 64 + col_lane
                        byte_off = (row_elem_base + Int64(col)) * Int64(2)
                        if cutlass.const_expr(self.add_residual):
                            _store_bf16_pair_add_one_cs(
                                v,
                                out_base + byte_off,
                                res_base + byte_off,
                                valid - first_row,
                                self.n_dim,
                            )
                        else:
                            _store_bf16_pair_cs(
                                v, out_base + byte_off, valid - first_row, self.n_dim
                            )

                local_tile += 1
                seq += 1
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == _MMA_WARP:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)
        if (warp == _TMA_WARP) & (lane == 0):
            done_ctas = _take_acq_rel(cnt_ptr + Int64(4), Int32(1))
            if done_ctas == grid_ctas - 1:
                _reset_counter(cnt_ptr)


@dsl_user_op
def _add_two_v8_cs(a_ptr, b_ptr, o_ptr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            a_ptr.ir_value(loc=loc, ip=ip),
            b_ptr.ir_value(loc=loc, ip=ip),
            o_ptr.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 a<8>, b<8>; "
        "ld.global.cs.v8.b32 {a0,a1,a2,a3,a4,a5,a6,a7}, [$0]; "
        "ld.global.cs.v8.b32 {b0,b1,b2,b3,b4,b5,b6,b7}, [$1]; "
        "add.rn.bf16x2 a0, a0, b0; add.rn.bf16x2 a1, a1, b1; "
        "add.rn.bf16x2 a2, a2, b2; add.rn.bf16x2 a3, a3, b3; "
        "add.rn.bf16x2 a4, a4, b4; add.rn.bf16x2 a5, a5, b5; "
        "add.rn.bf16x2 a6, a6, b6; add.rn.bf16x2 a7, a7, b7; "
        "st.global.cs.v8.b32 [$2], {a0,a1,a2,a3,a4,a5,a6,a7}; }",
        "l,l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class AddTwoBf16Sm103:
    """256-bit streaming BF16 binary add ``a + b`` (coherent for in-place)."""

    def __init__(self, threads: int = 256):
        self.threads = threads

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mOut: cute.Tensor,
        n_vec: Int64,
        stream: cuda.CUstream,
    ):
        blocks = Int32((n_vec + Int64(self.threads - 1)) // Int64(self.threads))
        self.kernel(mA, mB, mOut, n_vec).launch(
            grid=(blocks, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mOut: cute.Tensor, n_vec: Int64):
        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        idx = Int64(bidx) * Int64(self.threads) + Int64(tidx)
        if idx < n_vec:
            off = idx * Int64(32)
            _add_two_v8_cs(
                Int64(mA.iterator.toint()) + off,
                Int64(mB.iterator.toint()) + off,
                Int64(mOut.iterator.toint()) + off,
            )


@cache
def _grid_ctas_2cta(device_index: int) -> int:
    props = torch.cuda.get_device_properties(device_index)
    return (props.multi_processor_count // 2) * 2


@cache
def _compile_gate_up_swiglu7(
    arch: tuple[int, int],
    k_dim: int,
    half_dim: int,
    stages: int,
    group_n: int,
    a_evict_first: bool,
    b_evict_last: bool,
):
    bf16_a = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=64),), assumed_align=32
    )
    bf16_b = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (2 * half_dim * k_dim,), assumed_align=32
    )
    i32_out = cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(divisibility=8),), assumed_align=32
    )
    cnt_t = cute.runtime.make_fake_compact_tensor(Int32, (2,), assumed_align=8)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        FusedGateUpSwiGLU7Sm103(
            k_dim,
            half_dim,
            stages=stages,
            group_n=group_n,
            a_evict_first=a_evict_first,
            b_evict_last=b_evict_last,
        ),
        bf16_a,
        bf16_b,
        i32_out,
        cnt_t,
        Int32(256),
        Float32(0.851),
        Float32(7.0),
        Int32(148),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fused_gate_up_swiglu7_v2 K=%s F=%s st=%s gn=%s ev=%s%s sm%s%s %.3f s",
        k_dim,
        half_dim,
        stages,
        group_n,
        int(a_evict_first),
        int(b_evict_last),
        *arch,
        perf_counter() - start,
    )
    return fn


@cache
def _compile_down_add(
    arch: tuple[int, int],
    k_dim: int,
    n_dim: int,
    add_residual: bool,
    stages: int,
    epi_wgs: int,
    group_n: int,
    a_evict_first: bool,
    b_evict_last: bool,
):
    bf16_a = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=64),), assumed_align=32
    )
    bf16_b = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (n_dim * k_dim,), assumed_align=32
    )
    i32_res = cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(divisibility=8),), assumed_align=32
    )
    i32_out = cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(divisibility=8),), assumed_align=32
    )
    cnt_t = cute.runtime.make_fake_compact_tensor(Int32, (2,), assumed_align=8)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        FusedDownAddSm103(
            k_dim,
            n_dim,
            add_residual=add_residual,
            stages=stages,
            epi_wgs=epi_wgs,
            group_n=group_n,
            a_evict_first=a_evict_first,
            b_evict_last=b_evict_last,
        ),
        bf16_a,
        bf16_b,
        i32_res,
        i32_out,
        cnt_t,
        Int32(256),
        Int32(148),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fused_down_add_v2 K=%s N=%s res=%s st=%s wg=%s gn=%s ev=%s%s sm%s%s %.3f s",
        k_dim,
        n_dim,
        add_residual,
        stages,
        epi_wgs,
        group_n,
        int(a_evict_first),
        int(b_evict_last),
        *arch,
        perf_counter() - start,
    )
    return fn


@cache
def _compile_multimod_gate_up_swiglu7(
    arch: tuple[int, int],
    k_dim: int,
    half_dim: int,
    num_modalities: int,
    stages: int,
    a_evict_first: bool,
    b_evict_last: bool,
):
    bf16_a = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=64),), assumed_align=32
    )
    bf16_b = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (num_modalities * 2 * half_dim * k_dim,), assumed_align=32
    )
    i32_out = cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(divisibility=8),), assumed_align=32
    )
    cnt_t = cute.runtime.make_fake_compact_tensor(Int32, (2,), assumed_align=8)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        MultiModGateUpSwiGLU7Sm103(
            k_dim,
            half_dim,
            num_modalities,
            stages=stages,
            a_evict_first=a_evict_first,
            b_evict_last=b_evict_last,
        ),
        bf16_a,
        bf16_b,
        i32_out,
        cnt_t,
        Int32(256),
        *(Int32(0),) * 12,
        Float32(0.851),
        Float32(7.0),
        Int32(148),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile multimod_gate_up_swiglu7 K=%s F=%s M=%s st=%s ev=%s%s sm%s%s %.3f s",
        k_dim,
        half_dim,
        num_modalities,
        stages,
        int(a_evict_first),
        int(b_evict_last),
        *arch,
        perf_counter() - start,
    )
    return fn


@cache
def _compile_multimod_down_add(
    arch: tuple[int, int],
    k_dim: int,
    n_dim: int,
    num_modalities: int,
    add_residual: bool,
    stages: int,
    a_evict_first: bool,
    b_evict_last: bool,
):
    bf16_a = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int64(divisibility=64),), assumed_align=32
    )
    bf16_b = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (num_modalities * n_dim * k_dim,), assumed_align=32
    )
    i32_res = cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(divisibility=8),), assumed_align=32
    )
    i32_out = cute.runtime.make_fake_compact_tensor(
        Int32, (cute.sym_int64(divisibility=8),), assumed_align=32
    )
    cnt_t = cute.runtime.make_fake_compact_tensor(Int32, (2,), assumed_align=8)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        MultiModDownAddSm103(
            k_dim,
            n_dim,
            num_modalities,
            add_residual=add_residual,
            stages=stages,
            a_evict_first=a_evict_first,
            b_evict_last=b_evict_last,
        ),
        bf16_a,
        bf16_b,
        i32_res,
        i32_out,
        cnt_t,
        Int32(256),
        *(Int32(0),) * 12,
        Int32(148),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile multimod_down_add K=%s N=%s M=%s res=%s st=%s ev=%s%s sm%s%s %.3f s",
        k_dim,
        n_dim,
        num_modalities,
        add_residual,
        stages,
        int(a_evict_first),
        int(b_evict_last),
        *arch,
        perf_counter() - start,
    )
    return fn


@cache
def _compile_add_two(arch: tuple[int, int]):
    def i32_t():
        return cute.runtime.make_fake_compact_tensor(
            Int32, (cute.sym_int64(divisibility=8),), assumed_align=32
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        AddTwoBf16Sm103(),
        i32_t(),
        i32_t(),
        i32_t(),
        Int64(1024),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    """Return inclusive-exclusive [lo, hi) byte span covering all addressed elements (handles strided views)."""
    base = t.data_ptr()
    if t.numel() == 0:
        return base, base
    lo_el = 0
    hi_el = 0
    for size, stride in zip(t.shape, t.stride(), strict=True):
        delta = (size - 1) * stride
        if delta < 0:
            lo_el += delta
        else:
            hi_el += delta
    es = t.element_size()
    return base + lo_el * es, base + (hi_el + 1) * es


def _check_no_overlap(a: torch.Tensor, b: torch.Tensor, label: str):
    a0, a1 = _tensor_byte_span(a)
    b0, b1 = _tensor_byte_span(b)
    if a0 < b1 and b0 < a1:
        raise ValueError(f"Memory overlap between {label} is not supported")


def _check_no_partial_overlap(a: torch.Tensor, b: torch.Tensor):
    if a.data_ptr() == b.data_ptr():
        return
    _check_no_overlap(a, b, "residual/input and out")


def fused_gate_up_swiglu7(
    x: torch.Tensor,
    w_up: torch.Tensor,
    *,
    counter: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    alpha: float = 1.702,
    limit: float = 7.0,
    stages: int = 7,
    group_n: int = 16,
    a_evict_first: bool = True,
    b_evict_last: bool = True,
) -> torch.Tensor:
    """Deterministic SM100/SM103 fused ``linear(x, w_up) -> tanh.approx.f32 SwiGLU7``."""
    half_alpha, lim = _validate_swiglu7_params(alpha, limit)
    if not x.is_cuda or x.device.index != torch.cuda.current_device():
        raise ValueError("Expected input on the current CUDA device")
    if w_up.device != x.device:
        raise ValueError("Expected w_up on the same device as x")
    if x.dtype != torch.bfloat16 or w_up.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 tensors")
    if not x.is_contiguous() or not w_up.is_contiguous():
        raise ValueError("Expected contiguous inputs")
    if x.ndim != 2 or w_up.ndim != 2 or w_up.shape[1] != x.shape[1]:
        raise ValueError(
            f"Shape mismatch: x={tuple(x.shape)}, w_up={tuple(w_up.shape)}"
        )
    tokens, k_dim = x.shape
    half_dim = w_up.shape[0] // 2
    if w_up.shape[0] % _N_PAIR != 0 or k_dim % _K_TILE != 0:
        raise ValueError(f"Incompatible weight shape {tuple(w_up.shape)}")
    if x.data_ptr() % 32 or w_up.data_ptr() % 32:
        raise ValueError("Expected 32-byte aligned tensors")
    arch = torch.cuda.get_device_capability(x.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    if out is None:
        out = torch.empty((tokens, half_dim), dtype=torch.bfloat16, device=x.device)
    else:
        if (
            out.device != x.device
            or out.shape != (tokens, half_dim)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.data_ptr() % 32
        ):
            raise ValueError(f"Invalid out tensor {tuple(out.shape)} {out.dtype}")
        _check_no_overlap(x, out, "x and out")
        _check_no_overlap(w_up, out, "w_up and out")
    if tokens == 0:
        return out
    cnt = _resolve_counter(x.device, counter)
    m_tiles = (tokens + _M_PAIR - 1) // _M_PAIR
    total_units = m_tiles * (half_dim // _N_CTA)
    grid_ctas = min(_grid_ctas_2cta(x.device.index), 2 * total_units)
    fn = _compile_gate_up_swiglu7(
        arch, k_dim, half_dim, stages, group_n, a_evict_first, b_evict_last
    )
    fn(
        x.view(-1),
        w_up.view(-1),
        out.view(torch.int32).view(-1),
        cnt,
        tokens,
        half_alpha,
        lim,
        grid_ctas,
    )
    return out


def co_resident_down_ctas(device_index: int) -> int:
    """Return ~90% even 2-CTA grid cap for co-resident FusedDownAddSm103 || 0-SMEM dispatch."""
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    return max(2, (int(sms * 0.90) // 2) * 2)


def fused_down_proj(
    x: torch.Tensor,
    w_down: torch.Tensor,
    *,
    counter: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    stages: int = 7,
    epi_wgs: int = 1,
    group_n: int = 24,
    a_evict_first: bool = False,
    b_evict_last: bool = True,
    max_ctas: int | None = None,
) -> torch.Tensor:
    """Bit-exact SM100/SM103 ``linear(x, w_down)`` with optional coherent residual add."""
    if not x.is_cuda or x.device.index != torch.cuda.current_device():
        raise ValueError("Expected input on the current CUDA device")
    if w_down.device != x.device:
        raise ValueError("Expected w_down on the same device as x")
    if x.dtype != torch.bfloat16 or w_down.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 tensors")
    if not x.is_contiguous() or not w_down.is_contiguous():
        raise ValueError("Expected contiguous inputs")
    if x.ndim != 2 or w_down.ndim != 2 or w_down.shape[1] != x.shape[1]:
        raise ValueError(
            f"Shape mismatch: x={tuple(x.shape)}, w_down={tuple(w_down.shape)}"
        )
    tokens, k_dim = x.shape
    n_dim = w_down.shape[0]
    if n_dim % _N_PAIR != 0 or k_dim % _K_TILE != 0:
        raise ValueError(f"Incompatible weight shape {tuple(w_down.shape)}")
    if x.data_ptr() % 32 or w_down.data_ptr() % 32:
        raise ValueError("Expected 32-byte aligned tensors")
    arch = torch.cuda.get_device_capability(x.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    add_res = residual is not None
    if add_res:
        if (
            residual.device != x.device
            or residual.shape != (tokens, n_dim)
            or residual.dtype != torch.bfloat16
            or not residual.is_contiguous()
            or residual.data_ptr() % 32
        ):
            raise ValueError(
                f"Invalid residual tensor {tuple(residual.shape)} {residual.dtype}"
            )
    if out is None:
        out = torch.empty((tokens, n_dim), dtype=torch.bfloat16, device=x.device)
    else:
        if (
            out.device != x.device
            or out.shape != (tokens, n_dim)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.data_ptr() % 32
        ):
            raise ValueError(f"Invalid out tensor {tuple(out.shape)} {out.dtype}")
        _check_no_overlap(x, out, "x and out")
        _check_no_overlap(w_down, out, "w_down and out")
    if add_res:
        _check_no_partial_overlap(residual, out)
    if max_ctas is not None:
        if (
            isinstance(max_ctas, bool)
            or not isinstance(max_ctas, int)
            or max_ctas < 2
            or max_ctas % 2 != 0
        ):
            raise ValueError(f"max_ctas must be an even integer >= 2, got {max_ctas}")
    if tokens == 0:
        return out
    cnt = _resolve_counter(x.device, counter)
    res_tensor = residual if add_res else out
    m_tiles = (tokens + _M_PAIR - 1) // _M_PAIR
    total_units = m_tiles * (n_dim // _N_PAIR)
    grid_ctas = min(_grid_ctas_2cta(x.device.index), 2 * total_units)
    if max_ctas is not None:
        grid_ctas = min(grid_ctas, max_ctas)
    fn = _compile_down_add(
        arch,
        k_dim,
        n_dim,
        add_res,
        stages,
        epi_wgs,
        group_n,
        a_evict_first,
        b_evict_last,
    )
    fn(
        x.view(-1),
        w_down.view(-1),
        res_tensor.view(torch.int32).view(-1),
        out.view(torch.int32).view(-1),
        cnt,
        tokens,
        grid_ctas,
    )
    return out


def add_two(
    a: torch.Tensor, b: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Bit-exact 256-bit streaming BF16 binary add ``a + b`` (in-place safe)."""
    if (
        not a.is_cuda
        or a.device != b.device
        or a.device.index != torch.cuda.current_device()
        or a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or a.shape != b.shape
        or not a.is_contiguous()
        or not b.is_contiguous()
        or a.data_ptr() % 32
        or b.data_ptr() % 32
        or a.numel() % 16 != 0
    ):
        return torch.add(a, b, out=out) if out is not None else a + b
    arch = torch.cuda.get_device_capability(a.device)
    if arch not in ((10, 0), (10, 3)):
        return torch.add(a, b, out=out) if out is not None else a + b
    if out is None:
        out = torch.empty_like(a)
    elif (
        out.device != a.device
        or out.shape != a.shape
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.data_ptr() % 32
    ):
        raise ValueError("Invalid out tensor for add_two")
    _check_no_partial_overlap(a, out)
    _check_no_partial_overlap(b, out)
    if a.numel() == 0:
        return out
    _compile_add_two(arch)(
        a.view(torch.int32).view(-1),
        b.view(torch.int32).view(-1),
        out.view(torch.int32).view(-1),
        a.numel() // 16,
    )
    return out


# Below 256 rows generic cuBLAS paths may select GEMV/split-K; on SM100/SM103 modality
# runs >=24 rows (Text 24..28, Audio 176..1292, Video >=2954) match 2-CTA tcgen05 bitwise.
_MIN_FUSED_ROWS = 256
_MIN_MULTIMOD_ROWS = 24
_MULTIMOD_MIN_MAIN_WAVES = 14


def _validate_partition_runs(
    runs: list[tuple[int, int, int]], rows: int, num_modalities: int
) -> list[tuple[int, int, int]]:
    """Validate that runs form an exact disjoint partition of [0, rows) with valid modalities."""
    nonempty: list[tuple[int, int, int]] = []
    for start, count, mod in runs:
        s, c, m = int(start), int(count), int(mod)
        if c < 0 or s < 0 or s + c > rows:
            raise ValueError(f"Invalid modality run {(s, c, m)} for rows={rows}")
        if m < 0 or m >= num_modalities:
            raise ValueError(
                f"Invalid modality id {m} for num_modalities={num_modalities}"
            )
        if c == 0:
            continue
        nonempty.append((s, c, m))
    ordered = sorted(nonempty, key=lambda r: r[0])
    cursor = 0
    for s, c, _ in ordered:
        if s != cursor:
            raise ValueError(
                f"Modality runs must partition [0, {rows}) without gaps or overlaps: {runs}"
            )
        cursor = s + c
    if cursor != rows:
        raise ValueError(f"Modality runs cover {cursor} rows, expected {rows}: {runs}")
    return nonempty


def _can_use_multimod(
    w_up_3d: torch.Tensor,
    w_down_3d: torch.Tensor,
    x: torch.Tensor,
    nonempty: list[tuple[int, int, int]],
    cnt_dn: torch.Tensor | None,
    residual: torch.Tensor | None,
    aux_stream: torch.cuda.Stream | None,
) -> bool:
    if not (2 <= len(nonempty) <= 3) or cnt_dn is None:
        return False
    if any(c < _MIN_MULTIMOD_ROWS for _, c, _ in nonempty):
        return False
    if (
        not x.is_cuda
        or x.device.index != torch.cuda.current_device()
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.ndim != 2
        or x.data_ptr() % 32 != 0
    ):
        return False
    rows, k_dim = x.shape
    if (
        w_up_3d.device != x.device
        or w_down_3d.device != x.device
        or w_up_3d.dtype != torch.bfloat16
        or w_down_3d.dtype != torch.bfloat16
        or not w_up_3d.is_contiguous()
        or not w_down_3d.is_contiguous()
        or w_up_3d.ndim != 3
        or w_down_3d.ndim != 3
        or w_up_3d.data_ptr() % 32 != 0
        or w_down_3d.data_ptr() % 32 != 0
    ):
        return False
    num_modalities, two_half, up_k = w_up_3d.shape
    down_modalities, n_dim, dn_k = w_down_3d.shape
    if (
        num_modalities != down_modalities
        or num_modalities <= 0
        or up_k != k_dim
        or two_half % _N_PAIR != 0
        or dn_k != two_half // 2
        or n_dim % _N_PAIR != 0
        or k_dim % _K_TILE != 0
        or dn_k % _K_TILE != 0
        or k_dim // _K_TILE < 7
        or dn_k // _K_TILE < 7
    ):
        return False
    arch = torch.cuda.get_device_capability(x.device)
    if arch not in ((10, 0), (10, 3)):
        return False
    if residual is not None and (
        residual.device != x.device
        or residual.shape != (rows, n_dim)
        or residual.dtype != torch.bfloat16
        or not residual.is_contiguous()
        or residual.data_ptr() % 32 != 0
    ):
        return False
    if aux_stream is None:
        return True
    pairs = _grid_ctas_2cta(x.device.index) // 2
    mts = [(c + _M_PAIR - 1) // _M_PAIR for _, c, _ in nonempty]
    main_mt, tot_mt = max(mts), sum(mts)
    n_up = (two_half // 2) // _N_CTA
    n_dn = n_dim // _N_PAIR
    w_main_up = (main_mt * n_up + pairs - 1) // pairs
    w_mm_up = (tot_mt * n_up + pairs - 1) // pairs
    w_main_dn = (main_mt * n_dn + pairs - 1) // pairs
    w_mm_dn = (tot_mt * n_dn + pairs - 1) // pairs
    return (
        w_mm_up == w_main_up and w_mm_dn <= w_main_dn + 1
    ) or w_main_up >= _MULTIMOD_MIN_MAIN_WAVES


def _run_specific_slice(
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x_slice: torch.Tensor,
    out_slice: torch.Tensor,
    *,
    res_slice: torch.Tensor | None,
    cnt_up: torch.Tensor,
    cnt_dn: torch.Tensor | None,
    swiglu_fn,
    alpha: float = 1.702,
    limit: float = 7.0,
):
    if x_slice.shape[0] >= _MIN_FUSED_ROWS:
        act = fused_gate_up_swiglu7(
            x_slice, w_up, counter=cnt_up, alpha=alpha, limit=limit
        )
        if res_slice is not None:
            fused_down_proj(
                act, w_down, counter=cnt_dn, residual=res_slice, out=out_slice
            )
        else:
            torch.mm(act, w_down.t(), out=out_slice)
        del act
    else:
        up = torch.mm(x_slice, w_up.t())
        act = swiglu_fn(up)
        del up
        if res_slice is not None:
            down = torch.mm(act, w_down.t())
            add_two(res_slice, down, out=out_slice)
            del down
        else:
            torch.mm(act, w_down.t(), out=out_slice)
        del act


def fast_specific_mlp(
    w_up_3d: torch.Tensor,
    w_down_3d: torch.Tensor,
    x: torch.Tensor,
    runs: list[tuple[int, int, int]],
    *,
    cnt_up: torch.Tensor,
    cnt_dn: torch.Tensor | None = None,
    cnt_aux_up: torch.Tensor | None = None,
    cnt_aux_dn: torch.Tensor | None = None,
    aux_stream: torch.cuda.Stream | None = None,
    residual: torch.Tensor | None = None,
    swiglu_fn=None,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor:
    """Deterministic modality-specific MLP with persistent MultiMod fusion + wave-aware aux_stream."""
    half_alpha, lim = _validate_swiglu7_params(alpha, limit)
    if swiglu_fn is None:

        def _default_swiglu(up: torch.Tensor) -> torch.Tensor:
            return fast_swiglu7(up, alpha=alpha, limit=limit)

        swiglu_fn = _default_swiglu
    elif alpha != 1.702 or limit != 7.0:
        raise ValueError(
            "Cannot pass custom alpha/limit together with an explicit swiglu_fn"
        )

    rows = x.shape[0]
    n_dim = w_down_3d.shape[1]
    if residual is not None:
        if (
            residual.device != x.device
            or residual.shape != (rows, n_dim)
            or residual.dtype != torch.bfloat16
            or not residual.is_contiguous()
        ):
            raise ValueError(
                f"Invalid residual tensor {tuple(residual.shape)} {residual.dtype}"
            )
        _check_no_overlap(x, residual, "x and residual")
        _check_no_overlap(w_up_3d, residual, "w_up_3d and residual")
        _check_no_overlap(w_down_3d, residual, "w_down_3d and residual")

    nonempty = _validate_partition_runs(runs, rows, w_up_3d.shape[0])
    if not nonempty:
        return residual if residual is not None else x.new_empty((rows, n_dim))

    if len(nonempty) == 1:
        _, _, mod = nonempty[0]
        if residual is not None:
            _run_specific_slice(
                w_up_3d[mod],
                w_down_3d[mod],
                x,
                residual,
                res_slice=residual,
                cnt_up=cnt_up,
                cnt_dn=cnt_dn,
                swiglu_fn=swiglu_fn,
                alpha=alpha,
                limit=limit,
            )
            return residual
        if rows >= _MIN_FUSED_ROWS:
            act = fused_gate_up_swiglu7(
                x, w_up_3d[mod], counter=cnt_up, alpha=alpha, limit=limit
            )
            out = torch.nn.functional.linear(act, w_down_3d[mod])
            del act
            return out
        up = torch.nn.functional.linear(x, w_up_3d[mod])
        act = swiglu_fn(up)
        del up
        return torch.nn.functional.linear(act, w_down_3d[mod])

    if _can_use_multimod(w_up_3d, w_down_3d, x, nonempty, cnt_dn, residual, aux_stream):
        rows, k_dim = x.shape
        num_modalities = w_up_3d.shape[0]
        half_dim = w_up_3d.shape[1] // 2
        n_dim = w_down_3d.shape[1]
        arch = torch.cuda.get_device_capability(x.device)
        grid_max = _grid_ctas_2cta(x.device.index)
        padded = nonempty + [(0, 0, 0)] * (3 - len(nonempty))
        (s0, c0, m0), (s1, c1, m1), (s2, c2, m2) = padded
        mt0 = (c0 + _M_PAIR - 1) // _M_PAIR if c0 > 0 else 0
        mt1 = (c1 + _M_PAIR - 1) // _M_PAIR if c1 > 0 else 0
        mt2 = (c2 + _M_PAIR - 1) // _M_PAIR if c2 > 0 else 0
        tot_mt = mt0 + mt1 + mt2

        act = torch.empty((rows, half_dim), dtype=torch.bfloat16, device=x.device)
        out = (
            residual
            if residual is not None
            else torch.empty((rows, n_dim), dtype=torch.bfloat16, device=x.device)
        )
        c_up_r = _resolve_counter(x.device, cnt_up)
        c_dn_r = _resolve_counter(x.device, cnt_dn)

        fn_up = _compile_multimod_gate_up_swiglu7(
            arch, k_dim, half_dim, num_modalities, 7, True, True
        )
        fn_up(
            x.view(-1),
            w_up_3d.view(-1),
            act.view(torch.int32).view(-1),
            c_up_r,
            rows,
            s0,
            c0,
            m0,
            mt0,
            s1,
            c1,
            m1,
            mt1,
            s2,
            c2,
            m2,
            mt2,
            half_alpha,
            lim,
            min(grid_max, 2 * tot_mt * (half_dim // _N_CTA)),
        )
        add_res = residual is not None
        res_t = residual if add_res else out
        fn_dn = _compile_multimod_down_add(
            arch, half_dim, n_dim, num_modalities, add_res, 7, False, True
        )
        fn_dn(
            act.view(-1),
            w_down_3d.view(-1),
            res_t.view(torch.int32).view(-1),
            out.view(torch.int32).view(-1),
            c_dn_r,
            rows,
            s0,
            c0,
            m0,
            mt0,
            s1,
            c1,
            m1,
            mt1,
            s2,
            c2,
            m2,
            mt2,
            min(grid_max, 2 * tot_mt * (n_dim // _N_PAIR)),
        )
        del act
        return out

    out = residual if residual is not None else x.new_empty((rows, n_dim))
    if aux_stream is None:
        for start, count, mod in nonempty:
            res_s = residual.narrow(0, start, count) if residual is not None else None
            _run_specific_slice(
                w_up_3d[mod],
                w_down_3d[mod],
                x.narrow(0, start, count),
                out.narrow(0, start, count),
                res_slice=res_s,
                cnt_up=cnt_up,
                cnt_dn=cnt_dn,
                swiglu_fn=swiglu_fn,
                alpha=alpha,
                limit=limit,
            )
        return out

    main_idx = max(range(len(nonempty)), key=lambda i: nonempty[i][1])
    main_start, main_count, main_mod = nonempty[main_idx]
    minor_runs = [r for i, r in enumerate(nonempty) if i != main_idx]

    main_ptrs = {cnt_up.data_ptr()} | (
        {cnt_dn.data_ptr()} if cnt_dn is not None else set()
    )
    if cnt_aux_up is None or cnt_aux_up.data_ptr() in main_ptrs:
        raise ValueError(
            "Distinct cnt_aux_up is required when aux_stream overlaps multiple runs"
        )
    if residual is not None and (
        cnt_aux_dn is None or cnt_dn is None or cnt_aux_dn.data_ptr() in main_ptrs
    ):
        raise ValueError(
            "Distinct cnt_aux_dn is required when aux_stream overlaps residual runs"
        )
    main_stream = torch.cuda.current_stream()
    aux_stream.wait_stream(main_stream)
    x.record_stream(aux_stream)
    out.record_stream(aux_stream)
    _run_specific_slice(
        w_up_3d[main_mod],
        w_down_3d[main_mod],
        x.narrow(0, main_start, main_count),
        out.narrow(0, main_start, main_count),
        res_slice=residual.narrow(0, main_start, main_count)
        if residual is not None
        else None,
        cnt_up=cnt_up,
        cnt_dn=cnt_dn,
        swiglu_fn=swiglu_fn,
        alpha=alpha,
        limit=limit,
    )
    with torch.cuda.stream(aux_stream):
        for start, count, mod in minor_runs:
            res_s = residual.narrow(0, start, count) if residual is not None else None
            _run_specific_slice(
                w_up_3d[mod],
                w_down_3d[mod],
                x.narrow(0, start, count),
                out.narrow(0, start, count),
                res_slice=res_s,
                cnt_up=cnt_aux_up,
                cnt_dn=cnt_aux_dn,
                swiglu_fn=swiglu_fn,
                alpha=alpha,
                limit=limit,
            )
    main_stream.wait_stream(aux_stream)
    return out
