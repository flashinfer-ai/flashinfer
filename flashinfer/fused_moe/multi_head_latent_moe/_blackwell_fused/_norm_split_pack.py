# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell (SM100/SM103) fused modality RMSNorm + BF16 split-pack projection.

Fuses modality RMSNorm (``[rows, 6144] BF16 -> normed [rows, 6144] BF16``) into
``FusedSplitPackSm103`` (``normed [rows, 6144] x weight [8192, 6144]^T -> send [W, rows, width] BF16``)
using dedicated independent warp-level norm producer warps (zero extra SMEM, zero extra TMEM,
zero named CTA barriers, explicit PTX ISA 9.5 ``fence.proxy.async.global`` producer/consumer
ordering, per-unit readiness acquisition across all N-strips, and cooperative last-CTA zero-reset).
"""

from __future__ import annotations

import logging  # noqa: I001
from functools import cache
from time import perf_counter

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute  # noqa: PLR0402
import torch
from cutlass import Int32, Int64, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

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
from ._fused_outer import (
    _ACC_SLOTS,
    _A_BYTES,
    _EVICT_LAST,
    _EVICT_NORMAL,
    _K_BYTES,
    _K_TILE,
    _META_SLOTS,
    _M_CTA,
    _M_PAIR,
    _N_CTA,
    _N_PAIR,
    _SPLIT_GROUP_N,
    _STAGES,
    _STAGE_BYTES,
    _SW128_DESC,
    _TMA_WARP,
    _MMA_WARP,
    _decode_tile_nstrip,
    _grid_ctas,
    _mma_bf16,
    _publish_pair_unit,
    _read_16rows,
    _read_unit,
    _reset_counter,
    _store_bf16_pair,
    _take_acqrel,
    _validate_stages,
    _wait_relaxed,
)

_LOG = logging.getLogger(__name__)

_NORM_DIM = 6144
_NORM_EPS_HEX = "0f358637bd"  # float32(1e-6)
_NORM_INV_DIM_HEX = "0f392aaaab"  # float32(1.0 / 6144.0)
_STATE_HEADER_WORDS = 4  # [gemm_claim, completed_ctas, norm_claim, reserved]
# Adaptive norm-producer tiers tuned on SM103 B300/GB300:
# - rows <= 6000 (HP8 25K/47K): 8 warps x 1 row/chunk cuts t=0 prologue wait in half.
# - 6000 < rows <= 12000 (HP4 25K/47K): 4 warps x 2 rows/chunk balances prologue & issue slots.
# - rows > 12000: 2 warps x 2 rows/chunk + L2::evict_first keeps W_split resident in L2.
_SMALL_PROLOGUE_ROW_THRESHOLD = 6000
_ADAPTIVE_ROW_THRESHOLD = 12000


def select_norm_split_config(rows: int) -> tuple[int, int, bool, bool]:
    """Return ``(warps_norm, rows_per_chunk, one_pass, evict_normed)`` for ``rows``."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError(f"rows must be a positive int, got {rows!r}")
    if rows <= _SMALL_PROLOGUE_ROW_THRESHOLD:
        return (8, 1, True, False)
    if rows <= _ADAPTIVE_ROW_THRESHOLD:
        return (4, 2, True, False)
    return (2, 2, True, True)


def state_words_for_rows(rows: int) -> int:
    """Minimum int32 state words required for ``rows`` (header + 2*m_tiles readiness slots, rounded to 4)."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError(f"rows must be a positive int, got {rows!r}")
    m_tiles = (rows + _M_PAIR - 1) // _M_PAIR
    raw = _STATE_HEADER_WORDS + 2 * m_tiles
    return ((raw + 3) // 4) * 4


def make_norm_split_state(
    rows: int, device: torch.device | None = None
) -> torch.Tensor:
    """Allocate a private zero-initialized self-resetting state buffer for ``fused_norm_split_pack``."""
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return torch.zeros(state_words_for_rows(rows), dtype=torch.int32, device=device)


def _check_no_partial_overlap(
    a: torch.Tensor, b: torch.Tensor, name_a: str, name_b: str
) -> None:
    a_lo = a.data_ptr()
    a_hi = a_lo + a.numel() * a.element_size()
    b_lo = b.data_ptr()
    b_hi = b_lo + b.numel() * b.element_size()
    if a_lo < b_hi and b_lo < a_hi:
        raise ValueError(f"Tensors {name_a} and {name_b} must not alias or overlap")


def compute_chunk_mapping(rows: int, rows_per_chunk: int) -> tuple[int, int, int]:
    """Return ``(m_tiles, chunks_per_half, total_chunks)`` for CPU tests and host validation."""
    if rows <= 0:
        raise ValueError("rows must be positive")
    if rows_per_chunk not in (1, 2, 4, 8, 16, 32):
        raise ValueError(
            f"rows_per_chunk must be in (1, 2, 4, 8, 16, 32), got {rows_per_chunk}"
        )
    m_tiles = (rows + _M_PAIR - 1) // _M_PAIR
    chunks_per_half = _M_CTA // rows_per_chunk
    total_chunks = 2 * m_tiles * chunks_per_half
    return m_tiles, chunks_per_half, total_chunks


@dsl_user_op
def _take_u32(addr, amount, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(amount).ir_value(loc=loc, ip=ip),
            ],
            "atom.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _publish_half_chunk(done_addr, *, loc=None, ip=None):
    """GPU-scope acq_rel atomic add publishing one completed chunk of a 128-row half-tile."""
    llvm.inline_asm(
        None,
        [Int64(done_addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 old; atom.acq_rel.gpu.global.add.u32 old, [$0], 1; }",
        "l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None):
    """PTX ISA 9.5 §9.7.15.4 cross-proxy global fence ordering generic stores and async TMA reads."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.global;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _wait_half_ready(done_addr, target: cutlass.Constexpr, *, loc=None, ip=None):
    """Spin on relaxed GPU load until all chunks of half-tile h complete, then acquire + proxy-fence."""
    llvm.inline_asm(
        None,
        [Int64(done_addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 v; .reg .pred p; "
        "L_wait: ld.relaxed.gpu.global.u32 v, [$0]; "
        f"setp.ne.u32 p, v, {int(target)}; "
        "@p bra L_wait; "
        "fence.acquire.gpu; "
        "fence.proxy.async.global; }",
        "l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _throttle_lookahead(
    gemm_claim_addr,
    half_h,
    strip0_units,
    strip0_gn,
    max_inflight,
    lookahead_m: cutlass.Constexpr,
    *,
    loc=None,
    ip=None,
):
    """Keep norm producer within ``lookahead_m`` M-tiles ahead of Strip 0 GEMM consumption."""
    llvm.inline_asm(
        None,
        [
            Int64(gemm_claim_addr).ir_value(loc=loc, ip=ip),
            Int32(half_h).ir_value(loc=loc, ip=ip),
            Int32(strip0_units).ir_value(loc=loc, ip=ip),
            Int32(strip0_gn).ir_value(loc=loc, ip=ip),
            Int32(max_inflight).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u32 gc, gm, max_h; .reg .pred in_s0, too_far; "
        "L_pace: ld.relaxed.gpu.global.u32 gc, [$0]; "
        "setp.lt.u32 in_s0, gc, $2; "
        "@!in_s0 bra L_go; "
        "add.u32 gm, gc, $4; "
        "div.u32 gm, gm, $3; "
        f"add.u32 gm, gm, {int(lookahead_m)}; "
        "shl.b32 max_h, gm, 1; "
        "setp.ge.u32 too_far, $1, max_h; "
        "@!too_far bra L_go; "
        "nanosleep.u32 256; "
        "bra L_pace; "
        "L_go: }",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_u32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_s64(addr, *, loc=None, ip=None):
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s64 $0, [$1];",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _norm_row_6144_2pass(
    x_row_ptr,
    w_row_ptr,
    y_row_ptr,
    lane,
    *,
    use_v8: bool = True,
    use_v8_w: bool = False,
    evict_x_p2: bool = True,
    evict_normed: bool = False,
    loc=None,
    ip=None,
):
    """Exact FP32 2-pass L2-hit warp RMSNorm for one 6144-element BF16 row (~32 regs/thread).

    Each lane processes 12 coalesced groups of 16 BF16 elements (192 elems/lane, 32 lanes = 6144).
    Preserves exact ``bf16_rn((f32(x) * inv_rms) * w_fp32)`` multiplication order.
    """
    p2_x_qual = "L1::no_allocate.L2::evict_first" if evict_x_p2 else "L1::no_allocate"
    # PTX ISA 9.5 §9.7.10.11 restricts .L2::evict_first on st.global to 256-bit stores.
    st_y_qual = (
        "L1::no_allocate.L2::evict_first"
        if (evict_normed and use_v8)
        else "L1::no_allocate"
    )
    w_decl = ".reg .b32 w<16>;" if use_v8_w else ".reg .f32 w<16>;"
    code = [
        "{ .reg .u64 xp, wp, yp, loff_b, loff_f;",
        ".reg .b32 x<8>, o<8>;",
        w_decl,
        ".reg .f32 f0, f1, inv, s0, s1, s2, s3, tmp;",
        ".reg .b64 pair, acc0, acc1, acc2, acc3, inv2, wpair;",
        "mov.b64 acc0, 0x0000000000000000;",
        "mov.b64 acc1, 0x0000000000000000;",
        "mov.b64 acc2, 0x0000000000000000;",
        "mov.b64 acc3, 0x0000000000000000;",
        "mul.wide.u32 loff_b, $3, 32;",
        "mul.wide.u32 loff_f, $3, 64;",
        "add.u64 xp, $0, loff_b;",
        "add.u64 wp, $1, loff_f;",
        "add.u64 yp, $2, loff_b;",
    ]

    # Pass 1: accumulate sum(x^2) in FP32 with 4 independent f32x2 chains.
    for g in range(12):
        off = g * 1024
        if use_v8:
            code.append(
                f"ld.global.L1::no_allocate.v8.b32 {{x0,x1,x2,x3,x4,x5,x6,x7}}, [xp+{off}];"
            )
        else:
            code.append(
                f"ld.global.L1::no_allocate.v4.b32 {{x0,x1,x2,x3}}, [xp+{off}];"
            )
            code.append(
                f"ld.global.L1::no_allocate.v4.b32 {{x4,x5,x6,x7}}, [xp+{off + 16}];"
            )
        for i in range(8):
            acc = f"acc{i & 3}"
            code.append(
                f"shl.b32 f0, x{i}, 16; and.b32 f1, x{i}, 0xffff0000; "
                f"mov.b64 pair, {{f0, f1}}; fma.rn.f32x2 {acc}, pair, pair, {acc};"
            )

    code.extend(
        [
            "add.rn.f32x2 acc0, acc0, acc1;",
            "add.rn.f32x2 acc2, acc2, acc3;",
            "add.rn.f32x2 acc0, acc0, acc2;",
            "mov.b64 {s0, s1}, acc0;",
            "add.rn.f32 s0, s0, s1;",
            "shfl.sync.bfly.b32 tmp, s0, 16, 0x1f, 0xffffffff; add.rn.f32 s0, s0, tmp;",
            "shfl.sync.bfly.b32 tmp, s0, 8, 0x1f, 0xffffffff; add.rn.f32 s0, s0, tmp;",
            "shfl.sync.bfly.b32 tmp, s0, 4, 0x1f, 0xffffffff; add.rn.f32 s0, s0, tmp;",
            "shfl.sync.bfly.b32 tmp, s0, 2, 0x1f, 0xffffffff; add.rn.f32 s0, s0, tmp;",
            "shfl.sync.bfly.b32 tmp, s0, 1, 0x1f, 0xffffffff; add.rn.f32 s0, s0, tmp;",
            f"fma.rn.f32 s0, s0, {_NORM_INV_DIM_HEX}, {_NORM_EPS_HEX};",
            "sqrt.rn.f32 s0, s0;",
            "div.rn.f32 inv, 0f3f800000, s0;",
            "mov.b64 inv2, {inv, inv};",
        ]
    )

    # Pass 2: re-read x from L2 (evict_first), apply (x * inv_rms) * w, store normed to L2.
    for g in range(12):
        off_b = g * 1024
        off_f = g * 2048
        if use_v8:
            code.append(
                f"ld.global.{p2_x_qual}.v8.b32 {{x0,x1,x2,x3,x4,x5,x6,x7}}, [xp+{off_b}];"
            )
        else:
            q4 = "L1::no_allocate"
            code.append(f"ld.global.{q4}.v4.b32 {{x0,x1,x2,x3}}, [xp+{off_b}];")
            code.append(f"ld.global.{q4}.v4.b32 {{x4,x5,x6,x7}}, [xp+{off_b + 16}];")
        if use_v8_w:
            code.append(
                f"ld.global.nc.v8.b32 {{w0,w1,w2,w3,w4,w5,w6,w7}}, [wp+{off_f}];"
            )
            code.append(
                f"ld.global.nc.v8.b32 {{w8,w9,w10,w11,w12,w13,w14,w15}}, [wp+{off_f + 32}];"
            )
        else:
            code.append(f"ld.global.nc.v4.f32 {{w0,w1,w2,w3}}, [wp+{off_f}];")
            code.append(f"ld.global.nc.v4.f32 {{w4,w5,w6,w7}}, [wp+{off_f + 16}];")
            code.append(f"ld.global.nc.v4.f32 {{w8,w9,w10,w11}}, [wp+{off_f + 32}];")
            code.append(f"ld.global.nc.v4.f32 {{w12,w13,w14,w15}}, [wp+{off_f + 48}];")
        for i in range(8):
            code.append(
                f"shl.b32 f0, x{i}, 16; and.b32 f1, x{i}, 0xffff0000; "
                f"mov.b64 pair, {{f0, f1}}; mul.rn.f32x2 pair, pair, inv2; "
                f"mov.b64 wpair, {{w{2 * i}, w{2 * i + 1}}}; mul.rn.f32x2 pair, pair, wpair; "
                f"mov.b64 {{f0, f1}}, pair; cvt.rn.bf16x2.f32 o{i}, f1, f0;"
            )
        if use_v8:
            code.append(
                f"st.global.{st_y_qual}.v8.b32 [yp+{off_b}], {{o0,o1,o2,o3,o4,o5,o6,o7}};"
            )
        else:
            code.append(
                f"st.global.L1::no_allocate.v4.b32 [yp+{off_b}], {{o0,o1,o2,o3}};"
            )
            code.append(
                f"st.global.L1::no_allocate.v4.b32 [yp+{off_b + 16}], {{o4,o5,o6,o7}};"
            )

    code.append("}")
    llvm.inline_asm(
        None,
        [
            Int64(x_row_ptr).ir_value(loc=loc, ip=ip),
            Int64(w_row_ptr).ir_value(loc=loc, ip=ip),
            Int64(y_row_ptr).ir_value(loc=loc, ip=ip),
            Int32(lane).ir_value(loc=loc, ip=ip),
        ],
        " ".join(code),
        "l,l,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _norm_row_6144_1pass(
    x_row_ptr,
    w_row_ptr,
    y_row_ptr,
    lane,
    *,
    use_v8: bool = True,
    use_v8_w: bool = False,
    evict_normed: bool = False,
    loc=None,
    ip=None,
):
    """Exact FP32 1-pass register-cached warp RMSNorm (96 b32 data regs, zero Pass-2 reads)."""
    # PTX ISA 9.5 §9.7.10.11 restricts .L2::evict_first on st.global to 256-bit stores.
    st_y_qual = (
        "L1::no_allocate.L2::evict_first"
        if (evict_normed and use_v8)
        else "L1::no_allocate"
    )
    w_decl = ".reg .b32 w<16>;" if use_v8_w else ".reg .f32 w<16>;"
    code = [
        "{ .reg .u64 xp, wp, yp, loff_b, loff_f;",
        ".reg .b32 o<8>;",
        w_decl,
        ".reg .f32 f0, f1, inv, s0, s1, tmp;",
        ".reg .b64 pair, acc0, acc1, acc2, acc3, inv2, wpair;",
        "mov.b64 acc0, 0x0000000000000000;",
        "mov.b64 acc1, 0x0000000000000000;",
        "mov.b64 acc2, 0x0000000000000000;",
        "mov.b64 acc3, 0x0000000000000000;",
        "mul.wide.u32 loff_b, $3, 32;",
        "mul.wide.u32 loff_f, $3, 64;",
        "add.u64 xp, $0, loff_b;",
        "add.u64 wp, $1, loff_f;",
        "add.u64 yp, $2, loff_b;",
    ]
    for g in range(12):
        code.append(f".reg .b32 x{g}_<8>;")

    for g in range(12):
        off = g * 1024
        if use_v8:
            regs = ",".join(f"x{g}_{i}" for i in range(8))
            code.append(
                f"ld.global.L1::no_allocate.L2::evict_first.v8.b32 {{{regs}}}, [xp+{off}];"
            )
        else:
            lo = ",".join(f"x{g}_{i}" for i in range(4))
            hi = ",".join(f"x{g}_{i}" for i in range(4, 8))
            code.append(f"ld.global.L1::no_allocate.v4.b32 {{{lo}}}, [xp+{off}];")
            code.append(f"ld.global.L1::no_allocate.v4.b32 {{{hi}}}, [xp+{off + 16}];")
        for i in range(8):
            acc = f"acc{i & 3}"
            code.append(
                f"shl.b32 f0, x{g}_{i}, 16; and.b32 f1, x{g}_{i}, 0xffff0000; "
                f"mov.b64 pair, {{f0, f1}}; fma.rn.f32x2 {acc}, pair, pair, {acc};"
            )

    code.extend(
        [
            "add.rn.f32x2 acc0, acc0, acc1;",
            "add.rn.f32x2 acc2, acc2, acc3;",
            "add.rn.f32x2 acc0, acc0, acc2;",
            "mov.b64 {s0, s1}, acc0;",
            "add.rn.f32 s0, s0, s1;",
            "shfl.sync.bfly.b32 tmp, s0, 16, 0x1f, 0xffffffff; add.rn.f32 s0, s0, tmp;",
            "shfl.sync.bfly.b32 tmp, s0, 8, 0x1f, 0xffffffff; add.rn.f32 s0, s0, tmp;",
            "shfl.sync.bfly.b32 tmp, s0, 4, 0x1f, 0xffffffff; add.rn.f32 s0, s0, tmp;",
            "shfl.sync.bfly.b32 tmp, s0, 2, 0x1f, 0xffffffff; add.rn.f32 s0, s0, tmp;",
            "shfl.sync.bfly.b32 tmp, s0, 1, 0x1f, 0xffffffff; add.rn.f32 s0, s0, tmp;",
            f"fma.rn.f32 s0, s0, {_NORM_INV_DIM_HEX}, {_NORM_EPS_HEX};",
            "sqrt.rn.f32 s0, s0;",
            "div.rn.f32 inv, 0f3f800000, s0;",
            "mov.b64 inv2, {inv, inv};",
        ]
    )

    for g in range(12):
        off_b = g * 1024
        off_f = g * 2048
        if use_v8_w:
            code.append(
                f"ld.global.nc.v8.b32 {{w0,w1,w2,w3,w4,w5,w6,w7}}, [wp+{off_f}];"
            )
            code.append(
                f"ld.global.nc.v8.b32 {{w8,w9,w10,w11,w12,w13,w14,w15}}, [wp+{off_f + 32}];"
            )
        else:
            code.append(f"ld.global.nc.v4.f32 {{w0,w1,w2,w3}}, [wp+{off_f}];")
            code.append(f"ld.global.nc.v4.f32 {{w4,w5,w6,w7}}, [wp+{off_f + 16}];")
            code.append(f"ld.global.nc.v4.f32 {{w8,w9,w10,w11}}, [wp+{off_f + 32}];")
            code.append(f"ld.global.nc.v4.f32 {{w12,w13,w14,w15}}, [wp+{off_f + 48}];")
        for i in range(8):
            code.append(
                f"shl.b32 f0, x{g}_{i}, 16; and.b32 f1, x{g}_{i}, 0xffff0000; "
                f"mov.b64 pair, {{f0, f1}}; mul.rn.f32x2 pair, pair, inv2; "
                f"mov.b64 wpair, {{w{2 * i}, w{2 * i + 1}}}; mul.rn.f32x2 pair, pair, wpair; "
                f"mov.b64 {{f0, f1}}, pair; cvt.rn.bf16x2.f32 o{i}, f1, f0;"
            )
        if use_v8:
            code.append(
                f"st.global.{st_y_qual}.v8.b32 [yp+{off_b}], {{o0,o1,o2,o3,o4,o5,o6,o7}};"
            )
        else:
            code.append(
                f"st.global.L1::no_allocate.v4.b32 [yp+{off_b}], {{o0,o1,o2,o3}};"
            )
            code.append(
                f"st.global.L1::no_allocate.v4.b32 [yp+{off_b + 16}], {{o4,o5,o6,o7}};"
            )

    code.append("}")
    llvm.inline_asm(
        None,
        [
            Int64(x_row_ptr).ir_value(loc=loc, ip=ip),
            Int64(w_row_ptr).ir_value(loc=loc, ip=ip),
            Int64(y_row_ptr).ir_value(loc=loc, ip=ip),
            Int32(lane).ir_value(loc=loc, ip=ip),
        ],
        " ".join(code),
        "l,l,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class FusedNormSplitPackSm103:
    """Fused modality RMSNorm + BF16 split projection [M, 6144] x [8192, 6144]^T -> [W, M, width]."""

    def __init__(
        self,
        peers: int,
        width: int,
        *,
        k_dim: int = _NORM_DIM,
        stages: int = _STAGES,
        group_n: int = _SPLIT_GROUP_N,
        warps_norm: int = 4,
        rows_per_chunk: int = 8,
        enable_norm: bool = True,
        one_pass: bool = False,
        use_v8: bool = True,
        use_v8_w: bool = False,
        evict_x_p2: bool = True,
        evict_normed: bool = False,
        lookahead_m: int = 0,
    ):
        if peers not in (4, 8) or peers * width != 8192 or width % _N_PAIR != 0:
            raise ValueError("Expected HP4 (4x2048) or HP8 (8x1024) layout")
        if k_dim != _NORM_DIM:
            raise ValueError(f"Expected k_dim={_NORM_DIM}, got {k_dim}")
        if warps_norm not in (1, 2, 3, 4, 6, 8):
            raise ValueError(
                f"Expected warps_norm in (1, 2, 3, 4, 6, 8), got {warps_norm}"
            )
        if rows_per_chunk not in (1, 2, 4, 8, 16, 32):
            raise ValueError(
                f"Expected rows_per_chunk in (1, 2, 4, 8, 16, 32), got {rows_per_chunk}"
            )
        if (
            isinstance(lookahead_m, bool)
            or not isinstance(lookahead_m, int)
            or lookahead_m < 0
        ):
            raise ValueError(
                f"Expected non-negative int lookahead_m, got {lookahead_m!r}"
            )
        if group_n <= 0:
            raise ValueError("group_n must be positive")
        stages = _validate_stages(stages, _STAGES)

        self.peers = peers
        self.width = width
        self.n_dim = peers * width
        self.k_dim = k_dim
        self.k_tiles = k_dim // _K_TILE
        self.n_units = self.n_dim // _N_PAIR
        self.tiles_per_peer = width // _N_PAIR
        self.stages = stages
        self.group_n = group_n
        self.warps_norm = warps_norm
        self.rows_per_chunk = rows_per_chunk
        self.chunks_per_half = _M_CTA // rows_per_chunk
        self.enable_norm = bool(enable_norm)
        self.one_pass = bool(one_pass)
        self.use_v8 = bool(use_v8)
        self.use_v8_w = bool(use_v8_w)
        self.evict_x_p2 = bool(evict_x_p2)
        self.evict_normed = bool(evict_normed)
        self.lookahead_m = lookahead_m
        self.threads = (6 + warps_norm) * 32

        self.storage = stages * _STAGE_BYTES
        self.full_off = 0
        self.empty_off = stages
        self.acc_ready_off = 2 * stages
        self.acc_free_off = 2 * stages + _ACC_SLOTS
        self.meta_ready_off = 2 * stages + 2 * _ACC_SLOTS
        self.num_bars = 2 * stages + 2 * _ACC_SLOTS + _META_SLOTS

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mIds: cute.Tensor,
        mNormW: cute.Tensor,
        mNormed: cute.Tensor,
        mB: cute.Tensor,
        mOut: cute.Tensor,
        mState: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a_mat = cute.make_tensor(
            cute.recast_ptr(mNormed.iterator, dtype=Uint8),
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
        self.kernel(
            mX, mIds, mNormW, mNormed, a_atom, b_atom, mOut, mState, rows, grid_ctas
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mIds: cute.Tensor,
        mNormW: cute.Tensor,
        mNormed: cute.Tensor,
        a_atom,
        b_atom,
        mOut: cute.Tensor,
        mState: cute.Tensor,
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
        n_half = m_tiles * 2
        total_units = m_tiles * self.n_units
        bar_meta = bar + self.meta_ready_off
        state_ptr = mState.iterator.toint()
        done_base = state_ptr + Int64(_STATE_HEADER_WORDS * 4)
        out_base = mOut.iterator.toint()

        if warp == _TMA_WARP:
            a_desc = _descriptor(a_atom)
            b_desc = _descriptor(b_atom)
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                primed = Int32(0)
                seq = Int32(0)
                last_ready_h = Int32(-1)
                if rank == 0:
                    raw0 = _take(state_ptr, Int32(1))
                    u0 = raw0 if raw0 < total_units else Int32(-1)
                    _publish_pair_unit(bar_meta, meta_ptr, seq, u0)
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                while unit_idx >= 0:
                    m_tile, n_tile = _decode_tile_nstrip(
                        unit_idx, m_tiles, self.n_units, self.group_n
                    )
                    consumer_h = m_tile * 2 + rank
                    m_cta = consumer_h * _M_CTA
                    n_cta = n_tile * _N_PAIR + rank * _N_CTA
                    if cutlass.const_expr(self.enable_norm):
                        if cutlass.const_expr(self.stages >= 2 and self.k_tiles >= 2):
                            # Peel k=0 and k=1 B TMA loads ahead of _wait_half_ready so
                            # independent weight fetches overlap with half-tile readiness
                            # acquire and proxy fence.
                            if primed != 0:
                                _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                            slot0 = slot
                            full0 = _bar_address(bar + self.full_off + slot0, Int32(0))
                            a_dst0 = base + slot0 * _STAGE_BYTES
                            _transfer(
                                a_dst0 + _A_BYTES,
                                b_desc,
                                (Int32(0), n_cta),
                                full0,
                                None,
                                _EVICT_LAST,
                            )
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                                primed = Int32(1)
                            if primed != 0:
                                _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                            slot1 = slot
                            full1 = _bar_address(bar + self.full_off + slot1, Int32(0))
                            a_dst1 = base + slot1 * _STAGE_BYTES
                            _transfer(
                                a_dst1 + _A_BYTES,
                                b_desc,
                                (Int32(_K_BYTES), n_cta),
                                full1,
                                None,
                                _EVICT_LAST,
                            )
                            if consumer_h != last_ready_h:
                                _wait_half_ready(
                                    done_base + Int64(consumer_h) * Int64(4),
                                    self.chunks_per_half,
                                )
                                last_ready_h = consumer_h
                            _transfer(
                                a_dst0,
                                a_desc,
                                (Int32(0), m_cta),
                                full0,
                                None,
                                _EVICT_NORMAL,
                            )
                            _asm(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                "r,r",
                                full0,
                                Int32(_STAGE_BYTES),
                            )
                            _transfer(
                                a_dst1,
                                a_desc,
                                (Int32(_K_BYTES), m_cta),
                                full1,
                                None,
                                _EVICT_NORMAL,
                            )
                            _asm(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                "r,r",
                                full1,
                                Int32(_STAGE_BYTES),
                            )
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                                primed = Int32(1)
                            k_start = 2
                        else:
                            if primed != 0:
                                _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                            full0 = _bar_address(bar + self.full_off + slot, Int32(0))
                            a_dst0 = base + slot * _STAGE_BYTES
                            _transfer(
                                a_dst0 + _A_BYTES,
                                b_desc,
                                (Int32(0), n_cta),
                                full0,
                                None,
                                _EVICT_LAST,
                            )
                            if consumer_h != last_ready_h:
                                _wait_half_ready(
                                    done_base + Int64(consumer_h) * Int64(4),
                                    self.chunks_per_half,
                                )
                                last_ready_h = consumer_h
                            _transfer(
                                a_dst0,
                                a_desc,
                                (Int32(0), m_cta),
                                full0,
                                None,
                                _EVICT_NORMAL,
                            )
                            _asm(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                "r,r",
                                full0,
                                Int32(_STAGE_BYTES),
                            )
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                                primed = Int32(1)
                            k_start = 1
                        for k in cutlass.range(k_start, self.k_tiles, unroll=1):
                            if primed != 0:
                                _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                            full_addr = _bar_address(
                                bar + self.full_off + slot, Int32(0)
                            )
                            a_dst = base + slot * _STAGE_BYTES
                            b_dst = a_dst + _A_BYTES
                            k_bytes = k * _K_BYTES
                            _transfer(
                                a_dst,
                                a_desc,
                                (k_bytes, m_cta),
                                full_addr,
                                None,
                                _EVICT_NORMAL,
                            )
                            _transfer(
                                b_dst,
                                b_desc,
                                (k_bytes, n_cta),
                                full_addr,
                                None,
                                _EVICT_LAST,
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
                    else:
                        for k in cutlass.range(self.k_tiles, unroll=1):
                            if primed != 0:
                                _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                            full_addr = _bar_address(
                                bar + self.full_off + slot, Int32(0)
                            )
                            a_dst = base + slot * _STAGE_BYTES
                            b_dst = a_dst + _A_BYTES
                            k_bytes = k * _K_BYTES
                            _transfer(
                                a_dst,
                                a_desc,
                                (k_bytes, m_cta),
                                full_addr,
                                None,
                                _EVICT_NORMAL,
                            )
                            _transfer(
                                b_dst,
                                b_desc,
                                (k_bytes, n_cta),
                                full_addr,
                                None,
                                _EVICT_LAST,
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
                        raw = _take(state_ptr, Int32(1))
                        u_next = raw if raw < total_units else Int32(-1)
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

        elif warp < 4:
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
                peer = n_tile // self.tiles_per_peer
                local_n = (n_tile - peer * self.tiles_per_peer) * _N_PAIR

                _wait_relaxed(bar + self.acc_ready_off + acc_slot, acc_phase)
                tcgen05_fence_after()
                tm = tbase + (row0 << 16) + acc_slot * _N_PAIR

                valid = rows - m_cta
                peer_base = (
                    Int64(peer) * Int64(rows) + Int64(m_cta + first_row)
                ) * self.width

                for c in cutlass.range_constexpr(4):
                    v = _read_16rows(tm + c * 64)
                    if cutlass.const_expr(c == 3):
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            _notify(bar + self.acc_free_off + acc_slot, Int32(0))
                    if row0 < valid:
                        col = local_n + c * 64 + col_lane
                        out_ptr = out_base + (peer_base + col) * 2
                        _store_bf16_pair(v, out_ptr, valid - first_row, self.width)

                local_tile += 1
                seq += 1
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        else:
            if cutlass.const_expr(self.enable_norm):
                x_base = mX.iterator.toint()
                ids_base = mIds.iterator.toint()
                nw_base = mNormW.iterator.toint()
                y_base = mNormed.iterator.toint()
                norm_claim_addr = state_ptr + Int64(8)
                total_chunks = n_half * self.chunks_per_half
                strip0_gn = min(self.group_n, self.n_units)
                strip0_units = m_tiles * strip0_gn
                max_inflight = grid_ctas // 2

                chunk_id = Int32(0)
                if lane == 0:
                    chunk_id = _take_u32(norm_claim_addr, Int32(1))
                chunk_id = cute.arch.shuffle_sync(chunk_id, offset=0)

                while chunk_id < total_chunks:
                    h = chunk_id // self.chunks_per_half
                    sub = chunk_id - h * self.chunks_per_half

                    if cutlass.const_expr(self.lookahead_m > 0):
                        if h >= 2 * self.lookahead_m:
                            if lane == 0:
                                _throttle_lookahead(
                                    state_ptr,
                                    h,
                                    strip0_units,
                                    Int32(strip0_gn),
                                    max_inflight,
                                    self.lookahead_m,
                                )
                            cute.arch.sync_warp()

                    row_base = h * _M_CTA + sub * self.rows_per_chunk
                    for r in cutlass.range(self.rows_per_chunk, unroll=1):
                        row = row_base + r
                        if row < rows:
                            mod_i32 = Int32(0)
                            if lane == 0:
                                raw_mod = Int32(
                                    _ld_global_s64(ids_base + Int64(row) * Int64(8))
                                )
                                # Clamp defensively to valid [0, 2] modality index to prevent OOB weight loads.
                                mod_i32 = cutlass.min(
                                    cutlass.max(raw_mod, Int32(0)), Int32(2)
                                )
                            mod_i32 = cute.arch.shuffle_sync(mod_i32, offset=0)
                            x_row_ptr = x_base + Int64(row) * Int64(_NORM_DIM * 2)
                            w_row_ptr = nw_base + Int64(mod_i32) * Int64(_NORM_DIM * 4)
                            y_row_ptr = y_base + Int64(row) * Int64(_NORM_DIM * 2)
                            if cutlass.const_expr(self.one_pass):
                                _norm_row_6144_1pass(
                                    x_row_ptr,
                                    w_row_ptr,
                                    y_row_ptr,
                                    lane,
                                    use_v8=self.use_v8,
                                    use_v8_w=self.use_v8_w,
                                    evict_normed=self.evict_normed,
                                )
                            else:
                                _norm_row_6144_2pass(
                                    x_row_ptr,
                                    w_row_ptr,
                                    y_row_ptr,
                                    lane,
                                    use_v8=self.use_v8,
                                    use_v8_w=self.use_v8_w,
                                    evict_x_p2=self.evict_x_p2,
                                    evict_normed=self.evict_normed,
                                )

                    _fence_proxy_async_global()
                    cute.arch.sync_warp()
                    if lane == 0:
                        _publish_half_chunk(done_base + Int64(h) * Int64(4))
                        chunk_id = _take_u32(norm_claim_addr, Int32(1))
                    chunk_id = cute.arch.shuffle_sync(chunk_id, offset=0)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == _MMA_WARP:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)
        if warp == _TMA_WARP:
            is_last = Int32(0)
            if lane == 0:
                done_ctas = _take_acqrel(state_ptr + Int64(4), Int32(1))
                is_last = Int32(done_ctas == grid_ctas - 1)
            is_last = cute.arch.shuffle_sync(is_last, offset=0)
            # Order lane 0's acq_rel completion observation before lanes 1..31 issue reset stores.
            cute.arch.sync_warp()
            if is_last != 0:
                if cutlass.const_expr(self.enable_norm):
                    idx = lane
                    while idx < n_half:
                        _st_global_u32(done_base + Int64(idx) * Int64(4), Int32(0))
                        idx += 32
                    if lane == 0:
                        _st_global_u32(state_ptr + Int64(8), Int32(0))
                        _st_global_u32(state_ptr + Int64(12), Int32(0))
                    _fence_acq_rel_gpu()
                    cute.arch.sync_warp()
                if lane == 0:
                    _reset_counter(state_ptr)


@cache
def _compile_norm_split_pack(
    arch,
    peers: int,
    width: int,
    stages: int,
    group_n: int,
    warps_norm: int,
    rows_per_chunk: int,
    enable_norm: bool,
    one_pass: bool,
    use_v8: bool,
    use_v8_w: bool,
    evict_x_p2: bool,
    evict_normed: bool,
    lookahead_m: int,
):
    align = 32 if use_v8 else 16
    w_align = 32 if use_v8_w else 16

    def bf16_vec(a):
        return cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (cute.sym_int64(divisibility=64),), assumed_align=a
        )

    ids_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int64, (cute.sym_int64(divisibility=1),), assumed_align=8
    )
    nw_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int64(divisibility=64),), assumed_align=w_align
    )
    state_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(divisibility=1),), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    t0 = perf_counter()
    fn = cute.compile(
        FusedNormSplitPackSm103(
            peers,
            width,
            stages=stages,
            group_n=group_n,
            warps_norm=warps_norm,
            rows_per_chunk=rows_per_chunk,
            enable_norm=enable_norm,
            one_pass=one_pass,
            use_v8=use_v8,
            use_v8_w=use_v8_w,
            evict_x_p2=evict_x_p2,
            evict_normed=evict_normed,
            lookahead_m=lookahead_m,
        ),
        bf16_vec(align),
        ids_t,
        nw_t,
        bf16_vec(align),
        bf16_vec(16),
        bf16_vec(32),
        state_t,
        Int32(0),
        Int32(0),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile norm_split_pack peers=%s wn=%s rpc=%s en=%s op=%s v8=%s ev=%s evn=%s la=%s sm%s%s %.3f s",
        peers,
        warps_norm,
        rows_per_chunk,
        enable_norm,
        one_pass,
        use_v8,
        evict_x_p2,
        evict_normed,
        lookahead_m,
        *arch,
        perf_counter() - t0,
    )
    return fn


def fused_norm_split_pack(
    x: torch.Tensor,
    ids: torch.Tensor,
    norm_weight: torch.Tensor,
    split_weight: torch.Tensor,
    peers: int,
    *,
    state: torch.Tensor,
    normed: torch.Tensor | None = None,
    send: torch.Tensor | None = None,
    stages: int = _STAGES,
    group_n: int = _SPLIT_GROUP_N,
    warps_norm: int | None = None,
    rows_per_chunk: int | None = None,
    enable_norm: bool = True,
    one_pass: bool | None = None,
    evict_x_p2: bool = True,
    evict_normed: bool | None = None,
    lookahead_m: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused modality RMSNorm + BF16 split-pack projection, returning ``(normed, send)``.

    Caller contract:
    - ``ids`` entries must lie in ``{0, 1, 2}`` (Video/Audio/Text modality indices; clamped
      defensively in-kernel to ``[0, 2]`` without host synchronization for CUDA Graph safety).
    - All writable outputs (``state``, ``send``, and ``normed`` when ``enable_norm=True``)
      must be disjoint from each other and from all read inputs.
    """
    if not x.is_cuda or x.device.index != torch.cuda.current_device():
        raise ValueError("Expected x on the current CUDA device")
    for name, t in (
        ("ids", ids),
        ("norm_weight", norm_weight),
        ("split_weight", split_weight),
        ("state", state),
    ):
        if t.device != x.device:
            raise ValueError(f"Expected {name} on the same CUDA device as x")
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise ValueError("Expected 16B-aligned contiguous BF16 x [rows, 6144]")
    if x.ndim != 2 or x.size(0) <= 0 or x.size(1) != _NORM_DIM:
        raise ValueError(
            f"Expected x [rows, {_NORM_DIM}] with rows>0, got {tuple(x.shape)}"
        )
    rows = x.size(0)
    if ids.dtype != torch.int64 or not ids.is_contiguous() or ids.shape != (rows,):
        raise ValueError(
            f"Expected contiguous int64 ids [{rows}], got {ids.dtype} {tuple(ids.shape)}"
        )
    if (
        norm_weight.dtype != torch.float32
        or not norm_weight.is_contiguous()
        or norm_weight.numel() != 3 * _NORM_DIM
        or norm_weight.data_ptr() % 16
    ):
        raise ValueError(
            "Expected 16B-aligned contiguous FP32 norm_weight of 3*6144 elements"
        )
    if (
        split_weight.dtype != torch.bfloat16
        or not split_weight.is_contiguous()
        or split_weight.shape != (8192, _NORM_DIM)
        or split_weight.data_ptr() % 16
    ):
        raise ValueError(
            "Expected 16B-aligned contiguous BF16 split_weight [8192, 6144]"
        )
    if peers not in (4, 8):
        raise ValueError(f"Expected peers in (4, 8), got {peers}")
    width = 8192 // peers
    need_words = state_words_for_rows(rows)
    if (
        state.dtype != torch.int32
        or state.ndim != 1
        or not state.is_contiguous()
        or state.numel() < need_words
        or state.data_ptr() % 16
    ):
        raise ValueError(
            f"Expected 16B-aligned contiguous int32 state with >= {need_words} elements"
        )
    arch = torch.cuda.get_device_capability(x.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")

    if normed is None:
        if not enable_norm:
            raise ValueError("enable_norm=False requires a preallocated normed tensor")
        normed = torch.empty_like(x)
    else:
        if (
            normed.shape != x.shape
            or normed.dtype != torch.bfloat16
            or not normed.is_contiguous()
            or normed.device != x.device
            or normed.data_ptr() % 16
        ):
            raise ValueError("Invalid preallocated normed tensor")
    if send is None:
        send = x.new_empty((peers, rows, width))
    else:
        if (
            send.shape != (peers, rows, width)
            or send.dtype != torch.bfloat16
            or not send.is_contiguous()
            or send.device != x.device
            or send.data_ptr() % 32
        ):
            raise ValueError("Invalid preallocated send tensor")

    # Reject any overlap between writable buffers (state, send, normed) and other operands.
    read_inputs = (
        ("x", x),
        ("ids", ids),
        ("norm_weight", norm_weight),
        ("split_weight", split_weight),
    )
    for r_name, r_tensor in read_inputs:
        _check_no_partial_overlap(state, r_tensor, "state", r_name)
        _check_no_partial_overlap(send, r_tensor, "send", r_name)
        if enable_norm:
            _check_no_partial_overlap(normed, r_tensor, "normed", r_name)
    _check_no_partial_overlap(state, normed, "state", "normed")
    _check_no_partial_overlap(state, send, "state", "send")
    _check_no_partial_overlap(normed, send, "normed", "send")

    m_tiles = (rows + _M_PAIR - 1) // _M_PAIR
    total_units = m_tiles * (8192 // _N_PAIR)
    grid_ctas = _grid_ctas(x.device, total_units)
    use_v8 = (x.data_ptr() % 32 == 0) and (normed.data_ptr() % 32 == 0)
    use_v8_w = norm_weight.data_ptr() % 32 == 0

    def_wn, def_rpc, def_1p, def_ef = select_norm_split_config(rows)
    if warps_norm is None:
        warps_norm = def_wn
    if rows_per_chunk is None:
        rows_per_chunk = def_rpc
    if one_pass is None:
        one_pass = def_1p
    if evict_normed is None:
        evict_normed = def_ef

    _compile_norm_split_pack(
        arch,
        peers,
        width,
        stages,
        group_n,
        warps_norm,
        rows_per_chunk,
        enable_norm,
        one_pass,
        use_v8,
        use_v8_w,
        evict_x_p2,
        evict_normed,
        lookahead_m,
    )(
        x.view(-1),
        ids.view(-1),
        norm_weight.view(-1),
        normed.view(-1),
        split_weight.view(-1),
        send.view(-1),
        state,
        rows,
        grid_ctas,
    )
    return normed, send


def modality_rmsnorm(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    runs: list[tuple[int, int, int]] | tuple[tuple[int, int, int], ...],
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact FP32 modality-conditioned RMSNorm fallback returning BF16 ``[rows, hidden]``."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"Expected 2D BF16 tensor x, got {tuple(x.shape)} {x.dtype}")
    hidden = x.shape[1]
    w2d = norm_weight.view(-1, hidden)
    out = torch.empty_like(x)
    for start, count, mod in runs:
        if count <= 0:
            continue
        part = x.narrow(0, start, count).float()
        inv_rms = (part.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
        out.narrow(0, start, count).copy_((part * inv_rms) * w2d[mod])
    return out
