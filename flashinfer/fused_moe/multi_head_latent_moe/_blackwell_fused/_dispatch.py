# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact SM100/SM103 fused routing-plan, global-gain probe, and NVFP4/MXFP8 quantize-fanout.

Eliminates four separate stages of the baseline NVFP4 routed dispatch pipeline:
1. ``_plan_cute._Fill`` (and its unused ``src`` random scatter + ``blk_e`` binary search),
2. ``torch.searchsorted(owners, keys, right=True)`` + ``ends.mul_(128)``,
3. Three Triton global-gain kernels (``_sm120_probe``, ``_sm120_max``, ``_choose_gain``),
4. Redundant global ``pos`` read and L1-allocating scatter stores in ``QuantizeFanoutNvfp4``.

All arithmetic matches FlashInfer ``_nvfp4.py`` and ``preprocess.QuantizeFanoutNvfp4``
to 0-bit diff (``abs_max == 0``), including dynamic non-unit gains and NaN/zero edges.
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
from ._primitives import _asm, shared_address
from ._primitives import _encode_nvfp4_block

_LOG = logging.getLogger(__name__)
_TOP_K = 8
_DIM = 512
_EXPERTS = 256
_BLOCK = 128
_WARPS = 4
_LANES = 32
_SCAN_THREADS = 1024
_GAIN_THREADS = 256
_POS_INF_BITS = 0x7F800000


@dsl_user_op
def _f32_to_i32(v, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _i32_to_f32(v, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(v).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_abs_or_inf_bits(word, *, loc=None, ip=None):
    """Return max(|lo|, |hi|) as non-negative FP32 bits, mapping any NaN to +inf (0x7f800000)."""
    code = (
        "{ .reg .u32 a, b, inf; .reg .pred na, nb; "
        "mov.u32 inf, 0x7f800000; "
        "shl.b32 a, $1, 16; and.b32 a, a, 0x7fffffff; "
        "setp.gt.u32 na, a, inf; selp.u32 a, inf, a, na; "
        "and.b32 b, $1, 0x7fff0000; "
        "setp.gt.u32 nb, b, inf; selp.u32 b, inf, b, nb; "
        "max.s32 $0, a, b; }"
    )
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(word).ir_value(loc=loc, ip=ip)],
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
def _ld_v8_noalloc(addr, *, loc=None, ip=None):
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 8),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.v8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_v4x2_noalloc(addr, *, loc=None, ip=None):
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 8),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.v4.b32 {$0,$1,$2,$3}, [$8]; "
        "ld.global.L1::no_allocate.v4.b32 {$4,$5,$6,$7}, [$8+16];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _st_v2_noalloc(addr, a, b, *, loc=None, ip=None):
    _asm(
        "st.global.L1::no_allocate.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        cutlass.Int64(addr),
        cutlass.Int32(a),
        cutlass.Int32(b),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v4_noalloc(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        "st.global.L1::no_allocate.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        cutlass.Int64(addr),
        cutlass.Int32(a),
        cutlass.Int32(b),
        cutlass.Int32(c),
        cutlass.Int32(d),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_u32_noalloc(addr, v, *, loc=None, ip=None):
    _asm(
        "st.global.L1::no_allocate.b32 [$0], $1;",
        "l,r",
        cutlass.Int64(addr),
        cutlass.Int32(v),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_max_i32_gpu(ptr_addr, val, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int64(ptr_addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.global.relaxed.gpu.max.s32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atomic_add_acqrel_gpu(ptr_addr, val, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int64(ptr_addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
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
def _ld_acquire_i32_gpu(ptr_addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(ptr_addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.s32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _reset_peak_done_u64(ptr_addr, *, loc=None, ip=None):
    """GPU-scoped release 64-bit reset of the 8-byte [peak, done] scratch pair."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(ptr_addr).ir_value(loc=loc, ip=ip)],
        "st.release.gpu.global.u64 [$0], 0;",
        "l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _warp_scan_add(v: cutlass.Int32, lane: cutlass.Int32) -> cutlass.Int32:
    for i in cutlass.range_constexpr(5):
        u = cute.arch.shuffle_sync_up(v, 1 << i)
        if lane >= (1 << i):
            v = v + u
    return v


@cute.jit
def _write_gain_from_peak(
    peak_bits: cutlass.Int32, bound: cutlass.Float32, mGain: cute.Tensor
):
    peak = _i32_to_f32(peak_bits)
    eff_bound = cutlass.max(bound, cutlass.Float32(1.0))
    a = peak * eff_bound
    exp = _f32_to_i32(a) >> 23
    shift = cutlass.select_(
        a <= cutlass.Float32(0.25),
        cutlass.min(cutlass.Int32(24), cutlass.Int32(126) - exp),
        cutlass.Int32(0),
    )
    mGain[0] = _i32_to_f32((cutlass.Int32(127) + shift) << 23)
    mGain[1] = _i32_to_f32((cutlass.Int32(127) - shift) << 23)


class FastScanAndProbe:
    """Single-CTA group scan writing offs[g] and ends[g] directly, plus optional NVFP4 gain probe."""

    def __init__(self, *, bm: int = _BLOCK, probe_gain: bool = True):
        self.bm = bm
        self.probe_gain = probe_gain

    @cute.jit
    def __call__(
        self,
        mCnt: cute.Tensor,
        mOffs: cute.Tensor,
        mEnds: cute.Tensor,
        mX: cute.Tensor,
        mBound: cute.Tensor,
        mPeak: cute.Tensor,
        mGain: cute.Tensor,
        mDone: cute.Tensor,
        x_words: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mCnt, mOffs, mEnds, mX, mBound, mPeak, mGain, mDone, x_words
        ).launch(
            grid=[1, 1, 1],
            block=[_SCAN_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mCnt: cute.Tensor,
        mOffs: cute.Tensor,
        mEnds: cute.Tensor,
        mX: cute.Tensor,
        mBound: cute.Tensor,
        mPeak: cute.Tensor,
        mGain: cute.Tensor,
        mDone: cute.Tensor,
        x_words: cutlass.Int64,
    ):
        BM = self.bm
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx & 31
        warp = tidx >> 5
        groups = cute.size(mCnt)

        @cute.struct
        class SharedStorage:
            warp_sum: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 33], 16]
            warp_max: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 8], 16]

        storage = cutlass.utils.SmemAllocator().allocate(SharedStorage)
        sWarp = storage.warp_sum.get_tensor(cute.make_layout(33))
        sMax = storage.warp_max.get_tensor(cute.make_layout(8))

        # 1) Block-count prefix scan -> direct mOffs[g] = run * BM and mEnds[g] = incl * BM.
        per = (groups + _SCAN_THREADS - 1) // _SCAN_THREADS
        g0 = tidx * per
        g1 = cutlass.min(g0 + per, groups)
        s = cutlass.Int32(0)
        for g in cutlass.range(g0, g1, unroll=1):
            s = s + (mCnt[g] + BM - 1) // BM

        v = _warp_scan_add(s, lane)
        if lane == 31:
            sWarp[warp] = v
        cute.arch.sync_threads()
        if warp == 0:
            w = sWarp[lane]
            w = _warp_scan_add(w, lane)
            sWarp[lane] = w
        cute.arch.sync_threads()
        if warp > 0:
            v = v + sWarp[warp - 1]
        run = v - s
        for g in cutlass.range(g0, g1, unroll=1):
            mOffs[g] = run * BM
            run = run + (mCnt[g] + BM - 1) // BM
            mEnds[g] = run * BM

        # 2) Optional exact early-exit NVFP4 global-gain probe on the first 512 BF16 elements (256 int32 words).
        if cutlass.const_expr(self.probe_gain):
            if tidx < 256:
                local_max = cutlass.Int32(0)
                if x_words >= 256:
                    local_max = _bf16x2_abs_or_inf_bits(mX[tidx])
                local_max = cute.arch.warp_redux_sync(local_max, "max")
                if lane == 0:
                    sMax[warp] = local_max
            cute.arch.sync_threads()
            if tidx == 0:
                mDone[0] = cutlass.Int32(0)
                if x_words >= 256:
                    peak_bits = sMax[0]
                    for w_i in cutlass.range_constexpr(1, 8):
                        peak_bits = cutlass.max(peak_bits, sMax[w_i])
                    peak_f = _i32_to_f32(peak_bits)
                    bound = mBound[0]
                    a = peak_f * cutlass.max(bound, cutlass.Float32(1.0))
                    certified = cutlass.select_(
                        a > cutlass.Float32(0.25), cutlass.Int32(1), cutlass.Int32(0)
                    )
                    mPeak[0] = peak_bits
                    mPeak[1] = certified
                    if certified != 0:
                        mGain[0] = cutlass.Float32(1.0)
                        mGain[1] = cutlass.Float32(1.0)
                else:
                    mPeak[0] = cutlass.Int32(0)
                    mPeak[1] = cutlass.Int32(0)


class GainFallback:
    """Exact full-tensor NVFP4 gain reduction; returns immediately when probe certified unit gain."""

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mBound: cute.Tensor,
        mPeak: cute.Tensor,
        mGain: cute.Tensor,
        mDone: cute.Tensor,
        x_words: cutlass.Int64,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(mX, mBound, mPeak, mGain, mDone, x_words).launch(
            grid=[grid_x, 1, 1],
            block=[_GAIN_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mBound: cute.Tensor,
        mPeak: cute.Tensor,
        mGain: cute.Tensor,
        mDone: cute.Tensor,
        x_words: cutlass.Int64,
    ):
        sMax = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout(8), 16
        )
        if mPeak[1] == 0:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            lane = tidx & 31
            warp = tidx >> 5

            local_max = cutlass.Int32(0)
            # Process 4 int32 words (8 BF16 elements = 16 bytes) per thread per stride.
            vec_words = x_words >> 2
            idx = cutlass.Int64(bidx) * _GAIN_THREADS + tidx
            stride = cutlass.Int64(gdim) * _GAIN_THREADS
            while idx < vec_words:
                tW = cute.make_rmem_tensor((4,), cutlass.Int32)
                cute.autovec_copy(cute.local_tile(mX, (4,), (idx,)), tW)
                for j in cutlass.range_constexpr(4):
                    local_max = cutlass.max(local_max, _bf16x2_abs_or_inf_bits(tW[j]))
                idx = idx + stride
            # Tail words if x_words is not divisible by 4 (only happens for tiny unit tests).
            tail_base = vec_words << 2
            if bidx == 0 and tail_base + tidx < x_words:
                local_max = cutlass.max(
                    local_max, _bf16x2_abs_or_inf_bits(mX[tail_base + tidx])
                )

            local_max = cute.arch.warp_redux_sync(local_max, "max")
            if lane == 0:
                sMax[warp] = local_max
            cute.arch.sync_threads()
            if tidx == 0:
                blk_max = sMax[0]
                for w_i in cutlass.range_constexpr(1, 8):
                    blk_max = cutlass.max(blk_max, sMax[w_i])
                _atomic_max_i32_gpu(mPeak.iterator.toint(), blk_max)
                prev = _atomic_add_acqrel_gpu(mDone.iterator.toint(), cutlass.Int32(1))
                if prev == gdim - 1:
                    final_bits = _ld_acquire_i32_gpu(mPeak.iterator.toint())
                    _write_gain_from_peak(final_bits, mBound[0], mGain)


class FastScanAndGain1Wave:
    """Single-kernel 1-wave group scan + NVFP4 global-gain probe + self-resetting full fallback.

    Eliminates the second GainFallback launch on unit-gain inputs while widening the fallback
    grid to ``sms * 1024`` threads. ``mPeakDone`` is a persistent, initially-zeroed, 8-byte
    aligned ``int32[2]`` pair ``[peak_bits, done_ctas]`` reset to ``[0, 0]`` by the last CTA
    on the fallback path (and untouched on the certified unit-gain path).
    """

    def __init__(self, *, bm: int = _BLOCK):
        if isinstance(bm, bool) or not isinstance(bm, int) or bm <= 0:
            raise ValueError(f"Expected positive integer block size bm, got {bm!r}")
        self.bm = bm

    @cute.jit
    def __call__(
        self,
        mCnt: cute.Tensor,
        mOffs: cute.Tensor,
        mEnds: cute.Tensor,
        mX: cute.Tensor,
        mBound: cute.Tensor,
        mPeakDone: cute.Tensor,
        mGain: cute.Tensor,
        x_words: cutlass.Int64,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(mCnt, mOffs, mEnds, mX, mBound, mPeakDone, mGain, x_words).launch(
            grid=[grid_x, 1, 1],
            block=[_SCAN_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mCnt: cute.Tensor,
        mOffs: cute.Tensor,
        mEnds: cute.Tensor,
        mX: cute.Tensor,
        mBound: cute.Tensor,
        mPeakDone: cute.Tensor,
        mGain: cute.Tensor,
        x_words: cutlass.Int64,
    ):
        BM = self.bm
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = tidx & 31
        warp = tidx >> 5
        groups = cute.size(mCnt)

        @cute.struct
        class SharedStorage:
            warp_sum: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 33], 16]
            warp_max: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 32], 16]
            probe_cert: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1], 16]

        storage = cutlass.utils.SmemAllocator().allocate(SharedStorage)
        sWarp = storage.warp_sum.get_tensor(cute.make_layout(33))
        sMax = storage.warp_max.get_tensor(cute.make_layout(32))
        sCert = storage.probe_cert.get_tensor(cute.make_layout(1))

        # 1) CTA 0 computes exact padded offs[g] and ends[g].
        if bidx == 0:
            per = (groups + _SCAN_THREADS - 1) // _SCAN_THREADS
            g0 = tidx * per
            g1 = cutlass.min(g0 + per, groups)
            s = cutlass.Int32(0)
            for g in cutlass.range(g0, g1, unroll=1):
                s = s + (mCnt[g] + BM - 1) // BM
            v = _warp_scan_add(s, lane)
            if lane == 31:
                sWarp[warp] = v
            cute.arch.sync_threads()
            if warp == 0:
                w = sWarp[lane]
                w = _warp_scan_add(w, lane)
                sWarp[lane] = w
            cute.arch.sync_threads()
            if warp > 0:
                v = v + sWarp[warp - 1]
            run = v - s
            for g in cutlass.range(g0, g1, unroll=1):
                mOffs[g] = run * BM
                run = run + (mCnt[g] + BM - 1) // BM
                mEnds[g] = run * BM

        # 2) Every CTA independently probes the immutable first 512 BF16 elements (1 KiB L2-hot).
        if tidx < 256:
            pmax = cutlass.Int32(0)
            if x_words >= 256:
                pmax = _bf16x2_abs_or_inf_bits(mX[tidx])
            pmax = cute.arch.warp_redux_sync(pmax, "max")
            if lane == 0:
                sMax[warp] = pmax
        cute.arch.sync_threads()
        if tidx == 0:
            cert = cutlass.Int32(0)
            if x_words >= 256:
                pb = sMax[0]
                for wi in cutlass.range_constexpr(1, 8):
                    pb = cutlass.max(pb, sMax[wi])
                a = _i32_to_f32(pb) * cutlass.max(mBound[0], cutlass.Float32(1.0))
                cert = cutlass.select_(
                    a > cutlass.Float32(0.25), cutlass.Int32(1), cutlass.Int32(0)
                )
            sCert[0] = cert
            if (bidx == 0) & (cert != 0):
                mGain[0] = cutlass.Float32(1.0)
                mGain[1] = cutlass.Float32(1.0)
        cute.arch.sync_threads()

        # 3) Cold fallback path: full-tensor reduction + last-CTA gain write & 64-bit self-reset.
        if sCert[0] == 0:
            local_max = cutlass.Int32(0)
            vec_words = x_words >> 2
            idx = cutlass.Int64(bidx) * _SCAN_THREADS + tidx
            stride = cutlass.Int64(gdim) * _SCAN_THREADS
            while idx < vec_words:
                tW = cute.make_rmem_tensor((4,), cutlass.Int32)
                cute.autovec_copy(cute.local_tile(mX, (4,), (idx,)), tW)
                for j in cutlass.range_constexpr(4):
                    local_max = cutlass.max(local_max, _bf16x2_abs_or_inf_bits(tW[j]))
                idx = idx + stride
            tail_base = vec_words << 2
            if bidx == 0 and tail_base + tidx < x_words:
                local_max = cutlass.max(
                    local_max, _bf16x2_abs_or_inf_bits(mX[tail_base + tidx])
                )
            local_max = cute.arch.warp_redux_sync(local_max, "max")
            if lane == 0:
                sMax[warp] = local_max
            cute.arch.sync_threads()
            if tidx == 0:
                blk_max = sMax[0]
                for wi in cutlass.range_constexpr(1, 32):
                    blk_max = cutlass.max(blk_max, sMax[wi])
                pd_ptr = mPeakDone.iterator.toint()
                _atomic_max_i32_gpu(pd_ptr, blk_max)
                prev = _atomic_add_acqrel_gpu(
                    pd_ptr + cutlass.Int64(4), cutlass.Int32(1)
                )
                if prev == gdim - 1:
                    final_bits = _ld_acquire_i32_gpu(pd_ptr)
                    _write_gain_from_peak(final_bits, mBound[0], mGain)
                    _reset_peak_done_u64(pd_ptr)


@dsl_user_op
def _e4m3_inv_f32(code_u32, *, loc=None, ip=None):
    """Exact IEEE-754 div.rn.f32(1.0, float32(e4m3fn(code))) for positive finite codes 1..126."""
    code = (
        "{ .reg .b16 halfw; .reg .b32 bits; .reg .f32 scale, one; "
        "mov.f32 one, 0f3f800000; cvt.u16.u32 halfw, $1; "
        "cvt.rn.f16x2.e4m3x2 bits, halfw; mov.b32 {halfw,_}, bits; "
        "cvt.f32.f16 scale, halfw; div.rn.f32 $0, one, scale; }"
    )
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(code_u32).ir_value(loc=loc, ip=ip)],
            code,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _encode_nvfp4_block_lut(words, gain, lut_addr, *, loc=None, ip=None):
    """Bit-exact NVFP4 block-16 encoder using 512-byte SMEM reciprocal LUT instead of div.rn.f32."""
    code = [
        "{ .reg .f32 h<16>, peak<16>, fac, inv, c32;",
        ".reg .b32 idx4, laddr; .reg .b16 halfw; .reg .b8 n<4>; .reg .b64 gpair, factor, pair;",
        "mov.f32 c32, 0f42000000;",
        "mov.b64 factor, {c32, c32}; mov.b64 gpair, {$11, $11};",
    ]
    for i in range(8):
        code.append(
            f"shl.b32 h{2 * i}, ${3 + i}, 16; and.b32 h{2 * i + 1}, ${3 + i}, 0xffff0000;"
        )
    for i in range(0, 16, 2):
        pair = f"{{h{i},h{i + 1}}}"
        code.append(
            f"mov.b64 pair, {pair}; mul.rn.f32x2 pair, pair, factor; "
            f"mul.rn.f32x2 pair, pair, gpair; mov.b64 {pair}, pair;"
        )
    ops, peak = _tree_max([f"h{i}" for i in range(16)])
    code.extend(ops)
    code.extend(
        [
            f"mul.rn.f32 fac, {peak}, 0f3e2aaaab;",
            "max.f32 fac, fac, 0f3c800000; min.f32 fac, fac, 0f43e00000;",
            "cvt.rn.satfinite.e4m3x2.f32 halfw, 0f00000000, fac;",
            "cvt.u32.u16 $2, halfw;",
            "shl.b32 idx4, $2, 2; add.u32 laddr, $12, idx4; ld.shared.f32 inv, [laddr];",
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
        + [
            gain.ir_value(loc=loc, ip=ip),
            cutlass.Int32(lut_addr).ir_value(loc=loc, ip=ip),
        ],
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


_MXFP8_MIN_EXP = 127 - 22
_MXFP8_ROUND_BIAS = 0x7FFFFF - 0x600000
_MXFP8_SF_WORDS = 4


@dsl_user_op
def _encode_mxfp8_half(words, *, loc=None, ip=None):
    """Bit-exact MXFP8 block-32 E8M0 encoder (16 BF16/lane; 2 lanes share 1 E8M0 exponent)."""
    code = [
        "{ .reg .f32 h<16>, peak<16>, other, inv;",
        ".reg .b32 bits, exponent; .reg .b16 small<2>; .reg .b64 factor, pair;",
    ]
    for i in range(8):
        code.append(
            f"shl.b32 h{2 * i}, ${5 + i}, 16; and.b32 h{2 * i + 1}, ${5 + i}, 0xffff0000;"
        )
    ops, peak = _tree_max([f"h{i}" for i in range(16)])
    code.extend(ops)
    code.extend(
        [
            f"shfl.sync.bfly.b32 other, {peak}, 1, 31, 0xffffffff;",
            f"max.f32 {peak}, {peak}, other; mov.b32 bits, {peak};",
            f"add.u32 bits, bits, {_MXFP8_ROUND_BIAS}; shr.u32 bits, bits, 23;",
            f"sub.s32 bits, bits, 8; max.s32 exponent, bits, {_MXFP8_MIN_EXP};",
            "sub.u32 bits, 254, exponent; shl.b32 inv, bits, 23;",
            "mov.b64 factor, {inv, inv}; mov.b32 $4, exponent;",
        ]
    )
    for i in range(0, 16, 2):
        pair = f"{{h{i},h{i + 1}}}"
        code.append(
            f"mov.b64 pair, {pair}; mul.rn.f32x2 pair, pair, factor; mov.b64 {pair}, pair;"
        )
        code.append(f"cvt.rn.satfinite.e4m3x2.f32 small{i // 2 % 2}, h{i + 1}, h{i};")
        if i % 4 == 2:
            code.append(f"mov.b32 ${i // 4}, {{small0,small1}};")
    code.append("}")
    ty = T.i32()
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 5),
        [w.ir_value(loc=loc, ip=ip) for w in words],
        " ".join(code),
        "=r,=r,=r,=r,=r," + ",".join(["r"] * 8),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip))
        for i in range(5)
    )


class FusedPlanQuantizeFanoutNvfp4:
    """Fuse pos = offs[g] + rank with NVFP4 global-gain quantize and streaming 8-slot fanout."""

    def __init__(
        self,
        heads: int,
        *,
        wide_ld: bool = True,
        warps: int = _WARPS,
        use_lut: bool = True,
    ):
        if heads < 1:
            raise ValueError(f"heads must be >= 1, got {heads}")
        if warps not in (4, 8):
            raise ValueError("warps must be 4 or 8")
        self.heads = heads
        self.wide_ld = wide_ld
        self.warps = warps
        self.use_lut = use_lut

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mGain: cute.Tensor,
        mIdx: cute.Tensor,
        mRank: cute.Tensor,
        mOffs: cute.Tensor,
        mPos: cute.Tensor,
        mGrouped: cute.Tensor,
        mScales: cute.Tensor,
        n_rows: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        blocks = (n_rows + self.warps - 1) // self.warps
        self.kernel(
            mX, mGain, mIdx, mRank, mOffs, mPos, mGrouped, mScales, n_rows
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
        mGrouped: cute.Tensor,
        mScales: cute.Tensor,
        n_rows: cutlass.Int32,
    ):
        bidx, _, _ = cute.arch.block_idx()
        lane, warp, _ = cute.arch.thread_idx()
        tidx = warp * _LANES + lane
        lut_addr = cutlass.Int32(0)
        if cutlass.const_expr(self.use_lut):
            sInv = cutlass.utils.SmemAllocator().allocate_tensor(
                cutlass.Float32, cute.make_layout(128), 16
            )
            if tidx < 128:
                val = cutlass.Float32(0.0)
                if tidx > 0 and tidx < 127:
                    val = _e4m3_inv_f32(tidx)
                sInv[tidx] = val
            cute.arch.sync_threads()
            lut_addr = shared_address(sInv.iterator)

        row = bidx * self.warps + warp
        if row < n_rows:
            slot = cutlass.Int32(0)
            if lane < _TOP_K:
                s_idx = cutlass.Int64(row) * _TOP_K + lane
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
            gain = mGain[0]
            x_addr = mX.iterator.toint() + (cutlass.Int64(row) * _LANES + lane) * 32
            words = (
                _ld_v8_noalloc(x_addr)
                if cutlass.const_expr(self.wide_ld)
                else _ld_v4x2_noalloc(x_addr)
            )
            if cutlass.const_expr(self.use_lut):
                p0, p1, sf_byte = _encode_nvfp4_block_lut(words, gain, lut_addr)
            else:
                p0, p1, sf_byte = _encode_nvfp4_block(words, gain)
            scale_word = cutlass.Int32(0)
            for i in cutlass.range_constexpr(4):
                byte = cute.arch.shuffle_sync(sf_byte, offset=(lane & 7) * 4 + i)
                scale_word = scale_word | (byte << (8 * i))
            q_base = mGrouped.iterator.toint() + cutlass.Int64(lane) * 8
            sf_base = mScales.iterator.toint() + cutlass.Int64(lane) * 4
            for k in cutlass.range_constexpr(_TOP_K):
                dst_row = cutlass.Int64(cute.arch.shuffle_sync(slot, offset=k))
                _st_v2_noalloc(q_base + dst_row * 256, p0, p1)
                if lane < 8:
                    _st_u32_noalloc(sf_base + dst_row * 32, scale_word)


class FusedPlanQuantizeFanoutMxfp8:
    """Fuse pos = offs[g] + rank with MXFP8 E8M0 block-32 quantize and streaming 8-slot fanout."""

    def __init__(
        self,
        heads: int,
        *,
        wide_ld: bool = True,
        warps: int = _WARPS,
    ):
        if heads < 1:
            raise ValueError(f"heads must be >= 1, got {heads}")
        if warps not in (4, 8):
            raise ValueError("warps must be 4 or 8")
        self.heads = heads
        self.wide_ld = wide_ld
        self.warps = warps

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mIdx: cute.Tensor,
        mRank: cute.Tensor,
        mOffs: cute.Tensor,
        mPos: cute.Tensor,
        mGrouped: cute.Tensor,
        mScales: cute.Tensor,
        n_rows: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        blocks = (n_rows + self.warps - 1) // self.warps
        self.kernel(mX, mIdx, mRank, mOffs, mPos, mGrouped, mScales, n_rows).launch(
            grid=[blocks, 1, 1],
            block=[_LANES, self.warps, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mIdx: cute.Tensor,
        mRank: cute.Tensor,
        mOffs: cute.Tensor,
        mPos: cute.Tensor,
        mGrouped: cute.Tensor,
        mScales: cute.Tensor,
        n_rows: cutlass.Int32,
    ):
        bidx, _, _ = cute.arch.block_idx()
        lane, warp, _ = cute.arch.thread_idx()

        row = bidx * self.warps + warp
        if row < n_rows:
            slot = cutlass.Int32(0)
            if lane < _TOP_K:
                s_idx = cutlass.Int64(row) * _TOP_K + lane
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
            x_addr = mX.iterator.toint() + (cutlass.Int64(row) * _LANES + lane) * 32
            words = (
                _ld_v8_noalloc(x_addr)
                if cutlass.const_expr(self.wide_ld)
                else _ld_v4x2_noalloc(x_addr)
            )
            p0, p1, p2, p3, exp_byte = _encode_mxfp8_half(words)
            scale_word = cutlass.Int32(0)
            for i in cutlass.range_constexpr(4):
                byte = cute.arch.shuffle_sync(exp_byte, offset=(lane & 3) * 8 + i * 2)
                scale_word = scale_word | (byte << (8 * i))
            q_base = mGrouped.iterator.toint() + cutlass.Int64(lane) * 16
            sf_base = mScales.iterator.toint() + cutlass.Int64(lane) * 4
            for k in cutlass.range_constexpr(_TOP_K):
                dst_row = cutlass.Int64(cute.arch.shuffle_sync(slot, offset=k))
                _st_v4_noalloc(q_base + dst_row * 512, p0, p1, p2, p3)
                if lane < _MXFP8_SF_WORDS:
                    _st_u32_noalloc(sf_base + dst_row * 16, scale_word)


@cache
def _compile_scan(arch, bm: int, probe_gain: bool):
    i32_vec = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), assumed_align=4
    )
    f32_vec = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), assumed_align=4
    )
    mX = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        FastScanAndProbe(bm=bm, probe_gain=probe_gain),
        i32_vec(),
        i32_vec(),
        i32_vec(),
        mX,
        f32_vec(),
        i32_vec(),
        f32_vec(),
        i32_vec(),
        cutlass.Int64(0),
        stream,
        options="--enable-tvm-ffi --opt-level 3",
    )
    _LOG.info(
        "compile fast_scan bm=%s probe_gain=%s sm%s%s %.3f s",
        bm,
        probe_gain,
        *arch,
        perf_counter() - start,
    )
    return fn


@cache
def _compile_gain_fallback(arch):
    mX = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    i32_vec = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), assumed_align=4
    )
    f32_vec = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), assumed_align=4
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        GainFallback(),
        mX,
        f32_vec(),
        i32_vec(),
        f32_vec(),
        i32_vec(),
        cutlass.Int64(0),
        cutlass.Int32(1),
        stream,
        options="--enable-tvm-ffi --opt-level 3",
    )
    _LOG.info("compile gain_fallback sm%s%s %.3f s", *arch, perf_counter() - start)
    return fn


@cache
def _compile_fused_fanout(
    arch,
    heads: int,
    wide_ld: bool,
    warps: int,
    use_lut: bool,
):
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
    mGrouped = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    mScales = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        FusedPlanQuantizeFanoutNvfp4(
            heads,
            wide_ld=wide_ld,
            warps=warps,
            use_lut=use_lut,
        ),
        mX,
        mGain,
        i32_64(),
        i32_64(),
        mOffs,
        i32_64(),
        mGrouped,
        mScales,
        cutlass.Int32(1),
        stream,
        options="--enable-tvm-ffi --opt-level 3",
    )
    _LOG.info(
        "compile fused_plan_quantize_fanout_nvfp4 heads=%s wide_ld=%s warps=%s lut=%s sm%s%s %.3f s",
        heads,
        wide_ld,
        warps,
        use_lut,
        *arch,
        perf_counter() - start,
    )
    return fn


@cache
def _compile_fused_fanout_mxfp8(
    arch,
    heads: int,
    wide_ld: bool,
    warps: int,
):
    x_align = 32 if wide_ld else 16
    mX = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=x_align
    )
    i32_64 = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=4
    )
    mOffs = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), assumed_align=4
    )
    mGrouped = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    mScales = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        FusedPlanQuantizeFanoutMxfp8(
            heads,
            wide_ld=wide_ld,
            warps=warps,
        ),
        mX,
        i32_64(),
        i32_64(),
        mOffs,
        i32_64(),
        mGrouped,
        mScales,
        cutlass.Int32(1),
        stream,
        options="--enable-tvm-ffi --opt-level 3",
    )
    _LOG.info(
        "compile fused_plan_quantize_fanout_mxfp8 heads=%s wide_ld=%s warps=%s sm%s%s %.3f s",
        heads,
        wide_ld,
        warps,
        *arch,
        perf_counter() - start,
    )
    return fn


def fast_scan(
    counts: torch.Tensor,
    offs: torch.Tensor,
    ends: torch.Tensor,
    *,
    bm: int = _BLOCK,
) -> None:
    """Precision-agnostic direct group scan writing padded offs[g] and ends[g] (no gain probe)."""
    arch = torch.cuda.get_device_capability(counts.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    dummy_i32 = counts.view(-1)
    dummy_f32 = counts.view(torch.float32).view(-1)
    _compile_scan(arch, bm, False)(
        counts.view(-1),
        offs.view(-1),
        ends.view(-1),
        dummy_i32,
        dummy_f32,
        dummy_i32,
        dummy_f32,
        dummy_i32,
        0,
    )


def fast_scan_and_gain(
    counts: torch.Tensor,
    offs: torch.Tensor,
    ends: torch.Tensor,
    flat_x: torch.Tensor,
    bound: torch.Tensor,
    gain: torch.Tensor,
    scratch_peak: torch.Tensor,
    scratch_done: torch.Tensor,
    *,
    bm: int = _BLOCK,
) -> None:
    """Compute direct padded offs/ends and exact NVFP4 global gain (zero Triton / zero searchsorted)."""
    if (
        flat_x.dtype != torch.bfloat16
        or not flat_x.is_contiguous()
        or flat_x.data_ptr() % 16
    ):
        raise ValueError("Expected 16-byte aligned contiguous BF16 flat_x")
    if flat_x.numel() % 2:
        raise ValueError("Expected even number of BF16 elements")
    arch = torch.cuda.get_device_capability(flat_x.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    x_words = flat_x.numel() // 2
    x_i32 = flat_x.view(torch.int32).view(-1)
    _compile_scan(arch, bm, True)(
        counts.view(-1),
        offs.view(-1),
        ends.view(-1),
        x_i32,
        bound.view(-1),
        scratch_peak.view(-1),
        gain.view(-1),
        scratch_done.view(-1),
        x_words,
    )
    grid_x = max(1, min(256, (x_words + _GAIN_THREADS * 4 - 1) // (_GAIN_THREADS * 4)))
    _compile_gain_fallback(arch)(
        x_i32,
        bound.view(-1),
        scratch_peak.view(-1),
        gain.view(-1),
        scratch_done.view(-1),
        x_words,
        grid_x,
    )


@cache
def _compile_scan_gain_1wave(arch, bm: int):
    i32_vec = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), assumed_align=4
    )
    i32_64 = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    f32_1 = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (1,), assumed_align=4
    )
    f32_2 = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (2,), assumed_align=4
    )
    i32_2 = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (2,), assumed_align=8)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        FastScanAndGain1Wave(bm=bm),
        i32_vec(),
        i32_vec(),
        i32_vec(),
        i32_64,
        f32_1,
        i32_2,
        f32_2,
        cutlass.Int64(256),
        cutlass.Int32(1),
        stream,
        options="--enable-tvm-ffi --opt-level 3",
    )
    _LOG.info(
        "compile fast_scan_and_gain_1wave bm=%s sm%s%s %.3f s",
        bm,
        *arch,
        perf_counter() - start,
    )
    return fn


def fast_scan_and_gain_1wave(
    counts: torch.Tensor,
    offs: torch.Tensor,
    ends: torch.Tensor,
    flat_x: torch.Tensor,
    bound: torch.Tensor,
    gain: torch.Tensor,
    peak_done: torch.Tensor,
    *,
    bm: int = _BLOCK,
) -> None:
    """Single-kernel 1-wave padded scan + exact NVFP4 global gain (self-resetting peak_done[2])."""
    if isinstance(bm, bool) or not isinstance(bm, int) or bm <= 0:
        raise ValueError(f"Expected positive integer bm, got {bm!r}")
    if (
        flat_x.dtype != torch.bfloat16
        or not flat_x.is_contiguous()
        or flat_x.data_ptr() % 16
    ):
        raise ValueError("Expected 16-byte aligned contiguous BF16 flat_x")
    if flat_x.numel() % 2:
        raise ValueError("Expected even number of BF16 elements")
    if (
        peak_done.device != flat_x.device
        or peak_done.dtype != torch.int32
        or peak_done.shape != (2,)
        or not peak_done.is_contiguous()
        or peak_done.data_ptr() % 8
    ):
        raise ValueError(
            "Expected 8-byte aligned contiguous int32[2] peak_done on flat_x device"
        )
    if counts.numel() <= 0:
        raise ValueError("Expected non-empty counts tensor")
    for name, buf in (("counts", counts), ("offs", offs), ("ends", ends)):
        if (
            buf.device != flat_x.device
            or buf.dtype != torch.int32
            or not buf.is_contiguous()
            or buf.numel() != counts.numel()
        ):
            raise ValueError(
                f"Expected contiguous int32 {name} matching counts on flat_x device"
            )
    if (
        bound.device != flat_x.device
        or bound.dtype != torch.float32
        or not bound.is_contiguous()
        or bound.numel() != 1
    ):
        raise ValueError("Expected contiguous 1-element float32 bound on flat_x device")
    if (
        gain.device != flat_x.device
        or gain.dtype != torch.float32
        or not gain.is_contiguous()
        or gain.numel() != 2
    ):
        raise ValueError("Expected contiguous 2-element float32 gain on flat_x device")
    pd0 = peak_done.data_ptr()
    pd1 = pd0 + peak_done.nbytes
    for name, buf in (
        ("counts", counts),
        ("offs", offs),
        ("ends", ends),
        ("flat_x", flat_x),
        ("bound", bound),
        ("gain", gain),
    ):
        b0 = buf.data_ptr()
        b1 = b0 + buf.nbytes
        if not (pd1 <= b0 or b1 <= pd0):
            raise ValueError(f"peak_done must not alias {name}")
    arch = torch.cuda.get_device_capability(flat_x.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    x_words = flat_x.numel() // 2
    sms = torch.cuda.get_device_properties(flat_x.device).multi_processor_count
    grid_x = max(1, min(sms, (x_words + _SCAN_THREADS * 4 - 1) // (_SCAN_THREADS * 4)))
    _compile_scan_gain_1wave(arch, bm)(
        counts.view(-1),
        offs.view(-1),
        ends.view(-1),
        flat_x.view(-1).view(torch.int32),
        bound.view(-1),
        peak_done.view(-1),
        gain.view(-1),
        x_words,
        grid_x,
    )


def _check_fanout_buffers(idx, ranks, offs, pos, grouped_q, grouped_sf) -> None:
    for name, buf, align in (
        ("idx", idx, 4),
        ("ranks", ranks, 4),
        ("offs", offs, 4),
        ("pos", pos, 4),
        ("grouped_q", grouped_q, 16),
        ("grouped_sf", grouped_sf, 16),
    ):
        if not buf.is_contiguous() or buf.data_ptr() % align:
            raise ValueError(f"Expected {align}-byte aligned contiguous {name}")


def fast_plan_quantize_fanout_nvfp4(
    flat_x: torch.Tensor,
    gain: torch.Tensor,
    idx: torch.Tensor,
    ranks: torch.Tensor,
    offs: torch.Tensor,
    pos: torch.Tensor,
    grouped_q: torch.Tensor,
    grouped_sf: torch.Tensor,
    *,
    heads: int,
    warps: int = _WARPS,
    use_lut: bool = True,
) -> None:
    """Compute pos = offs[h*256 + idx] + rank, quantize BF16->NVFP4, and stream to 8 slots."""
    if flat_x.ndim != 2 or flat_x.size(1) != _DIM or flat_x.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 flat_x [n_rows, {_DIM}]")
    if not flat_x.is_contiguous() or flat_x.data_ptr() % 16:
        raise ValueError("Expected 16-byte aligned contiguous flat_x")
    _check_fanout_buffers(idx, ranks, offs, pos, grouped_q, grouped_sf)
    n_rows = flat_x.size(0)
    if n_rows == 0:
        return
    device = (
        flat_x.device.index
        if flat_x.device.index is not None
        else torch.cuda.current_device()
    )
    arch = torch.cuda.get_device_capability(device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    wide_ld = flat_x.data_ptr() % 32 == 0
    _compile_fused_fanout(arch, heads, wide_ld, warps, use_lut)(
        flat_x.view(torch.int32).view(-1),
        gain.view(-1),
        idx.view(-1),
        ranks.view(-1),
        offs.view(-1),
        pos.view(-1),
        grouped_q.view(torch.int32).view(-1),
        grouped_sf.view(torch.int32).view(-1),
        n_rows,
    )


def fast_plan_quantize_fanout_mxfp8(
    flat_x: torch.Tensor,
    idx: torch.Tensor,
    ranks: torch.Tensor,
    offs: torch.Tensor,
    pos: torch.Tensor,
    grouped_q: torch.Tensor,
    grouped_sf: torch.Tensor,
    *,
    heads: int,
    warps: int = _WARPS,
) -> None:
    """Compute pos = offs[h*256 + idx] + rank, quantize BF16->MXFP8, and stream to 8 slots."""
    if flat_x.ndim != 2 or flat_x.size(1) != _DIM or flat_x.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 flat_x [n_rows, {_DIM}]")
    if not flat_x.is_contiguous() or flat_x.data_ptr() % 16:
        raise ValueError("Expected 16-byte aligned contiguous flat_x")
    _check_fanout_buffers(idx, ranks, offs, pos, grouped_q, grouped_sf)
    n_rows = flat_x.size(0)
    if n_rows == 0:
        return
    device = (
        flat_x.device.index
        if flat_x.device.index is not None
        else torch.cuda.current_device()
    )
    arch = torch.cuda.get_device_capability(device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    wide_ld = flat_x.data_ptr() % 32 == 0
    _compile_fused_fanout_mxfp8(arch, heads, wide_ld, warps)(
        flat_x.view(torch.int32).view(-1),
        idx.view(-1),
        ranks.view(-1),
        offs.view(-1),
        pos.view(-1),
        grouped_q.view(torch.int32).view(-1),
        grouped_sf.view(torch.int32).view(-1),
        n_rows,
    )
