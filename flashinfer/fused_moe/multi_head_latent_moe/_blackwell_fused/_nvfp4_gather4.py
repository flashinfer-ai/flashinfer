# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact SM103 1-pass linear NVFP4 global-gain quantize + 2-CTA SW128 TMA tile::gather4."""

from __future__ import annotations

import ctypes
import logging
import struct
from functools import cache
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
_ROW_BYTES = 256  # D=512 NVFP4 elements = 256 bytes/row
_SF_ROW_BYTES = 32  # D/16 = 32 E4M3 scale bytes/row
_GATHER4_GROUPS = _M // 4  # 32 groups of 4 rows per 128-row CTA tile
_GATHER4_BYTES = 4 * _K_BYTES  # 512 B per tile::gather4 op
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
    """Establish tensormap-proxy visibility for a 128-byte device-written CUtensorMap."""
    _asm(
        "fence.proxy.tensormap::generic.acquire.gpu [$0], 128;",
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


class FastQuantizeGather4Nvfp4:
    """1-pass linear NVFP4 global-gain quantize + mPos + compact 4B mSrc inverse scatter."""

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
        blocks = (n_rows + self.warps - 1) // self.warps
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
        row = bidx * self.warps + warp
        if row < n_rows:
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

            gain = mGain[0]
            x_addr = mX.iterator.toint() + (Int64(row) * _LANES + lane) * 32
            words = (
                _ld_v8_noalloc(x_addr)
                if cutlass.const_expr(self.wide_ld)
                else _ld_v4x2_noalloc(x_addr)
            )
            p0, p1, sf_byte = _encode_nvfp4_block_intrcp(words, gain)

            row64 = Int64(row)
            _st_v2_noalloc(
                mQSrc.iterator.toint() + row64 * _ROW_BYTES + Int64(lane) * 8, p0, p1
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
            with cute.arch.elect_one():
                acquire_tensormap_global(x_desc_addr)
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


@cache
def _compile_quantize_gather4_nvfp4(
    arch: tuple[int, int],
    heads: int,
    wide_ld: bool,
    warps: int,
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
    mQSrc = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    mQScales = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        FastQuantizeGather4Nvfp4(heads, wide_ld=wide_ld, warps=warps),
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
        "compile fast_quantize_gather4_nvfp4 heads=%s wide_ld=%s warps=%s sm%s%s %.3f s",
        heads,
        wide_ld,
        warps,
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
) -> None:
    """Compute pos/src and 1-pass linear NVFP4 quantize into q_src [n_rows, 256] and q_scales [n_rows, 32]."""
    if flat_x.ndim != 2 or flat_x.size(1) != 512 or flat_x.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 flat_x [n_rows, 512]")
    if not flat_x.is_contiguous() or flat_x.data_ptr() % 16:
        raise ValueError("Expected 16-byte aligned contiguous flat_x")
    n_rows = flat_x.size(0)
    if n_rows == 0:
        return
    device = (
        flat_x.device.index
        if flat_x.device.index is not None
        else torch.cuda.current_device()
    )
    arch = torch.cuda.get_device_capability(device)
    if arch != (10, 3):
        raise ValueError(f"Expected SM103 device, got {arch}")
    wide_ld = flat_x.data_ptr() % 32 == 0
    _compile_quantize_gather4_nvfp4(arch, heads, wide_ld, warps)(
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
