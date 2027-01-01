# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic SM103 1-pass linear MXFP8 quantize + dual-half early-retire 2-CTA TMA tile::gather4.

Eliminates the 8x replicated scattered ``mGrouped`` (E4M3) and ``mScales`` (E8M0) buffers
in the MXFP8 routed pipeline by:
1. ``FastQuantizeGather4Mxfp8``: fuses ``pos = offs[h*256 + e] + rank`` with 1x contiguous
   linear MXFP8 E8M0 block-32 quantization (``mQSrc [n_rows, 512]`` + ``mQScales [n_rows, 16]``)
   and compact 4-byte inverse row-map scatter (``mSrc[pos] = row``), cutting dispatch write
   traffic 7.2x and workspace -9.32 GiB/rank (HP4) / -4.66 GiB/rank (HP8) at T=678,120.
2. ``GroupedMxfp8Gather4``: subclasses ``GroupedMxfp8Sm100`` (preserving ``clip_up`` and
   ``out_int8``) with a dual-accumulator Panel-1 early-retire FC2 schedule:
   ``P1_lo(Z[12..15]) -> P1_hi(Z[12..15]) [retire late_free[1..4]] -> P1_lo(Z[0..11]) -> P1_hi(Z[0..11])``.
   Retiring the 4 X-aliased Z strips 96 MMAs (~6,144 TC cycles) before the next tile's FC1
   hides all 128 unrolled ``LDS.128``-fed 2-CTA ``SWIZZLE_128B`` TMA ``tile::gather4`` ops,
   while ``s_src`` (512 B SMEM) and L2-cached 16 B/row ``mQScales`` are staged on ``p_free``
   behind Panel-0 FC2.
"""

from __future__ import annotations

import logging
from functools import cache
from time import perf_counter

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute  # noqa: PLR0402 - Repository CuTe import convention.
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from ._combine import (
    read_16rows_maxabs_sm103,
    write_pair_oai_int8_b64_bf16_sm103,
)
from ._primitives import (
    _acquire_smem,
    _bar_address,
    _cluster_acquire,
    _copy_sf,
    _descriptor,
    _done,
    _load_words,
    _notify,
    _release_smem,
    _transfer,
    _tree_max,
)
from ._primitives import (
    _asm,
    ld_shared_u32,
    shared_address,
    st_shared_v4_u32,
    tcgen05_fence_after,
    tcgen05_fence_before,
)
from ._dispatch import (
    _EXPERTS,
    _LANES,
    _TOP_K,
    _WARPS,
    _encode_mxfp8_half,
    _ld_v4x2_noalloc,
    _ld_v8_noalloc,
    _st_u32_noalloc,
    _st_v4_noalloc,
)
from ._mxfp8_sm100 import (
    _A_BYTES,
    _E4M3_ROUND_BIAS,
    _EVICT_FIRST,
    _EXPERTS_PER_WARP,
    _K_BYTES,
    _M,
    _META_SHIFT,
    _META_SLOTS,
    _OAI_FC1_PREFETCH_DISTANCE,
    _OAI_FC2_PREFETCH_DISTANCE,
    _OAI_HALF_ALPHA_BITS,
    _OAI_LIMIT_BITS,
    _OAI_MIN_SCALE,
    _OAI_PREFETCH_CLUSTERS,
    _SF_BYTES,
    _SW128_DESC,
    GroupedMxfp8Sm100,
    _tcgen05_gemm,
    _wait,
)
from ._primitives import _ld_shared_v4_s32
from ._nvfp4_gather4 import (
    _GATHER4_BYTES,
    _GATHER4_GROUPS,
    _tensormap_to_bytes,
    acquire_tensormap_global,
    prefetch_tensormap_global,
    transfer_gather4_2cta,
)

_LOG = logging.getLogger(__name__)
_DIM = 512
_ROW_BYTES = 512  # D=512 MXFP8 E4M3 elements = 512 bytes/row
_SF_ROW_BYTES = 16  # D/32 = 16 E8M0 scale bytes/row
_EXPERT_MASK = 0x3FFFFFFF
_PF_BIT_SHIFT = 30
_DEFAULT_FC1_TO_FC2_PF = 6


@dsl_user_op
def _st_u8_noalloc(addr, val, *, loc=None, ip=None):
    _asm(
        "st.global.L1::no_allocate.u8 [$0], $1;",
        "l,r",
        Int64(addr),
        Int32(val),
        loc=loc,
        ip=ip,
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
def _try_peek_ready(bar_addr, phase, *, loc=None, ip=None):
    """Non-blocking, non-consuming mbarrier parity test for speculative next-tile L2 prefetch."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(bar_addr).ir_value(loc=loc, ip=ip),
                Int32(phase).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred done; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 done, [$1], $2; selp.s32 $0, 1, 0, done; }",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _read_swiglu_pack_ldred_sm103(
    tm_addr, scale, release, *, clip_up=True, loc=None, ip=None
):
    """Fused SM103 2x32 tcgen05.ld.red clamp-bypass + acc_free release + hardware tanh SwiGLU-OAI + E8M0."""
    g32 = ",".join(f"g{i}" for i in range(32))
    u32 = ",".join(f"u{i}" for i in range(32))
    upper = f"0f{_OAI_LIMIT_BITS:08x}"
    lower = f"0f{_OAI_LIMIT_BITS | 0x80000000:08x}"
    code = [
        "{ .reg .f32 g<32>, u<32>, h<32>, peak<32>, g_red, u_red, guard_peak, inv, ta, tb, aa, ab;",
        ".reg .b32 bits, p<8>, sf0;",
        ".reg .b64 pair, factor, gx2, ux2, px2, ax2, half2, slope2, one2;",
        ".reg .b16 small<2>; .reg .pred c_safe, all_safe;",
        "mov.b64 half2, 0x3f0000003f000000;",
        f"mov.b64 slope2, 0x{_OAI_HALF_ALPHA_BITS:08x}{_OAI_HALF_ALPHA_BITS:08x};",
        "mov.b64 one2, 0x3f8000003f800000;",
        f"tcgen05.ld.red.sync.aligned.32x32b.x32.max.NaN.f32 {{{g32}}}, g_red, [$8];",
        f"tcgen05.ld.red.sync.aligned.32x32b.x32.max.abs.NaN.f32 {{{u32}}}, u_red, [$8+32];",
        "tcgen05.wait::ld.sync.aligned;",
        "{ .reg .pred issue; tcgen05.fence::before_thread_sync; "
        "elect.sync _|issue, 0xffffffff; "
        "@issue mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [$10]; }",
        "max.NaN.f32 guard_peak, g_red, u_red;",
        f"setp.le.f32 c_safe, guard_peak, {upper};",
        "vote.sync.all.pred all_safe, c_safe, 0xffffffff;",
        "@all_safe bra.uni L_mxfp8_clamped;",
    ]
    for i in range(32):
        code.append(f"min.f32 g{i}, g{i}, {upper};")
    for i in range(32):
        if clip_up:
            code.append(f"min.xorsign.abs.f32 u{i}, u{i}, {upper};")
        else:
            code.append(f"max.f32 u{i}, u{i}, {lower}; min.f32 u{i}, u{i}, {upper};")
    code.append("L_mxfp8_clamped:")
    for i in range(0, 32, 2):
        code.extend(
            [
                f"mov.b64 gx2, {{g{i},g{i + 1}}}; mov.b64 ux2, {{u{i},u{i + 1}}};",
                "mul.rn.f32x2 ax2, gx2, slope2; add.rn.f32x2 ux2, ux2, one2;",
                "mov.b64 {aa,ab}, ax2; tanh.approx.f32 ta, aa; tanh.approx.f32 tb, ab;",
                "mov.b64 ax2, {ta,tb}; fma.rn.f32x2 ax2, ax2, half2, half2;",
                "mul.rn.f32x2 px2, gx2, ax2; mul.rn.f32x2 pair, px2, ux2;",
                f"mov.b64 {{h{i},h{i + 1}}}, pair;",
            ]
        )
    ops, peak = _tree_max([f"h{i}" for i in range(32)])
    code.extend(ops)
    code.extend(
        [
            f"mov.b32 bits, {peak}; add.u32 bits, bits, {_E4M3_ROUND_BIAS};",
            "shr.u32 bits, bits, 23; sub.s32 bits, bits, 8;",
            f"max.s32 sf0, bits, {_OAI_MIN_SCALE};",
            "sub.u32 bits, 254, sf0; shl.b32 bits, bits, 23; mov.b32 inv, bits;",
            "mov.b64 factor, {inv,inv};",
        ]
    )
    for i in range(0, 32, 2):
        pair = f"{{h{i},h{i + 1}}}"
        code.append(
            f"mov.b64 pair, {pair}; mul.rn.f32x2 pair, pair, factor; mov.b64 {pair}, pair;"
        )
        code.append(f"cvt.rn.satfinite.e4m3x2.f32 small{i // 2 % 2}, h{i + 1}, h{i};")
        if i % 4 == 2:
            code.append(f"mov.b32 p{i // 4}, {{small0,small1}};")
    code.append("st.shared.b8 [$9], sf0;")
    code.extend(f"mov.b32 ${i}, p{i};" for i in range(8))
    code.append("}")
    ty = T.i32()
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 8),
        [
            Int32(tm_addr).ir_value(loc=loc, ip=ip),
            Int32(scale).ir_value(loc=loc, ip=ip),
            Int32(release).ir_value(loc=loc, ip=ip),
        ],
        " ".join(code),
        "=r," * 8 + "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(8)
    )


def encode_mxfp8_gather4_tma_bytes(data_ptr: int, n_rows: int) -> bytes:
    """Encode an SM103 2D SWIZZLE_128B box=(128,1) 128-byte CUtensorMap for MXFP8 tile::gather4."""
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
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed with {err}")
    return _tensormap_to_bytes(tmap)


class FastQuantizeGather4Mxfp8:
    """1-pass linear MXFP8 E8M0 block-32 quantize + mPos + compact 4B mSrc inverse scatter."""

    def __init__(
        self,
        heads: int,
        *,
        wide_ld: bool = True,
        warps: int = _WARPS,
        x_ef: bool = False,
        rows_per_warp: int = 1,
    ):
        if heads < 1:
            raise ValueError(f"heads must be >= 1, got {heads}")
        if warps not in (4, 8):
            raise ValueError("warps must be 4 or 8")
        if not isinstance(x_ef, bool):
            raise ValueError(f"x_ef must be a bool, got {x_ef!r}")
        if rows_per_warp not in (1, 2):
            raise ValueError(f"rows_per_warp must be 1 or 2, got {rows_per_warp!r}")
        self.heads = heads
        self.wide_ld = wide_ld
        self.warps = warps
        self.x_ef = x_ef and wide_ld
        self.rows_per_warp = rows_per_warp

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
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
        rows_per_cta = self.warps * self.rows_per_warp
        blocks = (n_rows + rows_per_cta - 1) // rows_per_cta
        self.kernel(mX, mIdx, mRank, mOffs, mPos, mSrc, mQSrc, mQScales, n_rows).launch(
            grid=[blocks, 1, 1],
            block=[_LANES, self.warps, 1],
            stream=stream,
        )

    @cute.jit
    def _load_x(self, mX, row, lane):
        x_addr = mX.iterator.toint() + (Int64(row) * _LANES + lane) * 32
        if cutlass.const_expr(self.x_ef):
            return _ld_v8_noalloc_ef(x_addr)
        if cutlass.const_expr(self.wide_ld):
            return _ld_v8_noalloc(x_addr)
        return _ld_v4x2_noalloc(x_addr)

    @cute.jit
    def _scatter_meta(self, mIdx, mRank, mOffs, mPos, mSrc, row, lane):
        s_idx = Int64(row) * _TOP_K + lane
        e = mIdx[s_idx]
        rk = mRank[s_idx]
        if cutlass.const_expr(self.heads == 1):
            h = Int32(0)
        elif cutlass.const_expr((self.heads & (self.heads - 1)) == 0):
            h = row & (self.heads - 1)
        else:
            h = row % self.heads
        slot = mOffs[h * _EXPERTS + e] + rk
        _st_u32_noalloc(mPos.iterator.toint() + s_idx * 4, slot)
        _st_u32_noalloc(mSrc.iterator.toint() + Int64(slot) * 4, row)

    @cute.jit
    def _encode_store(self, words, mQSrc, mQScales, row, lane):
        p0, p1, p2, p3, exp_byte = _encode_mxfp8_half(words)
        q_addr = mQSrc.iterator.toint() + Int64(row) * _ROW_BYTES + Int64(lane) * 16
        _st_v4_noalloc(q_addr, p0, p1, p2, p3)
        # Adjacent lane pairs share one E8M0 scale byte; even lanes write one coalesced 16B span.
        if (lane & 1) == 0:
            sf_addr = (
                mQScales.iterator.toint()
                + Int64(row) * _SF_ROW_BYTES
                + Int64(lane >> 1)
            )
            _st_u8_noalloc(sf_addr, exp_byte & Int32(0xFF))

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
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
        if cutlass.const_expr(self.rows_per_warp == 1):
            row = bidx * self.warps + warp
            if row < n_rows:
                # Hoist the 32-lane 256-bit HBM mX read ahead of the 8-lane mIdx/mOffs scatter
                # so both independent HBM latency chains overlap cleanly.
                words = self._load_x(mX, row, lane)
                if lane < _TOP_K:
                    self._scatter_meta(mIdx, mRank, mOffs, mPos, mSrc, row, lane)
                self._encode_store(words, mQSrc, mQScales, row, lane)
        else:
            r0 = (bidx * self.warps + warp) * 2
            r1 = r0 + 1
            if r1 < n_rows:
                w0 = self._load_x(mX, r0, lane)
                w1 = self._load_x(mX, r1, lane)
                if lane < _TOP_K:
                    self._scatter_meta(mIdx, mRank, mOffs, mPos, mSrc, r0, lane)
                    self._scatter_meta(mIdx, mRank, mOffs, mPos, mSrc, r1, lane)
                self._encode_store(w0, mQSrc, mQScales, r0, lane)
                self._encode_store(w1, mQSrc, mQScales, r1, lane)
            elif r0 < n_rows:
                w0 = self._load_x(mX, r0, lane)
                if lane < _TOP_K:
                    self._scatter_meta(mIdx, mRank, mOffs, mPos, mSrc, r0, lane)
                self._encode_store(w0, mQSrc, mQScales, r0, lane)


class GroupedMxfp8Gather4(GroupedMxfp8Sm100):
    """SM103 MXFP8 grouped expert with dual-half early-retire Panel-1 FC2 and 2-CTA TMA gather4."""

    def __init__(
        self,
        dim: int = 512,
        inter_dim: int = 2048,
        *,
        clip_up: bool = False,
        out_int8: bool = False,
        x_hint: int = _EVICT_FIRST,
        unroll_g4: int = 32,
        pf_clusters: int = _OAI_PREFETCH_CLUSTERS,
        hoist_xs_copy: bool = True,
        pf_mode: str = "e0",
        fc1_to_fc2_pf: int = _DEFAULT_FC1_TO_FC2_PF,
        pairs_grain: bool = False,
        xtile_pf: bool = True,
    ):
        super().__init__(
            dim,
            inter_dim,
            cluster=2,
            segmented=True,
            oai=True,
            direct_down=True,
            interleave_fc1=True,
            wide_tail=True,
            staged_tail=True,
            read_next=True,
            reuse_scales=True,
            split_fc1=True,
            queue_grain=True,
            edge_down=True,
            early_tail=True,
            clip_up=clip_up,
            out_int8=out_int8,
        )
        if unroll_g4 not in (4, 8, 16, 32):
            raise ValueError(
                f"unroll_g4 must be one of (4, 8, 16, 32), got {unroll_g4}"
            )
        if pf_clusters not in (1, 2, 4, 8):
            raise ValueError(
                f"pf_clusters must be one of (1, 2, 4, 8), got {pf_clusters}"
            )
        if pf_mode not in ("e0", "cluster"):
            raise ValueError(f"pf_mode must be 'e0' or 'cluster', got {pf_mode!r}")
        if not (1 <= fc1_to_fc2_pf <= 8):
            raise ValueError(f"fc1_to_fc2_pf must be in 1..8, got {fc1_to_fc2_pf}")
        assert not self.share_x_scales and self.xs_tail == 0
        assert self.resident and self.late == 4 and self.early_pins == 0
        assert self.fc2_steps == 2 and self.zt == 16 and self.delayed == 12
        self.x_hint = x_hint
        self.unroll_g4 = unroll_g4
        self.pf_clusters = pf_clusters
        self.hoist_xs_copy = hoist_xs_copy
        self.pf_mode = pf_mode
        self.fc1_to_fc2_pf = fc1_to_fc2_pf
        self.pairs_grain = bool(pairs_grain)
        self.xtile_pf = bool(xtile_pf) and (pf_mode == "e0")

    @cute.jit
    def _consume_fc1_group(self, tm, scale, bar, leader, wg):
        free = _bar_address(bar + self.acc_free + (wg >> 1), leader)
        return _read_swiglu_pack_ldred_sm103(tm, scale, free, clip_up=self.clip_up)

    @cute.jit
    def _finish_fc1(self, base, tbase, bar, row0, row, wg, leader, step, deferred):
        last = self.fc1_steps - 1
        tick = step + last
        if wg < 2:
            _wait(bar + self.prefix_ready, tick & 1)
        _wait(bar + self.acc_ready + (tick & 3), (tick >> 2) & 1)
        tcgen05_fence_after()
        # Consume the final FC1 panel and release acc_free before flushing deferred Z[12..14],
        # unblocking FC2 P0_lo while Z[12..15] still complete well ahead of z_ready[12].
        tm = tbase + (row0 << 16) + wg * self.group_pitch
        scale = (
            base
            + self.zs_base
            + last * _SF_BYTES
            + ((row & 31) * 4 + (row >> 5)) * 4
            + wg
        )
        packed = self._consume_fc1_group(tm, scale, bar, leader, wg)
        addr = (
            base
            + self.z_base
            + self.delayed * _A_BYTES
            + row * 128
            + ((wg * 2) ^ (row & 7)) * 16
        )
        for j in cutlass.range_constexpr(self.hold_panels - 1):
            self._flush_shared(deferred, j, addr + j * _A_BYTES)
        dst = addr + (self.hold_panels - 1) * _A_BYTES
        st_shared_v4_u32(dst, packed[0], packed[1], packed[2], packed[3])
        st_shared_v4_u32(dst ^ 16, packed[4], packed[5], packed[6], packed[7])
        _release_smem()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            _notify(bar + self.z_ready + self.delayed, leader)

    @cute.jit
    def _drain(
        self,
        mOut,
        base,
        tbase,
        bar,
        warp,
        lane,
        leader,
        begin,
        valid,
        prob,
        step,
        hidden: cutlass.Constexpr,
        total_rows=0,
    ):
        if cutlass.const_expr(hidden):
            row0 = (warp & 3) * 32
            row = row0 + lane
            wg = warp >> 2
            self._drain_fc1_prefix(base, tbase, bar, row0, row, wg, leader, step)
            packets = self.hold_panels - 1
            deferred = cute.make_rmem_tensor((8, packets), Uint32)
            deferred.fill(0)
            tm = tbase + (row0 << 16) + wg * self.group_pitch
            row_word = (row & 31) * 4 + (row >> 5)
            sf12 = base + self.zs_base + self.delayed * _SF_BYTES + row_word * 4 + wg
            first = self._read_fc1_group(
                tm, sf12, bar, leader, step + self.delayed, wg, False
            )
            for word_idx in cutlass.range_constexpr(8):
                deferred[word_idx, packets - 1] = first[word_idx]
            for i in cutlass.range_constexpr(self.delayed + 1, self.fc1_steps - 1):
                sf_i = base + self.zs_base + i * _SF_BYTES + row_word * 4 + wg
                packed = self._read_fc1_group(
                    tm, sf_i, bar, leader, step + i, wg, False
                )
                for b in cutlass.range_constexpr(packets - 1):
                    for j in cutlass.range_constexpr(8):
                        deferred[j, b] = deferred[j, b + 1]
                for j in cutlass.range_constexpr(8):
                    deferred[j, packets - 1] = packed[j]
            self._finish_fc1(base, tbase, bar, row0, row, wg, leader, step, deferred)
            return

        if cutlass.const_expr(self.out_int8):
            row0 = (warp & 3) * 32
            wg = warp >> 2
            first_row = row0 + (lane & 15)
            out_base = mOut.iterator.toint()
            out_sf_base = out_base + Int64(total_rows) * self.dim
            tm = tbase + (row0 << 16) + wg * 64
            for i in cutlass.range_constexpr(self.fc2_steps):
                tick = step + i
                if wg < 2:
                    down_turn = (step // self.steps) * self.fc2_steps + i
                    _wait(bar + self.low_ready, down_turn & 1)
                else:
                    _wait(bar + self.acc_ready + (tick & 3), (tick >> 2) & 1)
                tcgen05_fence_after()
                v, red0, red1 = read_16rows_maxabs_sm103(tm)
                tcgen05_fence_before()
                with cute.arch.elect_one():
                    _notify(bar + self.acc_free + (wg >> 1), leader)
                if row0 < valid:
                    r_idx = Int64(begin + first_row)
                    col_q = i * self.down_n + wg * 64 + (lane >> 4) * 32
                    blk = i * (self.down_n // 64) + wg
                    write_pair_oai_int8_b64_bf16_sm103(
                        v,
                        red0,
                        red1,
                        Float32(1.0),
                        out_base + r_idx * self.dim + col_q,
                        out_sf_base + r_idx * 16 + blk * 2,
                        valid - first_row,
                        self.dim,
                        lane,
                    )
            return

        super()._drain(
            mOut,
            base,
            tbase,
            bar,
            warp,
            lane,
            leader,
            begin,
            valid,
            prob,
            step,
            hidden,
            total_rows,
        )

    @cute.jit
    def __call__(
        self,
        mXDesc: cute.Tensor,
        mSrc: cute.Tensor,
        mQScales: cute.Tensor,
        rows: Int32,
        mB1: cute.Tensor,
        mS1: cute.Tensor,
        mB2: cute.Tensor,
        mS2: cute.Tensor,
        mEnd: cute.Tensor,
        mCounter: cute.Tensor,
        mOut: cute.Tensor,
        sms: Int32,
        stream: cuda.CUstream,
    ):
        b1, s1 = self._weights(mB1, mS1, self.half)
        b2, s2 = self._weights(mB2, mS2, self.down_n)
        op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        shape = (_K_BYTES, self.down_n, cute.size(mB2) // (self.down_n * 32))
        view = cute.make_tensor(
            cute.recast_ptr(mB2.iterator, dtype=Uint8), cute.make_layout(shape)
        )
        box = (_K_BYTES, 64, 2)
        dest = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(box)
        )
        nt, _ = cpasync.make_tiled_tma_atom(op, view, dest, box)
        sshape = (128, 8, cute.size(mS2) // 256)
        sbox = (128, 4, 2)
        sview = cute.make_tensor(
            cute.recast_ptr(mS2.iterator, dtype=Uint8), cute.make_layout(sshape)
        )
        ns, _ = cpasync.make_tiled_tma_atom(op, sview, cute.make_layout(sbox), sbox)

        self.init_queue(mCounter).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )
        self.kernel_gather4(
            Int32(self.stages - 1),
            mXDesc,
            mSrc,
            mQScales,
            rows,
            b1,
            s1,
            b2,
            s2,
            nt,
            ns,
            mEnd,
            mCounter,
            mOut,
            self.cluster,
        ).launch(
            use_pdl=True,
            grid=(sms, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.cluster, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel_gather4(
        self,
        ring_mask: Int32,
        mXDesc: cute.Tensor,
        mSrc: cute.Tensor,
        mQScales: cute.Tensor,
        rows: Int32,
        b1,
        s1,
        b2,
        s2,
        nt,
        ns,
        mEnd: cute.Tensor,
        mCounter: cute.Tensor,
        mOut: cute.Tensor,
        cluster: cutlass.Constexpr[int],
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

        mid = Int32(0)
        hi = Int32(0)
        if (warp == self.work_warp) | ((warp == self.weight_warp) & (rank < 2)):
            mid = mEnd[lane * 2]
            hi = mEnd[lane * 2 + 1]
        if warp == 0:
            with cute.arch.elect_one():
                acquire_tensormap_global(mXDesc.iterator.toint())
                prefetch_tensormap_global(mXDesc.iterator.toint())
            cpasync.prefetch_descriptor(b1)
            cpasync.prefetch_descriptor(s1)
            cpasync.prefetch_descriptor(b2)
            cpasync.prefetch_descriptor(s2)
            cpasync.prefetch_descriptor(nt)
            cpasync.prefetch_descriptor(ns)
        for block in cutlass.range_constexpr(len(self.init_masks)):
            if warp == 1 + block:
                idx = lane + 32 * block
                count = Int32(1)
                for j in cutlass.range_constexpr(len(self.init_masks[block])):
                    num, bits = self.init_masks[block][j]
                    extra = Int32(num - 1)
                    if cutlass.const_expr(num == self.queue_readers):
                        extra += Int32((rank & 1) == 0)
                    count += extra * Int32((Uint32(bits) >> lane) & Uint32(1))
                if idx < len(self.counts):
                    cute.arch.mbarrier_init(bar + idx, count)
                    cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder,
            )
        tbase = Int32(0)
        if (warp < self.weight_warp) | (warp == self.mma_warp):
            _asm(f"barrier.sync 7, {(self.weight_warp + 1) * 32};", "")
            tbase = Int32(ld_shared_u32(holder))

        if warp == self.work_warp:
            acquire_tensormap_global(mXDesc.iterator.toint())
            cute.arch.sync_warp()
            self._schedule_gather4(
                mXDesc.iterator.toint(),
                mSrc,
                mQScales,
                mEnd,
                mid,
                hi,
                mCounter,
                rows,
                base,
                s_src_addr,
                bar,
                meta,
                rank,
                lane,
            )
        elif warp == self.weight_warp:
            if rank < 2:
                td = _descriptor(nt)
                tsd = _descriptor(ns)
                first_b = self._initial_weight(mEnd, mid, hi, lane, rows, bar)
                self._load_weights(
                    first_b,
                    _descriptor(b1),
                    _descriptor(s1),
                    _descriptor(b2),
                    _descriptor(s2),
                    td,
                    tsd,
                    base,
                    bar,
                    meta,
                    rank,
                )
        elif warp == self.mma_warp:
            if (rank & 1) == 0:
                with cute.arch.elect_one():
                    self._compute(ring_mask, base, tbase, bar, meta, Int32(3) << rank)
        else:
            self._epilogue(
                None, None, mOut, base, tbase, bar, meta, warp, lane, rank & ~1, rows
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)

    @cute.jit
    def _schedule_gather4(
        self,
        desc_addr,
        mSrc,
        mQScales,
        mEnd,
        mid,
        hi,
        mCounter,
        rows,
        base,
        s_src_addr,
        bar,
        meta,
        rank,
        lane,
    ):
        width = _M * self.cluster
        segment = Int32(0)
        lo, even_n, end_a, end_b = self._prefix_tiles(mid, hi, lane, Int32(0))
        total = cute.arch.shuffle_sync(end_b, offset=31)
        chunk = self._chunk(rows)
        groups = cute.size(mEnd)
        tiles = mEnd[groups - 1] >> self.tile_shift
        clusters = cute.arch.grid_dim()[0] // self.cluster
        bulk = cutlass.max(Int32(0), tiles - (1 + 2) * clusters)
        pairs = (
            (bulk >> 1) * Int32(tiles >= groups * 8)
            if cutlass.const_expr(self.pairs_grain)
            else Int32(0)
        )
        seq = Int32(0)
        epoch = Int32(0)
        done = Int32(0)
        while done == 0:
            start = (cute.arch.block_idx()[0] // self.cluster) * chunk
            count = chunk
            if epoch != 0:
                prefix = (cute.arch.grid_dim()[0] // self.cluster) * chunk
                ticket = self._claim(mCounter, bar, meta, rank, lane, epoch - 1, chunk)
                start = prefix + ticket
                start += cutlass.min(ticket, pairs)
                count = chunk + Int32(ticket < pairs)
            for k in cutlass.range(count, unroll=1):
                tile = start + k
                segment, mid, hi, lo, even_n, end_a, end_b, total = self._advance(
                    mEnd, tile, lane, segment, mid, hi, lo, even_n, end_a, end_b, total
                )
                if tile < total:
                    ea = cute.arch.popc(cute.arch.vote_ballot_sync(tile >= end_a))
                    eb = cute.arch.popc(cute.arch.vote_ballot_sync(tile >= end_b))
                    expert = segment + ea + eb
                    odd = ea - eb
                    first = cute.arch.shuffle_sync(lo + (mid - lo) * odd, offset=eb)
                    last = cute.arch.shuffle_sync(mid + (hi - mid) * odd, offset=eb)
                    previous = cute.arch.shuffle_sync(
                        end_a - even_n * (1 - odd), offset=eb
                    )
                    rel = tile - previous
                    origin = first + rel * width
                    begin = origin + cutlass.min(rank * _M, last - origin)
                    valid = cutlass.min(Int32(_M), last - begin)
                    pub_expert = expert
                    if cutlass.const_expr(self.pf_mode == "e0"):
                        pub_expert = expert | (Int32(rel == 0) << _PF_BIT_SHIFT)
                    self._publish(bar, meta, seq, pub_expert, begin, valid)
                    self._load_x_gather4(
                        desc_addr,
                        mSrc,
                        mQScales,
                        base,
                        s_src_addr,
                        bar,
                        lane,
                        begin,
                        valid,
                        seq,
                    )
                    seq += 1
                else:
                    done = Int32(1)
            epoch += 1
        if seq > 0:
            _cluster_acquire(bar + self.p_free, (seq - 1) & 1)
        cute.arch.griddepcontrol_wait()
        self._publish(bar, meta, seq, Int32(-1), Int32(0), Int32(0))

    @cute.jit
    def _load_x_gather4(
        self, desc_addr, mSrc, mQScales, base, s_src_addr, bar, lane, first, valid, seq
    ):
        leader = cute.arch.block_idx_in_cluster() & ~1
        _cluster_acquire(bar + self.p_free, (seq & 1) ^ 1)

        # Stage 128 source row indices into s_src[512B], guarding r < valid and 16B alignment.
        i0 = Int32(0)
        i1 = Int32(0)
        i2 = Int32(0)
        i3 = Int32(0)
        if (valid == _M) & ((first & 3) == 0):
            w0, w1, w2, w3 = _load_words(
                mSrc.iterator.toint() + Int64(first + lane * 4) * 4, 4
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

        # Pack 16 B/row L2-cached MXFP8 mQScales into xs_base behind Panel-0 FC2.
        qsf_base = mQScales.iterator.toint()
        vals = []
        for i in cutlass.range_constexpr(4):
            tok_i = Int32(ld_shared_u32(s_src_addr + (lane + i * 32) * 4))
            vals.append(_load_words(qsf_base + Int64(tok_i) * _SF_ROW_BYTES, 4))
        start = base + self.xs_base
        for i in cutlass.range_constexpr(4):
            st_shared_v4_u32(
                start + i * _SF_BYTES + lane * 16,
                vals[0][i],
                vals[1][i],
                vals[2][i],
                vals[3][i],
            )
        _release_smem()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            _notify(bar + self.p_ready, leader)

        # Issue 32 LDS.128-fed 2-CTA TMA tile::gather4 ops per strip as late_free[1..4] fire.
        with cute.arch.elect_one():
            for r in cutlass.range_constexpr(4):
                _wait(bar + self.late_free + 1 + r, (seq & 1) ^ 1)
                late_ack = _bar_address(bar + self.late_ready + r, leader)
                dst_strip = base + self.x_base + r * _A_BYTES
                col = Int32(r * _K_BYTES)
                if cutlass.const_expr(self.unroll_g4 == _GATHER4_GROUPS):
                    for g in cutlass.range_constexpr(_GATHER4_GROUPS):
                        r0, r1, r2, r3 = _ld_shared_v4_s32(s_src_addr + g * 16)
                        transfer_gather4_2cta(
                            dst_strip + g * _GATHER4_BYTES,
                            desc_addr,
                            col,
                            r0,
                            r1,
                            r2,
                            r3,
                            late_ack,
                            self.x_hint,
                        )
                else:
                    for g in cutlass.range(_GATHER4_GROUPS, unroll=self.unroll_g4):
                        r0, r1, r2, r3 = _ld_shared_v4_s32(s_src_addr + g * 16)
                        transfer_gather4_2cta(
                            dst_strip + g * _GATHER4_BYTES,
                            desc_addr,
                            col,
                            r0,
                            r1,
                            r2,
                            r3,
                            late_ack,
                            self.x_hint,
                        )
                _asm(
                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                    "r,r",
                    late_ack,
                    Int32(_A_BYTES),
                )

    @cute.jit
    def _compute(self, ring_mask, base, tbase, bar, meta, mask):
        seq = Int32(0)
        expert, _, _ = self._read_item(bar, meta, seq)
        while expert >= 0:
            _wait(bar + self.p_ready, seq & 1)
            _acquire_smem()
            tcgen05_fence_after()
            if cutlass.const_expr(self.hoist_xs_copy):
                # fc1_scale_cols[0..1] (z_col-8, z_col-4) are disjoint from FC2 sfa/sfb.
                _copy_sf(tbase + self.fc1_scale_cols[0], base + self.xs_base)
                _copy_sf(
                    tbase + self.fc1_scale_cols[1], base + self.xs_base + _SF_BYTES
                )
            up_pos, down_pos = self._weight_offsets(seq)
            step = seq * self.steps
            self._product(ring_mask, base, tbase, bar, mask, up_pos, step, seq, True)
            _done(bar + self.p_free, mask)
            self._product(
                ring_mask,
                base,
                tbase,
                bar,
                mask,
                down_pos,
                step + self.fc1_steps,
                seq,
                False,
            )
            _done(bar + self.z_free, mask)
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

    @cute.jit
    def _split_fc1(self, ring_mask, base, tbase, bar, mask, pos, step, seq):
        for index in cutlass.range(2 * self.fc1_steps, unroll=1):
            half = index & 1
            panel = index >> 1
            turn = step + panel
            start = pos + index * (self.xt // 2)
            for j in cutlass.range_constexpr(self.xt):
                if cutlass.const_expr(j % 2 == 0):
                    slot, _, sb = self._stage_packet(
                        ring_mask, base, tbase, bar, start + j // 2, True
                    )
                if index == 0:
                    _wait(bar + self.late_ready + j, seq & 1)
                    tcgen05_fence_after()
                    if cutlass.const_expr(not self.hoist_xs_copy or j >= 2):
                        _copy_sf(
                            tbase + self.fc1_scale_cols[j],
                            base + self.xs_base + j * _SF_BYTES,
                        )
                if cutlass.const_expr(j == 0):
                    _wait(bar + self.acc_free + half, (turn & 1) ^ 1)
                    tcgen05_fence_after()
                sa = tbase + self.fc1_scale_cols[j]
                a = base + self.x_base + j * _A_BYTES
                b = (
                    base
                    + self.up_base
                    + slot * self.b_bytes
                    + (j % 2) * (self.b_bytes // 2)
                )
                for byte in cutlass.range_constexpr(4):
                    ad = Int64(((a >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                    bd = Int64(((b >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                    _tcgen05_gemm(
                        tbase + half * self.half,
                        ad,
                        bd,
                        sa,
                        sb + (j % 2) * 4,
                        j * 4 + byte,
                        byte,
                        False,
                        self.half,
                    )
                if cutlass.const_expr(j % 2 == 1):
                    tcgen05_fence_before()
                    _done(bar + self.up_free + slot, Int32(self.weight_senders))
            if half == 1:
                _done(bar + self.acc_ready + (turn & 3), mask)
            elif panel < self.fc1_steps:
                _done(bar + self.prefix_ready, mask)

    @cute.jit
    def _initial_weight(self, mEnd, mid, hi, lane, rows, bar):
        if cutlass.const_expr(self.pf_mode != "e0"):
            return super()._initial_weight(mEnd, mid, hi, lane, rows, bar)
        lo, even_n, end_a, end_b = self._prefix_tiles(mid, hi, lane, Int32(0))
        tile = cute.arch.block_idx()[0] // self.cluster
        tile *= self._chunk(rows)
        segment = Int32(0)
        total = cute.arch.shuffle_sync(end_b, offset=31)
        segment, mid, hi, lo, even_n, end_a, end_b, total = self._advance(
            mEnd, tile, lane, segment, mid, hi, lo, even_n, end_a, end_b, total
        )
        ea = cute.arch.popc(cute.arch.vote_ballot_sync(tile >= end_a))
        eb = cute.arch.popc(cute.arch.vote_ballot_sync(tile >= end_b))
        expert = ea + eb
        odd = ea - eb
        previous = cute.arch.shuffle_sync(end_a - even_n * (1 - odd), offset=eb)
        rel = tile - previous
        cute.arch.mbarrier_arrive(bar + self.q_free)
        raw = (
            segment
            + expert
            - Int32(expert == _EXPERTS_PER_WARP) * (segment + _EXPERTS_PER_WARP + 1)
        )
        if raw >= 0:
            raw = raw | (Int32(rel == 0) << _PF_BIT_SHIFT)
        return raw

    @cute.jit
    def _load_weights(self, initial, b1, s1, b2, s2, td, tsd, base, bar, meta, rank):
        if cutlass.const_expr(self.pf_mode != "e0"):
            super()._load_weights(
                initial, b1, s1, b2, s2, td, tsd, base, bar, meta, rank
            )
            return
        seq = Int32(0)
        packed = initial
        while packed >= 0:
            expert = packed & Int32(_EXPERT_MASK)
            sender = (packed >> _PF_BIT_SHIFT) & Int32(1)
            up_pos, down_pos = self._weight_offsets(seq)
            self._fetch(
                b1,
                s1,
                base,
                bar,
                rank,
                up_pos,
                expert * self.b1,
                self.b1,
                False,
                edge_b=td,
                sender_override=sender,
            )
            first = expert * self.b2
            self._fetch(
                b2,
                s2,
                base,
                bar,
                rank,
                down_pos,
                first,
                self.full_down,
                True,
                edge_b=td,
                high_b=tsd,
                sender_override=sender,
                meta=meta if cutlass.const_expr(self.xtile_pf) else None,
                seq=seq if cutlass.const_expr(self.xtile_pf) else None,
                next_b1=b1 if cutlass.const_expr(self.xtile_pf) else None,
            )
            seq += 1
            packed, _, _ = self._read_item(bar, meta, seq)

    @cute.jit
    def _fetch(
        self,
        b,
        s,
        base,
        bar,
        rank,
        pos,
        begin,
        count: cutlass.Constexpr,
        down: cutlass.Constexpr,
        narrow: cutlass.Constexpr = False,
        edge_b=None,
        high_b=None,
        sender_override=None,
        meta=None,
        seq=None,
        next_b1=None,
    ):
        stride_b = self.down_bytes if down else self.b_bytes
        stride_s = self.bs_bytes
        rows = (self.down_n if down else self.n) // 2
        stages = self.stages
        ready_base = self.b_ready if down else self.up_ready
        free_base = self.b_free if down else self.up_free
        b_addr = self.b_base if down else self.up_base
        policy = self.weight_hint if cutlass.const_expr(down) else self.fc1_hint
        if cutlass.const_expr(down and next_b1 is not None):
            nseq = seq + 1
            nslot = nseq & (_META_SLOTS - 1)
            nphase = (nseq >> _META_SHIFT) & 1
            qbar = shared_address(bar + self.q_ready + nslot)
        with cute.arch.elect_one():
            for i in cutlass.range(count, unroll=1):
                ticket = pos + i
                slot = ticket % stages
                phase = (ticket // stages) & 1
                _wait(bar + free_base + slot, phase ^ 1)
                ready = _bar_address(bar + ready_base + slot, Int32(0))
                idx = begin + i
                dst = base + b_addr + slot * stride_b
                if cutlass.const_expr(down):
                    hi = i >> 3
                    f_panel = hi >> 1
                    f_half = hi & 1
                    f_pair = i & 7
                    # Permute Panel-1 tickets 16..31:
                    # 16..17 -> P1_lo(6..7), 18..19 -> P1_hi(6..7),
                    # 20..25 -> P1_lo(0..5), 26..31 -> P1_hi(0..5).
                    is_p1 = Int32(f_panel == 1)
                    u = i - 16
                    in_head = Int32(u < 4)
                    p1_half = Int32(((u >= 2) & (u < 4)) | (u >= 10))
                    p1_pair = in_head * (6 + (u & 1)) + (1 - in_head) * (
                        u - 4 - 6 * p1_half
                    )
                    f_half = f_half + is_p1 * (p1_half - f_half)
                    f_pair = f_pair + is_p1 * (p1_pair - f_pair)
                    f_k = begin + f_panel * 16 + f_pair * 2
                    if rank == 0:
                        sf = base + self.bs_base + slot * stride_s
                        _transfer(
                            sf,
                            high_b,
                            (0, f_half * 4, f_k),
                            ready,
                            Int32(self.panel_mask),
                            policy,
                        )
                    _transfer(
                        dst,
                        edge_b,
                        (0, f_half * 128 + rank * 64, f_k),
                        ready,
                        None,
                        policy,
                    )
                    if cutlass.const_expr(sender_override is not None):
                        sender = sender_override
                    else:
                        cluster = cute.arch.block_idx()[0] // self.cluster
                        sender = Int32(cluster % self.pf_clusters == 0)
                    fut_i = i + _OAI_FC2_PREFETCH_DISTANCE
                    fut_hi = fut_i >> 3
                    fut_panel = fut_hi >> 1
                    fut_half = fut_hi & 1
                    fut_pair = fut_i & 7
                    fis_p1 = Int32(fut_panel == 1)
                    fu = fut_i - 16
                    fin_head = Int32(fu < 4)
                    fp1_half = Int32(((fu >= 2) & (fu < 4)) | (fu >= 10))
                    fp1_pair = fin_head * (6 + (fu & 1)) + (1 - fin_head) * (
                        fu - 4 - 6 * fp1_half
                    )
                    fut_half = fut_half + fis_p1 * (fp1_half - fut_half)
                    fut_pair = fut_pair + fis_p1 * (fp1_pair - fut_pair)
                    fut_k = begin + fut_panel * 16 + fut_pair * 2
                    _asm(
                        "{ .reg .pred issue; setp.ne.b32 issue, $4, 0; "
                        "@issue cp.async.bulk.prefetch.tensor.3d.L2.global [$0, {$1, $2, $3}]; }",
                        "l,r,r,r,r",
                        edge_b,
                        Int32(0),
                        fut_half * 128 + rank * 64,
                        fut_k,
                        Int32(sender & Int32(fut_i < count)),
                    )
                    if cutlass.const_expr(next_b1 is not None):
                        # Non-blocking, non-consuming peek of seq+1 expert to prefetch FC1 tickets 0..5
                        # during FC2 tail tickets 26..31 (gated on next tile's bit-30 tile-0 flag).
                        in_tail = Int32(fut_i >= count)
                        nready = _try_peek_ready(qbar, nphase)
                        npacked = Int32(-1)
                        if (in_tail & nready) != 0:
                            npacked = meta[3 * nslot]
                        nexp = npacked & Int32(_EXPERT_MASK)
                        npf = Int32(
                            (npacked >= 0) & (((npacked >> _PF_BIT_SHIFT) & 1) != 0)
                        )
                        nk = (
                            nexp * self.b1 + (i - (count - _OAI_FC2_PREFETCH_DISTANCE))
                        ) * 2
                        _asm(
                            "{ .reg .pred issue; setp.ne.b32 issue, $4, 0; "
                            "@issue cp.async.bulk.prefetch.tensor.3d.L2.global [$0, {$1, $2, $3}]; }",
                            "l,r,r,r,r",
                            next_b1,
                            Int32(0),
                            rank * 64,
                            nk,
                            Int32(in_tail & nready & npf),
                        )
                else:
                    if rank == 0:
                        sf = base + self.bs_base + slot * stride_s
                        _transfer(
                            sf, s, (0, idx * 8), ready, Int32(self.panel_mask), policy
                        )
                    _transfer(
                        dst, b, (0, rank * rows // 2, idx * 2), ready, None, policy
                    )
                    if cutlass.const_expr(sender_override is not None):
                        sender = sender_override
                    else:
                        cluster = cute.arch.block_idx()[0] // self.cluster
                        sender = Int32(cluster % self.pf_clusters == 0)
                    future = idx + _OAI_FC1_PREFETCH_DISTANCE
                    _asm(
                        "{ .reg .pred issue; setp.ne.b32 issue, $4, 0; "
                        "@issue cp.async.bulk.prefetch.tensor.3d.L2.global [$0, {$1, $2, $3}]; }",
                        "l,r,r,r,r",
                        b,
                        Int32(0),
                        rank * rows // 2,
                        future * 2,
                        Int32(sender & Int32(future < begin + count)),
                    )
                    fc2_pair = i - (count - self.fc1_to_fc2_pf)
                    fc2_k = (begin >> 1) + fc2_pair * 2
                    _asm(
                        "{ .reg .pred issue; setp.ne.b32 issue, $4, 0; "
                        "@issue cp.async.bulk.prefetch.tensor.3d.L2.global [$0, {$1, $2, $3}]; }",
                        "l,r,r,r,r",
                        edge_b,
                        Int32(0),
                        rank * 64,
                        fc2_k,
                        Int32(sender & Int32(i >= count - self.fc1_to_fc2_pf)),
                    )
                expected = stride_b + Int32(rank == 0) * (2 * stride_s)
                _asm(
                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                    "r,r",
                    _bar_address(bar + ready_base + slot, Int32(0)),
                    expected,
                )

    @cute.jit
    def _split_fc2(self, ring_mask, base, tbase, bar, mask, pos, step, seq):
        """Dual-half Panel-1 early-retire FC2 retiring aliased Z[12..15] 96 MMAs before next FC1."""
        a = base + self.z_base
        sf = base + self.zs_base

        for index in cutlass.range(4, unroll=1):
            half = index & 1
            panel = index >> 1
            turn = step + panel
            start = pos + index * 8
            acc = tbase + half * 128

            in_p1 = Int32(index >= 2)
            body_start = start + in_p1 * (4 - 2 * Int32(index == 3))
            ss_end = 8 - 2 * in_p1

            if index == 2:
                # Consume aliased Z[12..15] into acc0 (P1_lo) then acc1 (P1_hi), retiring late_free[1..4]
                # immediately after each P1_hi strip so gather4 overlaps both P1_lo(0..11) and P1_hi(0..11).
                for p_half in cutlass.range_constexpr(2):
                    p_acc = tbase + p_half * 128
                    for t in cutlass.range_constexpr(2):
                        slot, _, sb = self._stage_packet(
                            ring_mask, base, tbase, bar, start + p_half * 2 + t, False
                        )
                        if cutlass.const_expr(t == 0):
                            _wait(bar + self.acc_free + p_half, (turn & 1) ^ 1)
                            tcgen05_fence_after()
                        b0 = base + self.b_base + slot * self.b_bytes
                        for pair in cutlass.range_constexpr(2):
                            j = 12 + t * 2 + pair
                            sa = tbase + self.sfa + 4 * pair
                            _copy_sf(sa, sf + j * _SF_BYTES)
                            bp = b0 + pair * (self.b_bytes // 2)
                            ap = a + j * _A_BYTES
                            for byte in cutlass.range_constexpr(4):
                                bd = Int64(((bp >> 4) & 0x3FFF) + byte * 2) | Int64(
                                    _SW128_DESC
                                )
                                ad = Int64(((ap >> 4) & 0x3FFF) + byte * 2) | Int64(
                                    _SW128_DESC
                                )
                                _tcgen05_gemm(
                                    p_acc,
                                    ad,
                                    bd,
                                    sa,
                                    sb + pair * 4,
                                    t * 8 + pair * 4 + byte,
                                    byte,
                                    False,
                                    128,
                                )
                            if cutlass.const_expr(p_half == 1):
                                _done(bar + self.late_free + 1 + (t * 2 + pair), mask)
                        tcgen05_fence_before()
                        _done(bar + self.b_free + slot, Int32(self.weight_senders))

            # Physical packets 0..2 -> TMEM Z[0..5] (TS).
            for pkt in cutlass.range(3, unroll=1):
                slot, _, sb = self._stage_packet(
                    ring_mask, base, tbase, bar, body_start + pkt, False
                )
                if pkt == 0:
                    if index < 2:
                        _wait(bar + self.acc_free + half, (turn & 1) ^ 1)
                        tcgen05_fence_after()
                b0 = base + self.b_base + slot * self.b_bytes
                for pair in cutlass.range_constexpr(2):
                    j = pkt * 2 + pair
                    if index == 0:
                        _wait(bar + self.z_ready + j, seq & 1)
                        _acquire_smem()
                        tcgen05_fence_after()
                    sa = tbase + self.sfa + 4 * pair
                    _copy_sf(sa, sf + j * _SF_BYTES)
                    bp = b0 + pair * (self.b_bytes // 2)
                    for byte in cutlass.range_constexpr(4):
                        bd = Int64(((bp >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                        at = tbase + self.z_col + j * 32 + byte * 8
                        _tcgen05_gemm(
                            acc,
                            at,
                            bd,
                            sa,
                            sb + pair * 4,
                            (j * 4 + byte) + in_p1,
                            byte,
                            True,
                            128,
                        )
                tcgen05_fence_before()
                _done(bar + self.b_free + slot, Int32(self.weight_senders))

            # Physical packet 3 -> bridge Z[6] (TS) + Z[7] (SS).
            slot, _, sb = self._stage_packet(
                ring_mask, base, tbase, bar, body_start + 3, False
            )
            b0 = base + self.b_base + slot * self.b_bytes
            if index == 0:
                _wait(bar + self.z_ready + 6, seq & 1)
                _acquire_smem()
                tcgen05_fence_after()
            sa0 = tbase + self.sfa
            _copy_sf(sa0, sf + 6 * _SF_BYTES)
            for byte in cutlass.range_constexpr(4):
                bd = Int64(((b0 >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                _tcgen05_gemm(
                    acc,
                    tbase + self.z_col + 6 * 32 + byte * 8,
                    bd,
                    sa0,
                    sb,
                    24 + byte,
                    byte,
                    True,
                    128,
                )
            if index == 0:
                _wait(bar + self.z_ready + 7, seq & 1)
                _acquire_smem()
                tcgen05_fence_after()
            sa1 = tbase + self.sfa + 4
            _copy_sf(sa1, sf + 7 * _SF_BYTES)
            bp1 = b0 + (self.b_bytes // 2)
            ap7 = a + 7 * _A_BYTES
            for byte in cutlass.range_constexpr(4):
                bd = Int64(((bp1 >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                ad = Int64(((ap7 >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                _tcgen05_gemm(acc, ad, bd, sa1, sb + 4, 28 + byte, byte, False, 128)
            tcgen05_fence_before()
            _done(bar + self.b_free + slot, Int32(self.weight_senders))

            # Physical packets 4..ss_end-1 -> SMEM Z[8..15] (Panel 0) or Z[8..11] (Panel 1).
            for pkt in cutlass.range(4, ss_end, unroll=1):
                slot, _, sb = self._stage_packet(
                    ring_mask, base, tbase, bar, body_start + pkt, False
                )
                b0 = base + self.b_base + slot * self.b_bytes
                for pair in cutlass.range_constexpr(2):
                    j = pkt * 2 + pair
                    if index == 0:
                        if j <= self.delayed:
                            _wait(bar + self.z_ready + j, seq & 1)
                            _acquire_smem()
                            tcgen05_fence_after()
                    sa = tbase + self.sfa + 4 * pair
                    _copy_sf(sa, sf + j * _SF_BYTES)
                    bp = b0 + pair * (self.b_bytes // 2)
                    ap = a + j * _A_BYTES
                    for byte in cutlass.range_constexpr(4):
                        bd = Int64(((bp >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                        ad = Int64(((ap >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                        _tcgen05_gemm(
                            acc,
                            ad,
                            bd,
                            sa,
                            sb + pair * 4,
                            j * 4 + byte,
                            byte,
                            False,
                            128,
                        )
                tcgen05_fence_before()
                _done(bar + self.b_free + slot, Int32(self.weight_senders))

            if half == 0:
                _done(bar + self.low_ready, mask)
            else:
                _done(bar + self.acc_ready + (turn & 3), mask)


_QG4_X_EF_MAX_ROWS = 200_000


def _resolve_mxfp8_qg4_rpw(warps: int, n_rows: int) -> int:
    """Resolve adaptive rows_per_warp for SM103 MXFP8 gather4 quantization."""
    return (
        2
        if (
            (warps == 4 and n_rows >= 2) or (warps == 8 and n_rows > _QG4_X_EF_MAX_ROWS)
        )
        else 1
    )


@cache
def _compile_gather4_dispatch_mxfp8(
    arch,
    heads: int,
    wide_ld: bool,
    warps: int,
    x_ef: bool = False,
    rows_per_warp: int = 1,
):
    x_align = 32 if wide_ld else 16
    mX = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=x_align
    )
    i32_vec = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), assumed_align=4
    )
    u8_64 = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int64(),), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    opts = "--enable-tvm-ffi --opt-level 3"
    if x_ef:
        opts += f" --gpu-arch=sm_{arch[0]}{arch[1]}a"
    start = perf_counter()
    fn = cute.compile(
        FastQuantizeGather4Mxfp8(
            heads,
            wide_ld=wide_ld,
            warps=warps,
            x_ef=x_ef,
            rows_per_warp=rows_per_warp,
        ),
        mX,
        i32_vec(),
        i32_vec(),
        i32_vec(),
        i32_vec(),
        i32_vec(),
        u8_64(),
        u8_64(),
        cutlass.Int32(1),
        stream,
        options=opts,
    )
    _LOG.info(
        "compile fast_quantize_gather4_mxfp8 heads=%s wide_ld=%s warps=%s x_ef=%s rpw=%s sm%s%s %.3f s",
        heads,
        wide_ld,
        warps,
        x_ef,
        rows_per_warp,
        *arch,
        perf_counter() - start,
    )
    return fn


def fast_quantize_gather4_mxfp8(
    flat_x: torch.Tensor,
    idx: torch.Tensor,
    ranks: torch.Tensor,
    offs: torch.Tensor,
    pos: torch.Tensor,
    src: torch.Tensor,
    q_src: torch.Tensor,
    q_sf: torch.Tensor,
    *,
    heads: int,
    warps: int = _WARPS,
    x_ef: bool | None = None,
    rows_per_warp: int | None = None,
) -> None:
    """Compute pos = offs[h*256+e] + rank, scatter compact 4B src[pos] = row, and write linear MXFP8."""
    if flat_x.ndim != 2 or flat_x.size(1) != _DIM or flat_x.dtype != torch.bfloat16:
        raise ValueError(
            f"Expected BF16 flat_x [R, {_DIM}], got {flat_x.dtype} {tuple(flat_x.shape)}"
        )
    n_rows = flat_x.size(0)
    if n_rows == 0:
        return
    if heads < 1:
        raise ValueError(f"heads must be >= 1, got {heads}")
    groups = heads * _EXPERTS
    n_slots = n_rows * _TOP_K
    max_padded_slots = ((n_slots + min(n_slots, groups) * (_M - 1)) // _M) * _M
    if n_rows >= 2**31 or max_padded_slots >= 2**31:
        raise ValueError(
            f"Row/slot count overflows int32: n_rows={n_rows}, max_padded_slots={max_padded_slots}"
        )
    device = flat_x.device
    if not flat_x.is_cuda or device.index != torch.cuda.current_device():
        raise ValueError("Use the current CUDA device")
    arch = torch.cuda.get_device_capability(device)
    if arch != (10, 3):
        raise ValueError(f"Expected SM103 (B300/GB300), got sm{arch[0]}{arch[1]}")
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
            f"Invalid src buffer: expected contiguous int32[>={max_padded_slots}] on {device}"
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
        q_sf.device != device
        or q_sf.dtype != torch.uint8
        or not q_sf.is_contiguous()
        or q_sf.shape != (n_rows, _SF_ROW_BYTES)
    ):
        raise ValueError(
            f"Expected contiguous uint8 [{n_rows}, {_SF_ROW_BYTES}] q_sf on {device}"
        )
    if flat_x.data_ptr() % 16 or q_src.data_ptr() % 16 or q_sf.data_ptr() % 16:
        raise ValueError("flat_x, q_src, and q_sf must be 16-byte aligned")
    wide_ld = flat_x.data_ptr() % 32 == 0
    if x_ef is None:
        resolved_x_ef = wide_ld and n_rows <= _QG4_X_EF_MAX_ROWS
    elif isinstance(x_ef, bool):
        resolved_x_ef = x_ef and wide_ld
    else:
        raise ValueError(f"x_ef must be a bool or None, got {x_ef!r}")
    if rows_per_warp is None:
        resolved_rpw = _resolve_mxfp8_qg4_rpw(warps, n_rows)
    elif (
        isinstance(rows_per_warp, int)
        and not isinstance(rows_per_warp, bool)
        and rows_per_warp in (1, 2)
    ):
        resolved_rpw = rows_per_warp
    else:
        raise ValueError(f"rows_per_warp must be 1, 2, or None, got {rows_per_warp!r}")
    fn = _compile_gather4_dispatch_mxfp8(
        arch, heads, wide_ld, warps, resolved_x_ef, resolved_rpw
    )
    fn(
        flat_x.view(torch.int32).view(-1),
        idx.view(-1),
        ranks.view(-1),
        offs.view(-1),
        pos.view(-1),
        src.view(-1),
        q_src.view(-1),
        q_sf.view(-1),
        n_rows,
    )


@cache
def _compile_grouped_mxfp8_gather4(
    arch,
    dim: int = 512,
    inter_dim: int = 2048,
    clip_up: bool = False,
    out_int8: bool = False,
    x_hint: int = _EVICT_FIRST,
    unroll_g4: int = 32,
    pf_clusters: int = _OAI_PREFETCH_CLUSTERS,
    hoist_xs_copy: bool = True,
    pf_mode: str = "e0",
    fc1_to_fc2_pf: int = _DEFAULT_FC1_TO_FC2_PF,
    pairs_grain: bool = False,
    xtile_pf: bool = True,
):
    if arch != (10, 3):
        raise ValueError(
            f"MXFP8 TMA tile::gather4 requires SM103 (B300/GB300), got sm{arch[0]}{arch[1]}"
        )

    def tensor(dtype, extent, align=16):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (extent,), assumed_align=align
        )

    def bulk():
        return tensor(cutlass.Int32, cute.sym_int64(divisibility=32))

    kernel = GroupedMxfp8Gather4(
        dim,
        inter_dim,
        clip_up=clip_up,
        out_int8=out_int8,
        x_hint=x_hint,
        unroll_g4=unroll_g4,
        pf_clusters=pf_clusters,
        hoist_xs_copy=hoist_xs_copy,
        pf_mode=pf_mode,
        fc1_to_fc2_pf=fc1_to_fc2_pf,
        pairs_grain=pairs_grain,
        xtile_pf=xtile_pf,
    )
    out_arg = (
        tensor(cutlass.Uint8, cute.sym_int64(divisibility=16), 32)
        if out_int8
        else tensor(cutlass.BFloat16, cute.sym_int64(), 32)
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    fn = cute.compile(
        kernel,
        tensor(cutlass.Int64, 16, 64),
        tensor(cutlass.Int32, cute.sym_int(), 4),
        tensor(cutlass.Int32, cute.sym_int64(), 16),
        cutlass.Int32(1),
        bulk(),
        bulk(),
        bulk(),
        bulk(),
        tensor(cutlass.Int32, cute.sym_int(), 4),
        tensor(cutlass.Int32, 1, 4),
        out_arg,
        cutlass.Int32(1),
        stream,
        options=f"--enable-tvm-ffi --opt-level {kernel.opt_level} --gpu-arch=sm_103a",
    )
    _LOG.info(
        "compile grouped_mxfp8_gather4 clip_up=%s out_int8=%s unroll_g4=%s pf_mode=%s pf_clusters=%s fc1_to_fc2_pf=%s pairs=%s xtile=%s hoist_xs=%s D=%s I=%s sm%s%s %.3f s",
        clip_up,
        out_int8,
        unroll_g4,
        pf_mode,
        pf_clusters,
        fc1_to_fc2_pf,
        pairs_grain,
        xtile_pf,
        hoist_xs_copy,
        dim,
        inter_dim,
        *arch,
        perf_counter() - start,
    )
    return fn
