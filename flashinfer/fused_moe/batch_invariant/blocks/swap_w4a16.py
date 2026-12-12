# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The swapped body of the W4A16 classes (MXFP4 expert weights x bf16 tokens): the weights decoded inside the kernel.

The class is the bf16 class on the decoded weights (:mod:`..spec_w4a16`): an MXFP4 element ``e2m1 * 2^(s - 127)`` is a bf16
value (bf16 carries the UE8M0 exponent's 8 bits and bias, e2m1 one mantissa bit), so the MMA reads exactly the bf16
operands the bf16 class reads from the dequantized weights and folds them in the bf16 class's ``mma16`` order. Only the
origin of the weight operand changes: the TMA brings the packed e2m1 bytes of the weight tile (``(128, tile_k / 2)``
bytes in the 64-byte swizzle, 128-byte at the 256-element k-step; the expert as the batch coordinate) into a raw ring beside
the token box; a transform warpgroup (one weight row per thread, the row = the thread's TMEM lane) reads the row's UE8M0
bytes of the k-tile (32-bit words of four, staged by the same TMA stage from the scales' k-tile-major copy ``(N, K / 128,
E)``), decodes 32 elements per scale (``cvt`` e2m1 -> bf16, then one ``mul.rn.bf16x2`` by the power of two: exact) and
stores them into the tensor memory with ``tcgen05.st`` (a thread a lane, a 32-bit column a bf16 pair in K order), where the
MMA reads its A operand (``kind::f16``, A from TMEM, B the token box from shared memory): the decoded tile never goes
through shared memory. Two transform warpgroups take the k-steps in turn. The MMA warp waits on the TMA's barrier (the
token box) and the transform's (the weights) and releases both with its commit; ``tcgen05.fence`` orders the TMEM stores
and the MMA's reads around those hand-offs. A placement: the same bits as the bf16 swapped body on the decoded weights (the
tests compare them bitwise).

Scope: the box form (no gather), the 128-row weight tile (one row per transform thread), token tiles of 8 .. 128 tokens
(:data:`W4A16_TOKEN_TILES`), ``K`` a multiple of 128 (256 for the long k-step of the narrow tiles), ``N`` a multiple of 128
(whole weight tiles; the op checks it).
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ....batch_invariant import jit
from ....gemm.batch_invariant.blocks.operands import ACC_DTYPE, BAR_TMEM_ALLOC
from ....gemm.batch_invariant.generator import RASTERS, Knobs
from .. import pdl
from .epilogue import BAR_EPI_JOIN, GroupedEpilogueBlock
from .scheduler import MAX_E, GroupScheduler, build_group_tables
from .swap import (
    SwappedGroupedGemm,
    plan_knobs_of,
    swapped_epilogue_loop,
)

#: CUDA 13.2 adds ``cvt.rn.bf16x2.e2m1x2``; earlier toolkits widen e2m1 -> f16 -> f32 -> bf16, which is exact for every
#: e2m1 value, so both forms give the same bf16 operand (the same check as the CuTe-DSL W4A16 kernels', kept here so the
#: batch-invariant MoE cache key does not follow the non-invariant MoE sources).
_HAS_DIRECT_FP4_TO_BF16_CVT = cutlass.CUDA_VERSION.major > 13 or (
    cutlass.CUDA_VERSION.major == 13 and cutlass.CUDA_VERSION.minor >= 2
)

#: The transform warpgroups: each decodes whole k-steps (one weight row per thread), the groups taking the k-steps in turn
#: (a placement). B200, Kimi-K3 shapes: two groups 5-8% faster than one (the decode is ALU-bound once the TMEM path and the
#: swizzled raw ring removed the shared-memory traffic); deeper decoded rings no faster.
TRANSFORM_GROUPS = 2
TRANSFORM_WARPS = 4 * TRANSFORM_GROUPS
W4A16_WEIGHT_TILE = 128
#: Elements per UE8M0 scale (the OCP MX block).
MX_BLOCK = 32
#: Columns per ``tcgen05.st`` (a 32-bit column a bf16 pair): 32 columns = two MX blocks, stored as soon as they are decoded
#: (a whole 64-column k-tile at once needs 64 live registers: more than the four-epilogue-warpgroup records leave).
TMEM_ST_COLS = 32
ST_BLOCKS = 2 * TMEM_ST_COLS // MX_BLOCK
W4A16_K_ALIGN = 128
#: The decoded operand ring in TMEM (one stage per transform group plus one: the MMA reads one while the groups fill the
#: others; ``tile_k / 2`` columns a stage) and the cap of the raw ring (packed codes, scale words, token box), which takes
#: the shared memory.
W4A16_T_STAGES = TRANSFORM_GROUPS + 1
W4A16_RAW_STAGES_MAX = 16
#: The token tiles: the bf16 swapped records' narrow tiles and two wide ones. The decoded weight tile sits in TMEM whatever
#: the token tile, so a prefill expert's rows take one or a few token tiles, each decoding the weights once in the kernel (no
#: bf16 scratch). Every tile folds the same ``mma16`` K steps from +0: a placement. Not records: 256 tokens (one accumulator
#: stage beside the decoded A stages, slower than 128 at every load measured on B200) and 192 (a variant with two TMEM A
#: stages was intermittently wrong on one work tile and was not root-caused); a token tile must split into the epilogue
#: warpgroups' 32-column subtiles exactly.
W4A16_TOKEN_TILES = (8, 16, 32, 64, 128)
#: The token tiles the op's dispatcher picks from: all of them.
W4A16_DEFAULT_TILES = W4A16_TOKEN_TILES
#: The 128-token tile's throughput per row of tile capacity relative to the 64-token tile's (B200, Kimi-K3 shapes, SiTU,
#: 56 and 112 local experts: one decode per weight tile for twice the tokens).
WIDE_TILE_SPEEDUP = 1.25


def default_token_tile(rows: int) -> int:
    """The dispatcher's token tile for ``rows`` mean routed rows per expert (a placement): the narrowest of 8 / 16 / 32 /
    64 holding them; above 64 rows, 64 or 128 by the padded rows of an expert's tiles over the tile's relative throughput
    (``WIDE_TILE_SPEEDUP``)."""
    if rows <= 64:
        return next(t for t in (8, 16, 32, 64) if t >= rows)
    cost = {
        64: -(-rows // 64) * 64,
        128: -(-rows // 128) * 128 / WIDE_TILE_SPEEDUP,
    }
    return 128 if cost[128] <= cost[64] else 64


#: Token columns per epilogue subtile of a wide tile: each of the four epilogue warpgroups takes ``tile / 4`` columns in
#: subtiles of at most this many (the TMEM load's registers per thread).
W4A16_EPI_COLS = 32
TMEM_COLS = 512
#: The epilogue's gated chains on every lane (the up / gate lane pair splits the columns, ``swapped_epilogue_loop``'s
#: ``split_pairs``) with this many columns per liveness branch: the SiTU GEMM1 at 4096 tokens 7.7 -> 3.9 ms (B200).
W4A16_EPI_ILP = 8
#: The long k-step (256 elements: 16 KB of codes per stage instead of 8) for the token tiles up to this width, where the
#: body streams the weights (the decode-bound loads); K must be a multiple of 256. A placement of the same fold (the
#: lowering's inner radix).
K256_MAX_TOKEN_TILE = 64
#: Shared memory kept beside the raw ring: the stage barriers, the TMEM holding word and alignment slack (the group tables
#: are the plan's ``table_bytes``).
RAW_RING_RESERVE = 4096


def w4a16_knobs(token_tile: int, raster: str = "m") -> Knobs:
    """The W4A16 swapped record: 128 weight rows (one per transform thread) x ``token_tile`` tokens, 1-CTA, no cluster."""
    if token_tile not in W4A16_TOKEN_TILES:
        raise ValueError(
            f"the W4A16 swapped body takes the token tiles {W4A16_TOKEN_TILES}, not {token_tile}"
        )
    if raster not in RASTERS:
        raise ValueError(
            f"the W4A16 swapped body takes the rasters {RASTERS}, not {raster!r}"
        )
    return Knobs(
        (W4A16_WEIGHT_TILE, token_tile), (1, 1), False, True, raster, 1, swap_ab=True
    )


def is_w4a16_record(knobs: Knobs) -> bool:
    """A record the W4A16 swapped body takes: the bf16 swapped record's form at the 128-row weight tile and one of
    ``W4A16_TOKEN_TILES``, at the format's default stage (``k_block`` 0: the k-step is the ``k256`` flag, which the kernel
    name carries, so a ``k_block`` would compile differently under the same name)."""
    return (
        knobs.swap_ab
        and knobs.tile_m == W4A16_WEIGHT_TILE
        and knobs.tile_n in W4A16_TOKEN_TILES
        and knobs.raster_along in RASTERS
        and knobs.cluster_shape_mn == (1, 1)
        and not knobs.use_2cta_instrs
        and knobs.swizzle_size == 1
        and knobs.cluster_k == 1
        and not knobs.cta_chunks
        and not knobs.gather_a
        and knobs.use_tma_store
        and knobs.k_block == 0
    )


@dsl_user_op
def mxfp4x32_to_bf16(w0, w1, w2, w3, s, *, loc=None, ip=None):
    """One 32-element MXFP4 block -- 16 bytes as four words, the low nibble of a byte the even element -- and its UE8M0
    byte ``s`` -> 16 words of bf16 pairs, ``bf16(e2m1) * 2^(s - 127)`` by one ``mul.rn``: exact for ``s <= 252`` (``s = 0``
    is ``2^-127``, a bf16 subnormal), the largest codes at 253 / 254 round to +-inf, ``s = 255`` is NaN (the MX encoding)."""
    lines = [
        "{",
        ".reg .b8 q<16>;",
        ".reg .b32 t, sc;",
        ".reg .pred p0, p1;",
    ]
    if not _HAS_DIRECT_FP4_TO_BF16_CVT:
        lines.append(".reg .b32 h; .reg .b16 lo, hi; .reg .f32 fa, fb;")
    for w in range(4):
        lines.append(
            f"mov.b32 {{q{4 * w}, q{4 * w + 1}, q{4 * w + 2}, q{4 * w + 3}}}, ${16 + w};"
        )
    lines += [
        "shl.b32 t, $20, 7;",
        "setp.eq.u32 p0, $20, 0;",
        "selp.b32 t, 64, t, p0;",
        "setp.eq.u32 p1, $20, 255;",
        "selp.b32 t, 32704, t, p1;",
        "prmt.b32 sc, t, t, 0x1010;",
    ]
    for i in range(16):
        if _HAS_DIRECT_FP4_TO_BF16_CVT:
            lines.append(f"cvt.rn.bf16x2.e2m1x2 ${i}, q{i};")
        else:
            # e2m1 -> f16 is exact and f16 -> f32 -> bf16 is exact for e2m1 values
            lines.append(
                f"cvt.rn.f16x2.e2m1x2 h, q{i}; mov.b32 {{lo, hi}}, h; cvt.f32.f16 fa, lo; cvt.f32.f16 fb, hi; "
                f"cvt.rn.bf16x2.f32 ${i}, fb, fa;"
            )
        lines.append(f"mul.rn.bf16x2 ${i}, ${i}, sc;")
    lines.append("}")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 16),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3, s)],
        "\n".join(lines),
        ",".join(["=r"] * 16 + ["r"] * 5),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, result, [i], loc=loc, ip=ip))
        for i in range(16)
    )


@dsl_user_op
def tcgen05_fence(kind: str, *, loc=None, ip=None):
    """``tcgen05.fence::before_thread_sync`` / ``after_thread_sync``: orders the tcgen05 operations (the TMEM stores, the
    MMA's reads) around the mbarrier hand-offs between the transform warps and the MMA warp."""
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{kind};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def w4a16_producer_loop(
    st,
    k_tile_cnt: Int32,
    tile_sched,
    tma_producer,
    tma_atom_raw: cute.CopyAtom,
    tma_atom_tok: cute.CopyAtom,
    tRgR: cute.Tensor,
    tRsR: cute.Tensor,
    mTok_nkl: cute.Tensor,
    sTok: cute.Tensor,
    thr_mma,
    b_cta_coord,
    b_cta_layout,
    tma_atom_sf: cute.CopyAtom,
    tSgS: cute.Tensor,
    tSsS: cute.Tensor,
    n_stages: cutlass.Constexpr,
):
    """The swapped body's TMA producer (:func:`.swap.swap_tma_producer_loop`) with the packed weight bytes in place of the
    bf16 weight tile: per k-tile the raw weight box, its scale words and the token box on one stage barrier; the first
    stages' weight boxes are issued before their token boxes (the kernel waits for the predecessor grid at entry, for the
    group tables, so no load overlaps the predecessor's tail)."""
    work_tile = tile_sched.initial_work_tile_info()
    n_pre = cutlass.min(Int32(n_stages), k_tile_cnt)
    if not work_tile.is_valid_tile:
        n_pre = Int32(0)
    tRgR_slice = tRgR[(None, work_tile.n_tile, None, work_tile.e)]
    tSgS_slice = tSgS[(None, work_tile.n_tile, None, work_tile.e)]
    real_tok = cute.domain_offset((work_tile.row0, 0, 0), mTok_nkl)
    gTok = cute.local_tile(
        real_tok, cute.slice_(st.mma_tiler, (0, None, None)), (None, None, None)
    )
    tCgTok = thr_mma.partition_B(gTok)
    tTsTok, tTgTok = cpasync.tma_partition(
        tma_atom_tok,
        b_cta_coord,
        b_cta_layout,
        cute.group_modes(sTok, 0, 3),
        cute.group_modes(tCgTok, 0, 3),
    )
    tTgTok_slice = tTgTok[(None, 0, None, 0)]
    tma_producer.reset()
    tok_producer = tma_producer.clone()
    for _k_tile in cutlass.range(0, n_pre, 1, unroll=1):
        handle = tma_producer.acquire_and_advance()
        cute.copy(
            tma_atom_raw,
            tRgR_slice[(None, handle.count)],
            tRsR[(None, handle.index)],
            tma_bar_ptr=handle.barrier,
        )
        cute.copy(
            tma_atom_sf,
            tSgS_slice[(None, handle.count)],
            tSsS[(None, handle.index)],
            tma_bar_ptr=handle.barrier,
        )
    # the token rows are the predecessor's; the kernel already waited at entry (for the group tables), so this wait returns at
    # once and the weight boxes above overlap nothing today: kept as the placement point should the entry wait move
    cute.arch.griddepcontrol_wait()
    for _k_tile in cutlass.range(0, n_pre, 1, unroll=1):
        handle = tok_producer.current_handle()
        cute.copy(
            tma_atom_tok,
            tTgTok_slice[(None, handle.count)],
            tTsTok[(None, handle.index)],
            tma_bar_ptr=handle.barrier,
        )
        tok_producer.advance()
    k_start = n_pre
    while work_tile.is_valid_tile:
        tRgR_slice = tRgR[(None, work_tile.n_tile, None, work_tile.e)]
        tSgS_slice = tSgS[(None, work_tile.n_tile, None, work_tile.e)]
        real_tok = cute.domain_offset((work_tile.row0, 0, 0), mTok_nkl)
        gTok = cute.local_tile(
            real_tok, cute.slice_(st.mma_tiler, (0, None, None)), (None, None, None)
        )
        tCgTok = thr_mma.partition_B(gTok)
        tTsTok, tTgTok = cpasync.tma_partition(
            tma_atom_tok,
            b_cta_coord,
            b_cta_layout,
            cute.group_modes(sTok, 0, 3),
            cute.group_modes(tCgTok, 0, 3),
        )
        tTgTok_slice = tTgTok[(None, 0, None, 0)]
        peek_empty = cutlass.Boolean(1)
        if k_start < k_tile_cnt:
            peek_empty = tma_producer.try_acquire()
        for _k_tile in cutlass.range(k_start, k_tile_cnt, 1, unroll=1):
            handle = tma_producer.acquire_and_advance(peek_empty)
            cute.copy(
                tma_atom_raw,
                tRgR_slice[(None, handle.count)],
                tRsR[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
            )
            cute.copy(
                tma_atom_sf,
                tSgS_slice[(None, handle.count)],
                tSsS[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
            )
            cute.copy(
                tma_atom_tok,
                tTgTok_slice[(None, handle.count)],
                tTsTok[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
            )
            peek_empty = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_empty = tma_producer.try_acquire()
        tma_producer.reset()
        k_start = Int32(0)
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()
    pdl.trigger_late()
    tma_producer.tail()


@cute.jit
def w4a16_transform_loop(
    k_tile_cnt: Int32,
    tile_sched,
    ab_pipeline,
    t_pipeline,
    num_stages: cutlass.Constexpr,
    num_t_stages: cutlass.Constexpr,
    sRaw: cute.Tensor,
    sA: cute.Tensor,
    sSF: cute.Tensor,
    row: Int32,
    group: Int32,
    tile_k: cutlass.Constexpr,
):
    """The transform warpgroups: thread ``row`` of group ``group`` decodes weight row ``row`` of the k-steps whose index is
    ``group`` modulo ``TRANSFORM_GROUPS``, k-tiles ascending, the TMA ring's stages in its order (waits on the TMA's full
    barrier, never releases it: the MMA's commit does, after it read the token box) into the TMEM A stage of the transform
    ring (whose release is the MMA's commit). ``row`` is the thread's TMEM lane (``32 (warp % 4) + lane``: a warp reaches
    its lane quadrant only); the decoded row goes to its lane with ``tcgen05.st.32x32b`` (a thread a lane, a 32-bit column a
    bf16 pair in K order), two MX blocks per store."""
    ab_state = pipeline.make_pipeline_state(
        pipeline.PipelineUserType.Consumer, num_stages
    )
    t_state = pipeline.make_pipeline_state(
        pipeline.PipelineUserType.Producer, num_t_stages
    )
    nblk = tile_k // MX_BLOCK
    raw8 = cute.make_rmem_tensor(cute.make_layout(16 * ST_BLOCKS), cutlass.Uint8)
    raw = cute.recast_tensor(raw8, Uint32)
    atom = cute.make_copy_atom(
        tcgen05.St32x32bOp(tcgen05.Repetition(TMEM_ST_COLS)), cutlass.BFloat16
    )
    r2t = tcgen05.make_tmem_copy(atom, sA[(None, None, None, 0)])
    thr_r2t = r2t.get_slice(row)
    tDtA = thr_r2t.partition_D(sA)  # (CPY, 1, 1, column group, stage)
    # the row's decoded k-tile: register order = K order (the column groups the last mode)
    rA = cute.make_rmem_tensor(
        thr_r2t.partition_S(sA[(None, None, None, 0)]).shape, cutlass.BFloat16
    )
    rA32 = cute.recast_tensor(rA, Uint32)
    step = Int32(0)
    work_tile = tile_sched.initial_work_tile_info()
    while work_tile.is_valid_tile:
        for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            if step % TRANSFORM_GROUPS == group:
                ab_pipeline.consumer_wait(ab_state)
                t_pipeline.producer_acquire(t_state)
                stage = ab_state.index  # the raw ring's stage
                ts = t_state.index  # the decoded ring's stage
                tcgen05_fence(
                    "after_thread_sync"
                )  # the MMA's reads of the stage are complete
                # the row's four scale bytes of the k-tile, staged with its codes (a row past the weight's end reads the
                # TMA's zero fill: zero codes, never stored)
                row_bytes = sRaw[(row, None, stage)]
                # the row's scale words of the k-tile (four UE8M0 bytes each, block j: byte j % 4 of word j // 4)
                wds = [Uint32(sSF[(row, i, stage)]) for i in range(nblk // 4)]
                for j in cutlass.range_constexpr(nblk):
                    jj = j % ST_BLOCKS  # the block's place in its column group
                    if cutlass.const_expr(jj == 0):
                        # the column group's blocks: 16-byte chunks of the swizzled row (read as bytes: the swizzle is
                        # in bytes); a row past the weight's end reads the TMA's zero fill (zero codes, never stored)
                        for b in cutlass.range_constexpr(ST_BLOCKS):
                            cute.autovec_copy(
                                cute.logical_divide(row_bytes, cute.make_layout(16))[
                                    (None, j + b)
                                ],
                                cute.logical_divide(raw8, cute.make_layout(16))[
                                    (None, b)
                                ],
                            )
                    o = mxfp4x32_to_bf16(
                        raw[4 * jj],
                        raw[4 * jj + 1],
                        raw[4 * jj + 2],
                        raw[4 * jj + 3],
                        (wds[j // 4] >> Uint32(8 * (j % 4))) & Uint32(0xFF),
                    )
                    for w in cutlass.range_constexpr(16):
                        rA32[16 * j + w] = o[w]
                    if cutlass.const_expr(jj == ST_BLOCKS - 1):
                        # column group h (K elements 2 TMEM_ST_COLS h ..), stored as soon as its blocks are decoded
                        h = j // ST_BLOCKS
                        cute.copy(
                            r2t,
                            rA[(None, None, None, h)],
                            tDtA[(None, None, None, h, ts)],
                        )
                # the TMEM stores complete (tcgen05.wait::st) and are ordered before the arrival
                cute.arch.fence_view_async_tmem_store()
                tcgen05_fence("before_thread_sync")
                t_pipeline.producer_commit(t_state)
            ab_state.advance()
            t_state.advance()
            step = step + 1
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()
    t_pipeline.producer_tail(t_state)


@cute.jit
def w4a16_mma_loop(
    lowering,
    num_acc_stage: cutlass.Constexpr,
    num_t_stages: cutlass.Constexpr,
    k_tile_cnt: Int32,
    tile_sched,
    tiled_mma: cute.TiledMma,
    ab_consumer,
    t_pipeline,
    acc_pipeline,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCtAcc_base: cute.Tensor,
):
    """:func:`flashinfer.gemm.batch_invariant.blocks.mainloop.mma_fold` per tile with the transform barrier waited beside
    the TMA's: the same instructions in the same order (the lowering's blocks ascending, ``ACCUMULATE`` off on the fold's
    first step), both stages released by the commit."""
    acc_state = pipeline.make_pipeline_state(
        pipeline.PipelineUserType.Producer, num_acc_stage
    )
    t_state = pipeline.make_pipeline_state(
        pipeline.PipelineUserType.Consumer, num_t_stages
    )
    work_tile = tile_sched.initial_work_tile_info()
    while work_tile.is_valid_tile:
        tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
        ab_consumer.reset()
        peek_full = ab_consumer.try_wait()
        acc_pipeline.producer_acquire(acc_state)
        for k_tile in range(k_tile_cnt):
            handle = ab_consumer.wait_and_advance(peek_full)
            t_pipeline.consumer_wait(t_state)
            tcgen05_fence(
                "after_thread_sync"
            )  # the transform's TMEM stores of the stage are complete
            for j in lowering.inner_steps():
                tiled_mma.set(tcgen05.Field.ACCUMULATE, lowering.accumulate(k_tile, j))
                cute.gemm(
                    tiled_mma,
                    tCtAcc,
                    tCrA[
                        (None, None, j, t_state.index)
                    ],  # the decoded weights: the TMEM ring
                    tCrB[(None, None, j, handle.index)],  # the token box: the raw ring
                    tCtAcc,
                )
            handle.release()
            t_pipeline.consumer_release(t_state)
            t_state.advance()
            peek_full = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_full = ab_consumer.try_wait()
        acc_pipeline.producer_commit(acc_state)
        acc_state.advance()
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()
    acc_pipeline.producer_tail(acc_state)


class SwappedW4A16GroupedGemm(SwappedGroupedGemm):
    """``out[p, n] = chain(sum_k rows[p, k] deq(w)[n, k, e(p)])``: the bf16 swapped body (the chain is a bf16 class's chain)
    with the weight operand decoded from MXFP4 into TMEM in the kernel. Warp roles: the epilogue warpgroup(s), the MMA warp,
    the TMA warp, then the transform warpgroups."""

    def __init__(self, knobs: Knobs, chain: GroupedEpilogueBlock, k256: bool = False):
        super().__init__(knobs, chain)
        assert self.in_fmt == "bf16" and not self.operands.block_scaled, self.in_fmt
        if not is_w4a16_record(knobs) or (k256 and knobs.tile_n > K256_MAX_TOKEN_TILE):
            raise ValueError(f"not a W4A16 record (k256={k256}): {knobs}")
        self.k256 = k256
        assert self.weight_tile == W4A16_WEIGHT_TILE, (
            "the W4A16 swapped body takes the 128-row weight tile (one row per transform thread)",
            knobs,
        )
        self.transform_warp0 = self.tma_warp + 1
        self.threads = 32 * (self.transform_warp0 + TRANSFORM_WARPS)
        # the epilogue's split of the token tile: epi_wgs warpgroups x epi_subs subtiles of epi_cols columns
        self.epi_cols = self.token_tile // self.epi_wgs
        self.epi_subs = 1
        if self.epi_cols > W4A16_EPI_COLS:
            self.epi_subs = self.epi_cols // W4A16_EPI_COLS
            self.epi_cols = W4A16_EPI_COLS
        if self.epi_wgs * self.epi_subs * self.epi_cols != self.token_tile:
            raise ValueError(
                f"the token tile {self.token_tile} does not split into {self.epi_wgs} epilogue warpgroups' subtiles of "
                f"{W4A16_EPI_COLS} columns"
            )

    def takes_record(self, knobs: Knobs) -> bool:
        return is_w4a16_record(knobs)

    @cute.jit
    def __call__(
        self,
        rows: cute.Tensor,
        w4: cute.Tensor,
        sft: cute.Tensor,
        out: cute.Tensor,
        counts: cute.Tensor,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        """``rows (R, K, 1)`` bf16 the dense permuted rows, ``w4 (N, K / 2, E)`` uint8 the packed e2m1 weights, ``sft (N, K /
        128, E)`` uint32 their UE8M0 scales k-tile-major: word ``(n, t, e)`` holds row ``n``'s four scale bytes of elements
        ``128 t .. 128 t + 127`` (byte ``j`` the block ``4 t + j``), rows contiguous (:func:`..api_w4a16.scales_ktile_major`)."""
        assert not self.chain.operands
        ops = self.operands
        N = sft.shape[0]
        E = sft.shape[2]
        K = rows.shape[1]
        # the bf16 view of the weights sizes the plan (its dtype and K-major mode); never read
        w_view = cute.make_tensor(
            cute.recast_ptr(w4.iterator, dtype=cutlass.BFloat16),
            cute.make_layout((N, K, E), stride=(K, 1, N * K)),
        )
        body = "swapped_k256" if self.k256 else "swapped"
        tile_k_guess = 256 if self.k256 else 128
        st = ops.plan(plan_knobs_of(self.knobs), w_view, rows, ops.table_bytes, body)
        # the accumulator stages that fit beside the decoded A stages in the 512 TMEM columns (a wide token tile: fewer)
        st.num_acc_stage = min(
            st.num_acc_stage,
            (TMEM_COLS - W4A16_T_STAGES * tile_k_guess // 2) // self.token_tile,
        )
        assert st.num_acc_stage >= 1, (self.knobs, "TMEM columns")
        self.st = st
        self.block = ops.mainloop(body)
        self.lowering = self.block.lowering()
        tile_k = st.cta_tile_shape_mnk[2]
        assert tile_k == tile_k_guess, (
            tile_k,
            "the W4A16 stage is two (four: k256) swizzle atoms of K",
        )
        # 32-bit scale words per row and k-tile (four UE8M0 bytes each)
        self.sf_words = tile_k // W4A16_K_ALIGN
        assert st.mma_tiler[2] == self.block.k_block, (st.mma_tiler, self.block.k_block)
        assert (
            st.cta_tile_shape_mnk[0] == self.weight_tile
            and st.cta_tile_shape_mnk[1] == self.token_tile
        ), st.cta_tile_shape_mnk
        self.xch_layout = None
        tkb = tile_k // 2
        # the code box: (128 rows, tile_k / 2 bytes) in the 64-byte swizzle (16-byte chunks XOR the row's bits 1-2; the
        # 128-byte swizzle for the 128-byte rows of k256): a transform thread reads its row's chunks; row-major, eight
        # consecutive rows would hit two bank groups
        raw_sw = cute.make_swizzle(3 if tkb == 128 else 2, 4, 3)
        raw_one = cute.make_composed_layout(
            raw_sw, 0, cute.make_layout((W4A16_WEIGHT_TILE, tkb), stride=(tkb, 1))
        )
        atom_raw, tensor_raw = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            w4,
            raw_one,
            (W4A16_WEIGHT_TILE, tkb),
        )
        b_one = cute.select(
            st.b_smem_layout_staged,
            mode=list(range(cute.rank(st.b_smem_layout_staged) - 1)),
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(
            st.cluster_shape_mn, st.tiled_mma.thr_id
        )
        atom_tok, tensor_tok = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            rows,
            b_one,
            st.mma_tiler,
            st.tiled_mma,
            st.cluster_layout_vmnk.shape,
        )
        sw = self.sf_words
        atom_sf, tensor_sf = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            sft,
            cute.make_layout((W4A16_WEIGHT_TILE, sw), stride=(1, W4A16_WEIGHT_TILE)),
            (W4A16_WEIGHT_TILE, sw),
        )
        self.num_tma_load_bytes = (
            W4A16_WEIGHT_TILE * tkb
            + 4 * W4A16_WEIGHT_TILE * sw
            + cute.size_in_bytes(st.b_dtype, b_one)
        )
        # the decoded operand's ring in TMEM (W4A16_T_STAGES) and the raw stages in the shared memory
        self.num_t_stage = W4A16_T_STAGES
        # the plan's instruction with the A operand read from TMEM (the same kind::f16 shape, B from shared memory)
        self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
            st.a_dtype,
            st.b_dtype,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            ACC_DTYPE,
            tcgen05.CtaGroup.ONE,
            st.mma_tiler[:2],
            tcgen05.OperandSource.TMEM,
        )
        self.num_raw_stage = min(
            W4A16_RAW_STAGES_MAX,
            (
                cutlass.memory.get_smem_capacity_in_bytes()
                - ops.table_bytes
                - RAW_RING_RESERVE
            )
            // self.num_tma_load_bytes,
        )
        assert self.num_raw_stage >= 2, (
            self.knobs,
            "the raw ring does not fit the shared memory",
        )
        b_staged = sm100_utils.make_smem_layout_b(
            st.tiled_mma, st.mma_tiler, st.b_dtype, self.num_raw_stage
        )
        raw_staged = cute.make_composed_layout(
            raw_sw,
            0,
            cute.make_layout(
                (W4A16_WEIGHT_TILE, tkb, self.num_raw_stage),
                stride=(tkb, 1, W4A16_WEIGHT_TILE * tkb),
            ),
        )
        self.kernel_w4(
            self.tiled_mma,
            atom_raw,
            tensor_raw,
            atom_tok,
            tensor_tok,
            atom_sf,
            tensor_sf,
            out,
            counts,
            st.cluster_layout_vmnk,
            b_staged,
            raw_staged,
            st.epi_tile,
        ).launch(
            grid=(1, 1, max_active_clusters),
            block=[self.threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel_w4(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_raw: cute.CopyAtom,
        mRaw: cute.Tensor,
        tma_atom_tok: cute.CopyAtom,
        mTok_nkl: cute.Tensor,
        tma_atom_sf: cute.CopyAtom,
        mSFT: cute.Tensor,
        mOut: cute.Tensor,
        counts: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        b_smem_layout_staged: cute.ComposedLayout,
        raw_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
    ):
        st = self.st
        tn, wt = self.token_tile, self.weight_tile
        mma_warp, tma_warp = self.mma_warp, self.tma_warp
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == tma_warp:
            cpasync.prefetch_descriptor(tma_atom_raw)
            cpasync.prefetch_descriptor(tma_atom_tok)
            cpasync.prefetch_descriptor(tma_atom_sf)
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        tidx, _, _ = cute.arch.thread_idx()
        E = counts.shape[0]
        N = mSFT.shape[0]
        Tk = mOut.shape[0]

        smem = cutlass.memory.SmemAllocator()

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.num_raw_stage * 2
            ]
            t_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_t_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            group_off: cute.struct.MemRange[cutlass.Int32, MAX_E + 1]
            group_pre: cute.struct.MemRange[cutlass.Int32, MAX_E + 1]

        storage = smem.allocate(SharedStorage)
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_raw_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            enable_multicast_signaling=True,
            defer_sync=True,
        )
        ab_producer, ab_consumer = ab_pipeline.make_participants()
        t_pipeline = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.t_full_mbar_ptr.data_ptr(),
            num_stages=self.num_t_stage,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, W4A16_WEIGHT_TILE
            ),  # one warpgroup decodes a stage
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=st.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, len(self.epilogue_warps)
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        # the epilogue warps, the MMA warp and the transform warps retrieve the TMEM base
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=BAR_TMEM_ALLOC,
            num_threads=32 * (len(self.epilogue_warps) + 1 + TRANSFORM_WARPS),
        )
        epi_join = pipeline.NamedBarrier(
            barrier_id=BAR_EPI_JOIN, num_threads=32 * len(self.epilogue_warps)
        )
        tmem = cutlass.memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warps[0],
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        s_off = storage.group_off.get_tensor(cute.make_layout((MAX_E + 1,)))
        s_pre = storage.group_pre.get_tensor(cute.make_layout((MAX_E + 1,)))
        cute.arch.griddepcontrol_wait()
        pdl.trigger_early()
        if warp_idx == self.epilogue_warps[0]:
            build_group_tables(counts, E, tn, s_off, s_pre)
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sTok = smem.allocate_tensor(
            element_type=st.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        sRaw = smem.allocate_tensor(
            element_type=cutlass.Uint8,
            layout=raw_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=raw_smem_layout_staged.inner,
        )
        sw = self.sf_words
        sSF = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout(
                (W4A16_WEIGHT_TILE, sw, self.num_raw_stage),
                stride=(1, W4A16_WEIGHT_TILE, W4A16_WEIGHT_TILE * sw),
            ),
            byte_alignment=128,
        )
        gSF = cute.local_tile(
            mSFT, (wt, sw), (None, None, None)
        )  # (wt, sw, RestN, K / tile_k, E)
        tSsS, tSgS = cpasync.tma_partition(
            tma_atom_sf,
            0,
            cute.make_layout(1),
            cute.group_modes(sSF, 0, 2),
            cute.group_modes(gSF, 0, 2),
        )
        tile_k = st.cta_tile_shape_mnk[2]
        gRaw = cute.local_tile(
            mRaw, (wt, tile_k // 2), (None, None, None)
        )  # (wt, tile_k / 2, RestN, RestK, E)
        k_tile_cnt = cute.size(gRaw, mode=[3])
        tRsR, tRgR = cpasync.tma_partition(
            tma_atom_raw,
            0,
            cute.make_layout(1),
            cute.group_modes(sRaw, 0, 2),
            cute.group_modes(gRaw, 0, 2),
        )
        thr_mma = tiled_mma.get_slice(0)
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        tCrTok = tiled_mma.make_fragment_B(sTok)
        acc_shape = tiled_mma.partition_shape_C(st.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, st.num_acc_stage)
        )
        # the TMEM columns: the accumulator stages, then the decoded A stages (bf16 pairs: tile_k / 2 columns each). The A
        # fragment is made from its shape (a TMEM operand), not from a shared-memory layout.
        tCtA_fake = thr_mma.make_fragment_A(
            tiled_mma.partition_shape_A((W4A16_WEIGHT_TILE, tile_k, self.num_t_stage))
        )
        acc_cols = tcgen05.find_tmem_tensor_col_offset(tCtAcc_fake)
        a_cols = tcgen05.find_tmem_tensor_col_offset(tCtA_fake)
        tmem_cols = max(32, 1 << (acc_cols + a_cols - 1).bit_length())
        assert tmem_cols <= 512, (acc_cols, a_cols, "TMEM columns")
        pipeline_init_wait(cluster_shape_mn=(1, 1))
        cute.arch.barrier()  # the group tables are complete

        raster_m = self.knobs.raster_along == "m"
        if warp_idx == tma_warp:
            tile_sched = GroupScheduler.create(
                s_off, s_pre, counts, E, N, tn, wt, 1, raster_m, 0, 0
            )
            w4a16_producer_loop(
                st,
                k_tile_cnt,
                tile_sched,
                ab_producer,
                tma_atom_raw,
                tma_atom_tok,
                tRgR,
                tRsR,
                mTok_nkl,
                sTok,
                thr_mma,
                block_in_cluster_coord_vmnk[1],
                b_cta_layout,
                tma_atom_sf,
                tSgS,
                tSsS,
                self.num_raw_stage,
            )
        if warp_idx >= self.transform_warp0:
            tile_sched = GroupScheduler.create(
                s_off, s_pre, counts, E, N, tn, wt, 1, raster_m, 0, 0
            )
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(ACC_DTYPE)
            a_dst = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + acc_cols, dtype=cutlass.BFloat16),
                tCtA_fake.layout,
            )
            w4a16_transform_loop(
                k_tile_cnt,
                tile_sched,
                ab_pipeline,
                t_pipeline,
                self.num_raw_stage,
                self.num_t_stage,
                sRaw,
                a_dst,
                sSF,
                # the weight row = the TMEM lane: the warp's lane quadrant (warp % 4) and its lane
                (warp_idx % 4) * 32 + cute.arch.lane_idx(),
                (warp_idx - self.transform_warp0) // 4,
                tile_k,
            )
        if warp_idx == mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(ACC_DTYPE)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tCrA_mma = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + acc_cols, dtype=cutlass.BFloat16),
                tCtA_fake.layout,
            )
            tile_sched = GroupScheduler.create(
                s_off, s_pre, counts, E, N, tn, wt, 1, raster_m, 0, 0
            )
            w4a16_mma_loop(
                self.lowering,
                st.num_acc_stage,
                self.num_t_stage,
                k_tile_cnt,
                tile_sched,
                tiled_mma,
                ab_consumer,
                t_pipeline,
                acc_pipeline,
                tCrA_mma,
                tCrTok,
                tCtAcc_base,
            )
        if warp_idx < len(self.epilogue_warps):
            tmem.allocate(tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(ACC_DTYPE)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tile_sched = GroupScheduler.create(
                s_off, s_pre, counts, E, N, tn, wt, 1, raster_m, 0, 0
            )
            cute.arch.griddepcontrol_wait()  # the output rows were the predecessor chain's reads (the entry wait already covers them)
            swapped_epilogue_loop(
                st,
                self.chain,
                tidx % 128,
                tile_sched,
                tCtAcc_base,
                thr_mma,
                mOut,
                Tk,
                N,
                (wt, self.epi_cols)
                if cutlass.const_expr(self.epi_wgs > 1)
                else epi_tile,
                acc_pipeline,
                # warpgroup w takes the subtiles w, w + epi_wgs, ... (one subtile below the wide tiles)
                subtile=(
                    [tidx // 128 + self.epi_wgs * i for i in range(self.epi_subs)]
                    if cutlass.const_expr(self.epi_subs > 1)
                    else tidx // 128
                )
                if cutlass.const_expr(self.epi_wgs > 1)
                else None,
                split_pairs=True,
                ilp=W4A16_EPI_ILP,
            )
            tmem.relinquish_alloc_permit()
            epi_join.arrive_and_wait()
            tmem.free(tmem_ptr)


# ----------------------------------------------------------------------------- compile


def w4a16_kernel_name(
    cfg: Knobs, chain: GroupedEpilogueBlock, k256: bool = False
) -> str:
    from .compile import _swap_epi_wgs
    import dataclasses

    knobs = dataclasses.replace(cfg, grid_clusters=0, k_block=0)
    e = _swap_epi_wgs(chain, knobs.tile_n)
    return jit.sanitize_symbol_name(
        f"swapped_w4a16_{chain.describe()}_{knobs.describe()}"
        + "_tmem"
        + ("_k256" if k256 else "")
        + ("" if _HAS_DIRECT_FP4_TO_BF16_CVT else "_cvtf16")
        + (f"_e{e}" if e > 1 else "")
    )


def compile_swapped_w4a16_fn(
    cfg: Knobs, chain: GroupedEpilogueBlock, k256: bool = False
) -> Callable[[], Any]:
    """``kernel(rows3, w4, sft, out2, counts, grid)``."""

    def compile_fn(**compile_options):
        from .compile import GRID_PLACEHOLDER, _fakes

        f = _fakes(chain)
        sym_n = cute.sym_int(32, divisibility=8)
        sym_e = cute.sym_int(32)
        kmul = 2 if k256 else 1  # k256: K a multiple of 256
        sym_kt = cute.sym_int(32, divisibility=kmul)
        sym_kb = cute.sym_int(32, divisibility=kmul * W4A16_K_ALIGN // 2)
        w4 = cute.runtime.make_fake_tensor(
            cutlass.Uint8,
            (sym_n, sym_kb, sym_e),
            (cute.sym_int64(divisibility=16), 1, cute.sym_int64(divisibility=16)),
            assumed_align=16,
        )
        sft = cute.runtime.make_fake_tensor(
            cutlass.Uint32,
            (sym_n, sym_kt, sym_e),
            (1, cute.sym_int64(divisibility=4), cute.sym_int64(divisibility=4)),
            assumed_align=16,
        )
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        body = SwappedW4A16GroupedGemm(cfg, chain, k256)
        return cute.compile(
            body,
            f["rows"],
            w4,
            sft,
            f["out"],
            f["counts"],
            GRID_PLACEHOLDER,
            stream_fake,
            options="--enable-tvm-ffi",
            **compile_options,
        )

    return compile_fn


@functools.cache
def get_compiled_swapped_w4a16(cfg: Knobs, chain, k256: bool = False) -> Any:
    """``kernel(rows3, w4, sft, out2, counts, grid)``: the W4A16 swapped body for a W4A16 record (:func:`is_w4a16_record`;
    ``k256``: the 256-element k-step, K a multiple of 256; module ``batch_invariant_moe``)."""
    from .compile import MODULE, as_chain

    chain = as_chain(chain, "bf16")
    if not is_w4a16_record(cfg):
        raise ValueError(f"not a W4A16 record: {cfg}")
    return jit.build_and_load(
        MODULE,
        w4a16_kernel_name(cfg, chain, k256),
        compile_swapped_w4a16_fn(cfg, chain, k256),
    )
