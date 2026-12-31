# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL kernels of the SM90 (Hopper) multi-head latent MoE backend.

K1 (``Sm90UpSwigluKernel``): persistent, warp-specialised grouped GEMM over the expert-sorted rows with the clamped SwiGLU
epilogue. One work unit is a ``bm=128``-row block of one expert. Producer warps gather the block's A rows once (kept in SMEM
for all its N tiles, double buffered across blocks) and stream the expert's W13 tiles; two consumer warpgroups take
alternate ``bn``-wide N tiles (ping-pong): a named-barrier turn order lets one warpgroup's SwiGLU epilogue run while the
other's wgmma mainloop occupies the tensor cores. Gate/up are interleaved per accumulator column pair (column ``2q`` gate,
``2q+1`` up of one thread) and the h columns are assigned so that each thread owns ``h_vec`` consecutive h columns per row
(``sm90_w13_column_order``): h is written straight from registers, no SMEM staging. Optional 2-CTA clusters multicast the
weight tiles to two M-blocks of the same expert.

K2 (``Sm90DownKernel``): persistent grouped GEMM ``y = h @ W_down`` (fp32 accumulation, y bf16 rounded once), TMA
producer warp + two cooperative consumer warpgroups (64 rows each). The W_down rows are permuted (``sm90_w2_row_order``) so
that each thread owns 8 consecutive y columns: y leaves the registers as 16-byte stores.

Fused (``Sm90FusedMlpKernel``): both GEMMs per ``bm``-row block (``bm`` in ``{64, 128}``) with h kept on chip (see the class).

All kernels are deterministic: every output element is produced by one CTA with a fixed K order.
"""

from enum import Enum

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

_SMEM_ALLOCATOR = getattr(
    getattr(cutlass, "memory", None), "SmemAllocator", utils.SmemAllocator
)
_SMEM_BYTES = getattr(
    getattr(cutlass, "memory", None),
    "get_smem_capacity_in_bytes",
    utils.get_smem_capacity_in_bytes,
)("sm_90")
_K_MAJOR = cute.nvgpu.OperandMajorMode.K


class MathWgSchedule(Enum):
    """Warpgroup GEMM schedule for SM90 FC1 kernels."""

    PINGPONG = 0
    COOP = 1


@dsl_user_op
def _tanh_approx(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """Round two fp32 to bf16 (RN) and pack them, ``lo`` in the low half (lower address)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_cs_32b(addr, word0, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(word0).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_64b(addr, word0, word1, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(word0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(word1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _swiglu(gate, up, limit, half_alpha):
    """Clamped SwiGLU of one fp32 (gate, up) pair with tanh.approx."""
    clamped_gate = cute.arch.fmin(gate, limit)
    clamped_up = cute.arch.fmin(cute.arch.fmax(up, -limit), limit)
    half_gate = cutlass.Float32(0.5) * clamped_gate
    tanh_val = _tanh_approx(half_alpha * clamped_gate)
    return (half_gate * tanh_val + half_gate) * (clamped_up + cutlass.Float32(1.0))


@dsl_user_op
def _smem_u32(ptr, *, loc=None, ip=None):
    return cutlass.Int32(llvm.ptrtoint(T.i32(), ptr.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _dsmem_st_async_i32(
    dst_local_u32, mbar_local_u32, val_i32, peer_rank, *, loc=None, ip=None
):
    """Map local SMEM pointers to peer CTA in cluster and issue st.async completing 4 tx bytes."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(dst_local_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar_local_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val_i32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(peer_rank).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        ".reg .b32 dst_r, mbar_r;\n"
        "mapa.shared::cluster.u32 dst_r, $0, $3;\n"
        "mapa.shared::cluster.u32 mbar_r, $1, $3;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [dst_r], $2, [mbar_r];\n"
        "}",
        "r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _dsmem_mbar_arrive(mbar_local_u32, peer_rank, *, loc=None, ip=None):
    """Signal peer CTA's mbarrier in cluster via mapa.shared::cluster + mbarrier.arrive."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(mbar_local_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(peer_rank).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        ".reg .b32 mbar_r;\n"
        "mapa.shared::cluster.u32 mbar_r, $0, $1;\n"
        "mbarrier.arrive.shared::cluster.b64 _, [mbar_r];\n"
        "}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_128b(addr, vals, *, loc=None, ip=None):
    """16-byte streaming (evict-first) global store of four 32-bit words."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Int32(v).ir_value(loc=loc, ip=ip) for v in vals],
        "st.global.cs.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _store_cs_128b(y_base, off, acc, base):
    words = [_pack_bf16x2(acc[base + 4 * j], acc[base + 4 * j + 1]) for j in range(4)]
    _st_global_cs_128b(y_base + off * 2, words)


def _rmem_to_gmem_fc1_vec(
    h_base, elem_off, row_grp, col_blk, h_words, inter: int, h_vec: int
):
    addr = h_base + (elem_off + (8 * row_grp * inter + 4 * h_vec * col_blk)) * 2
    if h_vec == 2:
        _st_global_cs_32b(addr, h_words[0])
    else:
        _st_global_cs_64b(addr, h_words[0], h_words[1])


@cute.jit
def _run_swiglu_epilogue(
    acc_tile,
    h_base,
    elem_off,
    limit,
    half_alpha,
    h_words,
    bn: cutlass.Constexpr,
    inter: cutlass.Constexpr,
    h_vec: cutlass.Constexpr,
):
    num_col_blks = bn // (8 * h_vec)
    for row_grp in cutlass.range_constexpr(2):
        for col_blk in cutlass.range_constexpr(num_col_blks):
            for word_idx in cutlass.range_constexpr(h_vec >> 1):
                pair_vals = [None, None]
                for elem_idx in cutlass.range_constexpr(2):
                    acc_idx = 2 * row_grp + 4 * (
                        h_vec * col_blk + 2 * word_idx + elem_idx
                    )
                    pair_vals[elem_idx] = _swiglu(
                        acc_tile[acc_idx], acc_tile[acc_idx + 1], limit, half_alpha
                    )
                h_words[word_idx] = _pack_bf16x2(pair_vals[0], pair_vals[1])
            _rmem_to_gmem_fc1_vec(
                h_base, elem_off, row_grp, col_blk, h_words, inter, h_vec
            )


def _split_work_idx(work_idx, num_n_tiles: int):
    if cutlass.const_expr(num_n_tiles == 1):
        return work_idx, cutlass.Int32(0)
    if cutlass.const_expr((num_n_tiles & (num_n_tiles - 1)) == 0):
        shift = num_n_tiles.bit_length() - 1
        return work_idx >> shift, work_idx & (num_n_tiles - 1)
    return work_idx // num_n_tiles, work_idx % num_n_tiles


def _k_major_smem_layout(rows: int, bk: int, stages: int):
    """Staged K-major bf16 SMEM layout (rows, bk, stages) with the widest swizzle for bk."""
    return sm90_utils.make_smem_layout_a(
        utils.LayoutEnum.ROW_MAJOR, (rows, 64, bk), cutlass.BFloat16, stages
    )


class Sm90UpSwigluKernel:
    """Persistent zero-spill SM90 FC1 + clamped SwiGLU kernel (PINGPONG or COOP)."""

    def __init__(
        self,
        dim: int,
        n2: int,
        *,
        bn: int = 128,
        bk: int = 64,
        cluster_m: int = 1,
        alpha: float = 1.702,
        limit: float = 7.0,
        b_stages: int = 0,
        gather_a: bool = True,
        h_vec: int = 4,
        wg_sched: MathWgSchedule = MathWgSchedule.PINGPONG,
    ):
        self.bm, self.bn, self.bk = 128, bn, bk
        self.gather_a = bool(gather_a)
        self.gather_threads = 64
        self.threads = 384
        if cluster_m not in (1, 2):
            raise ValueError(f"cluster_m must be 1 or 2, got {cluster_m}")
        if (
            dim <= 0
            or n2 <= 0
            or h_vec not in (2, 4)
            or dim % bk
            or n2 % bn
            or bn % (8 * h_vec)
        ):
            raise ValueError(
                f"unsupported K1 shape dim={dim} n2={n2} bn={bn} h_vec={h_vec}"
            )
        if wg_sched == MathWgSchedule.PINGPONG and n2 % (2 * bn):
            raise ValueError(
                f"PINGPONG requires n2 divisible by 2*bn, got n2={n2} bn={bn}"
            )
        self.dim, self.n2, self.inter = dim, n2, n2 // 2
        self.h_vec = h_vec
        self.num_k_blks = dim // bk
        self.num_n_tiles = n2 // bn
        self.cluster_m = cluster_m
        self.alpha, self.limit = float(alpha), float(limit)
        self.wg_sched = wg_sched

        a_block_bytes = self.bm * dim * 2
        stage_bytes = bn * bk * 2
        budget = _SMEM_BYTES - 2048
        self.a_bufs = 2 if 2 * a_block_bytes + 3 * stage_bytes <= budget else 1
        max_stages = (budget - self.a_bufs * a_block_bytes) // stage_bytes
        self.b_stages = min(max_stages, 6) if b_stages == 0 else b_stages
        if self.b_stages < 2 or self.b_stages > max_stages:
            raise ValueError(
                f"K1 SMEM budget: a_bufs={self.a_bufs} b_stages={self.b_stages} max={max_stages}"
            )

    @cute.jit
    def _run_tma_producer(
        self,
        tma_atom_a: cute.CopyAtom,
        tma_tensor_a: cute.Tensor,
        sA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        tma_tensor_b: cute.Tensor,
        sB: cute.Tensor,
        mBlkExpert: cute.Tensor,
        a_pipe,
        b_pipe,
        cta_rank,
        cluster_idx,
        num_clusters,
        num_tiles,
    ):
        cluster_m = self.cluster_m
        tAsA, tAgA = sA, tma_tensor_a
        if cutlass.const_expr(not self.gather_a):
            gA = cute.local_tile(tma_tensor_a, (self.bm, self.bk), (None, None))
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 2),
                cute.group_modes(gA, 0, 2),
            )
        gB = cute.local_tile(tma_tensor_b, (self.bn, self.bk), (None, None, None))
        b_cta_layout = cute.make_layout(cluster_m)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            cta_rank,
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )
        tBsB_peer, tBgB_peer = tBsB, tBgB
        if cutlass.const_expr(cluster_m == 2):
            tBsB_peer, tBgB_peer = cpasync.tma_partition(
                tma_atom_b,
                1 - cta_rank,
                b_cta_layout,
                cute.group_modes(sB, 0, 2),
                cute.group_modes(gB, 0, 2),
            )
        a_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.a_bufs
        )
        b_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.b_stages
        )
        self_mask = cutlass.Int16(1) << cta_rank
        pair_idx = cluster_idx
        while pair_idx * cluster_m < num_tiles:
            tile_idx = pair_idx * cluster_m + cta_rank
            if tile_idx >= num_tiles:
                tile_idx = pair_idx * cluster_m
            expert_id = mBlkExpert[tile_idx]
            use_mcast = cutlass.Boolean(False)
            if cutlass.const_expr(cluster_m == 2):
                peer_tile = (pair_idx << 1) + 1
                if peer_tile < num_tiles:
                    use_mcast = mBlkExpert[pair_idx << 1] == mBlkExpert[peer_tile]
            if cutlass.const_expr(not self.gather_a):
                a_pipe.producer_acquire(a_state)
                a_slot = a_state.index * self.num_k_blks
                for k_blk in cutlass.range_constexpr(self.num_k_blks):
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, tile_idx, k_blk)],
                        tAsA[(None, a_slot + k_blk)],
                        tma_bar_ptr=a_pipe.producer_get_barrier(a_state),
                    )
                a_pipe.producer_commit(a_state)
                a_state.advance()
            for n_tile in cutlass.range(self.num_n_tiles, unroll=1):
                for k_blk in cutlass.range(self.num_k_blks, unroll=1):
                    b_pipe.producer_acquire(b_state)
                    tma_mbar = b_pipe.producer_get_barrier(b_state)
                    if cutlass.const_expr(cluster_m == 1):
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, n_tile, k_blk, expert_id)],
                            tBsB[(None, b_state.index)],
                            tma_bar_ptr=tma_mbar,
                        )
                    else:
                        if use_mcast:
                            cute.copy(
                                tma_atom_b,
                                tBgB[(None, n_tile, k_blk, expert_id)],
                                tBsB[(None, b_state.index)],
                                tma_bar_ptr=tma_mbar,
                                mcast_mask=cutlass.Int16(3),
                            )
                        else:
                            cute.copy(
                                tma_atom_b,
                                tBgB[(None, n_tile, k_blk, expert_id)],
                                tBsB[(None, b_state.index)],
                                tma_bar_ptr=tma_mbar,
                                mcast_mask=self_mask,
                            )
                            cute.copy(
                                tma_atom_b,
                                tBgB_peer[(None, n_tile, k_blk, expert_id)],
                                tBsB_peer[(None, b_state.index)],
                                tma_bar_ptr=tma_mbar,
                                mcast_mask=self_mask,
                            )
                    b_pipe.producer_commit(b_state)
                    b_state.advance()
            pair_idx += num_clusters
        if cutlass.const_expr(not self.gather_a):
            a_pipe.producer_tail(a_state)
        b_pipe.producer_tail(b_state)

    @cute.jit
    def _run_gmem_to_smem_gather(
        self,
        mA: cute.Tensor,
        mSrc: cute.Tensor,
        sA: cute.Tensor,
        a_pipe,
        tidx,
        cta_rank,
        cluster_idx,
        num_clusters,
        num_tiles,
    ):
        cluster_m = self.cluster_m
        gather_tid = tidx - 32
        g_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            cutlass.BFloat16,
            num_bits_per_copy=128,
        )
        g_copy = cute.make_tiled_copy_tv(
            g_atom,
            cute.make_layout((8, 8), stride=(8, 1)),
            cute.make_layout((1, 8), stride=(8, 1)),
        )
        tGsA = g_copy.get_slice(gather_tid).partition_D(sA)
        g_row = gather_tid >> 3
        g_col = (gather_tid & 7) << 3
        a_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.a_bufs
        )
        pair_idx = cluster_idx
        while pair_idx * cluster_m < num_tiles:
            tile_idx = pair_idx * cluster_m + cta_rank
            if tile_idx >= num_tiles:
                tile_idx = pair_idx * cluster_m
            a_pipe.producer_acquire(a_state)
            a_slot = a_state.index * self.num_k_blks
            for row_grp in cutlass.range_constexpr(8):
                src_row = cutlass.max(mSrc[tile_idx * self.bm + g_row + 8 * row_grp], 0)
                for k_blk in cutlass.range_constexpr(self.num_k_blks):
                    gmem_off = cute.assume(
                        cutlass.Int64(src_row) * self.dim
                        + cutlass.Int64(g_col + k_blk * self.bk),
                        divby=8,
                    )
                    src_view = cute.make_tensor(
                        mA.iterator + gmem_off, cute.make_layout((8,))
                    )
                    cute.copy(
                        g_atom, src_view, tGsA[(None, row_grp, 0, a_slot + k_blk)]
                    )
            # Skip gathering rows 64..127 when fully padded; consumer epilogue skips writing them.
            if mSrc[tile_idx * self.bm + 64] >= 0:
                for row_grp in cutlass.range_constexpr(8, 16):
                    src_row = cutlass.max(
                        mSrc[tile_idx * self.bm + g_row + 8 * row_grp], 0
                    )
                    for k_blk in cutlass.range_constexpr(self.num_k_blks):
                        gmem_off = cute.assume(
                            cutlass.Int64(src_row) * self.dim
                            + cutlass.Int64(g_col + k_blk * self.bk),
                            divby=8,
                        )
                        src_view = cute.make_tensor(
                            mA.iterator + gmem_off, cute.make_layout((8,))
                        )
                        cute.copy(
                            g_atom, src_view, tGsA[(None, row_grp, 0, a_slot + k_blk)]
                        )
            a_pipe.producer_commit(a_state)
            a_state.advance()
            pair_idx += num_clusters
        a_pipe.producer_tail(a_state)

    @cute.jit
    def _run_pingpong_consumer(
        self,
        mSrc: cute.Tensor,
        mC: cute.Tensor,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_pipe,
        b_pipe,
        tidx,
        warp_idx,
        wg_idx,
        cta_rank,
        cluster_idx,
        num_clusters,
        num_tiles,
    ):
        cluster_m = self.cluster_m
        math_wg = wg_idx - 1
        lane = tidx & 31
        warp_in_wg = warp_idx & 3
        quad_lane = lane & 3
        thr_mma = tiled_mma.get_slice(tidx & 127)
        sA_lo = cute.local_tile(sA, (64, self.bk), (None, None, None))[
            (None, None, 0, 0, None)
        ]
        sA_hi = cute.local_tile(sA, (64, self.bk), (None, None, None))[
            (None, None, 1, 0, None)
        ]
        tCrA_lo = tiled_mma.make_fragment_A(thr_mma.partition_A(sA_lo))
        tCrA_hi = tiled_mma.make_fragment_A(thr_mma.partition_A(sA_hi))
        tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB))
        acc_lo = thr_mma.make_fragment_C(thr_mma.partition_shape_C((64, self.bn)))
        acc_hi = thr_mma.make_fragment_C(thr_mma.partition_shape_C((64, self.bn)))

        a_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.a_bufs
        )
        init_idx = self.num_k_blks % self.b_stages
        init_phase = (self.num_k_blks // self.b_stages) & 1
        b_read = pipeline.PipelineState(
            self.b_stages,
            math_wg * self.num_k_blks,
            math_wg * init_idx,
            math_wg * init_phase,
        )
        b_rel = pipeline.PipelineState(
            self.b_stages,
            math_wg * self.num_k_blks,
            math_wg * init_idx,
            math_wg * init_phase,
        )

        pair_idx = cluster_idx
        if math_wg == 1:
            if pair_idx * cluster_m < num_tiles:
                cute.arch.barrier_arrive(barrier_id=1, number_of_threads=256)

        h_base = mC.iterator.toint()
        limit = cutlass.Float32(self.limit)
        half_alpha = cutlass.Float32(0.5 * self.alpha)
        num_n_pairs = self.num_n_tiles >> 1
        h_cols = self.bn >> 1
        h_words = cute.make_rmem_tensor((self.h_vec >> 1,), cutlass.Int32)
        row_in = (warp_in_wg << 4) + (lane >> 2)

        while pair_idx * cluster_m < num_tiles:
            tile_idx = pair_idx * cluster_m + cta_rank
            valid = tile_idx < num_tiles
            has_hi = valid
            if valid:
                has_hi = mSrc[tile_idx * self.bm + 64] >= 0
            more_tiles = cutlass.Int32(0)
            if (pair_idx + num_clusters) * cluster_m < num_tiles:
                more_tiles = cutlass.Int32(1)

            a_pipe.consumer_wait(a_state)
            if cutlass.const_expr(self.gather_a):
                cute.arch.fence_proxy("async.shared", space="cta")
            a_slot = a_state.index * self.num_k_blks

            for n_pair in cutlass.range(num_n_pairs, unroll=1):
                n_tile = (n_pair << 1) + math_wg
                cute.arch.barrier(barrier_id=1 + math_wg, number_of_threads=256)
                warpgroup.fence()
                # Peel k_blk=0 with branch-free m-outer WGMMA to keep descriptor count low.
                b_pipe.consumer_wait(b_read)
                for k_step in cutlass.range_constexpr(self.bk // 16):
                    if cutlass.const_expr(k_step == 0):
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                    cute.gemm(
                        tiled_mma,
                        acc_lo,
                        tCrA_lo[(None, None, k_step, a_slot)],
                        tCrB[(None, None, k_step, b_read.index)],
                        acc_lo,
                    )
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                for k_step in cutlass.range_constexpr(self.bk // 16):
                    if cutlass.const_expr(k_step == 0):
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                    cute.gemm(
                        tiled_mma,
                        acc_hi,
                        tCrA_hi[(None, None, k_step, a_slot)],
                        tCrB[(None, None, k_step, b_read.index)],
                        acc_hi,
                    )
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                b_read.advance()

                for k_blk in cutlass.range(1, self.num_k_blks, unroll=1):
                    b_pipe.consumer_wait(b_read)
                    for k_step in cutlass.range_constexpr(self.bk // 16):
                        cute.gemm(
                            tiled_mma,
                            acc_lo,
                            tCrA_lo[(None, None, k_step, a_slot + k_blk)],
                            tCrB[(None, None, k_step, b_read.index)],
                            acc_lo,
                        )
                    for k_step in cutlass.range_constexpr(self.bk // 16):
                        cute.gemm(
                            tiled_mma,
                            acc_hi,
                            tCrA_hi[(None, None, k_step, a_slot + k_blk)],
                            tCrB[(None, None, k_step, b_read.index)],
                            acc_hi,
                        )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    b_pipe.consumer_release(b_rel)
                    b_rel.advance()
                    b_read.advance()

                do_arrive = cutlass.Int32(1)
                if math_wg == 1:
                    if n_pair == num_n_pairs - 1:
                        if more_tiles == 0:
                            do_arrive = cutlass.Int32(0)
                if do_arrive == 1:
                    cute.arch.barrier_arrive(
                        barrier_id=2 - math_wg, number_of_threads=256
                    )
                warpgroup.wait_group(0)
                b_pipe.consumer_release(b_rel)
                b_rel.advance()

                # Early release of sA before the final SwiGLU/store overlaps the next block load.
                if n_pair == num_n_pairs - 1:
                    a_pipe.consumer_release(a_state)

                for _step in cutlass.range_constexpr(self.num_k_blks):
                    b_read.advance()
                    b_rel.advance()

                if valid:
                    elem_off = cutlass.Int64(
                        tile_idx * self.bm + row_in
                    ) * self.inter + (n_tile * h_cols + self.h_vec * quad_lane)
                    _run_swiglu_epilogue(
                        acc_lo,
                        h_base,
                        elem_off,
                        limit,
                        half_alpha,
                        h_words,
                        self.bn,
                        self.inter,
                        self.h_vec,
                    )
                    if has_hi:
                        _run_swiglu_epilogue(
                            acc_hi,
                            h_base,
                            elem_off + 64 * self.inter,
                            limit,
                            half_alpha,
                            h_words,
                            self.bn,
                            self.inter,
                            self.h_vec,
                        )

            a_state.advance()
            pair_idx += num_clusters

    @cute.jit
    def _run_coop_consumer(
        self,
        mSrc: cute.Tensor,
        mC: cute.Tensor,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_pipe,
        b_pipe,
        tidx,
        warp_idx,
        wg_idx,
        cta_rank,
        cluster_idx,
        num_clusters,
        num_tiles,
    ):
        cluster_m = self.cluster_m
        math_wg = wg_idx - 1
        lane = tidx & 31
        warp_in_wg = warp_idx & 3
        quad_lane = lane & 3
        thr_mma = tiled_mma.get_slice(tidx & 127)
        sA_wg = cute.local_tile(sA, (64, self.bk), (None, None, None))[
            (None, None, math_wg, 0, None)
        ]
        tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA_wg))
        tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB))
        acc = thr_mma.make_fragment_C(thr_mma.partition_shape_C((64, self.bn)))
        a_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.a_bufs
        )
        b_read = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.b_stages
        )
        b_rel = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.b_stages
        )

        h_base = mC.iterator.toint()
        limit = cutlass.Float32(self.limit)
        half_alpha = cutlass.Float32(0.5 * self.alpha)
        h_cols = self.bn >> 1
        h_words = cute.make_rmem_tensor((self.h_vec >> 1,), cutlass.Int32)
        row_in = (math_wg << 6) + (warp_in_wg << 4) + (lane >> 2)

        pair_idx = cluster_idx
        while pair_idx * cluster_m < num_tiles:
            tile_idx = pair_idx * cluster_m + cta_rank
            valid = tile_idx < num_tiles
            wg_active = valid
            if math_wg == 1:
                if valid:
                    wg_active = mSrc[tile_idx * self.bm + 64] >= 0

            a_pipe.consumer_wait(a_state)
            if cutlass.const_expr(self.gather_a):
                cute.arch.fence_proxy("async.shared", space="cta")
            a_slot = a_state.index * self.num_k_blks
            for n_tile in cutlass.range(self.num_n_tiles, unroll=1):
                if wg_active:
                    warpgroup.fence()
                b_pipe.consumer_wait(b_read)
                if wg_active:
                    for k_step in cutlass.range_constexpr(self.bk // 16):
                        if cutlass.const_expr(k_step == 0):
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tCrA[(None, None, k_step, a_slot)],
                            tCrB[(None, None, k_step, b_read.index)],
                            acc,
                        )
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                    warpgroup.commit_group()
                b_read.advance()
                for k_blk in cutlass.range(1, self.num_k_blks, unroll=1):
                    b_pipe.consumer_wait(b_read)
                    if wg_active:
                        for k_step in cutlass.range_constexpr(self.bk // 16):
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrA[(None, None, k_step, a_slot + k_blk)],
                                tCrB[(None, None, k_step, b_read.index)],
                                acc,
                            )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                    b_pipe.consumer_release(b_rel)
                    b_rel.advance()
                    b_read.advance()
                if wg_active:
                    warpgroup.wait_group(0)
                b_pipe.consumer_release(b_rel)
                b_rel.advance()
                if n_tile == self.num_n_tiles - 1:
                    a_pipe.consumer_release(a_state)
                if wg_active:
                    elem_off = cutlass.Int64(
                        tile_idx * self.bm + row_in
                    ) * self.inter + (n_tile * h_cols + self.h_vec * quad_lane)
                    _run_swiglu_epilogue(
                        acc,
                        h_base,
                        elem_off,
                        limit,
                        half_alpha,
                        h_words,
                        self.bn,
                        self.inter,
                        self.h_vec,
                    )

            a_state.advance()
            pair_idx += num_clusters

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        h_ptr: cute.Pointer,
        blk_e_ptr: cute.Pointer,
        nvb_ptr: cute.Pointer,
        src_ptr: cute.Pointer,
        m_max: cutlass.Int32,
        groups: cutlass.Int32,
        a_rows: cutlass.Int32,
        num_ctas: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        mA = cute.make_tensor(
            a_ptr, cute.make_layout((a_rows, self.dim), stride=(self.dim, 1))
        )
        mSrc = cute.make_tensor(src_ptr, cute.make_layout((m_max,)))
        mB = cute.make_tensor(
            w_ptr,
            cute.make_layout(
                (self.n2, self.dim, groups), stride=(self.dim, 1, self.n2 * self.dim)
            ),
        )
        mC = cute.make_tensor(
            h_ptr, cute.make_layout((m_max, self.inter), stride=(self.inter, 1))
        )
        mBlkExpert = cute.make_tensor(blk_e_ptr, cute.make_layout((m_max >> 7,)))
        mNumBlocks = cute.make_tensor(nvb_ptr, cute.make_layout((1,)))

        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _K_MAJOR,
            _K_MAJOR,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(64, self.bn),
        )
        a_smem_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR,
            (self.bm, self.bn, self.bk),
            cutlass.BFloat16,
            self.a_bufs * self.num_k_blks,
        )
        b_smem_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR,
            (self.bm, self.bn, self.bk),
            cutlass.BFloat16,
            self.b_stages,
        )
        tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mA,
            cute.slice_(a_smem_layout, (None, None, 0)),
            (self.bm, self.bk),
        )
        b_op = (
            cpasync.CopyBulkTensorTileG2SOp()
            if self.cluster_m == 1
            else cpasync.CopyBulkTensorTileG2SMulticastOp()
        )
        tma_atom_b, tma_tensor_b = cpasync.make_tiled_tma_atom(
            b_op,
            mB,
            cute.slice_(b_smem_layout, (None, None, 0)),
            (self.bn, self.bk),
            num_multicast=self.cluster_m,
        )

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_bufs * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_smem_layout)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_smem_layout)], 1024
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            mA,
            mSrc,
            tma_atom_b,
            tma_tensor_b,
            mC,
            mBlkExpert,
            mNumBlocks,
            tiled_mma,
            a_smem_layout,
            b_smem_layout,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[self.cluster_m, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        tma_tensor_a: cute.Tensor,
        mA: cute.Tensor,
        mSrc: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        tma_tensor_b: cute.Tensor,
        mC: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
    ):
        cluster_m = self.cluster_m
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = warp_idx >> 2
        if warp_idx == 0:
            if cutlass.const_expr(not self.gather_a):
                cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_id, _, _ = cute.arch.block_idx()
        grid_ctas, _, _ = cute.arch.grid_dim()
        cluster_idx = cta_id >> 1 if cutlass.const_expr(cluster_m == 2) else cta_id
        num_clusters = (
            grid_ctas >> 1 if cutlass.const_expr(cluster_m == 2) else grid_ctas
        )

        storage = _SMEM_ALLOCATOR().allocate(self.shared_storage)
        if cutlass.const_expr(self.gather_a):
            a_pipe = pipeline.PipelineCpAsync.create(
                barrier_storage=storage.a_mbar.data_ptr(),
                num_stages=self.a_bufs,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, self.gather_threads
                ),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 256),
                defer_sync=True,
            )
        else:
            a_pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.a_mbar.data_ptr(),
                num_stages=self.a_bufs,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=self.bm * self.dim * 2,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
        b_cons = (
            4 * cluster_m if self.wg_sched == MathWgSchedule.PINGPONG else 8 * cluster_m
        )
        b_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=self.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, b_cons),
            tx_count=self.bn * self.bk * 2,
            cta_layout_vmnk=cute.make_layout((1, cluster_m, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(cluster_m, 1), is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        pipeline_init_wait(cluster_shape_mn=(cluster_m, 1))
        num_tiles = mNumBlocks[0]

        if wg_idx == 0:
            cute.arch.setmaxregister_decrease(40)
            if warp_idx == 0:
                self._run_tma_producer(
                    tma_atom_a,
                    tma_tensor_a,
                    sA,
                    tma_atom_b,
                    tma_tensor_b,
                    sB,
                    mBlkExpert,
                    a_pipe,
                    b_pipe,
                    cta_rank,
                    cluster_idx,
                    num_clusters,
                    num_tiles,
                )
            if cutlass.const_expr(self.gather_a):
                if (warp_idx == 1) | (warp_idx == 2):
                    self._run_gmem_to_smem_gather(
                        mA,
                        mSrc,
                        sA,
                        a_pipe,
                        tidx,
                        cta_rank,
                        cluster_idx,
                        num_clusters,
                        num_tiles,
                    )
        if wg_idx > 0:
            cute.arch.setmaxregister_increase(232)
            if cutlass.const_expr(self.wg_sched == MathWgSchedule.PINGPONG):
                self._run_pingpong_consumer(
                    mSrc,
                    mC,
                    sA,
                    sB,
                    tiled_mma,
                    a_pipe,
                    b_pipe,
                    tidx,
                    warp_idx,
                    wg_idx,
                    cta_rank,
                    cluster_idx,
                    num_clusters,
                    num_tiles,
                )
            else:
                self._run_coop_consumer(
                    mSrc,
                    mC,
                    sA,
                    sB,
                    tiled_mma,
                    a_pipe,
                    b_pipe,
                    tidx,
                    warp_idx,
                    wg_idx,
                    cta_rank,
                    cluster_idx,
                    num_clusters,
                    num_tiles,
                )

        if cutlass.const_expr(cluster_m > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()


class Sm90DownKernel:
    """Persistent SM90 FC2 kernel with (tile_pair, n_idx) W2 multicast, streaming stores, and skip_pad."""

    def __init__(
        self,
        dim: int,
        inter: int,
        *,
        bk: int = 64,
        cluster_m: int = 1,
        stages: int = 0,
        skip_pad: bool = True,
    ):
        self.bm, self.bk = 128, bk
        self.bn = min(dim, 256)
        self.threads = 384
        if cluster_m not in (1, 2):
            raise ValueError(f"cluster_m must be 1 or 2, got {cluster_m}")
        if dim <= 0 or inter <= 0 or dim % self.bn or inter % bk or self.bn % 32:
            raise ValueError(f"unsupported K2 shape dim={dim} inter={inter}")
        self.dim, self.inter = dim, inter
        self.num_n_tiles = dim // self.bn
        self.num_k_tiles = inter // bk
        self.cluster_m = cluster_m
        self.skip_pad = bool(skip_pad)
        stage_bytes = (self.bm + self.bn) * bk * 2
        max_stages = (_SMEM_BYTES - 2048) // stage_bytes
        self.stages = min(max_stages, 4) if stages == 0 else stages
        if self.stages < 2 or self.stages > max_stages:
            raise ValueError(f"K2 SMEM budget: stages={self.stages} max={max_stages}")

    @cute.jit
    def _run_tma_producer(
        self,
        tma_atom_a: cute.CopyAtom,
        tma_tensor_a: cute.Tensor,
        sA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        tma_tensor_b: cute.Tensor,
        sB: cute.Tensor,
        mBlkExpert: cute.Tensor,
        ab_pipe,
        cta_rank,
        cluster_idx,
        num_clusters,
        num_tiles,
        num_work,
    ):
        cluster_m = self.cluster_m
        gA = cute.local_tile(tma_tensor_a, (self.bm, self.bk), (None, None))
        gB = cute.local_tile(tma_tensor_b, (self.bn, self.bk), (None, None, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        b_cta_layout = cute.make_layout(cluster_m)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            cta_rank,
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )
        tBsB_peer, tBgB_peer = tBsB, tBgB
        if cutlass.const_expr(cluster_m == 2):
            tBsB_peer, tBgB_peer = cpasync.tma_partition(
                tma_atom_b,
                1 - cta_rank,
                b_cta_layout,
                cute.group_modes(sB, 0, 2),
                cute.group_modes(gB, 0, 2),
            )
        state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.stages
        )
        self_mask = cutlass.Int16(1) << cta_rank
        work_idx = cluster_idx
        while work_idx < num_work:
            tile_pair, n_idx = _split_work_idx(work_idx, self.num_n_tiles)
            tile_idx = tile_pair * cluster_m + cta_rank
            if tile_idx >= num_tiles:
                tile_idx = tile_pair * cluster_m
            expert_id = mBlkExpert[tile_idx]
            use_mcast = cutlass.Boolean(False)
            if cutlass.const_expr(cluster_m == 2):
                peer_tile = (tile_pair << 1) + 1
                if peer_tile < num_tiles:
                    use_mcast = mBlkExpert[tile_pair << 1] == mBlkExpert[peer_tile]
            for k_tile in cutlass.range(self.num_k_tiles, unroll=1):
                ab_pipe.producer_acquire(state)
                tma_mbar = ab_pipe.producer_get_barrier(state)
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, tile_idx, k_tile)],
                    tAsA[(None, state.index)],
                    tma_bar_ptr=tma_mbar,
                )
                if cutlass.const_expr(cluster_m == 1):
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, n_idx, k_tile, expert_id)],
                        tBsB[(None, state.index)],
                        tma_bar_ptr=tma_mbar,
                    )
                else:
                    if use_mcast:
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, n_idx, k_tile, expert_id)],
                            tBsB[(None, state.index)],
                            tma_bar_ptr=tma_mbar,
                            mcast_mask=cutlass.Int16(3),
                        )
                    else:
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, n_idx, k_tile, expert_id)],
                            tBsB[(None, state.index)],
                            tma_bar_ptr=tma_mbar,
                            mcast_mask=self_mask,
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_peer[(None, n_idx, k_tile, expert_id)],
                            tBsB_peer[(None, state.index)],
                            tma_bar_ptr=tma_mbar,
                            mcast_mask=self_mask,
                        )
                ab_pipe.producer_commit(state)
                state.advance()
            work_idx += num_clusters
        ab_pipe.producer_tail(state)

    @cute.jit
    def _run_math_consumer(
        self,
        mSrc: cute.Tensor,
        mC: cute.Tensor,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tiled_mma: cute.TiledMma,
        ab_pipe,
        tidx,
        warp_idx,
        wg_idx,
        cta_rank,
        cluster_idx,
        num_clusters,
        num_tiles,
        num_work,
    ):
        cluster_m = self.cluster_m
        math_wg = wg_idx - 1
        thr_mma = tiled_mma.get_slice(tidx - 128)
        tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA))
        tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB))
        acc = cute.make_rmem_tensor(
            thr_mma.partition_C(cute.make_identity_tensor((self.bm, self.bn))).shape,
            cutlass.Float32,
        )
        lane = tidx & 31
        warp_in_wg = warp_idx & 3
        quad_lane = lane & 3
        read_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.stages
        )
        rel_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.stages
        )
        y_base = mC.iterator.toint()

        work_idx = cluster_idx
        while work_idx < num_work:
            tile_pair, n_idx = _split_work_idx(work_idx, self.num_n_tiles)
            tile_idx = tile_pair * cluster_m + cta_rank
            valid = tile_idx < num_tiles
            wg_active = valid
            if cutlass.const_expr(self.skip_pad):
                if math_wg == 1:
                    if valid:
                        wg_active = mSrc[tile_idx * self.bm + 64] >= 0

            if wg_active:
                warpgroup.fence()
            ab_pipe.consumer_wait(read_state)
            if wg_active:
                for k_step in cutlass.range_constexpr(self.bk // 16):
                    if cutlass.const_expr(k_step == 0):
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[(None, None, k_step, read_state.index)],
                        tCrB[(None, None, k_step, read_state.index)],
                        acc,
                    )
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
            read_state.advance()
            for _k_tile in cutlass.range(1, self.num_k_tiles, unroll=1):
                ab_pipe.consumer_wait(read_state)
                if wg_active:
                    for k_step in cutlass.range_constexpr(self.bk // 16):
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tCrA[(None, None, k_step, read_state.index)],
                            tCrB[(None, None, k_step, read_state.index)],
                            acc,
                        )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                ab_pipe.consumer_release(rel_state)
                rel_state.advance()
                read_state.advance()
            if wg_active:
                warpgroup.wait_group(0)
            ab_pipe.consumer_release(rel_state)
            rel_state.advance()
            if wg_active:
                row_base = cutlass.Int64(
                    tile_idx * self.bm
                    + (math_wg << 6)
                    + (warp_in_wg << 4)
                    + (lane >> 2)
                )
                col_base = n_idx * self.bn + (quad_lane << 3)
                for row_grp in cutlass.range_constexpr(2):
                    row_off = (row_base + 8 * row_grp) * self.dim + col_base
                    for col_blk in cutlass.range_constexpr(self.bn // 32):
                        _store_cs_128b(
                            y_base,
                            row_off + 32 * col_blk,
                            acc,
                            16 * col_blk + 2 * row_grp,
                        )
            work_idx += num_clusters

    @cute.jit
    def __call__(
        self,
        h_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        blk_e_ptr: cute.Pointer,
        nvb_ptr: cute.Pointer,
        src_ptr: cute.Pointer,
        m_max: cutlass.Int32,
        groups: cutlass.Int32,
        num_ctas: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        mA = cute.make_tensor(
            h_ptr, cute.make_layout((m_max, self.inter), stride=(self.inter, 1))
        )
        mB = cute.make_tensor(
            w_ptr,
            cute.make_layout(
                (self.dim, self.inter, groups),
                stride=(self.inter, 1, self.dim * self.inter),
            ),
        )
        mC = cute.make_tensor(
            y_ptr, cute.make_layout((m_max, self.dim), stride=(self.dim, 1))
        )
        mBlkExpert = cute.make_tensor(blk_e_ptr, cute.make_layout((m_max >> 7,)))
        mNumBlocks = cute.make_tensor(nvb_ptr, cute.make_layout((1,)))
        mSrc = cute.make_tensor(src_ptr, cute.make_layout((m_max,)))

        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _K_MAJOR,
            _K_MAJOR,
            cutlass.Float32,
            (2, 1, 1),
            tiler_mn=(64, self.bn),
        )
        a_smem_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR,
            (self.bm, self.bn, self.bk),
            cutlass.BFloat16,
            self.stages,
        )
        b_smem_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR,
            (self.bm, self.bn, self.bk),
            cutlass.BFloat16,
            self.stages,
        )
        tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mA,
            cute.slice_(a_smem_layout, (None, None, 0)),
            (self.bm, self.bk),
        )
        b_op = (
            cpasync.CopyBulkTensorTileG2SOp()
            if self.cluster_m == 1
            else cpasync.CopyBulkTensorTileG2SMulticastOp()
        )
        tma_atom_b, tma_tensor_b = cpasync.make_tiled_tma_atom(
            b_op,
            mB,
            cute.slice_(b_smem_layout, (None, None, 0)),
            (self.bn, self.bk),
            num_multicast=self.cluster_m,
        )

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_smem_layout)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_smem_layout)], 1024
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            mC,
            mBlkExpert,
            mNumBlocks,
            mSrc,
            tiled_mma,
            a_smem_layout,
            b_smem_layout,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[self.cluster_m, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        tma_tensor_a: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        tma_tensor_b: cute.Tensor,
        mC: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mSrc: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
    ):
        cluster_m = self.cluster_m
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = warp_idx >> 2
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_id, _, _ = cute.arch.block_idx()
        grid_ctas, _, _ = cute.arch.grid_dim()
        cluster_idx = cta_id >> 1 if cutlass.const_expr(cluster_m == 2) else cta_id
        num_clusters = (
            grid_ctas >> 1 if cutlass.const_expr(cluster_m == 2) else grid_ctas
        )

        storage = _SMEM_ALLOCATOR().allocate(self.shared_storage)
        ab_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 8 * cluster_m
            ),
            tx_count=(self.bm + self.bn) * self.bk * 2,
            cta_layout_vmnk=cute.make_layout((1, cluster_m, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(cluster_m, 1), is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        pipeline_init_wait(cluster_shape_mn=(cluster_m, 1))

        num_tiles = mNumBlocks[0]
        num_tile_pairs = (
            (num_tiles + 1) >> 1 if cutlass.const_expr(cluster_m == 2) else num_tiles
        )
        num_work = num_tile_pairs * self.num_n_tiles

        if wg_idx == 0:
            cute.arch.setmaxregister_decrease(40)
            if warp_idx == 0:
                self._run_tma_producer(
                    tma_atom_a,
                    tma_tensor_a,
                    sA,
                    tma_atom_b,
                    tma_tensor_b,
                    sB,
                    mBlkExpert,
                    ab_pipe,
                    cta_rank,
                    cluster_idx,
                    num_clusters,
                    num_tiles,
                    num_work,
                )
        if wg_idx > 0:
            cute.arch.setmaxregister_increase(232)
            self._run_math_consumer(
                mSrc,
                mC,
                sA,
                sB,
                tiled_mma,
                ab_pipe,
                tidx,
                warp_idx,
                wg_idx,
                cta_rank,
                cluster_idx,
                num_clusters,
                num_tiles,
                num_work,
            )

        if cutlass.const_expr(cluster_m > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()


class Sm90FusedMlpConfig:
    """Validated compile-time configuration for SM90 persistent fused expert MLP."""

    def __init__(
        self,
        dim: int = 256,
        inter: int = 1280,
        bm: int = 128,
        cluster_m: int = 0,
        a_bufs: int = 0,
        w13_stages: int = 0,
    ):
        if dim not in (128, 256) or inter % 64 != 0 or inter < 128:
            raise ValueError(f"unsupported fused shape dim={dim} inter={inter}")
        if bm not in (64, 128):
            raise ValueError(f"unsupported bm={bm}, expected 64 or 128")

        self.dim = dim
        self.inter = inter
        self.bm = bm
        self.bk = 64
        self.chunk = 64
        self.bn_w13 = 128
        self.bn_w2 = dim
        self.k_tiles = dim // self.bk
        self.n_chunks = inter // self.chunk
        self.n_y_blks = dim // 32

        self.cluster_m = (1 if bm == 64 else 2) if cluster_m == 0 else cluster_m
        if self.cluster_m not in (1, 2):
            raise ValueError(f"unsupported cluster_m={self.cluster_m}, expected 1 or 2")
        self.skip_pad_wg1 = bm == 128
        self.a_bufs = 2 if a_bufs == 0 else a_bufs
        if self.a_bufs != 2:
            raise ValueError(f"fused kernel requires a_bufs=2, got {self.a_bufs}")

        if bm == 64:
            self.w13_stages = w13_stages or 6
            self.w2_stages = 2
        else:
            self.w13_stages = w13_stages or (4 if dim == 256 else 6)
            self.w2_stages = 1 if dim == 256 else 2

        if self.w13_stages < self.k_tiles or self.w2_stages < 1:
            raise ValueError(
                f"fused pipeline stages too small: "
                f"w13_stages={self.w13_stages} (min {self.k_tiles}), w2_stages={self.w2_stages}"
            )

        smem_bytes = (
            self.a_bufs * bm * dim * 2
            + self.w13_stages * self.bn_w13 * self.bk * 2
            + self.w2_stages * self.bn_w2 * self.bk * 2
        )
        if smem_bytes > _SMEM_BYTES - 2048:
            raise ValueError(
                f"fused SMEM budget exceeded: {smem_bytes} B > {_SMEM_BYTES - 2048} B "
                f"(bm={bm}, a_bufs={self.a_bufs}, w13_stages={self.w13_stages}, w2_stages={self.w2_stages})"
            )

        self.num_consumer_wgs = bm // 64
        self.consumer_threads = 128 * self.num_consumer_wgs
        self.gather_threads = 64  # producer warps 1-2
        self.threads = 128 + self.consumer_threads
        self.prod_regs = 40
        self.cons_regs = 232


class Sm90FusedMlpKernel:
    """Flash-MLP: y[r, :] = swiglu7(A[r, :] @ W13[e(r)]) @ W_down[e(r)] per bm-row block, h kept on chip.

    - ``bm=64`` (small token counts): 1 consumer warpgroup (no ping-pong barriers), ``BN1=128``, ``BN2=D``
      (``wgmma.m64n256k16`` for ``D=256``), ``cluster_m=1``, ``a_bufs=2``, 1-CTA dynamic atomic queue.
    - ``bm=128`` (medium/large token counts): 2 consumer warpgroups (2-turn ping-pong on named barriers 1 & 2),
      ``BN1=128``, ``BN2=D``, ``cluster_m=2`` TMA multicast with unicast fallback across expert boundaries,
      ``a_bufs=2``, ``skip_pad_wg1`` fast drain for fully padded second half-blocks, 2-CTA Cluster DSMEM
      dynamic atomic work queue (leader CTA atomic claim + ``st.async.shared::cluster`` broadcast), and
      16-byte streaming global stores (``st.global.cs.v4.b32``).

    Both ``bm=64`` and ``bm=128`` use the same ``h_vec=2`` weights and k16 accumulation order, producing
    bitwise-identical outputs to each other and to the two-kernel path.
    """

    def __init__(self, config: Sm90FusedMlpConfig):
        self.config = config

    @cute.jit
    def _issue_tma_weight(
        self,
        tma_atom,
        t_s,
        t_g,
        slices,
        stage_idx,
        g_coord,
        bar,
        shared,
        self_mask,
        all_mask,
    ):
        """Emit one weight TMA tile: multicast across cluster when experts match, else unicast."""
        cm = self.config.cluster_m
        if cutlass.const_expr(cm == 1):
            cute.copy(tma_atom, t_g[g_coord], t_s[(None, stage_idx)], tma_bar_ptr=bar)
        else:
            if shared:
                cute.copy(
                    tma_atom,
                    t_g[g_coord],
                    t_s[(None, stage_idx)],
                    tma_bar_ptr=bar,
                    mcast_mask=all_mask,
                )
            else:
                for r in cutlass.range_constexpr(cm):
                    ts_r, tg_r = slices[r]
                    cute.copy(
                        tma_atom,
                        tg_r[g_coord],
                        ts_r[(None, stage_idx)],
                        tma_bar_ptr=bar,
                        mcast_mask=self_mask,
                    )

    @cute.jit
    def _swiglu_to_h(self, acc_gu, h32, tCrH, limit, half_alpha):
        """Apply clamped SwiGLU on acc_gu and pack directly into bf16 RS-WGMMA A fragment tCrH."""
        for s in cutlass.range_constexpr(self.config.chunk // 16):
            for v2 in cutlass.range_constexpr(2):
                for v1 in cutlass.range_constexpr(2):
                    for v0 in cutlass.range_constexpr(2):
                        idx = 4 * (4 * s + v0 + 2 * v2) + 2 * v1
                        h32[((v0, v1, v2), 0, s)] = _swiglu(
                            acc_gu[idx], acc_gu[idx + 1], limit, half_alpha
                        )
        tCrH.store(h32.load().to(cutlass.BFloat16))

    @cute.jit
    def _gather_tile_a(self, tile, slot, g_row, g_col, g_atom, mX, mSrc, tGsA):
        """Gather one ``bm``-row expert block of ``x`` into ``sA`` slot via 16-byte ``cp.async``."""
        cfg = self.config
        for i in cutlass.range_constexpr(cfg.bm // 8):
            srow = cutlass.max(mSrc[tile * cfg.bm + g_row + 8 * i], 0)
            for kb in cutlass.range_constexpr(cfg.k_tiles):
                off = cute.assume(
                    cutlass.Int64(srow) * cfg.dim + cutlass.Int64(g_col + kb * cfg.bk),
                    divby=8,
                )
                src_view = cute.make_tensor(mX.iterator + off, cute.make_layout((8,)))
                cute.copy(g_atom, src_view, tGsA[(None, i, 0, slot * cfg.k_tiles + kb)])

    @cute.jit
    def _run_producer_tma(
        self,
        cta_rank,
        num_blocks,
        mBlkExpert,
        sPair,
        p_ready,
        tma_atom_w13,
        t_w13_s,
        t_w13_g,
        w13_slices,
        w13_pipe,
        tma_atom_w2,
        t_w2_s,
        t_w2_g,
        w2_slices,
        w2_pipe,
    ):
        """Warp 0 TMA producer: stream W13 and W2 tiles in chunk order."""
        cfg = self.config
        cm = cfg.cluster_m
        s_w13 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, cfg.w13_stages
        )
        s_w2 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, cfg.w2_stages
        )
        self_mask = cutlass.Int16(1) << cta_rank
        all_mask = cutlass.Int16((1 << cm) - 1)

        t_iter = cutlass.Int32(0)
        cute.arch.mbarrier_wait(p_ready + 0, cutlass.Int32(0))
        pair = sPair[0]

        while pair * cm < num_blocks:
            t0 = pair * cm
            tile = t0 + cta_rank
            if tile >= num_blocks:
                tile = t0
            expert = mBlkExpert[tile]
            shared = cutlass.Boolean(False)
            if cutlass.const_expr(cm > 1):
                t_last = cutlass.min(t0 + cm - 1, num_blocks - 1)
                shared = mBlkExpert[t0] == mBlkExpert[t_last]
            for c in cutlass.range(cfg.n_chunks, unroll=1):
                for kb in cutlass.range_constexpr(cfg.k_tiles):
                    w13_pipe.producer_acquire(s_w13)
                    self._issue_tma_weight(
                        tma_atom_w13,
                        t_w13_s,
                        t_w13_g,
                        w13_slices,
                        s_w13.index,
                        (None, c, kb, expert),
                        w13_pipe.producer_get_barrier(s_w13),
                        shared,
                        self_mask,
                        all_mask,
                    )
                    w13_pipe.producer_commit(s_w13)
                    s_w13.advance()
                w2_pipe.producer_acquire(s_w2)
                self._issue_tma_weight(
                    tma_atom_w2,
                    t_w2_s,
                    t_w2_g,
                    w2_slices,
                    s_w2.index,
                    (None, c, expert),
                    w2_pipe.producer_get_barrier(s_w2),
                    shared,
                    self_mask,
                    all_mask,
                )
                w2_pipe.producer_commit(s_w2)
                s_w2.advance()
            t_iter += 1
            slot = t_iter & 1
            phase = (t_iter >> 1) & 1
            cute.arch.mbarrier_wait(p_ready + slot, phase)
            pair = sPair[slot]
        w13_pipe.producer_tail(s_w13)
        w2_pipe.producer_tail(s_w2)

    @cute.jit
    def _run_producer_gather(
        self,
        tidx,
        cta_rank,
        num_blocks,
        mX,
        mSrc,
        mWorkCnt,
        sA,
        sPair,
        sPair_ptr,
        p_ready,
        p_free,
        a_pipe,
    ):
        """Warps 1-2 gather producer: claim dynamic cluster work (via DSMEM for cm=2) and gather x into sA."""
        cfg = self.config
        cm = cfg.cluster_m
        gtid = tidx - 32
        g_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            cutlass.BFloat16,
            num_bits_per_copy=128,
        )
        g_copy = cute.make_tiled_copy_tv(
            g_atom,
            cute.make_layout((8, 8), stride=(8, 1)),
            cute.make_layout((1, 8), stride=(8, 1)),
        )
        tGsA = g_copy.get_slice(gtid).partition_D(sA)
        g_row = gtid // 8
        g_col = (gtid % 8) * 8
        a_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, cfg.a_bufs
        )

        sPair_u32 = _smem_u32(sPair_ptr)
        p_ready_u32 = _smem_u32(p_ready)
        p_free_u32 = _smem_u32(p_free)
        t_iter = cutlass.Int32(0)
        keep_going = cutlass.Int32(1)
        while keep_going == 1:
            a_pipe.producer_acquire(a_state)
            slot = a_state.index
            phase = (t_iter >> 1) & 1
            if gtid == 0:
                if cutlass.const_expr(cm == 1):
                    pair_val = cute.arch.atomic_add(
                        mWorkCnt.iterator, cutlass.Int32(1), sem="relaxed", scope="gpu"
                    )
                    sPair[slot] = pair_val
                    cute.arch.mbarrier_arrive(p_ready + slot)
                else:
                    if cta_rank == 0:
                        if t_iter >= 2:
                            cute.arch.mbarrier_wait(
                                p_free + slot, ((t_iter - 2) >> 1) & 1
                            )
                        pair_val = cute.arch.atomic_add(
                            mWorkCnt.iterator,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="gpu",
                        )
                        sPair[slot] = pair_val
                        cute.arch.mbarrier_arrive(p_ready + slot)
                        _dsmem_st_async_i32(
                            sPair_u32 + slot * 4,
                            p_ready_u32 + slot * 8,
                            pair_val,
                            cutlass.Int32(1),
                        )
                    else:
                        if t_iter >= 2:
                            _dsmem_mbar_arrive(p_free_u32 + slot * 8, cutlass.Int32(0))
                        cute.arch.mbarrier_arrive_and_expect_tx(p_ready + slot, 4)
            cute.arch.mbarrier_wait(p_ready + slot, phase)
            pair = sPair[slot]
            if pair * cm < num_blocks:
                tile = pair * cm + cta_rank
                if tile >= num_blocks:
                    tile = pair * cm
                self._gather_tile_a(tile, slot, g_row, g_col, g_atom, mX, mSrc, tGsA)
                a_pipe.producer_commit(a_state)
                a_state.advance()
                t_iter += 1
            else:
                keep_going = cutlass.Int32(0)
        a_pipe.producer_tail(a_state)

    @cute.jit
    def _consume_active(
        self,
        mwg,
        a_slot,
        mma_w13,
        mma_w2,
        tCrA,
        tCrW13,
        tCrW2,
        acc_gu,
        acc_y,
        tCrH,
        h32,
        a_pipe,
        a_state,
        w13_pipe,
        r_w13,
        l_w13,
        w2_pipe,
        r_w2,
        l_w2,
        limit,
        half_alpha,
    ):
        """Active consumer WG chunk loop (BM=64: 1 WG no barriers; BM=128: 2-turn ping-pong on barriers 1 & 2)."""
        cfg = self.config
        pingpong = cfg.num_consumer_wgs == 2
        for c in cutlass.range(cfg.n_chunks, unroll=1):
            if cutlass.const_expr(pingpong):
                cute.arch.barrier(barrier_id=1 + mwg, number_of_threads=256)
                warpgroup.wait_group(0)
                if c > 0:
                    w2_pipe.consumer_release(l_w2)
                    l_w2.advance()
            else:
                if c > 0:
                    warpgroup.wait_group(0)
                    w2_pipe.consumer_release(l_w2)
                    l_w2.advance()
            warpgroup.fence()
            for kb in cutlass.range_constexpr(cfg.k_tiles):
                w13_pipe.consumer_wait(r_w13)
                for k in cutlass.range_constexpr(4):
                    if cutlass.const_expr(kb == 0 and k == 0):
                        mma_w13.set(warpgroup.Field.ACCUMULATE, False)
                    cute.gemm(
                        mma_w13,
                        acc_gu,
                        tCrA[(None, None, k, a_slot + kb)],
                        tCrW13[(None, None, k, r_w13.index)],
                        acc_gu,
                    )
                    mma_w13.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                r_w13.advance()
            if cutlass.const_expr(pingpong):
                cute.arch.barrier_arrive(barrier_id=2 - mwg, number_of_threads=256)
            for kb in cutlass.range_constexpr(cfg.k_tiles):
                warpgroup.wait_group(cfg.k_tiles - 1 - kb)
                w13_pipe.consumer_release(l_w13)
                l_w13.advance()
            if c == cfg.n_chunks - 1:
                a_pipe.consumer_release(a_state)
            self._swiglu_to_h(acc_gu, h32, tCrH, limit, half_alpha)
            if cutlass.const_expr(pingpong):
                cute.arch.barrier(barrier_id=1 + mwg, number_of_threads=256)
            warpgroup.fence()
            w2_pipe.consumer_wait(r_w2)
            for k in cutlass.range_constexpr(cfg.chunk // 16):
                if cutlass.const_expr(k == 0):
                    mma_w2.set(warpgroup.Field.ACCUMULATE, c > 0)
                cute.gemm(
                    mma_w2,
                    acc_y,
                    tCrH[(None, None, k)],
                    tCrW2[(None, None, k, r_w2.index)],
                    acc_y,
                )
                mma_w2.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()
            r_w2.advance()
            if cutlass.const_expr(pingpong):
                cute.arch.barrier_arrive(barrier_id=2 - mwg, number_of_threads=256)
        warpgroup.wait_group(0)
        w2_pipe.consumer_release(l_w2)
        l_w2.advance()
        return r_w13, l_w13, r_w2, l_w2

    @cute.jit
    def _drain_pad_wg1(
        self, mwg, a_pipe, a_state, w13_pipe, r_w13, l_w13, w2_pipe, r_w2, l_w2
    ):
        """Fast-path drain for fully padded WG1 (or invalid tail CTA): zero WGMMA/SwiGLU/stores."""
        cfg = self.config
        for c in cutlass.range(cfg.n_chunks, unroll=1):
            cute.arch.barrier(barrier_id=1 + mwg, number_of_threads=256)
            if c > 0:
                w2_pipe.consumer_release(l_w2)
                l_w2.advance()
            cute.arch.barrier_arrive(barrier_id=2 - mwg, number_of_threads=256)
            for _kb in cutlass.range_constexpr(cfg.k_tiles):
                w13_pipe.consumer_wait(r_w13)
                r_w13.advance()
                w13_pipe.consumer_release(l_w13)
                l_w13.advance()
            if c == cfg.n_chunks - 1:
                a_pipe.consumer_release(a_state)
            cute.arch.barrier(barrier_id=1 + mwg, number_of_threads=256)
            w2_pipe.consumer_wait(r_w2)
            r_w2.advance()
            cute.arch.barrier_arrive(barrier_id=2 - mwg, number_of_threads=256)
        w2_pipe.consumer_release(l_w2)
        l_w2.advance()
        return r_w13, l_w13, r_w2, l_w2

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        blk_e_ptr: cute.Pointer,
        nvb_ptr: cute.Pointer,
        src_ptr: cute.Pointer,
        work_cnt_ptr: cute.Pointer,
        m_max: cutlass.Int32,
        groups: cutlass.Int32,
        a_rows: cutlass.Int32,
        half_alpha: cutlass.Float32,
        limit: cutlass.Float32,
        num_ctas: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        cfg = self.config
        n2 = 2 * cfg.inter
        cm = cfg.cluster_m

        mX = cute.make_tensor(
            a_ptr, cute.make_layout((a_rows, cfg.dim), stride=(cfg.dim, 1))
        )
        mSrc = cute.make_tensor(src_ptr, cute.make_layout((m_max,)))
        mW13 = cute.make_tensor(
            w13_ptr,
            cute.make_layout((n2, cfg.dim, groups), stride=(cfg.dim, 1, n2 * cfg.dim)),
        )
        mW2 = cute.make_tensor(
            w2_ptr,
            cute.make_layout(
                (cfg.dim, cfg.inter, groups),
                stride=(cfg.inter, 1, cfg.dim * cfg.inter),
            ),
        )
        mY = cute.make_tensor(
            y_ptr, cute.make_layout((m_max, cfg.dim), stride=(cfg.dim, 1))
        )
        mBlkExpert = cute.make_tensor(blk_e_ptr, cute.make_layout((m_max // cfg.bm,)))
        mNumBlocks = cute.make_tensor(nvb_ptr, cute.make_layout((1,)))
        mWorkCnt = cute.make_tensor(work_cnt_ptr, cute.make_layout((1,)))

        mma_w13 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _K_MAJOR,
            _K_MAJOR,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(64, cfg.bn_w13),
        )
        mma_w2 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _K_MAJOR,
            _K_MAJOR,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(64, cfg.bn_w2),
            a_source=warpgroup.OperandSource.RMEM,
        )
        a_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR,
            (cfg.bm, cfg.bn_w13, cfg.bk),
            cutlass.BFloat16,
            cfg.a_bufs * cfg.k_tiles,
        )
        w13_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR,
            (cfg.bm, cfg.bn_w13, cfg.bk),
            cutlass.BFloat16,
            cfg.w13_stages,
        )
        w2_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR,
            (cfg.bm, cfg.bn_w2, cfg.bk),
            cutlass.BFloat16,
            cfg.w2_stages,
        )

        w_op = (
            cpasync.CopyBulkTensorTileG2SOp()
            if cm == 1
            else cpasync.CopyBulkTensorTileG2SMulticastOp()
        )
        tma_atom_w13, tma_tensor_w13 = cpasync.make_tiled_tma_atom(
            w_op,
            mW13,
            cute.slice_(w13_layout, (None, None, 0)),
            (cfg.bn_w13, cfg.bk),
            num_multicast=cm,
        )
        tma_atom_w2, tma_tensor_w2 = cpasync.make_tiled_tma_atom(
            w_op,
            mW2,
            cute.slice_(w2_layout, (None, None, 0)),
            (cfg.bn_w2, cfg.bk),
            num_multicast=cm,
        )

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, cfg.a_bufs * 2]
            w13_mbar: cute.struct.MemRange[cutlass.Int64, cfg.w13_stages * 2]
            w2_mbar: cute.struct.MemRange[cutlass.Int64, cfg.w2_stages * 2]
            p_ready: cute.struct.MemRange[cutlass.Int64, 2]
            p_free: cute.struct.MemRange[cutlass.Int64, 2]
            sPair: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_layout)], 1024
            ]
            sW13: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(w13_layout)], 1024
            ]
            sW2: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(w2_layout)], 1024
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            mma_w13,
            mma_w2,
            tma_atom_w13,
            tma_tensor_w13,
            tma_atom_w2,
            tma_tensor_w2,
            mX,
            mSrc,
            mY,
            mBlkExpert,
            mNumBlocks,
            mWorkCnt,
            half_alpha,
            limit,
            a_layout,
            w13_layout,
            w2_layout,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(cfg.threads, 1, 1),
            cluster=(cm, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mma_w13: cute.TiledMma,
        mma_w2: cute.TiledMma,
        tma_atom_w13: cute.CopyAtom,
        mW13: cute.Tensor,
        tma_atom_w2: cute.CopyAtom,
        mW2: cute.Tensor,
        mX: cute.Tensor,
        mSrc: cute.Tensor,
        mY: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mWorkCnt: cute.Tensor,
        half_alpha: cutlass.Float32,
        limit: cutlass.Float32,
        a_layout: cute.ComposedLayout,
        w13_layout: cute.ComposedLayout,
        w2_layout: cute.ComposedLayout,
    ):
        cfg = self.config
        cm = cfg.cluster_m
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = warp_idx // 4
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_w13)
            cpasync.prefetch_descriptor(tma_atom_w2)
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

        storage = utils.SmemAllocator().allocate(self.shared_storage)
        a_pipe = pipeline.PipelineCpAsync.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=cfg.a_bufs,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, cfg.gather_threads
            ),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, cfg.consumer_threads
            ),
            defer_sync=True,
        )
        w13_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.w13_mbar.data_ptr(),
            num_stages=cfg.w13_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * cfg.num_consumer_wgs * cm
            ),
            tx_count=cfg.bn_w13 * cfg.bk * 2,
            cta_layout_vmnk=cute.make_layout((1, cm, 1, 1)),
            defer_sync=True,
        )
        w2_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.w2_mbar.data_ptr(),
            num_stages=cfg.w2_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * cfg.num_consumer_wgs * cm
            ),
            tx_count=cfg.bn_w2 * cfg.bk * 2,
            cta_layout_vmnk=cute.make_layout((1, cm, 1, 1)),
            defer_sync=True,
        )
        p_ready = storage.p_ready.data_ptr()
        p_free = storage.p_free.data_ptr()
        sPair = storage.sPair.get_tensor(cute.make_layout(4))
        if tidx == 0:
            for s in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(p_ready + s, 1)
                cute.arch.mbarrier_init(p_free + s, 1)
            cute.arch.mbarrier_init_fence()
        pipeline_init_arrive(cluster_shape_mn=(cm, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sW13 = storage.sW13.get_tensor(w13_layout.outer, swizzle=w13_layout.inner)
        sW2 = storage.sW2.get_tensor(w2_layout.outer, swizzle=w2_layout.inner)
        g_w13 = cute.local_tile(mW13, (cfg.bn_w13, cfg.bk), (None, None, None))
        g_w2 = cute.local_tile(mW2, (cfg.bn_w2, cfg.bk), (0, None, None))
        w_cta_layout = cute.make_layout(cm)
        t_w13_s, t_w13_g = cpasync.tma_partition(
            tma_atom_w13,
            cta_rank,
            w_cta_layout,
            cute.group_modes(sW13, 0, 2),
            cute.group_modes(g_w13, 0, 2),
        )
        t_w2_s, t_w2_g = cpasync.tma_partition(
            tma_atom_w2,
            cta_rank,
            w_cta_layout,
            cute.group_modes(sW2, 0, 2),
            cute.group_modes(g_w2, 0, 2),
        )
        w13_slices = [
            cpasync.tma_partition(
                tma_atom_w13,
                r,
                w_cta_layout,
                cute.group_modes(sW13, 0, 2),
                cute.group_modes(g_w13, 0, 2),
            )
            for r in range(cm)
        ]
        w2_slices = [
            cpasync.tma_partition(
                tma_atom_w2,
                r,
                w_cta_layout,
                cute.group_modes(sW2, 0, 2),
                cute.group_modes(g_w2, 0, 2),
            )
            for r in range(cm)
        ]
        pipeline_init_wait(cluster_shape_mn=(cm, 1))
        num_blocks = mNumBlocks[0]

        if wg_idx == 0:
            cute.arch.setmaxregister_decrease(cfg.prod_regs)
            if warp_idx == 0:
                self._run_producer_tma(
                    cta_rank,
                    num_blocks,
                    mBlkExpert,
                    sPair,
                    p_ready,
                    tma_atom_w13,
                    t_w13_s,
                    t_w13_g,
                    w13_slices,
                    w13_pipe,
                    tma_atom_w2,
                    t_w2_s,
                    t_w2_g,
                    w2_slices,
                    w2_pipe,
                )
            if (warp_idx == 1) | (warp_idx == 2):
                self._run_producer_gather(
                    tidx,
                    cta_rank,
                    num_blocks,
                    mX,
                    mSrc,
                    mWorkCnt,
                    sA,
                    sPair,
                    storage.sPair.data_ptr(),
                    p_ready,
                    p_free,
                    a_pipe,
                )

        if wg_idx > 0:
            cute.arch.setmaxregister_increase(cfg.cons_regs)
            mwg = wg_idx - 1
            lane = tidx % 32
            warp_in_wg = warp_idx % 4
            q = lane % 4
            thr_w13 = mma_w13.get_slice(tidx % 128)
            thr_w2 = mma_w2.get_slice(tidx % 128)
            if cutlass.const_expr(cfg.num_consumer_wgs == 2):
                sA_w = cute.local_tile(sA, (64, cfg.bk), (None, None, None))[
                    (None, None, mwg, 0, None)
                ]
            else:
                sA_w = sA
            tCrA = mma_w13.make_fragment_A(thr_w13.partition_A(sA_w))
            tCrW13 = mma_w13.make_fragment_B(thr_w13.partition_B(sW13))
            tCrW2 = mma_w2.make_fragment_B(thr_w2.partition_B(sW2))
            acc_gu = thr_w13.make_fragment_C(
                thr_w13.partition_shape_C((64, cfg.bn_w13))
            )
            acc_y = thr_w2.make_fragment_C(thr_w2.partition_shape_C((64, cfg.bn_w2)))
            tCrH = thr_w2.make_fragment_A(thr_w2.partition_shape_A((64, cfg.chunk)))
            h32 = cute.make_rmem_tensor(tCrH.layout, cutlass.Float32)

            r_w13 = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, cfg.w13_stages
            )
            l_w13 = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, cfg.w13_stages
            )
            r_w2 = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, cfg.w2_stages
            )
            l_w2 = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, cfg.w2_stages
            )
            a_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, cfg.a_bufs
            )
            y_base = mY.iterator.toint()
            row_in = 64 * mwg + 16 * warp_in_wg + lane // 4

            t_iter = cutlass.Int32(0)
            cute.arch.mbarrier_wait(p_ready + 0, cutlass.Int32(0))
            pair = sPair[0]

            if cutlass.const_expr(cfg.num_consumer_wgs == 2):
                if mwg == 1:
                    if pair * cm < num_blocks:
                        cute.arch.barrier_arrive(barrier_id=1, number_of_threads=256)

            while pair * cm < num_blocks:
                tile = pair * cm + cta_rank
                valid = tile < num_blocks
                wg_active = valid
                if cutlass.const_expr(cfg.skip_pad_wg1):
                    if mwg == 1:
                        if valid:
                            wg_active = mSrc[tile * cfg.bm + 64] >= 0

                a_pipe.consumer_wait(a_state)
                cute.arch.fence_proxy("async.shared", space="cta")
                a_slot = a_state.index * cfg.k_tiles

                if cutlass.const_expr(cfg.num_consumer_wgs == 1):
                    r_w13, l_w13, r_w2, l_w2 = self._consume_active(
                        mwg,
                        a_slot,
                        mma_w13,
                        mma_w2,
                        tCrA,
                        tCrW13,
                        tCrW2,
                        acc_gu,
                        acc_y,
                        tCrH,
                        h32,
                        a_pipe,
                        a_state,
                        w13_pipe,
                        r_w13,
                        l_w13,
                        w2_pipe,
                        r_w2,
                        l_w2,
                        limit,
                        half_alpha,
                    )
                else:
                    if wg_active:
                        r_w13, l_w13, r_w2, l_w2 = self._consume_active(
                            mwg,
                            a_slot,
                            mma_w13,
                            mma_w2,
                            tCrA,
                            tCrW13,
                            tCrW2,
                            acc_gu,
                            acc_y,
                            tCrH,
                            h32,
                            a_pipe,
                            a_state,
                            w13_pipe,
                            r_w13,
                            l_w13,
                            w2_pipe,
                            r_w2,
                            l_w2,
                            limit,
                            half_alpha,
                        )
                    else:
                        r_w13, l_w13, r_w2, l_w2 = self._drain_pad_wg1(
                            mwg,
                            a_pipe,
                            a_state,
                            w13_pipe,
                            r_w13,
                            l_w13,
                            w2_pipe,
                            r_w2,
                            l_w2,
                        )

                a_state.advance()
                if wg_active:
                    row = cutlass.Int64(tile * cfg.bm + row_in)
                    for rh in cutlass.range_constexpr(2):
                        rowoff = (row + 8 * rh) * cfg.dim + 8 * q
                        for b in cutlass.range_constexpr(cfg.n_y_blks):
                            _store_cs_128b(
                                y_base, rowoff + 32 * b, acc_y, 16 * b + 2 * rh
                            )

                t_iter += 1
                slot = t_iter & 1
                phase = (t_iter >> 1) & 1
                cute.arch.mbarrier_wait(p_ready + slot, phase)
                pair = sPair[slot]

        if cutlass.const_expr(cm > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
