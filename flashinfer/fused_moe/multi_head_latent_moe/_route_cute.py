# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Router of the multi-head latent MoE in CuTe DSL: a portable mma.sync kernel (SM90 / SM120, any SM80+) and, on SM100, the
tcgen05 kernel of :mod:`._route_cute_sm100` (mma.sync runs at the legacy-MMA rate there).

Per (token t, head h): ``logits[e] = x[t, h] . gate[h, e]`` with the fp32 gate split into three bf16 terms (hi, mid, lo; see
:func:`split_router_weight`) accumulated in one fp32 accumulator, ``score = sigmoid(logits)``, selection key ``score + bias[h, e]``,
top-k (ties to the lowest expert index), ``probs`` = selected scores L1-normalised times ``route_scale``. With ``counts`` /
``ranks`` the router also takes each slot's rank inside its (head, expert) group (the plan's input).

Portable kernel, CTA = 8 warps, one head, 64 tokens, all (padded) experts (E <= 256):

- operands: x chunks [64 tokens x 64 d] and weight units [E_pad experts x 32 d] of one term (2-stage ring) are copied with
  cp.async into swizzled shared tiles; ldmatrix -> mma.sync m16n8k16 bf16, fp32 accumulators (warps 2 x 4, each 32 tokens x 64
  experts); a chunk's x fragments are loaded once and serve its three terms.
- accumulation order: for every 64-wide d chunk, hi (4 k16 steps), mid (4), lo (4), all in one accumulator.
- epilogue: sigmoid (ex2.approx, div.full) + bias -> order-preserving int32 keys, in the accumulator
  registers, then through shared memory in two expert slices (keeps the CTA at ~41 KB: two CTAs per SM, one CTA's top-k
  overlaps the other's MMAs).
- top-k: one warp per 8 rows, all 8 in flight; per pick a ``redux.sync`` max over the keys, then a ``redux.sync`` min over the
  experts holding it (lowest index on ties); the picks of the first slice compete with the second slice's keys.
- ranks: shared-memory atomics give each pick its rank inside the CTA, one global atomic per (CTA, expert) reserves the CTA's run.

Deterministic: fixed accumulation order, fixed top-k; only the ranks (atomics) depend on scheduling, and the plan places every
slot row on its own, so the op output is bitwise reproducible.
"""

import functools

import cutlass
import cutlass.cute as cute
import torch
import cutlass.utils.hopper_helpers as sm90_utils
from ._sm90_kernels import _k_major_smem_layout
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warp, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

BLOCK_T = 64  # tokens per CTA
CHUNK_D = 64  # d per weight unit
THREADS = 256
MAX_EXPERTS = 256
_I32_MIN = -2147483648


def split_router_weight(router_weight: torch.Tensor) -> torch.Tensor:
    """fp32 [H, E, D] -> bf16 [3, H, E, D] with w == hi + mid + lo to fp32 precision."""
    w = router_weight.float()
    hi = w.bfloat16()
    rest = w - hi.float()
    mid = rest.bfloat16()
    lo = (rest - mid.float()).bfloat16()
    return torch.stack((hi, mid, lo)).contiguous()


def _asm_f32(args, code, cons):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            args,
            code,
            cons,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ex2(a, *, loc=None, ip=None):
    return _asm_f32(
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)], "ex2.approx.f32 $0, $1;", "=f,f"
    )


@dsl_user_op
def _div_full(a, b, *, loc=None, ip=None):
    return _asm_f32(
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "div.full.f32 $0, $1, $2;",
        "=f,f,f",
    )


@dsl_user_op
def _f32_bits(a, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _bits_f32(a, *, loc=None, ip=None):
    return _asm_f32(
        [cutlass.Int32(a).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r"
    )


class _RouterCute:
    """Portable mma.sync router. ``unit_d``: d width of a weight unit (64 or 32); ``stages``: weight ring depth; ``x_bufs``: x chunk
    buffers (1 is enough since the x fragments of a chunk are loaded once, at its first term); ``passes``: the keys go through
    shared memory in this many expert slices (top-k lists carried across slices) so the key tile fits in the operand buffers;
    ``min_blocks``: occupancy hint (2 caps registers at 128 for two CTAs per SM); ``row_unroll``: rows per warp in flight;
    ``topk_batch``: rows processed together during top-k selection; ``reuse_frg``: reuse a single k16 MMA fragment slot per
    operand and defer the next chunk's x copy until the last sub-step (requires ``stages == 2``)."""

    def __init__(
        self,
        dim: int,
        experts: int,
        top_k: int,
        normalize: bool,
        rank: bool,
        row_unroll=8,
        unit_d=64,
        stages=2,
        x_bufs=1,
        passes=1,
        min_blocks=1,
        agg_rank=True,
        cache_scores=False,
        use_wgmma=False,
        topk_batch=8,
        reuse_frg=False,
    ):
        self.use_wgmma = use_wgmma
        self.row_unroll, self.agg_rank = row_unroll, agg_rank
        self.D, self.E, self.K = dim, experts, top_k
        self.EP = (
            (experts + 63) // 64 * 64
        )  # experts padded to the CTA's N tile (4 warps x 16)
        self.normalize, self.rank = normalize, rank
        self.unit_d, self.stages, self.x_bufs, self.min_blocks = (
            unit_d,
            stages,
            x_bufs,
            min_blocks,
        )
        self.subs = CHUNK_D // unit_d
        assert (
            x_bufs == 2 or stages <= 2 * self.subs + 1
        )  # one x buffer: the next chunk lands after this chunk's first term
        self.passes = passes if (self.EP // 32) % passes == 0 else 1
        self.EPH = self.EP // self.passes
        # A whole, unpadded expert tile fits in shared memory. Preserve the
        # original scores so selected lanes can read them without re-staging.
        self.cache_scores = cache_scores and self.passes == 1 and experts == self.EP
        self.units = (
            3 * (dim // CHUNK_D) * self.subs
        )  # (d chunk, term, sub) weight units
        self.kstride = (
            self.EPH + 8
        )  # key row stride (int32): conflict-free fragment stores
        assert row_unroll == BLOCK_T // (THREADS // 32)
        assert row_unroll % topk_batch == 0
        self.topk_batch = topk_batch
        self.reuse_frg = reuse_frg and stages == 2 and not use_wgmma

    @staticmethod
    def _smem_layout(rows, width, stages):
        bits = {64: 3, 32: 2, 16: 1}[width]
        atom = cute.make_composed_layout(
            cute.make_swizzle(bits, 3, 3),
            0,
            cute.make_layout((8, width), stride=(width, 1)),
        )
        return cute.tile_to_shape(atom, (rows, width, stages), (0, 1, 2))

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # (T * H, D) bf16, row t * H + h
        mW: cute.Tensor,  # (3 * H * E, D) bf16 (router3)
        mBias: cute.Tensor,  # (H * E,) fp32
        mIdx: cute.Tensor,  # (T * H * K,) int32
        mProb: cute.Tensor,  # (T * H * K,) fp32
        mCnt: cute.Tensor,  # (H * E,) int32 (rank only)
        mRank: cute.Tensor,  # (T * H * K,) int32 (rank only)
        tokens: cutlass.Int32,
        heads: cutlass.Int32,
        route_scale: cutlass.Float32,
        norm_eps: cutlass.Float32,
        stream,
    ):
        op_elems = self.x_bufs * BLOCK_T * CHUNK_D + self.stages * self.EP * self.unit_d
        key_elems = 2 * BLOCK_T * self.kstride  # int32 keys as bf16 elements
        buf_elems = max(op_elems, key_elems)

        @cute.struct
        class SharedStorage:
            buf: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, buf_elems], 1024
            ]
            bias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.EP], 16]
            ecount: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.EP], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            mX,
            mW,
            mBias,
            mIdx,
            mProb,
            mCnt,
            mRank,
            tokens,
            heads,
            route_scale,
            norm_eps,
        ).launch(
            grid=(
                heads * ((tokens + BLOCK_T - 1) // BLOCK_T),
                1,
                1,
            ),  # heads fastest: concurrent CTAs share x lines, spread the atomics
            block=(THREADS, 1, 1),
            smem=SharedStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mW: cute.Tensor,
        mBias: cute.Tensor,
        mIdx: cute.Tensor,
        mProb: cute.Tensor,
        mCnt: cute.Tensor,
        mRank: cute.Tensor,
        tokens: cutlass.Int32,
        heads: cutlass.Int32,
        route_scale: cutlass.Float32,
        norm_eps: cutlass.Float32,
    ):
        D, E, EP, K = self.D, self.E, self.EP, self.K
        S, SUBS, UD = self.stages, self.subs, self.unit_d
        bf16, f32 = cutlass.BFloat16, cutlass.Float32
        tidx, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        bx = tile // heads
        h = tile % heads
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        t0 = bx * BLOCK_T

        storage = cutlass.utils.SmemAllocator().allocate(self.shared_storage)
        base = storage.buf.data_ptr()
        # WGMMA descriptors require the swizzle on the pointer.
        if cutlass.const_expr(self.use_wgmma):
            xl = _k_major_smem_layout(BLOCK_T, CHUNK_D, self.x_bufs)
            wl = _k_major_smem_layout(EP, UD, S)
            sX = cute.make_tensor(cute.recast_ptr(base, xl.inner), xl.outer)
            sW = cute.make_tensor(
                cute.recast_ptr(base + self.x_bufs * BLOCK_T * CHUNK_D, wl.inner),
                wl.outer,
            )
        else:
            sX = cute.make_tensor(
                base, self._smem_layout(BLOCK_T, CHUNK_D, self.x_bufs)
            )  # (64 tokens, 64 d, x_bufs)
            sW = cute.make_tensor(
                base + self.x_bufs * BLOCK_T * CHUNK_D, self._smem_layout(EP, UD, S)
            )  # (EP, unit_d, stages)
        sK = cute.make_tensor(
            cute.recast_ptr(base, dtype=cutlass.Int32),
            cute.make_layout((BLOCK_T, self.EPH), stride=(self.kstride, 1)),
        )

        # ---- global -> shared copies (cp.async 16 B) ----
        g2s = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            bf16,
            num_bits_per_copy=128,
        )
        tiled_g2s = cute.make_tiled_copy_tv(
            g2s,
            cute.make_layout((THREADS // 8, 8), stride=(8, 1)),
            cute.make_layout((1, 8)),
        )
        tpr = UD // 8  # threads per weight row
        tiled_g2s_w = cute.make_tiled_copy_tv(
            g2s,
            cute.make_layout((THREADS // tpr, tpr), stride=(tpr, 1)),
            cute.make_layout((1, 8)),
        )
        thr_g2s = tiled_g2s.get_slice(tidx)
        thr_g2s_w = tiled_g2s_w.get_slice(tidx)
        # the CTA's x tile from a 64-bit base (T * H * D may exceed 2**31); offsets inside the 64-token tile stay 32-bit
        xh = cute.make_tensor(
            mX.iterator
            + cute.assume(cutlass.Int64(t0) * (heads * D) + h * D, divby=CHUNK_D),
            cute.make_layout(
                (BLOCK_T, D), stride=(cute.assume(heads * D, divby=CHUNK_D), 1)
            ),
        )
        gX = cute.local_tile(xh, (BLOCK_T, CHUNK_D), (0, None))  # (64, 64, D / 64)
        tXgX = thr_g2s.partition_S(gX)
        tXsX = thr_g2s.partition_D(sX)
        tXcX = thr_g2s.partition_S(cute.make_identity_tensor((BLOCK_T, CHUNK_D)))
        tWsW = thr_g2s_w.partition_D(sW)
        tWcW = thr_g2s_w.partition_S(cute.make_identity_tensor((EP, UD)))

        # Each warpgroup covers the same 64 tokens and 128 distinct experts.
        if cutlass.const_expr(self.use_wgmma):
            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                bf16,
                bf16,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
                f32,
                (1, 1, 1),
                tiler_mn=(64, 128),
            )
            thr_mma = tiled_mma.get_slice(tidx % 128)
            wgs = cute.local_tile(sW, (128, UD), (None, None, None))
            wg = cute.arch.make_warp_uniform(tidx // 128)
            tCrX = tiled_mma.make_fragment_A(thr_mma.partition_A(sX))
            tCrW = tiled_mma.make_fragment_B(
                thr_mma.partition_B(wgs[(None, None, wg, 0, None)])
            )
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((BLOCK_T, 128)), f32)
            acc.fill(0.0)
        else:
            # ---- MMA: 8 warps 2 (tokens) x 4 (experts), CTA tile 64 x EP ----
            tiled_mma = cute.make_tiled_mma(
                warp.MmaF16BF16Op(bf16, f32, (16, 8, 16)),
                cute.make_layout((2, 4, 1)),
                permutation_mnk=(32, 64, 16),
            )
            thr_mma = tiled_mma.get_slice(tidx)
            tCrX = tiled_mma.make_fragment_A(
                thr_mma.partition_A(sX)[None, None, None, 0]
            )  # K mode: 4 k16 steps of the chunk
            tCrW = tiled_mma.make_fragment_B(
                thr_mma.partition_B(sW)[None, None, None, 0]
            )  # K mode: unit_d / 16
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((BLOCK_T, EP)), f32)
            acc.fill(0.0)
            s2r_a = cute.make_tiled_copy_A(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), bf16), tiled_mma
            )
            s2r_b = cute.make_tiled_copy_B(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), bf16), tiled_mma
            )
            thr_a = s2r_a.get_slice(tidx)
            thr_b = s2r_b.get_slice(tidx)
            tAsX = thr_a.partition_S(sX)
            tArX = thr_a.retile(tCrX)
            tBsW = thr_b.partition_S(sW)
            tBrW = thr_b.retile(tCrW)
        sBias = storage.bias.get_tensor(cute.make_layout(EP))
        sCnt = storage.ecount.get_tensor(cute.make_layout(EP))
        hE = h * E
        for i in cutlass.range_constexpr((EP + THREADS - 1) // THREADS):
            q = tidx + i * THREADS
            if q < EP:
                sBias[q] = 0.0
                sCnt[q] = 0
                if q < E:
                    sBias[q] = mBias[hE + q]
        n_units = self.units
        for u in cutlass.range_constexpr(S - 1):
            self.load_unit(
                u,
                mW,
                h,
                heads,
                t0,
                tokens,
                tiled_g2s,
                tiled_g2s_w,
                thr_g2s_w,
                tXgX,
                tXsX,
                tXcX,
                tWsW,
                tWcW,
            )
            cute.arch.cp_async_commit_group()
        KB = UD // 16
        for c in cutlass.range(n_units // (3 * SUBS), unroll=1):
            for term in cutlass.range_constexpr(3):
                for sub in cutlass.range_constexpr(SUBS):
                    u = (3 * c + term) * SUBS + sub
                    cute.arch.cp_async_wait_group(S - 2)
                    cute.arch.sync_threads()
                    nu = u + S - 1
                    defer_x = cutlass.const_expr(
                        self.reuse_frg and term == 2 and sub == SUBS - 1
                    )
                    if nu < n_units:
                        if cutlass.const_expr(defer_x):
                            self._load_w_only(
                                nu,
                                mW,
                                h,
                                heads,
                                tiled_g2s_w,
                                thr_g2s_w,
                                tWsW,
                                tWcW,
                            )
                        else:
                            self.load_unit(
                                nu,
                                mW,
                                h,
                                heads,
                                t0,
                                tokens,
                                tiled_g2s,
                                tiled_g2s_w,
                                thr_g2s_w,
                                tXgX,
                                tXsX,
                                tXcX,
                                tWsW,
                                tWcW,
                            )
                    if cutlass.const_expr(not defer_x):
                        cute.arch.cp_async_commit_group()
                    st = u % S
                    # Retire both shared operands before reusing a pipeline stage.
                    if cutlass.const_expr(self.use_wgmma):
                        cute.arch.fence_proxy("async.shared", space="cta")
                        warpgroup.fence()
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                        for kb in cutlass.range_constexpr(KB):
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrX[(None, None, kb, c % self.x_bufs)],
                                tCrW[(None, None, kb, st)],
                                acc,
                            )
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)
                    else:
                        for kb in cutlass.range_constexpr(KB):
                            ka = sub * KB + kb
                            if cutlass.const_expr(self.reuse_frg):
                                cute.copy(
                                    s2r_a,
                                    tAsX[None, None, ka, c % self.x_bufs],
                                    tArX[None, None, 0],
                                )
                                cute.copy(
                                    s2r_b, tBsW[None, None, kb, st], tBrW[None, None, 0]
                                )
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tCrX[None, None, 0],
                                    tCrW[None, None, 0],
                                    acc,
                                )
                            else:
                                if cutlass.const_expr(
                                    term == 0
                                ):  # x fragments of the chunk serve its three terms
                                    cute.copy(
                                        s2r_a,
                                        tAsX[None, None, ka, c % self.x_bufs],
                                        tArX[None, None, ka],
                                    )
                                cute.copy(
                                    s2r_b,
                                    tBsW[None, None, kb, st],
                                    tBrW[None, None, kb],
                                )
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tCrX[None, None, ka],
                                    tCrW[None, None, kb],
                                    acc,
                                )
                        if cutlass.const_expr(defer_x):
                            if nu < n_units:
                                cute.arch.sync_threads()
                                nc = c + 1
                                for m in cutlass.range_constexpr(
                                    cute.size(tXsX, mode=[1])
                                ):
                                    if t0 + tXcX[0, m, 0][0] < tokens:
                                        cute.copy(
                                            tiled_g2s,
                                            tXgX[None, m, None, nc],
                                            tXsX[None, m, None, nc % self.x_bufs],
                                        )
                            cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        mma_n = 128 if cutlass.const_expr(self.use_wgmma) else EP
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((BLOCK_T, mma_n)))
        for i in cutlass.range_constexpr(cute.size(acc)):
            acc[i] = _div_full(1.0, 1.0 + _ex2(acc[i] * -1.4426950408889634))

        # ---- top-k: one warp per 8 rows in sub-batches of topk_batch; keys of an expert slice go through shared memory ----
        NJ = self.EPH // 32
        RI = self.row_unroll
        TB = self.topk_batch
        r0 = warp_idx * RI
        keys = cute.make_rmem_tensor((TB, NJ), cutlass.Int32)
        my_rank = cute.make_rmem_tensor((RI,), cutlass.Int32)
        my_key = [cutlass.Int32(0)] * RI
        my_e = [cutlass.Int32(0)] * RI
        for p in cutlass.range_constexpr(self.passes):
            lo = p * self.EPH
            if cutlass.const_expr(p > 0):
                cute.arch.sync_threads()  # every warp has read the previous slice
            for i in cutlass.range_constexpr(cute.size(acc)):
                r, col = tCcC[i]
                if cutlass.const_expr(self.use_wgmma):
                    col = col + wg * 128
                if col >= lo and col < lo + self.EPH:
                    if cutlass.const_expr(self.cache_scores):
                        sK[r, col] = _f32_bits(acc[i])
                    else:
                        key = cutlass.Int32(_I32_MIN)
                        if col < E:
                            bits = _f32_bits(acc[i] + sBias[col])
                            key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
                        sK[r, col - lo] = key
            cute.arch.sync_threads()
            for bi in cutlass.range_constexpr(0, RI, TB):
                car_k = [cutlass.Int32(0)] * TB
                car_e = [cutlass.Int32(0)] * TB
                for ib in cutlass.range_constexpr(TB):
                    i = bi + ib
                    for j in cutlass.range_constexpr(NJ):
                        col = lane + 32 * j
                        raw = sK[r0 + i, col]
                        if cutlass.const_expr(self.cache_scores):
                            bits = _f32_bits(_bits_f32(raw) + sBias[col])
                            keys[ib, j] = bits ^ ((bits >> 31) & 0x7FFFFFFF)
                        else:
                            keys[ib, j] = raw
                    if cutlass.const_expr(
                        p > 0
                    ):  # the picks so far (lane k: pick k) compete with the new slice
                        car_k[ib] = cutlass.select_(
                            lane < K, my_key[i], cutlass.Int32(_I32_MIN)
                        )
                        car_e[ib] = cutlass.select_(
                            lane < K, my_e[i], cutlass.Int32(1 << 30)
                        )
                for k in cutlass.range_constexpr(K):
                    for ib in cutlass.range_constexpr(TB):
                        i = bi + ib
                        lm = keys[ib, 0]
                        for j in cutlass.range_constexpr(1, NJ):
                            lm = cutlass.max(lm, keys[ib, j])
                        if cutlass.const_expr(p > 0):
                            lm = cutlass.max(lm, car_k[ib])
                        m = cute.arch.warp_redux_sync(lm, "max")
                        cand = cutlass.Int32(1 << 30)
                        for j in cutlass.range_constexpr(NJ - 1, -1, -1):
                            cand = cutlass.select_(
                                keys[ib, j] == m, lo + lane + 32 * j, cand
                            )
                        if cutlass.const_expr(
                            p > 0
                        ):  # carried experts precede this slice's
                            cand = cutlass.select_(car_k[ib] == m, car_e[ib], cand)
                        e = cute.arch.warp_redux_sync(cand, "min")
                        for j in cutlass.range_constexpr(NJ):
                            keys[ib, j] = cutlass.select_(
                                lo + lane + 32 * j == e,
                                cutlass.Int32(_I32_MIN),
                                keys[ib, j],
                            )
                        if cutlass.const_expr(p > 0):
                            car_k[ib] = cutlass.select_(
                                car_e[ib] == e, cutlass.Int32(_I32_MIN), car_k[ib]
                            )
                        my_key[i] = cutlass.select_(lane == k, m, my_key[i])
                        my_e[i] = cutlass.select_(lane == k, e, my_e[i])
        # Reuse the key tile to gather the original sigmoid scores of the
        # selected experts. Bias affects selection only.
        my_score = cute.make_rmem_tensor((RI,), f32)
        if cutlass.const_expr(self.cache_scores):
            for i in cutlass.range_constexpr(RI):
                my_score[i] = _bits_f32(sK[r0 + i, my_e[i]])
        else:
            for i in cutlass.range_constexpr(RI):
                my_score[i] = f32(0.0)
            for p in cutlass.range_constexpr(self.passes):
                lo = p * self.EPH
                cute.arch.sync_threads()
                for i in cutlass.range_constexpr(cute.size(acc)):
                    r, col = tCcC[i]
                    if cutlass.const_expr(self.use_wgmma):
                        col = col + wg * 128
                    if col >= lo and col < lo + self.EPH:
                        sK[r, col - lo] = _f32_bits(acc[i])
                cute.arch.sync_threads()
                for i in cutlass.range_constexpr(RI):
                    e = my_e[i]
                    if lane < K and e >= lo and e < lo + self.EPH:
                        my_score[i] = _bits_f32(sK[r0 + i, e - lo])
        if cutlass.const_expr(self.rank):
            if cutlass.const_expr(self.agg_rank):
                # ranks in two levels: the CTA's own count per expert (shared-memory atomics), then one global atomic per
                # expert the CTA picked, which reserves the CTA's run of ranks (fewer, less contended global atomics)
                for i in cutlass.range_constexpr(RI):
                    if lane < K and t0 + r0 + i < tokens:
                        my_rank[i] = cute.arch.atomic_add(
                            sCnt.iterator + my_e[i],
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                cute.arch.sync_threads()
                for q0 in cutlass.range_constexpr(0, EP, THREADS):
                    q = q0 + tidx
                    if q < EP:
                        n = sCnt[q]
                        if n > 0:
                            sCnt[q] = cute.arch.atomic_add(
                                mCnt.iterator + (hE + q), n, sem="relaxed", scope="gpu"
                            )
                cute.arch.sync_threads()
                for i in cutlass.range_constexpr(RI):
                    if lane < K:
                        my_rank[i] = my_rank[i] + sCnt[my_e[i]]
            else:
                # the ranks of the warp's picks: independent atomics issued back to back (lane k: pick k)
                for i in cutlass.range_constexpr(RI):
                    if lane < K and t0 + r0 + i < tokens:
                        my_rank[i] = cute.arch.atomic_add(
                            mCnt.iterator + (hE + my_e[i]),
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="gpu",
                        )
        for i in cutlass.range_constexpr(RI):
            # Lane k < K holds pick k. Sum the scores in rank order.
            t = t0 + r0 + i
            sc = my_score[i]
            ab = cute.arch.fmax(sc, -sc)
            total = cute.arch.shuffle_sync(ab, 0)
            for k in cutlass.range_constexpr(1, K):
                total = total + cute.arch.shuffle_sync(ab, k)
            if lane < K and t < tokens:
                slot = (cutlass.Int64(t) * heads + h) * K + lane
                p = sc
                if cutlass.const_expr(self.normalize):
                    p = _div_full(sc, cute.arch.fmax(total, norm_eps))
                mIdx[slot] = my_e[i]
                mProb[slot] = p * route_scale
                if cutlass.const_expr(self.rank):
                    mRank[slot] = my_rank[i]

    @cute.jit
    def load_unit(
        self,
        u,
        mW: cute.Tensor,
        h,
        heads,
        t0,
        tokens,
        tiled_g2s,
        tiled_g2s_w,
        thr_g2s_w,
        tXgX,
        tXsX,
        tXcX,
        tWsW,
        tWcW,
    ):
        """cp.async of weight unit ``u`` = (d chunk c, term, sub) into stage u % stages, and of the x chunk with its first unit."""
        SUBS = self.subs
        c = u // (3 * SUBS)
        rem = u - 3 * SUBS * c
        term = rem // SUBS
        sub = rem - term * SUBS
        if rem == 0:
            for m in cutlass.range_constexpr(cute.size(tXsX, mode=[1])):
                if t0 + tXcX[0, m, 0][0] < tokens:
                    cute.copy(
                        tiled_g2s,
                        tXgX[None, m, None, c],
                        tXsX[None, m, None, c % self.x_bufs],
                    )
        wt = cute.make_tensor(
            mW.iterator
            + cute.assume(
                cutlass.Int64((term * heads + h) * self.E) * self.D, divby=CHUNK_D
            ),
            cute.make_layout((self.E, self.D), stride=(self.D, 1)),
        )
        gW = cute.local_tile(wt, (self.EP, self.unit_d), (0, c * SUBS + sub))
        tWgW = thr_g2s_w.partition_S(gW)
        for m in cutlass.range_constexpr(cute.size(tWsW, mode=[1])):
            if cutlass.const_expr(self.EP == self.E):
                cute.copy(
                    tiled_g2s_w,
                    tWgW[None, m, None],
                    tWsW[None, m, None, u % self.stages],
                )
            else:
                if tWcW[0, m, 0][0] < self.E:
                    cute.copy(
                        tiled_g2s_w,
                        tWgW[None, m, None],
                        tWsW[None, m, None, u % self.stages],
                    )

    @cute.jit
    def _load_w_only(
        self,
        u,
        mW: cute.Tensor,
        h,
        heads,
        tiled_g2s_w,
        thr_g2s_w,
        tWsW,
        tWcW,
    ):
        """cp.async of weight unit ``u`` without touching ``sX``."""
        SUBS = self.subs
        c = u // (3 * SUBS)
        rem = u - 3 * SUBS * c
        term = rem // SUBS
        sub = rem - term * SUBS
        wt = cute.make_tensor(
            mW.iterator
            + cute.assume(
                cutlass.Int64((term * heads + h) * self.E) * self.D, divby=CHUNK_D
            ),
            cute.make_layout((self.E, self.D), stride=(self.D, 1)),
        )
        gW = cute.local_tile(wt, (self.EP, self.unit_d), (0, c * SUBS + sub))
        tWgW = thr_g2s_w.partition_S(gW)
        for m in cutlass.range_constexpr(cute.size(tWsW, mode=[1])):
            if cutlass.const_expr(self.EP == self.E):
                cute.copy(
                    tiled_g2s_w,
                    tWgW[None, m, None],
                    tWsW[None, m, None, u % self.stages],
                )
            else:
                if tWcW[0, m, 0][0] < self.E:
                    cute.copy(
                        tiled_g2s_w,
                        tWgW[None, m, None],
                        tWsW[None, m, None, u % self.stages],
                    )


def _fake_rows(dtype, cols, align=16):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int(), cols), (cols, 1), assumed_align=align
    )


def _fake_vec(dtype, align=4):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int(),), (1,), assumed_align=align
    )


# tuning hook: {"portable": True} runs the portable kernel on SM100; "sm100_*" keys configure the SM100 kernel, other keys
# override the portable config below
_KNOBS: dict[str, object] = {}
# portable kernel config per compute capability major: keys in two expert slices and registers capped at 128 -> two CTAs per
# SM (one CTA's top-k overlaps the other's MMAs). SM120 (99 KB shared memory per SM) needs 32-wide weight units (~41 KB per
# CTA); route+plan at H=3 T=115600 / H=12 T=28928: RTX PRO 6000 0.503 / 0.503 ms vs 0.551 / 0.553 ms with one CTA per SM;
# H100 (64-wide units) 0.584 / 0.595 ms vs 0.643 / 0.658 ms with 32-wide units.
_PORTABLE_CFG = {
    9: dict(unit_d=64, passes=2, min_blocks=2),
    12: dict(unit_d=32, passes=2, min_blocks=2, topk_batch=4, reuse_frg=True),
}


@functools.cache
def _compiled(
    dim: int,
    experts: int,
    top_k: int,
    normalize: bool,
    rank: bool,
    device_index: int,
    knobs=(),
):
    major, minor = torch.cuda.get_device_capability(device_index)
    return cute.compile(
        _RouterCute(dim, experts, top_k, normalize, rank, **dict(knobs)),
        _fake_rows(cutlass.BFloat16, dim),
        _fake_rows(cutlass.BFloat16, dim),
        _fake_vec(cutlass.Float32),
        _fake_vec(cutlass.Int32),
        _fake_vec(cutlass.Float32),
        _fake_vec(cutlass.Int32),
        _fake_vec(cutlass.Int32),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Float32(1.0),
        cutlass.Float32(1e-12),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )


def supports_route(dim: int, experts: int, top_k: int) -> bool:
    return (
        dim % CHUNK_D == 0
        and dim > 0
        and 1 <= experts <= MAX_EXPERTS
        and 1 <= top_k <= min(experts, 32)
    )


@functools.cache
def _device_info(device_index: int):
    """(compute capability major, SM count) of a device, queried once."""
    props = torch.cuda.get_device_properties(device_index)
    return props.major, props.multi_processor_count


def _route_launch(
    x,
    router3,
    expert_bias,
    top_k,
    route_scale,
    norm_eps,
    normalize,
    counts=None,
    ranks=None,
    idx=None,
    probs=None,
    paired=False,
):
    """Router launch. ``idx`` / ``probs``: optional preallocated flat outputs [T*H*K] (int32 / fp32); returned as [T*H, K]."""
    tokens, heads, dim = x.shape
    experts = router3.shape[2]
    if not supports_route(dim, experts, top_k):
        raise ValueError(
            f"router needs D % {CHUNK_D} == 0, E <= {MAX_EXPERTS}, top_k <= min(E, 32); got D={dim} E={experts} K={top_k}"
        )
    if idx is None:
        idx = torch.empty(tokens * heads * top_k, dtype=torch.int32, device=x.device)
        probs = torch.empty(
            tokens * heads * top_k, dtype=torch.float32, device=x.device
        )
    if tokens == 0:
        return idx.view(-1, top_k), probs.view(-1, top_k)
    rank = counts is not None
    device = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    args = (
        x.contiguous().view(tokens * heads, dim),
        router3.view(-1, dim),
        expert_bias.reshape(-1),
        idx,
        probs,
        counts if rank else idx,
        ranks if rank else idx,
        tokens,
        heads,
        float(route_scale),
        float(norm_eps),
    )
    major, sms = _device_info(device)
    if not paired and major == 9 and not _KNOBS.get("portable") and top_k <= 16:
        from ._route_cute_sm90 import compiled_sm90, select_router_sm90_tactic
        from ._sm90 import _max_ctas

        bm, cm = select_router_sm90_tactic(tokens, heads, sms)
        num_t_tiles = (tokens + bm - 1) // bm
        total_groups = heads * ((num_t_tiles + cm - 1) // cm)
        num_ctas = min(total_groups * cm, _max_ctas(cm, device))
        compiled_sm90(dim, experts, top_k, bool(normalize), rank, bm, cm)(
            *args, num_ctas
        )
        return idx.view(-1, top_k), probs.view(-1, top_k)
    if major == 10 and not _KNOBS.get("portable"):
        from ._route_cute_sm100 import compiled_sm100

        tiles = heads * ((tokens + 127) // 128)
        sm100_knobs = (
            tuple(
                sorted((k[6:], v) for k, v in _KNOBS.items() if k.startswith("sm100_"))
            )
            if _KNOBS
            else ()
        )
        compiled_sm100(dim, experts, top_k, bool(normalize), rank, device, sm100_knobs)(
            *args, min(tiles, sms)
        )
        return idx.view(-1, top_k), probs.view(-1, top_k)
    cfg = dict(_PORTABLE_CFG.get(major, _PORTABLE_CFG[12]))
    if paired and major == 9 and rank and (dim, experts, top_k) == (512, 256, 8):
        cfg.update(passes=1, cache_scores=True, x_bufs=2, use_wgmma=True)
    # The D512, top-8 router spills at the two-CTA register limit. With
    # one CTA per SM all expert keys fit in a single shared-memory pass.
    if major == 12 and rank and (dim, experts, top_k) == (512, 256, 8):
        cfg.update(stages=3, passes=1, min_blocks=1, topk_batch=8, reuse_frg=False)
    cfg.update(
        (k, v)
        for k, v in _KNOBS.items()
        if k != "portable" and not k.startswith("sm100_")
    )
    _compiled(
        dim, experts, top_k, bool(normalize), rank, device, tuple(sorted(cfg.items()))
    )(*args)
    return idx.view(-1, top_k), probs.view(-1, top_k)


def route(x, router3, expert_bias, top_k, route_scale, norm_eps=1e-12, normalize=True):
    """x [T, H, D] bf16, router3 [3, H, E, D] bf16 -> idx [T*H, K] int32 (expert within head), probs [T*H, K] fp32."""
    return _route_launch(
        x, router3, expert_bias, top_k, route_scale, norm_eps, normalize
    )


def route_plan(
    x,
    router3,
    expert_bias,
    top_k,
    route_scale,
    bm,
    norm_eps=1e-12,
    units=False,
    work_cnt=False,
    paired=False,
):
    """:func:`route` with the slot ranks taken by the router (atomics on the per-(head, expert) counts), then the CuTe DSL plan
    from those counts and ranks, all in one :class:`._plan_cute.Workspace` allocation. Returns idx, probs, pos, blk_e, m_max,
    nvb, src, plus optional ``(units, n_units)`` when ``units`` and pre-zeroed ``work_cnt`` when ``work_cnt``."""
    from . import _plan_cute

    tokens, heads, _ = x.shape
    experts = router3.shape[2]
    n, groups = tokens * heads * top_k, heads * experts
    if groups > 65536:
        raise ValueError("the plan supports up to 65536 (head, expert) groups")
    m_max = _plan_cute.max_sorted_rows(n, groups, bm)  # refuse before any launch
    ws = _plan_cute.Workspace(
        n, groups, bm, m_max, x.device, units=units, work_cnt=work_cnt
    )
    idx, probs = _route_launch(
        x,
        router3,
        expert_bias,
        top_k,
        route_scale,
        norm_eps,
        True,
        ws.counts,
        ws.ranks,
        ws.idx,
        ws.probs,
        paired=paired,
    )
    _plan_cute.plan_into(ws, top_k, heads, experts, bm)
    out = (idx, probs, ws.pos, ws.blk_e, m_max, ws.nvb, ws.src)
    if units:
        out = out + (ws.units,)
    if work_cnt:
        out = out + (ws.work_cnt,)
    return out
