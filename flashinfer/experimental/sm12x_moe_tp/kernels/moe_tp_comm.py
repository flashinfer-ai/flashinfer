# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Packed BF16 PCIe IPC communication helpers."""

import cutlass
import cutlass.cute as cute
from cutlass import dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T
from flashinfer.utils import ceil_div


@dsl_user_op
def gmem_to_rmem(address, *, loc=None, ip=None):
    value = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [address.ir_value()],
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), value, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def rmem_to_gmem(address, a, b, c, d, *, volatile=True, loc=None, ip=None):
    instruction = "st.volatile.global.v4.b32" if volatile else "st.global.v4.b32"
    llvm.inline_asm(
        None,
        [x.ir_value() for x in (address, a, b, c, d)],
        instruction + " [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def add_bf16x2(a, b, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(), b.ir_value()],
            "add.rn.bf16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def encode_zero(word, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [word.ir_value()],
            "{ .reg .b32 lo, hi; .reg .pred p, q; "
            "and.b32 lo, $1, 0xffff; and.b32 hi, $1, 0xffff0000; "
            "setp.eq.u32 p, lo, 0; setp.eq.u32 q, hi, 0; "
            "@p or.b32 lo, lo, 0x8000; @q or.b32 hi, hi, 0x80000000; "
            "or.b32 $0, hi, lo; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def has_zero(a, b, c, d):
    lo = cutlass.Int32(0xFFFF)
    return (
        ((a & lo) == 0)
        | ((a >> 16) == 0)
        | ((b & lo) == 0)
        | ((b >> 16) == 0)
        | ((c & lo) == 0)
        | ((c >> 16) == 0)
        | ((d & lo) == 0)
        | ((d >> 16) == 0)
    )


@dsl_user_op
def add_completion(pointer, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [pointer.toint().ir_value()],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], 1;",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class CuteDslSm120PcieTpComm:
    def __init__(
        self,
        grid_x,
        release_columns,
        power_two_layout,
        world_size=4,
        *,
        collective,
        num_warps=1,
    ):
        assert type(world_size) is int and world_size in (2, 4)
        if collective not in ("all_reduce", "reduce_scatter"):
            raise ValueError("collective must be all_reduce or reduce_scatter")
        self.collective = collective
        self.do_gather = collective == "all_reduce"
        self.check_push_credit = collective == "reduce_scatter"
        self.world_size = world_size
        assert grid_x > 0 and release_columns > 0 and release_columns % 128 == 0
        assert num_warps > 0 and num_warps & (num_warps - 1) == 0
        self.num_warps = num_warps
        self.grid_x = grid_x
        self.release_packs = release_columns // 8
        assert self.release_packs & (self.release_packs - 1) == 0
        self.release_shift = self.release_packs.bit_length() - 1
        self.power_two_layout = power_two_layout

    @cute.jit
    def make_params(self, shared, rank):
        i32 = cutlass.Int32
        rows, row_packs = (
            i32(cute.size(shared, mode=[0])),
            i32(cute.size(shared, mode=[1]) >> 3),
        )
        owner_rows = ceil_div(rows, i32(self.world_size))
        valid_rows = max(i32(0), min(owner_rows, rows - rank * owner_rows))
        last_band = ceil_div(row_packs, i32(self.release_packs)) - i32(1)
        tail_packs = row_packs - last_band * i32(self.release_packs)
        band_packs = min(row_packs, i32(self.release_packs))
        band = cute.FastDivmodDivisorV2(
            rows * band_packs, is_power_of_2=self.power_two_layout
        )
        owned_band = cute.FastDivmodDivisorV2(
            max(valid_rows, i32(1)) * band_packs, is_power_of_2=self.power_two_layout
        )
        tail = cute.FastDivmodDivisorV2(tail_packs, is_power_of_2=self.power_two_layout)
        owner = cute.FastDivmodDivisorV2(
            owner_rows * row_packs, is_power_of_2=self.power_two_layout
        )
        owner_base = (
            rank.to(cutlass.Int64)
            * owner_rows.to(cutlass.Int64)
            * row_packs.to(cutlass.Int64)
        )
        return (
            row_packs,
            rows * row_packs,
            owner_rows,
            valid_rows * row_packs,
            last_band,
            band,
            owned_band,
            tail,
            owner,
            owner_base,
        )

    @cute.jit
    def physical_pack(
        self, virtual, row_base, row_packs, last_band, band_divisor, tail_divisor
    ):
        band, dense = divmod(virtual, band_divisor)
        row, column = cutlass.Int32(0), cutlass.Int32(0)
        if band == last_band:
            row, column = divmod(dense, tail_divisor)
        else:
            row = dense >> self.release_shift
            column = dense & (self.release_packs - 1)
        return (row_base + row) * row_packs + band * self.release_packs + column, band

    @cute.jit
    def push_pack(
        self, routed, shared, peers, stage, rank_stride, rank, index, owner_divisor
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        owner = index // owner_divisor
        target = stage + rank.to(i64) * rank_stride + index.to(i64)
        address = peers[owner].to(i64) + target * i64(16)
        available = cutlass.Boolean(True)
        if cutlass.const_expr(self.check_push_credit):
            if owner != rank:
                a, b, c, d = gmem_to_rmem(address)
                available = (a | b | c | d) == i32(0)
        if available:
            offset = index.to(i64) * i64(16)
            a, b, c, d = gmem_to_rmem(routed.iterator.toint().to(i64) + offset)
            x, y, z, w = gmem_to_rmem(shared.iterator.toint().to(i64) + offset)
            a, b = encode_zero(add_bf16x2(a, x)), encode_zero(add_bf16x2(b, y))
            c, d = encode_zero(add_bf16x2(c, z)), encode_zero(add_bf16x2(d, w))
            rmem_to_gmem(address, a, b, c, d)
        return available

    @cute.jit
    def reduce(self, peers, stage, rank_stride, rank, index, peer, a, b, c, d):
        i32, i64 = cutlass.Int32, cutlass.Int64
        local = peers[rank].to(i64)
        source = stage + index.to(i64)
        blocked = cutlass.Boolean(False)
        for _attempt in cutlass.range_constexpr(self.world_size):
            if peer < i32(self.world_size) and not blocked:
                address = local + (source + peer.to(i64) * rank_stride) * i64(16)
                x, y, z, w = gmem_to_rmem(address)
                if not has_zero(x, y, z, w):
                    if peer == i32(0):
                        a, b, c, d = x, y, z, w
                    else:
                        a, b = add_bf16x2(a, x), add_bf16x2(b, y)
                        c, d = add_bf16x2(c, z), add_bf16x2(d, w)
                    peer += i32(1)
                else:
                    blocked = cutlass.Boolean(True)
        return peer, a, b, c, d, peer == i32(self.world_size)

    @cute.jit
    def clear_input(self, peers, stage, rank_stride, rank, index, source_rank):
        i32, i64 = cutlass.Int32, cutlass.Int64
        offset = stage + index.to(i64) + i64(source_rank) * rank_stride
        rmem_to_gmem(
            peers[rank].to(i64) + offset * i64(16), i32(0), i32(0), i32(0), i32(0)
        )

    @cute.jit
    def fanout(self, peers, stage, rank_stride, rank, index, destination, a, b, c, d):
        i64 = cutlass.Int64
        target = stage + rank.to(i64) * rank_stride + index.to(i64)
        rmem_to_gmem(peers[destination].to(i64) + target * i64(16), a, b, c, d)

    @cute.jit
    def step_reduce(
        self,
        output,
        peers,
        stage,
        rank_stride,
        rank,
        index,
        owner_base,
        peer,
        a,
        b,
        c,
        d,
    ):
        i64 = cutlass.Int64
        peer, a, b, c, d, done = self.reduce(
            peers, stage, rank_stride, rank, index, peer, a, b, c, d
        )
        if done:
            output_index = index.to(i64)
            if cutlass.const_expr(not self.do_gather):
                output_index -= owner_base
            rmem_to_gmem(
                output.iterator.toint().to(i64) + output_index * i64(16),
                a,
                b,
                c,
                d,
                volatile=False,
            )
            if cutlass.const_expr(self.do_gather):
                a, b, c, d = (
                    encode_zero(a),
                    encode_zero(b),
                    encode_zero(c),
                    encode_zero(d),
                )
            for target_rank in cutlass.range_constexpr(self.world_size):
                self.clear_input(peers, stage, rank_stride, rank, index, target_rank)
                if cutlass.const_expr(self.do_gather):
                    if rank != target_rank:
                        self.fanout(
                            peers,
                            stage,
                            rank_stride,
                            rank,
                            index,
                            target_rank,
                            a,
                            b,
                            c,
                            d,
                        )
        return peer, a, b, c, d, done

    @cute.jit
    def try_gather(self, output, peers, stage, rank_stride, rank, index, owner_divisor):
        i32, i64 = cutlass.Int32, cutlass.Int64
        owner = index // owner_divisor
        done = owner == rank
        if owner != rank:
            address = peers[rank].to(i64) + (
                stage + owner.to(i64) * rank_stride + index.to(i64)
            ) * i64(16)
            a, b, c, d = gmem_to_rmem(address)
            if not has_zero(a, b, c, d):
                rmem_to_gmem(
                    output.iterator.toint().to(i64) + index.to(i64) * i64(16),
                    a,
                    b,
                    c,
                    d,
                    volatile=False,
                )
                rmem_to_gmem(address, i32(0), i32(0), i32(0), i32(0))
                done = cutlass.Boolean(True)
        return done

    @cute.jit
    def __call__(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank, params
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        (
            row_packs,
            num_packs,
            owner_rows,
            owned_packs,
            last_band,
            band_div,
            owned_div,
            tail_div,
            owner_div,
            owner_base,
        ) = params
        lane = cute.arch.lane_idx()
        block = cute.arch.block_idx()[0] * i32(self.num_warps) + (
            cute.arch.warp_idx() & i32(self.num_warps - 1)
        )
        workers = i32(self.grid_x * self.num_warps)
        if block < min(workers, ceil_div(num_packs, i32(32))):
            stride = workers * i32(32)
            if cutlass.const_expr(not self.do_gather):
                for pack in cutlass.range(
                    owned_packs + block * i32(32) + lane, owner_rows * row_packs, stride
                ):
                    rmem_to_gmem(
                        output.iterator.toint().to(i64) + pack.to(i64) * i64(16),
                        i32(0),
                        i32(0),
                        i32(0),
                        i32(0),
                        volatile=False,
                    )
            p, r, g = block * i32(32), block * i32(32), block * i32(32)
            if cutlass.const_expr(not self.do_gather):
                g = num_packs
            pd, rd, gd = (
                p + lane >= num_packs,
                r + lane >= owned_packs,
                g + lane >= num_packs,
            )
            call = epoch[0]
            p_ready, r_ready, peer = i32(-1), i32(-1), i32(0)
            ra, rb, rc, rv = i32(0), i32(0), i32(0), i32(0)
            stage = i64(epoch[3] & i32(1)) * i64(self.world_size) * rank_stride
            while p < num_packs or r < owned_packs or g < num_packs:
                if p < num_packs:
                    if not pd:
                        index, band = self.physical_pack(
                            p + lane, i32(0), row_packs, last_band, band_div, tail_div
                        )
                        if p_ready != band:
                            observed = cute.arch.load(
                                ready.iterator + band, i32, sem="relaxed", scope="gpu"
                            )
                            if observed == call:
                                confirmed = cute.arch.load(
                                    ready.iterator + band,
                                    i32,
                                    sem="acquire",
                                    scope="gpu",
                                )
                                if confirmed == call:
                                    p_ready = band
                        if p_ready == band:
                            pd = self.push_pack(
                                routed,
                                shared,
                                peers,
                                stage,
                                rank_stride,
                                rank,
                                index,
                                owner_div,
                            )
                    if cute.arch.vote_ballot_sync(pd).to(
                        cutlass.Uint32
                    ) == cutlass.Uint32(0xFFFFFFFF):
                        p += stride
                        pd = p + lane >= num_packs
                if r < owned_packs:
                    if not rd:
                        index, band = self.physical_pack(
                            r + lane,
                            rank * owner_rows,
                            row_packs,
                            last_band,
                            owned_div,
                            tail_div,
                        )
                        if r_ready != band:
                            observed = cute.arch.load(
                                ready.iterator + band, i32, sem="relaxed", scope="gpu"
                            )
                            if observed == call:
                                confirmed = cute.arch.load(
                                    ready.iterator + band,
                                    i32,
                                    sem="acquire",
                                    scope="gpu",
                                )
                                if confirmed == call:
                                    r_ready = band
                        if r_ready == band:
                            peer, ra, rb, rc, rv, rd = self.step_reduce(
                                output,
                                peers,
                                stage,
                                rank_stride,
                                rank,
                                index,
                                owner_base,
                                peer,
                                ra,
                                rb,
                                rc,
                                rv,
                            )
                    if cute.arch.vote_ballot_sync(rd).to(
                        cutlass.Uint32
                    ) == cutlass.Uint32(0xFFFFFFFF):
                        r += stride
                        rd = r + lane >= owned_packs
                        peer = i32(0)
                if cutlass.const_expr(self.do_gather):
                    if g < num_packs and g < p:
                        if not gd:
                            index, band = self.physical_pack(
                                g + lane,
                                i32(0),
                                row_packs,
                                last_band,
                                band_div,
                                tail_div,
                            )
                            gd = self.try_gather(
                                output,
                                peers,
                                stage,
                                rank_stride,
                                rank,
                                index,
                                owner_div,
                            )
                        if cute.arch.vote_ballot_sync(gd).to(
                            cutlass.Uint32
                        ) == cutlass.Uint32(0xFFFFFFFF):
                            g += stride
                            gd = g + lane >= num_packs
