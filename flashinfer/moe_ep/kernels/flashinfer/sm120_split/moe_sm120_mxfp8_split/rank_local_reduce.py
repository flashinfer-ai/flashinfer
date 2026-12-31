# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Whole-warp BF16 owner reduction with aligned 128-bit global transfers."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, Int32, Int64, dsl_user_op


@dsl_user_op
def load128(addr: Int64, *, loc=None, ip=None):
    value = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l", has_side_effects=False,
        asm_dialect=0, loc=loc, ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), value, [i])) for i in range(4))


@dsl_user_op
def store128(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [x.ir_value(loc=loc, ip=ip) for x in (addr, a, b, c, d)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
        has_side_effects=True, asm_dialect=0, loc=loc, ip=ip,
    )


@cute.jit
def reduce_whole_warp(route_output, peer_row, mapping, key, lane, chunk_base,
                      hidden: cutlass.Constexpr, pool_capacity: cutlass.Constexpr,
                      topk: cutlass.Constexpr, chunk_hidden: cutlass.Constexpr,
                      src_chunk_base=None):
    src_base = chunk_base if cutlass.const_expr(src_chunk_base is None) else src_chunk_base
    offset_dtype: cutlass.Constexpr = (
        Int32 if pool_capacity * (hidden // 4) < (1 << 31) else Int64
    )
    offsets = cute.make_rmem_tensor((topk,), offset_dtype)
    n_valid = Int32(0)
    r0 = offset_dtype(-1)
    r1 = offset_dtype(-1)
    for slot in cutlass.range_constexpr(topk):
        route = mapping[key, slot]
        off = offset_dtype(route) * offset_dtype(hidden // 4)
        offsets[slot] = off
        if route >= Int32(0):
            if n_valid == Int32(0):
                r0 = off
            elif n_valid == Int32(1):
                r1 = off
            n_valid = n_valid + Int32(1)
    route_words = cute.recast_ptr(route_output.iterator, dtype=Int64)
    peer_words = cute.recast_ptr(peer_row.iterator, dtype=Int64)

    # Number of 256-BF16 warp-coalesced 128-bit chunks (e.g. 1280 -> 5, 1024 -> 4).
    n_steps: cutlass.Constexpr[int] = chunk_hidden // 256

    if n_valid == Int32(1):
        # Single-route fast path: issue ALL n_steps LDG.128 in one unrolled burst
        # (no serialized HBM stalls), normalize -0.0 -> +0.0, then STG.128.
        buf = cute.make_rmem_tensor((8, n_steps), cutlass.BFloat16)
        buf_i32 = cute.recast_tensor(buf, Int32)
        for st in cutlass.range_constexpr(n_steps):
            hs = src_base + Int32(st * 256) + lane * Int32(8)
            d0, d1, d2, d3 = load128((route_words + r0 + offset_dtype(hs // 4)).toint())
            buf_i32[0, st] = d0
            buf_i32[1, st] = d1
            buf_i32[2, st] = d2
            buf_i32[3, st] = d3
        for st in cutlass.range_constexpr(n_steps):
            h = chunk_base + Int32(st * 256) + lane * Int32(8)
            for i in cutlass.range_constexpr(8):
                buf[i, st] = (cutlass.Float32(0.0) + cutlass.Float32(buf[i, st])).to(cutlass.BFloat16)
            store128((peer_words + h // 4).toint(),
                     buf_i32[0, st], buf_i32[1, st], buf_i32[2, st], buf_i32[3, st])
    elif n_valid == Int32(2):
        # Two-route fast path (most common multi-route case on EP4):
        # issue pairs of 512-BF16 (4 LDG.128s in flight simultaneously).
        pair_steps: cutlass.Constexpr[int] = n_steps // 2
        rem_step: cutlass.Constexpr[int] = n_steps % 2
        s0 = cute.make_rmem_tensor((8, 2), cutlass.BFloat16)
        s0_i32 = cute.recast_tensor(s0, Int32)
        s1 = cute.make_rmem_tensor((8, 2), cutlass.BFloat16)
        s1_i32 = cute.recast_tensor(s1, Int32)
        for ps in cutlass.range_constexpr(pair_steps):
            for b in cutlass.range_constexpr(2):
                hs = src_base + Int32((ps * 2 + b) * 256) + lane * Int32(8)
                a0, a1, a2, a3 = load128((route_words + r0 + offset_dtype(hs // 4)).toint())
                b0, b1, b2, b3 = load128((route_words + r1 + offset_dtype(hs // 4)).toint())
                s0_i32[0, b] = a0
                s0_i32[1, b] = a1
                s0_i32[2, b] = a2
                s0_i32[3, b] = a3
                s1_i32[0, b] = b0
                s1_i32[1, b] = b1
                s1_i32[2, b] = b2
                s1_i32[3, b] = b3
            for b in cutlass.range_constexpr(2):
                h = chunk_base + Int32((ps * 2 + b) * 256) + lane * Int32(8)
                for i in cutlass.range_constexpr(8):
                    s0[i, b] = (cutlass.Float32(s0[i, b]) + cutlass.Float32(s1[i, b])).to(cutlass.BFloat16)
                store128((peer_words + h // 4).toint(),
                         s0_i32[0, b], s0_i32[1, b], s0_i32[2, b], s0_i32[3, b])
        if cutlass.const_expr(rem_step == 1):
            h = chunk_base + Int32(pair_steps * 512) + lane * Int32(8)
            hs = src_base + Int32(pair_steps * 512) + lane * Int32(8)
            a0, a1, a2, a3 = load128((route_words + r0 + offset_dtype(hs // 4)).toint())
            b0, b1, b2, b3 = load128((route_words + r1 + offset_dtype(hs // 4)).toint())
            s0_i32[0, 0] = a0
            s0_i32[1, 0] = a1
            s0_i32[2, 0] = a2
            s0_i32[3, 0] = a3
            s1_i32[0, 0] = b0
            s1_i32[1, 0] = b1
            s1_i32[2, 0] = b2
            s1_i32[3, 0] = b3
            for i in cutlass.range_constexpr(8):
                s0[i, 0] = (cutlass.Float32(s0[i, 0]) + cutlass.Float32(s1[i, 0])).to(cutlass.BFloat16)
            store128((peer_words + h // 4).toint(),
                     s0_i32[0, 0], s0_i32[1, 0], s0_i32[2, 0], s0_i32[3, 0])
    else:
        # General >=3 routes path: process 2 blocks (512 BF16) per step, issuing
        # 2 routes x 2 blocks = 4 LDG.128s in flight simultaneously.
        pair_steps: cutlass.Constexpr[int] = n_steps // 2
        rem_step: cutlass.Constexpr[int] = n_steps % 2
        values = cute.make_rmem_tensor((8, 2), cutlass.Float32)
        src = cute.make_rmem_tensor((8, 2, 2), cutlass.BFloat16)
        packed = cute.make_rmem_tensor((8, 2), cutlass.BFloat16)
        packed_i32 = cute.recast_tensor(packed, Int32)
        for ps in cutlass.range_constexpr(pair_steps):
            values.fill(cutlass.Float32(0.0))
            for pair in cutlass.range_constexpr((topk + 1) // 2):
                src.fill(cutlass.BFloat16(0.0))
                for b in cutlass.range_constexpr(2):
                    hs = src_base + Int32((ps * 2 + b) * 256) + lane * Int32(8)
                    for item in cutlass.range_constexpr(2):
                        if cutlass.const_expr(pair * 2 + item < topk):
                            route_offset = offsets[pair * 2 + item]
                            if route_offset >= offset_dtype(0):
                                words = cute.recast_tensor(src[None, item, b], Int32)
                                d0, d1, d2, d3 = load128((route_words + route_offset + offset_dtype(hs // 4)).toint())
                                words[0] = d0
                                words[1] = d1
                                words[2] = d2
                                words[3] = d3
                for b in cutlass.range_constexpr(2):
                    for item in cutlass.range_constexpr(2):
                        if cutlass.const_expr(pair * 2 + item < topk):
                            for i in cutlass.range_constexpr(8):
                                values[i, b] += cutlass.Float32(src[i, item, b])
            for b in cutlass.range_constexpr(2):
                h = chunk_base + Int32((ps * 2 + b) * 256) + lane * Int32(8)
                for i in cutlass.range_constexpr(8):
                    packed[i, b] = values[i, b].to(cutlass.BFloat16)
                store128((peer_words + h // 4).toint(),
                         packed_i32[0, b], packed_i32[1, b], packed_i32[2, b], packed_i32[3, b])
        if cutlass.const_expr(rem_step == 1):
            h = chunk_base + Int32(pair_steps * 512) + lane * Int32(8)
            hs = src_base + Int32(pair_steps * 512) + lane * Int32(8)
            values.fill(cutlass.Float32(0.0))
            for pair in cutlass.range_constexpr((topk + 1) // 2):
                src.fill(cutlass.BFloat16(0.0))
                for item in cutlass.range_constexpr(2):
                    if cutlass.const_expr(pair * 2 + item < topk):
                        route_offset = offsets[pair * 2 + item]
                        if route_offset >= offset_dtype(0):
                            words = cute.recast_tensor(src[None, item, 0], Int32)
                            d0, d1, d2, d3 = load128((route_words + route_offset + offset_dtype(hs // 4)).toint())
                            words[0] = d0
                            words[1] = d1
                            words[2] = d2
                            words[3] = d3
                for item in cutlass.range_constexpr(2):
                    if cutlass.const_expr(pair * 2 + item < topk):
                        for i in cutlass.range_constexpr(8):
                            values[i, 0] += cutlass.Float32(src[i, item, 0])
            for i in cutlass.range_constexpr(8):
                packed[i, 0] = values[i, 0].to(cutlass.BFloat16)
            store128((peer_words + h // 4).toint(),
                     packed_i32[0, 0], packed_i32[1, 0], packed_i32[2, 0], packed_i32[3, 0])
