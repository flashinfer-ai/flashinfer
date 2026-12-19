# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTeDSL device kernels for TP communication."""

import functools

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_ptr
from cutlass.cute.typing import AddressSpace
from cuda.bindings import driver as cuda


@dsl_user_op
def publish_flag(flag: Int64, counter: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [flag.ir_value(loc=loc, ip=ip), counter.ir_value(loc=loc, ip=ip)],
        """{
        .reg .u32 next;
        ld.volatile.global.u32 next, [$1];
        add.u32 next, next, 1;
        st.volatile.global.u32 [$1], next;
        st.release.sys.global.u32 [$0], next;
        }""",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wait_flag(flag: Int64, counter: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [flag.ir_value(loc=loc, ip=ip), counter.ir_value(loc=loc, ip=ip)],
        """{
        .reg .pred pending;
        .reg .u32 expected, observed;
        .reg .s32 delta;
        ld.volatile.global.u32 expected, [$1];
        add.u32 expected, expected, 1;
        st.volatile.global.u32 [$1], expected;
        tail_wait_again:
        ld.acquire.sys.global.u32 observed, [$0];
        sub.s32 delta, observed, expected;
        setp.lt.s32 pending, delta, 0;
        @pending bra tail_wait_again;
        }""",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wait_reusable(flag: Int64, counter: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [flag.ir_value(loc=loc, ip=ip), counter.ir_value(loc=loc, ip=ip)],
        """{
        .reg .pred pending;
        .reg .u32 expected, observed;
        .reg .s32 delta;
        ld.volatile.global.u32 expected, [$1];
        tail_reuse_again:
        ld.acquire.sys.global.u32 observed, [$0];
        sub.s32 delta, observed, expected;
        setp.lt.s32 pending, delta, 0;
        @pending bra tail_reuse_again;
        }""",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def add_bf16_pack(dst: Int64, left: Int64, right: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            dst.ir_value(loc=loc, ip=ip),
            left.ir_value(loc=loc, ip=ip),
            right.ir_value(loc=loc, ip=ip),
        ],
        """{
        .reg .b32 a0, a1, a2, a3, b0, b1, b2, b3;
        ld.global.v4.u32 {a0,a1,a2,a3}, [$1];
        ld.global.v4.u32 {b0,b1,b2,b3}, [$2];
        add.rn.bf16x2 a0, a0, b0;
        add.rn.bf16x2 a1, a1, b1;
        add.rn.bf16x2 a2, a2, b2;
        add.rn.bf16x2 a3, a3, b3;
        st.global.v4.u32 [$0], {a0,a1,a2,a3};
        }""",
        "l,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class CuteDslSm120CommFlag:
    def __init__(self, operation, carveout=None):
        self.operation, self.carveout = operation, carveout

    @cute.jit
    def __call__(
        self, flag: cute.Pointer, counter: cute.Pointer, stream: cuda.CUstream
    ):
        self.kernel(
            cute.make_tensor(flag, cute.make_layout((1,))),
            cute.make_tensor(counter, cute.make_layout((1,))),
        ).launch(
            grid=(1, 1, 1),
            block=(1, 1, 1),
            stream=stream,
            preferred_smem_carveout=self.carveout,
        )

    @cute.kernel
    def kernel(self, flag: cute.Tensor, counter: cute.Tensor):
        flag_addr, counter_addr = (
            Int64(flag.iterator.toint()),
            Int64(counter.iterator.toint()),
        )
        if cutlass.const_expr(self.operation == 0):
            publish_flag(flag_addr, counter_addr)
        elif cutlass.const_expr(self.operation == 1):
            wait_flag(flag_addr, counter_addr)
        else:
            wait_reusable(flag_addr, counter_addr)


class CuteDslSm120CommAdd:
    def __init__(self, carveout=None):
        self.carveout = carveout

    @cute.jit
    def __call__(
        self,
        dst: cute.Pointer,
        left: cute.Pointer,
        right: cute.Pointer,
        packs: Int64,
        grid: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(dst, cute.make_layout((1,))),
            cute.make_tensor(left, cute.make_layout((1,))),
            cute.make_tensor(right, cute.make_layout((1,))),
            packs,
        ).launch(
            grid=(grid, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            preferred_smem_carveout=self.carveout,
        )

    @cute.kernel
    def kernel(
        self, dst: cute.Tensor, left: cute.Tensor, right: cute.Tensor, packs: Int64
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        index = Int64(bidx) * Int64(256) + Int64(tidx)
        step = Int64(gdim) * Int64(256)
        while index < packs:
            offset = index * Int64(16)
            add_bf16_pack(
                Int64(dst.iterator.toint()) + offset,
                Int64(left.iterator.toint()) + offset,
                Int64(right.iterator.toint()) + offset,
            )
            index += step


def pointer(address, alignment=4):
    return make_ptr(Uint32, int(address), AddressSpace.gmem, assumed_align=alignment)


@functools.cache
def compiled_flag(operation, carveout=None):
    return cute.compile(
        CuteDslSm120CommFlag(operation, carveout),
        pointer(16),
        pointer(16),
        cuda.CUstream(0),
    )


@functools.cache
def compiled_add(carveout=None):
    return cute.compile(
        CuteDslSm120CommAdd(carveout),
        pointer(16, 16),
        pointer(16, 16),
        pointer(16, 16),
        Int64(1),
        Int32(1),
        cuda.CUstream(0),
    )
