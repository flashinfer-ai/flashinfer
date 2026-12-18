# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import cutlass
from cutlass.cutlass_dsl import Float32, dsl_user_op, T
from cutlass._mlir.dialects import llvm


@dsl_user_op
def _max_bf16x2(a: cutlass.Uint32, b: cutlass.Uint32, *, loc=None, ip=None):
    """Keep the scalar fmax path's NaN propagation in both BF16 halves."""
    return cutlass.Uint32(llvm.inline_asm(T.i32(), [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)], 'max.NaN.bf16x2 $0, $1, $2;', '=r,r,r', has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _bits_as_f32(bits: cutlass.Uint32, *, loc=None, ip=None):
    return Float32(llvm.bitcast(T.f32(), bits.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))
