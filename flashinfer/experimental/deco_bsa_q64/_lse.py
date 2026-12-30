# SPDX-License-Identifier: Apache-2.0
"""Natural-log normalization statistics for the DeCo Q64 attention epilogue."""

import math

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import Float32, Int64

from flashinfer.cute_dsl.attention.deco_attention.common.mem import gptr
from flashinfer.cute_dsl.attention.deco_attention.constants import RESCALE_THRESHOLD


@cute.jit
def _row_lse(anchor, partial_sum, sink_log2):
    total = partial_sum + cute.arch.shuffle_sync_bfly(partial_sum, offset=1)
    total = total + cute.arch.shuffle_sync_bfly(total, offset=2)
    log2_total = (
        anchor - Float32(RESCALE_THRESHOLD) + cute.math.log2(total, fastmath=True)
    )
    if cutlass.const_expr(sink_log2 is not None):
        high = cute.arch.fmax(log2_total, sink_log2)
        low = cute.arch.fmin(log2_total, sink_log2)
        if high != Float32(-math.inf):
            log2_total = high + cute.math.log2(
                Float32(1.0) + cute.arch.exp2(low - high), fastmath=True
            )
    return log2_total * Float32(math.log(2.0))


@cute.jit
def store_lse(ptr, st, sq, heads, valid_until, a0, a1, l0, l1, sink_log2=None):
    x0 = _row_lse(a0, l0, sink_log2)
    x1 = _row_lse(a1, l1, sink_log2)
    if st.q == 0:
        row = st.qt * 64 + st.warp * 16 + st.g
        base = ptr.toint() + (Int64(st.bb * heads + st.hh) * sq + row) * 4
        if row < valid_until:
            cute.arch.store(gptr(Float32, base), x0)
        if row + 8 < valid_until:
            cute.arch.store(gptr(Float32, base + 32), x1)
