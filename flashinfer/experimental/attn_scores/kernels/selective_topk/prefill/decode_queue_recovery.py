# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Request-queue helpers shared by selection and the persistent recovery kernel."""

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

@cute.jit
def enqueue_request(row, next_n, marks, request_queue):
    request = row // next_n
    prior = cute.arch.atomic_cas(
        (marks.iterator + request).llvm_ptr,
        cmp=cutlass.Int32(0), val=cutlass.Int32(1), sem="relaxed", scope="gpu",
    )
    if prior == 0:
        slot = cute.arch.atomic_add(
            request_queue.iterator.llvm_ptr, cutlass.Int32(1),
            sem="relaxed", scope="gpu",
        )
        request_queue[slot + 1] = request


def request_recovery_arguments(row_queue):
    """Use independent request extents for the optional selector queue ABI."""
    def vector():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16,
        )
    return row_queue, vector(), vector(), cutlass.Int32(0)
