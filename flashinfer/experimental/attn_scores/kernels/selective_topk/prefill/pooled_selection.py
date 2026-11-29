# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Exact selection directly from pooled candidate prefixes."""

import functools
from ...._compile_cache import disk_cached_compile
from .decode_queue_recovery import request_recovery_arguments

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.crossing_precounted_mxfp4 import (
    Crossing,
)


class PooledSelector(Crossing):
    def __init__(
        self,
        k,
        qblock,
        segments,
        pdl=False,
        candidate_cols=0,
        offsets32=False,
        *,
        exhaustive=False,
        dense_record_threads=None,
        dense_skip_emit_guard=False,
        recycle_dense_cursor=False,
        recover_failed_row=False,
    ):
        if k <= 0 or not 1 <= qblock <= 32 or segments not in (1, 2, 4, 8):
            raise ValueError(
                "pooled selection requires positive k, qblock in [1, 32], and 1/2/4/8 segments"
            )
        if candidate_cols and (candidate_cols <= 8 or (candidate_cols - 8) % 16):
            raise ValueError("pooled capacity must be a positive multiple of 16 records")
        super().__init__(
            k,
            cutlass.Float32,
            qblock=qblock,
            precounted=True,
            candidate_cols=candidate_cols,
            offsets32=offsets32,
            compact=qblock <= 4,
            pdl=pdl,
            pooled_segments=segments,
            exhaustive=exhaustive,
            dense_record_threads=dense_record_threads,
            dense_skip_emit_guard=dense_skip_emit_guard,
            recycle_dense_cursor=recycle_dense_cursor,
            recover_failed_row=recover_failed_row,
        )
        # SASS: pooled selection metadata spills at the 32-register launch bound.
        self.minblocks = min(self.minblocks, 1536 // self.threads)

    @cute.jit
    def __call__(
        self,
        source,
        cursors,
        counts,
        starts,
        ends,
        out,
        thresholds,
        samples,
        recovery_queue,
        stream: cuda.CUstream,
    ):
        self.kernel(
            source,
            (counts, cursors),
            starts,
            ends,
            out,
            thresholds,
            samples,
            recovery_queue,
            None,
            None,
        ).launch(
            grid=(out.shape[0], 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.minblocks,
            use_pdl=self.pdl,
        )


@functools.cache
@disk_cached_compile(
    "pooled_selector",
    omit_defaults=(
        "exhaustive",
        "dense_record_threads",
        "dense_skip_emit_guard",
        "recycle_dense_cursor",
        "recover_failed_row",
        "arena_cols",
    ),
)
def compile_pooled_selector(
    k,
    qblock,
    segments,
    pdl=False,
    candidate_cols=0,
    offsets32=False,
    request_recovery=False,
    *,
    exhaustive=False,
    dense_record_threads=None,
    dense_skip_emit_guard=False,
    recycle_dense_cursor=False,
    recover_failed_row=False,
    arena_cols=0,
):
    if request_recovery and qblock != 1:
        raise ValueError("request recovery requires one query row per selector CTA")
    kernel = PooledSelector(
        k,
        qblock,
        segments,
        pdl,
        candidate_cols,
        offsets32,
        exhaustive=exhaustive,
        dense_record_threads=dense_record_threads,
        dense_skip_emit_guard=dense_skip_emit_guard,
        recycle_dense_cursor=recycle_dense_cursor,
        recover_failed_row=recover_failed_row,
    )
    rows = cute.sym_int()
    columns = arena_cols or candidate_cols
    source = cute.runtime.make_fake_tensor(
        cutlass.Int64,
        (rows, columns or cute.sym_int()),
        stride=(columns or cute.sym_int64(), 1),
        assumed_align=16,
    )
    cursors = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (rows, segments + 1), stride_order=(1, 0), assumed_align=16
    )

    def vector(dtype=cutlass.Int32):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (rows,), stride_order=(0,), assumed_align=16
        )

    output = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (rows, k), stride_order=(1, 0), assumed_align=16
    )
    samples = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (rows, cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    queue = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    if request_recovery:
        queue = request_recovery_arguments(queue)
    return cute.compile(
        kernel,
        source,
        cursors,
        vector(),
        vector(),
        vector(),
        output,
        vector(cutlass.Float32),
        samples,
        queue,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
