# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Exact selection directly from pooled candidate prefixes."""

import dataclasses
import functools
import hashlib
import inspect
import sys
from pathlib import Path
from ...._compile_cache import disk_cached_compile
from .decode_queue_recovery import request_recovery_arguments

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from ..api import DTYPES
from .bank_local_index import scored_output_layout
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.crossing_precounted_mxfp4 import (
    Crossing,
)


def _callback_source_digest(target):
    path_str = inspect.getsourcefile(target)
    if not path_str:
        return None
    path = Path(path_str).resolve()
    if not path.is_file():
        return None
    from ....prims_ts.attn_score_compile_cache import _decode_source_files

    if str(path) in _decode_source_files():
        return "decode_sources"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _boundary_scores_spec(callback):
    """Describe a boundary-score callback by stable identity and configuration.

    Returns ``callback`` unchanged when its identity, configuration or source
    cannot be keyed without process-local state, so persistent caching fails
    closed instead of risking a stale or wrong hit.
    """
    if callback is None:
        return None
    if isinstance(callback, functools.partial):
        inner = _boundary_scores_spec(callback.func)
        if inner is callback.func:
            return callback
        return (
            "partial",
            inner,
            callback.args,
            tuple(sorted(callback.keywords.items())),
        )
    spec = getattr(callback, "compile_spec", dataclasses.MISSING)
    if spec is not dataclasses.MISSING:
        target = inspect.unwrap(callback)
        if inspect.isfunction(target):
            source = _callback_source_digest(target)
            identity = (target.__module__, target.__qualname__)
        else:
            cls = type(callback)
            source = _callback_source_digest(cls)
            identity = (cls.__module__, cls.__qualname__)
        if source is None:
            return callback
        return ("spec", identity, source, spec)
    if dataclasses.is_dataclass(callback) and not isinstance(callback, type):
        source = _callback_source_digest(type(callback))
        if source is None:
            return callback
        return ("dataclass", source, callback)
    if inspect.isfunction(callback):
        fn = inspect.unwrap(callback)
        if (
            not inspect.isfunction(fn)
            or fn.__closure__
            or fn.__name__ == "<lambda>"
            or "<locals>" in fn.__qualname__
        ):
            return callback
        resolved = sys.modules.get(fn.__module__)
        for part in fn.__qualname__.split("."):
            resolved = getattr(resolved, part, None)
        if resolved is not callback and resolved is not fn:
            return callback
        source = _callback_source_digest(fn)
        if source is None:
            return callback
        return (
            "function",
            fn.__module__,
            fn.__qualname__,
            source,
            fn.__defaults__,
            tuple(sorted((fn.__kwdefaults__ or {}).items())),
        )
    return callback


class PooledSelector(Crossing):
    variant_name = "pooled_selector"

    def __init__(
        self,
        k,
        qblock,
        segments,
        pdl=False,
        candidate_cols=0,
        offsets32=False,
        *,
        recover_failed_row=False,
        with_scores=False,
        det_capacity=0,
        sort=True,
        boundary_scores=None,
    ):
        if k <= 0 or k % 4 != 0 or not 1 <= qblock <= 32 or segments not in (1, 2, 4, 8):
            raise ValueError(
                "pooled selection requires positive multiple-of-4 k, qblock in [1, 32], and 1/2/4/8 segments"
            )
        if candidate_cols and (candidate_cols <= 8 or (candidate_cols - 8) % 16):
            raise ValueError("pooled capacity must be a positive multiple of 16 records")
        if det_capacity and not recover_failed_row:
            raise ValueError("deterministic pooled selection requires queued recovery")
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
            recover_failed_row=recover_failed_row,
            with_scores=with_scores,
            det_capacity=det_capacity,
            sort=sort,
        )
        # SASS: pooled selection metadata spills at the 32-register launch bound.
        self.minblocks = min(self.minblocks, 1536 // self.threads)
        self.boundary_scores = boundary_scores

    @property
    def compile_spec(self):
        return tuple(
            (
                name,
                _boundary_scores_spec(value) if name == "boundary_scores" else value,
            )
            for name, value in sorted(vars(self).items())
        )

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
        scores, score_ready = None, None
        if cutlass.const_expr(self.with_scores):
            out, scores, score_ready = out
        self.kernel(
            source,
            (counts, cursors),
            starts,
            ends,
            out,
            thresholds,
            samples,
            recovery_queue,
            scores,
            score_ready,
        ).launch(
            grid=(out.shape[0], 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.minblocks,
            use_pdl=self.pdl,
        )


@functools.lru_cache(maxsize=128)
@disk_cached_compile(
    "pooled_selector",
    omit_defaults=(
        "recover_failed_row",
        "arena_cols",
        "score_dtype",
        "det_capacity",
        "sort",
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
    recover_failed_row=False,
    arena_cols=0,
    score_dtype=None,
    det_capacity=0,
    sort=True,
):
    """Compile the K3 selector over pooled candidate arenas.

    Pooled token IDs must stay below ``2**20``: the selection metadata packs
    each cached ID with its histogram bucket into one 32-bit word.
    """
    if request_recovery and qblock != 1:
        raise ValueError("request recovery requires one query row per selector CTA")
    columns = arena_cols or candidate_cols
    if columns and (columns <= 8 or (columns - 8) % 16):
        raise ValueError("pooled capacity must be a positive multiple of 16 records")
    kernel = PooledSelector(
        k,
        qblock,
        segments,
        pdl,
        candidate_cols,
        offsets32,
        recover_failed_row=recover_failed_row,
        with_scores=score_dtype is not None,
        det_capacity=det_capacity,
        sort=sort,
    )
    rows = cute.sym_int()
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

    # The launch covers the output rows; a shorter step binds a prefix of them
    # while the arenas and per-row metadata keep their prepared capacity.
    output = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), k), stride_order=(1, 0), assumed_align=16
    )
    if score_dtype is not None:
        output = scored_output_layout(output, vector(), DTYPES[score_dtype])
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
