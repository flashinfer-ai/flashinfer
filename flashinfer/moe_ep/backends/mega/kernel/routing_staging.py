# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Copy validated routes into the MegaMoE workspace without mask temporaries."""

from dataclasses import dataclass
from functools import cache
import os
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from ....tensors import EplbRouting


@cache
def _kernel_class():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.quant_stage import (
        _eplb_mapper,
    )

    map_and_record = _eplb_mapper()

    class RouteStager:
        def __init__(self, topk: int, zero_masked_scores: bool):
            self.topk = topk
            self.zero_masked_scores = zero_masked_scores

        @cute.jit
        def __call__(
            self,
            ids: cute.Tensor,
            scores: cute.Tensor,
            ids_out: cute.Tensor,
            scores_out: cute.Tensor,
            stream: cuda.CUstream,
            table: Optional[cute.Tensor] = None,
            counts: Optional[cute.Tensor] = None,
            loads: Optional[cute.Tensor] = None,
            record: Optional[cute.Tensor] = None,
            live: Optional[cute.Tensor] = None,
        ):
            self.kernel(
                ids, scores, ids_out, scores_out, table, counts, loads, record, live
            ).launch(
                grid=((ids.shape[0] * self.topk + 255) // 256, 1, 1),
                block=(256, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            ids: cute.Tensor,
            scores: cute.Tensor,
            ids_out: cute.Tensor,
            scores_out: cute.Tensor,
            table: Optional[cute.Tensor],
            counts: Optional[cute.Tensor],
            loads: Optional[cute.Tensor],
            record: Optional[cute.Tensor],
            live: Optional[cute.Tensor],
        ):
            tid, _, _ = cute.arch.thread_idx()
            block, _, _ = cute.arch.block_idx()
            index = block * 256 + tid
            if index < ids.shape[0] * self.topk:
                row, col = index // self.topk, index % self.topk
                if cutlass.const_expr(table is not None):
                    expert = map_and_record(
                        ids[row, col], row, table, counts, loads, record, live
                    )
                else:
                    expert = cutlass.Int32(ids[row, col])
                if cutlass.const_expr(self.zero_masked_scores):
                    score = cutlass.Float32(0.0)
                    if expert != -1:
                        score = cutlass.Float32(scores[row, col])
                else:
                    score = cutlass.Float32(scores[row, col])
                ids_out[row, col] = expert
                scores_out[row, col] = score

    return RouteStager


@dataclass
class _Entry:
    key: tuple
    inputs: tuple
    arguments: tuple
    compiled: object


_COMPILED: dict[tuple, object] = {}


def stage_routes(
    ids,
    scores,
    ids_out,
    scores_out,
    *,
    workspace,
    use_tvm_ffi: bool = True,
    zero_masked_scores: bool = True,
    eplb_routing: Optional["EplbRouting"] = None,
) -> None:
    """Stage live rows; the caller validates routes and clears the capacity tail."""
    if (
        not ids.is_cuda
        or os.environ.get("FLASHINFER_MEGA_FUSED_STAGE", "1") == "0"
        or scores.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        if eplb_routing is not None:
            raise ValueError("Logical EPLB routes require fused route staging")
        live = ids.shape[0]
        ids_out[:live].copy_(ids.to(torch.int32))
        staged_scores = (
            scores.float().masked_fill(ids == -1, 0) if zero_masked_scores else scores
        )
        scores_out[:live].copy_(staged_scores)
        return
    if ids.numel() == 0:
        return

    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    import cutlass.torch as cutlass_torch

    tables = () if eplb_routing is None else eplb_routing._tensors()
    tensors = (ids, scores, ids_out, scores_out) + tables
    ffi = use_tvm_ffi
    key = (
        ids.shape[1],
        tuple((t.device, t.dtype, tuple(t.stride())) for t in tensors),
        ffi,
        zero_masked_scores,
    )
    entry = getattr(workspace, "_route_staging", None)
    if (
        entry is None
        or entry.key != key
        or any(a is not b for a, b in zip(entry.inputs, tensors, strict=True))
    ):
        compiled = _COMPILED.get(key)
        launch_tensors = tuple(t.reshape(1) if t.ndim == 0 else t for t in tensors)
        arguments = launch_tensors
        if compiled is None or not ffi:
            arguments = tuple(
                cutlass_torch.from_dlpack(t, assumed_align=1).mark_layout_dynamic(
                    leading_dim=t.ndim - 1 if t.stride(-1) == 1 else None
                )
                for t in launch_tensors
            )
        if compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm route staging before CUDA graph capture")
            compiled = cute.compile(
                _kernel_class()(ids.shape[1], zero_masked_scores),
                *arguments[:4],
                cuda.CUstream(torch.cuda.current_stream().cuda_stream),
                *arguments[4:],
                options="--enable-tvm-ffi" if ffi else "",
            )
            _COMPILED[key] = compiled
        entry = _Entry(key, tensors, launch_tensors if ffi else arguments, compiled)
        workspace._route_staging = entry
    entry.compiled(
        *entry.arguments[:4],
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        *entry.arguments[4:],
    )
