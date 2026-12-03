# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Stage validated routes and packed activations into the MegaMoE workspace."""

from dataclasses import dataclass
from functools import cache
import os
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from ....tensors import EplbRouting


@cache
def _kernel_classes():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.quant_stage import (
        _eplb_mapper,
    )

    map_and_record = _eplb_mapper()

    @cute.jit
    def store_route(
        row,
        col,
        ids,
        scores,
        ids_out,
        scores_out,
        table,
        counts,
        loads,
        record,
        live,
        zero_masked_scores: cutlass.Constexpr,
    ):
        if cutlass.const_expr(table is not None):
            expert = map_and_record(
                ids[row, col], row, table, counts, loads, record, live
            )
        else:
            expert = cutlass.Int32(ids[row, col])
        if cutlass.const_expr(zero_masked_scores):
            score = cutlass.Float32(0.0)
            if expert != -1:
                score = cutlass.Float32(scores[row, col])
        else:
            score = cutlass.Float32(scores[row, col])
        ids_out[row, col] = expert
        scores_out[row, col] = score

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
                store_route(
                    row,
                    col,
                    ids,
                    scores,
                    ids_out,
                    scores_out,
                    table,
                    counts,
                    loads,
                    record,
                    live,
                    self.zero_masked_scores,
                )

    @cute.jit
    def aligned_vector(tensor: cute.Tensor) -> cute.Tensor:
        ptr = tensor.iterator
        return cute.make_tensor(
            cute.make_ptr(ptr.dtype, ptr.toint(), ptr.memspace, assumed_align=16),
            tensor.layout,
        )

    class PackedStager(RouteStager):
        @cute.jit
        def __call__(
            self,
            ids: cute.Tensor,
            scores: cute.Tensor,
            ids_out: cute.Tensor,
            scores_out: cute.Tensor,
            stream: cuda.CUstream,
            x: cute.Tensor,
            scales: cute.Tensor,
            x_out: cute.Tensor,
            scales_out: cute.Tensor,
            table: Optional[cute.Tensor] = None,
            counts: Optional[cute.Tensor] = None,
            loads: Optional[cute.Tensor] = None,
            record: Optional[cute.Tensor] = None,
            live: Optional[cute.Tensor] = None,
        ):
            tail = (ids_out.shape[0] - ids.shape[0]) * self.topk
            self.kernel(
                ids,
                scores,
                ids_out,
                scores_out,
                x,
                scales,
                x_out,
                scales_out,
                table,
                counts,
                loads,
                record,
                live,
            ).launch(
                grid=(ids.shape[0] + (tail + 127) // 128, 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            ids: cute.Tensor,
            scores: cute.Tensor,
            ids_out: cute.Tensor,
            scores_out: cute.Tensor,
            x: cute.Tensor,
            scales: cute.Tensor,
            x_out: cute.Tensor,
            scales_out: cute.Tensor,
            table: Optional[cute.Tensor],
            counts: Optional[cute.Tensor],
            loads: Optional[cute.Tensor],
            record: Optional[cute.Tensor],
            live: Optional[cute.Tensor],
        ):
            tid, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()
            if row < ids.shape[0]:
                for group in cutlass.range_constexpr((self.topk + 127) // 128):
                    col = tid + group * 128
                    if col < self.topk:
                        store_route(
                            row,
                            col,
                            ids,
                            scores,
                            ids_out,
                            scores_out,
                            table,
                            counts,
                            loads,
                            record,
                            live,
                            self.zero_masked_scores,
                        )
                src = cute.zipped_divide(x[row, None], (16,))
                dst = cute.zipped_divide(x_out[row, None], (16,))
                copy = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.Uint8, num_bits_per_copy=128
                )
                data = cute.make_rmem_tensor((16,), cutlass.Uint8)
                for chunk in range(tid, x.shape[1] // 16, 128):
                    cute.copy(copy, aligned_vector(src[(None,), (chunk,)]), data)
                    cute.copy(copy, data, aligned_vector(dst[(None,), (chunk,)]))
                for col in range(tid, scales_out.shape[1], 128):
                    scale_byte = cutlass.Uint8(0)
                    if col < scales.shape[1]:
                        scale_byte = scales[row, col]
                    scales_out[row, col] = scale_byte
            else:
                # Tail blocks write only IDs, so they can run beside payload copies.
                tail_index = (row - ids.shape[0]) * 128 + tid
                tail_row = ids.shape[0] + tail_index // self.topk
                if tail_row < ids_out.shape[0]:
                    ids_out[tail_row, tail_index % self.topk] = cutlass.Int32(-1)

    return RouteStager, PackedStager


@dataclass
class _Entry:
    key: tuple
    inputs: tuple
    bindings: tuple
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
        ids.is_cuda
        and os.environ.get("FLASHINFER_MEGA_FUSED_STAGE", "1") != "0"
        and scores.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        if ids.numel() == 0:
            return
        tables = () if eplb_routing is None else eplb_routing._tensors()
        if _launch_stager(
            (ids, scores, ids_out, scores_out) + tables,
            workspace,
            use_tvm_ffi,
            zero_masked_scores,
            allow_copy_fallback=eplb_routing is None,
        ):
            return

    if eplb_routing is not None:
        raise ValueError("Logical EPLB routes require fused route staging")
    live = ids.shape[0]
    ids_out[:live].copy_(ids.to(torch.int32))
    staged_scores = (
        scores.float().masked_fill(ids == -1, 0) if zero_masked_scores else scores
    )
    scores_out[:live].copy_(staged_scores)


def stage_packed_inputs(
    tensors,
    workspace,
    *,
    scale_cols: int,
    use_tvm_ffi: bool = True,
    zero_masked_scores: bool = True,
    eplb_routing: Optional["EplbRouting"] = None,
) -> bool:
    """Copy packed bytes and stage routes. Return False for the copy fallback."""
    x, scales = tensors.hidden_states, tensors.scales
    ids, scores = tensors.topk_ids, tensors.topk_weights
    x_out, scales_out = workspace.x, workspace.x_sf
    ids_out, scores_out = workspace.topk_idx, workspace.topk_weights
    sources = (ids, scores, x, scales)
    destinations = (ids_out, scores_out, x_out, scales_out)
    if (
        os.environ.get("FLASHINFER_MEGA_FUSED_STAGE", "1") == "0"
        or scales is None
        or not x.is_cuda
        or ids.numel() == 0
        or any(t.ndim != 2 or t.device != x.device for t in sources + destinations)
        or ids.shape != scores.shape
        or ids.shape[1] != ids_out.shape[1]
        or ids.shape[1] != scores_out.shape[1]
        or x.shape[0] != ids.shape[0]
        or scales.shape[0] != ids.shape[0]
        or any(t.shape[0] < ids.shape[0] for t in destinations)
        or scores.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or any(t.element_size() != 1 for t in (x, x_out, scales, scales_out))
        or x.shape[1] != x_out.shape[1]
        or x.shape[1] % 16
        or any(
            t.stride(1) != 1 or t.stride(0) % 16 or t.data_ptr() % 16
            for t in (x, x_out)
        )
        or not 0 < scale_cols <= min(scales.shape[1], scales_out.shape[1])
        or not {t.untyped_storage().data_ptr() for t in sources}.isdisjoint(
            t.untyped_storage().data_ptr() for t in destinations
        )
    ):
        return False

    tables = () if eplb_routing is None else eplb_routing._tensors()
    return _launch_stager(
        (ids, scores, ids_out, scores_out, x, scales, x_out, scales_out) + tables,
        workspace,
        use_tvm_ffi,
        zero_masked_scores,
        scale_cols=scale_cols,
        allow_copy_fallback=eplb_routing is None,
    )


def _packed_scale_layout_key(scales: torch.Tensor) -> tuple:
    row_stride, col_stride = scales.stride()
    # Singleton stride canonicalization can change a broadcast row or
    # the unit dimension CuTe infers without an explicit leading column.
    if scales.shape[0] == 1 and (row_stride == 0 or col_stride != 1):
        return (row_stride, col_stride, 1)
    # CuTe specializes broadcast strides and an inferred unit row stride.
    if row_stride == 0 or (row_stride == 1 and col_stride != 1):
        return (row_stride, col_stride)
    return (None, col_stride)


def _launch_stager(
    tensors, workspace, ffi, zero_masked_scores, *, allow_copy_fallback, scale_cols=None
) -> bool:
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    import cutlass.torch as cutlass_torch

    state_attr = "_route_staging" if scale_cols is None else "_packed_staging"
    key = (
        tensors[0].shape[1],
        tuple(
            (
                t.device,
                t.dtype,
                _packed_scale_layout_key(t)
                if scale_cols is not None and i == 5
                else tuple(t.stride()),
            )
            for i, t in enumerate(tensors)
        ),
        ffi,
        zero_masked_scores,
        scale_cols,
    )
    # Track the actual scale stride for the cached byte view.
    bindings = tuple((t.data_ptr(), tuple(t.shape)) for t in tensors)
    if scale_cols is not None:
        bindings += (tuple(tensors[5].stride()),)
    entry = getattr(workspace, state_attr, None)
    if (
        entry is None
        or entry.key != key
        or entry.bindings != bindings
        or any(a is not b for a, b in zip(entry.inputs, tensors, strict=True))
    ):
        compiled = _COMPILED.get(key)
        if compiled is None and torch.cuda.is_current_stream_capturing():
            if allow_copy_fallback:
                return False
            raise RuntimeError("Warm input staging before CUDA graph capture")
        launch_tensors = tuple(t.reshape(1) if t.ndim == 0 else t for t in tensors)
        if scale_cols is not None:
            x, scales, x_out, scales_out = launch_tensors[4:8]
            launch_tensors = (
                *launch_tensors[:4],
                x.view(torch.uint8),
                scales[:, :scale_cols].view(torch.uint8),
                x_out.view(torch.uint8),
                scales_out.view(torch.uint8),
                *launch_tensors[8:],
            )
        arguments = launch_tensors
        if compiled is None or not ffi:
            arguments = tuple(
                cutlass_torch.from_dlpack(t, assumed_align=1).mark_layout_dynamic(
                    leading_dim=t.ndim - 1 if t.stride(-1) == 1 else None
                )
                for t in launch_tensors
            )
        if compiled is None:
            route_stager, packed_stager = _kernel_classes()
            stager = route_stager if scale_cols is None else packed_stager
            compiled = cute.compile(
                stager(tensors[0].shape[1], zero_masked_scores),
                *arguments[:4],
                cuda.CUstream(torch.cuda.current_stream().cuda_stream),
                *arguments[4:],
                options="--enable-tvm-ffi" if ffi else "",
            )
            _COMPILED[key] = compiled
        entry = _Entry(
            key, tensors, bindings, launch_tensors if ffi else arguments, compiled
        )
        setattr(workspace, state_attr, entry)
    entry.compiled(
        *entry.arguments[:4],
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        *entry.arguments[4:],
    )
    return True
