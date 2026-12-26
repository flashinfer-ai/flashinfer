"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.


Host side of the experimental SM120 BF16 prefill QSA backend: scratch buffers,
compilation and the call.
"""

from __future__ import annotations

import functools
import threading
from typing import Any, Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr

from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from ...utils import get_compute_capability
from . import attention, prep, primitives, support
from .attention import GroupedAttention
from .prep import OrderPerm, UnionPrep
from .support import ALIGNMENT, GROUP_ROWS, MAX_GROUP_BLOCKS, NUM_KV_HEADS

_SOURCE_FILES = tuple(m.__file__ for m in (attention, prep, primitives, support)) + (
    __file__,
)

# The pointer arguments of the launch sequence, in order, with their element types and
# alignment: the call's tensors, then the scratch buffers (``mask`` twice, as 32-bit and
# as 64-bit words).
_CALL_ARGS = (
    ("q", cutlass.BFloat16, ALIGNMENT),
    ("kv", cutlass.BFloat16, ALIGNMENT),
    ("output_gate", cutlass.BFloat16, ALIGNMENT),
    ("out", cutlass.BFloat16, ALIGNMENT),
    ("logical_indices", cutlass.Int32, 4),
    ("block_table", cutlass.Int32, 4),
    ("token_to_req", cutlass.Int32, 4),
)
_SCRATCH_ARGS = (
    ("count", cutlass.Int32, ALIGNMENT),
    ("cache_row", cutlass.Int32, ALIGNMENT),
    ("mask", cutlass.Int32, ALIGNMENT),
    ("mask", cutlass.Int64, ALIGNMENT),
    ("order", cutlass.Int32, ALIGNMENT),
    ("perm", cutlass.Int64, ALIGNMENT),
    ("next", cutlass.Int32, ALIGNMENT),
)


def scratch_shapes(groups: int) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Shape and dtype of the scratch buffers for ``groups`` groups of 16 rows. A smaller
    batch uses the front of each buffer."""
    return {
        "count": ((groups,), torch.int32),
        "cache_row": ((groups, MAX_GROUP_BLOCKS), torch.int32),
        "mask": ((groups, MAX_GROUP_BLOCKS), torch.int64),
        "order": ((groups * NUM_KV_HEADS,), torch.int32),
        "perm": ((groups,), torch.int64),
        "next": ((1,), torch.int32),
    }


class _LaunchSequence:
    """The three kernels in order. Every size is a run-time argument, so one compiled
    sequence serves every batch."""

    def __init__(self, num_sms: int):
        self.union_prep = UnionPrep()
        self.order_perm = OrderPerm()
        self.attention = GroupedAttention(num_sms)

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        kv: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        tokens: cute.Pointer,
        table: cute.Pointer,
        requests: cute.Pointer,
        count: cute.Pointer,
        cache_row: cute.Pointer,
        mask32: cute.Pointer,
        mask64: cute.Pointer,
        order: cute.Pointer,
        perm: cute.Pointer,
        next_item: cute.Pointer,
        rows: cutlass.Int32,
        columns: cutlass.Int32,
        num_requests: cutlass.Int32,
        pages: cutlass.Int32,
        num_blocks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        groups = (rows + GROUP_ROWS - 1) // GROUP_ROWS
        blocks = MAX_GROUP_BLOCKS
        mTok = cute.make_tensor(
            tokens, cute.make_layout((rows, columns), stride=(columns, 1))
        )
        mTable = cute.make_tensor(
            table, cute.make_layout((num_requests, pages), stride=(pages, 1))
        )
        mReq = cute.make_tensor(requests, cute.make_layout((rows,)))
        mCount = cute.make_tensor(count, cute.make_layout((groups,)))
        mCacheRow = cute.make_tensor(
            cache_row, cute.make_layout((groups, blocks), stride=(blocks, 1))
        )
        mMask32 = cute.make_tensor(
            mask32, cute.make_layout((groups, blocks, 2), stride=(blocks * 2, 2, 1))
        )
        mMask = cute.make_tensor(
            mask64, cute.make_layout((groups, blocks), stride=(blocks, 1))
        )
        mOrder = cute.make_tensor(order, cute.make_layout((groups * NUM_KV_HEADS,)))
        mPerm = cute.make_tensor(perm, cute.make_layout((groups,)))
        mNext = cute.make_tensor(next_item, cute.make_layout((1,)))
        self.union_prep(
            mTok, mTable, mReq, num_blocks, mCount, mCacheRow, mMask32, mNext, stream
        )
        self.order_perm(mCount, mMask, mPerm, mOrder, stream)
        self.attention(
            q,
            kv,
            gate,
            out,
            rows,
            mCount,
            mCacheRow,
            mMask,
            mOrder,
            mPerm,
            mNext,
            stream,
        )


def _current_stream(device: torch.device) -> Any:
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


@functools.cache
def _load_kernels(num_sms: int) -> Callable[..., Any]:
    """The launch sequence, from FlashInfer's on-disk CuTe DSL cache or compiled."""
    # The compiled function takes raw addresses. Compilation only uses their types.
    pointers = [
        make_ptr(dtype, 0, cute.AddressSpace.gmem, assumed_align=alignment)
        for _, dtype, alignment in _CALL_ARGS + _SCRATCH_ARGS
    ]
    return build_and_load_cute_dsl_kernel(
        "sm120_bf16_prefill_qsa",
        f"launch_sms{num_sms}",
        lambda: cute.compile(
            _LaunchSequence(num_sms),
            *pointers,
            1,
            1,
            1,
            1,
            1,
            cuda.CUstream(0),
            options="--enable-tvm-ffi",
        ),
        extra_key_files=_SOURCE_FILES,
    )


class _Workspace:
    """Scratch buffers of one device, for up to ``max_rows`` rows."""

    def __init__(self, max_rows: int, device: torch.device):
        self.max_rows = max_rows
        groups = (max_rows + GROUP_ROWS - 1) // GROUP_ROWS
        self.buffers = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, (shape, dtype) in scratch_shapes(groups).items()
        }
        self.addresses = tuple(
            self.buffers[name].data_ptr() for name, _, _ in _SCRATCH_ARGS
        )


# By device index. A replaced workspace stays in the list: a captured CUDA graph may
# still use it.
_WORKSPACES: dict[int, list[_Workspace]] = {}
_LOCK = threading.Lock()


def _workspace(rows: int, device: torch.device) -> _Workspace:
    with _LOCK:
        existing = _WORKSPACES.setdefault(device.index, [])
        if not existing or existing[-1].max_rows < rows:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "sm120_bf16_prefill: scratch buffers are allocated by the first "
                    "call, and again by a call with more rows than any before it. That "
                    "cannot happen inside a CUDA graph capture: call the function once "
                    f"with {rows} or more rows first."
                )
            existing.append(_Workspace(rows, device))
        return existing[-1]


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None,
    *,
    output_gate: torch.Tensor | None,
    sm_scale: float | None = None,
    kv_row_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """See ``flashinfer.sparse.qsa_sparse_paged_attention``; the limits of this backend
    are in this directory's README.md."""
    device = q.device
    if device.type != "cuda":
        raise ValueError(
            f"sm120_bf16_prefill: q must be on a CUDA device, got {device}"
        )
    arch = get_compute_capability(device)
    if arch not in support.SUPPORTED_ARCHS:
        raise ValueError(
            f"sm120_bf16_prefill: needs an SM120 GPU, got sm_{arch[0]}{arch[1]}"
        )
    if out is None:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    support.check_arguments(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        out,
        output_gate,
        sm_scale,
        kv_row_scales,
    )
    assert output_gate is not None  # check_arguments requires it
    rows = q.shape[0]
    if rows == 0:
        return out
    with torch.cuda.device(device):
        workspace = _workspace(rows, device)
        launch = _load_kernels(
            torch.cuda.get_device_properties(device).multi_processor_count
        )
        launch(
            q.data_ptr(),
            k_cache.data_ptr(),
            output_gate.data_ptr(),
            out.data_ptr(),
            logical_indices.data_ptr(),
            block_table.data_ptr(),
            token_to_req.data_ptr(),
            *workspace.addresses,
            rows,
            logical_indices.shape[1],
            block_table.shape[0],
            block_table.shape[1],
            k_cache.shape[0],
            _current_stream(device),
        )
    return out
