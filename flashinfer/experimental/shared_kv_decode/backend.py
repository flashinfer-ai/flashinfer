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
"""

from __future__ import annotations

import math

import torch

from ...utils import (
    _check_workspace_buffer_alignment,
    _unpack_paged_kv_cache,
    check_shape_dtype_device,
    get_compute_capability,
    get_device_properties,
)
from .jit import get_shared_kv_decode_module

_INT_MAX = 2**31 - 1


def _pages_per_split(batch, width, page_size, kv_heads, dim, num_sms, max_splits):
    # Even with maximal sharing there is independent work for each cohort
    # of 32 requests and KV head. Aim for at least one wave (two for D64).
    # Bound the reduction depth for long contexts.
    parallel = ((batch + 31) // 32) * kv_heads
    target = num_sms * (128 // dim)
    tokens = min(512, max(64, width * page_size * parallel // target))
    tokens = 1 << (tokens.bit_length() - 1)
    pages = max(4, tokens // page_size)
    # Coarsen by whole tiles. At most max_splits partial records per
    # query head will be written even on a fully disjoint batch.
    factor = (width + pages * max_splits - 1) // (pages * max_splits)
    return pages * factor


def _cache(paged_kv_cache, layout):
    if isinstance(paged_kv_cache, tuple):
        if len(paged_kv_cache) != 2:
            raise ValueError("paged_kv_cache must be a (K, V) pair")
    elif not isinstance(paged_kv_cache, torch.Tensor) or (
        paged_kv_cache.ndim not in (4, 5) or paged_kv_cache.size(1) != 2
    ):
        raise ValueError("packed paged_kv_cache must have a K/V axis of length two")
    k, v = _unpack_paged_kv_cache(paged_kv_cache, layout)
    if layout == "HND":
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    return k, v


def _check_table(table, lengths, device, batch, width):
    if isinstance(table, tuple):
        if lengths is not None or len(table) != 3:
            raise ValueError(
                "CSR needs (indptr, indices, last_page_len) without seq_lens"
            )
        indptr, indices, last = table
        for name, t, shape in (
            ("indptr", indptr, (batch + 1,)),
            ("indices", indices, None),
            ("last_page_len", last, (batch,)),
        ):
            check_shape_dtype_device(t, shape, torch.int32, device, name)
            if t.ndim != 1 or not t.is_contiguous():
                raise ValueError(f"{name} must be a contiguous vector")
        if indices.numel() > _INT_MAX:
            raise ValueError("indices exceeds int32 indexing bounds")
        return indices, last, indptr, width

    if lengths is None:
        raise ValueError("seq_lens is required for a dense page table")
    check_shape_dtype_device(table, None, torch.int32, device, "block_tables")
    check_shape_dtype_device(lengths, (batch,), torch.int32, device, "seq_lens")
    if (
        table.ndim != 2
        or table.size(0) != batch
        or not 0 < table.size(1) <= width
        or table.stride(-1) != 1
    ):
        raise ValueError(
            f"block_tables must have {batch} rows, 1..{width} columns and unit last stride"
        )
    if not lengths.is_contiguous():
        raise ValueError("seq_lens must be contiguous")
    return table, lengths, None, table.size(1)


def _check_disjoint(buffer, *tensors):
    # Bound strided tensor storage without host reads of device data. Allow
    # disjoint slices of a larger arena to back inputs and the workspace.
    start, stop = buffer
    for tensor in tensors:
        if tensor is None or tensor.data_ptr() >= stop:
            continue
        last = sum(
            (size - 1) * stride
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        )
        if tensor.data_ptr() + (last + 1) * tensor.element_size() > start:
            raise ValueError(
                "workspace_buffer must be disjoint from inputs and outputs"
            )


class SharedPagedDecode:
    """A fixed-capacity device schedule with private scratch shared by its runs."""

    def __init__(
        self,
        query,
        paged_kv_cache,
        block_tables,
        seq_lens,
        *,
        max_pages_per_seq,
        kv_layout,
        q_len_per_req,
        sm_scale,
        workspace_buffer,
        fixed_split_size,
    ):
        if kv_layout not in ("NHD", "HND"):
            raise ValueError("kv_layout must be NHD or HND")
        if type(q_len_per_req) is not int or not 1 <= q_len_per_req <= 8:
            raise ValueError("q_len_per_req must be an integer in [1, 8]")
        if (
            query.ndim != 3
            or not query.is_cuda
            or query.dtype not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError("query must be a 3D CUDA float16 or bfloat16 tensor")
        if max_pages_per_seq is None:
            if isinstance(block_tables, tuple):
                raise ValueError("max_pages_per_seq is required for CSR preparation")
            if block_tables.ndim != 2:
                raise ValueError("block_tables must be a 2D tensor")
            max_pages_per_seq = block_tables.size(1)
        if type(max_pages_per_seq) is not int or max_pages_per_seq <= 0:
            raise ValueError("max_pages_per_seq must be a positive integer")
        self._device = query.device
        self._dtype = query.dtype
        self._batch = query.size(0) // q_len_per_req
        self._width = max_pages_per_seq
        self._layout = kv_layout
        self._q_len = q_len_per_req
        _check_table(block_tables, seq_lens, self._device, self._batch, self._width)
        k, v = _cache(paged_kv_cache, kv_layout)
        self._q_shape, self._kv_shape = query.shape, k.shape
        self._check_data(query, k, v)

        num_pages, page_size, kv_heads, dim = k.shape
        tokens, heads, q_dim = query.shape
        if (
            min(*k.shape, *query.shape) <= 0
            or heads % kv_heads
            or tokens != self._batch * self._q_len
        ):
            raise ValueError(
                "expected nonempty inputs, batch * q_len_per_req queries and integral GQA groups"
            )
        if dim not in (64, 128) or q_dim != dim:
            raise ValueError("matching head dimensions of 64 or 128 are required")
        if page_size > 128 or page_size & (page_size - 1):
            raise ValueError("page_size must be a power of two between 1 and 128")
        packed = heads // kv_heads * self._q_len
        if packed > 64:
            raise ValueError(
                "q_len_per_req times the GQA group size must be at most 64"
            )
        self._scale = dim**-0.5 if sm_scale is None else float(sm_scale)
        f32 = torch.finfo(torch.float32)
        if not f32.tiny <= self._scale <= f32.max / math.log2(math.e):
            raise ValueError(
                "sm_scale must be finite, positive and representable in base-2 FP32"
            )

        num_rows = tokens * heads
        bytes_per_split = num_rows * (dim + 2) * 4
        if workspace_buffer is None:
            max_splits = max(1, (128 << 20) // bytes_per_split)
        else:
            check_shape_dtype_device(
                workspace_buffer, None, torch.uint8, self._device, "workspace_buffer"
            )
            _check_workspace_buffer_alignment(workspace_buffer, "workspace_buffer")
            if workspace_buffer.ndim != 1 or not workspace_buffer.is_contiguous():
                raise ValueError("workspace_buffer must be a contiguous byte vector")
            max_splits = workspace_buffer.numel() // bytes_per_split
            if max_splits < 1:
                raise ValueError(
                    f"workspace_buffer needs at least {bytes_per_split} bytes"
                )

        num_sms = get_device_properties(self._device).multi_processor_count
        if fixed_split_size is None:
            pages = _pages_per_split(
                self._batch, self._width, page_size, kv_heads, dim, num_sms, max_splits
            )
        else:
            # The causal mask only needs to look one split ahead.
            if (
                type(fixed_split_size) is not int
                or fixed_split_size < 1
                or fixed_split_size * page_size < q_len_per_req
            ):
                raise ValueError(
                    "fixed_split_size must be a positive integer in pages "
                    "covering at least q_len_per_req tokens"
                )
            pages = min(fixed_split_size, self._width)
        splits = (self._width + pages - 1) // pages
        if splits > max_splits:
            raise ValueError(
                f"fixed_split_size needs {splits * bytes_per_split} scratch bytes"
            )
        rows = min(32, 64 // packed)
        # Compare up to 64 columns in a pair. For small pages a column
        # covers several page IDs, still requiring an exact match on each.
        # A full column holds at least eight keys for the causal mask.
        self._adaptive = (
            fixed_split_size is None
            and (
                (pages <= 32 and page_size >= 8)
                or (32 < pages <= 512 and not pages & (pages - 1))
            )
            and pages * page_size >= 256
            and min(self._batch, rows, splits) > 1
        )
        # A short final interval can contain the switch from a shared
        # prefix to private tails. Offer it a second slot when the caller's
        # existing budget permits a cut, even at an odd initial split count.
        if (
            self._adaptive
            and splits % 2
            and splits < max_splits
            and splits * pages * page_size <= _INT_MAX
        ):
            splits += 1
        slots = self._batch * splits
        if (
            self._batch > 65535 * 32
            or max(self._width, pages) * page_size > _INT_MAX - 31
            or num_pages > _INT_MAX
            or num_rows > _INT_MAX - 3
            or slots * max(32, pages, kv_heads) > _INT_MAX
        ):
            raise ValueError(
                "declared capacity exceeds the scheduler's indexing bounds"
            )
        if get_compute_capability(self._device)[0] < 8:
            raise ValueError("shared paged decode requires SM80 or newer")
        with torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare the runner before CUDA graph capture")
            self._module = get_shared_kv_decode_module()

        self._blocks = min(slots * kv_heads, 8 * num_sms)

        def allocate(*shape, dtype=torch.int32):
            return torch.empty(shape, device=self._device, dtype=dtype)

        # The bound is one tile per live (request, split), even when nothing
        # is shared. Reserve addresses once for all future graphs and layers.
        self._metadata = (
            allocate(1),  # tile count
            allocate(slots, 4),  # tile headers
            allocate(slots, rows),  # scatter rows
            allocate(slots, pages),  # page snapshot
            allocate(self._batch, splits),  # validity and token counts
        )
        # A pair can choose its own request order. Smaller cohorts and
        # one-request tiles have no use for the cross-warp pass.
        self._order = (
            allocate(splits, self._batch) if self._batch > 32 and rows > 1 else None
        )
        size = bytes_per_split * splits
        self._external = None
        if workspace_buffer is None:
            workspace_buffer = allocate(size, dtype=torch.uint8)
        else:
            ptr = workspace_buffer.data_ptr()
            self._external = (ptr, ptr + size)
            _check_disjoint(self._external, query, k, v)
        workspace = workspace_buffer[:size].view(torch.float32)
        offset = num_rows * splits * dim
        self._partial = workspace[:offset].view(num_rows, splits, dim)
        self._stats = workspace[offset:].view(num_rows, splits, 2)
        self.plan(block_tables, seq_lens)

    @property
    def workspace_bytes(self) -> int:
        """Bytes used by schedule and scratch, excluding unused external capacity."""
        return sum(
            t.nbytes
            for t in (*self._metadata, self._partial, self._stats, self._order)
            if t is not None
        )

    def _check_data(self, q, k, v):
        check_shape_dtype_device(q, self._q_shape, self._dtype, self._device, "query")
        check_shape_dtype_device(k, self._kv_shape, self._dtype, self._device, "K")
        check_shape_dtype_device(v, self._kv_shape, self._dtype, self._device, "V")
        if (
            q.stride(-1) != 1
            or q.stride(1) != q.size(-1)
            or q.stride(0) % 2
            or q.data_ptr() % 4
        ):
            raise ValueError("query needs contiguous heads and 4-byte aligned rows")
        if (
            k.stride() != v.stride()
            or k.stride(-1) != 1
            or any(s % 8 for s in k.stride()[:-1])
            or k.data_ptr() % 16
            or v.data_ptr() % 16
        ):
            raise ValueError(
                "K and V need equal strides, a contiguous head dimension and 16-byte aligned vectors"
            )

    def plan(self, block_tables, seq_lens=None) -> None:
        """Snapshot new page IDs and lengths on the current stream, once per step.

        Use a dense table plus lengths, or pass the (indptr, indices,
        last_page_len) tuple alone. Batch size is fixed. The width may
        shrink or grow within capacity. Capture fixes input addresses.
        """
        table, lengths, indptr, width = _check_table(
            block_tables, seq_lens, self._device, self._batch, self._width
        )
        if self._external is not None:
            _check_disjoint(self._external, table, lengths, indptr)
        self._module.plan(
            table,
            lengths,
            indptr,
            width,
            self._kv_shape[1],
            self._kv_shape[0],
            self._adaptive,
            *self._metadata,
            self._order,
            # The layouts borrow at most 13 words per request and split.
            # A partial has at least 64 and is dead until the next run.
            self._partial if self._order is not None else None,
        )

    def run(self, query, paged_kv_cache, *, out=None, lse=None, return_lse=False):
        """Apply the latest plan to one layer. LSE uses base 2.

        Pass preallocated contiguous output buffers to avoid output allocations.
        Calls sharing a runner must be ordered on the same stream or by events.
        """
        k, v = _cache(paged_kv_cache, self._layout)
        self._check_data(query, k, v)
        if out is None:
            out = torch.empty(self._q_shape, device=self._device, dtype=self._dtype)
        else:
            check_shape_dtype_device(
                out, self._q_shape, self._dtype, self._device, "out"
            )
            if not out.is_contiguous() or out.data_ptr() % 4:
                raise ValueError("out must be contiguous and 4-byte aligned")
        if lse is not None:
            check_shape_dtype_device(
                lse, self._q_shape[:2], torch.float32, self._device, "lse"
            )
            if not lse.is_contiguous():
                raise ValueError("lse must be contiguous")
            if (
                lse.data_ptr() < out.data_ptr() + out.nbytes
                and out.data_ptr() < lse.data_ptr() + lse.nbytes
            ):
                raise ValueError("out and lse must be disjoint")
        elif return_lse:
            lse = torch.empty(
                self._q_shape[:2], device=self._device, dtype=torch.float32
            )
        if self._external is not None:
            _check_disjoint(self._external, query, k, v, out, lse)
        self._module.decode(
            query,
            k,
            v,
            *self._metadata,
            self._partial,
            self._stats,
            out,
            lse,
            self._q_len,
            self._scale,
            self._blocks,
        )
        return (out, lse) if return_lse else out
