# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Public-contract and correctness coverage for PrimTS context attention."""

from __future__ import annotations

from dataclasses import dataclass, replace
import inspect
import itertools
import math
from types import SimpleNamespace
from typing import Optional, Sequence
import warnings

import pytest
import torch

# Version strings are unreliable (internal builds report 0.x), so detect the
# task-scheduling API the PrimTS kernels need instead.
pytest.importorskip(
    "cutlass.experimental.task_scheduling",
    reason="PrimTS attention tests require nvidia-cutlass-dsl>=4.7.0",
)

from cutlass import BFloat16, Float16, Float32, Float8E4M3FN
from cutlass.experimental.task_scheduling.enums import TileSchedulerType

import flashinfer.attention.prims_ts.variants.context as context_module
import flashinfer.attention.prims_ts.variants.context.compile as context_compile
import flashinfer.attention.prims_ts.variants.context.geometry as context_geometry
import flashinfer.attention.prims_ts.variants.context.validation as context_validation
from flashinfer.attention.prims_ts.device import tcgen05 as tcgen05_compat
from flashinfer.attention.prims_ts import (
    BatchPrefillPagedTSWrapper,
    BatchPrefillTSWrapper,
    batch_prefill,
    batch_prefill_with_paged_kv_cache,
)
from flashinfer.attention.prims_ts.variants.context.kernel.kernel import (
    FmhaTs,
    build_fmha_task_manager,
    validate_mxfp8_qk,
)
from flashinfer.attention.prims_ts.variants.context.kernel.config import FmhaConfig
from flashinfer.quantization import mxfp8_quantize_bshd
from flashinfer.utils import is_sm100a_supported
from tests.attention.test_helpers.quant_output import (
    assert_mxfp8_output,
    written_scale_mask,
)


_CONTEXT_MODULES = (
    context_module,
    context_validation,
    context_geometry,
    context_compile,
)


def _patch_context(monkeypatch, name, value):
    """Patch a context helper in every split module that looks it up."""
    patched = False
    for module in _CONTEXT_MODULES:
        if hasattr(module, name):
            monkeypatch.setattr(module, name, value)
            patched = True
    assert patched, name


_REQUIRES_CONTEXT_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm100a_supported(torch.device("cuda")),
    reason="PrimTS context attention requires SM100 or SM103",
)
_REQUIRES_CONTEXT_STATS_GPU = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="PrimTS context statistics require SM100, SM103, or SM107",
)

_HEAD_DIM = 128
_FP8 = torch.float8_e4m3fn


@dataclass(frozen=True)
class _ContextCase:
    """One fixed or packed_query-ragged context-attention problem."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    qo_indptr: Optional[torch.Tensor]
    kv_indptr: Optional[torch.Tensor]
    q_lengths: tuple[int, ...]
    k_lengths: tuple[int, ...]
    mask_type: str
    window_left: int
    softmax_scale: float
    output_scale: float
    out_dtype: torch.dtype

    @property
    def packed_query(self) -> bool:
        return self.qo_indptr is not None


@dataclass(frozen=True)
class _PagedContextCase:
    """Paged storage plus its independent packed_query logical reference."""

    reference: _ContextCase
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    qo_indptr: torch.Tensor
    paged_kv_indptr: torch.Tensor
    paged_kv_indices: torch.Tensor
    paged_kv_last_page_len: torch.Tensor
    page_size: int


@dataclass(frozen=True)
class _NativePagedMetadata:
    """Per-run fixed-table metadata accepted directly by the context kernel."""

    qo_indptr: torch.Tensor
    block_tables: torch.Tensor
    seq_lens_kv: torch.Tensor


def _cumulative(lengths: Sequence[int]) -> tuple[int, ...]:
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + int(length))
    return tuple(offsets)


def _make_context_case(
    *,
    q_lengths: Sequence[int],
    k_lengths: Sequence[int],
    num_qo_heads: int,
    num_kv_heads: int,
    qkv_dtype: torch.dtype,
    packed_query: bool,
    mask_type: str,
    head_dim: int = _HEAD_DIM,
    window_left: int = -1,
    out_dtype: Optional[torch.dtype] = None,
    output_scale: float = 0.75,
    device: str | torch.device = "cuda",
    seed: int = 0,
) -> _ContextCase:
    """Create deterministic compact BSHD or packed_query THD input storage."""

    q_lengths = tuple(int(length) for length in q_lengths)
    k_lengths = tuple(int(length) for length in k_lengths)
    if not q_lengths or len(q_lengths) != len(k_lengths):
        raise ValueError("Q and KV lengths must describe the same non-empty batch")
    if min(q_lengths) <= 0 or min(k_lengths) <= 0:
        raise ValueError("sequence lengths must be positive")
    if not packed_query and (len(set(q_lengths)) != 1 or len(set(k_lengths)) != 1):
        raise ValueError("fixed storage requires uniform Q and KV lengths")

    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    input_scale = 0.125 if qkv_dtype == _FP8 else 0.2
    if packed_query:
        q_shape = (sum(q_lengths), num_qo_heads, head_dim)
        kv_shape = (sum(k_lengths), num_kv_heads, head_dim)
    else:
        q_shape = (len(q_lengths), q_lengths[0], num_qo_heads, head_dim)
        kv_shape = (len(k_lengths), k_lengths[0], num_kv_heads, head_dim)

    q = (
        input_scale
        * torch.randn(q_shape, generator=generator, device=device, dtype=torch.float32)
    ).to(qkv_dtype)
    k = (
        input_scale
        * torch.randn(kv_shape, generator=generator, device=device, dtype=torch.float32)
    ).to(qkv_dtype)
    v = (
        input_scale
        * torch.randn(kv_shape, generator=generator, device=device, dtype=torch.float32)
    ).to(qkv_dtype)
    if packed_query:
        qo_indptr = torch.tensor(
            _cumulative(q_lengths), dtype=torch.int32, device=device
        )
        kv_indptr = torch.tensor(
            _cumulative(k_lengths), dtype=torch.int32, device=device
        )
    else:
        qo_indptr = None
        kv_indptr = None

    return _ContextCase(
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        q_lengths=q_lengths,
        k_lengths=k_lengths,
        mask_type=mask_type,
        window_left=window_left,
        softmax_scale=1.0 / math.sqrt(head_dim),
        output_scale=output_scale,
        out_dtype=qkv_dtype if out_dtype is None else out_dtype,
    )


def _make_paged_context_case(
    *,
    q_lengths: Sequence[int],
    k_lengths: Sequence[int],
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    qk_dtype: torch.dtype,
    mask_type: str,
    v_dtype: Optional[torch.dtype] = None,
    page_size: int = 32,
    window_left: int = -1,
    out_dtype: Optional[torch.dtype] = None,
    output_scale: float = 0.75,
    seed: int = 0,
) -> _PagedContextCase:
    """Create nonidentity HND pages and the matching packed_query logical tensors.

    ``v_dtype`` overrides the V cache element type for mixed QK/PV cases. The
    reference V is quantized the same way.
    """

    q_lengths = tuple(int(length) for length in q_lengths)
    k_lengths = tuple(int(length) for length in k_lengths)
    if not q_lengths or len(q_lengths) != len(k_lengths):
        raise ValueError("Q and KV lengths must describe the same non-empty batch")
    if min(q_lengths) <= 0 or min(k_lengths) <= 0:
        raise ValueError("sequence lengths must be positive")

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    input_scale = 0.125 if qk_dtype == _FP8 else 0.2
    if v_dtype is None:
        v_dtype = qk_dtype

    def random_tensor(shape: tuple[int, ...]) -> torch.Tensor:
        return (
            input_scale
            * torch.randn(
                shape, generator=generator, device=device, dtype=torch.float32
            )
        ).to(qk_dtype)

    q = random_tensor((sum(q_lengths), num_qo_heads, head_dim)).contiguous()
    logical_k = random_tensor((sum(k_lengths), num_kv_heads, head_dim)).contiguous()
    logical_v = random_tensor((sum(k_lengths), num_kv_heads, head_dim)).contiguous()
    page_counts = tuple(math.ceil(length / page_size) for length in k_lengths)
    page_indptr = _cumulative(page_counts)
    num_used_pages = page_indptr[-1]
    num_physical_pages = num_used_pages + 2
    page_indices = tuple(reversed(range(1, num_used_pages + 1)))
    if page_indices == tuple(range(num_used_pages)):
        raise AssertionError("paged test requires a nonidentity page table")

    cache_shape = (num_physical_pages, num_kv_heads, page_size, head_dim)
    k_staging = torch.full(
        cache_shape, float("nan"), dtype=torch.float16, device=device
    )
    v_staging = torch.full_like(k_staging, float("nan"))
    logical_offset = 0
    for batch_idx, k_length in enumerate(k_lengths):
        for page_in_request in range(page_counts[batch_idx]):
            physical_page = page_indices[page_indptr[batch_idx] + page_in_request]
            page_begin = page_in_request * page_size
            page_extent = min(page_size, k_length - page_begin)
            k_staging[physical_page].zero_()
            v_staging[physical_page].zero_()
            logical_slice = slice(
                logical_offset + page_begin,
                logical_offset + page_begin + page_extent,
            )
            k_staging[physical_page, :, :page_extent].copy_(
                logical_k[logical_slice].permute(1, 0, 2).to(torch.float16)
            )
            v_staging[physical_page, :, :page_extent].copy_(
                logical_v[logical_slice].permute(1, 0, 2).to(torch.float16)
            )
        logical_offset += k_length

    qo_indptr = torch.tensor(_cumulative(q_lengths), dtype=torch.int32, device=device)
    paged_kv_indptr = torch.tensor(page_indptr, dtype=torch.int32, device=device)
    paged_kv_indices = torch.tensor(page_indices, dtype=torch.int32, device=device)
    paged_kv_last_page_len = torch.tensor(
        tuple((length - 1) % page_size + 1 for length in k_lengths),
        dtype=torch.int32,
        device=device,
    )
    reference = _ContextCase(
        q=q,
        k=logical_k,
        v=logical_v.to(v_dtype),
        qo_indptr=qo_indptr,
        kv_indptr=torch.tensor(
            _cumulative(k_lengths), dtype=torch.int32, device=device
        ),
        q_lengths=q_lengths,
        k_lengths=k_lengths,
        mask_type=mask_type,
        window_left=window_left,
        softmax_scale=1.0 / math.sqrt(head_dim),
        output_scale=output_scale,
        out_dtype=qk_dtype if out_dtype is None else out_dtype,
    )
    return _PagedContextCase(
        reference=reference,
        k_cache=k_staging.to(qk_dtype),
        v_cache=v_staging.to(v_dtype),
        qo_indptr=qo_indptr,
        paged_kv_indptr=paged_kv_indptr,
        paged_kv_indices=paged_kv_indices,
        paged_kv_last_page_len=paged_kv_last_page_len,
        page_size=page_size,
    )


def _poison_invalid_paged_v_tails(case: _PagedContextCase) -> None:
    """Fill only unused final-page V rows with NaNs."""

    case.k_cache.nan_to_num_(nan=0.0)
    # nan_to_num_/masked_fill_ have no FP8 CUDA kernels; edit a float16 copy.
    v_staging = case.v_cache.to(torch.float16).nan_to_num_(nan=0.0)
    expected_nan = torch.zeros_like(v_staging, dtype=torch.bool)
    page_indptr = case.paged_kv_indptr.tolist()
    page_indices = case.paged_kv_indices.tolist()
    last_page_lens = case.paged_kv_last_page_len.tolist()
    for batch_idx, last_page_len in enumerate(last_page_lens):
        physical_page = page_indices[page_indptr[batch_idx + 1] - 1]
        expected_nan[physical_page, :, last_page_len:, :] = True

    v_staging.masked_fill_(expected_nan, float("nan"))
    case.v_cache.copy_(v_staging)
    assert torch.isfinite(case.k_cache).all()
    assert torch.equal(torch.isnan(case.v_cache.to(torch.float16)), expected_nan)


def _request_slice(
    tensor: torch.Tensor,
    lengths: tuple[int, ...],
    batch_idx: int,
    *,
    packed_query: bool,
) -> torch.Tensor:
    if not packed_query:
        return tensor[batch_idx]
    begin = sum(lengths[:batch_idx])
    return tensor[begin : begin + lengths[batch_idx]]


def _visible_kv_bounds(
    *,
    q_length: int,
    k_length: int,
    query_idx: int,
    mask_type: str,
    window_left: int,
) -> tuple[int, int]:
    """Return FlashInfer's bottom-right visible interval ``[begin, end)``."""

    if mask_type == "dense":
        end = k_length
    elif mask_type == "causal":
        end = k_length - q_length + query_idx + 1
    else:
        raise ValueError("mask_type must be 'dense' or 'causal'")
    if end <= 0:
        raise ValueError("bottom-right causal attention requires Q length <= KV")
    begin = 0 if window_left < 0 else max(0, end - window_left - 1)
    return begin, end


@torch.no_grad()
def _context_reference(case: _ContextCase) -> torch.Tensor:
    """Independent FP32 MHA/GQA oracle for fixed and packed_query context inputs."""

    outputs = []
    for batch_idx, (q_length, k_length) in enumerate(
        zip(case.q_lengths, case.k_lengths, strict=True)
    ):
        q = _request_slice(
            case.q, case.q_lengths, batch_idx, packed_query=case.packed_query
        )
        k = _request_slice(
            case.k, case.k_lengths, batch_idx, packed_query=case.packed_query
        )
        v = _request_slice(
            case.v, case.k_lengths, batch_idx, packed_query=case.packed_query
        )
        q = q.float()
        k = k.float()
        v = v.float()
        if q.shape[1] % k.shape[1] != 0:
            raise ValueError("Q head count must be divisible by KV head count")
        head_ratio = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(head_ratio, dim=1)
        v = v.repeat_interleave(head_ratio, dim=1)

        request_output = []
        for query_idx in range(q_length):
            begin, end = _visible_kv_bounds(
                q_length=q_length,
                k_length=k_length,
                query_idx=query_idx,
                mask_type=case.mask_type,
                window_left=case.window_left,
            )
            scores = torch.einsum("hd,khd->hk", q[query_idx], k[begin:end])
            probabilities = torch.softmax(scores * case.softmax_scale, dim=-1)
            request_output.append(
                torch.einsum("hk,khd->hd", probabilities, v[begin:end])
                * case.output_scale
            )
        outputs.append(torch.stack(request_output))
    return torch.cat(outputs) if case.packed_query else torch.stack(outputs)


@torch.no_grad()
def _variable_window_reference(
    case: _ContextCase,
    starts: torch.Tensor,
    ends: torch.Tensor,
) -> torch.Tensor:
    """Independent FP32 oracle for fixed per-Q inclusive window bounds."""

    if case.packed_query:
        raise ValueError("variable-window test reference requires fixed storage")
    outputs = []
    for batch_idx in range(len(case.q_lengths)):
        q = case.q[batch_idx].float()
        k = case.k[batch_idx].float()
        v = case.v[batch_idx].float()
        head_ratio = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(head_ratio, dim=1)
        v = v.repeat_interleave(head_ratio, dim=1)

        scores = torch.einsum("qhd,khd->hqk", q, k)
        key_positions = torch.arange(
            k.shape[0], dtype=torch.int32, device=k.device
        ).unsqueeze(0)
        valid = (key_positions >= starts[batch_idx].unsqueeze(1)) & (
            key_positions <= ends[batch_idx].unsqueeze(1)
        )
        probabilities = torch.softmax(
            scores.masked_fill(~valid.unsqueeze(0), -torch.inf) * case.softmax_scale,
            dim=-1,
        )
        outputs.append(
            torch.einsum("hqk,khd->qhd", probabilities, v) * case.output_scale
        )
    return torch.stack(outputs)


def _assert_context_correct(
    actual: torch.Tensor,
    case: _ContextCase,
    *,
    expected: Optional[torch.Tensor] = None,
) -> None:
    if expected is None:
        expected = _context_reference(case)
    assert actual.shape == case.q.shape
    assert actual.dtype == case.out_dtype
    assert torch.isfinite(actual.float()).all()
    # Select by the least precise input/output type. FP8 includes the kernel's
    # E4M3 probability quantization as well as optional E4M3 output rounding.
    # A QK-BF16/PV-FP8 case should use FP8 error as the E4M3 V cache and the kernel
    # P-cast dominate the error budget.
    if _FP8 in (case.q.dtype, case.v.dtype, case.out_dtype):
        rtol, atol, max_relative_l2 = 5e-2, 1.3e-1, 1e-1
    elif case.q.dtype == torch.bfloat16 or case.out_dtype == torch.bfloat16:
        rtol, atol, max_relative_l2 = 2e-2, 1e-2, 2e-2
    else:
        rtol, atol, max_relative_l2 = 1e-2, 2e-3, 1e-2
    torch.testing.assert_close(actual.float(), expected, rtol=rtol, atol=atol)
    denominator = torch.linalg.vector_norm(expected).clamp_min(1e-6)
    relative_l2 = torch.linalg.vector_norm(actual.float() - expected) / denominator
    assert float(relative_l2) <= max_relative_l2


def _make_native_paged_metadata(
    case: _PagedContextCase,
    *,
    extra_page_columns: int = 0,
    row_stride_multiplier: int = 1,
) -> _NativePagedMetadata:
    """Convert canonical test CSR storage to the native fixed table."""

    device = case.reference.q.device
    page_offsets = tuple(int(value) for value in case.paged_kv_indptr.tolist())
    page_ids = tuple(int(value) for value in case.paged_kv_indices.tolist())
    page_counts = tuple(end - begin for begin, end in itertools.pairwise(page_offsets))
    page_columns = max(page_counts) + extra_page_columns
    row_stride = page_columns * row_stride_multiplier
    backing = torch.full(
        (len(page_counts), row_stride),
        -1,
        dtype=torch.int32,
        device=device,
    )
    block_tables = backing[:, :page_columns]
    for batch_idx, (begin, end) in enumerate(itertools.pairwise(page_offsets)):
        block_tables[batch_idx, : end - begin] = torch.tensor(
            page_ids[begin:end],
            dtype=torch.int32,
            device=device,
        )
    return _NativePagedMetadata(
        qo_indptr=case.qo_indptr,
        block_tables=block_tables,
        seq_lens_kv=torch.tensor(
            case.reference.k_lengths,
            dtype=torch.int32,
            device=device,
        ),
    )


def _plan_wrapper(
    wrapper: BatchPrefillTSWrapper,
    case: _ContextCase,
    *,
    out_scale_dtype: Optional[torch.dtype] = None,
) -> None:
    wrapper.plan(
        out_scale_dtype=out_scale_dtype,
        device=case.q.device,
        num_qo_heads=int(case.q.shape[-2]),
        num_kv_heads=int(case.k.shape[-2]),
        head_dim=int(case.q.shape[-1]),
        q_dtype=case.q.dtype,
        k_dtype=case.k.dtype,
        v_dtype=case.v.dtype,
        packed_query=case.packed_query,
        mask_type=case.mask_type,
        window_left=case.window_left,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        out_dtype=case.out_dtype,
        batch_size=len(case.q_lengths),
        max_q_len=max(case.q_lengths),
        max_kv_len=max(case.k_lengths),
    )


def _run_wrapper(
    wrapper: BatchPrefillTSWrapper,
    case: _ContextCase,
    **kwargs,
) -> torch.Tensor:
    """Launch a contiguous plan with the request metadata owned by ``case``."""

    return wrapper.run(
        case.q,
        case.k,
        case.v,
        case.qo_indptr,
        case.kv_indptr,
        **kwargs,
    )


def _plan_paged_wrapper(
    wrapper: BatchPrefillPagedTSWrapper,
    case: _PagedContextCase,
    *,
    max_q_len: Optional[int] = None,
    max_kv_len: Optional[int] = None,
    extra_page_columns: int = 0,
    row_stride_multiplier: int = 1,
    uniform_packed_lengths: bool = False,
    has_q_offset: bool = True,
    paged_v_tail_is_zero: bool = False,
    out_scale_dtype: Optional[torch.dtype] = None,
) -> _NativePagedMetadata:
    """Compile a conservative paged plan and return its per-run metadata."""

    reference = case.reference
    max_q_len = max(reference.q_lengths) if max_q_len is None else max_q_len
    max_kv_len = max(reference.k_lengths) if max_kv_len is None else max_kv_len
    metadata = _make_native_paged_metadata(
        case,
        extra_page_columns=extra_page_columns,
        row_stride_multiplier=row_stride_multiplier,
    )
    wrapper.plan(
        device=reference.q.device,
        num_qo_heads=int(reference.q.shape[1]),
        num_kv_heads=int(case.k_cache.shape[1]),
        head_dim=int(reference.q.shape[2]),
        q_dtype=reference.q.dtype,
        k_dtype=case.k_cache.dtype,
        v_dtype=case.v_cache.dtype,
        out_dtype=reference.out_dtype,
        out_scale_dtype=out_scale_dtype,
        page_size=case.page_size,
        mask_type=reference.mask_type,
        window_left=reference.window_left,
        softmax_scale=reference.softmax_scale,
        output_scale=reference.output_scale,
        uniform_packed_lengths=uniform_packed_lengths,
        has_q_offset=has_q_offset,
        paged_v_tail_is_zero=paged_v_tail_is_zero,
        batch_size=len(reference.q_lengths),
        max_q_len=max_q_len,
        max_kv_len=max_kv_len,
    )

    return metadata


def _run_paged_wrapper(
    wrapper: BatchPrefillPagedTSWrapper,
    case: _PagedContextCase,
    metadata: _NativePagedMetadata,
    *,
    out: Optional[torch.Tensor] = None,
    validate: bool = True,
) -> torch.Tensor:
    return wrapper.run(
        case.reference.q,
        case.k_cache,
        case.v_cache,
        metadata.qo_indptr,
        metadata.block_tables,
        metadata.seq_lens_kv,
        out=out,
        validate=validate,
    )


def _capture_context_graph(
    wrapper: BatchPrefillTSWrapper | BatchPrefillPagedTSWrapper,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    paged_metadata: Optional[_NativePagedMetadata] = None,
    *,
    qo_indptr: Optional[torch.Tensor] = None,
    kv_indptr: Optional[torch.Tensor] = None,
) -> torch.cuda.CUDAGraph:
    """Warm up and capture one wrapper run into caller-owned output.

    A captured launch keeps the plan's capacity bounds so replays may
    redistribute tokens across requests.
    """

    geometry = wrapper.plan_state.geometry

    # Capture capacity-sized grids without reading device metadata on the host.
    def launch() -> torch.Tensor:
        if paged_metadata is None:
            bounds = (
                {}
                if qo_indptr is None
                else {
                    "max_q_len": geometry.max_q_len,
                    "max_kv_len": geometry.max_seq_len_k,
                }
            )
            return wrapper.run(
                q,
                k,
                v,
                qo_indptr,
                kv_indptr,
                **bounds,
                out=out,
                validate=False,
            )
        return wrapper.run(
            q,
            k,
            v,
            paged_metadata.qo_indptr,
            paged_metadata.block_tables,
            paged_metadata.seq_lens_kv,
            max_q_len=geometry.max_q_len,
            max_kv_len=geometry.max_kv_len,
            out=out,
            validate=False,
        )

    assert launch() is out
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = launch()
    assert captured is out
    return graph


def _run_one_shot(case: _ContextCase, *, out: Optional[torch.Tensor] = None):
    return batch_prefill(
        case.q,
        case.k,
        case.v,
        qo_indptr=case.qo_indptr,
        kv_indptr=case.kv_indptr,
        mask_type=case.mask_type,
        window_left=case.window_left,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        out_dtype=case.out_dtype,
        out=out,
    )


# ---------------------------------------------------------------------------
# CPU-only oracle and public API contract
# ---------------------------------------------------------------------------


def test_attention_ts_context_public_surfaces_hide_internal_tuning() -> None:
    surfaces = (
        BatchPrefillTSWrapper.__init__,
        BatchPrefillTSWrapper.plan,
        BatchPrefillTSWrapper.run,
        batch_prefill,
        BatchPrefillPagedTSWrapper.__init__,
        BatchPrefillPagedTSWrapper.plan,
        BatchPrefillPagedTSWrapper.run,
        batch_prefill_with_paged_kv_cache,
    )
    forbidden_token_prefixes = {
        "autotun",
        "clc",
        "config",
        "cta",
        "impl",
        "inst",
        "kernel",
        "mma",
        "pdl",
        "persist",
        "profil",
        "reduc",
        "schedul",
        "split",
        "stag",
        "tile",
        "warp",
    }
    forbidden_token_sequences = (
        ("groups", "tokens", "heads"),
        ("single", "kv"),
        ("tensor", "cores"),
    )
    forbidden_exact_names = {
        "args",
        "backend",
        "groups_tokens_heads_q",
        "head_dim_per_cta_v",
        "implementation",
        "kernel",
        "mma_variant",
        "num_ctas_per_head_dim",
        "num_insts_kv",
        "separate_reducer_impl",
        "use_cluster_reduction",
        "use_cluster_smem_reduction",
        "use_tensor_cores",
    }
    allowed_exact_names = {
        # This is caller-owned variable-window metadata, not a tuning control.
        "variable_window_cta_starts",
        # The VC-Attention recipe of a plan, a numerics contract.
        "vc_config",
        # The FlashInfer-wide programmatic dependent launch switch.
        "enable_pdl",
    }
    violations = []
    for surface in surfaces:
        for parameter in inspect.signature(surface).parameters.values():
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                violations.append(f"{surface.__qualname__}.**{parameter.name}")
                continue
            tokens = tuple(parameter.name.split("_"))
            has_forbidden_sequence = any(
                tokens[index : index + len(sequence)] == sequence
                for sequence in forbidden_token_sequences
                for index in range(len(tokens) - len(sequence) + 1)
            )
            has_forbidden_token = any(
                token.startswith(prefix)
                for token in tokens
                for prefix in forbidden_token_prefixes
            )
            if parameter.name not in allowed_exact_names and (
                parameter.name in forbidden_exact_names
                or has_forbidden_token
                or has_forbidden_sequence
            ):
                violations.append(f"{surface.__qualname__}.{parameter.name}")

    assert violations == []


def test_attention_ts_context_paged_wrapper_has_no_workspace_api() -> None:
    constructor_parameters = inspect.signature(
        BatchPrefillPagedTSWrapper.__init__
    ).parameters

    assert "workspace_buffer" not in constructor_parameters
    assert not hasattr(BatchPrefillPagedTSWrapper, "reset_workspace_buffer")


def test_attention_ts_context_paged_wrapper_exposes_compile_oriented_contract() -> None:
    plan_parameters = inspect.signature(BatchPrefillPagedTSWrapper.plan).parameters
    run_parameters = inspect.signature(BatchPrefillPagedTSWrapper.run).parameters

    assert tuple(plan_parameters) == (
        "self",
        "device",
        "batch_size",
        "max_q_len",
        "max_kv_len",
        "num_qo_heads",
        "num_kv_heads",
        "head_dim",
        "q_dtype",
        "k_dtype",
        "v_dtype",
        "out_dtype",
        "out_scale_dtype",
        "page_size",
        "mask_type",
        "window_left",
        "softmax_scale",
        "output_scale",
        "lse_mode",
        "use_attention_sinks",
        "uniform_packed_lengths",
        "has_q_offset",
        "paged_v_tail_is_zero",
        "enable_pdl",
        "tuning",
    )
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for name, parameter in plan_parameters.items()
        if name != "self"
    )
    assert tuple(run_parameters) == (
        "self",
        "q",
        "k_cache",
        "v_cache",
        "qo_indptr",
        "block_tables",
        "seq_lens_kv",
        "kv_scale_factors",
        "max_q_len",
        "max_kv_len",
        "out",
        "out_scale",
        "lse",
        "return_lse",
        "attention_sinks",
        "softmax_scale",
        "output_scale",
        "validate",
    )
    assert run_parameters["validate"].kind is inspect.Parameter.KEYWORD_ONLY
    assert run_parameters["validate"].default is True
    assert plan_parameters["out_scale_dtype"].default is None
    assert run_parameters["out_scale"].kind is inspect.Parameter.KEYWORD_ONLY
    assert run_parameters["out_scale"].default is None
    assert plan_parameters["uniform_packed_lengths"].default is False
    assert plan_parameters["has_q_offset"].default is True
    assert plan_parameters["paged_v_tail_is_zero"].default is False
    assert plan_parameters["enable_pdl"].default is None
    assert plan_parameters["tuning"].default is None
    assert not hasattr(BatchPrefillPagedTSWrapper, "plan_live")
    assert not hasattr(context_module, "PlanSpec")
    assert not hasattr(context_module, "PlanHints")
    assert context_module.PagedContextPlanState.__dataclass_params__.frozen is True


@pytest.mark.parametrize(
    "invalid_value",
    (
        pytest.param(0, id="int-zero"),
        pytest.param(1, id="int-one"),
        pytest.param(None, id="none"),
        pytest.param("true", id="string"),
    ),
)
def test_attention_ts_context_paged_plan_rejects_non_bool_zero_tail_contract(
    invalid_value,
) -> None:
    wrapper = BatchPrefillPagedTSWrapper()

    with pytest.raises(TypeError, match="paged_v_tail_is_zero must be a bool"):
        wrapper.plan(
            device="cuda:0",
            num_qo_heads=4,
            num_kv_heads=2,
            head_dim=128,
            q_dtype=torch.float16,
            k_dtype=torch.float16,
            paged_v_tail_is_zero=invalid_value,
            batch_size=1,
            max_q_len=64,
            max_kv_len=64,
        )


def test_attention_ts_context_contiguous_wrapper_exposes_compile_oriented_contract():
    plan_parameters = inspect.signature(BatchPrefillTSWrapper.plan).parameters
    run_parameters = inspect.signature(BatchPrefillTSWrapper.run).parameters

    assert tuple(plan_parameters) == (
        "self",
        "device",
        "batch_size",
        "max_q_len",
        "max_kv_len",
        "num_qo_heads",
        "num_kv_heads",
        "head_dim",
        "head_dim_vo",
        "q_dtype",
        "k_dtype",
        "v_dtype",
        "out_dtype",
        "out_scale_dtype",
        "packed_query",
        "mask_type",
        "window_left",
        "softmax_scale",
        "output_scale",
        "vc_config",
        "lse_mode",
        "use_attention_sinks",
        "sage",
        "has_q_offset",
        "enable_pdl",
        "workspace_buffer",
        "tuning",
    )
    assert plan_parameters["workspace_buffer"].default is None
    assert plan_parameters["tuning"].default is None
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for name, parameter in plan_parameters.items()
        if name != "self"
    )
    assert tuple(run_parameters) == (
        "self",
        "q",
        "k",
        "v",
        "qo_indptr",
        "kv_indptr",
        "kv_scale_factors",
        "q_scales",
        "k_scales",
        "variable_window_token_starts",
        "variable_window_token_ends",
        "variable_window_cta_starts",
        "max_q_len",
        "max_kv_len",
        "out",
        "out_scale",
        "lse",
        "return_lse",
        "attention_sinks",
        "softmax_scale",
        "output_scale",
        "vc",
        "sage",
        "validate",
    )
    assert plan_parameters["head_dim_vo"].default is None
    assert plan_parameters["out_scale_dtype"].default is None
    assert run_parameters["out_scale"].kind is inspect.Parameter.KEYWORD_ONLY
    assert run_parameters["out_scale"].default is None
    assert plan_parameters["sage"].default is None
    assert plan_parameters["has_q_offset"].default is True
    assert plan_parameters["enable_pdl"].default is None
    assert run_parameters["sage"].default is None
    assert run_parameters["qo_indptr"].default is None
    assert run_parameters["kv_indptr"].default is None
    assert run_parameters["variable_window_cta_starts"].kind is (
        inspect.Parameter.KEYWORD_ONLY
    )
    assert run_parameters["variable_window_cta_starts"].default is None
    assert run_parameters["validate"].kind is inspect.Parameter.KEYWORD_ONLY
    assert run_parameters["validate"].default is True
    assert context_module.ContextPlanState.__dataclass_params__.frozen is True


def _row_strided_value(value: torch.Tensor, padding: int) -> torch.Tensor:
    """Put V in aligned, offset storage with poisoned row/batch padding."""

    row_stride = value.shape[-2] * value.shape[-1] + padding
    strides = (row_stride, value.shape[-1], 1)
    if value.ndim == 4:
        strides = (value.shape[1] * row_stride + padding, *strides)
    offset = 16 // value.element_size()
    size = (
        offset + sum((n - 1) * s for n, s in zip(value.shape, strides, strict=True)) + 1
    )
    storage = torch.full((size,), 32.0, device=value.device, dtype=value.dtype)
    result = storage.as_strided(value.shape, strides, offset)
    result.copy_(value)
    return result


@_REQUIRES_CONTEXT_STATS_GPU
@pytest.mark.parametrize("packed", [False, True], ids=["fixed", "packed"])
def test_attention_ts_context_strided_v_reuse_and_graph(packed):
    """Compact/padded V reuse one kernel and replay reloads the captured view."""

    qk_dtype = v_dtype = torch.bfloat16
    head_dim, head_dim_vo, heads = 192, 128, 6
    case = _make_context_case(
        q_lengths=(33, 17) if packed else (33, 33),
        k_lengths=(257, 129) if packed else (257, 257),
        num_qo_heads=heads,
        num_kv_heads=heads,
        qkv_dtype=qk_dtype,
        packed_query=packed,
        mask_type="causal",
        head_dim=head_dim,
        out_dtype=torch.bfloat16,
        seed=20261105,
    )
    case = replace(case, v=case.v[..., :head_dim_vo].to(v_dtype).contiguous())
    wrapper = BatchPrefillTSWrapper()
    wrapper.plan(
        device=case.q.device,
        batch_size=2,
        max_q_len=max(case.q_lengths),
        max_kv_len=max(case.k_lengths),
        num_qo_heads=heads,
        num_kv_heads=heads,
        head_dim=head_dim,
        head_dim_vo=head_dim_vo,
        q_dtype=qk_dtype,
        k_dtype=qk_dtype,
        v_dtype=v_dtype,
        out_dtype=case.out_dtype,
        packed_query=packed,
        mask_type=case.mask_type,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
    )
    compact_out = _run_wrapper(wrapper, case)
    expected = _context_reference(case)
    atol, rtol = 0.01, 0.02
    torch.testing.assert_close(compact_out.float(), expected, atol=atol, rtol=rtol)
    state = wrapper.plan_state
    cache_before = context_compile.get_compiled_context.cache_info()
    for padding in (64, 192):
        padded_case = replace(case, v=_row_strided_value(case.v, padding))
        actual = _run_wrapper(wrapper, padded_case)
        torch.testing.assert_close(actual, compact_out, atol=0, rtol=0)
        assert wrapper.plan_state is state
    assert context_compile.get_compiled_context.cache_info() == cache_before
    # The one-shot adapter has its own geometry validation and must accept V.
    torch.testing.assert_close(
        _run_one_shot(padded_case).float(), expected, atol=atol, rtol=rtol
    )
    graph = _capture_context_graph(
        wrapper,
        padded_case.q,
        padded_case.k,
        padded_case.v,
        actual,
        qo_indptr=case.qo_indptr,
        kv_indptr=case.kv_indptr,
    )
    padded_case.v.copy_((padded_case.v.float() + 0.25).to(v_dtype))
    expected = _context_reference(padded_case)
    actual.zero_()
    graph.replay()
    torch.testing.assert_close(actual.float(), expected, atol=atol, rtol=rtol)


def test_attention_ts_context_paged_one_shot_exposes_fixed_table_contract() -> None:
    parameters = inspect.signature(batch_prefill_with_paged_kv_cache).parameters
    required_parameters = (
        "q",
        "k_cache",
        "v_cache",
        "qo_indptr",
        "block_tables",
        "seq_lens_kv",
    )
    keyword_only_defaults = {
        "page_size": 32,
        "kv_layout": "HND",
        "mask_type": "dense",
        "window_left": -1,
        "softmax_scale": None,
        "output_scale": 1.0,
        "out_dtype": None,
        "out": None,
        "out_scale": None,
        "lse": None,
        "return_lse": False,
        "attention_sinks": None,
        "lse_mode": "base2",
        "enable_pdl": None,
        "tuning": None,
    }

    assert tuple(parameters) == (*required_parameters, *keyword_only_defaults)
    assert all(
        parameters[name].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        and parameters[name].default is inspect.Parameter.empty
        for name in required_parameters
    )
    assert all(
        parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        for name in keyword_only_defaults
    )
    assert {
        name: parameters[name].default for name in keyword_only_defaults
    } == keyword_only_defaults


def test_attention_ts_context_one_shot_apis_reject_cuda_graph_capture(
    monkeypatch,
) -> None:
    """One-shot planning must not perform host metadata reads during capture."""

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    q = torch.empty((1, 1, 2, 128), dtype=torch.float16)
    k = torch.empty((1, 1, 1, 128), dtype=torch.float16)
    v = torch.empty_like(k)
    with pytest.raises(RuntimeError, match="cannot derive host plan bounds"):
        batch_prefill(q, k, v)

    paged_q = q.reshape(1, 2, 128)
    k_cache = torch.empty((1, 1, 32, 128), dtype=torch.float16)
    v_cache = torch.empty_like(k_cache)
    qo_indptr = torch.tensor((0, 1), dtype=torch.int32)
    block_tables = torch.tensor(((0,),), dtype=torch.int32)
    seq_lens_kv = torch.tensor((1,), dtype=torch.int32)
    with pytest.raises(RuntimeError, match="cannot derive host plan bounds"):
        batch_prefill_with_paged_kv_cache(
            paged_q,
            k_cache,
            v_cache,
            qo_indptr,
            block_tables,
            seq_lens_kv,
        )


def test_attention_ts_context_paged_one_shot_forwards_fixed_table_to_wrapper(
    monkeypatch,
) -> None:
    """The convenience API preserves caller-owned fixed metadata tensors."""

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = {}

    class StubWrapper:
        def __init__(self, *, kv_layout):
            calls["kv_layout"] = kv_layout

        def plan(self, **kwargs):
            calls["plan"] = kwargs

        def run(self, *args, **kwargs):
            calls["run"] = (args, kwargs)
            return kwargs["out"]

    geometry = SimpleNamespace(
        device=torch.device("cpu"),
        batch_size=2,
        max_q_len=8,
        max_kv_len=65,
        page_size=32,
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=128,
        qk_dtype=torch.float16,
        pv_dtype=torch.float16,
        out_dtype=torch.float16,
        uniform_packed_lengths=False,
        has_q_offset=False,
        paged_v_tail_is_zero=False,
    )

    def resolve(*args, **kwargs):
        calls["resolve"] = (args, kwargs)
        return geometry

    _patch_context(
        monkeypatch,
        "resolve_paged_geometry",
        resolve,
    )
    monkeypatch.setattr(context_module, "BatchPrefillPagedTSWrapper", StubWrapper)

    q = torch.empty((9, 4, 128), dtype=torch.float16)
    k_cache = torch.empty((8, 2, 32, 128), dtype=torch.float16)
    v_cache = torch.empty_like(k_cache)
    qo_indptr = torch.tensor((0, 4, 9), dtype=torch.int32)
    block_tables = torch.tensor(((3, 1, -1), (7, 0, 2)), dtype=torch.int32)
    seq_lens_kv = torch.tensor((33, 65), dtype=torch.int32)
    out = torch.empty_like(q)

    returned = batch_prefill_with_paged_kv_cache(
        q,
        k_cache,
        v_cache,
        qo_indptr,
        block_tables,
        seq_lens_kv,
        out=out,
    )

    assert returned is out
    resolve_args, resolve_kwargs = calls["resolve"]
    assert resolve_args == (q, k_cache, v_cache)
    assert resolve_kwargs["qo_indptr"] is qo_indptr
    assert resolve_kwargs["block_tables"] is block_tables
    assert resolve_kwargs["seq_lens_kv"] is seq_lens_kv
    assert calls["plan"]["max_kv_len"] == 65
    assert calls["plan"]["uniform_packed_lengths"] is False
    assert calls["plan"]["has_q_offset"] is False
    assert calls["plan"]["paged_v_tail_is_zero"] is False
    assert "max_num_pages_per_seq_kv" not in calls["plan"]
    run_args, run_kwargs = calls["run"]
    assert run_args[3] is qo_indptr
    assert run_args[4] is block_tables
    assert run_args[5] is seq_lens_kv
    assert tuple(run_kwargs) == (
        "max_q_len",
        "max_kv_len",
        "out",
        "out_scale",
        "lse",
        "return_lse",
        "attention_sinks",
    )
    assert run_kwargs["out_scale"] is None
    assert run_kwargs["lse"] is None
    assert run_kwargs["return_lse"] is False
    assert run_kwargs["attention_sinks"] is None
    assert run_kwargs["out"] is out


def _enable_paged_one_shot_cpu_validation(monkeypatch) -> None:
    """Retain value validation while substituting CPU storage in unit tests."""

    _patch_context(monkeypatch, "validate_base_tensors", lambda *_a: None)
    _patch_context(monkeypatch, "validate_device", lambda _device: 0)
    _patch_context(monkeypatch, "validate_tensor", lambda *_a, **_k: None)
    _patch_context(monkeypatch, "validate_indptr_tensor", lambda *_a, **_k: None)
    _patch_context(
        monkeypatch, "validate_paged_metadata_tensor", lambda *_a, **_k: None
    )
    _patch_context(
        monkeypatch,
        "resolve_context_device",
        lambda _device: (torch.device("cpu"), 0),
    )
    _patch_context(monkeypatch, "validate_paged_runtime_inputs", lambda *_a, **_k: None)


def test_attention_ts_context_paged_one_shot_validates_fixed_table(
    monkeypatch,
) -> None:
    """One-shot planning derives bounds from direct fixed-table metadata."""

    _enable_paged_one_shot_cpu_validation(monkeypatch)
    q = torch.empty((3, 4, 128), dtype=torch.bfloat16)
    k_cache = torch.empty((5, 2, 32, 128), dtype=torch.bfloat16)
    v_cache = torch.empty_like(k_cache)
    block_tables = torch.tensor(((4, -1, -1), (1, 3, 0)), dtype=torch.int32)
    seq_lens_kv = torch.tensor((17, 65), dtype=torch.int32)

    geometry = context_geometry.resolve_paged_geometry(
        q,
        k_cache,
        v_cache,
        qo_indptr=torch.tensor((0, 1, 3), dtype=torch.int32),
        block_tables=block_tables,
        seq_lens_kv=seq_lens_kv,
        page_size=32,
        mask_type="dense",
        window_left=-1,
        out_dtype=torch.bfloat16,
    )

    assert geometry.max_kv_len == 65
    assert geometry.max_q_len == 2
    assert geometry.batch_size == 2


@pytest.mark.parametrize(
    ("block_tables", "seq_lens_kv", "match"),
    (
        (((4, -1), (1, 3)), (17, 65), "at least ceil"),
        (((5, -1, -1), (1, 3, 0)), (17, 65), "active block_tables"),
        (((4, -1, -1), (1, 3, 0)), (-1, 65), "entries must be nonnegative"),
    ),
    ids=("short-row", "invalid-active-page", "negative-kv-length"),
)
def test_attention_ts_context_paged_one_shot_rejects_invalid_fixed_metadata(
    monkeypatch,
    block_tables: tuple[tuple[int, ...], ...],
    seq_lens_kv: tuple[int, ...],
    match: str,
) -> None:
    _enable_paged_one_shot_cpu_validation(monkeypatch)
    q = torch.empty((3, 4, 128), dtype=torch.bfloat16)
    k_cache = torch.empty((5, 2, 32, 128), dtype=torch.bfloat16)
    v_cache = torch.empty_like(k_cache)

    with pytest.raises(ValueError, match=match):
        context_geometry.resolve_paged_geometry(
            q,
            k_cache,
            v_cache,
            qo_indptr=torch.tensor((0, 1, 3), dtype=torch.int32),
            block_tables=torch.tensor(block_tables, dtype=torch.int32),
            seq_lens_kv=torch.tensor(seq_lens_kv, dtype=torch.int32),
            page_size=32,
            mask_type="dense",
            window_left=-1,
            out_dtype=torch.bfloat16,
        )


@pytest.mark.parametrize(
    "end_values,error",
    (
        (((1, 1, 3), (0, 2, 2)), None),
        (((2, 1, 3), (0, 2, 2)), "batch 0, query 1"),
        (((1, 1, 3), (0, 3, 2)), "batch 1, query 2"),
    ),
    ids=("equal-and-per-batch", "first-batch-decrease", "second-batch-decrease"),
)
def test_attention_ts_context_variable_window_validates_nondecreasing_ends(
    monkeypatch, end_values, error
) -> None:
    _patch_context(monkeypatch, "validate_tensor", lambda *_args: None)
    geometry = SimpleNamespace(
        device=torch.device("cpu"),
        packed_query=False,
        batch_size=2,
        max_q_len=3,
        max_seq_len_k=4,
    )
    # Starts may decrease; ends may reset at a batch boundary and may repeat.
    starts = torch.tensor(((1, 0, 2), (0, 1, 0)), dtype=torch.int32)
    ends = torch.tensor(end_values, dtype=torch.int32)
    if error is not None:
        with pytest.raises(ValueError, match=f"nondecreasing.*{error}"):
            context_validation.validate_variable_window_bounds(
                starts, ends, geometry=geometry
            )
    else:
        flat_starts, flat_ends, values = (
            context_validation.validate_variable_window_bounds(
                starts, ends, geometry=geometry
            )
        )
        assert flat_starts.data_ptr() == starts.data_ptr()
        assert flat_ends.data_ptr() == ends.data_ptr()
        assert values == (1, 0, 2, 0, 1, 0)


def test_attention_ts_context_validates_precomputed_variable_window_cta_starts(
    monkeypatch,
) -> None:
    _patch_context(monkeypatch, "validate_tensor", lambda *_args: None)
    geometry = SimpleNamespace(
        device=torch.device("cpu"),
        batch_size=2,
        max_q_len=257,
        head_dim=128,
    )
    token_start_values = tuple(range(257)) + tuple(range(256, -1, -1))
    cta_starts = torch.tensor(((0, 256), (1, 0)), dtype=torch.int32)

    validated = context_validation.validate_variable_window_cta_starts(
        cta_starts,
        token_start_values=token_start_values,
        geometry=geometry,
    )

    assert validated.data_ptr() == cta_starts.data_ptr()
    assert validated.shape == (4,)
    with pytest.raises(ValueError, match=r"entry \[1, 0\] is 2, expected 1"):
        context_validation.validate_variable_window_cta_starts(
            torch.tensor(((0, 256), (2, 0)), dtype=torch.int32),
            token_start_values=token_start_values,
            geometry=geometry,
        )
    with pytest.raises(ValueError, match=r"must have shape \(2, 2\)"):
        context_validation.validate_variable_window_cta_starts(
            torch.zeros(4, dtype=torch.int32),
            token_start_values=token_start_values,
            geometry=geometry,
        )
    with pytest.raises(ValueError, match="must have dtype torch.int32"):
        context_validation.validate_variable_window_cta_starts(
            torch.zeros((2, 2), dtype=torch.float32),
            token_start_values=token_start_values,
            geometry=geometry,
        )
    with pytest.raises(ValueError, match="must have compact"):
        context_validation.validate_variable_window_cta_starts(
            torch.zeros((2, 4), dtype=torch.int32)[:, ::2],
            token_start_values=token_start_values,
            geometry=geometry,
        )


def test_attention_ts_context_rejects_cta_starts_for_non_variable_mask() -> None:
    empty_i32 = torch.empty(1, dtype=torch.int32)
    wrapper = BatchPrefillTSWrapper()
    wrapper.plan_state = context_module.ContextPlanState(
        geometry=SimpleNamespace(
            packed_query=False, mask_type="dense", vc=None, qk_dtype=torch.bfloat16
        ),
        softmax_scale=torch.empty(1),
        output_scale=torch.empty(1),
        empty_i32=empty_i32,
        variable_window_padded_starts=None,
        variable_window_cta_starts=empty_i32,
        compiled=lambda *_args: None,
        policy=(),
    )

    with pytest.raises(
        ValueError,
        match="variable-window metadata requires mask_type='variable_window'",
    ):
        wrapper.run(
            torch.empty(1),
            torch.empty(1),
            torch.empty(1),
            variable_window_cta_starts=torch.empty(1, dtype=torch.int32),
            validate=False,
        )


def test_attention_ts_context_paged_run_keeps_lifecycle_check_without_validation():
    wrapper = BatchPrefillPagedTSWrapper()
    placeholder = torch.empty(0)

    with pytest.raises(RuntimeError, match=r"plan\(\) must be called"):
        wrapper.run(
            placeholder,
            placeholder,
            placeholder,
            placeholder,
            placeholder,
            placeholder,
            validate=False,
        )


def test_attention_ts_context_paged_run_rejects_non_bool_validate() -> None:
    wrapper = BatchPrefillPagedTSWrapper()
    wrapper.plan_state = context_module.PagedContextPlanState(
        geometry=SimpleNamespace(device=torch.device("cpu"), out_dtype=torch.float32),
        softmax_scale=torch.empty(1),
        output_scale=torch.empty(1),
        compiled=lambda *_: None,
        policy=(),
    )
    placeholder = torch.empty(0)

    with pytest.raises(TypeError, match="validate must be a bool"):
        wrapper.run(
            placeholder,
            placeholder,
            placeholder,
            placeholder,
            placeholder,
            placeholder,
            validate=1,
        )


def _validate_paged_metadata_on_cpu(
    monkeypatch,
    *,
    qo_indptr: tuple[int, ...] = (0, 2, 5),
    block_tables: tuple[tuple[int, ...], ...] = (
        (0, 1, -1),
        (2, 3, -1),
    ),
    seq_lens_kv: tuple[int, ...] = (33, 64),
    max_kv_len: int = 65,
    row_stride_extra: int = 0,
    uniform_packed_lengths: bool = False,
    has_q_offset: bool = True,
) -> None:
    """Exercise metadata value checks without requiring a CUDA device."""

    _patch_context(monkeypatch, "validate_tensor", lambda *_a, **_k: None)
    geometry = SimpleNamespace(
        device=torch.device("cpu"),
        batch_size=2,
        max_q_len=64,
        max_kv_len=max_kv_len,
        page_size=32,
        mask_type="causal",
        uniform_packed_lengths=uniform_packed_lengths,
        has_q_offset=has_q_offset,
    )
    compact_block_tables = torch.tensor(block_tables, dtype=torch.int32)
    if row_stride_extra:
        backing = torch.full(
            (
                compact_block_tables.shape[0],
                compact_block_tables.shape[1] + row_stride_extra,
            ),
            -123,
            dtype=torch.int32,
        )
        backing[:, : compact_block_tables.shape[1]].copy_(compact_block_tables)
        runtime_block_tables = backing[:, : compact_block_tables.shape[1]]
    else:
        runtime_block_tables = compact_block_tables
    context_validation.validate_paged_runtime_metadata(
        torch.tensor(qo_indptr, dtype=torch.int32),
        runtime_block_tables,
        torch.tensor(seq_lens_kv, dtype=torch.int32),
        geometry,
        total_q=qo_indptr[-1],
        num_physical_pages=4,
    )


def test_attention_ts_context_paged_validation_allows_arbitrary_padding_ids(
    monkeypatch,
) -> None:
    """Only page IDs required by each logical K/V length are dereferenced."""

    _validate_paged_metadata_on_cpu(monkeypatch)


def test_attention_ts_context_paged_validation_allows_fixed_stride_extra_padding(
    monkeypatch,
) -> None:
    """Fixed table rows may have inactive columns and a larger storage stride."""

    _validate_paged_metadata_on_cpu(
        monkeypatch,
        block_tables=((0, 1, -1, 91), (2, -1, 92, -1)),
        seq_lens_kv=(33, 32),
        max_kv_len=33,
        row_stride_extra=4,
    )


@pytest.mark.parametrize(
    ("overrides", "match"),
    (
        pytest.param(
            {
                "qo_indptr": (0, 63, 127),
                "seq_lens_kv": (64, 64),
                "uniform_packed_lengths": True,
            },
            "uniform_packed_lengths",
            id="uniform-q-length",
        ),
        pytest.param(
            {
                "qo_indptr": (0, 64, 128),
                "seq_lens_kv": (64, 63),
                "uniform_packed_lengths": True,
            },
            "uniform_packed_lengths",
            id="uniform-kv-length",
        ),
        pytest.param(
            {
                "qo_indptr": (0, 32, 64),
                "seq_lens_kv": (33, 32),
                "has_q_offset": False,
            },
            "has_q_offset",
            id="unexpected-causal-q-offset",
        ),
    ),
)
def test_attention_ts_context_paged_validation_enforces_declared_length_contract(
    monkeypatch,
    overrides: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _validate_paged_metadata_on_cpu(
            monkeypatch,
            max_kv_len=64,
            **overrides,
        )


def test_attention_ts_context_paged_validation_defaults_allow_dynamic_lengths(
    monkeypatch,
) -> None:
    _validate_paged_metadata_on_cpu(
        monkeypatch,
        qo_indptr=(0, 2, 5),
        seq_lens_kv=(33, 64),
        max_kv_len=64,
        uniform_packed_lengths=False,
        has_q_offset=True,
    )


def test_attention_ts_context_paged_validation_enforces_row_strided_table(
    monkeypatch,
) -> None:
    """The native table admits row padding but rejects overlapping rows."""

    _patch_context(monkeypatch, "validate_tensor", lambda *_a, **_k: None)
    backing = torch.zeros((2, 2, 3), dtype=torch.int32)
    row_padded = backing[:, 0, :]
    context_validation.validate_block_tables_tensor(
        row_padded,
        device=torch.device("cpu"),
        batch_size=2,
        required_page_columns=3,
    )
    assert row_padded.stride() == (6, 1)

    overlapping_rows = torch.as_strided(
        torch.zeros(5, dtype=torch.int32),
        size=(2, 3),
        stride=(2, 1),
    )
    with pytest.raises(ValueError, match=r"stride\(0\) >= C"):
        context_validation.validate_block_tables_tensor(
            overlapping_rows,
            device=torch.device("cpu"),
            batch_size=2,
            required_page_columns=3,
        )

    nonunit_columns = torch.zeros((3, 2), dtype=torch.int32).transpose(0, 1)
    with pytest.raises(ValueError, match=r"stride\(1\) == 1"):
        context_validation.validate_block_tables_tensor(
            nonunit_columns,
            device=torch.device("cpu"),
            batch_size=2,
            required_page_columns=3,
        )

    oversized_row_stride = torch.as_strided(
        torch.zeros(3, dtype=torch.int32),
        size=(1, 3),
        stride=(context_validation.INT32_MAX + 1, 1),
    )
    with pytest.raises(NotImplementedError, match="row stride must fit"):
        context_validation.validate_block_tables_tensor(
            oversized_row_stride,
            device=torch.device("cpu"),
            batch_size=1,
            required_page_columns=3,
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    (
        pytest.param(
            {"block_tables": ((0, 1), (2, 3))},
            "at least ceil\\(max_kv_len / page_size\\)",
            id="short-fixed-table",
        ),
        pytest.param(
            {"seq_lens_kv": (66, 64)},
            "max_kv_len=65",
            id="kv-bound",
        ),
        pytest.param(
            {"qo_indptr": (0, 34, 35)},
            "Sq=34, Sk=33",
            id="causal-q-longer-than-kv",
        ),
        pytest.param(
            {"block_tables": ((4, 1, -1), (2, 3, -1))},
            "active block_tables",
            id="active-page-out-of-range",
        ),
    ),
)
def test_attention_ts_context_paged_validation_rejects_unsafe_fixed_values(
    monkeypatch,
    overrides: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _validate_paged_metadata_on_cpu(monkeypatch, **overrides)


def test_attention_ts_context_fixed_oracle_is_bottom_right_causal():
    case = _make_context_case(
        q_lengths=(2,),
        k_lengths=(4,),
        num_qo_heads=2,
        num_kv_heads=1,
        qkv_dtype=torch.float32,
        packed_query=False,
        mask_type="causal",
        output_scale=1.0,
        device="cpu",
    )
    case.q.zero_()
    case.k.zero_()
    case.v.zero_()
    case.v[0, :, 0, 0] = torch.arange(1, 5, dtype=torch.float32)

    causal = _context_reference(case)
    dense = _context_reference(replace(case, mask_type="dense"))
    windowed = _context_reference(replace(case, window_left=1))
    torch.testing.assert_close(causal[0, :, 0, 0], torch.tensor((2.0, 2.5)))
    torch.testing.assert_close(dense[0, :, 0, 0], torch.tensor((2.5, 2.5)))
    # Sq=2, Sk=4 shifts causal Q by two positions. A one-token left window
    # therefore sees K[1:3] then K[2:4]. The old unshifted bound produced
    # (2.0, 2.5), identical to the unwindowed causal result above.
    torch.testing.assert_close(windowed[0, :, 0, 0], torch.tensor((2.5, 3.5)))
    assert not torch.equal(windowed, causal)
    assert not torch.equal(causal[:, 0], dense[:, 0])
    assert _visible_kv_bounds(
        q_length=2,
        k_length=4,
        query_idx=0,
        mask_type="causal",
        window_left=1,
    ) == (1, 3)


def test_attention_ts_context_packed_oracle_applies_left_window_per_row():
    case = _make_context_case(
        q_lengths=(3, 4),
        k_lengths=(3, 4),
        num_qo_heads=2,
        num_kv_heads=1,
        qkv_dtype=torch.float32,
        packed_query=True,
        mask_type="causal",
        window_left=1,
        output_scale=1.0,
        device="cpu",
    )
    case.q.zero_()
    case.k.zero_()
    case.v.zero_()
    case.v[:3, 0, 0] = torch.tensor((1.0, 2.0, 3.0))
    case.v[3:, 0, 0] = torch.tensor((11.0, 12.0, 13.0, 14.0))

    output = _context_reference(case)
    expected = torch.tensor((1.0, 1.5, 2.5, 11.0, 11.5, 12.5, 13.5))
    torch.testing.assert_close(output[:, 0, 0], expected)
    torch.testing.assert_close(output[:, 1, 0], expected)
    assert torch.count_nonzero(output[..., 1:]) == 0


@pytest.mark.parametrize(
    "wrapper_type",
    (BatchPrefillTSWrapper, BatchPrefillPagedTSWrapper),
    ids=("fixed", "paged"),
)
def test_attention_ts_context_run_requires_plan(wrapper_type):
    wrapper = wrapper_type()
    placeholder = torch.empty(0)
    with pytest.raises(RuntimeError, match=r"plan\(\) must be called"):
        if wrapper_type is BatchPrefillPagedTSWrapper:
            wrapper.run(
                placeholder,
                placeholder,
                placeholder,
                placeholder,
                placeholder,
                placeholder,
            )
        else:
            wrapper.run(placeholder, placeholder, placeholder)


@pytest.mark.parametrize("use_paged_kv", (False, True), ids=("separate", "paged"))
@pytest.mark.parametrize(
    (
        "input_dtype",
        "out_dtype",
        "is_causal",
        "is_clc_dynamic",
    ),
    (
        pytest.param(
            Float8E4M3FN,
            Float16,
            True,
            True,
            id="fp8-causal-clc-fp16-o",
        ),
        pytest.param(
            Float8E4M3FN,
            Float8E4M3FN,
            False,
            False,
            id="fp8-dense-static-fp8-o",
        ),
        pytest.param(
            BFloat16,
            Float16,
            True,
            True,
            id="bf16-causal-clc-fp16-o",
        ),
        pytest.param(
            BFloat16,
            BFloat16,
            False,
            False,
            id="bf16-dense-static-bf16-o",
        ),
        pytest.param(
            Float16,
            BFloat16,
            False,
            True,
            id="fp16-dense-clc-bf16-o",
        ),
    ),
)
def test_attention_ts_context_d256_pipeline_policy_is_semantic_and_capacity_safe(
    use_paged_kv: bool,
    input_dtype,
    out_dtype,
    is_causal: bool,
    is_clc_dynamic: bool,
):
    """Every D256 topology provides enough stages for its K/V cadence."""

    kernel = FmhaTs(
        in_qk_dtype=input_dtype,
        in_pv_dtype=input_dtype,
        out_dtype=out_dtype,
        d=256,
        is_persistent=True,
        is_causal=is_causal,
        is_clc_dynamic=is_clc_dynamic,
        use_paged_kv=use_paged_kv,
    )

    cfg = kernel.cfg
    cadence_stages = cfg.num_head_dim_stages_k + cfg.num_head_dim_stages_v
    assert cfg.single_qkv_instance is True
    assert cfg.stage_kv_by_head_dim is True
    assert cfg.has_tmem_p_pipeline is True
    assert cfg.kv_stage >= cadence_stages
    # Persistent D256 must keep correction statistics in the compact SMEM
    # ring. Sharing its S/P TMEM columns is racy when producer latency varies
    # across work tiles (most visibly for causal paged KV).
    assert cfg.stats_via_smem is True
    assert cfg.mma_corr_stage == 1
    assert cfg.stages_page_offsets_in_smem is use_paged_kv

    if use_paged_kv:
        # The page-ID rings need one credit per K/V D stage plus one K-ahead
        # boundary credit, independent of the capacity-derived stage depth.
        assert sum(cfg.page_offset_pipeline_stage_counts) == cadence_stages + 1
        pages_per_tile = cfg.kv_tile_n // cfg.num_tokens_per_page
        assert cfg.page_table_window_entries >= pages_per_tile
        assert cfg.page_table_window_entries % pages_per_tile == 0
    else:
        assert cfg.page_offset_pipeline_stage_counts == ()


@pytest.mark.parametrize(
    ("input_dtype", "is_causal", "max_pages", "expected_entries"),
    (
        pytest.param(Float8E4M3FN, False, 128, 64, id="fp8-staged-window"),
        pytest.param(BFloat16, False, 128, 32, id="bf16-capacity-fallback"),
        pytest.param(Float16, False, 128, 32, id="fp16-capacity-fallback"),
        pytest.param(Float8E4M3FN, True, 128, 32, id="causal-natural-window"),
        pytest.param(Float8E4M3FN, False, 32, 32, id="short-natural-window"),
    ),
)
def test_attention_ts_context_page_window_fits_static_geometry_and_capacity(
    input_dtype,
    is_causal: bool,
    max_pages: int,
    expected_entries: int,
):
    """The wider page-ID handoff is selected only when its SMEM ring fits."""

    cfg = FmhaTs(
        in_qk_dtype=input_dtype,
        in_pv_dtype=input_dtype,
        out_dtype=BFloat16,
        d=256,
        is_persistent=True,
        is_causal=is_causal,
        use_paged_kv=True,
        max_kv_len=max_pages * 32,
    ).cfg

    assert cfg.page_table_window_entries == expected_entries
    cadence_stages = cfg.num_head_dim_stages_k + cfg.num_head_dim_stages_v
    assert cfg.kv_stage >= cadence_stages
    assert sum(cfg.page_offset_pipeline_stage_counts) == cadence_stages + 1
    assert (
        sum(cfg.page_offset_pipeline_stage_counts) * cfg.page_table_window_entries * 4
        == (cadence_stages + 1) * expected_entries * 4
    )


@pytest.mark.parametrize(
    ("mask_type", "window_left", "has_q_offset", "expected"),
    (
        pytest.param("causal", -1, False, True, id="triangular"),
        pytest.param("causal", -1, True, False, id="bottom-right-offset"),
        pytest.param("causal", 63, False, False, id="sliding-window"),
        pytest.param("dense", -1, False, False, id="dense"),
    ),
)
def test_attention_ts_context_heavy_first_static_raster_policy(
    mask_type: str,
    window_left: int,
    has_q_offset: bool,
    expected: bool,
):
    """Heavy-first order follows causal task-domain geometry, not shape."""

    assert (
        context_geometry.uses_heavy_first_static_causal_raster(
            mask_type=mask_type,
            window_left=window_left,
            has_q_offset=has_q_offset,
        )
        is expected
    )


def test_attention_ts_context_uses_ldtm_stat_default_is_off():
    """FmhaTs stays off unless requested; the runner enables it on SM103/SM107."""
    from flashinfer.attention.prims_ts.variants.context.kernel.config import FmhaConfig

    assert FmhaConfig().uses_ldtm_stat is False

    default_fmha = FmhaTs(
        qk_acc_dtype=Float32,
        pv_acc_dtype=Float32,
        d=128,
        is_persistent=True,
    )
    assert default_fmha.cfg.uses_ldtm_stat is False

    enabled_fmha = FmhaTs(
        qk_acc_dtype=Float32,
        pv_acc_dtype=Float32,
        d=128,
        is_persistent=True,
        uses_ldtm_stat=True,
    )
    assert enabled_fmha.cfg.uses_ldtm_stat is True


def test_attention_ts_context_enable_pdl_is_compile_identity():
    """enable_pdl is compiled-kernel identity and sets the kernel config."""
    from dataclasses import fields

    from flashinfer.attention.prims_ts.variants.sage.layout import (
        SageKSection,
        SageQSection,
        SageScaleLayout,
        SageVSection,
    )
    from flashinfer.attention.prims_ts.variants.sage.kernel.prepare import (
        PrepareSageScales,
    )

    for spec_type in (
        context_compile.ContextCompileSpec,
        context_compile.PagedContextCompileSpec,
    ):
        field = {f.name: f for f in fields(spec_type)}["enable_pdl"]
        assert field.compare and field.hash is not False
        assert field.default is False

    assert FmhaTs(d=128).cfg.enable_pdl is False
    assert FmhaTs(d=128, enable_pdl=True).cfg.enable_pdl is True

    layout = SageScaleLayout(
        k_tokens=SageKSection(
            length=128, block_size=128, source_block_size=128, tile_atoms=4
        ),
        q_rows=SageQSection(
            seq_len_q=128,
            q_block_size=128,
            heads_q_per_kv=1,
            rows_per_tile=128,
            heads_interleaved=False,
        ),
        v_rows=SageVSection(headdim=128, has_mean=False),
    )
    assert PrepareSageScales(layout=layout, num_kv_heads=1).enable_pdl is False
    assert (
        PrepareSageScales(layout=layout, num_kv_heads=1, enable_pdl=True).enable_pdl
        is True
    )


class _ContextKernelBuilt(Exception):
    """Ends a CPU plan once it has built the kernel it would compile."""


@pytest.mark.parametrize("paged", (False, True), ids=("contiguous", "paged"))
def test_attention_ts_context_plan_enable_pdl_reaches_compiled_kernel(
    monkeypatch, paged: bool
):
    """plan(enable_pdl=...) decides the PDL flag of the kernel it compiles."""
    import contextlib

    # A CPU stand-in for one B200: no CUDA context and a fixed occupancy.
    monkeypatch.setattr(
        context_geometry,
        "resolve_context_device",
        lambda _device: (torch.device("cpu"), 0),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (10, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda _index: contextlib.nullcontext())
    for module in (context_geometry, context_compile):
        monkeypatch.setattr(module, "get_max_active_clusters", lambda _size: 148)
        monkeypatch.setattr(
            module, "resolve_context_scheduler", lambda _g: "static_persistent"
        )
        monkeypatch.setattr(
            module,
            "resolve_paged_context_scheduler",
            lambda _g, two_cta_umma=False: "static_persistent",
        )
    # Uncached, so the CPU-planned specs stay out of the shared caches.
    for cached in (
        "context_compile_spec",
        "paged_context_compile_spec",
        "get_compiled_context",
        "get_compiled_paged_context",
    ):
        monkeypatch.setattr(
            context_module, cached, getattr(context_compile, cached).__wrapped__
        )
    make_context_kernel = context_geometry.make_context_kernel
    kernels = []

    def build_and_stop(**kwargs):
        kernels.append(make_context_kernel(**kwargs))
        raise _ContextKernelBuilt

    monkeypatch.setattr(context_compile, "make_context_kernel", build_and_stop)
    wrapper = BatchPrefillPagedTSWrapper() if paged else BatchPrefillTSWrapper()
    for enable_pdl in (False, True):
        with pytest.raises(_ContextKernelBuilt):
            wrapper.plan(
                device="cuda:0",
                batch_size=1,
                max_q_len=128,
                max_kv_len=128,
                num_qo_heads=4,
                num_kv_heads=4,
                head_dim=_HEAD_DIM,
                q_dtype=torch.bfloat16,
                k_dtype=torch.bfloat16,
                enable_pdl=enable_pdl,
            )
    assert [kernel.cfg.enable_pdl for kernel in kernels] == [False, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_attention_ts_context_uses_ldtm_stat_default_follows_gpu():
    """Context attention enables LDTM.STAT on B300 (SM103) and Rubin (SM107)."""
    expected = (
        tcgen05_compat.dsl_supports_ldtm_stat()
        and torch.cuda.get_device_capability() in ((10, 3), (10, 7))
    )
    if torch.cuda.get_device_capability() == (10, 7):
        # SM103 above supports both native and inline-PTX reduction. SM107
        # additionally needs a native wrapper because DSL 4.7 targets sm_100f.
        from cutlass.experimental import primitives as prims

        expected = expected and hasattr(prims, "tcgen05_ld_red")
    assert (
        context_geometry.default_uses_ldtm_stat(torch.cuda.current_device(), 8, 8)
        is expected
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_attention_ts_context_sm107_defaults_follow_the_path():
    """SM107 pairs CTAs and issues K=64 fp8 PV on the bf16-QK paths, deepens the
    K/V ring and keeps the register row max on the dense fp8-V paths. Other GPUs
    keep their defaults."""
    device_index = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability()
    sm107 = capability == (10, 7)
    assert context_geometry.default_two_cta_umma(device_index, 16) is (
        sm107 or capability == (10, 3)
    )
    assert context_geometry.default_two_cta_umma(device_index, 8) is (
        capability == (10, 3)
    )
    assert context_geometry.default_umma_fp8_k64(device_index, 16) is sm107
    assert context_geometry.default_umma_fp8_k64(device_index, 8) is False
    assert context_geometry.default_kv_ring_stages(device_index, 8, 8) == (
        6 if sm107 else 0
    )
    assert context_geometry.default_kv_ring_stages(device_index, 16, 8) == (
        4 if sm107 else 0
    )
    assert context_geometry.default_kv_ring_stages(device_index, 16, 16) == 0
    if sm107:
        assert context_geometry.default_uses_ldtm_stat(device_index, 16, 8) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("head_dim", "head_dim_vo", "out_bits", "mask_type", "causal_single_kv_tile"),
    (
        pytest.param(192, 128, 16, "dense", False, id="mla-dense"),
        pytest.param(192, 128, 16, "causal", False, id="mla-causal"),
        pytest.param(128, 128, 16, "causal", False, id="d128"),
        pytest.param(192, 192, 16, "causal", False, id="d192-symmetric"),
        pytest.param(192, 128, 8, "causal", False, id="fp8-out"),
        pytest.param(192, 128, 16, "variable_window", False, id="variable-window"),
        pytest.param(192, 128, 16, "causal", True, id="single-kv-tile"),
    ),
)
def test_attention_ts_context_sm107_fp8_mla_defaults(
    head_dim: int,
    head_dim_vo: int,
    out_bits: int,
    mask_type: str,
    causal_single_kv_tile: bool,
):
    """The SM107 E4M3 MLA route admits only the plans that stage P in SMEM:
    E4M3 Q/K/V at 192/128 with a 16-bit output, a dense or causal mask and more
    than one causal K/V tile. It then takes K=64 UMMA for QK and PV, the early
    S0/S1 token and 8 K/V stages when causal. Other plans and GPUs keep their
    defaults."""
    device_index = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability()
    route = (
        capability == (10, 7)
        and (head_dim, head_dim_vo, out_bits) == (192, 128, 16)
        and mask_type in ("dense", "causal")
        and not causal_single_kv_tile
    )

    def mla(**overrides) -> bool:
        kwargs = {
            "qk_e4m3": True,
            "v_e4m3": True,
            "out_bits": out_bits,
            "head_dim": head_dim,
            "head_dim_vo": head_dim_vo,
            "mask_type": mask_type,
            "causal_single_kv_tile": causal_single_kv_tile,
        }
        kwargs.update(overrides)
        return context_geometry.is_sm107_fp8_mla_context(device_index, **kwargs)

    assert mla() is route
    # BF16, MXFP8 or INT8 Q/K, or a 16-bit V.
    assert mla(qk_e4m3=False) is False
    assert mla(v_e4m3=False) is False
    assert (
        context_geometry.default_umma_fp8_k64(device_index, 8, fp8_mla=route) is route
    )
    assert context_geometry.default_fp8_psmem_early_token(
        device_index, fp8_mla=route
    ) is (route or capability == (10, 3))
    dense_stages = 6 if capability == (10, 7) else 0
    assert context_geometry.default_kv_ring_stages(
        device_index, 8, 8, fp8_mla=route, causal=True
    ) == (8 if route else dense_stages)
    assert (
        context_geometry.default_kv_ring_stages(
            device_index, 8, 8, fp8_mla=route, causal=False
        )
        == dense_stages
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("d192_p_in_smem", (False, True))
@pytest.mark.parametrize("p_in_smem", (False, True))
def test_attention_ts_context_sm107_scalar_exp2_is_scoped_to_the_mla_profile(
    d192_p_in_smem: bool, p_in_smem: bool
):
    """Only the E4M3 192/128 plans that stage P in SMEM drop the SM107 packed
    f16x2 exp2. Other 8-bit-V plans keep it: BF16 Q/K with E4M3 V at 192/128, and
    192/128 plans that keep P in TMEM."""
    cfg = SimpleNamespace(
        v_mma_dtype=SimpleNamespace(width=8),
        d192_p_in_smem=d192_p_in_smem,
        p_in_smem=p_in_smem,
    )
    sm107 = torch.cuda.get_device_capability() == (10, 7)
    assert context_geometry.default_exp2_packed_f16x2(
        torch.cuda.current_device(), cfg
    ) is (sm107 and not (d192_p_in_smem and p_in_smem))


def test_attention_ts_context_mxfp8_qk_requires_d128():
    """The MXFP8 scale atoms cover 128 channels, so a D192 MXFP8 plan is rejected
    even where the D192 schedule stages P in SMEM."""
    cfg = SimpleNamespace(
        p_in_smem=True,
        two_cta_umma=False,
        use_paged_kv=False,
        use_sage_attention=False,
        logical_head_dim_qk=128,
    )
    validate_mxfp8_qk(cfg)
    cfg.logical_head_dim_qk = 192
    with pytest.raises(ValueError, match="MXFP8 Q/K requires"):
        validate_mxfp8_qk(cfg)


_REQUIRES_SM107 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the E4M3 192/128 MLA context route is specific to SM107",
)


@pytest.mark.parametrize(
    ("mask_type", "has_q_offset"),
    (("dense", True), ("causal", True), ("causal", False)),
    ids=("dense", "causal", "causal-zero-offset"),
)
@_REQUIRES_SM107
def test_attention_ts_context_sm107_fp8_mla_default_route(
    monkeypatch, mask_type: str, has_q_offset: bool
):
    """The public planner takes the SM107 E4M3 192/128 route with its default
    policies. 2048 K/V rows are 16 tiles, which wrap the 6-stage dense and the
    8-stage causal K/V rings."""
    built = []
    make_context_kernel = context_compile.make_context_kernel

    def recording_make_context_kernel(**kwargs):
        built.append(kwargs)
        return make_context_kernel(**kwargs)

    monkeypatch.setattr(
        context_compile, "make_context_kernel", recording_make_context_kernel
    )
    context_compile.get_compiled_context.cache_clear()
    case = _make_context_case(
        q_lengths=(2048, 1100),
        k_lengths=(2048, 1100),
        num_qo_heads=4,
        num_kv_heads=4,
        qkv_dtype=_FP8,
        packed_query=True,
        mask_type=mask_type,
        head_dim=192,
        out_dtype=torch.bfloat16,
        seed=20261203,
    )
    case = replace(case, v=case.v[..., :128].contiguous())
    wrapper = BatchPrefillTSWrapper()
    wrapper.plan(
        device=case.q.device,
        batch_size=2,
        max_q_len=2048,
        max_kv_len=2048,
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=192,
        head_dim_vo=128,
        q_dtype=_FP8,
        k_dtype=_FP8,
        v_dtype=_FP8,
        out_dtype=torch.bfloat16,
        packed_query=True,
        mask_type=mask_type,
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        has_q_offset=has_q_offset,
    )
    assert dict(wrapper.plan_state.policy)["scheduler"] == "static_persistent"
    (kernel_kwargs,) = [kwargs for kwargs in built if "d192_p_in_smem" in kwargs]
    for flag in (
        "d192_p_in_smem",
        "umma_fp8_k64",
        "umma_fp8_k64_qk",
        "ldtm_stat_scalar_chunks",
        "p_smem_fp8_cadence",
        "fp8_psmem_early_token",
    ):
        assert kernel_kwargs[flag] is True, flag
    assert kernel_kwargs["kv_ring_stages"] == (8 if mask_type == "causal" else 6)
    output = _run_wrapper(wrapper, case).float()
    expected = _context_reference(case)
    assert torch.isfinite(output).all()
    # The FP8 budget of _assert_context_correct, whose shape check assumes
    # head_dim_vo == head_dim.
    torch.testing.assert_close(output, expected, atol=1.3e-1, rtol=5e-2)
    rel_l2 = torch.linalg.vector_norm(output - expected) / torch.linalg.vector_norm(
        expected
    ).clamp_min(1e-6)
    assert rel_l2 <= 1e-1


@pytest.mark.parametrize(
    "large_masked_scores", (False, True), ids=("random", "large-masked-scores")
)
@_REQUIRES_SM107
def test_attention_ts_context_sm107_fp8_mla_bottom_right_causal(
    large_masked_scores: bool,
):
    """The SM107 E4M3 192/128 route masks bottom-right causal requests with
    Sq < Sk at offsets that are not K/V-tile multiples. Large positive scores of
    masked future keys must not reach the LDTM.STAT row maximum."""
    torch.manual_seed(1234)
    # Offsets 343, 135 and 1025 rows; 2125 K/V rows wrap the 8-stage ring.
    q_lens, k_lens = (257, 65, 1100), (600, 200, 2125)
    heads = 4
    q = torch.randn(sum(q_lens), heads, 192, device="cuda")
    k = torch.randn(sum(k_lens), heads, 192, device="cuda")
    v = torch.randn(sum(k_lens), heads, 128, device="cuda")
    if large_masked_scores:
        # The first request's earliest keys score strongly negative and its
        # later keys strongly positive, so a masked maximum would underflow
        # every probability of its first query rows.
        q.zero_()
        k.zero_()
        q[..., 128:] = 16
        k[..., 128:] = 16
        k[: k_lens[0] - q_lens[0] + 1, :, 128:] = -16
    operand_scale = 16
    q = (q * operand_scale).to(_FP8)
    k = (k * operand_scale).to(_FP8)
    v = (v * operand_scale).to(_FP8)
    softmax_scale = 1 / (math.sqrt(192) * operand_scale**2)
    output_scale = 0.75 / operand_scale
    expected = []
    q_offset = k_offset = 0
    for nq, nk in zip(q_lens, k_lens, strict=True):
        qr = q[q_offset : q_offset + nq].float().transpose(0, 1)
        kr = k[k_offset : k_offset + nk].float().transpose(0, 1)
        vr = v[k_offset : k_offset + nk].float().transpose(0, 1)
        scores = (qr @ kr.transpose(-1, -2)) * softmax_scale
        future = torch.arange(nk, device="cuda")[None, :] > (
            nk - nq + torch.arange(nq, device="cuda")[:, None]
        )
        scores.masked_fill_(future, -torch.inf)
        expected.append((scores.softmax(-1) @ vr).transpose(0, 1) * output_scale)
        q_offset += nq
        k_offset += nk
    expected = torch.cat(expected)
    wrapper = BatchPrefillTSWrapper()
    wrapper.plan(
        device=q.device,
        batch_size=len(q_lens),
        max_q_len=max(q_lens),
        max_kv_len=max(k_lens),
        num_qo_heads=heads,
        num_kv_heads=heads,
        head_dim=192,
        head_dim_vo=128,
        q_dtype=_FP8,
        k_dtype=_FP8,
        v_dtype=_FP8,
        out_dtype=torch.bfloat16,
        packed_query=True,
        mask_type="causal",
        softmax_scale=softmax_scale,
        output_scale=output_scale,
    )
    assert wrapper.plan_state.geometry.has_q_offset
    assert dict(wrapper.plan_state.policy)["scheduler"] == "static_persistent"
    qo = torch.tensor(_cumulative(q_lens), device="cuda", dtype=torch.int32)
    ko = torch.tensor(_cumulative(k_lens), device="cuda", dtype=torch.int32)
    actual = wrapper.run(q, k, v, qo, ko).float()
    torch.testing.assert_close(actual, expected, atol=0.13, rtol=0.05)
    relative_l2 = torch.linalg.vector_norm(
        actual - expected
    ) / torch.linalg.vector_norm(expected)
    assert relative_l2.item() < 0.05


def _plan_packed_causal(
    case: _ContextCase, *, head_dim_vo: int, has_q_offset: bool
) -> BatchPrefillTSWrapper:
    wrapper = BatchPrefillTSWrapper()
    wrapper.plan(
        device=case.q.device,
        batch_size=len(case.q_lengths),
        max_q_len=max(case.q_lengths),
        max_kv_len=max(case.k_lengths),
        num_qo_heads=int(case.q.shape[-2]),
        num_kv_heads=int(case.k.shape[-2]),
        head_dim=int(case.q.shape[-1]),
        head_dim_vo=head_dim_vo,
        q_dtype=case.q.dtype,
        k_dtype=case.k.dtype,
        v_dtype=case.v.dtype,
        out_dtype=case.out_dtype,
        packed_query=True,
        mask_type="causal",
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        has_q_offset=has_q_offset,
    )
    return wrapper


@pytest.mark.parametrize(
    ("head_dim", "qkv_dtype"),
    ((128, torch.bfloat16), (192, _FP8)),
    ids=("d128", "d192"),
)
@_REQUIRES_CONTEXT_STATS_GPU
def test_attention_ts_context_packed_causal_without_q_offset(head_dim, qkv_dtype):
    """has_q_offset=False runs packed Sq == Sk requests on the zero-offset schedule."""
    head_dim_vo = 128
    case = _make_context_case(
        # The 65-row request has one K/V tile, the shortest packed causal domain.
        q_lengths=(384, 129, 256, 65),
        k_lengths=(384, 129, 256, 65),
        num_qo_heads=4,
        num_kv_heads=4,
        qkv_dtype=qkv_dtype,
        packed_query=True,
        mask_type="causal",
        head_dim=head_dim,
        out_dtype=torch.bfloat16,
        seed=20261202,
    )
    case = replace(case, v=case.v[..., :head_dim_vo].contiguous())
    outputs = {}
    for has_q_offset in (True, False):
        wrapper = _plan_packed_causal(
            case, head_dim_vo=head_dim_vo, has_q_offset=has_q_offset
        )
        assert wrapper.plan_state.geometry.has_q_offset is has_q_offset
        outputs[has_q_offset] = _run_wrapper(wrapper, case).float()
    expected = _context_reference(case)
    atol, rtol = (1.3e-1, 5e-2) if qkv_dtype == _FP8 else (2e-2, 2e-2)
    torch.testing.assert_close(outputs[False], expected, atol=atol, rtol=rtol)
    # The two schedules differ only in a fully masked tile and in where the
    # diagonal mask is applied, neither of which changes any probability.
    torch.testing.assert_close(outputs[False], outputs[True], atol=2e-3, rtol=1e-2)


@_REQUIRES_CONTEXT_STATS_GPU
def test_attention_ts_context_packed_without_q_offset_rejects_offset_requests():
    case = _make_context_case(
        q_lengths=(128, 64),
        k_lengths=(128, 96),
        num_qo_heads=2,
        num_kv_heads=2,
        qkv_dtype=torch.bfloat16,
        packed_query=True,
        mask_type="causal",
        head_dim=_HEAD_DIM,
        out_dtype=torch.bfloat16,
        seed=7,
    )
    wrapper = _plan_packed_causal(case, head_dim_vo=_HEAD_DIM, has_q_offset=False)
    with pytest.raises(ValueError, match="has_q_offset=False requires Sq == Sk"):
        _run_wrapper(wrapper, case)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_attention_ts_context_fixed_causal_without_q_offset_requires_equal_lengths():
    with pytest.raises(ValueError, match="max_q_len == max_kv_len"):
        BatchPrefillTSWrapper().plan(
            device="cuda",
            batch_size=1,
            max_q_len=64,
            max_kv_len=128,
            num_qo_heads=2,
            num_kv_heads=2,
            head_dim=_HEAD_DIM,
            q_dtype=torch.bfloat16,
            k_dtype=torch.bfloat16,
            mask_type="causal",
            has_q_offset=False,
        )


@pytest.mark.parametrize("is_causal", (False, True), ids=("dense", "causal"))
def test_attention_ts_context_d192_fp8_smem_p_schedule_builds(is_causal: bool):
    """The paired 192/128 E4M3 schedule with P in SMEM keeps its 128-wide K/V
    slices and O tile, and its task graph builds deadlock- and race-free. The
    3-stage K/V ring (one K/K/V cadence) fits the capacity the checker assumes;
    deeper SM107 rings only add buffering."""
    kernel = FmhaTs(
        in_qk_dtype=Float8E4M3FN,
        in_pv_dtype=Float8E4M3FN,
        qk_acc_dtype=Float32,
        pv_acc_dtype=Float32,
        d=192,
        d_v=128,
        is_persistent=True,
        is_causal=is_causal,
        is_clc_dynamic=False,
        uses_ldtm_stat=True,
        fp8_psmem_early_token=True,
        d192_p_in_smem=True,
        kv_ring_stages=3,
        umma_fp8_k64=True,
    )
    cfg = kernel.cfg
    cfg.umma_fp8_k64_qk = True
    cfg.ldtm_stat_scalar_chunks = True
    cfg.p_smem_fp8_cadence = True
    assert cfg.p_in_smem
    assert not cfg.uses_d128_fp8_softmax_cadence
    assert cfg.stage_kv_by_head_dim and cfg.num_head_dim_stages_k == 2
    assert cfg.head_dim_per_stage_o == 128 and not cfg.stage_o_by_head_dim
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        task_manager, *_ = build_fmha_task_manager(
            cfg,
            tile_sched_params=None,
            tma_q_desc=None,
            tma_k_desc=None,
            tma_v_desc=None,
            tma_o_desc=None,
            cum_seqlen_q=None,
            cum_seqlen_k=None,
            num_kv_tiles=2,
            q_offset=0,
            g_block_tables=None,
            g_seq_lens_kv=None,
            max_seq_len_kv=256,
            is_persistent=True,
            is_clc_dynamic=False,
            exhaustive_deadlock_race_check=True,
        )
    assert task_manager is not None


@pytest.mark.parametrize("uses_ldtm_stat", (False, True))
@pytest.mark.parametrize("head_dim", (128, 256))
@pytest.mark.parametrize("input_dtype", (Float8E4M3FN, BFloat16), ids=("fp8", "bf16"))
def test_attention_ts_context_uses_ldtm_stat_schedule_builds(
    uses_ldtm_stat, head_dim, input_dtype
):
    """Contiguous task graphs build with either statistics path, without JIT."""
    kernel = FmhaTs(
        in_qk_dtype=input_dtype,
        in_pv_dtype=input_dtype,
        qk_acc_dtype=Float32,
        pv_acc_dtype=Float32,
        d=head_dim,
        is_persistent=True,
        is_causal=False,
        is_clc_dynamic=False,
        uses_ldtm_stat=uses_ldtm_stat,
    )
    assert kernel.cfg.uses_ldtm_stat is uses_ldtm_stat
    cfg = kernel.cfg
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        task_manager, *_ = build_fmha_task_manager(
            cfg,
            tile_sched_params=None,
            tma_q_desc=None,
            tma_k_desc=None,
            tma_v_desc=None,
            tma_o_desc=None,
            cum_seqlen_q=None,
            cum_seqlen_k=None,
            num_kv_tiles=2,
            q_offset=0,
            g_block_tables=None,
            g_seq_lens_kv=None,
            max_seq_len_kv=256,
            is_persistent=True,
            is_clc_dynamic=False,
            exhaustive_deadlock_race_check=True,
        )
    assert task_manager is not None


@pytest.mark.parametrize(
    (
        "is_persistent",
        "single_qkv_instance",
        "is_causal",
        "uniform_packed_lengths",
        "expected",
    ),
    (
        pytest.param(True, True, True, True, False, id="fixed-causal-static"),
        pytest.param(True, True, True, False, True, id="live-ragged-clc"),
        pytest.param(True, False, True, True, True, id="paired-clc"),
        pytest.param(True, True, False, False, False, id="dense-static"),
        pytest.param(False, True, True, False, False, id="nonpersistent"),
    ),
)
def test_attention_ts_context_paged_clc_policy_is_structural(
    is_persistent: bool,
    single_qkv_instance: bool,
    is_causal: bool,
    uniform_packed_lengths: bool,
    expected: bool,
):
    """Paged CLC selection follows topology and live-domain requirements."""

    assert (
        context_geometry.paged_context_uses_clc_scheduler(
            is_persistent=is_persistent,
            single_qkv_instance=single_qkv_instance,
            is_causal=is_causal,
            uniform_packed_lengths=uniform_packed_lengths,
        )
        is expected
    )


@pytest.mark.parametrize(
    (
        "single_qkv_instance",
        "head_paired",
        "packed_query",
        "uniform_packed_lengths",
        "is_causal",
        "has_q_offset",
        "expected",
    ),
    (
        pytest.param(False, False, True, True, True, True, True, id="paired-clc"),
        pytest.param(True, True, False, False, True, True, True, id="head-paired-clc"),
        pytest.param(True, False, True, False, True, True, True, id="live-ragged-clc"),
        pytest.param(True, False, True, True, True, False, True, id="triangular-clc"),
        pytest.param(True, False, True, True, True, True, False, id="offset-static"),
        pytest.param(True, False, True, True, False, False, False, id="dense-static"),
    ),
)
def test_attention_ts_context_contiguous_clc_policy_is_structural(
    single_qkv_instance: bool,
    head_paired: bool,
    packed_query: bool,
    uniform_packed_lengths: bool,
    is_causal: bool,
    has_q_offset: bool,
    expected: bool,
):
    """Contiguous CLC follows topology and causal-domain structure."""

    assert (
        context_geometry.contiguous_context_uses_clc_scheduler(
            single_qkv_instance=single_qkv_instance,
            head_paired=head_paired,
            packed_query=packed_query,
            uniform_packed_lengths=uniform_packed_lengths,
            is_causal=is_causal,
            has_q_offset=has_q_offset,
        )
        is expected
    )


@pytest.mark.parametrize(
    (
        "single_qkv_instance",
        "head_paired",
        "packed_query",
        "uniform_packed_lengths",
        "logical_work_tiles",
        "is_causal",
        "has_q_offset",
        "expected",
    ),
    (
        pytest.param(False, False, True, True, 1, True, True, True, id="paired"),
        pytest.param(True, True, False, False, 1, True, True, True, id="head-paired"),
        pytest.param(True, False, True, False, 1, True, True, True, id="live-ragged"),
        pytest.param(True, False, True, True, 1, True, False, True, id="triangular"),
        pytest.param(True, False, True, True, 148, True, True, False, id="one-wave"),
        pytest.param(True, False, True, True, 149, True, True, True, id="multi-wave"),
    ),
)
def test_attention_ts_context_contiguous_persistence_follows_wave_count(
    single_qkv_instance: bool,
    head_paired: bool,
    packed_query: bool,
    uniform_packed_lengths: bool,
    logical_work_tiles: int,
    is_causal: bool,
    has_q_offset: bool,
    expected: bool,
):
    """Near-uniform immutable domains persist only beyond one CTA wave."""

    assert (
        context_geometry.contiguous_context_uses_persistent_scheduler(
            single_qkv_instance=single_qkv_instance,
            head_paired=head_paired,
            packed_query=packed_query,
            uniform_packed_lengths=uniform_packed_lengths,
            logical_work_tiles=logical_work_tiles,
            max_active_clusters=148,
            batch_size=1,
            num_qo_heads=32,
            is_causal=is_causal,
            has_q_offset=has_q_offset,
        )
        is expected
    )


@pytest.mark.parametrize(
    "input_dtype",
    (Float8E4M3FN, BFloat16),
    ids=("fp8", "bf16"),
)
def test_attention_ts_context_d128_paged_clc_task_graph_is_safe(
    input_dtype,
):
    """The paired D128 CLC graph is valid without a page-ID ring."""

    kernel = FmhaTs(
        in_qk_dtype=input_dtype,
        in_pv_dtype=input_dtype,
        out_dtype=Float16,
        d=128,
        is_persistent=True,
        is_causal=True,
        is_clc_dynamic=True,
        use_paged_kv=True,
        max_kv_len=256,
    )
    cfg = kernel.cfg
    cfg.has_varlen = True
    cfg.has_uniform_varlen = False
    cfg.has_q_offset = True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _, _, _, _, _, work_queue, clc_response_alloc = build_fmha_task_manager(
            cfg,
            tile_sched_params=None,
            tma_q_desc=None,
            tma_k_desc=None,
            tma_v_desc=None,
            tma_o_desc=None,
            cum_seqlen_q=None,
            cum_seqlen_k=None,
            num_kv_tiles=2,
            q_offset=128,
            g_block_tables=None,
            block_table_row_stride=0,
            g_seq_lens_kv=None,
            max_seq_len_kv=256,
            is_persistent=True,
            is_clc_dynamic=True,
            exhaustive_deadlock_race_check=True,
        )

    assert cfg.single_qkv_instance is False
    assert cfg.page_offset_pipeline_stage_counts == ()
    assert cfg.balance_causal_workload is True
    assert work_queue is not None
    assert (
        work_queue.tile_scheduler_config.tile_scheduler_type
        is TileSchedulerType.ClcDynamicPersistent
    )
    assert clc_response_alloc is not None


@pytest.mark.parametrize(
    "input_dtype",
    (Float8E4M3FN, BFloat16),
    ids=("fp8", "bf16"),
)
def test_attention_ts_context_d256_live_paged_clc_uses_distinct_auxiliary_warps(
    input_dtype,
):
    """The live-ragged D256 CLC and page-ID producers cannot overlap."""
    kernel = FmhaTs(
        in_qk_dtype=input_dtype,
        in_pv_dtype=input_dtype,
        out_dtype=Float16,
        d=256,
        is_persistent=True,
        is_causal=True,
        is_clc_dynamic=True,
        use_paged_kv=True,
        max_kv_len=256,
    )
    cfg = kernel.cfg
    cfg.has_varlen = True
    cfg.has_uniform_varlen = False
    cfg.has_q_offset = True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        task_manager, _, _, _, _, work_queue, clc_response_alloc = (
            build_fmha_task_manager(
                cfg,
                tile_sched_params=None,
                tma_q_desc=None,
                tma_k_desc=None,
                tma_v_desc=None,
                tma_o_desc=None,
                cum_seqlen_q=None,
                cum_seqlen_k=None,
                num_kv_tiles=2,
                q_offset=128,
                g_block_tables=None,
                block_table_row_stride=0,
                g_seq_lens_kv=None,
                max_seq_len_kv=256,
                is_persistent=True,
                is_clc_dynamic=True,
                exhaustive_deadlock_race_check=True,
            )
        )

    tasks = {task.name: task for task in task_manager.tasks}
    scheduler_task = tasks["SchedulerTask"]
    page_offsets_task = tasks["PageTableTask"]
    scheduler_warps = set(
        range(
            scheduler_task.warp_idx, scheduler_task.warp_idx + scheduler_task.num_warps
        )
    )
    page_offsets_warps = set(
        range(
            page_offsets_task.warp_idx,
            page_offsets_task.warp_idx + page_offsets_task.num_warps,
        )
    )

    assert cfg.single_qkv_instance is True
    assert cfg.page_offset_pipeline_stage_counts
    assert scheduler_warps.isdisjoint(page_offsets_warps)
    assert work_queue is not None
    assert (
        work_queue.tile_scheduler_config.tile_scheduler_type
        is TileSchedulerType.ClcDynamicPersistent
    )
    assert clc_response_alloc is not None


@pytest.mark.parametrize(
    "input_dtype",
    (Float8E4M3FN, BFloat16),
    ids=("fp8", "bf16"),
)
@pytest.mark.parametrize(
    "has_q_offset",
    (False, True),
    ids=("zero-offset-heavy-first", "bottom-right-natural"),
)
def test_attention_ts_context_d256_uniform_paged_static_scheduler_is_safe(
    input_dtype,
    has_q_offset: bool,
):
    """Static D256 separates page/epilogue warps in both causal rasters."""

    balance_causal_workload = not has_q_offset
    kernel = FmhaTs(
        in_qk_dtype=input_dtype,
        in_pv_dtype=input_dtype,
        out_dtype=Float16,
        d=256,
        is_persistent=True,
        is_causal=True,
        balance_causal_workload=balance_causal_workload,
        is_clc_dynamic=False,
        use_paged_kv=True,
        max_kv_len=256,
    )
    cfg = kernel.cfg
    cfg.has_varlen = True
    cfg.has_uniform_varlen = True
    cfg.uniform_seq_len_q = 256 if not has_q_offset else 128
    cfg.uniform_seq_len_k = 256
    cfg.has_q_offset = has_q_offset
    cfg.num_seq_tiles = 2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        task_manager, _, _, _, _, work_queue, clc_response_alloc = (
            build_fmha_task_manager(
                cfg,
                tile_sched_params=None,
                tma_q_desc=None,
                tma_k_desc=None,
                tma_v_desc=None,
                tma_o_desc=None,
                cum_seqlen_q=None,
                cum_seqlen_k=None,
                num_kv_tiles=2,
                q_offset=128 if has_q_offset else 0,
                g_block_tables=None,
                block_table_row_stride=0,
                g_seq_lens_kv=None,
                max_seq_len_kv=256,
                is_persistent=True,
                is_clc_dynamic=False,
                exhaustive_deadlock_race_check=True,
            )
        )
    tasks = {task.name: task for task in task_manager.tasks}
    epilogue_padding_task = tasks["EpiloguePaddingTask"]
    page_offsets_task = tasks["PageTableTask"]
    epilogue_warps = set(
        range(
            epilogue_padding_task.warp_idx,
            epilogue_padding_task.warp_idx + epilogue_padding_task.num_warps,
        )
    )
    page_offsets_warps = set(
        range(
            page_offsets_task.warp_idx,
            page_offsets_task.warp_idx + page_offsets_task.num_warps,
        )
    )
    assert epilogue_warps.isdisjoint(page_offsets_warps)
    assert work_queue is not None
    assert (
        work_queue.tile_scheduler_config.tile_scheduler_type
        is TileSchedulerType.StaticPersistent
    )
    assert clc_response_alloc is None
    assert cfg.uses_causal_reversed_head_batch_seq_tile_order is (
        balance_causal_workload
    )


# ---------------------------------------------------------------------------
# Public validation and bounded SM100/SM103 correctness matrix
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")
def test_attention_ts_context_public_plan_rejects_unsupported_arch(monkeypatch):
    """The public planner rejects unsupported CUDA architectures before JIT."""

    q = torch.empty((1, 8, 4, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.empty((1, 8, 2, 128), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (9, 0)
    )
    with pytest.raises(
        NotImplementedError,
        match=r"requires an SM100a/B200.*GPU.*\(9, 0\)",
    ):
        BatchPrefillTSWrapper().plan(
            device=q.device,
            num_qo_heads=4,
            num_kv_heads=2,
            head_dim=128,
            q_dtype=q.dtype,
            k_dtype=k.dtype,
            batch_size=1,
            max_q_len=8,
            max_kv_len=8,
        )


@pytest.mark.parametrize(
    ("invalid_contract", "error_type", "message"),
    (
        (
            "dtype",
            NotImplementedError,
            "supports torch.float16, torch.bfloat16, torch.float8_e4m3fn",
        ),
        ("head-dim", NotImplementedError, "supports head_dim"),
        ("head-ratio", ValueError, "Q head count must be divisible"),
        ("packed_query-offset", ValueError, "final qo_indptr offset"),
        (
            "dense-window",
            ValueError,
            "positive window_left requires mask_type='causal'",
        ),
    ),
    ids=("dtype", "head-dim", "head-ratio", "packed_query-offset", "mask-window"),
)
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_plan_rejects_critical_public_contracts(
    invalid_contract,
    error_type,
    message,
):
    """Keep one bounded rejection matrix for geometry, metadata, and masking."""

    device = torch.device("cuda")
    dtype = torch.float32 if invalid_contract == "dtype" else torch.bfloat16
    head_dim = 64 if invalid_contract == "head-dim" else _HEAD_DIM
    num_qo_heads = 3 if invalid_contract == "head-ratio" else 4
    num_kv_heads = 2
    plan_kwargs = dict(
        device=device,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        q_dtype=dtype,
        k_dtype=dtype,
        batch_size=1,
        max_q_len=8,
        max_kv_len=8,
    )

    if invalid_contract == "packed_query-offset":
        q = torch.empty((2, num_qo_heads, head_dim), dtype=dtype, device=device)
        k = torch.empty((2, num_kv_heads, head_dim), dtype=dtype, device=device)
        v = torch.empty_like(k)
        # The terminal Q offset must cover both packed query rows.
        qo_indptr = torch.tensor((0, 1), dtype=torch.int32, device=device)
        kv_indptr = torch.tensor((0, 2), dtype=torch.int32, device=device)
        plan_kwargs.update(batch_size=1, max_q_len=2, max_kv_len=2, packed_query=True)
    else:
        q = torch.empty((1, 8, num_qo_heads, head_dim), dtype=dtype, device=device)
        k = torch.empty((1, 8, num_kv_heads, head_dim), dtype=dtype, device=device)
        v = torch.empty_like(k)
    if invalid_contract == "dense-window":
        plan_kwargs["window_left"] = 1

    with pytest.raises(error_type, match=message):
        if invalid_contract == "packed_query-offset":
            batch_prefill(q, k, v, qo_indptr=qo_indptr, kv_indptr=kv_indptr)
        else:
            BatchPrefillTSWrapper().plan(**plan_kwargs)


@pytest.mark.parametrize("page_size", (4, 8, 16, 32, 64, 128))
def test_attention_ts_context_accepts_public_page_sizes(page_size: int):
    assert context_validation.validate_context_page_size(page_size) == page_size


@pytest.mark.parametrize("page_size", (0, 2, 256))
def test_attention_ts_context_rejects_unsupported_page_sizes(page_size: int):
    with pytest.raises(NotImplementedError, match="supports page_size"):
        context_validation.validate_context_page_size(page_size)


@pytest.mark.parametrize(
    "page_size,head_dim,qkv_dtype,mask_type",
    [
        pytest.param(p, d, dtype, "causal", id=f"p{p}-d{d}-{dtype}-causal")
        for p in (4, 8, 16, 32, 64, 128)
        for d, dtype in ((128, torch.bfloat16), (256, _FP8))
    ]
    + [
        pytest.param(p, d, _FP8, "dense", id=f"p{p}-d{d}-fp8-dense")
        for p in (4, 8)
        for d in (128, 256)
    ],
)
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_paged_supported_page_sizes_accuracy(
    page_size: int,
    head_dim: int,
    qkv_dtype: torch.dtype,
    mask_type: str,
):
    """Every public page size crosses page and K-tile boundaries accurately."""

    case = _make_paged_context_case(
        q_lengths=(33, 17),
        k_lengths=(513, 381) if mask_type == "causal" else (512, 385),
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=head_dim,
        qk_dtype=qkv_dtype,
        mask_type=mask_type,
        page_size=page_size,
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        seed=2026072000 + page_size + head_dim,
    )
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["page_size"] == page_size
    out = _run_paged_wrapper(wrapper, case, metadata)
    _assert_context_correct(out, case.reference)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_paged_zero_fills_nan_v_tail():
    """Unused V rows must not poison PV after the score mask makes P zero."""

    case = _make_paged_context_case(
        q_lengths=(65, 37),
        k_lengths=(65, 37),
        num_qo_heads=28,
        num_kv_heads=4,
        head_dim=128,
        qk_dtype=torch.bfloat16,
        mask_type="causal",
        page_size=32,
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        seed=2026090301,
    )
    _poison_invalid_paged_v_tails(case)
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["scheduler"] == "clc_dynamic_persistent"
    output = torch.full_like(case.reference.q, float("inf"))
    assert _run_paged_wrapper(wrapper, case, metadata, out=output) is output
    _assert_context_correct(output, case.reference)


@pytest.mark.parametrize("paged", (False, True), ids=("packed_query", "paged"))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_run_rejects_causal_q_longer_than_kv(paged: bool):
    """Bottom-right causal attention requires Sq <= Sk for every request."""

    if paged:
        case = _make_paged_context_case(
            q_lengths=(2, 3),
            k_lengths=(3, 2),
            num_qo_heads=4,
            num_kv_heads=4,
            head_dim=128,
            qk_dtype=torch.bfloat16,
            mask_type="causal",
            seed=2026071930,
        )
    else:
        case = _make_context_case(
            q_lengths=(2, 3),
            k_lengths=(3, 2),
            num_qo_heads=4,
            num_kv_heads=4,
            qkv_dtype=torch.bfloat16,
            packed_query=True,
            mask_type="causal",
            device="cuda",
            seed=2026071930,
        )

    with pytest.raises(
        ValueError,
        match=r"batch 1: Sq=3, Sk=2",
    ):
        if paged:
            metadata = _make_native_paged_metadata(case)
            batch_prefill_with_paged_kv_cache(
                case.reference.q,
                case.k_cache,
                case.v_cache,
                case.qo_indptr,
                metadata.block_tables,
                metadata.seq_lens_kv,
                page_size=32,
                mask_type="causal",
            )
        else:
            wrapper = BatchPrefillTSWrapper()
            _plan_wrapper(wrapper, case)
            _run_wrapper(wrapper, case)


def test_attention_ts_context_paged_plan_uses_conservative_dynamic_facts(
    monkeypatch,
):
    """Metadata-free planning never infers uniform or zero-offset lengths."""

    _patch_context(
        monkeypatch,
        "resolve_context_device",
        lambda _device: (torch.device("cpu"), 0),
    )
    _patch_context(
        monkeypatch,
        "resolve_paged_context_scheduler",
        lambda _geometry, two_cta_umma=False: "static_persistent",
    )
    common = dict(
        device="cuda:0",
        batch_size=2,
        max_q_len=64,
        max_kv_len=128,
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=128,
        qk_dtype=torch.bfloat16,
        pv_dtype=torch.bfloat16,
        page_size=32,
        window_left=-1,
        out_dtype=torch.bfloat16,
    )
    causal_geometry = context_geometry.resolve_paged_plan_geometry(
        **common,
        mask_type="causal",
    )
    dense_geometry = context_geometry.resolve_paged_plan_geometry(
        **common,
        mask_type="dense",
    )
    zero_tail_geometry = context_geometry.resolve_paged_plan_geometry(
        **common,
        mask_type="causal",
        paged_v_tail_is_zero=True,
    )

    assert causal_geometry.uniform_packed_lengths is False
    assert causal_geometry.has_q_offset is True
    assert causal_geometry.paged_v_tail_is_zero is False
    assert causal_geometry.packed_dense_k_mask is False
    assert dense_geometry.uniform_packed_lengths is False
    assert dense_geometry.has_q_offset is False
    assert dense_geometry.paged_v_tail_is_zero is False
    assert dense_geometry.packed_dense_k_mask is True
    assert zero_tail_geometry.paged_v_tail_is_zero is True
    assert context_compile.paged_context_compile_spec(causal_geometry) != (
        context_compile.paged_context_compile_spec(dense_geometry)
    )
    assert context_compile.paged_context_compile_spec(causal_geometry) != (
        context_compile.paged_context_compile_spec(zero_tail_geometry)
    )


@pytest.mark.parametrize(
    ("config_overrides", "expected"),
    [
        pytest.param(
            {"use_paged_kv": False},
            False,
            id="nonpaged",
        ),
        pytest.param(
            {
                "use_paged_kv": True,
                "has_uniform_varlen": False,
                "is_causal": True,
                "uniform_seq_len_q": 1024,
                "uniform_seq_len_k": 1024,
            },
            True,
            id="dynamic-paged",
        ),
        pytest.param(
            {
                "use_paged_kv": True,
                "has_uniform_varlen": False,
                "is_causal": True,
                "paged_v_tail_is_zero": True,
                "uniform_seq_len_q": 1024,
                "uniform_seq_len_k": 1024,
            },
            False,
            id="caller-zeroed-paged-v-tail",
        ),
        pytest.param(
            {
                "use_paged_kv": True,
                "has_uniform_varlen": True,
                "is_causal": False,
                "uniform_seq_len_q": 1024,
                "uniform_seq_len_k": 1024,
            },
            True,
            id="uniform-dense",
        ),
        pytest.param(
            {
                "use_paged_kv": True,
                "has_uniform_varlen": True,
                "is_causal": True,
                "has_q_offset": True,
                "uniform_seq_len_q": 896,
                "uniform_seq_len_k": 1024,
            },
            True,
            id="uniform-causal-q-offset",
        ),
        pytest.param(
            {
                "use_paged_kv": True,
                "has_uniform_varlen": True,
                "is_causal": True,
                "uniform_seq_len_q": 1000,
                "uniform_seq_len_k": 1000,
            },
            True,
            id="uniform-partial-k-tile",
        ),
        pytest.param(
            {
                "use_paged_kv": True,
                "has_uniform_varlen": True,
                "is_causal": True,
                "uniform_seq_len_q": 384,
                "uniform_seq_len_k": 384,
            },
            True,
            id="uniform-odd-paired-domain",
        ),
        pytest.param(
            {
                "use_paged_kv": True,
                "has_uniform_varlen": True,
                "is_causal": True,
                "uniform_seq_len_q": 1024,
                "uniform_seq_len_k": 1024,
            },
            False,
            id="uniform-qwen-1024-query-paired",
        ),
        pytest.param(
            {
                "use_paged_kv": True,
                "has_uniform_varlen": True,
                "is_causal": True,
                "uniform_seq_len_q": 1024,
                "uniform_seq_len_k": 1024,
                "num_qkv_instances": 1,
            },
            False,
            id="uniform-d256-single",
        ),
        pytest.param(
            {
                "use_paged_kv": True,
                "has_uniform_varlen": True,
                "is_causal": True,
                "uniform_seq_len_q": 1000,
                "uniform_seq_len_k": 1000,
                "num_qkv_instances": 1,
            },
            True,
            id="uniform-d256-single-partial",
        ),
    ],
)
def test_attention_ts_context_paged_v_tail_clear_policy(
    config_overrides,
    expected,
):
    """Exact full grids and caller-zeroed tails omit the V-tail clear."""

    cfg = FmhaConfig(kv_tile_n=128, q_tile_m=128, **config_overrides)

    assert cfg.needs_paged_v_tail_clear is expected


def test_attention_ts_context_paged_rejects_variable_window_before_compile(
    monkeypatch,
):
    """Paged context must not silently dispatch variable windows as dense."""

    with pytest.raises(
        NotImplementedError,
        match=r"variable-window masking.*not supported for paged context",
    ):
        FmhaTs(has_variable_window=True, use_paged_kv=True)

    def fail_compile(*args, **kwargs):
        pytest.fail("paged variable-window validation reached kernel compilation")

    _patch_context(monkeypatch, "get_compiled_paged_context", fail_compile)
    wrapper = BatchPrefillPagedTSWrapper()
    with pytest.raises(
        NotImplementedError,
        match=r"variable_window.*not supported for paged context",
    ):
        wrapper.plan(
            device="cuda:0",
            num_qo_heads=1,
            num_kv_heads=1,
            head_dim=128,
            q_dtype=torch.float16,
            k_dtype=torch.float16,
            mask_type="variable_window",
            out_dtype=torch.float16,
            batch_size=1,
            max_q_len=1,
            max_kv_len=1,
        )


def test_attention_ts_context_paged_plan_ignores_aggregate_kv_capacity(monkeypatch):
    """Fixed-table plans bound each row, not aggregate batch K/V storage."""

    batch_size = 17
    _patch_context(monkeypatch, "CONTEXT_PADDED_EXTENT_MAX", 128)
    _patch_context(
        monkeypatch,
        "resolve_context_device",
        lambda _device: (torch.device("cpu"), 0),
    )
    geometry = context_geometry.resolve_paged_plan_geometry(
        device="cuda:0",
        batch_size=batch_size,
        max_q_len=1,
        max_kv_len=65,
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=128,
        qk_dtype=torch.bfloat16,
        pv_dtype=torch.bfloat16,
        page_size=32,
        mask_type="dense",
        window_left=-1,
        out_dtype=torch.bfloat16,
    )

    assert geometry.max_kv_len == 65
    assert not hasattr(geometry, "max_num_pages_per_seq_kv")
    assert (
        geometry.batch_size * geometry.max_kv_len
        > context_validation.CONTEXT_PADDED_EXTENT_MAX
    )

    _patch_context(monkeypatch, "validate_tensor", lambda *_a, **_k: None)
    runtime_indptr = torch.arange(batch_size + 1, dtype=torch.int32)
    context_validation.validate_paged_runtime_metadata(
        runtime_indptr,
        torch.zeros((batch_size, 3), dtype=torch.int32),
        torch.ones(batch_size, dtype=torch.int32),
        geometry,
        total_q=batch_size,
        num_physical_pages=1,
    )


def test_attention_ts_context_reserves_int32_work_tile_padding():
    """Packed extents leave room for the largest padded Q work tile."""

    safe_max = 2**31 - 256
    assert safe_max == context_validation.CONTEXT_PADDED_EXTENT_MAX
    assert (
        context_validation.validate_padded_data_extent(safe_max, "total_q") == safe_max
    )

    with pytest.raises(
        NotImplementedError,
        match=(
            rf"total_q must be <= {safe_max} so padded context work-tile "
            r"coordinates fit in a signed int32"
        ),
    ):
        context_validation.validate_padded_data_extent(safe_max + 1, "total_q")

    context_validation.validate_query_work_tile_span(
        SimpleNamespace(q_tile_m=128, work_tile_q_seq_tiles=2)
    )
    with pytest.raises(RuntimeError, match=r"assumes at most 256 Q rows.*got 384"):
        context_validation.validate_query_work_tile_span(
            SimpleNamespace(q_tile_m=128, work_tile_q_seq_tiles=3)
        )


_CONTEXT_SMOKE_CASES = (
    pytest.param(
        torch.float16,
        False,
        (33,),
        (65,),
        4,
        4,
        "dense",
        -1,
        torch.float16,
        False,
        id="fixed-fp16-dense-mha-one-shot",
    ),
    pytest.param(
        torch.bfloat16,
        False,
        (65,),
        (65,),
        8,
        2,
        "causal",
        -1,
        torch.bfloat16,
        True,
        id="fixed-bf16-causal-single-tile-wrapper",
    ),
    pytest.param(
        torch.bfloat16,
        True,
        (257, 1),
        (257, 257),
        8,
        2,
        "causal",
        -1,
        torch.bfloat16,
        False,
        id="packed_query-bf16-asymmetric-max-offset-one-shot",
    ),
    pytest.param(
        torch.float16,
        True,
        (33, 257),
        (65, 257),
        4,
        4,
        "dense",
        -1,
        torch.float16,
        False,
        id="packed_query-fp16-dense-mixed-k-lengths-one-shot",
    ),
    pytest.param(
        _FP8,
        False,
        (33,),
        (65,),
        8,
        1,
        "causal",
        31,
        _FP8,
        True,
        id="fixed-fp8-left-window-wrapper",
    ),
    pytest.param(
        torch.float16,
        False,
        (33,),
        (65,),
        8,
        2,
        "causal",
        31,
        _FP8,
        True,
        id="fixed-window-fp16-to-fp8-wrapper",
    ),
    pytest.param(
        torch.float16,
        False,
        (33,),
        (65,),
        8,
        2,
        "causal",
        31,
        torch.bfloat16,
        True,
        id="fixed-window-fp16-to-bf16-wrapper",
    ),
    pytest.param(
        torch.bfloat16,
        False,
        (33,),
        (65,),
        8,
        2,
        "causal",
        31,
        torch.float16,
        True,
        id="fixed-window-bf16-to-fp16-wrapper",
    ),
    pytest.param(
        torch.bfloat16,
        False,
        (33,),
        (65,),
        8,
        2,
        "causal",
        31,
        _FP8,
        True,
        id="fixed-window-bf16-to-fp8-wrapper",
    ),
    pytest.param(
        _FP8,
        False,
        (33,),
        (65,),
        8,
        2,
        "causal",
        31,
        torch.bfloat16,
        True,
        id="fixed-window-fp8-to-bf16-wrapper",
    ),
    pytest.param(
        _FP8,
        False,
        (33,),
        (65,),
        8,
        2,
        "causal",
        31,
        torch.float16,
        True,
        id="fixed-window-fp8-to-fp16-wrapper",
    ),
    pytest.param(
        torch.bfloat16,
        True,
        (128, 128, 128),
        (128, 192, 319),
        8,
        2,
        "causal",
        64,
        torch.bfloat16,
        False,
        id="packed_query-bf16-window-clipped-aligned-misaligned-one-shot",
    ),
)


@pytest.mark.parametrize(
    (
        "qkv_dtype",
        "packed_query",
        "q_lengths",
        "k_lengths",
        "num_qo_heads",
        "num_kv_heads",
        "mask_type",
        "window_left",
        "out_dtype",
        "use_wrapper",
    ),
    _CONTEXT_SMOKE_CASES,
)
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_bounded_public_correctness_matrix(
    qkv_dtype: torch.dtype,
    packed_query: bool,
    q_lengths: tuple[int, ...],
    k_lengths: tuple[int, ...],
    num_qo_heads: int,
    num_kv_heads: int,
    mask_type: str,
    window_left: int,
    out_dtype: torch.dtype,
    use_wrapper: bool,
):
    case = _make_context_case(
        q_lengths=q_lengths,
        k_lengths=k_lengths,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        qkv_dtype=qkv_dtype,
        packed_query=packed_query,
        mask_type=mask_type,
        window_left=window_left,
        out_dtype=out_dtype,
        device="cuda",
        seed=2026071410 + int(packed_query) + num_qo_heads,
    )
    if use_wrapper:
        wrapper = BatchPrefillTSWrapper()
        _plan_wrapper(wrapper, case)
        actual = _run_wrapper(wrapper, case)
    else:
        actual = _run_one_shot(case)
    _assert_context_correct(actual, case)


@pytest.mark.parametrize("head_dim", (128, 256), ids=("d128", "d256"))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_variable_window_t1_i1_t2_i2(
    head_dim: int,
):
    """Exercise the 2560-token text/image variable-window mask."""

    seq_len = 2560
    left_window = 128
    right_window = 128
    image_segments = ((256, 1280), (1536, 2560))
    case = _make_context_case(
        q_lengths=(seq_len,),
        k_lengths=(seq_len,),
        num_qo_heads=2,
        num_kv_heads=1,
        qkv_dtype=torch.float16,
        packed_query=False,
        mask_type="variable_window",
        head_dim=head_dim,
        out_dtype=torch.float16,
        output_scale=1.0,
        device="cuda",
        seed=2026073001 + head_dim,
    )

    query_positions = torch.arange(seq_len, dtype=torch.int32, device="cuda")
    starts = torch.clamp(query_positions - left_window, min=0)
    ends = query_positions.clone()
    for segment_start, segment_end in image_segments:
        in_segment = (query_positions >= segment_start) & (
            query_positions < segment_end
        )
        image_end = torch.clamp(
            query_positions + right_window,
            max=segment_end - 1,
        )
        ends = torch.where(in_segment, image_end, ends)
    starts = starts.unsqueeze(0).contiguous()
    ends = ends.unsqueeze(0).contiguous()

    # T1[0:256], I1[256:1280], T2[1280:1536], I2[1536:2560].
    assert starts[0, (0, 255, 256, 1279, 1280, 1535, 1536, 2559)].tolist() == [
        0,
        127,
        128,
        1151,
        1152,
        1407,
        1408,
        2431,
    ]
    end_checkpoints = (0, 255, 256, 1151, 1279, 1280, 1535, 1536, 2431, 2559)
    assert ends[0, end_checkpoints].tolist() == [
        0,
        255,
        384,
        1279,
        1279,
        1280,
        1535,
        1664,
        2559,
        2559,
    ]

    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    actual = _run_wrapper(
        wrapper,
        case,
        variable_window_token_starts=starts,
        variable_window_token_ends=ends,
    )
    expected = _variable_window_reference(case, starts, ends)
    _assert_context_correct(actual, case, expected=expected)


@pytest.mark.parametrize("head_dim", (128, 256), ids=("d128", "d256"))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_variable_window_uses_cta_minimum_start(head_dim: int):
    """A later Q row may extend into a K tile earlier than the CTA's first row."""

    seq_len_q = 256
    seq_len_k = 256
    case = _make_context_case(
        q_lengths=(seq_len_q,),
        k_lengths=(seq_len_k,),
        num_qo_heads=2,
        num_kv_heads=1,
        qkv_dtype=torch.float16,
        packed_query=False,
        mask_type="variable_window",
        head_dim=head_dim,
        out_dtype=torch.float16,
        output_scale=1.0,
        device="cuda",
        seed=2026081901 + head_dim,
    )
    starts = torch.full((1, seq_len_q), 128, dtype=torch.int32, device="cuda")
    starts[0, 160] = 0
    ends = torch.full((1, seq_len_q), seq_len_k - 1, dtype=torch.int32, device="cuda")
    tile_size_q = 256 if head_dim == 128 else 128
    cta_starts = starts.view(1, -1, tile_size_q).amin(dim=-1)

    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    actual = _run_wrapper(
        wrapper,
        case,
        variable_window_token_starts=starts,
        variable_window_token_ends=ends,
        variable_window_cta_starts=cta_starts,
    )
    expected = _variable_window_reference(case, starts, ends)
    _assert_context_correct(actual, case, expected=expected)


@pytest.mark.parametrize("head_dim", (128, 256), ids=("d128", "d256"))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_variable_window_clamps_padded_q_rows(head_dim: int):
    """Padded Q rows must not read past flattened per-row window bounds."""

    seq_len = 33
    case = _make_context_case(
        q_lengths=(seq_len, seq_len),
        k_lengths=(seq_len, seq_len),
        num_qo_heads=2,
        num_kv_heads=2,
        qkv_dtype=torch.float16,
        packed_query=False,
        mask_type="variable_window",
        head_dim=head_dim,
        out_dtype=torch.float16,
        output_scale=1.0,
        device="cuda",
        seed=2026082701 + head_dim,
    )

    query_positions = torch.arange(seq_len, dtype=torch.int32, device="cuda")
    ends = query_positions.unsqueeze(0).expand(2, -1).contiguous()
    starts = torch.clamp(ends - 7, min=0)
    cta_starts = starts.amin(dim=-1, keepdim=True)

    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    actual = _run_wrapper(
        wrapper,
        case,
        variable_window_token_starts=starts,
        variable_window_token_ends=ends,
        variable_window_cta_starts=cta_starts,
    )
    expected = _variable_window_reference(case, starts, ends)
    _assert_context_correct(actual, case, expected=expected)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("packed_query", (False, True), ids=("fixed", "packed_query"))
def test_attention_ts_context_reuses_compiled_topology_across_batch_sizes(
    packed_query: bool,
):
    """One resolved context topology accepts different batch, Q and KV extents."""

    wrappers = []
    for batch_size, q_length, kv_length in ((3, 33, 65), (4, 65, 129)):
        case = _make_context_case(
            q_lengths=(q_length,) * batch_size,
            k_lengths=(kv_length,) * batch_size,
            num_qo_heads=4,
            num_kv_heads=4,
            qkv_dtype=torch.float16,
            packed_query=packed_query,
            mask_type="dense",
            out_dtype=torch.float16,
            device="cuda",
            seed=2026071420 + batch_size,
        )
        wrapper = BatchPrefillTSWrapper()
        _plan_wrapper(wrapper, case)
        actual = _run_wrapper(wrapper, case)
        _assert_context_correct(actual, case)
        wrappers.append(wrapper)

    first_state = wrappers[0].plan_state
    second_state = wrappers[1].plan_state
    assert first_state is not None
    assert second_state is not None
    assert first_state.compiled is second_state.compiled


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_paged_context_reuses_compiled_topology_across_batch_sizes():
    """One paged-context topology accepts different batch extents."""

    wrappers = []
    for batch_size in (3, 4):
        case = _make_paged_context_case(
            q_lengths=(33,) * batch_size,
            k_lengths=(65,) * batch_size,
            num_qo_heads=4,
            num_kv_heads=4,
            head_dim=128,
            qk_dtype=torch.float16,
            mask_type="dense",
            out_dtype=torch.float16,
            seed=2026071430 + batch_size,
        )
        wrapper = BatchPrefillPagedTSWrapper()
        metadata = _plan_paged_wrapper(wrapper, case)
        actual = _run_paged_wrapper(wrapper, case, metadata)
        _assert_context_correct(actual, case.reference)
        wrappers.append(wrapper)

    first_state = wrappers[0].plan_state
    second_state = wrappers[1].plan_state
    assert first_state is not None
    assert second_state is not None
    assert first_state.compiled is second_state.compiled


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_variable_window_graph_reloads_runtime_bounds():
    """Graph replay refreshes CTA minima from in-place-updated window bounds."""

    seq_len = 129
    case = _make_context_case(
        q_lengths=(seq_len,),
        k_lengths=(seq_len,),
        num_qo_heads=2,
        num_kv_heads=1,
        qkv_dtype=torch.float16,
        packed_query=False,
        mask_type="variable_window",
        head_dim=128,
        out_dtype=torch.float16,
        output_scale=1.0,
        device="cuda",
        seed=2026090401,
    )
    starts = torch.full((1, seq_len), 128, dtype=torch.int32, device="cuda")
    ends = torch.full((1, seq_len), seq_len - 1, dtype=torch.int32, device="cuda")
    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    graph_out = torch.full_like(case.q, float("nan"), dtype=case.out_dtype)

    assert (
        _run_wrapper(
            wrapper,
            case,
            variable_window_token_starts=starts,
            variable_window_token_ends=ends,
            out=graph_out,
        )
        is graph_out
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_wrapper(
            wrapper,
            case,
            variable_window_token_starts=starts,
            variable_window_token_ends=ends,
            out=graph_out,
            validate=False,
        )
    assert captured is graph_out
    assert wrapper.plan_state is not None
    assert wrapper.plan_state.variable_window_cta_starts.tolist() == [128]

    starts.zero_()
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    assert wrapper.plan_state.variable_window_cta_starts.tolist() == [0]
    expected = _variable_window_reference(case, starts, ends)
    _assert_context_correct(graph_out, case, expected=expected)

    # Grow the KV domain through the final query while retaining ordered ends.
    # Its leading KV tile is masked and the CTA minimum stays zero.
    ends.zero_()
    growing_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(growing_graph):
        _run_wrapper(
            wrapper,
            case,
            variable_window_token_starts=starts,
            variable_window_token_ends=ends,
            out=graph_out,
            validate=False,
        )
    starts[0, -1] = 128
    ends[0, -1] = 128
    graph_out.fill_(float("nan"))
    growing_graph.replay()
    torch.cuda.synchronize()
    expected = _variable_window_reference(case, starts, ends)
    _assert_context_correct(graph_out, case, expected=expected)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_fixed_dense_k_tail_excludes_tma_padding():
    # With zero Q/K, every real key has score zero. A missing right-edge mask
    # therefore dilutes the output by 65/128 because TMA zero-fills the rest
    # of the final K/V tile and softmax would count those lanes as real keys.
    case = _make_context_case(
        q_lengths=(33,),
        k_lengths=(65,),
        num_qo_heads=4,
        num_kv_heads=4,
        qkv_dtype=torch.float16,
        packed_query=False,
        mask_type="dense",
        out_dtype=torch.float16,
        output_scale=0.75,
        device="cuda",
        seed=2026071422,
    )
    case.q.zero_()
    case.k.zero_()
    case.v.fill_(1.0)

    actual = _run_one_shot(case)
    _assert_context_correct(actual, case)
    torch.testing.assert_close(
        actual.float(),
        torch.full_like(actual.float(), case.output_scale),
        rtol=0.0,
        atol=1e-3,
    )


# Fixed dense K tails. The tail size S % 128 selects the partial-tile path.
# D128 runs the query-paired softmax schedule, which masks the last tile after
# the loop. D256 runs the single-QKV schedule, which masks it inside the loop.
# Lengths with two or more K/V tiles run unmasked iterations before the tail.
_FIXED_DENSE_K_TAIL_CASES = (
    pytest.param((272,), id="two-tiles-tail16"),
    pytest.param((336,), id="two-tiles-tail80"),
    pytest.param((1040,), id="nine-tiles-tail16"),
    pytest.param((4112,), id="thirty-three-tiles-tail16"),
    pytest.param((4176,), id="thirty-three-tiles-tail80"),
    pytest.param((4096,), id="aligned-control-no-tail"),
)


@pytest.mark.parametrize("k_lengths", _FIXED_DENSE_K_TAIL_CASES)
@pytest.mark.parametrize(
    "pv_dtype",
    (torch.bfloat16, _FP8),
    ids=("pv-bf16", "pv-fp8"),
)
@pytest.mark.parametrize("head_dim", (128, 256), ids=("d128", "d256"))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_fixed_dense_k_tail_accuracy(
    k_lengths: tuple[int, ...],
    pv_dtype: torch.dtype,
    head_dim: int,
):
    """Random data on the fixed dense tail path against the torch reference.

    Unpacked BSHD with equal Q and K lengths is the contiguous no-KV-cache
    layout that diffusion workloads use. The last K/V tile is masked to its
    valid keys, so the output matches the reference for PV bf16 and PV fp8.
    """
    (k_length,) = k_lengths
    case = _make_context_case(
        q_lengths=(k_length, k_length),
        k_lengths=(k_length, k_length),
        num_qo_heads=4,
        num_kv_heads=4,
        qkv_dtype=torch.bfloat16,
        packed_query=False,
        mask_type="dense",
        head_dim=head_dim,
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=2026091602 + k_length + head_dim,
    )
    if pv_dtype is _FP8:
        case = replace(case, v=case.v.to(_FP8))
    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    _assert_context_correct(_run_wrapper(wrapper, case), case)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_packed_dense_k_bounds_exclude_peer_requests():
    # The first request owns only 65 K/V rows while the shared domain has
    # three 128-row tiles. Give the following request a distinct V marker so
    # both final-tile crossing and wholly-OOB tiles are observable.
    case = _make_context_case(
        q_lengths=(33, 257),
        k_lengths=(65, 257),
        num_qo_heads=4,
        num_kv_heads=4,
        qkv_dtype=torch.float16,
        packed_query=True,
        mask_type="dense",
        out_dtype=torch.float16,
        output_scale=0.75,
        device="cuda",
        seed=2026071423,
    )
    case.q.zero_()
    case.k.zero_()
    case.v[:65].fill_(1.0)
    case.v[65:].fill_(2.0)

    actual = _run_one_shot(case)
    _assert_context_correct(actual, case)
    torch.testing.assert_close(
        actual[:33].float(),
        torch.full_like(actual[:33].float(), 0.75),
        rtol=0.0,
        atol=1e-3,
    )
    torch.testing.assert_close(
        actual[33:].float(),
        torch.full_like(actual[33:].float(), 1.5),
        rtol=0.0,
        atol=1e-3,
    )

    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, replace(case, k_lengths=(65, 65 + 257)))
    output = torch.full_like(actual, 8)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_wrapper(wrapper, case, out=output, validate=False)
    # Reassign the first request's K rows to its peer without changing storage.
    case.kv_indptr[1] = 0
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        output[:33].float(), torch.full_like(output[:33].float(), 8), rtol=0, atol=0
    )
    expected_peer = (65 + 2 * 257) / (65 + 257) * 0.75
    torch.testing.assert_close(
        output[33:].float(),
        torch.full_like(output[33:].float(), expected_peer),
        rtol=0,
        atol=1e-3,
    )


@pytest.mark.parametrize("paged", (False, True), ids=("contiguous", "paged"))
@pytest.mark.parametrize("window_left", (-1, 31), ids=("causal", "sliding-window"))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_packed_query_tails(paged: bool, window_left: int) -> None:
    """Partial packed_query Q tiles stay correct in eager launches and graph replay."""

    # Cover a tile crossing into the next request, a partial second tile,
    # and a final tile extending beyond the packed allocation.
    case_args = dict(
        q_lengths=(3, 130, 1),
        k_lengths=(33, 160, 17),
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=128,
        mask_type="causal",
        window_left=window_left,
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        seed=2026101401,
    )
    metadata = None
    if paged:
        case = _make_paged_context_case(qk_dtype=torch.bfloat16, **case_args)
        reference = case.reference
        wrapper = BatchPrefillPagedTSWrapper()
        metadata = _plan_paged_wrapper(wrapper, case)
        actual = _run_paged_wrapper(wrapper, case, metadata)
        q, k, v = reference.q, case.k_cache, case.v_cache
    else:
        reference = _make_context_case(
            qkv_dtype=torch.bfloat16, packed_query=True, **case_args
        )
        wrapper = BatchPrefillTSWrapper()
        _plan_wrapper(wrapper, reference)
        actual = _run_wrapper(wrapper, reference)
        q, k, v = reference.q, reference.k, reference.v
    _assert_context_correct(actual, reference)

    graph_out = torch.full_like(q, float("nan"), dtype=reference.out_dtype)
    graph = _capture_context_graph(
        wrapper,
        q,
        k,
        v,
        graph_out,
        metadata,
        qo_indptr=reference.qo_indptr,
        kv_indptr=reference.kv_indptr,
    )
    q.neg_()
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_context_correct(graph_out, reference)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_uniform_aligned_packed_dense_accuracy():
    case = _make_context_case(
        q_lengths=(33, 257),
        k_lengths=(128, 128),
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=256,
        qkv_dtype=_FP8,
        packed_query=True,
        mask_type="dense",
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=2026071510,
    )
    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["uniform_packed_lengths"] is False
    _assert_context_correct(_run_wrapper(wrapper, case), case)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_uniform_packed_offsets_accuracy():
    case = _make_context_case(
        q_lengths=(65, 65),
        k_lengths=(128, 128),
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=128,
        qkv_dtype=_FP8,
        packed_query=True,
        mask_type="dense",
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=2026071810,
    )
    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["uniform_packed_lengths"] is False
    _assert_context_correct(_run_wrapper(wrapper, case), case)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_uniform_packed_window_offsets_accuracy():
    case = _make_context_case(
        q_lengths=(33, 33),
        k_lengths=(65, 65),
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=128,
        qkv_dtype=torch.bfloat16,
        packed_query=True,
        mask_type="causal",
        window_left=31,
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=2026071811,
    )
    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["uniform_packed_lengths"] is False
    _assert_context_correct(_run_wrapper(wrapper, case), case)


@pytest.mark.parametrize("head_dim", (128, 192, 256), ids=("d128", "d192", "d256"))
@pytest.mark.parametrize("mask_type", ("dense", "causal"))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_qkbf16_pvfp8_accuracy(head_dim: int, mask_type: str):
    """QK-BF16/PV-FP8 stays accurate on both D topologies and both masks.

    Paired D128 runs the k_dtype != v_dtype staging path under the early
    tile-sum cadence, staged D256 under the split head-dimension cadence.
    """
    case = _make_context_case(
        q_lengths=(64, 96),
        k_lengths=(192, 160),
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=head_dim,
        qkv_dtype=torch.bfloat16,
        packed_query=True,
        mask_type=mask_type,
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=2026082701 + head_dim,
    )
    case = replace(case, v=case.v.to(_FP8))
    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    _assert_context_correct(_run_wrapper(wrapper, case), case)


@pytest.mark.parametrize("head_dim", (128, 192, 256), ids=("d128", "d192", "d256"))
@pytest.mark.parametrize("mask_type", ("dense", "causal"))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_paged_qkbf16_pvfp8_accuracy(
    head_dim: int, mask_type: str
):
    """A paged FP8 V cache reads through the same split staging path."""
    case = _make_paged_context_case(
        q_lengths=(33, 17),
        k_lengths=(129, 97),
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=head_dim,
        qk_dtype=torch.bfloat16,
        v_dtype=_FP8,
        mask_type=mask_type,
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        seed=2026082702 + head_dim,
    )
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)
    output = _run_paged_wrapper(wrapper, case, metadata)
    _assert_context_correct(output, case.reference)


def _mxfp8_plan_options(*, batch_size: int, seq_len: int, num_heads: int, **overrides):
    """Plan keywords of an MXFP8 Q/K plan: E8M0 Q/K dtype, E4M3 V, bf16 output."""
    options = dict(
        device="cuda:0",
        batch_size=batch_size,
        max_q_len=seq_len,
        max_kv_len=seq_len,
        num_qo_heads=num_heads,
        num_kv_heads=num_heads,
        head_dim=_HEAD_DIM,
        q_dtype=torch.float8_e8m0fnu,
        k_dtype=torch.float8_e8m0fnu,
        out_dtype=torch.bfloat16,
    )
    options.update(overrides)
    return options


# Every run keyword the MXFP8 tests below pass, checked against the live signature.
_MXFP8_RUN_KEYWORDS = ("q_scales", "k_scales", "output_scale", "softmax_scale")


def _plan_mxfp8(*, batch_size: int, seq_len: int, num_heads: int, **overrides):
    wrapper = BatchPrefillTSWrapper()
    wrapper.plan(
        **_mxfp8_plan_options(
            batch_size=batch_size, seq_len=seq_len, num_heads=num_heads, **overrides
        )
    )
    return wrapper


def test_attention_ts_context_mxfp8_tests_match_wrapper_signatures():
    """The MXFP8 helpers pass only keywords the wrapper declares, on any host."""
    plan_parameters = inspect.signature(BatchPrefillTSWrapper.plan).parameters
    run_parameters = inspect.signature(BatchPrefillTSWrapper.run).parameters
    options = _mxfp8_plan_options(
        batch_size=1, seq_len=128, num_heads=2, mask_type="causal", window_left=64
    )
    assert set(options) <= set(plan_parameters)
    assert set(_MXFP8_RUN_KEYWORDS) <= set(run_parameters)


def _dequantize_mxfp8(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Undo ``mxfp8_quantize_bshd``: ``[B, S, H, D]`` fp32 from the data and atoms."""
    batch_size, seq_len, num_heads, head_dim = data.shape
    tiles = scales.shape[2]
    # Atom byte 16 * (r % 32) + 4 * (r // 32) + block holds row r of the tile.
    per_row = (
        scales.view(batch_size, num_heads, tiles, 32, 4, head_dim // 32)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(batch_size, num_heads, tiles * 128, head_dim // 32)[:, :, :seq_len]
    )
    factor = torch.exp2(per_row.float() - 127.0).permute(0, 2, 1, 3)
    return data.float() * factor.repeat_interleave(32, dim=-1)


@pytest.mark.parametrize(
    ("batch_size", "seq_len", "num_heads", "mask_type"),
    [
        (1, 128, 2, "dense"),
        (1, 128, 2, "causal"),
        (1, 1024, 4, "dense"),
        (1, 1024, 4, "causal"),
        (2, 4176, 4, "dense"),
    ],
)
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_mxfp8_qk_accuracy(
    batch_size, seq_len, num_heads, mask_type
):
    """The kernel on MXFP8 Q/K equals fp32 attention on the dequantized operands."""
    torch.manual_seed(0)
    shape = (batch_size, seq_len, num_heads, _HEAD_DIM)
    q, k, v = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    )
    q8, q_scales = mxfp8_quantize_bshd(q)
    k8, k_scales = mxfp8_quantize_bshd(k)
    v_scale = v.abs().amax().float() / 448.0
    v8 = (v.float() / v_scale).to(_FP8)
    sm_scale = 1.0 / math.sqrt(_HEAD_DIM)
    wrapper = _plan_mxfp8(
        batch_size=batch_size, seq_len=seq_len, num_heads=num_heads, mask_type=mask_type
    )
    out = wrapper.run(
        q8,
        k8,
        v8,
        q_scales=q_scales,
        k_scales=k_scales,
        output_scale=v_scale.item(),
        softmax_scale=sm_scale,
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        _dequantize_mxfp8(q8, q_scales).transpose(1, 2),
        _dequantize_mxfp8(k8, k_scales).transpose(1, 2),
        (v8.float() * v_scale).transpose(1, 2),
        scale=sm_scale,
        is_causal=mask_type == "causal",
    ).transpose(1, 2)
    torch.testing.assert_close(out.float(), expected, rtol=5e-2, atol=5e-2)
    # E4M3 P and V bound the error; Gaussian data sits at 2.2e-2 to 2.7e-2.
    assert ((out.float() - expected).norm() / expected.norm()).item() < 3e-2


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_mxfp8_qk_plan_contract():
    """MXFP8 Q/K takes E4M3 V, and runs need both scale tensors."""
    with pytest.raises(NotImplementedError):
        _plan_mxfp8(batch_size=1, seq_len=128, num_heads=2, v_dtype=torch.bfloat16)
    wrapper = _plan_mxfp8(batch_size=1, seq_len=128, num_heads=2)
    q8 = torch.zeros((1, 128, 2, _HEAD_DIM), device="cuda", dtype=_FP8)
    with pytest.raises(ValueError, match="q_scales and k_scales"):
        wrapper.run(q8, q8, q8)
    plain = BatchPrefillTSWrapper()
    plain.plan(
        device="cuda:0",
        batch_size=1,
        max_q_len=128,
        max_kv_len=128,
        num_qo_heads=2,
        num_kv_heads=2,
        head_dim=_HEAD_DIM,
        q_dtype=_FP8,
        k_dtype=_FP8,
        out_dtype=torch.bfloat16,
    )
    scales = torch.zeros((1, 2, 1, 128, 4), device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError, match="q_scales and k_scales"):
        plain.run(q8, q8, q8, q_scales=scales, k_scales=scales)
    with pytest.raises(ValueError, match="q_scales and k_scales"):
        plain.run(q8, q8, q8, q_scales=scales)
    with pytest.raises(ValueError, match="aligned"):
        wrapper.run(q8, q8, q8, q_scales=scales.flatten()[1:513], k_scales=scales)
    # The linear [tokens, 4] scales of mxfp8_quantize have the byte count of the
    # atoms but not their order.
    with pytest.raises(ValueError, match="scale atoms"):
        wrapper.run(q8, q8, q8, q_scales=scales.reshape(256, 4), k_scales=scales)
    with pytest.raises(ValueError, match="q_scales and k_scales"):
        wrapper.run(q8, q8, q8, q_scales=scales)
    with pytest.raises(NotImplementedError):
        _plan_mxfp8(
            batch_size=1, seq_len=128, num_heads=2, mask_type="causal", window_left=64
        )


@pytest.mark.parametrize("head_dim", (128, 256), ids=("d128", "d256"))
@pytest.mark.parametrize(
    "k_lengths",
    (
        pytest.param((1152, 1152), id="uniform-aligned-long"),
        pytest.param((1025, 1153), id="mixed-partial-long"),
        pytest.param((65, 257), id="mixed-partial-short"),
    ),
)
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_paged_dense_k_mask_accuracy(
    head_dim: int,
    k_lengths: tuple[int, int],
):
    case = _make_paged_context_case(
        q_lengths=(33, 257),
        k_lengths=k_lengths,
        num_qo_heads=8,
        num_kv_heads=4,
        head_dim=head_dim,
        qk_dtype=_FP8,
        mask_type="dense",
        seed=2026071511 + head_dim + sum(k_lengths),
    )
    case = replace(
        case,
        reference=replace(case.reference, out_dtype=torch.bfloat16),
    )
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)
    output = _run_paged_wrapper(wrapper, case, metadata)
    _assert_context_correct(output, case.reference)


@pytest.mark.parametrize(
    ("head_dim", "stages_page_offsets"),
    (
        pytest.param(128, False, id="d128-direct-page-ids"),
        pytest.param(256, True, id="d256-staged-page-ids"),
    ),
)
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_paged_invalid_padding_ids_are_not_dereferenced(
    head_dim: int,
    stages_page_offsets: bool,
) -> None:
    """Both lookup paths ignore poisoned columns in a noncompact table."""

    case = _make_paged_context_case(
        q_lengths=(17, 17),
        k_lengths=(65, 33),
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=head_dim,
        qk_dtype=torch.bfloat16,
        mask_type="causal",
        output_scale=1.0,
        seed=2026090303 + head_dim,
    )
    invalid_page_id = int(case.k_cache.shape[0]) + 17
    metadata = _make_native_paged_metadata(
        case,
        extra_page_columns=2,
        row_stride_multiplier=2,
    )
    page_counts = tuple(
        math.ceil(length / case.page_size) for length in case.reference.k_lengths
    )
    for batch_idx, page_count in enumerate(page_counts):
        padding_count = metadata.block_tables.shape[1] - page_count
        metadata.block_tables[batch_idx, page_count:] = torch.tensor(
            tuple((-1, invalid_page_id)[offset % 2] for offset in range(padding_count)),
            dtype=torch.int32,
            device="cuda",
        )
    assert metadata.block_tables.stride(0) == 2 * metadata.block_tables.shape[1]
    assert metadata.block_tables.stride(1) == 1
    wrapper = BatchPrefillPagedTSWrapper()
    _plan_paged_wrapper(wrapper, case)

    cfg = FmhaTs(
        in_qk_dtype=BFloat16,
        in_pv_dtype=BFloat16,
        out_dtype=BFloat16,
        d=head_dim,
        is_persistent=True,
        is_causal=True,
        is_clc_dynamic=True,
        use_paged_kv=True,
        num_tokens_per_page=case.page_size,
        max_kv_len=max(case.reference.k_lengths),
    ).cfg
    assert cfg.stages_page_offsets_in_smem is stages_page_offsets
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["scheduler"] == "clc_dynamic_persistent"

    output = _run_paged_wrapper(wrapper, case, metadata)
    _assert_context_correct(output, case.reference)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize(
    "qkv_dtype",
    (_FP8, torch.bfloat16),
    ids=("fp8", "bf16"),
)
def test_attention_ts_context_d128_paged_s16k_runtime(qkv_dtype: torch.dtype):
    case = _make_paged_context_case(
        q_lengths=(1, 1),
        k_lengths=(16384, 16384),
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=128,
        qk_dtype=qkv_dtype,
        mask_type="dense",
        seed=2026071522,
    )
    if qkv_dtype == torch.bfloat16:
        # Both requests intentionally alias the same physical pages. Preserve
        # the matching logical reference while guarding repeated page IDs in
        # the public paged-KV path without adding another compiled shape.
        pages_per_request = 16384 // 32
        first_pages = case.paged_kv_indices[:pages_per_request]
        second_pages = case.paged_kv_indices[pages_per_request:]
        second_pages.copy_(first_pages)
        case.reference.k[16384:].copy_(case.reference.k[:16384])
        case.reference.v[16384:].copy_(case.reference.v[:16384])
        assert (
            torch.unique(case.paged_kv_indices).numel() < case.paged_kv_indices.numel()
        )
    case = replace(
        case,
        reference=replace(case.reference, out_dtype=torch.bfloat16),
    )
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["scheduler"] == "nonpersistent"
    output = _run_paged_wrapper(wrapper, case, metadata)
    _assert_context_correct(output, case.reference)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_fixed_window_tail_excludes_left_marker():
    # This shape has exactly one K/V tile in the head-paired window domain.
    # Every query's visible interval starts after K=0, so a marker at K=0
    # detects a tail path that applies only the causal right bound.
    case = _make_context_case(
        q_lengths=(33,),
        k_lengths=(65,),
        num_qo_heads=8,
        num_kv_heads=2,
        qkv_dtype=torch.bfloat16,
        packed_query=False,
        mask_type="causal",
        window_left=31,
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        device="cuda",
        seed=2026071419,
    )
    case.q.zero_()
    case.k.zero_()
    case.v.zero_()
    case.v[0, 0, :, 0] = 64.0

    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    actual = _run_wrapper(wrapper, case)
    _assert_context_correct(actual, case)
    assert torch.count_nonzero(actual) == 0


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_fixed_window_loop_excludes_right_marker():
    # The non-tile-aligned bottom-right offset makes K tile 0 a LOOP tile even
    # though its upper lanes are to the right of early query rows. A tail-only
    # right mask therefore leaks this marker into Q row zero.
    case = _make_context_case(
        q_lengths=(64,),
        k_lengths=(129,),
        num_qo_heads=8,
        num_kv_heads=2,
        qkv_dtype=torch.float16,
        packed_query=False,
        mask_type="causal",
        window_left=63,
        out_dtype=torch.float16,
        output_scale=1.0,
        device="cuda",
        seed=2026071424,
    )
    case.q.zero_()
    case.k.zero_()
    case.v.zero_()
    case.v[0, 66:, :, 0] = 64.0

    actual = _run_one_shot(case)
    _assert_context_correct(actual, case)
    assert torch.count_nonzero(actual[0, 0]) == 0


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("head_dim", (192, 256))
def test_attention_ts_context_fixed_head_paired_window_runtime(head_dim):
    case = _make_context_case(
        q_lengths=(64,),
        k_lengths=(129,),
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=head_dim,
        qkv_dtype=torch.bfloat16,
        packed_query=False,
        mask_type="causal",
        window_left=63,
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        device="cuda",
        seed=2026071623,
    )
    case.q.zero_()
    case.k.zero_()
    case.v.zero_()
    case.v[0, 66:, :, 0] = 64.0

    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    output = _run_wrapper(wrapper, case)
    _assert_context_correct(output, case)
    assert torch.count_nonzero(output[0, 0]) == 0


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_d256_bf16_fixed_dense_runtime():
    # BF16 D256 is the largest fixed-input footprint and therefore guards the
    # B200 dynamic-SMEM launch limit independently of automatic scheduling.
    case = _make_context_case(
        q_lengths=(129,),
        k_lengths=(257,),
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=256,
        qkv_dtype=torch.bfloat16,
        packed_query=False,
        mask_type="dense",
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=2026071625,
    )
    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)

    for _ in range(2):
        output = _run_wrapper(wrapper, case)
        _assert_context_correct(output, case)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize(
    ("qk_dtype", "out_dtype", "kv_length", "v_dtype"),
    (
        pytest.param(torch.bfloat16, torch.bfloat16, 256, None, id="bf16-full-ring"),
        pytest.param(
            torch.bfloat16,
            torch.bfloat16,
            993,
            None,
            id="bf16-split-rings-partial-tail",
        ),
        pytest.param(_FP8, torch.bfloat16, 256, None, id="fp8-full-ring"),
        pytest.param(_FP8, torch.bfloat16, 1024, None, id="fp8-split-rings"),
        pytest.param(
            torch.bfloat16,
            torch.bfloat16,
            993,
            _FP8,
            id="bf16-fp8v-split-rings-partial-tail",
        ),
    ),
)
def test_attention_ts_context_d256_paged_dense_persistent_capacity_runtime(
    qk_dtype: torch.dtype,
    out_dtype: torch.dtype,
    kv_length: int,
    v_dtype: Optional[torch.dtype],
):
    # Use more than three resident CTA waves across distinct batch page tables
    # while keeping Q compact. Eight pages retain the full page-ID ring and 32
    # pages select split K/V rings, covering the tight BF16 footprint and the
    # capacity-derived FP8 stage counts without a tuned staging cap.
    case = _make_paged_context_case(
        q_lengths=(1, 1, 1, 1),
        k_lengths=(kv_length,) * 4,
        num_qo_heads=128,
        num_kv_heads=32,
        head_dim=256,
        qk_dtype=qk_dtype,
        v_dtype=v_dtype,
        mask_type="dense",
        seed=2026071826,
    )
    case = replace(case, reference=replace(case.reference, out_dtype=out_dtype))
    if kv_length % case.page_size:
        # A 993-token domain still occupies 32 pages, selecting the reused
        # page-window schedule while leaving the final V page tail invalid.
        _poison_invalid_paged_v_tails(case)
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["scheduler"] == "static_persistent"
    if kv_length == 993:
        assert wrapper.plan_state.geometry.max_kv_len == 993
        resolved_v_dtype = v_dtype if v_dtype is not None else qk_dtype
        cfg = FmhaTs(
            in_qk_dtype=BFloat16 if qk_dtype == torch.bfloat16 else Float8E4M3FN,
            in_pv_dtype=(
                BFloat16 if resolved_v_dtype == torch.bfloat16 else Float8E4M3FN
            ),
            out_dtype=BFloat16,
            d=256,
            is_persistent=True,
            is_causal=False,
            use_paged_kv=True,
            num_tokens_per_page=case.page_size,
            max_kv_len=993,
        ).cfg
        assert cfg.reuses_page_table_windows
    output = _run_paged_wrapper(wrapper, case, metadata)
    _assert_context_correct(output, case.reference)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_d256_fp8_paged_dense_crosses_page_windows():
    """A persistent launch consumes two complete 64-ID windows per request."""

    case = _make_paged_context_case(
        q_lengths=(1, 1, 1, 1),
        k_lengths=(4096, 4096, 4096, 4096),
        num_qo_heads=64,
        num_kv_heads=4,
        head_dim=256,
        qk_dtype=_FP8,
        mask_type="dense",
        seed=2026071935,
    )
    case = replace(
        case,
        reference=replace(case.reference, out_dtype=torch.bfloat16),
    )
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)

    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["scheduler"] == "static_persistent"
    output = _run_paged_wrapper(wrapper, case, metadata)
    _assert_context_correct(output, case.reference)


@pytest.mark.parametrize("qkv_dtype", (torch.float16, torch.bfloat16, _FP8))
@pytest.mark.parametrize("out_dtype", (torch.float16, torch.bfloat16, _FP8))
@pytest.mark.parametrize("paged", (False, True))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_d192_output_dtypes(qkv_dtype, out_dtype, paged):
    """D192 uses the common input/output conversion contract, including tails."""
    if paged:
        case = _make_paged_context_case(
            q_lengths=(65,),
            k_lengths=(129,),
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=192,
            qk_dtype=qkv_dtype,
            out_dtype=out_dtype,
            mask_type="causal",
            window_left=31,
            seed=48192,
        )
        wrapper = BatchPrefillPagedTSWrapper()
        metadata = _plan_paged_wrapper(wrapper, case)
        actual = _run_paged_wrapper(wrapper, case, metadata)
        _assert_context_correct(actual, case.reference)
    else:
        case = _make_context_case(
            q_lengths=(65,),
            k_lengths=(129,),
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=192,
            qkv_dtype=qkv_dtype,
            out_dtype=out_dtype,
            packed_query=True,
            mask_type="causal",
            seed=48192,
        )
        wrapper = BatchPrefillTSWrapper()
        _plan_wrapper(wrapper, case)
        actual = _run_wrapper(wrapper, case)
        _assert_context_correct(actual, case)


@pytest.mark.parametrize("head_dim", (128, 192, 256))
@pytest.mark.parametrize("interleaved", (False, True))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("qkv_dtype", (torch.bfloat16, _FP8), ids=("bf16", "fp8"))
def test_attention_ts_context_paged_head_paired_window_runtime(
    head_dim, interleaved, qkv_dtype
):
    _check_paged_head_paired_window(head_dim, interleaved, qkv_dtype)


def _check_paged_head_paired_window(
    head_dim,
    interleaved,
    qkv_dtype,
    k_length=129,
    window_left=63,
    out_dtype=torch.bfloat16,
    poison_evicted_pages=False,
):
    case = _make_paged_context_case(
        q_lengths=(64,),
        k_lengths=(k_length,),
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=head_dim,
        qk_dtype=qkv_dtype,
        out_dtype=out_dtype,
        mask_type="causal",
        window_left=window_left,
        output_scale=1.0,
        seed=2026071624,
    )
    if interleaved:
        from dataclasses import replace

        pages, heads, block, dim = case.k_cache.shape
        storage = torch.empty(
            pages,
            block,
            heads,
            dim * 2,
            dtype=case.k_cache.dtype,
            device=case.k_cache.device,
        )
        view = storage.transpose(1, 2)
        view[..., :dim].copy_(case.k_cache)
        view[..., dim:].copy_(case.v_cache)
        case = replace(case, k_cache=view[..., :dim], v_cache=view[..., dim:])
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)
    if poison_evicted_pages:
        first_key = max(0, k_length - case.reference.q_lengths[0] - window_left)
        for page in metadata.block_tables[0, : first_key // case.page_size].tolist():
            case.k_cache[page].fill_(float("nan"))
            case.v_cache[page].fill_(float("nan"))
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["scheduler"] == "clc_dynamic_persistent"
    output = _run_paged_wrapper(wrapper, case, metadata)
    _assert_context_correct(output, case.reference)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_paged_wrapper(wrapper, case, metadata, out=output, validate=False)
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_context_correct(output, case.reference)

    metadata.seq_lens_kv.zero_()
    metadata.block_tables.fill_(-1)
    output.fill_(8)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        output.float(), torch.full_like(output.float(), 8), rtol=0, atol=0
    )


@pytest.mark.parametrize("head_dim,dtype", ((128, torch.bfloat16), (192, _FP8)))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_window_ignores_evicted_pages(head_dim, dtype):
    """Direct and staged page loads ignore NaNs in wholly retired pages."""
    _check_paged_head_paired_window(
        head_dim,
        True,
        dtype,
        k_length=2048,
        window_left=511,
        poison_evicted_pages=True,
    )


@pytest.mark.parametrize(
    ("q_lengths", "k_lengths", "expected_q_offset"),
    (
        pytest.param((257, 257), (257, 257), False, id="zero-offset-heavy-first"),
        pytest.param(
            (257, 257),
            (513, 513),
            True,
            id="bottom-right-natural",
        ),
    ),
)
@pytest.mark.parametrize(
    "qkv_dtype",
    (torch.bfloat16, _FP8),
    ids=("bf16", "fp8"),
)
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_d256_paged_dynamic_causal_runtime(
    q_lengths: tuple[int, ...],
    k_lengths: tuple[int, ...],
    expected_q_offset: bool,
    qkv_dtype: torch.dtype,
):
    """Conservative causal planning handles both runtime offset geometries."""

    case = _make_paged_context_case(
        q_lengths=q_lengths,
        k_lengths=k_lengths,
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=256,
        qk_dtype=qkv_dtype,
        mask_type="causal",
        output_scale=1.0,
        seed=2026071933 + int(expected_q_offset) + int(qkv_dtype == _FP8) * 100,
    )
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)

    assert wrapper.plan_state is not None
    assert wrapper.plan_state.geometry.uniform_packed_lengths is False
    assert wrapper.plan_state.geometry.has_q_offset is True
    assert dict(wrapper.plan_state.policy)["scheduler"] == "clc_dynamic_persistent"
    assert (q_lengths != k_lengths) is expected_q_offset

    direct_out = torch.full_like(
        case.reference.q,
        float("nan"),
        dtype=case.reference.out_dtype,
    )
    _run_paged_wrapper(wrapper, case, metadata, out=direct_out)
    graph_out = torch.full_like(direct_out, float("nan"))
    graph = _capture_context_graph(
        wrapper,
        case.reference.q,
        case.k_cache,
        case.v_cache,
        graph_out,
        metadata,
    )
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    _assert_context_correct(direct_out, case.reference)
    _assert_context_correct(graph_out, case.reference)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize(
    ("head_dim", "plan_k_lengths"),
    (
        pytest.param(128, (65, 33), id="d128-direct-page-ids"),
        pytest.param(256, (1057, 1025), id="d256-staged-page-window"),
    ),
)
def test_attention_ts_context_paged_graph_replay_reads_updated_fixed_metadata(
    head_dim: int,
    plan_k_lengths: tuple[int, int],
) -> None:
    """Captured runs reload noncompact page-table rows and lengths in place."""

    case = _make_paged_context_case(
        q_lengths=(17, 17),
        k_lengths=plan_k_lengths,
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=head_dim,
        qk_dtype=torch.bfloat16,
        mask_type="causal",
        output_scale=1.0,
        seed=2026090302 + head_dim,
    )
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(
        wrapper,
        case,
        extra_page_columns=1,
        row_stride_multiplier=2,
    )
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["scheduler"] == "clc_dynamic_persistent"

    cfg = FmhaTs(
        in_qk_dtype=BFloat16,
        in_pv_dtype=BFloat16,
        out_dtype=BFloat16,
        d=head_dim,
        is_persistent=True,
        is_causal=True,
        is_clc_dynamic=True,
        use_paged_kv=True,
        num_tokens_per_page=case.page_size,
        max_kv_len=max(plan_k_lengths),
    ).cfg
    assert cfg.stages_page_offsets_in_smem is (head_dim == 256)

    warmup_out = torch.empty_like(case.reference.q)
    _run_paged_wrapper(wrapper, case, metadata, out=warmup_out)

    graph_out = torch.full_like(case.reference.q, float("nan"))
    graph = _capture_context_graph(
        wrapper,
        case.reference.q,
        case.k_cache,
        case.v_cache,
        graph_out,
        metadata,
    )
    metadata_ptrs = tuple(
        tensor.data_ptr()
        for tensor in (
            metadata.block_tables,
            metadata.seq_lens_kv,
        )
    )
    metadata_stride = metadata.block_tables.stride()

    runtime_k_lengths = tuple(reversed(plan_k_lengths))
    runtime_page_counts = tuple(
        math.ceil(length / case.page_size) for length in runtime_k_lengths
    )
    runtime_page_indptr = _cumulative(runtime_page_counts)
    runtime_page_indices = tuple(range(1, runtime_page_indptr[-1] + 1))
    runtime_block_tables = torch.full_like(metadata.block_tables, -911)
    for batch_idx, (begin, end) in enumerate(itertools.pairwise(runtime_page_indptr)):
        runtime_block_tables[batch_idx, : end - begin] = torch.tensor(
            runtime_page_indices[begin:end], dtype=torch.int32, device="cuda"
        )
    if head_dim == 256:
        assert max(runtime_page_counts) > cfg.page_table_window_entries
    metadata.block_tables.copy_(runtime_block_tables)
    metadata.seq_lens_kv.copy_(
        torch.tensor(runtime_k_lengths, dtype=torch.int32, device="cuda")
    )
    assert metadata_ptrs == tuple(
        tensor.data_ptr()
        for tensor in (
            metadata.block_tables,
            metadata.seq_lens_kv,
        )
    )
    assert metadata.block_tables.stride() == metadata_stride

    def gather_logical_cache(cache: torch.Tensor) -> torch.Tensor:
        requests = []
        for batch_idx, k_length in enumerate(runtime_k_lengths):
            page_begin = runtime_page_indptr[batch_idx]
            page_end = runtime_page_indptr[batch_idx + 1]
            page_ids = runtime_page_indices[page_begin:page_end]
            requests.append(
                cache[list(page_ids)]
                .permute(0, 2, 1, 3)
                .reshape(-1, cache.shape[1], cache.shape[3])[:k_length]
            )
        return torch.cat(requests)

    runtime_reference = replace(
        case.reference,
        k=gather_logical_cache(case.k_cache),
        v=gather_logical_cache(case.v_cache),
        kv_indptr=torch.tensor(
            _cumulative(runtime_k_lengths), dtype=torch.int32, device="cuda"
        ),
        k_lengths=runtime_k_lengths,
    )
    expected = _context_reference(runtime_reference)

    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    one_shot_out = batch_prefill_with_paged_kv_cache(
        case.reference.q,
        case.k_cache,
        case.v_cache,
        metadata.qo_indptr,
        metadata.block_tables,
        metadata.seq_lens_kv,
        page_size=case.page_size,
        mask_type=case.reference.mask_type,
        softmax_scale=case.reference.softmax_scale,
        output_scale=case.reference.output_scale,
        out_dtype=case.reference.out_dtype,
    )

    _assert_context_correct(graph_out, runtime_reference, expected=expected)
    _assert_context_correct(one_shot_out, runtime_reference, expected=expected)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_d256_fixed_causal_single_tile_runtime():
    case = _make_context_case(
        q_lengths=(65,),
        k_lengths=(65,),
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=256,
        qkv_dtype=torch.bfloat16,
        packed_query=False,
        mask_type="causal",
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=2026071519,
    )
    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    assert wrapper.plan_state is not None
    output = _run_wrapper(wrapper, case)
    _assert_context_correct(output, case)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_paged_one_shot_causal_partial_tail_d256():
    case = _make_paged_context_case(
        q_lengths=(17, 65),
        # Cross the 128-token KV tile boundary so poisoned V tails also
        # exercise nonzero logical tile/page coordinates.
        k_lengths=(177, 193),
        num_qo_heads=8,
        num_kv_heads=4,
        head_dim=256,
        qk_dtype=torch.float16,
        mask_type="causal",
        seed=2026071520,
    )
    _poison_invalid_paged_v_tails(case)
    metadata = _make_native_paged_metadata(case)
    output = torch.full_like(case.reference.q, float("inf"))
    returned = batch_prefill_with_paged_kv_cache(
        case.reference.q,
        case.k_cache,
        case.v_cache,
        case.qo_indptr,
        metadata.block_tables,
        metadata.seq_lens_kv,
        page_size=32,
        mask_type="causal",
        softmax_scale=case.reference.softmax_scale,
        output_scale=case.reference.output_scale,
        out_dtype=case.reference.out_dtype,
        out=output,
    )
    assert returned is output
    assert case.paged_kv_last_page_len.tolist() == [17, 1]
    assert case.paged_kv_indices.tolist() != list(range(case.paged_kv_indices.numel()))
    _assert_context_correct(output, case.reference)


@pytest.mark.parametrize("head_dim", (128, 256), ids=("d128", "d256"))
@pytest.mark.parametrize("paged", (False, True), ids=("packed_query", "paged"))
@pytest.mark.parametrize(
    "qkv_dtype",
    (torch.bfloat16, _FP8),
    ids=("bf16", "fp8"),
)
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_live_q_offsets_expand_causal_domain_on_graph_replay(
    paged: bool,
    head_dim: int,
    qkv_dtype: torch.dtype,
):
    """Live Q offsets must drive the causal K-tile count for each request.

    Both plans have total_q=564 and max(Sq)=500. Redistributing the same Q
    storage from (500, 64) to (64, 500) raises request zero's bottom-right
    offset from 500 to 936. A domain frozen at the plan-time maximum omits the
    K/V tail [768:1000], which the deterministic V marker makes observable.
    """

    plan_q_lengths = (500, 64)
    replay_q_lengths = (64, 500)
    k_lengths = (1000, 500)
    assert replay_q_lengths[0] < k_lengths[0]
    assert replay_q_lengths[1] == k_lengths[1]
    runtime_qo_indptr = torch.tensor(
        _cumulative(replay_q_lengths), dtype=torch.int32, device="cuda"
    )
    paged_metadata = None

    if paged:
        paged_case = _make_paged_context_case(
            q_lengths=plan_q_lengths,
            k_lengths=k_lengths,
            num_qo_heads=4,
            num_kv_heads=4,
            head_dim=head_dim,
            qk_dtype=qkv_dtype,
            mask_type="causal",
            output_scale=1.0,
            seed=2026071931 + head_dim + (1 if qkv_dtype == _FP8 else 0),
        )
        paged_case = replace(
            paged_case,
            reference=replace(paged_case.reference, out_dtype=torch.bfloat16),
        )
        reference = paged_case.reference
        reference.q.zero_()
        reference.k.zero_()
        reference.v.zero_()
        reference.v[768:1000].fill_(1.0)
        paged_case.k_cache.zero_()
        paged_case.v_cache.zero_()
        page_ids = paged_case.paged_kv_indices.tolist()
        page_offsets = paged_case.paged_kv_indptr.tolist()
        request_zero_page_begin = page_offsets[0]
        for logical_page in range(768 // 32, math.ceil(1000 / 32)):
            physical_page = page_ids[request_zero_page_begin + logical_page]
            page_extent = min(32, 1000 - logical_page * 32)
            paged_case.v_cache[physical_page, :, :page_extent].fill_(1.0)

        # Reconstruct logical V from the nonidentity page table so the marker
        # cannot accidentally spill into request one or page-tail padding.
        logical_v_pages = []
        for batch_idx, k_length in enumerate(k_lengths):
            for logical_page in range(math.ceil(k_length / 32)):
                physical_page = page_ids[page_offsets[batch_idx] + logical_page]
                page_extent = min(32, k_length - logical_page * 32)
                logical_v_pages.append(
                    paged_case.v_cache[physical_page, :, :page_extent].permute(1, 0, 2)
                )
        torch.testing.assert_close(
            torch.cat(logical_v_pages), reference.v, rtol=0.0, atol=0.0
        )

        wrapper = BatchPrefillPagedTSWrapper()
        paged_metadata = _plan_paged_wrapper(wrapper, paged_case)
        q = reference.q
        k = paged_case.k_cache
        v = paged_case.v_cache
        qo_indptr = paged_case.qo_indptr
    else:
        reference = _make_context_case(
            q_lengths=plan_q_lengths,
            k_lengths=k_lengths,
            num_qo_heads=4,
            num_kv_heads=4,
            head_dim=head_dim,
            qkv_dtype=qkv_dtype,
            packed_query=True,
            mask_type="causal",
            out_dtype=torch.bfloat16,
            output_scale=1.0,
            device="cuda",
            seed=2026071931 + head_dim + (1 if qkv_dtype == _FP8 else 0),
        )
        reference.q.zero_()
        reference.k.zero_()
        reference.v.zero_()
        reference.v[768:1000].fill_(1.0)

        wrapper = BatchPrefillTSWrapper()
        _plan_wrapper(wrapper, reference)
        q = reference.q
        k = reference.k
        v = reference.v
        assert reference.qo_indptr is not None
        qo_indptr = reference.qo_indptr

    assert wrapper.plan_state is not None
    policy = wrapper.plan_state.policy
    assert dict(policy)["scheduler"] == "clc_dynamic_persistent"
    graph_out = torch.full_like(q, float("nan"), dtype=reference.out_dtype)
    graph = _capture_context_graph(
        wrapper,
        q,
        k,
        v,
        graph_out,
        paged_metadata,
        qo_indptr=qo_indptr,
        kv_indptr=reference.kv_indptr,
    )

    qo_indptr.copy_(runtime_qo_indptr)
    runtime_reference = replace(
        reference,
        qo_indptr=qo_indptr,
        q_lengths=replay_q_lengths,
    )
    expected = _context_reference(runtime_reference)

    direct_out = torch.full_like(q, float("nan"), dtype=reference.out_dtype)
    if paged_metadata is None:
        wrapper.run(
            q,
            k,
            v,
            qo_indptr,
            reference.kv_indptr,
            max_q_len=max(replay_q_lengths),
            max_kv_len=max(k_lengths),
            out=direct_out,
        )
    else:
        wrapper.run(
            q,
            k,
            v,
            paged_metadata.qo_indptr,
            paged_metadata.block_tables,
            paged_metadata.seq_lens_kv,
            max_q_len=max(replay_q_lengths),
            max_kv_len=max(k_lengths),
            out=direct_out,
        )
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    # Check graph replay first so this specifically locks down live metadata
    # behavior under capture; the direct launch must obey the same contract.
    _assert_context_correct(graph_out, runtime_reference, expected=expected)
    _assert_context_correct(direct_out, runtime_reference, expected=expected)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_live_zero_offset_qk_redistribution_graph_replay():
    """Live Q/K redistribution preserves D128 zero-offset paired semantics."""

    plan_lengths = (500, 64)
    replay_lengths = (300, 264)
    assert all(math.ceil(length / 128) == 3 for length in replay_lengths)
    case = _make_context_case(
        q_lengths=plan_lengths,
        k_lengths=plan_lengths,
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=128,
        qkv_dtype=torch.bfloat16,
        packed_query=True,
        mask_type="causal",
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        device="cuda",
        seed=2026071932,
    )
    case.q.zero_()
    case.k.zero_()
    runtime_v_rows = torch.cat(
        tuple(
            torch.arange(1, length + 1, dtype=torch.float32, device="cuda") / length
            for length in replay_lengths
        )
    ).to(torch.bfloat16)
    case.v.copy_(runtime_v_rows[:, None, None].expand_as(case.v))

    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    assert wrapper.plan_state is not None
    assert wrapper.plan_state.geometry.has_q_offset is True
    assert dict(wrapper.plan_state.policy)["pairing"] == "query"
    assert dict(wrapper.plan_state.policy)["uniform_packed_lengths"] is False

    graph_out = torch.full_like(case.q, float("nan"), dtype=case.out_dtype)
    graph = _capture_context_graph(
        wrapper,
        case.q,
        case.k,
        case.v,
        graph_out,
        qo_indptr=case.qo_indptr,
        kv_indptr=case.kv_indptr,
    )

    runtime_indptr = torch.tensor(
        _cumulative(replay_lengths), dtype=torch.int32, device="cuda"
    )
    assert case.qo_indptr is not None and case.kv_indptr is not None
    case.qo_indptr.copy_(runtime_indptr)
    case.kv_indptr.copy_(runtime_indptr)
    runtime_reference = replace(
        case,
        q_lengths=replay_lengths,
        k_lengths=replay_lengths,
    )
    expected = _context_reference(runtime_reference)

    direct_out = torch.full_like(case.q, float("nan"), dtype=case.out_dtype)
    _run_wrapper(wrapper, case, out=direct_out)
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    _assert_context_correct(graph_out, runtime_reference, expected=expected)
    _assert_context_correct(direct_out, runtime_reference, expected=expected)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_live_k_redistribution_graph_replay():
    """Live K offsets independently update causal domains and right bounds."""

    q_lengths = (64, 500)
    plan_k_lengths = (1000, 500)
    replay_k_lengths = (500, 1000)
    case = _make_context_case(
        q_lengths=q_lengths,
        k_lengths=plan_k_lengths,
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=128,
        qkv_dtype=torch.bfloat16,
        packed_query=True,
        mask_type="causal",
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        device="cuda",
        seed=2026071937,
    )
    case.q.zero_()
    case.k.zero_()
    marker = (
        torch.arange(
            1,
            case.v.shape[0] + 1,
            dtype=torch.float32,
            device=case.v.device,
        )
        / case.v.shape[0]
    )
    case.v.copy_(marker[:, None, None].expand_as(case.v).to(case.v.dtype))

    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    graph_out = torch.full_like(case.q, float("nan"), dtype=case.out_dtype)
    graph = _capture_context_graph(
        wrapper,
        case.q,
        case.k,
        case.v,
        graph_out,
        qo_indptr=case.qo_indptr,
        kv_indptr=case.kv_indptr,
    )

    assert case.kv_indptr is not None
    case.kv_indptr.copy_(
        torch.tensor(_cumulative(replay_k_lengths), dtype=torch.int32, device="cuda")
    )
    runtime_reference = replace(case, k_lengths=replay_k_lengths)
    expected = _context_reference(runtime_reference)

    direct_out = torch.full_like(case.q, float("nan"), dtype=case.out_dtype)
    _run_wrapper(wrapper, case, out=direct_out)
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    _assert_context_correct(graph_out, runtime_reference, expected=expected)
    _assert_context_correct(direct_out, runtime_reference, expected=expected)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_paged_window_live_q_redistribution_graph_replay():
    """Finite-window start and right masks follow live packed_query Q offsets."""

    plan_q_lengths = (48, 16)
    replay_q_lengths = (16, 48)
    case = _make_paged_context_case(
        q_lengths=plan_q_lengths,
        k_lengths=(65, 65),
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=128,
        qk_dtype=torch.bfloat16,
        mask_type="causal",
        window_left=31,
        output_scale=1.0,
        seed=2026071938,
    )
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)
    graph_out = torch.full_like(
        case.reference.q, float("nan"), dtype=case.reference.out_dtype
    )
    graph = _capture_context_graph(
        wrapper,
        case.reference.q,
        case.k_cache,
        case.v_cache,
        graph_out,
        metadata,
    )

    case.qo_indptr.copy_(
        torch.tensor(_cumulative(replay_q_lengths), dtype=torch.int32, device="cuda")
    )
    runtime_reference = replace(case.reference, q_lengths=replay_q_lengths)
    expected = _context_reference(runtime_reference)

    direct_out = torch.full_like(graph_out, float("nan"))
    _run_paged_wrapper(wrapper, case, metadata, out=direct_out)
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    _assert_context_correct(graph_out, runtime_reference, expected=expected)
    _assert_context_correct(direct_out, runtime_reference, expected=expected)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_paged_window_graph_replay_writes_fresh_output():
    case = _make_paged_context_case(
        q_lengths=(33,),
        k_lengths=(65,),
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=128,
        qk_dtype=_FP8,
        mask_type="causal",
        window_left=31,
        seed=2026071521,
    )
    wrapper = BatchPrefillPagedTSWrapper()
    metadata = _plan_paged_wrapper(wrapper, case)
    assert wrapper.plan_state is not None
    assert dict(wrapper.plan_state.policy)["scheduler"] == "clc_dynamic_persistent"
    output = torch.full_like(case.reference.q, float("nan"))
    assert _run_paged_wrapper(wrapper, case, metadata, out=output) is output
    _assert_context_correct(output, case.reference)

    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_paged_wrapper(
            wrapper, case, metadata, out=output, validate=False
        )
    assert captured is output
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_context_correct(output, case.reference)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_supplied_out_stream_and_cuda_graph():
    first = _make_context_case(
        q_lengths=(65,),
        k_lengths=(65,),
        num_qo_heads=8,
        num_kv_heads=2,
        qkv_dtype=torch.bfloat16,
        packed_query=False,
        mask_type="causal",
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=2026071420,
    )
    second = _make_context_case(
        q_lengths=first.q_lengths,
        k_lengths=first.k_lengths,
        num_qo_heads=8,
        num_kv_heads=2,
        qkv_dtype=torch.bfloat16,
        packed_query=False,
        mask_type="causal",
        out_dtype=torch.bfloat16,
        device="cuda",
        seed=2026071421,
    )

    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, first)

    shared_out = torch.full_like(first.q, float("nan"), dtype=first.out_dtype)
    returned = _run_wrapper(wrapper, first, out=shared_out)
    assert returned is shared_out
    _assert_context_correct(shared_out, first)
    first_result = shared_out.clone()

    worker_stream = torch.cuda.Stream()
    complete = torch.cuda.Event()
    worker_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(worker_stream):
        shared_out.fill_(float("nan"))
        returned = _run_wrapper(wrapper, second, out=shared_out)
        assert returned is shared_out
        complete.record()
    torch.cuda.current_stream().wait_event(complete)
    _assert_context_correct(shared_out, second)
    assert not torch.equal(shared_out, first_result)

    graph_out = torch.full_like(second.q, float("nan"), dtype=second.out_dtype)
    _run_wrapper(wrapper, second, out=graph_out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_wrapper(wrapper, second, out=graph_out, validate=False)
    assert captured is graph_out
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_context_correct(graph_out, second)


@pytest.mark.parametrize("heads", [6, 96])
@_REQUIRES_CONTEXT_STATS_GPU
def test_attention_ts_context_mla_chunk_merge(heads):
    """Merge a dense cached prefix with a causal suffix, for TP16 and DP heads."""
    dtype = torch.bfloat16
    torch.manual_seed(314)
    q = torch.randn(1, 129, heads, 192, device="cuda").to(dtype)
    k = torch.randn(1, 385, heads, 192, device="cuda").to(dtype)
    v = torch.randn(1, 385, heads, 128, device="cuda").to(dtype)
    pieces = []
    for start, end, mask in ((0, 128, "dense"), (128, 385, "causal")):
        wrapper = BatchPrefillTSWrapper()
        wrapper.plan(
            device=q.device,
            batch_size=1,
            max_q_len=129,
            max_kv_len=end - start,
            num_qo_heads=heads,
            num_kv_heads=heads,
            head_dim=192,
            head_dim_vo=128,
            q_dtype=dtype,
            k_dtype=dtype,
            out_dtype=torch.bfloat16,
            mask_type=mask,
            lse_mode="base2",
        )
        stats = torch.empty(q.shape[:-1], device="cuda")
        out = wrapper.run(
            q,
            k[0, start:end].unsqueeze(0),
            v[0, start:end].unsqueeze(0),
            lse=stats,
        )
        pieces.append((out.float(), stats))
    (o0, s0), (o1, s1) = pieces
    maximum = torch.maximum(s0, s1)
    w0 = (s0 - maximum).exp2()
    w1 = (s1 - maximum).exp2()
    merged = (o0 * w0[..., None] + o1 * w1[..., None]) / (w0 + w1)[..., None]
    scores = torch.einsum("bqhd,bkhd->bqhk", q.float(), k.float()) / math.sqrt(192)
    mask = torch.arange(385, device="cuda")[None, :] > (
        256 + torch.arange(129, device="cuda")[:, None]
    )
    scores.masked_fill_(mask[None, :, None, :], -torch.inf)
    expected = torch.einsum("bqhk,bkhd->bqhd", scores.softmax(-1), v.float())
    torch.testing.assert_close(merged, expected, atol=0.01, rtol=0.02)
    relative_rms = (merged - expected).square().mean() / expected.square().mean()
    assert relative_rms.sqrt() < 0.01


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    ("packed_query", "q_lens", "k_lens", "large_masked_scores"),
    [
        pytest.param(False, (65,), (65,), False, id="fixed-b1-single-tile"),
        pytest.param(False, (257, 257), (513, 513), False, id="fixed-b2-partial"),
        pytest.param(False, (128,) * 4, (256,) * 4, False, id="fixed-b4-aligned"),
        pytest.param(True, (257,), (513,), False, id="packed_query-b1-partial"),
        pytest.param(True, (256, 256), (512, 512), False, id="packed_query-b2-replay"),
        pytest.param(True, (65, 257), (129, 513), False, id="packed_query-b2-mixed"),
        pytest.param(
            True,
            (1, 127, 128, 385),
            (65, 128, 257, 513),
            False,
            id="packed_query-b4-mixed",
        ),
        pytest.param(False, (257,), (513,), True, id="fixed-b1-large-masked-scores"),
    ],
)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_mla_prefill(
    dtype, out_dtype, packed_query, q_lens, k_lens, large_masked_scores, causal
):
    """Validate batched MLA with fixed/ragged lengths, dtype pairs and graph replay."""
    torch.manual_seed(123)
    batch_size = len(q_lens)
    hq, hkv = (8, 2) if packed_query else (96, 1)
    q = torch.randn(sum(q_lens), hq, 192, device="cuda")
    k = torch.randn(sum(k_lens), hkv, 192, device="cuda")
    v = torch.randn(sum(k_lens), hkv, 128, device="cuda")
    if large_masked_scores:
        # The first row's visible keys have strongly negative scores, while
        # future keys in the same K tile are strongly positive. Including a
        # masked maximum would underflow every valid probability. Put the
        # signal in the separate 64-element QK tail as well.
        q.zero_()
        k.zero_()
        q[..., 128:] = 16
        k[..., 128:] = 16
        k[: k_lens[0] - q_lens[0] + 1, :, 128:] = -16
    # Exercise descales with large FP8 operands, as in the benchmark.
    operand_scale = 16 if dtype == torch.float8_e4m3fn else 1
    q = (q * operand_scale).to(dtype)
    k = (k * operand_scale).to(dtype)
    v = (v * operand_scale).to(dtype)
    softmax_scale = 1 / (math.sqrt(192) * operand_scale**2)
    output_scale = 0.75 / operand_scale
    qo = (
        torch.tensor(_cumulative(q_lens), device="cuda", dtype=torch.int32)
        if packed_query
        else None
    )
    ko = (
        torch.tensor(_cumulative(k_lens), device="cuda", dtype=torch.int32)
        if packed_query
        else None
    )

    def reference(q_lengths, k_lengths):
        expected = []
        q_offset = k_offset = 0
        for nq, nk in zip(q_lengths, k_lengths, strict=True):
            qr = q[q_offset : q_offset + nq].float().transpose(0, 1)
            kr = k[k_offset : k_offset + nk].float().transpose(0, 1)
            vr = v[k_offset : k_offset + nk].float().transpose(0, 1)
            kr = kr.repeat_interleave(hq // hkv, dim=0)
            vr = vr.repeat_interleave(hq // hkv, dim=0)
            scores = (qr @ kr.transpose(-1, -2)) * softmax_scale
            if causal:
                mask = torch.arange(nk, device="cuda")[None, :] > (
                    nk - nq + torch.arange(nq, device="cuda")[:, None]
                )
                scores.masked_fill_(mask, -torch.inf)
            expected.append((scores.softmax(-1) @ vr).transpose(0, 1) * output_scale)
            q_offset += nq
            k_offset += nk
        return torch.cat(expected)

    expected = reference(q_lens, k_lens)
    if not packed_query:
        q = q.reshape(batch_size, q_lens[0], hq, 192)
        k = k.reshape(batch_size, k_lens[0], hkv, 192)
        v = v.reshape(batch_size, k_lens[0], hkv, 128)
        expected = expected.reshape(batch_size, q_lens[0], hq, 128)
    out = torch.empty((*q.shape[:-1], 128), dtype=out_dtype, device="cuda")
    replay_shift = (
        min(129, q_lens[-1] - 1, k_lens[0] - q_lens[0])
        if packed_query and batch_size > 1
        else 0
    )
    wrapper = BatchPrefillTSWrapper()
    wrapper.plan(
        device=q.device,
        batch_size=batch_size,
        max_q_len=max(q_lens) + replay_shift,
        # Packed replays can reassign the first request's K rows to its peer.
        max_kv_len=sum(k_lens) if packed_query else max(k_lens),
        num_qo_heads=hq,
        num_kv_heads=hkv,
        head_dim=192,
        head_dim_vo=128,
        q_dtype=dtype,
        k_dtype=dtype,
        packed_query=packed_query,
        mask_type="causal" if causal else "dense",
        softmax_scale=softmax_scale,
        output_scale=output_scale,
        out_dtype=out_dtype,
    )
    actual = wrapper.run(q, k, v, qo, ko, out=out)
    assert actual is out
    assert actual.shape == expected.shape
    has_fp8 = torch.float8_e4m3fn in (dtype, out_dtype)
    atol, rtol = (0.13, 0.05) if has_fp8 else (0.01, 0.02)
    torch.testing.assert_close(actual.float(), expected, atol=atol, rtol=rtol)
    relative_l2 = torch.linalg.vector_norm(
        actual.float() - expected
    ) / torch.linalg.vector_norm(expected)
    assert relative_l2.item() < (0.05 if has_fp8 else 0.01)
    allocated = batch_prefill(
        q,
        k,
        v,
        qo_indptr=qo,
        kv_indptr=ko,
        mask_type="causal" if causal else "dense",
        softmax_scale=softmax_scale,
        output_scale=output_scale,
        out_dtype=out_dtype,
    )
    assert allocated.shape == out.shape and allocated.dtype == out_dtype
    torch.testing.assert_close(allocated.float(), expected, atol=atol, rtol=rtol)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q, k, v, qo, ko, out=out, validate=False)
    out.zero_()
    graph.replay()
    torch.testing.assert_close(out.float(), expected, atol=atol, rtol=rtol)
    if replay_shift:
        # Reuse the captured plan and storage while changing request lengths.
        # In the equal-length case this also activates a previously empty Q tile.
        changed_q = list(q_lens)
        changed_q[0] += replay_shift
        changed_q[-1] -= replay_shift
        qo[1:-1].add_(replay_shift)
        out.zero_()
        graph.replay()
        torch.testing.assert_close(
            out.float(), reference(changed_q, k_lens), atol=atol, rtol=rtol
        )
        changed_k = list(k_lens)
        changed_k[0] += 1
        changed_k[-1] -= 1
        ko[1:-1].add_(1)
        out.zero_()
        graph.replay()
        torch.testing.assert_close(
            out.float(), reference(changed_q, changed_k), atol=atol, rtol=rtol
        )
    if packed_query and batch_size > 1:
        expected_live = out.float().clone()
        saved_k_boundary = ko[1].clone()
        first_q_end = int(qo[1])
        ko[1] = 0
        out.fill_(8)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out[:first_q_end].float(),
            torch.full_like(out[:first_q_end].float(), 8),
            rtol=0,
            atol=0,
        )
        ko[1].copy_(saved_k_boundary)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), expected_live, rtol=0, atol=0)
    with pytest.raises(ValueError, match="out must have shape"):
        wrapper.run(q, k, v, qo, ko, out=torch.empty_like(q, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="v must have"):
        wrapper.run(q, k, torch.empty_like(k), qo, ko)


# ---------------------------------------------------------------------------
# Two-CTA UMMA (SM103 dense contiguous D128)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "qk_dtype,pv_dtype",
    ((torch.bfloat16, torch.bfloat16), (torch.bfloat16, _FP8), (_FP8, _FP8)),
    ids=("pv-bf16", "pv-fp8", "qkv-fp8"),
)
@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads", ((2, 2), (4, 2), (3, 1)), ids=("mha", "gqa2", "gqa3")
)
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_two_cta_matches_single_cta(
    monkeypatch, qk_dtype, pv_dtype, num_qo_heads, num_kv_heads
):
    """The paired kernel reproduces the single-CTA kernel and the reference.

    8200 tokens give 33 query tiles of 256 rows per (batch, head): the odd count
    exercises the even-grid padding of the cluster launch, and the 8-row remainder
    exercises the partial last tile under two-CTA. The GQA cases check that both
    CTAs of a cluster stage the K/V head of the Q head they share. The device
    default is overridden both ways so the kernel is exercised on SM100 as well
    as SM103, where it is the default.
    """

    case = _make_context_case(
        q_lengths=(8200, 8200),
        k_lengths=(8200, 8200),
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        qkv_dtype=qk_dtype,
        packed_query=False,
        mask_type="dense",
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        seed=2026092201,
    )
    if pv_dtype is _FP8 and case.v.dtype is not _FP8:
        case = replace(case, v=case.v.to(_FP8))

    _patch_context(
        monkeypatch, "default_two_cta_umma", lambda device_index, qk_bits: True
    )
    two_cta = BatchPrefillTSWrapper()
    context_compile.context_compile_spec.cache_clear()
    _plan_wrapper(two_cta, case)
    assert two_cta.plan_state is not None
    assert dict(two_cta.plan_state.policy)["scheduler"] == "nonpersistent"
    out_two_cta = _run_wrapper(two_cta, case)
    _assert_context_correct(out_two_cta, case)

    _patch_context(
        monkeypatch, "default_two_cta_umma", lambda device_index, qk_bits: False
    )
    single_cta = BatchPrefillTSWrapper()
    context_compile.context_compile_spec.cache_clear()
    _plan_wrapper(single_cta, case)
    out_single_cta = _run_wrapper(single_cta, case)
    # Same per-row arithmetic in both forms; only the MMA M extent and the K/V
    # staging differ, so the outputs agree to bf16 rounding.
    torch.testing.assert_close(
        out_two_cta.float(), out_single_cta.float(), atol=2e-3, rtol=1e-2
    )

    context_compile.context_compile_spec.cache_clear()


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_variable_window_replanned_sizes():
    """Replanned problem sizes retain numerical accuracy and graph replay."""
    wrapper = BatchPrefillTSWrapper()
    for batch, sq, sk in ((2, 33, 200), (2, 33, 256), (3, 129, 385)):
        case = _make_context_case(
            q_lengths=(sq,) * batch,
            k_lengths=(sk,) * batch,
            num_qo_heads=4,
            num_kv_heads=2,
            qkv_dtype=torch.bfloat16,
            packed_query=False,
            mask_type="variable_window",
            seed=90800 + sq,
        )
        ends = (
            (torch.arange(sq, device="cuda", dtype=torch.int32) + sk - sq)
            .expand(batch, -1)
            .clone()
        )
        starts = (ends - 17).clamp_min(0)

        wrapper.plan(
            device="cuda",
            num_qo_heads=4,
            num_kv_heads=2,
            head_dim=128,
            q_dtype=torch.bfloat16,
            k_dtype=torch.bfloat16,
            mask_type="variable_window",
            output_scale=0.75,
            batch_size=batch,
            max_q_len=sq,
            max_kv_len=sk,
        )

        def run(out=None, validate=True):
            return wrapper.run(
                case.q,
                case.k,
                case.v,
                variable_window_token_starts=starts,
                variable_window_token_ends=ends,
                out=out,
                validate=validate,
            )

        output = run()
        _assert_context_correct(
            output, case, expected=_variable_window_reference(case, starts, ends)
        )
    out = torch.empty_like(output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out=out, validate=False)
    ends.add_(1).clamp_(max=sk - 1)
    starts.copy_((ends - 17).clamp_min(0))
    graph.replay()
    torch.cuda.synchronize()
    _assert_context_correct(
        out, case, expected=_variable_window_reference(case, starts, ends)
    )


def _softmax_statistics_reference(q, k, v, *, scale, sinks, window=-1, causal=True):
    """Compute bottom-right causal output and natural-log LSE in FP32."""
    ratio = q.shape[-2] // k.shape[-2]
    k, v = (t.float().repeat_interleave(ratio, -2) for t in (k, v))
    scores = torch.einsum("qhd,khd->qhk", q.float(), k) * scale
    ends = torch.arange(q.shape[0], device=q.device) + k.shape[0] - q.shape[0]
    keys = torch.arange(k.shape[0], device=q.device)
    visible = keys[None] <= ends[:, None]
    if window >= 0:
        visible &= keys[None] >= ends[:, None] - window
    if causal:
        scores.masked_fill_(~visible[:, None], -torch.inf)
    lse = torch.logaddexp(torch.logsumexp(scores, -1), sinks[None])
    return torch.einsum("qhk,khd->qhd", torch.exp(scores - lse[..., None]), v), lse


@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize(
    "dtype,dim,kind,mode",
    (
        (torch.bfloat16, 128, "fixed", "base2"),
        (_FP8, 128, "packed_query", "base2"),
        (_FP8, 128, "paged", "base2"),
        (torch.bfloat16, 256, "paged", "base2"),
    ),
)
def test_attention_ts_context_final_statistics(dtype, dim, kind, mode):
    """Sinks, final LSE and FP8/FP16 agree with an independent causal oracle."""
    out_dtype = torch.float16 if dtype == _FP8 else dtype
    options = dict(
        q_lengths=(129, 129),
        k_lengths=(257, 257),
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=dim,
        mask_type="causal",
        out_dtype=out_dtype,
    )
    if kind == "paged":
        paged = _make_paged_context_case(**options, qk_dtype=dtype)
        case = paged.reference
        metadata = _make_native_paged_metadata(paged)
        wrapper = BatchPrefillPagedTSWrapper("NHD")
        args = (
            case.q,
            paged.k_cache.transpose(1, 2).contiguous(),
            paged.v_cache.transpose(1, 2).contiguous(),
            metadata.qo_indptr,
            metadata.block_tables,
            metadata.seq_lens_kv,
        )
        plan_options = dict(page_size=32)
    else:
        case = _make_context_case(
            **options, qkv_dtype=dtype, packed_query=kind == "packed_query"
        )
        wrapper = BatchPrefillTSWrapper()
        args = (case.q, case.k, case.v, case.qo_indptr, case.kv_indptr)
        plan_options = dict(packed_query=case.packed_query)
    runtime_softmax_scale = 8 * case.softmax_scale
    wrapper.plan(
        device="cuda",
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=dim,
        q_dtype=dtype,
        k_dtype=dtype,
        out_dtype=out_dtype,
        mask_type="causal",
        output_scale=0.75,
        lse_mode=mode,
        use_attention_sinks=True,
        batch_size=2,
        max_q_len=129,
        max_kv_len=257,
        **plan_options,
    )
    sinks = torch.tensor([-torch.inf, 0.0, 6.0, 1000.0], device="cuda")
    refs = [
        _softmax_statistics_reference(
            *[
                _request_slice(t, lengths, b, packed_query=case.packed_query)
                for t, lengths in (
                    (case.q, case.q_lengths),
                    (case.k, case.k_lengths),
                    (case.v, case.k_lengths),
                )
            ],
            scale=runtime_softmax_scale,
            sinks=sinks,
        )
        for b in range(2)
    ]
    combine = torch.cat if case.packed_query else torch.stack
    ref = combine([r[0] for r in refs]) * 0.75
    expected = combine([r[1] for r in refs]) / (math.log(2) if mode == "base2" else 1)
    out, lse = wrapper.run(
        *args,
        attention_sinks=sinks,
        softmax_scale=runtime_softmax_scale,
        return_lse=True,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(
            *args,
            attention_sinks=sinks,
            softmax_scale=runtime_softmax_scale,
            out=out,
            lse=lse,
            validate=False,
        )
    out.fill_(torch.nan)
    lse.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(out.float(), ref, atol=0.02, rtol=0.05)
    torch.testing.assert_close(lse, expected, atol=0.01, rtol=0.001)


@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("pv_dtype", (torch.bfloat16, torch.float8_e4m3fn))
def test_nonabsorbed_mla_prefill_statistics(pv_dtype):
    torch.manual_seed(23)
    q = torch.randn(1, 129, 4, 192, device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn(1, 257, 2, 192, device="cuda", dtype=torch.bfloat16) * 0.2
    v = torch.randn(1, 257, 2, 128, device="cuda").to(pv_dtype)
    sinks = torch.tensor([-torch.inf, 3.0, 8.0, 1000.0], device="cuda")
    out, lse = batch_prefill(
        q,
        k,
        v,
        mask_type="causal",
        attention_sinks=sinks,
        return_lse=True,
        lse_mode="base2",
    )
    ref, expected = _softmax_statistics_reference(
        q[0], k[0], v[0], scale=192**-0.5, sinks=sinks
    )
    assert out.shape == (*q.shape[:-1], 128)
    torch.testing.assert_close(out.float(), ref[None], atol=0.02, rtol=0.05)
    torch.testing.assert_close(lse, expected[None] / math.log(2), atol=0.01, rtol=0.001)


@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float8_e4m3fn))
@pytest.mark.parametrize(
    "head_dim,seq_len_q,end_mod,negative_logits",
    (
        (128, 129, 128, False),
        (128, 129, 257, False),
        (128, 256, 513, False),
        (256, 129, 257, False),
        pytest.param(128, 129, 257, True, id="negative_logits"),
    ),
)
def test_variable_window_prefill_statistics(
    dtype, head_dim, seq_len_q, end_mod, negative_logits
):
    torch.manual_seed(24)
    # Cover a partial second Q tile and two full Q tiles. Different rows
    # expose valid keys only after one or more fully masked K/V tiles.
    kv_len = max(257, end_mod)
    q = (torch.randn(1, seq_len_q, 4, head_dim, device="cuda") * 0.2).to(dtype)
    k = (torch.randn(1, kv_len, 2, head_dim, device="cuda") * 0.2).to(dtype)
    if negative_logits:
        # Late visible tiles must establish their own maximum, even when all
        # valid logits are too negative to exponentiate relative to zero.
        q = torch.full_like(q.float(), 8.0).to(dtype)
        k = torch.full_like(k.float(), -8.0).to(dtype)
    v = torch.randn_like(k.float()).to(dtype)
    end = torch.clamp(
        torch.arange(seq_len_q, device="cuda", dtype=torch.int32) * 7,
        max=end_mod - 1,
    )[None]
    start = torch.clamp(end - 17, min=0)
    sinks = torch.tensor([-torch.inf, 3.0, 8.0, 1000.0], device="cuda")
    out, lse = batch_prefill(
        q,
        k,
        v,
        mask_type="variable_window",
        variable_window_token_starts=start,
        variable_window_token_ends=end,
        attention_sinks=sinks,
        return_lse=True,
        lse_mode="base2",
        out_dtype=torch.float16 if dtype == torch.float8_e4m3fn else dtype,
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    scores = torch.einsum(
        "qhd,khd->qhk", q[0].float(), k[0].float().repeat_interleave(2, 1)
    ) / math.sqrt(head_dim)
    keys = torch.arange(kv_len, device="cuda")
    visible = (keys[None] >= start[0, :, None]) & (keys[None] <= end[0, :, None])
    scores.masked_fill_(~visible[:, None], -torch.inf)
    expected = torch.logaddexp(torch.logsumexp(scores, -1), sinks[None])
    ref = torch.einsum(
        "qhk,khd->qhd",
        torch.exp(scores - expected[..., None]),
        v[0].float().repeat_interleave(2, 1),
    )
    fp8 = dtype == torch.float8_e4m3fn
    # Short windows expose probability quantization noise before V averaging.
    torch.testing.assert_close(
        out.float(), ref[None], atol=0.03 if fp8 else 0.02, rtol=0.05
    )
    relative_l2 = (out.float() - ref[None]).norm() / ref.norm()
    assert float(relative_l2) < (0.05 if fp8 else 0.01)
    torch.testing.assert_close(lse, expected[None] / math.log(2), atol=0.01, rtol=0.001)


@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize(
    "dtype,pv_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float8_e4m3fn),
        (torch.float8_e4m3fn, torch.float8_e4m3fn),
    ],
)
def test_context_dense_two_cta_lse_and_sinks(dtype, pv_dtype, monkeypatch):
    """Paired query tiles publish dense output/LSE with sinks and partial rows."""
    _patch_context(
        monkeypatch, "default_two_cta_umma", lambda device_index, qk_bits: True
    )
    torch.manual_seed(117)
    q = (torch.randn(2, 521, 3, 128, device="cuda") * 0.2).to(dtype)
    k = (torch.randn(2, 777, 1, 128, device="cuda") * 0.2).to(dtype)
    v = torch.randn(2, 777, 1, 128, device="cuda").to(pv_dtype)
    sinks = torch.tensor([-torch.inf, 7.0, 1000.0], device="cuda")
    out, lse = batch_prefill(
        q,
        k,
        v,
        attention_sinks=sinks,
        return_lse=True,
        lse_mode="base2",
        out_dtype=torch.bfloat16,
        output_scale=0.75,
    )
    refs = [
        _softmax_statistics_reference(
            q[b], k[b], v[b], causal=False, scale=128**-0.5, sinks=sinks
        )
        for b in range(2)
    ]
    torch.testing.assert_close(
        lse, torch.stack([r[1] for r in refs]) / math.log(2), atol=0.01, rtol=0.001
    )
    torch.testing.assert_close(
        out.float(), torch.stack([r[0] for r in refs]) * 0.75, atol=0.02, rtol=0.05
    )


@pytest.mark.parametrize("qkv_dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("out_dtype", (torch.float16, torch.bfloat16, _FP8))
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_paged_swa_d192_full_head_stage(monkeypatch, qkv_dtype, out_dtype):
    """Full-head staging handles strided paged SWA without changing its mask."""
    from flashinfer.attention.prims_ts.variants.context.kernel import (
        kernel as fmha_kernel,
    )

    configure = fmha_kernel.configure_head_dim_staging

    def full_stage(cfg):
        configure(cfg, head_dim_per_stage=192)

    monkeypatch.setattr(fmha_kernel, "configure_head_dim_staging", full_stage)
    context_compile.get_compiled_paged_context.cache_clear()
    try:
        _check_paged_head_paired_window(192, True, qkv_dtype, 777, 511, out_dtype)
    finally:
        context_compile.get_compiled_paged_context.cache_clear()


def live_bound(host_value: int, read_live) -> int:
    """Return the launch bound, reading live metadata unless a graph is capturing.

    Tests may rewrite offsets or lengths in place, so eager runs read the device
    values. Capture cannot synchronize, so it keeps the host-known bound.
    """

    if torch.cuda.is_current_stream_capturing():
        return host_value
    return int(read_live())


@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("paged", (False, True), ids=("contiguous", "paged"))
def test_attention_ts_context_packed_launch_bounds(paged):
    """Omitted/exact/bucketed bounds agree; invalid bounds leave output untouched."""
    common = dict(
        q_lengths=(2, 3),
        k_lengths=(129, 257),
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=128,
        mask_type="causal",
        seed=710646,
    )
    if paged:
        case = _make_paged_context_case(**common, qk_dtype=torch.bfloat16)
        reference = case.reference
        metadata = _make_native_paged_metadata(case, extra_page_columns=1)
        inputs = (
            reference.q,
            case.k_cache,
            case.v_cache,
            metadata.qo_indptr,
            metadata.block_tables,
            metadata.seq_lens_kv,
        )
        wrapper = BatchPrefillPagedTSWrapper()
        layout = dict(page_size=32)
    else:
        case = _make_context_case(**common, qkv_dtype=torch.bfloat16, packed_query=True)
        reference = case
        inputs = (case.q, case.k, case.v, case.qo_indptr, case.kv_indptr)
        wrapper = BatchPrefillTSWrapper()
        layout = dict(packed_query=True)
    wrapper.plan(
        device="cuda",
        batch_size=2,
        max_q_len=4,
        max_kv_len=320,
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=128,
        q_dtype=torch.bfloat16,
        k_dtype=torch.bfloat16,
        mask_type="causal",
        softmax_scale=reference.softmax_scale,
        output_scale=reference.output_scale,
        out_dtype=reference.out_dtype,
        **layout,
    )
    out = torch.empty_like(reference.q)
    for bounds in (
        {},
        dict(max_q_len=3, max_kv_len=257),
        dict(max_q_len=4, max_kv_len=320),
    ):
        actual = wrapper.run(*inputs, out=out, **bounds)
        _assert_context_correct(actual, reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(*inputs, out=out, validate=False)
    out.zero_()
    graph.replay()
    _assert_context_correct(out, reference)
    for name, value, message in (
        ("max_q_len", 2, "cover"),
        ("max_kv_len", 256, "cover"),
        ("max_q_len", 5, "capacity"),
        ("max_kv_len", 321, "capacity"),
    ):
        out.fill_(float("nan"))
        with pytest.raises(ValueError, match=f"{name}.*{message}"):
            wrapper.run(*inputs, out=out, **{name: value})
        assert out.isnan().all()


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize(
    (
        "head_dim",
        "qkv_dtype",
        "mask_type",
        "window_left",
        "uniform_packed_lengths",
    ),
    (
        (128, torch.float16, "dense", -1, False),
        (192, torch.bfloat16, "causal", 511, False),
        (192, _FP8, "causal", 511, False),
        (128, torch.float16, "dense", -1, True),
    ),
)
def test_attention_ts_paged_context_compile_reuse_across_batch_and_q_sizes(
    head_dim: int,
    qkv_dtype: torch.dtype,
    mask_type: str,
    window_left: int,
    uniform_packed_lengths: bool,
):
    """Reuse runtime Q/KV bounds under both general and uniform contracts."""

    wrappers = []
    for batch_size, q_length, kv_length in ((3, 33, 513), (4, 129, 1025)):
        case = _make_paged_context_case(
            q_lengths=(q_length,) * batch_size,
            k_lengths=(kv_length,) * batch_size,
            num_qo_heads=16,
            num_kv_heads=1,
            head_dim=head_dim,
            qk_dtype=qkv_dtype,
            mask_type=mask_type,
            window_left=window_left,
            out_dtype=torch.bfloat16,
            seed=2026071430 + batch_size,
        )
        wrapper = BatchPrefillPagedTSWrapper()
        metadata = _plan_paged_wrapper(
            wrapper, case, uniform_packed_lengths=uniform_packed_lengths
        )
        actual = _run_paged_wrapper(wrapper, case, metadata)
        _assert_context_correct(actual, case.reference)
        wrappers.append(wrapper)

    first_state = wrappers[0].plan_state
    second_state = wrappers[1].plan_state
    assert first_state is not None
    assert second_state is not None
    assert first_state.compiled is second_state.compiled


@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("paged", (False, True))
def test_context_global_scales_graph_replay(paged):
    """A mixed signature keeps a 0-D calibration scale live under capture."""
    common = dict(
        q_lengths=(64,),
        k_lengths=(128,),
        num_qo_heads=2,
        num_kv_heads=2,
        mask_type="dense",
        seed=17,
    )
    if paged:
        case = _make_paged_context_case(
            **common,
            head_dim=128,
            qk_dtype=torch.bfloat16,
            v_dtype=_FP8,
            out_dtype=torch.bfloat16,
        )
        reference = case.reference
        scale = torch.tensor(reference.output_scale, device="cuda")
        wrapper = BatchPrefillPagedTSWrapper()
        metadata = _plan_paged_wrapper(
            wrapper, replace(case, reference=replace(reference, output_scale=scale))
        )
        args = (
            reference.q,
            case.k_cache,
            case.v_cache,
            metadata.qo_indptr,
            metadata.block_tables,
            metadata.seq_lens_kv,
        )
        name = "output_scale"
    else:
        reference = _make_context_case(
            **common,
            qkv_dtype=_FP8,
            packed_query=False,
            out_dtype=torch.bfloat16,
        )
        scale = torch.tensor(reference.softmax_scale, device="cuda")
        wrapper = BatchPrefillTSWrapper()
        _plan_wrapper(wrapper, replace(reference, softmax_scale=scale))
        args = (reference.q, reference.k, reference.v)
        name = "softmax_scale"

    def check(expected):
        torch.testing.assert_close(
            out.float(), _context_reference(expected), atol=2e-2, rtol=5e-2
        )

    out = wrapper.run(*args)
    check(reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(*args, out=out, validate=False)
    changed = getattr(reference, name) * 1.5
    scale.fill_(changed)
    graph.replay()
    check(replace(reference, **{name: changed}))
    override = torch.tensor([changed * 0.5], device="cuda")
    wrapper.run(*args, out=out, validate=False, **{name: override})
    check(replace(reference, **{name: changed * 0.5}))
    wrapper.run(*args, out=out, validate=False)
    check(replace(reference, **{name: changed}))


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("qk_dtype", [torch.bfloat16, _FP8], ids=["bf16", "e4m3"])
def test_attention_ts_context_e4m3_v_keeps_small_probabilities(qk_dtype):
    """A sink row keeps the mass of 16383 keys at P ~ 2^-12 each, which a P
    scale of 1 would round to zero in E4M3 while the fp32 row sum keeps it.
    BF16 and E4M3 Q/K take different QK MMA paths to the same E4M3 V."""
    case = _make_context_case(
        q_lengths=(16384,),
        k_lengths=(16384,),
        num_qo_heads=4,
        num_kv_heads=4,
        qkv_dtype=qk_dtype,
        packed_query=False,
        mask_type="dense",
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        device="cuda",
        seed=2026110301,
    )
    q = torch.zeros_like(case.q, dtype=torch.float32)
    q[..., 0] = 1.0
    k = torch.randn_like(case.k, dtype=torch.float32) * 0.05
    k[..., 0] = 0.0
    k[:, 0, :, 0] = 12.0 * math.log(2.0) / case.softmax_scale
    v = 1.0 + 0.1 * torch.randn_like(case.v, dtype=torch.float32)
    v[:, 0] = -1.0
    case = replace(case, q=q.to(qk_dtype), k=k.to(qk_dtype), v=v.to(_FP8))
    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    _assert_context_correct(_run_wrapper(wrapper, case), case)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("qk_dtype", [torch.bfloat16, _FP8], ids=["bf16", "e4m3"])
def test_attention_ts_context_e4m3_v_rescales_after_row_max_rise(qk_dtype):
    """A later KV tile raises the row max while small weights retain visible mass."""
    case = _make_context_case(
        q_lengths=(16384,),
        k_lengths=(16384,),
        num_qo_heads=4,
        num_kv_heads=4,
        qkv_dtype=qk_dtype,
        packed_query=False,
        mask_type="dense",
        out_dtype=torch.bfloat16,
        output_scale=1.0,
        device="cuda",
        seed=2026112401,
    )
    q = torch.zeros_like(case.q, dtype=torch.float32)
    q[..., 0] = 1.0
    k = torch.zeros_like(case.k, dtype=torch.float32)
    # The rise is below the old lazy threshold of eight log2 units. Keep the
    # first maximum high enough that scale-one E4M3 drops the background mass.
    later_key = 8192
    k[:, 0, :, 0] = 12.0 * math.log(2.0) / case.softmax_scale
    k[:, later_key, :, 0] = 16.0 * math.log(2.0) / case.softmax_scale
    v = torch.ones_like(case.v)
    v[:, 0] = -1.0
    v[:, later_key] = -1.0
    case = replace(case, q=q.to(qk_dtype), k=k.to(qk_dtype), v=v.to(_FP8))
    wrapper = BatchPrefillTSWrapper()
    _plan_wrapper(wrapper, case)
    actual = _run_wrapper(wrapper, case)
    # Identical queries and a dense mask share one independent FP32 reference;
    # still run and check all 16K query rows to retain the long-Q launch shape.
    reference_case = replace(case, q=case.q[:, :1], q_lengths=(1,))
    expected = _context_reference(reference_case).expand_as(actual)
    _assert_context_correct(actual, case, expected=expected)


@pytest.mark.parametrize(
    "q_dtype,k_dtype,v_dtype,convert",
    [
        (BFloat16, Float8E4M3FN, Float8E4M3FN, True),
        (BFloat16, BFloat16, Float8E4M3FN, False),
        (Float8E4M3FN, Float8E4M3FN, Float8E4M3FN, False),
    ],
)
def test_context_input_and_mma_dtypes(q_dtype, k_dtype, v_dtype, convert):
    cfg = FmhaTs(in_qk_dtype=q_dtype, in_k_dtype=k_dtype, in_pv_dtype=v_dtype).cfg
    assert (cfg.q_dtype, cfg.k_dtype, cfg.v_dtype) == (q_dtype, k_dtype, v_dtype)
    assert cfg.is_bf16_q_fp8_kv is convert
    assert cfg.v_mma_dtype == (q_dtype if convert else v_dtype)


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("storage", ["fixed", "packed", "HND", "NHD"])
@pytest.mark.parametrize("mask_type", ["dense", "causal"])
def test_context_bf16_q_fp8_kv(head_dim, storage, mask_type):
    """Exercise the SMEM conversion across a K-tile boundary and a partial page."""
    sq, hq, hk = 19, 4, 2
    sk = 407 if storage in ("HND", "NHD") else 151
    num_pages = (sk + 31) // 32
    q = torch.randn(1, sq, hq, head_dim, device="cuda", dtype=torch.bfloat16)
    k, v = [
        torch.randn(1, num_pages * 32, hk, head_dim, device="cuda").to(
            torch.float8_e4m3fn
        )
        for _ in range(2)
    ]
    # A masked NaN V would contaminate PV if the converter copied the page tail.
    v[:, sk:].fill_(float("nan"))
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).float(),
        k[:, :sk].transpose(1, 2).float(),
        v[:, :sk].transpose(1, 2).float(),
        attn_mask=(
            torch.ones(sq, sk, device=q.device, dtype=torch.bool).tril(sk - sq)
            if mask_type == "causal"
            else None
        ),
        enable_gqa=True,
    ).transpose(1, 2)
    plan = dict(
        device=q.device,
        mask_type=mask_type,
        batch_size=1,
        max_q_len=sq,
        max_kv_len=sk,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim=head_dim,
        q_dtype=q.dtype,
        k_dtype=k.dtype,
    )
    qo = torch.tensor([0, sq], dtype=torch.int32, device=q.device)
    kv = torch.tensor([0, sk], dtype=torch.int32, device=q.device)
    if storage in ("HND", "NHD"):
        page_size = 32
        wrapper = BatchPrefillPagedTSWrapper(storage)
        wrapper.plan(**plan, page_size=page_size)
        pages = [x.reshape(-1, page_size, hk, head_dim) for x in (k, v)]
        if storage == "HND":
            pages = [x.transpose(1, 2).contiguous() for x in pages]
        table = torch.arange(num_pages, device=q.device, dtype=torch.int32)[None]
        result = wrapper.run(q[0], *pages, qo, table, kv[1:])
    else:
        wrapper = BatchPrefillTSWrapper()
        wrapper.plan(**plan, packed_query=storage == "packed")
        if storage == "fixed" and torch.cuda.get_device_capability() == (10, 0):
            assert dict(wrapper.plan_state.policy)["cluster_ctas"] == 2
        if storage == "packed":
            result = wrapper.run(q[0], k[0, :sk], v[0, :sk], qo, kv)
        else:
            result = wrapper.run(q, k[0, :sk].unsqueeze(0), v[0, :sk].unsqueeze(0))
    torch.testing.assert_close(
        result.reshape_as(expected).float(), expected, atol=0.006, rtol=0.02
    )


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("storage", ["HND", "NHD"])
@pytest.mark.parametrize("mask_type", ["dense", "causal"])
def test_context_fp8_q_nvfp4_kv(head_dim, storage, mask_type):
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 NVFP4 context schedule")
    from flashinfer.quantization.fp4_quantization import nvfp4_quantize_paged_kv_cache

    generator = torch.Generator(device="cuda").manual_seed(head_dim)
    q = torch.randn(19, 4, head_dim, device="cuda", generator=generator).to(
        torch.float8_e4m3fn
    )
    k, v = [
        torch.randn(
            5,
            2,
            32,
            head_dim,
            dtype=torch.bfloat16,
            device=q.device,
            generator=generator,
        )
        for _ in range(2)
    ]
    (k4, v4), scales, kg, vg = nvfp4_quantize_paged_kv_cache(k, v)
    table = torch.tensor([[2, 0, 3, 4, 1]], dtype=torch.int32, device=q.device)
    lengths = torch.tensor([151], dtype=torch.int32, device=q.device)
    qo = torch.tensor([0, len(q)], dtype=torch.int32, device=q.device)
    plan = dict(
        device=q.device,
        mask_type=mask_type,
        batch_size=1,
        max_q_len=len(q),
        max_kv_len=151,
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=head_dim,
        q_dtype=q.dtype,
        k_dtype=k4.dtype,
        out_dtype=torch.bfloat16,
        softmax_scale=kg * head_dim**-0.5,
        output_scale=vg,
    )
    wrapper = BatchPrefillPagedTSWrapper(storage)
    wrapper.plan(**plan, page_size=32)

    def layout(t):
        return t if storage == "HND" else t.transpose(1, 2).contiguous()

    actual = wrapper.run(
        q,
        layout(k4),
        layout(v4),
        qo,
        table,
        lengths,
        kv_scale_factors=tuple(layout(t) for t in scales),
    )
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=q.device)

    def unpack(data, sf):
        codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
        values = magnitudes[(codes & 7).long()] * torch.where(codes >= 8, -1, 1)
        rows = (values * sf.float().repeat_interleave(16, -1)).to(q.dtype).float()
        return rows[table[0].long()].transpose(0, 1).reshape(2, -1, head_dim)[:, :151]

    ks, vs = scales
    vs = vs.reshape(5, 2, 8, head_dim // 16, 4).transpose(-1, -2).reshape_as(ks)
    keys, values = unpack(k4, ks) * kg, unpack(v4, vs) * vg
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(0, 1),
        keys,
        values,
        attn_mask=(
            torch.ones(len(q), 151, device=q.device, dtype=torch.bool).tril(
                151 - len(q)
            )
            if mask_type == "causal"
            else None
        ),
        enable_gqa=True,
    ).transpose(0, 1)
    # SDPA keeps probabilities in FP32; the kernel rounds them to E4M3 for PV.
    # Bound both isolated rounding errors and the error across the whole output.
    torch.testing.assert_close(actual.float(), expected, atol=0.05, rtol=0.06)
    assert (actual.float() - expected).norm() <= 0.05 * expected.norm()


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("nvfp4,paged", [(False, False), (False, True), (True, True)])
def test_mixed_context_graph_replay(nvfp4, paged):
    if nvfp4 and torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 NVFP4 context schedule")
    d, ps = 128, 32
    qdtype = torch.float8_e4m3fn if nvfp4 else torch.bfloat16
    kdtype = torch.uint8 if nvfp4 else torch.float8_e4m3fn
    q = torch.zeros(3, 4, d, device="cuda", dtype=qdtype)
    stride = d // 2 if nvfp4 else d
    shape = (4, 2, ps, stride) if paged else (100, 2, stride)
    k = torch.zeros(shape, dtype=kdtype, device=q.device)
    v = torch.full_like(k, 0x22 if nvfp4 else 1)
    sf = torch.ones((*shape[:-1], d // 16), dtype=torch.float8_e4m3fn, device=q.device)
    kwargs = dict(kv_scale_factors=(sf, sf.clone())) if nvfp4 else {}
    scale = torch.tensor(1.0, device=q.device)
    qo = torch.tensor([0, 2, 3], dtype=torch.int32, device=q.device)
    ko = torch.tensor([0, 40, 100], dtype=torch.int32, device=q.device)
    lengths = torch.tensor([40, 60], dtype=torch.int32, device=q.device)
    table = torch.tensor([[2, 0], [3, 1]], dtype=torch.int32, device=q.device)
    wrapper = BatchPrefillPagedTSWrapper("HND") if paged else BatchPrefillTSWrapper()
    wrapper.plan(
        device=q.device,
        batch_size=2,
        max_q_len=2,
        max_kv_len=64,
        head_dim=d,
        num_qo_heads=4,
        num_kv_heads=2,
        q_dtype=qdtype,
        k_dtype=kdtype,
        out_dtype=qdtype,
        lse_mode="base2",
        output_scale=scale,
        **({"page_size": ps} if paged else {"packed_query": True}),
    )
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
    args = (q, k, v, qo, table, lengths) if paged else (q, k, v, qo, ko)

    def run():
        wrapper.run(*args, out=out, lse=lse, validate=False, **kwargs)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for counts, kv_lengths, value in (([2, 1], [40, 60], 1), ([1, 2], [61, 39], 2)):
        qo[1] = counts[0]
        ko[1] = kv_lengths[0]
        lengths.copy_(torch.tensor(kv_lengths, dtype=torch.int32, device=q.device))
        scale.fill_(value)
        if nvfp4:
            kwargs["kv_scale_factors"][1].fill_(value)
            v.fill_(0x44 if value == 2 else 0x22)
        else:
            v.fill_(value)
        graph.replay()
        torch.testing.assert_close(
            out.float(),
            torch.full_like(out.float(), value ** (3 if nvfp4 else 2)),
            atol=0.04,
            rtol=0.02,
        )
        expected_lse = (
            torch.tensor(kv_lengths, device=q.device)
            .float()
            .log2()
            .repeat_interleave(torch.tensor(counts, device=q.device))
        )
        torch.testing.assert_close(
            lse, expected_lse[:, None].expand_as(lse), atol=0.001, rtol=0.001
        )


# ---------------------------------------------------------------------------
# MXFP8 output
# ---------------------------------------------------------------------------

E8M0 = torch.float8_e8m0fnu
# (out_dtype, out_scale_dtype) of the 16-bit comparison run and of MXFP8.
_MXFP8_OUT = (_FP8, E8M0)


def _mxfp8_scale_numel(out_shape: Sequence[int]) -> int:
    tokens = math.prod(out_shape[:-2])
    scale_cols = out_shape[-2] * out_shape[-1] // 32
    return (tokens + 127) // 128 * 128 * ((scale_cols + 3) // 4 * 4)


def _mxfp8_relative_l2(qkv_dtype: torch.dtype) -> float:
    # E4M3 output adds about 2**-5 relative RMS error to the attention error.
    return 0.1 if qkv_dtype == _FP8 else 0.05


@pytest.mark.parametrize("qkv_dtype", (torch.bfloat16, _FP8), ids=("bf16", "fp8"))
@pytest.mark.parametrize(
    "layout,mask_type,head_dim,head_dim_vo,window_left",
    (
        ("fixed", "dense", 128, None, -1),
        ("fixed", "causal", 256, None, -1),
        ("fixed", "causal", 192, 128, -1),
        ("packed", "causal", 128, None, -1),
        ("packed", "dense", 192, None, -1),
        ("paged", "causal", 128, None, -1),
        ("paged", "causal", 128, None, 63),
    ),
    ids=(
        "fixed-dense-d128",
        "fixed-causal-d256",
        "fixed-causal-mla192x128",
        "packed-causal-d128",
        "packed-dense-d192",
        "paged-causal-d128",
        "paged-window-d128",
    ),
)
@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_mxfp8_output(
    qkv_dtype, layout, mask_type, head_dim, head_dim_vo, window_left
):
    """MXFP8 O follows the trtllm-gen recipe over the [tokens, Hq * Dv] view.

    Partial final Q tiles, paired queries and heads, and every staging path
    write their rows' scales. Padding stays untouched.

    The FP32 oracle is the reference. Unlike decode, a context MXFP8 plan is
    the E4M3-output plan, not a 16-bit plan: its staging and P path can differ
    from the BF16-output plan (on SM100 the FMA-pipe exp2 meets TMEM rather
    than SMEM P), so its codes need not match a re-quantized BF16 run.
    """
    if head_dim_vo is not None and qkv_dtype == _FP8:
        pytest.skip("the 192/128 MLA shape is covered with 16-bit Q/K")
    q_lengths = (300, 300) if layout == "fixed" else (37, 200, 129)
    k_lengths = q_lengths if layout == "fixed" else (101, 260, 129)
    common = dict(
        q_lengths=q_lengths,
        k_lengths=k_lengths,
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=head_dim,
        mask_type=mask_type,
        window_left=window_left,
        seed=20261109,
    )
    out_dtype, out_scale_dtype = _MXFP8_OUT
    if layout == "paged":
        paged = _make_paged_context_case(qk_dtype=qkv_dtype, **common)
        case = paged.reference
        wrapper = BatchPrefillPagedTSWrapper()
        metadata = _plan_paged_wrapper(
            wrapper,
            replace(paged, reference=replace(case, out_dtype=out_dtype)),
            out_scale_dtype=out_scale_dtype,
        )
        out, out_scale = _run_paged_wrapper(wrapper, paged, metadata)
    else:
        case = _make_context_case(
            qkv_dtype=qkv_dtype, packed_query=layout == "packed", **common
        )
        if head_dim_vo is not None:
            v = case.v[..., :head_dim_vo].contiguous()
            case = replace(case, v=v)
        wrapper = BatchPrefillTSWrapper()
        if head_dim_vo is None:
            _plan_wrapper(
                wrapper,
                replace(case, out_dtype=out_dtype),
                out_scale_dtype=out_scale_dtype,
            )
        else:
            wrapper.plan(
                device=case.q.device,
                batch_size=len(case.q_lengths),
                max_q_len=max(case.q_lengths),
                max_kv_len=max(case.k_lengths),
                num_qo_heads=8,
                num_kv_heads=2,
                head_dim=head_dim,
                head_dim_vo=head_dim_vo,
                q_dtype=qkv_dtype,
                k_dtype=qkv_dtype,
                mask_type=mask_type,
                softmax_scale=case.softmax_scale,
                output_scale=case.output_scale,
                out_dtype=out_dtype,
                out_scale_dtype=out_scale_dtype,
            )
        out, out_scale = _run_wrapper(wrapper, case)
    expected = _context_reference(case)

    assert out.dtype == _FP8
    assert out.shape == expected.shape
    assert out_scale.dtype == E8M0
    assert out_scale.shape == (_mxfp8_scale_numel(out.shape),)
    assert_mxfp8_output(
        out, out_scale, expected, max_relative_l2=_mxfp8_relative_l2(qkv_dtype)
    )


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize("nvfp4", [True, False], ids=["fp8-nvfp4", "bf16-fp8"])
@pytest.mark.parametrize(
    ("heads", "kv_heads", "dim", "capacity"),
    [(8, 1, 128, 8192), (4, 1, 256, 8192), (6, 2, 128, 8192), (8, 2, 256, 16384)],
)
def test_long_causal_mixed_gqa_replay(heads, kv_heads, dim, capacity, nvfp4):
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 context schedule")
    page = 32
    q_len = capacity - 11  # Exercise a partial Q tile and a bottom-right causal offset.
    device = torch.device("cuda")
    t = torch.arange(capacity, device=device)
    # Powers of two give exactly representable E4M3 probabilities even as
    # the online row maximum changes. This isolates the mask and KV transform.
    score = ((t[:q_len, None] + torch.arange(heads, device=device)) % 5).float() - 2
    q = torch.zeros(q_len, heads, dim, dtype=torch.bfloat16, device=device)
    q[..., 0] = score / 2
    q[..., -1] = score / 4
    if nvfp4:
        q = q.to(torch.float8_e4m3fn)

    # Marked keys contribute two half-logits from opposite ends of D. V
    # distinguishes channel blocks and depends on whether the key is marked.
    # Each KV head marks different tokens. A Q head reading the neighboring
    # group's cache will disagree with both the expected output and LSE.
    kv_group = torch.arange(kv_heads, device=device)[None, :, None]
    marked = ((t.view(-1, 1, page) + 7 * kv_group) // 41 + kv_group) % 3 == 0
    block_scale = 1 + torch.arange(dim // 16, device=device) % 2
    pos_scale, neg_scale = block_scale.float(), (3 - block_scale).float()
    value_scale = torch.where(marked[..., None], pos_scale, neg_scale)
    scales = None
    if nvfp4:
        k = torch.zeros(*marked.shape, dim // 2, dtype=torch.uint8, device=device)
        k[..., 0] = 2 * marked
        k[..., -1] = 0x40 * marked
        v = torch.where(marked, 0x22, 0xAA).byte()[..., None].expand_as(k).contiguous()
        k_sf = torch.ones_like(value_scale, dtype=q.dtype)
        v_sf = value_scale.reshape(-1, kv_heads, page // 4, 4, dim // 16).transpose(
            -1, -2
        )
        v_sf = v_sf.contiguous().reshape_as(k_sf).to(q.dtype)
        scales = (k_sf, v_sf)
    else:
        k = torch.zeros(*marked.shape, dim, dtype=q.dtype, device=device)
        k[..., 0], k[..., -1] = marked, 2 * marked
        k = k.to(torch.float8_e4m3fn)
        v = torch.where(marked[..., None], value_scale, -value_scale)
        v = v.repeat_interleave(16, dim=-1).to(torch.float8_e4m3fn)
    pages = torch.arange(capacity // page, dtype=torch.int32, device=device)
    table = pages[None].clone()
    qo = torch.tensor([0, q_len], device=device, dtype=torch.int32)
    lengths = torch.tensor([capacity], device=device, dtype=torch.int32)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    lse = torch.empty_like(score)

    wrapper = BatchPrefillPagedTSWrapper("HND")
    wrapper.plan(
        device=device,
        batch_size=1,
        max_q_len=capacity,
        max_kv_len=capacity,
        num_qo_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=dim,
        page_size=page,
        mask_type="causal",
        q_dtype=q.dtype,
        k_dtype=k.dtype,
        out_dtype=out.dtype,
        softmax_scale=math.log(2),
        lse_mode="base2",
    )
    if kv_heads == 1:
        policy = dict(wrapper.plan_state.policy)
        assert policy["tile_size_q"] == (256 if dim == 128 else 128)
        assert policy["cluster_ctas"] == (1 if nvfp4 and dim == 128 else 2)

    def run():
        wrapper.run(
            q,
            k,
            v,
            qo,
            table,
            lengths,
            kv_scale_factors=scales,
            out=out,
            lse=lse,
            validate=False,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # With one live token, only the first page ID is valid. In a cluster,
    # one CTA's entire K fragment lies outside that page.
    qo[1] = 1
    lengths.fill_(1)
    table.fill_(-1)
    table[0, 0] = 0
    wrapper.run(
        q[:1],
        k,
        v,
        qo,
        table,
        lengths,
        kv_scale_factors=scales,
        out=out[:1],
        lse=lse[:1],
        validate=False,
    )
    marked_heads = marked[0, :, 0].repeat_interleave(heads // kv_heads)
    expected_value = torch.where(marked_heads[:, None], pos_scale, -neg_scale)
    torch.testing.assert_close(
        out[0].float(),
        expected_value.repeat_interleave(16, dim=-1),
        atol=0.01,
        rtol=0,
    )
    torch.testing.assert_close(lse[0], score[0] * marked_heads, atol=0.001, rtol=0.001)
    qo[1] = q_len

    for order, kv_len, poison in (
        (pages, capacity, False),
        (pages.flip(0), q_len + 2, False),
        (pages.flip(0), q_len + 2, True),
    ):
        table[0].copy_(order)
        lengths.fill_(kv_len)
        if poison:
            # In reversed order page zero is last. Poison whole four-token
            # scale groups after the live tail, including both halves of D.
            invalid = (kv_len % page + 3) // 4 * 4
            for tensor in scales if nvfp4 else (k, v):
                tensor[0, :, invalid:].view(torch.uint8).fill_(0x7F)
        graph.replay()
        visible = t[:q_len] + (kv_len - q_len + 1)
        ordered = marked[order.long()].transpose(1, 2).reshape(capacity, kv_heads)
        counts = ordered.cumsum(0)[visible - 1]
        num_marked = counts.repeat_interleave(heads // kv_heads, dim=1)
        pos = num_marked * score.exp2()
        neg = visible[:, None] - num_marked
        expected = (pos[..., None] * pos_scale - neg[..., None] * neg_scale) / (
            pos + neg
        )[..., None]
        expected = expected.repeat_interleave(16, dim=-1)
        torch.testing.assert_close(
            out.float(),
            expected,
            atol=0.035,
            rtol=0.025,
            msg=lambda message: (
                f"KV length {kv_len}, poisoned padding {poison}: {message}"
            ),
        )
        torch.testing.assert_close(lse, (pos + neg).log2(), atol=0.001, rtol=0.001)


@pytest.mark.parametrize(
    "nvfp4,dim,heads,kv_heads,page,window,expected",
    [
        (True, 128, 6, 2, 128, -1, 1),
        (True, 128, 3, 3, 128, 8191, 1),
        (True, 128, 3, 3, 128, 8190, "even Hq/Hkv ratio"),
        (True, 192, 8, 2, 32, -1, "head_dim=192"),
        (False, 192, 8, 2, 32, -1, "head_dim=192"),
        (True, 128, 8, 2, 128, 8190, 1),
        (False, 128, 8, 2, 4, -1, 2),
        (False, 128, 4, 2, 64, 510, 1),
        (False, 128, 4, 2, 64, 511, 2),
        (False, 128, 6, 2, 32, -1, 1),
        (False, 128, 8, 2, 128, -1, 1),
        (True, 256, 8, 2, 64, 65, 2),
        (False, 256, 12, 3, 16, 1, 1),
        (False, 256, 12, 3, 16, 511, 2),
        (True, 256, 8, 2, 128, 65, None),
        (True, 256, 6, 2, 64, -1, None),
    ],
)
def test_long_mixed_paged_dispatch(
    monkeypatch, nvfp4, dim, heads, kv_heads, page, window, expected
):
    monkeypatch.setattr(
        context_geometry, "resolve_context_device", lambda _: (torch.device("cpu"), 0)
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
    kv_dtype = torch.uint8 if nvfp4 else _FP8
    plan = dict(
        device="cuda",
        batch_size=3,
        max_q_len=8192,
        max_kv_len=8192,
        num_qo_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=dim,
        page_size=page,
        qk_dtype=_FP8 if nvfp4 else torch.bfloat16,
        k_dtype=kv_dtype,
        pv_dtype=kv_dtype,
        mask_type="causal",
        window_left=window,
        out_dtype=torch.bfloat16,
    )
    if isinstance(expected, str):
        with pytest.raises(NotImplementedError, match=expected):
            context_geometry.resolve_paged_plan_geometry(**plan)
        return
    g = context_geometry.resolve_paged_plan_geometry(**plan)
    select = context_geometry.select_mixed_dtype_cluster_size

    def assert_plan_rejected(**overrides):
        wrapper_plan = dict(plan, **overrides)
        wrapper_plan["q_dtype"] = wrapper_plan.pop("qk_dtype")
        wrapper_plan["v_dtype"] = wrapper_plan.pop("pv_dtype")
        with pytest.raises(NotImplementedError, match="Native paged FP8 Q / NVFP4 KV"):
            BatchPrefillPagedTSWrapper().plan(**wrapper_plan)

    if expected is None:
        assert_plan_rejected()
        return
    assert select(g, "HND") == expected
    if expected == 2 and g.is_bf16_q_fp8_kv and g.window_left > 0:
        # At exactly one resident wave, the static grid already covers all work.
        resident_clusters = g.batch_size * (g.num_qo_heads // 2) * 2
        monkeypatch.setattr(
            context_geometry, "query_max_active_clusters", lambda *_: resident_clusters
        )
        schedule = context_geometry.resolve_paged_context_scheduler
        assert schedule(replace(g, max_q_len=256), True) == "nonpersistent"
        assert (
            schedule(replace(g, max_q_len=257), two_cta_umma=True)
            == "static_persistent"
        )
    assert select(g, "NHD") == (expected if nvfp4 else 1)
    assert select(replace(g, mask_type="dense"), "HND") == (expected if nvfp4 else 1)
    for q_len, kv_len in ((1024, 1024), (4096, 8192), (32768, 32768)):
        assert select(replace(g, max_q_len=q_len, max_kv_len=kv_len), "HND") == expected
    q_tile_rows = 256 if dim == 128 and g.window_left <= 0 else 128
    assert select(replace(g, max_q_len=65535 * q_tile_rows), "HND") == expected
    for override in (dict(max_q_len=65535 * q_tile_rows + 1), dict(batch_size=65536)):
        if nvfp4 and dim == 256:
            assert_plan_rejected(**override)
        else:
            assert select(replace(g, **override), "HND") == 1
    assert select(replace(g, out_dtype=_FP8), "HND") == (expected if nvfp4 else 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 3))
    if nvfp4:
        assert_plan_rejected()
    else:
        assert select(g, "HND") == 1


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
@pytest.mark.parametrize(
    "nvfp4,dim,ratio,page,window,cluster_ctas,lse_mode",
    [
        (True, 128, 3, 128, 8191, 1, "base2"),
        (False, 128, 2, 4, -1, 2, "base2"),
        (False, 128, 2, 64, 511, 2, "base2"),
        (True, 128, 2, 128, 65, 1, "base2"),
        (True, 256, 4, 64, 65, 2, "base2"),
        (False, 256, 4, 16, 1, 1, "base2"),
        (False, 256, 4, 16, 511, 2, "base2"),
        (False, 128, 2, 32, -1, 2, "none"),
        (False, 256, 4, 32, -1, 2, "none"),
        (False, 256, 4, 64, -1, 2, "base2"),
    ],
)
def test_long_mixed_paged_batch_replay(
    nvfp4, dim, ratio, page, window, cluster_ctas, lse_mode
):
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 context schedule")
    capacity, batch, kv_heads = 8192, 3, 2
    device = torch.device("cuda")
    q = torch.zeros(
        159,
        ratio * kv_heads,
        dim,
        device=device,
        dtype=_FP8 if nvfp4 else torch.bfloat16,
    )
    qo = torch.tensor([0, 142, 159, 159], device=device, dtype=torch.int32)
    lens = torch.tensor([859, 273, 0], device=device, dtype=torch.int32)
    pages_per_row = math.ceil(859 / page)
    num_pages = batch * pages_per_row
    table = torch.full(
        (batch, capacity // page + 3), -1, device=device, dtype=torch.int32
    )[:, : capacity // page]
    rows = torch.arange(num_pages * page, device=device).view(num_pages, 1, page)
    groups = torch.arange(kv_heads, device=device).view(1, kv_heads, 1)
    positive = (rows // 7 + groups) % 3 == 0
    values = torch.where(positive, 1.0, -1.0)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    lse = (
        torch.empty(q.shape[:-1], device=device, dtype=torch.float32)
        if lse_mode == "base2"
        else None
    )
    if nvfp4:
        k = torch.zeros(
            num_pages, kv_heads, page, dim // 2, dtype=torch.uint8, device=device
        )
        v = (
            torch.where(positive, 0x22, 0xAA)
            .byte()[..., None]
            .expand_as(k)
            .contiguous()
        )
        sf = tuple(
            torch.ones(num_pages, kv_heads, page, dim // 16, device=device, dtype=_FP8)
            for _ in range(2)
        )
        poison = sf
    else:
        k = torch.zeros(num_pages, kv_heads, page, dim, dtype=_FP8, device=device)
        v = values[..., None].expand_as(k).to(_FP8).contiguous()
        sf = None
        poison = (k, v)
    sinks = torch.arange(q.shape[1], device=device, dtype=torch.float32)
    # Overplan the windowed D256 case so replay exercises a persistent
    # cluster skipping padded tiles as the active request moves across batches.
    multiple_waves = not nvfp4 and dim == 256 and window == 511
    wrapper = BatchPrefillPagedTSWrapper("HND")
    wrapper.plan(
        device=device,
        batch_size=batch,
        max_q_len=capacity if multiple_waves else 159,
        max_kv_len=capacity,
        num_qo_heads=q.shape[1],
        num_kv_heads=kv_heads,
        head_dim=dim,
        page_size=page,
        mask_type="causal",
        window_left=window,
        q_dtype=q.dtype,
        k_dtype=k.dtype,
        out_dtype=out.dtype,
        lse_mode=lse_mode,
        use_attention_sinks=True,
    )
    assert dict(wrapper.plan_state.policy).get("cluster_ctas", 1) == cluster_ctas

    if multiple_waves:
        assert dict(wrapper.plan_state.policy)["scheduler"] == "static_persistent"

    def run():
        wrapper.run(
            q,
            k,
            v,
            qo,
            table,
            lens,
            kv_scale_factors=sf,
            attention_sinks=sinks,
            out=out,
            lse=lse,
            validate=False,
        )

    ids = torch.arange(num_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_row
    )
    for iteration, (q_lens, kv_lens) in enumerate(
        [([142, 17, 0], [859, 273, 0]), ([0, 142, 17], [0, 859, 273])]
    ):
        if iteration:
            ids = ids.flip(1)
            sinks.copy_(sinks.flip(0))
        qo[1:] = torch.tensor(q_lens, device=device).cumsum(0)
        lens.copy_(torch.tensor(kv_lens, device=device))
        table.fill_(-1)
        for b, (sq, sk) in enumerate(zip(q_lens, kv_lens, strict=True)):
            n = math.ceil(sk / page)
            table[b, :n] = ids[b, :n]
            if iteration and sq and 0 < window < sk - sq:
                # Poison entire pages evicted before the first Q row's window.
                evicted = ids[b, : (sk - sq - window) // page].long()
                for tensor in poison:
                    tensor.view(torch.uint8)[evicted] = 0x7F
        if iteration == 0:
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
        graph.replay()
        start = 0
        for b, (sq, sk) in enumerate(zip(q_lens, kv_lens, strict=True)):
            if not sq:
                continue
            right = torch.arange(sq, device=device) + sk - sq
            pos = torch.arange(sk, device=device)
            visible = pos[None, :] <= right[:, None]
            if window > 0:
                visible &= pos[None, :] >= (right - window)[:, None]
            v_ref = values[ids[b].long()].transpose(1, 2).reshape(-1, kv_heads)[:sk]
            weights = visible.float() / visible.sum(-1, keepdim=True)
            expected = (weights @ v_ref).repeat_interleave(ratio, dim=1)
            count = visible.sum(-1, keepdim=True).float()
            denominator = count + sinks.exp()
            expected *= count / denominator
            actual = out[start : start + sq].float()
            torch.testing.assert_close(
                actual, expected[..., None].expand_as(actual), atol=0.004, rtol=0.004
            )
            if lse is not None:
                expected_lse = denominator.log2()
                torch.testing.assert_close(
                    lse[start : start + sq],
                    expected_lse.expand_as(expected),
                    atol=0.001,
                    rtol=0.001,
                )
            start += sq


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_mxfp8_output_buffers_and_graph():
    """uint8 scales name MXFP8 too; caller buffers keep their shape, padding
    stays untouched, LSE follows the scales, and graph replay rewrites both
    outputs in place."""
    case = _make_context_case(
        q_lengths=(37, 200, 129),
        k_lengths=(40, 260, 129),
        num_qo_heads=8,
        num_kv_heads=2,
        qkv_dtype=torch.bfloat16,
        packed_query=True,
        mask_type="causal",
        seed=1109,
    )
    wrapper = BatchPrefillTSWrapper()
    wrapper.plan(
        device=case.q.device,
        batch_size=3,
        max_q_len=200,
        max_kv_len=260,
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=_HEAD_DIM,
        q_dtype=torch.bfloat16,
        k_dtype=torch.bfloat16,
        packed_query=True,
        mask_type="causal",
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        out_dtype=_FP8,
        out_scale_dtype=torch.uint8,
        lse_mode="base2",
    )
    expected = _context_reference(case)
    tokens = int(case.q.shape[0])
    scale_cols = 8 * _HEAD_DIM // 32
    out = torch.empty(case.q.shape, dtype=_FP8, device="cuda")
    # The 2-D padded uint8 view that block-scaled GEMMs describe is accepted as is.
    out_scale = torch.full(
        ((tokens + 127) // 128 * 128, (scale_cols + 3) // 4 * 4),
        0xEE,
        dtype=torch.uint8,
        device="cuda",
    )
    result = _run_wrapper(wrapper, case, out=out, out_scale=out_scale, return_lse=True)
    assert len(result) == 3
    assert result[0] is out and result[1] is out_scale
    assert result[2].shape == case.q.shape[:-1]
    assert_mxfp8_output(out, out_scale, expected, max_relative_l2=0.05)
    padding = ~written_scale_mask(tokens, scale_cols, out_scale.device)
    assert bool((out_scale.view(-1)[padding] == 0xEE).all())
    # An omitted buffer takes the planned scale dtype.
    assert _run_wrapper(wrapper, case)[1].dtype == torch.uint8

    def launch():
        return wrapper.run(
            case.q,
            case.k,
            case.v,
            case.qo_indptr,
            case.kv_indptr,
            max_q_len=200,
            max_kv_len=260,
            out=out,
            out_scale=out_scale,
            lse=result[2],
            validate=False,
        )

    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    out.view(torch.uint8).fill_(0x7F)
    out_scale.view(-1)[~padding] = 0
    graph.replay()
    torch.cuda.synchronize()
    assert_mxfp8_output(out, out_scale, expected, max_relative_l2=0.05)

    # The one-shot API takes the format from out_scale.dtype; an E8M0 buffer
    # infers the E4M3 data dtype and matches the uint8 plan bit for bit.
    one_shot_out, one_shot_scale = batch_prefill(
        case.q,
        case.k,
        case.v,
        qo_indptr=case.qo_indptr,
        kv_indptr=case.kv_indptr,
        mask_type="causal",
        softmax_scale=case.softmax_scale,
        output_scale=case.output_scale,
        out_scale=torch.empty_like(out_scale).view(E8M0),
    )
    assert one_shot_out.dtype == _FP8 and one_shot_scale.dtype == E8M0
    assert torch.equal(one_shot_out.view(torch.uint8), out.view(torch.uint8))
    assert torch.equal(
        one_shot_scale.view(torch.uint8).view(-1)[~padding],
        out_scale.view(-1)[~padding],
    )


@pytest.mark.arch_blackwell
@_REQUIRES_CONTEXT_GPU
def test_attention_ts_context_mxfp8_output_contract():
    """Plans and runs reject quantized outputs where their contract does not hold."""
    case = _make_context_case(
        q_lengths=(128,),
        k_lengths=(128,),
        num_qo_heads=4,
        num_kv_heads=4,
        qkv_dtype=torch.bfloat16,
        packed_query=False,
        mask_type="dense",
    )
    plan = dict(
        device="cuda",
        batch_size=1,
        max_q_len=128,
        max_kv_len=128,
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=_HEAD_DIM,
    )
    with pytest.raises(NotImplementedError, match="unsupported quantized output"):
        BatchPrefillTSWrapper().plan(
            **plan,
            q_dtype=torch.bfloat16,
            k_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            out_scale_dtype=E8M0,
        )
    for wrapper, layout_args in (
        (BatchPrefillTSWrapper(), {}),
        (BatchPrefillPagedTSWrapper("HND"), {"page_size": 32}),
    ):
        with pytest.raises(NotImplementedError, match="mixed Q and KV"):
            wrapper.plan(
                **plan,
                **layout_args,
                q_dtype=torch.bfloat16,
                k_dtype=_FP8,
                out_dtype=_FP8,
                out_scale_dtype=E8M0,
            )
    with pytest.raises(NotImplementedError, match="MXFP8 Q/K"):
        BatchPrefillTSWrapper().plan(
            **plan,
            q_dtype=E8M0,
            k_dtype=E8M0,
            out_dtype=_FP8,
            out_scale_dtype=E8M0,
        )
    with pytest.raises(NotImplementedError, match="16-bit output"):
        BatchPrefillTSWrapper().plan(
            **plan,
            q_dtype=torch.bfloat16,
            k_dtype=torch.bfloat16,
            v_dtype=_FP8,
            out_dtype=_FP8,
            out_scale_dtype=E8M0,
            vc_config=context_module.VCAttentionConfig(v_smoothing=True),
        )

    wrapper = BatchPrefillTSWrapper()
    wrapper.plan(**plan, q_dtype=torch.bfloat16, k_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out_scale belongs to quantized-output plans"):
        _run_wrapper(wrapper, case, out_scale=torch.empty(1, device="cuda"))

    wrapper.plan(
        **plan,
        q_dtype=torch.bfloat16,
        k_dtype=torch.bfloat16,
        out_dtype=_FP8,
        out_scale_dtype=E8M0,
    )
    with pytest.raises(ValueError, match="swizzled"):
        _run_wrapper(
            wrapper, case, out_scale=torch.empty(64, dtype=E8M0, device="cuda")
        )
    with pytest.raises(ValueError, match="planned scale dtype"):
        _run_wrapper(
            wrapper,
            case,
            out_scale=torch.empty(
                _mxfp8_scale_numel(case.q.shape), dtype=torch.uint8, device="cuda"
            ),
        )
    with pytest.raises(ValueError, match="dtype"):
        _run_wrapper(wrapper, case, out=torch.empty_like(case.q))
    # A one-shot scale buffer must name a format.
    with pytest.raises(ValueError, match="needs out_dtype"):
        batch_prefill(
            case.q,
            case.k,
            case.v,
            out_scale=torch.empty(
                _mxfp8_scale_numel(case.q.shape), dtype=torch.int8, device="cuda"
            ),
        )
