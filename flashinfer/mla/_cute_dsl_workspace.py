# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Workspace sizing for the CuTe DSL dense MLA decode kernels (SM100/SM103/SM107)."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Callable, Literal, Optional, Tuple, Union

import torch

from ..api_logging import flashinfer_api
from ..utils import get_compute_capability

# Both implementations compile the workspace with ``assumed_align=32`` because
# it holds FP32 split partials.
_WORKSPACE_ALIGNMENT = 32
_SM100_FAMILY = ((10, 0), (10, 3), (10, 7))
# Distinct capture-range queries whose scan result is kept; a process normally
# sizes one or two attention shapes.
_CAPTURE_RANGE_CACHE_SIZE = 64


@dataclass(frozen=True)
class CuteDslMLADecodeWorkspaceRequirement:
    """Workspace byte capacity and base alignment for CuTe DSL MLA decode.

    Attributes
    ----------
    size_bytes : int
        Required byte capacity of the ``int8``/``uint8`` ``workspace_buffer``.
        ``0`` when every covered launch runs a single KV split, which uses no
        workspace.
    alignment : int
        Required base alignment in bytes. Buffers from the PyTorch CUDA
        allocator satisfy it; callers carving the workspace from a larger
        arena should align the slice start to ``alignment``.
    """

    size_bytes: int
    alignment: int


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _resolve_device(device: Optional[Union[torch.device, str, int]]) -> torch.device:
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int) and not isinstance(device, bool):
        return torch.device("cuda", device)
    resolved = torch.device(device)
    if resolved.type != "cuda":
        raise ValueError(f"device must be a CUDA device, got {resolved}")
    if resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _uncached(fn: Callable[..., Tuple[int, int]]) -> Callable[..., Tuple[int, int]]:
    """Return the function under ``functools.cache``.

    Sizing queries evaluate many shapes no launch will use, so they bypass the
    kernels' process-wide launch caches instead of filling them.
    """
    return getattr(fn, "__wrapped__", fn)


def _launch_sizer(
    impl: str,
    num_heads: int,
    kv_lora_rank: int,
    num_sms: int,
    variable_q: bool,
    num_kv_splits: Optional[int],
) -> Callable[[int, int, int, Optional[int]], int]:
    """Return ``need(batch_size, q_len, total_q, max_seq_len)`` for one launch.

    ``need`` evaluates the selected implementation's own workspace policy.
    """
    if impl == "modular":
        from ..cute_dsl.attention.wrappers.batch_mla import (
            _get_split_kv_and_workspace_size as modular_size,
        )

        modular = _uncached(modular_size)

        def modular_need(
            b: int, q: int, total_q: int, max_seq_len: Optional[int]
        ) -> int:
            return modular(b, q, num_heads, kv_lora_rank, num_sms)[1]

        return modular_need

    from ..cute_dsl.attention.monolithic.mla_decode import (
        _get_split_kv_and_workspace_size as monolithic_size,
    )
    from ..cute_dsl.attention.monolithic.mla_helpers import compute_q_tile_layout

    monolithic = _uncached(monolithic_size)

    def monolithic_need(
        b: int, q: int, total_q: int, max_seq_len: Optional[int]
    ) -> int:
        rectangular_tiles = b * compute_q_tile_layout(num_heads, q)[1]
        # Mirrors cute_dsl_mla_decode: compact variable Q bounds the active
        # query tiles by its token count, while the workspace still covers
        # every rectangular tile.
        occupancy = (
            max(1, min(total_q, rectangular_tiles)) if variable_q else rectangular_tiles
        )
        return monolithic(
            b,
            q,
            num_heads,
            kv_lora_rank,
            num_sms,
            max_seq_len,
            occupancy_q_tiles=occupancy,
            num_kv_splits=num_kv_splits,
        )[1]

    return monolithic_need


@functools.lru_cache(maxsize=_CAPTURE_RANGE_CACHE_SIZE)
def _capture_range_size_bytes(
    impl: str,
    batch_size: int,
    q_len: int,
    num_heads: int,
    kv_lora_rank: int,
    num_sms: int,
    variable_q: bool,
    num_kv_splits: Optional[int],
) -> int:
    need = _launch_sizer(
        impl, num_heads, kv_lora_rank, num_sms, variable_q, num_kv_splits
    )
    # Fewer active tiles and an unknown KV length both give more splits, so one
    # query token per request bounds every variable-Q launch of ``b`` requests
    # (and every fixed-Q launch, which activates all of its tiles).
    return max(
        need(b, q, b, None)
        for b in range(1, batch_size + 1)
        for q in range(1, q_len + 1)
    )


def _requirement(
    batch_size: int,
    q_len: int,
    num_heads: int,
    kv_lora_rank: int,
    variable_q: bool,
    total_q: Optional[int],
    max_seq_len: Optional[int],
    num_kv_splits: Optional[int],
    cute_dsl_impl: str,
    has_sinks: bool,
    enable_dcp: bool,
    capture_range: bool,
    device: Optional[Union[torch.device, str, int]],
) -> CuteDslMLADecodeWorkspaceRequirement:
    batch_size = _positive_int("batch_size", batch_size)
    q_len = _positive_int("q_len", q_len)
    num_heads = _positive_int("num_heads", num_heads)
    kv_lora_rank = _positive_int("kv_lora_rank", kv_lora_rank)
    if num_heads > 128:
        raise ValueError(f"num_heads must be at most 128, got {num_heads}")
    for name, flag in (
        ("variable_q", variable_q),
        ("has_sinks", has_sinks),
        ("enable_dcp", enable_dcp),
        ("capture_range", capture_range),
    ):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a bool, got {type(flag).__name__}")
    if capture_range and (total_q is not None or max_seq_len is not None):
        raise ValueError(
            "total_q and max_seq_len describe a single launch; "
            "pass capture_range=False to size one"
        )
    if total_q is not None:
        if not variable_q:
            raise ValueError("total_q requires variable_q=True")
        if (
            isinstance(total_q, bool)
            or not isinstance(total_q, int)
            or not 0 <= total_q <= batch_size * q_len
        ):
            raise ValueError(
                f"total_q must be an integer in [0, {batch_size * q_len}], "
                f"got {total_q!r}"
            )
    if max_seq_len is not None:
        max_seq_len = _positive_int("max_seq_len", max_seq_len)
    if num_kv_splits is not None:
        # Checked before normalizing -1 and before the capture-range cache,
        # where True and 1.0 would hit the entry cached for 1.
        if isinstance(num_kv_splits, bool) or not isinstance(num_kv_splits, int):
            raise ValueError(
                f"num_kv_splits must be an integer or None, got {num_kv_splits!r}"
            )
        if num_kv_splits == -1:
            num_kv_splits = None

    from ..cute_dsl.attention.mla_dispatch import _resolve_impl

    impl = _resolve_impl(
        requested=cute_dsl_impl,
        kwargs={
            "sinks": True if has_sinks else None,
            "cum_seq_lens_q": True if variable_q else None,
            "enable_dcp": enable_dcp,
        },
    )
    if impl == "modular" and num_kv_splits is not None:
        raise ValueError(
            "num_kv_splits is only supported by the monolithic CuTe DSL MLA "
            "implementation"
        )

    resolved_device = _resolve_device(device)
    cc = get_compute_capability(resolved_device)
    if cc not in _SM100_FAMILY:
        raise ValueError(
            f"CuTe DSL MLA decode requires SM100/SM103/SM107, got SM{cc[0]}{cc[1]}"
        )
    from ..cute_dsl.utils import get_num_sm

    num_sms = get_num_sm(resolved_device)
    if capture_range:
        size_bytes = _capture_range_size_bytes(
            impl,
            batch_size,
            q_len,
            num_heads,
            kv_lora_rank,
            num_sms,
            variable_q,
            num_kv_splits,
        )
    else:
        need = _launch_sizer(
            impl, num_heads, kv_lora_rank, num_sms, variable_q, num_kv_splits
        )
        size_bytes = need(
            batch_size,
            q_len,
            batch_size if total_q is None else total_q,
            max_seq_len,
        )
    return CuteDslMLADecodeWorkspaceRequirement(
        size_bytes=size_bytes, alignment=_WORKSPACE_ALIGNMENT
    )


@flashinfer_api
def get_cute_dsl_mla_decode_workspace_requirement(
    batch_size: int,
    q_len: int,
    num_heads: int,
    kv_lora_rank: int = 512,
    *,
    variable_q: bool = False,
    total_q: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    num_kv_splits: Optional[int] = None,
    cute_dsl_impl: Literal["auto", "modular", "monolithic"] = "auto",
    has_sinks: bool = False,
    enable_dcp: bool = False,
    capture_range: bool = True,
    device: Optional[Union[torch.device, str, int]] = None,
) -> CuteDslMLADecodeWorkspaceRequirement:
    """Return the workspace capacity and alignment for CuTe DSL MLA decode.

    Sizes the ``workspace_buffer`` of
    :func:`trtllm_batch_decode_with_kv_cache_mla` with ``backend="cute-dsl"``
    (and of ``flashinfer.cute_dsl.attention.cute_dsl_mla_decode``) on SM100,
    SM103 and SM107. The kernels split each request's KV across CTAs to fill
    the GPU and keep FP32 partial outputs for every split, so the requirement
    depends on the SM count and the query shape rather than on the KV length.
    For example, 96 heads with 8-token compact variable-Q decode need up to
    116.6 MB on a 148-SM GPU and 167.0 MB on a 212-SM GPU. A
    ``backend="cute-dsl"`` call raises ``ValueError`` when ``workspace_buffer``
    is smaller than its requirement.

    Parameters
    ----------
    batch_size : int
        Number of requests ``B``. With ``capture_range=True``, the largest
        batch size to cover.
    q_len : int
        Query tokens per request for fixed Q, or ``max_q_len`` for compact
        variable Q. With ``capture_range=True``, the largest query length to
        cover.
    num_heads : int
        Query heads per token, in ``[1, 128]``.
    kv_lora_rank : int
        Latent dimension of the KV cache. Defaults to ``512``.
    variable_q : bool
        Whether launches use compact variable Q (``cum_seq_lens_q``). A
        variable-Q launch with few query tokens uses more KV splits than a
        fixed-Q launch of the same shape, so it can need more workspace. A
        variable-Q result also covers fixed-Q launches of the same shapes.
    total_q : Optional[int]
        Compact query token count of a variable-Q launch, with
        ``capture_range=False`` only. Defaults to ``batch_size``.
    max_seq_len : Optional[int]
        ``max_seq_len`` of the launch, with ``capture_range=False`` only.
        Short contexts can use fewer splits; ``None`` sizes for any length.
    num_kv_splits : Optional[int]
        Explicit split budget of the monolithic implementation (``1..48``), or
        ``None``/``-1`` for its default heuristic. Autotuned split tactics are
        only selected when they fit the workspace, so they need not be covered.
    cute_dsl_impl : {"auto", "modular", "monolithic"}
        Implementation request, resolved as by
        :func:`trtllm_batch_decode_with_kv_cache_mla`.
    has_sinks : bool
        Whether launches pass ``sinks`` (selects the modular implementation
        under ``"auto"``).
    enable_dcp : bool
        Whether launches use decode context parallelism (monolithic only).
    capture_range : bool
        When ``True`` (default), return the largest requirement over every
        batch size in ``1..batch_size`` and every query length in
        ``1..q_len``, for any KV length, so one buffer allocated before CUDA
        graph capture serves every captured and eager launch. Variable-Q
        coverage assumes every request has at least one query token
        (``total_q >= B``); launches with empty requests can need more and
        should be sized with ``capture_range=False`` and their ``total_q``.
        Because the KV length is unbounded, a range with very long queries
        can include launches whose workspace exceeds the kernels' signed
        32-bit indexing range (for example variable Q with 128 heads and
        ``q_len`` above 441 on a 148-SM GPU). The query then raises
        ``ValueError`` instead of reporting a capacity, as those launches
        would at long KV lengths. Callers with a bounded KV length can size
        each launch with ``capture_range=False`` and its ``max_seq_len``.
        When ``False``, return the exact requirement of the single launch
        described by the arguments.
    device : Optional[Union[torch.device, str, int]]
        Target SM100/SM103/SM107 CUDA device whose SM count determines the
        split count. Defaults to the current CUDA device.

    Returns
    -------
    CuteDslMLADecodeWorkspaceRequirement
        Required ``size_bytes`` and base ``alignment`` of ``workspace_buffer``.
    """
    return _requirement(
        batch_size,
        q_len,
        num_heads,
        kv_lora_rank,
        variable_q,
        total_q,
        max_seq_len,
        num_kv_splits,
        cute_dsl_impl,
        has_sinks,
        enable_dcp,
        capture_range,
        device,
    )


@flashinfer_api
def get_cute_dsl_mla_decode_workspace_size_bytes(
    batch_size: int,
    q_len: int,
    num_heads: int,
    kv_lora_rank: int = 512,
    *,
    variable_q: bool = False,
    total_q: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    num_kv_splits: Optional[int] = None,
    cute_dsl_impl: Literal["auto", "modular", "monolithic"] = "auto",
    has_sinks: bool = False,
    enable_dcp: bool = False,
    capture_range: bool = True,
    device: Optional[Union[torch.device, str, int]] = None,
) -> int:
    """Return the required ``workspace_buffer`` bytes for CuTe DSL MLA decode.

    See :func:`get_cute_dsl_mla_decode_workspace_requirement` for the
    arguments, which this function takes unchanged. It returns that
    requirement's ``size_bytes``. The base alignment requirement (32 bytes) is
    met by buffers from the PyTorch CUDA allocator.
    """
    return _requirement(
        batch_size,
        q_len,
        num_heads,
        kv_lora_rank,
        variable_q,
        total_q,
        max_seq_len,
        num_kv_splits,
        cute_dsl_impl,
        has_sinks,
        enable_dcp,
        capture_range,
        device,
    ).size_bytes
