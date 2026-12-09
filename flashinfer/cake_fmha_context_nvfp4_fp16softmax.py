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

Cake paged context attention on SM107 (Rubin) over an NVFP4 K/V cache.

This is the ``backend="cake"`` route of
:func:`flashinfer.prefill.trtllm_batch_context_with_kv_cache` on compute
capability 10.7 for E4M3 queries over the NVFP4 paged cache that
:func:`flashinfer.fp4_quantization.nvfp4_quantize_paged_kv_cache` writes (HND
pages of 64 tokens, head dim 128), with ``use_fp16_softmax=True`` and an FP16
output.  The programs are the generated units of
``flashinfer.jit.cake_fmha_context_nvfp4_fp16softmax``.

A launch selects its program from host-known values only: the mask (causal,
dense or a variable window), the GQA group (four query heads to a tile when it
is a multiple of 4, else one), the batch, the query heads and the longest
request (a causal launch picks its order of tiles from them), and the kind of scale
arguments (``bmm1_scale`` and ``bmm2_scale`` both host floats, or both
one-element FP32 device tensors).  It reads no tensor contents, allocates no
memory and launches one kernel, so it can be captured in a CUDA graph.
"""

from __future__ import annotations

import functools
import math
from typing import Any, Optional, Tuple, Union

import torch

from .cake_fmha import _ffi_call_takes_the_torch_stream, _torch_stream_context
from .jit import cake_fmha_context_nvfp4_fp16softmax as _programs
from .jit.cake_program import CakeProgram

__all__ = [
    "TILE_MAJOR_MAX_BATCH",
    "TILE_MAJOR_MAX_Q_LEN",
    "TILE_MAJOR_MIN_HEAD_TILES",
    "cake_context_nvfp4_fp16softmax",
    "launch",
    "launch_grid",
    "prepare_launch",
    "select_program",
    "unsupported_reason",
]

HEAD_DIM = 128
PAGE_SIZE = 64
SCALE_COLUMNS = HEAD_DIM // 16
LOG2E = math.log2(math.e)
#: A causal launch of four heads to a tile walks the Q-token tiles last
#: unless it has at least this many head tiles (``num_qo_heads / 4 x
#: batch_size``), at most :data:`TILE_MAJOR_MAX_BATCH` requests and at most
#: :data:`TILE_MAJOR_MAX_Q_LEN` query tokens a request: there the tile-major
#: order measured faster.
TILE_MAJOR_MIN_HEAD_TILES = 32
TILE_MAJOR_MAX_BATCH = 4
TILE_MAJOR_MAX_Q_LEN = 2048

# (target, mask, scale ABI, heads per tile, order) -> program identifier.
_ROUTES: dict[Tuple[str, str, str, int, str], str] = {
    ("sm_107a", "causal", "host", 4, "tile"): "CAUSAL_G4_HOST",
    ("sm_107a", "causal", "device", 4, "tile"): "CAUSAL_G4_DEVICE",
    ("sm_107a", "causal", "host", 4, "qo"): "CAUSAL_G4_QM_HOST",
    ("sm_107a", "causal", "device", 4, "qo"): "CAUSAL_G4_QM_DEVICE",
    ("sm_107a", "causal", "host", 1, "qo"): "CAUSAL_G1_QM_HOST",
    ("sm_107a", "causal", "device", 1, "qo"): "CAUSAL_G1_QM_DEVICE",
    ("sm_107a", "dense", "host", 4, "tile"): "DENSE_G4_HOST",
    ("sm_107a", "dense", "device", 4, "tile"): "DENSE_G4_DEVICE",
    ("sm_107a", "window", "host", 4, "tile"): "WINDOW_G4_HOST",
    ("sm_107a", "window", "device", 4, "tile"): "WINDOW_G4_DEVICE",
    ("sm_107a", "dense", "host", 1, "qo"): "DENSE_G1_QM_HOST",
    ("sm_107a", "dense", "device", 1, "qo"): "DENSE_G1_QM_DEVICE",
}


# program identifier -> (mask, heads per tile, order): each program's form,
# read off its route.
_FORMS: dict[str, Tuple[str, int, str]] = {
    identifier: (mask, hg, order)
    for (_arch, mask, _scales, hg, order), identifier in _ROUTES.items()
}


@functools.cache
def _target(device_index: int) -> Optional[str]:
    capability = torch.cuda.get_device_capability(device_index)
    return _programs.CAUSAL_G4_HOST.target_for(capability)


def _device_target(device: torch.device) -> Optional[str]:
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _target(index)


def select_program(
    target: str,
    *,
    mask: str,
    device_scales: bool,
    num_qo_heads: int,
    num_kv_heads: int,
    batch_size: int,
    max_q_len: int,
) -> Optional[Tuple[str, CakeProgram]]:
    """The ``(identifier, program)`` serving a launch, or ``None``."""
    group = num_qo_heads // num_kv_heads
    hg = 4 if group % 4 == 0 else 1
    # One head to a tile always walks the Q-token tiles last; four do but on
    # few, short requests over many head tiles.
    tile_major = mask != "causal" or (
        (num_qo_heads // 4) * batch_size >= TILE_MAJOR_MIN_HEAD_TILES
        and batch_size <= TILE_MAJOR_MAX_BATCH
        and max_q_len <= TILE_MAJOR_MAX_Q_LEN
    )
    order = "tile" if hg == 4 and tile_major else "qo"
    scales = "device" if device_scales else "host"
    identifier = _ROUTES.get((target, mask, scales, hg, order))
    if identifier is None:
        return None
    return identifier, getattr(_programs, identifier)


def _heads_per_tile(identifier: str) -> int:
    return _FORMS[identifier][1]


def _q_tiles(identifier: str, max_q_len: int) -> int:
    """The Q-token tiles of the longest request: a tile holds ``256 / heads per tile`` tokens."""
    return -(-max_q_len // (256 // _heads_per_tile(identifier)))


def launch_grid(
    identifier: str,
    *,
    num_qo_heads: int,
    num_kv_heads: int,
    batch_size: int,
    max_q_len: int,
) -> Tuple[int, int, int]:
    """The launch grid of ``identifier``: one CTA pair per (head tile, Q-token
    tile, KV head, request), Q-token tiles in z for a qo-major program."""
    head_tiles = num_qo_heads // num_kv_heads // _heads_per_tile(identifier)
    q_tiles = _q_tiles(identifier, max_q_len)
    if _FORMS[identifier][2] == "qo":
        return (2 * head_tiles * num_kv_heads, batch_size, q_tiles)
    return (2 * head_tiles * q_tiles, num_kv_heads, batch_size)


def _unit_axes(t: torch.Tensor) -> torch.Tensor:
    """``t`` with each size-1 axis given its row-major stride, as a view.

    A size-1 axis is never stepped, so its stride is free, and
    ``contiguous()`` keeps whatever stride it had (a one-KV-head cache
    transposed from NHD keeps an 8-byte one); a tensor map takes strides of
    whole 16 bytes.
    """
    strides = list(t.stride())
    for axis in range(t.dim() - 2, -1, -1):
        if t.size(axis) == 1:
            strides[axis] = strides[axis + 1] * t.size(axis + 1)
    if strides == list(t.stride()):
        return t
    return t.as_strided(t.shape, strides)


def _strides_ok(t: torch.Tensor, tile_axes: int = 1) -> bool:
    """A unit innermost stride, and 16-byte strides on every axis outside the
    innermost ``tile_axes`` (the axes a tensor-map box spans densely)."""
    t = _unit_axes(t)
    return t.stride(-1) == 1 and all(
        s * t.element_size() % 16 == 0 for s in t.stride()[:-tile_axes]
    )


def unsupported_reason(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_block_scales: Optional[torch.Tensor],
    value_block_scales: Optional[torch.Tensor],
    out: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cum_seq_lens_q: torch.Tensor,
    bmm1_scale: Union[float, torch.Tensor],
    bmm2_scale: Union[float, torch.Tensor],
    mask: Optional[str],
    use_fp16_softmax: Optional[bool],
    uses_spcompress: Optional[bool],
    sinks: Any,
    lse: Optional[torch.Tensor],
    return_lse: bool,
    skip_softmax_threshold_scale_factor: Optional[float],
    uses_shared_paged_kv_idx: bool,
) -> Optional[str]:
    """Why the SM107 cake route cannot serve a launch, or ``None``."""
    if _device_target(query.device) is None:
        return "the SM107 cake context programs ship sm_107a only"
    if not use_fp16_softmax or uses_spcompress:
        return "it requires use_fp16_softmax=True (and no uses_spcompress)"
    if (
        query.dtype != torch.float8_e4m3fn
        or query.dim() != 3
        or query.size(-1) != HEAD_DIM
    ):
        return "it takes E4M3 queries [num_tokens, num_qo_heads, 128]"
    if (
        out.dtype != torch.float16
        or not out.is_contiguous()
        or out.shape != query.shape
    ):
        return "it writes a contiguous FP16 output of the query's shape"
    if key_block_scales is None or value_block_scales is None:
        return "it takes an NVFP4 K/V cache with kv_cache_sf"
    for name, cache, width, tile_axes in (
        ("key cache", key_cache, HEAD_DIM // 2, 1),
        ("value cache", value_cache, HEAD_DIM // 2, 1),
        # A page-head's scales are one dense [64, 8] tile.
        ("key block scales", key_block_scales, SCALE_COLUMNS, 2),
        ("value block scales", value_block_scales, SCALE_COLUMNS, 2),
    ):
        if cache.dim() != 4 or cache.shape[-2:] != (PAGE_SIZE, width):
            return f"the {name} must be HND pages of {PAGE_SIZE} tokens (head dim {HEAD_DIM})"
        if not _strides_ok(cache, tile_axes):
            return f"the {name} strides must be multiples of 16 bytes with a unit innermost stride"
    if (
        key_block_scales.stride(-2) != SCALE_COLUMNS
        or value_block_scales.stride(-2) != SCALE_COLUMNS
    ):
        return "each page-head tile of the block scales must be dense"
    if key_cache.dtype != torch.uint8 or value_cache.dtype != torch.uint8:
        return "the K/V cache must hold NVFP4 bytes (uint8)"
    for scales in (key_block_scales, value_block_scales):
        if scales.dtype not in (torch.float8_e4m3fn, torch.uint8):
            return "the block scales must be E4M3 (float8_e4m3fn)"
    num_kv_heads = key_cache.size(1)
    if query.size(1) % num_kv_heads or value_cache.size(1) != num_kv_heads:
        return "the query heads must be a multiple of the KV heads"
    if not _strides_ok(query):
        return "the query strides must be multiples of 16 bytes with a unit innermost stride"
    if mask is None:
        return "it serves causal, dense and variable-window attention"
    if sinks is not None or lse is not None or return_lse:
        return "it computes no attention sinks and no LSE"
    if skip_softmax_threshold_scale_factor not in (None, 1e-30):
        return "it has no skip-softmax"
    if (
        not uses_shared_paged_kv_idx
        or block_tables.dim() != 2
        or not block_tables.is_contiguous()
    ):
        return "it takes one contiguous [batch_size, max_num_pages] page table"
    if (
        block_tables.dtype != torch.int32
        or seq_lens.dtype != torch.int32
        or cum_seq_lens_q.dtype != torch.int32
    ):
        return "the page table and the lengths must be int32"
    if isinstance(bmm1_scale, torch.Tensor) != isinstance(bmm2_scale, torch.Tensor):
        return "pass bmm1_scale and bmm2_scale both as floats or both as tensors"
    if isinstance(bmm1_scale, torch.Tensor):
        for scale in (bmm1_scale, bmm2_scale):
            if (
                not isinstance(scale, torch.Tensor)
                or scale.dtype != torch.float32
                or scale.numel() != 1
                or scale.device != query.device
            ):
                return "device scales must be one-element FP32 tensors on the query's device"
    return None


def prepare_launch(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_block_scales: torch.Tensor,
    value_block_scales: torch.Tensor,
    out: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cum_seq_lens_q: torch.Tensor,
    max_q_len: int,
    batch_size: int,
    bmm1_scale: Union[float, torch.Tensor],
    bmm2_scale: Union[float, torch.Tensor],
    mask: str,
    variable_window_token_starts: Optional[torch.Tensor] = None,
    variable_window_token_ends: Optional[torch.Tensor] = None,
) -> Tuple[str, CakeProgram, Tuple[Any, ...]]:
    """The program identifier, the program and the positional call of its
    binding (the grid last) for this context attention.

    The arguments are those of ``trtllm_batch_context_with_kv_cache`` after
    its HND conversion; :func:`unsupported_reason` has accepted them.
    """
    num_qo_heads = query.size(1)
    num_kv_heads = key_cache.size(1)
    device_scales = isinstance(bmm1_scale, torch.Tensor)
    selected = select_program(
        _device_target(query.device),
        mask=mask,
        device_scales=device_scales,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        batch_size=batch_size,
        max_q_len=max_q_len,
    )
    if selected is None:
        raise NotImplementedError(
            "The SM107 cake context programs cover a variable window only for a "
            "GQA group that is a multiple of 4."
        )
    identifier, program = selected
    grid = launch_grid(
        identifier,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        batch_size=batch_size,
        max_q_len=max_q_len,
    )
    # The pointers a program never reads take a view of the query offsets:
    # the host-scale programs read no scale pointer, and only the window
    # programs read the window bounds.
    unread_f32 = cum_seq_lens_q.view(torch.float32)
    if device_scales:
        k_scale, v_scale, scale_log2, o_scale = bmm1_scale, bmm2_scale, LOG2E, 1.0
    else:
        k_scale, v_scale = unread_f32, unread_f32
        scale_log2, o_scale = float(bmm1_scale) * LOG2E, float(bmm2_scale)
    starts = (
        cum_seq_lens_q
        if variable_window_token_starts is None
        else variable_window_token_starts
    )
    ends = (
        cum_seq_lens_q
        if variable_window_token_ends is None
        else variable_window_token_ends
    )
    args = (
        _unit_axes(query.view(torch.uint8)),
        _unit_axes(key_cache),
        _unit_axes(value_cache),
        _unit_axes(out),
        out,
        _unit_axes(key_block_scales.view(torch.uint8)),
        _unit_axes(value_block_scales.view(torch.uint8)),
        k_scale,
        v_scale,
        block_tables,
        block_tables.size(1),
        cum_seq_lens_q,
        seq_lens,
        starts,
        ends,
        scale_log2,
        num_qo_heads,
        num_kv_heads,
        num_qo_heads // num_kv_heads,
        _q_tiles(identifier, max_q_len),
        o_scale,
        *grid,
    )
    return identifier, program, args


def launch(program: CakeProgram, args: Tuple[Any, ...], device: torch.device) -> None:
    """Call ``program``'s binding with ``args`` on torch's current stream."""
    run = program.entry(_device_target(device))
    if _ffi_call_takes_the_torch_stream():
        run(*args)
    else:
        with _torch_stream_context(device):
            run(*args)


def cake_context_nvfp4_fp16softmax(**kwargs: Any) -> torch.Tensor:
    """Launch the program serving this context attention, into ``out``
    (the keywords of :func:`prepare_launch`)."""
    _identifier, program, args = prepare_launch(**kwargs)
    launch(program, args, kwargs["query"].device)
    return kwargs["out"]
