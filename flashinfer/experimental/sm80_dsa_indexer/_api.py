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

"""Argument checks and launch of the SM8x DSA indexer scorers.

``s[t, j] = k_scale[j] * sum_h w[t, h] * relu(q[t, h] . k[j])`` in fp32, for
FP8 (e4m3) ``q`` (8 heads x 128) and ``k`` (128).  Every output element is
written by one thread in a fixed order, so results are deterministic and do not
depend on the key-range split."""

import functools
from pathlib import Path
from typing import Optional

import torch

_CSRC = Path(__file__).resolve().parent / "csrc"
HEADS = 8
HEAD_DIM = 128
_FP8 = torch.float8_e4m3fn
_TILE_ROWS = 32  # query rows per CTA of the ragged scorer
_KEY_CHUNK = 64  # key-range split granularity


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=None)
def _module():
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[8]
    )
    return gen_jit_spec(
        "dsa_indexer_sm80",
        [_CSRC / "dsa_indexer_sm80_ragged.cu", _CSRC / "dsa_indexer_sm80_paged.cu"],
        extra_cuda_cflags=[*nvcc_flags, "-O3"],
        extra_include_paths=[_CSRC],
        use_fast_math=False,
    ).build_and_load()


def _check_device(t: torch.Tensor) -> None:
    if not t.is_cuda or torch.cuda.get_device_capability(t.device)[0] != 8:
        raise NotImplementedError(
            "backend='sm80' needs an SM8x (compute capability 8.x) GPU"
        )


def _same_device(q: torch.Tensor, **tensors: Optional[torch.Tensor]) -> None:
    for name, t in tensors.items():
        if t is not None and t.device != q.device:
            raise ValueError(
                f"{name} must be on the device of q ({q.device}), got {t.device}"
            )


def _check_num_splits(num_splits: Optional[int]) -> None:
    if num_splits is not None and (
        isinstance(num_splits, bool)
        or not isinstance(num_splits, int)
        or not (1 <= num_splits <= 65535)
    ):
        raise ValueError(
            f"num_splits must be an integer in [1, 65535], got {num_splits!r}"
        )


def _check_no_storage_overlap(
    out: torch.Tensor, **tensors: Optional[torch.Tensor]
) -> None:
    """Reject ``out`` aliasing any live input storage (prevents cross-CTA races with splits)."""
    if out.numel() == 0:
        return
    out_ptr = out.data_ptr()
    out_end = (
        out_ptr
        + ((out.shape[0] - 1) * out.stride(0) + out.shape[1]) * out.element_size()
    )
    for name, t in tensors.items():
        if t is None or t.numel() == 0:
            continue
        span = (
            sum(
                (s - 1) * st for s, st in zip(t.shape, t.stride(), strict=True) if s > 0
            )
            + 1
        )
        t_ptr = t.data_ptr()
        t_end = t_ptr + span * t.element_size()
        if out_ptr < t_end and t_ptr < out_end:
            raise ValueError(f"out must not overlap input {name}")


def _contiguous16(t: torch.Tensor, name: str) -> torch.Tensor:
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.data_ptr() % 16:
        raise ValueError(f"{name} must have a 16-byte aligned base")
    return t


def _ragged_splits(rows: int, width: int, device_index: int) -> int:
    """Key-range splits per row block: about four CTAs per SM over the grid, at
    most one per 64-key chunk."""
    blocks = max(1, _cdiv(rows, _TILE_ROWS))
    chunks = max(1, _cdiv(width, _KEY_CHUNK))
    want = _cdiv(4 * _num_sms(device_index), blocks)
    return max(1, min(want, chunks, 16))


def dsa_indexer_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    w: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    max_row_keys: int,
    out: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    """Ragged (prefill) scores ``[T, >= max_row_keys]``: row ``r`` scores keys
    ``[row_starts[r], row_ends[r])`` of ``k`` into columns ``0 ..``; columns
    outside a row's keys are left unwritten.  Bounds outside ``[0, Tkv]`` are
    clamped to it.  Keys of a window beyond the output width are not scored
    (the width is ``out``'s, or ``max_row_keys``).  The head weights ``w`` must satisfy ``|w| <= FLT_MAX / 2**8``
    (the kernel scales ``q``/``k`` by ``2**-4`` into normal FP16 and ``w`` by ``2**8``)."""
    _check_device(q)
    if q.dim() != 3 or q.shape[1:] != (HEADS, HEAD_DIM) or q.dtype != _FP8:
        raise ValueError(
            f"backend='sm80' takes float8_e4m3fn q [T, {HEADS}, {HEAD_DIM}], got {tuple(q.shape)} {q.dtype}"
        )
    if k.dim() == 3 and k.shape[1] == 1:
        k = k[:, 0]
    if k.dim() != 2 or k.shape[1] != HEAD_DIM or k.dtype != _FP8:
        raise ValueError(
            f"backend='sm80' takes float8_e4m3fn k [Tkv, {HEAD_DIM}], got {tuple(k.shape)} {k.dtype}"
        )
    t, n = q.shape[0], k.shape[0]
    if w.shape != (t, HEADS) or w.dtype != torch.float32:
        raise ValueError(
            f"w must be float32 [{t}, {HEADS}], got {tuple(w.shape)} {w.dtype}"
        )
    if k_scale.dim() == 2 and k_scale.shape[1] == 1:
        k_scale = k_scale[:, 0]
    if k_scale.shape != (n,) or k_scale.dtype != torch.float32:
        raise ValueError(
            f"k_scale must be float32 [{n}], got {tuple(k_scale.shape)} {k_scale.dtype}"
        )
    for name, r in (("row_starts", row_starts), ("row_ends", row_ends)):
        if r.shape != (t,) or r.dtype != torch.int32 or r.device != q.device:
            raise ValueError(f"{name} must be int32 [{t}] on the device of q")
    if max_row_keys < 1:
        raise ValueError("max_row_keys must be positive")
    _check_num_splits(num_splits)
    _same_device(q, k=k, k_scale=k_scale, w=w, out=out)
    _contiguous16(q, "q")
    _contiguous16(k, "k")
    for name, x in (
        ("w", w),
        ("k_scale", k_scale),
        ("row_starts", row_starts),
        ("row_ends", row_ends),
    ):
        if not x.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if out is None:
        out = torch.empty((t, max_row_keys), dtype=torch.float32, device=q.device)
    elif (
        out.dtype != torch.float32
        or out.dim() != 2
        or out.shape[0] != t
        or out.shape[1] < max_row_keys
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"out must be float32 [{t}, >= {max_row_keys}] with a unit column stride"
        )
    elif t > 1 and out.stride(0) < out.shape[1]:
        raise ValueError(
            "out rows must not overlap (stride(0) >= shape[1]); an expanded or aliased view is not allowed"
        )
    _check_no_storage_overlap(
        out, q=q, k=k, k_scale=k_scale, w=w, row_starts=row_starts, row_ends=row_ends
    )
    if t == 0 or n == 0:
        return out
    splits = (
        num_splits
        if num_splits is not None
        else _ragged_splits(t, out.shape[1], q.device.index or 0)
    )
    _module().dsa_indexer_logits_sm80_ragged(
        q, k, k_scale, w, row_starts, row_ends, out, splits, 0
    )
    return out


# Resident CTAs per SM of the paged kernel by next_n (its __launch_bounds__ minBlocks: paged_min_blocks).
_PAGED_CTAS_PER_SM = {1: 2, 2: 3, 4: 3}


def _paged_splits(batch: int, width: int, next_n: int, device_index: int) -> int:
    """Key-range splits per request, at most one per 64-key chunk of the output
    width (no host sync on the lengths).  The grid ``batch x splits`` should fill
    whole waves of the resident CTA slots ``S = ctas_per_sm * SMs``: a batch of
    at least ``S`` requests takes one CTA each; otherwise the smallest wave
    count ``k <= 4`` whose split ``floor(k * S / batch)`` keeps at least 3/4 of
    ``k * S`` slots busy is used."""
    slots = _PAGED_CTAS_PER_SM[next_n] * _num_sms(device_index)
    batch = max(1, batch)
    splits = 1
    if batch < slots:
        for waves in (1, 2, 3, 4):
            cand = (waves * slots) // batch
            if cand >= 1 and batch * cand * 4 >= 3 * waves * slots:
                splits = cand
                break
    return max(1, min(splits, _cdiv(width, _KEY_CHUNK)))


def dsa_indexer_logits_paged(
    q: torch.Tensor,
    cache: torch.Tensor,
    w: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    max_row_keys: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    """Paged (decode) scores ``[B * next_n, >= max_row_keys]``: token ``j`` of
    request ``b`` scores the positions ``[0, context_lens[b, j])`` of the keys
    that ``block_table[b]`` maps into ``cache`` (uint8 ``[pages, block_size, 1,
    132]``; per page the fp8 values, then the fp32 key scales).  ``q`` is
    float8_e4m3fn ``[B, next_n, 8, 128]``, ``w`` float32 ``[B * next_n, 8]``,
    ``next_n`` is 1, 2 or 4 and ``block_size`` a power of two >= 16.  Columns at
    or beyond a token's context length, or beyond the output width (``out``'s,
    or ``max_row_keys``), are left unwritten.  ``context_lens`` is clamped to
    ``min(block_table.shape[1] * block_size, out.shape[1])`` and out-of-range page IDs
    (``< 0`` or ``>= cache.shape[0]``) are guarded and write ``0.0``.  The kernel scales ``q``/``k`` by ``2**-4``
    into normal FP16 (NaN preserved) and ``w`` and key scales by ``2**4`` each
    (compiled without FTZ), requiring ``|w|, |k_scale| <= FLT_MAX / 16``."""
    _check_device(q)
    if q.dim() != 4 or q.shape[2:] != (HEADS, HEAD_DIM) or q.dtype != _FP8:
        raise ValueError(
            f"backend='sm80' takes float8_e4m3fn q [B, next_n, {HEADS}, {HEAD_DIM}], got {tuple(q.shape)} {q.dtype}"
        )
    b, next_n = q.shape[0], q.shape[1]
    if next_n not in (1, 2, 4):
        raise ValueError(f"paged next_n must be 1, 2 or 4, got {next_n}")
    if (
        cache.dim() != 4
        or cache.shape[2] != 1
        or cache.shape[3] != HEAD_DIM + 4
        or cache.dtype != torch.uint8
    ):
        raise ValueError(
            f"cache must be uint8 [pages, block_size, 1, {HEAD_DIM + 4}], got {tuple(cache.shape)} {cache.dtype}"
        )
    bs = cache.shape[1]
    if bs < 16 or (bs & (bs - 1)) != 0:
        raise ValueError(f"cache block_size must be a power of two >= 16, got {bs}")
    if (
        cache.stride(3) != 1
        or cache.stride(1) != HEAD_DIM + 4
        or cache.stride(0) < bs * (HEAD_DIM + 4)
        or cache.stride(0) % 16 != 0
    ):
        raise ValueError(
            "cache must have stride(3) == 1, stride(1) == 132, and a 16-byte aligned page stride >= block_size * 132"
        )
    if w.shape != (b * next_n, HEADS) or w.dtype != torch.float32:
        raise ValueError(
            f"w must be float32 [{b * next_n}, {HEADS}], got {tuple(w.shape)} {w.dtype}"
        )
    if (
        context_lens.shape != (b, next_n)
        or context_lens.dtype != torch.int32
        or context_lens.device != q.device
    ):
        raise ValueError(
            f"context_lens must be int32 [{b}, {next_n}] on the device of q"
        )
    if (
        block_table.dim() != 2
        or block_table.shape[0] != b
        or block_table.dtype != torch.int32
        or block_table.device != q.device
    ):
        raise ValueError(
            f"block_table must be int32 [{b}, max_blocks] on the device of q"
        )
    if block_table.shape[1] > 1 and block_table.stride(1) != 1:
        raise ValueError("block_table needs a unit column stride when max_blocks > 1")
    _check_num_splits(num_splits)
    if max_row_keys is not None and max_row_keys < 1:
        raise ValueError("max_row_keys must be positive")
    _same_device(q, cache=cache, w=w, out=out)
    _contiguous16(q, "q")
    if cache.data_ptr() % 16:
        raise ValueError("cache must have a 16-byte aligned base")
    for name, x in (("w", w), ("context_lens", context_lens)):
        if not x.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if out is None:
        if max_row_keys is None or max_row_keys < 1:
            raise ValueError("pass out or a positive max_row_keys")
        out = torch.empty(
            (b * next_n, max_row_keys), dtype=torch.float32, device=q.device
        )
    elif (
        out.dtype != torch.float32
        or out.dim() != 2
        or out.shape[0] != b * next_n
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"out must be float32 [{b * next_n}, W] with a unit column stride"
        )
    elif b * next_n > 1 and out.stride(0) < out.shape[1]:
        raise ValueError(
            "out rows must not overlap (stride(0) >= shape[1]); an expanded or aliased view is not allowed"
        )
    elif max_row_keys is not None and out.shape[1] < max_row_keys:
        raise ValueError(f"out must be float32 [{b * next_n}, >= {max_row_keys}]")
    _check_no_storage_overlap(
        out, q=q, cache=cache, w=w, context_lens=context_lens, block_table=block_table
    )
    if b == 0 or out.shape[1] == 0:
        return out
    splits = (
        num_splits
        if num_splits is not None
        else _paged_splits(b, out.shape[1], next_n, q.device.index or 0)
    )
    _module().dsa_indexer_logits_sm80_paged(
        q, cache, w, context_lens, block_table, out, splits
    )
    return out
