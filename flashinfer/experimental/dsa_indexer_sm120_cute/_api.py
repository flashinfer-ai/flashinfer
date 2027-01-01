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

"""Contract checks, launch plan and compiled-kernel cache of
``backend="sm120_cute"``. The kernels (and CuTe DSL) are imported on first use."""

import threading
from typing import Any, NamedTuple, Optional, Tuple

import torch

from flashinfer.kda_prefill import _storage_ranges_overlap
from flashinfer.utils import is_sm120f_supported

_HEADS = 4
_HEAD_DIM = 128
_TOP_K = 2048

# A row's scratch is 32 KB, so long calls run in blocks of rows.
_SCRATCH_LIMIT = 128 << 20

# Rank of the threshold among a row's samples, by log2 of the sampling block S.
# It balances the chances of a list below top_k and above its capacity when the
# number of a row's best keys that are sampled is binomial: about 5e-6 of rows
# in all at S = 16, 1.5e-3 at 32 and 2.6e-2 at 64. Those rows are still exact,
# but slow.
_RANKS = {4: 180, 5: 91, 6: 45}


class _Kernels(NamedTuple):
    row_ranges: Any
    sample: Any
    select: Any
    scan: Any
    finish: Any
    resample: Any
    reselect: Any
    fallback: Any


def _fp8_view(t: torch.Tensor):
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    view = from_dlpack(t.view(torch.uint8), assumed_align=16)
    view = view.mark_compact_shape_dynamic(mode=0)
    view.element_type = cutlass.Float8E4M3FN
    return view


def _view(t: torch.Tensor):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t.detach()).mark_layout_dynamic()


def _w_view(w: torch.Tensor):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(w.detach()).mark_compact_shape_dynamic(mode=0)


def _indices_view(indices: torch.Tensor):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(indices).mark_layout_dynamic(leading_dim=1)


def _stream(dev: torch.device):
    import cuda.bindings.driver as cuda

    return cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)


_kernels: dict[int, _Kernels] = {}  # by device index
_compile_lock = threading.Lock()  # CuTe DSL compiles in one thread at a time


def _compile(device_index: int) -> _Kernels:
    """The kernels for one device. Shapes are runtime arguments, so each kernel
    is compiled once per process and device."""
    if device_index not in _kernels:
        with _compile_lock:
            if device_index not in _kernels:
                _kernels[device_index] = _build(torch.device("cuda", device_index))
    return _kernels[device_index]


def _build(dev: torch.device) -> _Kernels:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "backend='sm120_cute' compiles on its first call: run one call "
            "before capturing a CUDA graph"
        )
    try:
        import cutlass.cute as cute
    except ImportError as e:
        raise RuntimeError(
            "backend='sm120_cute' needs CuTe DSL: pip install 'nvidia-cutlass-dsl[cu13]'"
        ) from e

    from . import kernels as K

    i32 = dict(dtype=torch.int32, device=dev)
    q = _fp8_view(
        torch.zeros(1, _HEADS * _HEAD_DIM, dtype=torch.float8_e4m3fn, device=dev)
    )
    k = _fp8_view(torch.zeros(1, _HEAD_DIM, dtype=torch.float8_e4m3fn, device=dev))
    w = _w_view(torch.zeros(1, _HEADS, dtype=torch.float32, device=dev))
    k_scale = _view(torch.ones(1, dtype=torch.float32, device=dev))
    cu = _view(torch.zeros(2, **i32))
    offsets = _view(torch.zeros(1, dtype=torch.int64, device=dev))
    ks, ke = _view(torch.zeros(1, **i32)), _view(torch.ones(1, **i32))
    rows = _view(torch.zeros(K.ROW_WORDS, **i32))
    info = _view(torch.zeros(K.INFO, **i32))
    indices = _indices_view(torch.empty(1, _TOP_K, **i32))
    stream = _stream(dev)
    score_args = (q, w, k, k_scale, ks, ke)
    return _Kernels(
        cute.compile(K.RowRanges(), cu, cu, offsets, ks, ke, 1, 0, 1, 1, stream),
        cute.compile(K.ScorePass(True), *score_args, rows, info, 0, 1, 1, 4, 0, stream),
        cute.compile(K.Select(), ks, ke, rows, info, 0, 1, 1, 4, stream),
        cute.compile(
            K.ScorePass(False), *score_args, rows, info, 0, 1, 1, 4, 0, stream
        ),
        cute.compile(K.Finish(), ks, ke, rows, info, indices, 0, 1, 1, 0, stream),
        cute.compile(
            K.ScorePass(True, retry=True),
            *score_args,
            rows,
            info,
            0,
            1,
            1,
            4,
            0,
            stream,
        ),  # fmt: skip
        cute.compile(K.Reselect(), ks, ke, rows, info, 0, 1, 1, 4, stream),
        cute.compile(K.Fallback(), *score_args, info, indices, 0, 1, 0, stream),
    )


def _num_samples(num_keys: int, shift: int) -> int:
    return (num_keys + (1 << shift) - 1) >> shift


def _thinned(num_keys: int, max_samples: int) -> Tuple[int, int]:
    """(log2 of the sampling block, threshold rank): one key in 16, thinned only
    while num_keys has more than max_samples samples."""
    shift = min(_RANKS)
    while _num_samples(num_keys, shift) > max_samples:
        shift += 1
    return shift, _RANKS.get(shift, max(1, -(-3328 >> shift)))


def _sample_plan(num_keys: int, max_row_keys: int) -> Tuple[int, int]:
    """The first sample, two 16-bit prefixes to a word of a row's scratch. None
    when every row's keys fit its list."""
    from . import kernels as K

    if max_row_keys <= K.CAP:
        return min(_RANKS), K.NO_SAMPLE
    return _thinned(num_keys, 2 * K.ROW_WORDS)


def _retry_plan(num_keys: int) -> Tuple[int, int]:
    """The second sample, of whole 32-bit order keys."""
    from . import kernels as K

    return _thinned(num_keys, K.ROW_WORDS)


def _tiles_per_cta(num_keys: int, ctas: int = 16) -> int:
    """Key tiles per scoring CTA: about `ctas` CTAs per 32 rows."""
    from . import kernels as K

    num_tiles = (num_keys + K.BN - 1) // K.BN
    return max(1, min(K.TILES_PER_CTA_MAX * 16 // ctas, (num_tiles + ctas - 1) // ctas))


def _aligned(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


def _check(
    q, k, w, cu_seqlens_q, cu_seqlens_k, k_scale, top_k, q_causal_offsets, ratio
) -> None:
    if q.dtype != torch.float8_e4m3fn or k.dtype != torch.float8_e4m3fn:
        raise ValueError("backend='sm120_cute' takes float8_e4m3fn q and k")
    if q.dim() != 3 or tuple(q.shape[1:]) != (_HEADS, _HEAD_DIM):
        raise ValueError(
            f"backend='sm120_cute' takes q [T, {_HEADS}, {_HEAD_DIM}], "
            f"got {tuple(q.shape)}"
        )
    if k.dim() != 2 or k.shape[1] != _HEAD_DIM:
        raise ValueError(f"k must be [Tkv, {_HEAD_DIM}], got {tuple(k.shape)}")
    if top_k != _TOP_K:
        raise ValueError(f"backend='sm120_cute' supports top_k={_TOP_K} only")
    if not 1 <= ratio < 2**31:
        raise ValueError("ratio must be positive and below 2**31")
    if w.dtype != torch.float32 or tuple(w.shape) != (q.shape[0], _HEADS):
        raise ValueError(f"w must be float32 [T, {_HEADS}]")
    if k_scale.dtype != torch.float32 or k_scale.numel() != k.shape[0]:
        raise ValueError("k_scale must be float32 [Tkv]")
    for name, cu in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if cu.dtype != torch.int32 or cu.dim() != 1 or cu.numel() < 2:
            raise ValueError(f"{name} must be int32 [S + 1] with S >= 1")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("cu_seqlens_q and cu_seqlens_k must have the same length")
    tensors = [k, w, cu_seqlens_q, cu_seqlens_k, k_scale]
    if q_causal_offsets is not None:
        if (
            q_causal_offsets.dtype != torch.int64
            or q_causal_offsets.numel() != cu_seqlens_q.numel() - 1
        ):
            raise ValueError("q_causal_offsets must be int64 [S]")
        tensors.append(q_causal_offsets)
    if any(t.device != q.device for t in tensors):
        raise ValueError("all inputs must be on q's device")


def dsa_indexer_det_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    k_scale: torch.Tensor,
    top_k: int = _TOP_K,
    q_causal_offsets: Optional[torch.Tensor] = None,
    ratio: int = 1,
    max_seqlen_k: Optional[int] = None,
    indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, None]:
    """The ragged FP8 form with four heads and return_scores=False (see
    flashinfer.dsa_indexer.dsa_indexer_det_topk)."""
    _check(q, k, w, cu_seqlens_q, cu_seqlens_k, k_scale, top_k, q_causal_offsets, ratio)
    for name, t in (
        ("q", q),
        ("k", k),
        ("w", w),
        ("cu_seqlens_q", cu_seqlens_q),
        ("cu_seqlens_k", cu_seqlens_k),
        ("k_scale", k_scale),
        ("q_causal_offsets", q_causal_offsets),
        ("indices", indices),
    ):
        # its storage, which the kernels access, holds the opposite sign
        if t is not None and t.is_neg():
            raise ValueError(f"{name} must not be a lazy negative view")
    dev = q.device
    if dev.type != "cuda" or not is_sm120f_supported(dev):
        raise RuntimeError(
            "backend='sm120_cute' needs an SM12x GPU and CUDA 12.9 or newer"
        )
    num_rows, num_keys = q.shape[0], k.shape[0]
    if indices is None:
        indices = torch.empty(num_rows, top_k, dtype=torch.int32, device=dev)
    elif (
        indices.dtype != torch.int32
        or indices.device != dev
        or tuple(indices.shape) != (num_rows, top_k)
        or not indices.is_contiguous()
    ):
        raise ValueError(f"indices must be contiguous int32 [T, {top_k}] on q's device")
    else:
        inputs = (q, k, w, k_scale, cu_seqlens_q, cu_seqlens_k, q_causal_offsets)
        if any(t is not None and _storage_ranges_overlap(indices, t) for t in inputs):
            raise ValueError("indices must not overlap an input")
    max_row_keys = num_keys if max_seqlen_k is None else min(num_keys, max_seqlen_k)
    if max_row_keys < 0:
        raise ValueError("max_seqlen_k must be non-negative")
    if num_rows == 0:
        return indices, None
    if max_row_keys == 0:
        return indices.fill_(-1), None

    # CuTe DSL exports tensors of the current device only, and launches there
    with torch.cuda.device(dev):
        _launch(
            q, k, w, cu_seqlens_q, cu_seqlens_k, k_scale, q_causal_offsets,
            int(ratio), max_row_keys, indices,
        )  # fmt: skip
    return indices, None


def _launch(
    q, k, w, cu_seqlens_q, cu_seqlens_k, k_scale, q_causal_offsets, ratio,
    max_row_keys, indices,
) -> None:  # fmt: skip
    dev, num_rows, num_keys = q.device, q.shape[0], k.shape[0]
    fns = _compile(dev.index)  # first, as it names a missing CuTe DSL

    from . import kernels as K

    row_ks = torch.empty(num_rows, dtype=torch.int32, device=dev)
    row_ke = torch.empty(num_rows, dtype=torch.int32, device=dev)
    row_block = min(
        num_rows, _SCRATCH_LIMIT // (4 * (K.ROW_WORDS + K.INFO)) // K.BM * K.BM
    )
    row_scratch = torch.empty(row_block * K.ROW_WORDS, dtype=torch.int32, device=dev)
    row_info = torch.empty(row_block * K.INFO, dtype=torch.int32, device=dev)
    offsets = (
        torch.empty(1, dtype=torch.int64, device=dev)
        if q_causal_offsets is None
        else q_causal_offsets.contiguous().view(-1)
    )

    stream = _stream(dev)
    ks, ke = _view(row_ks), _view(row_ke)
    rows, info, out = _view(row_scratch), _view(row_info), _indices_view(indices)
    score_args = (
        _fp8_view(_aligned(q).view(num_rows, _HEADS * _HEAD_DIM)),
        _w_view(w.contiguous()),
        _fp8_view(_aligned(k)),
        _view(k_scale.contiguous().view(-1)),
        ks,
        ke,
    )
    shift, rank = _sample_plan(num_keys, max_row_keys)
    retry_shift, retry_rank = _retry_plan(num_keys)
    scan_tiles = _tiles_per_cta(num_keys)
    fns.row_ranges(
        _view(cu_seqlens_q.contiguous()),
        _view(cu_seqlens_k.contiguous()),
        _view(offsets),
        ks,
        ke,
        num_rows,
        int(q_causal_offsets is not None),
        ratio,
        num_keys,
        stream,
    )
    for r0 in range(0, num_rows, row_block):
        r1 = min(num_rows, r0 + row_block)
        block = (rows, info, r0, r1)
        if rank != K.NO_SAMPLE:
            tiles = _tiles_per_cta(_num_samples(num_keys, shift))
            fns.sample(*score_args, *block, tiles, shift, K.M_LIST, stream)
        fns.select(ks, ke, *block, rank, shift, stream)
        fns.scan(*score_args, *block, scan_tiles, shift, K.M_LIST, stream)
        fns.finish(ks, ke, rows, info, out, r0, r1, r1 - r0, K.M_LIST, stream)
        failed = K.M_RETRY
        if rank != K.NO_SAMPLE:
            # once more for the rows whose list failed
            tiles = _tiles_per_cta(_num_samples(num_keys, retry_shift), 4)
            fns.resample(*score_args, *block, tiles, retry_shift, K.M_RETRY, stream)
            fns.reselect(ks, ke, *block, retry_rank, retry_shift, stream)
            tiles = _tiles_per_cta(num_keys, 4)
            fns.scan(*score_args, *block, tiles, shift, K.M_RETRY, stream)
            ctas = min(r1 - r0, K.RETRY_CTAS)
            fns.finish(ks, ke, rows, info, out, r0, r1, ctas, K.M_RETRY, stream)
            failed = K.M_FALLBACK
        fns.fallback(*score_args, info, out, r0, r1, failed, stream)
