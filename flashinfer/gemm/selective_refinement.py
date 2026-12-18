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

from typing import Any, Optional

import torch

from ..api_logging import flashinfer_experimental_api

# Thin experimental entry points. The kernels, their compilation and the head
# objects live in flashinfer.experimental.selective_refinement.

_MAX_K = 64
_MAX_BATCH_SIZE = 128


@flashinfer_experimental_api(feature="selective refinement vocabulary head")
def selective_topk_head(
    weight: torch.Tensor,
    k: int,
    max_batch_size: int,
    *,
    max_candidates: Optional[int] = None,
) -> Any:
    r"""Prepare an exact top-k vocabulary head that does not score every token.

    The returned head computes, for each row of a BF16 hidden-state batch, the
    ``k`` largest entries of ``hidden @ weight.T`` and their token ids. An INT8
    copy of ``weight`` gives an interval around every score; only the rows whose
    interval can reach the top ``k`` are rescored in BF16. The result has the
    score bits, token ids and order that the head's BF16 rescoring kernel gives
    when it scores every vocabulary row.

    Parameters
    ----------
    weight : torch.Tensor
        Output embedding ``[V, D]``, BF16, contiguous, on an SM100 GPU. ``D`` is
        a multiple of 128 and ``V`` is at least ``128 * k``. The head keeps a
        reference and the caller must not modify the tensor.
    k : int
        Number of scores per row, fixed for the head, ``1 <= k <= 64``.
    max_batch_size : int
        Rows of every hidden-state batch passed to ``run``, at most 128. A
        batch may hold fewer live rows (``live_rows``).
    max_candidates : Optional[int]
        Longest list of rows a group of 32 hidden states may rescore. A call
        that needs more sets ``fell_back``. Defaults to ``V``, which never cuts
        a list.

    Returns
    -------
    SelectiveTopKHead
        ``head.run(hidden, penalty=None, *, live_rows=None)`` returns
        ``(values, ids, fell_back)``. When ``fell_back`` is true the caller
        reruns on :func:`dense_topk_head`. See
        ``flashinfer/experimental/selective_refinement/README.md``.
    """
    _check_arguments(weight, k, max_batch_size)
    from ..experimental.selective_refinement import SelectiveTopKHead

    return SelectiveTopKHead(weight, k, max_batch_size, max_candidates)


@flashinfer_experimental_api(feature="dense top-k vocabulary head")
def dense_topk_head(
    weight: torch.Tensor,
    k: int,
    max_batch_size: int,
    *,
    projection: str = "auto",
) -> Any:
    r"""Prepare a vocabulary head that scores every token and returns the top k.

    The returned head runs a full BF16 projection ``hidden @ weight.T`` and then
    a grouped top-k: the largest score of each group of 16 consecutive tokens,
    the best groups by ``flashinfer.top_k``, and a sort of the tokens in those
    groups. Its output has the layout of :func:`selective_topk_head`, and a
    caller reruns on it when that head sets ``fell_back``.

    Parameters
    ----------
    weight : torch.Tensor
        Output embedding ``[V, D]``, BF16, contiguous, on an SM100 GPU. ``V`` is
        at least 16 times ``k`` rounded up to a power of two.
    k : int
        Number of scores per row, fixed for the head, ``1 <= k <= 64``.
    max_batch_size : int
        Rows of every hidden-state batch passed to ``run``, at most 128.
    projection : str
        ``"deep_gemm"`` for DeepGEMM's ``bf16_gemm_nt`` (needs the ``deep_gemm``
        package), ``"torch"`` for the cuBLAS GEMM of ``F.linear``, or ``"auto"``
        for DeepGEMM when it is installed and ``"torch"`` otherwise.

    Returns
    -------
    DenseTopKHead
        ``head.run(hidden, penalty=None)`` returns ``(values, ids, fell_back)``
        with ``fell_back`` always false. ``head.projection`` names the
        projection that runs.
    """
    _check_arguments(weight, k, max_batch_size)
    from ..experimental.selective_refinement import DenseTopKHead

    return DenseTopKHead(weight, k, max_batch_size, projection)


def _check_arguments(weight: torch.Tensor, k: int, max_batch_size: int) -> None:
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2:
        raise ValueError("weight must be a 2-D tensor [V, D]")
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"weight must be BF16, got {weight.dtype}")
    if not weight.is_contiguous():
        raise ValueError("weight must be contiguous")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= _MAX_K:
        raise ValueError(f"k must be an integer in [1, {_MAX_K}], got {k!r}")
    if (
        isinstance(max_batch_size, bool)
        or not isinstance(max_batch_size, int)
        or not 1 <= max_batch_size <= _MAX_BATCH_SIZE
    ):
        raise ValueError(
            f"max_batch_size must be an integer in [1, {_MAX_BATCH_SIZE}], "
            f"got {max_batch_size!r}"
        )
    if not weight.is_cuda:
        raise ValueError("weight must be on a CUDA device")
