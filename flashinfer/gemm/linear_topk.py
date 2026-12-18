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

# Thin experimental entry point. The kernels, their compilation and the plan
# object live in flashinfer.experimental.linear_topk.

_MAX_K = 64
_MAX_BATCH_SIZE = 128


@flashinfer_experimental_api(feature="linear top-k (selective vocabulary head)")
def prepare_linear_topk(
    weight: torch.Tensor,
    k: int,
    max_batch_size: int,
    *,
    max_candidates: Optional[int] = None,
) -> Any:
    r"""Prepare an exact top-k vocabulary head that does not score every token.

    The returned plan computes, for each row of a BF16 hidden-state batch, the
    ``k`` largest entries of ``hidden @ weight.T`` and their token ids. An INT8
    copy of ``weight`` gives an interval around every score; only the rows whose
    interval can reach the top ``k`` are rescored in BF16. The result equals the
    plan's own full route (``route="full"``), which rescores every row with the
    same kernel, in score bits, token ids and order.

    Parameters
    ----------
    weight : torch.Tensor
        Output embedding ``[V, D]``, BF16, contiguous, on an SM100 GPU. ``D`` is
        a multiple of 128 and ``V`` is at least ``128 * k``. The plan keeps a
        reference and the caller must not modify the tensor.
    k : int
        Number of scores per row, fixed for the plan, ``1 <= k <= 64``.
    max_batch_size : int
        Rows of every hidden-state batch passed to ``run``, at most 128. A
        batch may hold fewer live rows (``live_rows``).
    max_candidates : Optional[int]
        Longest list of rows a group of 32 hidden states may rescore on the
        selective route. A call that needs more sets ``fell_back``. Defaults to
        ``V``, which never cuts a list.

    Returns
    -------
    LinearTopKPlan
        ``plan.run(hidden, penalty=None, *, live_rows=None, route="selective")``
        returns ``(values, ids, fell_back)``; see
        ``flashinfer/experimental/linear_topk/README.md``.
    """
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
    from ..experimental.linear_topk import LinearTopKPlan

    return LinearTopKPlan(weight, k, max_batch_size, max_candidates)
