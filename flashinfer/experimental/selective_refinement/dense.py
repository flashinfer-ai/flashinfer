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

Dense vocabulary head: a full BF16 projection followed by a grouped top-k.

The projection writes every logit. The top-k then avoids a selection over the
whole vocabulary:

1. ``group_maxima``: the largest score of each group of 16 consecutive tokens.
2. ``flashinfer.top_k`` on the group maxima picks the ``KS`` best groups, where
   ``KS`` is ``k`` rounded up to a power of two. Ties prefer the smaller group
   index.
3. ``expand_groups``: sorts the ``16 * KS`` tokens of those groups and keeps
   the first ``k``.

Step 2 cannot lose a top-k token. If a token were in a group that was not
picked, each of the ``KS >= k`` picked groups would hold a token that scores
higher, or that scores the same and has a smaller id, so the token would not be
among the first ``k``.
"""

import importlib.util
from typing import Optional

import torch

from ...topk import TopKTieBreak, top_k
from .api import SUPPORTED_COMPUTE_CAPABILITY, TopKHeadResult

PROJECTIONS = ("auto", "torch", "deep_gemm")


def _project_torch(hidden: torch.Tensor, weight: torch.Tensor, out: torch.Tensor):
    # The cuBLAS GEMM that F.linear(hidden, weight) runs, into a buffer the head
    # owns.
    torch.mm(hidden, weight.t(), out=out)


def _project_deep_gemm(hidden: torch.Tensor, weight: torch.Tensor, out: torch.Tensor):
    import deep_gemm

    deep_gemm.bf16_gemm_nt(hidden, weight, out)


class DenseTopKHead:
    """Ordered top-k of ``hidden @ weight.T`` from a full BF16 projection.

    Built by :func:`flashinfer.gemm.dense_topk_head`. ``projection``
    names the GEMM that ran: ``"deep_gemm"`` (DeepGEMM's ``bf16_gemm_nt``) or
    ``"torch"`` (the cuBLAS GEMM of ``F.linear``).
    """

    def __init__(
        self,
        weight: torch.Tensor,
        k: int,
        max_batch_size: int,
        projection: str = "auto",
    ):
        import triton

        from . import kernels

        device = weight.device
        capability = torch.cuda.get_device_capability(device)
        if capability != SUPPORTED_COMPUTE_CAPABILITY:
            raise RuntimeError(
                "selective_refinement supports SM100 only, "
                f"got compute capability {capability}"
            )
        if projection not in PROJECTIONS:
            raise ValueError(
                f"projection must be one of {PROJECTIONS}, got {projection!r}"
            )
        has_deep_gemm = importlib.util.find_spec("deep_gemm") is not None
        if projection == "deep_gemm" and not has_deep_gemm:
            raise RuntimeError('projection="deep_gemm" needs DeepGEMM installed')
        if projection == "auto":
            projection = "deep_gemm" if has_deep_gemm else "torch"
        vocab, depth = weight.shape
        slots = triton.next_power_of_2(k)
        width = kernels.GROUP_WIDTH
        if vocab < width * slots:
            raise ValueError(
                f"vocabulary of {vocab} rows is too small for k={k}: "
                f"need at least {width * slots}"
            )

        self._triton = triton
        self._kernels = kernels
        self.weight = weight
        self.k = k
        self.max_batch_size = max_batch_size
        self.vocab_size, self.hidden_size = vocab, depth
        self.projection = projection
        self._project = (
            _project_deep_gemm if projection == "deep_gemm" else _project_torch
        )
        self._slots = slots
        self._groups = triton.cdiv(vocab, width)

        def buffer(*shape, dtype=torch.float32):
            return torch.zeros(shape, dtype=dtype, device=device)

        rows = max_batch_size
        self._logits = buffer(rows, vocab, dtype=torch.bfloat16)
        self._maxima = buffer(rows, self._groups)
        self._values = buffer(rows, k)
        self._ids = buffer(rows, k, dtype=torch.int64)
        self._fell_back = buffer(dtype=torch.bool)
        # Compile both kernel variants and build the top_k module now: a first
        # call inside CUDA graph capture must not compile.
        hidden = buffer(rows, depth, dtype=torch.bfloat16)
        self.run(hidden)
        self.run(hidden, buffer(1, vocab).expand(rows, vocab))
        torch.cuda.synchronize(device)

    def run(
        self, hidden: torch.Tensor, penalty: Optional[torch.Tensor] = None
    ) -> TopKHeadResult:
        """Return the ordered top-k scores and token ids of every row.

        Parameters
        ----------
        hidden : torch.Tensor
            ``[max_batch_size, D]`` BF16, contiguous, on the head's device.
        penalty : Optional[torch.Tensor]
            ``[max_batch_size, V]`` FP32 added to the logits, of either sign.

        Returns
        -------
        TopKHeadResult
            ``values`` (FP32, descending) and ``ids`` (int64) are views of
            buffers the head owns and the next call overwrites. Ties are
            ordered by ascending token id. ``fell_back`` is always false: this
            head has no condition under which its result is not valid. Scores
            must not be NaN.
        """
        kn, tr = self._kernels, self._triton
        rows, vocab, k = self.max_batch_size, self.vocab_size, self.k
        if (
            hidden.dtype != torch.bfloat16
            or tuple(hidden.shape) != (rows, self.hidden_size)
            or hidden.device != self.weight.device
            or not hidden.is_contiguous()
        ):
            raise ValueError(
                f"hidden must be a contiguous BF16 [{rows}, {self.hidden_size}] "
                f"tensor on {self.weight.device}"
            )
        has_penalty = penalty is not None
        if has_penalty and (
            penalty.dtype != torch.float32
            or tuple(penalty.shape) != (rows, vocab)
            or penalty.device != self.weight.device
            or penalty.stride(1) != 1
        ):
            raise ValueError(
                f"penalty must be an FP32 [{rows}, {vocab}] tensor "
                f"on {self.weight.device} with contiguous rows"
            )
        pen = penalty if has_penalty else self._maxima
        pen_stride = penalty.stride(0) if has_penalty else 0
        width = kn.GROUP_WIDTH
        self._project(hidden, self.weight, self._logits)
        kn.group_maxima[(rows, tr.cdiv(self._groups, kn.GROUP_BLOCK))](
            self._logits,
            pen,
            pen_stride,
            self._maxima,
            vocab,
            self._groups,
            width,
            kn.GROUP_BLOCK,
            has_penalty,
            num_warps=4,
            enable_fp_fusion=False,
        )
        # Only the set of groups matters here; expand_groups orders the tokens.
        _, groups = top_k(self._maxima, self._slots, tie_break=TopKTieBreak.SMALL)
        kn.expand_groups[(rows,)](
            self._logits,
            pen,
            pen_stride,
            groups,
            self._values,
            self._ids,
            vocab,
            self._groups,
            k,
            self._slots,
            width,
            has_penalty,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return TopKHeadResult(self._values, self._ids, self._fell_back)
