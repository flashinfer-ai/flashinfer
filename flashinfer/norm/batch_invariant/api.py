# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Input contract of batch-invariant RMSNorm, the cuDNN Frontend's ``batch_invariant_rmsnorm`` class.

The class serves RMSNorm forward graphs that select the ``BATCH_INVARIANT`` numerical note on SM100 / SM103 / SM107
(``nvidia-cudnn-frontend >= 1.34``). A row's output depends only on the row, the weight, epsilon, the hidden size and
the dtypes: FP32 arithmetic with round-to-nearest-even and no flush to zero, with the sum of squares in an order fixed
by the hidden size and the input dtype. ``cudnn_rmsnorm.class_name`` names the class of a row
(``rmsnorm.bi.v1[bf16,H=4096,V=8,L=128]``).

The layouts the class serves are rows at one row stride (2-D rows, slices of wider rows, and ``[tokens, heads,
hidden]`` views whose heads continue the token), into an ``out`` that does not overlap ``input``. A ``[tokens, heads,
hidden]`` view whose rows are not at one stride, such as the query heads of a fused QKV projection, raises
:class:`~flashinfer.batch_invariant.BatchInvariantUnsupportedError`, and so does an operand with the negative bit
set (a lazy negative view); the engine refuses an overlapping ``out``.
The class launches without programmatic dependent launch: ``enable_pdl`` is accepted and has no effect.
"""

from __future__ import annotations

from typing import Optional

import torch

from ...batch_invariant.support import _check_device_arch as check_device, unsupported

#: The class, as the registry and the errors name it.
CLASS = "rmsnorm"
#: The compute capabilities the cuDNN Frontend engine serves.
ARCHS = ((10, 0), (10, 3), (10, 7))
#: The input, weight and output dtypes the class takes, by the names the frontend gives them.
DTYPES = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def require_auto(backend: str) -> None:
    if backend != "auto":
        raise unsupported(
            CLASS,
            f"backend={backend!r} together with batch_invariant=True",
            'backend="auto": the batch-invariant class selects its own kernel',
        )


def check_operands(
    input: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> None:
    """Raise for the operands the class does not take; the engine checks their layouts and alignment at the call."""
    check_device(input.device, CLASS, ARCHS)
    if input.dim() not in (2, 3):
        raise unsupported(CLASS, f"a {input.dim()}-D input", "inputs of rank 2 or 3")
    dtypes = " or ".join(map(str, DTYPES))
    for name, t in (("input", input), ("weight", weight), ("out", out)):
        if t.dtype not in DTYPES:
            raise unsupported(CLASS, f"{name} dtype {t.dtype}", dtypes)
    hidden = input.shape[-1]
    if hidden <= 0:
        raise unsupported(CLASS, f"hidden size {hidden}", "a positive hidden size")
    if (
        weight.device != input.device
        or weight.shape != (hidden,)
        or not weight.is_contiguous()
    ):
        raise unsupported(
            CLASS,
            f"a weight of shape {tuple(weight.shape)} and strides {weight.stride()} on {weight.device}",
            f"a contiguous ({hidden},) tensor on {input.device}",
        )
    if out.device != input.device or out.shape != input.shape:
        raise unsupported(
            CLASS,
            f"out of shape {tuple(out.shape)} on {out.device}",
            f"a tensor of the input's shape {tuple(input.shape)} on {input.device}",
        )
    for name, t in (("input", input), ("out", out)):
        tokens, heads = t.shape[0], t.shape[1]
        if (
            t.dim() == 3
            and tokens > 1
            and heads > 1
            and t.stride(0) != heads * t.stride(1)
        ):
            raise unsupported(
                CLASS,
                f"{name} of shape {tuple(t.shape)} and strides {t.stride()}, whose rows are not at one stride",
                "rows at one stride: 2-D rows, or (tokens, heads, hidden) views whose heads continue each token",
            )


def rmsnorm_batch_invariant(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
    backend: str = "auto",
) -> torch.Tensor:
    """``out = input / RMS(input) * weight`` with the cuDNN batch-invariant plan, for ``input`` of shape
    ``(rows, hidden)`` or ``(tokens, heads, hidden)``.

    The rows may be slices of wider rows (any row stride of whole granules). ``out`` has the shape of ``input`` and any
    of the three dtypes. What the class does not serve (module docstring) raises
    :class:`~flashinfer.batch_invariant.BatchInvariantUnsupportedError`."""
    require_auto(backend)
    if out is None:
        out = torch.empty_like(input)
    from .cudnn_rmsnorm import rmsnorm

    rmsnorm(input, weight, eps, out)
    return out
