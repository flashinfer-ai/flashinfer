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

Argument checks of ``flashinfer.sampling.softcap_sampling_from_logits``, run by its
``@backend_requirement`` common check (which also gates the compute capability). The API
serves exactly what the CuTe-DSL kernels serve and raises on anything else; there is no
fallback.
"""

import functools
from typing import Optional, Tuple, Union

import torch

from .constants import MAX_ROWS, MAX_SEED, MAX_SOFTCAP, MIN_SOFTCAP, VOCAB_SIZE

Outputs = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@functools.cache
def _cute_dsl_available() -> bool:
    from ..availability import is_cute_dsl_available

    return is_cute_dsl_available()


def _overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether the memory of two contiguous tensors intersects."""
    a0, b0 = a.data_ptr(), b.data_ptr()
    return (
        a.numel() > 0
        and b.numel() > 0
        and a0 < b0 + b.numel() * b.element_size()
        and b0 < a0 + a.numel() * a.element_size()
    )


def check_softcap_sampling_from_logits(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    seed: Union[int, torch.Tensor],
    softcap: float,
    out: Optional[Outputs] = None,
) -> bool:
    """Raise ``ValueError`` on arguments the kernels do not accept (``RuntimeError`` without
    nvidia-cutlass-dsl); return ``True``."""
    if (
        not isinstance(logits, torch.Tensor)
        or not logits.is_cuda
        or logits.dtype != torch.bfloat16
        or logits.dim() != 2
    ):
        raise ValueError("logits must be a 2-D bfloat16 CUDA tensor")
    rows, vocab = logits.shape
    if vocab != VOCAB_SIZE:
        raise ValueError(f"logits must have {VOCAB_SIZE} columns, got {vocab}")
    if rows > MAX_ROWS:
        raise ValueError(f"logits must have at most {MAX_ROWS} rows, got {rows}")
    if not logits.is_contiguous() or logits.data_ptr() % 16:
        raise ValueError("logits must be contiguous and 16-byte aligned")
    if (
        not isinstance(temperature, torch.Tensor)
        or temperature.device != logits.device
        or temperature.dtype != torch.float32
        or temperature.dim() != 1
        or not temperature.is_contiguous()
    ):
        raise ValueError(
            "temperature must be a contiguous 1-D float32 tensor on the logits' device"
        )
    groups = temperature.numel()
    if groups == 0 or rows % groups:
        raise ValueError(
            f"temperature.numel() ({groups}) must divide the number of rows ({rows})"
        )
    if isinstance(seed, torch.Tensor):
        if (
            seed.device != logits.device
            or seed.dtype != torch.int64
            or seed.dim() != 1
            or seed.numel() < 1
            or not seed.is_contiguous()
        ):
            raise ValueError(
                "a tensor seed must be a contiguous 1-D int64 tensor with at least one "
                "element on the logits' device"
            )
    elif (
        isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < MAX_SEED
    ):
        raise ValueError(
            f"seed must be an int in [0, 2**32) or an int64 tensor, got {seed!r}"
        )
    if not MIN_SOFTCAP <= float(softcap) <= MAX_SOFTCAP:
        raise ValueError(f"softcap must be in [2**-16, {MAX_SOFTCAP}], got {softcap}")
    if out is not None:
        if not isinstance(out, (tuple, list)) or len(out) != 4:
            raise ValueError("out must be a tuple (argmax, sample, entropy, probs)")
        expect = (
            ("argmax", torch.int64, (rows,)),
            ("sample", torch.int64, (rows,)),
            ("entropy", torch.float32, (rows,)),
            ("probs", torch.bfloat16, (rows, vocab)),
        )
        for t, (name, dtype, shape) in zip(out, expect, strict=True):
            if (
                not isinstance(t, torch.Tensor)
                or t.device != logits.device
                or t.dtype != dtype
                or tuple(t.shape) != shape
                or not t.is_contiguous()
            ):
                raise ValueError(
                    f"out {name} must be a contiguous {dtype} tensor of shape {shape} on "
                    "the logits' device"
                )
        if out[3].data_ptr() % 16:
            raise ValueError("out probs must be 16-byte aligned")
        # The kernels read the inputs while they write the outputs, in no fixed order.
        named = [("logits", logits), ("temperature", temperature)]
        if isinstance(seed, torch.Tensor):
            named.append(("seed", seed))
        for t, (name, _, _) in zip(out, expect, strict=True):
            for other, u in named:
                if _overlap(t, u):
                    raise ValueError(f"out {name} must not overlap {other}")
            named.append((name, t))
    if not _cute_dsl_available():
        raise RuntimeError("softcap_sampling_from_logits requires nvidia-cutlass-dsl")
    return True
