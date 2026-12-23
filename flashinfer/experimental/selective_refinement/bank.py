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

INT8 weight codes and the per-row constants of the score intervals.

Each weight row ``w`` is stored as ``scale * codes`` with one FP32 scale per
row. For a hidden state ``h`` the real dot product satisfies

    |w.h - scale * (codes.h)| <= ||w - scale * codes|| * ||h||

and an FP32 accumulation of ``D`` products deviates from the real dot product
by at most ``gamma * ||x|| * ||h||``. ``row_factor`` folds the quantization
residual and both accumulation terms (screen and rescoring) into one FP32
number per row, rounded up, so that ``row_factor * ||h||`` bounds the distance
between the scaled screen value and the FP32 dot product that the rescoring
kernel rounds to BF16.

The functions here run in PyTorch on any device. ``interval_reference`` and
``hidden_norm_reference`` restate the arithmetic of the Triton kernels for
tests that run without a GPU.
"""

import math
from fractions import Fraction
from typing import NamedTuple, Tuple

import torch

# Largest per-row scale for which the absolute term of the interval covers the
# BF16 storage of the screen output.
SCALE_LIMIT = 2.0**13
_MARGIN = 1.0 + 2.0**-50
_ROWS_PER_CHUNK = 8192

# Relative BF16 rounding error with respect to the stored value, and the
# absolute term that covers BF16 underflow of the screen output.
BF16_RELATIVE = 2.0**-8 / (1.0 - 2.0**-8)
ABSOLUTE_TERM = 2.0**-120


class WeightBank(NamedTuple):
    codes: torch.Tensor  # [V_padded, D] int8, rows at or beyond V are zero
    scale: torch.Tensor  # [V] float32
    row_factor: torch.Tensor  # [V] float32
    vocab_size: int

    @property
    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self[:3])


def accumulation_factor(hidden_size: int) -> float:
    """Upper bound of ``gamma(4 * D)`` for FP32, rounded up in FP64.

    ``gamma(n) = n * u / (1 - n * u)`` with ``u = 2**-24`` bounds the relative
    error of an ``n``-term FP32 dot product. Four times the hidden size leaves
    room for accumulators that do not round every partial sum to nearest.
    """
    terms = 4 * hidden_size
    if terms >= 2**23:
        raise ValueError(f"hidden size {hidden_size} is too large for FP32 intervals")
    return math.nextafter(float(Fraction(terms, 2**24 - terms)), math.inf)


def _outward_norm(squares_sum: torch.Tensor) -> torch.Tensor:
    return squares_sum.sqrt().float() * 1.000001 + 1.0e-30


def build_bank(weight: torch.Tensor, row_multiple: int = 1) -> WeightBank:
    """Quantize ``weight`` ([V, D] BF16) to INT8 codes with one scale per row.

    The code tensor is padded with zero rows to a multiple of ``row_multiple``
    because the screen GEMM needs an aligned row count.
    """
    vocab, hidden = weight.shape
    factor = accumulation_factor(hidden)
    padded = -(-vocab // row_multiple) * row_multiple
    codes = torch.zeros((padded, hidden), dtype=torch.int8, device=weight.device)
    scale = torch.empty(vocab, dtype=torch.float32, device=weight.device)
    row_factor = torch.empty(vocab, dtype=torch.float32, device=weight.device)
    for start in range(0, vocab, _ROWS_PER_CHUNK):
        rows = slice(start, min(start + _ROWS_PER_CHUNK, vocab))
        w = weight[rows].float()
        peak = w.abs().amax(dim=1)
        s = torch.where(peak > 0, peak / 127.0, torch.ones_like(peak))
        q = torch.round(w / s[:, None]).clamp_(-127, 127)
        codes[rows] = q.to(torch.int8)
        scale[rows] = s
        # Norms are taken in FP64 against the real value of scale * codes.
        exact = w.double()
        coded = q.double() * s.double()[:, None]
        weight_norm = _outward_norm(exact.square().sum(dim=1))
        residual_norm = _outward_norm((exact - coded).square().sum(dim=1))
        coded_norm = _outward_norm(coded.square().sum(dim=1))
        bound = (
            residual_norm.double()
            + factor * (coded_norm.double() + weight_norm.double())
        ) * _MARGIN
        rounded = bound.float()
        row_factor[rows] = torch.where(
            rounded.double() < bound,
            torch.nextafter(rounded, torch.full_like(rounded, math.inf)),
            rounded,
        )
    if not bool(torch.isfinite(row_factor).all()):
        raise ValueError("weight contains non-finite values")
    if float(scale.max()) > SCALE_LIMIT:
        raise ValueError(
            f"weight magnitude exceeds the supported range (row scale > {SCALE_LIMIT})"
        )
    return WeightBank(codes, scale, row_factor, vocab)


def hidden_norm_reference(hidden: torch.Tensor) -> torch.Tensor:
    """Outward-rounded L2 norm of each hidden state, as ``kernels.hidden_norm``."""
    return _outward_norm(hidden.double().square().sum(dim=1))


def interval_reference(
    screen: torch.Tensor,
    scale: torch.Tensor,
    row_factor: torch.Tensor,
    hidden_norm: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lower and upper limits of the BF16 scores, as ``kernels.score_intervals``.

    ``screen`` is the BF16 output of the INT8 GEMM with shape [V, M]. The
    returned FP32 tensors hold BF16-representable limits ``lo <= score <= up``
    for the BF16 rounding of any FP32-accumulated ``weight @ hidden.T``.
    """
    center = screen.float() * scale[:, None]
    error = (
        row_factor[:, None] * hidden_norm[None, :] + 1.0e-6 * center.abs()
    ) * 1.00001 + 1.0e-25
    error = error + (BF16_RELATIVE * center.abs() * 1.00001 + ABSOLUTE_TERM)
    lower = (center - error).to(torch.bfloat16).float()
    upper = (center + error).to(torch.bfloat16).float()
    return lower, upper
