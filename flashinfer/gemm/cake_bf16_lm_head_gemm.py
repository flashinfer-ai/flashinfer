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
"""Host module of the generated BF16 lm_head program
(``flashinfer.jit.cake_bf16_lm_head_gemm``): ``mm_bf16`` of a few tokens against a
``(20480, 7168)`` vocabulary weight homed on the two dies of a ``sm_107a`` device.

``logits = a @ b``: ``a`` is the contiguous ``(tokens, 7168)`` BF16 hidden states
and ``b`` the transpose ``W.t()`` of the ``(20480, 7168)`` weight ``W`` that
:func:`localize_weights` homed (rows ``[0, 10240)`` in die 0's memory, the rest
in die 1's). The program is one launch over both dies' halves of ``W``: each
cluster takes its 512-row tiles from its die's claim counters first, and the
output is the same bits wherever a tile runs. It reads no workspace beyond the
claim counters (:func:`flashinfer.cake_locality.launch_counters`).

Routes (all host metadata, no tensor contents, no synchronization):

- ``backend="cake"`` runs the program for ``W`` ``(20480, 7168)`` and 1-16
  tokens (on any ``W`` placement; it is fast only on a homed one). Any other
  call raises ``NotImplementedError`` with the reason.
- ``backend="auto"`` runs it only on a measured cell of
  :data:`_CAKE_LM_HEAD_ROUTES` (a ``W`` homed by :func:`localize_weights`, tokens
  1, 2, 4, 8 or 16, no bias, ``pdl=False``, bfloat16 output) and only where
  :mod:`._cake_sm107a_decode` opens the route; every other call runs
  ``mm_bf16``'s other backends exactly as before. Those read a homed ``W``
  correctly but 1.03-1.06x more slowly than an ordinary one (measured at 17-128
  tokens), so home only a ``W`` whose calls are mostly decode steps.

The first call of the program builds it through FlashInfer's JIT.
"""

from __future__ import annotations

import contextlib
import functools
from typing import Optional

import torch
import tvm_ffi

from .. import cake_locality
from . import _cake_sm107a_decode as gate

TARGET = gate.TARGET
SM_COUNT = gate.SM_COUNT

PROGRAM = "N16_P2_M128_DOMAIN"
#: The homed weight's shape ``(T, K)``.
HOMED_SHAPE = (20480, 7168)
#: Die 0's weight rows of a launch: half of W, a multiple of :data:`UNIT`.
TWIN_M0 = 10240
#: The weight rows of one cluster tile (2 CTA pairs of 128 rows).
UNIT = 512
#: The tokens of one tile.
TILE_N = 16
#: CTA pairs of a cluster.
PAIRS = 2
COUNTER_WORDS = 2
#: The most tokens the program serves (one token tile).
MAX_TOKENS = 16

#: The binding arguments, the grid triple last.
ARGS = (
    "B",
    "C",
    "M",
    "N",
    "K",
    "L",
    "M0",
    "A0",
    "counters0",
    "A1",
    "counters1",
    "sm_table",
    "grid_x",
    "grid_y",
    "grid_z",
)
DIE_CLASSES = ("even", "uneven")

#: ``(target, SM count, weight state, die class, T, K, tokens) -> program``: the
#: cells ``backend="auto"`` routes. Measured on 212-SM devices with the memory at
#: its full clock against the call's previous path and the fastest other
#: implementation of the call (CUDA 13.5).
_CAKE_LM_HEAD_ROUTES: dict[tuple[str, int, str, str, int, int, int], str] = {
    (TARGET, SM_COUNT, "homed", die, *HOMED_SHAPE, tokens): PROGRAM
    for die in DIE_CLASSES
    for tokens in (1, 2, 4, 8, 16)
}
_CELLS = frozenset(key[4:] for key in _CAKE_LM_HEAD_ROUTES)

_PROGRAMS = gate.Programs("cake_bf16_lm_head_gemm", lambda identifier: ARGS)


@functools.cache
def _homed_cut(index: int) -> int:
    """The byte cut of a weight :func:`localize_weights` homes on device ``index``."""
    return TWIN_M0 * HOMED_SHAPE[1] * 2


def weight_homed(b: torch.Tensor, index: int) -> bool:
    """Whether ``b`` (``W.t()``) is a whole :func:`localize_weights` allocation of
    device ``index`` at its cut. Reads an attribute of the storage."""
    record = cake_locality.tensor_homing(b)
    if record is None or record.device_index != index:
        return False
    if (b.shape[1], b.shape[0]) != HOMED_SHAPE:
        return False
    if record.nbytes != b.numel() * b.element_size():
        return False
    return record.cut == _homed_cut(index)


def launch_grid(program: str, M: int, N: int, L: int, M0: int) -> tuple[int, int, int]:
    """The grid of ``program`` on ``L`` problems of ``M`` weight rows (``M0`` of
    them die 0's) and ``N`` tokens: one cluster of :data:`PAIRS` CTA pairs per
    512-row tile of either die's rows and token tile."""
    if program != PROGRAM:
        raise KeyError(program)
    tiles = (-(-M0 // UNIT) + -(-(M - M0) // UNIT)) * -(-N // TILE_N) * L
    return (2 * PAIRS * tiles, 1, 1)


def grid(tokens: int) -> tuple[int, int, int]:
    """The launch grid for ``tokens`` tokens on the homed W."""
    return launch_grid(PROGRAM, HOMED_SHAPE[0], tokens, 1, TWIN_M0)


def _operand_refusal(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor],
    pdl: bool,
    out: torch.Tensor,
) -> Optional[str]:
    if bias is not None:
        return "the program has no bias epilogue"
    if pdl:
        return "the program launches without PDL"
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return f"a and b must be bfloat16, got {a.dtype} and {b.dtype}"
    if a.dim() != 2 or b.dim() != 2:
        return "a and b must be 2-D"
    tokens, k = a.shape
    t = b.shape[1]
    if (t, k) != HOMED_SHAPE or b.shape[0] != k:
        return f"the program serves W of {HOMED_SHAPE}; got ({t}, {k})"
    if a.stride() != (k, 1) or b.stride() != (1, k):
        return "a must be contiguous and b the transpose of a contiguous (T, K) weight"
    if (
        out.dtype != torch.bfloat16
        or out.shape != (tokens, t)
        or out.stride() != (t, 1)
    ):
        return "out must be a contiguous (tokens, T) bfloat16 tensor"
    if out.device != a.device or b.device != a.device:
        return "the operands must be on one device"
    if not gate.aligned(a, b, out):
        return "every operand must start on a 16-byte boundary"
    if gate.overlaps(out, a, b):
        return "out overlaps an input"
    return None


def dispatch(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor],
    pdl: bool,
    out: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    explicit: bool,
) -> bool:
    """Run the call on the generated program and return ``True``; ``auto``
    (``explicit=False``) returns ``False`` for a call it does not route, and an
    explicit call it cannot serve raises ``NotImplementedError``."""
    if not explicit:
        if out_dtype != torch.bfloat16 or a.dim() != 2 or b.dim() != 2:
            return False
        if (b.shape[1], a.shape[1], a.shape[0]) not in _CELLS:
            return False
        if not gate.auto_open(a.device):
            return False
    reason = _operand_refusal(a, b, bias, pdl, out)
    if reason is None and a.shape[0] > MAX_TOKENS:
        reason = f"the program serves 1-{MAX_TOKENS} tokens; got {a.shape[0]}"
    if reason is None:
        reason = gate.device_refusal(a.device)
    index = a.device.index
    if reason is None and not explicit and not weight_homed(b, index):
        return False
    table = None
    if reason is None:
        table = cake_locality.sm_table(index)
        if table is None:
            reason = "the device has no SM table (flashinfer.cake_locality.sm_table)"
    if reason is not None:
        if explicit:
            raise gate.CakeRouteError(f"mm_bf16(backend='cake'): {reason}")
        return False
    tokens, k = a.shape
    if not explicit:
        die = cake_locality.die_class(table.counts)
        key = (TARGET, SM_COUNT, "homed", die, *HOMED_SHAPE, tokens)
        if _CAKE_LM_HEAD_ROUTES.get(key) != PROGRAM:
            return False
    entry = _PROGRAMS.entry(PROGRAM, explicit=explicit)
    if entry is None:
        return False
    weights = b.t().unsqueeze(0)
    gx, gy, gz = grid(tokens)
    with torch.cuda.device(a.device), tvm_ffi.use_torch_stream():
        counters0, counters1 = cake_locality.launch_counters(COUNTER_WORDS, index)
        entry(
            a.unsqueeze(0),
            out.unsqueeze(0),
            HOMED_SHAPE[0],
            tokens,
            k,
            1,
            TWIN_M0,
            weights[:, :TWIN_M0],
            counters0,
            weights[:, TWIN_M0:],
            counters1,
            table.entries,
            gx,
            gy,
            gz,
        )
    return True


def localize_weights(w: torch.Tensor) -> torch.Tensor:
    """A copy of the lm_head weight ``w`` homed on the two dies of a 212-SM sm_107a
    device: rows ``[0, 10240)`` in die 0's memory, the rest in die 1's, in one
    virtual address range.

    ``w`` is the contiguous ``(20480, 7168)`` bfloat16 weight or its transpose
    ``w.t()`` (the ``b`` operand of :func:`flashinfer.mm_bf16`); the copy is
    returned in the same orientation. Passing it as ``b`` makes
    ``backend="auto"`` run the program at 1, 2, 4, 8 and 16 tokens.

    Homing pays off only for those calls. Every other call on the returned
    weight (17 or more tokens, a bias, ``pdl=True``, another output dtype, an
    explicit stock backend) runs the API's other backends on the homed memory,
    measured 1.03-1.06x slower than on an ordinary weight at 17-128 tokens.

    Returns ``w`` itself, unhomed, when the call is under CUDA graph capture, when
    ``w`` is not that weight (or its transpose) on a 212-SM sm_107a device with a
    CUDA 13.5+ toolkit, when the device has no SM table, when its memory does not
    run at its full clock, or when ``w`` is a tensor subclass with its own
    ``__torch_dispatch__``. The checks that need no device work come first. Call
    it once at load time, outside CUDA graph capture; keep the returned tensor
    alive as long as a graph that reads it. An ``nn.Parameter`` comes back as a
    parameter of the same class with the same ``requires_grad`` and a shallow
    copy of its ``__dict__``.
    """
    if not isinstance(w, torch.Tensor) or w.device.type != "cuda" or w.dim() != 2:
        raise ValueError("w must be a 2-D CUDA tensor")
    transposed = not w.is_contiguous() and w.t().is_contiguous()
    rows = w.t() if transposed else w
    if not rows.is_contiguous():
        raise ValueError("w must be a contiguous (T, K) weight or its transpose")
    if rows.dtype != torch.bfloat16 or tuple(rows.shape) != HOMED_SHAPE:
        return w
    if type(w).__torch_dispatch__ is not torch.Tensor.__torch_dispatch__:
        return w
    index = (
        w.device.index if w.device.index is not None else torch.cuda.current_device()
    )
    if torch.cuda.is_current_stream_capturing():
        return w
    if gate.device_refusal(torch.device("cuda", index)) is not None:
        return w
    if cake_locality.sm_table(index) is None:
        return w
    if not cake_locality.memory_at_full_clock(index):
        return w
    cut = _homed_cut(index)
    if cut % cake_locality.granularity(index):
        return w
    homed = cake_locality.split_empty(tuple(rows.shape), rows.dtype, cut, index)
    with torch.no_grad():
        homed.copy_(rows)
    with contextlib.suppress(Exception):
        cake_locality.reserve_launch_counters(COUNTER_WORDS, index)
    result = homed.t() if transposed else homed
    if isinstance(w, torch.nn.Parameter):
        parameter = torch.Tensor._make_subclass(type(w), result, w.requires_grad)
        parameter.__dict__.update(w.__dict__)
        return parameter
    return result
