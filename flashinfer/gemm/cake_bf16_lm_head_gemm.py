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
``(20480, 7168)`` vocabulary weight that the caller homed on the two dies of a
``sm_107a`` device.

``logits = a @ b``: ``a`` is the contiguous ``(tokens, 7168)`` BF16 hidden states
and ``b`` the transpose ``W.t()`` of the ``(20480, 7168)`` weight ``W``. The
program is one launch over both dies' halves of ``W`` (rows ``[0, 10240)`` and
``[10240, 20480)``): each cluster takes its 512-row tiles from its die's claim
counters first, and the output is the same bits wherever a tile runs. It reads
no workspace beyond the claim counters
(:func:`flashinfer.cake_locality.launch_counters`).

The program is only for a caller that homed ``W`` exactly as ``mm_bf16``'s
docstring describes: one :func:`flashinfer.cake_locality.split_empty`
allocation of ``W``, cut at :data:`HOMED_CUT` bytes, on the call's device. This
module only detects that placement (:func:`weight_homed`); it never homes a
weight.

Routes (all host metadata, no tensor contents, no synchronization):

- ``backend="cake"`` runs the program on a homed ``W`` at 1-16 tokens. Any
  other call raises ``NotImplementedError`` with the reason; on a ``W`` that is
  not homed the error names the homing requirement (a caller that did not home
  ``W`` must not pass ``backend="cake"``).
- ``backend="auto"`` runs it only on a measured cell of
  :data:`_CAKE_LM_HEAD_ROUTES` (a homed ``W``, tokens 1, 2, 4, 8 or 16, no
  bias, ``pdl=False``, bfloat16 output) and only where
  :mod:`._cake_sm107a_decode` opens the route; every other call, and every call
  on a ``W`` that is not homed, runs ``mm_bf16``'s other backends exactly as
  before. Those read a homed ``W`` correctly but more slowly than an ordinary
  one: measured 1.39-1.65x the time at 17-64 tokens for cuDNN (the default),
  untuned ``auto``, cuBLASLt and ``torch.mm``, 1.03-1.05x for autotuned ``auto``
  at 17-32 tokens (up to 1.59x at 64 tokens on one of four devices) and
  1.01-1.11x at 128 tokens. A call at 1-16 tokens that does not take the route
  (a bias, ``pdl=True``, the kill switch) pays it too: autotuned ``auto`` is
  1.44-1.48x at 1 token and 1.02-1.06x at 16 tokens.

The first call of the program builds it through FlashInfer's JIT.
"""

from __future__ import annotations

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
#: The byte cut of the measured placement: rows ``[0, 10240)`` in die 0's memory
#: (70 granules of 2 MiB), the rest in die 1's.
HOMED_CUT = TWIN_M0 * HOMED_SHAPE[1] * 2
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
#: Token counts of every cell: most calls off the cells leave after one shape read.
_CELL_TOKENS = frozenset(tokens for (_, _, tokens) in _CELLS)
#: ``(tokens, T)`` of every cell: ``mm_bf16`` calls the ``auto`` route only for an
#: output of one of these shapes and a homed ``b`` (no call before then).
CELL_OUTPUTS = frozenset((tokens, t) for (t, _, tokens) in _CELLS)

_PROGRAMS = gate.Programs("cake_bf16_lm_head_gemm", lambda identifier: ARGS)


def weight_homed(b: torch.Tensor, index: Optional[int] = None) -> bool:
    """Whether ``b`` (``W.t()``) is a whole
    :func:`flashinfer.cake_locality.split_empty` allocation of device ``index``
    (default: ``b``'s device) cut at :data:`HOMED_CUT`: its homing record starts
    at ``b`` and covers exactly its bytes. Reads an attribute of the storage; no
    device work."""
    record = cake_locality.tensor_homing(b)
    if record is None or record.cut != HOMED_CUT:
        return False
    if record.device_index != (b.device.index if index is None else index):
        return False
    if tuple(b.shape[::-1]) != HOMED_SHAPE:
        return False
    return record.nbytes == b.numel() * b.element_size()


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
        # The cheapest rejects first: a call off the cells or on a W that is not
        # homed costs a few compares, one shape read and a storage attribute read.
        if out_dtype != torch.bfloat16 or bias is not None or pdl:
            return False
        sa = a.shape
        if len(sa) != 2 or sa[0] not in _CELL_TOKENS:
            return False
        if not weight_homed(b):  # the operands' devices are checked below
            return False
        if not gate.auto_open(a.device):
            return False
    reason = _operand_refusal(a, b, bias, pdl, out)
    if reason is None and a.shape[0] > MAX_TOKENS:
        reason = f"the program serves 1-{MAX_TOKENS} tokens; got {a.shape[0]}"
    if reason is None:
        reason = gate.device_refusal(a.device)
    index = a.device.index
    if reason is None and not weight_homed(b, index):
        reason = (
            "the program runs only on a W homed on the two dies of the device as "
            "the 'cake' notes of mm_bf16's docstring describe (one "
            "flashinfer.cake_locality.split_empty allocation of the "
            f"{HOMED_SHAPE} W cut at {HOMED_CUT} bytes, on this device); this W "
            "is not homed that way. A caller that did not home W must not pass "
            "backend='cake': backend='auto' keeps mm_bf16's other backends"
        )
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
    entry = _PROGRAMS.entry(PROGRAM, explicit=explicit, device_index=index)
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
