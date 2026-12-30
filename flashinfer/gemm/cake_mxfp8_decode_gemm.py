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
"""Host module of the generated MXFP8 decode GEMM programs
(``flashinfer.jit.cake_mxfp8_decode_gemm``): ``mm_mxfp8`` with ``float16`` output on
``sm_107a``.

``C = fp16((A SFA) (B SFB)^T)``: ``a`` is the ``(M, K)`` E4M3 tokens, ``b`` the
``(K, N)`` column-major E4M3 weight (``w.t()`` of a contiguous ``(N, K)`` ``w``),
``a_descale`` / ``b_descale`` the 1-D UE8M0 scales in FlashInfer's 128x4 swizzled
layout, which is the programs' 512-byte scale atom. A program is a CTA-pair
decode schedule of one token tile, K split and ring depth; it reads no workspace.

Routes (all host metadata, no tensor contents, no synchronization):

- ``backend="cake"`` (:func:`dispatch` with ``explicit=True``) runs the program of
  the call's class (:data:`CLASSES`): ``(N, K)`` ``(7168, 7168)`` or
  ``(2048, 7168)``, ``M`` up to its class's bound. Any other call raises
  ``NotImplementedError`` with the reason; it never falls back.
- ``backend="auto"`` runs a program only on a measured cell of
  :data:`_CAKE_MXFP8_DECODE_ROUTES` (``out_dtype=torch.float16``; the exact ``M``
  values listed), and only where :mod:`._cake_sm107a_decode` opens the route
  (212-SM ``sm_107a`` device, CUDA 13.5 toolkit, memory at its full clock, no
  autotuning context, ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES`` unset). Every
  other call runs ``mm_mxfp8``'s other backends exactly as before.

Die-homed weights: this module only detects a weight that the caller homed on
the two dies of the device exactly as ``mm_mxfp8``'s docstring describes: one
:func:`flashinfer.cake_locality.split_empty` allocation of the ``(7168, 7168)``
weight, cut at :data:`HOMED_CUT` bytes, on the call's device
(:func:`weight_homed`). On that weight ``auto`` runs the locality-domain twin
programs at ``M`` 1-64 (one launch over both dies' shards of the weight, each
cluster taking its work from its die's claim counters first; the output is the
same bits as the whole program's) and the whole program at ``M`` 72-128, and
``backend="cake"`` runs the twin of the call's class where one exists. Every
other call on the homed weight keeps the API's other backends, which read it
correctly at 0.97-1.05x of their time on an ordinary weight (CUTLASS, the
untuned ``auto`` choice: 0.82-1.16x by shape and device; measured). A weight
homed by any other placement, and every ordinary weight, runs the whole
programs: no cell needs a homed weight.

The first call of a program builds it through FlashInfer's JIT.
"""

from __future__ import annotations

from typing import Optional

import torch
import tvm_ffi

from .. import cake_locality
from . import _cake_sm107a_decode as gate

TARGET = gate.TARGET
SM_COUNT = gate.SM_COUNT

#: Program identifier (``flashinfer.jit.cake_mxfp8_decode_gemm``) ->
#: ``(tile_t, splits)``: the token tile and the K split of its grid.
GEOMETRY: dict[str, tuple[int, int]] = {
    "T16_K3_S17": (16, 3),
    "T16_K4_S17": (16, 4),
    "T64_K3_S14": (64, 3),
    "T64_K4_S14": (64, 4),
    "T128_K3_S11": (128, 3),
    "T16_K3_S17_DOMAIN": (16, 3),
    "T64_K3_S14_DOMAIN": (64, 3),
}
#: The whole program each twin is the locality-domain form of.
TWIN_OF: dict[str, str] = {
    "T16_K3_S17_DOMAIN": "T16_K3_S17",
    "T64_K3_S14_DOMAIN": "T64_K3_S14",
}
#: The homed weight's shape: ``(N, K)``.
HOMED_SHAPE = (7168, 7168)
#: The byte cut of the measured placement: rows ``[0, 3510)`` and 1024 bytes of row
#: 3510 in die 0's memory (12 granules of 2 MiB), the rest in die 1's.
HOMED_CUT = 25165824
#: Die 0's weight rows of a twin launch (the even 256-row split of N 7168).
TWIN_N0 = 3584
#: The claim counter words of a twin launch per die.
COUNTER_WORDS = 2

#: The binding arguments of a program, the grid triple last.
WHOLE_ARGS = (
    "A",
    "B",
    "SFA",
    "SFB",
    "C",
    "M",
    "N",
    "K",
    "grid_x",
    "grid_y",
    "grid_z",
)


#: The binding arguments of a twin program, the grid triple last.
TWIN_ARGS = (
    "A",
    "SFA",
    "C",
    "M",
    "N",
    "K",
    "N0",
    "B0",
    "SFB0",
    "counters0",
    "B1",
    "SFB1",
    "counters1",
    "sm_table",
    "grid_x",
    "grid_y",
    "grid_z",
)
DIE_CLASSES = ("even", "uneven")


def _rows(n: int, k: int, ms: tuple[int, ...], program: str) -> dict:
    return {(TARGET, SM_COUNT, "plain", "any", n, k, m): program for m in ms}


def _homed(ms: tuple[int, ...], program: str, dies=DIE_CLASSES) -> dict:
    return {
        (TARGET, SM_COUNT, "homed", die, *HOMED_SHAPE, m): program
        for die in dies
        for m in ms
    }


#: ``(target, SM count, weight state, die class, N, K, M) -> program``: the cells
#: ``backend="auto"`` routes. Measured on 212-SM devices with the memory at its
#: full clock against the call's previous path and the fastest other
#: implementation of the call (CUDA 13.5).
_CAKE_MXFP8_DECODE_ROUTES: dict[tuple[str, int, str, str, int, int, int], str] = {
    **_rows(7168, 7168, (1, 2, 4, 8, 16), "T16_K3_S17"),
    **_rows(7168, 7168, (24, 32, 48, 64), "T64_K3_S14"),
    **_rows(7168, 7168, (72, 96, 112, 127, 128), "T128_K3_S11"),
    **_rows(2048, 7168, (16,), "T16_K4_S17"),
    **_rows(2048, 7168, (24, 32, 48, 64), "T64_K4_S14"),
    **_rows(2048, 7168, (96, 128, 192, 256), "T128_K3_S11"),
    # A weight homed as mm_mxfp8's docstring describes (weight_homed).
    **_homed((1, 2, 4, 8, 16), "T16_K3_S17_DOMAIN"),
    **_homed((24, 32, 48, 64), "T64_K3_S14_DOMAIN"),
    **_homed((72, 96, 112, 127, 128), "T128_K3_S11"),
}

#: ``(N, K, M)`` of every cell: a call off this set leaves the ``auto`` route
#: after one set lookup.
_CELLS = frozenset((n, k, m) for (*_, n, k, m) in _CAKE_MXFP8_DECODE_ROUTES)
#: ``M`` of every cell: most calls off the cells leave after one shape read.
_CELL_M = frozenset(m for (_, _, m) in _CELLS)
#: ``(M, N)`` of every cell: ``mm_mxfp8`` calls the ``auto`` route only for a
#: float16 output of one of these shapes (one shape read, no call).
CELL_OUTPUTS = frozenset((m, n) for (n, _, m) in _CELLS)

#: ``(N, K) -> ((largest M, program), ...)``: the classes explicit
#: ``backend="cake"`` serves, the first class whose bound covers ``M``.
CLASSES: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (7168, 7168): ((16, "T16_K3_S17"), (64, "T64_K3_S14"), (256, "T128_K3_S11")),
    (2048, 7168): ((16, "T16_K4_S17"), (64, "T64_K4_S14"), (256, "T128_K3_S11")),
}

_PROGRAMS = gate.Programs(
    "cake_mxfp8_decode_gemm",
    lambda identifier: TWIN_ARGS if identifier in TWIN_OF else WHOLE_ARGS,
)


def weight_homed(b: torch.Tensor, index: Optional[int] = None) -> bool:
    """Whether the weight operand ``b`` (``(K, N)``, the transpose of ``w``) is a
    whole :func:`flashinfer.cake_locality.split_empty` allocation of device
    ``index`` (default: ``b``'s device) cut at :data:`HOMED_CUT`: its homing
    record starts at ``b`` and covers exactly its bytes. Reads an attribute of the
    storage; no device work."""
    record = cake_locality.tensor_homing(b)
    if record is None or record.cut != HOMED_CUT:
        return False
    if record.device_index != (b.device.index if index is None else index):
        return False
    if tuple(b.shape[::-1]) != HOMED_SHAPE:
        return False
    return record.nbytes == b.numel() * b.element_size()


def launch_grid(program: str, M: int, N: int) -> tuple[int, int, int]:
    """The grid of ``program`` on an ``(M, N)`` output: one cluster of ``splits``
    CTA pairs per 256 weight rows and token tile (a twin's, one dimension)."""
    tile_t, splits = GEOMETRY[program]
    if program in TWIN_OF:
        return (2 * splits, N // 256 * -(-M // tile_t), 1)
    return (2 * splits, N // 256, -(-M // tile_t))


def _class_program(n: int, k: int, m: int) -> Optional[str]:
    for bound, program in CLASSES.get((n, k), ()):
        if m <= bound:
            return program
    return None


def _operand_refusal(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: torch.Tensor,
    use_8x4_sf_layout: bool,
) -> Optional[str]:
    """Why the operands are not the programs' layout, or ``None``."""
    if use_8x4_sf_layout:
        return "the programs read the 128x4 scale layout, not 8x4"
    e4m3 = torch.float8_e4m3fn
    if a.dtype != e4m3 or b.dtype != e4m3:
        return f"a and b must be float8_e4m3fn, got {a.dtype} and {b.dtype}"
    if a.dim() != 2 or b.dim() != 2:
        return "a and b must be 2-D"
    m, k = a.shape
    n = b.shape[1]
    if b.shape[0] != k or a.stride() != (k, 1) or b.stride() != (1, k):
        return "a must be a contiguous (M, K) tensor and b the transpose of a contiguous (N, K) weight"
    scale_dtypes = (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))
    for name, sf, rows in (
        ("a_descale", a_descale, -(-m // 128) * 128),
        ("b_descale", b_descale, n),
    ):
        if sf.dtype not in scale_dtypes or sf.dim() != 1 or not sf.is_contiguous():
            return f"{name} must be the 1-D swizzled 128x4 UE8M0 scales"
        if sf.numel() != rows * (k // 32):
            return f"{name} holds {sf.numel()} scales; the 128x4 layout of {rows} rows holds {rows * (k // 32)}"
    if out.dtype != torch.float16 or out.shape != (m, n) or out.stride() != (n, 1):
        return "out must be a contiguous (M, N) float16 tensor"
    if out.device != a.device or b.device != a.device:
        return "the operands must be on one device"
    if not gate.aligned(a, b, a_descale, b_descale, out):
        return "every operand must start on a 16-byte boundary"
    if gate.overlaps(out, a, b, a_descale, b_descale):
        return "out overlaps an input"
    return None


def _launch(
    program: str,
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: torch.Tensor,
    entry,
) -> None:
    m, k = a.shape
    n = b.shape[1]
    sfa = (
        a_descale.view(torch.uint8)
        .view(torch.uint16)
        .view(1, -(-m // 128), k // 128, 256)
    )
    sfb = (
        b_descale.view(torch.uint8).view(torch.uint16).view(1, n // 128, k // 128, 256)
    )
    with torch.cuda.device(a.device), tvm_ffi.use_torch_stream():
        entry(
            a.view(torch.uint8).unsqueeze(0),
            b.t().view(torch.uint8).unsqueeze(0),
            sfa,
            sfb,
            out.unsqueeze(0),
            m,
            n,
            k,
            *launch_grid(program, m, n),
        )


def _launch_twin(
    program: str,
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: torch.Tensor,
    entry,
    table,
) -> None:
    m, k = a.shape
    n = b.shape[1]
    weights = b.t().view(torch.uint8).unsqueeze(0)
    sfa = (
        a_descale.view(torch.uint8)
        .view(torch.uint16)
        .view(1, -(-m // 128), k // 128, 256)
    )
    sfb = (
        b_descale.view(torch.uint8).view(torch.uint16).view(1, n // 128, k // 128, 256)
    )
    n0 = TWIN_N0
    index = a.device.index
    with torch.cuda.device(a.device), tvm_ffi.use_torch_stream():
        counters0, counters1 = cake_locality.launch_counters(COUNTER_WORDS, index)
        entry(
            a.view(torch.uint8).unsqueeze(0),
            sfa,
            out.unsqueeze(0),
            m,
            n,
            k,
            n0,
            weights[:, :n0],
            sfb[:, : n0 // 128],
            counters0,
            weights[:, n0:],
            sfb[:, n0 // 128 :],
            counters1,
            table.entries,
            *launch_grid(program, m, n),
        )


def _homed_route(n: int, k: int, m: int, index: int) -> Optional[str]:
    """The ``auto`` program of a homed weight's cell. When every die class lists
    the same program (every current cell), that program, with no device query.
    Otherwise the program of the device's die class, read from its SM table, or
    ``None`` when the device has no SM table."""
    listed = [
        _CAKE_MXFP8_DECODE_ROUTES.get((TARGET, SM_COUNT, "homed", die, n, k, m))
        for die in DIE_CLASSES
    ]
    if all(p == listed[0] for p in listed):
        return listed[0]
    table = cake_locality.sm_table(index)
    if table is None:
        return None
    die = cake_locality.die_class(table.counts)
    return _CAKE_MXFP8_DECODE_ROUTES.get((TARGET, SM_COUNT, "homed", die, n, k, m))


def _homed_program(program: str, index: int):
    """``(program, SM table)`` for a homed weight: the twin with the device's SM
    table, or its whole program when the twin cannot run (no SM table)."""
    if program not in TWIN_OF:
        return program, None
    table = cake_locality.sm_table(index)
    if table is None:
        return TWIN_OF[program], None
    return program, table


def dispatch(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: torch.Tensor,
    out_dtype: torch.dtype,
    use_8x4_sf_layout: bool,
    *,
    explicit: bool,
) -> bool:
    """Run the call on a generated program and return ``True``; ``auto``
    (``explicit=False``) returns ``False`` for a call it does not route, and an
    explicit call it cannot serve raises ``NotImplementedError``."""
    if not explicit:
        # The cheapest rejects first: a call off the cells costs a dtype compare,
        # one or two shape reads and a set lookup.
        if out_dtype != torch.float16:
            return False
        sa = a.shape
        if len(sa) != 2 or sa[0] not in _CELL_M:
            return False
        sb = b.shape
        if len(sb) != 2 or (sb[1], sa[1], sa[0]) not in _CELLS:
            return False
        # The route of the weight's state from host values: a table lookup, and
        # the SM table only for a cell whose die classes list different programs
        # (none does now). The environment and the operands' devices are checked
        # below.
        if weight_homed(b):
            program = _homed_route(sb[1], sa[1], sa[0], b.device.index)
        else:
            program = _CAKE_MXFP8_DECODE_ROUTES.get(
                (TARGET, SM_COUNT, "plain", "any", sb[1], sa[1], sa[0])
            )
        if program is None or not gate.auto_open(a.device):
            return False
    reason = (
        None
        if out_dtype == torch.float16
        else f"the programs write float16 output, not {out_dtype}"
    )
    if reason is None:
        reason = _operand_refusal(a, b, a_descale, b_descale, out, use_8x4_sf_layout)
    if reason is None:
        reason = gate.device_refusal(a.device)
    if reason is not None:
        if explicit:
            raise gate.CakeRouteError(f"mm_mxfp8(backend='cake'): {reason}")
        return False
    m, k = a.shape
    n = b.shape[1]
    index = a.device.index
    if explicit:
        program = _class_program(n, k, m)
        if program is None:
            raise gate.CakeRouteError(
                f"mm_mxfp8(backend='cake') serves (N, K) in {sorted(CLASSES)} up to "
                f"the class bounds; got M={m}, N={n}, K={k}"
            )
        twin = next((t for t, w in TWIN_OF.items() if w == program), None)
        if twin is not None and weight_homed(b, index):
            program = twin
    program, table = _homed_program(program, index)
    entry = _PROGRAMS.entry(program, explicit=explicit, device_index=index)
    if entry is None:
        return False
    if table is not None:
        _launch_twin(program, a, b, a_descale, b_descale, out, entry, table)
    else:
        _launch(program, a, b, a_descale, b_descale, out, entry)
    return True
