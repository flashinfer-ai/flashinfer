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

The first call of a program builds it through FlashInfer's JIT.
"""

from __future__ import annotations

from typing import Optional

import torch
import tvm_ffi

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
}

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


def _rows(n: int, k: int, ms: tuple[int, ...], program: str) -> dict:
    return {(TARGET, SM_COUNT, "plain", "any", n, k, m): program for m in ms}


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
}

#: ``(N, K, M)`` of every cell: a call off this set leaves the ``auto`` route
#: after one set lookup.
_CELLS = frozenset((n, k, m) for (*_, n, k, m) in _CAKE_MXFP8_DECODE_ROUTES)

#: ``(N, K) -> ((largest M, program), ...)``: the classes explicit
#: ``backend="cake"`` serves, the first class whose bound covers ``M``.
CLASSES: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (7168, 7168): ((16, "T16_K3_S17"), (64, "T64_K3_S14"), (256, "T128_K3_S11")),
    (2048, 7168): ((16, "T16_K4_S17"), (64, "T64_K4_S14"), (256, "T128_K3_S11")),
}

_PROGRAMS = gate.Programs("cake_mxfp8_decode_gemm", lambda identifier: WHOLE_ARGS)


def launch_grid(program: str, M: int, N: int) -> tuple[int, int, int]:
    """The grid of ``program`` on an ``(M, N)`` output: one cluster of ``splits``
    CTA pairs per 256 weight rows and token tile."""
    tile_t, splits = GEOMETRY[program]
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
        if out_dtype != torch.float16 or a.dim() != 2 or b.dim() != 2:
            return False
        if (b.shape[1], a.shape[1], a.shape[0]) not in _CELLS:
            return False
        if not gate.auto_open(a.device):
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
    if explicit:
        program = _class_program(n, k, m)
        if program is None:
            raise gate.CakeRouteError(
                f"mm_mxfp8(backend='cake') serves (N, K) in {sorted(CLASSES)} up to "
                f"the class bounds; got M={m}, N={n}, K={k}"
            )
    else:
        program = _CAKE_MXFP8_DECODE_ROUTES.get(
            (TARGET, SM_COUNT, "plain", "any", n, k, m)
        )
        if program is None:
            return False
    entry = _PROGRAMS.entry(program, explicit=explicit)
    if entry is None:
        return False
    _launch(program, a, b, a_descale, b_descale, out, entry)
    return True
