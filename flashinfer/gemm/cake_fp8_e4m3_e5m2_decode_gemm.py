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
"""Host module of the generated FP8 decode GEMM programs
(``flashinfer.jit.cake_fp8_e4m3_e5m2_decode_gemm``): the unscaled
``mm_fp8(a, b, alpha=None, out_dtype=torch.float16)`` on ``sm_107a``.

``C = fp16(A B^T)``: ``a`` is the contiguous ``(M, K)`` E4M3 tokens and ``b`` the
unprocessed contiguous ``(N, K)`` E5M2 weight; no scale is applied (``alpha`` is
``None``, a host check). A call with ``alpha`` keeps ``mm_fp8``'s other backends.

Routes (all host metadata, no tensor contents, no synchronization):

- ``backend="cake"`` (:func:`dispatch` with ``explicit=True``) runs the program of
  the call's class (:data:`CLASSES`); any other call raises
  ``NotImplementedError`` with the reason.
- ``backend="auto"`` runs a program only on a measured cell of
  :data:`_CAKE_FP8_DECODE_ROUTES` and only where :mod:`._cake_sm107a_decode` opens
  the route. These ``float16`` calls raised before (``mm_fp8``'s other backends
  write ``bfloat16`` only); every other call runs as before.

The first call of a program builds it through FlashInfer's JIT.
"""

from __future__ import annotations

from typing import Optional

import torch
import tvm_ffi

from . import _cake_sm107a_decode as gate

TARGET = gate.TARGET
SM_COUNT = gate.SM_COUNT

DECODE, PAIR, PAIR_K64 = "decode", "pair", "pair_k64"

#: Program identifier (``flashinfer.jit.cake_fp8_e4m3_e5m2_decode_gemm``) ->
#: ``(schedule, tile_t, splits)``.
GEOMETRY: dict[str, tuple[str, int, int]] = {
    "DECODE_T16_K8_S7": (DECODE, 16, 8),
    "PAIR_T16_S28": (PAIR, 16, 1),
    "PAIR_K64_T32_K3_S16": (PAIR_K64, 32, 3),
}

#: The binding arguments of every program, the grid triple last.
ARGS = ("A", "B", "C", "M", "N", "K", "grid_x", "grid_y", "grid_z")


def _rows(n: int, k: int, ms: tuple[int, ...], program: str) -> dict:
    return {(TARGET, SM_COUNT, n, k, m): program for m in ms}


#: ``(target, SM count, N, K, M) -> program``: the cells ``backend="auto"``
#: routes. Measured on 212-SM devices with the memory at its full clock against
#: the fastest other implementation of the call (CUDA 13.5).
_CAKE_FP8_DECODE_ROUTES: dict[tuple[str, int, int, int, int], str] = {
    **_rows(7168, 7168, (1, 2, 4, 8), "PAIR_T16_S28"),
    **_rows(2048, 7168, (1, 2, 4, 8, 16), "DECODE_T16_K8_S7"),
    **_rows(2048, 7168, (24, 32, 48, 64), "PAIR_K64_T32_K3_S16"),
}

_CELLS = frozenset((n, k, m) for (*_, n, k, m) in _CAKE_FP8_DECODE_ROUTES)
#: ``M`` of every cell: most calls off the cells leave after one shape read.
_CELL_M = frozenset(m for (_, _, m) in _CELLS)

#: ``(N, K) -> ((largest M, program), ...)``: the classes explicit
#: ``backend="cake"`` serves.
CLASSES: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (7168, 7168): ((16, "PAIR_T16_S28"),),
    (2048, 7168): ((16, "DECODE_T16_K8_S7"), (64, "PAIR_K64_T32_K3_S16")),
}

_PROGRAMS = gate.Programs("cake_fp8_e4m3_e5m2_decode_gemm", lambda identifier: ARGS)


def grid(program: str, m: int, n: int) -> tuple[int, int, int]:
    """The grid of ``program`` on an ``(m, n)`` output."""
    schedule, tile_t, splits = GEOMETRY[program]
    tokens = -(-m // tile_t)
    if schedule == DECODE:
        return (splits, n // 128, tokens)
    if schedule == PAIR:
        return (2, n // 128, tokens)
    return (2 * splits, n // 256, tokens)


def launch_grid(program: str, M: int, N: int) -> tuple[int, int, int]:
    """:func:`grid` under the binding's names (the export's parity harness calls it)."""
    return grid(program, M, N)


def _class_program(n: int, k: int, m: int) -> Optional[str]:
    for bound, program in CLASSES.get((n, k), ()):
        if m <= bound:
            return program
    return None


def _operand_refusal(
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
) -> Optional[str]:
    if alpha is not None:
        return "the programs apply no scale: alpha must be None"
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e5m2:
        return f"a must be float8_e4m3fn and b float8_e5m2, got {a.dtype} and {b.dtype}"
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[1]:
        return "a must be (M, K) and b the unprocessed (N, K) weight"
    if not a.is_contiguous() or not b.is_contiguous():
        return "a and b must be contiguous"
    if b.device != a.device:
        return "the operands must be on one device"
    m, n = a.shape[0], b.shape[0]
    if out is not None:
        if out.dtype != torch.float16 or out.shape != (m, n) or out.stride() != (n, 1):
            return "out must be a contiguous (M, N) float16 tensor"
        if out.device != a.device:
            return "out must be on the operands' device"
        if gate.overlaps(out, a, b):
            return "out overlaps an input"
        if not gate.aligned(out):
            return "out must start on a 16-byte boundary"
    if not gate.aligned(a, b):
        return "every operand must start on a 16-byte boundary"
    return None


def dispatch(
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor],
    *,
    explicit: bool,
) -> Optional[torch.Tensor]:
    """The output of the call run on a generated program; ``auto``
    (``explicit=False``) returns ``None`` for a call it does not route, and an
    explicit call it cannot serve raises ``NotImplementedError``."""
    if not explicit:
        # The cheapest rejects first (gemm_base calls this for the float16,
        # alpha=None form only): one or two shape reads and a set lookup.
        if out_dtype != torch.float16 or alpha is not None:
            return None
        sa = a.shape
        if len(sa) != 2 or sa[0] not in _CELL_M:
            return None
        sb = b.shape
        if len(sb) != 2 or (sb[0], sa[1], sa[0]) not in _CELLS:
            return None
        if not gate.auto_open(a.device):
            return None
    reason = (
        None
        if out_dtype == torch.float16
        else f"the programs write float16 output, not {out_dtype}"
    )
    if reason is None:
        reason = _operand_refusal(a, b, alpha, out)
    if reason is None:
        reason = gate.device_refusal(a.device)
    if reason is not None:
        if explicit:
            raise gate.CakeRouteError(f"mm_fp8(backend='cake'): {reason}")
        return None
    m, k = a.shape
    n = b.shape[0]
    if explicit:
        program = _class_program(n, k, m)
        if program is None:
            raise gate.CakeRouteError(
                f"mm_fp8(backend='cake') serves (N, K) in {sorted(CLASSES)} up to the "
                f"class bounds; got M={m}, N={n}, K={k}"
            )
    else:
        program = _CAKE_FP8_DECODE_ROUTES.get((TARGET, SM_COUNT, n, k, m))
        if program is None:
            return None
    entry = _PROGRAMS.entry(program, explicit=explicit, device_index=a.device.index)
    if entry is None:
        return None
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=torch.float16)
    gx, gy, gz = grid(program, m, n)
    with torch.cuda.device(a.device), tvm_ffi.use_torch_stream():
        entry(
            a.view(torch.uint8).unsqueeze(0),
            b.view(torch.uint8).unsqueeze(0),
            out.unsqueeze(0),
            m,
            n,
            k,
            gx,
            gy,
            gz,
        )
    return out
