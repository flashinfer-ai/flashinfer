# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Persistent BF16 GEMM for ``mm_bf16(backend="cute-dsl")`` at M > 32.

Reuses ``bmm_fp8_blackwell.PersistentDenseGemmKernel`` with a unit output
scale; each tactic compiles once for symbolic M/N/K.
"""

import functools

import cutlass
import torch

from .bmm_fp8_blackwell import PersistentDenseGemmKernel
from .bmm_fp8_wrapper import _compile_and_create_tensor_api, _create_fake_tensors

# (use_2cta_instrs, tile_m, tile_n, cluster_m, cluster_n)
TACTICS = (
    (False, 128, 128, 1, 1),
    (False, 64, 128, 1, 1),
    (False, 128, 256, 1, 1),
    (False, 128, 128, 1, 2),
    (False, 128, 128, 2, 1),
    (True, 256, 128, 2, 1),
    (True, 256, 256, 2, 1),
    (True, 256, 128, 2, 2),
    (True, 256, 128, 4, 1),
    (True, 256, 256, 4, 1),
)


def default_tactic(m: int, n: int) -> tuple:
    # A 64-row tile avoids computing a half-empty 128-row tile at small M.
    if m <= 64:
        return TACTICS[1]
    # Use the wide tile when there is enough parallel work to amortize it,
    # and a multiple of 256 columns avoids an extra partial tile.
    if m >= 1024 and n >= 4096 and n % 256 == 0:
        return TACTICS[2]
    return TACTICS[0]


def unsupported_reason(a, b, bias, out):
    """Why no tactic can run these inputs (TMA limits), or ``None``."""
    k, n = b.shape
    if bias is not None:
        return "bias is not supported"
    if n <= 0 or n % 8 or k <= 0 or k % 8:
        return f"N and K must be positive multiples of 8, got N={n}, K={k}"
    if any(t.data_ptr() % 16 for t in (a, b, out) if t is not None):
        return "A, B and out must be 16-byte aligned"
    return None


_unit_scales: dict[int, torch.Tensor] = {}


def _unit_scale(device_index: int) -> torch.Tensor:
    scale = _unit_scales.get(device_index)
    if scale is None:
        scale = torch.ones(1, dtype=torch.float32, device=f"cuda:{device_index}")
        # Cache only outside capture (graph-pool memory), after the fill
        # completes so other streams never read it early.
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream(device_index).synchronize()
            _unit_scales[device_index] = scale
    return scale


@functools.cache
def _get_compiled_kernel(device_index: int, tactic: tuple, use_pdl: bool):
    use_2cta, tile_m, tile_n, cluster_m, cluster_n = tactic
    kernel = PersistentDenseGemmKernel(
        cutlass.Float32,
        use_2cta,
        (tile_m, tile_n),
        (cluster_m, cluster_n),
        use_tma_store=True,
        use_pdl=use_pdl,
    )
    a, b, c, a_scale, b_scale, stream = _create_fake_tensors(
        cutlass.BFloat16, cutlass.BFloat16, "k", "k", "n"
    )
    with torch.cuda.device(device_index):
        return _compile_and_create_tensor_api(
            kernel, a, b, c, a_scale, b_scale, stream, (cluster_m, cluster_n)
        )


def prepare_persistent_dense(a: torch.Tensor, pdl: bool, tactic: tuple) -> None:
    """Compile ``tactic`` and create the output scale without launching."""
    device_index = a.get_device()
    _get_compiled_kernel(device_index, tuple(tactic), bool(pdl))
    with torch.cuda.device(device_index):
        _unit_scale(device_index)


def run_persistent_dense(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, pdl: bool, tactic: tuple
) -> torch.Tensor:
    """Run ``out = a @ b`` with row-major A/out and column-major B."""
    device_index = a.get_device()
    with torch.cuda.device(device_index):
        kernel = _get_compiled_kernel(device_index, tuple(tactic), pdl)
        scale = _unit_scale(device_index)
        kernel(
            a.unsqueeze(0),
            b.unsqueeze(0),
            out.unsqueeze(0),
            scale,
            scale,
        )
    return out
