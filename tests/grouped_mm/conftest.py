"""Shared fixtures and helpers for grouped_mm tests."""

import importlib.util

import pytest
import torch

from flashinfer.grouped_mm.core import (
    _check_grouped_mm_bf16,
    _check_grouped_mm_fp4,
    _check_grouped_mm_fp8,
    _check_grouped_mm_mxfp8,
)
from flashinfer.grouped_mm.cudnn import (
    _CUDNN_MOE_MIN_VERSION,
    _cudnn_moe_block_scale_min_version,
)
from flashinfer.utils import get_compute_capability

try:
    import cudnn

    CUDNN_AVAILABLE = True
    CUDNN_BACKEND_VERSION = cudnn.backend_version()
    # `moe_grouped_matmul_mode` lives on the cuDNN Python frontend package, whose
    # version may lag behind the backend lib. Probing the attribute directly is
    # the only reliable signal that this binding actually exposes the MOE API.
    CUDNN_HAS_MOE_API = hasattr(cudnn, "moe_grouped_matmul_mode")
except (ImportError, OSError):
    CUDNN_AVAILABLE = False
    CUDNN_BACKEND_VERSION = 0
    CUDNN_HAS_MOE_API = False


def block_scale_runs_cudnn() -> bool:
    """Whether the block-scale grouped GEMM runs cuDNN plans on this device, as the
    block-scale MoE runner decides (SM8x runs the plan-less SM8x GEMM, #9959)."""
    if not torch.cuda.is_available():
        return False
    from flashinfer.fused_moe.runners import CudnnGroupedGemmMxfp8Runner

    major, minor = get_compute_capability(torch.device("cuda"))
    runner = CudnnGroupedGemmMxfp8Runner.__new__(CudnnGroupedGemmMxfp8Runner)
    runner._device_arch = major * 10 + minor
    return runner._runs_cudnn()


# The block-scale path re-lays out the token scales with a Triton kernel where it runs
# cuDNN plans; SM8x never reaches the re-layout.
_BLOCK_SCALE_RELAYOUT_RUNS = block_scale_runs_cudnn()


def _requires_cudnn_moe(
    feature: str, min_ver: int = _CUDNN_MOE_MIN_VERSION, needs_triton: bool = False
):
    ver = CUDNN_BACKEND_VERSION
    no_triton = (
        needs_triton
        and _BLOCK_SCALE_RELAYOUT_RUNS
        and importlib.util.find_spec("triton") is None
    )
    return pytest.mark.skipif(
        not CUDNN_AVAILABLE or ver < min_ver or not CUDNN_HAS_MOE_API or no_triton,
        reason=(
            f"cuDNN MOE {feature} requires backend >= {min_ver // 10000}."
            f"{min_ver // 100 % 100}.{min_ver % 100} and a frontend exposing "
            "moe_grouped_matmul_mode" + (" and triton" if needs_triton else "")
        ),
    )


requires_cudnn_moe = _requires_cudnn_moe("grouped matmul")
_block_scale_min_ver = _CUDNN_MOE_MIN_VERSION
if torch.cuda.is_available():
    _major, _minor = get_compute_capability(torch.device("cuda"))
    _block_scale_min_ver = _cudnn_moe_block_scale_min_version(_major * 10 + _minor)
requires_cudnn_moe_block_scale = _requires_cudnn_moe(
    "block-scale", _block_scale_min_ver, needs_triton=True
)


def _requires_supported_cc(check_fn):
    # Skip mark whose allowlist is the `_supported_ccs` set attached to
    # `check_fn` by `@supported_compute_capability`. Keeping the test
    # allowlist and the function allowlist in lockstep guarantees they
    # never drift apart.
    supported = sorted(check_fn._supported_ccs)
    if not torch.cuda.is_available():
        return pytest.mark.skipif(True, reason="CUDA is required")
    major, minor = get_compute_capability(torch.device("cuda"))
    current_cc = major * 10 + minor
    return pytest.mark.skipif(
        current_cc not in check_fn._supported_ccs,
        reason=(f"{check_fn.__name__} supports sm{supported}, got sm{current_cc}"),
    )


requires_grouped_mm_bf16_cc = _requires_supported_cc(_check_grouped_mm_bf16)
requires_grouped_mm_fp8_cc = _requires_supported_cc(_check_grouped_mm_fp8)
requires_grouped_mm_mxfp8_cc = _requires_supported_cc(_check_grouped_mm_mxfp8)
requires_grouped_mm_fp4_cc = _requires_supported_cc(_check_grouped_mm_fp4)


def ref_grouped_mm(a, b, m_indptr, out_dtype, alpha=None):
    """Loop over experts, matmul with transposed weight (NT layout)."""
    num_experts = b.shape[0]
    n = b.shape[1]
    cum_m = a.shape[0]
    out = torch.zeros(cum_m, n, dtype=torch.float32, device=a.device)
    for e in range(num_experts):
        start = m_indptr[e].item()
        end = m_indptr[e + 1].item()
        if start < end:
            out[start:end] = a[start:end].float() @ b[e].float().T
    if alpha is not None:
        out = out * alpha.float()
    return out.to(out_dtype)
