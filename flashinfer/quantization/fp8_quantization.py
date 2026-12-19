import functools
import os
from types import SimpleNamespace
from typing import Dict, Literal, Optional, Tuple

import torch
import tvm_ffi

from ..api_logging import flashinfer_api
from ..cute_dsl.availability import is_cute_dsl_available
from ..cutile import is_cuda_tile_available
from ..trace.templates.quantize import (
    mxfp8_grouped_quantize_trace,
    mxfp8_quantize_trace,
    silu_and_mul_mxfp8_experts_quantize_trace,
)
from ..jit.cake_grouped_mxfp8_quantize import (
    BF16 as _CAKE_GROUPED_MXFP8_BF16,
    BULK_BF16 as _CAKE_GROUPED_MXFP8_BULK_BF16,
    BULK_F16 as _CAKE_GROUPED_MXFP8_BULK_F16,
    F16 as _CAKE_GROUPED_MXFP8_F16,
    HEAD2048_BF16 as _CAKE_GROUPED_MXFP8_HEAD2048_BF16,
    HEAD2048_F16 as _CAKE_GROUPED_MXFP8_HEAD2048_F16,
    HEAD4096_BF16 as _CAKE_GROUPED_MXFP8_HEAD4096_BF16,
    HEAD4096_F16 as _CAKE_GROUPED_MXFP8_HEAD4096_F16,
    TILED_BF16 as _CAKE_GROUPED_MXFP8_TILED_BF16,
    TILED_F16 as _CAKE_GROUPED_MXFP8_TILED_F16,
    TILED_K2048_BF16 as _CAKE_GROUPED_MXFP8_TILED_K2048_BF16,
    TILED_K2048_F16 as _CAKE_GROUPED_MXFP8_TILED_K2048_F16,
    TILED_K4096_BF16 as _CAKE_GROUPED_MXFP8_TILED_K4096_BF16,
    TILED_K4096_F16 as _CAKE_GROUPED_MXFP8_TILED_K4096_F16,
    TILED_WIDE_BF16 as _CAKE_GROUPED_MXFP8_TILED_WIDE_BF16,
    TILED_WIDE_F16 as _CAKE_GROUPED_MXFP8_TILED_WIDE_F16,
)
from ..jit.cake_program import CakeProgram
from ..jit.fp8_quantization import gen_mxfp8_quantization_sm100_module
from ..jit.quantization import gen_quantization_module
from ..utils import (
    backend_requirement,
    device_support_pdl,
    get_compute_capability,
    register_custom_op,
    register_fake_op,
    supported_compute_capability,
)
from ..tllm_enums import SfLayout
from .kernels.cute_dsl import _ColdJITDuringCapture


def _round_up(x: int, y: int) -> int:
    return (x + y - 1) // y * y


# The masked MXFP8 experts kernel reads its input with 32-byte vector loads.
_MXFP8_EXPERTS_INPUT_ALIGNMENT = 32


def _mxfp8_experts_outputs(
    input: torch.Tensor, use_silu_and_mul: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate the physical ``[B, M, padded_K]`` values and
    ``[B, padded_M, padded_K // 32]`` scales of the masked MXFP8 experts kernel."""
    b, m, k = input.shape
    if use_silu_and_mul:
        k //= 2
    padded_k = _round_up(k, 128)
    return (
        input.new_empty((b, m, padded_k), dtype=torch.float8_e4m3fn),
        input.new_empty((b, _round_up(m, 128), padded_k // 32), dtype=torch.uint8),
    )


def _to_masked_gemm_layout(
    x_q: torch.Tensor, sf: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Permute the physical kernel outputs to the masked grouped GEMM layout."""
    b, padded_m, scale_k = sf.shape
    sf = sf.view(b, padded_m // 128, scale_k // 4, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)
    return x_q.permute(1, 2, 0), sf


@functools.cache
def get_per_token_group_quant_8bit_cuda_module():
    """Build and cache the native CUDA per-token-group quantization module."""
    return gen_quantization_module().build_and_load()


def _per_token_group_quant_8bit_cuda(
    x: torch.Tensor,
    group_size: int,
    eps: float,
    dst_dtype: torch.dtype,
    column_major_scales: bool,
    scale_tma_aligned: bool,
    scale_ue8m0: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the register-resident native CUDA backend."""
    if group_size != 128:
        raise ValueError(
            "backend='cuda' currently requires group_size=128; "
            "use backend='cutile' for other group sizes"
        )
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"backend='cuda' requires float16 or bfloat16 input; got {x.dtype}"
        )
    if not x.is_cuda:
        raise ValueError("backend='cuda' requires a CUDA input tensor")
    if not x.is_contiguous():
        raise ValueError("backend='cuda' requires a contiguous input tensor")
    if x.shape[-1] % group_size != 0:
        raise ValueError(
            f"the last dimension of x ({x.shape[-1]}) must be divisible by "
            f"group_size ({group_size})"
        )
    if dst_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2, torch.int8):
        raise TypeError(
            f"dst_dtype must be float8_e4m3fn, float8_e5m2, or int8; got {dst_dtype}"
        )
    if scale_tma_aligned or scale_ue8m0:
        if not column_major_scales:
            raise ValueError(
                "scale_tma_aligned or scale_ue8m0 requires column_major_scales=True"
            )

    x_q = torch.empty_like(x, dtype=dst_dtype)
    groups_per_row = x.shape[-1] // group_size

    if column_major_scales:
        if x.dim() != 2:
            raise ValueError(
                "column_major_scales is only supported for 2D inputs; "
                f"got a {x.dim()}D input"
            )
        num_tokens = x.shape[0]
        scale_stride = _round_up(num_tokens, 4) if scale_tma_aligned else num_tokens
        x_s_storage = torch.empty(
            (groups_per_row, scale_stride), device=x.device, dtype=torch.float32
        )
        x_s = x_s_storage[:, :num_tokens].t()
    else:
        scale_shape = x.shape[:-1] + (groups_per_row,)
        x_s_storage = torch.empty(scale_shape, device=x.device, dtype=torch.float32)
        x_s = x_s_storage
        scale_stride = groups_per_row

    if x.numel() == 0:
        return x_q, x_s

    get_per_token_group_quant_8bit_cuda_module().per_token_group_quant_8bit(
        x,
        x_q,
        x_s_storage,
        float(eps),
        group_size,
        groups_per_row,
        scale_stride,
        column_major_scales,
        scale_ue8m0,
    )
    return x_q, x_s


SPECIALIZED_KERNEL_DISABLE_ENV = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"
# Deprecated alias, honored for one release; use the shared kill switch above.
PER_TOKEN_GROUP_QUANT_CUTE_DSL_DISABLE_ENV = (
    "FLASHINFER_DISABLE_PER_TOKEN_GROUP_QUANT_CUTE_DSL"
)

PER_TOKEN_GROUP_QUANT_BACKENDS = ("auto", "specialized", "cutile", "cuda")

_ptgq_stats = {
    "backend_dispatches": {"specialized": 0, "stock": 0},
    "fallback_reasons": {},
}


def _reset_per_token_group_quant_stats() -> None:
    global _ptgq_specialized_failed
    _ptgq_stats["backend_dispatches"] = {"specialized": 0, "stock": 0}
    _ptgq_stats["fallback_reasons"] = {}
    _ptgq_specialized_failed = False


def _ptgq_record_fallback(reason: str) -> None:
    fr = _ptgq_stats["fallback_reasons"]
    fr[reason] = fr.get(reason, 0) + 1


def _ptgq_specialized_disabled() -> bool:
    for env in (
        SPECIALIZED_KERNEL_DISABLE_ENV,
        PER_TOKEN_GROUP_QUANT_CUTE_DSL_DISABLE_ENV,
    ):
        if os.environ.get(env, "0") not in ("", "0"):
            return True
    return False


# Process-level failure memo: set when the specialized kernel fails to JIT
# or launch outside CUDA graph capture (a deterministic failure would
# otherwise pay the compile attempt and log a traceback on every
# ``backend="auto"`` call). Reset by _reset_per_token_group_quant_stats.
_ptgq_specialized_failed = False


@functools.lru_cache(maxsize=None)
def _ptgq_sm90_device(device_index: int) -> bool:
    """Cached per-device-index sm90 gate, tested first in the eligibility
    check so ``backend="auto"`` callers on other architectures return after
    one cached lookup instead of a ~µs capability query per call."""
    return torch.cuda.get_device_capability(device_index)[0] == 9


@functools.lru_cache(maxsize=None)
def _ptgq_cute_dsl_runtime() -> bool:
    """Cached probe for the optional ``nvidia-cutlass-dsl`` runtime (the
    importability of a package does not change within a process)."""
    try:
        return is_cute_dsl_available()
    except Exception:
        # A broken optional package must demote auto to the stock route
        # (reason runtime_unavailable), never escape past the fallback.
        return False


@functools.cache
def _ptgq_specialized_dispatch_table() -> Optional[Dict]:
    """The packaged allowlist that gates ``backend="auto"`` routing.

    ``auto`` routes to the specialized kernel only when this file loads and
    carries the expected keys; the compiled-in guards in
    :func:`use_per_token_group_quant_specialized` stay authoritative."""
    try:
        import importlib.resources
        import json

        data = (
            importlib.resources.files("flashinfer") / "ptgq_fp8_g128_sm90_dispatch.json"
        ).read_text()
        table = json.loads(data)
        if not isinstance(table.get("backends"), list):
            return None
        if "per_token_group_quant_8bit" not in table.get("ops", {}):
            return None
        return table
    except Exception:
        return None


def use_per_token_group_quant_specialized(
    x: torch.Tensor,
    group_size: int,
    dst_dtype: torch.dtype,
    column_major_scales: bool,
    scale_tma_aligned: bool,
    scale_ue8m0: bool,
) -> Tuple[bool, str]:
    """Whether the specialized (agent-generated CuTe-DSL) sm90 kernel
    handles this call; returns ``(eligible, reason)``.

    The specialized kernel covers exactly the default form of
    :func:`per_token_group_quant_8bit` — 2D contiguous, 16-byte-aligned
    bf16 CUDA input, ``group_size=128``, ``float8_e4m3fn`` output,
    row-major fp32 scales —
    on sm90 devices with the optional ``nvidia-cutlass-dsl`` runtime
    installed. The option-bearing forms (``column_major_scales``,
    ``scale_tma_aligned``, ``scale_ue8m0``), other dtypes, group sizes and
    architectures stay on the stock paths. Setting
    ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE`` (or, for one release, the
    deprecated ``FLASHINFER_DISABLE_PER_TOKEN_GROUP_QUANT_CUTE_DSL``) to a
    non-empty value other than ``0`` keeps every call on the stock paths
    (checked per call, so it can be flipped at runtime).
    """
    # Cached device gate first: a ``backend="auto"`` caller on a non-sm90
    # device returns here after one cached per-device-index lookup, paying
    # neither the capability query nor the remaining guards.
    if not x.is_cuda or not _ptgq_sm90_device(x.device.index):
        return False, "device"
    if not _ptgq_cute_dsl_runtime():
        return False, "runtime_unavailable"
    if _ptgq_specialized_disabled():
        return False, "kill_switch"
    if _ptgq_specialized_failed:
        return False, "jit_or_launch_failure"
    if column_major_scales or scale_tma_aligned or scale_ue8m0:
        return False, "option_form"
    if group_size != 128 or dst_dtype != torch.float8_e4m3fn:
        return False, "group_or_dtype"
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.numel() == 0
        or x.shape[-1] % 128 != 0
    ):
        return False, "layout"
    # The kernel reads x from its base address with 16-byte vectorized
    # loads (ld.global.nc.v4); a contiguous offset view whose data pointer
    # is not 16-byte aligned would fault with a misaligned address.
    if x.data_ptr() % 16 != 0:
        return False, "alignment"
    return True, "ok"


def _compute_swizzled_layout_sf_size(total_row, total_column, row_size=128):
    padded_row = (total_row + row_size - 1) // row_size * row_size
    padded_column = (total_column + 3) // 4 * 4
    return padded_row * padded_column


def _check_mxfp8_cuda_capability(device: torch.device, oldest: int = 8) -> None:
    """Reject CUDA devices before SM{oldest}0, and SM90, while allowing the CPU host path."""
    if device.type == "cuda":
        major, minor = get_compute_capability(device)
        if major < oldest or major == 9:
            raise RuntimeError(
                "mxfp8_quantize with backend='cuda' requires "
                + ("SM8x or " if oldest < 9 else "")
                + f"SM100 or newer, got SM{major}{minor}"
            )


@functools.cache
def get_mxfp8_quantization_sm100_module(backend: str = "100"):
    module = gen_mxfp8_quantization_sm100_module(backend).build_and_load()

    @register_custom_op(
        "flashinfer::mxfp8_quantize_sm100",
        mutates_args=(""),
    )
    def mxfp8_quantize_sm100(
        input: torch.Tensor,
        sf_swizzle_layout: SfLayout = SfLayout.layout_linear,
        alignment: int = 32,
        enable_pdl: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize input tensor to MxFP8 format.

        Args:
            input (torch.Tensor): Input tensor of shape [M, K] with dtype fp16/bf16/fp8_quantized.
            sf_swizzle_layout (SfLayout, optional): Swizzle layout for scale factors. Defaults to SfLayout.layout_linear.
            alignment (int, optional): sfVecSize. Defaults to 32. Note that alignment is not used in the host kernel.
            enable_pdl (Optional[bool], optional): Whether to enable PDL (Programmatic Dependent Launch).
                If None, automatically detects based on device capability. Defaults to None.
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Quantized tensor of shape [M, K] with dtype FLOAT8_E4M3
                - Scale factors tensor with shape determined by layout and sf_vec_size
        """
        if input.device.type == "cpu":
            out_val = torch.empty(input.shape, dtype=torch.uint8, device=input.device)
            if sf_swizzle_layout == SfLayout.layout_128x4:
                out_sf_size = _compute_swizzled_layout_sf_size(
                    input.shape[0], input.shape[1] // 32, 128
                )
            elif sf_swizzle_layout == SfLayout.layout_linear:
                out_sf_size = input.numel() // 32
            elif sf_swizzle_layout == SfLayout.layout_8x4:
                raise ValueError(
                    f"{sf_swizzle_layout} is not supported for mxfp8 quantization on CPU."
                )
            else:
                raise ValueError(
                    f"Invalid sf_swizzle_layout value: {sf_swizzle_layout}"
                )
            out_sf = torch.zeros((out_sf_size,), dtype=torch.uint8, device=input.device)
            module.mxfp8_quantize_host(
                input,
                out_val,
                out_sf,
                sf_swizzle_layout.value,
            )
            return out_val, out_sf
        else:
            _check_mxfp8_cuda_capability(input.device, int(backend) // 10)
            if enable_pdl is None:
                enable_pdl = device_support_pdl(input.device)
            m = input.numel() // input.shape[-1]
            k = input.shape[-1]
            padded_k = (k + alignment - 1) // alignment * alignment
            out_val = torch.empty(
                (*input.shape[:-1], padded_k),
                dtype=torch.float8_e4m3fn,
                device=input.device,
            )
            if sf_swizzle_layout == SfLayout.layout_128x4:
                out_sf_size = _compute_swizzled_layout_sf_size(m, padded_k // 32, 128)
            elif sf_swizzle_layout == SfLayout.layout_8x4:
                out_sf_size = _compute_swizzled_layout_sf_size(m, padded_k // 32, 8)
            elif sf_swizzle_layout == SfLayout.layout_linear:
                out_sf_size = m * padded_k // 32
            else:
                raise ValueError(
                    f"Invalid sf_swizzle_layout value: {sf_swizzle_layout}"
                )
            out_sf = torch.empty((out_sf_size,), dtype=torch.uint8, device=input.device)
            if input.dtype not in (torch.float16, torch.bfloat16):
                raise NotImplementedError(
                    "mxfp8_quantize only supports input tensor with dtypes fp16/bf16."
                )
            # A zero-row input would launch a zero-sized CUDA grid.
            if m == 0:
                return out_val, out_sf
            module.mxfp8_quantize(
                input,
                out_val,
                out_sf,
                sf_swizzle_layout.value,
                alignment,
                enable_pdl,
            )
            return out_val, out_sf

    @register_fake_op("flashinfer::mxfp8_quantize_sm100")
    def _fake_mxfp8_quantize_sm100(
        input: torch.Tensor,
        sf_swizzle_layout: SfLayout = SfLayout.layout_linear,
        alignment: int = 32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        m, k = input.shape
        return (
            input.new_empty([m, k], dtype=torch.int64),  # FLOAT8_E4M3
            input.new_empty([m * k // 32], dtype=torch.int32),  # Scale factors
        )

    @register_custom_op(
        "flashinfer::mxfp8_dequantize_host_sm100",
        mutates_args=("",),
    )
    def mxfp8_dequantize_host_sm100(
        input: torch.Tensor,
        scale_tensor: torch.Tensor,
        sf_swizzle_layout: SfLayout = SfLayout.layout_linear,
    ) -> torch.Tensor:
        """Dequantize input tensor from MxFP8 format.

        Args:
            input (torch.Tensor): Input tensor of shape [M, K] with dtype FLOAT8_E4M3.
            scale_tensor (torch.Tensor): Scale factors tensor with shape determined by layout and sf_vec_size.
            sf_swizzle_layout (SfLayout, optional): Swizzle layout for scale factors. Defaults to SfLayout.layout_linear.

        Returns:
            torch.Tensor: Dequantized float tensor of shape [M, K] with dtype float32.
        """
        out = torch.empty(input.shape, dtype=torch.float32, device=input.device)
        module.mxfp8_dequantize_host(
            input,
            scale_tensor,
            out,
            sf_swizzle_layout.value,
        )
        return out

    @register_fake_op("flashinfer::mxfp8_dequantize_host_sm100")
    def _fake_mxfp8_dequantize_host_sm100(
        input: torch.Tensor,
        scale_tensor: torch.Tensor,
        sf_swizzle_layout: SfLayout = SfLayout.layout_linear,
    ) -> torch.Tensor:
        return input.new_empty([input.shape[0], input.shape[1]], dtype=torch.float32)

    def _mxfp8_experts_quantize(
        input: torch.Tensor,
        mask: torch.Tensor,
        use_silu_and_mul: bool,
        enable_pdl: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out_val, out_sf = _mxfp8_experts_outputs(input, use_silu_and_mul)
        # Skip empty inputs; the FFI contiguity check rejects their strides.
        if input.numel() > 0:
            module.silu_and_mul_mxfp8_experts_quantize(
                input, mask, out_val, out_sf, use_silu_and_mul, enable_pdl
            )
        return _to_masked_gemm_layout(out_val, out_sf)

    @register_custom_op(
        "flashinfer::silu_and_mul_mxfp8_experts_quantize_sm100",
        mutates_args=(),
    )
    def silu_and_mul_mxfp8_experts_quantize_sm100(
        input: torch.Tensor,
        mask: torch.Tensor,
        enable_pdl: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x_q, sf)`` in the :func:`flashinfer.gemm.grouped_gemm_nt_masked` layout."""
        return _mxfp8_experts_quantize(input, mask, True, enable_pdl)

    @register_fake_op("flashinfer::silu_and_mul_mxfp8_experts_quantize_sm100")
    def _fake_silu_and_mul_mxfp8_experts_quantize_sm100(
        input: torch.Tensor,
        mask: torch.Tensor,
        enable_pdl: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _to_masked_gemm_layout(*_mxfp8_experts_outputs(input, True))

    @register_custom_op(
        "flashinfer::mxfp8_grouped_quant_sm100",
        mutates_args=(),
    )
    def mxfp8_grouped_quant_sm100(
        input: torch.Tensor,
        mask: torch.Tensor,
        enable_pdl: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x_q, sf)`` in the :func:`flashinfer.gemm.grouped_gemm_nt_masked` layout."""
        return _mxfp8_experts_quantize(input, mask, False, enable_pdl)

    @register_fake_op("flashinfer::mxfp8_grouped_quant_sm100")
    def _fake_mxfp8_grouped_quant_sm100(
        input: torch.Tensor,
        mask: torch.Tensor,
        enable_pdl: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _to_masked_gemm_layout(*_mxfp8_experts_outputs(input, False))

    # Register the module
    return SimpleNamespace(
        mxfp8_quantize_sm100=mxfp8_quantize_sm100,
        mxfp8_dequantize_host_sm100=mxfp8_dequantize_host_sm100,
        silu_and_mul_mxfp8_experts_quantize_sm100=silu_and_mul_mxfp8_experts_quantize_sm100,
        mxfp8_grouped_quant_sm100=mxfp8_grouped_quant_sm100,
    )


def _mxfp8_scale_layout(is_sf_swizzled_layout, sf_swizzle_layout):
    """Resolve the public layout alias without changing an explicit layout."""
    if sf_swizzle_layout is not None:
        return sf_swizzle_layout
    return SfLayout.layout_128x4 if is_sf_swizzled_layout else SfLayout.layout_linear


def _check_mxfp8_scale_layout(sf_swizzle_layout):
    """Require supported SfLayout members before mapping to backend flags."""
    if not isinstance(sf_swizzle_layout, SfLayout) or sf_swizzle_layout not in (
        SfLayout.layout_linear,
        SfLayout.layout_128x4,
        SfLayout.layout_8x4,
    ):
        raise ValueError(
            f"Invalid sf_swizzle_layout value: {sf_swizzle_layout}; "
            "expected an SfLayout member"
        )


def _check_mxfp8_backend(input, backend, batch_invariant):
    """Apply the public backend selection constraints in their original order."""
    if batch_invariant:
        if backend != "auto":
            raise ValueError(
                "mxfp8_quantize: batch_invariant=True requires backend='auto' "
                f"(got backend={backend!r})"
            )
        return
    assert input.shape[-1] % 32 == 0
    assert backend in ("auto", "cuda", "cute-dsl"), (
        f"backend must be 'auto', 'cuda' or 'cute-dsl', got '{backend}'"
    )


def _mxfp8_input_dtypes(device_type: str, backend: str) -> Tuple[torch.dtype, ...]:
    """Share dtype admission with callers that have not allocated input yet."""
    if backend == "cute-dsl":
        return (torch.float16, torch.bfloat16, torch.float32)
    if device_type == "cpu":
        return (torch.float32,)
    return (torch.float16, torch.bfloat16)


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 110, 120, 121])
def _check_mxfp8_native_inputs(input, sf_swizzle_layout, alignment):
    """Check the native binding's tensor contract before loading its module."""
    if input.layout != torch.strided or not input.is_contiguous():
        raise ValueError("mxfp8_quantize with backend='cuda' requires contiguous input")
    if input.device.type == "cpu":
        if input.dtype not in _mxfp8_input_dtypes("cpu", "cuda") or input.dim() != 2:
            raise ValueError("mxfp8_quantize on CPU requires a 2-D float32 input")
        if sf_swizzle_layout == SfLayout.layout_8x4:
            raise ValueError(
                f"{sf_swizzle_layout} is not supported for mxfp8 quantization on CPU."
            )
    elif input.device.type == "cuda":
        if input.dtype not in _mxfp8_input_dtypes("cuda", "cuda") or input.dim() < 2:
            raise ValueError(
                "mxfp8_quantize with backend='cuda' requires float16 or bfloat16 "
                "input with at least two dimensions"
            )
        if input.shape[-1] == 0:
            raise ValueError(
                "mxfp8_quantize on CUDA requires a nonempty last dimension"
            )
        if alignment <= 0 or alignment % 32:
            raise ValueError("alignment must be a positive multiple of 32")
    else:
        raise ValueError(
            "mxfp8_quantize with backend='cuda' requires CPU or CUDA input"
        )
    _check_mxfp8_scale_layout(sf_swizzle_layout)


@supported_compute_capability([80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121])
def _check_mxfp8_cute_dsl_inputs(input, alignment):
    """Check CuTe inputs without importing its kernels or preparing tensors."""
    assert input.dtype in _mxfp8_input_dtypes("cuda", "cute-dsl"), (
        f"Input dtype must be float16, bfloat16, or float32, got {input.dtype}"
    )
    assert input.is_cuda, "Input must be on CUDA device"
    assert alignment > 0 and alignment % 32 == 0, (
        "alignment must be a positive multiple of SF_VEC_SIZE=32"
    )
    if input.dim() < 2:
        raise ValueError("CuTe-DSL MXFP8 input must have at least two dimensions")
    if input.layout != torch.strided:
        raise ValueError("CuTe-DSL MXFP8 input must use strided layout")
    k = input.shape[-1]
    if k == 0:
        raise ValueError("CuTe-DSL MXFP8 input must have a nonempty last dimension")
    assert k % 32 == 0, f"K ({k}) must be divisible by SF_VEC_SIZE=32"
    major, minor = get_compute_capability(input.device)
    if major < 8:
        raise RuntimeError(
            "mxfp8_quantize with backend='cute-dsl' requires SM80 or newer, "
            f"got SM{major}{minor}"
        )
    # Only SM8x lowers the FP32 kernel's 256-bit load to two 128-bit loads.
    if input.dtype == torch.float32 and major == 9:
        raise RuntimeError(
            "mxfp8_quantize with backend='cute-dsl' requires SM8x or SM100 or newer "
            f"for float32 input, got SM{major}{minor}"
        )


def _validate_mxfp8_quantize_call(
    input: torch.Tensor,
    is_sf_swizzled_layout: bool = True,
    alignment: int = 32,
    enable_pdl: Optional[bool] = None,
    backend: Literal["auto", "cuda", "cute-dsl"] = "auto",
    sf_swizzle_layout: Optional[SfLayout] = None,
    *,
    batch_invariant: bool = False,
) -> None:
    """Preflight an MXFP8 call without quantizing, allocating outputs or compiling.

    Accepts the same arguments as :func:`mxfp8_quantize`. Raises on known
    input, layout or device violations; returns ``None`` when those checks
    pass. ``auto`` retains the operation's CUDA route, rather than searching
    for a fallback. CPU host inputs and CuTe-DSL inputs have different dtype
    and layout contracts.

    This checks metadata, not tensor values or storage addresses. A return
    does not certify dependency availability, compilation, native launch or
    numerical correctness. ``enable_pdl`` is accepted for call compatibility;
    no PDL detection runs. CuTe's input copies and alignment repair are left
    to execution.
    """
    sf_swizzle_layout = _mxfp8_scale_layout(is_sf_swizzled_layout, sf_swizzle_layout)
    _check_mxfp8_backend(input, backend, batch_invariant)
    if batch_invariant:
        from ..batch_invariant.quantization.mx_api import (
            _check_mxfp8_quantize_batch_invariant_inputs,
        )

        _check_mxfp8_quantize_batch_invariant_inputs(
            input, sf_swizzle_layout, alignment
        )
    elif backend == "cute-dsl":
        _check_mxfp8_scale_layout(sf_swizzle_layout)
        _check_mxfp8_cute_dsl_inputs(input, alignment)
    else:
        _check_mxfp8_native_inputs(input, sf_swizzle_layout, alignment)
        _check_mxfp8_cuda_capability(input.device)


@backend_requirement(
    {"cuda": _check_mxfp8_native_inputs, "cute-dsl": _check_mxfp8_cute_dsl_inputs},
    call_check=_validate_mxfp8_quantize_call,
    validate_on_call=False,
)
@flashinfer_api(trace=mxfp8_quantize_trace)
def mxfp8_quantize(
    input: torch.Tensor,
    is_sf_swizzled_layout: bool = True,
    alignment: int = 32,
    enable_pdl: Optional[bool] = None,
    backend: Literal["auto", "cuda", "cute-dsl"] = "auto",
    sf_swizzle_layout: Optional[SfLayout] = None,
    *,
    batch_invariant: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Quantize input tensor to MxFP8 format.

    Implements MxFP8 quantization that converts input tensors to a
    compressed MxFP8 format with associated scale factors.  Supports
    various input data types and scale-factor layouts.

    Parameters
    ----------
    input : torch.Tensor
        Contiguous CUDA input of shape ``[..., M, K]`` with dtype fp16/bf16
        for ``"cuda"``. Its CPU host path takes a 2-D fp32 input.
        The ``"cute-dsl"`` backend additionally supports fp32 CUDA input and
        prepares non-contiguous strided inputs when necessary. It requires
        a nonempty last dimension divisible by 32.
    is_sf_swizzled_layout : bool
        Whether to use the swizzled layout for scale factors.  Defaults to
        ``True``.
    alignment : int
        ``sfVecSize``.  Defaults to ``32``.
    enable_pdl : bool, optional
        Whether to enable Programmatic Dependent Launch.  Auto-detected
        from device capability (SM >= 9.0) when ``None``.
    backend : {"auto", "cuda", "cute-dsl"}
        Backend to use:

        - ``"auto"`` (default): ``"cuda"``, or the batch-invariant kernel
          under ``batch_invariant=True`` (which requires ``"auto"``).
        - ``"cuda"``: stable JIT-compiled kernel. CUDA inputs require
          SM8x or SM100 or newer. CPU inputs use the host implementation
          and require ``torch.float32``.
        - ``"cute-dsl"``: CuTe-DSL kernel (**experimental**). Requires SM80+
          for fp16/bf16. FP32 requires SM8x or SM100+.
    sf_swizzle_layout : SfLayout, optional
        Swizzle layout for scale factors; when supplied this overrides
        ``is_sf_swizzled_layout``. Native and CuTe backends require explicit
        values to be ``SfLayout`` members, rather than bare integers.
    batch_invariant : bool
        ``True`` runs the batch-invariant MXFP8 quantization class in place
        of the backends (requires ``backend="auto"``): a row's bits depend on
        its values alone, not on the batch it is quantized in, its position,
        the configuration chosen or the SM count, and the result is
        deterministic. The dataflow is TransformerEngine's MXFP8 chain,
        fingerprinted as ``flashinfer.batch_invariant.fingerprint("mxfp8_quantize")``.
        Unsupported inputs raise
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`
        instead of falling back. See ``flashinfer/batch_invariant/README.md``.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(x_q, sf)`` where ``x_q`` has shape ``[M, K]`` with dtype
        ``FLOAT8_E4M3`` and ``sf`` is the scale-factor tensor whose
        shape depends on the chosen layout and ``sf_vec_size`` (fixed at
        ``32`` here).

    Raises
    ------
    RuntimeError
        If ``backend="cuda"`` receives a CUDA tensor on a device older
        than SM80, or on SM90.

    Warnings
    --------
    The ``"cute-dsl"`` backend is **experimental** and not part of the
    stable API.  It may change or be removed in future versions without
    notice.

    Notes
    -----
    ``mxfp8_quantize.validate_call(...)`` accepts the same call arguments and
    checks known input requirements without loading a quantization module,
    preparing tensors, allocating outputs or detecting PDL support. This is
    useful when filtering benchmark cases or choosing a caller's fallback
    before attempting quantization. It raises on an invalid call and returns
    ``None`` otherwise; it does not choose a different backend for ``auto``.

    The preflight does not inspect storage addresses, certify native build or
    launch support, or check numerical results. In particular, CuTe's copies
    for strides/alignment happen during execution. Batch-invariant mode uses
    its existing device/dependency checks and never falls back.

    Examples
    --------
    Check the CPU host contract without compiling or quantizing:

    >>> x = torch.empty((2, 32), dtype=torch.float32)
    >>> mxfp8_quantize.validate_call(x, backend="cuda")
    """
    sf_vec_size = 32

    if sf_swizzle_layout is None:
        sf_swizzle_layout = (
            SfLayout.layout_128x4 if is_sf_swizzled_layout else SfLayout.layout_linear
        )
    if batch_invariant:
        if backend != "auto":
            raise ValueError(
                "mxfp8_quantize: batch_invariant=True requires backend='auto' "
                f"(got backend={backend!r})"
            )
        from ..batch_invariant.quantization.mx_api import (
            mxfp8_quantize_batch_invariant,
        )

        return mxfp8_quantize_batch_invariant(
            input, sf_swizzle_layout, alignment, enable_pdl
        )

    assert input.shape[-1] % sf_vec_size == 0
    assert backend in ("auto", "cuda", "cute-dsl"), (
        f"backend must be 'auto', 'cuda' or 'cute-dsl', got '{backend}'"
    )
    if backend == "auto":
        backend = "cuda"

    if backend == "cute-dsl":
        from ..cute_dsl import is_cute_dsl_available

        if not is_cute_dsl_available():
            raise RuntimeError(
                "CuTe-DSL backend requested but CuTe-DSL is not available. "
                "Please install nvidia-cutlass-dsl package."
            )
        from .kernels.mxfp8_quantize import mxfp8_quantize_cute_dsl

        is_sf_swizzled_layout_cute = sf_swizzle_layout != SfLayout.layout_linear
        is_sf_8x4_layout_cute = sf_swizzle_layout == SfLayout.layout_8x4

        return mxfp8_quantize_cute_dsl(
            input,
            is_sf_swizzled_layout=is_sf_swizzled_layout_cute,
            alignment=alignment,
            enable_pdl=enable_pdl,
            is_sf_8x4_layout=is_sf_8x4_layout_cute,
        )
    else:
        # backend == "cuda"
        _check_mxfp8_cuda_capability(input.device)
        if enable_pdl is None:
            enable_pdl = device_support_pdl(input.device)
        # SM8x converts to E2M1 and E4M3 in software in its own module; SM100
        # and the host load the module as the other MXFP8 entry points do.
        major = get_compute_capability(input.device)[0] if input.is_cuda else 10
        module = (
            get_mxfp8_quantization_sm100_module("80")
            if major == 8
            else get_mxfp8_quantization_sm100_module()
        )
        x_q, sf = module.mxfp8_quantize_sm100(
            input,
            sf_swizzle_layout,
            alignment,
            enable_pdl,
        )
        return x_q, sf


@functools.cache
def get_mxfp8_grouped_quantization_module():
    """Register the grouped MXFP8 quantization op and its fake (meta) twin.

    Returns a namespace with two implementations:

    - ``mxfp8_grouped_quantize_impl``: the real op, registered via
      ``register_custom_op`` and backed by the cuTile kernel. It quantizes a
      ``[B, M, K]`` batch to MXFP8 with UE8M0 block scales and lays out the
      outputs for the FlashInfer masked grouped GEMM.
    - ``_fake_mxfp8_grouped_quantize``: the metadata-only twin registered via
      ``register_fake_op`` for tracing and shape inference; it allocates
      outputs with the correct shapes, dtypes, and strides without launching
      any kernel.

    The factory is cached so registration happens once. The cuTile kernel is
    arch-independent and compiles lazily on its first launch, so there is no
    module to build and load here.
    """

    @register_custom_op(
        "flashinfer::mxfp8_grouped_quantize",
        mutates_args=("",),
    )
    def mxfp8_grouped_quantize_impl(
        a: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the grouped MXFP8 cuTile quantizer and lay out the outputs for
        the FlashInfer masked grouped GEMM. Assumes inputs are already
        validated by the public ``mxfp8_grouped_quantize`` wrapper.
        """
        from .kernels.cutile.mxfp8_grouped_quantize_cutile import (
            mxfp8_grouped_quantize_cutile,
        )

        b, m, k = a.shape
        padded_k = _round_up(k, 128)
        padded_m = _round_up(m, 128)
        scale_k = padded_k // 32

        if padded_k == k:
            input_tensor = a.contiguous()
        else:
            input_tensor = a.new_zeros((b, m, padded_k))
            input_tensor[:, :, :k] = a

        output = torch.empty(
            (b, m, padded_k),
            dtype=torch.float8_e4m3fn,
            device=a.device,
        )
        output_scales = torch.empty(
            (b, padded_m, scale_k),
            dtype=torch.uint8,
            device=a.device,
        )

        problem_sizes = torch.empty((b, 3), dtype=torch.int32, device=a.device)
        problem_sizes[:, 0] = mask
        problem_sizes[:, 1] = 0
        problem_sizes[:, 2] = padded_k
        group_ids = torch.arange(b, dtype=torch.int32, device=a.device)
        expert_offsets = group_ids * m
        blockscale_offsets = group_ids * padded_m

        mxfp8_grouped_quantize_cutile(
            input_tensor.view(b * m, padded_k),
            problem_sizes,
            expert_offsets,
            blockscale_offsets,
            output.view(b * m, padded_k),
            output_scales,
        )

        output = output.permute(1, 2, 0)
        output_scales = output_scales.view(b, padded_m // 128, scale_k // 4, 32, 4, 4)
        output_scales = output_scales.permute(3, 4, 1, 5, 2, 0)
        return output, output_scales

    @register_fake_op("flashinfer::mxfp8_grouped_quantize")
    def _fake_mxfp8_grouped_quantize(
        a: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Metadata only: allocate empty outputs with the same shapes, dtypes,
        # and (post-permute) strides as the real op without launching cuTile.
        b, m, k = a.shape
        padded_k = _round_up(k, 128)
        padded_m = _round_up(m, 128)
        scale_k = padded_k // 32

        output = torch.empty(
            (b, m, padded_k),
            dtype=torch.float8_e4m3fn,
            device=a.device,
        )
        output_scales = torch.empty(
            (b, padded_m, scale_k),
            dtype=torch.uint8,
            device=a.device,
        )

        output = output.permute(1, 2, 0)
        output_scales = output_scales.view(b, padded_m // 128, scale_k // 4, 32, 4, 4)
        output_scales = output_scales.permute(3, 4, 1, 5, 2, 0)
        return output, output_scales

    return SimpleNamespace(
        mxfp8_grouped_quantize_impl=mxfp8_grouped_quantize_impl,
        _fake_mxfp8_grouped_quantize=_fake_mxfp8_grouped_quantize,
    )


# Generated Cake programs of the grouped MXFP8 quantizer: eight programs per
# input dtype, all writing the same bytes.  Every program reads two-byte
# elements through one bfloat16 pointer (the float16 programs widen with their
# own conversion), so the host selects the program by dtype and shape and
# passes float16 storage as a bfloat16 view.  Each program ships for exact
# compute capability 10.0 (sm_100a) and 10.3 (sm_103a) only.
#
# The row-2D kernel launches one CTA per row and K tile; each CTA reads its
# group's mask word, then its row's blocks.
_CAKE_GROUPED_MXFP8_PROGRAMS: Dict[torch.dtype, CakeProgram] = {
    torch.bfloat16: _CAKE_GROUPED_MXFP8_BF16,
    torch.float16: _CAKE_GROUPED_MXFP8_F16,
}
# The head-window programs are the row-2D kernel with two L2 prefetches: the
# first CTA warms L2 with the mask, and each CTA whose slice of the input
# starts in the first 2 MiB (or 4 MiB) of the input warms L2 with that slice
# as soon as it has issued its mask-word load.  The mask prefetch is a bulk
# prefetch of the mask's address, which must be a multiple of 16 bytes.
_CAKE_GROUPED_MXFP8_HEAD2048_PROGRAMS: Dict[torch.dtype, CakeProgram] = {
    torch.bfloat16: _CAKE_GROUPED_MXFP8_HEAD2048_BF16,
    torch.float16: _CAKE_GROUPED_MXFP8_HEAD2048_F16,
}
_CAKE_GROUPED_MXFP8_HEAD4096_PROGRAMS: Dict[torch.dtype, CakeProgram] = {
    torch.bfloat16: _CAKE_GROUPED_MXFP8_HEAD4096_BF16,
    torch.float16: _CAKE_GROUPED_MXFP8_HEAD4096_F16,
}
# The bulk kernel has the row-2D grid and copies the CTA's blocks to shared
# memory before it reads the mask word, so the two round trips overlap.  It
# moves masked-out rows too, so it serves only problems small enough to be
# bound by the round trips rather than by bandwidth.
_CAKE_GROUPED_MXFP8_BULK_PROGRAMS: Dict[torch.dtype, CakeProgram] = {
    torch.bfloat16: _CAKE_GROUPED_MXFP8_BULK_BF16,
    torch.float16: _CAKE_GROUPED_MXFP8_BULK_F16,
}
# The tiled kernel gives each thread a block of ``ROWS`` rows of its group and
# reads the mask word once for them, so a sparse mask launches a fraction of
# the CTAs that would only read the mask word.  A row of fewer blocks than the
# CTA has threads shares the CTA with ``SUBROWS`` rows side by side.
_CAKE_GROUPED_MXFP8_TILED_PROGRAMS: Dict[torch.dtype, CakeProgram] = {
    torch.bfloat16: _CAKE_GROUPED_MXFP8_TILED_BF16,
    torch.float16: _CAKE_GROUPED_MXFP8_TILED_F16,
}
# The tiled programs below are builds of the same kernel for one K each.  They
# write the same bytes; they differ in the CTA width and in how a thread holds
# a block, computes its scale byte and forms its addresses.
#
# K = 7168: 224-thread CTAs, so a row of 224 blocks is one CTA instead of two
# and the grid has half the CTAs; the scale byte from integer operations.
_CAKE_GROUPED_MXFP8_TILED_WIDE_PROGRAMS: Dict[torch.dtype, CakeProgram] = {
    torch.bfloat16: _CAKE_GROUPED_MXFP8_TILED_WIDE_BF16,
    torch.float16: _CAKE_GROUPED_MXFP8_TILED_WIDE_F16,
}
# K = 4096: 256-thread CTAs, each holding two rows of 128 blocks side by side;
# packed two-byte pairs, the integer scale byte, one row address stepped per
# row and a launch bound of five CTAs per SM.
_CAKE_GROUPED_MXFP8_TILED_K4096_PROGRAMS: Dict[torch.dtype, CakeProgram] = {
    torch.bfloat16: _CAKE_GROUPED_MXFP8_TILED_K4096_BF16,
    torch.float16: _CAKE_GROUPED_MXFP8_TILED_K4096_F16,
}
# K = 2048: 128-thread CTAs with the packed pairs, the integer scale byte and
# the stepped row address.
_CAKE_GROUPED_MXFP8_TILED_K2048_PROGRAMS: Dict[torch.dtype, CakeProgram] = {
    torch.bfloat16: _CAKE_GROUPED_MXFP8_TILED_K2048_BF16,
    torch.float16: _CAKE_GROUPED_MXFP8_TILED_K2048_F16,
}
# Problems of at most this many input bytes take the bulk kernel.
_CAKE_BULK_MAX_INPUT_BYTES = 4 << 20
# Problems of at least this many rows (B * M) take a tiled kernel, at
# _CAKE_TILED_ROWS rows per thread: the one _CAKE_TILED_PROGRAMS_BY_K names
# for K, else the 128-thread one.
_CAKE_TILED_MIN_ROWS = 16384
_CAKE_TILED_ROWS = 2
_CAKE_TILED_PROGRAMS_BY_K: Dict[int, Dict[torch.dtype, CakeProgram]] = {
    7168: _CAKE_GROUPED_MXFP8_TILED_WIDE_PROGRAMS,
    4096: _CAKE_GROUPED_MXFP8_TILED_K4096_PROGRAMS,
    2048: _CAKE_GROUPED_MXFP8_TILED_K2048_PROGRAMS,
}
# Problems of exactly these (B, M, K) that would take the row-2D program take
# a head-window program instead when the mask is 16-byte aligned.
_CAKE_HEAD_PROGRAMS_BY_SHAPE: Dict[
    Tuple[int, int, int], Dict[torch.dtype, CakeProgram]
] = {
    (8, 512, 2048): _CAKE_GROUPED_MXFP8_HEAD2048_PROGRAMS,
    (64, 128, 4096): _CAKE_GROUPED_MXFP8_HEAD4096_PROGRAMS,
}
_CAKE_QUANT_BLOCK = 32
# One block row per M and one grid slice per B: CUDA caps grid.y and grid.z at 65535.
_CAKE_MAX_GRID_YZ = 65535
_CAKE_SCALE_TILE = 128


def _cake_grouped_mxfp8_device_index(device: torch.device) -> int:
    if device.type != "cuda":
        raise RuntimeError(
            f"the Cake grouped MXFP8 backend requires a CUDA device, got {device}"
        )
    return torch.cuda.current_device() if device.index is None else device.index


@functools.cache
def _cake_grouped_mxfp8_capability(device_index: int) -> Tuple[int, int]:
    major, minor = torch.cuda.get_device_capability(device_index)
    return int(major), int(minor)


def _cake_grouped_mxfp8_target(program: CakeProgram, device: torch.device) -> str:
    """The exact compile target of ``program`` on ``device`` (capability cached per device index)."""
    major, minor = _cake_grouped_mxfp8_capability(
        _cake_grouped_mxfp8_device_index(device)
    )
    target = program.target_for((major, minor))
    if target is None:
        raise RuntimeError(
            f"the Cake grouped MXFP8 backend requires exact compute capability 10.0 or 10.3, got {major}.{minor}"
        )
    return target


def is_cake_grouped_mxfp8_quantize_available(
    dtype: torch.dtype, device: torch.device
) -> bool:
    """Whether a generated program serves ``dtype`` on ``device`` (no I/O; the capability query is cached)."""
    program = _CAKE_GROUPED_MXFP8_PROGRAMS.get(dtype)
    if program is None or device.type != "cuda":
        return False
    try:
        _cake_grouped_mxfp8_target(program, device)
    except RuntimeError:
        return False
    return True


def cake_grouped_mxfp8_quantize_program(
    dtype: torch.dtype,
    b: int,
    m: int,
    k: int,
    padded_k: Optional[int] = None,
    mask_aligned: bool = True,
) -> CakeProgram:
    """The program that quantizes ``b`` groups of ``m`` rows of ``k`` elements of
    ``dtype`` into rows of ``padded_k`` codes (default ``round_up(k, 128)``),
    chosen from the shape alone (the host never reads the mask).

    The bulk, tiled and head-window programs take rows padded to
    ``round_up(k, 128)``; a wider padded row keeps the row-2D program, whose CTAs
    past ``k`` read nothing.  ``mask_aligned`` says whether the mask's address is
    a multiple of 16 bytes; the head-window programs need it.
    """
    programs = (
        _CAKE_GROUPED_MXFP8_PROGRAMS,
        _CAKE_GROUPED_MXFP8_BULK_PROGRAMS,
        _CAKE_TILED_PROGRAMS_BY_K.get(k, _CAKE_GROUPED_MXFP8_TILED_PROGRAMS),
    )
    if dtype not in _CAKE_GROUPED_MXFP8_PROGRAMS:
        raise TypeError(f"unsupported Cake grouped MXFP8 input dtype: {dtype}")
    row2d, bulk, tiled = (table[dtype] for table in programs)
    if k < _CAKE_QUANT_BLOCK:
        return row2d
    if padded_k is not None and padded_k != _round_up(k, _CAKE_SCALE_TILE):
        return row2d
    if b * m * k * dtype.itemsize <= _CAKE_BULK_MAX_INPUT_BYTES:
        return bulk
    if b * m >= _CAKE_TILED_MIN_ROWS:
        return tiled
    head_window = _CAKE_HEAD_PROGRAMS_BY_SHAPE.get((b, m, k))
    if head_window is not None and mask_aligned:
        return head_window[dtype]
    return row2d


def _cake_grouped_mxfp8_subrows(program: CakeProgram, blocks_per_row: int) -> int:
    """Rows a CTA of the tiled ``program`` holds side by side: as many as its
    threads cover when a row has fewer blocks than the CTA has threads."""
    threads = program.block[0]
    return threads // blocks_per_row if blocks_per_row < threads else 1


def cake_grouped_mxfp8_quantize_grid(
    program: CakeProgram, b: int, m: int, blocks_per_row: int
) -> Tuple[int, int, int]:
    """Launch grid ``(grid_x, grid_y, grid_z)`` of ``program`` for ``b`` groups of
    ``m`` rows with ``blocks_per_row`` quantization blocks per row.

    One thread per block along x in CTAs of ``program.block[0]`` threads (the
    last CTA of a row is partial when ``blocks_per_row`` is not a multiple of
    the CTA width) and one grid slice per group; one CTA row per M, or, for a
    tiled program (one that takes ``ROWS``), one per ``ROWS * SUBROWS`` rows.
    """
    threads = program.block[0]
    grid_x = (blocks_per_row + threads - 1) // threads
    if "ROWS" not in program.args:
        return (grid_x, m, b)
    rows = _CAKE_TILED_ROWS * _cake_grouped_mxfp8_subrows(program, blocks_per_row)
    return (grid_x, (m + rows - 1) // rows, b)


def cake_grouped_mxfp8_quantize_launch(
    a: torch.Tensor,
    mask: torch.Tensor,
    quantized: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    """Quantize ``a`` ``[B, M, K]`` into the caller-owned ``quantized``
    ``[B, M, padded_K]`` (E4M3) and ``scales`` ``[B, padded_M, padded_K / 32]``
    (UE8M0 bytes in the 128x4 grouped-GEMM layout) on the current stream.

    No allocation, no synchronization; the generated binding checks the tensor
    dtypes, devices and contiguity and the host checks the shapes here, so
    callers pass contiguous tensors of exactly these shapes.  Empty problems
    (``B == 0`` or ``M == 0``) write nothing.
    """
    b, m, k = a.shape
    if b == 0 or m == 0:
        return
    if k % _CAKE_QUANT_BLOCK != 0:
        raise ValueError(f"K must be divisible by {_CAKE_QUANT_BLOCK}, got {k}")
    if m > _CAKE_MAX_GRID_YZ or b > _CAKE_MAX_GRID_YZ:
        raise ValueError(
            f"B and M must not exceed the CUDA grid limit {_CAKE_MAX_GRID_YZ}, got B={b}, M={m}"
        )
    # The binding validates dtype, device, contiguity and scalar ranges; the
    # shapes the kernel's scalars are derived from are validated here.
    quantized_shape = tuple(quantized.shape)
    scales_shape = tuple(scales.shape)
    padded_k = quantized_shape[2] if len(quantized_shape) == 3 else 0
    padded_m = scales_shape[1] if len(scales_shape) == 3 else 0
    if tuple(mask.shape) != (b,):
        raise ValueError(f"mask must have shape [B] = [{b}], got {list(mask.shape)}")
    if (
        quantized_shape != (b, m, padded_k)
        or padded_k % _CAKE_SCALE_TILE
        or padded_k < max(k, _CAKE_SCALE_TILE)
    ):
        raise ValueError(
            "quantized must have shape [B, M, padded_K] with padded_K a positive "
            f"multiple of {_CAKE_SCALE_TILE} and >= K={k}, got {list(quantized_shape)}"
        )
    blocks_per_row = padded_k // _CAKE_QUANT_BLOCK
    if (
        scales_shape != (b, padded_m, blocks_per_row)
        or padded_m % _CAKE_SCALE_TILE
        or padded_m < m
    ):
        raise ValueError(
            "scales must have shape [B, padded_M, padded_K / 32] with padded_M a "
            f"multiple of {_CAKE_SCALE_TILE} and >= M={m}, got {list(scales_shape)}"
        )
    program = cake_grouped_mxfp8_quantize_program(
        a.dtype, b, m, k, padded_k, mask.data_ptr() % 16 == 0
    )
    target = _cake_grouped_mxfp8_target(program, a.device)
    pm_tiles = padded_m // _CAKE_SCALE_TILE
    pk_tiles = padded_k // _CAKE_SCALE_TILE
    grid_x, grid_y, grid_z = cake_grouped_mxfp8_quantize_grid(
        program, b, m, blocks_per_row
    )
    values = dict(
        x=a if a.dtype == torch.bfloat16 else a.view(torch.bfloat16),
        mask=mask,
        quantized=quantized,
        scales=scales.view(b, pm_tiles, pk_tiles, 32, 4, 4),
        M=m,
        K=k,
        PADDED_K=padded_k,
        PM_TILES=pm_tiles,
        PK_TILES=pk_tiles,
        BLOCKS_PER_ROW=blocks_per_row,
        TOTAL_TASKS=b * m * blocks_per_row,
        ROWS=_CAKE_TILED_ROWS,
        SUBROWS=_cake_grouped_mxfp8_subrows(program, blocks_per_row),
        grid_x=grid_x,
        grid_y=grid_y,
        grid_z=grid_z,
    )
    entry = program.entry(target)
    arguments = [values[name] for name in program.args]
    with tvm_ffi.use_torch_stream():
        entry(*arguments)


@functools.cache
def get_cake_mxfp8_grouped_quantization_module():
    """Register the generated Cake grouped MXFP8 op and fake metadata twin."""

    @register_custom_op(
        "flashinfer::cake_mxfp8_grouped_quantize",
        mutates_args=(),
    )
    def cake_mxfp8_grouped_quantize_impl(
        a: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, m, k = a.shape
        padded_k = _round_up(k, 128)
        padded_m = _round_up(m, 128)
        scale_k = padded_k // 32
        output = torch.empty(
            (b, m, padded_k),
            dtype=torch.float8_e4m3fn,
            device=a.device,
        )
        output_scales = torch.empty(
            (b, padded_m, scale_k),
            dtype=torch.uint8,
            device=a.device,
        )
        cake_grouped_mxfp8_quantize_launch(a, mask, output, output_scales)

        output = output.permute(1, 2, 0)
        output_scales = output_scales.view(b, padded_m // 128, scale_k // 4, 32, 4, 4)
        output_scales = output_scales.permute(3, 4, 1, 5, 2, 0)
        return output, output_scales

    @register_fake_op("flashinfer::cake_mxfp8_grouped_quantize")
    def _fake_cake_mxfp8_grouped_quantize(
        a: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return get_mxfp8_grouped_quantization_module()._fake_mxfp8_grouped_quantize(
            a, mask
        )

    return SimpleNamespace(
        cake_mxfp8_grouped_quantize_impl=cake_mxfp8_grouped_quantize_impl,
        _fake_cake_mxfp8_grouped_quantize=_fake_cake_mxfp8_grouped_quantize,
    )


def _mxfp8_grouped_quantize_cake(
    a: torch.Tensor,
    mask: torch.Tensor,
    *,
    backend: Literal["cake"],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatch an already validated request to the generated Cake program."""

    if backend != "cake":
        raise ValueError(f"internal Cake dispatch received backend={backend!r}")
    if not is_cake_grouped_mxfp8_quantize_available(a.dtype, a.device):
        raise RuntimeError(
            "backend='cake' requires float16 or bfloat16 input on a device of "
            f"exact compute capability 10.0 or 10.3; got dtype={a.dtype} on "
            f"{torch.cuda.get_device_name(a.device)}"
        )
    if not a.is_contiguous() or not mask.is_contiguous():
        raise ValueError(
            "backend='cake' requires contiguous a [B, M, K] and mask [B]; pass "
            "a.contiguous() / mask.contiguous() explicitly instead of a view"
        )
    return (
        get_cake_mxfp8_grouped_quantization_module().cake_mxfp8_grouped_quantize_impl(
            a, mask
        )
    )


@flashinfer_api(trace=mxfp8_grouped_quantize_trace)
def mxfp8_grouped_quantize(
    a: torch.Tensor,
    mask: torch.Tensor,
    backend: Literal["cutile", "cake", "cuda"] = "cutile",
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Quantize grouped inputs to MXFP8 with UE8M0 block scales.

    Parameters
    ----------
    a : torch.Tensor
        Input tensor of shape ``[B, M, K]`` with dtype ``float16`` or
        ``bfloat16``.
    mask : torch.Tensor
        Int32 CUDA tensor of shape ``[B]`` with the number of valid rows of
        each group. It is read only on the device, so its values are not
        validated. The ``"cuda"`` backend uses the first ``min(mask[i], M)``
        rows. The ``"cutile"`` and ``"cake"`` backends require
        ``0 <= mask[i] <= M``; with ``mask[i] > M`` the cuTile kernel writes
        out of bounds.
    backend : {``"cutile"``, ``"cake"``, ``"cuda"``}
        Implementation backend. ``"cutile"`` (default) requires the
        ``cuda-tile`` package and ``"cake"`` a generated profile for the exact
        Blackwell architecture. ``"cake"`` and ``"cuda"`` require contiguous
        ``a`` and ``mask``; ``"cuda"`` also requires ``a`` to be 32-byte
        aligned. A failed launch is not retried on another backend.

        Outputs match across backends for finite inputs, including bfloat16
        subnormals, except in blocks whose UE8M0 scale byte is 0 (a bfloat16
        block amax of at most ``448 * 2**-127``): ``"cake"`` quantizes those
        with the reciprocal ``2**127``, while ``"cutile"`` and ``"cuda"``
        write signed-zero payloads.
        ``"cuda"`` quantizes NaN and infinities to 448, as
        :func:`mxfp8_quantize` does; blocks that hold them can differ.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(x_q, sf)`` where ``x_q`` has logical shape
        ``[M, padded_K, B]`` with dtype ``float8_e4m3fn`` and ``sf`` has
        logical shape ``[32, 4, padded_M // 128, 4, padded_K // 128, B]``
        with dtype ``uint8``. ``padded_K`` rounds ``K`` up to a multiple
        of 128 and ``padded_M`` rounds ``M`` up to a multiple of 128. The
        physical layouts are grouped by ``B`` and then permuted to match
        FlashInfer masked grouped GEMM conventions.

        Rows past the valid ones (and their scale factors) are unspecified.
    """

    if backend not in ("cutile", "cake", "cuda"):
        raise ValueError(f"Unsupported backend for mxfp8_grouped_quantize: {backend!r}")
    if a.dim() != 3:
        raise ValueError("a must be a 3D tensor with shape [B, M, K]")
    if not a.is_cuda:
        raise ValueError("a must be a CUDA tensor")
    if a.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("a dtype must be torch.float16 or torch.bfloat16")
    if mask.dim() != 1 or mask.size(0) != a.size(0):
        raise ValueError("mask must be a 1D tensor with one entry per group")
    if mask.dtype != torch.int32:
        raise ValueError("mask dtype must be torch.int32")
    if not mask.is_cuda:
        raise ValueError("mask must be a CUDA tensor")
    if mask.device != a.device:
        raise ValueError("mask must live on the same CUDA device as a")

    if a.size(2) % 32 != 0:
        raise ValueError(f"K must be divisible by 32, got {a.size(2)}")

    major, _ = get_compute_capability(a.device)
    if major < 10:
        raise RuntimeError("mxfp8_grouped_quantize requires SM100 or newer")

    if backend == "cuda":
        if not a.is_contiguous() or not mask.is_contiguous():
            raise ValueError(
                "backend='cuda' requires contiguous a [B, M, K] and mask [B]; pass "
                "a.contiguous() / mask.contiguous() explicitly instead of a view"
            )
        if a.data_ptr() % _MXFP8_EXPERTS_INPUT_ALIGNMENT != 0:
            raise ValueError(
                f"backend='cuda' requires a {_MXFP8_EXPERTS_INPUT_ALIGNMENT}-byte "
                "aligned a; copy an offset view with a.clone()"
            )
        return get_mxfp8_quantization_sm100_module().mxfp8_grouped_quant_sm100(
            a, mask, device_support_pdl(a.device)
        )

    if backend == "cutile":
        if not is_cuda_tile_available():
            raise RuntimeError(
                "mxfp8_grouped_quantize requires the cuTile backend; install "
                "cuda-tile>=1.4.0 and ensure the tileiras compiler is available."
            )
        return get_mxfp8_grouped_quantization_module().mxfp8_grouped_quantize_impl(
            a, mask
        )

    return _mxfp8_grouped_quantize_cake(a, mask, backend="cake")


@flashinfer_api(trace=silu_and_mul_mxfp8_experts_quantize_trace)
def silu_and_mul_mxfp8_experts_quantize(
    a: torch.Tensor,
    mask: torch.Tensor,
    *,
    enable_pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Fused SiLU + mul + MXFP8 quantization with a per-expert row mask.

    Quantizes ``silu(a[..., :K]) * a[..., K:]``, rounded to the input dtype,
    to MXFP8 (E4M3 values, one UE8M0 scale per 32 values). Requires SM100+.
    The outputs are the ``(A, SFA)`` operand of the second
    :func:`flashinfer.gemm.grouped_gemm_nt_masked` of a MoE.

    Parameters
    ----------
    a : torch.Tensor
        Contiguous, 32-byte aligned ``float16`` or ``bfloat16`` tensor of
        shape ``[B, M, 2 * K]``; each row holds the gate values, then the up
        values. ``K`` must be divisible by 32.
    mask : torch.Tensor
        Contiguous int32 CUDA tensor of shape ``[B]``, read on the device.
        Only the first ``min(mask[i], M)`` rows of expert ``i`` are read and
        written.
    enable_pdl : bool, optional
        Whether to enable Programmatic Dependent Launch. Auto-detected from
        the device capability when ``None``.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(x_q, sf)`` in the layout of :func:`mxfp8_grouped_quantize`: ``x_q``
        has logical shape ``[M, padded_K, B]`` with dtype ``float8_e4m3fn``
        and ``sf`` has logical shape
        ``[32, 4, padded_M // 128, 4, padded_K // 128, B]`` with dtype
        ``uint8``, where ``padded_K`` and ``padded_M`` round ``K`` and ``M`` up
        to multiples of 128. Rows past the valid ones (and their scale
        factors) are unspecified.

        NaN and infinities quantize to 448, and the other values of a block
        with an infinity to zero.
    """
    if a.dim() != 3:
        raise ValueError("a must be a 3D tensor with shape [B, M, 2 * K]")
    if not a.is_cuda:
        raise ValueError("a must be a CUDA tensor")
    if a.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("a dtype must be torch.float16 or torch.bfloat16")
    if not a.is_contiguous():
        raise ValueError("a must be contiguous")
    if a.data_ptr() % _MXFP8_EXPERTS_INPUT_ALIGNMENT != 0:
        raise ValueError(
            f"a must be {_MXFP8_EXPERTS_INPUT_ALIGNMENT}-byte aligned; copy an offset view "
            "with a.clone()"
        )
    if a.size(2) % 64 != 0:
        raise ValueError(
            f"a last dim must be 2 * K with K divisible by 32, got {a.size(2)}"
        )
    if mask.dim() != 1 or mask.size(0) != a.size(0):
        raise ValueError("mask must be a 1D tensor with one entry per expert")
    if mask.dtype != torch.int32:
        raise ValueError("mask dtype must be torch.int32")
    if mask.device != a.device:
        raise ValueError("mask must live on the same CUDA device as a")
    if not mask.is_contiguous():
        raise ValueError("mask must be contiguous")

    major, _ = get_compute_capability(a.device)
    if major < 10:
        raise RuntimeError(
            "silu_and_mul_mxfp8_experts_quantize requires SM100 or newer"
        )
    if enable_pdl is None:
        enable_pdl = device_support_pdl(a.device)

    return (
        get_mxfp8_quantization_sm100_module().silu_and_mul_mxfp8_experts_quantize_sm100(
            a, mask, enable_pdl
        )
    )


@flashinfer_api
def mxfp8_dequantize_host(
    input: torch.Tensor,
    scale_tensor: torch.Tensor,
    is_sf_swizzled_layout: bool = True,
    sf_swizzle_layout: Optional[SfLayout] = None,
) -> torch.Tensor:
    r"""Host-side dequantization of an MxFP8 tensor back to float32.

    Performs dequantization by converting a packed FP8 tensor in MxFP8
    format back to float values using the associated scale factors.

    Parameters
    ----------
    input : torch.Tensor
        Packed FP8 tensor in MxFP8 format of shape ``[M, K]`` with dtype
        ``FLOAT8_E4M3``.
    scale_tensor : torch.Tensor
        Scale-factor tensor (shape depends on layout and ``sf_vec_size``).
    is_sf_swizzled_layout : bool
        Whether the scale factors are stored in the swizzled layout.
        Defaults to ``True``.
    sf_swizzle_layout : SfLayout, optional
        Explicit swizzle layout for scale factors; when supplied this
        overrides ``is_sf_swizzled_layout``.  Options are
        :attr:`SfLayout.layout_128x4` and :attr:`SfLayout.layout_linear`.

    Returns
    -------
    torch.Tensor
        Dequantized float tensor of shape ``[M, K]`` with dtype
        ``float32``.
    """

    if sf_swizzle_layout is None:
        sf_swizzle_layout = (
            SfLayout.layout_128x4 if is_sf_swizzled_layout else SfLayout.layout_linear
        )
    return get_mxfp8_quantization_sm100_module().mxfp8_dequantize_host_sm100(
        input,
        scale_tensor,
        sf_swizzle_layout,
    )


@flashinfer_api
def per_token_group_quant_8bit(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dst_dtype: Optional[torch.dtype] = None,
    column_major_scales: bool = False,
    scale_tma_aligned: bool = False,
    scale_ue8m0: bool = False,
    backend: Literal["auto", "specialized", "cutile", "cuda"] = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Per-token group 8-bit quantization (FP8 or INT8).

    Quantizes ``x`` along its last dimension in contiguous groups of
    ``group_size`` elements, producing a quantized tensor and a per-group scale
    tensor. This is the per-token-group quantization used by block-scaled FP8 /
    INT8 GEMM paths (e.g. DeepGEMM-style grouped quantization).

    Parameters
    ----------
    x : torch.Tensor
        Input tensor to quantize; the last dimension must be a multiple of
        ``group_size``.
    group_size : int
        Number of elements per quantization group (along the last dimension).
    eps : float
        Epsilon for numerical stability when computing per-group scales.
    dst_dtype : Optional[torch.dtype]
        Quantized output dtype (``torch.float8_e4m3fn`` or ``torch.int8``).
        Defaults to ``torch.float8_e4m3fn``.
    column_major_scales : bool
        If ``True``, return the scale tensor in column-major (Fortran) memory
        layout. The logical shape is unchanged.
    scale_tma_aligned : bool
        If ``True``, pad the scale tensor's leading dimension for TMA alignment.
    scale_ue8m0 : bool
        If ``True``, encode scales in the UE8M0 format (Blackwell / sm100+).
    backend : str
        Implementation backend, keyword ``"auto"`` by default. ``"auto"``
        behaves exactly like the stock ``"cutile"`` route except that, on
        sm90 with the optional ``nvidia-cutlass-dsl`` runtime installed and
        the call in the default form (2D contiguous bf16 input,
        ``group_size=128``, ``float8_e4m3fn`` output, row-major scales), it
        dispatches to a specialized CuTe-DSL kernel gated by the packaged
        allowlist ``ptgq_fp8_g128_sm90_dispatch.json``. It matches stock
        scale rounding, but finite FP8 payloads can differ near rounding
        boundaries. Warm the op up once before
        CUDA graph capture: a not-yet-compiled variant cannot JIT under
        capture, so ``"auto"`` records the stock ``cutile`` kernel into the
        graph (fallback reason ``capturing_before_jit``) and
        ``"specialized"`` raises. A JIT or launch failure in ``"auto"`` outside
        capture disables the specialized path for the rest of the process, so later
        ``"auto"`` calls skip the compile attempt. ``"specialized"``
        requests that kernel explicitly;
        a call it cannot serve (off-contract, kill switch, JIT or launch
        failure) raises ``NotImplementedError`` with the refusal reason
        (also recorded in the module's fallback stats) — an explicitly
        selected backend never falls back; only ``"auto"`` routes around a
        refusal. ``"cutile"`` and
        ``"cuda"`` are never rerouted: ``"cutile"`` always runs the stock
        cuda.tile Python backend, and ``"cuda"`` always runs the stock
        register-resident native CUDA kernel (``group_size=128`` with
        FP16/BF16 input). Setting ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1``
        (or, deprecated for one release,
        ``FLASHINFER_DISABLE_PER_TOKEN_GROUP_QUANT_CUTE_DSL=1``) disables the
        specialized kernel: ``"auto"`` keeps the stock paths, explicit
        ``"specialized"`` raises. The stock backends compute the scale with
        IEEE float32 division and, for ``dst_dtype=torch.int8``, round half
        up (``floor(x + 0.5)``); the specialized kernel computes the scale with IEEE division
        by 448 and multiplies inputs by the correctly rounded reciprocal
        of that scale, matching the stock scale-rounding contract.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(x_q, x_s)``: the quantized tensor (same shape as ``x``) and the
        per-group scale tensor of shape ``(*x.shape[:-1], x.shape[-1] // group_size)``.
    """
    if dst_dtype is None:
        dst_dtype = torch.float8_e4m3fn

    if backend not in PER_TOKEN_GROUP_QUANT_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected one of "
            f"{PER_TOKEN_GROUP_QUANT_BACKENDS}"
        )

    if backend in ("auto", "specialized"):
        eligible, reason = use_per_token_group_quant_specialized(
            x,
            group_size,
            dst_dtype,
            column_major_scales,
            scale_tma_aligned,
            scale_ue8m0,
        )
        if backend == "auto" and eligible:
            if _ptgq_specialized_dispatch_table() is None:
                eligible, reason = False, "no_dispatch_table"
        if eligible:
            try:
                from .kernels.cute_dsl.per_token_group_quant_8bit_cute_dsl import (
                    per_token_group_quant_fp8_g128_cute_dsl,
                )

                out = per_token_group_quant_fp8_g128_cute_dsl(x, eps)
                _ptgq_stats["backend_dispatches"]["specialized"] += 1
                return out
            except Exception as exc:
                cold = isinstance(exc, _ColdJITDuringCapture)
                reason = "capturing_before_jit" if cold else "jit_or_launch_failure"
                if backend == "specialized":
                    # An explicitly selected backend never falls back.
                    _ptgq_record_fallback(reason)
                    raise NotImplementedError(
                        "per_token_group_quant_8bit backend='specialized' "
                        f"failed ({reason}: {type(exc).__name__}); "
                        "an explicitly selected backend never falls back — "
                        "use backend='auto', 'cutile' or 'cuda'"
                    ) from exc
                import logging

                if cold:
                    # A not-yet-compiled variant refuses to JIT under CUDA
                    # graph capture; the graph then records the stock cutile
                    # kernel, under a dedicated reason so the substitution is
                    # observable. Warm the op up once before capture to
                    # record the specialized kernel instead.
                    logging.getLogger(__name__).warning(
                        "specialized per_token_group_quant_8bit variant is not "
                        "compiled and cannot JIT under CUDA graph capture; the "
                        "graph records the stock cutile backend (warm the op "
                        "up once before capture to record the specialized "
                        "kernel)"
                    )
                else:
                    global _ptgq_specialized_failed
                    with torch.cuda.device(x.device):
                        if not torch.cuda.is_current_stream_capturing():
                            _ptgq_specialized_failed = True
                    logging.getLogger(__name__).warning(
                        "specialized per_token_group_quant_8bit kernel failed; "
                        "falling back to the stock cutile backend",
                        exc_info=True,
                    )
        _ptgq_record_fallback(reason)
        if backend == "specialized":
            # An explicitly selected backend never falls back: refuse loudly
            # with the reason; only "auto" routes to the stock paths.
            raise NotImplementedError(
                "per_token_group_quant_8bit backend='specialized' cannot "
                f"serve this call ({reason}); an explicitly selected backend "
                "never falls back — use backend='auto', 'cutile' or 'cuda'"
            )
        if reason == "capturing_before_jit":
            # Record cuTile on the input's capturing stream even if the caller
            # has another device current when the specialized guard unwinds.
            with torch.cuda.device(x.device):
                return per_token_group_quant_8bit(
                    x,
                    group_size,
                    eps,
                    dst_dtype,
                    column_major_scales,
                    scale_tma_aligned,
                    scale_ue8m0,
                    backend="cutile",
                )
        backend = "cutile"

    _ptgq_stats["backend_dispatches"]["stock"] += 1
    if backend == "cutile":
        from .kernels.cutile.per_token_group_quant_8bit_cutile import (
            per_token_group_quant_8bit_cutile,
        )

        return per_token_group_quant_8bit_cutile(
            x,
            group_size,
            eps=eps,
            dst_dtype=dst_dtype,
            column_major_scales=column_major_scales,
            scale_tma_aligned=scale_tma_aligned,
            scale_ue8m0=scale_ue8m0,
        )

    if backend == "cuda":
        return _per_token_group_quant_8bit_cuda(
            x,
            group_size,
            eps,
            dst_dtype,
            column_major_scales,
            scale_tma_aligned,
            scale_ue8m0,
        )

    raise ValueError(f"Unsupported backend for per_token_group_quant_8bit: {backend!r}")


def mxfp8_quantize_bshd(
    x: torch.Tensor, backend: Literal["cuda", "cute-dsl"] = "cuda"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[B, S, H, D]`` attention operand to MXFP8 for the PrimTS
    context kernel.

    The data stays in ``[B, S, H, D]`` order, so the rows are quantized in
    place of any transpose. The scales come back as the kernel's
    ``[B, H, tiles, 128, 4]`` byte atoms, one per 128-token tile and head with
    one E8M0 scale per 32 channels, in the 128x4 order of the block-scaled
    tensor-core instruction. ``S`` is padded to whole tiles with zero scales.

    Parameters
    ----------
    x : torch.Tensor
        Half-precision ``[B, S, H, D]`` tensor with ``D`` a multiple of 32.
    backend : {"cuda", "cute-dsl"}
        Quantizer backend, as for :func:`mxfp8_quantize`.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(data, scales)``, the ``float8_e4m3fn`` data in the input layout and
        the ``[B, H, tiles, 128, 4]`` uint8 scale atoms.
    """
    batch_size, seq_len, num_heads, head_dim = x.shape
    data, scales = mxfp8_quantize(
        x.reshape(batch_size * seq_len * num_heads, head_dim),
        is_sf_swizzled_layout=False,
        backend=backend,
    )
    tiles = (seq_len + 127) // 128
    scales = scales.view(batch_size, seq_len, num_heads, head_dim // 32)
    scales = torch.nn.functional.pad(
        scales.permute(0, 2, 1, 3), (0, 0, 0, tiles * 128 - seq_len)
    )
    # Row r of a tile sits at byte 16 * (r % 32) + 4 * (r // 32) + block.
    scales = scales.reshape(batch_size, num_heads, tiles, 4, 32, head_dim // 32)
    return data.view(x.shape), scales.permute(0, 1, 2, 4, 3, 5).reshape(
        batch_size, num_heads, tiles, 128, 4
    )
