"""Input validation and staging for replicated MXFP8 MegaMoE experts."""

from __future__ import annotations

import os
from functools import cache

from ....core.validation.common import MoEEpConfigError


def validate_shared_inputs(config, tensors, fleet, *, quantize_input):
    shared = config.shared_expert
    x, sf = (
        getattr(tensors, "shared_hidden_states", None),
        getattr(tensors, "shared_scales", None),
    )
    if shared is None:
        if x is not None or sf is not None:
            raise MoEEpConfigError("shared inputs require shared_expert configuration")
        return
    import torch

    if x is None and sf is not None:
        raise MoEEpConfigError("shared_scales requires shared_hidden_states")
    if x is None:
        routed_kind = getattr(config, "kind", "nvfp4")
        compatible = routed_kind == shared.kind or (
            routed_kind == "mxfp4_mxfp8" and shared.kind == "mxfp8_e4m3"
        )
        if not quantize_input and not compatible:
            raise MoEEpConfigError(
                "provide shared_hidden_states when routed inputs use a different quantized format"
            )
        x, sf = tensors.hidden_states, None if quantize_input else tensors.scales
        if (
            sf is not None
            and sf.ndim == 2
            and sf.shape[1] > fleet.token_hidden_size // 32
        ):
            sf = sf[:, : fleet.token_hidden_size // 32]
    dtype = torch.float8_e4m3fn if shared.kind == "mxfp8_e4m3" else torch.float8_e5m2
    if (
        x.shape != (tensors.num_tokens, fleet.token_hidden_size)
        or x.device != tensors.hidden_states.device
    ):
        raise MoEEpConfigError(
            "shared input must match live rows, hidden size and routed device"
        )
    if x.dtype == torch.bfloat16:
        if sf is not None:
            raise MoEEpConfigError("BF16 shared input does not take scales")
    elif (
        x.dtype != dtype
        or sf is None
        or sf.dtype not in (torch.float8_e8m0fnu, torch.uint8)
        or sf.shape != (tensors.num_tokens, fleet.token_hidden_size // 32)
        or sf.device != x.device
    ):
        raise MoEEpConfigError(
            "prequantized shared input requires matching MXFP8 data and row-major E8M0 scales"
        )


@cache
def _shared_bf16_stager():
    import torch

    from flashinfer.utils import version_at_least

    # Torch added the saturating CUDA E4M3 cast in 2.12 for CUDA 13 builds.
    if not (
        version_at_least(torch.__version__, "2.12")
        and version_at_least(torch.version.cuda or "0", "13.0")
    ):
        return None
    # Triton remains optional for the existing shared-expert path.
    try:
        from flashinfer.quantization.mxfp8_shared_staging import (
            stage_shared_bf16,
        )
    except ModuleNotFoundError as error:
        if error.name == "triton":
            return None
        raise
    return stage_shared_bf16


def stage_shared_inputs(tensors, workspace, *, quantize_input, quantize, block_scales):
    shared = workspace.config.shared_expert
    if shared is None:
        return
    import torch

    x, sf = (
        getattr(tensors, "shared_hidden_states", None),
        getattr(tensors, "shared_scales", None),
    )
    count = tensors.num_tokens
    if x is None:
        x, sf = tensors.hidden_states, None if quantize_input else tensors.scales
    elif x.shape[0] != count or (sf is not None and sf.shape[0] != count):
        # The layer caches validation by layout across changing live row counts.
        raise MoEEpConfigError("shared inputs and scales must match live token rows")
    # The fused launch pads grid.y to 128 rows and uses int32 offsets.
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[-1] % 128 == 0
        and shared.kind == "mxfp8_e4m3"
        and os.environ.get("FLASHINFER_MEGA_FUSED_STAGE", "1") != "0"
        and workspace.shared_x.shape[0] <= 65_535 // 128 * 128
        and workspace.shared_x.numel() <= 2**31
        and workspace.shared_x_sf.numel() <= 2**31
    ):
        stage = _shared_bf16_stager()
        if stage is not None:
            stage(x, workspace)
            return

    if tensors.num_tokens and x.dtype == torch.bfloat16:
        dtype = (
            torch.float8_e4m3fn if shared.kind == "mxfp8_e4m3" else torch.float8_e5m2
        )
        x, sf = quantize(x, dtype)
    # The dense shared GEMMs cover capacity, including rows outside the routed
    # live extent. Clear those rows and every scale-padding byte on each replay.
    workspace.shared_x.view(torch.uint8).zero_()
    workspace.shared_x_sf_linear.view(torch.uint8).zero_()
    if count:
        workspace.shared_x[:count].view(torch.uint8).copy_(x.view(torch.uint8))
        linear = workspace.shared_x_sf_linear[:count].view(torch.uint8)
        if sf.shape[1] != linear.shape[1]:
            sf = sf[:, : linear.shape[1]]
        linear.copy_(sf.view(torch.uint8))
    workspace.shared_x_sf.view(torch.uint8).copy_(
        block_scales(workspace.shared_x_sf_linear.view(torch.uint8))
    )
