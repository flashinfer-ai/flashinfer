"""Stage MXFP8 activations and routing into the NVLinkOneSided MegaMoE workspace.

The Sentinel dispatch arms every landing byte with ``0xFF`` and treats a row
as arrived once none of its bytes is ``0xFF``, so staging rewrites the only
inputs that could collide with the sentinel: an E4M3 ``0xFF`` (a negative NaN)
becomes ``0x7F`` (NaN) and a UE8M0 ``0xFF`` (a NaN scale) becomes ``0xFE``.
"""

from __future__ import annotations

import torch

from ......core.validation.common import (
    MoEEpConfigError,
    validate_mega_forward_inputs,
)

_SF_VEC = 32


def validate_forward_inputs(t, fleet_params, *, top_k: int, quantize_input: bool):
    """Metadata checks; callers provide unique expert IDs per row (-1 masks a route)."""
    for name in (
        "fc1_alpha",
        "fc2_alpha",
        "fc1_norm_const",
        "fc1_activation_per_token_scale",
    ):
        if getattr(t, name) is not None:
            raise MoEEpConfigError(
                f"the MXFP4-weight NVLinkOneSided MegaMoE does not accept {name}"
            )
    if t.hidden_states.ndim != 2 or t.topk_ids.ndim != 2 or t.topk_weights.ndim != 2:
        raise MoEEpConfigError("hidden_states and routing tensors must be 2D")
    prestaged_rows = getattr(t, "_prestaged_rows", None)
    if (
        getattr(t, "_prestaged_workspace", None) is not None
        and prestaged_rows is not None
    ):
        if t.topk_ids.shape != (prestaged_rows, top_k):
            raise MoEEpConfigError(
                f"prestaged topk_ids must have shape ({prestaged_rows}, {top_k}), "
                f"got {tuple(t.topk_ids.shape)}"
            )
        topk_ids_for_check = t.topk_ids[: t.num_tokens]
    else:
        topk_ids_for_check = t.topk_ids
    validate_mega_forward_inputs(
        t.hidden_states,
        topk_ids_for_check,
        t.topk_weights,
        fleet_params,
        top_k=top_k,
        quantize_input=quantize_input,
        scales=t.scales,
    )
    if t.topk_ids.dtype not in (torch.int32, torch.int64):
        raise MoEEpConfigError(
            f"topk_ids must be int32 or int64, got {t.topk_ids.dtype}"
        )
    if t.topk_weights.dtype != torch.float32:
        raise MoEEpConfigError(
            f"topk_weights must be float32, got {t.topk_weights.dtype}"
        )
    tensors = [t.hidden_states, t.topk_ids, t.topk_weights]
    if quantize_input:
        if t.hidden_states.dtype != torch.bfloat16:
            raise MoEEpConfigError("quantize_input=True requires BF16 hidden_states")
    else:
        if t.hidden_states.dtype != torch.float8_e4m3fn:
            raise MoEEpConfigError(
                "pre-quantized hidden_states must be float8_e4m3fn, got "
                f"{t.hidden_states.dtype}"
            )
        sf_cols = fleet_params.token_hidden_size // _SF_VEC
        scales = t.scales
        if (
            scales.ndim != 2
            or scales.shape[0] != t.hidden_states.shape[0]
            or scales.shape[1] < sf_cols
        ):
            raise MoEEpConfigError(
                f"scales must have shape [num_tokens, >= {sf_cols}], got "
                f"{tuple(scales.shape)}"
            )
        if scales.dtype not in (torch.float8_e8m0fnu, torch.uint8):
            raise MoEEpConfigError(
                f"scales must be E8M0 (float8_e8m0fnu or uint8), got {scales.dtype}"
            )
        tensors.append(scales)
    device = torch.device("cuda", torch.cuda.current_device())
    if any(tensor.device != device for tensor in tensors):
        raise MoEEpConfigError("MegaMoE inputs must be on the current CUDA device")


def stage_inputs(t, workspace, *, quantize_input: bool) -> None:
    """Write activations, scales and routing for ``t.num_tokens`` rows.

    Rows past the token count, up to the rows the selected tactic reads
    (``selected_rows``), are masked (``topk_idx = -1``) so a smaller batch
    never dispatches rows a previous batch left behind. With a shared
    expert the scales also go to its scale plane, the selected tactic's
    (``select_tactic``), and that tactic's shared routing records and scores
    are written, which a larger tactic of its region may have overwritten.
    One CuTe DSL launch (``staging_kernel``) quantizes BF16 inputs or copies
    pre-quantized ones, stages the routing and writes the shared rows; it
    writes the shared expert's scale plane for the live rows only, since the
    shared expert's outputs past the token count are never read. Layouts the
    kernel does not take stage through the Torch sequence below, with the same
    bytes.
    """
    from ......kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend.kernel_helpers import (
        quantize_mxfp8_block32,
    )
    from .staging_kernel import stage

    num_tokens = t.hidden_states.shape[0]
    sf_cols = workspace.config.hidden // _SF_VEC
    if stage(
        t.hidden_states,
        None if quantize_input else t.scales,
        t.topk_ids,
        t.topk_weights,
        workspace,
        quantize=quantize_input,
    ):
        workspace.note_staged_tokens(num_tokens)
        return
    if num_tokens:
        data = workspace.x[:num_tokens].view(torch.uint8)
        scales = workspace.x_sf[:num_tokens, :sf_cols].view(torch.uint8)
        if quantize_input:
            q, sf = quantize_mxfp8_block32(t.hidden_states, torch.float8_e4m3fn)
            data.copy_(q.view(torch.uint8))
            # The quantizer clamps scale codes to [1, 254]: none is 0xFF.
            scales.copy_(sf.view(torch.uint8))
        else:
            data.copy_(t.hidden_states.view(torch.uint8))
            scales.copy_(t.scales[:, :sf_cols].view(torch.uint8))
            scales.masked_fill_(scales == 0xFF, 0xFE)
        data.masked_fill_(data == 0xFF, 0x7F)
        workspace.topk_idx[:num_tokens].copy_(t.topk_ids)
        workspace.topk_weights[:num_tokens].copy_(t.topk_weights)
    workspace.topk_idx[num_tokens : workspace.selected_rows].fill_(-1)
    if workspace.config.shared_expert is not None:
        workspace.stage_shared_expert_scales()
        workspace.stage_shared_expert_rows()
    workspace.note_staged_tokens(num_tokens)
