# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Canonical gate/up weight storage and Hopper online load configuration.

The FP8 modes retain the existing paired gate/up scale blocks. They do not
reinterpret scales as contiguous canonical N128 blocks or requantize weights.
"""

HOPPER_FC1_WEIGHT_LAYOUTS = ("interleaved", "canonical_tma")


def bf16_gy1_storage_cols(intermediate):
    """One G64/U64 buffer, including the zero-filled final group."""
    return 2 * ((intermediate + 63) // 64) * 64


def bf16_gy1_to_interleave8(tensor, group, intermediate=None):
    """Reference-only inverse permutation; omit padded channels, preserve bits."""
    if group == 8:
        return tensor
    if intermediate is None:
        intermediate = tensor.shape[-1] // 2
    if group != 64 or tensor.shape[-1] != bf16_gy1_storage_cols(intermediate):
        raise ValueError("G64/U64 storage must include the complete padded final group")
    import torch
    col = torch.arange(2 * intermediate, device=tensor.device)
    index = (col // 128) * 128 + ((col // 8) % 2) * 64 + ((col // 16) % 8) * 8 + col % 8
    return tensor.index_select(-1, index)


def configure_fc1_weight_layout(kernel, layout: str) -> None:
    """Configure offline interleave8 or canonical TMA before compilation.

    Canonical weights are gathered into the same interleave8 shared layout;
    the persistent launch, activation and quantization paths stay unchanged.
    """
    if layout not in HOPPER_FC1_WEIGHT_LAYOUTS:
        raise ValueError(f"fc1_weight_layout must be one of {HOPPER_FC1_WEIGHT_LAYOUTS}, got {layout!r}")
    group = {"interleaved": 0, "canonical_tma": 8}[layout]
    if group:
        if "_bwd" in type(kernel).__module__:
            raise ValueError("use set_no_weight_interleave for backward weights")
        shape = getattr(kernel, "static_expert_shape", None)
        if shape is None:
            raise ValueError("canonical FC1 weight layouts require static_expert_shape")
        if shape[1] % (2 * group):
            raise ValueError("FC1 gate/up width must be divisible by twice the layout group")
    # Store the selected mode on the kernel, so compilation does not depend on
    # mutable process environment.
    kernel.fc1_gateup_group = group


def fc1_weight_for_reference(weight, layout: str):
    """Adapt a canonical benchmark fixture to the existing interleave8 oracle.

    Only the reference view is copied; the kernel's payload and scale buffers
    stay untouched. Reorder bytes so FP8 values are never requantized.
    """
    if layout not in HOPPER_FC1_WEIGHT_LAYOUTS:
        raise ValueError(f"unknown FC1 weight layout: {layout!r}")
    if layout == "interleaved":
        return weight
    import torch
    width = weight.shape[-1]
    if width % 16:
        raise ValueError("FC1 gate/up width must be divisible by 16")
    row = torch.arange(width, device=weight.device)
    perm = (row // 16) * 8 + row % 8 + (row % 16 // 8) * (width // 2)
    raw = weight.transpose(-1, -2).contiguous().view(torch.uint8)
    return raw.index_select(-2, perm).view(weight.dtype).transpose(-1, -2)


def configure_no_weight_interleave(kernel, enabled: bool = False) -> None:
    """Select canonical storage before compilation; no payload conversion here."""
    enabled = bool(enabled)
    if "_bwd" not in type(kernel).__module__:
        configure_fc1_weight_layout(kernel, "canonical_tma" if enabled else "interleaved")
    kernel.no_weight_interleave = enabled


def add_no_weight_interleave_argument(parser) -> None:
    parser.add_argument(
        "--no_weight_interleave", "--no-weight-interleave", action="store_true", default=False,
        help="Use canonical [gate; up] W1 storage and reorder online; disabled by default.",
    )


def normalize_weight_layout_args(args) -> None:
    """Keep both CLI spellings on the same payload-preserving preparation path."""
    if args.fc1_weight_layout not in HOPPER_FC1_WEIGHT_LAYOUTS:
        raise ValueError(f"Unknown FC1 weight layout: {args.fc1_weight_layout!r}")
    args.no_weight_interleave = args.no_weight_interleave or args.fc1_weight_layout == "canonical_tma"
    args.fc1_weight_layout = "canonical_tma" if args.no_weight_interleave else "interleaved"


def permute_gateup_weight_bytes(weight, axis: int, *, canonical: bool):
    """Fixture/reference adapter preserving dtype bytes and dense stride order.

    No quantization/scaling. Production kernels consume the supplied storage
    directly; this helper only prepares equivalent benchmark/reference inputs.
    """
    import torch
    axis %= weight.ndim
    width = weight.shape[axis]
    if width % 16:
        raise ValueError("gate/up width must be divisible by 16")
    row = torch.arange(width, device=weight.device)
    perm = (row // 16) * 8 + row % 8 + (row % 16 // 8) * (width // 2)
    if canonical:
        perm = torch.argsort(perm)
    # Move axes into their physical dense order before reinterpreting bytes.
    # In particular, a K-major FP8 W1T must remain K-major after permutation.
    order = sorted(range(weight.ndim), key=lambda i: -abs(weight.stride(i)))
    physical = weight.permute(order).contiguous()
    mapped_axis = order.index(axis)
    raw = physical.view(torch.uint8)
    if mapped_axis == weight.ndim - 1 and weight.element_size() != 1:
        perm = (perm[:, None] * weight.element_size()
                + torch.arange(weight.element_size(), device=weight.device)).reshape(-1)
    copied = raw.index_select(mapped_axis, perm).view(weight.dtype)
    inverse_order = [order.index(i) for i in range(weight.ndim)]
    return copied.permute(inverse_order)


def fp8_gy1_to_interleave8(tensor, layout="g8"):
    """Reference-only inverse permutation; no FP8 arithmetic or scale change."""
    if layout == "g8":
        return tensor
    if layout != "g64":
        raise ValueError(f"unknown FP8 GY1 layout: {layout!r}")
    import torch
    width = tensor.shape[-1]
    if width % 128 or tensor.element_size() != 1:
        raise ValueError("G64/U64 GY1 requires complete 128-byte scale blocks")
    j = torch.arange(width, device=tensor.device)
    index = (j // 128) * 128 + ((j // 8) % 2) * 64 + ((j // 16) % 8) * 8 + j % 8
    return tensor.view(torch.uint8).index_select(-1, index).view(tensor.dtype)
