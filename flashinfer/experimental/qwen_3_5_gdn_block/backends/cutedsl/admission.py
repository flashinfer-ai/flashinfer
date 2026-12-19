# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Admission of the cutedsl backend: which device, geometry and step shapes its kernel serves.

Imports torch and FlashInfer's CuTe DSL presence probe only, never the kernel; the probe looks for
``cutlass.experimental``, which the kernel imports. The rules mirror ``gdn.py`` (cited per rule); ``runner.py``
re-checks them against the kernel module at plan time.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch

from ...support import Qwen35GdnDecline, Qwen35GdnGeometry, device_cc

SUPPORTED_CC = (10, 0)
#: gdn.NUM_HEADS_QK, HEAD_DIM, CONV_WIDTH
FIXED_GEOMETRY = {
    "num_k_heads": 16,
    "head_k_dim": 128,
    "head_v_dim": 128,
    "conv_kernel": 4,
}
#: V-head counts the kernel serves: 16 R, with R = 2 or 3 V heads per K head
NUM_V_HEADS = (32, 48)
#: the BA GEMV's step (gdn.BA_STEP_ELEMENTS); the ba-input kernel (b and a precomputed) reads no hidden
D_MODEL_MULTIPLE = 256
#: tokens the load warp's slot table holds (gdn.MAX_TOKENS)
DECODE_MAX_BATCH_SIZE = 128
#: conv pool columns (gdn.CONV_STATE_LEN)
CONV_STATE_LEN = FIXED_GEOMETRY["conv_kernel"] - 1


def support(
    device,
    geometry: Qwen35GdnGeometry,
    form: str,
    requests: Optional[int],
    tokens_per_request: Optional[int],
    ba_input: bool = False,
) -> Optional[Qwen35GdnDecline]:
    """The cutedsl backend's support function (the registry's ``support_fn``); ``ba_input``: b and a precomputed
    (the ba-input kernel)."""
    off = {
        k: getattr(geometry, k)
        for k, v in FIXED_GEOMETRY.items()
        if getattr(geometry, k) != v
    }
    if (
        off
        or geometry.num_v_heads not in NUM_V_HEADS
        or (not ba_input and geometry.d_model % D_MODEL_MULTIPLE)
    ):
        return Qwen35GdnDecline(
            "geometry",
            "cutedsl serves 16 K heads, head dims 128, conv kernel 4, 32 or 48 V heads and (unless b and a come "
            f"precomputed) d_model a multiple of {D_MODEL_MULTIPLE}; got num_v_heads={geometry.num_v_heads}, "
            f"d_model={geometry.d_model}, other differences {off}",
        )
    cc = device_cc(device)
    if cc != SUPPORTED_CC:
        found = "no CUDA device" if cc is None else f"SM{cc[0]}{cc[1]}"
        return Qwen35GdnDecline(
            "device", f"cutedsl targets SM100 (cc 10.0) only; found {found}"
        )
    from flashinfer.cute_dsl.availability import is_cute_dsl_experimental_available

    if not is_cute_dsl_experimental_available():
        return Qwen35GdnDecline(
            "dsl",
            "cutedsl needs nvidia-cutlass-dsl with cutlass.experimental (validated with 4.8.0); install or upgrade "
            "nvidia-cutlass-dsl",
        )
    if form != "decode":
        return Qwen35GdnDecline(
            "shape", f"cutedsl serves the decode form only; got form={form!r}"
        )
    if requests is not None and requests > DECODE_MAX_BATCH_SIZE:
        return Qwen35GdnDecline(
            "shape",
            f"cutedsl's slot table holds a batch size of at most {DECODE_MAX_BATCH_SIZE}; got requests={requests}",
        )
    return None


def _conv_layout_ok(conv_state: torch.Tensor) -> bool:
    """gdn.conv_layout_of is not None: dim-first or channel-last, 16-byte aligned for the bulk copies."""
    slot_stride, channel_stride, tap_stride = conv_state.stride()
    if conv_state.data_ptr() % 16 or slot_stride % 8:
        return False
    return (channel_stride == CONV_STATE_LEN and tap_stride == 1) or (
        channel_stride == 1 and tap_stride % 8 == 0
    )


def binding(tensors: Mapping[str, Any]) -> Optional[Qwen35GdnDecline]:
    """The registry's ``binding_fn``: a decline for call tensors the runner refuses (``out_bf16``, a zero row
    stride) or the kernel cannot read (a conv pool in neither layout), so ``backend=None`` passes over cutedsl."""
    if tensors.get("out_bf16") is not None:
        return Qwen35GdnDecline(
            "argument",
            "cutedsl writes one output; out_bf16 needs a backend that writes both",
        )
    for name in ("qkv", "z", "ba"):
        t = tensors.get(name)
        if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.stride(0) == 0:
            return Qwen35GdnDecline(
                "argument", f"cutedsl: {name} needs a nonzero row stride"
            )
    conv = tensors.get("conv_state")
    if isinstance(conv, torch.Tensor) and conv.dim() == 3 and not _conv_layout_ok(conv):
        return Qwen35GdnDecline(
            "argument",
            f"cutedsl reads a conv pool dim-first or channel-last, 16-byte aligned; got strides {list(conv.stride())}",
        )
    return None
