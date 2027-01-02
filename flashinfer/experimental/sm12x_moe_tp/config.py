# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Configuration, fixed plans, and prepared weight contracts for SM120 TP MoE."""

from copy import deepcopy
from dataclasses import dataclass, field
import json
from typing import Any, ClassVar, Literal, Optional

import torch

from ...api_logging import flashinfer_experimental_api
from ...fused_moe.api import ActivationConfig, MoEWeightPack, ReLU2, SwiGLU
from ...fused_moe.runners import _sm12x_nvfp4_activation_kwargs


def _positive_integer(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _keys(value, expected, name):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError(f"{name} must contain exactly {tuple(expected)}")


CE_RING_MIN_TOKENS = 1024
CE_RING_TP8_MIN_TOKENS = 512
CE_RING_TP8_FUSED_MIN_TOKENS = 12288


def ce_ring_min_tokens(world_size: int) -> int:
    return CE_RING_TP8_MIN_TOKENS if world_size == 8 else CE_RING_MIN_TOKENS


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def is_ce_ring_plan(plan: dict) -> bool:
    return type(plan["fc2"]["bm"]) is int and plan["fc2"]["bm"] in (32, 64, 128)


def plan_row_bands(plan: dict) -> int:
    return int(plan["fc2"].get("row_bands", 1))


def supports_colband_ce(hidden_size: int, num_bands: int) -> bool:
    if num_bands not in (1, 2, 4) or hidden_size % num_bands != 0:
        return False
    width = hidden_size // num_bands
    return width % 128 == 0 and _is_power_of_two(width // 8)


def _validate_plan(plan, config):
    _keys(plan, ("version", "kind", "fc1", "fc2"), "plan")
    if type(plan["version"]) is not int or plan["version"] != 1 or plan["kind"] != "tp":
        raise ValueError("expected a version=1, kind='tp' plan")
    _keys(plan["fc1"], ("tile", "gather"), "plan.fc1")
    fc2 = plan["fc2"]
    if (
        type(fc2) is not dict
        or not {"bm", "release_columns"}.issubset(fc2)
        or not set(fc2).issubset({"bm", "release_columns", "row_bands"})
    ):
        raise ValueError(
            "plan.fc2 must contain bm, release_columns, and optional row_bands"
        )
    tile = plan["fc1"]["tile"]
    if (
        type(tile) is not list
        or len(tile) != 2
        or any(type(v) is not int for v in tile)
        or tile[0] not in (8, 32, 64, 128)
        or tile[1] not in (64, 128)
    ):
        raise ValueError("plan.fc1.tile must be a supported [BM, BN] list")
    if type(plan["fc1"]["gather"]) is not bool:
        raise TypeError("plan.fc1.gather must be bool")
    if tile == [8, 64] and isinstance(config.activation, ReLU2):
        raise ValueError("ReLU2 FC1 BM8 requires BN128")
    if config.local_intermediate_size % tile[1]:
        raise ValueError("FC1 output width must be divisible by its tile BN")
    fc2_bm = fc2["bm"]
    fc2_cols = fc2["release_columns"]
    row_bands = fc2.get("row_bands", 1)
    if (
        type(fc2_bm) is not int
        or type(fc2_cols) is not int
        or type(row_bands) is not int
    ):
        raise ValueError("plan.fc2 bm, release_columns, and row_bands must be ints")
    if row_bands not in (1, 2, 3, 4):
        raise ValueError("plan.fc2 row_bands must be 1, 2, 3, or 4")
    if fc2_bm in (8, 16):
        if row_bands != 1:
            raise ValueError("SM-push FC2 BM8/16 requires row_bands=1")
        if fc2_cols not in (512, 1024, 2048):
            raise ValueError(
                "plan.fc2 requires BM8/16 and release_columns 512/1024/2048"
            )
    elif fc2_bm in (32, 64, 128):
        if fc2_cols <= 0 or config.hidden_size % fc2_cols != 0:
            raise ValueError(
                "CE ring release_columns must divide hidden_size into 1, 2, or 4 bands"
            )
        num_bands = config.hidden_size // fc2_cols
        if not supports_colband_ce(config.hidden_size, num_bands):
            raise ValueError(
                "CE ring requires 1, 2, or 4 bands of 128-aligned power-of-2 16B packs"
            )
        if row_bands > 1 and (num_bands != 1 or config.output_layout != "replicated"):
            raise ValueError(
                "row_bands > 1 requires replicated AllReduce with release_columns == hidden_size"
            )
    else:
        raise ValueError("plan.fc2 requires BM8/16 or CE-ring BM32/64/128")
    json.dumps(plan, allow_nan=False)
    return deepcopy(plan)


@dataclass(frozen=True)
class Sm12xMoETpConfig:
    """Describe replicated-input NVFP4 TP MoE and its fixed workspace capacity."""

    num_experts: int
    hidden_size: int
    local_intermediate_size: int
    top_k: int
    max_total_tokens: int
    activation: ActivationConfig = field(default_factory=SwiGLU)
    input_layout: Literal["replicated", "sharded"] = "replicated"
    output_layout: Literal["replicated", "sharded"] = "replicated"
    enable_pdl: bool = True
    plan: Optional[dict[str, Any]] = None

    is_experimental: ClassVar[bool] = True

    @flashinfer_experimental_api(feature="Sm12xMoETpConfig")
    def __post_init__(self):
        for name in (
            "num_experts",
            "hidden_size",
            "local_intermediate_size",
            "top_k",
            "max_total_tokens",
        ):
            _positive_integer(name, getattr(self, name))
        if self.top_k > self.num_experts:
            raise ValueError("top_k must not exceed num_experts")
        if self.hidden_size % 128 or self.local_intermediate_size % 128:
            raise ValueError(
                "hidden_size and local_intermediate_size must be divisible by 128"
            )
        pairs = self.max_total_tokens * self.top_k
        sf_rows = (pairs + self.num_experts * 127) // 128 * 128
        extents = (
            pairs * (self.hidden_size // 2),
            pairs * (self.local_intermediate_size // 2),
            sf_rows * (self.hidden_size // 16),
            sf_rows * (self.local_intermediate_size // 16),
            self.max_total_tokens * (self.hidden_size // 8),
            pairs * max(self.hidden_size // 128, 16),
        )
        if max(extents) > torch.iinfo(torch.int32).max:
            raise ValueError("configured tensors exceed 32-bit routed indexing")
        _sm12x_nvfp4_activation_kwargs(self.activation)
        if self.input_layout not in (
            "replicated",
            "sharded",
        ) or self.output_layout not in ("replicated", "sharded"):
            raise ValueError(
                "input_layout and output_layout must be replicated or sharded"
            )
        if type(self.enable_pdl) is not bool:
            raise TypeError("enable_pdl must be bool")
        if self.plan is not None:
            object.__setattr__(self, "plan", _validate_plan(self.plan, self))


def _weight_view(weights):
    if isinstance(weights, dict):
        return weights
    if isinstance(weights, MoEWeightPack):
        for name in ("sm12x_nvfp4", "cutile_nvfp4"):
            if name in weights.native_views:
                view = weights.get_view(name)
                if not isinstance(view, dict):
                    raise TypeError("prepared NVFP4 native view must be a dict")
                return view
        raise ValueError(
            "MoEWeightPack needs a prepared sm12x_nvfp4 or cutile_nvfp4 view"
        )
    raise TypeError("weights must be a prepared tensor dict or MoEWeightPack")


def _canonical_weights(weights, config, device):
    view = _weight_view(weights)
    keys = ("w1", "w1_scale", "w1_global_scale", "w2", "w2_scale", "w2_global_scale")
    missing = [key for key in keys if key not in view]
    if missing:
        raise KeyError(f"prepared NVFP4 weights are missing {missing}")
    tensors = {key: view[key] for key in keys}
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {device}")
    experts, hidden, inter = (
        config.num_experts,
        config.hidden_size,
        config.local_intermediate_size,
    )
    rows = inter * (2 if config.activation.is_gated else 1)
    expected = {
        "w1": ((experts, rows, hidden // 2), torch.uint8),
        "w2": ((experts, hidden, inter // 2), torch.uint8),
        "w1_global_scale": ((experts,), torch.float32),
        "w2_global_scale": ((experts,), torch.float32),
    }
    for name, (shape, dtype) in expected.items():
        if tuple(tensors[name].shape) != shape or tensors[name].dtype is not dtype:
            raise ValueError(f"{name} must be {dtype}{shape}")
    for name, n, k in (("w1_scale", rows, hidden), ("w2_scale", hidden, inter)):
        tensor = tensors[name]
        shape = (experts, n, k // 16)
        canonical = (experts, n // 128, k // 64, 32, 16)
        if tensor.dtype not in (torch.uint8, torch.float8_e4m3fn) or tuple(
            tensor.shape
        ) not in (shape, canonical):
            raise ValueError(
                f"{name} must contain contiguous 128x4-swizzled E4M3 scales {shape} or {canonical}"
            )
        tensors[name] = tensor.view(torch.float8_e4m3fn).view(shape)
    for name in ("w1", "w2", "w1_scale", "w2_scale"):
        if tensors[name].data_ptr() % 16:
            raise ValueError(f"{name} must be 16-byte aligned")
    for name in ("w1_input_global_scale", "w2_input_global_scale"):
        value = view.get(name)
        if value is not None:
            if (
                not isinstance(value, torch.Tensor)
                or value.device != device
                or value.dtype is not torch.float32
                or value.numel() != 1
                or not value.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be a contiguous one-element FP32 tensor on {device}"
                )
            value = value.view(1)
        tensors[name] = value
    return tensors
